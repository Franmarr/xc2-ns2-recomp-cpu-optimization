// SPDX-License-Identifier: GPL-3.0-or-later
// Background preparation of texture upload data. See nvn_texprep.h for the design and the correctness argument.
#include "nvn_texprep.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "nxrt/config.h"
#include "nxrt/ftrace.h"
#include "nxrt/gauge.h"
#include "nxrt/log.h"
#include "nvn_gpu_internal.h"

namespace nxrt::nvn::be::texprep {
namespace {

constexpr const char* kTag = "nvn.texprep";
constexpr uint8_t kUploaded = 1, kWanted = 4;   // kWanted: a texture pool or a command list has named the texture
constexpr uint64_t kDebounceNs = 40ull * 1000000ull;   // sparse textures: a job starts when no write was reported for this long

struct Entry {
    enum State { Idle, Waiting, Queued, Running, Done } st = Idle;
    uint64_t due_ns = 0;                     // Waiting: when the job may start
    Ref<Texture> keep;                       // alive while a job or a result exists
    uint32_t job_gen = 0;                    // prep_gen the job read the storage at
    uint64_t src_hash = 0;                   // hash of the storage the job read (before and after its work: equal, or the result is dropped)
    uint64_t seq = 0;                        // identifies the queued job (bumped to cancel it)
    bool again = false;                      // written again while the job ran: queue another when it ends
    bool slow = false;                       // Running: the job found no cache entry and transcodes (take does not wait for it)
    uint64_t held = 0;                       // bytes accounted for this entry
    std::unique_ptr<PreparedTexture> res;
    bool offered = false;                    // handed to ready_textures() once (a result the texture never takes is not offered every submission)
    gfx::Buffer stage;                       // big results: the data already copied into a host-visible buffer for the upload (res->data is then empty)
};

struct Job {
    Ref<Texture> t;
    uint64_t seq;
};

struct State {
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::unordered_map<Texture*, Entry> map;
    std::deque<Job> q;
    std::vector<Texture*> waiting;           // textures in the Waiting state
    uint64_t seq = 0;
    uint64_t held_bytes = 0;
    uint64_t budget = 0;
    uint64_t min_bytes = 0;                  // smaller textures are prepared inline: the hand-over costs more than the work
    uint64_t stage_bytes = 0;                // results from this size are copied into an upload buffer by the job (0: never)
    std::atomic<bool> quiesced{false};       // the GPU layer is shutting down: no more upload buffers
    uint64_t early_bytes = 0;                // textures from this size are also prepared when they are registered in a texture pool (the others only when bound)
    bool verify = false;
    TexCaps caps;
    Stats st;
    uint64_t last_log_ns = 0;
    std::atomic<bool> caps_ready{false};
    std::atomic<bool> has_unoffered{false};  // fast-skip flag for ready_textures() on idle submits
};

std::atomic<uint64_t> s_transcoded{0};   // ASTC -> BC7 transcodes made by jobs (no cache entry)
std::atomic<uint64_t> s_provisional{0};  // quick stand-ins the render thread uploaded while a job made the real data
// the hitch log: transcodes the jobs finished and stand-ins uploaded during a slow frame
const bool g_hitch_tc_registered = (nxrt::hitch_add_counter("texprep_transcodes", []() -> uint64_t { return s_transcoded.load(std::memory_order_relaxed); }),
                                    nxrt::hitch_add_counter("texture_standins", []() -> uint64_t { return s_provisional.load(std::memory_order_relaxed); }), true);

State* g_state = nullptr;
std::once_flag g_once;
std::atomic<int> g_enabled{-1};
nxrt::GaugeCounter g_staged_bytes_total("nvn.texprep.staged_bytes_total");   // bytes of prepared results copied into upload buffers, ever
// the hitch log (nxrt/gauge.h): prepared texture data copied into upload buffers during a slow frame
const bool g_hitch_registered = (nxrt::hitch_add_counter("texprep_staged_kb", []() -> uint64_t { return static_cast<uint64_t>(g_staged_bytes_total.get()) >> 10; }), true);

State& S() { return *g_state; }

bool prepare_guarded(const Texture& t, const TexCaps& caps, PreparedTexture& out, bool& crashed) {
    __try {
        return prepare_texture(t, caps, out);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        crashed = true;
        return false;
    }
}

// Reads the storage under SEH: a page the game unmapped must not take the process down.
bool hash_guarded(const Texture& t, uint64_t& h) {
    __try {
        if (t.mem) {
            h = hash_bytes(t.mem, static_cast<size_t>(t.storage_size));
            return true;
        }
        return texture_hash_virtual(t, h);       // a sparse texture: the mapped tiles, hashed where they are
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

uint64_t now_ns() { return ft::now_ns(); }

// Caller holds mu.
void drop_result(Entry& e) {
    S().held_bytes -= std::min(S().held_bytes, e.held);
    e.held = 0;
    e.res.reset();
    if (e.stage) gpu::device().destroy_buffer(e.stage);
    e.stage = gfx::Buffer{};
}

void log_summary_locked(bool force) {
    State& s = S();
    const uint64_t n = now_ns();
    if (!force && n - s.last_log_ns < 10ull * 1000000000ull) return;
    if (s.st.scheduled == 0) return;
    s.last_log_ns = n;
    NXLOG_I(kTag, "scheduled %llu, used %llu (waited for %llu), stale %llu, taken back by the render thread %llu, no job %llu, failed %llu, crashed %llu, over budget %llu, evicted %llu, held %.1f MB",
            static_cast<unsigned long long>(s.st.scheduled), static_cast<unsigned long long>(s.st.hits), static_cast<unsigned long long>(s.st.waited_hits),
            static_cast<unsigned long long>(s.st.stale), static_cast<unsigned long long>(s.st.stolen), static_cast<unsigned long long>(s.st.none),
            static_cast<unsigned long long>(s.st.failed), static_cast<unsigned long long>(s.st.crashes), static_cast<unsigned long long>(s.st.skipped_budget),
            static_cast<unsigned long long>(s.st.evicted), static_cast<double>(s.held_bytes) / 1048576.0);
    if (s.verify)
        NXLOG_I(kTag, "verify: %llu results compared with a fresh preparation, %llu differed", static_cast<unsigned long long>(s.st.verified), static_cast<unsigned long long>(s.st.mismatches));
}

void leave_waiting_locked(Texture* t) {
    auto& w = S().waiting;
    w.erase(std::remove(w.begin(), w.end(), t), w.end());
}

// Caller holds mu. Queues a job for t unless one is waiting; a running job is asked to run again.
void schedule_locked(Texture* t) {
    State& s = S();
    Entry& e = s.map[t];
    if (e.st == Entry::Queued) return;                // the job reads the generation when it starts
    if (e.st == Entry::Running) { e.again = true; return; }
    if (e.st == Entry::Waiting) { leave_waiting_locked(t); e.st = Entry::Idle; }
    if (e.st == Entry::Done) drop_result(e);          // its content is older than the new write
    uint64_t est = std::min<uint64_t>(t->storage_size, 1ull << 30);
    // [gfx] astc_quality = uncompressed: a job holds the texture as RGBA8, 4 bytes a texel against 16 per ASTC block
    if (t->fmt && t->fmt->astc && !S().caps.astc && astc_quality() == AstcQuality::Uncompressed) est = std::min<uint64_t>(est * t->fmt->block_w * t->fmt->block_h / 4, 1ull << 30);
    // Over budget: the oldest finished results go first (they belong to textures not used yet); those are prepared on the render thread if needed.
    while (s.held_bytes + est > s.budget) {
        auto victim = s.map.end();
        for (auto it = s.map.begin(); it != s.map.end(); ++it)
            if (it->second.st == Entry::Done && (victim == s.map.end() || it->second.seq < victim->second.seq)) victim = it;
        if (victim == s.map.end()) break;
        drop_result(victim->second);
        s.map.erase(victim);
        s.st.evicted++;
    }
    if (s.held_bytes + est > s.budget) {
        s.st.skipped_budget++;
        e.keep = Ref<Texture>();
        s.map.erase(t);
        return;
    }
    e.keep = Ref<Texture>::share(t);
    e.st = Entry::Queued;
    e.seq = ++s.seq;
    e.held = est;
    s.held_bytes += est;
    s.q.push_back({e.keep, e.seq});
    s.st.scheduled++;
    s.cv_work.notify_one();
}

// Caller holds mu. A write was reported for a sparse texture: the job starts when the writes stop (the game maps and fills the tiles one range at a time).
void debounce_locked(Texture* t) {
    State& s = S();
    Entry& e = s.map[t];
    const uint64_t due = now_ns() + kDebounceNs;
    switch (e.st) {
        case Entry::Waiting: e.due_ns = due; return;
        case Entry::Queued: return;                       // reads the generation when it starts
        case Entry::Running: e.again = true; return;
        case Entry::Done: drop_result(e); break;
        case Entry::Idle: break;
    }
    e.keep = Ref<Texture>::share(t);
    e.st = Entry::Waiting;
    e.due_ns = due;
    s.waiting.push_back(t);
    s.cv_work.notify_all();
}

void worker_main() {
    log_set_thread_name("nvn-texprep");
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    State& s = S();
    std::unique_lock<std::mutex> lk(s.mu);
    for (;;) {
        if (!s.waiting.empty()) {                         // Waiting textures whose writes stopped: queue them now
            const uint64_t now = now_ns();
            uint64_t next = UINT64_MAX;
            for (size_t i = 0; i < s.waiting.size();) {
                Texture* wt = s.waiting[i];
                auto wit = s.map.find(wt);
                if (wit == s.map.end() || wit->second.st != Entry::Waiting) { s.waiting.erase(s.waiting.begin() + i); continue; }
                if (wit->second.due_ns <= now) {
                    s.waiting.erase(s.waiting.begin() + i);
                    wit->second.st = Entry::Idle;
                    schedule_locked(wt);
                    continue;
                }
                next = std::min(next, wit->second.due_ns);
                ++i;
            }
            if (s.q.empty() && next != UINT64_MAX) {
                s.cv_work.wait_for(lk, std::chrono::nanoseconds(next - now));
                continue;
            }
        }
        if (s.q.empty()) {
            s.cv_work.wait(lk);
            continue;
        }
        Job job = std::move(s.q.front());
        s.q.pop_front();
        Texture* t = job.t.get();
        auto it = s.map.find(t);
        if (it == s.map.end() || it->second.seq != job.seq || it->second.st != Entry::Queued) continue;   // cancelled: the render thread took the texture back
        Entry& e = it->second;
        e.st = Entry::Running;
        e.job_gen = t->prep_gen.load(std::memory_order_acquire);
        const uint32_t gen = e.job_gen;
        lk.unlock();

        auto res = std::make_unique<PreparedTexture>();
        bool crashed = false, ok = false;
        uint64_t h0 = 0, h1 = 0, staged_size = 0;
        gfx::Buffer stage;
        if (!t->destroyed.load() && hash_guarded(*t, h0)) {
            const uint16_t zid = ft::zone_id("tex.prep.job");
            ft::Scope zs(zid, 0, t->id);
            ok = prepare_guarded(*t, s.caps, *res, crashed);
            // no cache entry: the job transcodes it itself (one thread, below normal priority) and writes the entry; take does not wait for this
            if (!ok && !crashed && res->error == "no cache entry" && !t->destroyed.load()) {
                {
                    std::lock_guard<std::mutex> sl(s.mu);
                    s.map[t].slow = true;     // the entry is never erased while its job runs
                }
                // A take that began waiting while this job was still looking for a cache entry must see `slow` now and go on with a stand-in;
                // without this it slept through the whole transcode (1.5-2 s render-thread stalls choosing body types at character creation).
                s.cv_done.notify_all();
                TexCaps full = s.caps;
                full.cache_only = false;
                full.encode_threads = 1;
                *res = PreparedTexture();
                ok = prepare_guarded(*t, full, *res, crashed);
                if (ok) s_transcoded.fetch_add(1, std::memory_order_relaxed);
            }
            ok = ok && hash_guarded(*t, h1) && h0 == h1;     // the storage must not have changed while the job read it
            // A big result is copied into the upload buffer here: serialize VMA host-visible buffer allocations so background workers
            // do not stampede VMA/WDDM locks against nvn-render during scene streaming.
            if (ok && s.stage_bytes && res->data.size() >= s.stage_bytes && !s.verify) {
                static std::mutex s_stage_mu;
                bool made = false;
                {
                    std::lock_guard<std::mutex> slk(s_stage_mu);
                    made = !s.quiesced.load() && !gpu::device().device_lost() &&
                           gpu::device().create_buffer(res->data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, gfx::MemoryUse::Upload, &stage, "nvn staging (prepared)") == VK_SUCCESS &&
                           stage.mapped != nullptr;
                }
                if (made) {
                    std::memcpy(stage.mapped, res->data.data(), res->data.size());
                    gpu::device().flush_buffer(stage);
                    staged_size = res->data.size();
                    g_staged_bytes_total.add(static_cast<int64_t>(staged_size));
                    std::vector<uint8_t>().swap(res->data);
                } else if (stage) {
                    gpu::device().destroy_buffer(stage);
                    stage = gfx::Buffer{};
                }
            }
        }

        lk.lock();
        Entry& e2 = s.map[t];   // the entry is never erased while a job runs (the render thread only erases Queued and Done entries)
        e2.slow = false;
        s.held_bytes -= std::min(s.held_bytes, e2.held);
        e2.held = 0;
        if (crashed) s.st.crashes++;
        else if (!ok) s.st.failed++;
        const bool fresh = ok && t->prep_gen.load(std::memory_order_acquire) == gen && !t->destroyed.load();
        if (fresh) {
            e2.src_hash = h0;
            e2.held = staged_size ? staged_size : res->data.size();
            s.held_bytes += e2.held;
            e2.res = std::move(res);
            e2.stage = stage;
            stage = gfx::Buffer{};
            e2.st = Entry::Done;
            e2.offered = false;                  // a new result: ready_textures() may offer it again
            s.has_unoffered.store(true, std::memory_order_release);
            // the image holds a quick stand-in of this content: the next use uploads this result (cpu_dirty without a new generation)
            if (t->prep_prov.load(std::memory_order_acquire) == (gen | 0x80000000u)) t->cpu_dirty.store(true);
        } else {
            if (ok) s.st.stale++;
            e2.st = Entry::Idle;
            e2.res.reset();
        }
        if (stage) gpu::device().destroy_buffer(stage);      // not used (the result is stale or the job failed)
        const bool again = e2.again;
        e2.again = false;
        s.cv_done.notify_all();
        if (e2.st == Entry::Idle) {
            Ref<Texture> keep = std::move(e2.keep);
            s.map.erase(t);
            if (again && !t->destroyed.load()) {
                if (t->vpool) debounce_locked(t);
                else schedule_locked(t);
            }
            lk.unlock();
            keep = Ref<Texture>();     // the texture may be destroyed here; ~Texture takes no lock of ours
            lk.lock();
        }
        // results of textures the game has finalized will never be used
        for (auto it2 = s.map.begin(); it2 != s.map.end();) {
            if (it2->second.st == Entry::Done && it2->first->destroyed.load()) {
                drop_result(it2->second);
                it2 = s.map.erase(it2);
            } else {
                ++it2;
            }
        }
        log_summary_locked(false);
    }
}

void init_once() {
    std::call_once(g_once, [] {
        g_state = new State();   // never destroyed: the workers run until the process ends
        State& s = S();
        // Gauges (nxrt/gauge.h). State is never destroyed, so the callbacks stay valid for the life of the process.
        nxrt::gauge_register("nvn.texprep.entries", [] {
            std::lock_guard<std::mutex> lk(S().mu);
            return static_cast<int64_t>(S().map.size());
        });
        nxrt::gauge_register("nvn.texprep.bytes", [] {
            std::lock_guard<std::mutex> lk(S().mu);
            return static_cast<int64_t>(S().held_bytes);
        });
        nxrt::gauge_register("nvn.texprep.queue", [] {
            std::lock_guard<std::mutex> lk(S().mu);
            return static_cast<int64_t>(S().q.size());
        });
        nxrt::gauge_register("nvn.texprep.waiting", [] {
            std::lock_guard<std::mutex> lk(S().mu);
            return static_cast<int64_t>(S().waiting.size());
        });
        const bool on = config_get_bool("nvn", "tex_prep", true);
        if (!on) {
            g_enabled.store(0);
            NXLOG_I(kTag, "background texture preparation is off");
            return;
        }
        s.budget = static_cast<uint64_t>(std::max<int64_t>(16, config_get_int("nvn", "tex_prep_mb", 512))) << 20;
        s.min_bytes = static_cast<uint64_t>(std::max<int64_t>(0, config_get_int("nvn", "tex_prep_min_kb", 8))) << 10;
        // Default 64 KiB (1024 before 2026-12-05): mid-sized textures are prepared as soon as they are registered, so the
        // upload burst a scene (or a film's return) needs is spread instead of arriving in one frame. Measured 2026-12-05:
        // Torigoth entry 187-203 -> 66 ms; DLC CG2 return 265 -> 103 ms (handover 182, DECISIONS 711-713).
        s.early_bytes = static_cast<uint64_t>(std::max<int64_t>(0, config_get_int("nvn", "tex_prep_early_kb", 64))) << 10;
        s.stage_bytes = static_cast<uint64_t>(std::max<int64_t>(0, config_get_int("nvn", "tex_prep_stage_kb", 1024))) << 10;
        s.verify = config_get_bool("nvn", "tex_prep_verify", false);
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        int n = static_cast<int>(config_get_int("nvn", "tex_prep_threads", 0));
        if (n <= 0) n = static_cast<int>(std::clamp<unsigned>(hw / 6, 2, 4));
        for (int i = 0; i < n; ++i) std::thread(worker_main).detach();
        g_enabled.store(1);
        g_tex_prep_on.store(true);
        NXLOG_I(kTag, "background texture preparation: %d threads, budget %llu MB, textures from %llu KB%s", n, static_cast<unsigned long long>(s.budget >> 20),
                static_cast<unsigned long long>(s.min_bytes >> 10), s.verify ? ", verifying every result" : "");
    });
}

// Block-compressed textures only: they are the game's assets (ASTC, BCn). Uncompressed ones are mostly render targets and small UI data whose
// storage is not final when the texture is initialized.
bool eligible(const Texture* t) {
    if (!t || t->destroyed.load() || !t->fmt || t->is_display || (!t->mem && !t->vpool)) return false;
    if (!(t->fmt->astc || t->fmt->bc)) return false;
    if (t->b.samples > 1 || t->fmt->aspect != kAspectColor) return false;
    if (t->storage_size < S().min_bytes || t->storage_size > (256ull << 20)) return false;
    return true;
}

void consider(Texture* t) {
    if (!eligible(t) || !gpu::active()) return;
    if (!S().caps_ready.load(std::memory_order_acquire)) {
        static std::mutex cm;
        std::lock_guard<std::mutex> cl(cm);
        if (!S().caps_ready.load()) {
            const gfx::DeviceFeatures& ft = gpu::device().features();
            S().caps.bc = ft.bc;
            S().caps.astc = ft.astc_ldr;
            S().caps.bc7_transcode = true;
            S().caps.upgrade = true;
            S().caps.cache_only = true;
            S().caps.image_format = VK_FORMAT_UNDEFINED;   // whatever the cache entry holds; the user checks the format against its image
            S().caps_ready.store(true, std::memory_order_release);
        }
    }
    std::lock_guard<std::mutex> lk(S().mu);
    schedule_locked(t);
}

bool is_entry_format(VkFormat f) {
    return f == VK_FORMAT_R8G8B8A8_UNORM || f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_BC5_UNORM_BLOCK;
}

}  // namespace

bool enabled() {
    int v = g_enabled.load(std::memory_order_acquire);
    if (v < 0) {
        init_once();
        v = g_enabled.load(std::memory_order_acquire);
    }
    return v == 1;
}

void on_flushed(Texture* t) {
    if (!t) return;
    t->prep_gen.fetch_add(1, std::memory_order_acq_rel);
    g_tex_scan_epoch.fetch_add(1, std::memory_order_relaxed);        // handles looked at before may now lead to a dirty texture
    // Sparse textures (the big volumes): tiles are mapped and written range by range, each reported here. Once a pool or a command list has named the
    // texture, a job follows the writes and starts when they stop.
    if (t->vpool && (t->prep_flags.load(std::memory_order_acquire) & kWanted) && enabled() && gpu::active() && eligible(t)) {
        std::lock_guard<std::mutex> lk(S().mu);
        debounce_locked(t);
    }
}

void on_registered(Texture* t) {
    if (!t || !enabled() || t->storage_size < S().early_bytes) return;
    on_bound(t);
}

void on_bound(Texture* t) {
    if (!t || !enabled()) return;
    if (S().quiesced.load(std::memory_order_relaxed)) reopen_staging();      // a new GPU layer is running (the old one was shut down)
    if (!(t->prep_flags.load(std::memory_order_relaxed) & kWanted)) t->prep_flags.fetch_or(kWanted, std::memory_order_acq_rel);
    if (!t->cpu_dirty.load(std::memory_order_relaxed)) return;      // the common case: bound again every draw, nothing to do
    const uint32_t gen = t->prep_gen.load(std::memory_order_acquire);
    const uint32_t mark = gen | 0x80000000u;
    if (t->prep_sched.load(std::memory_order_relaxed) == mark) return;                    // already requested for this content
    t->prep_sched.store(mark, std::memory_order_relaxed);
    consider(t);
}

void note_uploaded(Texture* t) {
    if (t) t->prep_flags.fetch_or(kUploaded, std::memory_order_acq_rel);
}

bool peek_entry_format(Texture* t, VkFormat& entry) {
    if (!enabled() || !t) return false;
    State& s = S();
    std::unique_lock<std::mutex> lk(s.mu);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (;;) {
        auto it = s.map.find(t);
        if (it == s.map.end()) return false;
        Entry& e = it->second;
        if (e.st == Entry::Running && e.job_gen == t->prep_gen.load(std::memory_order_acquire)) {
            if (e.slow) return false;   // no cache entry: the job transcodes (seconds); the caller looks the texture up itself, as with no job
            if (s.cv_done.wait_until(lk, deadline) == std::cv_status::timeout) return false;
            continue;
        }
        if (e.st != Entry::Done || e.job_gen != t->prep_gen.load(std::memory_order_acquire) || !e.res) return false;
        entry = is_entry_format(e.res->format) ? e.res->format : VK_FORMAT_UNDEFINED;
        return true;
    }
}

bool take(Texture* t, PreparedTexture& out, gfx::Buffer* staged, uint64_t* src_hash) {
    if (!enabled() || !t) return false;
    State& s = S();
    const uint64_t t_enter = now_ns();
    std::unique_lock<std::mutex> lk(s.mu);
    bool waited = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (;;) {
        auto it = s.map.find(t);
        if (it == s.map.end()) {
            s.st.none++;
            return false;
        }
        Entry& e = it->second;
        if (e.st == Entry::Idle) {
            s.map.erase(it);
            s.st.none++;
            return false;
        }
        if (e.st == Entry::Waiting || e.st == Entry::Queued) {   // not started: cheaper to do it here than to wait for a free worker or for the writes to stop
            if (e.st == Entry::Waiting) leave_waiting_locked(t);
            e.seq = ++s.seq;                          // the queued job is skipped when a worker pops it
            drop_result(e);
            Ref<Texture> keep = std::move(e.keep);
            s.map.erase(it);
            s.st.stolen++;
            lk.unlock();
            keep = Ref<Texture>();
            return false;
        }
        if (e.st == Entry::Running) {
            if (e.job_gen != t->prep_gen.load(std::memory_order_acquire)) {   // written again after the job started: its result will be stale
                s.st.none++;
                return false;
            }
            if (e.slow) {                 // a transcode: not waited for (the caller uploads a stand-in; the result replaces it when ready)
                s.st.none++;
                return false;
            }
            waited = true;
            const uint64_t tw = nxrt::hitch_ticks();
            const bool timed_out = s.cv_done.wait_until(lk, deadline) == std::cv_status::timeout;
            if (nxrt::hitch_on_render_thread()) nxrt::hitch_phase_add(nxrt::kHpRenderLockWait, nxrt::hitch_ticks() - tw);
            if (timed_out) return false;
            continue;
        }
        // Done: usable when nothing was written since (generation) and the storage still holds the bytes the job read (content hash)
        bool good = e.job_gen == t->prep_gen.load(std::memory_order_acquire);
        const uint64_t want = e.src_hash;
        std::unique_ptr<PreparedTexture> res = std::move(e.res);
        gfx::Buffer stage = e.stage;
        e.stage = gfx::Buffer{};
        drop_result(e);
        Ref<Texture> keep = std::move(e.keep);
        s.map.erase(it);
        lk.unlock();
        if (good) {
            uint64_t h = 0;
            good = hash_guarded(*t, h) && h == want;
        }
        keep = Ref<Texture>();
        bool verify_fail = false;
        if (!good && stage) gpu::device().destroy_buffer(stage);
        if (good) {
            out = std::move(*res);
            if (src_hash) *src_hash = want;
            if (stage) {
                if (staged) *staged = stage;
                else gpu::device().destroy_buffer(stage);     // the caller cannot use it: it would be left without the data
            }
            if (s.verify) {
                PreparedTexture fresh;
                const bool ok = prepare_texture(*t, s.caps, fresh);
                uint64_t after = 0;
                const bool still = hash_guarded(*t, after) && after == want;     // the game may be writing the storage right now: then there is nothing to compare
                lk.lock();
                if (still) s.st.verified++;
                lk.unlock();
                if (still && (!ok || fresh.format != out.format || fresh.data != out.data || fresh.level.size() != out.level.size())) {
                    NXLOG_E(kTag, "texture %u: the background result differs from a fresh preparation (%zu vs %zu bytes)", t->id, out.data.size(), fresh.data.size());
                    verify_fail = true;
                    if (ok) out = std::move(fresh);
                    else good = false;
                }
            }
        }
        lk.lock();
        if (good) {
            s.st.hits++;
            if (waited) s.st.waited_hits++;
        } else {
            s.st.stale++;
        }
        if (verify_fail) s.st.mismatches++;
        lk.unlock();
        if (waited && ft::on()) {
            static const uint16_t zid = ft::zone_id("tex.prep.wait");
            ft::event(zid, t_enter, now_ns(), t->id);
        }
        return good;
    }
}

bool hash_storage(const Texture& t, uint64_t& h) { return hash_guarded(t, h); }

bool wants_provisional(Texture* t) {
    if (!t || !enabled() || !gpu::active() || !eligible(t) || !t->fmt->astc) return false;
    const uint32_t mark = t->prep_gen.load(std::memory_order_acquire) | 0x80000000u;
    return t->prep_prov.load(std::memory_order_acquire) != mark;
}

void provisional_uploaded(Texture* t) {
    if (!t || !enabled()) return;
    State& s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    const uint32_t gen = t->prep_gen.load(std::memory_order_acquire);
    t->prep_prov.store(gen | 0x80000000u, std::memory_order_release);
    s_provisional.fetch_add(1, std::memory_order_relaxed);
    auto it = s.map.find(t);
    if (it != s.map.end()) {
        Entry& e = it->second;
        if (e.st == Entry::Done && e.job_gen == gen) { t->cpu_dirty.store(true); return; }   // finished meanwhile: used at the next upload
        if (e.st == Entry::Running && e.job_gen == gen) return;                             // the worker marks the texture when it is done
        if (e.st == Entry::Queued || e.st == Entry::Waiting) return;
    }
    if (!t->destroyed.load()) schedule_locked(t);
}

void final_uploaded(Texture* t) {
    if (t && t->prep_prov.load(std::memory_order_relaxed)) t->prep_prov.store(0, std::memory_order_release);
}

void wait_idle_for_test() {
    if (!g_state || !enabled()) return;
    State& s = S();
    std::unique_lock<std::mutex> lk(s.mu);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
        bool busy = !s.q.empty();
        for (const auto& kv : s.map)
            if (kv.second.st == Entry::Running || kv.second.st == Entry::Queued) busy = true;
        if (!busy) return;
        if (s.cv_done.wait_until(lk, deadline) == std::cv_status::timeout) return;
    }
}

void release_staging() {
    if (!g_state) return;
    State& s = S();
    std::vector<Ref<Texture>> release;
    {
        std::unique_lock<std::mutex> lk(s.mu);
        s.quiesced.store(true);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        for (;;) {
            bool busy = false;
            for (const auto& kv : s.map)
                if (kv.second.st == Entry::Running) busy = true;
            if (!busy) break;
            if (s.cv_done.wait_until(lk, deadline) == std::cv_status::timeout) break;
        }
        for (auto it = s.map.begin(); it != s.map.end();) {
            if (it->second.stage && it->second.st == Entry::Done) {
                drop_result(it->second);           // gives the upload buffer back
                release.push_back(std::move(it->second.keep));
                it = s.map.erase(it);
            } else {
                ++it;
            }
        }
    }
    release.clear();
}

void reopen_staging() {
    if (g_state) S().quiesced.store(false);
}

void ready_textures(std::vector<Ref<Texture>>& out, size_t max) {
    if (!g_state || !enabled()) return;
    State& s = S();
    if (!s.has_unoffered.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(s.mu);
    bool hit_max = false;
    for (auto& kv : s.map) {
        if (out.size() >= max) {
            hit_max = true;
            break;
        }
        Entry& e = kv.second;
        if (e.st == Entry::Done && e.res && e.keep && !e.offered) {
            e.offered = true;
            out.push_back(e.keep);
        }
    }
    if (!hit_max) s.has_unoffered.store(false, std::memory_order_release);
}

Stats stats() {
    if (!g_state) return Stats();
    std::lock_guard<std::mutex> lk(S().mu);
    return S().st;
}

}  // namespace nxrt::nvn::be::texprep
