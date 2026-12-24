// SPDX-License-Identifier: GPL-3.0-or-later
#include "fps/xc2_frame_rate.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "nxrt/config.h"
#include "nxrt/dispatch.h"
#include "nxrt/frame_limiter.h"
#include "nxrt/gauge.h"
#include "nxrt/hooks.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"
#include "nxrt/movie_vdec.h"
#include "nxrt/play.h"
#include "nxrt/services_api.h"

#ifndef XC2_BUILD_STAMP
#define XC2_BUILD_STAMP "dev"
#endif

namespace {

// ---- frame rate (HANDOVER 55) -----------------------------------------------------------------------------------------------
// The game steps `interval x vsync period` per frame: the interval is 2 (set at boot, main+0xb75c40) and the period is the 1/60 the
// graphics device's virtual returns, a single float in rodata (0x7100f65a44). One frame therefore advances 1/30 s whatever the present
// rate, so 60 Hz runs the game at 2x and 120 Hz at 4x (the stairs run ends off the platform). [xc2] fps = 60|120 rewrites that float to
// 1 / (2 x fps): the step becomes 1/fps per frame and the game keeps real time. 0 (the default) leaves the game exactly as it is.
// (NS1 does the same through a patch page: frame_rate.c xc2_rate_store, patches-v301.txt set xc2fps. Their build reads the period through
// the virtual every frame; ours has to be checked - if the game caches it at boot, this write lands before the read either way.)
static std::atomic<float> g_fps_limiter_step{1.0f / 60.0f};
static std::atomic<float> g_fps_game_step{1.0f / 60.0f};
static std::atomic<int64_t> g_teardown_fps{60};
static uint64_t g_fps_main_base = 0;

struct FpsFollow301 {
    std::atomic<bool> active{false};
    uint64_t main_base = 0;
    int64_t base_fps = 0;
    int64_t cutscene_fps = 0;
    bool follow = false;
    nxrt::FrameLimiter* limiter = nullptr;
    std::atomic<uint64_t> last_ms{0};
    std::mutex mu;
    int64_t cur_fps = 0;
    bool was_rt_cutscene = false;
};
static FpsFollow301 g_follow_301;

// Runs on the game's own frame boundary (host_vsync_period_301 / renderSyncSys), throttled to >= 8 ms via
// GetTickCount64() (~2 ns, zero syscalls), eliminating the old 250 Hz detached polling thread on retail 3.0.1.
static void tick_fps_follow_301() {
    if (!g_follow_301.active.load(std::memory_order_acquire)) return;
    const uint64_t now_ms = ::GetTickCount64();
    uint64_t prev_ms = g_follow_301.last_ms.load(std::memory_order_relaxed);
    if (prev_ms != 0 && now_ms - prev_ms < 8u) return;
    if (!g_follow_301.last_ms.compare_exchange_strong(prev_ms, now_ms, std::memory_order_relaxed)) return;

    std::lock_guard<std::mutex> lk(g_follow_301.mu);
    constexpr uint64_t kCutsceneFlagOff = 0xedf1a0ull;
    const bool in_movie = nxrt::media::is_movie_playing();
    bool in_rt_cutscene = false;
    const uint64_t flag_addr = g_follow_301.main_base + kCutsceneFlagOff;
    if (nxrt::mem::is_mapped(flag_addr, 1)) {
        uint8_t flag = 0;
        std::memcpy(&flag, reinterpret_cast<const void *>(flag_addr), 1);
        in_rt_cutscene = (flag & 1u) != 0;
        if (in_rt_cutscene != g_follow_301.was_rt_cutscene) {
            g_follow_301.was_rt_cutscene = in_rt_cutscene;
            NXLOG_I("xc2", "real-time cutscene %s (main+0xedf1a0=0x%02x)",
                    in_rt_cutscene ? "starts" : "ends", static_cast<unsigned>(flag));
        }
    }
    const bool in_cutscene = in_movie || in_rt_cutscene;
    const int64_t want_fps = (in_cutscene && g_follow_301.cutscene_fps > 0 && g_follow_301.cutscene_fps < g_follow_301.base_fps)
                                 ? g_follow_301.cutscene_fps
                                 : g_follow_301.base_fps;
    if (want_fps != g_follow_301.cur_fps) {
        g_follow_301.cur_fps = want_fps;
        g_teardown_fps.store(g_follow_301.cur_fps, std::memory_order_relaxed);
        nxrt::set_present_interval_hz(static_cast<double>(g_follow_301.cur_fps));
        nxrt::services::viapi::set_display_vsync_hz(static_cast<double>(g_follow_301.cur_fps));
        g_follow_301.limiter->set_target_fps(static_cast<double>(g_follow_301.cur_fps));
        NXLOG_I("xc2", "frame rate -> %lld fps (%s)", static_cast<long long>(g_follow_301.cur_fps),
                in_movie ? "AV1 movie" : in_rt_cutscene ? "real-time cutscene" : "gameplay");
    }
    const double target = 1.0 / static_cast<double>(g_follow_301.cur_fps);
    g_fps_limiter_step.store(static_cast<float>(target), std::memory_order_relaxed);
    double step = target;
    if (g_follow_301.follow) {
        const double recent_ms = g_follow_301.limiter->recent_mean_ms(5, 250.0);
        if (recent_ms > 0.0) step = (std::max)(target, recent_ms / 1000.0);
        step = (std::min)(step, 1.0 / 15.0);
    }
    g_fps_game_step.store(static_cast<float>(step), std::memory_order_relaxed);
}

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

struct LimiterHighResTimer {
    HANDLE h = nullptr;
    LimiterHighResTimer() {
        h = ::CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    }
    ~LimiterHighResTimer() {
        if (h) ::CloseHandle(h);
    }
    void sleep_ns(int64_t ns) const {
        if (ns <= 0) return;
        if (h) {
            LARGE_INTEGER due;
            due.QuadPart = -((ns + 99) / 100);
            if (due.QuadPart < 0 && ::SetWaitableTimer(h, &due, 0, nullptr, nullptr, FALSE)) {
                ::WaitForSingleObject(h, INFINITE);
                return;
            }
        }
        ::Sleep(1);
    }
};

static void sleep_limiter_highres_ns(int64_t ns) {
    static thread_local LimiterHighResTimer timer;
    timer.sleep_ns(ns);
}

// Retail 3.0.1 vsync-period virtual override (main+0xba1320, vtable slot +0xc8 at main+0xe62780; zero direct BL callers).
// Separates NS1-style dual words without binary patching:
//   - renderSyncSys limiter (lr = main+0xb8eb4c / 0xb8ebd0) receives exact target step (1/90 gameplay, 1/60 cutscene), never self-locking;
//   - getFrameStep (0xb865bc, 0xb8e540) receives the 5-frame real-time moving average so gameplay/hair/cloth keep 1.0x real time.
static void host_vsync_period_301(::Ctx *c) {
    tick_fps_follow_301();
    const uint64_t mb = g_fps_main_base;
    int32_t iv = 1;
    const uint64_t iv_addr = mb + 0xe95460;   // retail 3.0.1 vsync interval (written to 1 at boot by 0x735300)
    static std::atomic<bool> iv_mapped{false};
    if (iv_mapped.load(std::memory_order_relaxed) ||
        (nxrt::mem::is_mapped(iv_addr, 4) && (iv_mapped.store(true, std::memory_order_relaxed), true))) {
        std::memcpy(&iv, reinterpret_cast<const void *>(iv_addr), 4);
    }
    if (iv <= 0) iv = 2;   // matches cbz w8 -> 2*period in renderSyncSys (0xb8eba0)
    const uint64_t lr = c->x[30];
    const bool is_limiter = (lr == mb + 0xb8eb4c || lr == mb + 0xb8ebd0);
    static std::atomic<uint64_t> seen[8] = {};
    static std::atomic<int> nseen{0};
    bool known = false;
    const int n = nseen.load(std::memory_order_relaxed);
    for (int i = 0; i < n && i < 8; ++i) {
        if (seen[i].load(std::memory_order_relaxed) == lr) { known = true; break; }
    }
    if (!known && n < 8) {
        const int idx = nseen.fetch_add(1, std::memory_order_relaxed);
        if (idx < 8) {
            seen[idx].store(lr, std::memory_order_relaxed);
            NXLOG_I("xc2", "vsync_period(0xba1320): caller lr=0x%llx (main+0x%llx) role=%s iv=%d",
                    static_cast<unsigned long long>(lr), static_cast<unsigned long long>(lr - mb),
                    is_limiter ? "renderSyncSys-limiter" : "game-step", iv);
        }
    }
    const float step = is_limiter ? g_fps_limiter_step.load(std::memory_order_relaxed)
                                  : g_fps_game_step.load(std::memory_order_relaxed);
    if (is_limiter) {
        // ml::DevGraphNx::renderSyncSys (main+0xb8eaa0) busy-waits in a zero-sleep loop comparing
        // v[8].f[0] (elapsed frame seconds from vtable+152) against step * 0.997f, pinning the
        // guest main thread at ~90% of a CPU core. Sleep the bulk of the remaining frame interval
        // on a high-resolution waitable timer (leaving a 0.5 ms precision tail) so the core idles.
        const float elapsed = c->v[8].f[0];
        const double target_s = static_cast<double>(step) * 0.997;
        if (elapsed > 0.0f && std::isfinite(elapsed)) {
            const double rem_s = target_s - static_cast<double>(elapsed);
            constexpr double kSpinMarginS = 0.0005;
            if (rem_s >= 0.0010 && rem_s < 0.1) {
                const double wait_s = (std::min)((rem_s - kSpinMarginS) * 0.90, 0.020);
                const int64_t wait_ns = static_cast<int64_t>(wait_s * 1e9);
                if (wait_ns >= 250000) {
                    static std::atomic<bool> logged_sleep{false};
                    if (!logged_sleep.exchange(true, std::memory_order_relaxed)) {
                        NXLOG_I("xc2", "renderSyncSys limiter sleep active (elapsed=%.2f ms, target=%.2f ms, sleep=%.2f ms)",
                                static_cast<double>(elapsed) * 1000.0, target_s * 1000.0, wait_s * 1000.0);
                    }
                    sleep_limiter_highres_ns(wait_ns);
                }
            } else if (rem_s > 0.0 && rem_s < 0.1) {
                ::YieldProcessor();
            }
        }
    }
    c->v[0].u64[0] = 0;
    c->v[0].u64[1] = 0;
    c->v[0].f[0] = step / static_cast<float>(iv);
}

static nxrt::GuestFn g_orig_821b40 = nullptr;
static nxrt::GuestFn g_orig_822570 = nullptr;
static nxrt::GuestFn g_orig_822600 = nullptr;

// Scale guest-83's frame-counted 0x27d0 resource-bank teardown (main+0x820200 via 0x821b40/0x822570, and main+0x822600) back to <=60 Hz wall time.
// Main retires consumer nodes at 30 Hz (33.3 ms), while 60 fps teardown waits 4 rendered frames per stage (66.7 ms); above 60 fps,
// unmodified 2/4-frame thresholds finish in <=33.3 ms and unmap active pools during cutscene exit or fast travel.
static bool hold_teardown_counter(uint64_t bank, uint16_t off, uint16_t trigger_minus_one, uint16_t hold_limit, uint16_t& held) {
    if (held < hold_limit) {
        ++held;
        const uint16_t back = static_cast<uint16_t>(trigger_minus_one - 1);
        std::memcpy(reinterpret_cast<void*>(bank + off), &back, 2);
        return true;
    }
    return false;
}

static void handle_teardown_tick(uint64_t bank, bool is_820200) {
    if (!bank || !nxrt::mem::is_mapped(bank, 0x10c0)) return;
    const int64_t cur_fps = g_teardown_fps.load(std::memory_order_relaxed);
    const int64_t scale = (cur_fps > 60) ? ((cur_fps + 59) / 60) : 1;

    struct TeardownHold {
        uint64_t bank = 0;
        uint16_t h4184_3 = 0;
        uint16_t h4182_1 = 0;
        uint16_t h4182_3 = 0;
    };
    static std::mutex mu;
    static std::vector<TeardownHold> holds;
    static std::atomic<bool> logged_once{false};

    uint32_t flags = 0;
    std::memcpy(&flags, reinterpret_cast<const void*>(bank + 4284), 4);
    const bool phase4184 = is_820200 && ((flags & 0x40000u) == 0);
    const bool phase4182 = !is_820200 || ((flags & 0x40000u) != 0 && (flags & 0x8000000u) != 0);
    if (!phase4184 && !phase4182) return;

    std::lock_guard<std::mutex> lk(mu);
    auto it = std::find_if(holds.begin(), holds.end(), [bank](const TeardownHold& e) { return e.bank == bank; });
    if (scale <= 1) {
        if (it != holds.end()) holds.erase(it);
        return;
    }

    const uint16_t extra2 = static_cast<uint16_t>(2 * (scale - 1));
    const uint16_t extra4 = static_cast<uint16_t>(4 * (scale - 1));
    bool held_now = false;
    if (phase4184) {
        uint16_t c4184 = 0;
        std::memcpy(&c4184, reinterpret_cast<const void*>(bank + 4184), 2);
        if (c4184 == 0) {
            if (it != holds.end()) it->h4184_3 = 0;
            return;
        }
        if (c4184 != 3) return;
        if (it == holds.end()) {
            holds.push_back({bank, 0, 0, 0});
            it = holds.end() - 1;
        }
        held_now = hold_teardown_counter(bank, 4184, 3, extra4, it->h4184_3);
    } else {
        uint16_t c4182 = 0;
        std::memcpy(&c4182, reinterpret_cast<const void*>(bank + 4182), 2);
        if (c4182 == 0) {
            if (it != holds.end()) {
                it->h4182_1 = 0;
                it->h4182_3 = 0;
            }
            return;
        }
        if (c4182 == 1) {
            if (it == holds.end()) {
                holds.push_back({bank, 0, 0, 0});
                it = holds.end() - 1;
            }
            held_now = hold_teardown_counter(bank, 4182, 1, extra2, it->h4182_1);
        } else if (c4182 == 3) {
            if (it == holds.end()) {
                holds.push_back({bank, 0, 0, 0});
                it = holds.end() - 1;
            }
            held_now = hold_teardown_counter(bank, 4182, 3, extra2, it->h4182_3);
            if (!held_now) holds.erase(it);
        }
    }
    if (held_now && !logged_once.exchange(true, std::memory_order_relaxed)) {
        NXLOG_I("xc2", "teardown cadence: scaling bank 0x%llx cleanup at %lld fps (%lldx)",
                static_cast<unsigned long long>(bank), static_cast<long long>(cur_fps), static_cast<long long>(scale));
    }
}

static void wrap_teardown_821b40(::Ctx* c) {
    if (c && g_teardown_fps.load(std::memory_order_relaxed) > 60) handle_teardown_tick(c->x[0], true);
    if (g_orig_821b40) g_orig_821b40(c);
}

static void wrap_teardown_822570(::Ctx* c) {
    if (c) handle_teardown_tick(c->x[0], true);
    if (g_orig_822570) g_orig_822570(c);
}

static void wrap_teardown_822600(::Ctx* c) {
    if (c) handle_teardown_tick(c->x[0], false);
    if (g_orig_822600) g_orig_822600(c);
}

static void arm_teardown_cadence_301(uint64_t main_base, int64_t fps) {
    if (fps <= 60) return;
    g_teardown_fps.store(fps, std::memory_order_relaxed);
    g_orig_821b40 = nxrt::fn_lookup(main_base + 0x821b40ull);
    g_orig_822570 = nxrt::fn_lookup(main_base + 0x822570ull);
    g_orig_822600 = nxrt::fn_lookup(main_base + 0x822600ull);
    if (g_orig_821b40) nxrt::fn_register(main_base + 0x821b40ull, wrap_teardown_821b40);
    if (g_orig_822570) nxrt::fn_register(main_base + 0x822570ull, wrap_teardown_822570);
    if (g_orig_822600) nxrt::fn_register(main_base + 0x822600ull, wrap_teardown_822600);
    NXLOG_I("xc2", "teardown cadence: wrapped indirect dispatch 821b40=%d 822570=%d 822600=%d for >60 fps safety (target %lld fps, scale %lldx)",
            g_orig_821b40 != nullptr, g_orig_822570 != nullptr, g_orig_822600 != nullptr,
            static_cast<long long>(fps), static_cast<long long>((fps + 59) / 60));
}

}  // namespace

namespace xc2::fps {

bool is_retail_301(uint64_t main_base) {
    const uint64_t period_addr = main_base + 0xf65a44;      // the 1/60 the vsync-period virtual loads (0x3C888889) on 3.0.0
    float old = 0.0f;
    const bool has_300_slot = nxrt::mem::is_mapped(period_addr, 4) &&
                              (std::memcpy(&old, reinterpret_cast<const void*>(period_addr), 4), std::fabs(old - (1.0f / 60.0f)) <= 1e-4f);
    return !has_300_slot;
}

void arm_frame_rate(uint64_t main_base, nxrt::FrameLimiter* limiter) {
    const int64_t fps = nxrt::config_get_int("xc2", "fps", 0);
    // [nvn] present_ahead (HANDOVER 61): the guest used to be kept from leading the replay because it rewrote data the GPU was
    // still reading (torn / scrambled parts of the picture). [nvn] mirror_capture gives every submission the buffer bytes of its own
    // submit call and the GPU no longer reads guest memory live, so the guest may lead by one frame: replay and game overlap, which
    // is what holds 60 fps. The capture needs whole-pool copies in video memory, so all three are "auto": the runtime turns the
    // capture on when the copies' budget can hold them (a 16 GB card, not a 12 GB one, an APU or a Steam Deck), and then leads by one
    // frame without A7's per-draw instance snapshots; otherwise all stays as it was (no lead, snapshots on). Settings the player made win.
    // A stamp the log can be checked against: with two ways to build the runtime (this exe or the package's xc2_rt.dll),
    // "which binary ran" decided several tests on 2026-11-21. XC2_BUILD_STAMP is the tag and commit the build came from
    // (see the top of this file); the media model below still needs its own bump whenever film/decode changes.
    NXLOG_I("xc2", "build stamp: %s media (end of stream is a separate output; the placeholder track ends with the picture)",
            XC2_BUILD_STAMP);
    // The NXRT_* switches this run got, one line, so a log says which launch chain produced it. 2026-11-26: a dev
    // profile that had lost NXRT_NVN_EARLYZ_FS=auto looked like a rendering regression in the code, and nothing in the
    // log said the switch was missing. Paths are left out (they are long and say nothing about behaviour).
    {
        std::string switches;
        if (LPCH block = ::GetEnvironmentStringsA()) {
            for (const char* e = block; *e; e += std::strlen(e) + 1) {
                if (std::strncmp(e, "NXRT_", 5) != 0) continue;
                const char* eq = std::strchr(e, '=');
                if (!eq) continue;
                const std::string key(e, static_cast<std::size_t>(eq - e));
                if (key == "NXRT_NVN_SHADER_CACHE" || key == "NXRT_FS_ROMFS" || key == "NXRT_FS_SAVE_DIR" ||
                    key == "NXRT_AOC_DIR" || key == "NXRT_NVN_DUMP_MISSING" || key == "NXRT_INI" ||
                    key == "NXRT_DLSS_HOT_FILE" || key == "NXRT_NVN_SKIP_FS_FILE" || key == "NXRT_NVN_HOT_STATE_FILE")
                    continue;   // paths
                if (!switches.empty()) switches += ' ';
                switches += e;
            }
            ::FreeEnvironmentStringsA(block);
        }
        NXLOG_I("xc2", "launch switches: %s", switches.empty() ? "(none)" : switches.c_str());
    }
    if (!nxrt::config_has("nvn", "mirror_capture")) nxrt::config_set("nvn", "mirror_capture", "auto");
    if (!nxrt::config_has("nvn", "snapshot_instances")) nxrt::config_set("nvn", "snapshot_instances", "auto");
    if (!nxrt::config_has("nvn", "present_ahead")) nxrt::config_set("nvn", "present_ahead", "auto");
    // The effects' particle updates (vertex shaders writing storage) stay in the capture's copy: written back, their whole ranges
    // went over the CPU's next-frame words and the waterfall mist blinked (nvn_replay.cpp, [nvn] mirror_gfx_storage_writeback).
    if (!nxrt::config_has("nvn", "mirror_gfx_storage_writeback")) nxrt::config_set("nvn", "mirror_gfx_storage_writeback", "0");
    if (!nxrt::config_has("nvn", "early_fragment_tests")) nxrt::config_set("nvn", "early_fragment_tests", "early");
    NXLOG_I("xc2", "present_ahead = %s (auto = 1 while [nvn] mirror_capture is on, else 0; [nvn] present_ahead overrides this default)",
            nxrt::config_get_str("nvn", "present_ahead", "").c_str());
    const uint64_t period_addr = main_base + 0xf65a44;      // the 1/60 the vsync-period virtual loads (0x3C888889) on 3.0.0
    float old = 0.0f;
    const bool has_300_slot = nxrt::mem::is_mapped(period_addr, 4) &&
                              (std::memcpy(&old, reinterpret_cast<const void*>(period_addr), 4), std::fabs(old - (1.0f / 60.0f)) <= 1e-4f);
    if (fps <= 0) return;
    if (!has_300_slot) {
        g_fps_main_base = main_base;
        const float init_step = static_cast<float>(1.0 / static_cast<double>(fps));
        g_fps_limiter_step.store(init_step, std::memory_order_relaxed);
        g_fps_game_step.store(init_step, std::memory_order_relaxed);
        nxrt::fn_register(main_base + 0xba1320, host_vsync_period_301);
        arm_teardown_cadence_301(main_base, fps);
        const int64_t cutscene_fps = nxrt::config_get_int("xc2", "cutscene_fps", fps > 60 ? 60 : 0);
        NXLOG_I("xc2", "frame rate: hooked retail 3.0.1 vsync_period virtual at main+0xba1320 (target %lld fps, cutscene %lld fps, step %.2f ms)",
                static_cast<long long>(fps), static_cast<long long>(cutscene_fps), static_cast<double>(init_step) * 1000.0);
        nxrt::set_present_interval_hz(static_cast<double>(fps));
        nxrt::services::viapi::set_display_vsync_hz(static_cast<double>(fps));
        const bool follow = nxrt::config_get_bool("xc2", "fps_follow", true);
        if ((!follow && cutscene_fps <= 0) || !limiter) return;
        {
            std::lock_guard<std::mutex> lk(g_follow_301.mu);
            g_follow_301.main_base = main_base;
            g_follow_301.base_fps = fps;
            g_follow_301.cutscene_fps = cutscene_fps;
            g_follow_301.follow = follow;
            g_follow_301.limiter = limiter;
            g_follow_301.cur_fps = fps;
            g_follow_301.was_rt_cutscene = false;
            g_follow_301.last_ms.store(0, std::memory_order_relaxed);
        }
        g_follow_301.active.store(true, std::memory_order_release);
        tick_fps_follow_301();
        return;
    }
    // [xc2] fps_interval (default 2): the game's "vsyncs per frame". 2 with period 1/(2 fps) is the shipping arrangement;
    // 1 makes the period 1/fps itself, as the NS1 patch page does (frame_rate.c interval_store), which also changes what
    // the code that counts vsyncs (present requests, lip sync) sees.
    const int64_t nvsync = (std::max)(1LL, nxrt::config_get_int("xc2", "fps_interval", 2));
    const float period = static_cast<float>(1.0 / (static_cast<double>(nvsync) * static_cast<double>(fps)));
    if (!nxrt::mem::protect(period_addr, 4, nxrt::mem::Prot::RW)) {
        NXLOG_W("xc2", "frame rate: cannot make the vsync period writable: the game keeps its own 30 fps step");
        return;
    }
    std::memcpy(reinterpret_cast<void*>(period_addr), &period, 4);
    NXLOG_I("xc2", "frame rate: vsync period %.6f -> %.6f s, %lld vsync(s) a frame, step %.2f ms (target %lld fps)",
            static_cast<double>(old), static_cast<double>(period), static_cast<long long>(nvsync),
            static_cast<double>(period) * static_cast<double>(nvsync) * 1000.0, static_cast<long long>(fps));
    // The game keeps the interval in the render object: [main+0x11c5378] is a pointer, its +0 a 32-bit vsync count (the
    // limiter f_7100722a04 reads it: wait = period x interval x 0.997, interval 0 meaning 2). Written again every 4 ms
    // because the game sets it itself while it boots and when a cutscene starts.
    if (nvsync != 2) {
        const uint64_t holder = main_base + 0x11c5378;
        std::thread([holder, nvsync] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(16));
                if (!nxrt::mem::is_mapped(holder, 8)) continue;
                uint64_t obj = 0;
                std::memcpy(&obj, reinterpret_cast<const void*>(holder), 8);
                if (!obj || !nxrt::mem::is_mapped(obj, 4)) continue;
                uint32_t have = 0;
                std::memcpy(&have, reinterpret_cast<const void*>(obj), 4);
                if (have == static_cast<uint32_t>(nvsync)) continue;
                nxrt::mem::protect(obj, 4, nxrt::mem::Prot::RW);
                const uint32_t v = static_cast<uint32_t>(nvsync);
                std::memcpy(reinterpret_cast<void*>(obj), &v, 4);
            }
        }).detach();
    }
    // [xc2] fps_follow (default on): the step follows the *measured* display interval, never below the target - the game's own limiter waits
    // interval x period x 0.997, so a frame that misses the target shows up in the recent average and raises the step: the game keeps real
    // time instead of running slow (NS1's xc2_rate_store does the same with a 5-frame average, at most 1/15 s).
    // Uses lock-free frame_times_recent (last 8 frames, ignoring loading stalls > 250 ms) instead of FrameLimiter::stats() (which locked and
    // sorted an 8192-frame ring 250 times/s), and only re-applies RW protection when the loader actually restored RO on that page.
    if (!nxrt::config_get_bool("xc2", "fps_follow", true) || !limiter) return;
    const double target = 1.0 / static_cast<double>(fps);
    std::thread([period_addr, target, nvsync] {
        float last = static_cast<float>(target / static_cast<double>(nvsync));
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
            float recent[8];
            const size_t n = nxrt::frame_times_recent(recent, 8);
            if (n < 2) continue;
            double sum = 0.0;
            size_t cnt = 0;
            for (size_t i = 0; i < n; ++i) {
                if (recent[i] > 0.0f && recent[i] < 250.0f) {
                    sum += static_cast<double>(recent[i]);
                    ++cnt;
                }
            }
            if (cnt == 0) continue;
            double step = (std::max)(target, (sum / static_cast<double>(cnt)) / 1000.0);
            step = (std::min)(step, 1.0 / 15.0);
            const float p = static_cast<float>(step / static_cast<double>(nvsync));
            if (std::fabs(p - last) <= 1e-5f) continue;
            MEMORY_BASIC_INFORMATION mbi{};
            if (VirtualQuery(reinterpret_cast<const void*>(period_addr), &mbi, sizeof mbi) != sizeof mbi || mbi.State != MEM_COMMIT) continue;
            const DWORD prot = mbi.Protect & 0xFF;
            if (prot != PAGE_READWRITE && prot != PAGE_EXECUTE_READWRITE) {
                if (!nxrt::mem::protect(period_addr, 4, nxrt::mem::Prot::RW)) continue;
            }
            std::memcpy(reinterpret_cast<void*>(period_addr), &p, 4);
            last = p;
        }
    }).detach();
}

// [xc2] frame_boundary = 1 (default true): drive play-mode frame pacing and low-latency markers
// from retail 3.0.1 ml::DevGraphNx::renderSyncSys (main+0xb8eaa0; 60 Hz, 1:1 with present).
void arm_frame_boundary(uint64_t main_base) {
    if (!nxrt::config_get_bool("xc2", "frame_boundary", true)) return;
    static std::atomic<bool> first{false};
    const uint32_t h = nxrt::hook_add_entry(main_base + 0xb8eaa0, [](Ctx *c, uint64_t, void *) -> int {
        if (!first.exchange(true, std::memory_order_relaxed)) {
            NXLOG_I("xc2", "frame_boundary: first boundary tick at main+0xb8eaa0 (lr=0x%llx)",
                    static_cast<unsigned long long>(c->x[30]));
        }
        tick_fps_follow_301();
        nxrt::play::frame_boundary_tick();
        return 0;
    });
    NXLOG_I("xc2", "frame_boundary = 1: armed at main+0xb8eaa0 (hook %u)", h);
}

}  // namespace xc2::fps
