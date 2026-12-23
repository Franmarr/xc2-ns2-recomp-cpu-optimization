// SPDX-License-Identifier: GPL-3.0-or-later
// Site hooks (hooks.h): nx_site_inline / nx_site_midhook / nx_hook_entry, the runtime half of the lifter's site lists.
// Design: an immutable snapshot (address -> hooks of each kind) published through an atomic pointer. Registration copies the snapshot,
// edits the copy and publishes it; retired snapshots stay allocated until hooks_clear() because a guest thread may still be reading one.
// The call path takes no lock. The site-list scheme the lifted callouts come from is ssbu-recomp's tools/lifter/relift_sites.py (via
// recomp nxrecomp/program.py load_sites); nothing of ssbu's code is used here.
#include "nxrt/hooks.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "nxrt/log.h"
#include "nxrt/tl_counts.h"

namespace nxrt {
namespace {

constexpr uint32_t kFastHookSlots = 512;
struct HookSiteCountTag {};
struct HookCallCountTag {};

struct Hook {
    uint32_t id = 0;
    uint32_t slot = kFastHookSlots;
    HookKind kind = HookKind::Inline;
    uint64_t addr = 0;
    InlineHookFn inl = nullptr;
    SiteHookFn site = nullptr;
    void* user = nullptr;
    std::atomic<uint64_t> calls{0};  // fallback when slot >= kFastHookSlots
};

// Flat POD entry stored directly in Chain so the hot dispatch path does not chase std::shared_ptr<Hook> pointers.
struct ChainEntry {
    uint32_t id = 0;
    uint32_t slot = kFastHookSlots;
    InlineHookFn inl = nullptr;
    SiteHookFn site = nullptr;
    void* user = nullptr;
    std::atomic<uint64_t>* fallback_calls = nullptr;
};

struct Chain {
    std::vector<ChainEntry> inl, mid, entry;
};
struct Snapshot {
    std::unordered_map<uint64_t, Chain> map;
    struct FastSlot {
        uint64_t addr = 0;
        const Chain* chain = nullptr;
    };
    static constexpr size_t kFastMask = 511;
    FastSlot fast[kFastMask + 1] = {};
    bool fast_ok = false;

    Snapshot() = default;
    Snapshot(const Snapshot& o) : map(o.map) { rebuild_fast(); }

    static size_t hash_addr(uint64_t a) {
        a ^= a >> 33;
        a *= 0xff51afd7ed558ccdull;
        a ^= a >> 33;
        return static_cast<size_t>(a);
    }
    void rebuild_fast() {
        for (FastSlot& s : fast) s = {};
        if (map.size() * 2 > (kFastMask + 1)) { fast_ok = false; return; }
        for (const auto& kv : map) {
            for (size_t i = hash_addr(kv.first) & kFastMask;; i = (i + 1) & kFastMask) {
                if (!fast[i].chain) {
                    fast[i] = {kv.first, &kv.second};
                    break;
                }
            }
        }
        fast_ok = true;
    }
    const Chain* find_chain(uint64_t addr) const {
        if (fast_ok) {
            for (size_t i = hash_addr(addr) & kFastMask;; i = (i + 1) & kFastMask) {
                const FastSlot& sl = fast[i];
                if (!sl.chain) return nullptr;
                if (sl.addr == addr) return sl.chain;
            }
        }
        auto it = map.find(addr);
        return it == map.end() ? nullptr : &it->second;
    }
};

std::mutex g_write;
std::atomic<const Snapshot*> g_snap{nullptr};
std::vector<std::unique_ptr<const Snapshot>> g_retired;          // owns every published snapshot (the current one is the last)
std::vector<std::shared_ptr<Hook>> g_all;                        // active hooks by registration order, for hook_calls / counting
std::vector<std::shared_ptr<Hook>> g_retired_hooks;              // removed hooks kept alive until hooks_clear for retired snapshots
uint32_t g_next_id = 1;
uint32_t g_next_slot = 0;                                        // monotonic per-hook TlCounts slot, reset only on hooks_clear
TlCounts<3, HookSiteCountTag> g_site_calls;
TlCounts<kFastHookSlots, HookCallCountTag> g_hook_calls;

std::vector<ChainEntry>& chain_of(Chain& c, HookKind k) {
    return k == HookKind::Inline ? c.inl : k == HookKind::Mid ? c.mid : c.entry;
}
const std::vector<ChainEntry>& chain_of(const Chain& c, HookKind k) {
    return k == HookKind::Inline ? c.inl : k == HookKind::Mid ? c.mid : k == HookKind::Entry ? c.entry : c.entry;
}

void publish(std::unique_ptr<Snapshot> s) {
    s->rebuild_fast();
    const Snapshot* raw = s.get();
    g_retired.push_back(std::move(s));
    g_snap.store(raw, std::memory_order_release);
}

uint32_t add(HookKind kind, uint64_t addr, InlineHookFn inl, SiteHookFn site, void* user) {
    if (!(kind == HookKind::Inline ? inl != nullptr : site != nullptr)) return 0;
    std::lock_guard<std::mutex> lk(g_write);
    auto h = std::make_shared<Hook>();
    h->id = g_next_id++;
    h->slot = g_next_slot < kFastHookSlots ? g_next_slot++ : kFastHookSlots;
    h->kind = kind;
    h->addr = addr;
    h->inl = inl;
    h->site = site;
    h->user = user;
    const Snapshot* cur = g_snap.load(std::memory_order_relaxed);
    auto next = cur ? std::make_unique<Snapshot>(*cur) : std::make_unique<Snapshot>();
    chain_of(next->map[addr], kind).push_back(ChainEntry{h->id, h->slot, h->inl, h->site, h->user, &h->calls});
    publish(std::move(next));
    g_all.push_back(h);
    return h->id;
}

}  // namespace

uint32_t hook_add_inline(uint64_t addr, InlineHookFn fn, void* user) { return add(HookKind::Inline, addr, fn, nullptr, user); }
uint32_t hook_add_mid(uint64_t addr, SiteHookFn fn, void* user) { return add(HookKind::Mid, addr, nullptr, fn, user); }
uint32_t hook_add_entry(uint64_t addr, SiteHookFn fn, void* user) { return add(HookKind::Entry, addr, nullptr, fn, user); }

bool hook_remove(uint32_t id) {
    std::lock_guard<std::mutex> lk(g_write);
    std::shared_ptr<Hook> victim;
    for (auto& h : g_all)
        if (h->id == id) { victim = h; break; }
    if (!victim) return false;
    const Snapshot* cur = g_snap.load(std::memory_order_relaxed);
    auto next = std::make_unique<Snapshot>(*cur);
    auto it = next->map.find(victim->addr);
    if (it != next->map.end()) {
        auto& v = chain_of(it->second, victim->kind);
        for (size_t i = 0; i < v.size(); i++)
            if (v[i].id == id) { v.erase(v.begin() + static_cast<ptrdiff_t>(i)); break; }
        if (it->second.inl.empty() && it->second.mid.empty() && it->second.entry.empty()) next->map.erase(it);
    }
    publish(std::move(next));
    for (size_t i = 0; i < g_all.size(); i++)
        if (g_all[i]->id == id) {
            g_retired_hooks.push_back(std::move(g_all[i]));
            g_all.erase(g_all.begin() + static_cast<ptrdiff_t>(i));
            break;
        }
    return true;
}

size_t hook_count() {
    std::lock_guard<std::mutex> lk(g_write);
    return g_all.size();
}

size_t hook_count_at(uint64_t addr, HookKind kind) {
    const Snapshot* s = g_snap.load(std::memory_order_acquire);
    if (!s) return 0;
    const Chain* ch = s->find_chain(addr);
    return ch ? chain_of(*ch, kind).size() : 0;
}

uint64_t hook_calls(uint32_t id) {
    std::lock_guard<std::mutex> lk(g_write);
    for (auto& h : g_all)
        if (h->id == id)
            return h->slot < kFastHookSlots ? g_hook_calls.sum(h->slot) : h->calls.load(std::memory_order_relaxed);
    return 0;
}

uint64_t hook_site_calls(HookKind kind) { return g_site_calls.sum(static_cast<size_t>(kind)); }

void hooks_clear() {
    std::lock_guard<std::mutex> lk(g_write);
    g_snap.store(nullptr, std::memory_order_release);
    g_retired.clear();
    g_all.clear();
    g_retired_hooks.clear();
    g_next_slot = 0;
    g_site_calls.clear();
    g_hook_calls.clear();
}

}  // namespace nxrt

extern "C" {

void nx_site_inline(Ctx* c, uint64_t addr) {
    nxrt::g_site_calls.add(0);
    const nxrt::Snapshot* s = nxrt::g_snap.load(std::memory_order_acquire);
    if (!s) return;
    const nxrt::Chain* ch = s->find_chain(addr);
    if (!ch) return;
    for (const nxrt::ChainEntry& e : ch->inl) {
        if (e.slot < nxrt::kFastHookSlots) nxrt::g_hook_calls.add(e.slot);
        else e.fallback_calls->fetch_add(1, std::memory_order_relaxed);
        e.inl(c, addr, e.user);
    }
}

static int run_chain(Ctx* c, uint64_t addr, nxrt::HookKind kind) {
    nxrt::g_site_calls.add(static_cast<size_t>(kind));
    const nxrt::Snapshot* s = nxrt::g_snap.load(std::memory_order_acquire);
    if (!s) return 0;
    const nxrt::Chain* ch = s->find_chain(addr);
    if (!ch) return 0;
    for (const nxrt::ChainEntry& e : nxrt::chain_of(*ch, kind)) {
        if (e.slot < nxrt::kFastHookSlots) nxrt::g_hook_calls.add(e.slot);
        else e.fallback_calls->fetch_add(1, std::memory_order_relaxed);
        if (e.site(c, addr, e.user)) return 1;
    }
    return 0;
}

int nx_site_midhook(Ctx* c, uint64_t addr) { return run_chain(c, addr, nxrt::HookKind::Mid); }
int nx_hook_entry(Ctx* c, uint64_t addr) { return run_chain(c, addr, nxrt::HookKind::Entry); }

}  // extern "C"
