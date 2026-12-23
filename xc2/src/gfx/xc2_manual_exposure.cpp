// SPDX-License-Identifier: GPL-3.0-or-later
#include "gfx/xc2_manual_exposure.h"

#include <atomic>
#include <cstdint>
#include <cstring>

#include "nxrt/dispatch.h"
#include "nxrt/hooks.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"

namespace {

// Retail 3.0.1 manual-exposure ring-buffer clear fix (Issue #113):
// Cutscenes and minigames (e.g. Tiger! Tiger!, Indol cutscenes) lock manual exposure each tick via
// f_710085f420(env, val), which writes `back->ovr = 1` (+12) and `back->val = val` (+16) into the
// write slot `*(env + 1776)`. When the render env-update pass (f_71007e1160 via virtual thunk
// main+0x7b02c0) consumes `front->ovr == 1` (`*(env + 1768)`), it clears BOTH `front->ovr = 0` AND
// `back->ovr = 0` (unlike neighbouring override flags at +268/+388 which only clear `front`). When
// `front != back` in the multi-buffered env ring, clearing `back->ovr` erases the game thread's
// next-frame override for 4 consecutive frames, making exposure oscillate 4 frames locked / 4 frames
// auto-adapting (an 8-frame whole-screen brightness flicker). Preserve `back->ovr = 1` across
// main+0x7b02c0 whenever `front != back` and both were 1 before the call.
static nxrt::GuestFn g_orig_7b02c0 = nullptr;
// How many times the game has asked for manual exposure (f_710085f420, the per-tick lock that writes back->ovr = 1).
// The env-update wrapper only restores the back flag while this keeps moving: a lock that has stopped being written is a
// lock the game has released, and restoring it then pins the exposure at the minigame's value (issue #185).
static std::atomic<uint32_t> g_manual_exposure_writes{0};

static void wrap_env_update_7b02c0(::Ctx* c) {
    // Fast-path: outside manual-exposure cutscenes/minigames, f_710085f420 is not writing, so skip the 4-slot probe completely.
    static std::atomic<uint32_t> last_consume_writes{0};
    const uint32_t writes_before = g_manual_exposure_writes.load(std::memory_order_relaxed);
    const uint32_t seen = last_consume_writes.load(std::memory_order_relaxed);
    if (writes_before == seen) {
        if (g_orig_7b02c0) g_orig_7b02c0(c);
        return;
    }

    uint64_t saved_back[4] = {};
    if (c && c->x[0] && nxrt::mem::is_mapped(c->x[0] + 16, 8)) {
        uint64_t mgr = 0;
        std::memcpy(&mgr, reinterpret_cast<const void*>(c->x[0] + 16), 8);
        if (mgr && nxrt::mem::is_mapped(mgr + 288, 32)) {
            for (int s = 0; s < 4; ++s) {
                uint64_t env = 0;
                std::memcpy(&env, reinterpret_cast<const void*>(mgr + 288 + s * 8), 8);
                if (!env || !nxrt::mem::is_mapped(env + 1768, 16)) continue;
                uint64_t front = 0, back = 0;
                std::memcpy(&front, reinterpret_cast<const void*>(env + 1768), 8);
                std::memcpy(&back, reinterpret_cast<const void*>(env + 1776), 8);
                if (!front || !back || front == back) continue;
                if (!nxrt::mem::is_mapped(front + 12, 1) || !nxrt::mem::is_mapped(back + 12, 1)) continue;
                uint8_t f_ovr = 0, b_ovr = 0;
                std::memcpy(&f_ovr, reinterpret_cast<const void*>(front + 12), 1);
                std::memcpy(&b_ovr, reinterpret_cast<const void*>(back + 12), 1);
                if (f_ovr == 1 && b_ovr == 1) saved_back[s] = back;
            }
        }
    }
    // The trace of "the game still wants manual exposure" is a call count, not a value in the ring: the lock function
    // (main+0x85f420) is called directly from the game's own code, so only a lift-time entry hook sees it (sites-main.txt),
    // and its value (+16) stays at one number for the whole minigame. See #185.
    if (g_orig_7b02c0) g_orig_7b02c0(c);
    // Restore the back flag only while the game is still writing the lock. A lock that stopped being written is one the game
    // has released; restoring it then makes the ring carry it forever and pins the exposure at the minigame's value (#185).
    last_consume_writes.store(writes_before, std::memory_order_relaxed);
    static std::atomic<bool> logged_once{false};
    for (int s = 0; s < 4; ++s) {
        if (!saved_back[s]) continue;
        uint8_t cur = 0;
        std::memcpy(&cur, reinterpret_cast<const void*>(saved_back[s] + 12), 1);
        if (cur == 0) {
            const uint8_t one = 1;
            std::memcpy(reinterpret_cast<void*>(saved_back[s] + 12), &one, 1);
            if (!logged_once.exchange(true, std::memory_order_relaxed)) {
                NXLOG_I("xc2", "manual_exposure: preserved back-buffer override flag against front-consume clear (#113)");
            }
        }
    }
}

}  // namespace

namespace xc2::exposure {

void arm_301(uint64_t main_base) {
    g_orig_7b02c0 = nxrt::fn_lookup(main_base + 0x7b02c0ull);
    if (g_orig_7b02c0) {
        nxrt::fn_register(main_base + 0x7b02c0ull, wrap_env_update_7b02c0);
        NXLOG_I("xc2", "manual_exposure: wrapped retail 3.0.1 env-update thunk at main+0x7b02c0 (#113)");
    }
    // The game's per-tick manual-exposure lock (f_710085f420): counted so the wrapper can tell a lock that is still being
    // written from one it has already released (issue #185).
    const uint32_t h = nxrt::hook_add_entry(main_base + 0x85f420ull, [](Ctx*, uint64_t, void*) -> int {
        g_manual_exposure_writes.fetch_add(1, std::memory_order_relaxed);
        return 0;
    });
    NXLOG_I("xc2", "manual_exposure: counting the per-tick lock at main+0x85f420 (hook %u)", h);
}

}  // namespace xc2::exposure
