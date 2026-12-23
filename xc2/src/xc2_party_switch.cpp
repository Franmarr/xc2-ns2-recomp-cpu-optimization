// SPDX-License-Identifier: GPL-3.0-or-later
// On-the-fly party Driver/Blade leader switching for Xenoblade Chronicles 2 (Switch 2 Edition 3.0.1).
//
// Field mode:  Cycles active Drivers (slots 0..2) or Blades (Driver -> Blade 0..2 -> Driver) via PartyChangeRequest.
// Battle mode: Performs live Driver handoff by rotating save_data controlOrder pairs (1,2)/(3,4)/(5,6), swapping
//              PlayerCtrl <-> AICtrl and control slots, preserving target lock, and syncing Special & Blade HUDs.

#include "xc2_party_switch.h"

#include "xc2_game_state.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>

#include "nxrt/config.h"
#include "nxrt/dispatch.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"
#include "nxrt/services_api.h"

#include "xc2_prompts.h"

namespace xc2::party {
namespace {

// ---- module state ---------------------------------------------------------------------------------------------------

uint64_t g_main_base = 0;
std::atomic<bool> g_enabled{false};       // [xc2] party_switch (default off); F1 toggles live via sync_enabled()
std::atomic<bool> g_ever_enabled{false};  // once enabled in this session, keep battle HUD hooks checking live party slot
std::atomic<uint64_t> g_enabled_cgen{0};
std::mutex g_cfg_mu;

bool refresh_enabled_from_config() {
    const uint64_t cgen = nxrt::config_generation();
    if (cgen == g_enabled_cgen.load(std::memory_order_acquire)) {
        return g_enabled.load(std::memory_order_relaxed);
    }
    std::lock_guard<std::mutex> lk(g_cfg_mu);
    const uint64_t cur = nxrt::config_generation();
    const bool on = nxrt::config_get_bool("xc2", "party_switch", false);
    g_enabled.store(on, std::memory_order_relaxed);
    if (on) g_ever_enabled.store(true, std::memory_order_relaxed);
    g_enabled_cgen.store(cur, std::memory_order_release);
    return on;
}
std::atomic<int> g_cycle_req{0};
std::atomic<bool> g_chord_ready{false};
std::atomic<bool> g_lb_held{false};
std::atomic<bool> g_rb_held{false};
std::atomic<bool> g_hud_active{false};
std::atomic<uint64_t> g_hud_ids_packed{0};
int g_suppress_tm_reset_frames = 0;
bool g_arts_palette_hidden = false;
int g_orphan_check_countdown = 0;
PreBattleLeader g_pre_battle;   // the field leader, refreshed every check outside battle
bool g_battle_seen = false;     // a battle was seen since the last field check
bool g_was_enabled = false;
std::atomic<bool> g_restore_pending{false};  // turned off while a Blade may still lead; cleared once stock state is back

nxrt::GuestFn g_orig_game_applet_update = nullptr;  // 0x149250
nxrt::GuestFn g_orig_tm_on_reset = nullptr;         // 0x338170
nxrt::GuestFn g_orig_special_hud_on_msg = nullptr;  // 0x4f5570
nxrt::GuestFn g_orig_blade_hud_binder = nullptr;    // 0x3ab7b0
nxrt::GuestFn g_orig_blade_name_binder = nullptr;   // 0x3b1580

// ---- guest memory helpers & state probes (xc2_game_state) ----------------------------------------------------------

using game::deref_ptr;
using game::deref_ptr2;
using game::GameMode;
using game::is_event_active;
using game::query_game_mode;
using game::queued_party_tasks;
using game::read_guest;
using game::request_buffer_below_sp;
using game::write_guest;

// The + main menu does not pause GameMain, so it is detected through its UI windows (kinds 0x5f / 0x60, which get a new
// window id every time the menu opens). Updated once per GameApplet tick by update_game_menu_state().
bool g_game_menu_open = false;

bool is_cycle_state_ready(bool log_reason) {
    if (!g_main_base) return false;

    const game::FieldState fs = game::field_state();
    if (fs.block == game::FieldBlock::MercAssault) {
        if (log_reason) NXLOG_I("party", "cycle skipped: Mercenary Assault in progress");
        return false;
    }
    if (g_game_menu_open) {
        if (log_reason) NXLOG_I("party", "cycle skipped: main menu open");
        return false;
    }
    switch (fs.block) {
    case game::FieldBlock::NoGameState:
        if (log_reason) NXLOG_I("party", "cycle skipped: game state not active");
        return false;
    case game::FieldBlock::GameStatePaused:
        if (log_reason)
            NXLOG_I("party", "cycle skipped: game state active=%u paused=%u", fs.state_active, fs.state_paused);
        return false;
    case game::FieldBlock::Event:
        if (log_reason) NXLOG_I("party", "cycle skipped: event/cutscene active");
        return false;
    case game::FieldBlock::PartyMgrMissing:
        if (log_reason) NXLOG_I("party", "cycle skipped: party manager not ready");
        return false;
    case game::FieldBlock::PartyMgrLocked:
        if (log_reason) NXLOG_I("party", "cycle skipped: party manager locked");
        return false;
    default:
        return true;
    }
}

int get_battle_player_party_slot() {
    if (!g_main_base) return 0;
    const uint64_t bm = deref_ptr2(g_main_base + 0xe65000ull + 3416ull);
    const uint64_t pm = deref_ptr(g_main_base + 0xf26000ull + 2672ull);
    if (!bm || !pm) return 0;
    uint64_t player_h = ~0ull;
    if (!read_guest(bm + 16ull, player_h) || player_h == ~0ull) return 0;
    for (int s = 0; s < 3; ++s) {
        uint64_t slot_h = ~0ull;
        if (read_guest(pm + 16ull + static_cast<uint64_t>(s) * 80ull, slot_h) && slot_h == player_h) {
            return s;
        }
    }
    return 0;
}

// The Blade Diamond lays out a Driver's reserve Blades around the active-Blade index cached per party slot at battle
// start (table at main+0x10710f0, entry +20 + slot*4; f_710031dcd0 reads it). A live battle switch makes the game wipe
// all three entries to -1, so they are put back afterwards; otherwise the Diamond draws the reserves in a different
// order than the D-pad uses.
struct BladeUiCache {
    int32_t idx[3] = {-1, -1, -1};
};

uint64_t blade_ui_cache_table() {
    return g_main_base ? deref_ptr(g_main_base + 0x1071000ull + 240ull) : 0;
}

BladeUiCache read_blade_ui_cache() {
    BladeUiCache out;
    if (const uint64_t tbl = blade_ui_cache_table()) {
        for (int s = 0; s < 3; ++s) read_guest(tbl + 20ull + static_cast<uint64_t>(s) * 4ull, out.idx[s]);
    }
    return out;
}

int restore_blade_ui_cache(const BladeUiCache& saved) {
    const uint64_t tbl = blade_ui_cache_table();
    if (!tbl) return 0;
    int restored = 0;
    for (int s = 0; s < 3; ++s) {
        const uint64_t at = tbl + 20ull + static_cast<uint64_t>(s) * 4ull;
        int32_t now = 0;
        if (saved.idx[s] >= 0 && read_guest(at, now) && now < 0 && write_guest(at, saved.idx[s])) ++restored;
    }
    return restored;
}

bool is_blade_ui_cache_invalid(uint32_t party_slot) {
    if (!g_main_base || party_slot >= 3u) return false;
    const uint64_t tbl = deref_ptr(g_main_base + 0x1071000ull + 240ull);
    uint32_t val = 0;
    return tbl && read_guest(tbl + 20ull + static_cast<uint64_t>(party_slot) * 4ull, val) && val == ~0u;
}

uint64_t read_actor_target_handle(uint64_t actor) {
    const uint64_t comp = actor ? deref_ptr(actor + 104ull) : 0;
    const uint64_t tgt_ptr = comp ? deref_ptr(comp + 24ull) : 0;
    uint64_t tgt = ~0ull;
    return (tgt_ptr && read_guest(tgt_ptr, tgt)) ? tgt : ~0ull;
}

// ---- HUD & TargetManager hooks --------------------------------------------------------------------------------------

void wrap_tm_on_reset(::Ctx* c) {
    if (g_suppress_tm_reset_frames > 0) {
        NXLOG_I("party", "suppressed TargetManager::onReset during live battle switch");
        return;
    }
    if (g_orig_tm_on_reset) g_orig_tm_on_reset(c);
}

// Shared wrapper for bottom-left Blade Switch diamond virtual binders (0x3ab7b0 flag@+17, 0x3b1580 flag@+16).
// Retargets party_slot 0 to the currently controlled Driver. The battle switch puts the cached anchor back
// (restore_blade_ui_cache); only when f_710031dcd0(target_slot) is still -1 does the binder fall back to the live active
// Blade index, which would otherwise hide/shift the reserve Blades off the diamond.
// Stock play always controls party slot 0, so with the feature off and no live switch in effect the binder runs as is.
void wrap_blade_binder_common(::Ctx* c, nxrt::GuestFn orig, uint64_t flag_offset) {
    if (!g_enabled.load(std::memory_order_relaxed) && !g_ever_enabled.load(std::memory_order_relaxed)) {
        if (orig) orig(c);
        return;
    }
    uint64_t obj = 0;
    bool patched_slot = false;
    bool patched_flag = false;
    uint8_t orig_flag = 0;
    const int ps = get_battle_player_party_slot();
    const bool touch = g_enabled.load(std::memory_order_relaxed) || ps > 0;
    if (touch && c && c->x[0]) {
        obj = c->x[0];
        uint32_t orig_slot = 0;
        if (read_guest(obj + 8ull, orig_slot) && read_guest(obj + flag_offset, orig_flag)) {
            uint32_t target_slot = orig_slot;
            if (orig_slot == 0u && ps > 0 && ps < 3) {
                target_slot = static_cast<uint32_t>(ps);
                patched_slot = write_guest(obj + 8ull, target_slot);
            }
            if ((orig_flag & 1u) != 0 && is_blade_ui_cache_invalid(target_slot)) {
                const uint8_t no_flag = static_cast<uint8_t>(orig_flag & ~1u);
                patched_flag = write_guest(obj + flag_offset, no_flag);
            }
        }
    }
    if (orig) orig(c);
    if (patched_flag) write_guest(obj + flag_offset, orig_flag);
    if (patched_slot) {
        const uint32_t zero = 0u;
        write_guest(obj + 8ull, zero);
    }
}
void wrap_blade_hud_binder(::Ctx* c) {
    wrap_blade_binder_common(c, g_orig_blade_hud_binder, 17ull);
}

void wrap_blade_name_binder(::Ctx* c) {
    wrap_blade_binder_common(c, g_orig_blade_name_binder, 16ull);
}

// Remaps UI window 0x3e Special prompt messages (0x101 show, 0x102 hide, 0x103 update) so the currently
// controlled Driver always owns Widget 0 (Bottom/A) and AI allies own Widgets 1 (Left/ZL) and 2 (Right/ZR).
void wrap_special_hud_on_msg(::Ctx* c) {
    if (!g_enabled.load(std::memory_order_relaxed) && !g_ever_enabled.load(std::memory_order_relaxed)) {
        if (g_orig_special_hud_on_msg) g_orig_special_hud_on_msg(c);
        return;
    }
    uint64_t msg_addr = 0;
    uint16_t orig_slot = 0;
    bool patched = false;
    if (c && c->x[1]) {
        msg_addr = c->x[1];
        uint16_t msg_id = 0;
        if (read_guest(msg_addr, msg_id) && (msg_id == 0x101u || msg_id == 0x102u || msg_id == 0x103u) &&
            read_guest(msg_addr + 8ull, orig_slot)) {
            const uint16_t new_slot = remap_special_hud_slot(get_battle_player_party_slot(), orig_slot);
            if (new_slot != orig_slot) {
                patched = write_guest(msg_addr + 8ull, new_slot);
            }
        }
    }
    if (g_orig_special_hud_on_msg) g_orig_special_hud_on_msg(c);
    if (patched) write_guest(msg_addr + 8ull, orig_slot);
}

void rebind_special_hud_portraits(::Ctx* c, int player_slot, uint64_t scratch_buf) {
    if (player_slot < 0 || player_slot >= 3 || !scratch_buf || !nxrt::mem::is_mapped(scratch_buf, 0x80)) return;
    c->x[0] = 0x3eu;
    nxrt::dispatch_call(c, g_main_base + 0x3e1300ull);  // getUiWindowId(0x3e)
    const uint32_t win_id = static_cast<uint32_t>(c->x[0]);
    if (win_id == 0u || win_id == ~0u) return;

    static const char* const kFaceNames[3] = {
        "IMG_combo_req2_face@01",
        "IMG_combo_req2_face@02",
        "IMG_combo_req2_face@03",
    };
    const uint64_t handle_buf = scratch_buf;
    const uint64_t name_buf = scratch_buf + 0x40ull;
    for (int w = 0; w < 3; ++w) {
        std::memcpy(reinterpret_cast<void*>(name_buf), kFaceNames[w], 23);
        std::memset(reinterpret_cast<void*>(handle_buf), 0, 0x30);
        c->x[0] = handle_buf;
        c->x[1] = win_id;
        c->x[2] = name_buf;
        nxrt::dispatch_call(c, g_main_base + 0x789200ull);  // openUiObjectByName

        uint64_t obj_ptr = 0;
        uint32_t obj_id = 0;
        if (read_guest(handle_buf + 8ull, obj_ptr) && read_guest(handle_buf + 16ull, obj_id) &&
            obj_ptr != 0 && obj_id != 0u) {
            c->x[0] = obj_id;
            c->x[1] = 0x28u;
            c->x[2] = special_hud_portrait_slot(player_slot, w);
            c->x[3] = 0u;
            nxrt::dispatch_call(c, g_main_base + 0x3a9f90ull);  // bindPartyDriverPortrait
        }
        c->x[0] = handle_buf;
        nxrt::dispatch_call(c, g_main_base + 0x7892a0ull);  // closeUiObjectHandle
    }
}

void invalidate_special_hud_cache() {
    const uint64_t cm = deref_ptr2(g_main_base + 0xe65000ull + 3544ull);
    if (!cm) return;
    for (uint64_t s = 0; s < 3ull; ++s) {
        const uint64_t slot_ptr = cm + 0x14108ull + s * 0x148ull;
        uint16_t fl = 0;
        if (!read_guest(slot_ptr + 325ull, fl)) continue;
        const uint16_t zero16 = 0u;
        write_guest(slot_ptr + 322ull, zero16);
        fl &= static_cast<uint16_t>(~0x0030u);
        write_guest(slot_ptr + 325ull, fl);
    }
}

void refresh_special_hud_on_switch(::Ctx* c, uint64_t scratch_buf) {
    if (!c || !g_main_base) return;
    rebind_special_hud_portraits(c, get_battle_player_party_slot(), scratch_buf);
    invalidate_special_hud_cache();
}

// ---- battle live Driver switch --------------------------------------------------------------------------------------

struct BattlePartySnapshot {
    uint64_t entry_addr[3] = {};
    uint64_t slot_handle[3] = {~0ull, ~0ull, ~0ull};
    uint16_t drv_id[3] = {};
    uint16_t ctrl_ord[3] = {};
    uint16_t blade_ord[3] = {};
    bool alive[3] = {};
    int active = 0;
    int cur_slot = -1;
};

struct ControlTransferResult {
    int32_t ctrl_idx_old = -1;
    int32_t ctrl_idx_new = -1;
    bool swapped_ctrl_comp = false;
};

bool is_chain_or_special_override(::Ctx* c) {
    const uint64_t chain_mgr = deref_ptr2(g_main_base + 0xe65000ull + 3576ull);
    if (!chain_mgr) return false;
    c->x[0] = chain_mgr;
    c->x[1] = 0u;
    nxrt::dispatch_call(c, g_main_base + 0x024fa0ull);  // isChainOrSpecialOverride(0)
    return (c->x[0] & 1ull) != 0;
}

uint64_t lookup_actor(::Ctx* c, uint64_t handle) {
    if (handle == ~0ull) return 0;
    c->x[0] = handle;
    nxrt::dispatch_call(c, g_main_base + 0x6335f0ull);
    return c->x[0];
}

uint64_t lookup_battle_actor(::Ctx* c, uint64_t btl_actor_list, uint64_t handle) {
    if (!btl_actor_list || handle == ~0ull) return 0;
    c->x[0] = btl_actor_list;
    c->x[1] = handle;
    nxrt::dispatch_call(c, g_main_base + 0x07b280ull);  // findBattleActor
    return c->x[0];
}

void snapshot_battle_party(::Ctx* c, uint64_t btl_actor_list, BattlePartySnapshot& out) {
    for (int s = 0; s < 3; ++s) {
        c->x[0] = static_cast<uint64_t>(s);
        c->x[1] = 0u;
        nxrt::dispatch_call(c, g_main_base + 0x298f10ull);  // getPartySlotInfo(s, 0)
        out.entry_addr[s] = c->x[0];
        if (!out.entry_addr[s] || !nxrt::mem::is_mapped(out.entry_addr[s], 6)) break;
        read_guest(out.entry_addr[s] + 0ull, out.drv_id[s]);
        read_guest(out.entry_addr[s] + 2ull, out.ctrl_ord[s]);
        read_guest(out.entry_addr[s] + 4ull, out.blade_ord[s]);
        if (out.drv_id[s] == 0u) break;

        out.active = s + 1;
        if (out.ctrl_ord[s] == 1u || out.blade_ord[s] == 1u) out.cur_slot = s;

        c->x[0] = static_cast<uint64_t>(s);
        c->x[1] = 0u;
        nxrt::dispatch_call(c, g_main_base + 0x316440ull);  // getPartySlotHandle(s, 0)
        out.slot_handle[s] = c->x[0];

        const uint64_t ba = lookup_battle_actor(c, btl_actor_list, out.slot_handle[s]);
        if (ba) {
            c->x[0] = ba;
            nxrt::dispatch_call(c, g_main_base + 0x02ab50ull);  // isInBattle
            const bool in_btl = (c->x[0] & 1ull) != 0;
            c->x[0] = ba;
            c->x[1] = 0u;
            nxrt::dispatch_call(c, g_main_base + 0x02cd80ull);  // isDead/KO
            const bool is_dead = (c->x[0] & 1ull) != 0;
            c->x[0] = ba;
            nxrt::dispatch_call(c, g_main_base + 0x02f8d0ull);  // isHidden/inactive
            const bool is_hidden = (c->x[0] & 1ull) != 0;
            out.alive[s] = in_btl && !is_dead && !is_hidden;
        }
    }
    if (out.cur_slot < 0 || out.cur_slot >= out.active) out.cur_slot = 0;
}

int invalidate_battle_actor_player_cache(::Ctx* c, uint64_t btl_actor_list, int active) {
    if (!btl_actor_list) return 0;
    int cleared = 0;
    for (int s = 0; s < active; ++s) {
        for (uint32_t kind = 0; kind < 2; ++kind) {
            c->x[0] = static_cast<uint64_t>(s);
            c->x[1] = kind;
            nxrt::dispatch_call(c, g_main_base + 0x316440ull);  // getPartySlotHandle(s, kind)
            const uint64_t ba = lookup_battle_actor(c, btl_actor_list, c->x[0]);
            uint64_t ba_flags = 0;
            if (ba && read_guest(ba + 3838ull, ba_flags)) {
                ba_flags &= ~0x300ull;
                write_guest(ba + 3838ull, ba_flags);
                ++cleared;
            }
        }
    }
    return cleared;
}

void set_actor_is_player(::Ctx* c, uint64_t actor, uint32_t is_player) {
    const uint64_t comp = actor ? deref_ptr(actor + 104ull) : 0;
    if (!comp) return;
    c->x[0] = comp;
    c->x[1] = is_player;
    nxrt::dispatch_call(c, g_main_base + 0x5f47a0ull);  // sets ActorComponent bit 10 (0x400 at +272)
}

ControlTransferResult transfer_battle_control(::Ctx* c,
                                              uint64_t old_h,
                                              uint64_t new_h,
                                              uint64_t old_actor,
                                              uint64_t new_actor,
                                              uint64_t old_behav,
                                              uint64_t new_behav) {
    ControlTransferResult res{};
    if (old_h == ~0ull || new_h == ~0ull) return res;

    // 1. Swap behavComp->ctrlComp (PlayerCtrl <-> AICtrl) so the new leader gets PlayerCtrl.
    uint64_t old_ctrl = 0, new_ctrl = 0;
    if (old_behav && new_behav &&
        read_guest(old_behav + 128ull, old_ctrl) && read_guest(new_behav + 128ull, new_ctrl) &&
        old_ctrl && new_ctrl && old_ctrl != new_ctrl) {
        write_guest(old_behav + 128ull, new_ctrl);
        write_guest(new_behav + 128ull, old_ctrl);
        res.swapped_ctrl_comp = true;
    }

    // 2. Swap live control slots in ControlManager and update both actors' controller slot indices.
    if (const uint64_t ctrl_mgr = deref_ptr(g_main_base + 0x1070000ull + 4048ull)) {
        c->x[0] = ctrl_mgr;
        c->x[1] = old_h;
        nxrt::dispatch_call(c, g_main_base + 0x31ff20ull);  // findControlSlot
        res.ctrl_idx_old = static_cast<int32_t>(static_cast<uint32_t>(c->x[0]));

        c->x[0] = ctrl_mgr;
        c->x[1] = new_h;
        nxrt::dispatch_call(c, g_main_base + 0x31ff20ull);
        res.ctrl_idx_new = static_cast<int32_t>(static_cast<uint32_t>(c->x[0]));

        if (res.ctrl_idx_old >= 0 && res.ctrl_idx_new >= 0 && res.ctrl_idx_old != res.ctrl_idx_new) {
            c->x[0] = ctrl_mgr;
            c->x[1] = static_cast<uint32_t>(res.ctrl_idx_old);
            c->x[2] = static_cast<uint32_t>(res.ctrl_idx_new);
            nxrt::dispatch_call(c, g_main_base + 0x31ffe0ull);  // swapControlSlots + event 0x0100001d
        }
    }

    c->x[0] = old_h;
    nxrt::dispatch_call(c, g_main_base + 0x6374e0ull);  // updateActorControllerSlot(old_h)
    c->x[0] = new_h;
    nxrt::dispatch_call(c, g_main_base + 0x6374e0ull);  // updateActorControllerSlot(new_h)

    set_actor_is_player(c, old_actor, 0u);
    set_actor_is_player(c, new_actor, 1u);
    nxrt::dispatch_call(c, g_main_base + 0x3964a0ull);  // notifyListeners()

    // 3. Ensure TargetManager switches its cached playerHandle (+168) to new_h before target restore.
    if (const uint64_t tm = deref_ptr(g_main_base + 0xe9a000ull + 568ull)) {
        uint64_t tm_pl = ~0ull;
        if (read_guest(tm + 168ull, tm_pl) && tm_pl != new_h) {
            c->x[0] = tm;
            nxrt::dispatch_call(c, g_main_base + 0x3381b0ull);  // TargetManager::onChangePlayer
        }
    }
    return res;
}

void preserve_battle_target(::Ctx* c,
                            uint64_t live_tgt,
                            uint64_t old_behav,
                            uint64_t new_behav,
                            uint64_t new_ba,
                            uint64_t btl_mgr) {
    if (live_tgt == ~0ull) return;
    if (old_behav) {
        c->x[0] = old_behav;
        c->x[1] = live_tgt;
        nxrt::dispatch_call(c, g_main_base + 0x5f5f30ull);  // setTargetHandle
    }
    if (new_behav) {
        c->x[0] = new_behav;
        c->x[1] = live_tgt;
        nxrt::dispatch_call(c, g_main_base + 0x5f5f30ull);
    }
    if (new_ba) {
        write_guest(new_ba + 288ull, live_tgt);
        write_guest(new_ba + 304ull, live_tgt);
    }
    if (btl_mgr) write_guest(btl_mgr + 24ull, live_tgt);
    c->x[0] = live_tgt;
    nxrt::dispatch_call(c, g_main_base + 0x31e900ull);  // setBattleCameraTarget
}

void cycle_battle_driver(::Ctx* c, CycleMode mode, uint64_t scratch_buf) {
    if (is_chain_or_special_override(c)) {
        NXLOG_I("party", "battle driver cycle skipped: chain/special override active");
        return;
    }

    nxrt::dispatch_call(c, g_main_base + 0x305d30ull);  // getControlActor()
    if (c->x[0] == ~0ull) {
        NXLOG_I("party", "battle driver cycle skipped: no controlled actor handle");
        return;
    }

    const uint64_t btl_actor_list = deref_ptr2(g_main_base + 0xe65000ull + 3536ull);
    BattlePartySnapshot snap{};
    snapshot_battle_party(c, btl_actor_list, snap);
    if (snap.active < 2) {
        NXLOG_I("party", "battle driver cycle skipped: only %d active driver(s)", snap.active);
        return;
    }

    const int next_slot = select_next_alive_driver(snap.cur_slot, snap.active, snap.alive, mode == CycleMode::NextDriver);
    if (next_slot < 0) {
        NXLOG_I("party", "battle driver cycle skipped: no other alive driver (cur_slot=%d alive=[%d,%d,%d])",
                snap.cur_slot, snap.alive[0] ? 1 : 0, snap.alive[1] ? 1 : 0, snap.alive[2] ? 1 : 0);
        return;
    }

    const uint64_t old_h = snap.slot_handle[snap.cur_slot];
    const uint64_t new_h = snap.slot_handle[next_slot];
    const uint64_t btl_mgr = deref_ptr2(g_main_base + 0xe65000ull + 3416ull);
    const uint64_t old_actor = lookup_actor(c, old_h);
    const uint64_t new_actor = lookup_actor(c, new_h);
    const uint64_t old_behav = old_actor ? deref_ptr(old_actor + 112ull) : 0;
    const uint64_t new_behav = new_actor ? deref_ptr(new_actor + 112ull) : 0;
    const uint64_t old_ba = lookup_battle_actor(c, btl_actor_list, old_h);
    const uint64_t new_ba = lookup_battle_actor(c, btl_actor_list, new_h);

    uint64_t live_tgt = read_actor_target_handle(old_actor);
    if (live_tgt == ~0ull && old_ba) read_guest(old_ba + 288ull, live_tgt);
    if (live_tgt == ~0ull && btl_mgr) read_guest(btl_mgr + 24ull, live_tgt);

    const BladeUiCache blade_ui = read_blade_ui_cache();

    uint16_t d_ord[3] = {}, b_ord[3] = {};
    compute_battle_order_pairs(next_slot, snap.active, d_ord, b_ord);
    for (int s = 0; s < snap.active; ++s) {
        write_guest(snap.entry_addr[s] + 2ull, d_ord[s]);
        write_guest(snap.entry_addr[s] + 4ull, b_ord[s]);
    }

    if (btl_mgr) {
        c->x[0] = btl_mgr;
        nxrt::dispatch_call(c, g_main_base + 0x007330ull);  // updatePlayerHandle(battleMgr)
    }
    const int cleared_ba = invalidate_battle_actor_player_cache(c, btl_actor_list, snap.active);
    const ControlTransferResult xfer = transfer_battle_control(c, old_h, new_h, old_actor, new_actor, old_behav, new_behav);
    preserve_battle_target(c, live_tgt, old_behav, new_behav, new_ba, btl_mgr);

    // Suppress TargetManager::onReset for 2 frames while PartyManager::update broadcasts the new player handle,
    // preventing TargetManager from clearing lock-on and sheathing weapons.
    g_suppress_tm_reset_frames = 2;
    refresh_special_hud_on_switch(c, scratch_buf);
    const int ui_restored = restore_blade_ui_cache(blade_ui);

    NXLOG_I("party", "battle live switch (%s): slot %d (drv=%u, ctrl=%d) -> slot %d (drv=%u, ctrl=%d) [swap=%d clr=%d tgt=0x%llx ui=%d]",
            mode == CycleMode::NextDriver ? "next" : "prev",
            snap.cur_slot, snap.drv_id[snap.cur_slot], xfer.ctrl_idx_old,
            next_slot, snap.drv_id[next_slot], xfer.ctrl_idx_new,
            xfer.swapped_ctrl_comp ? 1 : 0, cleared_ba, static_cast<unsigned long long>(live_tgt), ui_restored);
}

// ---- field Driver & Blade switch ------------------------------------------------------------------------------------

int find_field_control_slot(::Ctx* c) {
    for (int s = 0; s < 3; ++s) {
        c->x[0] = static_cast<uint64_t>(s);
        c->x[1] = 0u;
        nxrt::dispatch_call(c, g_main_base + 0x298f10ull);
        uint16_t ord = 0;
        if (c->x[0] && read_guest(c->x[0] + 2ull, ord) && ord == 1u) return s;
    }
    return 0;
}

int init_party_change_request(::Ctx* c, uint64_t req) {
    const int field_ctrl_slot = find_field_control_slot(c);
    game::fill_party_request(c, req);

    auto* slots = reinterpret_cast<uint8_t*>(req);
    int active = 0;
    for (int i = 0; i < 3; ++i) {
        uint32_t id = 0;
        std::memcpy(&id, slots + i * kPartySlotBytes, sizeof(uint32_t));
        if (id != 0u) ++active;
        else break;
    }
    // If a prior battle switch left controlOrder == 1 on slot 1 or 2, bring that Driver to slot 0 first.
    if (field_ctrl_slot > 0 && field_ctrl_slot < active) {
        rotate_party_slots(slots, active, field_ctrl_slot);
    }
    return active;
}

uint32_t enqueue_party_change_leader(::Ctx* c, uint64_t req, uint32_t leader_type, uint32_t leader_id) {
    write_guest(req + 260ull, leader_type);
    write_guest(req + 264ull, leader_id);
    write_guest(req + 268ull, leader_type);
    write_guest(req + 272ull, leader_id);
    c->x[0] = req;
    nxrt::dispatch_call(c, g_main_base + 0x63ddb0ull);  // enqueuePartyChange(req)
    return static_cast<uint32_t>(c->x[0]);
}

void cycle_field_driver(::Ctx* c, CycleMode mode, uint64_t req, int active) {
    auto* slots = reinterpret_cast<uint8_t*>(req);
    uint32_t old_leader_id = 0;
    std::memcpy(&old_leader_id, slots, sizeof(uint32_t));
    if (active < 2) {
        NXLOG_I("party", "driver cycle skipped: only %d active driver(s) (slot0=%u)", active, old_leader_id);
        return;
    }

    const bool next = (mode == CycleMode::NextDriver);
    rotate_party_slots(slots, active, next ? 1 : -1);

    uint32_t new_leader_id = 0;
    std::memcpy(&new_leader_id, slots, sizeof(uint32_t));
    const uint32_t task_id = enqueue_party_change_leader(c, req, kLeaderTypeDriver, 0u);
    NXLOG_I("party", "cycled active %d drivers (%s): leader %u -> %u (task=%u)",
            active, next ? "next" : "prev", old_leader_id, new_leader_id, task_id);
}

void dismount_nia_dromarch(::Ctx* c, uint64_t scratch_drv_handle, uint32_t driver_id, uint32_t blade_slot_idx) {
    c->x[0] = scratch_drv_handle;
    c->x[1] = kLeaderTypeDriver;
    c->x[2] = driver_id;
    c->x[3] = 0u;
    nxrt::dispatch_call(c, g_main_base + 0x263150ull);  // open Driver handle
    c->x[0] = scratch_drv_handle;
    c->x[1] = blade_slot_idx;
    nxrt::dispatch_call(c, g_main_base + 0x264850ull);  // setActiveBladeSlot(non-Dromarch)
    c->x[0] = scratch_drv_handle;
    nxrt::dispatch_call(c, g_main_base + 0x263170ull);  // close Driver handle
}

BladeCycleInput read_blade_cycle_input(::Ctx* c, uint64_t req, bool next) {
    auto* slots = reinterpret_cast<const uint8_t*>(req);
    BladeCycleInput in{};
    std::memcpy(&in.driver_id, slots, sizeof(uint32_t));
    std::memcpy(&in.cur_active_blade_idx, slots + 4, sizeof(uint32_t));
    std::memcpy(in.raw_blades, slots + 8, sizeof(in.raw_blades));
    read_guest(req + 260ull, in.cur_leader_type);
    read_guest(req + 264ull, in.cur_leader_id);
    in.next = next;
    if (in.driver_id == kDriverRexId) {
        in.mythra_active = game::is_mythra_active_on_rex(c);
    }
    return in;
}

LeaderSafetyInput read_leader_safety_input(::Ctx* c, uint64_t req, int active) {
    auto* slots = reinterpret_cast<const uint8_t*>(req);
    LeaderSafetyInput in{};
    in.active_count = active;
    for (int i = 0; i < active && i < 3; ++i) {
        std::memcpy(&in.drivers[i], slots + i * kPartySlotBytes, sizeof(uint32_t));
    }
    for (int i = 0; i < active && i < 3; ++i)
        std::memcpy(in.slot_blades[i], slots + i * kPartySlotBytes + 8, sizeof(in.slot_blades[i]));
    std::memcpy(in.raw_blades, slots + 8, sizeof(in.raw_blades));
    read_guest(req + 260ull, in.cur_leader_type);
    read_guest(req + 264ull, in.cur_leader_id);
    if (find_driver_slot(in.drivers, active, kDriverRexId) >= 0 && game::is_mythra_active_on_rex(c)) {
        in.mythra_active = true;
        for (int s = 0; s < active && s < 3; ++s) {
            if (in.drivers[s] != kDriverRexId) continue;
            for (int b = 0; b < 3; ++b) {
                if (in.slot_blades[s][b] == kBladePyraId) {
                    in.slot_blades[s][b] = kBladeMythraId;
                    if (s == 0) in.raw_blades[b] = kBladeMythraId;
                }
            }
        }
    }
    return in;
}

uint32_t lead_with_driver_slot(::Ctx* c, uint64_t req, const LeaderSafetyInput& in, int slot) {
    if (slot > 0) rotate_party_slots(reinterpret_cast<uint8_t*>(req), in.active_count, slot);
    return enqueue_party_change_leader(c, req, kLeaderTypeDriver, 0u);
}

uint32_t lead_with_stock_driver(::Ctx* c, uint64_t req, const LeaderSafetyInput& in) {
    return lead_with_driver_slot(c, req, in, stock_lead_slot(in));
}

// A leading Blade whose Driver left the front (a battle switch) gets that Driver back in front and keeps the lead; a leader
// who is no longer in the party at all leaves the next scene standing still, so Rex takes over as a Driver.
// True when it repaired: the caller then drops the step it was about to take.
bool repair_orphan_leader(::Ctx* c, uint64_t req, int active) {
    const LeaderSafetyInput in = read_leader_safety_input(c, req, active);
    const LeaderSafetyPlan plan = plan_leader_safety_repair(in);
    if (!plan.needs_repair) return false;
    const uint32_t lead_id = plan.lead_slot >= 0 && plan.lead_slot < 3 ? in.drivers[plan.lead_slot] : 0u;
    uint32_t task_id = 0;
    if (plan.keep_blade) {
        auto* slots = reinterpret_cast<uint8_t*>(req);
        rotate_party_slots(slots, in.active_count, plan.lead_slot);
        std::memcpy(slots + 4, &plan.blade_index, sizeof(uint32_t));   // that Blade is the engaged one
        task_id = enqueue_party_change_leader(c, req, kLeaderTypeBlade, in.cur_leader_id);
    } else {
        task_id = lead_with_driver_slot(c, req, in, plan.lead_slot);
    }
    NXLOG_W("party", "leader safety: %s (type=%u id=%u, drivers=[%u,%u,%u]) -> driver %u in front, %s (task=%u)",
            plan.reason ? plan.reason : "orphan leader", in.cur_leader_type, in.cur_leader_id, in.drivers[0], in.drivers[1],
            in.drivers[2], lead_id, plan.keep_blade ? "same blade leads" : "driver leads", task_id);
    return true;
}

// After a battle, put the character who led into it back in the lead. True when it queued that change.
bool restore_pre_battle_leader(::Ctx* c, uint64_t req, const LeaderSafetyInput& in) {
    const AfterBattlePlan plan = plan_after_battle(g_pre_battle, in);
    if (!plan.act) return false;
    auto* slots = reinterpret_cast<uint8_t*>(req);
    rotate_party_slots(slots, in.active_count, plan.front_slot);
    if (plan.set_blade_index) std::memcpy(slots + 4, &plan.blade_index, sizeof(uint32_t));
    const uint32_t task_id = enqueue_party_change_leader(c, req, plan.leader_type, plan.leader_id);
    NXLOG_I("party", "after battle: %s %u leads again, as before the battle (task=%u)",
            plan.leader_type == kLeaderTypeBlade ? "blade" : "driver", g_pre_battle.id, task_id);
    return true;
}

// Runs on a timer outside battle. After a battle it restores the pre-battle leader. It also repairs a leading Blade the story
// took out of the party with no keypress (Pyra and Mythra swap around the ch.2 boss); Blade leaders only, since stock play
// never has one and a Driver orphan is left to the keypress path.
void guard_orphan_blade_leader(::Ctx* c) {
    if (--g_orphan_check_countdown > 0) return;
    g_orphan_check_countdown = 30;
    if (!is_cycle_state_ready(false) || queued_party_tasks() != 0) return;
    const uint64_t req = request_buffer_below_sp(c);
    if (!req) return;

    const ::Ctx saved = *c;
    c->x[31] = req;
    const GameMode mode = query_game_mode(c);
    if (mode.ira) {
        g_pre_battle.valid = false;
    } else if (mode.in_battle) {
        g_battle_seen = true;
    } else {
        const int active = init_party_change_request(c, req);
        const LeaderSafetyInput in = read_leader_safety_input(c, req, active);
        bool acted = false;
        if (g_battle_seen) acted = restore_pre_battle_leader(c, req, in);
        g_battle_seen = false;
        if (!acted && in.cur_leader_type == kLeaderTypeBlade) acted = repair_orphan_leader(c, req, active);
        if (acted) g_pre_battle.valid = false;   // refreshed once the change has gone through
        else g_pre_battle = snapshot_leader(in);
    }
    *c = saved;
}

void save_io_hook(const char* path, int64_t offset, uint8_t* data, uint64_t size, bool write) {
    if (!save_guard_active(g_enabled.load(std::memory_order_relaxed), g_restore_pending.load(std::memory_order_relaxed)))
        return;
    if (!is_main_save_path(path) || offset < 0) return;
    if (sanitize_save_leader(static_cast<uint64_t>(offset), data, size)) {
        NXLOG_W("party", "save guard: Blade leader in %s %s -> Rex as Driver", path, write ? "write" : "read");
    }
}

void cycle_field_blade(::Ctx* c, CycleMode mode, uint64_t req) {
    auto* slots = reinterpret_cast<uint8_t*>(req);
    const BladeCycleInput in = read_blade_cycle_input(c, req, mode == CycleMode::NextBlade);

    const BladeCyclePlan plan = plan_blade_cycle(in);
    if (!plan.valid) {
        NXLOG_I("party", "blade cycle skipped: driver %u has no distinct blades to cycle", in.driver_id);
        return;
    }

    if (plan.update_active_blade_slot) {
        std::memcpy(slots + 4, &plan.next_active_blade_idx, sizeof(uint32_t));
    }
    if (plan.dismount_dromarch) {
        dismount_nia_dromarch(c, req + 0x240ull, in.driver_id, plan.next_active_blade_idx);
    }

    const uint32_t task_id = enqueue_party_change_leader(c, req, plan.next_leader_type, plan.next_leader_id);
    NXLOG_I("party", "blade cycle (%s, driver=%u, blades=[%u,%u,%u]): type %u(id=%u) -> type %u(id=%u) (task=%u)",
            in.next ? "next" : "prev", in.driver_id, in.raw_blades[0], in.raw_blades[1], in.raw_blades[2],
            in.cur_leader_type, in.cur_leader_id, plan.next_leader_type, plan.next_leader_id, task_id);
}

// ---- top-level dispatcher & hook registration -----------------------------------------------------------------------

void try_cycle_leader(::Ctx* c, CycleMode mode) {
    if (!c || !g_main_base || mode == CycleMode::None) return;
    if (!is_cycle_state_ready(true)) return;

    if (const uint64_t queued = queued_party_tasks()) {
        NXLOG_I("party", "cycle skipped: party change already in progress (queued=%llu)",
                static_cast<unsigned long long>(queued));
        return;
    }
    const uint64_t req = request_buffer_below_sp(c);
    if (!req) {
        NXLOG_W("party", "cycle skipped: guest stack buffer unmapped");
        return;
    }

    const ::Ctx saved = *c;
    c->x[31] = req;

    nxrt::dispatch_call(c, g_main_base + 0x305bc0ull);  // isIra()
    if ((c->x[0] & 1ull) != 0) {
        NXLOG_I("party", "cycle skipped: Torna/Ira mode");
        *c = saved;
        return;
    }

    const bool is_blade_mode = (mode == CycleMode::NextBlade || mode == CycleMode::PrevBlade);
    nxrt::dispatch_call(c, g_main_base + 0x012fe0ull);  // getBattlePcNum()
    if (static_cast<uint32_t>(c->x[0]) != 0u) {
        if (is_blade_mode) NXLOG_I("party", "blade cycle skipped: currently in battle");
        else cycle_battle_driver(c, mode, req);
        *c = saved;
        return;
    }

    const int active = init_party_change_request(c, req);
    // The cycle planners read an orphaned leader as ring position 0 and would step from there.
    if (repair_orphan_leader(c, req, active)) {
        *c = saved;
        return;
    }
    if (is_blade_mode) cycle_field_blade(c, mode, req);
    else cycle_field_driver(c, mode, req, active);
    g_pre_battle.valid = false;   // the new leader is remembered at the next check
    *c = saved;
}

void publish_hud_preview(const SwitchHudPreview& p) {
    const uint64_t packed = static_cast<uint64_t>(p.west_id) |
                            (static_cast<uint64_t>(p.east_id) << 16) |
                            (static_cast<uint64_t>(p.north_id) << 32) |
                            (static_cast<uint64_t>(p.south_id) << 48);
    g_hud_ids_packed.store(packed, std::memory_order_relaxed);
    g_hud_active.store(p.active, std::memory_order_release);
}

// Hides or restores the bottom-right Arts command palette (mnu004_palette, UI window 0x27) while LB is held in battle.
void set_arts_palette_visible(::Ctx* c, uint64_t scratch_buf, bool visible) {
    if (!c || !g_main_base || !scratch_buf || !nxrt::mem::is_mapped(scratch_buf, 0x80)) return;
    c->x[0] = 0x27u;
    nxrt::dispatch_call(c, g_main_base + 0x3e1300ull);  // getUiWindowId(0x27 = mnu004_palette)
    const uint32_t win_id = static_cast<uint32_t>(c->x[0]);
    if (win_id == 0u || win_id == ~0u) return;

    const uint64_t handle_buf = scratch_buf;
    const uint64_t name_buf = scratch_buf + 0x40ull;
    std::memset(reinterpret_cast<void*>(handle_buf), 0, 0x30);
    c->x[0] = handle_buf;
    c->x[1] = win_id;
    nxrt::dispatch_call(c, g_main_base + 0x7891c0ull);  // openUiRootHandle

    uint64_t obj_ptr = 0;
    if (read_guest(handle_buf + 8ull, obj_ptr) && obj_ptr != 0) {
        static const char* const kPanes[3] = {"LAY_palette", "LAY_spsign", "IMG_frame"};
        for (const char* pane : kPanes) {
            const size_t len = std::strlen(pane) + 1;
            std::memcpy(reinterpret_cast<void*>(name_buf), pane, len);
            c->x[0] = handle_buf;
            c->x[1] = visible ? 1u : 0u;
            c->x[2] = name_buf;
            nxrt::dispatch_call(c, g_main_base + 0x7896e0ull);  // setChildVisible
        }
    }

    c->x[0] = handle_buf;
    nxrt::dispatch_call(c, g_main_base + 0x7892a0ull);  // closeUiObjectHandle
}

// True when the UI window currently registered for `kind` resolves to a live window object.
bool ui_window_alive(::Ctx* c, uint64_t scratch_buf, uint32_t kind) {
    c->x[0] = kind;
    nxrt::dispatch_call(c, g_main_base + 0x3e1300ull);  // getUiWindowId(kind)
    const uint32_t win_id = static_cast<uint32_t>(c->x[0]);
    if (win_id == 0u || win_id == ~0u) return false;
    const uint64_t handle_buf = scratch_buf;
    std::memset(reinterpret_cast<void*>(handle_buf), 0, 0x30);
    c->x[0] = handle_buf;
    c->x[1] = win_id;
    nxrt::dispatch_call(c, g_main_base + 0x7891c0ull);  // openUiRootHandle
    uint64_t obj_ptr = 0;
    read_guest(handle_buf + 8ull, obj_ptr);
    c->x[0] = handle_buf;
    nxrt::dispatch_call(c, g_main_base + 0x7892a0ull);  // closeUiObjectHandle
    return obj_ptr != 0;
}

void update_game_menu_state(::Ctx* c) {
    const uint64_t scratch = request_buffer_below_sp(c);
    if (!scratch) return;
    const ::Ctx saved = *c;
    c->x[31] = scratch;
    const bool open = ui_window_alive(c, scratch, 0x5fu) || ui_window_alive(c, scratch, 0x60u);
    *c = saved;
    if (open != g_game_menu_open) {
        g_game_menu_open = open;
        g_pre_battle.valid = false;   // the menu can change the party
        NXLOG_I("party", "main menu %s: leader switching %s", open ? "open" : "closed", open ? "blocked" : "allowed");
    }
}

void update_lb_hud(::Ctx* c, bool state_ready) {
    const bool lb = g_lb_held.load(std::memory_order_relaxed);
    const bool rb = g_rb_held.load(std::memory_order_relaxed);
    if (!lb && !g_arts_palette_hidden) {
        publish_hud_preview(SwitchHudPreview{});
        return;
    }

    const ::Ctx saved = *c;
    const uint64_t scratch = (c->x[31] & ~0xfull) - 0x280ull;
    if (!nxrt::mem::is_mapped(scratch, 0x280)) {
        publish_hud_preview(SwitchHudPreview{});
        return;
    }
    c->x[31] = scratch;

    SwitchHudPreview preview{};
    bool hide_battle_palette = false;
    if (lb && !rb && state_ready) {
        nxrt::dispatch_call(c, g_main_base + 0x305bc0ull);  // isIra()
        if ((c->x[0] & 1ull) == 0) {
            nxrt::dispatch_call(c, g_main_base + 0x012fe0ull);  // getBattlePcNum()
            const bool in_battle = static_cast<uint32_t>(c->x[0]) != 0u;
            if (in_battle) {
                const bool chain = is_chain_or_special_override(c);
                const uint64_t btl_actor_list = deref_ptr2(g_main_base + 0xe65000ull + 3536ull);
                BattlePartySnapshot snap{};
                if (!chain) snapshot_battle_party(c, btl_actor_list, snap);
                preview = compute_battle_switch_hud(lb, rb, state_ready, in_battle, chain,
                                                    snap.cur_slot, snap.active, snap.drv_id, snap.alive);
                hide_battle_palette = preview.active;
            } else {
                const int active = init_party_change_request(c, scratch);
                uint16_t drv_ids[3] = {};
                auto* slots = reinterpret_cast<const uint8_t*>(scratch);
                for (int i = 0; i < active && i < 3; ++i) {
                    uint32_t id32 = 0;
                    std::memcpy(&id32, slots + i * kPartySlotBytes, sizeof(uint32_t));
                    drv_ids[i] = static_cast<uint16_t>(id32);
                }
                const BladeCycleInput blade_in = read_blade_cycle_input(c, scratch, true);
                preview = compute_field_switch_hud(lb, rb, state_ready, active, drv_ids, blade_in);
            }
        }
    }

    publish_hud_preview(preview);
    if (hide_battle_palette) {
        set_arts_palette_visible(c, scratch, false);
        g_arts_palette_hidden = true;
    } else if (g_arts_palette_hidden) {
        set_arts_palette_visible(c, scratch, true);
        g_arts_palette_hidden = false;
    }
    *c = saved;
}

// Turning party_switch off hands the game back in a state stock play can reach: Rex leads as a Driver again and the
// Arts palette is shown again. Retried every tick until the field is ready (F1 itself pauses the game); until then the
// save guard stays on, so a save made in between still cannot store the Blade.
void restore_stock_state(::Ctx* c) {
    if (!is_cycle_state_ready(false) || queued_party_tasks() != 0) return;
    const uint64_t req = request_buffer_below_sp(c);
    if (!req) return;

    const ::Ctx saved = *c;
    c->x[31] = req;
    if (g_arts_palette_hidden) {
        set_arts_palette_visible(c, req, true);
        g_arts_palette_hidden = false;
    }
    const GameMode mode = query_game_mode(c);
    if (mode.ira) {
        g_restore_pending.store(false, std::memory_order_relaxed);  // the feature never changes the Torna leader
    } else if (!mode.in_battle) {
        const int active = init_party_change_request(c, req);
        const LeaderSafetyInput in = read_leader_safety_input(c, req, active);
        if (stock_restore_needed(in)) {
            const bool rex = find_driver_slot(in.drivers, active, kDriverRexId) >= 0;
            const uint32_t task_id = lead_with_stock_driver(c, req, in);
            NXLOG_I("party", "party_switch off: leader type %u (id=%u) -> %s as Driver (task=%u)", in.cur_leader_type,
                    in.cur_leader_id, rex ? "Rex" : "slot-0 Driver", task_id);
        }
        g_restore_pending.store(false, std::memory_order_relaxed);
    }
    *c = saved;
}

void wrap_game_applet_update(::Ctx* c) {
    // F1 writes [xc2] party_switch through config_write; pick it up when config_generation advances.
    const bool feature_on = refresh_enabled_from_config();
    g_restore_pending.store(next_restore_pending(g_was_enabled, feature_on, g_restore_pending.load(std::memory_order_relaxed)),
                            std::memory_order_relaxed);
    g_was_enabled = feature_on;
    // The keyboard/mouse prompt style also needs the menu state: it is what decides whether the binding context is Menu or Play, and that
    // is what lets one physical key mean "select" in a menu and "move" in the field. Gamepad styles do not ask, so they pay nothing.
    if (c && (feature_on || g_restore_pending.load(std::memory_order_relaxed) || xc2::prompts::keyboard_style_active())) {
        // What this costs, measured: two guest calls per frame. Logged for three 300-frame windows (~15 s), then skip timing syscalls.
        static int windows = 0;
        if (windows < 3) {
            const auto t0 = std::chrono::steady_clock::now();
            update_game_menu_state(c);
            const auto t1 = std::chrono::steady_clock::now();
            static uint64_t calls = 0, total_ns = 0, max_ns = 0;
            const uint64_t ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            ++calls;
            total_ns += ns;
            if (ns > max_ns) max_ns = ns;
            if (calls >= 300) {
                const double mean_us = static_cast<double>(total_ns) / static_cast<double>(calls) / 1000.0;
                NXLOG_I("party", "menu state check: %llu frames, mean %.1f us, max %.1f us (%.2f%% of a 16.7 ms frame)",
                        static_cast<unsigned long long>(calls), mean_us, static_cast<double>(max_ns) / 1000.0,
                        mean_us / 16700.0 * 100.0);
                ++windows;
                calls = 0;
                total_ns = 0;
                max_ns = 0;
            }
        } else {
            update_game_menu_state(c);
        }
    }
    const bool ready = feature_on && is_cycle_state_ready(false);
    g_chord_ready.store(ready, std::memory_order_relaxed);
    if (!feature_on) {
        g_cycle_req.store(0, std::memory_order_relaxed);
        g_hud_active.store(false, std::memory_order_relaxed);
        g_lb_held.store(false, std::memory_order_relaxed);
    }
    if (c) {
        if (g_suppress_tm_reset_frames > 0) --g_suppress_tm_reset_frames;
        if (feature_on) {
            const auto mode = static_cast<CycleMode>(g_cycle_req.exchange(0, std::memory_order_acq_rel));
            if (mode != CycleMode::None) try_cycle_leader(c, mode);
            else guard_orphan_blade_leader(c);
            update_lb_hud(c, ready);
        } else if (g_restore_pending.load(std::memory_order_relaxed)) {
            restore_stock_state(c);
        }
    }
    if (g_orig_game_applet_update) g_orig_game_applet_update(c);
}

void register_hook(uint64_t rva, nxrt::GuestFn wrapper, nxrt::GuestFn& orig_out, const char* label) {
    const uint64_t va = g_main_base + rva;
    orig_out = nxrt::fn_lookup(va);
    if (orig_out) {
        nxrt::fn_register(va, wrapper);
        NXLOG_I("party", "%s armed (0x%llx)", label, static_cast<unsigned long long>(va));
    } else {
        NXLOG_W("party", "%s 0x%llx NOT found in dispatch table", label, static_cast<unsigned long long>(va));
    }
}

}  // namespace

bool enabled() {
    return g_enabled.load(std::memory_order_relaxed);
}

bool main_menu_open() { return g_game_menu_open; }

void sync_enabled() {
    (void)refresh_enabled_from_config();
}

void request_cycle(CycleMode mode) {
    if (!enabled()) return;
    g_cycle_req.store(static_cast<int>(mode), std::memory_order_release);
}

bool is_chord_ready() {
    return enabled() && g_chord_ready.load(std::memory_order_relaxed);
}

void set_pad_modifiers(bool lb_held, bool rb_held) {
    if (!enabled()) {
        g_lb_held.store(false, std::memory_order_relaxed);
        g_rb_held.store(rb_held, std::memory_order_relaxed);
        return;
    }
    g_lb_held.store(lb_held, std::memory_order_relaxed);
    g_rb_held.store(rb_held, std::memory_order_relaxed);
}

SwitchHudPreview switch_hud_preview() {
    SwitchHudPreview out{};
    if (!enabled() || !g_hud_active.load(std::memory_order_acquire)) return out;
    const uint64_t packed = g_hud_ids_packed.load(std::memory_order_relaxed);
    out.active = true;
    out.west_id = static_cast<uint16_t>(packed & 0xFFFFu);
    out.east_id = static_cast<uint16_t>((packed >> 16) & 0xFFFFu);
    out.north_id = static_cast<uint16_t>((packed >> 32) & 0xFFFFu);
    out.south_id = static_cast<uint16_t>((packed >> 48) & 0xFFFFu);
    return out;
}

void arm_301(uint64_t main_base) {
    g_main_base = main_base;
    game::set_main_base(main_base);
    sync_enabled();
    NXLOG_I("party", "party_switch=%s ([xc2] party_switch; F1 > Gameplay toggles it live)",
            enabled() ? "on" : "off");
    register_hook(0x338170ull, wrap_tm_on_reset, g_orig_tm_on_reset, "TargetManager::onReset hook");
    register_hook(0x4f5570ull, wrap_special_hud_on_msg, g_orig_special_hud_on_msg, "special HUD onMessage hook");
    register_hook(0x3ab7b0ull, wrap_blade_hud_binder, g_orig_blade_hud_binder, "blade HUD binder");
    register_hook(0x3b1580ull, wrap_blade_name_binder, g_orig_blade_name_binder, "blade name binder");
    register_hook(0x149250ull, wrap_game_applet_update, g_orig_game_applet_update,
                  "leader cycle (GameApplet::update, [ ] / ; ' + LB+ABXY)");
    nxrt::services::fsapi::set_save_io_hook(save_io_hook);
    NXLOG_I("party", "save guard armed (while party_switch is on, a Blade leader in /bf2savefile.sav is stored and loaded as Rex)");
}

}  // namespace xc2::party
