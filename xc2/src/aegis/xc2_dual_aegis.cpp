// SPDX-License-Identifier: GPL-3.0-or-later
// Stage 3 Dual Aegis (Pyra + Mythra field companion) probe for XC2 Retail 3.0.1.
//
// Zero re-lift architecture:
//   - Chains onto GameApplet::update (0x149250) to monitor pure exploration eligibility.
//   - Wakes Rex's inactive Aegis handle (slot 0 = Pyra 1001, slot 3 = Mythra 1002) via
//     GfObjUtil::copyTransformToSetup (0x6350c0) + enterStayObject (0x312fc0) +
//     setupEnterGameObj (0x312940).
//   - Registers the companion in unused base-game GfGamePlayerFormation slot 6 (0x1070fd0 + 0x2f0).
//   - Post-hooks virtual gf::pc::TaskFieldSensor::execute (0x5d6c40, vtable 0xe41678) to mirror
//     BlackBoardField::targetPos (+0x20) and followPos (+0x40) to Rex's opposite lateral side,
//     letting native AIAgentField drive walk/run/sprint/idle/slope-IK/collision/warp.
//   - Cleanly calls setupLeaveGameObj (0x312ac0) and clears slot 6 on any exit edge (battle,
//     event/cutscene, main menu, map transition, or Pyra<->Mythra swap) with zero save pollution.

#include "aegis/xc2_dual_aegis.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "nxrt/abi.h"
#include "nxrt/config.h"
#include "nxrt/dispatch.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"

#include "xc2_game_state.h"

namespace xc2::aegis {
namespace {

using game::deref_ptr;
using game::read_guest;
using game::write_guest;

constexpr uint64_t kInvalidHandle = ~0ull;

// Retail 3.0.1 RVAs
constexpr uint64_t kRvaGameAppletUpdate        = 0x149250ull;
constexpr uint64_t kRvaGetBladeDriverId        = 0x27e330ull;  // GfData::getBladeDriverId(blade_id) -> driver_id (1 = Rex)
constexpr uint64_t kRvaIsBladeInActiveParty    = 0x285290ull;  // GfData::isBladeInActiveParty(blade_id) (state == 1 && driver slot < 3)
constexpr uint64_t kRvaGetDriverBladeSlot      = 0x285840ull;  // GfData::getDriverBladeSlot(driver_id, blade_id) -> slot or -1
constexpr uint64_t kRvaGetHandleDriver         = 0x316440ull;  // GfGameParty::getPartySlotHandle(slot, kind)
constexpr uint64_t kRvaGetHandleBlade          = 0x3165c0ull;  // GfGameParty::getHandleBlade(slot, blade_idx, check_override)
constexpr uint64_t kRvaEnterStayObject         = 0x312fc0ull;  // GfGameObj::enterStayObject(handle)
constexpr uint64_t kRvaSetupEnterGameObj       = 0x312940ull;  // GfGameObj::setupEnterGameObj(handle, fade_sec)
constexpr uint64_t kRvaSetupLeaveGameObj       = 0x312ac0ull;  // GfGameObj::setupLeaveGameObj(handle, fade_sec)
constexpr uint64_t kRvaGetObj                  = 0x6335f0ull;  // GfObjUtil::getObj(handle)
constexpr uint64_t kRvaCopyTransformToSetup    = 0x6350c0ull;  // GfObjUtil::copyTransformToSetup(handle, Vec3* pos, Vec3* rot)
constexpr uint64_t kRvaSetActorIsPlayer        = 0x5f47a0ull;  // GfComPropertyPc::setPlayer(bool) (clears bit 10 / 0x400)
constexpr uint64_t kRvaTaskFieldSensorExecute  = 0x5d6c40ull;  // virtual gf::pc::TaskFieldSensor::execute(ai::BlackBoard&)
constexpr uint64_t kRvaAiCtrlUpdate            = 0x5f5200ull;  // virtual AICtrl::update(this, ctx, GfComPropertyPc*)
constexpr uint64_t kRvaFormationSingleton      = 0x1070fd0ull; // gf::GfGamePlayerFormation::s_instance

// Main menu UI window liveness check (same as xc2_party_switch.cpp)
constexpr uint64_t kRvaUiGetWindowId           = 0x3e1300ull;
constexpr uint64_t kRvaUiOpenRootHandle        = 0x7891c0ull;
constexpr uint64_t kRvaUiCloseObjectHandle     = 0x7892a0ull;

// 3.0.1 struct offsets
constexpr uint64_t kOffGfObjTransform          = 0x38ull;  // gf::GfComTransform*
constexpr uint64_t kOffGfObjProperty           = 0x68ull;  // gf::GfComProperty* (shifted +8 vs ns2)
constexpr uint64_t kOffComTransformFrame       = 0x10ull;  // fw::ReferenceFrame*
constexpr uint64_t kOffRefFrameWorldPos        = 0x40ull;  // mm::Vec3
constexpr uint64_t kOffRefFrameWorldRot        = 0x50ull;  // mm::Quat (xyzw)
constexpr uint64_t kOffPropPcHierarchy         = 0x38ull;  // uint32_t formation_hierarchy

constexpr uint64_t kOffFormationMembers        = 0x260ull; // members[9], stride 0x18
constexpr uint64_t kFormationMemberStride      = 0x18ull;
constexpr uint32_t kCompanionFormationSlot     = 6u;       // unused in base game (!isIra)

constexpr uint64_t kOffBlackBoardProp          = 0x08ull;  // GfComPropertyPc*
constexpr uint64_t kOffBlackBoardTargetPos     = 0x20ull;  // mm::Vec3
constexpr uint64_t kOffBlackBoardFollowPos     = 0x40ull;  // mm::Vec3

constexpr uint32_t kDriverIdRex                = 1u;
constexpr uint32_t kBladeIdPyra                = 1001u;
constexpr uint32_t kBladeIdMythra              = 1002u;
constexpr int32_t  kMaxPartyBladeSlots         = 5;  // GfGameParty stores 5 blade handles per party slot (+0x28..+0x48)

constexpr float    kLateralOffsetIdle          = 1.35f;  // opposite side when idle/slow
constexpr float    kLateralOffsetRun           = 0.45f;  // tuck in toward Rex's safe trail while running (anti-wall-clip)
constexpr float    kTrailingOffsetIdle         = -1.25f; // staggered behind Rex (not symmetric shoulder-to-shoulder)
constexpr float    kTrailingOffsetRun          = -1.65f;
constexpr float    kStartMoveDist              = 2.25f;  // hysteresis: wait until farther before starting to walk
constexpr float    kStopMoveDist               = 0.55f;  // hysteresis: settle cleanly slightly after active blade
constexpr float    kWarpSnapDist               = 12.0f;  // fall back to Rex's exact pos on cliffs/warps
constexpr float    kEnterFadeSeconds           = 0.25f;
constexpr uint32_t kReactivateCooldownTicks    = 20u;
constexpr uint32_t kTrailCapacity              = 64u;
constexpr uint32_t kTrailLagTicks              = 22u;    // ~0.37s behind Rex's own safe NavMesh path

struct Vec3 {
    float x, y, z;
};

struct Quat {
    float x, y, z, w;
};

struct TrailSample {
    Vec3 pos;
    Quat rot;
    float speed;
};

struct Slot6Backup {
    bool valid = false;
    int32_t follow_target_idx = 0;
    uint64_t handle = kInvalidHandle;
    uint8_t is_stopped = 0;
};

struct ProbeState {
    bool active = false;
    uint64_t waking_handle = kInvalidHandle;
    uint32_t waking_ticks = 0;
    uint64_t other_handle = kInvalidHandle;
    uint64_t other_prop = 0;
    uint64_t rex_handle = kInvalidHandle;
    uint64_t active_blade_handle = kInvalidHandle;
    uint32_t orig_hierarchy = 0;
    bool mythra_was_active = false;
    uint32_t cooldown_ticks = 0;
    bool logged_sensor_hit = false;
    bool logged_skip_reason = false;
    uint32_t last_skip_code = 0;

    // Backup of vanilla formation->members[6] so deactivation never writes -1 (0xFFFFFFFF crashes f_71005d7780).
    Slot6Backup slot6_backup{};

    // Rex breadcrumb ring buffer + hysteresis state for desynchronized, anti-wall-clip companion motion.
    TrailSample trail[kTrailCapacity]{};
    uint32_t trail_head = 0;
    uint32_t trail_count = 0;
    bool companion_moving = false;
    bool has_locked_target = false;
    Vec3 locked_target{};
    float smoothed_lat = kLateralOffsetIdle;
    uint32_t idle_ticks = 0;
};

uint64_t g_main_base = 0;
std::atomic<bool> g_hooks_armed{false};
std::atomic<bool> g_env_forced{false};
std::atomic<bool> g_enabled{false};
std::atomic<bool> g_ever_activated{false};
nxrt::GuestFn g_orig_game_applet_update = nullptr;
nxrt::GuestFn g_orig_task_field_sensor_execute = nullptr;
nxrt::GuestFn g_orig_ai_ctrl_update = nullptr;
ProbeState g_state{};

bool env_flag_enabled(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && std::strcmp(v, "0") != 0;
}

bool refresh_enabled() {
    static std::atomic<uint64_t> s_last_cgen{0};
    const uint64_t cgen = nxrt::config_generation();
    if (cgen == s_last_cgen.load(std::memory_order_acquire)) {
        return g_enabled.load(std::memory_order_relaxed);
    }
    const bool on = g_env_forced.load(std::memory_order_relaxed) ||
                    nxrt::config_get_bool("xc2", "dual_aegis", false);
    g_enabled.store(on, std::memory_order_relaxed);
    if (nxrt::config_generation() == cgen) {
        s_last_cgen.store(cgen, std::memory_order_release);
    }
    return on;
}

uint64_t call_get_obj(::Ctx* c, uint64_t handle) {
    if (handle == 0 || handle == kInvalidHandle) return 0;
    const ::Ctx saved = *c;
    c->x[0] = handle;
    nxrt::dispatch_call(c, g_main_base + kRvaGetObj);
    const uint64_t obj = c->x[0];
    *c = saved;
    return obj;
}

uint64_t call_get_party_handle(::Ctx* c, uint32_t slot, uint32_t kind) {
    const ::Ctx saved = *c;
    c->x[0] = slot;
    c->x[1] = kind;
    nxrt::dispatch_call(c, g_main_base + kRvaGetHandleDriver);
    const uint64_t h = c->x[0];
    *c = saved;
    return h;
}

uint64_t call_get_handle_blade(::Ctx* c, uint32_t slot, int32_t blade_idx) {
    const ::Ctx saved = *c;
    c->x[0] = slot;
    c->x[1] = static_cast<uint64_t>(static_cast<uint32_t>(blade_idx));
    c->x[2] = 0u;  // check_override = false
    nxrt::dispatch_call(c, g_main_base + kRvaGetHandleBlade);
    const uint64_t h = c->x[0];
    *c = saved;
    return h;
}

uint16_t call_get_blade_driver_id(::Ctx* c, uint32_t blade_id) {
    const ::Ctx saved = *c;
    c->x[0] = blade_id;
    nxrt::dispatch_call(c, g_main_base + kRvaGetBladeDriverId);
    const uint16_t driver_id = static_cast<uint16_t>(c->x[0] & 0xffffu);
    *c = saved;
    return driver_id;
}

bool call_is_blade_in_active_party(::Ctx* c, uint32_t blade_id) {
    const ::Ctx saved = *c;
    c->x[0] = blade_id;
    nxrt::dispatch_call(c, g_main_base + kRvaIsBladeInActiveParty);
    const bool present = (c->x[0] & 1ull) != 0;
    *c = saved;
    return present;
}

int32_t call_get_driver_blade_slot(::Ctx* c, uint32_t driver_id, uint32_t blade_id) {
    const ::Ctx saved = *c;
    c->x[0] = driver_id;
    c->x[1] = blade_id;
    nxrt::dispatch_call(c, g_main_base + kRvaGetDriverBladeSlot);
    const int32_t slot = static_cast<int32_t>(static_cast<uint32_t>(c->x[0]));
    *c = saved;
    return slot;
}

void reset_pending_wake() {
    g_state.waking_handle = kInvalidHandle;
    g_state.waking_ticks = 0;
}

bool ui_window_alive(::Ctx* c, uint64_t scratch, uint32_t kind) {
    c->x[0] = kind;
    nxrt::dispatch_call(c, g_main_base + kRvaUiGetWindowId);
    const uint32_t win_id = static_cast<uint32_t>(c->x[0]);
    if (win_id == 0u || win_id == ~0u) return false;

    const uint64_t handle_buf = scratch;
    std::memset(reinterpret_cast<void*>(handle_buf), 0, 0x30);
    c->x[0] = handle_buf;
    c->x[1] = win_id;
    nxrt::dispatch_call(c, g_main_base + kRvaUiOpenRootHandle);
    uint64_t obj_ptr = 0;
    read_guest(handle_buf + 8ull, obj_ptr);
    c->x[0] = handle_buf;
    nxrt::dispatch_call(c, g_main_base + kRvaUiCloseObjectHandle);
    return obj_ptr != 0;
}

bool is_main_menu_open(::Ctx* c, uint64_t scratch) {
    const ::Ctx saved = *c;
    c->x[31] = scratch;
    const bool open = ui_window_alive(c, scratch, 0x5fu) || ui_window_alive(c, scratch, 0x60u);
    *c = saved;
    return open;
}

// Reads worldPos and worldRot from GfObj -> GfComTransform (+0x38) -> ReferenceFrame (+0x10).
bool read_obj_world_transform(uint64_t obj, Vec3& out_pos, Quat& out_rot) {
    if (!obj) return false;
    const uint64_t com_tr = deref_ptr(obj + kOffGfObjTransform);
    if (!com_tr) return false;
    const uint64_t frame = deref_ptr(com_tr + kOffComTransformFrame);
    if (!frame) return false;
    if (!read_guest(frame + kOffRefFrameWorldPos, out_pos)) return false;
    if (!read_guest(frame + kOffRefFrameWorldRot, out_rot)) return false;
    return std::isfinite(out_pos.x) && std::isfinite(out_pos.y) && std::isfinite(out_pos.z) &&
           std::isfinite(out_rot.x) && std::isfinite(out_rot.y) &&
           std::isfinite(out_rot.z) && std::isfinite(out_rot.w);
}

// Extracts horizontal right and forward unit vectors from a quaternion (Y-up right-handed).
void quat_to_xz_basis(const Quat& q, Vec3& right, Vec3& forward, float& yaw) {
    // Rotate +X (1, 0, 0) and +Z (0, 0, 1) by q
    const float rx = 1.0f - 2.0f * (q.y * q.y + q.z * q.z);
    const float rz = 2.0f * (q.x * q.z - q.w * q.y);
    const float fx = 2.0f * (q.x * q.z + q.w * q.y);
    const float fz = 1.0f - 2.0f * (q.x * q.x + q.y * q.y);

    const float rlen = std::sqrt(rx * rx + rz * rz);
    if (rlen > 1e-4f) {
        right = {rx / rlen, 0.0f, rz / rlen};
    } else {
        right = {1.0f, 0.0f, 0.0f};
    }

    const float flen = std::sqrt(fx * fx + fz * fz);
    if (flen > 1e-4f) {
        forward = {fx / flen, 0.0f, fz / flen};
    } else {
        forward = {0.0f, 0.0f, 1.0f};
    }
    yaw = std::atan2(forward.x, forward.z);
}

float dist_xz(const Vec3& a, const Vec3& b) {
    const float dx = a.x - b.x;
    const float dz = a.z - b.z;
    return std::sqrt(dx * dx + dz * dz);
}

void reset_trail() {
    g_state.trail_head = 0;
    g_state.trail_count = 0;
    g_state.companion_moving = false;
    g_state.has_locked_target = false;
    g_state.smoothed_lat = kLateralOffsetIdle;
    g_state.idle_ticks = 0;
}

void push_rex_trail(const Vec3& pos, const Quat& rot) {
    float speed = 0.0f;
    if (g_state.trail_count > 0) {
        const uint32_t prev_idx = (g_state.trail_head + kTrailCapacity - 1u) % kTrailCapacity;
        const Vec3& prev = g_state.trail[prev_idx].pos;
        const float d = dist_xz(pos, prev);
        // Reset trail on teleport / large jump so companion does not chase stale coordinates.
        if (d > 8.0f) {
            reset_trail();
        } else {
            speed = d * 60.0f;  // approx m/s at 60 Hz GameApplet tick
        }
    }
    g_state.trail[g_state.trail_head] = TrailSample{pos, rot, speed};
    g_state.trail_head = (g_state.trail_head + 1u) % kTrailCapacity;
    if (g_state.trail_count < kTrailCapacity) ++g_state.trail_count;
}

TrailSample sample_lagged_rex(const Vec3& fallback_pos, const Quat& fallback_rot) {
    if (g_state.trail_count == 0) return TrailSample{fallback_pos, fallback_rot, 0.0f};
    const uint32_t lag = (g_state.trail_count > kTrailLagTicks) ? kTrailLagTicks : (g_state.trail_count - 1u);
    const uint32_t idx = (g_state.trail_head + kTrailCapacity - 1u - lag) % kTrailCapacity;
    return g_state.trail[idx];
}

// Computes the companion target position mirrored to Rex's opposite lateral side relative to the active blade.
Vec3 compute_mirrored_target(const Vec3& anchor_pos, const Quat& anchor_rot,
                             bool has_active_blade, const Vec3& active_blade_pos,
                             float lat_offset, float trail_offset) {
    Vec3 right{}, forward{};
    float yaw = 0.0f;
    quat_to_xz_basis(anchor_rot, right, forward, yaw);

    float side = 1.0f;  // default to Rex's right
    if (has_active_blade) {
        const float dx = active_blade_pos.x - anchor_pos.x;
        const float dz = active_blade_pos.z - anchor_pos.z;
        const float dot_r = dx * right.x + dz * right.z;
        if (std::fabs(dot_r) > 0.15f) {
            side = (dot_r >= 0.0f) ? -1.0f : 1.0f;
        }
    }

    return Vec3{
        anchor_pos.x + right.x * (side * lat_offset) + forward.x * trail_offset,
        anchor_pos.y,
        anchor_pos.z + right.z * (side * lat_offset) + forward.z * trail_offset,
    };
}

void backup_formation_slot6() {
    if (g_state.slot6_backup.valid) return;
    const uint64_t formation = deref_ptr(g_main_base + kRvaFormationSingleton);
    if (!formation) return;
    const uint64_t slot_addr = formation + kOffFormationMembers + kCompanionFormationSlot * kFormationMemberStride;
    int32_t idx = -1;
    uint64_t h = kInvalidHandle;
    uint8_t stopped = 1u;
    if (read_guest(slot_addr + 0x00ull, idx) &&
        read_guest(slot_addr + 0x08ull, h) &&
        read_guest(slot_addr + 0x10ull, stopped)) {
        g_state.slot6_backup.follow_target_idx = idx;
        g_state.slot6_backup.handle = h;
        g_state.slot6_backup.is_stopped = stopped;
        g_state.slot6_backup.valid = true;
    }
}

void write_formation_slot6(int32_t follow_target_idx, uint64_t handle, uint8_t is_stopped) {
    const uint64_t formation = deref_ptr(g_main_base + kRvaFormationSingleton);
    if (!formation) return;
    const uint64_t slot_addr = formation + kOffFormationMembers + kCompanionFormationSlot * kFormationMemberStride;
    write_guest(slot_addr + 0x00ull, follow_target_idx);
    write_guest(slot_addr + 0x08ull, handle);
    write_guest(slot_addr + 0x10ull, is_stopped);
}

void restore_formation_slot6() {
    if (g_state.slot6_backup.valid) {
        write_formation_slot6(g_state.slot6_backup.follow_target_idx,
                              g_state.slot6_backup.handle,
                              g_state.slot6_backup.is_stopped);
    } else {
        // Exact vanilla empty-slot tuple from GfGamePlayerFormation::ctor (0x31f900): {-1, ~0ull, 1}.
        write_formation_slot6(-1, kInvalidHandle, 1u);
    }
}

void deactivate_companion(::Ctx* c, const char* reason, bool became_active_blade) {
    if (!g_state.active) return;

    const uint64_t old_h = g_state.other_handle;
    const uint64_t old_prop = g_state.other_prop;
    const uint32_t orig_hier = g_state.orig_hierarchy;

    // 1. Always restore formation slot 6 first (never write -1 to follow_target_idx!).
    restore_formation_slot6();

    // 2. Restore original hierarchy if still pointing to slot 6.
    if (old_prop) {
        uint32_t cur_hier = 0;
        if (read_guest(old_prop + kOffPropPcHierarchy, cur_hier) && cur_hier == kCompanionFormationSlot) {
            write_guest(old_prop + kOffPropPcHierarchy, orig_hier);
        }
    }

    // 3. Leave only if the handle did NOT just become the player's newly-swapped active blade.
    if (!became_active_blade && old_h != 0 && old_h != kInvalidHandle) {
        if (call_get_obj(c, old_h) != 0) {
            const ::Ctx saved = *c;
            c->x[0] = old_h;
            c->v[0].f[0] = 0.0f;
            nxrt::dispatch_call(c, g_main_base + kRvaSetupLeaveGameObj);
            *c = saved;
        }
    }

    NXLOG_I("aegis", "Dual Aegis deactivated (reason=%s, handle=0x%llx, became_active=%d)",
            reason, static_cast<unsigned long long>(old_h), became_active_blade ? 1 : 0);

    g_state.active = false;
    g_state.waking_handle = kInvalidHandle;
    g_state.waking_ticks = 0;
    g_state.other_handle = kInvalidHandle;
    g_state.other_prop = 0;
    g_state.rex_handle = kInvalidHandle;
    g_state.active_blade_handle = kInvalidHandle;
    g_state.orig_hierarchy = 0;
    g_state.cooldown_ticks = kReactivateCooldownTicks;
    reset_trail();
}

// Finds Rex's party slot (0..2) via PartyChangeRequest::fillFromCurrentParty. Returns -1 if Rex is not in party.
int find_rex_party_slot(::Ctx* c, uint64_t scratch) {
    const ::Ctx saved = *c;
    c->x[31] = scratch;
    game::fill_party_request(c, scratch);
    *c = saved;

    for (int slot = 0; slot < 3; ++slot) {
        uint16_t driver_id = 0;
        if (read_guest(scratch + static_cast<uint64_t>(slot) * 20ull, driver_id) && driver_id == kDriverIdRex) {
            return slot;
        }
    }
    return -1;
}

void log_skip_once(uint32_t code, const char* msg) {
    if (!g_state.logged_skip_reason || g_state.last_skip_code != code) {
        g_state.logged_skip_reason = true;
        g_state.last_skip_code = code;
        NXLOG_I("aegis", "probe standby: %s", msg);
    }
}

void tick_dual_aegis(::Ctx* c) {
    if (!g_hooks_armed.load(std::memory_order_relaxed)) return;
    if (!refresh_enabled()) {
        if (g_state.active) deactivate_companion(c, "disabled", false);
        g_state.waking_handle = kInvalidHandle;
        g_state.waking_ticks = 0;
        g_state.logged_skip_reason = false;
        return;
    }

    // 1. Check basic field state (GameMain active/not paused, not event, not MercAssault, party mgr unlocked).
    const game::FieldState fs = game::field_state();
    if (fs.block != game::FieldBlock::None) {
        if (g_state.active) deactivate_companion(c, "field_blocked", false);
        reset_pending_wake();
        log_skip_once(1u + static_cast<uint32_t>(fs.block), "field_state blocked (paused/event/loading)");
        return;
    }

    // 2. Check battle mode bits early (fast memory read).
    if (game::game_mode_bit(0) || game::game_mode_bit(1)) {
        if (g_state.active) deactivate_companion(c, "battle_mode_bit", false);
        reset_pending_wake();
        log_skip_once(20u, "battle mode bit active");
        return;
    }

    const uint64_t scratch = game::request_buffer_below_sp(c);
    if (!scratch) return;

    // 3. Check game mode (base game !isIra and !in_battle) and main menu.
    const ::Ctx saved_mode = *c;
    c->x[31] = scratch;
    const game::GameMode gm = game::query_game_mode(c);
    *c = saved_mode;

    if (gm.ira) {
        if (g_state.active) deactivate_companion(c, "ira_mode", false);
        reset_pending_wake();
        log_skip_once(21u, "Torna/Ira mode active");
        return;
    }
    if (gm.in_battle) {
        if (g_state.active) deactivate_companion(c, "in_battle", false);
        reset_pending_wake();
        log_skip_once(22u, "in battle");
        return;
    }
    if (is_main_menu_open(c, scratch)) {
        if (g_state.active) deactivate_companion(c, "main_menu", false);
        reset_pending_wake();
        log_skip_once(23u, "main menu open");
        return;
    }

    // 4. Find Rex in active 3-member party.
    const int rex_slot = find_rex_party_slot(c, scratch);
    if (rex_slot < 0) {
        if (g_state.active) deactivate_companion(c, "rex_not_in_party", false);
        reset_pending_wake();
        log_skip_once(24u, "Rex not in active party");
        return;
    }

    // 5. Verify BOTH Pyra (1001) and Mythra (1002) are actually present (blade.state == 1, not absent/left-party
    // in story), bonded to Rex, and currently equipped in valid GfGameParty blade slots (also handles NG+ slot
    // reordering instead of hardcoding slot 0 / slot 3).
    const bool pyra_present = call_is_blade_in_active_party(c, kBladeIdPyra) &&
                              call_get_blade_driver_id(c, kBladeIdPyra) == kDriverIdRex;
    const bool mythra_present = call_is_blade_in_active_party(c, kBladeIdMythra) &&
                                call_get_blade_driver_id(c, kBladeIdMythra) == kDriverIdRex;
    const int32_t pyra_slot = pyra_present ? call_get_driver_blade_slot(c, kDriverIdRex, kBladeIdPyra) : -1;
    const int32_t mythra_slot = mythra_present ? call_get_driver_blade_slot(c, kDriverIdRex, kBladeIdMythra) : -1;

    if (!pyra_present || !mythra_present ||
        pyra_slot < 0 || pyra_slot >= kMaxPartyBladeSlots ||
        mythra_slot < 0 || mythra_slot >= kMaxPartyBladeSlots ||
        pyra_slot == mythra_slot) {
        if (g_state.active) deactivate_companion(c, "aegis_unavailable", false);
        reset_pending_wake();
        log_skip_once(31u, "Pyra and Mythra not both present & equipped on Rex (story absence / not unlocked / unequipped)");
        return;
    }

    // 6. Query Rex, live active Blade (-1), Pyra (pyra_slot), and Mythra (mythra_slot).
    // Only activate Dual Aegis when Rex's CURRENTLY active Blade is actually Pyra or Mythra so
    // switching to other Blades (e.g. via [xc2] party_switch) never gets hijacked back to Pyra/Mythra!
    const uint64_t rex_h = call_get_party_handle(c, static_cast<uint32_t>(rex_slot), 0u);
    const uint64_t cur_active_h = call_get_handle_blade(c, static_cast<uint32_t>(rex_slot), -1);
    const uint64_t pyra_h = call_get_handle_blade(c, static_cast<uint32_t>(rex_slot), pyra_slot);
    const uint64_t mythra_h = call_get_handle_blade(c, static_cast<uint32_t>(rex_slot), mythra_slot);

    if (rex_h == 0 || rex_h == kInvalidHandle ||
        pyra_h == 0 || pyra_h == kInvalidHandle ||
        mythra_h == 0 || mythra_h == kInvalidHandle ||
        pyra_h == mythra_h) {
        if (g_state.active) deactivate_companion(c, "handles_missing", false);
        reset_pending_wake();
        log_skip_once(25u, "Rex/Pyra/Mythra handles unavailable (loading)");
        return;
    }

    const bool active_is_pyra = (cur_active_h == pyra_h);
    const bool active_is_mythra = (cur_active_h == mythra_h);
    if (!active_is_pyra && !active_is_mythra) {
        if (g_state.active) deactivate_companion(c, "other_blade_active", false);
        reset_pending_wake();
        log_skip_once(29u, "Rex currently has a non-Aegis Blade active");
        return;
    }

    const bool mythra_active = active_is_mythra;
    const uint64_t active_h = cur_active_h;
    const uint64_t other_h = mythra_active ? pyra_h : mythra_h;

    // When [xc2] party_switch sets Pyra or Mythra as the player-controlled leader (formation slot 0),
    // the game instantiates both Aegis forms with PlayerCtrl (no AICtrl). Pause Dual Aegis while
    // Pyra/Mythra is personally controlled so player control is never stolen, and resume seamlessly
    // the moment control returns to Rex or any other Driver.
    const uint64_t formation = deref_ptr(g_main_base + kRvaFormationSingleton);
    uint64_t leader_h = kInvalidHandle;
    if (formation && read_guest(formation + kOffFormationMembers + 0x08ull, leader_h) &&
        (leader_h == pyra_h || leader_h == mythra_h)) {
        if (g_state.active) deactivate_companion(c, "aegis_is_leader", false);
        reset_pending_wake();
        log_skip_once(30u, "Pyra/Mythra is currently player-controlled leader (party_switch)");
        return;
    }

    const uint64_t rex_obj = call_get_obj(c, rex_h);
    const uint64_t other_obj = call_get_obj(c, other_h);
    if (!rex_obj) {
        if (g_state.active) deactivate_companion(c, "rex_obj_unloaded", false);
        reset_pending_wake();
        log_skip_once(26u, "Rex GfObj not yet resident");
        return;
    }
    if (g_state.active && !other_obj) {
        deactivate_companion(c, "other_obj_unloaded", false);
        return;
    }

    // 6. If already active, validate continuity (detect map change or Pyra<->Mythra swap).
    if (g_state.active) {
        if (g_state.other_handle != other_h || g_state.rex_handle != rex_h || g_state.mythra_was_active != mythra_active) {
            const bool swapped_to_other = (g_state.other_handle == active_h);
            deactivate_companion(c, swapped_to_other ? "aegis_swapped" : "handle_changed", swapped_to_other);
            return;
        }
        // Keep formation slot 6 pinned in case game logic rewrote it, and record Rex's safe trail.
        const uint64_t rex_prop = deref_ptr(rex_obj + kOffGfObjProperty);
        uint32_t rex_hier = 0;
        if (rex_prop) read_guest(rex_prop + kOffPropPcHierarchy, rex_hier);
        write_formation_slot6(static_cast<int32_t>(rex_hier), other_h, 0u);
        Vec3 rex_pos_now{};
        Quat rex_rot_now{};
        if (read_obj_world_transform(rex_obj, rex_pos_now, rex_rot_now)) {
            push_rex_trail(rex_pos_now, rex_rot_now);
        }
        return;
    }

    // Cooldown after a recent deactivation/swap before re-awakening.
    if (g_state.cooldown_ticks > 0) {
        --g_state.cooldown_ticks;
        return;
    }

    // 7. Read Rex's property & transform first (inactive Aegis in STAY may not have GfObj/GfComProperty until enterStayObject!).
    const uint64_t rex_prop = deref_ptr(rex_obj + kOffGfObjProperty);
    if (!rex_prop) {
        log_skip_once(27u, "Rex GfComProperty missing");
        return;
    }

    Vec3 rex_pos{};
    Quat rex_rot{};
    if (!read_obj_world_transform(rex_obj, rex_pos, rex_rot)) {
        log_skip_once(28u, "Rex world transform unreadable");
        return;
    }

    Vec3 active_pos{};
    Quat active_rot{};
    const uint64_t active_obj = call_get_obj(c, active_h);
    const bool has_active_pos = active_obj && read_obj_world_transform(active_obj, active_pos, active_rot);

    const Vec3 spawn_pos = compute_mirrored_target(
        rex_pos, rex_rot, has_active_pos, active_pos, kLateralOffsetIdle, kTrailingOffsetIdle);
    Vec3 right{}, forward{};
    float yaw = 0.0f;
    quat_to_xz_basis(rex_rot, right, forward, yaw);
    const Vec3 spawn_rot{0.0f, yaw, 0.0f};

    // Phase A: If inactive Aegis is still in STAY (no GfObj or no GfComProperty yet), copy setup transform and
    // call enterStayObject once, then wait for GfObjManager to materialize its components on subsequent ticks.
    uint64_t other_prop = other_obj ? deref_ptr(other_obj + kOffGfObjProperty) : 0;
    if (!other_obj || !other_prop) {
        if (g_state.waking_handle != other_h) {
            const uint64_t pos_guest = scratch + 0x10ull;
            const uint64_t rot_guest = scratch + 0x20ull;
            write_guest(pos_guest, spawn_pos);
            write_guest(rot_guest, spawn_rot);
            {
                const ::Ctx saved = *c;
                c->x[31] = scratch;
                c->x[0] = other_h;
                c->x[1] = pos_guest;
                c->x[2] = rot_guest;
                nxrt::dispatch_call(c, g_main_base + kRvaCopyTransformToSetup);
                *c = saved;
            }
            {
                const ::Ctx saved = *c;
                c->x[31] = scratch;
                c->x[0] = other_h;
                nxrt::dispatch_call(c, g_main_base + kRvaEnterStayObject);
                *c = saved;
            }
            g_state.waking_handle = other_h;
            g_state.waking_ticks = 0;
            NXLOG_I("aegis",
                    "waking STAY companion handle=0x%llx (other_obj=0x%llx other_prop=0x%llx rex_obj=0x%llx rex_prop=0x%llx)",
                    static_cast<unsigned long long>(other_h),
                    static_cast<unsigned long long>(other_obj),
                    static_cast<unsigned long long>(other_prop),
                    static_cast<unsigned long long>(rex_obj),
                    static_cast<unsigned long long>(rex_prop));
            // Re-check immediately in case enterStayObject materialized synchronously.
            const uint64_t obj_now = call_get_obj(c, other_h);
            other_prop = obj_now ? deref_ptr(obj_now + kOffGfObjProperty) : 0;
            if (!obj_now || !other_prop) return;
        } else {
            ++g_state.waking_ticks;
            if (g_state.waking_ticks == 120u) {
                NXLOG_W("aegis",
                        "STAY companion still without GfComProperty after 120 ticks (handle=0x%llx obj=0x%llx prop=0x%llx)",
                        static_cast<unsigned long long>(other_h),
                        static_cast<unsigned long long>(other_obj),
                        static_cast<unsigned long long>(other_prop));
            }
            return;
        }
    } else {
        // Already materialized (previously left via setupLeaveGameObj): copy transform & enterStayObject.
        const uint64_t pos_guest = scratch + 0x10ull;
        const uint64_t rot_guest = scratch + 0x20ull;
        write_guest(pos_guest, spawn_pos);
        write_guest(rot_guest, spawn_rot);
        {
            const ::Ctx saved = *c;
            c->x[31] = scratch;
            c->x[0] = other_h;
            c->x[1] = pos_guest;
            c->x[2] = rot_guest;
            nxrt::dispatch_call(c, g_main_base + kRvaCopyTransformToSetup);
            *c = saved;
        }
        {
            const ::Ctx saved = *c;
            c->x[31] = scratch;
            c->x[0] = other_h;
            nxrt::dispatch_call(c, g_main_base + kRvaEnterStayObject);
            *c = saved;
        }
    }

    // Phase B: Object & GfComProperty are resident.
    // Assign companion slot 6 and clear is_player BEFORE setupEnterGameObj so that when [xc2] party_switch
    // has Pyra/Mythra as leader (orig_hier == 0), waking the sibling Aegis keeps it as an AI follower and
    // never steals player control!
    uint32_t rex_hier = 0;
    uint32_t orig_hier = 0;
    read_guest(rex_prop + kOffPropPcHierarchy, rex_hier);
    read_guest(other_prop + kOffPropPcHierarchy, orig_hier);

    backup_formation_slot6();
    write_guest(other_prop + kOffPropPcHierarchy, kCompanionFormationSlot);
    write_formation_slot6(static_cast<int32_t>(rex_hier), other_h, 0u);
    {
        const ::Ctx saved = *c;
        c->x[31] = scratch;
        c->x[0] = other_prop;
        c->x[1] = 0u;
        nxrt::dispatch_call(c, g_main_base + kRvaSetActorIsPlayer);
        *c = saved;
    }

    {
        const ::Ctx saved = *c;
        c->x[31] = scratch;
        c->x[0] = other_h;
        c->v[0].f[0] = kEnterFadeSeconds;
        nxrt::dispatch_call(c, g_main_base + kRvaSetupEnterGameObj);
        *c = saved;
    }

    // Re-assert slot 6 & non-player after setupEnterGameObj in case it refreshed hierarchy.
    write_guest(other_prop + kOffPropPcHierarchy, kCompanionFormationSlot);
    write_formation_slot6(static_cast<int32_t>(rex_hier), other_h, 0u);

    reset_trail();
    push_rex_trail(rex_pos, rex_rot);
    g_state.locked_target = spawn_pos;
    g_state.has_locked_target = true;

    g_state.active = true;
    g_ever_activated.store(true, std::memory_order_relaxed);
    g_state.waking_handle = kInvalidHandle;
    g_state.waking_ticks = 0;
    g_state.other_handle = other_h;
    g_state.other_prop = other_prop;
    g_state.rex_handle = rex_h;
    g_state.active_blade_handle = active_h;
    g_state.orig_hierarchy = orig_hier;
    g_state.mythra_was_active = mythra_active;
    g_state.logged_skip_reason = false;

    const uint64_t final_other_obj = call_get_obj(c, other_h);
    NXLOG_I("aegis",
            "Dual Aegis ACTIVATED: rex_slot=%d active=%s companion=%s handle=0x%llx obj=0x%llx "
            "prop=0x%llx orig_hier=%u -> slot=%u follow_target=%u spawn=(%.2f,%.2f,%.2f)",
            rex_slot,
            mythra_active ? "Mythra(1002)" : "Pyra(1001)",
            mythra_active ? "Pyra(1001)" : "Mythra(1002)",
            static_cast<unsigned long long>(other_h),
            static_cast<unsigned long long>(final_other_obj),
            static_cast<unsigned long long>(other_prop),
            orig_hier, kCompanionFormationSlot, rex_hier,
            spawn_pos.x, spawn_pos.y, spawn_pos.z);
}

void wrap_game_applet_update(::Ctx* c) {
    if (g_orig_game_applet_update) g_orig_game_applet_update(c);
    if (c && g_main_base) tick_dual_aegis(c);
}

void wrap_task_field_sensor_execute(::Ctx* c) {
    const uint64_t bb = c ? c->x[1] : 0;
    if (g_orig_task_field_sensor_execute) g_orig_task_field_sensor_execute(c);
    if (!c || !g_main_base || !g_state.active || !bb) return;

    uint64_t prop = 0;
    if (!read_guest(bb + kOffBlackBoardProp, prop) || prop != g_state.other_prop) return;

    const uint64_t rex_obj = call_get_obj(c, g_state.rex_handle);
    if (!rex_obj) return;

    Vec3 rex_pos{};
    Quat rex_rot{};
    if (!read_obj_world_transform(rex_obj, rex_pos, rex_rot)) return;

    Vec3 active_pos{};
    Quat active_rot{};
    const uint64_t active_obj = call_get_obj(c, g_state.active_blade_handle);
    const bool has_active_pos = active_obj && read_obj_world_transform(active_obj, active_pos, active_rot);

    Vec3 comp_pos{};
    Quat comp_rot{};
    const uint64_t comp_obj = call_get_obj(c, g_state.other_handle);
    const bool has_comp_pos = comp_obj && read_obj_world_transform(comp_obj, comp_pos, comp_rot);

    // 1. Follow Rex's ~0.37s lagged breadcrumb (always on Rex's own valid NavMesh path -> anti-wall-clip).
    const TrailSample lagged = sample_lagged_rex(rex_pos, rex_rot);
    const bool rex_running = lagged.speed > 1.8f;

    // 2. Smoothly tuck lateral offset in while running so narrow corridors/walls never snag the companion,
    //    and open out to the opposite staggered side when Rex slows down or stops.
    const float desired_lat = rex_running ? kLateralOffsetRun : kLateralOffsetIdle;
    g_state.smoothed_lat += (desired_lat - g_state.smoothed_lat) * 0.08f;
    const float trail_off = rex_running ? kTrailingOffsetRun : kTrailingOffsetIdle;

    Vec3 desired = compute_mirrored_target(
        lagged.pos, lagged.rot, has_active_pos, active_pos, g_state.smoothed_lat, trail_off);

    // 3. Hysteresis start/stop so Pyra & Mythra do not start/stop on the exact same frame.
    Vec3 final_target = desired;
    if (has_comp_pos) {
        const float dist_to_rex = dist_xz(comp_pos, rex_pos);
        const float dy_rex = std::fabs(comp_pos.y - rex_pos.y);
        if (dist_to_rex > kWarpSnapDist || dy_rex > 4.5f) {
            // Far away or fell off ledge: snap target directly to Rex to trigger native warp/recovery.
            g_state.companion_moving = true;
            g_state.has_locked_target = true;
            g_state.locked_target = rex_pos;
            final_target = rex_pos;
            g_state.idle_ticks = 0;
        } else {
            const float dist_to_desired = dist_xz(comp_pos, desired);
            if (!g_state.companion_moving) {
                if (dist_to_desired > kStartMoveDist) {
                    g_state.companion_moving = true;
                    g_state.idle_ticks = 0;
                } else {
                    // Stay planted at locked_target (desynchronizes idle/start from active blade).
                    ++g_state.idle_ticks;
                    if (!g_state.has_locked_target) {
                        g_state.locked_target = comp_pos;
                        g_state.has_locked_target = true;
                    }
                    final_target = g_state.locked_target;
                }
            }
            if (g_state.companion_moving) {
                g_state.locked_target = desired;
                g_state.has_locked_target = true;
                final_target = desired;
                if (!rex_running && dist_to_desired < kStopMoveDist) {
                    g_state.companion_moving = false;
                    g_state.locked_target = comp_pos;
                }
            }
        }
    }

    write_guest(bb + kOffBlackBoardTargetPos, final_target);
    write_guest(bb + kOffBlackBoardFollowPos, final_target);

    if (!g_state.logged_sensor_hit) {
        g_state.logged_sensor_hit = true;
        NXLOG_I("aegis",
                "TaskFieldSensor::execute (0x5d6c40) post-hook driving companion slot %u: target=(%.2f,%.2f,%.2f)",
                kCompanionFormationSlot, final_target.x, final_target.y, final_target.z);
    }
}

// Virtual guard on AICtrl::update (0x5f5200, called via call_indirect at 0x5ed458):
// Vanilla f_71005f5200 skips AIAgentField::update (f_71005d4790) when prop->hierarchy == -1, but does not
// check formation->members[hierarchy].follow_target_idx < 0. During fast-travel or party-menu formation
// rebuilds, members[] is transiently reset to -1 and any of the 6 field-AI tasks reading formation+0x260
// would index members[(uint32_t)-1] and AV. Temporarily masking hier to -1 for that tick takes vanilla's
// clean skip path (L_71005f5250) while preserving non-field ctrl updates.
void wrap_ai_ctrl_update(::Ctx* c) {
    uint64_t masked_prop = 0;
    uint32_t saved_hier = 0;
    // Keep guard active for the rest of the session once Dual Aegis has ever been activated so
    // toggling [xc2] dual_aegis off live never lets a trailing follow_idx == -1 tick slip into f_71005d7780.
    if (c && g_main_base &&
        (g_state.active || g_enabled.load(std::memory_order_relaxed) || g_ever_activated.load(std::memory_order_relaxed))) {
        const uint64_t prop = c->x[2];
        const uint64_t formation = deref_ptr(g_main_base + kRvaFormationSingleton);
        uint32_t hier = 0;
        if (prop && formation && read_guest(prop + kOffPropPcHierarchy, hier) && hier != ~0u) {
            int32_t follow_idx = -1;
            const bool valid_slot = (hier < 9u) &&
                read_guest(formation + kOffFormationMembers + static_cast<uint64_t>(hier) * kFormationMemberStride, follow_idx) &&
                (follow_idx >= 0 && follow_idx < 9);
            if (!valid_slot) {
                static std::atomic<uint32_t> s_guard_hits{0};
                const uint32_t n = s_guard_hits.fetch_add(1, std::memory_order_relaxed);
                if (n < 8u) {
                    NXLOG_W("aegis",
                            "AICtrl::update (0x5f5200) guard masked transient invalid follow_idx=%d (prop=0x%llx hier=%u active=%d hit=%u)",
                            follow_idx, static_cast<unsigned long long>(prop), hier, g_state.active ? 1 : 0, n + 1u);
                }
                masked_prop = prop;
                saved_hier = hier;
                write_guest(prop + kOffPropPcHierarchy, ~0u);
            }
        }
    }
    if (g_orig_ai_ctrl_update) g_orig_ai_ctrl_update(c);
    if (masked_prop) {
        uint32_t cur = 0;
        if (read_guest(masked_prop + kOffPropPcHierarchy, cur) && cur == ~0u) {
            write_guest(masked_prop + kOffPropPcHierarchy, saved_hier);
        }
    }
}

}  // namespace

bool enabled() {
    return g_enabled.load(std::memory_order_relaxed);
}

void arm_301(uint64_t main_base) {
    g_main_base = main_base;
    const bool env_on = env_flag_enabled("XC2_DUAL_AEGIS_PROBE");
    g_env_forced.store(env_on, std::memory_order_relaxed);
    const bool on = refresh_enabled();

    // Verify every guest helper RVA we might call is present in the lifted dispatch table.
    constexpr uint64_t kRequiredRvas[] = {
        kRvaGameAppletUpdate, kRvaGetBladeDriverId, kRvaIsBladeInActiveParty, kRvaGetDriverBladeSlot,
        kRvaGetHandleDriver, kRvaGetHandleBlade,
        kRvaEnterStayObject, kRvaSetupEnterGameObj, kRvaSetupLeaveGameObj,
        kRvaGetObj, kRvaCopyTransformToSetup, kRvaSetActorIsPlayer, kRvaTaskFieldSensorExecute,
        kRvaAiCtrlUpdate, kRvaUiGetWindowId, kRvaUiOpenRootHandle,
        kRvaUiCloseObjectHandle,
    };
    for (uint64_t rva : kRequiredRvas) {
        if (!nxrt::fn_lookup(main_base + rva)) {
            NXLOG_W("aegis", "dual_aegis disabled: missing lifted fn 0x%llx",
                    static_cast<unsigned long long>(main_base + rva));
            g_hooks_armed.store(false, std::memory_order_relaxed);
            g_enabled.store(false, std::memory_order_relaxed);
            return;
        }
    }

    g_orig_game_applet_update = nxrt::fn_lookup(main_base + kRvaGameAppletUpdate);
    nxrt::fn_register(main_base + kRvaGameAppletUpdate, wrap_game_applet_update);

    g_orig_task_field_sensor_execute = nxrt::fn_lookup(main_base + kRvaTaskFieldSensorExecute);
    nxrt::fn_register(main_base + kRvaTaskFieldSensorExecute, wrap_task_field_sensor_execute);

    g_orig_ai_ctrl_update = nxrt::fn_lookup(main_base + kRvaAiCtrlUpdate);
    nxrt::fn_register(main_base + kRvaAiCtrlUpdate, wrap_ai_ctrl_update);

    g_hooks_armed.store(true, std::memory_order_relaxed);
    NXLOG_I("aegis",
            "dual_aegis=%s ([xc2] dual_aegis; F1 > Gameplay toggles live; 17/17 RVAs verified, hooks 0x%llx/0x%llx/0x%llx)",
            on ? "on" : "off",
            static_cast<unsigned long long>(main_base + kRvaGameAppletUpdate),
            static_cast<unsigned long long>(main_base + kRvaTaskFieldSensorExecute),
            static_cast<unsigned long long>(main_base + kRvaAiCtrlUpdate));
}

}  // namespace xc2::aegis
