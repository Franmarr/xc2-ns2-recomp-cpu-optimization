// SPDX-License-Identifier: GPL-3.0-or-later
//
// XC2 3.0.1 Free Camera MVP / Camera Adapter foundation.
// Hooks ml::ScnObjCam::updateViewMatrix (0x7100bbb0c0) before the engine builds view/proj
// matrices and all 6 world-space CPU frustum culling planes, leaving upstream GfCamera
// state untouched so toggling back to Native restores gameplay/cutscene cameras cleanly.

#include "xc2_freecam.h"
#include "xc2_freecam_math.h"

#include <nxrt/config.h>
#include <nxrt/extras.h>
#include <nxrt/log.h>
#include <nxrt/memory.h>

#include <imgui.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace xc2::freecam {
namespace {

constexpr const char* kTag = "freecam";

// Retail 3.0.1 main-relative offsets for cross-checking the main gameplay camera.
constexpr uint64_t kGfInfoCamPos = 0x11a9b20ULL;

// ml::ScnObjCam::Info offsets verified from lifted c_00fa.cpp (f_7100bbb0c0 / f_7100bbcaa0 / f_7100bc2770).
constexpr uint64_t kCamInfoPtrOff   = 0x80ULL;   // active ScnObjCam::Info* (triple-buffered)
constexpr uint64_t kInfoPosInOff    = 0x10ULL;   // LookAt input pos (vec3)
constexpr uint64_t kInfoPosEffOff   = 0x20ULL;   // effective camera world pos (vec3)
constexpr uint64_t kInfoWorldInOff  = 0x40ULL;   // Direct-Matrix input WorldMat (4x4 row-vector: R, U, Back, +Pos)
constexpr uint64_t kInfoWorldEffOff = 0x80ULL;   // effective WorldMat (4x4 row-vector); ViewMat is inv(WorldMat) at +0xc0
constexpr uint64_t kInfoFlagsOff    = 0x140ULL;  // bit 4 = dirty, bit 0 = Direct-Matrix mode
constexpr uint64_t kInfoFovYOff     = 0x1f8ULL;  // vertical FOV (degrees)
constexpr uint64_t kInfoAspectOff   = 0x200ULL;  // aspect ratio (width / height)
constexpr uint64_t kInfoZNearOff    = 0x204ULL;  // near plane
constexpr uint64_t kInfoZFarOff     = 0x208ULL;  // far plane
constexpr uint64_t kInfoCheckSize   = 0x2d0ULL;

constexpr int kPresetCount = 3;

struct PresetSlot {
    bool saved = false;
    CameraPose pose{};
};

struct State {
    std::mutex mu;
    uint64_t main_base = 0;

    std::atomic<bool> toolkit_enabled{false};
    std::atomic<bool> active{false};
    std::atomic<bool> lock_game_input{true};
    std::atomic<uint64_t> last_config_gen{0};

    bool override_fov = true;
    bool invert_y = false;
    bool hide_hud = false;
    float move_speed = 12.0f;       // world units / sec
    float mouse_sens = 0.00065f;    // rad / raw mouse count
    float roll_speed = 1.2f;        // rad / sec

    uint64_t main_cam_ptr = 0;
    uint64_t last_seen_frame_ms = 0;
    bool have_native = false;
    CameraPose native_pose{};
    CameraPose free_pose{};
    float native_fov = 45.0f;
    float native_znear = 0.1f;
    float native_zfar = 1000.0f;
    float native_aspect = 16.0f / 9.0f;

    double pending_mouse_dx = 0.0;
    double pending_mouse_dy = 0.0;

    PresetSlot presets[kPresetCount]{};

    std::chrono::steady_clock::time_point last_poll = std::chrono::steady_clock::now();
    bool insert_was_down = false;
    bool home_was_down = false;
    bool r_was_down = false;
    bool h_was_down = false;
    bool initialized = false;
};

State& st() {
    static State s;
    return s;
}

uint64_t now_ms() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

bool read_bytes(uint64_t addr, void* dst, size_t n) {
    if (!addr || !nxrt::mem::is_mapped(addr, n)) return false;
    std::memcpy(dst, reinterpret_cast<const void*>(addr), n);
    return true;
}

bool write_bytes(uint64_t addr, const void* src, size_t n) {
    if (!addr || !nxrt::mem::is_mapped(addr, n)) return false;
    std::memcpy(reinterpret_cast<void*>(addr), src, n);
    return true;
}

bool key_down(int vk) {
#ifdef _WIN32
    return (GetAsyncKeyState(vk) & 0x8000) != 0;
#else
    (void)vk;
    return false;
#endif
}

bool is_main_scene_cam_candidate(uint64_t info, float& out_fov, float& out_asp, float& out_zn, float& out_zf) {
    if (!info || !nxrt::mem::is_mapped(info, kInfoCheckSize)) return false;
    float fov = 0.0f, asp = 0.0f, zn = 0.0f, zf = 0.0f;
    std::memcpy(&fov, reinterpret_cast<const void*>(info + kInfoFovYOff), 4);
    std::memcpy(&asp, reinterpret_cast<const void*>(info + kInfoAspectOff), 4);
    std::memcpy(&zn, reinterpret_cast<const void*>(info + kInfoZNearOff), 4);
    std::memcpy(&zf, reinterpret_cast<const void*>(info + kInfoZFarOff), 4);
    if (!std::isfinite(fov) || !std::isfinite(asp) || !std::isfinite(zn) || !std::isfinite(zf)) return false;
    if (fov < 5.0f || fov > 150.0f) return false;
    if (asp < 1.20f || asp > 4.50f) return false;   // excludes 1:1 shadow / cubemap / minimap cameras
    if (zn <= 0.0005f || zn > 25.0f) return false;
    if (zf < 50.0f) return false;                    // excludes close-range UI/portrait cameras
    out_fov = fov;
    out_asp = asp;
    out_zn = zn;
    out_zf = zf;
    return true;
}

void set_active_locked(State& s, bool on) {
    if (on == s.active.load(std::memory_order_relaxed)) return;
    if (on) {
        if (s.have_native) {
            s.free_pose = s.native_pose;
        }
        s.pending_mouse_dx = 0.0;
        s.pending_mouse_dy = 0.0;
        s.active.store(true, std::memory_order_release);
        nxrt::extras::set_hide_hud(s.hide_hud);
        NXLOG_I(kTag, "freecam ON at pos=(%.2f, %.2f, %.2f) yaw=%.1f pitch=%.1f fov=%.1f (cam=0x%llx)",
                s.free_pose.pos[0], s.free_pose.pos[1], s.free_pose.pos[2],
                s.free_pose.yaw * 180.0f / kPi, s.free_pose.pitch * 180.0f / kPi,
                s.free_pose.fov_deg, static_cast<unsigned long long>(s.main_cam_ptr));
    } else {
        s.active.store(false, std::memory_order_release);
        nxrt::extras::set_hide_hud(false);
        s.pending_mouse_dx = 0.0;
        s.pending_mouse_dy = 0.0;
        NXLOG_I(kTag, "freecam OFF (restored native camera)");
    }
}

}  // namespace

void arm_301(uint64_t main_base) {
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    s.main_base = main_base;
    s.active.store(false, std::memory_order_release);
    s.invert_y = nxrt::config_get_bool("xc2", "mouse_invert_y", false);
    s.initialized = true;
    const uint64_t cgen = nxrt::config_generation();
    const bool en = nxrt::config_get_bool("xc2", "freecam", false);
    s.toolkit_enabled.store(en, std::memory_order_release);
    s.last_config_gen.store(cgen, std::memory_order_release);
    if (en) {
        NXLOG_I(kTag, "freecam toolkit armed (press Insert or use F1 > Gameplay to activate)");
    }
}

void sync_config() {
    State& s = st();
    const uint64_t cgen = nxrt::config_generation();
    if (cgen == s.last_config_gen.load(std::memory_order_acquire)) return;
    const bool en = nxrt::config_get_bool("xc2", "freecam", false);
    const bool prev = s.toolkit_enabled.exchange(en, std::memory_order_acq_rel);
    if (!en && s.active.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(s.mu);
        set_active_locked(s, false);
    }
    if (en && !prev) {
        NXLOG_I(kTag, "freecam toolkit enabled (press Insert to toggle camera)");
    }
    if (nxrt::config_generation() == cgen) {
        s.last_config_gen.store(cgen, std::memory_order_release);
    }
}

void on_scn_obj_cam_update(uint64_t cam_ptr) {
    State& s = st();
    if (!cam_ptr || !s.toolkit_enabled.load(std::memory_order_acquire)) return;

    uint64_t info = 0;
    if (!read_bytes(cam_ptr + kCamInfoPtrOff, &info, 8) || !info) return;

    float fov = 0.0f, asp = 0.0f, zn = 0.0f, zf = 0.0f;
    if (!is_main_scene_cam_candidate(info, fov, asp, zn, zf)) return;

    // Read candidate native WorldMat (prefer Direct-Matrix input at +0x40, fallback to effective at +0x80).
    uint32_t flags = 0;
    if (!read_bytes(info + kInfoFlagsOff, &flags, 4)) return;
    float w_mat[16]{};
    CameraPose cand_pose{};
    bool pose_ok = false;
    if ((flags & 1u) != 0 && read_bytes(info + kInfoWorldInOff, w_mat, sizeof w_mat)) {
        pose_ok = world_matrix_to_pose(w_mat, fov, cand_pose);
    }
    if (!pose_ok && read_bytes(info + kInfoWorldEffOff, w_mat, sizeof w_mat)) {
        pose_ok = world_matrix_to_pose(w_mat, fov, cand_pose);
    }
    if (!pose_ok) return;

    std::lock_guard<std::mutex> lk(s.mu);
    const uint64_t t_ms = now_ms();

    // Identify the main scene camera cleanly:
    // - While Freecam is ACTIVE (including Parked mode): NEVER let any secondary camera steal main_cam_ptr
    //   unless main_cam_ptr stops updating for > 1.5 s (map reload).
    // - While in NATIVE mode (active == false): always prefer the ScnObjCam whose world position matches
    //   kGfInfoCamPos within 2 m (and is strictly closer than the previously locked camera), so a dummy/secondary
    //   camera created during boot (e.g. stuck at (0, 2, 10)) can never hold the lock over the real gameplay camera.
    const bool act_now = s.active.load(std::memory_order_acquire);
    bool is_main = (s.main_cam_ptr == cam_ptr);
    if (!is_main) {
        const bool stale = (s.main_cam_ptr == 0) || (t_ms > s.last_seen_frame_ms + 1500ULL);
        if (act_now && !stale) return;  // Freecam active & main camera alive: ignore all secondary cameras

        float cand_gf_dist2 = 1e30f;
        float cur_gf_dist2 = 1e30f;
        bool have_gf = false;
        if (s.main_base) {
            float gf_pos[3]{};
            if (read_bytes(s.main_base + kGfInfoCamPos, gf_pos, sizeof gf_pos) &&
                std::isfinite(gf_pos[0]) && std::isfinite(gf_pos[1]) && std::isfinite(gf_pos[2]) &&
                (gf_pos[0] * gf_pos[0] + gf_pos[1] * gf_pos[1] + gf_pos[2] * gf_pos[2] > 1e-4f)) {
                have_gf = true;
                const float dx = cand_pose.pos[0] - gf_pos[0];
                const float dy = cand_pose.pos[1] - gf_pos[1];
                const float dz = cand_pose.pos[2] - gf_pos[2];
                cand_gf_dist2 = dx * dx + dy * dy + dz * dz;
                if (s.have_native) {
                    const float cx = s.native_pose.pos[0] - gf_pos[0];
                    const float cy = s.native_pose.pos[1] - gf_pos[1];
                    const float cz = s.native_pose.pos[2] - gf_pos[2];
                    cur_gf_dist2 = cx * cx + cy * cy + cz * cz;
                }
            }
        }
        const bool matches_gf_pos = have_gf && (cand_gf_dist2 < 4.0f);
        const bool better_match = matches_gf_pos && (!s.have_native || cand_gf_dist2 + 0.25f < cur_gf_dist2);
        if (better_match || (stale && (matches_gf_pos || (!have_gf && zf >= 200.0f)))) {
            s.main_cam_ptr = cam_ptr;
            is_main = true;
            NXLOG_I(kTag, "locked main ScnObjCam=0x%llx (asp=%.3f fov=%.1f zNear=%.3f zFar=%.1f gf_dist=%.2f)",
                    static_cast<unsigned long long>(cam_ptr), asp, fov, zn, zf,
                    have_gf ? std::sqrt(cand_gf_dist2) : -1.0f);
        }
    }
    if (!is_main) return;

    s.last_seen_frame_ms = t_ms;
    s.native_fov = fov;
    s.native_aspect = asp;
    s.native_znear = zn;
    s.native_zfar = zf;
    // Avoid overwriting native_pose with our own previous-frame Freecam pose during the pre-setMatrix updateViewMatrix call.
    if (!s.active.load(std::memory_order_acquire) || !s.have_native) {
        s.native_pose = cand_pose;
        s.have_native = true;
    } else {
        const float dx = cand_pose.pos[0] - s.free_pose.pos[0];
        const float dy = cand_pose.pos[1] - s.free_pose.pos[1];
        const float dz = cand_pose.pos[2] - s.free_pose.pos[2];
        if (dx * dx + dy * dy + dz * dz > 1e-4f ||
            std::fabs(cand_pose.yaw - s.free_pose.yaw) > 1e-3f ||
            std::fabs(cand_pose.pitch - s.free_pose.pitch) > 1e-3f) {
            s.native_pose = cand_pose;
        }
    }

    if (!s.active.load(std::memory_order_acquire)) return;

    // Inject our 6DoF WorldMat + pos + FOV BEFORE updateViewMatrix runs so the engine
    // computes effective worldMat, viewMat, projMat, and all 6 world-space CPU frustum culling planes from it.
    float out_w[16]{};
    pose_to_world_matrix(s.free_pose, out_w);
    write_bytes(info + kInfoWorldInOff, out_w, sizeof out_w);
    write_bytes(info + kInfoPosInOff, s.free_pose.pos, sizeof s.free_pose.pos);
    write_bytes(info + kInfoPosEffOff, s.free_pose.pos, sizeof s.free_pose.pos);
    const uint32_t new_flags = flags | 0x11u;  // Dirty (0x10) + Direct-Matrix (0x01)
    write_bytes(info + kInfoFlagsOff, &new_flags, 4);
    if (s.override_fov) {
        const float want_fov = std::clamp(s.free_pose.fov_deg, 10.0f, 120.0f);
        write_bytes(info + kInfoFovYOff, &want_fov, 4);
    }
}

void on_mouse_delta(double dx, double dy) {
    State& s = st();
    if (!s.active.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(s.mu);
    s.pending_mouse_dx += dx;
    s.pending_mouse_dy += dy;
}

void poll_input(bool focused, bool menu_blocked, bool cursor_wanted) {
    State& s = st();
    if (!s.toolkit_enabled.load(std::memory_order_acquire)) return;

    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(s.mu);
    float dt = std::chrono::duration<float>(now - s.last_poll).count();
    s.last_poll = now;
    dt = std::clamp(dt, 0.0f, 0.1f);

    if (!focused) {
        s.insert_was_down = false;
        s.pending_mouse_dx = 0.0;
        s.pending_mouse_dy = 0.0;
        return;
    }

    // Insert toggles Freecam on/off; Shift+Insert toggles Flight Mode vs Parked Camera (control character).
    const bool ins = key_down(VK_INSERT);
    if (ins && !s.insert_was_down && !menu_blocked && !cursor_wanted) {
        if (key_down(VK_SHIFT) && s.active.load(std::memory_order_relaxed)) {
            const bool next_lock = !s.lock_game_input.load(std::memory_order_relaxed);
            s.lock_game_input.store(next_lock, std::memory_order_release);
            NXLOG_I(kTag, "freecam mode -> %s", next_lock ? "flight (control camera)" : "parked (control character)");
        } else {
            set_active_locked(s, !s.active.load(std::memory_order_relaxed));
        }
    }
    s.insert_was_down = ins;

    // H toggles Hide 2D HUD while Freecam is active (works in both Flight and Parked modes).
    const bool h_down = key_down('H');
    if (h_down && !s.h_was_down && s.active.load(std::memory_order_relaxed) && !menu_blocked && !cursor_wanted) {
        s.hide_hud = !s.hide_hud;
        nxrt::extras::set_hide_hud(s.hide_hud);
        NXLOG_I(kTag, "freecam hide_hud -> %s", s.hide_hud ? "ON" : "OFF");
    }
    s.h_was_down = h_down;

    // When parked (lock_game_input == false), freeze Freecam pose and let keyboard/mouse control the character.
    if (!s.active.load(std::memory_order_relaxed) || !s.lock_game_input.load(std::memory_order_relaxed) ||
        menu_blocked || cursor_wanted) {
        s.pending_mouse_dx = 0.0;
        s.pending_mouse_dy = 0.0;
        return;
    }

    MoveInput mi{};
    if (key_down('W')) mi.forward += 1.0f;
    if (key_down('S')) mi.forward -= 1.0f;
    if (key_down('D')) mi.right += 1.0f;
    if (key_down('A')) mi.right -= 1.0f;
    if (key_down(VK_SPACE) || key_down('E')) mi.up += 1.0f;
    if (key_down(VK_CONTROL) || key_down('Q')) mi.up -= 1.0f;

    if (key_down('C')) mi.roll_delta += s.roll_speed * dt;
    if (key_down('Z')) mi.roll_delta -= s.roll_speed * dt;

    const bool r_down = key_down('R');
    if (r_down && !s.r_was_down) s.free_pose.roll = 0.0f;
    s.r_was_down = r_down;

    if (key_down(VK_PRIOR) || key_down(VK_OEM_6)) {  // PageUp or ']'
        mi.fov_delta += 30.0f * dt;
        s.override_fov = true;
    }
    if (key_down(VK_NEXT) || key_down(VK_OEM_4)) {   // PageDown or '['
        mi.fov_delta -= 30.0f * dt;
        s.override_fov = true;
    }
    const bool home = key_down(VK_HOME);
    if (home && !s.home_was_down) {
        s.free_pose.roll = 0.0f;
        s.free_pose.fov_deg = s.native_fov;
    }
    s.home_was_down = home;

    if (key_down(VK_OEM_PLUS) || key_down(VK_ADD)) {
        s.move_speed = std::clamp(s.move_speed * (1.0f + 1.5f * dt), 0.5f, 200.0f);
    }
    if (key_down(VK_OEM_MINUS) || key_down(VK_SUBTRACT)) {
        s.move_speed = std::clamp(s.move_speed / (1.0f + 1.5f * dt), 0.5f, 200.0f);
    }

    float mult = 1.0f;
    if (key_down(VK_SHIFT)) mult *= 3.0f;
    if (key_down(VK_MENU)) mult *= 0.25f;
    mi.speed = s.move_speed * mult;

    const double dy = s.invert_y ? -s.pending_mouse_dy : s.pending_mouse_dy;
    mi.yaw_delta = static_cast<float>(s.pending_mouse_dx * s.mouse_sens);
    mi.pitch_delta = static_cast<float>(-dy * s.mouse_sens);
    s.pending_mouse_dx = 0.0;
    s.pending_mouse_dy = 0.0;

    step_pose(s.free_pose, mi, dt);
}

bool enabled() {
    return st().toolkit_enabled.load(std::memory_order_acquire);
}

bool is_active() {
    return st().active.load(std::memory_order_acquire);
}

bool wants_mouse_capture() {
    State& s = st();
    return s.active.load(std::memory_order_acquire) && s.lock_game_input.load(std::memory_order_acquire);
}

bool blocks_game_input() {
    State& s = st();
    return s.active.load(std::memory_order_acquire) && s.lock_game_input.load(std::memory_order_acquire);
}

void draw_f1_ui(bool lang_zh) {
    auto tr = [&](const char* zh, const char* en) -> const char* { return lang_zh ? zh : en; };
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);

    bool act = s.active.load(std::memory_order_relaxed);
    if (ImGui::Checkbox(tr("启用自由相机（快捷键 Insert）##fc_act", "Activate Free Camera (Hotkey: Insert)##fc_act"), &act)) {
        set_active_locked(s, act);
    }
    ImGui::SameLine();
    bool lock_in = s.lock_game_input.load(std::memory_order_relaxed);
    if (ImGui::Checkbox(tr("锁定游戏操控（取消=固定机位走角色，Shift+Insert）##fc_lock",
                           "Lock game input (off = park camera & move character, Shift+Insert)##fc_lock"), &lock_in)) {
        s.lock_game_input.store(lock_in, std::memory_order_release);
    }
    if (ImGui::Checkbox(tr("隐藏 2D HUD（纯净摄影，快捷键 H）##fc_hud",
                           "Hide 2D HUD (Clean Photo, Hotkey: H)##fc_hud"), &s.hide_hud)) {
        if (act) nxrt::extras::set_hide_hud(s.hide_hud);
    }

    if (ImGui::Button(tr("对齐当前游戏镜头##fc_snap", "Snap to Native Camera##fc_snap"))) {
        if (s.have_native) s.free_pose = s.native_pose;
    }
    ImGui::SameLine();
    if (ImGui::Button(tr("复位滚转/FOV##fc_reset_rf", "Reset Roll & FOV##fc_reset_rf"))) {
        s.free_pose.roll = 0.0f;
        s.free_pose.fov_deg = s.native_fov;
    }
    ImGui::SameLine();
    ImGui::Checkbox(tr("覆盖 FOV##fc_ovrfov", "Override FOV##fc_ovrfov"), &s.override_fov);

    ImGui::SetNextItemWidth(220.0f);
    ImGui::SliderFloat(tr("移动速度 (m/s)##fc_spd", "Move Speed (m/s)##fc_spd"), &s.move_speed, 0.5f, 120.0f, "%.1f");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(180.0f);
    ImGui::SliderFloat(tr("垂直 FOV (°)##fc_fov", "Vertical FOV (°)##fc_fov"), &s.free_pose.fov_deg, 10.0f, 120.0f, "%.1f");

    float sens_ui = s.mouse_sens * 1000.0f;
    ImGui::SetNextItemWidth(220.0f);
    if (ImGui::SliderFloat(tr("鼠标灵敏度##fc_sens", "Mouse Sensitivity##fc_sens"), &sens_ui, 0.05f, 3.00f, "%.2f")) {
        s.mouse_sens = sens_ui * 0.001f;
    }
    ImGui::SameLine();
    ImGui::Checkbox(tr("反转 Y 轴##fc_invy", "Invert Y##fc_invy"), &s.invert_y);

    // 3 quick camera pose presets for A/B screenshots & PBR inspection.
    ImGui::TextDisabled("%s", tr("机位预设（用于 A/B 对比截图）：", "Camera Presets (for A/B screenshots):"));
    for (int i = 0; i < kPresetCount; ++i) {
        ImGui::PushID(i);
        char save_lbl[48], load_lbl[48];
        std::snprintf(save_lbl, sizeof save_lbl, tr("保存 #%d", "Save #%d"), i + 1);
        std::snprintf(load_lbl, sizeof load_lbl, tr("载入 #%d", "Load #%d"), i + 1);
        if (i > 0) ImGui::SameLine();
        if (ImGui::Button(save_lbl)) {
            s.presets[i].pose = act ? s.free_pose : s.native_pose;
            s.presets[i].saved = true;
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(!s.presets[i].saved);
        if (ImGui::Button(load_lbl)) {
            s.free_pose = s.presets[i].pose;
            set_active_locked(s, true);
        }
        ImGui::EndDisabled();
        ImGui::PopID();
    }

    const CameraPose& show = act ? s.free_pose : s.native_pose;
    ImGui::TextDisabled(
        tr("状态：%s | 坐标 (%.2f, %.2f, %.2f) | 偏航/俯仰/滚转 (%.1f°, %.1f°, %.1f°) | FOV %.1f° | Cam 0x%llx",
           "Mode: %s | Pos (%.2f, %.2f, %.2f) | Y/P/R (%.1f°, %.1f°, %.1f°) | FOV %.1f° | Cam 0x%llx"),
        act ? tr("自由相机", "Freecam") : tr("原版", "Native"),
        show.pos[0], show.pos[1], show.pos[2],
        show.yaw * 180.0f / kPi, show.pitch * 180.0f / kPi, show.roll * 180.0f / kPi,
        show.fov_deg, static_cast<unsigned long long>(s.main_cam_ptr));
    ImGui::TextDisabled("%s",
        tr("键位：WASD 移动 | Space/E 上升 | Ctrl/Q 下降 | 鼠标旋转 | Z/C 滚转(R 复位) | H 隐藏 HUD | [ ] 或 PgUp/PgDn 调 FOV | +/- 调速 | Shift 加速 / Alt 慢速",
           "Keys: WASD move | Space/E up | Ctrl/Q down | Mouse look | Z/C roll (R reset) | H hide HUD | [ ] or PgUp/PgDn FOV | +/- speed | Shift fast / Alt slow"));
}

}  // namespace xc2::freecam
