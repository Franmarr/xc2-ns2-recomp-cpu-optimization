// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone translucent UE-style enhancement & PBR tuning overlay (End hotkey) with 5-Tab adaptive cards.
#include "extras/pbr_overlay.h"
#include "pbr_preset.h"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

#include "nxrt/config.h"
#include "nxrt/extras.h"
#include "nxrt/log.h"

namespace nxrt::extras {
namespace {

// Follows the F1 menu language; the top bar EN / 中文 button overrides it until the menu language changes.
std::atomic<bool> g_lang_zh{true};
bool lang_zh() { return g_lang_zh.load(std::memory_order_relaxed); }
const char* tr(const char* zh, const char* en) { return lang_zh() ? zh : en; }

constexpr const char* kTag = "pbr-ui";

const char* weather_id_name(uint32_t wid, bool zh) {
    switch (wid) {
        case 0:  return zh ? "晴天" : "Clear";
        case 1:  return zh ? "阴天" : "Overcast";
        case 2:  return zh ? "雷" : "Thunder";
        case 3:  return zh ? "雨" : "Rain";
        case 4:  return zh ? "雷雨" : "Thunderstorm";
        case 5:  return zh ? "暴风雨" : "Storm";
        case 6:  return zh ? "雾" : "Fog";
        case 7:  return zh ? "雪" : "Snow";
        case 8:  return zh ? "沙尘暴" : "Sandstorm";
        case 9:  return zh ? "喷气结晶" : "Crystal Squall";
        case 10: return zh ? "地热喷射" : "Heat Wave";
        case 11: return zh ? "夜香" : "Spore Mist";
        case 12: return zh ? "阴天" : "Cloudy";
        case 13: return zh ? "极光" : "Aurora";
        case 14: return zh ? "云海雾" : "Cloud Sea Fog";
        default: return nullptr;
    }
}

void format_map_display(uint32_t map_id, const char* map_name, const char* map_res, char* out, size_t n) {
    if (map_name && map_name[0] && map_res && map_res[0]) {
        std::snprintf(out, n, "%s (%s / #%u)", map_name, map_res, map_id);
    } else if (map_name && map_name[0]) {
        std::snprintf(out, n, "%s (#%u)", map_name, map_id);
    } else if (map_res && map_res[0]) {
        std::snprintf(out, n, "%s (#%u)", map_res, map_id);
    } else {
        std::snprintf(out, n, "#%u", map_id);
    }
}

// ---- External JSON presets & hot-reload (PbrLookDevLive only) ----------------------------------------------------------------------
std::filesystem::path default_presets_dir() {
    static const std::filesystem::path dir = [] {
        const std::string save_dir = config_get_str("fs", "save_dir", "");
        if (!save_dir.empty()) {
            std::error_code ec;
            std::filesystem::path parent = std::filesystem::path(save_dir).parent_path();
            if (!parent.empty() && std::filesystem::exists(parent, ec)) {
                return parent / "pbr_presets";
            }
        }
        return std::filesystem::path("pbr_presets");
    }();
    return dir;
}

std::filesystem::path dir_config_path() {
    return default_presets_dir() / "preset_dir.txt";
}

// ---- Conditional PBR Live Workbench Launcher (both installed package & dev checkout, zero CMD black box) ---------------------------
struct WorkbenchLauncherInfo {
    bool available = false;
    std::filesystem::path script_path;
    std::filesystem::path cmd_path;
    std::filesystem::path app_root;
    std::filesystem::path alive_path;
    std::filesystem::path log_path;
    bool elevated = false;
};

const WorkbenchLauncherInfo& workbench_launcher_info() {
    static const WorkbenchLauncherInfo info = [] {
        WorkbenchLauncherInfo out;
        std::error_code ec;
        std::vector<std::filesystem::path> roots;
        const std::string save_dir = config_get_str("fs", "save_dir", "");
        if (!save_dir.empty()) {
            std::filesystem::path sp(save_dir);
            if (sp.has_parent_path()) {
                std::filesystem::path work_dir = sp.parent_path();
                if (!work_dir.empty() && work_dir != ".") {
                    out.alive_path = work_dir / "scene_scan" / "workbench_alive.json";
                    out.log_path = work_dir / "scene_scan" / "workbench_server.log";
                    std::filesystem::path repo_cand = work_dir.parent_path();
                    if (!repo_cand.empty()) roots.push_back(repo_cand);
                }
            }
        }
        {
            std::filesystem::path cur = std::filesystem::current_path(ec);
            for (int i = 0; i < 4 && !cur.empty(); ++i) {
                roots.push_back(cur);
                std::filesystem::path p = cur.parent_path();
                if (p == cur) break;
                cur = p;
            }
        }
#ifdef _WIN32
        {
            wchar_t mod_buf[MAX_PATH] = {};
            const DWORD n = GetModuleFileNameW(nullptr, mod_buf, MAX_PATH);
            if (n > 0 && n < MAX_PATH) {
                std::filesystem::path cur = std::filesystem::path(mod_buf).parent_path();
                for (int i = 0; i < 5 && !cur.empty(); ++i) {
                    roots.push_back(cur);
                    std::filesystem::path p = cur.parent_path();
                    if (p == cur) break;
                    cur = p;
                }
            }
            HANDLE tok = nullptr;
            if (OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok)) {
                TOKEN_ELEVATION elev{};
                DWORD ret_len = 0;
                if (GetTokenInformation(tok, TokenElevation, &elev, sizeof(elev), &ret_len)) {
                    out.elevated = (elev.TokenIsElevated != 0);
                }
                CloseHandle(tok);
            }
        }
#endif
        for (const auto& r : roots) {
            // 1. Installed release package layout: <install_root>/app/tools/pbr/workbench_server.py
            // 2. Development repo layout:          <repo>/tools/pbr/workbench_server.py
            const std::filesystem::path cands[2] = {
                r / "app" / "tools" / "pbr" / "workbench_server.py",
                r / "tools" / "pbr" / "workbench_server.py",
            };
            for (const auto& script : cands) {
                if (std::filesystem::is_regular_file(script, ec)) {
                    out.available = true;
                    out.script_path = script;
                    out.cmd_path = script.parent_path() / "launch-workbench.cmd";
                    out.app_root = r;
                    if (out.alive_path.empty()) {
                        out.alive_path = r / "work" / "scene_scan" / "workbench_alive.json";
                    }
                    if (out.log_path.empty()) {
                        out.log_path = r / "work" / "scene_scan" / "workbench_server.log";
                    }
                    break;
                }
            }
            if (out.available) break;
        }
        return out;
    }();
    return info;
}

struct WorkbenchRuntimeStatus {
    bool online = false;
    bool starting = false;
    bool launch_failed = false;
    std::string url = "http://127.0.0.1:17654/";
    std::chrono::steady_clock::time_point last_poll{};
    std::chrono::steady_clock::time_point launch_until{};
};

WorkbenchRuntimeStatus& workbench_runtime_status() {
    static WorkbenchRuntimeStatus st;
    return st;
}

#ifdef _WIN32
bool python_has_pil_and_numpy(const std::filesystem::path& py_exe) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(py_exe, ec)) return false;
    // Fast path for bundled embeddable Python: check Lib/site-packages/PIL and numpy directly.
    const auto site = py_exe.parent_path() / "Lib" / "site-packages";
    if (std::filesystem::is_directory(site / "PIL", ec) && std::filesystem::is_directory(site / "numpy", ec)) {
        return true;
    }
    // Fallback probe for external system/venv Python (silent, no console window).
    std::wstring cmd = L"\"" + py_exe.wstring() + L"\" -B -c \"import PIL, numpy\"";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(py_exe.c_str(), cmd.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        return false;
    }
    const DWORD wait_rc = WaitForSingleObject(pi.hProcess, 2500);
    DWORD exit_code = 1;
    if (wait_rc == WAIT_OBJECT_0) {
        GetExitCodeProcess(pi.hProcess, &exit_code);
    } else {
        TerminateProcess(pi.hProcess, 1);
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return exit_code == 0;
}

std::filesystem::path find_python_for_workbench(const WorkbenchLauncherInfo& info) {
    std::vector<std::filesystem::path> cands;
    // 1. Installed package bundled Python
    cands.push_back(info.app_root / "app" / "tools" / "python" / "python.exe");
    // 2. Explicit XC2_PYTHON env
    if (const wchar_t* env_py = _wgetenv(L"XC2_PYTHON"); env_py && env_py[0]) {
        cands.emplace_back(env_py);
    }
    // 3. Dev release-stage bundled Python
    cands.push_back(info.app_root / "xc2" / "build" / "release" / "tools" / "python" / "python.exe");
    // 4. python.exe on PATH
    wchar_t path_buf[MAX_PATH] = {};
    if (SearchPathW(nullptr, L"python.exe", nullptr, MAX_PATH, path_buf, nullptr) > 0) {
        cands.emplace_back(path_buf);
    }
    for (const auto& c : cands) {
        if (python_has_pil_and_numpy(c)) return c;
    }
    return {};
}
#endif

bool workbench_poll_online(const WorkbenchLauncherInfo& info, std::string& out_url) {
    out_url = "http://127.0.0.1:17654/";
    if (!info.available || info.alive_path.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(info.alive_path, ec)) return false;
    std::ifstream ifs(info.alive_path, std::ios::binary);
    if (!ifs) return false;
    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    unsigned long pid = 0;
    {
        const size_t pos = body.find("\"pid\"");
        if (pos != std::string::npos) {
            const size_t col = body.find(':', pos + 5);
            if (col != std::string::npos) {
                const char* p = body.c_str() + col + 1;
                while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
                pid = std::strtoul(p, nullptr, 10);
            }
        }
    }
    {
        const size_t pos = body.find("\"url\"");
        if (pos != std::string::npos) {
            const size_t q1 = body.find('"', body.find(':', pos + 5) + 1);
            if (q1 != std::string::npos) {
                const size_t q2 = body.find('"', q1 + 1);
                if (q2 != std::string::npos && q2 > q1 + 1) {
                    out_url = body.substr(q1 + 1, q2 - q1 - 1);
                }
            }
        }
    }
    if (pid == 0) return false;
#ifdef _WIN32
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!h) return false;
    DWORD code = 0;
    const bool alive = (GetExitCodeProcess(h, &code) != 0) && (code == STILL_ACTIVE);
    CloseHandle(h);
    return alive;
#else
    return true;
#endif
}

void workbench_open_or_launch(const WorkbenchLauncherInfo& info, WorkbenchRuntimeStatus& st) {
#ifdef _WIN32
    if (!info.available) return;
    std::string live_url;
    const bool online = workbench_poll_online(info, live_url);
    st.online = online;
    st.url = live_url;
    st.launch_failed = false;
    if (online) {
        // Already running: respect the user's system default browser (avoid forcing Edge when Chrome/Firefox is default).
        std::wstring wurl(live_url.begin(), live_url.end());
        ShellExecuteW(nullptr, L"open", wurl.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now < st.launch_until) return;  // prevent double-launch while server boots
    const std::filesystem::path py_exe = find_python_for_workbench(info);
    if (py_exe.empty()) {
        st.launch_failed = true;
        return;
    }
    st.launch_until = now + std::chrono::seconds(4);
    st.starting = true;
    std::error_code ec;
    std::filesystem::create_directories(info.log_path.parent_path(), ec);
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE hlog = CreateFileW(info.log_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    BOOL inherit = FALSE;
    if (hlog != INVALID_HANDLE_VALUE) {
        si.dwFlags |= STARTF_USESTDHANDLES;
        si.hStdOutput = hlog;
        si.hStdError = hlog;
        si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        inherit = TRUE;
    }
    std::wstring cmd = L"\"" + py_exe.wstring() + L"\" -B \"" + info.script_path.wstring() + L"\"";
    PROCESS_INFORMATION pi{};
    const DWORD flags = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP;
    const BOOL ok = CreateProcessW(py_exe.c_str(), cmd.data(), nullptr, nullptr, inherit, flags,
                                   nullptr, info.app_root.c_str(), &si, &pi);
    if (hlog != INVALID_HANDLE_VALUE) CloseHandle(hlog);
    if (ok) {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    } else {
        st.starting = false;
        st.launch_failed = true;
    }
#else
    (void)info;
    (void)st;
#endif
}

std::string trim_copy(const std::string& in) {
    size_t a = 0;
    while (a < in.size() && std::isspace(static_cast<unsigned char>(in[a]))) ++a;
    size_t b = in.size();
    while (b > a && std::isspace(static_cast<unsigned char>(in[b - 1]))) --b;
    return in.substr(a, b - a);
}

std::string sanitize_preset_name(const char* raw) {
    if (!raw) return {};
    std::string s = trim_copy(raw);
    if (s.size() > 5 && s.compare(s.size() - 5, 5, ".json") == 0) s.resize(s.size() - 5);
    std::string clean;
    for (unsigned char uc : s) {
        if (std::isalnum(uc) || uc == '_' || uc == '-' || uc >= 0x80) clean.push_back(static_cast<char>(uc));
    }
    return clean;
}

WorldOverrideLive clamped_world(WorldOverrideLive s) {
    s.grass_dist_scale = clamp_grass_scale(s.grass_dist_scale);
    s.world_lod_scale = std::clamp(s.world_lod_scale, 1.0f, 4.0f);
    s.shadow_soft_radius = std::clamp(s.shadow_soft_radius, 0.5f, 4.0f);
    s.shadow_pcss_light_size = std::clamp(s.shadow_pcss_light_size, 0.2f, 3.0f);
    s.shadow_csm_blend = std::clamp(s.shadow_csm_blend, 0.0f, 0.35f);
    s.shadow_far_fade = std::clamp(s.shadow_far_fade, 0.0f, 0.40f);
    s.csm_res_scale = clamp_shadow_res(s.csm_res_scale);
    s.csm_dist_scale = clamp_shadow_dist(s.csm_dist_scale);
    s.shadow_dist_scale = s.csm_dist_scale;   // one shadow distance, as in F1
    s.csm_depth_bias = std::clamp(s.csm_depth_bias, 0.25f, 3.0f);
    s.csm_normal_bias = std::clamp(s.csm_normal_bias, 0.0f, 4.0f);
    s.csm_char_dist = std::clamp(s.csm_char_dist, 10.0f, 100.0f);
    s.csm_min_sun_pitch = std::clamp(s.csm_min_sun_pitch, 10.0f, 75.0f);
    s.cloud_shadow_speed = std::clamp(s.cloud_shadow_speed, 0.0f, 2.0f);
    s.cloud_shadow_strength = std::clamp(s.cloud_shadow_strength, 0.0f, 1.5f);
    s.cloud_shadow_scale = std::clamp(s.cloud_shadow_scale, 0.5f, 3.0f);
    s.sun_smooth_time = std::clamp(s.sun_smooth_time, 0.0f, 4.0f);
    return s;
}



PbrDebugLive clamped_debug(PbrDebugLive s) {
    s.debug_view = std::clamp(s.debug_view, 0, 22);
    s.split_x = std::clamp(s.split_x, 0.0f, 1.0f);
    s.sim_sun_azim_offset = std::clamp(s.sim_sun_azim_offset, -180.0f, 180.0f);
    s.sun_azimuth = std::clamp(s.sun_azimuth, 0.0f, 6.2832f);
    s.sun_elevation = std::clamp(s.sun_elevation, 0.05f, 1.50f);
    s.toon_grad_day_override = std::clamp(s.toon_grad_day_override, -1.0f, 1.0f);
    return s;
}

struct PresetState {
    std::mutex mu;
    bool dir_inited = false;
    std::filesystem::path current_dir;
    char dir_buf[260] = {};
    bool have_mtime = false;
    std::filesystem::file_time_type last_mtime{};
    std::chrono::steady_clock::time_point last_poll{};
    std::string status_msg;
    bool status_err = false;
    std::vector<std::string> cached_files;
    double last_scan_s = -1e9;
    float bg_alpha = 0.72f;
    bool save_style = false;
    bool preview_ready = false;
    bool preview_style = false;
    PbrLookDevLive preview;
    char save_name[64] = "my_preset";
};

PresetState& pst() {
    static PresetState s;
    return s;
}

void ensure_dir_init(PresetState& ps) {
    if (ps.dir_inited) return;
    ps.dir_inited = true;
    ps.current_dir = default_presets_dir();
    std::ifstream ifs(dir_config_path());
    if (ifs) {
        std::string line;
        if (std::getline(ifs, line)) {
            line = trim_copy(line);
            if (!line.empty()) ps.current_dir = std::filesystem::path(line);
        }
    }
    std::snprintf(ps.dir_buf, sizeof ps.dir_buf, "%s", ps.current_dir.string().c_str());
}

std::filesystem::path get_current_presets_dir() {
    PresetState& ps = pst();
    std::lock_guard<std::mutex> lk(ps.mu);
    ensure_dir_init(ps);
    return ps.current_dir;
}

void set_current_presets_dir(const std::filesystem::path& p) {
    PresetState& ps = pst();
    {
        std::lock_guard<std::mutex> lk(ps.mu);
        ps.dir_inited = true;
        ps.current_dir = p;
        ps.have_mtime = false;
        std::snprintf(ps.dir_buf, sizeof ps.dir_buf, "%s", p.string().c_str());
    }
    std::error_code ec;
    std::filesystem::create_directories(p, ec);
    std::filesystem::create_directories(dir_config_path().parent_path(), ec);
    std::ofstream ofs(dir_config_path(), std::ios::trunc);
    if (ofs) ofs << p.string() << "\n";
}

std::filesystem::path active_preset_path() {
    return get_current_presets_dir() / "active.json";
}

std::filesystem::path gen2_preset_path() {
    return get_current_presets_dir() / "gen2_active.json";
}

bool write_gen2_preset_file(const std::filesystem::path& p,
                            const PbrGen2MaterialLive& m1,
                            const PbrGen2LightingLive& m2,
                            const PbrGen2CharacterLive& m3,
                            const PbrGen2WorldLive& m4) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::trunc);
    if (!ofs) return false;
    ofs << "{\n";
    auto wb = [&](const char* k, bool v) { ofs << "  \"" << k << "\": " << (v ? "true" : "false") << ",\n"; };
    auto wi = [&](const char* k, int v) { ofs << "  \"" << k << "\": " << v << ",\n"; };
    auto wf = [&](const char* k, float v, bool last = false) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.4f", v);
        ofs << "  \"" << k << "\": " << buf << (last ? "\n" : ",\n");
    };
    wb("m1_enabled", m1.enabled);
    for (uint32_t i = 0; i < PbrGen2MaterialLive::kMaxRules; ++i) {
        const PbrMatRule& r = m1.rules[i];
        char k[48];
        std::snprintf(k, sizeof(k), "m1_r%u_enabled", i); wb(k, r.enabled);
        std::snprintf(k, sizeof(k), "m1_r%u_flags", i); wi(k, r.flags);
        std::snprintf(k, sizeof(k), "m1_r%u_match_b", i); wb(k, r.match_etc_b);
        std::snprintf(k, sizeof(k), "m1_r%u_etc_b", i); wi(k, r.etc_b);
        std::snprintf(k, sizeof(k), "m1_r%u_r0_min", i); wf(k, r.r0_min);
        std::snprintf(k, sizeof(k), "m1_r%u_r0_max", i); wf(k, r.r0_max);
        std::snprintf(k, sizeof(k), "m1_r%u_m0_min", i); wf(k, r.m0_min);
        std::snprintf(k, sizeof(k), "m1_r%u_m0_max", i); wf(k, r.m0_max);
        std::snprintf(k, sizeof(k), "m1_r%u_r_scale", i); wf(k, r.roughness_scale);
        std::snprintf(k, sizeof(k), "m1_r%u_r_bias", i); wf(k, r.roughness_bias);
        std::snprintf(k, sizeof(k), "m1_r%u_r_min", i); wf(k, r.roughness_min);
        std::snprintf(k, sizeof(k), "m1_r%u_r_max", i); wf(k, r.roughness_max);
        std::snprintf(k, sizeof(k), "m1_r%u_m_bias", i); wf(k, r.metal_bias);
        std::snprintf(k, sizeof(k), "m1_r%u_spec_scale", i); wf(k, r.spec_scale);
    }
    wb("m2_enabled", m2.enabled);
    wb("m2_deferred_takeover", m2.deferred_takeover);
    wf("m2_pt_diffuse_scale", m2.pt_diffuse_scale);
    wf("m2_pt_spec_scale", m2.pt_spec_scale);
    wf("m2_dedup", m2.native_light_dedup_strength);
    wf("m2_night_floor", m2.night_ambient_floor);
    wf("m2_indoor_blend", m2.indoor_outdoor_blend);
    wb("m2_soft_bloom_en", m2.soft_bloom_enable);
    wf("m2_soft_bloom_str", m2.soft_bloom_strength);
    wf("m2_soft_bloom_thresh", m2.soft_bloom_threshold);
    wf("m2_soft_bloom_radius", m2.soft_bloom_radius);
    wf("m2_vanilla_bloom_scale", m2.vanilla_bloom_scale);
    wb("m2_tm_shoulder_en", m2.tonemap_shoulder_enable);
    wf("m2_tm_shoulder_str", m2.tonemap_shoulder_strength);
    wf("m2_tm_shoulder_knee", m2.tonemap_shoulder_knee);
    wb("m2_dof_en", m2.dof_enable);
    wf("m2_dof_radius", m2.dof_radius_scale);

    wb("m3_enabled", m3.enabled);
    wf("m3_skin_sss", m3.skin_sss_strength);
    wf("m3_skin_ssss", m3.skin_ssss_radius);
    wf("m3_face_soft", m3.face_shadow_softness);
    wf("m3_skin_lift", m3.skin_shadow_lift);
    wf("m3_hair_spec", m3.hair_spec_strength);
    wf("m3_hair_aniso", m3.hair_aniso_strand);
    wf("m3_hair_stab", m3.hair_stability);
    wf("m3_cloth_sheen", m3.cloth_sheen_strength);
    wf("m3_cloth_sat", m3.cloth_shadow_sat);
    wf("m3_armor_spec", m3.armor_spec_boost);
    wf("m3_shadow_ramp", m3.shadow_ramp_strength);
    wf("m3_rim_str", m3.rim_strength);
    wf("m3_rim_width", m3.rim_width);
    wf("m3_contact_shadow", m3.contact_shadow_boost);

    wb("m4_enabled", m4.enabled);
    wf("m4_wetness_override", m4.wetness_override);
    wf("m4_rain_rough_drop", m4.rain_roughness_drop);
    wf("m4_rain_darken", m4.rain_albedo_darken);
    wf("m4_rain_puddle", m4.rain_puddle_strength);
    wf("m4_aerial_str", m4.aerial_strength);
    wf("m4_aerial_start", m4.aerial_start_dist);
    wf("m4_aerial_hf", m4.aerial_height_falloff);
    wf("m4_foliage_sss", m4.foliage_translucency);
    wf("m4_foliage_soft", m4.foliage_softness);
    wf("m4_water_crystal", m4.water_crystal_boost);
    wf("m4_cloud_sea_relief", m4.cloud_sea_relief);
    wf("m4_cloud_sea_trans", m4.cloud_sea_transmittance);
    wf("m4_cloud_sea_shore_fog", m4.cloud_sea_shore_fog);
    wf("m4_rock_triplanar", m4.rock_triplanar_strength);
    wf("m4_rock_slope", m4.rock_slope_detail);
    wf("m4_foliage_depth", m4.foliage_depth_detail);
    wb("m4_water_pbr_en", m4.water_pbr_enable);
    wf("m4_water_refl", m4.water_refl_strength);
    wf("m4_water_glint", m4.water_glint_strength);
    wf("m4_water_clarity", m4.water_clarity_sss);
    wb("m4_waterfall_pbr_en", m4.waterfall_pbr_enable);
    wf("m4_waterfall_refract", m4.waterfall_refract_strength);
    wf("m4_waterfall_foam", m4.waterfall_foam_glow, true);
    ofs << "}\n";
    return ofs.good();
}

bool read_gen2_preset_file(const std::filesystem::path& p,
                           PbrGen2MaterialLive& m1,
                           PbrGen2LightingLive& m2,
                           PbrGen2CharacterLive& m3,
                           PbrGen2WorldLive& m4) {
    std::ifstream ifs(p);
    if (!ifs) return false;
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    auto find_val = [&](const char* key, std::string& out) -> bool {
        const std::string pat = std::string("\"") + key + "\"";
        size_t pos = text.find(pat);
        if (pos == std::string::npos) return false;
        pos = text.find(':', pos + pat.size());
        if (pos == std::string::npos) return false;
        ++pos;
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t')) ++pos;
        size_t end = pos;
        while (end < text.size() && text[end] != ',' && text[end] != '}' && text[end] != '\n' && text[end] != '\r') ++end;
        out = trim_copy(text.substr(pos, end - pos));
        return !out.empty();
    };
    auto rb = [&](const char* k, bool& dst) {
        std::string v;
        if (find_val(k, v)) dst = (v == "true" || v == "1");
    };
    auto ri = [&](const char* k, int& dst, int lo, int hi) {
        std::string v;
        if (find_val(k, v)) {
            try { dst = std::clamp(std::stoi(v), lo, hi); } catch (...) {}
        }
    };
    auto rf = [&](const char* k, float& dst, float lo, float hi) {
        std::string v;
        if (find_val(k, v)) {
            try { dst = std::clamp(std::stof(v), lo, hi); } catch (...) {}
        }
    };
    rb("m1_enabled", m1.enabled);
    for (uint32_t i = 0; i < PbrGen2MaterialLive::kMaxRules; ++i) {
        PbrMatRule& r = m1.rules[i];
        char k[48];
        std::snprintf(k, sizeof(k), "m1_r%u_enabled", i); rb(k, r.enabled);
        std::snprintf(k, sizeof(k), "m1_r%u_flags", i); ri(k, r.flags, 0, 255);
        std::snprintf(k, sizeof(k), "m1_r%u_match_b", i); rb(k, r.match_etc_b);
        std::snprintf(k, sizeof(k), "m1_r%u_etc_b", i); ri(k, r.etc_b, 0, 255);
        std::snprintf(k, sizeof(k), "m1_r%u_r0_min", i); rf(k, r.r0_min, 0.0f, 1.0f);
        std::snprintf(k, sizeof(k), "m1_r%u_r0_max", i); rf(k, r.r0_max, 0.0f, 1.0f);
        std::snprintf(k, sizeof(k), "m1_r%u_m0_min", i); rf(k, r.m0_min, 0.0f, 1.0f);
        std::snprintf(k, sizeof(k), "m1_r%u_m0_max", i); rf(k, r.m0_max, 0.0f, 1.0f);
        std::snprintf(k, sizeof(k), "m1_r%u_r_scale", i); rf(k, r.roughness_scale, 0.1f, 2.0f);
        std::snprintf(k, sizeof(k), "m1_r%u_r_bias", i); rf(k, r.roughness_bias, -1.0f, 1.0f);
        std::snprintf(k, sizeof(k), "m1_r%u_r_min", i); rf(k, r.roughness_min, 0.04f, 0.995f);
        std::snprintf(k, sizeof(k), "m1_r%u_r_max", i); rf(k, r.roughness_max, 0.04f, 0.995f);
        std::snprintf(k, sizeof(k), "m1_r%u_m_bias", i); rf(k, r.metal_bias, -1.0f, 1.0f);
        std::snprintf(k, sizeof(k), "m1_r%u_spec_scale", i); rf(k, r.spec_scale, 0.0f, 3.0f);
    }
    rb("m2_enabled", m2.enabled);
    rb("m2_deferred_takeover", m2.deferred_takeover);
    rf("m2_pt_diffuse_scale", m2.pt_diffuse_scale, 0.0f, 2.0f);
    rf("m2_pt_spec_scale", m2.pt_spec_scale, 0.0f, 3.0f);
    rf("m2_dedup", m2.native_light_dedup_strength, 0.0f, 1.0f);
    rf("m2_night_floor", m2.night_ambient_floor, 0.0f, 0.5f);
    rf("m2_indoor_blend", m2.indoor_outdoor_blend, -1.0f, 1.0f);
    rb("m2_soft_bloom_en", m2.soft_bloom_enable);
    rf("m2_soft_bloom_str", m2.soft_bloom_strength, 0.0f, 1.5f);
    rf("m2_soft_bloom_thresh", m2.soft_bloom_threshold, 0.2f, 3.0f);
    rf("m2_soft_bloom_radius", m2.soft_bloom_radius, 0.2f, 1.2f);
    rf("m2_vanilla_bloom_scale", m2.vanilla_bloom_scale, 0.0f, 1.0f);
    rb("m2_tm_shoulder_en", m2.tonemap_shoulder_enable);
    rf("m2_tm_shoulder_str", m2.tonemap_shoulder_strength, 0.0f, 1.0f);
    rf("m2_tm_shoulder_knee", m2.tonemap_shoulder_knee, 0.40f, 0.95f);
    rb("m2_dof_en", m2.dof_enable);
    rf("m2_dof_radius", m2.dof_radius_scale, 0.50f, 1.50f);

    rb("m3_enabled", m3.enabled);
    rf("m3_skin_sss", m3.skin_sss_strength, 0.0f, 1.5f);
    rf("m3_skin_ssss", m3.skin_ssss_radius, 0.0f, 1.5f);
    rf("m3_face_soft", m3.face_shadow_softness, 0.0f, 1.0f);
    rf("m3_skin_lift", m3.skin_shadow_lift, 0.0f, 1.0f);
    rf("m3_hair_spec", m3.hair_spec_strength, 0.0f, 1.5f);
    rf("m3_hair_aniso", m3.hair_aniso_strand, 0.0f, 1.5f);
    rf("m3_hair_stab", m3.hair_stability, 0.0f, 1.0f);
    rf("m3_cloth_sheen", m3.cloth_sheen_strength, 0.0f, 1.5f);
    rf("m3_cloth_sat", m3.cloth_shadow_sat, 0.8f, 1.5f);
    rf("m3_armor_spec", m3.armor_spec_boost, 0.5f, 2.5f);
    rf("m3_shadow_ramp", m3.shadow_ramp_strength, 0.0f, 1.2f);
    rf("m3_rim_str", m3.rim_strength, 0.0f, 1.5f);
    rf("m3_rim_width", m3.rim_width, 0.5f, 2.0f);
    rf("m3_contact_shadow", m3.contact_shadow_boost, 0.0f, 1.0f);

    rb("m4_enabled", m4.enabled);
    rf("m4_wetness_override", m4.wetness_override, -1.0f, 1.0f);
    rf("m4_rain_rough_drop", m4.rain_roughness_drop, 0.0f, 1.0f);
    rf("m4_rain_darken", m4.rain_albedo_darken, 0.0f, 0.6f);
    rf("m4_rain_puddle", m4.rain_puddle_strength, 0.0f, 1.5f);
    rf("m4_aerial_str", m4.aerial_strength, 0.0f, 1.5f);
    rf("m4_aerial_start", m4.aerial_start_dist, 10.0f, 200.0f);
    rf("m4_aerial_hf", m4.aerial_height_falloff, 0.0f, 1.0f);
    rf("m4_foliage_sss", m4.foliage_translucency, 0.0f, 1.5f);
    rf("m4_foliage_soft", m4.foliage_softness, 0.0f, 1.0f);
    rf("m4_water_crystal", m4.water_crystal_boost, 0.0f, 1.5f);
    rf("m4_cloud_sea_relief", m4.cloud_sea_relief, 0.0f, 1.5f);
    rf("m4_cloud_sea_trans", m4.cloud_sea_transmittance, 0.0f, 1.5f);
    rf("m4_cloud_sea_shore_fog", m4.cloud_sea_shore_fog, 0.0f, 1.5f);
    rf("m4_rock_triplanar", m4.rock_triplanar_strength, 0.0f, 1.5f);
    rf("m4_rock_slope", m4.rock_slope_detail, 0.0f, 1.5f);
    rf("m4_foliage_depth", m4.foliage_depth_detail, 0.0f, 1.5f);
    rb("m4_water_pbr_en", m4.water_pbr_enable);
    rf("m4_water_refl", m4.water_refl_strength, 0.0f, 1.5f);
    rf("m4_water_glint", m4.water_glint_strength, 0.0f, 1.5f);
    rf("m4_water_clarity", m4.water_clarity_sss, 0.0f, 1.5f);
    rb("m4_waterfall_pbr_en", m4.waterfall_pbr_enable);
    rf("m4_waterfall_refract", m4.waterfall_refract_strength, 0.0f, 1.5f);
    rf("m4_waterfall_foam", m4.waterfall_foam_glow, 0.0f, 1.5f);
    return true;
}

bool sync_active_json(const PbrLookDevLive& s) {
    const std::filesystem::path p = active_preset_path();
    if (write_preset_file(p, s)) {
        std::error_code ec;
        auto mt = std::filesystem::last_write_time(p, ec);
        if (!ec) {
            std::lock_guard<std::mutex> lk(pst().mu);
            pst().last_mtime = mt;
            pst().have_mtime = true;
        }
        return true;
    }
    return false;
}

void refresh_preset_list(bool force) {
    const double now_s = ImGui::GetTime();
    PresetState& ps = pst();
    if (!force && now_s - ps.last_scan_s < 1.5) return;
    ps.last_scan_s = now_s;
    ps.cached_files.clear();
    std::error_code ec;
    const std::filesystem::path dir = get_current_presets_dir();
    if (!std::filesystem::exists(dir, ec)) return;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::filesystem::path fp = entry.path();
        if (fp.extension() != ".json") continue;
        const std::string stem = fp.stem().string();
        if (stem == "active") continue;
        ps.cached_files.push_back(stem);
    }
    std::sort(ps.cached_files.begin(), ps.cached_files.end());
}

PbrLookDevLive make_vivid_preset() {
    PbrLookDevLive s;
    s.enabled = true;
    s.legacy.relink_mode = false;
    s.toon_grad_enable = true;
    s.auto_sun = true;
    s.ibl_enable = true;
    s.ibl_strength = 1.25f;
    s.legacy.wetness = 0.25f;
    s.skylight_enable = true;
    s.skylight_strength = 0.90f;
    s.shadow_contrast = 0.50f;
    s.legacy.atmo_enable = true;
    s.legacy.atmo_strength = 0.48f;
    s.legacy.atmo_density = 0.75f;
    s.legacy.atmo_sun_halo = 0.95f;
    s.legacy.atmo_start_dist = 60.0f;
    s.ssgi_enable = true;
    s.ssgi_strength = 1.65f;
    s.ssgi_saturation = 1.30f;
    s.ssr_enable = true;
    s.ssr_strength = 1.25f;
    s.ssr_max_roughness = 0.65f;
    s.gtao_enable = true;
    s.gtao_strength = 1.05f;
    s.gtao_radius = 1.50f;
    s.contact_shadows_enable = true;
    s.contact_shadows_strength = 0.75f;
    s.toon_protection = 0.75f;
    return s;
}

PbrLookDevLive make_soft_preset() {
    PbrLookDevLive s;
    s.enabled = true;
    s.legacy.relink_mode = false;
    s.toon_grad_enable = true;
    s.auto_sun = true;
    s.ibl_enable = true;
    s.ibl_strength = 0.70f;
    s.legacy.wetness = 0.10f;
    s.skylight_enable = true;
    s.skylight_strength = 0.50f;
    s.shadow_contrast = 0.25f;
    s.legacy.atmo_enable = true;
    s.legacy.atmo_strength = 0.35f;
    s.legacy.atmo_density = 0.55f;
    s.legacy.atmo_sun_halo = 0.60f;
    s.ssgi_enable = true;
    s.ssgi_strength = 0.90f;
    s.ssgi_saturation = 1.05f;
    s.ssr_enable = true;
    s.ssr_strength = 0.70f;
    s.ssr_max_roughness = 0.45f;
    s.gtao_enable = true;
    s.gtao_strength = 0.75f;
    s.gtao_radius = 1.10f;
    s.contact_shadows_enable = true;
    s.contact_shadows_strength = 0.55f;
    s.toon_protection = 0.85f;
    return s;
}

PbrLookDevLive make_relink_preset() {
    PbrLookDevLive s;
    s.enabled = true;
    s.legacy.relink_mode = true;
    s.auto_sun = true;
    s.gtao_enable = true;
    s.gtao_strength = 0.45f;
    s.gtao_radius = 0.75f;
    s.contact_shadows_enable = true;
    s.contact_shadows_strength = 0.45f;
    s.contact_shadows_length = 0.06f;
    s.toon_protection = 0.85f;
    s.ssgi_enable = true;
    s.ssgi_strength = 0.60f;
    s.ssgi_saturation = 1.15f;
    s.ssr_enable = true;
    s.ssr_strength = 0.75f;
    s.ssr_max_roughness = 0.45f;
    s.ibl_enable = true;
    s.ibl_strength = 0.85f;
    s.legacy.wetness = 0.0f;
    s.skylight_enable = true;
    s.skylight_strength = 0.35f;
    s.shadow_contrast = 0.15f;
    s.legacy.atmo_enable = true;
    s.legacy.atmo_strength = 0.22f;
    s.legacy.atmo_density = 0.65f;
    s.legacy.atmo_sun_halo = 0.55f;
    s.legacy.atmo_start_dist = 70.0f;
    s.legacy.relink_ao_tint = 0.65f;
    s.legacy.relink_shadow_tint = 0.45f;
    s.legacy.relink_shadow_sat = 1.18f;
    s.legacy.relink_terminator_sss = 0.55f;
    s.legacy.relink_rim_strength = 0.60f;
    s.legacy.relink_rough_floor = 0.38f;
    s.legacy.relink_metal_boost = 1.40f;
    s.legacy.relink_black_lift = 0.0f;
    s.legacy.relink_char_light_couple = 0.75f;
    return s;
}

PbrLookDevLive make_relink_daylight_preset() {
    PbrLookDevLive s = make_relink_preset();
    s.gtao_strength = 0.40f;
    s.ssgi_strength = 0.70f;
    s.ssgi_saturation = 1.20f;
    s.ibl_strength = 0.95f;
    s.legacy.atmo_strength = 0.32f;
    s.legacy.atmo_sun_halo = 0.75f;
    s.legacy.relink_ao_tint = 0.75f;
    s.legacy.relink_shadow_tint = 0.55f;
    s.legacy.relink_shadow_sat = 1.24f;
    s.legacy.relink_terminator_sss = 0.68f;
    s.legacy.relink_rim_strength = 0.78f;
    s.legacy.relink_rim_width = 2.0f;
    s.legacy.relink_black_lift = 0.001f;
    return s;
}

// ---- Unified translucent widgets & glass cards -------------------------------------------------------------------------------------
float ui_scale() {
    return std::max(0.75f, ImGui::GetFontSize() / 16.0f);
}

bool ue_pill(const char* id, bool* v) {
    const float s = ui_scale();
    ImGui::PushID(id);
    const float sw_w = 34.0f * s;
    const float sw_h = 17.0f * s;
    const float row_h = std::max(ImGui::GetFrameHeight(), sw_h + 2.0f * s);
    const ImVec2 btn_p = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("##pill", ImVec2(sw_w, row_h));
    const bool clicked = ImGui::IsItemClicked(0);
    const bool hovered = ImGui::IsItemHovered();
    if (clicked) *v = !*v;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 sw_pos(btn_p.x, btn_p.y + (row_h - sw_h) * 0.5f);
    const ImU32 track_col = *v
        ? (hovered ? IM_COL32(68, 214, 248, 240) : IM_COL32(42, 186, 224, 225))
        : (hovered ? IM_COL32(62, 72, 90, 220) : IM_COL32(42, 48, 62, 200));
    dl->AddRectFilled(sw_pos, ImVec2(sw_pos.x + sw_w, sw_pos.y + sw_h), track_col, sw_h * 0.5f);
    dl->AddRect(sw_pos, ImVec2(sw_pos.x + sw_w, sw_pos.y + sw_h), IM_COL32(150, 210, 235, 70), sw_h * 0.5f, 0, 1.0f);
    const float r = (sw_h - 4.0f * s) * 0.5f;
    const float kx = *v ? (sw_pos.x + sw_w - r - 2.0f * s) : (sw_pos.x + r + 2.0f * s);
    const float ky = sw_pos.y + sw_h * 0.5f;
    dl->AddCircleFilled(ImVec2(kx, ky), r, IM_COL32(245, 249, 255, 245));
    ImGui::PopID();
    return clicked;
}

bool ue_toggle(const char* id, const char* label, bool* v) {
    const float s = ui_scale();
    ImGui::PushID(id);
    const float orig_x = ImGui::GetCursorPosX();
    const float full_w = ImGui::GetContentRegionAvail().x;
    const float sw_w = 34.0f * s;

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    ImGui::SameLine(0.0f, 0.0f);
    ImGui::SetCursorPosX(orig_x + full_w - sw_w);
    const bool clicked = ue_pill("##p", v);
    ImGui::PopID();
    return clicked;
}

bool ue_slider(const char* id, const char* label, float* v, float vmin, float vmax, float vdef, const char* fmt) {
    const float s = ui_scale();
    ImGui::PushID(id);
    const float orig_x = ImGui::GetCursorPosX();
    const float full_w = ImGui::GetContentRegionAvail().x;
    const float label_w = std::min(148.0f * s, full_w * 0.48f);
    const float slider_w = std::max(80.0f * s, full_w - label_w - 6.0f * s);

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    ImGui::SameLine(0.0f, 0.0f);
    ImGui::SetCursorPosX(orig_x + full_w - slider_w);
    ImGui::SetNextItemWidth(slider_w);

    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 4.0f * s);
    ImGui::PushStyleVar(ImGuiStyleVar_GrabRounding, 4.0f * s);
    ImGui::PushStyleVar(ImGuiStyleVar_GrabMinSize, 10.0f * s);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.11f, 0.15f, 0.22f, 0.85f));
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, ImVec4(0.15f, 0.21f, 0.30f, 0.92f));
    ImGui::PushStyleColor(ImGuiCol_FrameBgActive, ImVec4(0.18f, 0.25f, 0.36f, 0.96f));
    ImGui::PushStyleColor(ImGuiCol_SliderGrab, ImVec4(0.30f, 0.78f, 0.96f, 0.95f));
    ImGui::PushStyleColor(ImGuiCol_SliderGrabActive, ImVec4(0.50f, 0.88f, 1.00f, 1.00f));

    bool changed = ImGui::SliderFloat("##s", v, vmin, vmax, fmt, ImGuiSliderFlags_AlwaysClamp);
    if (vmax > vmin && !ImGui::GetCurrentContext()->ActiveIdIsJustActivated) {
        const ImVec2 rmin = ImGui::GetItemRectMin();
        const ImVec2 rmax = ImGui::GetItemRectMax();
        const float t = std::clamp((*v - vmin) / (vmax - vmin), 0.0f, 1.0f);
        if (t > 0.01f) {
            ImGui::GetWindowDrawList()->AddRectFilled(
                ImVec2(rmin.x + 1.0f, rmax.y - 2.5f * s),
                ImVec2(rmin.x + (rmax.x - rmin.x - 2.0f) * t, rmax.y - 1.0f),
                IM_COL32(72, 200, 245, 190), 1.5f);
        }
    }
    if (ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
        *v = vdef;
        changed = true;
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip(tr("默认: %.2f | 右键恢复默认 · Ctrl+点击直接输入", "Default: %.2f | Right-click to reset · Ctrl+click to type"), vdef);
    }

    ImGui::PopStyleColor(5);
    ImGui::PopStyleVar(3);
    ImGui::PopID();
    return changed;
}

// Translucent card container. Always pair with ue_card_end() regardless of return value.
bool ue_card_begin(const char* id, const char* title, const char* subtitle, bool* toggle, bool* changed, float bg_alpha) {
    const float s = ui_scale();
    const float card_a = std::clamp(bg_alpha * 0.62f + 0.14f, 0.22f, 0.88f);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 7.0f * s);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f * s, 7.0f * s));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.055f, 0.085f, 0.135f, card_a));
    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.32f, 0.74f, 0.94f, (toggle && !*toggle) ? 0.16f : 0.34f));

    ImGui::BeginChild(id, ImVec2(0.0f, 0.0f),
                      ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    const float orig_x = ImGui::GetCursorPosX();
    const float full_w = ImGui::GetContentRegionAvail().x;
    const bool active = (!toggle || *toggle);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(active ? ImVec4(0.68f, 0.90f, 1.0f, 1.0f) : ImVec4(0.60f, 0.66f, 0.75f, 0.85f), "%s", title);

    if (toggle) {
        const float sw_w = 34.0f * s;
        ImGui::SameLine(0.0f, 0.0f);
        ImGui::SetCursorPosX(orig_x + full_w - sw_w);
        if (ue_pill("##card_sw", toggle) && changed) *changed = true;
    }

    const bool open_body = (!toggle || *toggle);
    if (open_body && subtitle && subtitle[0]) {
        ImGui::TextDisabled("%s", subtitle);
    }
    if (open_body) {
        ImGui::Separator();
    }
    return open_body;
}

void ue_card_end() {
    ImGui::EndChild();
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar(2);
    ImGui::Spacing();
}

// Adaptive 1-column / 2-column grid for cards inside a scrollable tab pane.
struct CardGrid {
    bool two_col = false;
    int col = 0;

    void begin(float s) {
        two_col = ImGui::GetContentRegionAvail().x >= 720.0f * s;
        col = 0;
        if (two_col) {
            ImGui::BeginTable("##card_grid", 2, ImGuiTableFlags_SizingStretchSame);
        }
    }
    void next() {
        if (!two_col) return;
        ImGui::TableNextColumn();
        ++col;
    }
    void end() {
        if (two_col) ImGui::EndTable();
    }
};

struct SavedProbeEntry {
    uint32_t id = 0;
    PbrProbeResult probe{};
    bool has_deep = false;
    PbrDeepPickDraw selected_draw{};
};

struct ProbeUiState {
    bool armed = false;
    bool auto_deep_pick = true;
    bool pending_dblclick_hl = false;
    int edit_rule = 0;
    int selected_layer = 0;
    int selected_pin = -1;
    uint32_t last_deep_req = 0;
    uint32_t next_pin_id = 1;
    std::vector<SavedProbeEntry> pins;
    char export_status[96] = {};
};

ProbeUiState& probe_ui() {
    static ProbeUiState s;
    return s;
}

const char* deep_pass_kind_label(uint8_t k) {
    switch (k) {
        case 1: return "GBuf";
        case 2: return "Depth";
        case 3: return "FwdBlend";
        case 4: return "FwdOpaque";
        case 5: return "Post/FS";
        case 6: return "DeferredLight";
        default: return "Other";
    }
}

std::string format_probe_notes_json(const std::vector<SavedProbeEntry>& pins) {
    std::ostringstream oss;
    oss << "{\n  \"schema\": \"xc2.probe_notes.v1\",\n  \"count\": " << pins.size() << ",\n  \"entries\": [\n";
    for (size_t i = 0; i < pins.size(); ++i) {
        const SavedProbeEntry& e = pins[i];
        const PbrProbeResult& p = e.probe;
        const char* wname = (p.weather_slot == 5u) ? "Clear" : (weather_id_name(p.weather_id, false) ? weather_id_name(p.weather_id, false) : "Unknown");
        char buf[1280];
        std::snprintf(buf, sizeof buf,
                      "    {\n"
                      "      \"pin\": %u, \"map_id\": %u, \"map_name\": \"%s\", \"map_res\": \"%s\", \"weather_id\": %u, \"weather_name\": \"%s\", \"weather_slot\": %u, \"time\": \"%02d:%02d\",\n"
                      "      \"scene\": [%u, %u], \"gbuf\": [%u, %u], \"qx\": %.5f, \"qy\": %.5f,\n"
                      "      \"flags\": %u, \"etc_b\": %u, \"mat_id\": %u, \"r0\": %.4f, \"r1\": %.4f, \"m0\": %.4f, \"m1\": %.4f, \"depth\": %.3f, \"rule\": %d,\n"
                      "      \"energy\": {\"base\": %.4f, \"indirect\": %.4f, \"spec\": %.4f, \"atmo\": %.4f, \"final\": %.4f, \"ao\": %.3f, \"wet\": %.3f}",
                      e.id, p.map_id, p.map_name, p.map_res, p.weather_id, wname, p.weather_slot, p.time_hour, p.time_minute,
                      p.scene_x, p.scene_y, p.gbuf_x, p.gbuf_y, p.qx, p.qy,
                      p.flags, p.etc_b, p.mat_id, p.r0, p.r1, p.m0, p.m1, p.lin_depth, p.matched_rule,
                      p.energy_base, p.energy_indirect, p.energy_spec, p.energy_atmo, p.energy_final, p.probe_ao, p.probe_wet);
        oss << buf;
        if (e.has_deep) {
            const PbrDeepPickDraw& d = e.selected_draw;
            char dbuf[512];
            std::snprintf(dbuf, sizeof dbuf,
                          ",\n      \"deep_draw\": {\"draw_index\": %u, \"pass\": \"%s\", \"vs\": \"%s\", \"fs\": \"%s\", \"fs_uses\": %u, \"rt\": [%u, %u], \"ncolor\": %u, \"blend\": %s, \"textures\": [",
                          d.draw_index, deep_pass_kind_label(d.pass_kind), d.vs_hash, d.fs_hash, d.fs_frame_uses,
                          d.rt_w, d.rt_h, d.ncolor, d.blend_enabled ? "true" : "false");
            oss << dbuf;
            for (uint32_t ti = 0; ti < d.tex_count; ++ti) {
                const PbrDeepPickTex& t = d.tex[ti];
                char tbuf[256];
                std::snprintf(tbuf, sizeof tbuf,
                              "%s{\"slot\": \"s%ub%u\", \"id\": %u, \"size\": [%u, %u], \"fmt\": \"%s\", \"hash\": \"%016llx\", \"uses\": %u, \"rt\": %s}",
                              ti ? ", " : "", t.set, t.binding, t.tex_id, t.width, t.height, t.fmt,
                              static_cast<unsigned long long>(t.content_hash), t.frame_uses, t.is_rt ? "true" : "false");
                oss << tbuf;
            }
            oss << "]}";
        }
        oss << "\n    }" << (i + 1 < pins.size() ? "," : "") << "\n";
    }
    oss << "  ]\n}\n";
    return oss.str();
}

const char* mat_id_label(uint32_t mat_id, uint32_t flags) {
    if (flags == 0u) return tr("天空/背景", "Sky/Background");
    switch (mat_id) {
        case 0u: return tr("地形/草地候选", "Terrain/Grass");
        case 1u: return tr("世界物件候选", "World Prop");
        case 2u: return tr("角色 (受保护)", "Character (Protected)");
        case 3u: return tr("附属/特殊", "Attachment/Special");
        default: return tr("未知", "Unknown");
    }
}

void apply_m1_default_rules(PbrGen2MaterialLive& mat) {
    const bool prev_mask = mat.show_hit_mask;
    mat = PbrGen2MaterialLive{};
    mat.enabled = true;
    mat.show_hit_mask = prev_mask;
    mat.highlight_rule = -1;
    // Rule 0: Metal (e.g. Port railings: flags=1, B=0, r0~0.435, m0~0.094)
    mat.rules[0].enabled = true;
    mat.rules[0].flags = 1;
    mat.rules[0].match_etc_b = true;
    mat.rules[0].etc_b = 0;
    mat.rules[0].r0_min = 0.20f;
    mat.rules[0].r0_max = 0.56f;
    mat.rules[0].m0_min = 0.04f;
    mat.rules[0].m0_max = 1.00f;
    mat.rules[0].roughness_scale = 0.65f;
    mat.rules[0].roughness_bias = -0.04f;
    mat.rules[0].metal_bias = 0.65f;
    mat.rules[0].spec_scale = 1.35f;
    // Rule 1: Wood (e.g. Torigoth bridge: flags=1, B=0, r0~0.702, m0~0.000)
    mat.rules[1].enabled = true;
    mat.rules[1].flags = 1;
    mat.rules[1].match_etc_b = true;
    mat.rules[1].etc_b = 0;
    mat.rules[1].r0_min = 0.58f;
    mat.rules[1].r0_max = 0.78f;
    mat.rules[1].m0_min = 0.00f;
    mat.rules[1].m0_max = 0.04f;
    mat.rules[1].roughness_scale = 1.00f;
    mat.rules[1].roughness_bias = -0.24f;
    mat.rules[1].metal_bias = 0.00f;
    mat.rules[1].spec_scale = 1.35f;
    // Rule 2: Stone (e.g. Torigoth walls: flags=1, B=0, r0~0.878, m0~0.000)
    mat.rules[2].enabled = true;
    mat.rules[2].flags = 1;
    mat.rules[2].match_etc_b = true;
    mat.rules[2].etc_b = 0;
    mat.rules[2].r0_min = 0.80f;
    mat.rules[2].r0_max = 1.00f;
    mat.rules[2].m0_min = 0.00f;
    mat.rules[2].m0_max = 0.04f;
    mat.rules[2].roughness_scale = 1.00f;
    mat.rules[2].roughness_bias = 0.05f;
    mat.rules[2].metal_bias = 0.00f;
    mat.rules[2].spec_scale = 0.60f;
}

// ---- 5 Tabs ------------------------------------------------------------------------------------------------------------------------
void draw_tab_overview(PbrLookDevLive& look, bool& look_chg,
                       PbrGen2MaterialLive& mat, bool& mat_chg,
                       PbrGen2LightingLive& g2lt, bool& g2lt_chg,
                       PbrGen2CharacterLive& g2ch, bool& g2ch_chg,
                       PbrGen2WorldLive& g2wd, bool& g2wd_chg,
                       PresetState& ps, float s, float alpha) {
    CardGrid grid;
    grid.begin(s);

    // Card 0: Gen-2 M1-M4 Sub-Module Switches & Independent gen2_active.json Persistence
    grid.next();
    if (ue_card_begin("##c_gen2_suite",
                      tr("Gen-2 子模块开关 (M1–M4) 与预设存取", "Gen-2 Sub-Modules (M1–M4) & Persistence"),
                      tr("隶属于 PBR 光照分类，默认全开；独立读写 gen2_active.json", "Sub-modules under PBR lighting (all on by default); independent gen2_active.json I/O"),
                      nullptr, nullptr, alpha)) {
        static char s_g2_io_msg[96] = "";
        if (ImGui::Checkbox(tr("M1 世界材质##ov_m1", "M1 World Mat##ov_m1"), &mat.enabled)) mat_chg = true;
        ImGui::SameLine();
        if (ImGui::Checkbox(tr("M2 光照夜色##ov_m2", "M2 Lighting##ov_m2"), &g2lt.enabled)) g2lt_chg = true;
        if (ImGui::Checkbox(tr("M3 角色材质##ov_m3", "M3 Character##ov_m3"), &g2ch.enabled)) g2ch_chg = true;
        ImGui::SameLine();
        if (ImGui::Checkbox(tr("M4 大气水面##ov_m4", "M4 Atmo/Water##ov_m4"), &g2wd.enabled)) g2wd_chg = true;

        if (ImGui::Button(tr("恢复 M1–M4 默认推荐", "Reset M1–M4 Defaults"))) {
            apply_m1_default_rules(mat);
            mat_chg = true;
            g2lt = PbrGen2LightingLive{};
            g2lt.enabled = true;
            g2lt.pt_diffuse_scale = 0.0f;
            g2lt.pt_spec_scale = 1.20f;
            g2lt.native_light_dedup_strength = 0.0f;
            g2lt.night_ambient_floor = 0.25f;
            g2lt.indoor_outdoor_blend = -1.0f;
            g2lt.soft_bloom_enable = true;
            g2lt.soft_bloom_strength = 0.30f;
            g2lt.soft_bloom_threshold = 0.75f;
            g2lt.soft_bloom_radius = 0.65f;
            g2lt.vanilla_bloom_scale = 0.15f;
            g2lt.tonemap_shoulder_enable = true;
            g2lt.tonemap_shoulder_strength = 1.0f;
            g2lt.tonemap_shoulder_knee = 0.75f;
            g2lt.dof_enable = true;
            g2lt.dof_radius_scale = 1.0f;
            g2lt_chg = true;
            const bool prev_m3_mask = g2ch.show_submat_mask;
            g2ch = PbrGen2CharacterLive{};
            g2ch.enabled = true;
            g2ch.show_submat_mask = prev_m3_mask;
            g2ch_chg = true;
            g2wd = PbrGen2WorldLive{};
            g2wd.enabled = true;
            g2wd_chg = true;
            std::snprintf(s_g2_io_msg, sizeof(s_g2_io_msg), "%s", tr("已恢复 M1–M4 推荐默认值", "Reset M1–M4 to recommended defaults"));
        }
        ImGui::SameLine();
        if (ImGui::Button(tr("保存 gen2", "Save gen2"))) {
            const auto p = gen2_preset_path();
            if (write_gen2_preset_file(p, mat, g2lt, g2ch, g2wd)) {
                std::snprintf(s_g2_io_msg, sizeof(s_g2_io_msg), "%s", tr("已保存 gen2_active.json", "Saved gen2_active.json"));
            } else {
                std::snprintf(s_g2_io_msg, sizeof(s_g2_io_msg), "%s", tr("保存 gen2_active.json 失败", "Failed to save gen2_active.json"));
            }
        }
        ImGui::SameLine();
        if (ImGui::Button(tr("加载 gen2", "Load gen2"))) {
            const auto p = gen2_preset_path();
            if (read_gen2_preset_file(p, mat, g2lt, g2ch, g2wd)) {
                mat_chg = g2lt_chg = g2ch_chg = g2wd_chg = true;
                std::snprintf(s_g2_io_msg, sizeof(s_g2_io_msg), "%s", tr("已加载 gen2_active.json", "Loaded gen2_active.json"));
            } else {
                std::snprintf(s_g2_io_msg, sizeof(s_g2_io_msg), "%s", tr("未找到 gen2_active.json", "gen2_active.json not found"));
            }
        }
        if (s_g2_io_msg[0] != '\0') ImGui::TextDisabled("%s", s_g2_io_msg);
    }
    ue_card_end();

    // Card 1: Built-in Look-Dev presets
    grid.next();
    if (ue_card_begin("##c_builtin",
                      tr("内置画风预设 (Look-Dev)", "Built-in Look-Dev Presets"),
                      tr("只切换基础 PBR 光影参数，不改动世界 LOD / CSM / 调试态", "Switches base PBR look only; leaves World LOD / CSM / Debug untouched"),
                      nullptr, nullptr, alpha)) {
        const float pbw = (ImGui::GetContentRegionAvail().x - 12.0f * s) / 3.0f;
        if (ImGui::Button(tr("标准默认", "Default"), ImVec2(pbw, 0))) {
            PbrLookDevLive def;
            def.enabled = true;
            look = def;
            look_chg = true;
            ps.status_err = false;
            ps.status_msg = tr("已切回默认画风参数", "Reset to Default look-dev");
        }
        ImGui::SameLine();
        if (ImGui::Button(tr("通透光影+", "Vivid+"), ImVec2(pbw, 0))) {
            look = make_vivid_preset();
            look_chg = true;
            ps.status_err = false;
            ps.status_msg = tr("已应用「通透光影+」", "Applied Vivid+ preset");
        }
        ImGui::SameLine();
        if (ImGui::Button(tr("柔和写实", "Soft"), ImVec2(pbw, 0))) {
            look = make_soft_preset();
            look_chg = true;
            ps.status_err = false;
            ps.status_msg = tr("已应用「柔和写实」", "Applied Soft preset");
        }
    }
    ue_card_end();

    // Card 2: External JSON presets & hot-reload
    grid.next();
    if (ue_card_begin("##c_json",
                      tr("外置 JSON 预设与热重载", "External JSON Presets & Hot-Reload"),
                      tr("仅序列化 PbrLookDevLive 画风字段", "Serializes PbrLookDevLive fields only"),
                      nullptr, nullptr, alpha)) {
        get_current_presets_dir();
        ImGui::TextDisabled("%s", tr("预设文件夹：", "Presets folder:"));
        const float btn_apply_w = 50.0f * s;
        const float btn_def_w = 54.0f * s;
        ImGui::SetNextItemWidth(std::max(100.0f * s, ImGui::GetContentRegionAvail().x - btn_apply_w - btn_def_w - 12.0f * s));
        const bool enter_dir = ImGui::InputText("##preset_dir", ps.dir_buf, sizeof ps.dir_buf, ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::SameLine();
        if ((ImGui::Button(tr("应用##dir", "Apply##dir"), ImVec2(btn_apply_w, 0)) || enter_dir)) {
            const std::string trimmed = trim_copy(ps.dir_buf);
            if (!trimmed.empty()) {
                set_current_presets_dir(std::filesystem::path(trimmed));
                refresh_preset_list(true);
                ps.status_err = false;
                ps.status_msg = std::string(tr("已切换预设目录: ", "Preset dir: ")) + trimmed;
            }
        }
        ImGui::SameLine();
        if (ImGui::Button(tr("默认##dir", "Reset##dir"), ImVec2(btn_def_w, 0))) {
            set_current_presets_dir(default_presets_dir());
            refresh_preset_list(true);
            ps.status_err = false;
            ps.status_msg = tr("已恢复默认预设目录", "Restored default preset folder");
        }

        const float btn_sl_w = 50.0f * s;
        ImGui::SetNextItemWidth(std::max(90.0f * s, ImGui::GetContentRegionAvail().x - btn_sl_w * 2.0f - 12.0f * s));
        ImGui::InputTextWithHint("##preset_name", tr("预设名 (如 gormott_day)", "Preset name (e.g. gormott_day)"), ps.save_name, sizeof ps.save_name);
        ImGui::SameLine();
        if (ImGui::Button(tr("保存##p", "Save##p"), ImVec2(btn_sl_w, 0))) {
            const std::string clean = sanitize_preset_name(ps.save_name);
            if (clean.empty()) {
                ps.status_err = true;
                ps.status_msg = tr("请输入有效预设名称", "Enter a valid preset name");
            } else {
                const std::filesystem::path dst = get_current_presets_dir() / (clean + ".json");
                if (write_preset_file(dst, look, ps.save_style)) {
                    std::snprintf(ps.save_name, sizeof ps.save_name, "%s", clean.c_str());
                    ps.status_err = false;
                    ps.status_msg = std::string(tr("已保存 ", "Saved ")) + clean + ".json";
                    refresh_preset_list(true);
                } else {
                    ps.status_err = true;
                    ps.status_msg = std::string(tr("保存失败: ", "Save failed: ")) + dst.string();
                }
            }
        }
        ImGui::SameLine();
        if (ImGui::Button(tr("加载##p", "Load##p"), ImVec2(btn_sl_w, 0))) {
            const std::string clean = sanitize_preset_name(ps.save_name);
            if (clean.empty()) {
                ps.status_err = true;
                ps.status_msg = tr("请输入或点选要加载的预设名", "Enter or click a preset name");
            } else {
                const std::filesystem::path src = get_current_presets_dir() / (clean + ".json");
                ps.preview_ready = false;
                PbrLookDevLive loaded = look;
                if (read_preset_file(src, loaded, &ps.preview_style)) {
                    ps.preview = loaded;
                    ps.preview_ready = true;
                    ps.status_err = false;
                    ps.status_msg = std::string(tr("待应用 ", "Previewing ")) + clean + ".json";
                } else {
                    ps.status_err = true;
                    ps.status_msg = std::string(tr("找不到或读取失败: ", "Cannot read: ")) + clean + ".json";
                }
            }
        }

        refresh_preset_list(false);
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled("%s (%zu):", tr("目录内预设", "Presets in folder"), ps.cached_files.size());
        ImGui::SameLine();
        if (ImGui::SmallButton(tr("刷新目录", "Refresh"))) refresh_preset_list(true);

        if (ps.cached_files.empty()) {
            ImGui::TextDisabled("  %s", tr("(当前文件夹暂无 .json 预设，输入名称点「保存」即可)", "(No .json presets yet; type a name and click Save)"));
        } else {
            const float avail_x = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x;
            for (size_t i = 0; i < ps.cached_files.size(); ++i) {
                const std::string& name = ps.cached_files[i];
                if (i > 0) {
                    const float next_w = ImGui::CalcTextSize(name.c_str()).x + ImGui::GetStyle().FramePadding.x * 2.0f + 8.0f * s;
                    if (ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + ImGui::GetScrollX() + next_w < avail_x) {
                        ImGui::SameLine();
                    }
                }
                if (ImGui::SmallButton(name.c_str())) {
                    ps.preview_ready = false;
                    PbrLookDevLive loaded = look;
                    if (read_preset_file(get_current_presets_dir() / (name + ".json"), loaded, &ps.preview_style)) {
                        ps.preview = loaded;
                        ps.preview_ready = true;
                        std::snprintf(ps.save_name, sizeof ps.save_name, "%s", name.c_str());
                        ps.status_err = false;
                        ps.status_msg = std::string(tr("待应用 ", "Previewing ")) + name + ".json";
                    } else {
                        ps.status_err = true;
                        ps.status_msg = tr("预设无效或无法读取", "Invalid or unreadable preset");
                    }
                }
            }
        }

        ImGui::Checkbox(tr("保存为可交换画风（不含总开关）", "Save as shareable style (omit master toggle)"), &ps.save_style);
        if (ps.preview_ready) {
            ImGui::TextUnformatted(ps.preview_style ? tr("画风预览（保留本机总开关）", "Style preview (keeps local master toggle)")
                                                    : tr("本机预设预览", "Local preset preview"));
            if (ImGui::TreeNode(tr("查看变更", "Inspect fields"))) {
                visit_lookdev(ps.preview, [&](const char* key, auto v, auto...) {
                    if (ps.preview_style && std::strcmp(key, "enabled") == 0) return;
                    ImGui::Text("%s = %.5g", key, static_cast<double>(v));
                });
                ImGui::TreePop();
            }
            if (ImGui::Button(tr("应用预设", "Apply Preset"))) {
                if (ps.preview_style) ps.preview.enabled = look.enabled;
                look = ps.preview;
                look_chg = true;
                ps.preview_ready = false;
                ps.status_msg = tr("已应用预设", "Preset applied");
                ps.status_err = false;
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("取消预览", "Cancel"))) {
                ps.preview_ready = false;
                ps.status_msg.clear();
            }
        }
        if (ImGui::Button(tr("导出当前到 active.json (供外部热编辑)", "Export to active.json (for external hot-edit)"), ImVec2(-1.0f, 0))) {
            ps.status_err = !sync_active_json(look);
            ps.status_msg = ps.status_err ? tr("未保存，请检查 active.json 写入权限", "Failed to write active.json")
                                          : tr("已写入 active.json (修改即实时生效)", "Saved active.json (live hot-reload)");
        }

        if (!ps.status_msg.empty()) {
            ImGui::TextColored(ps.status_err ? ImVec4(1.0f, 0.55f, 0.35f, 1.0f) : ImVec4(0.45f, 0.88f, 1.0f, 1.0f),
                               "%s", ps.status_msg.c_str());
        }
    }
    ue_card_end();

    // Card 3: Live engine light telemetry (read-only)
    grid.next();
    if (ue_card_begin("##c_light_tel", tr("引擎实景光源状态 (只读)", "Live Engine Light Telemetry (Read-Only)"), nullptr, nullptr, nullptr, alpha)) {
        const PbrLightSnapshot ls = pbr_light_snapshot();
        if (ls.valid) {
            const float horiz = std::hypot(ls.sun_dir_ws[0], ls.sun_dir_ws[2]);
            const float pitch = std::atan2(ls.sun_dir_ws[1], horiz) * 57.2957795f;
            const float azim = std::atan2(ls.sun_dir_ws[2], ls.sun_dir_ws[0]) * 57.2957795f;
            const char* sun_label = ls.sun_simulated
                ? (ls.sun_active ? tr("模拟昼夜太阳", "Sim Day Sun") : tr("模拟昼夜月亮", "Sim Night Moon"))
                : (ls.sun_active ? tr("太阳/主光", "Sun / Key Light") : tr("无直射太阳(洞穴/室内)", "No Direct Sun (Indoor/Cave)"));
            if (ls.has_time_of_day) {
                const int tod_mins = static_cast<int>(ls.time_of_day * 1440.0f) % 1440;
                ImGui::TextColored(ls.sun_active ? ImVec4(1.0f, 0.88f, 0.45f, 1.0f) : ImVec4(0.62f, 0.72f, 0.90f, 1.0f),
                                   "%s (%02d:%02d) | %s %.0f° %s %.0f°",
                                   sun_label, tod_mins / 60, tod_mins % 60, tr("仰角", "Elev"), pitch, tr("方位", "Azim"), azim);
            } else {
                ImGui::TextColored(ls.sun_active ? ImVec4(1.0f, 0.88f, 0.45f, 1.0f) : ImVec4(0.62f, 0.72f, 0.90f, 1.0f),
                                   "%s | %s %.0f° %s %.0f°", sun_label, tr("仰角", "Elev"), pitch, tr("方位", "Azim"), azim);
            }
            ImGui::TextDisabled("%s RGB(%.2f,%.2f,%.2f)x%.2f (%s %.0f%%) | %s RGB(%.2f,%.2f,%.2f)",
                                tr("主光", "Key"), ls.sun_color[0], ls.sun_color[1], ls.sun_color[2], ls.sun_intensity,
                                tr("直射", "Direct"), ls.sun_weight * 100.0f,
                                tr("环境", "Amb"), ls.ambient_color[0], ls.ambient_color[1], ls.ambient_color[2]);
            ImGui::TextDisabled("%s: Top %u / %s %u / %s %u%s",
                                tr("动态点光源", "Point Lights"),
                                ls.point_light_count, tr("可见", "Visible"), ls.visible_point_lights,
                                tr("总计", "Total"), ls.total_point_lights,
                                ls.has_secondary_dir ? tr(" | 含副方向光", " | +Secondary Dir") : "");
            if (ls.has_secondary_dir) {
                const float sec_horiz = std::hypot(ls.sec_dir_ws[0], ls.sec_dir_ws[2]);
                const float sec_pitch = std::atan2(ls.sec_dir_ws[1], sec_horiz) * 57.2957795f;
                const float sec_azim = std::atan2(ls.sec_dir_ws[2], ls.sec_dir_ws[0]) * 57.2957795f;
                ImGui::TextDisabled("%s: %s %.0f° %s %.0f° | RGB(%.2f,%.2f,%.2f)",
                                    tr("副方向光", "Secondary Dir"), tr("仰角", "Elev"), sec_pitch, tr("方位", "Azim"), sec_azim,
                                    ls.sec_color[0], ls.sec_color[1], ls.sec_color[2]);
            }
        } else {
            ImGui::TextDisabled("%s", tr("等待主渲染帧采样引擎光源...", "Waiting for main render frame lights..."));
        }
    }
    ue_card_end();

    grid.end();
}

void draw_tab_lighting(PbrLookDevLive& look, bool& look_chg,
                       PbrGen2LightingLive& g2lt, bool& g2lt_chg,
                       PbrGen2WorldLive& g2wd, bool& g2wd_chg,
                       float s, float alpha) {
    CardGrid grid;
    grid.begin(s);

    // Card 1: Unified Sky IBL (with merged Skylighting), Point lights (pure GGX), & Night moon
    grid.next();
    if (ue_card_begin("##c_ibl",
                      tr("Sky IBL (含天光反差) · 点光源 · 月光", "Sky IBL · Point Lights (GGX) · Moon"),
                      tr("R2 已合并 Skylighting 至统一 Sky IBL，点光源收口为纯 GGX 高光", "Unified indoor-aware Sky IBL & pure GGX point light specular"),
                      nullptr, nullptr, alpha)) {
        if (ue_toggle("auto_sun", tr("自动追踪引擎太阳与天空方向", "Auto-track Engine Sun & Sky"), &look.auto_sun)) look_chg = true;
        if (ue_toggle("ibl_on", tr("Sky IBL 统一天光与反射", "Unified Sky IBL & Reflection"), &look.ibl_enable)) look_chg = true;
        if (look.ibl_enable) {
            if (ue_slider("ibl_str", tr("天光反射强度", "Sky IBL Strength"), &look.ibl_strength, 0.0f, 2.5f, 0.85f, "%.2f")) look_chg = true;
            if (ue_slider("sky_str", tr("天光立体反差 (室内自动衰减)", "Skylight Contrast (Indoor Auto-Fade)"), &look.skylight_strength, 0.0f, 2.0f, 0.65f, "%.2f")) look_chg = true;
            if (ue_slider("shd_con", tr("暗部微对比度", "Shadow Micro-Contrast"), &look.shadow_contrast, 0.0f, 1.0f, 0.35f, "%.2f")) look_chg = true;
        }
        if (!g2lt.deferred_takeover) {
            if (ue_toggle("pt_pbr_on", tr("动态点光源 GGX 高光 (旧 Top-8 回退)", "Dynamic Point Light GGX Specular (Legacy Top-8)"), &look.legacy.point_light_pbr_enable)) look_chg = true;
            if (look.legacy.point_light_pbr_enable) {
                if (ue_slider("pt_pbr_str", tr("点光源高光强度 (旧回退)", "Point Light Specular (Legacy)"), &look.legacy.point_light_pbr_strength, 0.0f, 2.5f, 0.85f, "%.2f")) look_chg = true;
            }
        }
        if (ue_toggle("moon_on", tr("野外夜间月光 (火把优先)", "Outdoor Night Moonlight (Torch Priority)"), &look.moon_enable)) look_chg = true;
        if (look.moon_enable) {
            if (ue_slider("moon_str", tr("月光与月影强度", "Moonlight Strength"), &look.moon_strength, 0.0f, 2.0f, 0.75f, "%.2f")) look_chg = true;
        }
    }
    ue_card_end();

    // Card 1.5: Gen-2 M2 Unified Lighting & Night Deduplication (R4 promoted)
    grid.next();
    if (ue_card_begin("##c_gen2_lt",
                      tr("Gen-2 统一延迟光照与夜景 (M2)", "Gen-2 Unified Deferred Lighting (M2)"),
                      tr("256 簇灯单通原生延迟接管（物理/动漫分离）；自动兼容 A/B 回退", "Single-pass 256-light deferred takeover (Physical/Anime split) with live A/B"),
                      &g2lt.enabled, &g2lt_chg, alpha)) {
        if (ImGui::Button(tr("加载 M2 夜景推荐值", "Load M2 Recommended"))) {
            g2lt.enabled = true;
            g2lt.pt_diffuse_scale = 0.0f;
            g2lt.pt_spec_scale = 1.20f;
            g2lt.native_light_dedup_strength = 0.0f;
            g2lt.night_ambient_floor = 0.22f;
            g2lt.indoor_outdoor_blend = -1.0f;
            g2lt.soft_bloom_enable = true;
            g2lt.soft_bloom_strength = 0.30f;
            g2lt.soft_bloom_threshold = 0.75f;
            g2lt.soft_bloom_radius = 0.65f;
            g2lt.vanilla_bloom_scale = 0.15f;
            g2lt.tonemap_shoulder_enable = true;
            g2lt.tonemap_shoulder_strength = 1.0f;
            g2lt.tonemap_shoulder_knee = 0.75f;
            g2lt.dof_enable = true;
            g2lt.dof_radius_scale = 1.0f;
            g2lt_chg = true;
        }
        ImGui::SameLine();
        if (ImGui::Button(tr("重置 M2", "Reset M2"))) {
            g2lt = PbrGen2LightingLive{};
            g2lt_chg = true;
        }
        if (ue_toggle("g2lt_dtk", tr("原生延迟光照接管 (256簇灯 A/B)", "Deferred Lighting Takeover (256-Light A/B)"), &g2lt.deferred_takeover)) g2lt_chg = true;
        if (ue_slider("g2lt_pts", tr("点光源 GGX 高光倍率", "Point Light GGX Scale"), &g2lt.pt_spec_scale, 0.0f, 2.0f, 1.0f, "%.2f")) g2lt_chg = true;
        if (ue_slider("g2lt_nfl", tr("夜景暗部层次加深", "Night Dark-Level Anchor"), &g2lt.night_ambient_floor, 0.0f, 0.50f, 0.0f, "%.2f")) g2lt_chg = true;
        if (ue_slider("g2lt_ind", tr("室内外过渡 (-1=自动, 0=室外, 1=室内)", "Indoor/Outdoor Blend (-1=Auto, 0=Out, 1=In)"), &g2lt.indoor_outdoor_blend, -1.0f, 1.0f, -1.0f, "%.2f")) g2lt_chg = true;
        ImGui::Separator();
        if (ue_slider("g2lt_vblm", tr("原版 Bloom 保留倍率", "Vanilla Bloom Scale"),
                      &g2lt.vanilla_bloom_scale, 0.0f, 1.0f, 1.0f, "%.2f")) g2lt_chg = true;
        if (ue_toggle("g2lt_blm", tr("现代柔和 Bloom (7-Mip 自适应)", "Modern Soft Bloom (7-Mip Adaptive)"), &g2lt.soft_bloom_enable)) g2lt_chg = true;
        if (g2lt.soft_bloom_enable) {
            if (ue_slider("g2lt_blm_str", tr("柔和 Bloom 强度", "Soft Bloom Strength"), &g2lt.soft_bloom_strength, 0.0f, 1.50f, 0.30f, "%.2f")) g2lt_chg = true;
            if (ue_slider("g2lt_blm_thr", tr("高光提取阈值 (HDR)", "Bloom Threshold (HDR)"), &g2lt.soft_bloom_threshold, 0.20f, 3.00f, 0.75f, "%.2f")) g2lt_chg = true;
            if (ue_slider("g2lt_blm_rad", tr("辉光扩散半径", "Bloom Scatter Radius"), &g2lt.soft_bloom_radius, 0.20f, 1.20f, 0.65f, "%.2f")) g2lt_chg = true;
        }
        ImGui::Separator();
        if (ue_toggle("g2lt_tmsh", tr("保色 ToneMap 软肩 (R2-A)", "Hue-Preserving ToneMap Shoulder (R2-A)"), &g2lt.tonemap_shoulder_enable)) g2lt_chg = true;
        if (g2lt.tonemap_shoulder_enable) {
            if (ue_slider("g2lt_tmsh_str", tr("软肩强度", "Shoulder Strength"), &g2lt.tonemap_shoulder_strength, 0.0f, 1.00f, 1.00f, "%.2f")) g2lt_chg = true;
            if (ue_slider("g2lt_tmsh_kn", tr("软肩起拐比例 (峰值占比)", "Shoulder Knee (Peak Ratio)"), &g2lt.tonemap_shoulder_knee, 0.40f, 0.95f, 0.75f, "%.2f")) g2lt_chg = true;
            const HdrState hs_tm = hdr_state();
            const bool hdr_out = hs_tm.scene_hdr && hs_tm.output != OutputKind::Sdr8 && hs_tm.peak_ratio > 1.05f;
            const float ceil_v = hdr_out ? std::clamp(hs_tm.peak_ratio, 1.05f, 12.0f) : 1.0f;
            const float base_k = std::clamp(g2lt.tonemap_shoulder_knee, 0.40f, 0.95f);
            const float eff_k = (hdr_out ? std::max(base_k, 0.85f) : base_k) * ceil_v;
            if (hdr_out) {
                ImGui::TextDisabled(tr("当前: HDR 峰值保护软肩 (上限 %.2fx 纸白, 起拐 %.2fx)", "Active: HDR peak-guard shoulder (ceiling %.2fx, knee %.2fx)"),
                                    static_cast<double>(ceil_v), static_cast<double>(eff_k));
            } else {
                ImGui::TextDisabled(tr("当前: SDR 保色软肩 (上限 1.00x, 起拐 %.2fx)", "Active: SDR soft shoulder (ceiling 1.00x, knee %.2fx)"),
                                    static_cast<double>(eff_k));
            }
        }
        ImGui::Separator();
        if (ue_toggle("g2lt_dof", tr("现代防渗透景深 DoF (R2-B)", "Foreground-Safe Full-Res DoF (R2-B)"), &g2lt.dof_enable)) g2lt_chg = true;
        if (g2lt.dof_enable) {
            if (ue_slider("g2lt_dof_rad", tr("景深散景半径倍率", "DoF Bokeh Radius Scale"), &g2lt.dof_radius_scale, 0.50f, 1.50f, 1.00f, "%.2f")) g2lt_chg = true;
        }
        {
            const PbrDofStatusSnapshot ds = pbr_dof_status_snapshot();
            const uint64_t cur_eval = pbr_diag_snapshot().eval_frames;
            const bool recent = (ds.last_seen_frame > 0 && cur_eval >= ds.last_seen_frame &&
                                 (cur_eval - ds.last_seen_frame) <= 4u);
            if (recent) {
                ImGui::TextDisabled(tr("DoF 状态: %s | %.8s 焦点 %.1fm 强度 %.2f 半径 %.4f",
                                       "DoF live: %s | %.8s focus %.1fm str %.2f rad %.4f"),
                                    ds.replaced ? tr("R2-B 生效中", "R2-B active") : tr("原版 DoF 回退", "vanilla fallback"),
                                    ds.fs_hash, static_cast<double>(ds.focus_dist),
                                    static_cast<double>(ds.max_strength), static_cast<double>(ds.radius_u));
            } else {
                ImGui::TextDisabled("%s", tr("DoF 状态: 当前画面未启用景深 Pass", "DoF live: no active DoF pass in current shot"));
            }
        }
    }
    ue_card_end();

    // Card 2: SSGI (including emissive bounce boost moved from World Detail)
    grid.next();
    if (ue_card_begin("##c_ssgi", tr("SSGI 全局光照 (间接光反弹)", "SSGI Global Illumination"),
                      tr("1-bounce 屏幕空间间接漫反射", "1-bounce screen-space indirect diffuse"), &look.ssgi_enable, &look_chg, alpha)) {
        if (ue_slider("ssgi_str", tr("间接光强度", "SSGI Strength"), &look.ssgi_strength, 0.0f, 3.0f, 1.0f, "%.2f")) look_chg = true;
        if (ue_slider("ssgi_sat", tr("反光色彩饱和度", "Bounce Saturation"), &look.ssgi_saturation, 0.0f, 2.0f, 1.15f, "%.2f")) look_chg = true;
        if (ue_slider("ssgi_em", tr("自发光反弹提权 (荧光/灯/水晶)", "Emissive Bounce Boost"), &look.ssgi_emissive_boost, 0.0f, 2.50f, 0.85f, "%.2f")) look_chg = true;
    }
    ue_card_end();

    // Card 3: SSR
    grid.next();
    if (ue_card_begin("##c_ssr", tr("SSR 屏幕空间反射", "SSR Screen-Space Reflections"),
                      tr("水面/金属/潮湿表面实时反射", "Real-time water / metal / wet reflections"), &look.ssr_enable, &look_chg, alpha)) {
        if (ue_slider("ssr_str", tr("反射强度", "SSR Strength"), &look.ssr_strength, 0.0f, 2.0f, 0.85f, "%.2f")) look_chg = true;
        if (ue_slider("ssr_r", tr("最大粗糙度阈值", "Max Roughness Cutoff"), &look.ssr_max_roughness, 0.10f, 0.95f, 0.55f, "%.2f")) look_chg = true;
    }
    ue_card_end();

    // Card 4: XeGTAO
    grid.next();
    if (ue_card_begin("##c_gtao", tr("XeGTAO 环境光遮蔽", "XeGTAO Ambient Occlusion"),
                      tr("几何缝隙与接触暗部遮蔽", "Crevice & contact ambient occlusion"), &look.gtao_enable, &look_chg, alpha)) {
        if (ue_slider("gtao_str", tr("AO 压暗强度", "AO Strength"), &look.gtao_strength, 0.0f, 2.0f, 0.85f, "%.2f")) look_chg = true;
        if (ue_slider("gtao_rad", tr("采样半径", "Sample Radius"), &look.gtao_radius, 0.2f, 4.0f, 1.2f, "%.1f m")) look_chg = true;
    }
    ue_card_end();

    // Card 5: Contact Shadows (no test sun sliders here anymore)
    grid.next();
    if (ue_card_begin("##c_cs", tr("屏幕空间接触阴影", "Screen-Space Contact Shadows"),
                      tr("近距微阴影；测试太阳角已移至「诊断与实验」", "Near-field micro-shadows; manual sun angle is in Diagnostics"), &look.contact_shadows_enable, &look_chg, alpha)) {
        if (ue_toggle("cs_full_res", tr("全分辨率接触阴影 (关闭则半分辨率)", "Full-Res Contact Shadows (Off = Half-Res)"), &look.contact_shadows_full_res)) look_chg = true;
        if (ue_slider("cs_str", tr("阴影强度", "Shadow Strength"), &look.contact_shadows_strength, 0.0f, 1.0f, 0.65f, "%.2f")) look_chg = true;
        if (ue_slider("cs_len", tr("射线步进长度", "Ray March Length"), &look.contact_shadows_length, 0.02f, 0.25f, 0.08f, "%.2f")) look_chg = true;
    }
    ue_card_end();

    // Card 6: Gen-2 M4 World Atmosphere & Rain Wetness Response (R4 promoted, replaces retired Gen-1 atmo)
    grid.next();
    if (ue_card_begin("##c_gen2_wd",
                      tr("Gen-2 世界氛围与雨天响应 (M4)", "Gen-2 World Atmosphere & Weather (M4)"),
                      tr("雨天自动湿润联动 SSR / 远景空气透视 / 草地透光 / 水面水晶", "Weather-linked wetness + SSR / aerial haze / foliage SSS / water-crystal"),
                      &g2wd.enabled, &g2wd_chg, alpha)) {
        if (ImGui::Button(tr("加载 M4 推荐基线", "Load M4 Recommended"))) {
            g2wd = PbrGen2WorldLive{};
            g2wd.enabled = true;
            g2wd_chg = true;
        }
        ImGui::SameLine();
        if (ImGui::Button(tr("重置 M4", "Reset M4"))) {
            g2wd = PbrGen2WorldLive{};
            g2wd_chg = true;
        }
        ImGui::Separator();
        if (ue_toggle("g2wd_prof", tr("一图一策艺术定标 (Map×Weather×Time)", "Per-Titan Art Profiles (Map x Weather x Time)"), &g2wd.world_profiles_enable)) {
            g2wd_chg = true;
        }
        {
            const PbrWorldProfileSnapshot wp = pbr_world_profile_snapshot();
            ImGui::TextDisabled("%s: %s (%s) | %s | W%u%s",
                                tr("当前定标", "Active Profile"),
                                wp.profile_key, wp.map_res, wp.time_band, wp.weather_id,
                                wp.external_loaded ? " [JSON]" : "");
            ImGui::TextDisabled("  Aer=%.2fx Frox=%.2fx IBL=%.2fx BlmTh=%.2fx NFlr=%+.2f Wet=%.2f",
                                wp.aerial_scale, wp.froxel_density_scale, wp.ibl_cap_scale,
                                wp.bloom_thresh_scale, wp.night_floor_offset, wp.wetness_base);
            if (ImGui::SmallButton(tr("重载 world_profiles.json##wp_rel", "Reload world_profiles.json##wp_rel"))) {
                pbr_world_profile_request_reload();
            }
        }
        ImGui::Separator();
        ImGui::TextDisabled("%s: %s", tr("湿润度模式", "Wetness Mode"),
                            g2wd.wetness_override < 0.0f ? tr("自动跟随当前原生天气", "Auto-follow native weather") : tr("手动覆写", "Manual override"));
        if (ImGui::Button(tr("自动天气##m4wa", "Auto##m4wa"))) { g2wd.wetness_override = -1.0f; g2wd_chg = true; }
        ImGui::SameLine();
        if (ImGui::Button(tr("干燥 0.0##m4w0", "Dry 0.0##m4w0"))) { g2wd.wetness_override = 0.0f; g2wd_chg = true; }
        ImGui::SameLine();
        if (ImGui::Button(tr("中雨 0.75##m4w7", "Rain 0.75##m4w7"))) { g2wd.wetness_override = 0.75f; g2wd_chg = true; }
        ImGui::SameLine();
        if (ImGui::Button(tr("暴雨 1.0##m4w1", "Storm 1.0##m4w1"))) { g2wd.wetness_override = 1.0f; g2wd_chg = true; }
        if (ue_slider("g2wd_wet", tr("湿润度覆写 (<0=自动天气)", "Wetness Override (<0 = Auto)"), &g2wd.wetness_override, -0.05f, 1.0f, -1.0f, "%.2f")) {
            if (g2wd.wetness_override < 0.0f) g2wd.wetness_override = -1.0f;
            g2wd_chg = true;
        }
        if (ue_slider("g2wd_rdrop", tr("雨天粗糙度压缩 (联动 SSR)", "Rain Roughness Drop (SSR)"), &g2wd.rain_roughness_drop, 0.0f, 1.0f, 0.55f, "%.2f")) g2wd_chg = true;
        if (ue_slider("g2wd_rdk", tr("雨天多孔表面变暗", "Porous Wet Darkening"), &g2wd.rain_albedo_darken, 0.0f, 0.60f, 0.25f, "%.2f")) g2wd_chg = true;
        if (ue_slider("g2wd_rpud", tr("雨天水膜/水洼反光", "Wet Sheen / Puddle Specular"), &g2wd.rain_puddle_strength, 0.0f, 1.5f, 0.45f, "%.2f")) g2wd_chg = true;
        ImGui::Separator();
        if (ue_slider("g2wd_aer", tr("远景空气透视强度", "Aerial Perspective Strength"), &g2wd.aerial_strength, 0.0f, 1.5f, 0.35f, "%.2f")) g2wd_chg = true;
        if (ue_slider("g2wd_aerst", tr("空气透视起距 (m)", "Aerial Start Distance (m)"), &g2wd.aerial_start_dist, 10.0f, 200.0f, 45.0f, "%.0f")) g2wd_chg = true;
        if (ue_slider("g2wd_aerhf", tr("空气透视高度衰减", "Aerial Height Falloff"), &g2wd.aerial_height_falloff, 0.0f, 1.0f, 0.35f, "%.2f")) g2wd_chg = true;
        ImGui::Separator();
        if (ue_slider("g2wd_fsss", tr("草地/植被背光透光 (0x04/0x84)", "Foliage Backlit SSS (0x04/0x84)"), &g2wd.foliage_translucency, 0.0f, 1.5f, 0.45f, "%.2f")) g2wd_chg = true;
        if (ue_slider("g2wd_fsoft", tr("草地/植被高光柔化", "Foliage Specular Softening"), &g2wd.foliage_softness, 0.0f, 1.0f, 0.35f, "%.2f")) g2wd_chg = true;
        if (ue_slider("g2wd_fdep", tr("草地/植被微层次与根部暗化", "Grass / Foliage Relief & Root AO"), &g2wd.foliage_depth_detail, 0.0f, 1.5f, 0.65f, "%.2f")) g2wd_chg = true;
        if (ue_slider("g2wd_wc", tr("水晶/光滑非水体菲涅尔增强", "Crystal / Smooth Dielectric Fresnel"), &g2wd.water_crystal_boost, 0.0f, 1.5f, 0.40f, "%.2f")) g2wd_chg = true;
        ImGui::Separator();
        if (ue_toggle("g2wd_water_pbr", tr("次时代物理延迟水体 (R3-A, flags&0xF==9)", "Next-Gen Physical Deferred Water (R3-A)"), &g2wd.water_pbr_enable)) g2wd_chg = true;
        if (g2wd.water_pbr_enable) {
            if (ue_slider("g2wd_w_refl", tr("水面反射强度 (Fresnel + 专属 SSR/SkyProbe)", "Water Reflection (Fresnel + SSR/SkyProbe)"), &g2wd.water_refl_strength, 0.0f, 1.50f, 1.00f, "%.2f")) g2wd_chg = true;
            if (ue_slider("g2wd_w_glint", tr("水面太阳/月光碎金波光 (双瓣 GGX)", "Water Sun/Moon Wave Glint (Dual-Lobe GGX)"), &g2wd.water_glint_strength, 0.0f, 1.50f, 1.00f, "%.2f")) g2wd_chg = true;
            if (ue_slider("g2wd_w_clar", tr("水体清澈度与逆光青蓝透射 (SSS)", "Water Clarity & Backlit SSS"), &g2wd.water_clarity_sss, 0.0f, 1.50f, 0.55f, "%.2f")) g2wd_chg = true;
        }
        if (ue_toggle("g2wd_wf_pbr", tr("次时代前向瀑布增强 (R3-B, 自动识别 61 变体)", "Next-Gen Forward Waterfall (R3-B, auto 61 variants)"), &g2wd.waterfall_pbr_enable)) g2wd_chg = true;
        if (g2wd.waterfall_pbr_enable) {
            if (ue_slider("g2wd_wf_refr", tr("瀑布垂直水流折射与丝缕立体感", "Waterfall Flow Refraction & Relief"), &g2wd.waterfall_refract_strength, 0.0f, 1.50f, 0.85f, "%.2f")) g2wd_chg = true;
            if (ue_slider("g2wd_wf_foam", tr("瀑布水花阳光/洞窟透射微光", "Waterfall Foam Sparkle & Mist Glow"), &g2wd.waterfall_foam_glow, 0.0f, 1.50f, 0.65f, "%.2f")) g2wd_chg = true;
            const PbrWaterfallLiveStatus wfs = pbr_waterfall_live_status();
            if (wfs.active) {
                ImGui::TextDisabled(tr("  R3-B 状态: 生效中 (%ux%u, %u draws)", "  R3-B live: active (%ux%u, %u draws)"),
                                    wfs.width, wfs.height, wfs.draws);
            } else {
                ImGui::TextDisabled("%s", tr("  R3-B 状态: 当前画面无前向瀑布 (0 开销)", "  R3-B live: no forward waterfall in view (0 cost)"));
            }
        }
        ImGui::Separator();
        if (ue_slider("g2wd_cs_rel", tr("云海层次立体感", "Cloud Sea Volume Relief"), &g2wd.cloud_sea_relief, 0.0f, 1.5f, 0.55f, "%.2f")) g2wd_chg = true;
        if (ue_slider("g2wd_cs_trn", tr("云海阳光透射 / 银边", "Cloud Sea Sun Transmittance"), &g2wd.cloud_sea_transmittance, 0.0f, 1.5f, 0.65f, "%.2f")) g2wd_chg = true;
        if (ue_slider("g2wd_cs_shf", tr("云海海岸软雾漫溢融合", "Cloud Sea Coastal Soft-Fog Spill"), &g2wd.cloud_sea_shore_fog, 0.0f, 1.5f, 0.0f, "%.2f")) g2wd_chg = true;
        ImGui::Separator();
        if (ue_slider("g2wd_rk_tri", tr("岩石/悬崖三平面微法线", "Rock / Cliff Triplanar Micro-Normal"), &g2wd.rock_triplanar_strength, 0.0f, 1.5f, 0.65f, "%.2f")) g2wd_chg = true;
        if (ue_slider("g2wd_rk_slp", tr("岩崖顶面/陡坡苔藓与湿润", "Cliff Ledge / Slope Weathering"), &g2wd.rock_slope_detail, 0.0f, 1.5f, 0.50f, "%.2f")) g2wd_chg = true;
    }
    ue_card_end();

    // Card 7: 3D Froxel Volumetrics
    grid.next();
    if (ue_card_begin("##c_vol", tr("真 3D 体积光柱 (Froxel)", "3D Froxel Volumetric Lighting"),
                      tr("160×90×64 视锥体体积散射", "160x90x64 frustum-aligned volume scattering"), &look.volumetric_enable, &look_chg, alpha)) {
        if (ue_slider("vol_str", tr("体积光柱强度", "Volumetric Strength"), &look.volumetric_strength, 0.0f, 2.0f, 0.75f, "%.2f")) look_chg = true;
        if (ue_slider("vol_den", tr("散射介质密度", "Fog Density"), &look.volumetric_density, 0.05f, 2.0f, 0.55f, "%.2f")) look_chg = true;
        if (ue_slider("vol_g", tr("前向各向异性 (Mie g)", "Forward Anisotropy (Mie g)"), &look.volumetric_anisotropy, 0.10f, 0.92f, 0.72f, "%.2f")) look_chg = true;
        if (ue_slider("vol_pt", tr("点光源体积光晕", "Point Light Volumetric Halo"), &look.volumetric_pt_boost, 0.0f, 2.5f, 0.45f, "%.2f")) look_chg = true;
        if (ue_slider("vol_h", tr("低谷高度衰减率", "Height Falloff"), &look.volumetric_height_falloff, 0.0f, 0.15f, 0.035f, "%.3f")) look_chg = true;
    }
    ue_card_end();

    // Card 8: Temporal Denoise
    grid.next();
    if (ue_card_begin("##c_temp", tr("时域降噪 (Temporal)", "Temporal Denoise"),
                      tr("GI/SSR 跨帧累积与方差钳位", "Cross-frame GI/SSR accumulation & variance clamp"), &look.temporal_denoise, &look_chg, alpha)) {
        if (ue_toggle("temp_mv", tr("动态运动矢量重投影 (gtVelocity)", "Motion Vector Reprojection (gtVelocity)"), &look.temporal_motion_vectors)) look_chg = true;
    }
    ue_card_end();

    // Card 9: World Micro-Detail (purified)
    grid.next();
    if (ue_card_begin("##c_wd", tr("大世界表面微观质感", "World Surface Micro-Detail"),
                      tr("地形破平铺、15m 微法线与水晶微折射", "Macro anti-tiling, 15m micro-normal & crystal refract"), &look.world_detail_enable, &look_chg, alpha)) {
        if (ue_slider("wd_macro", tr("地形宏观噪声 (破平铺)", "Terrain Macro Variation"), &look.macro_variation, 0.0f, 1.50f, 0.55f, "%.2f")) look_chg = true;
        if (ue_slider("wd_micro", tr("15m 程序化微法线 (石/墙)", "15m Procedural Micro-Normal"), &look.micro_normal_strength, 0.0f, 1.50f, 0.50f, "%.2f")) look_chg = true;
        if (ue_slider("wd_crystal", tr("核心水晶菲涅尔微折射", "Core Crystal Fresnel Refraction"), &look.crystal_refract_strength, 0.0f, 1.50f, 0.75f, "%.2f")) look_chg = true;
    }
    ue_card_end();

    grid.end();
}

void draw_tab_character(PbrLookDevLive& look, bool& look_chg,
                        PbrGen2CharacterLive& g2ch, bool& g2ch_chg,
                        float s, float alpha) {
    CardGrid grid;
    grid.begin(s);

    // Card 1: Gen-2 M3 Stylized Character Sub-Material (R4 promoted, replaces retired Relink card)
    grid.next();
    if (ue_card_begin("##c_gen2_ch",
                      tr("Gen-2 角色二次元子材质 (M3)", "Gen-2 Stylized Character Sub-Materials (M3)"),
                      tr("5 色遮罩: 桃=皮肤 蓝=发丝 绿=布料 金=金属 白=眼", "5-color mask: Peach=Skin Blue=Hair Green=Cloth Gold=Metal White=Eye"),
                      &g2ch.enabled, &g2ch_chg, alpha)) {
        if (ue_toggle("g2ch_mask", tr("显示角色 5 色子材质诊断遮罩", "Show 5-Color Sub-Material Mask"), &g2ch.show_submat_mask)) g2ch_chg = true;
        if (ImGui::Button(tr("加载 M3 推荐基线", "Load M3 Recommended"))) {
            const bool prev_m = g2ch.show_submat_mask;
            g2ch = PbrGen2CharacterLive{};
            g2ch.enabled = true;
            g2ch.show_submat_mask = prev_m;
            g2ch_chg = true;
        }
        ImGui::SameLine();
        if (ImGui::Button(tr("重置 M3", "Reset M3"))) {
            g2ch = PbrGen2CharacterLive{};
            g2ch_chg = true;
        }
        ImGui::Separator();
        if (ue_slider("g2ch_sss", tr("皮肤明暗交界透光 (SSS)", "Skin Terminator SSS"), &g2ch.skin_sss_strength, 0.0f, 1.5f, 0.45f, "%.2f")) g2ch_chg = true;
        if (ue_slider("g2ch_ssss", tr("皮肤屏幕空间次表面散射 (SSSS)", "Skin Screen-Space SSS (SSSS)"), &g2ch.skin_ssss_radius, 0.0f, 1.5f, 0.65f, "%.2f")) g2ch_chg = true;
        if (ue_slider("g2ch_fsoft", tr("面部阴影柔化 / 2灯冷影 / Skin Bloom", "Face Softness / 2-Light / Skin Bloom"), &g2ch.face_shadow_softness, 0.0f, 1.0f, 0.45f, "%.2f")) g2ch_chg = true;
        if (ue_slider("g2ch_slift", tr("皮肤暗部清透保护", "Skin Shadow Cleanliness"), &g2ch.skin_shadow_lift, 0.0f, 1.0f, 0.20f, "%.2f")) g2ch_chg = true;
        if (ue_slider("g2ch_hsp", tr("发丝高光强度 (全角色)", "Hair Specular Strength"), &g2ch.hair_spec_strength, 0.0f, 1.5f, 0.55f, "%.2f")) g2ch_chg = true;
        if (ue_slider("g2ch_haniso", tr("各向异性发丝丝缕 + 逆光透发", "Anisotropic Hair Strands + Backlight"), &g2ch.hair_aniso_strand, 0.0f, 1.5f, 0.75f, "%.2f")) g2ch_chg = true;
        if (ue_slider("g2ch_hstb", tr("发丝高光时域/角度稳定", "Hair Specular Stability"), &g2ch.hair_stability, 0.0f, 1.0f, 0.70f, "%.2f")) g2ch_chg = true;
        if (ue_slider("g2ch_csh", tr("布料边缘柔光 (Velvet)", "Cloth Grazing Sheen (Velvet)"), &g2ch.cloth_sheen_strength, 0.0f, 1.5f, 0.35f, "%.2f")) g2ch_chg = true;
        if (ue_slider("g2ch_csat", tr("布料暗部色彩饱和", "Cloth Shadow Saturation"), &g2ch.cloth_shadow_sat, 0.80f, 1.50f, 1.12f, "%.2f")) g2ch_chg = true;
        if (ue_slider("g2ch_arm", tr("金属饰品/盔甲高光倍率", "Armor / Metal Specular Boost"), &g2ch.armor_spec_boost, 0.50f, 2.50f, 1.25f, "%.2f")) g2ch_chg = true;
        ImGui::Separator();
        if (ue_slider("g2ch_rmp", tr("角色暗部渐变强度", "Character Shadow Ramp"), &g2ch.shadow_ramp_strength, 0.0f, 1.2f, 0.40f, "%.2f")) g2ch_chg = true;
        if (ue_slider("g2ch_rim", tr("方向性深度边缘光强度", "Directional Depth Rim Light"), &g2ch.rim_strength, 0.0f, 1.5f, 0.45f, "%.2f")) g2ch_chg = true;
        if (ue_slider("g2ch_rimw", tr("边缘光宽度 (px)", "Rim Light Width (px)"), &g2ch.rim_width, 0.50f, 2.00f, 0.90f, "%.2f")) g2ch_chg = true;
        if (ue_slider("g2ch_cs", tr("角色接触阴影加深", "Character Contact Shadow Boost"), &g2ch.contact_shadow_boost, 0.0f, 1.0f, 0.35f, "%.2f")) g2ch_chg = true;
    }
    ue_card_end();

    // Card 2: Base Character Protection (independent of relink_mode)
    grid.next();
    if (ue_card_begin("##c_char_base",
                      tr("角色基础保护与材质权重", "Base Character Protection & Weights"),
                      tr("对角色 (MatID=2) 生效", "Applies to characters (MatID=2)"), nullptr, nullptr, alpha)) {
        if (ue_slider("toon_prot", tr("面部/肤色卡通保护", "Face / Skin Toon Protection"), &look.toon_protection, 0.0f, 1.0f, 0.75f, "%.2f")) look_chg = true;
        if (ue_slider("char_shw_w", tr("角色服饰/脚底接触影权重", "Character Contact Shadow Weight"), &look.char_shadow_weight, 0.0f, 1.0f, 0.70f, "%.2f")) look_chg = true;
        if (ue_slider("char_arm_sp", tr("角色金属护甲/武器高光增益", "Armor / Weapon Specular Gain"), &look.char_armor_spec, 0.5f, 2.0f, 1.25f, "%.2fx")) look_chg = true;
    }
    ue_card_end();

    // Card 3: Official ToonGrad
    grid.next();
    if (ue_card_begin("##c_toongrad",
                      tr("官方卡通渐变 (XC2 ToonGrad)", "Official Toon Gradient (XC2 ToonGrad)"),
                      tr("采样玩家 romfs 内的 512×256 日/夜渐变表", "Samples 512x256 day/night ramp tables from your romfs"),
                      &look.toon_grad_enable, &look_chg, alpha)) {
        if (pbr_toon_grad_available()) {
            ImGui::TextDisabled("%s", tr("状态：已加载官方 toon_grad 四表", "Status: Official toon_grad tables loaded"));
        } else {
            ImGui::TextDisabled("%s", tr("状态：未加载（romfs 无可解析的 bf2 归档）", "Status: Not loaded (no readable bf2 archive)"));
        }
        if (ue_slider("tg_str", tr("渐变强度 (替换手搓二分)", "ToonGrad Strength"), &look.toon_grad_strength, 0.0f, 1.0f, 0.60f, "%.2f")) look_chg = true;
        if (ue_toggle("tg_dlc", tr("使用 DLC 渐变表 (toon_dlc_grad)", "Use DLC Gradient (toon_dlc_grad)"), &look.toon_grad_dlc)) look_chg = true;
        ImGui::TextDisabled("%s", tr("昼夜覆盖与实验反照率乘算位于「诊断与实验」Tab", "Day/night & albedo overrides are in Diagnostics"));
    }
    ue_card_end();

    // Card 4: Eye Shading 4.5d
    grid.next();
    if (ue_card_begin("##c_eye",
                      tr("角色眼部着色 4.5d (XC3 近似)", "Character Eye Shading 4.5d (XC3-like)"),
                      tr("命中条件: toon 行 == 1 且 MatID == 2 (视图 21)", "Matches toon row == 1 & MatID == 2 (View 21)"),
                      &look.eye_enable, &look_chg, alpha)) {
        if (ue_slider("eye_str", tr("眼部总强度", "Eye Master Strength"), &look.eye_strength, 0.0f, 1.5f, 1.0f, "%.2f")) look_chg = true;
        if (ue_slider("eye_layer", tr("瞳孔 / 虹膜层次 (limbal)", "Pupil / Iris Limbal Depth"), &look.eye_layer_strength, 0.0f, 2.0f, 0.70f, "%.2f")) look_chg = true;
        if (ue_slider("eye_hl", tr("高光强度 (catchlight)", "Catchlight Strength"), &look.eye_highlight_strength, 0.0f, 2.0f, 1.00f, "%.2f")) look_chg = true;
        if (ue_slider("eye_ssr", tr("环境反射 (低值防发灰)", "Env Reflection (low avoids haze)"), &look.eye_ssr_strength, 0.0f, 2.0f, 0.15f, "%.2f")) look_chg = true;
        if (ue_slider("eye_sky", tr("天空反光", "Sky Reflection"), &look.eye_sky_strength, 0.0f, 2.0f, 0.20f, "%.2f")) look_chg = true;
        if (ue_slider("eye_depth", tr("虹膜折射 / limbal 边缘", "Iris Refraction / Limbal Ring"), &look.eye_depth_strength, 0.0f, 2.0f, 0.60f, "%.2f")) look_chg = true;
        if (ue_slider("eye_lid", tr("眼睑阴影 / 眼白暖 SSS", "Eyelid Shadow / Sclera Warm SSS"), &look.eye_lid_strength, 0.0f, 2.0f, 0.50f, "%.2f")) look_chg = true;
    }
    ue_card_end();

    grid.end();
}

void draw_tab_world(EnhancementToggles& et, bool& et_chg, bool pbr_active,
                    WorldOverrideLive& world, bool& world_chg,
                    PbrGen2MaterialLive& mat, bool& mat_chg,
                    float s, float alpha) {
    ImGui::TextColored(ImVec4(0.45f, 0.88f, 1.0f, 1.0f), "%s",
                       tr("LOD 与阴影为独立分类（不受 PBR 限制，与 F1 双向同步）；进阶阴影/云影项默认关闭",
                          "LOD & Shadows are independent categories (synced with F1); advanced overrides default off"));
    ImGui::Spacing();

    CardGrid grid;
    grid.begin(s);

    // Card 1: LOD & Grass Distance (Layer 2B)
    grid.next();
    bool eff_lod = et.master && et.lod;
    bool lod_toggled = false;
    if (ue_card_begin("##c_lod",
                      tr("世界 LOD 与植被视距", "World LOD & Foliage Draw Distance"),
                      tr("实时修改 MPF 草地视距（推荐 ≤1.60x；模型/NPC LOD 在 F1 下同步受此分类控制）",
                         "Live MPF grass distance (<=1.60x recommended; model/NPC LOD follow this category)"),
                      &eff_lod, &lod_toggled, alpha)) {
        if (ue_slider("grass_dist", tr("草地/植被视距", "Grass / Foliage Distance"), &world.grass_dist_scale, kGrassScaleMin, kGrassScaleMax, WorldTuning{}.grass, "%.2fx")) world_chg = true;
    }
    ue_card_end();
    if (lod_toggled) {
        if (eff_lod && !et.master) {
            et.master = true;
            et.lighting = false;
            et.lod = true;
            et.shadows = false;
        } else {
            et.lod = eff_lod;
            if (!et.lighting && !et.lod && !et.shadows) et.master = false;
        }
        et_chg = true;
    }

    // Card 2: CSM Cascaded Shadows (Layer 2C + Layer 3 optional overrides)
    grid.next();
    bool eff_shw = et.master && et.shadows;
    bool shw_toggled = false;
    if (ue_card_begin("##c_csm",
                      tr("阴影增强 (CSM 与进阶软影)", "Shadow Enhancements (CSM & Optional Filters)"),
                      tr("默认仅调整分辨率与距离（原版聚焦 100 m）；下方进阶项默认关闭", "Defaults scale resolution & distance only (stock 100 m focus); advanced options default off"),
                      &eff_shw, &shw_toggled, alpha)) {
        if (ue_slider("csm_res", tr("Shadow Map 分辨率倍率", "Shadow Map Resolution Scale"), &world.csm_res_scale, kShadowResMin, kShadowResMax, WorldTuning{}.shadow_res, "%.1fx")) world_chg = true;
        if (ue_slider("csm_dist", tr("阴影距离倍率", "Shadow Distance Scale"), &world.csm_dist_scale, kShadowDistMin, kShadowDistMax, WorldTuning{}.shadow, "%.2fx")) {
            world.shadow_dist_scale = world.csm_dist_scale;   // one value for cascades and the shadow cache
            world_chg = true;
        }
        if (ue_slider("csm_char", tr("角色阴影聚焦距离 (原版 100 m)", "Character Shadow Focus Dist (Stock 100 m)"), &world.csm_char_dist, 10.0f, 100.0f, 100.0f, "%.0f m")) world_chg = true;
        if (ue_slider("csm_dbias", tr("Depth Bias 倍率", "Depth Bias Scale"), &world.csm_depth_bias, 0.25f, 3.00f, 1.00f, "%.2fx")) world_chg = true;
        if (ue_slider("csm_nbias", tr("Slope/Normal 偏移 Bias", "Slope / Normal Bias"), &world.csm_normal_bias, 0.00f, 4.00f, 1.00f, "%.2f")) world_chg = true;

        ImGui::Separator();
        ImGui::TextDisabled("%s", tr("阴影滤波与进阶选项（默认 PCSS）", "Shadow Filter & Advanced Options (Default PCSS)"));
        if (ue_toggle("csm_d32", tr("32-bit 浮点阴影深度 (D16→D32)", "32-bit Float Shadow Depth (D16->D32)"), &world.csm_d32_depth)) world_chg = true;
        int sf_mode = world.shadow_pcss_enable ? kShadowFilterPcss
                    : (world.shadow_soft_filter ? kShadowFilterSoft : kShadowFilterOff);
        const char* sf_items[3] = {
            tr("关闭 (原版阴影)", "Off (Stock)"),
            tr("双边柔化 (Soft)", "Bilateral Soft"),
            tr("PCSS 接触硬化 (推荐)", "PCSS Contact-Hardening (Default)"),
        };
        if (ImGui::Combo(tr("阴影滤波模式##shw_flt", "Shadow Filter Mode##shw_flt"), &sf_mode, sf_items, 3)) {
            world.shadow_pcss_enable = (sf_mode == kShadowFilterPcss);
            world.shadow_soft_filter = (sf_mode == kShadowFilterSoft);
            world_chg = true;
        }
        if (world.shadow_soft_filter) {
            if (ue_slider("shw_soft_rad", tr("软阴影滤波半径", "Soft Filter Radius"), &world.shadow_soft_radius, 0.5f, 4.0f, 1.75f, "%.2f px")) world_chg = true;
        }
        if (world.shadow_pcss_enable) {
            if (ue_slider("shw_pcss_sz", tr("PCSS 光源柔度 (接触锐利/远影柔和)", "PCSS Light Size (Contact-Hardening)"), &world.shadow_pcss_light_size, 0.2f, 3.0f, 1.15f, "%.2f")) world_chg = true;
            if (ue_slider("shw_csm_bld", tr("CSM 级联平滑过渡带", "CSM Cascade Blend Band"), &world.shadow_csm_blend, 0.0f, 0.35f, 0.15f, "%.2f")) world_chg = true;
            if (ue_slider("shw_far_fad", tr("远景阴影平滑淡出", "Far Shadow Smooth Fade"), &world.shadow_far_fade, 0.0f, 0.40f, 0.18f, "%.2f")) world_chg = true;
        }
        if (!pbr_active && (world.shadow_soft_filter || world.shadow_pcss_enable)) {
            ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f), "%s",
                               tr("提示：PBR 光照未开启，双边软阴影 / PCSS 当前不生效", "Note: PBR lighting is off; Bilateral Soft Filter / PCSS are inactive"));
        }
        if (ue_toggle("csm_true_sun", tr("真实太阳阴影角度 (早晚长影)", "True Sun Shadow Angle (Long Dawn/Dusk)"), &world.csm_true_sun_angle)) world_chg = true;
        if (world.csm_true_sun_angle) {
            if (ue_slider("csm_min_pitch", tr("阴影最低仰角 (越小影越长)", "Min Shadow Elevation (Lower = Longer)"), &world.csm_min_sun_pitch, 10.0f, 75.0f, 18.0f, "%.0f°")) world_chg = true;
        }
    }
    ue_card_end();
    if (shw_toggled) {
        if (eff_shw && !et.master) {
            et.master = true;
            et.lighting = false;
            et.lod = false;
            et.shadows = true;
        } else {
            et.shadows = eff_shw;
            if (!et.lighting && !et.lod && !et.shadows) et.master = false;
        }
        et_chg = true;
    }

    // Card 3: Native Cloud Shadows & Sun Smooth Time (Layer 3 under Shadows)
    grid.next();
    if (ue_card_begin("##c_cloud",
                      tr("原生云影与昼夜平滑", "Native Cloud Shadows & Sun Smoothing"),
                      tr("隶属于「阴影增强」分类，默认关闭", "Sub-option under Shadows category (off by default)"),
                      &world.cloud_shadow_override, &world_chg, alpha)) {
        if (ue_slider("cloud_shw_spd", tr("云影飘动速度倍率", "Cloud Shadow Drift Speed"), &world.cloud_shadow_speed, 0.0f, 2.0f, 0.25f, "%.2fx")) world_chg = true;
        if (ue_slider("cloud_shw_str", tr("云影压暗浓度倍率", "Cloud Shadow Opacity"), &world.cloud_shadow_strength, 0.0f, 1.5f, 0.60f, "%.2fx")) world_chg = true;
        if (ue_slider("cloud_shw_scl", tr("云影云团尺度倍率", "Cloud Shadow Scale"), &world.cloud_shadow_scale, 0.5f, 3.0f, 1.50f, "%.2fx")) world_chg = true;
        if (ue_slider("sun_smooth_time", tr("太阳/云影平滑时间", "Sun / Cloud Smooth Time"), &world.sun_smooth_time, 0.0f, 4.0f, 1.2f, "%.2f s")) world_chg = true;
    }
    ue_card_end();

    // Card 4: Gen-2 M1 World Material Roughness/Metalness Rules (R4 promoted)
    grid.next();
    if (ue_card_begin("##c_gen2_mat",
                      tr("Gen-2 世界材质物理重构 (M1)", "Gen-2 World Material Rules (M1)"),
                      tr("隶属于 PBR 光照；按 L1 规则分离金属/木材/石材，保护角色与天空", "Under PBR lighting; separates metal/wood/stone via L1 rules"),
                      &mat.enabled, &mat_chg, alpha)) {
        ProbeUiState& pui = probe_ui();
        if (ue_toggle("g2_mask", tr("显示规则命中遮罩 (不改光照/历史)", "Show Rule Hit Mask (No Light/History Change)"), &mat.show_hit_mask)) mat_chg = true;
        if (ue_toggle("g2_mask", tr("显示规则命中遮罩 (不改光照/历史)", "Show Rule Hit Mask (No Light/History Change)"), &mat.show_hit_mask)) mat_chg = true;
        if (ImGui::Button(tr("加载 M1 三类基线 (0=金属 / 1=木材 / 2=石材·树干)", "Load M1 3-Class Baseline (0=Metal / 1=Wood / 2=Stone)"), ImVec2(-1.0f, 0.0f))) {
            apply_m1_default_rules(mat);
            mat_chg = true;
        }
        static constexpr const char* kRuleSlotsZh[] = {"规则 0", "规则 1", "规则 2", "规则 3", "规则 4", "规则 5", "规则 6", "规则 7"};
        static constexpr const char* kRuleSlotsEn[] = {"Rule 0", "Rule 1", "Rule 2", "Rule 3", "Rule 4", "Rule 5", "Rule 6", "Rule 7"};
        static constexpr const char* kMaskTargetsZh[] = {"全部启用规则", "仅规则 0", "仅规则 1", "仅规则 2", "仅规则 3", "仅规则 4", "仅规则 5", "仅规则 6", "仅规则 7"};
        static constexpr const char* kMaskTargetsEn[] = {"All Enabled", "Only Rule 0", "Only Rule 1", "Only Rule 2", "Only Rule 3", "Only Rule 4", "Only Rule 5", "Only Rule 6", "Only Rule 7"};
        int hl_idx = std::clamp(mat.highlight_rule + 1, 0, 8);
        ImGui::SetNextItemWidth(150.0f * s);
        if (ImGui::Combo(tr("遮罩高亮##g2_hl", "Mask Highlight##g2_hl"), &hl_idx,
                         lang_zh() ? kMaskTargetsZh : kMaskTargetsEn, 9)) {
            mat.highlight_rule = hl_idx - 1;
            mat_chg = true;
        }
        ImGui::Separator();
        pui.edit_rule = std::clamp(pui.edit_rule, 0, static_cast<int>(PbrGen2MaterialLive::kMaxRules) - 1);
        ImGui::SetNextItemWidth(110.0f * s);
        ImGui::Combo(tr("编辑槽位##g2_slot", "Edit Slot##g2_slot"), &pui.edit_rule,
                     lang_zh() ? kRuleSlotsZh : kRuleSlotsEn, 8);
        PbrMatRule& r = mat.rules[pui.edit_rule];
        ImGui::SameLine();
        if (ImGui::Checkbox(tr("本条启用##g2_ren", "Enabled##g2_ren"), &r.enabled)) mat_chg = true;

        if (ImGui::InputInt("flags (Etc.a)##g2_flg", &r.flags)) {
            r.flags = std::clamp(r.flags, 0, 255);
            mat_chg = true;
        }
        if (ImGui::Checkbox(tr("精确匹配 Etc.b##g2_mb", "Match Exact Etc.b##g2_mb"), &r.match_etc_b)) mat_chg = true;
        if (r.match_etc_b) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth(90.0f * s);
            if (ImGui::InputInt("##g2_eb", &r.etc_b)) {
                r.etc_b = std::clamp(r.etc_b, 0, 255);
                mat_chg = true;
            }
        }
        if (ue_slider("g2_r0min", tr("r0 下限", "r0 Min"), &r.r0_min, 0.0f, 1.0f, 0.0f, "%.2f")) mat_chg = true;
        if (ue_slider("g2_r0max", tr("r0 上限", "r0 Max"), &r.r0_max, 0.0f, 1.0f, 1.0f, "%.2f")) mat_chg = true;
        if (ue_slider("g2_m0min", tr("m0 下限", "m0 Min"), &r.m0_min, 0.0f, 1.0f, 0.0f, "%.2f")) mat_chg = true;
        if (ue_slider("g2_m0max", tr("m0 上限", "m0 Max"), &r.m0_max, 0.0f, 1.0f, 1.0f, "%.2f")) mat_chg = true;
        ImGui::Separator();
        if (ue_slider("g2_rscale", tr("粗糙度倍率 (scale)", "Roughness Scale"), &r.roughness_scale, 0.20f, 2.00f, 1.0f, "%.2f")) mat_chg = true;
        if (ue_slider("g2_rbias", tr("粗糙度偏移 (bias)", "Roughness Bias"), &r.roughness_bias, -0.80f, 0.50f, 0.0f, "%+.2f")) mat_chg = true;
        if (ue_slider("g2_spec", tr("高光/反射倍率 (spec)", "Specular Scale"), &r.spec_scale, 0.00f, 3.00f, 1.0f, "%.2f")) mat_chg = true;
        if (ue_slider("g2_mbias", tr("金属度偏移 (metal)", "Metalness Bias"), &r.metal_bias, -0.50f, 0.50f, 0.0f, "%+.2f")) mat_chg = true;
        if (ImGui::Button(tr("放开 r0/m0", "Full r0/m0"))) {
            r.r0_min = 0.0f; r.r0_max = 1.0f; r.m0_min = 0.0f; r.m0_max = 1.0f;
            mat_chg = true;
        }
        ImGui::SameLine();
        if (ImGui::Button(tr("重置本条", "Reset Rule"))) {
            r = PbrMatRule{};
            mat_chg = true;
        }
        ImGui::SameLine();
        if (ImGui::Button(tr("清空全部", "Clear All"))) {
            mat = PbrGen2MaterialLive{};
            mat_chg = true;
        }
    }
    ue_card_end();

    grid.end();
}

void draw_tab_debug(PbrDebugLive& dbg, bool& dbg_chg, PbrGen2MaterialLive& mat, bool& mat_chg,
                    const PbrDiagSnapshot& diag, const PbrLookDevLive& look, float s, float alpha) {
    static constexpr const char* kDbgItems[] = {
        "0  最终合成 (Final)",
        "1  Albedo 漫反射 (t8)",
        "2  视空间法线 (t10)",
        "3  粗糙度 (1 - Gloss)",
        "4  金属度 (t9.R)",
        "5  材质分类 (MatID)",
        "6  XeGTAO 遮蔽",
        "7  屏幕接触阴影",
        "8  线性深度",
        "9  SSGI 间接反弹光",
        "10 SSR 屏幕反射",
        "11 Sky IBL + 探针色卡",
        "12 大气散射与空气透视",
        "13 灰模校准 (Clay)",
        "14 全光源诊断 (Lights)",
        "15 阴影遮罩 (ShadowMask)",
        "16 点光源 PBR 贡献 (PtLight PBR)",
        "17 CSM 3D 对齐 (CSM Align)",
        "18 体积光柱 (Volumetric Froxel)",
        "19 官方卡通渐变 (ToonGrad)",
        "20 材质 flags 三合一 (Etc.a / &7 / toon 行)",
        "21 眼睛识别 (Eye mask)",
        "22 语义材质 ID (Semantic ID)"
    };
    static constexpr const char* kDbgItemsEn[] = {
        "0  Final image",
        "1  Albedo (t8)",
        "2  View-space normals (t10)",
        "3  Roughness (1 - gloss)",
        "4  Metalness (t9.R)",
        "5  Material ID (MatID)",
        "6  XeGTAO occlusion",
        "7  Contact shadows",
        "8  Linear depth",
        "9  SSGI bounce light",
        "10 SSR reflections",
        "11 Sky IBL + probe swatches",
        "12 Atmosphere and aerial perspective",
        "13 Clay (grey model)",
        "14 All lights (Lights)",
        "15 Shadow mask (ShadowMask)",
        "16 Point light PBR contribution",
        "17 CSM 3D alignment",
        "18 Volumetric froxels",
        "19 Official toon gradient (ToonGrad)",
        "20 Material flags (Etc.a / &7 / toon row)",
        "21 Eye mask",
        "22 Semantic Material ID"
    };

    // ---- Top Hero Bar: Big Magnifier One-Click Scene Picker (G-Buffer + Deep Pick) ----
    {
        ProbeUiState& pui = probe_ui();
        if (!look.enabled) pui.armed = false;
        const bool armed = pui.armed && look.enabled;
        const float bar_h = 54.0f * s;
        const float avail_w = ImGui::GetContentRegionAvail().x;
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 p0 = ImGui::GetCursorScreenPos();
        const ImVec2 p1(p0.x + avail_w, p0.y + bar_h);
        const ImU32 bg_col = armed
            ? ImGui::ColorConvertFloat4ToU32(ImVec4(0.08f, 0.28f, 0.34f, 0.92f * alpha))
            : ImGui::ColorConvertFloat4ToU32(ImVec4(0.11f, 0.14f, 0.20f, 0.90f * alpha));
        const ImU32 bd_col = armed
            ? ImGui::ColorConvertFloat4ToU32(ImVec4(0.28f, 0.88f, 0.98f, 0.95f))
            : ImGui::ColorConvertFloat4ToU32(ImVec4(0.28f, 0.36f, 0.48f, 0.75f));
        dl->AddRectFilled(p0, p1, bg_col, 8.0f * s);
        dl->AddRect(p0, p1, bd_col, 8.0f * s, 0, armed ? 2.0f * s : 1.0f * s);

        ImGui::SetCursorScreenPos(ImVec2(p0.x + 8.0f * s, p0.y + 5.0f * s));
        const float btn_sz = 44.0f * s;
        const ImVec2 bp0 = ImGui::GetCursorScreenPos();
        const ImVec2 bp1(bp0.x + btn_sz, bp0.y + btn_sz);
        if (!look.enabled) ImGui::BeginDisabled();
        if (ImGui::InvisibleButton("##top_magnifier_pick", ImVec2(btn_sz, btn_sz))) {
            pui.armed = !pui.armed;
            pui.auto_deep_pick = true;
        }
        const bool hov = ImGui::IsItemHovered();
        if (!look.enabled) ImGui::EndDisabled();

        const ImU32 btn_bg = armed
            ? ImGui::ColorConvertFloat4ToU32(ImVec4(0.18f, 0.78f, 0.90f, 0.95f))
            : (hov ? ImGui::ColorConvertFloat4ToU32(ImVec4(0.22f, 0.30f, 0.44f, 0.95f))
                   : ImGui::ColorConvertFloat4ToU32(ImVec4(0.16f, 0.21f, 0.31f, 0.95f)));
        dl->AddRectFilled(bp0, bp1, btn_bg, 8.0f * s);
        // Vector magnifying glass icon (sharp at any DPI, zero glyph dependency)
        const ImVec2 ctr(bp0.x + btn_sz * 0.44f, bp0.y + btn_sz * 0.43f);
        const float rad = btn_sz * 0.23f;
        const ImU32 icon_col = armed
            ? ImGui::ColorConvertFloat4ToU32(ImVec4(0.04f, 0.10f, 0.14f, 1.0f))
            : ImGui::ColorConvertFloat4ToU32(ImVec4(0.86f, 0.93f, 1.00f, 1.0f));
        dl->AddCircle(ctr, rad, icon_col, 24, 2.6f * s);
        dl->AddLine(ImVec2(ctr.x + rad * 0.72f, ctr.y + rad * 0.72f),
                    ImVec2(bp0.x + btn_sz * 0.80f, bp0.y + btn_sz * 0.80f),
                    icon_col, 3.2f * s);

        const WorkbenchLauncherInfo& wb_info = workbench_launcher_info();
        const TexHighlightState hl_top = pbr_tex_highlight_state();
        float right_reserved = 12.0f * s;
        if (wb_info.available) right_reserved += 136.0f * s;
        if (hl_top.active) right_reserved += 120.0f * s;

        const float text_x0 = bp1.x + 12.0f * s;
        const float text_x1 = std::max(text_x0 + 60.0f * s, p1.x - right_reserved);
        ImGui::PushClipRect(ImVec2(text_x0, p0.y), ImVec2(text_x1, p1.y), true);
        ImGui::SetCursorScreenPos(ImVec2(text_x0, p0.y + 8.0f * s));
        ImGui::BeginGroup();
        if (!look.enabled) {
            ImGui::TextColored(ImVec4(0.75f, 0.78f, 0.85f, 1.0f), "%s",
                               tr("画面点选取样 (需先开启顶部 PBR 总开关)", "Scene Click Picker (enable PBR Master Toggle first)"));
            ImGui::TextDisabled("%s", tr("G-Buffer + Deep Pick，点击画面同步至工作台",
                                         "G-Buffer + Deep Pick; click to sync to Workbench"));
        } else if (armed) {
            ImGui::TextColored(ImVec4(0.40f, 0.96f, 1.00f, 1.0f), "%s",
                               tr("取样已就绪 — 在面板外左键点目标物体",
                                  "Picker ARMED — left-click any surface outside panel"));
            ImGui::TextDisabled("%s", tr("单击取样同步；双击画面快速品红高亮 / 取消",
                                         "Click: pick & sync; Double-click: toggle magenta HL"));
        } else {
            ImGui::TextColored(ImVec4(0.92f, 0.96f, 1.00f, 1.0f), "%s",
                               tr("点击放大镜：开启画面左键点选取样 (自动 Deep Pick)",
                                  "Click Magnifier: Arm Scene Picker (Auto Deep Pick)"));
            ImGui::TextDisabled("%s", tr("点击画面抓贴图并同步至工作台，未开启时零开销",
                                         "Click any object to inspect & sync; zero idle cost"));
        }
        ImGui::EndGroup();
        ImGui::PopClipRect();

        float right_edge = p1.x - 10.0f * s;
        if (wb_info.available) {
            WorkbenchRuntimeStatus& wb_st = workbench_runtime_status();
            const auto now = std::chrono::steady_clock::now();
            if (now - wb_st.last_poll >= std::chrono::milliseconds(1000)) {
                wb_st.last_poll = now;
                wb_st.online = workbench_poll_online(wb_info, wb_st.url);
                if (wb_st.online || now >= wb_st.launch_until) wb_st.starting = false;
            }
            const float wb_w = 128.0f * s;
            right_edge -= wb_w;
            ImGui::SetCursorScreenPos(ImVec2(right_edge, p0.y + 13.0f * s));
            const ImVec4 wb_col = wb_st.online
                ? ImVec4(0.10f, 0.50f, 0.36f, 0.95f)
                : (wb_st.starting ? ImVec4(0.56f, 0.42f, 0.12f, 0.95f)
                                  : ImVec4(0.18f, 0.32f, 0.50f, 0.95f));
            const char* wb_lbl = wb_st.online
                ? tr("工作台 [运行中]##top_wb", "Workbench [Live]##top_wb")
                : (wb_st.starting ? tr("启动中...##top_wb", "Starting...##top_wb")
                                  : tr("打开工作台##top_wb", "Open Workbench##top_wb"));
            ImGui::PushStyleColor(ImGuiCol_Button, wb_col);
            if (ImGui::Button(wb_lbl, ImVec2(wb_w, 28.0f * s))) {
                workbench_open_or_launch(wb_info, wb_st);
            }
            ImGui::PopStyleColor();
            if (ImGui::IsItemHovered()) {
                ImGui::BeginTooltip();
                ImGui::PushTextWrapPos(340.0f * s);
                ImGui::TextUnformatted(tr(
                    "启动或打开本地 PBR 实时联调工作台（独立窗口，零游戏内遮挡）。\n"
                    "支持查看原图缩略图、跨图影响告警、CC0 导航与整包 .zip 拖入转 DDS 热重载。",
                    "Launch or open the local PBR Live Workbench (standalone app window).\n"
                    "View thumbnails, cross-map impact, CC0 links, and drag-and-drop .zip DDS hot-reload."));
                ImGui::Separator();
                ImGui::TextDisabled("%s: %s (%s)",
                                    tr("当前状态", "Status"),
                                    wb_st.online ? tr("运行中 — 点击直接打开窗口", "Running — click to open window")
                                                 : (wb_st.starting ? tr("正在启动本地服务...", "Starting local server...")
                                                                   : tr("未启动 — 点击后台拉起", "Stopped — click to launch")),
                                    wb_st.url.c_str());
                if (wb_st.launch_failed) {
                    ImGui::TextColored(ImVec4(1.0f, 0.42f, 0.42f, 1.0f), "%s",
                                       tr("启动失败：未检测到含 Pillow 与 numpy 的 Python，详见 work\\scene_scan\\workbench_server.log",
                                          "Launch failed: no Python with Pillow + numpy found (see work\\scene_scan\\workbench_server.log)"));
                }
                if (wb_info.elevated) {
                    ImGui::TextColored(ImVec4(1.0f, 0.78f, 0.25f, 1.0f), "%s",
                                       tr("提示：当前游戏以管理员权限运行，由此拉起的工作台可能无法从普通资源管理器拖入 .zip（建议手动双击 tools\\pbr\\launch-workbench.cmd）。",
                                          "Note: Game is running elevated; Windows UIPI may block Explorer drag-and-drop into child windows (double-click tools\\pbr\\launch-workbench.cmd directly instead)."));
                }
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            }
            right_edge -= 8.0f * s;
        }

        if (hl_top.active) {
            const float clr_w = 112.0f * s;
            right_edge -= clr_w;
            ImGui::SetCursorScreenPos(ImVec2(right_edge, p0.y + 13.0f * s));
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.88f, 0.08f, 0.78f, 0.95f));
            if (ImGui::Button(tr("关闭品红高亮##top_hl", "Clear HL##top_hl"), ImVec2(clr_w, 28.0f * s))) {
                pbr_tex_highlight_clear();
            }
            ImGui::PopStyleColor();
        }
        ImGui::SetCursorScreenPos(ImVec2(p0.x, p1.y + 8.0f * s));
    }

    CardGrid grid;
    grid.begin(s);

    // ---- Card 0: Transient World Time & Weather Debug Control (pinned at top for M4 weather testing) ----
    grid.next();
    if (ue_card_begin("##c_env_dbg",
                      tr("世界时间与天气调试 (内存态)", "World Time & Weather Debug (Transient)"),
                      tr("直调原生引擎 setWeatherSlot / setTime / stopTime；重启恢复", "Calls native setWeatherSlot / setTime / stopTime; resets on restart"),
                      nullptr, nullptr, alpha)) {
        const bool zh = lang_zh();
        const WorldEnvDebugSnapshot env = world_env_debug_snapshot();
        static float s_fade_sec = 0.5f;
        static int s_edit_hour = 12;
        static int s_edit_min = 0;
        static bool s_time_synced = false;
        if (env.valid && !s_time_synced) {
            s_edit_hour = env.hour;
            s_edit_min = env.minute;
            s_time_synced = true;
        }
        if (env.valid) {
            char map_buf[80];
            format_map_display(env.map_id, env.map_name, env.map_res, map_buf, sizeof map_buf);
            ImGui::Text("%s: %s  |  %s: %02d:%02d%s",
                        tr("地图", "Map"), map_buf, tr("时间", "Time"), env.hour, env.minute,
                        env.time_stopped ? tr(" [已冻结]", " [Frozen]") : "");
            if (env.current_slot == 5u) {
                ImGui::Text("%s: %s%s", tr("当前天气", "Weather"), tr("晴天 (默认)", "Clear (Default)"),
                            env.weather_locked ? tr(" [已锁定]", " [Locked]") : "");
            } else {
                const char* wname = weather_id_name(env.current_weather_id, zh);
                if (wname) {
                    ImGui::Text("%s: %s (%s%u / ID%u)%s", tr("当前天气", "Weather"), wname,
                                tr("槽", "Slot "), env.current_slot, env.current_weather_id,
                                env.weather_locked ? tr(" [已锁定]", " [Locked]") : "");
                } else {
                    ImGui::Text("%s: #%u (%s%u)%s", tr("当前天气", "Weather"), env.current_weather_id,
                                tr("槽", "Slot "), env.current_slot,
                                env.weather_locked ? tr(" [已锁定]", " [Locked]") : "");
                }
            }
        } else {
            ImGui::TextDisabled("%s", tr("未进入地图场景（载入存档后生效）", "Not in field map (active after loading a save)"));
        }
        if (env.last_status[0] != '\0') {
            ImGui::TextDisabled("%s: %s", tr("状态", "Status"), env.last_status);
        }
        ImGui::Separator();

        // Weather controls (only show default clear + valid weather slots on the current map)
        ImGui::SetNextItemWidth(-1.0f);
        ImGui::SliderFloat(tr("天气渐变时长 (秒)##env_fade", "Weather Fade (sec)##env_fade"), &s_fade_sec, 0.0f, 4.0f, "%.1fs");
        auto weather_btn = [&](int slot, const char* label, bool enabled) {
            const bool active = env.valid && static_cast<int>(env.current_slot) == slot;
            if (!enabled) ImGui::BeginDisabled();
            if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.52f, 0.36f, 0.90f));
            if (ImGui::Button(label)) {
                WorldEnvDebugCmd cmd{};
                cmd.kind = WorldEnvCmdKind::SetWeatherSlot;
                cmd.arg0 = slot;
                cmd.fade_sec = s_fade_sec;
                world_env_debug_push_cmd(cmd);
            }
            if (active) ImGui::PopStyleColor();
            if (!enabled) ImGui::EndDisabled();
        };
        weather_btn(5, tr("晴天(默认)##env_ws5", "Clear (Def)##env_ws5"), env.valid);
        if (env.valid) {
            for (int s_idx = 1; s_idx <= 4; ++s_idx) {
                const uint32_t wid = env.slot_weather_ids[s_idx - 1];
                if (wid == 0) continue;  // hide unused/invalid weather slots for this map
                ImGui::SameLine();
                const char* wname = weather_id_name(wid, zh);
                char bname[64];
                if (wname) std::snprintf(bname, sizeof(bname), "%s##env_ws%d", wname, s_idx);
                else std::snprintf(bname, sizeof(bname), "%s#%u##env_ws%d", tr("天气", "Weather"), wid, s_idx);
                weather_btn(s_idx, bname, true);
            }
        }
        bool wlock = env.weather_locked;
        if (!env.valid) ImGui::BeginDisabled();
        if (ImGui::Checkbox(tr("锁定天气（阻止自然轮换）##env_wlock", "Lock Weather (Stop Auto Rotation)##env_wlock"), &wlock)) {
            WorldEnvDebugCmd cmd{};
            cmd.kind = WorldEnvCmdKind::SetWeatherLock;
            cmd.arg0 = wlock ? 1 : 0;
            world_env_debug_push_cmd(cmd);
        }
        ImGui::Separator();

        // Time controls
        auto time_preset = [&](const char* label, int hh, int mm) {
            if (ImGui::Button(label)) {
                s_edit_hour = hh;
                s_edit_min = mm;
                WorldEnvDebugCmd cmd{};
                cmd.kind = WorldEnvCmdKind::SetTime;
                cmd.arg0 = hh;
                cmd.arg1 = mm;
                world_env_debug_push_cmd(cmd);
            }
        };
        time_preset(tr("清晨 06:00", "Dawn 06:00"), 6, 0);
        ImGui::SameLine();
        time_preset(tr("正午 12:00", "Noon 12:00"), 12, 0);
        ImGui::SameLine();
        time_preset(tr("黄昏 17:30", "Dusk 17:30"), 17, 30);
        ImGui::SameLine();
        time_preset(tr("深夜 23:00", "Night 23:00"), 23, 0);

        ImGui::SetNextItemWidth(130.0f * s);
        ImGui::SliderInt(tr("时##env_hh", "Hr##env_hh"), &s_edit_hour, 0, 23);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(130.0f * s);
        ImGui::SliderInt(tr("分##env_mm", "Min##env_mm"), &s_edit_min, 0, 59);
        ImGui::SameLine();
        if (ImGui::Button(tr("应用时间##env_apply_t", "Set Time##env_apply_t"))) {
            WorldEnvDebugCmd cmd{};
            cmd.kind = WorldEnvCmdKind::SetTime;
            cmd.arg0 = s_edit_hour;
            cmd.arg1 = s_edit_min;
            world_env_debug_push_cmd(cmd);
        }
        bool tstop = env.time_stopped;
        if (ImGui::Checkbox(tr("冻结时间流逝##env_tstop", "Freeze Clock##env_tstop"), &tstop)) {
            WorldEnvDebugCmd cmd{};
            cmd.kind = WorldEnvCmdKind::SetTimeStop;
            cmd.arg0 = tstop ? 1 : 0;
            world_env_debug_push_cmd(cmd);
        }
        if (!env.valid) ImGui::EndDisabled();
    }
    ue_card_end();

    // Card 1: Debug View & 20-Layer Diag Pack
    grid.next();
    if (ue_card_begin("##c_dbg_view",
                      tr("调试切片视图与诊断导图", "Debug Slice Views & Diag Pack"),
                      tr("所有调试与实验项均不写入画风预设", "Debug & lab controls are never written to presets"),
                      nullptr, nullptr, alpha)) {
        const float orig_x = ImGui::GetCursorPosX();
        const float full_w = ImGui::GetContentRegionAvail().x;
        const float label_w = std::min(110.0f * s, full_w * 0.38f);
        const float combo_w = std::max(100.0f * s, full_w - label_w - 6.0f * s);
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(tr("切片视图", "Debug View"));
        ImGui::SameLine(0.0f, 0.0f);
        ImGui::SetCursorPosX(orig_x + full_w - combo_w);
        ImGui::SetNextItemWidth(combo_w);
        if (ImGui::Combo("##dbg_view", &dbg.debug_view, lang_zh() ? kDbgItems : kDbgItemsEn, IM_ARRAYSIZE(kDbgItems))) {
            dbg_chg = true;
        }

        if (ImGui::Button(tr("一键导出 20 层全量诊断图包 [Shift+F12]", "Export 20-Layer Diag Pack [Shift+F12]"), ImVec2(-1.0f, 0.0f))) {
            pbr_request_diag_pack();
        }
        std::string done_dir;
        if (!pbr_diag_pack_tick(false, nullptr, &done_dir) && !done_dir.empty()) {
            ImGui::TextDisabled("%s: %s", tr("最近导出", "Last export"), done_dir.c_str());
        }
    }
    ue_card_end();

    // Card 2: Material Flags Histogram
    grid.next();
    if (ue_card_begin("##c_flags_hist",
                      tr("材质 flags 诊断 (Etc.a 直方图)", "Material Flags Histogram (Etc.a)"),
                      tr("只读回读统计写 pbr_diag.json，不改画面", "Read-only stats to pbr_diag.json; no visual change"),
                      &dbg.flags_hist, &dbg_chg, alpha)) {
        if (!diag.etc_hist_valid) {
            ImGui::TextDisabled("%s", tr("等待样本（打开后约 1–2 秒刷新，需 G-Buffer 已捕获）", "Waiting for sample (refreshes in 1-2s when G-Buffer active)"));
        } else {
            const double total = (diag.etc_hist_w && diag.etc_hist_h)
                ? static_cast<double>(diag.etc_hist_w) * static_cast<double>(diag.etc_hist_h)
                : 1.0;
            ImGui::Text("%ux%u (%s #%u)", diag.etc_hist_w, diag.etc_hist_h, tr("帧", "frame"), diag.etc_hist_frames);
            ImGui::Text("flags&3: 0=%.1f%% 1=%.1f%% 2=%.1f%% 3=%.1f%%",
                        100.0 * diag.etc_matid_hist[0] / total, 100.0 * diag.etc_matid_hist[1] / total,
                        100.0 * diag.etc_matid_hist[2] / total, 100.0 * diag.etc_matid_hist[3] / total);
            ImGui::Text("flags&7: %.1f/%.1f/%.1f/%.1f/%.1f/%.1f/%.1f/%.1f%%",
                        100.0 * diag.etc_a7_hist[0] / total, 100.0 * diag.etc_a7_hist[1] / total,
                        100.0 * diag.etc_a7_hist[2] / total, 100.0 * diag.etc_a7_hist[3] / total,
                        100.0 * diag.etc_a7_hist[4] / total, 100.0 * diag.etc_a7_hist[5] / total,
                        100.0 * diag.etc_a7_hist[6] / total, 100.0 * diag.etc_a7_hist[7] / total);
            if (diag.etc_pair_count > 0) {
                ImGui::Text("%s: flags=0x%02X / toon %u (%.1f%%)",
                            tr("最多一对", "Top pair"), diag.etc_pair_a[0], diag.etc_pair_b[0], 100.0 * diag.etc_pair_n[0] / total);
            }
        }
    }
    ue_card_end();

    // Card 3: Experimental Overrides
    grid.next();
    if (ue_card_begin("##c_exp",
                      tr("实验性覆写 (仅调试对比)", "Experimental Overrides (Debug Only)"),
                      tr("太阳轨迹、手动测试角与 ToonGrad 日夜/反照率覆写", "Sun arc, manual sun angle & ToonGrad overrides"),
                      nullptr, nullptr, alpha)) {
        if (ue_toggle("sim_sun_arc", tr("模拟真实昼夜太阳轨迹 (按时钟东升西落)", "Simulate True Day/Night Sun Arc"), &dbg.sim_sun_arc)) dbg_chg = true;
        if (dbg.sim_sun_arc) {
            if (ue_slider("sim_sun_azim", tr("太阳轨迹方位偏移", "Sun Arc Azimuth Offset"), &dbg.sim_sun_azim_offset, -180.0f, 180.0f, 0.0f, "%.0f°")) dbg_chg = true;
        }
        ImGui::Separator();
        ImGui::TextDisabled("%s", tr("手动测试太阳角 (仅关闭「自动追踪引擎太阳」时生效):", "Manual Test Sun Angle (when Auto-Track Sun is off):"));
        if (ue_slider("cs_az", tr("测试太阳方位角", "Test Sun Azimuth"), &dbg.sun_azimuth, 0.0f, 6.28f, 0.65f, "%.2f")) dbg_chg = true;
        if (ue_slider("cs_el", tr("测试太阳仰角", "Test Sun Elevation"), &dbg.sun_elevation, 0.05f, 1.50f, 0.70f, "%.2f")) dbg_chg = true;
        ImGui::Separator();
        if (ue_toggle("tg_albedo", tr("ToonGrad 官方位置：只乘反照率 (实验)", "ToonGrad Albedo-Only Multiply (Exp)"), &dbg.toon_grad_albedo)) dbg_chg = true;
        if (ue_slider("tg_dayw", tr("ToonGrad 日/夜表覆盖 (-1 = 跟随太阳)", "ToonGrad Day/Night Override (-1 = Auto)"), &dbg.toon_grad_day_override, -1.0f, 1.0f, -1.0f, "%.2f")) dbg_chg = true;
    }
    ue_card_end();

    // Card 4: Gen-2 Super Pixel Probe (G-Buffer + On-Demand Deep Pick + Multi-Pin Board)
    grid.next();
    if (ue_card_begin("##c_probe",
                      tr("Gen-2 超级像素吸管 (G-Buffer + Deep Pick)", "Gen-2 Super Pixel Probe (G-Buffer + Deep Pick)"),
                      tr("点击画面取样；支持单像素穿透多层 Draw / Shader / 纹理与波及统计；未触发零开销",
                         "Click scene to probe G-Buffer + penetrating Draws / Shaders / Textures; zero idle cost"),
                      nullptr, nullptr, alpha)) {
        const bool zh = lang_zh();
        ProbeUiState& pui = probe_ui();
        const PbrProbeResult pr = pbr_probe_result();
        const PbrDeepPickResult dp = pbr_deep_pick_result();
        if (dp.valid && dp.request_id != pui.last_deep_req) {
            pui.last_deep_req = dp.request_id;
            pui.selected_layer = 0;
        }
        if (!look.enabled) {
            ImGui::TextDisabled("%s", tr("请先开启顶部「PBR 渲染管线总开关」以捕获 G-Buffer",
                                         "Enable the top PBR Master Toggle to capture G-Buffer"));
            pui.armed = false;
        } else {
            if (ue_toggle("probe_arm", tr("画面左键点选取样 (自动联动 Deep Pick，微闪 1 帧)", "Left-Click Scene Picker (Auto Deep Pick, 1-frame flash)"), &pui.armed)) {
                pui.auto_deep_pick = true;
            }
            if (pui.armed) {
                ImGui::TextColored(ImVec4(0.35f, 0.92f, 1.0f, 1.0f), "%s",
                                   tr("已就绪：在面板外左键点击目标表面取样（也可点顶部大放大镜开关）",
                                      "Armed: left-click any surface outside this panel (or toggle via top magnifier)"));
            }
        }

        if (pr.pending) {
            ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.35f, 1.0f), "%s (req #%u)...", tr("G-Buffer 采样刷新中", "G-Buffer refreshing"), pr.request_id);
        }
        if (pr.valid) {
            if (pr.env_valid) {
                char map_buf[80];
                format_map_display(pr.map_id, pr.map_name, pr.map_res, map_buf, sizeof map_buf);
                const char* wname = (pr.weather_slot == 5u)
                    ? tr("晴天(默认)", "Clear")
                    : (weather_id_name(pr.weather_id, zh) ? weather_id_name(pr.weather_id, zh) : "?");
                ImGui::TextColored(ImVec4(0.95f, 0.85f, 0.45f, 1.0f),
                                   "%s: %s | %s (#%u) | %02d:%02d",
                                   tr("上下文", "Context"), map_buf, wname, pr.weather_id, pr.time_hour, pr.time_minute);
            }
            ImGui::Text("%s (%u,%u) / GBuf (%u,%u) | %s %.2f",
                        tr("场景", "Scene"), pr.scene_x, pr.scene_y, pr.gbuf_x, pr.gbuf_y, tr("深度", "Depth"), pr.lin_depth);
            ImGui::Text("flags 0x%02X (%u)  B %u  mat_id %u [%s]  SemID %u [%s]",
                        pr.flags, pr.flags, pr.etc_b, pr.mat_id, mat_id_label(pr.mat_id, pr.flags),
                        pr.sem_id, pbr_semantic_id_name(pr.sem_id));
            ImGui::Text("%s r0 %.3f -> r1 %.3f | %s m0 %.3f -> m1 %.3f",
                        tr("粗糙度", "Rough"), pr.r0, pr.r1, tr("金属度", "Metal"), pr.m0, pr.m1);
            ImGui::TextColored(ImVec4(0.65f, 0.92f, 1.0f, 1.0f),
                               "%s: %s %.3f | %s %+.3f | %s %+.3f | %s %+.3f => %.3f",
                               tr("能量拆账(Y)", "Energy(Y)"),
                               tr("基底", "Base"), pr.energy_base,
                               tr("间接", "Ind"), pr.energy_indirect,
                               tr("镜面", "Spec"), pr.energy_spec,
                               tr("氛围", "Atmo"), pr.energy_atmo, pr.energy_final);
            ImGui::TextDisabled("AO %.2f | M4 %s %.2f", pr.probe_ao, tr("湿润", "Wet"), pr.probe_wet);
            if (pr.matched_rule >= 0) {
                ImGui::TextColored(ImVec4(1.0f, 0.45f, 0.88f, 1.0f), "%s: %d", tr("命中规则", "Matched Rule"), pr.matched_rule);
            } else {
                ImGui::TextDisabled("%s", tr("命中规则: 无", "Matched Rule: None"));
            }
            if (pr.stale) {
                ImGui::TextColored(ImVec4(1.0f, 0.72f, 0.25f, 1.0f), "%s (%s)", tr("提示: 读数已过期", "Note: stale probe"), pr.status);
            }
            const bool is_protected = (pr.mat_id == 2u || pr.mat_id == 3u || pr.flags == 0u);
            if (is_protected) ImGui::BeginDisabled();
            if (ImGui::Button(tr("带入规则", "To Rule"))) {
                const int slot = std::clamp(pui.edit_rule, 0, static_cast<int>(PbrGen2MaterialLive::kMaxRules) - 1);
                PbrMatRule& r = mat.rules[slot];
                r.enabled = true;
                r.flags = static_cast<int>(pr.flags);
                r.match_etc_b = true;
                r.etc_b = static_cast<int>(pr.etc_b);
                r.r0_min = std::clamp(pr.r0 - 0.08f, 0.0f, 1.0f);
                r.r0_max = std::clamp(pr.r0 + 0.08f, 0.0f, 1.0f);
                r.m0_min = 0.0f;
                r.m0_max = 1.0f;
                mat.show_hit_mask = true;
                mat.highlight_rule = slot;
                mat_chg = true;
            }
            if (is_protected) ImGui::EndDisabled();
            ImGui::SameLine();
            if (dp.pending) ImGui::BeginDisabled();
            if (ImGui::Button(tr("深度抓此像素 (Deep Pick)", "Deep Pick Pixel"))) {
                pbr_deep_pick_request(pr.qx, pr.qy);
            }
            if (dp.pending) ImGui::EndDisabled();
            ImGui::SameLine();
            if (ImGui::Button(tr("加入采样板", "Pin Sample"))) {
                SavedProbeEntry ent{};
                ent.id = pui.next_pin_id++;
                ent.probe = pr;
                if (dp.valid && dp.hit_count > 0) {
                    const int idx = std::clamp(pui.selected_layer, 0, static_cast<int>(dp.hit_count) - 1);
                    ent.has_deep = true;
                    ent.selected_draw = dp.hits[idx];
                }
                if (pui.pins.size() >= 16) pui.pins.erase(pui.pins.begin());
                pui.pins.push_back(ent);
                pui.selected_pin = static_cast<int>(pui.pins.size()) - 1;
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("复制", "Copy"))) {
                char buf[704];
                std::snprintf(buf, sizeof buf,
                              "map=%u(%s/%s) weather=%u(slot%u) time=%02d:%02d scene=(%u,%u)/%ux%u gbuf=(%u,%u)/%ux%u flags=0x%02X(%u) B=%u mat_id=%u sem_id=%u(%s) r0=%.3f r1=%.3f m0=%.3f m1=%.3f depth=%.2f rule=%d Y_base=%.3f Y_ind=%+.3f Y_spec=%+.3f Y_atmo=%+.3f Y_final=%.3f ao=%.2f wet=%.2f",
                              pr.map_id, pr.map_name, pr.map_res, pr.weather_id, pr.weather_slot, pr.time_hour, pr.time_minute,
                              pr.scene_x, pr.scene_y, pr.scene_w, pr.scene_h,
                              pr.gbuf_x, pr.gbuf_y, pr.gbuf_w, pr.gbuf_h,
                              pr.flags, pr.flags, pr.etc_b, pr.mat_id, pr.sem_id, pbr_semantic_id_name(pr.sem_id),
                              pr.r0, pr.r1, pr.m0, pr.m1, pr.lin_depth, pr.matched_rule,
                              pr.energy_base, pr.energy_indirect, pr.energy_spec, pr.energy_atmo, pr.energy_final,
                              pr.probe_ao, pr.probe_wet);
                ImGui::SetClipboardText(buf);
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("清除", "Clear"))) {
                pbr_probe_clear();
                pbr_deep_pick_clear();
            }
        } else {
            ImGui::TextDisabled("%s", tr("尚未取样", "No sample yet"));
        }

        // Deep Pick Penetration Layer List + Full Bound Texture Table
        ImGui::Separator();
        if (dp.pending) {
            ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.35f, 1.0f), "%s (req #%u)...",
                               tr("Deep Pick: 单帧硬件探测中", "Deep Pick: hardware probing"), dp.request_id);
        }
        if (dp.valid) {
            ImGui::TextColored(ImVec4(0.55f, 0.96f, 0.68f, 1.0f),
                               "%s: %u %s [%s]",
                               tr("Deep Pick 穿透列表", "Deep Pick Layers"), dp.hit_count,
                               tr("层命中", "hits"), dp.status);
            if (dp.hit_count > 0) {
                pui.selected_layer = std::clamp(pui.selected_layer, 0, static_cast<int>(dp.hit_count) - 1);
                for (uint32_t i = 0; i < dp.hit_count; ++i) {
                    const PbrDeepPickDraw& d = dp.hits[i];
                    char row[160];
                    std::snprintf(row, sizeof row, "#%u [%s] draw#%u | fs %.8s (%s %u) | %u tex##dp_%u",
                                  i, deep_pass_kind_label(d.pass_kind), d.draw_index,
                                  d.fs_hash[0] ? d.fs_hash : "-", tr("波及", "uses"), d.fs_frame_uses, d.tex_count, i);
                    if (ImGui::Selectable(row, pui.selected_layer == static_cast<int>(i))) {
                        pui.selected_layer = static_cast<int>(i);
                    }
                }
                const PbrDeepPickDraw& sel = dp.hits[pui.selected_layer];
                ImGui::Separator();
                ImGui::Text("%s #%d [%s] draw#%u | RT %ux%u (ncolor=%u, blend=%d, depth T=%d/W=%d)",
                            tr("选中层", "Layer"), pui.selected_layer, deep_pass_kind_label(sel.pass_kind), sel.draw_index,
                            sel.rt_w, sel.rt_h, sel.ncolor, sel.blend_enabled ? 1 : 0,
                            sel.depth_test ? 1 : 0, sel.depth_write ? 1 : 0);
                ImGui::Text("VS: %s | FS: %s (%s %u draws)",
                            sel.vs_hash[0] ? sel.vs_hash : "-",
                            sel.fs_hash[0] ? sel.fs_hash : "-",
                            tr("本帧共用", "frame uses"), sel.fs_frame_uses);
                if (sel.tex_count == 0) {
                    ImGui::TextDisabled("  %s", tr("(无采样纹理绑定)", "(no sampled textures)"));
                } else {
                    ImGui::TextColored(ImVec4(0.95f, 0.85f, 0.45f, 1.0f), "%s",
                                       tr("提示：法线/Gloss/AO/BC4 蒙版单张品红无明显紫红效果，请优先高亮颜色(Albedo)贴图或使用本地工作台自动联动高亮。",
                                          "Tip: Normal/Gloss/AO/BC4 mask textures won't turn magenta alone; highlight Albedo or use Live Workbench."));
                    for (uint32_t ti = 0; ti < sel.tex_count; ++ti) {
                        const PbrDeepPickTex& t = sel.tex[ti];
                        if (t.is_rt) {
                            ImGui::TextDisabled("  s%ub%u | t%-5u | %ux%u | %-14s | [RT] | %s %u",
                                                t.set, t.binding, t.tex_id, t.width, t.height, t.fmt, tr("波及", "uses"), t.frame_uses);
                        } else {
                            ImGui::PushID(static_cast<int>(ti));
                            if (ImGui::SmallButton(tr("导出PNG", "Export"))) {
                                pbr_request_tex_export(t.tex_id, t.content_hash);
                            }
                            ImGui::SameLine();
                            const bool is_hl = (t.content_hash != 0 && pbr_tex_highlight_hash() == t.content_hash);
                            if (ImGui::SmallButton(is_hl ? tr("取消高亮", "Unhighlight") : tr("高亮", "Highlight"))) {
                                pbr_tex_highlight_set(is_hl ? 0ull : t.content_hash);
                            }
                            ImGui::SameLine();
                            ImGui::Text("s%ub%u | t%-5u | %ux%u | %-12s | %016llx | %s %u",
                                        t.set, t.binding, t.tex_id, t.width, t.height, t.fmt,
                                        static_cast<unsigned long long>(t.content_hash), tr("波及", "uses"), t.frame_uses);
                            ImGui::PopID();
                        }
                    }
                }
                const TexExportStatus exp_st = pbr_tex_export_status();
                if (exp_st.pending) {
                    if (exp_st.queued_remaining > 0) {
                        ImGui::TextColored(ImVec4(0.95f, 0.85f, 0.35f, 1.0f), "%s: t%u ... (%s %u)",
                                           tr("正在导出贴图", "Exporting texture"), exp_st.tex_id,
                                           tr("队列剩余", "queued"), exp_st.queued_remaining);
                    } else {
                        ImGui::TextColored(ImVec4(0.95f, 0.85f, 0.35f, 1.0f), "%s: t%u ...", tr("正在导出贴图", "Exporting texture"), exp_st.tex_id);
                    }
                } else if (exp_st.message[0]) {
                    ImGui::TextColored(exp_st.ok ? ImVec4(0.42f, 0.92f, 0.56f, 1.0f) : ImVec4(1.0f, 0.45f, 0.35f, 1.0f),
                                       "%s: %s%s%s", tr("导出状态", "Export"), exp_st.message,
                                       exp_st.path[0] ? " -> " : "", exp_st.path);
                }
                if (ImGui::Button(tr("复制此层详情", "Copy Layer Info"))) {
                    std::ostringstream oss;
                    oss << "map=" << dp.map_id << "(" << dp.map_name << "/" << dp.map_res << ") weather=" << dp.weather_id
                        << " layer=#" << pui.selected_layer << " [" << deep_pass_kind_label(sel.pass_kind) << "]"
                        << " draw#" << sel.draw_index << " vs=" << sel.vs_hash
                        << " fs=" << sel.fs_hash << " (uses=" << sel.fs_frame_uses << ")"
                        << " rt=" << sel.rt_w << "x" << sel.rt_h << " ncolor=" << static_cast<unsigned>(sel.ncolor)
                        << " blend=" << (sel.blend_enabled ? 1 : 0) << "\n";
                    for (uint32_t ti = 0; ti < sel.tex_count; ++ti) {
                        const PbrDeepPickTex& t = sel.tex[ti];
                        char tbuf[192];
                        std::snprintf(tbuf, sizeof tbuf, "  s%ub%u t%u %ux%u %s hash=%016llx uses=%u%s\n",
                                      t.set, t.binding, t.tex_id, t.width, t.height, t.fmt,
                                      static_cast<unsigned long long>(t.content_hash), t.frame_uses,
                                      t.is_rt ? " [RT]" : "");
                        oss << tbuf;
                    }
                    ImGui::SetClipboardText(oss.str().c_str());
                }
                if (sel.tex_count > 0) {
                    ImGui::SameLine();
                    if (ImGui::Button(tr("一键导出此层PNG", "Export Layer PNGs"))) {
                        auto is_pow2 = [](uint32_t v) { return v >= 16 && (v & (v - 1)) == 0; };
                        uint32_t queued = 0;
                        for (uint32_t ti = 0; ti < sel.tex_count; ++ti) {
                            const PbrDeepPickTex& t = sel.tex[ti];
                            if (t.is_rt) continue;
                            if (!is_pow2(t.width) || !is_pow2(t.height)) continue;
                            pbr_request_tex_export(t.tex_id, t.content_hash);
                            ++queued;
                        }
                        if (queued == 0) {
                            for (uint32_t ti = 0; ti < sel.tex_count; ++ti) {
                                const PbrDeepPickTex& t = sel.tex[ti];
                                if (!t.is_rt) pbr_request_tex_export(t.tex_id, t.content_hash);
                            }
                        }
                    }
                }
            }
        } else if (!dp.pending && dp.status[0]) {
            ImGui::TextColored(ImVec4(1.0f, 0.58f, 0.25f, 1.0f), "Deep Pick %s: %s", tr("状态", "status"), dp.status);
        }

        // §1122 Three-Rate Fullscreen Statistics Probe (on-demand, 0 cost when idle)
        ImGui::Separator();
        {
            const PbrThreeRateResult trr = pbr_three_rate_result();
            if (ImGui::Button(tr("三率全屏统计采样 (Coverage/Util/Visual)", "Sample Three-Rate Fullscreen Stats"))) {
                pbr_three_rate_request("end_ui");
            }
            ImGui::SameLine();
            if (pbr_semantic_id_wanted()) {
                ImGui::TextColored(ImVec4(0.45f, 0.92f, 0.55f, 1.0f), "%s", tr("语义材质 ID: 已启用", "Semantic ID: Active"));
            } else {
                ImGui::TextDisabled("%s", tr("语义材质 ID: 回退模式 ([pbr] semantic_id / 缺 semantic_mat.bin)", "Semantic ID: Fallback ([pbr] semantic_id / no semantic_mat.bin)"));
            }
            if (trr.pending) {
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.30f, 1.0f), "%s...", tr("采样中", "Sampling"));
            } else if (trr.valid) {
                ImGui::TextDisabled("%ux%u | %s: opq=%.1f%% sky=%.1f%% takeover=%.1f%% fg=%.1f%% fwdMod=%.1f%% fwdRT1=%.2f%% cl>8=%.1f%%",
                                    trr.scene_w, trr.scene_h, tr("覆盖", "Cov"),
                                    trr.opaque_pct, trr.sky_pct, trr.takeover_of_opaque_pct,
                                    trr.late_depth_fg_pct, trr.fwd_changed_opaque_pct,
                                    trr.fwd_emissive_added_pct, trr.cluster_gt8_pct);
                ImGui::TextDisabled("%s: M1=%.1f%% (R1wood=%.1f%%) | M3=%.1f%% [skinRGB=%.0f%%] | M4 wet=%.1f%% rock=%.1f%% fol=%.1f%% | Sem=%.1f%% flags=%u trow=%u",
                                    tr("利用", "Util"),
                                    trr.m1_matched_pct, trr.m1_rule1_wood_band_pct,
                                    trr.m3_char_pct, trr.m3_skin_by_rgb_pct,
                                    trr.m4_wet_pct, trr.m4_rock_tri_pct, trr.m4_foliage_pct,
                                    trr.sem_valid_pct, trr.unique_flags, trr.unique_toon_rows);
                ImGui::TextDisabled("%s: dS1=%.1f%% (>15%%:%.1f%%) dS2=%.1f%% dBlm=%.1f%% | RT1[%.4f->%.4f] | SkyDef[%.2f->%.2f] | >2=%.2f%% NaN=%u",
                                    tr("贡献", "Vis"),
                                    trr.s1_rel_delta_pct, trr.s1_gt15_pct,
                                    trr.s2_rel_delta_pct, trr.bloom_rel_delta_pct,
                                    trr.y_s1_rt1_mean, trr.y_live_rt1_mean,
                                    trr.sky_orig_y_mean, trr.sky_scene_y_mean,
                                    trr.overexp_gt2_pct, trr.nan_inf_px);
                // R1 Live Profile Health Check (mirrors tools/pbr/check_world_profile.py)
                {
                    const float y_ratio = (trr.y_orig_mean > 1e-4f) ? (trr.y_s1_mean / trr.y_orig_mean) : 1.0f;
                    const float c2_d = trr.s1_cls_delta_pct[2];
                    int sev = 0;  // 0=GREEN, 1=YELLOW, 2=RED
                    std::string hints;
                    auto add_hint = [&](int lvl, const char* msg) {
                        if (lvl > sev) sev = lvl;
                        if (!hints.empty()) hints += " | ";
                        hints += msg;
                    };
                    if (trr.nan_inf_px > 0u) add_hint(2, tr("存在 NaN/Inf", "NaN/Inf detected"));
                    if (trr.y_orig_mean > 1e-4f) {
                        if (y_ratio < 0.82f) add_hint(2, tr("整体偏暗(Y_ratio<0.82)", "Too dark (Y_ratio<0.82)"));
                        else if (y_ratio > 1.22f) add_hint(2, tr("整体偏亮(Y_ratio>1.22)", "Too bright (Y_ratio>1.22)"));
                        else if (y_ratio < 0.88f || y_ratio > 1.15f) add_hint(1, tr("亮度接近边界", "Y_ratio near edge"));
                    }
                    if (c2_d > 18.0f) add_hint(2, tr("角色偏移>18%", "Char(C2)>18%"));
                    else if (c2_d > 12.0f) add_hint(1, tr("角色偏移>12%", "Char(C2)>12%"));
                    if (trr.overexp_gt2_pct > 8.0f) add_hint(2, tr("过曝>8%", "Overexp>8%"));
                    else if (trr.overexp_gt2_pct > 4.0f) add_hint(1, tr("过曝>4%", "Overexp>4%"));
                    if (trr.y_final_p05 > 0.0f && trr.y_final_p05 < 0.0015f) add_hint(1, tr("暗部P05偏黑", "P05 very dark"));
                    if (trr.s2_near_gt5_pct > 3.5f) add_hint(2, tr("近景发蒙(S2_near>3.5%)", "Near haze>3.5%"));
                    else if (trr.s2_near_gt5_pct > 1.5f) add_hint(1, tr("近景轻雾>1.5%", "Near haze>1.5%"));
                    if (trr.bloom_non_rt1_dy_mean > 0.05f) add_hint(2, tr("非自发光泛糊(提Bloom阈值)", "Non-RT1 bloom>0.05"));
                    else if (trr.bloom_non_rt1_dy_mean > 0.025f) add_hint(1, tr("非自发光轻泛糊", "Non-RT1 bloom>0.025"));

                    const ImVec4 badge_col = (sev == 0) ? ImVec4(0.35f, 0.92f, 0.48f, 1.0f)
                                           : (sev == 1) ? ImVec4(0.96f, 0.80f, 0.25f, 1.0f)
                                                        : ImVec4(0.96f, 0.35f, 0.35f, 1.0f);
                    const char* badge_txt = (sev == 0) ? "[GREEN]" : (sev == 1) ? "[YELLOW]" : "[RED]";
                    ImGui::TextColored(badge_col, "%s %s", badge_txt, tr("R1 体检:", "R1 Check:"));
                    ImGui::SameLine();
                    ImGui::TextDisabled("Y_ratio=%.3f C2=%.1f%% P05/50/95=%.4f/%.3f/%.2f S2(n/f)=%.1f%%/%.1f%% Blm(rt1/non)=%.4f/%.4f",
                                        y_ratio, c2_d, trr.y_final_p05, trr.y_final_p50, trr.y_final_p95,
                                        trr.s2_near_gt5_pct, trr.s2_far_gt5_pct,
                                        trr.bloom_on_rt1_dy_mean, trr.bloom_non_rt1_dy_mean);
                    if (!hints.empty()) {
                        ImGui::TextColored(badge_col, "  -> %s", hints.c_str());
                    }
                }
            }
        }

        // T3 Hash Texture Hot-Replace Control Bar (work/tex_override/[pack/]<16-hex-hash>*.{dds,png})
        ImGui::Separator();
        {
            const TexOverrideStats ost = pbr_tex_override_stats();
            bool ovr_en = pbr_tex_override_enabled();
            if (ImGui::Checkbox(tr("启用贴图热替换 (T3)", "Enable Texture Hot-Replace (T3)"), &ovr_en)) {
                pbr_tex_override_set_enabled(ovr_en);
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("热重载材质", "Hot Reload Textures"))) {
                pbr_tex_override_request_reload();
            }
            ImGui::TextDisabled("%s: %u (DDS:%u PNG:%u %s:%u) | GPU: %u (%.1f MB) | %s: %u  (%s)",
                                tr("已索引", "Indexed"), ost.scanned_files,
                                ost.scanned_dds, ost.scanned_png,
                                tr("包", "Packs"), ost.pack_count,
                                ost.loaded_gpu, static_cast<double>(ost.vram_bytes) / (1024.0 * 1024.0),
                                tr("当前命中", "Active hits"), ost.active_hits,
                                ost.dir[0] ? ost.dir : "work/tex_override");
        }

        // T1.5 Single-Frame Scene Scanner & Instant Full-Group Magenta Highlight
        ImGui::Separator();
        {
            struct HashDictCache {
                bool attempted = false;
                std::unordered_map<uint64_t, std::string> entries;
                std::string loaded_path;

                void load(const char* scan_json_path) {
                    attempted = true;
                    entries.clear();
                    loaded_path.clear();
                    std::vector<std::filesystem::path> cands;
                    if (scan_json_path && scan_json_path[0]) {
                        cands.push_back(std::filesystem::path(scan_json_path).parent_path() / "hash_dict.json");
                    }
                    const std::string save_dir = config_get_str("fs", "save_dir", "");
                    if (!save_dir.empty()) {
                        cands.push_back(std::filesystem::path(save_dir).parent_path() / "scene_scan" / "hash_dict.json");
                    }
                    cands.push_back(std::filesystem::path("work") / "scene_scan" / "hash_dict.json");
                    std::filesystem::path found;
                    std::error_code ec;
                    for (const auto& c : cands) {
                        if (std::filesystem::is_regular_file(c, ec)) { found = c; break; }
                    }
                    if (found.empty()) return;
                    std::ifstream ifs(found, std::ios::binary);
                    if (!ifs) return;
                    std::string buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    size_t pos = buf.find("\"hashes\"");
                    if (pos == std::string::npos) pos = 0;
                    const size_t n = buf.size();
                    auto is_hex16 = [&](size_t q) {
                        if (q + 17 >= n || buf[q + 17] != '"') return false;
                        for (size_t i = 1; i <= 16; ++i) {
                            const unsigned char c = static_cast<unsigned char>(buf[q + i]);
                            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
                        }
                        return true;
                    };
                    while (pos < n) {
                        const size_t q = buf.find('"', pos);
                        if (q == std::string::npos) break;
                        if (is_hex16(q)) {
                            size_t after = q + 18;
                            while (after < n && (buf[after] == ' ' || buf[after] == '\t' || buf[after] == '\r' || buf[after] == '\n')) ++after;
                            if (after < n && buf[after] == ':') {
                                const size_t brace = buf.find('{', after);
                                const size_t end_brace = (brace != std::string::npos) ? buf.find('}', brace) : std::string::npos;
                                if (brace != std::string::npos && end_brace != std::string::npos) {
                                    const size_t nk = buf.find("\"name\"", brace);
                                    if (nk != std::string::npos && nk < end_brace) {
                                        const size_t colon = buf.find(':', nk + 6);
                                        const size_t vq1 = (colon != std::string::npos && colon < end_brace) ? buf.find('"', colon + 1) : std::string::npos;
                                        const size_t vq2 = (vq1 != std::string::npos && vq1 + 1 < end_brace) ? buf.find('"', vq1 + 1) : std::string::npos;
                                        if (vq2 != std::string::npos && vq2 > vq1 + 1) {
                                            char hbuf[17];
                                            std::memcpy(hbuf, buf.data() + q + 1, 16);
                                            hbuf[16] = '\0';
                                            const uint64_t hv = std::strtoull(hbuf, nullptr, 16);
                                            if (hv != 0) {
                                                entries.emplace(hv, buf.substr(vq1 + 1, vq2 - vq1 - 1));
                                            }
                                        }
                                    }
                                    pos = end_brace + 1;
                                    continue;
                                }
                            }
                        }
                        pos = q + 1;
                    }
                    loaded_path = found.string();
                }

                static const char* category_tag(const std::string& raw, bool zh) {
                    std::string u;
                    u.reserve(raw.size());
                    for (unsigned char c : raw) u.push_back(static_cast<char>(std::toupper(c)));
                    auto has = [&](const char* tok) { return u.find(tok) != std::string::npos; };
                    if (has("SMPAC")) return zh ? "[复合PBR] " : "[Packed PBR] ";
                    if (has("BODY")) return zh ? "[巨神兽本体] " : "[Titan Body] ";
                    if (has("LAWN") || has("GRASS") || has("GRDGR")) return zh ? "[草地] " : "[Grass] ";
                    if (has("BARK") || has("TRUNK") || has("TREE")) return zh ? "[树干] " : "[Bark/Trunk] ";
                    if (has("LEAF") || has("FLOWER") || has("PLNT")) return zh ? "[植被] " : "[Foliage] ";
                    if (has("MOSS")) return zh ? "[苔藓] " : "[Moss] ";
                    if (has("ROK") || has("ROCK") || has("CLF") || has("CLIFF") || has("CAVE")) return zh ? "[岩壁] " : "[Rock/Cliff] ";
                    if (has("SOIL") || has("GRDSO") || has("MUD") || has("SAND")) return zh ? "[泥土] " : "[Soil/Mud] ";
                    if (has("GRDVI") || has("VINE")) return zh ? "[藤蔓] " : "[Vine] ";
                    if (has("WAT") || has("PUDDLE") || has("LAKE") || has("FALL") || has("RIVER")) return zh ? "[水面] " : "[Water] ";
                    if (has("CLOUD") || has("SKY") || has("SUN") || has("MOON")) return zh ? "[天空/云海] " : "[Sky/Cloud] ";
                    if (has("WALL") || has("ROOF") || has("FLOOR") || has("BRIDGE") || has("DECK") ||
                        has("WOOD") || has("HOUSE") || has("WINDOW") || has("RUI") || has("BU0")) return zh ? "[建筑/遗迹] " : "[Building/Ruin] ";
                    if (has("META") || has("IRON") || has("BRASS") || has("SHIP") || has("TANK") || has("FENCE")) return zh ? "[金属/船体] " : "[Metal/Ship] ";
                    if (has("PC0") || has("BL0") || has("FACE") || has("HAIR") || has("EYE")) return zh ? "[角色/异刃] " : "[Char/Blade] ";
                    if (has("OB0") || has("OJ")) return zh ? "[场景物件] " : "[Prop] ";
                    if (has("BASE0")) return zh ? "[地形基底] " : "[Terrain Base] ";
                    return "";
                }

                std::string format_name(uint64_t h, bool zh) const {
                    auto it = entries.find(h);
                    if (it == entries.end() || it->second.empty()) return {};
                    const char* tag = category_tag(it->second, zh);
                    return tag[0] ? (std::string(tag) + it->second) : it->second;
                }

                std::string group_primary_label(const SceneScanGroup& g, bool zh) const {
                    std::string fallback;
                    uint32_t best_dim = 0;
                    std::string best;
                    for (uint32_t i = 0; i < g.tex_count; ++i) {
                        auto it = entries.find(g.tex[i].content_hash);
                        if (it == entries.end() || it->second.empty()) continue;
                        if (fallback.empty()) fallback = it->second;
                        const bool is_pack = (it->second.find("smpac") != std::string::npos || it->second.find("SMPAC") != std::string::npos);
                        const uint32_t dim = std::max(g.tex[i].width, g.tex[i].height);
                        if (!is_pack && dim >= best_dim) {
                            best_dim = dim;
                            best = it->second;
                        }
                    }
                    const std::string& pick = !best.empty() ? best : fallback;
                    if (pick.empty()) return {};
                    const char* tag = category_tag(pick, zh);
                    return tag[0] ? (std::string(tag) + pick) : pick;
                }
            };
            static HashDictCache s_hdict;
            static int s_scan_sel = 0;
            static bool s_auto_hl_group = true;
            const SceneScanResult ss = pbr_scene_scan_result();
            if (!s_hdict.attempted && (ss.valid || ss.json_path[0])) {
                s_hdict.load(ss.json_path);
            }
            if (ImGui::Button(tr("扫描当前场景 (T1.5)", "Scan Scene (T1.5)"))) {
                pbr_scene_scan_request();
                s_scan_sel = 0;
            }
            ImGui::SameLine();
            if (ImGui::SmallButton(tr("重载字典", "Reload Dict"))) {
                s_hdict.load(ss.json_path);
            }
            const TexHighlightState hl = pbr_tex_highlight_state();
            if (hl.active) {
                ImGui::SameLine();
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.88f, 0.08f, 0.78f, 0.95f));
                if (ImGui::Button(tr("关闭品红高亮", "Clear Magenta HL"))) {
                    pbr_tex_highlight_clear();
                }
                ImGui::PopStyleColor();
            }
            if (!s_hdict.entries.empty()) {
                ImGui::TextDisabled("%s: %zu %s", tr("离线资产字典", "Hash Dict"), s_hdict.entries.size(), tr("条", "entries"));
            }
            if (ss.pending) {
                ImGui::TextColored(ImVec4(0.95f, 0.85f, 0.35f, 1.0f), "%s", tr("正在抓拍单帧场景资产...", "Scanning single frame..."));
            } else if (ss.valid && ss.group_count > 0) {
                ImGui::TextColored(ImVec4(0.45f, 0.92f, 0.60f, 1.0f), "%s: %s (%s) | %u %s / %u draws",
                                   tr("场景扫描", "Scene Scan"),
                                   ss.map_name[0] ? ss.map_name : ss.map_res, ss.map_res,
                                   ss.total_groups, tr("组", "groups"), ss.total_draws);
                if (ss.json_path[0]) {
                    ImGui::TextDisabled("JSON: %s", ss.json_path);
                }
                ImGui::Checkbox(tr("点击组时整组即时变品红", "Auto Magenta Highlight on Group Click"), &s_auto_hl_group);
                auto hl_group_now = [](const SceneScanGroup& g) {
                    uint64_t hs[PbrDeepPickDraw::kMaxTex] = {};
                    uint32_t hn = 0;
                    for (uint32_t i = 0; i < g.tex_count && i < PbrDeepPickDraw::kMaxTex; ++i) {
                        if (g.tex[i].content_hash != 0) hs[hn++] = g.tex[i].content_hash;
                    }
                    pbr_tex_highlight_set_group(g.fs_hash, hs, hn);
                };
                const bool zh = lang_zh();
                if (s_scan_sel >= static_cast<int>(ss.group_count)) s_scan_sel = 0;
                if (ImGui::BeginChild("##scene_scan_list", ImVec2(0.0f, 165.0f), ImGuiChildFlags_Borders)) {
                    for (uint32_t gi = 0; gi < ss.group_count; ++gi) {
                        const SceneScanGroup& g = ss.groups[gi];
                        const std::string glabel = s_hdict.group_primary_label(g, zh);
                        char row[256];
                        if (!glabel.empty()) {
                            std::snprintf(row, sizeof row, "#%u [%s] %s | %ud %ut##ss_%u",
                                          gi + 1, deep_pass_kind_label(g.pass_kind), glabel.c_str(), g.draw_count, g.tex_count, gi);
                        } else {
                            std::snprintf(row, sizeof row, "#%u [%s] fs %.8s | %u draws | %u tex##ss_%u",
                                          gi + 1, deep_pass_kind_label(g.pass_kind), g.fs_hash, g.draw_count, g.tex_count, gi);
                        }
                        if (ImGui::Selectable(row, s_scan_sel == static_cast<int>(gi))) {
                            s_scan_sel = static_cast<int>(gi);
                            if (s_auto_hl_group || (hl.active && hl.fs_hash[0] != '\0')) {
                                hl_group_now(g);
                            }
                        }
                    }
                }
                ImGui::EndChild();
                const SceneScanGroup& sg = ss.groups[s_scan_sel];
                ImGui::Text("FS: %s | %u draws | %u tex", sg.fs_hash, sg.draw_count, sg.tex_count);
                const bool is_grp_hl = hl.active && hl.fs_hash[0] != '\0' && std::strcmp(hl.fs_hash, sg.fs_hash) == 0;
                ImGui::PushStyleColor(ImGuiCol_Button, is_grp_hl ? ImVec4(0.88f, 0.08f, 0.78f, 0.95f) : ImVec4(0.45f, 0.14f, 0.42f, 0.85f));
                if (ImGui::SmallButton(is_grp_hl ? tr("取消整组品红", "Off Group HL") : tr("整组变品红", "Highlight Group"))) {
                    if (is_grp_hl) pbr_tex_highlight_clear();
                    else hl_group_now(sg);
                }
                ImGui::PopStyleColor();
                ImGui::SameLine();
                if (ImGui::SmallButton(tr("一键导出此组PNG", "Export Group PNGs"))) {
                    for (uint32_t ti = 0; ti < sg.tex_count; ++ti) {
                        pbr_request_tex_export(sg.tex[ti].tex_id, sg.tex[ti].content_hash);
                    }
                }
                ImGui::TextDisabled("%s", tr("注：单张高亮法线/标量/BC4蒙版不会呈紫红色，属正常现象；整组高亮或高亮 Albedo 可见明显品红。",
                                             "Note: Highlighting Normal/Scalar/BC4 alone will not show magenta; use Group HL or Albedo."));
                const uint64_t hl_single = pbr_tex_highlight_hash();
                for (uint32_t ti = 0; ti < sg.tex_count; ++ti) {
                    const PbrDeepPickTex& t = sg.tex[ti];
                    ImGui::PushID(1000 + static_cast<int>(ti));
                    const bool is_hl = (t.content_hash != 0 && hl_single == t.content_hash);
                    if (ImGui::SmallButton(is_hl ? tr("取消", "Off") : tr("单张品红", "HL"))) {
                        pbr_tex_highlight_set(is_hl ? 0ull : t.content_hash);
                    }
                    ImGui::SameLine();
                    if (ImGui::SmallButton(tr("导出", "Exp"))) {
                        pbr_request_tex_export(t.tex_id, t.content_hash);
                    }
                    ImGui::SameLine();
                    const std::string tlabel = s_hdict.format_name(t.content_hash, zh);
                    if (!tlabel.empty()) {
                        ImGui::Text("s%ub%u | %ux%u | %016llx | %s (%s %u)",
                                    t.set, t.binding, t.width, t.height,
                                    static_cast<unsigned long long>(t.content_hash),
                                    tlabel.c_str(), tr("波及", "uses"), t.frame_uses);
                    } else {
                        ImGui::Text("s%ub%u | %ux%u | %016llx | %s %u",
                                    t.set, t.binding, t.width, t.height,
                                    static_cast<unsigned long long>(t.content_hash),
                                    tr("波及", "uses"), t.frame_uses);
                    }
                    ImGui::PopID();
                }
            }
        }

        // Visual Multi-Pin Sampling Board
        if (!pui.pins.empty()) {
            ImGui::Separator();
            ImGui::Text("%s: %zu / 16", tr("多点采样板 (已保存)", "Pinned Samples"), pui.pins.size());
            for (int pi = 0; pi < static_cast<int>(pui.pins.size()); ++pi) {
                const SavedProbeEntry& pe = pui.pins[pi];
                char line[192];
                const char* mlabel = pe.probe.map_name[0] ? pe.probe.map_name : (pe.probe.map_res[0] ? pe.probe.map_res : "#");
                std::snprintf(line, sizeof line, "#%u %s | B=%u mat=%u r0=%.2f | %s##pin_%d",
                              pe.id, mlabel, pe.probe.etc_b, pe.probe.mat_id, pe.probe.r0,
                              pe.has_deep ? pe.selected_draw.fs_hash : "GBuf-only", pi);
                if (ImGui::Selectable(line, pui.selected_pin == pi)) {
                    pui.selected_pin = pi;
                }
            }
            if (pui.selected_pin >= 0 && pui.selected_pin < static_cast<int>(pui.pins.size())) {
                const SavedProbeEntry& selp = pui.pins[pui.selected_pin];
                ImGui::TextDisabled("  #%u: (%u,%u) flags=0x%02X B=%u r0=%.3f m0=%.3f Y=%.3f%s",
                                    selp.id, selp.probe.scene_x, selp.probe.scene_y, selp.probe.flags, selp.probe.etc_b,
                                    selp.probe.r0, selp.probe.m0, selp.probe.energy_final,
                                    selp.has_deep ? " [+Deep]" : "");
            }
            if (ImGui::Button(tr("复制全部 JSON", "Copy All JSON"))) {
                const std::string js = format_probe_notes_json(pui.pins);
                ImGui::SetClipboardText(js.c_str());
                std::snprintf(pui.export_status, sizeof pui.export_status, "%s (%zu)", tr("已复制 JSON 到剪贴板", "Copied JSON"), pui.pins.size());
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("导出 work/probe_notes.json", "Export probe_notes.json"))) {
                std::error_code ec;
                std::filesystem::create_directories("work", ec);
                std::ofstream ofs("work/probe_notes.json", std::ios::binary | std::ios::trunc);
                if (ofs) {
                    const std::string js = format_probe_notes_json(pui.pins);
                    ofs.write(js.data(), static_cast<std::streamsize>(js.size()));
                    std::snprintf(pui.export_status, sizeof pui.export_status, "%s (%zu)", tr("已写入 work/probe_notes.json", "Saved work/probe_notes.json"), pui.pins.size());
                } else {
                    std::snprintf(pui.export_status, sizeof pui.export_status, "%s", tr("写入失败", "Write failed"));
                }
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("清空采样板", "Clear Pins"))) {
                pui.pins.clear();
                pui.selected_pin = -1;
                pui.export_status[0] = '\0';
            }
            if (pui.export_status[0]) {
                ImGui::TextDisabled("%s", pui.export_status);
            }
        }
    }
    ue_card_end();

    grid.end();
}

}  // namespace

void pbr_overlay_tick_hotreload() {
    static thread_local std::chrono::steady_clock::time_point t_last_poll{};
    const auto now = std::chrono::steady_clock::now();
    const int64_t interval_ms = pbr_lighting_enabled() ? 500 : 5000;
    if (t_last_poll.time_since_epoch().count() != 0 &&
        std::chrono::duration_cast<std::chrono::milliseconds>(now - t_last_poll).count() < interval_ms) {
        return;
    }
    t_last_poll = now;
    PresetState& ps = pst();
    {
        std::lock_guard<std::mutex> lk(ps.mu);
        if (ps.last_poll.time_since_epoch().count() != 0 &&
            std::chrono::duration_cast<std::chrono::milliseconds>(now - ps.last_poll).count() < interval_ms) {
            return;
        }
        ps.last_poll = now;
    }

    const std::filesystem::path p = active_preset_path();
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return;
    const auto mt = std::filesystem::last_write_time(p, ec);
    if (ec) return;

    bool should_load = false;
    {
        std::lock_guard<std::mutex> lk(ps.mu);
        if (!ps.have_mtime || mt != ps.last_mtime) {
            ps.last_mtime = mt;
            ps.have_mtime = true;
            should_load = true;
        }
    }
    if (!should_load) return;

    PbrLookDevLive cur = pbr_lookdev_live();
    const auto before = cur;
    if (read_preset_file(p, cur)) {
        set_pbr_lookdev_live(cur, &before);
        NXLOG_I(kTag, "hot-reloaded LookDev preset from %s", p.string().c_str());
    }
}

void pbr_overlay_draw(bool* open, uint32_t viewport_w, uint32_t viewport_h, float fps) {
    if (open && !*open) return;

    const float s = ui_scale();
    const float W = static_cast<float>(std::max(1u, viewport_w));
    const float H = static_cast<float>(std::max(1u, viewport_h));
    const float win_w = std::clamp(W * 0.28f, 440.0f * s, 540.0f * s);
    const float win_h = std::min(H - 48.0f * s, 840.0f * s);

    ImGui::SetNextWindowPos(ImVec2(W - win_w - 16.0f * s, 24.0f * s), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(win_w, win_h), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSizeConstraints(ImVec2(340.0f * s, 280.0f * s), ImVec2(980.0f * s, H - 24.0f * s));

    PresetState& ps = pst();
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 9.0f * s);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(11.0f * s, 9.0f * s));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(6.0f * s, 5.0f * s));
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(6.0f * s, 3.0f * s));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.030f, 0.048f, 0.080f, ps.bg_alpha));
    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.34f, 0.78f, 0.98f, 0.42f));
    ImGui::PushStyleColor(ImGuiCol_TitleBg, ImVec4(0.045f, 0.075f, 0.125f, std::min(0.95f, ps.bg_alpha + 0.15f)));
    ImGui::PushStyleColor(ImGuiCol_TitleBgActive, ImVec4(0.055f, 0.105f, 0.175f, std::min(0.96f, ps.bg_alpha + 0.18f)));
    ImGui::PushStyleColor(ImGuiCol_Tab, ImVec4(0.07f, 0.13f, 0.21f, 0.72f));
    ImGui::PushStyleColor(ImGuiCol_TabHovered, ImVec4(0.16f, 0.34f, 0.50f, 0.88f));
    ImGui::PushStyleColor(ImGuiCol_TabSelected, ImVec4(0.18f, 0.42f, 0.62f, 0.94f));
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.12f, 0.21f, 0.32f, 0.78f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.20f, 0.40f, 0.58f, 0.90f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.26f, 0.54f, 0.76f, 0.95f));
    ImGui::PushStyleColor(ImGuiCol_CheckMark, ImVec4(0.35f, 0.85f, 1.0f, 1.0f));

    bool keep_open = open ? *open : true;
    const ImGuiWindowFlags wflags = ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoCollapse;
    if (ImGui::Begin(tr("画面增强与实时调光  [End]###pbr_tuner_overlay", "Graphics Tuner  [End]###pbr_tuner_overlay"), &keep_open, wflags)) {
        EnhancementToggles et = enhancement_toggles();
        bool et_chg = false;
        PbrLookDevLive look = pbr_lookdev_live();
        WorldOverrideLive world = world_override_live();
        const auto before_look = look;
        const auto before_world = world;
        const WorldTuning tuning_before = world_tuning();
        PbrDebugLive dbg = pbr_debug_live();
        PbrGen2MaterialLive mat = pbr_gen2_material_live();
        PbrGen2LightingLive g2lt = pbr_gen2_lighting_live();
        PbrGen2CharacterLive g2ch = pbr_gen2_character_live();
        PbrGen2WorldLive g2wd = pbr_gen2_world_live();
        const PbrDiagSnapshot diag = pbr_diag_snapshot();
        bool look_chg = false;
        bool world_chg = false;
        bool dbg_chg = false;
        bool mat_chg = false;
        bool g2lt_chg = false;
        bool g2ch_chg = false;
        bool g2wd_chg = false;

        // Compact top bar line 1: runtime status + EN/中文 toggle + panel alpha
        const bool any_active = et.master && (et.lighting || et.lod || et.shadows);
        const char* cam_name = diag.cam_source == 2 ? "GfInfo" : diag.cam_source == 1 ? "UBO" : "Fallback";
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(any_active ? ImVec4(0.35f, 0.92f, 0.75f, 1.0f) : ImVec4(0.65f, 0.68f, 0.74f, 1.0f),
                           "%s", any_active ? tr("● 运行", "● Active") : tr("○ 原版", "○ Stock"));
        ImGui::SameLine();
        ImGui::TextDisabled("| %ux%u | %.0ffps | %s",
                            diag.scene_w ? diag.scene_w : viewport_w,
                            diag.scene_h ? diag.scene_h : viewport_h,
                            fps, cam_name);
        {
            const float lang_w = 72.0f * s;
            const float aw = 78.0f * s;
            const float gap = 6.0f * s;
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - (lang_w + gap + aw)));
            if (ImGui::Button(lang_zh() ? "EN / 中文##pbr_lang" : "中文 / EN##pbr_lang", ImVec2(lang_w, 0.0f))) {
                g_lang_zh.store(!lang_zh(), std::memory_order_relaxed);
            }
            ImGui::SameLine(0.0f, gap);
            ImGui::SetNextItemWidth(aw);
            ImGui::SliderFloat("##bg_a", &ps.bg_alpha, 0.25f, 0.95f, tr("透明 %.2f", "Alpha %.2f"), ImGuiSliderFlags_AlwaysClamp);
        }

        // Compact top bar line 2: Layer 1 Master switch + Layer 2 Category switches (synced with F1)
        bool master_ui = et.master;
        if (ue_toggle("m_enable", tr("图形增强总开关 (PBR + LOD + 阴影)", "Graphics Enhancements Master (PBR + LOD + Shadows)"), &master_ui)) {
            et.master = master_ui;
            if (et.master && !et.lighting && !et.lod && !et.shadows) {
                et.lighting = et.lod = et.shadows = true;
            }
            et_chg = true;
        }
        {
            bool eff_l = et.master && et.lighting;
            bool eff_d = et.master && et.lod;
            bool eff_s = et.master && et.shadows;
            if (ImGui::Checkbox(tr("PBR 光照##cat_pbr", "PBR Lighting##cat_pbr"), &eff_l)) {
                if (eff_l && !et.master) { et.master = true; et.lighting = true; et.lod = false; et.shadows = false; }
                else { et.lighting = eff_l; if (!et.lighting && !et.lod && !et.shadows) et.master = false; }
                et_chg = true;
            }
            ImGui::SameLine();
            if (ImGui::Checkbox(tr("世界 LOD##cat_lod", "World LOD##cat_lod"), &eff_d)) {
                if (eff_d && !et.master) { et.master = true; et.lighting = false; et.lod = true; et.shadows = false; }
                else { et.lod = eff_d; if (!et.lighting && !et.lod && !et.shadows) et.master = false; }
                et_chg = true;
            }
            ImGui::SameLine();
            if (ImGui::Checkbox(tr("阴影增强##cat_shw", "Shadows##cat_shw"), &eff_s)) {
                if (eff_s && !et.master) { et.master = true; et.lighting = false; et.lod = false; et.shadows = true; }
                else { et.shadows = eff_s; if (!et.lighting && !et.lod && !et.shadows) et.master = false; }
                et_chg = true;
            }
        }
        {
            const float avail = ImGui::GetContentRegionAvail().x;
            const float bw = 64.0f * s;
            if (ImGui::Button(tr("原版 0%", "Stock 0%"), ImVec2(bw, 0))) { dbg.split_x = 0.0f; dbg_chg = true; }
            ImGui::SameLine();
            if (ImGui::Button(tr("对半 50%", "Split 50%"), ImVec2(bw, 0))) { dbg.split_x = 0.5f; dbg_chg = true; }
            ImGui::SameLine();
            if (ImGui::Button(tr("增强 100%", "PBR 100%"), ImVec2(bw, 0))) { dbg.split_x = 1.0f; dbg_chg = true; }
            ImGui::SameLine();
            const float sl_w = std::max(60.0f * s, avail - bw * 3.0f - 18.0f * s);
            ImGui::SetNextItemWidth(sl_w);
            if (ImGui::SliderFloat("##split_top", &dbg.split_x, 0.0f, 1.0f, "A/B %.2f", ImGuiSliderFlags_AlwaysClamp)) {
                dbg_chg = true;
            }
        }

        ImGui::Spacing();
        const float footer_h = ImGui::GetFrameHeightWithSpacing() + 4.0f * s;
        if (ImGui::BeginTabBar("##end_tabs", ImGuiTabBarFlags_None)) {
            auto tab_body = [&](const char* id, auto&& fn) {
                if (ImGui::BeginChild(id, ImVec2(0.0f, -footer_h), ImGuiChildFlags_None)) {
                    fn();
                }
                ImGui::EndChild();
                ImGui::EndTabItem();
            };

            if (ImGui::BeginTabItem(tr("概览与预设###tab_ov", "Overview & Presets###tab_ov"))) {
                tab_body("##pane_ov", [&] { draw_tab_overview(look, look_chg, mat, mat_chg, g2lt, g2lt_chg, g2ch, g2ch_chg, g2wd, g2wd_chg, ps, s, ps.bg_alpha); });
            }
            if (ImGui::BeginTabItem(tr("光影与大气###tab_lt", "Lighting & Atmo###tab_lt"))) {
                tab_body("##pane_lt", [&] { draw_tab_lighting(look, look_chg, g2lt, g2lt_chg, g2wd, g2wd_chg, s, ps.bg_alpha); });
            }
            if (ImGui::BeginTabItem(tr("角色与二次元###tab_ch", "Characters & Toon###tab_ch"))) {
                tab_body("##pane_ch", [&] { draw_tab_character(look, look_chg, g2ch, g2ch_chg, s, ps.bg_alpha); });
            }
            if (ImGui::BeginTabItem(tr("世界与阴影###tab_wd", "World & Shadows###tab_wd"))) {
                tab_body("##pane_wd", [&] { draw_tab_world(et, et_chg, et.master && et.lighting, world, world_chg, mat, mat_chg, s, ps.bg_alpha); });
            }
            if (ImGui::BeginTabItem(tr("诊断与实验###tab_db", "Diagnostics & Lab###tab_db"))) {
                tab_body("##pane_db", [&] { draw_tab_debug(dbg, dbg_chg, mat, mat_chg, diag, look, s, ps.bg_alpha); });
            }
            ImGui::EndTabBar();
        }

        ImGui::Separator();
        ImGui::TextDisabled("%s", tr("拖拽加宽自动双列 · 右键滑块重置 · Ctrl+点击输数字 · End 收起",
                                     "Drag wider for 2-col · Right-click slider to reset · Ctrl+Click to type · End to close"));

        if (look_chg) {
            look.enabled = before_look.enabled;  // PBR lighting enable is owned by EnhancementToggles
            set_pbr_lookdev_live(clamped_lookdev(look), &before_look);
        }
        if (world_chg) set_world_override_live(clamped_world(world), &before_world);
        if (et_chg) set_enhancement_toggles(et, true, nullptr);
        if (dbg_chg) set_pbr_debug_live(clamped_debug(dbg));
        if (mat_chg) set_pbr_gen2_material_live(mat);
        if (g2lt_chg) set_pbr_gen2_lighting_live(g2lt);
        if (g2ch_chg) set_pbr_gen2_character_live(g2ch);
        if (g2wd_chg) set_pbr_gen2_world_live(g2wd);

        // The settings F1 also shows are saved once the slider is released. A failed save stays on screen until a retry
        // or the next change saves them.
        static bool s_save_due = false;
        static std::string s_save_err;
        const WorldTuning now = world_tuning();
        if (world_chg && (now.grass != tuning_before.grass ||
                          now.shadow != tuning_before.shadow ||
                          now.shadow_res != tuning_before.shadow_res)) {
            s_save_due = true;
        }
        if (!s_save_err.empty()) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(ImVec4(1.0f, 0.45f, 0.40f, 1.0f), "%s%s",
                               tr("无法保存世界设置：", "Could not save the World settings: "), s_save_err.c_str());
            ImGui::PopTextWrapPos();
            if (ImGui::Button(tr("重试保存", "Retry save"))) s_save_due = true;
        }
        if (s_save_due && !ImGui::IsAnyItemActive()) {
            s_save_due = false;
            std::string err;
            if (set_world_tuning(now, &err)) {
                s_save_err.clear();
            } else {
                s_save_err = err.empty() ? "unknown error" : err;
                NXLOG_W(kTag, "World settings not saved: %s", s_save_err.c_str());
            }
        }
    }
    ImGui::End();

    // Handle click-to-pick outside the End panel when the read-only probe is armed.
    {
        ProbeUiState& pui = probe_ui();
        if (!keep_open) {
            pui.armed = false;
            pui.pending_dblclick_hl = false;
        } else {
            const ImGuiIO& io = ImGui::GetIO();
            auto apply_first_layer_hl = [](const PbrDeepPickResult& dp_res) -> bool {
                if (!dp_res.valid || dp_res.hit_count == 0) return false;
                for (uint32_t li = 0; li < dp_res.hit_count; ++li) {
                    const PbrDeepPickDraw& d = dp_res.hits[li];
                    uint64_t hs[PbrDeepPickDraw::kMaxTex] = {};
                    uint32_t hn = 0;
                    for (uint32_t ti = 0; ti < d.tex_count && ti < PbrDeepPickDraw::kMaxTex; ++ti) {
                        if (!d.tex[ti].is_rt && d.tex[ti].content_hash != 0) {
                            hs[hn++] = d.tex[ti].content_hash;
                        }
                    }
                    if (hn > 0) {
                        pbr_tex_highlight_set_group(nullptr, hs, hn);
                        return true;
                    }
                }
                return false;
            };

            if (pui.pending_dblclick_hl) {
                const PbrDeepPickResult dp_now = pbr_deep_pick_result();
                if (!dp_now.pending && dp_now.valid && dp_now.hit_count > 0) {
                    apply_first_layer_hl(dp_now);
                    pui.pending_dblclick_hl = false;
                }
            }

            if (pui.armed && !io.WantCaptureMouse) {
                const bool is_dbl = ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);
                const bool is_clk = ImGui::IsMouseClicked(ImGuiMouseButton_Left);
                if (is_dbl) {
                    if (pbr_tex_highlight_state().active) {
                        pbr_tex_highlight_clear();
                        pui.pending_dblclick_hl = false;
                    } else {
                        const PbrDeepPickResult dp_now = pbr_deep_pick_result();
                        if (!dp_now.pending && dp_now.valid && dp_now.hit_count > 0) {
                            apply_first_layer_hl(dp_now);
                            pui.pending_dblclick_hl = false;
                        } else {
                            pui.pending_dblclick_hl = true;
                        }
                    }
                } else if (is_clk) {
                    const float dw = io.DisplaySize.x > 0.0f ? io.DisplaySize.x : static_cast<float>(viewport_w);
                    const float dh = io.DisplaySize.y > 0.0f ? io.DisplaySize.y : static_cast<float>(viewport_h);
                    if (dw > 1.0f && dh > 1.0f) {
                        const float qx = io.MousePos.x / dw;
                        const float qy = io.MousePos.y / dh;
                        if (qx >= 0.0f && qx < 1.0f && qy >= 0.0f && qy < 1.0f) {
                            pbr_probe_request(qx, qy);
                            if (pui.auto_deep_pick) {
                                pbr_deep_pick_request(qx, qy);
                            }
                        }
                    }
                }
            }
            const PbrProbeResult pr = pbr_probe_result();
            if (pr.valid || pr.pending) {
                const float dw = io.DisplaySize.x > 0.0f ? io.DisplaySize.x : static_cast<float>(viewport_w);
                const float dh = io.DisplaySize.y > 0.0f ? io.DisplaySize.y : static_cast<float>(viewport_h);
                const ImVec2 pt(pr.qx * dw, pr.qy * dh);
                ImDrawList* bg = ImGui::GetBackgroundDrawList();
                const ImU32 col = pr.pending ? IM_COL32(255, 220, 80, 220) : IM_COL32(80, 240, 255, 235);
                const ImU32 out = IM_COL32(0, 0, 0, 200);
                bg->AddCircle(pt, 7.0f * s, out, 16, 2.5f);
                bg->AddCircle(pt, 7.0f * s, col, 16, 1.5f);
                bg->AddLine(ImVec2(pt.x - 11.0f * s, pt.y), ImVec2(pt.x + 11.0f * s, pt.y), out, 2.5f);
                bg->AddLine(ImVec2(pt.x, pt.y - 11.0f * s), ImVec2(pt.x, pt.y + 11.0f * s), out, 2.5f);
                bg->AddLine(ImVec2(pt.x - 11.0f * s, pt.y), ImVec2(pt.x + 11.0f * s, pt.y), col, 1.2f);
                bg->AddLine(ImVec2(pt.x, pt.y - 11.0f * s), ImVec2(pt.x, pt.y + 11.0f * s), col, 1.2f);
            }
        }
    }

    ImGui::PopStyleColor(11);
    ImGui::PopStyleVar(4);

    if (open) *open = keep_open;
}

namespace {

struct DiagPackStep {
    const char* filename;
    int view;
    float split_x;
};

constexpr DiagPackStep kDiagPackSteps[] = {
    {"00_vanilla.png", 0, 0.0f},
    {"01_final.png", 0, 1.0f},
    {"02_albedo.png", 1, 1.0f},
    {"03_normal.png", 2, 1.0f},
    {"04_roughness.png", 3, 1.0f},
    {"05_metalness.png", 4, 1.0f},
    {"06_matid.png", 5, 1.0f},
    {"07_gtao.png", 6, 1.0f},
    {"08_contact_shadow.png", 7, 1.0f},
    {"09_linear_depth.png", 8, 1.0f},
    {"10_ssgi.png", 9, 1.0f},
    {"11_ssr.png", 10, 1.0f},
    {"12_sky_ibl.png", 11, 1.0f},
    {"13_atmo.png", 12, 1.0f},
    {"14_clay.png", 13, 1.0f},
    {"15_lights.png", 14, 1.0f},
    {"16_shadow_mask.png", 15, 1.0f},
    {"17_ptlight_pbr.png", 16, 1.0f},
    {"18_csm_align.png", 17, 1.0f},
    {"19_volumetric.png", 18, 1.0f},
};

struct DiagPackState {
    std::mutex mu;
    bool pending_start = false;
    bool active = false;
    bool armed = false;
    int step = 0;
    std::filesystem::path out_dir;
    bool saved_enabled = true;
    PbrDebugLive saved_dbg{};
    std::string last_done_dir;
};

DiagPackState& dp_state() {
    static DiagPackState s;
    return s;
}

std::string json_escape_str(const char* raw) {
    if (!raw) return "";
    std::string out;
    for (const char* p = raw; *p; ++p) {
        const unsigned char ch = static_cast<unsigned char>(*p);
        if (ch == '"' || ch == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(ch));
        } else if (ch >= 0x20 && ch < 0x7f) {
            out.push_back(static_cast<char>(ch));
        }
    }
    return out;
}

void write_diag_pack_meta(const std::filesystem::path& dir, const char* ts_str,
                          const PbrLookDevLive& cfg, const WorldOverrideLive& wcfg,
                          const PbrDebugLive& dbg, const PbrLightSnapshot& ls,
                          const PbrDiagSnapshot& diag) {
    const std::filesystem::path p = dir / "meta.json";
    FILE* f = std::fopen(p.string().c_str(), "w");
    if (!f) return;
    const uint32_t n_pts = (std::min)(ls.point_light_count, PbrLightSnapshot::kMaxPointLights);
    std::fprintf(f,
        "{\n"
        "  \"timestamp\": \"%s\",\n"
        "  \"lookdev\": {\n"
        "    \"enabled\": %s,\n"
        "    \"relink_mode\": %s,\n"
        "    \"relink_char_light_couple\": %.3f,\n"
        "    \"toon_protection\": %.3f,\n"
        "    \"char_shadow_weight\": %.3f,\n"
        "    \"char_armor_spec\": %.3f,\n"
        "    \"gtao_strength\": %.3f,\n"
        "    \"contact_shadows_full_res\": %s,\n"
        "    \"contact_shadows_strength\": %.3f,\n"
        "    \"ssgi_strength\": %.3f,\n"
        "    \"ssr_strength\": %.3f,\n"
        "    \"ibl_strength\": %.3f,\n"
        "    \"skylight_strength\": %.3f,\n"
        "    \"shadow_contrast\": %.3f,\n"
        "    \"point_light_pbr_strength\": %.3f,\n"
        "    \"moon_enable\": %s,\n"
        "    \"moon_strength\": %.3f,\n"
        "    \"world_detail_enable\": %s,\n"
        "    \"temporal_motion_vectors\": %s,\n"
        "    \"macro_variation\": %.3f,\n"
        "    \"micro_normal_strength\": %.3f,\n"
        "    \"delight_strength\": %.3f,\n"
        "    \"ssgi_emissive_boost\": %.3f,\n"
        "    \"atmo_height_fog\": %.3f,\n"
        "    \"crystal_refract_strength\": %.3f,\n"
        "    \"volumetric_enable\": %s,\n"
        "    \"volumetric_strength\": %.3f,\n"
        "    \"volumetric_density\": %.3f,\n"
        "    \"volumetric_anisotropy\": %.3f,\n"
        "    \"volumetric_pt_boost\": %.3f,\n"
        "    \"volumetric_height_falloff\": %.4f,\n"
        "    \"toon_grad_enable\": %s,\n"
        "    \"toon_grad_strength\": %.3f,\n"
        "    \"toon_grad_dlc\": %s,\n"
        "    \"eye_enable\": %s,\n"
        "    \"eye_strength\": %.3f\n"
        "  },\n"
        "  \"world_override\": {\n"
        "    \"lod_enable\": %s,\n"
        "    \"grass_dist_scale\": %.2f,\n"
        "    \"world_lod_scale\": %.2f,\n"
        "    \"csm_enable\": %s,\n"
        "    \"csm_d32_depth\": %s,\n"
        "    \"shadow_soft_filter\": %s,\n"
        "    \"shadow_soft_radius\": %.2f,\n"
        "    \"shadow_pcss_enable\": %s,\n"
        "    \"shadow_pcss_light_size\": %.2f,\n"
        "    \"shadow_csm_blend\": %.2f,\n"
        "    \"shadow_far_fade\": %.2f,\n"
        "    \"csm_res_scale\": %.2f,\n"
        "    \"csm_char_dist\": %.1f,\n"
        "    \"csm_true_sun_angle\": %s,\n"
        "    \"csm_min_sun_pitch\": %.1f,\n"
        "    \"sun_smooth_time\": %.2f,\n"
        "    \"cloud_shadow_override\": %s,\n"
        "    \"cloud_shadow_speed\": %.2f,\n"
        "    \"cloud_shadow_strength\": %.2f,\n"
        "    \"cloud_shadow_scale\": %.2f\n"
        "  },\n"
        "  \"debug\": {\n"
        "    \"debug_view\": %d,\n"
        "    \"split_x\": %.3f,\n"
        "    \"sim_sun_arc\": %s,\n"
        "    \"sim_sun_azim_offset\": %.1f,\n"
        "    \"toon_grad_albedo\": %s,\n"
        "    \"toon_grad_day_override\": %.3f\n"
        "  },\n"
        "  \"light_snapshot\": {\n"
        "    \"valid\": %s,\n"
        "    \"sun_active\": %s,\n"
        "    \"sun_weight\": %.3f,\n"
        "    \"has_time_of_day\": %s,\n"
        "    \"time_of_day\": %.4f,\n"
        "    \"sun_simulated\": %s,\n"
        "    \"sun_dir_ws\": [%.4f, %.4f, %.4f],\n"
        "    \"sun_color\": [%.3f, %.3f, %.3f],\n"
        "    \"sun_intensity\": %.3f,\n"
        "    \"ambient_color\": [%.3f, %.3f, %.3f],\n"
        "    \"char_dir_ws\": [%.4f, %.4f, %.4f],\n"
        "    \"has_secondary_dir\": %s,\n"
        "    \"sec_dir_ws\": [%.4f, %.4f, %.4f],\n"
        "    \"sec_color\": [%.3f, %.3f, %.3f],\n"
        "    \"total_point_lights\": %u,\n"
        "    \"visible_point_lights\": %u,\n"
        "    \"point_light_count\": %u,\n"
        "    \"point_lights\": [\n",
        ts_str,
        cfg.enabled ? "true" : "false",
        cfg.legacy.relink_mode ? "true" : "false", cfg.legacy.relink_char_light_couple,
        cfg.toon_protection, cfg.char_shadow_weight, cfg.char_armor_spec,
        cfg.gtao_strength, cfg.contact_shadows_full_res ? "true" : "false", cfg.contact_shadows_strength,
        cfg.ssgi_strength, cfg.ssr_strength, cfg.ibl_strength, cfg.skylight_strength,
        cfg.shadow_contrast, cfg.legacy.point_light_pbr_strength,
        cfg.moon_enable ? "true" : "false", cfg.moon_strength,
        cfg.world_detail_enable ? "true" : "false",
        cfg.temporal_motion_vectors ? "true" : "false",
        cfg.macro_variation, cfg.micro_normal_strength, cfg.legacy.delight_strength,
        cfg.ssgi_emissive_boost, cfg.legacy.atmo_height_fog, cfg.crystal_refract_strength,
        cfg.volumetric_enable ? "true" : "false",
        cfg.volumetric_strength, cfg.volumetric_density, cfg.volumetric_anisotropy,
        cfg.volumetric_pt_boost, cfg.volumetric_height_falloff,
        cfg.toon_grad_enable ? "true" : "false", cfg.toon_grad_strength, cfg.toon_grad_dlc ? "true" : "false",
        cfg.eye_enable ? "true" : "false", cfg.eye_strength,
        wcfg.lod_enable ? "true" : "false", wcfg.grass_dist_scale, wcfg.world_lod_scale,
        wcfg.csm_enable ? "true" : "false", wcfg.csm_d32_depth ? "true" : "false",
        wcfg.shadow_soft_filter ? "true" : "false", wcfg.shadow_soft_radius,
        wcfg.shadow_pcss_enable ? "true" : "false", wcfg.shadow_pcss_light_size,
        wcfg.shadow_csm_blend, wcfg.shadow_far_fade,
        wcfg.csm_res_scale, wcfg.csm_char_dist,
        wcfg.csm_true_sun_angle ? "true" : "false", wcfg.csm_min_sun_pitch,
        wcfg.sun_smooth_time,
        wcfg.cloud_shadow_override ? "true" : "false",
        wcfg.cloud_shadow_speed, wcfg.cloud_shadow_strength, wcfg.cloud_shadow_scale,
        dbg.debug_view, dbg.split_x, dbg.sim_sun_arc ? "true" : "false", dbg.sim_sun_azim_offset,
        dbg.toon_grad_albedo ? "true" : "false", dbg.toon_grad_day_override,
        ls.valid ? "true" : "false", ls.sun_active ? "true" : "false", ls.sun_weight,
        ls.has_time_of_day ? "true" : "false", ls.time_of_day,
        ls.sun_simulated ? "true" : "false",
        ls.sun_dir_ws[0], ls.sun_dir_ws[1], ls.sun_dir_ws[2],
        ls.sun_color[0], ls.sun_color[1], ls.sun_color[2], ls.sun_intensity,
        ls.ambient_color[0], ls.ambient_color[1], ls.ambient_color[2],
        ls.char_dir_ws[0], ls.char_dir_ws[1], ls.char_dir_ws[2],
        ls.has_secondary_dir ? "true" : "false",
        ls.sec_dir_ws[0], ls.sec_dir_ws[1], ls.sec_dir_ws[2],
        ls.sec_color[0], ls.sec_color[1], ls.sec_color[2],
        ls.total_point_lights, ls.visible_point_lights, n_pts);
    for (uint32_t i = 0; i < n_pts; ++i) {
        const auto& pt = ls.point_lights[i];
        std::fprintf(f,
            "      {\"pos_ws\": [%.3f, %.3f, %.3f], \"radius\": %.2f, \"color\": [%.3f, %.3f, %.3f], \"intensity\": %.3f}%s\n",
            pt.pos_ws[0], pt.pos_ws[1], pt.pos_ws[2], pt.radius,
            pt.color[0], pt.color[1], pt.color[2], pt.intensity,
            (i + 1 < n_pts) ? "," : "");
    }
    std::fprintf(f,
        "    ]\n"
        "  },\n"
        "  \"diag_snapshot\": {\n"
        "    \"scene_w\": %u,\n"
        "    \"scene_h\": %u,\n"
        "    \"gbuf_w\": %u,\n"
        "    \"gbuf_h\": %u,\n"
        "    \"cam_source\": %d,\n"
        "    \"capture_trigger\": \"%s\",\n"
        "    \"tonemap_hash\": \"%s\",\n"
        "    \"last_skip\": \"%s\"\n"
        "  }\n"
        "}\n",
        diag.scene_w, diag.scene_h, diag.gbuf_w, diag.gbuf_h, diag.cam_source,
        json_escape_str(diag.capture_trigger).c_str(),
        json_escape_str(diag.tonemap_hash).c_str(),
        json_escape_str(diag.last_skip).c_str());
    std::fclose(f);
}

}  // namespace

void pbr_request_diag_pack() {
    DiagPackState& dp = dp_state();
    std::lock_guard<std::mutex> lk(dp.mu);
    if (!dp.active) dp.pending_start = true;
}

bool pbr_diag_pack_active() {
    DiagPackState& dp = dp_state();
    std::lock_guard<std::mutex> lk(dp.mu);
    return dp.active || dp.pending_start;
}

bool pbr_diag_pack_tick(bool capture_busy, std::string* out_shot_path, std::string* out_done_dir) {
    DiagPackState& dp = dp_state();
    std::lock_guard<std::mutex> lk(dp.mu);
    if (!dp.active && !dp.pending_start) {
        if (out_done_dir && !dp.last_done_dir.empty()) *out_done_dir = dp.last_done_dir;
        return false;
    }
    if (capture_busy) return true;

    if (!dp.active && dp.pending_start) {
        dp.pending_start = false;
        dp.active = true;
        dp.armed = true;
        dp.step = 0;

        PbrLookDevLive look = pbr_lookdev_live();
        dp.saved_enabled = look.enabled;
        dp.saved_dbg = pbr_debug_live();

        const std::time_t t = std::time(nullptr);
        std::tm tmv{};
        localtime_s(&tmv, &t);
        char ts[32];
        std::snprintf(ts, sizeof ts, "%04d%02d%02d-%02d%02d%02d",
                      tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday,
                      tmv.tm_hour, tmv.tm_min, tmv.tm_sec);
        dp.out_dir = std::filesystem::path("shots_pbr") / ts;
        std::error_code ec;
        std::filesystem::create_directories(dp.out_dir, ec);

        write_diag_pack_meta(dp.out_dir, ts, look, world_override_live(), dp.saved_dbg,
                             pbr_light_snapshot(), pbr_diag_snapshot());

        if (!look.enabled) {
            look.enabled = true;
            set_pbr_lookdev_live(look);
        }
        PbrDebugLive step_dbg = dp.saved_dbg;
        step_dbg.debug_view = kDiagPackSteps[0].view;
        step_dbg.split_x = kDiagPackSteps[0].split_x;
        set_pbr_debug_live(step_dbg);
        return true;
    }

    if (dp.active && dp.armed) {
        constexpr int kCount = static_cast<int>(sizeof(kDiagPackSteps) / sizeof(kDiagPackSteps[0]));
        if (out_shot_path && dp.step >= 0 && dp.step < kCount) {
            *out_shot_path = (dp.out_dir / kDiagPackSteps[dp.step].filename).string();
        }
        ++dp.step;
        if (dp.step < kCount) {
            PbrDebugLive step_dbg = dp.saved_dbg;
            step_dbg.debug_view = kDiagPackSteps[dp.step].view;
            step_dbg.split_x = kDiagPackSteps[dp.step].split_x;
            set_pbr_debug_live(step_dbg);
        } else {
            if (!dp.saved_enabled) {
                PbrLookDevLive look = pbr_lookdev_live();
                look.enabled = false;
                set_pbr_lookdev_live(look);
            }
            set_pbr_debug_live(dp.saved_dbg);
            dp.active = false;
            dp.armed = false;
            dp.last_done_dir = dp.out_dir.string();
            if (out_done_dir) *out_done_dir = dp.last_done_dir;
            NXLOG_I("pbr-pack", "diagnostic pack exported (%d layers + meta.json) -> %s",
                    kCount, dp.last_done_dir.c_str());
        }
        return true;
    }
    return false;
}

void pbr_overlay_set_lang_zh(bool zh) {
    static std::atomic<int> s_menu_zh{-1};   // only a change of the menu language resets the top bar choice
    if (s_menu_zh.exchange(zh ? 1 : 0, std::memory_order_relaxed) != (zh ? 1 : 0)) {
        g_lang_zh.store(zh, std::memory_order_relaxed);
    }
}

}  // namespace nxrt::extras
