// SPDX-License-Identifier: GPL-3.0-or-later
#include "env/xc2_world_env_debug.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "nxrt/dispatch.h"
#include "nxrt/extras.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"

#include "xc2_nav_overlay.h"

namespace xc2::env_debug {
namespace {

// ---- Transient World Time & Weather Debug Hook (3.0.1, memory-only) --------------------------------------------------------------
// Chains onto GameApplet::update (main+0x149250) on the guest logic thread so native script functions (setWeatherSlot / setTime /
// stopTime / getMapWeatherId) execute with zero thread races and zero re-lift.
uint64_t g_env_dbg_main_base = 0;
nxrt::GuestFn g_env_dbg_orig_applet_update = nullptr;

void wrap_world_env_debug_update(::Ctx* c) {
    if (c && g_env_dbg_main_base) {
        static uint32_t tick_cnt = 0;
        static char last_status[96] = "就绪";
        const bool have_cmd = [&]() {
            nxrt::extras::WorldEnvDebugCmd peek{};
            if (!nxrt::extras::world_env_debug_pop_cmd(&peek)) return false;
            // Re-execute all queued commands on this tick.
            const uint64_t mb = g_env_dbg_main_base;
            auto read_u64 = [](uint64_t addr, uint64_t& out) -> bool {
                if (!addr || !nxrt::mem::is_mapped(addr, 8)) return false;
                std::memcpy(&out, reinterpret_cast<const void*>(addr), 8);
                return true;
            };
            const ::Ctx saved = *c;
            auto run_one = [&](const nxrt::extras::WorldEnvDebugCmd& cmd) {
                uint64_t time_mgr = 0, weather_mgr = 0;
                read_u64(mb + 0x0e9a4a8ull, time_mgr);
                read_u64(mb + 0x1070be0ull, weather_mgr);
                if (cmd.kind == nxrt::extras::WorldEnvCmdKind::SetWeatherSlot) {
                    if (!weather_mgr || !nxrt::mem::is_mapped(weather_mgr, 32)) {
                        std::snprintf(last_status, sizeof(last_status), "未进入地图 (weather_mgr=0)");
                        return;
                    }
                    *c = saved;
                    nxrt::dispatch_call(c, mb + 0x3074c0ull);  // getCurrentMapId()
                    const uint32_t map_id = static_cast<uint32_t>(c->x[0]);
                    if (map_id == 0) {
                        std::snprintf(last_status, sizeof(last_status), "当前不在地图场景中");
                        return;
                    }
                    const int slot = std::clamp(cmd.arg0, 1, 5);
                    uint32_t wid = 0;
                    if (slot <= 4) {
                        *c = saved;
                        c->x[0] = map_id;
                        c->x[1] = static_cast<uint32_t>(slot);
                        nxrt::dispatch_call(c, mb + 0x29c720ull);  // getMapWeatherId(map_id, slot)
                        wid = static_cast<uint32_t>(c->x[0]);
                        if (wid == 0) {
                            std::snprintf(last_status, sizeof(last_status), "地图 %u 槽位 %d 无天气", map_id, slot);
                            return;
                        }
                    }
                    const float fade = std::clamp(cmd.fade_sec, 0.0f, 10.0f);
                    *c = saved;
                    c->x[0] = map_id;
                    nxrt::dispatch_call(c, mb + 0x2d7e60ull);  // sync current weather timer
                    *c = saved;
                    c->x[0] = map_id;
                    c->x[1] = map_id;
                    c->x[2] = static_cast<uint32_t>(slot);
                    c->v[0].d[0] = 0; c->v[0].d[1] = 0;
                    c->v[0].f[0] = fade;
                    nxrt::dispatch_call(c, mb + 0x2d6d00ull);  // setWeatherSlot(map_id, slot, fade)
                    if (slot == 5) {
                        std::snprintf(last_status, sizeof(last_status), "已切默认晴天 (槽5, %.1fs)", fade);
                    } else {
                        std::snprintf(last_status, sizeof(last_status), "已切槽位 %d (ID=%u, %.1fs)", slot, wid, fade);
                    }
                    NXLOG_I("xc2-env", "weather slot=%d wid=%u map=%u fade=%.2fs", slot, wid, map_id, fade);
                } else if (cmd.kind == nxrt::extras::WorldEnvCmdKind::SetWeatherLock) {
                    if (!weather_mgr || !nxrt::mem::is_mapped(weather_mgr, 32)) {
                        std::snprintf(last_status, sizeof(last_status), "未进入地图 (weather_mgr=0)");
                        return;
                    }
                    const uint8_t auto_rot = cmd.arg0 ? 0u : 1u;
                    std::memcpy(reinterpret_cast<void*>(weather_mgr + 9ull), &auto_rot, 1);
                    std::snprintf(last_status, sizeof(last_status), "%s", cmd.arg0 ? "已锁定天气轮换" : "已恢复自动天气轮换");
                    NXLOG_I("xc2-env", "weather lock=%d", cmd.arg0 ? 1 : 0);
                } else if (cmd.kind == nxrt::extras::WorldEnvCmdKind::SetTime) {
                    if (!time_mgr || !nxrt::mem::is_mapped(time_mgr, 64)) {
                        std::snprintf(last_status, sizeof(last_status), "未进入地图 (time_mgr=0)");
                        return;
                    }
                    const int hh = std::clamp(cmd.arg0, 0, 23);
                    const int mm = std::clamp(cmd.arg1, 0, 59);
                    *c = saved;
                    c->x[0] = time_mgr;
                    c->x[1] = static_cast<uint32_t>(hh);
                    c->x[2] = static_cast<uint32_t>(mm);
                    nxrt::dispatch_call(c, mb + 0x2d5470ull);  // setTime(time_mgr, hh, mm)
                    std::snprintf(last_status, sizeof(last_status), "时间已设为 %02d:%02d", hh, mm);
                    NXLOG_I("xc2-env", "setTime %02d:%02d", hh, mm);
                } else if (cmd.kind == nxrt::extras::WorldEnvCmdKind::SetTimeStop) {
                    if (!time_mgr || !nxrt::mem::is_mapped(time_mgr, 64)) {
                        std::snprintf(last_status, sizeof(last_status), "未进入地图 (time_mgr=0)");
                        return;
                    }
                    *c = saved;
                    c->x[0] = time_mgr;
                    c->x[1] = cmd.arg0 ? 1u : 0u;
                    nxrt::dispatch_call(c, mb + 0x2d5ec0ull);  // stopTime(time_mgr, stop)
                    std::snprintf(last_status, sizeof(last_status), "%s", cmd.arg0 ? "已冻结时间流逝" : "已恢复时间流逝");
                    NXLOG_I("xc2-env", "stopTime=%d", cmd.arg0 ? 1 : 0);
                }
            };
            run_one(peek);
            nxrt::extras::WorldEnvDebugCmd next{};
            while (nxrt::extras::world_env_debug_pop_cmd(&next)) run_one(next);
            *c = saved;
            return true;
        }();

        if (have_cmd || (tick_cnt++ % 60u) == 0u) {
            const uint64_t mb = g_env_dbg_main_base;
            auto read_t = [](uint64_t addr, auto& out) -> bool {
                if (!addr || !nxrt::mem::is_mapped(addr, sizeof(out))) return false;
                std::memcpy(&out, reinterpret_cast<const void*>(addr), sizeof(out));
                return true;
            };
            nxrt::extras::WorldEnvDebugSnapshot snap{};
            std::snprintf(snap.last_status, sizeof(snap.last_status), "%s", last_status);

            uint64_t time_mgr = 0, weather_mgr = 0;
            const bool have_tm = read_t(mb + 0x0e9a4a8ull, time_mgr) && time_mgr && nxrt::mem::is_mapped(time_mgr, 64);
            const bool have_wm = read_t(mb + 0x1070be0ull, weather_mgr) && weather_mgr && nxrt::mem::is_mapped(weather_mgr, 32);
            if (have_tm) {
                uint32_t flags = 0, packed_hms = 0;
                if (read_t(time_mgr + 12ull, flags)) snap.time_stopped = (flags & 2u) != 0;
                if (read_t(time_mgr + 44ull, packed_hms)) {
                    snap.hour = static_cast<int>((packed_hms >> 12) & 0x1fu);
                    snap.minute = static_cast<int>((packed_hms >> 6) & 0x3fu);
                }
            }
            if (have_wm) {
                uint8_t auto_rot = 1;
                if (read_t(weather_mgr + 9ull, auto_rot)) snap.weather_locked = (auto_rot == 0);
            }
            if (have_tm && have_wm) {
                const ::Ctx saved = *c;
                nxrt::dispatch_call(c, mb + 0x3074c0ull);  // getCurrentMapId()
                const uint32_t map_id = static_cast<uint32_t>(c->x[0]);
                snap.map_id = map_id;
                if (map_id != 0) {
                    snap.valid = true;
                    // Cache static per-map weather slot IDs so we don't re-invoke getMapWeatherId 4x per poll.
                    static uint32_t s_slot_map_id = 0;
                    static uint32_t s_slot_ids[4] = {};
                    if (map_id != s_slot_map_id) {
                        s_slot_map_id = map_id;
                        for (uint32_t s = 1; s <= 4; ++s) {
                            *c = saved;
                            c->x[0] = map_id;
                            c->x[1] = s;
                            nxrt::dispatch_call(c, mb + 0x29c720ull);  // getMapWeatherId(map_id, s)
                            s_slot_ids[s - 1] = static_cast<uint32_t>(c->x[0]);
                        }
                    }
                    for (uint32_t s = 0; s < 4; ++s) snap.slot_weather_ids[s] = s_slot_ids[s];
                    *c = saved;
                    c->x[0] = 0;
                    nxrt::dispatch_call(c, mb + 0x2d70c0ull);  // getCurrentWeatherSlot(0)
                    snap.current_slot = static_cast<uint32_t>(c->x[0]);

                    // Read active weather_id directly from weather queue (main+0x1070ab0, mirroring f_71002d70c0).
                    const uint64_t q = mb + 0x1070ab0ull;
                    uint32_t cnt = 0;
                    if (read_t(q + 296ull, cnt) && cnt != 0) {
                        uint8_t idx = 0;
                        if (read_t(q + 9ull, idx)) {
                            uint64_t node = q + (static_cast<uint64_t>(idx) << 4);
                            if (cnt != 1 && read_t(node + 9ull, idx)) {
                                node = q + (static_cast<uint64_t>(idx) << 4);
                            }
                            uint64_t entry = 0;
                            uint32_t wid = 0;
                            if (read_t(node, entry) && entry && read_t(entry + 8ull, wid)) {
                                snap.current_weather_id = wid;
                            }
                        }
                    }
                }
                *c = saved;
            }
            {
                static uint32_t s_cached_map_id = 0;
                static char s_cached_map_name[48] = {};
                static char s_cached_map_res[16] = {};
                if (snap.map_id != s_cached_map_id || (snap.map_id != 0 && s_cached_map_name[0] == '\0' && s_cached_map_res[0] == '\0')) {
                    s_cached_map_id = snap.map_id;
                    xc2::nav::resolve_map_label(snap.map_id, s_cached_map_name, sizeof s_cached_map_name,
                                                s_cached_map_res, sizeof s_cached_map_res);
                }
                std::snprintf(snap.map_name, sizeof snap.map_name, "%s", s_cached_map_name);
                std::snprintf(snap.map_res, sizeof snap.map_res, "%s", s_cached_map_res);
            }
            nxrt::extras::world_env_debug_set_snapshot(snap);
        }
    }
    if (g_env_dbg_orig_applet_update) g_env_dbg_orig_applet_update(c);
}

}  // namespace

void arm_301(uint64_t main_base) {
    g_env_dbg_main_base = main_base;
    const uint64_t va = main_base + 0x149250ull;  // GameApplet::update
    g_env_dbg_orig_applet_update = nxrt::fn_lookup(va);
    if (g_env_dbg_orig_applet_update) {
        nxrt::fn_register(va, wrap_world_env_debug_update);
        NXLOG_I("xc2-env", "world time/weather debug hook armed on GameApplet::update (0x%llx)",
                static_cast<unsigned long long>(va));
    } else {
        NXLOG_W("xc2-env", "GameApplet::update 0x%llx NOT found; world time/weather debug disabled",
                static_cast<unsigned long long>(va));
    }
}

}  // namespace xc2::env_debug
