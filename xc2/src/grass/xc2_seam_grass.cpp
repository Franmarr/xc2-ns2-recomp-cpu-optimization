// SPDX-License-Identifier: GPL-3.0-or-later
#include "grass/xc2_seam_grass.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "nxrt/config.h"
#include "nxrt/dispatch.h"
#include "nxrt/extras.h"
#include "nxrt/hooks.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"

#include "xc2_gfx_enhance.h"
#include "xc2_gfx_enhance_logic.h"

namespace {

static uint64_t g_grass_main_base = 0;
static nxrt::GuestFn g_orig_821b40 = nullptr;

// DrMdoCtlSeamMpf::checkRead runs many times per frame and f_710082a600 rewrites the streaming distance (40 or 60)
// at the top of every call, so a once-per-frame override only survived the first call and the rest of the frame streamed
// at the vanilla 60 m - which is exactly the "grass stops at 60 m" that survived every slider change. Scale every call
// and count them so the frequency is on record.
static std::atomic<uint32_t> g_mpf_check_calls_this_frame{0};
static std::atomic<uint32_t> g_mpf_check_calls_last{0};
static std::atomic<int> g_mpf_stream_last_load_m{-1};
constexpr uint32_t kMpfOrigAllocSize = 0x2e5a20u;
constexpr uint32_t kMpfOrigPoolBytes = 0x2c0000u;
constexpr uint32_t kMpfExpandedPoolBytes = 0x3000000u;   // 48 MiB (17.5x vanilla; fits under mirror_capture's 64 MiB bind cap)
constexpr uint32_t kMpfExpandedVisListBytes = 0x200000u; // 2 MiB (16x vanilla 128 KiB vis list at mgr+15632)
constexpr float kGrassBladeMaxRadius = 150.0f;   // the contributor's tested limit for 5 m cells
static std::atomic<uint32_t> g_mpf_pool_bytes{kMpfOrigPoolBytes};
static thread_local bool g_tl_mpf_alloc_expanded = false;
// Pool of the live DrMdoCtlMpfAutoMgr: -1 none yet, 0 vanilla, 1 expanded.
static std::atomic<int> g_mpf_pool_live{-1};
static thread_local bool g_tl_seam_subtile_expanded = false;
constexpr uint32_t kSeamSubtileMaxSlots = 256u;
constexpr uint64_t kSeamSubtilePoolBytes = 0x8200ULL;
constexpr uint64_t kSeamSubtileAllocPad = 0x8300ULL;
static thread_local float g_tl_grass_ring_inner = xc2::gfx_enhance::kVanillaRingInnerMeters;

static bool grass_any_enabled() {
    return nxrt::extras::world_lod_enabled() || xc2::gfx_enhance::draw_distance_enabled();
}

static float grass_requested_scale() {
    if (nxrt::extras::world_lod_enabled()) {
        const auto cfg = nxrt::extras::world_override_live();
        if (cfg.lod_enable) return cfg.grass_dist_scale;
    }
    if (xc2::gfx_enhance::draw_distance_enabled()) {
        return static_cast<float>(nxrt::config_get_double("pbr", "grass_distance", 1.6));
    }
    return 1.0f;
}

// Grass is only extended past 1x when the live pool was expanded.
static float grass_scale_for_pool(float grass_dist_scale) {
    const float gs = nxrt::extras::clamp_grass_scale(grass_dist_scale);
    if (gs <= 1.0f || g_mpf_pool_live.load(std::memory_order_relaxed) == 1) return gs;
    static std::atomic<bool> s_logged{false};
    if (!s_logged.exchange(true, std::memory_order_relaxed)) {
        NXLOG_I("xc2-lod", "grass distance %.2fx held at 1.00x: the grass pool was created with [pbr] world and [xc2] draw_distance off; "
                "it takes effect after the next area load or a restart", gs);
    }
    return 1.0f;
}

static inline float grass_effective_scale(float gs) {
    // Balanced curve: 1.0x -> 1.0x (vanilla), 2.0x -> 2.8x, 2.5x -> 3.7x, 3.0x -> 4.6x, 4.0x -> 6.4x (250..320m)
    return (gs > 1.0f) ? (1.0f + (gs - 1.0f) * 1.8f) : gs;
}

// Releases grass chunks the way the game does for chunks that leave the window (flag 0x100, position far
// away) and resets each layer's last generation point, so the next update fills the cells again.
static size_t release_mpf_auto_chunks(uint64_t mpf_auto, bool release_all) {
    if (mpf_auto < 0x10000ull || !nxrt::mem::is_mapped(mpf_auto, 368)) return 0;
    uint64_t auto_hdr = 0, layer_heads = 0;
    std::memcpy(&auto_hdr, reinterpret_cast<const void*>(mpf_auto + 0ULL), 8);
    std::memcpy(&layer_heads, reinterpret_cast<const void*>(mpf_auto + 344ULL), 8);
    if (auto_hdr < 0x10000ull || !nxrt::mem::is_mapped(auto_hdr, 4)) return 0;
    uint32_t layer_cnt = 0;
    std::memcpy(&layer_cnt, reinterpret_cast<const void*>(auto_hdr + 0ULL), 4);
    if (layer_cnt == 0 || layer_cnt > 64) return 0;
    if (layer_heads < 0x10000ull || !nxrt::mem::is_mapped(layer_heads, static_cast<size_t>(layer_cnt) * 8ULL)) return 0;

    const uint32_t zero = 0;
    std::memcpy(reinterpret_cast<void*>(mpf_auto + 132ULL), &zero, 4);

    size_t evicted = 0;
    const uint32_t far_bits = 0xc7c35000u;  // -100000.0f
    for (uint32_t li = 0; li < layer_cnt; ++li) {
        uint64_t chunk = 0;
        std::memcpy(&chunk, reinterpret_cast<const void*>(layer_heads + static_cast<uint64_t>(li) * 8ULL), 8);
        for (int ci = 0; chunk && ci < 8192; ++ci) {
            if (chunk < 0x10000ull || !nxrt::mem::is_mapped(chunk, 72)) break;
            uint64_t next = 0;
            std::memcpy(&next, reinterpret_cast<const void*>(chunk + 40ULL), 8);
            uint16_t inst_cnt = 0, flags = 0;
            std::memcpy(&inst_cnt, reinterpret_cast<const void*>(chunk + 0ULL), 2);
            if (release_all || inst_cnt == 0) {
                std::memcpy(&flags, reinterpret_cast<const void*>(chunk + 2ULL), 2);
                flags = static_cast<uint16_t>(flags | 0x100u);
                std::memcpy(reinterpret_cast<void*>(chunk + 2ULL), &flags, 2);
                std::memcpy(reinterpret_cast<void*>(chunk + 4ULL), &far_bits, 4);
                std::memcpy(reinterpret_cast<void*>(chunk + 12ULL), &far_bits, 4);
                ++evicted;
            }
            if (next == chunk) break;
            chunk = next;
        }
    }
    uint64_t pos_cache = 0;
    std::memcpy(&pos_cache, reinterpret_cast<const void*>(mpf_auto + 192ULL), 8);
    if (release_all && pos_cache >= 0x10000ull && nxrt::mem::is_mapped(pos_cache, layer_cnt * 16ull)) {
        for (uint32_t li = 0; li < layer_cnt; ++li) {   // x, y, z of each layer's last generation point
            const uint64_t p = pos_cache + li * 16ull;
            for (uint64_t axis = 0; axis < 3; ++axis) std::memcpy(reinterpret_cast<void*>(p + axis * 4), &far_bits, 4);
        }
    }
    return evicted;
}

static size_t evict_empty_mpf_auto_chunks(uint64_t mpf_auto) { return release_mpf_auto_chunks(mpf_auto, false); }

static bool is_seam_mpf_subtile_pool_expanded(uint64_t node) {
    if (node < 0x10000ull || !nxrt::mem::is_mapped(node + 0x90ULL, 0x28)) return false;
    uint64_t active_bm = 0, subtile_ptrs = 0;
    std::memcpy(&active_bm, reinterpret_cast<const void*>(node + 0x90ULL), 8);
    std::memcpy(&subtile_ptrs, reinterpret_cast<const void*>(node + 0xb0ULL), 8);
    return active_bm >= 0x10000ull && subtile_ptrs > active_bm;
}

static void apply_seam_mpf_grass_distance(uint64_t seam_all) {
    if (!seam_all) return;
    static std::atomic<bool> s_any_modified_fast{false};
    if (!grass_any_enabled() && !s_any_modified_fast.load(std::memory_order_relaxed)) return;
    const bool world_on = nxrt::extras::world_lod_enabled();
    const auto cfg = world_on ? nxrt::extras::world_override_live() : nxrt::extras::WorldOverrideLive{};
    const bool grass_on = (world_on && cfg.lod_enable) || xc2::gfx_enhance::draw_distance_enabled();
    static std::mutex s_mu;
    static std::unordered_map<uint64_t, std::pair<float, float>> s_orig_dist;
    static bool s_any_modified = false;
    static float s_last_logged_gs = -1.0f;
    static bool s_last_logged_en = false;
    static std::chrono::steady_clock::time_point s_last_pool_log{};

    std::lock_guard<std::mutex> lk(s_mu);
    if (!grass_on && !s_any_modified) return;
    if (s_orig_dist.size() > 4096) s_orig_dist.clear();

    const float gs = grass_on ? grass_scale_for_pool(grass_requested_scale()) : 1.0f;
    const float eff_gs = grass_on ? grass_effective_scale(gs) : 1.0f;
    // Cells placed under the old setting are never replaced (a bald ring that lasts until a restart), so a
    // change releases every chunk and the game places them again, as after a fresh load.
    static float s_placed_gs = -1.0f;
    const bool replace_all = s_placed_gs >= 0.0f && gs != s_placed_gs;
    s_placed_gs = gs;
    size_t released = 0;
    auto rd_u64 = [](uint64_t addr, uint64_t& out) -> bool {
        if (addr < 0x10000ull || !nxrt::mem::is_mapped(addr, 8)) return false;
        std::memcpy(&out, reinterpret_cast<const void*>(addr), 8);
        return true;
    };

    uint64_t node = 0;
    if (!rd_u64(seam_all + 1880ULL, node)) return;

    size_t touched = 0;
    size_t touched_auto = 0;
    uint64_t mpf_mgr = 0;
    uint32_t max_subtiles = 0;
    uint32_t total_subtiles = 0;
    uint32_t total_subtile_bytes = 0;
    bool any_expanded = false;
    struct AutoLayerSample {
        uint8_t mode;
        uint8_t density;
        uint8_t sub_mode;
        float orig;
        float target;
        float step;
    };
    std::vector<AutoLayerSample> auto_samples;
    static bool s_auto_logged_once = false;

    auto resolve_orig = [&](uint64_t dist_addr, float& cur_out, float& orig_out) -> bool {
        if (!nxrt::mem::is_mapped(dist_addr, 4)) return false;
        std::memcpy(&cur_out, reinterpret_cast<const void*>(dist_addr), 4);
        if (!std::isfinite(cur_out) || cur_out < 1.0f || cur_out > 800.0f) return false;
        auto it = s_orig_dist.find(dist_addr);
        orig_out = (it == s_orig_dist.end() || std::fabs(cur_out - it->second.second) > 0.05f)
                       ? cur_out
                       : it->second.first;
        return true;
    };
    auto write_scaled_dist = [&](uint64_t dist_addr, float cur, float orig, float target) -> bool {
        const bool modified = std::fabs(cur - target) > 0.01f;
        if (modified) {
            std::memcpy(reinterpret_cast<void*>(dist_addr), &target, 4);
        }
        s_orig_dist[dist_addr] = {orig, target};
        return modified;
    };
    auto scale_cached_dist = [&](uint64_t dist_addr, float max_cap) -> bool {
        float cur = 0.0f, orig = 0.0f;
        if (!resolve_orig(dist_addr, cur, orig)) return false;
        const float target = grass_on ? std::clamp(orig * eff_gs, 5.0f, max_cap) : orig;
        write_scaled_dist(dist_addr, cur, orig, target);
        return true;
    };

    for (int n_iter = 0; node && n_iter < 64; ++n_iter) {
        uint64_t mpf_auto = 0, work = 0, trees = 0, next_node = 0;
        int16_t tree_cnt = 0;
        if (!rd_u64(node + 8ULL, next_node)) break;

        if (node >= 0x10000ull && nxrt::mem::is_mapped(node + 88ULL, 24)) {
            uint32_t loaded_st = 0, st_bytes = 0;
            std::memcpy(&loaded_st, reinterpret_cast<const void*>(node + 88ULL), 4);
            std::memcpy(&st_bytes, reinterpret_cast<const void*>(node + 104ULL), 4);
            if (loaded_st <= kSeamSubtileMaxSlots) {
                max_subtiles = (std::max)(max_subtiles, loaded_st);
                total_subtiles += loaded_st;
                if (st_bytes < 0x10000000u) total_subtile_bytes += st_bytes;
            }
            any_expanded |= is_seam_mpf_subtile_pool_expanded(node);
        }

        // Procedural grass carpet (DrMdoCtlMpfAuto): quantize distance to immutable grid step S
        // and never cross between f_71008011a0 (<40m) and f_71008028a0 (>=40m) or bitmask indices underflow.
        uint64_t auto_hdr = 0, auto_layers = 0;
        if (rd_u64(node + 200ULL, mpf_auto) && mpf_auto &&
            rd_u64(mpf_auto + 0ULL, auto_hdr) && auto_hdr && nxrt::mem::is_mapped(auto_hdr, 4) &&
            rd_u64(mpf_auto + 8ULL, auto_layers) && auto_layers) {
            if (!mpf_mgr) rd_u64(mpf_auto + 360ULL, mpf_mgr);
            uint64_t pos_cache = 0;
            rd_u64(mpf_auto + 192ULL, pos_cache);

            uint32_t layer_cnt = 0;
            std::memcpy(&layer_cnt, reinterpret_cast<const void*>(auto_hdr), 4);
            if (layer_cnt > 0 && layer_cnt <= 64) {
                bool node_auto_changed = false;
                for (uint32_t li = 0; li < layer_cnt; ++li) {
                    const uint64_t layer_addr = auto_layers + static_cast<uint64_t>(li) * 12ULL;
                    if (!nxrt::mem::is_mapped(layer_addr, 12)) continue;
                    uint8_t density = 0, mode = 0, sub_mode = 0;
                    std::memcpy(&density, reinterpret_cast<const void*>(layer_addr + 0ULL), 1);
                    std::memcpy(&mode, reinterpret_cast<const void*>(layer_addr + 1ULL), 1);
                    std::memcpy(&sub_mode, reinterpret_cast<const void*>(layer_addr + 5ULL), 1);

                    const uint64_t dist_addr = layer_addr + 8ULL;
                    float cur = 0.0f, orig = 0.0f;
                    if (!resolve_orig(dist_addr, cur, orig)) continue;

                    float step = 0.0f, min_d = 0.0f, max_d = 320.0f;
                    if (mode == 3) {
                        if (sub_mode == 2) {
                            step = 20.0f; min_d = 20.0f; max_d = 320.0f;
                        } else if (sub_mode == 1) {
                            step = 10.0f; min_d = 10.0f; max_d = 320.0f;
                        } else {
                            continue;  // f_7100801d40 hardcodes 50.0f
                        }
                    } else if (density >= 6 && orig >= 40.0f) {
                        step = 10.0f; min_d = 40.0f; max_d = 320.0f;  // f_71008028a0 main grass carpet
                    } else {
                        step = (density <= 2) ? 40.0f : (density <= 5 ? 20.0f : 10.0f);
                        min_d = step;
                        max_d = (density >= 6) ? 30.0f : 320.0f;  // keep within f_71008011a0 (< 40m)
                    }

                    const float raw = std::clamp(orig * eff_gs, min_d, max_d);
                    const float target = grass_on
                                             ? std::clamp(std::floor(raw / step) * step, min_d, max_d)
                                             : orig;
                    if (write_scaled_dist(dist_addr, cur, orig, target)) {
                        node_auto_changed = true;
                        if (pos_cache) {
                            const uint64_t px_addr = pos_cache + static_cast<uint64_t>(li) * 16ULL;
                            if (nxrt::mem::is_mapped(px_addr, 12)) {
                                const uint32_t far_bits = 0xc7c35000u;  // -100000.0f
                                std::memcpy(reinterpret_cast<void*>(px_addr + 0ULL), &far_bits, 4);
                                std::memcpy(reinterpret_cast<void*>(px_addr + 4ULL), &far_bits, 4);
                                std::memcpy(reinterpret_cast<void*>(px_addr + 8ULL), &far_bits, 4);
                            }
                        }
                    }
                    ++touched_auto;
                    if (grass_on && !s_auto_logged_once && auto_samples.size() < 8) {
                        auto_samples.push_back({mode, density, sub_mode, orig, target, step});
                    }
                }
                if (replace_all) {
                    released += release_mpf_auto_chunks(mpf_auto, true);
                } else if (node_auto_changed) {
                    evict_empty_mpf_auto_chunks(mpf_auto);
                }
            }
        }

        // Hand-placed wildflowers & foliage (DrMdoCtlMpfWork)
        if (rd_u64(node + 208ULL, work) && work &&
            node >= 0x10000ull && nxrt::mem::is_mapped(node + 84ULL, 2) &&
            rd_u64(node + 224ULL, trees) && trees) {
            std::memcpy(&tree_cnt, reinterpret_cast<const void*>(node + 84ULL), 2);
            uint64_t types = 0;
            if (tree_cnt > 0 && tree_cnt <= 64 && rd_u64(work, types) && types) {
                for (int ti = 0; ti < tree_cnt; ++ti) {
                    uint64_t tree = 0;
                    if (!rd_u64(trees + static_cast<uint64_t>(ti) * 8ULL, tree) || !tree) continue;
                    if (!nxrt::mem::is_mapped(tree + 24ULL, 4)) continue;
                    int32_t entry_cnt = 0;
                    std::memcpy(&entry_cnt, reinterpret_cast<const void*>(tree + 24ULL), 4);
                    if (entry_cnt <= 0 || entry_cnt > 512) continue;
                    uint64_t entries = 0;
                    if (!rd_u64(tree + 8ULL, entries) || !entries) continue;

                    for (int ei = 0; ei < entry_cnt; ++ei) {
                        const uint64_t entry_addr = entries + static_cast<uint64_t>(ei) * 32ULL + 28ULL;
                        if (!nxrt::mem::is_mapped(entry_addr, 2)) continue;
                        uint16_t type_idx = 0;
                        std::memcpy(&type_idx, reinterpret_cast<const void*>(entry_addr), 2);
                        if (type_idx > 2048u) continue;
                        const uint64_t dist_addr = types + static_cast<uint64_t>(type_idx) * 24ULL + 12ULL;
                        if (scale_cached_dist(dist_addr, 600.0f)) ++touched;
                    }
                }
            }
        }
        node = next_node;
    }

    if (replace_all) NXLOG_I("xc2-lod", "grass %.2fx: %zu chunks released for re-placement", gs, released);
    const auto now = std::chrono::steady_clock::now();
    const bool param_changed = (grass_on != s_last_logged_en) ||
                               (std::fabs(gs - s_last_logged_gs) > 0.02f);
    const bool periodic_due = grass_on &&
                              ((now - s_last_pool_log) >= std::chrono::seconds(10));
    if ((touched > 0 || touched_auto > 0) && (param_changed || periodic_due)) {
        s_last_logged_en = grass_on;
        s_last_logged_gs = gs;
        s_last_pool_log = now;

        const size_t total_b = g_mpf_pool_bytes.load(std::memory_order_relaxed);
        size_t free_b = 0, max_free = 0, free_blks = 0;
        uint64_t blk = 0, prev_blk = 0;
        if (mpf_mgr && rd_u64(mpf_mgr + 216ULL, blk)) {
            for (int bi = 0; blk && bi < 16384; ++bi) {
                if (blk < 0x10000ull || !nxrt::mem::is_mapped(blk, 48)) break;
                uint32_t sz = 0;
                std::memcpy(&sz, reinterpret_cast<const void*>(blk + 28ULL), 4);
                if (sz > total_b) break;
                free_b += sz;
                max_free = (std::max)(max_free, static_cast<size_t>(sz));
                ++free_blks;
                uint64_t next_blk = 0;
                if (!rd_u64(blk + 40ULL, next_blk) || next_blk == blk || next_blk == prev_blk) break;
                prev_blk = blk;
                blk = next_blk;
            }
        }
        const size_t clamped_free = (std::min)(free_b, total_b);
        const size_t used_b = mpf_mgr ? (total_b - clamped_free) : 0;
        const float pct = 100.0f * static_cast<float>(used_b) / static_cast<float>(total_b);
        const unsigned max_cap = any_expanded ? (kSeamSubtileMaxSlots - 1u) : 10u;
        NXLOG_I("xc2-lod", "MPF grass %s %.2fx (work=%zu, auto=%zu) | pool used=%zu/%zu KiB (%.1f%%, free_blks=%zu, max_free=%zu KiB) | subtiles=%u (max=%u/%u, %u KiB)",
                grass_on ? "ON" : "OFF", gs, touched, touched_auto,
                used_b / 1024, total_b / 1024, pct, free_blks, max_free / 1024,
                total_subtiles, max_subtiles, max_cap, total_subtile_bytes / 1024u);
        if (grass_on) {
            NXLOG_I("xc2-lod", "seam checkRead calls/frame = %u (the distance override runs on every one of them)",
                    g_mpf_check_calls_last.load(std::memory_order_relaxed));
        }
        // Handover 202: the Mpf tuning page (main+0xe8e000) is where the game keeps the streaming window's numbers -
        // four counts at 0xcbc/0xcc4/0xccc/0xcd4 and two distances at 0xcb4/0xcd0. The window itself is the pointer at
        // [mgr+0x3d18]; DrMdoCtlMpfAutoMgr::init points it at base+0x2e2000, and the next structure starts at
        // base+0x2e3e00, so 7680 bytes are available while f_71008011a0 only addresses four sub-regions inside it
        // (+0 .. +1536, +3072, +4608, +6144). Which number actually binds the window is the open question, so print
        // them instead of guessing; the deltas also confirm the layout on the real build.
        if (grass_on && g_grass_main_base && mpf_mgr) {
            const uint64_t page = g_grass_main_base + 0xe8e000ull;
            if (nxrt::mem::is_mapped(page + 0x0cb4ull, 0x24)) {
                float dist_a = 0.0f, dist_b = 0.0f;
                uint32_t cnt1 = 0, cnt2 = 0, cnt3 = 0, cnt4 = 0;
                std::memcpy(&dist_a, reinterpret_cast<const void*>(page + 0x0cb4ull), 4);
                std::memcpy(&cnt1, reinterpret_cast<const void*>(page + 0x0cbcull), 4);
                std::memcpy(&cnt2, reinterpret_cast<const void*>(page + 0x0cc4ull), 4);
                std::memcpy(&cnt3, reinterpret_cast<const void*>(page + 0x0ccbull), 4);
                std::memcpy(&dist_b, reinterpret_cast<const void*>(page + 0x0cd0ull), 4);
                std::memcpy(&cnt4, reinterpret_cast<const void*>(page + 0x0cd4ull), 4);
                uint64_t win_ptr = 0, vis_ptr = 0, alloc_base = 0;
                // DrMdoCtlMpfAutoMgr::init stores the allocator's return value at [mgr+0x3d28] (c_00ae.cpp:10921),
                // not at [mgr+0]; using the wrong slot made the first version of this line print garbage deltas.
                rd_u64(mpf_mgr + 0x3d28ull, alloc_base);
                rd_u64(mpf_mgr + 0x3d18ull, win_ptr);
                rd_u64(mpf_mgr + 0x3d10ull, vis_ptr);
                NXLOG_I("xc2-lod",
                        "Mpf tuning page: dist 0xcb4=%.1f 0xcd0=%.1f | count 0xcbc=%u 0xcc4=%u 0xcd4=%u (0xccc=%u raw)"
                        " | window-base=+0x%llx vis-base=+0x%llx",
                        dist_a, dist_b, cnt1, cnt2, cnt4, cnt3,
                        static_cast<unsigned long long>(win_ptr && alloc_base ? win_ptr - alloc_base : 0ull),
                        static_cast<unsigned long long>(vis_ptr && alloc_base ? vis_ptr - alloc_base : 0ull));
            }
        }
    }
    if (grass_on && !auto_samples.empty() && !s_auto_logged_once) {
        s_auto_logged_once = true;
        for (size_t i = 0; i < auto_samples.size(); ++i) {
            const auto& s = auto_samples[i];
            NXLOG_I("xc2-lod", "  auto[%zu]: mode=%u density=%u sub=%u orig=%.1f -> target=%.1f (step=%.0f)",
                    i, static_cast<unsigned>(s.mode), static_cast<unsigned>(s.density),
                    static_cast<unsigned>(s.sub_mode), s.orig, s.target, s.step);
        }
    }
    s_any_modified = grass_on;
    s_any_modified_fast.store(grass_on, std::memory_order_relaxed);
}

// #184 part 3: Grass instance count uint16_t overflow in DrMdoCtlMpf / DrMdoCtlSeamMpf VB builders.
// Each grass type entry (64 B) accumulates total_instances into uint16_t at [entry+32], while per-bucket
// counts live in 32-element uint16_t arrays at [entry+0] (primary) and [entry+16] (secondary). At high
// grass_distance (>= 2.0x, e.g. Chapter 4 opening flashback at 2.5x), a single grass type can exceed 65535
// instances: [entry+32] wraps mod 65536, so all 4 builders (806600/8073c0/8080a0/809de0) write the full
// N*stride bytes via 32-bit bucket sums but advance the shared DrMdo VB cursor [vb+8] by only
// (N & 0xFFFF)*stride. The next grass type then overwrites live transform matrices -> full-screen vertex
// stretching. Fix: (1) guard zero-wrap (N % 65536 == 0) in 7fe2a0/7fe620/builders, (2) feed the true 32-bit
// bucket sum into all 6 VB cursor-advance sites, (3) split merged-path (num_draws==1) >65535 draws across
// slots [0..k-1] so uint16_t counts[0] never truncates either. Zero behavior change when true_total <= 65535.
struct GrassBuilderTl {
    uint64_t entry = 0;
    uint64_t vb = 0;
    uint32_t sum_pri = 0;
    uint32_t sum_sec = 0;
    uint32_t true_total = 0;
    uint32_t stride = 0;
    bool is_mpf_auto = false;
    bool ran = false;
};
static thread_local GrassBuilderTl g_tl_grass_vb{};

static bool grass_sum_entry_counts(uint64_t entry, uint32_t& out_pri, uint32_t& out_sec) {
    out_pri = 0;
    out_sec = 0;
    if (entry < 0x10000ull || !nxrt::mem::is_mapped(entry, 48)) return false;
    uint64_t pri_ptr = 0, sec_ptr = 0;
    std::memcpy(&pri_ptr, reinterpret_cast<const void*>(entry + 0ull), 8);
    std::memcpy(&sec_ptr, reinterpret_cast<const void*>(entry + 16ull), 8);
    if (pri_ptr < 0x10000ull || sec_ptr < 0x10000ull ||
        !nxrt::mem::is_mapped(pri_ptr, 64) || !nxrt::mem::is_mapped(sec_ptr, 64)) {
        return false;
    }
    uint16_t pri_b[32], sec_b[32];
    std::memcpy(pri_b, reinterpret_cast<const void*>(pri_ptr), 64);
    std::memcpy(sec_b, reinterpret_cast<const void*>(sec_ptr), 64);
    uint32_t sp = 0, ss = 0;
    for (int i = 0; i < 32; ++i) {
        sp += pri_b[i];
        ss += sec_b[i];
    }
    out_pri = sp;
    out_sec = ss;
    return true;
}

static void grass_fix_zero_wrap(uint64_t entry) {
    if (entry < 0x10000ull || !nxrt::mem::is_mapped(entry, 48)) return;
    uint16_t cur16 = 0;
    std::memcpy(&cur16, reinterpret_cast<const void*>(entry + 32ull), 2);
    if (cur16 != 0u) return;
    uint32_t sp = 0, ss = 0;
    if (!grass_sum_entry_counts(entry, sp, ss)) return;
    const uint32_t total = sp + ss;
    if (total == 0u) return;
    const uint16_t sentinel = 0xFFFFu;
    std::memcpy(reinterpret_cast<void*>(entry + 32ull), &sentinel, 2);
    static std::atomic<bool> s_logged_zwrap{false};
    if (!s_logged_zwrap.exchange(true, std::memory_order_relaxed)) {
        uint16_t type_idx = 0;
        std::memcpy(&type_idx, reinterpret_cast<const void*>(entry + 36ull), 2);
        NXLOG_I("xc2-lod", "grass entry+32 uint16 zero-wrap guarded: type=%u true_total=%u (pri=%u sec=%u) (#184)",
                static_cast<unsigned>(type_idx), total, sp, ss);
    }
}

static inline bool grass_overflow_guard_needed() {
    return grass_any_enabled() || g_mpf_pool_live.load(std::memory_order_relaxed) == 1;
}

static void grass_builder_enter(::Ctx* c, uint32_t stride, bool is_mpf_auto) {
    g_tl_grass_vb = {};
    if (!c || !grass_overflow_guard_needed()) return;
    const uint64_t entry = c->x[1];
    const uint64_t vb = is_mpf_auto ? c->x[3] : c->x[2];
    uint32_t sp = 0, ss = 0;
    if (!grass_sum_entry_counts(entry, sp, ss)) return;
    const uint32_t total = sp + ss;
    if (total > 0u) {
        uint16_t cur16 = 0;
        std::memcpy(&cur16, reinterpret_cast<const void*>(entry + 32ull), 2);
        if (cur16 == 0u) {
            const uint16_t sentinel = 0xFFFFu;
            std::memcpy(reinterpret_cast<void*>(entry + 32ull), &sentinel, 2);
        }
    }
    g_tl_grass_vb.entry = entry;
    g_tl_grass_vb.vb = vb;
    g_tl_grass_vb.sum_pri = sp;
    g_tl_grass_vb.sum_sec = ss;
    g_tl_grass_vb.true_total = total;
    g_tl_grass_vb.stride = stride;
    g_tl_grass_vb.is_mpf_auto = is_mpf_auto;
}

static void grass_patch_cursor_reg(::Ctx* c, int reg_idx, const char* tag) {
    if (!c || !grass_overflow_guard_needed()) return;
    g_tl_grass_vb.ran = true;
    const uint32_t total = g_tl_grass_vb.true_total;
    if (total <= 0xFFFFu) return;
    const uint32_t orig_u16 = static_cast<uint32_t>(c->x[reg_idx]);
    c->x[reg_idx] = static_cast<uint64_t>(total);
    static std::atomic<uint32_t> s_peak_total{0};
    uint32_t prev = s_peak_total.load(std::memory_order_relaxed);
    while (total > prev && !s_peak_total.compare_exchange_weak(prev, total, std::memory_order_relaxed)) {}
    if (total > prev) {
        uint16_t type_idx = 0;
        if (g_tl_grass_vb.entry >= 0x10000ull && nxrt::mem::is_mapped(g_tl_grass_vb.entry + 36ull, 2)) {
            std::memcpy(&type_idx, reinterpret_cast<const void*>(g_tl_grass_vb.entry + 36ull), 2);
        }
        NXLOG_I("xc2-lod", "grass VB uint16 overflow fixed [%s]: type=%u stride=%u true_total=%u (pri=%u sec=%u, wrapped_u16=%u) (#184)",
                tag, static_cast<unsigned>(type_idx), g_tl_grass_vb.stride, total,
                g_tl_grass_vb.sum_pri, g_tl_grass_vb.sum_sec, orig_u16);
    }
}

static void grass_builder_post() {
    if (!g_tl_grass_vb.ran) return;
    const GrassBuilderTl st = g_tl_grass_vb;
    g_tl_grass_vb.ran = false;

    if (st.vb >= 0x10000ull && nxrt::mem::is_mapped(st.vb, 32)) {
        uint32_t vb_cap = 0, vb_used = 0;
        std::memcpy(&vb_cap, reinterpret_cast<const void*>(st.vb + 4ull), 4);
        std::memcpy(&vb_used, reinterpret_cast<const void*>(st.vb + 8ull), 4);
        static std::atomic<uint32_t> s_peak_vb_mb{4};
        const uint32_t used_mb = vb_used >> 20;
        uint32_t prev_mb = s_peak_vb_mb.load(std::memory_order_relaxed);
        if (used_mb >= prev_mb + 2u &&
            s_peak_vb_mb.compare_exchange_strong(prev_mb, used_mb, std::memory_order_relaxed)) {
            NXLOG_I("xc2-lod", "DrMdo dynamic VB true peak: %u / %u KiB (#184)",
                    vb_used / 1024u, vb_cap / 1024u);
        }
        if (vb_cap > 0u && vb_used > (vb_cap - (vb_cap >> 3))) {
            static std::atomic<bool> s_warned_cap{false};
            if (!s_warned_cap.exchange(true, std::memory_order_relaxed)) {
                NXLOG_W("xc2-lod", "DrMdo dynamic VB nearing capacity: %u / %u KiB (#184)",
                        vb_used / 1024u, vb_cap / 1024u);
            }
        }
    }

    if (st.true_total <= 0xFFFFu) return;
    if (st.entry < 0x10000ull || !nxrt::mem::is_mapped(st.entry, 48)) return;
    uint16_t num_draws = 0;
    std::memcpy(&num_draws, reinterpret_cast<const void*>(st.entry + 38ull), 2);
    if (num_draws != 1u) return;

    uint64_t pri_cnt_ptr = 0, pri_off_ptr = 0, sec_cnt_ptr = 0, sec_off_ptr = 0;
    std::memcpy(&pri_cnt_ptr, reinterpret_cast<const void*>(st.entry + 0ull), 8);
    std::memcpy(&pri_off_ptr, reinterpret_cast<const void*>(st.entry + 8ull), 8);
    std::memcpy(&sec_cnt_ptr, reinterpret_cast<const void*>(st.entry + 16ull), 8);
    std::memcpy(&sec_off_ptr, reinterpret_cast<const void*>(st.entry + 24ull), 8);
    if (pri_cnt_ptr < 0x10000ull || pri_off_ptr < 0x10000ull ||
        sec_cnt_ptr < 0x10000ull || sec_off_ptr < 0x10000ull ||
        !nxrt::mem::is_mapped(pri_cnt_ptr, 64) || !nxrt::mem::is_mapped(pri_off_ptr, 128) ||
        !nxrt::mem::is_mapped(sec_cnt_ptr, 64) || !nxrt::mem::is_mapped(sec_off_ptr, 128)) {
        return;
    }
    uint16_t raw_pri = 0, raw_sec = 0;
    uint32_t base_pri_off = 0, base_sec_off = 0;
    std::memcpy(&raw_pri, reinterpret_cast<const void*>(pri_cnt_ptr), 2);
    std::memcpy(&raw_sec, reinterpret_cast<const void*>(sec_cnt_ptr), 2);
    std::memcpy(&base_pri_off, reinterpret_cast<const void*>(pri_off_ptr), 4);
    std::memcpy(&base_sec_off, reinterpret_cast<const void*>(sec_off_ptr), 4);

    uint32_t final_pri = st.sum_pri;
    uint32_t final_sec = st.sum_sec;
    if (st.is_mpf_auto && st.stride > 0u) {
        const uint32_t end_off = base_pri_off + st.true_total * st.stride;
        if (end_off >= base_sec_off) {
            const uint32_t cand_sec = (end_off - base_sec_off) / st.stride;
            final_sec = ((cand_sec & 0xFFFFu) == raw_sec) ? cand_sec : raw_sec;
        } else {
            final_sec = raw_sec;
        }
        const uint32_t max_pri = (st.true_total >= final_sec) ? (st.true_total - final_sec) : st.true_total;
        const uint32_t hi = max_pri & ~0xFFFFu;
        uint32_t cand_pri = hi | raw_pri;
        if (cand_pri > max_pri && hi >= 0x10000u) cand_pri -= 0x10000u;
        final_pri = cand_pri;
    }

    if (final_pri <= 65535u && final_sec <= 65535u) return;

    const uint32_t kp = final_pri ? ((final_pri + 65534u) / 65535u) : 0u;
    const uint32_t ks = final_sec ? ((final_sec + 65534u) / 65535u) : 0u;
    const uint32_t k = (std::min)(32u, (std::max)(1u, (std::max)(kp, ks)));
    uint32_t rem_p = final_pri, off_p = base_pri_off;
    uint32_t rem_s = final_sec, off_s = base_sec_off;
    for (uint32_t i = 0; i < k; ++i) {
        const uint16_t cp = static_cast<uint16_t>((std::min)(rem_p, 65535u));
        const uint16_t cs = static_cast<uint16_t>((std::min)(rem_s, 65535u));
        std::memcpy(reinterpret_cast<void*>(pri_cnt_ptr + i * 2ull), &cp, 2);
        std::memcpy(reinterpret_cast<void*>(pri_off_ptr + i * 4ull), &off_p, 4);
        std::memcpy(reinterpret_cast<void*>(sec_cnt_ptr + i * 2ull), &cs, 2);
        std::memcpy(reinterpret_cast<void*>(sec_off_ptr + i * 4ull), &off_s, 4);
        off_p += static_cast<uint32_t>(cp) * st.stride;
        off_s += static_cast<uint32_t>(cs) * st.stride;
        rem_p -= cp;
        rem_s -= cs;
    }
    const uint16_t k16 = static_cast<uint16_t>(k);
    std::memcpy(reinterpret_cast<void*>(st.entry + 38ull), &k16, 2);

    uint32_t hdr_off = 0;
    uint16_t hdr_size = 0, hdr_stride = 0;
    std::memcpy(&hdr_off, reinterpret_cast<const void*>(st.entry + 40ull), 4);
    std::memcpy(&hdr_size, reinterpret_cast<const void*>(st.entry + 44ull), 2);
    std::memcpy(&hdr_stride, reinterpret_cast<const void*>(st.entry + 46ull), 2);
    if (hdr_size > 0u && hdr_stride > 0u && hdr_stride <= 32u &&
        st.vb >= 0x10000ull && nxrt::mem::is_mapped(st.vb, 32)) {
        uint32_t frame_off = 0;
        uint64_t cpu_base = 0;
        std::memcpy(&frame_off, reinterpret_cast<const void*>(st.vb + 16ull), 4);
        std::memcpy(&cpu_base, reinterpret_cast<const void*>(st.vb + 24ull), 8);
        const uint64_t hdr_base = cpu_base + static_cast<uint64_t>(frame_off) + static_cast<uint64_t>(hdr_off);
        if (cpu_base >= 0x10000ull && nxrt::mem::is_mapped(hdr_base, hdr_size)) {
            uint8_t h0[32];
            std::memcpy(h0, reinterpret_cast<const void*>(hdr_base), hdr_stride);
            for (uint32_t i = 1; i < k; ++i) {
                const uint32_t dst_off = i * hdr_stride;
                if (dst_off + hdr_stride <= hdr_size) {
                    std::memcpy(reinterpret_cast<void*>(hdr_base + dst_off), h0, hdr_stride);
                }
            }
        }
    }

    static std::atomic<bool> s_logged_split{false};
    if (!s_logged_split.exchange(true, std::memory_order_relaxed)) {
        uint16_t type_idx = 0;
        std::memcpy(&type_idx, reinterpret_cast<const void*>(st.entry + 36ull), 2);
        NXLOG_I("xc2-lod", "grass merged draw split: type=%u pri=%u sec=%u -> %u draws (hdr=%u/%u) (#184)",
                static_cast<unsigned>(type_idx), final_pri, final_sec, k,
                static_cast<unsigned>(hdr_size), static_cast<unsigned>(hdr_stride));
    }
}

static void wrap_grass_821b40(::Ctx* c) {
    if (grass_any_enabled()) {
        g_mpf_check_calls_last.store(g_mpf_check_calls_this_frame.exchange(0, std::memory_order_relaxed),
                                     std::memory_order_relaxed);
    }
    if (c && c->x[0]) {
        apply_seam_mpf_grass_distance(c->x[0]);
    }
    if (g_orig_821b40) g_orig_821b40(c);
}

}  // namespace

namespace xc2::grass {

void arm_301(uint64_t main_base) {
    g_grass_main_base = main_base;
    if (g_orig_821b40) return;
    nxrt::extras::pbr_sync_toggles();
    xc2::gfx_enhance::sync_config();
    g_orig_821b40 = nxrt::fn_lookup(main_base + 0x821b40ull);
    if (g_orig_821b40) {
        nxrt::fn_register(main_base + 0x821b40ull, wrap_grass_821b40);
    }

    // Break the 40m stream-in / 60m stream-out hysteresis window on DrMdoCtlSeamMpf chunks:
    //  - inline 0x710082a928 (after w25=+40.0f, w26=-40.0f in DrMdoCtlSeamAll::reqReadMpf)
    //  - entry 0x7100892790 (DrMdoCtlSeamMpf::checkRead, right after f_710082a600 refreshes SEAM_MPFMAP_READ_CHECK)
    nxrt::hook_add_inline(main_base + 0x82a928ull, [](::Ctx* c, uint64_t, void*) {
        if (!c || !grass_any_enabled()) return;
        const float gs = grass_scale_for_pool(grass_requested_scale());
        if (gs <= 1.001f) return;
        const float eff_gs = grass_effective_scale(gs);
        const float load_d = std::clamp(40.0f * eff_gs, 40.0f, 360.0f);
        const float neg_load_d = -load_d;
        uint32_t pos_bits = 0, neg_bits = 0;
        std::memcpy(&pos_bits, &load_d, 4);
        std::memcpy(&neg_bits, &neg_load_d, 4);
        c->x[25] = static_cast<uint64_t>(pos_bits);
        c->x[26] = static_cast<uint64_t>(neg_bits);
    });

    nxrt::hook_add_entry(main_base + 0x892790ull, [](::Ctx*, uint64_t, void*) -> int {
        if (!grass_any_enabled()) return 0;
        g_mpf_check_calls_this_frame.fetch_add(1, std::memory_order_relaxed);
        const float gs = grass_scale_for_pool(grass_requested_scale());
        if (gs <= 1.001f) return 0;
        const uint64_t addr = g_grass_main_base + 0x0e8ecd0ull;
        if (!g_grass_main_base || !nxrt::mem::is_mapped(addr, 4)) return 0;
        float orig = 0.0f;
        std::memcpy(&orig, reinterpret_cast<const void*>(addr), 4);
        if (!std::isfinite(orig) || orig < 10.0f || orig > 300.0f) return 0;
        const float eff_gs = grass_effective_scale(gs);
        const float load_d = std::clamp(40.0f * eff_gs, 40.0f, 360.0f);
        const float unload_d = std::clamp((std::max)(orig * eff_gs, load_d + 40.0f), 40.5f, 400.0f);
        std::memcpy(reinterpret_cast<void*>(addr), &unload_d, 4);
        const int load_m = static_cast<int>(load_d);
        if (g_mpf_stream_last_load_m.exchange(load_m, std::memory_order_relaxed) != load_m) {
            NXLOG_I("xc2-lod", "MPF seam streaming expanded: load=%.0fm unload=%.0fm (orig=%.1fm, gs=%.2fx)",
                    load_d, unload_d, orig, gs);
        }
        return 0;
    });

    // With [pbr] world or [xc2] draw_distance grass on: add 48 MiB to the DrMdoCtlMpfAutoMgr grass instance pool and grow the visible list
    // ([mgr+15632]) 128 KiB -> 2 MiB, without disturbing the auxiliary offsets (+0x2e2000/+0x2e3e00).
    nxrt::hook_add_inline(main_base + 0x832528ull, [](::Ctx* c, uint64_t, void*) {
        g_tl_mpf_alloc_expanded = false;
        if (c && static_cast<uint32_t>(c->x[1]) == kMpfOrigAllocSize && grass_any_enabled()) {
            c->x[1] = static_cast<uint64_t>(kMpfOrigAllocSize + kMpfExpandedPoolBytes + kMpfExpandedVisListBytes);
            g_tl_mpf_alloc_expanded = true;
        }
    });

    nxrt::hook_add_inline(main_base + 0x832578ull, [](::Ctx* c, uint64_t, void*) {
        const bool expanded = g_tl_mpf_alloc_expanded;
        g_tl_mpf_alloc_expanded = false;
        if (!c || static_cast<uint32_t>(c->x[10]) != kMpfOrigPoolBytes) return;
        // A new manager: vanilla until the redirect below succeeds.
        g_mpf_pool_live.store(0, std::memory_order_relaxed);
        g_mpf_pool_bytes.store(kMpfOrigPoolBytes, std::memory_order_relaxed);
        if (!expanded) return;
        const uint64_t ptr_slot = c->x[19] + 0x3d28ULL;
        if (ptr_slot < 0x10000ull || !nxrt::mem::is_mapped(ptr_slot, 8)) return;
        uint64_t base_ptr = 0;
        std::memcpy(&base_ptr, reinterpret_cast<const void*>(ptr_slot), 8);
        const uint64_t big_pool = base_ptr + kMpfOrigAllocSize;
        const uint64_t big_vis = big_pool + kMpfExpandedPoolBytes;
        if (base_ptr < 0x10000ull ||
            !nxrt::mem::is_mapped(big_pool, kMpfExpandedPoolBytes + kMpfExpandedVisListBytes)) return;
        std::memcpy(reinterpret_cast<void*>(c->x[19] + 0xe8ULL), &big_pool, 8);
        std::memcpy(reinterpret_cast<void*>(c->x[19] + 0x3d10ULL), &big_vis, 8);
        c->x[8] = big_pool;
        c->x[10] = static_cast<uint64_t>(kMpfExpandedPoolBytes);
        g_mpf_pool_bytes.store(kMpfExpandedPoolBytes, std::memory_order_relaxed);
        g_mpf_pool_live.store(1, std::memory_order_relaxed);
        static std::atomic<bool> s_pool_logged{false};
        if (!s_pool_logged.exchange(true, std::memory_order_relaxed)) {
            NXLOG_I("xc2-lod", "DrMdoCtlMpfAutoMgr expanded: pool 2816 -> %u KiB (base=0x%llx), vis_list 128 -> %u KiB (base=0x%llx)",
                    kMpfExpandedPoolBytes / 1024u, static_cast<unsigned long long>(big_pool),
                    kMpfExpandedVisListBytes / 1024u, static_cast<unsigned long long>(big_vis));
        }
    });

    // 0x71007fdc70 (DrMdoCtlMpf::uploadFadeUbo) controls the 3m-70m grass-to-terrain shading/color blend
    // rather than cutting distant grass visibility; keep it vanilla so near grass is not darkened.

    // Grass blades (mode 3, sub-mode 0, 5 m cells): the game hard-codes their radius at 50 m and ignores the
    // layer distance, so they only follow the grass slider here. Sub-modes 1 and 2 use the layer distance.
    nxrt::hook_add_inline(main_base + 0x801e18ull, [](::Ctx* c, uint64_t, void*) {
        if (!c || !grass_any_enabled()) return;
        const uint32_t sub = static_cast<uint32_t>(c->x[5]);
        if (sub == 1u || sub == 2u) return;
        const float gs = grass_scale_for_pool(grass_requested_scale());
        if (gs <= 1.001f) return;
        const float r = std::clamp(50.0f * gs, 25.0f, kGrassBladeMaxRadius);
        c->v[8].f[0] = r;
        static std::atomic<int> s_last_r{-1};
        const int r_m = static_cast<int>(r);
        if (s_last_r.exchange(r_m, std::memory_order_relaxed) != r_m) {
            NXLOG_I("xc2-lod", "grass blade radius: 50m -> %.0fm (gs=%.2fx)", r, gs);
        }
    });

    // Multi-ring dense procedural grass inner radius (f_71008028a0 hardcodes 30.0f for KEEP, span base, and GENERATE).
    // Scaling only outer layers left a 30 m pop-in ring right in front of the camera.
    nxrt::hook_add_inline(main_base + 0x8029f8ull, [](::Ctx* c, uint64_t, void*) {
        if (!c || !grass_any_enabled()) {
            g_tl_grass_ring_inner = xc2::gfx_enhance::kVanillaRingInnerMeters;
            return;
        }
        const float gs = grass_scale_for_pool(grass_requested_scale());
        const float inner = xc2::gfx_enhance::compute_grass_ring_inner(c->v[14].f[0], gs);
        if (gs > xc2::gfx_enhance::kMultEpsilon) {
            c->v[12].f[0] = inner;
            static std::atomic<int> s_last_inner_m{-1};
            const int inner_m = static_cast<int>(inner);
            if (s_last_inner_m.exchange(inner_m, std::memory_order_relaxed) != inner_m) {
                NXLOG_I("xc2-lod", "multi-ring dense grass inner radius: 30m -> %.0fm (outer=%.0fm, gs=%.2fx)",
                        inner, c->v[14].f[0], gs);
            }
        }
        g_tl_grass_ring_inner = inner;
    });

    nxrt::hook_add_inline(main_base + 0x802aa4ull, [](::Ctx* c, uint64_t, void*) {
        if (!c || !grass_any_enabled()) return;
        if (grass_scale_for_pool(grass_requested_scale()) > xc2::gfx_enhance::kMultEpsilon) {
            c->v[0].f[0] = -c->v[12].f[0];
        }
    });

    nxrt::hook_add_inline(main_base + 0x803014ull, [](::Ctx* c, uint64_t, void*) {
        if (!c || !grass_any_enabled()) return;
        if (grass_scale_for_pool(grass_requested_scale()) > xc2::gfx_enhance::kMultEpsilon) {
            c->v[0].f[0] = g_tl_grass_ring_inner;
        }
    });

    // ScnObjMap foliage/clutter fade hook (applies live without MPF heap allocation).
    // Note: MEMD (0x7fdb24/0x8050ac/0x8052c0/0x805620) reads distances already scaled in
    // guest memory by apply_seam_mpf_grass_distance(), and MSMD (0x829a5c) thrashes its
    // 8-chunk cap against the fixed orig+100m stream-out in f_7100829890, so both are omitted.
    nxrt::hook_add_inline(main_base + 0x82e6fcull, [](::Ctx* c, uint64_t, void*) {
        if (!c || !grass_any_enabled()) return;
        const float gs = grass_requested_scale();
        if (gs > xc2::gfx_enhance::kMultEpsilon && c->v[0].f[0] > 0.0f &&
            c->v[0].f[0] < xc2::gfx_enhance::kSentinelDist) {
            c->v[0].f[0] *= gs;
        }
    });

    // Expand DrMdoCtlSeamMpf sub-tile slot pool from 10 slots to 256 (max 255 resident)
    // and scale its +-60m sub-tile stream-in/active box (s3 at 0x7100893d18) when grass enhancement is enabled.
    nxrt::hook_add_inline(main_base + 0x892408ull, [](::Ctx* c, uint64_t, void*) {
        g_tl_seam_subtile_expanded = false;
        if (!c || c->x[1] == 0 || c->x[1] >= 0x10000000ULL || !grass_any_enabled()) return;
        const uint64_t mpf_hdr = c->x[20];
        if (mpf_hdr < 0x10000ull || !nxrt::mem::is_mapped(mpf_hdr + 0x1cULL, 4)) return;
        int32_t off1c = 0;
        std::memcpy(&off1c, reinterpret_cast<const void*>(mpf_hdr + 0x1cULL), 4);
        if (off1c == 0) return;
        const uint64_t auto_hdr = static_cast<uint64_t>(static_cast<int64_t>(mpf_hdr) + off1c);
        if (auto_hdr < 0x10000ull || !nxrt::mem::is_mapped(auto_hdr + 0x5cULL, 4)) return;
        uint32_t off5c = 0;
        std::memcpy(&off5c, reinterpret_cast<const void*>(auto_hdr + 0x5cULL), 4);
        if (off5c != 0) {
            c->x[1] += kSeamSubtileAllocPad;
            g_tl_seam_subtile_expanded = true;
        }
    });

    nxrt::hook_add_inline(main_base + 0x89263cull, [](::Ctx* c, uint64_t, void*) {
        const bool expanded = g_tl_seam_subtile_expanded;
        g_tl_seam_subtile_expanded = false;
        if (!expanded || !c) return;
        const uint64_t node = c->x[19];
        if (node < 0x10000ull || !nxrt::mem::is_mapped(node + 0x78ULL, 0x50)) return;
        uint64_t orig_ptrs = 0, active_bm = 0;
        uint32_t bm_sz = 0;
        std::memcpy(&active_bm, reinterpret_cast<const void*>(node + 0x90ULL), 8);
        std::memcpy(&bm_sz, reinterpret_cast<const void*>(node + 0xa0ULL), 4);
        std::memcpy(&orig_ptrs, reinterpret_cast<const void*>(node + 0xb0ULL), 8);
        if (orig_ptrs == 0 || active_bm < 0x10000ull || bm_sz == 0 || bm_sz > 0x100000u) return;

        const uint64_t ext_base = (active_bm + static_cast<uint64_t>(bm_sz) + 31ULL) & ~31ULL;
        if (!nxrt::mem::is_mapped(ext_base, kSeamSubtilePoolBytes)) return;
        std::memset(reinterpret_cast<void*>(ext_base), 0, kSeamSubtilePoolBytes);

        const uint64_t structs_ptr = ext_base;
        const uint64_t ptrs_ptr    = ext_base + 0x7000ULL;
        const uint64_t handles_ptr = ext_base + 0x7800ULL;
        const uint64_t ids_ptr     = ext_base + 0x8000ULL;
        for (uint32_t i = 0; i < kSeamSubtileMaxSlots; ++i) {
            const uint64_t p = structs_ptr + static_cast<uint64_t>(i) * 0x70ULL;
            std::memcpy(reinterpret_cast<void*>(ptrs_ptr + static_cast<uint64_t>(i) * 8ULL), &p, 8);
        }
        std::memcpy(reinterpret_cast<void*>(node + 0x98ULL), &ids_ptr, 8);
        std::memcpy(reinterpret_cast<void*>(node + 0xa8ULL), &structs_ptr, 8);
        std::memcpy(reinterpret_cast<void*>(node + 0xb0ULL), &ptrs_ptr, 8);
        std::memcpy(reinterpret_cast<void*>(node + 0xb8ULL), &handles_ptr, 8);

        static std::atomic<bool> s_st_pool_logged{false};
        if (!s_st_pool_logged.exchange(true, std::memory_order_relaxed)) {
            NXLOG_I("xc2-lod", "DrMdoCtlSeamMpf sub-tile pool expanded: 10 -> 255 slots (node=0x%llx, ext=0x%llx)",
                    static_cast<unsigned long long>(node), static_cast<unsigned long long>(ext_base));
        }
    });

    nxrt::hook_add_inline(main_base + 0x893d1cull, [](::Ctx* c, uint64_t, void*) {
        if (!c || !grass_any_enabled() || !is_seam_mpf_subtile_pool_expanded(c->x[0])) return;
        const float orig_r = c->v[3].f[0];
        if (!std::isfinite(orig_r) || orig_r < 5.0f || orig_r > 300.0f) return;
        const float gs = grass_scale_for_pool(grass_requested_scale());
        if (gs <= 1.001f) return;
        const float eff_gs = grass_effective_scale(gs);
        const float step = c->v[4].f[0];
        const float max_safe_r = (std::isfinite(step) && step > 1.0f) ? (std::min)(480.0f, 5.0f * step) : 480.0f;
        const float margin = (gs > 1.01f) ? 40.0f : 0.0f;
        const float new_r = std::clamp(orig_r * eff_gs + margin, 30.0f, (std::max)(orig_r, max_safe_r));
        c->v[3].f[0] = new_r;
        static std::atomic<int> s_last_st_r_m{-1};
        const int rm = static_cast<int>(new_r);
        if (s_last_st_r_m.exchange(rm, std::memory_order_relaxed) != rm) {
            NXLOG_I("xc2-lod", "SeamMpf sub-tile active radius scaled: %.0fm -> %.0fm (grid_step=%.1fm, gs=%.2fx)",
                    orig_r, new_r, step, gs);
        }
    });

    nxrt::hook_add_inline(main_base + 0x893f10ull, [](::Ctx* c, uint64_t, void*) {
        if (!c || !grass_any_enabled() || !is_seam_mpf_subtile_pool_expanded(c->x[0])) return;
        if (static_cast<uint32_t>(c->x[20]) < (kSeamSubtileMaxSlots - 1u)) {
            c->x[20] = 0ULL;
        }
    });

    nxrt::hook_add_entry(main_base + 0x7fedc0ull, [](::Ctx* c, uint64_t, void*) -> int {
        if (c && c->x[0] && grass_any_enabled()) {
            evict_empty_mpf_auto_chunks(c->x[0]);
        }
        return 0;
    });

    if (g_orig_821b40) {
        NXLOG_I("xc2-lod", "hooked DrMdoCtlSeamAll::update (0x821b40) + seam streaming (0x82a928/0x892790) + gated 48MB grass pool/2MB vis_list (0x832528/0x832578) + sub-tile pool/box (0x892408/0x89263c/0x893d1c/0x893f10) + pos-cache evict (0x7fedc0) + multi-ring inner (0x8029f8/0x802aa4/0x803014) + ScnObjMap foliage fade (0x82e6fc) + blade radius (0x801e18) + vanilla grass color blend");
    }

    // #264/#265: f_71008d5a00(cfg) creates the main GPU dynamic dlmalloc pool (stock cfg[2] = 0x7200000 = 114 MiB,
    // automatically summed into the parent region before allocation). Because #184 expands DrMdo staging/VB from
    // this same pool by +37 MiB unconditionally, 4K (3840x2160) pre-rendered AV1 movies (3 x 11.87 MiB = 35.6 MiB
    // triple-buffered NV12 in f_710091eec0 -> f_71008d6120) ran out of pool space, returned NULL, and crashed in
    // memset(0, 0, 0x7e9000) at 0x7100719a5c. Expand the 114 MiB pool by +64 MiB -> 178 MiB (0xB200000).
    nxrt::hook_add_entry(main_base + 0x8d5a00ull, [](::Ctx* c, uint64_t, void*) -> int {
        if (!c || c->x[0] < 0x10000ull || !nxrt::mem::is_mapped(c->x[0], 16)) return 0;
        uint32_t pool_sz = 0;
        std::memcpy(&pool_sz, reinterpret_cast<const void*>(c->x[0] + 8ull), sizeof(pool_sz));
        if (pool_sz == 0x7200000u) {
            const uint32_t expanded = 0xB200000u;  // 178 MiB (+64 MiB over stock 114 MiB)
            std::memcpy(reinterpret_cast<void*>(c->x[0] + 8ull), &expanded, sizeof(expanded));
            NXLOG_I("xc2-lod", "GPU dynamic pool expanded: 114 MiB -> 178 MiB (+64 MiB headroom for #184 DrMdo + 4K AV1 movies, #264/#265)");
        }
        return 0;
    });

    // #184: DrMdo dynamic per-frame GPU staging buffer (f_7100873130, called once at renderer init
    // 0x71007d2a88 with x2=0x200 slots, x3=0x80000 (512 KiB/frame -> 1 MiB double-buffered), x4=0x200).
    // f_71008732a0 allocates from this ring buffer without bounds checks, so high grass_distance (>= 1.7x)
    // overflows the 512 KiB half-buffer into frame 1 (vertex corruption) and then into the adjacent GPU
    // dlmalloc chunk header (0xC0000005 crash in f_7100bd62c0). Expand unconditionally to 12x (6 MiB/frame,
    // 12 MiB double-buffered, 6144 slots) so live LOD toggling at runtime is also safe with zero stock overhead.
    nxrt::hook_add_entry(main_base + 0x873130ull, [](::Ctx* c, uint64_t, void*) -> int {
        if (!c) return 0;
        if (static_cast<uint32_t>(c->x[2]) == 0x200u &&
            static_cast<uint32_t>(c->x[3]) == 0x80000u &&
            static_cast<uint32_t>(c->x[4]) == 0x200u) {
            c->x[2] = 0x1800ull;   // 6144 entries (was 512; fits int16_t handle)
            c->x[3] = 0x600000ull; // 6 MiB/frame -> 12 MiB double-buffered (was 512 KiB -> 1 MiB)
            c->x[4] = 0x1800ull;   // 6144 entries (was 512)
            NXLOG_I("xc2-lod", "DrMdo dynamic GPU staging buffer expanded: 512 KiB/512 slots -> 6144 KiB/6144 slots (12 MiB double-buffered) (#184)");
        }
        return 0;
    });

    // #184 part 2: DrMdo dynamic per-frame GPU vertex buffer (f_7100836440 -> f_71008ef840, sibling right
    // before f_7100873130 in GPU pool 0x308BC81000). Stock size is 0x600000 (6 MiB total = 3 MiB/frame).
    // Used by grass/foliage vertex builders (0x806674..0x817998); at high grass_distance (>= 1.7x), exceeding
    // 3 MiB/frame overwrites the opposite frame's vertex buffer causing severe vertex explosion. Expand 6 MiB
    // -> 32 MiB (16 MiB/frame, 5.3x stock) unconditionally.
    nxrt::hook_add_entry(main_base + 0x8ef840ull, [](::Ctx* c, uint64_t, void*) -> int {
        if (!c) return 0;
        if (static_cast<uint32_t>(c->x[1]) == 0x600000u) {
            c->x[1] = 0x2000000ull; // 32 MiB total (16 MiB/frame)
            NXLOG_I("xc2-lod", "DrMdo dynamic GPU vertex buffer expanded: 6 MiB (3 MiB/frame) -> 32 MiB (16 MiB/frame) (#184)");
        }
        return 0;
    });

    // #184 part 3: Grass VB uint16_t total_instances overflow guard (helpers defined above wrap_teardown_821b40).
    nxrt::hook_add_entry(main_base + 0x7fe2a0ull, [](::Ctx* c, uint64_t, void*) -> int {
        if (!c || !grass_overflow_guard_needed() || c->x[0] < 0x10000ull || !nxrt::mem::is_mapped(c->x[0] + 1460ull, 44)) return 0;
        int32_t n_types = 0;
        uint64_t grass_mgr = 0;
        std::memcpy(&n_types, reinterpret_cast<const void*>(c->x[0] + 1460ull), 4);
        std::memcpy(&grass_mgr, reinterpret_cast<const void*>(c->x[0] + 1496ull), 8);
        if (n_types <= 0 || n_types > 2048 || grass_mgr < 0x10000ull || !nxrt::mem::is_mapped(grass_mgr + 32ull, 8)) return 0;
        uint64_t entries = 0;
        std::memcpy(&entries, reinterpret_cast<const void*>(grass_mgr + 32ull), 8);
        if (entries < 0x10000ull) return 0;
        for (int32_t i = 0; i < n_types; ++i) {
            grass_fix_zero_wrap(entries + (static_cast<uint64_t>(i) << 6));
        }
        return 0;
    });

    nxrt::hook_add_entry(main_base + 0x7fe620ull, [](::Ctx* c, uint64_t, void*) -> int {
        if (!c || !grass_overflow_guard_needed() || c->x[0] < 0x10000ull || !nxrt::mem::is_mapped(c->x[0] + 32ull, 8)) return 0;
        const int32_t idx = static_cast<int32_t>(static_cast<uint32_t>(c->x[1]));
        if (idx < 0 || idx > 2048) return 0;
        uint64_t entries = 0;
        std::memcpy(&entries, reinterpret_cast<const void*>(c->x[0] + 32ull), 8);
        if (entries >= 0x10000ull) {
            grass_fix_zero_wrap(entries + (static_cast<uint64_t>(idx) << 6));
        }
        return 0;
    });

    nxrt::hook_add_entry(main_base + 0x806600ull, [](::Ctx* c, uint64_t, void*) -> int {
        grass_builder_enter(c, 56u, false);
        return 0;
    });
    nxrt::hook_add_entry(main_base + 0x8073c0ull, [](::Ctx* c, uint64_t, void*) -> int {
        grass_builder_enter(c, 24u, false);
        return 0;
    });
    nxrt::hook_add_entry(main_base + 0x8080a0ull, [](::Ctx* c, uint64_t, void*) -> int {
        grass_builder_enter(c, 56u, true);
        return 0;
    });
    nxrt::hook_add_entry(main_base + 0x809de0ull, [](::Ctx* c, uint64_t, void*) -> int {
        grass_builder_enter(c, 24u, true);
        return 0;
    });

    nxrt::hook_add_inline(main_base + 0x8068d8ull, [](::Ctx* c, uint64_t, void*) {
        grass_patch_cursor_reg(c, 9, "806600-merged");
    });
    nxrt::hook_add_inline(main_base + 0x806ce4ull, [](::Ctx* c, uint64_t, void*) {
        grass_patch_cursor_reg(c, 8, "806600-bucket");
    });
    nxrt::hook_add_inline(main_base + 0x8078b4ull, [](::Ctx* c, uint64_t, void*) {
        grass_patch_cursor_reg(c, 8, "8073c0-bucket");
    });
    nxrt::hook_add_inline(main_base + 0x807abcull, [](::Ctx* c, uint64_t, void*) {
        grass_patch_cursor_reg(c, 10, "8073c0-merged");
    });
    nxrt::hook_add_inline(main_base + 0x8084a0ull, [](::Ctx* c, uint64_t, void*) {
        grass_patch_cursor_reg(c, 9, "8080a0");
    });
    nxrt::hook_add_inline(main_base + 0x80a0e8ull, [](::Ctx* c, uint64_t, void*) {
        grass_patch_cursor_reg(c, 9, "809de0");
    });

    nxrt::hook_add_inline(main_base + 0x7fe354ull, [](::Ctx*, uint64_t, void*) {
        grass_builder_post();
    });
    nxrt::hook_add_inline(main_base + 0x892af0ull, [](::Ctx*, uint64_t, void*) {
        grass_builder_post();
    });
    NXLOG_I("xc2-lod", "installed grass VB uint16 overflow guard (7fe2a0/7fe620 + 806600/8073c0/8080a0/809de0) (#184)");
}

}  // namespace xc2::grass
