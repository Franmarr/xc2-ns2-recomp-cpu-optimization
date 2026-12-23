// SPDX-License-Identifier: GPL-3.0-or-later
// Optional Model LOD, Procedural Grass Distance, and Town-Safe NPC Pop-In Enhancements for XC2 (Switch 2 Edition 3.0.1).
#include "xc2_gfx_enhance.h"
#include "xc2_gfx_enhance_logic.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include "nxrt/config.h"
#include "nxrt/extras.h"
#include "nxrt/hooks.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"
#include "play_types.h"

namespace xc2::gfx_enhance {
namespace {

struct AtomicConfig {
    std::atomic<bool> draw_distance{false};
    std::atomic<float> lod_dist_mult{3.0f};
    std::atomic<bool> lod_smart_cap{true};
    std::atomic<bool> lod_affect_shadow{false};
    std::atomic<float> npc_dist_mult{1.0f};
    std::atomic<bool> npc_pool_guard{true};
};

AtomicConfig g_cfg;
std::mutex g_hook_mu;
uint64_t g_main_base = 0;
std::vector<uint32_t> g_lod_hooks;
std::vector<uint32_t> g_npc_hooks;
std::atomic<uint64_t> g_last_config_gen{0};
std::atomic<int> g_last_world_lod{-1};

constexpr uint64_t kNpcS3Sites[] = {
    0x67ea20ULL, 0x67eb50ULL, 0x67ec80ULL, 0x67edb0ULL,
    0x687d28ULL, 0x687e4cULL, 0x68188cULL, 0x681e88ULL,
    0x69e904ULL, 0x69eb64ULL, 0x6a7bf0ULL, 0x6a7cb4ULL, 0x6a7e04ULL,
    0x67012cULL, 0x6762b4ULL, 0x676390ULL, 0x6802c0ULL, 0x680420ULL,
    0x6824e0ULL, 0x6949fcULL, 0x694d30ULL, 0x69708cULL, 0x697238ULL,
    0x6a1454ULL, 0x6a8d6cULL, 0x6a9088ULL,
};
constexpr uint64_t kNpcS1Sites[] = {
    0x67ea48ULL, 0x67eb78ULL, 0x67eca8ULL, 0x67edd8ULL,
    0x687d3cULL, 0x687e60ULL, 0x687f58ULL, 0x6818a0ULL, 0x681e9cULL,
    0x69e918ULL, 0x69eb8cULL, 0x6a7c04ULL, 0x6a7cc8ULL, 0x6a7e18ULL,
    0x670154ULL, 0x6762c8ULL, 0x6763a4ULL, 0x6802e8ULL, 0x680448ULL,
    0x6824f4ULL, 0x694a24ULL, 0x694d58ULL, 0x6970b4ULL, 0x697260ULL,
    0x6a1468ULL, 0x6a8d80ULL, 0x6a909cULL,
};

Config load_snapshot() {
    Config c;
    c.draw_distance = g_cfg.draw_distance.load(std::memory_order_relaxed);
    c.lod_dist_mult = g_cfg.lod_dist_mult.load(std::memory_order_relaxed);
    c.lod_smart_cap = g_cfg.lod_smart_cap.load(std::memory_order_relaxed);
    c.lod_affect_shadow = g_cfg.lod_affect_shadow.load(std::memory_order_relaxed);
    c.npc_dist_mult = g_cfg.npc_dist_mult.load(std::memory_order_relaxed);
    c.npc_pool_guard = g_cfg.npc_pool_guard.load(std::memory_order_relaxed);
    return c;
}

Config read_config_from_ini() {
    Config c;
    // Unified Layer-2B LOD switch: [pbr] master + [pbr] lod (or legacy [pbr] world); fall back to legacy
    // [xc2] draw_distance only when none of those [pbr] keys are present in nxrt.ini.
    const bool world_on = nxrt::extras::world_lod_enabled();
    const bool world_explicit = !nxrt::config_get_str("pbr", "master", "").empty()
                             || !nxrt::config_get_str("pbr", "lod", "").empty()
                             || !nxrt::config_get_str("pbr", "world", "").empty();
    c.draw_distance = world_explicit ? world_on : (world_on || nxrt::config_get_bool("xc2", "draw_distance", false));
    c.lod_dist_mult = static_cast<float>(nxrt::config_get_double("xc2", "lod_dist_mult", 3.0));
    c.lod_smart_cap = nxrt::config_get_bool("xc2", "lod_smart_cap", true);
    c.lod_affect_shadow = nxrt::config_get_bool("xc2", "lod_affect_shadow", false);
    c.npc_dist_mult = static_cast<float>(nxrt::config_get_double("xc2", "npc_dist_mult", 1.0));
    c.npc_pool_guard = nxrt::config_get_bool("xc2", "npc_pool_guard", true);
    return sanitize_config(c);
}

void store_config(const Config& c) {
    g_cfg.draw_distance.store(c.draw_distance, std::memory_order_relaxed);
    g_cfg.lod_dist_mult.store(c.lod_dist_mult, std::memory_order_relaxed);
    g_cfg.lod_smart_cap.store(c.lod_smart_cap, std::memory_order_relaxed);
    g_cfg.lod_affect_shadow.store(c.lod_affect_shadow, std::memory_order_relaxed);
    g_cfg.npc_dist_mult.store(c.npc_dist_mult, std::memory_order_relaxed);
    g_cfg.npc_pool_guard.store(c.npc_pool_guard, std::memory_order_relaxed);
}

// ---- Model / Prop / Static Map LOD hooks ----------------------------------------------------------------------------

void hook_lod_simd_v2_sq(::Ctx* c, uint64_t, void*) {
    if (!g_cfg.draw_distance.load(std::memory_order_relaxed)) return;
    const Config cfg = load_snapshot();
    const float m = cfg.lod_dist_mult;
    if (m > kMultEpsilon && c->v[2].f[0] > 0.0f && c->v[2].f[0] < kSentinelDist) {
        c->v[2].f[0] *= (m * m);
    }
}

void hook_lod_bvh_sq(::Ctx* c, uint64_t, void*) {
    if (!g_cfg.draw_distance.load(std::memory_order_relaxed)) return;
    const Config cfg = load_snapshot();
    const float m = cfg.lod_dist_mult;
    c->v[2].f[0] = scale_map_lod_dist_sq(c->v[2].f[0], m, cfg.lod_smart_cap);
}

void hook_lod_reg_lin(::Ctx* c, uint64_t, void* user) {
    if (!g_cfg.draw_distance.load(std::memory_order_relaxed)) return;
    const Config cfg = load_snapshot();
    const float m = cfg.lod_dist_mult;
    const int vreg = static_cast<int>(reinterpret_cast<uintptr_t>(user));
    if (m > kMultEpsilon && c->v[vreg].f[0] > 0.0f && c->v[vreg].f[0] < kSentinelDist) {
        c->v[vreg].f[0] *= m;
    }
}

void hook_lod_map_smart(::Ctx* c, uint64_t, void* user) {
    if (!g_cfg.draw_distance.load(std::memory_order_relaxed)) return;
    const Config cfg = load_snapshot();
    const float m = cfg.lod_dist_mult;
    const int vreg = static_cast<int>(reinterpret_cast<uintptr_t>(user));
    c->v[vreg].f[0] = scale_map_lod_dist(c->v[vreg].f[0], m, cfg.lod_smart_cap);
}

void hook_lod_shadow_pass(::Ctx* c, uint64_t, void*) {
    if (!g_cfg.draw_distance.load(std::memory_order_relaxed) ||
        !g_cfg.lod_affect_shadow.load(std::memory_order_relaxed)) return;
    const Config cfg = load_snapshot();
    c->v[0].f[0] = scale_map_lod_dist(c->v[0].f[0], cfg.lod_dist_mult, cfg.lod_smart_cap);
}

void hook_lod_stream_v0(::Ctx* c, uint64_t, void*) {
    if (!g_cfg.draw_distance.load(std::memory_order_relaxed)) return;
    const Config cfg = load_snapshot();
    const float m = cfg.lod_dist_mult;
    if (m > kMultEpsilon && c->v[0].f[0] > 0.0f && c->v[0].f[0] < kSentinelDist) {
        c->v[0].f[0] *= (m > kStreamMaxMult) ? kStreamMaxMult : m;
    }
}

// ---- NPC / Crowd / Field Entity Pop-In hooks ------------------------------------------------------------------------

void hook_npc_pop_thresh(::Ctx* c, uint64_t addr, void* user) {
    if (!g_cfg.draw_distance.load(std::memory_order_relaxed)) return;
    const Config cfg = load_snapshot();
    const uint64_t packed = reinterpret_cast<uintptr_t>(user);
    const int vreg = static_cast<int>(packed & 0xFFu);
    const auto kind = static_cast<NpcPopKind>((packed >> 8) & 0xFFu);
    (void)addr;
    const float m = effective_npc_mult(cfg, kind);
    if (m > kMultEpsilon && c->v[vreg].f[0] > 0.0f && c->v[vreg].f[0] < kSentinelDist) {
        c->v[vreg].f[0] *= (m * m);
    }
}

uint32_t arm_npc_site(uint64_t main_base, uint64_t rva, int vreg) {
    const NpcPopKind kind = classify_npc_pop_rva(rva);
    const uintptr_t packed = static_cast<uintptr_t>((static_cast<uint32_t>(kind) << 8) | static_cast<uint32_t>(vreg));
    return nxrt::hook_add_inline(main_base + rva, hook_npc_pop_thresh, reinterpret_cast<void*>(packed));
}

// Registers the 11 LOD hooks only when draw_distance is on, and the 53 NPC hooks only when npc_dist_mult > 1.0x.
// When disabled (the default), zero inline hooks fire on every scene-graph / actor-culling iteration.
void apply_hooks_locked(const Config& c) {
    if (!g_main_base) return;
    const bool want_lod = c.draw_distance;
    const bool want_npc = c.draw_distance && c.npc_dist_mult > kMultEpsilon;

    if (want_lod && g_lod_hooks.empty()) {
        g_lod_hooks.reserve(11);
        g_lod_hooks.push_back(nxrt::hook_add_inline(g_main_base + 0x817270ULL, hook_lod_simd_v2_sq));
        g_lod_hooks.push_back(nxrt::hook_add_inline(g_main_base + 0x819210ULL, hook_lod_simd_v2_sq));
        g_lod_hooks.push_back(nxrt::hook_add_inline(g_main_base + 0x88e8d0ULL, hook_lod_bvh_sq));
        g_lod_hooks.push_back(nxrt::hook_add_inline(g_main_base + 0x8173c4ULL, hook_lod_reg_lin, reinterpret_cast<void*>(8)));
        g_lod_hooks.push_back(nxrt::hook_add_inline(g_main_base + 0x8193e4ULL, hook_lod_reg_lin, reinterpret_cast<void*>(1)));
        g_lod_hooks.push_back(nxrt::hook_add_inline(g_main_base + 0x81d290ULL, hook_lod_reg_lin, reinterpret_cast<void*>(2)));
        g_lod_hooks.push_back(nxrt::hook_add_inline(g_main_base + 0x812e14ULL, hook_lod_reg_lin, reinterpret_cast<void*>(11)));
        g_lod_hooks.push_back(nxrt::hook_add_inline(g_main_base + 0x88ea68ULL, hook_lod_map_smart, reinterpret_cast<void*>(8)));
        g_lod_hooks.push_back(nxrt::hook_add_inline(g_main_base + 0x890b38ULL, hook_lod_map_smart, reinterpret_cast<void*>(2)));
        g_lod_hooks.push_back(nxrt::hook_add_inline(g_main_base + 0x88f910ULL, hook_lod_shadow_pass));
        g_lod_hooks.push_back(nxrt::hook_add_inline(g_main_base + 0x828ab4ULL, hook_lod_stream_v0));
    } else if (!want_lod && !g_lod_hooks.empty()) {
        for (uint32_t id : g_lod_hooks) {
            if (id) nxrt::hook_remove(id);
        }
        g_lod_hooks.clear();
    }

    if (want_npc && g_npc_hooks.empty()) {
        g_npc_hooks.reserve(sizeof(kNpcS3Sites) / sizeof(kNpcS3Sites[0]) +
                            sizeof(kNpcS1Sites) / sizeof(kNpcS1Sites[0]));
        for (uint64_t rva : kNpcS3Sites) g_npc_hooks.push_back(arm_npc_site(g_main_base, rva, 3));
        for (uint64_t rva : kNpcS1Sites) g_npc_hooks.push_back(arm_npc_site(g_main_base, rva, 1));
    } else if (!want_npc && !g_npc_hooks.empty()) {
        for (uint32_t id : g_npc_hooks) {
            if (id) nxrt::hook_remove(id);
        }
        g_npc_hooks.clear();
    }
}

constexpr nxrt::play::GameChoiceOption kLodMultOpts[] = {
    {"3.0", "3.0x（默认）", "3.0x (default)"},
    {"1.0", "1.0x（原版）", "1.0x (stock)"},
    {"1.5", "1.5x", "1.5x"},
    {"2.0", "2.0x", "2.0x"},
    {"4.0", "4.0x", "4.0x"},
    {"5.0", "5.0x（最高）", "5.0x (max)"},
};
constexpr nxrt::play::GameChoiceOption kLodCapOpts[] = {
    {"true", "开启（推荐，360m 上限）", "On (recommended, 360 m cap)"},
    {"false", "关闭（无上限）", "Off (uncapped)"},
};
constexpr nxrt::play::GameChoiceOption kLodShadowOpts[] = {
    {"false", "关闭（推荐）", "Off (recommended)"},
    {"true", "开启（较耗 GPU/CPU）", "On (heavier GPU/CPU)"},
};
constexpr nxrt::play::GameChoiceOption kNpcMultOpts[] = {
    {"1.0", "1.0x（原版，最稳）", "1.0x (stock, safest)"},
    {"1.5", "1.5x", "1.5x"},
    {"2.0", "2.0x", "2.0x"},
    {"3.0", "3.0x", "3.0x"},
    {"4.0", "4.0x（最高）", "4.0x (max)"},
};
constexpr nxrt::play::GameChoiceOption kNpcGuardOpts[] = {
    {"true", "开启（推荐，保护任务 NPC/怪物池）", "On (recommended, protects quest/UM pools)"},
    {"false", "关闭（全部按倍率放大）", "Off (scale all actors)"},
};

constexpr nxrt::play::GameChoice kDrawDistanceChoices[] = {
    {
        "draw_lod_mult", "xc2", "lod_dist_mult", "world",
        "模型与地形 LOD 倍率", "Model & map LOD multiplier",
        "缩放建筑、地形道具与 ScnObjMap 的细节切换和剔除距离。写入 [xc2] lod_dist_mult，实时生效。",
        "Scales model, prop, and ScnObjMap LOD/cull distances. Writes [xc2] lod_dist_mult; applies live.",
        kLodMultOpts, static_cast<unsigned>(sizeof(kLodMultOpts) / sizeof(kLodMultOpts[0])),
    },
    {
        "draw_lod_cap", "xc2", "lod_smart_cap", "world",
        "360 米远景防过载上限", "360 m smart horizon cap",
        "限制 ScnObjMap 远景网格放大后不超过 360 米（原本就更远的保持原版距离），防止城镇卡顿。写入 [xc2] lod_smart_cap，实时生效。",
        "Caps scaled ScnObjMap LOD thresholds at 360 m (already farther chunks stay stock) to avoid town/horizon overload. Writes [xc2] lod_smart_cap; applies live.",
        kLodCapOpts, static_cast<unsigned>(sizeof(kLodCapOpts) / sizeof(kLodCapOpts[0])),
    },
    {
        "draw_lod_shw", "xc2", "lod_affect_shadow", "world",
        "阴影通道同步提高 LOD", "Scale shadow-pass LOD",
        "同时放大 ScnObjMap 阴影级联通道的几何 LOD 距离，主城场景 GPU/CPU 开销较大。写入 [xc2] lod_affect_shadow，实时生效。",
        "Also scales the ScnObjMap shadow-cascade geometry LOD pass (heavier GPU/CPU cost in towns). Writes [xc2] lod_affect_shadow; applies live.",
        kLodShadowOpts, static_cast<unsigned>(sizeof(kLodShadowOpts) / sizeof(kLodShadowOpts[0])),
    },
    {
        "draw_npc_mult", "xc2", "npc_dist_mult", "world",
        "NPC 与怪物刷新距离", "NPC & entity spawn distance",
        "调整 NPC、路人与野外实体的刷新/消失距离。超过 1.0x 可能在大型城镇/野外增加对象池占用，建议配合下方对象池保护使用。写入 [xc2] npc_dist_mult，实时生效。",
        "Scales NPC, crowd, and field-entity spawn/despawn distances. Values above 1.0x increase actor-pool usage; keep pool guard enabled for safety. Writes [xc2] npc_dist_mult; applies live.",
        kNpcMultOpts, static_cast<unsigned>(sizeof(kNpcMultOpts) / sizeof(kNpcMultOpts[0])),
    },
    {
        "draw_npc_guard", "xc2", "npc_pool_guard", "world",
        "城镇/野外对象池保护", "Actor pool guard",
        "当刷新距离 > 1.0x 时，保持野外怪/具名怪/任务实体为原版 1.0x、路人限制在 1.25x，仅对命名 NPC 完整放大，防止对象池耗尽导致任务怪/NPC 刷不出。写入 [xc2] npc_pool_guard，实时生效。",
        "When NPC distance > 1.0x, keeps field entities/enemies/Unique Monsters at 1.0x and caps background crowd NPCs at 1.25x while scaling named NPCs in full, preventing actor-pool exhaustion. Writes [xc2] npc_pool_guard; applies live.",
        kNpcGuardOpts, static_cast<unsigned>(sizeof(kNpcGuardOpts) / sizeof(kNpcGuardOpts[0])),
    },
};

}  // namespace

void sync_config() {
    const uint64_t cgen = nxrt::config_generation();
    const int wlod = nxrt::extras::world_lod_enabled() ? 1 : 0;
    if (cgen == g_last_config_gen.load(std::memory_order_acquire) &&
        wlod == g_last_world_lod.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_hook_mu);
    const uint64_t cur_gen = nxrt::config_generation();
    const int cur_wlod = nxrt::extras::world_lod_enabled() ? 1 : 0;
    const Config c = read_config_from_ini();
    store_config(c);
    apply_hooks_locked(c);
    g_last_world_lod.store(cur_wlod, std::memory_order_release);
    g_last_config_gen.store(cur_gen, std::memory_order_release);
}

bool draw_distance_enabled() {
    return g_cfg.draw_distance.load(std::memory_order_relaxed);
}

const nxrt::play::GameChoice* f1_choices(unsigned* count) {
    if (count) *count = static_cast<unsigned>(sizeof(kDrawDistanceChoices) / sizeof(kDrawDistanceChoices[0]));
    return kDrawDistanceChoices;
}

void arm_301(uint64_t main_base) {
    Config c;
    {
        std::lock_guard<std::mutex> lk(g_hook_mu);
        g_main_base = main_base;
        const uint64_t cur_gen = nxrt::config_generation();
        const int cur_wlod = nxrt::extras::world_lod_enabled() ? 1 : 0;
        c = read_config_from_ini();
        store_config(c);
        apply_hooks_locked(c);
        g_last_world_lod.store(cur_wlod, std::memory_order_release);
        g_last_config_gen.store(cur_gen, std::memory_order_release);
    }

    NXLOG_I("gfx_enh", "world_lod=%s (lod=%.2fx, smart_cap=%d, lod_shadow=%d, npc=%.2fx, pool_guard=%d)",
            c.draw_distance ? "on" : "off", c.lod_dist_mult, c.lod_smart_cap ? 1 : 0,
            c.lod_affect_shadow ? 1 : 0, c.npc_dist_mult, c.npc_pool_guard ? 1 : 0);
}

}  // namespace xc2::gfx_enhance
