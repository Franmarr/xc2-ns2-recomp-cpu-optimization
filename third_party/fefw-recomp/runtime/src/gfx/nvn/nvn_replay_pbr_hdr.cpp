// SPDX-License-Identifier: GPL-3.0-or-later
// PBR lighting, HDR tonemap/highlight, scene/temporal upscaler, vanilla Bloom source scaling,
// CSM depth-bias adaptation, and render-thread scene camera/depth capture hooks extracted from nvn_replay.cpp.
// Render thread only.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <vector>

#include "nxrt/extras.h"
#include "nxrt/log.h"
#include "extras/fsr1_spatial.h"
#include "extras/hdr_live.h"
#include "extras/hdr_nvn.h"
#include "extras/live_snapshot.h"
#include "extras/pbr_lighting.h"
#include "extras/spatial_upscaler.h"
#include "extras/temporal.h"
#include "nvn_replay_hooks.h"

namespace nxrt::nvn::be::gpu {
namespace {

constexpr const char* kTag = "nvn.replay";

Texture* g_su_tex = nullptr;                 // scene upscaler / PBR override (S14), see replay_scene_upscale_for_draw
VkImageView g_su_view = VK_NULL_HANDLE;
Ref<Texture> g_tsr_depth;                    // temporal upscaling: G-buffer depth target that gave this frame's camera
Ref<Texture> g_scene_depth;                  // latest 3D G-buffer depth target for read-only overlay occlusion (nav ribbon)
int g_scene_depth_mode = 0;                  // 0=fwd [0,1], 1=rev [0,1], 2=fwd [-1,1], 3=rev [-1,1]
bool g_scene_vp_valid = false;               // render-thread same-frame unjittered scene VP for 3D nav overlay
bool g_scene_vp_captured = false;
uint32_t g_scene_vp_w = 0, g_scene_vp_h = 0;
float g_scene_vp[16] = {};

Ref<Texture> g_pbr_col, g_pbr_etc, g_pbr_nom, g_pbr_vel, g_pbr_depth;
Ref<Texture> g_pbr_shadow_mask;
Ref<Texture> g_pbr_csm_tex[4];
Ref<Texture> g_pbr_hdr_rt0, g_pbr_hdr_rt1;
uint32_t g_pbr_csm_bindings[4] = {};
uint32_t g_pbr_csm_count = 0;
int g_pbr_depth_mode = 0;
bool g_pbr_gbuf_seen = false;
bool g_pbr_gbuf_cam_captured = false;
bool g_pbr_gbuf_dirty_after_capture = false;
int g_pbr_late_depth_mode = 0;               // 0=none, 1=generic depth-writing foreground, 2=includes Cloud Sea
bool g_pbr_deferred_seen = false;            // native DrShdLgtClustered pass_kind=6 draws observed this frame
uint32_t g_pbr_deferred_draws = 0;
bool g_pbr_surface_done = false;             // Stage 1 (#2409 post-deferred) surface PBR already ran this frame
// Phase B3: render-thread zero-skew native DrShdLgtClustered capture (cleared each frame & on shutdown).
struct DeferredTexCap {
    Ref<Texture> tex;
    ViewRequest req;
};
uint32_t g_pbr_def_class_flags = 0;
bool g_pbr_def_c3_valid = false;
bool g_pbr_def_cluster_valid = false;
bool g_pbr_def_sub_valid = false;
float g_pbr_def_c3[29 * 4] = {};
extras::PbrClusterLightsBlob g_pbr_def_cluster_main;
extras::PbrClusterLightsBlob g_pbr_def_cluster_sub;
DeferredTexCap g_pbr_def_tex[extras::PbrDeferredCapture::kTexCount];
extras::CaptureStatus g_pbr_capture;
bool g_pbr_shadow_mask_seen = false;
// Source-level vanilla Bloom scaling (zero shader patches; preserves temporal extract history & sun god-rays):
// Armed after bright-pass extract FS (931dc23486c3f879 / 60e9f029daba9f13), consumed by the very first separable blur
// pass FS (7f43f36e5aa00367) via dynamic VK_BLEND_FACTOR_CONSTANT_COLOR * src + ZERO * dst.
bool g_vanilla_bloom_pending = false;
float g_vanilla_bloom_draw_scale = -1.0f;
// Live native Auto-Exposure / Bloom UBO capture from 931dc23486c3f879/60e9f029daba9f13 fp_c3[18..19]
// (used to run Soft Bloom in exposure-adapted space across dark caverns like Uraya and bright daytime plains).
float g_pbr_bloom_exp = 0.0f;
float g_pbr_last_bloom_exp = 0.0f;
float g_pbr_bloom_thresh = 0.0f;
float g_pbr_bloom_rt1_mul = 0.0f;
float g_pbr_dof_step_uv = 0.0f;
bool g_pbr_waterfall_active = false;
uint32_t g_pbr_waterfall_batch_draws = 0;
uint32_t g_pbr_waterfall_total_draws = 0;
uint32_t g_pbr_waterfall_batches = 0;
bool g_pbr_shadow_mask_captured = false;
uint32_t g_pbr_frame = 0;
uint32_t g_pbr_gbuf_draws = 0;
uint32_t g_pbr_gbuf_draws_after = 0;
uint64_t g_tsr_frame = 0;                    // temporal upscaling: tone-map draws so far (the jitter phase of the frame being drawn)

// §1122 Phase 1.5: Semantic Material ID table (work/scene_scan/semantic_mat.bin) + O(1) tex_id cache + slot-7 R8_UINT RT.
#pragma pack(push, 1)
struct SemanticMatDiskHeader {
    char magic[4];
    uint32_t version;
    uint32_t count;
    uint32_t reserved;
};
struct SemanticMatDiskEntry {
    uint64_t hash;
    uint8_t sem_id;
    uint8_t conf;
    uint16_t flags;   // bit0=char_model, bit1=non_albedo_map, bit2=foliage_src, bit3=emissive_hint
};
#pragma pack(pop)
static_assert(sizeof(SemanticMatDiskHeader) == 16);
static_assert(sizeof(SemanticMatDiskEntry) == 12);

struct SemanticTexHit {
    uint8_t sem_id = 0;
    uint8_t conf = 0;
    uint16_t flags = 0;
};

bool g_sem_table_tried = false;
std::vector<SemanticMatDiskEntry> g_sem_table;
std::unordered_map<uint32_t, SemanticTexHit> g_sem_tex_cache;
gfx::Image g_pbr_sem_img;
VkImageLayout g_pbr_sem_layout = VK_IMAGE_LAYOUT_UNDEFINED;
uint32_t g_pbr_sem_w = 0, g_pbr_sem_h = 0;
bool g_pbr_sem_used_this_frame = false;

void sem_transition(VkCommandBuffer cb, VkImageLayout new_layout) {
    if (!g_pbr_sem_img || g_pbr_sem_layout == new_layout) return;
    VkImageMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.oldLayout = g_pbr_sem_layout;
    mb.newLayout = new_layout;
    mb.srcQueueFamilyIndex = mb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    mb.image = g_pbr_sem_img.image;
    mb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb, &di);
    g_pbr_sem_layout = new_layout;
}

void ensure_sem_table_loaded() {
    if (g_sem_table_tried) return;
    g_sem_table_tried = true;
    const std::string resolved = extras::pbr_semantic_mat_path();
    const std::string primary = replay_workbench_scene_scan_file("semantic_mat.bin");
    const std::filesystem::path candidates[] = {
        std::filesystem::path(resolved),
        std::filesystem::path(primary),
        std::filesystem::path("semantic_mat.bin"),
        std::filesystem::path("data/semantic_mat.bin"),
        std::filesystem::path("scene_scan/semantic_mat.bin"),
        std::filesystem::path("work/scene_scan/semantic_mat.bin"),
        std::filesystem::path("../work/scene_scan/semantic_mat.bin"),
        std::filesystem::path("../../work/scene_scan/semantic_mat.bin"),
        std::filesystem::path("../../../work/scene_scan/semantic_mat.bin"),
    };
    std::error_code ec;
    for (const auto& p : candidates) {
        if (p.empty() || !std::filesystem::is_regular_file(p, ec)) continue;
        std::ifstream f(p, std::ios::binary);
        if (!f) continue;
        SemanticMatDiskHeader hdr{};
        if (!f.read(reinterpret_cast<char*>(&hdr), sizeof hdr)) continue;
        if (std::memcmp(hdr.magic, "XCSM", 4) != 0 || hdr.version != 1u || hdr.count == 0u || hdr.count > 1000000u) continue;
        std::vector<SemanticMatDiskEntry> entries(hdr.count);
        if (!f.read(reinterpret_cast<char*>(entries.data()), static_cast<std::streamsize>(entries.size() * sizeof(SemanticMatDiskEntry)))) continue;
        g_sem_table = std::move(entries);
        NXLOG_I(kTag, "pbr.sem: loaded %zu semantic material entries from %s", g_sem_table.size(), p.string().c_str());
        return;
    }
    NXLOG_W(kTag, "pbr.sem: semantic_mat.bin not found (looked in %s); slot-7 sem_id will stamp 0 (Unknown)", primary.c_str());
}

SemanticTexHit lookup_sem_for_tex(const Texture* t) {
    if (!t || g_sem_table.empty()) return {};
    if (auto it = g_sem_tex_cache.find(t->id); it != g_sem_tex_cache.end()) return it->second;
    SemanticTexHit hit{};
    const uint64_t h = replay_workbench_tex_content_hash(t);
    if (h != 0u) {
        auto it = std::lower_bound(g_sem_table.begin(), g_sem_table.end(), h,
                                   [](const SemanticMatDiskEntry& e, uint64_t key) { return e.hash < key; });
        if (it != g_sem_table.end() && it->hash == h) {
            hit.sem_id = it->sem_id;
            hit.conf = it->conf;
            hit.flags = it->flags;
        }
    }
    if (g_sem_tex_cache.size() >= 65536u) g_sem_tex_cache.clear();
    g_sem_tex_cache.emplace(t->id, hit);
    return hit;
}

// Per-submission cache for vertex UBO 0 temporal jittering: avoids re-running 4x4 Gauss-Jordan parse_camera() + F->upload() + memcpy
// thousands of times per frame on the same camera block (and keeps its upload offset stable so SetCache hits on draws 2..N).
struct TsrUboCacheEntry {
    uint64_t addr = 0;
    VkDeviceSize n = 0;
    uint32_t w = 0, h = 0;
    uint64_t tsr_frame = 0;
    bool jittered = false;
    UploadAlloc u;
};
constexpr uint32_t kTsrCacheSlots = 16;
TsrUboCacheEntry g_tsr_cache[kTsrCacheSlots];
uint32_t g_tsr_cache_n = 0;
uint32_t g_tsr_cache_next = 0;

void reset_pbr_per_frame_state(bool clear_gbuf_refs) {
    if (clear_gbuf_refs) {
        g_pbr_col = Ref<Texture>{};
        g_pbr_etc = Ref<Texture>{};
        g_pbr_nom = Ref<Texture>{};
        g_pbr_depth = Ref<Texture>{};
    }
    g_pbr_shadow_mask = Ref<Texture>{};
    for (auto& ct : g_pbr_csm_tex) ct = Ref<Texture>{};
    g_pbr_csm_count = 0;
    g_pbr_hdr_rt0 = Ref<Texture>{};
    g_pbr_hdr_rt1 = Ref<Texture>{};
    g_pbr_vel = Ref<Texture>{};
    g_pbr_gbuf_seen = false;
    g_pbr_gbuf_cam_captured = false;
    g_pbr_gbuf_dirty_after_capture = false;
    g_pbr_capture = {};
    g_pbr_late_depth_mode = 0;
    g_pbr_deferred_seen = false;
    g_pbr_deferred_draws = 0;
    g_pbr_surface_done = false;
    g_pbr_def_class_flags = 0;
    g_pbr_def_c3_valid = false;
    g_pbr_def_cluster_valid = false;
    g_pbr_def_sub_valid = false;
    for (auto& dt : g_pbr_def_tex) {
        dt.tex = Ref<Texture>{};
        dt.req = ViewRequest{};
    }
    g_pbr_shadow_mask_seen = false;
    g_pbr_shadow_mask_captured = false;
    g_pbr_bloom_exp = 0.0f;
    g_pbr_bloom_thresh = 0.0f;
    g_pbr_bloom_rt1_mul = 0.0f;
    g_pbr_dof_step_uv = 0.0f;
    g_pbr_gbuf_draws = 0;
    g_pbr_gbuf_draws_after = 0;
    g_vanilla_bloom_pending = false;
    g_pbr_sem_used_this_frame = false;
    if (g_pbr_waterfall_total_draws == 0) {
        extras::pbr_note_waterfall_live_status(extras::PbrWaterfallLiveStatus{});
    }
    g_pbr_waterfall_active = false;
    g_pbr_waterfall_batch_draws = 0;
    g_pbr_waterfall_total_draws = 0;
    g_pbr_waterfall_batches = 0;
}

// Parse XC2's G-buffer scene camera UBO (vp_c3: 3x4 row-major V + 4x4 row-major P + 4x4 row-major VP) into an
// unjittered column-major VP matrix matching GLSL mat4 / gf::util::getScreenPos.
bool try_extract_scene_vp(const uint32_t* words, size_t n_words, float out_vp[16]) {
    if (!words || n_words < 44) return false;
    float f[44];
    std::memcpy(f, words, sizeof f);
    for (int i = 0; i < 44; ++i) {
        if (!std::isfinite(f[i])) return false;
    }
    for (int r = 0; r < 3; ++r) {
        const double len = static_cast<double>(f[r * 4 + 0]) * f[r * 4 + 0] +
                           static_cast<double>(f[r * 4 + 1]) * f[r * 4 + 1] +
                           static_cast<double>(f[r * 4 + 2]) * f[r * 4 + 2];
        if (std::fabs(len - 1.0) > 0.02) return false;
    }
    const double d01 = static_cast<double>(f[0]) * f[4] + static_cast<double>(f[1]) * f[5] + static_cast<double>(f[2]) * f[6];
    const double d02 = static_cast<double>(f[0]) * f[8] + static_cast<double>(f[1]) * f[9] + static_cast<double>(f[2]) * f[10];
    const double d12 = static_cast<double>(f[4]) * f[8] + static_cast<double>(f[5]) * f[9] + static_cast<double>(f[6]) * f[10];
    if (std::fabs(d01) > 0.02 || std::fabs(d02) > 0.02 || std::fabs(d12) > 0.02) return false;

    const auto pat = [&](int r, int c) -> double { return static_cast<double>(f[12 + r * 4 + c]); };
    const double s32 = pat(3, 2);
    const bool proj_ok =
        std::fabs(std::fabs(s32) - 1.0) < 0.01 &&
        std::fabs(pat(0, 0)) >= 0.2 && std::fabs(pat(0, 0)) <= 8.0 &&
        std::fabs(pat(1, 1)) >= 0.2 && std::fabs(pat(1, 1)) <= 8.0 &&
        std::fabs(pat(0, 1)) < 1e-3 && std::fabs(pat(0, 3)) < 1e-3 &&
        std::fabs(pat(1, 0)) < 1e-3 && std::fabs(pat(1, 3)) < 1e-3 &&
        std::fabs(pat(2, 0)) < 1e-3 && std::fabs(pat(2, 1)) < 1e-3 &&
        std::fabs(pat(3, 0)) < 1e-3 && std::fabs(pat(3, 1)) < 1e-3 &&
        std::fabs(pat(3, 3)) < 1e-3;
    if (!proj_ok) return false;

    if (std::fabs(static_cast<double>(f[40]) - s32 * f[8])  >= 0.02 ||
        std::fabs(static_cast<double>(f[41]) - s32 * f[9])  >= 0.02 ||
        std::fabs(static_cast<double>(f[42]) - s32 * f[10]) >= 0.02 ||
        std::fabs(static_cast<double>(f[43]) - s32 * f[11]) >= 0.05) {
        return false;
    }

    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out_vp[c * 4 + r] = f[28 + r * 4 + c];
        }
    }
    const float j02 = f[14];
    const float j12 = f[18];
    if (std::fabs(j02) < 0.05f && std::fabs(j12) < 0.05f) {
        for (int c = 0; c < 4; ++c) {
            out_vp[c * 4 + 0] -= j02 * f[8 + c];
            out_vp[c * 4 + 1] -= j12 * f[8 + c];
        }
    }
    return true;
}

void temporal_gbuffer_note() {
    if (replay_host_ncolor() < 4 || !replay_host_depth_tex() || !replay_host_stage(kVertex) || extras::temporal_camera_ready()) return;
    const ReplayUboBind u = replay_host_ubo(kVertex, 0);
    if (!u.addr || u.size < 272) return;
    uint32_t w[68];
    std::memcpy(w, host_ptr(u.addr), sizeof w);
    replay_tsr_jitter_block(w, 68);                                       // the camera as the draw sees it (the bound copy is jittered the same way)
    extras::temporal_note_gbuffer(w, 68);
    if (extras::temporal_camera_ready()) g_tsr_depth = replay_host_depth_tex_ref();
}

void pbr_capture_now(const char* trigger) {
    if (!g_pbr_gbuf_seen || !g_pbr_capture.begin()) return;
    Frame* F = replay_host_frame();
    Texture* col = g_pbr_col.get();
    Texture* etc = g_pbr_etc.get();
    Texture* nom = g_pbr_nom.get();
    Texture* vel = g_pbr_vel.get();
    Texture* dep = g_pbr_depth.get();
    if (!col || !etc || !nom || !dep || !tex_gpu(col) || !tex_gpu(etc) || !tex_gpu(nom) || !tex_gpu(dep)) {
        extras::pbr_note_diag_skip("cap_not_gpu_tex");
    } else if (!tex_copy_source_ok(col) || !tex_copy_source_ok(etc) || !tex_copy_source_ok(nom)) {
        extras::pbr_note_diag_skip("cap_copy_src_disallowed");
    } else {
        const VkExtent3D ce = tex_image_extent(col, 0), ee = tex_image_extent(etc, 0),
                         ne = tex_image_extent(nom, 0), de = tex_image_extent(dep, 0);
        if (ce.width != ee.width || ce.height != ee.height ||
            ce.width != ne.width || ce.height != ne.height ||
            ce.width != de.width || ce.height != de.height) {
            extras::pbr_note_diag_skip("cap_extent_mismatch");
        } else {
            replay_host_end_pass();
            tex_ensure_current(col, *F);
            tex_ensure_current(etc, *F);
            tex_ensure_current(nom, *F);
            tex_ensure_current(dep, *F);
            tex_transition(col, *F, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            tex_transition(etc, *F, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            tex_transition(nom, *F, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            tex_transition(dep, *F, tex_sampled_layout(dep));
            ViewRequest dr;
            dr.depth_aspect = true;
            VkImageView dv = tex_sampled_view(dep, dr);
            if (!dv) {
                extras::pbr_note_diag_skip("cap_null_depth_view");
            } else {
                VkImage vel_img = VK_NULL_HANDLE;
                VkFormat vel_fmt = VK_FORMAT_UNDEFINED;
                uint32_t vel_id = 0;
                if (vel && tex_gpu(vel) && tex_copy_source_ok(vel) &&
                    tex_vk_format(vel) == VK_FORMAT_R16G16_SFLOAT) {
                    const VkExtent3D ve = tex_image_extent(vel, 0);
                    if (ve.width == ce.width && ve.height == ce.height) {
                        tex_ensure_current(vel, *F);
                        tex_transition(vel, *F, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                        vel_img = tex_image(vel);
                        vel_fmt = tex_vk_format(vel);
                        vel_id = vel->id;
                    }
                }
                static bool s_logged_mrt = false;
                if (!s_logged_mrt) {
                    s_logged_mrt = true;
                    NXLOG_I(kTag, "pbr: G-Buffer MRTs (ncolor/vel): col=t%u(fmt=%d) etc=t%u(fmt=%d) nom=t%u(fmt=%d) vel=t%u(fmt=%d)",
                            col->id, static_cast<int>(tex_vk_format(col)),
                            etc->id, static_cast<int>(tex_vk_format(etc)),
                            nom->id, static_cast<int>(tex_vk_format(nom)),
                            vel_id, static_cast<int>(vel_fmt));
                }
                VkImage sem_img = VK_NULL_HANDLE;
                if (g_pbr_sem_used_this_frame && g_pbr_sem_img &&
                    g_pbr_sem_w == ce.width && g_pbr_sem_h == ce.height) {
                    sem_transition(F->cb, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                    sem_img = g_pbr_sem_img.image;
                }
                g_pbr_capture.valid = extras::pbr_capture_gbuffer(&device(), F->cb,
                                            tex_image(col), tex_vk_format(col),
                                            tex_image(etc), tex_vk_format(etc),
                                            tex_image(nom), tex_vk_format(nom),
                                            dv, tex_sampled_layout(dep),
                                            VkExtent2D{ce.width, ce.height}, g_pbr_depth_mode,
                                            vel_img, vel_fmt, sem_img);
                extras::pbr_note_diag_gbuf_meta(g_pbr_gbuf_draws, g_pbr_gbuf_draws_after,
                                                col->id, etc->id, nom->id, dep->id, trigger);
                replay_host_mark_dirty(kAllDirty);
            }
        }
    }
}

void pbr_refresh_gbuffer_if_dirty() {
    if (!g_pbr_gbuf_dirty_after_capture || !g_pbr_capture.valid) return;
    g_pbr_gbuf_dirty_after_capture = false;
    Frame* F = replay_host_frame();
    Texture* col = g_pbr_col.get();
    Texture* etc = g_pbr_etc.get();
    Texture* nom = g_pbr_nom.get();
    if (!col || !etc || !nom || !tex_gpu(col) || !tex_gpu(etc) || !tex_gpu(nom)) return;
    if (!tex_copy_source_ok(col) || !tex_copy_source_ok(etc) || !tex_copy_source_ok(nom)) return;
    const VkExtent3D ce = tex_image_extent(col, 0), ee = tex_image_extent(etc, 0), ne = tex_image_extent(nom, 0);
    if (ce.width != ee.width || ce.height != ee.height || ce.width != ne.width || ce.height != ne.height) return;
    replay_host_end_pass();
    tex_ensure_current(col, *F);
    tex_ensure_current(etc, *F);
    tex_ensure_current(nom, *F);
    tex_transition(col, *F, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    tex_transition(etc, *F, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    tex_transition(nom, *F, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    extras::pbr_refresh_gbuffer_mrts(&device(), F->cb, tex_image(col), tex_image(etc), tex_image(nom),
                                     VkExtent2D{ce.width, ce.height});
    replay_host_mark_dirty(kAllDirty);
}

void pbr_capture_shadow_mask_now(const char* trigger) {
    if (!g_pbr_shadow_mask_seen || g_pbr_shadow_mask_captured) return;
    if (g_pbr_gbuf_seen && !g_pbr_capture.attempted) pbr_capture_now("before_shadow_mask");
    if (!g_pbr_capture.valid) return;
    Frame* F = replay_host_frame();
    Texture* sm = g_pbr_shadow_mask.get();
    if (!sm || !tex_gpu(sm) || !tex_copy_source_ok(sm)) return;
    const VkExtent3D se = tex_image_extent(sm, 0);
    if (se.width < 16 || se.height < 16) return;
    replay_host_end_pass();
    VkImageView csm_views[3] = {};
    VkImageLayout csm_layouts[3] = {};
    VkExtent2D csm_extents[3] = {};
    bool csm_ready = false;
    const bool want_csm_copy = extras::pbr_csm_capture_wanted();
    const bool want_csm_pcss = extras::pbr_shadow_pcss_wanted();
    if (g_pbr_csm_count >= 3 && (want_csm_copy || want_csm_pcss)) {
        // Pick 3 cascade textures (when 4 are bound, indices 0..2 initially; verified by binding dump + Debug View 17)
        bool ok = true;
        for (uint32_t i = 0; i < 3; ++i) {
            Texture* t = g_pbr_csm_tex[i].get();
            if (!t || !tex_gpu(t)) { ok = false; break; }
            tex_ensure_current(t, *F);
            const VkImageLayout sl = tex_sampled_layout(t);
            tex_transition(t, *F, sl);
            ViewRequest dr;
            dr.depth_aspect = true;
            VkImageView v = tex_sampled_view(t, dr);
            if (!v) { ok = false; break; }
            const VkExtent3D ext = tex_image_extent(t, 0);
            csm_views[i] = v;
            csm_layouts[i] = sl;
            csm_extents[i] = {ext.width, ext.height};
        }
        csm_ready = ok;
    }
    tex_ensure_current(sm, *F);
    tex_transition(sm, *F, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    const bool filtered = extras::pbr_capture_shadow_mask(&device(), F->cb,
                                                        tex_image(sm), tex_vk_format(sm),
                                                        VkExtent2D{se.width, se.height},
                                                        csm_ready ? csm_views : nullptr,
                                                        csm_ready ? csm_layouts : nullptr,
                                                        csm_ready ? csm_extents : nullptr);
    bool wrote_back = false;
    if (filtered && tex_copy_dest_ok(sm)) {
        tex_transition(sm, *F, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        extras::pbr_copy_shadow_mask_back(&device(), F->cb,
                                          tex_image(sm), tex_vk_format(sm),
                                          VkExtent2D{se.width, se.height});
        wrote_back = true;
    }
    if (csm_ready && want_csm_copy) {
        extras::pbr_capture_csm_cascades(&device(), F->cb, csm_views, csm_layouts, csm_extents, 3);
    }
    replay_host_mark_dirty(kAllDirty);
    g_pbr_shadow_mask_captured = true;
    static bool s_logged_sm = false;
    if (!s_logged_sm) {
        s_logged_sm = true;
        NXLOG_I(kTag, "pbr: captured SunShadowMask t%u (%ux%u fmt=%d trigger=%s filtered=%d writeback=%d)",
                sm->id, se.width, se.height, static_cast<int>(tex_vk_format(sm)),
                trigger ? trigger : "-", filtered ? 1 : 0, wrote_back ? 1 : 0);
    }
}

bool classify_deferred_fs(const std::string& h, uint32_t& cls, bool& fog, bool& wet) {
    fog = false;
    wet = false;
    // Class 0: Wrap-Diffuse PBR
    if (h == "a82946af5a3b8169") { cls = 0; fog = true;  wet = false; return true; }
    if (h == "a598f83fdbb43038") { cls = 0; fog = true;  wet = true;  return true; }
    if (h == "9fbe21cdf65c9170") { cls = 0; fog = false; wet = false; return true; }
    if (h == "d6ec10f026f90a5a") { cls = 0; fog = false; wet = true;  return true; }
    // Class 1: Standard GGX PBR
    if (h == "fbf88d68753f0be2") { cls = 1; fog = true;  wet = false; return true; }
    if (h == "cbf4f58f38db7955") { cls = 1; fog = true;  wet = true;  return true; }
    if (h == "5fe69a352cf0582d") { cls = 1; fog = false; wet = false; return true; }
    if (h == "a5b6997d6da2b515") { cls = 1; fog = false; wet = true;  return true; }
    // Class 2: Anime Character Toon + Metal GGX
    if (h == "90e329a8dc398009") { cls = 2; fog = true;  wet = false; return true; }
    if (h == "0af7a514ab306999") { cls = 2; fog = false; wet = false; return true; }
    // Class 3: Core Crystal / Glass Refraction (Walter 2007)
    if (h == "c5416d15c2f57198") { cls = 3; fog = true;  wet = false; return true; }
    if (h == "de2e3cb4eb897fef") { cls = 3; fog = false; wet = false; return true; }
    // Class 4: Terrain / Grass / Foliage PBR + SSS
    if (h == "2babdef49820bc6d") { cls = 4; fog = true;  wet = false; return true; }
    if (h == "3046a2a519f31d8e") { cls = 4; fog = true;  wet = true;  return true; }
    if (h == "fbb6e0044d333921") { cls = 4; fog = false; wet = false; return true; }
    if (h == "1d852b44387647cd") { cls = 4; fog = false; wet = true;  return true; }
    return false;
}

bool capture_deferred_cluster_buffers(const ProgLayout& pl, extras::PbrClusterLightsBlob& dst,
                                      bool want_c3, float* out_c3, bool* out_c3_ok) {
    bool got_s0 = false, got_s1 = false, got_s2 = false;
    bool got_c4 = false, got_c5 = false;
    for (const BindingDesc& d : pl.bindings) {
        if (d.nvn_stage != kFragment || !d.shader || d.index < 0) continue;
        const DescriptorBinding& b = d.shader->refl.bindings[d.index];
        if (d.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && b.nvn.source == NvnSource::UniformBlock) {
            const int slot = b.nvn.index;
            if (slot < 0 || slot >= 16) continue;
            const ReplayUboBind u = replay_host_ubo(kFragment, static_cast<uint32_t>(slot));
            if (!u.addr) continue;
            const void* hp = host_ptr(u.addr);
            if (!hp) continue;
            const size_t avail = u.size ? static_cast<size_t>(u.size) : 65536u;
            if (slot == 0 && want_c3 && out_c3 && avail >= 464u) {
                std::memcpy(out_c3, hp, 464u);
                if (out_c3_ok) *out_c3_ok = true;
            } else if (slot == 1) {
                const size_t n = (std::min)(avail, extras::PbrClusterLightsBlob::kPtBytes);
                std::memcpy(dst.pt, hp, n);
                if (n < extras::PbrClusterLightsBlob::kPtBytes) {
                    std::memset(reinterpret_cast<uint8_t*>(dst.pt) + n, 0,
                                extras::PbrClusterLightsBlob::kPtBytes - n);
                }
                got_c4 = true;
            } else if (slot == 2) {
                const size_t n = (std::min)(avail, extras::PbrClusterLightsBlob::kSptBytes);
                std::memcpy(dst.spt, hp, n);
                if (n < extras::PbrClusterLightsBlob::kSptBytes) {
                    std::memset(reinterpret_cast<uint8_t*>(dst.spt) + n, 0,
                                extras::PbrClusterLightsBlob::kSptBytes - n);
                }
                got_c5 = true;
            }
        } else if (d.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && b.nvn.source == NvnSource::StorageBuffer) {
            const int slot = (b.nvn.index >= 0) ? b.nvn.index
                           : ((b.nvn.c0_offset >= 0x510) ? ((b.nvn.c0_offset - 0x510) / 0x10) : b.nvn.sb_slot);
            const int sb = (b.nvn.sb_slot >= 0) ? b.nvn.sb_slot : slot;
            if (slot < 0 || slot >= 16) continue;
            const ReplayUboBind s = replay_host_ssbo(kFragment, static_cast<uint32_t>(slot));
            if (!s.addr || s.size == 0) continue;
            const void* hp = host_ptr(s.addr);
            if (!hp) continue;
            const size_t avail = static_cast<size_t>(s.size);
            if (sb == 0) {
                const size_t n = (std::min)(avail, extras::PbrClusterLightsBlob::kS0Bytes);
                std::memcpy(dst.s0, hp, n);
                if (n < extras::PbrClusterLightsBlob::kS0Bytes) {
                    std::memset(reinterpret_cast<uint8_t*>(dst.s0) + n, 0,
                                extras::PbrClusterLightsBlob::kS0Bytes - n);
                }
                got_s0 = (n >= 44u);
            } else if (sb == 1) {
                const size_t n = (std::min)(avail, extras::PbrClusterLightsBlob::kS1Bytes);
                std::memcpy(dst.s1, hp, n);
                if (n < extras::PbrClusterLightsBlob::kS1Bytes) {
                    std::memset(reinterpret_cast<uint8_t*>(dst.s1) + n, 0,
                                extras::PbrClusterLightsBlob::kS1Bytes - n);
                }
                got_s1 = (n >= 8u);
            } else if (sb == 2) {
                const size_t n = (std::min)(avail, extras::PbrClusterLightsBlob::kS2Bytes);
                std::memcpy(dst.s2, hp, n);
                if (n < extras::PbrClusterLightsBlob::kS2Bytes) {
                    std::memset(reinterpret_cast<uint8_t*>(dst.s2) + n, 0,
                                extras::PbrClusterLightsBlob::kS2Bytes - n);
                }
                got_s2 = (n >= 4u);
            }
        }
    }
    if (!got_c4) std::memset(dst.pt, 0, extras::PbrClusterLightsBlob::kPtBytes);
    if (!got_c5) std::memset(dst.spt, 0, extras::PbrClusterLightsBlob::kSptBytes);
    if (!got_s0 || !got_s1 || !got_s2) return false;
    const uint64_t total_cells = static_cast<uint64_t>(dst.s0[4]) * dst.s0[5] * dst.s0[6];
    return dst.s0[4] > 0u && dst.s0[5] > 0u && dst.s0[6] > 0u && total_cells <= 3840ull;
}

void capture_deferred_textures(const ProgLayout& pl) {
    using Slot = extras::PbrDeferredCapture::TexSlot;
    for (uint32_t bi : pl.sampler_binding_idx) {
        const BindingDesc& d = pl.bindings[bi];
        if (d.nvn_stage != kFragment || !d.shader || d.index < 0) continue;
        const DescriptorBinding& b = d.shader->refl.bindings[d.index];
        if (b.nvn.source != NvnSource::SamplerBinding) continue;
        if (replay_host_view_type_for(b) != VK_IMAGE_VIEW_TYPE_2D) continue;
        int slot = -1;
        switch (b.nvn.word) {
            case 0x0E: slot = Slot::kDep; break;
            case 0x10: slot = Slot::kSpecCol; break;
            case 0x12: slot = Slot::kHalfDepth; break;
            case 0x26: slot = Slot::kTssao; break;
            case 0x1C: slot = Slot::kDiffGibl; break;
            case 0x24: slot = Slot::kSpecGibl; break;
            case 0x1A: slot = Slot::kBrdfLut; break;
            case 0x18: slot = Slot::kShadowMask; break;
            case 0x1E: slot = Slot::kToonDark; break;
            case 0x14: slot = Slot::kToonBright; break;
            case 0x20: slot = Slot::kToonClamp; break;
            default: continue;
        }
        if (g_pbr_def_tex[slot].tex) continue;
        const TexResolved r = replay_host_resolve_texture(d);
        if (!r.tex || !tex_gpu(r.tex)) continue;
        g_pbr_def_tex[slot].tex = Ref<Texture>::share(r.tex);
        g_pbr_def_tex[slot].req = replay_host_make_request(b, r);
    }
}

void pbr_run_surface_now(const char* trigger) {
    if (!g_pbr_deferred_seen || g_pbr_surface_done) return;
    g_pbr_surface_done = true;
    if (g_pbr_gbuf_seen && !g_pbr_capture.attempted) pbr_capture_now("before_surface");
    pbr_refresh_gbuffer_if_dirty();
    if (g_pbr_shadow_mask_seen && !g_pbr_shadow_mask_captured) pbr_capture_shadow_mask_now("before_surface");
    if (!g_pbr_capture.valid) return;
    Texture* rt0 = g_pbr_hdr_rt0.get();
    if (!rt0 || !tex_gpu(rt0) || !tex_copy_source_ok(rt0) || !tex_copy_dest_ok(rt0)) return;
    const VkExtent3D se = tex_image_extent(rt0, 0);
    if (se.width < 16 || se.height < 16) return;

    Frame* F = replay_host_frame();
    replay_host_end_pass();

    extras::PbrDeferredCapture def_cap{};
    if (g_pbr_def_c3_valid && g_pbr_def_cluster_valid && g_pbr_def_class_flags != 0u) {
        std::memcpy(def_cap.c3, g_pbr_def_c3, sizeof def_cap.c3);
        def_cap.class_flags = g_pbr_def_class_flags;
        def_cap.main_cluster = &g_pbr_def_cluster_main;
        if (g_pbr_def_sub_valid) {
            def_cap.has_sub = true;
            def_cap.sub_cluster = &g_pbr_def_cluster_sub;
        }
        for (uint32_t s = 0; s < extras::PbrDeferredCapture::kTexCount; ++s) {
            if (s == extras::PbrDeferredCapture::kLiveRt1) continue;
            Texture* t = g_pbr_def_tex[s].tex.get();
            if (!t || !tex_gpu(t)) continue;
            tex_ensure_current(t, *F);
            const VkImageLayout sl = tex_sampled_layout(t);
            tex_transition(t, *F, sl);
            VkImageView v = tex_sampled_view(t, g_pbr_def_tex[s].req);
            if (v) {
                def_cap.tex_view[s] = v;
                def_cap.tex_layout[s] = sl;
                def_cap.tex_mask |= (1u << s);
            }
        }
        // Pass live post-deferred RT1 (t423/t519) read-only into Stage 1 deferred takeover so 7-MRT pre-deferred
        // RT5/RT6 self-emissive pixels (e.g. Uraya glowing blue pods under stencil 0xCB) keep their full RT0 core.
        if (Texture* rt1_live = g_pbr_hdr_rt1.get();
            rt1_live && tex_gpu(rt1_live) && !replay_host_shares_image(rt1_live, rt0)) {
            const VkExtent3D e1 = tex_image_extent(rt1_live, 0);
            if (e1.width == se.width && e1.height == se.height) {
                tex_ensure_current(rt1_live, *F);
                const VkImageLayout sl1 = tex_sampled_layout(rt1_live);
                tex_transition(rt1_live, *F, sl1);
                if (VkImageView v1 = tex_sampled_view(rt1_live, ViewRequest{})) {
                    def_cap.tex_view[extras::PbrDeferredCapture::kLiveRt1] = v1;
                    def_cap.tex_layout[extras::PbrDeferredCapture::kLiveRt1] = sl1;
                    def_cap.tex_mask |= (1u << extras::PbrDeferredCapture::kLiveRt1);
                }
            }
        }
        def_cap.valid = ((def_cap.tex_mask & (1u << extras::PbrDeferredCapture::kDep)) != 0u);
    }

    tex_ensure_current(rt0, *F);
    tex_transition(rt0, *F, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    bool takeover_active = false;
    const bool writeback = extras::pbr_evaluate_surface(&device(), F->cb,
                                                        tex_image(rt0), tex_vk_format(rt0),
                                                        VkExtent2D{se.width, se.height},
                                                        g_pbr_frame + 1u, F->serial, completed_serial(),
                                                        def_cap.valid ? &def_cap : nullptr,
                                                        &takeover_active);
    // Preserve native live g_pbr_hdr_rt1 at Stage 1: native DrShdLgtClustered already accumulated (ONE, ONE, ADD)
    // identical deferred emissive on top of pre-deferred 7-MRT RT6 glowing flora/crystal emissive (stencil 0xCB).
    // Skipping RT1 overwrite preserves 7-MRT RT6 + deferred + subsequent forward/VFX RT1 writes and saves a full-res blit.
    constexpr bool rt1_wb = false;
    if (writeback) {
        tex_transition(rt0, *F, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        extras::pbr_copy_surface_back(&device(), F->cb,
                                      tex_image(rt0), tex_vk_format(rt0),
                                      VkExtent2D{se.width, se.height},
                                      VK_NULL_HANDLE, VK_FORMAT_UNDEFINED);
    }
    replay_host_mark_dirty(kAllDirty);

    static bool s_logged_s1 = false;
    if (!s_logged_s1) {
        s_logged_s1 = true;
        Texture* rt1 = g_pbr_hdr_rt1.get();
        NXLOG_I(kTag, "pbr: Stage 1 surface pass active at post-deferred seam (rt0=t%u rt1=t%u %ux%u deferred_draws=%u writeback=%d takeover=%d class_flags=0x%x tex_mask=0x%x grid=%ux%ux%u sub=%d rt1_wb=%d trigger=%s)",
                rt0->id, rt1 ? rt1->id : 0u, se.width, se.height, g_pbr_deferred_draws,
                writeback ? 1 : 0, takeover_active ? 1 : 0, def_cap.class_flags, def_cap.tex_mask,
                g_pbr_def_cluster_valid ? g_pbr_def_cluster_main.s0[4] : 0u,
                g_pbr_def_cluster_valid ? g_pbr_def_cluster_main.s0[5] : 0u,
                g_pbr_def_cluster_valid ? g_pbr_def_cluster_main.s0[6] : 0u,
                def_cap.has_sub ? 1 : 0, rt1_wb ? 1 : 0, trigger ? trigger : "-");
    }
    static bool s_logged_b4 = false;
    if (takeover_active && !s_logged_b4) {
        s_logged_b4 = true;
        NXLOG_I(kTag, "pbr: Phase B4 single-pass deferred PBR/Anime takeover active (class_flags=0x%x tex_mask=0x%x grid=%ux%ux%u sub=%d rt1_wb=%d)",
                def_cap.class_flags, def_cap.tex_mask,
                g_pbr_def_cluster_main.s0[4], g_pbr_def_cluster_main.s0[5], g_pbr_def_cluster_main.s0[6],
                def_cap.has_sub ? 1 : 0, rt1_wb ? 1 : 0);
    }
}

// The tone-map draw with a temporal mode: the largest 2D colour input is the HDR scene; the SDK's result (target size) replaces it for this draw.
void temporal_for_draw(const ProgLayout& pl, Texture* pbr_tex = nullptr, VkImageView pbr_view = VK_NULL_HANDLE, VkImage pbr_img = VK_NULL_HANDLE) {
    ++g_tsr_frame;                                                        // one tone-map draw per frame: the next frame's jitter phase
    replay_tsr_cache_clear();
    Frame* F = replay_host_frame();
    Texture* target = replay_host_color_tex(0);
    Texture* depth = g_tsr_depth.get();
    static bool told_intercept = false, told_input = false, told_depth = false;
    if (!told_intercept) {
        told_intercept = true;
        const ShaderInfo* fs = replay_host_stage(kFragment);
        NXLOG_I(kTag, "temporal: tone-map draw %s intercepted (target %ux%u)", fs ? fs->hash.c_str() : "-",
                target ? target->b.width : 0, target ? target->b.height : 0);
    }
    if (!extras::temporal_camera_ready()) {                              // counts the frames without a camera (warns after 120)
        extras::temporal_evaluate(nullptr, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, {}, {}, false);
        return;
    }
    if (!tex_gpu(target) || !depth || !tex_gpu(depth)) {
        if (!told_depth) {
            told_depth = true;
            NXLOG_W(kTag, "temporal: camera found but no usable target / G-buffer depth texture at the tone-map draw");
        }
        return;
    }
    const BindingDesc* best = nullptr;
    TexResolved best_r{};
    uint64_t best_area = 0;
    for (const BindingDesc& d : pl.bindings) {
        if (d.type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) continue;
        const DescriptorBinding& b = d.shader->refl.bindings[d.index];
        if (b.nvn.source != NvnSource::SamplerBinding && b.nvn.source != NvnSource::HandleInUniform) continue;
        if (replay_host_view_type_for(b) != VK_IMAGE_VIEW_TYPE_2D) continue;
        TexResolved r = replay_host_resolve_texture(d);
        if (!r.tex || !tex_gpu(r.tex) || tex_is_depth(r.tex) || replay_host_shares_image(r.tex, depth)) continue;
        const VkExtent3D e = tex_image_extent(r.tex, 0);
        const uint64_t area = static_cast<uint64_t>(e.width) * e.height;
        if (area > best_area) { best_area = area; best = &d; best_r = r; }
    }
    if (!best) {
        if (!told_input) {
            told_input = true;
            NXLOG_W(kTag, "temporal: the tone-map draw samples no 2D colour texture to use as the scene");
        }
        return;
    }
    const DescriptorBinding& b = best->shader->refl.bindings[best->index];
    const VkExtent3D ce = tex_image_extent(best_r.tex, 0), de = tex_image_extent(depth, 0), te = tex_image_extent(target, 0);
    const VkExtent2D render{std::min(ce.width, de.width), std::min(ce.height, de.height)};
    replay_host_end_pass();                                               // compute work cannot run inside a render pass
    VkImageView src = VK_NULL_HANDLE;
    if (pbr_tex == best_r.tex && pbr_view && pbr_img) {
        VkImageMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        mb.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        mb.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        mb.srcQueueFamilyIndex = mb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        mb.image = pbr_img;
        mb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(F->cb, &di);
        extras::pbr_note_out_layout(pbr_img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        src = pbr_view;
    } else {
        tex_ensure_current(best_r.tex, *F);
        tex_transition(best_r.tex, *F, tex_sampled_layout(best_r.tex));
        src = tex_sampled_view(best_r.tex, replay_host_make_request(b, best_r));
    }
    tex_transition(depth, *F, tex_sampled_layout(depth));
    ViewRequest dr;
    dr.depth_aspect = true;
    VkImageView dv = tex_sampled_view(depth, dr);
    if (!src || !dv) return;
    VkImageView out = extras::temporal_evaluate(&device(), F->cb, src, dv, tex_sampled_layout(depth), render, VkExtent2D{te.width, te.height},
                                                replay_host_depth_mode() == NVN_DEPTH_MODE_NEAR_IS_MINUS_W);
    replay_host_mark_dirty(kAllDirty);                                    // the SDKs bind their own compute state
    if (out) {
        g_su_tex = best_r.tex;
        g_su_view = out;
    }
}

}  // namespace

bool replay_hdr_highlights_kept() {
    return extras::hdr_highlights_kept();
}

bool replay_hdr_sdr_tone_map(bool xfb, const ShaderInfo* fs_stage) {
    return !xfb && extras::hdr_shown_as_sdr() && fs_stage && extras::hdr_tonemap_patched(fs_stage->hash);
}

bool replay_temporal_wanted() {
    return extras::temporal_wanted();
}

void replay_tsr_cache_clear() {
    g_tsr_cache_n = 0;
    g_tsr_cache_next = 0;
}

bool replay_tsr_jitter_block(uint32_t* words, size_t n_words) {
    Texture* d = replay_host_depth_tex();
    if (!d || !tex_gpu(d)) return false;
    const VkExtent3D e = tex_image_extent(d, 0);
    return extras::temporal_jitter_block(words, n_words, e.width, e.height, g_tsr_frame);
}

bool replay_tsr_try_bind_ubo(const BindingDesc& d, int idx, const ReplayUboBind& bind, const BufRef& br,
                             VkDeviceSize want, VkDeviceSize align, float ufs, VkDescriptorBufferInfo* out_bi) {
    Texture* dtex = replay_host_depth_tex();
    const bool tsr = (d.nvn_stage == kVertex && idx == 0 && bind.size >= 272 && extras::temporal_wanted() && dtex != nullptr);
    if (!br.ok || !tsr || ufs != 1.0f) return false;
    const VkExtent3D de = tex_gpu(dtex) ? tex_image_extent(dtex, 0) : VkExtent3D{0, 0, 0};
    const VkDeviceSize n = std::min<VkDeviceSize>({want, br.avail, 65536});
    if (de.width < 16 || de.height < 16 || n < 272) return false;

    for (uint32_t ci = 0; ci < g_tsr_cache_n; ++ci) {
        const TsrUboCacheEntry& ce = g_tsr_cache[ci];
        if (ce.addr == bind.addr && ce.n == n && ce.w == de.width && ce.h == de.height && ce.tsr_frame == g_tsr_frame) {
            if (ce.jittered) {
                *out_bi = {ce.u.buffer, ce.u.offset, n};
                return true;
            }
            return false;
        }
    }

    const uint8_t* src = host_ptr(bind.addr);
    if (!src) return false;
    uint32_t hdr[68];
    std::memcpy(hdr, src, sizeof hdr);
    const bool did_jit = extras::temporal_jitter_block(hdr, 68, de.width, de.height, g_tsr_frame);
    UploadAlloc u;
    bool bound_tsr = false;
    if (did_jit) {
        Frame* F = replay_host_frame();
        u = F->upload(n, std::max<VkDeviceSize>(align, 256));
        if (u) {
            std::memcpy(u.ptr, hdr, sizeof hdr);
            if (n > sizeof hdr) std::memcpy(u.ptr + sizeof hdr, src + sizeof hdr, static_cast<size_t>(n - sizeof hdr));
            *out_bi = {u.buffer, u.offset, n};
            bound_tsr = true;
        }
    }
    if (!did_jit || bound_tsr) {
        const uint32_t slot = g_tsr_cache_n < kTsrCacheSlots ? g_tsr_cache_n++ : (g_tsr_cache_next++ & (kTsrCacheSlots - 1));
        g_tsr_cache[slot] = {bind.addr, n, de.width, de.height, g_tsr_frame, did_jit && bound_tsr, u};
    }
    return bound_tsr;
}

void replay_pbr_adjust_csm_bias(VkBool32* bias, float* factor, float* units) {
    // Resolution-adapted slope-scaled / normal-offset depth bias for high-res CSM shadow maps (square DEPTH16 / promoted D32 depth-only passes).
    Texture* pdepth = replay_host_pass_depth_tex();
    const VkFormat pfmt = replay_host_pass_depth_fmt();
    const VkExtent2D pext = replay_host_pass_extent();
    if (extras::world_csm_enabled() &&
        replay_host_pass_ncolor() == 0 && pdepth != nullptr &&
        (pfmt == VK_FORMAT_D16_UNORM || (pdepth->b.format == NVN_FORMAT_DEPTH16 && pfmt == VK_FORMAT_D32_SFLOAT)) &&
        pext.width == pext.height && pext.width >= 256) {
        const auto csm = extras::world_override_live();
        if (csm.csm_enable && csm.csm_normal_bias > 0.001f) {
            const float nb = std::clamp(csm.csm_normal_bias, 0.0f, 4.0f);
            const float res_ratio = std::clamp(1024.0f / static_cast<float>(pext.width), 0.25f, 1.0f);
            *bias = VK_TRUE;
            *factor += nb * (0.5f + 0.5f * res_ratio);
            *units += nb * 0.5f * res_ratio;
        }
    }
}

void replay_pbr_before_draw(const ProgLayout& pl) {
    if (extras::temporal_wanted()) temporal_gbuffer_note();

    const uint32_t ncolor = replay_host_ncolor();
    Texture* depth_tex = replay_host_depth_tex();
    const DepthStencilInfo& ds = replay_host_ds();
    if (ncolor >= 4 && depth_tex && depth_tex->b.width >= 320 && ds.depth_test && ds.depth_write) {
        g_scene_depth = replay_host_depth_tex_ref();
        const bool neg1 = (replay_host_depth_mode() == NVN_DEPTH_MODE_NEAR_IS_MINUS_W);
        const int dfn = replay_host_effective_depth_func();
        const bool rev = (dfn == NVN_DEPTH_FUNC_GREATER || dfn == NVN_DEPTH_FUNC_GEQUAL);
        g_scene_depth_mode = (neg1 ? 2 : 0) + (rev ? 1 : 0);
        const uint32_t dw = depth_tex->b.width;
        const uint32_t dh = depth_tex->b.height;
        if (!g_scene_vp_captured || dw > g_scene_vp_w || dh > g_scene_vp_h) {
            for (uint32_t bi = 0; bi < 16; ++bi) {
                const ReplayUboBind u = replay_host_ubo(kVertex, bi);
                if (u.addr && u.size >= 176) {
                    if (const void* hp = host_ptr(u.addr)) {
                        if (try_extract_scene_vp(reinterpret_cast<const uint32_t*>(hp), u.size / 4, g_scene_vp)) {
                            g_scene_vp_valid = true;
                            g_scene_vp_captured = true;
                            g_scene_vp_w = dw;
                            g_scene_vp_h = dh;
                            break;
                        }
                    }
                }
            }
        }
    }

    if (!extras::pbr_lighting_wanted()) return;

    const ShaderInfo* fs = replay_host_stage(kFragment);
    Texture* c0 = replay_host_color_tex(0);
    Texture* c1 = replay_host_color_tex(1);
    Texture* c2 = replay_host_color_tex(2);
    const bool is_pbr_gbuf =
        (ncolor >= 4 && depth_tex && depth_tex->b.width >= 320 && ds.depth_test &&
         c0 && c1 && c2 &&
         c0->b.width == depth_tex->b.width && c0->b.height == depth_tex->b.height);

    // Generic late-depth tracking (Stage 2B): any depth-writing draw targeting the opaque G-buffer depth
    // after G-buffer capture marks foreground pixels (mode 1 = generic water/glass/props, mode 2 = Cloud Sea).
    if (g_pbr_gbuf_seen && !is_pbr_gbuf && ds.depth_write && ds.depth_test &&
        depth_tex && replay_host_shares_image(depth_tex, g_pbr_depth.get())) {
        if (fs && fs->hash == "f55686deaf0d98a0") {
            g_pbr_late_depth_mode = 2;
        } else if ((g_pbr_capture.attempted || g_pbr_deferred_seen) && g_pbr_late_depth_mode < 1) {
            g_pbr_late_depth_mode = 1;
        }
    }
    if (is_pbr_gbuf) {
        if (!g_pbr_capture.attempted) {
            if (!g_pbr_gbuf_seen) extras::pbr_note_diag_gbuf_seen();
            ++g_pbr_gbuf_draws;
            g_pbr_col = replay_host_color_tex_ref(0);
            g_pbr_etc = replay_host_color_tex_ref(1);
            g_pbr_nom = replay_host_color_tex_ref(2);
            g_pbr_vel = Ref<Texture>{};
            for (uint32_t i = 3; i < ncolor && i < 8; ++i) {
                Texture* ct = replay_host_color_tex(i);
                if (ct && tex_gpu(ct) &&
                    ct->b.width == depth_tex->b.width &&
                    ct->b.height == depth_tex->b.height &&
                    tex_vk_format(ct) == VK_FORMAT_R16G16_SFLOAT) {
                    g_pbr_vel = replay_host_color_tex_ref(i);
                    break;
                }
            }
            g_pbr_depth = replay_host_depth_tex_ref();
            const bool neg1 = (replay_host_depth_mode() == NVN_DEPTH_MODE_NEAR_IS_MINUS_W);
            const int dfn = replay_host_effective_depth_func();
            const bool rev = (dfn == NVN_DEPTH_FUNC_GREATER || dfn == NVN_DEPTH_FUNC_GEQUAL);
            g_pbr_depth_mode = (neg1 ? 2 : 0) + (rev ? 1 : 0);
            g_pbr_gbuf_seen = true;
            if (!g_pbr_gbuf_cam_captured) {
                for (uint32_t bi = 0; bi < 16 && !g_pbr_gbuf_cam_captured; ++bi) {
                    const ReplayUboBind u = replay_host_ubo(kVertex, bi);
                    if (u.addr && u.size >= 128) {
                        if (const void* hp = host_ptr(u.addr)) {
                            if (extras::pbr_note_gbuffer_camera(reinterpret_cast<const uint32_t*>(hp), u.size / 4)) {
                                g_pbr_gbuf_cam_captured = true;
                            }
                        }
                    }
                }
            }
        } else {
            ++g_pbr_gbuf_draws_after;
        }
    } else if (g_pbr_gbuf_seen) {
        const char* trig = nullptr;
        bool writes_gbuf_mrt = false;
        for (uint32_t i = 0; i < ncolor; ++i) {
            Texture* ct = replay_host_color_tex(i);
            if (!ct) continue;
            if (ct == g_pbr_col.get()) { writes_gbuf_mrt = true; if (!trig) trig = "overwrite_col"; }
            if (ct == g_pbr_etc.get()) { writes_gbuf_mrt = true; if (!trig) trig = "overwrite_etc"; }
            if (ct == g_pbr_nom.get()) { writes_gbuf_mrt = true; if (!trig) trig = "overwrite_nom"; }
            if (ct == g_pbr_vel.get()) { if (!trig) trig = "overwrite_vel"; }
        }
        // Issue #262: Deferred decals (roof/wall moss, grime, pillar markings) bind 1..3 G-Buffer MRTs (COL/ETC/NOM)
        // with !depth_write BEFORE DrShdLgtClustered. Do not prematurely snapshot G-Buffer before decals finish; if an
        // earlier capture (e.g. before_shadow_mask) already ran, mark MRTs dirty to refresh right before lighting.
        const bool is_gbuf_decal = (!g_pbr_deferred_seen && writes_gbuf_mrt && !ds.depth_write);
        if (is_gbuf_decal) {
            static bool s_logged_decal = false;
            if (!s_logged_decal) {
                s_logged_decal = true;
                NXLOG_I(kTag, "pbr: deferred decal pass detected (ncolor=%u fs=%s captured=%d)",
                        ncolor, fs ? fs->hash.c_str() : "-", g_pbr_capture.attempted ? 1 : 0);
            }
            if (g_pbr_capture.attempted) g_pbr_gbuf_dirty_after_capture = true;
        } else if (!g_pbr_capture.attempted && trig) {
            pbr_capture_now(trig);
        }
    }

    if (g_pbr_shadow_mask_seen && !g_pbr_shadow_mask_captured) {
        if (ncolor == 0 || c0 != g_pbr_shadow_mask.get()) {
            pbr_capture_shadow_mask_now("next_pass");
        }
    } else if (g_pbr_gbuf_seen && !g_pbr_shadow_mask_seen && ncolor == 1 && c0 && !ds.depth_write) {
        if (tex_gpu(c0) && tex_vk_format(c0) == VK_FORMAT_R8G8B8A8_UNORM && g_pbr_col) {
            const uint32_t gw = g_pbr_col->b.width;
            const uint32_t gh = g_pbr_col->b.height;
            const bool full_match = (c0->b.width == gw && c0->b.height == gh);
            const bool half_match = (std::abs(static_cast<int>(c0->b.width) - static_cast<int>(gw / 2)) <= 1 &&
                                     std::abs(static_cast<int>(c0->b.height) - static_cast<int>(gh / 2)) <= 1);
            if (full_match || half_match) {
                uint32_t d16_sq = 0;
                Texture* seen_d16[8] = {};
                uint32_t seen_bind[8] = {};
                for (uint32_t bi : pl.sampler_binding_idx) {
                    const BindingDesc& d = pl.bindings[bi];
                    if (d.nvn_stage != kFragment) continue;
                    const DescriptorBinding& b = d.shader->refl.bindings[d.index];
                    if (replay_host_view_type_for(b) != VK_IMAGE_VIEW_TYPE_2D) continue;
                    const TexResolved r = replay_host_resolve_texture(d);
                    if (!r.tex || !tex_gpu(r.tex)) continue;
                    const VkFormat rfmt = tex_vk_format(r.tex);
                    if (rfmt != VK_FORMAT_D16_UNORM &&
                        !(r.tex->b.format == NVN_FORMAT_DEPTH16 && rfmt == VK_FORMAT_D32_SFLOAT)) continue;
                    const VkExtent3D ext = tex_image_extent(r.tex, 0);
                    if (ext.width != ext.height || ext.width < 256) continue;
                    bool dup = false;
                    for (uint32_t k = 0; k < d16_sq; ++k) {
                        if (seen_d16[k] == r.tex) { dup = true; break; }
                    }
                    if (!dup && d16_sq < 8) {
                        seen_d16[d16_sq] = r.tex;
                        seen_bind[d16_sq] = b.binding;
                        ++d16_sq;
                    }
                }
                if (d16_sq >= 2) {
                    for (uint32_t i = 1; i < d16_sq; ++i) {
                        uint32_t kb = seen_bind[i];
                        Texture* kt = seen_d16[i];
                        uint32_t j = i;
                        while (j > 0 && seen_bind[j - 1] > kb) {
                            seen_bind[j] = seen_bind[j - 1];
                            seen_d16[j] = seen_d16[j - 1];
                            --j;
                        }
                        seen_bind[j] = kb;
                        seen_d16[j] = kt;
                    }
                    g_pbr_csm_count = (std::min)(d16_sq, 4u);
                    for (uint32_t k = 0; k < g_pbr_csm_count; ++k) {
                        g_pbr_csm_tex[k] = Ref<Texture>::share(seen_d16[k]);
                        g_pbr_csm_bindings[k] = seen_bind[k];
                    }
                    static bool s_logged_csm_binds = false;
                    if (!s_logged_csm_binds) {
                        s_logged_csm_binds = true;
                        char buf[384] = {};
                        int pos = 0;
                        for (uint32_t k = 0; k < d16_sq && pos < 340; ++k) {
                            const VkExtent3D ce = tex_image_extent(seen_d16[k], 0);
                            pos += std::snprintf(buf + pos, sizeof(buf) - pos,
                                                 "%s[%u]b%u=t%u(%ux%u,f%d)",
                                                 k ? " " : "", k, seen_bind[k], seen_d16[k]->id,
                                                 ce.width, ce.height, static_cast<int>(tex_vk_format(seen_d16[k])));
                        }
                        NXLOG_I(kTag, "pbr: SunShadowMask d16_sq=%u fs=%s %s",
                                d16_sq, fs ? fs->hash.c_str() : "-", buf);
                    }
                    g_pbr_shadow_mask = replay_host_color_tex_ref(0);
                    g_pbr_shadow_mask_seen = true;
                    for (uint32_t slot = 0; slot < 8; ++slot) {
                        const ReplayUboBind su = replay_host_ubo(kFragment, slot);
                        if (su.addr && su.size >= 480) {
                            if (const void* hp = host_ptr(su.addr)) {
                                if (extras::pbr_note_shadow_mask_ubo(reinterpret_cast<const float*>(hp), su.size / 4)) {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Native classified deferred lighting (DrShdLgtClustered, pass_kind=6: 2x R11G11B10F RT0/RT1, D16 EQUAL, ONE/ONE).
    // Fires Stage 1 opaque surface PBR immediately on the first non-deferred draw after DrShdLgtClustered (+ subtractClustered),
    // BEFORE auto-exposure, sky, half-res reflection copy, forward translucents, Cloud Sea, and Vanilla Bloom.
    if (g_pbr_gbuf_seen && !g_pbr_surface_done && g_pbr_col) {
        const BlendInfo& bl0 = replay_host_blend(0);
        const bool bl0_en = (replay_host_color_info().blend_enable_mask & 1u) != 0u;
        const bool additive_one_one = bl0_en &&
                                      bl0.src_rgb == NVN_BLEND_FUNC_ONE &&
                                      bl0.dst_rgb == NVN_BLEND_FUNC_ONE &&
                                      (bl0.eq_rgb == 0 || bl0.eq_rgb == NVN_BLEND_EQUATION_ADD);
        const bool is_deferred_light =
            (ncolor == 2 && c0 && c1 && depth_tex && ds.depth_test && !ds.depth_write &&
             replay_host_effective_depth_func() == NVN_COMPARE_FUNC_EQUAL && additive_one_one &&
             tex_gpu(c0) && tex_gpu(c1) &&
             tex_vk_format(c0) == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
             tex_vk_format(c1) == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
             c0->b.width == g_pbr_col->b.width && c0->b.height == g_pbr_col->b.height);
        const bool is_subtract_light =
            (g_pbr_deferred_seen && ncolor == 1 && c0 && depth_tex && ds.depth_test && !ds.depth_write &&
             fs && fs->hash == "b0a58cada3375428" && replay_host_shares_image(c0, g_pbr_hdr_rt0.get()));
        if (is_deferred_light) {
            if (!g_pbr_deferred_seen) {
                pbr_refresh_gbuffer_if_dirty();
                g_pbr_hdr_rt0 = replay_host_color_tex_ref(0);
                g_pbr_hdr_rt1 = replay_host_color_tex_ref(1);
                g_pbr_deferred_seen = true;
            }
            ++g_pbr_deferred_draws;
            if (fs) {
                uint32_t cls = 0;
                bool fog = false, wet = false;
                if (classify_deferred_fs(fs->hash, cls, fog, wet)) {
                    g_pbr_def_class_flags |= (1u << cls);
                    if (fog) g_pbr_def_class_flags |= (1u << (8u + cls));
                    if (wet) g_pbr_def_class_flags |= (1u << (16u + cls));
                }
            }
            if (!g_pbr_def_cluster_valid || !g_pbr_def_c3_valid) {
                const bool ok = capture_deferred_cluster_buffers(pl, g_pbr_def_cluster_main,
                                                                 !g_pbr_def_c3_valid, g_pbr_def_c3, &g_pbr_def_c3_valid);
                if (ok) g_pbr_def_cluster_valid = true;
            }
            capture_deferred_textures(pl);
        } else if (is_subtract_light) {
            g_pbr_def_class_flags |= (1u << 24u);
            if (!g_pbr_def_sub_valid) {
                g_pbr_def_sub_valid = capture_deferred_cluster_buffers(pl, g_pbr_def_cluster_sub, false, nullptr, nullptr);
            }
        } else if (g_pbr_deferred_seen) {
            pbr_run_surface_now("post_deferred");
        }
    }

    // R3-B: Forward waterfall & translucent water-curtain optical enhancement.
    // Wraps every contiguous batch of forward water draws (auto-detected via ShaderReflection::is_forward_water)
    // after Stage 1: captures pre-waterfall t502 before each batch and enhances & writes back right after the batch
    // (0.00 ms when no waterfall is drawn; supports multiple batches per frame so late waterfalls are never locked out).
    if (g_pbr_surface_done && g_pbr_hdr_rt0 && extras::pbr_lighting_enabled()) {
        const extras::PbrGen2WorldLive wd = extras::pbr_gen2_world_live();
        if (wd.enabled && wd.waterfall_pbr_enable) {
            const bool bl0_en = (replay_host_color_info().blend_enable_mask & 1u) != 0u;
            const bool is_fwd_water =
                (fs && fs->refl.is_forward_water && ncolor == 1 && c0 &&
                 replay_host_shares_image(c0, g_pbr_hdr_rt0.get()) &&
                 bl0_en && ds.depth_test && !ds.depth_write);
            if (is_fwd_water) {
                if (!g_pbr_waterfall_active) {
                    Texture* rt0 = g_pbr_hdr_rt0.get();
                    if (rt0 && tex_gpu(rt0) && tex_copy_source_ok(rt0) && tex_copy_dest_ok(rt0)) {
                        const VkExtent3D se = tex_image_extent(rt0, 0);
                        if (se.width >= 64 && se.height >= 64) {
                            Frame* F = replay_host_frame();
                            replay_host_end_pass();
                            tex_ensure_current(rt0, *F);
                            tex_transition(rt0, *F, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                            if (extras::pbr_waterfall_capture_pre(&device(), F->cb, tex_image(rt0), VkExtent2D{se.width, se.height})) {
                                g_pbr_waterfall_active = true;
                                g_pbr_waterfall_batch_draws = 1;
                            }
                            replay_host_mark_dirty(kAllDirty);
                        }
                    }
                } else {
                    ++g_pbr_waterfall_batch_draws;
                }
            } else if (g_pbr_waterfall_active) {
                g_pbr_waterfall_active = false;
                g_pbr_waterfall_total_draws += g_pbr_waterfall_batch_draws;
                ++g_pbr_waterfall_batches;
                Texture* rt0 = g_pbr_hdr_rt0.get();
                if (rt0 && tex_gpu(rt0) && tex_copy_source_ok(rt0) && tex_copy_dest_ok(rt0)) {
                    const VkExtent3D se = tex_image_extent(rt0, 0);
                    if (se.width >= 64 && se.height >= 64) {
                        Frame* F = replay_host_frame();
                        replay_host_end_pass();
                        tex_ensure_current(rt0, *F);
                        tex_transition(rt0, *F, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                        const float wf_exp = (g_pbr_bloom_exp > 0.05f && std::isfinite(g_pbr_bloom_exp))
                            ? g_pbr_bloom_exp
                            : ((g_pbr_last_bloom_exp > 0.05f && std::isfinite(g_pbr_last_bloom_exp))
                                   ? g_pbr_last_bloom_exp
                                   : 1.0f);
                        if (extras::pbr_waterfall_run(&device(), F->cb, tex_image(rt0), VkExtent2D{se.width, se.height},
                                                      g_pbr_waterfall_total_draws, wf_exp, F->serial, completed_serial())) {
                            tex_transition(rt0, *F, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                            extras::pbr_waterfall_copy_back(&device(), F->cb, tex_image(rt0), VkExtent2D{se.width, se.height});
                            static uint32_t s_logged_wf_batches = 0;
                            static float s_logged_wf_exp = -1.0f;
                            if (g_pbr_waterfall_batches > s_logged_wf_batches ||
                                (s_logged_wf_exp > 0.0f && std::fabs(wf_exp - s_logged_wf_exp) > s_logged_wf_exp * 0.25f)) {
                                if (g_pbr_waterfall_batches > s_logged_wf_batches) {
                                    s_logged_wf_batches = g_pbr_waterfall_batches;
                                }
                                s_logged_wf_exp = wf_exp;
                                NXLOG_I(kTag, "pbr: R3-B forward waterfall enhancement active (%ux%u, batches=%u, total_draws=%u, exp=%.2f)",
                                        se.width, se.height, g_pbr_waterfall_batches, g_pbr_waterfall_total_draws,
                                        static_cast<double>(wf_exp));
                            }
                        }
                        replay_host_mark_dirty(kAllDirty);
                    }
                }
                g_pbr_waterfall_batch_draws = 0;
            }
        }
    }
}

void replay_scene_upscale_for_draw(const ProgLayout& pl) {
    g_su_tex = nullptr;
    g_su_view = VK_NULL_HANDLE;
    if (!extras::pbr_lighting_wanted() && !extras::temporal_wanted() && !extras::scene_upscale_wanted()) return;
    const ShaderInfo* fs = replay_host_stage(kFragment);
    const uint32_t ncolor = replay_host_ncolor();
    Texture* target = replay_host_color_tex(0);
    if (!fs || ncolor == 0 || !target) return;
    if (fs->tonemap_cached_gen != fs->gen) {
        fs->tonemap_cached = extras::hdr_is_tonemap(fs->spirv, fs->hash) ? 1 : 0;
        fs->xc2_tonemap_cached = extras::hdr_is_xc2_tonemap(fs->spirv, fs->hash) ? 1 : 0;
        fs->tonemap_cached_gen = fs->gen;
    }
    const bool is_generic_tm = fs->tonemap_cached != 0;
    const bool is_xc2_tm = fs->xc2_tonemap_cached != 0;
    if (!is_generic_tm && !is_xc2_tm) return;

    Frame* F = replay_host_frame();
    Texture* cur_depth = replay_host_depth_tex();
    Texture* pbr_tex = nullptr;
    VkImageView pbr_view = VK_NULL_HANDLE;
    VkImage pbr_img = VK_NULL_HANDLE;
    if (extras::pbr_lighting_wanted()) {
        extras::pbr_note_diag_tonemap(fs->hash.c_str());
        if (g_pbr_gbuf_seen && !g_pbr_capture.attempted) {
            pbr_capture_now("tonemap");
        }
        if (g_pbr_shadow_mask_seen && !g_pbr_shadow_mask_captured) {
            pbr_capture_shadow_mask_now("tonemap");
        }
        if (!g_pbr_capture.valid) {
            if (!g_pbr_capture.attempted) extras::pbr_note_diag_skip("tm_no_gbuf");
        } else {
            TexResolved best_r{};
            const DescriptorBinding* best_b = nullptr;
            uint64_t best_area = 0;
            for (const BindingDesc& d : pl.bindings) {
                if (d.type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) continue;
                const DescriptorBinding& b = d.shader->refl.bindings[d.index];
                if (b.nvn.source != NvnSource::SamplerBinding && b.nvn.source != NvnSource::HandleInUniform) continue;
                if (replay_host_view_type_for(b) != VK_IMAGE_VIEW_TYPE_2D) continue;
                TexResolved r = replay_host_resolve_texture(d);
                if (!r.tex || !tex_gpu(r.tex) || tex_is_depth(r.tex) || replay_host_shares_image(r.tex, cur_depth)) continue;
                const VkExtent3D e = tex_image_extent(r.tex, 0);
                const uint64_t area = static_cast<uint64_t>(e.width) * e.height;
                if (area > best_area) { best_area = area; best_b = &b; best_r = r; }
            }
            if (!best_b || !best_r.tex) {
                extras::pbr_note_diag_skip("tm_no_2d_src");
            } else {
                extras::pbr_note_diag_scene_tex(best_r.tex->id);
                if (g_pbr_col) {
                    extras::pbr_note_diag_gbuf_meta(g_pbr_gbuf_draws, g_pbr_gbuf_draws_after,
                                                    g_pbr_col->id, g_pbr_etc ? g_pbr_etc->id : 0,
                                                    g_pbr_nom ? g_pbr_nom->id : 0, g_pbr_depth ? g_pbr_depth->id : 0, nullptr);
                }
                const VkExtent3D se = tex_image_extent(best_r.tex, 0);
                replay_host_end_pass();
                tex_ensure_current(best_r.tex, *F);
                tex_transition(best_r.tex, *F, tex_sampled_layout(best_r.tex));
                VkImageView src = tex_sampled_view(best_r.tex, replay_host_make_request(*best_b, best_r));
                if (!src) {
                    extras::pbr_note_diag_skip("tm_null_src_view");
                } else {
                    VkImageView late = VK_NULL_HANDLE;
                    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
                    Texture* dep = g_pbr_depth.get();
                    if (g_pbr_late_depth_mode > 0 && dep && tex_gpu(dep) && !replay_host_shares_image(dep, cur_depth)) {
                        tex_ensure_current(dep, *F);
                        layout = tex_sampled_layout(dep);
                        tex_transition(dep, *F, layout);
                        ViewRequest req;
                        req.depth_aspect = true;
                        late = tex_sampled_view(dep, req);
                    }
                    VkImageView rt1_view = VK_NULL_HANDLE;
                    VkImageLayout rt1_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                    Texture* rt1 = g_pbr_hdr_rt1.get();
                    if (rt1 && tex_gpu(rt1) && !replay_host_shares_image(rt1, target) &&
                        !replay_host_shares_image(rt1, best_r.tex) && !replay_host_shares_image(rt1, cur_depth)) {
                        const VkExtent3D e1 = tex_image_extent(rt1, 0);
                        if (e1.width >= 16 && e1.height >= 16) {
                            tex_ensure_current(rt1, *F);
                            rt1_layout = tex_sampled_layout(rt1);
                            tex_transition(rt1, *F, rt1_layout);
                            rt1_view = tex_sampled_view(rt1, ViewRequest{});
                        }
                    }
                    float tm_c3_3x = 0.0f;
                    if (fs->hash == "fc98f9a31ceeadc3") {
                        const ReplayUboBind u = replay_host_ubo(kFragment, 0);
                        if (u.addr && (u.size == 0 || u.size >= 64u)) {
                            if (const void* hp = host_ptr(u.addr)) {
                                float c3_tm[16] = {};
                                std::memcpy(c3_tm, hp, sizeof c3_tm);
                                if (std::isfinite(c3_tm[12]) && c3_tm[12] > 0.001f && c3_tm[12] < 200.0f) {
                                    tm_c3_3x = c3_tm[12];
                                }
                            }
                        }
                    }
                    // Effective exposure accounts for both explicit exposure multipliers (c3[18].w / fc98f9a3 c3[3].x)
                    // and map-lowered native bloom thresholds (c3[18].x < 1.0 in dark caverns).
                    const float base_exp = (std::max)(g_pbr_bloom_exp, tm_c3_3x);
                    const float tm_live_exp = (tm_c3_3x > 0.05f) ? tm_c3_3x : g_pbr_bloom_exp;
                    if (tm_live_exp > 0.05f && std::isfinite(tm_live_exp)) {
                        g_pbr_last_bloom_exp = tm_live_exp;
                    }
                    const float th_norm = (g_pbr_bloom_thresh > 0.05f && g_pbr_bloom_thresh < 4.0f) ? g_pbr_bloom_thresh : 1.0f;
                    const float eff_bloom_exp = (base_exp > 0.05f) ? std::clamp(base_exp / th_norm, 0.20f, 48.0f) : 0.0f;
                    static float s_last_logged_eff_exp = -1.0f;
                    static float s_last_logged_rt1_mul = -1.0f;
                    if (eff_bloom_exp > 0.0f &&
                        (s_last_logged_eff_exp < 0.0f ||
                         std::fabs(eff_bloom_exp - s_last_logged_eff_exp) > s_last_logged_eff_exp * 0.20f ||
                         std::fabs(g_pbr_bloom_rt1_mul - s_last_logged_rt1_mul) > 1.5f)) {
                        s_last_logged_eff_exp = eff_bloom_exp;
                        s_last_logged_rt1_mul = g_pbr_bloom_rt1_mul;
                        NXLOG_I(kTag, "pbr: bloom exposure live eff=%.3f (vbloom_exp=%.3f th=%.3f rt1=%.2f tm_c3_3x=%.3f)",
                                static_cast<double>(eff_bloom_exp), static_cast<double>(g_pbr_bloom_exp),
                                static_cast<double>(g_pbr_bloom_thresh), static_cast<double>(g_pbr_bloom_rt1_mul),
                                static_cast<double>(tm_c3_3x));
                    }
                    pbr_view = extras::pbr_evaluate(&device(), F->cb, src, tex_sampled_layout(best_r.tex),
                                                    late, layout,
                                                    VkExtent2D{se.width, se.height}, ++g_pbr_frame, F->serial, completed_serial(), &pbr_img,
                                                    late ? g_pbr_late_depth_mode : 0,
                                                    rt1_view, rt1_layout,
                                                    eff_bloom_exp, g_pbr_bloom_rt1_mul, tm_live_exp);
                    replay_host_mark_dirty(kAllDirty);
                    if (pbr_view) {
                        pbr_tex = best_r.tex;
                        g_su_tex = pbr_tex;
                        g_su_view = pbr_view;
                    }
                }
            }
        }
    }
    reset_pbr_per_frame_state(false);

    if (!is_generic_tm) return;

    if (extras::temporal_wanted()) {
        temporal_for_draw(pl, pbr_tex, pbr_view, pbr_img);
        return;
    }
    if (!extras::scene_upscale_wanted()) return;
    if (!tex_gpu(target)) return;
    const VkExtent3D te = tex_extent(target, 0);
    for (const BindingDesc& d : pl.bindings) {
        if (d.type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) continue;
        const DescriptorBinding& b = d.shader->refl.bindings[d.index];
        if (b.nvn.source != NvnSource::SamplerBinding && b.nvn.source != NvnSource::HandleInUniform) continue;
        if (replay_host_view_type_for(b) != VK_IMAGE_VIEW_TYPE_2D) continue;
        TexResolved r = replay_host_resolve_texture(d);
        if (!r.tex || !tex_gpu(r.tex) || replay_host_shares_image(r.tex, cur_depth)) continue;
        const VkExtent3D se = tex_extent(r.tex, 0);
        if (se.width >= te.width && se.height >= te.height) return;          // nothing to enlarge
        extras::SpatialUpscaler* su = extras::scene_upscaler(&device(), VkExtent2D{se.width, se.height}, VkExtent2D{te.width, te.height});
        if (!su) return;
        replay_host_end_pass();                                               // compute work cannot run inside a render pass
        VkImageView src = VK_NULL_HANDLE;
        if (pbr_tex == r.tex && pbr_view && pbr_img) {
            VkImageMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            mb.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            mb.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            mb.srcQueueFamilyIndex = mb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            mb.image = pbr_img;
            mb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.imageMemoryBarrierCount = 1;
            di.pImageMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(F->cb, &di);
            extras::pbr_note_out_layout(pbr_img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            src = pbr_view;
        } else {
            tex_ensure_current(r.tex, *F);
            tex_transition(r.tex, *F, tex_sampled_layout(r.tex));
            src = tex_sampled_view(r.tex, replay_host_make_request(b, r));
        }
        if (!src) return;
        VkImageView up = su->upscale(F->cb, src, VkExtent2D{se.width, se.height}, VkExtent2D{se.width, se.height}, VkExtent2D{te.width, te.height}, true,
                                     extras::scene_upscale_prescale(), extras::upscale_sharpness());
        if (up) {
            g_su_tex = r.tex;
            g_su_view = up;
        }
        return;
    }
}

bool replay_scene_upscale_override(const Texture* tex, VkImageView* out_view) {
    if (tex && tex == g_su_tex && g_su_view != VK_NULL_HANDLE) {
        *out_view = g_su_view;
        return true;
    }
    return false;
}

bool replay_pbr_dof_replace_draw(const ProgLayout& pl) {
    const ShaderInfo* fs = replay_host_stage(kFragment);
    if (!fs || fs->hash.empty()) return false;
    const char c0 = fs->hash[0];
    if (c0 != 'c' && c0 != '5' && c0 != '7' && c0 != 'b') return false;

    // Capture native DoF bokeh step UV from separable hex blur Pass 1 (c2a67517c3959729 fp_c3[1].xy).
    if (fs->hash == "c2a67517c3959729") {
        const ReplayUboBind u = replay_host_ubo(kFragment, 0);
        if (u.addr && (u.size == 0 || u.size >= 32u)) {
            if (const void* hp = host_ptr(u.addr)) {
                float c3_1[4] = {};
                std::memcpy(c3_1, static_cast<const uint8_t*>(hp) + 16u, sizeof c3_1);
                const float step_uv = std::hypot(c3_1[0], c3_1[1]);
                if (std::isfinite(step_uv) && step_uv > 1e-5f && step_uv < 0.05f) {
                    g_pbr_dof_step_uv = step_uv;
                }
            }
        }
        return false;
    }

    // Intercept all 3 native full-res DoF composite FS variants writing into the main HDR scene target:
    //   5902c268704f4372 (title/standard), 793ac0c55f8945df (field/cutscene), b05ab4239763ca67 (auto-focus/cutscene).
    const bool is_dof_comp = (fs->hash == "5902c268704f4372" ||
                              fs->hash == "793ac0c55f8945df" ||
                              fs->hash == "b05ab4239763ca67");
    if (!is_dof_comp) return false;
    if (replay_host_ncolor() != 1) return false;
    Texture* target = replay_host_color_tex(0);
    if (!target || !tex_gpu(target)) return false;

    const ReplayUboBind u = replay_host_ubo(kFragment, 0);
    if (!u.addr || (u.size != 0 && u.size < 32u)) return false;
    const void* hp = host_ptr(u.addr);
    if (!hp) return false;
    float coc[4] = {};
    std::memcpy(coc, static_cast<const uint8_t*>(hp) + 16u, sizeof coc);
    // For b05ab4239763ca67 (VS-forwarded focus/range), fall back to vp_c3[1].xy if fp_c3[1].xy is zero.
    if (fs->hash == "b05ab4239763ca67" && std::fabs(coc[1]) <= 1e-6f) {
        const ReplayUboBind vu = replay_host_ubo(kVertex, 0);
        if (vu.addr && (vu.size == 0 || vu.size >= 32u)) {
            if (const void* vhp = host_ptr(vu.addr)) {
                float vc3_1[4] = {};
                std::memcpy(vc3_1, static_cast<const uint8_t*>(vhp) + 16u, sizeof vc3_1);
                if (std::isfinite(vc3_1[0]) && std::isfinite(vc3_1[1]) && std::fabs(vc3_1[1]) > 1e-6f) {
                    coc[0] = vc3_1[0];
                    coc[1] = vc3_1[1];
                }
            }
        }
    }
    if (!std::isfinite(coc[0]) || !std::isfinite(coc[1]) || !std::isfinite(coc[2]) || !std::isfinite(coc[3])) return false;
    coc[1] = std::fabs(coc[1]);
    if (coc[1] <= 1e-6f || coc[2] <= 0.0005f) return false;

    // Native Pass 1 step_uv * 6 taps reproduces 720p-equivalent bokeh disc diameter; fallback 0.011 UV (~14 px @ 720p).
    const float radius_u = (g_pbr_dof_step_uv > 1e-5f)
        ? std::clamp(g_pbr_dof_step_uv * 6.0f, 0.004f, 0.028f)
        : 0.011f;

    auto publish_dof_status = [&](bool replaced) {
        extras::PbrDofStatusSnapshot st{};
        st.last_seen_frame = g_pbr_frame;
        st.replaced = replaced;
        std::snprintf(st.fs_hash, sizeof(st.fs_hash), "%s", fs->hash.c_str());
        st.focus_dist = coc[0];
        st.inv_range = coc[1];
        st.max_strength = coc[2];
        st.radius_u = radius_u;
        extras::set_pbr_dof_status_snapshot(st);
    };

    if (!extras::pbr_lighting_wanted()) {
        publish_dof_status(false);
        return false;
    }
    const extras::PbrGen2LightingLive light_live = extras::pbr_gen2_lighting_live();
    const extras::PbrDebugLive dbg = extras::pbr_debug_live();
    if (!light_live.enabled || !light_live.dof_enable || dbg.debug_view != 0) {
        publish_dof_status(false);
        return false;
    }

    const VkExtent3D te = tex_image_extent(target, 0);
    if (te.width < 64 || te.height < 64) {
        publish_dof_status(false);
        return false;
    }

    // Resolve binding 128 (full-res 24-bit linear depth; fp_t_tcb_8 on 5902c268/b05ab423, fp_t_tcb_A on 793ac0c5).
    TexResolved dep_r{};
    const DescriptorBinding* dep_b = nullptr;
    for (const BindingDesc& d : pl.bindings) {
        if (d.type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) continue;
        const DescriptorBinding& b = d.shader->refl.bindings[d.index];
        if (b.nvn.source != NvnSource::SamplerBinding && b.nvn.source != NvnSource::HandleInUniform) continue;
        if (replay_host_view_type_for(b) != VK_IMAGE_VIEW_TYPE_2D) continue;
        TexResolved r = replay_host_resolve_texture(d);
        if (!r.tex || !tex_gpu(r.tex) || replay_host_shares_image(r.tex, target)) continue;
        if (b.binding == 128u) {
            dep_r = r;
            dep_b = &b;
            break;
        }
        const VkExtent3D de = tex_image_extent(r.tex, 0);
        if (!dep_b && de.width == te.width && de.height == te.height) {
            dep_r = r;
            dep_b = &b;
        }
    }
    if (!dep_b || !dep_r.tex) {
        publish_dof_status(false);
        return false;
    }

    Frame* F = replay_host_frame();
    if (!F || !F->cb) {
        publish_dof_status(false);
        return false;
    }

    replay_host_end_pass();
    tex_ensure_current(target, *F);
    tex_transition(target, *F, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    tex_ensure_current(dep_r.tex, *F);
    const VkImageLayout dep_lay = tex_sampled_layout(dep_r.tex);
    tex_transition(dep_r.tex, *F, dep_lay);

    VkImageView scene_view = tex_sampled_view(target, ViewRequest{});
    VkImageView depth_view = tex_sampled_view(dep_r.tex, replay_host_make_request(*dep_b, dep_r));
    if (!scene_view || !depth_view) {
        publish_dof_status(false);
        return false;
    }

    const bool ran = extras::pbr_run_dof(&device(), F->cb,
                                         scene_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         depth_view, dep_lay,
                                         VkExtent2D{te.width, te.height}, coc,
                                         radius_u, F->serial, completed_serial());
    if (!ran) {
        publish_dof_status(false);
        return false;
    }

    tex_transition(target, *F, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    extras::pbr_copy_dof_back(&device(), F->cb, tex_image(target), VkExtent2D{te.width, te.height});
    replay_host_mark_dirty(kAllDirty);
    publish_dof_status(true);

    static std::string s_logged_dof_hash;
    if (s_logged_dof_hash != fs->hash) {
        s_logged_dof_hash = fs->hash;
        NXLOG_I(kTag, "pbr: R2-B foreground-safe DoF active (fs=%s %ux%u, focus=%.2fm, inv_range=%.4f, str=%.2f, gamma=%.2f, rad_u=%.4f)",
                fs->hash.c_str(), te.width, te.height,
                static_cast<double>(coc[0]), static_cast<double>(coc[1]),
                static_cast<double>(coc[2]), static_cast<double>(coc[3]),
                static_cast<double>(radius_u));
    }
    return true;
}

void replay_vanilla_bloom_prepare_draw() {
    g_vanilla_bloom_draw_scale = -1.0f;
    const ShaderInfo* fs = replay_host_stage(kFragment);
    const bool is_vbloom_pass = fs && replay_host_pass_ncolor() == 1 &&
                                replay_host_pass_color_fmt(0) == VK_FORMAT_R16G16B16A16_SFLOAT &&
                                replay_host_color_info().blend_enable_mask == 0;
    const bool is_vbloom_extract = is_vbloom_pass &&
                                   (fs->hash == "931dc23486c3f879" || fs->hash == "60e9f029daba9f13");
    if (is_vbloom_extract) {
        // Capture XC2's own live Auto-Exposure bloom scale (fp_c3[18].w) unconditionally on extract pass.
        const ReplayUboBind u = replay_host_ubo(kFragment, 0);
        if (u.addr && (u.size == 0 || u.size >= 320u)) {
            if (const void* hp = host_ptr(u.addr)) {
                float c3_18[4] = {}, c3_19[4] = {};
                std::memcpy(c3_18, static_cast<const uint8_t*>(hp) + 18u * 16u, sizeof c3_18);
                std::memcpy(c3_19, static_cast<const uint8_t*>(hp) + 19u * 16u, sizeof c3_19);
                if (std::isfinite(c3_18[3]) && c3_18[3] > 0.05f && c3_18[3] < 120.0f) {
                    g_pbr_bloom_exp = c3_18[3];
                    g_pbr_last_bloom_exp = c3_18[3];
                    if (std::isfinite(c3_18[0]) && c3_18[0] > 0.01f && c3_18[0] < 16.0f) {
                        g_pbr_bloom_thresh = c3_18[0];
                    }
                    if (std::isfinite(c3_18[2]) && c3_18[2] > 0.1f && c3_18[2] < 120.0f) {
                        g_pbr_bloom_rt1_mul = c3_18[2];
                    }
                    static bool s_logged_vbloom_exp = false;
                    if (!s_logged_vbloom_exp) {
                        s_logged_vbloom_exp = true;
                        NXLOG_I(kTag, "pbr: captured native bloom exposure c3[18]=(th=%.3f, sl=%.3f, rt1=%.3f, exp=%.3f) c3[19].w=%.3f",
                                static_cast<double>(c3_18[0]), static_cast<double>(c3_18[1]),
                                static_cast<double>(c3_18[2]), static_cast<double>(c3_18[3]),
                                static_cast<double>(c3_19[3]));
                    }
                }
            }
        }
    }
    const float vbloom_scale = extras::pbr_vanilla_bloom_scale();
    if (vbloom_scale < 0.999f) {
        if (is_vbloom_extract) {
            g_vanilla_bloom_pending = true;
        } else if (g_vanilla_bloom_pending && is_vbloom_pass && fs->hash == "7f43f36e5aa00367") {
            g_vanilla_bloom_pending = false;
            g_vanilla_bloom_draw_scale = vbloom_scale;
            replay_host_mark_dirty(kPipe);
            static bool logged_once = false;
            if (!logged_once) {
                logged_once = true;
                NXLOG_I(kTag, "pbr: vanilla Bloom source scaling active (scale=%.2f on first blur pass 7f43f36e5aa00367)",
                        static_cast<double>(vbloom_scale));
            }
        }
    } else {
        g_vanilla_bloom_pending = false;
    }
}

float replay_vanilla_bloom_active_scale() {
    return g_vanilla_bloom_draw_scale;
}

void replay_vanilla_bloom_abort_draw() {
    g_vanilla_bloom_draw_scale = -1.0f;
}

void replay_vanilla_bloom_finish_draw() {
    if (g_vanilla_bloom_draw_scale >= 0.0f) {
        g_vanilla_bloom_draw_scale = -1.0f;
        replay_host_mark_dirty(kPipe | kDynBlend);
    }
}

void replay_pbr_before_clear_target(Texture* ct, const char* trigger) {
    if (!ct || !extras::pbr_lighting_wanted()) return;
    if (g_pbr_gbuf_seen && !g_pbr_capture.attempted) {
        if (ct == g_pbr_col.get() || ct == g_pbr_etc.get() || ct == g_pbr_nom.get() || ct == g_pbr_vel.get()) {
            pbr_capture_now(trigger);
        }
    }
    if (g_pbr_shadow_mask_seen && !g_pbr_shadow_mask_captured) {
        if (ct == g_pbr_shadow_mask.get()) {
            pbr_capture_shadow_mask_now(trigger);
        }
    }
    if (g_pbr_deferred_seen && !g_pbr_surface_done) {
        if (ct == g_pbr_hdr_rt0.get() || ct == g_pbr_hdr_rt1.get()) {
            pbr_run_surface_now(trigger);
        }
    }
}

bool replay_pbr_sem_id_begin_pass(uint32_t ncolor, const Ref<Texture> color_tex[8], Texture* depth_tex,
                                  VkExtent2D extent, VkImageView* out_view, bool* out_clear) {
    if (!extras::pbr_semantic_id_wanted() || !out_view || !out_clear) return false;
    if (ncolor < 4u || ncolor > 7u || !depth_tex || extent.width < 320u || extent.height < 180u) return false;
    Texture* c0 = color_tex[0].get();
    Texture* c1 = color_tex[1].get();
    Texture* c2 = color_tex[2].get();
    if (!c0 || !c1 || !c2 || !tex_gpu(c0) || !tex_gpu(c1) || !tex_gpu(c2)) return false;
    const VkFormat f0 = tex_vk_format(c0);
    const VkFormat f1 = tex_vk_format(c1);
    const VkFormat f2 = tex_vk_format(c2);
    const bool ok0 = (f0 == VK_FORMAT_R8G8B8A8_UNORM || f0 == VK_FORMAT_R8G8B8A8_SRGB);
    const bool ok1 = (f1 == VK_FORMAT_R8G8B8A8_UNORM);
    const bool ok2 = (f2 == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || f2 == VK_FORMAT_R8G8B8A8_UNORM ||
                      f2 == VK_FORMAT_R16G16B16A16_SFLOAT);
    if (!ok0 || !ok1 || !ok2) return false;

    ensure_sem_table_loaded();
    if (!g_pbr_sem_img || g_pbr_sem_w != extent.width || g_pbr_sem_h != extent.height) {
        if (g_pbr_sem_img) {
            device().destroy_image(g_pbr_sem_img);
            g_pbr_sem_img = gfx::Image{};
        }
        gfx::ImageDesc d;
        d.format = VK_FORMAT_R8_UINT;
        d.width = extent.width;
        d.height = extent.height;
        d.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        d.name = "pbr_gbuf_sem_id";
        if (device().create_image(d, &g_pbr_sem_img) != VK_SUCCESS) {
            g_pbr_sem_w = g_pbr_sem_h = 0;
            g_pbr_sem_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            return false;
        }
        g_pbr_sem_w = extent.width;
        g_pbr_sem_h = extent.height;
        g_pbr_sem_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        g_pbr_sem_used_this_frame = false;
    }

    Frame* F = replay_host_frame();
    if (!F) return false;
    sem_transition(F->cb, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    *out_view = g_pbr_sem_img.view;
    *out_clear = !g_pbr_sem_used_this_frame;
    g_pbr_sem_used_this_frame = true;
    return true;
}

uint32_t replay_pbr_sem_id_for_draw(const ProgLayout& pl) {
    if (g_sem_table.empty()) return 0u;
    uint32_t best_id = 0u;
    uint32_t best_score = 0u;
    TexResolved tmp;
    for (uint32_t bi : pl.sampler_binding_idx) {
        const BindingDesc& d = pl.bindings[bi];
        if (d.nvn_stage != kFragment || !d.shader || d.index < 0) continue;
        const DescriptorBinding& b = d.shader->refl.bindings[d.index];
        if (replay_host_view_type_for(b) != VK_IMAGE_VIEW_TYPE_2D) continue;
        const TexResolved& r = replay_host_resolve_texture_ref(d, tmp);
        if (!r.tex || tex_is_depth(r.tex) || tex_gpu_rendered(r.tex)) continue;
        const SemanticTexHit hit = lookup_sem_for_tex(r.tex);
        if (hit.sem_id == 0u) continue;
        // Prefer Albedo maps (non_albedo_map bit1 == 0) strongly over normal/roughness/AO maps; break ties by confidence.
        const uint32_t is_albedo = ((hit.flags & 2u) == 0u) ? 1u : 0u;
        const uint32_t score = (is_albedo << 9u) | static_cast<uint32_t>(hit.conf);
        if (score > best_score) {
            best_score = score;
            best_id = hit.sem_id;
            if (is_albedo && hit.conf >= 220u) break;   // high-confidence albedo fast-exit
        }
    }
    return best_id;
}

void replay_pbr_hdr_shutdown() {
    if (g_pbr_sem_img) {
        device().destroy_image(g_pbr_sem_img);
        g_pbr_sem_img = gfx::Image{};
    }
    g_pbr_sem_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    g_pbr_sem_w = g_pbr_sem_h = 0;
    g_pbr_sem_used_this_frame = false;
    g_sem_tex_cache.clear();
    g_sem_table.clear();
    g_sem_table_tried = false;
    replay_tsr_cache_clear();
    g_su_tex = nullptr;
    g_su_view = VK_NULL_HANDLE;
    g_tsr_depth = Ref<Texture>{};
    g_scene_depth = Ref<Texture>{};
    g_scene_vp_valid = false;
    g_scene_vp_captured = false;
    g_scene_vp_w = 0;
    g_scene_vp_h = 0;
    g_vanilla_bloom_draw_scale = -1.0f;
    reset_pbr_per_frame_state(true);
    extras::pbr_shutdown();
}

Ref<Texture> take_scene_depth(int* out_depth_mode) {
    reset_pbr_per_frame_state(false);
    if (out_depth_mode) *out_depth_mode = g_scene_depth_mode;
    return g_scene_depth;
}

bool take_scene_camera(float out_vp[16], bool consume) {
    if (!out_vp) return false;
    if (g_scene_vp_captured) {
        std::memcpy(out_vp, g_scene_vp, sizeof g_scene_vp);
        if (consume) {
            g_scene_vp_captured = false;
            g_scene_vp_w = 0;
            g_scene_vp_h = 0;
        }
        return true;
    }
    if (!consume && g_scene_vp_valid) {
        std::memcpy(out_vp, g_scene_vp, sizeof g_scene_vp);
        return true;
    }
    if (consume) {
        g_scene_vp_valid = false;
        g_scene_vp_w = 0;
        g_scene_vp_h = 0;
    }
    return false;
}

}  // namespace nxrt::nvn::be::gpu
