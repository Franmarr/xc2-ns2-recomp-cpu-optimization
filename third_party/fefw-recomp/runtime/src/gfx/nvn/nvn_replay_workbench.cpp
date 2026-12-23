// SPDX-License-Identifier: GPL-3.0-or-later
// Authoring & diagnostic workbench tools extracted from nvn_replay.cpp:
//   - T1.2 Single-Frame On-Demand Deep Pick (with DeferredLight vs ForwardBlend separation)
//   - T2 One-Click GPU-Blit Texture Export (PNG)
//   - T3 Hash Texture Override Hot-Replace Loader (DDS/PNG + pack layering) & Diagnostic Magenta Highlight
//   - T1.5 Single-Frame Scene Scanner & Live Workbench JSON command bridge
// Render thread only; zero runtime cost when idle.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "nxrt/config.h"
#include "nxrt/extras.h"
#include "nxrt/log.h"
#include "nvn_dds.h"
#include "nvn_replay_hooks.h"

namespace nxrt::nvn::be::gpu {
namespace {

uint8_t classify_draw_pass_kind(uint32_t ncolor, bool has_depth, bool depth_test, bool depth_write,
                                bool blend_enabled, const BlendInfo& blend0, int depth_func) {
    if (ncolor >= 4 && has_depth && depth_test) return 1;      // GBuf
    if (ncolor == 0 && has_depth) return 2;                    // DepthOnly
    if (!depth_test) return 5;                                 // Post / Fullscreen / UI
    if (blend_enabled) {
        // Native classified deferred lighting passes (e.g. 1-2x R11G11B10F, D16 EQUAL, ONE/ONE additive, no depth write)
        // must not be lumped into ForwardBlend (transparent scene geometry).
        const bool additive_one_one =
            (blend0.src_rgb == NVN_BLEND_FUNC_ONE && blend0.dst_rgb == NVN_BLEND_FUNC_ONE &&
             (blend0.eq_rgb == 0 || blend0.eq_rgb == NVN_BLEND_EQUATION_ADD));
        if (!depth_write && depth_func == NVN_COMPARE_FUNC_EQUAL && additive_one_one) {
            return 6;  // DeferredLight
        }
        return 3;      // ForwardBlend (water, cloud sea, particles, glass)
    }
    return 4;          // ForwardOpaque
}

// ---- Shared helpers ------------------------------------------------------------------------------------------------------------
bool tex_is_srgb_vk(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_SRGB:
        case VK_FORMAT_R8G8_SRGB:
        case VK_FORMAT_R8G8B8_SRGB:
        case VK_FORMAT_B8G8R8_SRGB:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        case VK_FORMAT_BC2_SRGB_BLOCK:
        case VK_FORMAT_BC3_SRGB_BLOCK:
        case VK_FORMAT_BC7_SRGB_BLOCK:
        case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:
        case VK_FORMAT_ASTC_5x4_SRGB_BLOCK:
        case VK_FORMAT_ASTC_5x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_6x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:
        case VK_FORMAT_ASTC_8x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_8x6_SRGB_BLOCK:
        case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:
            return true;
        default:
            return false;
    }
}

std::filesystem::path tex_work_subdir(const char* sub) {
    const std::string save_dir = config_get_str("fs", "save_dir", "");
    std::filesystem::path base;
    if (!save_dir.empty()) {
        std::filesystem::path p(save_dir);
        if (p.has_parent_path()) base = p.parent_path();
    }
    if (base.empty()) base = "work";
    return base / sub;
}

uint64_t compute_tex_content_hash_raw(const Texture* t) {
    if (!t || !t->mem || t->storage_size == 0) return 0;
    uint64_t h = 14695981039346656037ull;
    auto mix_u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (i * 8)) & 0xFFu;
            h *= 1099511628211ull;
        }
    };
    mix_u64((static_cast<uint64_t>(t->b.width) << 32) | static_cast<uint64_t>(t->b.height));
    mix_u64((static_cast<uint64_t>(t->b.format) << 32) | static_cast<uint64_t>(t->storage_size));
    const uint8_t* p = t->mem;
    const size_t n = static_cast<size_t>(t->storage_size);
    const size_t head = std::min<size_t>(n, 2048u);
    for (size_t i = 0; i < head; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    if (n > head) {
        const size_t tail = std::min<size_t>(n - head, 2048u);
        const size_t off = n - tail;
        for (size_t i = 0; i < tail; ++i) {
            h ^= p[off + i];
            h *= 1099511628211ull;
        }
    }
    return h;
}

// ---- T1.2 Single-Frame On-Demand Deep Pick (zero cost when idle, strictly non-blocking) ----------------------------------------
constexpr uint32_t kDeepPickMax = 8192;
enum class DeepPickPhase : uint8_t { Idle = 0, Recording = 1, WaitingReadback = 2 };
VkQueryPool g_dpick_pool = VK_NULL_HANDLE;
gfx::Buffer g_dpick_buf;
DeepPickPhase g_dpick_phase = DeepPickPhase::Idle;
int64_t g_dpick_frame = -1;
uint64_t g_dpick_last_serial = 0;
uint32_t g_dpick_wait_ticks = 0;
uint32_t g_dpick_req_id = 0;
float g_dpick_qx = 0.0f;
float g_dpick_qy = 0.0f;
uint32_t g_dpick_total_draws = 0;
uint32_t g_dpick_used = 0;
uint32_t g_dpick_submit_start = 0;
uint32_t g_dpick_skip_occ = 0, g_dpick_skip_ncolor = 0, g_dpick_skip_ext = 0, g_dpick_skip_sc = 0;

struct DeepPickRec {
    uint32_t query = 0;
    extras::PbrDeepPickDraw draw;
};
std::vector<DeepPickRec> g_dpick_recs;
std::unordered_map<std::string, uint32_t> g_dpick_fs_uses;
std::unordered_map<uint32_t, uint32_t> g_dpick_tex_uses;
std::unordered_map<uint32_t, uint64_t> g_dpick_tex_hashes;
std::unordered_map<uint32_t, Ref<Texture>> g_dpick_tex_refs;

uint64_t deep_pick_tex_content_hash(const Texture* t) {
    if (!t || !t->mem || t->storage_size == 0) return 0;
    auto it = g_dpick_tex_hashes.find(t->id);
    if (it != g_dpick_tex_hashes.end()) return it->second;
    const uint64_t h = compute_tex_content_hash_raw(t);
    g_dpick_tex_hashes.emplace(t->id, h);
    return h;
}

void deep_pick_reset_scratch() {
    g_dpick_phase = DeepPickPhase::Idle;
    g_dpick_last_serial = 0;
    g_dpick_wait_ticks = 0;
    g_dpick_recs.clear();
    g_dpick_fs_uses.clear();
    g_dpick_tex_uses.clear();
    g_dpick_tex_hashes.clear();
    g_dpick_total_draws = 0;
    g_dpick_used = 0;
    g_dpick_submit_start = 0;
    g_dpick_skip_occ = g_dpick_skip_ncolor = g_dpick_skip_ext = g_dpick_skip_sc = 0;
}

void deep_pick_try_readback() {
    if (g_dpick_phase != DeepPickPhase::WaitingReadback) return;
    // Poll the live GPU timeline semaphore asynchronously until the captured command buffer(s) retire.
    const uint64_t done = poll_completed();
    if (g_dpick_last_serial != 0 && done < g_dpick_last_serial) {
        if (++g_dpick_wait_ticks < 240) return;
        NXLOG_W("dpick", "req#%u serial_timeout (done=%llu < want=%llu, queried=%u)",
                g_dpick_req_id, static_cast<unsigned long long>(done),
                static_cast<unsigned long long>(g_dpick_last_serial), g_dpick_used);
        extras::PbrDeepPickResult err{};
        err.request_id = g_dpick_req_id;
        err.qx = g_dpick_qx;
        err.qy = g_dpick_qy;
        std::snprintf(err.status, sizeof err.status, "serial_timeout (%llu/%llu)",
                      static_cast<unsigned long long>(done),
                      static_cast<unsigned long long>(g_dpick_last_serial));
        extras::pbr_deep_pick_publish(err);
        deep_pick_reset_scratch();
        return;
    }

    extras::PbrDeepPickResult res{};
    res.request_id = g_dpick_req_id;
    res.qx = g_dpick_qx;
    res.qy = g_dpick_qy;
    res.total_frame_draws = g_dpick_total_draws;
    res.queried_draws = g_dpick_used;
    const extras::WorldEnvDebugSnapshot env = extras::world_env_debug_snapshot();
    res.env_valid = env.valid;
    res.map_id = env.map_id;
    res.weather_id = env.current_weather_id;
    res.weather_slot = env.current_slot;
    res.time_hour = env.hour;
    res.time_minute = env.minute;
    std::snprintf(res.map_name, sizeof res.map_name, "%s", env.map_name);
    std::snprintf(res.map_res, sizeof res.map_res, "%s", env.map_res);

    if (g_dpick_pool != VK_NULL_HANDLE && g_dpick_used > 0 && g_dpick_buf && g_dpick_buf.mapped) {
        uint32_t pk_cnt[7] = {};
        for (const DeepPickRec& rec : g_dpick_recs) {
            if (rec.draw.pass_kind < 7) ++pk_cnt[rec.draw.pass_kind];
        }
        device().invalidate_buffer(g_dpick_buf);
        const uint64_t* counts = reinterpret_cast<const uint64_t*>(g_dpick_buf.mapped);
        NXLOG_I("dpick", "diag: copied=%u/%u skips(occ=%u ncolor=%u ext=%u sc=%u) passes(gbuf=%u depth=%u fwdB=%u fwdO=%u defL=%u post=%u other=%u)",
                g_dpick_submit_start, g_dpick_used,
                g_dpick_skip_occ, g_dpick_skip_ncolor, g_dpick_skip_ext, g_dpick_skip_sc,
                pk_cnt[1], pk_cnt[2], pk_cnt[3], pk_cnt[4], pk_cnt[6], pk_cnt[5], pk_cnt[0]);
        std::vector<extras::PbrDeepPickDraw> all_hits;
        for (const DeepPickRec& rec : g_dpick_recs) {
            if (rec.query >= g_dpick_submit_start) continue;
            const uint64_t smp = counts[rec.query];
            if (smp == 0) continue;
            extras::PbrDeepPickDraw d = rec.draw;
            d.samples = smp;
            if (d.fs_hash[0]) {
                auto it = g_dpick_fs_uses.find(d.fs_hash);
                if (it != g_dpick_fs_uses.end()) d.fs_frame_uses = it->second;
            }
            for (uint32_t ti = 0; ti < d.tex_count; ++ti) {
                auto it = g_dpick_tex_uses.find(d.tex[ti].tex_id);
                if (it != g_dpick_tex_uses.end()) d.tex[ti].frame_uses = it->second;
            }
            all_hits.push_back(d);
        }
        // Prioritize scene geometry & forward transparents (water/cloud sea/VFX) ahead of deferred lighting & fullscreen post passes.
        auto pass_rank = [](uint8_t k) -> int {
            switch (k) {
                case 1: return 0;  // GBuf (opaque character/world)
                case 4: return 1;  // ForwardOpaque
                case 3: return 2;  // ForwardBlend (water, cloud sea, particles, crystal)
                case 2: return 3;  // DepthOnly
                case 6: return 4;  // DeferredLight (classified fullscreen lighting)
                case 5: return 5;  // Post / Fullscreen / UI
                default: return 6;
            }
        };
        std::stable_sort(all_hits.begin(), all_hits.end(), [&](const auto& a, const auto& b) {
            const int ra = pass_rank(a.pass_kind), rb = pass_rank(b.pass_kind);
            if (ra != rb) return ra < rb;
            return a.draw_index < b.draw_index;
        });
        const uint32_t total_hits = static_cast<uint32_t>(all_hits.size());
        res.hits = std::move(all_hits);
        res.hit_count = total_hits;
        res.valid = true;
        std::snprintf(res.status, sizeof res.status, "ok (%u/%u hits, %u of %u queried)",
                      res.hit_count, total_hits, g_dpick_submit_start, res.queried_draws);
        NXLOG_I("dpick", "req#%u done: %s (total_draws=%u)", g_dpick_req_id, res.status, res.total_frame_draws);
    } else {
        res.valid = true;
        std::snprintf(res.status, sizeof res.status, "no_queries (total=%u)", g_dpick_total_draws);
        NXLOG_I("dpick", "req#%u done: %s", g_dpick_req_id, res.status);
    }

    extras::pbr_deep_pick_publish(res);
    // Live workbench bridge: persist the latest clicked pixel's hit layers to work/scene_scan/picked_asset.json
    if (res.valid) {
        const auto dir = tex_work_subdir("scene_scan");
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const auto tmp_path = dir / "picked_asset.json.tmp";
        const auto out_path = dir / "picked_asset.json";
        if (FILE* fp = std::fopen(tmp_path.string().c_str(), "wb")) {
            std::fprintf(fp, "{\n  \"request_id\": %u,\n  \"map_id\": %d,\n  \"map_res\": \"%s\",\n  \"map_name\": \"%s\",\n  \"weather_id\": %d,\n  \"qx\": %.5f,\n  \"qy\": %.5f,\n  \"status\": \"%s\",\n  \"hits\": [\n",
                         res.request_id, res.map_id, res.map_res, res.map_name, res.weather_id,
                         res.qx, res.qy, res.status);
            for (uint32_t i = 0; i < res.hit_count; ++i) {
                const auto& d = res.hits[i];
                std::fprintf(fp, "    {\"layer\": %u, \"pass_kind\": %u, \"draw_index\": %u, \"ncolor\": %u, \"blend\": %d, \"fs_hash\": \"%s\", \"vs_hash\": \"%s\", \"fs_frame_uses\": %u, \"rt_w\": %u, \"rt_h\": %u, \"targets\": [",
                             i, static_cast<unsigned>(d.pass_kind), d.draw_index, static_cast<unsigned>(d.ncolor),
                             d.blend_enabled ? 1 : 0, d.fs_hash, d.vs_hash, d.fs_frame_uses, d.rt_w, d.rt_h);
                for (uint32_t j = 0; j < d.target_count; ++j) {
                    const auto& t = d.targets[j];
                    std::fprintf(fp, "%s{\"vk_format\":%u,\"write_mask\":%u,\"blend\":%u,"
                                 "\"rgb_src_dst_op\":[%u,%u,%u],\"alpha_src_dst_op\":[%u,%u,%u]}",
                                 j ? "," : "", t.format, unsigned(t.mask), unsigned(t.blend),
                                 unsigned(t.src_rgb), unsigned(t.dst_rgb), unsigned(t.op_rgb),
                                 unsigned(t.src_a), unsigned(t.dst_a), unsigned(t.op_a));
                }
                std::fprintf(fp, "], \"depth_test\":%d, \"depth_write\":%d, \"samples\":%llu, \"textures\": [\n",
                             int(d.depth_test), int(d.depth_write), static_cast<unsigned long long>(d.samples));
                for (uint32_t ti = 0; ti < d.tex_count; ++ti) {
                    const auto& t = d.tex[ti];
                    std::fprintf(fp, "      {\"slot\": \"s%ub%u\", \"tex_id\": %u, \"width\": %u, \"height\": %u, \"fmt\": \"%s\", \"hash\": \"%016llx\", \"is_rt\": %s, \"frame_uses\": %u}%s\n",
                                 static_cast<unsigned>(t.set), static_cast<unsigned>(t.binding), t.tex_id, t.width, t.height,
                                 t.fmt, static_cast<unsigned long long>(t.content_hash),
                                 t.is_rt ? "true" : "false", t.frame_uses,
                                 (ti + 1 < d.tex_count) ? "," : "");
                }
                std::fprintf(fp, "    ]}%s\n", (i + 1 < res.hit_count) ? "," : "");
            }
            std::fprintf(fp, "  ]\n}\n");
            std::fclose(fp);
            std::filesystem::rename(tmp_path, out_path, ec);
            if (ec) {
                std::filesystem::copy_file(tmp_path, out_path, std::filesystem::copy_options::overwrite_existing, ec);
                std::filesystem::remove(tmp_path, ec);
            }
        }
    }
    deep_pick_reset_scratch();
}

void deep_pick_frame_begin(Frame& f) {
    const int64_t now_frame = static_cast<int64_t>(counters().presents.load());
    if (g_dpick_phase == DeepPickPhase::Recording) {
        if (now_frame != g_dpick_frame) {
            g_dpick_phase = DeepPickPhase::WaitingReadback;
            g_dpick_wait_ticks = 0;
        } else {
            // Another submission within the same captured frame: track its latest serial.
            if (f.serial > g_dpick_last_serial) g_dpick_last_serial = f.serial;
            return;
        }
    }
    if (g_dpick_phase == DeepPickPhase::WaitingReadback) {
        deep_pick_try_readback();
        if (g_dpick_phase != DeepPickPhase::Idle) return;
    }

    uint32_t req_id = 0;
    float qx = 0.0f, qy = 0.0f;
    if (!extras::pbr_deep_pick_consume(&req_id, &qx, &qy)) return;
    g_dpick_tex_refs.clear();

    if (g_dpick_pool == VK_NULL_HANDLE) {
        VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_OCCLUSION;
        qi.queryCount = kDeepPickMax;
        if (vkCreateQueryPool(vkdev(), &qi, nullptr, &g_dpick_pool) != VK_SUCCESS) {
            g_dpick_pool = VK_NULL_HANDLE;
            extras::PbrDeepPickResult err{};
            err.request_id = req_id;
            std::snprintf(err.status, sizeof err.status, "pool_create_fail");
            extras::pbr_deep_pick_publish(err);
            return;
        }
    }
    g_dpick_phase = DeepPickPhase::Recording;
    g_dpick_frame = now_frame;
    g_dpick_last_serial = f.serial;
    g_dpick_wait_ticks = 0;
    g_dpick_req_id = req_id;
    g_dpick_qx = qx;
    g_dpick_qy = qy;
    g_dpick_total_draws = 0;
    g_dpick_used = 0;
    g_dpick_submit_start = 0;
    g_dpick_skip_occ = g_dpick_skip_ncolor = g_dpick_skip_ext = g_dpick_skip_sc = 0;
    g_dpick_recs.clear();
    g_dpick_fs_uses.clear();
    g_dpick_tex_uses.clear();
    g_dpick_tex_hashes.clear();
    vkCmdResetQueryPool(f.cb, g_dpick_pool, 0, kDeepPickMax);
}

void deep_pick_end_submit(Frame& f) {
    if (g_dpick_phase != DeepPickPhase::Recording || g_dpick_pool == VK_NULL_HANDLE) return;
    if (g_dpick_used <= g_dpick_submit_start) return;
    if (!g_dpick_buf) {
        if (device().create_buffer(kDeepPickMax * sizeof(uint64_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   gfx::MemoryUse::Readback, &g_dpick_buf, "dpick_readback") != VK_SUCCESS) {
            return;
        }
    }
    const uint32_t first = g_dpick_submit_start;
    const uint32_t count = g_dpick_used - first;
    vkCmdCopyQueryPoolResults(f.cb, g_dpick_pool, first, count, g_dpick_buf.buffer,
                              static_cast<VkDeviceSize>(first) * sizeof(uint64_t), sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(f.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    g_dpick_submit_start = g_dpick_used;
    if (f.serial > g_dpick_last_serial) g_dpick_last_serial = f.serial;
}

void deep_pick_shutdown() {
    deep_pick_reset_scratch();
    g_dpick_tex_refs.clear();
    if (g_dpick_buf) {
        device().destroy_buffer(g_dpick_buf);
        g_dpick_buf = gfx::Buffer();
    }
    if (g_dpick_pool != VK_NULL_HANDLE && vkdev() != VK_NULL_HANDLE) {
        vkDestroyQueryPool(vkdev(), g_dpick_pool, nullptr);
    }
    g_dpick_pool = VK_NULL_HANDLE;
}

// ---- T2 One-Click GPU-Blit Texture Export (PNG) --------------------------------------------------------------------------------
struct TexExportJob {
    bool active = false;
    uint64_t serial = 0;
    uint32_t tex_id = 0;
    uint64_t hash = 0;
    uint32_t w = 0, h = 0;
    bool srgb = false;
    std::string out_path;
    gfx::Image tmp_img;
    gfx::Buffer rb_buf;
};
TexExportJob g_tex_exp;

void tex_export_cleanup() {
    if (g_tex_exp.tmp_img) {
        device().destroy_image(g_tex_exp.tmp_img);
        g_tex_exp.tmp_img = gfx::Image{};
    }
    if (g_tex_exp.rb_buf) {
        device().destroy_buffer(g_tex_exp.rb_buf);
        g_tex_exp.rb_buf = gfx::Buffer{};
    }
    g_tex_exp.active = false;
}

void tex_export_tick(Frame& f) {
    if (g_tex_exp.active) {
        if (poll_completed() < g_tex_exp.serial) return;
        device().invalidate_buffer(g_tex_exp.rb_buf);
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(g_tex_exp.out_path).parent_path(), ec);
        const bool ok = g_tex_exp.rb_buf.mapped &&
                        gfx::save_png_rgba(g_tex_exp.out_path, static_cast<const uint8_t*>(g_tex_exp.rb_buf.mapped),
                                           g_tex_exp.w, g_tex_exp.h);
        extras::TexExportStatus st{};
        st.ok = ok;
        st.pending = false;
        st.tex_id = g_tex_exp.tex_id;
        st.content_hash = g_tex_exp.hash;
        std::snprintf(st.path, sizeof st.path, "%s", g_tex_exp.out_path.c_str());
        if (ok) {
            std::snprintf(st.message, sizeof st.message, "exported %ux%u (%s)", g_tex_exp.w, g_tex_exp.h,
                          g_tex_exp.srgb ? "sRGB" : "UNORM");
            NXLOG_I("nvn.tex", "T2 exported t%u (%016llx) %ux%u %s -> %s", g_tex_exp.tex_id,
                    static_cast<unsigned long long>(g_tex_exp.hash), g_tex_exp.w, g_tex_exp.h,
                    g_tex_exp.srgb ? "sRGB" : "UNORM", g_tex_exp.out_path.c_str());
        } else {
            std::snprintf(st.message, sizeof st.message, "save_png_rgba failed");
        }
        extras::pbr_publish_tex_export_status(st);
        tex_export_cleanup();
        return;
    }

    uint32_t req_id = 0;
    uint64_t req_hash = 0;
    if (!extras::pbr_take_tex_export_request(&req_id, &req_hash)) return;

    auto fail = [&](const char* msg) {
        extras::TexExportStatus st{};
        st.ok = false;
        st.pending = false;
        st.tex_id = req_id;
        st.content_hash = req_hash;
        std::snprintf(st.message, sizeof st.message, "%s", msg);
        extras::pbr_publish_tex_export_status(st);
    };

    auto it = g_dpick_tex_refs.find(req_id);
    if (it == g_dpick_tex_refs.end() || !it->second) { fail("texture handle expired (re-pick first)"); return; }
    Texture* t = it->second.get();
    if (!tex_gpu(t)) { fail("texture has no GPU image"); return; }
    const VkImage src_img = tex_image(t);
    if (src_img == VK_NULL_HANDLE) { fail("texture has null VkImage"); return; }
    tex_ensure_current(t, f);
    const VkExtent3D e = tex_image_extent(t, 0);
    if (e.width == 0 || e.height == 0) { fail("zero texture extent"); return; }

    // Same-space alignment prevents double-gamma: *_SRGB -> R8G8B8A8_SRGB, *_UNORM -> R8G8B8A8_UNORM.
    const bool is_srgb = tex_is_srgb_vk(t->fmt ? t->fmt->vk : VK_FORMAT_UNDEFINED);
    gfx::ImageDesc id;
    id.format = is_srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    id.width = e.width;
    id.height = e.height;
    id.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    id.create_view = false;
    id.name = "tex_export_tmp";
    if (device().create_image(id, &g_tex_exp.tmp_img) != VK_SUCCESS) { fail("create tmp image failed"); return; }

    const VkDeviceSize rb_bytes = static_cast<VkDeviceSize>(e.width) * e.height * 4u;
    if (device().create_buffer(rb_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, gfx::MemoryUse::Readback,
                               &g_tex_exp.rb_buf, "tex_export_rb") != VK_SUCCESS) {
        tex_export_cleanup();
        fail("create readback buffer failed");
        return;
    }

    const VkImageLayout prev_lay = tex_layout(t);
    tex_transition(t, f, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

    VkImageMemoryBarrier2 b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b0.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    b0.dstStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
    b0.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b0.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b0.image = g_tex_exp.tmp_img.image;
    b0.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo di0{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di0.imageMemoryBarrierCount = 1;
    di0.pImageMemoryBarriers = &b0;
    vkCmdPipelineBarrier2(f.cb, &di0);

    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {static_cast<int32_t>(e.width), static_cast<int32_t>(e.height), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {static_cast<int32_t>(e.width), static_cast<int32_t>(e.height), 1};
    vkCmdBlitImage(f.cb, src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   g_tex_exp.tmp_img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);

    tex_transition(t, f, prev_lay == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : prev_lay);

    VkImageMemoryBarrier2 b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b1.srcStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
    b1.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b1.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    b1.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b1.image = g_tex_exp.tmp_img.image;
    b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo di1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di1.imageMemoryBarrierCount = 1;
    di1.pImageMemoryBarriers = &b1;
    vkCmdPipelineBarrier2(f.cb, &di1);

    VkBufferImageCopy cp{};
    cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cp.imageExtent = {e.width, e.height, 1};
    vkCmdCopyImageToBuffer(f.cb, g_tex_exp.tmp_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           g_tex_exp.rb_buf.buffer, 1, &cp);

    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo di2{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di2.memoryBarrierCount = 1;
    di2.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(f.cb, &di2);

    char fname[96];
    std::snprintf(fname, sizeof fname, "%016llx_t%u.png", static_cast<unsigned long long>(req_hash), req_id);
    g_tex_exp.active = true;
    g_tex_exp.serial = f.serial;
    g_tex_exp.tex_id = req_id;
    g_tex_exp.hash = req_hash;
    g_tex_exp.w = e.width;
    g_tex_exp.h = e.height;
    g_tex_exp.srgb = is_srgb;
    g_tex_exp.out_path = (tex_work_subdir("tex_export") / fname).string();
}

// ---- T3 Hash Texture Hot-Replace Loader (DDS/PNG) & Diagnostic Highlight -------------------------------------------------------
struct TexOvrKey {
    uint64_t hash = 0;
    bool srgb = false;
    bool operator==(const TexOvrKey& o) const { return hash == o.hash && srgb == o.srgb; }
};
struct TexOvrKeyHash {
    size_t operator()(const TexOvrKey& k) const {
        return static_cast<size_t>(k.hash ^ (k.srgb ? 0x9e3779b97f4a7c15ull : 0ull));
    }
};
struct TexOvrFile {
    std::string path;
    bool is_dds = false;
    int priority = 0;
    std::string pack_name;
};
struct TexOvrEntry {
    gfx::Image img;
    uint32_t w = 0, h = 0, mips = 1;
    uint64_t vram_bytes = 0;
    const char* fmt_name = "RGBA8";
    bool failed = false;
};
struct RetiredImg { uint64_t serial = 0; gfx::Image img; };
struct RetiredBuf { uint64_t serial = 0; gfx::Buffer buf; };

bool g_tex_ovr_active = false;
uint32_t g_tex_ovr_last_seq = 0;
uint32_t g_tex_ovr_pack_count = 0;
std::string g_tex_ovr_dir;
std::unordered_map<uint64_t, TexOvrFile> g_tex_ovr_files;
std::unordered_map<uint32_t, uint64_t> g_tex_ovr_id_hash;
std::unordered_map<TexOvrKey, TexOvrEntry, TexOvrKeyHash> g_tex_ovr_gpu;
std::unordered_set<TexOvrKey, TexOvrKeyHash> g_tex_ovr_queued;
std::vector<TexOvrKey> g_tex_ovr_pending;
std::unordered_set<uint64_t> g_tex_ovr_hit_hashes;
std::vector<RetiredImg> g_tex_ovr_retire_imgs;
std::vector<RetiredBuf> g_tex_ovr_retire_bufs;

bool parse_hex16_prefix(const std::string& stem, uint64_t* out) {
    if (stem.size() < 16) return false;
    uint64_t v = 0;
    for (int i = 0; i < 16; ++i) {
        const unsigned char c = static_cast<unsigned char>(stem[i]);
        uint64_t d = 0;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10 + (c - 'A');
        else return false;
        v = (v << 4) | d;
    }
    if (stem.size() > 16 && stem[16] != '_' && stem[16] != '-' && stem[16] != '.') return false;
    *out = v;
    return true;
}

void tex_override_publish_stats(const char* msg = nullptr) {
    extras::TexOverrideStats st{};
    st.enabled = extras::pbr_tex_override_enabled();
    st.scanned_files = static_cast<uint32_t>(g_tex_ovr_files.size());
    uint32_t dds_cnt = 0, png_cnt = 0;
    for (const auto& kv : g_tex_ovr_files) {
        if (kv.second.is_dds) ++dds_cnt;
        else ++png_cnt;
    }
    st.scanned_dds = dds_cnt;
    st.scanned_png = png_cnt;
    st.pack_count = g_tex_ovr_pack_count;
    uint32_t ok_gpu = 0;
    uint64_t vram_sum = 0;
    for (const auto& kv : g_tex_ovr_gpu) {
        if (!kv.second.failed && kv.second.img) {
            ++ok_gpu;
            vram_sum += kv.second.vram_bytes;
        }
    }
    st.loaded_gpu = ok_gpu;
    st.vram_bytes = vram_sum;
    st.active_hits = static_cast<uint32_t>(g_tex_ovr_hit_hashes.size());
    st.generation = g_tex_ovr_last_seq;
    std::snprintf(st.dir, sizeof st.dir, "%s", g_tex_ovr_dir.c_str());
    if (msg) std::snprintf(st.last_msg, sizeof st.last_msg, "%s", msg);
    extras::pbr_publish_tex_override_stats(st);
}

void tex_override_reclaim_retired() {
    const uint64_t done = poll_completed();
    for (auto it = g_tex_ovr_retire_bufs.begin(); it != g_tex_ovr_retire_bufs.end();) {
        if (done >= it->serial) {
            device().destroy_buffer(it->buf);
            it = g_tex_ovr_retire_bufs.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_tex_ovr_retire_imgs.begin(); it != g_tex_ovr_retire_imgs.end();) {
        if (done >= it->serial) {
            device().destroy_image(it->img);
            it = g_tex_ovr_retire_imgs.erase(it);
        } else {
            ++it;
        }
    }
}

std::filesystem::path tex_override_root_dir() {
    if (const char* env_dir = std::getenv("NXRT_TEX_OVERRIDE_DIR"); env_dir && env_dir[0]) {
        return std::filesystem::path(env_dir);
    }
    std::error_code ec;
    const std::filesystem::path local_dir = std::filesystem::current_path(ec) / "tex_override";
    if (!ec && std::filesystem::is_directory(local_dir, ec)) {
        return local_dir;
    }
    const std::string save_dir = config_get_str("fs", "save_dir", "");
    if (!save_dir.empty()) {
        std::filesystem::path p(save_dir);
        if (p.has_parent_path()) {
            const std::filesystem::path parent = p.parent_path();
            if (!parent.empty() && parent != ".") {
                return parent / "tex_override";
            }
        }
    }
    // Packaged installs use relative `save_dir = save` next to xc2_boot.exe -> resolve to `<install_root>/tex_override`.
    return local_dir.empty() ? std::filesystem::path("tex_override") : local_dir;
}

void tex_override_scan(uint64_t retire_serial) {
    for (auto& kv : g_tex_ovr_gpu) {
        if (kv.second.img) g_tex_ovr_retire_imgs.push_back({retire_serial, kv.second.img});
    }
    g_tex_ovr_gpu.clear();
    g_tex_ovr_queued.clear();
    g_tex_ovr_pending.clear();
    g_tex_ovr_files.clear();
    g_tex_ovr_id_hash.clear();
    g_tex_ovr_hit_hashes.clear();
    g_tex_ovr_pack_count = 0;

    const std::filesystem::path dir = tex_override_root_dir();
    g_tex_ovr_dir = dir.string();
    std::error_code ec;

    auto ends_with_ci = [](const std::string& s, const char* suf) {
        const size_t sl = std::strlen(suf);
        if (s.size() < sl) return false;
        for (size_t i = 0; i < sl; ++i) {
            if (std::tolower(static_cast<unsigned char>(s[s.size() - sl + i])) != suf[i]) return false;
        }
        return true;
    };

    auto register_candidate = [&](const std::filesystem::path& p, int layer_order, const std::string& pack_name) {
        std::string ext = p.extension().string();
        for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        const bool is_dds = (ext == ".dds");
        const bool is_png = (ext == ".png");
        if (!is_dds && !is_png) return;
        uint64_t h = 0;
        if (!parse_hex16_prefix(p.stem().string(), &h)) return;
        auto it = g_tex_ovr_files.find(h);
        if (it == g_tex_ovr_files.end()) {
            g_tex_ovr_files.emplace(h, TexOvrFile{p.string(), is_dds, layer_order, pack_name});
            return;
        }
        // Higher layer always overrides lower layer; within the same layer, .dds beats .png.
        if (layer_order > it->second.priority || (layer_order == it->second.priority && is_dds && !it->second.is_dds)) {
            it->second = TexOvrFile{p.string(), is_dds, layer_order, pack_name};
        }
    };

    if (std::filesystem::exists(dir, ec) && std::filesystem::is_directory(dir, ec)) {
        // Optional launcher-managed _order.json: {"order": ["top_wins", ...], "disabled": ["off_pack", ...]}.
        dds::OrderConfig order_cfg{};
        const std::filesystem::path order_path = dir / "_order.json";
        if (std::filesystem::is_regular_file(order_path, ec)) {
            std::ifstream oifs(order_path, std::ios::binary);
            if (oifs) {
                std::string otxt((std::istreambuf_iterator<char>(oifs)), std::istreambuf_iterator<char>());
                dds::parse_order_json(otxt, &order_cfg);
            }
        }
        std::unordered_map<std::string, int> order_rank;
        if (order_cfg.present) {
            for (size_t i = 0; i < order_cfg.order.size(); ++i) {
                order_rank.emplace(order_cfg.order[i], static_cast<int>(i));
            }
        }
        std::unordered_set<std::string> disabled_set(order_cfg.disabled.begin(), order_cfg.disabled.end());

        struct PackDir {
            std::filesystem::path path;
            std::string dir_name;
            dds::PackMeta meta;
            int order_idx = -1;  // >=0 when listed in _order.json (0 = highest priority)
        };
        std::vector<PackDir> packs;
        std::vector<std::filesystem::path> root_files;

        for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
            const std::filesystem::path p = ent.path();
            if (ent.is_regular_file(ec)) {
                root_files.push_back(p);
                continue;
            }
            if (!ent.is_directory(ec)) continue;
            const std::string dname = p.filename().string();
            if (dname.empty() || dname[0] == '.' || ends_with_ci(dname, "_disabled") || ends_with_ci(dname, ".disabled")) {
                continue;
            }
            dds::PackMeta meta{};
            meta.name = dname;
            const std::filesystem::path meta_path = p / "pack.json";
            if (std::filesystem::is_regular_file(meta_path, ec)) {
                std::ifstream ifs(meta_path, std::ios::binary);
                if (ifs) {
                    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    dds::parse_pack_meta(txt, &meta);
                }
            }
            int oidx = -1;
            if (order_cfg.present) {
                if (disabled_set.count(dname)) continue;
                auto oit = order_rank.find(dname);
                if (oit != order_rank.end()) {
                    oidx = oit->second;
                } else if (!meta.enabled) {
                    continue;
                }
            } else if (!meta.enabled) {
                continue;
            }
            packs.push_back({p, dname, std::move(meta), oidx});
        }

        // Deterministic pack load order (lowest priority first, highest priority last so higher layer_order wins):
        // - Unlisted packs load first in ascending (priority, dir_name) order.
        // - Packs listed in _order.json load after unlisted packs in reverse order index (index 0 loads last and wins).
        std::sort(packs.begin(), packs.end(), [](const PackDir& a, const PackDir& b) {
            const bool a_ord = a.order_idx >= 0;
            const bool b_ord = b.order_idx >= 0;
            if (a_ord != b_ord) return !a_ord;  // unlisted before ordered
            if (a_ord) return a.order_idx > b.order_idx;  // larger index first, index 0 last (highest priority)
            if (a.meta.priority != b.meta.priority) return a.meta.priority < b.meta.priority;
            return a.dir_name < b.dir_name;
        });

        int layer_order = 1;
        for (const auto& pk : packs) {
            std::vector<std::filesystem::path> pk_files;
            std::error_code rec_ec;
            for (const auto& ent : std::filesystem::recursive_directory_iterator(
                     pk.path, std::filesystem::directory_options::skip_permission_denied, rec_ec)) {
                if (ent.is_regular_file(rec_ec)) pk_files.push_back(ent.path());
            }
            std::sort(pk_files.begin(), pk_files.end());
            uint32_t pk_dds = 0, pk_png = 0;
            for (const auto& f : pk_files) {
                std::string ext = f.extension().string();
                for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                uint64_t h = 0;
                if ((ext == ".dds" || ext == ".png") && parse_hex16_prefix(f.stem().string(), &h)) {
                    if (ext == ".dds") ++pk_dds;
                    else ++pk_png;
                }
                register_candidate(f, layer_order, pk.meta.name);
            }
            if (pk_dds > 0 || pk_png > 0) {
                ++g_tex_ovr_pack_count;
                NXLOG_I("nvn.tex", "T3 tex_override: pack %s: %u file(s) (%u DDS, %u PNG)",
                        pk.dir_name.c_str(), pk_dds + pk_png, pk_dds, pk_png);
            }
            ++layer_order;
        }

        // Root loose files always have highest priority for rapid developer iteration.
        std::sort(root_files.begin(), root_files.end());
        for (const auto& f : root_files) {
            register_candidate(f, layer_order + 1000, "root");
        }
    }

    uint32_t dds_cnt = 0, png_cnt = 0;
    for (const auto& kv : g_tex_ovr_files) {
        if (kv.second.is_dds) ++dds_cnt;
        else ++png_cnt;
    }
    g_tex_ovr_active = extras::pbr_tex_override_enabled() && !g_tex_ovr_files.empty();
    char msg[128];
    std::snprintf(msg, sizeof msg, "scanned %u DDS + %u PNG (%u packs)", dds_cnt, png_cnt, g_tex_ovr_pack_count);
    tex_override_publish_stats(msg);
    if (!g_tex_ovr_files.empty()) {
        NXLOG_I("nvn.tex", "T3 tex_override: indexed %zu override(s) (%u DDS, %u PNG, %u pack(s)) in %s",
                g_tex_ovr_files.size(), dds_cnt, png_cnt, g_tex_ovr_pack_count, g_tex_ovr_dir.c_str());
    }
}

void tex_override_upload_one(Frame& f, const TexOvrKey& key) {
    TexOvrEntry& ent = g_tex_ovr_gpu[key];
    auto fit = g_tex_ovr_files.find(key.hash);
    if (fit == g_tex_ovr_files.end()) { ent.failed = true; return; }

    const auto t0 = std::chrono::steady_clock::now();
    const TexOvrFile& src = fit->second;

    if (src.is_dds) {
        std::ifstream ifs(src.path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            ent.failed = true;
            NXLOG_W("nvn.tex", "T3 tex_override: failed to open DDS %s", src.path.c_str());
            return;
        }
        const std::streamoff fsz = ifs.tellg();
        if (fsz < 128) {
            ent.failed = true;
            NXLOG_W("nvn.tex", "T3 tex_override: DDS too small (%lld B): %s", static_cast<long long>(fsz), src.path.c_str());
            return;
        }
        std::vector<uint8_t> raw(static_cast<size_t>(fsz));
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(raw.data()), fsz)) {
            ent.failed = true;
            NXLOG_W("nvn.tex", "T3 tex_override: failed to read DDS %s", src.path.c_str());
            return;
        }

        dds::ParsedImage parsed{};
        std::string derr;
        if (!dds::parse_dds(raw.data(), raw.size(), &parsed, &derr)) {
            ent.failed = true;
            NXLOG_W("nvn.tex", "T3 tex_override: invalid DDS %s: %s", src.path.c_str(), derr.c_str());
            return;
        }
        if (parsed.block_dim > 1 && !device().features().bc) {
            ent.failed = true;
            NXLOG_W("nvn.tex", "T3 tex_override: GPU lacks BCn support for %s (%s)", src.path.c_str(), parsed.fmt_name);
            return;
        }

        const VkFormat vk_fmt = (key.srgb && parsed.has_srgb) ? parsed.vk_srgb : parsed.vk_unorm;
        const uint32_t levels = static_cast<uint32_t>(parsed.mips.size());

        std::vector<VkDeviceSize> stg_offs(levels);
        VkDeviceSize total_bytes = 0;
        VkDeviceSize payload_bytes = 0;
        for (uint32_t l = 0; l < levels; ++l) {
            total_bytes = (total_bytes + 15ull) & ~15ull;  // 16-byte aligned for BCn VkBufferImageCopy
            stg_offs[l] = total_bytes;
            total_bytes += static_cast<VkDeviceSize>(parsed.mips[l].byte_size);
            payload_bytes += static_cast<VkDeviceSize>(parsed.mips[l].byte_size);
        }

        gfx::Buffer stg;
        if (device().create_buffer(total_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, gfx::MemoryUse::Upload, &stg, "tex_ovr_dds_stg") != VK_SUCCESS) {
            ent.failed = true;
            return;
        }
        uint8_t* dst_ptr = static_cast<uint8_t*>(stg.mapped);
        for (uint32_t l = 0; l < levels; ++l) {
            std::memcpy(dst_ptr + stg_offs[l], raw.data() + parsed.mips[l].file_offset, parsed.mips[l].byte_size);
        }
        device().flush_buffer(stg);

        gfx::ImageDesc id;
        id.format = vk_fmt;
        id.width = parsed.width;
        id.height = parsed.height;
        id.mip_levels = levels;
        id.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        id.flags = 0;
        id.create_view = true;
        id.name = "tex_override_dds";
        if (device().create_image(id, &ent.img) != VK_SUCCESS) {
            device().destroy_buffer(stg);
            ent.failed = true;
            return;
        }

        VkImageMemoryBarrier2 b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b0.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        b0.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        b0.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b0.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b0.image = ent.img.image;
        b0.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1};
        VkDependencyInfo di0{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di0.imageMemoryBarrierCount = 1;
        di0.pImageMemoryBarriers = &b0;
        vkCmdPipelineBarrier2(f.cb, &di0);

        std::vector<VkBufferImageCopy> copies(levels);
        for (uint32_t l = 0; l < levels; ++l) {
            copies[l].bufferOffset = stg_offs[l];
            copies[l].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1};
            copies[l].imageExtent = {parsed.mips[l].w, parsed.mips[l].h, 1};
        }
        vkCmdCopyBufferToImage(f.cb, stg.buffer, ent.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               levels, copies.data());

        VkImageMemoryBarrier2 b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b1.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        b1.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b1.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b1.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b1.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b1.image = ent.img.image;
        b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1};
        VkDependencyInfo di1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di1.imageMemoryBarrierCount = 1;
        di1.pImageMemoryBarriers = &b1;
        vkCmdPipelineBarrier2(f.cb, &di1);

        g_tex_ovr_retire_bufs.push_back({f.serial, stg});
        ent.w = parsed.width;
        ent.h = parsed.height;
        ent.mips = levels;
        ent.vram_bytes = static_cast<uint64_t>(payload_bytes);
        ent.fmt_name = parsed.fmt_name;
        ent.failed = false;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        NXLOG_I("nvn.tex", "T3 tex_override: loaded DDS %016llx (%ux%u, %u mips, %s %s, %.2f MB, %.1f ms) [%s] from %s",
                static_cast<unsigned long long>(key.hash), parsed.width, parsed.height, levels, parsed.fmt_name,
                (key.srgb && parsed.has_srgb) ? "sRGB" : "UNORM",
                static_cast<double>(payload_bytes) / (1024.0 * 1024.0), ms, src.pack_name.c_str(), src.path.c_str());
        return;
    }

    std::vector<uint8_t> rgba;
    uint32_t w = 0, h = 0;
    if (!gfx::load_png_rgba(src.path, &rgba, &w, &h) || w == 0 || h == 0 || rgba.size() < static_cast<size_t>(w) * h * 4u) {
        ent.failed = true;
        NXLOG_W("nvn.tex", "T3 tex_override: failed to decode %s", src.path.c_str());
        return;
    }

    // Build full CPU mipmap chain (box filter) so 2048/4096 overrides never shimmer and need no mid-pass blits.
    uint32_t levels = 1;
    for (uint32_t m = std::max(w, h); m > 1; m >>= 1) ++levels;
    struct MipInfo { uint32_t w, h; VkDeviceSize off; };
    std::vector<MipInfo> mips;
    mips.reserve(levels);
    std::vector<std::vector<uint8_t>> mip_data;
    mip_data.reserve(levels);
    mip_data.push_back(std::move(rgba));
    VkDeviceSize total_bytes = static_cast<VkDeviceSize>(w) * h * 4u;
    mips.push_back({w, h, 0});
    uint32_t cw = w, ch = h;
    for (uint32_t l = 1; l < levels; ++l) {
        const uint32_t nw = std::max(1u, cw >> 1);
        const uint32_t nh = std::max(1u, ch >> 1);
        const std::vector<uint8_t>& prev = mip_data.back();
        std::vector<uint8_t> cur(static_cast<size_t>(nw) * nh * 4u);
        for (uint32_t y = 0; y < nh; ++y) {
            const uint32_t y0 = std::min(y * 2u, ch - 1u);
            const uint32_t y1 = std::min(y * 2u + 1u, ch - 1u);
            for (uint32_t x = 0; x < nw; ++x) {
                const uint32_t x0 = std::min(x * 2u, cw - 1u);
                const uint32_t x1 = std::min(x * 2u + 1u, cw - 1u);
                const uint8_t* p00 = &prev[(static_cast<size_t>(y0) * cw + x0) * 4u];
                const uint8_t* p10 = &prev[(static_cast<size_t>(y0) * cw + x1) * 4u];
                const uint8_t* p01 = &prev[(static_cast<size_t>(y1) * cw + x0) * 4u];
                const uint8_t* p11 = &prev[(static_cast<size_t>(y1) * cw + x1) * 4u];
                uint8_t* dst = &cur[(static_cast<size_t>(y) * nw + x) * 4u];
                for (int c = 0; c < 4; ++c) {
                    dst[c] = static_cast<uint8_t>((uint32_t(p00[c]) + p10[c] + p01[c] + p11[c] + 2u) >> 2);
                }
            }
        }
        mips.push_back({nw, nh, total_bytes});
        total_bytes += static_cast<VkDeviceSize>(nw) * nh * 4u;
        mip_data.push_back(std::move(cur));
        cw = nw;
        ch = nh;
    }

    gfx::Buffer stg;
    if (device().create_buffer(total_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, gfx::MemoryUse::Upload, &stg, "tex_ovr_stg") != VK_SUCCESS) {
        ent.failed = true;
        return;
    }
    uint8_t* dst_ptr = static_cast<uint8_t*>(stg.mapped);
    for (uint32_t l = 0; l < levels; ++l) {
        std::memcpy(dst_ptr + mips[l].off, mip_data[l].data(), mip_data[l].size());
    }
    device().flush_buffer(stg);

    gfx::ImageDesc id;
    id.format = key.srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    id.width = w;
    id.height = h;
    id.mip_levels = levels;
    id.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    id.flags = 0;
    id.create_view = true;
    id.name = "tex_override";
    if (device().create_image(id, &ent.img) != VK_SUCCESS) {
        device().destroy_buffer(stg);
        ent.failed = true;
        return;
    }

    VkImageMemoryBarrier2 b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b0.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    b0.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    b0.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b0.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b0.image = ent.img.image;
    b0.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1};
    VkDependencyInfo di0{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di0.imageMemoryBarrierCount = 1;
    di0.pImageMemoryBarriers = &b0;
    vkCmdPipelineBarrier2(f.cb, &di0);

    std::vector<VkBufferImageCopy> copies(levels);
    for (uint32_t l = 0; l < levels; ++l) {
        copies[l].bufferOffset = mips[l].off;
        copies[l].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1};
        copies[l].imageExtent = {mips[l].w, mips[l].h, 1};
    }
    vkCmdCopyBufferToImage(f.cb, stg.buffer, ent.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           levels, copies.data());

    VkImageMemoryBarrier2 b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b1.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    b1.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b1.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    b1.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b1.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b1.image = ent.img.image;
    b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1};
    VkDependencyInfo di1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di1.imageMemoryBarrierCount = 1;
    di1.pImageMemoryBarriers = &b1;
    vkCmdPipelineBarrier2(f.cb, &di1);

    g_tex_ovr_retire_bufs.push_back({f.serial, stg});
    ent.w = w;
    ent.h = h;
    ent.mips = levels;
    ent.vram_bytes = static_cast<uint64_t>(total_bytes);
    ent.fmt_name = "RGBA8";
    ent.failed = false;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    NXLOG_I("nvn.tex", "T3 tex_override: loaded PNG %016llx (%ux%u, %u mips, RGBA8 %s, %.2f MB, %.1f ms) [%s] from %s",
            static_cast<unsigned long long>(key.hash), w, h, levels, key.srgb ? "sRGB" : "UNORM",
            static_cast<double>(total_bytes) / (1024.0 * 1024.0), ms, src.pack_name.c_str(), src.path.c_str());
}

// ---- T1.5 Single-Frame Scene Scanner (zero idle cost; 1-frame draw/material-group census + JSON export) ------------------------
struct SceneScanAcc {
    extras::SceneScanGroup grp{};
    uint32_t max_dim = 0;
};
bool g_sscan_recording = false;
int64_t g_sscan_frame = -1;
uint32_t g_sscan_total_draws = 0;
std::unordered_map<std::string, SceneScanAcc> g_sscan_groups;
std::unordered_map<uint64_t, uint32_t> g_sscan_hash_uses;

void scene_scan_record_draw() {
    Frame* F = replay_host_frame();
    const ProgLayout* g_pl = replay_host_layout();
    const VkExtent2D pext = replay_host_pass_extent();
    const uint32_t ncolor = replay_host_ncolor();
    if (!g_sscan_recording || !F) return;
    if (ncolor == 0 || pext.width < 320 || pext.height < 180 || pext.width <= pext.height) return;
    const ShaderInfo* fs = replay_host_stage(kFragment);
    if (!fs || fs->hash.empty() || !g_pl) return;
    ++g_sscan_total_draws;

    const DepthStencilInfo& ds = replay_host_ds();
    const bool blend_en = (replay_host_color_info().blend_enable_mask != 0);
    const uint8_t pk = classify_draw_pass_kind(
        ncolor, replay_host_depth_tex() != nullptr, ds.depth_test, ds.depth_write,
        blend_en, replay_host_blend(0), replay_host_effective_depth_func());

    extras::PbrDeepPickTex bound[extras::PbrDeepPickDraw::kMaxTex] = {};
    uint32_t bcnt = 0;
    uint32_t max_dim = 0;
    std::string key = fs->hash;
    key.push_back('|');
    key.push_back(static_cast<char>('0' + pk));

    auto is_pow2_tex = [](uint32_t v) { return v >= 16 && (v & (v - 1)) == 0; };
    for (uint32_t bi : g_pl->sampler_binding_idx) {
        if (bcnt >= extras::PbrDeepPickDraw::kMaxTex) break;
        const BindingDesc& d = g_pl->bindings[bi];
        TexResolved tmp;
        const TexResolved& r = replay_host_resolve_texture_ref(d, tmp);
        if (!r.tex) continue;
        const bool is_rt = (r.tex->mem == nullptr || r.tex->storage_size == 0);
        if (is_rt || r.tex->b.target != NVN_TEXTURE_TARGET_2D) continue;
        if (!is_pow2_tex(r.tex->b.width) || !is_pow2_tex(r.tex->b.height)) continue;

        const uint64_t h = deep_pick_tex_content_hash(r.tex);
        if (h == 0) continue;
        g_sscan_hash_uses[h]++;
        g_dpick_tex_refs[r.tex->id] = Ref<Texture>::share(r.tex);

        extras::PbrDeepPickTex& dt = bound[bcnt++];
        dt.set = static_cast<uint8_t>(d.set);
        dt.binding = static_cast<uint8_t>(d.binding);
        dt.tex_id = r.tex->id;
        dt.width = r.tex->b.width;
        dt.height = r.tex->b.height;
        dt.levels = r.tex->levels;
        dt.is_rt = false;
        dt.content_hash = h;
        std::snprintf(dt.fmt, sizeof dt.fmt, "%s", (r.tex->fmt && r.tex->fmt->name) ? r.tex->fmt->name : "?");
        max_dim = std::max(max_dim, std::max(dt.width, dt.height));

        char hbuf[24];
        std::snprintf(hbuf, sizeof hbuf, ",%016llx", static_cast<unsigned long long>(h));
        key += hbuf;
    }
    if (bcnt == 0) return;

    auto it = g_sscan_groups.find(key);
    if (it == g_sscan_groups.end()) {
        SceneScanAcc acc{};
        acc.grp.pass_kind = pk;
        acc.grp.ncolor = static_cast<uint8_t>(std::min<uint32_t>(ncolor, 8u));
        acc.grp.blend_enabled = blend_en;
        std::snprintf(acc.grp.fs_hash, sizeof acc.grp.fs_hash, "%s", fs->hash.c_str());
        acc.grp.draw_count = 1;
        acc.grp.tex_count = bcnt;
        for (uint32_t i = 0; i < bcnt; ++i) acc.grp.tex[i] = bound[i];
        acc.max_dim = max_dim;
        g_sscan_groups.emplace(std::move(key), std::move(acc));
    } else {
        it->second.grp.draw_count++;
    }
}

void scene_scan_finish() {
    g_sscan_recording = false;
    std::vector<SceneScanAcc> list;
    list.reserve(g_sscan_groups.size());
    for (auto& kv : g_sscan_groups) {
        SceneScanAcc& acc = kv.second;
        for (uint32_t i = 0; i < acc.grp.tex_count; ++i) {
            acc.grp.tex[i].frame_uses = g_sscan_hash_uses[acc.grp.tex[i].content_hash];
        }
        const uint32_t pass_w = (acc.grp.pass_kind == 1) ? 4u : (acc.grp.pass_kind == 3 ? 2u : 1u);
        const uint32_t res_w = std::max(1u, acc.max_dim / 256u);
        acc.grp.score = acc.grp.draw_count * res_w * pass_w;
        list.push_back(std::move(acc));
    }
    std::sort(list.begin(), list.end(), [](const SceneScanAcc& a, const SceneScanAcc& b) {
        if (a.grp.score != b.grp.score) return a.grp.score > b.grp.score;
        return a.grp.draw_count > b.grp.draw_count;
    });

    extras::SceneScanResult res{};
    res.valid = true;
    res.pending = false;
    res.total_draws = g_sscan_total_draws;
    res.total_groups = static_cast<uint32_t>(list.size());
    res.group_count = std::min<uint32_t>(static_cast<uint32_t>(list.size()), extras::kPbrSceneScanMaxGroups);
    const extras::WorldEnvDebugSnapshot wenv = extras::world_env_debug_snapshot();
    res.map_id = static_cast<int32_t>(wenv.map_id);
    res.weather_id = static_cast<int32_t>(wenv.current_weather_id);
    std::snprintf(res.map_name, sizeof res.map_name, "%s", wenv.map_name);
    std::snprintf(res.map_res, sizeof res.map_res, "%s", wenv.map_res[0] ? wenv.map_res : "map");
    for (uint32_t i = 0; i < res.group_count; ++i) {
        res.groups[i] = list[i].grp;
    }

    const auto dir = tex_work_subdir("scene_scan");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::time_t now_t = std::time(nullptr);
    std::tm tm_loc{};
#ifdef _WIN32
    localtime_s(&tm_loc, &now_t);
#else
    localtime_r(&now_t, &tm_loc);
#endif
    char ts_file[32] = {};
    char ts_iso[32] = {};
    std::strftime(ts_file, sizeof ts_file, "%Y%m%d_%H%M%S", &tm_loc);
    std::strftime(ts_iso, sizeof ts_iso, "%Y-%m-%dT%H:%M:%S", &tm_loc);
    char fname[128];
    std::snprintf(fname, sizeof fname, "%s_w%d_%s.json", res.map_res, res.weather_id, ts_file);
    auto jpath = dir / fname;
    for (int seq = 1; std::filesystem::exists(jpath, ec) && seq < 100; ++seq) {
        std::snprintf(fname, sizeof fname, "%s_w%d_%s_%02d.json", res.map_res, res.weather_id, ts_file, seq);
        jpath = dir / fname;
    }
    if (FILE* fp = std::fopen(jpath.string().c_str(), "wb")) {
        std::fprintf(fp, "{\n  \"timestamp\": \"%s\",\n  \"map_id\": %d,\n  \"map_res\": \"%s\",\n  \"map_name\": \"%s\",\n  \"weather_id\": %d,\n",
                     ts_iso, res.map_id, res.map_res, res.map_name, res.weather_id);
        std::fprintf(fp, "  \"total_draws\": %u,\n  \"total_groups\": %u,\n  \"groups\": [\n",
                     res.total_draws, res.total_groups);
        const uint32_t dump_n = std::min<uint32_t>(static_cast<uint32_t>(list.size()), 128u);
        for (uint32_t i = 0; i < dump_n; ++i) {
            const auto& g = list[i].grp;
            std::fprintf(fp, "    {\"rank\": %u, \"pass_kind\": %u, \"ncolor\": %u, \"blend\": %d, \"fs_hash\": \"%s\", \"draw_count\": %u, \"score\": %u, \"textures\": [\n",
                         i + 1, static_cast<unsigned>(g.pass_kind), static_cast<unsigned>(g.ncolor),
                         g.blend_enabled ? 1 : 0, g.fs_hash, g.draw_count, g.score);
            for (uint32_t ti = 0; ti < g.tex_count; ++ti) {
                const auto& t = g.tex[ti];
                std::fprintf(fp, "      {\"slot\": \"s%ub%u\", \"tex_id\": %u, \"width\": %u, \"height\": %u, \"fmt\": \"%s\", \"hash\": \"%016llx\", \"frame_uses\": %u}%s\n",
                             static_cast<unsigned>(t.set), static_cast<unsigned>(t.binding), t.tex_id, t.width, t.height,
                             t.fmt, static_cast<unsigned long long>(t.content_hash), t.frame_uses,
                             (ti + 1 < g.tex_count) ? "," : "");
            }
            std::fprintf(fp, "    ]}%s\n", (i + 1 < dump_n) ? "," : "");
        }
        std::fprintf(fp, "  ]\n}\n");
        std::fclose(fp);
        std::snprintf(res.json_path, sizeof res.json_path, "%s", jpath.string().c_str());
    }
    std::snprintf(res.status, sizeof res.status, "ok (%u groups / %u draws)", res.total_groups, res.total_draws);
    extras::pbr_scene_scan_publish(res);
    NXLOG_I("nvn.tex", "T1.5 scene_scan: %u material groups (%u draws) -> %s", res.total_groups, res.total_draws, res.json_path);
    g_sscan_groups.clear();
    g_sscan_hash_uses.clear();
}

void scene_scan_frame_begin(Frame&) {
    const int64_t now_frame = static_cast<int64_t>(counters().presents.load());
    if (g_sscan_recording && now_frame != g_sscan_frame) {
        scene_scan_finish();
    }
    if (!g_sscan_recording && extras::pbr_scene_scan_consume()) {
        g_sscan_recording = true;
        g_sscan_frame = now_frame;
        g_sscan_total_draws = 0;
        g_sscan_groups.clear();
        g_sscan_hash_uses.clear();
    }
}

uint32_t g_tex_hl_last_seq = 0;
extras::TexHighlightState g_tex_hl{};
gfx::Image g_tex_hl_img[2];  // 0=UNORM, 1=sRGB (4x4 pure solid neon magenta diagnostic highlight)

void tex_highlight_ensure_imgs(Frame& f) {
    if (g_tex_hl_img[0] && g_tex_hl_img[1]) return;
    uint8_t px[4 * 4 * 4];
    for (int i = 0; i < 4 * 4; ++i) {
        uint8_t* p = &px[i * 4];
        p[0] = 255;
        p[1] = 0;
        p[2] = 255;
        p[3] = 255;
    }
    for (int s = 0; s < 2; ++s) {
        if (g_tex_hl_img[s]) continue;
        gfx::Buffer stg;
        if (device().create_buffer(sizeof px, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, gfx::MemoryUse::Upload, &stg, "tex_hl_stg") != VK_SUCCESS) continue;
        std::memcpy(stg.mapped, px, sizeof px);
        device().flush_buffer(stg);
        gfx::ImageDesc id;
        id.format = (s == 1) ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
        id.width = 4;
        id.height = 4;
        id.mip_levels = 1;
        id.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        id.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        id.create_view = true;
        id.name = "tex_hl_diag";
        if (device().create_image(id, &g_tex_hl_img[s]) != VK_SUCCESS) {
            device().destroy_buffer(stg);
            continue;
        }
        VkImageMemoryBarrier2 b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b0.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        b0.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        b0.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b0.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b0.image = g_tex_hl_img[s].image;
        b0.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo di0{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di0.imageMemoryBarrierCount = 1;
        di0.pImageMemoryBarriers = &b0;
        vkCmdPipelineBarrier2(f.cb, &di0);
        VkBufferImageCopy cp{};
        cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.imageExtent = {4, 4, 1};
        vkCmdCopyBufferToImage(f.cb, stg.buffer, g_tex_hl_img[s].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
        VkImageMemoryBarrier2 b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b1.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        b1.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b1.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b1.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b1.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b1.image = g_tex_hl_img[s].image;
        b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo di1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di1.imageMemoryBarrierCount = 1;
        di1.pImageMemoryBarriers = &b1;
        vkCmdPipelineBarrier2(f.cb, &di1);
        g_tex_ovr_retire_bufs.push_back({f.serial, stg});
    }
}

uint32_t g_wb_cmd_poll_tick = 0;
std::chrono::steady_clock::time_point g_wb_cmd_last_poll{};
uint64_t g_wb_cmd_path_gen = 0;
std::filesystem::path g_wb_cmd_path;
std::filesystem::file_time_type g_wb_cmd_last_mtime{};
bool g_wb_cmd_has_mtime = false;

void workbench_cmd_poll() {
    if ((++g_wb_cmd_poll_tick & 31u) != 0u) return;
    const auto now = std::chrono::steady_clock::now();
    if (g_wb_cmd_last_poll.time_since_epoch().count() != 0 &&
        std::chrono::duration_cast<std::chrono::milliseconds>(now - g_wb_cmd_last_poll).count() < 1000) {
        return;
    }
    g_wb_cmd_last_poll = now;
    const uint64_t cgen = config_generation();
    if (g_wb_cmd_path_gen != cgen || g_wb_cmd_path.empty()) {
        g_wb_cmd_path_gen = cgen;
        g_wb_cmd_path = tex_work_subdir("scene_scan") / "workbench_cmd.json";
    }
    const auto& cmd_path = g_wb_cmd_path;
    std::error_code ec;
    if (!std::filesystem::exists(cmd_path, ec)) return;
    const auto mt = std::filesystem::last_write_time(cmd_path, ec);
    if (ec) return;
    if (g_wb_cmd_has_mtime && mt == g_wb_cmd_last_mtime) return;
    g_wb_cmd_last_mtime = mt;
    g_wb_cmd_has_mtime = true;

    FILE* fp = std::fopen(cmd_path.string().c_str(), "rb");
    if (!fp) return;
    char buf[4096];
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, fp);
    std::fclose(fp);
    buf[n] = '\0';
    const std::string body(buf, n);

    auto extract_str = [&](const char* key) -> std::string {
        std::string pat = std::string("\"") + key + "\"";
        size_t pos = body.find(pat);
        if (pos == std::string::npos) return {};
        pos = body.find(':', pos + pat.size());
        if (pos == std::string::npos) return {};
        pos = body.find('"', pos + 1);
        if (pos == std::string::npos) return {};
        size_t end = body.find('"', pos + 1);
        if (end == std::string::npos) return {};
        return body.substr(pos + 1, end - pos - 1);
    };

    const std::string action = extract_str("action");
    if (action == "clear_highlight") {
        extras::pbr_tex_highlight_clear();
        NXLOG_I("nvn.tex", "workbench_cmd: clear_highlight");
    } else if (action == "reload") {
        extras::pbr_tex_override_set_enabled(true);
        extras::pbr_tex_override_request_reload();
        NXLOG_I("nvn.tex", "workbench_cmd: reload tex_override (auto-enabled T3)");
    } else if (action == "scene_scan") {
        extras::pbr_scene_scan_request();
        NXLOG_I("nvn.tex", "workbench_cmd: scene_scan");
    } else if (action == "three_rate_stats") {
        const std::string tag = extract_str("tag");
        extras::pbr_three_rate_request(tag.empty() ? "workbench" : tag.c_str());
        NXLOG_I("nvn.tex", "workbench_cmd: three_rate_stats (tag='%s')", tag.empty() ? "workbench" : tag.c_str());
    } else if (action == "highlight") {
        uint64_t hs[extras::PbrDeepPickDraw::kMaxTex] = {};
        uint32_t hn = 0;
        size_t pos = body.find("\"hashes\"");
        if (pos != std::string::npos) {
            size_t lb = body.find('[', pos);
            size_t rb = (lb != std::string::npos) ? body.find(']', lb) : std::string::npos;
            if (lb != std::string::npos && rb != std::string::npos) {
                size_t cur = lb + 1;
                while (cur < rb && hn < extras::PbrDeepPickDraw::kMaxTex) {
                    size_t q1 = body.find('"', cur);
                    if (q1 == std::string::npos || q1 >= rb) break;
                    size_t q2 = body.find('"', q1 + 1);
                    if (q2 == std::string::npos || q2 > rb) break;
                    std::string hex = body.substr(q1 + 1, q2 - q1 - 1);
                    if (hex.size() == 16) {
                        char* endp = nullptr;
                        uint64_t hv = std::strtoull(hex.c_str(), &endp, 16);
                        if (endp && *endp == '\0' && hv != 0) hs[hn++] = hv;
                    }
                    cur = q2 + 1;
                }
            }
        }
        const std::string fs = extract_str("fs_hash");
        if (hn > 0) {
            extras::pbr_tex_highlight_set_group(fs.empty() ? nullptr : fs.c_str(), hs, hn);
            NXLOG_I("nvn.tex", "workbench_cmd: highlight %u hash(es) (fs='%s')", hn, fs.c_str());
        } else {
            extras::pbr_tex_highlight_clear();
        }
    }
}

void tex_override_tick(Frame& f) {
    tex_override_reclaim_retired();
    workbench_cmd_poll();
    const uint32_t hl_seq = extras::pbr_tex_highlight_seq();
    if (hl_seq != g_tex_hl_last_seq) {
        g_tex_hl_last_seq = hl_seq;
        g_tex_hl = extras::pbr_tex_highlight_state();
        // Clear cached texture-id -> hash map so streamed-in high-mip textures always match freshly
        g_tex_ovr_id_hash.clear();
    }
    if (g_tex_hl.active) {
        tex_highlight_ensure_imgs(f);
    }
    const uint32_t seq = extras::pbr_tex_override_reload_seq();
    if (seq != g_tex_ovr_last_seq) {
        g_tex_ovr_last_seq = seq;
        g_tex_ovr_id_hash.clear();
        tex_override_scan(f.serial);
    }
    g_tex_ovr_active = extras::pbr_tex_override_enabled() && !g_tex_ovr_files.empty();
    if (!g_tex_ovr_pending.empty()) {
        std::vector<TexOvrKey> batch;
        batch.swap(g_tex_ovr_pending);
        for (const TexOvrKey& k : batch) {
            tex_override_upload_one(f, k);
        }
        tex_override_publish_stats("override uploaded");
    }
}

void tex_override_shutdown() {
    tex_export_cleanup();
    for (int s = 0; s < 2; ++s) {
        if (g_tex_hl_img[s]) { device().destroy_image(g_tex_hl_img[s]); g_tex_hl_img[s] = {}; }
    }
    g_tex_hl = {};
    g_tex_hl_last_seq = 0;
    for (auto& kv : g_tex_ovr_gpu) {
        if (kv.second.img) device().destroy_image(kv.second.img);
    }
    g_tex_ovr_gpu.clear();
    for (auto& r : g_tex_ovr_retire_imgs) device().destroy_image(r.img);
    g_tex_ovr_retire_imgs.clear();
    for (auto& r : g_tex_ovr_retire_bufs) device().destroy_buffer(r.buf);
    g_tex_ovr_retire_bufs.clear();
    g_tex_ovr_files.clear();
    g_tex_ovr_id_hash.clear();
    g_tex_ovr_queued.clear();
    g_tex_ovr_pending.clear();
    g_tex_ovr_hit_hashes.clear();
    g_tex_ovr_pack_count = 0;
    g_tex_ovr_active = false;
    g_tex_ovr_last_seq = 0;
}

}  // namespace

void replay_workbench_begin_submit(Frame& f) {
    deep_pick_frame_begin(f);
    scene_scan_frame_begin(f);
    tex_override_tick(f);
    tex_export_tick(f);
}

void replay_workbench_end_submit(Frame& f) {
    deep_pick_end_submit(f);
}

bool replay_workbench_deep_pick_recording() {
    return g_dpick_phase == DeepPickPhase::Recording;
}

bool replay_workbench_draw_begin(DeepPickSavedScissor* out) {
    if (g_sscan_recording) scene_scan_record_draw();
    Frame* F = replay_host_frame();
    if (g_dpick_phase != DeepPickPhase::Recording || !F || g_dpick_pool == VK_NULL_HANDLE) return false;
    const uint32_t draw_idx = g_dpick_total_draws++;

    // Count blast-radius usage across the whole frame (only runs on the 1 deep-pick frame).
    const ShaderInfo* fs = replay_host_stage(kFragment);
    if (fs && !fs->hash.empty()) {
        g_dpick_fs_uses[fs->hash]++;
    }
    const ProgLayout* g_pl = replay_host_layout();
    if (g_pl) {
        for (uint32_t bi : g_pl->sampler_binding_idx) {
            const BindingDesc& d = g_pl->bindings[bi];
            TexResolved tmp;
            const TexResolved& r = replay_host_resolve_texture_ref(d, tmp);
            if (r.tex) g_dpick_tex_uses[r.tex->id]++;
        }
    }

    // Never nest an occlusion query while the game's own occlusion query or draw_occ is active (Vulkan VUID-00800).
    if (replay_host_occ_busy()) { ++g_dpick_skip_occ; return false; }

    // Only probe screen-like color passes (skip shadow maps / cubemaps / tiny LUTs).
    const uint32_t ncolor = replay_host_ncolor();
    if (ncolor == 0) { ++g_dpick_skip_ncolor; return false; }
    const VkExtent2D pext = replay_host_pass_extent();
    if (pext.width < 320 || pext.height < 180 || pext.width <= pext.height) { ++g_dpick_skip_ext; return false; }

    uint32_t sc_count = 0;
    const VkRect2D* sc_rects = nullptr;
    if (g_dpick_used >= kDeepPickMax || !replay_host_bound_scissor(&sc_count, &sc_rects) || sc_count == 0) {
        ++g_dpick_skip_sc;
        return false;
    }

    const int32_t px = std::clamp<int32_t>(static_cast<int32_t>(std::floor(g_dpick_qx * static_cast<float>(pext.width))),
                                           0, static_cast<int32_t>(pext.width) - 1);
    const int32_t py = std::clamp<int32_t>(static_cast<int32_t>(std::floor(g_dpick_qy * static_cast<float>(pext.height))),
                                           0, static_cast<int32_t>(pext.height) - 1);
    const VkRect2D& sc0 = sc_rects[0];
    if (px < sc0.offset.x || py < sc0.offset.y ||
        px >= sc0.offset.x + static_cast<int32_t>(sc0.extent.width) ||
        py >= sc0.offset.y + static_cast<int32_t>(sc0.extent.height)) {
        return false;
    }

    if (F->serial > g_dpick_last_serial) g_dpick_last_serial = F->serial;
    const uint32_t q = g_dpick_used++;
    out->q = q;
    out->sc_count = std::min<uint32_t>(sc_count, 16u);
    std::memcpy(out->sc, sc_rects, out->sc_count * sizeof(VkRect2D));

    VkRect2D one[16];
    for (uint32_t i = 0; i < out->sc_count; ++i) one[i] = {{px, py}, {1u, 1u}};
    vkCmdSetScissorWithCount(F->cb, out->sc_count, one);
    vkCmdBeginQuery(F->cb, g_dpick_pool, q,
                    device().features().occlusion_query_precise ? VK_QUERY_CONTROL_PRECISE_BIT : 0);

    const DepthStencilInfo& ds = replay_host_ds();
    DeepPickRec rec{};
    rec.query = q;
    rec.draw.draw_index = draw_idx;
    rec.draw.ncolor = static_cast<uint8_t>(std::min<uint32_t>(ncolor, 8u));
    rec.draw.blend_enabled = (replay_host_color_info().blend_enable_mask != 0);
    if (const auto* bound_key = replay_host_graphics_key()) {
        const auto& key = *bound_key;
        rec.draw.target_count = std::min<uint32_t>(key.color_count, 8u);
        for (uint32_t i = 0; i < rec.draw.target_count; ++i) {
            auto& t = rec.draw.targets[i];
            t.format = key.color_format[i];
            t.mask = key.write_mask[i];
            t.blend = key.blend_enable[i];
            t.src_rgb = key.blend_src_rgb[i];
            t.dst_rgb = key.blend_dst_rgb[i];
            t.op_rgb = key.blend_op_rgb[i];
            t.src_a = key.blend_src_a[i];
            t.dst_a = key.blend_dst_a[i];
            t.op_a = key.blend_op_a[i];
        }
    }
    rec.draw.depth_test = ds.depth_test;
    rec.draw.depth_write = ds.depth_write;
    rec.draw.rt_w = pext.width;
    rec.draw.rt_h = pext.height;
    rec.draw.pass_kind = classify_draw_pass_kind(
        ncolor, replay_host_depth_tex() != nullptr, ds.depth_test, ds.depth_write,
        rec.draw.blend_enabled, replay_host_blend(0), replay_host_effective_depth_func());

    if (const ShaderInfo* vs = replay_host_stage(kVertex)) {
        std::snprintf(rec.draw.vs_hash, sizeof rec.draw.vs_hash, "%s", vs->hash.c_str());
    }
    if (fs) {
        std::snprintf(rec.draw.fs_hash, sizeof rec.draw.fs_hash, "%s", fs->hash.c_str());
    }
    if (g_pl) {
        for (uint32_t bi : g_pl->sampler_binding_idx) {
            if (rec.draw.tex_count >= extras::PbrDeepPickDraw::kMaxTex) break;
            const BindingDesc& d = g_pl->bindings[bi];
            TexResolved tmp;
            const TexResolved& r = replay_host_resolve_texture_ref(d, tmp);
            if (!r.tex) continue;
            extras::PbrDeepPickTex& dt = rec.draw.tex[rec.draw.tex_count++];
            dt.set = static_cast<uint8_t>(d.set);
            dt.binding = static_cast<uint8_t>(d.binding);
            dt.tex_id = r.tex->id;
            dt.width = r.tex->b.width;
            dt.height = r.tex->b.height;
            dt.levels = r.tex->levels;
            dt.is_rt = (r.tex->mem == nullptr || r.tex->storage_size == 0);
            dt.content_hash = dt.is_rt ? 0ull : deep_pick_tex_content_hash(r.tex);
            std::snprintf(dt.fmt, sizeof dt.fmt, "%s", (r.tex->fmt && r.tex->fmt->name) ? r.tex->fmt->name : "?");
            if (!dt.is_rt && r.tex->b.target == NVN_TEXTURE_TARGET_2D) {
                g_dpick_tex_refs[r.tex->id] = Ref<Texture>::share(r.tex);
            }
        }
    }
    g_dpick_recs.push_back(std::move(rec));
    return true;
}

void replay_workbench_draw_end(const DeepPickSavedScissor& saved) {
    Frame* F = replay_host_frame();
    vkCmdEndQuery(F->cb, g_dpick_pool, saved.q);
    vkCmdSetScissorWithCount(F->cb, saved.sc_count, saved.sc);
}

VkImageView replay_workbench_tex_override_lookup(Texture* t) {
    if ((!g_tex_ovr_active && !g_tex_hl.active) || !t || !t->mem || t->storage_size == 0 || t->b.target != NVN_TEXTURE_TARGET_2D) {
        return VK_NULL_HANDLE;
    }
    uint64_t h = 0;
    auto hit = g_tex_ovr_id_hash.find(t->id);
    if (hit != g_tex_ovr_id_hash.end()) {
        h = hit->second;
    } else {
        h = compute_tex_content_hash_raw(t);
        g_tex_ovr_id_hash.emplace(t->id, h);
    }
    if (h == 0) return VK_NULL_HANDLE;
    const bool srgb = tex_is_srgb_vk(t->fmt ? t->fmt->vk : VK_FORMAT_UNDEFINED);
    if (g_tex_hl.active) {
        const ShaderInfo* fs = replay_host_stage(kFragment);
        bool fs_ok = (g_tex_hl.fs_hash[0] == '\0');
        if (!fs_ok && fs && fs->hash == g_tex_hl.fs_hash) {
            fs_ok = true;
        }
        if (fs_ok) {
            for (uint32_t i = 0; i < g_tex_hl.count; ++i) {
                if (g_tex_hl.hashes[i] == h) {
                    const gfx::Image& hi = g_tex_hl_img[srgb ? 1 : 0];
                    if (hi) return hi.view;
                    break;
                }
            }
        }
    }
    if (!g_tex_ovr_active || g_tex_ovr_files.find(h) == g_tex_ovr_files.end()) return VK_NULL_HANDLE;
    const TexOvrKey key{h, srgb};
    auto git = g_tex_ovr_gpu.find(key);
    if (git != g_tex_ovr_gpu.end()) {
        if (git->second.failed || !git->second.img) return VK_NULL_HANDLE;
        if (g_tex_ovr_hit_hashes.insert(h).second) {
            tex_override_publish_stats("active");
        }
        return git->second.img.view;
    }
    if (g_tex_ovr_queued.insert(key).second) {
        g_tex_ovr_pending.push_back(key);
    }
    return VK_NULL_HANDLE;
}

uint64_t replay_workbench_tex_content_hash(const Texture* t) {
    return compute_tex_content_hash_raw(t);
}

std::string replay_workbench_scene_scan_file(const char* filename) {
    if (!filename || !filename[0]) return {};
    return (tex_work_subdir("scene_scan") / filename).string();
}

void replay_workbench_shutdown() {
    g_sscan_recording = false;
    g_sscan_groups.clear();
    g_sscan_hash_uses.clear();
    deep_pick_shutdown();
    tex_override_shutdown();
}

}  // namespace nxrt::nvn::be::gpu
