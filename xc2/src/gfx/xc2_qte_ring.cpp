// SPDX-License-Identifier: GPL-3.0-or-later
#include "gfx/xc2_qte_ring.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "nxrt/config.h"
#include "nxrt/hooks.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"

namespace xc2::qte_ring {

// ---- QTE ring render-frame interpolation (retail 3.0.1) ---------------------------------------------------------------------
// Menu/QTE logic (main+0x1492a0 -> 0x3992f0 -> 0x3d1840) runs on the 30 Hz fixed timestep even at 60/90/120 fps, so the
// shrinking QTE ring (POL_ring_v2, shared by Blade Special and Salvaging QTEs) only rebuilds its dynamic polygon vertices at
// 30 Hz (every 2 frames at 60 fps, alternating 2/3 frames at 90 fps). Rather than altering the 30 Hz logic or grading clock,
// this performs exact 1-tick PLL-smoothed visual interpolation of POL_ring_v2's vertices on every render-frame VB submit
// (main+0x920630), reusing the game's own triple-buffered GPU VB rotation.
void arm_301(uint64_t main_base) {
    if (!nxrt::config_get_bool("gfx", "qte_ring_smooth", true)) {
        NXLOG_I("xc2", "qte ring smooth: off ([gfx] qte_ring_smooth = 0)");
        return;
    }
    struct RingTrack {
        uint64_t ring_obj = 0;
        uint64_t gpu_mesh = 0;
        float curr_r = 0.0f;
        float base_r = 0.0f;
        float vel = 0.0f;
        float half_w = 0.0f;
        float r_anchor = 0.0f;
        double t_anchor = 0.0;
        double t_logic = 0.0;
        float last_rendered_r = 0.0f;
        uint32_t vert_count = 0;
        bool active = false;
        uint8_t base_verts[32768];
    };
    struct State {
        uint64_t main_base = 0;
        std::mutex mu;
        std::atomic<bool> any_active{false};
        RingTrack tracks[8];
        std::chrono::steady_clock::time_point epoch = std::chrono::steady_clock::now();
        double now_sec() const {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - epoch).count();
        }
        void recompute_active_locked() {
            bool any = false;
            for (const RingTrack& tr : tracks) {
                if (tr.active) { any = true; break; }
            }
            any_active.store(any, std::memory_order_release);
        }
    };
    auto* st = new State();
    st->main_base = main_base;

    // 1) POL_ring_v2::setRadius (main+0x781ee0): track shrinking QTE rings on the 30 Hz logic thread.
    nxrt::hook_add_entry(main_base + 0x781ee0, [](::Ctx* c, uint64_t, void* user) -> int {
        auto* s = static_cast<State*>(user);
        const uint64_t lr = c->x[30];
        const uint64_t mb = s->main_base;
        if (lr != mb + 0x434e10 && lr != mb + 0x4355c4 && lr != mb + 0x4356c8) return 0;
        const uint64_t ring_obj = c->x[0];
        if (!ring_obj) return 0;
        const float new_r = c->v[0].f[0];
        const double t = s->now_sec();

        std::lock_guard<std::mutex> lk(s->mu);
        RingTrack* slot = nullptr;
        for (RingTrack& tr : s->tracks) {
            if (tr.ring_obj == ring_obj) { slot = &tr; break; }
        }
        if (!slot) {
            for (RingTrack& tr : s->tracks) {
                if (tr.ring_obj == 0) { slot = &tr; slot->ring_obj = ring_obj; break; }
            }
        }
        if (!slot) return 0;

        const float dr = new_r - slot->curr_r;
        const double dt_real = t - slot->t_logic;
        if (slot->curr_r > 0.0f && dr < -0.0005f && dr > -0.25f && dt_real > 0.005 && dt_real < 0.12) {
            const float inst_vel = dr * 30.0f;
            const float prev_r = slot->curr_r;
            if (!slot->active) {
                // Exact 1-tick interpolation: start smoothly from prev_r (1.0) without an initial 30 Hz jump.
                slot->vel = inst_vel;
                slot->r_anchor = prev_r;
                slot->t_anchor = t;
                slot->last_rendered_r = prev_r;
                slot->active = true;
                s->any_active.store(true, std::memory_order_release);
            } else {
                const float expected_r = slot->r_anchor + slot->vel * static_cast<float>(t - slot->t_anchor);
                const float err = prev_r - expected_r;
                slot->r_anchor = expected_r + err * 0.15f;
                slot->t_anchor = t;
                slot->vel = (std::fabs(inst_vel - slot->vel) > 0.15f) ? inst_vel : (slot->vel * 0.8f + inst_vel * 0.2f);
            }
            slot->curr_r = new_r;
        } else {
            slot->curr_r = new_r;
            slot->vel = 0.0f;
            slot->r_anchor = new_r;
            slot->t_anchor = t;
            slot->last_rendered_r = new_r;
            slot->active = false;
            s->recompute_active_locked();
        }
        slot->t_logic = t;
        return 0;
    }, st);

    // 2) After f_90e520 in POL_ring_v2 upload (main+0x77af20): snapshot 30 Hz base vertices and bind gpu_mesh.
    nxrt::hook_add_inline(main_base + 0x77af20, [](::Ctx* c, uint64_t, void* user) {
        auto* s = static_cast<State*>(user);
        const uint64_t widget = c->x[19];
        if (!widget || !nxrt::mem::is_mapped(widget + 0xc8, 8) || !nxrt::mem::is_mapped(widget + 0x108, 8)) return;
        uint64_t gpu_mesh = 0, ring_obj = 0;
        std::memcpy(&gpu_mesh, reinterpret_cast<const void*>(widget + 0xc8), 8);
        std::memcpy(&ring_obj, reinterpret_cast<const void*>(widget + 0x108), 8);
        if (!gpu_mesh || !ring_obj || !nxrt::mem::is_mapped(ring_obj + 0x50, 16)) return;

        std::lock_guard<std::mutex> lk(s->mu);
        RingTrack* slot = nullptr;
        for (RingTrack& tr : s->tracks) {
            if (tr.ring_obj == ring_obj) { slot = &tr; break; }
        }
        if (!slot) return;

        slot->gpu_mesh = gpu_mesh;
        uint32_t segs = 0;
        float thick_base = 0.0f, thickness = 0.0f, actual_r = 0.0f;
        std::memcpy(&segs, reinterpret_cast<const void*>(ring_obj + 0x50), 4);
        std::memcpy(&thick_base, reinterpret_cast<const void*>(ring_obj + 0x54), 4);
        std::memcpy(&thickness, reinterpret_cast<const void*>(ring_obj + 0x58), 4);
        std::memcpy(&actual_r, reinterpret_cast<const void*>(ring_obj + 0x5c), 4);

        const uint32_t vcnt = segs * 2u;
        const uint64_t wslot_addr = s->main_base + 0xe8f908;
        if (!nxrt::mem::is_mapped(wslot_addr, 4)) return;
        int32_t write_slot = -1;
        std::memcpy(&write_slot, reinterpret_cast<const void*>(wslot_addr), 4);
        if (write_slot < 0 || write_slot > 2) return;

        const uint64_t src_slot_addr = gpu_mesh + 0x530 + static_cast<uint64_t>(write_slot) * 8;
        if (!nxrt::mem::is_mapped(src_slot_addr, 8)) return;
        uint64_t src_ptr = 0;
        std::memcpy(&src_ptr, reinterpret_cast<const void*>(src_slot_addr), 8);
        const uint64_t bytes = static_cast<uint64_t>(vcnt) * 20u;
        if (vcnt == 0 || bytes > sizeof(slot->base_verts) || !src_ptr || !nxrt::mem::is_mapped(src_ptr, bytes)) {
            slot->vert_count = 0;
            return;
        }

        std::memcpy(slot->base_verts, reinterpret_cast<const void*>(src_ptr), bytes);
        slot->vert_count = vcnt;
        slot->base_r = actual_r;
        slot->half_w = thick_base * 0.5f * thickness;
    }, st);

    // 3) UI polygon VB submit (main+0x920630): write smoothly interpolated vertices on every render frame.
    nxrt::hook_add_entry(main_base + 0x920630, [](::Ctx* c, uint64_t, void* user) -> int {
        auto* s = static_cast<State*>(user);
        if (!s->any_active.load(std::memory_order_acquire)) return 0;
        const uint64_t gpu_mesh = c->x[0];
        if (!gpu_mesh) return 0;

        const uint64_t rslot_ptr_addr = s->main_base + 0xe71740;
        if (!nxrt::mem::is_mapped(rslot_ptr_addr, 8)) return 0;
        uint64_t rslot_ptr = 0;
        std::memcpy(&rslot_ptr, reinterpret_cast<const void*>(rslot_ptr_addr), 8);
        if (!rslot_ptr || !nxrt::mem::is_mapped(rslot_ptr, 4)) return 0;
        int32_t render_slot = -1;
        std::memcpy(&render_slot, reinterpret_cast<const void*>(rslot_ptr), 4);
        if (render_slot < 0 || render_slot > 2) return 0;

        const double t = s->now_sec();
        uint32_t vcnt = 0;
        float r0 = 0.0f, r1 = 0.0f, hw = 0.0f;
        static thread_local uint8_t local_verts[32768];
        bool should_write = false;

        {
            std::lock_guard<std::mutex> lk(s->mu);
            RingTrack* slot = nullptr;
            for (RingTrack& tr : s->tracks) {
                if (tr.gpu_mesh == gpu_mesh) { slot = &tr; break; }
            }
            if (!slot || !slot->active || slot->vert_count == 0) return 0;

            if (t - slot->t_logic > 0.060) {
                slot->active = false;
                s->recompute_active_locked();
                return 0;
            }

            const double dt_anchor = t - slot->t_anchor;
            const double clamped_dt = dt_anchor < 0.0 ? 0.0 : (dt_anchor > 0.055 ? 0.055 : dt_anchor);
            float pred = slot->r_anchor + slot->vel * static_cast<float>(clamped_dt);

            const float min_safe = slot->half_w + 0.02f;
            const float floor_r = slot->curr_r > min_safe ? slot->curr_r : min_safe;
            if (pred < floor_r) pred = floor_r;
            if (pred > slot->last_rendered_r) pred = slot->last_rendered_r;

            r0 = slot->base_r;
            r1 = pred;
            hw = slot->half_w;
            if (r0 - hw <= 0.002f || r0 + hw <= 0.002f) return 0;

            vcnt = slot->vert_count;
            std::memcpy(local_verts, slot->base_verts, static_cast<size_t>(vcnt) * 20u);
            slot->last_rendered_r = r1;
            should_write = true;
        }

        if (!should_write) return 0;

        const uint64_t dst_slot_addr = gpu_mesh + 0x530 + static_cast<uint64_t>(render_slot) * 8;
        if (!nxrt::mem::is_mapped(dst_slot_addr, 8) || !nxrt::mem::is_mapped(gpu_mesh + 0x430, 4)) return 0;
        uint64_t dst_ptr = 0;
        std::memcpy(&dst_ptr, reinterpret_cast<const void*>(dst_slot_addr), 8);
        const uint64_t bytes = static_cast<uint64_t>(vcnt) * 20u;
        if (!dst_ptr || !nxrt::mem::is_mapped(dst_ptr, bytes)) return 0;

        const float scale_out = (r1 + hw) / (r0 + hw);
        const float scale_in = (r1 - hw) / (r0 - hw);
        for (uint32_t i = 0; i < vcnt; ++i) {
            const float sc = (i & 1u) ? scale_in : scale_out;
            uint8_t* v = local_verts + static_cast<size_t>(i) * 20u;
            float xy[2];
            std::memcpy(xy, v, 8);
            xy[0] = 0.5f + (xy[0] - 0.5f) * sc;
            xy[1] = 0.5f + (xy[1] - 0.5f) * sc;
            std::memcpy(v, xy, 8);
        }
        std::memcpy(reinterpret_cast<void*>(dst_ptr), local_verts, bytes);

        uint32_t flags = 0;
        std::memcpy(&flags, reinterpret_cast<const void*>(gpu_mesh + 0x430), 4);
        flags |= (4u << render_slot);
        std::memcpy(reinterpret_cast<void*>(gpu_mesh + 0x430), &flags, 4);
        return 0;
    }, st);

    NXLOG_I("xc2", "qte_ring: 1-tick render-frame interpolation armed (POL_ring_v2)");
}

}  // namespace xc2::qte_ring
