// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "input/xc2_live_input.h"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "nxrt/config.h"
#include "nxrt/extras.h"
#include "nxrt/frame_limiter.h"
#include "nxrt/gfx.h"
#include "nxrt/input.h"
#include "nxrt/input_source.h"
#include "nxrt/log.h"
#include "nxrt/nvn_backend.h"
#include "nxrt/platform.h"
#include "nxrt/play.h"
#include "play_types.h"

#include "camera/xc2_freecam.h"
#include "voice/xc2_voice_overlay.h"
#include "xc2_gfx_enhance.h"
#include "xc2_nav_overlay.h"
#include "xc2_party_switch.h"
#include "xc2_prompts.h"
#include "xc2_weapon_transmog.h"

namespace xc2::input {
namespace {

// ---- live input: keyboard and the first gamepad ---------------------------------------------------------------
// The base runtime puts its real input into the hid service from play mode, and play mode pumps the SDL queue on the
// game's main thread - a site XC2 never declares ("the game lists no frame-step sites", docs/FORK-PLAN). So the SDL
// queue is never pumped and its input source never updates: the window shows a game that ignores the keyboard.
// The hid service samples an InputSource every 5 ms from its own thread, so this source reads the state itself:
//   keyboard  Win32 GetAsyncKeyState (thread safe, needs no SDL; only while the window has the focus)
//   gamepad   platform::gamepad_poll (SDL's cached pad state, refreshed here with SDL_UpdateGamepads)
// XC2_PRESS presses stay on top of it, so a scripted run and a human can drive one process. XC2_NO_INPUT=1 turns the
// live part off (a scripted run that must not see the keyboard).
void route_record(const nxrt::hid::InputSnapshot &s);   // XC2_ROUTE_OUT (see "replay routes" below)

class LiveInput final : public nxrt::hid::ManualInputSource {
public:
    explicit LiveInput(nxrt::gfx::Renderer* renderer) : renderer_(renderer) {}

    void poll(nxrt::hid::InputSnapshot &out) override {
        nxrt::hid::ManualInputSource::poll(out);   // scripted presses / connected pads from the harness
        live(out);
        route_record(out);                         // what the game saw, for XC2_ROUTE_OUT
    }

private:
    static bool down(int vk) { return (::GetAsyncKeyState(vk) & 0x8000) != 0; }
    // Single GetAsyncKeyState syscall covering both held (0x8000) and tapped-since-last-poll (0x0001).
    static bool pressed(int vk) { return (::GetAsyncKeyState(vk) & 0x8001) != 0; }
    void live(nxrt::hid::InputSnapshot &out);

    nxrt::gfx::Renderer* renderer_ = nullptr;
    unsigned shots = 0;
    int f12_left = 0;              // frames still to write from one F12 press (NXRT_SHOT_BURST)
    std::vector<uint8_t> shot_raw_buf;     // NXRT_SHOT_RAW: the last captured frame, RGBA
    uint32_t shot_raw_w = 0, shot_raw_h = 0;
    bool shot_raw_have = false;
    unsigned shot_raw_idx = 0;
    void write_raw_frame();
    bool f12_was_down = false;
    bool f3_was_down = false;
    bool f11_was_down = false;
};

// Half resolution, raw RGBA, header of two uint32 (w, h): a burst that comes out in order and consecutive.
void LiveInput::write_raw_frame() {
    if (shot_raw_w < 2 || shot_raw_h < 2) return;
    // The capture fills the vector and the dimensions together; anything else means a frame was skipped and the two no
    // longer describe each other. Reading it without this check faulted at once (2026-11-21).
    const size_t want = static_cast<size_t>(shot_raw_w) * shot_raw_h * 4;
    if (shot_raw_buf.size() != want) {
        static bool said = false;
        if (!said) {
            said = true;
            NXLOG_E("input", "raw burst: buffer %zu bytes, but %ux%u needs %zu: skipped", shot_raw_buf.size(), shot_raw_w, shot_raw_h, want);
        }
        return;
    }
    const uint32_t w = shot_raw_w / 2, h = shot_raw_h / 2;
    std::vector<uint8_t> half(static_cast<size_t>(w) * h * 4);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* r0 = shot_raw_buf.data() + static_cast<size_t>(2 * y) * shot_raw_w * 4;
        const uint8_t* r1 = r0 + static_cast<size_t>(shot_raw_w) * 4;
        uint8_t* o = half.data() + static_cast<size_t>(y) * w * 4;
        for (uint32_t x = 0; x < w; ++x)
            for (int c = 0; c < 4; ++c)
                o[x * 4 + c] = static_cast<uint8_t>((r0[static_cast<size_t>(2 * x) * 4 + c] + r0[static_cast<size_t>(2 * x + 1) * 4 + c] +
                                                     r1[static_cast<size_t>(2 * x) * 4 + c] + r1[static_cast<size_t>(2 * x + 1) * 4 + c]) / 4);
    }
    CreateDirectoryA("shots_raw", nullptr);
    char path[64];
    std::snprintf(path, sizeof path, "shots_raw\\frame_%04u.bin", shot_raw_idx++);
    if (FILE* f = std::fopen(path, "wb")) {
        const uint32_t head[2] = {w, h};
        std::fwrite(head, sizeof head, 1, f);
        std::fwrite(half.data(), 1, half.size(), f);
        std::fclose(f);
    }
}

void LiveInput::live(nxrt::hid::InputSnapshot &out) {
    using namespace nxrt::hid;
    // Apply the PBR master switches ([pbr] lighting / [pbr] world, F1 > Graphics) before any input work, so a headless
    // run applies them too. Edge-triggered, so panel edits between switch changes are kept.
    nxrt::extras::pbr_sync_toggles();
    static const bool off = std::getenv("XC2_NO_INPUT") != nullptr;
    if (off) return;
    int kx = 0, ky = 0, klx = 0, kly = 0;       // keyboard sticks (full deflection)
    uint64_t kb = 0;
    bool mouse_moved = false;                   // the mouse counts moved this poll (for [prompts] style = auto)
    // Keys belong to the window that has the focus. SDL's own focus flag never changes here (nothing pumps its event
    // queue), so ask Win32 for the foreground window: the same answer without needing an event pump.
    const HWND own = static_cast<HWND>(nxrt::platform::native_hwnd());
    const HWND fg = ::GetForegroundWindow();
    const bool focused = own && fg == own;
    const bool menu_blocked = nxrt::play::overlay_blocks_game();
    // [xc2] frame_boundary = 1 gives play mode a frame clock (frame_boundary_tick), which is the only one XC2 has: the game
    // names no frame_update site, so play's own Update hook never runs and stats().frames stays 0. One line two seconds in,
    // so a scripted run shows the period the mouse camera normalises with - the camera itself needs the focus and does not
    // run in one (issue #69).
    {
        // Two lines: 2 s in (still the boot's shader compiles, so it is the pessimistic number) and 8 s later (steady state,
        // the one the normalisation converges on). Then silent.
        static int stage = 0;
        static uint64_t clock0_ns = 0, clock0_frames = 0;
        if (stage < 2) {
            const nxrt::play::FrameClock c = nxrt::play::frame_clock();
            if (c.ns != 0) {
                if (clock0_ns == 0) {
                    clock0_ns = c.ns;
                    clock0_frames = c.frames;
                } else {
                    const uint64_t want = stage == 0 ? 2000000000ull : 8000000000ull;
                    if (c.ns - clock0_ns > want && c.frames > clock0_frames) {
                        const double s = static_cast<double>(c.ns - clock0_ns) * 1e-9;
                        const double ms = s * 1000.0 / static_cast<double>(c.frames - clock0_frames);
                        NXLOG_I("input", "frame clock: %llu frames in %.2f s = %.2f ms per frame (%.1f fps)",
                                static_cast<unsigned long long>(c.frames - clock0_frames), s, ms, 1000.0 / ms);
                        ++stage;
                        clock0_ns = c.ns;
                        clock0_frames = c.frames;
                    }
                }
            }
        }
    }
    // Mouse camera: capture the pointer (relative mode, raw and unaccelerated counts) while the game has the focus and no
    // page is open, and turn the counts into right-stick deflection for this frame. The game's own camera curve runs on top,
    // which is why this drives the stick instead of a yaw angle. [xc2] mouse_capture = 0 leaves the pointer to the game.
    static const bool ini_mouse_cam = nxrt::config_get_bool("xc2", "mouse_capture", true);
    const bool mouse_cam = ini_mouse_cam && nxrt::play::live_pad_config().mouse_camera_capture;
    // The gain is the F1 page's [mouse] stick_scale (controls.ini), read live so its slider needs no restart.
    static const bool mouse_invert_y = nxrt::config_get_bool("xc2", "mouse_invert_y", false);
    static bool mouse_held = false;
    const bool cursor_wanted = nxrt::play::overlay_wants_cursor();
    xc2::freecam::sync_config();
    xc2::freecam::poll_input(focused, menu_blocked, cursor_wanted);
    const bool freecam_mouse = xc2::freecam::wants_mouse_capture();
    const bool want_mouse = (mouse_cam || freecam_mouse) && own != nullptr && focused && !menu_blocked && !cursor_wanted;
    if (want_mouse != mouse_held) {
        mouse_held = want_mouse;
        nxrt::play::set_external_mouse_capture(mouse_held);
        nxrt::platform::set_relative_mouse(mouse_held);
        if (mouse_held) nxrt::input::mouse_delta_take();   // drop whatever piled up before the capture
        NXLOG_I("input", "mouse camera %s", mouse_held ? "on (pointer captured)" : "off");
    }
    // one line the first time a mapped key is down, so a hands-on session can be told from "the keyboard is not seen"
    static bool said_focus = false;
    if (!said_focus && own && (down('W') || down(VK_SPACE) || down(VK_RETURN) || down(VK_ESCAPE) || down('A'))) {
        said_focus = true;
        NXLOG_I("input", "keyboard seen: window %p, foreground %p (%s)", static_cast<void *>(own), static_cast<void *>(fg),
                focused ? "keys go to the game" : "the game does not have the focus: keys are ignored");
    }
    if (focused && !menu_blocked) {
        const bool freecam_block = xc2::freecam::blocks_game_input();
        // The keyboard and mouse buttons are not read here: play mode's binding engine owns them (kXc2SettingsText at the
        // top of this file, rebindable in the F1 page). PlaySource would merge the engine's output itself, but this source
        // replaces PlaySource on purpose (see the set_input_source call below), so ask the engine directly.
        if (!freecam_block) {
            uint64_t eb = 0;
            float blx = 0, bly = 0, brx = 0, bry = 0;
            if (nxrt::play::binding_output(nxrt::FrameLimiter::now_ns(), &eb, &blx, &bly, &brx, &bry)) {
                kb |= eb;
                if (blx != 0.0f || bly != 0.0f) {
                    kx += static_cast<int>(std::lround(blx * 32767.0f));
                    ky += static_cast<int>(std::lround(bly * 32767.0f));
                }
                if (brx != 0.0f || bry != 0.0f) {
                    klx += static_cast<int>(std::lround(brx * 32767.0f));
                    kly += static_cast<int>(std::lround(bry * 32767.0f));
                }
            }
        }
        if (mouse_held && freecam_mouse) {
            const nxrt::input::MouseDelta d = nxrt::input::mouse_delta_take();
            if (d.dx != 0.0 || d.dy != 0.0) {
                mouse_moved = true;
                xc2::freecam::on_mouse_delta(d.dx, d.dy);
            }
        } else if (mouse_held && !freecam_block) {
            // This source is polled every 5 ms but the game samples the pad once a frame (~16.7 ms), so the counts have to
            // outlive the tick that read them: summing them into a decaying accumulator keeps roughly a frame of motion
            // instead of handing the game only the last 5 ms of it (which is what made the camera crawl).
            static double acc_x = 0.0, acc_y = 0.0;
            const nxrt::input::MouseDelta d = nxrt::input::mouse_delta_take();
            if (d.dx != 0.0 || d.dy != 0.0) mouse_moved = true;
            acc_x += d.dx;
            acc_y += d.dy;
            const double full = (std::max)(1.0, static_cast<double>(nxrt::play::live_pad_config().mouse_stick_scale));

            // The game adds "stick * speed" to the camera every frame without a delta time, so a stick fed from a time-based
            // accumulator turns the view faster the higher the frame rate (issue #69: "above 30 fps the view turns faster").
            // Normalise the stick to a 60 Hz frame, the rate the default sensitivity was tuned at, so 30, 60 and 120 fps all turn
            // the same amount for the same mouse movement. The period comes from play mode's frame clock - frame_boundary_tick,
            // one tick per presented frame, the only frame counter XC2 has (stats().frames counts Update hook calls and never
            // moves here) - smoothed, and falls back to 1.0 while it is unknown.
            static uint64_t last_frame = ~0ull;
            static uint64_t last_frame_ns = 0;
            static double frame_s = 1.0 / 60.0;
            const nxrt::play::FrameClock clock = nxrt::play::frame_clock();
            const uint64_t frame = clock.frames;
            const uint64_t now = clock.ns != 0 ? clock.ns : nxrt::FrameLimiter::now_ns();
            if (frame != last_frame) {
                if (last_frame != ~0ull && last_frame_ns != 0 && now > last_frame_ns) {
                    const double measured = static_cast<double>(now - last_frame_ns) * 1e-9;
                    // Ignore stalls (loading, a shader compile) and impossible values: they are not the frame rate.
                    if (measured > 0.002 && measured < 0.2) frame_s = frame_s * 0.8 + measured * 0.2;
                }
                last_frame = frame;
                last_frame_ns = now;
            }
            // The bounds are a guard against a nonsense measurement, not a design choice, so they sit at the edges of what a
            // playable frame rate is: 0.25..3.0 covers 20..240 fps, and 20 is where a scene that slow has other problems. The
            // ceiling was 2.0 (= exactly 30 fps) until an in-game 30 fps run settled at 35.5 ms and saturated it.
            const double frame_scale = std::clamp(frame_s * 60.0, 0.25, 3.0);

            // Counts past full deflection used to be clamped away, which is what "a fast flick stops early" is: keep the excess and
            // hand it out over the next few frames instead (at most two, so a flick never feels like it keeps sliding).
            static double carry_x = 0.0, carry_y = 0.0;
            const double dy = mouse_invert_y ? -acc_y : acc_y;
            const double want_x = acc_x * frame_scale / full + carry_x;
            const double want_y = -dy * frame_scale / full + carry_y;
            const double out_x = std::clamp(want_x, -1.0, 1.0);
            const double out_y = std::clamp(want_y, -1.0, 1.0);
            carry_x = std::clamp(want_x - out_x, -2.0, 2.0);
            carry_y = std::clamp(want_y - out_y, -2.0, 2.0);
            if (out_x != 0.0 || out_y != 0.0) {
                klx += static_cast<int>(std::lround(out_x * 32767.0));
                kly += static_cast<int>(std::lround(out_y * 32767.0));
            }
            // XC2_MOUSE_DEBUG=1: twice a second, what the camera actually got. The instrument for the 30/60/120 fps A/B.
            static const bool mouse_dbg = std::getenv("XC2_MOUSE_DEBUG") != nullptr;
            if (mouse_dbg) {
                static uint64_t said_ns = 0;
                if (now - said_ns > 500000000ull) {
                    said_ns = now;
                    NXLOG_I("input", "mouse: frame %.2f ms scale %.2f counts %.1f,%.1f stick %.2f,%.2f carry %.2f,%.2f",
                            frame_s * 1000.0, frame_scale, acc_x, acc_y, out_x, out_y, carry_x, carry_y);
                }
            }
            acc_x *= 0.55;      // ~10 ms of memory: a frame's worth at 60 fps, and no leftover after a stop
            acc_y *= 0.55;
        }
    }
    if (focused) {
        // F12: write the next presented frame as shots_manual/shot_NNNN.png (RGBA8). Works any time, also mid-cutscene.
        // NXRT_SHOT_BURST=N makes one press take the next N frames: a flicker that lasts a few frames cannot be caught by
        // hand, and a run of consecutive PNGs shows whether a part vanishes, moves or tears.
        static const int shot_burst = [] {
            const char* s = std::getenv("NXRT_SHOT_BURST");
            const int n = s ? std::atoi(s) : 1;
            return n > 0 ? n : 1;
        }();
        // NXRT_SHOT_RAW=1: the burst writes half-resolution raw RGBA instead of PNG. A 1440p PNG takes 200-300 ms to encode
        // and the capture is one slot, so at 60 fps only every tenth frame of a burst survives; raw frames come out in order
        // and consecutive, which is what a flicker that alternates per frame needs.
        static const bool shot_raw = std::getenv("NXRT_SHOT_RAW") != nullptr;
        const bool f12 = pressed(VK_F12);
        if (f12 && !f12_was_down) {
            if (down(VK_SHIFT)) {
                nxrt::extras::pbr_request_diag_pack();
                NXLOG_I("input", "Shift+F12: requested PBR 14-layer diagnostic pack into shots_pbr/");
            } else {
                f12_left = shot_burst;
                shot_raw_have = false;
                shot_raw_idx = 0;
                NXLOG_I("input", "F12: %d frame(s) into %s", shot_burst, shot_raw ? "shots_raw" : "shots_manual");
            }
        }
        f12_was_down = f12;
        const bool f3 = pressed(VK_F3);
        if (f3 && !f3_was_down) {
            if (down(VK_SHIFT)) xc2::nav::cycle_color();
            else                xc2::nav::toggle();
        }
        f3_was_down = f3;
        static bool f4_was_down = false;
        const bool f4 = pressed(VK_F4);
        if (f4 && !f4_was_down) nxrt::play::toggle_picker();
        f4_was_down = f4;
        static bool f5_was_down = false;
        const bool f5 = pressed(VK_F5);
        if (f5 && !f5_was_down) {
            if (down(VK_CONTROL))    xc2::voice::toggle_log();
            else if (down(VK_SHIFT)) xc2::voice::cycle_density();
            else                     xc2::voice::toggle();
        }
        f5_was_down = f5;
        if (xc2::voice::debug_enabled()) {
            static bool f6_was_down = false;
            const bool f6 = pressed(VK_F6);
            if (f6 && !f6_was_down) xc2::voice::trigger_mock(0);
            f6_was_down = f6;
            static bool f7_was_down = false;
            const bool f7 = pressed(VK_F7);
            if (f7 && !f7_was_down) xc2::voice::trigger_mock(1);
            f7_was_down = f7;
            static bool f8_was_down = false;
            const bool f8 = pressed(VK_F8);
            if (f8 && !f8_was_down) xc2::voice::toggle_mock_combat_mode();
            f8_was_down = f8;
        }
        // Rebindable keyboard party-leader cycling (F1 menu: SetA1..SetA4, defaults [ ] ; ').
        // Gated by [xc2] party_switch (F1 > Gameplay toggle) so moonjump-style LB+South cheats are not stolen.
        {
            xc2::party::sync_enabled();
            xc2::gfx_enhance::sync_config();
            xc2::weapon_transmog::sync_config();
            static bool party_act_init = false;
            static uint64_t party_act_prev[4] = {};
            static constexpr nxrt::play::Act kPartyActs[4] = {
                nxrt::play::Act::SetA1, nxrt::play::Act::SetA2,
                nxrt::play::Act::SetA3, nxrt::play::Act::SetA4,
            };
            static constexpr xc2::party::CycleMode kPartyModes[4] = {
                xc2::party::CycleMode::PrevDriver, xc2::party::CycleMode::NextDriver,
                xc2::party::CycleMode::PrevBlade,  xc2::party::CycleMode::NextBlade,
            };
            const bool party_on = xc2::party::enabled();
            for (int i = 0; i < 4; ++i) {
                const uint64_t cur = nxrt::play::act_activations(static_cast<int>(kPartyActs[i]));
                if (party_on && party_act_init && !menu_blocked && cur != party_act_prev[i]) {
                    xc2::party::request_cycle(kPartyModes[i]);
                    NXLOG_I("party", "keyboard binding: cycle mode %d requested", static_cast<int>(kPartyModes[i]));
                }
                party_act_prev[i] = cur;
            }
            party_act_init = true;
        }
        if (shot_raw) {
            if (f12_left > 0 && shot_raw_have) {
                write_raw_frame();     // the buffer filled at the end of the previous frame
                --f12_left;
            }
            if (f12_left > 0 && renderer_) {
                renderer_->capture_next_frame(&shot_raw_buf, &shot_raw_w, &shot_raw_h);
                shot_raw_have = true;
                if (f12_left == 1) NXLOG_I("input", "F12: %d raw frame(s) written", shot_raw_idx);
            }
        } else if (f12_left > 0 && renderer_) {
            CreateDirectoryA("shots_manual", nullptr);
            char path[64];
            do {
                std::snprintf(path, sizeof path, "shots_manual\\shot_%04u.png", ++shots);
            } while (GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES && shots < 99999u);
            renderer_->request_screenshot(path);
            if (--f12_left == 0) NXLOG_I("input", "F12: wrote %s", path);
        }
        // F9 or Ctrl+F11: trace the next presented frame (plain F11 is fullscreen toggle in play mode).
        const bool trace_key = pressed(VK_F9) || (down(VK_CONTROL) && pressed(VK_F11));
        if (trace_key && !f11_was_down) {
            static const int trace_span = [] {
                const char* s = std::getenv("NXRT_TRACE_SPAN");
                return s ? std::atoi(s) : 0;
            }();
            if (trace_span > 0) {
                nxrt::nvn::backend_trace_frames(trace_span);
                NXLOG_I("input", "F9/Ctrl+F11: tracing the next %d frames", trace_span);
            } else {
                nxrt::nvn::backend_trace_next_frame();
                NXLOG_I("input", "F9/Ctrl+F11: tracing the next frame (render targets -> trace_t<id>_<fmt>.png here)");
            }
        }
        f11_was_down = trace_key;
    } else if (down(VK_F12) || down(VK_F9)) {
        // a hotkey is held but the window does not have the focus: say so once, so a session log can tell it apart from
        // "the hotkey is broken"
        static bool said = false;
        if (!said) {
            said = true;
            NXLOG_I("input", "hotkey seen, but the game window is not the foreground window: click the window first");
        }
    }
    // mouse -> touch (HANDOVER 86.14): the 3.0.0 guest ignores the pad's button bits, so the menu can still be driven by clicking
    // it. Left button down = one finger at the pointer, scaled from the window's client area to the 1280x720 touch screen.
    // XC2_NO_TOUCH=1 turns it off.
    static const bool touch_off = std::getenv("XC2_NO_TOUCH") != nullptr;
    if (!touch_off && focused && own && !menu_blocked && down(VK_LBUTTON)) {
        POINT pt{};
        RECT rc{};
        if (::GetCursorPos(&pt) && ::ScreenToClient(own, &pt) && ::GetClientRect(own, &rc)) {
            const int cw = rc.right - rc.left, ch = rc.bottom - rc.top;
            if (cw > 0 && ch > 0) {
                int tx = static_cast<int>(static_cast<long long>(pt.x) * 1280 / cw);
                int ty = static_cast<int>(static_cast<long long>(pt.y) * 720 / ch);
                tx = std::clamp(tx, 0, 1279);
                ty = std::clamp(ty, 0, 719);
                out.touch.count = 1;
                out.touch.fingers[0].id = 0;
                out.touch.fingers[0].x = static_cast<uint32_t>(tx);
                out.touch.fingers[0].y = static_cast<uint32_t>(ty);
                static bool said = false;
                if (!said) {
                    said = true;
                    NXLOG_I("input", "touch: mouse -> touch at %d,%d (client %dx%d)", tx, ty, cw, ch);
                }
            }
        }
    }
    // gamepad: play mode pumps SDL's event queue on the window-owning main thread (play.cpp keyboard_service),
    // which keeps pad discovery and state fresh without cross-thread SDL_PollEvent races.
    const nxrt::play::LivePadConfig pcfg = nxrt::play::live_pad_config();
    int px = 0, py = 0, prx = 0, pry = 0;
    uint64_t pb = 0;
    uint8_t phys_face = 0;   // physical face positions: bit0=south(Xbox A/Sw B), bit1=east(Xbox B/Sw A), bit2=west(Xbox X/Sw Y), bit3=north(Xbox Y/Sw X)
    uint32_t raw_buttons = 0;   // the SDL button mask as the pads report it (XC2_PAD_DEBUG)
    uint32_t raw_unmapped = 0;  // the device's own mask, before SDL's gamepad mapping
    if (nxrt::input::gamepad_count()) {
        // SDL hands a pad that went away and came back a NEW instance id (a power-save drop, a Bluetooth hiccup, the
        // window losing the foreground and getting it again: the log shows "gamepad 3 added ... removed ... gamepad 4
        // added ..."). A cached id nothing answers to means no pad input for the rest of the run, which reads as "the
        // controller stopped working although it is fine", so keep the cached id only while the list still has it.
        nxrt::input::GamepadInfo list[8];
        const size_t n = nxrt::input::gamepad_list(list, 8);
        // Poll EVERY pad and merge the results; never let the first entry of the list veto the rest. Virtual Desktop
        // (and similar software) installs an "XBOX Synthetic Gamepad" that enumerates BEFORE the real pad and answers
        // every poll with zeros - taking list[0] then reads as "the controller is dead" while it is perfectly fine
        // (HANDOVER 40.43). Merging also survives SDL handing a re-attached pad a new instance id.
        static int last_active_kind = -1;
        static bool prev_south = false, prev_east = false;
        static bool south_swap_latch = false, east_swap_latch = false;
        bool any_south = false, any_east = false;
        int fallback_kind = -1;
        bool last_present = false;
        for (size_t i = 0; i < n; ++i) {
            nxrt::platform::GamepadRaw raw;
            if (!nxrt::platform::gamepad_poll(list[i].id, &raw)) continue;
            const int cur_kind = static_cast<int>(list[i].kind);
            if (cur_kind == last_active_kind) last_present = true;
            if (fallback_kind < 0 || (fallback_kind == 0 && cur_kind > 0)) fallback_kind = cur_kind;
            // SDL's gamepad mapping can report axes but no buttons at all (a synthetic pad, or a device it has no mapping for):
            // then the unmapped mask is the only thing left, so fall back to it (HANDOVER 86.11). The bit positions differ:
            // SDL's gamepad order has BACK 4 / START 6 / LB 9 / RB 10 / L3 7 / R3 8, a device's own order is the HID one
            // (LB 4 / RB 5 / BACK 6 / START 7 / L3 8 / R3 9), so the fallback maps by that.
            const uint32_t m = raw.buttons;
            const bool raw_mode = (m == 0 && raw.raw_buttons != 0);
            raw_buttons |= raw_mode ? raw.raw_buttons : m;
            raw_unmapped |= raw.raw_buttons;
            const bool pad_active = (m != 0 || raw.raw_buttons != 0 ||
                                     std::abs(raw.axes[0]) > 6000 || std::abs(raw.axes[1]) > 6000 ||
                                     std::abs(raw.axes[2]) > 6000 || std::abs(raw.axes[3]) > 6000 ||
                                     raw.axes[4] > 8000 || raw.axes[5] > 8000);
            if (pad_active) { last_active_kind = cur_kind; last_present = true; }
            auto has = [&](int bit) { return (m >> bit) & 1u; };
            auto hasr = [&](int bit) { return (raw.raw_buttons >> bit) & 1u; };
            // Context-aware face mapping synchronized with xc2::prompts:
            // - Outside battle on Xbox/PlayStation: South=Confirm(A), East=Cancel(B), North=X, West=Y.
            // - In battle (and always on Switch): positional diamond (East=A/Special, South=B/Bottom Art/QTE, North=X, West=Y).
            // - Legacy [pad] label_abxy = 1 fallback: preserved whenever prompts::tick() is inactive (e.g. headless)
            //   or [prompts] style = switch is explicitly combined with label_abxy = 1, so existing configs never silently lose A=A.
            // Per-button rising-edge latch prevents accidental misfire while holding South/East across battle entry/exit.
            const bool legacy_label_fallback =
                pcfg.label_abxy && (!xc2::prompts::is_active() || pcfg.prompt_style == 0);
            auto map_face = [&](bool south, bool east, bool west, bool north) {
                if (south) phys_face |= 0x1u;
                if (east)  phys_face |= 0x2u;
                if (west)  phys_face |= 0x4u;
                if (north) phys_face |= 0x8u;
                if (south) any_south = true;
                if (east)  any_east = true;
                if (west)  pb |= btn(legacy_label_fallback ? kBtnX : kBtnY);
                if (north) pb |= btn(legacy_label_fallback ? kBtnY : kBtnX);
            };
            if (raw_mode) {
                map_face(hasr(0), hasr(1), hasr(2), hasr(3));
                if (hasr(4)) pb |= btn(kBtnL);
                if (hasr(5)) pb |= btn(kBtnR);
                if (hasr(6)) pb |= btn(kBtnMinus);
                if (hasr(7)) pb |= btn(kBtnPlus);
                if (hasr(8)) pb |= btn(kBtnStickL);
                if (hasr(9)) pb |= btn(kBtnStickR);
                if (hasr(11)) pb |= btn(kBtnUp);
                if (hasr(12)) pb |= btn(kBtnDown);
                if (hasr(13)) pb |= btn(kBtnLeft);
                if (hasr(14)) pb |= btn(kBtnRight);
            } else {
                map_face(has(0), has(1), has(2), has(3));
                if (has(9)) pb |= btn(kBtnL);
                if (has(10)) pb |= btn(kBtnR);
                if (has(6)) pb |= btn(kBtnPlus);
                if (has(4)) pb |= btn(kBtnMinus);
                if (has(7)) pb |= btn(kBtnStickL);
                if (has(8)) pb |= btn(kBtnStickR);
                if (has(11)) pb |= btn(kBtnUp);
                if (has(12)) pb |= btn(kBtnDown);
                if (has(13)) pb |= btn(kBtnLeft);
                if (has(14)) pb |= btn(kBtnRight);
            }
            if (raw.axes[4] > 8000) pb |= btn(kBtnZL);
            if (raw.axes[5] > 8000) pb |= btn(kBtnZR);
            // sticks: keep the largest deflection any pad reports, so a second (silent) pad cannot zero a real one
            if (raw.axes[0] * raw.axes[0] > px * px) px = raw.axes[0];
            { const int v = -raw.axes[1]; if (v * v > py * py) py = v; }   // SDL y is down-positive, hid y is up-positive
            if (raw.axes[2] * raw.axes[2] > prx * prx) prx = raw.axes[2];
            { const int v = -raw.axes[3]; if (v * v > pry * pry) pry = v; }
        }
        const bool legacy_label_fallback =
            pcfg.label_abxy && (!xc2::prompts::is_active() || pcfg.prompt_style == 0);
        const bool want_swap_ab = xc2::prompts::swap_confirm_active() || legacy_label_fallback;
        if (any_south) {
            if (!prev_south) south_swap_latch = want_swap_ab;
            pb |= btn(south_swap_latch ? kBtnA : kBtnB);
        }
        if (any_east) {
            if (!prev_east) east_swap_latch = want_swap_ab;
            pb |= btn(east_swap_latch ? kBtnB : kBtnA);
        }
        prev_south = any_south;
        prev_east = any_east;
        if (!last_present) last_active_kind = -1;
        xc2::prompts::note_pad_kind(last_active_kind >= 0 ? last_active_kind : fallback_kind);
        // What the pad reports, before anything is applied: the F1 calibration shows it and stores the rest position.
        nxrt::play::publish_raw_left_stick(static_cast<float>(px) / 32767.0f, static_cast<float>(py) / 32767.0f);
        // A worn stick rests off zero, and a radial dead zone cannot fix that: it removes the small signal but the axis
        // still leans one way, so "push back" becomes a slow walk (issue #76). Subtract the measured centre first.
        nxrt::play::publish_raw_right_stick(static_cast<float>(prx) / 32767.0f, static_cast<float>(pry) / 32767.0f);
        px = std::clamp(px - pcfg.ls_center_x, -32767, 32767);
        py = std::clamp(py - pcfg.ls_center_y, -32767, 32767);
        prx = std::clamp(prx - pcfg.rs_center_x, -32767, 32767);
        pry = std::clamp(pry - pcfg.rs_center_y, -32767, 32767);
        auto apply_deadzone = [](int &sx, int &sy, float dz, float max_travel) {
            const float fx = static_cast<float>(sx) / 32767.0f;
            const float fy = static_cast<float>(sy) / 32767.0f;
            const float mag = std::sqrt(fx * fx + fy * fy);
            if (mag <= dz || dz >= 0.99f) { sx = 0; sy = 0; return; }
            const float span = (std::max)(0.05f, max_travel - dz);
            const float sc = (std::min)(1.0f, (mag - dz) / span) / mag;
            sx = std::clamp(static_cast<int>(std::lround(fx * sc * 32767.0f)), -32767, 32767);
            sy = std::clamp(static_cast<int>(std::lround(fy * sc * 32767.0f)), -32767, 32767);
        };
        apply_deadzone(px, py, pcfg.stick_deadzone, pcfg.stick_max);
        apply_deadzone(prx, pry, pcfg.right_deadzone, 1.0f);
        if (prx || pry) {
            prx = std::clamp(static_cast<int>(std::lround(static_cast<float>(prx) * pcfg.look_sens)), -32767, 32767);
            pry = std::clamp(static_cast<int>(std::lround(static_cast<float>(pry) * pcfg.look_sens)), -32767, 32767);
            if (pcfg.invert_y) pry = -pry;
        }
    }
    // XC2_PAD_DEBUG: what the pads report BEFORE the mapping, logged when the raw button mask changes (and every 3 s while a
    // pad is deflected). A pad whose sticks move but whose mask stays 0 is an SDL-level problem (mapping/instance), not ours;
    // a non-zero mask that does not reach the game is our mapping. HANDOVER 86.11.
    static const bool pad_dbg = std::getenv("XC2_PAD_DEBUG") != nullptr;
    if (pad_dbg && nxrt::input::gamepad_count()) {
        static uint32_t last_mask = 0xffffffffu;
        static uint64_t last_ns = 0;
        static uint32_t shown = 0;
        const uint64_t now = nxrt::platform::ticks_ns();
        const bool moved = px || py || prx || pry;
        if (raw_buttons != last_mask || (moved && now - last_ns > 3000000000ull)) {
            last_mask = raw_buttons;
            last_ns = now;
            if (shown++ < 400)
                NXLOG_I("input", "pad raw: mask=0x%x (unmapped 0x%x) pads=%zu mapped=0x%llx sticks %d,%d %d,%d",
                        raw_buttons, raw_unmapped, nxrt::input::gamepad_count(), static_cast<unsigned long long>(pb), px, py, prx, pry);
        }
    }
    // XC2_PAD_SWAP=1: diagnostic. Map the four face buttons onto the four direction bits, so "pressing A moves the cursor up"
    // tells a pad that never arrives apart from a guest that ignores bits 0..3 (HANDOVER 86.12).
    // XC2_PAD_ALL=1: diagnostic. Any face button also sets EVERY button bit 0..15, so one press tells "the guest's confirm bit is
    // somewhere in 0..15" apart from "the guest never looks at this field" (HANDOVER 86.13).
    static const bool pad_all = std::getenv("XC2_PAD_ALL") != nullptr;
    if (pad_all && (pb & (btn(kBtnA) | btn(kBtnB) | btn(kBtnX) | btn(kBtnY)))) pb |= 0xffffffull;   // 0..23: buttons and stick directions
    static const bool pad_swap = std::getenv("XC2_PAD_SWAP") != nullptr;
    if (pad_swap) {
        const uint64_t face = pb & (btn(kBtnA) | btn(kBtnB) | btn(kBtnX) | btn(kBtnY));
        if (face & btn(kBtnA)) pb |= btn(kBtnUp);
        if (face & btn(kBtnB)) pb |= btn(kBtnDown);
        if (face & btn(kBtnX)) pb |= btn(kBtnLeft);
        if (face & btn(kBtnY)) pb |= btn(kBtnRight);
    }
    // [prompts] style = auto follows the device used last. The play layer tracks that from its own frame hook, which this game does not
    // have, so it would stay "keyboard" for the whole session once a key had been pressed; report it from here instead.
    {
        static int last = -1;
        const bool pad_now = (pb != 0) || px != 0 || py != 0 || prx != 0 || pry != 0;
        const bool kbm_now = (kb != 0) || mouse_moved;
        const int dev = pad_now ? 2 : (kbm_now ? 1 : last);
        if (dev >= 0 && dev != last) {
            last = dev;
            xc2::prompts::note_last_device(dev);
        }
    }
    const uint64_t b_all = kb | pb;
    const int sx = kx ? kx : px, sy = ky ? ky : py, rx = klx ? klx : prx, ry = kly ? kly : pry;
    // Gamepad chords for 3D Navigation (conflict-free with XC2 field controls and Minus+Plus F1 menu):
    //   ZL + L3 = toggle 3D nav mode (F3)
    //   ZL + R3 = open/close 3D nav destination picker (F4)
    static uint64_t nav_pad_prev = 0;
    static uint64_t nav_pad_mask = 0;
    {
        const uint64_t chord_f3 = btn(kBtnZL) | btn(kBtnStickL);
        const uint64_t chord_f4 = btn(kBtnZL) | btn(kBtnStickR);
        const uint64_t fresh_pb = pb & ~nav_pad_prev;
        if (!menu_blocked && (pb & chord_f3) == chord_f3 && (fresh_pb & chord_f3)) {
            xc2::nav::toggle();
            nav_pad_mask |= chord_f3;
        }
        if ((pb & chord_f4) == chord_f4 && (fresh_pb & chord_f4)) {
            nxrt::play::toggle_picker();
            nav_pad_mask |= chord_f4;
        }
        nav_pad_mask &= pb;
        nav_pad_prev = pb;
    }
    // Gamepad chords for on-the-fly leader switching (LB + physical face buttons):
    //   LB + West  (Xbox X / Switch Y) = previous active Driver
    //   LB + East  (Xbox B / Switch A) = next active Driver
    //   LB + South (Xbox A / Switch B) = previous Blade (field only)
    //   LB + North (Xbox Y / Switch X) = next Blade (field only)
    // While LB is held in-game (not in menus), face buttons are suppressed from reaching the game until released.
    // Off when [xc2] party_switch = false so LB+South reaches the game (e.g. moonjump cheats).
    static xc2::party::ChordState leader_chord;
    {
        if (!focused) xc2::party::sync_enabled();
        const uint64_t all_face = btn(kBtnA) | btn(kBtnB) | btn(kBtnX) | btn(kBtnY);
        const bool lb_held = (pb & btn(kBtnL)) != 0;
        const bool rb_held = (pb & btn(kBtnR)) != 0;
        const bool party_on = xc2::party::enabled();
        xc2::party::set_pad_modifiers(party_on && lb_held && !menu_blocked, rb_held);
        const bool ready = party_on && !menu_blocked && xc2::party::is_chord_ready();
        const xc2::party::CycleMode trig =
            xc2::party::poll_leader_chord(leader_chord, ready, lb_held, phys_face, pb, all_face);
        if (trig != xc2::party::CycleMode::None) {
            xc2::party::request_cycle(trig);
            NXLOG_I("party", "LB+face chord: cycle mode %d requested", static_cast<int>(trig));
        }
    }
    const uint64_t menu_mask = nxrt::play::note_external_pad(b_all, sx, sy, rx, ry) | nav_pad_mask | leader_chord.pad_mask;
    if (menu_blocked) return;
    const uint64_t b = b_all & ~menu_mask;
    if (!b && !sx && !sy && !rx && !ry) return;
    // player 1 and the handheld entry the service also fills (XC2 asks for both)
    for (uint32_t slot : {0u, 9u}) {
        NpadInput &p = out.npad[slot];
        p.buttons |= b;
        if (sx || sy) { p.left.x = sx; p.left.y = sy; }
        if (rx || ry) { p.right.x = rx; p.right.y = ry; }
    }
}


// ---- replay routes (tools/run/route.ps1) ---------------------------------------------------------------
// A route is the input of one run written down: XC2_ROUTE_OUT=<file> records what the game saw (one line per change,
// milliseconds since the recorder started), XC2_ROUTE=<file> plays it back. Comparing two builds needs the same scene,
// and the same buttons at the same milliseconds is what gets there: two runs of the same XC2_PRESS script landed 4100
// and 736 draws/frame apart on 2026-11-20 (HANDOVER 228).
//
//   +1200 A            press A at 1.2 s
//   -1450 A            release A at 1.45 s
//   L3000 0 32767      left stick to (0, 32767) at 3.0 s, held until the next L/R line
namespace route {
struct Bit { const char *name; uint64_t bit; };
const Bit kBits[] = {{"A", nxrt::hid::btn(nxrt::hid::kBtnA)},     {"B", nxrt::hid::btn(nxrt::hid::kBtnB)},
                     {"X", nxrt::hid::btn(nxrt::hid::kBtnX)},     {"Y", nxrt::hid::btn(nxrt::hid::kBtnY)},
                     {"PLUS", nxrt::hid::btn(nxrt::hid::kBtnPlus)}, {"MINUS", nxrt::hid::btn(nxrt::hid::kBtnMinus)},
                     {"L", nxrt::hid::btn(nxrt::hid::kBtnL)},     {"R", nxrt::hid::btn(nxrt::hid::kBtnR)},
                     {"ZL", nxrt::hid::btn(nxrt::hid::kBtnZL)},   {"ZR", nxrt::hid::btn(nxrt::hid::kBtnZR)},
                     {"DPD", nxrt::hid::btn(nxrt::hid::kBtnDown)}, {"DPU", nxrt::hid::btn(nxrt::hid::kBtnUp)},
                     {"DPL", nxrt::hid::btn(nxrt::hid::kBtnLeft)}, {"DPR", nxrt::hid::btn(nxrt::hid::kBtnRight)}};
struct Rec {
    std::mutex mu;
    FILE *f = nullptr;
    bool init = false;
    std::chrono::steady_clock::time_point t0;
    uint64_t btn = 0;
    int32_t lx = 0, ly = 0, rx = 0, ry = 0;
};
Rec &rec() {
    static Rec r;
    return r;
}
// One origin for recording and playback, set when the input source goes live in main: the hid service only samples
// the source once the game asks for input (about 6 s in), so a recorder that started its own clock at the first
// sample wrote +880 for a press scheduled at 7 s, and a playback that started at its thread's start fired 6 s early.
std::chrono::steady_clock::time_point g_route_t0;
long long ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
}
struct Ev { long long ms = 0; char kind = 'B'; bool down = false; uint64_t bit = 0; int32_t x = 0, y = 0; };
}  // namespace route

void route_record(const nxrt::hid::InputSnapshot &s) {
    static const char *path = [] {
        const char *p = std::getenv("XC2_ROUTE_OUT");
        return (p && *p) ? p : nullptr;
    }();
    if (!path) return;
    route::Rec &r = route::rec();
    std::lock_guard<std::mutex> lk(r.mu);
    const uint64_t buttons = s.npad[0].buttons;
    const int32_t lx = s.npad[0].left.x, ly = s.npad[0].left.y, rx = s.npad[0].right.x, ry = s.npad[0].right.y;
    if (!r.init) {
        r.init = true;
        r.t0 = std::chrono::steady_clock::now();
        r.f = std::fopen(path, "wb");
        if (r.f) std::fprintf(r.f, "# xc2 route v1, recorded by XC2_ROUTE_OUT; play it with XC2_ROUTE\n");
        r.btn = buttons;
        r.lx = lx; r.ly = ly; r.rx = rx; r.ry = ry;
        return;
    }
    if (!r.f) return;
    const long long ms = route::ms_since(route::g_route_t0);
    for (const route::Bit &b : route::kBits)
        if ((buttons ^ r.btn) & b.bit) std::fprintf(r.f, "%c%lld %s\n", (buttons & b.bit) ? '+' : '-', ms, b.name);
    r.btn = buttons;
    if (lx != r.lx || ly != r.ly) { std::fprintf(r.f, "L%lld %d %d\n", ms, lx, ly); r.lx = lx; r.ly = ly; }
    if (rx != r.rx || ry != r.ry) { std::fprintf(r.f, "R%lld %d %d\n", ms, rx, ry); r.rx = rx; r.ry = ry; }
    std::fflush(r.f);   // a route whose run ends with the window closed still has its tail on disk
}

}  // namespace

void route_set_origin() {
    route::g_route_t0 = std::chrono::steady_clock::now();   // the origin XC2_ROUTE_OUT and XC2_ROUTE share
}

// Reads the file and drives the source on its own thread. Unknown lines are skipped (a route is data, not a program).
void route_start(const std::shared_ptr<nxrt::hid::ManualInputSource>& src, const char* path) {
    if (!path || !*path) return;
    FILE *f = std::fopen(path, "rb");
    if (!f) {
        std::fprintf(stderr, "route: cannot open %s\n", path);
        return;
    }
    std::vector<route::Ev> evs;
    char line[512];
    while (std::fgets(line, sizeof line, f)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (!*p || *p == '#' || *p == '\r' || *p == '\n') continue;
        route::Ev e;
        if (*p == '+' || *p == '-') {          // a button edge
            e.down = *p == '+';
            char name[32] = {};
            if (std::sscanf(p + 1, "%lld %31s", &e.ms, name) != 2) continue;
            for (const route::Bit &b : route::kBits)
                if (!std::strcmp(b.name, name)) e.bit = b.bit;
            if (!e.bit) continue;
        } else if (*p == 'L' || *p == 'R') {   // a stick position
            e.kind = *p;
            if (std::sscanf(p + 1, "%lld %d %d", &e.ms, &e.x, &e.y) != 3) continue;
        } else {
            continue;
        }
        evs.push_back(e);
    }
    std::fclose(f);
    long long delay = 0;
    if (const char *d = std::getenv("XC2_ROUTE_DELAY")) delay = std::atoll(d);
    std::fprintf(stderr, "route: %zu events from %s, starting at +%lld ms\n", evs.size(), path, delay);
    std::thread([src, evs, delay] {
        const auto start = route::g_route_t0;
        for (const route::Ev &e : evs) {
            std::this_thread::sleep_until(start + std::chrono::milliseconds(delay + e.ms));
            if (e.kind == 'B') {
                if (e.down) src->press(0, e.bit);
                else src->release(0, e.bit);
            } else {
                src->stick(0, e.kind == 'R', e.x, e.y);
            }
        }
    }).detach();
}

std::shared_ptr<nxrt::hid::ManualInputSource> create_live_input(nxrt::gfx::Renderer* renderer) {
    return std::make_shared<LiveInput>(renderer);
}

void start_scripted_presses(const std::shared_ptr<nxrt::hid::ManualInputSource>& src, const char* spec) {
    if (!spec || !*spec) return;
    std::thread([src, text = std::string(spec)] {
        // A button press at <t> is held 120 ms. A stick deflection (RSU/RSD/RSL/RSR/LSU/...) takes "<t>+<seconds>": held that
        // long and then centred. Without a window focus nothing can be driven by the keyboard, so this is how a run tilts the
        // camera on its own (a bug that only shows at a camera angle has to be reproducible in a scripted run).
        struct Ev { uint64_t at_ms; uint64_t btn; int stick; int32_t x, y; double hold_ms; };
        std::vector<Ev> evs;
        size_t i = 0;
        while (i < text.size()) {
            size_t j = text.find_first_of(",; ", i);
            if (j == std::string::npos) j = text.size();
            std::string item = text.substr(i, j - i);
            i = j + 1;
            if (item.empty()) continue;
            const size_t at = item.find_first_of("@#");
            if (at == std::string::npos) continue;
            const std::string name = item.substr(0, at);
            const double when = std::atof(item.c_str() + at + 1);
            double hold = 0.12;
            if (const size_t plus = item.find('+', at); plus != std::string::npos) hold = std::atof(item.c_str() + plus + 1);
            const uint64_t ms = static_cast<uint64_t>(when * (item[at] == '@' ? 1000.0 : 16.0));
            uint64_t bit = ~0ull;
            int stick = -1;
            int32_t sx = 0, sy = 0;
            if (name == "RSU") { stick = 1; sy = 32767; }
            else if (name == "RSD") { stick = 1; sy = -32767; }
            else if (name == "RSL") { stick = 1; sx = -32767; }
            else if (name == "RSR") { stick = 1; sx = 32767; }
            else if (name == "LSU") { stick = 0; sy = 32767; }
            else if (name == "LSD") { stick = 0; sy = -32767; }
            else if (name == "LSL") { stick = 0; sx = -32767; }
            else if (name == "LSR") { stick = 0; sx = 32767; }
            else if (name == "A") bit = nxrt::hid::btn(nxrt::hid::kBtnA);
            else if (name == "B") bit = nxrt::hid::btn(nxrt::hid::kBtnB);
            else if (name == "X") bit = nxrt::hid::btn(nxrt::hid::kBtnX);
            else if (name == "Y") bit = nxrt::hid::btn(nxrt::hid::kBtnY);
            else if (name == "PLUS") bit = nxrt::hid::btn(nxrt::hid::kBtnPlus);
            else if (name == "MINUS") bit = nxrt::hid::btn(nxrt::hid::kBtnMinus);
            else if (name == "L") bit = nxrt::hid::btn(nxrt::hid::kBtnL);
            else if (name == "R") bit = nxrt::hid::btn(nxrt::hid::kBtnR);
            else if (name == "ZL") bit = nxrt::hid::btn(nxrt::hid::kBtnZL);
            else if (name == "ZR") bit = nxrt::hid::btn(nxrt::hid::kBtnZR);
            else if (name == "DPD") bit = nxrt::hid::btn(nxrt::hid::kBtnDown);
            else if (name == "DPU") bit = nxrt::hid::btn(nxrt::hid::kBtnUp);
            else if (name == "DPL") bit = nxrt::hid::btn(nxrt::hid::kBtnLeft);
            else if (name == "DPR") bit = nxrt::hid::btn(nxrt::hid::kBtnRight);
            if (bit != ~0ull) evs.push_back({ms, bit, -1, 0, 0, hold * 1000.0});
            else if (stick >= 0) evs.push_back({ms, 0, stick, sx, sy, hold * 1000.0});
        }
        std::sort(evs.begin(), evs.end(), [](const Ev& a, const Ev& b) { return a.at_ms < b.at_ms; });
        const auto start = std::chrono::steady_clock::now();
        for (const Ev& e : evs) {
            std::this_thread::sleep_until(start + std::chrono::milliseconds(e.at_ms));
            if (e.stick < 0) {
                src->press(0, e.btn);
                std::this_thread::sleep_for(std::chrono::milliseconds(120));
                src->release(0, e.btn);
                std::fprintf(stderr, "input: pressed button 0x%llx at %llu ms\n", (unsigned long long)e.btn,
                             (unsigned long long)e.at_ms);
            } else {
                src->stick(0, e.stick == 1, e.x, e.y);
                std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(e.hold_ms)));
                src->stick(0, e.stick == 1, 0, 0);
                std::fprintf(stderr, "input: %s stick (%d,%d) held %.0f ms at %llu ms\n", e.stick == 1 ? "right" : "left",
                             e.x, e.y, e.hold_ms, (unsigned long long)e.at_ms);
            }
        }
    }).detach();
    std::fprintf(stderr, "scripted input armed: %s\n", spec);
}

}  // namespace xc2::input
