// SPDX-License-Identifier: GPL-3.0-or-later
#include "xc2_prompts.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <nxrt/log.h>
#include <nxrt/memory.h>
#include <nxrt/play.h>
#include <nxrt/tex_patch.h>

#include "xc2_nav_mesh.h"
#include "xc2_party_switch.h"

namespace xc2::prompts {
namespace {

constexpr const char* kTag = "xc2.prompts";

// Matches nxrt::play::PromptStyle enum values (play_types.h):
//   enum class PromptStyle : uint8_t { Switch = 0, Xbox, PlayStation, Keyboard, Auto };
enum PromptMode : int {
    kPromptSwitch = 0,
    kPromptXbox = 1,
    kPromptPlayStation = 2,
    kPromptKeyboard = 3,
    kPromptAuto = 4,
};

enum EffectiveStyle : int {
    kStyleSwitch = 0,
    kStyleXbox = 1,
    kStylePlayStation = 2,
    kStyleKeyboard = 3,   // keyboard/mouse: every badge shows the key bound to that Switch button (issue #134)
};

// Switch slot index (0=A/East, 1=B/South, 2=X/North, 3=Y/West) -> corresponding Xbox glyph index in Switch atlas.
// On Xbox: East='B'(1), South='A'(0), North='Y'(3), West='X'(2).
constexpr int kXboxFaceSwap[4] = {1, 0, 3, 2};

// The badge art comes from analytic shapes, not a photograph, so the BC7 preset meant for photographic content buys nothing visible
// and costs an order of magnitude: one 512x256 atlas of twelve 64x64 cells took ~160 ms at the library default (bc7e 5 "veryslow") and
// a few milliseconds at "fast". Only button.wilay is BC7; the other three atlases are BC3 and ignore this.
constexpr int kPromptBc7Quality = 2;

// ---- 2D SDF procedural glyph renderer (4x supersampled, zero external assets) --------------------------------------------------

struct RGBA {
    float r, g, b, a;
};

inline float clamp01(float v) { return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }
inline float smoothstep(float e0, float e1, float x) {
    const float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.f - 2.f * t);
}

float sd_circle(float px, float py, float cx, float cy, float r) {
    return std::hypot(px - cx, py - cy) - r;
}

float sd_round_box(float px, float py, float cx, float cy, float hx, float hy, float r) {
    const float qx = std::fabs(px - cx) - (hx - r);
    const float qy = std::fabs(py - cy) - (hy - r);
    const float ox = std::max(qx, 0.f), oy = std::max(qy, 0.f);
    return std::hypot(ox, oy) + std::min(std::max(qx, qy), 0.f) - r;
}

// Asymmetric rounded shoulder/trigger badge (matches XC2 L/R/ZL/ZR silhouette).
float sd_shoulder_badge(float px, float py, bool left_side, bool tall) {
    const float hx = tall ? 0.36f : 0.42f;
    const float hy = tall ? 0.40f : 0.34f;
    // Slightly larger top-outer corner radius like XC2's L/R/ZL/ZR shapes.
    const bool outer_top = (left_side ? (px < 0.f) : (px > 0.f)) && (py < 0.f);
    const float r = outer_top ? (tall ? 0.24f : 0.20f) : 0.06f;
    return sd_round_box(px, py, 0.f, 0.02f, hx, hy, r);
}

float sd_segment(float px, float py, float ax, float ay, float bx, float by) {
    const float pax = px - ax, pay = py - ay;
    const float bax = bx - ax, bay = by - ay;
    const float denom = bax * bax + bay * bay;
    const float h = denom > 1e-8f ? clamp01((pax * bax + pay * bay) / denom) : 0.f;
    return std::hypot(pax - bax * h, pay - bay * h);
}

// PlayStation face symbols (normalized coordinates in [-0.5, +0.5]).
float sd_ps_cross(float px, float py, float s, float t) {
    const float d1 = sd_segment(px, py, -s, -s, s, s) - t;
    const float d2 = sd_segment(px, py, -s, s, s, -s) - t;
    return std::min(d1, d2);
}

float sd_ps_circle(float px, float py, float r, float t) {
    return std::fabs(sd_circle(px, py, 0.f, 0.f, r)) - t;
}

float sd_ps_square(float px, float py, float h, float t) {
    return std::fabs(sd_round_box(px, py, 0.f, 0.f, h, h, 0.015f)) - t;
}

float sd_ps_triangle(float px, float py, float r, float t) {
    // Equilateral triangle pointing up, centered visually.
    const float y_off = 0.03f;
    const float ax = 0.f,            ay = -r * 1.05f + y_off;
    const float bx = -r * 0.96f,     by =  r * 0.72f + y_off;
    const float cx =  r * 0.96f,     cy =  r * 0.72f + y_off;
    const float d1 = sd_segment(px, py, ax, ay, bx, by);
    const float d2 = sd_segment(px, py, bx, by, cx, cy);
    const float d3 = sd_segment(px, py, cx, cy, ax, ay);
    return std::min({d1, d2, d3}) - t;
}

// Clean vector strokes for uppercase ASCII characters used on LB/RB/LT/RT/L1/R1/L2/R2.
float sd_char(char ch, float px, float py, float w, float h, float t) {
    const float hw = w * 0.5f, hh = h * 0.5f;
    float d = 1e9f;
    auto seg = [&](float x0, float y0, float x1, float y1) {
        d = std::min(d, sd_segment(px, py, x0 * hw, y0 * hh, x1 * hw, y1 * hh) - t);
    };
    switch (ch) {
        case 'L':
            seg(-0.85f, -1.f, -0.85f,  1.f);
            seg(-0.85f,  1.f,  0.90f,  1.f);
            break;
        case 'R':
            seg(-0.85f, -1.f, -0.85f,  1.f);
            seg(-0.85f, -1.f,  0.35f, -1.f);
            seg( 0.35f, -1.f,  0.80f, -0.72f);
            seg( 0.80f, -0.72f, 0.80f, -0.22f);
            seg( 0.80f, -0.22f, 0.35f,  0.05f);
            seg(-0.85f,  0.05f, 0.35f,  0.05f);
            seg( 0.15f,  0.05f, 0.85f,  1.f);
            break;
        case 'B':
            seg(-0.85f, -1.f, -0.85f,  1.f);
            seg(-0.85f, -1.f,  0.35f, -1.f);
            seg( 0.35f, -1.f,  0.78f, -0.74f);
            seg( 0.78f, -0.74f, 0.78f, -0.25f);
            seg( 0.78f, -0.25f, 0.35f, -0.02f);
            seg(-0.85f, -0.02f, 0.42f, -0.02f);
            seg( 0.42f, -0.02f, 0.86f,  0.25f);
            seg( 0.86f,  0.25f, 0.86f,  0.74f);
            seg( 0.86f,  0.74f, 0.42f,  1.f);
            seg(-0.85f,  1.f,  0.42f,  1.f);
            break;
        case 'T':
            seg(-0.95f, -1.f,  0.95f, -1.f);
            seg( 0.f,   -1.f,  0.f,    1.f);
            break;
        case '1':
            seg(-0.45f, -0.62f, 0.10f, -1.f);
            seg( 0.10f, -1.f,   0.10f,  1.f);
            seg(-0.55f,  1.f,   0.65f,  1.f);
            break;
        case '2':
            seg(-0.78f, -0.58f, -0.42f, -0.96f);
            seg(-0.42f, -0.96f,  0.38f, -0.96f);
            seg( 0.38f, -0.96f,  0.78f, -0.58f);
            seg( 0.78f, -0.58f,  0.78f, -0.22f);
            seg( 0.78f, -0.22f, -0.80f,  1.f);
            seg(-0.80f,  1.f,    0.85f,  1.f);
            break;
        default:
            break;
    }
    return d;
}

float sd_two_chars(const char* text, float px, float py, float char_w, float char_h, float gap, float t) {
    const float off = (char_w + gap) * 0.5f;
    const float d0 = sd_char(text[0], px + off, py, char_w, char_h, t);
    const float d1 = sd_char(text[1], px - off, py, char_w, char_h, t);
    return std::min(d0, d1);
}

// Xbox Menu / PS Options (three horizontal bars).
float sd_menu_bars(float px, float py) {
    const float d1 = sd_segment(px, py, -0.18f, -0.12f, 0.18f, -0.12f) - 0.032f;
    const float d2 = sd_segment(px, py, -0.18f,  0.00f, 0.18f,  0.00f) - 0.032f;
    const float d3 = sd_segment(px, py, -0.18f,  0.12f, 0.18f,  0.12f) - 0.032f;
    return std::min({d1, d2, d3});
}

// Xbox View (two overlapping windows).
float sd_view_windows(float px, float py) {
    const float back = std::fabs(sd_round_box(px, py, -0.06f, -0.06f, 0.13f, 0.10f, 0.015f)) - 0.024f;
    const float front = std::fabs(sd_round_box(px, py, 0.06f, 0.06f, 0.13f, 0.10f, 0.015f)) - 0.024f;
    // Mask back box interior behind front box so overlapping corners read cleanly.
    const float front_fill = sd_round_box(px, py, 0.06f, 0.06f, 0.12f, 0.09f, 0.015f);
    const float back_clipped = std::max(back, -front_fill);
    return std::min(back_clipped, front);
}

// PlayStation Create / Share (three radiating rays).
float sd_ps_create(float px, float py) {
    const float d1 = sd_segment(px, py, -0.13f,  0.11f, -0.19f, -0.10f) - 0.028f;
    const float d2 = sd_segment(px, py,  0.00f,  0.12f,  0.00f, -0.15f) - 0.028f;
    const float d3 = sd_segment(px, py,  0.13f,  0.11f,  0.19f, -0.10f) - 0.028f;
    return std::min({d1, d2, d3});
}

enum GlyphKind {
    kGlyphPsCross,
    kGlyphPsCircle,
    kGlyphPsSquare,
    kGlyphPsTriangle,
    kGlyphLB,
    kGlyphRB,
    kGlyphLT,
    kGlyphRT,
    kGlyphL1,
    kGlyphR1,
    kGlyphL2,
    kGlyphR2,
    kGlyphMenu,
    kGlyphView,
    kGlyphCreate,
    kGlyphText,   // the keyboard/mouse style: a short key label drawn with the stroke font below
    kGlyphMouseLeft,   // a mouse with its left button lit (confirm / attack)
    kGlyphMouseRight,  // ... its right button (cancel)
    kGlyphMouseWheel,  // ... its wheel (scrolling, and the d-pad prompts)
};

// A key label that names a mouse button is drawn as a mouse with that button lit, the way a PC game shows it; everything else uses the
// stroke font. The labels come from the runtime's kbm_short_label(), which spells them exactly this way.
GlyphKind glyph_for_label(const char* label) {
    if (!label) return kGlyphText;
    if (std::strcmp(label, "LMB") == 0) return kGlyphMouseLeft;
    if (std::strcmp(label, "RMB") == 0) return kGlyphMouseRight;
    if (std::strcmp(label, "MMB") == 0 || std::strcmp(label, "WHEEL") == 0) return kGlyphMouseWheel;
    return kGlyphText;
}

// ---- stroke font for keyboard labels: capital letters and digits on a 4 x 6 grid (5 for M/W), y down -----------------------------
// Polylines separated by '|', points "x,y" separated by spaces, drawn for this purpose (the same shapes the Fortune's Weave prompts
// use). Only what a key label can contain, so a badge never has to fall back to a box.
struct StrokeGlyph {
    char c;
    float w;
    const char* path;
};
constexpr StrokeGlyph kStroke[] = {
    {'A', 4, "0,6 2,0 4,6|0.7,4 3.3,4"},
    {'B', 4, "0,3 3,3 4,4 4,5 3,6 0,6 0,0 3,0 4,1 4,2 3,3"},
    {'C', 4, "4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5"},
    {'D', 4, "0,0 0,6 2.4,6 4,4.4 4,1.6 2.4,0 0,0"},
    {'E', 4, "4,0 0,0 0,6 4,6|0,3 3,3"},
    {'F', 4, "4,0 0,0 0,6|0,3 3,3"},
    {'G', 4, "4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5 4,3.2 2.2,3.2"},
    {'H', 4, "0,0 0,6|4,0 4,6|0,3 4,3"},
    {'I', 2, "1,0 1,6|0,0 2,0|0,6 2,6"},
    {'J', 4, "4,0 4,5 3,6 1,6 0,5"},
    {'K', 4, "0,0 0,6|4,0 0,4|1.4,2.9 4,6"},
    {'L', 4, "0,0 0,6 4,6"},
    {'M', 5, "0,6 0,0 2.5,3.5 5,0 5,6"},
    {'N', 4, "0,6 0,0 4,6 4,0"},
    {'O', 4, "1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0"},
    {'P', 4, "0,6 0,0 3,0 4,1 4,2 3,3 0,3"},
    {'Q', 4, "1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0|2.6,4.6 4,6"},
    {'R', 4, "0,6 0,0 3,0 4,1 4,2 3,3 0,3|2,3 4,6"},
    {'S', 4, "4,1 3,0 1,0 0,1 0,2 1,3 3,3 4,4 4,5 3,6 1,6 0,5"},
    {'T', 4, "0,0 4,0|2,0 2,6"},
    {'U', 4, "0,0 0,5 1,6 3,6 4,5 4,0"},
    {'V', 4, "0,0 2,6 4,0"},
    {'W', 5, "0,0 1.2,6 2.5,2.5 3.8,6 5,0"},
    {'X', 4, "0,0 4,6|4,0 0,6"},
    {'Y', 4, "0,0 2,3 4,0|2,3 2,6"},
    {'Z', 4, "0,0 4,0 0,6 4,6"},
    {'0', 4, "1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0"},
    {'1', 3, "0.5,1 1.5,0 1.5,6|0,6 3,6"},
    {'2', 4, "0,1 1,0 3,0 4,1 4,2 0,6 4,6"},
    {'3', 4, "0,1 1,0 3,0 4,1 4,2 3,3 1.5,3|3,3 4,4 4,5 3,6 1,6 0,5"},
    {'4', 4, "3,6 3,0 0,4 4,4"},
    {'5', 4, "4,0 0,0 0,3 3,3 4,4 4,5 3,6 0,6"},
    {'6', 4, "3.5,0 2,0 0,2 0,5 1,6 3,6 4,5 4,4 3,3 0,3"},
    {'7', 4, "0,0 4,0 1.5,6"},
    {'8', 4, "1,3 0,2 0,1 1,0 3,0 4,1 4,2 3,3 1,3 0,4 0,5 1,6 3,6 4,5 4,4 3,3"},
    {'9', 4, "4,3 1,3 0,2 0,1 1,0 3,0 4,1 4,4 2,6 0.5,6"},
};

// A mouse, seen from above: one body outline for all three prompts, the two buttons split at the top with the named one lit, or - for the
// wheel - a small rounded bar standing where the wheel sits. which: 0 left, 1 right, 2 the wheel.
// Normalized to the badge, same space as the stroke font (y down).
float sd_mouse(float px, float py, int which) {
    // As large as the disc allows without touching it: the body reaches about two thirds of the disc's diameter.
    const float hx = 0.200f, hy = 0.280f, corner = 0.170f, cy = 0.020f, stroke = 0.034f;
    const float body = sd_round_box(px, py, 0.f, cy, hx, hy, corner);
    const float ring = std::fabs(body) - stroke;          // the body as an outline
    const float top = cy - hy, split = cy - 0.030f;       // the buttons run from the top edge down to the split
    float d = ring;
    d = std::min(d, sd_segment(px, py, -hx + 0.02f, split, hx - 0.02f, split) - 0.022f);   // the line under the buttons
    if (which == 2) {
        // The wheel: a filled rounded bar standing in the button area, filled the same way the two buttons are.
        const float bar = sd_round_box(px, py, 0.f, (top + split) * 0.5f + 0.010f, 0.052f, 0.082f, 0.046f);
        return std::min(d, bar);
    }
    d = std::min(d, sd_segment(px, py, 0.f, top + 0.025f, 0.f, split) - 0.022f);           // the split between the buttons
    const bool in_buttons = (py > top + 0.035f) && (py < split - 0.022f) && (body < -0.050f);
    const bool in_side = (which == 0) ? (px < -0.024f) : (px > 0.024f);
    if (in_buttons && in_side) d = std::min(d, -0.045f);  // lit: solid ink
    return d;
}

const StrokeGlyph* stroke_glyph(char c) {
    for (const StrokeGlyph& g : kStroke)
        if (g.c == c) return &g;
    return nullptr;
}

// One label, laid out once per badge: the pixel loop below only measures distances. Parsing the path strings per pixel made a
// repaint of the QTE atlases cost ~100 ms a frame (issue: 9 fps after switching to the keyboard style).
struct TextStrokes {
    static constexpr int kMaxSegments = 96;
    float seg[kMaxSegments][4] = {};   // x0, y0, x1, y1
    int count = 0;
    float weight = 0.f;                // stroke half-width, in the same normalized units
    // Bounds of the ink plus a margin, so a sample outside them can answer "no ink" without measuring every segment.
    float minx = 0.f, miny = 0.f, maxx = 0.f, maxy = 0.f;
};

TextStrokes build_text(const char* text, float maxw, float maxh) {
    TextStrokes out;
    if (!text || !*text) return out;
    constexpr float kGap = 1.5f, kH = 6.f, kWeight = 0.72f;   // stroke half-width in grid units (1.4 px at a 48 px cell)
    constexpr float kThick = 2.f * kWeight;
    float units = 0.f;
    int n = 0;
    for (const char* p = text; *p; ++p)
        if (const StrokeGlyph* g = stroke_glyph(*p)) { units += g->w; ++n; }
    if (!n) return out;
    units += kGap * static_cast<float>(n - 1);
    const float s = std::min(maxw / (units + kThick), maxh / (kH + kThick));
    out.weight = kWeight * s;
    float x = -0.5f * units * s;
    const float y0 = -0.5f * kH * s;
    for (const char* p = text; *p; ++p) {
        const StrokeGlyph* g = stroke_glyph(*p);
        if (!g) continue;
        const char* q = g->path;
        float ax = 0.f, ay = 0.f;
        bool have = false;
        while (*q) {
            if (*q == '|') { have = false; ++q; continue; }
            if (*q == ' ') { ++q; continue; }
            char* e = nullptr;
            const float gx = std::strtof(q, &e);
            q = e + 1;   // the comma
            const float gy = std::strtof(q, &e);
            q = e;
            const float qx = x + gx * s, qy = y0 + gy * s;
            if (have && out.count < TextStrokes::kMaxSegments) {
                out.seg[out.count][0] = ax;
                out.seg[out.count][1] = ay;
                out.seg[out.count][2] = qx;
                out.seg[out.count][3] = qy;
                ++out.count;
            }
            ax = qx;
            ay = qy;
            have = true;
        }
        x += (g->w + kGap) * s;
    }
    if (out.count > 0) {
        // Margin covers the stroke half-width plus the widest ink threshold the callers use (0.024 on the 3D key face).
        const float m = out.weight + 0.06f;
        out.minx = out.seg[0][0];
        out.maxx = out.seg[0][0];
        out.miny = out.seg[0][1];
        out.maxy = out.seg[0][1];
        for (int i = 0; i < out.count; ++i) {
            out.minx = std::min({out.minx, out.seg[i][0], out.seg[i][2]});
            out.maxx = std::max({out.maxx, out.seg[i][0], out.seg[i][2]});
            out.miny = std::min({out.miny, out.seg[i][1], out.seg[i][3]});
            out.maxy = std::max({out.maxy, out.seg[i][1], out.seg[i][3]});
        }
        out.minx -= m;
        out.miny -= m;
        out.maxx += m;
        out.maxy += m;
    }
    return out;
}

// Distance from (px, py) to the laid-out strokes; 1e9 (no ink) when there is nothing to draw or the sample is outside the ink's bounds.
float sd_text(const TextStrokes& t, float px, float py) {
    if (t.count == 0 || px < t.minx || px > t.maxx || py < t.miny || py > t.maxy) return 1e9f;
    float d = 1e9f;
    for (int i = 0; i < t.count; ++i)
        d = std::min(d, sd_segment(px, py, t.seg[i][0], t.seg[i][1], t.seg[i][2], t.seg[i][3]) - t.weight);
    return d;
}

// Render an icon cell matching XC2's button.wilay (glow=true, 64x64) or font_icon.wilay (glow=false, 48x48). `slot` is the cell of
// ui_rects() the badge goes into, which decides its silhouette; `text` is the key label when kind == kGlyphText (keyboard/mouse
// style) and ignored otherwise.
void render_ui_badge(uint32_t size, bool glow, GlyphKind kind, int slot, const char* text, std::vector<uint8_t>& out) {
    out.assign(static_cast<size_t>(size) * size * 4, 0);
    const float aa = 1.15f / static_cast<float>(size);

    // Native XC2 palette from button.wilay / font_icon.wilay.
    RGBA body = glow ? RGBA{0.96f, 0.985f, 1.0f, 1.0f} : RGBA{0.945f, 0.945f, 0.945f, 1.0f};
    RGBA ink  = glow ? RGBA{0.21f, 0.52f, 0.70f, 1.0f} : RGBA{0.15f, 0.16f, 0.18f, 1.0f};
    const RGBA glow_col = {0.10f, 0.65f, 0.94f, 1.0f};

    // Subtle iconic Sony colors for PS face buttons so symbols read effortlessly at a glance.
    if (kind == kGlyphPsCircle)   ink = glow ? RGBA{0.88f, 0.28f, 0.30f, 1.0f} : RGBA{0.82f, 0.24f, 0.26f, 1.0f};
    if (kind == kGlyphPsCross)    ink = glow ? RGBA{0.22f, 0.52f, 0.92f, 1.0f} : RGBA{0.20f, 0.48f, 0.86f, 1.0f};
    if (kind == kGlyphPsTriangle) ink = glow ? RGBA{0.14f, 0.68f, 0.48f, 1.0f} : RGBA{0.14f, 0.62f, 0.44f, 1.0f};
    if (kind == kGlyphPsSquare)   ink = glow ? RGBA{0.80f, 0.36f, 0.68f, 1.0f} : RGBA{0.74f, 0.32f, 0.62f, 1.0f};

    // The silhouette comes from the cell, not from the glyph: 0..3 are the face buttons, 4/5 the small +/- discs, 6..11 the tab-shaped
    // shoulder badges (ZL/ZR taller than L/R). Keyboard labels have to keep that shape, so it cannot follow the glyph kind.
    const bool is_shoulder = (slot >= 6 && slot <= 11);
    const bool is_left = (slot == 6 || slot == 8 || slot == 10);
    const bool tall_trigger = (slot == 10 || slot == 11);

    // The label is laid out once per cell, never per pixel (see build_text).
    // Kept well inside the silhouette: a label that runs to the edge of the disc reads as cramped, and the game's own glyphs never do.
    const TextStrokes strokes =
        (kind == kGlyphText) ? build_text(text, is_shoulder ? 0.46f : 0.54f, is_shoulder ? 0.26f : 0.34f) : TextStrokes{};

    auto eval_shape = [&](float px, float py) -> float {
        if (is_shoulder) return sd_shoulder_badge(px, py, is_left, tall_trigger);
        return sd_circle(px, py, 0.f, 0.f, glow ? 0.395f : 0.435f);
    };

    auto eval_glyph = [&](float px, float py) -> float {
        const float gy = is_shoulder ? (py - 0.02f) : py;
        if (kind == kGlyphText) return sd_text(strokes, px, gy);
        if (kind == kGlyphMouseLeft)   return sd_mouse(px, gy, 0);
        if (kind == kGlyphMouseRight)  return sd_mouse(px, gy, 1);
        if (kind == kGlyphMouseWheel)  return sd_mouse(px, gy, 2);
        switch (kind) {
            case kGlyphPsCross:    return sd_ps_cross(px, gy, 0.175f, 0.044f);
            case kGlyphPsCircle:   return sd_ps_circle(px, gy, 0.205f, 0.042f);
            case kGlyphPsSquare:   return sd_ps_square(px, gy, 0.185f, 0.042f);
            case kGlyphPsTriangle: return sd_ps_triangle(px, gy, 0.220f, 0.042f);
            case kGlyphLB:         return sd_two_chars("LB", px, gy, 0.22f, 0.34f, 0.08f, 0.036f);
            case kGlyphRB:         return sd_two_chars("RB", px, gy, 0.22f, 0.34f, 0.08f, 0.036f);
            case kGlyphLT:         return sd_two_chars("LT", px, gy, 0.22f, 0.34f, 0.08f, 0.036f);
            case kGlyphRT:         return sd_two_chars("RT", px, gy, 0.22f, 0.34f, 0.08f, 0.036f);
            case kGlyphL1:         return sd_two_chars("L1", px, gy, 0.22f, 0.34f, 0.08f, 0.036f);
            case kGlyphR1:         return sd_two_chars("R1", px, gy, 0.22f, 0.34f, 0.08f, 0.036f);
            case kGlyphL2:         return sd_two_chars("L2", px, gy, 0.22f, 0.34f, 0.08f, 0.036f);
            case kGlyphR2:         return sd_two_chars("R2", px, gy, 0.22f, 0.34f, 0.08f, 0.036f);
            case kGlyphMenu:       return sd_menu_bars(px, gy);
            case kGlyphView:       return sd_view_windows(px, gy);
            case kGlyphCreate:     return sd_ps_create(px, gy);
        }
        return 1.f;
    };

    static constexpr float kOff[2] = {0.25f, 0.75f};
    for (uint32_t y = 0; y < size; ++y) {
        for (uint32_t x = 0; x < size; ++x) {
            float ar = 0.f, ag = 0.f, ab = 0.f, aa_sum = 0.f;
            for (int sy = 0; sy < 2; ++sy) {
                for (int sx = 0; sx < 2; ++sx) {
                    const float px = (static_cast<float>(x) + kOff[sx]) / static_cast<float>(size) - 0.5f;
                    const float py = (static_cast<float>(y) + kOff[sy]) / static_cast<float>(size) - 0.5f;
                    const float ds = eval_shape(px, py);
                    const float dg = eval_glyph(px, py);
                    const float cov_body = 1.f - smoothstep(-aa, aa, ds);
                    const float cov_ink  = (1.f - smoothstep(-aa, aa, dg)) * cov_body;

                    float cr = 0.f, cg = 0.f, cb = 0.f, ca = 0.f;
                    if (glow && ds > -aa) {
                        const float g_a = std::exp(-std::max(ds, 0.f) * 26.f) * 0.72f;
                        cr = glow_col.r * g_a;
                        cg = glow_col.g * g_a;
                        cb = glow_col.b * g_a;
                        ca = g_a;
                    }
                    if (cov_body > 0.f) {
                        const float ir = body.r * (1.f - cov_ink) + ink.r * cov_ink;
                        const float ig = body.g * (1.f - cov_ink) + ink.g * cov_ink;
                        const float ib = body.b * (1.f - cov_ink) + ink.b * cov_ink;
                        // Porter-Duff source-over premultiplied.
                        cr = ir * cov_body + cr * (1.f - cov_body);
                        cg = ig * cov_body + cg * (1.f - cov_body);
                        cb = ib * cov_body + cb * (1.f - cov_body);
                        ca = cov_body + ca * (1.f - cov_body);
                    }
                    ar += cr; ag += cg; ab += cb; aa_sum += ca;
                }
            }
            const float a = aa_sum * 0.25f;
            uint8_t* dst = &out[(static_cast<size_t>(y) * size + x) * 4];
            if (a > 1e-4f) {
                dst[0] = static_cast<uint8_t>(std::clamp((ar * 0.25f / a) * 255.f + 0.5f, 0.f, 255.f));
                dst[1] = static_cast<uint8_t>(std::clamp((ag * 0.25f / a) * 255.f + 0.5f, 0.f, 255.f));
                dst[2] = static_cast<uint8_t>(std::clamp((ab * 0.25f / a) * 255.f + 0.5f, 0.f, 255.f));
                dst[3] = static_cast<uint8_t>(std::clamp(a * 255.f + 0.5f, 0.f, 255.f));
            }
        }
    }
}

// Render a 144x144 glossy cyan XC2 QTE button orb (mnu032_button_icon.wilay) with PlayStation symbol.
void render_qte_ps_orb(uint32_t size, GlyphKind kind, const char* text, std::vector<uint8_t>& out) {
    out.assign(static_cast<size_t>(size) * size * 4, 0);
    const float aa = 1.15f / static_cast<float>(size);

    const TextStrokes strokes = (kind == kGlyphText) ? build_text(text, 0.42f, 0.26f) : TextStrokes{};

    auto eval_glyph = [&](float px, float py) -> float {
        if (kind == kGlyphText) return sd_text(strokes, px, py);
        if (kind == kGlyphMouseLeft)   return sd_mouse(px, py, 0);
        if (kind == kGlyphMouseRight)  return sd_mouse(px, py, 1);
        if (kind == kGlyphMouseWheel)  return sd_mouse(px, py, 2);
        switch (kind) {
            case kGlyphPsCross:    return sd_ps_cross(px, py, 0.165f, 0.044f);
            case kGlyphPsCircle:   return sd_ps_circle(px, py, 0.195f, 0.042f);
            case kGlyphPsSquare:   return sd_ps_square(px, py, 0.175f, 0.042f);
            case kGlyphPsTriangle: return sd_ps_triangle(px, py, 0.210f, 0.042f);
            default:               return 1.f;
        }
    };

    static constexpr float kOff[2] = {0.25f, 0.75f};
    for (uint32_t y = 0; y < size; ++y) {
        for (uint32_t x = 0; x < size; ++x) {
            float ar = 0.f, ag = 0.f, ab = 0.f, aa_sum = 0.f;
            for (int sy = 0; sy < 2; ++sy) {
                for (int sx = 0; sx < 2; ++sx) {
                    const float px = (static_cast<float>(x) + kOff[sx]) / static_cast<float>(size) - 0.5f;
                    const float py = (static_cast<float>(y) + kOff[sy]) / static_cast<float>(size) - 0.5f;
                    const float r = std::hypot(px, py);
                    const float ds = r - 0.355f;
                    const float cov_orb = 1.f - smoothstep(-aa, aa, ds);

                    float cr = 0.f, cg = 0.f, cb = 0.f, ca = 0.f;
                    if (ds > -aa) {
                        const float g_a = std::exp(-std::max(ds, 0.f) * 32.f) * 0.45f;
                        cr = 0.02f * g_a; cg = 0.75f * g_a; cb = 0.90f * g_a; ca = g_a;
                    }
                    if (cov_orb > 0.f) {
                        // Match XC2's glossy cyan QTE orb gradient + upper specular dome + bright aqua rim.
                        const float ny = clamp01((py + 0.355f) / 0.710f);
                        float br = 0.04f + (1.f - ny) * 0.08f;
                        float bg = 0.34f + (1.f - ny) * 0.36f;
                        float bb = 0.42f + (1.f - ny) * 0.38f;
                        // Top glossy crescent highlight.
                        const float dome = 1.f - smoothstep(-aa * 2.f, aa * 2.f, py - (-0.01f - px * px * 0.65f));
                        if (dome > 0.f) {
                            const float spec = dome * (0.42f + (1.f - ny) * 0.35f);
                            br = br * (1.f - spec) + 0.36f * spec;
                            bg = bg * (1.f - spec) + 0.94f * spec;
                            bb = bb * (1.f - spec) + 0.98f * spec;
                        }
                        // Bright aqua inner rim.
                        const float rim = smoothstep(0.305f, 0.345f, r);
                        br = br * (1.f - rim) + 0.22f * rim;
                        bg = bg * (1.f - rim) + 0.95f * rim;
                        bb = bb * (1.f - rim) + 1.00f * rim;

                        // Bold white symbol with dark teal outline (same look as A/B/X/Y in mnu032_button_icon.wilay).
                        const float dg = eval_glyph(px, py);
                        const float cov_out  = 1.f - smoothstep(0.018f - aa, 0.018f + aa, dg);
                        const float cov_fill = 1.f - smoothstep(-aa, aa, dg);
                        br = br * (1.f - cov_out) + 0.05f * cov_out;
                        bg = bg * (1.f - cov_out) + 0.31f * cov_out;
                        bb = bb * (1.f - cov_out) + 0.42f * cov_out;
                        br = br * (1.f - cov_fill) + 0.98f * cov_fill;
                        bg = bg * (1.f - cov_fill) + 0.99f * cov_fill;
                        bb = bb * (1.f - cov_fill) + 1.00f * cov_fill;

                        cr = br * cov_orb + cr * (1.f - cov_orb);
                        cg = bg * cov_orb + cg * (1.f - cov_orb);
                        cb = bb * cov_orb + cb * (1.f - cov_orb);
                        ca = cov_orb + ca * (1.f - cov_orb);
                    }
                    ar += cr; ag += cg; ab += cb; aa_sum += ca;
                }
            }
            const float a = aa_sum * 0.25f;
            uint8_t* dst = &out[(static_cast<size_t>(y) * size + x) * 4];
            if (a > 1e-4f) {
                dst[0] = static_cast<uint8_t>(std::clamp((ar * 0.25f / a) * 255.f + 0.5f, 0.f, 255.f));
                dst[1] = static_cast<uint8_t>(std::clamp((ag * 0.25f / a) * 255.f + 0.5f, 0.f, 255.f));
                dst[2] = static_cast<uint8_t>(std::clamp((ab * 0.25f / a) * 255.f + 0.5f, 0.f, 255.f));
                dst[3] = static_cast<uint8_t>(std::clamp(a * 255.f + 0.5f, 0.f, 255.f));
            }
        }
    }
}

// Render a 192x160 3D glossy cyan mash-QTE button (mnu032_button_push_main.wilay) with PlayStation symbol.
// Matches the exact pixel bbox of XC2's native sprites: up=(43,29..153,107), pressed=(43,38..153,107).
void render_qte_push_ps_button(bool pressed, GlyphKind kind, const char* text, std::vector<uint8_t>& out) {
    constexpr uint32_t W = 192, H = 160;
    out.assign(static_cast<size_t>(W) * H * 4, 0);
    const float cx = 98.0f;
    const float rx = 52.0f;
    const float ry = 27.5f;
    const float cy_top = pressed ? 67.0f : 58.0f;
    const float cy_bot = 76.5f;
    const float aa = 0.025f;

    const TextStrokes strokes = (kind == kGlyphText) ? build_text(text, 0.54f, 0.38f) : TextStrokes{};

    auto eval_glyph = [&](float gx, float gy) -> float {
        if (kind == kGlyphText) return sd_text(strokes, gx, gy);
        if (kind == kGlyphMouseLeft)   return sd_mouse(gx, gy, 0);
        if (kind == kGlyphMouseRight)  return sd_mouse(gx, gy, 1);
        if (kind == kGlyphMouseWheel)  return sd_mouse(gx, gy, 2);
        switch (kind) {
            case kGlyphPsCross:    return sd_ps_cross(gx, gy, 0.205f, 0.052f);
            case kGlyphPsCircle:   return sd_ps_circle(gx, gy, 0.235f, 0.050f);
            case kGlyphPsSquare:   return sd_ps_square(gx, gy, 0.210f, 0.050f);
            case kGlyphPsTriangle: return sd_ps_triangle(gx, gy, 0.250f, 0.050f);
            default:               return 1.f;
        }
    };

    static constexpr float kOff[2] = {0.25f, 0.75f};
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            // Fast skip outside bounding region.
            if (x < 38 || x > 158 || y < 24 || y > 114) continue;
            float ar = 0.f, ag = 0.f, ab = 0.f, aa_sum = 0.f;
            for (int sy = 0; sy < 2; ++sy) {
                for (int sx = 0; sx < 2; ++sx) {
                    const float px = static_cast<float>(x) + kOff[sx];
                    const float py = static_cast<float>(y) + kOff[sy];
                    const float ex = (px - cx) / rx;
                    const float ey_top = (py - cy_top) / ry;
                    const float ey_bot = (py - cy_bot) / ry;
                    const float r_top = std::hypot(ex, ey_top);
                    const float r_bot = std::hypot(ex, ey_bot);

                    const float cov_top = 1.f - smoothstep(1.f - aa, 1.f + aa, r_top);
                    // Cylinder side wall: between cy_top and cy_bot vertically, within |ex| <= 1, and inside/above bottom ellipse.
                    const float side_x = 1.f - smoothstep(1.f - aa, 1.f + aa, std::fabs(ex));
                    const float side_bot = 1.f - smoothstep(1.f - aa, 1.f + aa, r_bot);
                    const float in_wall_band = (py >= cy_top && py <= cy_bot) ? side_x : 0.f;
                    const float cov_side = std::max(in_wall_band, (py > cy_top) ? side_bot : 0.f);

                    float cr = 0.f, cg = 0.f, cb = 0.f, ca = 0.f;
                    if (cov_side > 0.f) {
                        // Dark teal 3D cylindrical side wall with subtle horizontal shading.
                        const float shade = 0.45f + 0.55f * std::max(0.f, 1.f - std::fabs(ex) * 0.75f);
                        const float sr = 0.02f * shade;
                        const float sg = 0.34f * shade;
                        const float sb = 0.40f * shade;
                        cr = sr * cov_side;
                        cg = sg * cov_side;
                        cb = sb * cov_side;
                        ca = cov_side;
                    }
                    if (cov_top > 0.f) {
                        // Glossy cyan top face matching XC2's 3D mash button.
                        const float ny = clamp01((ey_top + 1.f) * 0.5f);
                        float br = 0.05f + (1.f - ny) * 0.10f;
                        float bg = 0.48f + (1.f - ny) * 0.36f;
                        float bb = 0.56f + (1.f - ny) * 0.36f;
                        // Upper glossy specular dome.
                        const float dome = 1.f - smoothstep(-0.08f, 0.08f, ey_top - (-0.05f - ex * ex * 0.35f));
                        if (dome > 0.f) {
                            const float spec = dome * (0.35f + (1.f - ny) * 0.35f);
                            br = br * (1.f - spec) + 0.45f * spec;
                            bg = bg * (1.f - spec) + 0.96f * spec;
                            bb = bb * (1.f - spec) + 0.99f * spec;
                        }
                        // Bright aqua rim.
                        const float rim = smoothstep(0.86f, 0.98f, r_top);
                        br = br * (1.f - rim) + 0.35f * rim;
                        bg = bg * (1.f - rim) + 0.96f * rim;
                        bb = bb * (1.f - rim) + 1.00f * rim;

                        // Foreshortened PlayStation symbol lying flat on the 3D top face.
                        const float dg = eval_glyph(ex * 0.48f, ey_top * 0.48f);
                        const float g_aa = 0.015f;
                        const float cov_out  = 1.f - smoothstep(0.024f - g_aa, 0.024f + g_aa, dg);
                        const float cov_fill = 1.f - smoothstep(-g_aa, g_aa, dg);
                        br = br * (1.f - cov_out) + 0.04f * cov_out;
                        bg = bg * (1.f - cov_out) + 0.30f * cov_out;
                        bb = bb * (1.f - cov_out) + 0.40f * cov_out;
                        br = br * (1.f - cov_fill) + 0.98f * cov_fill;
                        bg = bg * (1.f - cov_fill) + 0.99f * cov_fill;
                        bb = bb * (1.f - cov_fill) + 1.00f * cov_fill;

                        cr = br * cov_top + cr * (1.f - cov_top);
                        cg = bg * cov_top + cg * (1.f - cov_top);
                        cb = bb * cov_top + cb * (1.f - cov_top);
                        ca = cov_top + ca * (1.f - cov_top);
                    }
                    ar += cr; ag += cg; ab += cb; aa_sum += ca;
                }
            }
            const float a = aa_sum * 0.25f;
            uint8_t* dst = &out[(static_cast<size_t>(y) * W + x) * 4];
            if (a > 1e-4f) {
                dst[0] = static_cast<uint8_t>(std::clamp((ar * 0.25f / a) * 255.f + 0.5f, 0.f, 255.f));
                dst[1] = static_cast<uint8_t>(std::clamp((ag * 0.25f / a) * 255.f + 0.5f, 0.f, 255.f));
                dst[2] = static_cast<uint8_t>(std::clamp((ab * 0.25f / a) * 255.f + 0.5f, 0.f, 255.f));
                dst[3] = static_cast<uint8_t>(std::clamp(a * 255.f + 0.5f, 0.f, 255.f));
            }
        }
    }
}

// ---- Atlas definitions & live patch state --------------------------------------------------------------------------------------

enum AtlasKind : int {
    kAtlasButton = 0,    // /menu/image/button.wilay (512x256 BC7, 64x64 cells)
    kAtlasFontIcon = 1,  // /menu/image/font_icon.wilay (384x192 BC3, 48x48 cells)
    kAtlasQte = 2,       // /menu/image/mnu032_button_icon[_new].wilay (576x144 BC3, 144x144 cells)
    // The single-atlas loop casts its index k straight to AtlasKind: kAtlasSpecial MUST stay at kSingleAtlasCount-1 (3).
    kAtlasSpecial = 3,   // /menu/image/mnu314_special_base01.wilay (256x64 BC3: red "Special!" pill + white X badge, Merc Assault HUD)
    kAtlasPush = 4,      // /menu/image/mnu032_button_push_main.wilay (8 separate 192x160 BC3 sprites: A/B/X/Y up & down)
};

constexpr int kSingleAtlasCount = 4;
constexpr uint32_t kSpecialTexW = 184;   // /menu/image/mnu314_special_base01.wilay (Merc Assault "Special!" pill)
constexpr uint32_t kSpecialTexH = 40;
// The white badge disc sits at (24,19) r~12.5 in that atlas; the Switch X is baked into it. The glyph is repainted inside
// this rectangle, which stays strictly inside the disc so the pill's rounded alpha edge and gradient are left alone.
// The rectangle must be 4-pixel aligned (the block patch path rejects anything else) and still sit strictly inside the disc.
constexpr uint32_t kSpecialGlyphX = 16;
constexpr uint32_t kSpecialGlyphY = 12;
constexpr uint32_t kSpecialGlyphW = 16;
constexpr uint32_t kSpecialGlyphH = 16;
constexpr int kPushSlotCount = 8;  // 0=A_up, 1=A_down, 2=B_up, 3=B_down, 4=X_up, 5=X_down, 6=Y_up, 7=Y_down

struct CellRect {
    uint32_t x, y, w, h;
};

// Standard 12 patchable slots of button.wilay & font_icon.wilay:
// 0..3: A, B, X, Y   4: Minus   5: Plus   6: L   7: R   8: ZL   9: ZR   10: ZL2   11: ZR2
constexpr int kUiSlotCount = 12;
constexpr int kQteSlotCount = 4;

// The axis prompts that share those atlases: a stick and the d-pad are not buttons, so they are patched separately and only for the
// keyboard style (a pad's own stick and d-pad icons are already right). Cell map read off the decoded atlas (handover 152, section 612).
struct ExtraSlot {
    uint32_t x, y;   // cell in the 8x4 grid
    int label;       // index into PromptKeyLabels::label
};
// The bottom bar draws "free cursor" with the plain stick glyph and "select" with one of the d-pad dot clusters; the "press" twins
// and the generic diamond are used elsewhere, so both sets are patched. Cell index = y * 8 + x.
constexpr int kExtraSlotCount = 7;
constexpr ExtraSlot kExtraSlots[kExtraSlotCount] = {
    {3, 1, 12},   // 11 L stick ("free cursor" on some screens)      -> the left stick's horizontal pair
    {4, 1, 13},   // 12 R stick ("free cursor")                       -> the right stick's horizontal pair
    {1, 1, 12},   // 9  L stick press                                 -> the left stick's horizontal pair
    {2, 1, 13},   // 10 R stick press                                 -> the right stick's horizontal pair
    {0, 0, 14},   // 0  d-pad diamond (generic)                       -> the d-pad's horizontal pair
    {4, 3, 14},   // 28 d-pad dot cluster                             -> the d-pad's horizontal pair
    {5, 3, 14},   // 29 d-pad dot cluster, one dot filled             -> the d-pad's horizontal pair
};
constexpr int kUiTotalSlots = kUiSlotCount + kExtraSlotCount;

std::array<CellRect, kUiTotalSlots> ui_rects(uint32_t c) {
    return {{
        {7 * c, 0 * c, c, c},  // A
        {0 * c, 1 * c, c, c},  // B
        {5 * c, 0 * c, c, c},  // X
        {6 * c, 0 * c, c, c},  // Y
        {3 * c, 0 * c, c, c},  // Minus (-)
        {4 * c, 0 * c, c, c},  // Plus (+)
        {5 * c, 1 * c, c, c},  // L
        {6 * c, 1 * c, c, c},  // R
        {7 * c, 1 * c, c, c},  // ZL
        {0 * c, 2 * c, c, c},  // ZR
        {3 * c, 2 * c, c, c},  // ZL2
        {4 * c, 2 * c, c, c},  // ZR2
        {kExtraSlots[0].x * c, kExtraSlots[0].y * c, c, c},  // L stick
        {kExtraSlots[1].x * c, kExtraSlots[1].y * c, c, c},  // R stick
        {kExtraSlots[2].x * c, kExtraSlots[2].y * c, c, c},  // L stick press
        {kExtraSlots[3].x * c, kExtraSlots[3].y * c, c, c},  // R stick press
        {kExtraSlots[4].x * c, kExtraSlots[4].y * c, c, c},  // d-pad diamond
        {kExtraSlots[5].x * c, kExtraSlots[5].y * c, c, c},  // d-pad cluster
        {kExtraSlots[6].x * c, kExtraSlots[6].y * c, c, c},  // d-pad cluster, one dot filled
    }};
}

std::array<CellRect, kQteSlotCount> qte_rects() {
    return {{
        {0,   0, 144, 144},  // A
        {144, 0, 144, 144},  // B
        {288, 0, 144, 144},  // X
        {432, 0, 144, 144},  // Y
    }};
}

struct TrackedTex {
    uint32_t id = 0;
    AtlasKind kind = kAtlasButton;
    int push_slot = -1;  // 0..7 when kind == kAtlasPush
    int applied_style = kStyleSwitch;
    bool applied_swap_ab = false;
    uint64_t applied_epoch = 0;   // the bindings the keyboard labels were drawn for (kStyleKeyboard only)
    // Original Switch compressed blocks per slot (12 for button/font_icon, 4 for QTE, unused for kAtlasPush which uses shared push_orig).
    std::vector<std::vector<uint8_t>> orig_blocks;
    // Cached encoded PlayStation Circle(0) and Cross(1) blocks for instant (<0.2 ms) zero-reencode battle entry/exit swap.
    std::vector<uint8_t> ps_ab_blocks[2];
};

struct AtlasSig {
    const char* path = "";
    uint32_t width = 0, height = 0;
    size_t match_bytes = 0;
    bool loaded = false;
    std::vector<uint8_t> prefix;
};

struct PromptState {
    int sig_attempts = 0;
    AtlasSig sigs[kSingleAtlasCount] = {
        {"/menu/image/button.wilay",             512, 256, 4096,  false, {}},
        {"/menu/image/font_icon.wilay",          384, 192, 4096,  false, {}},
        {"/menu/image/mnu032_button_icon.wilay", 576, 144, 16384, false, {}},
        {"/menu/image/mnu314_special_base01.wilay", 184, 40, 4096, false, {}},
    };
    bool push_sigs_loaded = false;
    std::vector<uint8_t> push_prefix[kPushSlotCount];  // 16384-byte unique tiled prefixes from mnu032_button_push_main.wilay [2..9]
    std::vector<uint8_t> push_orig[kPushSlotCount];    // snapshotted linear 192x160 BC3 blocks for lossless Switch restore & Xbox swap
    std::vector<uint8_t> push_ps_ab[4];                // cached PlayStation 3D mash blocks: 0=Circle_up, 1=Circle_down, 2=Cross_up, 3=Cross_down
    std::vector<TrackedTex> tracked;
    bool dumped_small = false;   // XC2_PROMPT_PROBE_DUMP=1: the small textures were written out once
    // The key labels of the bindings, refreshed only when the play layer says they moved (its epoch is a lock-free atomic, so the
    // common frame costs one load and never takes the play layer's lock).
    nxrt::play::PromptKeyLabels key_labels;
    uint64_t key_labels_seen = ~0ull;
    uint32_t scan_countdown = 0;
    int last_style = -1;
    int last_swap_ab = -1;
};

std::atomic<uint64_t> g_main_base{0};
std::atomic<int> g_pad_kind{-1};            // -1 none, 0 other, 1 Xbox, 2 PlayStation, 3 Switch
std::atomic<bool> g_ticked{false};          // true once tick() has run at least once
// The one answer both sides use (pad mapping in xc2_boot.cpp, glyphs here): computed in tick() from the style, the battle stance and
// [prompts] confirm. Write-only otherwise.
std::atomic<bool> g_swap_ab{false};
std::atomic<bool> g_keyboard_style{false};   // true while the effective style is keyboard/mouse (drives the binding context)
std::atomic<int> g_last_device{-1};         // 1 keyboard/mouse, 2 pad, -1 not seen yet (see note_last_device)
// How many cells the last tick actually painted. A repaint is a one-off after a style or binding change; if this ever stays non-zero
// the cache is not holding, and that is what a 9 fps keyboard style looked like (issue: the QTE branch forgot to record its epoch).
uint64_t g_paints = 0;

template <typename T>
bool safe_read(uint64_t addr, T& out) {
    if (addr < 0x10000ull || !nxrt::mem::is_mapped(addr, sizeof(T))) return false;
    std::memcpy(&out, reinterpret_cast<const void*>(addr), sizeof(T));
    return true;
}

// Returns true whenever the lead player has their weapon drawn (BtlObj::isBattleStance(), +0xF00 bit 0, set in
// f_7100029d00 on weapon draw and cleared in f_710002c530 on weapon sheathe). This covers ALL combat edge cases:
// - Distant target drawn with A before landing the first hit: isBattle()==0 yet weapon_drawn==1 -> positional mode
//   is ALREADY active so Arts & RB+South sheathe match the bottom-right HUD immediately.
// - Enemy attacks first while player's weapon is still sheathed, or after sheathing to flee: isBattle()==1 yet
//   weapon_drawn==0 -> field mode stays active (A = Draw Weapon, B = Jump).
// Falls back to GfGameBattle::isBattle() only when the lead player is not currently registered in BtlObjMgr.
bool read_in_battle_stance(bool& out_is_battle, int& out_weapon_drawn) {
    out_is_battle = false;
    out_weapon_drawn = -1;
    const uint64_t mb = g_main_base.load(std::memory_order_relaxed);
    if (!mb) return false;

    // 1. Retail 3.0.1 GfGameBattle singleton: main+0x10708e8 -> +0x148 u8 bit 1 = isBattle() (fallback & diagnostics).
    constexpr uint64_t kBattleSingleton301 = 0x10708e8ull;
    uint64_t btl_ptr = 0;
    uint8_t btl_flags = 0;
    if (safe_read(mb + kBattleSingleton301, btl_ptr) && safe_read(btl_ptr + 0x148ull, btl_flags)) {
        out_is_battle = ((btl_flags >> 1) & 1u) != 0u;
    }

    // 2. Check the lead player's BtlObj::isBattleStance() (+0xF00 bit 0) directly, even when isBattle()==0
    //    (e.g. player drew weapon on a distant target before aggro/first hit). Lookup mirrors f_710007b280.
    constexpr uint64_t kFormationSingleton301 = 0x1070c48ull;  // -> +0x1A8 controlMoverHandle
    constexpr uint64_t kBtlMainSingleton301   = 0x0e96178ull;  // -> +0x10 fallback lead player handle
    constexpr uint64_t kBtlObjMgrSingleton301 = 0x0e99850ull;  // -> +0x67910 count, +0x678B0 idx[], +0x20 + idx*0x11D0

    uint64_t lead_handle = ~0ull;
    uint64_t form = 0;
    if (safe_read(mb + kFormationSingleton301, form)) {
        safe_read(form + 0x1a8ull, lead_handle);
    }
    if (lead_handle == ~0ull || lead_handle == 0ull) {
        uint64_t btl_main = 0;
        if (safe_read(mb + kBtlMainSingleton301, btl_main)) {
            safe_read(btl_main + 0x10ull, lead_handle);
        }
    }
    if (lead_handle == ~0ull || lead_handle == 0ull) return out_is_battle;

    uint64_t mgr = 0;
    uint32_t count = 0;
    if (!safe_read(mb + kBtlObjMgrSingleton301, mgr) || !safe_read(mgr + 0x67910ull, count)) return out_is_battle;
    if (count == 0 || count > 93u) return out_is_battle;
    if (!nxrt::mem::is_mapped(mgr + 0x678b0ull, count)) return out_is_battle;

    uint8_t indices[93];
    std::memcpy(indices, reinterpret_cast<const void*>(mgr + 0x678b0ull), count);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t slot = indices[i];
        if (slot > 92u) continue;
        const uint64_t obj = mgr + 0x20ull + static_cast<uint64_t>(slot) * 0x11d0ull;
        uint64_t h = 0;
        if (!safe_read(obj + 0x118ull, h) || h != lead_handle) continue;
        uint8_t stance = 0;
        if (!safe_read(obj + 0xf00ull, stance)) return out_is_battle;
        out_weapon_drawn = (stance & 1u) ? 1 : 0;
        return out_weapon_drawn != 0;
    }
    return out_is_battle;
}

PromptState& state() {
    static PromptState s;
    return s;
}

void ensure_sigs(PromptState& s) {
    int loaded = 0;
    for (int i = 0; i < kSingleAtlasCount; ++i) {
        if (s.sigs[i].loaded) ++loaded;
    }
    if (s.push_sigs_loaded) ++loaded;
    if (loaded == kSingleAtlasCount + 1 || s.sig_attempts >= 5) return;
    ++s.sig_attempts;
    int ok = 0;
    for (int i = 0; i < kSingleAtlasCount; ++i) {
        if (s.sigs[i].loaded) { ++ok; continue; }
        std::vector<uint8_t> raw;
        if (!xc2::nav::read_archive_file(s.sigs[i].path, raw)) continue;
        if (raw.size() < 0x1000 + s.sigs[i].match_bytes) continue;
        s.sigs[i].prefix.assign(raw.begin() + 0x1000, raw.begin() + 0x1000 + static_cast<ptrdiff_t>(s.sigs[i].match_bytes));
        s.sigs[i].loaded = true;
        ++ok;
    }
    if (!s.push_sigs_loaded) {
        // /menu/image/mnu032_button_push_main.wilay packs 10 192x160 BC3 MIBLs at 0x2000 + idx * 0xd000;
        // indices 2..9 are A_up, A_down, B_up, B_down, X_up, X_down, Y_up, Y_down.
        std::vector<uint8_t> raw;
        constexpr size_t kPushMatchBytes = 16384;
        if (xc2::nav::read_archive_file("/menu/image/mnu032_button_push_main.wilay", raw) &&
            raw.size() >= 0x2000 + 10 * 0xd000) {
            for (int slot = 0; slot < kPushSlotCount; ++slot) {
                const size_t off = 0x2000 + static_cast<size_t>(slot + 2) * 0xd000;
                s.push_prefix[slot].assign(raw.begin() + static_cast<ptrdiff_t>(off),
                                           raw.begin() + static_cast<ptrdiff_t>(off + kPushMatchBytes));
            }
            s.push_sigs_loaded = true;
            ++ok;
        }
    } else {
        ++ok;
    }
    if (ok > 0 || s.sig_attempts >= 5) {
        NXLOG_I(kTag, "indexed %d/%d button prompt atlases from local bf2.ard", ok, kSingleAtlasCount + 1);
    }
}

// Switch face slot (0=A/East, 1=B/South, 2=X/North, 3=Y/West) -> PlayStation symbol.
GlyphKind ps_glyph_for_sw(int sw) {
    switch (sw) {
        case 0:  return kGlyphPsCircle;    // East (Right)
        case 1:  return kGlyphPsCross;     // South (Bottom)
        case 2:  return kGlyphPsTriangle;  // North (Top)
        case 3:  return kGlyphPsSquare;    // West (Left)
        default: return kGlyphPsCircle;
    }
}

// Xbox source glyph index in original Switch atlas for Switch slot `sw`.
// Battle (swap_ab=false): SwA->B(1), SwB->A(0), SwX->Y(3), SwY->X(2).
// Menu/Field (swap_ab=true): SwA->A(0), SwB->B(1), SwX->Y(3), SwY->X(2).
int xbox_src_for_sw(int sw, bool swap_ab) {
    return (swap_ab && sw < 2) ? sw : kXboxFaceSwap[sw];
}

const char* style_name(EffectiveStyle s) {
    switch (s) {
        case kStyleXbox:        return "Xbox";
        case kStylePlayStation: return "PlayStation";
        case kStyleKeyboard:    return "Keyboard";
        default:                return "Switch";
    }
}

// XC2_PROMPT_PROBE=1: paint the cell index into every cell of the two UI atlases, so a screenshot of a prompt that still shows
// the game's own icon says which cell it comes from - and whether it comes from these atlases at all. Diagnostic only.
const bool g_probe = std::getenv("XC2_PROMPT_PROBE") != nullptr;

// Issue #132: the Merc Assault "Special!" pill bakes the Switch X into its white badge disc. Repaint only the glyph inside
// that disc for the other prompt styles: Xbox shows Y, PlayStation the positional triangle, the keyboard layout the key the
// special button is bound to. The rectangle stays inside the disc, so the pill's rounded edge and gradient are untouched.
void render_special_glyph(EffectiveStyle style, const char* label, std::vector<uint8_t>& out) {
    const uint32_t w = kSpecialGlyphW, h = kSpecialGlyphH;
    out.assign(static_cast<size_t>(w) * h * 4, 0);
    const RGBA paper{0.98f, 0.98f, 0.98f, 1.0f};
    const RGBA ink{0.66f, 0.14f, 0.11f, 1.0f};   // the X colour measured in the live texture
    TextStrokes strokes{};
    float tri_r = -1.f;
    if (style == kStylePlayStation) {
        tri_r = 0.62f;
    } else if (style == kStyleXbox) {
        strokes = build_text("Y", 1.50f, 1.70f);
    } else {
        const char* t = (label && *label) ? label : "X";
        strokes = build_text(t, 1.50f, 1.70f);
    }
    // Supersample 8x8 per texel. The badge is only ~25 px across in a 184x40 atlas, and a thin one-pixel stroke breaks up in BC3;
    // an isotropic coordinate system (one unit = half the rect height on BOTH axes) keeps the stroke width honest.
    constexpr int kSuper = 8;
    const float half = 0.5f * static_cast<float>(h);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            float cov = 0.f;
            for (int sy = 0; sy < kSuper; ++sy) {
                for (int sx = 0; sx < kSuper; ++sx) {
                    const float u = (static_cast<float>(x) + (static_cast<float>(sx) + 0.5f) / kSuper - 0.5f * static_cast<float>(w)) / half;
                    const float v = (static_cast<float>(y) + (static_cast<float>(sy) + 0.5f) / kSuper - 0.5f * static_cast<float>(h)) / half;
                    const float d = (tri_r > 0.f) ? sd_ps_triangle(u, v, tri_r, 0.10f) : sd_text(strokes, u, v);
                    cov += std::clamp(0.5f - d * half, 0.f, 1.f);
                }
            }
            cov /= static_cast<float>(kSuper * kSuper);
            uint8_t* q = &out[(static_cast<size_t>(y) * w + x) * 4];
            q[0] = static_cast<uint8_t>(std::clamp((paper.r * (1.f - cov) + ink.r * cov) * 255.f + 0.5f, 0.f, 255.f));
            q[1] = static_cast<uint8_t>(std::clamp((paper.g * (1.f - cov) + ink.g * cov) * 255.f + 0.5f, 0.f, 255.f));
            q[2] = static_cast<uint8_t>(std::clamp((paper.b * (1.f - cov) + ink.b * cov) * 255.f + 0.5f, 0.f, 255.f));
            q[3] = 255;
        }
    }
}

bool apply_to_texture(PromptState& s, TrackedTex& tex, EffectiveStyle style, bool swap_ab, const char (*labels)[16], uint64_t epoch) {
    // The keyboard labels follow the bindings, so they are part of what a tracked texture has to be up to date with; a rebind has to
    // repaint every cell even though the style did not change.
    const bool keyboard = (style == kStyleKeyboard);
    const bool same_epoch = !keyboard || tex.applied_epoch == epoch;
    // The keyboard labels name a key, not a diamond position, so a battle entry/exit A/B swap leaves them untouched: no repaint.
    const bool same_swap = keyboard || tex.applied_swap_ab == swap_ab;
    if (tex.applied_style == style && same_swap && same_epoch) return true;
    const bool ab_only = !keyboard && tex.applied_style == style && tex.applied_swap_ab != swap_ab;

    if (tex.kind == kAtlasSpecial) {
        // The Merc Assault HUD's "Special!" pill (184x40 BC3) has the Switch X baked into its white badge (issue #132).
        // Switch must show the original art; every other style replaces just the glyph inside the disc.
        if (tex.orig_blocks.empty()) return false;
        bool ok = false;
        if (style == kStyleSwitch) {
            const auto& b = tex.orig_blocks[0];
            ok = nxrt::gfx::texture_write_blocks(tex.id, 0, 0, 0, kSpecialTexW, kSpecialTexH, b.data(), b.size());
            if (!ok) return false;
            ++g_paints;
            if (tex.applied_style != style) {
                NXLOG_I(kTag, "restored /menu/image/mnu314_special_base01.wilay (tex %u) -> Switch", tex.id);
            }
        } else {
            std::vector<uint8_t> rgba;
            render_special_glyph(style, keyboard && labels ? labels[2] : nullptr, rgba);
            ok = nxrt::gfx::texture_patch_rgba(tex.id, 0, kSpecialGlyphX, kSpecialGlyphY, kSpecialGlyphW, kSpecialGlyphH,
                                               rgba.data(), kPromptBc7Quality);
            if (!ok) return false;
            ++g_paints;
            NXLOG_I(kTag, "patched /menu/image/mnu314_special_base01.wilay (tex %u) -> %s", tex.id, style_name(style));
        }
        tex.applied_style = style;
        tex.applied_swap_ab = swap_ab;
        tex.applied_epoch = epoch;
        return true;
    }

    if (tex.kind == kAtlasPush) {
        if (tex.push_slot < 0 || tex.push_slot >= kPushSlotCount) return false;
        const int sw = tex.push_slot / 2;
        const bool pressed = (tex.push_slot & 1) != 0;
        if (ab_only && sw >= 2) {
            tex.applied_swap_ab = swap_ab;
            ++g_paints;
            return true;
        }
        // Records the cell as up to date without painting (there is nothing to restore from). Without this a missing snapshot would be
        // retried on every frame, which is exactly how the keyboard style dropped to 9 fps.
        auto mark_current = [&]() {
            tex.applied_style = style;
            tex.applied_swap_ab = swap_ab;
            tex.applied_epoch = epoch;
            return true;
        };
        bool ok = false;
        if (style == kStyleSwitch) {
            const auto& b = s.push_orig[tex.push_slot];
            if (b.empty()) return mark_current();
            ok = nxrt::gfx::texture_write_blocks(tex.id, 0, 0, 0, 192, 160, b.data(), b.size());
        } else if (style == kStyleXbox) {
            const int src_slot = xbox_src_for_sw(sw, swap_ab) * 2 + (pressed ? 1 : 0);
            const auto& b = s.push_orig[src_slot];
            if (b.empty()) return mark_current();
            ok = nxrt::gfx::texture_write_blocks(tex.id, 0, 0, 0, 192, 160, b.data(), b.size());
        } else if (keyboard) {
            const char* label = labels ? labels[sw] : "";
            if (!label || !*label) {
                // Nothing is bound to that button: the game's own icon is the honest answer.
                const auto& b = s.push_orig[tex.push_slot];
                if (b.empty()) return mark_current();
                ok = nxrt::gfx::texture_write_blocks(tex.id, 0, 0, 0, 192, 160, b.data(), b.size());
            } else {
                std::vector<uint8_t> rgba;
                render_qte_push_ps_button(pressed, glyph_for_label(label), label, rgba);
                ok = nxrt::gfx::texture_patch_rgba(tex.id, 0, 0, 0, 192, 160, rgba.data(), kPromptBc7Quality);
            }
        } else {
            const int eff_sw = (swap_ab && sw < 2) ? (1 - sw) : sw;
            if (eff_sw < 2) {
                const int cache_idx = eff_sw * 2 + (pressed ? 1 : 0);
                if (!s.push_ps_ab[cache_idx].empty()) {
                    const auto& b = s.push_ps_ab[cache_idx];
                    ok = nxrt::gfx::texture_write_blocks(tex.id, 0, 0, 0, 192, 160, b.data(), b.size());
                } else {
                    std::vector<uint8_t> rgba;
                    render_qte_push_ps_button(pressed, ps_glyph_for_sw(eff_sw), nullptr, rgba);
                    ok = nxrt::gfx::texture_patch_rgba(tex.id, 0, 0, 0, 192, 160, rgba.data(), kPromptBc7Quality);
                    if (ok) nxrt::gfx::texture_read_blocks(tex.id, 0, 0, 0, 192, 160, &s.push_ps_ab[cache_idx]);
                }
            } else {
                std::vector<uint8_t> rgba;
                render_qte_push_ps_button(pressed, ps_glyph_for_sw(eff_sw), nullptr, rgba);
                ok = nxrt::gfx::texture_patch_rgba(tex.id, 0, 0, 0, 192, 160, rgba.data(), kPromptBc7Quality);
            }
        }
        if (!ok) return false;
        tex.applied_style = style;
        tex.applied_swap_ab = swap_ab;
        tex.applied_epoch = epoch;
        ++g_paints;
        if (!ab_only) {
            NXLOG_I(kTag, "patched /menu/image/mnu032_button_push_main.wilay[%d] (tex %u) -> %s",
                    tex.push_slot + 2, tex.id, style_name(style));
        }
        return true;
    }

    const char* path = s.sigs[tex.kind].path;

    if (tex.kind == kAtlasQte) {
        const auto rects = qte_rects();
        if (tex.orig_blocks.size() != kQteSlotCount) return false;
        std::vector<uint8_t> rgba;
        const int max_sw = ab_only ? 2 : 4;
        for (int sw = 0; sw < max_sw; ++sw) {
            const CellRect& r = rects[sw];
            bool ok = false;
            if (style == kStyleSwitch) {
                const auto& b = tex.orig_blocks[sw];
                ok = nxrt::gfx::texture_write_blocks(tex.id, 0, r.x, r.y, r.w, r.h, b.data(), b.size());
            } else if (style == kStyleXbox) {
                const auto& b = tex.orig_blocks[xbox_src_for_sw(sw, swap_ab)];
                ok = nxrt::gfx::texture_write_blocks(tex.id, 0, r.x, r.y, r.w, r.h, b.data(), b.size());
            } else if (keyboard) {
                const char* label = labels ? labels[sw] : "";
                if (!label || !*label) {
                    const auto& b = tex.orig_blocks[sw];
                    ok = nxrt::gfx::texture_write_blocks(tex.id, 0, r.x, r.y, r.w, r.h, b.data(), b.size());
                } else {
                    render_qte_ps_orb(144, glyph_for_label(label), label, rgba);
                    ok = nxrt::gfx::texture_patch_rgba(tex.id, 0, r.x, r.y, r.w, r.h, rgba.data(), kPromptBc7Quality);
                }
            } else {
                const int eff_sw = (swap_ab && sw < 2) ? (1 - sw) : sw;
                if (eff_sw < 2 && !tex.ps_ab_blocks[eff_sw].empty()) {
                    const auto& b = tex.ps_ab_blocks[eff_sw];
                    ok = nxrt::gfx::texture_write_blocks(tex.id, 0, r.x, r.y, r.w, r.h, b.data(), b.size());
                } else {
                    render_qte_ps_orb(144, ps_glyph_for_sw(eff_sw), nullptr, rgba);
                    ok = nxrt::gfx::texture_patch_rgba(tex.id, 0, r.x, r.y, r.w, r.h, rgba.data(), kPromptBc7Quality);
                    if (ok && eff_sw < 2) nxrt::gfx::texture_read_blocks(tex.id, 0, r.x, r.y, r.w, r.h, &tex.ps_ab_blocks[eff_sw]);
                }
            }
            if (!ok) return false;
        }
        tex.applied_style = style;
        tex.applied_swap_ab = swap_ab;
        tex.applied_epoch = epoch;
        ++g_paints;
        if (!ab_only) NXLOG_I(kTag, "patched %s (tex %u) -> %s", path, tex.id, style_name(style));
        return true;
    }

    // button.wilay (64x64 BC7, glow=true) or font_icon.wilay (48x48 BC3, glow=false).
    const bool glow = (tex.kind == kAtlasButton);
    const uint32_t cell = glow ? 64u : 48u;
    const auto rects = ui_rects(cell);
    if (tex.orig_blocks.size() != kUiTotalSlots) return false;

    if (g_probe) {
        std::vector<uint8_t> rgba;
        char text[8];
        for (int i = 0; i < 32; ++i) {
            const uint32_t cx = static_cast<uint32_t>(i % 8) * cell, cy = static_cast<uint32_t>(i / 8) * cell;
            std::snprintf(text, sizeof text, "%d", i);
            render_ui_badge(cell, false, kGlyphText, 0, text, rgba);
            if (!nxrt::gfx::texture_patch_rgba(tex.id, 0, cx, cy, cell, cell, rgba.data(), kPromptBc7Quality)) return false;
        }
        tex.applied_style = style;
        tex.applied_swap_ab = swap_ab;
        tex.applied_epoch = epoch;
        ++g_paints;
        NXLOG_I(kTag, "probe: painted cell indices into %s (tex %u)", s.sigs[tex.kind].path, tex.id);
        return true;
    }

    std::vector<uint8_t> rgba;
    // 1) Face buttons A(0), B(1), X(2), Y(3). When only battle state flipped, touch ONLY slots 0 & 1 (zero re-encode!).
    const int max_sw = ab_only ? 2 : 4;
    for (int sw = 0; sw < max_sw; ++sw) {
        const CellRect& r = rects[sw];
        bool ok = false;
        if (style == kStyleSwitch) {
            const auto& b = tex.orig_blocks[sw];
            ok = nxrt::gfx::texture_write_blocks(tex.id, 0, r.x, r.y, r.w, r.h, b.data(), b.size());
        } else if (style == kStyleXbox) {
            const auto& b = tex.orig_blocks[xbox_src_for_sw(sw, swap_ab)];
            ok = nxrt::gfx::texture_write_blocks(tex.id, 0, r.x, r.y, r.w, r.h, b.data(), b.size());
        } else if (keyboard) {
            const char* label = labels ? labels[sw] : "";
            if (!label || !*label) {
                const auto& b = tex.orig_blocks[sw];
                ok = nxrt::gfx::texture_write_blocks(tex.id, 0, r.x, r.y, r.w, r.h, b.data(), b.size());
            } else {
                render_ui_badge(cell, glow, glyph_for_label(label), sw, label, rgba);
                ok = nxrt::gfx::texture_patch_rgba(tex.id, 0, r.x, r.y, r.w, r.h, rgba.data(), kPromptBc7Quality);
            }
        } else {
            const int eff_sw = (swap_ab && sw < 2) ? (1 - sw) : sw;
            if (eff_sw < 2 && !tex.ps_ab_blocks[eff_sw].empty()) {
                const auto& b = tex.ps_ab_blocks[eff_sw];
                ok = nxrt::gfx::texture_write_blocks(tex.id, 0, r.x, r.y, r.w, r.h, b.data(), b.size());
            } else {
                render_ui_badge(cell, glow, ps_glyph_for_sw(eff_sw), sw, nullptr, rgba);
                ok = nxrt::gfx::texture_patch_rgba(tex.id, 0, r.x, r.y, r.w, r.h, rgba.data(), kPromptBc7Quality);
                if (ok && eff_sw < 2) nxrt::gfx::texture_read_blocks(tex.id, 0, r.x, r.y, r.w, r.h, &tex.ps_ab_blocks[eff_sw]);
            }
        }
        if (!ok) return false;
    }

    // 2) System & shoulder buttons: Minus(4), Plus(5), L(6), R(7), ZL(8), ZR(9), ZL2(10), ZR2(11).
    if (!ab_only) {
        for (int slot = 4; slot < kUiSlotCount; ++slot) {
            const CellRect& r = rects[slot];
            bool ok = false;
            if (style == kStyleSwitch) {
                const auto& b = tex.orig_blocks[slot];
                ok = nxrt::gfx::texture_write_blocks(tex.id, 0, r.x, r.y, r.w, r.h, b.data(), b.size());
            } else if (keyboard) {
                const char* label = labels ? labels[slot] : "";
                if (!label || !*label) {
                    const auto& b = tex.orig_blocks[slot];
                    ok = nxrt::gfx::texture_write_blocks(tex.id, 0, r.x, r.y, r.w, r.h, b.data(), b.size());
                } else {
                    const bool tall = (slot == 10 || slot == 11);
                    render_ui_badge(cell, glow, glyph_for_label(label), slot, label, rgba);
                    ok = nxrt::gfx::texture_patch_rgba(tex.id, 0, r.x, r.y, r.w, r.h, rgba.data(), kPromptBc7Quality);
                }
            } else {
                const bool xbox = (style == kStyleXbox);
                GlyphKind gk = kGlyphMenu;
                bool tall = (slot == 10 || slot == 11);
                switch (slot) {
                    case 4:  gk = xbox ? kGlyphView : kGlyphCreate; break;
                    case 5:  gk = kGlyphMenu; break;
                    case 6:  gk = xbox ? kGlyphLB : kGlyphL1; break;
                    case 7:  gk = xbox ? kGlyphRB : kGlyphR1; break;
                    case 8:
                    case 10: gk = xbox ? kGlyphLT : kGlyphL2; break;
                    case 9:
                    case 11: gk = xbox ? kGlyphRT : kGlyphR2; break;
                }
                render_ui_badge(cell, glow, gk, slot, nullptr, rgba);
                ok = nxrt::gfx::texture_patch_rgba(tex.id, 0, r.x, r.y, r.w, r.h, rgba.data(), kPromptBc7Quality);
            }
            if (!ok) return false;
        }

        // 3) The axis prompts: the d-pad diamond and the two stick-press icons. A pad's own icons already name the right control, so
        // only the keyboard style replaces them; anything else (or an axis with nothing bound) puts the game's cell back.
        for (int e = 0; e < kExtraSlotCount; ++e) {
            const int slot = kUiSlotCount + e;
            const CellRect& r = rects[slot];
            const char* label = keyboard ? (labels ? labels[kExtraSlots[e].label] : "") : "";
            if (!label || !*label) {
                const auto& b = tex.orig_blocks[slot];
                if (!nxrt::gfx::texture_write_blocks(tex.id, 0, r.x, r.y, r.w, r.h, b.data(), b.size())) return false;
                continue;
            }
            render_ui_badge(cell, glow, glyph_for_label(label), slot, label, rgba);
            if (!nxrt::gfx::texture_patch_rgba(tex.id, 0, r.x, r.y, r.w, r.h, rgba.data(), kPromptBc7Quality)) return false;
        }
    }

    tex.applied_style = style;
    tex.applied_swap_ab = swap_ab;
    tex.applied_epoch = epoch;
    ++g_paints;
    if (!ab_only) NXLOG_I(kTag, "patched %s (tex %u) -> %s", path, tex.id, style_name(style));
    return true;
}


bool snapshot_original(PromptState& s, TrackedTex& tex) {
    if (tex.kind == kAtlasSpecial) {
        tex.orig_blocks.resize(1);
        return nxrt::gfx::texture_read_blocks(tex.id, 0, 0, 0, kSpecialTexW, kSpecialTexH, &tex.orig_blocks[0]);
    }
    if (tex.kind == kAtlasPush) {
        if (tex.push_slot < 0 || tex.push_slot >= kPushSlotCount) return false;
        if (s.push_orig[tex.push_slot].empty()) {
            if (!nxrt::gfx::texture_read_blocks(tex.id, 0, 0, 0, 192, 160, &s.push_orig[tex.push_slot])) return false;
        }
        return true;
    }
    if (tex.kind == kAtlasQte) {
        const auto rects = qte_rects();
        tex.orig_blocks.resize(kQteSlotCount);
        for (int i = 0; i < kQteSlotCount; ++i) {
            if (!nxrt::gfx::texture_read_blocks(tex.id, 0, rects[i].x, rects[i].y, rects[i].w, rects[i].h, &tex.orig_blocks[i]))
                return false;
        }
        return true;
    }
    const uint32_t cell = (tex.kind == kAtlasButton) ? 64u : 48u;
    const auto rects = ui_rects(cell);
    tex.orig_blocks.resize(kUiTotalSlots);
    for (int i = 0; i < kUiTotalSlots; ++i) {
        if (!nxrt::gfx::texture_read_blocks(tex.id, 0, rects[i].x, rects[i].y, rects[i].w, rects[i].h, &tex.orig_blocks[i]))
            return false;
    }
    return true;
}

EffectiveStyle resolve_effective_style(int req_style, int pad_kind, bool label_abxy, int last_device) {
    switch (req_style) {
        case kPromptSwitch:      return kStyleSwitch;
        case kPromptXbox:        return kStyleXbox;
        case kPromptPlayStation: return kStylePlayStation;
        case kPromptKeyboard:    return kStyleKeyboard;
        case kPromptAuto:
        default:
            // Auto follows the device used last, the runtime's rule for the other titles: keys once the keyboard or the mouse was
            // used, the pad's own layout otherwise. Before any input the connected pad decides, which is what this did before.
            if (last_device == 1) return kStyleKeyboard;
            if (pad_kind == 2) return kStylePlayStation;
            if (pad_kind == 3) return label_abxy ? kStyleXbox : kStyleSwitch;
            if (pad_kind == 1 || pad_kind == 0) return kStyleXbox;
            // Legacy [pad] label_abxy = 1 fallback when no explicit prompt style was picked.
            return label_abxy ? kStyleXbox : kStyleSwitch;
    }
}

}  // namespace

void set_main_base(uint64_t main_base) {
    g_main_base.store(main_base, std::memory_order_relaxed);
}

void note_pad_kind(int pad_kind) {
    g_pad_kind.store(pad_kind, std::memory_order_relaxed);
}

void note_last_device(int device) {
    if (device == 1 || device == 2) g_last_device.store(device, std::memory_order_relaxed);
}

bool is_active() {
    return g_ticked.load(std::memory_order_relaxed);
}

bool keyboard_style_active() {
    return g_keyboard_style.load(std::memory_order_relaxed);
}

bool swap_confirm_active() {
    // Computed once per frame in tick() from the style, the battle stance and [prompts] confirm, so the pad mapping in xc2_boot.cpp and
    // the glyphs drawn here can never disagree (issue #146).
    return g_swap_ab.load(std::memory_order_relaxed);
}

void tick() {
    g_ticked.store(true, std::memory_order_relaxed);
    PromptState& s = state();
    ensure_sigs(s);

    const nxrt::play::LivePadConfig pcfg = nxrt::play::live_pad_config();
    const EffectiveStyle style =
        resolve_effective_style(pcfg.prompt_style, g_pad_kind.load(std::memory_order_relaxed), pcfg.label_abxy,
                                g_last_device.load(std::memory_order_relaxed) >= 0 ? g_last_device.load(std::memory_order_relaxed)
                                                                                  : pcfg.last_device);
    // The keyboard labels only change with the bindings: ask the lock-free epoch first, and take the snapshot (which does lock) only
    // when it moved. Fetched before the scan so a texture tracked this frame is painted with the current bindings.
    const uint64_t key_epoch = nxrt::play::live_prompt_key_epoch();
    if (key_epoch != s.key_labels_seen) {
        s.key_labels = nxrt::play::live_prompt_key_labels();
        s.key_labels_seen = s.key_labels.epoch;
    }
    const nxrt::play::PromptKeyLabels& key_labels = s.key_labels;
    bool raw_is_battle = false;
    int weapon_drawn = -1;
    const bool in_battle_stance = read_in_battle_stance(raw_is_battle, weapon_drawn);
    const bool non_switch = (style != kStyleSwitch);
    // [prompts] confirm = east keeps the PlayStation (and Xbox) diamond positional outside battle too: East confirms, South cancels, and
    // the glyphs are left unswapped so Circle sits on A and Cross on B (issue #146). Battle is positional either way.
    const bool confirm_east = (pcfg.prompt_confirm == 1);
    const bool swap_ab = non_switch && !in_battle_stance && !confirm_east;
    g_swap_ab.store(swap_ab, std::memory_order_relaxed);

    // Keyboard/mouse only: pick the binding context from the game's own menu state, so one physical key can mean "select" in a menu and
    // "move" in the field. Gamepad styles leave the context exactly as the play layer had it.
    const bool keyboard = (style == kStyleKeyboard);
    g_keyboard_style.store(keyboard, std::memory_order_relaxed);
    if (keyboard) {
        const bool menu = xc2::party::main_menu_open();
        // nxrt::play::Ctx: Play = 1, Menu = 4 (play_types.h).
        const int want = menu ? 4 : 1;
        if (nxrt::play::external_context() != want) {
            nxrt::play::set_external_context(want);
            NXLOG_I(kTag, "binding context -> %s (keyboard style)", menu ? "menu" : "play");
        }
    }

    const bool style_changed = (static_cast<int>(style) != s.last_style);
    const bool swap_changed = (static_cast<int>(swap_ab) != s.last_swap_ab);
    if (style_changed || swap_changed) {
        s.last_style = static_cast<int>(style);
        s.last_swap_ab = static_cast<int>(swap_ab);
        const char* mode = swap_ab ? "menu/field(A=confirm)"
                                   : (non_switch && !in_battle_stance ? "menu/field(East=confirm)" : "battle/positional");
        NXLOG_I(kTag, "active controller prompts: %s (mode=%s, confirm=%s, battle=%d, weapon=%d, req=%d, pad_kind=%d)",
                style_name(style), mode,
                confirm_east ? "east" : "south",
                raw_is_battle ? 1 : 0, weapon_drawn,
                pcfg.prompt_style, g_pad_kind.load(std::memory_order_relaxed));
    }

    // XC2_PROMPT_PROBE_DUMP=1: once the atlases are live, write every small texture the game has uploaded to work/prompt_probe so the
    // one a still-unreplaced prompt is drawn from can be identified offline.
    static const bool probe_dump = std::getenv("XC2_PROMPT_PROBE_DUMP") != nullptr;
    if (probe_dump && !s.dumped_small && s.tracked.size() >= 2) {
        s.dumped_small = true;
        const int n = nxrt::gfx::texture_dump_small("work/prompt_probe", 160);
        NXLOG_I(kTag, "probe: wrote %d small texture(s) to work/prompt_probe", n);
    }

    // One line the first time the keyboard style shows (and whenever the bindings change), so a session log says which key each
    // badge will carry without a screenshot.
    static uint64_t said_labels_epoch = ~0ull;
    if (style == kStyleKeyboard && (style_changed || said_labels_epoch != key_labels.epoch)) {
        said_labels_epoch = key_labels.epoch;
        NXLOG_I(kTag, "keyboard labels: A=%s B=%s X=%s Y=%s -=%s +=%s L=%s R=%s ZL=%s ZR=%s | stickL=%s stickR=%s dpad=%s",
                key_labels.label[0], key_labels.label[1], key_labels.label[2], key_labels.label[3],
                key_labels.label[4], key_labels.label[5], key_labels.label[6], key_labels.label[7],
                key_labels.label[8], key_labels.label[9],
                key_labels.label[12], key_labels.label[13], key_labels.label[14]);
    }

    // Periodically scan for newly created prompt atlas textures (e.g. QTE atlases loaded on entering battle).
    // Skip scanning entirely when using native Switch prompts and no textures have been patched yet.
    const bool scan_skip_switch = (style == kStyleSwitch && !style_changed && s.tracked.empty() && !probe_dump);
    const bool need_scan = !scan_skip_switch && (style_changed || swap_changed || (s.scan_countdown == 0));
    if (need_scan) {
        const size_t tracked_before = s.tracked.size();
        std::vector<uint32_t> skip;
        skip.reserve(s.tracked.size());
        for (const auto& t : s.tracked) skip.push_back(t.id);

        for (int k = 0; k < kSingleAtlasCount; ++k) {
            if (!s.sigs[k].loaded) continue;
            nxrt::gfx::TexContentMatch m{};
            m.nvn_format = 0;  // match both UNORM and SRGB variants of BC7 / BC3
            m.width = s.sigs[k].width;
            m.height = s.sigs[k].height;
            m.layers = 1;
            m.data = s.sigs[k].prefix.data();
            m.size = s.sigs[k].prefix.size();
            for (uint32_t id : nxrt::gfx::texture_find_by_content(m, &skip)) {
                TrackedTex tex;
                tex.id = id;
                tex.kind = static_cast<AtlasKind>(k);
                if (snapshot_original(s, tex)) {
                    NXLOG_I(kTag, "tracked %s as live texture %u", s.sigs[k].path, id);
                    skip.push_back(id);
                    s.tracked.push_back(std::move(tex));
                }
            }
        }

        if (s.push_sigs_loaded) {
            for (int slot = 0; slot < kPushSlotCount; ++slot) {
                nxrt::gfx::TexContentMatch m{};
                m.nvn_format = 0;
                m.width = 192;
                m.height = 160;
                m.layers = 1;
                m.data = s.push_prefix[slot].data();
                m.size = s.push_prefix[slot].size();
                for (uint32_t id : nxrt::gfx::texture_find_by_content(m, &skip)) {
                    TrackedTex tex;
                    tex.id = id;
                    tex.kind = kAtlasPush;
                    tex.push_slot = slot;
                    if (snapshot_original(s, tex)) {
                        NXLOG_I(kTag, "tracked /menu/image/mnu032_button_push_main.wilay[%d] as live texture %u",
                                slot + 2, id);
                        skip.push_back(id);
                        s.tracked.push_back(std::move(tex));
                    }
                }
            }
        }
        // Once the base UI atlases are tracked and no new texture appeared, back off to ~3 s (180 frames at 60 fps);
        // style_changed / swap_changed still triggers an immediate scan (e.g. entering battle for QTE atlases).
        const bool found_new = (s.tracked.size() > tracked_before);
        s.scan_countdown = (found_new || s.tracked.size() < 2 || style_changed) ? 30u : 180u;
    } else if (!scan_skip_switch && s.scan_countdown > 0) {
        --s.scan_countdown;
    }

    // Apply current style & battle-aware A/B mode to every tracked texture (drop any texture destroyed by the game).
    const uint64_t paints_before = g_paints;
    const auto repaint_start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < s.tracked.size();) {
        if (!apply_to_texture(s, s.tracked[i], style, swap_ab, key_labels.label, key_labels.epoch)) {
            s.tracked.erase(s.tracked.begin() + static_cast<ptrdiff_t>(i));
        } else {
            ++i;
        }
    }
    // A style or binding change repaints every cell once. Say what that cost when it is not free: the keyboard style used to repaint the
    // QTE atlases on every single frame, which read as "9 fps after switching to keyboard" and left no trace in the log.
    const uint64_t painted = g_paints - paints_before;
    if (painted != 0) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - repaint_start).count();
        if (ms >= 2.0 || painted > static_cast<uint64_t>(s.tracked.size())) {
            NXLOG_I(kTag, "repainted %llu cell(s) in %.1f ms (style %s, %zu tracked)",
                    static_cast<unsigned long long>(painted), ms, style_name(style), s.tracked.size());
        }
    }
}

void shutdown() {
    PromptState& s = state();
    s.tracked.clear();
    for (auto& b : s.push_orig) b.clear();
    for (auto& b : s.push_ps_ab) b.clear();
    s.last_style = -1;
    s.last_swap_ab = -1;
    s.scan_countdown = 0;
    g_ticked.store(false, std::memory_order_relaxed);
    g_swap_ab.store(false, std::memory_order_relaxed);
}

}  // namespace xc2::prompts
