// SPDX-License-Identifier: GPL-3.0-or-later
#include "xc2_nav_mesh.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <queue>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "nxrt/log.h"

// Use the repo's vendored MIT miniz (inflate only, zero extra build targets).
#define MINIZ_NO_STDIO
#define MINIZ_NO_ARCHIVE_APIS
#define MINIZ_NO_ARCHIVE_WRITING_APIS
#define MINIZ_NO_ZLIB_COMPATIBLE_NAMES
#define MINIZ_NO_DEFLATE_APIS
#include "../../third_party/miniz/miniz.c"

namespace xc2::nav {
namespace {

constexpr const char* kTag = "nav.mesh";

inline uint16_t rd_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}
inline uint32_t rd_u32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}
inline int32_t rd_i32(const uint8_t* p) {
    int32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint64_t rd_u64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}
inline float rd_f32(const uint8_t* p) {
    float v = 0.f;
    std::memcpy(&v, p, 4);
    return v;
}

bool xbc1_decompress(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out) {
    if (src_len < 0x30 || std::memcmp(src, "xbc1", 4) != 0) return false;
    const uint32_t unc_sz = rd_u32(src + 0x08);
    const uint32_t comp_sz = rd_u32(src + 0x0C);
    if (unc_sz == 0 || unc_sz > 64u * 1024u * 1024u) return false;
    if (0x30ull + comp_sz > src_len) return false;
    out.resize(unc_sz);
    const size_t got = tinfl_decompress_mem_to_mem(
        out.data(), unc_sz, src + 0x30, comp_sz, TINFL_FLAG_PARSE_ZLIB_HEADER);
    if (got == TINFL_DECOMPRESS_MEM_TO_MEM_FAILED || got != unc_sz) {
        out.clear();
        return false;
    }
    return true;
}

// ---- Minimal bf2.arh ('arh1') trie decoder (read-only, cached once per session) ----
struct ArhEntry {
    uint64_t offset = 0;
    uint32_t comp = 0;
    uint32_t unc = 0;
    uint32_t flags = 0;
};

struct ArhIndex {
    bool loaded = false;
    std::filesystem::path ard_path;
    std::unordered_map<std::string, ArhEntry> by_path;  // lower-case normalized path ("/map/ma05a.winvhe")
};

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return s;
}

bool load_arh_index(const std::filesystem::path& romfs_dir, ArhIndex& out) {
    out.loaded = true;
    const auto arh_path = romfs_dir / "bf2.arh";
    out.ard_path = romfs_dir / "bf2.ard";
    std::ifstream f(arh_path, std::ios::binary);
    if (!f) {
        NXLOG_W(kTag, "bf2.arh not found under %s", romfs_dir.string().c_str());
        return false;
    }
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (buf.size() < 0x28 || std::memcmp(buf.data(), "arh1", 4) != 0) return false;

    const uint32_t str_off  = rd_u32(buf.data() + 0x0C);
    const uint32_t str_sz   = rd_u32(buf.data() + 0x10);
    const uint32_t trie_off = rd_u32(buf.data() + 0x14);
    const uint32_t trie_sz  = rd_u32(buf.data() + 0x18);
    const uint32_t ent_off  = rd_u32(buf.data() + 0x1C);
    const uint32_t ent_cnt  = rd_u32(buf.data() + 0x20);
    const uint32_t key      = rd_u32(buf.data() + 0x24);

    if (str_off < 0x28 || str_sz < 4 || trie_off < 0x28 || trie_sz < 8 ||
        str_off + str_sz > buf.size() || trie_off + trie_sz > buf.size() ||
        ent_off + static_cast<uint64_t>(ent_cnt) * 24ull > buf.size()) {
        return false;
    }

    constexpr uint32_t kTrieXor = 0x0C0CACACu;
    auto xor4 = [](std::vector<uint8_t>& d, uint32_t k32) {
        const uint8_t kb[4] = {
            static_cast<uint8_t>(k32 & 0xFF),
            static_cast<uint8_t>((k32 >> 8) & 0xFF),
            static_cast<uint8_t>((k32 >> 16) & 0xFF),
            static_cast<uint8_t>((k32 >> 24) & 0xFF),
        };
        for (size_t i = 0; i < d.size(); ++i) d[i] ^= kb[i & 3];
    };

    std::vector<uint8_t> dec_str(buf.begin() + str_off, buf.begin() + str_off + str_sz);
    std::vector<uint8_t> dec_trie(buf.begin() + trie_off, buf.begin() + trie_off + trie_sz);
    xor4(dec_str, key ^ kTrieXor ^ 0xFFFFFFFFu);
    xor4(dec_trie, key ^ kTrieXor);

    const size_t trie_n = dec_trie.size() / 8;
    auto trie_a = [&](size_t i) -> int32_t { return rd_i32(dec_trie.data() + i * 8); };
    auto trie_b = [&](size_t i) -> int32_t { return rd_i32(dec_trie.data() + i * 8 + 4); };
    const uint8_t* ents = buf.data() + ent_off;

    for (size_t node = 1; node < trie_n; ++node) {
        const int32_t a = trie_a(node);
        const int32_t b = trie_b(node);
        if (b >= 0) continue;
        const int32_t par = -b - 1;
        if (par < 0 || static_cast<size_t>(par) >= trie_n) continue;
        const int32_t pa = trie_a(static_cast<size_t>(par));
        if (pa >= 0) continue;
        const int32_t edge = (-pa - 1) ^ static_cast<int32_t>(node);
        if (edge < 0 || edge >= 256) continue;

        std::string tail;
        uint32_t entry_idx = UINT32_MAX;
        if (a > 0) {
            size_t nul = static_cast<size_t>(a) + 1;
            while (nul < dec_str.size() && dec_str[nul] != 0) ++nul;
            if (nul + 5 > dec_str.size()) continue;
            tail.assign(reinterpret_cast<const char*>(dec_str.data() + a + 1), nul - (static_cast<size_t>(a) + 1));
            entry_idx = rd_u32(dec_str.data() + nul + 1);
        } else if (edge == 0 && a < 0) {
            entry_idx = static_cast<uint32_t>(-a - 1);
        } else {
            continue;
        }
        if (entry_idx >= ent_cnt) continue;

        // Walk parent chain back to root (note: .winvhe / .winvda share prefix ".winv" in trie, so check full path after walking)
        std::string rev;
        size_t cur = node;
        bool ok = true;
        for (int steps = 0; cur > 0; ++steps) {
            if (steps > 512) { ok = false; break; }
            const int32_t cb = trie_b(cur);
            if (cb >= 0) { ok = false; break; }
            const int32_t p = -cb - 1;
            if (p < 0 || static_cast<size_t>(p) >= trie_n) { ok = false; break; }
            const int32_t pa2 = trie_a(static_cast<size_t>(p));
            if (pa2 >= 0) { ok = false; break; }
            const int32_t ch = (-pa2 - 1) ^ static_cast<int32_t>(cur);
            if (ch < 0 || ch >= 256) { ok = false; break; }
            if (ch != 0) rev.push_back(static_cast<char>(ch));
            cur = static_cast<size_t>(p);
        }
        if (!ok) continue;
        std::reverse(rev.begin(), rev.end());
        const std::string full = to_lower_ascii(rev + tail);
        const bool is_nav = (full.find(".winvhe") != std::string::npos || full.find(".winvda") != std::string::npos);
        const bool is_lvb = (full.find("_landmark.lvb") != std::string::npos ||
                             full.find("_npc.lvb") != std::string::npos ||
                             full.find("_climbing.lvb") != std::string::npos ||
                             full.find("_elv.lvb") != std::string::npos);
        const bool is_gmk = (full == "/bdat/common_gmk.bdat");
        const bool is_common_ms = (full == "/bdat/cn/common_ms.bdat" || full == "/bdat/tw/common_ms.bdat" ||
                                   full == "/bdat/gb/common_ms.bdat" || full == "/bdat/us/common_ms.bdat");
        // mnu_face.wilay is the BC7 menu face atlas: the Expansion Pass and Switch 2 Edition blades have no
        // portrait in face.wilay, so the voice cards need it too.
        const bool is_face = (full == "/menu/image/face.wilay" || full == "/menu/image/dlc3_btl_face.wilay" ||
                              full == "/menu/image/btl_face.wilay" || full == "/menu/image/mnu_face.wilay");
        // Core button prompt atlases (menus, battle arts diamond, tutorial inline icons, QTE ring & mash buttons).
        const bool is_prompt = (full == "/menu/image/button.wilay" || full == "/menu/image/font_icon.wilay" ||
                                full == "/menu/image/mnu032_button_icon.wilay" ||
                                full == "/menu/image/mnu032_button_push_main.wilay" ||
                                full == "/menu/image/mnu314_special_base01.wilay");
        if (!is_nav && !is_lvb && !is_gmk && !is_common_ms && !is_face && !is_prompt) continue;

        const uint8_t* ep = ents + static_cast<size_t>(entry_idx) * 24;
        ArhEntry ae;
        ae.offset = rd_u64(ep + 0x00);
        ae.comp   = rd_u32(ep + 0x08);
        ae.unc    = rd_u32(ep + 0x0C);
        ae.flags  = rd_u32(ep + 0x10);
        out.by_path[full] = ae;
    }

    NXLOG_I(kTag, "indexed %zu navmesh archive files from bf2.arh", out.by_path.size());
    return !out.by_path.empty();
}

// ---- Walkable Polygon Graph + Spatial Grid + A* ----
struct PolyNode {
    NavVec3 center;
    uint32_t vert_start = 0;
    uint8_t vert_count = 0;
    bool is_boundary = false;
    uint32_t edge_start = 0;
    uint16_t edge_count = 0;
};

struct PolyEdge {
    uint32_t to = 0;
    float weight = 0.f;
    NavVec3 p0;           // portal edge endpoint 0 (or off-mesh entry)
    NavVec3 p1;           // portal edge endpoint 1 (or off-mesh exit)
    bool is_offmesh = false;
};

struct QuantPt {
    int32_t x, y, z;
    bool operator==(const QuantPt& o) const { return x == o.x && y == o.y && z == o.z; }
    bool operator<(const QuantPt& o) const {
        if (x != o.x) return x < o.x;
        if (y != o.y) return y < o.y;
        return z < o.z;
    }
};

struct EdgeKey {
    QuantPt a, b;
    bool operator==(const EdgeKey& o) const { return a == o.a && b == o.b; }
};

struct EdgeKeyHash {
    size_t operator()(const EdgeKey& k) const noexcept {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](int32_t v) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(v));
            h *= 1099511628211ull;
        };
        mix(k.a.x); mix(k.a.y); mix(k.a.z);
        mix(k.b.x); mix(k.b.y); mix(k.b.z);
        return static_cast<size_t>(h);
    }
};

struct CellKey {
    int32_t cx, cz;
    bool operator==(const CellKey& o) const { return cx == o.cx && cz == o.cz; }
};

struct CellKeyHash {
    size_t operator()(const CellKey& c) const noexcept {
        return static_cast<size_t>(static_cast<uint64_t>(static_cast<uint32_t>(c.cx)) * 73856093ull ^
                                   static_cast<uint64_t>(static_cast<uint32_t>(c.cz)) * 19349663ull);
    }
};

struct MapNavMesh {
    std::string map_res;
    std::vector<PolyNode> polys;
    std::vector<NavVec3> poly_verts;
    std::vector<PolyEdge> edges;
    std::vector<uint32_t> comp_id;    // connected-component root id per polygon
    std::vector<uint32_t> comp_size;  // size of each polygon's connected component
    std::unordered_map<CellKey, std::vector<uint32_t>, CellKeyHash> grid;  // 8m x 8m XZ spatial hash
    static constexpr float kCellSize = 8.0f;

    int32_t find_nearest(NavVec3 p, uint32_t min_comp_size = 16u, uint32_t prefer_comp = UINT32_MAX,
                         float max_xz = 12.0f, float max_y = 5.0f) const {
        if (polys.empty()) return -1;
        const int32_t gx = static_cast<int32_t>(std::floor(p.x / kCellSize));
        const int32_t gz = static_cast<int32_t>(std::floor(p.z / kCellSize));

        auto search_containing = [&](uint32_t req_comp, uint32_t req_min_sz, float lim_y) -> int32_t {
            if (poly_verts.empty()) return -1;
            int32_t best = -1;
            float best_dy = lim_y + 1e-4f;
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dz = -1; dz <= 1; ++dz) {
                    auto it = grid.find({gx + dx, gz + dz});
                    if (it == grid.end()) continue;
                    for (uint32_t pid : it->second) {
                        if (req_comp != UINT32_MAX && !comp_id.empty() && comp_id[pid] != req_comp) continue;
                        if (req_min_sz > 0 && !comp_size.empty() && comp_size[pid] < req_min_sz) continue;
                        const PolyNode& pn = polys[pid];
                        if (pn.vert_count < 3 || std::fabs(pn.center.y - p.y) > lim_y + 2.5f) continue;
                        const NavVec3& v0 = poly_verts[pn.vert_start];
                        for (uint8_t k = 1; k + 1 < pn.vert_count; ++k) {
                            const NavVec3& v1 = poly_verts[pn.vert_start + k];
                            const NavVec3& v2 = poly_verts[pn.vert_start + k + 1];
                            const float d0x = v1.x - v0.x, d0z = v1.z - v0.z;
                            const float d1x = v2.x - v0.x, d1z = v2.z - v0.z;
                            const float denom = d0x * d1z - d1x * d0z;
                            if (std::fabs(denom) < 1e-6f) continue;
                            const float inv = 1.0f / denom;
                            const float px = p.x - v0.x, pz = p.z - v0.z;
                            const float u = (px * d1z - d1x * pz) * inv;
                            const float v = (d0x * pz - px * d0z) * inv;
                            const float w = 1.0f - u - v;
                            if (u >= -0.02f && v >= -0.02f && w >= -0.02f) {
                                const float y = w * v0.y + u * v1.y + v * v2.y;
                                const float dy = std::fabs(y - p.y);
                                if (dy <= lim_y && dy < best_dy) {
                                    best_dy = dy;
                                    best = static_cast<int32_t>(pid);
                                }
                            }
                        }
                    }
                }
            }
            return best;
        };

        auto search_ring = [&](uint32_t req_comp, uint32_t req_min_sz, int max_rad, float lim_xz, float lim_y) -> int32_t {
            int32_t best = -1;
            float best_d2 = lim_xz * lim_xz + (lim_y * 4.0f) * (lim_y * 4.0f);
            const float lim_xz2 = lim_xz * lim_xz;
            for (int rad = 0; rad <= max_rad; ++rad) {
                for (int dx = -rad; dx <= rad; ++dx) {
                    for (int dz = -rad; dz <= rad; ++dz) {
                        if (rad > 0 && std::abs(dx) != rad && std::abs(dz) != rad) continue;
                        auto it = grid.find({gx + dx, gz + dz});
                        if (it == grid.end()) continue;
                        for (uint32_t pid : it->second) {
                            if (req_comp != UINT32_MAX && comp_id[pid] != req_comp) continue;
                            if (req_min_sz > 0 && comp_size[pid] < req_min_sz) continue;
                            const NavVec3& c = polys[pid].center;
                            const float dy_abs = std::fabs(c.y - p.y);
                            if (dy_abs > lim_y) continue;
                            const float ddx = c.x - p.x;
                            const float ddz = c.z - p.z;
                            const float xz2 = ddx * ddx + ddz * ddz;
                            if (xz2 > lim_xz2) continue;
                            const float ddy = (c.y - p.y) * 4.0f;  // strongly prefer matching floor elevation
                            const float d2 = xz2 + ddy * ddy;
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best = static_cast<int32_t>(pid);
                            }
                        }
                    }
                }
                if (best >= 0 && best_d2 < (rad + 1) * (rad + 1) * kCellSize * kCellSize) break;
            }
            return best;
        };

        // 0. Exact point-in-polygon first pass (prevents large ground polygons from losing to closer overhanging branch centers).
        const float contain_y = std::min(max_y, 2.5f);
        if (prefer_comp != UINT32_MAX && !comp_id.empty()) {
            const int32_t hit = search_containing(prefer_comp, 0u, contain_y);
            if (hit >= 0) return hit;
        }
        if (min_comp_size > 1u && !comp_size.empty()) {
            const int32_t hit = search_containing(UINT32_MAX, min_comp_size, contain_y);
            if (hit >= 0) return hit;
        }
        {
            const int32_t hit = search_containing(UINT32_MAX, 0u, contain_y);
            if (hit >= 0) return hit;
        }

        const int max_rad = std::max(1, static_cast<int>(std::ceil(max_xz / kCellSize)) + 1);
        // 1. If a preferred component is given (e.g. player's island), snap to it only within strict same-floor bounds.
        if (prefer_comp != UINT32_MAX && !comp_id.empty()) {
            const float pref_xz = std::min(max_xz, 6.0f);
            const float pref_y  = std::min(max_y, 3.5f);
            const int pref_rad = std::max(1, static_cast<int>(std::ceil(pref_xz / kCellSize)) + 1);
            const int32_t pref = search_ring(prefer_comp, 0u, pref_rad, pref_xz, pref_y);
            if (pref >= 0) return pref;
        }
        // 2. Avoid snapping onto tiny isolated 1..15 poly rocks/ledges when walkable terrain is nearby.
        if (min_comp_size > 1u && !comp_size.empty()) {
            const int32_t main_hit = search_ring(UINT32_MAX, min_comp_size, max_rad, max_xz, max_y);
            if (main_hit >= 0) return main_hit;
        }
        // 3. Standard bounded ring search (never snap across walls/floors or unbounded distances).
        return search_ring(UINT32_MAX, 0u, max_rad, max_xz, max_y);
    }

    // Query exact NavMesh triangle surface elevation Y at (x, z) closest to ref_y.
    bool sample_ground_y(float x, float z, float ref_y, float& out_y) const {
        if (polys.empty() || poly_verts.empty()) return false;
        const int32_t gx = static_cast<int32_t>(std::floor(x / kCellSize));
        const int32_t gz = static_cast<int32_t>(std::floor(z / kCellSize));

        bool hit = false;
        float best_dy = 1e30f;
        float best_y = ref_y;

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dz = -1; dz <= 1; ++dz) {
                auto it = grid.find({gx + dx, gz + dz});
                if (it == grid.end()) continue;
                for (uint32_t pid : it->second) {
                    const PolyNode& pn = polys[pid];
                    if (std::fabs(pn.center.y - ref_y) > 2.5f) continue;
                    if (pn.vert_count < 3) continue;
                    const NavVec3& v0 = poly_verts[pn.vert_start];
                    for (uint8_t k = 1; k + 1 < pn.vert_count; ++k) {
                        const NavVec3& v1 = poly_verts[pn.vert_start + k];
                        const NavVec3& v2 = poly_verts[pn.vert_start + k + 1];
                        const float d0x = v1.x - v0.x, d0z = v1.z - v0.z;
                        const float d1x = v2.x - v0.x, d1z = v2.z - v0.z;
                        const float denom = d0x * d1z - d1x * d0z;
                        if (std::fabs(denom) < 1e-6f) continue;
                        const float inv = 1.0f / denom;
                        const float px = x - v0.x, pz = z - v0.z;
                        const float u = (px * d1z - d1x * pz) * inv;
                        const float v = (d0x * pz - px * d0z) * inv;
                        const float w = 1.0f - u - v;
                        if (u >= -0.02f && v >= -0.02f && w >= -0.02f) {
                            const float y = w * v0.y + u * v1.y + v * v2.y;
                            const float dy = std::fabs(y - ref_y);
                            if (dy < best_dy) {
                                best_dy = dy;
                                best_y = y;
                                hit = true;
                            }
                        }
                    }
                }
            }
        }
        if (hit) {
            out_y = best_y;
            return true;
        }

        // Thin seam fallback: closest polygon center within 4.0m XZ and 4.5m Y.
        float best_d2 = 16.0f + (4.5f * 2.2f) * (4.5f * 2.2f);
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dz = -1; dz <= 1; ++dz) {
                auto it = grid.find({gx + dx, gz + dz});
                if (it == grid.end()) continue;
                for (uint32_t pid : it->second) {
                    const NavVec3& c = polys[pid].center;
                    const float dy_abs = std::fabs(c.y - ref_y);
                    if (dy_abs > 2.5f) continue;
                    const float ddx = c.x - x, ddz = c.z - z;
                    const float xz2 = ddx * ddx + ddz * ddz;
                    if (xz2 > 16.0f) continue;
                    const float d2 = xz2 + (dy_abs * 2.2f) * (dy_abs * 2.2f);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_y = c.y;
                        hit = true;
                    }
                }
            }
        }
        if (hit) out_y = best_y;
        return hit;
    }

    // Query NavMesh surface elevation restricted to candidate corridor polygons (prevents snapping to upper floors/roofs).
    bool sample_ground_y_in_polys(float x, float z, float ref_y, const std::vector<uint32_t>& cand_polys,
                                  float max_dy, float& out_y) const {
        if (cand_polys.empty() || polys.empty() || poly_verts.empty()) return false;
        bool hit = false;
        float best_dy = max_dy + 1e-4f;
        float best_y = ref_y;

        for (uint32_t pid : cand_polys) {
            if (pid >= polys.size()) continue;
            const PolyNode& pn = polys[pid];
            if (std::fabs(pn.center.y - ref_y) > max_dy + 1.5f) continue;
            if (pn.vert_count < 3) continue;
            const NavVec3& v0 = poly_verts[pn.vert_start];
            for (uint8_t k = 1; k + 1 < pn.vert_count; ++k) {
                const NavVec3& v1 = poly_verts[pn.vert_start + k];
                const NavVec3& v2 = poly_verts[pn.vert_start + k + 1];
                const float d0x = v1.x - v0.x, d0z = v1.z - v0.z;
                const float d1x = v2.x - v0.x, d1z = v2.z - v0.z;
                const float denom = d0x * d1z - d1x * d0z;
                if (std::fabs(denom) < 1e-6f) continue;
                const float inv = 1.0f / denom;
                const float px = x - v0.x, pz = z - v0.z;
                const float u = (px * d1z - d1x * pz) * inv;
                const float v = (d0x * pz - px * d0z) * inv;
                const float w = 1.0f - u - v;
                if (u >= -0.04f && v >= -0.04f && w >= -0.04f) {
                    const float y = w * v0.y + u * v1.y + v * v2.y;
                    const float dy = std::fabs(y - ref_y);
                    if (dy <= max_dy && dy < best_dy) {
                        best_dy = dy;
                        best_y = y;
                        hit = true;
                    }
                }
            }
        }
        if (hit) {
            out_y = best_y;
            return true;
        }

        // Corridor seam fallback within 3.0 m XZ and max_dy Y.
        float best_d2 = 9.0f + (max_dy * 2.2f) * (max_dy * 2.2f);
        for (uint32_t pid : cand_polys) {
            if (pid >= polys.size()) continue;
            const NavVec3& c = polys[pid].center;
            const float dy_abs = std::fabs(c.y - ref_y);
            if (dy_abs > max_dy) continue;
            const float ddx = c.x - x, ddz = c.z - z;
            const float xz2 = ddx * ddx + ddz * ddz;
            if (xz2 > 9.0f) continue;
            const float d2 = xz2 + (dy_abs * 2.2f) * (dy_abs * 2.2f);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_y = c.y;
                hit = true;
            }
        }
        if (hit) out_y = best_y;
        return hit;
    }
};

inline QuantPt quantize_pt(NavVec3 v) {
    return {
        static_cast<int32_t>(std::lround(v.x * 4.0f)),
        static_cast<int32_t>(std::lround(v.y * 4.0f)),
        static_cast<int32_t>(std::lround(v.z * 4.0f)),
    };
}

bool build_map_navmesh(const ArhIndex& arh, const std::string& map_res, MapNavMesh& out) {
    const auto t0 = std::chrono::steady_clock::now();
    out = MapNavMesh{};
    out.map_res = map_res;

    const std::string res_lo = to_lower_ascii(map_res);
    const std::string he_key = "/map/" + res_lo + ".winvhe";
    const std::string da_key = "/map/" + res_lo + ".winvda";
    auto it_he = arh.by_path.find(he_key);
    auto it_da = arh.by_path.find(da_key);
    if (it_he == arh.by_path.end() || it_da == arh.by_path.end()) {
        NXLOG_I(kTag, "no navmesh archive entry for %s", map_res.c_str());
        return false;
    }

    std::ifstream ard(arh.ard_path, std::ios::binary);
    if (!ard) return false;

    // 1. Read & decompress .winvhe
    std::vector<uint8_t> he_raw;
    {
        const ArhEntry& e = it_he->second;
        const size_t read_sz = (e.flags == 2) ? (0x30u + e.comp) : (e.comp ? e.comp : e.unc);
        std::vector<uint8_t> tmp(read_sz);
        ard.seekg(static_cast<std::streamoff>(e.offset), std::ios::beg);
        if (!ard.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(read_sz))) return false;
        if (e.flags == 2) {
            if (!xbc1_decompress(tmp.data(), tmp.size(), he_raw)) return false;
        } else {
            he_raw = std::move(tmp);
        }
    }
    if (he_raw.size() < 0x40 || std::memcmp(he_raw.data(), "NVMS", 4) != 0) return false;

    const uint32_t tile_tbl_off = rd_u32(he_raw.data() + 0x08);
    const uint32_t tile_cnt     = rd_u32(he_raw.data() + 0x0C);
    if (tile_tbl_off + static_cast<uint64_t>(tile_cnt) * 16ull > he_raw.size()) return false;

    // 2. Decompress all NVPT tiles from .winvda and collect polygons + quantized shared edges
    struct EdgeRef {
        uint32_t poly_id;
        NavVec3 p0;
        NavVec3 p1;
        NavVec3 mid;
    };
    std::unordered_map<EdgeKey, std::vector<EdgeRef>, EdgeKeyHash> edge_map;
    edge_map.reserve(131072);
    out.polys.reserve(32768);

    const uint64_t da_base = it_da->second.offset;
    uint32_t tiles_ok = 0;
    std::vector<uint8_t> comp_buf;
    std::vector<uint8_t> tile_raw;
    std::vector<NavVec3> verts;

    for (uint32_t ti = 0; ti < tile_cnt; ++ti) {
        const uint8_t* te = he_raw.data() + tile_tbl_off + static_cast<size_t>(ti) * 16;
        const uint32_t off_da = rd_u32(te + 0x04);
        const uint32_t unc_sz = rd_u32(te + 0x08);
        if (off_da == 0 || unc_sz == 0) continue;

        uint8_t thdr[0x30];
        ard.seekg(static_cast<std::streamoff>(da_base + off_da), std::ios::beg);
        if (!ard.read(reinterpret_cast<char*>(thdr), 0x30)) continue;
        if (std::memcmp(thdr, "xbc1", 4) != 0) continue;
        const uint32_t t_comp = rd_u32(thdr + 0x0C);
        if (t_comp == 0 || t_comp > 16u * 1024u * 1024u) continue;
        comp_buf.resize(0x30u + t_comp);
        std::memcpy(comp_buf.data(), thdr, 0x30);
        if (!ard.read(reinterpret_cast<char*>(comp_buf.data() + 0x30), t_comp)) continue;
        if (!xbc1_decompress(comp_buf.data(), comp_buf.size(), tile_raw)) continue;
        if (tile_raw.size() < 0x70 || std::memcmp(tile_raw.data(), "NVPT", 4) != 0) continue;
        ++tiles_ok;

        const uint32_t poly_off = rd_u32(tile_raw.data() + 0x28);
        const uint32_t poly_cnt = rd_u32(tile_raw.data() + 0x2C);
        const uint32_t vert_off = rd_u32(tile_raw.data() + 0x30);
        const uint32_t vert_cnt = rd_u32(tile_raw.data() + 0x34);
        const float ox = rd_f32(tile_raw.data() + 0x5C);
        const float oy = rd_f32(tile_raw.data() + 0x60);
        const float oz = rd_f32(tile_raw.data() + 0x64);
        const float sc = rd_f32(tile_raw.data() + 0x68);
        if (vert_off + static_cast<uint64_t>(vert_cnt) * 6ull > tile_raw.size()) continue;
        if (poly_off + static_cast<uint64_t>(poly_cnt) * 8ull > tile_raw.size()) continue;

        verts.resize(vert_cnt);
        for (uint32_t vi = 0; vi < vert_cnt; ++vi) {
            const uint8_t* vp = tile_raw.data() + vert_off + static_cast<size_t>(vi) * 6;
            verts[vi] = {ox + rd_u16(vp) * sc, oy + rd_u16(vp + 2) * sc, oz + rd_u16(vp + 4) * sc};
        }

        for (uint32_t pi = 0; pi < poly_cnt; ++pi) {
            const uint8_t* pd = tile_raw.data() + poly_off + static_cast<size_t>(pi) * 8;
            const uint8_t vc = pd[0];
            const uint32_t idx_off = rd_u32(pd + 4);
            if (vc < 3 || vc > 32 || idx_off + static_cast<uint64_t>(vc) * 2ull > tile_raw.size()) continue;

            NavVec3 pts[32];
            uint32_t npts = 0;
            float sx = 0.f, sy = 0.f, sz = 0.f;
            for (uint8_t k = 0; k < vc; ++k) {
                const uint16_t vi = rd_u16(tile_raw.data() + idx_off + static_cast<size_t>(k) * 2);
                if (vi >= vert_cnt) { npts = 0; break; }
                pts[npts++] = verts[vi];
                sx += verts[vi].x;
                sy += verts[vi].y;
                sz += verts[vi].z;
            }
            if (npts < 3) continue;

            const uint32_t pid = static_cast<uint32_t>(out.polys.size());
            const float inv = 1.0f / static_cast<float>(npts);
            PolyNode node;
            node.center = {sx * inv, sy * inv, sz * inv};
            node.vert_start = static_cast<uint32_t>(out.poly_verts.size());
            node.vert_count = static_cast<uint8_t>(npts);
            for (uint32_t k = 0; k < npts; ++k) out.poly_verts.push_back(pts[k]);
            out.polys.push_back(node);

            const int32_t gx = static_cast<int32_t>(std::floor(node.center.x / MapNavMesh::kCellSize));
            const int32_t gz = static_cast<int32_t>(std::floor(node.center.z / MapNavMesh::kCellSize));
            out.grid[{gx, gz}].push_back(pid);

            for (uint32_t k = 0; k < npts; ++k) {
                const NavVec3& p0 = pts[k];
                const NavVec3& p1 = pts[(k + 1) % npts];
                QuantPt qa = quantize_pt(p0);
                QuantPt qb = quantize_pt(p1);
                if (qa == qb) continue;
                EdgeKey ek = (qa < qb) ? EdgeKey{qa, qb} : EdgeKey{qb, qa};
                NavVec3 mid{(p0.x + p1.x) * 0.5f, (p0.y + p1.y) * 0.5f, (p0.z + p1.z) * 0.5f};
                edge_map[ek].push_back({pid, p0, p1, mid});
            }
        }
    }

    // 3. Build adjacency list + Union-Find components + boundary-edge proximity stitching across small tile/bridge seams
    const size_t N = out.polys.size();
    std::vector<uint32_t> uf(N);
    for (size_t i = 0; i < N; ++i) uf[i] = static_cast<uint32_t>(i);
    auto uf_find = [&](uint32_t x) -> uint32_t {
        while (uf[x] != x) {
            uf[x] = uf[uf[x]];
            x = uf[x];
        }
        return x;
    };
    auto uf_union = [&](uint32_t a, uint32_t b) {
        const uint32_t ra = uf_find(a);
        const uint32_t rb = uf_find(b);
        if (ra != rb) uf[ra] = rb;
    };

    std::vector<std::vector<PolyEdge>> adj(N);
    std::vector<uint16_t> open_edge_cnt(N, 0);
    size_t shared_edges = 0;
    struct OpenEdge {
        uint32_t pid;
        NavVec3 mid;
    };
    std::unordered_map<CellKey, std::vector<OpenEdge>, CellKeyHash> open_grid;
    constexpr float kStitchCell = 1.5f;

    for (const auto& kv : edge_map) {
        const auto& refs = kv.second;
        if (refs.size() == 1) {
            ++open_edge_cnt[refs[0].poly_id];
            const NavVec3& m = refs[0].mid;
            const int32_t gx = static_cast<int32_t>(std::floor(m.x / kStitchCell));
            const int32_t gz = static_cast<int32_t>(std::floor(m.z / kStitchCell));
            open_grid[{gx, gz}].push_back({refs[0].poly_id, m});
            continue;
        }
        if (refs.size() < 2 || refs.size() > 6) continue;
        ++shared_edges;
        for (size_t i = 0; i < refs.size(); ++i) {
            for (size_t j = i + 1; j < refs.size(); ++j) {
                const uint32_t a = refs[i].poly_id;
                const uint32_t b = refs[j].poly_id;
                if (a == b) continue;
                const NavVec3& ca = out.polys[a].center;
                const NavVec3& cb = out.polys[b].center;
                const float w = std::sqrt((ca.x - cb.x) * (ca.x - cb.x) +
                                          (ca.y - cb.y) * (ca.y - cb.y) +
                                          (ca.z - cb.z) * (ca.z - cb.z));
                adj[a].push_back({b, w, refs[i].p0, refs[i].p1, false});
                adj[b].push_back({a, w, refs[i].p0, refs[i].p1, false});
                uf_union(a, b);
            }
        }
    }

    // Stitch open boundary edges from distinct components within 1.1m XZ and 1.2m Y (tile seams / low steps only;
    // tight thresholds prevent bridging across thin walls, closed doors, or ledges).
    size_t stitched_edges = 0;
    constexpr float kMaxStitchXZ2 = 1.1f * 1.1f;
    constexpr float kMaxStitchY   = 1.2f;
    for (const auto& kv : open_grid) {
        const CellKey ck = kv.first;
        const auto& cell_edges = kv.second;
        for (int dx = 0; dx <= 1; ++dx) {
            for (int dz = (dx == 0 ? 0 : -1); dz <= 1; ++dz) {
                auto nit = (dx == 0 && dz == 0) ? open_grid.find(ck) : open_grid.find({ck.cx + dx, ck.cz + dz});
                if (nit == open_grid.end()) continue;
                const auto& nbr_edges = nit->second;
                for (const auto& ea : cell_edges) {
                    const uint32_t ra = uf_find(ea.pid);
                    for (const auto& eb : nbr_edges) {
                        if (ea.pid == eb.pid) continue;
                        if (uf_find(eb.pid) == ra) continue;
                        const float ddy = std::fabs(ea.mid.y - eb.mid.y);
                        if (ddy > kMaxStitchY) continue;
                        const float ddx = ea.mid.x - eb.mid.x;
                        const float ddz = ea.mid.z - eb.mid.z;
                        if (ddx * ddx + ddz * ddz > kMaxStitchXZ2) continue;
                        const NavVec3& ca = out.polys[ea.pid].center;
                        const NavVec3& cb = out.polys[eb.pid].center;
                        const float w = std::sqrt((ca.x - cb.x) * (ca.x - cb.x) +
                                                  (ca.y - cb.y) * (ca.y - cb.y) +
                                                  (ca.z - cb.z) * (ca.z - cb.z)) + 2.0f;
                        const NavVec3 portal{(ea.mid.x + eb.mid.x) * 0.5f,
                                             (ea.mid.y + eb.mid.y) * 0.5f,
                                             (ea.mid.z + eb.mid.z) * 0.5f};
                        adj[ea.pid].push_back({eb.pid, w, portal, portal, false});
                        adj[eb.pid].push_back({ea.pid, w, portal, portal, false});
                        if (open_edge_cnt[ea.pid] > 0) --open_edge_cnt[ea.pid];
                        if (open_edge_cnt[eb.pid] > 0) --open_edge_cnt[eb.pid];
                        uf_union(ea.pid, eb.pid);
                        ++stitched_edges;
                        break;  // one bridge per open edge is enough to merge components cleanly
                    }
                }
            }
        }
    }
    for (size_t i = 0; i < N; ++i) {
        out.polys[i].is_boundary = (open_edge_cnt[i] > 0);
    }

    // 3b. Inject vertical Off-Mesh Links from _climbing.lvb (ladders/vines) and _elv.lvb (elevators).
    size_t offmesh_links = 0;
    {
        auto read_lvb_raw = [&](const std::string& lvb_key, std::vector<uint8_t>& raw_out) -> bool {
            raw_out.clear();
            auto it = arh.by_path.find(lvb_key);
            if (it == arh.by_path.end()) return false;
            const ArhEntry& e = it->second;
            const size_t read_sz = (e.flags == 2) ? (0x30u + e.comp) : (e.comp ? e.comp : e.unc);
            if (read_sz == 0 || read_sz > 16u * 1024u * 1024u) return false;
            std::vector<uint8_t> tmp(read_sz);
            ard.clear();
            ard.seekg(static_cast<std::streamoff>(e.offset), std::ios::beg);
            if (!ard.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(read_sz))) return false;
            if (e.flags == 2 && tmp.size() >= 0x30 && std::memcmp(tmp.data(), "xbc1", 4) == 0) {
                if (!xbc1_decompress(tmp.data(), tmp.size(), raw_out)) return false;
            } else {
                raw_out = std::move(tmp);
            }
            return raw_out.size() >= 0x40 && std::memcmp(raw_out.data(), "LVLB", 4) == 0;
        };

        auto add_offmesh_link = [&](const NavVec3& a, const NavVec3& b, float cost_scale, float base_cost, float snap_xz) {
            const int32_t pa_i = out.find_nearest(a, 1u, UINT32_MAX, snap_xz, 4.5f);
            const int32_t pb_i = out.find_nearest(b, 1u, UINT32_MAX, snap_xz, 4.5f);
            if (pa_i < 0 || pb_i < 0 || pa_i == pb_i) return;
            const uint32_t pa = static_cast<uint32_t>(pa_i);
            const uint32_t pb = static_cast<uint32_t>(pb_i);
            const float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
            const float w = std::sqrt(dx * dx + dy * dy + dz * dz) * cost_scale + base_cost;
            adj[pa].push_back({pb, w, a, b, true});
            adj[pb].push_back({pa, w, b, a, true});
            uf_union(pa, pb);
            ++offmesh_links;
        };

        std::vector<uint8_t> lvb_raw;
        if (read_lvb_raw("/gmk/" + res_lo + "_climbing.lvb", lvb_raw)) {
            std::vector<NavVec3> xfrm;
            size_t pos = 0x20;
            while (pos + 0x20 <= lvb_raw.size()) {
                const uint32_t csz = rd_u32(lvb_raw.data() + pos + 4);
                const uint32_t cnt = rd_u32(lvb_raw.data() + pos + 12);
                if (csz < 0x20 || pos + csz > lvb_raw.size()) break;
                if (std::memcmp(lvb_raw.data() + pos, "XFRM", 4) == 0) {
                    const size_t data_off = pos + 0x20;
                    for (uint32_t i = 0; i < cnt && data_off + static_cast<size_t>(i + 1) * 0x40 <= pos + csz; ++i) {
                        const uint8_t* ep = lvb_raw.data() + data_off + static_cast<size_t>(i) * 0x40;
                        xfrm.push_back({rd_f32(ep + 0x00), rd_f32(ep + 0x04), rd_f32(ep + 0x08)});
                    }
                    break;
                }
                pos += csz;
            }
            for (size_t i = 0; i + 1 < xfrm.size(); i += 2) {
                const NavVec3& a = xfrm[i];
                const NavVec3& b = xfrm[i + 1];
                const float dx = a.x - b.x, dz = a.z - b.z;
                if (dx * dx + dz * dz <= 16.0f * 16.0f && std::fabs(a.y - b.y) >= 1.5f) {
                    add_offmesh_link(a, b, 1.35f, 4.0f, 6.0f);
                }
            }
        }

        if (read_lvb_raw("/gmk/" + res_lo + "_elv.lvb", lvb_raw)) {
            std::vector<NavVec3> xfrm;
            std::vector<std::pair<uint16_t, uint16_t>> elvt_ranges;
            size_t pos = 0x20;
            while (pos + 0x20 <= lvb_raw.size()) {
                const uint32_t csz = rd_u32(lvb_raw.data() + pos + 4);
                const uint32_t cnt = rd_u32(lvb_raw.data() + pos + 12);
                if (csz < 0x20 || pos + csz > lvb_raw.size()) break;
                if (std::memcmp(lvb_raw.data() + pos, "XFRM", 4) == 0) {
                    const size_t data_off = pos + 0x20;
                    for (uint32_t i = 0; i < cnt && data_off + static_cast<size_t>(i + 1) * 0x40 <= pos + csz; ++i) {
                        const uint8_t* ep = lvb_raw.data() + data_off + static_cast<size_t>(i) * 0x40;
                        xfrm.push_back({rd_f32(ep + 0x00), rd_f32(ep + 0x04), rd_f32(ep + 0x08)});
                    }
                } else if (std::memcmp(lvb_raw.data() + pos, "ELVT", 4) == 0) {
                    const size_t data_off = pos + 0x20;
                    for (uint32_t i = 0; i < cnt && data_off + static_cast<size_t>(i + 1) * 4 <= pos + csz; ++i) {
                        const uint8_t* ep = lvb_raw.data() + data_off + static_cast<size_t>(i) * 4;
                        elvt_ranges.emplace_back(rd_u16(ep), rd_u16(ep + 2));
                    }
                }
                pos += csz;
            }
            const size_t elvt_cnt = elvt_ranges.size();
            for (const auto& rng : elvt_ranges) {
                const uint16_t lo = rng.first;
                const uint16_t hi = rng.second;
                if (hi <= lo) continue;
                for (uint16_t a_i = lo; a_i < hi; ++a_i) {
                    const size_t xa = elvt_cnt + static_cast<size_t>(a_i);
                    if (xa >= xfrm.size()) break;
                    for (uint16_t b_i = static_cast<uint16_t>(a_i + 1u); b_i < hi; ++b_i) {
                        const size_t xb = elvt_cnt + static_cast<size_t>(b_i);
                        if (xb >= xfrm.size()) break;
                        if (std::fabs(xfrm[xa].y - xfrm[xb].y) >= 2.0f) {
                            add_offmesh_link(xfrm[xa], xfrm[xb], 1.25f, 6.0f, 8.0f);
                        }
                    }
                }
            }
        }
    }

    // Finalize connected-component IDs & sizes so find_nearest() avoids tiny isolated decorative rocks/ledges.
    out.comp_id.resize(N);
    std::vector<uint32_t> root_cnt(N, 0u);
    for (size_t i = 0; i < N; ++i) {
        const uint32_t r = uf_find(static_cast<uint32_t>(i));
        out.comp_id[i] = r;
        ++root_cnt[r];
    }
    out.comp_size.resize(N);
    size_t num_comps = 0;
    for (size_t i = 0; i < N; ++i) {
        if (root_cnt[i] > 0) ++num_comps;
        out.comp_size[i] = root_cnt[out.comp_id[i]];
    }

    out.edges.reserve((shared_edges + stitched_edges + offmesh_links) * 2);
    for (size_t i = 0; i < N; ++i) {
        out.polys[i].edge_start = static_cast<uint32_t>(out.edges.size());
        out.polys[i].edge_count = static_cast<uint16_t>(std::min<size_t>(adj[i].size(), 65535u));
        for (size_t k = 0; k < out.polys[i].edge_count; ++k) {
            out.edges.push_back(adj[i][k]);
        }
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    NXLOG_I(kTag, "loaded %s: %u tiles, %zu polys, %zu shared + %zu stitched + %zu offmesh (%zu comps) in %.1f ms",
            map_res.c_str(), tiles_ok, N, shared_edges, stitched_edges, offmesh_links, num_comps, ms);
    return !out.polys.empty();
}

inline bool vequal_xz(const NavVec3& a, const NavVec3& b) {
    const float dx = a.x - b.x;
    const float dz = a.z - b.z;
    return (dx * dx + dz * dz) < (1e-4f * 1e-4f);
}

// 2D XZ triangle signed area * 2: positive when (a -> b -> c) turns toward +right under left<->right orientation.
inline float triarea2_xz(const NavVec3& a, const NavVec3& b, const NavVec3& c) {
    const float ax = b.x - a.x;
    const float az = b.z - a.z;
    const float bx = c.x - a.x;
    const float bz = c.z - a.z;
    return bx * az - ax * bz;
}

// Simple Stupid Funnel Algorithm (SSFA) on XZ portals, keeping each corner's exact portal elevation Y
// so the resulting polyline stays strictly inside walkable polygons without cutting into walls.
void funnel_segment(const NavVec3& start, const NavVec3& end,
                    const std::vector<std::pair<NavVec3, NavVec3>>& portals,
                    std::vector<NavVec3>& out_corners) {
    if (out_corners.empty() || !vequal_xz(out_corners.back(), start)) {
        out_corners.push_back(start);
    }
    if (portals.empty()) {
        if (!vequal_xz(out_corners.back(), end)) out_corners.push_back(end);
        return;
    }

    std::vector<std::pair<NavVec3, NavVec3>> full_portals;
    full_portals.reserve(portals.size() + 1);
    for (const auto& pr : portals) full_portals.push_back(pr);
    full_portals.emplace_back(end, end);

    NavVec3 portalApex = start;
    NavVec3 portalLeft = start;
    NavVec3 portalRight = start;
    size_t apexIndex = 0;
    size_t leftIndex = 0;
    size_t rightIndex = 0;

    const size_t max_iters = full_portals.size() * 4u + 16u;
    size_t iters = 0;
    for (size_t i = 0; i < full_portals.size() && iters < max_iters; ++i, ++iters) {
        const NavVec3& left = full_portals[i].first;
        const NavVec3& right = full_portals[i].second;

        // Update right vertex.
        if (triarea2_xz(portalApex, portalRight, right) <= 0.0f) {
            if (vequal_xz(portalApex, portalRight) || vequal_xz(portalApex, portalLeft) ||
                triarea2_xz(portalApex, portalLeft, right) > 0.0f) {
                portalRight = right;
                rightIndex = i + 1;
            } else {
                if (!vequal_xz(out_corners.back(), portalLeft)) {
                    out_corners.push_back(portalLeft);
                }
                portalApex = portalLeft;
                apexIndex = leftIndex;
                portalLeft = portalApex;
                portalRight = portalApex;
                leftIndex = apexIndex;
                rightIndex = apexIndex;
                i = apexIndex - 1;  // loop ++i advances to apexIndex
                continue;
            }
        }

        // Update left vertex.
        if (triarea2_xz(portalApex, portalLeft, left) >= 0.0f) {
            if (vequal_xz(portalApex, portalLeft) || vequal_xz(portalApex, portalRight) ||
                triarea2_xz(portalApex, portalRight, left) < 0.0f) {
                portalLeft = left;
                leftIndex = i + 1;
            } else {
                if (!vequal_xz(out_corners.back(), portalRight)) {
                    out_corners.push_back(portalRight);
                }
                portalApex = portalRight;
                apexIndex = rightIndex;
                portalLeft = portalApex;
                portalRight = portalApex;
                leftIndex = apexIndex;
                rightIndex = apexIndex;
                i = apexIndex - 1;  // loop ++i advances to apexIndex
                continue;
            }
        }
    }

    if (!vequal_xz(out_corners.back(), end)) {
        out_corners.push_back(end);
    }
}

void fillet_corners(const std::vector<NavVec3>& corners, std::vector<NavVec3>& out) {
    out.clear();
    std::vector<NavVec3> clean;
    clean.reserve(corners.size());
    for (const auto& c : corners) {
        if (clean.empty()) {
            clean.push_back(c);
        } else {
            const float dx = c.x - clean.back().x;
            const float dz = c.z - clean.back().z;
            if (dx * dx + dz * dz >= 0.25f * 0.25f) {
                clean.push_back(c);
            }
        }
    }
    if (!corners.empty() && clean.size() >= 2) {
        clean.back() = corners.back();
    }
    if (clean.size() <= 2) {
        out = std::move(clean);
        return;
    }
    out.reserve(clean.size() * 6);
    out.push_back(clean.front());
    for (size_t i = 1; i + 1 < clean.size(); ++i) {
        const NavVec3& prev = clean[i - 1];
        const NavVec3& cur  = clean[i];
        const NavVec3& next = clean[i + 1];
        const float dx0 = cur.x - prev.x, dz0 = cur.z - prev.z;
        const float dx1 = next.x - cur.x, dz1 = next.z - cur.z;
        const float l0 = std::hypot(dx0, dz0);
        const float l1 = std::hypot(dx1, dz1);
        if (l0 < 0.35f || l1 < 0.35f) {
            out.push_back(cur);
            continue;
        }
        const float dot = (dx0 * dx1 + dz0 * dz1) / (l0 * l1);
        if (dot > 0.985f) {
            out.push_back(cur);
            continue;
        }
        const float r = std::min(2.0f, 0.35f * std::min(l0, l1));
        const float t0 = r / l0;
        const float t1 = r / l1;
        const NavVec3 a{cur.x - dx0 * t0, cur.y - (cur.y - prev.y) * t0, cur.z - dz0 * t0};
        const NavVec3 b{cur.x + dx1 * t1, cur.y + (next.y - cur.y) * t1, cur.z + dz1 * t1};
        out.push_back(a);
        const int segs = std::clamp(static_cast<int>(std::ceil((2.0f * r) / 0.45f)), 4, 12);
        for (int s = 1; s < segs; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(segs);
            const float iu = 1.0f - u;
            out.push_back({
                iu * iu * a.x + 2.0f * iu * u * cur.x + u * u * b.x,
                iu * iu * a.y + 2.0f * iu * u * cur.y + u * u * b.y,
                iu * iu * a.z + 2.0f * iu * u * cur.z + u * u * b.z,
            });
        }
        out.push_back(b);
    }
    out.push_back(clean.back());
}

void resample_polyline(const std::vector<NavVec3>& corners, std::vector<NavVec3>& out_pts, float step = 0.65f) {
    out_pts.clear();
    if (corners.size() < 2) return;
    out_pts.reserve(std::min<size_t>(corners.size() * 6, 960));
    out_pts.push_back(corners.front());
    for (size_t i = 1; i < corners.size(); ++i) {
        const NavVec3& a = corners[i - 1];
        const NavVec3& b = corners[i];
        const float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
        const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (d < 0.05f) continue;
        const int n = std::clamp(static_cast<int>(std::ceil(d / step)), 1, 96);
        for (int s = 1; s <= n; ++s) {
            const float t = static_cast<float>(s) / static_cast<float>(n);
            out_pts.push_back({a.x + dx * t, a.y + dy * t, a.z + dz * t});
            if (out_pts.size() >= 960u) return;
        }
    }
}

void ground_and_smooth_segment(const MapNavMesh& mesh, const std::vector<uint32_t>& cand_polys,
                               std::vector<NavVec3>& pts) {
    if (pts.size() < 2) return;
    std::vector<uint8_t> grounded(pts.size(), 0);
    float ref_y = pts[0].y;

    for (size_t i = 0; i < pts.size(); ++i) {
        float gy = ref_y;
        if (mesh.sample_ground_y_in_polys(pts[i].x, pts[i].z, ref_y, cand_polys, 3.5f, gy)) {
            pts[i].y = gy;
            grounded[i] = 1;
            ref_y = gy;
        }
    }

    // Interpolate across any ungrounded gaps so stale linear-chord orig_y never mixes with grounded points.
    size_t i = 0;
    while (i < pts.size()) {
        if (grounded[i]) {
            ++i;
            continue;
        }
        const size_t a = i;
        size_t b = i;
        while (b + 1 < pts.size() && !grounded[b + 1]) ++b;

        if (a > 0 && b + 1 < pts.size()) {
            const size_t span_n = (b + 1) - (a - 1) + 1;
            std::vector<float> cum_xz(span_n, 0.0f);
            for (size_t k = 1; k < span_n; ++k) {
                const size_t idx0 = (a - 1) + k - 1;
                const size_t idx1 = (a - 1) + k;
                cum_xz[k] = cum_xz[k - 1] + std::hypot(pts[idx1].x - pts[idx0].x, pts[idx1].z - pts[idx0].z);
            }
            const float xz_tot = cum_xz.back();
            const float y0 = pts[a - 1].y;
            const float y1 = pts[b + 1].y;
            for (size_t k = a; k <= b; ++k) {
                const float frac = (xz_tot > 1e-4f) ? (cum_xz[k - (a - 1)] / xz_tot)
                                                    : static_cast<float>(k - (a - 1)) / static_cast<float>(span_n - 1);
                pts[k].y = y0 + (y1 - y0) * frac;
            }
        } else if (b + 1 < pts.size()) {
            for (size_t k = a; k <= b; ++k) pts[k].y = pts[b + 1].y;
        } else if (a > 0) {
            for (size_t k = a; k <= b; ++k) pts[k].y = pts[a - 1].y;
        }
        i = b + 1;
    }

    // Slope clamp to prohibit vertical spikes inside continuous walkable segments
    for (size_t k = 1; k < pts.size(); ++k) {
        const float hd = std::hypot(pts[k].x - pts[k - 1].x, pts[k].z - pts[k - 1].z);
        const float max_step = std::max(0.45f, hd * 1.0f);
        if (pts[k].y - pts[k - 1].y > max_step) {
            pts[k].y = pts[k - 1].y + max_step;
        } else if (pts[k - 1].y - pts[k].y > max_step) {
            pts[k].y = pts[k - 1].y - max_step;
        }
    }

    if (pts.size() <= 2) return;
    std::vector<float> ys(pts.size());
    for (int pass = 0; pass < 5; ++pass) {
        for (size_t k = 0; k < pts.size(); ++k) ys[k] = pts[k].y;
        for (size_t k = 1; k + 1 < pts.size(); ++k) {
            pts[k].y = ys[k - 1] * 0.25f + ys[k] * 0.50f + ys[k + 1] * 0.25f;
        }
    }
}

bool solve_astar(const MapNavMesh& mesh, NavVec3 start_p, NavVec3 goal_p,
                 std::vector<NavVec3>& out_pts, float& out_len, bool& out_partial) {
    out_pts.clear();
    out_len = 0.f;
    out_partial = false;

    int32_t s_id = mesh.find_nearest(start_p, 8u, UINT32_MAX, 10.0f, 4.5f);
    if (s_id < 0) s_id = mesh.find_nearest(start_p, 1u, UINT32_MAX, 16.0f, 8.0f);
    if (s_id < 0) return false;

    const uint32_t s_comp = mesh.comp_id.empty() ? UINT32_MAX : mesh.comp_id[static_cast<size_t>(s_id)];
    const int32_t g_id = mesh.find_nearest(goal_p, 1u, s_comp, 12.0f, 6.0f);
    if (g_id < 0) return false;

    // Fast reject if start and goal sit on disconnected NavMesh islands (even with ladders/elevators).
    // Never emit fake wall-piercing straight lines or dead-end partial wall-hugging paths.
    if (!mesh.comp_id.empty() && mesh.comp_id[static_cast<size_t>(s_id)] != mesh.comp_id[static_cast<size_t>(g_id)]) {
        return false;
    }

    float sy = mesh.polys[s_id].center.y;
    mesh.sample_ground_y(start_p.x, start_p.z, start_p.y, sy);
    const NavVec3 s_ground{start_p.x, sy, start_p.z};

    const NavVec3& g_poly_c = mesh.polys[g_id].center;
    const float gdx = goal_p.x - g_poly_c.x;
    const float gdz = goal_p.z - g_poly_c.z;
    const float gdy = std::fabs(goal_p.y - g_poly_c.y);
    NavVec3 g_ground = g_poly_c;
    if (gdx * gdx + gdz * gdz <= 36.0f && gdy <= 3.5f) {
        float gy = g_poly_c.y;
        mesh.sample_ground_y(goal_p.x, goal_p.z, goal_p.y, gy);
        g_ground = {goal_p.x, gy, goal_p.z};
    }

    if (s_id == g_id) {
        std::vector<uint32_t> cand_polys = {static_cast<uint32_t>(s_id)};
        const PolyNode& pn = mesh.polys[static_cast<size_t>(s_id)];
        for (uint16_t k = 0; k < pn.edge_count; ++k) {
            const PolyEdge& e = mesh.edges[pn.edge_start + k];
            if (!e.is_offmesh && std::fabs(mesh.polys[e.to].center.y - pn.center.y) <= 1.8f) {
                cand_polys.push_back(e.to);
            }
        }
        std::sort(cand_polys.begin(), cand_polys.end());
        cand_polys.erase(std::unique(cand_polys.begin(), cand_polys.end()), cand_polys.end());
        std::vector<NavVec3> corners = {s_ground, g_ground};
        resample_polyline(corners, out_pts, 0.65f);
        ground_and_smooth_segment(mesh, cand_polys, out_pts);
        if (out_pts.size() < 2) return false;
        float total = 0.f;
        for (size_t i = 1; i < out_pts.size(); ++i) {
            const float dx = out_pts[i].x - out_pts[i - 1].x;
            const float dy = out_pts[i].y - out_pts[i - 1].y;
            const float dz = out_pts[i].z - out_pts[i - 1].z;
            total += std::sqrt(dx * dx + dy * dy + dz * dz);
        }
        out_len = total;
        return true;
    }

    const size_t N = mesh.polys.size();
    auto heur = [&](uint32_t pid) -> float {
        const NavVec3& c = mesh.polys[pid].center;
        const float dx = c.x - g_ground.x;
        const float dy = c.y - g_ground.y;
        const float dz = c.z - g_ground.z;
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    struct QItem {
        float f;
        float g;
        uint32_t id;
        bool operator>(const QItem& o) const { return f > o.f; }
    };

    std::vector<float> gscore(N, 1e30f);
    std::vector<int32_t> parent(N, -1);
    std::vector<uint32_t> parent_edge_idx(N, UINT32_MAX);
    std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;

    const float start_h = heur(static_cast<uint32_t>(s_id));
    gscore[s_id] = 0.f;
    pq.push({start_h, 0.f, static_cast<uint32_t>(s_id)});

    bool found = false;
    const uint32_t max_expand = std::clamp<uint32_t>(static_cast<uint32_t>(N), 80000u, 160000u);
    uint32_t expanded = 0;
    while (!pq.empty() && expanded < max_expand) {
        const QItem cur = pq.top();
        pq.pop();
        if (cur.g > gscore[cur.id]) continue;
        if (static_cast<int32_t>(cur.id) == g_id) {
            found = true;
            break;
        }
        ++expanded;
        const PolyNode& pn = mesh.polys[cur.id];
        for (uint16_t k = 0; k < pn.edge_count; ++k) {
            const uint32_t e_idx = pn.edge_start + k;
            const PolyEdge& e = mesh.edges[e_idx];
            const float wall_pen = (!e.is_offmesh && mesh.polys[e.to].is_boundary) ? 0.35f : 0.0f;
            const float ng = cur.g + e.weight + wall_pen;
            if (ng < gscore[e.to]) {
                gscore[e.to] = ng;
                parent[e.to] = static_cast<int32_t>(cur.id);
                parent_edge_idx[e.to] = e_idx;
                pq.push({ng + heur(e.to), ng, e.to});
            }
        }
    }

    if (!found) return false;

    struct CorridorStep {
        uint32_t from;
        uint32_t to;
        uint32_t edge_idx;
    };
    std::vector<CorridorStep> corridor;
    {
        int32_t cur = g_id;
        while (cur != s_id && cur >= 0) {
            const int32_t p = parent[cur];
            const uint32_t ei = parent_edge_idx[cur];
            if (p < 0 || ei == UINT32_MAX) return false;
            corridor.push_back({static_cast<uint32_t>(p), static_cast<uint32_t>(cur), ei});
            cur = p;
        }
        std::reverse(corridor.begin(), corridor.end());
    }

    // Walk corridor, running SSFA Funnel + fillet + corridor-constrained terrain resampling per walkable segment.
    NavVec3 seg_start = s_ground;
    std::vector<std::pair<NavVec3, NavVec3>> seg_portals;
    std::vector<uint32_t> seg_polys = {static_cast<uint32_t>(s_id)};
    std::vector<NavVec3> raw_corners, filleted, seg_pts;

    auto emit_walkable_segment = [&](const NavVec3& a, const NavVec3& b) {
        raw_corners.clear();
        funnel_segment(a, b, seg_portals, raw_corners);
        seg_portals.clear();

        // Expand segment polygons with 1-hop same-floor neighbors so edge points always find exact triangle elevation.
        const size_t base_n = seg_polys.size();
        for (size_t i = 0; i < base_n; ++i) {
            const uint32_t pid = seg_polys[i];
            const PolyNode& pn = mesh.polys[pid];
            for (uint16_t k = 0; k < pn.edge_count; ++k) {
                const PolyEdge& e = mesh.edges[pn.edge_start + k];
                if (!e.is_offmesh && std::fabs(mesh.polys[e.to].center.y - pn.center.y) <= 1.8f) {
                    seg_polys.push_back(e.to);
                }
            }
        }
        std::sort(seg_polys.begin(), seg_polys.end());
        seg_polys.erase(std::unique(seg_polys.begin(), seg_polys.end()), seg_polys.end());

        // Safe post-funnel inward corner push: nudge wall-hugging corners slightly toward corridor polygon centers.
        constexpr float kPushDists[] = {0.85f, 0.55f, 0.30f};
        for (size_t ci = 1; ci + 1 < raw_corners.size(); ++ci) {
            NavVec3& c = raw_corners[ci];
            double sum_x = 0.0, sum_z = 0.0;
            int cnt = 0;
            for (uint32_t pid : seg_polys) {
                const PolyNode& pn = mesh.polys[pid];
                if (std::fabs(pn.center.y - c.y) > 2.2f) continue;
                bool near_v = false;
                for (uint8_t vi = 0; vi < pn.vert_count; ++vi) {
                    const NavVec3& v = mesh.poly_verts[pn.vert_start + vi];
                    const float dx = v.x - c.x;
                    const float dz = v.z - c.z;
                    if (dx * dx + dz * dz <= 0.65f * 0.65f) {
                        near_v = true;
                        break;
                    }
                }
                if (near_v) {
                    sum_x += pn.center.x;
                    sum_z += pn.center.z;
                    ++cnt;
                }
            }
            if (cnt > 0) {
                const float ix0 = static_cast<float>(sum_x / cnt) - c.x;
                const float iz0 = static_cast<float>(sum_z / cnt) - c.z;
                const float ilen = std::hypot(ix0, iz0);
                if (ilen > 1e-3f) {
                    const float ix = ix0 / ilen;
                    const float iz = iz0 / ilen;
                    for (float d : kPushDists) {
                        const float tx = c.x + ix * d;
                        const float tz = c.z + iz * d;
                        float gy = c.y;
                        if (mesh.sample_ground_y_in_polys(tx, tz, c.y, seg_polys, 1.8f, gy)) {
                            c = {tx, gy, tz};
                            break;
                        }
                    }
                }
            }
        }

        fillet_corners(raw_corners, filleted);
        resample_polyline(filleted, seg_pts, 0.65f);
        ground_and_smooth_segment(mesh, seg_polys, seg_pts);
        seg_polys.clear();

        for (const auto& pt : seg_pts) {
            if (out_pts.size() >= 960u) break;
            if (out_pts.empty() ||
                std::fabs(out_pts.back().x - pt.x) + std::fabs(out_pts.back().y - pt.y) + std::fabs(out_pts.back().z - pt.z) > 0.02f) {
                out_pts.push_back(pt);
            }
        }
    };

    auto orient_and_push_portal = [&](uint32_t from_p, uint32_t to_p, const PolyEdge& e) {
        NavVec3 lp = e.p0;
        NavVec3 rp = e.p1;
        const NavVec3& ca = mesh.polys[from_p].center;
        // Since from_p is convex, ca is always strictly on the entering side of shared edge (lp, rp).
        // funnel_segment expects triarea2_xz(apex, left, right) >= 0.
        if (triarea2_xz(ca, lp, rp) < 0.0f) {
            std::swap(lp, rp);
        }
        const float px = rp.x - lp.x;
        const float pz = rp.z - lp.z;
        const float plen = std::sqrt(px * px + pz * pz);
        // Never shrink open-field interior diagonal edges (causes zigzags); only apply gentle clearance near walls.
        if (plen > 1.2f && (mesh.polys[from_p].is_boundary || mesh.polys[to_p].is_boundary)) {
            const float margin = std::min(0.15f, 0.25f / plen);
            const NavVec3 l_orig = lp;
            const NavVec3 r_orig = rp;
            lp = {l_orig.x + (r_orig.x - l_orig.x) * margin,
                  l_orig.y + (r_orig.y - l_orig.y) * margin,
                  l_orig.z + (r_orig.z - l_orig.z) * margin};
            rp = {r_orig.x + (l_orig.x - r_orig.x) * margin,
                  r_orig.y + (l_orig.y - r_orig.y) * margin,
                  r_orig.z + (l_orig.z - r_orig.z) * margin};
        }
        seg_portals.emplace_back(lp, rp);
    };

    for (const auto& step : corridor) {
        const PolyEdge& e = mesh.edges[step.edge_idx];
        if (e.is_offmesh) {
            float ey = mesh.polys[step.from].center.y;
            float xy = mesh.polys[step.to].center.y;
            mesh.sample_ground_y(e.p0.x, e.p0.z, ey, ey);
            mesh.sample_ground_y(e.p1.x, e.p1.z, xy, xy);
            const NavVec3 entry{e.p0.x, ey, e.p0.z};
            const NavVec3 exit{e.p1.x, xy, e.p1.z};
            emit_walkable_segment(seg_start, entry);
            if (out_pts.size() < 960u) out_pts.push_back(exit);
            seg_start = exit;
            seg_polys.push_back(step.to);
        } else {
            seg_polys.push_back(step.from);
            seg_polys.push_back(step.to);
            orient_and_push_portal(step.from, step.to, e);
        }
    }
    emit_walkable_segment(seg_start, g_ground);
    if (out_pts.size() < 2) return false;

    float total = 0.f;
    for (size_t i = 1; i < out_pts.size(); ++i) {
        const float dx = out_pts[i].x - out_pts[i - 1].x;
        const float dy = out_pts[i].y - out_pts[i - 1].y;
        const float dz = out_pts[i].z - out_pts[i - 1].z;
        total += std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    out_len = total;
    return true;
}

// ---- Background worker singleton ----
struct WorkerState {
    std::mutex mu;
    std::condition_variable cv;
    std::thread thr;
    bool running = false;
    bool stop_req = false;

    std::filesystem::path romfs_dir;
    std::string req_map;
    NavVec3 req_start{};
    NavVec3 req_goal{};
    uint64_t req_gen = 0;

    // Last submitted coords for throttling
    std::string last_sub_map;
    NavVec3 last_sub_start{};
    NavVec3 last_sub_goal{};
    std::chrono::steady_clock::time_point last_sub_time{};

    // Output snapshot
    PathResult result;
    uint64_t res_gen = 0;

    // Cached LVLB lists & lazy-loaded common_gmk.bdat (for 3-level cross-map skip-travel lookup)
    std::unordered_map<std::string, std::vector<LvbLandmark>> lvb_cache;
    std::unordered_map<std::string, std::vector<OffMapLandmark>> offmap_lm_cache;
    ArhIndex lvb_arh;
    bool gmk_bdat_loaded = false;
    std::vector<uint8_t> gmk_bdat_raw;
    std::unordered_map<std::string, std::vector<uint8_t>> gmk_tables;
};

WorkerState& ws() {
    static WorkerState s;
    return s;
}

void worker_loop() {
    ArhIndex arh;
    MapNavMesh mesh;
    std::string failed_map;
    uint64_t done_gen = 0;

    while (true) {
        std::string map_res;
        NavVec3 start_p{}, goal_p{};
        std::filesystem::path romfs;
        {
            std::unique_lock<std::mutex> lk(ws().mu);
            ws().cv.wait(lk, [&] { return ws().stop_req || ws().req_gen != done_gen; });
            if (ws().stop_req) break;
            done_gen = ws().req_gen;
            map_res = ws().req_map;
            start_p = ws().req_start;
            goal_p = ws().req_goal;
            romfs = ws().romfs_dir;
        }

        if (map_res.empty()) continue;

        if (!arh.loaded) {
            load_arh_index(romfs, arh);
        }

        if (mesh.map_res != map_res && failed_map != map_res) {
            if (!build_map_navmesh(arh, map_res, mesh)) {
                failed_map = map_res;
                mesh = MapNavMesh{};
                std::lock_guard<std::mutex> lk(ws().mu);
                ws().result = PathResult{};
                ws().result.map_res = map_res;
                ws().result.loaded = true;
                ws().result.reachable = false;
                ws().result.gen = ++ws().res_gen;
                continue;
            }
            failed_map.clear();
        }

        if (mesh.map_res != map_res || mesh.polys.empty()) continue;

        PathResult pr;
        pr.map_res = map_res;
        pr.loaded = true;
        pr.poly_count = mesh.polys.size();
        pr.reachable = solve_astar(mesh, start_p, goal_p, pr.points, pr.path_len, pr.partial);

        static std::string s_last_logged_map;
        static int s_last_logged_state = -1;
        const int cur_state = !pr.reachable ? 0 : (pr.partial ? 1 : 2);
        if (s_last_logged_map != map_res || s_last_logged_state != cur_state) {
            s_last_logged_map = map_res;
            s_last_logged_state = cur_state;
            NXLOG_I(kTag, "path %s: %s (len=%.1fm, pts=%zu)",
                    map_res.c_str(),
                    cur_state == 2 ? "full" : (cur_state == 1 ? "partial-best-effort" : "none"),
                    pr.path_len, pr.points.size());
        }

        std::lock_guard<std::mutex> lk(ws().mu);
        pr.gen = ++ws().res_gen;
        ws().result = std::move(pr);
    }
}

float dist_point_to_polyline(const std::vector<NavVec3>& pts, NavVec3 p) {
    if (pts.size() < 2) return FLT_MAX;
    float best_d2 = FLT_MAX;
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const float ax = pts[i].x, ay = pts[i].y, az = pts[i].z;
        const float bx = pts[i + 1].x - ax;
        const float by = pts[i + 1].y - ay;
        const float bz = pts[i + 1].z - az;
        const float len2 = bx * bx + by * by + bz * bz;
        float t = 0.0f;
        if (len2 > 1e-6f) {
            t = ((p.x - ax) * bx + (p.y - ay) * by + (p.z - az) * bz) / len2;
            t = std::clamp(t, 0.0f, 1.0f);
        }
        const float dx = (ax + t * bx) - p.x;
        const float dy = (ay + t * by) - p.y;
        const float dz = (az + t * bz) - p.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) best_d2 = d2;
    }
    return std::sqrt(best_d2);
}

}  // namespace

void mesh_init(const std::string& romfs_dir) {
    std::lock_guard<std::mutex> lk(ws().mu);
    ws().romfs_dir = std::filesystem::path(romfs_dir);
    if (!ws().running) {
        ws().stop_req = false;
        ws().running = true;
        ws().thr = std::thread(worker_loop);
    }
}

void mesh_shutdown() {
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lk(ws().mu);
        if (!ws().running) return;
        ws().stop_req = true;
        to_join = std::move(ws().thr);
        ws().running = false;
    }
    ws().cv.notify_all();
    if (to_join.joinable()) to_join.join();
}

void mesh_update_and_get(const std::string& map_res, NavVec3 player, NavVec3 goal, PathResult& out) {
    const auto now = std::chrono::steady_clock::now();
    bool wake = false;
    {
        std::lock_guard<std::mutex> lk(ws().mu);
        if (ws().running && !map_res.empty()) {
            const float dp = std::sqrt((player.x - ws().last_sub_start.x) * (player.x - ws().last_sub_start.x) +
                                       (player.y - ws().last_sub_start.y) * (player.y - ws().last_sub_start.y) +
                                       (player.z - ws().last_sub_start.z) * (player.z - ws().last_sub_start.z));
            const float dg = std::sqrt((goal.x - ws().last_sub_goal.x) * (goal.x - ws().last_sub_goal.x) +
                                       (goal.y - ws().last_sub_goal.y) * (goal.y - ws().last_sub_goal.y) +
                                       (goal.z - ws().last_sub_goal.z) * (goal.z - ws().last_sub_goal.z));
            const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - ws().last_sub_time).count();
            const bool has_valid_path = ws().result.loaded && ws().result.reachable &&
                                        ws().result.map_res == map_res && ws().result.points.size() >= 2;
            bool off_path = false;
            if (has_valid_path) {
                const float off_d = dist_point_to_polyline(ws().result.points, player);
                off_path = (off_d > 25.0f) || (off_d > 4.0f && dt_ms >= 300);
            }
            const bool retry_unreach = (!has_valid_path && ws().result.map_res == map_res && dp > 3.0f && dt_ms >= 400);
            const bool changed = (map_res != ws().last_sub_map) || (dg > 2.0f) || off_path || retry_unreach;
            if (changed) {
                ws().req_map = map_res;
                ws().req_start = player;
                ws().req_goal = goal;
                ws().last_sub_map = map_res;
                ws().last_sub_start = player;
                ws().last_sub_goal = goal;
                ws().last_sub_time = now;
                ++ws().req_gen;
                wake = true;
            }
        }
        if (out.gen != ws().result.gen) {
            out = ws().result;
        }
    }
    if (wake) ws().cv.notify_one();
}

namespace {

bool read_ard_entry(const std::filesystem::path& ard_path, const ArhEntry& e, std::vector<uint8_t>& out) {
    out.clear();
    std::ifstream ard(ard_path, std::ios::binary);
    if (!ard) return false;
    const size_t read_sz = (e.flags == 2) ? (0x30u + e.comp) : (e.comp ? e.comp : e.unc);
    if (read_sz == 0 || read_sz > 64u * 1024u * 1024u) return false;
    std::vector<uint8_t> tmp(read_sz);
    ard.seekg(static_cast<std::streamoff>(e.offset), std::ios::beg);
    if (!ard.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(read_sz))) return false;
    if (e.flags == 2 && tmp.size() >= 0x30 && std::memcmp(tmp.data(), "xbc1", 4) == 0) {
        return xbc1_decompress(tmp.data(), tmp.size(), out);
    }
    out = std::move(tmp);
    return !out.empty();
}

bool read_lvb_locked(const std::string& key, std::vector<LvbLandmark>& out) {
    out.clear();
    auto cit = ws().lvb_cache.find(key);
    if (cit != ws().lvb_cache.end()) {
        out = cit->second;
        return !out.empty();
    }
    if (!ws().lvb_arh.loaded && !ws().romfs_dir.empty()) {
        load_arh_index(ws().romfs_dir, ws().lvb_arh);
    }
    auto ait = ws().lvb_arh.by_path.find(key);
    if (ait == ws().lvb_arh.by_path.end()) {
        ws().lvb_cache[key] = {};
        return false;
    }
    std::vector<uint8_t> raw;
    if (!read_ard_entry(ws().lvb_arh.ard_path, ait->second, raw) ||
        raw.size() < 0x40 || std::memcmp(raw.data(), "LVLB", 4) != 0) {
        ws().lvb_cache[key] = {};
        return false;
    }

    // Parse XFRM (stride 0x40: Vec3 pos at +0x00, hash_id at +0x30) and STRG (NUL-terminated names) chunks.
    std::vector<LvbLandmark> parsed;
    std::vector<std::string> str_names;
    size_t pos = 0x20;
    while (pos + 0x20 <= raw.size()) {
        const uint32_t csz = rd_u32(raw.data() + pos + 4);
        const uint32_t cnt = rd_u32(raw.data() + pos + 12);
        if (csz < 0x20 || pos + csz > raw.size()) break;
        if (std::memcmp(raw.data() + pos, "XFRM", 4) == 0) {
            const size_t data_off = pos + 0x20;
            parsed.reserve(cnt);
            for (uint32_t i = 0; i < cnt && data_off + static_cast<size_t>(i + 1) * 0x40 <= pos + csz; ++i) {
                const uint8_t* ep = raw.data() + data_off + static_cast<size_t>(i) * 0x40;
                LvbLandmark lm;
                lm.pos = {rd_f32(ep + 0x00), rd_f32(ep + 0x04), rd_f32(ep + 0x08)};
                lm.hash_id = rd_u32(ep + 0x30);
                parsed.push_back(std::move(lm));
            }
        } else if (std::memcmp(raw.data() + pos, "STRG", 4) == 0) {
            size_t sp = pos + 0x20;
            const size_t send = pos + csz;
            while (sp < send) {
                const char* s = reinterpret_cast<const char*>(raw.data() + sp);
                size_t len = 0;
                while (sp + len < send && raw[sp + len] != 0) ++len;
                if (len > 0) str_names.emplace_back(s, len);
                sp += len + 1;
            }
        }
        pos += csz;
    }
    for (size_t i = 0; i < parsed.size() && i < str_names.size(); ++i) {
        parsed[i].name = str_names[i];
    }
    ws().lvb_cache[key] = parsed;
    out = std::move(parsed);
    return !out.empty();
}

void decrypt_bdat_v2(std::vector<uint8_t>& d) {
    if (d.size() < 0x20 || std::memcmp(d.data(), "BDAT", 4) != 0) return;
    const uint16_t flags = rd_u16(d.data() + 0x04);
    if ((flags & 2u) == 0u) return;
    const uint16_t name_off = rd_u16(d.data() + 0x06);
    const uint16_t b_off    = rd_u16(d.data() + 0x0A);
    const uint32_t str_off  = rd_u32(d.data() + 0x18);
    const uint32_t str_sz   = rd_u32(d.data() + 0x1C);
    const uint8_t k1_init   = static_cast<uint8_t>(~d[0x17]);
    const uint8_t k2_init   = static_cast<uint8_t>(~d[0x16]);

    auto unscr = [&](size_t start, size_t end) {
        if (start >= d.size() || end > d.size() || start >= end) return;
        uint8_t p1 = k1_init, p2 = k2_init;
        for (size_t i = start; i < end; i += 2) {
            const uint8_t c1 = d[i];
            d[i] = static_cast<uint8_t>(c1 ^ p1);
            p1 = static_cast<uint8_t>(p1 + c1);
            if (i + 1 < end) {
                const uint8_t c2 = d[i + 1];
                d[i + 1] = static_cast<uint8_t>(c2 ^ p2);
                p2 = static_cast<uint8_t>(p2 + c2);
            }
        }
    };
    unscr(name_off, b_off);
    unscr(str_off, static_cast<size_t>(str_off) + str_sz);
    // Clear encrypted bit in our private host copy.
    const uint16_t clear_flags = static_cast<uint16_t>(flags & ~2u);
    std::memcpy(d.data() + 0x04, &clear_flags, 2);
}

const std::vector<uint8_t>* get_gmk_table_locked(const std::string& target_name) {
    auto it = ws().gmk_tables.find(target_name);
    if (it != ws().gmk_tables.end()) {
        return it->second.empty() ? nullptr : &it->second;
    }
    if (!ws().gmk_bdat_loaded) {
        ws().gmk_bdat_loaded = true;
        if (!ws().lvb_arh.loaded && !ws().romfs_dir.empty()) {
            load_arh_index(ws().romfs_dir, ws().lvb_arh);
        }
        auto ait = ws().lvb_arh.by_path.find("/bdat/common_gmk.bdat");
        if (ait != ws().lvb_arh.by_path.end()) {
            read_ard_entry(ws().lvb_arh.ard_path, ait->second, ws().gmk_bdat_raw);
        }
    }
    const auto& raw = ws().gmk_bdat_raw;
    if (raw.size() < 16) return nullptr;
    const uint32_t tcnt = rd_u32(raw.data());
    if (tcnt == 0 || 8ull + static_cast<uint64_t>(tcnt) * 4ull > raw.size()) return nullptr;

    // Scan tables once and match decrypted table name (tables are small, ~258 total).
    for (uint32_t i = 0; i < tcnt; ++i) {
        const uint32_t off = rd_u32(raw.data() + 8 + i * 4);
        const uint32_t end = (i + 1 < tcnt) ? rd_u32(raw.data() + 8 + (i + 1) * 4) : static_cast<uint32_t>(raw.size());
        if (off >= raw.size() || end <= off || end > raw.size() || end - off < 0x20) continue;

        // Fast check: decrypt only the table name header first if encrypted, or decrypt whole table.
        std::vector<uint8_t> tbl(raw.begin() + off, raw.begin() + end);
        decrypt_bdat_v2(tbl);
        const uint16_t name_off = rd_u16(tbl.data() + 0x06);
        if (name_off >= tbl.size()) continue;
        size_t nul = name_off;
        while (nul < tbl.size() && tbl[nul] != 0) ++nul;
        if (nul - name_off == target_name.size() &&
            std::memcmp(tbl.data() + name_off, target_name.data(), target_name.size()) == 0) {
            auto [ins, _] = ws().gmk_tables.emplace(target_name, std::move(tbl));
            return &ins->second;
        }
    }
    ws().gmk_tables[target_name] = {};
    return nullptr;
}

bool host_bdat_find_col(const std::vector<uint8_t>& d, const char* col_name, uint16_t& out_voff, uint8_t& out_typ) {
    if (d.size() < 0x20 || std::memcmp(d.data(), "BDAT", 4) != 0) return false;
    const uint16_t b_off = rd_u16(d.data() + 0x0A);
    const uint16_t b_cnt = rd_u16(d.data() + 0x0C);
    if (b_cnt == 0 || b_cnt > 256 || b_off + b_cnt * 2u > d.size()) return false;
    for (uint16_t b = 0; b < b_cnt; ++b) {
        uint16_t e = rd_u16(d.data() + b_off + b * 2u);
        for (int guard = 0; guard < 64 && e != 0 && static_cast<size_t>(e) + 6 <= d.size(); ++guard) {
            const uint16_t desc = rd_u16(d.data() + e);
            const uint16_t nxt  = rd_u16(d.data() + e + 2);
            const uint16_t noff = rd_u16(d.data() + e + 4);
            if (noff < d.size() && static_cast<size_t>(desc) + 4 <= d.size()) {
                size_t nul = noff;
                while (nul < d.size() && d[nul] != 0) ++nul;
                if (std::strlen(col_name) == nul - noff &&
                    std::memcmp(d.data() + noff, col_name, nul - noff) == 0) {
                    out_typ  = d[desc + 1];
                    out_voff = rd_u16(d.data() + desc + 2);
                    return true;
                }
            }
            e = nxt;
        }
    }
    return false;
}

bool host_bdat_read_u32(const std::vector<uint8_t>& d, uint16_t r_idx, uint16_t voff, uint8_t typ, uint32_t& out) {
    const uint16_t row_sz  = rd_u16(d.data() + 0x08);
    const uint16_t row_off = rd_u16(d.data() + 0x0E);
    const size_t off = static_cast<size_t>(row_off) + static_cast<size_t>(r_idx) * row_sz + voff;
    if (typ == 1 || typ == 4) {
        if (off + 1 > d.size()) return false;
        out = d[off];
        return true;
    }
    if (typ == 2 || typ == 5) {
        if (off + 2 > d.size()) return false;
        out = rd_u16(d.data() + off);
        return true;
    }
    if (off + 4 > d.size()) return false;
    out = rd_u32(d.data() + off);
    return true;
}

bool host_bdat_read_str(const std::vector<uint8_t>& d, uint16_t r_idx, uint16_t voff, std::string& out) {
    out.clear();
    const uint16_t row_sz  = rd_u16(d.data() + 0x08);
    const uint16_t row_off = rd_u16(d.data() + 0x0E);
    const size_t off = static_cast<size_t>(row_off) + static_cast<size_t>(r_idx) * row_sz + voff;
    if (off + 4 > d.size()) return false;
    const uint32_t so = rd_u32(d.data() + off);
    if (so == 0 || so >= d.size()) return false;
    size_t nul = so;
    while (nul < d.size() && d[nul] != 0) ++nul;
    out.assign(reinterpret_cast<const char*>(d.data() + so), nul - so);
    return !out.empty();
}

}  // namespace

bool mesh_get_map_landmarks(const std::string& map_res, std::vector<LvbLandmark>& out) {
    out.clear();
    if (map_res.empty()) return false;
    const std::string key = "/gmk/" + to_lower_ascii(map_res) + "_landmark.lvb";
    std::lock_guard<std::mutex> lk(ws().mu);
    return read_lvb_locked(key, out);
}

bool mesh_get_offmap_landmarks(const std::string& map_res, std::vector<OffMapLandmark>& out) {
    out.clear();
    if (map_res.empty()) return false;
    const std::string res_lo = to_lower_ascii(map_res);

    std::lock_guard<std::mutex> lk(ws().mu);
    auto cit = ws().offmap_lm_cache.find(res_lo);
    if (cit != ws().offmap_lm_cache.end()) {
        out = cit->second;
        return !out.empty();
    }

    std::vector<LvbLandmark> lvbs;
    if (!read_lvb_locked("/gmk/" + res_lo + "_landmark.lvb", lvbs)) {
        ws().offmap_lm_cache[res_lo] = {};
        return false;
    }
    std::unordered_map<std::string, NavVec3> pos_by_name;
    for (const auto& lv : lvbs) {
        if (!lv.name.empty()) pos_by_name[lv.name] = lv.pos;
    }

    const auto* tbl = get_gmk_table_locked(res_lo + "_FLD_LandmarkPop");
    if (!tbl || tbl->size() < 0x20) {
        ws().offmap_lm_cache[res_lo] = {};
        return false;
    }

    uint16_t v_name = 0, v_cat = 0, v_msg = 0, v_mg = 0, v_mi = 0;
    uint8_t t_name = 0, t_cat = 0, t_msg = 0, t_mg = 0, t_mi = 0;
    const bool has_name = host_bdat_find_col(*tbl, "name", v_name, t_name);
    const bool has_cat  = host_bdat_find_col(*tbl, "category", v_cat, t_cat);
    const bool has_msg  = host_bdat_find_col(*tbl, "MSGID", v_msg, t_msg);
    const bool has_mg   = host_bdat_find_col(*tbl, "menuGroup", v_mg, t_mg);
    const bool has_mi   = host_bdat_find_col(*tbl, "menuMapImage", v_mi, t_mi);
    if (!has_name || !has_msg) {
        ws().offmap_lm_cache[res_lo] = {};
        return false;
    }

    const uint16_t row_cnt = rd_u16(tbl->data() + 0x10);
    std::vector<OffMapLandmark> parsed;
    parsed.reserve(row_cnt);
    for (uint16_t r = 0; r < row_cnt; ++r) {
        uint32_t cat = 0, msg = 0, mg = 0, mi = 0;
        if (has_cat && (!host_bdat_read_u32(*tbl, r, v_cat, t_cat, cat) || cat > 1u)) continue;
        if (!host_bdat_read_u32(*tbl, r, v_msg, t_msg, msg) || msg == 0) continue;
        std::string nm;
        if (!host_bdat_read_str(*tbl, r, v_name, nm)) continue;
        auto pit = pos_by_name.find(nm);
        if (pit == pos_by_name.end()) continue;
        if (has_mg) host_bdat_read_u32(*tbl, r, v_mg, t_mg, mg);
        if (has_mi) host_bdat_read_u32(*tbl, r, v_mi, t_mi, mi);
        OffMapLandmark om;
        om.pos = pit->second;
        om.msg_id = msg;
        om.menu_group = mg;
        om.menu_map_image = mi;
        om.category = static_cast<uint8_t>(cat);
        parsed.push_back(om);
    }

    ws().offmap_lm_cache[res_lo] = parsed;
    out = std::move(parsed);
    return !out.empty();
}

bool mesh_find_offmap_npc_pos(const std::string& map_res, uint32_t npc_id, NavVec3& out_pos) {
    if (map_res.empty() || npc_id == 0) return false;
    const std::string res_lo = to_lower_ascii(map_res);

    std::lock_guard<std::mutex> lk(ws().mu);
    const auto* tbl = get_gmk_table_locked(res_lo + "_FLD_NpcPop");
    if (!tbl || tbl->size() < 0x20) return false;

    uint16_t v_name = 0, v_nid = 0;
    uint8_t t_name = 0, t_nid = 0;
    if (!host_bdat_find_col(*tbl, "name", v_name, t_name) ||
        !host_bdat_find_col(*tbl, "NpcID", v_nid, t_nid)) {
        return false;
    }

    std::string target_lvb_name;
    const uint16_t row_cnt = rd_u16(tbl->data() + 0x10);
    for (uint16_t r = 0; r < row_cnt; ++r) {
        uint32_t nid = 0;
        if (host_bdat_read_u32(*tbl, r, v_nid, t_nid, nid) && nid == npc_id) {
            if (host_bdat_read_str(*tbl, r, v_name, target_lvb_name)) break;
        }
    }
    if (target_lvb_name.empty()) return false;

    std::vector<LvbLandmark> npcs;
    if (!read_lvb_locked("/gmk/" + res_lo + "_npc.lvb", npcs)) return false;
    for (const auto& n : npcs) {
        if (n.name == target_lvb_name) {
            out_pos = n.pos;
            return true;
        }
    }
    return false;
}

bool read_archive_file(const std::string& lower_path, std::vector<uint8_t>& out) {
    out.clear();
    if (lower_path.empty()) return false;
    std::lock_guard<std::mutex> lk(ws().mu);
    if (!ws().lvb_arh.loaded && !ws().romfs_dir.empty()) {
        load_arh_index(ws().romfs_dir, ws().lvb_arh);
    }
    auto ait = ws().lvb_arh.by_path.find(lower_path);
    if (ait == ws().lvb_arh.by_path.end()) return false;
    return read_ard_entry(ws().lvb_arh.ard_path, ait->second, out);
}

}  // namespace xc2::nav
