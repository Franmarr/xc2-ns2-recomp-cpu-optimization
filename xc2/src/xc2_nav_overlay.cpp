// SPDX-License-Identifier: GPL-3.0-or-later
#include "xc2_nav_overlay.h"
#include "xc2_nav_mesh.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "nxrt/config.h"
#include "nxrt/extras.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"
#include "nxrt/services.h"

namespace xc2::nav {
namespace {

constexpr const char* kTag = "nav";

// Verified retail 3.0.1 (build id 8BEF68ED1EEBC24B) main-relative read-only offsets.
namespace off301 {
constexpr uint64_t kGfInfoViewMat        = 0x11a9a60;  // float[16]
constexpr uint64_t kGfInfoViewProj       = 0x11a9ae0;  // float[16], row-vector (v * M)
constexpr uint64_t kGfInfoCamPos         = 0x11a9b20;  // float[3]
constexpr uint64_t kGfInfoCamTgt         = 0x11a9b40;  // float[3]
constexpr uint64_t kMapIdSingleton       = 0x1070f88;  // ptr -> +0x0C uint32_t currentMapBdatId
constexpr uint64_t kFormationSingleton   = 0x1070c48;  // ptr -> +0x1A8 uint64_t controlMoverHandle
constexpr uint64_t kObjManagerSingleton  = 0x11b3f70;  // ptr -> +0x420228 bitmap, +0x420230 node[4096] (stride 0x420)
constexpr uint64_t kMenuLocationSingleton = 0x11ac248; // ptr -> cat 4 (+0x18..+0x2C), cat 0..3 (+0x48 + cat*0x430)
constexpr uint64_t kGmkManagerSingleton   = 0x1070978; // ptr -> +0xF358/+0xF360 GmkSet* vector -> +0x1B8 GmkList*[] ('LDMK')
constexpr uint64_t kBattleSingleton       = 0x10708e8; // ptr -> +0x148 u8 bit 1 = GfGameBattle::isBattle()
constexpr uint64_t kEventSingleton        = 0x11a8db8; // ptr -> +0x78  u32 bit 1 = GfGameEvent::isEvent() (cutscenes/events)
constexpr uint64_t kDataBdatSingleton     = 0x0f2d290; // ptr -> +0x10 + idx*8 decrypted BDAT table pointers (526 entries)
constexpr uint32_t kBdatIdxFldMapList     = 93u;       // [93]  (0x05d) FLD_maplist ("resource" -> "ma05a", etc.)
constexpr uint32_t kBdatIdxFldLandmarkMsg = 443u;      // [443] (0x1bb) fld_landmark (active language landmark names)
constexpr uint32_t kBdatIdxFldMapInfoMsg  = 444u;      // [444] (0x1bc) fld_mapinfo  (active language map/Titan names)
constexpr uint32_t kBdatIdxFldNpcNameMsg  = 445u;      // [445] (0x1bd) fld_npcname  (active language NPC names)
constexpr uint32_t kFourCcLdmk            = 0x4b4d444cu; // 'LDMK' (TGmkList<GmkLandmark>)
constexpr uint32_t kFourCcNpc             = 0x0043504eu; // 'NPC\0' (TGmkList<GmkNpc>, stride 0x70)
constexpr uint32_t kFourCcRnpc            = 0x43504e52u; // 'RNPC'  (TGmkList<GmkRoutedNpc>, stride 0xA0)
constexpr uint32_t kFourCcTbox            = 0x584f4254u; // 'TBOX'  (TGmkList<GmkTbox>, stride 0x60)
constexpr uint64_t kSaveDataSingleton     = 0x0f2d2c0;   // ptr -> +0x20 save data base (f_7100272ca0)
constexpr uint64_t kFlag2BitOffset        = 0xfdbc4;     // 65,536 2-bit flags (f_71002a5a10 type=2)
constexpr uint32_t kTboxFlagBase          = 0x7c15u;     // GmkTbox opened flag base (f_7100682850/e90)

// 3.0.1 AFieldLocator subclass vtables (relative to main_base).
constexpr uint64_t kVtBatEnemyId         = 0xe28dd8;   // FixedVector<Vec3> arr=+0x830, cnt=+0x930
constexpr uint64_t kVtBatEnemyGroup      = 0xe28e20;   // FixedVector<Vec3> arr=+0x060, cnt=+0x160
constexpr uint64_t kVtBatEnemySpecies    = 0xe28e68;   // FixedVector<Vec3> arr=+0x020, cnt=+0x120
constexpr uint64_t kVtTalkNpcId          = 0xe28eb0;   // active u8=+0x1A, Vec3=+0x20
constexpr uint64_t kVtTalkDummyGroup     = 0xe28ef8;   // FixedVector<Vec3> arr=+0x040, cnt=+0x0D0
constexpr uint64_t kVtReach              = 0xe28f40;   // active u8=+0x18, Vec3=+0x20
constexpr uint64_t kVtTbox               = 0xe28f88;   // active u8=+0x58, Vec3=+0x60
constexpr uint64_t kVtPrecious           = 0xe28fd0;   // FixedVector<Vec3> arr=+0x430, cnt=+0x530
constexpr uint64_t kVtEventPreorder      = 0xe29038;   // active u8=+0x58, Vec3=+0x60
constexpr uint64_t kVtPreciousPreorder   = 0xe29080;   // active u8=+0x58, Vec3=+0x60
constexpr uint64_t kVtGimmick            = 0xe290c8;   // active u8=+0x1A, Vec3=+0x20
constexpr uint64_t kVtDlcArr1            = 0xe29110;   // FixedVector<Vec3> arr=+0x020, cnt=+0x120
constexpr uint64_t kVtDlcArr2            = 0xe29158;   // FixedVector<Vec3> arr=+0x020, cnt=+0x120

// Retail 3.0.1 World LOD & Shadow Cache distance offsets (main-relative).
constexpr uint64_t kLodPixelRatio           = 0x0e8ec18; // float[4] .data: DrResMdoLodParts::PIXEL_RATIO ({0.01, 0.007, 0.003, 0.001})
constexpr uint64_t kShadowCheckRangeTbl     = 0x0c33b70; // float[4] .rodata: DrPixlShadowCacheMan::SHADOW_CHECK_RANGE_TBL ({0, 2, 15, 5})
constexpr uint64_t kShadowSizeTbl           = 0x0c33b98; // float[6] .rodata: DrPixlShadowMan size table ({128, 256, 512, 1024, 1536, 2048})
}  // namespace off301

struct Vec3 {
    float x = 0.f, y = 0.f, z = 0.f;
};

inline bool is_finite3(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) &&
           std::fabs(v.x) < 1e6f && std::fabs(v.y) < 1e6f && std::fabs(v.z) < 1e6f;
}

template <typename T>
bool safe_read(uint64_t addr, T& out) {
    if (addr < 0x10000ull || addr > UINT64_MAX - sizeof(T)) return false;
    if (!nxrt::mem::is_mapped(addr, sizeof(T))) return false;
    std::memcpy(&out, reinterpret_cast<const void*>(addr), sizeof(T));
    return true;
}

bool safe_read_bytes(uint64_t addr, void* dst, size_t n) {
    if (addr < 0x10000ull || addr > UINT64_MAX - n) return false;
    if (!nxrt::mem::is_mapped(addr, n)) return false;
    std::memcpy(dst, reinterpret_cast<const void*>(addr), n);
    return true;
}

bool safe_write_bytes(uint64_t addr, const void* src, size_t n) {
    if (addr < 0x10000ull || addr > UINT64_MAX - n) return false;
    if (!nxrt::mem::is_mapped(addr, n)) return false;
    std::memcpy(reinterpret_cast<void*>(addr), src, n);
    return true;
}

void apply_world_lod_overrides(uint64_t mb, const nxrt::extras::WorldOverrideLive& cfg) {
    if (!mb) return;

    static constexpr float kVanillaPixelRatio[4] = {0.01f, 0.007f, 0.003f, 0.001f};
    static constexpr float kVanillaShadowTbl[4] = {0.0f, 2.0f, 15.0f, 5.0f};
    static constexpr float kVanillaShadowSizeTbl[6] = {128.0f, 256.0f, 512.0f, 1024.0f, 1536.0f, 2048.0f};

    struct State {
        bool lod_checked = false;
        bool lod_verified = false;
        bool lod_dirty = false;
        bool last_lod_enable = false;
        float last_world_scale = 2.0f;

        bool shw_checked = false;
        bool shw_verified = false;
        bool shw_ro_unprotected = false;
        bool shw_dirty = false;
        bool last_shw_enable = false;
        float last_shw_scale = 1.0f;

        bool shw_sz_checked = false;
        bool shw_sz_verified = false;
        bool shw_sz_ro_unprotected = false;
        bool shw_sz_dirty = false;
        bool last_csm_enable = false;
        float last_csm_res_scale = 1.0f;

        bool logged_lod = false;
        bool logged_shw_sz = false;
    };
    static State st;

    // 1) World/Model LOD overrides (DrResMdoLodParts::PIXEL_RATIO) - RETIRED as the shipping LOD switch.
    // World-object LOD distances are owned by [xc2] draw_distance (xc2_gfx_enhance.cpp: per-instruction cull/fade
    // scaling). This table patch only moves the LOD *selection ratio*, and a mid-distance A/B showed it keeps
    // buildings and rocks visibly lower-detail than that implementation even at 4x. The slider stays at 1.00 by
    // default so the write is inert; anything above 1.00 is left for deliberate A/B debugging only.
    // Grass/foliage MpfTypeInfo.max_draw_dist is hooked directly in xc2_boot.cpp (DrMdoCtlSeamAll::update).
    if ((cfg.lod_enable && cfg.world_lod_scale > 1.001f) || st.lod_dirty) {
        if (!st.lod_checked) {
            st.lod_checked = true;
            float pr[4] = {};
            if (safe_read_bytes(mb + off301::kLodPixelRatio, pr, sizeof pr)) {
                bool ok = true;
                for (int i = 0; i < 4; ++i) {
                    if (std::fabs(pr[i] - kVanillaPixelRatio[i]) > 1e-4f) ok = false;
                }
                st.lod_verified = ok;
                if (!ok) {
                    NXLOG_W("xc2-lod", "unexpected retail 3.0.1 PIXEL_RATIO bytes; skipping world LOD writes");
                }
            }
        }
        if (st.lod_verified) {
            const float ls = std::clamp(cfg.world_lod_scale, 1.0f, 4.0f);
            const bool apply = cfg.lod_enable && ls > 1.001f;
            const bool changed = !st.lod_dirty || (apply != st.last_lod_enable) ||
                                 (apply && std::fabs(ls - st.last_world_scale) > 1e-4f);
            if (changed) {
                if (apply) {
                    const float pr[4] = {
                        kVanillaPixelRatio[0] / ls,
                        kVanillaPixelRatio[1] / ls,
                        kVanillaPixelRatio[2] / ls,
                        kVanillaPixelRatio[3] / ls,
                    };
                    safe_write_bytes(mb + off301::kLodPixelRatio, pr, sizeof pr);
                    st.lod_dirty = true;
                    if (!st.logged_lod) {
                        st.logged_lod = true;
                        NXLOG_I("xc2-lod", "LEGACY PIXEL_RATIO LOD override active: %.2fx (world LOD is owned by [xc2] draw_distance)", ls);
                    }
                } else {
                    safe_write_bytes(mb + off301::kLodPixelRatio, kVanillaPixelRatio, sizeof kVanillaPixelRatio);
                    st.lod_dirty = false;
                }
                st.last_lod_enable = apply;
                st.last_world_scale = ls;
            }
        }
    }

    // 2) Shadow cache check distance overrides (.rodata SHADOW_CHECK_RANGE_TBL)
    const bool eff_shw_enable = cfg.shadow_dist_enable || cfg.csm_enable;
    float eff_shw_scale = 1.0f;
    if (cfg.shadow_dist_enable && cfg.csm_enable) {
        eff_shw_scale = (std::max)(nxrt::extras::clamp_shadow_dist(cfg.shadow_dist_scale),
                                   nxrt::extras::clamp_shadow_dist(cfg.csm_dist_scale));
    } else if (cfg.csm_enable) {
        eff_shw_scale = nxrt::extras::clamp_shadow_dist(cfg.csm_dist_scale);
    } else if (cfg.shadow_dist_enable) {
        eff_shw_scale = nxrt::extras::clamp_shadow_dist(cfg.shadow_dist_scale);
    }
    if (eff_shw_enable || st.shw_dirty) {
        const uint64_t tbl_addr = mb + off301::kShadowCheckRangeTbl;
        if (!st.shw_checked) {
            st.shw_checked = true;
            float tbl[4] = {};
            if (safe_read_bytes(tbl_addr, tbl, sizeof tbl)) {
                bool ok = true;
                for (int i = 0; i < 4; ++i) {
                    if (std::fabs(tbl[i] - kVanillaShadowTbl[i]) > 1e-4f) ok = false;
                }
                st.shw_verified = ok;
                if (!ok) {
                    NXLOG_W("xc2-lod", "unexpected retail 3.0.1 SHADOW_CHECK_RANGE_TBL bytes; skipping shadow cache distance writes");
                }
            }
        }
        if (st.shw_verified) {
            const float sh = eff_shw_scale;
            const bool changed = !st.shw_dirty || (eff_shw_enable != st.last_shw_enable) ||
                                 (eff_shw_enable && std::fabs(sh - st.last_shw_scale) > 1e-4f);
            if (changed) {
                if (!st.shw_ro_unprotected) {
                    nxrt::mem::protect(tbl_addr, sizeof kVanillaShadowTbl, nxrt::mem::Prot::RW);
                    st.shw_ro_unprotected = true;
                }
                if (eff_shw_enable) {
                    const float tbl[4] = {
                        kVanillaShadowTbl[0],
                        kVanillaShadowTbl[1] * sh,
                        kVanillaShadowTbl[2] * sh,
                        kVanillaShadowTbl[3] * sh,
                    };
                    safe_write_bytes(tbl_addr, tbl, sizeof tbl);
                    st.shw_dirty = true;
                    NXLOG_I("xc2-lod", "Shadow cache range override active: %.2fx ([%.1f, %.1f, %.1f])",
                            sh, tbl[1], tbl[2], tbl[3]);
                } else {
                    safe_write_bytes(tbl_addr, kVanillaShadowTbl, sizeof kVanillaShadowTbl);
                    st.shw_dirty = false;
                }
                st.last_shw_enable = eff_shw_enable;
                st.last_shw_scale = sh;
            }
        }
    }

    // 3) Dynamic / character directional shadow size table (.rodata 0x0c33b98)
    if (cfg.csm_enable || st.shw_sz_dirty) {
        const uint64_t sz_addr = mb + off301::kShadowSizeTbl;
        if (!st.shw_sz_checked) {
            st.shw_sz_checked = true;
            float tbl[6] = {};
            if (safe_read_bytes(sz_addr, tbl, sizeof tbl)) {
                bool ok = true;
                for (int i = 0; i < 6; ++i) {
                    if (std::fabs(tbl[i] - kVanillaShadowSizeTbl[i]) > 1e-3f) ok = false;
                }
                st.shw_sz_verified = ok;
                if (!ok) {
                    NXLOG_W("xc2-csm", "unexpected retail 3.0.1 shadow size table bytes at 0x0c33b98; skipping");
                }
            }
        }
        if (st.shw_sz_verified) {
            const float rs = nxrt::extras::clamp_shadow_res(cfg.csm_res_scale);
            const bool changed = !st.shw_sz_dirty || (cfg.csm_enable != st.last_csm_enable) ||
                                 (cfg.csm_enable && std::fabs(rs - st.last_csm_res_scale) > 1e-3f);
            if (changed) {
                if (!st.shw_sz_ro_unprotected) {
                    nxrt::mem::protect(sz_addr, sizeof kVanillaShadowSizeTbl, nxrt::mem::Prot::RW);
                    st.shw_sz_ro_unprotected = true;
                }
                if (cfg.csm_enable) {
                    float tbl[6] = {};
                    for (int i = 0; i < 6; ++i) {
                        tbl[i] = std::clamp(std::round(kVanillaShadowSizeTbl[i] * rs / 64.0f) * 64.0f, 128.0f, 4096.0f);
                    }
                    safe_write_bytes(sz_addr, tbl, sizeof tbl);
                    st.shw_sz_dirty = true;
                    if (!st.logged_shw_sz) {
                        st.logged_shw_sz = true;
                        NXLOG_I("xc2-csm", "Dynamic directional shadow size table scaled %.2fx (1024 -> %.0f)", rs, tbl[3]);
                    }
                } else {
                    safe_write_bytes(sz_addr, kVanillaShadowSizeTbl, sizeof kVanillaShadowSizeTbl);
                    st.shw_sz_dirty = false;
                }
                st.last_csm_enable = cfg.csm_enable;
                st.last_csm_res_scale = rs;
            }
        }
    }
}

std::atomic<uint64_t> g_main_base{0};
std::atomic<int> g_mode{2};   // 2 = Beacons + 3D Ground Ribbon, 1 = Beacons Only, 0 = Off
std::atomic<int> g_color_scheme{0};  // 0 = crimson (XC3), 1 = auto, 2 = cyan
std::atomic<bool> g_toast_is_color{false};
std::atomic<bool> g_debug{false};
std::atomic<int64_t> g_toast_until_ms{0};
std::atomic<int64_t> g_reveal_start_ms{0};

struct CustomPinState {
    std::mutex mu;
    bool active = false;
    uint32_t map_id = 0;
    Vec3 pos{};
    std::string name;
    uint8_t group = 0;
    // Cached entries from latest picker query (indexed by PickerItem::id)
    struct Entry {
        Vec3 pos;
        std::string name;
        uint8_t group = 0;
        uint32_t map_id = 0;
    };
    std::vector<Entry> entries;
};

CustomPinState& custom_pin() {
    static CustomPinState s;
    return s;
}

int64_t now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

enum class MarkerKind : uint8_t {
    MainStory = 0,
    Quest     = 1,
    Battle    = 2,
    Collect   = 3,
    Pin       = 4,
};

// What the navigation follows first: the quest the player is tracking (cat 1 - the game's own tracker), then the
// main story, then anything else. Used by both the ribbon's marker order and the cross-map hint, so they cannot
// disagree with each other (issue #119).
int marker_rank(uint32_t cat, MarkerKind kind) {
    if (cat == 1) return 0;
    if (kind == MarkerKind::MainStory) return 1;
    return 2;
}

struct NavMarker {
    Vec3 pos;
    MarkerKind kind = MarkerKind::Quest;
    uint32_t cat = 0;
    uint32_t icon_id = 0;
    float dist = 0.f;
    float dy = 0.f;
};

bool read_player_pos(uint64_t mb, const Vec3& cam_tgt, Vec3& out) {
    // 1. Try GfGamePlayerFormation::s_instance -> +0x1A8 handle -> GfObjManager -> GfObj -> GfComTransform -> pos
    uint64_t form = 0;
    uint64_t handle = ~0ull;
    if (safe_read(mb + off301::kFormationSingleton, form) && form &&
        safe_read(form + 0x1a8, handle) && handle != ~0ull) {
        uint64_t mgr = 0;
        if (safe_read(mb + off301::kObjManagerSingleton, mgr) && mgr) {
            const uint64_t tbl = mgr + 0x420000ull;
            uint64_t bitmap_ptr = 0, nodes_ptr = 0;
            if (safe_read(tbl + 0x228, bitmap_ptr) && safe_read(tbl + 0x230, nodes_ptr) &&
                bitmap_ptr && nodes_ptr) {
                const uint32_t slot = static_cast<uint32_t>(handle & 0xFFFull);
                const uint32_t word_idx = static_cast<uint32_t>((handle >> 5) & 0x7Full);
                uint32_t bits = 0;
                if (safe_read(bitmap_ptr + static_cast<uint64_t>(word_idx) * 4ull, bits) &&
                    ((bits >> (handle & 31u)) & 1u) != 0u) {
                    const uint64_t node = nodes_ptr + static_cast<uint64_t>(slot) * 0x420ull;
                    uint64_t node_handle = 0;
                    uint64_t obj = 0;
                    if (safe_read(node + 0x08, node_handle) && node_handle == handle &&
                        safe_read(node + 0x18, obj) && obj) {
                        uint64_t com_tf = 0, tf_data = 0;
                        Vec3 p{};
                        if (safe_read(obj + 0x38, com_tf) && com_tf &&
                            safe_read(com_tf + 0x10, tf_data) && tf_data &&
                            safe_read(tf_data + 0x40, p) && is_finite3(p)) {
                            out = p;
                            return true;
                        }
                    }
                }
            }
        }
    }
    // 2. Fallback: camera target is always anchored near the player's chest during field exploration.
    if (is_finite3(cam_tgt) && (std::fabs(cam_tgt.x) + std::fabs(cam_tgt.y) + std::fabs(cam_tgt.z) > 1e-3f)) {
        out = cam_tgt;
        return true;
    }
    return false;
}

bool read_current_map_id(uint64_t mb, uint32_t& out_map_id) {
    uint64_t mgr = 0;
    if (!safe_read(mb + off301::kMapIdSingleton, mgr) || !mgr) return false;
    uint32_t id = 0;
    if (!safe_read(mgr + 0x0C, id)) return false;
    out_map_id = id;
    return id != 0;
}

void push_unique_marker(std::vector<NavMarker>& out, const Vec3& pos, MarkerKind kind, uint32_t cat, uint32_t icon_id) {
    if (!is_finite3(pos)) return;
    if (std::fabs(pos.x) < 1e-4f && std::fabs(pos.y) < 1e-4f && std::fabs(pos.z) < 1e-4f) return;
    for (const auto& m : out) {
        const float dx = m.pos.x - pos.x, dy = m.pos.y - pos.y, dz = m.pos.z - pos.z;
        if (dx * dx + dy * dy + dz * dz < 2.25f) return;  // deduplicate within 1.5m
    }
    if (out.size() >= 32) return;
    NavMarker nm;
    nm.pos = pos;
    nm.kind = kind;
    nm.cat = cat;
    nm.icon_id = icon_id;
    out.push_back(nm);
}

struct OffMapTarget {
    bool valid = false;
    uint32_t map_id = 0;
    uint32_t cat = 0;
    Vec3 pos{};
    bool has_pos = false;
    uint64_t vt_rva = 0;
    uint32_t target_id = 0;  // e.g. NpcID at impl+0x18 for kVtTalkNpcId
};

bool read_in_battle(uint64_t mb) {
    uint64_t ptr = 0;
    uint8_t flags = 0;
    if (!safe_read(mb + off301::kBattleSingleton, ptr) || !ptr) return false;
    if (!safe_read(ptr + 0x148ull, flags)) return false;
    return ((flags >> 1) & 1u) != 0u;
}

bool read_in_event(uint64_t mb) {
    uint64_t ptr = 0;
    uint32_t flags = 0;
    if (!safe_read(mb + off301::kEventSingleton, ptr) || !ptr) return false;
    if (!safe_read(ptr + 0x78ull, flags)) return false;
    return (flags & 2u) != 0u;
}

void collect_locators(uint64_t mb, uint32_t current_map_id, std::vector<NavMarker>& out, OffMapTarget& out_offmap) {
    out_offmap = OffMapTarget{};
    uint64_t loc_mgr = 0;
    if (!safe_read(mb + off301::kMenuLocationSingleton, loc_mgr) || !loc_mgr) return;

    // Category 4: single special/DLC locator at loc_mgr + 0x18 / +0x1A / +0x20.
    {
        uint16_t flag18 = 0;
        uint8_t cnt1a = 0;
        Vec3 p{};
        if (safe_read(loc_mgr + 0x18, flag18) && flag18 != 0 &&
            safe_read(loc_mgr + 0x1A, cnt1a) && cnt1a > 0 &&
            safe_read(loc_mgr + 0x20, p)) {
            push_unique_marker(out, p, MarkerKind::Pin, 4, 0);
        }
    }

    // Categories 0..1 ONLY:
    //   cat 0 = Active Main Story Quest (GfQuestManager::getProgressCurrentQuest(QTYPE=1))
    //   cat 1 = Active Tracked Sub/Blade Quest (GfQuestManager::getProgressCurrentQuest(QTYPE=3/2))
    // Deliberately skip cat 2 and cat 3 (cat 3 = collectOrderableLocators = unaccepted '!' quest givers).
    for (uint32_t cat = 0; cat < 2; ++cat) {
        const uint64_t cat_base = loc_mgr + 0x48ull + static_cast<uint64_t>(cat) * 0x430ull;
        uint64_t begin_ptr = 0, end_ptr = 0;
        if (!safe_read(cat_base, begin_ptr) || !safe_read(cat_base + 8, end_ptr)) continue;
        if (!begin_ptr || end_ptr <= begin_ptr) continue;
        const uint64_t span = end_ptr - begin_ptr;
        if (span > 0x20ull * 128ull) continue;  // sanity guard
        const size_t n = static_cast<size_t>(span / 0x20ull);

        for (size_t i = 0; i < n; ++i) {
            uint64_t impl = 0;
            if (!safe_read(begin_ptr + i * 0x20ull + 0x18ull, impl) || !impl) continue;

            uint64_t vt = 0;
            uint32_t icon_id = 0, map_id = 0;
            if (!safe_read(impl, vt) || !safe_read(impl + 0x0C, icon_id) || !safe_read(impl + 0x10, map_id)) continue;
            if (vt < mb) continue;
            const uint64_t vt_rva = vt - mb;

            const bool is_offmap = (current_map_id != 0 && map_id != 0 && map_id != current_map_id);
            if (is_offmap) {
                const int rank_new = marker_rank(cat, cat == 0 ? MarkerKind::MainStory : MarkerKind::Quest);
                const int rank_old = marker_rank(out_offmap.cat, out_offmap.cat == 0 ? MarkerKind::MainStory : MarkerKind::Quest);
                if (!out_offmap.valid || rank_new < rank_old) {
                    out_offmap.valid = true;
                    out_offmap.map_id = map_id;
                    out_offmap.cat = cat;
                    out_offmap.has_pos = false;
                    out_offmap.vt_rva = vt_rva;
                    out_offmap.target_id = 0;
                    if (vt_rva == off301::kVtTalkNpcId) {
                        safe_read(impl + 0x18ull, out_offmap.target_id);
                    }
                    // Try to extract 3D target coordinates even for off-map locators (active flag may be 0 while off-map).
                    Vec3 p{};
                    uint32_t cnt = 0;
                    if ((vt_rva == off301::kVtReach || vt_rva == off301::kVtTalkNpcId || vt_rva == off301::kVtGimmick) &&
                        safe_read(impl + 0x20, p) && is_finite3(p)) {
                        out_offmap.pos = p; out_offmap.has_pos = true;
                    } else if ((vt_rva == off301::kVtTbox || vt_rva == off301::kVtEventPreorder || vt_rva == off301::kVtPreciousPreorder) &&
                               safe_read(impl + 0x60, p) && is_finite3(p)) {
                        out_offmap.pos = p; out_offmap.has_pos = true;
                    } else if (vt_rva == off301::kVtBatEnemyId && safe_read(impl + 0x930, cnt) && cnt > 0 && safe_read(impl + 0x830, p) && is_finite3(p)) {
                        out_offmap.pos = p; out_offmap.has_pos = true;
                    } else if (vt_rva == off301::kVtBatEnemyGroup && safe_read(impl + 0x160, cnt) && cnt > 0 && safe_read(impl + 0x060, p) && is_finite3(p)) {
                        out_offmap.pos = p; out_offmap.has_pos = true;
                    } else if ((vt_rva == off301::kVtBatEnemySpecies || vt_rva == off301::kVtDlcArr1 || vt_rva == off301::kVtDlcArr2) &&
                               safe_read(impl + 0x120, cnt) && cnt > 0 && safe_read(impl + 0x020, p) && is_finite3(p)) {
                        out_offmap.pos = p; out_offmap.has_pos = true;
                    } else if (vt_rva == off301::kVtTalkDummyGroup && safe_read(impl + 0x0D0, cnt) && cnt > 0 && safe_read(impl + 0x040, p) && is_finite3(p)) {
                        out_offmap.pos = p; out_offmap.has_pos = true;
                    } else if (vt_rva == off301::kVtPrecious && safe_read(impl + 0x530, cnt) && cnt > 0 && safe_read(impl + 0x430, p) && is_finite3(p)) {
                        out_offmap.pos = p; out_offmap.has_pos = true;
                    }
                    if (out_offmap.has_pos && std::fabs(out_offmap.pos.x) + std::fabs(out_offmap.pos.y) + std::fabs(out_offmap.pos.z) < 0.1f) {
                        out_offmap.has_pos = false;
                    }
                }
                continue;
            }

            auto default_kind = [&](MarkerKind fallback) -> MarkerKind {
                if (cat == 0) return MarkerKind::MainStory;
                return fallback;
            };

            auto read_single = [&](uint64_t active_off, uint64_t pos_off, MarkerKind kind) {
                uint8_t active = 0;
                Vec3 p{};
                if (safe_read(impl + active_off, active) && active != 0 && safe_read(impl + pos_off, p)) {
                    push_unique_marker(out, p, default_kind(kind), cat, icon_id);
                }
            };

            auto read_array = [&](uint64_t arr_off, uint64_t cnt_off, MarkerKind kind) {
                uint32_t cnt = 0;
                if (!safe_read(impl + cnt_off, cnt) || cnt == 0) return;
                cnt = std::min<uint32_t>(cnt, 16u);
                for (uint32_t k = 0; k < cnt; ++k) {
                    Vec3 p{};
                    if (safe_read(impl + arr_off + static_cast<uint64_t>(k) * 16ull, p)) {
                        push_unique_marker(out, p, default_kind(kind), cat, icon_id);
                    }
                }
            };

            switch (vt_rva) {
                case off301::kVtReach:
                    read_single(0x18, 0x20, MarkerKind::Quest);
                    break;
                case off301::kVtTalkNpcId:
                    read_single(0x1A, 0x20, MarkerKind::Quest);
                    break;
                case off301::kVtGimmick:
                    read_single(0x1A, 0x20, MarkerKind::Collect);
                    break;
                case off301::kVtTbox:
                case off301::kVtEventPreorder:
                case off301::kVtPreciousPreorder:
                    read_single(0x58, 0x60, MarkerKind::Collect);
                    break;
                case off301::kVtBatEnemyId:
                    read_array(0x830, 0x930, MarkerKind::Battle);
                    break;
                case off301::kVtBatEnemyGroup:
                    read_array(0x060, 0x160, MarkerKind::Battle);
                    break;
                case off301::kVtBatEnemySpecies:
                    read_array(0x020, 0x120, MarkerKind::Battle);
                    break;
                case off301::kVtTalkDummyGroup:
                    read_array(0x040, 0x0D0, MarkerKind::Quest);
                    break;
                case off301::kVtPrecious:
                    read_array(0x430, 0x530, MarkerKind::Collect);
                    break;
                case off301::kVtDlcArr1:
                case off301::kVtDlcArr2:
                    read_array(0x020, 0x120, MarkerKind::Quest);
                    break;
                default:
                    break;
            }
        }
    }
}

struct LandmarkInfo {
    Vec3 pos;
    uint32_t bdat_id = 0;
    uint64_t pop_bdat_fp = 0;  // maXXa_FLD_LandmarkPop BDAT table in guest memory
    uint8_t category = 0;
};

// Minimal read-only BDAT v2 column lookup on already-decrypted in-memory guest tables.
bool bdat_find_column(uint64_t tbl, const char* col_name, uint16_t& out_val_off, uint8_t& out_type) {
    uint32_t magic = 0;
    if (!safe_read(tbl, magic) || magic != 0x54414442u) return false;  // 'BDAT'
    uint16_t bucket_off = 0, bucket_n = 0;
    if (!safe_read(tbl + 0x0A, bucket_off) || !safe_read(tbl + 0x0C, bucket_n) || bucket_n == 0 || bucket_n > 256) {
        return false;
    }

    // Walk all buckets (small table, immune to hash edge cases).
    for (uint16_t b = 0; b < bucket_n; ++b) {
        uint16_t e = 0;
        if (!safe_read(tbl + bucket_off + static_cast<uint64_t>(b) * 2ull, e)) continue;
        for (int guard = 0; guard < 64 && e != 0; ++guard) {
            uint16_t desc = 0, nxt = 0, name_off = 0;
            if (!safe_read(tbl + e, desc) || !safe_read(tbl + e + 2, nxt) || !safe_read(tbl + e + 4, name_off)) break;
            char buf[64] = {};
            if (safe_read_bytes(tbl + name_off, buf, sizeof(buf) - 1)) {
                buf[sizeof(buf) - 1] = '\0';
                if (std::strcmp(buf, col_name) == 0) {
                    uint8_t typ = 0;
                    uint16_t voff = 0;
                    if (!safe_read(tbl + desc + 1, typ) || !safe_read(tbl + desc + 2, voff)) return false;
                    out_type = typ;
                    out_val_off = voff;
                    return true;
                }
            }
            e = nxt;
        }
    }
    return false;
}

bool bdat_row_addr(uint64_t tbl, uint32_t row_id, uint64_t& out_row) {
    uint16_t row_sz = 0, row_off = 0, row_cnt = 0, id_top = 0;
    if (!safe_read(tbl + 0x08, row_sz) || !safe_read(tbl + 0x0E, row_off) ||
        !safe_read(tbl + 0x10, row_cnt) || !safe_read(tbl + 0x12, id_top)) return false;
    if (row_id < id_top || row_id >= static_cast<uint32_t>(id_top) + row_cnt) return false;
    out_row = tbl + row_off + static_cast<uint64_t>(row_id - id_top) * row_sz;
    return true;
}

struct BdatTableView {
    uint64_t tbl = 0;
    uint16_t row_sz = 0, row_off = 0, row_cnt = 0, id_top = 0;
    uint64_t tbl_end = 0;
    bool valid = false;
};

struct BdatCol {
    uint16_t voff = 0;
    uint8_t typ = 0;
    bool valid = false;
};

BdatTableView bdat_open_view(uint64_t tbl) {
    BdatTableView v;
    if (!tbl) return v;
    uint32_t magic = 0;
    if (!safe_read(tbl, magic) || magic != 0x54414442u) return v;
    if (!safe_read(tbl + 0x08, v.row_sz) || !safe_read(tbl + 0x0E, v.row_off) ||
        !safe_read(tbl + 0x10, v.row_cnt) || !safe_read(tbl + 0x12, v.id_top)) return v;
    uint32_t str_tbl_off = 0, str_tbl_sz = 0;
    if (safe_read(tbl + 0x18, str_tbl_off) && safe_read(tbl + 0x1C, str_tbl_sz)) {
        const uint64_t end = static_cast<uint64_t>(str_tbl_off) + static_cast<uint64_t>(str_tbl_sz);
        if (end >= 0x20ull && end <= 64ull * 1024ull * 1024ull) v.tbl_end = end;
    }
    v.tbl = tbl;
    v.valid = true;
    return v;
}

BdatCol bdat_resolve_col(uint64_t tbl, const char* col_name) {
    BdatCol c;
    if (!tbl || !col_name) return c;
    c.valid = bdat_find_column(tbl, col_name, c.voff, c.typ);
    return c;
}

bool bdat_view_row(const BdatTableView& v, uint32_t row_id, uint64_t& out_row) {
    if (!v.valid || row_id < v.id_top || row_id >= static_cast<uint32_t>(v.id_top) + v.row_cnt) return false;
    out_row = v.tbl + v.row_off + static_cast<uint64_t>(row_id - v.id_top) * v.row_sz;
    return true;
}

bool bdat_view_read_uint(const BdatTableView& v, const BdatCol& col, uint32_t row_id, uint32_t& out_val) {
    if (!col.valid) return false;
    uint64_t row = 0;
    if (!bdat_view_row(v, row_id, row)) return false;
    if (col.typ == 1 || col.typ == 4) {
        uint8_t val = 0;
        if (!safe_read(row + col.voff, val)) return false;
        out_val = val;
        return true;
    }
    if (col.typ == 2 || col.typ == 5) {
        uint16_t val = 0;
        if (!safe_read(row + col.voff, val)) return false;
        out_val = val;
        return true;
    }
    uint32_t val = 0;
    if (!safe_read(row + col.voff, val)) return false;
    out_val = val;
    return true;
}

bool bdat_view_read_string(const BdatTableView& v, const BdatCol& col, uint32_t row_id, char* out, size_t out_n) {
    if (!v.valid || !col.valid || v.tbl_end == 0 || !out || out_n < 2) return false;
    out[0] = '\0';
    uint64_t row = 0;
    if (!bdat_view_row(v, row_id, row)) return false;
    uint32_t str_off = 0;
    if (!safe_read(row + col.voff, str_off) || str_off == 0 || str_off >= v.tbl_end) return false;
    const size_t max_read = static_cast<size_t>(std::min<uint64_t>(out_n - 1, v.tbl_end - str_off));
    if (max_read == 0 || !safe_read_bytes(v.tbl + str_off, out, max_read)) return false;
    out[max_read] = '\0';
    for (size_t i = 0; out[i]; ++i) {
        if (out[i] == '\n' || out[i] == '\r') out[i] = ' ';
    }
    return out[0] != '\0';
}

bool bdat_read_uint(uint64_t tbl, uint32_t row_id, const char* col_name, uint32_t& out_val) {
    uint16_t voff = 0;
    uint8_t typ = 0;
    uint64_t row = 0;
    if (!bdat_find_column(tbl, col_name, voff, typ) || !bdat_row_addr(tbl, row_id, row)) return false;
    // BDAT v2 types: 1=u8, 2=u16, 3=u32, 4=i8, 5=i16, 6=i32, 7=str_off(u32), 8=f32.
    if (typ == 1 || typ == 4) {
        uint8_t v = 0;
        if (!safe_read(row + voff, v)) return false;
        out_val = v;
        return true;
    }
    if (typ == 2 || typ == 5) {
        uint16_t v = 0;
        if (!safe_read(row + voff, v)) return false;
        out_val = v;
        return true;
    }
    uint32_t v = 0;
    if (!safe_read(row + voff, v)) return false;
    out_val = v;
    return true;
}

bool read_landmark_localized_name(uint64_t mb, const LandmarkInfo& lm, char* out, size_t out_n) {
    if (!out || out_n < 2 || !lm.pop_bdat_fp || lm.bdat_id == 0) return false;
    out[0] = '\0';

    // 1. Read MSGID from map's FLD_LandmarkPop table.
    uint32_t msg_id = 0;
    if (!bdat_read_uint(lm.pop_bdat_fp, lm.bdat_id, "MSGID", msg_id) || msg_id == 0) return false;

    // 2. Read active language's fld_landmark message BDAT table pointer from GfDataBdat::s_instance[443].
    uint64_t bdat_mgr = 0, msg_tbl = 0;
    if (!safe_read(mb + off301::kDataBdatSingleton, bdat_mgr) || !bdat_mgr) return false;
    if (!safe_read(bdat_mgr + 0x10ull + static_cast<uint64_t>(off301::kBdatIdxFldLandmarkMsg) * 8ull, msg_tbl) || !msg_tbl) {
        return false;
    }

    // 3. Look up "name" string offset in fld_landmark (already decrypted in guest memory, in the game's active language).
    uint16_t voff = 0;
    uint8_t typ = 0;
    uint64_t row = 0;
    uint32_t str_tbl_off = 0, str_tbl_sz = 0, str_off = 0;
    if (!safe_read(msg_tbl + 0x18, str_tbl_off) || !safe_read(msg_tbl + 0x1C, str_tbl_sz)) return false;
    const uint64_t tbl_end = static_cast<uint64_t>(str_tbl_off) + static_cast<uint64_t>(str_tbl_sz);
    if (tbl_end < 0x20ull || tbl_end > 64ull * 1024ull * 1024ull) return false;
    if (!bdat_find_column(msg_tbl, "name", voff, typ) || !bdat_row_addr(msg_tbl, msg_id, row)) return false;
    if (!safe_read(row + voff, str_off) || str_off == 0 || str_off >= tbl_end) return false;

    const size_t max_read = static_cast<size_t>(std::min<uint64_t>(out_n - 1, tbl_end - str_off));
    if (max_read == 0 || !safe_read_bytes(msg_tbl + str_off, out, max_read)) return false;
    out[max_read] = '\0';
    for (size_t i = 0; out[i]; ++i) {
        if (out[i] == '\n' || out[i] == '\r') out[i] = ' ';
    }
    return out[0] != '\0';
}

bool read_map_resource_name(uint64_t mb, uint32_t map_id, char* out, size_t out_n) {
    if (!out || out_n < 2 || map_id == 0) return false;
    out[0] = '\0';
    uint64_t bdat_mgr = 0, map_tbl = 0;
    if (!safe_read(mb + off301::kDataBdatSingleton, bdat_mgr) || !bdat_mgr) return false;
    if (!safe_read(bdat_mgr + 0x10ull + static_cast<uint64_t>(off301::kBdatIdxFldMapList) * 8ull, map_tbl) || !map_tbl) {
        return false;
    }
    uint16_t voff = 0;
    uint8_t typ = 0;
    uint64_t row = 0;
    uint32_t str_tbl_off = 0, str_tbl_sz = 0, str_off = 0;
    if (!safe_read(map_tbl + 0x18, str_tbl_off) || !safe_read(map_tbl + 0x1C, str_tbl_sz)) return false;
    const uint64_t tbl_end = static_cast<uint64_t>(str_tbl_off) + static_cast<uint64_t>(str_tbl_sz);
    if (tbl_end < 0x20ull || tbl_end > 64ull * 1024ull * 1024ull) return false;
    if (!bdat_find_column(map_tbl, "resource", voff, typ) || !bdat_row_addr(map_tbl, map_id, row)) return false;
    if (!safe_read(row + voff, str_off) || str_off == 0 || str_off >= tbl_end) return false;
    const size_t max_read = static_cast<size_t>(std::min<uint64_t>(out_n - 1, tbl_end - str_off));
    if (max_read == 0 || !safe_read_bytes(map_tbl + str_off, out, max_read)) return false;
    out[max_read] = '\0';
    return out[0] != '\0';
}

uint64_t bdat_find_table_by_name(uint64_t mb, const char* target_name) {
    uint64_t bdat_mgr = 0;
    if (!safe_read(mb + off301::kDataBdatSingleton, bdat_mgr) || !bdat_mgr) return 0;
    for (uint32_t i = 0; i < 1024u; ++i) {
        uint64_t tbl = 0;
        if (!safe_read(bdat_mgr + 0x10ull + static_cast<uint64_t>(i) * 8ull, tbl) || !tbl) continue;
        uint32_t magic = 0;
        uint16_t name_off = 0;
        if (!safe_read(tbl, magic) || magic != 0x54414442u || !safe_read(tbl + 0x06ull, name_off) || name_off < 0x18u) continue;
        char nm[64] = {};
        if (safe_read_bytes(tbl + name_off, nm, sizeof(nm) - 1)) {
            nm[sizeof(nm) - 1] = '\0';
            if (std::strcmp(nm, target_name) == 0) return tbl;
        }
    }
    return 0;
}

bool bdat_read_string(uint64_t tbl, uint32_t row_id, const char* col_name, char* out, size_t out_n) {
    if (!tbl || !out || out_n < 2) return false;
    out[0] = '\0';
    uint16_t voff = 0;
    uint8_t typ = 0;
    uint64_t row = 0;
    uint32_t str_tbl_off = 0, str_tbl_sz = 0, str_off = 0;
    if (!safe_read(tbl + 0x18, str_tbl_off) || !safe_read(tbl + 0x1C, str_tbl_sz)) return false;
    const uint64_t tbl_end = static_cast<uint64_t>(str_tbl_off) + static_cast<uint64_t>(str_tbl_sz);
    if (tbl_end < 0x20ull || tbl_end > 64ull * 1024ull * 1024ull) return false;
    if (!bdat_find_column(tbl, col_name, voff, typ) || !bdat_row_addr(tbl, row_id, row)) return false;
    if (!safe_read(row + voff, str_off) || str_off == 0 || str_off >= tbl_end) return false;
    const size_t max_read = static_cast<size_t>(std::min<uint64_t>(out_n - 1, tbl_end - str_off));
    if (max_read == 0 || !safe_read_bytes(tbl + str_off, out, max_read)) return false;
    out[max_read] = '\0';
    for (size_t i = 0; out[i]; ++i) {
        if (out[i] == '\n' || out[i] == '\r') out[i] = ' ';
    }
    return out[0] != '\0';
}

// Resolve full 3-level localized Skip-Travel breadcrumb for an off-map objective:
//   Level 1 (out_map): Titan / Big Map  (FLD_maplist.nameID -> fld_mapinfo [444])
//   Level 2 (out_sub): Sub-area / Floor (nearest landmark.menuGroup -> MNU_MapGroup.disp_name -> fld_mapinfo [444])
//   Level 3 (out_lm):  Bottom-most nearest Skip-Travel Landmark (landmark.MSGID -> fld_landmark [443])
void resolve_cross_map_hint(uint64_t mb, const OffMapTarget& offmap,
                            char* out_map, size_t map_n,
                            char* out_sub, size_t sub_n,
                            char* out_lm, size_t lm_n) {
    out_map[0] = '\0';
    out_sub[0] = '\0';
    out_lm[0] = '\0';
    if (!offmap.valid || offmap.map_id == 0) return;

    // Lightweight cache so per-frame HUD rendering does zero archive/BDAT work after first resolution.
    struct Cache {
        uint32_t map_id = 0;
        uint64_t vt_rva = 0;
        uint32_t target_id = 0;
        bool has_pos = false;
        int32_t qx = 0, qy = 0, qz = 0;
        std::string map_s, sub_s, lm_s;
    };
    static Cache s_cache;
    const int32_t qx = offmap.has_pos ? static_cast<int32_t>(std::lround(offmap.pos.x)) : 0;
    const int32_t qy = offmap.has_pos ? static_cast<int32_t>(std::lround(offmap.pos.y)) : 0;
    const int32_t qz = offmap.has_pos ? static_cast<int32_t>(std::lround(offmap.pos.z)) : 0;
    if (s_cache.map_id == offmap.map_id && s_cache.vt_rva == offmap.vt_rva &&
        s_cache.target_id == offmap.target_id && s_cache.has_pos == offmap.has_pos &&
        s_cache.qx == qx && s_cache.qy == qy && s_cache.qz == qz && !s_cache.map_s.empty()) {
        std::snprintf(out_map, map_n, "%s", s_cache.map_s.c_str());
        std::snprintf(out_sub, sub_n, "%s", s_cache.sub_s.c_str());
        std::snprintf(out_lm,  lm_n,  "%s", s_cache.lm_s.c_str());
        return;
    }

    uint64_t bdat_mgr = 0, map_tbl = 0, lm_msg_tbl = 0, map_msg_tbl = 0;
    if (!safe_read(mb + off301::kDataBdatSingleton, bdat_mgr) || !bdat_mgr) return;
    safe_read(bdat_mgr + 0x10ull + static_cast<uint64_t>(off301::kBdatIdxFldMapList) * 8ull, map_tbl);
    safe_read(bdat_mgr + 0x10ull + static_cast<uint64_t>(off301::kBdatIdxFldLandmarkMsg) * 8ull, lm_msg_tbl);
    safe_read(bdat_mgr + 0x10ull + static_cast<uint64_t>(off301::kBdatIdxFldMapInfoMsg) * 8ull, map_msg_tbl);
    if (!map_tbl) return;

    // 1. Level-1 localized Titan/Map name: FLD_maplist.nameID -> fld_mapinfo [444]
    if (map_msg_tbl) {
        uint32_t map_name_id = 0;
        if (bdat_read_uint(map_tbl, offmap.map_id, "nameID", map_name_id) && map_name_id > 0) {
            bdat_read_string(map_msg_tbl, map_name_id, "name", out_map, map_n);
        }
    }

    char res[32] = {};
    if (!read_map_resource_name(mb, offmap.map_id, res, sizeof res)) return;
    if (out_map[0] == '\0') std::snprintf(out_map, map_n, "%s", res);

    // 2. Resolve target 3D position on target map (direct pos on locator, or NpcID -> _FLD_NpcPop + _npc.lvb).
    NavVec3 tgt_pos{offmap.pos.x, offmap.pos.y, offmap.pos.z};
    bool has_tgt_pos = offmap.has_pos;
    if (!has_tgt_pos && offmap.vt_rva == off301::kVtTalkNpcId && offmap.target_id > 0) {
        has_tgt_pos = mesh_find_offmap_npc_pos(res, offmap.target_id, tgt_pos);
    }

    // 3. Find nearest Skip-Travel Landmark (category <= 1) on target map -> Level-3 & Level-2 localized names.
    if (has_tgt_pos && lm_msg_tbl) {
        std::vector<OffMapLandmark> lms;
        if (mesh_get_offmap_landmarks(res, lms) && !lms.empty()) {
            const OffMapLandmark* best = nullptr;
            float best_d2 = 1e30f;
            for (const auto& lm : lms) {
                const float dx = lm.pos.x - tgt_pos.x;
                const float dy = lm.pos.y - tgt_pos.y;
                const float dz = lm.pos.z - tgt_pos.z;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best = &lm;
                }
            }
            if (best && best->msg_id > 0) {
                // Level-3: bottom-most Skip-Travel landmark name
                bdat_read_string(lm_msg_tbl, best->msg_id, "name", out_lm, lm_n);

                // Level-2: Skip-Travel sub-area group (MNU_MapGroup.disp_name -> mnu_map_level_name_ms),
                // with fallback to MNU_MapInfo.disp_name if group name is missing or identical to Level-1.
                static uint64_t s_mnu_grp = 0;
                static uint64_t s_mnu_info = 0;
                static uint64_t s_level_msg = 0;
                static bool s_mnu_probed = false;
                if (!s_mnu_probed) {
                    s_mnu_probed = true;
                    s_mnu_grp   = bdat_find_table_by_name(mb, "MNU_MapGroup");
                    s_mnu_info  = bdat_find_table_by_name(mb, "MNU_MapInfo");
                    s_level_msg = bdat_find_table_by_name(mb, "mnu_map_level_name_ms");
                }
                if (s_level_msg) {
                    uint32_t sub_disp = 0;
                    if (s_mnu_grp && best->menu_group > 0 &&
                        bdat_read_uint(s_mnu_grp, best->menu_group, "disp_name", sub_disp) && sub_disp > 0) {
                        bdat_read_string(s_level_msg, sub_disp, "name", out_sub, sub_n);
                    }
                    if ((out_sub[0] == '\0' || std::strcmp(out_sub, out_map) == 0) &&
                        s_mnu_info && best->menu_map_image > 0 &&
                        bdat_read_uint(s_mnu_info, best->menu_map_image, "disp_name", sub_disp) && sub_disp > 0) {
                        bdat_read_string(s_level_msg, sub_disp, "name", out_sub, sub_n);
                    }
                    // Deduplicate if Level-2 is still identical to Level-1 or Level-3
                    if (std::strcmp(out_sub, out_map) == 0 || std::strcmp(out_sub, out_lm) == 0) {
                        out_sub[0] = '\0';
                    }
                }
            }
        }
    }

    s_cache.map_id = offmap.map_id;
    s_cache.vt_rva = offmap.vt_rva;
    s_cache.target_id = offmap.target_id;
    s_cache.has_pos = offmap.has_pos;
    s_cache.qx = qx;
    s_cache.qy = qy;
    s_cache.qz = qz;
    s_cache.map_s = out_map;
    s_cache.sub_s = out_sub;
    s_cache.lm_s  = out_lm;
    NXLOG_I(kTag, "cross-map skip-travel: map_id=%u (%s) -> '%s' > '%s' > '%s'",
            offmap.map_id, res, out_map, out_sub, out_lm);
}

void collect_landmarks(uint64_t mb, std::vector<LandmarkInfo>& out) {
    uint64_t gmk_mgr = 0;
    if (!safe_read(mb + off301::kGmkManagerSingleton, gmk_mgr) || !gmk_mgr) return;
    uint64_t set_begin = 0, set_end = 0;
    if (!safe_read(gmk_mgr + 0xF358ull, set_begin) || !safe_read(gmk_mgr + 0xF360ull, set_end)) return;
    if (!set_begin || set_end <= set_begin) return;
    const size_t set_n = std::min<size_t>(static_cast<size_t>((set_end - set_begin) / 8ull), 64u);

    for (size_t s = 0; s < set_n; ++s) {
        uint64_t gmk_set = 0;
        if (!safe_read(set_begin + s * 8ull, gmk_set) || !gmk_set) continue;
        // Scan GmkSet::m_lists[] at +0x1B8 for the 'LDMK' (GmkLandmark) list.
        for (size_t t = 0; t < 48u; ++t) {
            uint64_t list = 0;
            if (!safe_read(gmk_set + 0x1B8ull + t * 8ull, list) || !list) continue;
            uint64_t hdr_ptr = 0;
            uint32_t fourcc = 0;
            if (!safe_read(list + 0x1A0ull, hdr_ptr) || !hdr_ptr || !safe_read(hdr_ptr, fourcc) ||
                fourcc != off301::kFourCcLdmk) {
                continue;
            }
            uint64_t pop_bdat_fp = 0;
            safe_read(list + 0x1B8ull, pop_bdat_fp);  // TGmkList<GmkLandmark>::getBindedBdatFp()
            uint64_t lm_begin = 0, lm_end = 0;
            if (!safe_read(list + 0x1F0ull, lm_begin) || !safe_read(list + 0x1F8ull, lm_end)) continue;
            if (!lm_begin || lm_end <= lm_begin) continue;
            const size_t lm_n = std::min<size_t>(static_cast<size_t>((lm_end - lm_begin) / 0x100ull), 256u);
            for (size_t i = 0; i < lm_n; ++i) {
                const uint64_t lm = lm_begin + i * 0x100ull;
                uint64_t bdat_info = 0;
                uint64_t tf_ptr = 0;
                uint32_t bdat_id = 0;
                uint8_t cat = 0xFF;
                Vec3 pos{};
                if (safe_read(lm + 0x30ull, bdat_info) && bdat_info &&
                    safe_read(bdat_info + 0x02ull, cat) && cat <= 1u &&
                    safe_read(lm + 0x10ull, tf_ptr) && tf_ptr &&
                    safe_read(tf_ptr + 0x00ull, pos) && is_finite3(pos)) {
                    safe_read(lm + 0x38ull, bdat_id);
                    out.push_back({pos, bdat_id, pop_bdat_fp, cat});
                }
            }
            break;  // at most one LDMK list per GmkSet
        }
    }
}

struct NpcInfo {
    Vec3 pos;
    std::string name;
};

bool has_utf8_kana(const char* s) {
    if (!s) return false;
    const auto* p = reinterpret_cast<const unsigned char*>(s);
    while (*p) {
        // UTF-8 Hiragana (U+3040..U+309F: E3 81 80..E3 82 9F) & Katakana (U+30A0..U+30FF: E3 82 A0..E3 83 BF)
        if (p[0] == 0xE3 && (p[1] == 0x81 || p[1] == 0x82 || p[1] == 0x83) && p[2] >= 0x80) {
            if (!(p[1] == 0x81 && p[2] < 0x80)) return true;
        }
        ++p;
    }
    return false;
}

bool is_debug_or_placeholder_npc_name(const char* s, bool ui_is_japanese) {
    if (!s || !s[0]) return true;
    if (std::strcmp(s, "？？？") == 0 || std::strcmp(s, "???") == 0) return true;
    // Skip internal quest/dev tags like "NQ1017_...", "（仮）", "（テスト..."
    if (s[0] == 'N' && s[1] == 'Q' && s[2] >= '0' && s[2] <= '9') return true;
    if (std::strstr(s, "（仮）") || std::strstr(s, "(仮)") || std::strstr(s, "テスト")) return true;
    if (!ui_is_japanese && has_utf8_kana(s)) return true;
    return false;
}

bool detect_ui_is_japanese(uint64_t mb) {
    static int s_cached = -1;
    if (s_cached >= 0) return s_cached == 1;
    uint64_t bdat_mgr = 0, map_msg_tbl = 0;
    if (!safe_read(mb + off301::kDataBdatSingleton, bdat_mgr) || !bdat_mgr) return false;
    if (!safe_read(bdat_mgr + 0x10ull + static_cast<uint64_t>(off301::kBdatIdxFldMapInfoMsg) * 8ull, map_msg_tbl) || !map_msg_tbl) {
        return false;
    }
    int kana_hits = 0, total = 0;
    for (uint32_t id = 1; id <= 30 && total < 8; ++id) {
        char buf[64] = {};
        if (bdat_read_string(map_msg_tbl, id, "name", buf, sizeof buf)) {
            ++total;
            if (has_utf8_kana(buf)) ++kana_hits;
        }
    }
    if (total > 0) s_cached = (kana_hits * 2 >= total) ? 1 : 0;
    return s_cached == 1;
}

void collect_npcs(uint64_t mb, std::vector<NpcInfo>& out) {
    uint64_t gmk_mgr = 0;
    if (!safe_read(mb + off301::kGmkManagerSingleton, gmk_mgr) || !gmk_mgr) return;

    uint64_t bdat_mgr = 0, npc_msg_tbl = 0;
    if (!safe_read(mb + off301::kDataBdatSingleton, bdat_mgr) || !bdat_mgr) return;
    safe_read(bdat_mgr + 0x10ull + static_cast<uint64_t>(off301::kBdatIdxFldNpcNameMsg) * 8ull, npc_msg_tbl);
    if (!npc_msg_tbl) return;

    static uint64_t s_npc_list_tbl = 0;
    static bool s_npc_list_probed = false;
    if (!s_npc_list_probed) {
        s_npc_list_probed = true;
        s_npc_list_tbl = bdat_find_table_by_name(mb, "RSC_NpcList");
        if (!s_npc_list_tbl) s_npc_list_tbl = bdat_find_table_by_name(mb, "FLD_NpcList");
    }
    if (!s_npc_list_tbl) return;

    // Hoist table headers and column descriptors out of per-NPC loops (each bdat_find_column
    // walks up to 256 buckets via safe_read -> g_heap_mu).
    const BdatTableView npc_list_view = bdat_open_view(s_npc_list_tbl);
    const BdatCol npc_list_name_col = bdat_resolve_col(s_npc_list_tbl, "Name");
    const BdatTableView npc_msg_view = bdat_open_view(npc_msg_tbl);
    const BdatCol npc_msg_name_col = bdat_resolve_col(npc_msg_tbl, "name");
    if (!npc_list_view.valid || !npc_list_name_col.valid || !npc_msg_view.valid || !npc_msg_name_col.valid) return;

    const bool ui_is_jp = detect_ui_is_japanese(mb);

    uint64_t set_begin = 0, set_end = 0;
    if (!safe_read(gmk_mgr + 0xF358ull, set_begin) || !safe_read(gmk_mgr + 0xF360ull, set_end)) return;
    if (!set_begin || set_end <= set_begin) return;
    const size_t set_n = std::min<size_t>(static_cast<size_t>((set_end - set_begin) / 8ull), 64u);

    for (size_t si = 0; si < set_n; ++si) {
        uint64_t gmk_set = 0;
        if (!safe_read(set_begin + si * 8ull, gmk_set) || !gmk_set) continue;
        for (uint32_t li = 0; li < 64u; ++li) {
            uint64_t glist = 0;
            if (!safe_read(gmk_set + 0x1B8ull + static_cast<uint64_t>(li) * 8ull, glist) || !glist) continue;
            uint64_t fcc_ptr = 0;
            uint32_t fcc = 0;
            if (!safe_read(glist + 0x1A0ull, fcc_ptr) || !fcc_ptr || !safe_read(fcc_ptr, fcc)) continue;
            uint64_t stride = 0;
            if (fcc == off301::kFourCcNpc) stride = 0x70ull;
            else if (fcc == off301::kFourCcRnpc) stride = 0xA0ull;
            else continue;

            uint64_t pop_bdat_fp = 0, inst_begin = 0, inst_end = 0;
            safe_read(glist + 0x1B8ull, pop_bdat_fp);
            if (!pop_bdat_fp) continue;
            if (!safe_read(glist + 0x1F0ull, inst_begin) || !safe_read(glist + 0x1F8ull, inst_end)) continue;
            if (!inst_begin || inst_end <= inst_begin) continue;
            const size_t inst_n = std::min<size_t>(static_cast<size_t>((inst_end - inst_begin) / stride), 512u);

            const BdatTableView pop_view = bdat_open_view(pop_bdat_fp);
            if (!pop_view.valid) continue;
            const BdatCol talkable_col = bdat_resolve_col(pop_bdat_fp, "Talkable");
            BdatCol npc_id_col;
            const char* id_cols[] = {"NpcID", "NPCID", "npc_id", "NpcId", "ID"};
            for (const char* col : id_cols) {
                npc_id_col = bdat_resolve_col(pop_bdat_fp, col);
                if (npc_id_col.valid) break;
            }
            if (!npc_id_col.valid) continue;

            for (size_t k = 0; k < inst_n; ++k) {
                const uint64_t npc = inst_begin + k * stride;
                uint64_t tf_ptr = 0;
                uint32_t bdat_id = 0;
                Vec3 pos{};
                if (!safe_read(npc + 0x10ull, tf_ptr) || !tf_ptr ||
                    !safe_read(tf_ptr + 0x00ull, pos) || !is_finite3(pos)) continue;
                if (std::fabs(pos.x) + std::fabs(pos.y) + std::fabs(pos.z) < 0.1f) continue;
                safe_read(npc + 0x38ull, bdat_id);
                if (bdat_id == 0) continue;

                // Skip non-talkable background/dummy crowd NPCs if Talkable column is present and 0.
                uint32_t talkable = 1;
                if (talkable_col.valid && bdat_view_read_uint(pop_view, talkable_col, bdat_id, talkable) && talkable == 0) {
                    continue;
                }
                // NpcID in map's FLD_NpcPop -> RSC_NpcList.Name -> fld_npcname[445]
                uint32_t npc_id = 0;
                if (!bdat_view_read_uint(pop_view, npc_id_col, bdat_id, npc_id) || npc_id == 0) continue;
                uint32_t name_id = 0;
                if (!bdat_view_read_uint(npc_list_view, npc_list_name_col, npc_id, name_id) || name_id == 0) continue;
                char nm[96] = {};
                if (!bdat_view_read_string(npc_msg_view, npc_msg_name_col, name_id, nm, sizeof nm)) continue;
                if (is_debug_or_placeholder_npc_name(nm, ui_is_jp)) continue;

                // Deduplicate identical NPCs within 3m
                bool dup = false;
                for (const auto& ex : out) {
                    if (ex.name == nm) {
                        const float dx = ex.pos.x - pos.x, dy = ex.pos.y - pos.y, dz = ex.pos.z - pos.z;
                        if (dx * dx + dy * dy + dz * dz < 9.0f) { dup = true; break; }
                    }
                }
                if (!dup) out.push_back({pos, nm});
                if (out.size() >= 192u) break;
            }
            if (out.size() >= 192u) break;
        }
        if (out.size() >= 192u) break;
    }
    static size_t s_last_npc_count = SIZE_MAX;
    static uint64_t s_last_npc_tbl = 0;
    if (out.size() != s_last_npc_count || s_npc_list_tbl != s_last_npc_tbl) {
        s_last_npc_count = out.size();
        s_last_npc_tbl = s_npc_list_tbl;
        NXLOG_I(kTag, "F4 collect_npcs: found %zu NPCs (rsc_npc=0x%llx)",
                out.size(), static_cast<unsigned long long>(s_npc_list_tbl));
    }
}

struct TboxInfo {
    Vec3 pos;
    uint32_t bdat_id = 0;
    uint8_t status = 3;  // 1 = unopened, 2 = opened, 3 = unknown
    std::string name;
};

// Strictly read-only opened-state lookup from save 2-bit flag table (type=2, id = bdat_id + 0x7c15).
// In GmkTbox (f_7100682850 / f_7100682e90), flag value 1 means opened; 0 or 2 means unopened.
uint8_t read_tbox_opened_state(uint64_t mb, uint32_t bdat_id) {
    if (bdat_id == 0 || bdat_id == 0xFFFFFFFFu) return 3u;
    const uint32_t flag_id = bdat_id + off301::kTboxFlagBase;
    if (flag_id >= 0x10000u) return 3u;

    uint64_t save_mgr = 0;
    if (!safe_read(mb + off301::kSaveDataSingleton, save_mgr) || !save_mgr) return 3u;
    const uint64_t flag_base = save_mgr + 0x20ull + off301::kFlag2BitOffset;
    const uint64_t word_addr = flag_base + static_cast<uint64_t>(flag_id >> 4) * 4ull;
    uint32_t word = 0;
    if (!safe_read(word_addr, word)) return 3u;

    const uint32_t val = (word >> ((flag_id & 0xFu) * 2u)) & 0x3u;
    return (val == 1u) ? 2u : 1u;
}

void collect_tboxes(uint64_t mb, uint32_t map_id, const char* chest_label,
                    const std::vector<std::pair<Vec3, std::string>>& resolved_lms,
                    std::vector<TboxInfo>& out) {
    uint64_t gmk_mgr = 0;
    if (!safe_read(mb + off301::kGmkManagerSingleton, gmk_mgr) || !gmk_mgr) return;

    uint64_t set_begin = 0, set_end = 0;
    if (!safe_read(gmk_mgr + 0xF358ull, set_begin) || !safe_read(gmk_mgr + 0xF360ull, set_end)) return;
    if (!set_begin || set_end <= set_begin) return;
    const size_t set_n = std::min<size_t>(static_cast<size_t>((set_end - set_begin) / 8ull), 64u);

    const char* lbl = (chest_label && chest_label[0]) ? chest_label : "Treasure Chest";
    size_t n_opened = 0, n_unknown = 0;

    for (size_t si = 0; si < set_n; ++si) {
        uint64_t gmk_set = 0;
        if (!safe_read(set_begin + si * 8ull, gmk_set) || !gmk_set) continue;
        for (uint32_t li = 0; li < 64u; ++li) {
            uint64_t glist = 0;
            if (!safe_read(gmk_set + 0x1B8ull + static_cast<uint64_t>(li) * 8ull, glist) || !glist) continue;
            uint64_t fcc_ptr = 0;
            uint32_t fcc = 0;
            if (!safe_read(glist + 0x1A0ull, fcc_ptr) || !fcc_ptr || !safe_read(fcc_ptr, fcc)) continue;
            if (fcc != off301::kFourCcTbox) continue;

            uint64_t inst_begin = 0, inst_end = 0;
            if (!safe_read(glist + 0x1F0ull, inst_begin) || !safe_read(glist + 0x1F8ull, inst_end)) continue;
            if (!inst_begin || inst_end <= inst_begin) continue;
            const size_t inst_n = std::min<size_t>(static_cast<size_t>((inst_end - inst_begin) / 0x60ull), 512u);

            for (size_t k = 0; k < inst_n; ++k) {
                const uint64_t tbox = inst_begin + k * 0x60ull;
                uint64_t tf_ptr = 0;
                Vec3 pos{};
                if (!safe_read(tbox + 0x10ull, tf_ptr) || !tf_ptr ||
                    !safe_read(tf_ptr + 0x00ull, pos) || !is_finite3(pos)) continue;
                if (std::fabs(pos.x) + std::fabs(pos.y) + std::fabs(pos.z) < 0.1f) continue;

                bool dup = false;
                for (const auto& ex : out) {
                    const float dx = ex.pos.x - pos.x, dy = ex.pos.y - pos.y, dz = ex.pos.z - pos.z;
                    if (dx * dx + dy * dy + dz * dz < 2.25f) { dup = true; break; }
                }
                if (dup) continue;

                uint32_t bdat_id = 0;
                safe_read(tbox + 0x38ull, bdat_id);
                const uint8_t status = read_tbox_opened_state(mb, bdat_id);
                if (status == 2u) ++n_opened;
                else if (status == 3u) ++n_unknown;

                const std::string* nearest_lm = nullptr;
                float best_d2 = 1e30f;
                for (const auto& lm : resolved_lms) {
                    const float dx = lm.first.x - pos.x;
                    const float dy = lm.first.y - pos.y;
                    const float dz = lm.first.z - pos.z;
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        nearest_lm = &lm.second;
                    }
                }

                const uint32_t display_id = (bdat_id > 0 && bdat_id != 0xFFFFFFFFu)
                    ? bdat_id
                    : static_cast<uint32_t>(out.size() + 1);
                char nm[160] = {};
                if (nearest_lm && !nearest_lm->empty()) {
                    std::snprintf(nm, sizeof nm, "%s · %s (#%u)", lbl, nearest_lm->c_str(), display_id);
                } else {
                    std::snprintf(nm, sizeof nm, "%s #%u", lbl, display_id);
                }

                out.push_back({pos, bdat_id, status, nm});
                if (out.size() >= 256u) break;
            }
            if (out.size() >= 256u) break;
        }
        if (out.size() >= 256u) break;
    }

    static uint32_t s_last_map = 0;
    static size_t s_last_total = SIZE_MAX, s_last_opened = SIZE_MAX, s_last_unknown = SIZE_MAX;
    if (map_id != s_last_map || out.size() != s_last_total || n_opened != s_last_opened || n_unknown != s_last_unknown) {
        s_last_map = map_id;
        s_last_total = out.size();
        s_last_opened = n_opened;
        s_last_unknown = n_unknown;
        NXLOG_I(kTag, "F4 collect_tboxes: map=%u total=%zu opened=%zu unknown=%zu",
                map_id, out.size(), n_opened, n_unknown);
    }
}

struct Projected {
    float sx = 0.f;
    float sy = 0.f;
    bool in_front = false;
    bool on_screen = false;
};

Projected project_world(const float m[16], const Vec3& w, float screen_w, float screen_h) {
    // Row-vector multiply matching gf::util::getScreenPos: clip = vec4(w, 1) * m_viewProj.
    const float cx = w.x * m[0] + w.y * m[4] + w.z * m[8]  + m[12];
    const float cy = w.x * m[1] + w.y * m[5] + w.z * m[9]  + m[13];
    const float cz = w.x * m[2] + w.y * m[6] + w.z * m[10] + m[14];
    const float cw = w.x * m[3] + w.y * m[7] + w.z * m[11] + m[15];

    Projected r;
    r.in_front = (cw > 1e-4f) && (cz >= 0.f);
    const float inv_w = (std::fabs(cw) > 1e-4f) ? (1.0f / std::fabs(cw)) : 1.0f;
    float ndc_x = cx * inv_w;
    float ndc_y = cy * inv_w;
    if (!r.in_front) {
        ndc_x = -ndc_x;
        ndc_y = -ndc_y;
    }
    r.sx = (ndc_x * 0.5f + 0.5f) * screen_w;
    r.sy = (0.5f - ndc_y * 0.5f) * screen_h;
    r.on_screen = r.in_front && r.sx >= 24.f && r.sx <= screen_w - 24.f &&
                  r.sy >= 24.f && r.sy <= screen_h - 24.f;
    return r;
}

uint32_t kind_color(MarkerKind k) {
    switch (k) {
        case MarkerKind::MainStory: return 0xFFD54FFFu;  // warm gold
        case MarkerKind::Quest:     return 0x4FC3F7FFu;  // bright cyan
        case MarkerKind::Battle:    return 0xFF6E6EFFu;  // coral red
        case MarkerKind::Collect:   return 0x69F0AEFFu;  // emerald green
        case MarkerKind::Pin:       return 0xCE93D8FFu;  // soft violet
    }
    return 0x4FC3F7FFu;
}

void format_elev(float dy, char* buf, size_t n, uint32_t& out_col) {
    const int idy = static_cast<int>(std::lround(dy));
    if (idy >= 3) {
        std::snprintf(buf, n, "▲+%dm", idy);
        out_col = 0x80D8FFFFu;  // sky cyan (above)
    } else if (idy <= -3) {
        std::snprintf(buf, n, "▼%dm", idy);
        out_col = 0xFFAB40FFu;  // amber orange (below)
    } else {
        std::snprintf(buf, n, "●0m");
        out_col = 0xC8E6C9FFu;  // soft green (same level)
    }
}

void draw_chevron_up(const nxrt::gfx::HudCanvas& c, float cx, float cy, float w, float h, uint32_t col, float th) {
    c.line(cx - w, cy + h, cx, cy, col, th);
    c.line(cx, cy, cx + w, cy + h, col, th);
}

void draw_chevron_down(const nxrt::gfx::HudCanvas& c, float cx, float cy, float w, float h, uint32_t col, float th) {
    c.line(cx - w, cy - h, cx, cy, col, th);
    c.line(cx, cy, cx + w, cy - h, col, th);
}

void draw_beacon(const nxrt::gfx::HudCanvas& c, float x, float y, float scale,
                 uint32_t col, float dist, float dy, bool primary, const char* extra_line) {
    const float r = (primary ? 11.5f : 8.5f) * scale;
    const uint32_t dark = 0x000000D0u;
    const double t_sec = static_cast<double>(now_ms()) * 0.001;

    // 1. Subtle expanding radial Core-Crystal pulse ring for primary objective
    if (primary) {
        const float ph = static_cast<float>(std::fmod(t_sec * 0.55, 1.0));
        const float pr = r * (1.25f + ph * 1.45f);
        const uint32_t pa = static_cast<uint32_t>((1.0f - ph) * (1.0f - ph) * 140.f) & 0xFFu;
        if (pa > 4u) {
            c.quad(x, y - pr, x + pr, y, x, y + pr, x - pr, y, (col & 0xFFFFFF00u) | pa, 1.5f * scale);
        }
    }

    // 2. Double-layer 45° Core-Crystal diamond (outer glowing wireframe + translucent body + bright core)
    const float ro = r * 1.24f;
    c.quad(x, y - ro, x + ro, y, x, y + ro, x - ro, y, 0x00000088u, 3.0f * scale);
    c.quad(x, y - ro, x + ro, y, x, y + ro, x - ro, y, (col & 0xFFFFFF00u) | 0xE8u, 1.5f * scale);
    c.quad_filled(x, y - r, x + r, y, x, y + r, x - r, y, (col & 0xFFFFFF00u) | 0xC8u);
    const float ir = r * 0.44f;
    c.quad_filled(x, y - ir, x + ir, y, x, y + ir, x - ir, y, 0xFFFFFFF0u);

    // 3. Minimalist breathing elevation chevrons (^ / v) above or below diamond when |ΔY| >= 3m
    const int idy = static_cast<int>(std::lround(dy));
    const float bob = static_cast<float>(std::sin(t_sec * 3.6)) * 2.2f * scale;
    const float cw = 5.5f * scale, ch = 3.6f * scale;
    if (idy >= 3) {
        const uint32_t ecol = 0x80D8FFEEu;
        const float base_y = y - ro - 7.f * scale - bob;
        draw_chevron_up(c, x, base_y, cw, ch, 0x000000AAu, 3.2f * scale);
        draw_chevron_up(c, x, base_y, cw, ch, ecol, 1.8f * scale);
        if (idy >= 15) {
            draw_chevron_up(c, x, base_y - 5.5f * scale, cw * 0.85f, ch * 0.85f, 0x00000088u, 2.8f * scale);
            draw_chevron_up(c, x, base_y - 5.5f * scale, cw * 0.85f, ch * 0.85f, ecol, 1.5f * scale);
        }
    } else if (idy <= -3) {
        const uint32_t ecol = 0xFFAB40EEu;
        const float base_y = y + ro + 7.f * scale + bob;
        draw_chevron_down(c, x, base_y, cw, ch, 0x000000AAu, 3.2f * scale);
        draw_chevron_down(c, x, base_y, cw, ch, ecol, 1.8f * scale);
        if (idy <= -15) {
            draw_chevron_down(c, x, base_y + 5.5f * scale, cw * 0.85f, ch * 0.85f, 0x00000088u, 2.8f * scale);
            draw_chevron_down(c, x, base_y + 5.5f * scale, cw * 0.85f, ch * 0.85f, ecol, 1.5f * scale);
        }
    }

    // 4. Frameless distance readout directly below diamond (1px dark drop shadow, no boxy pill)
    char dist_buf[32];
    if (std::abs(idy) >= 3) {
        std::snprintf(dist_buf, sizeof dist_buf, "%dm (%+dm)", static_cast<int>(std::lround(dist)), idy);
    } else {
        std::snprintf(dist_buf, sizeof dist_buf, "%dm", static_cast<int>(std::lround(dist)));
    }
    const float font_sz = (primary ? 15.5f : 13.f) * scale;
    float dw = 0.f, dh = 0.f;
    c.measure_text(font_sz, dist_buf, &dw, &dh);
    const float W = static_cast<float>(c.width);
    const float H = static_cast<float>(c.height);
    const float below_pad = (idy <= -3) ? (ro + 18.f * scale) : (ro + 7.f * scale);
    const float tx = std::clamp(x - dw * 0.5f, 12.f, std::max(12.f, W - dw - 12.f));
    const float ty = std::clamp(y + below_pad, 12.f, std::max(12.f, H - dh - 12.f));
    c.text_outlined(tx, ty, font_sz, 0xFFFFFFFFu, dark, dist_buf);

    // 5. Subtle frameless skip-travel landmark micro-hint below distance
    if (extra_line && *extra_line) {
        const float sub_sz = 13.f * scale;
        float sw = 0.f, sh = 0.f;
        c.measure_text(sub_sz, extra_line, &sw, &sh);
        const float pad_x = 8.f * scale, pad_y = 2.5f * scale;
        const float slx = std::clamp(x - sw * 0.5f, 16.f, std::max(16.f, W - sw - 16.f));
        const float sly = std::clamp(ty + dh + 4.f * scale, 12.f, std::max(12.f, H - sh - 12.f));
        c.rect_filled(slx - pad_x, sly - pad_y, slx + sw + pad_x, sly + sh + pad_y, 0x06131CA0u, 3.f * scale);
        c.line(slx - pad_x, sly - pad_y, slx + sw + pad_x, sly - pad_y, 0x4DD0E199u, 1.f);
        c.text_outlined(slx, sly, sub_sz, 0xB2EBF2F0u, dark, extra_line);
    }
}

void draw_edge_arrow(const nxrt::gfx::HudCanvas& c, float sx, float sy, float scale,
                     uint32_t col, float dist, float dy, const char* extra_line) {
    const float W = static_cast<float>(c.width);
    const float H = static_cast<float>(c.height);
    const float cx = W * 0.5f, cy = H * 0.5f;
    float dx = sx - cx, dy_s = sy - cy;
    const float len = std::hypot(dx, dy_s);
    if (len < 1e-3f) { dx = 0.f; dy_s = -1.f; }
    else { dx /= len; dy_s /= len; }

    // Elliptical 16:9 safe-zone orbit (smoothly glides around screen instead of sticking to corners)
    const float rx = W * 0.41f;
    const float ry = H * 0.37f;
    const float ex = cx + dx * rx;
    const float ey = cy + dy_s * ry;

    const float sz = 11.f * scale;
    const float px = -dy_s, py = dx;
    const uint32_t col70 = (col & 0xFFFFFF00u) | 0xB4u;  // 70% alpha so off-screen hint never steals focus
    const float tip_x = ex + dx * (sz * 1.15f);
    const float tip_y = ey + dy_s * (sz * 1.15f);
    const float b1_x = ex - dx * (sz * 0.45f) + px * (sz * 0.72f);
    const float b1_y = ey - dy_s * (sz * 0.45f) + py * (sz * 0.72f);
    const float b2_x = ex - dx * (sz * 0.45f) - px * (sz * 0.72f);
    const float b2_y = ey - dy_s * (sz * 0.45f) - py * (sz * 0.72f);

    c.triangle_filled(tip_x, tip_y, b1_x, b1_y, b2_x, b2_y, 0x00000090u);
    c.triangle_filled(tip_x - dx * 1.2f, tip_y - dy_s * 1.2f, b1_x, b1_y, b2_x, b2_y, col70);

    char label[48];
    const int idy = static_cast<int>(std::lround(dy));
    if (std::abs(idy) >= 3) {
        std::snprintf(label, sizeof label, "%dm %s%dm", static_cast<int>(std::lround(dist)), idy > 0 ? "▲+" : "▼", idy);
    } else {
        std::snprintf(label, sizeof label, "%dm", static_cast<int>(std::lround(dist)));
    }
    const float font_sz = 14.5f * scale;
    float tw = 0.f, th = 0.f;
    c.measure_text(font_sz, label, &tw, &th);
    const float lx = std::clamp(ex - dx * (sz * 2.4f) - tw * 0.5f, 18.f, W - tw - 18.f);
    const float ly = std::clamp(ey - dy_s * (sz * 2.4f) - th * 0.5f, 18.f, H - th - 18.f);
    c.text_outlined(lx, ly, font_sz, 0xFFFFFFC8u, 0x000000B8u, label);

    if (extra_line && *extra_line) {
        const float sub_sz = 12.f * scale;
        float sw = 0.f, sh = 0.f;
        c.measure_text(sub_sz, extra_line, &sw, &sh);
        const float slx = std::clamp(lx + (tw - sw) * 0.5f, 18.f, W - sw - 18.f);
        const float sly = std::clamp(ly + th + 3.f * scale, 18.f, H - sh - 18.f);
        c.text_outlined(slx, sly, sub_sz, 0x80DEEAB8u, 0x000000A8u, extra_line);
    }
}

// Every string the overlay prints itself, in the language the game runs in. The game's own text (map / sub-area /
// landmark names) already follows the game language; these are ours. "Skip Travel" is the game's own term for fast
// travel, so each row uses the wording that language's release uses.
struct NavStrings {
    const char* key_hint;       // bottom-right key hint on every banner
    const char* custom;         // banner label: a custom pin is set
    const char* skip;           // banner label: the objective is on another map
    const char* nav;            // banner label: map-entry self-discovery
    const char* status_full;    // map-entry status: beacon + ground ribbon
    const char* status_beacon;  // map-entry status: beacon only
    const char* toast_full;     // F3 toast, mode 2
    const char* toast_beacon;   // F3 toast, mode 1
    const char* toast_off;      // F3 toast, off
    const char* toast_color_aegis;
    const char* toast_color_crimson;
    const char* toast_color_auto;
    const char* toast_color_cyan;
    const char* picker_title;
    const char* picker_pin_prefix;
    const char* picker_clear_pin;
    const char* picker_search_hint;
    const char* picker_tab_all;
    const char* picker_tab_landmarks;
    const char* picker_tab_npcs;
    const char* picker_tab_chests;
    const char* picker_tab_hint;
    const char* picker_hide_opened;
    const char* picker_status_unopened;
    const char* picker_status_opened;
    const char* picker_status_unknown;
    const char* picker_empty;
    const char* picker_footer;
    const char* chest_label;
};

const NavStrings kNavEn = {
    "F3 / ZL+L3 Mode  ·  F4 / ZL+R3 Pick",
    "Custom Pin", "Skip Travel", "3D Navigation",
    "Beacon & Ground Ribbon active", "3D Beacon active",
    "3D Navigation: Beacon + Ground Ribbon   [F3 / ZL+L3]",
    "3D Navigation: 3D Beacon Only   [F3 / ZL+L3]",
    "3D Navigation: OFF   [F3 / ZL+L3]",
    "3D Ribbon Color: Aegis Resonance   [Shift+F3]",
    "3D Ribbon Color: Crimson (XC3)   [Shift+F3]",
    "3D Ribbon Color: Auto by Target   [Shift+F3]",
    "3D Ribbon Color: Aegis Cyan   [Shift+F3]",
    "3D Navigation Target  [F4 / ZL+R3]",
    "Custom Pin:",
    "[X] Resume Quest Tracking",
    "Search landmarks, skip travel, NPCs, chests...",
    "All", "Landmarks", "NPCs", "Chests", "  [L / R]",
    "Hide opened chests",
    "Unopened", "Opened", "Unknown",
    "No matching targets on this map",
    "[A/Enter] Go   [L/R] Tab   [X] Clear Pin   [B/Esc/ZL+R3] Close",
    "Treasure Chest",
};

const NavStrings kNavJa = {
    "F3 / ZL+L3 切替  ·  F4 / ZL+R3 選択",
    "カスタム案内", "スキップトラベル", "3D ナビ",
    "ビーコン・地面ガイド有効", "3D ビーコンのみ有効",
    "3D ナビ：ビーコン + 地面ガイド   [F3 / ZL+L3]",
    "3D ナビ：3D ビーコンのみ   [F3 / ZL+L3]",
    "3D ナビ：オフ   [F3 / ZL+L3]",
    "ガイド色：天の聖杯レゾナンス   [Shift+F3]",
    "ガイド色：クリムゾン (XC3)   [Shift+F3]",
    "ガイド色：目標別オート   [Shift+F3]",
    "ガイド色：蒼天シアン   [Shift+F3]",
    "3D ナビ目的地選択  [F4 / ZL+R3]",
    "カスタム案内：",
    "[X] クエスト追跡に戻す",
    "ランドマーク / スキップトラベル / NPC / 宝箱を検索...",
    "すべて", "ランドマーク", "NPC", "宝箱", "  [L / R 切替]",
    "開封済みの宝箱を隠す",
    "未開封", "開封済み", "状態不明",
    "現在のマップに一致する目標がありません",
    "[A/Enter] 案内   [L/R] タブ切替   [X] 解除   [B/Esc/ZL+R3] 閉じる",
    "宝箱",
};

const NavStrings kNavZhHans = {
    "F3 / ZL+L3 切换  ·  F4 / ZL+R3 选点",
    "自定义导航", "跳跃旅行", "3D 导航",
    "已开启信标与地面引导带", "仅显示 3D 信标",
    "3D 导航：信标 + 地面引导带   [F3 / ZL+L3]",
    "3D 导航：仅 3D 信标   [F3 / ZL+L3]",
    "3D 导航：已关闭   [F3 / ZL+L3]",
    "导航光带配色：异度2 · 圣杯共鸣   [Shift+F3]",
    "导航光带配色：异度3绯红   [Shift+F3]",
    "导航光带配色：按目标自动   [Shift+F3]",
    "导航光带配色：天之圣杯苍蓝   [Shift+F3]",
    "3D 导航目标选择  [F4 / ZL+R3]",
    "当前自定义导航：",
    "[X] 恢复自动追踪任务",
    "输入关键词搜索地标 / 传送点 / NPC / 宝箱...",
    "全部", "地标 / 传送点", "NPC", "宝箱", "  [L / R 切换]",
    "隐藏已开启宝箱",
    "未开启", "已开启", "状态未知",
    "当前地图没有匹配的目标",
    "[A/Enter] 导航   [L/R] 切换分类   [X] 清除自定义   [B/Esc/ZL+R3] 关闭",
    "宝箱",
};

const NavStrings kNavZhHant = {
    "F3 / ZL+L3 切換  ·  F4 / ZL+R3 選點",
    "自訂導航", "跳躍旅行", "3D 導航",
    "已開啟信標與地面引導帶", "僅顯示 3D 信標",
    "3D 導航：信標 + 地面引導帶   [F3 / ZL+L3]",
    "3D 導航：僅 3D 信標   [F3 / ZL+L3]",
    "3D 導航：已關閉   [F3 / ZL+L3]",
    "導航光帶配色：異度2 · 聖杯共鳴   [Shift+F3]",
    "導航光帶配色：異度3緋紅   [Shift+F3]",
    "導航光帶配色：依目標自動   [Shift+F3]",
    "導航光帶配色：天之聖杯蒼藍   [Shift+F3]",
    "3D 導航目標選擇  [F4 / ZL+R3]",
    "目前自訂導航：",
    "[X] 恢復自動追蹤任務",
    "輸入關鍵字搜尋地標 / 傳送點 / NPC / 寶箱...",
    "全部", "地標 / 傳送點", "NPC", "寶箱", "  [L / R 切換]",
    "隱藏已開啟寶箱",
    "未開啟", "已開啟", "狀態未知",
    "目前地圖沒有符合的目標",
    "[A/Enter] 導航   [L/R] 切換分類   [X] 清除自訂   [B/Esc/ZL+R3] 關閉",
    "寶箱",
};

const NavStrings kNavKo = {
    "F3 / ZL+L3 전환  ·  F4 / ZL+R3 선택",
    "사용자 지정 안내", "스킵 트래블", "3D 내비",
    "비콘 및 지면 가이드 활성", "3D 비콘만 표시",
    "3D 내비: 비콘 + 지면 가이드   [F3 / ZL+L3]",
    "3D 내비: 3D 비콘만   [F3 / ZL+L3]",
    "3D 내비: 꺼짐   [F3 / ZL+L3]",
    "가이드 색상: 하늘의 성배 공명   [Shift+F3]",
    "가이드 색상: 크림슨 (XC3)   [Shift+F3]",
    "가이드 색상: 목표별 자동   [Shift+F3]",
    "가이드 색상: 스카이 시안   [Shift+F3]",
    "3D 내비 목적지 선택  [F4 / ZL+R3]",
    "사용자 지정 안내:",
    "[X] 퀘스트 자동 추적 복원",
    "랜드마크 / 스킵 트래블 / NPC / 보물상자 검색...",
    "전체", "랜드마크", "NPC", "보물상자", "  [L / R 전환]",
    "열린 보물상자 숨기기",
    "미개봉", "개봉됨", "상태 불명",
    "현재 맵에 일치하는 대상이 없습니다",
    "[A/Enter] 안내   [L/R] 탭 전환   [X] 핀 해제   [B/Esc/ZL+R3] 닫기",
    "보물상자",
};

const NavStrings kNavFr = {
    "F3 / ZL+L3 Mode  ·  F4 / ZL+R3 Choix",
    "Repère perso", "Voyage rapide", "Navigation 3D",
    "Balise et guide au sol actifs", "Balise 3D active",
    "Navigation 3D : balise + guide au sol   [F3 / ZL+L3]",
    "Navigation 3D : balise 3D seule   [F3 / ZL+L3]",
    "Navigation 3D : désactivée   [F3 / ZL+L3]",
    "Couleur du guide : Résonance Aegis   [Shift+F3]",
    "Couleur du guide : Cramoisi (XC3)   [Shift+F3]",
    "Couleur du guide : Auto par cible   [Shift+F3]",
    "Couleur du guide : Cyan Aegis   [Shift+F3]",
    "Destination Navigation 3D  [F4 / ZL+R3]",
    "Repère perso :",
    "[X] Reprendre la quête",
    "Rechercher repères, PNJ, coffres...",
    "Tout", "Repères", "PNJ", "Coffres", "  [L / R]",
    "Masquer les coffres ouverts",
    "Fermé", "Ouvert", "Inconnu",
    "Aucune cible correspondante sur cette carte",
    "[A/Entrée] Aller   [L/R] Onglet   [X] Effacer   [B/Échap/ZL+R3] Fermer",
    "Coffre",
};

const NavStrings kNavDe = {
    "F3 / ZL+L3 Modus  ·  F4 / ZL+R3 Auswahl",
    "Eigene Markierung", "Schnellreise", "3D-Navigation",
    "Leuchtfeuer und Bodenführung aktiv", "Nur 3D-Leuchtfeuer aktiv",
    "3D-Navigation: Leuchtfeuer + Bodenführung   [F3 / ZL+L3]",
    "3D-Navigation: nur Leuchtfeuer   [F3 / ZL+L3]",
    "3D-Navigation: AUS   [F3 / ZL+L3]",
    "Leitband-Farbe: Aegis-Resonanz   [Shift+F3]",
    "Leitband-Farbe: Karmesin (XC3)   [Shift+F3]",
    "Leitband-Farbe: Auto nach Ziel   [Shift+F3]",
    "Leitband-Farbe: Aegis-Cyan   [Shift+F3]",
    "3D-Navigationsziel  [F4 / ZL+R3]",
    "Eigene Markierung:",
    "[X] Questverfolgung fortsetzen",
    "Reisepunkte, NPCs, Schatztruhen suchen...",
    "Alle", "Reisepunkte", "NPCs", "Truhen", "  [L / R]",
    "Geöffnete Truhen ausblenden",
    "Ungeöffnet", "Geöffnet", "Unbekannt",
    "Keine passenden Ziele auf dieser Karte",
    "[A/Enter] Ziel   [L/R] Tab   [X] Löschen   [B/Esc/ZL+R3] Schließen",
    "Schatztruhe",
};

const NavStrings kNavIt = {
    "F3 / ZL+L3 Modalità  ·  F4 / ZL+R3 Scelta",
    "Segnaposto", "Viaggio rapido", "Navigazione 3D",
    "Segnalatore e guida a terra attivi", "Solo segnalatore 3D attivo",
    "Navigazione 3D: segnalatore + guida a terra   [F3 / ZL+L3]",
    "Navigazione 3D: solo segnalatore 3D   [F3 / ZL+L3]",
    "Navigazione 3D: disattivata   [F3 / ZL+L3]",
    "Colore scia: Risonanza Aegis   [Shift+F3]",
    "Colore scia: Cremisi (XC3)   [Shift+F3]",
    "Colore scia: Auto per bersaglio   [Shift+F3]",
    "Colore scia: Ciano Aegis   [Shift+F3]",
    "Destinazione Navigazione 3D  [F4 / ZL+R3]",
    "Segnaposto:",
    "[X] Riprendi missione",
    "Cerca punti di riferimento, PNG, forzieri...",
    "Tutto", "Punti", "PNG", "Forzieri", "  [L / R]",
    "Nascondi forzieri aperti",
    "Chiuso", "Aperto", "Sconosciuto",
    "Nessun bersaglio corrispondente su questa mappa",
    "[A/Invio] Vai   [L/R] Scheda   [X] Rimuovi   [B/Esc/ZL+R3] Chiudi",
    "Forziere",
};

const NavStrings kNavEs = {
    "F3 / ZL+L3 Modo  ·  F4 / ZL+R3 Elegir",
    "Marca propia", "Viaje rápido", "Navegación 3D",
    "Baliza y guía en el suelo activas", "Solo baliza 3D activa",
    "Navegación 3D: baliza + guía en el suelo   [F3 / ZL+L3]",
    "Navegación 3D: solo baliza 3D   [F3 / ZL+L3]",
    "Navegación 3D: desactivada   [F3 / ZL+L3]",
    "Color de estela: Resonancia Aegis   [Shift+F3]",
    "Color de estela: Carmesí (XC3)   [Shift+F3]",
    "Color de estela: Automático   [Shift+F3]",
    "Color de estela: Cian Aegis   [Shift+F3]",
    "Destino de Navegación 3D  [F4 / ZL+R3]",
    "Marca propia:",
    "[X] Reanudar misión",
    "Buscar puntos, PNJ, cofres...",
    "Todo", "Puntos", "PNJ", "Cofres", "  [L / R]",
    "Ocultar cofres abiertos",
    "Sin abrir", "Abierto", "Desconocido",
    "No hay objetivos coincidentes en este mapa",
    "[A/Enter] Ir   [L/R] Pestaña   [X] Quitar   [B/Esc/ZL+R3] Cerrar",
    "Cofre",
};

// The language the game itself runs in, resolved the way the runtime resolves it: [system] language, else the player's
// pick in controls.ini [tweaks] language, else the Windows display language, then the nearest sibling the title ships.
// Reading [xc2] voice_lang here was wrong twice over: it is the *voice* language, and it is only consulted when
// [system] language is "auto" - the default - so a Chinese UI with English voices drew "Skip Travel" in English
// (reported 2026-11-29). Languages the title does not ship fall back to English.
const NavStrings& nav_strings() {
    static const NavStrings s = []() -> NavStrings {
        using L = nxrt::services::Language;
        switch (nxrt::services::profile().language) {
        case L::Japanese: return kNavJa;
        case L::SimplifiedChinese: return kNavZhHans;
        case L::TraditionalChinese:
        case L::Chinese:
        case L::Taiwanese: return kNavZhHant;
        case L::Korean: return kNavKo;
        case L::French:
        case L::CanadianFrench: return kNavFr;
        case L::German: return kNavDe;
        case L::Italian: return kNavIt;
        case L::Spanish:
        case L::LatinAmericanSpanish: return kNavEs;
        default: return kNavEn;
        }
    }();
    return s;
}

uint32_t resolve_ribbon_color(MarkerKind kind, bool is_custom_chest) {
    const int scheme = g_color_scheme.load(std::memory_order_relaxed);
    if (scheme == 0) return 0u;           // sentinel: Aegis Resonance shader gradient
    if (scheme == 1) return 0xFF2E54FFu;  // XC3 crimson-red energy trail
    if (scheme == 3) return 0x46C8FFFFu;  // Aegis sky-cyan
    // auto (scheme == 2): color-coded by objective type
    if (is_custom_chest) return 0x2EE6A6FFu;
    switch (kind) {
        case MarkerKind::MainStory: return 0xFF2E54FFu;  // XC3 crimson
        case MarkerKind::Quest:     return 0x46C8FFFFu;  // sky-cyan
        case MarkerKind::Battle:    return 0xFF5252FFu;  // coral red
        case MarkerKind::Collect:   return 0x2EE6A6FFu;  // emerald
        case MarkerKind::Pin:       return 0xB388FFFFu;  // soft violet
    }
    return 0xFF2E54FFu;
}

void draw_toast(const nxrt::gfx::HudCanvas& c, float scale) {
    const int64_t until = g_toast_until_ms.load(std::memory_order_relaxed);
    if (until <= 0 || now_ms() > until) return;
    const int mode = g_mode.load(std::memory_order_relaxed);
    const int scheme = g_color_scheme.load(std::memory_order_relaxed);
    const bool is_color = g_toast_is_color.load(std::memory_order_relaxed);
    const NavStrings& S = nav_strings();
    const char* msg = nullptr;
    if (is_color) {
        msg = (scheme == 0) ? S.toast_color_aegis
            : (scheme == 1) ? S.toast_color_crimson
            : (scheme == 2) ? S.toast_color_auto
                            : S.toast_color_cyan;
    } else {
        msg = (mode == 2) ? S.toast_full : (mode == 1) ? S.toast_beacon : S.toast_off;
    }
    const float sz = 16.0f * scale;
    float tw = 0.f, th = 0.f;
    c.measure_text(sz, msg, &tw, &th);
    const float icon_w = 20.f * scale;
    const float pad_x = 16.f * scale, pad_y = 7.f * scale;
    const float bw = icon_w + tw + 2.f * pad_x;
    const float bh = th + 2.f * pad_y;
    const float x0 = (static_cast<float>(c.width) - bw) * 0.5f;
    const float y0 = 50.f * scale;
    const float cut = 8.f * scale;
    uint32_t accent = mode > 0 ? 0x56C8FAEEu : 0x78909CAAu;
    if (is_color) {
        accent = (scheme == 0) ? 0x28F0B8EEu
               : (scheme == 1) ? 0xFF2E54EEu
               : (scheme == 2) ? 0xFFD54FEEu
                               : 0x46C8FFEEu;
    }
    c.quad_filled(x0 + cut, y0, x0 + bw, y0, x0 + bw - cut, y0 + bh, x0, y0 + bh, 0x07121EE4u);
    c.line(x0 + cut, y0, x0 + bw, y0, accent, 1.8f * scale);
    c.line(x0, y0 + bh, x0 + bw - cut, y0 + bh, (accent & 0xFFFFFF00u) | 0x66u, 1.0f);
    // Core-Crystal diamond emblem
    const float dx = x0 + pad_x + 5.5f * scale;
    const float dy = y0 + bh * 0.5f;
    const float r = 5.5f * scale;
    c.quad_filled(dx, dy - r, dx + r, dy, dx, dy + r, dx - r, dy, accent);
    const float ir = r * 0.45f;
    c.quad_filled(dx, dy - ir, dx + ir, dy, dx, dy + ir, dx - ir, dy, 0xE6F7FFFFu);
    c.text_outlined(x0 + pad_x + icon_w, y0 + pad_y, sz, (is_color || mode > 0) ? 0xEBF7FFFFu : 0xB0BEC5FFu, 0x000000CCu, msg);
}

// Build a sleek XC3-style floating 3D luminous energy ribbon (triangle strip) and submit it to the native Vulkan pass.
void submit_ground_ribbon(const nxrt::gfx::HudCanvas& c, const float vp[16],
                          const std::vector<NavVec3>& pts, const Vec3& player,
                          uint32_t base_col, float vis_alpha) {
    if (pts.size() < 2 || vis_alpha <= 0.01f) return;
    constexpr float kLift = 0.72f;        // XC3 floating posture (~0.72 m above terrain, clears grass & stones)
    constexpr float kHalfW = 0.34f;       // sleek ~0.68 m max width with tapered ends
    constexpr float kNearOffset = 1.3f;   // fixed 1.3 m ahead of player along locked path
    constexpr float kNearFadeLen = 1.5f;  // smooth fade-in over 1.3 m .. 2.8 m
    constexpr float kFarStart = 44.0f;    // soft distance dissipation
    constexpr float kFarEnd = 70.0f;
    constexpr float kGoalStop = 0.8f;     // stop 0.8 m before destination model
    constexpr float kGoalFadeLen = 1.6f;  // smooth taper into destination

    static thread_local std::vector<float> cum_s;
    cum_s.resize(pts.size());
    cum_s[0] = 0.0f;
    for (size_t i = 1; i < pts.size(); ++i) {
        const float dx = pts[i].x - pts[i - 1].x;
        const float dy = pts[i].y - pts[i - 1].y;
        const float dz = pts[i].z - pts[i - 1].z;
        cum_s[i] = cum_s[i - 1] + std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    const float total_s = cum_s.back();
    if (total_s < 0.5f) return;

    // Project live per-frame player position onto the locked polyline
    size_t best_i = 0;
    float best_t = 0.0f;
    float best_seg_len = 0.0f;
    float best_d2 = FLT_MAX;
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const float ax = pts[i].x, ay = pts[i].y, az = pts[i].z;
        const float bx = pts[i + 1].x - ax;
        const float by = pts[i + 1].y - ay;
        const float bz = pts[i + 1].z - az;
        const float len2 = bx * bx + by * by + bz * bz;
        float t = 0.0f;
        if (len2 > 1e-6f) {
            t = ((player.x - ax) * bx + (player.y - ay) * by + (player.z - az) * bz) / len2;
            t = std::clamp(t, 0.0f, 1.0f);
        }
        const float dx = (ax + t * bx) - player.x;
        const float dy = (ay + t * by) - player.y;
        const float dz = (az + t * bz) - player.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) {
            best_d2 = d2;
            best_i = i;
            best_t = t;
            best_seg_len = cum_s[i + 1] - cum_s[i];
        }
    }
    const float s_player = cum_s[best_i] + best_t * best_seg_len;

    const float s_begin = s_player + kNearOffset;
    const float s_goal_end = std::max(0.0f, total_s - kGoalStop);
    const float s_end = std::min(s_player + kFarEnd, s_goal_end);
    if (s_end <= s_begin + 0.4f) return;

    auto sample_at_s = [&](float target_s) -> NavVec3 {
        if (target_s <= cum_s.front()) return pts.front();
        if (target_s >= cum_s.back()) return pts.back();
        for (size_t i = 0; i + 1 < cum_s.size(); ++i) {
            if (target_s <= cum_s[i + 1]) {
                const float seg = cum_s[i + 1] - cum_s[i];
                const float t = (seg > 1e-5f) ? std::clamp((target_s - cum_s[i]) / seg, 0.0f, 1.0f) : 0.0f;
                return {
                    pts[i].x + (pts[i + 1].x - pts[i].x) * t,
                    pts[i].y + (pts[i + 1].y - pts[i].y) * t,
                    pts[i].z + (pts[i + 1].z - pts[i].z) * t,
                };
            }
        }
        return pts.back();
    };

    static thread_local std::vector<std::pair<NavVec3, float>> sliced;
    sliced.clear();
    sliced.reserve(256);
    sliced.emplace_back(sample_at_s(s_begin), s_begin);
    for (size_t i = 0; i < pts.size(); ++i) {
        if (cum_s[i] > s_begin + 0.05f && cum_s[i] < s_end - 0.05f) {
            sliced.emplace_back(pts[i], cum_s[i]);
        }
    }
    sliced.emplace_back(sample_at_s(s_end), s_end);
    if (sliced.size() < 2) return;

    static thread_local std::vector<nxrt::gfx::Ribbon3DVertex> verts;
    verts.clear();
    verts.reserve(sliced.size() * 2u);

    auto ss = [](float x) -> float {
        const float t = std::clamp(x, 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };

    for (size_t i = 0; i < sliced.size(); ++i) {
        const NavVec3& p_prev = sliced[i > 0 ? i - 1 : 0].first;
        const NavVec3& p_next = sliced[i + 1 < sliced.size() ? i + 1 : sliced.size() - 1].first;
        float tx = p_next.x - p_prev.x;
        float tz = p_next.z - p_prev.z;
        const float tlen = std::hypot(tx, tz);
        if (tlen < 1e-4f) { tx = 1.f; tz = 0.f; }
        else { tx /= tlen; tz /= tlen; }
        // Right vector = cross(Up(0,1,0), Tangent(tx,0,tz)) = (tz, 0, -tx)
        const float rx = tz;
        const float rz = -tx;

        const float world_s = sliced[i].second;
        const float rel_d = world_s - s_player;
        const float rem_goal = s_goal_end - world_s;

        const float near_fade = ss((rel_d - kNearOffset) / kNearFadeLen);
        const float far_fade = (rel_d > kFarStart) ? ss(1.0f - (rel_d - kFarStart) / (kFarEnd - kFarStart)) : 1.0f;
        const float goal_fade = (rem_goal < kGoalFadeLen) ? ss(rem_goal / kGoalFadeLen) : 1.0f;
        const float fade = near_fade * far_fade * goal_fade;

        const NavVec3& pos = sliced[i].first;
        const float hw = kHalfW * (0.35f + 0.65f * fade);
        const float y = pos.y + kLift;
        verts.push_back({pos.x - rx * hw, y, pos.z - rz * hw, -1.0f, world_s, fade});
        verts.push_back({pos.x + rx * hw, y, pos.z + rz * hw,  1.0f, world_s, fade});
    }

    if (verts.size() < 4) return;

    nxrt::gfx::Ribbon3DParams prm;
    std::memcpy(prm.view_proj, vp, sizeof prm.view_proj);
    if (base_col == 0u) {
        prm.color[0] = -1.0f;  // sentinel: Aegis Resonance shader gradient
        prm.color[1] = 0.0f;
        prm.color[2] = 0.0f;
    } else {
        prm.color[0] = static_cast<float>((base_col >> 24) & 0xFFu) / 255.f;
        prm.color[1] = static_cast<float>((base_col >> 16) & 0xFFu) / 255.f;
        prm.color[2] = static_cast<float>((base_col >> 8)  & 0xFFu) / 255.f;
    }
    prm.color[3] = 0.94f * std::clamp(vis_alpha, 0.f, 1.f);
    const int64_t t_ms = now_ms();
    prm.time_sec = static_cast<float>(static_cast<double>(t_ms % 10000000LL) * 0.001);
    const int64_t rev_t0 = g_reveal_start_ms.load(std::memory_order_relaxed);
    const float rev_frac = (rev_t0 > 0) ? std::clamp(static_cast<float>(t_ms - rev_t0) / 450.f, 0.f, 1.f) : 1.f;
    prm.reveal_dist = s_player + 4.f + rev_frac * (kFarEnd + 10.f);
    prm.occluded_alpha = 0.12f;
    c.set_ribbon_3d(verts.data(), static_cast<uint32_t>(verts.size()), prm);
}

void draw_cross_map_banner(const nxrt::gfx::HudCanvas& c, float scale, float vis_alpha,
                           const char* tag_label, const char* map_name, const char* sub_name, const char* lm_name,
                           const char* key_hint, uint32_t accent_rgb) {
    if (vis_alpha <= 0.02f || (!map_name[0] && !sub_name[0] && !lm_name[0])) return;
    char body[320];
    if (map_name[0] && sub_name[0] && lm_name[0]) {
        std::snprintf(body, sizeof body, "%s  ›  %s  ›  %s", map_name, sub_name, lm_name);
    } else if (map_name[0] && lm_name[0]) {
        std::snprintf(body, sizeof body, "%s  ›  %s", map_name, lm_name);
    } else if (lm_name[0]) {
        std::snprintf(body, sizeof body, "%s", lm_name);
    } else {
        std::snprintf(body, sizeof body, "%s", map_name);
    }
    const float tag_sz = 14.5f * scale;
    const float body_sz = 17.0f * scale;
    const float hint_sz = 13.5f * scale;
    float tag_w = 0.f, tag_h = 0.f, body_w = 0.f, body_h = 0.f, hint_w = 0.f, hint_h = 0.f;
    c.measure_text(tag_sz, tag_label, &tag_w, &tag_h);
    c.measure_text(body_sz, body, &body_w, &body_h);
    const bool has_hint = (key_hint && key_hint[0]);
    if (has_hint) c.measure_text(hint_sz, key_hint, &hint_w, &hint_h);

    const float pad_x = 18.f * scale;
    const float pad_y = 7.5f * scale;
    const float dia_w = 19.f * scale;
    const float gap = 12.f * scale;
    const float bw = pad_x + dia_w + tag_w + gap + body_w + (has_hint ? (gap + hint_w + 12.f * scale) : 0.f) + pad_x;
    const float bh = std::max(body_h, tag_h) + 2.f * pad_y;
    const float x0 = (static_cast<float>(c.width) - bw) * 0.5f;
    const float y0 = 92.f * scale;  // integrated directly below XC2's native top compass strip

    const uint32_t bg_a   = static_cast<uint32_t>(vis_alpha * 205.f) & 0xFFu;
    const uint32_t ln_a   = static_cast<uint32_t>(vis_alpha * 232.f) & 0xFFu;
    const uint32_t sub_a  = static_cast<uint32_t>(vis_alpha * 120.f) & 0xFFu;
    const uint32_t tx_a   = static_cast<uint32_t>(vis_alpha * 250.f) & 0xFFu;
    const uint32_t sh_a   = static_cast<uint32_t>(vis_alpha * 210.f) & 0xFFu;
    const uint32_t tag_bg = static_cast<uint32_t>(vis_alpha * 54.f) & 0xFFu;

    // XC2 native chamfered obsidian-navy top bar with sky-blue Aether hairline accents
    const float cut = 9.f * scale;
    c.quad_filled(x0 + cut, y0, x0 + bw, y0, x0 + bw - cut, y0 + bh, x0, y0 + bh, 0x06111D00u | bg_a);
    c.line(x0 + cut, y0, x0 + bw, y0, (accent_rgb & 0xFFFFFF00u) | ln_a, 1.8f * scale);
    c.line(x0, y0 + bh, x0 + bw - cut, y0 + bh, (accent_rgb & 0xFFFFFF00u) | sub_a, 1.1f);

    // Core-Crystal diamond emblem on the left
    const float cx = x0 + pad_x + 5.5f * scale;
    const float cy = y0 + bh * 0.5f;
    const float r = 5.8f * scale;
    c.quad_filled(cx, cy - r, cx + r, cy, cx, cy + r, cx - r, cy, (accent_rgb & 0xFFFFFF00u) | ln_a);
    const float ir = r * 0.44f;
    c.quad_filled(cx, cy - ir, cx + ir, cy, cx, cy + ir, cx - ir, cy, 0xEBF8FF00u | tx_a);

    // Tag pill + divider
    float cur_x = x0 + pad_x + dia_w;
    c.text_outlined(cur_x, y0 + (bh - tag_h) * 0.5f, tag_sz, (accent_rgb & 0xFFFFFF00u) | tx_a, 0x00000000u | sh_a, tag_label);
    cur_x += tag_w + gap * 0.5f;
    c.line(cur_x, y0 + 6.f * scale, cur_x, y0 + bh - 6.f * scale, (accent_rgb & 0xFFFFFF00u) | sub_a, 1.1f);
    cur_x += gap * 0.5f;

    // Main destination text
    c.text_outlined(cur_x, y0 + (bh - body_h) * 0.5f, body_sz, 0xF2FAFF00u | tx_a, 0x00000000u | sh_a, body);

    // Subtle right-side keyboard + gamepad badge
    if (has_hint) {
        cur_x += body_w + gap;
        const float hx0 = cur_x - 5.f * scale;
        const float hy0 = y0 + (bh - hint_h) * 0.5f - 2.5f * scale;
        c.rect_filled(hx0, hy0, hx0 + hint_w + 10.f * scale, hy0 + hint_h + 5.f * scale, (accent_rgb & 0xFFFFFF00u) | tag_bg, 3.5f * scale);
        c.text_outlined(cur_x, y0 + (bh - hint_h) * 0.5f, hint_sz, 0xD4F0FF00u | tx_a, 0x00000000u | sh_a, key_hint);
    }
}

}  // namespace

void init(uint64_t main_base) {
    g_main_base.store(main_base, std::memory_order_relaxed);
    const bool en = nxrt::config_get_bool("xc2", "nav_overlay", true);
    const bool dbg = nxrt::config_get_bool("xc2", "nav_debug", false);
    const std::string col_cfg = nxrt::config_get_str("xc2", "nav_color", "aegis");
    int scheme = 0;
    if (col_cfg == "crimson" || col_cfg == "Crimson" || col_cfg == "CRIMSON") scheme = 1;
    else if (col_cfg == "auto" || col_cfg == "Auto" || col_cfg == "AUTO") scheme = 2;
    else if (col_cfg == "cyan" || col_cfg == "Cyan" || col_cfg == "CYAN") scheme = 3;
    g_color_scheme.store(scheme, std::memory_order_relaxed);
    g_mode.store(en ? 2 : 0, std::memory_order_relaxed);
    g_debug.store(dbg, std::memory_order_relaxed);
    const std::string romfs = nxrt::config_get_str("fs", "romfs", "game/romfs");
    mesh_init(romfs);
    const char* col_name = (scheme == 1) ? "crimson" : (scheme == 2) ? "auto" : (scheme == 3) ? "cyan" : "aegis";
    NXLOG_I(kTag, "3D nav overlay ready (main=0x%llx, mode=%d, color=%s, debug=%d, romfs=%s, toggle=F3, color=Shift+F3)",
            static_cast<unsigned long long>(main_base), en ? 2 : 0,
            col_name, dbg ? 1 : 0, romfs.c_str());
}

void shutdown() {
    mesh_shutdown();
}

void toggle() {
    const int cur = g_mode.load(std::memory_order_relaxed);
    const int next = (cur == 2) ? 1 : (cur == 1) ? 0 : 2;
    g_mode.store(next, std::memory_order_relaxed);
    g_toast_is_color.store(false, std::memory_order_relaxed);
    if (next == 2) g_reveal_start_ms.store(now_ms(), std::memory_order_relaxed);
    g_toast_until_ms.store(now_ms() + 2400, std::memory_order_relaxed);
    NXLOG_I(kTag, "3D nav overlay mode=%d (F3)", next);
}

void cycle_color() {
    const int cur = g_color_scheme.load(std::memory_order_relaxed);
    const int next = (cur + 1) % 4;
    g_color_scheme.store(next, std::memory_order_relaxed);
    g_toast_is_color.store(true, std::memory_order_relaxed);
    g_toast_until_ms.store(now_ms() + 2400, std::memory_order_relaxed);
    NXLOG_I(kTag, "3D nav ribbon color=%s (Shift+F3)",
            next == 1 ? "crimson" : next == 2 ? "auto" : next == 3 ? "cyan" : "aegis");
}

bool enabled() {
    return g_mode.load(std::memory_order_relaxed) > 0;
}

void draw(const nxrt::gfx::HudCanvas& c) {
    if (c.width < 320 || c.height < 240) return;
    const float scale = std::clamp(static_cast<float>(c.height) / 1080.f, 0.75f, 2.25f);
    draw_toast(c, scale);
    const uint64_t mb_base = g_main_base.load(std::memory_order_relaxed);
    if (mb_base) {
        static bool s_world_was_on = false;
        const bool world_on = nxrt::extras::world_any_override_enabled();
        if (world_on || s_world_was_on) {
            const auto world_cfg = nxrt::extras::world_override_live();
            apply_world_lod_overrides(mb_base, world_cfg);
            s_world_was_on = world_on;
        }
        if (nxrt::extras::pbr_lighting_enabled()) {
            float v_pbr[16] = {}, vp_pbr[16] = {};
            if (safe_read_bytes(mb_base + off301::kGfInfoViewMat, v_pbr, sizeof v_pbr) &&
                safe_read_bytes(mb_base + off301::kGfInfoViewProj, vp_pbr, sizeof vp_pbr)) {
                nxrt::extras::pbr_set_camera_matrices(v_pbr, vp_pbr);
            }
        }
    }
    const int mode = g_mode.load(std::memory_order_relaxed);
    if (mode <= 0) return;

    const uint64_t mb = g_main_base.load(std::memory_order_relaxed);
    if (!mb) return;

    // 1. Read camera view-projection matrix + camera pos/target.
    // Keep kGfInfoViewProj as the initialized-gameplay gate (zero during title / boot / movie),
    // but prefer the render-thread same-frame G-buffer VP (native render rate, zero frame lag)
    // so beacons and the 3D ribbon stay locked to the rendered world at 60/90/120 fps.
    float vp[16] = {};
    Vec3 cam_pos{}, cam_tgt{};
    if (!safe_read_bytes(mb + off301::kGfInfoViewProj, vp, sizeof vp)) return;
    safe_read(mb + off301::kGfInfoCamPos, cam_pos);
    safe_read(mb + off301::kGfInfoCamTgt, cam_tgt);

    // Reject zero/uninitialized matrix (title screen / boot / movie).
    float vp_norm = 0.f;
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(vp[i])) return;
        vp_norm += std::fabs(vp[i]);
    }
    if (vp_norm < 1e-3f) return;

    if (c.has_scene_vp) {
        bool scene_vp_ok = true;
        for (int i = 0; i < 16; ++i) {
            if (!std::isfinite(c.scene_vp[i])) { scene_vp_ok = false; break; }
        }
        if (scene_vp_ok) std::memcpy(vp, c.scene_vp, sizeof vp);
    }

    // 2. Read current map ID, player 3D position, and combat/cutscene auto-hide state.
    uint32_t map_id = 0;
    if (!read_current_map_id(mb, map_id)) return;

    const bool in_battle = read_in_battle(mb);
    const bool in_event = read_in_event(mb);
    const bool hide_now = in_battle || in_event;
    static float s_vis_alpha = 1.0f;
    static int64_t s_last_vis_ms = 0;
    const int64_t cur_ms = now_ms();
    const float dt = (s_last_vis_ms > 0) ? std::clamp(static_cast<float>(cur_ms - s_last_vis_ms) * 0.001f, 0.001f, 0.1f) : 0.016f;
    s_last_vis_ms = cur_ms;
    if (hide_now) {
        s_vis_alpha = std::max(0.0f, s_vis_alpha - dt / 0.20f);  // 0.2s smooth fade-out into combat/cutscene
    } else {
        s_vis_alpha = std::min(1.0f, s_vis_alpha + dt / 0.50f);  // 0.5s gentle re-entry after combat/cutscene
    }

    Vec3 player{};
    if (!read_player_pos(mb, cam_tgt, player)) return;

    // 3. Check if player has an active Custom Pin (from F4 picker) on this map; otherwise read active quests (cat 0/1).
    static std::vector<NavMarker> s_markers;
    s_markers.clear();
    if (s_markers.capacity() < 16) s_markers.reserve(16);
    auto& markers = s_markers;
    OffMapTarget offmap;
    bool using_custom_pin = false;
    bool is_custom_chest = false;
    std::string custom_pin_name;
    {
        std::lock_guard<std::mutex> lk(custom_pin().mu);
        if (custom_pin().active) {
            if (custom_pin().map_id != map_id) {
                custom_pin().active = false;  // auto-clear on map change
            } else {
                const float dx = custom_pin().pos.x - player.x;
                const float dy = custom_pin().pos.y - player.y;
                const float dz = custom_pin().pos.z - player.z;
                const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (d < 4.5f) {
                    custom_pin().active = false;  // auto-clear on arrival
                } else {
                    NavMarker nm;
                    nm.pos = custom_pin().pos;
                    nm.kind = MarkerKind::Pin;
                    nm.cat = 9;
                    nm.dist = d;
                    nm.dy = dy;
                    markers.push_back(nm);
                    using_custom_pin = true;
                    is_custom_chest = (custom_pin().group == 2);
                    custom_pin_name = custom_pin().name;
                }
            }
        }
    }
    if (!using_custom_pin) {
        collect_locators(mb, map_id, markers, offmap);
    }

    for (auto& m : markers) {
        const float dx = m.pos.x - player.x;
        const float dy = m.pos.y - player.y;
        const float dz = m.pos.z - player.z;
        m.dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        m.dy = dy;
    }

    // Sort by what the player is following, then by distance. The order is the point: cat 1 is the quest the
    // game's own tracker shows (GfQuestManager::getProgressCurrentQuest(QTYPE=3/2)), so a tracked side or blade
    // quest has to win over the main story - the ribbon used to take the main one regardless, and then disagreed
    // with the minimap whenever a side quest was tracked (issue #119).
    std::sort(markers.begin(), markers.end(), [](const NavMarker& a, const NavMarker& b) {
        const int ra = marker_rank(a.cat, a.kind), rb = marker_rank(b.cat, b.kind);
        if (ra != rb) return ra < rb;
        return a.dist < b.dist;
    });

    // 4. Collect skip-travel landmarks on current map for nearest-landmark hint (cached per map, refreshed every 2 s).
    static std::vector<LandmarkInfo> s_landmarks;
    static uint32_t s_lm_map_id = 0;
    static int64_t s_lm_refresh_ms = 0;
    const bool need_lm = g_debug.load(std::memory_order_relaxed) || (!markers.empty() && markers[0].dist > 100.f);
    if (need_lm && (s_lm_map_id != map_id || s_landmarks.empty() || cur_ms - s_lm_refresh_ms >= 2000)) {
        s_landmarks.clear();
        if (s_landmarks.capacity() < 32) s_landmarks.reserve(32);
        collect_landmarks(mb, s_landmarks);
        s_lm_map_id = map_id;
        s_lm_refresh_ms = cur_ms;
    }
    const auto& landmarks = s_landmarks;

    // Find best skip-travel landmark for primary marker (if far away).
    char lm_hint[160] = {};
    const LandmarkInfo* best_lm = nullptr;
    if (!markers.empty() && markers[0].dist > 100.f && !landmarks.empty()) {
        float best_d = markers[0].dist * 0.75f;
        for (const auto& lm : landmarks) {
            const float dx = lm.pos.x - markers[0].pos.x;
            const float dy = lm.pos.y - markers[0].pos.y;
            const float dz = lm.pos.z - markers[0].pos.z;
            const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (d < best_d) {
                best_d = d;
                best_lm = &lm;
            }
        }
        if (best_lm) {
            const int ldy = static_cast<int>(std::lround(markers[0].pos.y - best_lm->pos.y));
            static uint32_t s_lm_name_map = 0;
            static uint32_t s_lm_name_id = 0;
            static char s_lm_name[96] = {};
            if (s_lm_name_map != map_id || s_lm_name_id != best_lm->bdat_id) {
                s_lm_name[0] = '\0';
                read_landmark_localized_name(mb, *best_lm, s_lm_name, sizeof s_lm_name);
                s_lm_name_map = map_id;
                s_lm_name_id = best_lm->bdat_id;
            }
            if (s_lm_name[0]) {
                std::snprintf(lm_hint, sizeof lm_hint, ">> %s · %dm (ΔY %+dm)",
                              s_lm_name, static_cast<int>(std::lround(best_d)), ldy);
            } else {
                std::snprintf(lm_hint, sizeof lm_hint, ">> %dm (ΔY %+dm)",
                              static_cast<int>(std::lround(best_d)), ldy);
            }
        }
    }

    // 4b. Tier-3 async NavMesh 3D conveyor-belt ribbon (mode == 2, non-blocking, hidden during combat/cutscenes).
    // Cache map resource name per map_id and reuse PathResult across unchanged worker generations (zero per-frame alloc/copy).
    static PathResult s_nav_path;
    static uint32_t s_map_res_id = 0;
    static std::string s_map_res;
    if (s_map_res_id != map_id || s_map_res.empty()) {
        char map_res_buf[32] = {};
        if (read_map_resource_name(mb, map_id, map_res_buf, sizeof map_res_buf)) {
            s_map_res = map_res_buf;
            s_map_res_id = map_id;
        } else {
            s_map_res.clear();
            s_map_res_id = 0;
        }
    }
    const char* map_res = s_map_res.c_str();
    PathResult& nav_path = s_nav_path;
    if (mode >= 2 && s_vis_alpha > 0.01f && !markers.empty() && !s_map_res.empty()) {
        mesh_update_and_get(s_map_res,
                            {player.x, player.y, player.z},
                            {markers[0].pos.x, markers[0].pos.y, markers[0].pos.z},
                            nav_path);
        if (nav_path.reachable && nav_path.map_res == s_map_res && nav_path.points.size() >= 2) {
            const uint32_t col = resolve_ribbon_color(markers[0].kind, is_custom_chest);
            submit_ground_ribbon(c, vp, nav_path.points, player, col, s_vis_alpha);
        }
    }

    // 4c. Cross-map 3-level Skip-Travel recommendation, active Custom Pin, or 12s map-entry self-discovery hint.
    static uint32_t s_hint_map_id = 0;
    static int64_t s_hint_start_ms = 0;
    if (map_id != s_hint_map_id) {
        s_hint_map_id = map_id;
        s_hint_start_ms = cur_ms;
    }
    const NavStrings& S = nav_strings();
    const char* nav_key_hint = S.key_hint;
    const char* lbl_custom = S.custom;
    const char* lbl_skip = S.skip;
    const char* lbl_nav = S.nav;
    char cross_map_name[96] = {};
    char cross_sub_name[96] = {};
    char cross_lm_name[96] = {};
    if (using_custom_pin && s_vis_alpha > 0.02f) {
        draw_cross_map_banner(c, scale, s_vis_alpha, lbl_custom,
                              custom_pin_name.c_str(), "", "", nav_key_hint, 0x56C8FA00u);
    } else if (markers.empty() && offmap.valid && s_vis_alpha > 0.02f) {
        resolve_cross_map_hint(mb, offmap,
                               cross_map_name, sizeof cross_map_name,
                               cross_sub_name, sizeof cross_sub_name,
                               cross_lm_name, sizeof cross_lm_name);
        draw_cross_map_banner(c, scale, s_vis_alpha, lbl_skip,
                              cross_map_name, cross_sub_name, cross_lm_name,
                              nav_key_hint, 0x56C8FA00u);
    } else if (s_vis_alpha > 0.02f && s_hint_start_ms > 0) {
        const float elapsed_s = static_cast<float>(cur_ms - s_hint_start_ms) * 0.001f;
        if (elapsed_s < 12.0f) {
            const float fade = (elapsed_s <= 10.0f) ? 1.0f : std::clamp((12.0f - elapsed_s) * 0.5f, 0.f, 1.f);
            const char* status_txt = (mode >= 2) ? S.status_full : S.status_beacon;
            draw_cross_map_banner(c, scale, s_vis_alpha * fade, lbl_nav,
                                  status_txt, "", "", nav_key_hint, 0x56C8FA00u);
        }
    }

    // 5. Project and draw markers (draw secondary markers first so primary sits on top).
    const float W = static_cast<float>(c.width);
    const float H = static_cast<float>(c.height);
    if (s_vis_alpha > 0.05f) {
        const size_t max_draw = std::min<size_t>(markers.size(), 8u);
        for (size_t idx = max_draw; idx-- > 0;) {
            const auto& m = markers[idx];
            const bool is_primary = (idx == 0);
            const Vec3 lifted{m.pos.x, m.pos.y + 1.8f, m.pos.z};
            const Projected pr = project_world(vp, lifted, W, H);
            const uint32_t col = kind_color(m.kind);
            if (pr.on_screen) {
                draw_beacon(c, pr.sx, pr.sy, scale, col, m.dist, m.dy, is_primary, is_primary ? lm_hint : nullptr);
            } else if (is_primary) {
                draw_edge_arrow(c, pr.sx, pr.sy, scale, col, m.dist, m.dy, lm_hint);
            }
        }

        // Draw subtle teal pin on the recommended skip-travel landmark if it is on screen.
        if (best_lm) {
            const Vec3 lifted{best_lm->pos.x, best_lm->pos.y + 2.2f, best_lm->pos.z};
            const Projected pr = project_world(vp, lifted, W, H);
            if (pr.on_screen) {
                const float r = 6.5f * scale;
                c.circle_filled(pr.sx, pr.sy, r + 1.5f * scale, 0x000000B0u);
                c.circle_filled(pr.sx, pr.sy, r, 0x26C6DAEEu);
                c.circle(pr.sx, pr.sy, r + 2.f * scale, 0xE0F7FACC, 1.5f * scale);
            }
        }
    }

    // 6. Optional debug telemetry strip ([xc2] nav_debug = 1).
    if (g_debug.load(std::memory_order_relaxed)) {
        char dbg[320];
        if (!markers.empty()) {
            char pinfo[64] = {};
            if (nav_path.reachable && nav_path.map_res == map_res) {
                std::snprintf(pinfo, sizeof pinfo, " | path=%.0fm(%zu%s)",
                              nav_path.path_len, nav_path.points.size(), nav_path.partial ? "~" : "");
            } else if (map_res[0]) {
                std::snprintf(pinfo, sizeof pinfo, " | mesh=%s(%s)", map_res, nav_path.loaded ? "unreach" : "loading");
            }
            std::snprintf(dbg, sizeof dbg,
                          "NAV map=%u(%s) | P(%.1f, %.1f, %.1f) | T0[c%u](%.1f, %.1f, %.1f) d=%.0fm dy=%+.0fm | loc=%zu off=%u bat=%d evt=%d%s",
                          map_id, map_res[0] ? map_res : "?",
                          player.x, player.y, player.z,
                          markers[0].cat, markers[0].pos.x, markers[0].pos.y, markers[0].pos.z,
                          markers[0].dist, markers[0].dy, markers.size(), offmap.map_id, in_battle ? 1 : 0, in_event ? 1 : 0, pinfo);
        } else {
            std::snprintf(dbg, sizeof dbg,
                          "NAV map=%u | P(%.1f, %.1f, %.1f) | loc=0 off=%u(%s/%s) bat=%d evt=%d",
                          map_id, player.x, player.y, player.z, offmap.map_id,
                          cross_map_name[0] ? cross_map_name : "-", cross_lm_name[0] ? cross_lm_name : "-",
                          in_battle ? 1 : 0, in_event ? 1 : 0);
        }
        const float sz = 14.f * scale;
        float tw = 0.f, th = 0.f;
        c.measure_text(sz, dbg, &tw, &th);
        const float x0 = 14.f * scale, y0 = 14.f * scale;
        c.rect_filled(x0 - 6.f, y0 - 3.f, x0 + tw + 6.f, y0 + th + 3.f, 0x000000B8u, 4.f);
        c.text(x0, y0, sz, 0xA5D6A7FFu, dbg);
    }
}

nxrt::gfx::PickerCallbacks make_picker_callbacks() {
    nxrt::gfx::PickerCallbacks cb;
    const NavStrings& S = nav_strings();
    cb.strings.title = S.picker_title;
    cb.strings.active_pin_prefix = S.picker_pin_prefix;
    cb.strings.clear_pin_btn = S.picker_clear_pin;
    cb.strings.search_hint = S.picker_search_hint;
    cb.strings.tab_all = S.picker_tab_all;
    cb.strings.tab_landmarks = S.picker_tab_landmarks;
    cb.strings.tab_npcs = S.picker_tab_npcs;
    cb.strings.tab_chests = S.picker_tab_chests;
    cb.strings.tab_switch_hint = S.picker_tab_hint;
    cb.strings.hide_opened_chests = S.picker_hide_opened;
    cb.strings.status_unopened = S.picker_status_unopened;
    cb.strings.status_opened = S.picker_status_opened;
    cb.strings.status_unknown = S.picker_status_unknown;
    cb.strings.empty_list = S.picker_empty;
    cb.strings.footer_hint = S.picker_footer;

    cb.query = [](std::vector<nxrt::gfx::PickerItem>& out_items, bool& out_has_pin, std::string& out_pin_name) {
        out_items.clear();
        const uint64_t mb = g_main_base.load(std::memory_order_relaxed);
        if (!mb) return;
        uint32_t map_id = 0;
        if (!read_current_map_id(mb, map_id)) return;
        Vec3 cam_tgt{}, player{};
        safe_read(mb + off301::kGfInfoCamTgt, cam_tgt);
        read_player_pos(mb, cam_tgt, player);

        std::vector<LandmarkInfo> lms;
        lms.reserve(64);
        collect_landmarks(mb, lms);

        std::vector<std::pair<Vec3, std::string>> resolved_lms;
        resolved_lms.reserve(lms.size());
        {
            uint64_t bdat_mgr = 0, lm_msg_tbl = 0;
            if (safe_read(mb + off301::kDataBdatSingleton, bdat_mgr) && bdat_mgr &&
                safe_read(bdat_mgr + 0x10ull + static_cast<uint64_t>(off301::kBdatIdxFldLandmarkMsg) * 8ull, lm_msg_tbl) &&
                lm_msg_tbl) {
                const BdatTableView lm_msg_view = bdat_open_view(lm_msg_tbl);
                const BdatCol lm_msg_name_col = bdat_resolve_col(lm_msg_tbl, "name");
                uint64_t cached_pop_fp = 0;
                BdatTableView cached_pop_view;
                BdatCol cached_msgid_col;
                if (lm_msg_view.valid && lm_msg_name_col.valid) {
                    for (const auto& lm : lms) {
                        if (!lm.pop_bdat_fp || lm.bdat_id == 0) continue;
                        if (lm.pop_bdat_fp != cached_pop_fp) {
                            cached_pop_fp = lm.pop_bdat_fp;
                            cached_pop_view = bdat_open_view(cached_pop_fp);
                            cached_msgid_col = bdat_resolve_col(cached_pop_fp, "MSGID");
                        }
                        uint32_t msg_id = 0;
                        char nm[96] = {};
                        if (bdat_view_read_uint(cached_pop_view, cached_msgid_col, lm.bdat_id, msg_id) &&
                            msg_id > 0 &&
                            bdat_view_read_string(lm_msg_view, lm_msg_name_col, msg_id, nm, sizeof nm)) {
                            resolved_lms.emplace_back(lm.pos, nm);
                        }
                    }
                }
            }
        }

        std::vector<NpcInfo> npcs;
        npcs.reserve(128);
        collect_npcs(mb, npcs);

        std::vector<TboxInfo> tboxes;
        tboxes.reserve(64);
        collect_tboxes(mb, map_id, nav_strings().chest_label, resolved_lms, tboxes);

        std::vector<CustomPinState::Entry> new_entries;
        new_entries.reserve(resolved_lms.size() + npcs.size() + tboxes.size());

        auto push_item = [&](const Vec3& pos, const std::string& name, uint8_t group, uint8_t status) {
            const float dx = pos.x - player.x, dy = pos.y - player.y, dz = pos.z - player.z;
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            const int idy = static_cast<int>(std::lround(dy));
            char det[48];
            if (std::abs(idy) >= 3) {
                std::snprintf(det, sizeof det, "%dm  %s%dm", static_cast<int>(std::lround(dist)), idy > 0 ? "▲+" : "▼", idy);
            } else {
                std::snprintf(det, sizeof det, "%dm", static_cast<int>(std::lround(dist)));
            }
            const uint64_t idx = new_entries.size();
            new_entries.push_back({pos, name, group, map_id});
            nxrt::gfx::PickerItem it;
            it.id = idx;
            it.group = group;
            it.status = status;
            it.dist = dist;
            it.name = name;
            it.detail = det;
            out_items.push_back(std::move(it));
        };

        for (const auto& lm : resolved_lms) {
            push_item(lm.first, lm.second, 0, 0);
        }
        for (const auto& npc : npcs) {
            push_item(npc.pos, npc.name, 1, 0);
        }
        for (const auto& tb : tboxes) {
            push_item(tb.pos, tb.name, 2, tb.status);
        }

        std::sort(out_items.begin(), out_items.end(), [](const nxrt::gfx::PickerItem& a, const nxrt::gfx::PickerItem& b) {
            if (a.group != b.group) return a.group < b.group;
            return a.dist < b.dist;
        });

        std::lock_guard<std::mutex> lk(custom_pin().mu);
        custom_pin().entries = std::move(new_entries);
        out_has_pin = custom_pin().active && custom_pin().map_id == map_id;
        out_pin_name = out_has_pin ? custom_pin().name : std::string();
    };

    cb.select = [](uint64_t id) {
        std::lock_guard<std::mutex> lk(custom_pin().mu);
        if (id >= custom_pin().entries.size()) return;
        const auto& e = custom_pin().entries[id];
        custom_pin().active = true;
        custom_pin().map_id = e.map_id;
        custom_pin().pos = e.pos;
        custom_pin().name = e.name;
        custom_pin().group = e.group;
        if (g_mode.load(std::memory_order_relaxed) == 0) g_mode.store(2, std::memory_order_relaxed);
        g_reveal_start_ms.store(now_ms(), std::memory_order_relaxed);
        NXLOG_I(kTag, "custom pin set: '%s' (%.1f, %.1f, %.1f)", e.name.c_str(), e.pos.x, e.pos.y, e.pos.z);
    };

    cb.clear = []() {
        std::lock_guard<std::mutex> lk(custom_pin().mu);
        custom_pin().active = false;
        custom_pin().name.clear();
        NXLOG_I(kTag, "custom pin cleared (auto quest tracking restored)");
    };
    return cb;
}

bool resolve_map_label(uint32_t map_id, char* out_name, size_t name_n, char* out_res, size_t res_n) {
    if (out_name && name_n > 0) out_name[0] = '\0';
    if (out_res && res_n > 0) out_res[0] = '\0';
    const uint64_t mb = g_main_base.load(std::memory_order_relaxed);
    if (!mb || map_id == 0) return false;
    uint64_t bdat_mgr = 0, map_tbl = 0, map_msg_tbl = 0;
    if (!safe_read(mb + off301::kDataBdatSingleton, bdat_mgr) || !bdat_mgr) return false;
    safe_read(bdat_mgr + 0x10ull + static_cast<uint64_t>(off301::kBdatIdxFldMapList) * 8ull, map_tbl);
    safe_read(bdat_mgr + 0x10ull + static_cast<uint64_t>(off301::kBdatIdxFldMapInfoMsg) * 8ull, map_msg_tbl);
    if (!map_tbl) return false;
    bool got = false;
    if (out_name && name_n > 1 && map_msg_tbl) {
        uint32_t map_name_id = 0;
        if (bdat_read_uint(map_tbl, map_id, "nameID", map_name_id) && map_name_id > 0) {
            if (bdat_read_string(map_msg_tbl, map_name_id, "name", out_name, name_n) && out_name[0]) {
                got = true;
            }
        }
    }
    if (out_res && res_n > 1) {
        if (read_map_resource_name(mb, map_id, out_res, res_n) && out_res[0]) {
            got = true;
        }
    }
    return got;
}

}  // namespace xc2::nav
