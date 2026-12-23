// SPDX-License-Identifier: GPL-3.0-or-later
// Runtime-BDAT Weapon Transmog for Xenoblade Chronicles 2 (Switch 2 Edition 3.0.1).
//
// Hooks the four weapon resource-ID load sites inside f_7100578a50 (0x578ba0 blade R,
// 0x578ca4 driver R, 0x578da0 blade L, 0x578e20 driver L). Purely visual: modifies no
// equipped chips, RomFS files, or saves, and defaults to OFF. Structural weapon/blade
// metadata is read read-only from decrypted in-memory BDAT tables; bilingual strings
// (ZH + EN) are read on demand from the player's own bf2.arh common_ms.bdat with a
// graceful fallback to active in-memory localization when bf2.arh is unavailable.

#include "xc2_weapon_transmog.h"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "nxrt/config.h"
#include "nxrt/dispatch.h"
#include "nxrt/hooks.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"
#include "xc2_game_state.h"
#include "xc2_nav_mesh.h"
#include "xc2_weapon_transmog_logic.h"

namespace xc2::weapon_transmog {
namespace {

using game::deref_ptr;
using game::read_guest;

constexpr uint64_t kDataBdatSingleton = 0x0f2d290ull;

std::atomic<uint64_t> g_main_base{0};
std::atomic<bool> g_enabled{false};
std::atomic<bool> g_initialized{false};
std::atomic<uint64_t> g_last_config_gen{0};
std::array<std::atomic<uint32_t>, kBladeSlotCount> g_atomic_slots{};

// Standalone in-field 3D weapon refresh state (owned by GameApplet::update).
std::atomic<bool> g_reload_pending{false};
std::atomic<bool> g_reload_force{false};
std::array<std::atomic<uint64_t>, 4> g_dirty_blades{};
nxrt::GuestFn g_orig_game_applet_update = nullptr;

struct UiState {
    std::mutex mu;
    bool loaded = false;
    bool load_attempted = false;
    std::vector<BladeEntry> blades;
    std::vector<SkinEntry> skins;
    std::array<TransmogSlot, kBladeSlotCount> shadow{};
    std::string last_ini_slots;
    int selected_blade_idx = -1;
    bool unique_only = true;
    bool cross_type = false;
    char search[128]{};
    char skin_search[128]{};
    std::string notice;
    bool notice_err = false;
};

UiState& ui() {
    static UiState s;
    return s;
}

void request_blade_reload(uint16_t blade_id) {
    blade_id = static_cast<uint16_t>(canonical_blade_id(blade_id));
    if (blade_id < kBladeIdMin) return;
    const size_t idx = static_cast<size_t>(blade_id - kBladeIdMin);
    if (idx >= kBladeSlotCount) return;
    g_dirty_blades[idx >> 6].fetch_or(1ull << (idx & 63u), std::memory_order_acq_rel);
    g_reload_pending.store(true, std::memory_order_seq_cst);
}

void request_reload_all() {
    g_reload_force.store(true, std::memory_order_acq_rel);
    g_reload_pending.store(true, std::memory_order_seq_cst);
}

uint16_t rd_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint32_t rd_u32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

bool read_bytes(uint64_t addr, void* dst, size_t n) {
    if (!addr || !dst || n == 0 || !nxrt::mem::is_mapped(addr, n)) return false;
    std::memcpy(dst, reinterpret_cast<const void*>(addr), n);
    return true;
}

// ---- Host-side read-only BDAT v2 decoder for bilingual bf2.arh common_ms.bdat ----

struct HostMsTable {
    std::vector<uint8_t> data;
    uint16_t row_sz = 0;
    uint16_t row_off = 0;
    uint16_t row_cnt = 0;
    uint16_t id_top = 0;
    uint16_t name_voff = 0;
    uint8_t name_typ = 0;
    bool valid = false;

    std::string raw_name(uint32_t row_id) const {
        if (!valid || name_typ != 7u || row_id < id_top) return {};
        const uint32_t ridx = row_id - id_top;
        if (ridx >= row_cnt) return {};
        const size_t cell = static_cast<size_t>(row_off) + static_cast<size_t>(ridx) * row_sz + name_voff;
        if (cell + 4 > data.size()) return {};
        const uint32_t so = rd_u32(data.data() + cell);
        if (so == 0 || so >= data.size()) return {};
        size_t nul = so;
        while (nul < data.size() && data[nul] != 0) ++nul;
        return std::string(reinterpret_cast<const char*>(data.data() + so), nul - so);
    }
};

struct HostMsBundle {
    HostMsTable chr_bl;
    HostMsTable chr_dr;
    HostMsTable itm_wpn;
    HostMsTable itm_wt;
    bool valid = false;
};

void unscramble_bdat_range(std::vector<uint8_t>& d, size_t start, size_t end,
                           uint8_t k1_init, uint8_t k2_init) {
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
}

bool parse_host_ms_table(std::vector<uint8_t>&& raw_tbl, const char* expected_name, HostMsTable& out) {
    out = HostMsTable{};
    if (raw_tbl.size() < 0x20 || std::memcmp(raw_tbl.data(), "BDAT", 4) != 0) return false;

    const uint16_t flags = rd_u16(raw_tbl.data() + 0x04);
    const uint16_t name_off = rd_u16(raw_tbl.data() + 0x06);
    const uint16_t row_sz = rd_u16(raw_tbl.data() + 0x08);
    const uint16_t b_off = rd_u16(raw_tbl.data() + 0x0A);
    const uint16_t b_cnt = rd_u16(raw_tbl.data() + 0x0C);
    const uint16_t row_off = rd_u16(raw_tbl.data() + 0x0E);
    const uint16_t row_cnt = rd_u16(raw_tbl.data() + 0x10);
    const uint16_t id_top = rd_u16(raw_tbl.data() + 0x12);
    const uint32_t str_off = rd_u32(raw_tbl.data() + 0x18);
    const uint32_t str_sz = rd_u32(raw_tbl.data() + 0x1C);
    const uint8_t k1 = static_cast<uint8_t>(~raw_tbl[0x17]);
    const uint8_t k2 = static_cast<uint8_t>(~raw_tbl[0x16]);

    if (name_off < 0x20 || name_off >= b_off || b_off > raw_tbl.size()) return false;
    if ((flags & 2u) != 0u) {
        unscramble_bdat_range(raw_tbl, name_off, b_off, k1, k2);
    }

    size_t nul = name_off;
    while (nul < raw_tbl.size() && raw_tbl[nul] != 0) ++nul;
    if (nul - name_off != std::strlen(expected_name) ||
        std::memcmp(raw_tbl.data() + name_off, expected_name, nul - name_off) != 0) {
        return false;
    }

    if ((flags & 2u) != 0u) {
        if (str_off >= raw_tbl.size() || static_cast<uint64_t>(str_off) + str_sz > raw_tbl.size()) return false;
        unscramble_bdat_range(raw_tbl, str_off, static_cast<size_t>(str_off) + str_sz, k1, k2);
        const uint16_t clear_flags = static_cast<uint16_t>(flags & ~2u);
        std::memcpy(raw_tbl.data() + 0x04, &clear_flags, 2);
    }

    if (row_sz == 0 || b_cnt == 0 || b_cnt > 256 || b_off + b_cnt * 2u > raw_tbl.size()) return false;
    uint16_t found_voff = 0;
    uint8_t found_typ = 0;
    bool found_col = false;
    for (uint16_t b = 0; b < b_cnt && !found_col; ++b) {
        uint16_t e = rd_u16(raw_tbl.data() + b_off + b * 2u);
        for (int guard = 0; guard < 64 && e != 0 && static_cast<size_t>(e) + 6 <= raw_tbl.size(); ++guard) {
            const uint16_t desc = rd_u16(raw_tbl.data() + e);
            const uint16_t nxt = rd_u16(raw_tbl.data() + e + 2);
            const uint16_t noff = rd_u16(raw_tbl.data() + e + 4);
            if (noff < raw_tbl.size() && static_cast<size_t>(desc) + 4 <= raw_tbl.size()) {
                size_t cnul = noff;
                while (cnul < raw_tbl.size() && raw_tbl[cnul] != 0) ++cnul;
                if (cnul - noff == 4 && std::memcmp(raw_tbl.data() + noff, "name", 4) == 0) {
                    found_typ = raw_tbl[desc + 1];
                    found_voff = rd_u16(raw_tbl.data() + desc + 2);
                    found_col = true;
                    break;
                }
            }
            e = nxt;
        }
    }
    if (!found_col || found_typ != 7u) return false;

    out.data = std::move(raw_tbl);
    out.row_sz = row_sz;
    out.row_off = row_off;
    out.row_cnt = row_cnt;
    out.id_top = id_top;
    out.name_voff = found_voff;
    out.name_typ = found_typ;
    out.valid = true;
    return true;
}

HostMsBundle load_host_ms_bundle(const char* primary_path, const char* fallback_path) {
    HostMsBundle out;
    std::vector<uint8_t> raw;
    if (!xc2::nav::read_archive_file(primary_path, raw)) {
        if (!fallback_path || !xc2::nav::read_archive_file(fallback_path, raw)) return out;
    }
    if (raw.size() < 16) return out;
    const uint32_t tcnt = rd_u32(raw.data());
    if (tcnt == 0 || 8ull + static_cast<uint64_t>(tcnt) * 4ull > raw.size()) return out;

    for (uint32_t i = 0; i < tcnt; ++i) {
        const uint32_t off = rd_u32(raw.data() + 8 + i * 4);
        const uint32_t end = (i + 1 < tcnt) ? rd_u32(raw.data() + 8 + (i + 1) * 4)
                                            : static_cast<uint32_t>(raw.size());
        if (off >= raw.size() || end <= off || end > raw.size() || end - off < 0x20) continue;

        auto slice_tbl = [&]() { return std::vector<uint8_t>(raw.begin() + off, raw.begin() + end); };
        if (!out.chr_bl.valid && parse_host_ms_table(slice_tbl(), "chr_bl_ms", out.chr_bl)) continue;
        if (!out.chr_dr.valid && parse_host_ms_table(slice_tbl(), "chr_dr_ms", out.chr_dr)) continue;
        if (!out.itm_wpn.valid && parse_host_ms_table(slice_tbl(), "itm_pcwpn_ms", out.itm_wpn)) continue;
        if (!out.itm_wt.valid && parse_host_ms_table(slice_tbl(), "itm_pcwpntype_ms", out.itm_wt)) continue;
        if (out.chr_bl.valid && out.chr_dr.valid && out.itm_wpn.valid && out.itm_wt.valid) break;
    }
    out.valid = out.chr_bl.valid && out.itm_wpn.valid && out.itm_wt.valid;
    return out;
}

// ---- Minimal read-only BDAT v2 reader on decrypted in-memory guest tables ----

struct BdatCol {
    uint16_t voff = 0;
    uint8_t typ = 0;
    bool valid = false;
};

struct BdatView {
    uint64_t tbl = 0;
    uint16_t row_sz = 0;
    uint16_t bucket_off = 0;
    uint16_t bucket_n = 0;
    uint16_t row_off = 0;
    uint16_t row_cnt = 0;
    uint16_t id_top = 0;
    uint64_t tbl_end = 0;
    bool valid = false;
};

BdatView open_bdat_view(uint64_t tbl) {
    BdatView v;
    if (tbl < 0x10000ull) return v;
    uint32_t magic = 0;
    uint16_t flags = 0;
    if (!read_guest(tbl, magic) || magic != 0x54414442u) return v;
    if (!read_guest(tbl + 0x04, flags) || (flags & 2u) != 0u) return v;  // must be decrypted
    if (!read_guest(tbl + 0x08, v.row_sz) || !read_guest(tbl + 0x0A, v.bucket_off) ||
        !read_guest(tbl + 0x0C, v.bucket_n) || !read_guest(tbl + 0x0E, v.row_off) ||
        !read_guest(tbl + 0x10, v.row_cnt) || !read_guest(tbl + 0x12, v.id_top)) {
        return v;
    }
    if (v.row_sz == 0 || v.bucket_n == 0 || v.bucket_n > 256) return v;
    uint32_t str_off = 0, str_sz = 0;
    if (read_guest(tbl + 0x18, str_off) && read_guest(tbl + 0x1C, str_sz)) {
        const uint64_t end = static_cast<uint64_t>(str_off) + static_cast<uint64_t>(str_sz);
        if (end >= 0x20ull && end <= 64ull * 1024ull * 1024ull) v.tbl_end = end;
    }
    v.tbl = tbl;
    v.valid = true;
    return v;
}

uint64_t find_bdat_table(uint64_t main_base, const char* target_name) {
    if (!main_base || !target_name) return 0;
    const uint64_t mgr = deref_ptr(main_base + kDataBdatSingleton);
    if (mgr < 0x10000ull) return 0;
    for (uint32_t i = 0; i < 1024u; ++i) {
        const uint64_t tbl = deref_ptr(mgr + 0x10ull + static_cast<uint64_t>(i) * 8ull);
        if (tbl < 0x10000ull) continue;
        uint32_t magic = 0;
        uint16_t name_off = 0;
        if (!read_guest(tbl, magic) || magic != 0x54414442u ||
            !read_guest(tbl + 0x06, name_off) || name_off < 0x18u) {
            continue;
        }
        char buf[64]{};
        if (read_bytes(tbl + name_off, buf, sizeof(buf) - 1)) {
            buf[sizeof(buf) - 1] = '\0';
            if (std::strcmp(buf, target_name) == 0) return tbl;
        }
    }
    return 0;
}

BdatCol find_bdat_col(const BdatView& v, const char* col_name) {
    BdatCol out;
    if (!v.valid || !col_name) return out;
    for (uint16_t b = 0; b < v.bucket_n; ++b) {
        uint16_t e = 0;
        if (!read_guest(v.tbl + v.bucket_off + static_cast<uint64_t>(b) * 2ull, e)) continue;
        for (int guard = 0; guard < 64 && e != 0; ++guard) {
            uint16_t desc = 0, nxt = 0, noff = 0;
            if (!read_guest(v.tbl + e, desc) || !read_guest(v.tbl + e + 2, nxt) ||
                !read_guest(v.tbl + e + 4, noff)) {
                break;
            }
            char buf[64]{};
            if (read_bytes(v.tbl + noff, buf, sizeof(buf) - 1)) {
                buf[sizeof(buf) - 1] = '\0';
                if (std::strcmp(buf, col_name) == 0) {
                    if (read_guest(v.tbl + desc + 1, out.typ) &&
                        read_guest(v.tbl + desc + 2, out.voff)) {
                        out.valid = true;
                    }
                    return out;
                }
            }
            e = nxt;
        }
    }
    return out;
}

uint32_t read_bdat_uint(const BdatView& v, const BdatCol& col, uint32_t row_id, uint32_t def = 0) {
    if (!v.valid || !col.valid || row_id < v.id_top ||
        row_id >= static_cast<uint32_t>(v.id_top) + v.row_cnt) {
        return def;
    }
    const uint64_t row = v.tbl + v.row_off + static_cast<uint64_t>(row_id - v.id_top) * v.row_sz;
    if (col.typ == 1 || col.typ == 4) {
        uint8_t val = 0;
        return read_guest(row + col.voff, val) ? static_cast<uint32_t>(val) : def;
    }
    if (col.typ == 2 || col.typ == 5) {
        uint16_t val = 0;
        return read_guest(row + col.voff, val) ? static_cast<uint32_t>(val) : def;
    }
    if (col.typ == 3 || col.typ == 6) {
        uint32_t val = 0;
        return read_guest(row + col.voff, val) ? val : def;
    }
    return def;
}

std::string read_guest_str_raw(const BdatView& v, const BdatCol& col, uint32_t row_id) {
    if (!v.valid || !col.valid || col.typ != 7 || v.tbl_end == 0 ||
        row_id < v.id_top || row_id >= static_cast<uint32_t>(v.id_top) + v.row_cnt) {
        return {};
    }
    const uint64_t row = v.tbl + v.row_off + static_cast<uint64_t>(row_id - v.id_top) * v.row_sz;
    uint32_t off = 0;
    if (!read_guest(row + col.voff, off) || off == 0 || off >= v.tbl_end) return {};
    char buf[256]{};
    const size_t n = static_cast<size_t>(std::min<uint64_t>(sizeof(buf) - 1, v.tbl_end - off));
    if (n == 0 || !read_bytes(v.tbl + off, buf, n)) return {};
    buf[n] = '\0';
    return std::string(buf);
}

std::string lookup_ms_raw(const HostMsTable& host, const BdatView& guest, const BdatCol& guest_col, uint32_t row_id) {
    if (!row_id) return {};
    if (host.valid) return host.raw_name(row_id);
    return read_guest_str_raw(guest, guest_col, row_id);
}

std::string format_exclusive_label(const std::string& blade_name, const std::string& def_wpn_name) {
    if (!blade_name.empty() && !def_wpn_name.empty()) return blade_name + " (" + def_wpn_name + ")";
    return !blade_name.empty() ? blade_name : def_wpn_name;
}

// Caller holds ui().mu.
void publish_slots_atomic_locked() {
    const auto& sh = ui().shadow;
    for (size_t i = 0; i < kBladeSlotCount; ++i) {
        g_atomic_slots[i].store(pack_slot(sh[i]), std::memory_order_relaxed);
    }
}

// Caller holds ui().mu.
void persist_slots_locked(bool lang_zh) {
    publish_slots_atomic_locked();
    const std::string encoded = format_slots(ui().shadow.data(), kBladeSlotCount);
    ui().last_ini_slots = encoded;
    std::string err;
    if (!nxrt::config_write("xc2", "weapon_transmog_slots", encoded, &err)) {
        ui().notice = (lang_zh ? "写入 nxrt.ini 失败: " : "Save failed: ") + err;
        ui().notice_err = true;
    } else {
        ui().notice.clear();
        ui().notice_err = false;
    }
}

bool load_catalog_from_bdat(uint64_t main_base,
                            std::vector<BladeEntry>& out_blades,
                            std::vector<SkinEntry>& out_skins) {
    out_blades.clear();
    out_skins.clear();

    const BdatView chr_bl = open_bdat_view(find_bdat_table(main_base, "CHR_Bl"));
    const BdatView itm_wpn = open_bdat_view(find_bdat_table(main_base, "ITM_PcWpn"));
    const BdatView itm_wt = open_bdat_view(find_bdat_table(main_base, "ITM_PcWpnType"));
    if (!chr_bl.valid || !itm_wpn.valid || !itm_wt.valid) return false;

    const BdatView itm_chip = open_bdat_view(find_bdat_table(main_base, "ITM_PcWpnChip"));
    const BdatView guest_bl_ms = open_bdat_view(find_bdat_table(main_base, "chr_bl_ms"));
    const BdatView guest_dr_ms = open_bdat_view(find_bdat_table(main_base, "chr_dr_ms"));
    const BdatView guest_wpn_ms = open_bdat_view(find_bdat_table(main_base, "itm_pcwpn_ms"));
    const BdatView guest_wt_ms = open_bdat_view(find_bdat_table(main_base, "itm_pcwpntype_ms"));

    const BdatCol ms_bl_col = find_bdat_col(guest_bl_ms, "name");
    const BdatCol ms_dr_col = find_bdat_col(guest_dr_ms, "name");
    const BdatCol ms_wpn_col = find_bdat_col(guest_wpn_ms, "name");
    const BdatCol ms_wt_col = find_bdat_col(guest_wt_ms, "name");

    // Read ZH + EN localization tables from player's bf2.arh (zero shipped data).
    const HostMsBundle host_zh = load_host_ms_bundle("/bdat/cn/common_ms.bdat", "/bdat/tw/common_ms.bdat");
    const HostMsBundle host_en = load_host_ms_bundle("/bdat/gb/common_ms.bdat", "/bdat/us/common_ms.bdat");

    const BdatCol wt_name_col = find_bdat_col(itm_wt, "Name");
    auto lookup_wt_pair = [&](uint32_t wt) -> std::pair<std::string, std::string> {
        const uint32_t mid = read_bdat_uint(itm_wt, wt_name_col, wt);
        if (!mid) return {};
        return {
            sanitize_bdat_name(lookup_ms_raw(host_zh.itm_wt, guest_wt_ms, ms_wt_col, mid)),
            sanitize_bdat_name(lookup_ms_raw(host_en.itm_wt, guest_wt_ms, ms_wt_col, mid)),
        };
    };

    const BdatCol wpn_wt = find_bdat_col(itm_wpn, "WpnType");
    const BdatCol wpn_rr = find_bdat_col(itm_wpn, "RscR");
    const BdatCol wpn_rl = find_bdat_col(itm_wpn, "RscL");
    const BdatCol wpn_nm = find_bdat_col(itm_wpn, "Name");
    if (!wpn_wt.valid || !wpn_rr.valid || !wpn_rl.valid) return false;

    auto lookup_wpn_pair = [&](uint32_t wpn_id) -> std::pair<std::string, std::string> {
        if (!wpn_id) return {};
        const uint32_t mid = read_bdat_uint(itm_wpn, wpn_nm, wpn_id);
        if (!mid) return {};
        return {
            sanitize_bdat_name(lookup_ms_raw(host_zh.itm_wpn, guest_wpn_ms, ms_wpn_col, mid)),
            sanitize_bdat_name(lookup_ms_raw(host_en.itm_wpn, guest_wpn_ms, ms_wpn_col, mid)),
        };
    };

    // Torna (Ira) has no CHR_Bl of its own for the nine playable heroes: CHR_Dr rows 17..25 (IraParam != 0) point
    // at their weapon rows through DefBlade1 (1124..1132). Those rows carry the placeholder name Utsuro in base
    // data, so classify them from CHR_Dr and display the driver's localized name (Jin, Lora, Haze, ...).
    std::unordered_map<uint32_t, std::pair<std::string, std::string>> torna_blade_names;
    std::unordered_set<uint32_t> torna_blade_ids;
    const BdatView chr_dr = open_bdat_view(find_bdat_table(main_base, "CHR_Dr"));
    if (chr_dr.valid) {
        const BdatCol dr_nm = find_bdat_col(chr_dr, "Name");
        const BdatCol dr_db1 = find_bdat_col(chr_dr, "DefBlade1");
        const BdatCol dr_ira = find_bdat_col(chr_dr, "IraParam");
        if (dr_nm.valid && dr_db1.valid && dr_ira.valid) {
            for (uint32_t i = 0; i < chr_dr.row_cnt; ++i) {
                const uint32_t did = static_cast<uint32_t>(chr_dr.id_top) + i;
                if (read_bdat_uint(chr_dr, dr_ira, did) == 0u) continue;
                const uint32_t bid = read_bdat_uint(chr_dr, dr_db1, did);
                if (bid < kBladeIdMin || (bid - kBladeIdMin) >= kBladeSlotCount) continue;
                const uint32_t name_id = read_bdat_uint(chr_dr, dr_nm, did);
                std::string zh = sanitize_bdat_name(
                    lookup_ms_raw(host_zh.chr_dr, guest_dr_ms, ms_dr_col, name_id));
                std::string en = sanitize_bdat_name(
                    lookup_ms_raw(host_en.chr_dr, guest_dr_ms, ms_dr_col, name_id));
                if (zh.empty() && en.empty()) continue;
                torna_blade_names[bid] = {std::move(zh), std::move(en)};
                torna_blade_ids.insert(bid);
            }
        }
    }

    // 1. Collect all ITM_PcWpn IDs created by Core Chips (excludes unused/enemy/unlocalized rows).
    std::unordered_set<uint32_t> usable_wpn_ids;
    if (itm_chip.valid) {
        std::vector<BdatCol> chip_cols;
        chip_cols.reserve(38);
        for (int k = 1; k <= 38; ++k) {
            char cname[24];
            std::snprintf(cname, sizeof(cname), "CreateWpn%d", k);
            BdatCol c = find_bdat_col(itm_chip, cname);
            if (c.valid) chip_cols.push_back(c);
        }
        for (uint32_t i = 0; i < itm_chip.row_cnt; ++i) {
            const uint32_t cid = static_cast<uint32_t>(itm_chip.id_top) + i;
            for (const BdatCol& col : chip_cols) {
                const uint32_t wid = read_bdat_uint(itm_chip, col, cid);
                if (wid != 0u) usable_wpn_ids.insert(wid);
            }
        }
    }

    // 2. Classify CHR_Bl into playable Unique/Story/DLC Blades and Common Blade templates.
    const BdatCol bl_nm = find_bdat_col(chr_bl, "Name");
    const BdatCol bl_wt = find_bdat_col(chr_bl, "WeaponType");
    const BdatCol bl_dw = find_bdat_col(chr_bl, "DefWeapon");
    const BdatCol bl_pr = find_bdat_col(chr_bl, "PrivateWpnR");
    const BdatCol bl_pl = find_bdat_col(chr_bl, "PrivateWpnL");
    const BdatCol bl_sort_cn = find_bdat_col(chr_bl, "sortCN");
    const BdatCol bl_sort_gb = find_bdat_col(chr_bl, "sortGB");
    const BdatCol bl_flag = find_bdat_col(chr_bl, "Flag");
    if (!bl_nm.valid || !bl_wt.valid || !bl_dw.valid) return false;

    using SkinKey = std::tuple<uint8_t, uint16_t, uint16_t>;
    struct SkinRec {
        uint8_t is_exclusive = 0;
        std::string name_zh;
        std::string name_en;
    };
    std::map<SkinKey, SkinRec> skin_map;

    struct PendingPrivSkin {
        uint8_t wt = 0;
        uint16_t pr = 0;
        uint16_t pl = 0;
        std::string label_zh;
        std::string label_en;
    };
    std::vector<PendingPrivSkin> priv_skins;

    size_t unique_count = 0;
    size_t common_count = 0;
    size_t torna_count = 0;
    const bool has_sort_cols = bl_sort_cn.valid || bl_sort_gb.valid;

    for (uint32_t i = 0; i < chr_bl.row_cnt; ++i) {
        const uint32_t bid = static_cast<uint32_t>(chr_bl.id_top) + i;
        if (bid < kBladeIdMin || (bid - kBladeIdMin) >= kBladeSlotCount) continue;
        if (canonical_blade_id(bid) != bid) continue;
        const uint32_t wt = read_bdat_uint(chr_bl, bl_wt, bid);
        if (wt == 0 || wt > 255u) continue;

        const uint32_t nm_id = read_bdat_uint(chr_bl, bl_nm, bid);
        const uint32_t dw_id = read_bdat_uint(chr_bl, bl_dw, bid);
        const uint32_t pr = read_bdat_uint(chr_bl, bl_pr, bid);
        const uint32_t pl = read_bdat_uint(chr_bl, bl_pl, bid);
        const uint32_t flag = bl_flag.valid ? read_bdat_uint(chr_bl, bl_flag, bid) : 0u;
        const bool has_sort = has_sort_cols
            ? ((bl_sort_cn.valid && read_bdat_uint(chr_bl, bl_sort_cn, bid) != 0u) ||
               (bl_sort_gb.valid && read_bdat_uint(chr_bl, bl_sort_gb, bid) != 0u))
            : (nm_id != 0u);

        const auto torna_it = torna_blade_names.find(bid);
        const bool is_torna = (torna_it != torna_blade_names.end());
        std::string raw_zh;
        std::string raw_en;
        BladeClass cls = BladeClass::Unique;
        if (is_torna) {
            raw_zh = torna_it->second.first;
            raw_en = torna_it->second.second;
        } else {
            raw_zh = lookup_ms_raw(host_zh.chr_bl, guest_bl_ms, ms_bl_col, nm_id);
            raw_en = lookup_ms_raw(host_en.chr_bl, guest_bl_ms, ms_bl_col, nm_id);
            const bool has_ml = (raw_zh.find("[ML:") != std::string::npos) ||
                                (raw_en.find("[ML:") != std::string::npos);
            cls = classify_blade_row(
                has_sort, nm_id, has_ml, flag,
                contains_japanese_kana(raw_zh), contains_japanese_kana(raw_en),
                pr != 0u || pl != 0u);
        }
        if (cls == BladeClass::Skip) continue;

        if (dw_id != 0u) usable_wpn_ids.insert(dw_id);

        const uint32_t wr = dw_id ? read_bdat_uint(itm_wpn, wpn_rr, dw_id) : 0u;
        const uint32_t wl = dw_id ? read_bdat_uint(itm_wpn, wpn_rl, dw_id) : 0u;
        uint16_t def_r = 0, def_l = 0;
        compute_blade_default_rsc(
            static_cast<uint16_t>(std::min<uint32_t>(pr, 0xFFFFu)),
            static_cast<uint16_t>(std::min<uint32_t>(pl, 0xFFFFu)),
            static_cast<uint16_t>(std::min<uint32_t>(wr, 0xFFFFu)),
            static_cast<uint16_t>(std::min<uint32_t>(wl, 0xFFFFu)),
            def_r, def_l);

        auto [wt_zh, wt_en] = lookup_wt_pair(wt);
        auto [dw_zh, dw_en] = lookup_wpn_pair(dw_id);

        BladeEntry entry;
        entry.id = static_cast<uint16_t>(bid);
        entry.is_unique = (cls == BladeClass::Unique) ? 1u : 0u;
        entry.wpn_type = static_cast<uint8_t>(wt);
        entry.def_r = def_r;
        entry.def_l = def_l;
        if (entry.is_unique) {
            entry.name_zh = sanitize_bdat_name(raw_zh);
            entry.name_en = sanitize_bdat_name(raw_en);
            if (entry.id == kPneumaBladeId && entry.name_zh.empty() && entry.name_en.empty()) {
                // CHR_Bl Name=3 holds the [ML:HomuriName ] macro (the text engine substitutes Pneuma's name at
                // runtime). Use the project's existing Pneuma naming so the list and search box do not show the
                // default weapon's name as the Blade name.
                entry.name_zh = "灵";
                entry.name_en = "Pneuma";
            }
            ++unique_count;
            if (is_torna) ++torna_count;
            if (pr != 0u || pl != 0u) {
                priv_skins.push_back(PendingPrivSkin{
                    static_cast<uint8_t>(wt),
                    static_cast<uint16_t>(std::min<uint32_t>(pr, 0xFFFFu)),
                    static_cast<uint16_t>(std::min<uint32_t>(pl, 0xFFFFu)),
                    format_exclusive_label(entry.name_zh, dw_zh),
                    format_exclusive_label(entry.name_en, dw_en),
                });
            }
        } else {
            ++common_count;
        }
        entry.wpn_type_zh = std::move(wt_zh);
        entry.wpn_type_en = std::move(wt_en);
        entry.def_wpn_zh = std::move(dw_zh);
        entry.def_wpn_en = std::move(dw_en);
        out_blades.push_back(std::move(entry));
    }

    // Mark Torna Blade names that collide with base-game rows, and keep fallback (#id) disambiguation for mods.
    if (!torna_blade_ids.empty()) {
        std::unordered_set<std::string> other_zh;
        std::unordered_set<std::string> other_en;
        for (const BladeEntry& b : out_blades) {
            if (torna_blade_ids.count(b.id)) continue;
            if (!b.name_zh.empty()) other_zh.insert(b.name_zh);
            if (!b.name_en.empty()) other_en.insert(b.name_en);
        }
        for (BladeEntry& b : out_blades) {
            if (!torna_blade_ids.count(b.id)) continue;
            // Mythra/Brighid/Aegaeon also have base-game rows: mark the Torna copy instead of suffixing both.
            if (other_zh.count(b.name_zh)) b.name_zh += "（伊拉）";
            if (other_en.count(b.name_en)) b.name_en += " (Torna)";
        }
    }
    std::map<std::string, int> blade_zh_counts;
    std::map<std::string, int> blade_en_counts;
    for (const BladeEntry& b : out_blades) {
        if (!b.name_zh.empty()) ++blade_zh_counts[b.name_zh];
        if (!b.name_en.empty()) ++blade_en_counts[b.name_en];
    }
    for (BladeEntry& b : out_blades) {
        if (!b.name_zh.empty() && blade_zh_counts[b.name_zh] > 1) {
            b.name_zh += " (#" + std::to_string(b.id) + ")";
        }
        if (!b.name_en.empty() && blade_en_counts[b.name_en] > 1) {
            b.name_en += " (#" + std::to_string(b.id) + ")";
        }
    }

    // 3. Collect usable player weapon skins from ITM_PcWpn + Unique Blade PrivateWpnR/L.
    for (uint32_t i = 0; i < itm_wpn.row_cnt; ++i) {
        const uint32_t rid = static_cast<uint32_t>(itm_wpn.id_top) + i;
        const uint32_t wt = read_bdat_uint(itm_wpn, wpn_wt, rid);
        const uint32_t rr = read_bdat_uint(itm_wpn, wpn_rr, rid);
        const uint32_t rl = read_bdat_uint(itm_wpn, wpn_rl, rid);
        const uint32_t nm = wpn_nm.valid ? read_bdat_uint(itm_wpn, wpn_nm, rid) : 0u;
        const bool ref_ok = !itm_chip.valid || (usable_wpn_ids.count(rid) > 0u);
        auto [wzh, wen] = lookup_wpn_pair(rid);
        if (!is_usable_weapon_row(wt, rr, rl, nm, ref_ok, wzh, wen)) continue;

        const SkinKey key{static_cast<uint8_t>(wt), static_cast<uint16_t>(rr), static_cast<uint16_t>(rl)};
        auto it = skin_map.find(key);
        if (it == skin_map.end()) {
            skin_map.emplace(key, SkinRec{0, std::move(wzh), std::move(wen)});
        } else {
            if (it->second.name_zh.empty() && !wzh.empty()) it->second.name_zh = std::move(wzh);
            if (it->second.name_en.empty() && !wen.empty()) it->second.name_en = std::move(wen);
        }
    }

    for (PendingPrivSkin& pk_item : priv_skins) {
        const SkinKey pk{pk_item.wt, pk_item.pr, pk_item.pl};
        auto pit = skin_map.find(pk);
        if (pit == skin_map.end()) {
            skin_map.emplace(pk, SkinRec{1, std::move(pk_item.label_zh), std::move(pk_item.label_en)});
        } else {
            pit->second.is_exclusive = 1;
            if (pit->second.name_zh.empty() && !pk_item.label_zh.empty()) pit->second.name_zh = std::move(pk_item.label_zh);
            if (pit->second.name_en.empty() && !pk_item.label_en.empty()) pit->second.name_en = std::move(pk_item.label_en);
        }
    }

    // Disambiguate identical display names inside the same weapon type per language.
    std::map<std::pair<uint8_t, std::string>, int> zh_counts;
    std::map<std::pair<uint8_t, std::string>, int> en_counts;
    std::map<uint8_t, std::pair<std::string, std::string>> wt_names;
    for (const auto& kv : skin_map) {
        const uint8_t wt = std::get<0>(kv.first);
        if (wt_names.find(wt) == wt_names.end()) wt_names.emplace(wt, lookup_wt_pair(wt));
        if (!kv.second.name_zh.empty()) ++zh_counts[{wt, kv.second.name_zh}];
        if (!kv.second.name_en.empty()) ++en_counts[{wt, kv.second.name_en}];
    }

    out_skins.reserve(skin_map.size());
    for (const auto& kv : skin_map) {
        const uint8_t wt = std::get<0>(kv.first);
        const uint16_t rr = std::get<1>(kv.first);
        const uint16_t rl = std::get<2>(kv.first);
        const SkinRec& rec = kv.second;
        const std::string suffix = " (#" + std::to_string(rr) + (rl ? ("," + std::to_string(rl)) : "") + ")";

        std::string lzh = rec.name_zh;
        if (lzh.empty()) {
            lzh = "Rsc (" + std::to_string(rr) + (rl ? ("," + std::to_string(rl)) : "") + ")";
        } else if (zh_counts[{wt, rec.name_zh}] > 1) {
            lzh += suffix;
        }

        std::string len = rec.name_en;
        if (len.empty()) {
            len = "Rsc (" + std::to_string(rr) + (rl ? ("," + std::to_string(rl)) : "") + ")";
        } else if (en_counts[{wt, rec.name_en}] > 1) {
            len += suffix;
        }

        const auto& wtp = wt_names[wt];
        const std::string& wzh = !wtp.first.empty() ? wtp.first : (!wtp.second.empty() ? wtp.second : ("Type #" + std::to_string(wt)));
        const std::string& wen = !wtp.second.empty() ? wtp.second : (!wtp.first.empty() ? wtp.first : ("Type #" + std::to_string(wt)));

        SkinEntry sk;
        sk.rsc_r = rr;
        sk.rsc_l = rl;
        sk.wpn_type = wt;
        sk.is_exclusive = rec.is_exclusive;
        sk.label_cross_zh = "[" + wzh + "] " + lzh;
        sk.label_cross_en = "[" + wen + "] " + len;
        sk.label_zh = std::move(lzh);
        sk.label_en = std::move(len);
        out_skins.push_back(std::move(sk));
    }

    std::sort(out_blades.begin(), out_blades.end(), [](const BladeEntry& a, const BladeEntry& b) {
        if (a.is_unique != b.is_unique) return a.is_unique > b.is_unique;
        return a.id < b.id;
    });
    std::sort(out_skins.begin(), out_skins.end(), [](const SkinEntry& a, const SkinEntry& b) {
        if (a.wpn_type != b.wpn_type) return a.wpn_type < b.wpn_type;
        if (a.is_exclusive != b.is_exclusive) return a.is_exclusive > b.is_exclusive;
        if (a.rsc_r != b.rsc_r) return a.rsc_r < b.rsc_r;
        return a.rsc_l < b.rsc_l;
    });

    NXLOG_I("wpn_transmog",
            "loaded %zu blade(s) (%zu unique, %zu common, %zu torna) and %zu weapon skin(s) (arh_zh=%d, arh_en=%d)",
            out_blades.size(), unique_count, common_count, torna_count, out_skins.size(),
            host_zh.valid ? 1 : 0, host_en.valid ? 1 : 0);
    return !out_blades.empty() && !out_skins.empty();
}

void hook_weapon_rsc(::Ctx* c, uint64_t, void* user) {
    if (!c || !g_enabled.load(std::memory_order_relaxed)) return;
    const uint32_t bid = canonical_blade_id(static_cast<uint32_t>(c->x[20]));
    if (bid < kBladeIdMin) return;
    const size_t idx = static_cast<size_t>(bid - kBladeIdMin);
    if (idx >= kBladeSlotCount) return;
    const TransmogSlot slot = unpack_slot(g_atomic_slots[idx].load(std::memory_order_relaxed));
    const bool is_left = (user != nullptr);
    const uint16_t ov = is_left ? slot.l : slot.r;
    if (ov != 0) c->x[1] = static_cast<uint64_t>(ov);
}

// Safely queues a field party model reload so weapon changes appear immediately without depending on party_switch.
void apply_dirty(::Ctx* c) {
    if (!g_reload_pending.load(std::memory_order_acquire)) return;
    if (game::field_state().block != game::FieldBlock::None || game::queued_party_tasks() != 0) return;
    const uint64_t req = game::request_buffer_below_sp(c);
    if (!req) return;

    const uint64_t mb = g_main_base.load(std::memory_order_relaxed);
    if (!mb) return;

    const ::Ctx saved = *c;
    c->x[31] = req;
    const game::GameMode mode = game::query_game_mode(c);
    if (mode.in_battle) {
        *c = saved;
        return;  // Keep pending until battle ends
    }

    // Claim pending flags atomically only once we know we are free in the main-game field.
    g_reload_pending.store(false, std::memory_order_seq_cst);
    const bool force = g_reload_force.exchange(false, std::memory_order_acq_rel);
    std::array<uint64_t, 4> dirty{};
    for (size_t i = 0; i < 4; ++i) {
        dirty[i] = g_dirty_blades[i].exchange(0, std::memory_order_acq_rel);
    }

    auto is_dirty = [&](uint32_t id) {
        id = canonical_blade_id(id);
        if (id < kBladeIdMin) return false;
        const size_t idx = static_cast<size_t>(id - kBladeIdMin);
        return idx < kBladeSlotCount && (dirty[idx >> 6] & (1ull << (idx & 63u))) != 0ull;
    };

    // Torna (Ira): the nine playable heroes are CHR_Dr 17..25 and their DefBlade1 weapon rows are catalogued.
    // On retail Torna fillFromCurrentParty produces an empty request, yet enqueuePartyChange still rebuilds the
    // current models (verified live), so reload on any pending Torna change instead of matching party Blade slots.
    bool should_reload = force || mode.ira;
    if (!should_reload) {
        game::fill_party_request(c, req);
        for (int s = 0; s < 3 && !should_reload; ++s) {
            const uint64_t slot = req + static_cast<uint64_t>(s) * 20ull;
            uint32_t driver = 0;
            read_guest(slot, driver);
            if (driver == 0) break;
            const bool mythra_active = (driver == 1u) && game::is_mythra_active_on_rex(c);
            for (int b = 0; b < 3; ++b) {
                uint16_t blade = 0;
                read_guest(slot + 8ull + static_cast<uint64_t>(b) * 2ull, blade);
                const uint16_t disp = resolve_party_display_blade_id(driver, blade, mythra_active);
                if (is_dirty(blade) || is_dirty(disp)) {
                    should_reload = true;
                    break;
                }
                // fillFromCurrentParty stores 1001 on Rex for all Aegis forms, so a Pneuma (1003/1074) slot
                // change is not visible in the raw request; the Pneuma model load still needs the reload.
                if (driver == 1u && blade == kPyraBladeId &&
                    (is_dirty(kMythraBladeId) || is_dirty(kPneumaBladeId))) {
                    should_reload = true;
                    break;
                }
            }
        }
    }

    if (should_reload) {
        if (force || mode.ira) game::fill_party_request(c, req);
        c->x[0] = req + 0x120ull;
        nxrt::dispatch_call(c, mb + 0x31c420ull);  // keep the party's positions
        c->x[0] = req;
        nxrt::dispatch_call(c, mb + 0x63ddb0ull);  // enqueuePartyChange(req)
        NXLOG_I("wpn_transmog", "party weapon reload queued (task=%u, force=%d, torna=%d)",
                static_cast<unsigned>(c->x[0]), force ? 1 : 0, mode.ira ? 1 : 0);
    }
    *c = saved;
}

void wrap_game_applet_update(::Ctx* c) {
    if (c) apply_dirty(c);
    if (g_orig_game_applet_update) g_orig_game_applet_update(c);
}

}  // namespace

void arm_301(uint64_t main_base) {
    g_main_base.store(main_base, std::memory_order_relaxed);
    game::set_main_base(main_base);
    sync_config();

    nxrt::hook_add_inline(main_base + kRvaBladeMainR, hook_weapon_rsc, nullptr);
    nxrt::hook_add_inline(main_base + kRvaDriverMainR, hook_weapon_rsc, nullptr);
    nxrt::hook_add_inline(main_base + kRvaBladeOffL, hook_weapon_rsc, reinterpret_cast<void*>(1));
    nxrt::hook_add_inline(main_base + kRvaDriverOffL, hook_weapon_rsc, reinterpret_cast<void*>(1));

    const uint64_t va = main_base + 0x149250ull;  // GameApplet::update (chains cleanly with party_switch/wardrobe)
    g_orig_game_applet_update = nxrt::fn_lookup(va);
    if (g_orig_game_applet_update) {
        nxrt::fn_register(va, wrap_game_applet_update);
        NXLOG_I("wpn_transmog", "armed 4 weapon resource hooks + GameApplet reload trigger (default OFF)");
    } else {
        NXLOG_W("wpn_transmog", "GameApplet::update 0x%llx NOT found; live reload will need Blade menu swap",
                static_cast<unsigned long long>(va));
    }
}

void sync_config() {
    const uint64_t cgen = nxrt::config_generation();
    if (g_initialized.load(std::memory_order_acquire) &&
        cgen == g_last_config_gen.load(std::memory_order_acquire)) {
        return;
    }

    const bool en = nxrt::config_get_bool("xc2", "weapon_transmog", false);
    const bool was_en = g_enabled.exchange(en, std::memory_order_relaxed);
    const bool init = g_initialized.load(std::memory_order_acquire);

    if (init && was_en != en) {
        request_reload_all();
    }

    // Fast-path: zero allocations or mutex locks while disabled after initial sync.
    if (!en && init) {
        if (nxrt::config_generation() == cgen) {
            g_last_config_gen.store(cgen, std::memory_order_release);
        }
        return;
    }

    const std::string ini_slots = nxrt::config_get_str("xc2", "weapon_transmog_slots", "");
    std::lock_guard<std::mutex> lk(ui().mu);
    if (!ui().load_attempted || ini_slots != ui().last_ini_slots) {
        const bool was_loaded = ui().load_attempted;
        ui().load_attempted = true;
        ui().last_ini_slots = ini_slots;
        parse_slots(ini_slots, ui().shadow.data(), kBladeSlotCount);
        publish_slots_atomic_locked();
        if (was_loaded && en) request_reload_all();
    }
    g_initialized.store(true, std::memory_order_release);
    if (nxrt::config_generation() == cgen) {
        g_last_config_gen.store(cgen, std::memory_order_release);
    }
}

bool enabled() {
    return g_enabled.load(std::memory_order_relaxed);
}

void draw_f1_ui(bool lang_zh) {
    UiState& s = ui();
    std::lock_guard<std::mutex> lk(s.mu);

    auto tr = [lang_zh](const char* zh, const char* en) -> const char* { return lang_zh ? zh : en; };

    const uint64_t mb = g_main_base.load(std::memory_order_relaxed);
    if (!s.loaded && mb != 0) {
        s.loaded = load_catalog_from_bdat(mb, s.blades, s.skins);
        s.selected_blade_idx = clamp_blade_selection(s.selected_blade_idx, s.blades.size());
    }

    if (!s.loaded) {
        ImGui::TextDisabled("%s", tr("等待游戏 BDAT 数据就绪（进入主菜单或存档读图后点击刷新）...",
                                      "Waiting for game BDAT tables (load into the menu/field, then click Refresh)..."));
        if (ImGui::Button(tr("刷新游戏武器表##wtm_retry", "Refresh catalog##wtm_retry"))) {
            if (mb != 0) {
                s.loaded = load_catalog_from_bdat(mb, s.blades, s.skins);
                s.selected_blade_idx = clamp_blade_selection(s.selected_blade_idx, s.blades.size());
            }
        }
        return;
    }

    bool changed = false;
    uint16_t changed_blade_id = 0;
    bool bulk_changed = false;

    if (ImGui::Button(tr("一键：全部稀有/剧情异刃锁定初始外观##wtm_lock_all",
                         "Lock all Rare/Story Blades to default##wtm_lock_all"))) {
        apply_lock_unique_defaults(s.blades, s.shadow.data(), kBladeSlotCount);
        changed = true;
        bulk_changed = true;
    }
    ImGui::SameLine();
    if (ImGui::Button(tr("全部恢复跟随芯片##wtm_reset_all", "Reset all to chip##wtm_reset_all"))) {
        s.shadow.fill(TransmogSlot{0, 0});
        changed = true;
        bulk_changed = true;
    }
    ImGui::SameLine();
    if (ImGui::Button(tr("立即刷新 3D 武器##wtm_refresh_3d", "Refresh 3D weapon now##wtm_refresh_3d"))) {
        request_reload_all();
    }
    ImGui::SameLine();
    if (ImGui::Button(tr("重载表##wtm_reload", "Reload##wtm_reload"))) {
        if (mb != 0) {
            s.loaded = load_catalog_from_bdat(mb, s.blades, s.skins);
            s.selected_blade_idx = clamp_blade_selection(s.selected_blade_idx, s.blades.size());
        }
    }

    ImGui::SetNextItemWidth(std::min(260.0f, ImGui::GetContentRegionAvail().x * 0.45f));
    ImGui::InputTextWithHint("##wtm_search",
                             tr("搜索异刃 / 武器类型 / 外观名称...", "Search Blade / type / weapon..."),
                             s.search, sizeof(s.search));
    ImGui::SameLine();
    ImGui::Checkbox(tr("仅稀有/剧情/DLC异刃##wtm_uniq", "Rare/Story/DLC only##wtm_uniq"), &s.unique_only);
    ImGui::SameLine();
    ImGui::Checkbox(tr("跨大类（可能穿模）##wtm_cross", "Cross-type (may clip)##wtm_cross"), &s.cross_type);

    const float avail_w = ImGui::GetContentRegionAvail().x;
    const float pane_h = std::max(240.0f, ImGui::GetFrameHeight() * 13.5f);
    const float left_w = std::max(180.0f, avail_w * 0.38f);

    if (ImGui::BeginChild("##wtm_blades", ImVec2(left_w, pane_h), ImGuiChildFlags_Borders)) {
        for (int i = 0; i < static_cast<int>(s.blades.size()); ++i) {
            const BladeEntry& b = s.blades[static_cast<size_t>(i)];
            if (s.unique_only && !b.is_unique) continue;

            const std::string bname = blade_display_name(b, lang_zh);
            const std::string wtname = wpn_type_display_name(b, lang_zh);
            if (s.search[0] != '\0' &&
                !contains_icase(bname, s.search) &&
                !contains_icase(wtname, s.search) &&
                !contains_icase(b.name_zh, s.search) &&
                !contains_icase(b.name_en, s.search)) {
                continue;
            }

            const size_t idx = static_cast<size_t>(b.id - kBladeIdMin);
            const bool has_ov = (idx < kBladeSlotCount) && (s.shadow[idx].r != 0 || s.shadow[idx].l != 0);
            char row[224];
            std::snprintf(row, sizeof(row), "%s[%s] %s##wtm_b%u",
                          has_ov ? "* " : "", wtname.c_str(), bname.c_str(), static_cast<unsigned>(b.id));
            if (ImGui::Selectable(row, s.selected_blade_idx == i)) {
                s.selected_blade_idx = i;
            }
        }
    }
    ImGui::EndChild();

    ImGui::SameLine();

    if (ImGui::BeginChild("##wtm_skins", ImVec2(0.0f, pane_h), ImGuiChildFlags_Borders)) {
        if (s.selected_blade_idx >= 0 && s.selected_blade_idx < static_cast<int>(s.blades.size())) {
            const BladeEntry& b = s.blades[static_cast<size_t>(s.selected_blade_idx)];
            const size_t idx = static_cast<size_t>(b.id - kBladeIdMin);
            const TransmogSlot cur = (idx < kBladeSlotCount) ? s.shadow[idx] : TransmogSlot{0, 0};

            const std::string bname = blade_display_name(b, lang_zh);
            const std::string wtname = wpn_type_display_name(b, lang_zh);
            const std::string dwname = def_wpn_display_name(b, lang_zh);

            ImGui::Text("%s  (%s | ID:%u)", bname.c_str(), wtname.c_str(), static_cast<unsigned>(b.id));
            if (cur.r == 0 && cur.l == 0) {
                ImGui::TextColored(ImVec4(0.65f, 0.72f, 0.82f, 1.0f),
                                   tr("当前：跟随核心芯片（原版） | 本刃初始：%s (%u,%u)",
                                      "Current: Follow Core Chip (Stock) | Default: %s (%u,%u)"),
                                   dwname.c_str(), static_cast<unsigned>(b.def_r), static_cast<unsigned>(b.def_l));
            } else {
                ImGui::TextColored(ImVec4(0.35f, 0.85f, 0.55f, 1.0f),
                                   tr("当前幻化 ID：(%u, %u) | 本刃初始：%s (%u,%u)",
                                      "Active Transmog ID: (%u, %u) | Default: %s (%u,%u)"),
                                   static_cast<unsigned>(cur.r), static_cast<unsigned>(cur.l),
                                   dwname.c_str(), static_cast<unsigned>(b.def_r), static_cast<unsigned>(b.def_l));
            }

            if ((b.def_r != 0 || b.def_l != 0) &&
                ImGui::Button(tr("锁定为本刃初始外观##wtm_one_def", "Set own default##wtm_one_def"))) {
                if (idx < kBladeSlotCount) {
                    s.shadow[idx] = TransmogSlot{b.def_r, b.def_l};
                    changed = true;
                    changed_blade_id = b.id;
                }
            }
            ImGui::SameLine();
            if (ImGui::Button(tr("恢复跟随芯片##wtm_one_rst", "Reset to chip##wtm_one_rst"))) {
                if (idx < kBladeSlotCount) {
                    s.shadow[idx] = TransmogSlot{0, 0};
                    changed = true;
                    changed_blade_id = b.id;
                }
            }
            ImGui::Separator();

            ImGui::SetNextItemWidth(std::min(240.0f, ImGui::GetContentRegionAvail().x));
            ImGui::InputTextWithHint("##wtm_skin_search",
                                     tr("筛选武器外观...", "Filter weapon skins..."),
                                     s.skin_search, sizeof(s.skin_search));

            if (ImGui::Selectable(tr("跟随当前核心芯片外观（原版）##wtm_stock",
                                     "Follow equipped Core Chip (Stock)##wtm_stock"),
                                  cur.r == 0 && cur.l == 0)) {
                if (idx < kBladeSlotCount) {
                    s.shadow[idx] = TransmogSlot{0, 0};
                    changed = true;
                    changed_blade_id = b.id;
                }
            }

            for (int j = 0; j < static_cast<int>(s.skins.size()); ++j) {
                const SkinEntry& sk = s.skins[static_cast<size_t>(j)];
                if (!s.cross_type && sk.wpn_type != b.wpn_type) continue;
                const std::string lbl = skin_display_label(sk, lang_zh, s.cross_type);
                const std::string alt_lbl = skin_display_label(sk, !lang_zh, s.cross_type);
                if (s.skin_search[0] != '\0' &&
                    !contains_icase(lbl, s.skin_search) &&
                    !contains_icase(alt_lbl, s.skin_search)) {
                    continue;
                }
                const bool sel = (cur.r == sk.rsc_r && cur.l == sk.rsc_l);
                const bool is_own = (sk.rsc_r == b.def_r && sk.rsc_l == b.def_l);
                char item[320];
                std::snprintf(item, sizeof(item), "%s%s##wtm_s%d",
                              is_own ? tr("[本刃默认] ", "[Default] ") : "", lbl.c_str(), j);
                if (ImGui::Selectable(item, sel) && idx < kBladeSlotCount) {
                    s.shadow[idx] = TransmogSlot{sk.rsc_r, sk.rsc_l};
                    changed = true;
                    changed_blade_id = b.id;
                }
            }
        } else {
            ImGui::TextDisabled("%s", tr("请在左侧选择一位异刃", "Select a Blade on the left"));
        }
    }
    ImGui::EndChild();

    ImGui::TextDisabled("%s", tr("提示：修改即时保存并在大地图探索时自动刷新出战 3D 武器（战斗/过场结束后自动生效，或点上方「立即刷新 3D 武器」）。",
                                  "Tip: Changes save live and auto-refresh engaged 3D weapons in the field (queued until battle/cutscene ends)."));
    if (!s.notice.empty()) {
        ImGui::TextColored(s.notice_err ? ImVec4(0.95f, 0.35f, 0.35f, 1.0f) : ImVec4(0.35f, 0.85f, 0.55f, 1.0f),
                           "%s", s.notice.c_str());
    }

    if (changed) {
        persist_slots_locked(lang_zh);
        if (bulk_changed) {
            request_reload_all();
        } else if (changed_blade_id != 0) {
            request_blade_reload(changed_blade_id);
        }
    }
}

}  // namespace xc2::weapon_transmog
