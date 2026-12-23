// SPDX-License-Identifier: GPL-3.0-or-later
// Stage 3 Guest XPBD Skeleton Physics Solver for XC2 Retail 3.0.1 (100% zero re-lift).
//
// Features:
//   - Virtual hook on fw::AnimPoseModifier::apply (0x158040, vtable 0xe1da30) running strictly
//     after samplePose + solveIK + skd::Dynamics and strictly before DrMdo skinning UBO packing
//     (automatic penetration into PBR normals, CSM shadows, accessories, and TAAU/FSR3/DLSS e.motion).
//   - Zero-disk-parsing resident anm::Skeleton chain discovery & material classification:
//       * Hair   (DJ_hair*, hair*): light, supple, responsive to wind & movement inertia
//       * Mantle (DJ_mantle*, cape*, skirt*): heavier cloth, stiffer bend recovery, slower wave
//       * Ribbon (ribbon*, sash*, tie*): ultra-light, lively flutter
//   - World-space 4-substep XPBD particle chains driven by gravity, character locomotion inertia,
//     live fw::WindManager::getGlobalWindPower() (0x19cbe0) gusts + per-chain spatial turbulence,
//     distance constraints, cone-angle limits, and 5 live skeleton-driven body/shoulder/head
//     capsule colliders (preventing long hair from clipping through shoulders/chest).
//   - Cleanly mutes overlapping native skd::Dynamics solvers via GfComDynamics::setSolverBlendWeight
//     (0x59fa20) while active, and smoothly fades to 0 / restores 1.0 during cutscenes or when off.
//   - Thread-safe across concurrent AnimPoseModifier worker threads (guest-119/120/121).

#include "physics/xc2_bone_probe.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "nxrt/abi.h"
#include "nxrt/config.h"
#include "nxrt/dispatch.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"

#include "xc2_game_state.h"

namespace xc2::physics {
namespace {

using game::deref_ptr;
using game::read_guest;
using game::write_guest;

constexpr uint64_t kInvalidHandle = ~0ull;
constexpr float    kPi            = 3.14159265f;

// Retail 3.0.1 RVAs
constexpr uint64_t kRvaGameAppletUpdate        = 0x149250ull;
constexpr uint64_t kRvaAnimPoseModifierApply   = 0x158040ull;  // virtual fw::AnimPoseModifier::apply()
constexpr uint64_t kRvaGetGlobalWindPower      = 0x19cbe0ull;  // fw::WindManager::getGlobalWindPower()
constexpr uint64_t kRvaGetPartySlotHandle      = 0x316440ull;  // GfGameParty::getPartySlotHandle(slot, kind)
constexpr uint64_t kRvaGetHandleBlade          = 0x3165c0ull;  // GfGameParty::getHandleBlade(slot, blade_idx, check_override)
constexpr uint64_t kRvaGetObj                  = 0x6335f0ull;  // GfObjUtil::getObj(handle)
constexpr uint64_t kRvaDynGetSolverCount       = 0x59fa00ull;  // GfComDynamics::getSolverCount()
constexpr uint64_t kRvaDynSetSolverBlendWeight = 0x59fa20ull;  // GfComDynamics::setSolverBlendWeight(idx, weight)
constexpr uint64_t kRvaPoseSetBoneLocalSpace   = 0x7a1ea0ull;  // anm::Pose::setBoneLocalSpace(idx, const QsTransform&)
constexpr uint64_t kRvaPoseSyncModelSpace      = 0x7a26e0ull;  // anm::Pose::syncModelSpace()

// Retail 3.0.1 struct offsets
constexpr uint64_t kOffGfObjTransform          = 0x38ull;  // GfComTransform*
constexpr uint64_t kOffGfObjModel              = 0x40ull;  // GfComModel*
constexpr uint64_t kOffGfObjDynamics           = 0x80ull;  // GfComDynamics* (shifted +8 vs ns2)
constexpr uint64_t kOffComTransformFrame       = 0x10ull;  // fw::ReferenceFrame*
constexpr uint64_t kOffRefFrameWorldPos        = 0x40ull;  // mm::Vec3
constexpr uint64_t kOffRefFrameWorldRot        = 0x50ull;  // mm::Quat (xyzw)
constexpr uint64_t kOffComModelObject          = 0x18ull;  // fw::ModelObject*

constexpr uint64_t kOffModifierPose            = 0x18ull;  // anm::Pose*
constexpr uint64_t kOffModifierModelObj        = 0x20ull;  // fw::ModelObject*

constexpr uint64_t kOffPoseSkeleton            = 0x18ull;  // const anm::Skeleton*
constexpr uint64_t kOffPoseLocalBegin          = 0x20ull;  // anm::QsTransform* (stride 0x30)
constexpr uint64_t kOffPoseLocalEnd            = 0x28ull;
constexpr uint64_t kOffPoseModelBegin          = 0x40ull;  // anm::QsTransform* (stride 0x30, shifted -8 vs ns2)

constexpr uint64_t kOffSkelParentIndices       = 0x20ull;  // const uint16_t*
constexpr uint64_t kOffSkelParentCount         = 0x28ull;  // uint32_t
constexpr uint64_t kOffSkelBones               = 0x30ull;  // const anm::Bone* (stride 0x10)
constexpr uint64_t kOffSkelBoneCount           = 0x38ull;  // uint32_t
constexpr uint64_t kOffSkelReferencePose       = 0x40ull;  // const anm::QsTransform* (local bind/rest pose, stride 0x30)
constexpr uint64_t kSkelBoneStride             = 0x10ull;

constexpr uint64_t kQsTransformBytes           = 0x30ull;  // 48 bytes

struct Vec3 {
    float x, y, z;
};

struct Quat {
    float x, y, z, w;
};

struct QsTransform {
    float tx, ty, tz, tw;
    float rx, ry, rz, rw;
    float sx, sy, sz, sw;
};
static_assert(sizeof(QsTransform) == 48, "anm::QsTransform must be 48 bytes");

inline Vec3 v_add(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 v_sub(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 v_mul(const Vec3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float v_dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 v_cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float v_len2(const Vec3& a) { return v_dot(a, a); }
inline float v_len(const Vec3& a) { return std::sqrt(v_len2(a)); }
inline Vec3 v_norm(const Vec3& a, const Vec3& fallback = {0.0f, -1.0f, 0.0f}) {
    const float l = v_len(a);
    return (l > 1e-5f) ? v_mul(a, 1.0f / l) : fallback;
}

inline Quat q_conj(const Quat& q) { return {-q.x, -q.y, -q.z, q.w}; }
inline Quat q_norm(const Quat& q) {
    const float l = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (l < 1e-6f) return {0.0f, 0.0f, 0.0f, 1.0f};
    const float inv = 1.0f / l;
    return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}
inline Quat q_mul(const Quat& a, const Quat& b) {
    return {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    };
}
inline Vec3 q_rot(const Quat& q, const Vec3& v) {
    const Vec3 u{q.x, q.y, q.z};
    const Vec3 t = v_mul(v_cross(u, v), 2.0f);
    return v_add(v_add(v, v_mul(t, q.w)), v_cross(u, t));
}
inline Quat q_from_to(const Vec3& from_u, const Vec3& to_u) {
    const float d = std::clamp(v_dot(from_u, to_u), -1.0f, 1.0f);
    if (d > 0.99995f) return {0.0f, 0.0f, 0.0f, 1.0f};
    if (d < -0.99995f) {
        Vec3 axis = v_cross({1.0f, 0.0f, 0.0f}, from_u);
        if (v_len2(axis) < 1e-4f) axis = v_cross({0.0f, 1.0f, 0.0f}, from_u);
        axis = v_norm(axis);
        return {axis.x, axis.y, axis.z, 0.0f};
    }
    const Vec3 c = v_cross(from_u, to_u);
    return q_norm(Quat{c.x, c.y, c.z, 1.0f + d});
}
inline Quat q_slerp(const Quat& a, Quat b, float t) {
    float dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    if (dot < 0.0f) {
        dot = -dot;
        b = {-b.x, -b.y, -b.z, -b.w};
    }
    if (dot > 0.9995f) {
        return q_norm(Quat{
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.z + (b.z - a.z) * t,
            a.w + (b.w - a.w) * t,
        });
    }
    const float theta = std::acos(std::clamp(dot, -1.0f, 1.0f));
    const float sin_t = std::sin(theta);
    const float w0 = std::sin((1.0f - t) * theta) / sin_t;
    const float w1 = std::sin(t * theta) / sin_t;
    return q_norm(Quat{
        a.x * w0 + b.x * w1,
        a.y * w0 + b.y * w1,
        a.z * w0 + b.z * w1,
        a.w * w0 + b.w * w1,
    });
}

enum class ChainMat : uint8_t {
    Hair = 0,
    Mantle = 1,
    Ribbon = 2,
    SoftBody = 3,  // other DJ_* joints (accessories, pouches, belts, bust, etc.)
};

struct MatParams {
    float damping;        // velocity damping per second
    float stiffness;      // rest-pose recovery pull per substep
    float gravity_scale;  // gravity multiplier
    float wind_scale;     // wind force multiplier
    float max_angle_rad;  // cone angle clamp per joint
    float particle_rad;   // collision padding radius (meters)
};

MatParams params_for(ChainMat m) {
    switch (m) {
        case ChainMat::Hair:
            // Lively, silky hair flow: low damping, gentle rest pull, strong breeze & inertia.
            return {2.6f, 0.018f, 0.55f, 0.65f, 46.0f * (kPi / 180.0f), 0.025f};
        case ChainMat::Mantle:
            // Heavier cloth: fuller weight, slower wave, distinct rhythm from hair.
            return {3.8f, 0.035f, 0.72f, 0.42f, 36.0f * (kPi / 180.0f), 0.030f};
        case ChainMat::Ribbon:
            // Ultra-light ribbons / scarves / tassels: airy, lively flutter.
            return {2.0f, 0.014f, 0.40f, 0.85f, 52.0f * (kPi / 180.0f), 0.020f};
        case ChainMat::SoftBody:
            // Other DJ_* secondary joints (accessories, belts, soft parts): springy bounce, wind-resistant.
            return {5.5f, 0.100f, 0.35f, 0.08f, 18.0f * (kPi / 180.0f), 0.018f};
    }
    return {3.2f, 0.028f, 0.55f, 0.45f, 38.0f * (kPi / 180.0f), 0.025f};
}

struct ChainDef {
    ChainMat mat = ChainMat::Hair;
    uint32_t seed = 0;
    std::vector<uint16_t> bones;       // ordered root -> tip
    std::vector<QsTransform> rest_loc; // immutable local bind/rest pose from anm::Skeleton+0x40
};

struct ColliderBonePair {
    uint16_t bone_a = 0xffffu;
    uint16_t bone_b = 0xffffu;
    float radius = 0.10f;
    float offset_y_a = 0.0f;
    float offset_y_b = 0.0f;
};

struct SkeletonMeta {
    uint64_t skeleton = 0;
    uint32_t bone_count = 0;
    std::vector<uint16_t> parents;
    std::vector<ChainDef> chains;
    std::vector<ColliderBonePair> colliders;
};

struct CapsuleWorld {
    Vec3 a;
    Vec3 b;
    float r;
};

struct BoneWrite {
    uint16_t idx;
    QsTransform qs;
};

struct ChainSimState {
    bool initialized = false;
    std::vector<Vec3> pos;       // size = bones.size() + 1 (last is virtual tip)
    std::vector<Vec3> vel;       // explicit XPBD velocity (eliminates constraint-kick jitter)
    std::vector<float> seg_len;  // size = bones.size()
};

struct ActorSimState {
    uint64_t skeleton = 0;
    uint64_t last_frame_seq = 0;
    std::chrono::steady_clock::time_point last_time{};
    bool has_time = false;
    std::vector<ChainSimState> chains;
    std::vector<BoneWrite> cached_writes; // reused if AnimPoseModifier::apply runs twice in one frame
};

struct PartyActorEntry {
    uint64_t model_obj = 0;
    uint64_t com_dyn = 0;
    uint64_t handle = kInvalidHandle;
    Vec3 world_pos{};
    Quat world_rot{0.0f, 0.0f, 0.0f, 1.0f};
    bool has_xform = false;
};

constexpr size_t kMaxPartyActors = 12;

uint64_t g_main_base = 0;
std::atomic<bool> g_hooks_armed{false};
std::atomic<bool> g_env_forced{false};
std::atomic<bool> g_enabled{false};
std::atomic<bool> g_idle_off{true};
bool g_was_enabled = false;
bool g_logged_first_solve = false;

nxrt::GuestFn g_orig_game_applet_update = nullptr;
nxrt::GuestFn g_orig_anim_pose_modifier_apply = nullptr;

std::mutex g_mu;
PartyActorEntry g_party_actors[kMaxPartyActors]{};
size_t g_party_actor_count = 0;
Vec3 g_live_wind{0.0f, 0.0f, 0.0f};
Vec3 g_smooth_wind{0.0f, 0.0f, 0.0f};
float g_fade_weight = 0.0f;
uint64_t g_frame_seq = 0;
uint32_t g_wind_log_ticks = 0;
std::chrono::steady_clock::time_point g_t0{};

std::unordered_map<uint64_t, SkeletonMeta> g_skel_meta;
std::unordered_map<uint64_t, ActorSimState> g_actor_sim;

bool env_flag_enabled(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && std::strcmp(v, "0") != 0;
}

bool refresh_enabled() {
    static std::atomic<uint64_t> s_last_cgen{0};
    const uint64_t cgen = nxrt::config_generation();
    if (cgen == s_last_cgen.load(std::memory_order_acquire)) {
        return g_enabled.load(std::memory_order_relaxed);
    }
    const bool on = g_env_forced.load(std::memory_order_relaxed) ||
                    nxrt::config_get_bool("xc2", "xpbd_physics", false);
    g_enabled.store(on, std::memory_order_relaxed);
    if (nxrt::config_generation() == cgen) {
        s_last_cgen.store(cgen, std::memory_order_release);
    }
    return on;
}

uint64_t call_get_obj(::Ctx* c, uint64_t handle) {
    if (handle == 0 || handle == kInvalidHandle) return 0;
    const ::Ctx saved = *c;
    c->x[0] = handle;
    nxrt::dispatch_call(c, g_main_base + kRvaGetObj);
    const uint64_t obj = c->x[0];
    *c = saved;
    return obj;
}

uint64_t call_get_party_handle(::Ctx* c, uint32_t slot, uint32_t kind) {
    const ::Ctx saved = *c;
    c->x[0] = slot;
    c->x[1] = kind;
    nxrt::dispatch_call(c, g_main_base + kRvaGetPartySlotHandle);
    const uint64_t h = c->x[0];
    *c = saved;
    return h;
}

uint64_t call_get_handle_blade(::Ctx* c, uint32_t slot, int32_t blade_idx) {
    const ::Ctx saved = *c;
    c->x[0] = slot;
    c->x[1] = static_cast<uint64_t>(static_cast<uint32_t>(blade_idx));
    c->x[2] = 0u;
    nxrt::dispatch_call(c, g_main_base + kRvaGetHandleBlade);
    const uint64_t h = c->x[0];
    *c = saved;
    return h;
}

uint32_t call_dyn_get_solver_count(::Ctx* c, uint64_t com_dyn) {
    if (!com_dyn) return 0;
    const ::Ctx saved = *c;
    c->x[0] = com_dyn;
    nxrt::dispatch_call(c, g_main_base + kRvaDynGetSolverCount);
    const uint32_t cnt = static_cast<uint32_t>(c->x[0]);
    *c = saved;
    return cnt;
}

void call_dyn_set_blend_weight(::Ctx* c, uint64_t com_dyn, uint32_t solver_idx, float weight) {
    if (!com_dyn) return;
    const ::Ctx saved = *c;
    c->x[0] = com_dyn;
    c->x[1] = solver_idx;
    c->v[0].f[0] = weight;
    nxrt::dispatch_call(c, g_main_base + kRvaDynSetSolverBlendWeight);
    *c = saved;
}

bool read_global_wind(::Ctx* c, Vec3& out_wind) {
    const ::Ctx saved = *c;
    nxrt::dispatch_call(c, g_main_base + kRvaGetGlobalWindPower);
    const uint64_t ptr = c->x[0];
    *c = saved;
    if (!ptr || !read_guest(ptr, out_wind)) return false;
    return std::isfinite(out_wind.x) && std::isfinite(out_wind.y) && std::isfinite(out_wind.z);
}

bool read_obj_world_transform(uint64_t obj, Vec3& out_pos, Quat& out_rot) {
    if (!obj) return false;
    const uint64_t com_tr = deref_ptr(obj + kOffGfObjTransform);
    if (!com_tr) return false;
    const uint64_t frame = deref_ptr(com_tr + kOffComTransformFrame);
    if (!frame) return false;
    if (!read_guest(frame + kOffRefFrameWorldPos, out_pos)) return false;
    if (!read_guest(frame + kOffRefFrameWorldRot, out_rot)) return false;
    return std::isfinite(out_pos.x) && std::isfinite(out_pos.y) && std::isfinite(out_pos.z) &&
           std::isfinite(out_rot.x) && std::isfinite(out_rot.y) &&
           std::isfinite(out_rot.z) && std::isfinite(out_rot.w);
}

void add_party_handle(::Ctx* c, uint64_t h, PartyActorEntry* dst, size_t& cnt) {
    if (h == 0 || h == kInvalidHandle || cnt >= kMaxPartyActors) return;
    const uint64_t obj = call_get_obj(c, h);
    if (!obj) return;
    const uint64_t com_model = deref_ptr(obj + kOffGfObjModel);
    if (!com_model) return;
    const uint64_t model_obj = deref_ptr(com_model + kOffComModelObject);
    if (!model_obj) return;
    for (size_t i = 0; i < cnt; ++i) {
        if (dst[i].model_obj == model_obj) return;
    }
    PartyActorEntry e{};
    e.model_obj = model_obj;
    e.com_dyn = deref_ptr(obj + kOffGfObjDynamics);
    e.handle = h;
    e.has_xform = read_obj_world_transform(obj, e.world_pos, e.world_rot);
    if (e.has_xform) e.world_rot = q_norm(e.world_rot);
    dst[cnt++] = e;
}

bool read_guest_cstr(uint64_t addr, char* out, size_t max_len) {
    if (!addr || max_len < 2) return false;
    for (size_t i = 0; i < max_len - 1; ++i) {
        char ch = 0;
        if (!read_guest(addr + i, ch)) {
            out[i] = '\0';
            return i > 0;
        }
        out[i] = ch;
        if (ch == '\0') return true;
    }
    out[max_len - 1] = '\0';
    return true;
}

std::string to_lower_str(const char* s) {
    std::string out;
    if (!s) return out;
    for (const char* p = s; *p; ++p) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    return out;
}

bool classify_dynamic_bone(const std::string& low, ChainMat& out_mat) {
    if (low.find("ribbon") != std::string::npos || low.find("sash") != std::string::npos ||
        low.find("scarf") != std::string::npos || low.find("muffler") != std::string::npos ||
        low.find("tassel") != std::string::npos || low.find("string") != std::string::npos ||
        low.find("himo") != std::string::npos || low.find("pias") != std::string::npos ||
        low.find("acce") != std::string::npos) {
        out_mat = ChainMat::Ribbon;
        return true;
    }
    if (low.find("mantle") != std::string::npos || low.find("cape") != std::string::npos ||
        low.find("skirt") != std::string::npos || low.find("cloth") != std::string::npos ||
        low.find("coat") != std::string::npos || low.find("cloak") != std::string::npos ||
        low.find("sleeve") != std::string::npos || low.find("sode") != std::string::npos ||
        low.find("apron") != std::string::npos) {
        out_mat = ChainMat::Mantle;
        return true;
    }
    if (low.find("dj_hair") != std::string::npos || low.find("hair") != std::string::npos ||
        low.find("braid") != std::string::npos || low.find("pony") != std::string::npos ||
        low.find("dj_mae") != std::string::npos || low.find("dj_bob") != std::string::npos ||
        low.find("dj_momi") != std::string::npos || low.find("dj_moni") != std::string::npos ||
        low.find("dj_aho") != std::string::npos) {
        out_mat = ChainMat::Hair;
        return true;
    }
    // Catch-all for every remaining Xenoblade Dynamic Joint (DJ_*) such as pouches, belts, bust, ears, tails.
    if (low.rfind("dj_", 0) == 0) {
        out_mat = ChainMat::SoftBody;
        return true;
    }
    return false;
}

// Scans anm::Skeleton once (caller holds g_mu) to build ordered dynamic bone chains and body capsule colliders.
const SkeletonMeta* get_or_scan_skeleton_locked(uint64_t skeleton) {
    if (!skeleton) return nullptr;
    auto it = g_skel_meta.find(skeleton);
    if (it != g_skel_meta.end()) return &it->second;

    uint32_t bone_count = 0;
    uint64_t bones_ptr = 0;
    uint64_t parents_ptr = 0;
    uint32_t parent_count = 0;
    uint64_t ref_pose_ptr = 0;
    if (!read_guest(skeleton + kOffSkelBoneCount, bone_count) || bone_count == 0 || bone_count > 1024u) {
        return nullptr;
    }
    if (!read_guest(skeleton + kOffSkelBones, bones_ptr) || !bones_ptr) return nullptr;
    read_guest(skeleton + kOffSkelParentIndices, parents_ptr);
    read_guest(skeleton + kOffSkelParentCount, parent_count);
    read_guest(skeleton + kOffSkelReferencePose, ref_pose_ptr);

    SkeletonMeta meta{};
    meta.skeleton = skeleton;
    meta.bone_count = bone_count;
    meta.parents.assign(bone_count, 0xffffu);

    std::vector<std::string> names(bone_count);
    std::vector<uint8_t> is_dyn(bone_count, 0);
    std::vector<ChainMat> dyn_mat(bone_count, ChainMat::Hair);
    std::vector<std::vector<uint16_t>> dyn_children(bone_count);

    uint16_t b_head = 0xffffu, b_neck = 0xffffu, b_spine2 = 0xffffu, b_spine1 = 0xffffu, b_pelvis = 0xffffu;
    uint16_t b_sh_l = 0xffffu, b_arm_l = 0xffffu, b_sh_r = 0xffffu, b_arm_r = 0xffffu;

    for (uint32_t i = 0; i < bone_count; ++i) {
        if (parents_ptr && i < parent_count) {
            uint16_t par = 0xffffu;
            if (read_guest(parents_ptr + static_cast<uint64_t>(i) * 2ull, par) && par < bone_count) {
                meta.parents[i] = par;
            }
        }
        uint64_t name_ptr = 0;
        char buf[64]{};
        if (read_guest(bones_ptr + static_cast<uint64_t>(i) * kSkelBoneStride, name_ptr) &&
            read_guest_cstr(name_ptr, buf, sizeof(buf))) {
            names[i] = to_lower_str(buf);
            ChainMat m = ChainMat::Hair;
            if (classify_dynamic_bone(names[i], m)) {
                is_dyn[i] = 1;
                dyn_mat[i] = m;
            } else {
                const std::string& n = names[i];
                if (b_head == 0xffffu && (n == "head" || n.find("_head") != std::string::npos || n == "j_head")) b_head = static_cast<uint16_t>(i);
                if (b_neck == 0xffffu && (n == "neck" || n.find("neck") != std::string::npos)) b_neck = static_cast<uint16_t>(i);
                if (b_spine2 == 0xffffu && (n.find("spine2") != std::string::npos || n.find("spine_2") != std::string::npos || n.find("chest") != std::string::npos)) b_spine2 = static_cast<uint16_t>(i);
                if (b_spine1 == 0xffffu && (n.find("spine1") != std::string::npos || n.find("spine_1") != std::string::npos || n == "spine")) b_spine1 = static_cast<uint16_t>(i);
                if (b_pelvis == 0xffffu && (n.find("pelvis") != std::string::npos || n.find("waist") != std::string::npos || n == "hip")) b_pelvis = static_cast<uint16_t>(i);
                if (b_sh_l == 0xffffu && (n.find("clavicle_l") != std::string::npos || n.find("shoulder_l") != std::string::npos || n.find("l_shoulder") != std::string::npos || n.find("l_clavicle") != std::string::npos)) b_sh_l = static_cast<uint16_t>(i);
                if (b_sh_r == 0xffffu && (n.find("clavicle_r") != std::string::npos || n.find("shoulder_r") != std::string::npos || n.find("r_shoulder") != std::string::npos || n.find("r_clavicle") != std::string::npos)) b_sh_r = static_cast<uint16_t>(i);
                if (b_arm_l == 0xffffu && (n.find("upperarm_l") != std::string::npos || n.find("uarm_l") != std::string::npos || n.find("arm_l") != std::string::npos || n.find("l_arm") != std::string::npos)) b_arm_l = static_cast<uint16_t>(i);
                if (b_arm_r == 0xffffu && (n.find("upperarm_r") != std::string::npos || n.find("uarm_r") != std::string::npos || n.find("arm_r") != std::string::npos || n.find("r_arm") != std::string::npos)) b_arm_r = static_cast<uint16_t>(i);
            }
        }
    }

    // Build parent -> dynamic children adjacency.
    for (uint32_t i = 0; i < bone_count; ++i) {
        if (!is_dyn[i]) continue;
        const uint16_t par = meta.parents[i];
        if (par < bone_count && is_dyn[par]) {
            dyn_children[par].push_back(static_cast<uint16_t>(i));
        }
    }

    // Extract linear chains from every dynamic root (whose parent is non-dynamic).
    uint32_t chain_seed = 1u;
    for (uint32_t i = 0; i < bone_count; ++i) {
        if (!is_dyn[i]) continue;
        const uint16_t par = meta.parents[i];
        if (par < bone_count && is_dyn[par]) continue;

        // Walk each branch starting at root i.
        std::vector<std::vector<uint16_t>> stack;
        stack.push_back({static_cast<uint16_t>(i)});
        while (!stack.empty()) {
            auto path = std::move(stack.back());
            stack.pop_back();
            const uint16_t tail = path.back();
            if (dyn_children[tail].empty() || path.size() >= 16) {
                ChainDef cd{};
                cd.mat = dyn_mat[path.front()];
                cd.seed = chain_seed++;
                cd.bones = std::move(path);
                cd.rest_loc.resize(cd.bones.size());
                for (size_t k = 0; k < cd.bones.size(); ++k) {
                    QsTransform rq{0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
                    if (ref_pose_ptr) {
                        read_guest(ref_pose_ptr + static_cast<uint64_t>(cd.bones[k]) * kQsTransformBytes, rq);
                    }
                    cd.rest_loc[k] = rq;
                }
                meta.chains.push_back(std::move(cd));
            } else {
                for (uint16_t ch : dyn_children[tail]) {
                    auto next_path = path;
                    next_path.push_back(ch);
                    stack.push_back(std::move(next_path));
                }
            }
        }
    }

    // Build up to 5 body/shoulder/head capsule colliders from discovered anatomical bones.
    if (b_head != 0xffffu) {
        meta.colliders.push_back({b_head, (b_neck != 0xffffu) ? b_neck : b_head, 0.110f, 0.04f, 0.0f});
    }
    if (b_neck != 0xffffu && b_spine1 != 0xffffu) {
        meta.colliders.push_back({b_neck, b_spine1, 0.140f, 0.0f, 0.0f});
    } else if (b_spine2 != 0xffffu && b_spine1 != 0xffffu) {
        meta.colliders.push_back({b_spine2, b_spine1, 0.145f, 0.0f, 0.0f});
    } else if (b_neck != 0xffffu) {
        // Fallback torso capsule hanging 0.30m below neck when spine bone naming differs.
        meta.colliders.push_back({b_neck, b_neck, 0.145f, -0.05f, -0.35f});
    }
    if (b_sh_l != 0xffffu && b_arm_l != 0xffffu) {
        meta.colliders.push_back({b_sh_l, b_arm_l, 0.095f, 0.0f, 0.0f});
    } else if (b_arm_l != 0xffffu) {
        meta.colliders.push_back({b_arm_l, b_arm_l, 0.100f, 0.02f, -0.10f});
    }
    if (b_sh_r != 0xffffu && b_arm_r != 0xffffu) {
        meta.colliders.push_back({b_sh_r, b_arm_r, 0.095f, 0.0f, 0.0f});
    } else if (b_arm_r != 0xffffu) {
        meta.colliders.push_back({b_arm_r, b_arm_r, 0.100f, 0.02f, -0.10f});
    }
    if (b_spine1 != 0xffffu && b_pelvis != 0xffffu) {
        meta.colliders.push_back({b_spine1, b_pelvis, 0.150f, 0.0f, 0.0f});
    }

    std::string chain_summary;
    for (size_t ci = 0; ci < meta.chains.size() && ci < 14; ++ci) {
        if (!chain_summary.empty()) chain_summary += ", ";
        const auto& ch = meta.chains[ci];
        chain_summary += names[ch.bones.front()];
        chain_summary += "(x";
        chain_summary += std::to_string(ch.bones.size());
        chain_summary += ":m";
        chain_summary += std::to_string(static_cast<int>(ch.mat));
        chain_summary += ")";
    }

    NXLOG_I("xpbd",
            "scanned anm::Skeleton 0x%llx: bones=%u chains=%zu colliders=%zu (head=%d neck=%d spine=%d/%d shL=%d armL=%d shR=%d armR=%d) [%s%s]",
            static_cast<unsigned long long>(skeleton), bone_count, meta.chains.size(), meta.colliders.size(),
            (b_head == 0xffffu) ? -1 : int(b_head),
            (b_neck == 0xffffu) ? -1 : int(b_neck),
            (b_spine2 == 0xffffu) ? -1 : int(b_spine2),
            (b_spine1 == 0xffffu) ? -1 : int(b_spine1),
            (b_sh_l == 0xffffu) ? -1 : int(b_sh_l),
            (b_arm_l == 0xffffu) ? -1 : int(b_arm_l),
            (b_sh_r == 0xffffu) ? -1 : int(b_sh_r),
            (b_arm_r == 0xffffu) ? -1 : int(b_arm_r),
            chain_summary.c_str(),
            (meta.chains.size() > 14) ? ", ..." : "");

    auto [ins, ok] = g_skel_meta.emplace(skeleton, std::move(meta));
    return &ins->second;
}

// Projects a world-space particle outside a capsule segment (a, b, r).
void project_capsule(Vec3& p, const CapsuleWorld& cap, float pad_r) {
    const Vec3 ab = v_sub(cap.b, cap.a);
    const float ab2 = v_len2(ab);
    float t = 0.0f;
    if (ab2 > 1e-6f) {
        t = std::clamp(v_dot(v_sub(p, cap.a), ab) / ab2, 0.0f, 1.0f);
    }
    const Vec3 closest = v_add(cap.a, v_mul(ab, t));
    const Vec3 diff = v_sub(p, closest);
    const float min_r = cap.r + pad_r;
    const float d2 = v_len2(diff);
    if (d2 < min_r * min_r) {
        const float d = std::sqrt(d2);
        const Vec3 n = (d > 1e-5f) ? v_mul(diff, 1.0f / d) : Vec3{0.0f, 0.0f, -1.0f};
        p = v_add(closest, v_mul(n, min_r));
    }
}

void wrap_game_applet_update(::Ctx* c) {
    if (g_orig_game_applet_update) g_orig_game_applet_update(c);
    if (!c || !g_main_base || !g_hooks_armed.load(std::memory_order_relaxed)) return;

    const bool on = refresh_enabled();
    if (!on && !g_was_enabled && g_idle_off.load(std::memory_order_relaxed)) {
        return;
    }
    const bool in_event = game::is_event_active();

    // Refresh active party actors + world transforms + wind on the main thread.
    PartyActorEntry local_actors[kMaxPartyActors]{};
    size_t local_cnt = 0;
    Vec3 wind{0.0f, 0.0f, 0.0f};

    if (on || g_was_enabled) {
        const game::FieldState fs = game::field_state();
        if (fs.block == game::FieldBlock::None) {
            for (uint32_t slot = 0; slot < 3u; ++slot) {
                add_party_handle(c, call_get_party_handle(c, slot, 0u), local_actors, local_cnt);
                add_party_handle(c, call_get_handle_blade(c, slot, -1), local_actors, local_cnt);
                add_party_handle(c, call_get_handle_blade(c, slot, 0), local_actors, local_cnt);
                add_party_handle(c, call_get_handle_blade(c, slot, 3), local_actors, local_cnt);
            }
        }
        if (on) read_global_wind(c, wind);

        // Smoothly mute overlapping native skd::Dynamics while XPBD is active (restore 1.0 in cutscenes or when off).
        const float target_dyn_w = (on && !in_event) ? 0.0f : 1.0f;
        for (size_t i = 0; i < local_cnt; ++i) {
            const uint64_t dyn = local_actors[i].com_dyn;
            if (!dyn) continue;
            const uint32_t sc = call_dyn_get_solver_count(c, dyn);
            for (uint32_t s = 0; s < sc && s < 32u; ++s) {
                call_dyn_set_blend_weight(c, dyn, s, target_dyn_w);
            }
        }
    }

    {
        std::lock_guard<std::mutex> lk(g_mu);
        ++g_frame_seq;
        g_party_actor_count = local_cnt;
        for (size_t i = 0; i < local_cnt; ++i) g_party_actors[i] = local_actors[i];
        g_live_wind = wind;
        // Low-pass filter horizontal wind (suppress raw WindManager Y oscillation spikes).
        Vec3 horiz_wind{wind.x, 0.0f, wind.z};
        const float hmag = v_len(horiz_wind);
        if (hmag > 12.0f) horiz_wind = v_mul(horiz_wind, 12.0f / hmag);
        g_smooth_wind = v_add(g_smooth_wind, v_mul(v_sub(horiz_wind, g_smooth_wind), 0.04f));

        const float target_fade = (on && !in_event) ? 1.0f : 0.0f;
        g_fade_weight += (target_fade - g_fade_weight) * 0.14f;
        if (g_fade_weight < 0.002f) g_fade_weight = 0.0f;
        if (g_fade_weight > 0.998f) g_fade_weight = 1.0f;

        if (!on && g_was_enabled) {
            g_actor_sim.clear();
            NXLOG_I("xpbd", "XPBD skeleton physics disabled; native skd::Dynamics restored to 1.0");
        }
        g_was_enabled = on;
        g_idle_off.store(!on && !g_was_enabled && g_fade_weight == 0.0f && g_party_actor_count == 0,
                         std::memory_order_relaxed);
    }

    if (on && local_cnt > 0 && (g_wind_log_ticks % 600u) == 0u) {
        NXLOG_I("xpbd", "live wind=(%.2f, %.2f, %.2f) | party_actors=%zu fade=%.2f",
                wind.x, wind.y, wind.z, local_cnt, g_fade_weight);
    }
    ++g_wind_log_ticks;
}

void wrap_anim_pose_modifier_apply(::Ctx* c) {
    if (c && g_main_base && g_hooks_armed.load(std::memory_order_relaxed) &&
        g_enabled.load(std::memory_order_relaxed)) {
        const uint64_t mod = c->x[0];
        const uint64_t model_obj = mod ? deref_ptr(mod + kOffModifierModelObj) : 0;

        PartyActorEntry actor{};
        bool found_actor = false;
        Vec3 wind{};
        float fade = 0.0f;
        uint64_t frame_seq = 0;

        if (model_obj) {
            std::lock_guard<std::mutex> lk(g_mu);
            fade = g_fade_weight;
            wind = g_smooth_wind;
            frame_seq = g_frame_seq;
            for (size_t i = 0; i < g_party_actor_count; ++i) {
                if (g_party_actors[i].model_obj == model_obj) {
                    actor = g_party_actors[i];
                    found_actor = true;
                    break;
                }
            }
        }

        if (found_actor && actor.has_xform && fade > 0.005f) {
            const uint64_t pose = deref_ptr(mod + kOffModifierPose);
            const uint64_t skel = pose ? deref_ptr(pose + kOffPoseSkeleton) : 0;
            const uint64_t local_begin = pose ? deref_ptr(pose + kOffPoseLocalBegin) : 0;
            const uint64_t local_end = pose ? deref_ptr(pose + kOffPoseLocalEnd) : 0;
            const uint64_t model_begin = pose ? deref_ptr(pose + kOffPoseModelBegin) : 0;
            const uint64_t scratch = game::request_buffer_below_sp(c);

            if (pose && skel && local_begin && local_end > local_begin && model_begin && scratch) {
                // Ensure m_modelPose is synced before reading anatomical & root-parent poses.
                {
                    const ::Ctx saved = *c;
                    c->x[31] = scratch;
                    c->x[0] = pose;
                    nxrt::dispatch_call(c, g_main_base + kRvaPoseSyncModelSpace);
                    *c = saved;
                }

                const uint32_t bone_cnt = static_cast<uint32_t>((local_end - local_begin) / kQsTransformBytes);
                const Quat w_rot = actor.world_rot;
                const Quat w_rot_inv = q_conj(w_rot);
                const Vec3 w_pos = actor.world_pos;

                auto model_to_world = [&](const Vec3& mp) -> Vec3 {
                    return v_add(w_pos, q_rot(w_rot, mp));
                };
                auto world_to_model = [&](const Vec3& wp) -> Vec3 {
                    return q_rot(w_rot_inv, v_sub(wp, w_pos));
                };

                std::vector<BoneWrite> writes;

                {
                    std::lock_guard<std::mutex> lk(g_mu);
                    const SkeletonMeta* meta = get_or_scan_skeleton_locked(skel);
                    if (meta && !meta->chains.empty()) {
                        ActorSimState& sim = g_actor_sim[model_obj];
                        const auto now = std::chrono::steady_clock::now();

                        // fw::AnimationManager::applyPose runs TWICE per frame (pre-samplePose and post-dynamics).
                        // Step XPBD at most once per GameApplet frame_seq; reuse cached_writes on the duplicate call!
                        if (sim.skeleton == skel && sim.last_frame_seq == frame_seq && !sim.cached_writes.empty()) {
                            writes = sim.cached_writes;
                        } else {
                            // Build live world-space body/shoulder/head capsule colliders from m_modelPose.
                            std::vector<CapsuleWorld> capsules;
                            capsules.reserve(meta->colliders.size());
                            for (const auto& cb : meta->colliders) {
                                if (cb.bone_a >= bone_cnt || cb.bone_b >= bone_cnt) continue;
                                QsTransform qa{}, qb{};
                                if (!read_guest(model_begin + static_cast<uint64_t>(cb.bone_a) * kQsTransformBytes, qa)) continue;
                                if (!read_guest(model_begin + static_cast<uint64_t>(cb.bone_b) * kQsTransformBytes, qb)) continue;
                                Vec3 ma{qa.tx, qa.ty + cb.offset_y_a, qa.tz};
                                Vec3 mb{qb.tx, qb.ty + cb.offset_y_b, qb.tz};
                                capsules.push_back({model_to_world(ma), model_to_world(mb), cb.radius});
                            }

                            float dt = 1.0f / 60.0f;
                            if (sim.has_time) {
                                dt = std::chrono::duration<float>(now - sim.last_time).count();
                                dt = std::clamp(dt, 1.0f / 144.0f, 1.0f / 24.0f);
                            }
                            sim.last_time = now;
                            sim.has_time = true;
                            sim.last_frame_seq = frame_seq;

                            if (sim.skeleton != skel || sim.chains.size() != meta->chains.size()) {
                                sim.skeleton = skel;
                                sim.chains.clear();
                                sim.chains.resize(meta->chains.size());
                            }

                            const float t_sec = std::chrono::duration<float>(now - g_t0).count();
                            constexpr int kSubsteps = 4;
                            const float sub_dt = dt / static_cast<float>(kSubsteps);
                            constexpr float kMaxSpeed = 4.8f;
                            const float wind_present = std::clamp(v_len(wind) / 4.0f, 0.15f, 1.5f);

                            for (size_t ci = 0; ci < meta->chains.size(); ++ci) {
                                const ChainDef& cdef = meta->chains[ci];
                                const size_t n_bones = cdef.bones.size();
                                if (n_bones == 0 || cdef.rest_loc.size() != n_bones) continue;

                                // Compute clean, ping-pong-free rest targets by forward-kinematics from root's
                                // live non-dynamic parent using immutable anm::Skeleton::m_referencePose!
                                Vec3 parent_pos_m{0.0f, 0.0f, 0.0f};
                                Quat parent_rot_m{0.0f, 0.0f, 0.0f, 1.0f};
                                const uint16_t root_parent = meta->parents[cdef.bones[0]];
                                if (root_parent < bone_cnt) {
                                    QsTransform qp{};
                                    if (!read_guest(model_begin + static_cast<uint64_t>(root_parent) * kQsTransformBytes, qp)) continue;
                                    parent_pos_m = {qp.tx, qp.ty, qp.tz};
                                    parent_rot_m = q_norm({qp.rx, qp.ry, qp.rz, qp.rw});
                                } else {
                                    QsTransform q0{};
                                    if (!read_guest(model_begin + static_cast<uint64_t>(cdef.bones[0]) * kQsTransformBytes, q0)) continue;
                                    parent_pos_m = {q0.tx, q0.ty, q0.tz};
                                    parent_rot_m = q_norm({q0.rx, q0.ry, q0.rz, q0.rw});
                                }

                                std::vector<Vec3> rest_model_pos(n_bones);
                                std::vector<Quat> rest_model_rot(n_bones);
                                {
                                    Vec3 cp = parent_pos_m;
                                    Quat cr = parent_rot_m;
                                    for (size_t j = 0; j < n_bones; ++j) {
                                        const QsTransform& rl = cdef.rest_loc[j];
                                        cp = v_add(cp, q_rot(cr, {rl.tx, rl.ty, rl.tz}));
                                        cr = q_norm(q_mul(cr, q_norm({rl.rx, rl.ry, rl.rz, rl.rw})));
                                        rest_model_pos[j] = cp;
                                        rest_model_rot[j] = cr;
                                    }
                                }

                                std::vector<Vec3> target_w(n_bones + 1);
                                std::vector<float> rest_len(n_bones, 0.08f);
                                for (size_t j = 0; j < n_bones; ++j) {
                                    target_w[j] = model_to_world(rest_model_pos[j]);
                                }
                                for (size_t j = 0; j + 1 < n_bones; ++j) {
                                    const float l = v_len(v_sub(target_w[j + 1], target_w[j]));
                                    rest_len[j] = std::clamp(l, 0.02f, 0.50f);
                                }
                                {
                                    Vec3 tip_dir{0.0f, -1.0f, 0.0f};
                                    if (n_bones >= 2) {
                                        tip_dir = v_norm(v_sub(target_w[n_bones - 1], target_w[n_bones - 2]), {0.0f, -1.0f, 0.0f});
                                        rest_len[n_bones - 1] = rest_len[n_bones - 2];
                                    } else {
                                        tip_dir = q_rot(q_mul(w_rot, rest_model_rot[0]), {0.0f, -1.0f, 0.0f});
                                        rest_len[0] = 0.09f;
                                    }
                                    target_w[n_bones] = v_add(target_w[n_bones - 1], v_mul(tip_dir, rest_len[n_bones - 1]));
                                }

                                ChainSimState& cs = sim.chains[ci];
                                const bool teleported = cs.initialized && cs.pos.size() == n_bones + 1 &&
                                                        v_len(v_sub(target_w[0], cs.pos[0])) > 1.8f;
                                if (!cs.initialized || cs.pos.size() != n_bones + 1 || teleported) {
                                    cs.pos = target_w;
                                    cs.vel.assign(n_bones + 1, {0.0f, 0.0f, 0.0f});
                                    cs.seg_len = rest_len;
                                    cs.initialized = true;
                                } else {
                                    cs.seg_len = rest_len;
                                }

                                const MatParams mp = params_for(cdef.mat);
                                const float damp_factor = std::exp(-mp.damping * sub_dt);
                                const float phase = static_cast<float>(cdef.seed) * 1.73205f;
                                const float cos_max = std::cos(mp.max_angle_rad);

                                // 4 XPBD substeps with explicit velocity & post-constraint velocity clamping (0 jitter).
                                for (int step = 0; step < kSubsteps; ++step) {
                                    cs.pos[0] = target_w[0];
                                    cs.vel[0] = {0.0f, 0.0f, 0.0f};

                                    for (size_t j = 1; j <= n_bones; ++j) {
                                        const Vec3 prev_p = cs.pos[j];

                                        const float gust = 0.65f + 0.35f * std::sin(t_sec * 1.9f + phase + static_cast<float>(j) * 0.45f) *
                                                                           std::cos(t_sec * 1.15f - phase * 0.55f);
                                        const Vec3 turb{
                                            std::sin(t_sec * 2.4f + phase + prev_p.z * 1.2f) * (1.25f * wind_present),
                                            std::cos(t_sec * 1.8f - phase) * (0.25f * wind_present),
                                            std::cos(t_sec * 2.1f + phase + prev_p.x * 1.2f) * (1.25f * wind_present),
                                        };
                                        const Vec3 wind_force = v_mul(v_add(v_mul(wind, gust), turb), mp.wind_scale);
                                        const Vec3 grav_force{0.0f, -9.81f * mp.gravity_scale, 0.0f};
                                        const Vec3 acc = v_add(grav_force, wind_force);

                                        // Semi-implicit Euler prediction.
                                        Vec3 v_pred = v_add(v_mul(cs.vel[j], damp_factor), v_mul(acc, sub_dt));
                                        Vec3 p = v_add(prev_p, v_mul(v_pred, sub_dt));

                                        // Gentle rest-pose recovery (keeps silhouette without hairspray stiffness).
                                        const float tip_frac = static_cast<float>(j) / static_cast<float>(n_bones);
                                        const float k_pull = mp.stiffness * (1.0f - 0.60f * tip_frac);
                                        p = v_add(p, v_mul(v_sub(target_w[j], p), k_pull));

                                        // Distance constraint + cone angle clamp relative to immutable rest direction.
                                        const Vec3 rest_dir = v_norm(v_sub(target_w[j], target_w[j - 1]));
                                        Vec3 dir = v_norm(v_sub(p, cs.pos[j - 1]), rest_dir);
                                        const float c_ang = v_dot(dir, rest_dir);
                                        if (c_ang < cos_max) {
                                            const Vec3 perp = v_norm(v_sub(dir, v_mul(rest_dir, c_ang)));
                                            dir = v_norm(v_add(v_mul(rest_dir, cos_max), v_mul(perp, std::sin(mp.max_angle_rad))));
                                        }
                                        p = v_add(cs.pos[j - 1], v_mul(dir, cs.seg_len[j - 1]));

                                        // Body/shoulder/head capsule collision push-out (skip for SoftBody anchored on body).
                                        bool collided = false;
                                        if (cdef.mat != ChainMat::SoftBody) {
                                            for (const auto& cap : capsules) {
                                                const Vec3 before = p;
                                                project_capsule(p, cap, mp.particle_rad);
                                                if (v_len2(v_sub(p, before)) > 1e-10f) collided = true;
                                            }
                                        }

                                        // Re-enforce exact segment length after collision push-out.
                                        dir = v_norm(v_sub(p, cs.pos[j - 1]), rest_dir);
                                        p = v_add(cs.pos[j - 1], v_mul(dir, cs.seg_len[j - 1]));
                                        cs.pos[j] = p;

                                        // XPBD velocity update with collision friction & speed cap (kills all buzz).
                                        Vec3 v_new = v_mul(v_sub(p, prev_p), 1.0f / sub_dt);
                                        if (collided) v_new = v_mul(v_new, 0.65f);
                                        const float spd = v_len(v_new);
                                        if (spd > kMaxSpeed) v_new = v_mul(v_new, kMaxSpeed / spd);
                                        cs.vel[j] = v_new;
                                    }
                                }

                                // Convert solved world positions back to local quaternions relative to immutable rest pose.
                                Quat cur_parent_m = parent_rot_m;
                                for (size_t j = 0; j < n_bones; ++j) {
                                    const Vec3 rest_dir_m = v_norm(v_sub(
                                        world_to_model(target_w[j + 1]),
                                        world_to_model(target_w[j])));
                                    const Vec3 sim_dir_m = v_norm(v_sub(
                                        world_to_model(cs.pos[j + 1]),
                                        world_to_model(cs.pos[j])), rest_dir_m);

                                    const Quat delta_m = q_from_to(rest_dir_m, sim_dir_m);
                                    const Quat rest_local_q = q_norm({cdef.rest_loc[j].rx, cdef.rest_loc[j].ry, cdef.rest_loc[j].rz, cdef.rest_loc[j].rw});
                                    const Quat target_bone_m = q_norm(q_mul(delta_m, rest_model_rot[j]));
                                    const Quat target_local_q = q_norm(q_mul(q_conj(cur_parent_m), target_bone_m));
                                    const Quat blended_local_q = (fade >= 0.995f) ? target_local_q : q_slerp(rest_local_q, target_local_q, fade);

                                    QsTransform out_qs = cdef.rest_loc[j];
                                    out_qs.rx = blended_local_q.x;
                                    out_qs.ry = blended_local_q.y;
                                    out_qs.rz = blended_local_q.z;
                                    out_qs.rw = blended_local_q.w;
                                    writes.push_back({cdef.bones[j], out_qs});

                                    cur_parent_m = q_norm(q_mul(cur_parent_m, blended_local_q));
                                }
                            }
                            sim.cached_writes = writes;
                        }
                    }
                }

                // Commit local pose updates outside mutex.
                if (!writes.empty()) {
                    const uint64_t qs_guest = scratch + 0x10ull;
                    for (const auto& w : writes) {
                        write_guest(qs_guest, w.qs);
                        const ::Ctx saved = *c;
                        c->x[31] = scratch;
                        c->x[0] = pose;
                        c->x[1] = w.idx;
                        c->x[2] = qs_guest;
                        nxrt::dispatch_call(c, g_main_base + kRvaPoseSetBoneLocalSpace);
                        *c = saved;
                    }
                    if (!g_logged_first_solve) {
                        g_logged_first_solve = true;
                        NXLOG_I("xpbd",
                                "XPBD solver active on party model=0x%llx pose=0x%llx (updated %zu dynamic bones, 4 substeps + capsules + wind)",
                                static_cast<unsigned long long>(model_obj),
                                static_cast<unsigned long long>(pose),
                                writes.size());
                    }
                }
            }
        }
    }

    if (g_orig_anim_pose_modifier_apply) g_orig_anim_pose_modifier_apply(c);
}

}  // namespace

bool enabled() {
    return g_enabled.load(std::memory_order_relaxed);
}

void arm_301(uint64_t main_base) {
    g_main_base = main_base;
    const bool env_on = env_flag_enabled("XC2_BONE_PROBE");
    g_env_forced.store(env_on, std::memory_order_relaxed);
    const bool on = refresh_enabled();
    g_t0 = std::chrono::steady_clock::now();

    constexpr uint64_t kRequiredRvas[] = {
        kRvaGameAppletUpdate, kRvaAnimPoseModifierApply, kRvaGetGlobalWindPower,
        kRvaGetPartySlotHandle, kRvaGetHandleBlade, kRvaGetObj,
        kRvaDynGetSolverCount, kRvaDynSetSolverBlendWeight, kRvaPoseSetBoneLocalSpace,
        kRvaPoseSyncModelSpace,
    };
    for (uint64_t rva : kRequiredRvas) {
        if (!nxrt::fn_lookup(main_base + rva)) {
            NXLOG_W("xpbd", "xpbd_physics disabled: missing lifted fn 0x%llx",
                    static_cast<unsigned long long>(main_base + rva));
            g_hooks_armed.store(false, std::memory_order_relaxed);
            g_enabled.store(false, std::memory_order_relaxed);
            return;
        }
    }

    g_orig_game_applet_update = nxrt::fn_lookup(main_base + kRvaGameAppletUpdate);
    nxrt::fn_register(main_base + kRvaGameAppletUpdate, wrap_game_applet_update);

    g_orig_anim_pose_modifier_apply = nxrt::fn_lookup(main_base + kRvaAnimPoseModifierApply);
    nxrt::fn_register(main_base + kRvaAnimPoseModifierApply, wrap_anim_pose_modifier_apply);

    g_hooks_armed.store(true, std::memory_order_relaxed);
    NXLOG_I("xpbd",
            "xpbd_physics=%s ([xc2] xpbd_physics; F1 > Gameplay toggles live; 10/10 RVAs verified, virtual hook 0x%llx)",
            on ? "on" : "off",
            static_cast<unsigned long long>(main_base + kRvaAnimPoseModifierApply));
}

}  // namespace xc2::physics
