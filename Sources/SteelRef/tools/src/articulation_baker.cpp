// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/tools/articulation_baker.hpp"

#include "steel_ref/dynamics/dynamics_kernels.hpp"
#include "steel_ref/dynamics/free_rotation.hpp"
#include "steel_ref/dynamics/integrate.hpp"
#include "steel_ref/dynamics/kinematics.hpp"
#include "steel_ref/dynamics/rod_material.hpp"
#include "steel_ref/math/algebra.hpp"
#include "steel_ref/math/spatial.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace steel_ref {

namespace {

constexpr uint64_t kCompilerVersionTag = 0x535445454C434D50ULL ^ 2ULL;  // "STEELCMP" v2

inline void fnv1a_mix_u64(uint64_t& h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
}

inline void fnv1a_mix_i32(uint64_t& h, int32_t v) noexcept {
    fnv1a_mix_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(v)));
}

inline void fnv1a_mix_f32(uint64_t& h, float v) noexcept {
    if (v == 0.0f) v = 0.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    fnv1a_mix_u64(h, static_cast<uint64_t>(bits));
}

inline void fnv1a_mix_vec3(uint64_t& h, const Vec3f& v) noexcept {
    fnv1a_mix_f32(h, v.x);
    fnv1a_mix_f32(h, v.y);
    fnv1a_mix_f32(h, v.z);
}

inline void fnv1a_mix_quat(uint64_t& h, const Quatf& q) noexcept {
    fnv1a_mix_f32(h, q.x);
    fnv1a_mix_f32(h, q.y);
    fnv1a_mix_f32(h, q.z);
    fnv1a_mix_f32(h, q.w);
}

inline void fnv1a_mix_transform(uint64_t& h, const Transformf& t) noexcept {
    fnv1a_mix_vec3(h, t.pos);
    fnv1a_mix_quat(h, t.rot);
}

inline bool joint_has_scalar_coords_local(JointType t) noexcept {
    return t == JointType::Prismatic || t == JointType::Revolute || t == JointType::D6;
}

void compute_art_body_span(
    const ModelData& m, int32_t art,
    int32_t& out_body_offset, int32_t& out_body_span
) {
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    if (j_start >= j_end) {
        out_body_offset = 0;
        out_body_span = 0;
        return;
    }
    int32_t min_b = m.joint_child[static_cast<size_t>(j_start)];
    int32_t max_b = min_b;
    for (int32_t j = j_start; j < j_end; ++j) {
        const int32_t c = m.joint_child[static_cast<size_t>(j)];
        if (c < min_b) min_b = c;
        if (c > max_b) max_b = c;
        const int32_t p = m.joint_parent[static_cast<size_t>(j)];
        if (p >= 0) {
            if (p < min_b) min_b = p;
            if (p > max_b) max_b = p;
        }
    }
    out_body_offset = min_b;
    out_body_span = max_b - min_b + 1;
}

std::vector<int32_t> build_art_dof_parent(const ModelData& m, int32_t art) {
    const int32_t j0 = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j1 = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t dof0 = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];
    std::vector<int32_t> dof_parent(static_cast<size_t>(nd), -1);
    std::vector<int32_t> last_dof_of_joint(static_cast<size_t>(j1 - j0), -1);
    for (int32_t j = j0; j < j1; ++j) {
        const int32_t lj = j - j0;
        const int32_t anc = m.joint_ancestor[static_cast<size_t>(j)];
        int32_t p_dof = (anc >= j0 && anc < j1) ? last_dof_of_joint[static_cast<size_t>(anc - j0)] : -1;
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        for (int32_t d = ds; d < de; ++d) {
            const int32_t ld = d - dof0;
            dof_parent[static_cast<size_t>(ld)] = p_dof;
            p_dof = ld;
        }
        last_dof_of_joint[static_cast<size_t>(lj)] = p_dof;
    }
    return dof_parent;
}

/// Fill-free reverse equilibrated Cholesky factorization (`H = L^T L`, lower-triangular `L`)
/// strictly along kinematic-tree ancestor paths. Zero fill-in across independent branches!
template <typename S>
void equilibrated_reverse_cholesky(
    const S* A, S* L, S* scale, const std::vector<int32_t>& dof_parent,
    int32_t n, const S& relative_load
) {
    const S zero = ops::zero<S>();
    const S one = ops::one<S>();
    const S eps = ops::constant<S>(1.0e-30);
    const S norm_floor = ops::constant<S>(1.0e-5);
    const S load = ops::max(relative_load, zero);

    for (int32_t i = 0; i < n * n; ++i) L[i] = zero;
    for (int32_t d = 0; d < n; ++d) {
        scale[d] = ops::sqrt(ops::max(A[d * n + d], eps));
    }
    for (int32_t d = 0; d < n; ++d) {
        L[d * n + d] = one + load;
        const S inv_sd = one / scale[d];
        for (int32_t p = dof_parent[static_cast<size_t>(d)]; p >= 0; p = dof_parent[static_cast<size_t>(p)]) {
            L[d * n + p] = A[d * n + p] * inv_sd * (one / scale[p]);
        }
    }
    for (int32_t k = n - 1; k >= 0; --k) {
        const S lkk = ops::sqrt(ops::max(L[k * n + k], norm_floor));
        L[k * n + k] = lkk;
        const S inv_lkk = one / lkk;
        for (int32_t i = dof_parent[static_cast<size_t>(k)]; i >= 0; i = dof_parent[static_cast<size_t>(i)]) {
            L[k * n + i] = L[k * n + i] * inv_lkk;
        }
        for (int32_t i = dof_parent[static_cast<size_t>(k)]; i >= 0; i = dof_parent[static_cast<size_t>(i)]) {
            const S lki = L[k * n + i];
            for (int32_t j = i; j >= 0; j = dof_parent[static_cast<size_t>(j)]) {
                L[i * n + j] = L[i * n + j] - lki * L[k * n + j];
            }
        }
    }
    for (int32_t d = 0; d < n; ++d) {
        L[d * n + d] = L[d * n + d] * scale[d];
        for (int32_t p = dof_parent[static_cast<size_t>(d)]; p >= 0; p = dof_parent[static_cast<size_t>(p)]) {
            L[d * n + p] = L[d * n + p] * scale[p];
        }
    }
}

/// Fill-free triangular solve `(L^T L) x = x` in place for reverse factor `L`.
template <typename S>
void reverse_cholesky_solve_in_place(
    const S* L, const std::vector<int32_t>& dof_parent, S* x, int32_t n
) {
    // 1. Solve L^T y = x (backward, leaves to root)
    for (int32_t k = n - 1; k >= 0; --k) {
        const S yk = x[k] / L[k * n + k];
        x[k] = yk;
        for (int32_t p = dof_parent[static_cast<size_t>(k)]; p >= 0; p = dof_parent[static_cast<size_t>(p)]) {
            x[p] = x[p] - L[k * n + p] * yk;
        }
    }
    // 2. Solve L out = y (forward, root to leaves)
    for (int32_t k = 0; k < n; ++k) {
        S val = x[k];
        for (int32_t p = dof_parent[static_cast<size_t>(k)]; p >= 0; p = dof_parent[static_cast<size_t>(p)]) {
            val = val - L[k * n + p] * x[p];
        }
        x[k] = val / L[k * n + k];
    }
}

/// Optional runtime symbolic overrides populated when `BakeConfig::dynamic_mask != 0`.
struct DynamicParamInputs {
    const TraceScalar* body_mass = nullptr;     // indexed by (child - body_base)
    const TraceScalar* body_inertia = nullptr;  // 3 floats per body, indexed by 3*(child - body_base)
    const TraceScalar* target_ke = nullptr;     // indexed by (d - dof_base)
    const TraceScalar* target_kd = nullptr;
    const TraceScalar* effort_limit = nullptr;
    const TraceScalar* limit_lower = nullptr;
    const TraceScalar* limit_upper = nullptr;
    const TraceScalar* velocity_limit = nullptr;
    const TraceScalar* passive_damping = nullptr;
    int32_t body_base = 0;
    int32_t dof_base = 0;
};

void inverse_dynamics_art_traced(
    const ModelData& m, int32_t art,
    const TraceScalar* q, const TraceScalar* qd_work,
    const Vec3<TraceScalar>& gravity, const TraceScalar& dt,
    const Transform<TraceScalar>* body_q, const Vec3<TraceScalar>* body_com_world,
    const Vec3<TraceScalar>& origin,
    SpatialVec<TraceScalar>* joint_s, SpatialVec<TraceScalar>* body_v,
    SpatialVec<TraceScalar>* body_a, SpatialVec<TraceScalar>* body_bias,
    CompositeInertia<TraceScalar>* body_is,
    const DynamicParamInputs& dyn,
    int32_t q_offset, int32_t dof_offset, int32_t body_offset
) {
    if (dyn.body_mass == nullptr && dyn.body_inertia == nullptr) {
        inverse_dynamics_art<TraceScalar>(
            m, art, q, qd_work, nullptr, gravity, dt,
            body_q, body_com_world, origin,
            joint_s, body_v, body_a, body_bias, body_is,
            false, nullptr, q_offset, dof_offset, body_offset);
        return;
    }

    motion_sweep_art<TraceScalar>(
        m, art, q, qd_work, body_q, body_com_world, origin,
        joint_s, body_v, body_a, q_offset, dof_offset, body_offset);

    const TraceScalar zero = ops::zero<TraceScalar>();
    const TraceScalar one = ops::one<TraceScalar>();
    const TraceScalar step = ops::max(dt, zero);
    const float lin_rate_f = std::max(m.authored_linear_damping, 0.0f);
    const float ang_rate_f = std::max(m.authored_angular_damping, 0.0f);
    const TraceScalar linear_rate = ops::constant<TraceScalar>(lin_rate_f);
    const TraceScalar angular_rate = ops::constant<TraceScalar>(ang_rate_f);
    const TraceScalar max_rate = ops::constant<TraceScalar>(std::max(lin_rate_f, m.authored_angular_damping));
    const TraceScalar damping_time = ops::drag_integration_time<TraceScalar>(max_rate, step);
    const TraceScalar linear_scale = one + damping_time * linear_rate;
    const TraceScalar angular_scale = one + damping_time * angular_rate;
    const auto step_pos = ops::gt(step, zero);

    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const bool is_spatial_cable = static_cast<size_t>(art) < m.art_is_spatial_cable.size() &&
                                  m.art_is_spatial_cable[static_cast<size_t>(art)] != 0;

    for (int32_t j = j_start; j < j_end; ++j) {
        const int32_t child = m.joint_child[static_cast<size_t>(j)];
        const int32_t ci = child - body_offset;
        const int32_t dbi = child - dyn.body_base;
        const SpatialVec<TraceScalar>& v = body_v[ci];
        const SpatialVec<TraceScalar>& a = body_a[ci];

        const Vec3<TraceScalar> com_local = body_com_world[ci] - origin;
        const Quat<TraceScalar>& rotation = body_q[ci].rot;
        const TraceScalar mass = (dyn.body_mass != nullptr)
            ? dyn.body_mass[dbi]
            : ops::constant<TraceScalar>(m.body_mass[static_cast<size_t>(child)]);
        const Vec3<TraceScalar> principal = (dyn.body_inertia != nullptr)
            ? Vec3<TraceScalar>(
                  dyn.body_inertia[3 * dbi + 0],
                  dyn.body_inertia[3 * dbi + 1],
                  dyn.body_inertia[3 * dbi + 2])
            : Vec3<TraceScalar>::from_concrete(m.body_inertia[static_cast<size_t>(child)]);

        const Vec3<TraceScalar> v_com = v.lin + cross(v.ang, com_local);
        const Vec3<TraceScalar> a_com = is_spatial_cable ? Vec3<TraceScalar>::zero() : a.lin;
        const Vec3<TraceScalar> ang_mom = rotation.act(hadamard(principal, rotation.act_inv(v.ang)));
        const Vec3<TraceScalar> ang_acc_term = is_spatial_cable
            ? Vec3<TraceScalar>::zero()
            : rotation.act(hadamard(principal, rotation.act_inv(a.ang)));
        const Vec3<TraceScalar> ang_force = ang_acc_term + cross(v.ang, ang_mom);

        const TraceScalar drag = ops::select(step_pos, mass * linear_rate, zero);
        const TraceScalar g_scale = ops::constant<TraceScalar>(m.body_gravity_scale[static_cast<size_t>(child)]);
        const Vec3<TraceScalar> force = mass * (a_com - gravity * g_scale) + drag * v_com;
        const TraceScalar ang_drag = ops::select(step_pos, angular_rate, zero);
        const Vec3<TraceScalar> torque = ang_force + ang_drag * ang_mom;

        body_bias[ci] = SpatialVec<TraceScalar>(force, torque);
        const Mat3<TraceScalar> R = rotation.to_mat3();
        body_is[ci] = CompositeInertia<TraceScalar>(
            mass * linear_scale,
            com_local,
            R * Mat3<TraceScalar>::diagonal(principal * angular_scale) * R.transpose());
    }
}

void compute_tau_art_traced(
    const ModelData& m, const Options& opt, int32_t art,
    const TraceScalar* q, const TraceScalar* qd_work,
    const TraceScalar* target_pos, const TraceScalar* target_vel,
    const TraceScalar* applied_tau, const TraceScalar& dt,
    const Transform<TraceScalar>* body_q, const Vec3<TraceScalar>* body_com_world,
    const Vec3<TraceScalar>& origin,
    const SpatialVec<TraceScalar>* joint_s, const SpatialVec<TraceScalar>* body_bias,
    SpatialVec<TraceScalar>* body_ft, TraceScalar* tau, TraceScalar* drive_k,
    TraceScalar* cable_blocks,
    const DynamicParamInputs& dyn,
    int32_t q_offset, int32_t dof_offset, int32_t body_offset, int32_t joint_offset
) {
    if (dyn.target_ke == nullptr && dyn.target_kd == nullptr &&
        dyn.effort_limit == nullptr && dyn.passive_damping == nullptr) {
        compute_tau_art<TraceScalar>(
            m, opt, art, q, qd_work, target_pos, target_vel, applied_tau, dt,
            body_q, body_com_world, origin,
            joint_s, body_bias, body_ft, tau, drive_k,
            cable_blocks, nullptr, nullptr, nullptr,
            q_offset, dof_offset, body_offset, joint_offset);
        return;
    }

    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    for (int32_t j = j_start; j < j_end; ++j) {
        body_ft[m.joint_child[static_cast<size_t>(j)] - body_offset] = SpatialVec<TraceScalar>::zero();
    }

    for (int32_t j = j_end - 1; j >= j_start; --j) {
        const int32_t parent = m.joint_parent[static_cast<size_t>(j)];
        const int32_t child = m.joint_child[static_cast<size_t>(j)];
        const int32_t ci = child - body_offset;
        const SpatialVec<TraceScalar> f = body_bias[ci] + body_ft[ci];
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        const Vec3<TraceScalar> child_arm = body_q[ci].rot.act(
            Vec3<TraceScalar>::from_concrete(m.body_com[static_cast<size_t>(child)]) -
            Vec3<TraceScalar>::from_concrete(m.joint_xc[static_cast<size_t>(j)].pos));
        const Vec3<TraceScalar> com_local = body_com_world[ci] - origin;
        const bool is_inext_cable = m.joint_is_inextensible_cable(j);
        const bool is_ext_cable = (type == JointType::Cable) && !is_inext_cable;

        for (int32_t d = ds; d < de; ++d) {
            const SpatialVec<TraceScalar>& s = joint_s[d - dof_offset];
            Vec3<TraceScalar> linear;
            if (type == JointType::Revolute || type == JointType::Ball || is_inext_cable) {
                linear = cross(s.ang, child_arm);
            } else if (type == JointType::Free || type == JointType::D6 || is_ext_cable) {
                linear = s.lin + cross(s.ang, com_local);
            } else {
                linear = s.lin;
            }
            tau[d - dof_offset] = -(dot(linear, f.lin) + dot(s.ang, f.ang)) + applied_tau[d - dof_offset];
        }
        if (parent >= 0) {
            const SpatialVec<TraceScalar> shifted(
                f.lin,
                f.ang + cross(child_com_offset<TraceScalar>(m, j, q, body_q, body_com_world, q_offset, body_offset), f.lin));
            body_ft[parent - body_offset] += shifted;
        }
    }

    const TraceScalar zero = ops::zero<TraceScalar>();
    const int32_t dof_base = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t dof_end = dof_base + m.art_dof_count[static_cast<size_t>(art)];
    for (int32_t d = dof_base; d < dof_end; ++d) {
        const TraceScalar c = (dyn.passive_damping != nullptr)
            ? ops::max(dyn.passive_damping[d - dyn.dof_base], zero)
            : ops::constant<TraceScalar>(std::max(m.passive_damping[static_cast<size_t>(d)], 0.0f));
        drive_k[d - dof_offset] = dt * c;
        tau[d - dof_offset] -= c * qd_work[d - dof_offset];
    }

    for (int32_t j = j_start; j < j_end; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        const int32_t cs = m.joint_q_start[static_cast<size_t>(j)];

        if (type == JointType::Cable) {
            for (int32_t d = ds; d < de; ++d) {
                const TraceScalar c = (dyn.passive_damping != nullptr)
                    ? ops::max(dyn.passive_damping[d - dyn.dof_base], zero)
                    : ops::constant<TraceScalar>(std::max(m.passive_damping[static_cast<size_t>(d)], 0.0f));
                drive_k[d - dof_offset] = zero;
                tau[d - dof_offset] += c * qd_work[d - dof_offset];
            }
            const Quat<TraceScalar> q_rest = Quat<TraceScalar>::from_concrete(m.joint_rest_q[static_cast<size_t>(j)]);
            const int32_t jj = j - joint_offset;
            const int32_t block_base = jj * 36;
            const Vec3<TraceScalar> zero_v = Vec3<TraceScalar>::zero();

            auto damp_at = [&](int32_t d_idx) -> TraceScalar {
                return (dyn.passive_damping != nullptr)
                    ? ops::max(dyn.passive_damping[d_idx - dyn.dof_base], zero)
                    : ops::constant<TraceScalar>(m.passive_damping[static_cast<size_t>(d_idx)]);
            };

            if (de - ds == 3) {
                const Quat<TraceScalar> qj(
                    q[cs - q_offset], q[cs + 1 - q_offset],
                    q[cs + 2 - q_offset], q[cs + 3 - q_offset]);
                const Vec3<TraceScalar> w(
                    qd_work[ds - dof_offset], qd_work[ds + 1 - dof_offset], qd_work[ds + 2 - dof_offset]);
                const Vec3<TraceScalar> ke(
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds)]),
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 1)]),
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 2)]));
                const Vec3<TraceScalar> kd(damp_at(ds), damp_at(ds + 1), damp_at(ds + 2));
                const auto res = rod_linearize3<TraceScalar>(
                    qj, q_rest, w, ke, kd, dt, zero, zero, false, zero_v, zero_v);
                tau[ds + 0 - dof_offset] += res.tau.x;
                tau[ds + 1 - dof_offset] += res.tau.y;
                tau[ds + 2 - dof_offset] += res.tau.z;
                if (cable_blocks != nullptr) {
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            cable_blocks[block_base + r * 6 + c] = res.block.m[r][c];
                        }
                    }
                }
            } else {
                const Vec3<TraceScalar> pj(
                    q[cs - q_offset], q[cs + 1 - q_offset], q[cs + 2 - q_offset]);
                const Quat<TraceScalar> qj(
                    q[cs + 3 - q_offset], q[cs + 4 - q_offset],
                    q[cs + 5 - q_offset], q[cs + 6 - q_offset]);
                const int32_t child = m.joint_child[static_cast<size_t>(j)];
                const Vec3<TraceScalar> lever = qj.act(
                    Transform<TraceScalar>::from_concrete(m.joint_xc[static_cast<size_t>(j)]).inverse().point(
                        Vec3<TraceScalar>::from_concrete(m.body_com[static_cast<size_t>(child)])));
                const Vec3<TraceScalar> v_com(
                    qd_work[ds - dof_offset], qd_work[ds + 1 - dof_offset], qd_work[ds + 2 - dof_offset]);
                const Vec3<TraceScalar> w(
                    qd_work[ds + 3 - dof_offset], qd_work[ds + 4 - dof_offset], qd_work[ds + 5 - dof_offset]);
                const Vec3<TraceScalar> ke_lin(
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds)]),
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 1)]),
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 2)]));
                const Vec3<TraceScalar> kd_lin(damp_at(ds), damp_at(ds + 1), damp_at(ds + 2));
                const Vec3<TraceScalar> ke_ang(
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 3)]),
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 4)]),
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 5)]));
                const Vec3<TraceScalar> kd_ang(damp_at(ds + 3), damp_at(ds + 4), damp_at(ds + 5));
                const auto res = rod_linearize6<TraceScalar>(
                    pj, qj, q_rest, v_com, w, lever,
                    ke_lin, kd_lin, ke_ang, kd_ang, dt,
                    zero, zero, false, zero_v, zero_v);
                tau[ds + 0 - dof_offset] += res.tau_lin.x;
                tau[ds + 1 - dof_offset] += res.tau_lin.y;
                tau[ds + 2 - dof_offset] += res.tau_lin.z;
                tau[ds + 3 - dof_offset] += res.tau_ang.x;
                tau[ds + 4 - dof_offset] += res.tau_ang.y;
                tau[ds + 5 - dof_offset] += res.tau_ang.z;
                if (cable_blocks != nullptr) {
                    for (int k = 0; k < 36; ++k) {
                        cable_blocks[block_base + k] = res.block[static_cast<size_t>(k)];
                    }
                }
            }
            continue;
        }

        if (!joint_has_scalar_coords_local(type)) continue;

        for (int32_t d = ds; d < de; ++d) {
            const size_t du = static_cast<size_t>(d);
            const int32_t ld = d - dof_offset;
            const int32_t ddi = d - dyn.dof_base;
            const TraceScalar coord = q[cs + (d - ds) - q_offset];
            // Explicit passive stiffness (matches `compute_tau_art` in dynamics_kernels.hpp).
            tau[ld] -= ops::constant<TraceScalar>(m.passive_stiffness[du]) *
                       (coord - ops::constant<TraceScalar>(m.spring_reference[du]));

            const float ke_f = m.target_ke[du];
            const float kd_f = m.target_kd[du];
            const float cap_f = m.effort_limit[du];
            const bool augmented = m.clamps_explicit_drive_effort[du] != 0;
            if (!(augmented || !std::isfinite(cap_f))) continue;

            const bool dyn_drv = (dyn.target_ke != nullptr || dyn.target_kd != nullptr);
            if (!dyn_drv && ke_f <= 0.0f && kd_f <= 0.0f) continue;

            const TraceScalar ke = (dyn.target_ke != nullptr)
                ? ops::max(dyn.target_ke[ddi], zero)
                : ops::constant<TraceScalar>(ke_f);
            const TraceScalar kd = (dyn.target_kd != nullptr)
                ? ops::max(dyn.target_kd[ddi], zero)
                : ops::constant<TraceScalar>(kd_f);
            TraceScalar K = ke * dt * dt + kd * dt;

            TraceScalar error = coord - target_pos[ld];
            if (type == JointType::Revolute && !augmented) {
                const TraceScalar pi = ops::constant<TraceScalar>(3.14159265358979323846);
                const TraceScalar two_pi = ops::constant<TraceScalar>(6.28318530717958647692);
                error -= two_pi * ops::floor((error + pi) / two_pi);
            }
            TraceScalar effort = -(ke * (error + dt * qd_work[ld]) +
                                   kd * (qd_work[ld] - target_vel[ld]));
            if (augmented && std::isfinite(cap_f)) {
                const TraceScalar cap = (dyn.effort_limit != nullptr)
                    ? ops::max(dyn.effort_limit[ddi], zero)
                    : ops::constant<TraceScalar>(cap_f);
                if (opt.scale_saturated_drives) {
                    const TraceScalar abs_eff = ops::abs(effort);
                    const auto sat = ops::gt(abs_eff, cap);
                    const TraceScalar safe_abs = ops::select(sat, abs_eff, ops::one<TraceScalar>());
                    K = ops::select(sat, K * (cap / safe_abs), K);
                }
                effort = ops::clamp(effort, -cap, cap);
            }
            const auto k_pos = ops::gt(K, zero);
            drive_k[ld] += ops::select(k_pos, K, zero);
            tau[ld] += ops::select(k_pos, effort, zero);
        }
    }
}

void apply_free_gyro_traced(
    const ModelData& m, int32_t art,
    const TraceScalar* L_art,
    bool is_reverse_cholesky,
    const Transform<TraceScalar>* body_q,
    const TraceScalar* qd_work,
    TraceScalar* v_hat,
    const TraceScalar& dt,
    const DynamicParamInputs& dyn,
    int32_t dof_offset, int32_t body_offset
) {
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const bool is_kin = static_cast<size_t>(art) < m.art_is_kinematic.size() &&
                        m.art_is_kinematic[static_cast<size_t>(art)] != 0;
    if (is_kin || m.art_root_is_free[static_cast<size_t>(art)] == 0 || j_end != j_start + 1) {
        return;
    }
    const int32_t body = m.joint_child[static_cast<size_t>(j_start)];
    const Vec3f& principal_f = m.body_inertia[static_cast<size_t>(body)];
    const bool anisotropic = (dyn.body_inertia != nullptr) ||
                             (principal_f.x != principal_f.y || principal_f.y != principal_f.z);
    if (!anisotropic) return;

    const int32_t d = m.joint_qd_start[static_cast<size_t>(j_start)] + 3 - dof_offset;
    const Vec3<TraceScalar> omega(qd_work[d], qd_work[d + 1], qd_work[d + 2]);
    const Vec3<TraceScalar> predicted(v_hat[d], v_hat[d + 1], v_hat[d + 2]);

    Mat3<TraceScalar> angular_l;
    angular_l.m[0][0] = L_art[21];
    angular_l.m[1][0] = L_art[27];
    angular_l.m[1][1] = L_art[28];
    angular_l.m[2][0] = L_art[33];
    angular_l.m[2][1] = L_art[34];
    angular_l.m[2][2] = L_art[35];
    const Mat3<TraceScalar> H_ang = is_reverse_cholesky
        ? (angular_l.transpose() * angular_l)
        : (angular_l * angular_l.transpose());

    const Quat<TraceScalar> frame =
        Quat<TraceScalar>::from_concrete(m.joint_xp[static_cast<size_t>(j_start)].rot).inverse() *
        body_q[body - body_offset].rot;
    const Mat3<TraceScalar> basis = frame.to_mat3();
    const Mat3<TraceScalar> mass = basis.transpose() * H_ang * basis;
    const int32_t dbi = body - dyn.body_base;
    const Vec3<TraceScalar> principal = (dyn.body_inertia != nullptr)
        ? Vec3<TraceScalar>(
              dyn.body_inertia[3 * dbi + 0],
              dyn.body_inertia[3 * dbi + 1],
              dyn.body_inertia[3 * dbi + 2])
        : Vec3<TraceScalar>::from_concrete(principal_f);
    const Vec3<TraceScalar> result = frame.act(gyroscopic_velocity<TraceScalar>(
        principal, mass, frame.act_inv(omega), frame.act_inv(predicted), dt));
    v_hat[d + 0] = result.x;
    v_hat[d + 1] = result.y;
    v_hat[d + 2] = result.z;
}

/// Exact gyroscopic predictor for Stage 1 of 2-stage fissioned dynamics (where `body_rot` is not
/// passed across the stage boundary): recovers the physical inertia tensor in the joint frame
/// directly from `H_ang` and applies `gyroscopic_velocity` in that frame (rotationally invariant).
void apply_free_gyro_staged_traced(
    const ModelData& m, int32_t art,
    const TraceScalar* H_art,
    const TraceScalar* L_art,
    bool is_reverse_cholesky,
    const TraceScalar* qd_work_art,
    TraceScalar* v_hat_art,
    const TraceScalar& dt
) {
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const bool is_kin = static_cast<size_t>(art) < m.art_is_kinematic.size() &&
                        m.art_is_kinematic[static_cast<size_t>(art)] != 0;
    if (is_kin || m.art_root_is_free[static_cast<size_t>(art)] == 0 || j_end != j_start + 1) {
        return;
    }
    const int32_t body = m.joint_child[static_cast<size_t>(j_start)];
    const Vec3f& principal_f = m.body_inertia[static_cast<size_t>(body)];
    if (principal_f.x == principal_f.y && principal_f.y == principal_f.z) {
        return;
    }

    const Vec3<TraceScalar> omega(qd_work_art[3], qd_work_art[4], qd_work_art[5]);
    const Vec3<TraceScalar> predicted(v_hat_art[3], v_hat_art[4], v_hat_art[5]);

    Mat3<TraceScalar> angular_l;
    angular_l.m[0][0] = L_art[21];
    angular_l.m[1][0] = L_art[27];
    angular_l.m[1][1] = L_art[28];
    angular_l.m[2][0] = L_art[33];
    angular_l.m[2][1] = L_art[34];
    angular_l.m[2][2] = L_art[35];
    const Mat3<TraceScalar> effective = is_reverse_cholesky
        ? (angular_l.transpose() * angular_l)
        : (angular_l * angular_l.transpose());

    const TraceScalar zero = ops::zero<TraceScalar>();
    const TraceScalar one = ops::one<TraceScalar>();
    const TraceScalar step = ops::max(dt, zero);
    const float lin_rate_f = std::max(m.authored_linear_damping, 0.0f);
    const float ang_rate_f = std::max(m.authored_angular_damping, 0.0f);
    const TraceScalar angular_rate = ops::constant<TraceScalar>(ang_rate_f);
    const TraceScalar max_rate = ops::constant<TraceScalar>(std::max(lin_rate_f, m.authored_angular_damping));
    const TraceScalar damping_time = ops::drag_integration_time<TraceScalar>(max_rate, step);
    const TraceScalar inv_angular_scale = one / (one + damping_time * angular_rate);

    const int32_t ds = m.joint_qd_start[static_cast<size_t>(j_start)] + 3;
    Mat3<TraceScalar> physical;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            TraceScalar v = H_art[(3 + r) * 6 + (3 + c)];
            if (r == c) {
                const size_t du = static_cast<size_t>(ds + r);
                const TraceScalar arm = ops::constant<TraceScalar>(m.armature[du]);
                const TraceScalar damp = ops::constant<TraceScalar>(std::max(m.passive_damping[du], 0.0f));
                v = v - (arm + dt * damp);
            }
            physical.m[r][c] = v * inv_angular_scale;
        }
    }

    const TraceScalar max_diag = ops::max(effective.m[0][0], ops::max(effective.m[1][1], effective.m[2][2]));
    const TraceScalar scale = one / max_diag;
    const Mat3<TraceScalar> a = effective * scale;
    const Mat3<TraceScalar> phys = physical * scale;
    const Mat3<TraceScalar> inv = a.inverse();

    Vec3<TraceScalar> velocity = predicted + dt * (inv * cross(omega, phys * omega));
    const TraceScalar h = dt * ops::constant<TraceScalar>(0.25);
    for (int st = 0; st < 4; ++st) {
        const Vec3<TraceScalar> start = velocity;
        for (int iter = 0; iter < 4; ++iter) {
            const Vec3<TraceScalar> rv = (h * ops::constant<TraceScalar>(0.25)) * (phys * (start + velocity));
            const Mat3<TraceScalar> skew = Mat3<TraceScalar>::skew(rv);
            velocity = (a - skew).inverse() * ((a + skew) * start);
        }
    }
    v_hat_art[3] = velocity.x;
    v_hat_art[4] = velocity.y;
    v_hat_art[5] = velocity.z;
}

struct TracedJointRow {
    enum class Kind : uint8_t { JointLimit = 0, Drive = 1, VelocityLimit = 2, Mimic = 3 };
    Kind kind = Kind::JointLimit;
    int32_t local_dof = 0;
    int32_t leader_dof = -1;
    TraceScalar sign;
    TraceScalar scale;     // Mimic scale (0 for non-mimic rows)
    TraceScalar diag;
    TraceScalar rhs;
    TraceScalar mu;        // Drive compliance 1 / (dt * gain)
    TraceScalar cap;       // Drive impulse cap dt * effort_limit
    TraceScalar vlim;      // Fused drive velocity limit (0 if unused)
    bool has_fused_vlim = false;
    TraceBool active;
    std::vector<TraceScalar> y;  // H^-1 (J^T), length nd
};

void solve_art_joint_constraints_traced(
    const ModelData& m, const Options& opt, int32_t art,
    const TraceScalar* q_art, const TraceScalar* tpos_art, const TraceScalar* tvel_art,
    const TraceScalar* L_art, const std::vector<int32_t>& dof_parent, bool use_reverse,
    bool loop_rolled_pgs,
    const DynamicParamInputs& dyn,
    const TraceScalar* v_hat, const TraceScalar& dt,
    TraceScalar* v_out
) {
    const int32_t j0 = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j1 = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t q0 = m.joint_q_start[static_cast<size_t>(j0)];
    const int32_t d0 = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];
    for (int32_t i = 0; i < nd; ++i) v_out[i] = v_hat[i];
    if (nd <= 0 || opt.iterations <= 0) return;

    const TraceScalar zero = ops::zero<TraceScalar>();
    const TraceScalar one = ops::one<TraceScalar>();
    const TraceScalar cfm = ops::constant<TraceScalar>(opt.cfm);
    const TraceScalar beta = ops::constant<TraceScalar>(opt.beta);
    const TraceScalar omega = ops::constant<TraceScalar>(opt.omega);
    const TraceScalar singular_diag = ops::constant<TraceScalar>(opt.cfm * 4.0f);

    auto solve_unit = [&](int32_t ld, const TraceScalar& sgn) -> std::vector<TraceScalar> {
        std::vector<TraceScalar> y(static_cast<size_t>(nd), zero);
        y[static_cast<size_t>(ld)] = sgn;
        if (use_reverse) {
            reverse_cholesky_solve_in_place<TraceScalar>(L_art, dof_parent, y.data(), nd);
        } else {
            cholesky_solve_in_place<TraceScalar>(L_art, y.data(), nd);
        }
        return y;
    };

    std::vector<std::vector<TraceScalar>> inv_h_col(static_cast<size_t>(nd));
    auto get_inv_h_col = [&](int32_t ld) -> const std::vector<TraceScalar>& {
        if (inv_h_col[static_cast<size_t>(ld)].empty()) {
            inv_h_col[static_cast<size_t>(ld)] = solve_unit(ld, one);
        }
        return inv_h_col[static_cast<size_t>(ld)];
    };

    std::vector<TracedJointRow> rows;

    // 1. Mimics (same-articulation bilateral rows; emitted before joint limits to match PGS order)
    for (const auto& mimic : m.mimics) {
        if (!mimic.enabled) continue;
        const int32_t follower = mimic.follower_dof;
        const int32_t leader = mimic.leader_dof;
        if (follower < 0 || follower >= m.dof_count || leader < 0 || leader >= m.dof_count) continue;
        if (m.art_of_dof[static_cast<size_t>(follower)] != art ||
            m.art_of_dof[static_cast<size_t>(leader)] != art) {
            continue;
        }
        if (follower == leader) continue;
        const int32_t lf = follower - d0;
        const int32_t ll = leader - d0;
        const int32_t cf = mimic.follower_coord - q0;
        const int32_t cl = mimic.leader_coord - q0;
        const TraceScalar sc = ops::constant<TraceScalar>(mimic.scale);
        const TraceScalar off = ops::constant<TraceScalar>(mimic.offset);
        const auto& col_f = get_inv_h_col(lf);
        const auto& col_l = get_inv_h_col(ll);

        TracedJointRow row;
        row.kind = TracedJointRow::Kind::Mimic;
        row.local_dof = lf;
        row.leader_dof = ll;
        row.sign = one;
        row.scale = sc;
        row.y.resize(static_cast<size_t>(nd));
        for (int32_t k = 0; k < nd; ++k) {
            row.y[static_cast<size_t>(k)] = col_f[static_cast<size_t>(k)] - sc * col_l[static_cast<size_t>(k)];
        }
        row.diag = row.y[static_cast<size_t>(lf)] - sc * row.y[static_cast<size_t>(ll)] + cfm;
        const TraceScalar phi = q_art[cf] - off - sc * q_art[cl];
        row.rhs = beta * phi / dt;
        row.active = TraceBool(true);
        rows.push_back(std::move(row));
    }

    // 1a. Joint position limits
    for (int32_t j = j0; j < j1; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        if (!joint_has_scalar_coords_local(type)) continue;
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        const int32_t cs = m.joint_q_start[static_cast<size_t>(j)];
        for (int32_t d = ds; d < de; ++d) {
            const size_t du = static_cast<size_t>(d);
            const int32_t ld = d - d0;
            const int32_t ddi = d - dyn.dof_base;
            const int32_t lc = cs + (d - ds) - q0;
            const float lower = m.limit_lower[du];
            const float upper = m.limit_upper[du];
            if (!std::isfinite(lower) && !std::isfinite(upper)) continue;

            const TraceScalar qv = q_art[lc];
            const TraceScalar gap = ops::constant<TraceScalar>(opt.joint_limit_activation_gap);
            const TraceScalar spd_scale = ops::constant<TraceScalar>(
                opt.joint_limit_activation_speed_scale > 0.0f ? opt.joint_limit_activation_speed_scale : 0.0f);
            const TraceScalar reach = gap + spd_scale * dt * ops::abs(v_hat[ld]);
            const bool finite_reach = std::isfinite(opt.joint_limit_activation_gap);

            auto add_lim = [&](float sgn_f, const TraceScalar& phi) {
                TracedJointRow row;
                row.kind = TracedJointRow::Kind::JointLimit;
                row.local_dof = ld;
                row.sign = ops::constant<TraceScalar>(sgn_f);
                const auto& col = get_inv_h_col(ld);
                row.y.resize(static_cast<size_t>(nd));
                for (int32_t k = 0; k < nd; ++k) row.y[static_cast<size_t>(k)] = row.sign * col[static_cast<size_t>(k)];
                row.diag = col[static_cast<size_t>(ld)] + cfm;
                const TraceBool pen = ops::lt(phi, zero);
                row.rhs = ops::select(pen, beta * phi / dt, phi / dt);
                row.active = finite_reach ? ops::le(phi, reach) : TraceBool(true);
                rows.push_back(std::move(row));
            };
            if (std::isfinite(lower)) {
                const TraceScalar lo_s = (dyn.limit_lower != nullptr)
                    ? dyn.limit_lower[ddi] : ops::constant<TraceScalar>(lower);
                add_lim(1.0f, qv - lo_s);
            }
            if (std::isfinite(upper)) {
                const TraceScalar hi_s = (dyn.limit_upper != nullptr)
                    ? dyn.limit_upper[ddi] : ops::constant<TraceScalar>(upper);
                add_lim(-1.0f, hi_s - qv);
            }
        }
    }

    // 1b. Finite-effort implicit PD drives
    const bool fused_vlim_opt = opt.fuse_joint_velocity_limits &&
                                std::isfinite(opt.velocity_limit_activation_fraction);
    const bool dyn_drv = (dyn.target_ke != nullptr || dyn.target_kd != nullptr || dyn.effort_limit != nullptr);
    for (int32_t j = j0; j < j1; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        if (!joint_has_scalar_coords_local(type)) continue;
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        const int32_t cs = m.joint_q_start[static_cast<size_t>(j)];
        for (int32_t d = ds; d < de; ++d) {
            const size_t du = static_cast<size_t>(d);
            const float cap_eff = m.effort_limit[du];
            const float ke_f = m.target_ke[du];
            const float kd_f = m.target_kd[du];
            if (m.clamps_explicit_drive_effort[du] != 0 ||
                !std::isfinite(cap_eff) ||
                (dyn.effort_limit == nullptr && !(cap_eff > 0.0f)) ||
                (!dyn_drv && !(ke_f > 0.0f || kd_f > 0.0f))) {
                continue;
            }
            const int32_t ld = d - d0;
            const int32_t ddi = d - dyn.dof_base;
            const int32_t lc = cs + (d - ds) - q0;
            const TraceScalar ke = (dyn.target_ke != nullptr)
                ? ops::max(dyn.target_ke[ddi], zero) : ops::constant<TraceScalar>(ke_f);
            const TraceScalar kd = (dyn.target_kd != nullptr)
                ? ops::max(dyn.target_kd[ddi], zero) : ops::constant<TraceScalar>(kd_f);
            const TraceScalar cap_s = (dyn.effort_limit != nullptr)
                ? ops::max(dyn.effort_limit[ddi], zero) : ops::constant<TraceScalar>(cap_eff);
            const TraceScalar gain = ke * dt + kd;
            const TraceScalar safe_gain = ops::max(gain, ops::constant<TraceScalar>(1.0e-30));
            const TraceScalar error = tpos_art[ld] - q_art[lc];
            const TraceScalar tv = (ke * error + kd * tvel_art[ld]) / safe_gain;
            const TraceScalar mu = one / (dt * safe_gain);
            const auto& col = get_inv_h_col(ld);

            TracedJointRow row;
            row.kind = TracedJointRow::Kind::Drive;
            row.local_dof = ld;
            row.sign = one;
            row.y = col;
            row.mu = mu;
            row.diag = col[static_cast<size_t>(ld)] + mu;
            row.rhs = -tv;
            row.cap = dt * cap_s;
            const float vl = m.velocity_limit[du];
            if (fused_vlim_opt && std::isfinite(vl) && vl > 0.0f) {
                row.has_fused_vlim = true;
                row.vlim = (dyn.velocity_limit != nullptr)
                    ? ops::max(dyn.velocity_limit[ddi], zero) : ops::constant<TraceScalar>(vl);
            }
            row.active = ops::gt(gain, zero) && ops::gt(cap_s, zero);
            rows.push_back(std::move(row));
        }
    }

    // 4. Joint velocity limits
    const float vlim_frac = opt.velocity_limit_activation_fraction;
    if (std::isfinite(vlim_frac)) {
        for (int32_t j = j0; j < j1; ++j) {
            const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
            if (!joint_has_scalar_coords_local(type) && type != JointType::Free) continue;
            const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
            const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
            for (int32_t d = ds; d < de; ++d) {
                const size_t du = static_cast<size_t>(d);
                const float limit = m.velocity_limit[du];
                if (!(limit > 0.0f) || !std::isfinite(limit)) continue;
                const int32_t ld = d - d0;
                const int32_t ddi = d - dyn.dof_base;
                const bool can_be_row_drive =
                    joint_has_scalar_coords_local(type) &&
                    m.clamps_explicit_drive_effort[du] == 0 &&
                    std::isfinite(m.effort_limit[du]) &&
                    (dyn.effort_limit != nullptr || m.effort_limit[du] > 0.0f);
                const bool static_bounded_drive =
                    can_be_row_drive && (m.target_ke[du] > 0.0f || m.target_kd[du] > 0.0f);
                if (!dyn_drv && static_bounded_drive && opt.fuse_joint_velocity_limits) continue;

                const TraceScalar lim_s = (dyn.velocity_limit != nullptr)
                    ? ops::max(dyn.velocity_limit[ddi], zero) : ops::constant<TraceScalar>(limit);
                TraceBool bounded_drv_traced(static_bounded_drive);
                if (dyn_drv && can_be_row_drive) {
                    const TraceScalar ke = (dyn.target_ke != nullptr)
                        ? ops::max(dyn.target_ke[ddi], zero) : ops::constant<TraceScalar>(m.target_ke[du]);
                    const TraceScalar kd = (dyn.target_kd != nullptr)
                        ? ops::max(dyn.target_kd[ddi], zero) : ops::constant<TraceScalar>(m.target_kd[du]);
                    const TraceScalar cap_s = (dyn.effort_limit != nullptr)
                        ? ops::max(dyn.effort_limit[ddi], zero) : ops::constant<TraceScalar>(m.effort_limit[du]);
                    bounded_drv_traced = ops::gt(ke * dt + kd, zero) && ops::gt(cap_s, zero);
                }
                TraceBool act = ops::gt(lim_s, zero);
                if (opt.fuse_joint_velocity_limits && can_be_row_drive && dyn_drv) {
                    act = act && !bounded_drv_traced;
                }
                if (vlim_frac > 0.0f) {
                    const TraceBool speed_trig =
                        ops::ge(ops::abs(v_hat[ld]), ops::constant<TraceScalar>(vlim_frac) * lim_s);
                    act = act && (bounded_drv_traced || speed_trig);
                }
                const auto& col = get_inv_h_col(ld);
                for (float sgn_f : {1.0f, -1.0f}) {
                    TracedJointRow row;
                    row.kind = TracedJointRow::Kind::VelocityLimit;
                    row.local_dof = ld;
                    row.sign = ops::constant<TraceScalar>(sgn_f);
                    row.y.resize(static_cast<size_t>(nd));
                    for (int32_t k = 0; k < nd; ++k) row.y[static_cast<size_t>(k)] = row.sign * col[static_cast<size_t>(k)];
                    row.diag = col[static_cast<size_t>(ld)] + cfm;
                    row.rhs = lim_s;
                    row.active = act;
                    rows.push_back(std::move(row));
                }
            }
        }
    }

    if (rows.empty()) return;

    // Tier 2: Roll iterative PGS sweeps into a structured `TraceLoop` region while preserving
    // compile-time constants & zero-sparsity inside the loop body!
    if (loop_rolled_pgs && opt.iterations > 1) {
        TraceTape& parent_tape = TraceTape::active();
        const auto& parent_nodes = parent_tape.nodes();
        const size_t n_rows = rows.size();
        const size_t state_size = static_cast<size_t>(nd) + n_rows;

        std::vector<uint32_t> init_state(state_size, parent_tape.zero_id());
        for (int32_t k = 0; k < nd; ++k) init_state[static_cast<size_t>(k)] = v_hat[k].id;
        // lam[0..n_rows-1] start at 0.0

        // Capture only non-constant parent values into invariant_inputs (deduplicated).
        std::vector<uint32_t> invariant_inputs;
        std::unordered_map<uint32_t, uint32_t> inv_map;
        struct CapturedVal {
            bool is_const = false;
            double const_val = 0.0;
            uint32_t inv_index = 0;
        };
        auto capture = [&](uint32_t parent_id) -> CapturedVal {
            const TraceNode& pn = parent_nodes[parent_id];
            if (pn.op == TraceOp::Const) {
                return CapturedVal{true, pn.imm, 0u};
            }
            auto it = inv_map.find(parent_id);
            if (it != inv_map.end()) {
                return CapturedVal{false, 0.0, it->second};
            }
            const uint32_t idx = static_cast<uint32_t>(invariant_inputs.size());
            invariant_inputs.push_back(parent_id);
            inv_map.emplace(parent_id, idx);
            return CapturedVal{false, 0.0, idx};
        };

        struct CapturedRow {
            TracedJointRow::Kind kind;
            int32_t local_dof;
            int32_t leader_dof;
            bool has_fused_vlim;
            CapturedVal sign, scale, diag, rhs, mu, cap, vlim, run;
            std::vector<CapturedVal> y;
        };
        std::vector<CapturedRow> crows(n_rows);
        for (size_t r = 0; r < n_rows; ++r) {
            const auto& row = rows[r];
            const TraceBool run = row.active && ops::gt(row.diag, singular_diag);
            const TraceScalar run_f = ops::select(run, one, zero);
            crows[r].kind = row.kind;
            crows[r].local_dof = row.local_dof;
            crows[r].leader_dof = row.leader_dof;
            crows[r].has_fused_vlim = row.has_fused_vlim;
            crows[r].sign = capture(row.sign.id);
            crows[r].scale = capture(row.scale.id);
            crows[r].diag = capture(row.diag.id);
            crows[r].rhs  = capture(row.rhs.id);
            crows[r].mu   = capture(row.mu.id);
            crows[r].cap  = capture(row.cap.id);
            crows[r].vlim = capture(row.vlim.id);
            crows[r].run  = capture(run_f.id);
            crows[r].y.resize(static_cast<size_t>(nd));
            for (int32_t k = 0; k < nd; ++k) {
                crows[r].y[static_cast<size_t>(k)] = capture(row.y[static_cast<size_t>(k)].id);
            }
        }

        // Trace 1 PGS sweep inside body sub-tape.
        TraceTape body;
        {
            TraceTape::Scope body_scope(body);
            const uint32_t b_st_in  = body.add_input_slot("state", static_cast<uint32_t>(state_size));
            const uint32_t b_inv_in = body.add_input_slot("invariant", static_cast<uint32_t>(invariant_inputs.size()));
            const uint32_t b_st_out = body.add_output_slot("state_next", static_cast<uint32_t>(state_size));

            auto load_c = [&](const CapturedVal& cv) -> TraceScalar {
                if (cv.is_const) return ops::constant<TraceScalar>(cv.const_val);
                return TraceScalar::input(b_inv_in, cv.inv_index);
            };

            const TraceScalar b_zero = ops::zero<TraceScalar>();
            const TraceScalar b_one = ops::one<TraceScalar>();
            const TraceScalar b_cfm = ops::constant<TraceScalar>(opt.cfm);
            const TraceScalar b_omega = ops::constant<TraceScalar>(opt.omega);

            std::vector<TraceScalar> bv(static_cast<size_t>(nd));
            std::vector<TraceScalar> blam(n_rows);
            for (int32_t k = 0; k < nd; ++k) bv[static_cast<size_t>(k)] = TraceScalar::input(b_st_in, static_cast<uint32_t>(k));
            for (size_t r = 0; r < n_rows; ++r) blam[r] = TraceScalar::input(b_st_in, static_cast<uint32_t>(nd) + static_cast<uint32_t>(r));

            for (size_t r = 0; r < n_rows; ++r) {
                const auto& cr = crows[r];
                const TraceScalar r_sign = load_c(cr.sign);
                const TraceScalar r_diag = load_c(cr.diag);
                const TraceScalar r_rhs  = load_c(cr.rhs);
                const TraceScalar r_run_f = load_c(cr.run);
                const TraceBool r_run = ops::ne(r_run_f, b_zero);
                const TraceScalar old = blam[r];
                TraceScalar res = r_sign * bv[static_cast<size_t>(cr.local_dof)] + r_rhs;
                if (cr.kind == TracedJointRow::Kind::Mimic) {
                    res = res - load_c(cr.scale) * bv[static_cast<size_t>(cr.leader_dof)];
                } else if (cr.kind == TracedJointRow::Kind::Drive) {
                    res = res + load_c(cr.mu) * old;
                }
                const TraceScalar delta_raw = -res / r_diag;
                const TraceScalar relax = (cr.kind == TracedJointRow::Kind::Drive) ? b_one : b_omega;
                TraceScalar neu = old + relax * delta_raw;
                if (cr.kind == TracedJointRow::Kind::Drive) {
                    const TraceScalar r_cap = load_c(cr.cap);
                    neu = ops::min(ops::max(neu, -r_cap), r_cap);
                } else if (cr.kind != TracedJointRow::Kind::Mimic) {
                    neu = ops::max(neu, b_zero);
                }
                neu = ops::select(r_run, neu, old);
                const TraceScalar dimp = neu - old;
                blam[r] = neu;
                for (int32_t k = 0; k < nd; ++k) {
                    bv[static_cast<size_t>(k)] = bv[static_cast<size_t>(k)] + load_c(cr.y[static_cast<size_t>(k)]) * dimp;
                }
            }
            if (fused_vlim_opt) {
                for (size_t r = 0; r < n_rows; ++r) {
                    const auto& cr = crows[r];
                    if (cr.kind != TracedJointRow::Kind::Drive || !cr.has_fused_vlim) continue;
                    const TraceBool r_run = ops::ne(load_c(cr.run), b_zero);
                    const TraceScalar r_vlim = load_c(cr.vlim);
                    const TraceBool clamp_ok = r_run && ops::gt(r_vlim, b_zero);
                    const TraceScalar speed = bv[static_cast<size_t>(cr.local_dof)];
                    const TraceScalar clamped = ops::min(ops::max(speed, -r_vlim), r_vlim);
                    const TraceScalar diag = load_c(cr.y[static_cast<size_t>(cr.local_dof)]) + b_cfm;
                    const TraceScalar dimp = ops::select(
                        clamp_ok && ops::gt(diag, b_zero), (clamped - speed) / diag, b_zero);
                    for (int32_t k = 0; k < nd; ++k) {
                        bv[static_cast<size_t>(k)] = bv[static_cast<size_t>(k)] + load_c(cr.y[static_cast<size_t>(k)]) * dimp;
                    }
                }
            }

            for (int32_t k = 0; k < nd; ++k) {
                body.record_output(b_st_out, static_cast<uint32_t>(k), bv[static_cast<size_t>(k)].id);
            }
            for (size_t r = 0; r < n_rows; ++r) {
                body.record_output(b_st_out, static_cast<uint32_t>(nd) + static_cast<uint32_t>(r), blam[r].id);
            }
        }

        const std::vector<uint32_t> final_state = parent_tape.make_loop(
            "pgs_art" + std::to_string(art),
            static_cast<uint32_t>(opt.iterations),
            init_state,
            invariant_inputs,
            std::move(body));
        for (int32_t k = 0; k < nd; ++k) {
            v_out[k] = TraceScalar::from_node(final_state[static_cast<size_t>(k)]);
        }
        return;
    }

    // Unrolled PGS fallback (when `loop_rolled_pgs == false` or `iterations == 1`).
    std::vector<TraceScalar> lam(rows.size(), zero);
    for (int32_t iter = 0; iter < opt.iterations; ++iter) {
        for (size_t r = 0; r < rows.size(); ++r) {
            const auto& row = rows[r];
            const TraceBool ok_diag = ops::gt(row.diag, singular_diag);
            const TraceBool run = row.active && ok_diag;
            const TraceScalar old = lam[r];
            TraceScalar res = row.sign * v_out[row.local_dof] + row.rhs;
            if (row.kind == TracedJointRow::Kind::Mimic) {
                res = res - row.scale * v_out[row.leader_dof];
            } else if (row.kind == TracedJointRow::Kind::Drive) {
                res = res + row.mu * old;
            }
            const TraceScalar delta_raw = -res / row.diag;
            const TraceScalar relax = (row.kind == TracedJointRow::Kind::Drive) ? one : omega;
            TraceScalar neu = old + relax * delta_raw;
            if (row.kind == TracedJointRow::Kind::Drive) {
                neu = ops::min(ops::max(neu, -row.cap), row.cap);
            } else if (row.kind != TracedJointRow::Kind::Mimic) {
                neu = ops::max(neu, zero);
            }
            neu = ops::select(run, neu, old);
            const TraceScalar dimp = neu - old;
            lam[r] = neu;
            for (int32_t k = 0; k < nd; ++k) {
                v_out[k] = v_out[k] + row.y[static_cast<size_t>(k)] * dimp;
            }
        }
        if (fused_vlim_opt) {
            for (size_t r = 0; r < rows.size(); ++r) {
                const auto& row = rows[r];
                if (row.kind != TracedJointRow::Kind::Drive || !row.has_fused_vlim) continue;
                const TraceBool r_run = row.active && ops::gt(row.diag, singular_diag);
                const TraceBool clamp_ok = r_run && ops::gt(row.vlim, zero);
                const TraceScalar speed = v_out[row.local_dof];
                const TraceScalar clamped = ops::min(ops::max(speed, -row.vlim), row.vlim);
                const TraceScalar diag = row.y[static_cast<size_t>(row.local_dof)] + cfm;
                const TraceScalar dimp = ops::select(
                    clamp_ok && ops::gt(diag, zero), (clamped - speed) / diag, zero);
                for (int32_t k = 0; k < nd; ++k) {
                    v_out[k] = v_out[k] + row.y[static_cast<size_t>(k)] * dimp;
                }
            }
        }
    }
}

void prescale_art_velocities_traced(
    const ModelData& m, const Options& opt, int32_t art,
    const DynamicParamInputs& dyn, const TraceScalar& dt,
    TraceScalar* qd_work_art
) {
    const int32_t j0 = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j1 = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t d0 = m.art_dof_start[static_cast<size_t>(art)];
    const bool fused = opt.fuse_joint_velocity_limits &&
                       std::isfinite(opt.velocity_limit_activation_fraction);
    const bool dyn_drv = (dyn.target_ke != nullptr || dyn.target_kd != nullptr || dyn.effort_limit != nullptr);

    auto is_static_bounded_drive = [&](int32_t d) -> bool {
        const size_t du = static_cast<size_t>(d);
        return m.clamps_explicit_drive_effort[du] == 0 &&
               std::isfinite(m.effort_limit[du]) && m.effort_limit[du] > 0.0f &&
               (m.target_ke[du] > 0.0f || m.target_kd[du] > 0.0f);
    };

    auto has_speed_limit = [&](int32_t d) -> bool {
        const size_t du = static_cast<size_t>(d);
        return m.velocity_limit[du] > 0.0f && std::isfinite(m.velocity_limit[du]);
    };

    bool any_speed_limited = false;
    for (int32_t j = j0; j < j1; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        if (!joint_has_scalar_coords_local(type) || m.joint_is_prescribed(j)) continue;
        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            if (!has_speed_limit(d)) continue;
            if (!dyn_drv && fused && is_static_bounded_drive(d)) continue;
            any_speed_limited = true;
        }
    }
    if (!any_speed_limited) return;

    const TraceScalar zero = ops::zero<TraceScalar>();
    const TraceScalar one = ops::one<TraceScalar>();
    const TraceScalar eps = ops::constant<TraceScalar>(1.0e-30);

    auto is_eligible_traced = [&](int32_t d) -> TraceBool {
        if (!fused) return TraceBool(true);
        const size_t du = static_cast<size_t>(d);
        if (m.clamps_explicit_drive_effort[du] != 0 || !std::isfinite(m.effort_limit[du])) {
            return TraceBool(true);
        }
        if (!dyn_drv) {
            return TraceBool(!is_static_bounded_drive(d));
        }
        const int32_t ddi = d - dyn.dof_base;
        const TraceScalar ke = (dyn.target_ke != nullptr)
            ? ops::max(dyn.target_ke[ddi], zero) : ops::constant<TraceScalar>(m.target_ke[du]);
        const TraceScalar kd = (dyn.target_kd != nullptr)
            ? ops::max(dyn.target_kd[ddi], zero) : ops::constant<TraceScalar>(m.target_kd[du]);
        const TraceScalar cap_s = (dyn.effort_limit != nullptr)
            ? ops::max(dyn.effort_limit[ddi], zero) : ops::constant<TraceScalar>(m.effort_limit[du]);
        const TraceBool bounded = ops::gt(ke * dt + kd, zero) && ops::gt(cap_s, zero);
        return !bounded;
    };

    // Pass 1: find minimum ratio over eligible scalar DOFs with finite positive velocity_limit.
    TraceScalar scale = one;
    for (int32_t j = j0; j < j1; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        if (!joint_has_scalar_coords_local(type) || m.joint_is_prescribed(j)) continue;
        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            if (!has_speed_limit(d)) continue;
            if (!dyn_drv && fused && is_static_bounded_drive(d)) continue;
            const TraceScalar lim_raw = (dyn.velocity_limit != nullptr)
                ? dyn.velocity_limit[d - dyn.dof_base]
                : ops::constant<TraceScalar>(m.velocity_limit[static_cast<size_t>(d)]);
            const TraceScalar spd = ops::abs(qd_work_art[d - d0]);
            const TraceBool trig = is_eligible_traced(d) && ops::gt(lim_raw, zero) && ops::gt(spd, lim_raw);
            scale = ops::select(trig, ops::min(scale, lim_raw / ops::max(spd, eps)), scale);
        }
    }

    // Pass 2: uniformly scale ALL eligible scalar DOFs in the articulation (matches solver_core.cpp).
    for (int32_t j = j0; j < j1; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        if (!joint_has_scalar_coords_local(type) || m.joint_is_prescribed(j)) continue;
        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            if (!dyn_drv && fused && is_static_bounded_drive(d)) continue;
            const int32_t ld = d - d0;
            if (!dyn_drv) {
                qd_work_art[ld] = qd_work_art[ld] * scale;
            } else {
                const TraceBool elig = is_eligible_traced(d);
                qd_work_art[ld] = ops::select(elig, qd_work_art[ld] * scale, qd_work_art[ld]);
            }
        }
    }
}

/// Populate optional dynamic parameter input slots on `tape` according to `dynamic_mask`.
struct DynamicSlotStorage {
    std::vector<TraceScalar> body_mass;
    std::vector<TraceScalar> body_inertia;
    std::vector<TraceScalar> target_ke;
    std::vector<TraceScalar> target_kd;
    std::vector<TraceScalar> effort_limit;
    std::vector<TraceScalar> limit_lower;
    std::vector<TraceScalar> limit_upper;
    std::vector<TraceScalar> velocity_limit;
    std::vector<TraceScalar> passive_damping;

    DynamicParamInputs bind(
        TraceTape& tape, uint32_t dynamic_mask,
        int32_t nb, int32_t nd, int32_t body_base, int32_t dof_base
    ) {
        DynamicParamInputs out;
        out.body_base = body_base;
        out.dof_base = dof_base;
        if ((dynamic_mask & BAKE_DYNAMIC_MASS_INERTIA) != 0u) {
            const uint32_t sm = tape.add_input_slot("dyn_body_mass", static_cast<uint32_t>(nb));
            const uint32_t si = tape.add_input_slot("dyn_body_inertia", static_cast<uint32_t>(3 * nb));
            body_mass.resize(static_cast<size_t>(nb));
            body_inertia.resize(static_cast<size_t>(3 * nb));
            for (int32_t i = 0; i < nb; ++i) {
                body_mass[static_cast<size_t>(i)] = TraceScalar::input(sm, static_cast<uint32_t>(i));
                for (int k = 0; k < 3; ++k) {
                    body_inertia[static_cast<size_t>(3 * i + k)] =
                        TraceScalar::input(si, static_cast<uint32_t>(3 * i + k));
                }
            }
            out.body_mass = body_mass.data();
            out.body_inertia = body_inertia.data();
        }
        if ((dynamic_mask & BAKE_DYNAMIC_DRIVES) != 0u) {
            const uint32_t ske = tape.add_input_slot("dyn_target_ke", static_cast<uint32_t>(nd));
            const uint32_t skd = tape.add_input_slot("dyn_target_kd", static_cast<uint32_t>(nd));
            const uint32_t sef = tape.add_input_slot("dyn_effort_limit", static_cast<uint32_t>(nd));
            target_ke.resize(static_cast<size_t>(nd));
            target_kd.resize(static_cast<size_t>(nd));
            effort_limit.resize(static_cast<size_t>(nd));
            for (int32_t i = 0; i < nd; ++i) {
                target_ke[static_cast<size_t>(i)] = TraceScalar::input(ske, static_cast<uint32_t>(i));
                target_kd[static_cast<size_t>(i)] = TraceScalar::input(skd, static_cast<uint32_t>(i));
                effort_limit[static_cast<size_t>(i)] = TraceScalar::input(sef, static_cast<uint32_t>(i));
            }
            out.target_ke = target_ke.data();
            out.target_kd = target_kd.data();
            out.effort_limit = effort_limit.data();
        }
        if ((dynamic_mask & BAKE_DYNAMIC_LIMITS) != 0u) {
            const uint32_t slo = tape.add_input_slot("dyn_limit_lower", static_cast<uint32_t>(nd));
            const uint32_t shi = tape.add_input_slot("dyn_limit_upper", static_cast<uint32_t>(nd));
            const uint32_t svl = tape.add_input_slot("dyn_velocity_limit", static_cast<uint32_t>(nd));
            limit_lower.resize(static_cast<size_t>(nd));
            limit_upper.resize(static_cast<size_t>(nd));
            velocity_limit.resize(static_cast<size_t>(nd));
            for (int32_t i = 0; i < nd; ++i) {
                limit_lower[static_cast<size_t>(i)] = TraceScalar::input(slo, static_cast<uint32_t>(i));
                limit_upper[static_cast<size_t>(i)] = TraceScalar::input(shi, static_cast<uint32_t>(i));
                velocity_limit[static_cast<size_t>(i)] = TraceScalar::input(svl, static_cast<uint32_t>(i));
            }
            out.limit_lower = limit_lower.data();
            out.limit_upper = limit_upper.data();
            out.velocity_limit = velocity_limit.data();
        }
        if ((dynamic_mask & BAKE_DYNAMIC_DAMPING) != 0u) {
            const uint32_t sdp = tape.add_input_slot("dyn_passive_damping", static_cast<uint32_t>(nd));
            passive_damping.resize(static_cast<size_t>(nd));
            for (int32_t i = 0; i < nd; ++i) {
                passive_damping[static_cast<size_t>(i)] = TraceScalar::input(sdp, static_cast<uint32_t>(i));
            }
            out.passive_damping = passive_damping.data();
        }
        return out;
    }
};

void tape_backed_fk_fn(const ModelData& m, const float* q, int32_t art, Workspace& ws, void* ctx) {
    const auto* baked = static_cast<const BakedArticulationTape*>(ctx);
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    if (nb <= 0) return;

    const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
    const int32_t q_end = m.joint_q_start[static_cast<size_t>(j_end)];
    const int32_t nq = q_end - q_start;

    const float dummy_in = 0.0f;
    std::vector<float> zero_coords;
    const float* q_ptr = &dummy_in;
    if (nq > 0) {
        if (q != nullptr) {
            q_ptr = q + q_start;
        } else {
            zero_coords.assign(static_cast<size_t>(nq), 0.0f);
            q_ptr = zero_coords.data();
        }
    }
    const float* ins[1] = {q_ptr};

    std::vector<float> body_pos(static_cast<size_t>(3 * nb), 0.0f);
    std::vector<float> body_rot(static_cast<size_t>(4 * nb), 0.0f);
    std::vector<float> body_com(static_cast<size_t>(3 * nb), 0.0f);
    float origin[3] = {0.0f, 0.0f, 0.0f};
    float* outs[4] = {body_pos.data(), body_rot.data(), body_com.data(), origin};

    baked->fk_tape.evaluate(ins, outs);

    for (int32_t lj = 0; lj < nb; ++lj) {
        const int32_t child = m.joint_child[static_cast<size_t>(j_start + lj)];
        ws.body_q[static_cast<size_t>(child)] = Transformf(
            Vec3f(body_pos[static_cast<size_t>(3 * lj + 0)],
                  body_pos[static_cast<size_t>(3 * lj + 1)],
                  body_pos[static_cast<size_t>(3 * lj + 2)]),
            Quatf(body_rot[static_cast<size_t>(4 * lj + 0)],
                  body_rot[static_cast<size_t>(4 * lj + 1)],
                  body_rot[static_cast<size_t>(4 * lj + 2)],
                  body_rot[static_cast<size_t>(4 * lj + 3)]));
        ws.body_com_world[static_cast<size_t>(child)] = Vec3f(
            body_com[static_cast<size_t>(3 * lj + 0)],
            body_com[static_cast<size_t>(3 * lj + 1)],
            body_com[static_cast<size_t>(3 * lj + 2)]);
    }
    ws.art_origin[static_cast<size_t>(art)] = Vec3f(origin[0], origin[1], origin[2]);
}

void tape_backed_fused_prepare_fn(
    const ModelData& m, const Options& /*opt*/, const StateView& s, float dt,
    int32_t art, Workspace& ws, void* ctx
) {
    const auto* baked = static_cast<const BakedArticulationTape*>(ctx);
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    if (nb <= 0) return;

    const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
    const int32_t q_end = m.joint_q_start[static_cast<size_t>(j_end)];
    const int32_t nq = q_end - q_start;
    const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];

    const float dummy_in = 0.0f;
    float dummy_out = 0.0f;
    std::vector<float> zero_coords;
    std::vector<float> zero_dofs;

    const float* q_ptr = &dummy_in;
    if (nq > 0) {
        if (s.q != nullptr) {
            q_ptr = s.q + q_start;
        } else {
            zero_coords.assign(static_cast<size_t>(nq), 0.0f);
            q_ptr = zero_coords.data();
        }
    }

    auto safe_dof_ptr = [&](const float* ptr) -> const float* {
        if (nd <= 0) return &dummy_in;
        if (ptr != nullptr) return ptr + dof_start;
        if (zero_dofs.empty()) zero_dofs.assign(static_cast<size_t>(nd), 0.0f);
        return zero_dofs.data();
    };

    const float* qd_src = (nd > 0 && ws.qd_work.size() >= static_cast<size_t>(dof_start + nd))
        ? (ws.qd_work.data() + dof_start)
        : safe_dof_ptr(s.qd);
    const Vec3f g = ws.gravity_for_art(art);
    float grav[3] = {g.x, g.y, g.z};
    float dt_in[1] = {dt};

    const float* ins[7] = {
        q_ptr,
        qd_src,
        safe_dof_ptr(s.target_pos),
        safe_dof_ptr(s.target_vel),
        safe_dof_ptr(s.applied_tau),
        grav,
        dt_in,
    };

    std::vector<float> body_pos(static_cast<size_t>(3 * nb), 0.0f);
    std::vector<float> body_rot(static_cast<size_t>(4 * nb), 0.0f);
    std::vector<float> body_com(static_cast<size_t>(3 * nb), 0.0f);

    float* outs[7] = {
        body_pos.data(),
        body_rot.data(),
        body_com.data(),
        nd > 0 ? ws.H_ptr(art) : &dummy_out,
        nd > 0 ? ws.L_ptr(art) : &dummy_out,
        nd > 0 ? (ws.tau.data() + dof_start) : &dummy_out,
        nd > 0 ? (ws.v_hat.data() + dof_start) : &dummy_out,
    };

    baked->dynamics_tape.evaluate(ins, outs);

    for (int32_t lj = 0; lj < nb; ++lj) {
        const int32_t child = m.joint_child[static_cast<size_t>(j_start + lj)];
        ws.body_q[static_cast<size_t>(child)] = Transformf(
            Vec3f(body_pos[static_cast<size_t>(3 * lj + 0)],
                  body_pos[static_cast<size_t>(3 * lj + 1)],
                  body_pos[static_cast<size_t>(3 * lj + 2)]),
            Quatf(body_rot[static_cast<size_t>(4 * lj + 0)],
                  body_rot[static_cast<size_t>(4 * lj + 1)],
                  body_rot[static_cast<size_t>(4 * lj + 2)],
                  body_rot[static_cast<size_t>(4 * lj + 3)]));
        ws.body_com_world[static_cast<size_t>(child)] = Vec3f(
            body_com[static_cast<size_t>(3 * lj + 0)],
            body_com[static_cast<size_t>(3 * lj + 1)],
            body_com[static_cast<size_t>(3 * lj + 2)]);
    }
    const int32_t root_child = m.joint_child[static_cast<size_t>(j_start)];
    ws.art_origin[static_cast<size_t>(art)] = ws.body_com_world[static_cast<size_t>(root_child)];

    if (nd > 0 && ws.factor_scale.size() >= static_cast<size_t>(nd)) {
        const float* H_art = ws.H_ptr(art);
        for (int32_t j = 0; j < nd; ++j) {
            ws.factor_scale[static_cast<size_t>(j)] =
                std::sqrt(std::max(H_art[j * nd + j], 1.0e-30f));
        }
    }

    const float* qd_full = !ws.qd_work.empty() ? ws.qd_work.data() : s.qd;
    if ((m.coord_count == 0 || s.q != nullptr) && (m.dof_count == 0 || qd_full != nullptr)) {
        inverse_dynamics_art<float>(
            m, art, s.q, qd_full, s.body_wrenches,
            g, dt,
            ws.body_q.data(), ws.body_com_world.data(), ws.art_origin[static_cast<size_t>(art)],
            ws.joint_s.data(), ws.body_v.data(), ws.body_a.data(),
            ws.body_bias.data(), ws.body_is.data(),
            false, nullptr);
    }

    for (int32_t d = 0; d < nd; ++d) {
        ws.v_out[static_cast<size_t>(dof_start + d)] = ws.v_hat[static_cast<size_t>(dof_start + d)];
        ws.v_snap[static_cast<size_t>(dof_start + d)] = ws.v_hat[static_cast<size_t>(dof_start + d)];
    }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// Compilation Hash & Deterministic Profitability Cost Model
// ════════════════════════════════════════════════════════════════════════════

uint64_t compute_world_compilation_hash(
    const ModelData& m,
    const Options& opt,
    int32_t world,
    const BakeConfig& cfg
) {
    if (world < 0 || world >= m.world_count ||
        static_cast<size_t>(world + 1) >= m.world_art_start.size()) {
        return 0ULL;
    }

    uint64_t h = 14695981039346656037ULL;
    fnv1a_mix_u64(h, kCompilerVersionTag);
    fnv1a_mix_u64(h, cfg.use_reverse_cholesky ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, cfg.loop_rolled_pgs ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, cfg.schedule_live_range ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, static_cast<uint64_t>(cfg.dynamic_mask));
    fnv1a_mix_i32(h, cfg.fission_dof_threshold);
    fnv1a_mix_i32(h, cfg.fission_live_threshold);

    fnv1a_mix_u64(h, opt.compute_dynamics_options_hash());
    fnv1a_mix_i32(h, opt.iterations);
    fnv1a_mix_i32(h, opt.velocity_iterations);
    fnv1a_mix_u64(h, opt.nesterov_momentum ? 1ULL : 0ULL);
    fnv1a_mix_i32(h, static_cast<int32_t>(opt.impact_model));
    fnv1a_mix_i32(h, opt.mass_matrix_interval);
    fnv1a_mix_u64(h, opt.sleep_enabled ? 1ULL : 0ULL);
    fnv1a_mix_f32(h, opt.cfm);
    fnv1a_mix_f32(h, opt.beta);
    fnv1a_mix_f32(h, opt.omega);
    fnv1a_mix_f32(h, opt.convergence_epsilon);
    fnv1a_mix_f32(h, opt.joint_limit_activation_gap);
    fnv1a_mix_f32(h, opt.joint_limit_activation_speed_scale);
    fnv1a_mix_f32(h, opt.velocity_limit_activation_fraction);
    fnv1a_mix_u64(h, opt.fuse_joint_velocity_limits ? 1ULL : 0ULL);

    fnv1a_mix_f32(h, m.authored_linear_damping);
    fnv1a_mix_f32(h, m.authored_angular_damping);
    fnv1a_mix_u64(h, m.has_cable_joints ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, m.has_dahl_hysteresis ? 1ULL : 0ULL);

    const bool bake_mass_inertia = (cfg.dynamic_mask & BAKE_DYNAMIC_MASS_INERTIA) == 0u;
    const bool bake_drives       = (cfg.dynamic_mask & BAKE_DYNAMIC_DRIVES) == 0u;
    const bool bake_limits       = (cfg.dynamic_mask & BAKE_DYNAMIC_LIMITS) == 0u;
    const bool bake_damping      = (cfg.dynamic_mask & BAKE_DYNAMIC_DAMPING) == 0u;

    const int32_t a0 = m.world_art_start[static_cast<size_t>(world)];
    const int32_t a1 = m.world_art_start[static_cast<size_t>(world + 1)];
    fnv1a_mix_i32(h, a1 - a0);
    for (int32_t art = a0; art < a1; ++art) {
        const size_t a = static_cast<size_t>(art);
        if (a + 1u >= m.art_joint_start.size() || a >= m.art_dof_count.size() ||
            a >= m.art_root_is_free.size()) {
            return 0ULL;
        }
        const int32_t j_start = m.art_joint_start[a];
        const int32_t j_end = m.art_joint_start[a + 1u];
        const int32_t nb = j_end - j_start;
        const int32_t nd = m.art_dof_count[a];
        const int32_t body_base = (nb > 0) ? m.joint_child[static_cast<size_t>(j_start)] : 0;

        fnv1a_mix_i32(h, nb);
        fnv1a_mix_i32(h, nd);
        fnv1a_mix_i32(h, m.art_root_is_free[a]);

        for (int32_t j = j_start; j < j_end; ++j) {
            const size_t jj = static_cast<size_t>(j);
            const int32_t parent = m.joint_parent[jj];
            const int32_t child = m.joint_child[jj];
            const int32_t anc = m.joint_ancestor[jj];
            const int32_t nq_j = m.joint_q_start[jj + 1u] - m.joint_q_start[jj];
            const int32_t nd_j = m.joint_qd_start[jj + 1u] - m.joint_qd_start[jj];

            fnv1a_mix_i32(h, m.joint_type[jj]);
            fnv1a_mix_i32(h, parent < 0 ? -1 : (parent - body_base));
            fnv1a_mix_i32(h, child - body_base);
            fnv1a_mix_i32(h, anc < 0 ? -1 : (anc - j_start));
            fnv1a_mix_i32(h, nq_j);
            fnv1a_mix_i32(h, nd_j);
            if (jj < m.joint_d6_linear_count.size()) fnv1a_mix_i32(h, m.joint_d6_linear_count[jj]);
            fnv1a_mix_transform(h, m.joint_xp[jj]);
            fnv1a_mix_transform(h, m.joint_xc[jj]);
            fnv1a_mix_vec3(h, m.joint_axis[jj]);
            if (jj < m.joint_rest_q.size()) fnv1a_mix_quat(h, m.joint_rest_q[jj]);
            if (jj < m.joint_dahl_eps_max.size()) fnv1a_mix_f32(h, m.joint_dahl_eps_max[jj]);
            if (jj < m.joint_dahl_tau.size()) fnv1a_mix_f32(h, m.joint_dahl_tau[jj]);

            const size_t cb = static_cast<size_t>(child);
            if (cb < m.body_gravity_scale.size()) fnv1a_mix_f32(h, m.body_gravity_scale[cb]);
            if (cb < m.body_kinematic.size()) fnv1a_mix_i32(h, static_cast<int32_t>(m.body_kinematic[cb]));
            if (cb < m.body_linear_damping.size()) fnv1a_mix_f32(h, m.body_linear_damping[cb]);
            if (cb < m.body_angular_damping.size()) fnv1a_mix_f32(h, m.body_angular_damping[cb]);
            fnv1a_mix_f32(h, cb < m.body_shape.size() ? m.body_shape[cb].patch_radius() : 0.0f);
            if (bake_mass_inertia) {
                fnv1a_mix_f32(h, m.body_mass[cb]);
                fnv1a_mix_vec3(h, m.body_inertia[cb]);
                fnv1a_mix_vec3(h, m.body_com[cb]);
            }

            for (int32_t d = m.joint_qd_start[jj]; d < m.joint_qd_start[jj + 1u]; ++d) {
                const size_t dd = static_cast<size_t>(d);
                fnv1a_mix_vec3(h, m.solve_axis(d));
                fnv1a_mix_f32(h, m.armature[dd]);
                fnv1a_mix_f32(h, m.passive_stiffness[dd]);
                fnv1a_mix_f32(h, m.spring_reference[dd]);
                fnv1a_mix_f32(h, dd < m.joint_friction.size() ? m.joint_friction[dd] : 0.0f);
                fnv1a_mix_f32(h, dd < m.joint_friction_load_coeff.size() ? m.joint_friction_load_coeff[dd] : 0.0f);
                fnv1a_mix_u64(h, static_cast<uint64_t>(m.clamps_explicit_drive_effort[dd]));

                // Structural finiteness/presence bits alter emitted DAG topology even when masked.
                const uint64_t struct_bits =
                    (std::isfinite(m.limit_lower[dd]) ? 1ULL : 0ULL) |
                    (std::isfinite(m.limit_upper[dd]) ? 2ULL : 0ULL) |
                    ((std::isfinite(m.velocity_limit[dd]) && m.velocity_limit[dd] > 0.0f) ? 4ULL : 0ULL) |
                    (std::isfinite(m.effort_limit[dd]) ? 8ULL : 0ULL) |
                    ((std::isfinite(m.effort_limit[dd]) && m.effort_limit[dd] > 0.0f) ? 16ULL : 0ULL);
                fnv1a_mix_u64(h, struct_bits);

                if (bake_drives) {
                    fnv1a_mix_f32(h, m.target_ke[dd]);
                    fnv1a_mix_f32(h, m.target_kd[dd]);
                    fnv1a_mix_f32(h, m.effort_limit[dd]);
                }
                if (bake_limits) {
                    fnv1a_mix_f32(h, m.limit_lower[dd]);
                    fnv1a_mix_f32(h, m.limit_upper[dd]);
                    fnv1a_mix_f32(h, m.velocity_limit[dd]);
                }
                if (bake_damping) {
                    fnv1a_mix_f32(h, m.passive_damping[dd]);
                }
            }
        }
    }

    // Mix world-local mimic constraints into the compilation hash.
    const int32_t q0_w = m.world_coord_start[static_cast<size_t>(world)];
    const int32_t d0_w = m.world_dof_start[static_cast<size_t>(world)];
    const int32_t d1_w = m.world_dof_start[static_cast<size_t>(world + 1)];
    for (const auto& mimic : m.mimics) {
        if (mimic.follower_dof >= d0_w && mimic.follower_dof < d1_w) {
            fnv1a_mix_i32(h, mimic.follower_dof - d0_w);
            fnv1a_mix_i32(h, mimic.leader_dof - d0_w);
            fnv1a_mix_i32(h, mimic.follower_coord - q0_w);
            fnv1a_mix_i32(h, mimic.leader_coord - q0_w);
            fnv1a_mix_f32(h, mimic.offset);
            fnv1a_mix_f32(h, mimic.scale);
            fnv1a_mix_u64(h, mimic.enabled ? 1ULL : 0ULL);
        }
    }
    return h == 0ULL ? 1ULL : h;
}

CompilationDecision choose_compilation_plan(
    const ModelData& m,
    const Options& opt,
    int32_t world_count,
    bool has_dynamic_contacts,
    const BakeConfig& cfg
) {
    CompilationDecision dec;
    dec.world_count = std::max(world_count, 1);
    if (m.world_count <= 0 || m.articulation_count <= 0 || m.world_dof_start.size() < 2u) {
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "empty or malformed model";
        return dec;
    }
    if (!m.is_uniform_world_layout && m.world_count > 1) {
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "heterogeneous per-world topologies require general CSR solver";
        return dec;
    }
    if (m.has_cable_joints || m.has_dahl_hysteresis) {
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "cables or Dahl hysteresis use general solver pipeline";
        return dec;
    }
    if (opt.sleep_enabled || opt.mass_matrix_interval > 1) {
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "sleep or deferred mass-matrix cadence uses general solver pipeline";
        return dec;
    }
    for (uint8_t kin : m.body_kinematic) {
        if (kin != 0) {
            dec.strategy = CompilationStrategy::FallbackGeneral;
            dec.rationale = "kinematic/prescribed bodies use general solver pipeline";
            return dec;
        }
    }
    for (float coeff : m.joint_friction_load_coeff) {
        if (coeff > 0.0f) {
            dec.strategy = CompilationStrategy::FallbackGeneral;
            dec.rationale = "load-dependent joint friction uses general solver pipeline";
            return dec;
        }
    }

    const int32_t d0 = m.world_dof_start[0];
    const int32_t d1 = m.world_dof_start[1];
    const int32_t nd = d1 - d0;
    dec.dofs_per_world = nd;

    if (nd <= 0) {
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "zero DOFs per world";
        return dec;
    }

    // Hard upper bound beyond which cooperative GPU kernels beat monolithic 1T/W.
    if (nd > 96) {
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "dofs_per_world > 96 exceeds 1T/W register/compile budget";
        return dec;
    }

    bool has_joint_friction = false;
    for (float fric : m.joint_friction) {
        if (fric > 0.0f) {
            has_joint_friction = true;
            break;
        }
    }
    bool mimics_same_articulation = true;
    for (const auto& mimic : m.mimics) {
        if (!mimic.enabled) continue;
        if (mimic.follower_dof < 0 || mimic.follower_dof >= m.dof_count ||
            mimic.leader_dof < 0 || mimic.leader_dof >= m.dof_count ||
            mimic.follower_dof == mimic.leader_dof ||
            m.art_of_dof[static_cast<size_t>(mimic.follower_dof)] !=
                m.art_of_dof[static_cast<size_t>(mimic.leader_dof)]) {
            mimics_same_articulation = false;
            break;
        }
    }

    const bool full_step_eligible =
        !has_dynamic_contacts &&
        m.closure_body_a.empty() &&
        mimics_same_articulation &&
        !has_joint_friction &&
        opt.velocity_iterations == 0 &&
        !opt.nesterov_momentum &&
        opt.impact_model == ImpactModel::SteelBias &&
        opt.convergence_epsilon <= 0.0f;

    if (full_step_eligible) {
        // Check if contact-free full-step compilation fits cleanly in registers.
        if (nd <= cfg.fission_dof_threshold) {
            const TraceTape probe = trace_world_full_step(m, opt, 0, cfg);
            const TraceTapeStats st = compute_tape_stats(probe);
            dec.estimated_nodes = st.total_nodes + st.loop_body_nodes;
            dec.estimated_peak_live = st.scheduled_peak_live_values;
            // Rolled PGS loops keep read-only invariants live across iterations; allow a higher
            // live-value budget for contact-free constrained arms where 1T/W wins by 2-4x.
            const int32_t full_step_live_limit = cfg.loop_rolled_pgs
                ? std::max(cfg.fission_live_threshold, 768)
                : cfg.fission_live_threshold;
            if (!probe.outputs().empty() &&
                dec.estimated_nodes <= 12000u &&
                static_cast<int32_t>(dec.estimated_peak_live) <= full_step_live_limit) {
                dec.strategy = CompilationStrategy::FullStep1TPerWorld;
                dec.rationale = "contact-free uniform batch fits in 1T/W register full-step kernel";
                return dec;
            }
        }
        // Larger contact-free robots fall through to staged dynamics or general fallback.
    }

    // Estimate dynamics stage complexity & register pressure.
    if (nd > cfg.fission_dof_threshold) {
        if (cfg.dynamic_mask == BAKE_DYNAMIC_NONE) {
            const StagedDynamicsPlan plan = trace_world_staged_dynamics(m, opt, 0, cfg);
            const TraceTapeStats s0 = compute_tape_stats(plan.stage0_fk_rnea_crba);
            const TraceTapeStats s1 = compute_tape_stats(plan.stage1_factor_predict);
            dec.estimated_nodes = s0.total_nodes + s1.total_nodes;
            dec.estimated_peak_live = std::max(s0.scheduled_peak_live_values, s1.scheduled_peak_live_values);
            if (!plan.stage0_fk_rnea_crba.outputs().empty() &&
                !plan.stage1_factor_predict.outputs().empty() &&
                dec.world_count >= 16 && dec.estimated_nodes <= 30000u) {
                dec.strategy = CompilationStrategy::StagedDynamics;
                dec.rationale = "dofs > fission threshold: 2-stage fissioned dynamics reduces peak registers";
                return dec;
            }
        }
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "staged dynamics unavailable, exceeds node budget, or world count too small";
        return dec;
    }

    const TraceTape dyn_probe = trace_world_dynamics(m, opt, 0, cfg);
    const TraceTapeStats st = compute_tape_stats(dyn_probe);
    dec.estimated_nodes = st.total_nodes;
    dec.estimated_peak_live = st.scheduled_peak_live_values;

    if (static_cast<int32_t>(st.scheduled_peak_live_values) > cfg.fission_live_threshold &&
        dec.world_count >= 16 && cfg.dynamic_mask == BAKE_DYNAMIC_NONE) {
        dec.strategy = CompilationStrategy::StagedDynamics;
        dec.rationale = "scheduled peak live values exceed single-kernel budget; using 2-stage fission";
        return dec;
    }

    if (!dyn_probe.outputs().empty() && st.total_nodes <= 20000u && dec.world_count >= 8) {
        dec.strategy = CompilationStrategy::DynamicsStage1TPerWorld;
        dec.rationale = "drop-in 1T/W compiled dynamics stage fits register budget";
        return dec;
    }

    dec.strategy = CompilationStrategy::FallbackGeneral;
    dec.rationale = "world count too small or tape too large to amortize compilation";
    return dec;
}

// ════════════════════════════════════════════════════════════════════════════
// Articulation Baker (FK, Free Dynamics, Full Step, Solver Dynamics, Fission)
// ════════════════════════════════════════════════════════════════════════════

TraceTape trace_articulation_fk(const ModelData& m, int32_t art) {
    if (art < 0 || art >= m.articulation_count) {
        return TraceTape{};
    }
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
    const int32_t q_end = m.joint_q_start[static_cast<size_t>(j_end)];
    const int32_t nq = q_end - q_start;

    int32_t body_offset = 0;
    int32_t body_span = 0;
    compute_art_body_span(m, art, body_offset, body_span);

    TraceTape tape;
    TraceTape::Scope scope(tape);

    const uint32_t slot_q = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t out_pos = tape.add_output_slot("body_pos", static_cast<uint32_t>(3 * nb));
    const uint32_t out_rot = tape.add_output_slot("body_rot", static_cast<uint32_t>(4 * nb));
    const uint32_t out_com = tape.add_output_slot("body_com", static_cast<uint32_t>(3 * nb));
    const uint32_t out_origin = tape.add_output_slot("origin", 3u);

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    for (int32_t i = 0; i < nq; ++i) {
        q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    }

    std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(body_span));
    std::vector<Vec3<TraceScalar>> body_com(static_cast<size_t>(body_span));

    const Vec3<TraceScalar> origin = (nb > 0)
        ? forward_kinematics_art<TraceScalar>(
              m, art, q.data(), body_q.data(), body_com.data(), q_start, body_offset)
        : Vec3<TraceScalar>::zero();

    for (int32_t lj = 0; lj < nb; ++lj) {
        const int32_t ci = m.joint_child[static_cast<size_t>(j_start + lj)] - body_offset;
        const auto& bq = body_q[static_cast<size_t>(ci)];
        const auto& bc = body_com[static_cast<size_t>(ci)];
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 0), bq.pos.x.id);
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 1), bq.pos.y.id);
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 2), bq.pos.z.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 0), bq.rot.x.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 1), bq.rot.y.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 2), bq.rot.z.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 3), bq.rot.w.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 0), bc.x.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 1), bc.y.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 2), bc.z.id);
    }
    tape.record_output(out_origin, 0u, origin.x.id);
    tape.record_output(out_origin, 1u, origin.y.id);
    tape.record_output(out_origin, 2u, origin.z.id);

    tape.compact_dce();
    return tape;
}

TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art, const BakeConfig& cfg
) {
    if (art < 0 || art >= m.articulation_count) {
        return TraceTape{};
    }
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
    const int32_t q_end = m.joint_q_start[static_cast<size_t>(j_end)];
    const int32_t nq = q_end - q_start;
    const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];

    int32_t body_offset = 0;
    int32_t body_span = 0;
    compute_art_body_span(m, art, body_offset, body_span);

    TraceTape tape;
    TraceTape::Scope scope(tape);

    const uint32_t slot_q = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t slot_qd = tape.add_input_slot("qd", static_cast<uint32_t>(nd));
    const uint32_t slot_tpos = tape.add_input_slot("target_pos", static_cast<uint32_t>(nd));
    const uint32_t slot_tvel = tape.add_input_slot("target_vel", static_cast<uint32_t>(nd));
    const uint32_t slot_atau = tape.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
    const uint32_t slot_grav = tape.add_input_slot("gravity", 3u);
    const uint32_t slot_dt = tape.add_input_slot("dt", 1u);

    DynamicSlotStorage dyn_storage;
    const DynamicParamInputs dyn = dyn_storage.bind(
        tape, cfg.dynamic_mask, body_span, nd, body_offset, dof_start);

    const uint32_t out_pos = tape.add_output_slot("body_pos", static_cast<uint32_t>(3 * nb));
    const uint32_t out_rot = tape.add_output_slot("body_rot", static_cast<uint32_t>(4 * nb));
    const uint32_t out_com = tape.add_output_slot("body_com", static_cast<uint32_t>(3 * nb));
    const uint32_t out_H = tape.add_output_slot("H", static_cast<uint32_t>(nd * nd));
    const uint32_t out_L = tape.add_output_slot("L", static_cast<uint32_t>(nd * nd));
    const uint32_t out_tau = tape.add_output_slot("tau", static_cast<uint32_t>(nd));
    const uint32_t out_vhat = tape.add_output_slot("v_hat", static_cast<uint32_t>(nd));

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    std::vector<TraceScalar> qd(static_cast<size_t>(nd));
    std::vector<TraceScalar> tpos(static_cast<size_t>(nd));
    std::vector<TraceScalar> tvel(static_cast<size_t>(nd));
    std::vector<TraceScalar> atau(static_cast<size_t>(nd));
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)] = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
        tpos[static_cast<size_t>(i)] = TraceScalar::input(slot_tpos, static_cast<uint32_t>(i));
        tvel[static_cast<size_t>(i)] = TraceScalar::input(slot_tvel, static_cast<uint32_t>(i));
        atau[static_cast<size_t>(i)] = TraceScalar::input(slot_atau, static_cast<uint32_t>(i));
    }
    const Vec3<TraceScalar> gravity(
        TraceScalar::input(slot_grav, 0u),
        TraceScalar::input(slot_grav, 1u),
        TraceScalar::input(slot_grav, 2u));
    const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);

    std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(body_span));
    std::vector<Vec3<TraceScalar>> body_com(static_cast<size_t>(body_span));
    std::vector<SpatialVec<TraceScalar>> joint_s(static_cast<size_t>(nd));
    std::vector<SpatialVec<TraceScalar>> body_v(static_cast<size_t>(body_span));
    std::vector<SpatialVec<TraceScalar>> body_a(static_cast<size_t>(body_span));
    std::vector<SpatialVec<TraceScalar>> body_bias(static_cast<size_t>(body_span));
    std::vector<CompositeInertia<TraceScalar>> body_is(static_cast<size_t>(body_span));
    std::vector<CompositeInertia<TraceScalar>> body_ic(static_cast<size_t>(body_span));
    std::vector<SpatialVec<TraceScalar>> body_ft(static_cast<size_t>(body_span));
    std::vector<TraceScalar> tau(static_cast<size_t>(nd));
    std::vector<TraceScalar> drive_k(static_cast<size_t>(nd));
    std::vector<TraceScalar> v_hat(static_cast<size_t>(nd));
    std::vector<TraceScalar> H(static_cast<size_t>(nd * nd));
    std::vector<TraceScalar> L(static_cast<size_t>(nd * nd));
    std::vector<TraceScalar> scale(static_cast<size_t>(nd));
    std::vector<TraceScalar> cable_blocks(m.has_cable_joints ? static_cast<size_t>(nb * 36) : 0u);

    if (nb > 0) {
        const Vec3<TraceScalar> origin = forward_kinematics_art<TraceScalar>(
            m, art, q.data(), body_q.data(), body_com.data(), q_start, body_offset);

        inverse_dynamics_art_traced(
            m, art, q.data(), qd.data(), gravity, dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_v.data(), body_a.data(), body_bias.data(), body_is.data(),
            dyn, q_start, dof_start, body_offset);

        compute_tau_art_traced(
            m, opt, art, q.data(), qd.data(), tpos.data(), tvel.data(), atau.data(), dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_bias.data(), body_ft.data(), tau.data(), drive_k.data(),
            m.has_cable_joints ? cable_blocks.data() : nullptr,
            dyn, q_start, dof_start, body_offset, j_start);

        mass_matrix_art<TraceScalar>(
            m, art, joint_s.data(), body_is.data(), drive_k.data(),
            body_ic.data(), H.data(),
            m.has_cable_joints ? cable_blocks.data() : nullptr,
            dof_start, body_offset, j_start);

        const bool use_rev = cfg.use_reverse_cholesky && (j_end > j_start + 1);
        if (nd > 0) {
            const TraceScalar rel_load =
                ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));
            if (use_rev) {
                const auto dof_parent = build_art_dof_parent(m, art);
                equilibrated_reverse_cholesky<TraceScalar>(
                    H.data(), L.data(), scale.data(), dof_parent, nd, rel_load);
                const bool is_kin = static_cast<size_t>(art) < m.art_is_kinematic.size() &&
                                    m.art_is_kinematic[static_cast<size_t>(art)] != 0;
                if (is_kin) {
                    for (int32_t d = 0; d < nd; ++d) tau[static_cast<size_t>(d)] = ops::zero<TraceScalar>();
                } else {
                    reverse_cholesky_solve_in_place<TraceScalar>(L.data(), dof_parent, tau.data(), nd);
                }
                for (int32_t d = 0; d < nd; ++d) {
                    v_hat[static_cast<size_t>(d)] = qd[static_cast<size_t>(d)] + tau[static_cast<size_t>(d)] * dt_s;
                }
                for (int32_t j = j_start; j < j_end; ++j) {
                    if (!m.joint_is_prescribed(j)) continue;
                    for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                         d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                        v_hat[static_cast<size_t>(d - dof_start)] = qd[static_cast<size_t>(d - dof_start)];
                    }
                }
            } else {
                equilibrated_cholesky<TraceScalar>(H.data(), L.data(), scale.data(), nd, rel_load);
                if (dyn.body_inertia != nullptr) {
                    const bool is_kin = static_cast<size_t>(art) < m.art_is_kinematic.size() &&
                                        m.art_is_kinematic[static_cast<size_t>(art)] != 0;
                    if (is_kin) {
                        for (int32_t d = 0; d < nd; ++d) tau[static_cast<size_t>(d)] = ops::zero<TraceScalar>();
                    } else {
                        cholesky_solve_in_place<TraceScalar>(L.data(), tau.data(), nd);
                    }
                    for (int32_t d = 0; d < nd; ++d) {
                        v_hat[static_cast<size_t>(d)] = qd[static_cast<size_t>(d)] + tau[static_cast<size_t>(d)] * dt_s;
                    }
                    for (int32_t j = j_start; j < j_end; ++j) {
                        if (!m.joint_is_prescribed(j)) continue;
                        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                            v_hat[static_cast<size_t>(d - dof_start)] = qd[static_cast<size_t>(d - dof_start)];
                        }
                    }
                    apply_free_gyro_traced(
                        m, art, L.data(), /*is_reverse_cholesky=*/false,
                        body_q.data(), qd.data(), v_hat.data(), dt_s, dyn, dof_start, body_offset);
                } else {
                    predictor_art<TraceScalar>(
                        m, art, L.data(), body_q.data(), qd.data(), tau.data(), v_hat.data(), dt_s,
                        dof_start, body_offset);
                }
            }
        }
    }

    for (int32_t lj = 0; lj < nb; ++lj) {
        const int32_t ci = m.joint_child[static_cast<size_t>(j_start + lj)] - body_offset;
        const auto& bq = body_q[static_cast<size_t>(ci)];
        const auto& bc = body_com[static_cast<size_t>(ci)];
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 0), bq.pos.x.id);
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 1), bq.pos.y.id);
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 2), bq.pos.z.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 0), bq.rot.x.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 1), bq.rot.y.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 2), bq.rot.z.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 3), bq.rot.w.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 0), bc.x.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 1), bc.y.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 2), bc.z.id);
    }
    for (int32_t i = 0; i < nd * nd; ++i) {
        tape.record_output(out_H, static_cast<uint32_t>(i), H[static_cast<size_t>(i)].id);
        tape.record_output(out_L, static_cast<uint32_t>(i), L[static_cast<size_t>(i)].id);
    }
    for (int32_t i = 0; i < nd; ++i) {
        tape.record_output(out_tau, static_cast<uint32_t>(i), tau[static_cast<size_t>(i)].id);
        tape.record_output(out_vhat, static_cast<uint32_t>(i), v_hat[static_cast<size_t>(i)].id);
    }

    tape.compact_dce();
    return tape;
}

TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art
) {
    BakeConfig cfg;
    cfg.use_reverse_cholesky = false;  // Preserve standard forward L layout for SteelRef Workspace.
    return trace_articulation_free_dynamics(m, opt, art, cfg);
}

TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art, float /*dt_hint*/
) {
    return trace_articulation_free_dynamics(m, opt, art);
}

TraceTape trace_world_full_step(
    const ModelData& m, const Options& opt, int32_t world, const BakeConfig& cfg
) {
    TraceTape tape;
    if (world < 0 || world >= m.world_count) return tape;
    const int32_t a0 = m.world_art_start[static_cast<size_t>(world)];
    const int32_t a1 = m.world_art_start[static_cast<size_t>(world + 1)];
    const int32_t b0_w = m.world_body_start[static_cast<size_t>(world)];
    const int32_t b1_w = m.world_body_start[static_cast<size_t>(world + 1)];
    const int32_t q0_w = m.world_coord_start[static_cast<size_t>(world)];
    const int32_t q1_w = m.world_coord_start[static_cast<size_t>(world + 1)];
    const int32_t d0_w = m.world_dof_start[static_cast<size_t>(world)];
    const int32_t d1_w = m.world_dof_start[static_cast<size_t>(world + 1)];
    const int32_t nb_w = b1_w - b0_w;
    const int32_t nq = q1_w - q0_w;
    const int32_t nd = d1_w - d0_w;

    TraceTape::Scope scope(tape);
    const uint32_t slot_q    = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t slot_qd   = tape.add_input_slot("qd", static_cast<uint32_t>(nd));
    const uint32_t slot_tpos = tape.add_input_slot("target_pos", static_cast<uint32_t>(nd));
    const uint32_t slot_tvel = tape.add_input_slot("target_vel", static_cast<uint32_t>(nd));
    const uint32_t slot_atau = tape.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
    const uint32_t slot_grav = tape.add_input_slot("gravity", 3u);
    const uint32_t slot_dt   = tape.add_input_slot("dt", 1u);

    DynamicSlotStorage dyn_storage;
    const DynamicParamInputs dyn = dyn_storage.bind(tape, cfg.dynamic_mask, nb_w, nd, b0_w, d0_w);

    const uint32_t out_q  = tape.add_output_slot("q_next", static_cast<uint32_t>(nq));
    const uint32_t out_qd = tape.add_output_slot("qd_next", static_cast<uint32_t>(nd));

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    std::vector<TraceScalar> qd(static_cast<size_t>(nd));
    std::vector<TraceScalar> tpos(static_cast<size_t>(nd));
    std::vector<TraceScalar> tvel(static_cast<size_t>(nd));
    std::vector<TraceScalar> atau(static_cast<size_t>(nd));
    for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)]   = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
        tpos[static_cast<size_t>(i)] = TraceScalar::input(slot_tpos, static_cast<uint32_t>(i));
        tvel[static_cast<size_t>(i)] = TraceScalar::input(slot_tvel, static_cast<uint32_t>(i));
        atau[static_cast<size_t>(i)] = TraceScalar::input(slot_atau, static_cast<uint32_t>(i));
    }
    const Vec3<TraceScalar> gravity(
        TraceScalar::input(slot_grav, 0u),
        TraceScalar::input(slot_grav, 1u),
        TraceScalar::input(slot_grav, 2u));
    const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);

    for (int32_t art = a0; art < a1; ++art) {
        const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
        const int32_t nb = j_end - j_start;
        if (nb <= 0) continue;

        const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
        const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
        const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];

        int32_t body_offset = 0, body_span = 0;
        compute_art_body_span(m, art, body_offset, body_span);

        TraceScalar* q_art = q.data() + (q_start - q0_w);
        TraceScalar* qd_art = qd.data() + (dof_start - d0_w);
        const TraceScalar* tpos_art = tpos.data() + (dof_start - d0_w);
        const TraceScalar* tvel_art = tvel.data() + (dof_start - d0_w);
        const TraceScalar* atau_art = atau.data() + (dof_start - d0_w);

        std::vector<TraceScalar> qd_work(qd_art, qd_art + art_nd);
        prescale_art_velocities_traced(m, opt, art, dyn, dt_s, qd_work.data());

        std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(body_span));
        std::vector<Vec3<TraceScalar>> body_com(static_cast<size_t>(body_span));
        std::vector<SpatialVec<TraceScalar>> joint_s(static_cast<size_t>(art_nd));
        std::vector<SpatialVec<TraceScalar>> body_v(static_cast<size_t>(body_span));
        std::vector<SpatialVec<TraceScalar>> body_a(static_cast<size_t>(body_span));
        std::vector<SpatialVec<TraceScalar>> body_bias(static_cast<size_t>(body_span));
        std::vector<SpatialVec<TraceScalar>> body_ft(static_cast<size_t>(body_span));
        std::vector<CompositeInertia<TraceScalar>> body_is(static_cast<size_t>(body_span));
        std::vector<CompositeInertia<TraceScalar>> body_ic(static_cast<size_t>(body_span));
        std::vector<TraceScalar> tau(static_cast<size_t>(art_nd));
        std::vector<TraceScalar> drive_k(static_cast<size_t>(art_nd));
        std::vector<TraceScalar> H(static_cast<size_t>(art_nd * art_nd));
        std::vector<TraceScalar> L(static_cast<size_t>(art_nd * art_nd));
        std::vector<TraceScalar> scale(static_cast<size_t>(art_nd));
        std::vector<TraceScalar> v_hat(static_cast<size_t>(art_nd));
        std::vector<TraceScalar> v_out(static_cast<size_t>(art_nd));
        std::vector<TraceScalar> cable_blocks(m.has_cable_joints ? static_cast<size_t>(nb * 36) : 0u);

        const Vec3<TraceScalar> origin = forward_kinematics_art<TraceScalar>(
            m, art, q_art, body_q.data(), body_com.data(), q_start, body_offset);

        inverse_dynamics_art_traced(
            m, art, q_art, qd_work.data(), gravity, dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_v.data(), body_a.data(), body_bias.data(), body_is.data(),
            dyn, q_start, dof_start, body_offset);

        compute_tau_art_traced(
            m, opt, art, q_art, qd_work.data(), tpos_art, tvel_art, atau_art, dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_bias.data(), body_ft.data(), tau.data(), drive_k.data(),
            m.has_cable_joints ? cable_blocks.data() : nullptr,
            dyn, q_start, dof_start, body_offset, j_start);

        mass_matrix_art<TraceScalar>(
            m, art, joint_s.data(), body_is.data(), drive_k.data(),
            body_ic.data(), H.data(),
            m.has_cable_joints ? cable_blocks.data() : nullptr,
            dof_start, body_offset, j_start);

        const bool use_rev = cfg.use_reverse_cholesky && (j_end > j_start + 1);
        const std::vector<int32_t> dof_parent = build_art_dof_parent(m, art);
        if (art_nd > 0) {
            const TraceScalar rel_load =
                ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));
            if (use_rev) {
                equilibrated_reverse_cholesky<TraceScalar>(
                    H.data(), L.data(), scale.data(), dof_parent, art_nd, rel_load);
                const bool is_kin = static_cast<size_t>(art) < m.art_is_kinematic.size() &&
                                    m.art_is_kinematic[static_cast<size_t>(art)] != 0;
                if (is_kin) {
                    for (int32_t d = 0; d < art_nd; ++d) tau[static_cast<size_t>(d)] = ops::zero<TraceScalar>();
                } else {
                    reverse_cholesky_solve_in_place<TraceScalar>(L.data(), dof_parent, tau.data(), art_nd);
                }
                for (int32_t d = 0; d < art_nd; ++d) {
                    v_hat[static_cast<size_t>(d)] = qd_work[static_cast<size_t>(d)] + tau[static_cast<size_t>(d)] * dt_s;
                }
                for (int32_t j = j_start; j < j_end; ++j) {
                    if (!m.joint_is_prescribed(j)) continue;
                    for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                         d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                        v_hat[static_cast<size_t>(d - dof_start)] = qd_work[static_cast<size_t>(d - dof_start)];
                    }
                }
            } else {
                equilibrated_cholesky<TraceScalar>(H.data(), L.data(), scale.data(), art_nd, rel_load);
                if (dyn.body_inertia != nullptr) {
                    const bool is_kin = static_cast<size_t>(art) < m.art_is_kinematic.size() &&
                                        m.art_is_kinematic[static_cast<size_t>(art)] != 0;
                    if (is_kin) {
                        for (int32_t d = 0; d < art_nd; ++d) tau[static_cast<size_t>(d)] = ops::zero<TraceScalar>();
                    } else {
                        cholesky_solve_in_place<TraceScalar>(L.data(), tau.data(), art_nd);
                    }
                    for (int32_t d = 0; d < art_nd; ++d) {
                        v_hat[static_cast<size_t>(d)] = qd_work[static_cast<size_t>(d)] + tau[static_cast<size_t>(d)] * dt_s;
                    }
                    for (int32_t j = j_start; j < j_end; ++j) {
                        if (!m.joint_is_prescribed(j)) continue;
                        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                            v_hat[static_cast<size_t>(d - dof_start)] = qd_work[static_cast<size_t>(d - dof_start)];
                        }
                    }
                    apply_free_gyro_traced(
                        m, art, L.data(), /*is_reverse_cholesky=*/false,
                        body_q.data(), qd_work.data(), v_hat.data(), dt_s, dyn, dof_start, body_offset);
                } else {
                    predictor_art<TraceScalar>(
                        m, art, L.data(), body_q.data(), qd_work.data(), tau.data(), v_hat.data(), dt_s,
                        dof_start, body_offset);
                }
            }
        }

        solve_art_joint_constraints_traced(
            m, opt, art, q_art, tpos_art, tvel_art, L.data(), dof_parent, use_rev,
            cfg.loop_rolled_pgs, dyn, v_hat.data(), dt_s, v_out.data());

        integrate_art<TraceScalar>(
            m, opt, art, v_out.data(), v_out.data(), dt_s,
            body_q.data(), body_com.data(), origin, joint_s.data(),
            q_art, qd_art, nullptr, q_start, dof_start, body_offset);
    }

    for (int32_t i = 0; i < nq; ++i) tape.record_output(out_q, static_cast<uint32_t>(i), q[static_cast<size_t>(i)].id);
    for (int32_t i = 0; i < nd; ++i) tape.record_output(out_qd, static_cast<uint32_t>(i), qd[static_cast<size_t>(i)].id);
    tape.compact_dce();
    return tape;
}

TraceTape trace_world_dynamics(
    const ModelData& m, const Options& opt, int32_t world, const BakeConfig& cfg
) {
    TraceTape tape;
    if (world < 0 || world >= m.world_count) return tape;
    const int32_t a0 = m.world_art_start[static_cast<size_t>(world)];
    const int32_t a1 = m.world_art_start[static_cast<size_t>(world + 1)];
    const int32_t b0_w = m.world_body_start[static_cast<size_t>(world)];
    const int32_t b1_w = m.world_body_start[static_cast<size_t>(world + 1)];
    const int32_t q0_w = m.world_coord_start[static_cast<size_t>(world)];
    const int32_t q1_w = m.world_coord_start[static_cast<size_t>(world + 1)];
    const int32_t d0_w = m.world_dof_start[static_cast<size_t>(world)];
    const int32_t d1_w = m.world_dof_start[static_cast<size_t>(world + 1)];
    const int32_t nb_w = b1_w - b0_w;
    const int32_t nq = q1_w - q0_w;
    const int32_t nd = d1_w - d0_w;

    uint32_t total_lnz = 0;
    for (int32_t art = a0; art < a1; ++art) {
        const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];
        const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
        const bool use_rev = cfg.use_reverse_cholesky && (j_end > j_start + 1);
        if (use_rev) {
            const auto dp = build_art_dof_parent(m, art);
            for (int32_t d = 0; d < art_nd; ++d) {
                ++total_lnz;
                for (int32_t p = dp[static_cast<size_t>(d)]; p >= 0; p = dp[static_cast<size_t>(p)]) ++total_lnz;
            }
        } else {
            total_lnz += static_cast<uint32_t>(art_nd * (art_nd + 1) / 2);
        }
    }

    TraceTape::Scope scope(tape);
    const uint32_t slot_q    = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t slot_qd   = tape.add_input_slot("qd", static_cast<uint32_t>(nd));
    const uint32_t slot_tpos = tape.add_input_slot("target_pos", static_cast<uint32_t>(nd));
    const uint32_t slot_tvel = tape.add_input_slot("target_vel", static_cast<uint32_t>(nd));
    const uint32_t slot_atau = tape.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
    const uint32_t slot_grav = tape.add_input_slot("gravity", 3u);
    const uint32_t slot_dt   = tape.add_input_slot("dt", 1u);

    DynamicSlotStorage dyn_storage;
    const DynamicParamInputs dyn = dyn_storage.bind(tape, cfg.dynamic_mask, nb_w, nd, b0_w, d0_w);

    const uint32_t out_pos  = tape.add_output_slot("body_pos", static_cast<uint32_t>(3 * nb_w));
    const uint32_t out_rot  = tape.add_output_slot("body_rot", static_cast<uint32_t>(4 * nb_w));
    const uint32_t out_lnz  = tape.add_output_slot("L_nz", total_lnz);
    const uint32_t out_vhat = tape.add_output_slot("v_hat", static_cast<uint32_t>(nd));

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    std::vector<TraceScalar> qd(static_cast<size_t>(nd));
    std::vector<TraceScalar> tpos(static_cast<size_t>(nd));
    std::vector<TraceScalar> tvel(static_cast<size_t>(nd));
    std::vector<TraceScalar> atau(static_cast<size_t>(nd));
    for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)]   = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
        tpos[static_cast<size_t>(i)] = TraceScalar::input(slot_tpos, static_cast<uint32_t>(i));
        tvel[static_cast<size_t>(i)] = TraceScalar::input(slot_tvel, static_cast<uint32_t>(i));
        atau[static_cast<size_t>(i)] = TraceScalar::input(slot_atau, static_cast<uint32_t>(i));
    }
    const Vec3<TraceScalar> gravity(
        TraceScalar::input(slot_grav, 0u),
        TraceScalar::input(slot_grav, 1u),
        TraceScalar::input(slot_grav, 2u));
    const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);

    uint32_t lnz_cursor = 0;
    for (int32_t art = a0; art < a1; ++art) {
        const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
        const int32_t nb = j_end - j_start;
        if (nb <= 0) continue;

        const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
        const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
        const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];
        int32_t body_offset = 0, body_span = 0;
        compute_art_body_span(m, art, body_offset, body_span);

        const TraceScalar* q_art = q.data() + (q_start - q0_w);
        const TraceScalar* qd_art = qd.data() + (dof_start - d0_w);
        const TraceScalar* tpos_art = tpos.data() + (dof_start - d0_w);
        const TraceScalar* tvel_art = tvel.data() + (dof_start - d0_w);
        const TraceScalar* atau_art = atau.data() + (dof_start - d0_w);

        std::vector<TraceScalar> qd_work(qd_art, qd_art + art_nd);
        prescale_art_velocities_traced(m, opt, art, dyn, dt_s, qd_work.data());

        std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(body_span));
        std::vector<Vec3<TraceScalar>> body_com(static_cast<size_t>(body_span));
        std::vector<SpatialVec<TraceScalar>> joint_s(static_cast<size_t>(art_nd));
        std::vector<SpatialVec<TraceScalar>> body_v(static_cast<size_t>(body_span));
        std::vector<SpatialVec<TraceScalar>> body_a(static_cast<size_t>(body_span));
        std::vector<SpatialVec<TraceScalar>> body_bias(static_cast<size_t>(body_span));
        std::vector<SpatialVec<TraceScalar>> body_ft(static_cast<size_t>(body_span));
        std::vector<CompositeInertia<TraceScalar>> body_is(static_cast<size_t>(body_span));
        std::vector<CompositeInertia<TraceScalar>> body_ic(static_cast<size_t>(body_span));
        std::vector<TraceScalar> tau(static_cast<size_t>(art_nd));
        std::vector<TraceScalar> drive_k(static_cast<size_t>(art_nd));
        std::vector<TraceScalar> H(static_cast<size_t>(art_nd * art_nd));
        std::vector<TraceScalar> L(static_cast<size_t>(art_nd * art_nd));
        std::vector<TraceScalar> scale(static_cast<size_t>(art_nd));
        std::vector<TraceScalar> v_hat(static_cast<size_t>(art_nd));
        std::vector<TraceScalar> cable_blocks(m.has_cable_joints ? static_cast<size_t>(nb * 36) : 0u);

        const Vec3<TraceScalar> origin = forward_kinematics_art<TraceScalar>(
            m, art, q_art, body_q.data(), body_com.data(), q_start, body_offset);

        inverse_dynamics_art_traced(
            m, art, q_art, qd_work.data(), gravity, dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_v.data(), body_a.data(), body_bias.data(), body_is.data(),
            dyn, q_start, dof_start, body_offset);

        compute_tau_art_traced(
            m, opt, art, q_art, qd_work.data(), tpos_art, tvel_art, atau_art, dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_bias.data(), body_ft.data(), tau.data(), drive_k.data(),
            m.has_cable_joints ? cable_blocks.data() : nullptr,
            dyn, q_start, dof_start, body_offset, j_start);

        mass_matrix_art<TraceScalar>(
            m, art, joint_s.data(), body_is.data(), drive_k.data(),
            body_ic.data(), H.data(),
            m.has_cable_joints ? cable_blocks.data() : nullptr,
            dof_start, body_offset, j_start);

        const bool use_rev = cfg.use_reverse_cholesky && (j_end > j_start + 1);
        const std::vector<int32_t> dof_parent = build_art_dof_parent(m, art);
        if (art_nd > 0) {
            const TraceScalar rel_load =
                ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));
            if (use_rev) {
                equilibrated_reverse_cholesky<TraceScalar>(
                    H.data(), L.data(), scale.data(), dof_parent, art_nd, rel_load);
                const bool is_kin = static_cast<size_t>(art) < m.art_is_kinematic.size() &&
                                    m.art_is_kinematic[static_cast<size_t>(art)] != 0;
                if (is_kin) {
                    for (int32_t d = 0; d < art_nd; ++d) tau[static_cast<size_t>(d)] = ops::zero<TraceScalar>();
                } else {
                    reverse_cholesky_solve_in_place<TraceScalar>(L.data(), dof_parent, tau.data(), art_nd);
                }
                for (int32_t d = 0; d < art_nd; ++d) {
                    v_hat[static_cast<size_t>(d)] = qd_work[static_cast<size_t>(d)] + tau[static_cast<size_t>(d)] * dt_s;
                }
                for (int32_t j = j_start; j < j_end; ++j) {
                    if (!m.joint_is_prescribed(j)) continue;
                    for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                         d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                        v_hat[static_cast<size_t>(d - dof_start)] = qd_work[static_cast<size_t>(d - dof_start)];
                    }
                }
            } else {
                equilibrated_cholesky<TraceScalar>(H.data(), L.data(), scale.data(), art_nd, rel_load);
                if (dyn.body_inertia != nullptr) {
                    const bool is_kin = static_cast<size_t>(art) < m.art_is_kinematic.size() &&
                                        m.art_is_kinematic[static_cast<size_t>(art)] != 0;
                    if (is_kin) {
                        for (int32_t d = 0; d < art_nd; ++d) tau[static_cast<size_t>(d)] = ops::zero<TraceScalar>();
                    } else {
                        cholesky_solve_in_place<TraceScalar>(L.data(), tau.data(), art_nd);
                    }
                    for (int32_t d = 0; d < art_nd; ++d) {
                        v_hat[static_cast<size_t>(d)] = qd_work[static_cast<size_t>(d)] + tau[static_cast<size_t>(d)] * dt_s;
                    }
                    for (int32_t j = j_start; j < j_end; ++j) {
                        if (!m.joint_is_prescribed(j)) continue;
                        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                            v_hat[static_cast<size_t>(d - dof_start)] = qd_work[static_cast<size_t>(d - dof_start)];
                        }
                    }
                    apply_free_gyro_traced(
                        m, art, L.data(), /*is_reverse_cholesky=*/false,
                        body_q.data(), qd_work.data(), v_hat.data(), dt_s, dyn, dof_start, body_offset);
                } else {
                    predictor_art<TraceScalar>(
                        m, art, L.data(), body_q.data(), qd_work.data(), tau.data(), v_hat.data(), dt_s,
                        dof_start, body_offset);
                }
            }
        }

        for (int32_t lj = 0; lj < nb; ++lj) {
            const int32_t child = m.joint_child[static_cast<size_t>(j_start + lj)];
            const int32_t lb = child - b0_w;
            const auto& bq = body_q[static_cast<size_t>(child - body_offset)];
            tape.record_output(out_pos, static_cast<uint32_t>(3 * lb + 0), bq.pos.x.id);
            tape.record_output(out_pos, static_cast<uint32_t>(3 * lb + 1), bq.pos.y.id);
            tape.record_output(out_pos, static_cast<uint32_t>(3 * lb + 2), bq.pos.z.id);
            tape.record_output(out_rot, static_cast<uint32_t>(4 * lb + 0), bq.rot.x.id);
            tape.record_output(out_rot, static_cast<uint32_t>(4 * lb + 1), bq.rot.y.id);
            tape.record_output(out_rot, static_cast<uint32_t>(4 * lb + 2), bq.rot.z.id);
            tape.record_output(out_rot, static_cast<uint32_t>(4 * lb + 3), bq.rot.w.id);
        }
        if (use_rev) {
            for (int32_t d = 0; d < art_nd; ++d) {
                tape.record_output(out_lnz, lnz_cursor++, L[static_cast<size_t>(d * art_nd + d)].id);
                for (int32_t p = dof_parent[static_cast<size_t>(d)]; p >= 0; p = dof_parent[static_cast<size_t>(p)]) {
                    tape.record_output(out_lnz, lnz_cursor++, L[static_cast<size_t>(d * art_nd + p)].id);
                }
            }
        } else {
            for (int32_t r = 0; r < art_nd; ++r) {
                for (int32_t c = 0; c <= r; ++c) {
                    tape.record_output(out_lnz, lnz_cursor++, L[static_cast<size_t>(r * art_nd + c)].id);
                }
            }
        }
        for (int32_t d = 0; d < art_nd; ++d) {
            tape.record_output(out_vhat, static_cast<uint32_t>(dof_start - d0_w + d), v_hat[static_cast<size_t>(d)].id);
        }
    }

    tape.compact_dce();
    return tape;
}

SolverDynamicsTraceResult trace_world_solver_dynamics(
    const ModelData& m, const Options& opt, int32_t world, const BakeConfig& cfg
) {
    SolverDynamicsTraceResult res;
    if (world < 0 || world >= m.world_count ||
        cfg.dynamic_mask != BAKE_DYNAMIC_NONE ||
        m.has_cable_joints) {
        return res;
    }

    const int32_t a0 = m.world_art_start[static_cast<size_t>(world)];
    const int32_t a1 = m.world_art_start[static_cast<size_t>(world + 1)];
    const int32_t b0_w = m.world_body_start[static_cast<size_t>(world)];
    const int32_t b1_w = m.world_body_start[static_cast<size_t>(world + 1)];
    const int32_t q0_w = m.world_coord_start[static_cast<size_t>(world)];
    const int32_t q1_w = m.world_coord_start[static_cast<size_t>(world + 1)];
    const int32_t d0_w = m.world_dof_start[static_cast<size_t>(world)];
    const int32_t d1_w = m.world_dof_start[static_cast<size_t>(world + 1)];
    const int32_t na_w = a1 - a0;
    const int32_t nb_w = b1_w - b0_w;
    const int32_t nq = q1_w - q0_w;
    const int32_t nd = d1_w - d0_w;

    res.layout.coords_per_world = nq;
    res.layout.dofs_per_world = nd;
    res.layout.bodies_per_world = nb_w;
    res.layout.arts_per_world = na_w;
    res.layout.schedule_live_range = cfg.schedule_live_range;
    res.layout.enable_sincos_fusion = true;

    // Precompute exact bL scatter offsets matching SteelMetalSolver (`H = L^T L` reverse Cholesky).
    int32_t l_offset = 0;
    std::vector<std::vector<int32_t>> art_dof_parents(static_cast<size_t>(na_w));
    for (int32_t art = a0; art < a1; ++art) {
        const int32_t la = art - a0;
        const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];
        art_dof_parents[static_cast<size_t>(la)] = build_art_dof_parent(m, art);
        const auto& dp = art_dof_parents[static_cast<size_t>(la)];
        for (int32_t d = 0; d < art_nd; ++d) {
            res.layout.lnz_world_offsets.push_back(l_offset + d * art_nd + d);
            for (int32_t p = dp[static_cast<size_t>(d)]; p >= 0; p = dp[static_cast<size_t>(p)]) {
                res.layout.lnz_world_offsets.push_back(l_offset + d * art_nd + p);
            }
        }
        l_offset += art_nd * art_nd;
    }
    res.layout.l_floats_per_world = l_offset;
    const uint32_t total_lnz = static_cast<uint32_t>(res.layout.lnz_world_offsets.size());

    TraceTape& tape = res.tape;
    TraceTape::Scope scope(tape);

    const uint32_t slot_q    = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t slot_qd   = tape.add_input_slot("qd", static_cast<uint32_t>(nd));
    const uint32_t slot_tpos = tape.add_input_slot("target_pos", static_cast<uint32_t>(nd));
    const uint32_t slot_tvel = tape.add_input_slot("target_vel", static_cast<uint32_t>(nd));
    const uint32_t slot_atau = tape.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
    const uint32_t slot_grav = tape.add_input_slot("gravity", 3u);
    const uint32_t slot_dt   = tape.add_input_slot("dt", 1u);

    const uint32_t out_pos    = tape.add_output_slot("body_pos", static_cast<uint32_t>(3 * nb_w));
    const uint32_t out_rot    = tape.add_output_slot("body_rot", static_cast<uint32_t>(4 * nb_w));
    const uint32_t out_com    = tape.add_output_slot("body_com", static_cast<uint32_t>(3 * nb_w));
    const uint32_t out_origin = tape.add_output_slot("art_origin", static_cast<uint32_t>(3 * na_w));
    const uint32_t out_js     = tape.add_output_slot("joint_s", static_cast<uint32_t>(6 * nd));
    const uint32_t out_qdw    = tape.add_output_slot("qd_work", static_cast<uint32_t>(nd));
    const uint32_t out_lnz    = tape.add_output_slot("L_nz", total_lnz);
    const uint32_t out_vhat   = tape.add_output_slot("v_hat", static_cast<uint32_t>(nd));
    const uint32_t out_speed  = tape.add_output_slot("body_speed", static_cast<uint32_t>(nb_w));

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    std::vector<TraceScalar> qd(static_cast<size_t>(nd));
    std::vector<TraceScalar> tpos(static_cast<size_t>(nd));
    std::vector<TraceScalar> tvel(static_cast<size_t>(nd));
    std::vector<TraceScalar> atau(static_cast<size_t>(nd));
    for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)]   = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
        tpos[static_cast<size_t>(i)] = TraceScalar::input(slot_tpos, static_cast<uint32_t>(i));
        tvel[static_cast<size_t>(i)] = TraceScalar::input(slot_tvel, static_cast<uint32_t>(i));
        atau[static_cast<size_t>(i)] = TraceScalar::input(slot_atau, static_cast<uint32_t>(i));
    }
    const Vec3<TraceScalar> gravity(
        TraceScalar::input(slot_grav, 0u),
        TraceScalar::input(slot_grav, 1u),
        TraceScalar::input(slot_grav, 2u));
    const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);
    const DynamicParamInputs no_dyn{};

    uint32_t lnz_cursor = 0;
    for (int32_t art = a0; art < a1; ++art) {
        const int32_t la = art - a0;
        const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
        const int32_t nb = j_end - j_start;
        if (nb <= 0) continue;

        const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
        const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
        const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];
        int32_t body_offset = 0, body_span = 0;
        compute_art_body_span(m, art, body_offset, body_span);

        const TraceScalar* q_art = q.data() + (q_start - q0_w);
        const TraceScalar* qd_art = qd.data() + (dof_start - d0_w);
        const TraceScalar* tpos_art = tpos.data() + (dof_start - d0_w);
        const TraceScalar* tvel_art = tvel.data() + (dof_start - d0_w);
        const TraceScalar* atau_art = atau.data() + (dof_start - d0_w);

        std::vector<TraceScalar> qd_work(qd_art, qd_art + art_nd);
        prescale_art_velocities_traced(m, opt, art, no_dyn, dt_s, qd_work.data());

        std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(body_span));
        std::vector<Vec3<TraceScalar>> body_com(static_cast<size_t>(body_span));
        std::vector<SpatialVec<TraceScalar>> joint_s(static_cast<size_t>(art_nd));
        std::vector<SpatialVec<TraceScalar>> body_v(static_cast<size_t>(body_span));
        std::vector<SpatialVec<TraceScalar>> body_a(static_cast<size_t>(body_span));
        std::vector<SpatialVec<TraceScalar>> body_bias(static_cast<size_t>(body_span));
        std::vector<SpatialVec<TraceScalar>> body_ft(static_cast<size_t>(body_span));
        std::vector<CompositeInertia<TraceScalar>> body_is(static_cast<size_t>(body_span));
        std::vector<CompositeInertia<TraceScalar>> body_ic(static_cast<size_t>(body_span));
        std::vector<TraceScalar> tau(static_cast<size_t>(art_nd));
        std::vector<TraceScalar> drive_k(static_cast<size_t>(art_nd));
        std::vector<TraceScalar> H(static_cast<size_t>(art_nd * art_nd));
        std::vector<TraceScalar> L(static_cast<size_t>(art_nd * art_nd));
        std::vector<TraceScalar> scale(static_cast<size_t>(art_nd));
        std::vector<TraceScalar> v_hat(static_cast<size_t>(art_nd));

        const Vec3<TraceScalar> origin = forward_kinematics_art<TraceScalar>(
            m, art, q_art, body_q.data(), body_com.data(), q_start, body_offset);

        inverse_dynamics_art<TraceScalar>(
            m, art, q_art, qd_work.data(), nullptr, gravity, dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_v.data(), body_a.data(), body_bias.data(), body_is.data(),
            false, nullptr, q_start, dof_start, body_offset);

        compute_tau_art<TraceScalar>(
            m, opt, art, q_art, qd_work.data(), tpos_art, tvel_art, atau_art, dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_bias.data(), body_ft.data(), tau.data(), drive_k.data(),
            nullptr, nullptr, nullptr, nullptr,
            q_start, dof_start, body_offset, j_start);

        mass_matrix_art<TraceScalar>(
            m, art, joint_s.data(), body_is.data(), drive_k.data(),
            body_ic.data(), H.data(), nullptr,
            dof_start, body_offset, j_start);

        // SteelMetalSolver ALWAYS stores Featherstone reverse-tree Cholesky `H = L^T L` in `bL`.
        const auto& dp = art_dof_parents[static_cast<size_t>(la)];
        if (art_nd > 0) {
            const TraceScalar rel_load =
                ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));
            equilibrated_reverse_cholesky<TraceScalar>(
                H.data(), L.data(), scale.data(), dp, art_nd, rel_load);
            const bool is_kin = static_cast<size_t>(art) < m.art_is_kinematic.size() &&
                                m.art_is_kinematic[static_cast<size_t>(art)] != 0;
            if (is_kin) {
                for (int32_t d = 0; d < art_nd; ++d) tau[static_cast<size_t>(d)] = ops::zero<TraceScalar>();
            } else {
                reverse_cholesky_solve_in_place<TraceScalar>(L.data(), dp, tau.data(), art_nd);
            }
            for (int32_t d = 0; d < art_nd; ++d) {
                v_hat[static_cast<size_t>(d)] = qd_work[static_cast<size_t>(d)] + tau[static_cast<size_t>(d)] * dt_s;
            }
            for (int32_t j = j_start; j < j_end; ++j) {
                if (!m.joint_is_prescribed(j)) continue;
                for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                     d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                    v_hat[static_cast<size_t>(d - dof_start)] = qd_work[static_cast<size_t>(d - dof_start)];
                }
            }
            apply_free_gyro_traced(
                m, art, L.data(), /*is_reverse_cholesky=*/true,
                body_q.data(), qd_work.data(), v_hat.data(), dt_s, no_dyn,
                dof_start, body_offset);
        }

        // Record outputs matching SteelMetalSolver buffers
        tape.record_output(out_origin, static_cast<uint32_t>(3 * la + 0), origin.x.id);
        tape.record_output(out_origin, static_cast<uint32_t>(3 * la + 1), origin.y.id);
        tape.record_output(out_origin, static_cast<uint32_t>(3 * la + 2), origin.z.id);

        for (int32_t lj = 0; lj < nb; ++lj) {
            const int32_t child = m.joint_child[static_cast<size_t>(j_start + lj)];
            const int32_t lb = child - b0_w;
            const int32_t ci = child - body_offset;
            const auto& bq = body_q[static_cast<size_t>(ci)];
            const auto& bc = body_com[static_cast<size_t>(ci)];
            const auto& bv = body_v[static_cast<size_t>(ci)];
            const Vec3<TraceScalar> com_local = bc - origin;
            const Vec3<TraceScalar> v_com = bv.lin + cross(bv.ang, com_local);
            const TraceScalar rad = ops::constant<TraceScalar>(
                static_cast<size_t>(child) < m.body_shape.size() ? m.body_shape[static_cast<size_t>(child)].patch_radius() : 0.0f);
            const TraceScalar spd = length(v_com) + length(bv.ang) * rad;

            tape.record_output(out_pos, static_cast<uint32_t>(3 * lb + 0), bq.pos.x.id);
            tape.record_output(out_pos, static_cast<uint32_t>(3 * lb + 1), bq.pos.y.id);
            tape.record_output(out_pos, static_cast<uint32_t>(3 * lb + 2), bq.pos.z.id);
            tape.record_output(out_rot, static_cast<uint32_t>(4 * lb + 0), bq.rot.x.id);
            tape.record_output(out_rot, static_cast<uint32_t>(4 * lb + 1), bq.rot.y.id);
            tape.record_output(out_rot, static_cast<uint32_t>(4 * lb + 2), bq.rot.z.id);
            tape.record_output(out_rot, static_cast<uint32_t>(4 * lb + 3), bq.rot.w.id);
            tape.record_output(out_com, static_cast<uint32_t>(3 * lb + 0), bc.x.id);
            tape.record_output(out_com, static_cast<uint32_t>(3 * lb + 1), bc.y.id);
            tape.record_output(out_com, static_cast<uint32_t>(3 * lb + 2), bc.z.id);
            tape.record_output(out_speed, static_cast<uint32_t>(lb), spd.id);
        }
        for (int32_t d = 0; d < art_nd; ++d) {
            const int32_t ld_w = dof_start - d0_w + d;
            const auto& js = joint_s[static_cast<size_t>(d)];
            tape.record_output(out_js, static_cast<uint32_t>(6 * ld_w + 0), js.lin.x.id);
            tape.record_output(out_js, static_cast<uint32_t>(6 * ld_w + 1), js.lin.y.id);
            tape.record_output(out_js, static_cast<uint32_t>(6 * ld_w + 2), js.lin.z.id);
            tape.record_output(out_js, static_cast<uint32_t>(6 * ld_w + 3), js.ang.x.id);
            tape.record_output(out_js, static_cast<uint32_t>(6 * ld_w + 4), js.ang.y.id);
            tape.record_output(out_js, static_cast<uint32_t>(6 * ld_w + 5), js.ang.z.id);
            tape.record_output(out_qdw, static_cast<uint32_t>(ld_w), qd_work[static_cast<size_t>(d)].id);
            tape.record_output(out_vhat, static_cast<uint32_t>(ld_w), v_hat[static_cast<size_t>(d)].id);
        }
        for (int32_t d = 0; d < art_nd; ++d) {
            tape.record_output(out_lnz, lnz_cursor++, L[static_cast<size_t>(d * art_nd + d)].id);
            for (int32_t p = dp[static_cast<size_t>(d)]; p >= 0; p = dp[static_cast<size_t>(p)]) {
                tape.record_output(out_lnz, lnz_cursor++, L[static_cast<size_t>(d * art_nd + p)].id);
            }
        }
    }

    tape.compact_dce();
    return res;
}

// ════════════════════════════════════════════════════════════════════════════
// Tier 3: Register-Aware 2-Stage Dynamics Fission
// ════════════════════════════════════════════════════════════════════════════

StagedDynamicsPlan trace_world_staged_dynamics(
    const ModelData& m, const Options& opt, int32_t world, const BakeConfig& cfg
) {
    StagedDynamicsPlan plan;
    if (world < 0 || world >= m.world_count ||
        cfg.dynamic_mask != BAKE_DYNAMIC_NONE ||
        m.has_cable_joints) {
        return plan;
    }

    const int32_t a0 = m.world_art_start[static_cast<size_t>(world)];
    const int32_t a1 = m.world_art_start[static_cast<size_t>(world + 1)];
    const int32_t b0_w = m.world_body_start[static_cast<size_t>(world)];
    const int32_t b1_w = m.world_body_start[static_cast<size_t>(world + 1)];
    const int32_t q0_w = m.world_coord_start[static_cast<size_t>(world)];
    const int32_t q1_w = m.world_coord_start[static_cast<size_t>(world + 1)];
    const int32_t d0_w = m.world_dof_start[static_cast<size_t>(world)];
    const int32_t d1_w = m.world_dof_start[static_cast<size_t>(world + 1)];
    const int32_t na_w = a1 - a0;
    const int32_t nb_w = b1_w - b0_w;
    const int32_t nq = q1_w - q0_w;
    const int32_t nd = d1_w - d0_w;

    plan.coords_per_world = nq;
    plan.dofs_per_world = nd;
    plan.bodies_per_world = nb_w;
    plan.used_reverse_cholesky = cfg.use_reverse_cholesky;

    // Count nonzeros of H (and L, identical sparsity) matching `trace_world_dynamics`
    // (`use_rev = cfg.use_reverse_cholesky && (j_end > j_start + 1)`).
    std::vector<std::vector<int32_t>> art_dp(static_cast<size_t>(na_w));
    int32_t total_nz = 0;
    for (int32_t art = a0; art < a1; ++art) {
        const int32_t la = art - a0;
        const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
        const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];
        const bool use_rev = cfg.use_reverse_cholesky && (j_end > j_start + 1);
        art_dp[static_cast<size_t>(la)] = build_art_dof_parent(m, art);
        if (use_rev) {
            for (int32_t d = 0; d < art_nd; ++d) {
                ++total_nz;
                for (int32_t p = art_dp[static_cast<size_t>(la)][static_cast<size_t>(d)]; p >= 0;
                     p = art_dp[static_cast<size_t>(la)][static_cast<size_t>(p)]) {
                    ++total_nz;
                }
            }
        } else {
            total_nz += art_nd * (art_nd + 1) / 2;
        }
    }
    plan.hnz_count = total_nz;
    plan.lnz_count = total_nz;

    // ── Stage 0: FK + RNEA + Tau + CRBA ──────────────────────────────────
    {
        TraceTape& t0 = plan.stage0_fk_rnea_crba;
        TraceTape::Scope scope(t0);
        const uint32_t slot_q    = t0.add_input_slot("q", static_cast<uint32_t>(nq));
        const uint32_t slot_qd   = t0.add_input_slot("qd", static_cast<uint32_t>(nd));
        const uint32_t slot_tpos = t0.add_input_slot("target_pos", static_cast<uint32_t>(nd));
        const uint32_t slot_tvel = t0.add_input_slot("target_vel", static_cast<uint32_t>(nd));
        const uint32_t slot_atau = t0.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
        const uint32_t slot_grav = t0.add_input_slot("gravity", 3u);
        const uint32_t slot_dt   = t0.add_input_slot("dt", 1u);

        const uint32_t out_pos = t0.add_output_slot("body_pos", static_cast<uint32_t>(3 * nb_w));
        const uint32_t out_rot = t0.add_output_slot("body_rot", static_cast<uint32_t>(4 * nb_w));
        const uint32_t out_hnz = t0.add_output_slot("H_nz", static_cast<uint32_t>(total_nz));
        const uint32_t out_tau = t0.add_output_slot("tau", static_cast<uint32_t>(nd));
        const uint32_t out_qdw = t0.add_output_slot("qd_work", static_cast<uint32_t>(nd));

        std::vector<TraceScalar> q(static_cast<size_t>(nq));
        std::vector<TraceScalar> qd(static_cast<size_t>(nd));
        std::vector<TraceScalar> tpos(static_cast<size_t>(nd));
        std::vector<TraceScalar> tvel(static_cast<size_t>(nd));
        std::vector<TraceScalar> atau(static_cast<size_t>(nd));
        for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
        for (int32_t i = 0; i < nd; ++i) {
            qd[static_cast<size_t>(i)]   = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
            tpos[static_cast<size_t>(i)] = TraceScalar::input(slot_tpos, static_cast<uint32_t>(i));
            tvel[static_cast<size_t>(i)] = TraceScalar::input(slot_tvel, static_cast<uint32_t>(i));
            atau[static_cast<size_t>(i)] = TraceScalar::input(slot_atau, static_cast<uint32_t>(i));
        }
        const Vec3<TraceScalar> gravity(
            TraceScalar::input(slot_grav, 0u),
            TraceScalar::input(slot_grav, 1u),
            TraceScalar::input(slot_grav, 2u));
        const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);
        const DynamicParamInputs no_dyn{};

        uint32_t h_cursor = 0;
        for (int32_t art = a0; art < a1; ++art) {
            const int32_t la = art - a0;
            const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
            const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
            const int32_t nb = j_end - j_start;
            if (nb <= 0) continue;

            const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
            const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
            const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];
            int32_t body_offset = 0, body_span = 0;
            compute_art_body_span(m, art, body_offset, body_span);

            const TraceScalar* q_art = q.data() + (q_start - q0_w);
            const TraceScalar* qd_art = qd.data() + (dof_start - d0_w);
            const TraceScalar* tpos_art = tpos.data() + (dof_start - d0_w);
            const TraceScalar* tvel_art = tvel.data() + (dof_start - d0_w);
            const TraceScalar* atau_art = atau.data() + (dof_start - d0_w);

            std::vector<TraceScalar> qd_work(qd_art, qd_art + art_nd);
            prescale_art_velocities_traced(m, opt, art, no_dyn, dt_s, qd_work.data());

            std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(body_span));
            std::vector<Vec3<TraceScalar>> body_com(static_cast<size_t>(body_span));
            std::vector<SpatialVec<TraceScalar>> joint_s(static_cast<size_t>(art_nd));
            std::vector<SpatialVec<TraceScalar>> body_v(static_cast<size_t>(body_span));
            std::vector<SpatialVec<TraceScalar>> body_a(static_cast<size_t>(body_span));
            std::vector<SpatialVec<TraceScalar>> body_bias(static_cast<size_t>(body_span));
            std::vector<SpatialVec<TraceScalar>> body_ft(static_cast<size_t>(body_span));
            std::vector<CompositeInertia<TraceScalar>> body_is(static_cast<size_t>(body_span));
            std::vector<CompositeInertia<TraceScalar>> body_ic(static_cast<size_t>(body_span));
            std::vector<TraceScalar> tau(static_cast<size_t>(art_nd));
            std::vector<TraceScalar> drive_k(static_cast<size_t>(art_nd));
            std::vector<TraceScalar> H(static_cast<size_t>(art_nd * art_nd));

            const Vec3<TraceScalar> origin = forward_kinematics_art<TraceScalar>(
                m, art, q_art, body_q.data(), body_com.data(), q_start, body_offset);
            inverse_dynamics_art<TraceScalar>(
                m, art, q_art, qd_work.data(), nullptr, gravity, dt_s,
                body_q.data(), body_com.data(), origin,
                joint_s.data(), body_v.data(), body_a.data(), body_bias.data(), body_is.data(),
                false, nullptr, q_start, dof_start, body_offset);
            compute_tau_art<TraceScalar>(
                m, opt, art, q_art, qd_work.data(), tpos_art, tvel_art, atau_art, dt_s,
                body_q.data(), body_com.data(), origin,
                joint_s.data(), body_bias.data(), body_ft.data(), tau.data(), drive_k.data(),
                nullptr, nullptr, nullptr, nullptr,
                q_start, dof_start, body_offset, j_start);
            mass_matrix_art<TraceScalar>(
                m, art, joint_s.data(), body_is.data(), drive_k.data(),
                body_ic.data(), H.data(), nullptr,
                dof_start, body_offset, j_start);

            for (int32_t lj = 0; lj < nb; ++lj) {
                const int32_t child = m.joint_child[static_cast<size_t>(j_start + lj)];
                const int32_t lb = child - b0_w;
                const auto& bq = body_q[static_cast<size_t>(child - body_offset)];
                t0.record_output(out_pos, static_cast<uint32_t>(3 * lb + 0), bq.pos.x.id);
                t0.record_output(out_pos, static_cast<uint32_t>(3 * lb + 1), bq.pos.y.id);
                t0.record_output(out_pos, static_cast<uint32_t>(3 * lb + 2), bq.pos.z.id);
                t0.record_output(out_rot, static_cast<uint32_t>(4 * lb + 0), bq.rot.x.id);
                t0.record_output(out_rot, static_cast<uint32_t>(4 * lb + 1), bq.rot.y.id);
                t0.record_output(out_rot, static_cast<uint32_t>(4 * lb + 2), bq.rot.z.id);
                t0.record_output(out_rot, static_cast<uint32_t>(4 * lb + 3), bq.rot.w.id);
            }
            const bool use_rev = cfg.use_reverse_cholesky && (j_end > j_start + 1);
            if (use_rev) {
                const auto& dp = art_dp[static_cast<size_t>(la)];
                for (int32_t d = 0; d < art_nd; ++d) {
                    t0.record_output(out_hnz, h_cursor++, H[static_cast<size_t>(d * art_nd + d)].id);
                    for (int32_t p = dp[static_cast<size_t>(d)]; p >= 0; p = dp[static_cast<size_t>(p)]) {
                        t0.record_output(out_hnz, h_cursor++, H[static_cast<size_t>(d * art_nd + p)].id);
                    }
                }
            } else {
                for (int32_t r = 0; r < art_nd; ++r) {
                    for (int32_t c = 0; c <= r; ++c) {
                        t0.record_output(out_hnz, h_cursor++, H[static_cast<size_t>(r * art_nd + c)].id);
                    }
                }
            }
            for (int32_t d = 0; d < art_nd; ++d) {
                const uint32_t dw = static_cast<uint32_t>(dof_start - d0_w + d);
                t0.record_output(out_tau, dw, tau[static_cast<size_t>(d)].id);
                t0.record_output(out_qdw, dw, qd_work[static_cast<size_t>(d)].id);
            }
        }
        t0.compact_dce();
    }

    // ── Stage 1: Equilibrated Reverse-Tree Cholesky + Predictor ──────────
    {
        TraceTape& t1 = plan.stage1_factor_predict;
        TraceTape::Scope scope(t1);
        const uint32_t slot_hnz = t1.add_input_slot("H_nz", static_cast<uint32_t>(total_nz));
        const uint32_t slot_tau = t1.add_input_slot("tau", static_cast<uint32_t>(nd));
        const uint32_t slot_qdw = t1.add_input_slot("qd_work", static_cast<uint32_t>(nd));
        const uint32_t slot_dt  = t1.add_input_slot("dt", 1u);

        const uint32_t out_lnz  = t1.add_output_slot("L_nz", static_cast<uint32_t>(total_nz));
        const uint32_t out_vhat = t1.add_output_slot("v_hat", static_cast<uint32_t>(nd));

        const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);
        const TraceScalar rel_load =
            ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));

        uint32_t h_cursor = 0;
        uint32_t l_cursor = 0;
        for (int32_t art = a0; art < a1; ++art) {
            const int32_t la = art - a0;
            const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
            const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
            const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
            const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];
            if (art_nd <= 0) continue;

            std::vector<TraceScalar> H(static_cast<size_t>(art_nd * art_nd), ops::zero<TraceScalar>());
            std::vector<TraceScalar> L(static_cast<size_t>(art_nd * art_nd), ops::zero<TraceScalar>());
            std::vector<TraceScalar> scale(static_cast<size_t>(art_nd));
            std::vector<TraceScalar> tau(static_cast<size_t>(art_nd));
            std::vector<TraceScalar> qdw(static_cast<size_t>(art_nd));
            std::vector<TraceScalar> v_hat(static_cast<size_t>(art_nd));

            const auto& dp = art_dp[static_cast<size_t>(la)];
            const bool use_rev = cfg.use_reverse_cholesky && (j_end > j_start + 1);
            if (use_rev) {
                for (int32_t d = 0; d < art_nd; ++d) {
                    H[static_cast<size_t>(d * art_nd + d)] = TraceScalar::input(slot_hnz, h_cursor++);
                    for (int32_t p = dp[static_cast<size_t>(d)]; p >= 0; p = dp[static_cast<size_t>(p)]) {
                        const TraceScalar v = TraceScalar::input(slot_hnz, h_cursor++);
                        H[static_cast<size_t>(d * art_nd + p)] = v;
                        H[static_cast<size_t>(p * art_nd + d)] = v;
                    }
                }
            } else {
                for (int32_t r = 0; r < art_nd; ++r) {
                    for (int32_t c = 0; c <= r; ++c) {
                        const TraceScalar v = TraceScalar::input(slot_hnz, h_cursor++);
                        H[static_cast<size_t>(r * art_nd + c)] = v;
                        H[static_cast<size_t>(c * art_nd + r)] = v;
                    }
                }
            }
            for (int32_t d = 0; d < art_nd; ++d) {
                const uint32_t dw = static_cast<uint32_t>(dof_start - d0_w + d);
                tau[static_cast<size_t>(d)] = TraceScalar::input(slot_tau, dw);
                qdw[static_cast<size_t>(d)] = TraceScalar::input(slot_qdw, dw);
            }

            const bool is_kin = static_cast<size_t>(art) < m.art_is_kinematic.size() &&
                                m.art_is_kinematic[static_cast<size_t>(art)] != 0;
            if (use_rev) {
                equilibrated_reverse_cholesky<TraceScalar>(
                    H.data(), L.data(), scale.data(), dp, art_nd, rel_load);
                if (is_kin) {
                    for (int32_t d = 0; d < art_nd; ++d) tau[static_cast<size_t>(d)] = ops::zero<TraceScalar>();
                } else {
                    reverse_cholesky_solve_in_place<TraceScalar>(L.data(), dp, tau.data(), art_nd);
                }
            } else {
                equilibrated_cholesky<TraceScalar>(H.data(), L.data(), scale.data(), art_nd, rel_load);
                if (is_kin) {
                    for (int32_t d = 0; d < art_nd; ++d) tau[static_cast<size_t>(d)] = ops::zero<TraceScalar>();
                } else {
                    cholesky_solve_in_place<TraceScalar>(L.data(), tau.data(), art_nd);
                }
            }

            for (int32_t d = 0; d < art_nd; ++d) {
                v_hat[static_cast<size_t>(d)] = qdw[static_cast<size_t>(d)] + tau[static_cast<size_t>(d)] * dt_s;
            }
            for (int32_t j = j_start; j < j_end; ++j) {
                if (!m.joint_is_prescribed(j)) continue;
                for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                     d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                    v_hat[static_cast<size_t>(d - dof_start)] = qdw[static_cast<size_t>(d - dof_start)];
                }
            }
            apply_free_gyro_staged_traced(
                m, art, H.data(), L.data(), use_rev, qdw.data(), v_hat.data(), dt_s);

            if (use_rev) {
                for (int32_t d = 0; d < art_nd; ++d) {
                    t1.record_output(out_lnz, l_cursor++, L[static_cast<size_t>(d * art_nd + d)].id);
                    for (int32_t p = dp[static_cast<size_t>(d)]; p >= 0; p = dp[static_cast<size_t>(p)]) {
                        t1.record_output(out_lnz, l_cursor++, L[static_cast<size_t>(d * art_nd + p)].id);
                    }
                }
            } else {
                for (int32_t r = 0; r < art_nd; ++r) {
                    for (int32_t c = 0; c <= r; ++c) {
                        t1.record_output(out_lnz, l_cursor++, L[static_cast<size_t>(r * art_nd + c)].id);
                    }
                }
            }
            for (int32_t d = 0; d < art_nd; ++d) {
                t1.record_output(out_vhat, static_cast<uint32_t>(dof_start - d0_w + d), v_hat[static_cast<size_t>(d)].id);
            }
        }
        t1.compact_dce();
    }

    return plan;
}

void StagedDynamicsPlan::evaluate(
    const float* q,
    const float* qd,
    const float* target_pos,
    const float* target_vel,
    const float* applied_tau,
    const float* gravity,
    float dt,
    float* out_body_pos,
    float* out_body_rot,
    float* out_lnz,
    float* out_vhat
) const {
    std::vector<float> hnz(static_cast<size_t>(std::max(1, hnz_count)), 0.0f);
    std::vector<float> tau(static_cast<size_t>(std::max(1, dofs_per_world)), 0.0f);
    std::vector<float> qdw(static_cast<size_t>(std::max(1, dofs_per_world)), 0.0f);
    float dt_arr[1] = {dt};

    const float* s0_in[7] = {q, qd, target_pos, target_vel, applied_tau, gravity, dt_arr};
    float* s0_out[5] = {out_body_pos, out_body_rot, hnz.data(), tau.data(), qdw.data()};
    stage0_fk_rnea_crba.evaluate(s0_in, s0_out);

    const float* s1_in[4] = {hnz.data(), tau.data(), qdw.data(), dt_arr};
    float* s1_out[2] = {out_lnz, out_vhat};
    stage1_factor_predict.evaluate(s1_in, s1_out);
}

BakedArticulationTape bake_articulation(
    const ModelData& m, const Options& opt, int32_t art
) {
    BakedArticulationTape baked;
    if (art < 0 || art >= m.articulation_count) {
        return baked;
    }
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    baked.morphology_hash = m.compute_morphology_hash(art);
    baked.options_hash = opt.compute_dynamics_options_hash();
    baked.art_dof_count = m.art_dof_count[static_cast<size_t>(art)];
    baked.art_coord_count = m.joint_q_start[static_cast<size_t>(j_end)] -
                            m.joint_q_start[static_cast<size_t>(j_start)];
    baked.art_joint_count = j_end - j_start;
    baked.fk_tape = trace_articulation_fk(m, art);
    baked.dynamics_tape = trace_articulation_free_dynamics(m, opt, art);
    return baked;
}

BakedArticulationTape bake_articulation(
    const ModelData& m, const Options& opt, int32_t art, float /*dt_hint*/
) {
    return bake_articulation(m, opt, art);
}

ArticulationKernelSet make_tape_backed_kernels(const BakedArticulationTape* baked) {
    ArticulationKernelSet ks;
    if (baked == nullptr) return ks;
    ks.user_ctx = const_cast<BakedArticulationTape*>(baked);
    ks.expected_morphology_hash = baked->morphology_hash;
    ks.expected_options_hash = baked->options_hash;
    if (!baked->fk_tape.outputs().empty()) {
        ks.fk = &tape_backed_fk_fn;
    }
    if (!baked->dynamics_tape.outputs().empty()) {
        ks.fused_prepare = &tape_backed_fused_prepare_fn;
    }
    return ks;
}

}  // namespace steel_ref
