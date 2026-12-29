// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/tools/metal_codegen.hpp"

#include "steel_ref/dynamics/dynamics_kernels.hpp"
#include "steel_ref/dynamics/integrate.hpp"
#include "steel_ref/dynamics/kinematics.hpp"
#include "steel_ref/math/algebra.hpp"
#include "steel_ref/math/spatial.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace steel_ref {

namespace {

inline bool op_is_bool(TraceOp op) noexcept {
    switch (op) {
        case TraceOp::CmpLt:
        case TraceOp::CmpLe:
        case TraceOp::CmpGt:
        case TraceOp::CmpGe:
        case TraceOp::CmpEq:
        case TraceOp::CmpNe:
        case TraceOp::And:
        case TraceOp::Or:
        case TraceOp::Not:
            return true;
        default:
            return false;
    }
}

std::string sanitize_ident(const std::string& s, const char* fallback) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty() || std::isdigit(static_cast<unsigned char>(out[0]))) {
        return std::string(fallback);
    }
    return out;
}

std::string format_f32_literal(double v) {
    if (!std::isfinite(v)) {
        if (std::isnan(v)) return "NAN";
        return v > 0.0 ? "INFINITY" : "-INFINITY";
    }
    constexpr double kFloatMax = static_cast<double>(std::numeric_limits<float>::max());
    if (v > kFloatMax) return "INFINITY";
    if (v < -kFloatMax) return "-INFINITY";
    const float fv = static_cast<float>(v);
    if (!std::isfinite(fv)) {
        return fv > 0.0f ? "INFINITY" : "-INFINITY";
    }
    if (fv == 0.0f) {
        return "0.0f";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9ef", static_cast<double>(fv));
    return std::string(buf);
}

const char* metal_math_fn(TraceOp op) noexcept {
    switch (op) {
        case TraceOp::Sqrt: return "sqrt";
        case TraceOp::Rsqrt: return "rsqrt";
        case TraceOp::Abs: return "fabs";
        case TraceOp::Sin: return "sin";
        case TraceOp::Cos: return "cos";
        case TraceOp::Atan2: return "atan2";
        case TraceOp::Exp: return "exp";
        case TraceOp::Expm1: return "steel_expm1";
        case TraceOp::Log: return "log";
        case TraceOp::Log1p: return "steel_log1p";
        case TraceOp::Pow: return "pow";
        case TraceOp::Floor: return "floor";
        case TraceOp::Ceil: return "ceil";
        default: return "";
    }
}

/// Diagonally equilibrated Featherstone reverse L^T L Cholesky factorization (`H = L^T L`,
/// `L` lower-triangular, eliminated `k = n-1` down to `0`) matching `Solver.metal` lines 1532-1575.
template <typename S>
void equilibrated_cholesky_ltl(const S* H, S* L, S* scale, int32_t n, S relative_load) {
    const S zero = ops::zero<S>();
    const S one = ops::one<S>();
    const S scale_floor = ops::constant<S>(1.0e-30);
    const S norm_floor = ops::constant<S>(1.0e-5);
    const S load = ops::max(relative_load, zero);

    std::vector<S> W(static_cast<size_t>(n * n), zero);
    for (int32_t jc = 0; jc < n; ++jc) {
        scale[jc] = ops::sqrt(ops::max(H[jc * n + jc], scale_floor));
    }
    for (int32_t r = 0; r < n; ++r) {
        const S inv_sr = one / scale[r];
        for (int32_t c = 0; c < r; ++c) {
            W[r * n + c] = H[r * n + c] * inv_sr / scale[c];
        }
        W[r * n + r] = one + load;
    }
    for (int32_t k = n - 1; k >= 0; --k) {
        const S root = ops::sqrt(ops::max(W[k * n + k], norm_floor));
        W[k * n + k] = root;
        const S inv_root = one / root;
        for (int32_t i = 0; i < k; ++i) {
            W[k * n + i] = W[k * n + i] * inv_root;
        }
        for (int32_t i = 0; i < k; ++i) {
            const S lki = W[k * n + i];
            if constexpr (is_traced_v<S>) {
                if (lki.id == TraceTape::active().zero_id()) continue;
            }
            for (int32_t j = 0; j <= i; ++j) {
                W[i * n + j] = W[i * n + j] - lki * W[k * n + j];
            }
        }
    }
    for (int32_t r = 0; r < n; ++r) {
        for (int32_t c = 0; c <= r; ++c) {
            L[r * n + c] = W[r * n + c] * scale[c];
        }
        for (int32_t c = r + 1; c < n; ++c) {
            L[r * n + c] = zero;
        }
    }
}

/// Solve `(L^T L) x = b` in place for an `n x n` lower-triangular reverse Cholesky factor `L`
/// (`Solver.metal` lines 1585-1597).
template <typename S>
void cholesky_solve_ltl_in_place(const S* L, S* x, int32_t n) {
    for (int32_t k = n - 1; k >= 0; --k) {
        x[k] = x[k] / L[k * n + k];
        for (int32_t i = 0; i < k; ++i) {
            const S lki = L[k * n + i];
            if constexpr (is_traced_v<S>) {
                if (lki.id == TraceTape::active().zero_id()) continue;
            }
            x[i] = x[i] - lki * x[k];
        }
    }
    for (int32_t k = 0; k < n; ++k) {
        S s = x[k];
        for (int32_t i = 0; i < k; ++i) {
            const S lki = L[k * n + i];
            if constexpr (is_traced_v<S>) {
                if (lki.id == TraceTape::active().zero_id()) continue;
            }
            s = s - lki * x[i];
        }
        x[k] = s / L[k * n + k];
    }
}

/// Unconstrained predictor for one articulation using Featherstone reverse `H = L^T L` factor.
template <typename S>
void predictor_art_ltl(
    const ModelData& m, int32_t art,
    const S* L_art, const Transform<S>* body_q,
    const S* qd_work, S* tau, S* v_hat, const S& dt,
    int32_t dof_offset, int32_t body_offset
) {
    const int32_t base = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t n = m.art_dof_count[static_cast<size_t>(art)];
    const bool is_kinematic = static_cast<size_t>(art) < m.art_is_kinematic.size() &&
                              m.art_is_kinematic[static_cast<size_t>(art)] != 0;
    if (is_kinematic) {
        const S zero = ops::zero<S>();
        for (int32_t d = 0; d < n; ++d) {
            tau[base + d - dof_offset] = zero;
        }
    } else if (n > 0) {
        cholesky_solve_ltl_in_place<S>(L_art, tau + (base - dof_offset), n);
    }

    for (int32_t d = 0; d < n; ++d) {
        const int32_t idx = base + d - dof_offset;
        v_hat[idx] = qd_work[idx] + tau[idx] * dt;
    }

    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    for (int32_t j = j_start; j < j_end; ++j) {
        if (!m.joint_is_prescribed(j)) continue;
        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            v_hat[d - dof_offset] = qd_work[d - dof_offset];
        }
    }

    if (!is_kinematic && m.art_root_is_free[static_cast<size_t>(art)] != 0 && j_end == j_start + 1) {
        const int32_t body = m.joint_child[static_cast<size_t>(j_start)];
        const Vec3f& principal_f = m.body_inertia[static_cast<size_t>(body)];
        if (principal_f.x != principal_f.y || principal_f.y != principal_f.z) {
            const int32_t d = m.joint_qd_start[static_cast<size_t>(j_start)] + 3 - dof_offset;
            const Vec3<S> omega(qd_work[d], qd_work[d + 1], qd_work[d + 2]);
            const Vec3<S> predicted(v_hat[d], v_hat[d + 1], v_hat[d + 2]);
            // Lower-right 3x3 block of H = L^T L matches `steel_free_angular_mass(L)` in Solver.metal.
            Mat3<S> angular_l;
            angular_l.m[0][0] = L_art[21];
            angular_l.m[1][0] = L_art[27];
            angular_l.m[1][1] = L_art[28];
            angular_l.m[2][0] = L_art[33];
            angular_l.m[2][1] = L_art[34];
            angular_l.m[2][2] = L_art[35];
            const Mat3<S> eff_world = angular_l.transpose() * angular_l;
            const Quat<S> frame =
                Quat<S>::from_concrete(m.joint_xp[static_cast<size_t>(j_start)].rot).inverse() *
                body_q[body - body_offset].rot;
            const Mat3<S> basis = frame.to_mat3();
            const Mat3<S> mass = basis.transpose() * eff_world * basis;
            const Vec3<S> result = frame.act(gyroscopic_velocity<S>(
                Vec3<S>::from_concrete(principal_f), mass,
                frame.act_inv(omega), frame.act_inv(predicted), dt));
            v_hat[d + 0] = result.x;
            v_hat[d + 1] = result.y;
            v_hat[d + 2] = result.z;
        }
    }
}

struct WorldSpan {
    int32_t art_start = 0;
    int32_t art_end = 0;
    int32_t body_start = 0;
    int32_t body_end = 0;
    int32_t joint_start = 0;
    int32_t joint_end = 0;
    int32_t q_start = 0;
    int32_t q_end = 0;
    int32_t dof_start = 0;
    int32_t dof_end = 0;
    int32_t l_stride = 0;
    std::vector<int32_t> art_l_local;
    bool valid = false;
};

WorldSpan compute_world_span(const ModelData& m, int32_t world) {
    WorldSpan s;
    if (world < 0 || world >= m.world_count) return s;
    const size_t w = static_cast<size_t>(world);
    if (w + 1 >= m.world_art_start.size() ||
        w + 1 >= m.world_body_start.size() ||
        w + 1 >= m.world_joint_start.size() ||
        w + 1 >= m.world_coord_start.size() ||
        w + 1 >= m.world_dof_start.size()) {
        return s;
    }
    s.art_start = m.world_art_start[w];
    s.art_end = m.world_art_start[w + 1];
    s.body_start = m.world_body_start[w];
    s.body_end = m.world_body_start[w + 1];
    s.joint_start = m.world_joint_start[w];
    s.joint_end = m.world_joint_start[w + 1];
    s.q_start = m.world_coord_start[w];
    s.q_end = m.world_coord_start[w + 1];
    s.dof_start = m.world_dof_start[w];
    s.dof_end = m.world_dof_start[w + 1];
    const int32_t na = s.art_end - s.art_start;
    s.art_l_local.resize(static_cast<size_t>(na), 0);
    int32_t off = 0;
    for (int32_t la = 0; la < na; ++la) {
        const int32_t nd = m.art_dof_count[static_cast<size_t>(s.art_start + la)];
        s.art_l_local[static_cast<size_t>(la)] = off;
        off += nd * nd;
    }
    s.l_stride = off;
    s.valid = true;
    return s;
}

void prescale_world_velocities(
    const ModelData& m,
    const Options& opt,
    const WorldSpan& span,
    std::vector<TraceScalar>& qd_work
) {
    if (m.speed_limited_arts.empty()) return;
    const TraceScalar one = ops::one<TraceScalar>();
    const int32_t na = span.art_end - span.art_start;
    const bool fused = opt.fuse_joint_velocity_limits &&
                       std::isfinite(opt.velocity_limit_activation_fraction) &&
                       m.closure_body_a.empty();
    auto eligible = [&](int32_t d) noexcept -> bool {
        const size_t dd = static_cast<size_t>(d);
        return !(fused &&
                 m.clamps_explicit_drive_effort[dd] == 0 &&
                 std::isfinite(m.effort_limit[dd]) &&
                 m.effort_limit[dd] > 0.0f &&
                 (m.target_ke[dd] > 0.0f || m.target_kd[dd] > 0.0f));
    };
    for (int32_t la = 0; la < na; ++la) {
        const int32_t art = span.art_start + la;
        if (std::find(m.speed_limited_arts.begin(), m.speed_limited_arts.end(), art) ==
            m.speed_limited_arts.end()) {
            continue;
        }
        const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
        TraceScalar ratio = one;
        for (int32_t j = j_start; j < j_end; ++j) {
            const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
            if (!joint_has_scalar_coords(type) || m.joint_is_prescribed(j)) continue;
            for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                 d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                if (!eligible(d)) continue;
                const float lim_f = m.velocity_limit[static_cast<size_t>(d)];
                if (!(lim_f > 0.0f && std::isfinite(lim_f))) continue;
                const TraceScalar lim = ops::constant<TraceScalar>(static_cast<double>(lim_f));
                const TraceScalar speed = ops::abs(qd_work[static_cast<size_t>(d - span.dof_start)]);
                const TraceScalar cand = ops::select(
                    ops::gt(speed, lim), lim / ops::max(speed, lim), one);
                ratio = ops::min(ratio, cand);
            }
        }
        for (int32_t j = j_start; j < j_end; ++j) {
            const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
            if (!joint_has_scalar_coords(type) || m.joint_is_prescribed(j)) continue;
            for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                 d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                if (!eligible(d)) continue;
                const size_t ld = static_cast<size_t>(d - span.dof_start);
                qd_work[ld] = qd_work[ld] * ratio;
            }
        }
    }
}

void emit_metal_ssa_body(
    std::ostringstream& os,
    const TraceTape& tape,
    const std::vector<std::string>& input_exprs,
    const std::string& indent,
    const std::vector<std::string>& out_exprs = {},
    uint32_t guarded_out_slot = UINT32_MAX,
    const char* guarded_out_cond = nullptr,
    const std::string& var_prefix = "",
    uint32_t guarded_out_slot2 = UINT32_MAX,
    const char* guarded_out_cond2 = nullptr,
    uint32_t skip_zero_const_out_slot = UINT32_MAX,
    const std::vector<std::vector<uint32_t>>* out_index_remap = nullptr,
    bool eager_output_stores = true,
    const std::vector<std::vector<uint32_t>>* in_index_remap = nullptr
) {
    const auto& nodes = tape.nodes();
    const auto& calls = tape.calls();
    const auto& loops = tape.loops();
    const auto& outputs = tape.outputs();

    // Live-range-minimizing topological order (Sethi-Ullman / root-clustered / urgency).
    const std::vector<uint32_t> order = compute_live_range_schedule(tape);

    auto vname = [&](uint32_t id) -> std::string {
        return var_prefix + "v" + std::to_string(id);
    };
    auto ref_scalar = [&](uint32_t id) -> std::string {
        const TraceNode& n = nodes[id];
        if (n.op == TraceOp::Const) return format_f32_literal(n.imm);
        if (op_is_bool(n.op)) return "(" + vname(id) + " ? 1.0f : 0.0f)";
        return vname(id);
    };
    auto ref_bool = [&](uint32_t id) -> std::string {
        const TraceNode& n = nodes[id];
        if (n.op == TraceOp::Const) return (n.imm != 0.0) ? "true" : "false";
        if (op_is_bool(n.op)) return vname(id);
        return "(" + vname(id) + " != 0.0f)";
    };

    // Deduplicate outputs by (slot, index), keeping the last-recorded write for each target.
    std::vector<size_t> final_outputs;
    {
        std::unordered_map<uint64_t, size_t> last_oi;
        last_oi.reserve(outputs.size());
        for (size_t oi = 0; oi < outputs.size(); ++oi) {
            const uint64_t key = (static_cast<uint64_t>(outputs[oi].slot) << 32) |
                                 static_cast<uint64_t>(outputs[oi].index);
            last_oi[key] = oi;
        }
        final_outputs.reserve(last_oi.size());
        for (size_t oi = 0; oi < outputs.size(); ++oi) {
            const uint64_t key = (static_cast<uint64_t>(outputs[oi].slot) << 32) |
                                 static_cast<uint64_t>(outputs[oi].index);
            if (last_oi[key] == oi) {
                final_outputs.push_back(oi);
            }
        }
    }

    // Index eager outputs per node so outputs are written immediately and release GPU registers!
    const bool has_out_exprs = !out_exprs.empty();
    const bool eager_outs = has_out_exprs && eager_output_stores;
    auto mapped_out_index = [&](uint32_t slot, uint32_t index) -> uint32_t {
        if (out_index_remap != nullptr && slot < out_index_remap->size() &&
            index < (*out_index_remap)[slot].size()) {
            return (*out_index_remap)[slot][index];
        }
        return index;
    };
    std::vector<std::vector<size_t>> eager_by_node;
    if (eager_outs) {
        eager_by_node.resize(nodes.size());
        for (size_t oi : final_outputs) {
            const auto& out = outputs[oi];
            if (out.slot < out_exprs.size() && !out_exprs[out.slot].empty() &&
                out.node_id < nodes.size() && nodes[out.node_id].op != TraceOp::Const) {
                eager_by_node[out.node_id].push_back(oi);
            }
        }
    }
    auto slot_guard_cond = [&](uint32_t slot) -> const char* {
        if (slot == guarded_out_slot && guarded_out_cond != nullptr) return guarded_out_cond;
        if (slot == guarded_out_slot2 && guarded_out_cond2 != nullptr) return guarded_out_cond2;
        return nullptr;
    };
    auto emit_eager = [&](uint32_t nid) {
        if (!eager_outs) return;
        for (size_t oi : eager_by_node[nid]) {
            const auto& out = outputs[oi];
            const uint32_t dst_idx = mapped_out_index(out.slot, out.index);
            if (const char* cond = slot_guard_cond(out.slot)) {
                os << indent << "if (" << cond << ") "
                   << out_exprs[out.slot] << "[" << dst_idx << "] = " << ref_scalar(nid) << ";\n";
            } else {
                os << indent << out_exprs[out.slot] << "[" << dst_idx << "] = "
                   << ref_scalar(nid) << ";\n";
            }
        }
    };

    // Hardware sincos fusion for paired Sin(u) / Cos(u), plus (Sqrt(u), Rsqrt(u)) fusion
    // so Cholesky pivots share a single sqrt instead of emitting a second rsqrt SFU call.
    std::unordered_map<uint32_t, uint32_t> sin_by_arg, cos_by_arg, sqrt_by_arg, rsqrt_by_arg;
    std::vector<uint32_t> sincos_partner(nodes.size(), UINT32_MAX);
    std::vector<uint32_t> sqrtrsqrt_partner(nodes.size(), UINT32_MAX);
    for (uint32_t id : order) {
        if (nodes[id].op == TraceOp::Sin) sin_by_arg[nodes[id].a] = id;
        if (nodes[id].op == TraceOp::Cos) cos_by_arg[nodes[id].a] = id;
        if (nodes[id].op == TraceOp::Sqrt) sqrt_by_arg[nodes[id].a] = id;
        if (nodes[id].op == TraceOp::Rsqrt) rsqrt_by_arg[nodes[id].a] = id;
    }
    for (const auto& [arg, sid] : sin_by_arg) {
        if (auto it = cos_by_arg.find(arg); it != cos_by_arg.end()) {
            sincos_partner[sid] = it->second;
            sincos_partner[it->second] = sid;
        }
    }
    for (const auto& [arg, sqid] : sqrt_by_arg) {
        if (auto it = rsqrt_by_arg.find(arg); it != rsqrt_by_arg.end()) {
            sqrtrsqrt_partner[sqid] = it->second;
            sqrtrsqrt_partner[it->second] = sqid;
        }
    }

    std::vector<uint8_t> emitted(nodes.size(), 0);
    std::vector<uint8_t> call_emitted(calls.size(), 0);
    std::vector<uint8_t> loop_emitted(loops.size(), 0);

    for (uint32_t i : order) {
        if (emitted[i]) continue;
        const TraceNode& n = nodes[i];
        if (n.op == TraceOp::Const) continue;

        if (n.op == TraceOp::CallResult) {
            const uint32_t cid = n.a;
            if (cid >= calls.size()) {
                os << indent << "const float " << vname(i) << " = 0.0f;\n";
                emitted[i] = 1;
                emit_eager(i);
                continue;
            }
            const std::string cbase = var_prefix + "c" + std::to_string(cid) + "_out";
            if (!call_emitted[cid]) {
                call_emitted[cid] = 1;
                const TraceCall& call = calls[cid];
                os << indent << "float " << cbase << "[" << std::max<uint32_t>(1u, call.output_count) << "];\n";
                os << indent << sanitize_ident(call.callee, "opaque_op") << "(";
                for (size_t k = 0; k < call.args.size(); ++k) {
                    if (k > 0) os << ", ";
                    os << ref_scalar(call.args[k]);
                }
                if (!call.args.empty()) os << ", ";
                os << cbase << ");\n";
            }
            os << indent << "const float " << vname(i) << " = " << cbase << "[" << n.b << "];\n";
            emitted[i] = 1;
            emit_eager(i);
            continue;
        }

        if (n.op == TraceOp::LoopResult) {
            const uint32_t lid = n.a;
            if (lid >= loops.size()) {
                os << indent << "const float " << vname(i) << " = 0.0f;\n";
                emitted[i] = 1;
                emit_eager(i);
                continue;
            }
            const std::string lpre = var_prefix + "lp" + std::to_string(lid) + "_";
            if (!loop_emitted[lid]) {
                loop_emitted[lid] = 1;
                const TraceLoop& lp = loops[lid];
                const size_t k_st = lp.init_state.size();
                const size_t k_inv = lp.invariant_inputs.size();
                os << indent << "float " << lpre << "st[" << std::max<size_t>(1u, k_st) << "];\n";
                for (size_t k = 0; k < k_st; ++k) {
                    os << indent << lpre << "st[" << k << "] = " << ref_scalar(lp.init_state[k]) << ";\n";
                }
                if (k_inv > 0) {
                    os << indent << "const float " << lpre << "inv[" << k_inv << "] = {\n";
                    for (size_t k = 0; k < k_inv; ++k) {
                        os << indent << "    " << ref_scalar(lp.invariant_inputs[k])
                           << (k + 1 < k_inv ? ",\n" : "\n");
                    }
                    os << indent << "};\n";
                }
                if (lp.trip_count_input_slot != UINT32_MAX) {
                    if (lp.trip_count_input_slot < input_exprs.size() &&
                        !input_exprs[lp.trip_count_input_slot].empty()) {
                        const std::string raw_in =
                            input_exprs[lp.trip_count_input_slot] + "[" +
                            std::to_string(lp.trip_count_input_index) + "]";
                        os << indent << "const float " << lpre << "raw_trips = " << raw_in << ";\n";
                        os << indent << "const uint " << lpre << "trips = (isfinite(" << lpre
                           << "raw_trips) && " << lpre << "raw_trips > 0.0f) ? (" << lpre
                           << "raw_trips < 1048576.0f ? uint(" << lpre
                           << "raw_trips + 0.5f) : 1048576u) : 0u;\n";
                        os << indent << "for (uint " << lpre << "it = 0u; " << lpre << "it < "
                           << lpre << "trips; ++" << lpre << "it) {\n";
                    } else {
                        os << indent << "for (uint " << lpre << "it = 0u; " << lpre
                           << "it < 0u; ++" << lpre << "it) {\n";
                    }
                } else {
                    os << indent << "for (uint " << lpre << "it = 0u; " << lpre << "it < "
                       << lp.iter_count << "u; ++" << lpre << "it) {\n";
                }
                if (lp.body) {
                    os << indent << "    float " << lpre << "next[" << std::max<size_t>(1u, k_st) << "];\n";
                    for (size_t k = 0; k < k_st; ++k) {
                        os << indent << "    " << lpre << "next[" << k << "] = " << lpre << "st[" << k << "];\n";
                    }
                    emit_metal_ssa_body(
                        os, *lp.body, {lpre + "st", k_inv > 0 ? (lpre + "inv") : ""},
                        indent + "    ", {lpre + "next"}, UINT32_MAX, nullptr, lpre);
                    for (size_t k = 0; k < k_st; ++k) {
                        os << indent << "    " << lpre << "st[" << k << "] = " << lpre << "next[" << k << "];\n";
                    }
                }
                os << indent << "}\n";
            }
            os << indent << "const float " << vname(i) << " = " << lpre << "st[" << n.b << "];\n";
            emitted[i] = 1;
            emit_eager(i);
            continue;
        }

        if ((n.op == TraceOp::Sin || n.op == TraceOp::Cos) &&
            sincos_partner[i] != UINT32_MAX && !emitted[sincos_partner[i]]) {
            const uint32_t sid = (n.op == TraceOp::Sin) ? i : sincos_partner[i];
            const uint32_t cid = (n.op == TraceOp::Cos) ? i : sincos_partner[i];
            os << indent << "float " << vname(cid) << ";\n";
            os << indent << "const float " << vname(sid) << " = sincos("
               << ref_scalar(n.a) << ", " << vname(cid) << ");\n";
            emitted[sid] = 1;
            emitted[cid] = 1;
            emit_eager(sid);
            emit_eager(cid);
            continue;
        }

        if ((n.op == TraceOp::Sqrt || n.op == TraceOp::Rsqrt) &&
            sqrtrsqrt_partner[i] != UINT32_MAX && !emitted[sqrtrsqrt_partner[i]]) {
            const uint32_t sqid = (n.op == TraceOp::Sqrt) ? i : sqrtrsqrt_partner[i];
            const uint32_t rsqid = (n.op == TraceOp::Rsqrt) ? i : sqrtrsqrt_partner[i];
            os << indent << "const float " << vname(sqid) << " = sqrt(" << ref_scalar(n.a) << ");\n";
            os << indent << "const float " << vname(rsqid) << " = 1.0f / " << vname(sqid) << ";\n";
            emitted[sqid] = 1;
            emitted[rsqid] = 1;
            emit_eager(sqid);
            emit_eager(rsqid);
            continue;
        }

        const bool is_bool = op_is_bool(n.op);
        os << indent << "const " << (is_bool ? "bool" : "float") << " " << vname(i) << " = ";
        switch (n.op) {
            case TraceOp::Input:
                if (n.input_slot < input_exprs.size() && !input_exprs[n.input_slot].empty()) {
                    uint32_t src_idx = n.input_index;
                    if (in_index_remap != nullptr && n.input_slot < in_index_remap->size() &&
                        n.input_index < (*in_index_remap)[n.input_slot].size()) {
                        src_idx = (*in_index_remap)[n.input_slot][n.input_index];
                    }
                    os << input_exprs[n.input_slot] << "[" << src_idx << "]";
                } else {
                    os << "0.0f";
                }
                break;
            case TraceOp::Add:
                os << ref_scalar(n.a) << " + " << ref_scalar(n.b);
                break;
            case TraceOp::Sub:
                os << ref_scalar(n.a) << " - " << ref_scalar(n.b);
                break;
            case TraceOp::Mul:
                os << ref_scalar(n.a) << " * " << ref_scalar(n.b);
                break;
            case TraceOp::Div:
                os << ref_scalar(n.a) << " / " << ref_scalar(n.b);
                break;
            case TraceOp::Neg:
                os << "-" << ref_scalar(n.a);
                break;
            case TraceOp::Sqrt:
            case TraceOp::Rsqrt:
            case TraceOp::Abs:
            case TraceOp::Sin:
            case TraceOp::Cos:
            case TraceOp::Exp:
            case TraceOp::Expm1:
            case TraceOp::Log:
            case TraceOp::Log1p:
            case TraceOp::Floor:
            case TraceOp::Ceil:
                os << metal_math_fn(n.op) << "(" << ref_scalar(n.a) << ")";
                break;
            case TraceOp::Atan2:
            case TraceOp::Pow:
                os << metal_math_fn(n.op) << "(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::Min:
                os << "min(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::Max:
                os << "max(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::CmpLt:
                os << "(" << ref_scalar(n.a) << " < " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::CmpLe:
                os << "(" << ref_scalar(n.a) << " <= " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::CmpGt:
                os << "(" << ref_scalar(n.a) << " > " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::CmpGe:
                os << "(" << ref_scalar(n.a) << " >= " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::CmpEq:
                os << "(" << ref_scalar(n.a) << " == " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::CmpNe:
                os << "(" << ref_scalar(n.a) << " != " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::And:
                os << "(" << ref_bool(n.a) << " && " << ref_bool(n.b) << ")";
                break;
            case TraceOp::Or:
                os << "(" << ref_bool(n.a) << " || " << ref_bool(n.b) << ")";
                break;
            case TraceOp::Not:
                os << "(!" << ref_bool(n.a) << ")";
                break;
            case TraceOp::Select:
                os << "(" << ref_bool(n.a) << " ? " << ref_scalar(n.b) << " : " << ref_scalar(n.c) << ")";
                break;
            case TraceOp::Const:
            case TraceOp::CallResult:
            case TraceOp::LoopResult:
                break;
        }
        os << ";\n";
        emitted[i] = 1;
        emit_eager(i);
    }

    // Emit constant outputs (and all deferred outputs when `eager_output_stores == false`) at the end.
    if (has_out_exprs) {
        for (size_t oi : final_outputs) {
            const auto& out = outputs[oi];
            if (out.slot >= out_exprs.size() || out_exprs[out.slot].empty() ||
                out.node_id >= nodes.size()) {
                continue;
            }
            const bool is_const = (nodes[out.node_id].op == TraceOp::Const);
            if (eager_outs && !is_const) continue;
            if (is_const && out.slot == skip_zero_const_out_slot && nodes[out.node_id].imm == 0.0) {
                continue;
            }
            const uint32_t dst_idx = mapped_out_index(out.slot, out.index);
            if (const char* cond = slot_guard_cond(out.slot)) {
                os << indent << "if (" << cond << ") "
                   << out_exprs[out.slot] << "[" << dst_idx << "] = " << ref_scalar(out.node_id) << ";\n";
            } else {
                os << indent << out_exprs[out.slot] << "[" << dst_idx << "] = "
                   << ref_scalar(out.node_id) << ";\n";
            }
        }
    }
}

void scan_metal_math_helpers(const TraceTape& tape, bool& need_expm1, bool& need_log1p) {
    for (const auto& n : tape.nodes()) {
        if (n.op == TraceOp::Expm1) need_expm1 = true;
        if (n.op == TraceOp::Log1p) need_log1p = true;
    }
    for (const auto& lp : tape.loops()) {
        if (lp.body) {
            scan_metal_math_helpers(*lp.body, need_expm1, need_log1p);
        }
    }
}

void emit_metal_math_helpers(std::ostringstream& os, const TraceTape& tape) {
    bool need_expm1 = false;
    bool need_log1p = false;
    scan_metal_math_helpers(tape, need_expm1, need_log1p);
    if (need_expm1) {
        os << "static inline float steel_expm1(float x) {\n"
           << "    return fabs(x) < 1.0e-3f ? (x * (1.0f + x * (0.5f + x * (1.0f / 6.0f)))) : (exp(x) - 1.0f);\n"
           << "}\n\n";
    }
    if (need_log1p) {
        os << "static inline float steel_log1p(float x) {\n"
           << "    if (!isfinite(x)) return x < 0.0f ? NAN : x;\n"
           << "    return fabs(x) < 1.0e-3f ? (x * (1.0f + x * (-0.5f + x * (1.0f / 3.0f)))) : log(1.0f + x);\n"
           << "}\n\n";
    }
}

bool metal_tape_inputs_fit(const TraceTape& tape, size_t expected_slots) noexcept {
    if (tape.input_slots().size() != expected_slots) return false;
    for (const auto& n : tape.nodes()) {
        if (n.op == TraceOp::Input && n.input_slot >= expected_slots) return false;
    }
    for (const auto& lp : tape.loops()) {
        if (lp.trip_count_input_slot != UINT32_MAX && lp.trip_count_input_slot >= expected_slots) {
            return false;
        }
    }
    return true;
}

bool world_metal_dynamics_eligible(const ModelData& m, const Options& opt, const WorldSpan& span) noexcept {
    if (!span.valid || m.has_cable_joints || m.has_dahl_hysteresis ||
        opt.sleep_enabled || opt.mass_matrix_interval > 1) {
        return false;
    }
    if (span.art_end <= span.art_start || span.body_end <= span.body_start || span.dof_end <= span.dof_start) {
        return false;
    }
    for (int32_t b = span.body_start; b < span.body_end; ++b) {
        if (static_cast<size_t>(b) < m.body_kinematic.size() && m.body_kinematic[static_cast<size_t>(b)] != 0) {
            return false;
        }
    }
    for (int32_t d = span.dof_start; d < span.dof_end; ++d) {
        if (static_cast<size_t>(d) < m.joint_friction_load_coeff.size() &&
            m.joint_friction_load_coeff[static_cast<size_t>(d)] > 0.0f) {
            return false;
        }
    }
    return true;
}

bool world_metal_full_step_eligible(const ModelData& m, const Options& opt, const WorldSpan& span) noexcept {
    if (!world_metal_dynamics_eligible(m, opt, span)) {
        return false;
    }
    return m.closure_body_a.empty() && m.mimics.empty();
}

}  // namespace

TraceTape trace_world_metal_dynamics(
    const ModelData& m,
    const Options& opt,
    int32_t world
) {
    const WorldSpan span = compute_world_span(m, world);
    if (!world_metal_dynamics_eligible(m, opt, span)) {
        return TraceTape{};
    }
    const int32_t na = span.art_end - span.art_start;
    const int32_t nb = span.body_end - span.body_start;
    const int32_t nq = span.q_end - span.q_start;
    const int32_t nd = span.dof_end - span.dof_start;

    TraceTape tape;
    TraceTape::Scope scope(tape);

    const uint32_t slot_q = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t slot_qd = tape.add_input_slot("qd", static_cast<uint32_t>(nd));
    const uint32_t slot_tp = tape.add_input_slot("target_pos", static_cast<uint32_t>(nd));
    const uint32_t slot_tv = tape.add_input_slot("target_vel", static_cast<uint32_t>(nd));
    const uint32_t slot_tau = tape.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
    const uint32_t slot_grav = tape.add_input_slot("gravity", 3u);
    const uint32_t slot_dt = tape.add_input_slot("dt", 1u);
    const uint32_t slot_rad = tape.add_input_slot("body_radius", static_cast<uint32_t>(nb));

    const uint32_t out_body_q = tape.add_output_slot("body_q", static_cast<uint32_t>(8 * nb));
    const uint32_t out_body_com = tape.add_output_slot("body_com", static_cast<uint32_t>(4 * nb));
    const uint32_t out_art_origin = tape.add_output_slot("art_origin", static_cast<uint32_t>(4 * na));
    const uint32_t out_joint_s = tape.add_output_slot("joint_s", static_cast<uint32_t>(6 * nd));
    const uint32_t out_qd_work = tape.add_output_slot("qd_work", static_cast<uint32_t>(nd));
    const uint32_t out_vhat = tape.add_output_slot("v_hat", static_cast<uint32_t>(nd));
    const uint32_t out_L = tape.add_output_slot("L_ltl", static_cast<uint32_t>(span.l_stride));
    const uint32_t out_speed = tape.add_output_slot("body_speed", static_cast<uint32_t>(nb));
    const uint32_t out_motion = tape.add_output_slot("body_motion", static_cast<uint32_t>(6 * nb));

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    for (int32_t i = 0; i < nq; ++i) {
        q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    }
    std::vector<TraceScalar> qd(static_cast<size_t>(nd));
    std::vector<TraceScalar> tp(static_cast<size_t>(nd));
    std::vector<TraceScalar> tv(static_cast<size_t>(nd));
    std::vector<TraceScalar> atau(static_cast<size_t>(nd));
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)] = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
        tp[static_cast<size_t>(i)] = TraceScalar::input(slot_tp, static_cast<uint32_t>(i));
        tv[static_cast<size_t>(i)] = TraceScalar::input(slot_tv, static_cast<uint32_t>(i));
        atau[static_cast<size_t>(i)] = TraceScalar::input(slot_tau, static_cast<uint32_t>(i));
    }
    const Vec3<TraceScalar> gravity(
        TraceScalar::input(slot_grav, 0u),
        TraceScalar::input(slot_grav, 1u),
        TraceScalar::input(slot_grav, 2u));
    const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);
    std::vector<TraceScalar> body_radius(static_cast<size_t>(nb));
    for (int32_t b = 0; b < nb; ++b) {
        body_radius[static_cast<size_t>(b)] = TraceScalar::input(slot_rad, static_cast<uint32_t>(b));
    }

    std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(nb));
    std::vector<Vec3<TraceScalar>> body_com(static_cast<size_t>(nb));
    std::vector<Vec3<TraceScalar>> art_origin(static_cast<size_t>(na));
    std::vector<SpatialVec<TraceScalar>> joint_s(static_cast<size_t>(nd));
    std::vector<SpatialVec<TraceScalar>> body_v(static_cast<size_t>(nb));
    std::vector<SpatialVec<TraceScalar>> body_a(static_cast<size_t>(nb));
    std::vector<SpatialVec<TraceScalar>> body_bias(static_cast<size_t>(nb));
    std::vector<CompositeInertia<TraceScalar>> body_is(static_cast<size_t>(nb));
    std::vector<CompositeInertia<TraceScalar>> body_ic(static_cast<size_t>(nb));
    std::vector<SpatialVec<TraceScalar>> body_ft(static_cast<size_t>(nb));
    std::vector<TraceScalar> tau(static_cast<size_t>(nd));
    std::vector<TraceScalar> drive_k(static_cast<size_t>(nd));
    std::vector<TraceScalar> v_hat(static_cast<size_t>(nd));
    std::vector<TraceScalar> L_all(static_cast<size_t>(span.l_stride), ops::zero<TraceScalar>());
    std::vector<TraceScalar> body_speed(static_cast<size_t>(nb), ops::zero<TraceScalar>());
    std::vector<Vec3<TraceScalar>> body_v_com(static_cast<size_t>(nb), Vec3<TraceScalar>::zero());
    std::vector<Vec3<TraceScalar>> body_va(static_cast<size_t>(nb), Vec3<TraceScalar>::zero());

    const TraceScalar zero = ops::zero<TraceScalar>();
    const TraceScalar rel_load = ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));

    std::vector<TraceScalar> qd_work = qd;
    prescale_world_velocities(m, opt, span, qd_work);

    for (int32_t la = 0; la < na; ++la) {
        const int32_t art = span.art_start + la;
        const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
        const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];
        if (j_start >= j_end) continue;

        const Vec3<TraceScalar> origin = forward_kinematics_art<TraceScalar>(
            m, art, q.data(), body_q.data(), body_com.data(), span.q_start, span.body_start);
        art_origin[static_cast<size_t>(la)] = origin;

        inverse_dynamics_art<TraceScalar>(
            m, art, q.data(), qd_work.data(), nullptr, gravity, dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_v.data(), body_a.data(), body_bias.data(), body_is.data(),
            false, nullptr, span.q_start, span.dof_start, span.body_start);

        // Compute per-body speculative speed bound matching Solver.metal line 1042:
        // bodySpeed[child] = length(vCom) + length(va) * bodyRadius[child]
        for (int32_t j = j_start; j < j_end; ++j) {
            const int32_t lb = m.joint_child[static_cast<size_t>(j)] - span.body_start;
            const Vec3<TraceScalar> com_local = body_com[static_cast<size_t>(lb)] - origin;
            const Vec3<TraceScalar> vl = body_v[static_cast<size_t>(lb)].lin;
            const Vec3<TraceScalar> va = body_v[static_cast<size_t>(lb)].ang;
            const Vec3<TraceScalar> v_com = vl + cross(va, com_local);
            body_speed[static_cast<size_t>(lb)] =
                length(v_com) + length(va) * body_radius[static_cast<size_t>(lb)];
            body_v_com[static_cast<size_t>(lb)] = v_com;
            body_va[static_cast<size_t>(lb)] = va;
        }

        compute_tau_art<TraceScalar>(
            m, opt, art, q.data(), qd_work.data(), tp.data(), tv.data(), atau.data(), dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_bias.data(), body_ft.data(), tau.data(), drive_k.data(),
            nullptr, nullptr, nullptr, nullptr,
            span.q_start, span.dof_start, span.body_start, span.joint_start);

        if (art_nd > 0) {
            std::vector<TraceScalar> H_art(static_cast<size_t>(art_nd * art_nd), zero);
            std::vector<TraceScalar> scale(static_cast<size_t>(art_nd), zero);
            TraceScalar* L_art = L_all.data() + span.art_l_local[static_cast<size_t>(la)];

            mass_matrix_art<TraceScalar>(
                m, art, joint_s.data(), body_is.data(), drive_k.data(),
                body_ic.data(), H_art.data(), nullptr,
                span.dof_start, span.body_start, span.joint_start);

            equilibrated_cholesky_ltl<TraceScalar>(H_art.data(), L_art, scale.data(), art_nd, rel_load);

            predictor_art_ltl<TraceScalar>(
                m, art, L_art, body_q.data(), qd_work.data(), tau.data(), v_hat.data(), dt_s,
                span.dof_start, span.body_start);
        }
    }

    for (int32_t b = 0; b < nb; ++b) {
        const auto& bq = body_q[static_cast<size_t>(b)];
        const auto& bc = body_com[static_cast<size_t>(b)];
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 0), bq.pos.x.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 1), bq.pos.y.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 2), bq.pos.z.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 3), zero.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 4), bq.rot.x.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 5), bq.rot.y.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 6), bq.rot.z.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 7), bq.rot.w.id);

        tape.record_output(out_body_com, static_cast<uint32_t>(4 * b + 0), bc.x.id);
        tape.record_output(out_body_com, static_cast<uint32_t>(4 * b + 1), bc.y.id);
        tape.record_output(out_body_com, static_cast<uint32_t>(4 * b + 2), bc.z.id);
        tape.record_output(out_body_com, static_cast<uint32_t>(4 * b + 3), zero.id);

        tape.record_output(out_speed, static_cast<uint32_t>(b), body_speed[static_cast<size_t>(b)].id);
        const auto& vc = body_v_com[static_cast<size_t>(b)];
        const auto& wa = body_va[static_cast<size_t>(b)];
        tape.record_output(out_motion, static_cast<uint32_t>(6 * b + 0), vc.x.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * b + 1), vc.y.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * b + 2), vc.z.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * b + 3), wa.x.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * b + 4), wa.y.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * b + 5), wa.z.id);
    }
    for (int32_t la = 0; la < na; ++la) {
        const auto& o = art_origin[static_cast<size_t>(la)];
        tape.record_output(out_art_origin, static_cast<uint32_t>(4 * la + 0), o.x.id);
        tape.record_output(out_art_origin, static_cast<uint32_t>(4 * la + 1), o.y.id);
        tape.record_output(out_art_origin, static_cast<uint32_t>(4 * la + 2), o.z.id);
        tape.record_output(out_art_origin, static_cast<uint32_t>(4 * la + 3), zero.id);
    }
    for (int32_t d = 0; d < nd; ++d) {
        const auto& js = joint_s[static_cast<size_t>(d)];
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 0), js.lin.x.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 1), js.lin.y.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 2), js.lin.z.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 3), js.ang.x.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 4), js.ang.y.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 5), js.ang.z.id);
        tape.record_output(out_qd_work, static_cast<uint32_t>(d), qd_work[static_cast<size_t>(d)].id);
        tape.record_output(out_vhat, static_cast<uint32_t>(d), v_hat[static_cast<size_t>(d)].id);
    }
    for (int32_t i = 0; i < span.l_stride; ++i) {
        tape.record_output(out_L, static_cast<uint32_t>(i), L_all[static_cast<size_t>(i)].id);
    }

    tape.compact_dce();
    return tape;
}

TraceTape trace_world_metal_full_step(
    const ModelData& m,
    const Options& opt,
    int32_t world
) {
    const WorldSpan span = compute_world_span(m, world);
    if (!world_metal_full_step_eligible(m, opt, span)) {
        return TraceTape{};
    }
    const int32_t na = span.art_end - span.art_start;
    const int32_t nb = span.body_end - span.body_start;
    const int32_t nq = span.q_end - span.q_start;
    const int32_t nd = span.dof_end - span.dof_start;

    TraceTape tape;
    TraceTape::Scope scope(tape);

    const uint32_t slot_q = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t slot_qd = tape.add_input_slot("qd", static_cast<uint32_t>(nd));
    const uint32_t slot_tp = tape.add_input_slot("target_pos", static_cast<uint32_t>(nd));
    const uint32_t slot_tv = tape.add_input_slot("target_vel", static_cast<uint32_t>(nd));
    const uint32_t slot_tau = tape.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
    const uint32_t slot_grav = tape.add_input_slot("gravity", 3u);
    const uint32_t slot_dt = tape.add_input_slot("dt", 1u);

    const uint32_t out_q = tape.add_output_slot("q_next", static_cast<uint32_t>(nq));
    const uint32_t out_qd = tape.add_output_slot("qd_next", static_cast<uint32_t>(nd));

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    for (int32_t i = 0; i < nq; ++i) {
        q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    }
    std::vector<TraceScalar> qd(static_cast<size_t>(nd));
    std::vector<TraceScalar> tp(static_cast<size_t>(nd));
    std::vector<TraceScalar> tv(static_cast<size_t>(nd));
    std::vector<TraceScalar> atau(static_cast<size_t>(nd));
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)] = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
        tp[static_cast<size_t>(i)] = TraceScalar::input(slot_tp, static_cast<uint32_t>(i));
        tv[static_cast<size_t>(i)] = TraceScalar::input(slot_tv, static_cast<uint32_t>(i));
        atau[static_cast<size_t>(i)] = TraceScalar::input(slot_tau, static_cast<uint32_t>(i));
    }
    const Vec3<TraceScalar> gravity(
        TraceScalar::input(slot_grav, 0u),
        TraceScalar::input(slot_grav, 1u),
        TraceScalar::input(slot_grav, 2u));
    const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);

    std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(nb));
    std::vector<Vec3<TraceScalar>> body_com(static_cast<size_t>(nb));
    std::vector<SpatialVec<TraceScalar>> joint_s(static_cast<size_t>(nd));
    std::vector<SpatialVec<TraceScalar>> body_v(static_cast<size_t>(nb));
    std::vector<SpatialVec<TraceScalar>> body_a(static_cast<size_t>(nb));
    std::vector<SpatialVec<TraceScalar>> body_bias(static_cast<size_t>(nb));
    std::vector<CompositeInertia<TraceScalar>> body_is(static_cast<size_t>(nb));
    std::vector<CompositeInertia<TraceScalar>> body_ic(static_cast<size_t>(nb));
    std::vector<SpatialVec<TraceScalar>> body_ft(static_cast<size_t>(nb));
    std::vector<TraceScalar> tau(static_cast<size_t>(nd));
    std::vector<TraceScalar> drive_k(static_cast<size_t>(nd));
    std::vector<TraceScalar> v_hat(static_cast<size_t>(nd));

    const TraceScalar zero = ops::zero<TraceScalar>();
    const TraceScalar rel_load = ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));

    std::vector<TraceScalar> qd_work = qd;
    prescale_world_velocities(m, opt, span, qd_work);

    for (int32_t la = 0; la < na; ++la) {
        const int32_t art = span.art_start + la;
        const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
        const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];
        if (j_start >= j_end) continue;

        const Vec3<TraceScalar> origin = forward_kinematics_art<TraceScalar>(
            m, art, q.data(), body_q.data(), body_com.data(), span.q_start, span.body_start);

        inverse_dynamics_art<TraceScalar>(
            m, art, q.data(), qd_work.data(), nullptr, gravity, dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_v.data(), body_a.data(), body_bias.data(), body_is.data(),
            false, nullptr, span.q_start, span.dof_start, span.body_start);

        compute_tau_art<TraceScalar>(
            m, opt, art, q.data(), qd_work.data(), tp.data(), tv.data(), atau.data(), dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_bias.data(), body_ft.data(), tau.data(), drive_k.data(),
            nullptr, nullptr, nullptr, nullptr,
            span.q_start, span.dof_start, span.body_start, span.joint_start);

        if (art_nd > 0) {
            std::vector<TraceScalar> H_art(static_cast<size_t>(art_nd * art_nd), zero);
            std::vector<TraceScalar> L_art(static_cast<size_t>(art_nd * art_nd), zero);
            std::vector<TraceScalar> scale(static_cast<size_t>(art_nd), zero);

            mass_matrix_art<TraceScalar>(
                m, art, joint_s.data(), body_is.data(), drive_k.data(),
                body_ic.data(), H_art.data(), nullptr,
                span.dof_start, span.body_start, span.joint_start);

            equilibrated_cholesky_ltl<TraceScalar>(H_art.data(), L_art.data(), scale.data(), art_nd, rel_load);

            predictor_art_ltl<TraceScalar>(
                m, art, L_art.data(), body_q.data(), qd_work.data(), tau.data(), v_hat.data(), dt_s,
                span.dof_start, span.body_start);
        }

        integrate_art<TraceScalar>(
            m, opt, art, v_hat.data(), v_hat.data(), dt_s,
            body_q.data(), body_com.data(), origin, joint_s.data(),
            q.data(), qd.data(), nullptr,
            span.q_start, span.dof_start, span.body_start);
    }

    for (int32_t i = 0; i < nq; ++i) {
        tape.record_output(out_q, static_cast<uint32_t>(i), q[static_cast<size_t>(i)].id);
    }
    for (int32_t i = 0; i < nd; ++i) {
        tape.record_output(out_qd, static_cast<uint32_t>(i), qd[static_cast<size_t>(i)].id);
    }

    tape.compact_dce();
    return tape;
}

std::string emit_metal_dynamics_kernel(
    const TraceTape& tape,
    const std::string& kernel_name
) {
    const auto& in_slots = tape.input_slots();
    const auto& out_slots = tape.output_slots();
    if (!metal_tape_inputs_fit(tape, 8u) || (out_slots.size() != 8u && out_slots.size() != 9u)) {
        return "";
    }
    const bool has_motion_out = (out_slots.size() == 9u);
    const uint64_t nq = in_slots[0].size;
    const uint64_t nd = in_slots[1].size;
    const uint64_t nb = in_slots[7].size;
    const uint64_t na = out_slots[2].size / 4u;
    const uint64_t l_stride = out_slots[6].size;

    const std::string fn = sanitize_ident(kernel_name, "steel_baked_dynamics");
    std::ostringstream os;
    os << "// Generated by SteelRefTools (Metal fused world dynamics kernel)\n"
       << "#include <metal_stdlib>\n"
       << "using namespace metal;\n\n";
    emit_metal_math_helpers(os, tape);

    os << "struct SteelBakedDynamicsParams {\n"
       << "    uint worldCount;\n"
       << "    uint totalDofs;\n"
       << "    uint refreshMass;\n"
       << "    uint hasWorldGravity;\n"
       << "    float dt;\n"
       << "    float gx;\n"
       << "    float gy;\n"
       << "    float gz;\n"
       << "    uint hasObservationTime;\n"
       << "    uint predictContacts;\n"
       << "    uint _pad1;\n"
       << "    uint _pad2;\n"
       << "};\n\n";

    os << "kernel void " << fn << "(\n"
       << "    constant SteelBakedDynamicsParams& P [[buffer(0)]],\n"
       << "    const device float* qIn [[buffer(1)]],\n"
       << "    const device float* qdIn [[buffer(2)]],\n"
       << "    const device float* ctrlIn [[buffer(3)]],\n"
       << "    const device float4* worldGravity [[buffer(4)]],\n"
       << "    const device float* bodyRadiusIn [[buffer(5)]],\n"
       << "    device float* bodyQOut [[buffer(6)]],\n"
       << "    device float* bodyComOut [[buffer(7)]],\n"
       << "    device float* artOriginOut [[buffer(8)]],\n"
       << "    device float* jointSOut [[buffer(9)]],\n"
       << "    device float* qdWorkOut [[buffer(10)]],\n"
       << "    device float* vHatOut [[buffer(11)]],\n"
       << "    device float* LOut [[buffer(12)]],\n"
       << "    device float* bodySpeedOut [[buffer(13)]],\n"
       << "    device float* observationTimeOut [[buffer(14)]],\n"
       << "    uint w [[thread_position_in_grid]]\n"
       << ") {\n"
       << "    if (w >= P.worldCount) return;\n"
       << "    const ulong wu = ulong(w);\n"
       << "    const ulong totalDofsU = ulong(P.totalDofs);\n"
       << "    if (P.hasObservationTime != 0u) observationTimeOut[wu] = P.dt;\n"
       << "    const device float* q = qIn + wu * " << nq << "ul;\n"
       << "    const device float* qd = qdIn + wu * " << nd << "ul;\n"
       << "    const device float* tp = ctrlIn + wu * " << nd << "ul;\n"
       << "    const device float* tv = ctrlIn + totalDofsU + wu * " << nd << "ul;\n"
       << "    const device float* atau = ctrlIn + 2ul * totalDofsU + wu * " << nd << "ul;\n"
       << "    const device float* rad = bodyRadiusIn + wu * " << nb << "ul;\n"
       << "    float grav[3];\n"
       << "    if (P.hasWorldGravity != 0u) {\n"
       << "        const float4 g4 = worldGravity[wu * " << std::max<uint64_t>(na, 1u) << "ul];\n"
       << "        grav[0] = g4.x; grav[1] = g4.y; grav[2] = g4.z;\n"
       << "    } else {\n"
       << "        grav[0] = P.gx; grav[1] = P.gy; grav[2] = P.gz;\n"
       << "    }\n"
       << "    float dtArr[1] = { P.dt };\n"
       << "    (void)q; (void)qd; (void)tp; (void)tv; (void)atau; (void)rad; (void)grav; (void)dtArr;\n\n";

    os << "    device float* oBodyQ = bodyQOut + wu * " << (8ull * nb) << "ul;\n"
       << "    device float* oBodyCom = bodyComOut + wu * " << (4ull * nb) << "ul;\n"
       << "    device float* oArtOrigin = artOriginOut + wu * " << (4ull * na) << "ul;\n"
       << "    device float* oJointS = jointSOut + wu * " << (6ull * nd) << "ul;\n"
       << "    device float* oQdWork = qdWorkOut + wu * " << nd << "ul;\n"
       << "    device float* oVHat = vHatOut + wu * " << nd << "ul;\n"
       << "    device float* oL = LOut + wu * " << l_stride << "ul;\n"
       << "    device float* oSpeed = bodySpeedOut + wu * " << nb << "ul;\n";
    if (has_motion_out) {
        os << "    device float* oMotion = bodySpeedOut + ulong(P.worldCount) * " << nb
           << "ul + wu * " << (6ull * nb) << "ul;\n"
           << "    (void)oMotion;\n";
    }
    os << "    (void)oBodyQ; (void)oBodyCom; (void)oArtOrigin; (void)oJointS;\n"
       << "    (void)oQdWork; (void)oVHat; (void)oL; (void)oSpeed;\n\n";

    const std::vector<std::string> in_exprs = {
        "q", "qd", "tp", "tv", "atau", "grav", "dtArr", "rad"
    };
    std::vector<std::string> out_exprs = {
        "oBodyQ", "oBodyCom", "oArtOrigin", "oJointS", "oQdWork", "oVHat", "oL", "oSpeed"
    };
    if (has_motion_out) {
        out_exprs.push_back("oMotion");
    }
    // Emit live-range-scheduled SSA with eager output stores so early FK/ID outputs release
    // GPU registers before CRBA and reverse Cholesky execute. Skip redundant 0.0f stores on L.
    emit_metal_ssa_body(
        os, tape, in_exprs, "    ", out_exprs,
        6u, "P.refreshMass != 0u", "",
        has_motion_out ? 8u : UINT32_MAX,
        has_motion_out ? "P.predictContacts != 0u" : nullptr,
        6u);
    os << "}\n";
    return os.str();
}

std::string emit_metal_full_step_kernel(
    const TraceTape& tape,
    const std::string& kernel_name
) {
    const auto& in_slots = tape.input_slots();
    const auto& out_slots = tape.output_slots();
    if (!metal_tape_inputs_fit(tape, 7u) || out_slots.size() != 2u) {
        return "";
    }
    const uint32_t nq = in_slots[0].size;
    const uint32_t nd = in_slots[1].size;

    const std::string fn = sanitize_ident(kernel_name, "steel_baked_full_step");
    std::ostringstream os;
    os << "// Generated by SteelRefTools (Metal fused multi-substep rollout kernel)\n"
       << "#include <metal_stdlib>\n"
       << "using namespace metal;\n\n";
    emit_metal_math_helpers(os, tape);

    os << "struct SteelBakedFullStepParams {\n"
       << "    uint worldCount;\n"
       << "    uint steps;\n"
       << "    uint totalDofs;\n"
       << "    uint artsPerWorld;\n"
       << "    float dt;\n"
       << "    float gx;\n"
       << "    float gy;\n"
       << "    float gz;\n"
       << "    uint hasWorldGravity;\n"
       << "    uint _pad0;\n"
       << "    uint _pad1;\n"
       << "    uint _pad2;\n"
       << "};\n\n";

    os << "kernel void " << fn << "(\n"
       << "    constant SteelBakedFullStepParams& P [[buffer(0)]],\n"
       << "    device float* qBuf [[buffer(1)]],\n"
       << "    device float* qdBuf [[buffer(2)]],\n"
       << "    const device float* ctrlIn [[buffer(3)]],\n"
       << "    const device float4* worldGravity [[buffer(4)]],\n"
       << "    uint w [[thread_position_in_grid]]\n"
       << ") {\n"
       << "    if (w >= P.worldCount) return;\n"
       << "    const ulong wu = ulong(w);\n"
       << "    const ulong totalDofsU = ulong(P.totalDofs);\n"
       << "    device float* qDev = qBuf + wu * " << static_cast<uint64_t>(nq) << "ul;\n"
       << "    device float* qdDev = qdBuf + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    const device float* tp = ctrlIn + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    const device float* tv = ctrlIn + totalDofsU + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    const device float* atau = ctrlIn + 2ul * totalDofsU + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    float q[" << std::max(nq, 1u) << "];\n"
       << "    float qd[" << std::max(nd, 1u) << "];\n"
       << "    for (uint i = 0u; i < " << nq << "u; ++i) q[i] = qDev[i];\n"
       << "    for (uint i = 0u; i < " << nd << "u; ++i) qd[i] = qdDev[i];\n"
       << "    float grav[3];\n"
       << "    if (P.hasWorldGravity != 0u) {\n"
       << "        const float4 g4 = worldGravity[wu * ulong(P.artsPerWorld)];\n"
       << "        grav[0] = g4.x; grav[1] = g4.y; grav[2] = g4.z;\n"
       << "    } else {\n"
       << "        grav[0] = P.gx; grav[1] = P.gy; grav[2] = P.gz;\n"
       << "    }\n"
       << "    float dtArr[1] = { P.dt };\n"
       << "    (void)tp; (void)tv; (void)atau; (void)grav; (void)dtArr;\n"
       << "    for (uint step = 0u; step < P.steps; ++step) {\n";

    os << "        float qNext[" << std::max(nq, 1u) << "];\n"
       << "        float qdNext[" << std::max(nd, 1u) << "];\n"
       << "        for (uint i = 0u; i < " << nq << "u; ++i) qNext[i] = q[i];\n"
       << "        for (uint i = 0u; i < " << nd << "u; ++i) qdNext[i] = qd[i];\n";
    const std::vector<std::string> in_exprs = {
        "q", "qd", "tp", "tv", "atau", "grav", "dtArr"
    };
    emit_metal_ssa_body(os, tape, in_exprs, "        ", {"qNext", "qdNext"});
    os << "        for (uint i = 0u; i < " << nq << "u; ++i) q[i] = qNext[i];\n"
       << "        for (uint i = 0u; i < " << nd << "u; ++i) qd[i] = qdNext[i];\n"
       << "    }\n"
       << "    for (uint i = 0u; i < " << nq << "u; ++i) qDev[i] = q[i];\n"
       << "    for (uint i = 0u; i < " << nd << "u; ++i) qdDev[i] = qd[i];\n"
       << "}\n";
    return os.str();
}

// ════════════════════════════════════════════════════════════════════════════
// Per-Articulation-Class Parallel Dynamics, In-Place 2-Stage Fission &
// Compiled Static-Tree Sparse `steel_response` Helpers
// ════════════════════════════════════════════════════════════════════════════

namespace {

inline void fnv1a_mix_u64_m(uint64_t& h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
}
inline void fnv1a_mix_i32_m(uint64_t& h, int32_t v) noexcept {
    fnv1a_mix_u64_m(h, static_cast<uint64_t>(static_cast<uint32_t>(v)));
}
inline void fnv1a_mix_f32_m(uint64_t& h, float v) noexcept {
    uint32_t bits = 0;
    if (v == 0.0f) v = 0.0f;
    std::memcpy(&bits, &v, sizeof(bits));
    fnv1a_mix_u64_m(h, static_cast<uint64_t>(bits));
}
inline void fnv1a_mix_vec3_m(uint64_t& h, const Vec3f& v) noexcept {
    fnv1a_mix_f32_m(h, v.x);
    fnv1a_mix_f32_m(h, v.y);
    fnv1a_mix_f32_m(h, v.z);
}
inline void fnv1a_mix_quat_m(uint64_t& h, const Quatf& q) noexcept {
    fnv1a_mix_f32_m(h, q.x);
    fnv1a_mix_f32_m(h, q.y);
    fnv1a_mix_f32_m(h, q.z);
    fnv1a_mix_f32_m(h, q.w);
}
inline void fnv1a_mix_xform_m(uint64_t& h, const Transformf& t) noexcept {
    fnv1a_mix_vec3_m(h, t.pos);
    fnv1a_mix_quat_m(h, t.rot);
}

struct ArtSpan {
    int32_t j_start = 0;
    int32_t j_end = 0;
    int32_t nb = 0;
    int32_t body_start = 0;
    int32_t q_start = 0;
    int32_t nq = 0;
    int32_t dof_start = 0;
    int32_t nd = 0;
    bool valid = false;
};

ArtSpan compute_art_span(const ModelData& m, int32_t art) {
    ArtSpan s;
    if (art < 0 || art >= m.articulation_count) return s;
    const size_t a = static_cast<size_t>(art);
    if (a + 1u >= m.art_joint_start.size() || a >= m.art_dof_start.size() ||
        a >= m.art_dof_count.size()) {
        return s;
    }
    s.j_start = m.art_joint_start[a];
    s.j_end = m.art_joint_start[a + 1u];
    s.nb = s.j_end - s.j_start;
    if (s.nb <= 0) return s;
    s.q_start = m.joint_q_start[static_cast<size_t>(s.j_start)];
    s.nq = m.joint_q_start[static_cast<size_t>(s.j_end)] - s.q_start;
    s.dof_start = m.art_dof_start[a];
    s.nd = m.art_dof_count[a];
    int32_t bmin = std::numeric_limits<int32_t>::max();
    int32_t bmax = std::numeric_limits<int32_t>::min();
    for (int32_t j = s.j_start; j < s.j_end; ++j) {
        const int32_t c = m.joint_child[static_cast<size_t>(j)];
        if (c < bmin) bmin = c;
        if (c > bmax) bmax = c;
    }
    if (bmin < 0 || (bmax - bmin + 1) != s.nb) return s;
    s.body_start = bmin;
    s.valid = true;
    return s;
}

bool art_metal_dynamics_eligible(const ModelData& m, const Options& opt, int32_t art, const ArtSpan& sp) noexcept {
    (void)art;
    if (!sp.valid || m.has_cable_joints || m.has_dahl_hysteresis ||
        opt.sleep_enabled || opt.mass_matrix_interval > 1) {
        return false;
    }
    for (int32_t b = sp.body_start; b < sp.body_start + sp.nb; ++b) {
        if (static_cast<size_t>(b) < m.body_kinematic.size() && m.body_kinematic[static_cast<size_t>(b)] != 0) {
            return false;
        }
    }
    for (int32_t d = sp.dof_start; d < sp.dof_start + sp.nd; ++d) {
        if (static_cast<size_t>(d) < m.joint_friction_load_coeff.size() &&
            m.joint_friction_load_coeff[static_cast<size_t>(d)] > 0.0f) {
            return false;
        }
    }
    return true;
}

std::vector<int32_t> build_art_dof_parent_metal(const ModelData& m, int32_t art) {
    const int32_t j0 = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j1 = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t dof0 = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];
    std::vector<int32_t> dof_parent(static_cast<size_t>(nd), -1);
    std::vector<int32_t> last_dof(static_cast<size_t>(j1 - j0), -1);
    for (int32_t j = j0; j < j1; ++j) {
        const int32_t lj = j - j0;
        const int32_t anc = m.joint_ancestor[static_cast<size_t>(j)];
        int32_t p_dof = (anc >= j0 && anc < j1) ? last_dof[static_cast<size_t>(anc - j0)] : -1;
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        for (int32_t d = ds; d < de; ++d) {
            const int32_t ld = d - dof0;
            dof_parent[static_cast<size_t>(ld)] = p_dof;
            p_dof = ld;
        }
        last_dof[static_cast<size_t>(lj)] = p_dof;
    }
    return dof_parent;
}

std::vector<uint32_t> build_art_hl_indices(const std::vector<int32_t>& dof_parent) {
    const int32_t nd = static_cast<int32_t>(dof_parent.size());
    std::vector<uint32_t> indices;
    indices.reserve(static_cast<size_t>(nd) * 4u);
    for (int32_t r = 0; r < nd; ++r) {
        std::vector<int32_t> cols;
        for (int32_t p = dof_parent[static_cast<size_t>(r)]; p >= 0; p = dof_parent[static_cast<size_t>(p)]) {
            cols.push_back(p);
        }
        std::reverse(cols.begin(), cols.end());
        for (int32_t c : cols) {
            indices.push_back(static_cast<uint32_t>(r * nd + c));
        }
        indices.push_back(static_cast<uint32_t>(r * nd + r));
    }
    return indices;
}

template <typename S>
void equilibrated_reverse_cholesky_sparse_metal(
    const S* H, S* L, S* scale, const std::vector<int32_t>& dof_parent,
    int32_t n, S relative_load
) {
    const S zero = ops::zero<S>();
    const S one = ops::one<S>();
    const S scale_floor = ops::constant<S>(1.0e-30);
    const S norm_floor = ops::constant<S>(1.0e-5);
    const S load = ops::max(relative_load, zero);

    for (int32_t i = 0; i < n * n; ++i) L[i] = zero;
    for (int32_t d = 0; d < n; ++d) {
        scale[d] = ops::sqrt(ops::max(H[d * n + d], scale_floor));
    }
    for (int32_t d = 0; d < n; ++d) {
        L[d * n + d] = one + load;
        const S inv_sd = one / scale[d];
        for (int32_t p = dof_parent[static_cast<size_t>(d)]; p >= 0; p = dof_parent[static_cast<size_t>(p)]) {
            L[d * n + p] = H[d * n + p] * inv_sd / scale[p];
        }
    }
    for (int32_t k = n - 1; k >= 0; --k) {
        const S root = ops::sqrt(ops::max(L[k * n + k], norm_floor));
        L[k * n + k] = root;
        const S inv_root = one / root;
        for (int32_t i = dof_parent[static_cast<size_t>(k)]; i >= 0; i = dof_parent[static_cast<size_t>(i)]) {
            L[k * n + i] = L[k * n + i] * inv_root;
        }
        for (int32_t i = dof_parent[static_cast<size_t>(k)]; i >= 0; i = dof_parent[static_cast<size_t>(i)]) {
            const S lki = L[k * n + i];
            if constexpr (is_traced_v<S>) {
                if (lki.id == TraceTape::active().zero_id()) continue;
            }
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

void prescale_single_art_velocities(
    const ModelData& m,
    const Options& opt,
    int32_t art,
    int32_t dof_offset,
    std::vector<TraceScalar>& qd_work
) {
    if (m.speed_limited_arts.empty()) return;
    if (std::find(m.speed_limited_arts.begin(), m.speed_limited_arts.end(), art) ==
        m.speed_limited_arts.end()) {
        return;
    }
    const TraceScalar one = ops::one<TraceScalar>();
    const bool fused = opt.fuse_joint_velocity_limits &&
                       std::isfinite(opt.velocity_limit_activation_fraction) &&
                       m.closure_body_a.empty();
    auto eligible = [&](int32_t d) noexcept -> bool {
        const size_t dd = static_cast<size_t>(d);
        return !(fused &&
                 m.clamps_explicit_drive_effort[dd] == 0 &&
                 std::isfinite(m.effort_limit[dd]) &&
                 m.effort_limit[dd] > 0.0f &&
                 (m.target_ke[dd] > 0.0f || m.target_kd[dd] > 0.0f));
    };
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    TraceScalar ratio = one;
    for (int32_t j = j_start; j < j_end; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        if (!joint_has_scalar_coords(type) || m.joint_is_prescribed(j)) continue;
        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            if (!eligible(d)) continue;
            const float lim_f = m.velocity_limit[static_cast<size_t>(d)];
            if (!(lim_f > 0.0f && std::isfinite(lim_f))) continue;
            const TraceScalar lim = ops::constant<TraceScalar>(static_cast<double>(lim_f));
            const TraceScalar speed = ops::abs(qd_work[static_cast<size_t>(d - dof_offset)]);
            const TraceScalar cand = ops::select(
                ops::gt(speed, lim), lim / ops::max(speed, lim), one);
            ratio = ops::min(ratio, cand);
        }
    }
    for (int32_t j = j_start; j < j_end; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        if (!joint_has_scalar_coords(type) || m.joint_is_prescribed(j)) continue;
        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            if (!eligible(d)) continue;
            const size_t ld = static_cast<size_t>(d - dof_offset);
            qd_work[ld] = qd_work[ld] * ratio;
        }
    }
}

void emit_art_params_and_preamble(
    std::ostringstream& os,
    const std::string& fn,
    uint32_t nq_world,
    uint32_t nd_world,
    uint32_t nb_world,
    uint32_t na_world,
    uint32_t l_stride_world,
    bool emit_structs
) {
    if (emit_structs) {
        os << "struct SteelArtInstanceOffsets {\n"
           << "    uint qOff;\n"
           << "    uint dOff;\n"
           << "    uint bOff;\n"
           << "    uint aOff;\n"
           << "    uint lOff;\n"
           << "};\n\n"
           << "struct SteelBakedArtDynamicsParams {\n"
           << "    uint worldCount;\n"
           << "    uint totalDofs;\n"
           << "    uint refreshMass;\n"
           << "    uint hasWorldGravity;\n"
           << "    float dt;\n"
           << "    float gx;\n"
           << "    float gy;\n"
           << "    float gz;\n"
           << "    uint hasObservationTime;\n"
           << "    uint predictContacts;\n"
           << "    uint instCount;\n"
           << "    uint writeObsTime;\n"
           << "};\n\n";
    }
    os << "kernel void " << fn << "(\n"
       << "    constant SteelBakedArtDynamicsParams& P [[buffer(0)]],\n"
       << "    const device float* qIn [[buffer(1)]],\n"
       << "    const device float* qdIn [[buffer(2)]],\n"
       << "    const device float* ctrlIn [[buffer(3)]],\n"
       << "    const device float4* worldGravity [[buffer(4)]],\n"
       << "    const device float* bodyRadiusIn [[buffer(5)]],\n"
       << "    device float* bodyQOut [[buffer(6)]],\n"
       << "    device float* bodyComOut [[buffer(7)]],\n"
       << "    device float* artOriginOut [[buffer(8)]],\n"
       << "    device float* jointSOut [[buffer(9)]],\n"
       << "    device float* qdWorkOut [[buffer(10)]],\n"
       << "    device float* vHatOut [[buffer(11)]],\n"
       << "    device float* LOut [[buffer(12)]],\n"
       << "    device float* bodySpeedOut [[buffer(13)]],\n"
       << "    device float* observationTimeOut [[buffer(14)]],\n"
       << "    const device SteelArtInstanceOffsets* instOffsets [[buffer(15)]],\n"
       << "    uint tid [[thread_position_in_grid]]\n"
       << ") {\n"
       << "    const uint totalInst = P.worldCount * P.instCount;\n"
       << "    if (tid >= totalInst) return;\n"
       << "    const uint w = tid / P.instCount;\n"
       << "    const uint instIdx = tid - w * P.instCount;\n"
       << "    const ulong wu = ulong(w);\n"
       << "    const ulong totalDofsU = ulong(P.totalDofs);\n"
       << "    const SteelArtInstanceOffsets off = instOffsets[instIdx];\n"
       << "    if (P.writeObsTime != 0u && instIdx == 0u && P.hasObservationTime != 0u) observationTimeOut[wu] = P.dt;\n"
       << "    const ulong qBase = wu * " << static_cast<uint64_t>(nq_world) << "ul + ulong(off.qOff);\n"
       << "    const ulong dBase = wu * " << static_cast<uint64_t>(nd_world) << "ul + ulong(off.dOff);\n"
       << "    const ulong bBase = wu * " << static_cast<uint64_t>(nb_world) << "ul + ulong(off.bOff);\n"
       << "    const ulong aBase = wu * " << static_cast<uint64_t>(na_world) << "ul + ulong(off.aOff);\n"
       << "    const ulong lBase = wu * " << static_cast<uint64_t>(l_stride_world) << "ul + ulong(off.lOff);\n"
       << "    const device float* q = qIn + qBase;\n"
       << "    const device float* qd = qdIn + dBase;\n"
       << "    const device float* tp = ctrlIn + dBase;\n"
       << "    const device float* tv = ctrlIn + totalDofsU + dBase;\n"
       << "    const device float* atau = ctrlIn + 2ul * totalDofsU + dBase;\n"
       << "    const device float* rad = bodyRadiusIn + bBase;\n"
       << "    float grav[3];\n"
       << "    if (P.hasWorldGravity != 0u) {\n"
       << "        const float4 g4 = worldGravity[aBase];\n"
       << "        grav[0] = g4.x; grav[1] = g4.y; grav[2] = g4.z;\n"
       << "    } else {\n"
       << "        grav[0] = P.gx; grav[1] = P.gy; grav[2] = P.gz;\n"
       << "    }\n"
       << "    float dtArr[1] = { P.dt };\n"
       << "    device float* oBodyQ = bodyQOut + bBase * 8ul;\n"
       << "    device float* oBodyCom = bodyComOut + bBase * 4ul;\n"
       << "    device float* oArtOrigin = artOriginOut + aBase * 4ul;\n"
       << "    device float* oJointS = jointSOut + dBase * 6ul;\n"
       << "    device float* oQdWork = qdWorkOut + dBase;\n"
       << "    device float* oVHat = vHatOut + dBase;\n"
       << "    device float* oL = LOut + lBase;\n"
       << "    device float* oSpeed = bodySpeedOut + bBase;\n"
       << "    device float* oMotion = bodySpeedOut + ulong(P.worldCount) * "
       << static_cast<uint64_t>(nb_world) << "ul + bBase * 6ul;\n"
       << "    (void)q; (void)qd; (void)tp; (void)tv; (void)atau; (void)rad; (void)grav; (void)dtArr;\n"
       << "    (void)oBodyQ; (void)oBodyCom; (void)oArtOrigin; (void)oJointS;\n"
       << "    (void)oQdWork; (void)oVHat; (void)oL; (void)oSpeed; (void)oMotion;\n\n";
}

}  // namespace

uint64_t compute_articulation_metal_hash(
    const ModelData& m,
    const Options& opt,
    int32_t art
) {
    const ArtSpan sp = compute_art_span(m, art);
    if (!sp.valid) return 0ULL;

    uint64_t h = 14695981039346656037ULL;
    fnv1a_mix_u64_m(h, 0x4152544D4554414CULL);  // "ARTMETAL"
    fnv1a_mix_u64_m(h, opt.compute_dynamics_options_hash());
    fnv1a_mix_u64_m(h, m.closure_body_a.empty() ? 0ULL : 1ULL);
    fnv1a_mix_f32_m(h, m.authored_linear_damping);
    fnv1a_mix_f32_m(h, m.authored_angular_damping);

    const size_t a = static_cast<size_t>(art);
    fnv1a_mix_i32_m(h, sp.nb);
    fnv1a_mix_i32_m(h, sp.nq);
    fnv1a_mix_i32_m(h, sp.nd);
    fnv1a_mix_i32_m(h, m.art_root_is_free[a]);
    const bool is_kin = a < m.art_is_kinematic.size() && m.art_is_kinematic[a] != 0;
    fnv1a_mix_u64_m(h, is_kin ? 1ULL : 0ULL);
    const bool is_speed_lim =
        std::find(m.speed_limited_arts.begin(), m.speed_limited_arts.end(), art) != m.speed_limited_arts.end();
    fnv1a_mix_u64_m(h, is_speed_lim ? 1ULL : 0ULL);

    for (int32_t j = sp.j_start; j < sp.j_end; ++j) {
        const size_t jj = static_cast<size_t>(j);
        const int32_t parent = m.joint_parent[jj];
        const int32_t child = m.joint_child[jj];
        const int32_t anc = m.joint_ancestor[jj];
        const int32_t nq_j = m.joint_q_start[jj + 1u] - m.joint_q_start[jj];
        const int32_t nd_j = m.joint_qd_start[jj + 1u] - m.joint_qd_start[jj];

        fnv1a_mix_i32_m(h, m.joint_type[jj]);
        fnv1a_mix_i32_m(h, parent < 0 ? -1 : (parent - sp.body_start));
        fnv1a_mix_i32_m(h, child - sp.body_start);
        fnv1a_mix_i32_m(h, anc < 0 ? -1 : (anc - sp.j_start));
        fnv1a_mix_i32_m(h, nq_j);
        fnv1a_mix_i32_m(h, nd_j);
        if (jj < m.joint_d6_linear_count.size()) fnv1a_mix_i32_m(h, m.joint_d6_linear_count[jj]);
        fnv1a_mix_xform_m(h, m.joint_xp[jj]);
        fnv1a_mix_xform_m(h, m.joint_xc[jj]);
        fnv1a_mix_vec3_m(h, m.joint_axis[jj]);
        if (jj < m.joint_rest_q.size()) fnv1a_mix_quat_m(h, m.joint_rest_q[jj]);

        const size_t cb = static_cast<size_t>(child);
        fnv1a_mix_f32_m(h, m.body_mass[cb]);
        fnv1a_mix_vec3_m(h, m.body_inertia[cb]);
        fnv1a_mix_vec3_m(h, m.body_com[cb]);
        if (cb < m.body_gravity_scale.size()) fnv1a_mix_f32_m(h, m.body_gravity_scale[cb]);
        if (cb < m.body_kinematic.size()) fnv1a_mix_i32_m(h, static_cast<int32_t>(m.body_kinematic[cb]));
        if (cb < m.body_linear_damping.size()) fnv1a_mix_f32_m(h, m.body_linear_damping[cb]);
        if (cb < m.body_angular_damping.size()) fnv1a_mix_f32_m(h, m.body_angular_damping[cb]);

        for (int32_t d = m.joint_qd_start[jj]; d < m.joint_qd_start[jj + 1u]; ++d) {
            const size_t dd = static_cast<size_t>(d);
            fnv1a_mix_vec3_m(h, m.solve_axis(d));
            fnv1a_mix_f32_m(h, m.armature[dd]);
            fnv1a_mix_f32_m(h, m.target_ke[dd]);
            fnv1a_mix_f32_m(h, m.target_kd[dd]);
            fnv1a_mix_f32_m(h, m.passive_stiffness[dd]);
            fnv1a_mix_f32_m(h, m.passive_damping[dd]);
            fnv1a_mix_f32_m(h, m.spring_reference[dd]);
            fnv1a_mix_f32_m(h, m.effort_limit[dd]);
            fnv1a_mix_u64_m(h, static_cast<uint64_t>(m.clamps_explicit_drive_effort[dd]));
            fnv1a_mix_f32_m(h, m.velocity_limit[dd]);
        }
    }
    return h == 0ULL ? 1ULL : h;
}

TraceTape trace_articulation_metal_dynamics(
    const ModelData& m,
    const Options& opt,
    int32_t art
) {
    const ArtSpan sp = compute_art_span(m, art);
    if (!art_metal_dynamics_eligible(m, opt, art, sp)) {
        return TraceTape{};
    }
    const int32_t nb = sp.nb;
    const int32_t nq = sp.nq;
    const int32_t nd = sp.nd;
    const int32_t l_stride = nd * nd;

    TraceTape tape;
    TraceTape::Scope scope(tape);

    const uint32_t slot_q = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t slot_qd = tape.add_input_slot("qd", static_cast<uint32_t>(nd));
    const uint32_t slot_tp = tape.add_input_slot("target_pos", static_cast<uint32_t>(nd));
    const uint32_t slot_tv = tape.add_input_slot("target_vel", static_cast<uint32_t>(nd));
    const uint32_t slot_tau = tape.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
    const uint32_t slot_grav = tape.add_input_slot("gravity", 3u);
    const uint32_t slot_dt = tape.add_input_slot("dt", 1u);
    const uint32_t slot_rad = tape.add_input_slot("body_radius", static_cast<uint32_t>(nb));

    const uint32_t out_body_q = tape.add_output_slot("body_q", static_cast<uint32_t>(8 * nb));
    const uint32_t out_body_com = tape.add_output_slot("body_com", static_cast<uint32_t>(4 * nb));
    const uint32_t out_art_origin = tape.add_output_slot("art_origin", 4u);
    const uint32_t out_joint_s = tape.add_output_slot("joint_s", static_cast<uint32_t>(6 * nd));
    const uint32_t out_qd_work = tape.add_output_slot("qd_work", static_cast<uint32_t>(nd));
    const uint32_t out_vhat = tape.add_output_slot("v_hat", static_cast<uint32_t>(nd));
    const uint32_t out_L = tape.add_output_slot("L_ltl", static_cast<uint32_t>(l_stride));
    const uint32_t out_speed = tape.add_output_slot("body_speed", static_cast<uint32_t>(nb));
    const uint32_t out_motion = tape.add_output_slot("body_motion", static_cast<uint32_t>(6 * nb));

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    std::vector<TraceScalar> qd(static_cast<size_t>(nd));
    std::vector<TraceScalar> tp(static_cast<size_t>(nd));
    std::vector<TraceScalar> tv(static_cast<size_t>(nd));
    std::vector<TraceScalar> atau(static_cast<size_t>(nd));
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)] = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
        tp[static_cast<size_t>(i)] = TraceScalar::input(slot_tp, static_cast<uint32_t>(i));
        tv[static_cast<size_t>(i)] = TraceScalar::input(slot_tv, static_cast<uint32_t>(i));
        atau[static_cast<size_t>(i)] = TraceScalar::input(slot_tau, static_cast<uint32_t>(i));
    }
    const Vec3<TraceScalar> gravity(
        TraceScalar::input(slot_grav, 0u),
        TraceScalar::input(slot_grav, 1u),
        TraceScalar::input(slot_grav, 2u));
    const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);
    std::vector<TraceScalar> body_radius(static_cast<size_t>(nb));
    for (int32_t b = 0; b < nb; ++b) {
        body_radius[static_cast<size_t>(b)] = TraceScalar::input(slot_rad, static_cast<uint32_t>(b));
    }

    const TraceScalar zero = ops::zero<TraceScalar>();
    const TraceScalar rel_load = ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));

    std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(nb));
    std::vector<Vec3<TraceScalar>> body_com(static_cast<size_t>(nb));
    std::vector<SpatialVec<TraceScalar>> joint_s(static_cast<size_t>(nd));
    std::vector<SpatialVec<TraceScalar>> body_v(static_cast<size_t>(nb));
    std::vector<SpatialVec<TraceScalar>> body_a(static_cast<size_t>(nb));
    std::vector<SpatialVec<TraceScalar>> body_bias(static_cast<size_t>(nb));
    std::vector<CompositeInertia<TraceScalar>> body_is(static_cast<size_t>(nb));
    std::vector<CompositeInertia<TraceScalar>> body_ic(static_cast<size_t>(nb));
    std::vector<SpatialVec<TraceScalar>> body_ft(static_cast<size_t>(nb));
    std::vector<TraceScalar> tau(static_cast<size_t>(nd), zero);
    std::vector<TraceScalar> drive_k(static_cast<size_t>(nd), zero);
    std::vector<TraceScalar> v_hat(static_cast<size_t>(nd), zero);
    std::vector<TraceScalar> L_art(static_cast<size_t>(l_stride), zero);
    std::vector<TraceScalar> body_speed(static_cast<size_t>(nb), zero);
    std::vector<Vec3<TraceScalar>> body_v_com(static_cast<size_t>(nb), Vec3<TraceScalar>::zero());
    std::vector<Vec3<TraceScalar>> body_va(static_cast<size_t>(nb), Vec3<TraceScalar>::zero());

    std::vector<TraceScalar> qd_work = qd;
    prescale_single_art_velocities(m, opt, art, sp.dof_start, qd_work);

    const Vec3<TraceScalar> origin = forward_kinematics_art<TraceScalar>(
        m, art, q.data(), body_q.data(), body_com.data(), sp.q_start, sp.body_start);

    inverse_dynamics_art<TraceScalar>(
        m, art, q.data(), qd_work.data(), nullptr, gravity, dt_s,
        body_q.data(), body_com.data(), origin,
        joint_s.data(), body_v.data(), body_a.data(), body_bias.data(), body_is.data(),
        false, nullptr, sp.q_start, sp.dof_start, sp.body_start);

    for (int32_t j = sp.j_start; j < sp.j_end; ++j) {
        const int32_t lb = m.joint_child[static_cast<size_t>(j)] - sp.body_start;
        const Vec3<TraceScalar> com_local = body_com[static_cast<size_t>(lb)] - origin;
        const Vec3<TraceScalar> vl = body_v[static_cast<size_t>(lb)].lin;
        const Vec3<TraceScalar> va = body_v[static_cast<size_t>(lb)].ang;
        const Vec3<TraceScalar> v_com = vl + cross(va, com_local);
        body_speed[static_cast<size_t>(lb)] =
            length(v_com) + length(va) * body_radius[static_cast<size_t>(lb)];
        body_v_com[static_cast<size_t>(lb)] = v_com;
        body_va[static_cast<size_t>(lb)] = va;
    }

    compute_tau_art<TraceScalar>(
        m, opt, art, q.data(), qd_work.data(), tp.data(), tv.data(), atau.data(), dt_s,
        body_q.data(), body_com.data(), origin,
        joint_s.data(), body_bias.data(), body_ft.data(), tau.data(), drive_k.data(),
        nullptr, nullptr, nullptr, nullptr,
        sp.q_start, sp.dof_start, sp.body_start, sp.j_start);

    if (nd > 0) {
        std::vector<TraceScalar> H_art(static_cast<size_t>(nd * nd), zero);
        std::vector<TraceScalar> scale(static_cast<size_t>(nd), zero);
        const auto dof_parent = build_art_dof_parent_metal(m, art);

        mass_matrix_art<TraceScalar>(
            m, art, joint_s.data(), body_is.data(), drive_k.data(),
            body_ic.data(), H_art.data(), nullptr,
            sp.dof_start, sp.body_start, sp.j_start);

        equilibrated_reverse_cholesky_sparse_metal<TraceScalar>(
            H_art.data(), L_art.data(), scale.data(), dof_parent, nd, rel_load);

        predictor_art_ltl<TraceScalar>(
            m, art, L_art.data(), body_q.data(), qd_work.data(), tau.data(), v_hat.data(), dt_s,
            sp.dof_start, sp.body_start);
    }

    for (int32_t b = 0; b < nb; ++b) {
        const auto& bq = body_q[static_cast<size_t>(b)];
        const auto& bc = body_com[static_cast<size_t>(b)];
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 0), bq.pos.x.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 1), bq.pos.y.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 2), bq.pos.z.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 3), zero.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 4), bq.rot.x.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 5), bq.rot.y.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 6), bq.rot.z.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * b + 7), bq.rot.w.id);

        tape.record_output(out_body_com, static_cast<uint32_t>(4 * b + 0), bc.x.id);
        tape.record_output(out_body_com, static_cast<uint32_t>(4 * b + 1), bc.y.id);
        tape.record_output(out_body_com, static_cast<uint32_t>(4 * b + 2), bc.z.id);
        tape.record_output(out_body_com, static_cast<uint32_t>(4 * b + 3), zero.id);

        tape.record_output(out_speed, static_cast<uint32_t>(b), body_speed[static_cast<size_t>(b)].id);
        const auto& vc = body_v_com[static_cast<size_t>(b)];
        const auto& wa = body_va[static_cast<size_t>(b)];
        tape.record_output(out_motion, static_cast<uint32_t>(6 * b + 0), vc.x.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * b + 1), vc.y.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * b + 2), vc.z.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * b + 3), wa.x.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * b + 4), wa.y.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * b + 5), wa.z.id);
    }
    tape.record_output(out_art_origin, 0u, origin.x.id);
    tape.record_output(out_art_origin, 1u, origin.y.id);
    tape.record_output(out_art_origin, 2u, origin.z.id);
    tape.record_output(out_art_origin, 3u, zero.id);
    for (int32_t d = 0; d < nd; ++d) {
        const auto& js = joint_s[static_cast<size_t>(d)];
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 0), js.lin.x.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 1), js.lin.y.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 2), js.lin.z.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 3), js.ang.x.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 4), js.ang.y.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 5), js.ang.z.id);
        tape.record_output(out_qd_work, static_cast<uint32_t>(d), qd_work[static_cast<size_t>(d)].id);
        tape.record_output(out_vhat, static_cast<uint32_t>(d), v_hat[static_cast<size_t>(d)].id);
    }
    for (int32_t i = 0; i < l_stride; ++i) {
        tape.record_output(out_L, static_cast<uint32_t>(i), L_art[static_cast<size_t>(i)].id);
    }
    tape.compact_dce();
    return tape;
}

StagedArticulationMetalDynamics trace_articulation_metal_staged_dynamics(
    const ModelData& m,
    const Options& opt,
    int32_t art
) {
    StagedArticulationMetalDynamics plan;
    const ArtSpan sp = compute_art_span(m, art);
    if (!art_metal_dynamics_eligible(m, opt, art, sp) || sp.nd <= 0) {
        return plan;
    }
    const int32_t nb = sp.nb;
    const int32_t nq = sp.nq;
    const int32_t nd = sp.nd;
    const auto dof_parent = build_art_dof_parent_metal(m, art);
    plan.h_l_indices = build_art_hl_indices(dof_parent);
    plan.nq = nq;
    plan.nd = nd;
    plan.nb = nb;
    plan.root_is_free = m.art_root_is_free[static_cast<size_t>(art)] != 0;
    const uint32_t hnz_count = static_cast<uint32_t>(plan.h_l_indices.size());

    // Stage 0: FK -> ID -> Tau -> CRBA (H_nz written in-place to oL, tau in-place to oVHat).
    {
        TraceTape& t0 = plan.stage0_fk_id_crba;
        TraceTape::Scope scope(t0);

        const uint32_t slot_q = t0.add_input_slot("q", static_cast<uint32_t>(nq));
        const uint32_t slot_qd = t0.add_input_slot("qd", static_cast<uint32_t>(nd));
        const uint32_t slot_tp = t0.add_input_slot("target_pos", static_cast<uint32_t>(nd));
        const uint32_t slot_tv = t0.add_input_slot("target_vel", static_cast<uint32_t>(nd));
        const uint32_t slot_tau = t0.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
        const uint32_t slot_grav = t0.add_input_slot("gravity", 3u);
        const uint32_t slot_dt = t0.add_input_slot("dt", 1u);
        const uint32_t slot_rad = t0.add_input_slot("body_radius", static_cast<uint32_t>(nb));

        const uint32_t out_body_q = t0.add_output_slot("body_q", static_cast<uint32_t>(8 * nb));
        const uint32_t out_body_com = t0.add_output_slot("body_com", static_cast<uint32_t>(4 * nb));
        const uint32_t out_art_origin = t0.add_output_slot("art_origin", 4u);
        const uint32_t out_joint_s = t0.add_output_slot("joint_s", static_cast<uint32_t>(6 * nd));
        const uint32_t out_qd_work = t0.add_output_slot("qd_work", static_cast<uint32_t>(nd));
        const uint32_t out_tau = t0.add_output_slot("tau_inplace", static_cast<uint32_t>(nd));
        const uint32_t out_hnz = t0.add_output_slot("H_nz_inplace", hnz_count);
        const uint32_t out_speed = t0.add_output_slot("body_speed", static_cast<uint32_t>(nb));
        const uint32_t out_motion = t0.add_output_slot("body_motion", static_cast<uint32_t>(6 * nb));

        std::vector<TraceScalar> q(static_cast<size_t>(nq));
        for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
        std::vector<TraceScalar> qd(static_cast<size_t>(nd));
        std::vector<TraceScalar> tp(static_cast<size_t>(nd));
        std::vector<TraceScalar> tv(static_cast<size_t>(nd));
        std::vector<TraceScalar> atau(static_cast<size_t>(nd));
        for (int32_t i = 0; i < nd; ++i) {
            qd[static_cast<size_t>(i)] = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
            tp[static_cast<size_t>(i)] = TraceScalar::input(slot_tp, static_cast<uint32_t>(i));
            tv[static_cast<size_t>(i)] = TraceScalar::input(slot_tv, static_cast<uint32_t>(i));
            atau[static_cast<size_t>(i)] = TraceScalar::input(slot_tau, static_cast<uint32_t>(i));
        }
        const Vec3<TraceScalar> gravity(
            TraceScalar::input(slot_grav, 0u),
            TraceScalar::input(slot_grav, 1u),
            TraceScalar::input(slot_grav, 2u));
        const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);
        std::vector<TraceScalar> body_radius(static_cast<size_t>(nb));
        for (int32_t b = 0; b < nb; ++b) {
            body_radius[static_cast<size_t>(b)] = TraceScalar::input(slot_rad, static_cast<uint32_t>(b));
        }

        const TraceScalar zero = ops::zero<TraceScalar>();
        std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(nb));
        std::vector<Vec3<TraceScalar>> body_com(static_cast<size_t>(nb));
        std::vector<SpatialVec<TraceScalar>> joint_s(static_cast<size_t>(nd));
        std::vector<SpatialVec<TraceScalar>> body_v(static_cast<size_t>(nb));
        std::vector<SpatialVec<TraceScalar>> body_a(static_cast<size_t>(nb));
        std::vector<SpatialVec<TraceScalar>> body_bias(static_cast<size_t>(nb));
        std::vector<CompositeInertia<TraceScalar>> body_is(static_cast<size_t>(nb));
        std::vector<CompositeInertia<TraceScalar>> body_ic(static_cast<size_t>(nb));
        std::vector<SpatialVec<TraceScalar>> body_ft(static_cast<size_t>(nb));
        std::vector<TraceScalar> tau(static_cast<size_t>(nd), zero);
        std::vector<TraceScalar> drive_k(static_cast<size_t>(nd), zero);
        std::vector<TraceScalar> H_art(static_cast<size_t>(nd * nd), zero);
        std::vector<TraceScalar> body_speed(static_cast<size_t>(nb), zero);
        std::vector<Vec3<TraceScalar>> body_v_com(static_cast<size_t>(nb), Vec3<TraceScalar>::zero());
        std::vector<Vec3<TraceScalar>> body_va(static_cast<size_t>(nb), Vec3<TraceScalar>::zero());

        std::vector<TraceScalar> qd_work = qd;
        prescale_single_art_velocities(m, opt, art, sp.dof_start, qd_work);

        const Vec3<TraceScalar> origin = forward_kinematics_art<TraceScalar>(
            m, art, q.data(), body_q.data(), body_com.data(), sp.q_start, sp.body_start);

        inverse_dynamics_art<TraceScalar>(
            m, art, q.data(), qd_work.data(), nullptr, gravity, dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_v.data(), body_a.data(), body_bias.data(), body_is.data(),
            false, nullptr, sp.q_start, sp.dof_start, sp.body_start);

        for (int32_t j = sp.j_start; j < sp.j_end; ++j) {
            const int32_t lb = m.joint_child[static_cast<size_t>(j)] - sp.body_start;
            const Vec3<TraceScalar> com_local = body_com[static_cast<size_t>(lb)] - origin;
            const Vec3<TraceScalar> vl = body_v[static_cast<size_t>(lb)].lin;
            const Vec3<TraceScalar> va = body_v[static_cast<size_t>(lb)].ang;
            const Vec3<TraceScalar> v_com = vl + cross(va, com_local);
            body_speed[static_cast<size_t>(lb)] =
                length(v_com) + length(va) * body_radius[static_cast<size_t>(lb)];
            body_v_com[static_cast<size_t>(lb)] = v_com;
            body_va[static_cast<size_t>(lb)] = va;
        }

        compute_tau_art<TraceScalar>(
            m, opt, art, q.data(), qd_work.data(), tp.data(), tv.data(), atau.data(), dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_bias.data(), body_ft.data(), tau.data(), drive_k.data(),
            nullptr, nullptr, nullptr, nullptr,
            sp.q_start, sp.dof_start, sp.body_start, sp.j_start);

        mass_matrix_art<TraceScalar>(
            m, art, joint_s.data(), body_is.data(), drive_k.data(),
            body_ic.data(), H_art.data(), nullptr,
            sp.dof_start, sp.body_start, sp.j_start);

        for (int32_t b = 0; b < nb; ++b) {
            const auto& bq = body_q[static_cast<size_t>(b)];
            const auto& bc = body_com[static_cast<size_t>(b)];
            t0.record_output(out_body_q, static_cast<uint32_t>(8 * b + 0), bq.pos.x.id);
            t0.record_output(out_body_q, static_cast<uint32_t>(8 * b + 1), bq.pos.y.id);
            t0.record_output(out_body_q, static_cast<uint32_t>(8 * b + 2), bq.pos.z.id);
            t0.record_output(out_body_q, static_cast<uint32_t>(8 * b + 3), zero.id);
            t0.record_output(out_body_q, static_cast<uint32_t>(8 * b + 4), bq.rot.x.id);
            t0.record_output(out_body_q, static_cast<uint32_t>(8 * b + 5), bq.rot.y.id);
            t0.record_output(out_body_q, static_cast<uint32_t>(8 * b + 6), bq.rot.z.id);
            t0.record_output(out_body_q, static_cast<uint32_t>(8 * b + 7), bq.rot.w.id);

            t0.record_output(out_body_com, static_cast<uint32_t>(4 * b + 0), bc.x.id);
            t0.record_output(out_body_com, static_cast<uint32_t>(4 * b + 1), bc.y.id);
            t0.record_output(out_body_com, static_cast<uint32_t>(4 * b + 2), bc.z.id);
            t0.record_output(out_body_com, static_cast<uint32_t>(4 * b + 3), zero.id);

            t0.record_output(out_speed, static_cast<uint32_t>(b), body_speed[static_cast<size_t>(b)].id);
            const auto& vc = body_v_com[static_cast<size_t>(b)];
            const auto& wa = body_va[static_cast<size_t>(b)];
            t0.record_output(out_motion, static_cast<uint32_t>(6 * b + 0), vc.x.id);
            t0.record_output(out_motion, static_cast<uint32_t>(6 * b + 1), vc.y.id);
            t0.record_output(out_motion, static_cast<uint32_t>(6 * b + 2), vc.z.id);
            t0.record_output(out_motion, static_cast<uint32_t>(6 * b + 3), wa.x.id);
            t0.record_output(out_motion, static_cast<uint32_t>(6 * b + 4), wa.y.id);
            t0.record_output(out_motion, static_cast<uint32_t>(6 * b + 5), wa.z.id);
        }
        t0.record_output(out_art_origin, 0u, origin.x.id);
        t0.record_output(out_art_origin, 1u, origin.y.id);
        t0.record_output(out_art_origin, 2u, origin.z.id);
        t0.record_output(out_art_origin, 3u, zero.id);
        for (int32_t d = 0; d < nd; ++d) {
            const auto& js = joint_s[static_cast<size_t>(d)];
            t0.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 0), js.lin.x.id);
            t0.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 1), js.lin.y.id);
            t0.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 2), js.lin.z.id);
            t0.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 3), js.ang.x.id);
            t0.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 4), js.ang.y.id);
            t0.record_output(out_joint_s, static_cast<uint32_t>(6 * d + 5), js.ang.z.id);
            t0.record_output(out_qd_work, static_cast<uint32_t>(d), qd_work[static_cast<size_t>(d)].id);
            t0.record_output(out_tau, static_cast<uint32_t>(d), tau[static_cast<size_t>(d)].id);
        }
        for (uint32_t k = 0; k < hnz_count; ++k) {
            t0.record_output(out_hnz, k, H_art[plan.h_l_indices[k]].id);
        }
        t0.compact_dce();
    }

    // Stage 1: Sparse Reverse Equilibrated Cholesky + Predictor (in place over oL and oVHat).
    {
        TraceTape& t1 = plan.stage1_cholesky_predict;
        TraceTape::Scope scope(t1);

        const uint32_t slot_hnz = t1.add_input_slot("H_nz", hnz_count);
        const uint32_t slot_tau = t1.add_input_slot("tau", static_cast<uint32_t>(nd));
        const uint32_t slot_qdw = t1.add_input_slot("qd_work", static_cast<uint32_t>(nd));
        const uint32_t slot_bq0 = t1.add_input_slot("body_q_root", 8u);
        const uint32_t slot_dt = t1.add_input_slot("dt", 1u);

        const uint32_t out_lnz = t1.add_output_slot("L_nz", hnz_count);
        const uint32_t out_vhat = t1.add_output_slot("v_hat", static_cast<uint32_t>(nd));

        const TraceScalar zero = ops::zero<TraceScalar>();
        const TraceScalar rel_load = ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));
        const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);

        std::vector<TraceScalar> H_art(static_cast<size_t>(nd * nd), zero);
        for (uint32_t k = 0; k < hnz_count; ++k) {
            H_art[plan.h_l_indices[k]] = TraceScalar::input(slot_hnz, k);
        }
        std::vector<TraceScalar> tau(static_cast<size_t>(nd));
        std::vector<TraceScalar> qd_work(static_cast<size_t>(nd));
        for (int32_t d = 0; d < nd; ++d) {
            tau[static_cast<size_t>(d)] = TraceScalar::input(slot_tau, static_cast<uint32_t>(d));
            qd_work[static_cast<size_t>(d)] = TraceScalar::input(slot_qdw, static_cast<uint32_t>(d));
        }
        std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(nb));
        if (sp.nb == 1 && plan.root_is_free) {
            body_q[0].pos = Vec3<TraceScalar>(
                TraceScalar::input(slot_bq0, 0u), TraceScalar::input(slot_bq0, 1u), TraceScalar::input(slot_bq0, 2u));
            body_q[0].rot = Quat<TraceScalar>(
                TraceScalar::input(slot_bq0, 4u), TraceScalar::input(slot_bq0, 5u),
                TraceScalar::input(slot_bq0, 6u), TraceScalar::input(slot_bq0, 7u));
        }

        std::vector<TraceScalar> L_art(static_cast<size_t>(nd * nd), zero);
        std::vector<TraceScalar> scale(static_cast<size_t>(nd), zero);
        std::vector<TraceScalar> v_hat(static_cast<size_t>(nd), zero);

        equilibrated_reverse_cholesky_sparse_metal<TraceScalar>(
            H_art.data(), L_art.data(), scale.data(), dof_parent, nd, rel_load);

        predictor_art_ltl<TraceScalar>(
            m, art, L_art.data(), body_q.data(), qd_work.data(), tau.data(), v_hat.data(), dt_s,
            sp.dof_start, sp.body_start);

        for (uint32_t k = 0; k < hnz_count; ++k) {
            t1.record_output(out_lnz, k, L_art[plan.h_l_indices[k]].id);
        }
        for (int32_t d = 0; d < nd; ++d) {
            t1.record_output(out_vhat, static_cast<uint32_t>(d), v_hat[static_cast<size_t>(d)].id);
        }
        t1.compact_dce();
    }
    return plan;
}

std::string emit_metal_articulation_dynamics_kernel(
    const TraceTape& tape,
    const std::string& kernel_name,
    uint32_t nq_world,
    uint32_t nd_world,
    uint32_t nb_world,
    uint32_t na_world,
    uint32_t l_stride_world
) {
    const auto& out_slots = tape.output_slots();
    if (!metal_tape_inputs_fit(tape, 8u) || (out_slots.size() != 8u && out_slots.size() != 9u)) {
        return "";
    }
    const bool has_motion_out = (out_slots.size() == 9u);
    const std::string fn = sanitize_ident(kernel_name, "steel_baked_art_dyn");
    std::ostringstream os;
    os << "// Generated by SteelRefTools (Metal per-articulation-class parallel dynamics kernel)\n"
       << "#include <metal_stdlib>\n"
       << "using namespace metal;\n\n";
    emit_metal_math_helpers(os, tape);
    emit_art_params_and_preamble(os, fn, nq_world, nd_world, nb_world, na_world, l_stride_world, true);

    const std::vector<std::string> in_exprs = {
        "q", "qd", "tp", "tv", "atau", "grav", "dtArr", "rad"
    };
    std::vector<std::string> out_exprs = {
        "oBodyQ", "oBodyCom", "oArtOrigin", "oJointS", "oQdWork", "oVHat", "oL", "oSpeed"
    };
    if (has_motion_out) out_exprs.push_back("oMotion");

    emit_metal_ssa_body(
        os, tape, in_exprs, "    ", out_exprs,
        6u, "P.refreshMass != 0u", "",
        has_motion_out ? 8u : UINT32_MAX,
        has_motion_out ? "P.predictContacts != 0u" : nullptr,
        6u);
    os << "}\n";
    return os.str();
}

std::string emit_metal_articulation_staged_dynamics_kernels(
    const StagedArticulationMetalDynamics& plan,
    const std::string& prefix,
    uint32_t nq_world,
    uint32_t nd_world,
    uint32_t nb_world,
    uint32_t na_world,
    uint32_t l_stride_world
) {
    if (plan.stage0_fk_id_crba.outputs().empty() || plan.stage1_cholesky_predict.outputs().empty() ||
        plan.h_l_indices.empty()) {
        return "";
    }
    const std::string pfx = sanitize_ident(prefix, "steel_staged_art");
    bool need_expm1 = false, need_log1p = false;
    scan_metal_math_helpers(plan.stage0_fk_id_crba, need_expm1, need_log1p);
    scan_metal_math_helpers(plan.stage1_cholesky_predict, need_expm1, need_log1p);

    std::ostringstream os;
    os << "// Generated by SteelRefTools (Metal in-place 2-stage fissioned articulation dynamics)\n"
       << "#include <metal_stdlib>\n"
       << "using namespace metal;\n\n";
    if (need_expm1) {
        os << "static inline float steel_expm1(float x) {\n"
           << "    return (fabs(x) < 1e-4f) ? (x + 0.5f * x * x + (1.0f / 6.0f) * x * x * x) : (exp(x) - 1.0f);\n"
           << "}\n\n";
    }
    if (need_log1p) {
        os << "static inline float steel_log1p(float x) {\n"
           << "    return (fabs(x) < 1e-4f) ? (x - 0.5f * x * x + (1.0f / 3.0f) * x * x * x) : log(1.0f + x);\n"
           << "}\n\n";
    }

    emit_art_params_and_preamble(
        os, pfx + "_stage0", nq_world, nd_world, nb_world, na_world, l_stride_world, true);
    {
        const std::vector<std::string> in0 = {
            "q", "qd", "tp", "tv", "atau", "grav", "dtArr", "rad"
        };
        const std::vector<std::string> out0 = {
            "oBodyQ", "oBodyCom", "oArtOrigin", "oJointS", "oQdWork", "oVHat", "oL", "oSpeed", "oMotion"
        };
        std::vector<std::vector<uint32_t>> out0_remap(9u);
        out0_remap[6u] = plan.h_l_indices;
        emit_metal_ssa_body(
            os, plan.stage0_fk_id_crba, in0, "    ", out0,
            6u, "P.refreshMass != 0u", "s0_",
            8u, "P.predictContacts != 0u",
            UINT32_MAX, &out0_remap, true);
    }
    os << "}\n\n";

    emit_art_params_and_preamble(
        os, pfx + "_stage1", nq_world, nd_world, nb_world, na_world, l_stride_world, false);
    {
        const std::vector<std::string> in1 = {
            "oL", "oVHat", "oQdWork", "oBodyQ", "dtArr"
        };
        const std::vector<std::string> out1 = {
            "oL", "oVHat"
        };
        std::vector<std::vector<uint32_t>> in1_remap(5u);
        in1_remap[0u] = plan.h_l_indices;
        std::vector<std::vector<uint32_t>> out1_remap(2u);
        out1_remap[0u] = plan.h_l_indices;
        emit_metal_ssa_body(
            os, plan.stage1_cholesky_predict, in1, "    ", out1,
            0u, "P.refreshMass != 0u", "s1_",
            UINT32_MAX, nullptr,
            0u, &out1_remap, false, &in1_remap);
    }
    os << "}\n";
    return os.str();
}

std::string emit_metal_sparse_response_helpers(
    const ModelData& m,
    int32_t world
) {
    const WorldSpan span = compute_world_span(m, world);
    if (!span.valid || span.art_end <= span.art_start) return "";
    const int32_t na = span.art_end - span.art_start;

    struct SparsityClass {
        int32_t nd = 0;
        std::vector<int32_t> dof_parent;
    };
    std::vector<SparsityClass> classes;
    std::vector<int32_t> art_class(static_cast<size_t>(na), 0);
    int32_t max_art_nd = 0;

    for (int32_t la = 0; la < na; ++la) {
        const int32_t art = span.art_start + la;
        const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];
        if (nd > 48) return "";
        if (nd > max_art_nd) max_art_nd = nd;
        auto dp = build_art_dof_parent_metal(m, art);
        int32_t found = -1;
        for (size_t c = 0; c < classes.size(); ++c) {
            if (classes[c].nd == nd && classes[c].dof_parent == dp) {
                found = static_cast<int32_t>(c);
                break;
            }
        }
        if (found < 0) {
            found = static_cast<int32_t>(classes.size());
            classes.push_back(SparsityClass{nd, std::move(dp)});
            if (classes.size() > 16u) return "";
        }
        art_class[static_cast<size_t>(la)] = found;
    }
    if (max_art_nd <= 0) return "";

    std::ostringstream os;
    os << "// Auto-generated by SteelRefTools: static ancestor-tree sparse steel_response helpers\n"
       << "#include <metal_stdlib>\n"
       << "using namespace metal;\n"
       << "#define STEEL_COMPILED_SPARSE_RESPONSE 1\n"
       << "#define STEEL_COMPILED_NA_PER_WORLD " << na << "\n"
       << "#define STEEL_COMPILED_MAX_ART_DOF " << std::max(1, max_art_nd) << "\n\n";

    if (classes.size() > 1u) {
        os << "constant uchar kSteelCompiledArtSparsityClass[" << na << "] = { ";
        for (int32_t la = 0; la < na; ++la) {
            if (la > 0) os << ", ";
            os << art_class[static_cast<size_t>(la)];
        }
        os << " };\n\n";
    }

    auto emit_class_backsolve = [&](const SparsityClass& sc, const char* pad) {
        const int32_t n = sc.nd;
        os << pad << "int firstNz = " << n << ";\n";
        for (int32_t r = n - 1; r >= 0; --r) {
            os << pad << "if (y[" << r << "] != 0.0f) {\n"
               << pad << "    firstNz = " << r << ";\n"
               << pad << "    const float yr = y[" << r << "] / L[" << (r * n + r) << "];\n"
               << pad << "    y[" << r << "] = yr;\n";
            for (int32_t p = sc.dof_parent[static_cast<size_t>(r)]; p >= 0;
                 p = sc.dof_parent[static_cast<size_t>(p)]) {
                os << pad << "    y[" << p << "] = fma(-L[" << (r * n + p) << "], yr, y[" << p << "]);\n";
            }
            os << pad << "}\n";
        }
        os << pad << "return firstNz;\n";
    };

    auto emit_class_fwsolve = [&](const SparsityClass& sc, const char* pad) {
        const int32_t n = sc.nd;
        for (int32_t r = 0; r < n; ++r) {
            os << pad << "if (" << r << " >= firstNz) {\n"
               << pad << "    float sv = y[" << r << "];\n";
            std::vector<int32_t> anc;
            for (int32_t p = sc.dof_parent[static_cast<size_t>(r)]; p >= 0;
                 p = sc.dof_parent[static_cast<size_t>(p)]) {
                anc.push_back(p);
            }
            std::reverse(anc.begin(), anc.end());
            for (int32_t p : anc) {
                os << pad << "    sv = fma(-L[" << (r * n + p) << "], y[" << p << "], sv);\n";
            }
            os << pad << "    y[" << r << "] = sv / L[" << (r * n + r) << "];\n"
               << pad << "}\n";
        }
    };

    auto emit_class_backsolve_pair = [&](const SparsityClass& sc, const char* pad) {
        const int32_t n = sc.nd;
        os << pad << "float tc = 0.0f;\n";
        for (int32_t r = n - 1; r >= 0; --r) {
            os << pad << "if (y[" << r << "] != 0.0f || yNext[" << r << "] != 0.0f) {\n"
               << pad << "    const float invL = 1.0f / L[" << (r * n + r) << "];\n"
               << pad << "    const float yr = y[" << r << "] * invL;\n"
               << pad << "    const float yn = yNext[" << r << "] * invL;\n"
               << pad << "    y[" << r << "] = yr; yNext[" << r << "] = yn;\n"
               << pad << "    tc = fma(yr, yn, tc);\n";
            for (int32_t p = sc.dof_parent[static_cast<size_t>(r)]; p >= 0;
                 p = sc.dof_parent[static_cast<size_t>(p)]) {
                os << pad << "    { const float lrk = L[" << (r * n + p) << "]; y[" << p
                   << "] = fma(-lrk, yr, y[" << p << "]); yNext[" << p
                   << "] = fma(-lrk, yn, yNext[" << p << "]); }\n";
            }
            os << pad << "}\n";
        }
        os << pad << "return tc;\n";
    };

    os << "static inline int steel_compiled_sparse_backsolve(int art, const device float* L, thread float* y) {\n";
    if (classes.size() == 1u) {
        os << "    (void)art;\n";
        emit_class_backsolve(classes[0], "    ");
    } else {
        os << "    const uchar cls = kSteelCompiledArtSparsityClass[art % STEEL_COMPILED_NA_PER_WORLD];\n"
           << "    switch (cls) {\n";
        for (size_t c = 0; c < classes.size(); ++c) {
            os << "    case " << c << ": {\n";
            emit_class_backsolve(classes[c], "        ");
            os << "    }\n";
        }
        os << "    default: return 0;\n    }\n";
    }
    os << "}\n\n";

    os << "static inline void steel_compiled_sparse_fwsolve(int art, const device float* L, thread float* y, int firstNz) {\n";
    if (classes.size() == 1u) {
        os << "    (void)art;\n";
        emit_class_fwsolve(classes[0], "    ");
    } else {
        os << "    const uchar cls = kSteelCompiledArtSparsityClass[art % STEEL_COMPILED_NA_PER_WORLD];\n"
           << "    switch (cls) {\n";
        for (size_t c = 0; c < classes.size(); ++c) {
            os << "    case " << c << ": {\n";
            emit_class_fwsolve(classes[c], "        ");
            os << "        break;\n    }\n";
        }
        os << "    default: break;\n    }\n";
    }
    os << "}\n\n";

    os << "static inline float steel_compiled_sparse_backsolve_pair(int art, const device float* L, thread float* y, thread float* yNext) {\n";
    if (classes.size() == 1u) {
        os << "    (void)art;\n";
        emit_class_backsolve_pair(classes[0], "    ");
    } else {
        os << "    const uchar cls = kSteelCompiledArtSparsityClass[art % STEEL_COMPILED_NA_PER_WORLD];\n"
           << "    switch (cls) {\n";
        for (size_t c = 0; c < classes.size(); ++c) {
            os << "    case " << c << ": {\n";
            emit_class_backsolve_pair(classes[c], "        ");
            os << "    }\n";
        }
        os << "    default: return 0.0f;\n    }\n";
    }
    os << "}\n\n";

    return os.str();
}

}  // namespace steel_ref
