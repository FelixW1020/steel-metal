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
    const char* guarded_out_cond2 = nullptr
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
    const bool eager_outs = !out_exprs.empty();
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
            if (const char* cond = slot_guard_cond(out.slot)) {
                os << indent << "if (" << cond << ") "
                   << out_exprs[out.slot] << "[" << out.index << "] = " << ref_scalar(nid) << ";\n";
            } else {
                os << indent << out_exprs[out.slot] << "[" << out.index << "] = "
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
                    os << input_exprs[n.input_slot] << "[" << n.input_index << "]";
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

    // Emit constant outputs once at the end.
    if (eager_outs) {
        for (size_t oi : final_outputs) {
            const auto& out = outputs[oi];
            if (out.slot < out_exprs.size() && !out_exprs[out.slot].empty() &&
                out.node_id < nodes.size() && nodes[out.node_id].op == TraceOp::Const) {
                if (const char* cond = slot_guard_cond(out.slot)) {
                    os << indent << "if (" << cond << ") "
                       << out_exprs[out.slot] << "[" << out.index << "] = " << ref_scalar(out.node_id) << ";\n";
                } else {
                    os << indent << out_exprs[out.slot] << "[" << out.index << "] = "
                       << ref_scalar(out.node_id) << ";\n";
                }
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
    // GPU registers before CRBA and reverse Cholesky execute.
    emit_metal_ssa_body(
        os, tape, in_exprs, "    ", out_exprs,
        6u, "P.refreshMass != 0u", "",
        has_motion_out ? 8u : UINT32_MAX,
        has_motion_out ? "P.predictContacts != 0u" : nullptr);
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

}  // namespace steel_ref
