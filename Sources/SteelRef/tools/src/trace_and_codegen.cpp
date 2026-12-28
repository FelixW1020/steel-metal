// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/tools/articulation_baker.hpp"
#include "steel_ref/tools/codegen.hpp"
#include "steel_ref/tools/trace_scalar.hpp"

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

inline int op_arity(TraceOp op) noexcept {
    switch (op) {
        case TraceOp::Const:
        case TraceOp::Input:
        case TraceOp::CallResult:
        case TraceOp::LoopResult:
            return 0;
        case TraceOp::Neg:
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
        case TraceOp::Not:
            return 1;
        case TraceOp::Select:
            return 3;
        default:
            return 2;
    }
}

template <typename F>
void evaluate_tape_impl(
    const TraceTape& tape,
    const F* const* inputs,
    F* const* outputs,
    const TraceCallHandler& call_handler
) {
    const auto& nodes = tape.nodes();
    const auto& calls = tape.calls();
    const auto& loops = tape.loops();

    std::vector<F> val(nodes.size(), F(0));
    std::vector<uint8_t> call_done(calls.size(), 0);
    std::vector<std::vector<F>> call_results(calls.size());
    std::vector<uint8_t> loop_done(loops.size(), 0);
    std::vector<std::vector<F>> loop_results(loops.size());

    for (size_t i = 0; i < nodes.size(); ++i) {
        const TraceNode& n = nodes[i];
        switch (n.op) {
            case TraceOp::Const:
                val[i] = static_cast<F>(n.imm);
                break;
            case TraceOp::Input:
                val[i] = inputs[n.input_slot][n.input_index];
                break;
            case TraceOp::Add:
                val[i] = val[n.a] + val[n.b];
                break;
            case TraceOp::Sub:
                val[i] = val[n.a] - val[n.b];
                break;
            case TraceOp::Mul:
                val[i] = val[n.a] * val[n.b];
                break;
            case TraceOp::Div:
                val[i] = val[n.a] / val[n.b];
                break;
            case TraceOp::Neg:
                val[i] = -val[n.a];
                break;
            case TraceOp::Sqrt:
                val[i] = std::sqrt(val[n.a]);
                break;
            case TraceOp::Rsqrt:
                val[i] = static_cast<F>(1) / std::sqrt(val[n.a]);
                break;
            case TraceOp::Abs:
                val[i] = std::fabs(val[n.a]);
                break;
            case TraceOp::Sin:
                val[i] = std::sin(val[n.a]);
                break;
            case TraceOp::Cos:
                val[i] = std::cos(val[n.a]);
                break;
            case TraceOp::Atan2:
                val[i] = std::atan2(val[n.a], val[n.b]);
                break;
            case TraceOp::Exp:
                val[i] = std::exp(val[n.a]);
                break;
            case TraceOp::Expm1:
                val[i] = std::expm1(val[n.a]);
                break;
            case TraceOp::Log:
                val[i] = std::log(val[n.a]);
                break;
            case TraceOp::Log1p:
                val[i] = std::log1p(val[n.a]);
                break;
            case TraceOp::Pow:
                val[i] = std::pow(val[n.a], val[n.b]);
                break;
            case TraceOp::Floor:
                val[i] = std::floor(val[n.a]);
                break;
            case TraceOp::Ceil:
                val[i] = std::ceil(val[n.a]);
                break;
            case TraceOp::Min:
                val[i] = val[n.a] < val[n.b] ? val[n.a] : val[n.b];
                break;
            case TraceOp::Max:
                val[i] = val[n.a] > val[n.b] ? val[n.a] : val[n.b];
                break;
            case TraceOp::CmpLt:
                val[i] = (val[n.a] < val[n.b]) ? F(1) : F(0);
                break;
            case TraceOp::CmpLe:
                val[i] = (val[n.a] <= val[n.b]) ? F(1) : F(0);
                break;
            case TraceOp::CmpGt:
                val[i] = (val[n.a] > val[n.b]) ? F(1) : F(0);
                break;
            case TraceOp::CmpGe:
                val[i] = (val[n.a] >= val[n.b]) ? F(1) : F(0);
                break;
            case TraceOp::CmpEq:
                val[i] = (val[n.a] == val[n.b]) ? F(1) : F(0);
                break;
            case TraceOp::CmpNe:
                val[i] = (val[n.a] != val[n.b]) ? F(1) : F(0);
                break;
            case TraceOp::And:
                val[i] = ((val[n.a] != F(0)) && (val[n.b] != F(0))) ? F(1) : F(0);
                break;
            case TraceOp::Or:
                val[i] = ((val[n.a] != F(0)) || (val[n.b] != F(0))) ? F(1) : F(0);
                break;
            case TraceOp::Not:
                val[i] = (val[n.a] == F(0)) ? F(1) : F(0);
                break;
            case TraceOp::Select:
                val[i] = (val[n.a] != F(0)) ? val[n.b] : val[n.c];
                break;
            case TraceOp::CallResult: {
                const uint32_t cid = n.a;
                const uint32_t ridx = n.b;
                if (cid < calls.size()) {
                    if (!call_done[cid]) {
                        const TraceCall& call = calls[cid];
                        std::vector<double> dargs(call.args.size(), 0.0);
                        for (size_t k = 0; k < call.args.size(); ++k) {
                            dargs[k] = static_cast<double>(val[call.args[k]]);
                        }
                        std::vector<double> douts(call.output_count, 0.0);
                        if (call_handler) {
                            call_handler(call.callee, dargs.data(), dargs.size(), douts.data(), douts.size());
                        }
                        call_results[cid].resize(call.output_count, F(0));
                        for (size_t k = 0; k < call.output_count; ++k) {
                            call_results[cid][k] = static_cast<F>(douts[k]);
                        }
                        call_done[cid] = 1;
                    }
                    if (ridx < call_results[cid].size()) {
                        val[i] = call_results[cid][ridx];
                    }
                }
                break;
            }
            case TraceOp::LoopResult: {
                const uint32_t lid = n.a;
                const uint32_t sidx = n.b;
                if (lid < loops.size()) {
                    if (!loop_done[lid]) {
                        const TraceLoop& lp = loops[lid];
                        const size_t k_state = lp.init_state.size();
                        std::vector<F> st(k_state, F(0));
                        std::vector<F> next_st(k_state, F(0));
                        for (size_t k = 0; k < k_state; ++k) {
                            st[k] = val[lp.init_state[k]];
                        }
                        std::vector<F> inv(lp.invariant_inputs.size(), F(0));
                        for (size_t k = 0; k < lp.invariant_inputs.size(); ++k) {
                            inv[k] = val[lp.invariant_inputs[k]];
                        }
                        uint32_t trips = lp.iter_count;
                        if (lp.trip_count_input_slot != UINT32_MAX &&
                            inputs != nullptr &&
                            inputs[lp.trip_count_input_slot] != nullptr) {
                            const double raw_t = static_cast<double>(
                                inputs[lp.trip_count_input_slot][lp.trip_count_input_index]);
                            trips = raw_t > 0.0 ? static_cast<uint32_t>(raw_t + 0.5) : 0u;
                        }
                        const F dummy = F(0);
                        if (lp.body) {
                            for (uint32_t it = 0; it < trips; ++it) {
                                const F* b_ins[2] = {
                                    k_state > 0 ? st.data() : &dummy,
                                    !inv.empty() ? inv.data() : &dummy,
                                };
                                F* b_outs[1] = {
                                    k_state > 0 ? next_st.data() : nullptr,
                                };
                                evaluate_tape_impl<F>(*lp.body, b_ins, b_outs, call_handler);
                                st.swap(next_st);
                            }
                        }
                        loop_results[lid] = std::move(st);
                        loop_done[lid] = 1;
                    }
                    if (sidx < loop_results[lid].size()) {
                        val[i] = loop_results[lid][sidx];
                    }
                }
                break;
            }
        }
    }
    for (const auto& out : tape.outputs()) {
        if (outputs != nullptr && outputs[out.slot] != nullptr) {
            outputs[out.slot][out.index] = val[out.node_id];
        }
    }
}

std::string format_literal(double v, bool single_precision) {
    if (v == 0.0) {
        return single_precision ? "0.0f" : "0.0";
    }
    if (!std::isfinite(v)) {
        if (std::isnan(v)) return single_precision ? "NAN" : "static_cast<double>(NAN)";
        return v > 0.0 ? (single_precision ? "INFINITY" : "static_cast<double>(INFINITY)")
                       : (single_precision ? "-INFINITY" : "static_cast<double>(-INFINITY)");
    }
    char buf[64];
    if (single_precision) {
        const float fv = static_cast<float>(v);
        std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(fv));
    } else {
        std::snprintf(buf, sizeof(buf), "%.17g", v);
    }
    std::string s(buf);
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        s += ".0";
    }
    if (single_precision) {
        s += 'f';
    }
    return s;
}

std::string sanitize_ident(const std::string& raw, const std::string& fallback) {
    if (raw.empty()) return fallback;
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (std::isalnum(c) || c == '_') {
            if (i == 0 && std::isdigit(c)) out.push_back('_');
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    return out.empty() ? fallback : out;
}

std::string math_fn_name(TraceOp op, CodegenTarget target, bool single_precision) {
    const bool use_f = single_precision;
    switch (target) {
        case CodegenTarget::Cpp20:
            switch (op) {
                case TraceOp::Sqrt: return "std::sqrt";
                case TraceOp::Abs: return "std::fabs";
                case TraceOp::Sin: return "std::sin";
                case TraceOp::Cos: return "std::cos";
                case TraceOp::Atan2: return "std::atan2";
                case TraceOp::Exp: return "std::exp";
                case TraceOp::Expm1: return "std::expm1";
                case TraceOp::Log: return "std::log";
                case TraceOp::Log1p: return "std::log1p";
                case TraceOp::Pow: return "std::pow";
                case TraceOp::Floor: return "std::floor";
                case TraceOp::Ceil: return "std::ceil";
                default: return "";
            }
        case CodegenTarget::MetalSL:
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
        case CodegenTarget::Cuda:
            switch (op) {
                case TraceOp::Sqrt: return use_f ? "sqrtf" : "sqrt";
                case TraceOp::Rsqrt: return use_f ? "rsqrtf" : "rsqrt";
                case TraceOp::Abs: return use_f ? "fabsf" : "fabs";
                case TraceOp::Sin: return use_f ? "sinf" : "sin";
                case TraceOp::Cos: return use_f ? "cosf" : "cos";
                case TraceOp::Atan2: return use_f ? "atan2f" : "atan2";
                case TraceOp::Exp: return use_f ? "expf" : "exp";
                case TraceOp::Expm1: return use_f ? "expm1f" : "expm1";
                case TraceOp::Log: return use_f ? "logf" : "log";
                case TraceOp::Log1p: return use_f ? "log1pf" : "log1p";
                case TraceOp::Pow: return use_f ? "powf" : "pow";
                case TraceOp::Floor: return use_f ? "floorf" : "floor";
                case TraceOp::Ceil: return use_f ? "ceilf" : "ceil";
                default: return "";
            }
        case CodegenTarget::Cpp20Simd:
            switch (op) {
                case TraceOp::Sqrt: return "s_sqrt";
                case TraceOp::Abs: return "s_abs";
                case TraceOp::Sin: return "s_sin";
                case TraceOp::Cos: return "s_cos";
                case TraceOp::Atan2: return "s_atan2";
                case TraceOp::Exp: return "s_exp";
                case TraceOp::Expm1: return "s_expm1";
                case TraceOp::Log: return "s_log";
                case TraceOp::Log1p: return "s_log1p";
                case TraceOp::Pow: return "s_pow";
                case TraceOp::Floor: return "s_floor";
                case TraceOp::Ceil: return "s_ceil";
                default: return "";
            }
    }
    return "";
}

void compute_liveness(
    const TraceTape& tape,
    std::vector<uint8_t>& live,
    std::vector<uint8_t>& in_used,
    bool& need_expm1,
    bool& need_log1p
) {
    const auto& nodes = tape.nodes();
    const auto& calls = tape.calls();
    const auto& loops = tape.loops();
    const auto& outputs = tape.outputs();

    live.assign(nodes.size(), 0);
    for (const auto& out : outputs) {
        if (out.node_id < nodes.size()) live[out.node_id] = 1;
    }

    std::vector<uint8_t> call_live(calls.size(), 0);
    std::vector<uint8_t> loop_live(loops.size(), 0);

    for (size_t i = nodes.size(); i > 0; --i) {
        const size_t idx = i - 1;
        if (!live[idx]) continue;
        const TraceNode& n = nodes[idx];
        if (n.op == TraceOp::CallResult) {
            if (n.a < calls.size() && !call_live[n.a]) {
                call_live[n.a] = 1;
                for (uint32_t arg : calls[n.a].args) {
                    if (arg < nodes.size()) live[arg] = 1;
                }
            }
            continue;
        }
        if (n.op == TraceOp::LoopResult) {
            if (n.a < loops.size() && !loop_live[n.a]) {
                loop_live[n.a] = 1;
                for (uint32_t s : loops[n.a].init_state) {
                    if (s < nodes.size()) live[s] = 1;
                }
                for (uint32_t inv : loops[n.a].invariant_inputs) {
                    if (inv < nodes.size()) live[inv] = 1;
                }
            }
            continue;
        }
        const int arity = op_arity(n.op);
        if (arity >= 1) live[n.a] = 1;
        if (arity >= 2) live[n.b] = 1;
        if (arity >= 3) live[n.c] = 1;
    }

    in_used.assign(tape.input_slots().size(), 0);
    need_expm1 = false;
    need_log1p = false;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (!live[i]) continue;
        const TraceNode& n = nodes[i];
        if (n.op == TraceOp::Input && n.input_slot < in_used.size()) in_used[n.input_slot] = 1;
        if (n.op == TraceOp::Expm1) need_expm1 = true;
        if (n.op == TraceOp::Log1p) need_log1p = true;
    }
    for (size_t l = 0; l < loops.size(); ++l) {
        if (!loop_live[l]) continue;
        if (loops[l].trip_count_input_slot < in_used.size()) {
            in_used[loops[l].trip_count_input_slot] = 1;
        }
        if (loops[l].body) {
            std::vector<uint8_t> bl, bi;
            bool be = false, blog = false;
            compute_liveness(*loops[l].body, bl, bi, be, blog);
            need_expm1 = need_expm1 || be;
            need_log1p = need_log1p || blog;
        }
    }
}

struct EmitContext {
    CodegenTarget target = CodegenTarget::MetalSL;
    bool single_precision = true;
    bool schedule_live_range = true;
    bool enable_sincos_fusion = true;
    bool eager_output_stores = true;
};

void emit_ssa_body(
    std::ostringstream& os,
    const TraceTape& tape,
    const EmitContext& ctx,
    const std::vector<std::string>& in_expr_prefix,
    const std::vector<std::string>& out_expr_prefix,
    const std::string& indent,
    const std::string& var_prefix,
    bool emit_outputs = true
) {
    const auto& nodes = tape.nodes();
    const auto& calls = tape.calls();
    const auto& loops = tape.loops();
    const auto& outputs = tape.outputs();

    std::vector<uint8_t> live, in_used;
    bool dummy_e = false, dummy_l = false;
    compute_liveness(tape, live, in_used, dummy_e, dummy_l);

    std::vector<uint32_t> order;
    if (ctx.schedule_live_range) {
        order = compute_live_range_schedule(tape);
    } else {
        order.reserve(nodes.size());
        for (uint32_t i = 0; i < static_cast<uint32_t>(nodes.size()); ++i) {
            if (live[i] && nodes[i].op != TraceOp::Const) order.push_back(i);
        }
    }

    const bool do_eager_outputs = emit_outputs && ctx.eager_output_stores;
    std::vector<std::vector<size_t>> eager_outs_for_node;
    if (do_eager_outputs) {
        eager_outs_for_node.resize(nodes.size());
        for (size_t oi = 0; oi < outputs.size(); ++oi) {
            const auto& out = outputs[oi];
            if (out.slot < out_expr_prefix.size() && !out_expr_prefix[out.slot].empty() &&
                out.node_id < nodes.size() && nodes[out.node_id].op != TraceOp::Const) {
                eager_outs_for_node[out.node_id].push_back(oi);
            }
        }
    }

    const bool is_simd = (ctx.target == CodegenTarget::Cpp20Simd);
    const bool single_prec = (ctx.target == CodegenTarget::MetalSL || is_simd) ? true : ctx.single_precision;
    const std::string scalar_ty = is_simd ? "V" : (single_prec ? "float" : "double");
    const std::string zero_lit = single_prec ? "0.0f" : "0.0";
    const std::string one_lit = single_prec ? "1.0f" : "1.0";

    auto vname = [&](uint32_t id) -> std::string {
        return var_prefix + "v" + std::to_string(id);
    };

    auto ref_scalar = [&](uint32_t id) -> std::string {
        if (nodes[id].op == TraceOp::Const) {
            if (is_simd) return "s_const<V>(" + format_literal(nodes[id].imm, true) + ")";
            return format_literal(nodes[id].imm, single_prec);
        }
        if (op_is_bool(nodes[id].op)) {
            if (is_simd) return "s_select(" + vname(id) + ", s_const<V>(1.0f), s_const<V>(0.0f))";
            return "(" + vname(id) + " ? " + one_lit + " : " + zero_lit + ")";
        }
        return vname(id);
    };

    auto ref_bool = [&](uint32_t id) -> std::string {
        if (nodes[id].op == TraceOp::Const) {
            if (is_simd) return (nodes[id].imm != 0.0) ? "s_true<V>()" : "s_false<V>()";
            return (nodes[id].imm != 0.0) ? "true" : "false";
        }
        if (op_is_bool(nodes[id].op)) {
            return vname(id);
        }
        if (is_simd) return "s_ne(" + vname(id) + ", s_const<V>(0.0f))";
        return "(" + vname(id) + " != " + zero_lit + ")";
    };

    // Detect live (Sin(u), Cos(u)) pairs for hardware sincos fusion (MetalSL / CUDA),
    // and live (Sqrt(u), Rsqrt(u)) pairs so Cholesky pivots compute 1 sqrt + reciprocal
    // instead of two separate SFU calls with mismatched rounding.
    std::unordered_map<uint32_t, uint32_t> sin_by_arg;
    std::unordered_map<uint32_t, uint32_t> cos_by_arg;
    std::unordered_map<uint32_t, uint32_t> sqrt_by_arg;
    std::unordered_map<uint32_t, uint32_t> rsqrt_by_arg;
    std::vector<uint32_t> sincos_partner(nodes.size(), UINT32_MAX);
    std::vector<uint32_t> sqrtrsqrt_partner(nodes.size(), UINT32_MAX);
    std::vector<uint8_t> emitted_node(nodes.size(), 0);

    const bool can_sincos = ctx.enable_sincos_fusion &&
        (ctx.target == CodegenTarget::MetalSL || ctx.target == CodegenTarget::Cuda);
    for (uint32_t id : order) {
        if (can_sincos && nodes[id].op == TraceOp::Sin) sin_by_arg[nodes[id].a] = id;
        if (can_sincos && nodes[id].op == TraceOp::Cos) cos_by_arg[nodes[id].a] = id;
        if (nodes[id].op == TraceOp::Sqrt) sqrt_by_arg[nodes[id].a] = id;
        if (nodes[id].op == TraceOp::Rsqrt) rsqrt_by_arg[nodes[id].a] = id;
    }
    if (can_sincos) {
        for (const auto& [arg, sid] : sin_by_arg) {
            auto it = cos_by_arg.find(arg);
            if (it != cos_by_arg.end()) {
                sincos_partner[sid] = it->second;
                sincos_partner[it->second] = sid;
            }
        }
    }
    for (const auto& [arg, sqid] : sqrt_by_arg) {
        auto it = rsqrt_by_arg.find(arg);
        if (it != rsqrt_by_arg.end()) {
            sqrtrsqrt_partner[sqid] = it->second;
            sqrtrsqrt_partner[it->second] = sqid;
        }
    }

    std::vector<uint8_t> call_emitted(calls.size(), 0);
    std::vector<uint8_t> loop_emitted(loops.size(), 0);

    auto emit_eager_for = [&](uint32_t nid) {
        if (!do_eager_outputs) return;
        for (size_t oi : eager_outs_for_node[nid]) {
            const auto& out = outputs[oi];
            os << indent << out_expr_prefix[out.slot] << "[" << out.index << "] = "
               << ref_scalar(nid) << ";\n";
        }
    };

    for (uint32_t i : order) {
        if (!live[i] || emitted_node[i]) continue;
        const TraceNode& n = nodes[i];
        if (n.op == TraceOp::Const) continue;

        if (n.op == TraceOp::CallResult) {
            const uint32_t cid = n.a;
            if (!call_emitted[cid]) {
                call_emitted[cid] = 1;
                const TraceCall& call = calls[cid];
                const std::string cbase = var_prefix + "c" + std::to_string(cid) + "_out";
                os << indent << scalar_ty << " " << cbase << "[" << std::max<uint32_t>(1u, call.output_count) << "];\n";
                os << indent << sanitize_ident(call.callee, "opaque_op") << "(";
                for (size_t k = 0; k < call.args.size(); ++k) {
                    if (k > 0) os << ", ";
                    os << ref_scalar(call.args[k]);
                }
                if (!call.args.empty()) os << ", ";
                os << cbase << ");\n";
            }
            const std::string cbase = var_prefix + "c" + std::to_string(cid) + "_out";
            os << indent << "const " << (is_simd ? "auto" : scalar_ty) << " " << vname(i)
               << " = " << cbase << "[" << n.b << "];\n";
            emitted_node[i] = 1;
            emit_eager_for(i);
            continue;
        }

        if (n.op == TraceOp::LoopResult) {
            const uint32_t lid = n.a;
            const std::string lpre = var_prefix + "lp" + std::to_string(lid) + "_";
            if (!loop_emitted[lid]) {
                loop_emitted[lid] = 1;
                const TraceLoop& lp = loops[lid];
                const size_t k_state = lp.init_state.size();
                const size_t k_inv = lp.invariant_inputs.size();
                os << indent << scalar_ty << " " << lpre << "st[" << std::max<size_t>(1u, k_state) << "];\n";
                for (size_t k = 0; k < k_state; ++k) {
                    os << indent << lpre << "st[" << k << "] = " << ref_scalar(lp.init_state[k]) << ";\n";
                }
                if (k_inv > 0) {
                    os << indent << "const " << scalar_ty << " " << lpre << "inv[" << k_inv << "] = {\n";
                    for (size_t k = 0; k < k_inv; ++k) {
                        os << indent << "    " << ref_scalar(lp.invariant_inputs[k])
                           << (k + 1 < k_inv ? ",\n" : "\n");
                    }
                    os << indent << "};\n";
                }
                std::string trip_expr = std::to_string(lp.iter_count) + "u";
                if (lp.trip_count_input_slot != UINT32_MAX &&
                    lp.trip_count_input_slot < in_expr_prefix.size()) {
                    const std::string raw_in =
                        in_expr_prefix[lp.trip_count_input_slot] + "[" +
                        std::to_string(lp.trip_count_input_index) + "]";
                    trip_expr = "(" + raw_in + " > 0.0f ? static_cast<uint32_t>(" + raw_in + " + 0.5f) : 0u)";
                    if (ctx.target == CodegenTarget::MetalSL) {
                        trip_expr = "(" + raw_in + " > 0.0f ? uint(" + raw_in + " + 0.5f) : 0u)";
                    }
                }
                const std::string uint_ty = (ctx.target == CodegenTarget::MetalSL) ? "uint" : "uint32_t";
                os << indent << "for (" << uint_ty << " " << lpre << "it = 0u; "
                   << lpre << "it < " << trip_expr << "; ++" << lpre << "it) {\n";
                if (lp.body) {
                    os << indent << "    " << scalar_ty << " " << lpre << "next["
                       << std::max<size_t>(1u, k_state) << "];\n";
                    std::vector<std::string> body_in = {lpre + "st", lpre + "inv"};
                    std::vector<std::string> body_out = {lpre + "next"};
                    emit_ssa_body(
                        os, *lp.body, ctx, body_in, body_out,
                        indent + "    ", lpre, true);
                    for (size_t k = 0; k < k_state; ++k) {
                        os << indent << "    " << lpre << "st[" << k << "] = " << lpre << "next[" << k << "];\n";
                    }
                }
                os << indent << "}\n";
            }
            os << indent << "const " << (is_simd ? "auto" : scalar_ty) << " " << vname(i)
               << " = " << lpre << "st[" << n.b << "];\n";
            emitted_node[i] = 1;
            emit_eager_for(i);
            continue;
        }

        // Hardware sincos fusion for paired Sin(u) / Cos(u)
        if (can_sincos && (n.op == TraceOp::Sin || n.op == TraceOp::Cos) &&
            sincos_partner[i] != UINT32_MAX && !emitted_node[sincos_partner[i]]) {
            const uint32_t sid = (n.op == TraceOp::Sin) ? i : sincos_partner[i];
            const uint32_t cid = (n.op == TraceOp::Cos) ? i : sincos_partner[i];
            if (ctx.target == CodegenTarget::MetalSL) {
                os << indent << "float " << vname(cid) << ";\n";
                os << indent << "const float " << vname(sid) << " = sincos("
                   << ref_scalar(n.a) << ", " << vname(cid) << ");\n";
            } else {
                const std::string fn = single_prec ? "sincosf" : "sincos";
                os << indent << scalar_ty << " " << vname(sid) << ", " << vname(cid) << ";\n";
                os << indent << fn << "(" << ref_scalar(n.a) << ", &" << vname(sid)
                   << ", &" << vname(cid) << ");\n";
            }
            emitted_node[sid] = 1;
            emitted_node[cid] = 1;
            emit_eager_for(sid);
            emit_eager_for(cid);
            continue;
        }

        // Fuse live (Sqrt(u), Rsqrt(u)) on the same argument into 1 sqrt + 1 reciprocal.
        if ((n.op == TraceOp::Sqrt || n.op == TraceOp::Rsqrt) &&
            sqrtrsqrt_partner[i] != UINT32_MAX && !emitted_node[sqrtrsqrt_partner[i]]) {
            const uint32_t sqid = (n.op == TraceOp::Sqrt) ? i : sqrtrsqrt_partner[i];
            const uint32_t rsqid = (n.op == TraceOp::Rsqrt) ? i : sqrtrsqrt_partner[i];
            const std::string decl = is_simd ? "auto" : scalar_ty;
            os << indent << "const " << decl << " " << vname(sqid) << " = "
               << math_fn_name(TraceOp::Sqrt, ctx.target, single_prec) << "(" << ref_scalar(n.a) << ");\n";
            if (is_simd) {
                os << indent << "const auto " << vname(rsqid) << " = s_const<V>(1.0f) / " << vname(sqid) << ";\n";
            } else {
                os << indent << "const " << scalar_ty << " " << vname(rsqid) << " = "
                   << one_lit << " / " << vname(sqid) << ";\n";
            }
            emitted_node[sqid] = 1;
            emitted_node[rsqid] = 1;
            emit_eager_for(sqid);
            emit_eager_for(rsqid);
            continue;
        }

        const bool is_bool = op_is_bool(n.op);
        const std::string decl_ty = is_simd ? "auto" : (is_bool ? "bool" : scalar_ty);
        os << indent << "const " << decl_ty << " " << vname(i) << " = ";
        switch (n.op) {
            case TraceOp::Input:
                os << in_expr_prefix[n.input_slot] << "[" << n.input_index << "]";
                break;
            case TraceOp::Add: os << ref_scalar(n.a) << " + " << ref_scalar(n.b); break;
            case TraceOp::Sub: os << ref_scalar(n.a) << " - " << ref_scalar(n.b); break;
            case TraceOp::Mul: os << ref_scalar(n.a) << " * " << ref_scalar(n.b); break;
            case TraceOp::Div: os << ref_scalar(n.a) << " / " << ref_scalar(n.b); break;
            case TraceOp::Neg: os << "-" << ref_scalar(n.a); break;
            case TraceOp::Rsqrt:
                if (ctx.target == CodegenTarget::MetalSL || ctx.target == CodegenTarget::Cuda) {
                    os << math_fn_name(TraceOp::Rsqrt, ctx.target, single_prec) << "(" << ref_scalar(n.a) << ")";
                } else if (is_simd) {
                    os << "s_const<V>(1.0f) / s_sqrt(" << ref_scalar(n.a) << ")";
                } else {
                    os << one_lit << " / std::sqrt(" << ref_scalar(n.a) << ")";
                }
                break;
            case TraceOp::Sqrt:
            case TraceOp::Abs:
            case TraceOp::Sin:
            case TraceOp::Cos:
            case TraceOp::Exp:
            case TraceOp::Expm1:
            case TraceOp::Log:
            case TraceOp::Log1p:
            case TraceOp::Floor:
            case TraceOp::Ceil:
                os << math_fn_name(n.op, ctx.target, single_prec) << "(" << ref_scalar(n.a) << ")";
                break;
            case TraceOp::Atan2:
            case TraceOp::Pow:
                os << math_fn_name(n.op, ctx.target, single_prec)
                   << "(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::Min:
                if (is_simd) os << "s_min(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                else if (ctx.target == CodegenTarget::Cpp20)
                    os << "(" << ref_scalar(n.a) << " < " << ref_scalar(n.b) << " ? " << ref_scalar(n.a) << " : " << ref_scalar(n.b) << ")";
                else if (ctx.target == CodegenTarget::MetalSL)
                    os << "min(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                else
                    os << (single_prec ? "fminf(" : "fmin(") << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::Max:
                if (is_simd) os << "s_max(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                else if (ctx.target == CodegenTarget::Cpp20)
                    os << "(" << ref_scalar(n.a) << " > " << ref_scalar(n.b) << " ? " << ref_scalar(n.a) << " : " << ref_scalar(n.b) << ")";
                else if (ctx.target == CodegenTarget::MetalSL)
                    os << "max(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                else
                    os << (single_prec ? "fmaxf(" : "fmax(") << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::CmpLt:
                os << (is_simd ? "s_lt(" + ref_scalar(n.a) + ", " + ref_scalar(n.b) + ")"
                               : "(" + ref_scalar(n.a) + " < " + ref_scalar(n.b) + ")");
                break;
            case TraceOp::CmpLe:
                os << (is_simd ? "s_le(" + ref_scalar(n.a) + ", " + ref_scalar(n.b) + ")"
                               : "(" + ref_scalar(n.a) + " <= " + ref_scalar(n.b) + ")");
                break;
            case TraceOp::CmpGt:
                os << (is_simd ? "s_gt(" + ref_scalar(n.a) + ", " + ref_scalar(n.b) + ")"
                               : "(" + ref_scalar(n.a) + " > " + ref_scalar(n.b) + ")");
                break;
            case TraceOp::CmpGe:
                os << (is_simd ? "s_ge(" + ref_scalar(n.a) + ", " + ref_scalar(n.b) + ")"
                               : "(" + ref_scalar(n.a) + " >= " + ref_scalar(n.b) + ")");
                break;
            case TraceOp::CmpEq:
                os << (is_simd ? "s_eq(" + ref_scalar(n.a) + ", " + ref_scalar(n.b) + ")"
                               : "(" + ref_scalar(n.a) + " == " + ref_scalar(n.b) + ")");
                break;
            case TraceOp::CmpNe:
                os << (is_simd ? "s_ne(" + ref_scalar(n.a) + ", " + ref_scalar(n.b) + ")"
                               : "(" + ref_scalar(n.a) + " != " + ref_scalar(n.b) + ")");
                break;
            case TraceOp::And:
                os << (is_simd ? "s_and(" + ref_bool(n.a) + ", " + ref_bool(n.b) + ")"
                               : "(" + ref_bool(n.a) + " && " + ref_bool(n.b) + ")");
                break;
            case TraceOp::Or:
                os << (is_simd ? "s_or(" + ref_bool(n.a) + ", " + ref_bool(n.b) + ")"
                               : "(" + ref_bool(n.a) + " || " + ref_bool(n.b) + ")");
                break;
            case TraceOp::Not:
                os << (is_simd ? "s_not(" + ref_bool(n.a) + ")"
                               : "(!" + ref_bool(n.a) + ")");
                break;
            case TraceOp::Select:
                os << (is_simd ? "s_select(" + ref_bool(n.a) + ", " + ref_scalar(n.b) + ", " + ref_scalar(n.c) + ")"
                               : "(" + ref_bool(n.a) + " ? " + ref_scalar(n.b) + " : " + ref_scalar(n.c) + ")");
                break;
            case TraceOp::Const:
            case TraceOp::CallResult:
            case TraceOp::LoopResult:
                break;
        }
        os << ";\n";
        emitted_node[i] = 1;
        emit_eager_for(i);
    }

    if (emit_outputs) {
        for (const auto& out : outputs) {
            if (out.slot < out_expr_prefix.size() && !out_expr_prefix[out.slot].empty()) {
                if (!do_eager_outputs || nodes[out.node_id].op == TraceOp::Const) {
                    os << indent << out_expr_prefix[out.slot] << "[" << out.index << "] = "
                       << ref_scalar(out.node_id) << ";\n";
                }
            }
        }
    }
}

void emit_metal_math_helpers(std::ostringstream& os, bool need_expm1, bool need_log1p) {
    if (need_expm1) {
        os << "static inline float steel_expm1(float x) {\n"
           << "    return (fabs(x) < 1.0e-5f) ? (x + 0.5f * x * x) : (exp(x) - 1.0f);\n"
           << "}\n\n";
    }
    if (need_log1p) {
        os << "static inline float steel_log1p(float x) {\n"
           << "    const float u = 1.0f + x;\n"
           << "    return (u == 1.0f) ? x : (log(u) * (x / (u - 1.0f)));\n"
           << "}\n\n";
    }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// TraceTape Implementation
// ════════════════════════════════════════════════════════════════════════════

bool TraceTape::split_const_mul(uint32_t id, double& coeff, uint32_t& inner) const noexcept {
    const TraceNode& n = nodes_[id];
    if (n.op == TraceOp::Neg) {
        coeff = -1.0;
        inner = n.a;
        return true;
    }
    if (n.op == TraceOp::Mul) {
        double c = 0.0;
        if (is_const(n.a, &c)) {
            coeff = c;
            inner = n.b;
            return true;
        }
        if (is_const(n.b, &c)) {
            coeff = c;
            inner = n.a;
            return true;
        }
    }
    return false;
}

bool TraceTape::is_trig_square(uint32_t id, TraceOp trig_op, uint32_t& arg_out) const noexcept {
    const TraceNode& n = nodes_[id];
    if (n.op != TraceOp::Mul || n.a != n.b) return false;
    uint32_t t = n.a;
    if (nodes_[t].op == TraceOp::Neg) t = nodes_[t].a;
    if (nodes_[t].op != trig_op) return false;
    arg_out = nodes_[t].a;
    return true;
}

uint32_t TraceTape::emit_node(const TraceNode& node) {
    const ExprKey key{static_cast<uint8_t>(node.op), node.a, node.b, node.c};
    if (auto it = cse_map_.find(key); it != cse_map_.end()) {
        return it->second;
    }
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    nodes_.push_back(node);
    cse_map_.emplace(key, id);
    return id;
}

uint32_t TraceTape::make_const(double v) {
    if (v == 0.0) v = 0.0;  // Canonicalize -0.0 to +0.0
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if (auto it = const_map_.find(bits); it != const_map_.end()) {
        return it->second;
    }
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    TraceNode node;
    node.op = TraceOp::Const;
    node.imm = v;
    nodes_.push_back(node);
    const_map_.emplace(bits, id);
    return id;
}

uint32_t TraceTape::make_input(uint32_t slot, uint32_t index) {
    TraceNode node;
    node.op = TraceOp::Input;
    node.a = slot;
    node.b = index;
    node.input_slot = slot;
    node.input_index = index;
    return emit_node(node);
}

uint32_t TraceTape::make_unary(TraceOp op, uint32_t a) {
    double va = 0.0;
    if (is_const(a, &va)) {
        switch (op) {
            case TraceOp::Neg: return make_const(-va);
            case TraceOp::Abs: return make_const(std::fabs(va));
            case TraceOp::Sqrt: if (va >= 0.0) return make_const(std::sqrt(va)); break;
            case TraceOp::Rsqrt: if (va > 0.0) return make_const(1.0 / std::sqrt(va)); break;
            case TraceOp::Sin: return make_const(std::sin(va));
            case TraceOp::Cos: return make_const(std::cos(va));
            case TraceOp::Exp: return make_const(std::exp(va));
            case TraceOp::Expm1: return make_const(std::expm1(va));
            case TraceOp::Log: if (va > 0.0) return make_const(std::log(va)); break;
            case TraceOp::Log1p: if (va > -1.0) return make_const(std::log1p(va)); break;
            case TraceOp::Floor: return make_const(std::floor(va));
            case TraceOp::Ceil: return make_const(std::ceil(va));
            case TraceOp::Not: return (va != 0.0) ? zero_id_ : one_id_;
            default: break;
        }
    }

    if (op == TraceOp::Neg && nodes_[a].op == TraceOp::Neg) {
        return nodes_[a].a;
    }
    if (op == TraceOp::Not && nodes_[a].op == TraceOp::Not) {
        return nodes_[a].a;
    }
    if (op == TraceOp::Abs) {
        if (nodes_[a].op == TraceOp::Abs) return a;
        if (nodes_[a].op == TraceOp::Neg) return make_unary(TraceOp::Abs, nodes_[a].a);
    }

    TraceNode node;
    node.op = op;
    node.a = a;
    return emit_node(node);
}

uint32_t TraceTape::make_binary(TraceOp op, uint32_t a, uint32_t b) {
    double va = 0.0, vb = 0.0;
    const bool ca = is_const(a, &va);
    const bool cb = is_const(b, &vb);

    if (ca && cb) {
        switch (op) {
            case TraceOp::Add: return make_const(va + vb);
            case TraceOp::Sub: return make_const(va - vb);
            case TraceOp::Mul: return make_const(va * vb);
            case TraceOp::Div: if (vb != 0.0) return make_const(va / vb); break;
            case TraceOp::Atan2: return make_const(std::atan2(va, vb));
            case TraceOp::Pow: {
                const double p = std::pow(va, vb);
                if (std::isfinite(p)) return make_const(p);
                break;
            }
            case TraceOp::Min: return make_const(va < vb ? va : vb);
            case TraceOp::Max: return make_const(va > vb ? va : vb);
            case TraceOp::CmpLt: return (va < vb) ? one_id_ : zero_id_;
            case TraceOp::CmpLe: return (va <= vb) ? one_id_ : zero_id_;
            case TraceOp::CmpGt: return (va > vb) ? one_id_ : zero_id_;
            case TraceOp::CmpGe: return (va >= vb) ? one_id_ : zero_id_;
            case TraceOp::CmpEq: return (va == vb) ? one_id_ : zero_id_;
            case TraceOp::CmpNe: return (va != vb) ? one_id_ : zero_id_;
            case TraceOp::And: return ((va != 0.0) && (vb != 0.0)) ? one_id_ : zero_id_;
            case TraceOp::Or: return ((va != 0.0) || (vb != 0.0)) ? one_id_ : zero_id_;
            default: break;
        }
    }

    switch (op) {
        case TraceOp::Add: {
            if (ca && va == 0.0) return b;
            if (cb && vb == 0.0) return a;
            if (nodes_[b].op == TraceOp::Neg) return make_binary(TraceOp::Sub, a, nodes_[b].a);
            if (nodes_[a].op == TraceOp::Neg) return make_binary(TraceOp::Sub, b, nodes_[a].a);
            // Pythagorean identity: fa*sin^2(u) + fb*cos^2(u) -> 1 when fa ≈ fb ≈ 1 within float32
            // unit-axis rounding (eliminates redundant unit-quat norms even for non-cardinal float32 axes).
            {
                double fa_t = 1.0, fb_t = 1.0;
                uint32_t ta = a, tb = b;
                (void)split_const_mul(a, fa_t, ta);
                (void)split_const_mul(b, fb_t, tb);
                uint32_t u1 = 0, u2 = 0;
                if (((is_trig_square(ta, TraceOp::Sin, u1) && is_trig_square(tb, TraceOp::Cos, u2)) ||
                     (is_trig_square(ta, TraceOp::Cos, u1) && is_trig_square(tb, TraceOp::Sin, u2))) &&
                    u1 == u2) {
                    if (std::fabs(fa_t - 1.0) <= 5.0e-7 && std::fabs(fb_t - 1.0) <= 5.0e-7) {
                        return one_id_;
                    }
                    if (std::fabs(fa_t - fb_t) <= 5.0e-7 * std::max(1.0, std::fabs(fa_t))) {
                        return make_const(0.5 * (fa_t + fb_t));
                    }
                }
            }
            // Select distribution for identical guards: select(c, a1, b1) + select(c, a2, b2) -> select(c, a1+a2, b1+b2).
            if (nodes_[a].op == TraceOp::Select && nodes_[b].op == TraceOp::Select &&
                nodes_[a].a == nodes_[b].a) {
                const uint32_t cond = nodes_[a].a;
                const uint32_t t = make_binary(TraceOp::Add, nodes_[a].b, nodes_[b].b);
                const uint32_t f = make_binary(TraceOp::Add, nodes_[a].c, nodes_[b].c);
                return make_select(cond, t, f);
            }
            // Factor shared reciprocal divisor out of sum: (u1 * (1/s)) + (u2 * (1/s)) -> (u1 + u2) * (1/s).
            // Exposes idempotent unit-norm checks `norm_sq(normalized(q)) == 1`.
            if (nodes_[a].op == TraceOp::Mul && nodes_[b].op == TraceOp::Mul) {
                auto is_recip = [&](uint32_t id) -> bool {
                    double num = 0.0;
                    return nodes_[id].op == TraceOp::Div && is_const(nodes_[id].a, &num) && num == 1.0;
                };
                uint32_t ra = UINT32_MAX, ua = 0, rb = UINT32_MAX, ub = 0;
                if (is_recip(nodes_[a].a)) { ra = nodes_[a].a; ua = nodes_[a].b; }
                else if (is_recip(nodes_[a].b)) { ra = nodes_[a].b; ua = nodes_[a].a; }
                if (is_recip(nodes_[b].a)) { rb = nodes_[b].a; ub = nodes_[b].b; }
                else if (is_recip(nodes_[b].b)) { rb = nodes_[b].b; ub = nodes_[b].a; }
                if (ra != UINT32_MAX && ra == rb) {
                    return make_binary(TraceOp::Mul, make_binary(TraceOp::Add, ua, ub), ra);
                }
            }
            // Same-term and distributive constant combination: c1*x + c2*x -> (c1+c2)*x.
            if (a == b) {
                return make_binary(TraceOp::Mul, make_const(2.0), a);
            }
            double fa = 1.0, fb = 1.0;
            uint32_t xa = a, xb = b;
            const bool sa = split_const_mul(a, fa, xa);
            const bool sb = split_const_mul(b, fb, xb);
            if ((sa || sb) && xa == xb) {
                return make_binary(TraceOp::Mul, make_const(fa + fb), xa);
            }
            // Constant reassociation: (x + c1) + c2 -> x + (c1 + c2), (x - c1) + c2 -> x + (c2 - c1).
            if (cb && nodes_[a].op == TraceOp::Add) {
                double c1 = 0.0;
                if (is_const(nodes_[a].a, &c1)) return make_binary(TraceOp::Add, nodes_[a].b, make_const(c1 + vb));
                if (is_const(nodes_[a].b, &c1)) return make_binary(TraceOp::Add, nodes_[a].a, make_const(c1 + vb));
            }
            if (ca && nodes_[b].op == TraceOp::Add) {
                double c1 = 0.0;
                if (is_const(nodes_[b].a, &c1)) return make_binary(TraceOp::Add, nodes_[b].b, make_const(va + c1));
                if (is_const(nodes_[b].b, &c1)) return make_binary(TraceOp::Add, nodes_[b].a, make_const(va + c1));
            }
            if (cb && nodes_[a].op == TraceOp::Sub) {
                double c1 = 0.0;
                if (is_const(nodes_[a].b, &c1)) return make_binary(TraceOp::Add, nodes_[a].a, make_const(vb - c1));
            }
            if (a > b) std::swap(a, b);
            break;
        }
        case TraceOp::Sub: {
            if (cb && vb == 0.0) return a;
            if (ca && va == 0.0) return make_unary(TraceOp::Neg, b);
            if (a == b) return zero_id_;
            if (nodes_[b].op == TraceOp::Neg) return make_binary(TraceOp::Add, a, nodes_[b].a);
            double fa = 1.0, fb = 1.0;
            uint32_t xa = a, xb = b;
            const bool sa = split_const_mul(a, fa, xa);
            const bool sb = split_const_mul(b, fb, xb);
            if ((sa || sb) && xa == xb) {
                return make_binary(TraceOp::Mul, make_const(fa - fb), xa);
            }
            if (cb && nodes_[a].op == TraceOp::Add) {
                double c1 = 0.0;
                if (is_const(nodes_[a].a, &c1)) return make_binary(TraceOp::Add, nodes_[a].b, make_const(c1 - vb));
                if (is_const(nodes_[a].b, &c1)) return make_binary(TraceOp::Add, nodes_[a].a, make_const(c1 - vb));
            }
            if (cb && nodes_[a].op == TraceOp::Sub) {
                double c1 = 0.0;
                if (is_const(nodes_[a].b, &c1)) return make_binary(TraceOp::Sub, nodes_[a].a, make_const(c1 + vb));
            }
            break;
        }
        case TraceOp::Mul: {
            if ((ca && va == 0.0) || (cb && vb == 0.0)) return zero_id_;
            if (ca && va == 1.0) return b;
            if (cb && vb == 1.0) return a;
            if (ca && va == -1.0) return make_unary(TraceOp::Neg, b);
            if (cb && vb == -1.0) return make_unary(TraceOp::Neg, a);
            if (nodes_[a].op == TraceOp::Neg && nodes_[b].op == TraceOp::Neg) {
                return make_binary(TraceOp::Mul, nodes_[a].a, nodes_[b].a);
            }
            if (nodes_[a].op == TraceOp::Neg && cb) {
                return make_binary(TraceOp::Mul, nodes_[a].a, make_const(-vb));
            }
            if (nodes_[b].op == TraceOp::Neg && ca) {
                return make_binary(TraceOp::Mul, make_const(-va), nodes_[b].a);
            }
            // Constant reassociation: (c1 * x) * c2 -> (c1 * c2) * x.
            if (cb && nodes_[a].op == TraceOp::Mul) {
                double c1 = 0.0;
                uint32_t x = 0;
                if (split_const_mul(a, c1, x)) {
                    return make_binary(TraceOp::Mul, make_const(c1 * vb), x);
                }
            }
            if (ca && nodes_[b].op == TraceOp::Mul) {
                double c2 = 0.0;
                uint32_t x = 0;
                if (split_const_mul(b, c2, x)) {
                    return make_binary(TraceOp::Mul, make_const(va * c2), x);
                }
            }
            // Factor constant or rsqrt out of squares:
            //   (c * x)^2 -> (c*c) * (x*x)  (folds unit-axis revolute norms)
            //   (x * rsqrt(s))^2 -> (x*x) * (1/s)  (folds idempotent quat/vec normalizations)
            if (a == b && nodes_[a].op == TraceOp::Mul) {
                double c1 = 0.0;
                uint32_t x = 0;
                if (split_const_mul(a, c1, x) && !is_const(x)) {
                    return make_binary(TraceOp::Mul, make_const(c1 * c1), make_binary(TraceOp::Mul, x, x));
                }
                const uint32_t la = nodes_[a].a;
                const uint32_t lb = nodes_[a].b;
                if (nodes_[la].op == TraceOp::Rsqrt) {
                    return make_binary(TraceOp::Mul, make_binary(TraceOp::Mul, lb, lb),
                                       make_binary(TraceOp::Div, one_id_, nodes_[la].a));
                }
                if (nodes_[lb].op == TraceOp::Rsqrt) {
                    return make_binary(TraceOp::Mul, make_binary(TraceOp::Mul, la, la),
                                       make_binary(TraceOp::Div, one_id_, nodes_[lb].a));
                }
            }
            // Select distribution for identical guards: select(c, a1, b1) * select(c, a2, b2) -> select(c, a1*a2, b1*b2).
            if (nodes_[a].op == TraceOp::Select && nodes_[b].op == TraceOp::Select &&
                nodes_[a].a == nodes_[b].a) {
                const uint32_t cond = nodes_[a].a;
                const uint32_t t = make_binary(TraceOp::Mul, nodes_[a].b, nodes_[b].b);
                const uint32_t f = make_binary(TraceOp::Mul, nodes_[a].c, nodes_[b].c);
                return make_select(cond, t, f);
            }
            if (a > b) std::swap(a, b);
            break;
        }
        case TraceOp::Div: {
            if (ca && va == 0.0) return zero_id_;
            if (cb && vb == 1.0) return a;
            if (cb && vb == -1.0) return make_unary(TraceOp::Neg, a);
            // 1 / sqrt(x) -> rsqrt(x), c / sqrt(x) -> c * rsqrt(x).
            if (ca && nodes_[b].op == TraceOp::Sqrt) {
                const uint32_t rs = make_unary(TraceOp::Rsqrt, nodes_[b].a);
                return (va == 1.0) ? rs : make_binary(TraceOp::Mul, a, rs);
            }
            // rsqrt(x) / sqrt(x) -> 1 / x.
            if (nodes_[a].op == TraceOp::Rsqrt && nodes_[b].op == TraceOp::Sqrt &&
                nodes_[a].a == nodes_[b].a) {
                return make_binary(TraceOp::Div, one_id_, nodes_[a].a);
            }
            // Division by normal nonzero constant -> multiplication by reciprocal.
            if (cb && std::isfinite(vb) && std::fabs(vb) >= 1.0e-30 && std::fabs(vb) <= 1.0e30) {
                const double inv = 1.0 / vb;
                if (std::isfinite(inv)) {
                    return make_binary(TraceOp::Mul, a, make_const(inv));
                }
            }
            break;
        }
        case TraceOp::Min:
        case TraceOp::Max:
            if (a == b) return a;
            if (a > b) std::swap(a, b);
            break;
        case TraceOp::And:
            if ((ca && va == 0.0) || (cb && vb == 0.0)) return zero_id_;
            if (ca && va != 0.0) return b;
            if (cb && vb != 0.0) return a;
            if (a == b) return a;
            if (a > b) std::swap(a, b);
            break;
        case TraceOp::Or:
            if ((ca && va != 0.0) || (cb && vb != 0.0)) return one_id_;
            if (ca && va == 0.0) return b;
            if (cb && vb == 0.0) return a;
            if (a == b) return a;
            if (a > b) std::swap(a, b);
            break;
        case TraceOp::CmpEq:
            if (a == b) return one_id_;
            if (a > b) std::swap(a, b);
            break;
        case TraceOp::CmpNe:
            if (a == b) return zero_id_;
            if (a > b) std::swap(a, b);
            break;
        default:
            break;
    }

    TraceNode node;
    node.op = op;
    node.a = a;
    node.b = b;
    return emit_node(node);
}

uint32_t TraceTape::make_select(uint32_t cond, uint32_t a, uint32_t b) {
    if (a == b) return a;
    double vc = 0.0;
    if (is_const(cond, &vc)) {
        return (vc != 0.0) ? a : b;
    }
    if (nodes_[cond].op == TraceOp::Not) {
        return make_select(nodes_[cond].a, b, a);
    }
    // Inside true branch of `cond = (u > eps)` with `eps > 0`, `u * (1 / select(cond, u, _)) == 1`.
    if (nodes_[a].op == TraceOp::Mul && nodes_[cond].op == TraceOp::CmpGt) {
        double eps = 0.0;
        if (is_const(nodes_[cond].b, &eps) && eps > 0.0) {
            const uint32_t u = nodes_[cond].a;
            auto is_inv_guarded_u = [&](uint32_t id) -> bool {
                double num = 0.0;
                if (nodes_[id].op != TraceOp::Div || !is_const(nodes_[id].a, &num) || num != 1.0) return false;
                const uint32_t denom = nodes_[id].b;
                return nodes_[denom].op == TraceOp::Select &&
                       nodes_[denom].a == cond && nodes_[denom].b == u;
            };
            if ((nodes_[a].a == u && is_inv_guarded_u(nodes_[a].b)) ||
                (nodes_[a].b == u && is_inv_guarded_u(nodes_[a].a))) {
                return make_select(cond, one_id_, b);
            }
        }
    }
    TraceNode node;
    node.op = TraceOp::Select;
    node.a = cond;
    node.b = a;
    node.c = b;
    return emit_node(node);
}

std::vector<uint32_t> TraceTape::make_call(
    std::string callee,
    const std::vector<uint32_t>& args,
    uint32_t output_count
) {
    const uint32_t cid = static_cast<uint32_t>(calls_.size());
    calls_.push_back(TraceCall{std::move(callee), args, output_count});
    std::vector<uint32_t> out_ids(output_count);
    for (uint32_t r = 0; r < output_count; ++r) {
        TraceNode node;
        node.op = TraceOp::CallResult;
        node.a = cid;
        node.b = r;
        const uint32_t nid = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(node);
        out_ids[r] = nid;
    }
    return out_ids;
}

std::vector<uint32_t> TraceTape::make_loop(
    std::string name,
    uint32_t iter_count,
    const std::vector<uint32_t>& init_state,
    const std::vector<uint32_t>& invariant_inputs,
    TraceTape body,
    uint32_t trip_count_input_slot,
    uint32_t trip_count_input_index
) {
    body.compact_dce();
    const uint32_t lid = static_cast<uint32_t>(loops_.size());
    TraceLoop lp;
    lp.name = std::move(name);
    lp.iter_count = iter_count;
    lp.trip_count_input_slot = trip_count_input_slot;
    lp.trip_count_input_index = trip_count_input_index;
    lp.init_state = init_state;
    lp.invariant_inputs = invariant_inputs;
    lp.body = std::make_unique<TraceTape>(std::move(body));
    loops_.push_back(std::move(lp));

    std::vector<uint32_t> out_ids(init_state.size());
    for (size_t k = 0; k < init_state.size(); ++k) {
        TraceNode node;
        node.op = TraceOp::LoopResult;
        node.a = lid;
        node.b = static_cast<uint32_t>(k);
        const uint32_t nid = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(node);
        out_ids[k] = nid;
    }
    return out_ids;
}

void TraceTape::compact_dce() {
    const size_t n_old = nodes_.size();
    std::vector<uint8_t> live(n_old, 0);
    std::vector<uint8_t> call_live(calls_.size(), 0);
    std::vector<uint8_t> loop_live(loops_.size(), 0);

    for (const auto& out : outputs_) {
        if (out.node_id < n_old) live[out.node_id] = 1;
    }
    for (size_t i = n_old; i > 0; --i) {
        const size_t idx = i - 1;
        if (!live[idx]) continue;
        const TraceNode& n = nodes_[idx];
        if (n.op == TraceOp::CallResult) {
            if (n.a < calls_.size() && !call_live[n.a]) {
                call_live[n.a] = 1;
                for (uint32_t arg : calls_[n.a].args) {
                    if (arg < n_old) live[arg] = 1;
                }
            }
            continue;
        }
        if (n.op == TraceOp::LoopResult) {
            if (n.a < loops_.size() && !loop_live[n.a]) {
                loop_live[n.a] = 1;
                for (uint32_t s : loops_[n.a].init_state) {
                    if (s < n_old) live[s] = 1;
                }
                for (uint32_t inv : loops_[n.a].invariant_inputs) {
                    if (inv < n_old) live[inv] = 1;
                }
            }
            continue;
        }
        const int arity = op_arity(n.op);
        if (arity >= 1) live[n.a] = 1;
        if (arity >= 2) live[n.b] = 1;
        if (arity >= 3) live[n.c] = 1;
    }

    // Compact live calls & loops first so CallResult/LoopResult IDs remap cleanly.
    std::vector<uint32_t> call_remap(calls_.size(), 0);
    std::vector<TraceCall> new_calls;
    for (size_t c = 0; c < calls_.size(); ++c) {
        if (!call_live[c]) continue;
        call_remap[c] = static_cast<uint32_t>(new_calls.size());
        new_calls.push_back(std::move(calls_[c]));
    }
    std::vector<uint32_t> loop_remap(loops_.size(), 0);
    std::vector<TraceLoop> new_loops;
    for (size_t l = 0; l < loops_.size(); ++l) {
        if (!loop_live[l]) continue;
        loop_remap[l] = static_cast<uint32_t>(new_loops.size());
        if (loops_[l].body) loops_[l].body->compact_dce();
        new_loops.push_back(std::move(loops_[l]));
    }

    std::vector<uint32_t> remap(n_old, 0);
    std::vector<TraceNode> compacted;
    compacted.reserve(n_old);
    for (size_t i = 0; i < n_old; ++i) {
        if (!live[i]) continue;
        const uint32_t new_id = static_cast<uint32_t>(compacted.size());
        remap[i] = new_id;
        TraceNode node = nodes_[i];
        if (node.op == TraceOp::CallResult) {
            node.a = call_remap[node.a];
        } else if (node.op == TraceOp::LoopResult) {
            node.a = loop_remap[node.a];
        } else {
            const int arity = op_arity(node.op);
            if (arity >= 1) node.a = remap[node.a];
            if (arity >= 2) node.b = remap[node.b];
            if (arity >= 3) node.c = remap[node.c];
        }
        compacted.push_back(node);
    }

    for (auto& call : new_calls) {
        for (uint32_t& arg : call.args) arg = remap[arg];
    }
    for (auto& lp : new_loops) {
        for (uint32_t& s : lp.init_state) s = remap[s];
        for (uint32_t& inv : lp.invariant_inputs) inv = remap[inv];
    }
    for (auto& out : outputs_) {
        out.node_id = remap[out.node_id];
    }

    nodes_.swap(compacted);
    calls_.swap(new_calls);
    loops_.swap(new_loops);
    const_map_.clear();
    cse_map_.clear();
    zero_id_ = 0;
    one_id_ = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(nodes_.size()); ++i) {
        const TraceNode& n = nodes_[i];
        if (n.op == TraceOp::Const) {
            double v = (n.imm == 0.0) ? 0.0 : n.imm;
            uint64_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            const_map_.emplace(bits, i);
            if (v == 0.0) zero_id_ = i;
            if (v == 1.0) one_id_ = i;
        } else if (n.op != TraceOp::CallResult && n.op != TraceOp::LoopResult) {
            cse_map_.emplace(ExprKey{static_cast<uint8_t>(n.op), n.a, n.b, n.c}, i);
        }
    }
}

void TraceTape::evaluate(
    const float* const* inputs, float* const* outputs, const TraceCallHandler& call_handler
) const {
    evaluate_tape_impl<float>(*this, inputs, outputs, call_handler);
}

void TraceTape::evaluate(
    const double* const* inputs, double* const* outputs, const TraceCallHandler& call_handler
) const {
    evaluate_tape_impl<double>(*this, inputs, outputs, call_handler);
}

// ════════════════════════════════════════════════════════════════════════════
// Live-Range-Minimizing DAG Scheduler & Register-Pressure Estimator
// ════════════════════════════════════════════════════════════════════════════

std::vector<uint32_t> compute_live_range_schedule(const TraceTape& tape) {
    const auto& nodes = tape.nodes();
    const auto& calls = tape.calls();
    const auto& loops = tape.loops();
    const auto& outputs = tape.outputs();

    std::vector<uint8_t> live, in_used;
    bool de = false, dl = false;
    compute_liveness(tape, live, in_used, de, dl);

    // Group CallResults of the same call and LoopResults of the same loop into atomic units.
    struct Unit {
        std::vector<uint32_t> member_nodes;
        std::vector<uint32_t> deps;  // unique non-const parent node IDs
        uint32_t min_orig_id = UINT32_MAX;
    };

    std::vector<int32_t> node_to_unit(nodes.size(), -1);
    std::vector<int32_t> call_to_unit(calls.size(), -1);
    std::vector<int32_t> loop_to_unit(loops.size(), -1);
    std::vector<Unit> units;
    units.reserve(nodes.size());

    auto add_dep = [&](Unit& u, uint32_t dep) {
        if (dep >= nodes.size() || !live[dep] || nodes[dep].op == TraceOp::Const) return;
        for (uint32_t ex : u.deps) {
            if (ex == dep) return;
        }
        u.deps.push_back(dep);
    };

    for (uint32_t i = 0; i < static_cast<uint32_t>(nodes.size()); ++i) {
        if (!live[i] || nodes[i].op == TraceOp::Const) continue;
        const TraceNode& n = nodes[i];
        if (n.op == TraceOp::CallResult) {
            int32_t uid = call_to_unit[n.a];
            if (uid < 0) {
                uid = static_cast<int32_t>(units.size());
                call_to_unit[n.a] = uid;
                units.push_back(Unit{});
                for (uint32_t arg : calls[n.a].args) add_dep(units.back(), arg);
            }
            units[static_cast<size_t>(uid)].member_nodes.push_back(i);
            units[static_cast<size_t>(uid)].min_orig_id =
                std::min(units[static_cast<size_t>(uid)].min_orig_id, i);
            node_to_unit[i] = uid;
        } else if (n.op == TraceOp::LoopResult) {
            int32_t uid = loop_to_unit[n.a];
            if (uid < 0) {
                uid = static_cast<int32_t>(units.size());
                loop_to_unit[n.a] = uid;
                units.push_back(Unit{});
                for (uint32_t s : loops[n.a].init_state) add_dep(units.back(), s);
                for (uint32_t inv : loops[n.a].invariant_inputs) add_dep(units.back(), inv);
            }
            units[static_cast<size_t>(uid)].member_nodes.push_back(i);
            units[static_cast<size_t>(uid)].min_orig_id =
                std::min(units[static_cast<size_t>(uid)].min_orig_id, i);
            node_to_unit[i] = uid;
        } else {
            const int32_t uid = static_cast<int32_t>(units.size());
            Unit u;
            u.member_nodes.push_back(i);
            u.min_orig_id = i;
            const int arity = op_arity(n.op);
            if (arity >= 1) add_dep(u, n.a);
            if (arity >= 2) add_dep(u, n.b);
            if (arity >= 3) add_dep(u, n.c);
            units.push_back(std::move(u));
            node_to_unit[i] = uid;
        }
    }

    const size_t nu = units.size();
    std::vector<std::vector<uint32_t>> dep_units_of(nu);
    std::vector<std::vector<uint32_t>> consumers(nu);
    std::vector<uint32_t> init_in_degree(nu, 0);
    std::vector<uint32_t> init_uses(nodes.size(), 0);

    for (size_t u = 0; u < nu; ++u) {
        for (uint32_t dep_node : units[u].deps) {
            ++init_uses[dep_node];
            const int32_t du = node_to_unit[dep_node];
            if (du >= 0 && static_cast<size_t>(du) != u) {
                bool dup = false;
                for (uint32_t ex : dep_units_of[u]) {
                    if (ex == static_cast<uint32_t>(du)) { dup = true; break; }
                }
                if (!dup) {
                    dep_units_of[u].push_back(static_cast<uint32_t>(du));
                    consumers[static_cast<size_t>(du)].push_back(static_cast<uint32_t>(u));
                    ++init_in_degree[u];
                }
            }
        }
    }

    // Candidate 0: natural topological order (guaranteed baseline).
    std::vector<uint32_t> best_schedule;
    best_schedule.reserve(nodes.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(nodes.size()); ++i) {
        if (live[i] && nodes[i].op != TraceOp::Const) best_schedule.push_back(i);
    }
    size_t best_peak = estimate_peak_live_values(tape, &best_schedule);

    // Candidate 1: Bottom-up Sethi-Ullman / Ershov-number postorder DFS from outputs.
    // Optimal for expression trees and highly effective for tree-structured robotics dynamics DAGs.
    {
        // Compute Ershov register-demand numbers bottom-up over topological unit order.
        std::vector<uint32_t> reg_need(nu, 1u);
        std::vector<uint32_t> topo_in = init_in_degree;
        std::vector<uint32_t> q;
        q.reserve(nu);
        for (uint32_t u = 0; u < static_cast<uint32_t>(nu); ++u) {
            if (topo_in[u] == 0u) q.push_back(u);
        }
        std::vector<uint32_t> tmp_needs;
        for (size_t qi = 0; qi < q.size(); ++qi) {
            const uint32_t u = q[qi];
            if (dep_units_of[u].empty()) {
                reg_need[u] = static_cast<uint32_t>(std::max<size_t>(1u, units[u].member_nodes.size()));
            } else {
                tmp_needs.clear();
                for (uint32_t du : dep_units_of[u]) tmp_needs.push_back(reg_need[du]);
                std::sort(tmp_needs.begin(), tmp_needs.end(), std::greater<uint32_t>());
                uint32_t need = 0u;
                for (size_t k = 0; k < tmp_needs.size(); ++k) {
                    need = std::max(need, tmp_needs[k] + static_cast<uint32_t>(k));
                }
                reg_need[u] = std::max(need, static_cast<uint32_t>(units[u].member_nodes.size()));
            }
            for (uint32_t cu : consumers[u]) {
                if (--topo_in[cu] == 0u) q.push_back(cu);
            }
        }

        // Collect root units (outputs + any unit with zero consumers) and DFS heaviest-child-first.
        std::vector<uint32_t> roots;
        std::vector<uint8_t> is_root(nu, 0);
        for (const auto& out : outputs) {
            if (out.node_id < nodes.size()) {
                const int32_t ru = node_to_unit[out.node_id];
                if (ru >= 0 && !is_root[static_cast<size_t>(ru)]) {
                    is_root[static_cast<size_t>(ru)] = 1;
                    roots.push_back(static_cast<uint32_t>(ru));
                }
            }
        }
        for (uint32_t u = 0; u < static_cast<uint32_t>(nu); ++u) {
            if (consumers[u].empty() && !is_root[u]) {
                is_root[u] = 1;
                roots.push_back(u);
            }
        }

        // Helper to run Sethi-Ullman postorder DFS over a given root order and keep the best peak.
        auto try_dfs_root_order = [&](const std::vector<uint32_t>& root_order) {
            std::vector<uint8_t> visited(nu, 0);
            std::vector<uint8_t> emitted_u(nu, 0);
            std::vector<uint32_t> dfs_sched;
            dfs_sched.reserve(nodes.size());

            struct Frame { uint32_t u; size_t child_idx; std::vector<uint32_t> sorted_deps; };
            std::vector<Frame> stack;
            stack.reserve(256);

            auto make_frame = [&](uint32_t u) -> Frame {
                Frame f;
                f.u = u;
                f.child_idx = 0;
                f.sorted_deps = dep_units_of[u];
                std::sort(f.sorted_deps.begin(), f.sorted_deps.end(), [&](uint32_t x, uint32_t y) {
                    if (reg_need[x] != reg_need[y]) return reg_need[x] > reg_need[y];
                    return units[x].min_orig_id < units[y].min_orig_id;
                });
                return f;
            };

            for (uint32_t root : root_order) {
                if (visited[root]) continue;
                visited[root] = 1;
                stack.push_back(make_frame(root));
                while (!stack.empty()) {
                    Frame& top = stack.back();
                    if (top.child_idx < top.sorted_deps.size()) {
                        const uint32_t du = top.sorted_deps[top.child_idx++];
                        if (!visited[du]) {
                            visited[du] = 1;
                            stack.push_back(make_frame(du));
                        }
                    } else {
                        const uint32_t u = top.u;
                        stack.pop_back();
                        if (!emitted_u[u]) {
                            emitted_u[u] = 1;
                            for (uint32_t nid : units[u].member_nodes) dfs_sched.push_back(nid);
                        }
                    }
                }
            }
            if (dfs_sched.size() == best_schedule.size()) {
                const size_t dfs_peak = estimate_peak_live_values(tape, &dfs_sched);
                if (dfs_peak < best_peak) {
                    best_peak = dfs_peak;
                    best_schedule = std::move(dfs_sched);
                }
            }
        };

        // 1a. Natural root order
        try_dfs_root_order(roots);

        // 1b. Lightest-subtree-first (ascending Ershov demand, then reverse original ID so
        // leaf-side outputs finish and free limb intermediates before combining at the root).
        {
            std::vector<uint32_t> sorted_roots = roots;
            std::sort(sorted_roots.begin(), sorted_roots.end(), [&](uint32_t x, uint32_t y) {
                if (reg_need[x] != reg_need[y]) return reg_need[x] < reg_need[y];
                return units[x].min_orig_id < units[y].min_orig_id;
            });
            try_dfs_root_order(sorted_roots);
        }

        // 1c. Live-set-aware root clustering (two complementary scoring heuristics):
        //   mode 0: balance freed/touched live units vs newly opened subgraph size
        //   mode 1: strictly prioritize freeing/touching the most live intermediates first
        //           (keeps an active articulated limb's intermediates hot until finished)
        if (!roots.empty() && roots.size() <= 768u && nu <= 32768u) {
            std::vector<uint32_t> seen_stamp(nu, 0);
            std::vector<uint32_t> bnd_stamp(nu, 0);
            std::vector<uint32_t> bnd_hits(nu, 0);
            uint32_t cur_stamp = 0;
            std::vector<uint32_t> work_stack;
            work_stack.reserve(256);
            std::vector<uint32_t> mark_stack;
            mark_stack.reserve(256);

            for (int mode = 0; mode < 2; ++mode) {
                std::vector<uint8_t> done_u(nu, 0);
                std::vector<uint32_t> rem_cons(nu, 0);
                for (size_t u = 0; u < nu; ++u) {
                    rem_cons[u] = static_cast<uint32_t>(consumers[u].size());
                }

                auto score_root = [&](uint32_t r) -> int64_t {
                    if (done_u[r]) return std::numeric_limits<int64_t>::min() / 4;
                    ++cur_stamp;
                    if (cur_stamp == 0u) {
                        std::fill(seen_stamp.begin(), seen_stamp.end(), 0u);
                        std::fill(bnd_stamp.begin(), bnd_stamp.end(), 0u);
                        cur_stamp = 1u;
                    }
                    uint32_t new_cnt = 0u;
                    uint32_t freed_live = 0u;
                    uint32_t touched_live = 0u;
                    work_stack.clear();
                    work_stack.push_back(r);
                    seen_stamp[r] = cur_stamp;
                    while (!work_stack.empty()) {
                        const uint32_t u = work_stack.back();
                        work_stack.pop_back();
                        ++new_cnt;
                        if (new_cnt > 4096u) {
                            return static_cast<int64_t>(new_cnt) * 4;
                        }
                        for (uint32_t du : dep_units_of[u]) {
                            if (done_u[du]) {
                                const bool is_in =
                                    units[du].member_nodes.size() == 1u &&
                                    nodes[units[du].member_nodes[0]].op == TraceOp::Input;
                                if (bnd_stamp[du] != cur_stamp) {
                                    bnd_stamp[du] = cur_stamp;
                                    bnd_hits[du] = 1u;
                                    if (!is_in && rem_cons[du] > 0u) ++touched_live;
                                } else {
                                    ++bnd_hits[du];
                                }
                                if (rem_cons[du] > 0u && bnd_hits[du] == rem_cons[du]) {
                                    ++freed_live;
                                }
                            } else if (seen_stamp[du] != cur_stamp) {
                                seen_stamp[du] = cur_stamp;
                                work_stack.push_back(du);
                            }
                        }
                    }
                    if (mode == 0) {
                        return static_cast<int64_t>(new_cnt)
                             - static_cast<int64_t>(freed_live) * 32
                             - static_cast<int64_t>(touched_live) * 4;
                    }
                    // Mode 1: heavily reward freeing & finishing live intermediates before opening new subtrees.
                    return static_cast<int64_t>(new_cnt)
                         - static_cast<int64_t>(freed_live) * 256
                         - static_cast<int64_t>(touched_live) * 48;
                };

                std::vector<uint32_t> clustered_roots;
                clustered_roots.reserve(roots.size());
                std::vector<uint8_t> root_picked(roots.size(), 0);

                for (size_t picked = 0; picked < roots.size(); ++picked) {
                    size_t best_ri = 0;
                    int64_t best_score = std::numeric_limits<int64_t>::max();
                    for (size_t ri = 0; ri < roots.size(); ++ri) {
                        if (root_picked[ri]) continue;
                        const int64_t sc = score_root(roots[ri]);
                        if (sc < best_score) {
                            best_score = sc;
                            best_ri = ri;
                            if (done_u[roots[ri]]) break;
                        }
                    }
                    root_picked[best_ri] = 1;
                    const uint32_t chosen_root = roots[best_ri];
                    clustered_roots.push_back(chosen_root);
                    if (!done_u[chosen_root]) {
                        mark_stack.clear();
                        mark_stack.push_back(chosen_root);
                        done_u[chosen_root] = 1;
                        while (!mark_stack.empty()) {
                            const uint32_t u = mark_stack.back();
                            mark_stack.pop_back();
                            for (uint32_t du : dep_units_of[u]) {
                                if (rem_cons[du] > 0u) --rem_cons[du];
                                if (!done_u[du]) {
                                    done_u[du] = 1;
                                    mark_stack.push_back(du);
                                }
                            }
                        }
                    }
                }
                try_dfs_root_order(clustered_roots);
            }
        }
    }

    // Candidate 2: Urgency-weighted min-live list scheduler (prefers completing almost-dead parents).
    {
        std::vector<uint32_t> in_degree = init_in_degree;
        std::vector<uint32_t> remaining_uses = init_uses;
        std::vector<uint32_t> ready;
        ready.reserve(nu);
        for (uint32_t u = 0; u < static_cast<uint32_t>(nu); ++u) {
            if (in_degree[u] == 0u) ready.push_back(u);
        }

        std::vector<uint32_t> list_sched;
        list_sched.reserve(nodes.size());

        while (!ready.empty()) {
            size_t best_pos = 0;
            int32_t best_gain = std::numeric_limits<int32_t>::min();
            int32_t best_urgency = -1;
            int32_t best_fanout = std::numeric_limits<int32_t>::max();
            uint32_t best_orig = UINT32_MAX;

            const size_t scan_limit = ready.size() > 512u ? 512u : ready.size();
            const size_t start_idx = ready.size() - scan_limit;
            for (size_t ri = start_idx; ri < ready.size(); ++ri) {
                const uint32_t u = ready[ri];
                const Unit& unit = units[u];
                int32_t freed = 0;
                int32_t urgency = 0;
                for (uint32_t dep : unit.deps) {
                    const uint32_t ru = remaining_uses[dep];
                    if (ru == 1u) ++freed;
                    if (ru > 0u) urgency += static_cast<int32_t>(1024u / ru);
                }
                // Nodes with zero downstream consumers store eagerly and hold zero registers after emit.
                const bool is_leaf_out = consumers[u].empty();
                const bool is_pure_input =
                    unit.member_nodes.size() == 1u && nodes[unit.member_nodes[0]].op == TraceOp::Input;
                const int32_t created = is_leaf_out
                    ? 0
                    : (static_cast<int32_t>(unit.member_nodes.size()) + (is_pure_input ? 1 : 0));
                const int32_t gain = freed - created;
                const int32_t fanout = static_cast<int32_t>(consumers[u].size());

                if (gain > best_gain ||
                    (gain == best_gain && urgency > best_urgency) ||
                    (gain == best_gain && urgency == best_urgency && fanout < best_fanout) ||
                    (gain == best_gain && urgency == best_urgency && fanout == best_fanout &&
                     unit.min_orig_id < best_orig)) {
                    best_gain = gain;
                    best_urgency = urgency;
                    best_fanout = fanout;
                    best_orig = unit.min_orig_id;
                    best_pos = ri;
                }
            }

            const uint32_t chosen = ready[best_pos];
            ready[best_pos] = ready.back();
            ready.pop_back();

            const Unit& unit = units[chosen];
            for (uint32_t dep : unit.deps) {
                if (remaining_uses[dep] > 0u) --remaining_uses[dep];
            }
            for (uint32_t nid : unit.member_nodes) {
                list_sched.push_back(nid);
            }
            for (uint32_t cu : consumers[chosen]) {
                if (--in_degree[cu] == 0u) {
                    ready.push_back(cu);
                }
            }
        }
        if (list_sched.size() == best_schedule.size()) {
            const size_t list_peak = estimate_peak_live_values(tape, &list_sched);
            if (list_peak < best_peak) {
                best_peak = list_peak;
                best_schedule = std::move(list_sched);
            }
        }
    }

    return best_schedule;
}

size_t estimate_peak_live_values(
    const TraceTape& tape,
    const std::vector<uint32_t>* order
) {
    const auto& nodes = tape.nodes();
    const auto& calls = tape.calls();
    const auto& loops = tape.loops();

    std::vector<uint8_t> live, in_used;
    bool de = false, dl = false;
    compute_liveness(tape, live, in_used, de, dl);

    std::vector<uint32_t> default_order;
    const std::vector<uint32_t>& seq = [&]() -> const std::vector<uint32_t>& {
        if (order != nullptr) return *order;
        default_order.reserve(nodes.size());
        for (uint32_t i = 0; i < static_cast<uint32_t>(nodes.size()); ++i) {
            if (live[i] && nodes[i].op != TraceOp::Const) default_order.push_back(i);
        }
        return default_order;
    }();

    // Under eager output stores (all batched/staged Metal kernels and disjoint-buffer kernels),
    // each non-constant SSA value dies immediately after its last SSA consumer (or at definition
    // if it is stored directly to an output buffer with no further consumers).
    std::vector<uint32_t> last_use(nodes.size(), 0);
    for (uint32_t p = 0; p < static_cast<uint32_t>(seq.size()); ++p) {
        const uint32_t i = seq[p];
        last_use[i] = std::max(last_use[i], p);
        const TraceNode& n = nodes[i];
        auto touch = [&](uint32_t dep) {
            if (dep < nodes.size() && live[dep] && nodes[dep].op != TraceOp::Const) {
                last_use[dep] = std::max(last_use[dep], p);
            }
        };
        if (n.op == TraceOp::CallResult) {
            for (uint32_t arg : calls[n.a].args) touch(arg);
        } else if (n.op == TraceOp::LoopResult) {
            for (uint32_t s : loops[n.a].init_state) touch(s);
            for (uint32_t inv : loops[n.a].invariant_inputs) touch(inv);
        } else {
            const int arity = op_arity(n.op);
            if (arity >= 1) touch(n.a);
            if (arity >= 2) touch(n.b);
            if (arity >= 3) touch(n.c);
        }
    }

    std::vector<int32_t> delta(seq.size() + 2u, 0);
    for (uint32_t p = 0; p < static_cast<uint32_t>(seq.size()); ++p) {
        const uint32_t i = seq[p];
        ++delta[p];
        const uint32_t die = std::min(last_use[i] + 1u, static_cast<uint32_t>(seq.size() + 1u));
        --delta[die];
    }

    int32_t cur = 0;
    int32_t peak = 0;
    for (size_t p = 0; p < seq.size(); ++p) {
        cur += delta[p];
        if (cur > peak) peak = cur;
    }
    return static_cast<size_t>(std::max(peak, 0));
}

TraceTapeStats compute_tape_stats(const TraceTape& tape) {
    TraceTapeStats st;
    st.total_nodes = tape.nodes().size();
    st.output_count = tape.outputs().size();
    st.loop_count = tape.loops().size();
    st.call_count = tape.calls().size();
    for (const auto& n : tape.nodes()) {
        switch (n.op) {
            case TraceOp::Const:
                ++st.const_nodes;
                break;
            case TraceOp::Input:
                ++st.input_nodes;
                break;
            case TraceOp::Sqrt:
            case TraceOp::Rsqrt:
            case TraceOp::Sin:
            case TraceOp::Cos:
            case TraceOp::Atan2:
            case TraceOp::Exp:
            case TraceOp::Expm1:
            case TraceOp::Log:
            case TraceOp::Log1p:
            case TraceOp::Pow:
                ++st.trans_nodes;
                break;
            case TraceOp::Select:
                ++st.select_nodes;
                break;
            default:
                ++st.arith_nodes;
                break;
        }
    }
    for (const auto& lp : tape.loops()) {
        if (lp.body) st.loop_body_nodes += lp.body->nodes().size();
    }
    st.peak_live_values = estimate_peak_live_values(tape, nullptr);
    const auto sched = compute_live_range_schedule(tape);
    st.scheduled_peak_live_values = estimate_peak_live_values(tape, &sched);
    return st;
}

// ════════════════════════════════════════════════════════════════════════════
// Codegen Emitters (C++20 / C++20 SIMD / MetalSL / CUDA)
// ════════════════════════════════════════════════════════════════════════════

std::string emit_kernel(const TraceTape& tape, const CodegenOptions& opts) {
    const auto& in_slots = tape.input_slots();
    const auto& out_slots = tape.output_slots();

    const bool is_simd = (opts.target == CodegenTarget::Cpp20Simd);
    const bool single_precision =
        (opts.target == CodegenTarget::MetalSL || is_simd) ? true : opts.single_precision;
    const std::string scalar_type = is_simd ? "V" : (single_precision ? "float" : "double");

    std::vector<uint8_t> live, in_used;
    bool need_expm1 = false, need_log1p = false;
    compute_liveness(tape, live, in_used, need_expm1, need_log1p);

    std::vector<uint8_t> out_used(out_slots.size(), 0);
    for (const auto& out : tape.outputs()) {
        if (out.slot < out_slots.size()) out_used[out.slot] = 1;
    }

    std::vector<std::string> in_names(in_slots.size());
    std::vector<std::string> out_names(out_slots.size());
    for (size_t i = 0; i < in_slots.size(); ++i) {
        in_names[i] = "in_" + sanitize_ident(in_slots[i].name, "arg" + std::to_string(i));
    }
    for (size_t i = 0; i < out_slots.size(); ++i) {
        out_names[i] = "out_" + sanitize_ident(out_slots[i].name, "res" + std::to_string(i));
    }

    std::ostringstream os;
    os << "// Auto-generated by SteelRef TraceTape codegen (branch-free, sparse-pruned SSA)\n";
    if (opts.include_header) {
        switch (opts.target) {
            case CodegenTarget::Cpp20:
            case CodegenTarget::Cuda:
                os << "#include <cmath>\n#include <cstdint>\n\n";
                break;
            case CodegenTarget::Cpp20Simd:
                os << "#include <cstdint>\n\n";
                break;
            case CodegenTarget::MetalSL:
                os << "#include <metal_stdlib>\nusing namespace metal;\n\n";
                break;
        }
    }
    if (opts.target == CodegenTarget::MetalSL) {
        emit_metal_math_helpers(os, need_expm1, need_log1p);
    }

    const std::string fn_name = sanitize_ident(opts.function_name, "baked_kernel");
    switch (opts.target) {
        case CodegenTarget::Cpp20:
            if (opts.emit_extern_c) os << "extern \"C\" ";
            os << "void " << fn_name << "(\n";
            break;
        case CodegenTarget::Cpp20Simd:
            os << "template <typename V>\ninline void " << fn_name << "(\n";
            break;
        case CodegenTarget::MetalSL:
            os << "kernel void " << fn_name << "(\n";
            break;
        case CodegenTarget::Cuda:
            os << "__host__ __device__ inline void " << fn_name << "(\n";
            break;
    }

    uint32_t buf_idx = 0;
    const size_t total_params = in_slots.size() + out_slots.size();
    size_t p_idx = 0;
    for (size_t i = 0; i < in_slots.size(); ++i, ++p_idx) {
        const char* comma = (p_idx + 1 < total_params) ? "," : "";
        if (opts.target == CodegenTarget::MetalSL) {
            os << "    const device " << scalar_type << "* " << in_names[i]
               << " [[buffer(" << buf_idx++ << ")]]" << comma << "\n";
        } else {
            os << "    const " << scalar_type << "* __restrict__ " << in_names[i] << comma << "\n";
        }
    }
    for (size_t i = 0; i < out_slots.size(); ++i, ++p_idx) {
        const char* comma = (p_idx + 1 < total_params) ? "," : "";
        if (opts.target == CodegenTarget::MetalSL) {
            os << "    device " << scalar_type << "* " << out_names[i]
               << " [[buffer(" << buf_idx++ << ")]]" << comma << "\n";
        } else {
            os << "    " << scalar_type << "* __restrict__ " << out_names[i] << comma << "\n";
        }
    }
    os << ") {\n";

    for (size_t i = 0; i < in_slots.size(); ++i) {
        if (!in_used[i]) os << "    (void)" << in_names[i] << ";\n";
    }
    for (size_t i = 0; i < out_slots.size(); ++i) {
        if (!out_used[i]) os << "    (void)" << out_names[i] << ";\n";
    }

    EmitContext ctx;
    ctx.target = opts.target;
    ctx.single_precision = single_precision;
    ctx.schedule_live_range = opts.schedule_live_range;
    ctx.enable_sincos_fusion = opts.enable_sincos_fusion;
    emit_ssa_body(os, tape, ctx, in_names, out_names, "    ", "", true);
    os << "}\n";
    return os.str();
}

std::string emit_metal_batched_world_step(
    const TraceTape& tape,
    const std::string& prefix,
    int32_t nq,
    int32_t nd,
    bool schedule_live_range,
    bool enable_sincos_fusion
) {
    const std::string pfx = sanitize_ident(prefix, "baked_world");
    std::vector<uint8_t> live, in_used;
    bool need_expm1 = false, need_log1p = false;
    compute_liveness(tape, live, in_used, need_expm1, need_log1p);

    std::ostringstream os;
    os << "// Auto-generated by SteelRef TraceTape Metal batched full-step codegen (1 thread = 1 world)\n"
       << "#include <metal_stdlib>\nusing namespace metal;\n\n";
    emit_metal_math_helpers(os, need_expm1, need_log1p);

    os << "struct BakedStepParams {\n"
       << "    uint worldCount;\n"
       << "    uint substeps;\n"
       << "    uint ctrlPerWorld;\n"
       << "    float dt;\n"
       << "    float gx;\n"
       << "    float gy;\n"
       << "    float gz;\n"
       << "    uint iterations;\n"
       << "};\n\n";

    // Register-resident 1-substep inline device function.
    // Input slots: 0:q, 1:qd, 2:tpos, 3:tvel, 4:atau, 5:grav, 6:dt [, extra optional slots].
    os << "static inline void " << pfx << "_step_reg(\n"
       << "    thread float* rq,\n"
       << "    thread float* rqd,\n"
       << "    const thread float* rtpos,\n"
       << "    const thread float* rtvel,\n"
       << "    const thread float* ratau,\n"
       << "    const thread float* rgrav,\n"
       << "    const thread float* rdt\n"
       << ") {\n"
       << "    float nq_out[" << std::max(1, nq) << "];\n"
       << "    float nqd_out[" << std::max(1, nd) << "];\n";

    std::vector<std::string> in_pfx = {"rq", "rqd", "rtpos", "rtvel", "ratau", "rgrav", "rdt"};
    std::vector<std::string> out_pfx = {"nq_out", "nqd_out"};
    EmitContext ctx{CodegenTarget::MetalSL, true, schedule_live_range, enable_sincos_fusion};
    emit_ssa_body(os, tape, ctx, in_pfx, out_pfx, "    ", "", true);

    for (int32_t i = 0; i < nq; ++i) os << "    rq[" << i << "] = nq_out[" << i << "];\n";
    for (int32_t i = 0; i < nd; ++i) os << "    rqd[" << i << "] = nqd_out[" << i << "];\n";
    os << "}\n\n";

    auto emit_entry = [&](const std::string& suffix, bool fused_frame, bool soa) {
        os << "kernel void " << pfx << "_" << suffix << "(\n"
           << "    constant BakedStepParams& P [[buffer(0)]],\n"
           << "    device float* qBuf [[buffer(1)]],\n"
           << "    device float* qdBuf [[buffer(2)]],\n"
           << "    const device float* tposBuf [[buffer(3)]],\n"
           << "    const device float* tvelBuf [[buffer(4)]],\n"
           << "    const device float* atauBuf [[buffer(5)]],\n"
           << "    uint w [[thread_position_in_grid]]\n"
           << ") {\n"
           << "    if (w >= P.worldCount) return;\n"
           << "    const uint W = P.worldCount;\n"
           << "    (void)W;\n"
           << "    float rq[" << std::max(1, nq) << "];\n"
           << "    float rqd[" << std::max(1, nd) << "];\n"
           << "    float rtpos[" << std::max(1, nd) << "];\n"
           << "    float rtvel[" << std::max(1, nd) << "];\n"
           << "    float ratau[" << std::max(1, nd) << "];\n"
           << "    const float rgrav[3] = {P.gx, P.gy, P.gz};\n"
           << "    const float rdt[1] = {P.dt};\n";
        if (!soa) {
            os << "    const uint qb = w * " << nq << "u;\n"
               << "    const uint db = w * " << nd << "u;\n"
               << "    const uint cb = P.ctrlPerWorld != 0u ? db : 0u;\n";
            for (int32_t i = 0; i < nq; ++i) os << "    rq[" << i << "] = qBuf[qb + " << i << "u];\n";
            for (int32_t i = 0; i < nd; ++i) os << "    rqd[" << i << "] = qdBuf[db + " << i << "u];\n";
            for (int32_t i = 0; i < nd; ++i) {
                os << "    rtpos[" << i << "] = tposBuf[cb + " << i << "u];\n";
                os << "    rtvel[" << i << "] = tvelBuf[cb + " << i << "u];\n";
                os << "    ratau[" << i << "] = atauBuf[cb + " << i << "u];\n";
            }
        } else {
            os << "    const uint cw = P.ctrlPerWorld != 0u ? w : 0u;\n"
               << "    const uint cW = P.ctrlPerWorld != 0u ? W : 1u;\n";
            for (int32_t i = 0; i < nq; ++i) os << "    rq[" << i << "] = qBuf[" << i << "u * W + w];\n";
            for (int32_t i = 0; i < nd; ++i) os << "    rqd[" << i << "] = qdBuf[" << i << "u * W + w];\n";
            for (int32_t i = 0; i < nd; ++i) {
                os << "    rtpos[" << i << "] = tposBuf[" << i << "u * cW + cw];\n";
                os << "    rtvel[" << i << "] = tvelBuf[" << i << "u * cW + cw];\n";
                os << "    ratau[" << i << "] = atauBuf[" << i << "u * cW + cw];\n";
            }
        }
        if (fused_frame) {
            os << "    for (uint s = 0u; s < P.substeps; ++s) {\n"
               << "        " << pfx << "_step_reg(rq, rqd, rtpos, rtvel, ratau, rgrav, rdt);\n"
               << "    }\n";
        } else {
            os << "    " << pfx << "_step_reg(rq, rqd, rtpos, rtvel, ratau, rgrav, rdt);\n";
        }
        if (!soa) {
            for (int32_t i = 0; i < nq; ++i) os << "    qBuf[qb + " << i << "u] = rq[" << i << "];\n";
            for (int32_t i = 0; i < nd; ++i) os << "    qdBuf[db + " << i << "u] = rqd[" << i << "];\n";
        } else {
            for (int32_t i = 0; i < nq; ++i) os << "    qBuf[" << i << "u * W + w] = rq[" << i << "];\n";
            for (int32_t i = 0; i < nd; ++i) os << "    qdBuf[" << i << "u * W + w] = rqd[" << i << "];\n";
        }
        os << "}\n\n";
    };

    emit_entry("substep_aos", false, false);
    emit_entry("frame_aos", true, false);
    emit_entry("substep_soa", false, true);
    emit_entry("frame_soa", true, true);

    // SteelMetalSolver-compatible full-step entry point (reads packed bControls = [tpos(N*nd), tvel(N*nd), atau(N*nd)]).
    os << "kernel void " << pfx << "_solver_full_step(\n"
       << "    constant BakedStepParams& P [[buffer(0)]],\n"
       << "    device float* qBuf [[buffer(1)]],\n"
       << "    device float* qdBuf [[buffer(2)]],\n"
       << "    const device float* ctrlBuf [[buffer(3)]],\n"
       << "    uint w [[thread_position_in_grid]]\n"
       << ") {\n"
       << "    if (w >= P.worldCount) return;\n"
       << "    const uint totalDofs = P.worldCount * " << nd << "u;\n"
       << "    const uint qb = w * " << nq << "u;\n"
       << "    const uint db = w * " << nd << "u;\n"
       << "    float rq[" << std::max(1, nq) << "];\n"
       << "    float rqd[" << std::max(1, nd) << "];\n"
       << "    float rtpos[" << std::max(1, nd) << "];\n"
       << "    float rtvel[" << std::max(1, nd) << "];\n"
       << "    float ratau[" << std::max(1, nd) << "];\n"
       << "    const float rgrav[3] = {P.gx, P.gy, P.gz};\n"
       << "    const float rdt[1] = {P.dt};\n";
    for (int32_t i = 0; i < nq; ++i) os << "    rq[" << i << "] = qBuf[qb + " << i << "u];\n";
    for (int32_t i = 0; i < nd; ++i) {
        os << "    rqd[" << i << "] = qdBuf[db + " << i << "u];\n";
        os << "    rtpos[" << i << "] = ctrlBuf[db + " << i << "u];\n";
        os << "    rtvel[" << i << "] = ctrlBuf[totalDofs + db + " << i << "u];\n";
        os << "    ratau[" << i << "] = ctrlBuf[2u * totalDofs + db + " << i << "u];\n";
    }
    os << "    for (uint s = 0u; s < P.substeps; ++s) {\n"
       << "        " << pfx << "_step_reg(rq, rqd, rtpos, rtvel, ratau, rgrav, rdt);\n"
       << "    }\n";
    for (int32_t i = 0; i < nq; ++i) os << "    qBuf[qb + " << i << "u] = rq[" << i << "];\n";
    for (int32_t i = 0; i < nd; ++i) os << "    qdBuf[db + " << i << "u] = rqd[" << i << "];\n";
    os << "}\n";

    return os.str();
}

std::string emit_metal_batched_world_dynamics(
    const TraceTape& tape,
    const std::string& prefix,
    int32_t nq,
    int32_t nd,
    int32_t nb,
    int32_t lnz_count,
    bool schedule_live_range,
    bool enable_sincos_fusion
) {
    const std::string pfx = sanitize_ident(prefix, "baked_dyn");
    std::vector<uint8_t> live, in_used;
    bool need_expm1 = false, need_log1p = false;
    compute_liveness(tape, live, in_used, need_expm1, need_log1p);

    std::ostringstream os;
    os << "// Auto-generated by SteelRef TraceTape Metal batched dynamics codegen (1 thread = 1 world)\n"
       << "#include <metal_stdlib>\nusing namespace metal;\n\n";
    emit_metal_math_helpers(os, need_expm1, need_log1p);

    os << "struct BakedDynParams {\n"
       << "    uint worldCount;\n"
       << "    uint ctrlPerWorld;\n"
       << "    float dt;\n"
       << "    float gx;\n"
       << "    float gy;\n"
       << "    float gz;\n"
       << "};\n\n";

    auto emit_entry = [&](const std::string& suffix, bool soa) {
        os << "kernel void " << pfx << "_" << suffix << "(\n"
           << "    constant BakedDynParams& P [[buffer(0)]],\n"
           << "    const device float* qBuf [[buffer(1)]],\n"
           << "    const device float* qdBuf [[buffer(2)]],\n"
           << "    const device float* tposBuf [[buffer(3)]],\n"
           << "    const device float* tvelBuf [[buffer(4)]],\n"
           << "    const device float* atauBuf [[buffer(5)]],\n"
           << "    device float* posOut [[buffer(6)]],\n"
           << "    device float* rotOut [[buffer(7)]],\n"
           << "    device float* lnzOut [[buffer(8)]],\n"
           << "    device float* vhatOut [[buffer(9)]],\n"
           << "    uint w [[thread_position_in_grid]]\n"
           << ") {\n"
           << "    if (w >= P.worldCount) return;\n"
           << "    const uint W = P.worldCount;\n"
           << "    (void)W; (void)tposBuf; (void)tvelBuf; (void)atauBuf;\n"
           << "    const float rgrav[3] = {P.gx, P.gy, P.gz};\n"
           << "    const float rdt[1] = {P.dt};\n";

        if (!soa) {
            os << "    const device float* rq = qBuf + w * " << nq << "u;\n"
               << "    const device float* rqd = qdBuf + w * " << nd << "u;\n"
               << "    const uint cb = P.ctrlPerWorld != 0u ? (w * " << nd << "u) : 0u;\n"
               << "    const device float* rtpos = tposBuf + cb;\n"
               << "    const device float* rtvel = tvelBuf + cb;\n"
               << "    const device float* ratau = atauBuf + cb;\n"
               << "    device float* opos = posOut + w * " << (3 * nb) << "u;\n"
               << "    device float* orot = rotOut + w * " << (4 * nb) << "u;\n"
               << "    device float* olnz = lnzOut + w * " << std::max(1, lnz_count) << "u;\n"
               << "    device float* ovhat = vhatOut + w * " << nd << "u;\n"
               << "    (void)cb; (void)rtpos; (void)rtvel; (void)ratau;\n";
            std::vector<std::string> in_pfx = {"rq", "rqd", "rtpos", "rtvel", "ratau", "rgrav", "rdt"};
            std::vector<std::string> out_pfx = {"opos", "orot", "olnz", "ovhat"};
            EmitContext ctx{CodegenTarget::MetalSL, true, schedule_live_range, enable_sincos_fusion};
            emit_ssa_body(os, tape, ctx, in_pfx, out_pfx, "    ", "", true);
        } else {
            os << "    float rq[" << std::max(1, nq) << "];\n"
               << "    float rqd[" << std::max(1, nd) << "];\n"
               << "    float rtpos[" << std::max(1, nd) << "];\n"
               << "    float rtvel[" << std::max(1, nd) << "];\n"
               << "    float ratau[" << std::max(1, nd) << "];\n"
               << "    const uint cw = P.ctrlPerWorld != 0u ? w : 0u;\n"
               << "    const uint cW = P.ctrlPerWorld != 0u ? W : 1u;\n";
            for (int32_t i = 0; i < nq; ++i) os << "    rq[" << i << "] = qBuf[" << i << "u * W + w];\n";
            for (int32_t i = 0; i < nd; ++i) os << "    rqd[" << i << "] = qdBuf[" << i << "u * W + w];\n";
            if (in_used.size() > 2 && in_used[2]) {
                for (int32_t i = 0; i < nd; ++i) os << "    rtpos[" << i << "] = tposBuf[" << i << "u * cW + cw];\n";
            }
            if (in_used.size() > 3 && in_used[3]) {
                for (int32_t i = 0; i < nd; ++i) os << "    rtvel[" << i << "] = tvelBuf[" << i << "u * cW + cw];\n";
            }
            if (in_used.size() > 4 && in_used[4]) {
                for (int32_t i = 0; i < nd; ++i) os << "    ratau[" << i << "] = atauBuf[" << i << "u * cW + cw];\n";
            }
            os << "    float opos[" << std::max(1, 3 * nb) << "];\n"
               << "    float orot[" << std::max(1, 4 * nb) << "];\n"
               << "    float olnz[" << std::max(1, lnz_count) << "];\n"
               << "    float ovhat[" << std::max(1, nd) << "];\n";
            std::vector<std::string> in_pfx = {"rq", "rqd", "rtpos", "rtvel", "ratau", "rgrav", "rdt"};
            std::vector<std::string> out_pfx = {"opos", "orot", "olnz", "ovhat"};
            EmitContext ctx{CodegenTarget::MetalSL, true, schedule_live_range, enable_sincos_fusion};
            emit_ssa_body(os, tape, ctx, in_pfx, out_pfx, "    ", "", true);
            for (int32_t i = 0; i < 3 * nb; ++i) os << "    posOut[" << i << "u * W + w] = opos[" << i << "];\n";
            for (int32_t i = 0; i < 4 * nb; ++i) os << "    rotOut[" << i << "u * W + w] = orot[" << i << "];\n";
            for (int32_t i = 0; i < lnz_count; ++i) os << "    lnzOut[" << i << "u * W + w] = olnz[" << i << "];\n";
            for (int32_t i = 0; i < nd; ++i) os << "    vhatOut[" << i << "u * W + w] = ovhat[" << i << "];\n";
        }
        os << "}\n\n";
    };

    emit_entry("dynamics_aos", false);
    emit_entry("dynamics_soa", true);
    return os.str();
}

std::string emit_metal_solver_dynamics_hook(
    const TraceTape& tape,
    const std::string& prefix,
    const SolverDynamicsMetalLayout& layout
) {
    const std::string pfx = sanitize_ident(prefix, "compiled_solver");
    std::vector<uint8_t> live, in_used;
    bool need_expm1 = false, need_log1p = false;
    compute_liveness(tape, live, in_used, need_expm1, need_log1p);

    const int32_t nq = layout.coords_per_world;
    const int32_t nd = layout.dofs_per_world;
    const int32_t nb = layout.bodies_per_world;
    const int32_t na = layout.arts_per_world;
    const int32_t lpw = layout.l_floats_per_world;
    const size_t lnz_count = layout.lnz_world_offsets.size();

    std::ostringstream os;
    os << "// Auto-generated by SteelRef TraceTape drop-in SteelMetalSolver dynamics kernel\n"
       << "#include <metal_stdlib>\nusing namespace metal;\n\n";
    emit_metal_math_helpers(os, need_expm1, need_log1p);

    os << "struct CompiledSolverDynParams {\n"
       << "    uint worldCount;\n"
       << "    uint refreshMass;\n"
       << "    float dt;\n"
       << "    float gx;\n"
       << "    float gy;\n"
       << "    float gz;\n"
       << "    uint hasWorldGravity;\n"
       << "    uint _pad;\n"
       << "};\n\n"
       << "struct XFormGPU { float4 p; float4 q; };\n\n"
       << "kernel void " << pfx << "_solver_dynamics(\n"
       << "    constant CompiledSolverDynParams& P [[buffer(0)]],\n"
       << "    const device float* qBuf [[buffer(1)]],\n"
       << "    const device float* qdBuf [[buffer(2)]],\n"
       << "    const device float* ctrlBuf [[buffer(3)]],\n"
       << "    device XFormGPU* bodyQ [[buffer(4)]],\n"
       << "    device float4* bodyComWorld [[buffer(5)]],\n"
       << "    device float4* artOrigin [[buffer(6)]],\n"
       << "    device float* jointS [[buffer(7)]],\n"
       << "    device float* qdWork [[buffer(8)]],\n"
       << "    device float* Lbuf [[buffer(9)]],\n"
       << "    device float* vHat [[buffer(10)]],\n"
       << "    device float* bodySpeed [[buffer(11)]],\n"
       << "    const device float4* worldGravity [[buffer(12)]],\n"
       << "    uint w [[thread_position_in_grid]]\n"
       << ") {\n"
       << "    if (w >= P.worldCount) return;\n"
       << "    const uint totalDofs = P.worldCount * " << nd << "u;\n"
       << "    const device float* rq = qBuf + w * " << nq << "u;\n"
       << "    const device float* rqd = qdBuf + w * " << nd << "u;\n"
       << "    const device float* rtpos = ctrlBuf + w * " << nd << "u;\n"
       << "    const device float* rtvel = ctrlBuf + totalDofs + w * " << nd << "u;\n"
       << "    const device float* ratau = ctrlBuf + 2u * totalDofs + w * " << nd << "u;\n"
       << "    const float3 gvec = P.hasWorldGravity != 0u ? worldGravity[w * " << na << "u].xyz : float3(P.gx, P.gy, P.gz);\n"
       << "    const float rgrav[3] = {gvec.x, gvec.y, gvec.z};\n"
       << "    const float rdt[1] = {P.dt};\n"
       << "    (void)rq; (void)rqd; (void)rtpos; (void)rtvel; (void)ratau;\n";

    // Output slots of `trace_world_solver_dynamics`:
    //   0: body_pos[3*nb]
    //   1: body_rot[4*nb]
    //   2: body_com[3*nb]
    //   3: art_origin[3*na]
    //   4: joint_s[6*nd]
    //   5: qd_work[nd]
    //   6: L_nz[lnz_count]
    //   7: v_hat[nd]
    //   8: body_speed[nb]
    // Emit SSA body directly into compact local outputs, then scatter directly into SteelMetalSolver buffers.
    const auto& nodes = tape.nodes();
    std::vector<std::string> in_pfx = {"rq", "rqd", "rtpos", "rtvel", "ratau", "rgrav", "rdt"};
    std::vector<std::string> no_out(tape.output_slots().size());
    EmitContext ctx{CodegenTarget::MetalSL, true, layout.schedule_live_range, layout.enable_sincos_fusion};
    emit_ssa_body(os, tape, ctx, in_pfx, no_out, "    ", "", false);

    // Build lookup for output node IDs by (slot, index)
    std::vector<std::vector<uint32_t>> out_map(tape.output_slots().size());
    for (size_t s = 0; s < tape.output_slots().size(); ++s) {
        out_map[s].assign(tape.output_slots()[s].size, 0u);
    }
    for (const auto& o : tape.outputs()) {
        if (o.slot < out_map.size() && o.index < out_map[o.slot].size()) {
            out_map[o.slot][o.index] = o.node_id;
        }
    }
    auto ref = [&](uint32_t id) -> std::string {
        if (nodes[id].op == TraceOp::Const) return format_literal(nodes[id].imm, true);
        if (op_is_bool(nodes[id].op)) return "(v" + std::to_string(id) + " ? 1.0f : 0.0f)";
        return "v" + std::to_string(id);
    };

    // Scatter poses, COMs, and speeds
    os << "    const uint bBase = w * " << nb << "u;\n";
    for (int32_t b = 0; b < nb; ++b) {
        os << "    bodyQ[bBase + " << b << "u] = XFormGPU{float4("
           << ref(out_map[0][static_cast<size_t>(3 * b + 0)]) << ", "
           << ref(out_map[0][static_cast<size_t>(3 * b + 1)]) << ", "
           << ref(out_map[0][static_cast<size_t>(3 * b + 2)]) << ", 0.0f), float4("
           << ref(out_map[1][static_cast<size_t>(4 * b + 0)]) << ", "
           << ref(out_map[1][static_cast<size_t>(4 * b + 1)]) << ", "
           << ref(out_map[1][static_cast<size_t>(4 * b + 2)]) << ", "
           << ref(out_map[1][static_cast<size_t>(4 * b + 3)]) << ")};\n";
        os << "    bodyComWorld[bBase + " << b << "u] = float4("
           << ref(out_map[2][static_cast<size_t>(3 * b + 0)]) << ", "
           << ref(out_map[2][static_cast<size_t>(3 * b + 1)]) << ", "
           << ref(out_map[2][static_cast<size_t>(3 * b + 2)]) << ", 0.0f);\n";
        os << "    bodySpeed[bBase + " << b << "u] = " << ref(out_map[8][static_cast<size_t>(b)]) << ";\n";
    }
    os << "    const uint aBase = w * " << na << "u;\n";
    for (int32_t a = 0; a < na; ++a) {
        os << "    artOrigin[aBase + " << a << "u] = float4("
           << ref(out_map[3][static_cast<size_t>(3 * a + 0)]) << ", "
           << ref(out_map[3][static_cast<size_t>(3 * a + 1)]) << ", "
           << ref(out_map[3][static_cast<size_t>(3 * a + 2)]) << ", 0.0f);\n";
    }
    os << "    const uint dBase = w * " << nd << "u;\n";
    for (int32_t d = 0; d < nd; ++d) {
        os << "    qdWork[dBase + " << d << "u] = " << ref(out_map[5][static_cast<size_t>(d)]) << ";\n";
        os << "    vHat[dBase + " << d << "u] = " << ref(out_map[7][static_cast<size_t>(d)]) << ";\n";
        for (int k = 0; k < 6; ++k) {
            os << "    jointS[(dBase + " << d << "u) * 6u + " << k << "u] = "
               << ref(out_map[4][static_cast<size_t>(6 * d + k)]) << ";\n";
        }
    }
    if (lpw > 0 && lnz_count > 0) {
        os << "    if (P.refreshMass != 0u) {\n"
           << "        device float* Ldst = Lbuf + w * " << lpw << "u;\n";
        for (size_t k = 0; k < lnz_count; ++k) {
            os << "        Ldst[" << layout.lnz_world_offsets[k] << "u] = "
               << ref(out_map[6][k]) << ";\n";
        }
        os << "    }\n";
    }
    os << "}\n";
    return os.str();
}

std::string emit_metal_staged_dynamics(
    const StagedDynamicsPlan& plan,
    const std::string& prefix,
    bool schedule_live_range,
    bool enable_sincos_fusion
) {
    const std::string pfx = sanitize_ident(prefix, "staged_dyn");
    std::vector<uint8_t> l0, i0, l1, i1;
    bool e0 = false, lg0 = false, e1 = false, lg1 = false;
    compute_liveness(plan.stage0_fk_rnea_crba, l0, i0, e0, lg0);
    compute_liveness(plan.stage1_factor_predict, l1, i1, e1, lg1);

    std::ostringstream os;
    os << "// Auto-generated by SteelRef TraceTape 2-stage fissioned Metal dynamics codegen\n"
       << "#include <metal_stdlib>\nusing namespace metal;\n\n";
    emit_metal_math_helpers(os, e0 || e1, lg0 || lg1);

    os << "struct StagedDynParams {\n"
       << "    uint worldCount;\n"
       << "    uint ctrlPerWorld;\n"
       << "    float dt;\n"
       << "    float gx;\n"
       << "    float gy;\n"
       << "    float gz;\n"
       << "};\n\n";

    // Stage 0: FK + RNEA + CRBA -> (body_pos, body_rot, H_nz, tau, qd_work)
    os << "kernel void " << pfx << "_stage0(\n"
       << "    constant StagedDynParams& P [[buffer(0)]],\n"
       << "    const device float* qBuf [[buffer(1)]],\n"
       << "    const device float* qdBuf [[buffer(2)]],\n"
       << "    const device float* tposBuf [[buffer(3)]],\n"
       << "    const device float* tvelBuf [[buffer(4)]],\n"
       << "    const device float* atauBuf [[buffer(5)]],\n"
       << "    device float* posOut [[buffer(6)]],\n"
       << "    device float* rotOut [[buffer(7)]],\n"
       << "    device float* hnzOut [[buffer(8)]],\n"
       << "    device float* tauOut [[buffer(9)]],\n"
       << "    device float* qdWorkOut [[buffer(10)]],\n"
       << "    uint w [[thread_position_in_grid]]\n"
       << ") {\n"
       << "    if (w >= P.worldCount) return;\n"
       << "    const float rgrav[3] = {P.gx, P.gy, P.gz};\n"
       << "    const float rdt[1] = {P.dt};\n"
       << "    const device float* rq = qBuf + w * " << plan.coords_per_world << "u;\n"
       << "    const device float* rqd = qdBuf + w * " << plan.dofs_per_world << "u;\n"
       << "    const uint cb = P.ctrlPerWorld != 0u ? (w * " << plan.dofs_per_world << "u) : 0u;\n"
       << "    const device float* rtpos = tposBuf + cb;\n"
       << "    const device float* rtvel = tvelBuf + cb;\n"
       << "    const device float* ratau = atauBuf + cb;\n"
       << "    device float* opos = posOut + w * " << (3 * plan.bodies_per_world) << "u;\n"
       << "    device float* orot = rotOut + w * " << (4 * plan.bodies_per_world) << "u;\n"
       << "    device float* ohnz = hnzOut + w * " << std::max(1, plan.hnz_count) << "u;\n"
       << "    device float* otau = tauOut + w * " << std::max(1, plan.dofs_per_world) << "u;\n"
       << "    device float* oqdw = qdWorkOut + w * " << std::max(1, plan.dofs_per_world) << "u;\n"
       << "    (void)cb; (void)rtpos; (void)rtvel; (void)ratau;\n";
    EmitContext ctx{CodegenTarget::MetalSL, true, schedule_live_range, enable_sincos_fusion};
    emit_ssa_body(
        os, plan.stage0_fk_rnea_crba, ctx,
        {"rq", "rqd", "rtpos", "rtvel", "ratau", "rgrav", "rdt"},
        {"opos", "orot", "ohnz", "otau", "oqdw"},
        "    ", "s0_", true);
    os << "}\n\n";

    // Stage 1: ReverseTreeCholesky + Predictor -> (L_nz, v_hat)
    os << "kernel void " << pfx << "_stage1(\n"
       << "    constant StagedDynParams& P [[buffer(0)]],\n"
       << "    const device float* hnzIn [[buffer(1)]],\n"
       << "    const device float* tauIn [[buffer(2)]],\n"
       << "    const device float* qdWorkIn [[buffer(3)]],\n"
       << "    device float* lnzOut [[buffer(4)]],\n"
       << "    device float* vhatOut [[buffer(5)]],\n"
       << "    uint w [[thread_position_in_grid]]\n"
       << ") {\n"
       << "    if (w >= P.worldCount) return;\n"
       << "    const float rdt[1] = {P.dt};\n"
       << "    const device float* rhnz = hnzIn + w * " << std::max(1, plan.hnz_count) << "u;\n"
       << "    const device float* rtau = tauIn + w * " << std::max(1, plan.dofs_per_world) << "u;\n"
       << "    const device float* rqdw = qdWorkIn + w * " << std::max(1, plan.dofs_per_world) << "u;\n"
       << "    device float* olnz = lnzOut + w * " << std::max(1, plan.lnz_count) << "u;\n"
       << "    device float* ovhat = vhatOut + w * " << std::max(1, plan.dofs_per_world) << "u;\n";
    emit_ssa_body(
        os, plan.stage1_factor_predict, ctx,
        {"rhnz", "rtau", "rqdw", "rdt"},
        {"olnz", "ovhat"},
        "    ", "s1_", true);
    os << "}\n";

    return os.str();
}

}  // namespace steel_ref
