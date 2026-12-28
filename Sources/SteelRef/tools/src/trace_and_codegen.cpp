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
                if (inputs != nullptr &&
                    n.input_slot < tape.input_slots().size() &&
                    inputs[n.input_slot] != nullptr) {
                    val[i] = inputs[n.input_slot][n.input_index];
                } else {
                    val[i] = F(0);
                }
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
                        if (lp.trip_count_input_slot != UINT32_MAX) {
                            trips = 0u;
                            if (lp.trip_count_input_slot < tape.input_slots().size() &&
                                inputs != nullptr &&
                                inputs[lp.trip_count_input_slot] != nullptr) {
                                const double raw_t = static_cast<double>(
                                    inputs[lp.trip_count_input_slot][lp.trip_count_input_index]);
                                if (std::isfinite(raw_t) && raw_t > 0.0) {
                                    trips = (raw_t < 1048576.0)
                                        ? static_cast<uint32_t>(raw_t + 0.5)
                                        : 1048576u;
                                }
                            }
                        }
                        const F dummy = F(0);
                        if (lp.body) {
                            for (uint32_t it = 0; it < trips; ++it) {
                                next_st = st;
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
        if (outputs != nullptr &&
            out.slot < tape.output_slots().size() &&
            outputs[out.slot] != nullptr &&
            out.node_id < val.size()) {
            outputs[out.slot][out.index] = val[out.node_id];
        }
    }
}

std::string format_literal(double v, bool single_precision) {
    if (single_precision) {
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
        std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(fv));
        std::string s(buf);
        if (s.find('.') == std::string::npos &&
            s.find('e') == std::string::npos &&
            s.find('E') == std::string::npos) {
            s += ".0";
        }
        s += 'f';
        return s;
    }
    if (!std::isfinite(v)) {
        if (std::isnan(v)) return "static_cast<double>(NAN)";
        return v > 0.0 ? "static_cast<double>(INFINITY)" : "static_cast<double>(-INFINITY)";
    }
    if (v == 0.0) {
        return "0.0";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    std::string s(buf);
    if (s.find('.') == std::string::npos &&
        s.find('e') == std::string::npos &&
        s.find('E') == std::string::npos) {
        s += ".0";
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
                case TraceOp::Rsqrt: return "steel_rsqrt";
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

    const bool do_eager_outputs = emit_outputs && ctx.eager_output_stores;
    std::vector<std::vector<size_t>> eager_outs_for_node;
    if (do_eager_outputs) {
        eager_outs_for_node.resize(nodes.size());
        for (size_t oi : final_outputs) {
            const auto& out = outputs[oi];
            if (out.slot < out_expr_prefix.size() && !out_expr_prefix[out.slot].empty() &&
                out.node_id < nodes.size() && nodes[out.node_id].op != TraceOp::Const) {
                eager_outs_for_node[out.node_id].push_back(oi);
            }
        }
    }

    const bool is_simd = (ctx.target == CodegenTarget::Cpp20Simd);
    const bool single_prec = (ctx.target == CodegenTarget::MetalSL) ? true : ctx.single_precision;
    const std::string scalar_ty = is_simd ? "V" : (single_prec ? "float" : "double");
    const std::string zero_lit = single_prec ? "0.0f" : "0.0";
    const std::string one_lit = single_prec ? "1.0f" : "1.0";

    auto vname = [&](uint32_t id) -> std::string {
        return var_prefix + "v" + std::to_string(id);
    };

    auto ref_scalar = [&](uint32_t id) -> std::string {
        if (nodes[id].op == TraceOp::Const) {
            if (is_simd) return "s_const<V>(" + format_literal(nodes[id].imm, single_prec) + ")";
            return format_literal(nodes[id].imm, single_prec);
        }
        if (op_is_bool(nodes[id].op)) {
            if (is_simd) return "s_select(" + vname(id) + ", s_const<V>(" + one_lit + "), s_const<V>(" + zero_lit + "))";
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
        if (is_simd) return "s_ne(" + vname(id) + ", s_const<V>(" + zero_lit + "))";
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
            if (cid >= calls.size()) {
                os << indent << "const " << (is_simd ? "auto" : scalar_ty) << " " << vname(i)
                   << " = " << (is_simd ? ("s_const<V>(" + zero_lit + ")") : zero_lit) << ";\n";
                emitted_node[i] = 1;
                emit_eager_for(i);
                continue;
            }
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
            if (lid >= loops.size()) {
                os << indent << "const " << (is_simd ? "auto" : scalar_ty) << " " << vname(i)
                   << " = " << (is_simd ? ("s_const<V>(" + zero_lit + ")") : zero_lit) << ";\n";
                emitted_node[i] = 1;
                emit_eager_for(i);
                continue;
            }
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
                const std::string uint_ty = (ctx.target == CodegenTarget::MetalSL) ? "uint" : "uint32_t";
                const bool has_runtime_trips = (lp.trip_count_input_slot != UINT32_MAX);
                const bool valid_runtime_slot =
                    has_runtime_trips &&
                    lp.trip_count_input_slot < in_expr_prefix.size() &&
                    !in_expr_prefix[lp.trip_count_input_slot].empty();
                const std::string half_lit = single_prec ? "0.5f" : "0.5";
                const std::string cap_lit = single_prec ? "1048576.0f" : "1048576.0";
                const std::string inf_lit = single_prec ? "INFINITY" : "static_cast<double>(INFINITY)";
                const std::string scalar_cast = single_prec ? "float" : "double";
                bool simd_masked_trips = false;

                if (has_runtime_trips) {
                    if (valid_runtime_slot) {
                        const std::string raw_in =
                            in_expr_prefix[lp.trip_count_input_slot] + "[" +
                            std::to_string(lp.trip_count_input_index) + "]";
                        if (is_simd) {
                            simd_masked_trips = true;
                            os << indent << "const auto " << lpre << "raw_trips = " << raw_in << ";\n";
                            os << indent << "const uint32_t " << lpre << "trips = s_max_trip_count("
                               << lpre << "raw_trips);\n";
                            os << indent << "const auto " << lpre << "trip_vec = s_select(\n"
                               << indent << "    s_and(s_gt(" << lpre << "raw_trips, s_const<V>("
                               << zero_lit << ")), s_lt(" << lpre << "raw_trips, s_const<V>(" << cap_lit << "))),\n"
                               << indent << "    s_floor(" << lpre << "raw_trips + s_const<V>(" << half_lit << ")),\n"
                               << indent << "    s_select(s_and(s_ge(" << lpre << "raw_trips, s_const<V>("
                               << cap_lit << ")), s_lt(" << lpre << "raw_trips, s_const<V>(" << inf_lit << "))),\n"
                               << indent << "             s_const<V>(" << cap_lit << "), s_const<V>(" << zero_lit << ")));\n";
                            if (!lp.body || k_state == 0) {
                                os << indent << "(void)" << lpre << "trip_vec;\n";
                            }
                        } else if (ctx.target == CodegenTarget::MetalSL) {
                            os << indent << "const float " << lpre << "raw_trips = " << raw_in << ";\n";
                            os << indent << "const uint " << lpre << "trips = (isfinite(" << lpre
                               << "raw_trips) && " << lpre << "raw_trips > 0.0f) ? (" << lpre
                               << "raw_trips < 1048576.0f ? uint(" << lpre
                               << "raw_trips + 0.5f) : 1048576u) : 0u;\n";
                        } else {
                            const std::string fin_fn =
                                (ctx.target == CodegenTarget::Cuda) ? "steel_isfinite" : "std::isfinite";
                            os << indent << "const " << scalar_ty << " " << lpre << "raw_trips = " << raw_in << ";\n";
                            os << indent << "const uint32_t " << lpre << "trips = (" << fin_fn << "(" << lpre
                               << "raw_trips) && " << lpre << "raw_trips > " << zero_lit << ") ? (" << lpre
                               << "raw_trips < " << cap_lit << " ? static_cast<uint32_t>(" << lpre
                               << "raw_trips + " << half_lit << ") : 1048576u) : 0u;\n";
                        }
                        os << indent << "for (" << uint_ty << " " << lpre << "it = 0u; "
                           << lpre << "it < " << lpre << "trips; ++" << lpre << "it) {\n";
                    } else {
                        os << indent << "for (" << uint_ty << " " << lpre << "it = 0u; "
                           << lpre << "it < 0u; ++" << lpre << "it) {\n";
                    }
                } else {
                    os << indent << "for (" << uint_ty << " " << lpre << "it = 0u; "
                       << lpre << "it < " << lp.iter_count << "u; ++" << lpre << "it) {\n";
                }
                if (lp.body) {
                    os << indent << "    " << scalar_ty << " " << lpre << "next["
                       << std::max<size_t>(1u, k_state) << "];\n";
                    for (size_t k = 0; k < k_state; ++k) {
                        os << indent << "    " << lpre << "next[" << k << "] = " << lpre << "st[" << k << "];\n";
                    }
                    std::vector<std::string> body_in = {lpre + "st", k_inv > 0 ? (lpre + "inv") : ""};
                    std::vector<std::string> body_out = {lpre + "next"};
                    emit_ssa_body(
                        os, *lp.body, ctx, body_in, body_out,
                        indent + "    ", lpre, true);
                    if (simd_masked_trips && k_state > 0) {
                        os << indent << "    const auto " << lpre << "active = s_lt(s_const<V>(static_cast<"
                           << scalar_cast << ">(" << lpre << "it)), " << lpre << "trip_vec);\n";
                        for (size_t k = 0; k < k_state; ++k) {
                            os << indent << "    " << lpre << "st[" << k << "] = s_select("
                               << lpre << "active, " << lpre << "next[" << k << "], " << lpre << "st[" << k << "]);\n";
                        }
                    } else {
                        for (size_t k = 0; k < k_state; ++k) {
                            os << indent << "    " << lpre << "st[" << k << "] = " << lpre << "next[" << k << "];\n";
                        }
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
                os << indent << scalar_ty << " " << vname(sid) << ", " << vname(cid) << ";\n";
                os << indent << "steel_sincos(" << ref_scalar(n.a) << ", &" << vname(sid)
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
                os << indent << "const auto " << vname(rsqid) << " = s_const<V>(" << one_lit << ") / "
                   << vname(sqid) << ";\n";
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
                if (n.input_slot < in_expr_prefix.size() && !in_expr_prefix[n.input_slot].empty()) {
                    os << in_expr_prefix[n.input_slot] << "[" << n.input_index << "]";
                } else {
                    os << (is_simd ? ("s_const<V>(" + zero_lit + ")") : zero_lit);
                }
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
                    os << "s_const<V>(" << one_lit << ") / s_sqrt(" << ref_scalar(n.a) << ")";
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
        for (size_t oi : final_outputs) {
            const auto& out = outputs[oi];
            if (out.slot < out_expr_prefix.size() && !out_expr_prefix[out.slot].empty() &&
                out.node_id < nodes.size()) {
                if (!do_eager_outputs || nodes[out.node_id].op == TraceOp::Const) {
                    os << indent << out_expr_prefix[out.slot] << "[" << out.index << "] = "
                       << ref_scalar(out.node_id) << ";\n";
                }
            }
        }
    }
}

bool tape_inputs_fit(const TraceTape& tape, size_t expected_slots) noexcept {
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

void emit_metal_math_helpers(std::ostringstream& os, bool need_expm1, bool need_log1p) {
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

void emit_cuda_math_helpers(std::ostringstream& os) {
    os << "#ifndef STEEL_REF_CUDA_HELPERS_DEFINED\n"
       << "#define STEEL_REF_CUDA_HELPERS_DEFINED\n"
       << "__host__ __device__ inline float steel_rsqrt(float x) {\n"
       << "#ifdef __CUDA_ARCH__\n"
       << "    return rsqrtf(x);\n"
       << "#else\n"
       << "    return 1.0f / std::sqrt(x);\n"
       << "#endif\n"
       << "}\n"
       << "__host__ __device__ inline double steel_rsqrt(double x) {\n"
       << "#ifdef __CUDA_ARCH__\n"
       << "    return rsqrt(x);\n"
       << "#else\n"
       << "    return 1.0 / std::sqrt(x);\n"
       << "#endif\n"
       << "}\n"
       << "__host__ __device__ inline void steel_sincos(float x, float* s, float* c) {\n"
       << "#ifdef __CUDA_ARCH__\n"
       << "    sincosf(x, s, c);\n"
       << "#else\n"
       << "    *s = std::sin(x);\n"
       << "    *c = std::cos(x);\n"
       << "#endif\n"
       << "}\n"
       << "__host__ __device__ inline void steel_sincos(double x, double* s, double* c) {\n"
       << "#ifdef __CUDA_ARCH__\n"
       << "    sincos(x, s, c);\n"
       << "#else\n"
       << "    *s = std::sin(x);\n"
       << "    *c = std::cos(x);\n"
       << "#endif\n"
       << "}\n"
       << "__host__ __device__ inline bool steel_isfinite(float x) {\n"
       << "#ifdef __CUDA_ARCH__\n"
       << "    return isfinite(x);\n"
       << "#else\n"
       << "    return std::isfinite(x);\n"
       << "#endif\n"
       << "}\n"
       << "__host__ __device__ inline bool steel_isfinite(double x) {\n"
       << "#ifdef __CUDA_ARCH__\n"
       << "    return isfinite(x);\n"
       << "#else\n"
       << "    return std::isfinite(x);\n"
       << "#endif\n"
       << "}\n"
       << "#endif  // STEEL_REF_CUDA_HELPERS_DEFINED\n\n";
}

void emit_simd_helpers(std::ostringstream& os) {
    os << "#ifndef STEEL_REF_SIMD_OPS_DEFINED\n"
       << "#define STEEL_REF_SIMD_OPS_DEFINED\n"
       << "template <typename T, std::size_t N>\n"
       << "struct SteelSimdMask {\n"
       << "    bool lane[N]{};\n"
       << "};\n\n"
       << "template <typename T, std::size_t N>\n"
       << "struct SteelSimdPack {\n"
       << "    using value_type = T;\n"
       << "    static constexpr std::size_t width = N;\n"
       << "    T lane[N]{};\n"
       << "    constexpr SteelSimdPack() = default;\n"
       << "    constexpr explicit SteelSimdPack(T v) noexcept {\n"
       << "        for (std::size_t i = 0; i < N; ++i) lane[i] = v;\n"
       << "    }\n"
       << "    constexpr SteelSimdPack operator-() const noexcept {\n"
       << "        SteelSimdPack r{};\n"
       << "        for (std::size_t i = 0; i < N; ++i) r.lane[i] = -lane[i];\n"
       << "        return r;\n"
       << "    }\n"
       << "    friend constexpr SteelSimdPack operator+(const SteelSimdPack& a, const SteelSimdPack& b) noexcept {\n"
       << "        SteelSimdPack r{};\n"
       << "        for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] + b.lane[i];\n"
       << "        return r;\n"
       << "    }\n"
       << "    friend constexpr SteelSimdPack operator-(const SteelSimdPack& a, const SteelSimdPack& b) noexcept {\n"
       << "        SteelSimdPack r{};\n"
       << "        for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] - b.lane[i];\n"
       << "        return r;\n"
       << "    }\n"
       << "    friend constexpr SteelSimdPack operator*(const SteelSimdPack& a, const SteelSimdPack& b) noexcept {\n"
       << "        SteelSimdPack r{};\n"
       << "        for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] * b.lane[i];\n"
       << "        return r;\n"
       << "    }\n"
       << "    friend constexpr SteelSimdPack operator/(const SteelSimdPack& a, const SteelSimdPack& b) noexcept {\n"
       << "        SteelSimdPack r{};\n"
       << "        for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] / b.lane[i];\n"
       << "        return r;\n"
       << "    }\n"
       << "};\n\n"
       << "template <typename V>\n"
       << "struct SteelSimdTraits {\n"
       << "    using mask_type = bool;\n"
       << "    static inline V splat(double x) noexcept { return static_cast<V>(x); }\n"
       << "    static constexpr bool mask_true() noexcept { return true; }\n"
       << "    static constexpr bool mask_false() noexcept { return false; }\n"
       << "};\n\n"
       << "template <typename T, std::size_t N>\n"
       << "struct SteelSimdTraits<SteelSimdPack<T, N>> {\n"
       << "    using mask_type = SteelSimdMask<T, N>;\n"
       << "    static inline SteelSimdPack<T, N> splat(double x) noexcept {\n"
       << "        return SteelSimdPack<T, N>(static_cast<T>(x));\n"
       << "    }\n"
       << "    static constexpr mask_type mask_true() noexcept {\n"
       << "        mask_type m{};\n"
       << "        for (std::size_t i = 0; i < N; ++i) m.lane[i] = true;\n"
       << "        return m;\n"
       << "    }\n"
       << "    static constexpr mask_type mask_false() noexcept { return mask_type{}; }\n"
       << "};\n\n"
       << "template <typename V, typename S>\n"
       << "inline V s_const(S v) noexcept { return SteelSimdTraits<V>::splat(static_cast<double>(v)); }\n"
       << "template <typename V>\n"
       << "constexpr typename SteelSimdTraits<V>::mask_type s_true() noexcept { return SteelSimdTraits<V>::mask_true(); }\n"
       << "template <typename V>\n"
       << "constexpr typename SteelSimdTraits<V>::mask_type s_false() noexcept { return SteelSimdTraits<V>::mask_false(); }\n\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_sqrt(T x) noexcept { return std::sqrt(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_abs(T x) noexcept { return std::fabs(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_sin(T x) noexcept { return std::sin(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_cos(T x) noexcept { return std::cos(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_exp(T x) noexcept { return std::exp(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_expm1(T x) noexcept { return std::expm1(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_log(T x) noexcept { return std::log(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_log1p(T x) noexcept { return std::log1p(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_floor(T x) noexcept { return std::floor(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_ceil(T x) noexcept { return std::ceil(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_atan2(T y, T x) noexcept { return std::atan2(y, x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_pow(T a, T b) noexcept { return std::pow(a, b); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr T s_min(T a, T b) noexcept { return a < b ? a : b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr T s_max(T a, T b) noexcept { return a > b ? a : b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr bool s_lt(T a, T b) noexcept { return a < b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr bool s_le(T a, T b) noexcept { return a <= b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr bool s_gt(T a, T b) noexcept { return a > b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr bool s_ge(T a, T b) noexcept { return a >= b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr bool s_eq(T a, T b) noexcept { return a == b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr bool s_ne(T a, T b) noexcept { return a != b; }\n"
       << "constexpr bool s_and(bool a, bool b) noexcept { return a && b; }\n"
       << "constexpr bool s_or(bool a, bool b) noexcept { return a || b; }\n"
       << "constexpr bool s_not(bool a) noexcept { return !a; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr T s_select(bool c, T a, T b) noexcept { return c ? a : b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline uint32_t s_max_trip_count(T x) noexcept {\n"
       << "    if (!std::isfinite(x) || x <= T(0)) return 0u;\n"
       << "    const double d = static_cast<double>(x);\n"
       << "    return d < 1048576.0 ? static_cast<uint32_t>(d + 0.5) : 1048576u;\n"
       << "}\n\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_sqrt(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::sqrt(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_abs(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::fabs(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_sin(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::sin(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_cos(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::cos(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_exp(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::exp(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_expm1(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::expm1(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_log(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::log(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_log1p(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::log1p(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_floor(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::floor(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_ceil(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::ceil(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_atan2(const SteelSimdPack<T, N>& y, const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::atan2(y.lane[i], x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_pow(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::pow(a.lane[i], b.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdPack<T, N> s_min(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] < b.lane[i] ? a.lane[i] : b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdPack<T, N> s_max(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] > b.lane[i] ? a.lane[i] : b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_lt(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] < b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_le(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] <= b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_gt(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] > b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_ge(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] >= b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_eq(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] == b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_ne(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] != b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_and(const SteelSimdMask<T, N>& a, const SteelSimdMask<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] && b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_or(const SteelSimdMask<T, N>& a, const SteelSimdMask<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] || b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_not(const SteelSimdMask<T, N>& a) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = !a.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdPack<T, N> s_select(const SteelSimdMask<T, N>& c, const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = c.lane[i] ? a.lane[i] : b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> inline uint32_t s_max_trip_count(const SteelSimdPack<T, N>& x) noexcept {\n"
       << "    uint32_t m = 0u;\n"
       << "    for (std::size_t i = 0; i < N; ++i) {\n"
       << "        const uint32_t t = s_max_trip_count(x.lane[i]);\n"
       << "        if (t > m) m = t;\n"
       << "    }\n"
       << "    return m;\n"
       << "}\n"
       << "#endif  // STEEL_REF_SIMD_OPS_DEFINED\n\n";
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

bool TraceTape::is_provably_positive(uint32_t id, int depth) const noexcept {
    if (depth >= 6 || id >= nodes_.size()) return false;
    const TraceNode& n = nodes_[id];
    switch (n.op) {
        case TraceOp::Const:
            return std::isfinite(n.imm) && n.imm > 0.0;
        case TraceOp::Sqrt:
        case TraceOp::Rsqrt:
            return is_provably_positive(n.a, depth + 1);
        case TraceOp::Add:
            return (is_provably_positive(n.a, depth + 1) && is_provably_nonneg(n.b, depth + 1)) ||
                   (is_provably_nonneg(n.a, depth + 1) && is_provably_positive(n.b, depth + 1));
        case TraceOp::Mul:
        case TraceOp::Div:
            return is_provably_positive(n.a, depth + 1) && is_provably_positive(n.b, depth + 1);
        case TraceOp::Max:
            return is_provably_positive(n.a, depth + 1) || is_provably_positive(n.b, depth + 1);
        case TraceOp::Select: {
            if (is_provably_positive(n.b, depth + 1) && is_provably_positive(n.c, depth + 1)) {
                return true;
            }
            if (n.a < nodes_.size()) {
                const TraceNode& cond = nodes_[n.a];
                double eps = 0.0;
                if (is_provably_positive(n.c, depth + 1)) {
                    if (cond.op == TraceOp::CmpGt && cond.a == n.b && is_const(cond.b, &eps) && eps >= 0.0) {
                        return true;
                    }
                    if (cond.op == TraceOp::CmpGe && cond.a == n.b && is_const(cond.b, &eps) && eps > 0.0) {
                        return true;
                    }
                    if (cond.op == TraceOp::CmpLt && cond.b == n.b && is_const(cond.a, &eps) && eps >= 0.0) {
                        return true;
                    }
                    if (cond.op == TraceOp::CmpLe && cond.b == n.b && is_const(cond.a, &eps) && eps > 0.0) {
                        return true;
                    }
                }
                if (is_provably_positive(n.b, depth + 1)) {
                    if (cond.op == TraceOp::CmpLt && cond.a == n.c && is_const(cond.b, &eps) && eps > 0.0) {
                        return true;
                    }
                    if (cond.op == TraceOp::CmpLe && cond.a == n.c && is_const(cond.b, &eps) && eps >= 0.0) {
                        return true;
                    }
                    if (cond.op == TraceOp::CmpGt && cond.b == n.c && is_const(cond.a, &eps) && eps > 0.0) {
                        return true;
                    }
                    if (cond.op == TraceOp::CmpGe && cond.b == n.c && is_const(cond.a, &eps) && eps >= 0.0) {
                        return true;
                    }
                }
            }
            return false;
        }
        default:
            return false;
    }
}

bool TraceTape::is_provably_nonneg(uint32_t id, int depth) const noexcept {
    if (depth >= 6 || id >= nodes_.size()) return false;
    if (is_provably_positive(id, depth)) return true;
    const TraceNode& n = nodes_[id];
    switch (n.op) {
        case TraceOp::Const:
            return !std::isnan(n.imm) && n.imm >= 0.0;
        case TraceOp::Abs:
        case TraceOp::Sqrt:
        case TraceOp::Rsqrt:
        case TraceOp::Exp:
            return true;
        case TraceOp::Mul:
            return (n.a == n.b) ||
                   (is_provably_nonneg(n.a, depth + 1) && is_provably_nonneg(n.b, depth + 1));
        case TraceOp::Add:
            return is_provably_nonneg(n.a, depth + 1) && is_provably_nonneg(n.b, depth + 1);
        case TraceOp::Max:
            return is_provably_nonneg(n.a, depth + 1) || is_provably_nonneg(n.b, depth + 1);
        case TraceOp::Select:
            return is_provably_nonneg(n.b, depth + 1) && is_provably_nonneg(n.c, depth + 1);
        default:
            return false;
    }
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
    if (op == TraceOp::Not && nodes_[a].op == TraceOp::Not &&
        op_is_bool(nodes_[nodes_[a].a].op)) {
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
                    if ((fa_t > 0.0 && fb_t > 0.0) || (fa_t < 0.0 && fb_t < 0.0)) {
                        const double scale = std::max(std::fabs(fa_t), std::fabs(fb_t));
                        if (std::fabs(fa_t - fb_t) <= 5.0e-7 * scale) {
                            return make_const(0.5 * (fa_t + fb_t));
                        }
                    }
                }
            }
            // Same-term doubling must precede Select distribution so `sel + sel -> 2 * sel`.
            if (a == b) {
                return make_binary(TraceOp::Mul, make_const(2.0), a);
            }
            // Select distribution for identical guards only when at least one branch simplifies
            // without increasing arithmetic (both constants or a zero identity).
            if (nodes_[a].op == TraceOp::Select && nodes_[b].op == TraceOp::Select &&
                nodes_[a].a == nodes_[b].a) {
                const uint32_t ab = nodes_[a].b, ac = nodes_[a].c;
                const uint32_t bb = nodes_[b].b, bc = nodes_[b].c;
                const bool branch_simplifies =
                    (is_const(ab) && is_const(bb)) || (is_const(ac) && is_const(bc)) ||
                    ab == zero_id_ || bb == zero_id_ || ac == zero_id_ || bc == zero_id_;
                if (branch_simplifies) {
                    const uint32_t cond = nodes_[a].a;
                    const uint32_t t = make_binary(TraceOp::Add, ab, bb);
                    const uint32_t f = make_binary(TraceOp::Add, ac, bc);
                    return make_select(cond, t, f);
                }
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
            // Distributive constant combination: c1*x + c2*x -> (c1+c2)*x.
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
            //   (c * x)^2 -> (c*c) * (x*x)  (folds unit-axis revolute norms; guarded against f32 over/underflow)
            //   (x * rsqrt(s))^2 -> (x*x) * (1/s)  (folds idempotent quat/vec normalizations; requires s > 0)
            if (a == b && nodes_[a].op == TraceOp::Mul) {
                double c1 = 0.0;
                uint32_t x = 0;
                if (split_const_mul(a, c1, x) && !is_const(x) &&
                    std::isfinite(c1) && std::fabs(c1) >= 1.0e-15 && std::fabs(c1) <= 1.0e15) {
                    return make_binary(TraceOp::Mul, make_const(c1 * c1), make_binary(TraceOp::Mul, x, x));
                }
                const uint32_t la = nodes_[a].a;
                const uint32_t lb = nodes_[a].b;
                if (nodes_[la].op == TraceOp::Rsqrt && is_provably_positive(nodes_[la].a)) {
                    return make_binary(TraceOp::Mul, make_binary(TraceOp::Mul, lb, lb),
                                       make_binary(TraceOp::Div, one_id_, nodes_[la].a));
                }
                if (nodes_[lb].op == TraceOp::Rsqrt && is_provably_positive(nodes_[lb].a)) {
                    return make_binary(TraceOp::Mul, make_binary(TraceOp::Mul, la, la),
                                       make_binary(TraceOp::Div, one_id_, nodes_[lb].a));
                }
            }
            // Select distribution for identical guards only when at least one branch simplifies
            // without doubling arithmetic (e.g., constant or zero branch in `Quat::normalized()`).
            if (nodes_[a].op == TraceOp::Select && nodes_[b].op == TraceOp::Select &&
                nodes_[a].a == nodes_[b].a) {
                const uint32_t ab = nodes_[a].b, ac = nodes_[a].c;
                const uint32_t bb = nodes_[b].b, bc = nodes_[b].c;
                const bool branch_simplifies =
                    (is_const(ab) && is_const(bb)) || (is_const(ac) && is_const(bc)) ||
                    ab == zero_id_ || bb == zero_id_ || ac == zero_id_ || bc == zero_id_;
                if (branch_simplifies) {
                    const uint32_t cond = nodes_[a].a;
                    const uint32_t t = make_binary(TraceOp::Mul, ab, bb);
                    const uint32_t f = make_binary(TraceOp::Mul, ac, bc);
                    return make_select(cond, t, f);
                }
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
            // rsqrt(x) / sqrt(x) -> 1 / x (only when x > 0 so negative x preserves NaN).
            if (nodes_[a].op == TraceOp::Rsqrt && nodes_[b].op == TraceOp::Sqrt &&
                nodes_[a].a == nodes_[b].a && is_provably_positive(nodes_[a].a)) {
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
        case TraceOp::CmpNe:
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
    bool has_zero = false;
    bool has_one = false;
    zero_id_ = 0;
    one_id_ = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(nodes_.size()); ++i) {
        const TraceNode& n = nodes_[i];
        if (n.op == TraceOp::Const) {
            double v = (n.imm == 0.0) ? 0.0 : n.imm;
            uint64_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            const_map_.emplace(bits, i);
            if (v == 0.0) {
                zero_id_ = i;
                has_zero = true;
            }
            if (v == 1.0) {
                one_id_ = i;
                has_one = true;
            }
        } else if (n.op != TraceOp::CallResult && n.op != TraceOp::LoopResult) {
            cse_map_.emplace(ExprKey{static_cast<uint8_t>(n.op), n.a, n.b, n.c}, i);
        }
    }
    if (!has_zero) zero_id_ = make_const(0.0);
    if (!has_one) one_id_ = make_const(1.0);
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

namespace {

size_t estimate_peak_live_values_impl(
    const TraceTape& tape,
    const std::vector<uint32_t>* order,
    const std::vector<size_t>* precomputed_loop_extras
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
    std::vector<uint8_t> call_touched(calls.size(), 0);
    std::vector<uint8_t> loop_touched(loops.size(), 0);
    std::vector<size_t> loop_exec_extra(seq.size(), 0);

    for (uint32_t p = 0; p < static_cast<uint32_t>(seq.size()); ++p) {
        const uint32_t i = seq[p];
        if (i >= nodes.size()) continue;
        last_use[i] = std::max(last_use[i], p);
        const TraceNode& n = nodes[i];
        auto touch = [&](uint32_t dep) {
            if (dep < nodes.size() && live[dep] && nodes[dep].op != TraceOp::Const) {
                last_use[dep] = std::max(last_use[dep], p);
            }
        };
        if (n.op == TraceOp::CallResult) {
            if (n.a < calls.size() && !call_touched[n.a]) {
                call_touched[n.a] = 1;
                for (uint32_t arg : calls[n.a].args) touch(arg);
            }
        } else if (n.op == TraceOp::LoopResult) {
            if (n.a < loops.size() && !loop_touched[n.a]) {
                loop_touched[n.a] = 1;
                const TraceLoop& lp = loops[n.a];
                for (uint32_t s : lp.init_state) touch(s);
                for (uint32_t inv : lp.invariant_inputs) touch(inv);
                if (precomputed_loop_extras != nullptr && n.a < precomputed_loop_extras->size()) {
                    loop_exec_extra[p] = (*precomputed_loop_extras)[n.a];
                } else {
                    size_t body_peak = 0;
                    if (lp.body) {
                        if (order != nullptr) {
                            const auto body_sched = compute_live_range_schedule(*lp.body);
                            body_peak = estimate_peak_live_values(*lp.body, &body_sched);
                        } else {
                            body_peak = estimate_peak_live_values(*lp.body, nullptr);
                        }
                    }
                    loop_exec_extra[p] = body_peak + 2u * lp.init_state.size() + lp.invariant_inputs.size();
                }
            }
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
        if (i >= nodes.size()) continue;
        ++delta[p];
        const uint32_t die = std::min(last_use[i] + 1u, static_cast<uint32_t>(seq.size() + 1u));
        --delta[die];
    }

    int64_t cur = 0;
    int64_t peak = 0;
    for (size_t p = 0; p < seq.size(); ++p) {
        cur += delta[p];
        const int64_t at_p = cur + static_cast<int64_t>(loop_exec_extra[p]);
        if (at_p > peak) peak = at_p;
    }
    return static_cast<size_t>(std::max<int64_t>(peak, 0));
}

}  // namespace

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

    // Precompute per-loop register pressure once so every schedule candidate evaluates in O(N).
    std::vector<size_t> loop_extras(loops.size(), 0);
    for (size_t lid = 0; lid < loops.size(); ++lid) {
        const TraceLoop& lp = loops[lid];
        size_t body_peak = 0;
        if (lp.body) {
            const auto body_sched = compute_live_range_schedule(*lp.body);
            body_peak = estimate_peak_live_values(*lp.body, &body_sched);
        }
        loop_extras[lid] = body_peak + 2u * lp.init_state.size() + lp.invariant_inputs.size();
    }

    // Candidate 0: natural topological order (guaranteed baseline).
    std::vector<uint32_t> best_schedule;
    best_schedule.reserve(nodes.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(nodes.size()); ++i) {
        if (live[i] && nodes[i].op != TraceOp::Const) best_schedule.push_back(i);
    }
    size_t best_peak = estimate_peak_live_values_impl(tape, &best_schedule, &loop_extras);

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
                const size_t dfs_peak = estimate_peak_live_values_impl(tape, &dfs_sched, &loop_extras);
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
            const size_t list_peak = estimate_peak_live_values_impl(tape, &list_sched, &loop_extras);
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
    return estimate_peak_live_values_impl(tape, order, nullptr);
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
        (opts.target == CodegenTarget::MetalSL) ? true : opts.single_precision;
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
                os << "#include <cmath>\n#include <cstddef>\n#include <cstdint>\n#include <type_traits>\n\n";
                break;
            case CodegenTarget::MetalSL:
                os << "#include <metal_stdlib>\nusing namespace metal;\n\n";
                break;
        }
    }
    if (opts.target == CodegenTarget::MetalSL) {
        emit_metal_math_helpers(os, need_expm1, need_log1p);
    } else if (opts.target == CodegenTarget::Cuda) {
        emit_cuda_math_helpers(os);
    } else if (opts.target == CodegenTarget::Cpp20Simd) {
        emit_simd_helpers(os);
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
            os << "    const device " << scalar_type << "* __restrict__ " << in_names[i]
               << " [[buffer(" << buf_idx++ << ")]]" << comma << "\n";
        } else {
            os << "    const " << scalar_type << "* __restrict__ " << in_names[i] << comma << "\n";
        }
    }
    for (size_t i = 0; i < out_slots.size(); ++i, ++p_idx) {
        const char* comma = (p_idx + 1 < total_params) ? "," : "";
        if (opts.target == CodegenTarget::MetalSL) {
            os << "    device " << scalar_type << "* __restrict__ " << out_names[i]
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
    if (!tape_inputs_fit(tape, 7u) || nq < 0 || nd < 0) {
        return "";
    }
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
    // Input slots: 0:q, 1:qd, 2:tpos, 3:tvel, 4:atau, 5:grav, 6:dt.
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
    for (int32_t i = 0; i < nq; ++i) os << "    nq_out[" << i << "] = rq[" << i << "];\n";
    for (int32_t i = 0; i < nd; ++i) os << "    nqd_out[" << i << "] = rqd[" << i << "];\n";
    os << "    (void)rq; (void)rqd; (void)rtpos; (void)rtvel; (void)ratau; (void)rgrav; (void)rdt;\n";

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
           << "    const ulong wu = ulong(w);\n"
           << "    const ulong Wu = ulong(P.worldCount);\n"
           << "    (void)wu; (void)Wu;\n"
           << "    float rq[" << std::max(1, nq) << "];\n"
           << "    float rqd[" << std::max(1, nd) << "];\n"
           << "    float rtpos[" << std::max(1, nd) << "];\n"
           << "    float rtvel[" << std::max(1, nd) << "];\n"
           << "    float ratau[" << std::max(1, nd) << "];\n"
           << "    const float rgrav[3] = {P.gx, P.gy, P.gz};\n"
           << "    const float rdt[1] = {P.dt};\n";
        if (!soa) {
            os << "    const ulong qb = wu * " << static_cast<uint64_t>(nq) << "ul;\n"
               << "    const ulong db = wu * " << static_cast<uint64_t>(nd) << "ul;\n"
               << "    const ulong cb = P.ctrlPerWorld != 0u ? db : 0ul;\n"
               << "    (void)qb; (void)db; (void)cb;\n";
            for (int32_t i = 0; i < nq; ++i) os << "    rq[" << i << "] = qBuf[qb + " << i << "ul];\n";
            for (int32_t i = 0; i < nd; ++i) os << "    rqd[" << i << "] = qdBuf[db + " << i << "ul];\n";
            for (int32_t i = 0; i < nd; ++i) {
                os << "    rtpos[" << i << "] = tposBuf[cb + " << i << "ul];\n";
                os << "    rtvel[" << i << "] = tvelBuf[cb + " << i << "ul];\n";
                os << "    ratau[" << i << "] = atauBuf[cb + " << i << "ul];\n";
            }
        } else {
            os << "    const ulong cw = P.ctrlPerWorld != 0u ? wu : 0ul;\n"
               << "    const ulong cW = P.ctrlPerWorld != 0u ? Wu : 1ul;\n"
               << "    (void)cw; (void)cW;\n";
            for (int32_t i = 0; i < nq; ++i) os << "    rq[" << i << "] = qBuf[" << i << "ul * Wu + wu];\n";
            for (int32_t i = 0; i < nd; ++i) os << "    rqd[" << i << "] = qdBuf[" << i << "ul * Wu + wu];\n";
            for (int32_t i = 0; i < nd; ++i) {
                os << "    rtpos[" << i << "] = tposBuf[" << i << "ul * cW + cw];\n";
                os << "    rtvel[" << i << "] = tvelBuf[" << i << "ul * cW + cw];\n";
                os << "    ratau[" << i << "] = atauBuf[" << i << "ul * cW + cw];\n";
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
            for (int32_t i = 0; i < nq; ++i) os << "    qBuf[qb + " << i << "ul] = rq[" << i << "];\n";
            for (int32_t i = 0; i < nd; ++i) os << "    qdBuf[db + " << i << "ul] = rqd[" << i << "];\n";
        } else {
            for (int32_t i = 0; i < nq; ++i) os << "    qBuf[" << i << "ul * Wu + wu] = rq[" << i << "];\n";
            for (int32_t i = 0; i < nd; ++i) os << "    qdBuf[" << i << "ul * Wu + wu] = rqd[" << i << "];\n";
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
       << "    const ulong wu = ulong(w);\n"
       << "    const ulong totalDofs = ulong(P.worldCount) * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    const ulong qb = wu * " << static_cast<uint64_t>(nq) << "ul;\n"
       << "    const ulong db = wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    (void)totalDofs; (void)qb; (void)db;\n"
       << "    float rq[" << std::max(1, nq) << "];\n"
       << "    float rqd[" << std::max(1, nd) << "];\n"
       << "    float rtpos[" << std::max(1, nd) << "];\n"
       << "    float rtvel[" << std::max(1, nd) << "];\n"
       << "    float ratau[" << std::max(1, nd) << "];\n"
       << "    const float rgrav[3] = {P.gx, P.gy, P.gz};\n"
       << "    const float rdt[1] = {P.dt};\n";
    for (int32_t i = 0; i < nq; ++i) os << "    rq[" << i << "] = qBuf[qb + " << i << "ul];\n";
    for (int32_t i = 0; i < nd; ++i) {
        os << "    rqd[" << i << "] = qdBuf[db + " << i << "ul];\n";
        os << "    rtpos[" << i << "] = ctrlBuf[db + " << i << "ul];\n";
        os << "    rtvel[" << i << "] = ctrlBuf[totalDofs + db + " << i << "ul];\n";
        os << "    ratau[" << i << "] = ctrlBuf[2ul * totalDofs + db + " << i << "ul];\n";
    }
    os << "    for (uint s = 0u; s < P.substeps; ++s) {\n"
       << "        " << pfx << "_step_reg(rq, rqd, rtpos, rtvel, ratau, rgrav, rdt);\n"
       << "    }\n";
    for (int32_t i = 0; i < nq; ++i) os << "    qBuf[qb + " << i << "ul] = rq[" << i << "];\n";
    for (int32_t i = 0; i < nd; ++i) os << "    qdBuf[db + " << i << "ul] = rqd[" << i << "];\n";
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
    if (!tape_inputs_fit(tape, 7u) || nq < 0 || nd < 0 || nb < 0 || lnz_count < 0) {
        return "";
    }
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
        const char* restrict_kw = soa ? "" : " __restrict__";
        os << "kernel void " << pfx << "_" << suffix << "(\n"
           << "    constant BakedDynParams& P [[buffer(0)]],\n"
           << "    const device float*" << restrict_kw << " qBuf [[buffer(1)]],\n"
           << "    const device float*" << restrict_kw << " qdBuf [[buffer(2)]],\n"
           << "    const device float*" << restrict_kw << " tposBuf [[buffer(3)]],\n"
           << "    const device float*" << restrict_kw << " tvelBuf [[buffer(4)]],\n"
           << "    const device float*" << restrict_kw << " atauBuf [[buffer(5)]],\n"
           << "    device float*" << restrict_kw << " posOut [[buffer(6)]],\n"
           << "    device float*" << restrict_kw << " rotOut [[buffer(7)]],\n"
           << "    device float*" << restrict_kw << " lnzOut [[buffer(8)]],\n"
           << "    device float*" << restrict_kw << " vhatOut [[buffer(9)]],\n"
           << "    uint w [[thread_position_in_grid]]\n"
           << ") {\n"
           << "    if (w >= P.worldCount) return;\n"
           << "    const ulong wu = ulong(w);\n"
           << "    const ulong Wu = ulong(P.worldCount);\n"
           << "    (void)wu; (void)Wu; (void)tposBuf; (void)tvelBuf; (void)atauBuf;\n"
           << "    const float rgrav[3] = {P.gx, P.gy, P.gz};\n"
           << "    const float rdt[1] = {P.dt};\n";

        if (!soa) {
            os << "    const device float* rq = qBuf + wu * " << static_cast<uint64_t>(nq) << "ul;\n"
               << "    const device float* rqd = qdBuf + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
               << "    const ulong cb = P.ctrlPerWorld != 0u ? (wu * " << static_cast<uint64_t>(nd) << "ul) : 0ul;\n"
               << "    const device float* rtpos = tposBuf + cb;\n"
               << "    const device float* rtvel = tvelBuf + cb;\n"
               << "    const device float* ratau = atauBuf + cb;\n"
               << "    device float* opos = posOut + wu * " << (3ull * static_cast<uint64_t>(nb)) << "ul;\n"
               << "    device float* orot = rotOut + wu * " << (4ull * static_cast<uint64_t>(nb)) << "ul;\n"
               << "    device float* olnz = lnzOut + wu * " << static_cast<uint64_t>(std::max(1, lnz_count)) << "ul;\n"
               << "    device float* ovhat = vhatOut + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
               << "    (void)cb; (void)rq; (void)rqd; (void)rtpos; (void)rtvel; (void)ratau;\n"
               << "    (void)opos; (void)orot; (void)olnz; (void)ovhat;\n";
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
               << "    const ulong cw = P.ctrlPerWorld != 0u ? wu : 0ul;\n"
               << "    const ulong cW = P.ctrlPerWorld != 0u ? Wu : 1ul;\n"
               << "    (void)cw; (void)cW; (void)rtpos; (void)rtvel; (void)ratau;\n";
            for (int32_t i = 0; i < nq; ++i) os << "    rq[" << i << "] = qBuf[" << i << "ul * Wu + wu];\n";
            for (int32_t i = 0; i < nd; ++i) os << "    rqd[" << i << "] = qdBuf[" << i << "ul * Wu + wu];\n";
            if (in_used.size() > 2 && in_used[2]) {
                for (int32_t i = 0; i < nd; ++i) os << "    rtpos[" << i << "] = tposBuf[" << i << "ul * cW + cw];\n";
            }
            if (in_used.size() > 3 && in_used[3]) {
                for (int32_t i = 0; i < nd; ++i) os << "    rtvel[" << i << "] = tvelBuf[" << i << "ul * cW + cw];\n";
            }
            if (in_used.size() > 4 && in_used[4]) {
                for (int32_t i = 0; i < nd; ++i) os << "    ratau[" << i << "] = atauBuf[" << i << "ul * cW + cw];\n";
            }
            os << "    float opos[" << std::max(1, 3 * nb) << "];\n"
               << "    float orot[" << std::max(1, 4 * nb) << "];\n"
               << "    float olnz[" << std::max(1, lnz_count) << "];\n"
               << "    float ovhat[" << std::max(1, nd) << "];\n";
            std::vector<std::string> in_pfx = {"rq", "rqd", "rtpos", "rtvel", "ratau", "rgrav", "rdt"};
            std::vector<std::string> out_pfx = {"opos", "orot", "olnz", "ovhat"};
            EmitContext ctx{CodegenTarget::MetalSL, true, schedule_live_range, enable_sincos_fusion};
            emit_ssa_body(os, tape, ctx, in_pfx, out_pfx, "    ", "", true);
            for (int32_t i = 0; i < 3 * nb; ++i) os << "    posOut[" << i << "ul * Wu + wu] = opos[" << i << "];\n";
            for (int32_t i = 0; i < 4 * nb; ++i) os << "    rotOut[" << i << "ul * Wu + wu] = orot[" << i << "];\n";
            for (int32_t i = 0; i < lnz_count; ++i) os << "    lnzOut[" << i << "ul * Wu + wu] = olnz[" << i << "];\n";
            for (int32_t i = 0; i < nd; ++i) os << "    vhatOut[" << i << "ul * Wu + wu] = ovhat[" << i << "];\n";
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
    if (!tape_inputs_fit(tape, 7u)) {
        return "";
    }
    const int32_t nq = layout.coords_per_world;
    const int32_t nd = layout.dofs_per_world;
    const int32_t nb = layout.bodies_per_world;
    const int32_t na = layout.arts_per_world;
    const int32_t lpw = layout.l_floats_per_world;
    const size_t lnz_count = layout.lnz_world_offsets.size();
    if (nq < 0 || nd < 0 || nb < 0 || na < 0 || lpw < 0) {
        return "";
    }
    const auto& out_slots = tape.output_slots();
    if (out_slots.size() < 9u) {
        return "";
    }
    if (static_cast<uint64_t>(out_slots[0].size) < static_cast<uint64_t>(nb) * 3u ||
        static_cast<uint64_t>(out_slots[1].size) < static_cast<uint64_t>(nb) * 4u ||
        static_cast<uint64_t>(out_slots[2].size) < static_cast<uint64_t>(nb) * 3u ||
        static_cast<uint64_t>(out_slots[3].size) < static_cast<uint64_t>(na) * 3u ||
        static_cast<uint64_t>(out_slots[4].size) < static_cast<uint64_t>(nd) * 6u ||
        static_cast<uint64_t>(out_slots[5].size) < static_cast<uint64_t>(nd) ||
        static_cast<uint64_t>(out_slots[6].size) < static_cast<uint64_t>(lnz_count) ||
        static_cast<uint64_t>(out_slots[7].size) < static_cast<uint64_t>(nd) ||
        static_cast<uint64_t>(out_slots[8].size) < static_cast<uint64_t>(nb)) {
        return "";
    }
    for (int32_t off : layout.lnz_world_offsets) {
        if (off < 0 || off >= lpw) {
            return "";
        }
    }

    const std::string pfx = sanitize_ident(prefix, "compiled_solver");
    std::vector<uint8_t> live, in_used;
    bool need_expm1 = false, need_log1p = false;
    compute_liveness(tape, live, in_used, need_expm1, need_log1p);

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
       << "    const ulong wu = ulong(w);\n"
       << "    const ulong totalDofs = ulong(P.worldCount) * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    const device float* rq = qBuf + wu * " << static_cast<uint64_t>(nq) << "ul;\n"
       << "    const device float* rqd = qdBuf + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    const device float* rtpos = ctrlBuf + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    const device float* rtvel = ctrlBuf + totalDofs + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    const device float* ratau = ctrlBuf + 2ul * totalDofs + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    const float3 gvec = P.hasWorldGravity != 0u ? worldGravity[wu * " << static_cast<uint64_t>(std::max(na, 1)) << "ul].xyz : float3(P.gx, P.gy, P.gz);\n"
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
    std::vector<std::string> no_out(out_slots.size());
    EmitContext ctx{CodegenTarget::MetalSL, true, layout.schedule_live_range, layout.enable_sincos_fusion};
    emit_ssa_body(os, tape, ctx, in_pfx, no_out, "    ", "", false);

    // Build lookup for output node IDs by (slot, index), initialized to UINT32_MAX sentinel.
    std::vector<std::vector<uint32_t>> out_map(out_slots.size());
    for (size_t s = 0; s < out_slots.size(); ++s) {
        out_map[s].assign(out_slots[s].size, UINT32_MAX);
    }
    for (const auto& o : tape.outputs()) {
        if (o.slot < out_map.size() && o.index < out_map[o.slot].size() && o.node_id < nodes.size()) {
            out_map[o.slot][o.index] = o.node_id;
        }
    }
    auto ref = [&](uint32_t id) -> std::string {
        if (id == UINT32_MAX || id >= nodes.size()) return "0.0f";
        if (nodes[id].op == TraceOp::Const) return format_literal(nodes[id].imm, true);
        if (op_is_bool(nodes[id].op)) return "(v" + std::to_string(id) + " ? 1.0f : 0.0f)";
        return "v" + std::to_string(id);
    };

    // Scatter poses, COMs, and speeds
    os << "    const ulong bBase = wu * " << static_cast<uint64_t>(nb) << "ul;\n"
       << "    (void)bBase;\n";
    for (int32_t b = 0; b < nb; ++b) {
        os << "    bodyQ[bBase + " << b << "ul] = XFormGPU{float4("
           << ref(out_map[0][static_cast<size_t>(3 * b + 0)]) << ", "
           << ref(out_map[0][static_cast<size_t>(3 * b + 1)]) << ", "
           << ref(out_map[0][static_cast<size_t>(3 * b + 2)]) << ", 0.0f), float4("
           << ref(out_map[1][static_cast<size_t>(4 * b + 0)]) << ", "
           << ref(out_map[1][static_cast<size_t>(4 * b + 1)]) << ", "
           << ref(out_map[1][static_cast<size_t>(4 * b + 2)]) << ", "
           << ref(out_map[1][static_cast<size_t>(4 * b + 3)]) << ")};\n";
        os << "    bodyComWorld[bBase + " << b << "ul] = float4("
           << ref(out_map[2][static_cast<size_t>(3 * b + 0)]) << ", "
           << ref(out_map[2][static_cast<size_t>(3 * b + 1)]) << ", "
           << ref(out_map[2][static_cast<size_t>(3 * b + 2)]) << ", 0.0f);\n";
        os << "    bodySpeed[bBase + " << b << "ul] = " << ref(out_map[8][static_cast<size_t>(b)]) << ";\n";
    }
    os << "    const ulong aBase = wu * " << static_cast<uint64_t>(na) << "ul;\n"
       << "    (void)aBase;\n";
    for (int32_t a = 0; a < na; ++a) {
        os << "    artOrigin[aBase + " << a << "ul] = float4("
           << ref(out_map[3][static_cast<size_t>(3 * a + 0)]) << ", "
           << ref(out_map[3][static_cast<size_t>(3 * a + 1)]) << ", "
           << ref(out_map[3][static_cast<size_t>(3 * a + 2)]) << ", 0.0f);\n";
    }
    os << "    const ulong dBase = wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    (void)dBase;\n";
    for (int32_t d = 0; d < nd; ++d) {
        os << "    qdWork[dBase + " << d << "ul] = " << ref(out_map[5][static_cast<size_t>(d)]) << ";\n";
        os << "    vHat[dBase + " << d << "ul] = " << ref(out_map[7][static_cast<size_t>(d)]) << ";\n";
        for (int k = 0; k < 6; ++k) {
            os << "    jointS[(dBase + " << d << "ul) * 6ul + " << k << "ul] = "
               << ref(out_map[4][static_cast<size_t>(6 * d + k)]) << ";\n";
        }
    }
    if (lpw > 0 && lnz_count > 0) {
        os << "    if (P.refreshMass != 0u) {\n"
           << "        device float* Ldst = Lbuf + wu * " << static_cast<uint64_t>(lpw) << "ul;\n";
        for (size_t k = 0; k < lnz_count; ++k) {
            os << "        Ldst[" << static_cast<uint64_t>(layout.lnz_world_offsets[k]) << "ul] = "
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
    if (!tape_inputs_fit(plan.stage0_fk_rnea_crba, 7u) ||
        !tape_inputs_fit(plan.stage1_factor_predict, 4u) ||
        plan.coords_per_world < 0 || plan.dofs_per_world < 0 ||
        plan.bodies_per_world < 0 || plan.hnz_count < 0 || plan.lnz_count < 0) {
        return "";
    }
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
       << "    const device float* __restrict__ qBuf [[buffer(1)]],\n"
       << "    const device float* __restrict__ qdBuf [[buffer(2)]],\n"
       << "    const device float* __restrict__ tposBuf [[buffer(3)]],\n"
       << "    const device float* __restrict__ tvelBuf [[buffer(4)]],\n"
       << "    const device float* __restrict__ atauBuf [[buffer(5)]],\n"
       << "    device float* __restrict__ posOut [[buffer(6)]],\n"
       << "    device float* __restrict__ rotOut [[buffer(7)]],\n"
       << "    device float* __restrict__ hnzOut [[buffer(8)]],\n"
       << "    device float* __restrict__ tauOut [[buffer(9)]],\n"
       << "    device float* __restrict__ qdWorkOut [[buffer(10)]],\n"
       << "    uint w [[thread_position_in_grid]]\n"
       << ") {\n"
       << "    if (w >= P.worldCount) return;\n"
       << "    const ulong wu = ulong(w);\n"
       << "    const float rgrav[3] = {P.gx, P.gy, P.gz};\n"
       << "    const float rdt[1] = {P.dt};\n"
       << "    const device float* rq = qBuf + wu * " << static_cast<uint64_t>(plan.coords_per_world) << "ul;\n"
       << "    const device float* rqd = qdBuf + wu * " << static_cast<uint64_t>(plan.dofs_per_world) << "ul;\n"
       << "    const ulong cb = P.ctrlPerWorld != 0u ? (wu * " << static_cast<uint64_t>(plan.dofs_per_world) << "ul) : 0ul;\n"
       << "    const device float* rtpos = tposBuf + cb;\n"
       << "    const device float* rtvel = tvelBuf + cb;\n"
       << "    const device float* ratau = atauBuf + cb;\n"
       << "    device float* opos = posOut + wu * " << (3ull * static_cast<uint64_t>(plan.bodies_per_world)) << "ul;\n"
       << "    device float* orot = rotOut + wu * " << (4ull * static_cast<uint64_t>(plan.bodies_per_world)) << "ul;\n"
       << "    device float* ohnz = hnzOut + wu * " << static_cast<uint64_t>(std::max(1, plan.hnz_count)) << "ul;\n"
       << "    device float* otau = tauOut + wu * " << static_cast<uint64_t>(std::max(1, plan.dofs_per_world)) << "ul;\n"
       << "    device float* oqdw = qdWorkOut + wu * " << static_cast<uint64_t>(std::max(1, plan.dofs_per_world)) << "ul;\n"
       << "    (void)cb; (void)rq; (void)rqd; (void)rtpos; (void)rtvel; (void)ratau;\n"
       << "    (void)opos; (void)orot; (void)ohnz; (void)otau; (void)oqdw;\n";
    EmitContext ctx_s0{CodegenTarget::MetalSL, true, schedule_live_range, enable_sincos_fusion, true};
    emit_ssa_body(
        os, plan.stage0_fk_rnea_crba, ctx_s0,
        {"rq", "rqd", "rtpos", "rtvel", "ratau", "rgrav", "rdt"},
        {"opos", "orot", "ohnz", "otau", "oqdw"},
        "    ", "s0_", true);
    os << "}\n\n";

    // Stage 1: ReverseTreeCholesky + Predictor -> (L_nz, v_hat)
    // Eager output stores are disabled so callers may safely alias `hnzIn` and `lnzOut` in place.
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
       << "    const ulong wu = ulong(w);\n"
       << "    const float rdt[1] = {P.dt};\n"
       << "    const device float* rhnz = hnzIn + wu * " << static_cast<uint64_t>(std::max(1, plan.hnz_count)) << "ul;\n"
       << "    const device float* rtau = tauIn + wu * " << static_cast<uint64_t>(std::max(1, plan.dofs_per_world)) << "ul;\n"
       << "    const device float* rqdw = qdWorkIn + wu * " << static_cast<uint64_t>(std::max(1, plan.dofs_per_world)) << "ul;\n"
       << "    device float* olnz = lnzOut + wu * " << static_cast<uint64_t>(std::max(1, plan.lnz_count)) << "ul;\n"
       << "    device float* ovhat = vhatOut + wu * " << static_cast<uint64_t>(std::max(1, plan.dofs_per_world)) << "ul;\n"
       << "    (void)rhnz; (void)rtau; (void)rqdw; (void)olnz; (void)ovhat;\n";
    EmitContext ctx_s1{CodegenTarget::MetalSL, true, schedule_live_range, enable_sincos_fusion, false};
    emit_ssa_body(
        os, plan.stage1_factor_predict, ctx_s1,
        {"rhnz", "rtau", "rqdw", "rdt"},
        {"olnz", "ovhat"},
        "    ", "s1_", true);
    os << "}\n";

    return os.str();
}

}  // namespace steel_ref
