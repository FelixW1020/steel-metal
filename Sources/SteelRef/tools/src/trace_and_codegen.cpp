// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/tools/codegen.hpp"
#include "steel_ref/tools/trace_scalar.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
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
            return 0;
        case TraceOp::Neg:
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
        case TraceOp::Not:
            return 1;
        case TraceOp::Select:
            return 3;
        default:
            return 2;
    }
}

template <typename F>
void evaluate_tape_impl(const TraceTape& tape, const F* const* inputs, F* const* outputs) {
    const auto& nodes = tape.nodes();
    std::vector<F> val(nodes.size(), F(0));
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
        }
    }
    for (const auto& out : tape.outputs()) {
        if (outputs[out.slot] != nullptr) {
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
                       : (single_precision ? "-INFINITY" : "-static_cast<double>(INFINITY)");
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
    }
    return "";
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// TraceTape Implementation
// ════════════════════════════════════════════════════════════════════════════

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
        case TraceOp::Add:
            if (ca && va == 0.0) return b;
            if (cb && vb == 0.0) return a;
            if (a > b) std::swap(a, b);
            break;
        case TraceOp::Sub:
            if (cb && vb == 0.0) return a;
            if (ca && va == 0.0) return make_unary(TraceOp::Neg, b);
            if (a == b) return zero_id_;
            break;
        case TraceOp::Mul:
            if ((ca && va == 0.0) || (cb && vb == 0.0)) return zero_id_;
            if (ca && va == 1.0) return b;
            if (cb && vb == 1.0) return a;
            if (ca && va == -1.0) return make_unary(TraceOp::Neg, b);
            if (cb && vb == -1.0) return make_unary(TraceOp::Neg, a);
            if (a > b) std::swap(a, b);
            break;
        case TraceOp::Div:
            if (ca && va == 0.0) return zero_id_;
            if (cb && vb == 1.0) return a;
            if (cb && vb == -1.0) return make_unary(TraceOp::Neg, a);
            break;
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
    TraceNode node;
    node.op = TraceOp::Select;
    node.a = cond;
    node.b = a;
    node.c = b;
    return emit_node(node);
}

void TraceTape::compact_dce() {
    const size_t n_old = nodes_.size();
    std::vector<uint8_t> live(n_old, 0);
    for (const auto& out : outputs_) {
        if (out.node_id < n_old) {
            live[out.node_id] = 1;
        }
    }
    for (size_t i = n_old; i > 0; --i) {
        const size_t idx = i - 1;
        if (!live[idx]) continue;
        const TraceNode& n = nodes_[idx];
        const int arity = op_arity(n.op);
        if (arity >= 1) live[n.a] = 1;
        if (arity >= 2) live[n.b] = 1;
        if (arity >= 3) live[n.c] = 1;
    }

    std::vector<uint32_t> remap(n_old, 0);
    std::vector<TraceNode> compacted;
    compacted.reserve(n_old);
    for (size_t i = 0; i < n_old; ++i) {
        if (!live[i]) continue;
        const uint32_t new_id = static_cast<uint32_t>(compacted.size());
        remap[i] = new_id;
        TraceNode node = nodes_[i];
        const int arity = op_arity(node.op);
        if (arity >= 1) node.a = remap[node.a];
        if (arity >= 2) node.b = remap[node.b];
        if (arity >= 3) node.c = remap[node.c];
        compacted.push_back(node);
    }

    for (auto& out : outputs_) {
        out.node_id = remap[out.node_id];
    }

    nodes_.swap(compacted);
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
        } else {
            cse_map_.emplace(ExprKey{static_cast<uint8_t>(n.op), n.a, n.b, n.c}, i);
        }
    }
}

void TraceTape::evaluate(const float* const* inputs, float* const* outputs) const {
    evaluate_tape_impl<float>(*this, inputs, outputs);
}

void TraceTape::evaluate(const double* const* inputs, double* const* outputs) const {
    evaluate_tape_impl<double>(*this, inputs, outputs);
}

// ════════════════════════════════════════════════════════════════════════════
// Codegen Emitter (C++20 / MetalSL / CUDA)
// ════════════════════════════════════════════════════════════════════════════

std::string emit_kernel(const TraceTape& tape, const CodegenOptions& opts) {
    const auto& nodes = tape.nodes();
    const auto& in_slots = tape.input_slots();
    const auto& out_slots = tape.output_slots();
    const auto& outputs = tape.outputs();

    const bool single_precision = (opts.target == CodegenTarget::MetalSL) ? true : opts.single_precision;
    const std::string scalar_type = single_precision ? "float" : "double";
    const std::string zero_lit = single_precision ? "0.0f" : "0.0";
    const std::string one_lit = single_precision ? "1.0f" : "1.0";

    // Mark live nodes from outputs so even uncompacted tapes emit zero unused variables.
    std::vector<uint8_t> live(nodes.size(), 0);
    for (const auto& out : outputs) {
        if (out.node_id < nodes.size()) live[out.node_id] = 1;
    }
    for (size_t i = nodes.size(); i > 0; --i) {
        const size_t idx = i - 1;
        if (!live[idx]) continue;
        const int arity = op_arity(nodes[idx].op);
        if (arity >= 1) live[nodes[idx].a] = 1;
        if (arity >= 2) live[nodes[idx].b] = 1;
        if (arity >= 3) live[nodes[idx].c] = 1;
    }

    std::vector<uint8_t> in_used(in_slots.size(), 0);
    std::vector<uint8_t> out_used(out_slots.size(), 0);
    bool need_metal_expm1 = false;
    bool need_metal_log1p = false;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (!live[i]) continue;
        const TraceNode& n = nodes[i];
        if (n.op == TraceOp::Input && n.input_slot < in_slots.size()) {
            in_used[n.input_slot] = 1;
        }
        if (opts.target == CodegenTarget::MetalSL) {
            if (n.op == TraceOp::Expm1) need_metal_expm1 = true;
            if (n.op == TraceOp::Log1p) need_metal_log1p = true;
        }
    }
    for (const auto& out : outputs) {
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

    auto ref_scalar = [&](uint32_t id) -> std::string {
        if (nodes[id].op == TraceOp::Const) {
            return format_literal(nodes[id].imm, single_precision);
        }
        if (op_is_bool(nodes[id].op)) {
            return "(v" + std::to_string(id) + " ? " + one_lit + " : " + zero_lit + ")";
        }
        return "v" + std::to_string(id);
    };

    auto ref_bool = [&](uint32_t id) -> std::string {
        if (nodes[id].op == TraceOp::Const) {
            return (nodes[id].imm != 0.0) ? "true" : "false";
        }
        if (op_is_bool(nodes[id].op)) {
            return "v" + std::to_string(id);
        }
        return "(v" + std::to_string(id) + " != " + zero_lit + ")";
    };

    std::ostringstream os;
    os << "// Auto-generated by SteelRef TraceTape codegen (branch-free, sparse-pruned SSA)\n";
    if (opts.include_header) {
        switch (opts.target) {
            case CodegenTarget::Cpp20:
            case CodegenTarget::Cuda:
                os << "#include <cmath>\n#include <cstdint>\n\n";
                break;
            case CodegenTarget::MetalSL:
                os << "#include <metal_stdlib>\nusing namespace metal;\n\n";
                break;
        }
    }

    if (opts.target == CodegenTarget::MetalSL) {
        if (need_metal_expm1) {
            os << "static inline float steel_expm1(float x) {\n"
               << "    return (fabs(x) < 1.0e-5f) ? (x + 0.5f * x * x) : (exp(x) - 1.0f);\n"
               << "}\n\n";
        }
        if (need_metal_log1p) {
            os << "static inline float steel_log1p(float x) {\n"
               << "    const float u = 1.0f + x;\n"
               << "    return (u == 1.0f) ? x : (log(u) * (x / (u - 1.0f)));\n"
               << "}\n\n";
        }
    }

    const std::string fn_name = sanitize_ident(opts.function_name, "baked_kernel");
    switch (opts.target) {
        case CodegenTarget::Cpp20:
            if (opts.emit_extern_c) os << "extern \"C\" ";
            os << "void " << fn_name << "(\n";
            break;
        case CodegenTarget::MetalSL:
            os << "inline void " << fn_name << "(\n";
            break;
        case CodegenTarget::Cuda:
            if (opts.emit_extern_c) os << "extern \"C\" ";
            os << "__host__ __device__ inline void " << fn_name << "(\n";
            break;
    }

    const size_t total_params = in_slots.size() + out_slots.size();
    size_t param_idx = 0;
    for (size_t i = 0; i < in_slots.size(); ++i) {
        os << "    ";
        if (opts.target == CodegenTarget::MetalSL) {
            os << "const device " << scalar_type << "* " << in_names[i];
        } else {
            os << "const " << scalar_type << "* __restrict__ " << in_names[i];
        }
        os << (++param_idx < total_params ? ",\n" : "\n");
    }
    for (size_t i = 0; i < out_slots.size(); ++i) {
        os << "    ";
        if (opts.target == CodegenTarget::MetalSL) {
            os << "device " << scalar_type << "* " << out_names[i];
        } else {
            os << scalar_type << "* __restrict__ " << out_names[i];
        }
        os << (++param_idx < total_params ? ",\n" : "\n");
    }
    os << ") {\n";

    for (size_t i = 0; i < in_slots.size(); ++i) {
        if (!in_used[i]) os << "    (void)" << in_names[i] << ";\n";
    }
    for (size_t i = 0; i < out_slots.size(); ++i) {
        if (!out_used[i]) os << "    (void)" << out_names[i] << ";\n";
    }

    for (size_t i = 0; i < nodes.size(); ++i) {
        if (!live[i]) continue;
        const TraceNode& n = nodes[i];
        if (n.op == TraceOp::Const) continue;  // Inlined as typed literals
        const bool is_bool = op_is_bool(n.op);
        os << "    const " << (is_bool ? "bool" : scalar_type) << " v" << i << " = ";
        switch (n.op) {
            case TraceOp::Input:
                os << in_names[n.input_slot] << "[" << n.input_index << "]";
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
            case TraceOp::Abs:
            case TraceOp::Sin:
            case TraceOp::Cos:
            case TraceOp::Exp:
            case TraceOp::Expm1:
            case TraceOp::Log:
            case TraceOp::Log1p:
            case TraceOp::Floor:
            case TraceOp::Ceil:
                os << math_fn_name(n.op, opts.target, single_precision) << "(" << ref_scalar(n.a) << ")";
                break;
            case TraceOp::Atan2:
            case TraceOp::Pow:
                os << math_fn_name(n.op, opts.target, single_precision)
                   << "(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::Min: {
                const std::string a = ref_scalar(n.a);
                const std::string b = ref_scalar(n.b);
                os << "(" << a << " < " << b << " ? " << a << " : " << b << ")";
                break;
            }
            case TraceOp::Max: {
                const std::string a = ref_scalar(n.a);
                const std::string b = ref_scalar(n.b);
                os << "(" << a << " > " << b << " ? " << a << " : " << b << ")";
                break;
            }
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
                break;
        }
        os << ";\n";
    }

    for (const auto& out : outputs) {
        os << "    " << out_names[out.slot] << "[" << out.index << "] = " << ref_scalar(out.node_id) << ";\n";
    }
    os << "}\n";
    return os.str();
}

}  // namespace steel_ref
