// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/math/scalar.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace steel_ref {

/// SSA operation kinds recorded by `TraceTape` when running Steel dynamics
/// kernels with `Scalar = TraceScalar` (symbolic expression tracing).
enum class TraceOp : uint8_t {
    Const = 0,
    Input = 1,
    Add = 2,
    Sub = 3,
    Mul = 4,
    Div = 5,
    Neg = 6,
    Sqrt = 7,
    Abs = 8,
    Sin = 9,
    Cos = 10,
    Atan2 = 11,
    Exp = 12,
    Expm1 = 13,
    Log = 14,
    Log1p = 15,
    Pow = 16,
    Floor = 17,
    Ceil = 18,
    Min = 19,
    Max = 20,
    CmpLt = 21,
    CmpLe = 22,
    CmpGt = 23,
    CmpGe = 24,
    CmpEq = 25,
    CmpNe = 26,
    And = 27,
    Or = 28,
    Not = 29,
    Select = 30,
};

struct TraceNode {
    TraceOp op = TraceOp::Const;
    uint32_t a = 0;
    uint32_t b = 0;
    uint32_t c = 0;
    double imm = 0.0;
    uint32_t input_slot = 0;
    uint32_t input_index = 0;
};

struct TraceSlot {
    std::string name;
    uint32_t size = 0;
};

struct TraceOutput {
    uint32_t slot = 0;
    uint32_t index = 0;
    uint32_t node_id = 0;
};

/// Append-only SSA expression DAG with on-the-fly constant folding,
/// algebraic identity pruning (zero/one sparsity elimination), CSE, DCE,
/// and direct float/double evaluation.
class TraceTape {
public:
    TraceTape() {
        // Reserve canonical constants 0.0 and 1.0 at IDs 0 and 1.
        zero_id_ = make_const(0.0);
        one_id_ = make_const(1.0);
    }

    uint32_t zero_id() const noexcept { return zero_id_; }
    uint32_t one_id() const noexcept { return one_id_; }

    uint32_t add_input_slot(std::string name, uint32_t size) {
        uint32_t slot = static_cast<uint32_t>(input_slots_.size());
        input_slots_.push_back({std::move(name), size});
        return slot;
    }

    uint32_t add_output_slot(std::string name, uint32_t size) {
        uint32_t slot = static_cast<uint32_t>(output_slots_.size());
        output_slots_.push_back({std::move(name), size});
        return slot;
    }

    uint32_t make_const(double v);
    uint32_t make_input(uint32_t slot, uint32_t index);
    uint32_t make_unary(TraceOp op, uint32_t a);
    uint32_t make_binary(TraceOp op, uint32_t a, uint32_t b);
    uint32_t make_select(uint32_t cond, uint32_t a, uint32_t b);

    void record_output(uint32_t slot, uint32_t index, uint32_t node_id) {
        outputs_.push_back({slot, index, node_id});
    }

    /// Eliminate nodes unreachable from recorded outputs and compact IDs.
    void compact_dce();

    /// Concrete evaluation of the tape for verification against `float` / `double` reference.
    void evaluate(const float* const* inputs, float* const* outputs) const;
    void evaluate(const double* const* inputs, double* const* outputs) const;

    const std::vector<TraceNode>& nodes() const noexcept { return nodes_; }
    const std::vector<TraceSlot>& input_slots() const noexcept { return input_slots_; }
    const std::vector<TraceSlot>& output_slots() const noexcept { return output_slots_; }
    const std::vector<TraceOutput>& outputs() const noexcept { return outputs_; }

    static TraceTape*& active_slot() noexcept {
        thread_local TraceTape* current = nullptr;
        return current;
    }

    static TraceTape& active() noexcept { return *active_slot(); }

    struct Scope {
        TraceTape* prev = nullptr;
        explicit Scope(TraceTape& tape) noexcept : prev(TraceTape::active_slot()) {
            TraceTape::active_slot() = &tape;
        }
        ~Scope() noexcept { TraceTape::active_slot() = prev; }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    };

private:
    struct ExprKey {
        uint8_t op;
        uint32_t a;
        uint32_t b;
        uint32_t c;
        bool operator==(const ExprKey& o) const noexcept {
            return op == o.op && a == o.a && b == o.b && c == o.c;
        }
    };
    struct ExprKeyHash {
        size_t operator()(const ExprKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(k.op) * 0x9e3779b97f4a7c15ULL;
            h ^= static_cast<uint64_t>(k.a) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= static_cast<uint64_t>(k.b) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= static_cast<uint64_t>(k.c) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return static_cast<size_t>(h);
        }
    };

    bool is_const(uint32_t id, double* out = nullptr) const noexcept {
        const auto& n = nodes_[id];
        if (n.op != TraceOp::Const) return false;
        if (out) *out = n.imm;
        return true;
    }

    uint32_t emit_node(const TraceNode& node);

    std::vector<TraceNode> nodes_;
    std::vector<TraceSlot> input_slots_;
    std::vector<TraceSlot> output_slots_;
    std::vector<TraceOutput> outputs_;
    std::unordered_map<uint64_t, uint32_t> const_map_;
    std::unordered_map<ExprKey, uint32_t, ExprKeyHash> cse_map_;
    uint32_t zero_id_ = 0;
    uint32_t one_id_ = 1;
};

// ── TraceBool & TraceScalar ────────────────────────────────────────────────

struct TraceBool {
    uint32_t id = 0;

    TraceBool() : id(TraceTape::active().zero_id()) {}
    explicit TraceBool(uint32_t node_id) noexcept : id(node_id) {}
    TraceBool(bool v) : id(v ? TraceTape::active().one_id() : TraceTape::active().zero_id()) {}

    TraceBool operator!() const {
        return TraceBool(TraceTape::active().make_unary(TraceOp::Not, id));
    }
    TraceBool operator&&(const TraceBool& o) const {
        return TraceBool(TraceTape::active().make_binary(TraceOp::And, id, o.id));
    }
    TraceBool operator||(const TraceBool& o) const {
        return TraceBool(TraceTape::active().make_binary(TraceOp::Or, id, o.id));
    }
};

struct TraceScalar {
    uint32_t id = 0;

    TraceScalar() : id(TraceTape::active().zero_id()) {}
    explicit TraceScalar(uint32_t node_id, int /*tag*/) noexcept : id(node_id) {}
    TraceScalar(float v) : id(TraceTape::active().make_const(static_cast<double>(v))) {}
    TraceScalar(double v) : id(TraceTape::active().make_const(v)) {}
    TraceScalar(int v) : id(TraceTape::active().make_const(static_cast<double>(v))) {}

    static TraceScalar from_node(uint32_t node_id) noexcept { return TraceScalar(node_id, 0); }
    static TraceScalar input(uint32_t slot, uint32_t index) {
        return from_node(TraceTape::active().make_input(slot, index));
    }

    TraceScalar operator-() const {
        return from_node(TraceTape::active().make_unary(TraceOp::Neg, id));
    }
    TraceScalar operator+(const TraceScalar& o) const {
        return from_node(TraceTape::active().make_binary(TraceOp::Add, id, o.id));
    }
    TraceScalar operator-(const TraceScalar& o) const {
        return from_node(TraceTape::active().make_binary(TraceOp::Sub, id, o.id));
    }
    TraceScalar operator*(const TraceScalar& o) const {
        return from_node(TraceTape::active().make_binary(TraceOp::Mul, id, o.id));
    }
    TraceScalar operator/(const TraceScalar& o) const {
        return from_node(TraceTape::active().make_binary(TraceOp::Div, id, o.id));
    }

    TraceScalar& operator+=(const TraceScalar& o) { *this = *this + o; return *this; }
    TraceScalar& operator-=(const TraceScalar& o) { *this = *this - o; return *this; }
    TraceScalar& operator*=(const TraceScalar& o) { *this = *this * o; return *this; }
    TraceScalar& operator/=(const TraceScalar& o) { *this = *this / o; return *this; }
};

inline TraceScalar operator+(float a, const TraceScalar& b) { return TraceScalar(a) + b; }
inline TraceScalar operator-(float a, const TraceScalar& b) { return TraceScalar(a) - b; }
inline TraceScalar operator*(float a, const TraceScalar& b) { return TraceScalar(a) * b; }
inline TraceScalar operator/(float a, const TraceScalar& b) { return TraceScalar(a) / b; }
inline TraceScalar operator+(double a, const TraceScalar& b) { return TraceScalar(a) + b; }
inline TraceScalar operator-(double a, const TraceScalar& b) { return TraceScalar(a) - b; }
inline TraceScalar operator*(double a, const TraceScalar& b) { return TraceScalar(a) * b; }
inline TraceScalar operator/(double a, const TraceScalar& b) { return TraceScalar(a) / b; }

template <>
struct ScalarTraits<TraceScalar> {
    static constexpr bool is_traced = true;
    using Bool = TraceBool;
};

template <>
struct ScalarOps<TraceScalar> {
    static constexpr bool is_traced = true;
    using Bool = TraceBool;

    static inline TraceScalar zero() { return TraceScalar::from_node(TraceTape::active().zero_id()); }
    static inline TraceScalar one() { return TraceScalar::from_node(TraceTape::active().one_id()); }
    static inline TraceScalar constant(double v) {
        return TraceScalar::from_node(TraceTape::active().make_const(v));
    }

    static inline TraceScalar abs(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Abs, x.id));
    }
    static inline TraceScalar sqrt(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Sqrt, x.id));
    }
    static inline TraceScalar sin(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Sin, x.id));
    }
    static inline TraceScalar cos(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Cos, x.id));
    }
    static inline TraceScalar atan2(const TraceScalar& y, const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_binary(TraceOp::Atan2, y.id, x.id));
    }
    static inline TraceScalar exp(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Exp, x.id));
    }
    static inline TraceScalar expm1(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Expm1, x.id));
    }
    static inline TraceScalar log(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Log, x.id));
    }
    static inline TraceScalar log1p(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Log1p, x.id));
    }
    static inline TraceScalar pow(const TraceScalar& a, const TraceScalar& b) {
        return TraceScalar::from_node(TraceTape::active().make_binary(TraceOp::Pow, a.id, b.id));
    }
    static inline TraceScalar floor(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Floor, x.id));
    }
    static inline TraceScalar ceil(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Ceil, x.id));
    }
    static inline TraceScalar hypot(const TraceScalar& a, const TraceScalar& b) {
        return sqrt(a * a + b * b);
    }
    static inline TraceScalar min(const TraceScalar& a, const TraceScalar& b) {
        return TraceScalar::from_node(TraceTape::active().make_binary(TraceOp::Min, a.id, b.id));
    }
    static inline TraceScalar max(const TraceScalar& a, const TraceScalar& b) {
        return TraceScalar::from_node(TraceTape::active().make_binary(TraceOp::Max, a.id, b.id));
    }
    static inline TraceScalar select(const TraceBool& c, const TraceScalar& a, const TraceScalar& b) {
        return TraceScalar::from_node(TraceTape::active().make_select(c.id, a.id, b.id));
    }

    static inline TraceBool lt(const TraceScalar& a, const TraceScalar& b) {
        return TraceBool(TraceTape::active().make_binary(TraceOp::CmpLt, a.id, b.id));
    }
    static inline TraceBool le(const TraceScalar& a, const TraceScalar& b) {
        return TraceBool(TraceTape::active().make_binary(TraceOp::CmpLe, a.id, b.id));
    }
    static inline TraceBool gt(const TraceScalar& a, const TraceScalar& b) {
        return TraceBool(TraceTape::active().make_binary(TraceOp::CmpGt, a.id, b.id));
    }
    static inline TraceBool ge(const TraceScalar& a, const TraceScalar& b) {
        return TraceBool(TraceTape::active().make_binary(TraceOp::CmpGe, a.id, b.id));
    }
    static inline TraceBool eq(const TraceScalar& a, const TraceScalar& b) {
        return TraceBool(TraceTape::active().make_binary(TraceOp::CmpEq, a.id, b.id));
    }
    static inline TraceBool ne(const TraceScalar& a, const TraceScalar& b) {
        return TraceBool(TraceTape::active().make_binary(TraceOp::CmpNe, a.id, b.id));
    }
    static inline bool is_finite(const TraceScalar&) noexcept { return true; }
};

}  // namespace steel_ref
