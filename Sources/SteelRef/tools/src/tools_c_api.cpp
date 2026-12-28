// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref_tools.h"

#include "steel_ref/abi/registry.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/runtime/c_handles.hpp"
#include "steel_ref/tools/articulation_baker.hpp"
#include "steel_ref/tools/codegen.hpp"
#include "steel_ref/tools/metal_codegen.hpp"
#include "steel_ref/tools/trace_scalar.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace steel_ref;

static_assert(STEEL_REF_STAGE_COUNT == static_cast<int32_t>(StageId::Count),
              "steel_ref_stage_id count mismatch");
static_assert(STEEL_REF_STAGE_SLEEP_AND_OBSERVABLES == static_cast<int32_t>(StageId::SleepAndObservables),
              "steel_ref_stage_id value mismatch");
static_assert(STEEL_REF_CODEGEN_CPP20 == static_cast<int32_t>(CodegenTarget::Cpp20),
              "steel_ref_codegen_target CPP20 mismatch");
static_assert(STEEL_REF_CODEGEN_METAL_SL == static_cast<int32_t>(CodegenTarget::MetalSL),
              "steel_ref_codegen_target METAL_SL mismatch");
static_assert(STEEL_REF_CODEGEN_CUDA == static_cast<int32_t>(CodegenTarget::Cuda),
              "steel_ref_codegen_target CUDA mismatch");

struct steel_ref_tape {
    TraceTape tape;
};

namespace {

struct StageHookSlot {
    steel_ref_stage_hook_fn fn = nullptr;
    void* user_ctx = nullptr;
};

struct ToolsRegistryCState {
    std::vector<VerificationReport> reports;
    std::vector<std::unique_ptr<BakedArticulationTape>> owned_baked;
    std::array<StageHookSlot, static_cast<size_t>(StageId::Count)> hooks{};
};

ToolsRegistryCState& ensure_tools_c_state(steel_ref_registry* reg) {
    if (!reg->reg.solver_c_state) {
        auto state = std::make_shared<ToolsRegistryCState>();
        reg->reg.solver_c_state = state;
        solver_registry(reg->reg).verifier.reports = &state->reports;
    }
    return *static_cast<ToolsRegistryCState*>(reg->reg.solver_c_state.get());
}

const ToolsRegistryCState* find_tools_c_state(const steel_ref_registry* reg) noexcept {
    if (reg == nullptr || !reg->reg.solver_c_state) return nullptr;
    return static_cast<const ToolsRegistryCState*>(reg->reg.solver_c_state.get());
}

Status c_stage_hook_trampoline(StepContext& ctx, void* user_ctx) {
    const auto* slot = static_cast<const StageHookSlot*>(user_ctx);
    if (slot == nullptr || slot->fn == nullptr) return Status::InternalError;
    steel_ref_state_view csv = to_c_state(ctx.state);
    const int32_t rc = slot->fn(current_active_c_solver(), &csv, ctx.dt, slot->user_ctx);
    return static_cast<Status>(rc);
}

}  // namespace

extern "C" {

// ── Symbolic Tracing & Codegen C API ───────────────────────────────────────

steel_ref_tape* steel_ref_trace_articulation_fk(
    const steel_ref_model* model,
    int32_t art
) {
    if (model == nullptr || art < 0 || art >= model->data.articulation_count) return nullptr;
    ModelData integrated = model->data;
    integrated.finalize_integrated();
    auto* handle = new steel_ref_tape();
    handle->tape = trace_articulation_fk(integrated, art);
    return handle;
}

steel_ref_tape* steel_ref_trace_solver_articulation_fk(
    const steel_ref_solver* solver,
    int32_t art
) {
    if (solver == nullptr || !solver->impl) return nullptr;
    const ModelData& m = solver->impl->model();
    if (art < 0 || art >= m.articulation_count) return nullptr;
    auto* handle = new steel_ref_tape();
    handle->tape = trace_articulation_fk(m, art);
    return handle;
}

steel_ref_tape* steel_ref_trace_articulation_dynamics(
    const steel_ref_model* model,
    const steel_ref_options* opt,
    int32_t art
) {
    if (model == nullptr || art < 0 || art >= model->data.articulation_count) {
        return nullptr;
    }
    ModelData integrated = model->data;
    integrated.finalize_integrated();
    auto* handle = new steel_ref_tape();
    handle->tape = trace_articulation_free_dynamics(integrated, from_c_options(opt), art);
    return handle;
}

steel_ref_tape* steel_ref_trace_solver_articulation_dynamics(
    const steel_ref_solver* solver,
    int32_t art
) {
    if (solver == nullptr || !solver->impl) return nullptr;
    const ModelData& m = solver->impl->model();
    if (art < 0 || art >= m.articulation_count) return nullptr;
    auto* handle = new steel_ref_tape();
    handle->tape = trace_articulation_free_dynamics(m, solver->impl->options(), art);
    return handle;
}

steel_ref_tape* steel_ref_trace_solver_world_metal_dynamics(
    const steel_ref_solver* solver,
    int32_t world
) {
    if (solver == nullptr || !solver->impl) return nullptr;
    const ModelData& m = solver->impl->model();
    if (world < 0 || world >= m.world_count) return nullptr;
    TraceTape traced = trace_world_metal_dynamics(m, solver->impl->options(), world);
    if (traced.outputs().empty()) return nullptr;
    auto* handle = new steel_ref_tape();
    handle->tape = std::move(traced);
    return handle;
}

steel_ref_tape* steel_ref_trace_solver_world_metal_full_step(
    const steel_ref_solver* solver,
    int32_t world
) {
    if (solver == nullptr || !solver->impl) return nullptr;
    const ModelData& m = solver->impl->model();
    if (world < 0 || world >= m.world_count) return nullptr;
    TraceTape traced = trace_world_metal_full_step(m, solver->impl->options(), world);
    if (traced.outputs().empty()) return nullptr;
    auto* handle = new steel_ref_tape();
    handle->tape = std::move(traced);
    return handle;
}

size_t steel_ref_tape_node_count(const steel_ref_tape* tape) {
    return tape != nullptr ? tape->tape.nodes().size() : 0u;
}

size_t steel_ref_tape_output_count(const steel_ref_tape* tape) {
    return tape != nullptr ? tape->tape.outputs().size() : 0u;
}

size_t steel_ref_tape_emit_code(
    const steel_ref_tape* tape,
    const char* function_name,
    int32_t target,
    bool single_precision,
    char* out_buf,
    size_t out_buf_cap
) {
    if (tape == nullptr) return 0u;
    if (target < STEEL_REF_CODEGEN_CPP20 || target > STEEL_REF_CODEGEN_CUDA) {
        if (out_buf != nullptr && out_buf_cap > 0) out_buf[0] = '\0';
        return 0u;
    }
    CodegenOptions cg;
    cg.function_name = (function_name != nullptr && function_name[0] != '\0')
        ? std::string(function_name) : std::string("baked_kernel");
    cg.target = static_cast<CodegenTarget>(target);
    cg.single_precision = single_precision;
    const std::string code = emit_kernel(tape->tape, cg);
    if (out_buf != nullptr && out_buf_cap > 0) {
        const size_t n = std::min(code.size(), out_buf_cap - 1u);
        if (n > 0) std::memcpy(out_buf, code.data(), n);
        out_buf[n] = '\0';
    }
    return code.size();
}

size_t steel_ref_tape_emit_metal_dynamics_kernel(
    const steel_ref_tape* tape,
    const char* kernel_name,
    char* out_buf,
    size_t out_buf_cap
) {
    if (tape == nullptr) return 0u;
    const std::string name = (kernel_name != nullptr && kernel_name[0] != '\0')
        ? std::string(kernel_name) : std::string("steel_baked_dynamics");
    const std::string code = emit_metal_dynamics_kernel(tape->tape, name);
    if (out_buf != nullptr && out_buf_cap > 0) {
        const size_t n = std::min(code.size(), out_buf_cap - 1u);
        if (n > 0) std::memcpy(out_buf, code.data(), n);
        out_buf[n] = '\0';
    }
    return code.size();
}

size_t steel_ref_tape_emit_metal_full_step_kernel(
    const steel_ref_tape* tape,
    const char* kernel_name,
    char* out_buf,
    size_t out_buf_cap
) {
    if (tape == nullptr) return 0u;
    const std::string name = (kernel_name != nullptr && kernel_name[0] != '\0')
        ? std::string(kernel_name) : std::string("steel_baked_full_step");
    const std::string code = emit_metal_full_step_kernel(tape->tape, name);
    if (out_buf != nullptr && out_buf_cap > 0) {
        const size_t n = std::min(code.size(), out_buf_cap - 1u);
        if (n > 0) std::memcpy(out_buf, code.data(), n);
        out_buf[n] = '\0';
    }
    return code.size();
}

void steel_ref_tape_destroy(steel_ref_tape* tape) {
    delete tape;
}

// ── Specialization Registry & Verifier C API ───────────────────────────────

int32_t steel_ref_registry_register_stage_hook(
    steel_ref_registry* reg,
    int32_t stage_id,
    steel_ref_stage_hook_fn fn,
    void* user_ctx
) {
    if (reg == nullptr || stage_id < 0 || stage_id >= STEEL_REF_STAGE_COUNT) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    ToolsRegistryCState& c_state = ensure_tools_c_state(reg);
    SpecializationRegistry& sreg = solver_registry(reg->reg);
    const size_t idx = static_cast<size_t>(stage_id);
    if (fn == nullptr) {
        c_state.hooks[idx] = StageHookSlot{};
        sreg.register_stage(static_cast<StageId>(stage_id), nullptr, nullptr);
    } else {
        c_state.hooks[idx] = StageHookSlot{fn, user_ctx};
        sreg.register_stage(
            static_cast<StageId>(stage_id),
            &c_stage_hook_trampoline,
            &c_state.hooks[idx]);
    }
    return STEEL_REF_OK;
}

int32_t steel_ref_registry_register_baked_articulation(
    steel_ref_registry* reg,
    const steel_ref_model* model,
    const steel_ref_options* opt,
    int32_t art,
    bool by_morphology_hash
) {
    if (reg == nullptr || model == nullptr || art < 0 ||
        art >= model->data.articulation_count) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    ModelData integrated = model->data;
    integrated.finalize_integrated();
    auto baked = std::make_unique<BakedArticulationTape>(
        bake_articulation(integrated, from_c_options(opt), art));
    const ArticulationKernelSet ks = make_tape_backed_kernels(baked.get());

    ToolsRegistryCState& c_state = ensure_tools_c_state(reg);
    SpecializationRegistry& sreg = solver_registry(reg->reg);
    if (by_morphology_hash) {
        sreg.register_morphology(baked->morphology_hash, ks);
    } else {
        sreg.register_articulation(art, ks);
    }
    c_state.owned_baked.push_back(std::move(baked));
    return STEEL_REF_OK;
}

int32_t steel_ref_registry_register_baked_solver_articulation(
    steel_ref_registry* reg,
    const steel_ref_solver* solver,
    int32_t art,
    bool by_morphology_hash
) {
    if (reg == nullptr || solver == nullptr || !solver->impl) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    const ModelData& m = solver->impl->model();
    if (art < 0 || art >= m.articulation_count) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    auto baked = std::make_unique<BakedArticulationTape>(
        bake_articulation(m, solver->impl->options(), art));
    const ArticulationKernelSet ks = make_tape_backed_kernels(baked.get());

    ToolsRegistryCState& c_state = ensure_tools_c_state(reg);
    SpecializationRegistry& sreg = solver_registry(reg->reg);
    if (by_morphology_hash) {
        sreg.register_morphology(baked->morphology_hash, ks);
    } else {
        sreg.register_articulation(art, ks);
    }
    c_state.owned_baked.push_back(std::move(baked));
    return STEEL_REF_OK;
}

void steel_ref_registry_enable_verifier(
    steel_ref_registry* reg,
    bool enabled,
    double abs_tol,
    double rel_tol,
    bool abort_on_failure
) {
    if (reg == nullptr) return;
    ToolsRegistryCState& c_state = ensure_tools_c_state(reg);
    SpecializationRegistry& sreg = solver_registry(reg->reg);
    sreg.verifier.enabled = enabled;
    sreg.verifier.abs_tol = abs_tol;
    sreg.verifier.rel_tol = rel_tol;
    sreg.verifier.abort_on_failure = abort_on_failure;
    sreg.verifier.reports = &c_state.reports;
    c_state.reports.clear();
}

size_t steel_ref_registry_verifier_report_count(const steel_ref_registry* reg) {
    if (reg == nullptr) return 0u;
    if (const auto* sreg = find_solver_registry(&reg->reg);
        sreg != nullptr && sreg->verifier.reports != nullptr) {
        return sreg->verifier.reports->size();
    }
    const auto* c_state = find_tools_c_state(reg);
    return c_state != nullptr ? c_state->reports.size() : 0u;
}

size_t steel_ref_registry_verifier_failure_count(const steel_ref_registry* reg) {
    if (reg == nullptr) return 0u;
    const std::vector<VerificationReport>* reports = nullptr;
    if (const auto* sreg = find_solver_registry(&reg->reg);
        sreg != nullptr && sreg->verifier.reports != nullptr) {
        reports = sreg->verifier.reports;
    } else if (const auto* c_state = find_tools_c_state(reg); c_state != nullptr) {
        reports = &c_state->reports;
    }
    if (reports == nullptr) return 0u;
    size_t failures = 0u;
    for (const auto& r : *reports) {
        if (!r.passed) ++failures;
    }
    return failures;
}

}  // extern "C"
