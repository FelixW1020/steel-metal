/* SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors */
/* SPDX-License-Identifier: Apache-2.0 */

#ifndef STEEL_REF_TOOLS_H
#define STEEL_REF_TOOLS_H

#include "steel_ref.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ── Opaque Handles ─────────────────────────────────────────────────────── */

typedef struct steel_ref_tape steel_ref_tape;

/* ── Enums (ABI-aligned with steel_ref C++ Specialization & Codegen) ────── */

typedef enum steel_ref_stage_id {
    STEEL_REF_STAGE_PRESCALE_VELOCITIES = 0,
    STEEL_REF_STAGE_FORWARD_KINEMATICS = 1,
    STEEL_REF_STAGE_INVERSE_DYNAMICS = 2,
    STEEL_REF_STAGE_COMPUTE_TAU = 3,
    STEEL_REF_STAGE_MASS_MATRIX = 4,
    STEEL_REF_STAGE_FACTORIZE = 5,
    STEEL_REF_STAGE_PREDICTOR = 6,
    STEEL_REF_STAGE_COLLIDE_AND_REDUCE = 7,
    STEEL_REF_STAGE_BUILD_ROWS = 8,
    STEEL_REF_STAGE_COMPUTE_RESPONSES = 9,
    STEEL_REF_STAGE_COMPUTE_RHS = 10,
    STEEL_REF_STAGE_SOLVE_CONSTRAINTS = 11,
    STEEL_REF_STAGE_INTEGRATE = 12,
    STEEL_REF_STAGE_SLEEP_AND_OBSERVABLES = 13,
    STEEL_REF_STAGE_COUNT = 14
} steel_ref_stage_id;

typedef enum steel_ref_codegen_target {
    STEEL_REF_CODEGEN_CPP20 = 0,
    STEEL_REF_CODEGEN_METAL_SL = 1,
    STEEL_REF_CODEGEN_CUDA = 2
} steel_ref_codegen_target;

/* ── Stage Hook Callback Signature ──────────────────────────────────────── */

typedef int32_t (*steel_ref_stage_hook_fn)(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    float dt,
    void* user_ctx
);

/* ── Symbolic Tracing & Code Generation ─────────────────────────────────── */

steel_ref_tape* steel_ref_trace_articulation_fk(
    const steel_ref_model* model,
    int32_t art
);

/* Traces forward kinematics directly from a solver's live authoritative model. */
steel_ref_tape* steel_ref_trace_solver_articulation_fk(
    const steel_ref_solver* solver,
    int32_t art
);

/* Traces unconstrained articulation dynamics with runtime `dt` as an explicit
 * symbolic input slot `dt[1]`. */
steel_ref_tape* steel_ref_trace_articulation_dynamics(
    const steel_ref_model* model,
    const steel_ref_options* opt,
    int32_t art
);

/* Traces unconstrained articulation dynamics directly from a solver's live
 * authoritative model and options. */
steel_ref_tape* steel_ref_trace_solver_articulation_dynamics(
    const steel_ref_solver* solver,
    int32_t art
);

/* Traces a full world's Metal-ABI fused dynamics stage (reverse L^T L Cholesky,
 * body poses, COMs, motion subspace, v_hat, L, and body speeds). */
steel_ref_tape* steel_ref_trace_solver_world_metal_dynamics(
    const steel_ref_solver* solver,
    int32_t world
);

/* Traces a full world's unconstrained fused substep (dynamics + integration) for
 * 1-thread-per-world Metal rollout execution. */
steel_ref_tape* steel_ref_trace_solver_world_metal_full_step(
    const steel_ref_solver* solver,
    int32_t world
);

size_t steel_ref_tape_node_count(const steel_ref_tape* tape);
size_t steel_ref_tape_output_count(const steel_ref_tape* tape);

/* Returns required character count (excluding NUL), writing NUL-terminated
 * source if out_buf != NULL and out_buf_cap > 0. */
size_t steel_ref_tape_emit_code(
    const steel_ref_tape* tape,
    const char* function_name,
    int32_t target,
    bool single_precision,
    char* out_buf,
    size_t out_buf_cap
);

/* Emits a standalone Metal compute kernel matching `SteelMetalDynamicsEncoder`. */
size_t steel_ref_tape_emit_metal_dynamics_kernel(
    const steel_ref_tape* tape,
    const char* kernel_name,
    char* out_buf,
    size_t out_buf_cap
);

/* Emits a standalone Metal compute kernel matching `SteelMetalFullStepEncoder`. */
size_t steel_ref_tape_emit_metal_full_step_kernel(
    const steel_ref_tape* tape,
    const char* kernel_name,
    char* out_buf,
    size_t out_buf_cap
);

void steel_ref_tape_destroy(steel_ref_tape* tape);

/* ── Specialization Registry & Differential Verifier Controls ───────────── */
/* Note: `steel_ref_registry_create` and `steel_ref_registry_destroy` live in
 * `steel_ref_base.h`. */

int32_t steel_ref_registry_register_stage_hook(
    steel_ref_registry* reg,
    int32_t stage_id,
    steel_ref_stage_hook_fn fn,
    void* user_ctx
);

int32_t steel_ref_registry_register_baked_articulation(
    steel_ref_registry* reg,
    const steel_ref_model* model,
    const steel_ref_options* opt,
    int32_t art,
    bool by_morphology_hash
);

/* Bakes and registers directly from a solver's live authoritative model and options. */
int32_t steel_ref_registry_register_baked_solver_articulation(
    steel_ref_registry* reg,
    const steel_ref_solver* solver,
    int32_t art,
    bool by_morphology_hash
);

void steel_ref_registry_enable_verifier(
    steel_ref_registry* reg,
    bool enabled,
    double abs_tol,
    double rel_tol,
    bool abort_on_failure
);

size_t steel_ref_registry_verifier_report_count(const steel_ref_registry* reg);
size_t steel_ref_registry_verifier_failure_count(const steel_ref_registry* reg);

#ifdef __cplusplus
}
#endif

#endif /* STEEL_REF_TOOLS_H */
