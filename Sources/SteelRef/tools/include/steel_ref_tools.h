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
typedef struct steel_ref_solver_dynamics_trace steel_ref_solver_dynamics_trace;
typedef struct steel_ref_staged_dynamics steel_ref_staged_dynamics;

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
    STEEL_REF_CODEGEN_CUDA = 2,
    STEEL_REF_CODEGEN_CPP20_SIMD = 3
} steel_ref_codegen_target;

typedef enum steel_ref_bake_dynamic_mask {
    STEEL_REF_BAKE_DYNAMIC_NONE = 0,
    STEEL_REF_BAKE_DYNAMIC_MASS_INERTIA = 1 << 0,
    STEEL_REF_BAKE_DYNAMIC_DRIVES = 1 << 1,
    STEEL_REF_BAKE_DYNAMIC_LIMITS = 1 << 2,
    STEEL_REF_BAKE_DYNAMIC_DAMPING = 1 << 3
} steel_ref_bake_dynamic_mask;

typedef enum steel_ref_compilation_strategy {
    STEEL_REF_COMPILE_FALLBACK_GENERAL = 0,
    STEEL_REF_COMPILE_FULL_STEP_1T_PER_WORLD = 1,
    STEEL_REF_COMPILE_DYNAMICS_STAGE_1T_PER_WORLD = 2,
    STEEL_REF_COMPILE_STAGED_DYNAMICS = 3
} steel_ref_compilation_strategy;

/* ── Configuration & Statistics Structs ─────────────────────────────────── */

typedef struct steel_ref_bake_config {
    bool use_reverse_cholesky;
    bool loop_rolled_pgs;
    bool schedule_live_range;
    uint32_t dynamic_mask;
    int32_t fission_dof_threshold;
    int32_t fission_live_threshold;
} steel_ref_bake_config;

typedef struct steel_ref_tape_stats {
    size_t total_nodes;
    size_t arith_nodes;
    size_t trans_nodes;
    size_t select_nodes;
    size_t input_nodes;
    size_t const_nodes;
    size_t output_count;
    size_t loop_count;
    size_t call_count;
    size_t loop_body_nodes;
    size_t peak_live_values;
    size_t scheduled_peak_live_values;
} steel_ref_tape_stats;

typedef struct steel_ref_compilation_decision {
    int32_t strategy;
    int32_t dofs_per_world;
    int32_t world_count;
    size_t estimated_nodes;
    size_t estimated_peak_live;
} steel_ref_compilation_decision;

steel_ref_bake_config steel_ref_bake_config_default(void);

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

steel_ref_tape* steel_ref_trace_solver_articulation_fk(
    const steel_ref_solver* solver,
    int32_t art
);

steel_ref_tape* steel_ref_trace_articulation_dynamics(
    const steel_ref_model* model,
    const steel_ref_options* opt,
    int32_t art
);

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

steel_ref_tape* steel_ref_trace_solver_world_full_step(
    const steel_ref_solver* solver,
    int32_t world,
    const steel_ref_bake_config* config
);

steel_ref_tape* steel_ref_trace_solver_world_dynamics(
    const steel_ref_solver* solver,
    int32_t world,
    const steel_ref_bake_config* config
);

steel_ref_solver_dynamics_trace* steel_ref_trace_solver_world_dynamics_layout(
    const steel_ref_solver* solver,
    int32_t world,
    const steel_ref_bake_config* config
);

size_t steel_ref_solver_dynamics_trace_emit_metal(
    const steel_ref_solver_dynamics_trace* trace,
    const char* prefix,
    char* out_buf,
    size_t out_buf_cap
);

void steel_ref_solver_dynamics_trace_stats(
    const steel_ref_solver_dynamics_trace* trace,
    steel_ref_tape_stats* out_stats
);

void steel_ref_solver_dynamics_trace_destroy(
    steel_ref_solver_dynamics_trace* trace
);

steel_ref_staged_dynamics* steel_ref_trace_solver_world_staged_dynamics(
    const steel_ref_solver* solver,
    int32_t world,
    const steel_ref_bake_config* config
);

size_t steel_ref_staged_dynamics_emit_metal(
    const steel_ref_staged_dynamics* plan,
    const char* prefix,
    bool schedule_live_range,
    char* out_buf,
    size_t out_buf_cap
);

void steel_ref_staged_dynamics_stats(
    const steel_ref_staged_dynamics* plan,
    steel_ref_tape_stats* out_stage0_stats,
    steel_ref_tape_stats* out_stage1_stats,
    int32_t* out_hnz_count,
    int32_t* out_lnz_count
);

void steel_ref_staged_dynamics_destroy(steel_ref_staged_dynamics* plan);

uint64_t steel_ref_solver_world_compilation_hash(
    const steel_ref_solver* solver,
    int32_t world,
    const steel_ref_bake_config* config
);

steel_ref_compilation_decision steel_ref_solver_choose_compilation_plan(
    const steel_ref_solver* solver,
    int32_t world_count,
    bool has_dynamic_contacts,
    const steel_ref_bake_config* config
);

size_t steel_ref_tape_node_count(const steel_ref_tape* tape);
size_t steel_ref_tape_output_count(const steel_ref_tape* tape);
void steel_ref_tape_get_stats(const steel_ref_tape* tape, steel_ref_tape_stats* out_stats);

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

/* Per-articulation-class Metal dynamics & 2-stage in-place fission C ABI. */
uint64_t steel_ref_solver_articulation_metal_hash(
    const steel_ref_solver* solver,
    int32_t art
);

steel_ref_tape* steel_ref_solver_trace_articulation_metal_dynamics(
    const steel_ref_solver* solver,
    int32_t art
);

size_t steel_ref_tape_emit_metal_articulation_dynamics_kernel(
    const steel_ref_tape* tape,
    const char* kernel_name,
    uint32_t nq_world,
    uint32_t nd_world,
    uint32_t nb_world,
    uint32_t na_world,
    uint32_t l_stride_world,
    char* out_buf,
    size_t out_buf_cap
);

typedef struct steel_ref_staged_art_metal steel_ref_staged_art_metal;

steel_ref_staged_art_metal* steel_ref_solver_trace_articulation_metal_staged_dynamics(
    const steel_ref_solver* solver,
    int32_t art
);

size_t steel_ref_staged_art_metal_emit(
    const steel_ref_staged_art_metal* plan,
    const char* prefix,
    uint32_t nq_world,
    uint32_t nd_world,
    uint32_t nb_world,
    uint32_t na_world,
    uint32_t l_stride_world,
    char* out_buf,
    size_t out_buf_cap
);

void steel_ref_staged_art_metal_stats(
    const steel_ref_staged_art_metal* plan,
    steel_ref_tape_stats* out_stage0_stats,
    steel_ref_tape_stats* out_stage1_stats,
    int32_t* out_hnz_count
);

void steel_ref_staged_art_metal_destroy(steel_ref_staged_art_metal* plan);

/* Emits static ancestor-tree sparse solve helpers for `Solver.metal`'s `steel_response`. */
size_t steel_ref_solver_emit_metal_sparse_response_helpers(
    const steel_ref_solver* solver,
    int32_t world,
    char* out_buf,
    size_t out_buf_cap
);

size_t steel_ref_tape_emit_metal_world_step(
    const steel_ref_tape* tape,
    const char* prefix,
    int32_t nq,
    int32_t nd,
    bool schedule_live_range,
    char* out_buf,
    size_t out_buf_cap
);

size_t steel_ref_tape_emit_metal_world_dynamics(
    const steel_ref_tape* tape,
    const char* prefix,
    int32_t nq,
    int32_t nd,
    int32_t nb,
    int32_t lnz_count,
    bool schedule_live_range,
    char* out_buf,
    size_t out_buf_cap
);

void steel_ref_tape_destroy(steel_ref_tape* tape);

/* ── Specialization Registry & Differential Verifier Controls ───────────── */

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
