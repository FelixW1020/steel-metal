// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"
#include "steel_ref/tools/codegen.hpp"
#include "steel_ref/tools/trace_scalar.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace steel_ref {

/// Bitmask controlling which physical parameters remain runtime symbolic `TraceInput`
/// buffers (e.g., for per-world RL domain randomization) instead of being folded as
/// compile-time literals.
enum BakeDynamicMask : uint32_t {
    BAKE_DYNAMIC_NONE         = 0u,
    BAKE_DYNAMIC_MASS_INERTIA = 1u << 0,  // runtime body_mass[nb], body_inertia[3*nb]
    BAKE_DYNAMIC_DRIVES       = 1u << 1,  // runtime target_ke[nd], target_kd[nd], effort_limit[nd]
    BAKE_DYNAMIC_LIMITS       = 1u << 2,  // runtime limit_lower[nd], limit_upper[nd], velocity_limit[nd]
    BAKE_DYNAMIC_DAMPING      = 1u << 3,  // runtime passive_damping[nd]
};

/// Configuration for tracing & baking articulations or full worlds.
struct BakeConfig {
    /// Use fill-free reverse tree Cholesky (`H = L^T L`) on multi-joint articulations.
    bool use_reverse_cholesky = true;
    /// Roll iterative PGS joint-constraint sweeps into a structured `TraceLoop`
    /// instead of unrolling `iterations` copies into the flat DAG.
    bool loop_rolled_pgs = true;
    /// Reorder emitted SSA ops to minimize peak live registers.
    bool schedule_live_range = true;
    /// Bitmask of `BakeDynamicMask` parameters kept as runtime symbolic inputs.
    uint32_t dynamic_mask = BAKE_DYNAMIC_NONE;
    /// Auto-fission dynamics into 2 stages above this per-world DOF threshold.
    int32_t fission_dof_threshold = 28;
    /// Auto-fission dynamics into 2 stages above this scheduled peak-live register threshold.
    int32_t fission_live_threshold = 420;
};

/// Baked SSA tapes for a single articulation produced by symbolic tracing.
struct BakedArticulationTape {
    TraceTape fk_tape;
    TraceTape dynamics_tape;
    uint64_t morphology_hash = 0;
    uint64_t options_hash = 0;
    int32_t art_dof_count = 0;
    int32_t art_coord_count = 0;
    int32_t art_joint_count = 0;
};

/// 2-stage fissioned world dynamics plan for high-DOF worlds (> ~28 DOFs)
/// separating Stage 0 (`FK + ID + Tau + CRBA`) from Stage 1 (`ReverseTreeCholesky + Predictor`).
struct StagedDynamicsPlan {
    TraceTape stage0_fk_rnea_crba;
    TraceTape stage1_factor_predict;
    int32_t coords_per_world = 0;
    int32_t dofs_per_world = 0;
    int32_t bodies_per_world = 0;
    int32_t hnz_count = 0;
    int32_t lnz_count = 0;
    bool used_reverse_cholesky = true;

    /// End-to-end concrete evaluation running Stage 0 -> intermediate buffers -> Stage 1.
    void evaluate(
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
    ) const;
};

/// Result of tracing a world's full `SteelMetalSolver`-compatible dynamics stage.
struct SolverDynamicsTraceResult {
    TraceTape tape;
    SolverDynamicsMetalLayout layout;
};

/// Deterministic profitability strategy returned by `choose_compilation_plan`.
enum class CompilationStrategy : int32_t {
    FallbackGeneral = 0,
    FullStep1TPerWorld = 1,
    DynamicsStage1TPerWorld = 2,
    StagedDynamics = 3,
};

struct CompilationDecision {
    CompilationStrategy strategy = CompilationStrategy::FallbackGeneral;
    int32_t dofs_per_world = 0;
    int32_t world_count = 1;
    size_t estimated_nodes = 0;
    size_t estimated_peak_live = 0;
    std::string rationale;
};

/// Deterministic profitability & execution-mode selector for a scene/world.
CompilationDecision choose_compilation_plan(
    const ModelData& m,
    const Options& opt,
    int32_t world_count,
    bool has_dynamic_contacts,
    const BakeConfig& cfg = {}
);

/// Compute a deterministic 64-bit cache key for a compiled world covering morphology,
/// baked model constants, solver options, dynamic mask, and compiler version.
uint64_t compute_world_compilation_hash(
    const ModelData& m,
    const Options& opt,
    int32_t world,
    const BakeConfig& cfg = {}
);

/// Trace forward kinematics of articulation `art` into a compacted SSA tape.
///   Inputs:  q[nq]
///   Outputs: body_pos[3*nb], body_rot[4*nb], body_com[3*nb], origin[3]
TraceTape trace_articulation_fk(const ModelData& m, int32_t art);

/// Trace the full unconstrained dynamics preparation (FK -> ID -> RNEA+Drives -> CRBA ->
/// Equilibrated Cholesky -> Trisolve -> Predictor) of articulation `art` into a compacted SSA tape
/// with runtime `dt` traced as an explicit symbolic input slot.
///   Inputs:  q[nq], qd[nd], target_pos[nd], target_vel[nd], applied_tau[nd], gravity[3], dt[1]
///            [, optional dynamic parameter slots when `cfg.dynamic_mask != 0`]
///   Outputs: body_pos[3*nb], body_rot[4*nb], body_com[3*nb], H[nd*nd], L[nd*nd], tau[nd], v_hat[nd]
TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art, const BakeConfig& cfg);

/// Default overload using standard forward Cholesky (preserving existing `L` layout in `SteelRef`).
TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art);

/// Convenience overload forwarding to the runtime-`dt` overload (`dt_hint` is ignored).
TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art, float dt_hint);

/// Trace one complete world substep (prescale -> FK -> ID -> Tau -> CRBA -> Cholesky ->
/// Predictor -> Joint Limits/Drives/VelLimits PGS -> Integrate) for contact-free worlds.
///   Inputs:  q[nq], qd[nd], target_pos[nd], target_vel[nd], applied_tau[nd], gravity[3], dt[1]
///            [, optional dynamic slots when `cfg.dynamic_mask != 0`]
///   Outputs: q_next[nq], qd_next[nd]
TraceTape trace_world_full_step(
    const ModelData& m, const Options& opt, int32_t world = 0, const BakeConfig& cfg = {});

/// Trace one world's standalone dynamics stage (`body_pos`, `body_rot`, `L_nz`, `v_hat`).
TraceTape trace_world_dynamics(
    const ModelData& m, const Options& opt, int32_t world = 0, const BakeConfig& cfg = {});

/// Trace one world's full `SteelMetalSolver`-compatible dynamics stage outputting every buffer
/// required by downstream contact, row-building, PGS, and integration kernels.
SolverDynamicsTraceResult trace_world_solver_dynamics(
    const ModelData& m, const Options& opt, int32_t world = 0, const BakeConfig& cfg = {});

/// Trace one world's dynamics split into two register-friendly stages:
///   Stage 0: FK + ID + Tau + CRBA -> (body_pos, body_rot, H_nz, tau, qd_work)
///   Stage 1: ReverseTreeCholesky + Predictor -> (L_nz, v_hat)
StagedDynamicsPlan trace_world_staged_dynamics(
    const ModelData& m, const Options& opt, int32_t world = 0, const BakeConfig& cfg = {});

/// Convenience builder that traces both FK and runtime-`dt` free dynamics for articulation `art`.
BakedArticulationTape bake_articulation(
    const ModelData& m, const Options& opt, int32_t art);

/// Convenience overload forwarding to the runtime-`dt` overload (`dt_hint` is ignored).
BakedArticulationTape bake_articulation(
    const ModelData& m, const Options& opt, int32_t art, float dt_hint);

/// Wrap a `BakedArticulationTape` as an `ArticulationKernelSet` ready for immediate injection
/// into `SpecializationRegistry` and differential verification.
ArticulationKernelSet make_tape_backed_kernels(const BakedArticulationTape* baked);

}  // namespace steel_ref
