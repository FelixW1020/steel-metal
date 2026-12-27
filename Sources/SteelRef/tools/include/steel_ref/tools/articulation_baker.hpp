// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"
#include "steel_ref/tools/trace_scalar.hpp"

#include <cstdint>

namespace steel_ref {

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

/// Trace forward kinematics of articulation `art` into a compacted SSA tape.
///   Inputs:  q[nq]
///   Outputs: body_pos[3*nb], body_rot[4*nb], body_com[3*nb], origin[3]
TraceTape trace_articulation_fk(const ModelData& m, int32_t art);

/// Trace the full unconstrained dynamics preparation (FK -> ID -> RNEA+Drives -> CRBA ->
/// Equilibrated Cholesky -> Trisolve -> Predictor) of articulation `art` into a compacted SSA tape
/// with runtime `dt` traced as an explicit symbolic input slot.
///   Inputs:  q[nq], qd[nd], target_pos[nd], target_vel[nd], applied_tau[nd], gravity[3], dt[1]
///   Outputs: body_pos[3*nb], body_rot[4*nb], body_com[3*nb], H[nd*nd], L[nd*nd], tau[nd], v_hat[nd]
TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art);

/// Convenience overload forwarding to the runtime-`dt` overload (`dt_hint` is ignored and
/// never hardcoded into the tape).
TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art, float dt_hint);

/// Convenience builder that traces both FK and runtime-`dt` free dynamics for articulation `art`.
BakedArticulationTape bake_articulation(
    const ModelData& m, const Options& opt, int32_t art);

/// Convenience overload forwarding to the runtime-`dt` overload (`dt_hint` is ignored and
/// never hardcoded into the tape).
BakedArticulationTape bake_articulation(
    const ModelData& m, const Options& opt, int32_t art, float dt_hint);

/// Wrap a `BakedArticulationTape` as an `ArticulationKernelSet` ready for immediate injection
/// into `SpecializationRegistry` and differential verification.
/// Caller retains ownership of `baked` for the lifetime of the returned kernel set.
ArticulationKernelSet make_tape_backed_kernels(const BakedArticulationTape* baked);

}  // namespace steel_ref
