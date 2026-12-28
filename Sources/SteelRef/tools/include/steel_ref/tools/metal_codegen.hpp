// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/types.hpp"
#include "steel_ref/tools/trace_scalar.hpp"

#include <cstdint>
#include <string>

namespace steel_ref {

/// Trace world `world`'s complete unconstrained dynamics stage (FK -> ID -> Tau -> CRBA ->
/// Featherstone reverse L^T L equilibrated Cholesky -> Predictor -> body speeds) matching
/// `SteelMetalSolver`'s `steel_dynamics` buffer contract.
///
/// Inputs:
///   0: q[nq_w], 1: qd[nd_w], 2: target_pos[nd_w], 3: target_vel[nd_w],
///   4: applied_tau[nd_w], 5: gravity[3], 6: dt[1], 7: body_radius[nb_w]
/// Outputs:
///   0: body_q[8 * nb_w], 1: body_com[4 * nb_w], 2: art_origin[4 * na_w],
///   3: joint_s[6 * nd_w], 4: qd_work[nd_w], 5: v_hat[nd_w],
///   6: L_ltl[l_stride_w], 7: body_speed[nb_w]
TraceTape trace_world_metal_dynamics(
    const ModelData& m,
    const Options& opt,
    int32_t world
);

/// Trace world `world`'s complete unconstrained substep (fused prepare_step + integrate)
/// into a single straight-line SSA tape for 1-thread-per-world Metal rollout execution.
///
/// Inputs:
///   0: q[nq_w], 1: qd[nd_w], 2: target_pos[nd_w], 3: target_vel[nd_w],
///   4: applied_tau[nd_w], 5: gravity[3], 6: dt[1]
/// Outputs:
///   0: q_next[nq_w], 1: qd_next[nd_w]
TraceTape trace_world_metal_full_step(
    const ModelData& m,
    const Options& opt,
    int32_t world
);

/// Emit a standalone Metal compute kernel implementing `SteelMetalDynamicsEncoder`'s buffer ABI
/// from a tape produced by `trace_world_metal_dynamics`.
std::string emit_metal_dynamics_kernel(
    const TraceTape& tape,
    const std::string& kernel_name
);

/// Emit a standalone Metal compute kernel implementing `SteelMetalFullStepEncoder`'s buffer ABI
/// (multi-substep in-register loop, 1 thread per world) from a tape produced by
/// `trace_world_metal_full_step`.
std::string emit_metal_full_step_kernel(
    const TraceTape& tape,
    const std::string& kernel_name
);

}  // namespace steel_ref
