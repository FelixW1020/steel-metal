// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/tools/trace_scalar.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace steel_ref {

struct StagedDynamicsPlan;

enum class CodegenTarget : uint8_t {
    Cpp20 = 0,
    MetalSL = 1,
    Cuda = 2,
    /// Portable C++20 templated SIMD kernel. Emits default scalar (`float`/`double`) and
    /// `SteelSimdPack<T, N>` helper overloads guarded by `#ifndef STEEL_REF_SIMD_OPS_DEFINED`
    /// so callers may either compile out-of-the-box or supply custom NEON/AVX overloads.
    Cpp20Simd = 3,
};

struct CodegenOptions {
    std::string function_name = "baked_kernel";
    CodegenTarget target = CodegenTarget::Cpp20;
    bool single_precision = true;
    bool emit_extern_c = true;
    bool include_header = true;
    bool schedule_live_range = true;
    bool enable_sincos_fusion = true;
};

/// Structural scatter entry mapping one output in `L_nz` to `bL[art_l_offset + row * art_nd + col]`.
struct SolverLScatterEntry {
    int32_t art = 0;
    int32_t row = 0;
    int32_t col = 0;
    int32_t l_offset_in_world = 0;
};

/// Layout metadata for emitting a zero-copy drop-in Metal dynamics kernel compatible
/// with `SteelMetalSolver`'s live device buffers.
struct SolverDynamicsMetalLayout {
    int32_t coords_per_world = 0;
    int32_t dofs_per_world = 0;
    int32_t bodies_per_world = 0;
    int32_t arts_per_world = 0;
    int32_t l_floats_per_world = 0;
    bool schedule_live_range = true;
    bool enable_sincos_fusion = true;
    /// Per-`L_nz` entry flat offset within a world's slice of `bL`.
    std::vector<int32_t> lnz_world_offsets;
};

/// Emit standalone, branch-free, sparse-pruned source code (C++20, C++20 SIMD,
/// Metal Shading Language, or CUDA) from a traced SSA `TraceTape`.
std::string emit_kernel(const TraceTape& tape, const CodegenOptions& opts);

/// Emit complete batched Metal kernels (1 thread = 1 world) for a full-step tape:
///   - `<prefix>_substep_aos`, `<prefix>_frame_aos`
///   - `<prefix>_substep_soa`, `<prefix>_frame_soa`
///   - `<prefix>_solver_full_step` (compatible with `SteelMetalSolver`'s `bQ`/`bQd`/`bControls` layout)
std::string emit_metal_batched_world_step(
    const TraceTape& tape,
    const std::string& prefix,
    int32_t nq,
    int32_t nd,
    bool schedule_live_range = true,
    bool enable_sincos_fusion = true
);

/// Emit batched Metal kernels (1 thread = 1 world) for a standalone world dynamics tape:
///   - `<prefix>_dynamics_aos`, `<prefix>_dynamics_soa`
std::string emit_metal_batched_world_dynamics(
    const TraceTape& tape,
    const std::string& prefix,
    int32_t nq,
    int32_t nd,
    int32_t nb,
    int32_t lnz_count,
    bool schedule_live_range = true,
    bool enable_sincos_fusion = true
);

/// Emit a drop-in Metal compute kernel `<prefix>_solver_dynamics` writing directly
/// into `SteelMetalSolver`'s `bBodyQ`, `bBodyComWorld`, `bArtOrigin`, `bJointS`,
/// `bQdWork`, `bL`, `bVHat`, and `bBodySpeed` buffers (1 thread = 1 world).
std::string emit_metal_solver_dynamics_hook(
    const TraceTape& tape,
    const std::string& prefix,
    const SolverDynamicsMetalLayout& layout
);

/// Emit a 2-stage fissioned Metal dynamics module (`<prefix>_stage0` and `<prefix>_stage1`)
/// for high-DOF worlds exceeding single-kernel register budgets.
std::string emit_metal_staged_dynamics(
    const StagedDynamicsPlan& plan,
    const std::string& prefix,
    bool schedule_live_range = true,
    bool enable_sincos_fusion = true
);

}  // namespace steel_ref
