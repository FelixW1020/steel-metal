// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/tools/trace_scalar.hpp"

#include <cstdint>
#include <string>

namespace steel_ref {

enum class CodegenTarget : uint8_t {
    Cpp20 = 0,
    MetalSL = 1,
    Cuda = 2,
};

struct CodegenOptions {
    std::string function_name = "baked_kernel";
    CodegenTarget target = CodegenTarget::Cpp20;
    bool single_precision = true;
    bool emit_extern_c = true;
    bool include_header = true;
};

/// Emit standalone, branch-free, sparse-pruned source code (C++20, Metal Shading Language,
/// or CUDA) from a traced SSA `TraceTape`.
std::string emit_kernel(const TraceTape& tape, const CodegenOptions& opts);

}  // namespace steel_ref
