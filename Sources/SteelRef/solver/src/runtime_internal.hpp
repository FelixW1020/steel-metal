// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/types.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace steel_ref::detail {

inline uint64_t steady_now_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

inline uint32_t float_to_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_to_float(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline int32_t joint_of_body(const ModelData& m, int32_t body) noexcept {
    if (body < 0 || body >= m.body_count) return -1;
    if (body < m.joint_count &&
        static_cast<size_t>(body) < m.joint_child.size() &&
        m.joint_child[static_cast<size_t>(body)] == body) {
        return body;
    }
    for (int32_t j = 0; j < m.joint_count; ++j) {
        if (m.joint_child[static_cast<size_t>(j)] == body) return j;
    }
    return -1;
}

inline int32_t art_of_body(const ModelData& m, int32_t body) noexcept {
    const int32_t j = joint_of_body(m, body);
    if (j < 0 || static_cast<size_t>(j) >= m.joint_art.size()) return -1;
    return m.joint_art[static_cast<size_t>(j)];
}

inline void world_art_range(const ModelData& m, int32_t world, int32_t& out_a0, int32_t& out_a1) noexcept {
    if (world >= 0 && static_cast<size_t>(world + 1) < m.world_art_start.size()) {
        out_a0 = m.world_art_start[static_cast<size_t>(world)];
        out_a1 = m.world_art_start[static_cast<size_t>(world + 1)];
        return;
    }
    out_a0 = 0;
    out_a1 = m.articulation_count;
}

inline void world_body_range(const ModelData& m, int32_t world, int32_t& out_b0, int32_t& out_b1) noexcept {
    if (world >= 0 && static_cast<size_t>(world + 1) < m.world_body_start.size()) {
        out_b0 = m.world_body_start[static_cast<size_t>(world)];
        out_b1 = m.world_body_start[static_cast<size_t>(world + 1)];
        return;
    }
    out_b0 = 0;
    out_b1 = m.body_count;
}

inline void world_joint_range(const ModelData& m, int32_t world, int32_t& out_j0, int32_t& out_j1) noexcept {
    if (world >= 0 && static_cast<size_t>(world + 1) < m.world_joint_start.size()) {
        out_j0 = m.world_joint_start[static_cast<size_t>(world)];
        out_j1 = m.world_joint_start[static_cast<size_t>(world + 1)];
        return;
    }
    out_j0 = 0;
    out_j1 = m.joint_count;
}

inline void world_coord_range(const ModelData& m, int32_t world, int32_t& out_c0, int32_t& out_c1) noexcept {
    if (world >= 0 && static_cast<size_t>(world + 1) < m.world_coord_start.size()) {
        out_c0 = m.world_coord_start[static_cast<size_t>(world)];
        out_c1 = m.world_coord_start[static_cast<size_t>(world + 1)];
        return;
    }
    out_c0 = 0;
    out_c1 = m.coord_count;
}

inline void world_dof_range(const ModelData& m, int32_t world, int32_t& out_d0, int32_t& out_d1) noexcept {
    if (world >= 0 && static_cast<size_t>(world + 1) < m.world_dof_start.size()) {
        out_d0 = m.world_dof_start[static_cast<size_t>(world)];
        out_d1 = m.world_dof_start[static_cast<size_t>(world + 1)];
        return;
    }
    int32_t a0 = 0, a1 = 0;
    world_art_range(m, world, a0, a1);
    if (a0 >= a1) {
        out_d0 = 0;
        out_d1 = 0;
        return;
    }
    out_d0 = m.art_dof_start[static_cast<size_t>(a0)];
    out_d1 = m.art_dof_start[static_cast<size_t>(a1 - 1)] + m.art_dof_count[static_cast<size_t>(a1 - 1)];
}

inline void world_closure_range(const ModelData& m, int32_t world, int32_t& out_c0, int32_t& out_c1) noexcept {
    if (world >= 0 && static_cast<size_t>(world + 1) < m.closure_world_start.size()) {
        out_c0 = m.closure_world_start[static_cast<size_t>(world)];
        out_c1 = m.closure_world_start[static_cast<size_t>(world + 1)];
        return;
    }
    out_c0 = 0;
    out_c1 = static_cast<int32_t>(m.closure_body_a.size());
}

inline int32_t pair_world(const ModelData& m, int32_t a, int32_t b) noexcept {
    const int32_t body = a >= 0 ? a : b;
    if (body < 0 || static_cast<size_t>(body) >= m.body_world.size()) return 0;
    return m.body_world[static_cast<size_t>(body)];
}

inline bool is_vec3_finite(const Vec3f& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool is_quat_unit(const Quatf& q, float tol = 1.0e-4f) noexcept {
    if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w)) {
        return false;
    }
    const float n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    return std::fabs(n2 - 1.0f) < tol;
}

inline bool is_vec3_nonzero(const Vec3f& v) noexcept {
    return v.x != 0.0f || v.y != 0.0f || v.z != 0.0f;
}

}  // namespace steel_ref::detail
