// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/tools/articulation_baker.hpp"

#include "steel_ref/dynamics/dynamics_kernels.hpp"
#include "steel_ref/dynamics/kinematics.hpp"
#include "steel_ref/math/algebra.hpp"
#include "steel_ref/math/spatial.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace steel_ref {

namespace {

void compute_art_body_span(
    const ModelData& m, int32_t art,
    int32_t& out_body_offset, int32_t& out_body_span
) {
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    if (j_start >= j_end) {
        out_body_offset = 0;
        out_body_span = 0;
        return;
    }
    int32_t min_b = m.joint_child[static_cast<size_t>(j_start)];
    int32_t max_b = min_b;
    for (int32_t j = j_start; j < j_end; ++j) {
        const int32_t c = m.joint_child[static_cast<size_t>(j)];
        if (c < min_b) min_b = c;
        if (c > max_b) max_b = c;
        const int32_t p = m.joint_parent[static_cast<size_t>(j)];
        if (p >= 0) {
            if (p < min_b) min_b = p;
            if (p > max_b) max_b = p;
        }
    }
    out_body_offset = min_b;
    out_body_span = max_b - min_b + 1;
}

void tape_backed_fk_fn(const ModelData& m, const float* q, int32_t art, Workspace& ws, void* ctx) {
    const auto* baked = static_cast<const BakedArticulationTape*>(ctx);
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    if (nb <= 0) return;

    const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
    const int32_t q_end = m.joint_q_start[static_cast<size_t>(j_end)];
    const int32_t nq = q_end - q_start;

    const float dummy_in = 0.0f;
    std::vector<float> zero_coords;
    const float* q_ptr = &dummy_in;
    if (nq > 0) {
        if (q != nullptr) {
            q_ptr = q + q_start;
        } else {
            zero_coords.assign(static_cast<size_t>(nq), 0.0f);
            q_ptr = zero_coords.data();
        }
    }
    const float* ins[1] = {q_ptr};

    std::vector<float> body_pos(static_cast<size_t>(3 * nb), 0.0f);
    std::vector<float> body_rot(static_cast<size_t>(4 * nb), 0.0f);
    std::vector<float> body_com(static_cast<size_t>(3 * nb), 0.0f);
    float origin[3] = {0.0f, 0.0f, 0.0f};
    float* outs[4] = {body_pos.data(), body_rot.data(), body_com.data(), origin};

    baked->fk_tape.evaluate(ins, outs);

    for (int32_t lj = 0; lj < nb; ++lj) {
        const int32_t child = m.joint_child[static_cast<size_t>(j_start + lj)];
        ws.body_q[static_cast<size_t>(child)] = Transformf(
            Vec3f(body_pos[static_cast<size_t>(3 * lj + 0)],
                  body_pos[static_cast<size_t>(3 * lj + 1)],
                  body_pos[static_cast<size_t>(3 * lj + 2)]),
            Quatf(body_rot[static_cast<size_t>(4 * lj + 0)],
                  body_rot[static_cast<size_t>(4 * lj + 1)],
                  body_rot[static_cast<size_t>(4 * lj + 2)],
                  body_rot[static_cast<size_t>(4 * lj + 3)]));
        ws.body_com_world[static_cast<size_t>(child)] = Vec3f(
            body_com[static_cast<size_t>(3 * lj + 0)],
            body_com[static_cast<size_t>(3 * lj + 1)],
            body_com[static_cast<size_t>(3 * lj + 2)]);
    }
    ws.art_origin[static_cast<size_t>(art)] = Vec3f(origin[0], origin[1], origin[2]);
}

void tape_backed_fused_prepare_fn(
    const ModelData& m, const Options& /*opt*/, const StateView& s, float dt,
    int32_t art, Workspace& ws, void* ctx
) {
    const auto* baked = static_cast<const BakedArticulationTape*>(ctx);
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    if (nb <= 0) return;

    const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
    const int32_t q_end = m.joint_q_start[static_cast<size_t>(j_end)];
    const int32_t nq = q_end - q_start;
    const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];

    const float dummy_in = 0.0f;
    float dummy_out = 0.0f;
    std::vector<float> zero_coords;
    std::vector<float> zero_dofs;

    const float* q_ptr = &dummy_in;
    if (nq > 0) {
        if (s.q != nullptr) {
            q_ptr = s.q + q_start;
        } else {
            zero_coords.assign(static_cast<size_t>(nq), 0.0f);
            q_ptr = zero_coords.data();
        }
    }

    auto safe_dof_ptr = [&](const float* ptr) -> const float* {
        if (nd <= 0) return &dummy_in;
        if (ptr != nullptr) return ptr + dof_start;
        if (zero_dofs.empty()) zero_dofs.assign(static_cast<size_t>(nd), 0.0f);
        return zero_dofs.data();
    };

    const float* qd_src = (nd > 0 && ws.qd_work.size() >= static_cast<size_t>(dof_start + nd))
        ? (ws.qd_work.data() + dof_start)
        : safe_dof_ptr(s.qd);
    const Vec3f g = ws.gravity_for_art(art);
    float grav[3] = {g.x, g.y, g.z};
    float dt_in[1] = {dt};

    const float* ins[7] = {
        q_ptr,
        qd_src,
        safe_dof_ptr(s.target_pos),
        safe_dof_ptr(s.target_vel),
        safe_dof_ptr(s.applied_tau),
        grav,
        dt_in,
    };

    std::vector<float> body_pos(static_cast<size_t>(3 * nb), 0.0f);
    std::vector<float> body_rot(static_cast<size_t>(4 * nb), 0.0f);
    std::vector<float> body_com(static_cast<size_t>(3 * nb), 0.0f);

    float* outs[7] = {
        body_pos.data(),
        body_rot.data(),
        body_com.data(),
        nd > 0 ? ws.H_ptr(art) : &dummy_out,
        nd > 0 ? ws.L_ptr(art) : &dummy_out,
        nd > 0 ? (ws.tau.data() + dof_start) : &dummy_out,
        nd > 0 ? (ws.v_hat.data() + dof_start) : &dummy_out,
    };

    baked->dynamics_tape.evaluate(ins, outs);

    for (int32_t lj = 0; lj < nb; ++lj) {
        const int32_t child = m.joint_child[static_cast<size_t>(j_start + lj)];
        ws.body_q[static_cast<size_t>(child)] = Transformf(
            Vec3f(body_pos[static_cast<size_t>(3 * lj + 0)],
                  body_pos[static_cast<size_t>(3 * lj + 1)],
                  body_pos[static_cast<size_t>(3 * lj + 2)]),
            Quatf(body_rot[static_cast<size_t>(4 * lj + 0)],
                  body_rot[static_cast<size_t>(4 * lj + 1)],
                  body_rot[static_cast<size_t>(4 * lj + 2)],
                  body_rot[static_cast<size_t>(4 * lj + 3)]));
        ws.body_com_world[static_cast<size_t>(child)] = Vec3f(
            body_com[static_cast<size_t>(3 * lj + 0)],
            body_com[static_cast<size_t>(3 * lj + 1)],
            body_com[static_cast<size_t>(3 * lj + 2)]);
    }
    const int32_t root_child = m.joint_child[static_cast<size_t>(j_start)];
    ws.art_origin[static_cast<size_t>(art)] = ws.body_com_world[static_cast<size_t>(root_child)];

    // Refresh factor_scale from H diagonal so workspace matches equilibrated_cholesky output.
    if (nd > 0 && ws.factor_scale.size() >= static_cast<size_t>(nd)) {
        const float* H_art = ws.H_ptr(art);
        for (int32_t j = 0; j < nd; ++j) {
            ws.factor_scale[static_cast<size_t>(j)] =
                std::sqrt(std::max(H_art[j * nd + j], 1.0e-30f));
        }
    }

    // Populate joint_s, body_v, body_a, body_bias, and body_is using the runtime dt so
    // downstream contact, closure, joint-friction-load, and integration stages see full state.
    const float* qd_full = !ws.qd_work.empty() ? ws.qd_work.data() : s.qd;
    if ((m.coord_count == 0 || s.q != nullptr) && (m.dof_count == 0 || qd_full != nullptr)) {
        inverse_dynamics_art<float>(
            m, art, s.q, qd_full, s.body_wrenches,
            g, dt,
            ws.body_q.data(), ws.body_com_world.data(), ws.art_origin[static_cast<size_t>(art)],
            ws.joint_s.data(), ws.body_v.data(), ws.body_a.data(),
            ws.body_bias.data(), ws.body_is.data(),
            false, nullptr);
    }

    for (int32_t d = 0; d < nd; ++d) {
        ws.v_out[static_cast<size_t>(dof_start + d)] = ws.v_hat[static_cast<size_t>(dof_start + d)];
        ws.v_snap[static_cast<size_t>(dof_start + d)] = ws.v_hat[static_cast<size_t>(dof_start + d)];
    }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// Articulation Baker (symbolic tracing of Steel dynamics into sparse SSA tapes)
// ════════════════════════════════════════════════════════════════════════════

TraceTape trace_articulation_fk(const ModelData& m, int32_t art) {
    if (art < 0 || art >= m.articulation_count) {
        return TraceTape{};
    }
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
    const int32_t q_end = m.joint_q_start[static_cast<size_t>(j_end)];
    const int32_t nq = q_end - q_start;

    int32_t body_offset = 0;
    int32_t body_span = 0;
    compute_art_body_span(m, art, body_offset, body_span);

    TraceTape tape;
    TraceTape::Scope scope(tape);

    const uint32_t slot_q = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t out_pos = tape.add_output_slot("body_pos", static_cast<uint32_t>(3 * nb));
    const uint32_t out_rot = tape.add_output_slot("body_rot", static_cast<uint32_t>(4 * nb));
    const uint32_t out_com = tape.add_output_slot("body_com", static_cast<uint32_t>(3 * nb));
    const uint32_t out_origin = tape.add_output_slot("origin", 3u);

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    for (int32_t i = 0; i < nq; ++i) {
        q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    }

    std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(body_span));
    std::vector<Vec3<TraceScalar>> body_com(static_cast<size_t>(body_span));

    const Vec3<TraceScalar> origin = (nb > 0)
        ? forward_kinematics_art<TraceScalar>(
              m, art, q.data(), body_q.data(), body_com.data(), q_start, body_offset)
        : Vec3<TraceScalar>::zero();

    for (int32_t lj = 0; lj < nb; ++lj) {
        const int32_t ci = m.joint_child[static_cast<size_t>(j_start + lj)] - body_offset;
        const auto& bq = body_q[static_cast<size_t>(ci)];
        const auto& bc = body_com[static_cast<size_t>(ci)];
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 0), bq.pos.x.id);
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 1), bq.pos.y.id);
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 2), bq.pos.z.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 0), bq.rot.x.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 1), bq.rot.y.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 2), bq.rot.z.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 3), bq.rot.w.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 0), bc.x.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 1), bc.y.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 2), bc.z.id);
    }
    tape.record_output(out_origin, 0u, origin.x.id);
    tape.record_output(out_origin, 1u, origin.y.id);
    tape.record_output(out_origin, 2u, origin.z.id);

    tape.compact_dce();
    return tape;
}

TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art
) {
    if (art < 0 || art >= m.articulation_count) {
        return TraceTape{};
    }
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
    const int32_t q_end = m.joint_q_start[static_cast<size_t>(j_end)];
    const int32_t nq = q_end - q_start;
    const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];

    int32_t body_offset = 0;
    int32_t body_span = 0;
    compute_art_body_span(m, art, body_offset, body_span);

    TraceTape tape;
    TraceTape::Scope scope(tape);

    const uint32_t slot_q = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t slot_qd = tape.add_input_slot("qd", static_cast<uint32_t>(nd));
    const uint32_t slot_tpos = tape.add_input_slot("target_pos", static_cast<uint32_t>(nd));
    const uint32_t slot_tvel = tape.add_input_slot("target_vel", static_cast<uint32_t>(nd));
    const uint32_t slot_atau = tape.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
    const uint32_t slot_grav = tape.add_input_slot("gravity", 3u);
    const uint32_t slot_dt = tape.add_input_slot("dt", 1u);

    const uint32_t out_pos = tape.add_output_slot("body_pos", static_cast<uint32_t>(3 * nb));
    const uint32_t out_rot = tape.add_output_slot("body_rot", static_cast<uint32_t>(4 * nb));
    const uint32_t out_com = tape.add_output_slot("body_com", static_cast<uint32_t>(3 * nb));
    const uint32_t out_H = tape.add_output_slot("H", static_cast<uint32_t>(nd * nd));
    const uint32_t out_L = tape.add_output_slot("L", static_cast<uint32_t>(nd * nd));
    const uint32_t out_tau = tape.add_output_slot("tau", static_cast<uint32_t>(nd));
    const uint32_t out_vhat = tape.add_output_slot("v_hat", static_cast<uint32_t>(nd));

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    for (int32_t i = 0; i < nq; ++i) {
        q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    }
    std::vector<TraceScalar> qd(static_cast<size_t>(nd));
    std::vector<TraceScalar> tpos(static_cast<size_t>(nd));
    std::vector<TraceScalar> tvel(static_cast<size_t>(nd));
    std::vector<TraceScalar> atau(static_cast<size_t>(nd));
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)] = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
        tpos[static_cast<size_t>(i)] = TraceScalar::input(slot_tpos, static_cast<uint32_t>(i));
        tvel[static_cast<size_t>(i)] = TraceScalar::input(slot_tvel, static_cast<uint32_t>(i));
        atau[static_cast<size_t>(i)] = TraceScalar::input(slot_atau, static_cast<uint32_t>(i));
    }
    const Vec3<TraceScalar> gravity(
        TraceScalar::input(slot_grav, 0u),
        TraceScalar::input(slot_grav, 1u),
        TraceScalar::input(slot_grav, 2u));
    const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);

    std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(body_span));
    std::vector<Vec3<TraceScalar>> body_com(static_cast<size_t>(body_span));
    std::vector<SpatialVec<TraceScalar>> joint_s(static_cast<size_t>(nd));
    std::vector<SpatialVec<TraceScalar>> body_v(static_cast<size_t>(body_span));
    std::vector<SpatialVec<TraceScalar>> body_a(static_cast<size_t>(body_span));
    std::vector<SpatialVec<TraceScalar>> body_bias(static_cast<size_t>(body_span));
    std::vector<CompositeInertia<TraceScalar>> body_is(static_cast<size_t>(body_span));
    std::vector<CompositeInertia<TraceScalar>> body_ic(static_cast<size_t>(body_span));
    std::vector<SpatialVec<TraceScalar>> body_ft(static_cast<size_t>(body_span));
    std::vector<TraceScalar> tau(static_cast<size_t>(nd));
    std::vector<TraceScalar> drive_k(static_cast<size_t>(nd));
    std::vector<TraceScalar> v_hat(static_cast<size_t>(nd));
    std::vector<TraceScalar> H(static_cast<size_t>(nd * nd));
    std::vector<TraceScalar> L(static_cast<size_t>(nd * nd));
    std::vector<TraceScalar> scale(static_cast<size_t>(nd));
    std::vector<TraceScalar> cable_blocks(m.has_cable_joints ? static_cast<size_t>(nb * 36) : 0u);

    if (nb > 0) {
        const Vec3<TraceScalar> origin = forward_kinematics_art<TraceScalar>(
            m, art, q.data(), body_q.data(), body_com.data(), q_start, body_offset);

        inverse_dynamics_art<TraceScalar>(
            m, art, q.data(), qd.data(), nullptr, gravity, dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_v.data(), body_a.data(), body_bias.data(), body_is.data(),
            false, nullptr, q_start, dof_start, body_offset);

        compute_tau_art<TraceScalar>(
            m, opt, art, q.data(), qd.data(), tpos.data(), tvel.data(), atau.data(), dt_s,
            body_q.data(), body_com.data(), origin,
            joint_s.data(), body_bias.data(), body_ft.data(), tau.data(), drive_k.data(),
            m.has_cable_joints ? cable_blocks.data() : nullptr,
            nullptr, nullptr, nullptr,
            q_start, dof_start, body_offset, j_start);

        mass_matrix_art<TraceScalar>(
            m, art, joint_s.data(), body_is.data(), drive_k.data(),
            body_ic.data(), H.data(),
            m.has_cable_joints ? cable_blocks.data() : nullptr,
            dof_start, body_offset, j_start);

        if (nd > 0) {
            equilibrated_cholesky<TraceScalar>(
                H.data(), L.data(), scale.data(), nd,
                ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load)));
        }

        predictor_art<TraceScalar>(
            m, art, L.data(), body_q.data(), qd.data(), tau.data(), v_hat.data(), dt_s,
            dof_start, body_offset);
    }

    for (int32_t lj = 0; lj < nb; ++lj) {
        const int32_t ci = m.joint_child[static_cast<size_t>(j_start + lj)] - body_offset;
        const auto& bq = body_q[static_cast<size_t>(ci)];
        const auto& bc = body_com[static_cast<size_t>(ci)];
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 0), bq.pos.x.id);
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 1), bq.pos.y.id);
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 2), bq.pos.z.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 0), bq.rot.x.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 1), bq.rot.y.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 2), bq.rot.z.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 3), bq.rot.w.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 0), bc.x.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 1), bc.y.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 2), bc.z.id);
    }
    for (int32_t i = 0; i < nd * nd; ++i) {
        tape.record_output(out_H, static_cast<uint32_t>(i), H[static_cast<size_t>(i)].id);
        tape.record_output(out_L, static_cast<uint32_t>(i), L[static_cast<size_t>(i)].id);
    }
    for (int32_t i = 0; i < nd; ++i) {
        tape.record_output(out_tau, static_cast<uint32_t>(i), tau[static_cast<size_t>(i)].id);
        tape.record_output(out_vhat, static_cast<uint32_t>(i), v_hat[static_cast<size_t>(i)].id);
    }

    tape.compact_dce();
    return tape;
}

TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art, float /*dt_hint*/
) {
    return trace_articulation_free_dynamics(m, opt, art);
}

BakedArticulationTape bake_articulation(
    const ModelData& m, const Options& opt, int32_t art
) {
    BakedArticulationTape baked;
    if (art < 0 || art >= m.articulation_count) {
        return baked;
    }
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    baked.morphology_hash = m.compute_morphology_hash(art);
    baked.options_hash = opt.compute_dynamics_options_hash();
    baked.art_dof_count = m.art_dof_count[static_cast<size_t>(art)];
    baked.art_coord_count = m.joint_q_start[static_cast<size_t>(j_end)] -
                            m.joint_q_start[static_cast<size_t>(j_start)];
    baked.art_joint_count = j_end - j_start;
    baked.fk_tape = trace_articulation_fk(m, art);
    baked.dynamics_tape = trace_articulation_free_dynamics(m, opt, art);
    return baked;
}

BakedArticulationTape bake_articulation(
    const ModelData& m, const Options& opt, int32_t art, float /*dt_hint*/
) {
    return bake_articulation(m, opt, art);
}

ArticulationKernelSet make_tape_backed_kernels(const BakedArticulationTape* baked) {
    ArticulationKernelSet ks;
    if (baked == nullptr) return ks;
    ks.user_ctx = const_cast<BakedArticulationTape*>(baked);
    ks.expected_morphology_hash = baked->morphology_hash;
    ks.expected_options_hash = baked->options_hash;
    if (!baked->fk_tape.outputs().empty()) {
        ks.fk = &tape_backed_fk_fn;
    }
    if (!baked->dynamics_tape.outputs().empty()) {
        ks.fused_prepare = &tape_backed_fused_prepare_fn;
    }
    return ks;
}

}  // namespace steel_ref
