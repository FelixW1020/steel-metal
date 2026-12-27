// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import SteelRefBase
import SteelRefSolver
import SteelRefTools
import simd

// ── POD Marshaling Helpers ──────────────────────────────────────────────────

@inline(__always)
func toCRef(_ v: F3) -> steel_ref_vec3 {
    steel_ref_vec3(x: v.x, y: v.y, z: v.z)
}

@inline(__always)
func fromCRef(_ v: steel_ref_vec3) -> F3 {
    F3(v.x, v.y, v.z)
}

@inline(__always)
func toCRef(_ v: SIMD2<Float>) -> steel_ref_vec2 {
    steel_ref_vec2(x: v.x, y: v.y)
}

@inline(__always)
func fromCRef(_ v: steel_ref_vec2) -> SIMD2<Float> {
    SIMD2<Float>(v.x, v.y)
}

@inline(__always)
func toCRef(_ q: Quat) -> steel_ref_quat {
    steel_ref_quat(x: q.imag.x, y: q.imag.y, z: q.imag.z, w: q.real)
}

@inline(__always)
func fromCRef(_ q: steel_ref_quat) -> Quat {
    Quat(ix: q.x, iy: q.y, iz: q.z, r: q.w)
}

@inline(__always)
func toCRef(_ t: Transform) -> steel_ref_transform {
    steel_ref_transform(pos: toCRef(t.position), rot: toCRef(t.rotation))
}

@inline(__always)
func fromCRef(_ t: steel_ref_transform) -> Transform {
    Transform(position: fromCRef(t.pos), rotation: fromCRef(t.rot))
}

@inline(__always)
func shapeToCRef(_ shape: SteelShape) -> (Int32, steel_ref_vec3) {
    switch shape {
    case .none:
        return (Int32(STEEL_REF_SHAPE_NONE.rawValue), steel_ref_vec3(x: 0, y: 0, z: 0))
    case .sphere(let radius):
        return (Int32(STEEL_REF_SHAPE_SPHERE.rawValue), steel_ref_vec3(x: radius, y: 0, z: 0))
    case .box(let half):
        return (Int32(STEEL_REF_SHAPE_BOX.rawValue), toCRef(half))
    case .capsule(let radius, let halfLength):
        return (Int32(STEEL_REF_SHAPE_CAPSULE.rawValue), steel_ref_vec3(x: radius, y: halfLength, z: 0))
    }
}

@inline(__always)
func frictionModelToCRef(_ model: SteelFrictionModel) -> Int32 {
    switch model {
    case .patch: return Int32(STEEL_REF_FRICTION_PATCH.rawValue)
    case .point: return Int32(STEEL_REF_FRICTION_POINT.rawValue)
    case .bisection: return Int32(STEEL_REF_FRICTION_BISECTION.rawValue)
    case .bisectionDeSaxce: return Int32(STEEL_REF_FRICTION_BISECTION_DESAXCE.rawValue)
    case .coulombNewton: return Int32(STEEL_REF_FRICTION_COULOMB_NEWTON.rawValue)
    }
}

@inline(__always)
func impactModelToCRef(_ model: SteelImpactModel) -> Int32 {
    switch model {
    case .analyticTargets: return Int32(STEEL_REF_IMPACT_ANALYTIC_TARGETS.rawValue)
    case .steelBias: return Int32(STEEL_REF_IMPACT_STEEL_BIAS.rawValue)
    }
}

@inline(__always)
func reductionPolicyToCRef(_ policy: SteelContactReductionPolicy) -> Int32 {
    switch policy {
    case .allWitnesses: return Int32(STEEL_REF_REDUCTION_ALL_WITNESSES.rawValue)
    case .supportPolygon: return Int32(STEEL_REF_REDUCTION_SUPPORT_POLYGON.rawValue)
    case .spatialExtremes: return Int32(STEEL_REF_REDUCTION_SPATIAL_EXTREMES.rawValue)
    }
}

@inline(__always)
func contactStorageToCRef(_ storage: SteelContactStorage) -> Int32 {
    switch storage {
    case .compatible: return Int32(STEEL_REF_STORAGE_COMPATIBLE.rawValue)
    case .externalOnly: return Int32(STEEL_REF_STORAGE_EXTERNAL_ONLY.rawValue)
    }
}

@inline(__always)
func contactResponseToCRef(_ response: SteelArticulatedContactResponse) -> Int32 {
    switch response {
    case .immediate: return Int32(STEEL_REF_RESPONSE_IMMEDIATE.rawValue)
    case .propagation: return Int32(STEEL_REF_RESPONSE_PROPAGATION.rawValue)
    }
}

@inline(__always)
func codegenTargetToCRef(_ target: SteelCodegenTarget) -> Int32 {
    switch target {
    case .cpp20: return Int32(STEEL_REF_CODEGEN_CPP20.rawValue)
    case .metalSL: return Int32(STEEL_REF_CODEGEN_METAL_SL.rawValue)
    case .cuda: return Int32(STEEL_REF_CODEGEN_CUDA.rawValue)
    }
}

func steelRefErrorMessage(_ err: steel_ref_error) -> String {
    var msg = err.message
    return withUnsafeBytes(of: &msg) { raw in
        let len = raw.firstIndex(of: 0) ?? raw.count
        return String(decoding: raw.prefix(len), as: UTF8.self)
    }
}

// ── Options / Capacity / Model Marshaling ───────────────────────────────────

func makeSteelRefOptions(from options: SteelOptions) -> steel_ref_options {
    var out = steel_ref_options()
    steel_ref_options_init(&out)

    out.iterations = Int32(options.iterations)
    out.velocity_iterations = Int32(options.velocityIterations)
    out.nesterov_momentum = options.nesterovMomentum
    out.pinch_blocks = options.pinchBlocks
    out.impact_completion_iterations = options.impactCompletionIterations.map(Int32.init) ?? -1

    out.sleep_enabled = options.sleepEnabled
    out.sleep_requires_physical_support = options.sleepRequiresPhysicalSupport
    out.sleep_linear_speed = options.sleepLinearSpeed
    out.sleep_angular_speed = options.sleepAngularSpeed
    out.sleep_motion_threshold = options.sleepMotionThreshold
    out.sleep_steps = Int32(options.sleepSteps)
    out.sleep_quiet_time = options.sleepQuietTime ?? -1.0

    out.beta = options.beta
    out.cfm = options.cfm
    out.omega = options.omega
    out.angular_damping = options.angularDamping
    out.restitution_velocity_threshold = options.restitutionVelocityThreshold
    out.max_depenetration_velocity = options.maxDepenetrationVelocity
    out.fuse_joint_velocity_limits = options.fuseJointVelocityLimits

    out.closure_compliance = options.closureCompliance
    out.closure_compliance_soft = options.closureComplianceSoft
    out.closure_singular_diag = options.closureSingularDiag
    out.closure_extra_iterations = Int32(options.closureExtraIterations)
    out.closure_warmstart = options.closureWarmStart
    out.closure_max_recovery_velocity = options.closureMaxRecoveryVelocity
    out.closure_eigenbasis = options.closureEigenbasis
    out.closure_direct_solve = options.closureDirectSolve
    out.closure_direct_eps = options.closureDirectEps
    out.closure_direct_refinements = Int32(options.closureDirectRefinements)
    out.closure_direct_response_refinements = Int32(options.closureDirectResponseRefinements)
    out.closure_direct_pivot_shift = options.closureDirectPivotShift
    out.closure_direct_pivot_floor = options.closureDirectPivotFloor ?? -1.0

    out.propagation_interval = Int32(min(options.propagationInterval, Int(Int32.max)))
    out.mass_matrix_interval = Int32(options.massMatrixInterval)
    out.prepare_interval = Int32(options.prepareInterval)

    out.contact_margin = options.contactMargin
    out.contact_gap_gate = options.contactGapGate
    out.contact_speculative_scale = options.contactSpeculativeScale
    out.contact_hertz = options.contactHertz ?? -1.0
    out.contact_damping_ratio = options.contactDampingRatio
    out.contact_surface_normal_velocity = options.contactSurfaceNormalVelocity
    out.scale_saturated_drives = options.scaleSaturatedDrives
    out.convergence_epsilon = options.convergenceEpsilon
    out.contact_compliance = options.contactCompliance
    out.velocity_limit_activation_fraction = options.velocityLimitActivationFraction
    out.mass_matrix_relative_load = options.massMatrixRelativeLoad
    out.impact_model = impactModelToCRef(options.impactModel)
    out.joint_limit_activation_gap = options.jointLimitActivationGap
    out.joint_limit_activation_speed_scale = options.jointLimitActivationSpeedScale
    out.contact_warmstart = options.contactWarmStart
    out.contact_warmstart_decay = options.contactWarmStartDecay
    out.contact_reduction_policy = reductionPolicyToCRef(options.contactReductionPolicy)
    out.contact_reduction_cell_size = options.contactReductionCellSize
    out.speculative_contact_gap_max = options.speculativeContactGapMax ?? -1.0
    out.friction_model = frictionModelToCRef(options.frictionModel)
    out.observables = options.observables.rawValue
    out.friction_combine = options.frictionCombine.rawValue
    out.restitution_combine = options.restitutionCombine.rawValue

    if let fam = options.constraintFamilies {
        out.has_constraint_families = true
        out.constraint_families = steel_ref_constraint_family_limits(
            articulation: Int32(fam.articulation),
            free_body: Int32(fam.freeBody),
            propagation: Int32(fam.propagation ?? 0))
    } else {
        out.has_constraint_families = false
    }
    return out
}

func makeSteelRefCapacity(from capacity: SteelCapacity) -> steel_ref_capacity {
    var out = steel_ref_capacity()
    steel_ref_capacity_init(&out)
    out.max_rows_per_world = Int32(capacity.maxRowsPerWorld)
    out.max_contact_pairs_per_world = Int32(capacity.maxContactPairsPerWorld)
    if let fam = capacity.constraintFamilies {
        out.has_constraint_families = true
        out.families = steel_ref_constraint_family_limits(
            articulation: Int32(fam.articulation),
            free_body: Int32(fam.freeBody),
            propagation: Int32(fam.propagation ?? 0))
    } else {
        out.has_constraint_families = false
    }
    return out
}

func makeSteelRefModel(from model: SteelModel) -> OpaquePointer {
    guard let ref = steel_ref_model_create() else {
        fatalError("steel_ref_model_create returned null")
    }

    let wArt = model.worldArticulationStart.count == model.worldCount + 1 ? model.worldArticulationStart : []
    let wBody = model.worldBodyStart.count == model.worldCount + 1 ? model.worldBodyStart : []
    let wJoint = model.worldJointStart.count == model.worldCount + 1 ? model.worldJointStart : []
    let wCoord = model.worldCoordStart.count == model.worldCount + 1 ? model.worldCoordStart : []
    let wDof = model.worldDofStart.count == model.worldCount + 1 ? model.worldDofStart : []

    wArt.withUnsafeBufferPointer { pWArt in
        wBody.withUnsafeBufferPointer { pWBody in
            wJoint.withUnsafeBufferPointer { pWJoint in
                wCoord.withUnsafeBufferPointer { pWCoord in
                    wDof.withUnsafeBufferPointer { pWDof in
                        model.articulationJointStart.withUnsafeBufferPointer { pAJ in
                            model.articulationDofStart.withUnsafeBufferPointer { pAD in
                                model.articulationWorld.withUnsafeBufferPointer { pAW in
                                    model.articulationDofCount.withUnsafeBufferPointer { pADC in
                                        model.articulationRootIsFree.withUnsafeBufferPointer { pARF in
                                            model.jointQStart.withUnsafeBufferPointer { pJQ in
                                                model.jointQdStart.withUnsafeBufferPointer { pJQd in
                                                    _ = steel_ref_model_set_counts_and_csr(
                                                        ref,
                                                        Int32(model.worldCount),
                                                        Int32(model.articulationCount),
                                                        Int32(model.bodyCount),
                                                        Int32(model.jointCount),
                                                        Int32(model.coordCount),
                                                        Int32(model.dofCount),
                                                        model.isUniformWorldLayout,
                                                        wArt.isEmpty ? nil : pWArt.baseAddress,
                                                        wBody.isEmpty ? nil : pWBody.baseAddress,
                                                        wJoint.isEmpty ? nil : pWJoint.baseAddress,
                                                        wCoord.isEmpty ? nil : pWCoord.baseAddress,
                                                        wDof.isEmpty ? nil : pWDof.baseAddress,
                                                        pAJ.baseAddress,
                                                        pAD.baseAddress,
                                                        model.articulationWorld.isEmpty ? nil : pAW.baseAddress,
                                                        model.articulationDofCount.isEmpty ? nil : pADC.baseAddress,
                                                        model.articulationRootIsFree.isEmpty ? nil : pARF.baseAddress,
                                                        pJQ.baseAddress,
                                                        pJQd.baseAddress)
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for j in 0..<model.jointCount {
        let restQ = model.jointRestQ.indices.contains(j) ? model.jointRestQ[j] : Quat(real: 1, imag: .zero)
        let dahlEps = model.jointDahlEpsMax.indices.contains(j) ? model.jointDahlEpsMax[j] : 0
        let dahlTau = model.jointDahlTau.indices.contains(j) ? model.jointDahlTau[j] : 0
        _ = steel_ref_model_set_joint(
            ref,
            Int32(j),
            model.jointType[j],
            model.jointParent[j],
            model.jointChild[j],
            model.jointAncestor[j],
            model.jointArticulation[j],
            toCRef(model.jointXp[j]),
            toCRef(model.jointXc[j]),
            toCRef(model.jointAxis[j]),
            model.jointD6LinearDofCount[j],
            toCRef(restQ),
            dahlEps,
            dahlTau)
    }

    for d in 0..<model.dofCount {
        _ = steel_ref_model_set_dof(
            ref,
            Int32(d),
            toCRef(model.jointDofAxis[d]),
            model.armature[d],
            model.targetKe[d],
            model.targetKd[d],
            model.passiveStiffness[d],
            model.passiveDamping[d],
            model.springReference[d],
            model.jointFriction[d],
            model.jointFrictionLoadCoefficient[d],
            model.effortLimit[d],
            model.clampsExplicitDriveEffort[d],
            model.limitLower[d],
            model.limitUpper[d],
            model.velocityLimit[d])
    }

    for b in 0..<model.bodyCount {
        let (shapeType, shapeSize) = shapeToCRef(model.bodyShape[b])
        _ = steel_ref_model_set_body(
            ref,
            Int32(b),
            model.bodyWorld[b],
            model.bodyMass[b],
            toCRef(model.bodyInertia[b]),
            toCRef(model.bodyCom[b]),
            shapeType,
            shapeSize,
            model.bodyFriction[b],
            model.bodyRestitution[b])

        let mp = model.bodyMotionParameters[b]
        let sl = model.bodySpeedLimits[b]
        let angFric = model.bodyAngularFriction.indices.contains(b) ? model.bodyAngularFriction[b] : .zero
        let adhesion = model.bodyAdhesion.indices.contains(b) ? model.bodyAdhesion[b] : 0
        let torsion = model.bodyTorsionRadius.indices.contains(b) ? model.bodyTorsionRadius[b] : 0
        let contactGap = (model.bodyContactGaps.indices.contains(b) ? model.bodyContactGaps[b] : nil) ?? Float.nan

        _ = steel_ref_model_set_body_extras(
            ref,
            Int32(b),
            model.bodyGravityScale[b],
            mp.x,
            mp.y,
            mp.z,
            mp.w != 0,
            sl.x,
            sl.y,
            toCRef(angFric),
            adhesion,
            torsion,
            contactGap,
            0,
            0)
    }

    _ = steel_ref_model_set_ground(
        ref,
        model.groundEnabled,
        model.groundFriction,
        model.groundRestitution,
        toCRef(model.groundAngularFriction),
        model.groundAdhesion,
        model.groundTorsionRadius,
        model.groundContactGap ?? Float.nan)

    for k in model.staticShapes.indices {
        let (shapeType, shapeSize) = shapeToCRef(model.staticShapes[k])
        let pose = model.staticPoses.indices.contains(k) ? model.staticPoses[k] : .identity
        let fric = model.staticFriction.indices.contains(k) ? model.staticFriction[k] : 0.8
        let rest = model.staticRestitution.indices.contains(k) ? model.staticRestitution[k] : 0
        let angFric = model.staticAngularFriction.indices.contains(k) ? model.staticAngularFriction[k] : .zero
        let adh = model.staticAdhesion.indices.contains(k) ? model.staticAdhesion[k] : 0
        let tor = model.staticTorsionRadius.indices.contains(k) ? model.staticTorsionRadius[k] : 0
        let gap = (model.staticContactGaps.indices.contains(k) ? model.staticContactGaps[k] : nil) ?? Float.nan
        _ = steel_ref_model_add_static_shape(
            ref, shapeType, shapeSize, toCRef(pose), fric, rest, toCRef(angFric), adh, tor, gap)
    }

    // Closures: preserve per-world ordering & CSR closureWorldStart.
    let closureCount = model.closureBodyA.count
    if closureCount > 0 {
        func addClosure(_ c: Int, world w: Int) {
            let bodyA = model.closureBodyA[c]
            let bodyB = model.closureBodyB[c]
            let rA = model.closureRA[c]
            let rB = model.closureRB[c]
            let restRot = model.closureRestRotation[c]
            let enabled = model.closureIsInitiallyEnabled(c)
            let fracture = model.closureFracture.indices.contains(c) ? model.closureFracture[c] : .infinity
            let fractureLinear = model.closureFractureLinear.indices.contains(c) ? model.closureFractureLinear[c] : 0
            if model.closureIsCable.indices.contains(c) && model.closureIsCable[c] != 0 {
                let pRot = model.closureCableParentRot.indices.contains(c) ? model.closureCableParentRot[c] : Quat(real: 1, imag: .zero)
                let cRot = model.closureCableChildRot.indices.contains(c) ? model.closureCableChildRot[c] : Quat(real: 1, imag: .zero)
                let qRest = model.closureCableRestQ.indices.contains(c) ? model.closureCableRestQ[c] : restRot
                let base6 = c * 6
                let ke6: [Float] = (0..<6).map { base6 + $0 < model.closureCableKe.count ? model.closureCableKe[base6 + $0] : 0 }
                let kd6: [Float] = (0..<6).map { base6 + $0 < model.closureCableKd.count ? model.closureCableKd[base6 + $0] : 0 }
                let dahlEps = model.closureCableDahlEpsMax.indices.contains(c) ? model.closureCableDahlEpsMax[c] : 0
                let dahlTau = model.closureCableDahlTau.indices.contains(c) ? model.closureCableDahlTau[c] : 0
                ke6.withUnsafeBufferPointer { pKe in
                    kd6.withUnsafeBufferPointer { pKd in
                        _ = steel_ref_model_add_cable_closure(
                            ref, Int32(w), bodyA, bodyB, toCRef(rA), toCRef(rB),
                            toCRef(pRot), toCRef(cRot), toCRef(qRest),
                            pKe.baseAddress, pKd.baseAddress, dahlEps, dahlTau,
                            fracture, fractureLinear, enabled)
                    }
                }
            } else {
                let lockRot = model.closureLockRotation.indices.contains(c) ? model.closureLockRotation[c] : 0
                let hingeA = model.closureHingeAxisA.indices.contains(c) ? model.closureHingeAxisA[c] : .zero
                let hingeB = model.closureHingeAxisB.indices.contains(c) ? model.closureHingeAxisB[c] : .zero
                let armature = model.closureArmature.indices.contains(c) ? model.closureArmature[c] : 0
                let damping = model.closureDamping.indices.contains(c) ? model.closureDamping[c] : 0
                let startsReleased = model.closureStartsReleased.indices.contains(c) ? model.closureStartsReleased[c] : 0
                _ = steel_ref_model_add_closure(
                    ref, Int32(w), bodyA, bodyB, toCRef(rA), toCRef(rB),
                    toCRef(restRot), lockRot, enabled, toCRef(hingeA), toCRef(hingeB),
                    armature, damping, fracture, fractureLinear, startsReleased)
            }
        }
        if model.closureWorldStart.count == model.worldCount + 1
            && Int(model.closureWorldStart[model.worldCount]) == closureCount
        {
            for w in 0..<model.worldCount {
                let c0 = Int(model.closureWorldStart[w])
                let c1 = Int(model.closureWorldStart[w + 1])
                for c in c0..<c1 { addClosure(c, world: w) }
            }
        } else {
            for c in 0..<closureCount {
                let b = model.closureBodyA[c] >= 0 ? Int(model.closureBodyA[c]) : Int(model.closureBodyB[c])
                let w = model.bodyWorld.indices.contains(b) ? Int(model.bodyWorld[b]) : 0
                addClosure(c, world: w)
            }
        }
    }

    for mimic in model.mimicConstraints {
        _ = steel_ref_model_add_mimic(
            ref,
            Int32(mimic.followerDof),
            Int32(mimic.leaderDof),
            Int32(mimic.followerCoordinate),
            Int32(mimic.leaderCoordinate),
            mimic.offset,
            mimic.scale,
            mimic.enabled)
    }

    if !model.collisionExcluded.isEmpty || !model.collisionExcludedStatic.isEmpty || model.collisionExcludedIsGlobal {
        let exclBody = Array(model.collisionExcluded)
        let exclStatic = Array(model.collisionExcludedStatic)
        exclBody.withUnsafeBufferPointer { pBody in
            exclStatic.withUnsafeBufferPointer { pStatic in
                _ = steel_ref_model_set_exclusions(
                    ref,
                    exclBody.isEmpty ? nil : pBody.baseAddress,
                    Int32(exclBody.count),
                    exclStatic.isEmpty ? nil : pStatic.baseAddress,
                    Int32(exclStatic.count),
                    model.collisionExcludedIsGlobal)
            }
        }
    }

    if !model.contactBodyOfShape.isEmpty || !model.contactShapeSources.isEmpty
        || !model.contactShapeOfBody.isEmpty || !model.contactShapeOfStatic.isEmpty
        || model.groundContactShape >= 0
    {
        let sources32 = model.contactShapeSources.map(Int32.init)
        model.contactBodyOfShape.withUnsafeBufferPointer { pBody in
            sources32.withUnsafeBufferPointer { pSrc in
                model.contactShapeOfBody.withUnsafeBufferPointer { pOfBody in
                    model.contactShapeOfStatic.withUnsafeBufferPointer { pOfStatic in
                        _ = steel_ref_model_set_contact_shape_map(
                            ref,
                            model.contactBodyOfShape.isEmpty ? nil : pBody.baseAddress,
                            Int32(model.contactBodyOfShape.count),
                            model.contactBodyOfShapeIsGlobal,
                            sources32.isEmpty ? nil : pSrc.baseAddress,
                            Int32(sources32.count),
                            model.contactShapeOfBody.isEmpty ? nil : pOfBody.baseAddress,
                            Int32(model.contactShapeOfBody.count),
                            model.contactShapeOfStatic.isEmpty ? nil : pOfStatic.baseAddress,
                            Int32(model.contactShapeOfStatic.count),
                            model.groundContactShape)
                    }
                }
            }
        }
    }

    if !model.contactShapeGaps.isEmpty || !model.contactShapeAdhesion.isEmpty
        || !model.contactShapeTorsionRadius.isEmpty || !model.contactShapeAngularFriction.isEmpty
    {
        let adhC = model.contactShapeAdhesion.map(toCRef)
        let angC = model.contactShapeAngularFriction.map(toCRef)
        model.contactShapeGaps.withUnsafeBufferPointer { pGap in
            adhC.withUnsafeBufferPointer { pAdh in
                model.contactShapeTorsionRadius.withUnsafeBufferPointer { pTor in
                    angC.withUnsafeBufferPointer { pAng in
                        _ = steel_ref_model_set_contact_shape_materials(
                            ref,
                            model.contactShapeGaps.isEmpty ? nil : pGap.baseAddress,
                            Int32(model.contactShapeGaps.count),
                            adhC.isEmpty ? nil : pAdh.baseAddress,
                            Int32(adhC.count),
                            model.contactShapeTorsionRadius.isEmpty ? nil : pTor.baseAddress,
                            Int32(model.contactShapeTorsionRadius.count),
                            angC.isEmpty ? nil : pAng.baseAddress,
                            Int32(angC.count))
                    }
                }
            }
        }
    }

    if !model.contactPatchLeaves.isEmpty {
        let leavesC = model.contactPatchLeaves.map { leaf in
            steel_ref_contact_patch_leaf(
                center: toCRef(leaf.center),
                radius: leaf.radius,
                dynamic_friction: leaf.dynamicFriction,
                is_sphere: leaf.isSphere,
                is_infinite_plane: leaf.isInfinitePlane,
                surface_margin: leaf.surfaceMargin,
                box_half_extents: toCRef(leaf.boxHalfExtents),
                box_rotation: steel_ref_quat(
                    x: leaf.boxRotation.x, y: leaf.boxRotation.y,
                    z: leaf.boxRotation.z, w: leaf.boxRotation.w))
        }
        leavesC.withUnsafeBufferPointer { pLeaves in
            _ = steel_ref_model_set_contact_patch_leaves(ref, pLeaves.baseAddress, Int32(leavesC.count))
        }
    }

    if !model.nonCollidingPatchRadii.isEmpty {
        model.nonCollidingPatchRadii.withUnsafeBufferPointer { pRad in
            _ = steel_ref_model_set_non_colliding_patch_radii(
                ref, pRad.baseAddress, Int32(model.nonCollidingPatchRadii.count))
        }
    }

    if !model.contactReductionGroups.isEmpty {
        model.contactReductionGroups.withUnsafeBufferPointer { pGrp in
            _ = steel_ref_model_set_reduction_groups(ref, pGrp.baseAddress, Int32(model.contactReductionGroups.count))
        }
    }

    _ = steel_ref_model_set_gravity(ref, toCRef(model.gravity))
    if !model.worldGravities.isEmpty {
        let wg = model.worldGravities.map(toCRef)
        wg.withUnsafeBufferPointer { pWg in
            _ = steel_ref_model_set_world_gravities(ref, pWg.baseAddress, Int32(wg.count))
        }
    }
    let initArtGrav = model.initialArticulationGravities
    if !initArtGrav.isEmpty {
        let ag = initArtGrav.map(toCRef)
        ag.withUnsafeBufferPointer { pAg in
            _ = steel_ref_model_set_art_gravities(ref, pAg.baseAddress, Int32(ag.count))
        }
    }

    _ = steel_ref_model_set_authored_damping(ref, model.authoredLinearDamping, model.authoredAngularDamping)

    model.initialQ.withUnsafeBufferPointer { pQ in
        model.initialQd.withUnsafeBufferPointer { pQd in
            model.initialTargetPos.withUnsafeBufferPointer { pTp in
                model.initialTargetVel.withUnsafeBufferPointer { pTv in
                    _ = steel_ref_model_set_initial_state(
                        ref,
                        model.initialQ.isEmpty ? nil : pQ.baseAddress,
                        Int32(model.initialQ.count),
                        model.initialQd.isEmpty ? nil : pQd.baseAddress,
                        model.initialTargetPos.isEmpty ? nil : pTp.baseAddress,
                        model.initialTargetVel.isEmpty ? nil : pTv.baseAddress,
                        Int32(model.initialQd.count))
                }
            }
        }
    }

    for (krIdx, kr) in model.kinematicRotations.enumerated() {
        var shapeIndices: [Int32] = []
        for (shapeIdx, rotIdx) in model.kinematicRotationOfShape.enumerated() where Int(rotIdx) == krIdx {
            shapeIndices.append(Int32(shapeIdx))
        }
        shapeIndices.withUnsafeBufferPointer { pIdx in
            _ = steel_ref_model_add_kinematic_rotation(
                ref,
                Int32(kr.sceneBody),
                toCRef(kr.initialPose),
                toCRef(kr.angularVelocity),
                shapeIndices.isEmpty ? nil : pIdx.baseAddress,
                Int32(shapeIndices.count))
        }
    }

    return ref
}

// ── StateView & ExternalContactStream Pinning Helpers ───────────────────────

func withStateView<R>(
    _ state: SteelState,
    bodyCount: Int,
    _ body: (UnsafePointer<steel_ref_state_view>) throws -> R
) rethrows -> R {
    var time = state.time
    return try state.q.withUnsafeBufferPointer { pQ in
        try state.qd.withUnsafeBufferPointer { pQd in
            try state.targetPos.withUnsafeBufferPointer { pTp in
                try state.targetVel.withUnsafeBufferPointer { pTv in
                    try state.appliedTau.withUnsafeBufferPointer { pTau in
                        try state.bodyWrenches.withUnsafeBufferPointer { pW in
                            var view = steel_ref_state_view(
                                time: withUnsafeMutablePointer(to: &time) { $0 },
                                q: UnsafeMutablePointer(mutating: pQ.baseAddress),
                                qd: UnsafeMutablePointer(mutating: pQd.baseAddress),
                                target_pos: pTp.baseAddress,
                                target_vel: pTv.baseAddress,
                                applied_tau: pTau.baseAddress,
                                body_wrenches: state.bodyWrenches.isEmpty ? nil : pW.baseAddress,
                                coord_count: Int32(state.q.count),
                                dof_count: Int32(state.qd.count),
                                body_count: Int32(bodyCount))
                            return try body(&view)
                        }
                    }
                }
            }
        }
    }
}

func withMutableStateView<R>(
    _ state: inout SteelState,
    bodyCount: Int,
    _ body: (UnsafeMutablePointer<steel_ref_state_view>) throws -> R
) rethrows -> R {
    var time = state.time
    let coordCount = Int32(state.q.count)
    let dofCount = Int32(state.qd.count)
    let hasWrenches = !state.bodyWrenches.isEmpty
    defer { state.time = time }
    return try state.q.withUnsafeMutableBufferPointer { pQ in
        try state.qd.withUnsafeMutableBufferPointer { pQd in
            try state.targetPos.withUnsafeBufferPointer { pTp in
                try state.targetVel.withUnsafeBufferPointer { pTv in
                    try state.appliedTau.withUnsafeBufferPointer { pTau in
                        try state.bodyWrenches.withUnsafeBufferPointer { pW in
                            var view = steel_ref_state_view(
                                time: withUnsafeMutablePointer(to: &time) { $0 },
                                q: pQ.baseAddress,
                                qd: pQd.baseAddress,
                                target_pos: pTp.baseAddress,
                                target_vel: pTv.baseAddress,
                                applied_tau: pTau.baseAddress,
                                body_wrenches: hasWrenches ? pW.baseAddress : nil,
                                coord_count: coordCount,
                                dof_count: dofCount,
                                body_count: Int32(bodyCount))
                            return try body(&view)
                        }
                    }
                }
            }
        }
    }
}

func withExternalContactStream<R>(
    _ stream: RigidContactStream,
    _ body: (UnsafePointer<steel_ref_contact_stream>) throws -> R
) rethrows -> R {
    precondition(MemoryLayout<RigidContactRecord>.stride == MemoryLayout<steel_ref_contact_record>.stride)
    precondition(MemoryLayout<RigidContactMaterial>.stride == MemoryLayout<steel_ref_contact_material>.stride)
    return try stream.records.withUnsafeBytes { recBytes in
        try stream.materials.withUnsafeBytes { matBytes in
            var cStream = steel_ref_contact_stream(
                records: stream.records.isEmpty ? nil : recBytes.bindMemory(to: steel_ref_contact_record.self).baseAddress,
                materials: stream.materials.isEmpty ? nil : matBytes.bindMemory(to: steel_ref_contact_material.self).baseAddress,
                count: Int32(stream.count),
                candidate_count: Int32(stream.candidateCount))
            return try body(&cStream)
        }
    }
}

func parseSteelContactStreamError(_ message: String, stream: RigidContactStream) -> Error {
    let parts = message.split(separator: "|", maxSplits: 1, omittingEmptySubsequences: false)
    let header = parts.first.map(String.init) ?? ""
    let fields = header.split(separator: ":").map(String.init)
    guard let tag = fields.first else {
        return SteelConfigurationError.unsupported(message.isEmpty ? "invalid external contact stream" : message)
    }
    func intAt(_ i: Int) -> Int? { i < fields.count ? Int(fields[i]) : nil }
    func i32At(_ i: Int) -> Int32? { i < fields.count ? Int32(fields[i]) : nil }
    switch tag {
    case "capacityExceeded":
        if let d = intAt(1), let e = intAt(2) {
            return SteelContactStreamError.capacityExceeded(demanded: d, emitted: e)
        }
    case "invalidStorage":
        return SteelContactStreamError.invalidStorage(
            count: stream.count, records: stream.records.count, materials: stream.materials.count)
    case "invalidWorld":
        if let idx = intAt(1), let wc = intAt(2) {
            return SteelContactStreamError.invalidWorld(index: idx, worldCount: wc)
        }
    case "invalidShape":
        if let idx = intAt(1) { return SteelContactStreamError.invalidShape(index: idx) }
    case "disabledShape":
        if let idx = intAt(1) { return SteelContactStreamError.disabledShape(index: idx) }
    case "staticPair":
        if let idx = intAt(1) { return SteelContactStreamError.staticPair(index: idx) }
    case "invalidNormal":
        if let idx = intAt(1) { return SteelContactStreamError.invalidNormal(index: idx) }
    case "invalidNumeric":
        if let idx = intAt(1) { return SteelContactStreamError.invalidNumeric(index: idx) }
    case "inconsistentMaterial":
        if let idx = intAt(1) { return SteelContactStreamError.inconsistentMaterial(index: idx) }
    case "nonContiguousPair":
        if let idx = intAt(1) { return SteelContactStreamError.nonContiguousPair(index: idx) }
    case "duplicateFeature":
        if let w = intAt(1), let sa = i32At(2), let sb = i32At(3), let feat = i32At(4) {
            return SteelContactStreamError.duplicateFeature(world: w, shapeA: sa, shapeB: sb, feature: feat)
        }
    case "pairCapacityExceeded":
        if let w = intAt(1), let d = intAt(2), let cap = intAt(3) {
            return SteelContactStreamError.pairCapacityExceeded(world: w, demanded: d, capacity: cap)
        }
    default:
        break
    }
    return SteelConfigurationError.unsupported(message.isEmpty ? "invalid external contact stream" : message)
}

// ── Public Tracing / Codegen / Snapshot Handles ─────────────────────────────

/// Target language for emitting baked straight-line articulation kernels from `SteelTraceTape`.
public enum SteelCodegenTarget: Int32, Sendable, Hashable {
    case cpp20 = 0
    case metalSL = 1
    case cuda = 2
}

/// Recorded straight-line symbolic DAG of an articulation's kinematics or dynamics.
public final class SteelTraceTape {
    let ptr: OpaquePointer

    init(_ ptr: OpaquePointer) {
        self.ptr = ptr
    }

    deinit {
        steel_ref_tape_destroy(ptr)
    }

    public var nodeCount: Int {
        Int(steel_ref_tape_node_count(ptr))
    }

    public var outputCount: Int {
        Int(steel_ref_tape_output_count(ptr))
    }

    public func emitCode(
        functionName: String = "baked_kernel",
        target: SteelCodegenTarget = .cpp20,
        singlePrecision: Bool = true
    ) -> String {
        let cTarget = codegenTargetToCRef(target)
        let needed = functionName.withCString { namePtr in
            steel_ref_tape_emit_code(ptr, namePtr, cTarget, singlePrecision, nil, 0)
        }
        guard needed > 0 else { return "" }
        var buf = [CChar](repeating: 0, count: needed + 1)
        _ = functionName.withCString { namePtr in
            buf.withUnsafeMutableBufferPointer { pBuf in
                steel_ref_tape_emit_code(
                    ptr, namePtr, cTarget, singlePrecision, pBuf.baseAddress, needed + 1)
            }
        }
        return String(cString: buf)
    }
}

/// Bitwise-replayable multi-world snapshot captured from `SteelCPUSolver`.
public final class SteelRefWorldSnapshot {
    let ptr: OpaquePointer

    init(_ ptr: OpaquePointer) {
        self.ptr = ptr
    }

    deinit {
        steel_ref_snapshot_destroy(ptr)
    }
}

// ── Full-Feature SteelRef APIs Exposed on SteelCPUSolver ────────────────────

extension SteelCPUSolver {

    // MARK: Observables

    /// Contact forces from the last completed substep (when `.contactForce` is enabled in `options.observables`).
    public func contactForces() -> [SteelContactForce] {
        var count: Int32 = 0
        guard let ptr = steel_ref_get_contact_forces(refSolver, &count), count > 0 else { return [] }
        let buf = UnsafeBufferPointer(start: ptr, count: Int(count))
        return buf.map { c in
            SteelContactForce(
                world: Int(c.world),
                bodyA: Int(c.body_a),
                bodyB: Int(c.body_b),
                shapeA: Int(c.shape_a),
                shapeB: Int(c.shape_b),
                feature: c.feature,
                point: fromCRef(c.point),
                normal: fromCRef(c.normal),
                wrench: SteelSpatialForce(force: fromCRef(c.wrench.force), torque: fromCRef(c.wrench.torque)))
        }
    }

    /// Project live contact forces onto `stream`'s input slots.
    public func contactForces(for stream: RigidContactStream) -> [SteelSpatialForce] {
        let keys = stream.records.prefix(stream.count).map { record -> SIMD4<Int32> in
            let (a, b, feature) = contactIdentity(
                Int(record.shapeA), Int(record.shapeB),
                feature: UInt32(bitPattern: record.feature),
                sources: model.contactShapeSources)
            return SIMD4(record.worldIndex, Int32(a), Int32(b), Int32(bitPattern: feature))
        }
        let live = SteelContactForce.indexed(contactForces(), by: keys)
        return live + Array(repeating: SteelSpatialForce(), count: max(stream.records.count - live.count, 0))
    }

    /// Incoming parent-joint wrenches (`body_parent_f`) from the last completed substep
    /// (when `.bodyParentForce` is enabled in `options.observables`).
    public func bodyParentForces() -> [SteelSpatialForce] {
        var count: Int32 = 0
        guard let ptr = steel_ref_get_body_parent_forces(refSolver, &count), count > 0 else { return [] }
        let buf = UnsafeBufferPointer(start: ptr, count: Int(count))
        return buf.map { f in
            SteelSpatialForce(force: fromCRef(f.force), torque: fromCRef(f.torque))
        }
    }

    // MARK: Island Sleeping

    /// Per-body awake flags (true when awake or sleeping is disabled).
    public var bodyAwake: [Bool] {
        guard model.bodyCount > 0 else { return [] }
        var raw = [UInt8](repeating: 1, count: model.bodyCount)
        _ = raw.withUnsafeMutableBufferPointer { p in
            steel_ref_get_body_awake(refSolver, p.baseAddress, Int32(model.bodyCount))
        }
        return raw.map { $0 != 0 }
    }

    /// Wake the owning articulations (and their sleeping islands) for `bodies`.
    public func wake(bodies: [Int], holdSteps: UInt32 = 8) {
        guard !bodies.isEmpty else { return }
        let ids = bodies.map(Int32.init)
        ids.withUnsafeBufferPointer { p in
            steel_ref_wake_bodies(refSolver, p.baseAddress, Int32(ids.count), holdSteps)
        }
    }

    /// Wake all articulations in worlds selected by `worldMask`.
    public func wake(worlds worldMask: [Bool], holdSteps: UInt32 = 8) {
        guard !worldMask.isEmpty else { return }
        let raw = worldMask.map { UInt8($0 ? 1 : 0) }
        raw.withUnsafeBufferPointer { p in
            steel_ref_wake_worlds(refSolver, p.baseAddress, holdSteps)
        }
    }

    // MARK: Full Mass-Property Edits (including Non-Diagonal 3x3 Inertia Tensor)

    /// Update mass, center of mass, and/or full 3x3 inertia tensor (in body-authored frame)
    /// for `body` in `world` (`world < 0` edits the replica-local body across all worlds).
    /// Returns the new compiled principal-frame orientation quaternion when a tensor was supplied.
    @discardableResult
    public func setBodyMassProperties(
        world: Int = -1,
        body: Int,
        mass: Float? = nil,
        com: F3? = nil,
        inertia: simd_float3x3? = nil
    ) throws -> Quat? {
        var massVal = mass ?? 0
        var comVal = com.map(toCRef) ?? steel_ref_vec3(x: 0, y: 0, z: 0)
        // simd_float3x3 is column-major (`inertia[col][row]`), C API expects row-major 9 floats.
        var inertiaRowMajor: [Float] = []
        if let m3 = inertia {
            inertiaRowMajor = [
                m3[0][0], m3[1][0], m3[2][0],
                m3[0][1], m3[1][1], m3[2][1],
                m3[0][2], m3[1][2], m3[2][2],
            ]
        }
        let rc: Int32 = withUnsafePointer(to: &massVal) { pMass in
            withUnsafePointer(to: &comVal) { pCom in
                inertiaRowMajor.withUnsafeBufferPointer { pI in
                    steel_ref_set_body_mass_properties(
                        refSolver,
                        Int32(world),
                        Int32(body),
                        mass != nil ? pMass : nil,
                        com != nil ? pCom : nil,
                        inertia != nil ? pI.baseAddress : nil)
                }
            }
        }
        guard rc == Int32(STEEL_REF_OK.rawValue) else {
            throw SteelConfigurationError.unsupported("setBodyMassProperties rejected edit (status \(rc))")
        }
        // Mirror updated scalar mass/COM/inertia back into `self.model` for inspection parity.
        let targetWorlds = world < 0 ? Array(0..<model.worldCount) : [world]
        var lastFrame: Quat? = nil
        for w in targetWorlds where (0..<model.worldCount).contains(w) {
            let b0 = Int(model.worldBodyStart[w])
            let b1 = Int(model.worldBodyStart[w + 1])
            let g = (body >= b0 && body < b1) ? body : (b0 + body)
            guard g >= b0 && g < b1 else { continue }
            var outM: Float = 0
            var outCom = steel_ref_vec3(x: 0, y: 0, z: 0)
            var outI = steel_ref_vec3(x: 0, y: 0, z: 0)
            var outRot = steel_ref_quat(x: 0, y: 0, z: 0, w: 1)
            if steel_ref_get_body_mass_properties(refSolver, Int32(g), &outM, &outCom, &outI, &outRot)
                == Int32(STEEL_REF_OK.rawValue)
            {
                model.bodyMass[g] = outM
                model.bodyCom[g] = fromCRef(outCom)
                model.bodyInertia[g] = fromCRef(outI)
                if inertia != nil { lastFrame = fromCRef(outRot) }
            }
        }
        return lastFrame
    }

    /// Convenience overload matching `SteelMetalSolver.setBodyMassProperties(_:_:)`.
    @discardableResult
    public func setBodyMassProperties(
        _ bodies: [Int],
        _ update: SteelMassPropertiesUpdate
    ) throws -> Quat? {
        try update.validate()
        var frame: Quat? = nil
        for b in bodies {
            guard (0..<model.bodyCount).contains(b) else {
                throw SteelConfigurationError.unsupported("body index \(b) out of range")
            }
            let w = Int(model.bodyWorld[b])
            frame = try setBodyMassProperties(
                world: w, body: b, mass: update.mass, com: update.com, inertia: update.inertia)
        }
        return frame
    }

    // MARK: Runtime Grasp Slots

    /// Hold `body` so that its `localAnchor` coincides with `worldAnchor` and its orientation
    /// matches `restRotation` (both in world coordinates).
    public func setGrasp(
        slot: Int,
        body: Int,
        localAnchor: F3 = .zero,
        worldAnchor: F3,
        restRotation: Quat
    ) {
        setCoupling(
            slot: slot, parent: -1, body: body,
            parentAnchor: worldAnchor, localAnchor: localAnchor,
            restRotation: restRotation)
    }

    /// Weld `body` to `parent` (or to the world when `parent < 0`).
    public func setCoupling(
        slot: Int,
        parent: Int,
        body: Int,
        parentAnchor: F3,
        localAnchor: F3 = .zero,
        restRotation: Quat
    ) {
        let rc = steel_ref_set_grasp(
            refSolver, Int32(slot), Int32(parent < 0 ? -1 : parent), Int32(body),
            toCRef(parentAnchor), toCRef(localAnchor), toCRef(restRotation.normalized))
        precondition(rc == Int32(STEEL_REF_OK.rawValue), "setGrasp/setCoupling failed (status \(rc))")
    }

    /// Move an active hold's world target without disturbing its impulse history.
    public func updateGrasp(slot: Int, worldAnchor: F3, restRotation: Quat) {
        let rc = steel_ref_update_grasp(
            refSolver, Int32(slot), toCRef(worldAnchor), toCRef(restRotation.normalized))
        precondition(rc == Int32(STEEL_REF_OK.rawValue), "updateGrasp failed (status \(rc))")
    }

    /// Set the target velocity of a grasp hold (world axes, relative to parent).
    public func setGraspTargetVelocity(slot: Int, linear: F3 = .zero, angular: F3 = .zero) {
        let rc = steel_ref_set_grasp_target_velocity(refSolver, Int32(slot), toCRef(linear), toCRef(angular))
        precondition(rc == Int32(STEEL_REF_OK.rawValue), "setGraspTargetVelocity failed (status \(rc))")
    }

    /// Release a grasp slot.
    public func releaseGrasp(slot: Int) {
        let rc = steel_ref_release_grasp(refSolver, Int32(slot))
        precondition(rc == Int32(STEEL_REF_OK.rawValue), "releaseGrasp failed (status \(rc))")
    }

    /// Whether grasp closure `slot` is currently active.
    public func graspIsActive(slot: Int) -> Bool {
        steel_ref_grasp_is_active(refSolver, Int32(slot))
    }

    // MARK: Multi-World Snapshot / Restore / Branch

    /// Capture a bitwise-replayable snapshot of `worlds` (or all worlds when `worlds` is empty).
    public func snapshot(state: SteelState, worlds: [Int] = []) -> SteelRefWorldSnapshot? {
        let w32 = worlds.map(Int32.init)
        let ptr: OpaquePointer? = withStateView(state, bodyCount: model.bodyCount) { pState in
            w32.withUnsafeBufferPointer { pW in
                steel_ref_snapshot_capture(
                    refSolver, pState, w32.isEmpty ? nil : pW.baseAddress, Int32(w32.count))
            }
        }
        return ptr.map(SteelRefWorldSnapshot.init)
    }

    /// Restore a captured snapshot into `targetWorlds` (or its original worlds when empty).
    public func restore(
        _ snapshot: SteelRefWorldSnapshot,
        state: inout SteelState,
        targetWorlds: [Int] = []
    ) throws {
        let w32 = targetWorlds.map(Int32.init)
        let rc: Int32 = withMutableStateView(&state, bodyCount: model.bodyCount) { pState in
            w32.withUnsafeBufferPointer { pW in
                steel_ref_snapshot_restore(
                    refSolver, snapshot.ptr, pState, w32.isEmpty ? nil : pW.baseAddress, Int32(w32.count))
            }
        }
        guard rc == Int32(STEEL_REF_OK.rawValue) else {
            throw SteelConfigurationError.unsupported("snapshot restore failed (status \(rc))")
        }
    }

    /// Clone `sourceWorld`'s state and history into every world in `targets`.
    public func branch(state: inout SteelState, sourceWorld: Int, targets: [Int]) throws {
        let t32 = targets.map(Int32.init)
        let rc: Int32 = withMutableStateView(&state, bodyCount: model.bodyCount) { pState in
            t32.withUnsafeBufferPointer { pT in
                steel_ref_branch(refSolver, pState, Int32(sourceWorld), pT.baseAddress, Int32(t32.count))
            }
        }
        guard rc == Int32(STEEL_REF_OK.rawValue) else {
            throw SteelConfigurationError.unsupported("world branch failed (status \(rc))")
        }
    }

    // MARK: Symbolic Tracing, Codegen & Baked Articulation Specialization

    /// Trace forward kinematics of articulation `art` into a straight-line DAG (`SteelTraceTape`).
    public func traceArticulationFK(art: Int) -> SteelTraceTape? {
        steel_ref_trace_articulation_fk(refModel, Int32(art)).map(SteelTraceTape.init)
    }

    /// Trace fused FK -> ID -> Tau -> CRBA -> Cholesky -> Predictor dynamics of articulation `art`.
    /// Time step `dt` is evaluated dynamically as a runtime symbolic input at step time; the optional
    /// `dt` parameter is retained for source compatibility and ignored.
    public func traceArticulationDynamics(art: Int, dt: Float = 0) -> SteelTraceTape? {
        _ = dt
        var opt = makeSteelRefOptions(from: options)
        return steel_ref_trace_articulation_dynamics(refModel, &opt, Int32(art)).map(SteelTraceTape.init)
    }

    /// Emit a standalone C++20, MetalSL, or CUDA kernel from a traced articulation tape.
    public func emitBakedKernel(
        tape: SteelTraceTape,
        functionName: String = "baked_kernel",
        target: SteelCodegenTarget = .cpp20,
        singlePrecision: Bool = true
    ) -> String {
        tape.emitCode(functionName: functionName, target: target, singlePrecision: singlePrecision)
    }

    /// Bake articulation `art`'s dynamics into a `TraceTape`-backed specialization kernel and inject
    /// it into this solver's `SpecializationRegistry`. Time step `dt` is evaluated dynamically at
    /// step time; the optional `dt` parameter is retained for source compatibility and ignored.
    /// Optionally enables shadow differential verification (`StageVerifier`) against the general
    /// reference pipeline on every step.
    public func injectBakedArticulation(
        art: Int,
        dt: Float = 0,
        byMorphologyHash: Bool = false,
        verify: Bool = false,
        absTol: Double = 1e-4,
        relTol: Double = 1e-3,
        abortOnFailure: Bool = false
    ) throws {
        _ = dt
        if refRegistry == nil {
            guard let reg = steel_ref_registry_create() else {
                throw SteelConfigurationError.unsupported("failed to allocate SteelRef specialization registry")
            }
            refRegistry = reg
            steel_ref_solver_set_registry(refSolver, reg)
        }
        guard let reg = refRegistry else { return }
        var opt = makeSteelRefOptions(from: options)
        let rc = steel_ref_registry_register_baked_articulation(
            reg, refModel, &opt, Int32(art), byMorphologyHash)
        guard rc == Int32(STEEL_REF_OK.rawValue) else {
            throw SteelConfigurationError.unsupported("failed to bake articulation \(art) (status \(rc))")
        }
        steel_ref_registry_enable_verifier(reg, verify, absTol, relTol, abortOnFailure)
    }

    /// Total differential verification reports collected by the attached `SpecializationRegistry`.
    public var verifierReportCount: Int {
        guard let reg = refRegistry else { return 0 }
        return Int(steel_ref_registry_verifier_report_count(reg))
    }

    /// Number of failed differential verification reports in the attached `SpecializationRegistry`.
    public var verifierFailureCount: Int {
        guard let reg = refRegistry else { return 0 }
        return Int(steel_ref_registry_verifier_failure_count(reg))
    }
}
