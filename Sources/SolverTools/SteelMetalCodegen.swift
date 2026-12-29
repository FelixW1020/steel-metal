// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import Solver
import SteelRefBase
import SteelRefSolver
import SteelRefTools

// MARK: - SteelTraceTape Metal Kernel Emission

extension SteelTraceTape {
    /// Emit a standalone 1-thread-per-world Metal compute kernel implementing
    /// `SteelMetalDynamicsEncoder` from a tape produced by `traceWorldMetalDynamics(world:)`.
    public func emitMetalDynamicsKernel(kernelName: String = "steel_baked_dynamics") -> String {
        let needed = kernelName.withCString { namePtr in
            steel_ref_tape_emit_metal_dynamics_kernel(ptr, namePtr, nil, 0)
        }
        guard needed > 0 else { return "" }
        var buf = [CChar](repeating: 0, count: needed + 1)
        _ = kernelName.withCString { namePtr in
            buf.withUnsafeMutableBufferPointer { pBuf in
                steel_ref_tape_emit_metal_dynamics_kernel(ptr, namePtr, pBuf.baseAddress, needed + 1)
            }
        }
        return String(cString: buf)
    }

    /// Emit a standalone 1-thread-per-world Metal compute kernel implementing
    /// `SteelMetalFullStepEncoder` from a tape produced by `traceWorldMetalFullStep(world:)`.
    public func emitMetalFullStepKernel(kernelName: String = "steel_baked_full_step") -> String {
        let needed = kernelName.withCString { namePtr in
            steel_ref_tape_emit_metal_full_step_kernel(ptr, namePtr, nil, 0)
        }
        guard needed > 0 else { return "" }
        var buf = [CChar](repeating: 0, count: needed + 1)
        _ = kernelName.withCString { namePtr in
            buf.withUnsafeMutableBufferPointer { pBuf in
                steel_ref_tape_emit_metal_full_step_kernel(ptr, namePtr, pBuf.baseAddress, needed + 1)
            }
        }
        return String(cString: buf)
    }
}

// MARK: - SteelCPUSolver World Metal Tracing

extension SteelCPUSolver {
    /// Trace a full world's Metal-ABI fused dynamics stage (FK, inverse dynamics, tau, CRBA,
    /// Featherstone reverse `H = L^T L` Cholesky, unconstrained predictor, and body speed bounds)
    /// directly from this solver's live authoritative model and options.
    public func traceWorldMetalDynamics(world: Int = 0) -> SteelTraceTape? {
        steel_ref_trace_solver_world_metal_dynamics(refSolver, Int32(world)).map(SteelTraceTape.init)
    }

    /// Trace a full world's unconstrained fused substep (dynamics + integration) directly from
    /// this solver's live authoritative model and options.
    public func traceWorldMetalFullStep(world: Int = 0) -> SteelTraceTape? {
        steel_ref_trace_solver_world_metal_full_step(refSolver, Int32(world)).map(SteelTraceTape.init)
    }
}

// MARK: - GPU Parameter Layouts (ABI-aligned with metal_codegen.cpp)

private struct SteelBakedDynamicsParamsGPU {
    var worldCount: UInt32
    var totalDofs: UInt32
    var refreshMass: UInt32
    var hasWorldGravity: UInt32
    var dt: Float
    var gx: Float
    var gy: Float
    var gz: Float
    var hasObservationTime: UInt32
    var predictContacts: UInt32 = 0
    var pad1: UInt32 = 0
    var pad2: UInt32 = 0
}

private struct SteelBakedFullStepParamsGPU {
    var worldCount: UInt32
    var steps: UInt32
    var totalDofs: UInt32
    var artsPerWorld: UInt32
    var dt: Float
    var gx: Float
    var gy: Float
    var gz: Float
    var hasWorldGravity: UInt32
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
    var pad2: UInt32 = 0
}

// MARK: - Compiled Metal Specialization Encoders

/// JIT-compiled `SteelMetalDynamicsEncoder` generated from `SteelRefTools` symbolic tracing.
///
/// Replaces `steel_dynamics` / `steel_dynamics_tg` / `groupedMassFactor` with a straight-line
/// 1-thread-per-world Metal compute kernel while feeding downstream Metal contact staging,
/// row assembly, response, PGS solve, and integration unchanged.
public final class SteelMetalCompiledDynamicsEncoder: SteelMetalDynamicsEncoder {
    public let label: String
    public let metalSource: String
    public let nodeCount: Int
    public let articulationsPerWorld: Int
    public let bodiesPerWorld: Int
    public let coordsPerWorld: Int
    public let dofsPerWorld: Int
    private let pipeline: MTLComputePipelineState

    init(
        label: String,
        metalSource: String,
        nodeCount: Int,
        articulationsPerWorld: Int,
        bodiesPerWorld: Int,
        coordsPerWorld: Int,
        dofsPerWorld: Int,
        pipeline: MTLComputePipelineState
    ) {
        self.label = label
        self.metalSource = metalSource
        self.nodeCount = nodeCount
        self.articulationsPerWorld = articulationsPerWorld
        self.bodiesPerWorld = bodiesPerWorld
        self.coordsPerWorld = coordsPerWorld
        self.dofsPerWorld = dofsPerWorld
        self.pipeline = pipeline
    }

    public func encodeDynamics(
        into encoder: MTLComputeCommandEncoder,
        context: SteelMetalDynamicsContext
    ) throws -> Bool {
        guard context.worldCount > 0,
              context.articulationCount == context.worldCount * articulationsPerWorld,
              context.bodyCount == context.worldCount * bodiesPerWorld,
              context.coordCount == context.worldCount * coordsPerWorld,
              context.dofCount == context.worldCount * dofsPerWorld
        else {
            return false
        }
        var params = SteelBakedDynamicsParamsGPU(
            worldCount: UInt32(context.worldCount),
            totalDofs: UInt32(context.dofCount),
            refreshMass: (context.refreshMass || context.partialMassRefresh) ? 1 : 0,
            hasWorldGravity: context.hasWorldGravity ? 1 : 0,
            dt: context.dt,
            gx: context.gravity.x,
            gy: context.gravity.y,
            gz: context.gravity.z,
            hasObservationTime: context.observationTime != nil ? 1 : 0,
            predictContacts: context.options.speculativeContactGapMax != nil ? 1 : 0)
        encoder.setComputePipelineState(pipeline)
        encoder.setBytes(&params, length: MemoryLayout<SteelBakedDynamicsParamsGPU>.stride, index: 0)
        encoder.setBuffer(context.q, offset: 0, index: 1)
        encoder.setBuffer(context.qd, offset: 0, index: 2)
        encoder.setBuffer(context.controls, offset: 0, index: 3)
        encoder.setBuffer(context.worldGravity, offset: 0, index: 4)
        encoder.setBuffer(context.bodyRadius, offset: 0, index: 5)
        encoder.setBuffer(context.bodyQ, offset: 0, index: 6)
        encoder.setBuffer(context.bodyComWorld, offset: 0, index: 7)
        encoder.setBuffer(context.artOrigin, offset: 0, index: 8)
        encoder.setBuffer(context.jointS, offset: 0, index: 9)
        encoder.setBuffer(context.qdWork, offset: 0, index: 10)
        encoder.setBuffer(context.vHat, offset: 0, index: 11)
        encoder.setBuffer(context.L, offset: 0, index: 12)
        encoder.setBuffer(context.bodySpeed, offset: 0, index: 13)
        encoder.setBuffer(context.observationTime ?? context.bodySpeed, offset: 0, index: 14)
        let tgWidth = max(1, min(pipeline.maxTotalThreadsPerThreadgroup, min(64, context.worldCount)))
        encoder.dispatchThreads(
            MTLSize(width: context.worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
        return true
    }
}

/// JIT-compiled `SteelMetalFullStepEncoder` generated from `SteelRefTools` symbolic tracing.
///
/// Advances unconstrained uniform worlds across `steps` substeps inside a single
/// 1-thread-per-world Metal compute dispatch, keeping state in registers across substeps.
public final class SteelMetalCompiledFullStepEncoder: SteelMetalFullStepEncoder {
    public let label: String
    public let metalSource: String
    public let nodeCount: Int
    public let articulationsPerWorld: Int
    public let coordsPerWorld: Int
    public let dofsPerWorld: Int
    private let pipeline: MTLComputePipelineState

    init(
        label: String,
        metalSource: String,
        nodeCount: Int,
        articulationsPerWorld: Int,
        coordsPerWorld: Int,
        dofsPerWorld: Int,
        pipeline: MTLComputePipelineState
    ) {
        self.label = label
        self.metalSource = metalSource
        self.nodeCount = nodeCount
        self.articulationsPerWorld = articulationsPerWorld
        self.coordsPerWorld = coordsPerWorld
        self.dofsPerWorld = dofsPerWorld
        self.pipeline = pipeline
    }

    public func encodeFullStep(
        into command: MTLCommandBuffer,
        context: SteelMetalFullStepContext
    ) throws -> Bool {
        guard !context.hasExternalProducer,
              context.steps > 0,
              context.state.worldCount > 0,
              context.state.coordinatesPerWorld == coordsPerWorld,
              context.state.dofsPerWorld == dofsPerWorld
        else {
            return false
        }
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw SteelMetalRunError.commandEncoderUnavailable
        }
        var params = SteelBakedFullStepParamsGPU(
            worldCount: UInt32(context.state.worldCount),
            steps: UInt32(context.steps),
            totalDofs: UInt32(context.state.worldCount * dofsPerWorld),
            artsPerWorld: UInt32(articulationsPerWorld),
            dt: context.dt,
            gx: context.gravity.x,
            gy: context.gravity.y,
            gz: context.gravity.z,
            hasWorldGravity: context.hasWorldGravity ? 1 : 0)
        encoder.setComputePipelineState(pipeline)
        encoder.setBytes(&params, length: MemoryLayout<SteelBakedFullStepParamsGPU>.stride, index: 0)
        encoder.setBuffer(context.state.coordinates, offset: 0, index: 1)
        encoder.setBuffer(context.state.velocities, offset: 0, index: 2)
        encoder.setBuffer(context.state.controls, offset: 0, index: 3)
        encoder.setBuffer(context.worldGravity, offset: 0, index: 4)
        let tgWidth = max(1, min(pipeline.maxTotalThreadsPerThreadgroup, min(64, context.state.worldCount)))
        encoder.dispatchThreads(
            MTLSize(width: context.state.worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
        encoder.endEncoding()
        return true
    }
}

// MARK: - Codegen Entrypoints

/// Symbolic trace -> Metal shader codegen -> JIT pipeline compiler for `SteelResidentSolver`.
public enum SteelMetalCodegen {
    /// Compile a specialized fused-dynamics Metal encoder for a uniform-world `SteelModel`.
    public static func compileDynamicsEncoder(
        for model: SteelModel,
        options: SteelOptions = SteelOptions(),
        device: MTLDevice,
        world: Int = 0,
        kernelName: String = "steel_baked_dynamics"
    ) throws -> SteelMetalCompiledDynamicsEncoder {
        try validateUniformDynamicsEligibility(model: model, options: options, world: world)
        let cpu = SteelCPUSolver(model: model, options: options)
        guard let tape = cpu.traceWorldMetalDynamics(world: world) else {
            throw SteelConfigurationError.unsupported("failed to trace Metal world dynamics for world \(world)")
        }
        let source = tape.emitMetalDynamicsKernel(kernelName: kernelName)
        guard !source.isEmpty else {
            throw SteelConfigurationError.unsupported("failed to emit Metal dynamics kernel source")
        }
        let pipeline = try compilePipeline(device: device, source: source, kernelName: kernelName)
        let w = model.worldCount
        return SteelMetalCompiledDynamicsEncoder(
            label: kernelName,
            metalSource: source,
            nodeCount: tape.nodeCount,
            articulationsPerWorld: model.articulationCount / w,
            bodiesPerWorld: model.bodyCount / w,
            coordsPerWorld: model.coordCount / w,
            dofsPerWorld: model.dofCount / w,
            pipeline: pipeline)
    }

    /// Compile a specialized fused multi-substep unconstrained Metal rollout encoder for a
    /// uniform-world `SteelModel` without contacts, limits, closures, mimics, or explicit drive rows.
    public static func compileFullStepEncoder(
        for model: SteelModel,
        options: SteelOptions = SteelOptions(),
        device: MTLDevice,
        world: Int = 0,
        kernelName: String = "steel_baked_full_step"
    ) throws -> SteelMetalCompiledFullStepEncoder {
        try validateUniformDynamicsEligibility(model: model, options: options, world: world)
        try validateUnconstrainedFullStepEligibility(model: model, world: world)
        let cpu = SteelCPUSolver(model: model, options: options)
        guard let tape = cpu.traceWorldMetalFullStep(world: world) else {
            throw SteelConfigurationError.unsupported("failed to trace Metal full-step rollout for world \(world)")
        }
        let source = tape.emitMetalFullStepKernel(kernelName: kernelName)
        guard !source.isEmpty else {
            throw SteelConfigurationError.unsupported("failed to emit Metal full-step kernel source")
        }
        let pipeline = try compilePipeline(device: device, source: source, kernelName: kernelName)
        let w = model.worldCount
        return SteelMetalCompiledFullStepEncoder(
            label: kernelName,
            metalSource: source,
            nodeCount: tape.nodeCount,
            articulationsPerWorld: model.articulationCount / w,
            coordsPerWorld: model.coordCount / w,
            dofsPerWorld: model.dofCount / w,
            pipeline: pipeline)
    }

    private static func compilePipeline(
        device: MTLDevice,
        source: String,
        kernelName: String
    ) throws -> MTLComputePipelineState {
        let compileOptions = MTLCompileOptions()
        if #available(macOS 15.0, iOS 18.0, *) {
            compileOptions.mathMode = .fast
        } else {
            compileOptions.fastMathEnabled = true
        }
        let library = try device.makeLibrary(source: source, options: compileOptions)
        guard let function = library.makeFunction(name: kernelName) else {
            throw SteelConfigurationError.unsupported("compiled Metal library missing function '\(kernelName)'")
        }
        return try device.makeComputePipelineState(function: function)
    }

    private static func validateUniformDynamicsEligibility(
        model: SteelModel,
        options: SteelOptions,
        world: Int
    ) throws {
        guard model.worldCount > 0, (0..<model.worldCount).contains(world) else {
            throw SteelConfigurationError.unsupported("world index \(world) out of range for Metal codegen")
        }
        guard model.isUniformWorldLayout else {
            throw SteelConfigurationError.unsupported("Metal world codegen requires a uniform world layout")
        }
        guard model.articulationCount > 0, model.bodyCount > 0, model.dofCount > 0 else {
            throw SteelConfigurationError.unsupported("Metal world codegen requires at least one articulation, body, and DOF")
        }
        guard !model.hasCableJoints else {
            throw SteelConfigurationError.unsupported("Metal world codegen does not support cable joints")
        }
        guard !model.jointDahlTau.contains(where: { $0 > 0 }) && !model.jointDahlEpsMax.contains(where: { $0 > 0 }) else {
            throw SteelConfigurationError.unsupported("Metal world codegen does not support Dahl joint hysteresis")
        }
        guard !model.bodyMotionParameters.contains(where: { $0.w != 0 }) else {
            throw SteelConfigurationError.unsupported("Metal world codegen does not support prescribed kinematic bodies")
        }
        guard model.jointFrictionLoadCoefficient.allSatisfy({ $0 == 0 }) else {
            throw SteelConfigurationError.unsupported("Metal world codegen does not support load-dependent joint friction")
        }
        guard !options.sleepEnabled else {
            throw SteelConfigurationError.unsupported("Metal world codegen does not support island sleeping")
        }
        guard options.speculativeContactGapMax == nil else {
            throw SteelConfigurationError.unsupported("Metal world codegen does not support predictive speculative contact caps")
        }

        let nb = model.bodyCount / model.worldCount
        let nd = model.dofCount / model.worldCount
        let nj = model.jointCount / model.worldCount
        let na = model.articulationCount / model.worldCount
        let nq = model.coordCount / model.worldCount

        // Generated kernels read one gravity vector per world (`worldGravity[w * na]`), so all
        // articulations within each world (including world 0 / single-world scenes) must agree.
        let initArtGrav = model.initialArticulationGravities
        if !initArtGrav.isEmpty && na > 1 {
            for w in 0..<model.worldCount {
                let g0 = initArtGrav[w * na]
                for la in 1..<na where initArtGrav[w * na + la] != g0 {
                    throw SteelConfigurationError.unsupported(
                        "Metal world codegen requires uniform gravity within each world (world \(w) differs)")
                }
            }
        }

        // Verify every world shares identical topology, kinematics, and dynamics parameters
        // with the traced reference `world`.
        if model.worldCount > 1 {
            let aRef = world * na
            let bRef = world * nb
            let jRef = world * nj
            let qRef = world * nq
            let dRef = world * nd
            for w in 0..<model.worldCount where w != world {
                let aOff = w * na
                let bOff = w * nb
                let jOff = w * nj
                let qOff = w * nq
                let dOff = w * nd
                for la in 0..<na {
                    let a0 = aRef + la
                    let aw = aOff + la
                    guard model.articulationDofCount[a0] == model.articulationDofCount[aw],
                          model.articulationRootIsFree[a0] == model.articulationRootIsFree[aw],
                          Int(model.articulationJointStart[a0]) - jRef == Int(model.articulationJointStart[aw]) - jOff,
                          Int(model.articulationDofStart[a0]) - dRef == Int(model.articulationDofStart[aw]) - dOff
                    else {
                        throw SteelConfigurationError.unsupported(
                            "Metal world codegen requires uniform articulation topology across worlds (world \(w) differs)")
                    }
                }
                for b in 0..<nb {
                    let b0 = bRef + b
                    let bw = bOff + b
                    guard model.bodyMass[b0] == model.bodyMass[bw],
                          model.bodyInertia[b0] == model.bodyInertia[bw],
                          model.bodyCom[b0] == model.bodyCom[bw],
                          model.bodyGravityScale[b0] == model.bodyGravityScale[bw],
                          model.bodyMotionParameters[b0] == model.bodyMotionParameters[bw]
                    else {
                        throw SteelConfigurationError.unsupported(
                            "Metal world codegen requires uniform body dynamics across worlds (world \(w) differs)")
                    }
                }
                for j in 0..<nj {
                    let j0 = jRef + j
                    let jw = jOff + j
                    let p0 = Int(model.jointParent[j0])
                    let pw = Int(model.jointParent[jw])
                    let anc0 = Int(model.jointAncestor[j0])
                    let ancw = Int(model.jointAncestor[jw])
                    let parentsMatch = (p0 < 0 && pw < 0) || (p0 >= 0 && pw >= 0 && (p0 - bRef) == (pw - bOff))
                    let ancestorsMatch = (anc0 < 0 && ancw < 0) || (anc0 >= 0 && ancw >= 0 && (anc0 - jRef) == (ancw - jOff))
                    guard model.jointType[j0] == model.jointType[jw],
                          parentsMatch,
                          Int(model.jointChild[j0]) - bRef == Int(model.jointChild[jw]) - bOff,
                          ancestorsMatch,
                          Int(model.jointQStart[j0]) - qRef == Int(model.jointQStart[jw]) - qOff,
                          Int(model.jointQdStart[j0]) - dRef == Int(model.jointQdStart[jw]) - dOff,
                          model.jointD6LinearDofCount[j0] == model.jointD6LinearDofCount[jw],
                          model.jointXp[j0] == model.jointXp[jw],
                          model.jointXc[j0] == model.jointXc[jw],
                          model.jointAxis[j0] == model.jointAxis[jw]
                    else {
                        throw SteelConfigurationError.unsupported(
                            "Metal world codegen requires uniform joint kinematics across worlds (world \(w) differs)")
                    }
                }
                for d in 0..<nd {
                    let d0 = dRef + d
                    let dw = dOff + d
                    guard model.jointDofAxis[d0] == model.jointDofAxis[dw],
                          model.armature[d0] == model.armature[dw],
                          model.targetKe[d0] == model.targetKe[dw],
                          model.targetKd[d0] == model.targetKd[dw],
                          model.passiveStiffness[d0] == model.passiveStiffness[dw],
                          model.passiveDamping[d0] == model.passiveDamping[dw],
                          model.springReference[d0] == model.springReference[dw],
                          model.effortLimit[d0] == model.effortLimit[dw],
                          model.clampsExplicitDriveEffort[d0] == model.clampsExplicitDriveEffort[dw],
                          model.velocityLimit[d0] == model.velocityLimit[dw]
                    else {
                        throw SteelConfigurationError.unsupported(
                            "Metal world codegen requires uniform DOF parameters across worlds (world \(w) differs)")
                    }
                }
            }
        }
    }

    private static func validateUnconstrainedFullStepEligibility(
        model: SteelModel,
        world: Int
    ) throws {
        _ = world
        guard model.closureBodyA.isEmpty else {
            throw SteelConfigurationError.unsupported("Metal full-step codegen does not support loop closures")
        }
        guard model.mimicConstraints.isEmpty else {
            throw SteelConfigurationError.unsupported("Metal full-step codegen does not support mimic constraints")
        }
        guard model.kinematicRotations.isEmpty else {
            throw SteelConfigurationError.unsupported("Metal full-step codegen does not support kinematic rotations")
        }
        guard model.contactBodyOfShape.isEmpty else {
            throw SteelConfigurationError.unsupported(
                "Metal full-step codegen does not support external collision shapes; use injectCompiledDynamics() instead")
        }
        let nb = model.bodyCount / model.worldCount
        let nd = model.dofCount / model.worldCount
        for w in 0..<model.worldCount {
            let bStart = w * nb
            let collidingLocals = (0..<nb).filter { model.bodyShape[bStart + $0] != .none }
            if !collidingLocals.isEmpty {
                if model.groundEnabled {
                    throw SteelConfigurationError.unsupported(
                        "Metal full-step codegen requires no active ground contacts; use injectCompiledDynamics() instead")
                }
                if !model.staticShapes.isEmpty {
                    throw SteelConfigurationError.unsupported(
                        "Metal full-step codegen requires no static collider contacts; use injectCompiledDynamics() instead")
                }
                if collidingLocals.count > 1 {
                    for i in 0..<collidingLocals.count {
                        for j in (i + 1)..<collidingLocals.count {
                            let a = collidingLocals[i]
                            let b = collidingLocals[j]
                            let keyLocal = (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
                            let ga = bStart + a
                            let gb = bStart + b
                            let keyGlobal = (UInt64(min(ga, gb)) << 32) | UInt64(max(ga, gb))
                            let excluded = model.collisionExcludedIsGlobal
                                ? model.collisionExcluded.contains(keyGlobal)
                                : model.collisionExcluded.contains(keyLocal)
                            if !excluded {
                                throw SteelConfigurationError.unsupported(
                                    "Metal full-step codegen requires no dynamic body-body contacts; use injectCompiledDynamics() instead")
                            }
                        }
                    }
                }
            }
            for b in 0..<nb {
                let limits = model.bodySpeedLimits[bStart + b]
                if limits.x > 0 || limits.y > 0 {
                    throw SteelConfigurationError.unsupported(
                        "Metal full-step codegen does not support body speed limits; use injectCompiledDynamics() instead")
                }
            }
            let dStart = w * nd
            for d in dStart..<(dStart + nd) {
                if model.limitLower[d].isFinite || model.limitUpper[d].isFinite {
                    throw SteelConfigurationError.unsupported(
                        "Metal full-step codegen does not support joint limits; use injectCompiledDynamics() instead")
                }
                if model.velocityLimit[d] > 0 && model.velocityLimit[d].isFinite {
                    throw SteelConfigurationError.unsupported(
                        "Metal full-step codegen does not support joint velocity limits; use injectCompiledDynamics() instead")
                }
                if model.jointFriction[d] > 0 {
                    throw SteelConfigurationError.unsupported(
                        "Metal full-step codegen does not support dry joint friction; use injectCompiledDynamics() instead")
                }
                if (model.targetKe[d] > 0 || model.targetKd[d] > 0),
                   !model.clampsExplicitDriveEffort[d],
                   model.effortLimit[d] > 0 && model.effortLimit[d].isFinite
                {
                    throw SteelConfigurationError.unsupported(
                        "Metal full-step codegen does not support explicit bounded drive rows; use injectCompiledDynamics() instead")
                }
            }
        }
    }
}

// MARK: - SteelResidentSolver Convenience Injection

extension SteelResidentSolver {
    /// Trace and JIT-compile a specialized 1-thread-per-world Metal dynamics kernel from this
    /// solver's live model and options, and install it on the active Metal pipeline.
    ///
    /// Subsequent live model edits or dynamics-option changes automatically invalidate the
    /// compiled kernel and fall back to the general Metal dynamics pipeline until re-injected.
    @discardableResult
    public func injectCompiledDynamics(
        world: Int = 0,
        kernelName: String = "steel_baked_dynamics"
    ) throws -> SteelMetalCompiledDynamicsEncoder {
        guard !observables.contains(.bodyParentForce) else {
            throw SteelConfigurationError.unsupported(
                "Metal compiled dynamics does not support .bodyParentForce observables")
        }
        let encoder = try SteelMetalCodegen.compileDynamicsEncoder(
            for: model, options: options, device: device, world: world, kernelName: kernelName)
        let currentStamp = SteelMetalDynamicsOptionsStamp(options: options)
        let preservedFullStep: (any SteelMetalFullStepEncoder)?
        if let existing = specializationHooks,
           existing.expectedModelRevision == modelRevision,
           existing.expectedDynamicsOptions == currentStamp
        {
            preservedFullStep = existing.fullStepEncoder
        } else {
            preservedFullStep = nil
        }
        try setSpecializationHooks(SteelMetalSpecializationHooks(
            dynamicsEncoder: encoder,
            fullStepEncoder: preservedFullStep,
            expectedModelRevision: modelRevision,
            expectedDynamicsOptions: currentStamp))
        return encoder
    }

    /// Trace and JIT-compile a specialized 1-thread-per-world Metal multi-substep rollout kernel
    /// for an unconstrained uniform-world model and install it on this resident solver.
    ///
    /// Subsequent live model edits or dynamics-option changes automatically invalidate the
    /// compiled kernel and fall back to the general Metal substep loop until re-injected.
    @discardableResult
    public func injectCompiledFullStep(
        world: Int = 0,
        kernelName: String = "steel_baked_full_step"
    ) throws -> SteelMetalCompiledFullStepEncoder {
        guard !hasExternalContactProducer else {
            throw SteelConfigurationError.unsupported(
                "Metal compiled full-step rollout does not support external contact producers; use injectCompiledDynamics() instead")
        }
        guard observables.isEmpty else {
            throw SteelConfigurationError.unsupported(
                "Metal compiled full-step rollout does not support solver observables; use injectCompiledDynamics() instead")
        }
        let encoder = try SteelMetalCodegen.compileFullStepEncoder(
            for: model, options: options, device: device, world: world, kernelName: kernelName)
        let currentStamp = SteelMetalDynamicsOptionsStamp(options: options)
        let preservedDynamics: (any SteelMetalDynamicsEncoder)?
        if let existing = specializationHooks,
           existing.expectedModelRevision == modelRevision,
           existing.expectedDynamicsOptions == currentStamp
        {
            preservedDynamics = existing.dynamicsEncoder
        } else {
            preservedDynamics = nil
        }
        try setSpecializationHooks(SteelMetalSpecializationHooks(
            dynamicsEncoder: preservedDynamics,
            fullStepEncoder: encoder,
            expectedModelRevision: modelRevision,
            expectedDynamicsOptions: currentStamp))
        return encoder
    }
}
