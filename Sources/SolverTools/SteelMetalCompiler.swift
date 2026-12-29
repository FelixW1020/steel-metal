// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import Solver
import simd

/// Mode selection for `SteelMetalSolver.compile(options:)`.
public enum SteelCompilationMode: Sendable, Hashable {
    /// Let the profitability cost model choose between full-step, drop-in dynamics, or general fallback.
    case automatic
    /// Force contact-free 1-thread-per-world fused full-step compilation.
    case fullStep
    /// Force drop-in 1-thread-per-world dynamics stage compilation (`steel_dynamics` + mass factor).
    case dynamicsStage
    /// Disable compiled hooks and run the general solver path.
    case disabled
}

/// Options for compiling and differentially verifying specialized Metal kernels on `SteelMetalSolver`.
public struct SteelCompilationOptions: Sendable {
    public var mode: SteelCompilationMode
    public var bakeConfig: SteelBakeConfig
    /// Run a 1-step differential check at `W = 1` against `SteelRef` before activating the hook.
    public var verifyOnFirstBake: Bool
    /// Maximum allowed absolute error on `(q, qd)` during the differential verification gate.
    public var verifyTolerance: Float
    /// Time step used for the differential verification gate.
    public var verifyDT: Float
    /// Optional directory for persistent `MTLBinaryArchive` storage (`nil` uses the shared cache dir).
    public var cacheDirectory: URL?
    /// When `true`, a failed verification gate leaves the general solver active instead of throwing.
    public var allowFallbackOnVerificationFailure: Bool
    /// Optional cache instance (`nil` uses `SteelMetalBinaryCache.shared`).
    public var binaryCache: SteelMetalBinaryCache?

    public init(
        mode: SteelCompilationMode = .automatic,
        bakeConfig: SteelBakeConfig = SteelBakeConfig(),
        verifyOnFirstBake: Bool = true,
        verifyTolerance: Float = 2e-3,
        verifyDT: Float = 1.0 / 240.0,
        cacheDirectory: URL? = nil,
        allowFallbackOnVerificationFailure: Bool = true,
        binaryCache: SteelMetalBinaryCache? = nil
    ) {
        self.mode = mode
        self.bakeConfig = bakeConfig
        self.verifyOnFirstBake = verifyOnFirstBake
        self.verifyTolerance = verifyTolerance
        self.verifyDT = verifyDT
        self.cacheDirectory = cacheDirectory
        self.allowFallbackOnVerificationFailure = allowFallbackOnVerificationFailure
        self.binaryCache = binaryCache
    }
}

/// Diagnostic report returned by `SteelMetalSolver.compile(options:)`.
public struct SteelCompilationReport: Sendable {
    public let strategy: SteelCompilationStrategy
    public let injected: Bool
    public let cacheHash: UInt64
    public let fromMemoryCache: Bool
    public let fromBinaryArchive: Bool
    public let traceSeconds: Double
    public let compileSeconds: Double
    public let stats: SteelTraceTapeStats?
    public let verificationPassed: Bool?
    public let verificationMaxError: Float?
    public let rationale: String
}

/// Errors thrown by `SteelMetalSolver.compile(options:)` when fallback is disabled.
public enum SteelCompilationError: Error, CustomStringConvertible {
    case unsupportedModel(String)
    case traceFailed(String)
    case verificationFailed(maxError: Float, tolerance: Float)

    public var description: String {
        switch self {
        case .unsupportedModel(let msg): return "SteelMetalCompiler unsupported model: \(msg)"
        case .traceFailed(let msg): return "SteelMetalCompiler trace failed: \(msg)"
        case .verificationFailed(let err, let tol):
            return "SteelMetalCompiler differential verification failed (maxError=\(err) > tol=\(tol))"
        }
    }
}

// GPU parameter structs matching the MSL emitted by `trace_and_codegen.cpp`.
private struct BakedStepParamsGPU {
    var worldCount: UInt32
    var substeps: UInt32
    var ctrlPerWorld: UInt32
    var dt: Float
    var gx: Float
    var gy: Float
    var gz: Float
    var iterations: UInt32
}

/// Compiled `SteelMetalFullStepEncoder` wrapping a `<prefix>_solver_full_step` Metal kernel
/// emitted by `SteelTraceTape.emitMetalWorldStep`. Supports contact-free constrained worlds
/// (joint limits, drives, velocity limits, rolled PGS) directly inside `SteelResidentSolver.run(...)`.
public final class SteelMetalCompiledSolverFullStepEncoder: SteelMetalFullStepEncoder {
    public let label: String
    public let metalSource: String
    public let rolledPGS: Bool
    public let coordsPerWorld: Int
    public let dofsPerWorld: Int
    public let bakedRevision: Int
    public let bakedOptionsStamp: SteelMetalFullStepOptionsStamp
    private let pipeline: MTLComputePipelineState

    public init(
        label: String,
        pipeline: MTLComputePipelineState,
        coordsPerWorld: Int,
        dofsPerWorld: Int,
        bakedRevision: Int,
        bakedOptionsStamp: SteelMetalFullStepOptionsStamp,
        metalSource: String,
        rolledPGS: Bool
    ) {
        self.label = label
        self.pipeline = pipeline
        self.coordsPerWorld = coordsPerWorld
        self.dofsPerWorld = dofsPerWorld
        self.bakedRevision = bakedRevision
        self.bakedOptionsStamp = bakedOptionsStamp
        self.metalSource = metalSource
        self.rolledPGS = rolledPGS
    }

    public func encodeFullStep(
        into command: MTLCommandBuffer,
        context: SteelMetalFullStepContext
    ) throws -> Bool {
        guard context.steps > 0,
              !context.hasWorldGravity,
              !context.hasExternalProducer,
              context.state.worldCount > 0,
              context.state.coordinatesPerWorld == coordsPerWorld,
              context.state.dofsPerWorld == dofsPerWorld,
              context.modelRevision == bakedRevision,
              SteelMetalFullStepOptionsStamp(options: context.options) == bakedOptionsStamp
        else {
            return false
        }
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw SteelMetalRunError.commandEncoderUnavailable
        }
        var params = BakedStepParamsGPU(
            worldCount: UInt32(context.state.worldCount),
            substeps: UInt32(context.steps),
            ctrlPerWorld: 1,
            dt: context.dt,
            gx: context.gravity.x,
            gy: context.gravity.y,
            gz: context.gravity.z,
            iterations: UInt32(context.options.iterations))
        encoder.setComputePipelineState(pipeline)
        encoder.setBytes(&params, length: MemoryLayout<BakedStepParamsGPU>.stride, index: 0)
        encoder.setBuffer(context.state.coordinates, offset: 0, index: 1)
        encoder.setBuffer(context.state.velocities, offset: 0, index: 2)
        encoder.setBuffer(context.state.controls, offset: 0, index: 3)
        let tg = max(1, min(pipeline.maxTotalThreadsPerThreadgroup, min(256, context.state.worldCount)))
        encoder.dispatchThreads(
            MTLSize(width: context.state.worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        encoder.endEncoding()
        return true
    }
}

func steelMaxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
    guard a.count == b.count else { return .infinity }
    var m: Float = 0
    for i in 0..<a.count {
        let d = abs(a[i] - b[i])
        if !d.isFinite { return .infinity }
        if d > m { m = d }
    }
    return m
}

private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
    steelMaxAbsDiff(a, b)
}

private func readBufferFloats(_ buffer: MTLBuffer, count: Int) -> [Float]? {
    guard count >= 0 else { return nil }
    if count == 0 { return [] }
    let available = buffer.length / MemoryLayout<Float>.stride
    guard count <= available else { return nil }
    let ptr = buffer.contents().assumingMemoryBound(to: Float.self)
    return Array(UnsafeBufferPointer(start: ptr, count: count))
}

private func maxFactorDiff(
    refL: MTLBuffer,
    testL: MTLBuffer,
    artLStart: [Int],
    artDofCount: [Int32]
) -> Float {
    let refPtr = refL.contents().assumingMemoryBound(to: Float.self)
    let testPtr = testL.contents().assumingMemoryBound(to: Float.self)
    let refCap = refL.length / MemoryLayout<Float>.stride
    let testCap = testL.length / MemoryLayout<Float>.stride
    guard artLStart.count == artDofCount.count else { return .infinity }
    var worst: Float = 0
    for a in 0..<artDofCount.count {
        let base = artLStart[a]
        let n = Int(artDofCount[a])
        guard base >= 0, base + n * n <= refCap, base + n * n <= testCap else {
            return .infinity
        }
        for r in 0..<n {
            for c in 0...r {
                let idx = base + r * n + c
                let aVal = refPtr[idx]
                let bVal = testPtr[idx]
                if !aVal.isFinite || !bVal.isFinite { return .infinity }
                let scale = max(Float(1), max(abs(aVal), abs(bVal)))
                let d = abs(aVal - bVal) / scale
                if d > worst { worst = d }
            }
        }
    }
    return worst
}

/// Validate that every world shares identical topology, kinematics, inertial/DOF parameters,
/// and per-articulation gravity with world 0 so a single world-0 compiled kernel is exact
/// across the entire batch.
func steelValidateUniformWorldParameters(model: SteelModel) -> String? {
    let worlds = model.worldCount
    guard worlds > 0 else { return "model has zero worlds" }
    guard model.isUniformWorldLayout else {
        return "compiled Metal kernels require a uniform world layout"
    }
    guard model.articulationCount > 0, model.bodyCount > 0, model.dofCount > 0, model.coordCount > 0 else {
        return "compiled Metal kernels require at least one articulation, body, coordinate, and DOF"
    }
    guard model.articulationCount % worlds == 0,
          model.bodyCount % worlds == 0,
          model.jointCount % worlds == 0,
          model.coordCount % worlds == 0,
          model.dofCount % worlds == 0
    else {
        return "model entity counts are not divisible by worldCount"
    }

    let na = model.articulationCount / worlds
    let nb = model.bodyCount / worlds
    let nj = model.jointCount / worlds
    let nq = model.coordCount / worlds
    let nd = model.dofCount / worlds
    guard na > 0, nb > 0, nj > 0, nq > 0, nd > 0 else {
        return "compiled Metal kernels require non-empty worlds"
    }

    for w in 0...worlds {
        guard Int(model.worldArticulationStart[w]) == w * na,
              Int(model.worldBodyStart[w]) == w * nb,
              Int(model.worldJointStart[w]) == w * nj,
              Int(model.worldCoordStart[w]) == w * nq,
              Int(model.worldDofStart[w]) == w * nd
        else {
            return "non-uniform world CSR offsets at world \(w)"
        }
    }

    let initArtGrav = model.initialArticulationGravities
    if !initArtGrav.isEmpty {
        guard initArtGrav.count == model.articulationCount else {
            return "initialArticulationGravities length mismatch"
        }
        let gRef = initArtGrav[0]
        for w in 0..<worlds {
            let gWorld = initArtGrav[w * na]
            if na > 1 {
                for la in 1..<na where initArtGrav[w * na + la] != gWorld {
                    return "compiled Metal kernels require uniform gravity within each world (world \(w) differs)"
                }
            }
            if w > 0 && gWorld != gRef {
                return "compiled Metal kernels require uniform authored gravity across worlds (world \(w) differs)"
            }
        }
    }

    guard worlds > 1 else { return nil }

    for w in 1..<worlds {
        let aOff = w * na
        let bOff = w * nb
        let jOff = w * nj
        let qOff = w * nq
        let dOff = w * nd

        for la in 0..<na {
            let aw = aOff + la
            guard model.articulationDofCount[la] == model.articulationDofCount[aw],
                  model.articulationRootIsFree[la] == model.articulationRootIsFree[aw],
                  Int(model.articulationJointStart[la]) == Int(model.articulationJointStart[aw]) - jOff,
                  Int(model.articulationJointStart[la + 1]) - Int(model.articulationJointStart[la])
                      == Int(model.articulationJointStart[aw + 1]) - Int(model.articulationJointStart[aw]),
                  Int(model.articulationDofStart[la]) == Int(model.articulationDofStart[aw]) - dOff
            else {
                return "compiled Metal kernels require uniform articulation topology across worlds (world \(w) differs)"
            }
        }

        for b in 0..<nb {
            let bw = bOff + b
            guard model.bodyMass[b] == model.bodyMass[bw],
                  model.bodyInertia[b] == model.bodyInertia[bw],
                  model.bodyCom[b] == model.bodyCom[bw],
                  model.bodyGravityScale[b] == model.bodyGravityScale[bw],
                  model.bodyMotionParameters[b] == model.bodyMotionParameters[bw],
                  model.bodySpeedLimits[b] == model.bodySpeedLimits[bw]
            else {
                return "compiled Metal kernels require uniform body dynamics across worlds (world \(w), body \(b) differs)"
            }
        }

        for j in 0..<nj {
            let jw = jOff + j
            let p0 = Int(model.jointParent[j])
            let pw = Int(model.jointParent[jw])
            let anc0 = Int(model.jointAncestor[j])
            let ancw = Int(model.jointAncestor[jw])
            let parentsMatch = (p0 < 0 && pw < 0) || (p0 >= 0 && pw >= 0 && p0 == pw - bOff)
            let ancestorsMatch = (anc0 < 0 && ancw < 0) || (anc0 >= 0 && ancw >= 0 && anc0 == ancw - jOff)
            guard model.jointType[j] == model.jointType[jw],
                  parentsMatch,
                  Int(model.jointChild[j]) == Int(model.jointChild[jw]) - bOff,
                  ancestorsMatch,
                  Int(model.jointQStart[j]) == Int(model.jointQStart[jw]) - qOff,
                  Int(model.jointQStart[j + 1]) - Int(model.jointQStart[j])
                      == Int(model.jointQStart[jw + 1]) - Int(model.jointQStart[jw]),
                  Int(model.jointQdStart[j]) == Int(model.jointQdStart[jw]) - dOff,
                  Int(model.jointQdStart[j + 1]) - Int(model.jointQdStart[j])
                      == Int(model.jointQdStart[jw + 1]) - Int(model.jointQdStart[jw]),
                  model.jointD6LinearDofCount[j] == model.jointD6LinearDofCount[jw],
                  model.jointXp[j] == model.jointXp[jw],
                  model.jointXc[j] == model.jointXc[jw],
                  model.jointAxis[j] == model.jointAxis[jw]
            else {
                return "compiled Metal kernels require uniform joint kinematics across worlds (world \(w), joint \(j) differs)"
            }
        }

        for d in 0..<nd {
            let dw = dOff + d
            guard model.jointDofAxis[d] == model.jointDofAxis[dw],
                  model.solveAxis(d) == model.solveAxis(dw),
                  model.armature[d] == model.armature[dw],
                  model.targetKe[d] == model.targetKe[dw],
                  model.targetKd[d] == model.targetKd[dw],
                  model.passiveStiffness[d] == model.passiveStiffness[dw],
                  model.passiveDamping[d] == model.passiveDamping[dw],
                  model.springReference[d] == model.springReference[dw],
                  model.effortLimit[d] == model.effortLimit[dw],
                  model.clampsExplicitDriveEffort[d] == model.clampsExplicitDriveEffort[dw],
                  model.limitLower[d] == model.limitLower[dw],
                  model.limitUpper[d] == model.limitUpper[dw],
                  model.velocityLimit[d] == model.velocityLimit[dw],
                  model.jointFriction[d] == model.jointFriction[dw],
                  model.jointFrictionLoadCoefficient[d] == model.jointFrictionLoadCoefficient[dw]
            else {
                return "compiled Metal kernels require uniform DOF parameters across worlds (world \(w), dof \(d) differs)"
            }
        }
    }

    return nil
}

/// Build a single-world `SteelModel` slice from World 0 of a uniform multi-world model
/// so tracing and `W = 1` differential verification stay sub-millisecond at any batch size.
func steelExtractWorldZeroModel(from model: SteelModel) -> SteelModel? {
    guard model.worldCount > 0 else { return nil }
    if model.worldCount == 1 { return model }
    guard model.isUniformWorldLayout else { return nil }

    let a0 = Int(model.worldArticulationStart[0])
    let a1 = Int(model.worldArticulationStart[1])
    let artsPerWorld = a1 - a0
    guard artsPerWorld > 0 else { return nil }

    var arts: [SteelArticulation] = []
    arts.reserveCapacity(artsPerWorld)
    for a in a0..<a1 {
        let j0 = Int(model.articulationJointStart[a])
        let j1 = Int(model.articulationJointStart[a + 1])
        let nb = j1 - j0
        guard nb > 0 else { return nil }
        var bodies: [SteelBody] = []
        bodies.reserveCapacity(nb)
        var joints: [SteelJoint] = []
        joints.reserveCapacity(nb)

        var bodyToLocal: [Int: Int] = [:]
        for lj in 0..<nb {
            let j = j0 + lj
            let c = Int(model.jointChild[j])
            bodyToLocal[c] = lj
        }
        for lj in 0..<nb {
            let j = j0 + lj
            let c = Int(model.jointChild[j])
            var body = SteelBody(
                mass: model.bodyMass[c],
                inertia: model.bodyInertia[c],
                com: model.bodyCom[c],
                shape: model.bodyShape[c],
                friction: model.bodyFriction[c],
                restitution: model.bodyRestitution[c],
                gravityScale: model.bodyGravityScale[c])
            if c < model.bodyMotionParameters.count {
                let mp = model.bodyMotionParameters[c]
                body.angularDamping = mp.x
                body.linearDamping = mp.y
                body.maxDepenetrationSpeed = mp.z
                body.kinematic = mp.w != 0
            }
            if c < model.bodySpeedLimits.count {
                body.maxLinearSpeed = model.bodySpeedLimits[c].x
                body.maxAngularSpeed = model.bodySpeedLimits[c].y
            }
            if c < model.bodyAngularFriction.count {
                body.torsionalFriction = model.bodyAngularFriction[c].x
                body.rollingFriction = model.bodyAngularFriction[c].y
            }
            if c < model.bodyTorsionRadius.count {
                body.minTorsionalPatchRadius = model.bodyTorsionRadius[c]
            }
            bodies.append(body)

            let jType = SteelJointType(rawValue: model.jointType[j]) ?? .revolute
            let pGlobal = Int(model.jointParent[j])
            let pLocal: Int
            if pGlobal >= 0 {
                guard let mapped = bodyToLocal[pGlobal], mapped < lj else { return nil }
                pLocal = mapped
            } else {
                pLocal = -1
            }
            let ds = Int(model.jointQdStart[j])
            let de = Int(model.jointQdStart[j + 1])
            let nd = de - ds

            let d6Axes: [F3] = (jType == .d6) ? (ds..<de).map { model.jointDofAxis[$0] } : []
            let d6Lin: Int = (jType == .d6) ? Int(model.jointD6LinearDofCount[j]) : 0
            let safeAxis = simd_length_squared(model.jointAxis[j]) > 0 ? model.jointAxis[j] : F3(0, 0, 1)

            var joint = SteelJoint(
                type: jType,
                parent: Int32(pLocal),
                child: Int32(lj),
                parentAnchor: model.jointXp[j],
                childAnchor: model.jointXc[j],
                axis: safeAxis,
                armature: nd > 0 ? model.armature[ds] : 0,
                d6Axes: d6Axes,
                d6LinearDofCount: d6Lin)
            if nd == 1 {
                joint.targetKe = model.targetKe[ds]
                joint.targetKd = model.targetKd[ds]
                joint.passiveStiffness = model.passiveStiffness[ds]
                joint.passiveDamping = model.passiveDamping[ds]
                joint.springReference = model.springReference[ds]
                joint.effortLimit = model.effortLimit[ds]
                joint.clampsExplicitDriveEffort = model.clampsExplicitDriveEffort[ds]
                joint.velocityLimit = model.velocityLimit[ds]
                joint.limitLower = model.limitLower[ds]
                joint.limitUpper = model.limitUpper[ds]
                joint.friction = model.jointFriction[ds]
                joint.frictionLoadCoefficient = model.jointFrictionLoadCoefficient[ds]
            }
            joints.append(joint)
        }
        arts.append(SteelArticulation(bodies: bodies, joints: joints))
    }

    var single = SteelModel(
        articulations: arts,
        worlds: 1,
        gravity: model.gravity,
        allowWorldRootForest: true)

    single.authoredLinearDamping = model.authoredLinearDamping
    single.authoredAngularDamping = model.authoredAngularDamping
    single.groundEnabled = model.groundEnabled
    single.groundFriction = model.groundFriction
    single.groundRestitution = model.groundRestitution
    single.groundAngularFriction = model.groundAngularFriction
    single.groundAdhesion = model.groundAdhesion
    single.groundTorsionRadius = model.groundTorsionRadius
    single.groundContactGap = model.groundContactGap

    single.staticShapes = model.staticShapes
    single.staticPoses = model.staticPoses
    single.staticFriction = model.staticFriction
    single.staticRestitution = model.staticRestitution
    single.staticAngularFriction = model.staticAngularFriction
    single.staticContactGaps = model.staticContactGaps
    single.staticAdhesion = model.staticAdhesion
    single.staticTorsionRadius = model.staticTorsionRadius

    let nq0 = Int(model.worldCoordStart[1] - model.worldCoordStart[0])
    let nd0 = Int(model.worldDofStart[1] - model.worldDofStart[0])
    let nb0 = Int(model.worldBodyStart[1] - model.worldBodyStart[0])
    let nj0 = Int(model.worldJointStart[1] - model.worldJointStart[0])
    guard single.coordCount == nq0,
          single.dofCount == nd0,
          single.bodyCount == nb0,
          single.jointCount == nj0
    else {
        return nil
    }

    single.initialQ = Array(model.initialQ[0..<nq0])
    single.initialQd = Array(model.initialQd[0..<nd0])
    single.initialTargetPos = Array(model.initialTargetPos[0..<nd0])
    single.initialTargetVel = Array(model.initialTargetVel[0..<nd0])

    single.jointXp = Array(model.jointXp[0..<nj0])
    single.jointXc = Array(model.jointXc[0..<nj0])
    single.jointAxis = Array(model.jointAxis[0..<nj0])
    single.jointDofAxis = Array(model.jointDofAxis[0..<nd0])
    if model.solveDofAxes.count >= nd0 {
        single.solveDofAxes = Array(model.solveDofAxes[0..<nd0])
    }

    single.armature = Array(model.armature[0..<nd0])
    single.targetKe = Array(model.targetKe[0..<nd0])
    single.targetKd = Array(model.targetKd[0..<nd0])
    single.passiveStiffness = Array(model.passiveStiffness[0..<nd0])
    single.passiveDamping = Array(model.passiveDamping[0..<nd0])
    single.springReference = Array(model.springReference[0..<nd0])
    single.effortLimit = Array(model.effortLimit[0..<nd0])
    single.clampsExplicitDriveEffort = Array(model.clampsExplicitDriveEffort[0..<nd0])
    single.limitLower = Array(model.limitLower[0..<nd0])
    single.limitUpper = Array(model.limitUpper[0..<nd0])
    single.velocityLimit = Array(model.velocityLimit[0..<nd0])
    single.jointFriction = Array(model.jointFriction[0..<nd0])
    single.jointFrictionLoadCoefficient = Array(model.jointFrictionLoadCoefficient[0..<nd0])

    single.bodyMotionParameters = Array(model.bodyMotionParameters[0..<nb0])
    single.bodySpeedLimits = Array(model.bodySpeedLimits[0..<nb0])
    single.bodyAngularFriction = model.bodyAngularFriction.count >= nb0
        ? Array(model.bodyAngularFriction[0..<nb0]) : []
    single.bodyTorsionRadius = model.bodyTorsionRadius.count >= nb0
        ? Array(model.bodyTorsionRadius[0..<nb0]) : []
    single.bodyContactGaps = model.bodyContactGaps.count >= nb0
        ? Array(model.bodyContactGaps[0..<nb0]) : []
    single.bodyAdhesion = model.bodyAdhesion.count >= nb0
        ? Array(model.bodyAdhesion[0..<nb0]) : []
    if model.nonCollidingPatchRadii.count >= nb0 {
        single.nonCollidingPatchRadii = Array(model.nonCollidingPatchRadii[0..<nb0])
    }
    single.builtinAngularMaterial = model.builtinAngularMaterial.filter { $0.key < nb0 }

    // Filter collision exclusions to world-0 body indices (world 0 always occupies body range 0..<nb0).
    single.collisionExcluded = Set(model.collisionExcluded.filter { key in
        let lo = Int(key >> 32)
        let hi = Int(key & 0xffff_ffff)
        return lo >= 0 && lo < nb0 && hi >= 0 && hi < nb0
    })
    single.collisionExcludedStatic = Set(model.collisionExcludedStatic.filter { key in
        let body = Int(key >> 32)
        return body >= 0 && body < nb0
    })
    single.collisionExcludedIsGlobal = false

    if !model.mimicConstraints.isEmpty {
        single.mimicConstraints = model.mimicConstraints.filter { m in
            m.followerDof >= 0 && m.followerDof < nd0
                && m.leaderDof >= 0 && m.leaderDof < nd0
                && m.followerCoordinate >= 0 && m.followerCoordinate < nq0
                && m.leaderCoordinate >= 0 && m.leaderCoordinate < nq0
        }
    }

    let initArtGrav = model.initialArticulationGravities
    if initArtGrav.count >= artsPerWorld {
        single.gravity = initArtGrav[0]
    }
    return single
}

extension SteelMetalSolver {
    /// Remove any compiled Metal hooks and restore the general solver path.
    public func clearCompiledHooks() {
        compiledFullStepHook = nil
        specializationHooks = nil
    }

    private func commonCompilationIneligibilityReason() -> String? {
        if isHeterogeneousWorlds {
            return "heterogeneous worlds use the general solver"
        }
        if model.hasCableJoints {
            return "cable joints use the general solver"
        }
        if model.hasDahlHysteresis {
            return "Dahl hysteresis uses the general solver"
        }
        if !model.kinematicRotations.isEmpty {
            return "kinematic rotations use the general solver"
        }
        if hasPrescribedMotion || model.bodyMotionParameters.contains(where: { $0.w != 0 }) {
            return "prescribed kinematic motion uses the general solver"
        }
        if options.sleepEnabled || hadSleepEnabledDuringRun {
            return "island sleeping uses the general solver"
        }
        if hasRodTree {
            return "RodTree fast path uses the general solver"
        }
        if hasClosureMotion {
            return "closure rotor motion uses the general solver"
        }
        if usesBodyWrenches {
            return "external body wrenches use the general solver"
        }
        if hasRecordingTape {
            return "backward tape recording uses the general solver"
        }
        if !articulationActive.allSatisfy({ $0 }) || !bodyActive.allSatisfy({ $0 }) {
            return "inactive bodies or articulations use the general solver"
        }
        if let uniformityReason = steelValidateUniformWorldParameters(model: model) {
            return uniformityReason
        }
        return nil
    }

    private func fullStepIneligibilityReason(hasContacts: Bool, hasExternalProducer: Bool) -> String? {
        if hasExternalProducer {
            return "full-step compilation does not support external contact producers"
        }
        if hasContacts {
            return "full-step compilation requires a contact-free model"
        }
        if !model.closureBodyA.isEmpty {
            return "full-step compilation does not support loop closures"
        }
        if !model.mimicConstraints.isEmpty {
            var dofToArt = [Int](repeating: -1, count: model.dofCount)
            for a in 0..<model.articulationCount {
                let d0 = Int(model.articulationDofStart[a])
                let ndA = Int(model.articulationDofCount[a])
                for d in d0..<(d0 + ndA) where d >= 0 && d < model.dofCount {
                    dofToArt[d] = a
                }
            }
            for mimic in model.mimicConstraints where mimic.enabled {
                guard mimic.followerDof >= 0, mimic.followerDof < model.dofCount,
                      mimic.leaderDof >= 0, mimic.leaderDof < model.dofCount,
                      mimic.followerDof != mimic.leaderDof,
                      dofToArt[mimic.followerDof] >= 0,
                      dofToArt[mimic.followerDof] == dofToArt[mimic.leaderDof]
                else {
                    return "full-step compilation only supports same-articulation mimic constraints"
                }
            }
            if model.worldCount > 1 {
                let worlds = model.worldCount
                let ndPerW = model.dofCount / worlds
                let nqPerW = model.coordCount / worlds
                let w0Mimics = model.mimicConstraints.filter {
                    $0.followerDof >= 0 && $0.followerDof < ndPerW
                }
                guard model.mimicConstraints.count == w0Mimics.count * worlds else {
                    return "full-step compilation requires uniform mimic constraints across worlds"
                }
                for w in 1..<worlds {
                    let wMimics = model.mimicConstraints.filter {
                        $0.followerDof >= w * ndPerW && $0.followerDof < (w + 1) * ndPerW
                    }
                    guard wMimics.count == w0Mimics.count else {
                        return "full-step compilation requires uniform mimic constraints across worlds"
                    }
                    for i in 0..<w0Mimics.count {
                        let a = w0Mimics[i]
                        let b = wMimics[i]
                        guard b.followerDof == a.followerDof + w * ndPerW,
                              b.leaderDof == a.leaderDof + w * ndPerW,
                              b.followerCoordinate == a.followerCoordinate + w * nqPerW,
                              b.leaderCoordinate == a.leaderCoordinate + w * nqPerW,
                              b.offset == a.offset,
                              b.scale == a.scale,
                              b.enabled == a.enabled
                        else {
                            return "full-step compilation requires uniform mimic constraints across worlds"
                        }
                    }
                }
            }
        }
        if !observables.isEmpty {
            return "full-step compilation does not support solver observables"
        }
        if hasConstraintSolutionTape {
            return "full-step compilation does not support constraint solution recording"
        }
        if hasNonUniformGravityState {
            return "full-step compilation requires uniform runtime gravity"
        }
        if model.jointFriction.contains(where: { $0 > 0 }) {
            return "full-step compilation does not support dry joint friction"
        }
        if hasJointFrictionLoad || model.jointFrictionLoadCoefficient.contains(where: { $0 > 0 }) {
            return "full-step compilation does not support load-dependent joint friction"
        }
        if options.velocityIterations > 0 {
            return "full-step compilation does not support velocity relaxation iterations"
        }
        if options.impactModel != .steelBias {
            return "full-step compilation requires impactModel == .steelBias"
        }
        if options.nesterovMomentum {
            return "full-step compilation does not support Nesterov momentum"
        }
        if options.convergenceEpsilon > 0 {
            return "full-step compilation does not support early-exit convergenceEpsilon"
        }
        if options.sleepEnabled || hadSleepEnabledDuringRun {
            return "full-step compilation does not support island sleeping"
        }
        if hasPrescribedMotion || model.bodyMotionParameters.contains(where: { $0.w != 0 }) {
            return "full-step compilation does not support prescribed kinematic motion"
        }
        if model.hasDahlHysteresis {
            return "full-step compilation does not support Dahl hysteresis"
        }
        if model.hasCableJoints {
            return "full-step compilation does not support cable joints"
        }
        if !model.kinematicRotations.isEmpty {
            return "full-step compilation does not support kinematic rotations"
        }
        if !bodyActive.allSatisfy({ $0 }) || !articulationActive.allSatisfy({ $0 }) {
            return "full-step compilation requires all bodies and articulations to be active"
        }
        return nil
    }

    private func dynamicsStageIneligibilityReason() -> String? {
        if options.sleepEnabled || hadSleepEnabledDuringRun {
            return "dynamics-stage compilation does not support island sleeping"
        }
        if hasPrescribedMotion || model.bodyMotionParameters.contains(where: { $0.w != 0 }) {
            return "dynamics-stage compilation does not support prescribed kinematic motion"
        }
        if model.hasDahlHysteresis {
            return "dynamics-stage compilation does not support Dahl hysteresis"
        }
        if hasJointFrictionLoad || model.jointFrictionLoadCoefficient.contains(where: { $0 > 0 }) {
            return "dynamics-stage compilation does not support load-dependent joint friction"
        }
        if hasRodTree {
            return "dynamics-stage compilation does not support RodTree fast path"
        }
        if model.hasCableJoints {
            return "dynamics-stage compilation does not support cable joints"
        }
        if !model.kinematicRotations.isEmpty {
            return "dynamics-stage compilation does not support kinematic rotations"
        }
        if options.massMatrixInterval > 1 {
            return "dynamics-stage compilation requires massMatrixInterval == 1"
        }
        if observables.contains(.bodyParentForce) {
            return "dynamics-stage compilation does not support .bodyParentForce observables"
        }
        if hasRecordingTape || hasClosureMotion || usesBodyWrenches || isHeterogeneousWorlds
            || !bodyActive.allSatisfy({ $0 }) || !articulationActive.allSatisfy({ $0 })
        {
            return "dynamics-stage compilation is ineligible for the current solver state"
        }
        return nil
    }

    /// Symbolically trace, compile (with persistent `MTLBinaryArchive` caching), differentially
    /// verify against `SteelRef` at `W = 1`, and automatically wire the resulting Metal kernel
    /// into this `SteelMetalSolver`.
    ///
    /// Live model edits and `SteelOptions` mutations automatically invalidate the installed hook
    /// and transparently fall back to the general solver until `compile()` is called again.
    @discardableResult
    public func compile(options opts: SteelCompilationOptions = SteelCompilationOptions()) throws -> SteelCompilationReport {
        try compileInternal(options: opts, hasExternalProducer: false, installOnResident: nil)
    }

    func compileInternal(
        options opts: SteelCompilationOptions,
        hasExternalProducer: Bool,
        installOnResident: ((SteelMetalSpecializationHooks?) throws -> Void)?
    ) throws -> SteelCompilationReport {
        func clearAllHooks() throws {
            if let installOnResident {
                try installOnResident(nil)
            }
            clearCompiledHooks()
        }

        func makeFallbackReport(
            cacheHash: UInt64 = 0,
            fromMemoryCache: Bool = false,
            fromBinaryArchive: Bool = false,
            traceSeconds: Double = 0,
            compileSeconds: Double = 0,
            stats: SteelTraceTapeStats? = nil,
            verificationPassed: Bool? = nil,
            verificationMaxError: Float? = nil,
            rationale: String
        ) throws -> SteelCompilationReport {
            try clearAllHooks()
            return SteelCompilationReport(
                strategy: .fallbackGeneral,
                injected: false,
                cacheHash: cacheHash,
                fromMemoryCache: fromMemoryCache,
                fromBinaryArchive: fromBinaryArchive,
                traceSeconds: traceSeconds,
                compileSeconds: compileSeconds,
                stats: stats,
                verificationPassed: verificationPassed,
                verificationMaxError: verificationMaxError,
                rationale: rationale)
        }

        if opts.mode == .disabled {
            return try makeFallbackReport(rationale: "compilation disabled by options")
        }

        if opts.bakeConfig.dynamicMask != .none {
            let msg = "BakeConfig.dynamicMask is not yet supported for drop-in Metal compilation; use SteelTraceTape directly for CPU/custom Metal codegen"
            if opts.mode == .automatic {
                return try makeFallbackReport(rationale: msg)
            }
            throw SteelCompilationError.unsupportedModel(msg)
        }

        if let reason = commonCompilationIneligibilityReason() {
            if opts.mode == .automatic {
                return try makeFallbackReport(rationale: reason)
            }
            throw SteelCompilationError.unsupportedModel(reason)
        }

        guard let singleModel = steelExtractWorldZeroModel(from: model) else {
            let reason = "unable to extract uniform world-0 prototype"
            if opts.mode == .automatic {
                return try makeFallbackReport(rationale: reason)
            }
            throw SteelCompilationError.unsupportedModel(reason)
        }

        let cpuRef = SteelCPUSolver(model: singleModel, options: self.options)
        cpuRef.gravity = self.gravity
        let hasContacts = hasExternalProducer
            || model.groundEnabled
            || !model.staticShapes.isEmpty
            || builtInPairCount > 0
            || contactStorage != .compatible
        let cacheHash = cpuRef.worldCompilationHash(world: 0, config: opts.bakeConfig)

        let chosenStrategy: SteelCompilationStrategy
        let rationale: String
        switch opts.mode {
        case .automatic:
            let decision = cpuRef.chooseCompilationPlan(
                worldCount: model.worldCount,
                hasDynamicContacts: hasContacts || !model.closureBodyA.isEmpty,
                config: opts.bakeConfig)
            switch decision.strategy {
            case .fullStep1TPerWorld:
                if let reason = fullStepIneligibilityReason(
                    hasContacts: hasContacts, hasExternalProducer: hasExternalProducer)
                {
                    if dynamicsStageIneligibilityReason() == nil {
                        chosenStrategy = .dynamicsStage1TPerWorld
                        rationale = "\(reason); fell back to dynamicsStage1TPerWorld"
                    } else {
                        return try makeFallbackReport(cacheHash: cacheHash, rationale: "\(reason); falling back to general solver")
                    }
                } else {
                    chosenStrategy = .fullStep1TPerWorld
                    rationale = "automatic profitability model selected \(decision.strategy)"
                }
            case .dynamicsStage1TPerWorld:
                if let reason = dynamicsStageIneligibilityReason() {
                    return try makeFallbackReport(cacheHash: cacheHash, rationale: "\(reason); falling back to general solver")
                }
                chosenStrategy = .dynamicsStage1TPerWorld
                rationale = "automatic profitability model selected \(decision.strategy)"
            case .stagedDynamics:
                if singleModel.dofCount <= opts.bakeConfig.fissionDofThreshold,
                   model.worldCount >= 16,
                   dynamicsStageIneligibilityReason() == nil
                {
                    chosenStrategy = .dynamicsStage1TPerWorld
                    rationale = "automatic profitability model promoted \(singleModel.dofCount)-DOF model to dynamicsStage1TPerWorld"
                } else {
                    return try makeFallbackReport(
                        cacheHash: cacheHash,
                        rationale: "high-DOF model exceeds single-kernel register threshold; falling back to general cooperative Metal solver")
                }
            case .fallbackGeneral:
                return try makeFallbackReport(
                    cacheHash: cacheHash,
                    rationale: "automatic profitability model selected \(decision.strategy)")
            }
        case .fullStep:
            if let reason = fullStepIneligibilityReason(
                hasContacts: hasContacts, hasExternalProducer: hasExternalProducer)
            {
                throw SteelCompilationError.unsupportedModel(reason)
            }
            chosenStrategy = .fullStep1TPerWorld
            rationale = "fullStep compilation forced by options"
        case .dynamicsStage:
            if let reason = dynamicsStageIneligibilityReason() {
                throw SteelCompilationError.unsupportedModel(reason)
            }
            chosenStrategy = .dynamicsStage1TPerWorld
            rationale = "dynamicsStage compilation forced by options"
        case .disabled:
            return try makeFallbackReport(cacheHash: cacheHash, rationale: "disabled")
        }

        let cache = opts.binaryCache ?? SteelMetalBinaryCache.shared
        let bakedRevision = self.currentModelRevision
        let nq = singleModel.coordCount
        let nd = singleModel.dofCount

        if chosenStrategy == .fullStep1TPerWorld {
            let tTrace0 = CFAbsoluteTimeGetCurrent()
            guard let tape = cpuRef.traceWorldFullStep(world: 0, config: opts.bakeConfig),
                  tape.outputCount > 0
            else {
                if opts.mode == .automatic {
                    return try makeFallbackReport(
                        cacheHash: cacheHash,
                        rationale: "traceWorldFullStep declined model; falling back to general solver")
                }
                throw SteelCompilationError.traceFailed("traceWorldFullStep returned nil or empty tape")
            }
            let traceSec = CFAbsoluteTimeGetCurrent() - tTrace0
            let stats = tape.stats
            let fnPrefix = "compiled_step_\(String(format: "%08llx", cacheHash & 0xffff_ffff))"
            let fnName = "\(fnPrefix)_solver_full_step"

            let cached = try cache.pipeline(
                device: device,
                cacheHash: cacheHash ^ 0x1111_2222_3333_4444,
                functionName: fnName,
                source: {
                    tape.emitMetalWorldStep(
                        prefix: fnPrefix,
                        coordCount: nq,
                        dofCount: nd,
                        scheduleLiveRange: opts.bakeConfig.scheduleLiveRange)
                },
                cacheDirectory: opts.cacheDirectory)

            var verPassed: Bool? = nil
            var verErr: Float? = nil
            if opts.verifyOnFirstBake {
                let err = try verifyCompiledFullStep(
                    pipeline: cached.pipeline,
                    singleModel: singleModel,
                    cpuRef: cpuRef,
                    dt: opts.verifyDT)
                verErr = err
                verPassed = err.isFinite && err <= opts.verifyTolerance
                if verPassed == false {
                    if opts.allowFallbackOnVerificationFailure {
                        return try makeFallbackReport(
                            cacheHash: cacheHash,
                            fromMemoryCache: cached.fromMemoryCache,
                            fromBinaryArchive: cached.fromBinaryArchive,
                            traceSeconds: traceSec,
                            compileSeconds: cached.compileSeconds,
                            stats: stats,
                            verificationPassed: false,
                            verificationMaxError: err,
                            rationale: "differential verification failed (maxError=\(err) > \(opts.verifyTolerance)); kept general solver")
                    }
                    throw SteelCompilationError.verificationFailed(maxError: err, tolerance: opts.verifyTolerance)
                }
            }

            let pso = cached.pipeline
            let bakedOptionsStamp = SteelMetalFullStepOptionsStamp(options: self.options)
            if let installOnResident {
                let fullStepEncoder = SteelMetalCompiledSolverFullStepEncoder(
                    label: fnName,
                    pipeline: pso,
                    coordsPerWorld: nq,
                    dofsPerWorld: nd,
                    bakedRevision: bakedRevision,
                    bakedOptionsStamp: bakedOptionsStamp,
                    metalSource: cached.source,
                    rolledPGS: stats.loopCount > 0)
                let hooks = SteelMetalSpecializationHooks(
                    fullStepEncoder: fullStepEncoder,
                    expectedModelRevision: bakedRevision,
                    expectedFullStepOptions: bakedOptionsStamp)
                try installOnResident(hooks)
                self.compiledFullStepHook = nil
            } else {
                self.specializationHooks = nil
                self.compiledFullStepHook = { ctx in
                    guard ctx.modelRevision == bakedRevision,
                          ctx.optionsStamp == bakedOptionsStamp
                    else {
                        return false
                    }
                    var params = BakedStepParamsGPU(
                        worldCount: UInt32(ctx.worldCount),
                        substeps: UInt32(ctx.steps),
                        ctrlPerWorld: 1,
                        dt: ctx.dt,
                        gx: ctx.gravity.x,
                        gy: ctx.gravity.y,
                        gz: ctx.gravity.z,
                        iterations: UInt32(ctx.iterations))
                    ctx.encoder.setComputePipelineState(pso)
                    ctx.encoder.setBytes(&params, length: MemoryLayout<BakedStepParamsGPU>.stride, index: 0)
                    ctx.encoder.setBuffer(ctx.bQ, offset: 0, index: 1)
                    ctx.encoder.setBuffer(ctx.bQd, offset: 0, index: 2)
                    ctx.encoder.setBuffer(ctx.bControls, offset: 0, index: 3)
                    let tg = max(1, min(pso.maxTotalThreadsPerThreadgroup, min(256, ctx.worldCount)))
                    ctx.encoder.dispatchThreads(
                        MTLSize(width: ctx.worldCount, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
                    return true
                }
            }

            return SteelCompilationReport(
                strategy: .fullStep1TPerWorld,
                injected: true,
                cacheHash: cacheHash,
                fromMemoryCache: cached.fromMemoryCache,
                fromBinaryArchive: cached.fromBinaryArchive,
                traceSeconds: traceSec,
                compileSeconds: cached.compileSeconds,
                stats: stats,
                verificationPassed: verPassed,
                verificationMaxError: verErr,
                rationale: rationale)
        }

        // Dynamics stage drop-in hook (`dynamicsStage1TPerWorld`) wired directly into
        // `SteelMetalSpecializationHooks` (`SteelMetalCompiledDynamicsEncoder`).
        let tTrace0 = CFAbsoluteTimeGetCurrent()
        guard let dynTape = cpuRef.traceWorldMetalDynamics(world: 0),
              dynTape.outputCount > 0
        else {
            if opts.mode == .automatic {
                return try makeFallbackReport(
                    cacheHash: cacheHash,
                    rationale: "traceWorldMetalDynamics declined model; falling back to general solver")
            }
            throw SteelCompilationError.traceFailed("traceWorldMetalDynamics returned nil")
        }
        let traceSec = CFAbsoluteTimeGetCurrent() - tTrace0
        let stats = dynTape.stats
        let fnName = "steel_compiled_dyn_\(String(format: "%08llx", cacheHash & 0xffff_ffff))"

        let cached = try cache.pipeline(
            device: device,
            cacheHash: cacheHash ^ 0x5555_6666_7777_8888,
            functionName: fnName,
            source: {
                dynTape.emitMetalDynamicsKernel(kernelName: fnName)
            },
            cacheDirectory: opts.cacheDirectory)

        let encoder = SteelMetalCompiledDynamicsEncoder(
            label: fnName,
            metalSource: cached.source,
            nodeCount: stats.totalNodes,
            articulationsPerWorld: singleModel.articulationCount,
            bodiesPerWorld: singleModel.bodyCount,
            coordsPerWorld: nq,
            dofsPerWorld: nd,
            pipeline: cached.pipeline)

        var verPassed: Bool? = nil
        var verErr: Float? = nil
        if opts.verifyOnFirstBake {
            let err = try verifyCompiledDynamicsEncoder(
                singleModel: singleModel,
                solverOptions: self.options,
                gravity: self.gravity,
                dt: opts.verifyDT,
                encoder: encoder)
            verErr = err
            verPassed = err.isFinite && err <= opts.verifyTolerance
            if verPassed == false {
                if opts.allowFallbackOnVerificationFailure {
                    return try makeFallbackReport(
                        cacheHash: cacheHash,
                        fromMemoryCache: cached.fromMemoryCache,
                        fromBinaryArchive: cached.fromBinaryArchive,
                        traceSeconds: traceSec,
                        compileSeconds: cached.compileSeconds,
                        stats: stats,
                        verificationPassed: false,
                        verificationMaxError: err,
                        rationale: "dynamics differential verification failed (maxError=\(err) > \(opts.verifyTolerance)); kept general solver")
                }
                throw SteelCompilationError.verificationFailed(maxError: err, tolerance: opts.verifyTolerance)
            }
        }

        let hooks = SteelMetalSpecializationHooks(
            dynamicsEncoder: encoder,
            expectedModelRevision: bakedRevision,
            expectedDynamicsOptions: SteelMetalDynamicsOptionsStamp(options: self.options))
        if let installOnResident {
            try installOnResident(hooks)
            self.compiledFullStepHook = nil
        } else {
            self.compiledFullStepHook = nil
            self.specializationHooks = hooks
            self.invalidateMassMatrix()
        }

        return SteelCompilationReport(
            strategy: .dynamicsStage1TPerWorld,
            injected: true,
            cacheHash: cacheHash,
            fromMemoryCache: cached.fromMemoryCache,
            fromBinaryArchive: cached.fromBinaryArchive,
            traceSeconds: traceSec,
            compileSeconds: cached.compileSeconds,
            stats: stats,
            verificationPassed: verPassed,
            verificationMaxError: verErr,
            rationale: rationale)
    }

    private func verifyCompiledFullStep(
        pipeline: MTLComputePipelineState,
        singleModel: SteelModel,
        cpuRef: SteelCPUSolver,
        dt: Float
    ) throws -> Float {
        let nq = singleModel.coordCount
        let nd = singleModel.dofCount
        guard nq > 0, nd > 0 else { return .infinity }
        var worst: Float = 0

        let testStates: [SteelState] = [
            SteelState(model: singleModel),
            makePerturbedState(model: singleModel),
        ]
        for st0 in testStates {
            guard st0.q.count == nq, st0.qd.count == nd else { return .infinity }
            cpuRef.resetHistory()
            var cpuState = st0
            try cpuRef.stepChecked(&cpuState, dt: dt)

            guard let bQ = device.makeBuffer(bytes: st0.q, length: nq * MemoryLayout<Float>.stride, options: .storageModeShared),
                  let bQd = device.makeBuffer(bytes: st0.qd, length: nd * MemoryLayout<Float>.stride, options: .storageModeShared)
            else {
                return .infinity
            }
            var packedCtrl = [Float](repeating: 0, count: 3 * nd)
            for i in 0..<nd {
                packedCtrl[i] = st0.targetPos[i]
                packedCtrl[nd + i] = st0.targetVel[i]
                packedCtrl[2 * nd + i] = st0.appliedTau[i]
            }
            guard let bCtrl = device.makeBuffer(
                    bytes: packedCtrl,
                    length: packedCtrl.count * MemoryLayout<Float>.stride,
                    options: .storageModeShared),
                  let cb = queue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder()
            else {
                return .infinity
            }

            var params = BakedStepParamsGPU(
                worldCount: 1,
                substeps: 1,
                ctrlPerWorld: 1,
                dt: dt,
                gx: cpuRef.gravity.x,
                gy: cpuRef.gravity.y,
                gz: cpuRef.gravity.z,
                iterations: UInt32(cpuRef.options.iterations))
            enc.setComputePipelineState(pipeline)
            enc.setBytes(&params, length: MemoryLayout<BakedStepParamsGPU>.stride, index: 0)
            enc.setBuffer(bQ, offset: 0, index: 1)
            enc.setBuffer(bQd, offset: 0, index: 2)
            enc.setBuffer(bCtrl, offset: 0, index: 3)
            enc.dispatchThreads(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed else { return .infinity }

            let gpuQ = Array(UnsafeBufferPointer(start: bQ.contents().assumingMemoryBound(to: Float.self), count: nq))
            let gpuQd = Array(UnsafeBufferPointer(start: bQd.contents().assumingMemoryBound(to: Float.self), count: nd))
            worst = max(worst, maxAbsDiff(gpuQ, cpuState.q), maxAbsDiff(gpuQd, cpuState.qd))
        }
        return worst
    }

    private func verifyCompiledDynamicsEncoder(
        singleModel: SteelModel,
        solverOptions: SteelOptions,
        gravity: F3,
        dt: Float,
        encoder: SteelMetalCompiledDynamicsEncoder
    ) throws -> Float {
        let verifyConfig = SteelSolverConfiguration(
            solveMode: self.configuration.solveMode,
            articulatedContactResponse: self.articulatedContactResponse)
        let refMetal = try SteelMetalSolver(
            model: singleModel,
            options: solverOptions,
            configuration: verifyConfig,
            capacity: self.capacity,
            device: device,
            contactStorage: .compatible)
        let testMetal = try SteelMetalSolver(
            model: singleModel,
            options: solverOptions,
            configuration: verifyConfig,
            capacity: self.capacity,
            device: device,
            contactStorage: .compatible)
        refMetal.gravity = gravity
        testMetal.gravity = gravity
        testMetal.specializationHooks = SteelMetalSpecializationHooks(
            dynamicsEncoder: encoder,
            expectedModelRevision: testMetal.currentModelRevision,
            expectedDynamicsOptions: SteelMetalDynamicsOptionsStamp(options: solverOptions))

        var worst: Float = 0
        for st0 in [SteelState(model: singleModel), makePerturbedState(model: singleModel)] {
            refMetal.upload(st0, resetSolverHistory: true)
            testMetal.upload(st0, resetSolverHistory: true)
            try refMetal.run(steps: 1, dt: dt)
            try testMetal.run(steps: 1, dt: dt)
            guard testMetal.lastStepUsedSpecializedDynamics else {
                return .infinity
            }

            var refOut = st0
            var testOut = st0
            refMetal.download(into: &refOut)
            testMetal.download(into: &testOut)

            let bodyQCount = singleModel.bodyCount * 8
            let bodyComCount = singleModel.bodyCount * 4
            let jointSCount = singleModel.dofCount * 6
            let bodySpeedCount = singleModel.bodyCount * (solverOptions.speculativeContactGapMax == nil ? 1 : 7)

            guard let refBodyQ = readBufferFloats(refMetal.bBodyQ, count: bodyQCount),
                  let testBodyQ = readBufferFloats(testMetal.bBodyQ, count: bodyQCount),
                  let refBodyCom = readBufferFloats(refMetal.bBodyComWorld, count: bodyComCount),
                  let testBodyCom = readBufferFloats(testMetal.bBodyComWorld, count: bodyComCount),
                  let refJointS = readBufferFloats(refMetal.bJointS, count: jointSCount),
                  let testJointS = readBufferFloats(testMetal.bJointS, count: jointSCount),
                  let refBodySpeed = readBufferFloats(refMetal.bBodySpeed, count: bodySpeedCount),
                  let testBodySpeed = readBufferFloats(testMetal.bBodySpeed, count: bodySpeedCount)
            else {
                return .infinity
            }
            let lDiff = maxFactorDiff(
                refL: refMetal.bL,
                testL: testMetal.bL,
                artLStart: refMetal.artLStartHost,
                artDofCount: singleModel.articulationDofCount)

            worst = max(
                worst,
                maxAbsDiff(refOut.q, testOut.q),
                maxAbsDiff(refOut.qd, testOut.qd),
                maxAbsDiff(refBodyQ, testBodyQ),
                maxAbsDiff(refBodyCom, testBodyCom),
                maxAbsDiff(refJointS, testJointS),
                maxAbsDiff(refBodySpeed, testBodySpeed),
                lDiff)
        }
        return worst
    }

    private func makePerturbedState(model: SteelModel) -> SteelState {
        steelMakePerturbedState(model: model)
    }
}

func steelMakePerturbedState(model: SteelModel) -> SteelState {
    var st = SteelState(model: model)
    for j in 0..<model.jointCount {
        let jt = SteelJointType(rawValue: model.jointType[j]) ?? .revolute
        let qs = Int(model.jointQStart[j])
        let ds = Int(model.jointQdStart[j])
        let de = Int(model.jointQdStart[j + 1])
        switch jt {
        case .revolute, .prismatic, .d6:
            for k in 0..<(de - ds) {
                let even = (j + k) % 2 == 0
                st.q[qs + k] += Float(even ? 0.08 : -0.06)
                st.qd[ds + k] += Float(even ? 0.25 : -0.20)
                st.targetPos[ds + k] += Float(even ? 0.18 : -0.14)
                st.targetVel[ds + k] += Float(even ? 0.30 : -0.22)
                st.appliedTau[ds + k] = Float(even ? 0.15 : -0.10)
            }
        case .free:
            st.q[qs + 2] += 0.05
            st.qd[ds + 0] += 0.15
            st.qd[ds + 4] += 0.20
        case .ball:
            st.qd[ds + 0] += 0.12
            st.qd[ds + 1] -= 0.10
            st.targetVel[ds + 0] += 0.15
            st.targetVel[ds + 1] -= 0.12
        case .fixed, .cable:
            break
        }
    }
    return st
}

public extension SteelResidentSolver {
    /// Symbolically trace, compile (with persistent `MTLBinaryArchive` caching), differentially
    /// verify at `W = 1`, and automatically wire the resulting specialized Metal kernel into this
    /// `SteelResidentSolver`.
    ///
    /// When an external contact producer is attached, full-step compilation is bypassed in favor of
    /// drop-in dynamics-stage compilation (in `.automatic` mode) or rejected cleanly (in `.fullStep`
    /// mode). Live model edits and runtime option mutations automatically invalidate installed hooks
    /// and fall back to the general Metal solver until `compile()` is called again. Throwing errors
    /// leave any previously installed hooks intact.
    @discardableResult
    func compile(
        options: SteelCompilationOptions = SteelCompilationOptions()
    ) throws -> SteelCompilationReport {
        try synchronize()
        return try underlyingMetalSolver.compileInternal(
            options: options,
            hasExternalProducer: hasProducer,
            installOnResident: { [self] hooks in
                try self.setSpecializationHooks(hooks)
            })
    }

    /// Remove any compiled Metal hooks from this resident solver and restore the general Metal path.
    func clearCompiledHooks() throws {
        try synchronize()
        try setSpecializationHooks(nil)
        underlyingMetalSolver.clearCompiledHooks()
    }
}
