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

private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
    let n = min(a.count, b.count)
    var m: Float = 0
    for i in 0..<n {
        let d = abs(a[i] - b[i])
        if !d.isFinite { return .infinity }
        if d > m { m = d }
    }
    return m
}

/// Build a single-world `SteelModel` slice from World 0 of a uniform multi-world model
/// so tracing and `W = 1` differential verification stay sub-millisecond at any batch size.
private func extractWorldZeroModel(from model: SteelModel) -> SteelModel? {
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
                restitution: model.bodyRestitution[c])
            body.gravityScale = model.bodyGravityScale[c]
            bodies.append(body)

            let jType = SteelJointType(rawValue: model.jointType[j]) ?? .revolute
            let pGlobal = Int(model.jointParent[j])
            let pLocal = pGlobal >= 0 ? (bodyToLocal[pGlobal] ?? -1) : -1
            let ds = Int(model.jointQdStart[j])
            let de = Int(model.jointQdStart[j + 1])
            let nd = de - ds

            let d6Axes: [F3] = (jType == .d6) ? (ds..<de).map { model.solveAxis($0) } : []
            let d6Lin: Int = (jType == .d6) ? Int(model.jointD6LinearDofCount[j]) : 0

            var joint = SteelJoint(
                type: jType,
                parent: Int32(pLocal),
                child: Int32(lj),
                parentAnchor: model.jointXp[j],
                childAnchor: model.jointXc[j],
                axis: model.jointAxis[j],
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
            }
            joints.append(joint)
        }
        arts.append(SteelArticulation(bodies: bodies, joints: joints))
    }

    var single = SteelModel(articulations: arts, worlds: 1, gravity: model.gravity)
    single.groundEnabled = model.groundEnabled
    single.groundFriction = model.groundFriction
    single.groundRestitution = model.groundRestitution
    single.groundAdhesion = model.groundAdhesion
    single.groundTorsionRadius = model.groundTorsionRadius
    single.groundContactGap = model.groundContactGap

    let nq0 = Int(model.worldCoordStart[1] - model.worldCoordStart[0])
    let nd0 = Int(model.worldDofStart[1] - model.worldDofStart[0])
    let nb0 = Int(model.worldBodyStart[1] - model.worldBodyStart[0])
    if single.coordCount == nq0 && single.dofCount == nd0 && single.bodyCount == nb0 {
        single.initialQ = Array(model.initialQ[0..<nq0])
        single.initialQd = Array(model.initialQd[0..<nd0])
        single.initialTargetPos = Array(model.initialTargetPos[0..<nd0])
        single.initialTargetVel = Array(model.initialTargetVel[0..<nd0])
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
        single.bodyMotionParameters = Array(model.bodyMotionParameters[0..<nb0])
        single.bodySpeedLimits = Array(model.bodySpeedLimits[0..<nb0])
        return single
    }
    return nil
}

extension SteelMetalSolver {
    /// Remove any compiled Metal hooks and restore the general solver path.
    public func clearCompiledHooks() {
        compiledFullStepHook = nil
        specializationHooks = nil
    }

    /// Symbolically trace, compile (with persistent `MTLBinaryArchive` caching), differentially
    /// verify against `SteelRef` at `W = 1`, and automatically wire the resulting Metal kernel
    /// into this `SteelMetalSolver`.
    ///
    /// Live model edits automatically invalidate the installed hook (via `currentModelRevision`)
    /// and transparently fall back to the general solver until `compile()` is called again.
    @discardableResult
    public func compile(options opts: SteelCompilationOptions = SteelCompilationOptions()) throws -> SteelCompilationReport {
        clearCompiledHooks()

        if opts.mode == .disabled {
            return SteelCompilationReport(
                strategy: .fallbackGeneral,
                injected: false,
                cacheHash: 0,
                fromMemoryCache: false,
                fromBinaryArchive: false,
                traceSeconds: 0,
                compileSeconds: 0,
                stats: nil,
                verificationPassed: nil,
                verificationMaxError: nil,
                rationale: "compilation disabled by options")
        }

        guard !isHeterogeneousWorlds,
              model.closureBodyA.isEmpty,
              model.mimicConstraints.isEmpty,
              !model.jointType.contains(SteelJointType.cable.rawValue),
              !model.closureIsCable.contains(1) else {
            return SteelCompilationReport(
                strategy: .fallbackGeneral,
                injected: false,
                cacheHash: 0,
                fromMemoryCache: false,
                fromBinaryArchive: false,
                traceSeconds: 0,
                compileSeconds: 0,
                stats: nil,
                verificationPassed: nil,
                verificationMaxError: nil,
                rationale: "heterogeneous worlds, cables, closures, or mimics use general solver")
        }

        guard let singleModel = extractWorldZeroModel(from: model) else {
            return SteelCompilationReport(
                strategy: .fallbackGeneral,
                injected: false,
                cacheHash: 0,
                fromMemoryCache: false,
                fromBinaryArchive: false,
                traceSeconds: 0,
                compileSeconds: 0,
                stats: nil,
                verificationPassed: nil,
                verificationMaxError: nil,
                rationale: "unable to extract uniform world-0 prototype")
        }

        let cpuRef = SteelCPUSolver(model: singleModel, options: self.options)
        cpuRef.gravity = self.gravity
        let hasContacts = model.groundEnabled || !model.staticShapes.isEmpty || builtInPairCount > 0 || contactStorage != .compatible
        let cacheHash = cpuRef.worldCompilationHash(world: 0, config: opts.bakeConfig)

        let chosenStrategy: SteelCompilationStrategy
        let rationale: String
        switch opts.mode {
        case .automatic:
            let decision = cpuRef.chooseCompilationPlan(
                worldCount: model.worldCount,
                hasDynamicContacts: hasContacts,
                config: opts.bakeConfig)
            if decision.strategy == .stagedDynamics {
                // `SteelMetalSolver`'s direct hook is single-kernel dynamics; fall back cleanly for >fission DOFs unless forced.
                chosenStrategy = .fallbackGeneral
                rationale = "high-DOF model exceeds single-kernel register threshold; falling back to general cooperative Metal solver"
            } else {
                chosenStrategy = decision.strategy
                rationale = "automatic profitability model selected \(decision.strategy)"
            }
        case .fullStep:
            if hasContacts {
                chosenStrategy = .fallbackGeneral
                rationale = "fullStep compilation requested on a model with contacts; falling back"
            } else {
                chosenStrategy = .fullStep1TPerWorld
                rationale = "fullStep compilation forced by options"
            }
        case .dynamicsStage:
            chosenStrategy = .dynamicsStage1TPerWorld
            rationale = "dynamicsStage compilation forced by options"
        case .disabled:
            chosenStrategy = .fallbackGeneral
            rationale = "disabled"
        }

        guard chosenStrategy != .fallbackGeneral else {
            return SteelCompilationReport(
                strategy: .fallbackGeneral,
                injected: false,
                cacheHash: cacheHash,
                fromMemoryCache: false,
                fromBinaryArchive: false,
                traceSeconds: 0,
                compileSeconds: 0,
                stats: nil,
                verificationPassed: nil,
                verificationMaxError: nil,
                rationale: rationale)
        }

        let cache = opts.binaryCache ?? SteelMetalBinaryCache.shared
        let bakedRevision = self.currentModelRevision
        let nq = singleModel.coordCount
        let nd = singleModel.dofCount

        if chosenStrategy == .fullStep1TPerWorld {
            let tTrace0 = CFAbsoluteTimeGetCurrent()
            guard let tape = cpuRef.traceWorldFullStep(world: 0, config: opts.bakeConfig) else {
                throw SteelCompilationError.traceFailed("traceWorldFullStep returned nil")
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
                        return SteelCompilationReport(
                            strategy: .fallbackGeneral,
                            injected: false,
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
            self.compiledFullStepHook = { ctx in
                guard ctx.modelRevision == bakedRevision else { return false }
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
        guard let dynTape = cpuRef.traceWorldMetalDynamics(world: 0) else {
            throw SteelCompilationError.traceFailed("traceWorldMetalDynamics returned nil")
        }
        let traceSec = CFAbsoluteTimeGetCurrent() - tTrace0
        let stats = dynTape.stats
        let fnName = "steel_compiled_dyn_\(String(format: "%08llx", cacheHash & 0xffff_ffff))"

        var emittedSource = ""
        let cached = try cache.pipeline(
            device: device,
            cacheHash: cacheHash ^ 0x5555_6666_7777_8888,
            functionName: fnName,
            source: {
                let src = dynTape.emitMetalDynamicsKernel(kernelName: fnName)
                emittedSource = src
                return src
            },
            cacheDirectory: opts.cacheDirectory)

        let encoder = SteelMetalCompiledDynamicsEncoder(
            label: fnName,
            metalSource: emittedSource,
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
                    return SteelCompilationReport(
                        strategy: .fallbackGeneral,
                        injected: false,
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

        self.specializationHooks = SteelMetalSpecializationHooks(
            dynamicsEncoder: encoder,
            expectedModelRevision: bakedRevision,
            expectedDynamicsOptions: SteelMetalDynamicsOptionsStamp(options: self.options))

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
        var worst: Float = 0

        let testStates: [SteelState] = [
            SteelState(model: singleModel),
            makePerturbedState(model: singleModel),
        ]
        for st0 in testStates {
            var cpuState = st0
            try cpuRef.stepChecked(&cpuState, dt: dt)

            guard let bQ = device.makeBuffer(bytes: st0.q, length: max(1, nq) * 4, options: .storageModeShared),
                  let bQd = device.makeBuffer(bytes: st0.qd, length: max(1, nd) * 4, options: .storageModeShared)
            else { continue }
            var packedCtrl = [Float](repeating: 0, count: max(1, 3 * nd))
            for i in 0..<nd {
                packedCtrl[i] = st0.targetPos[i]
                packedCtrl[nd + i] = st0.targetVel[i]
                packedCtrl[2 * nd + i] = st0.appliedTau[i]
            }
            guard let bCtrl = device.makeBuffer(bytes: packedCtrl, length: packedCtrl.count * 4, options: .storageModeShared),
                  let cb = queue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder()
            else { continue }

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
            enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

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
        let refMetal = try SteelMetalSolver(model: singleModel, options: solverOptions, device: device)
        let testMetal = try SteelMetalSolver(model: singleModel, options: solverOptions, device: device)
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

            var refOut = st0
            var testOut = st0
            refMetal.download(into: &refOut)
            testMetal.download(into: &testOut)
            worst = max(worst, maxAbsDiff(refOut.q, testOut.q), maxAbsDiff(refOut.qd, testOut.qd))
        }
        return worst
    }

    private func makePerturbedState(model: SteelModel) -> SteelState {
        var st = SteelState(model: model)
        for j in 0..<model.jointCount {
            let jt = SteelJointType(rawValue: model.jointType[j]) ?? .revolute
            let qs = Int(model.jointQStart[j])
            let ds = Int(model.jointQdStart[j])
            let de = Int(model.jointQdStart[j + 1])
            switch jt {
            case .revolute, .prismatic, .d6:
                for k in 0..<(de - ds) {
                    st.q[qs + k] += Float((j + k) % 2 == 0 ? 0.08 : -0.06)
                    st.qd[ds + k] += Float((j + k) % 2 == 0 ? 0.25 : -0.2)
                    st.appliedTau[ds + k] = Float((j + k) % 2 == 0 ? 0.15 : -0.1)
                }
            case .free:
                st.q[qs + 2] += 0.05
                st.qd[ds + 0] += 0.15
                st.qd[ds + 4] += 0.2
            case .ball:
                st.qd[ds + 0] += 0.12
                st.qd[ds + 1] -= 0.1
            case .fixed, .cable:
                break
            }
        }
        return st
    }
}
