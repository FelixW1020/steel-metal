// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import Solver
import SolverTools
import XCTest
import simd

final class SteelMetalCompilerTests: XCTestCase {
    private func makeConstrainedChainModel(worlds: Int, groundEnabled: Bool) -> SteelModel {
        let nb = 4
        var bodies: [SteelBody] = []
        var joints: [SteelJoint] = []
        for i in 0..<nb {
            let radius: Float = groundEnabled ? 0.08 : 0
            bodies.append(SteelBody(
                mass: 1.2 - Float(i) * 0.15,
                inertia: F3(0.05, 0.06, 0.04),
                com: F3(0, 0, -0.15),
                shape: groundEnabled ? .sphere(radius: radius) : .none))
            var j = SteelJoint(
                type: .revolute,
                parent: Int32(i == 0 ? -1 : i - 1),
                child: Int32(i),
                parentAnchor: Transform(
                    position: i == 0 ? F3(0, 0, 1.5) : F3(0, 0, -0.32),
                    rotation: Quat(real: 1, imag: .zero)),
                axis: i % 2 == 0 ? F3(0, 1, 0) : F3(1, 0, 0),
                armature: 0.02)
            j.targetKe = 120
            j.targetKd = 12
            j.effortLimit = 8.0
            j.velocityLimit = 4.0
            j.limitLower = -1.2
            j.limitUpper = 1.2
            j.passiveDamping = 0.2
            joints.append(j)
        }
        let art = SteelArticulation(bodies: bodies, joints: joints)
        var model = SteelModel(articulations: [art], worlds: worlds, gravity: F3(0, 0, -9.81))
        model.groundEnabled = groundEnabled
        for w in 0..<worlds {
            let q0 = Int(model.worldCoordStart[w])
            let d0 = Int(model.worldDofStart[w])
            for k in 0..<nb {
                let phase = Float(w + 1) * 0.07 + Float(k) * 0.15
                model.initialQ[q0 + k] = 0.25 * sin(phase)
                model.initialQd[d0 + k] = 0.4 * cos(phase)
                model.initialTargetPos[d0 + k] = -0.2 * sin(phase)
            }
        }
        return model
    }

    private func makeFreeBipedModel(worlds: Int, groundEnabled: Bool) -> SteelModel {
        // 12-DOF free-base biped (6 free root + 2 legs x 3 revolute) with non-overlapping shapes
        // so ground impact exercises real multi-contact articulated response without initial self-penetration.
        let bodies: [SteelBody] = [
            SteelBody(mass: 4.0, inertia: F3(0.08, 0.06, 0.05), shape: .box(F3(0.10, 0.08, 0.06))),
            SteelBody(mass: 1.4, inertia: F3(0.03, 0.03, 0.01), com: F3(0, 0, -0.18), shape: .none),
            SteelBody(mass: 1.0, inertia: F3(0.02, 0.02, 0.01), com: F3(0, 0, -0.16), shape: .sphere(radius: 0.045)),
            SteelBody(mass: 0.5, inertia: F3(0.008, 0.008, 0.005), shape: .sphere(radius: 0.06)),
            SteelBody(mass: 1.4, inertia: F3(0.03, 0.03, 0.01), com: F3(0, 0, -0.18), shape: .none),
            SteelBody(mass: 1.0, inertia: F3(0.02, 0.02, 0.01), com: F3(0, 0, -0.16), shape: .sphere(radius: 0.045)),
            SteelBody(mass: 0.5, inertia: F3(0.008, 0.008, 0.005), shape: .sphere(radius: 0.06)),
        ]
        func rev(_ parent: Int32, _ child: Int32, _ pos: F3, _ axis: F3) -> SteelJoint {
            var j = SteelJoint(
                type: .revolute,
                parent: parent,
                child: child,
                parentAnchor: Transform(position: pos, rotation: Quat(real: 1, imag: .zero)),
                axis: axis,
                armature: 0.02)
            j.targetKe = 80
            j.targetKd = 6
            j.effortLimit = 25
            j.limitLower = -1.4
            j.limitUpper = 1.4
            return j
        }
        let joints: [SteelJoint] = [
            SteelJoint(type: .free, parent: -1, child: 0),
            rev(0, 1, F3(0, 0.10, -0.12), F3(0, 1, 0)),
            rev(1, 2, F3(0, 0, -0.35), F3(0, 1, 0)),
            rev(2, 3, F3(0, 0, -0.32), F3(0, 1, 0)),
            rev(0, 4, F3(0, -0.10, -0.12), F3(0, 1, 0)),
            rev(4, 5, F3(0, 0, -0.35), F3(0, 1, 0)),
            rev(5, 6, F3(0, 0, -0.32), F3(0, 1, 0)),
        ]
        var model = SteelModel(articulations: [SteelArticulation(bodies: bodies, joints: joints)], worlds: worlds)
        model.groundEnabled = groundEnabled
        for w in 0..<worlds {
            let q0 = Int(model.worldCoordStart[w])
            let d0 = Int(model.worldDofStart[w])
            model.initialQ[q0 + 2] = 0.88 + Float(w % 4) * 0.03
            model.initialQ[q0 + 7] = 0.15 * sin(Float(w + 1))
            model.initialQ[q0 + 8] = -0.30
            model.initialQ[q0 + 10] = -0.15 * sin(Float(w + 1))
            model.initialQ[q0 + 11] = -0.25
            model.initialQd[d0 + 0] = 0.15 * Float(w % 3)
        }
        return model
    }

    private func make30DofBranchedTreeModel() -> SteelModel {
        // 6-DOF free base + 4 limbs x 6 revolute joints = 30 DOFs
        var bodies: [SteelBody] = [
            SteelBody(mass: 5.0, inertia: F3(0.12, 0.10, 0.08), shape: .none),
        ]
        var joints: [SteelJoint] = [
            SteelJoint(type: .free, parent: -1, child: 0),
        ]
        let anchors: [F3] = [
            F3(0.15, 0.15, 0), F3(0.15, -0.15, 0), F3(-0.15, 0.15, 0), F3(-0.15, -0.15, 0),
        ]
        for limb in 0..<4 {
            var parent: Int32 = 0
            for seg in 0..<6 {
                let child = Int32(bodies.count)
                bodies.append(SteelBody(
                    mass: 0.7,
                    inertia: F3(0.015, 0.015, 0.01),
                    com: F3(0, 0, -0.12),
                    shape: .none))
                var j = SteelJoint(
                    type: .revolute,
                    parent: parent,
                    child: child,
                    parentAnchor: Transform(
                        position: seg == 0 ? anchors[limb] : F3(0, 0, -0.22),
                        rotation: Quat(real: 1, imag: .zero)),
                    axis: seg % 2 == 0 ? F3(0, 1, 0) : F3(1, 0, 0),
                    armature: 0.01)
                j.passiveDamping = 0.1
                joints.append(j)
                parent = child
            }
        }
        var model = SteelModel(articulations: [SteelArticulation(bodies: bodies, joints: joints)], worlds: 1)
        model.groundEnabled = false
        model.initialQ[2] = 1.5
        return model
    }

    private func maxDiff(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).reduce(0) { max($0, abs($1.0 - $1.1)) }
    }

    func testFullStepCompileParityAndRolledPGS() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let model = makeConstrainedChainModel(worlds: 16, groundEnabled: false)
        var opt = SteelOptions()
        opt.iterations = 10

        let refSolver = try SteelMetalSolver(model: model, options: opt)
        let compiledSolver = try SteelMetalSolver(model: model, options: opt)
        let cpuSolver = SteelCPUSolver(model: model, options: opt)

        let cache = SteelMetalBinaryCache()
        let report = try compiledSolver.compile(options: SteelCompilationOptions(
            mode: .automatic,
            bakeConfig: SteelBakeConfig(useReverseCholesky: true, loopRolledPGS: true, scheduleLiveRange: true),
            verifyOnFirstBake: true,
            verifyTolerance: 1e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))

        XCTAssertEqual(report.strategy, .fullStep1TPerWorld)
        XCTAssertTrue(report.injected)
        XCTAssertEqual(report.verificationPassed, true)
        XCTAssertLessThan(report.verificationMaxError ?? 1, 1e-4)
        XCTAssertGreaterThanOrEqual(report.stats?.loopCount ?? 0, 1, "Expected rolled TraceLoop for PGS sweeps")

        let dt: Float = 1.0 / 240.0
        var cpuState = SteelState(model: model)
        refSolver.upload(cpuState, resetSolverHistory: true)
        compiledSolver.upload(cpuState, resetSolverHistory: true)

        for _ in 0..<10 {
            try refSolver.run(steps: 4, dt: dt)
            try compiledSolver.run(steps: 4, dt: dt)
            for _ in 0..<4 { try cpuSolver.stepChecked(&cpuState, dt: dt) }
        }

        var refState = SteelState(model: model)
        var compState = SteelState(model: model)
        refSolver.download(into: &refState)
        compiledSolver.download(into: &compState)

        let qDiffMetal = maxDiff(compState.q, refState.q)
        let qdDiffMetal = maxDiff(compState.qd, refState.qd)
        let qDiffCPU = maxDiff(compState.q, cpuState.q)
        let qdDiffCPU = maxDiff(compState.qd, cpuState.qd)
        XCTAssertLessThan(qDiffMetal, 2e-4, "Compiled full-step q diverged from SteelMetalSolver: \(qDiffMetal)")
        XCTAssertLessThan(qdDiffMetal, 5e-4, "Compiled full-step qd diverged from SteelMetalSolver: \(qdDiffMetal)")
        XCTAssertLessThan(qDiffCPU, 2e-4, "Compiled full-step q diverged from SteelCPUSolver: \(qDiffCPU)")
        XCTAssertLessThan(qdDiffCPU, 5e-4, "Compiled full-step qd diverged from SteelCPUSolver: \(qdDiffCPU)")
    }

    func testDynamicsStageDropInWithGroundContacts() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-dyn-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let model = makeFreeBipedModel(worlds: 16, groundEnabled: true)
        var opt = SteelOptions()
        opt.iterations = 8

        let refSolver = try SteelMetalSolver(model: model, options: opt)
        let compiledSolver = try SteelMetalSolver(model: model, options: opt)

        let cache = SteelMetalBinaryCache()
        let report = try compiledSolver.compile(options: SteelCompilationOptions(
            mode: .automatic,
            verifyOnFirstBake: true,
            verifyTolerance: 1e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))

        XCTAssertEqual(report.strategy, .dynamicsStage1TPerWorld)
        XCTAssertTrue(report.injected)
        XCTAssertEqual(report.verificationPassed, true)
        XCTAssertLessThan(report.verificationMaxError ?? 1, 1e-4)

        let st0 = SteelState(model: model)
        refSolver.upload(st0, resetSolverHistory: true)
        compiledSolver.upload(st0, resetSolverHistory: true)

        let dt: Float = 1.0 / 240.0
        for _ in 0..<15 {
            try refSolver.run(steps: 4, dt: dt)
            try compiledSolver.run(steps: 4, dt: dt)
        }

        var refState = SteelState(model: model)
        var compState = SteelState(model: model)
        refSolver.download(into: &refState)
        compiledSolver.download(into: &compState)

        let qDiff = maxDiff(compState.q, refState.q)
        let qdDiff = maxDiff(compState.qd, refState.qd)
        XCTAssertLessThan(qDiff, 2e-3, "Drop-in dynamics q diverged under ground impact: \(qDiff)")
        XCTAssertLessThan(qdDiff, 5e-3, "Drop-in dynamics qd diverged under ground impact: \(qdDiff)")
    }

    func testMTLBinaryArchivePersistentCacheHit() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-cache-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let model = makeConstrainedChainModel(worlds: 8, groundEnabled: false)
        let solver = try SteelMetalSolver(model: model, options: SteelOptions())

        // 1. Cold compile populates both memory cache and on-disk MTLBinaryArchive.
        let cache1 = SteelMetalBinaryCache()
        let r1 = try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep, verifyOnFirstBake: false, cacheDirectory: tempDir, binaryCache: cache1))
        XCTAssertTrue(r1.injected)
        XCTAssertFalse(r1.fromMemoryCache)
        XCTAssertFalse(r1.fromBinaryArchive)
        XCTAssertEqual(cache1.coldCompiles, 1)

        // 2. Second compile on same cache hits in-memory PSO (~microseconds).
        let r2 = try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep, verifyOnFirstBake: false, cacheDirectory: tempDir, binaryCache: cache1))
        XCTAssertTrue(r2.fromMemoryCache)
        XCTAssertEqual(cache1.memoryHits, 1)

        // 3. Fresh cache instance (simulating new process) loads compiled GPU ISA from MTLBinaryArchive.
        let cache2 = SteelMetalBinaryCache()
        let r3 = try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep, verifyOnFirstBake: false, cacheDirectory: tempDir, binaryCache: cache2))
        XCTAssertFalse(r3.fromMemoryCache)
        XCTAssertTrue(r3.fromBinaryArchive, "Expected MTLBinaryArchive disk cache hit on fresh cache instance")
        XCTAssertEqual(cache2.archiveHits, 1)
    }

    func testLiveModelEditInvalidatesCompiledHook() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-inval-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        var model = SteelModel(
            articulations: [SteelArticulation(
                bodies: [SteelBody(mass: 1.0, inertia: F3(0.02, 0.02, 0.02), shape: .none)],
                joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))])],
            worlds: 4,
            gravity: .zero)
        model.groundEnabled = false

        let solver = try SteelMetalSolver(model: model, options: SteelOptions())
        let cache = SteelMetalBinaryCache()
        let report = try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep, verifyOnFirstBake: true, cacheDirectory: tempDir, binaryCache: cache))
        XCTAssertTrue(report.injected)

        // Double body mass live on the GPU solver -> modelRevision increments -> compiled hook falls back!
        let diagI = simd_float3x3(diagonal: F3(0.04, 0.04, 0.04))
        try solver.setBodyMassProperties(
            Array(0..<4),
            SteelMassPropertiesUpdate(mass: 2.0, com: .zero, inertia: diagI))

        var st = SteelState(model: solver.model)
        for w in 0..<4 { st.appliedTau[w] = 10.0 }
        solver.upload(st, resetSolverHistory: true)
        try solver.run(steps: 1, dt: 0.01)
        solver.download(into: &st)

        // F = 10 N, m = 2 kg, dt = 0.01 s -> v = 0.05 m/s (stale baked m=1 kg would give 0.10 m/s!)
        for w in 0..<4 {
            XCTAssertEqual(st.qd[w], 0.05, accuracy: 1e-4, "Stale baked mass was used after live model edit!")
        }
    }

    func testDifferentialVerificationGateRejectsFailure() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-gate-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let model = makeConstrainedChainModel(worlds: 4, groundEnabled: false)
        let solver = try SteelMetalSolver(model: model, options: SteelOptions())
        let cache = SteelMetalBinaryCache()

        // Impossible negative tolerance forces verification gate failure -> safe fallback.
        let rFallback = try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            verifyOnFirstBake: true,
            verifyTolerance: -1.0,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: true,
            binaryCache: cache))
        XCTAssertFalse(rFallback.injected)
        XCTAssertEqual(rFallback.verificationPassed, false)
        XCTAssertNil(solver.compiledFullStepHook)

        // With fallback disabled, verification failure throws SteelCompilationError.verificationFailed.
        XCTAssertThrowsError(try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            verifyOnFirstBake: true,
            verifyTolerance: -1.0,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache)))
    }

    func testStagedDynamicsFissionCompilesOnMetalGPU() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let model = make30DofBranchedTreeModel()
        let cpu = SteelCPUSolver(model: model, options: SteelOptions())

        let decision = cpu.chooseCompilationPlan(
            worldCount: 128,
            hasDynamicContacts: true,
            config: SteelBakeConfig(fissionDofThreshold: 28))
        XCTAssertEqual(decision.strategy, .stagedDynamics)

        guard let staged = cpu.traceWorldStagedDynamics(world: 0) else {
            return XCTFail("traceWorldStagedDynamics returned nil")
        }
        let summary = staged.summary
        XCTAssertGreaterThan(summary.stage0.totalNodes, 0)
        XCTAssertGreaterThan(summary.stage1.totalNodes, 0)
        XCTAssertGreaterThan(summary.hnzCount, 0)
        XCTAssertEqual(summary.hnzCount, summary.lnzCount)

        let msl = staged.emitMetal(prefix: "tree30", scheduleLiveRange: true)
        XCTAssertTrue(msl.contains("kernel void tree30_stage0("))
        XCTAssertTrue(msl.contains("kernel void tree30_stage1("))

        let opts = MTLCompileOptions()
        opts.fastMathEnabled = true
        let lib = try device.makeLibrary(source: msl, options: opts)
        let fn0 = try XCTUnwrap(lib.makeFunction(name: "tree30_stage0"))
        let fn1 = try XCTUnwrap(lib.makeFunction(name: "tree30_stage1"))
        let pso0 = try device.makeComputePipelineState(function: fn0)
        let pso1 = try device.makeComputePipelineState(function: fn1)
        XCTAssertGreaterThan(pso0.maxTotalThreadsPerThreadgroup, 0)
        XCTAssertGreaterThan(pso1.maxTotalThreadsPerThreadgroup, 0)
    }

    func testCompiledThroughputBenchmark() throws {
        guard ProcessInfo.processInfo.environment["STEEL_HEAVY"] == "1" else {
            throw XCTSkip("heavy tier: STEEL_HEAVY=1")
        }
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-bench-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let worlds = 1024
        let dt: Float = 1.0 / 240.0

        // 1. Contact-free 4-DOF constrained chain (16 PGS iters): rolled vs unrolled compile + W=1024 throughput
        do {
            let model = makeConstrainedChainModel(worlds: worlds, groundEnabled: false)
            var opt = SteelOptions()
            opt.iterations = 16
            let baseSolver = try SteelMetalSolver(model: model, options: opt)
            let compSolver = try SteelMetalSolver(model: model, options: opt)

            let cacheCold = SteelMetalBinaryCache()
            let rUnrolled = try compSolver.compile(options: SteelCompilationOptions(
                mode: .fullStep,
                bakeConfig: SteelBakeConfig(loopRolledPGS: false),
                verifyOnFirstBake: false,
                cacheDirectory: tempDir,
                binaryCache: SteelMetalBinaryCache()))
            let rRolledCold = try compSolver.compile(options: SteelCompilationOptions(
                mode: .fullStep,
                bakeConfig: SteelBakeConfig(loopRolledPGS: true),
                verifyOnFirstBake: true,
                cacheDirectory: tempDir,
                binaryCache: cacheCold))
            let rRolledArchive = try compSolver.compile(options: SteelCompilationOptions(
                mode: .fullStep,
                bakeConfig: SteelBakeConfig(loopRolledPGS: true),
                verifyOnFirstBake: false,
                cacheDirectory: tempDir,
                binaryCache: SteelMetalBinaryCache()))
            let rRolledMem = try compSolver.compile(options: SteelCompilationOptions(
                mode: .fullStep,
                bakeConfig: SteelBakeConfig(loopRolledPGS: true),
                verifyOnFirstBake: false,
                cacheDirectory: tempDir,
                binaryCache: cacheCold))

            let st0 = SteelState(model: model)
            baseSolver.upload(st0, resetSolverHistory: true)
            compSolver.upload(st0, resetSolverHistory: true)
            for _ in 0..<5 {
                try baseSolver.run(steps: 4, dt: dt)
                try compSolver.run(steps: 4, dt: dt)
            }
            let batches = 50
            let t0 = CFAbsoluteTimeGetCurrent()
            for _ in 0..<batches { try baseSolver.run(steps: 4, dt: dt) }
            let baseSec = CFAbsoluteTimeGetCurrent() - t0
            let t1 = CFAbsoluteTimeGetCurrent()
            for _ in 0..<batches { try compSolver.run(steps: 4, dt: dt) }
            let compSec = CFAbsoluteTimeGetCurrent() - t1

            let totalWorldSteps = Double(worlds * batches * 4)
            print(String(format: "BENCH_CHAIN4_COMPILE unrolled=%.1fms rolled_cold=%.1fms archive=%.1fms mem=%.3fms",
                         rUnrolled.compileSeconds * 1e3, rRolledCold.compileSeconds * 1e3,
                         rRolledArchive.compileSeconds * 1e3, rRolledMem.compileSeconds * 1e3))
            print(String(format: "BENCH_CHAIN4_THROUGHPUT W=%d base=%.2fM/s compiled=%.2fM/s speedup=%.2fx",
                         worlds, totalWorldSteps / baseSec / 1e6, totalWorldSteps / compSec / 1e6, baseSec / compSec))
        }

        // 2. Ground-contact 12-DOF biped: drop-in dynamics hook W=1024 throughput + archive cache
        do {
            let model = makeFreeBipedModel(worlds: worlds, groundEnabled: true)
            var opt = SteelOptions()
            opt.iterations = 8
            let baseSolver = try SteelMetalSolver(model: model, options: opt)
            let compSolver = try SteelMetalSolver(model: model, options: opt)

            let cacheCold = SteelMetalBinaryCache()
            let rCold = try compSolver.compile(options: SteelCompilationOptions(
                mode: .automatic,
                verifyOnFirstBake: true,
                cacheDirectory: tempDir,
                binaryCache: cacheCold))
            let rArchive = try compSolver.compile(options: SteelCompilationOptions(
                mode: .automatic,
                verifyOnFirstBake: false,
                cacheDirectory: tempDir,
                binaryCache: SteelMetalBinaryCache()))
            let rMem = try compSolver.compile(options: SteelCompilationOptions(
                mode: .automatic,
                verifyOnFirstBake: false,
                cacheDirectory: tempDir,
                binaryCache: cacheCold))

            let st0 = SteelState(model: model)
            baseSolver.upload(st0, resetSolverHistory: true)
            compSolver.upload(st0, resetSolverHistory: true)
            for _ in 0..<5 {
                try baseSolver.run(steps: 4, dt: dt)
                try compSolver.run(steps: 4, dt: dt)
            }
            let batches = 30
            let t0 = CFAbsoluteTimeGetCurrent()
            for _ in 0..<batches { try baseSolver.run(steps: 4, dt: dt) }
            let baseSec = CFAbsoluteTimeGetCurrent() - t0
            let t1 = CFAbsoluteTimeGetCurrent()
            for _ in 0..<batches { try compSolver.run(steps: 4, dt: dt) }
            let compSec = CFAbsoluteTimeGetCurrent() - t1

            let totalWorldSteps = Double(worlds * batches * 4)
            print(String(format: "BENCH_BIPED12_COMPILE cold=%.1fms archive=%.1fms mem=%.3fms nodes=%d peak=%d->%d",
                         rCold.compileSeconds * 1e3, rArchive.compileSeconds * 1e3, rMem.compileSeconds * 1e3,
                         rCold.stats?.totalNodes ?? 0,
                         rCold.stats?.peakLiveValues ?? 0, rCold.stats?.scheduledPeakLiveValues ?? 0))
            print(String(format: "BENCH_BIPED12_THROUGHPUT W=%d base=%.2fM/s compiled=%.2fM/s speedup=%.2fx",
                         worlds, totalWorldSteps / baseSec / 1e6, totalWorldSteps / compSec / 1e6, baseSec / compSec))
        }
    }
}
