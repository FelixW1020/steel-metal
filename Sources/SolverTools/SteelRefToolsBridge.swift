// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import Solver
import SteelRefBase
import SteelRefSolver
import SteelRefTools

@inline(__always)
private func codegenTargetToCRef(_ target: SteelCodegenTarget) -> Int32 {
    switch target {
    case .cpp20: return Int32(STEEL_REF_CODEGEN_CPP20.rawValue)
    case .metalSL: return Int32(STEEL_REF_CODEGEN_METAL_SL.rawValue)
    case .cuda: return Int32(STEEL_REF_CODEGEN_CUDA.rawValue)
    }
}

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

/// Optional symbolic tracing, kernel codegen, articulation baking, and differential verification
/// extensions on `SteelCPUSolver`. Kept in `SolverTools` so core `Solver` builds and links
/// without any dependency on `SteelRefTools`.
extension SteelCPUSolver {
    /// Trace forward kinematics of articulation `art` directly from the solver's live authoritative model.
    public func traceArticulationFK(art: Int) -> SteelTraceTape? {
        steel_ref_trace_solver_articulation_fk(refSolver, Int32(art)).map(SteelTraceTape.init)
    }

    /// Trace fused FK -> ID -> Tau -> CRBA -> Cholesky -> Predictor dynamics of articulation `art`
    /// directly from the solver's live authoritative model and options.
    /// Time step `dt` is evaluated dynamically as a runtime symbolic input at step time; the optional
    /// `dt` parameter is retained for source compatibility and ignored.
    public func traceArticulationDynamics(art: Int, dt: Float = 0) -> SteelTraceTape? {
        _ = dt
        return steel_ref_trace_solver_articulation_dynamics(refSolver, Int32(art)).map(SteelTraceTape.init)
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

    /// Bake articulation `art`'s dynamics from the solver's live authoritative model and options
    /// into a `TraceTape`-backed specialization kernel and inject it into this solver's
    /// `SpecializationRegistry`. Subsequent live model/option edits automatically invalidate stale
    /// baked kernels and fall back to the general reference until re-baked.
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
        let rc = steel_ref_registry_register_baked_solver_articulation(
            reg, refSolver, Int32(art), byMorphologyHash)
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
