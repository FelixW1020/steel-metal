// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
import Collision
import Foundation
import Metal
import Scene
import Solver
import SolverTools
import simd

/// Shared-memory buffer backing CPU simulation views. Uses a shared `MTLBuffer` when a Metal
/// device is available so `.numpy()`, `.mlx()`, and `__dlpack__` all work zero-copy on unified
/// memory, and falls back to 16-byte aligned host memory on headless non-Metal hosts.
private final class CPUBufferStorage {
    let mtlBuffer: MTLBuffer?
    let pointer: UnsafeMutableRawPointer
    let byteLength: Int
    private let ownsAllocation: Bool

    init(floatCount: Int, device: MTLDevice?) throws {
        let bytes = max(floatCount, 1) * MemoryLayout<Float>.stride
        self.byteLength = bytes
        if let device {
            guard let buf = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot allocate shared CPU state buffer")
            }
            memset(buf.contents(), 0, bytes)
            self.mtlBuffer = buf
            self.pointer = buf.contents()
            self.ownsAllocation = false
        } else {
            let raw = UnsafeMutableRawPointer.allocate(byteCount: bytes, alignment: 16)
            raw.initializeMemory(as: UInt8.self, repeating: 0, count: bytes)
            self.mtlBuffer = nil
            self.pointer = raw
            self.ownsAllocation = true
        }
    }

    deinit {
        if ownsAllocation {
            pointer.deallocate()
        }
    }

    var floats: UnsafeMutablePointer<Float> {
        pointer.assumingMemoryBound(to: Float.self)
    }
}

/// Snapshot captured from a `SteelCPUSimulation`.
final class SteelCPUSnapshot {
    weak var owner: SteelCPUSimulation?
    let worlds: [Int]
    let refSnapshot: SteelRefWorldSnapshot
    let status: [UInt8]
    let parentWrenches: [Float]?

    init(
        owner: SteelCPUSimulation,
        worlds: [Int],
        refSnapshot: SteelRefWorldSnapshot,
        status: [UInt8],
        parentWrenches: [Float]?
    ) {
        self.owner = owner
        self.worlds = worlds
        self.refSnapshot = refSnapshot
        self.status = status
        self.parentWrenches = parentWrenches
    }
}

private struct CPUExternalCollision {
    let producer: RigidContactCPUProducer
    let bodyTargets: [Int]
    let contactCapacity: Int
}

/// Adapts the C/C++20 `SteelRef` CPU reference solver (`SteelCPUSolver`) to the shared C ABI
/// buffer layout, mirroring `SteelColoredSimulation` with zero-copy unified-memory buffers.
final class SteelCPUSimulation {
    let solver: SteelCPUSolver
    let worlds: Int
    let coordsPerWorld: Int
    let dofsPerWorld: Int
    let linksPerWorld: Int
    let dt: Float
    let failurePolicy: SteelResidentFailurePolicy
    let contacts: steel_contacts
    let device: MTLDevice?

    private let observables: SteelObservables
    private let externalCollision: CPUExternalCollision?
    private var state: SteelState
    private var resetState: SteelState
    private(set) var status: [UInt8]
    private(set) var substepCount: UInt64 = 0
    private(set) var lastStepUsedCompiled: Bool = false
    var readsBodyWrenches: Bool = false

    private let coordinatesStorage: CPUBufferStorage
    private let velocitiesStorage: CPUBufferStorage
    private let controlsStorage: CPUBufferStorage
    private let bodyPositionsStorage: CPUBufferStorage
    private let bodyRotationsStorage: CPUBufferStorage
    private let parentWrenchesStorage: CPUBufferStorage?

    /// Per body across all worlds: turn from the compiled (principal-axes) frame back to the
    /// authored link frame; nil when every body is compiled in its link frame.
    private var linkFrames: [Quat]?

    var model: SteelModel { solver.model }
    var time: Double { state.time }

    init(
        model: SteelModel,
        options: SteelOptions,
        configuration: SteelSolverConfiguration,
        capacity: SteelCapacity,
        worlds: Int,
        dt: Float,
        failurePolicy: SteelResidentFailurePolicy,
        contacts: steel_contacts,
        principalRotations: [Quat] = [],
        externalProducer: RigidContactCPUProducer? = nil,
        bodyTargets: [Int] = [],
        device: MTLDevice?
    ) throws {
        if options.observables.contains(.bodyParentForce) && !model.closureBodyA.isEmpty {
            throw SteelCError(
                Int32(STEEL_ERROR_UNSUPPORTED),
                "body_parent_f is not supported on models with loop closures")
        }
        let contactStorage: SteelContactStorage = externalProducer != nil ? .externalOnly : .compatible
        let cpuSolver = try SteelCPUSolver(
            model: model,
            options: options,
            configuration: configuration,
            capacity: capacity,
            contactStorage: contactStorage)
        self.solver = cpuSolver
        self.worlds = worlds
        self.coordsPerWorld = cpuSolver.model.coordCount / worlds
        self.dofsPerWorld = cpuSolver.model.dofCount / worlds
        self.linksPerWorld = cpuSolver.model.bodyCount / worlds
        self.dt = dt
        self.failurePolicy = failurePolicy
        self.contacts = contacts
        self.device = device
        self.observables = options.observables
        if let externalProducer {
            let cap = max(capacity.maxContactPairsPerWorld * 8 * worlds, 64)
            self.externalCollision = CPUExternalCollision(
                producer: externalProducer,
                bodyTargets: bodyTargets,
                contactCapacity: cap)
        } else {
            self.externalCollision = nil
        }

        let initial = SteelState(model: cpuSolver.model)
        self.state = initial
        self.resetState = initial
        self.status = Array(repeating: 0, count: worlds)

        self.coordinatesStorage = try CPUBufferStorage(floatCount: worlds * coordsPerWorld, device: device)
        self.velocitiesStorage = try CPUBufferStorage(floatCount: worlds * dofsPerWorld, device: device)
        self.controlsStorage = try CPUBufferStorage(
            floatCount: 3 * worlds * dofsPerWorld + 6 * worlds * linksPerWorld,
            device: device)
        self.bodyPositionsStorage = try CPUBufferStorage(floatCount: 4 * worlds * linksPerWorld, device: device)
        self.bodyRotationsStorage = try CPUBufferStorage(floatCount: 4 * worlds * linksPerWorld, device: device)
        if options.observables.contains(.bodyParentForce) {
            self.parentWrenchesStorage = try CPUBufferStorage(floatCount: 6 * worlds * linksPerWorld, device: device)
        } else {
            self.parentWrenchesStorage = nil
        }

        self.linkFrames = Self.buildInverseLinkFrames(
            principalRotations,
            worlds: worlds,
            linksPerWorld: linksPerWorld)

        let totalDofs = worlds * dofsPerWorld
        let ctrl = controlsStorage.floats
        Self.write(state.targetPos, to: ctrl)
        Self.write(state.targetVel, to: ctrl + totalDofs)
        Self.write(state.appliedTau, to: ctrl + 2 * totalDofs)

        publish(includeParentWrenches: false)
    }

    // MARK: - External CPU Collision Pipelines

    static func makeExternalPipeline(
        builder: SteelCollisionGeometry,
        worlds: Int,
        dt: Float,
        margin: Float,
        linkFriction: [Float]?
    ) throws -> (
        producer: RigidContactCPUProducer,
        bodyTargets: [Int],
        contactBodyOfShape: [Int32],
        patchLeaves: [SteelContactPatchLeaf]
    ) {
        let links = builder.links, shapes = builder.shapes
        let perWorld = links.count
        var scene = PhysicsScene(name: "steel-c-cpu")
        scene.settings.dt = dt
        scene.settings.collisionMargin = margin
        scene.settings.frictionCombineMode = .average
        scene.settings.restitutionCombineMode = .average
        var identities: [RigidContactShapeIdentity] = []
        for w in 0..<worlds {
            let base = scene.bodies.count
            for _ in 0..<perWorld {
                scene.addBody(
                    size: F3(repeating: 0.1), density: 0, friction: 0.8, position: .zero, mass: 1,
                    diagonalInertia: F3(repeating: 1),
                    collisionEnabled: false)
            }
            for (index, shape) in shapes.enumerated() {
                let body = base + shape.link
                let friction = linkFriction?[w * perWorld + shape.link] ?? shape.friction
                let position = shape.pose.position, rotation = shape.pose.rotation
                if shape.type == steel_shape_type(STEEL_SHAPE_CONVEX_HULL) {
                    scene.addConvexCollider(
                        body: body, vertices: shape.vertices, friction: friction,
                        restitution: shape.restitution, localPosition: position,
                        localRotation: rotation, collisionGroup: shape.group)
                } else {
                    let (size, kind): (F3, BodyShape)
                    switch shape.type {
                    case steel_shape_type(STEEL_SHAPE_PLANE):
                        (size, kind) = (F3(2 * shape.size.x, 2 * shape.size.y, 0), .box)
                    case steel_shape_type(STEEL_SHAPE_SPHERE):
                        (size, kind) = (F3(repeating: 2 * shape.size.x), .sphere)
                    case steel_shape_type(STEEL_SHAPE_BOX):
                        (size, kind) = (2 * shape.size, .box)
                    case steel_shape_type(STEEL_SHAPE_CYLINDER):
                        (size, kind) = (shape.size, .cylinder)
                    case steel_shape_type(STEEL_SHAPE_CONE):
                        (size, kind) = (shape.size, .cone)
                    case steel_shape_type(STEEL_SHAPE_ELLIPSOID):
                        (size, kind) = (shape.size, .ellipsoid)
                    case steel_shape_type(STEEL_SHAPE_CAPSULE):
                        (size, kind) = (F3(2 * shape.size.y, shape.size.x, 0), .capsule)
                    default:
                        preconditionFailure("shape type \(shape.type) was rejected when the shape was added")
                    }
                    scene.addCollider(
                        body: body, size: size, friction: friction, restitution: shape.restitution,
                        localPosition: position, localRotation: rotation, shape: kind,
                        convexAssetID: nil, collisionGroup: shape.group)
                }
                scene.colliders[scene.colliders.count - 1].isInfinitePlane =
                    shape.type == steel_shape_type(STEEL_SHAPE_PLANE)
                    && shape.size.x == 0 && shape.size.y == 0
                scene.colliders[scene.colliders.count - 1].contactGap = shape.contactGap
                scene.colliders[scene.colliders.count - 1].surfaceMargin = shape.surfaceMargin
                identities.append(RigidContactShapeIdentity(shape: Int32(index), world: Int32(w)))
            }
            for (index, link) in links.enumerated() where link.parent >= 0 {
                scene.addCollisionExclusion(bodyA: base + link.parent, bodyB: base + index)
            }
        }
        var contactBodies = shapes.map { Int32($0.link) }
        if builder.ground.enabled {
            scene.addBody(
                size: F3(repeating: 1), density: 0, friction: builder.ground.friction,
                restitution: builder.ground.restitution, position: .zero)
            scene.colliders[scene.colliders.count - 1].isInfinitePlane = true
            scene.colliders[scene.colliders.count - 1].contactGap = builder.groundContactGap
            scene.colliders[scene.colliders.count - 1].surfaceMargin = builder.groundSurfaceMargin
            identities.append(RigidContactShapeIdentity(shape: Int32(shapes.count), world: -1))
            contactBodies.append(-1)
        }
        let shapeCount = shapes.count
        var excludedShapePairs: [SIMD2<Int32>] = []
        excludedShapePairs.reserveCapacity(worlds * builder.filters.count)
        for w in 0..<worlds {
            let base = w * shapeCount
            for pair in builder.filters {
                excludedShapePairs.append(SIMD2(Int32(base + pair.0), Int32(base + pair.1)))
            }
        }
        let filter = RigidCollisionFilter(excludedShapePairs: excludedShapePairs)
        let producer: RigidContactCPUProducer
        do {
            producer = try RigidContactCPUProducer(scene: scene, filter: filter)
            try producer.configureRigidContactExport(
                shapes: identities,
                worldOrigins: Array(repeating: .zero, count: worlds))
        } catch let error as CollisionSceneError {
            throw SteelCError.invalid("collision shapes: \(error)")
        } catch let error as CollisionConfigurationError {
            throw SteelCError.invalid("collision shapes: \(error)")
        }
        let bodyTargets = Array(0..<(worlds * perWorld))
        let patchLeaves: [SteelContactPatchLeaf] = identities.enumerated().compactMap { i, identity in
            guard identity.world <= 0 else { return nil }
            return SteelContactPatchLeaf(scene.colliders[i], in: scene, owner: contactBodies[Int(identity.shape)])
        }
        return (producer, bodyTargets, contactBodies, patchLeaves)
    }

    static func makeExternalPipeline(
        binding: RigidContactBinding,
        linkFriction: [Float]?
    ) throws -> (producer: RigidContactCPUProducer, bodyTargets: [Int]) {
        var scene = binding.scene
        if let linkFriction {
            var steelOfSceneBody: [Int: Int] = [:]
            for (steel, body) in binding.bodyTargets.enumerated() { steelOfSceneBody[body] = steel }
            for c in scene.colliders.indices {
                if let steel = steelOfSceneBody[scene.colliders[c].body] {
                    scene.colliders[c].friction = linkFriction[steel]
                    scene.colliders[c].dynamicFriction = linkFriction[steel]
                }
            }
        }
        do {
            let producer = try RigidContactCPUProducer(scene: scene, filter: binding.filter)
            if let identities = binding.identities {
                try producer.configureRigidContactExport(shapes: identities, worldOrigins: binding.worldOrigins)
            }
            return (producer, binding.bodyTargets)
        } catch let error as CollisionSceneError {
            throw SteelCError.invalid("collision shapes: \(error)")
        } catch let error as CollisionConfigurationError {
            throw SteelCError.invalid("collision shapes: \(error)")
        }
    }

    // MARK: - Buffer Views

    func rawView(
        _ id: Int
    ) throws -> (data: UnsafeMutableRawPointer, mtlBuffer: MTLBuffer?, offset: Int, shape: [Int], writable: Bool) {
        let dofBlock = worlds * dofsPerWorld * MemoryLayout<Float>.stride
        switch id {
        case STEEL_BUFFER_JOINT_Q:
            return (
                coordinatesStorage.pointer, coordinatesStorage.mtlBuffer, 0,
                [worlds, coordsPerWorld], false)
        case STEEL_BUFFER_JOINT_QD:
            return (
                velocitiesStorage.pointer, velocitiesStorage.mtlBuffer, 0,
                [worlds, dofsPerWorld], false)
        case STEEL_BUFFER_TARGET_POS:
            return (
                controlsStorage.pointer, controlsStorage.mtlBuffer, 0,
                [worlds, dofsPerWorld], true)
        case STEEL_BUFFER_TARGET_VEL:
            return (
                controlsStorage.pointer.advanced(by: dofBlock), controlsStorage.mtlBuffer, dofBlock,
                [worlds, dofsPerWorld], true)
        case STEEL_BUFFER_JOINT_TORQUE:
            return (
                controlsStorage.pointer.advanced(by: 2 * dofBlock), controlsStorage.mtlBuffer, 2 * dofBlock,
                [worlds, dofsPerWorld], true)
        case STEEL_BUFFER_BODY_POSITION:
            return (
                bodyPositionsStorage.pointer, bodyPositionsStorage.mtlBuffer, 0,
                [worlds, linksPerWorld, 4], false)
        case STEEL_BUFFER_BODY_ROTATION:
            return (
                bodyRotationsStorage.pointer, bodyRotationsStorage.mtlBuffer, 0,
                [worlds, linksPerWorld, 4], false)
        case STEEL_BUFFER_BODY_WRENCH:
            readsBodyWrenches = true
            return (
                controlsStorage.pointer.advanced(by: 3 * dofBlock), controlsStorage.mtlBuffer, 3 * dofBlock,
                [worlds, linksPerWorld, 6], true)
        case STEEL_BUFFER_BODY_PARENT_F:
            guard observables.contains(.bodyParentForce), let pw = parentWrenchesStorage else {
                throw SteelCError.invalid("body_parent_f was not requested at construction")
            }
            return (pw.pointer, pw.mtlBuffer, 0, [worlds, linksPerWorld, 6], false)
        default:
            throw SteelCError.invalid("unknown buffer id \(id)")
        }
    }

    func mtlView(_ id: Int) throws -> (buffer: MTLBuffer, offset: Int, shape: [Int], writable: Bool) {
        let v = try rawView(id)
        guard let buf = v.mtlBuffer else {
            throw SteelCError(Int32(STEEL_ERROR_METAL), "Metal buffer view is unavailable without a Metal device")
        }
        return (buf, v.offset, v.shape, v.writable)
    }

    // MARK: - Stepping

    @discardableResult
    func step(substeps: Int) throws -> Int {
        guard substeps >= 1 else {
            throw SteelCError.invalid("substeps must be at least 1")
        }
        if failurePolicy == .strict && status.contains(where: { $0 & UInt8(STEEL_WORLD_FAILED) != 0 }) {
            throw SteelCError(Int32(STEEL_ERROR_SIM_FAILED), "restore failed worlds before stepping again")
        }

        for w in 0..<worlds {
            status[w] &= UInt8(STEEL_WORLD_FAILED)
        }

        let ctrl = controlsStorage.floats
        let totalDofs = worlds * dofsPerWorld
        if totalDofs > 0 {
            state.targetPos = Array(UnsafeBufferPointer(start: ctrl, count: totalDofs))
            state.targetVel = Array(UnsafeBufferPointer(start: ctrl + totalDofs, count: totalDofs))
            state.appliedTau = Array(UnsafeBufferPointer(start: ctrl + 2 * totalDofs, count: totalDofs))
        }
        if readsBodyWrenches {
            let wrenchFloats = 6 * worlds * linksPerWorld
            state.bodyWrenches = wrenchFloats > 0
                ? Array(UnsafeBufferPointer(start: ctrl + 3 * totalDofs, count: wrenchFloats))
                : []
        } else {
            state.bodyWrenches = []
        }

        var completed = 0
        var usedCompiled = false
        for _ in 0..<substeps {
            let compiledActive = solver.hasCompiledHooks
            do {
                if let ext = externalCollision {
                    let poses = solver.bodyPoseStream(state, sceneBodyOfSteelBody: ext.bodyTargets)
                    let stream = try ext.producer.detect(
                        poses: poses, capacity: ext.contactCapacity, predictionHorizon: dt)
                    try solver.step(&state, contacts: stream, dt: dt)
                } else {
                    try solver.stepChecked(&state, dt: dt)
                }
            } catch let error as SteelStepError {
                switch error {
                case .rowCapacityExceeded(let usage):
                    var bad = [Int]()
                    for (w, u) in usage.enumerated() where w < worlds && u.overflowed { bad.append(w) }
                    if bad.isEmpty { bad = Array(0..<worlds) }
                    try handleWorldFailure(
                        worlds: bad,
                        lastBit: UInt8(STEEL_WORLD_LAST_CAPACITY),
                        strictError: error)
                    completed += 1
                    substepCount += 1
                    continue
                case .nonFiniteState:
                    let bad = nonFiniteWorlds()
                    try handleWorldFailure(
                        worlds: bad.isEmpty ? Array(0..<worlds) : bad,
                        lastBit: UInt8(STEEL_WORLD_LAST_NON_FINITE),
                        strictError: error)
                    completed += 1
                    substepCount += 1
                    continue
                }
            } catch let error as SteelContactStreamError {
                switch error {
                case .pairCapacityExceeded(let w, _, _):
                    let bad = (0..<worlds).contains(w) ? [w] : Array(0..<worlds)
                    try handleWorldFailure(
                        worlds: bad,
                        lastBit: UInt8(STEEL_WORLD_LAST_CONTACTS),
                        strictError: error)
                    completed += 1
                    substepCount += 1
                    continue
                case .capacityExceeded:
                    try handleWorldFailure(
                        worlds: Array(0..<worlds),
                        lastBit: UInt8(STEEL_WORLD_LAST_CONTACTS),
                        strictError: error)
                    completed += 1
                    substepCount += 1
                    continue
                default:
                    publish(includeParentWrenches: false)
                    throw error
                }
            }

            let badNonFinite = nonFiniteWorlds()
            if !badNonFinite.isEmpty {
                try handleWorldFailure(
                    worlds: badNonFinite,
                    lastBit: UInt8(STEEL_WORLD_LAST_NON_FINITE),
                    strictError: SteelCError(
                        Int32(STEEL_ERROR_NON_FINITE),
                        "CPU stepping produced non-finite state"))
            }

            completed += 1
            substepCount += 1
            if compiledActive && solver.hasCompiledHooks {
                usedCompiled = true
            }
        }

        lastStepUsedCompiled = usedCompiled
        publish(includeParentWrenches: observables.contains(.bodyParentForce))
        return completed
    }

    private func nonFiniteWorlds() -> [Int] {
        var bad: [Int] = []
        for w in 0..<worlds {
            let qRange = w * coordsPerWorld..<(w + 1) * coordsPerWorld
            let vRange = w * dofsPerWorld..<(w + 1) * dofsPerWorld
            if !state.q[qRange].allSatisfy(\.isFinite) || !state.qd[vRange].allSatisfy(\.isFinite) {
                bad.append(w)
            }
        }
        return bad
    }

    private func handleWorldFailure(worlds bad: [Int], lastBit: UInt8, strictError: Error) throws {
        switch failurePolicy {
        case .strict:
            for w in bad { status[w] |= UInt8(STEEL_WORLD_FAILED) | lastBit }
            publish(includeParentWrenches: false)
            throw strictError
        case .isolate:
            for w in bad { status[w] |= UInt8(STEEL_WORLD_FAILED) | lastBit }
        case .autoReset:
            var resetMask = [Bool](repeating: false, count: worlds)
            for w in bad {
                status[w] = (status[w] & ~UInt8(STEEL_WORLD_FAILED)) | lastBit
                resetMask[w] = true
                let qRange = w * coordsPerWorld..<(w + 1) * coordsPerWorld
                let vRange = w * dofsPerWorld..<(w + 1) * dofsPerWorld
                state.q[qRange] = resetState.q[qRange]
                state.qd[vRange] = resetState.qd[vRange]
            }
            try solver.resetHistory(worldMask: resetMask)
            zeroParentWrenches(worlds: bad)
        }
    }

    // MARK: - State, Reset, Branch, Snapshot

    func setState(q: [Float], qd: [Float]) throws {
        guard q.count == worlds * coordsPerWorld else {
            throw SteelCError.invalid("q has \(q.count) values, expected \(worlds * coordsPerWorld)")
        }
        guard qd.count == worlds * dofsPerWorld else {
            throw SteelCError.invalid("qd has \(qd.count) values, expected \(worlds * dofsPerWorld)")
        }
        try validateStateRows(q: q, qd: qd, rowCount: worlds)
        state.q = q
        state.qd = qd
        state.time = 0
        resetState.q = q
        resetState.qd = qd
        resetState.time = 0
        solver.resetHistory()
        status = Array(repeating: 0, count: worlds)
        zeroParentWrenches(worlds: Array(0..<worlds))
        publish(includeParentWrenches: false)
    }

    func writeState(
        _ slot: SteelResidentStateSlot,
        worlds selected: [Int],
        coordinates: SteelResidentSource,
        velocities: SteelResidentSource?
    ) throws {
        guard Set(selected).count == selected.count, selected.allSatisfy((0..<worlds).contains) else {
            throw SteelCError.invalid("world indices must be distinct and in range")
        }
        guard !selected.isEmpty else { return }

        let q = try readSource(coordinates, count: selected.count * coordsPerWorld)
        let v = try velocities.map { try readSource($0, count: selected.count * dofsPerWorld) }
            ?? Array(repeating: 0, count: selected.count * dofsPerWorld)
        try validateStateRows(q: q, qd: v, rowCount: selected.count)

        if slot == .reset {
            for (row, w) in selected.enumerated() {
                resetState.q[w * coordsPerWorld..<(w + 1) * coordsPerWorld] =
                    q[row * coordsPerWorld..<(row + 1) * coordsPerWorld]
                resetState.qd[w * dofsPerWorld..<(w + 1) * dofsPerWorld] =
                    v[row * dofsPerWorld..<(row + 1) * dofsPerWorld]
            }
        } else {
            var mask = [Bool](repeating: false, count: worlds)
            for (row, w) in selected.enumerated() {
                state.q[w * coordsPerWorld..<(w + 1) * coordsPerWorld] =
                    q[row * coordsPerWorld..<(row + 1) * coordsPerWorld]
                state.qd[w * dofsPerWorld..<(w + 1) * dofsPerWorld] =
                    v[row * dofsPerWorld..<(row + 1) * dofsPerWorld]
                mask[w] = true
                status[w] = 0
            }
            try solver.resetHistory(worldMask: mask)
            zeroParentWrenches(worlds: selected)
            publish(includeParentWrenches: false)
        }
    }

    func reset(mask: [Bool], historyOnly: Bool, allWorlds: Bool) throws {
        guard mask.count == worlds || mask.count == worlds + 1 else {
            throw SteelCError.invalid("mask has \(mask.count) entries, expected \(worlds) or \(worlds + 1)")
        }
        let selected = (0..<worlds).filter { mask[$0] }
        if allWorlds {
            solver.resetHistory()
        } else if !selected.isEmpty || (mask.count > worlds && mask[worlds]) {
            try solver.resetHistory(worldMask: mask)
        }
        zeroParentWrenches(worlds: selected)
        if historyOnly { return }
        guard !selected.isEmpty else { return }
        for w in selected {
            status[w] = 0
            let qRange = w * coordsPerWorld..<(w + 1) * coordsPerWorld
            let vRange = w * dofsPerWorld..<(w + 1) * dofsPerWorld
            state.q[qRange] = resetState.q[qRange]
            state.qd[vRange] = resetState.qd[vRange]
        }
        publish(includeParentWrenches: false)
    }

    func branch(from source: Int, to targets: [Int]) throws {
        guard (0..<worlds).contains(source) else {
            throw SteelCError.invalid("source world \(source) is out of range 0..<\(worlds)")
        }
        guard Set(targets).count == targets.count, targets.allSatisfy((0..<worlds).contains) else {
            throw SteelCError.invalid("target world indices must be distinct and in range")
        }
        let filtered = targets.filter { $0 != source }
        guard !filtered.isEmpty else { return }
        try solver.branch(state: &state, sourceWorld: source, targets: filtered)
        for t in filtered {
            status[t] = status[source]
        }
        if let pw = parentWrenchesStorage, linksPerWorld > 0 {
            let stride = linksPerWorld * 6
            let src = pw.floats.advanced(by: source * stride)
            for t in filtered {
                pw.floats.advanced(by: t * stride).update(from: src, count: stride)
            }
        }
        publish(includeParentWrenches: false)
    }

    func snapshot(worlds selected: [Int]?) throws -> SteelCPUSnapshot {
        let target = selected ?? Array(0..<worlds)
        guard !target.isEmpty else {
            throw SteelCError.invalid("snapshot requires at least one world")
        }
        guard Set(target).count == target.count, target.allSatisfy((0..<worlds).contains) else {
            throw SteelCError.invalid("snapshot world indices must be distinct and in range")
        }
        guard let refSnap = solver.snapshot(state: state, worlds: target) else {
            throw SteelCError(Int32(STEEL_ERROR_INTERNAL), "failed to capture CPU simulation snapshot")
        }
        let savedStatus = target.map { status[$0] }
        var savedWrenches: [Float]? = nil
        if let pw = parentWrenchesStorage {
            let stride = linksPerWorld * 6
            var copy = [Float](repeating: 0, count: target.count * stride)
            if stride > 0 {
                for (row, w) in target.enumerated() {
                    let src = UnsafeBufferPointer(start: pw.floats.advanced(by: w * stride), count: stride)
                    copy.replaceSubrange(row * stride..<(row + 1) * stride, with: src)
                }
            }
            savedWrenches = copy
        }
        return SteelCPUSnapshot(
            owner: self,
            worlds: target,
            refSnapshot: refSnap,
            status: savedStatus,
            parentWrenches: savedWrenches)
    }

    func restore(_ snap: SteelCPUSnapshot, worlds selected: [Int]?) throws {
        guard snap.owner === self else {
            throw SteelCError.invalid("snapshot does not belong to this simulation")
        }
        let targets = selected ?? snap.worlds
        guard Set(targets).count == targets.count, targets.allSatisfy((0..<worlds).contains) else {
            throw SteelCError.invalid("restore target worlds must be distinct and in range")
        }
        guard targets.count == snap.worlds.count || snap.worlds.count == 1 else {
            throw SteelCError.invalid(
                "snapshot holds \(snap.worlds.count) worlds, cannot restore into \(targets.count) targets")
        }
        guard !targets.isEmpty else { return }
        let savedTime = state.time
        try solver.restore(snap.refSnapshot, state: &state, targetWorlds: targets)
        state.time = savedTime
        for (i, w) in targets.enumerated() {
            let src = snap.worlds.count == 1 ? 0 : i
            status[w] = snap.status[src]
            if let pw = parentWrenchesStorage, let saved = snap.parentWrenches, linksPerWorld > 0 {
                let stride = linksPerWorld * 6
                saved.withUnsafeBufferPointer { buf in
                    if let base = buf.baseAddress {
                        pw.floats.advanced(by: w * stride).update(from: base.advanced(by: src * stride), count: stride)
                    }
                }
            }
        }
        publish(includeParentWrenches: false)
    }

    // MARK: - Live Edits & Observables

    func setWorldGravity(_ vectors: [SIMD3<Float>]) throws {
        try solver.setWorldGravity(vectors)
    }

    func setIterations(_ count: Int) throws {
        guard count >= 1 else {
            throw SteelCError.invalid("iterations must be positive")
        }
        guard solver.options.iterations != count else { return }
        solver.options.iterations = count
        invalidateCompiledHooks()
    }

    func updateShapeMaterial(
        body: Int, slot: Int, world: Int?, friction: Float?, restitution: Float?
    ) throws {
        if externalCollision != nil {
            throw SteelCError(
                Int32(STEEL_ERROR_UNSUPPORTED),
                "update_shape_material is not supported with the CPU external collision pipeline")
        }
        try solver.updateShapeMaterial(
            body: body, slot: slot, world: world, friction: friction, restitution: restitution)
    }

    func updateJointDOF(_ dof: Int, _ update: SteelJointDOFUpdate, world: Int?) throws {
        let selected = world.map { [$0] } ?? Array(0..<worlds)
        try solver.updateJointDOFs(selected.map { $0 * dofsPerWorld + dof }, update)
        invalidateCompiledHooks()
    }

    func updateLinkFrames(_ bodies: [Int], _ update: SteelLinkFrameUpdate) throws {
        try solver.updateLinkFrames(bodies, update)
        invalidateCompiledHooks()
        publish(includeParentWrenches: false)
    }

    func setBodyInertia(_ bodies: [Int], mass: Float, inertia: SIMD3<Float>) throws {
        try solver.setBodyInertia(bodies, mass: mass, inertia: inertia)
        invalidateCompiledHooks()
    }

    func setBodyMassProperties(_ bodies: [Int], _ update: SteelMassPropertiesUpdate) throws -> Quat? {
        let edited = try solver.setBodyMassProperties(bodies, update)
        invalidateCompiledHooks()
        publish(includeParentWrenches: false)
        return edited
    }

    func setLinkFrames(_ principalRotations: [Quat]) {
        linkFrames = Self.buildInverseLinkFrames(
            principalRotations,
            worlds: worlds,
            linksPerWorld: linksPerWorld)
        publish(includeParentWrenches: false)
    }

    func contactForces() -> [SteelContactForce] {
        solver.contactForces()
    }

    var bodyAwake: [Bool] {
        solver.bodyAwake
    }

    func setArticulationActivity(_ active: [Bool]) throws {
        try solver.setArticulationActivity(active)
    }

    func setBodyActive(_ body: Int, active: Bool) throws {
        try solver.setBodyActive(body, active: active)
    }

    func capacityFlags() -> [UInt32] {
        let raw = solver.constraintOverflow
        var out = [UInt32](repeating: 0, count: worlds + 1)
        for i in 0..<min(raw.count, worlds + 1) {
            out[i] = raw[i] ? 1 : 0
        }
        return out
    }

    // MARK: - Compilation

    func compile(options: steel_compile_options) throws -> steel_compile_report {
        switch options.mode {
        case steel_compile_mode(STEEL_COMPILE_MODE_DISABLED):
            clearCompiled()
            return fallbackReport()
        case steel_compile_mode(STEEL_COMPILE_MODE_FULL_STEP):
            if options.allow_fallback != 0 {
                clearCompiled()
                return fallbackReport()
            }
            throw SteelCError(
                Int32(STEEL_ERROR_UNSUPPORTED),
                "full_step compilation mode is only supported on the Metal backend; use 'auto' or 'dynamics' on CPU")
        case steel_compile_mode(STEEL_COMPILE_MODE_AUTO),
             steel_compile_mode(STEEL_COMPILE_MODE_DYNAMICS_STAGE):
            let report = try solver.compile(
                verify: options.verify != 0,
                verifyTolerance: options.verify_tolerance,
                verifySteps: Int(options.verify_steps),
                allowFallbackOnVerificationFailure: options.allow_fallback != 0)
            if !report.injected {
                lastStepUsedCompiled = false
            }
            var out = steel_compile_report()
            out.struct_size = UInt32(MemoryLayout<steel_compile_report>.size)
            out.strategy = steel_compile_strategy(
                report.injected ? STEEL_COMPILE_STRATEGY_CPU_BAKED : STEEL_COMPILE_STRATEGY_FALLBACK_GENERAL)
            out.cache_tier = steel_compile_cache_tier(STEEL_COMPILE_CACHE_NONE)
            out.backend = steel_backend(STEEL_BACKEND_CPU)
            out.dofs_per_world = UInt32(dofsPerWorld)
            out.world_count = UInt32(worlds)
            out.compile_ms = report.compileMs
            out.verification_passed = report.verificationPassed ? 1 : 0
            out.max_error = report.maxError
            out.injected = report.injected ? 1 : 0
            out.rolled_pgs = 0
            return out
        default:
            throw SteelCError.invalid("unknown compile mode \(options.mode)")
        }
    }

    func clearCompiled() {
        solver.clearCompiledHooks()
        lastStepUsedCompiled = false
    }

    private func invalidateCompiledHooks() {
        if solver.hasCompiledHooks {
            solver.clearCompiledHooks()
        }
        lastStepUsedCompiled = false
    }

    private func fallbackReport() -> steel_compile_report {
        var out = steel_compile_report()
        out.struct_size = UInt32(MemoryLayout<steel_compile_report>.size)
        out.strategy = steel_compile_strategy(STEEL_COMPILE_STRATEGY_FALLBACK_GENERAL)
        out.cache_tier = steel_compile_cache_tier(STEEL_COMPILE_CACHE_NONE)
        out.backend = steel_backend(STEEL_BACKEND_CPU)
        out.dofs_per_world = UInt32(dofsPerWorld)
        out.world_count = UInt32(worlds)
        out.compile_ms = 0
        out.verification_passed = 0
        out.max_error = 0
        out.injected = 0
        out.rolled_pgs = 0
        return out
    }

    // MARK: - Helpers

    private static func buildInverseLinkFrames(
        _ principalRotations: [Quat],
        worlds: Int,
        linksPerWorld: Int
    ) -> [Quat]? {
        let total = worlds * linksPerWorld
        guard !principalRotations.isEmpty, total > 0 else { return nil }
        let identity = SIMD4<Float>(0, 0, 0, 1)
        guard !principalRotations.allSatisfy({ $0.vector == identity }) else { return nil }
        if principalRotations.count == total {
            return principalRotations.map(\.inverse)
        }
        if principalRotations.count == linksPerWorld {
            let oneWorld = principalRotations.map(\.inverse)
            return Array(repeating: oneWorld, count: worlds).flatMap { $0 }
        }
        return nil
    }

    private func validateStateRows(q: [Float], qd: [Float], rowCount: Int) throws {
        guard q.allSatisfy(\.isFinite), qd.allSatisfy(\.isFinite) else {
            throw SteelCError.invalid("state contains non-finite values")
        }
        let m = solver.model
        let j0 = Int(m.worldJointStart[0])
        let j1 = Int(m.worldJointStart[1])
        let qBase0 = Int(m.worldCoordStart[0])
        for row in 0..<rowCount {
            let rowBase = row * coordsPerWorld
            for j in j0..<j1 {
                guard let type = SteelJointType(rawValue: m.jointType[j]),
                      type == .ball || type == .free
                else { continue }
                let localStart = Int(m.jointQStart[j]) - qBase0 + (type == .ball ? 0 : 3)
                let start = rowBase + localStart
                var sq = 0.0
                for k in 0..<4 {
                    let v = Double(q[start + k])
                    sq += v * v
                }
                guard abs(sq - 1.0) <= 0.001 else {
                    throw SteelCError.invalid("non-unit quaternion in row \(row) joint \(j - j0)")
                }
            }
        }
    }

    private func readSource(_ source: SteelResidentSource, count: Int) throws -> [Float] {
        switch source {
        case .host(let values):
            guard values.count == count else {
                throw SteelCError.invalid("wrong state buffer size (got \(values.count), expected \(count))")
            }
            return values
        case .device(let buffer, let offset):
            guard let device else {
                throw SteelCError(Int32(STEEL_ERROR_METAL), "device state source requires a Metal device")
            }
            let bytes = count * MemoryLayout<Float>.stride
            guard buffer.device.registryID == device.registryID, offset >= 0, offset % 4 == 0,
                  bytes <= buffer.length, offset <= buffer.length - bytes
            else {
                throw SteelCError.invalid("device state buffer range is invalid")
            }
            guard count > 0 else { return [] }
            let host: UnsafeRawPointer
            let staging: MTLBuffer?
            if buffer.storageMode == .shared {
                staging = nil
                host = UnsafeRawPointer(buffer.contents() + offset)
            } else {
                guard let copy = device.makeBuffer(length: bytes, options: .storageModeShared),
                      let cmd = device.makeCommandQueue()?.makeCommandBuffer(),
                      let blit = cmd.makeBlitCommandEncoder()
                else {
                    throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot read device state")
                }
                blit.copy(from: buffer, sourceOffset: offset, to: copy, destinationOffset: 0, size: bytes)
                blit.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                if let error = cmd.error { throw error }
                staging = copy
                host = UnsafeRawPointer(copy.contents())
            }
            return withExtendedLifetime(staging) {
                Array(UnsafeBufferPointer(start: host.assumingMemoryBound(to: Float.self), count: count))
            }
        }
    }

    private func zeroParentWrenches(worlds indices: [Int]) {
        guard let pw = parentWrenchesStorage, linksPerWorld > 0 else { return }
        let stride = linksPerWorld * 6
        let bytes = stride * MemoryLayout<Float>.stride
        for w in indices {
            memset(pw.pointer.advanced(by: w * bytes), 0, bytes)
        }
    }

    private static func write(_ values: [Float], to pointer: UnsafeMutablePointer<Float>) {
        values.withUnsafeBufferPointer {
            if let base = $0.baseAddress, !$0.isEmpty {
                pointer.update(from: base, count: $0.count)
            }
        }
    }

    private func publish(includeParentWrenches: Bool) {
        Self.write(state.q, to: coordinatesStorage.floats)
        Self.write(state.qd, to: velocitiesStorage.floats)
        let bodyStates = solver.worldBodyStates(state)
        let posPtr = bodyPositionsStorage.pointer.assumingMemoryBound(to: SIMD4<Float>.self)
        let rotPtr = bodyRotationsStorage.pointer.assumingMemoryBound(to: SIMD4<Float>.self)
        let totalBodies = worlds * linksPerWorld
        if let linkFrames, linkFrames.count == totalBodies {
            for i in 0..<min(bodyStates.count, totalBodies) {
                let pose = bodyStates[i].pose
                posPtr[i] = SIMD4(pose.position, 0)
                rotPtr[i] = (pose.rotation * linkFrames[i]).vector
            }
        } else {
            for i in 0..<min(bodyStates.count, totalBodies) {
                let pose = bodyStates[i].pose
                posPtr[i] = SIMD4(pose.position, 0)
                rotPtr[i] = pose.rotation.vector
            }
        }
        if includeParentWrenches, let pw = parentWrenchesStorage {
            let wrenches = solver.bodyParentForces()
            let dst = pw.floats
            for i in 0..<min(wrenches.count, totalBodies) {
                let f = wrenches[i].force
                let t = wrenches[i].torque
                let base = i * 6
                dst[base + 0] = f.x
                dst[base + 1] = f.y
                dst[base + 2] = f.z
                dst[base + 3] = t.x
                dst[base + 4] = t.y
                dst[base + 5] = t.z
            }
        }
    }
}
