// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CryptoKit
import Foundation
import Metal

/// Process-wide in-memory + on-disk `MTLBinaryArchive` cache for `ColoredSolver` compute pipelines.
///
/// `ColoredSolver` compiles scene-specialized kernels whose `makeComputePipelineState` (AIR -> GPU
/// ISA) can take several seconds when Metal's small system cache evicts them. Caching pipelines in
/// memory avoids recompiling when revisiting a scene in the same process, and persisting them to a
/// per-device `MTLBinaryArchive` under the user's caches directory avoids recompiling across
/// processes or after switching through many gallery scenes.
final class ColoredPipelineCache: @unchecked Sendable {
    static let shared = ColoredPipelineCache()

    private let lock = NSLock()
    private let saveQueue = DispatchQueue(label: "ai.skild.steel.colored-pipeline-archive", qos: .utility)

    private var memoryPipelines: [String: MTLComputePipelineState] = [:]
    private var archives: [UInt64: ArchiveState] = [:]

    private final class ArchiveState {
        let archive: MTLBinaryArchive
        let url: URL
        var knownKeys: Set<String>
        var pendingSave = false

        init(archive: MTLBinaryArchive, url: URL, knownKeys: Set<String>) {
            self.archive = archive
            self.url = url
            self.knownKeys = knownKeys
        }
    }

    private init() {}

    func prepareArchiveAsync(device: MTLDevice) {
        if ProcessInfo.processInfo.environment["STEEL_DISABLE_PIPELINE_CACHE"] == "1" {
            return
        }
        lock.lock()
        let alreadyLoaded = archives[device.registryID] != nil
        lock.unlock()
        if alreadyLoaded { return }
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            _ = self.loadOrCreateArchiveLocked(device: device)
            self.lock.unlock()
        }
    }

    func pipeline(
        device: MTLDevice,
        library: MTLLibrary,
        libraryKey: String,
        kernel: String,
        maxThreads: Int,
        label: String,
        stage: ColoredStage
    ) throws -> MTLComputePipelineState {
        let psoKey = "\(device.registryID)|\(libraryKey)|\(kernel)|\(maxThreads)"
        lock.lock()
        if let cached = memoryPipelines[psoKey] {
            lock.unlock()
            return cached
        }
        let state = loadOrCreateArchiveLocked(device: device)
        let inArchive = state?.knownKeys.contains(psoKey) ?? false
        lock.unlock()

        guard let fn = library.makeFunction(name: kernel) else {
            throw ColoredShaderError.missingKernel(stage)
        }
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = fn
        descriptor.maxTotalThreadsPerThreadgroup = maxThreads
        descriptor.label = label
        let pipeline: MTLComputePipelineState
        var archiveHit = false
        if let state {
            descriptor.binaryArchives = [state.archive]
            if let hit = try? device.makeComputePipelineState(
                descriptor: descriptor, options: [.failOnBinaryArchiveMiss], reflection: nil
            ) {
                pipeline = hit
                archiveHit = true
            } else {
                do {
                    pipeline = try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
                } catch {
                    throw ColoredShaderError.compile(stage: stage, message: "\(error)")
                }
            }
        } else {
            do {
                pipeline = try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
            } catch {
                throw ColoredShaderError.compile(stage: stage, message: "\(error)")
            }
        }

        lock.lock()
        memoryPipelines[psoKey] = pipeline
        if let state, !archiveHit, !inArchive {
            // Add to archive and schedule a debounced background serialize so scene load never blocks on disk I/O.
            if (try? state.archive.addComputePipelineFunctions(descriptor: descriptor)) != nil {
                state.knownKeys.insert(psoKey)
                if !state.pendingSave {
                    state.pendingSave = true
                    let archive = state.archive
                    let url = state.url
                    saveQueue.async { [weak self] in
                        self?.flushArchive(deviceID: device.registryID, archive: archive, url: url)
                    }
                }
            }
        }
        lock.unlock()
        return pipeline
    }

    private func loadOrCreateArchiveLocked(device: MTLDevice) -> ArchiveState? {
        if ProcessInfo.processInfo.environment["STEEL_DISABLE_PIPELINE_CACHE"] == "1" {
            return nil
        }
        if let existing = archives[device.registryID] {
            return existing
        }
        guard let cachesDir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first else {
            return nil
        }
        let dir = cachesDir.appendingPathComponent("steel-metal/colored-pipelines", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let deviceTag = SHA256.hash(data: Data("\(device.name)-\(device.registryID)".utf8))
            .prefix(6).map { String(format: "%02x", $0) }.joined()
        let url = dir.appendingPathComponent("v1-\(deviceTag).metallib")
        let desc = MTLBinaryArchiveDescriptor()
        if FileManager.default.fileExists(atPath: url.path) {
            desc.url = url
        }
        let archive: MTLBinaryArchive
        if let loaded = try? device.makeBinaryArchive(descriptor: desc) {
            archive = loaded
        } else {
            // Corrupt or OS-incompatible archive: start fresh.
            try? FileManager.default.removeItem(at: url)
            let fresh = MTLBinaryArchiveDescriptor()
            guard let created = try? device.makeBinaryArchive(descriptor: fresh) else { return nil }
            archive = created
        }
        let state = ArchiveState(archive: archive, url: url, knownKeys: [])
        archives[device.registryID] = state
        return state
    }

    private func flushArchive(deviceID: UInt64, archive: MTLBinaryArchive, url: URL) {
        lock.lock()
        archives[deviceID]?.pendingSave = false
        lock.unlock()
        let tmp = url.appendingPathExtension("tmp.\(ProcessInfo.processInfo.processIdentifier)")
        do {
            try archive.serialize(to: tmp)
            _ = try? FileManager.default.replaceItemAt(url, withItemAt: tmp)
        } catch {
            try? FileManager.default.removeItem(at: tmp)
        }
    }
}
