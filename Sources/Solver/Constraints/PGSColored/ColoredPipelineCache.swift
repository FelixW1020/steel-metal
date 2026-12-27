// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CryptoKit
import Foundation
import Metal

/// Process-wide in-memory + on-disk `MTLBinaryArchive` cache for `ColoredSolver` compute pipelines.
///
/// `ColoredSolver` compiles scene-specialized kernels whose `makeComputePipelineState` (AIR -> GPU
/// ISA) can take several seconds when Metal's small system cache evicts them. Caching pipelines in
/// memory avoids recompiling when revisiting a scene in the same process, and persisting each
/// compiled pipeline to its own immutable content-addressed `MTLBinaryArchive` shard under the
/// user's caches directory avoids recompiling across processes without cross-process write races.
final class ColoredPipelineCache: @unchecked Sendable {
    static let shared = ColoredPipelineCache()

    /// Maximum number of compiled pipelines retained in process memory (LRU eviction).
    static let maxMemoryEntries = 256

    private let lock = NSLock()
    private let saveQueue = DispatchQueue(label: "ai.skild.steel.colored-pipeline-archive", qos: .utility)
    private let customCacheRoot: URL?
    private let disabledCheck: @Sendable () -> Bool
    private let maxMemory: Int

    private var memoryPipelines: [String: MTLComputePipelineState] = [:]
    private var memoryOrder: [String] = []
    private var cacheDirs: [UInt64: URL] = [:]

    init(
        cacheRoot: URL? = nil,
        maxMemory: Int = ColoredPipelineCache.maxMemoryEntries,
        isDisabled: @escaping @Sendable () -> Bool = { ColoredPipelineCache.isDisabled }
    ) {
        self.customCacheRoot = cacheRoot
        self.maxMemory = max(1, maxMemory)
        self.disabledCheck = isDisabled
    }

    static var isDisabled: Bool {
        ProcessInfo.processInfo.environment["STEEL_DISABLE_PIPELINE_CACHE"] == "1"
    }

    var memoryEntryCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return memoryPipelines.count
    }

    func waitForPendingSaves() {
        saveQueue.sync {}
    }

    func prepareArchiveAsync(device: MTLDevice) {
        guard !disabledCheck() else { return }
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            _ = self.cacheDirectoryLocked(device: device)
            self.lock.unlock()
        }
    }

    /// Compact SHA-256 hex digest distinguishing device, compiled library source/options, kernel,
    /// and threadgroup limit without retaining the full shader source string in memory.
    static func digestKey(deviceID: UInt64, libraryKey: String, kernel: String, maxThreads: Int) -> String {
        var hasher = SHA256()
        hasher.update(data: Data("\(deviceID)|\(kernel)|\(maxThreads)|".utf8))
        hasher.update(data: Data(libraryKey.utf8))
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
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
        guard let fn = library.makeFunction(name: kernel) else {
            throw ColoredShaderError.missingKernel(stage)
        }
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = fn
        descriptor.maxTotalThreadsPerThreadgroup = maxThreads
        descriptor.label = label

        // When disabled, bypass both in-memory and on-disk caches completely.
        if disabledCheck() {
            do {
                return try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
            } catch {
                throw ColoredShaderError.compile(stage: stage, message: "\(error)")
            }
        }

        let psoKey = Self.digestKey(
            deviceID: device.registryID, libraryKey: libraryKey, kernel: kernel, maxThreads: maxThreads)

        lock.lock()
        if let cached = memoryPipelines[psoKey] {
            touchOrderLocked(psoKey)
            lock.unlock()
            return cached
        }
        let dir = cacheDirectoryLocked(device: device)
        lock.unlock()

        let shardURL = dir?.appendingPathComponent("\(psoKey).metallib")
        let pipeline: MTLComputePipelineState
        var archiveHit = false
        var replaceExisting = false

        if let shardURL, FileManager.default.fileExists(atPath: shardURL.path) {
            let archiveDesc = MTLBinaryArchiveDescriptor()
            archiveDesc.url = shardURL
            if let archive = try? device.makeBinaryArchive(descriptor: archiveDesc) {
                descriptor.binaryArchives = [archive]
                if let hit = try? device.makeComputePipelineState(
                    descriptor: descriptor, options: [.failOnBinaryArchiveMiss], reflection: nil
                ) {
                    pipeline = hit
                    archiveHit = true
                } else {
                    // Readable archive missed this pipeline (stale, mismatched, or OS-incompatible
                    // binary); recompile and atomically replace the shard.
                    replaceExisting = true
                    descriptor.binaryArchives = nil
                    do {
                        pipeline = try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
                    } catch {
                        throw ColoredShaderError.compile(stage: stage, message: "\(error)")
                    }
                }
            } else {
                // Corrupt or unreadable shard: remove and recompile.
                try? FileManager.default.removeItem(at: shardURL)
                replaceExisting = true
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
        insertMemoryLocked(key: psoKey, pipeline: pipeline)
        lock.unlock()

        if let shardURL, !archiveHit {
            // Write an immutable shard for new keys (or atomically replace a confirmed miss)
            // on a background queue so concurrent processes never discard each other's pipelines.
            let shouldReplace = replaceExisting
            saveQueue.async {
                Self.writeShard(device: device, descriptor: descriptor, to: shardURL, replaceExisting: shouldReplace)
            }
        }
        return pipeline
    }

    private func touchOrderLocked(_ key: String) {
        if let idx = memoryOrder.firstIndex(of: key) {
            memoryOrder.remove(at: idx)
        }
        memoryOrder.append(key)
    }

    private func insertMemoryLocked(key: String, pipeline: MTLComputePipelineState) {
        memoryPipelines[key] = pipeline
        touchOrderLocked(key)
        while memoryOrder.count > maxMemory {
            let evicted = memoryOrder.removeFirst()
            memoryPipelines.removeValue(forKey: evicted)
        }
    }

    private func cacheDirectoryLocked(device: MTLDevice) -> URL? {
        if let existing = cacheDirs[device.registryID] {
            return existing
        }
        let baseDir: URL
        if let customCacheRoot {
            baseDir = customCacheRoot
        } else if let cachesDir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first {
            baseDir = cachesDir.appendingPathComponent("steel-metal/colored-pipelines", isDirectory: true)
        } else {
            return nil
        }
        let deviceTag = SHA256.hash(data: Data("\(device.name)-\(device.registryID)".utf8))
            .prefix(6).map { String(format: "%02x", $0) }.joined()
        let dir = baseDir.appendingPathComponent("v2-\(deviceTag)", isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        } catch {
            return nil
        }
        cacheDirs[device.registryID] = dir
        return dir
    }

    private static func writeShard(
        device: MTLDevice, descriptor: MTLComputePipelineDescriptor, to url: URL, replaceExisting: Bool
    ) {
        if !replaceExisting && FileManager.default.fileExists(atPath: url.path) { return }
        let archiveDesc = MTLBinaryArchiveDescriptor()
        guard let archive = try? device.makeBinaryArchive(descriptor: archiveDesc) else { return }
        descriptor.binaryArchives = nil
        guard (try? archive.addComputePipelineFunctions(descriptor: descriptor)) != nil else { return }
        let tmp = url.appendingPathExtension("tmp.\(ProcessInfo.processInfo.processIdentifier).\(UUID().uuidString)")
        do {
            try archive.serialize(to: tmp)
            if replaceExisting {
                do {
                    _ = try FileManager.default.replaceItemAt(url, withItemAt: tmp)
                } catch {
                    // Target may have been removed concurrently; fall back to atomic move.
                    do {
                        try FileManager.default.moveItem(at: tmp, to: url)
                    } catch {
                        try? FileManager.default.removeItem(at: tmp)
                    }
                }
            } else {
                do {
                    try FileManager.default.moveItem(at: tmp, to: url)
                } catch {
                    // Another writer published this identical immutable shard first.
                    try? FileManager.default.removeItem(at: tmp)
                }
            }
        } catch {
            try? FileManager.default.removeItem(at: tmp)
        }
    }
}
