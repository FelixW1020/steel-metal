// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal

/// Result returned when fetching or compiling a specialized Metal pipeline through `SteelMetalBinaryCache`.
public struct SteelMetalCachedPipeline {
    public let pipeline: MTLComputePipelineState
    public let fromMemoryCache: Bool
    public let fromBinaryArchive: Bool
    public let compileSeconds: Double
    public let archiveURL: URL?
}

/// Two-level persistent cache for `TraceTape`-compiled Metal kernels:
///   1. Process-local in-memory `MTLComputePipelineState` table (~microsecond lookup).
///   2. On-disk `MTLBinaryArchive` serialized per `(cacheKey, functionName, deviceName)`
///      to skip GPU backend ISA compilation across restarts.
public final class SteelMetalBinaryCache: @unchecked Sendable {
    public static let shared = SteelMetalBinaryCache()

    private let lock = NSLock()
    private var memoryPipelines: [String: MTLComputePipelineState] = [:]
    public private(set) var memoryHits: Int = 0
    public private(set) var archiveHits: Int = 0
    public private(set) var coldCompiles: Int = 0

    public init() {}

    public func clearMemoryCache() {
        lock.lock()
        memoryPipelines.removeAll()
        lock.unlock()
    }

    public static func defaultCacheDirectory() -> URL {
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return base.appendingPathComponent("steel-metal-compiled-kernels", isDirectory: true)
    }

    private static func entryKey(
        device: MTLDevice,
        cacheHash: UInt64,
        functionName: String
    ) -> String {
        let devTag = device.name.replacingOccurrences(of: " ", with: "_")
            .replacingOccurrences(of: "/", with: "_")
        return String(format: "%016llx_%@_%@", cacheHash, functionName, devTag)
    }

    /// Look up or compile `functionName` from `source`, using both in-memory caching
    /// and an on-disk `MTLBinaryArchive` stored in `cacheDirectory`.
    public func pipeline(
        device: MTLDevice,
        cacheHash: UInt64,
        functionName: String,
        source: () -> String,
        cacheDirectory: URL? = nil,
        skipMemoryCache: Bool = false
    ) throws -> SteelMetalCachedPipeline {
        let key = Self.entryKey(device: device, cacheHash: cacheHash, functionName: functionName)
        let t0 = CFAbsoluteTimeGetCurrent()

        if !skipMemoryCache {
            lock.lock()
            let hit = memoryPipelines[key]
            if hit != nil { memoryHits += 1 }
            lock.unlock()
            if let hit {
                return SteelMetalCachedPipeline(
                    pipeline: hit,
                    fromMemoryCache: true,
                    fromBinaryArchive: false,
                    compileSeconds: CFAbsoluteTimeGetCurrent() - t0,
                    archiveURL: nil)
            }
        }

        let dir = cacheDirectory ?? Self.defaultCacheDirectory()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let archiveURL = dir.appendingPathComponent("\(key).metalarchive")
        let sourceURL = dir.appendingPathComponent("\(key).metal")

        // Prefer cached MSL source on disk if available to avoid redundant host codegen work.
        let msl: String
        if FileManager.default.fileExists(atPath: sourceURL.path),
           let diskSource = try? String(contentsOf: sourceURL, encoding: .utf8),
           !diskSource.isEmpty {
            msl = diskSource
        } else {
            msl = source()
            try? msl.write(to: sourceURL, atomically: true, encoding: .utf8)
        }

        let compileOpts = MTLCompileOptions()
        compileOpts.fastMathEnabled = true
        let library = try device.makeLibrary(source: msl, options: compileOpts)
        guard let fn = library.makeFunction(name: functionName) else {
            throw NSError(
                domain: "SteelMetalBinaryCache",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Metal function '\(functionName)' not found in compiled library"])
        }

        let psoDesc = MTLComputePipelineDescriptor()
        psoDesc.computeFunction = fn

        // Attempt binary archive hit first.
        if FileManager.default.fileExists(atPath: archiveURL.path) {
            let archDesc = MTLBinaryArchiveDescriptor()
            archDesc.url = archiveURL
            if let archive = try? device.makeBinaryArchive(descriptor: archDesc) {
                psoDesc.binaryArchives = [archive]
                if let (pso, _) = try? device.makeComputePipelineState(
                    descriptor: psoDesc,
                    options: .failOnBinaryArchiveMiss
                ) {
                    lock.lock()
                    memoryPipelines[key] = pso
                    archiveHits += 1
                    lock.unlock()
                    return SteelMetalCachedPipeline(
                        pipeline: pso,
                        fromMemoryCache: false,
                        fromBinaryArchive: true,
                        compileSeconds: CFAbsoluteTimeGetCurrent() - t0,
                        archiveURL: archiveURL)
                }
            }
        }

        // Cold compile: build PSO and persist GPU binary into MTLBinaryArchive.
        psoDesc.binaryArchives = nil
        let (pso, _) = try device.makeComputePipelineState(descriptor: psoDesc, options: [])

        let saveDesc = MTLBinaryArchiveDescriptor()
        if let newArchive = try? device.makeBinaryArchive(descriptor: saveDesc) {
            do {
                try newArchive.addComputePipelineFunctions(descriptor: psoDesc)
                try newArchive.serialize(to: archiveURL)
            } catch {
                // Non-fatal: pipeline is still usable in memory even if archive serialization fails.
            }
        }

        lock.lock()
        memoryPipelines[key] = pso
        coldCompiles += 1
        lock.unlock()

        return SteelMetalCachedPipeline(
            pipeline: pso,
            fromMemoryCache: false,
            fromBinaryArchive: false,
            compileSeconds: CFAbsoluteTimeGetCurrent() - t0,
            archiveURL: archiveURL)
    }
}
