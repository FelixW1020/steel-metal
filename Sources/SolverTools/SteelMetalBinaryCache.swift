// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Darwin
import Foundation
import Metal

/// Result returned when fetching or compiling a specialized Metal pipeline through `SteelMetalBinaryCache`.
public struct SteelMetalCachedPipeline {
    public let pipeline: MTLComputePipelineState
    public let source: String
    public let fromMemoryCache: Bool
    public let fromBinaryArchive: Bool
    public let compileSeconds: Double
    public let archiveURL: URL?

    public init(
        pipeline: MTLComputePipelineState,
        source: String = "",
        fromMemoryCache: Bool,
        fromBinaryArchive: Bool,
        compileSeconds: Double,
        archiveURL: URL?
    ) {
        self.pipeline = pipeline
        self.source = source
        self.fromMemoryCache = fromMemoryCache
        self.fromBinaryArchive = fromBinaryArchive
        self.compileSeconds = compileSeconds
        self.archiveURL = archiveURL
    }
}

/// Two-level persistent cache for `TraceTape`-compiled Metal kernels:
///   1. Process-local in-memory `MTLComputePipelineState` table (~microsecond lookup).
///   2. On-disk `MTLBinaryArchive` serialized per `(schemaVersion, cacheKey, functionName,
///      deviceName, deviceRegistryID, osVersion, compileOptions)` to skip GPU backend ISA
///      compilation across restarts while self-healing corrupt cache artifacts.
public final class SteelMetalBinaryCache: @unchecked Sendable {
    public static let shared = SteelMetalBinaryCache()

    private static let cacheSchemaVersion = "v4"

    private struct MemoryEntry {
        let pipeline: MTLComputePipelineState
        let source: String
        let archiveURL: URL?
    }

    private let lock = NSLock()
    private var memoryPipelines: [String: MemoryEntry] = [:]
    private var _memoryHits: Int = 0
    private var _archiveHits: Int = 0
    private var _coldCompiles: Int = 0

    public var memoryHits: Int {
        lock.lock()
        defer { lock.unlock() }
        return _memoryHits
    }

    public var archiveHits: Int {
        lock.lock()
        defer { lock.unlock() }
        return _archiveHits
    }

    public var coldCompiles: Int {
        lock.lock()
        defer { lock.unlock() }
        return _coldCompiles
    }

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

    private static func fnv1a64(_ text: String) -> UInt64 {
        var h: UInt64 = 14695981039346656037
        for byte in text.utf8 {
            h ^= UInt64(byte)
            h &*= 1099511628211
        }
        return h
    }

    private static func sanitizeTag(_ raw: String, fallback: String, maxLength: Int = 48) -> String {
        var out = ""
        out.reserveCapacity(min(raw.count, maxLength))
        for scalar in raw.unicodeScalars {
            let v = scalar.value
            let allowed = (v >= 0x30 && v <= 0x39) // 0-9
                || (v >= 0x41 && v <= 0x5A)        // A-Z
                || (v >= 0x61 && v <= 0x7A)        // a-z
                || v == 0x2D                       // -
                || v == 0x5F                       // _
            out.append(allowed ? Character(scalar) : "_")
            if out.count >= maxLength { break }
        }
        return out.isEmpty ? fallback : out
    }

    private static func makeCompileOptions() -> (options: MTLCompileOptions, tag: String) {
        let opts = MTLCompileOptions()
        if #available(macOS 15.0, iOS 18.0, *) {
            opts.mathMode = .fast
            return (opts, "math_fast")
        } else {
            opts.fastMathEnabled = true
            return (opts, "fastmath1")
        }
    }

    private static func diskEntryKey(
        device: MTLDevice,
        cacheHash: UInt64,
        functionName: String,
        compileTag: String
    ) -> String {
        let devTag = sanitizeTag(device.name, fallback: "device", maxLength: 40)
        let fnTag = sanitizeTag(functionName, fallback: "fn", maxLength: 48)
        let osHash = fnv1a64(ProcessInfo.processInfo.operatingSystemVersionString)
        return String(
            format: "%@_%016llx_%@_%@_%016llx_%016llx_%@",
            cacheSchemaVersion,
            cacheHash,
            fnTag,
            devTag,
            device.registryID,
            osHash,
            compileTag)
    }

    private static func memoryEntryKey(
        diskKey: String,
        cacheDirectory: URL
    ) -> String {
        "\(cacheDirectory.standardizedFileURL.path)::\(diskKey)"
    }

    private static func atomicReplace(tempURL: URL, destinationURL: URL) throws {
        let rc = tempURL.withUnsafeFileSystemRepresentation { src in
            destinationURL.withUnsafeFileSystemRepresentation { dst in
                guard let src, let dst else { return Int32(-1) }
                return rename(src, dst)
            }
        }
        if rc != 0 {
            let code = errno
            try? FileManager.default.removeItem(at: tempURL)
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(code),
                userInfo: [NSLocalizedDescriptionKey: "atomic rename to \(destinationURL.path) failed (errno \(code))"])
        }
    }

    private static func atomicWriteString(_ text: String, to destinationURL: URL) throws {
        let dir = destinationURL.deletingLastPathComponent()
        let tmp = dir.appendingPathComponent(".\(destinationURL.lastPathComponent).tmp.\(UUID().uuidString)")
        do {
            try text.write(to: tmp, atomically: false, encoding: .utf8)
            try atomicReplace(tempURL: tmp, destinationURL: destinationURL)
        } catch {
            try? FileManager.default.removeItem(at: tmp)
            throw error
        }
    }

    private static func atomicSerializeArchive(_ archive: MTLBinaryArchive, to destinationURL: URL) throws {
        let dir = destinationURL.deletingLastPathComponent()
        let tmp = dir.appendingPathComponent(".\(destinationURL.lastPathComponent).tmp.\(UUID().uuidString)")
        do {
            try archive.serialize(to: tmp)
            try atomicReplace(tempURL: tmp, destinationURL: destinationURL)
        } catch {
            try? FileManager.default.removeItem(at: tmp)
            throw error
        }
    }

    private static func compileFunction(
        device: MTLDevice,
        msl: String,
        functionName: String,
        compileOptions: MTLCompileOptions
    ) throws -> MTLFunction {
        let library = try device.makeLibrary(source: msl, options: compileOptions)
        guard let fn = library.makeFunction(name: functionName) else {
            throw NSError(
                domain: "SteelMetalBinaryCache",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Metal function '\(functionName)' not found in compiled library"])
        }
        return fn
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
        let (compileOpts, compileTag) = Self.makeCompileOptions()
        let dir = (cacheDirectory ?? Self.defaultCacheDirectory()).standardizedFileURL
        let diskKey = Self.diskEntryKey(
            device: device,
            cacheHash: cacheHash,
            functionName: functionName,
            compileTag: compileTag)
        let memKey = Self.memoryEntryKey(diskKey: diskKey, cacheDirectory: dir)
        let t0 = CFAbsoluteTimeGetCurrent()

        if !skipMemoryCache {
            lock.lock()
            let hit = memoryPipelines[memKey]
            if hit != nil { _memoryHits += 1 }
            lock.unlock()
            if let hit {
                return SteelMetalCachedPipeline(
                    pipeline: hit.pipeline,
                    source: hit.source,
                    fromMemoryCache: true,
                    fromBinaryArchive: false,
                    compileSeconds: CFAbsoluteTimeGetCurrent() - t0,
                    archiveURL: hit.archiveURL)
            }
        }

        let fm = FileManager.default
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let archiveURL = dir.appendingPathComponent("\(diskKey).metalarchive")
        let sourceURL = dir.appendingPathComponent("\(diskKey).metal")

        // Prefer cached MSL source on disk if available to avoid redundant host codegen work.
        var msl: String
        var loadedFromDisk = false
        if fm.fileExists(atPath: sourceURL.path),
           let diskSource = try? String(contentsOf: sourceURL, encoding: .utf8),
           !diskSource.isEmpty {
            msl = diskSource
            loadedFromDisk = true
        } else {
            msl = source()
            try? Self.atomicWriteString(msl, to: sourceURL)
        }

        // Compile MSL; self-heal once if on-disk source was corrupt or missing `functionName`.
        let fn: MTLFunction
        do {
            fn = try Self.compileFunction(
                device: device,
                msl: msl,
                functionName: functionName,
                compileOptions: compileOpts)
        } catch {
            guard loadedFromDisk else { throw error }
            try? fm.removeItem(at: sourceURL)
            try? fm.removeItem(at: archiveURL)
            msl = source()
            try? Self.atomicWriteString(msl, to: sourceURL)
            fn = try Self.compileFunction(
                device: device,
                msl: msl,
                functionName: functionName,
                compileOptions: compileOpts)
        }

        let psoDesc = MTLComputePipelineDescriptor()
        psoDesc.computeFunction = fn

        // Attempt binary archive hit first; remove corrupt/incompatible archive and fall through on miss.
        if fm.fileExists(atPath: archiveURL.path) {
            let archDesc = MTLBinaryArchiveDescriptor()
            archDesc.url = archiveURL
            if let archive = try? device.makeBinaryArchive(descriptor: archDesc) {
                psoDesc.binaryArchives = [archive]
                if let (pso, _) = try? device.makeComputePipelineState(
                    descriptor: psoDesc,
                    options: .failOnBinaryArchiveMiss
                ) {
                    lock.lock()
                    memoryPipelines[memKey] = MemoryEntry(pipeline: pso, source: msl, archiveURL: archiveURL)
                    _archiveHits += 1
                    lock.unlock()
                    return SteelMetalCachedPipeline(
                        pipeline: pso,
                        source: msl,
                        fromMemoryCache: false,
                        fromBinaryArchive: true,
                        compileSeconds: CFAbsoluteTimeGetCurrent() - t0,
                        archiveURL: archiveURL)
                }
            }
            try? fm.removeItem(at: archiveURL)
        }

        // Cold compile: build PSO and atomically persist GPU binary into MTLBinaryArchive.
        psoDesc.binaryArchives = nil
        let (pso, _) = try device.makeComputePipelineState(descriptor: psoDesc, options: [])

        let saveDesc = MTLBinaryArchiveDescriptor()
        if let newArchive = try? device.makeBinaryArchive(descriptor: saveDesc) {
            do {
                try newArchive.addComputePipelineFunctions(descriptor: psoDesc)
                try Self.atomicSerializeArchive(newArchive, to: archiveURL)
            } catch {
                // Non-fatal: pipeline is still usable in memory even if archive serialization fails.
            }
        }

        lock.lock()
        memoryPipelines[memKey] = MemoryEntry(pipeline: pso, source: msl, archiveURL: archiveURL)
        _coldCompiles += 1
        lock.unlock()

        return SteelMetalCachedPipeline(
            pipeline: pso,
            source: msl,
            fromMemoryCache: false,
            fromBinaryArchive: false,
            compileSeconds: CFAbsoluteTimeGetCurrent() - t0,
            archiveURL: archiveURL)
    }
}
