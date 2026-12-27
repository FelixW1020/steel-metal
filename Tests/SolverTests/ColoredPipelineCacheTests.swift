// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import XCTest
@testable import Solver

final class ColoredPipelineCacheTests: XCTestCase {
    private let trivialSource = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void k0(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] += 1.0f; }
    kernel void k1(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] += 2.0f; }
    kernel void k2(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] += 3.0f; }
    """

    private func tempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-pipeline-cache-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    func testDisabledCacheBypassesMemoryAndDisk() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let dir = try tempDir()
        let cache = ColoredPipelineCache(cacheRoot: dir, isDisabled: { true })
        let (lib, libKey) = try SteelShaderResources.libraryWithKey(device: device, source: trivialSource, options: nil)

        let p0 = try cache.pipeline(
            device: device, library: lib, libraryKey: libKey,
            kernel: "k0", maxThreads: 64, label: "k0", stage: .shapePoses)
        let p0Again = try cache.pipeline(
            device: device, library: lib, libraryKey: libKey,
            kernel: "k0", maxThreads: 64, label: "k0", stage: .shapePoses)
        cache.waitForPendingSaves()

        XCTAssertEqual(cache.memoryEntryCount, 0)
        XCTAssertFalse(p0 === p0Again, "disabled cache must not reuse in-memory pipeline instances")
        let files = (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []
        XCTAssertTrue(files.isEmpty, "disabled cache must not create disk archive files")
    }

    func testIndependentConcurrentWritersPreserveBothShards() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let dir = try tempDir()
        let (lib, libKey) = try SteelShaderResources.libraryWithKey(device: device, source: trivialSource, options: nil)

        // Seed P0 first.
        let seed = ColoredPipelineCache(cacheRoot: dir, isDisabled: { false })
        _ = try seed.pipeline(
            device: device, library: lib, libraryKey: libKey,
            kernel: "k0", maxThreads: 64, label: "k0", stage: .shapePoses)
        seed.waitForPendingSaves()

        // Two independent cache instances starting from the same directory: A writes k1, B writes k2.
        let writerA = ColoredPipelineCache(cacheRoot: dir, isDisabled: { false })
        let writerB = ColoredPipelineCache(cacheRoot: dir, isDisabled: { false })
        _ = try writerA.pipeline(
            device: device, library: lib, libraryKey: libKey,
            kernel: "k1", maxThreads: 64, label: "k1", stage: .shapePoses)
        _ = try writerB.pipeline(
            device: device, library: lib, libraryKey: libKey,
            kernel: "k2", maxThreads: 64, label: "k2", stage: .shapePoses)
        writerA.waitForPendingSaves()
        writerB.waitForPendingSaves()

        // Every shard (k0, k1, k2) must be present and loadable with .failOnBinaryArchiveMiss.
        let subdirs = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
        let shardDir = try XCTUnwrap(subdirs.first)
        for kernel in ["k0", "k1", "k2"] {
            let key = ColoredPipelineCache.digestKey(
                deviceID: device.registryID, libraryKey: libKey, kernel: kernel, maxThreads: 64)
            XCTAssertEqual(key.count, 64, "digest key must be compact SHA-256 hex")
            let shardURL = shardDir.appendingPathComponent("\(key).metallib")
            XCTAssertTrue(FileManager.default.fileExists(atPath: shardURL.path), "missing shard for \(kernel)")
            let archiveDesc = MTLBinaryArchiveDescriptor()
            archiveDesc.url = shardURL
            let archive = try device.makeBinaryArchive(descriptor: archiveDesc)
            let desc = MTLComputePipelineDescriptor()
            desc.computeFunction = try XCTUnwrap(lib.makeFunction(name: kernel))
            desc.maxTotalThreadsPerThreadgroup = 64
            desc.binaryArchives = [archive]
            _ = try device.makeComputePipelineState(descriptor: desc, options: [.failOnBinaryArchiveMiss], reflection: nil)
        }
    }

    func testMemoryCacheEvictsBeyondBound() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let dir = try tempDir()
        let cache = ColoredPipelineCache(cacheRoot: dir, maxMemory: 2, isDisabled: { false })
        let (lib, libKey) = try SteelShaderResources.libraryWithKey(device: device, source: trivialSource, options: nil)

        for kernel in ["k0", "k1", "k2"] {
            _ = try cache.pipeline(
                device: device, library: lib, libraryKey: libKey,
                kernel: kernel, maxThreads: 64, label: kernel, stage: .shapePoses)
        }
        cache.waitForPendingSaves()
        XCTAssertEqual(cache.memoryEntryCount, 2)
    }

    func testReadableMismatchedShardRecoversOnMiss() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let dir = try tempDir()
        let (lib, libKey) = try SteelShaderResources.libraryWithKey(device: device, source: trivialSource, options: nil)

        // First compile k1 into a real shard, then copy it over k0's shard path so k0's path holds
        // a readable archive that misses k0.
        let seed = ColoredPipelineCache(cacheRoot: dir, isDisabled: { false })
        _ = try seed.pipeline(
            device: device, library: lib, libraryKey: libKey,
            kernel: "k1", maxThreads: 64, label: "k1", stage: .shapePoses)
        seed.waitForPendingSaves()

        let subdirs = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
        let shardDir = try XCTUnwrap(subdirs.first)
        let k0Key = ColoredPipelineCache.digestKey(
            deviceID: device.registryID, libraryKey: libKey, kernel: "k0", maxThreads: 64)
        let k1Key = ColoredPipelineCache.digestKey(
            deviceID: device.registryID, libraryKey: libKey, kernel: "k1", maxThreads: 64)
        let k0URL = shardDir.appendingPathComponent("\(k0Key).metallib")
        let k1URL = shardDir.appendingPathComponent("\(k1Key).metallib")
        try FileManager.default.copyItem(at: k1URL, to: k0URL)

        // Fresh cache instance loads k0, misses in the mismatched archive, compiles, and replaces it.
        let reader = ColoredPipelineCache(cacheRoot: dir, isDisabled: { false })
        _ = try reader.pipeline(
            device: device, library: lib, libraryKey: libKey,
            kernel: "k0", maxThreads: 64, label: "k0", stage: .shapePoses)
        reader.waitForPendingSaves()

        // Reloading k0's shard with .failOnBinaryArchiveMiss must now hit.
        let archiveDesc = MTLBinaryArchiveDescriptor()
        archiveDesc.url = k0URL
        let archive = try device.makeBinaryArchive(descriptor: archiveDesc)
        let desc = MTLComputePipelineDescriptor()
        desc.computeFunction = try XCTUnwrap(lib.makeFunction(name: "k0"))
        desc.maxTotalThreadsPerThreadgroup = 64
        desc.binaryArchives = [archive]
        _ = try device.makeComputePipelineState(descriptor: desc, options: [.failOnBinaryArchiveMiss], reflection: nil)
    }
}
