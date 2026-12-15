#if canImport(CoreML)
import AntCompile
import CoreML
import DesertAnt
import Foundation
import Testing
import TestSupport

@available(macOS 15, iOS 18, *)
@Test func generatedProgramsSelectGoldenVectorsBySource() async throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: dir) }
    let file = "test.mlmodelc", source = String(repeating: "ab", count: 32)
    let f = AntCompile.Function("main")
    f.output(f.relu(f.input("x", [1, 2], .fp16)), "y")
    let metadata = [AntCompiler.versionKey: AntCompiler.version, AntCompiler.sourceKey: source]
    let url = try await AntCompiler.compileCoreML(Program(f), to: dir.appendingPathComponent(file), metadata: metadata)
    let config = MLModelConfiguration()
    config.computeUnits = .cpuOnly
    let model = try MLModel(contentsOf: url, configuration: config)
    let vector = CoreMLGolden(file: file, fingerprint: 1, seed: 1, inputs: ["x": .constant(1)], outputs: [:])
    #expect(!vector.applies(to: url))
    #expect(CoreMLReference(source: source, vector: vector).applies(to: url, model: model))
    #expect(!CoreMLReference(source: "other", vector: vector).applies(to: url, model: model))
}

@available(macOS 15, iOS 18, *)
@Test func invalidWeightsDoNotOpenAnOldProgram() async throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let fm = FileManager.default
    defer { try? fm.removeItem(at: dir) }
    try fm.createDirectory(at: dir.appendingPathComponent("ear.mlmodelc"), withIntermediateDirectories: true)
    let d = ModelDistribution(repo: "test/ear", revision: "v1", files: [.apple: ["ant/ear.antk"]])
    #expect(!d.isAvailable(cacheDirectory: dir.path))
    try fm.createDirectory(at: dir.appendingPathComponent("ant"), withIntermediateDirectories: true)
    try Data([1]).write(to: dir.appendingPathComponent("ant/ear.antk"))
    #expect(!d.hasFallback)
    #expect(d.everyRuntime == nil)
    #expect(d.isAvailable(cacheDirectory: dir.path))
    let single = LoadedModel(d, directory: dir.path) { _ in Issue.record("opened the old program") }
    let group = LoadedModel([d], directory: dir.path) { _ in Issue.record("opened the old program") }
    await #expect(throws: AntkError.self) { try await single.value() }
    await #expect(throws: AntkError.self) { try await group.value() }
    #expect(!fm.fileExists(atPath: dir.appendingPathComponent(".dal-meta").path))
}
#endif
