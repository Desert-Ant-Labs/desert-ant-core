#if canImport(CoreML)
import CoreML
import Foundation
import Testing
@testable import AntCompile

@available(macOS 15, iOS 18, tvOS 18, visionOS 2, watchOS 11, *)
@Test func unknownWeightsCannotReuseAnUnrelatedBuild() async throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: dir) }
    await #expect(throws: AntkError.self) {
        try await AntCompiler.materializeAll(model: "ear", in: dir, files: ["ant/unrecognized.antk"])
    }
    #expect(!FileManager.default.fileExists(atPath: dir.path))
}

@available(macOS 15, iOS 18, tvOS 18, visionOS 2, watchOS 11, *)
@Test func onlyAChangedRecipeRebuildsTheProgram() async throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: dir) }
    let file = "test.mlmodelc", url = dir.appendingPathComponent(file)
    func build(_ variant: String?, cached: Bool = false) async throws {
        let recipe = AntRecipe(antk: nil, cacheVariant: variant) { _ in
            if cached { throw AntkError("unchanged graph rebuilt") }
            let f = AntCompile.Function("main")
            f.output(f.relu(f.input("x", [1, 2], .fp16)), "y")
            return Program(f)
        }
        try await AntCompiler.materialize(recipe, file: file, from: dir, into: dir, sha256: [:])
        let metadata = try await AntCompiler.metadata(of: url)
        #expect(metadata[AntCompiler.variantKey] == variant)
    }
    try await build(nil)
    try await build(nil, cached: true)
    try await build("fused")
    try await build("fused", cached: true)
    try await build(nil)
}

@Test func binary16RoundTripsOnIntelAndAppleSilicon() {
    for bits in UInt16.min...UInt16.max {
        let value = Half.portableValue(bits)
        #if !arch(x86_64)
        let native = Float(Float16(bitPattern: bits))
        guard native.bitPattern == value.bitPattern || (native.isNaN && value.isNaN) else {
            Issue.record("unexpected value for \(bits)")
            return
        }
        #endif
        if !value.isNaN && Half.portableBits(value) != bits {
            Issue.record("round trip changed \(bits)")
            return
        }
    }
    // Both sides of every positive midpoint, including the boundary between subnormal and normal.
    for bits in UInt16(0)..<0x7bff {
        let midpoint = (Half.portableValue(bits) + Half.portableValue(bits + 1)) / 2
        guard Half.portableBits(midpoint.nextDown) == bits,
              Half.portableBits(midpoint) == bits + (bits & 1),
              Half.portableBits(midpoint.nextUp) == bits + 1 else {
            Issue.record("rounding failed above \(bits)")
            return
        }
    }
    #expect(Half.portableBits(Float(65520).nextDown) == 0x7bff)
    #expect(Half.portableBits(-65520) == 0xfc00)
    #expect(Half.portableValue(Half.portableBits(.nan)).isNaN)
}

@Test func consecutiveReshapesPreserveOtherUsesOfTheIntermediateShape() {
    let f = Function("main")
    let x = f.input("x", [1, 6], .fp16)
    let grid = f.reshape(x, [2, 3])
    let flat = f.reshape(grid, [6])
    guard case .reshape(let source, let shape) = f.ops[flat.id] else {
        Issue.record("expected a direct reshape")
        return
    }
    #expect(source == x)
    #expect(shape == [6])
    #expect(f.shape(grid) == [2, 3])
    #expect(f.reshape(grid, [1, 6]) == x)
}

@Test func signedWeightsUseTheLowNibbleFirst() {
    #expect(packInt4([-8, 7, 0, -1, -3]) == [0x78, 0xf0, 0x0d])
    #expect(packInt4([]).isEmpty)
}

@Test func normalizationFoldsIntoEachGroupSeparately() {
    var weights: [Float] = [1, 2, 3, 4, 5, 6, 7, 8]
    var bias: [Float] = [1, 2, 3, 4]
    foldAffine(scale: [1, 2, 3, 4], offset: [-1, 2, 1, -2], into: &weights, bias: &bias, groups: 2)
    #expect(weights == [1, 4, 3, 8, 15, 24, 21, 32])
    #expect(bias == [4, 7, -4, -5])
}

@available(macOS 15, iOS 18, *)
@Test func audioOperatorsRunInCoreML() async throws {
    let f = Function("main")
    let x = f.input("x", [1, 2, 1, 2], .fp16)
    let weights = f.floats([1, 2, 3, 4, 5, 6], [2, 1, 1, 3])
    f.output(f.convTranspose(x, weights, strides: [1, 2], pads: [0, 0, 1, 0], groups: 2), "up")
    let values = f.reshape(x, [1, 1, 2, 2])
    let rows = f.add(values, f.floats([1, 2, 3, 4], [1, 1, 2, 2]))
    f.output(f.avgPool(rows, kernel: [2, 1], strides: [1, 1]), "pooled")
    let cos = f.floats([0, 0], [1, 1, 1, 2]), sin = f.floats([-1, 1], [1, 1, 1, 2])
    f.output(f.rotary(values, cos: cos, sin: sin), "rotated")
    f.output(f.attention(values, values, values), "attended")
    let mask = f.floats([-10000, 0], [1, 1, 1, 2])
    f.output(f.attention(values, values, values, mask: mask), "masked")
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: dir) }
    let url = try await AntCompiler.compileCoreML(Program(f), to: dir.appendingPathComponent("audio.mlmodelc"))
    let config = MLModelConfiguration()
    config.computeUnits = .cpuOnly
    let model = try MLModel(contentsOf: url, configuration: config)
    let a = try MLMultiArray(shape: [1, 2, 1, 2], dataType: .float16)
    for (i, v) in [1, 0, 0, 1].enumerated() { a[i] = NSNumber(value: v) }
    // The synchronous call: the async one gives up on a loaded CI machine ("Timeout occurred while computing the
    // asynchronous prediction").
    let input = try MLDictionaryFeatureProvider(dictionary: ["x": a])
    let result = try { () throws -> MLFeatureProvider in try model.prediction(from: input) }()
    let pooled = try #require(result.featureValue(for: "pooled")?.multiArrayValue)
    #expect((0..<pooled.count).map { pooled[$0].floatValue } == [2.5, 3.5])
    let up = try #require(result.featureValue(for: "up")?.multiArrayValue)
    #expect((0..<up.count).map { up[$0].intValue } == [2, 3, 0, 0, 0, 4, 5, 6])
    let rotated = try #require(result.featureValue(for: "rotated")?.multiArrayValue)
    #expect((0..<rotated.count).map { rotated[$0].intValue } == [0, 1, -1, 0])
    let attended = try #require(result.featureValue(for: "attended")?.multiArrayValue)
    let masked = try #require(result.featureValue(for: "masked")?.multiArrayValue)
    #expect((0..<masked.count).map { masked[$0].floatValue } == [0, 1, 0, 1])
    let p = 1 / (1 + exp(-1 / sqrt(Float(2))))
    for (i, v) in [p, 1 - p, 1 - p, p].enumerated() {
        #expect(abs(attended[i].floatValue - v) < 0.001)
    }
}

@available(macOS 15, iOS 18, *)
@Test func keyBiasPreservesTheScaleAndMaskOfEachHead() async throws {
    let f = Function("main")
    let x = f.input("x", [1, 3, 4], .fp16)
    let mask = f.floats([0, -log(2), -10000], [1, 1, 1, 3])
    let scale = 1 / sqrt(Float(2))
    let attention = TextFamily.BiasedAttention(f, mask, H: 2, T: 3, D: 2, scale: scale)
    f.output(attention.apply(f, [x, x, x]), "context")
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: dir) }
    let url = try await AntCompiler.compileCoreML(Program(f), to: dir.appendingPathComponent("text.mlmodelc"))
    let config = MLModelConfiguration()
    config.computeUnits = .cpuOnly
    let model = try MLModel(contentsOf: url, configuration: config)
    let a = try MLMultiArray(shape: [1, 3, 4], dataType: .float16)
    for (i, v) in [1, 0, 0, 1, 0, 1, 1, 0, 2, 3, 4, 5].enumerated() { a[i] = NSNumber(value: v) }
    // The synchronous call: the async one gives up on a loaded CI machine ("Timeout occurred while computing the
    // asynchronous prediction").
    let input = try MLDictionaryFeatureProvider(dictionary: ["x": a])
    let result = try { () throws -> MLFeatureProvider in try model.prediction(from: input) }()
    let context = try #require(result.featureValue(for: "context")?.multiArrayValue)
    // The first two keys are orthogonal. The second gets half the weight and the third gets none.
    let p = 1 / (1 + exp(-scale) / 2), q = 1 / (1 + exp(scale) / 2)
    let expected = [p, 1 - p, 1 - p, p, q, 1 - q, 1 - q, q, q, 1 - q, 1 - p, p]
    try #require(context.count == expected.count)
    for (i, v) in expected.enumerated() {
        #expect(abs(context[i].floatValue - v) < 0.001)
    }
}

/// A Gist head with five token rows. The last row shares a tile with three padding rows.
private func gistWeights() -> Data {
    func bytes<T>(_ values: [T]) -> Data { values.withUnsafeBytes { Data($0) } }
    func words(_ values: [Int32]) -> Data { bytes(values) }
    func scales(_ n: Int) -> Data { bytes([UInt16](repeating: Half.bits(1), count: n)) }
    let tables: [(String, Data)] = [
        ("shape", words([0, 32, 0, 0, 5, 8, -1, 0, 0, 6, 5, 1, 1, 0, 0])),
        ("params", words([0, 0])),
        ("names", Data("topics\nngrams\ntopic_probs".utf8)),
        ("functions", words([0, 8, 0, 5, 1, 32, 0, 1])),
        ("ops", words([1, 0, 1, 0, 32, 0, 0, 0, 7, 1, 2, 0, 32, 32, 0, 0, 8, 2, 3, 0, 64, 32, 0, 0,
                       2, 3, 4, 4, 4, 64, 1, 0, 2, 4, 5, 2, 2, 4, 1, 0])),
        ("outputs", words([2, 5, 0, 0])),
        ("embed.tokens.codes", Data(UInt8.min...UInt8.max)),
        ("embed.tokens.scales", scales(8)),
        ("op3.codes", Data(count: 4 * 64)), ("op3.scales", scales(8)), ("op3.b", words([0, 0, 0, 0])),
        ("op4.codes", Data(count: 4 * 32)), ("op4.scales", scales(4)), ("op4.b", words([0, 0])),
    ]
    var file = Data("ANTK".utf8) + words([4, 3, 64, Int32(tables.count), 0])
    var offset = 24 + tables.reduce(0) { $0 + 18 + $1.0.utf8.count }
    var body = Data()
    for (name, data) in tables {
        let padding = (64 - offset % 64) % 64
        offset += padding
        file += bytes([UInt16(name.utf8.count)]) + Data(name.utf8) + bytes([UInt64(offset), UInt64(data.count)])
        body += Data(count: padding) + data
        offset += data.count
    }
    return file + body
}

@available(macOS 15, iOS 18, *)
@Test func gistPreparesOnlyTheSelectedVariantAndRepairsMissingSidecars() async throws {
    let fm = FileManager.default, dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? fm.removeItem(at: dir) }
    try fm.createDirectory(at: dir.appendingPathComponent("ant"), withIntermediateDirectories: true)
    try Data().write(to: dir.appendingPathComponent("ant/gist.antk"))
    try gistWeights().write(to: dir.appendingPathComponent("ant/gist-en.antk"))
    try Data([8]).write(to: dir.appendingPathComponent("en_gist_config.json"))
    let published = dir.appendingPathComponent("en_gist_embedding.i8")
    try Data([9]).write(to: published)
    let files = ["ant/gist-en.antk", "en_gist_config.json"]
    let out = try await AntCompiler.materializeAll(model: "gist", in: dir, files: files)
    let program = out.appendingPathComponent("en_gist.mlmodelc")
    let table = out.appendingPathComponent("en_gist_embedding.i8")
    #expect(fm.fileExists(atPath: program.path))
    #expect(!fm.fileExists(atPath: out.appendingPathComponent("gist.mlmodelc").path))
    #expect(try Data(contentsOf: out.appendingPathComponent("en_gist_config.json")) == Data([8]))
    let rows = try Data(contentsOf: table)
    #expect(rows.count == 5 * 32)
    #expect(Array(rows.prefix(8)) == [0, 1, 2, 3, 16, 17, 18, 19])
    #expect(Array(rows.suffix(4)) == [240, 241, 242, 243])
    let stamp = try await AntCompiler.metadata(of: program)
    #expect(stamp[AntCompiler.sourceKey] == (try AntCompiler.hash(dir.appendingPathComponent(files[0]))))
    try fm.removeItem(at: table)
    try await AntCompiler.materializeAll(model: "gist", in: dir, files: files)
    #expect(try Data(contentsOf: table) == rows)
    #expect(try Data(contentsOf: published) == Data([9]))
}
#endif
