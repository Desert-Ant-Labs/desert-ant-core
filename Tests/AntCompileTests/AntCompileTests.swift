// AntCompile's pieces that need no model download: weight slicing and requantizing, and a small program through the Core
// ML writer, compiled and run on the CPU against the same math in Swift.
#if canImport(CoreML)
import CoreML
import Foundation
import Testing
@testable import AntCompile

/// A Q8 matrix [rows][cols] with a scale per row and block of 32, and its values.
private func blockMatrix(rows: Int, cols: Int) -> (Constant, [Float]) {
    let codes = (0..<(rows * cols)).map { Int8(truncatingIfNeeded: ($0 * 37) % 255 - 127) }
    let scales = (0..<(rows * cols / 32)).map { 0.01 + Float($0) * 0.001 }
    let c = Constant(.quantized(codes: codes, bits: 8, scales: scales, scaleShape: [rows, cols / 32]), TensorType([rows, cols], .fp16))
    return (c, (0..<(rows * cols)).map { Float(codes[$0]) * scales[($0 / cols) * (cols / 32) + ($0 % cols) / 32] })
}

@Test func slicingKeepsTheValues() {
    let (m, dense) = blockMatrix(rows: 4, cols: 64)
    // Built before the #expect: Xcode 26's solver times out on the expanded macro.
    var right: [Float] = []
    for r in 0..<4 { right += dense[(r * 64 + 32)..<(r * 64 + 64)] }
    #expect(m.columns(32..<64).dense == right)
    #expect(m.rows(2..<4).dense == Array(dense[128..<256]))
}

@Test func perRowStaysClose() {
    let (m, dense) = blockMatrix(rows: 4, cols: 64)
    let q = m.perRow()
    guard case .quantized(_, 8, _, let ss) = q.payload else { Issue.record("not int8"); return }
    #expect(ss == [4, 1])
    for r in 0..<4 {
        let top = dense[(r * 64)..<(r * 64 + 64)].map(abs).max()!
        for c in 0..<64 { #expect(abs(q.dense[r * 64 + c] - dense[r * 64 + c]) <= top / 254 + 1e-6) }
    }
}

@available(macOS 15, iOS 18, *)
@Test func coreMLRunsTheOps() async throws {
    let f = Function("main")
    // linear + softmax over [2, 4]
    let x = f.input("x", [2, 4], .fp16)
    let w: [Float] = (0..<12).map { Float($0 % 5) * 0.1 - 0.2 }, b: [Float] = [0.1, -0.1, 0.05]
    f.output(f.softmax(f.linear(x, f.floats(w, [3, 4]), bias: f.floats(b, [3])), axis: 1), "probs")
    // gather (uint16 indices) and cumsum
    let ids = f.input("ids", [1, 5], .int32)
    let table: [Float] = (0..<24).map { Float($0) * 0.25 }
    f.output(f.gather(f.floats(table, [8, 3]), ids), "rows")
    f.output(f.cumsum(ids), "sums")
    // one head's attention scores in the Neural Engine's layout
    let k = f.input("k", [1, 3, 1, 2], .fp16), q = f.input("q", [1, 2, 1, 3], .fp16)
    f.output(f.einsum("bkhc,bchq->bkhq", k, q), "scores")

    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("antcompile-test-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: dir) }
    let stamp = [AntCompiler.versionKey: AntCompiler.version, AntCompiler.sourceKey: String(repeating: "ab", count: 32)]
    let url = try await AntCompiler.compileCoreML(Program(f), to: dir.appendingPathComponent("t.mlmodelc"), metadata: stamp)
    #expect(try await AntCompiler.metadata(of: url) == stamp)
    let config = MLModelConfiguration()
    config.computeUnits = .cpuOnly
    let model = try MLModel(contentsOf: url, configuration: config)

    let xv: [Float] = [0.5, -1, 2, 0.25, 1, 0, -0.5, 0.75], idv: [Int32] = [3, 0, 7, 1, 2]
    let kv: [Float] = [1, 2, 3, 4, 5, 6], qv: [Float] = [0.5, -1, 1, 2, 0, 1]
    func array(_ v: [Float], _ shape: [Int]) throws -> MLMultiArray {
        let a = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        for (i, e) in v.enumerated() { a[i] = NSNumber(value: e) }
        return a
    }
    let ida = try MLMultiArray(shape: [1, 5], dataType: .int32)
    for (i, e) in idv.enumerated() { ida[i] = NSNumber(value: e) }
    let out = try await model.prediction(from: MLDictionaryFeatureProvider(dictionary: [
        "x": try array(xv, [2, 4]), "ids": ida, "k": try array(kv, [1, 3, 1, 2]), "q": try array(qv, [1, 2, 1, 3]),
    ]))
    func values(_ name: String) -> [Float] {
        let a = out.featureValue(for: name)!.multiArrayValue!
        return (0..<a.count).map { a[$0].floatValue }
    }
    func close(_ a: [Float], _ b: [Float]) -> Bool { a.count == b.count && zip(a, b).allSatisfy { abs($0 - $1) < 0.01 } }

    var probs: [Float] = []
    for r in 0..<2 {
        let logits = (0..<3).map { o in (0..<4).reduce(b[o]) { $0 + xv[r * 4 + $1] * w[o * 4 + $1] } }
        let e = logits.map { exp($0 - logits.max()!) }, s = e.reduce(0, +)
        probs += e.map { $0 / s }
    }
    #expect(close(values("probs"), probs))
    // The expected values are built before each #expect: Xcode 26's solver times out on the expanded macro.
    var rows: [Float] = []
    for i in idv {
        let start = Int(i) * 3
        rows += table[start..<(start + 3)]
    }
    #expect(close(values("rows"), rows))
    #expect(values("sums") == [3, 3, 10, 11, 13])
    // scores[key][query] = sum over c of k[key][c] * q[c][query]
    var scores: [Float] = []
    for kk in 0..<3 {
        for qq in 0..<3 {
            let first: Float = kv[kk * 2] * qv[qq]
            let second: Float = kv[kk * 2 + 1] * qv[3 + qq]
            scores.append(first + second)
        }
    }
    #expect(close(values("scores"), scores))
}
#endif
