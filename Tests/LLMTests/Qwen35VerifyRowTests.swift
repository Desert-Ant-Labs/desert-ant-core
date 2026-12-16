#if canImport(AntKernelsLLM)
import AntKernels
@testable import AntKernelsLLM
import CAntKernels
import Foundation
import Testing

/// Greedy MTP speculation on the CPU matches plain decoding only while every verify row comes out, bit for bit, as the
/// one-token step computes it. On x86 AVX2 and AVX-VNNI, and Arm with dotprod but no i8mm, one row runs int8 arithmetic
/// and several rows run f32, so the verify pass makes one-row calls there. Each test runs on every instruction set
/// this CPU runs, with int8 and f32 activations, through the kernels' thread-local test hook.
@Suite struct Qwen35VerifyRowTests {
    static var isas: [ant_isa] {
        (0..<ANT_ISA_COUNT.rawValue).map { ant_isa($0) }.filter { ant_kernels_for($0) != nil }
    }

    struct Rng {
        var s: UInt64
        mutating func next() -> UInt64 {
            s &+= 0x9E37_79B9_7F4A_7C15
            var z = s
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func unit() -> Float { Float(next() >> 40) / Float(1 << 24) * 2 - 1 }
        mutating func bytes(_ n: Int) -> [UInt8] { (0..<n).map { _ in UInt8(truncatingIfNeeded: next()) } }
    }

    struct Matrix {
        let kind: ant_llm_quant
        let rows: Int, cols: Int
        let codes: [UInt8], scales: [UInt16], high: [UInt32]?
    }

    static func matrix(_ kind: ant_llm_quant, rows: Int, cols: Int, rng: inout Rng) -> Matrix {
        let nb = cols / 32
        // Block formats store rows in groups of 4, so a row count off a multiple of 4 still fills its last group.
        let stored = kind == ANT_LLM_F16 || kind == ANT_LLM_F32 ? rows : (rows + 3) / 4 * 4
        let codes: [UInt8]
        switch kind {
        case ANT_LLM_NL3, ANT_LLM_NL2: codes = rng.bytes(stored * cols / 4)
        case ANT_LLM_Q8: codes = rng.bytes(stored * cols)
        // E4M3 codes, leaving out 0x7F and 0xFF, its NaNs.
        case ANT_LLM_MX8: codes = rng.bytes(stored * cols).map { $0 & 0x7F == 0x7F ? $0 ^ 1 : $0 }
        case ANT_LLM_F16:
            codes = (0..<(rows * cols)).flatMap { _ -> [UInt8] in
                let h = LLMModuleTests.f16Bits(rng.unit() * 0.05)
                return [UInt8(h & 0xFF), UInt8(h >> 8)]
            }
        case ANT_LLM_F32:
            codes = (0..<(rows * cols)).flatMap { _ -> [UInt8] in
                let b = (rng.unit() * 0.05).bitPattern
                return [0, 8, 16, 24].map { UInt8(truncatingIfNeeded: b >> $0) }
            }
        default: codes = rng.bytes(stored * cols / 2)
        }
        // MX8 takes one UE8M0 byte per row and block, two to a UInt16 here: 2^-7 to 2^-4.
        let scales = kind == ANT_LLM_MX8
            ? (0..<((stored * nb + 1) / 2)).map { _ in UInt16(120 + rng.next() % 4) | UInt16(120 + rng.next() % 4) << 8 }
            : (0..<(stored * nb)).map { _ in LLMModuleTests.f16Bits(rng.unit() * 0.02 + 0.021) }
        let high = (kind == ANT_LLM_NL3 || kind == ANT_LLM_Q5)
            ? (0..<(stored * nb)).map { _ in UInt32(truncatingIfNeeded: rng.next()) } : nil
        return Matrix(kind: kind, rows: rows, cols: cols, codes: codes, scales: scales, high: high)
    }

    static func with(_ w: Matrix, _ body: (inout ant_llm_mat) -> Void) {
        w.codes.withUnsafeBytes { cp in
            w.scales.withUnsafeBytes { sp in
                (w.high ?? [0]).withUnsafeBufferPointer { hp in
                    var m = ant_llm_mat(kind: Int32(w.kind.rawValue), rows: Int32(w.rows), cols: Int32(w.cols),
                                        codes: cp.baseAddress!, scales: sp.baseAddress!,
                                        high: w.high == nil ? nil : hp.baseAddress!, outer_scale: 1)
                    body(&m)
                }
            }
        }
    }

    /// The row ranges the model's matmul hands each call: the whole matrix, or 32-row slices.
    static func slices(_ rows: Int, _ sliced: Bool) -> [(Int32, Int32)] {
        guard sliced else { return [(0, Int32(rows))] }
        return stride(from: 0, to: rows, by: 32).map { (Int32($0), Int32(min(rows, $0 + 32))) }
    }

    /// The first bitwise difference between verify rows and one-row decode, or nil when every row matches. Verify runs
    /// whole and in 32-row slices, and each is checked against decode run the same way. The vector kernels take only row
    /// ranges on a multiple of 4 and leave other ranges to the scalar code, so when the row count is a multiple of 4 a
    /// whole call and a sliced one must agree too, and verify is also checked against decode run the other way.
    static func firstMismatch(_ w: Matrix, n: Int, accumulate: Bool, rng: inout Rng) -> String? {
        let cols = w.cols, rows = w.rows, nb = cols / 32
        // Activations like a normed hidden state, with a few outliers so blocks get different int8 scales.
        let x: [Float] = (0..<(n * cols)).map { i in rng.unit() * (i % 97 == 5 ? 9 : 1) }
        let base: [Float] = (0..<(n * rows)).map { _ in rng.unit() }
        // Sized as the model sizes them: room for Arm's two-row tiles too.
        let tiles = ((n + 1) / 2 + 3) / 4
        var xq = [Int8](repeating: 0, count: max(n * cols, tiles * nb * 256))
        var xs = [Float](repeating: 0, count: max(n * nb, tiles * nb * 8))
        var verify: [Bool: [Float]] = [:]
        for sliced in [false, true] {
            var y = accumulate ? base : [Float](repeating: 0, count: n * rows)
            with(w) { m in
                x.withUnsafeBufferPointer { xp in
                    ant_llm_quant_x_rowwise(xp.baseAddress!, Int32(n), Int32(cols), &xq, &xs)
                    for (r0, r1) in slices(rows, sliced) {
                        ant_llm_matmul_rows_q8x_rowwise(&m, xp.baseAddress!, xq, xs, Int32(n), &y, Int32(rows), r0, r1,
                                                                    accumulate ? 1 : 0)
                    }
                }
            }
            verify[sliced] = y
        }
        for sliced in [false, true] {
            for t in 0..<n {
                var decode = accumulate ? Array(base[(t * rows)..<((t + 1) * rows)]) : [Float](repeating: 0, count: rows)
                var q1 = [Int8](repeating: 0, count: cols), s1 = [Float](repeating: 0, count: nb)
                with(w) { m in
                    x.withUnsafeBufferPointer { xp in
                        let xt = xp.baseAddress! + t * cols
                        ant_llm_quant_x(xt, 1, Int32(cols), &q1, &s1)
                        for (r0, r1) in slices(rows, sliced) {
                            ant_llm_matmul_rows_q8x(&m, xt, q1, s1, 1, &decode, Int32(rows), r0, r1, accumulate ? 1 : 0)
                        }
                    }
                }
                for verifySliced in [false, true] where verifySliced == sliced || rows % 4 == 0 {
                    let v = verify[verifySliced]!
                    for r in 0..<rows where decode[r].bitPattern != v[t * rows + r].bitPattern {
                        return "row \(t) of \(n), output \(r): verify \(v[t * rows + r]) decode \(decode[r])"
                            + " (verify \(verifySliced ? "sliced" : "whole"), decode \(sliced ? "sliced" : "whole"))"
                    }
                }
            }
        }
        return nil
    }

    static let kinds: [ant_llm_quant] = [ANT_LLM_NL4, ANT_LLM_NL3, ANT_LLM_NL2, ANT_LLM_Q4, ANT_LLM_Q5, ANT_LLM_Q8, ANT_LLM_NV4,
                                         ANT_LLM_MX8, ANT_LLM_F16, ANT_LLM_F32]
    /// A toy shape, then Qwen3.5 4B's hidden width (q, k, v, gate and up read it) and its MLP width (down reads it).
    /// 37 and 70 rows end in a partial group of 4 rows, and 37 in a partial 32-row slice.
    static let shapes: [(rows: Int, cols: Int)] = [(8, 64), (37, 64), (72, 2560), (70, 2560), (36, 9216)]

    @Test func verifyRowsEqualOneTokenDecode() {
        defer { _ = ant_llm_select_for_testing(-1, -1) }
        var rng = Rng(s: 0x5EED_0007)
        var failures: [String] = []
        for isa in Self.isas {
            for f32: Int32 in [0, 1] {
                #expect(ant_llm_select_for_testing(Int32(isa.rawValue), f32) == 1)
                for kind in Self.kinds {
                    for shape in Self.shapes {
                        let w = Self.matrix(kind, rows: shape.rows, cols: shape.cols, rng: &rng)
                        for n in [2, 3, 5] {
                            for accumulate in [false, true] {
                                if let why = Self.firstMismatch(w, n: n, accumulate: accumulate, rng: &rng) {
                                    failures.append("\(String(cString: ant_isa_name(isa))) f32=\(f32) kind \(kind.rawValue) "
                                                    + "\(shape.rows)x\(shape.cols) n=\(n) acc=\(accumulate): \(why)")
                                }
                            }
                        }
                    }
                }
            }
        }
        #expect(failures.isEmpty, "\(failures.count) cases differ; first: \(failures.prefix(4).joined(separator: "\n"))")
    }

    /// The model's own verify pass, not a copy of it: each verify row generateMTP computes equals, bit for bit, the
    /// logits step() gives for that token at that position. The model runs one thread. The replay builds the cache
    /// plain decoding builds: the prompt prefilled as generate prefills it, then one step() per token.
    @Test func qwen35VerifyRowsEqualStepLogits() throws {
        let path = try LLMModuleTests.makeTinyQwen35(includeMTP: true, seed: 0x5eed)
        defer {
            try? FileManager.default.removeItem(atPath: path)
            _ = ant_llm_select_for_testing(-1, -1)
        }
        let prompt = [1, 2, 3, 4]
        var failures: [String] = []
        for isa in Self.isas {
            for f32: Int32 in [0, 1] {
                #expect(ant_llm_select_for_testing(Int32(isa.rawValue), f32) == 1)
                let label = "\(String(cString: ant_isa_name(isa))) f32=\(f32)"
                let model = try Qwen35Model(path: path, context: 32, threads: 1)
                var passes: [(position: Int, tokens: [Int], logits: [Float])] = []
                model.verifyRowsObserverForTesting = { position, tokens, logits in
                    passes.append((position, tokens, Array(logits)))
                }
                let mtp = try model.generateMTP(prompt: prompt, maxTokens: 20, mtpK: 3, stop: [])
                model.verifyRowsObserverForTesting = nil
                let sequence = prompt + mtp.tokens
                let failed = failures.count
                var rows = 0
                passLoop: for pass in passes {
                    let vocab = pass.logits.count / pass.tokens.count
                    guard pass.tokens[0] == sequence[pass.position] else {
                        failures.append("\(label): the pass at \(pass.position) starts with \(pass.tokens[0]), "
                                        + "the output holds \(sequence[pass.position])")
                        break
                    }
                    _ = try model.generate(prompt: prompt, maxTokens: 0)
                    for p in prompt.count..<pass.position { _ = try model.step(tokenId: sequence[p], computeLogits: false) }
                    for (t, token) in pass.tokens.enumerated() {
                        let step = try model.step(tokenId: token)
                        rows += 1
                        if let i = (0..<vocab).first(where: { step[$0].bitPattern != pass.logits[t * vocab + $0].bitPattern }) {
                            failures.append("\(label): position \(pass.position + t), row \(t) of \(pass.tokens.count), "
                                            + "logit \(i): verify \(pass.logits[t * vocab + i]) step \(step[i])")
                            break passLoop
                        }
                    }
                }
                // Every pass verified 4 tokens, and each got its own step, unless a row already differed.
                #expect(failures.count > failed || (passes.count > 1 && rows == 4 * passes.count),
                        "\(label): \(passes.count) passes, \(rows) rows")
            }
        }
        #expect(failures.isEmpty, "\(failures.joined(separator: "\n"))")
    }
}
#endif
