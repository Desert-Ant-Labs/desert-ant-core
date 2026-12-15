// A text decoder (family 4) on the Ant Kernels: the prompt's tokens through the cache in one prefill, then one token at a
// time until a stop token or the limit.
import CAntKernels
#if canImport(Glibc)
import Glibc
#elseif canImport(Android)
import Android
#elseif canImport(ucrt)
import ucrt
#elseif canImport(WASILibc)
import WASILibc
#else
import Darwin
#endif

/// How the next token is chosen from the logits.
public enum Sampling: Sendable, Equatable {
    /// The most likely token, the first of equals.
    case greedy
    /// The k most likely, then the fewest of those whose probabilities reach p, drawn at a temperature from a seeded
    /// generator. k = 1 is greedy.
    case topP(k: Int, p: Float, temperature: Float, seed: UInt64)
}

/// A step's logits held a NaN or an infinity: the caller's other runtime should write the whole text again.
public struct NonFiniteLogits: Error, Equatable {
    public let step: Int

    package init(step: Int) {
        self.step = step
    }
}

public struct Generation: Sendable {
    /// The tokens written, the stop token left out.
    public let tokens: [Int]
    /// Whether a stop token ended it, rather than the limit.
    public let stopped: Bool
    public let promptTokens: Int
    /// Seconds in the prompt's prefill (to the first token's logits), and in the steps after it.
    public let prefillSeconds: Double, decodeSeconds: Double

    public init(tokens: [Int], stopped: Bool, promptTokens: Int, prefillSeconds: Double, decodeSeconds: Double) {
        self.tokens = tokens
        self.stopped = stopped
        self.promptTokens = promptTokens
        self.prefillSeconds = prefillSeconds
        self.decodeSeconds = decodeSeconds
    }
}

public final class DecoderModel: @unchecked Sendable {
    public let decoder: TextDecoder
    let backend: CPUBackend
    let runner: DecoderRunner<CPUBackend>

    /// `threads` run every op; workers pin from the `pinBase`-th fastest CPU. By default prefill runs on every big
    /// physical core (a decoder runs alone, unlike the encoders the profile shares the cores among), and a one-row
    /// product, which memory bandwidth bounds, on the profile's encoder threads.
    public init(path: String, threads: Int = 0, pinBase: Int = 0) throws {
        let profile = CPUProfile.current
        let n = threads > 0 ? threads : max(profile.encoderThreads, Int(ant_cpu_big_cores()))
        decoder = try TextDecoder(path: path)
        backend = CPUBackend(pool: Pool(threads: n, pinBase: pinBase), gemvThreads: threads > 0 ? threads : min(n, profile.encoderThreads))
        backend.wideQuantize = true
        let d = decoder
        let ms = [d.embed, d.head] + d.L.flatMap { [$0.qkv, $0.o, $0.up, $0.down] }
        backend.packQ4(ms, mapped: true)
        guard backend.packRowScaled(ms, mapped: true) else { throw AntKernelsError.format("\(path) holds Q8C matrices, which run on Arm and on x86 with AVX2 or newer in this SDK") }
        runner = DecoderRunner(backend: backend, decoder: decoder)
    }

    public var tokenizer: BPETokenizer { decoder.tokenizer }

    /// Tokens the cache holds.
    public var position: Int { runner.position }

    /// An empty cache for `positions` tokens (prompt and reply). Its memory: 8 x layers x kv heads x head width bytes
    /// per position.
    public func reserve(_ positions: Int) throws { try runner.reserve(positions) }

    /// The most bytes the cache may take: a quarter of the device's memory unless set. A prompt that would need more
    /// throws AntKernelsError, as one past the file's positions does, before the cache changes.
    public var cacheBudget: Int {
        get { runner.cacheBudget }
        set { runner.cacheBudget = newValue }
    }

    /// The most positions an empty cache holds within `cacheBudget`.
    public var cachePositions: Int { runner.cacheBudget / runner.bytesPerPosition }

    /// Frees the cache.
    public func release() { runner.release() }

    /// The logits after `ids`, which follow the tokens the cache holds; the cache grows as it needs to.
    public func logits(after ids: [Int]) throws -> [Float] {
        guard ids.allSatisfy({ $0 >= 0 && $0 < decoder.vocab }) else { throw AntKernelsError.format("a token past the vocabulary") }
        try backend.pool.withCaller(pinned: backend.profile.pinCaller, always: true) { try runner.forward(ids.map { Int32($0) }[...]) }
        return Array(UnsafeBufferPointer(start: runner.logits, count: decoder.vocab))
    }

    /// Writes after `prompt` on a fresh cache sized for it and `maxTokens`, freed after. Throws `NonFiniteLogits` when a
    /// step's logits are not all finite.
    public func generate(prompt: [Int], maxTokens: Int, sampling: Sampling = .greedy, stop: Set<Int>? = nil) throws -> Generation {
        guard !prompt.isEmpty else { throw AntKernelsError.format("an empty prompt") }
        guard prompt.allSatisfy({ $0 >= 0 && $0 < decoder.vocab }) else { throw AntKernelsError.format("a token past the vocabulary") }
        guard maxTokens >= 0, maxTokens <= decoder.maxPositions - prompt.count else {
            throw AntKernelsError.format("\(prompt.count) prompt tokens and \(maxTokens) to write, past the file's \(decoder.maxPositions) positions")
        }
        let stop = stop ?? decoder.stop
        try runner.reserve(prompt.count + maxTokens)
        defer { runner.release() }
        var picker = Picker(sampling)
        var out: [Int] = [], stopped = false
        let t0 = ant_now()
        var t1 = t0
        try backend.pool.withCaller(pinned: backend.profile.pinCaller, always: true) {
            try runner.forward(prompt.map { Int32($0) }[...])
            t1 = ant_now()
            while out.count < maxTokens {
                let logits = UnsafeBufferPointer(start: UnsafePointer(runner.logits), count: decoder.vocab)
                guard logits.allSatisfy({ $0.isFinite }) else { throw NonFiniteLogits(step: out.count) }
                let t = picker.pick(logits)
                if stop.contains(t) { stopped = true; break }
                out.append(t)
                if out.count == maxTokens { break }
                try runner.forward([Int32(t)])
            }
        }
        return Generation(tokens: out, stopped: stopped, promptTokens: prompt.count, prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
    }
}

package struct Picker {
    package let sampling: Sampling
    package var state: UInt64

    package init(_ s: Sampling) {
        sampling = s
        if case .topP(_, _, _, let seed) = s { state = seed } else { state = 0 }
    }

    package mutating func next() -> Double {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return Double((z ^ (z >> 31)) >> 11) / Double(1 << 53)
    }

    package static func argmax(_ l: UnsafeBufferPointer<Float>) -> Int {
        var best = 0
        for i in 1..<l.count where l[i] > l[best] { best = i }
        return best
    }

    package mutating func pick(_ l: UnsafeBufferPointer<Float>) -> Int {
        guard case .topP(let k, let p, let temperature, _) = sampling, k > 1, temperature > 0 else { return Self.argmax(l) }
        let top = l.indices.sorted { l[$0] > l[$1] || (l[$0] == l[$1] && $0 < $1) }.prefix(k)
        let m = l[top.first!]
        let w = top.map { exp(Double(l[$0] - m) / Double(temperature)) }
        let total = w.reduce(0, +)
        var kept = 0, mass = 0.0
        while kept < w.count { mass += w[kept] / total; kept += 1; if mass >= Double(p) { break } }
        var r = next() * w[..<kept].reduce(0, +)
        for (i, id) in top.prefix(kept).enumerated() {
            r -= w[i]
            if r < 0 { return id }
        }
        return top[top.startIndex + kept - 1]
    }
}
