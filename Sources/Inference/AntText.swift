// Text encoders (family 3) behind AntSession.
#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows) || DAL_WASM_ANT || DAL_ANT_NATIVE)
import AntKernels
import Synchronization

/// A text encoder: `ids` and `mask` int32 [sequences, width] (a token counts where its mask is not 0), and the
/// function's float input by its own name, give that function's outputs, float32 [sequences] or [sequences, width]. One
/// file can hold several functions over one trunk (Clips' `select` and `score`); the outputs asked for pick the
/// function. Only the tokens the mask keeps are computed, so `ids` may be as wide as the widest function takes.
final class TextRunner: AntRunner {
    let model: TextModel
    /// A run owns the model's buffers and its pool's job until it returns, so callers sharing the session take turns.
    private let running = Mutex(())

    /// Threads: the profile's text threads (one per physical core on x86), unless the options say.
    init(path: String, options o: AntOptions) throws {
        let t = CPUProfile.current.textThreads
        let threads = o.threads > 0 ? o.threads : t.threads
        model = try TextModel(path: path, threads: threads, productThreads: max(o.productThreads, o.threads > 0 ? 0 : t.product),
                              pinBase: o.pinBase, sharing: (o.sharing?.runner as? TextRunner)?.model)
        dimensions = ["width": model.encoder.width, "layers": model.encoder.layers, "positions": model.encoder.positions]
    }

    /// The most tokens any function keeps within the file's positions, for `ids` and `mask`; a function's float input's
    /// width by its name.
    func inputWidth(_ name: String) -> Int? {
        let e = model.encoder, fns = e.functions
        if name == "ids" || name == "mask" { return fns.map { min($0.maxTokens, e.positions - e.first) }.max() }
        if let bag = fns.lazy.compactMap({ $0.ops.lazy.compactMap(\.bag).first }).first {
            switch name {
            case "ngram_buckets", "ngram_signs", "ngram_importance": return bag.features
            case "ngram_count": return 1
            default: break
            }
        }
        return fns.first { $0.extra == name }?.extraWidth
    }

    let dimensions: [String: Int]

    /// A bag's inputs, by the names its op 5 reads: ngram_buckets int32 [B, features, hashes], ngram_signs f32 of the same
    /// shape when signed, ngram_importance int32 [B, features] when the file has the importance table, ngram_count f32
    /// [B, 1].
    struct Bag {
        let buckets: [Int32], signs: [Float]?, importance: [Int32]?, count: [Float]
        func run<T>(_ body: (TextModel.BagInputs) throws -> T) rethrows -> T {
            try buckets.withUnsafeBufferPointer { b in try count.withUnsafeBufferPointer { c in
                try (signs ?? []).withUnsafeBufferPointer { s in try (importance ?? []).withUnsafeBufferPointer { i in
                    try body(TextModel.BagInputs(buckets: b.baseAddress!, signs: signs == nil ? nil : s.baseAddress!,
                                                 importance: importance == nil ? nil : i.baseAddress!, count: c.baseAddress!))
                } }
            } }
        }
    }

    func bagInputs(_ fn: TextEncoder.Function, _ inputs: [String: Tensor], sequences B: Int) throws -> Bag? {
        guard let g = fn.ops.lazy.compactMap(\.bag).first else { return nil }
        func ints(_ name: String, _ shape: [Int]) throws -> [Int32] {
            guard let t = inputs[name], t.shape == shape, let v = t.int32Values else { throw InferenceError.invalidTensor("\(name) int32 \(shape)") }
            return v
        }
        let F = g.features, K = g.hashes
        return Bag(buckets: try ints("ngram_buckets", [B, F, K]), signs: g.signed ? try float32(inputs["ngram_signs"], "ngram_signs", shape: [B, F, K]) : nil,
                   importance: g.importanceRows > 0 ? try ints("ngram_importance", [B, F]) : nil,
                   count: try float32(inputs["ngram_count"], "ngram_count", shape: [B, 1]))
    }

    func pinned<T>(_ body: () throws -> T) rethrows -> T { try model.pinned(body) }

    func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
        guard let fn = model.encoder.functions.first(where: { f in outputs.allSatisfy { o in f.outputs.contains { $0.name == o } } }) else {
            throw InferenceError.invalidTensor("no function of this file gives \(outputs)")
        }
        guard let i = inputs["ids"], let k = inputs["mask"], i.shape.count == 2, k.shape == i.shape, let ids = i.int32Values,
              let mask = k.int32Values else {
            throw InferenceError.invalidTensor("ids and mask int32 [sequences, width]")
        }
        let B = i.shape[0], T = i.shape[1]
        var extra: [Float]? = nil
        if let name = fn.extra { extra = try float32(inputs[name], name, shape: [B, fn.extraWidth]) }
        let bag = try bagInputs(fn, inputs, sequences: B)
        let got: [[Float]]
        do {
            got = try running.withLock { _ in try ids.withUnsafeBufferPointer { ip in try mask.withUnsafeBufferPointer { mp in
                if let bag {
                    return try bag.run { try model.run(fn.name, ids: ip.baseAddress!, mask: mp.baseAddress!, sequences: B, width: T, extra: nil, bag: $0) }
                }
                if let extra {
                    return try extra.withUnsafeBufferPointer {
                        try model.run(fn.name, ids: ip.baseAddress!, mask: mp.baseAddress!, sequences: B, width: T, extra: $0.baseAddress!)
                    }
                }
                return try model.run(fn.name, ids: ip.baseAddress!, mask: mp.baseAddress!, sequences: B, width: T, extra: nil)
            } } }
        } catch let failure as TextModel.Failure {
            throw InferenceError.invalidTensor("\(fn.name): \(failure)")
        }
        return outputs.map { name in
            let o = fn.outputs.firstIndex { $0.name == name }!, t = fn.outputs[o].tensor, w = fn.widths[t]
            if fn.tokenTensors.contains(t) { return Tensor(float32: got[o], shape: [B, T, w]) }
            return Tensor(float32: got[o], shape: w == 1 ? [B] : [B, w])
        }
    }
}
#endif
