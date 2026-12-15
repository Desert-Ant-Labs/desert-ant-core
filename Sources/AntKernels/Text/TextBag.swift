// An n-gram bag (op 5) and an attention pool (op 6) of a text file, Emo's: the bag sums hashed n-gram rows beside the
// trunk, and the pool weighs the trunk's kept tokens by a learned query. Layout in ml-core's
// `ml_core/export/ant/text_bag.py`. Every sum runs in one order in f32, and the softmax and tanh on ant_expf, so the
// heads give the same bits on every instruction set.
import CAntKernels

extension TextModel {
    /// The bag's session inputs, by the names the file's op 5 reads: ngram_buckets int32 [sequences][features][hashes],
    /// ngram_signs f32 of the same shape (only when the bag is signed), ngram_importance int32 [sequences][features]
    /// (only when the file holds the importance table), ngram_count f32 [sequences].
    public struct BagInputs {
        public let buckets: UnsafePointer<Int32>, signs: UnsafePointer<Float>?, importance: UnsafePointer<Int32>?, count: UnsafePointer<Float>
        public init(buckets: UnsafePointer<Int32>, signs: UnsafePointer<Float>?, importance: UnsafePointer<Int32>?, count: UnsafePointer<Float>) {
            self.buckets = buckets; self.signs = signs; self.importance = importance; self.count = count
        }
    }

    /// Refuses inputs the bag can't read: a missing or extra input, a bucket or importance row outside its table.
    func check(_ bag: BagInputs?, for fn: TextEncoder.Function, sequences: Int) throws {
        guard let op = fn.ops.first(where: { $0.kind == .bag }), let g = op.bag else {
            guard bag == nil else { throw Failure.bagInputs("\(fn.name) has no n-gram bag") }
            return
        }
        guard let bag else { throw Failure.bagInputs("\(fn.name) needs ngram_buckets and ngram_count") }
        guard (bag.signs != nil) == g.signed else { throw Failure.bagInputs(g.signed ? "the bag needs ngram_signs" : "the bag takes no ngram_signs") }
        guard (bag.importance != nil) == (g.importance != nil) else {
            throw Failure.bagInputs(g.importance != nil ? "the bag needs ngram_importance" : "the bag takes no ngram_importance")
        }
        for i in 0..<(sequences * g.features * g.hashes) where !(0..<g.buckets).contains(Int(bag.buckets[i])) {
            throw Failure.bagInputs("bucket \(bag.buckets[i]) outside the table's \(g.buckets) rows")
        }
        if let im = bag.importance {
            for i in 0..<(sequences * g.features) where !(0..<g.importanceRows).contains(Int(im[i])) {
                throw Failure.bagInputs("importance row \(im[i]) outside the table's \(g.importanceRows) rows")
            }
        }
        for r in 0..<sequences where !bag.count[r].isFinite { throw Failure.bagInputs("ngram_count \(bag.count[r]) is not finite") }
        if let sg = bag.signs {
            for i in 0..<(sequences * g.features * g.hashes) where !sg[i].isFinite { throw Failure.bagInputs("ngram_signs holds \(sg[i])") }
        }
    }
}

extension TextRunner {
    /// Op 5 into y [sequences][stride]: per sequence, over features then hashes, each table row times its importance and
    /// sign added in that order, then the sum divided by max(count, 1). A row whose weight is 0 adds nothing and is
    /// skipped: the SDK pads unused features with sign 0.
    func bagSum(_ op: TextEncoder.Op, _ inputs: TextModel.BagInputs, sequences B: Int, into y: inout [Float], stride S: Int) {
        let g = op.bag!, D = g.dim, F = g.features, K = g.hashes, m = g.table, nb = m.blocks
        var row = [Float](repeating: 0, count: nb * 32)
        for r in 0..<B {
            var acc = [Float](repeating: 0, count: D)
            for f in 0..<F {
                for k in 0..<K {
                    let i = (r * F + f) * K + k
                    var w: Float = 1
                    if let imp = g.importance, let im = inputs.importance { w = imp[Int(im[r * F + f]) * K + k] }
                    if let sg = inputs.signs { w = w * sg[i] }
                    if w == 0 { continue }
                    row.withUnsafeMutableBufferPointer {
                        ant_dequant_row(m.codes, m.scales, Int32(nb), m.q8 ? 1 : 0, Int32(inputs.buckets[i]), w, $0.baseAddress!)
                    }
                    for c in 0..<D { acc[c] = acc[c] + row[c] }
                }
            }
            let n = max(inputs.count[r], 1)
            for c in 0..<D { y[r * S + c] = acc[c] / n }
        }
    }

    /// Op 6 into y [sequences][stride]: the prefix tensor's values, then per span the LayerNorm of its kept tokens'
    /// states weighted by the softmax of (aproj(tanh(x_t)) + b) . q / sqrt(width). A span with no kept token pools zeros,
    /// so its vector is the norm's bias.
    func attentionPool(_ f: TextEncoder, _ op: TextEncoder.Op, spans: [(start: Int, count: Int)], prefix: ([Float], Int)?,
                       into y: inout [Float], stride S: Int) {
        let B = spans.count, W = f.width, pool = op.pool!, n = spans.last.map { $0.start + $0.count } ?? 0
        var scores = [Float](repeating: 0, count: n)
        if n > 0, let xp = xHost {
            var t = [Float](UnsafeBufferPointer(start: xp, count: n * W))
            t.withUnsafeMutableBufferPointer { ant_tanh($0.baseAddress!, Int32(n * W)) }
            var proj = [Float](repeating: 0, count: n * W)
            t.withUnsafeMutableBufferPointer { ts in
                proj.withUnsafeMutableBufferPointer { o in
                    backend.linear(op.w!, backend.host(ts.baseAddress!), rows: n, into: backend.host(o.baseAddress!), bias: nil, siluInput: false,
                                   reluOutput: false)
                }
            }
            let root = Float(W).squareRoot()
            for i in 0..<n {
                var s: Float = 0
                for c in 0..<W { s = s + (proj[i * W + c] + op.b![c]) * pool.q[c] }
                scores[i] = s / root
            }
        }
        var v = [Float](repeating: 0, count: B * W)
        for (r, s) in spans.enumerated() where s.count > 0 {
            let xp = xHost!
            scores.withUnsafeMutableBufferPointer { ant_softmax($0.baseAddress! + s.start, Int32(s.count)) }
            for t in s.start..<(s.start + s.count) {
                let a = scores[t]
                for c in 0..<W { v[r * W + c] = v[r * W + c] + a * xp[t * W + c] }
            }
        }
        v.withUnsafeMutableBufferPointer { vs in
            backend.layerNorm(backend.host(vs.baseAddress!), backend.host(vs.baseAddress!), residual: nil, pool.norm, rows: B, width: W, eps: f.eps,
                              feeding: nil)
        }
        let P = prefix?.1 ?? 0
        for r in 0..<B {
            if let (p, pw) = prefix {
                let ps = (pw + 31) / 32 * 32
                for c in 0..<pw { y[r * S + c] = p[r * ps + c] }
            }
            for c in 0..<W { y[r * S + P + c] = v[r * W + c] }
        }
    }
}
