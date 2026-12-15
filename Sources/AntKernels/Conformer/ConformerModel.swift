// A conformer encoder (the Parakeet family) on the Ant Kernels: log-mel features to the frames' projections, one window at
// a time, at the audio's exact length. With the decode step in the file, also the TDT decode step.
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

public final class ConformerModel: @unchecked Sendable {
    public let encoder: ConformerEncoder
    let backend: CPUBackend
    let runner: ConformerRunner<CPUBackend>
    /// The decode step's backend: the encoder's, or one of its own (CPUProfile.decodeBesideEncoder, decodeThreads).
    let decodeBackend: CPUBackend
    let dec: Decoder?

    /// The decode step's matrices, and its scratch per lane: the prediction network's input and outputs of the last
    /// step, so a step on the same token and state (every blank) only runs the joint.
    struct Decoder {
        let w: DecodeStepWeights
        let x: UnsafeMutablePointer<Float>, gates: UnsafeMutablePointer<Float>, z: UnsafeMutablePointer<Float>
        let y: UnsafeMutablePointer<Float>, last: UnsafeMutablePointer<Float>, state: UnsafeMutablePointer<Float>
        let q2: Q8Rows, q1: Q8Rows
    }
    /// Lanes the decode step takes at once: the profile's speed choice. A lane's results are the same bits at any count.
    public let maxLanes: Int
    /// The decode step has its own pool, so it can run while the encoder does.
    public var decodesBesideEncoder: Bool { decodeBackend !== backend }
    var laneCached: [Bool] = []
    var changed: [Int] = []

    /// `threads` run every op, `productThreads` (little cores past `threads`) join the matrix products. Workers pin
    /// from the `pinBase`-th fastest CPU. `sharing` reuses another encoder's weights and repacked matrices.
    /// Repack the matrices on their first many-row product instead of at load (CPUBackend.packLater), for a runtime
    /// whose GPU encodes the long windows.
    nonisolated(unsafe) public static var deferPacking = false
    /// The deferred repacks done now, before the CPU encodes many rows.
    public func packDeferred() { backend.packDeferred() }
    /// The deferred matrices repacked one at a time as the CPU uses them (CPUBackend.transient).
    public func packTransient(_ on: Bool) { backend.transient = on }
    /// The GPU is gone and the CPU encodes every window from here: the deferred repacks all now, or under `lowMemory`
    /// one matrix at a time as they are used.
    public func cpuTakesOver(lowMemory: Bool) { if lowMemory { packTransient(true) } else { packDeferred() } }
    /// Matrices still waiting for their repack, and whether they repack one at a time.
    public var deferredMatrices: Int { backend.deferred.count }
    public var packsTransiently: Bool { backend.transient }

    public init(path: String, threads: Int, productThreads: Int, pinBase: Int = 0, sharing: ConformerModel? = nil) throws {
        let profile = CPUProfile.current
        encoder = try sharing?.encoder ?? ConformerEncoder(path: path)
        guard encoder.out != nil else { throw AntKernelsError.format("\(path) has no encoder projection") }
        let pool = Pool(threads: max(productThreads, threads), narrow: threads, pinBase: pinBase)
        // One-row products (the decode step) are memory-bound with the dot product: 2 threads read fastest.
        backend = CPUBackend(pool: pool, gemvThreads: profile.fastOneRow ? min(2, threads) : threads)
        runner = ConformerRunner(backend: backend)
        decodeBackend = profile.decodeBesideEncoder ? CPUBackend(pool: Pool(threads: 1), gemvThreads: 1)
            : profile.decodeThreads > 0 && sharing == nil
            ? CPUBackend(pool: Pool(threads: profile.decodeThreads), gemvThreads: profile.decodeThreads) : backend
        if let other = sharing {
            backend.packed = other.backend.packed
            backend.deferred = other.backend.deferred
        } else {
            var ms = [encoder.subLinear, encoder.pw1, encoder.pw2]
            for l in encoder.L { ms += l.matrices }
            if let m = encoder.out { ms.append(m) }
            if ConformerModel.deferPacking { backend.packLater(ms) } else { backend.prepare(ms) }
        }
        let L = profile.decodeLanes
        maxLanes = L
        laneCached = [Bool](repeating: false, count: L)
        if let w = encoder.decodeStep {
            let H = w.hidden
            dec = Decoder(w: w, x: .allocate(capacity: 2 * H * L), gates: .allocate(capacity: 4 * H * L),
                          z: .allocate(capacity: H * L), y: .allocate(capacity: w.logits * L), last: .allocate(capacity: 5 * H * L),
                          state: .allocate(capacity: 5 * H * L), q2: Q8Rows(cols: 2 * H, capacity: L), q1: Q8Rows(cols: H, capacity: L))
        } else {
            dec = nil
        }
    }

    deinit {
        if let d = dec {
            for p in [d.x, d.gates, d.z, d.y, d.last, d.state] { p.deallocate() }
            d.q2.free(); d.q1.free()
        }
    }

    public var hasDecoder: Bool { dec != nil }
    public var outWidth: Int { encoder.out!.rows }

    /// Forgets which lanes' prediction state is cached, so the next step runs the prediction network for every lane.
    public func forgetDecodeLanes() { for i in laneCached.indices { laneCached[i] = false } }

    /// One TDT decode step for several lanes at once (`lanes`: the active ones), each lane's buffers at its index times
    /// the given strides: the prediction network on `embed` (the last token's embedding) and its state (`hIn`, `cIn`:
    /// two layers of `hidden`, layer-major), then the joint against `enc` (one frame's projection). Writes `count`
    /// logits (tokens, blank, durations) and the new state. The prediction network runs for the lanes whose input
    /// changed, as one product over those rows; the joint for every active lane, as one product.
    public func decodeSteps(lanes: [Int], embed: UnsafePointer<Float>, hIn: UnsafePointer<Float>, cIn: UnsafePointer<Float>,
                            enc: UnsafePointer<Float>, logits: UnsafeMutablePointer<Float>, logitStride: Int, count: Int,
                            hOut: UnsafeMutablePointer<Float>, cOut: UnsafeMutablePointer<Float>) {
        guard let d = dec else { return }
        // The caller runs a share of every product here, outside withCaller, so it opts out of EcoQoS on its own.
        ant_qos_enter()
        defer { ant_qos_leave() }
        let H = d.w.hidden
        changed.removeAll(keepingCapacity: true)
        for lane in lanes {
            let key = d.last + lane * 5 * H, e = embed + lane * H, hi = hIn + lane * 2 * H, ci = cIn + lane * 2 * H
            let same = laneCached[lane] && memcmp(key, e, H * 4) == 0 && memcmp(key + H, hi, 2 * H * 4) == 0 && memcmp(key + 3 * H, ci, 2 * H * 4) == 0
            if !same {
                key.update(from: e, count: H); (key + H).update(from: hi, count: 2 * H); (key + 3 * H).update(from: ci, count: 2 * H)
                changed.append(lane)
            }
        }
        let m = changed.count
        let parallelCells = m >= 4 && decodeBackend !== backend && decodeBackend.pool.threads > 1
        if m > 0 {
            for l in 0..<2 {
                for (i, lane) in changed.enumerated() {
                    let input = l == 0 ? embed + lane * H : UnsafePointer(d.state + lane * 5 * H)
                    (d.x + i * 2 * H).update(from: input, count: H); (d.x + i * 2 * H + H).update(from: hIn + lane * 2 * H + l * H, count: H)
                }
                decodeBackend.linear(l == 0 ? d.w.l0 : d.w.l1, d.x, d.q2, m, d.gates, bias: l == 0 ? d.w.b0 : d.w.b1)
                let cell: (Int) -> Void = { i in
                    let lane = self.changed[i]
                    let st = d.state + lane * 5 * H
                    let h = st + l * H, c = st + 2 * H + l * H, cPrev = cIn + lane * 2 * H + l * H, g = d.gates + i * 4 * H
                    // The same bits on every platform: libm's expf and tanhf differ in the last bit between them.
                    ant_lstm_cell(g, cPrev, Int32(H), c, h)
                }
                if parallelCells {
                    decodeBackend.pool.parallelFor(m) { a, b in for i in a..<b { cell(i) } }
                } else {
                    for i in 0..<m { cell(i) }
                }
            }
            for (i, lane) in changed.enumerated() { (d.z + i * H).update(from: d.state + lane * 5 * H + H, count: H) }
            decodeBackend.linear(d.w.proj, d.z, d.q1, m, d.gates, bias: d.w.projB)
            for (i, lane) in changed.enumerated() { (d.state + lane * 5 * H + 4 * H).update(from: d.gates + i * H, count: H); laneCached[lane] = true }
        }
        for (i, lane) in lanes.enumerated() {
            let st = d.state + lane * 5 * H
            (hOut + lane * 2 * H).update(from: st, count: 2 * H); (cOut + lane * 2 * H).update(from: st + 2 * H, count: 2 * H)
            let dv = st + 4 * H, e = enc + lane * H, z = d.z + i * H
            for k in 0..<H { z[k] = max(e[k] + dv[k], 0) }
        }
        decodeBackend.linear(d.w.head, d.z, d.q1, lanes.count, d.y, bias: d.w.headB)
        for (i, lane) in lanes.enumerated() { (logits + lane * logitStride).update(from: d.y + i * d.w.logits, count: min(count, d.w.logits)) }
    }

    /// Projections [frames][outWidth] into `out` for features [n][mels], attending to the first `keys` frames (the
    /// rest still feed the convolutions). Returns the frame count, or a negative count when the window is empty or too long.
    public func encode(mels feats: UnsafePointer<Float>, n: Int, keys: Int, out: UnsafeMutablePointer<Float>) -> Int {
        backend.pool.withCaller(pinned: backend.profile.pinCaller, always: true) {
            let n3 = runner.encode(encoder, mels: feats, n: n, keys: keys)
            guard n3 > 0, let w = encoder.out else { return n3 }
            backend.linear(w, runner.x, rows: n3, into: backend.host(out), bias: encoder.outB, siluInput: false, reluOutput: false)
            return n3
        }
    }

    /// WEB PROTOTYPE: several windows in one pass (ConformerRunner.encodeBatch), their projections
    /// stacked [sum of frames][outWidth] into `out`, each window's the same as encode's. Returns each window's frame
    /// count, or nil when a window is empty or too long.
    public func encodeBatch(_ windows: [(feats: UnsafePointer<Float>, n: Int, keys: Int)], out: UnsafeMutablePointer<Float>) -> [Int]? {
        backend.pool.withCaller(pinned: backend.profile.pinCaller, always: true) {
            guard let counts = runner.encodeBatch(encoder, windows: windows), let w = encoder.out else { return nil }
            backend.linear(w, runner.x, rows: counts.reduce(0, +), into: backend.host(out), bias: encoder.outB, siluInput: false, reluOutput: false)
            return counts
        }
    }

    /// Run `body` (a window's other stages) with the calling thread on this encoder's first CPU where its workers are
    /// pinned, its affinity back after.
    public func pinned<T>(_ body: () throws -> T) rethrows -> T { try backend.pool.withCaller(pinned: true, body) }

    /// Run body(a, b) over chunks of [0, count) on this encoder's pool and wait for all of them.
    public func parallelFor(_ count: Int, _ body: (Int, Int) -> Void) { backend.pool.parallelFor(count, body) }
}

// WEB PROTOTYPE: what a port of the encoder to another backend checks itself against.
public extension ConformerModel {
    /// The encoder's shape for a port: width, heads, feed-forward width, kernel, layers, maxFrames.
    var gpuPlan: [String: Int] {
        ["width": encoder.width, "heads": encoder.heads, "ff": encoder.ff, "kernel": encoder.kernel, "layers": encoder.layers,
         "maxFrames": encoder.maxFrames, "outWidth": outWidth, "channels": encoder.channels, "mels": encoder.mels]
    }

    /// The subsampler's and the output projection's tensors for a GPU port: the int8 matrices (pw1, pw2, linear, out,
    /// one scale a row as layerInt8) and the floats, the convolutions tap-major [9][channels].
    func subInt8() -> [(String, [Int8], [Float], Int, Int)] {
        let f = encoder
        var m: [(String, Q4Matrix)] = [("pw1", f.pw1), ("pw2", f.pw2), ("linear", f.subLinear)]
        if let o = f.out { m.append(("out", o)) }
        return m.map { name, q in
            var w = [Int8](repeating: 0, count: q.rows * q.cols), s = [Float](repeating: 0, count: q.rows)
            w.withUnsafeMutableBufferPointer { wb in s.withUnsafeMutableBufferPointer { q.int8Rows(into: wb.baseAddress!, scales: $0.baseAddress!) } }
            return (name, w, s, q.rows, q.cols)
        }
    }
    func subFloats() -> [(String, [Float])] {
        let f = encoder, C = f.channels, W = f.width
        func a(_ p: UnsafePointer<Float>, _ n: Int) -> [Float] { Array(UnsafeBufferPointer(start: p, count: n)) }
        var r: [(String, [Float])] = [("conv0.w", a(f.conv0.w, 9 * C)), ("conv0.b", a(f.conv0.b, C)), ("dw1.w", a(f.dw1.w, 9 * C)),
                                      ("dw1.b", a(f.dw1.b, C)), ("dw2.w", a(f.dw2.w, 9 * C)), ("dw2.b", a(f.dw2.b, C)),
                                      ("pw1.b", a(f.pw1B, C)), ("pw2.b", a(f.pw2B, C)), ("linear.b", a(f.subLinearB, W))]
        if let o = f.out, let b = f.outB { r.append(("out.b", a(b, o.rows))) }
        return r
    }

    /// The subsampler alone for several windows (encodeBatch's first stage): its output, the residual stream
    /// [sum of frames][width], stays in the runner for a port to run the layers on and hand back. Returns each window's
    /// frame count and keys and the stream, or nil when a window is empty or too long.
    func subsampleBatch(_ windows: [(feats: UnsafePointer<Float>, n: Int, keys: Int)]) -> (counts: [Int], keys: [Int], x: UnsafeMutablePointer<Float>)? {
        backend.pool.withCaller(pinned: backend.profile.pinCaller, always: true) {
            runner.layerLimit = 0
            defer { runner.layerLimit = Int.max }
            guard let counts = runner.encodeBatch(encoder, windows: windows) else { return nil }
            return (counts, zip(windows, counts).map { min(max($0.keys, 1), $1) }, runner.x)
        }
    }

    /// The projections [rows][outWidth] of a residual stream [rows][width] after the layers (subsampleBatch's `x`, or a
    /// copy of it).
    func projectBatch(_ x: UnsafeMutablePointer<Float>, rows: Int, out: UnsafeMutablePointer<Float>) {
        backend.pool.withCaller(pinned: backend.profile.pinCaller, always: true) {
            guard let w = encoder.out else { return }
            backend.linear(w, backend.host(x), rows: rows, into: backend.host(out), bias: encoder.outB, siluInput: false, reluOutput: false)
        }
    }

    /// Conformer layer `l`'s int8 matrices, one scale a row: name, codes [rows][cols], scales, rows, cols.
    func layerInt8(_ l: Int) -> [(String, [Int8], [Float], Int, Int)] {
        layerMatrices(l).map { name, m in
            var w = [Int8](repeating: 0, count: m.rows * m.cols), s = [Float](repeating: 0, count: m.rows)
            w.withUnsafeMutableBufferPointer { wb in s.withUnsafeMutableBufferPointer { m.int8Rows(into: wb.baseAddress!, scales: $0.baseAddress!) } }
            return (name, w, s, m.rows, m.cols)
        }
    }
    /// The residual stream [frames][width] after the subsampler and the first `layers` conformer layers, for features
    /// [n][mels] attending to the first `keys` frames. Returns the frame count.
    func residual(mels feats: UnsafePointer<Float>, n: Int, keys: Int, layers: Int, out: UnsafeMutablePointer<Float>) -> Int {
        runner.layerLimit = layers
        defer { runner.layerLimit = Int.max }
        let n3 = runner.encode(encoder, mels: feats, n: n, keys: keys)
        if n3 > 0 { out.update(from: runner.x, count: n3 * encoder.width) }
        return n3
    }

    /// Every op's float output in conformer layer `layer` for features [n][mels]: `body(name, values)`, values
    /// [frames][width of that output].
    func trace(mels feats: UnsafePointer<Float>, n: Int, keys: Int, layer: Int, _ body: @escaping (String, [Float]) -> Void) {
        let W = encoder.width, FF = encoder.ff
        let widths = ["ff1Up": FF, "ff2Up": FF, "qkv": 3 * W, "pw1": 2 * W]
        var frames = 0
        runner.traceLayer = layer
        runner.layerLimit = layer + 1
        runner.trace = { name, buf in body(name, Array(UnsafeBufferPointer(start: buf, count: frames * (widths[name] ?? W)))) }
        defer { runner.traceLayer = -1; runner.layerLimit = Int.max; runner.trace = nil }
        frames = (((n - 1) / 2 + 1 - 1) / 2 + 1 - 1) / 2 + 1
        _ = runner.encode(encoder, mels: feats, n: n, keys: keys)
    }

    /// Conformer layer `l`'s matrices by name, in the order the layer uses them.
    func layerMatrices(_ l: Int) -> [(String, Q4Matrix)] {
        let y = encoder.L[l]
        return [("ff1Up", y.ff1Up), ("ff1Down", y.ff1Down), ("qkv", y.qkv), ("o", y.o), ("pw1", y.pw1), ("pw2", y.pw2),
                ("ff2Up", y.ff2Up), ("ff2Down", y.ff2Down)]
    }

    /// Conformer layer `l`'s float tensors by name: the five norms' weights and biases, the attention's u, v and
    /// position table, and the depthwise convolution's weights (tap-major [kernel][width]) and bias.
    func layerFloats(_ l: Int) -> [(String, [Float])] {
        let y = encoder.L[l], W = encoder.width, F = encoder.maxFrames
        func a(_ p: UnsafePointer<Float>, _ n: Int) -> [Float] { Array(UnsafeBufferPointer(start: p, count: n)) }
        var r: [(String, [Float])] = []
        for (name, nm) in [("nFF1", y.nFF1), ("nAtt", y.nAtt), ("nConv", y.nConv), ("nFF2", y.nFF2), ("nOut", y.nOut)] {
            r.append((name + ".w", a(nm.w, W))); r.append((name + ".b", a(nm.b, W)))
        }
        r += [("u", a(y.u, W)), ("v", a(y.v, W)), ("rel", a(y.rel, (2 * F - 1) * W)), ("dw.w", a(y.dwW, W * encoder.kernel)),
              ("dw.b", a(y.dwB, W))]
        if l + 1 < encoder.layers {
            let nx = encoder.L[l + 1].nFF1
            r.append(("next.nFF1.w", a(nx.w, W))); r.append(("next.nFF1.b", a(nx.b, W)))
        }
        return r
    }
}
