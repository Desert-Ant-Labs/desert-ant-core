// Audio and text convolution networks from audiocnn files (family 9 of the container): Align's cascade stages. Each
// stage is a 2D convolution stack over a log-mel crop, a lexical vector from the word's bytes, its language and its
// boundary kind, and a 1D convolution head to one logit per frame. f32 throughout, in the C kernels' fixed order of
// fused multiply-adds, so every CPU gives the same logits; a batch's items run on the pool's threads, one item each.
import CAntKernels

public final class AudioCNNNet: @unchecked Sendable {
    /// The stages by name, each with its crop width in frames.
    public let names: [String], frames: [Int]
    public let mels: Int, textLen: Int, byteVocab: Int, languages: Int, kinds: Int
    public let threads: Int
    /// The shape's limits, the ones ml-core's writer checks (ml_core.export.ant.audiocnn.LIMITS).
    static let limits = [8, 1024, 1024, 65536, 1024, 65536, 1024, 64, 8192, 8192, 16, 16]
    static let maxFrames = 65536, maxChannels = 4096, maxKernel = 15, maxPool = 16, maxFloats = 1 << 28
    let map: UnsafeMutableRawPointer, mapSize: Int
    let shape: UnsafeMutablePointer<ant_acnn_shape>
    let stages: UnsafeMutablePointer<ant_acnn_stage>
    let pool: Pool
    let scratch: UnsafeMutablePointer<Float>, scratchStride: Int
    let simd: Int32

    /// `threads` includes the caller.
    public init(path file: String, threads: Int) throws {
        var size = 0
        guard let m = ant_map(file, &size) else { throw AntKernelsError.open(file) }
        var parsed = false
        defer { if !parsed { ant_unmap(m, size) } }
        let c = try Container(base: UnsafeRawPointer(m), size: size)
        guard c.family == AntFamily.audiocnn.rawValue else { throw AntKernelsError.format("not an audiocnn file") }
        guard c.version == Container.version else { throw AntKernelsError.format("audiocnn files are version 3, not \(c.version)") }
        let t = c.table
        let s = try c.shape(12)
        let fields = ["stages", "mels", "text_len", "byte_vocab", "byte_dim", "languages", "lang_dim", "kinds", "lex_hidden", "lex_dim",
                      "audio_layers", "head_layers"]
        for (i, v) in s.enumerated() where !(1...AudioCNNNet.limits[i]).contains(v) {
            throw AntKernelsError.format("shape \(fields[i]) = \(v), the kernels take 1-\(AudioCNNNet.limits[i])")
        }
        let nStages = s[0], byteDim = s[4], langDim = s[6], lexHidden = s[8], lexDim = s[9], audioLayers = s[10], headLayers = s[11]
        mels = s[1]; textLen = s[2]; byteVocab = s[3]; languages = s[5]; kinds = s[7]

        func u32s(_ name: String, _ count: Int) throws -> [Int] {
            let p = try t.raw(name, bytes: count * 4, alignment: 4)
            return (0..<count).map { Int(p.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
        }
        frames = try u32s("stages", nStages)
        guard let nameBytes = t.size("stage.names") else { throw AntKernelsError.format("missing stage.names") }
        let raw = try t.raw("stage.names", bytes: nameBytes, alignment: 1)
        let text = UnsafeRawBufferPointer(start: raw, count: nameBytes)
        names = text.split(separator: 0x0A, omittingEmptySubsequences: false).map { String(decoding: $0, as: UTF8.self) }
        guard names.count == nStages, Set(names).count == nStages,
              text.allSatisfy({ (0x21...0x7E).contains($0) || $0 == 0x0A }),
              names.allSatisfy({ (1...64).contains($0.utf8.count) && !$0.contains("/") && !$0.contains(".") }) else {
            throw AntKernelsError.format("stage.names must name each stage once, 1-64 printable characters without space, slash or dot")
        }
        for (name, f) in zip(names, frames) where !(1...AudioCNNNet.maxFrames).contains(f) {
            throw AntKernelsError.format("stage \(name): \(f) frames, the kernels take 1-\(AudioCNNNet.maxFrames)")
        }
        let audio = try u32s("audio", 3 * audioLayers), head = try u32s("head", 3 * headLayers)

        var sh = ant_acnn_shape()
        sh.mels = Int32(mels); sh.text_len = Int32(textLen); sh.byte_dim = Int32(byteDim); sh.lang_dim = Int32(langDim)
        sh.kinds = Int32(kinds); sh.lex_hidden = Int32(lexHidden); sh.lex_dim = Int32(lexDim)
        sh.audio_layers = Int32(audioLayers); sh.head_layers = Int32(headLayers)
        var cin = 1, mm = mels, widest = 0
        var audioIn: [Int] = []
        for j in 0..<audioLayers {
            let cout = audio[3 * j], k = audio[3 * j + 1], p = audio[3 * j + 2]
            guard (1...AudioCNNNet.maxChannels).contains(cout), k % 2 == 1, k <= AudioCNNNet.maxKernel, (1...AudioCNNNet.maxPool).contains(p),
                  mm % p == 0 else {
                throw AntKernelsError.format("audio layer \(j): cout \(cout), kernel \(k), pool \(p) over \(mm) mels")
            }
            set(&sh.audio_cout, j, Int32(cout)); set(&sh.audio_k, j, Int32(k)); set(&sh.audio_pool, j, Int32(p))
            audioIn.append(cin)
            widest = max(widest, cout * mels)
            cin = cout; mm /= p
        }
        var hin = cin + lexDim + 2
        var headIn: [Int] = []
        widest = max(widest, hin)
        for j in 0..<headLayers {
            let cout = head[3 * j], k = head[3 * j + 1], act = head[3 * j + 2]
            guard (1...AudioCNNNet.maxChannels).contains(cout), k % 2 == 1, k <= AudioCNNNet.maxKernel, act == 0 || act == 1 else {
                throw AntKernelsError.format("head layer \(j): cout \(cout), kernel \(k), act \(act)")
            }
            set(&sh.head_cout, j, Int32(cout)); set(&sh.head_k, j, Int32(k)); set(&sh.head_act, j, Int32(act))
            headIn.append(hin)
            hin = cout
        }
        guard hin == 1 else { throw AntKernelsError.format("the head ends on \(hin) channels, not one logit per frame") }
        let flat = textLen * byteDim + langDim + kinds

        let stagesP = UnsafeMutablePointer<ant_acnn_stage>.allocate(capacity: nStages)
        stagesP.initialize(repeating: ant_acnn_stage(), count: nStages)
        var scratchFloats = 0
        do {
            for (i, name) in names.enumerated() {
                let f = frames[i]
                guard widest * f <= AudioCNNNet.maxFloats else {
                    throw AntKernelsError.format("stage \(name): an activation of \(widest * f) floats, past \(AudioCNNNet.maxFloats)")
                }
                var st = ant_acnn_stage()
                st.frames = Int32(f)
                for j in 0..<audioLayers {
                    let cout = audio[3 * j], k = audio[3 * j + 1]
                    set(&st.audio_w, j, Optional(try t.floats("\(name).audio\(j).w", cout * audioIn[j] * k * k)))
                    set(&st.audio_b, j, Optional(try t.floats("\(name).audio\(j).b", cout)))
                }
                st.bytes = try t.floats("\(name).bytes", byteVocab * byteDim)
                st.langs = try t.floats("\(name).langs", languages * langDim)
                st.lex0_w = try t.floats("\(name).lex0.w", lexHidden * flat)
                st.lex0_b = try t.floats("\(name).lex0.b", lexHidden)
                st.lex1_w = try t.floats("\(name).lex1.w", lexDim * lexHidden)
                st.lex1_b = try t.floats("\(name).lex1.b", lexDim)
                st.pos = try t.floats("\(name).pos", 2 * f)
                for j in 0..<headLayers {
                    let cout = head[3 * j], k = head[3 * j + 1]
                    set(&st.head_w, j, Optional(try t.floats("\(name).head\(j).w", cout * headIn[j] * k)))
                    set(&st.head_b, j, Optional(try t.floats("\(name).head\(j).b", cout)))
                }
                stagesP[i] = st
                scratchFloats = max(scratchFloats, withUnsafePointer(to: &sh) { Int(ant_acnn_scratch($0, Int32(f))) })
            }
            guard scratchFloats <= 2 * AudioCNNNet.maxFloats else {
                throw AntKernelsError.format("a stage needs \(scratchFloats) floats of scratch, past \(2 * AudioCNNNet.maxFloats)")
            }
        } catch {
            stagesP.deallocate()
            throw error
        }
        stages = stagesP
        shape = .allocate(capacity: 1)
        shape.initialize(to: sh)
        map = m; mapSize = size
        pool = Pool(threads: max(1, threads))
        self.threads = pool.threads
        scratchStride = (scratchFloats + 15) / 16 * 16
        scratch = .allocate(capacity: scratchStride * pool.threads)
        #if arch(x86_64)
        let isa = CPUProfile.current.isa
        simd = isa == ANT_ISA_AVX512 ? 2 : isa.rawValue >= ANT_ISA_AVX2.rawValue ? 1 : 0
        #else
        simd = 0
        #endif
        parsed = true
    }

    deinit {
        scratch.deallocate()
        stages.deallocate()
        shape.deallocate()
        ant_unmap(map, mapSize)
    }

    /// The index of the stage called `name`.
    public func stage(named name: String) -> Int? { names.firstIndex(of: name) }

    /// Why these ids can't run, or nil when every one lies inside its table.
    public func refusal(bytes: UnsafeBufferPointer<Int32>, langs: UnsafeBufferPointer<Int32>, kinds kindIds: UnsafeBufferPointer<Int32>) -> String? {
        if let b = bytes.first(where: { !(0..<Int32(byteVocab)).contains($0) }) { return "text byte \(b) lies outside 0-\(byteVocab - 1)" }
        if let l = langs.first(where: { !(0..<Int32(languages)).contains($0) }) { return "language \(l) lies outside 0-\(languages - 1)" }
        if let k = kindIds.first(where: { !(0..<Int32(kinds)).contains($0) }) { return "boundary kind \(k) lies outside 0-\(kinds - 1)" }
        return nil
    }

    struct RunCtx {
        var shape: UnsafePointer<ant_acnn_shape>, stage: UnsafePointer<ant_acnn_stage>
        var mel: UnsafePointer<Float>, bytes: UnsafePointer<Int32>, langs: UnsafePointer<Int32>, kinds: UnsafePointer<Int32>
        var logits: UnsafeMutablePointer<Float>
        var n: Int, frames: Int, mels: Int, textLen: Int
        var scratch: UnsafeMutablePointer<Float>, stride: Int, simd: Int32
    }

    /// Each thread takes the next item until none are left, in its own scratch.
    static let job: Job = { me, _, raw in
        let c = Counted<RunCtx>.context(raw!), next = Counted<RunCtx>.next(raw!)
        let s = c.scratch + me * c.stride
        while true {
            let i = Int(ant_atomic_fetch_add(next, 1))
            if i >= c.n { break }
            ant_acnn_run(c.shape, c.stage, c.mel + i * c.mels * c.frames, c.bytes + i * c.textLen, c.langs[i], c.kinds[i],
                         c.logits + i * c.frames, s, c.simd)
        }
    }

    /// `n` items of stage `stage`: mel [n][mels][frames], bytes [n][textLen], langs and kinds [n], into logits
    /// [n][frames]. Every id must lie inside its table (see ``refusal(bytes:langs:kinds:)``). One caller at a time.
    public func run(stage: Int, n: Int, mel: UnsafePointer<Float>, bytes: UnsafePointer<Int32>, langs: UnsafePointer<Int32>,
                    kinds: UnsafePointer<Int32>, into logits: UnsafeMutablePointer<Float>) {
        precondition(names.indices.contains(stage) && n >= 0)
        guard n > 0 else { return }
        var c = Counted(context: RunCtx(shape: shape, stage: stages + stage, mel: mel, bytes: bytes, langs: langs, kinds: kinds,
                                        logits: logits, n: n, frames: frames[stage], mels: mels, textLen: textLen, scratch: scratch,
                                        stride: scratchStride, simd: simd))
        // The caller takes items like any worker: on a phone's little core it would hold the last one.
        pool.withCaller(pinned: CPUProfile.current.pinCaller, always: true) {
            withUnsafeMutablePointer(to: &c) { pool.run(AudioCNNNet.job, UnsafeMutableRawPointer($0), wide: true) }
        }
    }
}

/// Element `i` of a C array Swift imports as a tuple.
private func set<T, E>(_ tuple: inout T, _ i: Int, _ v: E) {
    withUnsafeMutableBytes(of: &tuple) { $0.storeBytes(of: v, toByteOffset: i * MemoryLayout<E>.stride, as: E.self) }
}
