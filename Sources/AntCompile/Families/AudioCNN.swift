// Audio and text convolution networks (Align).
#if canImport(Darwin)

public struct AudioCNNInterface: Sendable {
    /// Items per call.
    public var batch: Int = 16
    public var mel = "mel", bytes = "text_bytes", language = "language_id", kind = "boundary_kind"
    public var melType: DType = .fp16
    /// The logits' name; nil: the stage's own.
    public var output: String? = nil
    public init() {}
}

public enum AudioCNNFamily {
    /// One stage of the file, by name, as one model.
    public static func lower(_ a: Antk, stage: String, interface io: AudioCNNInterface = AudioCNNInterface()) throws -> Program {
        guard a.family == 9 else { throw AntkError("not an audiocnn file (family \(a.family))") }
        let s = try a.shape()
        guard s.count == 12, s.allSatisfy({ $0 > 0 }) else { throw AntkError("invalid audio CNN shape") }
        let (mels, textLen, byteVocab, byteDim, languages, langDim, kinds, lexHidden, lexDim, audioLayers, headLayers) =
            (s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11])
        let names = String(decoding: try a.values("stage.names", UInt8.self), as: UTF8.self).split(separator: "\n").map(String.init)
        let frames = try a.values("stages", UInt32.self).map(Int.init)
        guard names.count == s[0], frames.count == names.count, let si = names.firstIndex(of: stage),
              frames[si] > 0 else { throw AntkError("invalid audio stage \(stage)") }
        let T = frames[si], N = io.batch, p = stage + "."
        let audio = try a.values("audio", UInt32.self).map(Int.init), head = try a.values("head", UInt32.self).map(Int.init)
        guard audio.count == 3 * audioLayers, head.count == 3 * headLayers else { throw AntkError("invalid audio CNN layers") }

        let f = Function("main")
        func floats(_ name: String, _ shape: [Int]) throws -> Value { f.floats(try a.floats(name, shape.reduce(1, *)), shape) }
        var x = f.cast(f.input(io.mel, [N, 1, mels, T], io.melType), f.compute)
        var C = 1
        for l in 0..<audioLayers {
            let (cout, k, pool) = (audio[3 * l], audio[3 * l + 1], audio[3 * l + 2])
            x = f.conv(x, try floats("\(p)audio\(l).w", [cout, C, k, k]), bias: try floats("\(p)audio\(l).b", [cout]),
                       pads: [k / 2, k / 2, k / 2, k / 2])
            x = f.unary(.silu, x)
            if pool > 1 { x = f.maxPool(x, kernel: [pool, 1], strides: [pool, 1]) }
            C = cout
        }
        // A pool over the remaining bands avoids a slow reduction on the Neural Engine.
        x = f.avgPool(x, kernel: [f.shape(x)[2], 1], strides: [1, 1])

        let bytes = f.gather(try floats("\(p)bytes", [byteVocab, byteDim]), f.input(io.bytes, [N, textLen], .int32))
        let lang = f.gather(try floats("\(p)langs", [languages, langDim]), f.input(io.language, [N], .int32))
        var eye = [Float](repeating: 0, count: kinds * kinds)
        for i in 0..<kinds { eye[i * kinds + i] = 1 }
        let kind = f.gather(f.floats(eye, [kinds, kinds]), f.input(io.kind, [N], .int32))
        let flat = textLen * byteDim + langDim + kinds
        var lex = f.concat([f.reshape(bytes, [N, textLen * byteDim]), lang, kind], axis: 1)
        lex = f.unary(.silu, f.linear(lex, try floats("\(p)lex0.w", [lexHidden, flat]), bias: try floats("\(p)lex0.b", [lexHidden])))
        lex = f.unary(.silu, f.linear(lex, try floats("\(p)lex1.w", [lexDim, lexHidden]), bias: try floats("\(p)lex1.b", [lexDim])))
        let spread = f.mul(f.reshape(lex, [N, lexDim, 1, 1]), f.floats([Float](repeating: 1, count: T), [1, 1, 1, T]))
        let pos = f.mul(try floats("\(p)pos", [1, 2, 1, T]), f.floats([Float](repeating: 1, count: N), [N, 1, 1, 1]))
        var h = f.concat([x, spread, pos], axis: 1)
        var cin = C + lexDim + 2
        for l in 0..<headLayers {
            let (cout, k, act) = (head[3 * l], head[3 * l + 1], head[3 * l + 2])
            h = f.conv(h, try floats("\(p)head\(l).w", [cout, cin, 1, k]), bias: try floats("\(p)head\(l).b", [cout]), pads: [0, 0, k / 2, k / 2])
            if act == 1 { h = f.unary(.silu, h) }
            cin = cout
        }
        f.output(f.cast(f.reshape(h, [N, T]), .fp16), io.output ?? stage)
        return Program(f)
    }
}
#endif
