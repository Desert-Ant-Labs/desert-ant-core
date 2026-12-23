// The generated paths and function signatures must agree with the SDK's loaders.
// The model's Apple download lists the Ant Kernels files these recipes read.
#if canImport(Darwin)

public struct AntRecipe: Sendable {
    /// The Ant Kernels file, relative to the model's directory; nil for an artifact built from a definition alone.
    public let antk: String?
    /// Set when the same SDK and weights produce a different graph on another OS.
    let cacheVariant: String?
    /// The family's lowering to the artifact's interface.
    public let lower: @Sendable (Antk?) throws -> Program
    /// Files the loader needs alongside the program, extracted from the weights.
    public let sidecars: [String: @Sendable (Antk) throws -> [UInt8]]

    public init(antk: String?, cacheVariant: String? = nil,
                sidecars: [String: @Sendable (Antk) throws -> [UInt8]] = [:], lower: @escaping @Sendable (Antk?) throws -> Program) {
        self.antk = antk; self.cacheVariant = cacheVariant; self.lower = lower; self.sidecars = sidecars
    }
    init(_ antk: String, cacheVariant: String? = nil,
         sidecars: [String: @Sendable (Antk) throws -> [UInt8]] = [:], _ lower: @escaping @Sendable (Antk) throws -> Program) {
        self.init(antk: antk, cacheVariant: cacheVariant, sidecars: sidecars) { weights in
            guard let weights else { throw AntkError("missing weights for \(antk)") }
            return try lower(weights)
        }
    }
}

public enum AntRecipes {
    /// The recipe for `file` of model `model` (its catalog id), or nil.
    public static func recipe(model: String, file: String) -> AntRecipe? { all[model]?[file] }

    // Separate attention operations are faster on macOS 26. The fused graph avoids slow reopens on 27.
    private static let fuseRedactAttention: Bool = {
        if #available(macOS 27, iOS 27, tvOS 27, visionOS 27, watchOS 27, *) { return true }
        return false
    }()

    public static let all: [String: [String: AntRecipe]] = [
        "align": [
            "align-coarse.mlmodelc": AntRecipe("ant/align.antk") { a in
                var io = AudioCNNInterface(); io.output = "var_155"
                return try AudioCNNFamily.lower(a, stage: "coarse", interface: io)
            },
            "align-fine.mlmodelc": AntRecipe("ant/align.antk") { a in
                var io = AudioCNNInterface(); io.output = "var_155"
                return try AudioCNNFamily.lower(a, stage: "fine", interface: io)
            },
        ],
        "clear": [
            "clear-natural.mlmodelc": AntRecipe("ant/clear-natural.antk") { try EnhanceFamily.lower($0) },
            "clear-studio.mlmodelc": AntRecipe("ant/clear-studio.antk") { try EnhanceFamily.lower($0) },
        ],
        "clips": [
            // Fused attention with a mask fails to load on the M5's Neural Engine. The variant rebuilds cached fused programs.
            "clips.mlmodelc": AntRecipe("ant/clips.antk", cacheVariant: "separate-attention") { a in
                var io = TextInterface(); io.batch = 16; io.weights = .perRow
                return try TextFamily.lower(a, interface: io)
            },
        ],
        "ear": [
            "ear.mlmodelc": AntRecipe("ant/ear.antk") { a in
                var io = ViTInterface(); io.mel = .bandsFirst
                return try ViTFamily.lower(a, interface: io)
            },
        ],
        "emo": [
            "emo.mlmodelc": AntRecipe("ant/emo.antk") { a in
                var io = TextInterface()
                io.ids = "sem_ids"; io.mask = "sem_mask"; io.maskType = .fp32; io.keepUnitWidth = true; io.weights = .fp16
                return try TextFamily.lower(a, interface: io)
            },
        ],
        "eye": [
            "eye.mlmodelc": AntRecipe("ant/eye.antk") { a in
                var io = ViTInterface(); io.shapes = ["sharpness": [1], "sharpness_logit": [1], "person_heatmap": [1, 1, 48, 48]]
                // Rounding in the transformer and requantizing the box heads can both add a person detection.
                io.preservePrecision = ["spatial"]
                let program = try ViTFamily.lower(a, interface: io)
                if let peak = program.functions.first(where: { $0.name == "photo_peak" }),
                   !program.functions.contains(where: { $0.name == "photo" }) {
                    program.add(Function("photo", from: peak, omitting: "peak_logits"))
                }
                return program
            },
        ],
        "face": [
            "face_detect.mlmodelc": AntRecipe("ant/face_detect.antk") { try VisionFamily.lower($0, interface: ImageInterface(layout: .nchw01)) },
            "face.mlmodelc": AntRecipe("ant/face.antk") {
                try VisionFamily.lower($0, interface: ImageInterface(layout: .nchw01, outputs: ["scores": "embedding"]))
            },
        ],
        "gist": [
            "gist.mlmodelc": gist(""),
            "en_gist.mlmodelc": gist("en_"),
        ],
        "groove": [
            "groove.mlmodelc": AntRecipe("ant/groove.antk") { a in
                var io = ViTInterface(); io.mel = .framesFirst; io.dtype = .fp32
                return try ViTFamily.lower(a, interface: io)
            },
        ],
        "moderator": [
            "moderator.mlmodelc": AntRecipe("ant/moderator.antk") { try VisionFamily.lower($0) },
        ],
        "redact": [
            "redact.mlmodelc": AntRecipe("ant/redact.antk", cacheVariant: fuseRedactAttention ? "fused" : nil) { a in
                var io = TextInterface()
                io.ids = "input_ids"; io.mask = "attention_mask"; io.bertInputs = true
                if fuseRedactAttention { io.fusedAttention = ["tag"] }
                return try TextFamily.lower(a, interface: io)
            },
        ],
        "shapes": [
            "coreml-palette4/shapes.mlmodelc": AntRecipe("ant/shapes.antk") { a in
                var io = ViTInterface(); io.strokeType = .fp16
                return try ViTFamily.lower(a, interface: io)
            },
        ],
        "toxic": [
            // The token table the SDK reads is written beside the program.
            "coreml-mixed/toxic.mlmodelc": AntRecipe("ant/toxic.antk", sidecars: ["toxic_table.bin": toxicTable]) { a in
                var io = TextInterface()
                io.embeddings = "embeddings"; io.mask = "attention_mask"; io.maskType = .fp16; io.outputType = .fp32; io.keepUnitWidth = true
                return try TextFamily.lower(a, interface: io)
            },
        ],
        "uhm": [
            "uhm.mlmodelc": AntRecipe("ant/uhm.antk") { try AudioFamily.lower($0) },
        ],
        "voz": [
            "encoder.mlmodelc": AntRecipe("ant/encoder.antk") { try ConformerFamily.encoder($0, frames: 1500) },
            "decoder.mlmodelc": AntRecipe("ant/encoder.antk") { try ConformerFamily.decoder($0, logits: 8198) },
            "mel.mlmodelc": AntRecipe(antk: nil) { _ in MelFrontend.voz() },
        ],
        "who": [
            "coreml-int8/encoder_6000.mlmodelc": AntRecipe("ant/who.antk") { try DiarizerFamily($0, frames: 6000).encoder() },
            "coreml-int8/encoder_30000.mlmodelc": AntRecipe("ant/who.antk") { try DiarizerFamily($0, frames: 30000).encoder() },
            "coreml-int8/queries_6000.mlmodelc": AntRecipe("ant/who.antk") { try DiarizerFamily($0, frames: 6000).queries() },
            "coreml-int8/queries_30000.mlmodelc": AntRecipe("ant/who.antk") { try DiarizerFamily($0, frames: 30000).queries() },
            "coreml-int8/voice_3256.mlmodelc": AntRecipe("ant/voice.antk") {
                try VisionFamily.lower($0, interface: ImageInterface(input: "mel", layout: .mel))
            },
        ],
    ]

    /// `toxic_table.bin` from the file's token table.
    @Sendable static func toxicTable(_ a: Antk) throws -> [UInt8] {
        let s = try a.shape()
        guard s.count >= 5, s[4] > 0, s[1] > 0 else { throw AntkError("invalid Toxic table dimensions") }
        let V = s[4], W = s[1]
        let palette = try a.values("embed.tokens.palette", UInt8.self), codes = try a.values("embed.tokens.codes", UInt8.self)
        guard palette.count == V * 2, W.isMultiple(of: 2), codes.count == V * (W / 2) else {
            throw AntkError("embed.tokens is not 4-bit palettes of 16 rows")
        }
        var out: [UInt8] = Array("TXTB".utf8) + [1]
        for v in [V, W, 16, 16] { withUnsafeBytes(of: UInt32(v).littleEndian) { out += $0 } }
        return out + palette + codes
    }

    private static func gist(_ prefix: String) -> AntRecipe {
        AntRecipe(prefix.isEmpty ? "ant/gist.antk" : "ant/gist-en.antk", sidecars: [
            prefix + "gist_embedding.i8": gistTable,
            prefix + "gist_embedding.json": { a in
                let s = try a.shape()
                guard s.count >= 5 else { throw AntkError("missing Gist table dimensions") }
                return Array(#"{"vocab_size": \#(s[4]), "dim": \#(s[1]), "scale": 1.0, "normalize": true}"#.utf8)
            },
        ]) { try TextFamily.pooledHead($0) }
    }

    /// Gist stores four interleaved rows per tile, with a scale of one on every block.
    @Sendable static func gistTable(_ a: Antk) throws -> [UInt8] {
        let s = try a.shape()
        guard s.count >= 5, s[4] > 0, s[1] > 0 else { throw AntkError("invalid Gist table dimensions") }
        let rows = s[4], width = s[1]
        let codes = try a.values("embed.tokens.codes", UInt8.self)
        let scales = try a.values("embed.tokens.scales", UInt16.self)
        guard width % 32 == 0, codes.count % width == 0, codes.count / width == (rows + 3) / 4 * 4, scales.count == codes.count / 32,
              scales.allSatisfy({ $0 == Half.bits(1) }) else { throw AntkError("unexpected Gist token table") }
        var table = [UInt8](repeating: 0, count: rows * width)
        for r in 0..<rows {
            for c in stride(from: 0, to: width, by: 4) {
                let from = (r / 4 * width + c + r % 4) * 4
                for i in 0..<4 { table[r * width + c + i] = codes[from + i] }
            }
        }
        return table
    }
}
#endif
