import DesertAnt

// All platforms use the same metadata. Its positional names (`args_0`, `output_0`)
// map to the same named tensors in the Ant Kernels and generated Core ML graphs.

/// A graph the meta names one way, run by a session whose tensors are named another: inputs and outputs map by name.
struct RenamedSession: InferenceSession {
    let inner: any InferenceSession
    /// The meta's input name to the session's.
    let inputs: [String: String]
    /// The meta's output name to the session's.
    let outputs: [String: String]

    /// Pairs the meta's names with the session's in order; the two lists must be the same length.
    init(_ inner: any InferenceSession, inputs: [String], as innerInputs: [String], outputs: [String], as innerOutputs: [String]) throws(WhoError) {
        guard Set(inputs).count == inputs.count, Set(outputs).count == outputs.count else {
            throw WhoError.invalidModel("the metadata repeats an input or output name")
        }
        guard inputs.count == innerInputs.count, outputs.count == innerOutputs.count else {
            throw WhoError.invalidModel("the meta names \(inputs.count) inputs and \(outputs.count) outputs where the graph "
                                        + "takes \(innerInputs.count) and gives \(innerOutputs.count)")
        }
        self.inner = inner
        self.inputs = Dictionary(uniqueKeysWithValues: zip(inputs, innerInputs))
        self.outputs = Dictionary(uniqueKeysWithValues: zip(outputs, innerOutputs))
    }

    func run(inputs given: [String: Tensor], outputs wanted: [String], deviceId: String?) async throws -> [Tensor] {
        var mapped: [String: Tensor] = [:]
        for (name, tensor) in given {
            guard let renamed = inputs[name] else { throw WhoError.predictionFailed("the graph has no input \(name)") }
            mapped[renamed] = tensor
        }
        let names = try wanted.map { name in
            guard let renamed = outputs[name] else { throw WhoError.predictionFailed("the graph has no output \(name)") }
            return renamed
        }
        return try await inner.run(inputs: mapped, outputs: names, deviceId: deviceId)
    }

    func inputWidth(_ name: String) -> Int? { inputs[name].flatMap(inner.inputWidth) }
    var runsConcurrently: Bool { inner.runsConcurrently }
}

/// The voice graph on a vision file: the voice filterbank `[1, T, mels]` in, as a one-channel image `[1, mels, T, 1]`
/// in the file's pixels; the trunk's last feature map `[1, C, mels/8, T/8]` out, flattened to the columns the voice path
/// reads, `[1, T/8, C x mels/8]`, a column's features channel-major.
struct VoiceImageSession: InferenceSession {
    /// pixels = mel x scale + offset: ml-who's `antkernels.PIXELS`, which the export folds into the file's input
    /// arithmetic so its first convolution sees the mel. The SDK parity test holds the two to each other.
    static let pixels: (scale: Float, offset: Float) = (8, 128)
    /// The vision runner's input and its one head.
    static let image = "image", head = "columns"

    let inner: any InferenceSession
    /// The meta's tensor names.
    let input: String, output: String
    let mels: Int

    func run(inputs given: [String: Tensor], outputs wanted: [String], deviceId: String?) async throws -> [Tensor] {
        guard wanted.allSatisfy({ $0 == output }) else { throw WhoError.predictionFailed("the voice graph gives \(output) only") }
        guard let tensor = given[input], let mel = tensor.float32Values, mel.count % mels == 0 else {
            throw WhoError.predictionFailed("the voice graph takes \(input), [1, frames, \(mels)] float32")
        }
        let frames = mel.count / mels
        var image = [Float](repeating: 0, count: mel.count)
        let (scale, offset) = Self.pixels
        for t in 0..<frames {
            for m in 0..<mels { image[m * frames + t] = mel[t * mels + m] * scale + offset }   // [T, M] -> [M, T]
        }
        let out = try await inner.run(inputs: [Self.image: Tensor(float32: image, shape: [1, mels, frames, 1])],
                                      outputs: [Self.head], deviceId: deviceId)
        guard let map = out.first, map.shape.count == 4, let values = map.float32Values else {
            throw WhoError.predictionFailed("the voice file gave no feature map")
        }
        let (c, h, w) = (map.shape[1], map.shape[2], map.shape[3])
        var columns = [Float](repeating: 0, count: values.count)
        for k in 0..<(c * h) {
            for x in 0..<w { columns[x * c * h + k] = values[k * w + x] }                              // [C x H, W] -> [W, C x H]
        }
        let result = Tensor(float32: columns, shape: [1, w, c * h])
        return wanted.map { _ in result }
    }

    func inputWidth(_ name: String) -> Int? { name == input ? inner.inputWidth(Self.image) : nil }
    var runsConcurrently: Bool { inner.runsConcurrently }
}

/// The native kernels share one session. Core ML opens a separate program for each graph.
func diarizerSessions(meta: Model.Meta, open: (String) throws(WhoError) -> any InferenceSession) throws(WhoError) -> [String: any InferenceSession] {
    var sessions: [String: any InferenceSession] = [:]
    for window in meta.windows {
        let encoder = Model.key(window.encoder.compiled, window.encoder.signature)
        sessions[encoder] = try RenamedSession(
            open(encoder), inputs: window.encoder.inputs, as: ["mel"], outputs: window.encoder.outputs, as: ["memory", "frames"])
        let pieces = window.chunks.indices
        let queries = Model.key(window.queries.compiled, window.queries.signature)
        sessions[queries] = try RenamedSession(
            open(queries), inputs: window.queries.inputs, as: ["memory"] + pieces.map { "frames_\($0)" },
            outputs: window.queries.outputs, as: ["presence", "queries"] + pieces.map { "masks_\($0)" })
    }
    return sessions
}

func antGraphSessions(meta: Model.Meta, diarizer: any InferenceSession, voice: (any InferenceSession)?) throws(WhoError) -> [String: any InferenceSession] {
    var sessions = try diarizerSessions(meta: meta) { _ in diarizer }
    if let info = meta.voice {
        guard let voice else { throw WhoError.invalidModel("the meta has a voice graph and there is no voice file") }
        guard info.inputs.count == 1, info.outputs.count == 1 else { throw WhoError.invalidModel("the voice graph is not one tensor in, one out") }
        guard voice.inputWidth(VoiceImageSession.image) == info.mel_frames else {
            throw WhoError.invalidModel("the voice file reads \(voice.inputWidth(VoiceImageSession.image).map(String.init) ?? "no") frames, "
                                        + "the meta \(info.mel_frames)")
        }
        sessions[Model.key(info.compiled, info.signature)] = VoiceImageSession(inner: voice, input: info.inputs[0], output: info.outputs[0],
                                                                               mels: info.frontend.n_mels)
    }
    return sessions
}
