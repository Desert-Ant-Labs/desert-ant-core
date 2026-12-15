// Waveform networks (family 6) behind AntSession.
#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows) || DAL_WASM_ANT || DAL_ANT_NATIVE)
import AntKernels
import Synchronization

/// A waveform network: `audio` float32 [1, samples] (up to the file's longest) gives each output float32
/// [1, frames, width]. Uhm's detector passes its normalized 30s window and reads `probs`.
final class AudioRunner: AntRunner {
    let model: AudioModel
    /// A run owns the model's pool until it returns, so callers sharing the session take turns.
    private let running = Mutex(())

    /// Threads: every CPU the profile gives its encoders, unless the options say.
    init(path: String, options o: AntOptions) throws {
        let profile = CPUProfile.current
        let threads = o.threads > 0 ? o.threads : profile.encoderThreads * profile.encodeDepth
        model = try AudioModel(path: path, threads: threads, productThreads: max(o.productThreads, o.threads > 0 ? 0 : profile.productThreads),
                               pinBase: o.pinBase, sharing: (o.sharing?.runner as? AudioRunner)?.model)
        dimensions = ["samples": model.network.maxSamples]
    }

    /// The longest waveform, for `audio`.
    func inputWidth(_ name: String) -> Int? { name == "audio" ? model.network.maxSamples : nil }

    let dimensions: [String: Int]

    func pinned<T>(_ body: () throws -> T) rethrows -> T { try model.pinned(body) }

    func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
        let net = model.network
        guard let a = inputs["audio"], a.shape.count == 2, a.shape[0] == 1, let samples = a.float32Values else {
            throw InferenceError.invalidTensor("audio must be float32 [1, samples]")
        }
        for name in outputs where !net.outputs.contains(where: { $0.name == name }) {
            throw InferenceError.invalidTensor("this file has no output \(name)")
        }
        let got: [AudioModel.Output]
        do {
            got = try running.withLock { _ in try samples.withUnsafeBufferPointer { try model.run($0.baseAddress!, count: $0.count) } }
        } catch let failure as AudioModel.Failure {
            throw InferenceError.invalidTensor("audio: \(failure)")
        }
        return outputs.map { name in
            let o = got.first { $0.name == name }!
            return Tensor(float32: o.values, shape: [1, o.frames, o.width])
        }
    }
}
#endif
