import DesertAnt
import NativeBindings

extension Ear: BoundModel {
    /// Input payload: `f32Array` samples (mono), then `f64 sampleRate`.
    ///
    /// Mono because language identification reads broad spectral shape and a
    /// second channel adds nothing but bytes to marshal. A host with stereo
    /// downmixes before it calls, which it has to do for its own frontend
    /// anyway.
    ///
    /// Options payload: `f64 windows`, how many thirty-second windows to listen
    /// to. An empty payload means the SDK default, which is three.
    ///
    /// Result payload: `u32 count`, then that many `(string language, f64
    /// probability)` pairs most-likely first, then `f64 windows` actually
    /// listened to and `f64 reliable` (1 or 0).
    ///
    /// `isReliable` crosses as a number rather than being recomputed per host,
    /// because the rule behind it is measured, not obvious (see
    /// `Detection.isReliable`).
    ///
    /// Every group is appended, never reordered, so a host built against an
    /// earlier schema keeps reading the prefix it knows.
    public func run(input: FFIReader, options: FFIReader) async -> [UInt8]? {
        try? await runThrowing(input: input, options: options)
    }

    public func runThrowing(input: FFIReader, options: FFIReader) async throws -> [UInt8] {
        var input = input
        var options = options

        let samples = input.f32Array()
        let sampleRate = input.f64()
        guard !samples.isEmpty, sampleRate > 0 else { throw EarError.invalidAudio("no samples, or no sample rate") }

        var windows = Ear.defaultWindows
        if !options.isEmpty {
            let requested = Int(options.f64())
            if requested > 0 { windows = requested }
        }

        let detection = try await identify(samples: samples, sampleRate: sampleRate, windows: windows)

        var w = FFIWriter()
        w.u32(detection.candidates.count)
        for candidate in detection.candidates {
            w.string(candidate.language)
            w.f64(candidate.probability)
        }
        w.f64(Double(detection.windows))
        w.f64(detection.isReliable ? 1 : 0)
        return w.bytes
    }

    public func failure(for error: any Error) -> ModelFailure? {
        switch error as? EarError {
        case .needsNewerSDK(let message)?: ModelFailure(.invalidModel, message)
        case .unsupported(let why)?: ModelFailure(.unsupported, EarError.unsupported(why).message)
        case .invalidAudio(let why)?: ModelFailure(.invalidInput, EarError.invalidAudio(why).message)
        case let error?: ModelFailure(.failed, error.message)
        case nil: nil
        }
    }
}

/// How the generic bindings construct Ear.
public enum EarBinding: ComputeUnitsBinding {
    public static let id = EarModel.id

    public static func make(cacheRoot: String?, directory: String?) -> any BoundModel {
        Ear(directory: directory, cacheRoot: cacheRoot)
    }

    public static func make(cacheRoot: String?, directory: String?, computeUnits: ComputeUnits) -> any BoundModel {
        Ear(directory: directory, cacheRoot: cacheRoot, computeUnits: computeUnits)
    }
}
