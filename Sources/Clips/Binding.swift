import DesertAnt
import NativeBindings

extension Clips: BoundModel {
    /// Input payload: `u32 count`, then that many length-prefixed UTF-8
    /// sentences, in spoken order.
    ///
    /// Options payload: `u32 limit` (the most moments to return; `0` lets the
    /// model decide from the duration). An empty payload also uses the duration curve for older bindings.
    ///
    /// Result payload: `u32 count`, then per moment a `u32` sentence count
    /// followed by that many `u32` transcript indices, a length-prefixed UTF-8
    /// text, and `f64 score`, `f64 percentile`, `f64 estimatedDurationSec`.
    public func run(input: FFIReader, options: FFIReader) async -> [UInt8]? {
        var header = input
        guard header.u32() > 0 else { return nil }
        return try? await runThrowing(input: input, options: options)
    }

    public func runThrowing(input: FFIReader, options: FFIReader) async throws -> [UInt8] {
        var input = input
        var header = input
        guard header.remaining >= 4, header.u32() <= header.remaining / 4 else {
            throw ModelFailure(.invalidInput, "Pass one string per sentence in spoken order.")
        }
        try Task.checkCancellation()
        let transcript = input.strings()
        if transcript.count < Pipeline.minSentences {
            var w = FFIWriter()
            w.u32(0)
            return w.bytes
        }
        var options = options
        let limit = options.u32()
        let moments = try await clips(in: transcript, limit: limit > 0 ? limit : nil)
        try Task.checkCancellation()
        var w = FFIWriter()
        w.u32(moments.count)
        for moment in moments {
            w.u32(moment.sentenceIDs.count)
            for id in moment.sentenceIDs { w.u32(id) }
            w.string(moment.text)
            w.f64(moment.score)
            w.f64(moment.percentile)
            w.f64(moment.estimatedDurationSec)
        }
        return w.bytes
    }

    public func failure(for error: any Error) -> ModelFailure? {
        guard let error = error as? ClipError else { return nil }
        switch error {
        case .modelNotFound: return ModelFailure(.invalidModel, error.message)
        case .predictionFailed: return ModelFailure(.failed, error.message)
        case .unsupported: return ModelFailure(.unsupported, error.message)
        }
    }
}

/// How the generic bindings construct Clips.
public enum ClipBinding: ComputeUnitsBinding {
    public static let id = ClipModel.id

    public static func make(cacheRoot: String?, directory: String?) -> any BoundModel {
        Clips(directory: directory, cacheRoot: cacheRoot)
    }

    public static func make(cacheRoot: String?, directory: String?, computeUnits: ComputeUnits) -> any BoundModel {
        Clips(directory: directory, cacheRoot: cacheRoot, computeUnits: computeUnits)
    }
}
