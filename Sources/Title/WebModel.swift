#if DAL_WASM_ANT || DAL_ANT_NATIVE
import DesertAnt

/// Title in the browser on the Ant Kernels, over a session the page's file opened.
/// Input: one string. Output: title and description strings, as the Android binding's.
@_spi(TitleBindings)
public final class TitleWebModel: BoundModel {
    private let engine: AntTitle

    public init(session: any InferenceSession, path: String) throws {
        guard let session = unlicensed(session) as? AntSession else { throw InferenceError.sessionUnavailable("Title runs on the Ant Kernels only") }
        engine = try AntTitle(path: path, session: session)
    }

    public func isDownloaded() -> Bool { true }
    public func download(progress: @Sendable @escaping (Double) -> Void) async throws { progress(1) }

    /// Options: empty, or u32 flags. Flag 1 adds what the card came from, for checks against another runtime: the
    /// reply's text, then the prompt's ids and the reply's tokens, each a u32 count and u32 values.
    public func run(input: FFIReader, options: FFIReader) async -> [UInt8]? {
        // Title drives the Ant Kernels' generation itself, past the licensed session's `run`: its runs license here.
        licenseOnRun(TitleModel.sdkInfo, deviceId: InferenceContext.deviceId)
        var input = input, options = options
        let text = input.string()
        let traced = options.remaining >= 4 && options.u32() & 1 != 0
        do {
            let w = try engine.write(text)
            var result = FFIWriter()
            result.string(w.card.title)
            result.string(w.card.description)
            if traced {
                result.string(w.raw)
                for ids in [w.prompt, w.reply] {
                    result.u32(ids.count)
                    for id in ids { result.u32(id) }
                }
            }
            return result.bytes
        } catch {
            Log.log(.error, (error as? InferenceError)?.message ?? String(describing: error), source: "Title")
            return nil
        }
    }
}

/// The bindings' constructor: the browser builds Title only from files the page fetched (TitleWebModel).
@_spi(TitleBindings)
public enum TitleWebBinding: ModelBinding {
    public static let id = TitleModel.id
    public static func make(cacheRoot: String?, directory: String?) -> any BoundModel { Unavailable() }
    final class Unavailable: BoundModel {
        func isDownloaded() -> Bool { false }
        func download(progress: @Sendable @escaping (Double) -> Void) async throws {
            throw ModelFailure(.modelUnavailable, "in the browser, Title loads from files the page fetched")
        }
        func run(input: FFIReader, options: FFIReader) async -> [UInt8]? { nil }
    }
}
#endif
