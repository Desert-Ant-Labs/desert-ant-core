// What a model has to provide to be reachable from another language.
//
// A model conforms in its own module and exports its entry points from a small
// native target, so its artifacts pull in no unrelated model. NativeBindings owns
// the shared handle, download, and blocking implementation.

import FFIBuffer

/// One loaded model instance, behind the opaque handle the host holds.
public protocol BoundModel: AnyObject {
    /// Whether the model is usable with no network (cached, or files present).
    func isDownloaded() -> Bool

    /// Fetch and verify the model ahead of time, reporting the download
    /// fraction in `0...1`. Hosts that cannot report progress (the C ABI) pass a
    /// closure that ignores it.
    func download(progress: @Sendable @escaping (Double) -> Void) async throws

    /// Run the model.
    ///
    /// Both arguments are this model's own payloads, written by the host in the
    /// field order the model reads, and the result is an `FFIWriter` payload with
    /// no outer length prefix. The modality never reaches the ABI, so a new kind
    /// of input is a new payload schema and host codec, not a new entry point in
    /// every language.
    ///
    /// `options` is separate because an empty payload means "all defaults", a
    /// contract every SDK relies on. Returning `nil` reports failure as a NULL buffer.
    func run(input: FFIReader, options: FFIReader) async -> [UInt8]?

    /// `run`, throwing why it failed instead of returning `nil`, for a host that reports the reason (the Kotlin SDK's
    /// typed exceptions). The default throws `ModelFailure.Kind.failed` for `run`'s `nil`.
    func runThrowing(input: FFIReader, options: FFIReader) async throws -> [UInt8]

    /// The kind of failure `error` is, for an error only this model knows. `nil` leaves it to the shared mapping:
    /// cancellation, and the model store's missing files and versions.
    func failure(for error: any Error) -> ModelFailure?

    /// The system is low on memory (Android's onTrimMemory, through the Kotlin SDK): release what the model can load
    /// again later. Called beside a run, never instead of one. The default releases nothing.
    func memoryWarning()
}

public extension BoundModel {
    func runThrowing(input: FFIReader, options: FFIReader) async throws -> [UInt8] {
        guard let bytes = await run(input: input, options: options) else { throw ModelFailure(.failed, "") }
        return bytes
    }

    func failure(for error: any Error) -> ModelFailure? { nil }

    func memoryWarning() {}
}

/// Why a run or a download failed, as a host reads it: a kind it maps to its own error types, and the message.
public struct ModelFailure: Error, Equatable, Sendable, CustomStringConvertible {
    public enum Kind: UInt32, Sendable {
        case failed = 0
        /// The caller cancelled the run.
        case cancelled = 1
        /// The model folder is missing, or it holds files that aren't this model's.
        case invalidModel = 2
        /// The input can't be run, such as empty audio.
        case invalidInput = 3
        /// The model version the SDK asks for isn't available to download.
        case modelUnavailable = 4
        /// The model couldn't be downloaded: no network, or the server failed.
        case unreachable = 5
        /// The model's runtime can't run on this device, such as a CPU the Ant Kernels' self-test fails on.
        case unsupported = 6
    }

    public let kind: Kind
    public let message: String

    public init(_ kind: Kind, _ message: String) {
        self.kind = kind
        self.message = message
    }

    public var description: String { message }
}


/// A model's binding: how to construct it. The instance methods live on
/// `BoundModel` so the generic ABI never names a concrete model type.
public protocol ModelBinding {
    /// The catalog id, which is how the host asks for this model.
    static var id: String { get }

    /// Lazy construction against the model store: `directory` is an explicit
    /// model home (adopt files there, else download into it), or nil for the
    /// managed layout under `cacheRoot`. No work happens until the first run.
    /// A host that bundles model files passes their folder as `directory`.
    static func make(cacheRoot: String?, directory: String?) -> any BoundModel

    /// Another way to run the model, which the host asks for as `<id>/<variant>`:
    /// Face's `detector` runs and downloads the detector alone, Eye's
    /// `faceprints` adds a faceprint to every face. `nil` for a variant the
    /// model doesn't have.
    static func make(variant: String, cacheRoot: String?, directory: String?) -> (any BoundModel)?
}

public extension ModelBinding {
    static func make(variant: String, cacheRoot: String?, directory: String?) -> (any BoundModel)? { nil }

    /// The instance a host asks for by `id`: the model itself, or one of its variants.
    static func make(id: String?, cacheRoot: String?, directory: String?) -> (any BoundModel)? {
        guard let id else { return nil }
        if id == Self.id { return make(cacheRoot: cacheRoot, directory: directory) }
        guard id.hasPrefix(Self.id + "/") else { return nil }
        return make(variant: String(id.dropFirst(Self.id.count + 1)), cacheRoot: cacheRoot, directory: directory)
    }
}
