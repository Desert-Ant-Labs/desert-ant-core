import DesertAnt
import NativeBindings

extension Moderator: BoundModel {
    /// Input payload: `u32 width`, `u32 height`, `u32 channels` (3 RGB or 4
    /// RGBA), then a length-prefixed blob of `width * height * channels` bytes.
    ///
    /// Options payload: `f64 threshold`, `u32 policy` (0 standard, 1
    /// allowTopless), `u32 quality` (0 fast, 1 balanced, 2 accurate). An empty
    /// payload means the SDK defaults.
    ///
    /// Result payload: `f64 score`, `u32 isNSFW`, then `f64` nipples, genitals,
    /// buttocks, nude, sexAct.
    public func run(input: FFIReader, options: FFIReader) async -> [UInt8]? {
        try? await runThrowing(input: input, options: options)
    }

    public func runThrowing(input: FFIReader, options: FFIReader) async throws -> [UInt8] {
        var input = input
        var options = options
        let width = input.u32(), height = input.u32(), channels = input.u32()
        guard let image = try? ImagePixels(width: width, height: height, channels: channels,
                                           bytes: input.blob()) else { throw ModeratorError.invalidImage }
        let opts = options.isEmpty ? Options() : Options(
            threshold: options.f64(),
            policy: Policy(rawValue: options.u32()) ?? .standard,
            quality: Quality(rawValue: options.u32()) ?? .accurate)
        let result = try await analyze(image, options: opts)

        var w = FFIWriter()
        w.f64(result.score)
        w.u32(result.isNSFW ? 1 : 0)
        let r = result.regions
        for value in [r.nipples, r.genitals, r.buttocks, r.nude, r.sexAct] { w.f64(value) }
        return w.bytes
    }

    public func failure(for error: any Error) -> ModelFailure? {
        switch error as? ModeratorError {
        case .needsNewerSDK(let message)?: ModelFailure(.invalidModel, message)
        case .unsupported(let why)?: ModelFailure(.unsupported, ModeratorError.unsupported(why).message)
        case .invalidImage?: ModelFailure(.invalidInput, ModeratorError.invalidImage.message)
        case let error?: ModelFailure(.failed, error.message)
        case nil: nil
        }
    }
}

/// How the generic bindings construct Moderator.
public enum ModeratorBinding: ComputeUnitsBinding {
    public static let id = ModeratorModel.id

    public static func make(cacheRoot: String?, directory: String?) -> any BoundModel {
        Moderator(directory: directory, cacheRoot: cacheRoot)
    }

    public static func make(cacheRoot: String?, directory: String?, computeUnits: ComputeUnits) -> any BoundModel {
        Moderator(directory: directory, cacheRoot: cacheRoot, computeUnits: computeUnits)
    }
}
