#if os(Android)
import Android
import DesertAnt
import NativeBindings

final class TitleAndroidModel: BoundModel {
    private let model: LoadedModel<AntTitle>

    /// The Ant Kernels run Title on the CPU whatever `computeUnits` asks for: a GPU or NPU preference logs that it has
    /// no path here and loads as `.all`.
    init(cacheRoot: String?, directory: String?, computeUnits: ComputeUnits = .all) {
        if computeUnits.withoutNPUPath(model: TitleModel.id) == .cpuAndGPU {
            Log.info("Title has no GPU path on this device, so the CPU runs it.", source: TitleModel.id)
        }
        model = LoadedModel(TitleModel.distribution, directory: directory, cacheRoot: cacheRoot) { files, _ in
            try AntTitle(path: files.path(TitleModel.antKernels))
        }
    }

    func isDownloaded() -> Bool { model.isDownloaded() }

    func download(progress: @Sendable @escaping (Double) -> Void) async throws {
        do {
            try await model.download(progress: progress)
        } catch {
            Self.log(error)
            throw error
        }
    }

    // Input: one string. Output: title and description strings.
    func run(input: FFIReader, options: FFIReader) async -> [UInt8]? {
        try? await runThrowing(input: input, options: options)
    }

    func runThrowing(input: FFIReader, options: FFIReader) async throws -> [UInt8] {
        var input = input
        let text = input.string()
        do {
            let card = try await model.value().describe(text)
            var result = FFIWriter()
            result.string(card.title)
            result.string(card.description)
            return result.bytes
        } catch {
            Self.log(error)
            throw error
        }
    }

    /// `TitleError.unsupported` reaches Kotlin as its own kind, so an app can tell a device Title can't run on from a
    /// failed run.
    func failure(for error: any Error) -> ModelFailure? { TitleError.failure(for: error) }

    private static func log(_ error: any Error) {
        Log.log(.error, (error as? InferenceError)?.message ?? String(describing: error), source: "Title")
    }
}

enum TitleBinding: ComputeUnitsBinding {
    static let id = TitleModel.id

    static func make(cacheRoot: String?, directory: String?) -> any BoundModel {
        TitleAndroidModel(cacheRoot: cacheRoot, directory: directory)
    }

    static func make(cacheRoot: String?, directory: String?, computeUnits: ComputeUnits) -> any BoundModel {
        TitleAndroidModel(cacheRoot: cacheRoot, directory: directory, computeUnits: computeUnits)
    }
}
#endif
