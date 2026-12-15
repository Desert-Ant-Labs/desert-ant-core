import DesertAnt

/// The sidecar files plus a ready inference session. The entry point for custom deployments; the public Swift
/// API loads assets itself.
@_spi(ToxicBindings)
public struct ModelAssets: Sendable {
    /// Contents of the platform's `toxic_meta.json`.
    public let metaJSON: String
    /// Contents of `toxic_tokenizer.bin`.
    public let tokenizer: [UInt8]
    /// Contents of `toxic_table.bin`, the rows the graph's embeddings come from; nil for the Ant Kernels' file, which
    /// holds its own table and takes ids.
    public let table: [UInt8]?
    /// The platform's ready-to-run session for the graph.
    let session: any InferenceSession

    /// Bindings entry point: build from an already-constructed session (the wasm host's `JSInferenceSession`)
    /// plus the sidecars.
    @_spi(ToxicBindings)
    public init(metaJSON: String, tokenizer: [UInt8], table: [UInt8]?, session: any InferenceSession) {
        self.metaJSON = metaJSON
        self.tokenizer = tokenizer
        self.table = table
        self.session = session
    }

    /// Build from a resolved model directory: read the sidecars and open this platform's session. On Apple, the Core
    /// ML program on the requested compute units. Elsewhere the Ant Kernels'
    /// file is the only runtime: a device off ``ToxicModel/antKernelsTargets``, a missing file or one that fails to load
    /// throws `ToxicError.unsupported`, and a file that isn't the pinned one throws `ToxicError.invalidModel` before it
    /// opens.
    static func toxic(files: StoredModel, computeUnits: ComputeUnits?) async throws -> ModelAssets {
        #if os(Linux) || os(Android) || os(Windows)
        return try await toxicAnt(files: files, targets: ToxicModel.antKernelsTargets)
        #elseif os(WASI)
        throw ToxicError.unsupported(ToxicModel.unsupportedHere ?? "Toxic doesn't run in the browser in this SDK")
        #else
        return ModelAssets(
            metaJSON: try files.readString(ToxicModel.meta(for: .current)),
            tokenizer: try files.read(ToxicModel.tokenizer),
            table: try files.read(ToxicModel.table),
            // fp32 on a GPU: at fp16, even with fp32 accumulation, an Adreno GPU
            // (Nothing Phone 3, Android 16) scored a golden text's race head 0.54
            // where the reference says 0.28.
            session: try await files.policySession(
                ToxicModel.artifact(for: .current), policy: ToxicModel.runtimePolicy,
                requested: computeUnits, gpuPrecision: .fp32, model: ToxicModel.id, sdk: ToxicModel.sdkInfo))
        #endif
    }

    /// The Ant Kernels' assets where `targets` include this device; `ToxicError.unsupported` elsewhere.
    static func toxicAnt(files: StoredModel, targets: AntKernelsTargets) async throws -> ModelAssets {
        let ant = ToxicModel.antKernels
        guard targets.includesCurrent else {
            throw ToxicError.unsupported("Toxic has no runtime on this device: it runs on the Ant Kernels on Linux and Android (arm64 and x86-64) and on Windows")
        }
        guard files.exists(ant) else {
            throw ToxicError.unsupported("\(ant) is not in the model's folder, and Toxic runs only on the Ant Kernels on this device")
        }
        let session: any InferenceSession
        do {
            session = try await files.inferenceSession(model: ant, sdk: ToxicModel.sdkInfo)
        } catch {
            throw ToxicError.unsupported("\(ant) did not load (\(error)), and Toxic runs only on the Ant Kernels on this device")
        }
        return ModelAssets(metaJSON: try files.readString(ToxicModel.meta(for: .linux)), tokenizer: try files.read(ToxicModel.tokenizer),
                           table: nil, session: session)
    }
}

public extension Toxic {
    /// The published model repository.
    static var modelRepo: String { ToxicModel.repo }
    /// The model revision this SDK is built against (pinned; not configurable).
    static var modelRevision: String { ToxicModel.revision }
}
