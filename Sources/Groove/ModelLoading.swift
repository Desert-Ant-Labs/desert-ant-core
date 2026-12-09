import DesertAnt

/// The sidecar files and a ready inference session. The entry point for custom
/// deployments; the public Swift API loads assets itself.
@_spi(GrooveBindings)
public struct ModelAssets: Sendable {
    /// Contents of `groove_meta.json`: frontend geometry, windows, tensor
    /// names and post-processing settings.
    public let metaJSON: String
    /// Contents of `mel_filters.f32`: `[mels, bins]` header then the table.
    public let melFilters: [UInt8]
    /// The platform's ready-to-run session for the model artifact.
    let session: any InferenceSession

    /// Bindings entry point: build from an already-constructed session (e.g. the
    /// wasm host's `JSInferenceSession`) plus the sidecars.
    @_spi(GrooveBindings)
    public init(metaJSON: String, melFilters: [UInt8], session: any InferenceSession) {
        self.metaJSON = metaJSON
        self.melFilters = melFilters
        self.session = session
    }

    /// Build from a resolved model directory: read the sidecars and let the core
    /// pick this platform's session for the artifact.
    static func groove(files: StoredModel, computeUnits: ComputeUnits) async throws -> ModelAssets {
        ModelAssets(
            metaJSON: try files.readString(GrooveModel.meta),
            melFilters: try files.read(GrooveModel.melFilters),
            session: try await files.inferenceSession(
                model: GrooveModel.artifact(for: .current), computeUnits: computeUnits, sdk: GrooveModel.sdkInfo))
    }
}
