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
    /// Whether the session runs ``GrooveModel/antKernels``, which takes the
    /// window as an image (mels as rows) and gives each output channel by row.
    let antKernels: Bool

    /// Bindings entry point: build from an already-constructed session plus the sidecars.
    @_spi(GrooveBindings)
    public init(metaJSON: String, melFilters: [UInt8], session: any InferenceSession, antKernels: Bool = false) {
        self.metaJSON = metaJSON
        self.melFilters = melFilters
        self.session = session
        self.antKernels = antKernels
    }

    /// Build from a resolved model directory: read the sidecars, then where
    /// ``GrooveModel/antKernelsTargets`` include the device a session on the Ant
    /// Kernels' file, with no other runtime to stand in (a file that doesn't
    /// load, or a CPU whose self-test fails, throws
    /// ``GrooveError/unsupported(_:)``, and a file too new for this SDK throws
    /// ``GrooveError/needsNewerSDK(_:)``); elsewhere the core picks this
    /// platform's session for the artifact.
    static func groove(files: StoredModel, computeUnits: ComputeUnits) async throws -> ModelAssets {
        let meta = try files.readString(GrooveModel.meta), filters = try files.read(GrooveModel.melFilters)
        #if os(Linux) || os(Android) || os(Windows)
        if GrooveModel.antKernelsTargets.includesCurrent {
            guard files.exists(GrooveModel.antKernels) else { throw GrooveError.modelNotFound }
            let session: any InferenceSession
            do {
                session = try await files.inferenceSession(model: GrooveModel.antKernels, sdk: GrooveModel.sdkInfo)
            } catch {
                if let newer = antKernelsNeedNewerSDK(error, model: GrooveModel.product, file: GrooveModel.antKernels,
                                                      sdk: GrooveModel.sdkVersion) {
                    throw GrooveError.needsNewerSDK(newer)
                }
                if let error = error as? InferenceError { throw GrooveError.unsupported(error.message) }
                throw GrooveError.unsupported("\(GrooveModel.antKernels) didn't load on the Ant Kernels: \(error)")
            }
            guard session.inputWidth("image") != nil else {
                throw GrooveError.unsupported("\(GrooveModel.antKernels) is not an image network")
            }
            if computeUnits == .cpuAndGPU {
                Log.info("Groove has no GPU path on this device, so the fastest path, the Ant Kernels on the CPU, runs it.",
                         source: GrooveModel.id)
            }
            return ModelAssets(metaJSON: meta, melFilters: filters, session: session, antKernels: true)
        }
        #endif
        return ModelAssets(
            metaJSON: meta, melFilters: filters,
            session: try await files.inferenceSession(
                model: GrooveModel.artifact(for: .current), computeUnits: computeUnits, sdk: GrooveModel.sdkInfo),
            antKernels: false)
    }
}
