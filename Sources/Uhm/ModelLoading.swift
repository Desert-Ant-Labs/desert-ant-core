import DesertAnt

/// A ready inference session for the frame-level detector. The entry point for
/// custom deployments; the public Swift API loads the model itself.
@_spi(UhmBindings)
public struct ModelAssets: Sendable {
    let session: any InferenceSession
    /// Path of the downloaded type-labeler model (Apple-only; `nil` when the
    /// assets were built without a resolved model directory, e.g. from the
    /// bindings, or when the file is absent).
    let labelerModelPath: String?
    /// Which runtime opened the detector, reported on `Result`. Nil when the
    /// session came from the bindings.
    let runtime: ModelRuntime?
    /// The units the app passed, which the type labeler opens on too.

    let units: ComputeUnits

    /// Bindings entry point: build from an already-constructed session (e.g.
    /// the wasm host's `JSInferenceSession`).
    @_spi(UhmBindings)
    public init(session: any InferenceSession) {
        self.session = session
        self.labelerModelPath = nil
        self.runtime = nil
        self.units = .all
    }

    init(session: any InferenceSession, labelerModelPath: String?, runtime: ModelRuntime?, units: ComputeUnits = .all) {
        self.session = session
        self.labelerModelPath = labelerModelPath
        self.runtime = runtime
        self.units = units
    }

    /// A session over an artifact already on disk (a `.mlmodelc` or `.aimodel` on Apple), where `.all`
    /// opens Uhm's own units, the Neural Engine on Apple platforms.
    init(modelPath: String, computeUnits: ComputeUnits = .all) throws {
        self.init(session: try inferenceSession(
            modelPath: modelPath, computeUnits: CoreMLPolicy.units(computeUnits, model: UhmModel.runtimePolicy, id: UhmModel.id),
            sdk: UhmModel.sdkInfo),
            labelerModelPath: nil, runtime: ModelRuntime.inferred(fromPath: modelPath), units: computeUnits)
    }

    /// Build from a resolved model directory: a session over the selected tier's
    /// artifact for `runtime`, plus the type-labeler file when present. Where
    /// ``UhmModel/antKernelsTargets`` include the device, the Ant Kernels' file
    /// is the only runtime: a missing file is ``UhmError/modelMissing(_:)``, and
    /// one that won't load, or a CPU whose self-test fails, is
    /// ``UhmError/unsupported(_:)``.
    static func uhm(files: StoredModel, quality: Uhm.Quality, runtime: ModelRuntime = .platformDefault,
                    computeUnits: ComputeUnits?) async throws -> ModelAssets {
        #if os(Linux) || os(Android) || os(Windows)
        if UhmModel.antKernelsTargets.includesCurrent {
            return try await antKernels(files: files, quality: quality)
        }
        #endif
        return ModelAssets(
            session: try await files.policySession(
                quality.artifact(for: runtime), policy: UhmModel.runtimePolicy,
                requested: computeUnits, model: UhmModel.id, sdk: UhmModel.sdkInfo),
            labelerModelPath: files.exists(UhmModel.labeler) ? files.path(UhmModel.labeler) : nil,
            runtime: runtime, units: computeUnits ?? .all)
    }

    static func antKernels(files: StoredModel, quality: Uhm.Quality) async throws -> ModelAssets {
        let name = quality.antKernels
        guard files.exists(name) else { throw UhmError.modelMissing(name) }
        let session: any InferenceSession
        do {
            session = try await files.inferenceSession(model: name, sdk: UhmModel.sdkInfo)
        } catch let error as InferenceError {
            throw UhmError.unsupported(error.message)
        } catch {
            throw UhmError.unsupported("\(name) didn't load on the Ant Kernels: \(error)")
        }
        guard session.inputWidth("audio") != nil else {
            throw UhmError.unsupported("\(name) is not an audio network")
        }
        return ModelAssets(session: session, labelerModelPath: nil, runtime: .antKernels)
    }
}

public extension Uhm {
    /// The published model repository.
    static var modelRepo: String { UhmModel.repo }
    /// The model revision this SDK is built against (pinned; not configurable).
    static var modelRevision: String { UhmModel.revision }
}
