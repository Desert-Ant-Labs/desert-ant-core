import DesertAnt

/// A ready inference session for the classifier. The entry point for custom
/// deployments; the public Swift API loads the model itself.
@_spi(ModeratorBindings)
public struct ModelAssets: Sendable {
    let session: any InferenceSession
    /// Whether the session is the Ant Kernels', whose scores are checked to be finite.
    let antKernels: Bool

    /// Bindings entry point: build from an already-constructed session (e.g.
    /// the wasm host's `JSInferenceSession`).
    @_spi(ModeratorBindings)
    public init(session: any InferenceSession) {
        self.init(session: session, antKernels: false)
    }

    init(session: any InferenceSession, antKernels: Bool) {
        self.session = session
        self.antKernels = antKernels
    }

    /// Build from a resolved model directory: where ``ModeratorModel/antKernelsTargets`` include the device, a session
    /// on the Ant Kernels' file, with no other runtime to stand in (a file that doesn't load, or a CPU whose self-test
    /// fails, throws ``ModeratorError/unsupported(_:)``, and a file too new for this SDK throws
    /// ``ModeratorError/needsNewerSDK(_:)``); elsewhere this platform's session over the artifact. `computeUnits` picks
    /// the Core ML policy on Apple platforms, and the Ant Kernels ignore it.
    static func moderator(files: StoredModel, computeUnits: ComputeUnits = .all) async throws -> ModelAssets {
        let computeUnits = computeUnits.onThisPlatform(model: ModeratorModel.id)
        #if os(Linux) || os(Android) || os(Windows)
        if ModeratorModel.antKernelsTargets.includesCurrent {
            guard files.exists(ModeratorModel.antKernels) else { throw ModeratorError.resourceMissing }
            let session: any InferenceSession
            do {
                session = try await files.inferenceSession(model: ModeratorModel.antKernels, sdk: ModeratorModel.sdkInfo)
            } catch {
                if let newer = antKernelsNeedNewerSDK(error, model: ModeratorModel.product, file: ModeratorModel.antKernels,
                                                      sdk: ModeratorModel.sdkVersion) {
                    throw ModeratorError.needsNewerSDK(newer)
                }
                if let error = error as? InferenceError { throw ModeratorError.unsupported(error.message) }
                throw ModeratorError.unsupported("\(ModeratorModel.antKernels) didn't load on the Ant Kernels: \(error)")
            }
            guard session.inputWidth("image") != nil else {
                throw ModeratorError.unsupported("\(ModeratorModel.antKernels) is not an image network")
            }
            if computeUnits == .cpuAndGPU {
                Log.info("Moderator has no GPU path on this device, so the fastest path, the Ant Kernels on the CPU, runs it.",
                         source: ModeratorModel.id)
            }
            return ModelAssets(session: session, antKernels: true)
        }
        #endif
        return ModelAssets(session: try await files.policySession(
            ModeratorModel.artifact, policy: ModeratorModel.runtimePolicy,
            requested: computeUnits, model: ModeratorModel.id, sdk: ModeratorModel.sdkInfo))
    }
}

public extension Moderator {
    /// The published model repository.
    static var modelRepo: String { ModeratorModel.repo }
    /// The model revision this SDK is built against (pinned; not configurable).
    static var modelRevision: String { ModeratorModel.revision }
}
