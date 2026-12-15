import DesertAnt
#if os(Linux) || os(Windows)
import Foundation
#endif

/// Ready inference sessions for the enhancement model. A pool (one per worker)
/// lets the chunk loop use multiple cores on native platforms; usually one.
///
/// The entry point for custom deployments; the public Swift API loads the model itself.
@_spi(ClearBindings)
public struct ModelAssets: Sendable {
    let sessions: [any InferenceSession]
    /// Which published variant these sessions run, reported on `Result`. Nil
    /// when the artifact is not a published variant (a custom export, or a
    /// wasm host that compiled the model itself).
    let variant: ModelVariant?
    /// The repo revision the sessions' artifact was resolved from, reported on
    /// `Result`. Nil for a local `modelPath`, explicit assets, or a wasm host
    /// (nothing was downloaded, so no revision applies).
    let revision: String?
    /// Which runtime opened the artifact, reported on `Result`. Nil when only
    /// the host knows (a wasm session).
    let runtime: ModelRuntime?
    /// Chunks per run on a session that takes a batch of any size in the planar layout (the Ant Kernels); nil for the
    /// platform's own layout (Core ML's fixed batch of four on Apple, one interleaved window elsewhere).
    let chunkBatch: Int?

    init(sessions: [any InferenceSession], variant: ModelVariant? = nil, revision: String? = nil,
         runtime: ModelRuntime? = nil, chunkBatch: Int? = nil) {
        self.sessions = sessions
        self.variant = variant
        self.revision = revision
        self.runtime = runtime
        self.chunkBatch = chunkBatch
    }

    /// Bindings entry point: build from an already-constructed session (e.g. the
    /// wasm host's `JSInferenceSession`), whose variant only the host knows.
    @_spi(ClearBindings)
    public init(session: any InferenceSession, variant: ModelVariant? = nil, antKernels: Bool = false) {
        self.init(sessions: [session], variant: variant, runtime: antKernels ? .antKernels : nil,
                  chunkBatch: antKernels ? 4 : nil)
    }

    /// Sessions over an artifact already on disk. The variant is read off the
    /// file name, so a pre-downloaded artifact still identifies itself on
    /// `Result`. An Ant Kernels file opens one session, which spreads a batch
    /// of chunks over the CPU itself.
    init(modelPath: String, revision: String? = nil,
         computeUnits: ComputeUnits = .all, concurrency: Int = 1) throws {
        #if os(Linux) || os(Android) || os(Windows)
        if ModelRuntime.inferred(fromPath: modelPath) == .antKernels {
            let session = try Self.antSession { try inferenceSession(modelPath: modelPath, sdk: ClearModel.sdkInfo) }
            self.init(sessions: [session], variant: ModelVariant.inferred(fromPath: modelPath), revision: revision,
                      runtime: .antKernels, chunkBatch: Self.antChunkBatch)
            return
        }
        throw ClearError.unsupported("Clear runs only its Ant Kernels file (.antk) on this platform, not \(modelPath)")
        #else
        self.init(
            sessions: try (0..<max(1, concurrency)).map { _ in
                try inferenceSession(modelPath: modelPath,
                                     computeUnits: CoreMLPolicy.units(computeUnits, model: ClearModel.runtimePolicy, id: ClearModel.id),
                                     sdk: ClearModel.sdkInfo)
            },
            variant: ModelVariant.inferred(fromPath: modelPath),
            revision: revision,
            runtime: ModelRuntime.inferred(fromPath: modelPath))
        #endif
    }

    /// Build from a resolved model directory: one session per worker over this
    /// platform's artifact. Where ``ModelVariant/antKernelsTargets`` include the
    /// device, that is one session on the Ant Kernels' file, with no other
    /// runtime to stand in: a file that doesn't load there, or a CPU whose
    /// self-test fails, is ``ClearError/unsupported(_:)``.
    static func clear(files: StoredModel, variant: ModelVariant, revision: String? = nil,
                      runtime: ModelRuntime = .platformDefault,
                      computeUnits: ComputeUnits?, concurrency: Int) async throws -> ModelAssets {
        #if os(Linux) || os(Android) || os(Windows)
        if ModelVariant.antKernelsTargets.includesCurrent {
            guard files.exists(variant.antKernels) else { throw ClearError.modelMissing(variant.antKernels) }
            let session = try await Self.antSession {
                try await files.inferenceSession(model: variant.antKernels, sdk: ClearModel.sdkInfo)
            }
            return ModelAssets(sessions: [session], variant: variant, revision: revision, runtime: .antKernels,
                               chunkBatch: Self.antChunkBatch)
        }
        #endif
        let sessions = try await files.policySessions(
            Array(repeating: CoreMLGraph(variant.artifact(for: runtime)), count: max(1, concurrency)),
            policy: ClearModel.runtimePolicy,
            requested: computeUnits, model: ClearModel.id, sdk: ClearModel.sdkInfo)
        return ModelAssets(sessions: sessions, variant: variant, revision: revision, runtime: runtime)
    }

    #if os(Linux) || os(Android) || os(Windows)
    /// Chunks per run on the Ant Kernels: about one per core, so every thread has one. Any size gives the same result.
    static var antChunkBatch: Int {
        #if os(Android)
        return 4
        #else
        return max(1, min(ProcessInfo.processInfo.activeProcessorCount, 16))
        #endif
    }

    /// The session `open` gives, checked to be Clear's network: anything else is ``ClearError/unsupported(_:)``.
    static func antSession(_ open: () async throws -> any InferenceSession) async throws -> any InferenceSession {
        let session: any InferenceSession
        do {
            session = try await open()
        } catch let error as InferenceError {
            throw ClearError.unsupported(error.message)
        } catch {
            throw ClearError.unsupported("the Ant Kernels can't open Clear's file: \(error)")
        }
        return try checked(session)
    }

    static func antSession(_ open: () throws -> any InferenceSession) throws -> any InferenceSession {
        let session: any InferenceSession
        do {
            session = try open()
        } catch let error as InferenceError {
            throw ClearError.unsupported(error.message)
        } catch {
            throw ClearError.unsupported("the Ant Kernels can't open Clear's file: \(error)")
        }
        return try checked(session)
    }

    private static func checked(_ session: any InferenceSession) throws -> any InferenceSession {
        guard session.inputWidth("spec") == ClearDSP.nFreq, session.inputWidth("feat_erb") == ClearDSP.nErb,
              session.inputWidth("feat_spec") == ClearDSP.nDf else {
            throw ClearError.unsupported("the file is not Clear's network: it takes other spectra than \(ClearDSP.nFreq) bins")
        }
        return session
    }
    #endif
}

public extension Clear {
    /// The published model repository.
    static var modelRepo: String { ClearModel.repo }
    /// The model revision this SDK is built against (pinned; not configurable).
    static var modelRevision: String { ClearModel.revision }
}
