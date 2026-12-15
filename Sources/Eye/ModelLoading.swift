import DesertAnt
#if os(Android)
import FoundationEssentials  // not Foundation, which pulls in the full ICU payload
#elseif os(Linux) || os(Windows)
import Foundation
#endif

/// The decoded sidecar and one ready session per function. The entry point for
/// custom deployments; the public Swift API loads assets itself.
@_spi(EyeBindings)
public struct ModelAssets: Sendable {
    let sessions: [String: any InferenceSession]
    let meta: Meta
    let faces: FaceRuntime

    /// Bindings entry point: build from already-constructed sessions (one per
    /// function in ``EyeModel``, e.g. the wasm host's), the sidecar bytes, and
    /// Face's detector and, for faceprints, its embedder.
    @_spi(EyeBindings)
    public init(sessions: [String: any InferenceSession], meta: [UInt8], faceDetector: any InferenceSession,
                faceEmbedder: (any InferenceSession)? = nil, antFaces: Bool = false) throws {
        self.sessions = sessions
        self.meta = try Meta(json: meta)
        faces = FaceRuntime(detector: faceDetector, embedder: faceEmbedder, antKernels: antFaces)
    }

    /// Build from resolved files: Eye's (the sidecar, and this platform's session
    /// for each function of the one artifact), then Face's detector and, when
    /// given, its embedder. Every session is licensed as Eye's. Off Apple
    /// platforms the sessions are the Ant Kernels' (``antSessions(files:cacheRoot:)``),
    /// with no other runtime to stand in, and the web throws ``EyeError/unsupported(_:)``.
    /// `cacheRoot` is the platform base the model cache lives under, when the bindings give one.
    static func eye(files: StoredModel, faceDetector: StoredModel, faceEmbedder: StoredModel?,
                    computeUnits: ComputeUnits = .all, cacheRoot: String? = nil) async throws -> ModelAssets {
        #if canImport(CoreML) && !os(WASI)
        // Eye's functions share one compiled program and must agree on compute units.
        let opened = try await files.policySessions(
            EyeModel.functions.map { CoreMLGraph(EyeModel.artifact, function: $0) }, policy: EyeModel.runtimePolicy,
            requested: computeUnits, model: EyeModel.id, sdk: EyeModel.sdkInfo)
        let sessions = Dictionary(uniqueKeysWithValues: zip(EyeModel.functions, opened))
        #elseif os(WASI)
        // Eye's own init refuses before any download; a custom deployment's files are refused here.
        let sessions = try { () throws -> [String: any InferenceSession] in throw EyeError.unsupported(EyeModel.webUnsupported) }()
        #else
        let sessions = try antSessions(files: files, cacheRoot: cacheRoot)
        #endif
        let faces = try await FaceRuntime.load(detector: faceDetector, embedder: faceEmbedder, sdk: EyeModel.sdkInfo,
                                               computeUnits: computeUnits)
        return ModelAssets(sessions: sessions, meta: try Meta(json: try files.read(EyeModel.meta)), faces: faces)
    }

    #if !canImport(CoreML) && !os(WASI)
    /// One Ant Kernels session per function of ``EyeModel/antKernels``, all on one model: the first function's session
    /// builds it, and every other opens with `sharing:` it. The file must be the one ``EyeModel/antKernelsSHA256``
    /// names. A device outside ``EyeModel/antKernelsTargets``, a missing or different file, or one that doesn't load
    /// throws ``EyeError/unsupported(_:)``: no other runtime stands in.
    static func antSessions(files: StoredModel, cacheRoot: String?) throws -> [String: any InferenceSession] {
        let file = EyeModel.antKernels
        #if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows))
        guard EyeModel.antKernelsTargets.includesCurrent else {
            throw EyeError.unsupported("Eye runs only on the Ant Kernels here, and they don't run on this platform and architecture.")
        }
        guard files.exists(file) else {
            throw EyeError.unsupported("\(file) is not in the model's folder, and Eye runs only on the Ant Kernels on this device.")
        }
        try verify(files, file: file, sha256: EyeModel.antKernelsSHA256)
        var sessions: [String: any InferenceSession] = [:]
        var owner: AntSession?
        do {
            for function in EyeModel.functions {
                let session = try AntSession(modelPath: files.path(file),
                                             options: antOptions(function: function, sharing: owner, cacheRoot: cacheRoot))
                if owner == nil { owner = session }
                sessions[function] = licensed(session, sdk: EyeModel.sdkInfo)
            }
        } catch {
            if let newer = antKernelsNeedNewerSDK(error, model: EyeModel.product, file: file, sdk: EyeModel.sdkVersion) {
                throw EyeError.unsupported(newer)
            }
            throw EyeError.unsupported("\(file) did not load (\(error)), and Eye runs only on the Ant Kernels on this device.")
        }
        return sessions
        #else
        throw EyeError.unsupported("Eye runs only on the Ant Kernels here, and this build has none.")
        #endif
    }

    #if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows))
    /// The options of `function`'s session: every function of the file in one place. The first session opens without
    /// `sharing` and owns the model; the others share it. `cacheRoot` is where a model keeps per-device state.
    static func antOptions(function: String, sharing: AntSession?, cacheRoot: String?,
                           policy: RuntimePolicy = EyeModel.antRuntimePolicy) -> AntOptions {
        // Every function shares the first session's model, and with it the GPU that session's selection chose.
        guard sharing == nil else { return AntOptions(sharing: sharing, function: function) }
        return AntOptions(function: function, gpu: antGPU(cacheRoot: cacheRoot, policy: policy))
    }

    /// Selection for Eye's file: `policy` walked for this device's GPU class, its self-test results kept under
    /// `cacheRoot` (beside the model's folder without one).
    static func antGPU(cacheRoot: String?, policy: RuntimePolicy = EyeModel.antRuntimePolicy) -> AntGPUSelection {
        AntGPUSelection(policy: policy, model: EyeModel.id, revision: EyeModel.revision, sdk: EyeModel.sdkVersion,
                        cacheRoot: cacheRoot.map { URL(fileURLWithPath: $0) })
    }
    #endif

    /// Refuses `file` unless its SHA-256 is `sha256`: the bytes this SDK was tested against, whatever the folder holds.
    static func verify(_ files: StoredModel, file: String, sha256: String) throws {
        let found: String
        do {
            found = try files.digest(file).sha256
        } catch {
            throw EyeError.unsupported("\(file) could not be read (\(error)), and Eye runs only on the Ant Kernels on this device.")
        }
        guard found == sha256 else {
            throw EyeError.unsupported("\(file) has SHA-256 \(found), not the \(sha256) this SDK pins, and Eye runs only on the Ant Kernels on this device.")
        }
    }
    #endif

    private init(sessions: [String: any InferenceSession], meta: Meta, faces: FaceRuntime) {
        self.sessions = sessions
        self.meta = meta
        self.faces = faces
    }
}

public extension Eye {
    /// The published model repository.
    static var modelRepo: String { EyeModel.repo }
    /// The model revision this SDK is built against (pinned; not configurable).
    static var modelRevision: String { EyeModel.revision }
}
