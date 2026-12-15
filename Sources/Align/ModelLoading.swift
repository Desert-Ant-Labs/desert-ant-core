import DesertAnt
import JSON

/// The parsed sidecars and one ready session per cascade stage. The entry point
/// for custom deployments; the public Swift API loads assets itself.
@_spi(AlignBindings)
public struct ModelAssets: Sendable {
    let config: RefinerConfig
    let melFilters: [Float]
    let calibrator: CorrectionCalibrator
    let coarse: any InferenceSession
    let fine: any InferenceSession
    let revision: String?
    /// Whether both stages run on the Ant Kernels' file, whose outputs are named by stage.
    let antKernels: Bool

    /// Bindings entry point: build from already-constructed sessions plus the
    /// sidecars, still parsed here so every host gets the same validation.
    @_spi(AlignBindings)
    public init(configJSON: String, melFilters: [UInt8], calibratorBytes: [UInt8],
                coarse: any InferenceSession, fine: any InferenceSession, revision: String? = nil,
                antKernels: Bool = false) throws {
        self.config = try JSONDecoder().decode(RefinerConfig.self, from: configJSON)
        guard melFilters.count % 4 == 0 else { throw CorrectionCalibrator.CalibratorError.invalidFormat }
        var mel = [Float](repeating: 0, count: melFilters.count / 4)
        for i in 0..<mel.count {
            let b = i * 4
            let bits = UInt32(melFilters[b]) | UInt32(melFilters[b + 1]) << 8
                | UInt32(melFilters[b + 2]) << 16 | UInt32(melFilters[b + 3]) << 24
            mel[i] = Float(bitPattern: bits)
        }
        self.melFilters = mel
        guard mel.count == config.n_mels * (config.n_fft / 2 + 1) else { throw CorrectionCalibrator.CalibratorError.invalidFormat }
        self.calibrator = try CorrectionCalibrator(bytes: calibratorBytes)
        self.coarse = coarse
        self.fine = fine
        self.revision = revision
        self.antKernels = antKernels
    }

    /// Build from a resolved model directory: let the core pick Core ML's session for each of the two stages on Apple,
    /// or open one session on the Ant Kernels' file for both stages elsewhere, and read the sidecars. Off Apple there is
    /// no other runtime to stand in: a device outside ``AlignModel/antKernelsTargets``, a missing or unreadable file, or
    /// a failed self-test is ``AlignError/unsupported(_:)``.
    static func align(files: StoredModel, computeUnits: ComputeUnits?, revision: String?) async throws -> ModelAssets {
        #if os(Linux) || os(Android) || os(Windows)
        guard AlignModel.antKernelsTargets.includesCurrent else {
            throw AlignError.unsupported("the Ant Kernels don't run Align on this platform and architecture")
        }
        guard files.exists(AlignModel.antKernels) else {
            throw AlignError.unsupported("\(AlignModel.antKernels) is not in the model directory")
        }
        let session = try await antSession(files: files)
        return try ModelAssets(
            configJSON: try files.readString(AlignModel.config), melFilters: try files.read(AlignModel.melFilters),
            calibratorBytes: try files.read(AlignModel.calibratorFile), coarse: session, fine: session, revision: revision,
            antKernels: true)
        #else
        let platform = ModelPlatform.current
        let configJSON = try files.readString(AlignModel.config)
        let melFilters = try files.read(AlignModel.melFilters)
        let calibratorBytes = try files.read(AlignModel.calibratorFile)
        let sessions = try await files.policySessions(
            [CoreMLGraph(AlignModel.coarseArtifact(for: platform)), CoreMLGraph(AlignModel.fineArtifact(for: platform))],
            policy: AlignModel.runtimePolicy, requested: computeUnits,
            model: AlignModel.id, sdk: AlignModel.sdkInfo)
        return try ModelAssets(
            configJSON: configJSON, melFilters: melFilters, calibratorBytes: calibratorBytes,
            coarse: sessions[0], fine: sessions[1], revision: revision)
        #endif
    }
}

#if os(Linux) || os(Android) || os(Windows)
extension ModelAssets {
    /// One session on the Ant Kernels' file for both stages, with no other runtime to stand in: a file that doesn't
    /// load or isn't over 40 mels and 32 text bytes, or a CPU whose self-test fails, throws ``AlignError/unsupported(_:)``.
    static func antSession(files: StoredModel) async throws -> any InferenceSession {
        let session: any InferenceSession
        do {
            session = try await files.inferenceSession(model: AlignModel.antKernels, sdk: AlignModel.sdkInfo)
        } catch let error as InferenceError {
            throw AlignError.unsupported(error.message)
        } catch {
            throw AlignError.unsupported("\(AlignModel.antKernels) didn't load on the Ant Kernels: \(error)")
        }
        guard session.inputWidth("mel") == 40, session.inputWidth("text_bytes") == 32 else {
            throw AlignError.unsupported("\(AlignModel.antKernels) is not an audiocnn file over 40 mels and 32 text bytes")
        }
        return session
    }
}
#endif

public extension Align {
    /// The published model repository.
    static var modelRepo: String { AlignModel.repo }
    /// The model revision this SDK is built against (pinned; not configurable).
    static var modelRevision: String { AlignModel.revision }
}
