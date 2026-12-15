import DesertAnt
#if os(Android) || os(WASI)
// Do not import Foundation on Android or WASI: it pulls in the full ICU payload.
import FoundationEssentials
#else
import Foundation
#endif

/// The sidecar files and the ready inference sessions, one per graph. The entry
/// point for custom deployments; the public Swift API loads assets itself.
@_spi(WhoBindings)
public struct ModelAssets: Sendable {
    /// Contents of `who_meta.json`: the filterbank geometry, every graph's shape and tensor names, the decision rule.
    public let metaJSON: String
    /// Contents of `who_mel_banks.f32`: `[mels, bins]` header then the table.
    public let melBanks: [UInt8]
    /// Contents of `who_voice_banks.f32`, the voice graph's filters in the same format.
    public let voiceBanks: [UInt8]
    /// Contents of `who_embed.f16`, the embedding layer the voices go through.
    public let embedding: [UInt8]
    /// The sessions by graph name (`encoder_<frames>`, `queries_<frames>`, `voice_<frames>`).
    let sessions: [String: any InferenceSession]

    @_spi(WhoBindings)
    public init(metaJSON: String, melBanks: [UInt8], voiceBanks: [UInt8], embedding: [UInt8], sessions: [String: any InferenceSession]) {
        self.metaJSON = metaJSON
        self.melBanks = melBanks
        self.voiceBanks = voiceBanks
        self.embedding = embedding
        self.sessions = sessions
    }

    /// Bindings entry point for the Ant Kernels: build from the diarizer and voice sessions plus the sidecars.
    @_spi(WhoBindings)
    public static func antKernels(metaJSON: String, melBanks: [UInt8], voiceBanks: [UInt8], embedding: [UInt8],
                                  diarizer: any InferenceSession, voice: (any InferenceSession)?) throws -> ModelAssets {
        let meta: Model.Meta
        do { meta = try JSONDecoder().decode(Model.Meta.self, from: Data(metaJSON.utf8)) } catch {
            throw WhoError.invalidModel("\(WhoModel.meta) does not parse: \(error)")
        }
        return ModelAssets(metaJSON: metaJSON, melBanks: melBanks, voiceBanks: voiceBanks, embedding: embedding,
                           sessions: try antGraphSessions(meta: meta, diarizer: diarizer, voice: voice))
    }

    /// Whether this build has a runtime for Who's graphs: Core ML on Apple, Ant Kernels on Linux/Android/Windows
    /// (arm64/x86_64), or WASI.
    static var runtimeIsBuilt: Bool {
        #if canImport(CoreML) || ((os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))) || os(WASI)
        true
        #else
        false
        #endif
    }

    /// Read the sidecars and open a session per graph: one per Core ML program on Apple platforms, the Ant Kernels'
    /// two files on Linux, Android and Windows. Anywhere else, the web included, Who throws
    /// ``WhoError/unsupported(_:)``.
    static func who(files: StoredModel, variant: ModelVariant, computeUnits: ComputeUnits?) async throws -> ModelAssets {
        #if canImport(CoreML)
        let metaJSON = try files.readString(WhoModel.meta)
        let meta = try JSONDecoder().decode(Model.Meta.self, from: Data(metaJSON.utf8))
        let opened = try await files.policySessions(
            ModelVariant.graphs.map { CoreMLGraph(variant.compiled($0)) }, policy: WhoModel.runtimePolicy,
            requested: computeUnits, model: WhoModel.id, sdk: WhoModel.sdkInfo)
        let programs = Dictionary(uniqueKeysWithValues: zip(ModelVariant.graphs, opened))
        func program(_ key: String) throws(WhoError) -> any InferenceSession {
            guard let session = programs[key] else { throw WhoError.invalidModel("no program for \(key)") }
            return session
        }
        var sessions = try diarizerSessions(meta: meta, open: program)
        if let voice = meta.voice {
            let key = Model.key(voice.compiled, voice.signature)
            sessions[key] = try RenamedSession(program(key), inputs: voice.inputs, as: ["mel"],
                                                outputs: voice.outputs, as: ["columns"])
        }
        return ModelAssets(
            metaJSON: metaJSON,
            melBanks: try files.read(WhoModel.melBanks),
            voiceBanks: try files.read(WhoModel.voiceBanks),
            embedding: try files.read(WhoModel.embedding),
            sessions: sessions)
        #elseif os(Linux) || os(Android) || os(Windows)
        guard WhoModel.antKernelsTargets.includesCurrent else {
            throw WhoError.unsupported("the Ant Kernels have no path for this CPU architecture")
        }
        return try await antKernels(files: files)
        #elseif os(WASI)
        throw WhoError.unsupported(WhoModel.webUnsupported)
        #else
        throw WhoError.unsupported("no runtime runs Who on this platform")
        #endif
    }

    #if os(Linux) || os(Android) || os(Windows)
    /// The int8 variant on the Ant Kernels, with nothing to stand in: a file that is missing throws
    /// ``WhoError/modelNotFound``, one too new for this SDK ``WhoError/needsNewerSDK(_:)``, and one that doesn't load,
    /// or a CPU whose self-test fails, ``WhoError/unsupported(_:)``. The store has already refused a pinned file with
    /// other bytes (``WhoModel/sha256``).
    static func antKernels(files: StoredModel) async throws -> ModelAssets {
        let needed = [WhoModel.antKernels, WhoModel.antKernelsVoice]
            + WhoModel.sidecars
        guard needed.allSatisfy(files.exists) else { throw WhoError.modelNotFound }
        let metaJSON = try files.readString(WhoModel.meta)
        let meta: Model.Meta
        do { meta = try JSONDecoder().decode(Model.Meta.self, from: Data(metaJSON.utf8)) } catch {
            throw WhoError.invalidModel("\(WhoModel.meta) does not parse: \(error)")
        }
        func open(_ file: String) async throws -> any InferenceSession {
            do {
                return try await files.inferenceSession(model: file, sdk: WhoModel.sdkInfo)
            } catch {
                if let newer = antKernelsNeedNewerSDK(error, model: WhoModel.product, file: file, sdk: WhoModel.sdkVersion) {
                    throw WhoError.needsNewerSDK(newer)
                }
                if let error = error as? InferenceError { throw WhoError.unsupported(error.message) }
                throw WhoError.unsupported("\(file) didn't load on the Ant Kernels: \(error)")
            }
        }
        let diarizer = try await open(WhoModel.antKernels)
        guard diarizer.inputWidth("mel") == meta.frontend.n_mels else {
            throw WhoError.invalidModel("\(WhoModel.antKernels) is not a diarizer over \(meta.frontend.n_mels) mels")
        }
        let voice = meta.voice == nil ? nil : try await open(WhoModel.antKernelsVoice)
        return ModelAssets(
            metaJSON: metaJSON,
            melBanks: try files.read(WhoModel.melBanks),
            voiceBanks: try files.read(WhoModel.voiceBanks),
            embedding: try files.read(WhoModel.embedding),
            sessions: try antGraphSessions(meta: meta, diarizer: diarizer, voice: voice))
    }
    #endif
}
