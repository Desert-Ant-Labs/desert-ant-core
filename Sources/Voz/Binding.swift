// Voz's side of the cross-language binding: construction, plus the payload
// schemas that are genuinely model-specific (what a run takes, and what a
// result looks like). The generic handle lifecycle and the exported symbols
// live in NativeBindings and VozNative, so this file is only the model's
// adapter.
//
// The Swift SDK's public face is the `Voz` actor, whose init resolves and
// loads the model. A host binding must construct lazily (no work until the
// first run), so the bound object is a thin shell that creates the actor on
// first use rather than the actor itself.

#if !os(WASI) && (canImport(CoreML) || (canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))))
import DesertAnt
import NativeBindings
#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#else
import Foundation
#endif

/// One bound Voz instance: lazy resolve-and-load around the `Voz` actor.
public final class VozBound: BoundModel, @unchecked Sendable {
    private let directory: String?
    private let cacheRoot: String?
    private let computeUnits: ComputeUnits
    /// Created on the first run and reused; the actor serializes transcription. Under `lock`: a memory warning reads it
    /// from the system's thread.
    private var voz: Voz?
    private let lock = PlatformMutex()

    init(cacheRoot: String?, directory: String?, computeUnits: ComputeUnits = .all) {
        self.cacheRoot = cacheRoot
        self.directory = directory
        self.computeUnits = computeUnits
    }

    public func isDownloaded() -> Bool {
        Voz.isDownloaded(directory: directory, cacheRoot: cacheRoot)
    }

    public func download(progress: @Sendable @escaping (Double) -> Void) async throws {
        try await Voz.download(directory: directory, cacheRoot: cacheRoot, computeUnits: computeUnits) {
            progress($0.fraction)
        }
    }

    /// Input payload: `f32Array` samples (mono), then `f64 sampleRate`. Audio
    /// at any rate is accepted and resampled; the model's rate avoids the
    /// conversion. Mono because that is what the recognizer hears; a host with
    /// stereo downmixes before it calls.
    ///
    /// Options payload: empty (all defaults). Reserved: every future group is
    /// appended, never reordered, so a host built against this schema keeps
    /// reading the prefix it knows.
    ///
    /// Result payload: `string text`, then `u32 count` and that many
    /// `(string word, f64 start, f64 end)` in transcript order (seconds from
    /// the start of the audio), then `f64 duration` (seconds transcribed).
    public func run(input: FFIReader, options: FFIReader) async -> [UInt8]? {
        try? await runThrowing(input: input, options: options)
    }

    public func runThrowing(input: FFIReader, options: FFIReader) async throws -> [UInt8] {
        var input = input
        let samples = input.f32Array()
        let sampleRate = input.f64()
        guard !samples.isEmpty else { throw ModelFailure(.invalidInput, "the audio has no samples") }
        guard sampleRate > 0 else { throw ModelFailure(.invalidInput, "the sample rate is \(sampleRate)") }

        let voz = try await instance()
        let result = try await voz.transcribe(samples: samples, sampleRate: sampleRate)
        var w = FFIWriter()
        w.string(result.text)
        w.u32(result.words.count)
        for word in result.words {
            w.string(word.text)
            w.f64(word.start)
            w.f64(word.end)
        }
        w.f64(result.duration)
        return w.bytes
    }

    public func failure(for error: any Error) -> ModelFailure? {
        switch error as? VozError {
        case .invalidModel(let message)?: return ModelFailure(.invalidModel, message)
        case .invalidAudio(let message)?: return ModelFailure(.invalidInput, message)
        case .unsupported?: return ModelFailure(.unsupported, "\(error)")
        default: return nil
        }
    }

    /// Voz releases what it can load again (`Voz.memoryWarning`); nothing before the first run loaded it.
    public func memoryWarning() {
        lock.lock()
        let voz = voz
        lock.unlock()
        guard let voz else { return }
        Task { await voz.memoryWarning() }
    }

    private func instance() async throws -> Voz {
        lock.lock()
        let loaded = voz
        lock.unlock()
        if let loaded { return loaded }
        do {
            let made = try await Voz(directory: directory, cacheRoot: cacheRoot, computeUnits: computeUnits)
            lock.lock()
            voz = made
            lock.unlock()
            return made
        } catch let error as ModelStoreError {
            throw error
        } catch let error as VozError {
            throw error
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            // Past the download, what fails is reading the files: a folder that holds something other than Voz's model.
            throw ModelFailure(.invalidModel, "\(error)")
        }
    }
}

/// How the generic bindings construct Voz.
public enum VozBinding: ComputeUnitsBinding {
    public static let id = VozModel.id

    public static func make(cacheRoot: String?, directory: String?) -> any BoundModel {
        VozBound(cacheRoot: cacheRoot, directory: directory)
    }

    public static func make(cacheRoot: String?, directory: String?, computeUnits: ComputeUnits) -> any BoundModel {
        VozBound(cacheRoot: cacheRoot, directory: directory, computeUnits: computeUnits)
    }
}
#endif
