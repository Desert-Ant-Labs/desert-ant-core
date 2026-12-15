import DesertAnt
#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#else
import Foundation
#endif
import Transcript

/// Why Title can't run.
public enum TitleError: Error, Equatable, Sendable, CustomStringConvertible {
    /// Title's runtime can't run on this device: on Android, Linux and Windows that's the Ant Kernels, whose self-test
    /// failed here, whose file didn't load, or whose matrices this CPU can't run (x86_64 needs AVX2).
    case unsupported(String)

    public var description: String {
        switch self {
        case .unsupported(let m): "Title can't run on this device: \(m)"
        }
    }

    /// How a binding reports `error` to its host: `unsupported` as its own kind, so a Kotlin app gets a typed
    /// exception for a device Title can't run on. Nil for any other error, which the shared mapping reads.
    static func failure(for error: any Error) -> ModelFailure? {
        guard let error = error as? TitleError, case .unsupported = error else { return nil }
        return ModelFailure(.unsupported, error.description)
    }
}

/// A title and a description for a passage of text.
///
/// Not a field on ``Transcript/Clip``: selection and card writing are separate stages on
/// separate silicon, and a `card` property would be permanently nil for consumers that never
/// call this module. Pair them with ``Titles/cards(for:)`` when you want both.
public struct Card: Sendable, Codable, Equatable {
    public let title: String
    public let description: String

    public init(title: String, description: String) {
        self.title = title
        self.description = description
    }

    /// True when the model returned neither a title nor a description. Parsing is
    /// tolerant (see ``Titles/parse(_:)``), so an empty card is the only failure signal a
    /// caller gets, and it should be treated as "no card" rather than as an error.
    public var isEmpty: Bool { title.isEmpty && description.isEmpty }
}

/// Writes titles and descriptions on device.
///
/// **Not clip-specific.** The model was fine-tuned on transcript clips, but the task it learned
/// is general: a transcript clip, a news paragraph, a product description and an internal email
/// all produced accurate, specific cards on the 6-bit Granite. One slip in four (an email
/// "moving the review from Tuesday to Thursday" was described as running "from Tuesday to
/// Thursday"), so treat it as capable on general prose, not infallible on it.
///
/// Loading is expensive and generation is cheap: build one and reuse it. An `actor`, so one
/// card is written at a time.
///
/// `Titles` has a public initializer where Title ships: Apple platforms, Linux, and Windows on
/// x86_64. Android reaches the same engine through its Kotlin library.
public actor Titles {

    /// The SDK's passage wording, mirrored byte for byte by `SDK_PROMPT` in
    /// `ml-title/src/ml_title/prompt.py` for comparison with the training prompt.
    ///
    /// It says "passage" rather than "video clip" because the model is not clip-specific.
    ///
    /// No rules block. Rules shape the teacher's output and therefore the targets; a student
    /// that has learned the mapping does not need them recited, and reciting them costs prompt
    /// tokens on every call. The teacher's prompt lives in `title-training/python/gen_cards.py`.
    static let prompt = """
        Write a factual title (3-8 words) and a 1-2 sentence description for this passage.\
        Be specific enough to identify this passage. No emoji, no hashtags, no hype.\
        Write in the same language as the passage.

        PASSAGE:
        {clip}
        """

    #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS) || os(Linux) || (os(Windows) && arch(x86_64))
    private let engine: AntTitle

    /// - Parameters:
    ///   - directory: a folder holding ``TitleModel/antKernels``, the Ant Kernels' file. Nothing is downloaded here.
    ///     On Apple platforms Metal writes the replies where ``TitleModel/runtimePolicy`` turns it on for this GPU and
    ///     its self-test holds, and the CPU kernels write them everywhere else and for any text the GPU fails on.
    ///   - maxTokens: two short lines. The cap stops a degenerate run decoding forever, which
    ///     is a real failure mode for a small instruct model given unusual input.
    ///   - computeUnits: `.cpuOnly` keeps every GPU off: the CPU kernels write every card. Every other value lets
    ///     the runtime policy put the replies on a GPU that passes its self-test. Title has no NPU path, so
    ///     `.cpuAndNPU` loads as `.all`.
    public init(directory: URL, maxTokens: Int = 96, computeUnits: ComputeUnits = .all) async throws {
        let cpuOnly = computeUnits.withoutNPUPath(model: TitleModel.id) == .cpuOnly
        engine = try AntTitle(path: directory.appendingPathComponent(TitleModel.antKernels).path, maxTokens: maxTokens,
                              policy: cpuOnly ? .defaultOnly : TitleModel.activeRuntimePolicy)
    }

    /// A title and description for any passage of text.
    public func describe(_ text: String) async throws -> Card {
        licenseOnRun(TitleModel.sdkInfo, deviceId: InferenceContext.deviceId)
        return try engine.describe(text)
    }

    /// A card for one clip.
    public func card(for clip: Clip) async throws -> Card {
        try await describe(clip.text)
    }

    /// Cards for many clips, index-aligned with the input.
    ///
    /// Returns a parallel array rather than mutating `Clip`, so `Clips` stays unaware that this
    /// module exists. Zip them if you want pairs.
    ///
    /// Sequential on purpose: each card already uses every core or the whole GPU it is given, and
    /// on a phone overlapping them adds thermal pressure that shows up as throttling partway
    /// through a long video.
    public func cards(for clips: [Clip]) async throws -> [Card] {
        var out: [Card] = []
        out.reserveCapacity(clips.count)
        for clip in clips { out.append(try await card(for: clip)) }
        return out
    }

    #if canImport(Metal) && !DAL_ANT_NATIVE
    /// Stop submitting GPU work: call it before the app enters the background, where iOS refuses
    /// GPU work. Cards written meanwhile run on the CPU kernels. A card the GPU is writing when iOS
    /// refuses its work is written again on the CPU kernels, so the call doesn't fail. Returns without waiting for a
    /// card in progress: that card stops submitting GPU work at its next submission and finishes on the CPU kernels.
    public nonisolated func suspend() async {
        engine.allowGPU(false)
    }

    /// Tests: the engine, to hold a card mid-reply.
    var engineForTests: AntTitle { engine }

    /// Allow GPU work again: later cards run on Metal where it serves.
    public nonisolated func resume() async {
        engine.allowGPU(true)
    }
    #endif
    #endif

    /// Pull TITLE/DESC out of the reply.
    ///
    /// Tolerant by design: a card model that drifts off format should degrade to a usable title
    /// rather than throw, because the clip itself is still good and selection is what ships.
    /// `DESC` and `DESCRIPTION` are both accepted: the training data uses `DESC`, but
    /// base-model habits leak the longer spelling through.
    static func parse(_ raw: String) -> Card {
        var title = "", description = ""
        for line in raw.split(whereSeparator: \.isNewline) {
            let trimmed = trimCardWhitespace(line)
            let upper = trimmed.uppercased()
            if upper.hasPrefix("TITLE:") {
                title = trimCardWhitespace(trimmed.dropFirst(6))
            } else if upper.hasPrefix("DESCRIPTION:") {
                description = trimCardWhitespace(trimmed.dropFirst(12))
            } else if upper.hasPrefix("DESC:") {
                description = trimCardWhitespace(trimmed.dropFirst(5))
            } else if title.isEmpty && !trimmed.isEmpty {
                // No label at all: take the first real line as the title rather than nothing.
                title = trimmed
            }
        }
        return Card(title: title, description: description)
    }

    private static func trimCardWhitespace(_ line: Substring) -> String {
        #if os(Android) || os(WASI)
        // FoundationEssentials has no CharacterSet trimming. Use the scalar
        // categories in CharacterSet.whitespaces without pulling in ICU.
        var scalars = line.unicodeScalars[...]
        func isSpace(_ scalar: Unicode.Scalar) -> Bool {
            scalar == "\t" || scalar.properties.generalCategory == .spaceSeparator
        }
        while let first = scalars.first, isSpace(first) { scalars.removeFirst() }
        while let last = scalars.last, isSpace(last) { scalars.removeLast() }
        return String(scalars)
        #else
        return line.trimmingCharacters(in: .whitespaces)
        #endif
    }
}
