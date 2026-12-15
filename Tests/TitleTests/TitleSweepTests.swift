#if ((os(Linux) || os(Android)) && (arch(arm64) || arch(x86_64))) || (os(Windows) && arch(x86_64)) || ((os(macOS) || os(iOS) || os(tvOS) || os(visionOS)) && arch(arm64))
import AntKernels
import Foundation
import Testing
@testable import Title

/// Title's files (TITLE_SWEEP_FILES, separated as PATH is) on the lane this process runs (ANT_ISA, or the CPU's best):
/// passages from a few words to past the context, each card written to TITLE_SWEEP_DIR/<file>-cut-<lane>.txt and
/// compared with the scalar lane's. DecoderSweepTests sweeps the prompt lengths.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["TITLE_SWEEP_FILES"] != nil))
struct TitleSweepTests {
    static let env = ProcessInfo.processInfo.environment
    // A Windows path has a colon after its drive letter.
    #if os(Windows)
    static let files = (env["TITLE_SWEEP_FILES"] ?? "").split(separator: ";").map(String.init)
    #else
    static let files = (env["TITLE_SWEEP_FILES"] ?? "").split(separator: ":").map(String.init)
    #endif
    static let lane = env["ANT_ISA"] ?? "native"

    /// Passages from a few words to past the context: each prompt is the whole passage while it fits Title's budget and
    /// a cut one after, within the budget, and the card is the scalar lane's.
    @Test(arguments: files) func theContextCutMatchesTheScalarLane(_ path: String) throws {
        let dir = URL(fileURLWithPath: try #require(Self.env["TITLE_SWEEP_DIR"]))
        let name = URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent
        // The CPU kernels on every platform: on Apple the policy would otherwise put Metal first.
        let engine = try AntTitle(path: path, maxTokens: 24, policy: .defaultOnly)
        #expect(engine.context == 2048)
        let tokenizer = try TextDecoder(path: path).tokenizer
        let budget = Titles.promptBudget(maxTokens: 24)
        let words = ["river", "stone", "lamp", "orbit", "harbor", "winter", "copper", "signal"]
        var lines: [String] = []
        for count in [1, 40, 400, 1200, 1700, 1900, 2100, 4000] {
            let passage = (0..<count).map { words[$0 * 5 % words.count] }.joined(separator: " ")
            let prompt = try engine.prompt(for: passage)
            let tokens = tokenizer.encode(prompt).count
            #expect(tokens <= budget, "\(count) words")
            if tokenizer.encode(Titles.androidPrompt(passage)).count <= budget { #expect(prompt == Titles.androidPrompt(passage)) }
            let card = try engine.describe(passage)
            lines.append("\(count) \(tokens) \(card.title)|\(card.description)")
        }
        let out = dir.appendingPathComponent("\(name)-cut-\(Self.lane).txt")
        try (lines.joined(separator: "\n") + "\n").write(to: out, atomically: true, encoding: .utf8)
        if Self.lane != "scalar", let want = try? String(contentsOf: dir.appendingPathComponent("\(name)-cut-scalar.txt"), encoding: .utf8) {
            #expect(lines.joined(separator: "\n") + "\n" == want, "\(name) \(Self.lane)")
        }
    }
}
#endif
