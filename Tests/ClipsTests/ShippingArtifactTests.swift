#if canImport(CoreML) && !os(WASI)
import Foundation
import Testing
import DesertAnt
import Clips

/// Run the reference transcripts through the same on-device build an app uses.
///
///     DAL_CLIP_REAL_MODEL_DIR=<writable folder with ant/clips.antk and clip_tokenizer.bin> \
///     DAL_CLIP_REAL_TRANSCRIPTS=<test_transcripts.json> \
///     mise run test:swift --filter ShippingArtifact
@Suite(.enabled(if: hasReferenceInputs, "set DAL_CLIP_REAL_MODEL_DIR + DAL_CLIP_REAL_TRANSCRIPTS"))
struct ShippingArtifactTests {

    @Test func weightsProduceDecodableClips() async throws {
        let root = try #require(ProcessInfo.processInfo.environment["DAL_CLIP_REAL_MODEL_DIR"])
        let model = Clips(directory: root, computeUnits: .cpuAndNPU)
        try #require(model.isDownloaded(), "Expected \(ClipModel.antKernels) and \(ClipModel.tokenizer) in \(root)")
        var totalClips = 0

        for sample in try referenceTranscripts() {
            let transcript = sample.sentences
            let moments = try await model.clips(in: transcript, limit: nil)

            #expect(!moments.isEmpty,
                    "\(sample.stratum)/\(transcript.count) sentences returned no clips at all")
            totalClips += moments.count

            for moment in moments {
                #expect(!moment.sentenceIDs.isEmpty, "a clip with no sentences is not decodable")
                #expect(moment.sentenceIDs.allSatisfy { transcript.indices.contains($0) },
                        "sentence id outside the caller's transcript: \(moment.sentenceIDs)")
                #expect(moment.sentenceIDs == Array(moment.sentenceIDs.sorted()),
                        "sentence ids must be ascending to slice a transcript with")
                #expect(!moment.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                        "empty clip text decodes to nothing a user can watch")
                #expect(moment.estimatedDurationSec > 0)
                #expect(moment.score.isFinite, "a NaN score would sort arbitrarily")
            }

            // Rank order is part of the API: callers take the first N.
            #expect(moments.map(\.score) == moments.map(\.score).sorted(by: >),
                    "\(sample.stratum): clips must come back best-first")

            // Non-overlapping is the product promise the DP exists to keep.
            let spans = moments.map { ($0.sentenceIDs.first!, $0.sentenceIDs.last!) }
                .sorted { $0.0 < $1.0 }
            for (earlier, later) in zip(spans, spans.dropFirst()) {
                #expect(earlier.1 < later.0,
                        "\(sample.stratum): clips overlap at \(earlier) / \(later)")
            }
        }

        #expect(totalClips > 0)
    }

    private struct Sample: Decodable {
        let stratum: String
        let sentences: [String]
    }

    private func referenceTranscripts() throws -> [Sample] {
        let path = try #require(ProcessInfo.processInfo.environment["DAL_CLIP_REAL_TRANSCRIPTS"])
        return try JSONDecoder().decode([Sample].self,
                                        from: Data(contentsOf: URL(fileURLWithPath: path)))
    }
}

private let hasReferenceInputs: Bool = {
    let env = ProcessInfo.processInfo.environment
    return env["DAL_CLIP_REAL_MODEL_DIR"] != nil && env["DAL_CLIP_REAL_TRANSCRIPTS"] != nil
}()
#endif
