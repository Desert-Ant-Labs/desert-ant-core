import DesertAnt
import Testing

@_spi(ClipBindings) @testable import Clips

struct BindingTests {
    @Test func rejectsMissingAndImpossibleCountHeaders() async {
        let model = modelThatFailsToLoad()
        for bytes: [UInt8] in [[], [0, 0, 0], [0, 0, 0, 1]] {
            await #expect(throws: ModelFailure(.invalidInput, "Pass one string per sentence in spoken order.")) {
                try await model.runThrowing(input: FFIReader(bytes), options: FFIReader([]))
            }
        }
    }

    @Test func shortTranscriptsEncodeZeroResultsWithoutLoadingWeights() async throws {
        let model = modelThatFailsToLoad()
        for count in 0..<Pipeline.minSentences {
            let result = try await model.runThrowing(
                input: input(Array(repeating: "Sentence.", count: count)), options: FFIReader([]))
            #expect(result == [0, 0, 0, 0])
        }
    }

    @Test func encodesAClipInBindingFieldOrder() async throws {
        let model = Clips(assets: ModelAssets(tokenizer: syntheticVocab(), selector: Graph(), scorer: Graph()))
        let bytes = try await model.runThrowing(input: input(["One.", "Two.", "Three."]),
                                                options: FFIReader([0, 0, 0, 1]))
        var result = FFIReader(bytes)
        #expect(result.u32() == 1)
        #expect(result.u32() == 3)
        #expect((0..<3).map { _ in result.u32() } == [0, 1, 2])
        #expect(result.string() == "One. Two. Three.")
        #expect(result.f64() == 4)
        #expect(result.f64() == 1)
        #expect(result.f64() == 1.2)
        #expect(result.isAtEnd)
    }

    @Test func mapsClipsFailuresAndLeavesCancellationToTheSharedBinding() {
        let model = modelThatFailsToLoad()
        let cases: [(ClipError, ModelFailure.Kind)] = [
            (.modelNotFound, .invalidModel), (.predictionFailed, .failed), (.unsupported("self-test"), .unsupported),
        ]
        for (error, kind) in cases {
            #expect(model.failure(for: error) == ModelFailure(kind, error.message))
        }
        #expect(model.failure(for: CancellationError()) == nil)
    }

    @Test(arguments: [true, false])
    func cancellationStopsTheNextBatch(cancelDuringSelection: Bool) async throws {
        let selector = Graph(cancelFirstBatch: cancelDuringSelection)
        let scorer = Graph(cancelFirstBatch: !cancelDuringSelection)
        let model = Clips(assets: ModelAssets(tokenizer: syntheticVocab(), selector: selector, scorer: scorer))
        let transcript = (0...Model.batch).map { "Sentence number \($0)." }
        let task = Task {
            try await model.runThrowing(input: input(transcript), options: FFIReader([]))
        }

        await #expect(throws: CancellationError.self) { try await task.value }
        let batchCount = await (cancelDuringSelection ? selector : scorer).calls
        #expect(batchCount == 1)
    }

    @Test func oversizedFixedLimitStillRanksOnlyFeasibleSpans() {
        let transcript = ["One.", "Two.", "Three."]
        let moments = Pipeline.rank(candidates: [[0, 1, 2]], scores: [4], transcript: transcript, limit: .max)
        #expect(moments.map(\.sentenceIDs) == [[0, 1, 2]])
    }

    private func modelThatFailsToLoad() -> Clips {
        Clips(assets: ModelAssets(tokenizer: [], selector: Graph(), scorer: Graph()))
    }

    private func input(_ transcript: [String]) -> FFIReader {
        var writer = FFIWriter()
        writer.u32(transcript.count)
        for sentence in transcript { writer.string(sentence) }
        return FFIReader(writer.bytes)
    }

    private actor Graph: InferenceSession {
        private let cancelFirstBatch: Bool
        private(set) var calls = 0

        init(cancelFirstBatch: Bool = false) {
            self.cancelFirstBatch = cancelFirstBatch
        }

        func run(inputs: [String: Tensor], outputs: [String], deviceId: String?) async throws -> [Tensor] {
            calls += 1
            if cancelFirstBatch && calls == 1 {
                withUnsafeCurrentTask { $0?.cancel() }
            }
            let values = [Float](repeating: 4, count: Model.batch)
            return outputs.map { _ in Tensor(float32: values, shape: [Model.batch]) }
        }
    }
}
