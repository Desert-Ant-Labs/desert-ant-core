#if canImport(CoreML)
import Testing
import TestSupport
import Clips
import DesertAnt

/// Clips's generated Core ML programs against their golden vectors on every compute unit this machine runs.
@Suite(.serialized, .modelBacked)
struct CoreMLGoldenTests {
    @Test func preparedFilesMatchTheirGoldenVectors() async throws {
        let files = try await ModelFixture.preparedFiles(ClipModel.self)
        let checked = try checkCoreMLGoldens(ClipModel.coreMLGoldens, in: files)
        #expect(checked == ClipModel.coreMLGoldens.count)
    }
}

// Reference outputs from v0.1.0 on an M3 Ultra running macOS 27.0.
private extension ClipModel {
    static let coreMLGoldens: [CoreMLReference] = [
        CoreMLReference(source: "7ec1bf2277439e8f1c862cd054e7b3927b772198ed9e8013081c33fc20aef995", vector: .init(
            file: "clips.mlmodelc", function: "select", fingerprint: 0xE666E5F78D9B6D83,
            seed: 0x434C495053,
            inputs: ["disc": .grid(0.5), "ids": .ints(5, 1000), "mask": .constant(1.0)],
            outputs: [
                "end_p": .init(count: 16, norm: 1.2074972450532462, sample: [
                    0.26953125, 0.22143555, 0.051330566, 0.43969727, 0.12915039, 0.33642578, 0.048095703, 0.010047913,
                    0.34765625, 0.40307617, 0.06829834, 0.29516602, 0.22705078, 0.6347656, 0.11175537, 0.4074707,
                ]),
                "saliency": .init(count: 16, norm: 0.5386609453336612, sample: [
                    -0.057922363, -0.089416504, -0.19421387, 0.00044250488, -0.14428711, -0.12854004, -0.28173828, -0.08477783,
                    -0.1307373, -0.07366943, -0.13952637, -0.13366699, -0.057800293, 0.08294678, -0.14038086, -0.16552734,
                ]),
                "start_p": .init(count: 16, norm: 1.5363284239294643, sample: [
                    0.39379883, 0.3239746, 0.30444336, 0.37670898, 0.45385742, 0.19750977, 0.13256836, 0.7373047,
                    0.2142334, 0.2409668, 0.45361328, 0.32666016, 0.5205078, 0.37475586, 0.4375, 0.2006836,
                ]),
            ],
            tokens: [
                "end_p": .init(axis: 0, positions: [0],
                            values: [13]),
                "saliency": .init(axis: 0, positions: [0],
                            values: [13]),
                "start_p": .init(axis: 0, positions: [0],
                            values: [7]),
            ])),
        CoreMLReference(source: "7ec1bf2277439e8f1c862cd054e7b3927b772198ed9e8013081c33fc20aef995", vector: .init(
            file: "clips.mlmodelc", function: "score", fingerprint: 0xE666E5F78D9B6D83,
            seed: 0x434C495053,
            inputs: ["ids": .ints(5, 1000), "mask": .constant(1.0)],
            outputs: [
                "score": .init(count: 16, norm: 0.05411484310875945, sample: [
                    0.009429932, 0.0063476562, -0.011657715, -0.024368286, -0.005569458, -0.008132935, -0.0021972656, 0.008514404,
                    0.01020813, 0.019256592, 0.0047302246, -0.013656616, -0.017044067, 0.017974854, 0.012283325, -0.021133423,
                ]),
            ])),
    ]
}
#endif
