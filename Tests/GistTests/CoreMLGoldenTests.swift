#if canImport(CoreML)
import Testing
import TestSupport
import Gist
import DesertAnt

/// Check Gist on every compute unit available on this machine.
@Suite(.serialized, .modelBacked)
struct CoreMLGoldenTests {
    @Test func preparedFilesMatchTheirGoldenVectors() async throws {
        var checked = 0
        for variant in GistVariant.allCases {
            let files = try await LoadedModel(variant.distribution) { $0 }.value()
            checked += try checkCoreMLGoldens(GistModel.coreMLGoldens.filter { $0.vector.file == variant.coreML }, in: files)
        }
        #expect(checked == GistModel.coreMLGoldens.count)
    }
}

// Reference outputs from v2.2.0 on an M3 Ultra running macOS 27.0.
private extension GistModel {
    static let coreMLGoldens: [CoreMLReference] = [
        CoreMLReference(source: "b51a13a6787950ad44af7b157ad46554d28104cf2cd07e042b6f8e1ef092f4f6", vector: .init(
            file: "gist.mlmodelc", fingerprint: 0x1923B91A087FE1E8,
            seed: 0x47495354,
            inputs: ["features": .grid(0.125)],
            outputs: [
                "topic_probs": .init(count: 36, norm: 0.8019057161919325, sample: [
                    0.44726562, 0.008300781, 0.001964569, 0.24768066, 0.009475708, 0.059661865, 0.14746094, 0.016403198,
                    0.10821533, 0.05810547, 0.013725281, 0.089904785, 0.09265137, 0.0009160042, 0.07098389, 0.006526947,
                    0.040222168, 0.16540527, 0.00793457, 0.18127441, 0.095825195, 0.48120117, 0.08331299, 0.029800415,
                    0.049102783, 0.003894806, 0.048309326, 0.0022144318, 0.033050537, 0.010215759, 0.027801514, 0.019104004,
                    0.005504608, 0.016342163, 0.002084732, 0.03213501,
                ]),
            ])),
        CoreMLReference(source: "619662bf6769277b6f94bea497a0815e409fa4e59a203c6af10963c9b4a36e48", vector: .init(
            file: "en_gist.mlmodelc", fingerprint: 0x1923B91A087FE1E8,
            seed: 0x47495354,
            inputs: ["features": .grid(0.125)],
            outputs: [
                "topic_probs": .init(count: 36, norm: 0.8019057161919325, sample: [
                    0.44726562, 0.008300781, 0.001964569, 0.24768066, 0.009475708, 0.059661865, 0.14746094, 0.016403198,
                    0.10821533, 0.05810547, 0.013725281, 0.089904785, 0.09265137, 0.0009160042, 0.07098389, 0.006526947,
                    0.040222168, 0.16540527, 0.00793457, 0.18127441, 0.095825195, 0.48120117, 0.08331299, 0.029800415,
                    0.049102783, 0.003894806, 0.048309326, 0.0022144318, 0.033050537, 0.010215759, 0.027801514, 0.019104004,
                    0.005504608, 0.016342163, 0.002084732, 0.03213501,
                ]),
            ])),
    ]
}
#endif
