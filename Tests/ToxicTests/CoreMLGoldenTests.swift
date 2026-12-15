#if canImport(CoreML)
import Testing
import TestSupport
import Toxic
import DesertAnt

/// Toxic's generated Core ML programs against their golden vectors on every compute unit this machine runs.
@Suite(.serialized, .modelBacked)
struct CoreMLGoldenTests {
    @Test func preparedFilesMatchTheirGoldenVectors() async throws {
        let files = try await ModelFixture.preparedFiles(ToxicModel.self)
        let checked = try checkCoreMLGoldens(ToxicModel.coreMLGoldens, in: files)
        #expect(checked == ToxicModel.coreMLGoldens.count)
    }
}

// Reference outputs from v0.2.2 on an M3 Ultra running macOS 27.0.
private extension ToxicModel {
    static let coreMLGoldens: [CoreMLReference] = [
        CoreMLReference(source: "44995c948b675569a27341197a173a5e60c55dd0e9d9925cf9998fcb3a6d16c6", vector: .init(
            file: "coreml-mixed/toxic.mlmodelc", fingerprint: 0xA1BE09F61DE76775,
            seed: 0x544F584943,
            inputs: ["attention_mask": .constant(1.0), "embeddings": .grid(0.125)],
            outputs: [
                "probabilities": .init(count: 11, norm: 1.0060673315849231, sample: [
                    0.24975586, 0.52246094, 0.0137786865, 0.20776367, 0.34179688, 0.34375, 0.18139648, 0.57470703,
                    0.11480713, 0.024093628, 0.14672852,
                ]),
            ])),
    ]
}
#endif
