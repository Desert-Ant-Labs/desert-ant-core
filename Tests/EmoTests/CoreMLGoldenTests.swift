#if canImport(CoreML)
import Testing
import TestSupport
import Emo
import DesertAnt

/// Emo's generated Core ML programs against their golden vectors on every compute unit this machine runs.
@Suite(.serialized, .modelBacked)
struct CoreMLGoldenTests {
    @Test func preparedFilesMatchTheirGoldenVectors() async throws {
        let files = try await ModelFixture.preparedFiles(EmoModel.self)
        let checked = try checkCoreMLGoldens(EmoModel.coreMLGoldens, in: files)
        #expect(checked == EmoModel.coreMLGoldens.count)
    }
}

// Reference outputs from v0.7.0 on an M3 Ultra running macOS 27.0.
private extension EmoModel {
    static let coreMLGoldens: [CoreMLReference] = [
        CoreMLReference(source: "80018fcb9e891c8e00213975550cbef377a5323d7259f5db8dbc15a57cd0666b", vector: .init(
            file: "emo.mlmodelc", fingerprint: 0x55579DE7C961E35D,
            seed: 0x454D4F,
            inputs: ["ngram_buckets": .ints(0, 1000), "ngram_count": .constant(64.0), "ngram_importance": .ints(0, 8), "ngram_signs": .grid(1.0), "sem_ids": .ints(5, 1000), "sem_mask": .constant(1.0)],
            outputs: [
                "probabilities": .init(count: 812, norm: 0.3462227316549472, sample: [
                    1.8894672e-05, 0.022216797, 0.0014410019, 0.0017089844, 2.9802322e-07, 6.830692e-05, 4.172325e-07, 0.0017290115,
                    2.2053719e-06, 0.031433105, 0.015838623, 0.00041270256, 2.7656555e-05, 6.866455e-05, 2.7120113e-05, 5.9604645e-08,
                    0.0, 1.1503696e-05, 3.9339066e-06, 0.0, 3.129244e-05, 0.0011034012, 0.0, 5.0246716e-05,
                    0.006881714, 1.013279e-06, 0.001294136, 0.0009455681, 1.2218952e-05, 1.7881393e-07, 1.1920929e-07, 2.3841858e-07,
                    1.7881393e-06, 0.0013933182, 4.3451786e-05, 5.9604645e-08, 4.7683716e-06, 3.5762787e-07, 0.0005841255, 4.4345856e-05,
                    5.9604645e-08, 0.0038814545, 0.0, 0.01586914, 7.748604e-06, 4.476309e-05, 0.00019776821, 8.940697e-06,
                    0.0, 0.00041341782, 2.9802322e-07, 2.9802322e-06, 1.5318394e-05, 2.9802322e-07, 4.172325e-06, 0.0,
                    6.556511e-07, 0.0012025833, 7.56979e-06, 1.1444092e-05, 2.592802e-05, 8.136034e-05, 1.7881393e-07, 0.0005712509,
                    0.0, 0.0, 0.0, 5.9604645e-08, 2.0861626e-06, 0.0, 1.3828278e-05, 1.66893e-06,
                    1.1920929e-07, 0.00036787987, 2.8371811e-05, 1.2516975e-06, 0.0, 0.0, 0.0, 1.1444092e-05,
                    0.0, 1.1920929e-07, 8.6426735e-06, 1.692772e-05, 0.0, 2.9802322e-07, 0.0, 0.0010080338,
                    1.1920929e-07, 1.8060207e-05, 0.0, 0.0, 0.0, 3.015995e-05, 8.583069e-06, 0.0,
                    5.9604645e-08, 0.0, 0.0, 0.0, 0.0, 0.0, 1.4305115e-06, 2.3245811e-06,
                    1.2516975e-05, 1.3709068e-06, 5.9604645e-08, 7.1525574e-05, 2.9802322e-07, 0.0, 0.0, 0.0,
                    7.1525574e-07, 0.0, 0.0, 0.0, 1.7881393e-07, 1.7881393e-07, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.285046e-06, 0.0,
                ]),
            ],
            tokens: [
                "probabilities": .init(axis: 1, positions: [0],
                            values: [255]),
            ])),
    ]
}
#endif
