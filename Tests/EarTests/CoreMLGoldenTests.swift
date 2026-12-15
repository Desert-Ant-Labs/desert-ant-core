#if canImport(CoreML)
import Testing
import TestSupport
import Ear
import DesertAnt

/// Ear's generated Core ML programs against their golden vectors on every compute unit this machine runs.
@Suite(.serialized, .modelBacked)
struct CoreMLGoldenTests {
    @Test func preparedFilesMatchTheirGoldenVectors() async throws {
        let files = try await ModelFixture.preparedFiles(EarModel.self)
        let checked = try checkCoreMLGoldens(EarModel.coreMLGoldens, in: files)
        #expect(checked == EarModel.coreMLGoldens.count)
    }
}

// Reference outputs from v0.2.0 on an M3 Ultra running macOS 27.0.
private extension EarModel {
    static let coreMLGoldens: [CoreMLReference] = [
        CoreMLReference(source: "ae8bf7fd096c98735ab168a3a2b33ae434ba14a28da1a263f95b24e5b0786454", vector: .init(
            file: "ear.mlmodelc", fingerprint: 0xAB5229E3F866AFD,
            seed: 0x454152,
            inputs: ["mel": .grid(1.0)],
            outputs: [
                "logits": .init(count: 103, norm: 22.913796373917354, sample: [
                    -2.7128906, -4.5625, -2.4707031, -1.1962891, -3.4960938, -2.2636719, -1.9746094, -2.5273438,
                    0.057891846, -1.3349609, 1.1269531, -1.3789062, -4.8945312, -2.0761719, -0.63720703, -2.9199219,
                    0.2878418, -2.6601562, 1.5205078, -0.40454102, -3.1542969, 0.8378906, -1.7636719, -3.8515625,
                    -2.2558594, -2.953125, -0.4428711, -3.5957031, -1.2207031, -1.2636719, -0.77490234, -3.2988281,
                    -1.4306641, -0.80566406, -1.40625, -3.0078125, -2.7949219, -2.8203125, -1.9492188, -0.46362305,
                    -0.73046875, -1.0380859, -2.1816406, -0.96728516, -3.9609375, -2.7792969, -1.4101562, -0.77197266,
                    -1.9404297, -4.0742188, -3.0878906, -2.8046875, -1.8261719, -1.9355469, -2.34375, -2.8691406,
                    -1.6591797, -2.0664062, -1.9228516, -0.46240234, -3.3183594, -1.4091797, -1.9287109, -3.3125,
                    -1.8632812, -1.5703125, 0.15039062, -1.328125, -3.8867188, -0.52490234, -2.0703125, -3.3632812,
                    -2.6191406, -1.9990234, -2.1035156, -3.0175781, -0.9902344, -1.0039062, -1.9492188, -1.2890625,
                    -1.4179688, -2.78125, 0.73095703, -1.9287109, -0.5683594, -2.171875, -1.3974609, -0.2890625,
                    0.21020508, -3.3125, -1.7734375, -1.6005859, -1.6992188, -2.4453125, -2.6328125, -3.1699219,
                    -1.8652344, -3.1269531, -1.0917969, 0.45703125, -4.8242188, -0.46557617, -1.8623047,
                ]),
            ])),
    ]
}
#endif
