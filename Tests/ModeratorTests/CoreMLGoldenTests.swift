#if canImport(CoreML)
import Testing
import TestSupport
import Moderator
import DesertAnt

/// Moderator's generated Core ML programs against their golden vectors on every compute unit this machine runs.
@Suite(.serialized, .modelBacked)
struct CoreMLGoldenTests {
    @Test func preparedFilesMatchTheirGoldenVectors() async throws {
        let files = try await ModelFixture.preparedFiles(ModeratorModel.self)
        let checked = try checkCoreMLGoldens(ModeratorModel.coreMLGoldens, in: files)
        #expect(checked == ModeratorModel.coreMLGoldens.count)
    }
}

// Reference outputs from v1.3.0 on an M3 Ultra running macOS 27.0.
private extension ModeratorModel {
    static let coreMLGoldens: [CoreMLReference] = [
        CoreMLReference(source: "a29b97a99615ed225ba324fa1e3a5cf02255a69018dfe15e753e4d5c20cef03e", vector: .init(
            file: "moderator.mlmodelc", fingerprint: 0x40E5C18F6FAD2712,
            seed: 0x4D4F44,
            inputs: ["image": .grid(1.0)],
            outputs: [
                "scores": .init(count: 5, norm: 0.3192117913435768, sample: [
                    0.16955566, 0.1665039, 0.045654297, 0.20385742, 0.04220581,
                ]),
            ],
            tokens: [
                "scores": .init(axis: 1, positions: [0],
                            values: [3]),
            ])),
    ]
}
#endif
