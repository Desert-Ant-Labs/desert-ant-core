#if canImport(CoreML)
import CoreML
import Foundation
import Testing
import TestSupport
import Redact
import DesertAnt

/// Redact's generated Core ML programs against their golden vectors on every compute unit.
/// `DAL_COREML_COMPUTE_UNITS=cpu` checks the CPU alone, which is how an Intel Mac or a CI runner reproduces Redact
/// without a Neural Engine.
@Suite(.serialized, .modelBacked)
struct CoreMLGoldenTests {
    @Test func preparedFilesMatchTheirGoldenVectors() async throws {
        let files = try await ModelFixture.preparedFiles(RedactModel.self)
        let checked = try checkCoreMLGoldens(RedactModel.coreMLGoldens, in: files)
        #expect(checked == RedactModel.coreMLGoldens.count)
    }

    @Test func everyLogitIsFiniteOnEachUnit() async throws {
        let files = try await ModelFixture.preparedFiles(RedactModel.self)
        let golden = try #require(RedactModel.coreMLGoldens.first?.vector)
        for units in coreMLUnitsUnderTest {
            let configuration = MLModelConfiguration()
            configuration.computeUnits = units
            let model = try MLModel(contentsOf: URL(fileURLWithPath: files.path(golden.file)), configuration: configuration)
            let logits = try #require(try golden.run(model)["logits"])
            let finite = logits.allSatisfy { $0.isFinite }
            #expect(finite, "compute units \(units.rawValue)")
        }
    }

    @Test func redactLoadsAndRedactsThroughThePolicy() async throws {
        let files = try await ModelFixture.files(RedactModel.self)
        let result = try await Redact(directory: files.rootPath).redaction(of: "Email Anna at anna@example.hu")
        // Redact once found no names off the Neural Engine.
        #expect(result.redactedText == "Email [GIVEN_NAME_1] at [EMAIL_1]")
    }
}

// Reference outputs from v0.4.2 on an M3 Ultra running macOS 27.0.
private extension RedactModel {
    static let coreMLGoldens: [CoreMLReference] = [
        CoreMLReference(source: "8ddfc24a46cb656ad681313e6accc4433ec330e6b56be743706aaedfd8cb9f34", vector: .init(
            file: "redact.mlmodelc", fingerprint: 0x9091AFAE492D72CF,
            seed: 0x524544414354,
            inputs: ["attention_mask": .constant(1.0), "input_ids": .ints(5, 1000), "position_ids": .positions, "token_type_ids": .constant(0.0)],
            outputs: [
                "logits": .init(count: 22784, norm: 1404.0557062583168, sample: [
                    4.4609375, 10.2890625, 10.5546875, 10.6015625, 10.9765625, 10.9921875, 11.2890625, 10.34375,
                    9.7109375, 9.7890625, 9.859375, 10.1875, 11.6875, 11.0703125, 11.5703125, 11.5703125,
                    11.7890625, 11.6875, 11.1953125, 10.8203125, 11.515625, 10.8046875, 10.90625, 10.8125,
                    11.0234375, 11.390625, 11.03125, 10.5390625, 11.0234375, 11.234375, 8.9296875, 10.2421875,
                    11.03125, 10.8359375, 10.5078125, 10.6328125, 8.7265625, 10.65625, 10.9765625, 9.9375,
                    9.859375, 10.2265625, 9.796875, 10.71875, 10.1484375, 10.015625, 9.625, 9.546875,
                    9.46875, 9.4921875, 8.9140625, 9.0859375, 9.171875, 9.1328125, 8.5625, 9.65625,
                    9.2890625, 10.7890625, 11.1015625, 11.21875, 10.453125, 8.8359375, 9.5625, 10.4453125,
                    10.671875, 10.734375, 9.1953125, 10.90625, 10.84375, 11.0625, 10.78125, 10.046875,
                    8.8046875, 8.9921875, 8.6796875, 9.6328125, 9.7421875, 9.1640625, 9.5625, 9.515625,
                    9.8984375, 10.34375, 10.375, 10.984375, 11.5234375, 11.796875, 11.5859375, 11.8359375,
                    11.234375, 11.5546875, 9.046875, 9.2890625, 9.6015625, 5.3046875, 4.75, 4.6015625,
                    9.421875, 10.5078125, 10.0390625, 9.5234375, 9.25, 10.5859375, 10.734375, 11.28125,
                    11.0078125, 10.4453125, 11.0859375, 10.25, 10.71875, 11.8046875, 11.90625, 11.2890625,
                    10.984375, 9.1171875, 10.34375, 10.90625, 11.0078125, 11.2109375, 11.4921875, 11.375,
                    11.3359375, 10.7734375, 10.9296875, 10.28125, 11.328125, 10.15625, 11.1640625, 10.03125,
                ]),
            ],
            tokens: [
                "logits": .init(axis: 2, positions: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255],
                            values: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            ])),
    ]
}
#endif
