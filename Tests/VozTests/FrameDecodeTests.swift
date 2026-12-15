import Foundation
import Testing
@testable import Voz

struct FrameDecodeTests {
    @Test(arguments: [1, 8])
    func limitsZeroDurationEmissionsAtEachFrame(width: Int) throws {
        let geometry = """
        {"sample_rate":16000,"hop_length":160,"n_samples":240000,"n_rows":12,"n_mels":2,
         "n_fft":160,"preemph":0.97,"n_padded_samples":240480,"valid_frames":11,
         "enc_frames":8,"joint_hidden":1,"pred_hidden":1,"pred_layers":1,
         "vocab_size":2,"blank_idx":2,"durations":[0,1],"decode_width":\(width)}
        """
        let assets = try Assets(meta: Data(geometry.utf8), vocab: JSONEncoder().encode(["a", "b"]),
                                embeddingBytes: Data(repeating: 0, count: 6))
        let buffers = try PipelineBuffers(configuration: assets.configuration, lanes: 1)
        let decoder = LaneDecode(lanes: 1, buffers: buffers, assets: assets)
        let frames: [Element] = [0, 1, 2, 3, 4, 5, 6, 7]
        try frames.withUnsafeBufferPointer { source in
            decoder.admit(0, id: 0, projections: source.baseAddress!, valid: 4, booster: nil)
            for _ in 0..<13 {
                let windows = try decoder.stepSync { _ in
                    let logits = buffers.logitsOut
                    logits.ptr.update(repeating: 0, count: logits.count)
                    for column in 0..<width {
                        let moves = buffers.encStep.ptr[column] < 3
                        logits.ptr[(moves ? 0 : 1) * width + column] = 1
                        logits.ptr[(moves ? 4 : 3) * width + column] = 1
                    }
                }
                if let result = windows.first {
                    #expect(result.tokens == [0, 0, 0] + Array(repeating: 1, count: 10))
                    #expect(result.frames == [0, 1, 2] + Array(repeating: 3, count: 10))
                    return
                }
            }
            Issue.record("The decoder stayed on the last frame after ten pieces")
        }
    }
}
