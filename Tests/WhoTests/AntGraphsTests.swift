import DesertAnt
import Foundation
import Testing

@testable import Who

/// The meta's graphs mapped onto the Ant Kernels' sessions, on every platform: the names in order, the voice's image
/// and columns, and which files each platform downloads.
struct AntGraphsTests {
    /// Records what it was asked and answers with each output's name length, so the mapping is visible.
    final class Echo: InferenceSession, @unchecked Sendable {
        var inputs: [String: Tensor] = [:], outputs: [String] = []
        let widths: [String: Int]
        let answer: (([String: Tensor], [String]) -> [Tensor])?
        init(widths: [String: Int] = [:], answer: (([String: Tensor], [String]) -> [Tensor])? = nil) {
            self.widths = widths
            self.answer = answer
        }
        func run(inputs: [String: Tensor], outputs: [String], deviceId: String?) async throws -> [Tensor] {
            self.inputs = inputs
            self.outputs = outputs
            return answer?(inputs, outputs) ?? outputs.map { Tensor(float32: [Float($0.count)], shape: [1]) }
        }
        func inputWidth(_ name: String) -> Int? { widths[name] }
    }

    @Test func theMetasNamesMapInOrder() async throws {
        let inner = Echo()
        let session = try RenamedSession(inner, inputs: ["args_0", "args_1"], as: ["memory", "frames_0"],
                                         outputs: ["output_0", "output_1", "output_2"], as: ["presence", "queries", "masks_0"])
        let x = Tensor(float32: [1], shape: [1]), y = Tensor(float32: [2], shape: [1])
        let out = try await session.run(inputs: ["args_0": x, "args_1": y], outputs: ["output_2", "output_0"], deviceId: nil)
        #expect(inner.inputs["memory"]?.float32Values == [1] && inner.inputs["frames_0"]?.float32Values == [2])
        #expect(inner.outputs == ["masks_0", "presence"])
        #expect(out.map(\.float32Values) == [[7], [8]])
        await #expect(throws: WhoError.self) { _ = try await session.run(inputs: ["mel": x], outputs: [], deviceId: nil) }
        await #expect(throws: WhoError.self) { _ = try await session.run(inputs: [:], outputs: ["output_3"], deviceId: nil) }
        #expect(throws: WhoError.self) {
            try RenamedSession(inner, inputs: ["x", "x"], as: ["memory", "frames_0"], outputs: ["y"], as: ["presence"])
        }
        #expect(throws: WhoError.self) { try RenamedSession(inner, inputs: ["args_0"], as: ["mel"], outputs: ["output_0"], as: ["memory", "frames"]) }
    }

    /// The mel goes in as a one-channel image of pixels, mels down and frames across; the feature map comes out a
    /// column a time, each column channel-major.
    @Test func theVoiceIsAnImageInAndColumnsOut() async throws {
        let (mels, frames, c, h, w) = (4, 16, 3, 2, 2)
        let inner = Echo(widths: ["image": frames]) { _, _ in
            [Tensor(float32: (0..<(c * h * w)).map(Float.init), shape: [1, c, h, w])]
        }
        let voice = VoiceImageSession(inner: inner, input: "args_0", output: "output_0", mels: mels)
        let mel = (0..<(frames * mels)).map { Float($0) / 10 }
        let out = try await voice.run(inputs: ["args_0": Tensor(float32: mel, shape: [1, frames, mels])], outputs: ["output_0"], deviceId: nil)
        let image = try #require(inner.inputs["image"])
        #expect(image.shape == [1, mels, frames, 1])
        let pixels = try #require(image.float32Values)
        for t in [0, 5, 15] {
            for m in 0..<mels { #expect(pixels[m * frames + t] == mel[t * mels + m] * 8 + 128) }
        }
        #expect(out[0].shape == [1, w, c * h])
        // Column x holds every (channel, row) at x: map[k][x] for k = channel * h + row.
        #expect(out[0].float32Values == [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11])
        #expect(voice.inputWidth("args_0") == frames && voice.inputWidth("image") == nil)
    }

    static let meta = """
    {"schema": 2, "model": {"id": "who", "architecture": "eend_m2f", "dim": 32, "queries": 4},
     "audio": {"sample_rate": 16000},
     "frontend": {"frame_samples": 400, "shift_samples": 160, "n_fft": 512, "n_mels": 5, "preemphasis": 0.97, "scale": 32768, "log_floor": 1.2e-7},
     "frames": {"step_s": 0.01, "first_centre_s": 0.005, "downsample": 4},
     "windows": [
      {"seconds": 0.16, "frames": 16, "low": 4, "chunks": [16],
       "encoder": {"compiled": "ant/who.antk", "signature": "encoder_16", "inputs": ["args_0"], "outputs": ["output_0", "output_1"]},
       "queries": {"compiled": "ant/who.antk", "signature": "queries_16", "inputs": ["args_0", "args_1"], "outputs": ["output_0", "output_1", "output_2"]}},
      {"seconds": 0.64, "frames": 64, "low": 16, "chunks": [32, 32],
       "encoder": {"compiled": "ant/who.antk", "signature": "encoder_64", "inputs": ["args_0"], "outputs": ["output_0", "output_1"]},
       "queries": {"compiled": "ant/who.antk", "signature": "queries_64", "inputs": ["args_0", "args_1", "args_2"],
                   "outputs": ["output_0", "output_1", "output_2", "output_3"]}}],
     "decision": {"presence_threshold": 0.5, "mask_threshold": 0.5, "rule": "mask", "pool": 1}}
    """

    /// One diarizer session answers every window's encoder and query graph under the meta's own keys.
    @Test func everyWindowsGraphsShareTheDiarizer() async throws {
        let meta = try JSONDecoder().decode(Model.Meta.self, from: Data(Self.meta.utf8))
        let diarizer = Echo()
        let sessions = try antGraphSessions(meta: meta, diarizer: diarizer, voice: nil)
        #expect(Set(sessions.keys) == ["encoder_16", "queries_16", "encoder_64", "queries_64"])
        let x = Tensor(float32: [0], shape: [1])
        _ = try await sessions["queries_64"]!.run(inputs: ["args_0": x, "args_1": x, "args_2": x],
                                                  outputs: ["output_0", "output_1", "output_2", "output_3"], deviceId: nil)
        #expect(Set(diarizer.inputs.keys) == ["memory", "frames_0", "frames_1"])
        #expect(diarizer.outputs == ["presence", "queries", "masks_0", "masks_1"])
        _ = try await sessions["encoder_16"]!.run(inputs: ["args_0": x], outputs: ["output_1"], deviceId: nil)
        #expect(Set(diarizer.inputs.keys) == ["mel"] && diarizer.outputs == ["frames"])
    }

    /// Linux, Android and Windows, arm64 and x86-64 alike, fetch the two Ant files and the shared sidecars and
    /// never a LiteRT file; the web fetches nothing; Apple keeps Core ML.
    @Test func eachPlatformNamesItsOwnArtifact() {
        let int8 = ModelVariant.int8
        for platform in [ModelPlatform.linux, .android, .windows, .web] {
            #expect(int8.artifact(for: platform) == WhoModel.antKernels)
            #expect(int8.files[platform] == nil)
            #expect(int8.file("voice_3256", for: platform) == WhoModel.antKernelsVoice && int8.file("queries_6000", for: platform) == WhoModel.antKernels)
        }
        #expect(WhoModel.antKernelsTargets.isSuperset(of: [.linuxAndAndroid, .windowsX86_64, .windowsArm64]))
        #expect(!WhoModel.supports(.web))
        #expect(int8.artifact(for: .apple) == "coreml-int8/encoder_6000.mlmodelc")
        #expect(Set(WhoModel.files.keys) == [.apple])
        let ant = int8.runtimeFiles[.antKernels] ?? []
        #expect(ant.prefix(2) == [WhoModel.antKernels, WhoModel.antKernelsVoice])
        #expect(ant.dropFirst(2).allSatisfy { $0.hasPrefix("who_") } && ant.count == 6)
        #expect(ModelVariant.default == .int8)
        #expect(WhoModel.files[.apple] == ant)
        #expect(ModelVariant.fp16.runtimeFiles.isEmpty)
        #expect(ModelVariant.fp16.files.isEmpty)
    }

    @Test func unavailablePrecisionFailsBeforeDownloading() async throws {
        let who = Who(variant: .fp16)
        #expect(!who.isDownloaded())
        do {
            try await who.download()
            Issue.record("loaded unavailable fp16 weights")
        } catch WhoError.invalidModel(let reason) {
            #expect(reason.contains("int8"))
        }
    }

    #if !os(WASI)
    /// The browser entry runs Who on the Ant Kernels (ant-web), with no LiteRT.js reference.
    @Test func theWebUsesAntWebAndNotLiteRT() throws {
        let browser = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("packages/who-node/browser.js")
        let js = try String(contentsOf: browser, encoding: .utf8)
        #expect(js.contains("createAntSdk"))
        #expect(!js.contains("litert"))
    }
    #endif
}
