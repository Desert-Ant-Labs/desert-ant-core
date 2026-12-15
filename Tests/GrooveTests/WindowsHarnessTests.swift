#if !os(WASI)
import DesertAnt
import Foundation
import Testing
@testable import Inference
@testable import ModelStore
@_spi(GrooveBindings) @testable import Groove

/// The accuracy bar's device side: the validation windows (GROOVE_WINDOWS, a folder with `windows.f16` [n][mels][frames]
/// and `windows.json`) through the model the SDK builds from GROOVE_MODEL_DIR, one window at a time, each window's
/// outputs written to GROOVE_OUT as `events.f32` [n][heads][frames] and `sections.f32` [n][classes][frames], the layout
/// tools/groove_score.py reads. `run.json` beside them records the windows it ran, the runtime that ran and the time per window. Reads one
/// window at a time, so its memory is the model's.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["GROOVE_WINDOWS"] != nil, "set GROOVE_WINDOWS, GROOVE_MODEL_DIR, GROOVE_OUT"))
struct WindowsHarnessTests {
    struct Index: Decodable { let windows: Int; let chunk: Int; let mels: Int }

    @Test func runsEveryValidationWindow() async throws {
        let env = ProcessInfo.processInfo.environment
        let val = URL(fileURLWithPath: try #require(env["GROOVE_WINDOWS"]))
        let out = URL(fileURLWithPath: try #require(env["GROOVE_OUT"]))
        let files = try StoredModel.platformLocal(rootPath: try #require(env["GROOVE_MODEL_DIR"]))
        let index = try JSONDecoder().decode(Index.self, from: Data(contentsOf: val.appendingPathComponent("windows.json")))
        // GROOVE_START and GROOVE_LIMIT run a part of the windows, for a lane too slow to run them in one lock hold.
        let first = env["GROOVE_START"].flatMap(Int.init) ?? 0
        let limit = env["GROOVE_LIMIT"].flatMap(Int.init) ?? index.windows
        let (n, frames, mels) = (max(0, min(limit, index.windows - first)), index.chunk, index.mels)

        let loadStart = ContinuousClock.now
        let model = try Model(assets: try await ModelAssets.groove(files: files, computeUnits: .all))
        let load = ContinuousClock.now - loadStart
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let input = try FileHandle(forReadingFrom: val.appendingPathComponent("windows.f16"))
        FileManager.default.createFile(atPath: out.appendingPathComponent("events.f32").path, contents: nil)
        FileManager.default.createFile(atPath: out.appendingPathComponent("sections.f32").path, contents: nil)
        let events = try FileHandle(forWritingTo: out.appendingPathComponent("events.f32"))
        let sections = try FileHandle(forWritingTo: out.appendingPathComponent("sections.f32"))
        defer { try? input.close(); try? events.close(); try? sections.close() }
        try input.seek(toOffset: UInt64(first * mels * frames * 2))

        let recorder = RunRecorder()
        var times: [Double] = []
        for _ in 0..<n {
            let bytes = try #require(try input.read(upToCount: mels * frames * 2))
            #expect(bytes.count == mels * frames * 2)
            // [mels][frames] f16 -> the window as the SDK builds it, [frames][mels] f32.
            var window = [Float](repeating: 0, count: frames * mels)
            bytes.withUnsafeBytes { raw in
                let h = raw.bindMemory(to: UInt16.self)
                for m in 0..<mels { for f in 0..<frames { window[f * mels + m] = Self.half(UInt16(littleEndian: h[m * frames + f])) } }
            }
            let start = ContinuousClock.now
            let (ev, sec) = try await InferenceContext.$runRecorder.withValue(recorder) { try await model.runWindow(window) }
            times.append((ContinuousClock.now - start) / .milliseconds(1))
            let heads = ev.count / frames, classes = sec.count / frames
            try events.write(contentsOf: Self.bytes(Self.byChannel(ev, frames: frames, channels: heads)))
            try sections.write(contentsOf: Self.bytes(Self.byChannel(sec, frames: frames, channels: classes)))
        }
        let sorted = times.sorted()
        let run: [String: String] = [
            "windows": "\(n)", "first": "\(first)", "placement": recorder.recorded.map { "\($0)" }.joined(separator: "; "),
            "load_ms": "\(load / .milliseconds(1))", "p50_ms": "\(sorted[sorted.count / 2])",
            "p95_ms": "\(sorted[min(sorted.count - 1, sorted.count * 95 / 100)])", "mean_ms": "\(times.reduce(0, +) / Double(n))",
            "peak_rss_kb": Self.peakKB().map { "\($0)" } ?? "unknown", "ant_isa": env["ANT_ISA"] ?? "",
        ]
        try JSONSerialization.data(withJSONObject: run, options: [.prettyPrinted, .sortedKeys]).write(to: out.appendingPathComponent("run.json"))
        print("groove windows", run)
    }

    /// [frames][channels] as [channels][frames].
    static func byChannel(_ v: [Float], frames: Int, channels: Int) -> [Float] {
        var o = [Float](repeating: 0, count: v.count)
        for f in 0..<frames { for c in 0..<channels { o[c * frames + f] = v[f * channels + c] } }
        return o
    }

    static func bytes(_ v: [Float]) -> Data { v.withUnsafeBytes { Data($0) } }

    /// An IEEE half as a Float, without Float16 (which some targets lack).
    static func half(_ h: UInt16) -> Float {
        let s = UInt32(h >> 15) << 31, e = Int((h >> 10) & 0x1F), m = UInt32(h & 0x3FF)
        if e == 0 { return (s != 0 ? -1 : 1) * Float(m) * 0x1p-24 }
        if e == 31 { return Float(bitPattern: s | 0x7F80_0000 | (m << 13)) }
        return Float(bitPattern: s | UInt32(e - 15 + 127) << 23 | (m << 13))
    }

    /// The process's peak resident memory, from /proc on Linux and Android.
    static func peakKB() -> Int? {
        guard let s = try? String(contentsOfFile: "/proc/self/status", encoding: .utf8),
              let line = s.split(separator: "\n").first(where: { $0.hasPrefix("VmHWM:") }) else { return nil }
        return Int(line.split(separator: " ").dropFirst().first ?? "")
    }
}
#endif
