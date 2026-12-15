// WEB PROTOTYPE: the browser's Voz pipeline (Engine+AntWeb.swift: the Swift mel, the encoder and the
// decode step on AntKernels.ConformerModel) on this machine's native kernels, the per-stage reference for the web
// profile. VOZ_ANT_THREADS sets the kernels' pool.
//
//   VozAntRun <model dir: meta.web.json vocab.json embedding.f16 ant/encoder.antk> <16kHz mono wav> [runs]
//   prints, per run: seconds, x real time, and the mel, encoder and decode seconds; then the transcript.
//   VOZ_WORDS=<path>: the last run's words as JSON [[text, start, end]], run-node.mjs's shape.
import AudioIO
import Foundation
import Voz

let args = CommandLine.arguments
guard args.count >= 3 else { print("usage: VozAntRun <model dir> <wav | gate .list> [runs]"); exit(2) }
let dir = URL(fileURLWithPath: args[1]), runs = args.count > 3 ? Int(args[3])! : 1
func read(_ f: String) throws -> Data { try Data(contentsOf: dir.appendingPathComponent(f)) }
let voz = try Voz.webAnt(meta: read("meta.web.json"), vocab: read("vocab.json"), embedding: read("embedding.f16"),
                         encoderPath: dir.appendingPathComponent("ant/encoder.antk").path,
                         batch: Int(ProcessInfo.processInfo.environment["VOZ_ANT_BATCH"] ?? "") ?? 1,
                         lanes: Int(ProcessInfo.processInfo.environment["VOZ_ANT_LANES"] ?? "") ?? 1)
// A gate list (lines "key<TAB>/eval/<path>", gate.html's): every file's transcript, as JSON {key: text} at VOZ_LIST_OUT,
// the paths under VOZ_EVAL_ROOT.
if args[2].hasSuffix(".list") {
    let env = ProcessInfo.processInfo.environment, root = env["VOZ_EVAL_ROOT"]!
    var out: [String: String] = [:]
    for line in try String(contentsOfFile: args[2], encoding: .utf8).split(separator: "\n") {
        let p = line.split(separator: "\t")
        let path = p[1].hasPrefix("/eval/") ? root + "/" + p[1].dropFirst(6) : String(p[1])
        let pcm = try WAV.decode([UInt8](Data(contentsOf: URL(fileURLWithPath: path))))
        precondition(pcm.sampleRate == 16000 && pcm.channels == 1, "16kHz mono only: \(path)")
        out[String(p[0])] = try await voz.transcribe(samples: pcm.samples).text
    }
    try JSONSerialization.data(withJSONObject: out, options: [.sortedKeys]).write(to: URL(fileURLWithPath: env["VOZ_LIST_OUT"]!))
    exit(0)
}
let pcm = try WAV.decode([UInt8](Data(contentsOf: URL(fileURLWithPath: args[2]))))
precondition(pcm.sampleRate == 16000 && pcm.channels == 1, "16kHz mono only")
let seconds = Double(pcm.samples.count) / 16000
var trace = "", text = "", words: [[Any]] = []
for r in 0..<runs {
    _ = Voz.antWebTrace()
    let before = Voz.antWebTimes
    let t0 = Date()
    let result = try await voz.transcribe(samples: pcm.samples)
    let dt = Date().timeIntervalSince(t0), after = Voz.antWebTimes
    print(String(format: "run %d %.2f s %.1fx mel %.3f enc %.3f dec %.3f windows %d steps %d", r, dt, seconds / dt,
                 after.mel - before.mel, after.encoder - before.encoder, after.decode - before.decode,
                 after.windows - before.windows, after.steps - before.steps))
    text = result.text
    trace = Voz.antWebTrace()
    words = result.words.map { [$0.text, $0.start, $0.end] }
}
// The first window's features and projections as FNV-1a hashes of their bits: equal hashes, identical floats.
func fnv(_ a: [Float]) -> String {
    var h: UInt64 = 0xcbf29ce484222325
    for v in a { h = (h ^ UInt64(v.bitPattern)) &* 0x100000001b3 }
    return String(h, radix: 16)
}
if let w = Voz.antWebFirstWindow, let path = ProcessInfo.processInfo.environment["VOZ_FEATS"] {
    try w.feats.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path)) }
}
if let w = Voz.antWebFirstWindow { print("first window: feats \(fnv(w.feats)) out \(fnv(w.out)) n \(w.n) frames \(w.frames)") }
if let path = ProcessInfo.processInfo.environment["VOZ_WORDS"] {
    try JSONSerialization.data(withJSONObject: ["text": text, "words": words, "trace": trace]).write(to: URL(fileURLWithPath: path))
}
if ProcessInfo.processInfo.environment["VOZ_MEL_FROM"] != nil { FileHandle.standardError.write("mel from dumps: \(Voz.antWebMelInjected)\n".data(using: .utf8)!) }
print(text)
