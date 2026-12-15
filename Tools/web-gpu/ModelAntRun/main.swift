// WEB PROTOTYPE: Clips and Title on this Mac's Ant Kernels through AntSession, as their web cores run
// them, the reference for the browser's outputs. Prints JSON.
//
//   ModelAntRun clips <clips.antk> <clip_tokenizer.bin> <sentences.json> [runs]
//   ModelAntRun title <title.antk> <text file, or .json [{id, text}]> [runs]
//   ModelAntRun moderator <moderator.antk> <rgb file> <width> <height>: fast, balanced, accurate
import DesertAnt
import Foundation
@_spi(ClipBindings) import Clips
@_spi(TitleBindings) import Title
@_spi(ModeratorBindings) import Moderator

let a = CommandLine.arguments
func json(_ o: Any) { print(String(decoding: try! JSONSerialization.data(withJSONObject: o, options: [.sortedKeys]), as: UTF8.self)) }
let runs = Int(a.count > 5 && a[1] == "clips" ? a[5] : a.count > 4 && a[1] == "title" ? a[4] : "1") ?? 1
switch a[1] {
case "clips":
    // ANT_THREADS=n: the native run on n threads (0: the CPU profile's), for the browser's time beside it.
    let t = Int(ProcessInfo.processInfo.environment["ANT_THREADS"] ?? "1") ?? 1
    let session = try AntSession(modelPath: a[2], options: AntOptions(threads: t, productThreads: t, ownsLanes: true))
    let tokenizer = [UInt8](try Data(contentsOf: URL(fileURLWithPath: a[3])))
    let sentences = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: a[4]))) as! [String]
    let clips = Clips(assets: try ModelAssets(tokenizer: tokenizer, antKernels: session))
    for r in 0..<runs {
        let t0 = Date()
        let out = try await clips.clips(in: sentences, limit: nil)
        let dt = Date().timeIntervalSince(t0)
        json(["run": r, "seconds": dt, "moments": out.map { ["ids": $0.sentenceIDs, "text": $0.text, "score": $0.score, "percentile": $0.percentile,
                                                              "dur": $0.estimatedDurationSec] }])
    }
case "title":
    // THREADS=0 lets the kernels choose, as the SDK does; 1 by default, as the browser's core runs them.
    let threads = Int(ProcessInfo.processInfo.environment["THREADS"] ?? "1") ?? 1
    let session = try AntSession(modelPath: a[2], options: AntOptions(threads: threads, productThreads: threads == 1 ? 1 : 0, ownsLanes: true))
    let model = try TitleWebModel(session: session, path: a[2])
    // A text file, or a JSON array of {id, text} (one line each, with the prompt's ids and the reply's tokens).
    let raw = try String(contentsOfFile: a[3], encoding: .utf8)
    let items: [(String, String)] = a[3].hasSuffix(".json")
        ? (try JSONSerialization.jsonObject(with: Data(raw.utf8)) as! [[String: String]]).map { ($0["id"]!, $0["text"]!) }
        : [("text", raw)]
    var o = FFIWriter(); o.u32(1)
    for r in 0..<runs {
        for (id, text) in items {
            var w = FFIWriter(); w.string(text)
            let t0 = Date()
            guard let bytes = await model.run(input: FFIReader(w.bytes), options: FFIReader(o.bytes)) else { print("{\"error\":\"no card\"}"); exit(1) }
            let seconds = Date().timeIntervalSince(t0)
            var rd = FFIReader(bytes)
            let title = rd.string(), description = rd.string(), reply = rd.string()
            let prompt = (0..<rd.u32()).map { _ in rd.u32() }, tokens = (0..<rd.u32()).map { _ in rd.u32() }
            json(["run": r, "id": id, "seconds": seconds, "title": title, "description": description, "raw": reply,
                  "prompt": prompt, "tokens": tokens])
        }
    }
case "moderator":
    let session = try AntSession(modelPath: a[2], options: AntOptions(threads: 1, productThreads: 1, ownsLanes: true))
    let model = Moderator(assets: ModelAssets(session: session))
    let px = [UInt8](try Data(contentsOf: URL(fileURLWithPath: a[3])))
    for (qi, q) in ["fast", "balanced", "accurate"].enumerated() {
        var w = FFIWriter(); w.u32(Int(a[4])!); w.u32(Int(a[5])!); w.u32(3); w.u32(px.count); w.raw(px)
        var o = FFIWriter(); o.f64(0.5); o.u32(0); o.u32(qi)
        let t0 = Date()
        guard let bytes = await model.run(input: FFIReader(w.bytes), options: FFIReader(o.bytes)) else { print("{\"error\":\"\(q)\"}"); exit(1) }
        var r = FFIReader(bytes)
        json(["quality": q, "ms": Date().timeIntervalSince(t0) * 1000, "score": r.f64(), "nsfw": r.u32(),
              "regions": [r.f64(), r.f64(), r.f64(), r.f64(), r.f64()]])
    }
default: print("ModelAntRun clips|title|moderator ...")
}
