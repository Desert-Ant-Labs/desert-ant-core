// WEB PROTOTYPE: one window through the encoder on this CPU's kernels (ANT_ISA picks a lower set), the
// reference for the wasm and WebGPU outputs.
//
//   AntEncRun <encoder.antk> <window dir>      reads feats.f32 [n][mels] and window.json, writes native-<isa>.f32
//   [frames][width], and compares it with out.f32 (the wasm core's) when that is there.
import AntKernels
import CAntKernels
import Foundation

//   AntEncRun layer <encoder.antk> <window dir> <l> <out dir>
//                                              layer l's input and output (the residual stream after l and l + 1
//                                              layers), its weights as the GPU kernels take them (int8 rows and a scale
//                                              a row, ant_i8_rows) and its float tensors: layer.bin and layer.json.
var args = CommandLine.arguments
if args.count == 6, args[1] == "layer" {
    let dir = URL(fileURLWithPath: args[3]), l = Int(args[4])!, out = URL(fileURLWithPath: args[5])
    try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("window.json"))) as! [String: Int]
    let n = meta["n"]!, keys = meta["keys"]!
    let feats = try Data(contentsOf: dir.appendingPathComponent("feats.f32")).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    let model = try ConformerModel(path: args[2], threads: 1, productThreads: 1)
    let e = model.encoder, W = e.width
    var blob = Data(), index: [[String: Any]] = []
    func put(_ name: String, _ type: String, _ shape: [Int], _ bytes: Data) {
        while blob.count % 16 != 0 { blob.append(0) }
        index.append(["name": name, "type": type, "shape": shape, "offset": blob.count, "bytes": bytes.count])
        blob.append(bytes)
    }
    var frames = 0
    for (name, k) in [("x_in", l), ("x_out", l + 1)] {
        var x = [Float](repeating: 0, count: 2048 * W)
        frames = feats.withUnsafeBufferPointer { f in x.withUnsafeMutableBufferPointer { model.residual(mels: f.baseAddress!, n: n, keys: keys, layers: k, out: $0.baseAddress!) } }
        put(name, "f32", [frames, W], x[0..<(frames * W)].withUnsafeBytes { Data($0) })
    }
    var traced: [(String, [Float])] = []
    feats.withUnsafeBufferPointer { f in model.trace(mels: f.baseAddress!, n: n, keys: keys, layer: l) { traced.append(($0, $1)) } }
    for (name, a) in traced { put("trace." + name, "f32", [frames, a.count / frames], a.withUnsafeBytes { Data($0) }) }
    for (name, m) in model.layerMatrices(l) {
        var w = [Int8](repeating: 0, count: m.rows * m.cols), s = [Float](repeating: 0, count: m.rows)
        w.withUnsafeMutableBufferPointer { wb in s.withUnsafeMutableBufferPointer { m.int8Rows(into: wb.baseAddress!, scales: $0.baseAddress!) } }
        put(name + ".w8", "i8", [m.rows, m.cols], w.withUnsafeBytes { Data($0) })
        put(name + ".s", "f32", [m.rows], s.withUnsafeBytes { Data($0) })
    }
    for (name, a) in model.layerFloats(l) { put(name, "f32", [a.count], a.withUnsafeBytes { Data($0) }) }
    try blob.write(to: out.appendingPathComponent("layer.bin"))
    let dims: [String: Any] = ["layer": l, "frames": frames, "keys": min(keys, frames), "width": W, "heads": e.heads, "ff": e.ff,
                               "kernel": e.kernel, "maxFrames": e.maxFrames, "isa": String(cString: ant_isa_name(ant_cpu_isa())),
                               "tensors": index]
    try JSONSerialization.data(withJSONObject: dims, options: [.prettyPrinted, .sortedKeys]).write(to: out.appendingPathComponent("layer.json"))
    print("layer \(l): \(frames) frames, \(index.count) tensors, \(blob.count) bytes")
    exit(0)
}
guard args.count == 3 else { print("usage: AntEncRun <encoder.antk> <window dir>"); exit(2) }
let dir = URL(fileURLWithPath: args[2])
let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("window.json"))) as! [String: Int]
let n = meta["n"]!, keys = meta["keys"]!
let feats = try Data(contentsOf: dir.appendingPathComponent("feats.f32")).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
let model = try ConformerModel(path: args[1], threads: 1, productThreads: 1)
let width = model.outWidth
var out = [Float](repeating: 0, count: n * width)
let frames = feats.withUnsafeBufferPointer { f in out.withUnsafeMutableBufferPointer { model.encode(mels: f.baseAddress!, n: n, keys: keys, out: $0.baseAddress!) } }
let isa = String(cString: ant_isa_name(ant_cpu_isa()))
out = Array(out[0..<(frames * width)])
try out.withUnsafeBytes { try Data($0).write(to: dir.appendingPathComponent("native-\(isa).f32")) }
if let w = try? Data(contentsOf: dir.appendingPathComponent("out.f32")).withUnsafeBytes({ Array($0.bindMemory(to: Float.self)) }), w.count == out.count {
    var same = 0, maxAbs: Float = 0, dot = 0.0, na = 0.0, nb = 0.0
    for i in 0..<out.count {
        if out[i].bitPattern == w[i].bitPattern { same += 1 }
        maxAbs = max(maxAbs, abs(out[i] - w[i]))
        dot += Double(out[i]) * Double(w[i]); na += Double(out[i] * out[i]); nb += Double(w[i] * w[i])
    }
    print("\(isa): \(frames) frames, \(same) of \(out.count) floats identical, max abs diff \(maxAbs), cosine \(dot / (na * nb).squareRoot())")
} else {
    print("\(isa): \(frames) frames written; no wasm output to compare")
}
