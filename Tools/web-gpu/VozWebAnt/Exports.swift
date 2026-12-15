#if os(WASI)
import FoundationEssentials
import JavaScriptKit
import CAntKernels
@_spi(VozWeb) import Voz

// WEB PROTOTYPE: VozWeb's exports for the Ant Kernels, in DAL_WASM_SIMD's build only, so the shipping
// VozWeb's exports stay voz-node's ModelCore.

/// The model loadAnt built; VozWeb's transcribe runs it when its own load() has not.
nonisolated(unsafe) public var antVoz: Voz?

// WEB PROTOTYPE: Voz on the Ant Kernels, every stage in this module. The page writes the encoder file
// into this module's memory (antAlloc, then a Uint8Array over the memory at that address), so 330MB is copied once.

/// `bytes` of 64-byte aligned memory in this module, kept for the life of the page; 0 when there is none.
@JS public func antAlloc(bytes: Int) -> Int {
    return Int(bitPattern: ant_alloc(bytes))
}

/// Load from the LiteRT bundle's sidecars and the encoder file the page wrote at `encoder` (antAlloc); `batch` windows
/// go through the encoder together, `lanes` windows through each decode step.
@JS public func loadAnt(meta: JSUint8Array, vocab: JSUint8Array, embedding: JSUint8Array, encoder: Int, encoderBytes: Int, batch: Int, lanes: Int)
    throws(JSException) -> Bool {
    func bytes(_ array: JSUint8Array) -> Data { array.withUnsafeBytes { Data($0) } }
    guard let p = UnsafeMutableRawPointer(bitPattern: encoder) else { throw JSException(message: "no encoder bytes") }
    ant_register_file("encoder.antk", p, encoderBytes)
    do {
        antVoz = try Voz.webAnt(meta: bytes(meta), vocab: bytes(vocab), embedding: bytes(embedding), encoderPath: "encoder.antk", batch: batch, lanes: lanes)
        return true
    } catch {
        throw JSException(message: "\(error)")
    }
}

/// "mel encoder decode windows steps gpu", seconds and counts since load.
@JS public func antTimes() -> String {
    let t = Voz.antWebTimes
    return "\(t.mel) \(t.encoder) \(t.decode) \(t.windows) \(t.steps) \(t.gpu) \(t.cpuWindows)"
}

/// Voz.antEncodeWindow: one window's encoder pass from features to projections in this module's memory, "frames width".
@JS public func antEncodeWindow(feats: Int, n: Int, keys: Int, out: Int) -> String {
    return Voz.antEncodeWindow(feats: feats, n: n, keys: keys, out: out)
}

/// Voz.antWebTrace(): the windows' and decode steps' hashes since the last call.
@JS public func antTrace() -> String {
    return Voz.antWebTrace()
}

/// The first window: "featsAddress n keys outAddress frames", floats in this module's memory ([n][128] features, then
/// [frames][640] projections), for the native check. Empty before the first window.
@JS public func antFirstWindow() -> String {
    guard let d = Voz.antWebFirstWindow else { return "" }
    let f = UnsafeMutablePointer<Float>.allocate(capacity: d.feats.count), o = UnsafeMutablePointer<Float>.allocate(capacity: d.out.count)
    f.initialize(from: d.feats, count: d.feats.count); o.initialize(from: d.out, count: d.out.count)
    return "\(Int(bitPattern: f)) \(d.n) \(d.keys) \(Int(bitPattern: o)) \(d.frames)"
}

/// WEB PROTOTYPE: the loaded encoder's shape for the page's GPU port, as JSON ("" before a load).
@JS public func antGpuPlan() -> String {
    return Voz.antGpuPlan()
}

/// WEB PROTOTYPE: conformer layer `layer`'s tensors for the GPU port (Voz.antGpuLayer), held until antGpuRelease.
@JS public func antGpuLayer(layer: Int) -> String {
    return Voz.antGpuLayer(layer)
}

/// WEB PROTOTYPE: the subsampler's and output projection's tensors for the GPU port (Voz.antGpuSub), held until antGpuRelease.
@JS public func antGpuSub() -> String {
    return Voz.antGpuSub()
}

/// WEB PROTOTYPE: the encoder's deferred repacks now (Voz.antPackNow).
@JS public func antPackNow() {
    Voz.antPackNow()
}

/// WEB PROTOTYPE: the encoder's deferred repacks one matrix at a time (Voz.antPackTransient).
@JS public func antPackTransient(on: Bool) {
    Voz.antPackTransient(on)
}

/// WEB PROTOTYPE: frees what antGpuLayer held.
@JS public func antGpuRelease() {
    Voz.antGpuRelease()
}


/// WEB PROTOTYPE: where a transcription is, for a page finding a stall: the pipeline's last mark and how many.
@JS public func antWhere() -> String { "\(WebWhere.count) \(WebWhere.last)" }
#endif
