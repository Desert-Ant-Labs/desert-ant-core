// WEB PROTOTYPE: Voz on the Ant Kernels in the browser core. Every stage runs in this module: the mel
// frontend as the Ant Kernels' C (mel.c; the Swift port with mel: "swift"), then the encoder and the decode step on
// AntKernels.ConformerModel, the file the page fetched and registered (ant_register_file). Built only with DAL_WASM_SIMD (Package.swift).
#if (DAL_WASM_ANT || DAL_ANT_NATIVE) && canImport(AntKernels)
#if os(WASI)
import FoundationEssentials
import WASILibc
import JavaScriptKit
#else
import Foundation
#endif
import AntKernels
import CAntKernels
import DesertAnt

/// Voz's featurizer (ReferenceMel in Engine+AntGPU.swift states it) over the pipeline's staged rows: preemphasis 0.97,
/// 512-sample frames every hop under a symmetric Hann of 400 centered in 512, the power spectrum, 128 Slaney bins up to
/// 8kHz times 4096 plus a guard of 2^-12, the log, then each bin normalized over the window's valid frames (mean, and
/// the n - 1 standard deviation plus 1e-5).
final class AntWebMel {
    let mels = 128, bins = 257, n = 512
    // Raw buffers, not arrays: a class's array properties cost an exclusivity check and a uniqueness check on every
    // access in these loops, most of the frontend's time in the browser. Each filter keeps only its nonzero bins
    // [lo, hi): the zeros it skips add +0 to a sum of non-negative terms, so the sums are the dense loop's to the bit.
    let filters: UnsafeMutablePointer<Float>, lo: [Int], hi: [Int]
    let window: UnsafeMutablePointer<Float>, cosT: UnsafeMutablePointer<Float>, sinT: UnsafeMutablePointer<Float>
    let rev: UnsafeMutablePointer<Int>
    let re: UnsafeMutablePointer<Float>, im: UnsafeMutablePointer<Float>, power: UnsafeMutablePointer<Float>
    var signal: UnsafeMutablePointer<Float>? = nil, logMel: UnsafeMutablePointer<Float>? = nil, total = -1

    init() {
        window = .allocate(capacity: 512); window.initialize(repeating: 0, count: 512)
        for k in 0..<400 { window[56 + k] = Float(0.5 - 0.5 * cos(2 * Double.pi * Double(k) / 399)) }
        let fb = AntWebMel.filterbank().map(Float.init)
        filters = .allocate(capacity: fb.count); filters.initialize(from: fb, count: fb.count)
        var lo = [Int](), hi = [Int]()
        for m in 0..<128 {
            var a = 0, b = 257
            while a < 257, fb[m * 257 + a] == 0 { a += 1 }
            while b > a, fb[m * 257 + b - 1] == 0 { b -= 1 }
            lo.append(a); hi.append(b)
        }
        self.lo = lo; self.hi = hi
        cosT = .allocate(capacity: 256); sinT = .allocate(capacity: 256)
        for j in 0..<256 { cosT[j] = Float(cos(-2 * Double.pi * Double(j) / 512)); sinT[j] = Float(sin(-2 * Double.pi * Double(j) / 512)) }
        rev = .allocate(capacity: 512)
        for i in 0..<512 { var r = 0, x = i; for _ in 0..<9 { r = (r << 1) | (x & 1); x >>= 1 }; rev[i] = r }
        re = .allocate(capacity: 512); im = .allocate(capacity: 512); power = .allocate(capacity: 257)
    }

    deinit {
        for p in [filters, window, cosT, sinT, re, im, power] { p.deallocate() }
        rev.deallocate(); signal?.deallocate(); logMel?.deallocate()
    }

    /// The Slaney mel filterbank [128][257] up to 8kHz, area-normalized, times 4096.
    static func filterbank() -> [Double] {
        func hz2mel(_ f: Double) -> Double { f >= 1000 ? 15 + log(f / 1000) / (log(6.4) / 27) : f / (200.0 / 3) }
        func mel2hz(_ m: Double) -> Double { m >= 15 ? 1000 * exp(log(6.4) / 27 * (m - 15)) : m * 200.0 / 3 }
        let m0 = hz2mel(0), m1 = hz2mel(8000)
        let edge = (0..<130).map { mel2hz(m0 + (m1 - m0) * Double($0) / 129) }
        var fb = [Double](repeating: 0, count: 128 * 257)
        for m in 0..<128 {
            let norm = 2 / (edge[m + 2] - edge[m])
            for k in 0..<257 {
                let f = 8000.0 * Double(k) / 256
                let v = max(0, min((f - edge[m]) / (edge[m + 1] - edge[m]), (edge[m + 2] - f) / (edge[m + 2] - edge[m + 1])))
                fb[m * 257 + k] = v * norm * 4096
            }
        }
        return fb
    }

    /// The power spectrum of s[0 ..< 512] under the window, into `power`: a radix-2 FFT.
    private func spectrum(_ s: UnsafePointer<Float>) {
        let re = re, im = im, cosT = cosT, sinT = sinT, rev = rev, window = window
        for i in 0..<512 { re[rev[i]] = s[i] * window[i]; im[rev[i]] = 0 }
        var size = 2
        while size <= 512 {
            let half = size / 2, step = 512 / size
            var start = 0
            while start < 512 {
                for j in 0..<half {
                    let c = cosT[j * step], sn = sinT[j * step]
                    let a = start + j, b = a + half
                    let tr = re[b] * c - im[b] * sn, ti = re[b] * sn + im[b] * c
                    re[b] = re[a] - tr; im[b] = im[a] - ti
                    re[a] += tr; im[a] += ti
                }
                start += size
            }
            size *= 2
        }
        for k in 0..<257 { power[k] = re[k] * re[k] + im[k] * im[k] }
    }

    /// rows [hop][nRows] (sample i at (i % hop) * nRows + i / hop), mask [validFrames] -> out [mels][validFrames].
    func run(rows: UnsafePointer<Float>, mask: UnsafePointer<Float>, out: UnsafeMutablePointer<Float>, c: Configuration) {
        let hop = c.hopLength, nRows = c.nRows, frames = c.validFrames, total = hop * nRows, mels = mels
        if self.total != total {
            signal?.deallocate(); logMel?.deallocate()
            signal = .allocate(capacity: total + n); signal!.initialize(repeating: 0, count: total + n)
            logMel = .allocate(capacity: mels * frames); logMel!.initialize(repeating: 0, count: mels * frames)
            self.total = total
        }
        let signal = signal!, logMel = logMel!, filters = filters, power = power
        var prev: Float = 0
        for i in 0..<total {
            let x = rows[(i % hop) * nRows + i / hop]
            signal[i] = x - 0.97 * prev
            prev = x
        }
        var valid = 0
        while valid < frames, mask[valid] != 0 { valid += 1 }
        valid = max(valid, 2)
        let guardBias = Float(1.0 / 4096)
        lo.withUnsafeBufferPointer { lo in
            hi.withUnsafeBufferPointer { hi in
                for t in 0..<valid {
                    spectrum(signal + t * hop)
                    for m in 0..<mels {
                        var acc: Float = 0
                        let f = filters + m * bins
                        for k in lo[m]..<hi[m] { acc += f[k] * power[k] }
                        // The log in double, rounded once to float: libm's logf differs by an ulp between wasi-libc
                        // and Darwin on about 1 input in 2,000, a double log rounded to float practically never.
                        logMel[m * frames + t] = Float(log(Double(acc + guardBias)))
                    }
                }
            }
        }
        out.update(repeating: 0, count: mels * frames)
        for m in 0..<mels {
            let row = logMel + m * frames
            var sum = 0.0
            for t in 0..<valid { sum += Double(row[t]) }
            let mean = sum / Double(valid)
            var sq = 0.0
            for t in 0..<valid { let d = Double(row[t]) - mean; sq += d * d }
            let std = Float((sq / Double(valid - 1)).squareRoot()) + 1e-5
            for t in 0..<valid { out[m * frames + t] = (row[t] - Float(mean)) / std }
        }
    }
}

/// WEB PROTOTYPE: Voz's mel as the Ant Kernels' C (mel.c, ant_mel_*), the code the native SDK runs under VOZ_ANT_MEL, on
/// the same staged rows: one window on the calling thread, features [mels][validFrames], frames past the valid ones zero.
final class AntCMel {
    private let mel: OpaquePointer
    init(configuration c: Configuration) throws {
        guard c.hopLength == 160, c.nMels == 128, let m = ant_mel_new(Int32(c.nRows), Int32(c.validFrames)) else {
            throw VozError.invalidModel("the Ant Kernels mel takes 160-sample hops, 128 mels and rows = frames + 3")
        }
        mel = m
    }
    deinit { ant_mel_free(mel) }
    func run(rows: UnsafePointer<Float>, mask: UnsafePointer<Float>, out: UnsafeMutablePointer<Float>) {
        _ = ant_mel_run(mel, rows, mask, -1, out)
    }
}

/// The encoder and decode step on the Ant Kernels: `batch` windows a call, their frames stacked through one pass
/// (ConformerModel.encodeBatch, each window's projections the single-window pass's to the bit), `decodeLanes` windows a decode step.
final class AntWebEngine: Engine {
    /// WEB PROTOTYPE: two calls in flight when the page's GPU port runs the layers, one batch's mel and subsampler on
    /// the CPU while the GPU runs the other's layers; one otherwise. The buffers are made for two (Voz.webAnt).
    /// With the page's split (globalThis.__antSplit), a third slot runs its batches on the CPU kernels beside the GPU's
    /// two: a full layer on the GPU is the CPU kernels' to the bit, so which windows it takes changes nothing.
    var encodeDepth: Int {
        #if os(WASI)
        JSObject.global.__antGpu.object == nil ? 1 : Self.gpuSlots + (Self.splitOn ? 1 : 0)
        #else
        1
        #endif
    }
    var cpuSlotsFrom: Int? {
        #if os(WASI)
        JSObject.global.__antGpu.object != nil && Self.splitOn ? Self.gpuSlots : nil
        #else
        nil
        #endif
    }
    #if os(WASI)
    static var splitOn: Bool { (JSObject.global.__antSplit.number ?? 0) > 0 }
    /// The page's gpuSlots: GPU calls in flight (2 by default), 1-3.
    static var gpuSlots: Int { min(3, max(1, Int(JSObject.global.__antGpuSlots.number ?? 2))) }
    /// The page's split=N: the CPU slot leaves the last N - 1 windows to the GPU.
    var cpuTail: Int { max(0, Int(JSObject.global.__antSplit.number ?? 3) - 1) }
    /// One window at a time with the helper runtime (__antCpu); in this thread a batch, with yields between windows.
    var cpuBatch: Int { JSObject.global.__antCpu.object != nil ? 1 : encodeBatch }
    #endif
    /// Each slot's residual stream while its layers are on the GPU: the runner's own is the next call's.
    private var streams: [UnsafeMutablePointer<Float>?] = [nil, nil, nil, nil]
    /// The CPU slot's projections, held across its yields while the GPU slots use `out`.
    private var cpuOut: UnsafeMutablePointer<Float>?
    let encodeBatch: Int, decodeLanes: Int
    let loadEntry = "ant-wasm"
    let reducesInGraph = false
    /// WEB PROTOTYPE: beside the encoder when the page's GPU port runs the layers: the decode takes the thread while
    /// the encoder awaits the GPU.
    var decodeRunsBesideEncoder: Bool {
        #if os(WASI)
        JSObject.global.__antGpu.object != nil
        #else
        false
        #endif
    }
    /// The shipping path's session (Engine+AntKernels.swift's CPUEncoder): the encoder for one window and every decode
    /// step go through its runSync as they do natively; `model` is its conformer, for batches and the GPU port.
    let session: AntSession
    let model: ConformerModel
    /// The mel: the Ant Kernels' C, or the Swift port when the page passed mel: "swift" (VOZ_WEB_MEL=swift natively).
    let cMel: AntCMel?, swiftMel: AntWebMel?
    let c: Configuration
    let feats: UnsafeMutablePointer<Float>, out: UnsafeMutablePointer<Float>
    nonisolated(unsafe) static var melTime = 0.0, encTime = 0.0, decTime = 0.0, windows = 0, steps = 0, cpuWindows = 0
    /// Each window's "frames:features hash:projections hash", and a running hash of every decode step's logits: FNV-1a
    /// over the floats' bits, to find where two builds part.
    nonisolated(unsafe) static var trace: [String] = [], stepHash: UInt64 = 0xcbf29ce484222325
    static func fnv(_ p: UnsafePointer<Float>, _ n: Int, _ seed: UInt64 = 0xcbf29ce484222325) -> UInt64 {
        var h = seed
        for i in 0..<n { h = (h ^ UInt64(p[i].bitPattern)) &* 0x100000001b3 }
        return h
    }
    #if DAL_ANT_NATIVE
    /// DIAGNOSTIC (the mel proof): VOZ_MEL_FROM=<dir> of the shipping path's mel dumps (
    /// <hash>.rows, <hash>.mel, lane 0 first) replaces each window's mel with the dump whose rows have the same bytes,
    /// keyed here by an FNV-1a hash of the rows' bytes. melHits and melMisses count the windows.
    nonisolated(unsafe) static var melHits = 0, melMisses = 0
    /// The dumps by their first `bytes` bytes of rows (lane 0 of the slot that wrote them), built at the first window.
    nonisolated(unsafe) static var melFrom: [UInt64: String]? = nil
    static func index(_ bytes: Int) -> [UInt64: String] {
        guard let dir = ProcessInfo.processInfo.environment["VOZ_MEL_FROM"],
              let names = try? FileManager.default.contentsOfDirectory(atPath: dir) else { return [:] }
        var t: [UInt64: String] = [:]
        for n in names where n.hasSuffix(".rows") {
            guard let d = FileManager.default.contents(atPath: dir + "/" + n), d.count >= bytes else { continue }
            t[rowsKey(d.prefix(bytes))] = dir + "/" + n.dropLast(5) + ".mel"
        }
        return t
    }
    static func rowsKey(_ d: Data) -> UInt64 {
        var h: UInt64 = 0xcbf29ce484222325
        for x in d { h = (h ^ UInt64(x)) &* 0x100000001b3 }
        return h
    }
    static func injectMel(rows: UnsafeMutablePointer<Element>, count: Int, into m: UnsafeMutablePointer<Element>, size: Int) {
        guard ProcessInfo.processInfo.environment["VOZ_MEL_FROM"] != nil else { return }
        let bytes = count * MemoryLayout<Element>.size
        if melFrom == nil { melFrom = index(bytes) }
        let key = rowsKey(Data(bytes: rows, count: bytes))
        guard let path = melFrom?[key], let d = FileManager.default.contents(atPath: path), d.count >= size * 4 else { melMisses += 1; return }
        d.withUnsafeBytes { m.update(from: $0.bindMemory(to: Element.self).baseAddress!, count: size) }
        melHits += 1
    }
    #endif

    /// VOZ_DUMP_WINDOW in the WASI environment: the first window's features and projections, for the native check.
    nonisolated(unsafe) static var dump: (feats: [Float], n: Int, keys: Int, out: [Float], frames: Int)? = nil

    init(encoderPath: String, configuration: Configuration, batch: Int, lanes: Int) throws {
        c = configuration
        encodeBatch = max(1, batch)
        #if os(WASI)
        let melChoice = JSObject.global.__antMel.string ?? ""
        #else
        let melChoice = ProcessInfo.processInfo.environment["VOZ_WEB_MEL"] ?? ""
        #endif
        if melChoice == "swift" { swiftMel = AntWebMel(); cMel = nil } else { cMel = try AntCMel(configuration: configuration); swiftMel = nil }
        #if os(WASI)
        let t = 1
        #else
        // Native (VozAntRun): the kernels' own pool, VOZ_ANT_THREADS wide.
        let t = Int(ProcessInfo.processInfo.environment["VOZ_ANT_THREADS"] ?? "") ?? 1
        #endif
        #if os(WASI)
        // The page asked for the GPU: its encoder's matrices repack on first CPU use (the GPU reads the file's own).
        ConformerModel.deferPacking = JSObject.global.__antDeferPack.boolean == true
        #endif
        session = try AntSession(modelPath: encoderPath, options: AntOptions(threads: t, productThreads: t, ownsLanes: true))
        guard let m = session.conformerModel else { throw VozError.invalidModel("\(encoderPath) is not a conformer") }
        model = m
        guard model.outWidth == c.jointHidden, model.encoder.mels == c.nMels, model.hasDecoder else {
            throw VozError.invalidModel("encoder.antk doesn't match the bundle, or has no decode step")
        }
        decodeLanes = min(max(1, lanes), model.maxLanes)
        // one region per slot: a slot's features are read after its GPU calls await, while the other slot runs
        feats = .allocate(capacity: 4 * encodeBatch * c.validFrames * c.nMels)
        out = .allocate(capacity: encodeBatch * c.encFrames * c.jointHidden)
        AntWebEngine.current = self
    }

    /// The engine the page loaded last: the GPU port reads its weights through it (Bridge.swift).
    nonisolated(unsafe) static weak var current: AntWebEngine?
    /// Time in the port's layers (the GPU), part of encTime.
    nonisolated(unsafe) static var gpuTime = 0.0

    #if os(WASI)
    /// WEB PROTOTYPE: the page's GPU port of the conformer layers, globalThis.__antGpu, when it set one up:
    /// layers(x, frames, counts, keys) runs every layer on the residual stream at x [frames][width] in this module's
    /// memory and resolves once x holds the result.
    private func gpuLayers(x: UnsafeMutablePointer<Float>, counts: [Int], keys: [Int], isolation: isolated (any Actor)?) async throws -> Bool {
        guard let host = JSObject.global.__antGpu.object, let call = host["layers"].function else { return false }
        let promise = call(this: host, Int(bitPattern: x), counts.reduce(0, +), counts, keys)
        guard let pending = JSPromise(from: promise) else { throw VozError.invalidModel("__antGpu.layers did not return a promise") }
        let _: Void = try await withCheckedThrowingContinuation(isolation: isolation) { continuation in
            _ = pending.then(success: { _ in continuation.resume(); return .undefined },
                             failure: { e in continuation.resume(throwing: VozError.invalidModel("the GPU encoder failed: \(e)")); return .undefined })
        }
        return true
    }
    #endif

    #if os(WASI)
    /// A macrotask turn of the page's event loop (globalThis.__antYield), so GPU completions are delivered.
    static func hostYield(isolation: isolated (any Actor)?) async {
        guard let f = JSObject.global.__antYield.function, let p = JSPromise(from: f()) else { await Task.yield(); return }
        let _: Void = await withCheckedContinuation(isolation: isolation) { c in
            _ = p.then(success: { _ in c.resume(); return .undefined }, failure: { _ in c.resume(); return .undefined })
        }
    }
    #endif

    func encode(slot index: Int, lanes: Int, buffers: PipelineBuffers, isolation: isolated (any Actor)?) async throws {
        let slot = buffers.slots[index]
        let melFrames = c.validFrames, encFrames = c.encFrames, mels = c.nMels, width = c.jointHidden
        let rowsLane = c.hopLength * c.nRows
        let feats = self.feats + (index % 4) * encodeBatch * melFrames * mels
        let t0 = ant_now()
        var windows: [(feats: UnsafePointer<Float>, n: Int, keys: Int)] = []
        for lane in 0..<max(1, lanes) {
            let m = slot.melOut.ptr + lane * mels * melFrames, mask = slot.melMask.ptr + lane * melFrames
            if let cMel { cMel.run(rows: slot.rows.ptr + lane * rowsLane, mask: mask, out: m) }
            else { swiftMel?.run(rows: slot.rows.ptr + lane * rowsLane, mask: mask, out: m, c: c) }
            #if DAL_ANT_NATIVE
            Self.injectMel(rows: slot.rows.ptr + lane * rowsLane, count: rowsLane, into: m, size: mels * melFrames)
            #endif
            var n = 0
            while n < melFrames, mask[n] != 0 { n += 1 }
            var keys = 0
            let kb = slot.keyBias.ptr + lane * encFrames
            while keys < encFrames, kb[keys] == 0 { keys += 1 }
            let f = feats + lane * melFrames * mels
            for t in 0..<n { for k in 0..<mels { f[t * mels + k] = m[k * melFrames + t] } }
            windows.append((UnsafePointer(f), max(n, 1), max(keys, 1)))
        }
        let t1 = ant_now()
        var gpuCounts: [Int]? = nil
        // Where this call's projections land: `out`, or the slot's own buffer when they are written while another call
        // is in flight.
        var out = self.out
        #if os(WASI)
        // As ConformerGPU: a window under CPUProducts.packedMinRows encoder frames runs the CPU's block-scaled product,
        // which the GPU kernels don't implement, so a batch holding one stays on the CPU kernels.
        let gpuTakes = windows.allSatisfy { ((((($0.n - 1) / 2 + 1) - 1) / 2 + 1 - 1) / 2 + 1) >= CPUProducts.packedMinRows }
        if gpuTakes, index < (cpuSlotsFrom ?? Int.max), let host = JSObject.global.__antGpu.object, let call = host["encodeMel"].function {
            // The subsampler, the layers and the projections on the GPU: the windows' features go over, the
            // projections come back into `out`.
            if streams[index] == nil { streams[index] = .allocate(capacity: encodeBatch * c.encFrames * model.encoder.width) }
            guard let slotOut = streams[index], model.outWidth <= model.encoder.width else { throw VozError.invalidModel("no GPU slot output") }
            let g0 = ant_now()
            let counts = windows.map { ((((($0.n - 1) / 2 + 1) - 1) / 2 + 1) - 1) / 2 + 1 }
            guard counts.reduce(0, +) <= encodeBatch * c.encFrames,
                  let p = JSPromise(from: call(this: host, windows.map { Int(bitPattern: $0.feats) }, windows.map(\.n), windows.map(\.keys), Int(bitPattern: slotOut))) else {
                throw VozError.invalidModel("__antGpu.encodeMel refused \(windows.map(\.n)) mel frames")
            }
            do {
                let made: Int = try await withCheckedThrowingContinuation(isolation: isolation) { (k: CheckedContinuation<Int, Error>) in
                    _ = p.then(success: { v in k.resume(returning: Int(v.number ?? 0)); return .undefined },
                               failure: { e in k.resume(throwing: VozError.invalidModel("the GPU encoder failed: \(e)")); return .undefined })
                }
                guard made == windows.count else { throw VozError.invalidModel("the GPU encoder made \(made) windows of \(windows.count)") }
                Self.gpuTime += ant_now() - g0
                out = slotOut
                gpuCounts = counts
            } catch {
                // The device lost (a phone's GPU watchdog, the GPU process gone): the CPU kernels take these windows and
                // every one after; the page reads why from __antGpuLost.
                Voz.gpuFailed(error)
            }
        } else if gpuTakes, index < (cpuSlotsFrom ?? Int.max), JSObject.global.__antGpu.object != nil {
            guard let sub = model.subsampleBatch(windows) else {
                throw VozError.invalidModel("the subsampler refused a window of \(windows.map(\.n)) mel frames")
            }
            let rows = sub.counts.reduce(0, +), width = model.encoder.width
            if streams[index] == nil { streams[index] = .allocate(capacity: encodeBatch * c.encFrames * width) }
            guard rows <= encodeBatch * c.encFrames, let x = streams[index] else {
                throw VozError.invalidModel("the subsampler made \(rows) frames for \(encodeBatch) windows")
            }
            x.update(from: sub.x, count: rows * width)
            let g0 = ant_now()
            do {
                _ = try await gpuLayers(x: x, counts: sub.counts, keys: sub.keys, isolation: isolation)
                Self.gpuTime += ant_now() - g0
                model.projectBatch(x, rows: rows, out: out)
                gpuCounts = sub.counts
            } catch {
                Voz.gpuFailed(error)
            }
        }
        // The CPU slot beside the GPU: one window at a time into its own output, the thread handed back to the page's
        // event loop between windows, so the GPU's slots are collected and refilled while this batch is encoded.
        let onGPU = gpuCounts != nil
        if gpuCounts == nil, index >= (cpuSlotsFrom ?? Int.max) {
            if cpuOut == nil { cpuOut = .allocate(capacity: encodeBatch * c.encFrames * width) }
            guard let o = cpuOut else { throw VozError.invalidModel("no CPU slot output") }
            out = o
            var counts: [Int] = [], at = 0
            for w in windows {
                var helped: Int? = nil
                if let host = JSObject.global.__antCpu.object, let call = host["encode"].function {
                    // The helper runtime (its own core and kernel threads): this thread only waits.
                    guard let p = JSPromise(from: call(this: host, Int(bitPattern: w.feats), w.n, w.keys, Int(bitPattern: o + at * width))) else {
                        throw VozError.invalidModel("__antCpu.encode did not return a promise")
                    }
                    do {
                        helped = try await withCheckedThrowingContinuation(isolation: isolation) { (c: CheckedContinuation<Int, Error>) in
                            _ = p.then(success: { v in c.resume(returning: Int(v.number ?? 0)); return .undefined },
                                       failure: { e in c.resume(throwing: VozError.invalidModel("the CPU helper failed: \(e)")); return .undefined })
                        }
                    } catch {
                        // The helper is gone: this window and every later one encode on this thread, as the CPU takes
                        // a lost GPU's.
                        Voz.cpuHelperFailed(error)
                    }
                }
                let k: Int
                if let helped { k = helped } else {
                    await Self.hostYield(isolation: isolation)
                    k = model.encodeBatch([w], out: o + at * width)?.first ?? 0
                }
                guard k > 0 else { throw VozError.invalidModel("the CPU encoder refused a window of \(w.n) mel frames") }
                counts.append(k); at += k
            }
            gpuCounts = counts
        }
        #else
        let onGPU = false
        #endif
        var sessionCounts: [Int]? = nil
        if gpuCounts == nil, windows.count == 1 {
            // One window: the shipping call, CPUEncoder.encode's.
            let w = windows[0], mels = c.nMels
            let r = try session.runSync(inputs: ["mels": Tensor(float32: Array(UnsafeBufferPointer(start: w.feats, count: w.n * mels)), shape: [w.n, mels]),
                                                 "keys": Tensor(int32: [Int32(w.keys)], shape: [1])], outputs: ["frames"])[0]
            guard let frames = r.float32Values, r.shape.count == 2, r.shape[1] == width else {
                throw VozError.invalidModel("the CPU encoder refused \(w.n) mel frames")
            }
            out.update(from: frames, count: frames.count)
            sessionCounts = [r.shape[0]]
        }
        guard let counts = gpuCounts ?? sessionCounts ?? model.encodeBatch(windows, out: out) else {
            throw VozError.invalidModel("the CPU encoder refused a window of \(windows.map(\.n)) mel frames")
        }
        var at = 0
        for (lane, k) in counts.enumerated() {
            let o = out + at * width, e = slot.encOut.ptr + lane * width * encFrames
            if AntWebEngine.dump == nil {
                let w = windows[lane]
                AntWebEngine.dump = (Array(UnsafeBufferPointer(start: w.feats, count: w.n * mels)), w.n, w.keys,
                                     Array(UnsafeBufferPointer(start: o, count: k * width)), k)
            }
            for d in 0..<width {
                for t in 0..<encFrames { e[d * encFrames + t] = t < k ? o[t * width + d] : 0 }
            }
            Self.trace.append("\(windows[lane].n):\(Self.fnv(windows[lane].feats, windows[lane].n * mels)):\(Self.fnv(o, k * width))")
            at += k
        }
        Self.melTime += t1 - t0; Self.encTime += ant_now() - t1; Self.windows += counts.count
        if !onGPU { Self.cpuWindows += counts.count }
        WebWhere.mark("engine yield")
        await Task.yield()
        WebWhere.mark("engine yielded")
    }

    func runDecodeStep(embed: Buffer, hIn: Buffer, cIn: Buffer, encStep: Buffer,
                       logits: Buffer, tok: inout [Int32], dur: inout [Int32],
                       hOut: Buffer, cOut: Buffer, activeLanes: [Int],
                       isolation: isolated (any Actor)?) async throws {
        let t0 = ant_now()
        let stride = logits.count / decodeLanes
        // The shipping call, CPUEncoder.decode's: every lane's state in, the active lanes' out.
        let L = decodeLanes, H = embed.count / L
        func tensor(_ b: Buffer, _ shape: [Int]) throws -> Tensor {
            try Tensor(element: .float32, shape: shape, bytes: Array(UnsafeRawBufferPointer(start: b.ptr, count: b.count * 4)))
        }
        let r = try session.runSync(inputs: ["lanes": Tensor(int32: activeLanes.map(Int32.init), shape: [activeLanes.count]),
                                             "embed": try tensor(embed, [L, H]), "h": try tensor(hIn, [L, 2, H]),
                                             "c": try tensor(cIn, [L, 2, H]), "enc": try tensor(encStep, [L, H])],
                                    outputs: ["logits", "h", "c"])
        let W = r[0].shape[1], count = min(stride, W)
        r[0].bytes.withUnsafeBytes { lb in r[1].bytes.withUnsafeBytes { hb in r[2].bytes.withUnsafeBytes { cb in
            let l = lb.bindMemory(to: Float.self), h = hb.bindMemory(to: Float.self), cc = cb.bindMemory(to: Float.self)
            for lane in activeLanes {
                for k in 0..<count { logits.ptr[lane * stride + k] = l[lane * W + k] }
                for k in (lane * 2 * H)..<((lane + 1) * 2 * H) { hOut.ptr[k] = h[k]; cOut.ptr[k] = cc[k] }
            }
        }}}
        Self.decTime += ant_now() - t0; Self.steps += 1
        for lane in activeLanes { Self.stepHash = Self.fnv(logits.ptr + lane * stride, stride, Self.stepHash) }
    }
}

public extension Voz {
    /// The sidecars (meta.web.json, vocab.json, embedding.f16) and the Ant Kernels' file at `encoderPath`, a path the
    /// host registered with ant_register_file: every stage runs in this module.
    /// `batch` windows go through the encoder together, `lanes` windows through each decode step (AntWebEngine).
    static func webAnt(meta: Data, vocab: Data, embedding: Data, encoderPath: String, batch: Int = 1, lanes: Int = 1) throws -> Voz {
        let assets = try Assets(meta: meta, vocab: vocab, embeddingBytes: embedding, metaName: "meta.web.json")
        let engine = try AntWebEngine(encoderPath: encoderPath, configuration: assets.configuration, batch: batch, lanes: lanes)
        let buffers = try PipelineBuffers(configuration: assets.configuration, lanes: engine.decodeLanes, batch: engine.encodeBatch, depth: 4)
        return Voz(assets: assets, engine: engine, buffers: buffers)
    }

    #if DAL_ANT_NATIVE
    /// DIAGNOSTIC (the mel proof): windows whose mel came from VOZ_MEL_FROM's dumps, and those with no dump.
    static var antWebMelInjected: (hits: Int, misses: Int) { (AntWebEngine.melHits, AntWebEngine.melMisses) }
    #endif

    /// WEB PROTOTYPE: the loaded encoder's shape for the page's GPU port, as JSON ("" before a load).
    static func antGpuPlan() -> String {
        guard let e = AntWebEngine.current else { return "" }
        let p = e.model.gpuPlan
        return "{" + p.keys.sorted().map { "\"\($0)\": \(p[$0]!)" }.joined(separator: ", ") + "}"
    }

    nonisolated(unsafe) private static var gpuHeld: [UnsafeMutableRawPointer] = []

    /// WEB PROTOTYPE: conformer layer `layer`'s tensors for the GPU port, copied into memory held until antGpuRelease:
    /// JSON [{name, type, ptr, bytes}], the int8 matrices (name.w8, type "i8 rows cols", one scale a row in name.s)
    /// and the floats (ConformerModel.layerFloats' names).
    static func antGpuLayer(_ layer: Int) -> String {
        guard let e = AntWebEngine.current, layer >= 0, layer < e.model.encoder.layers else { return "" }
        var items: [String] = []
        func hold(_ name: String, _ type: String, _ bytes: UnsafeRawBufferPointer) {
            let p = UnsafeMutableRawPointer.allocate(byteCount: max(bytes.count, 16), alignment: 16)
            p.copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
            gpuHeld.append(p)
            items.append("{\"name\": \"\(name)\", \"type\": \"\(type)\", \"ptr\": \(Int(bitPattern: p)), \"bytes\": \(bytes.count)}")
        }
        for (name, w, s, rows, cols) in e.model.layerInt8(layer) {
            w.withUnsafeBytes { hold(name + ".w8", "i8 \(rows) \(cols)", $0) }
            s.withUnsafeBytes { hold(name + ".s", "f32", $0) }
        }
        for (name, a) in e.model.layerFloats(layer) { a.withUnsafeBytes { hold(name, "f32", $0) } }
        return "[" + items.joined(separator: ", ") + "]"
    }

    /// WEB PROTOTYPE: the subsampler's and the output projection's tensors for the GPU port, as antGpuLayer
    /// (ConformerModel.subInt8 and subFloats' names).
    static func antGpuSub() -> String {
        guard let e = AntWebEngine.current else { return "" }
        var items: [String] = []
        func hold(_ name: String, _ type: String, _ bytes: UnsafeRawBufferPointer) {
            let p = UnsafeMutableRawPointer.allocate(byteCount: max(bytes.count, 16), alignment: 16)
            p.copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
            gpuHeld.append(p)
            items.append("{\"name\": \"\(name)\", \"type\": \"\(type)\", \"ptr\": \(Int(bitPattern: p)), \"bytes\": \(bytes.count)}")
        }
        for (name, w, s, rows, cols) in e.model.subInt8() {
            w.withUnsafeBytes { hold(name + ".w8", "i8 \(rows) \(cols)", $0) }
            s.withUnsafeBytes { hold(name + ".s", "f32", $0) }
        }
        for (name, a) in e.model.subFloats() { a.withUnsafeBytes { hold(name, "f32", $0) } }
        return "[" + items.joined(separator: ", ") + "]"
    }

    /// The GPU encoder is gone: no more windows go to it, and the CPU's int8 copies are made for the windows it takes
    /// (all now, or one matrix at a time when the page asked for lowMemory).
    static func gpuFailed(_ error: Error) {
        #if os(WASI)
        JSObject.global.__antGpuLost = .string("\(error)")
        JSObject.global.__antGpu = .undefined
        AntWebEngine.current?.model.cpuTakesOver(lowMemory: JSObject.global.__antLowMemory.boolean == true)
        #endif
    }

    /// The CPU helper runtime is gone: this module encodes the CPU slot's windows itself from now on.
    static func cpuHelperFailed(_ error: Error) {
        #if os(WASI)
        if JSObject.global.__antCpuLost.isUndefined { JSObject.global.__antCpuLost = .string("\(error)") }
        JSObject.global.__antCpu = .undefined
        #endif
    }

    /// WEB PROTOTYPE: the deferred repacks now (the GPU didn't start, or lost to the CPU).
    static func antPackNow() { AntWebEngine.current?.model.packDeferred() }
    /// WEB PROTOTYPE: the deferred repacks one matrix at a time, the copies freed as they go (a CPU slot beside the GPU).
    static func antPackTransient(_ on: Bool) { AntWebEngine.current?.model.packTransient(on) }

    static func antGpuRelease() {
        for p in gpuHeld { p.deallocate() }
        gpuHeld = []
    }

    /// WEB PROTOTYPE: one window's encoder pass on this module's CPU kernels, from its features at `feats` ([n][mels]
    /// floats) to its projections at `out` ([frames][width]): "frames width", or "" when refused. The CPU slot's helper
    /// runtime runs it for the runtime feeding the GPU.
    static func antEncodeWindow(feats: Int, n: Int, keys: Int, out: Int) -> String {
        guard let e = AntWebEngine.current, let f = UnsafePointer<Float>(bitPattern: feats),
              let o = UnsafeMutablePointer<Float>(bitPattern: out),
              let k = e.model.encodeBatch([(f, n, keys)], out: o)?.first else { return "" }
        AntWebEngine.windows += 1; AntWebEngine.cpuWindows += 1
        return "\(k) \(e.c.jointHidden)"
    }

    /// Seconds in the mel frontend, the encoder and the decode step since load, and the window and step counts.
    static var antWebTimes: (mel: Double, encoder: Double, decode: Double, windows: Int, steps: Int, gpu: Double, cpuWindows: Int) {
        (AntWebEngine.melTime, AntWebEngine.encTime, AntWebEngine.decTime, AntWebEngine.windows, AntWebEngine.steps, AntWebEngine.gpuTime, AntWebEngine.cpuWindows)
    }

    /// The windows' hashes and the decode steps' running hash since the last call (AntWebEngine.trace), then cleared.
    static func antWebTrace() -> String {
        defer { AntWebEngine.trace = []; AntWebEngine.stepHash = 0xcbf29ce484222325 }
        return (AntWebEngine.trace + ["steps:\(String(AntWebEngine.stepHash, radix: 16))"]).joined(separator: " ")
    }

    /// The first window's features [n][mels], its frame and key counts, and its projections [frames][width].
    static var antWebFirstWindow: (feats: [Float], n: Int, keys: Int, out: [Float], frames: Int)? { AntWebEngine.dump }
}
#endif
