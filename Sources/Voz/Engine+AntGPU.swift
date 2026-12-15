#if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import AntKernels
import CAntGPU
import DesertAnt
#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
#if os(Android)
import Android
#else
import WASILibc
#endif
import FoundationEssentials
#else
import Foundation
#endif

/// A device that sets a stream up on the stream's first call, so a call ahead of the real ones leaves them nothing to set
/// up (GPUEncoder.warmUp).
protocol AntGPUWarming: AnyObject {
    /// One window, `samples` floats of `audio`, through each stream that hasn't run a call yet; how many it ran on.
    func setUpIdleStreams(audio: [Float], samples: Int) throws -> Int
}

/// The CPU kernels' side of a GPU's self-test: what the GPU's projections and tokens are held to.
protocol GPUSelfTestReference: AnyObject {
    /// One window's projections [k][width] from its features [n][mels], attending to `keys` encoder frames.
    func project(feats: [Float], n: Int, mels: Int, keys: Int) throws -> [Float]
    /// The greedy decode's tokens of one window's projections [k][width], `valid` frames of them, without a vocabulary
    /// bias: what the CPU kernels' decode makes of the GPU's own encoder output.
    func decodeTokens(projections: [Float], width: Int, valid: Int) throws -> [Int]
}

/// The CPU kernels as the self-test's reference: the encoder's session, and the decode step the engine runs on the CPU,
/// through the same greedy decode (LaneDecode).
final class CPUSelfTestReference: GPUSelfTestReference {
    let cpu: CPUEncoder
    private let loadAssets: () throws -> Assets
    private var assets: Assets?

    /// `assets`: the model's geometry, vocabulary and embedding, loaded on the first decode.
    init(cpu: CPUEncoder, assets: @escaping () throws -> Assets) {
        self.cpu = cpu
        loadAssets = assets
    }

    func project(feats: [Float], n: Int, mels: Int, keys: Int) throws -> [Float] {
        // Under the encoder's lock: the self-test runs in the background, beside transcriptions on the CPU kernels.
        guard let frames = try cpu.lock.withLock({
            try cpu.session.runSync(inputs: ["mels": Tensor(float32: feats, shape: [n, mels]), "keys": Tensor(int32: [Int32(keys)], shape: [1])],
                                    outputs: ["frames"])[0].float32Values
        }) else {
            throw VozError.invalidModel("the CPU kernels gave no float frames for the self-test")
        }
        return frames
    }

    func decodeTokens(projections: [Float], width: Int, valid: Int) throws -> [Int] {
        guard cpu.hasDecoder else { throw VozError.invalidModel("the CPU kernels' file has no decode step for the self-test") }
        let a = try assets ?? loadAssets()
        assets = a
        let c = a.configuration
        guard width == c.jointHidden else { throw VozError.invalidModel("the self-test's projections are \(width) wide, the decode takes \(c.jointHidden)") }
        let k = min(projections.count / width, c.encFrames)
        // The decode reads projections [joint][encFrames], zero past the window's frames.
        var laid = [Element](repeating: 0, count: c.jointHidden * c.encFrames)
        for d in 0..<width { for t in 0..<k { laid[d * c.encFrames + t] = Element(projections[t * width + d]) } }
        let lanes = cpu.maxLanes
        let b = try PipelineBuffers(configuration: c, lanes: lanes)
        let decode = LaneDecode(lanes: lanes, buffers: b, assets: a)
        return try laid.withUnsafeBufferPointer { p in
            decode.admit(0, id: 0, projections: p.baseAddress!, valid: min(valid, k), booster: nil)
            while true {
                let done = try decode.stepSync { active in
                    try cpu.lock.withLock {
                        try cpu.decode(lanes: active, of: lanes, embed: b.embed, hIn: b.hIn, cIn: b.cIn, enc: b.encStep, logits: b.logitsOut,
                                       hOut: b.hOut, cOut: b.cOut)
                    }
                }
                if let w = done.first { return w.tokens }
            }
        }
    }
}

/// Voz's encoder on a GPU through the Ant Kernels: windows from the engine's GPU slots, gathered into batches. The
/// exact numerics match the CPU kernels on almost all audio; very short windows (0.56s or less) can differ in a few
/// tokens, within the gate's WER bar (docs/notes/voz-gpu-gate/vulkan-rtx5090.md).
/// The first failure turns this encoder off; the windows in flight go to the CPU kernels, and the GPU slot walks on to the
/// policy's next entry (GPUSlot.failed).
final class GPUEncoder: DeviceTranscriber, @unchecked Sendable {
    let gpu: any AntGPUEncoding
    let device: RuntimeDevice
    /// The cosine floor the self-test holds an approximate encoder to.
    let tolerance: Double
    /// How the self-test judges the GPU: the entry's numerics, approximate when the fast path runs whatever the entry says.
    let numerics: RuntimePolicy.Numerics
    let batch: Int, cpuSlots: Int, slots: Int
    /// The policy's cpuEvery, when the split is fixed.
    var cpuEvery: Int?
    let decodeBeside: Bool?
    /// The policy's "decode": "gpu", or VOZ_DECODE=gpu or cpu overriding it.
    let decodeOnGPU: Bool
    let melFrames: Int, mels: Int, width: Int
    /// Tokens the decode may return: the vocabulary without the blank.
    let vocabSize: Int
    let placement: GraphPlacement

    private final class Request {
        let feats: [Float], n: Int, keys: Int
        var out: [Float] = [], error: Error?, done = false
        init(feats: [Float], n: Int, keys: Int) { self.feats = feats; self.n = n; self.keys = keys }
    }

    /// A transcribe call waiting for a stream: its windows, and what takes its tokens.
    private final class Gathered {
        let span: ArraySlice<Float>, starts: [Int], samples: [Int], rows: Int
        let finish: (Result<[AntGPUTokens], Error>) -> Void
        let enqueued = StageClock.now()
        init(span: ArraySlice<Float>, starts: [Int], samples: [Int], finish: @escaping (Result<[AntGPUTokens], Error>) -> Void) {
            self.span = span; self.starts = starts; self.samples = samples; self.finish = finish
            rows = samples.reduce(0) { $0 + GPUEncoder.packedRows($1) }
        }
    }

    private let cond = AntCondition()
    private var pending: [Request] = []
    /// Transcribe calls not yet on a stream, oldest first, with their windows and packed rows summed.
    private var gathered: [Gathered] = []
    private var gatheredWindows = 0, gatheredRows = 0
    /// Worker threads taking gathered calls to the streams (``dispatch()``), at most one a stream.
    private var dispatching = 0
    private var running = 0
    /// Transcriptions on the device side by side (began, not yet ended): each has a call waiting, running, or coming
    /// once its host work is done. `settled`: the most of them in flight when a call went out, since none was.
    private var transcriptions = 0, settled = 0
    private var failure: Error?
    /// How long a batch's first window waits for others.
    private let gather: TimeInterval = 0.002
    /// The batches' threads.
    private let workers = AntWorkers()

    /// `gpu`, an encoder a backend opened on `device`, fed from `slots` engine slots in batches of up to `batch` windows.
    init(gpu: any AntGPUEncoding, device: RuntimeDevice, path: String, numerics: RuntimePolicy.Numerics, tolerance: Double? = nil,
         batch: Int, cpuSlots: Int, slots: Int? = nil,
         decodeBeside: Bool? = nil, decode: String? = nil, melFrames: Int, mels: Int, width: Int, vocabSize: Int = 8192,
         callWindows: Int? = nil, poolRows: Int? = nil) throws {
        if gpu.outWidth != width || (gpu as? ConformerGPU).map({ $0.encoder.mels != mels }) == true {
            throw VozError.invalidModel("\(path): the GPU encoder's shapes are not the bundle's")
        }
        self.gpu = gpu
        self.tolerance = tolerance ?? ConformerGPU.fastCosine
        self.numerics = gpu.exact ? numerics : .approximate
        let batch = min(batch, gpu.maxWindows)
        self.device = device
        self.batch = batch
        self.cpuSlots = cpuSlots
        self.slots = max(1, slots ?? batch)
        self.decodeBeside = decodeBeside
        let mode = ProcessInfo.processInfo.environment["VOZ_DECODE"].flatMap { $0.isEmpty ? nil : $0 } ?? decode
        decodeOnGPU = mode == "gpu"
        transcribes = mode != "cpu" && GPUTestHooks.transcribe
        split = GPUTestHooks.split
        self.melFrames = melFrames; self.mels = mels; self.width = width; self.vocabSize = vocabSize
        self.callWindows = max(1, min(gpu.maxWindows, callWindows ?? 32))
        self.poolRows = max(188, poolRows ?? 30_720)
        placement = .antKernelsGPU(graph: GraphPlacement.graphName(modelPath: path, modelBytes: nil),
                                   backend: "GPU, \(device.name), \(device.driverName) \(device.driverBuild ?? ""), \(batch) windows a batch from \(self.slots) slots, "
                                       + "\(gpu.streamCount) streams, "
                                       + "\(cpuSlots) CPU encoders beside it", cpuSlots: cpuSlots)
    }

    /// Off after the first failure.
    var failed: Error? { cond.lock(); defer { cond.unlock() }; return failure }

    /// Told of the first failure, under this encoder's lock, so no window that sees the failure can miss the walk it
    /// starts: the GPU slot, which takes only its own lock and walks on to the policy's next entry on a thread of its own.
    var onFailure: (@Sendable (GPUEncoder, Error) -> Void)? {
        get { cond.lock(); defer { cond.unlock() }; return failureHook }
        set { cond.lock(); failureHook = newValue; cond.unlock() }
    }
    private var failureHook: (@Sendable (GPUEncoder, Error) -> Void)?

    /// The GPU's projections of two windows of noise, one short with few keys, against the CPU kernels': nil when they
    /// pass `numerics` (a cosine of at least `tolerance` when approximate, every bit when exact), else what differs.
    /// Throws when either side fails to run: that says nothing about the GPU's numbers.
    func selfTest(against cpu: GPUSelfTestReference) throws -> String? {
        switch try selfTestCheck(against: cpu) {
        case .passed: nil
        case .mismatch(let m), .nearFloor(let m): m
        }
    }

    /// As selfTest, as a verdict: .nearFloor when every comparison passes but one sits just under the floor
    /// (RuntimePolicy.Numerics.check), so a kept pass survives its recheck there.
    func selfTestCheck(against cpu: GPUSelfTestReference) throws -> RuntimeCheck {
        try gpu.selfTest { try selfTestWindows(against: cpu) }
    }

    /// The worse of the verdict `so` far and `next`, with `context` on what `next` compared.
    private static func worse(_ so: RuntimeCheck, _ next: RuntimeCheck, _ context: String) -> RuntimeCheck {
        switch (so, next) {
        case (.mismatch, _): so
        case (_, .mismatch(let m)): .mismatch("\(m) \(context)")
        case (.nearFloor, _): so
        case (_, .nearFloor(let m)): .nearFloor("\(m) \(context)")
        default: .passed
        }
    }

    private func selfTestWindows(against cpu: GPUSelfTestReference) throws -> RuntimeCheck {
        // CUDA judges its own numerics on the voiced signal; the noise windows stay for Vulkan's exact kernels.
        if let t = gpu as? any AntGPUTranscribing { return try selfTestVoiced(t, against: cpu) }
        var g = SplitMix(seed: 0x5eed)
        var verdict = RuntimeCheck.passed
        for (n, keys) in [(melFrames, Int.max), (melFrames / 3 + 7, 11)] {
            let feats = (0..<(n * mels)).map { _ in Float(g.unit() * 4 - 2) }
            let k = ConformerGPU.frames(melFrames: n), want = min(keys, k)
            let mine: [Float]
            mine = try encode(feats: feats, n: n, keys: want)
            let theirs = try cpu.project(feats: feats, n: n, mels: mels, keys: want)
            if numerics == .approximate, mine.count == theirs.count {
                let worst = zip(mine, theirs).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
                Log.info("GPU self-test: cosine \(RuntimePolicy.Numerics.cosine(mine, theirs)), max abs \(worst) on a window of \(n) mel frames",
                         source: VozModel.id)
            }
            // The gate holds an approximate entry to WER; the self-test catches a GPU whose numbers are wrong outright.
            verdict = Self.worse(verdict, numerics.check(mine, theirs, tolerance: tolerance), "on a window of \(n) mel frames")
            if case .mismatch = verdict { return verdict }
        }
        return verdict
    }

    /// The device's own numerics on a 2.5s voiced test signal, against the CPU kernels on the featurizer's reference
    /// features (ReferenceMel): the encoder alone on those features, then, when the device runs its own mel and decode,
    /// the device's mel plus encoder from the audio, both at the entry's floor; and the device's decode against the CPU
    /// kernels' decode of the device's own projections, so a decode that is wrong on its own fails too (decodeCheck).
    /// The log gives both cosines, so the mel's own cost shows on each GPU.
    /// The signal, not noise: uniform noise carries the lut's small per-module error far below the floor, where speech
    /// and this signal stay above it.
    private func selfTestVoiced(_ t: any AntGPUTranscribing, against cpu: GPUSelfTestReference) throws -> RuntimeCheck {
        let (audio, samples) = Self.voicedSignal()
        let (feats, n) = ReferenceMel.features(audio)
        let keys = min((samples + 1279) / 1280, ConformerGPU.frames(melFrames: n))
        let theirs = try cpu.project(feats: feats, n: n, mels: mels, keys: keys)
        let encoderOnly = try encode(feats: feats, n: n, keys: keys)
        let alone = RuntimePolicy.Numerics.cosine(encoderOnly, theirs)
        guard transcriber != nil else {
            Log.info("GPU self-test (\(t.numerics)): cosine \(alone) against the CPU kernels on a 2.5s voiced signal", source: VozModel.id)
            return Self.worse(.passed, numerics.check(encoderOnly, theirs, tolerance: tolerance), "on a 2.5s voiced signal")
        }
        var mine = [Float](repeating: 0, count: ConformerGPU.frames(melFrames: n) * width)
        try audio.withUnsafeBufferPointer { a in
            try mine.withUnsafeMutableBufferPointer {
                try t.encodeAudioBatch(audio: a.baseAddress!, count: samples, starts: [0], samples: [samples], out: $0.baseAddress!)
            }
        }
        let full = RuntimePolicy.Numerics.cosine(mine, theirs)
        Log.info("GPU self-test (\(t.numerics)): cosine \(full) against the CPU kernels on a 2.5s voiced signal with the GPU's mel, "
                 + "\(alone) for the encoder alone on the reference features; the mel costs \(alone - full)", source: VozModel.id)
        var verdict = Self.worse(.passed, numerics.check(encoderOnly, theirs, tolerance: tolerance), "from the GPU's encoder on a 2.5s voiced signal")
        verdict = Self.worse(verdict, numerics.check(mine, theirs, tolerance: tolerance), "from the GPU's mel on a 2.5s voiced signal")
        if case .mismatch = verdict { return verdict }
        let r = try audio.withUnsafeBufferPointer {
            try t.transcribeBatch(audio: $0.baseAddress!, count: samples, starts: [0], samples: [samples], started: nil)
        }
        let valid = min(188, (min(1500, samples / 160 + 1) + 7) / 8)
        guard r.count == 1, r[0].tokens.count == r[0].frames.count, r[0].tokens.count == r[0].durations.count,
              r[0].tokens.allSatisfy({ $0 >= 0 && $0 < vocabSize }), r[0].frames.allSatisfy({ $0 >= 0 && $0 < valid }),
              r[0].durations.allSatisfy({ $0 >= 0 && $0 <= 4 }) else {
            return .mismatch("the GPU's decode returned tokens out of range on a 2.5s voiced signal")
        }
        let reference = try cpu.decodeTokens(projections: mine, width: width, valid: valid)
        let decoded = Self.decodeCheck(device: r[0].tokens, cpu: reference, numerics: numerics)
        Log.info("GPU self-test: the GPU's decode gave \(r[0].tokens.count) tokens, the CPU kernels' decode of its projections "
                 + "\(reference.count), \(Self.tokenDistance(r[0].tokens, reference)) apart", source: VozModel.id)
        return Self.worse(verdict, decoded, "from the GPU's decode on a 2.5s voiced signal")
    }

    /// The device's tokens against the CPU kernels' decode of the device's own projections. Exact numerics give the same
    /// tokens. Approximate ones, whose decode step rounds otherwise, are held to `approximateTokens` edits per token the
    /// CPU gave, at least one; and a device that gives none where the CPU gives some fails whatever the bound.
    static func decodeCheck(device: [Int], cpu: [Int], numerics: RuntimePolicy.Numerics) -> RuntimeCheck {
        if device == cpu { return .passed }
        if device.isEmpty, !cpu.isEmpty { return .mismatch("the GPU's decode gave no tokens where the CPU kernels' gave \(cpu.count)") }
        let apart = tokenDistance(device, cpu)
        switch numerics {
        case .exact:
            return .mismatch("the GPU's decode gave tokens \(apart) edits from the CPU kernels' decode of the same projections")
        case .approximate:
            let bound = max(1, Int((Double(cpu.count) * approximateTokens).rounded(.down)))
            return apart <= bound ? .passed
                : .mismatch("the GPU's decode gave tokens \(apart) edits from the CPU kernels' decode of the same projections, over \(bound)")
        }
    }

    /// Edits per CPU token an approximate decode may differ by on the self-test's signal.
    static let approximateTokens = 0.2

    /// The edit distance between two token sequences.
    static func tokenDistance(_ a: [Int], _ b: [Int]) -> Int {
        if a.isEmpty { return b.count }
        if b.isEmpty { return a.count }
        var row = Array(0...b.count)
        for i in 1...a.count {
            var diagonal = row[0]
            row[0] = i
            for j in 1...b.count {
                let next = min(row[j] + 1, row[j - 1] + 1, diagonal + (a[i - 1] == b[j - 1] ? 0 : 1))
                diagonal = row[j]
                row[j] = next
            }
        }
        return row[b.count]
    }

    /// The self-test's 2.5s at 16kHz: 29 harmonics of a pitch gliding around 140Hz, its loudness rising and falling
    /// twice a second, with noise 20dB down, so every mel bin holds energy as in speech.
    static func voicedSignal() -> (audio: [Float], samples: Int) {
        var g = SplitMix(seed: 0x6d656c)
        let samples = 40_000
        var phase = 0.0, voice = [Double](repeating: 0, count: samples)
        for i in 0..<samples {
            let s = Double(i) / 16_000
            phase += 2 * Double.pi * (140 + 20 * sin(2 * Double.pi * 3 * s)) / 16_000
            var v = 0.0
            for k in 1..<30 { v += 0.6 / Double(k) * sin(Double(k) * phase) }
            voice[i] = v * (0.5 + 0.5 * sin(2 * Double.pi * 2 * s))
        }
        let peak = voice.map(abs).max() ?? 1
        return (voice.map { Float(0.2 * $0 / peak + 0.035 * (g.unit() * 2 - 1)) }, samples)
    }

    /// One window's projections [frames(n)][width] from its features [n][mels], batched with whatever other slots
    /// hand in meanwhile. Throws the GPU's failure, after which every call throws it.
    func encode(feats: [Float], n: Int, keys: Int) throws -> [Float] {
        let r = Request(feats: feats, n: n, keys: keys)
        cond.lock()
        if let f = failure { cond.unlock(); throw f }
        pending.append(r)
        cond.broadcast()
        while !r.done {
            // Wait while every stream is busy, or once another stream has this request.
            if running >= gpu.streamCount || !pending.contains(where: { $0 === r }) { cond.wait(); continue }
            running += 1
            let until = Date(timeIntervalSinceNow: gather)
            while pending.count < batch, cond.wait(until: until) {}
            // Another stream may have taken this request meanwhile.
            if pending.isEmpty { running -= 1; cond.broadcast(); continue }
            let take = Array(pending.prefix(batch))
            pending.removeFirst(take.count)
            cond.unlock()
            run(take)
            cond.lock()
            running -= 1
            cond.broadcast()
        }
        cond.unlock()
        if let e = r.error { throw e }
        return r.out
    }

    /// How long a batch may go without progress (no dispatch recorded, no submission done) before the GPU counts as hung:
    /// above the 10s a single submission may take. VOZ_GPU_STALL_SECONDS overrides it.
    nonisolated(unsafe) static var stallSeconds: Double =
        ProcessInfo.processInfo.environment["VOZ_GPU_STALL_SECONDS"].flatMap(Double.init).flatMap { $0 > 0 ? $0 : nil } ?? 12

    deinit { workers.close(); (hostExecutor as? HostExecutor)?.close() }

    /// Runs `take` on a worker thread and watches the stream's progress. A stream that makes none for stallSeconds is
    /// left hung and fails the GPU like any other error, so the windows go to the CPU kernels.
    private func run(_ take: [Request]) {
        let t0 = StageClock.now()
        defer { StageClock.add("GPU encoder batches", seconds: StageClock.now() - t0) }
        let frames = ConformerGPU.frames(melFrames: melFrames)
        var feats = [Float](repeating: 0, count: take.count * melFrames * mels)
        for (w, r) in take.enumerated() { feats.replaceSubrange((w * melFrames * mels)..<(w * melFrames * mels + r.feats.count), with: r.feats) }
        let windows = take.count, input = feats
        let melFrames = melFrames, width = width, n = take.map(\.n), keys = take.map(\.keys)
        let gpu = gpu
        let result: Result<[Float], Error> = watch { started in
            var out = [Float](repeating: 0, count: windows * frames * width)
            try input.withUnsafeBufferPointer { f in
                try out.withUnsafeMutableBufferPointer { o in
                    try gpu.encodeBatch(features: f.baseAddress!, melFrames: melFrames, n: n, keys: keys, out: o.baseAddress!, started: started)
                }
            }
            return out
        }
        switch result {
        case .success(let out):
            InferenceContext.runRecorder?.record(placement)
            WindowProof.note(windows, "\(device.backend).encoder")
            cond.lock()
            for (w, r) in take.enumerated() {
                let k = ConformerGPU.frames(melFrames: r.n)
                r.out = Array(out[(w * frames * width)..<(w * frames * width + k * width)])
                r.done = true
            }
            cond.unlock()
        case .failure(let error):
            cond.lock()
            fail(error)
            for r in take + pending { r.error = error; r.done = true }
            pending = []
            cond.unlock()
        }
    }

    /// The first failure turns the GPU off for the engine. Under cond's lock.
    private func fail(_ error: Error) {
        if failure == nil {
            failure = error
            Log.warning("The GPU (\(device.name)) failed (\(error)); the windows in flight go to the CPU kernels.", source: VozModel.id)
            failureHook?(self, error)
        }
    }

    /// `work` on a worker thread, watched: a stream that makes no progress for stallSeconds counts as hung, and its
    /// worker is left behind with its own buffers. Called without cond's lock.
    private func watch<T>(_ work: @escaping (_ started: @escaping (Int) -> Void) throws -> T) -> Result<T, Error> {
        let box = WatchBox<T>(), cond = cond, gpu = gpu
        workers.submit {
            // GPUOpen.using: no batch starts once the process is exiting, and the exit waits for one running.
            let r = Result { try GPUOpen.using { try work { s in cond.lock(); box.stream = s; cond.unlock() } } }
            cond.lock(); box.value = r; box.finished = true; cond.broadcast(); cond.unlock()
        }
        let limit = Self.stallSeconds
        cond.lock(); defer { cond.unlock() }
        var seen: UInt64?, since = Date()
        while !box.finished {
            cond.wait(until: Date(timeIntervalSinceNow: min(0.25, limit / 4)))
            if box.finished { break }
            let p = box.stream.map { gpu.progress(stream: $0) }
            if let p, p.count != seen { seen = p.count; since = Date(); continue }
            let still = -since.timeIntervalSinceNow
            if still >= limit { return .failure(GPUStalled(seconds: still, stage: p?.stage ?? "waiting for an idle stream")) }
        }
        return box.value ?? .failure(GPUStalled(seconds: 0, stage: "unknown"))
    }

    /// After the GPU is selected, on the open's own thread, once the slot has settled: the self-test's voiced signal
    /// through each stream no call has run on yet, for a device that sets a stream up on its first call
    /// (AntGPUWarming). The self-test sets up one stream; without this the first of many recordings side by side pay
    /// for the others (an RTX 5090's first pass of 960 short clips ran at 19,500x, later ones at 21,000x). A failure
    /// here is only logged: a real call that fails the same way turns the GPU off as usual.
    func warmUp() {
        guard GPUTestHooks.warm, transcriber != nil, failed == nil, let w = gpu as? AntGPUWarming else { return }
        let (audio, samples) = Self.voicedSignal()
        let t0 = Date()
        do {
            let n = try GPUOpen.using { try w.setUpIdleStreams(audio: audio, samples: samples) }
            if n > 0 {
                Log.info("\(device.name): \(n) more streams set up in \(Int(-t0.timeIntervalSinceNow * 1000))ms", source: VozModel.id)
            }
        } catch {
            Log.info("\(device.name): setting up the streams failed (\(error)); their first calls do it instead.", source: VozModel.id)
        }
    }

    // MARK: - Mel, encoder and decode on the device

    /// The device's own mel, encoder and decode, when the backend has them and the entry doesn't keep the decode on the
    /// CPU (GPUTestHooks.transcribe turns it off, for comparisons).
    var transcriber: (any AntGPUTranscribing)? {
        guard transcribes, let t = gpu as? any AntGPUTranscribing else { return nil }
        return t
    }
    let transcribes: Bool
    /// Which of the mel and the decode run on the device beside the encoder: both, unless GPUTestHooks.split keeps one on
    /// the CPU to measure what each step costs and gives.
    let split: GPUSplit
    var melOnly: Bool { split == .mel }
    /// The windows one recording sends a call (the entry's "transcribeBatch"): calls from recordings transcribed at the
    /// same time are gathered into one device call of up to the backend's maxWindows windows and poolRows rows.
    var batchWindows: Int { callWindows }
    let callWindows: Int
    /// The most encoder rows a gathered call carries, packed (the entry's "poolRows"), so a call stays a size the GPU
    /// turns around while the next one gathers.
    let poolRows: Int
    var depth: Int { gpu.streamCount }
    /// A window's encoder rows when the device packs it: its valid frames rounded up to 8, at most 188.
    static func packedRows(_ samples: Int) -> Int { min(188, ((min(1500, samples / 160 + 1) + 7) / 8 + 7) / 8 * 8) }

    /// Projections [w][frames][width] of windows the caller has already batched, from their audio through the device's
    /// mel and encoder (GPUTestHooks.split): window w is samples[w] floats of `span` from offset starts[w].
    func project(span: ArraySlice<Float>, starts: [Int], samples: [Int]) throws -> [[Float]] {
        cond.lock()
        while failure == nil, running >= gpu.streamCount { cond.wait() }
        if let f = failure { cond.unlock(); throw f }
        running += 1
        cond.unlock()
        defer { cond.lock(); running -= 1; cond.broadcast(); cond.unlock() }
        guard let t = transcriber else { throw AntGPUError.deviceLost(processWide: false) }
        let rows = samples.map { ConformerGPU.frames(melFrames: min(1500, $0 / 160 + 1)) }, width = width
        let result: Result<[Float], Error> = watch { _ in
            var out = [Float](repeating: 0, count: rows.reduce(0, +) * width)
            try span.withUnsafeBufferPointer { a in
                try out.withUnsafeMutableBufferPointer {
                    try t.encodeAudioBatch(audio: a.baseAddress!, count: a.count, starts: starts, samples: samples, out: $0.baseAddress!)
                }
            }
            return out
        }
        switch result {
        case .success(let out):
            WindowProof.note(samples.count, "\(device.backend).mel+encoder")
            var at = 0
            return rows.map { k in defer { at += k * width }; return Array(out[at..<(at + k * width)]) }
        case .failure(let error):
            cond.lock(); fail(error); cond.unlock()
            throw error
        }
    }

    /// Windows the caller has already batched (at most batchWindows): window w is samples[w] floats of `span` from offset
    /// starts[w]. Calls from recordings transcribed at the same time are gathered: a stream takes the oldest waiting calls
    /// whole, up to maxWindows windows and poolRows rows, as soon as no other stream is running or a full call is waiting,
    /// so a recording alone never waits for company and many keep the GPU busy with large calls. A window's tokens do not
    /// depend on what shares its call, so each caller gets exactly what it would get alone. The caller suspends while it
    /// waits: the calls run on the encoder's own threads, so a thousand transcriptions waiting hold no thread of the
    /// concurrency pool, and all of them can be in one call.
    func transcribe(span: ArraySlice<Float>, starts: [Int], samples: [Int]) async throws -> [AntGPUTokens] {
        try await withCheckedThrowingContinuation { c in enqueue(span: span, starts: starts, samples: samples) { c.resume(with: $0) } }
    }

    var isIdle: Bool { cond.lock(); defer { cond.unlock() }; return running == 0 && gathered.isEmpty && pending.isEmpty }

    /// A transcription side by side starts on the device, or ends: the gathered calls weigh against how many run.
    func transcriptionBegan() { cond.lock(); transcriptions += 1; cond.unlock() }
    func transcriptionEnded() {
        cond.lock()
        transcriptions -= 1
        if transcriptions == 0 { settled = 0 }
        cond.broadcast()
        cond.unlock()
    }

    // MARK: - Staging

    /// `span`, a whole recording, staged on a stream of its own when nothing else is on the device: the stream counts as
    /// running until the staging ends, so gathered calls wait for it or take another stream. The audio goes up on a
    /// worker thread, which holds `span` until it is copied.
    func stage(span: ArraySlice<Float>) -> DeviceStaging? {
        guard GPUTestHooks.stage, !melOnly, let t = transcriber as? any AntGPUStaging else { return nil }
        cond.lock()
        guard failure == nil, running == 0, gathered.isEmpty, pending.isEmpty else { cond.unlock(); return nil }
        running += 1
        cond.unlock()
        let stream: Int?
        do {
            stream = try GPUOpen.using { try t.beginStage(count: span.count) }
        } catch {
            stagingEnded(error)
            return nil
        }
        guard let stream else { stagingEnded(nil); return nil }
        let staged = Staged(encoder: self, staging: t, stream: stream)
        workers.submit { staged.upload(span) }
        return staged
    }

    /// A staging's stream back with the others. A failure turns the GPU off, and the calls waiting meanwhile get it.
    private func stagingEnded(_ error: Error?) {
        cond.lock()
        running -= 1
        var failed: [Gathered] = []
        if let error {
            fail(error)
            failed = gathered
            gathered = []; gatheredWindows = 0; gatheredRows = 0
            for q in pending { q.error = error; q.done = true }
            pending = []
        }
        cond.broadcast()
        cond.unlock()
        for g in failed { g.finish(.failure(error!)) }
    }

    /// One staging (DeviceStaging): the upload on a worker thread, the windows' mel on the caller's, then the call itself,
    /// watched as every other call is. The stream goes back once the upload has returned and transcribe or cancel came.
    private final class Staged: DeviceStaging, @unchecked Sendable {
        let encoder: GPUEncoder, staging: any AntGPUStaging, stream: Int
        private let lock = AntCondition()
        private var uploaded = false, taken = false, cancelled = false
        private var error: Error?

        init(encoder: GPUEncoder, staging: any AntGPUStaging, stream: Int) {
            self.encoder = encoder; self.staging = staging; self.stream = stream
        }

        func upload(_ span: ArraySlice<Float>) {
            let staging = staging, stream = stream
            let r = Result { try GPUOpen.using { try span.withUnsafeBufferPointer { try staging.stageAudio(stream: stream, audio: $0.baseAddress!) } } }
            lock.lock()
            uploaded = true
            if case .failure(let e) = r, error == nil { error = e }
            let release = cancelled, e = error
            lock.broadcast()
            lock.unlock()
            if release { end(e) }
        }

        func mel(first: Int, starts: [Int], samples: [Int]) {
            lock.lock(); let skip = error != nil || taken || cancelled; lock.unlock()
            if skip { return }
            do {
                try GPUOpen.using { try staging.stageMel(stream: stream, first: first, starts: starts, samples: samples) }
            } catch {
                lock.lock(); if self.error == nil { self.error = error }; lock.unlock()
            }
        }

        func transcribe(starts: [Int], samples: [Int]) async throws -> [AntGPUTokens] {
            if take() == false { throw AntGPUError.deviceLost(processWide: false) }
            return try await withCheckedThrowingContinuation { c in
                encoder.workers.submit { [self] in
                    lock.lock()
                    while !uploaded { lock.wait() }
                    let early = error
                    lock.unlock()
                    let t0 = StageClock.now()
                    let staging = staging, stream = stream
                    let r: Result<[AntGPUTokens], Error> = early.map { .failure($0) } ?? encoder.watch { started in
                        try staging.transcribeStaged(stream: stream, starts: starts, samples: samples, started: started)
                    }
                    StageClock.add("GPU mel, encoder and decode batches", seconds: StageClock.now() - t0)
                    var result = r
                    if case .success(let out) = r {
                        if out.count == samples.count {
                            InferenceContext.runRecorder?.record(encoder.placement)
                            WindowProof.note(samples.count, "\(encoder.device.backend).transcribe staged")
                        } else {
                            Log.warning("The GPU returned \(out.count) windows for \(samples.count).", source: VozModel.id)
                            result = .failure(AntGPUError.deviceLost(processWide: false))
                        }
                    }
                    if case .failure(let e) = result { end(e) } else { end(nil) }
                    c.resume(with: result)
                }
            }
        }

        /// Marks the staging taken by transcribe: false when transcribe or cancel came before.
        private func take() -> Bool {
            lock.lock(); defer { lock.unlock() }
            let first = !taken && !cancelled
            taken = true
            return first
        }

        func cancel() {
            lock.lock()
            if taken || cancelled { lock.unlock(); return }
            cancelled = true
            let release = uploaded, e = error
            lock.unlock()
            if release { end(e) }
        }

        private func end(_ error: Error?) {
            staging.endStage(stream: stream)
            encoder.stagingEnded(error)
        }
    }

    /// transcribe for a caller on a thread of its own, which it blocks until the tokens are back.
    func transcribeWaiting(span: ArraySlice<Float>, starts: [Int], samples: [Int]) throws -> [AntGPUTokens] {
        final class Box: @unchecked Sendable { var r: Result<[AntGPUTokens], Error>? }
        let box = Box(), cond = cond
        enqueue(span: span, starts: starts, samples: samples) { r in cond.lock(); box.r = r; cond.broadcast(); cond.unlock() }
        cond.lock()
        while box.r == nil { cond.wait() }
        cond.unlock()
        return try box.r!.get()
    }

    private func enqueue(span: ArraySlice<Float>, starts: [Int], samples: [Int],
                         finish: @escaping (Result<[AntGPUTokens], Error>) -> Void) {
        cond.lock()
        if let f = failure { cond.unlock(); finish(.failure(f)); return }
        let g = Gathered(span: span, starts: starts, samples: samples, finish: finish)
        gathered.append(g); gatheredWindows += samples.count; gatheredRows += g.rows
        if dispatching < gpu.streamCount {
            dispatching += 1
            workers.submit { [self] in dispatch() }
        }
        cond.broadcast()
        cond.unlock()
    }

    /// A dispatcher: takes the oldest gathered calls to a stream whenever none is running or a full call is waiting,
    /// until nothing is gathered.
    private func dispatch() {
        cond.lock()
        while !gathered.isEmpty {
            // Another stream joins once 64 windows are waiting, a full call is, a whole call of one long recording is,
            // or half the transcriptions in flight have a call waiting: the GPU keeps two calls going while the
            // transcriptions' host work feeds it. The last matters when fewer than 128 run side by side: with 64, a
            // call holding some of them leaves fewer than 64 windows to wait, and the calls ran one at a time. It
            // holds only once no more are in flight than when a call last went out: while a burst of transcriptions
            // is still starting, their first calls fill up as before, and the two streams stay staggered rather than
            // taking their calls in step.
            let enough = gatheredWindows >= min(gpu.maxWindows, 64) || gatheredRows >= poolRows
                || (gathered.first?.samples.count ?? 0) >= (GPUTestHooks.callWindows ?? callWindows)
                || (transcriptions > 0 && transcriptions <= settled && gathered.count * 2 >= transcriptions)
            if running >= gpu.streamCount || (running > 0 && !enough) { cond.wait(); continue }
            running += 1
            settled = max(settled, transcriptions)
            var take: [Gathered] = [], windows = 0, rows = 0
            while let g = gathered.first, take.isEmpty
                    || (windows + g.samples.count <= gpu.maxWindows && rows + g.rows <= poolRows) {
                take.append(g); windows += g.samples.count; rows += g.rows
                gathered.removeFirst()
            }
            gatheredWindows -= windows; gatheredRows -= rows
            cond.unlock()
            if StageClock.summed {
                let t = StageClock.now()
                StageClock.add("device: queued before a call (summed over transcriptions)", seconds: take.reduce(0) { $0 + t - $1.enqueued })
                StageClock.add("device: calls (count, as ms)", seconds: 0.001)
                StageClock.add("device: windows (count, as ms)", seconds: Double(windows) * 0.001)
                StageClock.add("device: rows (count, as ms)", seconds: Double(rows) * 0.001)
            }
            let result = run(take)
            cond.lock()
            running -= 1
            var done: [(Gathered, Result<[AntGPUTokens], Error>)] = []
            switch result {
            case .success(let out):
                var at = 0
                for g in take { done.append((g, .success(Array(out[at..<(at + g.samples.count)])))); at += g.samples.count }
            case .failure(let error):
                fail(error)
                for g in take + gathered { done.append((g, .failure(error))) }
                gathered = []; gatheredWindows = 0; gatheredRows = 0
                for q in pending { q.error = error; q.done = true }
                pending = []
            }
            cond.broadcast()
            cond.unlock()
            for (g, r) in done { g.finish(r) }
            cond.lock()
        }
        dispatching -= 1
        cond.broadcast()
        cond.unlock()
    }

    /// Host work of side-by-side transcriptions, on as many threads as the CPUs this process may use (CPUProfile.cpus:
    /// the cgroup quota, the affinity mask and the processors, the least of them).
    let hostExecutor: AnyObject? = HostExecutor(threads: GPUTestHooks.hostThreads ?? CPUProfile.current.cpus)

    /// Device calls that carried more than one transcribe call, in this process: for tests.
    nonisolated(unsafe) static var gatheredCalls = 0
    static let countLock = AntLock()

    /// One device call for `take`, watched: a single call's span as it came, several calls' windows each from its own
    /// memory. Called without cond's lock.
    private func run(_ take: [Gathered]) -> Result<[AntGPUTokens], Error> {
        let t0 = StageClock.now()
        defer { StageClock.add("GPU mel, encoder and decode batches", seconds: StageClock.now() - t0) }
        guard let t = transcriber else { return .failure(AntGPUError.deviceLost(processWide: false)) }
        let windows = take.reduce(0) { $0 + $1.samples.count }
        let result: Result<[AntGPUTokens], Error> = watch { started in
            if take.count == 1 {
                let g = take[0]
                return try g.span.withUnsafeBufferPointer { a in
                    try t.transcribeBatch(audio: a.baseAddress!, count: a.count, starts: g.starts, samples: g.samples, started: started)
                }
            }
            var pointers: [UnsafePointer<Float>] = [], samples: [Int] = []
            pointers.reserveCapacity(windows); samples.reserveCapacity(windows)
            // Every span pinned for the call: one withUnsafeBufferPointer a gathered call, nested.
            func pin(_ i: Int) throws -> [AntGPUTokens] {
                if i == take.count { return try t.transcribeWindows(pointers, samples: samples, started: started) }
                let g = take[i]
                return try g.span.withUnsafeBufferPointer { a in
                    for (s, n) in zip(g.starts, g.samples) { pointers.append(a.baseAddress! + s); samples.append(n) }
                    return try pin(i + 1)
                }
            }
            return try pin(0)
        }
        switch result {
        case .success(let out) where out.count == windows:
            InferenceContext.runRecorder?.record(placement)
            WindowProof.note(windows, "\(device.backend).transcribe")
            if take.count > 1 {
                WindowProof.note(take.count, "\(device.backend).gathered calls")
                Self.countLock.withLock { Self.gatheredCalls += 1 }
            }
            return .success(out)
        case .success(let out):
            Log.warning("The GPU returned \(out.count) windows for \(windows).", source: VozModel.id)
            return .failure(AntGPUError.deviceLost(processWide: false))
        case .failure(let error):
            return .failure(error)
        }
    }
}

/// The GPU a policy picks, opened on a background thread: its device, the pipelines the driver compiles (minutes on
/// some compilers), the weights and the self-test. Until it settles, the GPU's slots go to the CPU kernels, so no
/// transcription waits on a compiler, unless the walk can land on an approximate entry: then the first window waits
/// for it (awaitSelection), so the same audio gives the same transcript whether the open took one second or ten. An
/// entry that fails at run time sends the walk on from the entry after it (failed), the CPU kernels taking the
/// windows meanwhile.
final class GPUSlot: @unchecked Sendable {
    /// The device and the policy's layout, fixed before the GPU opens.
    let device: RuntimeDevice

    let slots: Int, cpuSlots: Int
    let cpuEvery: Int?
    let decodeBeside: Bool?
    private let cond = AntCondition()
    private var opened: (GPUEncoder, GPUDecode?)?
    private var picked: (entry: String, deviceClass: String?)?
    private var settled = false
    private var reportedSlow = false, reportedLate = false
    private var walkStarted = Date()
    /// Whether the walk in progress can land on an approximate entry, whose output isn't the CPU kernels'.
    private var waitsForSelection = false
    /// The plan's GPU entries in the walk's order.
    private var order: [RuntimePolicy.Entry] = []
    private var walk: ((_ after: String?) -> (GPUEncoder, GPUDecode?)?)?
    /// Told when the entry `entry` fails at run time, before the walk goes on.
    var onRuntimeFailure: ((_ entry: String, _ error: Error) -> Void)?
    /// Whether a memory warning closed the encoder, and when the walk may run again.
    private var memoryClosed = false
    private var reopenAt: Date?

    init(device: RuntimeDevice, slots: Int, cpuSlots: Int, cpuEvery: Int?, decodeBeside: Bool?) {
        self.device = device; self.slots = slots; self.cpuSlots = cpuSlots; self.cpuEvery = cpuEvery; self.decodeBeside = decodeBeside
    }

    /// When the walk in progress, or the last one, started.
    var started: Date { cond.lock(); defer { cond.unlock() }; return walkStarted }

    /// The encoder once it opened and passed its self-test; nil before, while a walk after a failure runs, and for good
    /// when no entry is left.
    var encoder: GPUEncoder? { cond.lock(); defer { cond.unlock() }; return opened?.0 }
    var decoder: GPUDecode? { cond.lock(); defer { cond.unlock() }; return opened?.1 }
    var isSettled: Bool { cond.lock(); defer { cond.unlock() }; return settled }
    /// Whether a memory warning closed the encoder and it hasn't opened again since.
    var closedOnMemoryWarning: Bool { cond.lock(); defer { cond.unlock() }; return memoryClosed }

    /// The system's memory warning: drops the encoder and the decoder, whose device memory goes with their last
    /// reference, once the windows in flight end. The CPU kernels encode from the next window on, until
    /// `reopenIfDue` opens the GPU again. False, and nothing changes, while a walk runs or when no GPU is open.
    @discardableResult
    func memoryWarning(now: Date) -> Bool {
        cond.lock(); defer { cond.unlock() }
        guard settled, opened != nil else { return false }
        opened = nil
        memoryClosed = true
        reopenAt = now.addingTimeInterval(VozMemory.reopenInterval)
        return true
    }

    /// Walks the policy's entries again, open and self-test, when a memory warning closed the encoder and
    /// `VozMemory.reopenInterval` has passed since, or since the last walk that didn't open one. The CPU kernels encode
    /// while it runs.
    func reopenIfDue(now: Date) {
        cond.lock()
        guard memoryClosed, settled, let at = reopenAt, now >= at, walk != nil else { cond.unlock(); return }
        reopenAt = now.addingTimeInterval(VozMemory.reopenInterval)
        cond.unlock()
        Log.info("The GPU (\(device.name)) opens again after a memory warning", source: VozModel.id)
        run(after: nil)
    }
    /// The entry that passed selection and its device class, once the encoder is open.
    var entry: (entry: String, deviceClass: String?)? { cond.lock(); defer { cond.unlock() }; return opened == nil ? nil : picked }

    /// Called by the open once selection kept `entry` on the device's class, before the open settles.
    func picked(_ entry: String, deviceClass: String?) { cond.lock(); picked = (entry, deviceClass); cond.unlock() }

    /// Runs `walk` over `order` on its own thread; its result, nil when the GPU stays off, settles the slot. `walk` takes
    /// the entry to start after: nil the first time, a failed entry's id after that.
    func start(order: [RuntimePolicy.Entry], _ walk: @escaping (_ after: String?) -> (GPUEncoder, GPUDecode?)?) {
        cond.lock(); self.order = order; self.walk = walk; cond.unlock()
        run(after: nil)
    }

    /// Whether a walk starting after `after` can land on an entry whose transcripts aren't the CPU kernels': an
    /// approximate one, or one that decodes on the GPU (fp16 weights).
    static func approximate(after: String?, in order: [RuntimePolicy.Entry]) -> Bool {
        let rest = after.flatMap { a in order.firstIndex { $0.id == a }.map { Array(order[($0 + 1)...]) } } ?? order
        return rest.contains { !$0.backend.isCPU && ($0.numerics == .approximate || $0.layout.decode == "gpu") }
    }

    private func run(after: String?) {
        cond.lock()
        opened = nil; settled = false; reportedSlow = false; reportedLate = false
        walkStarted = Date()
        waitsForSelection = Self.approximate(after: after, in: order)
        let walk = walk
        cond.unlock()
        GPUOpen.began(self)
        antDetach { [self] in
            let result = walk?(after)
            result?.0.onFailure = { [weak self] g, error in self?.failed(g, error) }
            cond.lock()
            opened = result
            settled = true
            if result != nil { memoryClosed = false; reopenAt = nil }
            cond.broadcast()
            cond.unlock()
            // Settled first: the streams are set up beside the first transcription, never ahead of it.
            result?.0.warmUp()
            GPUOpen.ended(self)
        }
    }

    /// `g` failed at run time: the walk goes on from the entry after its own, as it would have from a failed open, and
    /// the CPU kernels take the windows until it settles. Nothing when `g` isn't the slot's encoder now.
    /// Called under `g`'s lock: takes only this slot's own, and leaves the log and the walk to other threads.
    func failed(_ g: GPUEncoder, _ error: Error) {
        cond.lock()
        guard let o = opened, o.0 === g, let entry = picked?.entry else { cond.unlock(); return }
        cond.unlock()
        if let report = onRuntimeFailure { antDetach { report(entry, error) } }
        if GPUOpen.isExiting {
            cond.lock(); opened = nil; settled = true; cond.broadcast(); cond.unlock()
            return
        }
        run(after: entry)
    }

    /// Waits up to `seconds` for the open to settle.
    @discardableResult
    func wait(seconds: Double) -> Bool {
        let until = Date(timeIntervalSinceNow: seconds)
        cond.lock(); defer { cond.unlock() }
        while !settled, cond.wait(until: until) {}
        return settled
    }

    /// Before a window goes anywhere: while a walk that can land on an approximate entry runs, waits for it to settle, up
    /// to GPUOpen.waitSeconds from the walk's start, so no window of a recording goes to the CPU kernels only because the
    /// GPU was slow to open. A walk of exact entries (the CPU kernels' bits) doesn't wait: the CPU kernels encode
    /// meanwhile and give the same output. Past the bound the windows go to the CPU kernels, logged once.
    func awaitSelection() {
        cond.lock()
        guard !settled, waitsForSelection else { cond.unlock(); return }
        let until = walkStarted.addingTimeInterval(GPUOpen.waitSeconds)
        while !settled, cond.wait(until: until) {}
        let late = !settled && !reportedLate
        if late { reportedLate = true }
        cond.unlock()
        if late {
            Log.warning("The GPU (\(device.name)) isn't selected after \(Int(GPUOpen.waitSeconds))s (\(GPUOpen.stage())); the CPU kernels "
                        + "encode until it is, so this recording's windows may differ from a run where the GPU opened in time.",
                        source: VozModel.id)
        }
    }

    /// Once, when a window goes to the CPU kernels because the GPU has been opening for longer than GPUOpen.seconds:
    /// what the open is doing, the module it compiles when that is the holdup.
    func noteStillOpening() {
        cond.lock()
        guard !settled, !reportedSlow, -walkStarted.timeIntervalSinceNow >= GPUOpen.seconds else { cond.unlock(); return }
        reportedSlow = true
        cond.unlock()
        Log.info("The GPU (\(device.name)) isn't open after \(Int(GPUOpen.seconds))s (\(GPUOpen.stage())); the CPU kernels encode meanwhile.",
                 source: VozModel.id)
    }
}

/// Process-wide state of the background opens: the cache directory, and the opens still running.
enum GPUOpen {
    /// How long an open may run before it is logged, and before later engines stop starting opens of their own beside
    /// it: VOZ_GPU_OPEN_SECONDS, else 20s.
    nonisolated(unsafe) static var seconds: Double =
        ProcessInfo.processInfo.environment["VOZ_GPU_OPEN_SECONDS"].flatMap(Double.init).flatMap { $0 > 0 ? $0 : nil } ?? 20
    /// How long a window waits for a walk that can land on an approximate entry (GPUSlot.awaitSelection), from the
    /// walk's start: VOZ_GPU_WAIT_SECONDS, else the open's own deadline, `seconds`.
    nonisolated(unsafe) static var waitSeconds: Double = waitSet ?? seconds
    /// VOZ_GPU_WAIT_SECONDS, when set: a new engine then waits that long for its GPU at load, whatever the entry, for
    /// benchmarks and tests that measure the GPU itself.
    static let waitSet: Double? =
        ProcessInfo.processInfo.environment["VOZ_GPU_WAIT_SECONDS"].flatMap(Double.init).flatMap { $0 > 0 ? $0 : nil }
    /// The app's cache directory on Android (Voz's cacheRoot), where the compiled pipelines go.
    nonisolated(unsafe) static var appCacheRoot: String?
    private static let lock = AntLock()
    nonisolated(unsafe) private static var running: [ObjectIdentifier: Date] = [:]
    nonisolated(unsafe) private static var cacheSet = false

    nonisolated(unsafe) private static var exiting = false
    nonisolated(unsafe) private static var exitHandlerSet = false
    /// GPU batches and decodes running now.
    nonisolated(unsafe) private static var inUse = 0

    static func began(_ slot: GPUSlot) { began(ObjectIdentifier(slot), at: slot.started) }
    static func began(_ id: ObjectIdentifier, at started: Date) { lock.withLock { running[id] = started } }

    /// The Vulkan compiler's load, once a process, from the first prepareExit that found a Vulkan device.
    nonisolated(unsafe) private static var compilerLoad: GuardedDriverCall?

    /// Before the first open, on the loading thread: the exit handler goes in, then the Vulkan driver loads its shader
    /// compiler with one small build (ag_load_compiler), so the compiler's own exit handlers are in before ours.
    /// CAntGPU registers ours again after each later build (not on Windows, where a driver's handlers run at its unload),
    /// so it runs before any handler a build adds, and an app that quits during an open waits for the build in progress
    /// instead of tearing the compiler down under it.
    ///
    /// The load makes a device and builds a shader, so it runs as an open does (loadCompiler): on its own thread, under
    /// the crash guard's marker, tracked so the exit waits for it. This thread waits up to `seconds` for it, so in the
    /// usual case it is done before any open starts. Returns whether the Vulkan device may open: false while the load
    /// still runs, and when the crash guard blocked it.
    @discardableResult
    static func prepareExit(devices: [AntGPUDeviceInfo], guardian: RuntimeCrashGuard?, seconds: Double) -> Bool {
        let first = lock.withLock { () -> Bool in
            defer { exitHandlerSet = true }
            return !exitHandlerSet
        }
        if first {
            ag_set_exit_handler { GPUOpen.processExiting() }
            // While an open only compiles shaders its crash marker says so: a launch killed then counts toward the crash
            // guard's higher bar for compiles, not the two-in-a-row one for device creation, weights and the self-test.
            ag_set_stage_hook { stage in
                let compiling = stage.map { strcmp($0, "compiling") == 0 } ?? false
                RuntimeCrashGuard.stage(compiling ? RuntimeCrashGuard.compileStage : nil)
            }
            if let vulkan = devices.first(where: { $0.backend == VulkanRuntime.id }) {
                let load = loadCompiler(device: vulkan, guardian: guardian) {
                    guard let d = (try? GPUDevice.list().get())?.first(where: { VulkanRuntime.info($0) == vulkan }) else { return }
                    _ = ag_load_compiler(Int32(d.index))
                }
                lock.withLock { compilerLoad = load ?? GuardedDriverCall.blocked }
            }
        }
        return vulkanReady(waiting: seconds)
    }

    /// Whether the Vulkan device may open, after waiting up to `seconds`: the compiler's load ended or never started.
    static func vulkanReady(waiting seconds: Double = 0) -> Bool {
        guard let load = lock.withLock({ compilerLoad }) else { return true }
        return load.wait(seconds: seconds)
    }

    /// `body`, a driver call that makes `device` and builds on it, run on its own thread under `guardian`'s marker for
    /// the device and tracked as an open: the exit waits for it, and a later engine sees it running. Its return clears
    /// only the compile-stage count, as an open's does: the rest waits for the entry's self-test. Nil, with `body`
    /// never run, when the crash guard has blocked the device (it crashed there in two launches in a row).
    static func loadCompiler(device: RuntimeDevice, guardian: RuntimeCrashGuard?,
                             _ body: @escaping () -> Void) -> GuardedDriverCall? {
        if let guardian, guardian.recover().contains(where: { $0.covers(device) }) { return nil }
        return GuardedDriverCall { if let guardian { guardian.guarding(.init(device), clears: .compile, body) } else { body() } }
    }

    /// The GPU decoder's open, `body`: its pipelines are built here, on first use, so it runs under `guardian`'s marker
    /// for `device` as the encoder's open does, and a driver that crashes building them costs a launch, not every launch.
    static func openDecoder<T>(device: RuntimeDevice, guardian: RuntimeCrashGuard?, _ body: () -> T) -> T {
        guard let guardian else { return body() }
        return guardian.guarding(.init(device), body)
    }

    static func ended(_ slot: GPUSlot) { ended(ObjectIdentifier(slot)) }
    static func ended(_ id: ObjectIdentifier) { lock.withLock { running[id] = nil } }

    /// Whether the process is exiting: an open stops at its next step.
    static var isExiting: Bool { lock.withLock { exiting } }

    /// Runs `body`, a GPU batch or decode, unless the process is exiting; the exit waits for it.
    static func using<T>(_ body: () throws -> T) throws -> T {
        try lock.withLock {
            if exiting { throw Exiting() }
            inUse += 1
        }
        defer { lock.withLock { inUse -= 1 } }
        return try body()
    }

    /// At exit, before the driver's own exit handlers tear down its shader compiler and the rest of its state: every
    /// open stops before its next pipeline build or self-test, no new GPU batch starts, and the exit waits for the
    /// opens and batches still running. A driver call running when the driver's handlers ran crashed the process
    /// (NVIDIA's, in libnvidia-eglcore). The wait is bounded by `exitSeconds`, so a driver call that hangs doesn't hang
    /// the exit. Runs once, however often it was registered.
    static func processExiting() {
        let first = lock.withLock { () -> Bool in
            defer { exiting = true }
            return !exiting
        }
        guard first else { return }
        ag_quit()
        waitForAll(seconds: exitSeconds)
    }
    static let exitSeconds = 10.0

    /// What an open throws once the process is exiting.
    struct Exiting: RuntimeLoggableError {
        var description: String { "the process is exiting" }
    }

    /// What a Vulkan entry's open throws while the compiler's load hasn't ended, or when the crash guard blocked it.
    struct CompilerNotLoaded: RuntimeLoggableError {
        var description: String { "the Vulkan compiler didn't load" }
    }

    /// Why a new engine shouldn't open the GPU: an earlier open has run past `seconds`, likely stuck in the driver.
    static var unusable: String? {
        let oldest = lock.withLock { running.values.min() }
        guard let oldest, -oldest.timeIntervalSinceNow >= seconds else { return nil }
        return "an earlier GPU open has run for \(Int(-oldest.timeIntervalSinceNow))s (\(stage()))"
    }

    /// What the latest open is doing.
    static func stage() -> String {
        let s = String(cString: ag_open_stage())
        return s == "compiling" ? "compiling \(String(cString: ag_open_module()))" : s
    }

    /// Waits up to `seconds` for every open and GPU batch to end; true when none is left.
    @discardableResult
    static func waitForAll(seconds: Double) -> Bool {
        let until = Date(timeIntervalSinceNow: seconds), nap = AntCondition()
        while lock.withLock({ !running.isEmpty || inUse > 0 }) {
            if Date() >= until { return false }
            nap.lock()
            nap.wait(until: Date(timeIntervalSinceNow: 0.05))
            nap.unlock()
        }
        return true
    }

    /// The driver's compiled pipelines are kept in VOZ_GPU_CACHE_DIR, else the app's cache directory on Android, else
    /// the user's cache directory, so a later launch doesn't compile them again.
    static func setCacheDirectory() {
        lock.lock(); defer { lock.unlock() }
        if cacheSet { return }
        cacheSet = true
        let env = ProcessInfo.processInfo.environment["VOZ_GPU_CACHE_DIR"].flatMap { $0.isEmpty ? nil : $0 }
        let base = env.map { URL(fileURLWithPath: $0) }
            ?? appCacheRoot.map { URL(fileURLWithPath: $0).appendingPathComponent("desertant-antgpu") }
            ?? FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first?.appendingPathComponent("desertant-antgpu")
        guard let dir = base, (try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)) != nil else { return }
        ag_set_cache_dir(dir.path)
    }
}

/// A driver call made for the loading thread on a thread of its own and tracked as a GPU open (GPUOpen.began), so the
/// exit waits for it; the caller waits as long as it chooses, and a call that hangs is left running.
final class GuardedDriverCall: @unchecked Sendable {
    let started = Date()
    private let cond = AntCondition()
    private var done = false
    /// The call never ran: the crash guard blocked its device.
    private let refused: Bool

    /// A call that was never made and never ends.
    static let blocked = GuardedDriverCall(refused: true)

    private init(refused: Bool) { self.refused = refused }

    init(_ body: @escaping () -> Void) {
        refused = false
        let id = ObjectIdentifier(self)
        GPUOpen.began(id, at: started)
        antDetach { [self] in
            body()
            cond.lock(); done = true; cond.broadcast(); cond.unlock()
            GPUOpen.ended(id)
        }
    }

    /// Whether the call ended, after waiting up to `seconds`; false at once for a call never made.
    func wait(seconds: Double) -> Bool {
        if refused { return false }
        let until = Date(timeIntervalSinceNow: seconds)
        cond.lock(); defer { cond.unlock() }
        while !done, cond.wait(until: until) {}
        return done
    }
}

/// Device-only pipelines for Voz's transcriptions side by side, taken and given back under a lock of their own, so a
/// transcription on the device never enters Voz's actor: the first one opens the lane from the actor, with a pipeline
/// to make siblings of; the lane closes for good when a run meets a window the device can't take, or Voz moves to
/// another runtime.
final class BesideLane: @unchecked Sendable {
    private let lock = AntLock()
    private var template: Pipeline?
    private var idle: [Pipeline] = []
    private var closed = false
    private var load: RuntimeLoad?
    private var entry: String?, deviceClass: String?
    private var placed: String?

    /// Opens the lane on `pipeline`'s engine unless it closed; false when it's closed.
    func open(from pipeline: Pipeline, load: RuntimeLoad?) -> Bool {
        lock.withLock {
            if closed { return false }
            if template == nil {
                template = pipeline.sibling(); self.load = load
                entry = pipeline.engine.loadEntry; deviceClass = pipeline.engine.loadDeviceClass
            }
            return true
        }
    }
    /// An idle device-only pipeline, or a new one; nil when the lane isn't open or the device stopped transcribing.
    func take() -> Pipeline? {
        lock.lock()
        guard !closed, let t = template, t.transcribesOnDevice else { lock.unlock(); return nil }
        if let p = idle.popLast() { lock.unlock(); return p }
        lock.unlock()
        return t.sibling()
    }
    func give(_ p: Pipeline) { lock.withLock { if !closed { idle.append(p) } } }
    /// Drops the idle pipelines and the template, and their buffers, without closing the lane: the next transcription on
    /// the device opens it again.
    func trim() { lock.withLock { template = nil; idle = [] } }
    func close() { lock.withLock { closed = true; template = nil; idle = [] } }
    /// A run finished, for the load's row in the outcome log.
    func ran() {
        let (l, e, d) = lock.withLock { (load, entry, deviceClass) }
        l?.ran(entry: e, deviceClass: d)
    }
    /// Where the last transcription encoded its windows (Voz.windowPlacements), from either path.
    var placements: String? {
        get { lock.withLock { placed } }
        set { lock.withLock { placed = newValue } }
    }
}

/// A TaskExecutor on a fixed set of threads: the jobs of the tasks that prefer it run there, first in, first out. Its
/// owner closes it: the threads then finish the queue and end, and a job that comes later runs on a thread of its own.
final class HostExecutor: TaskExecutor, @unchecked Sendable {
    private let cond = AntCondition()
    private var jobs: [UnownedJob] = []
    private var head = 0
    private var closed = false
    private var live = 0
    init(threads: Int) {
        live = max(1, threads)
        for _ in 0..<live { antDetach { [self] in loop() } }
    }
    func enqueue(_ job: consuming ExecutorJob) {
        let j = UnownedJob(job)
        cond.lock()
        jobs.append(j)
        let late = closed
        if late { live += 1 }
        cond.signal()
        cond.unlock()
        if late { antDetach { [self] in loop() } }
    }
    func close() { cond.lock(); closed = true; cond.broadcast(); cond.unlock() }
    /// The threads still running: for tests.
    var threads: Int { cond.lock(); defer { cond.unlock() }; return live }
    private func loop() {
        while true {
            cond.lock()
            while head == jobs.count && !closed { cond.wait() }
            if head == jobs.count { live -= 1; cond.unlock(); return }
            let j = jobs[head]; head += 1
            if head > 4096, head * 2 > jobs.count { jobs.removeFirst(head); head = 0 }
            cond.unlock()
            j.runSynchronously(on: asUnownedTaskExecutor())
        }
    }
}

/// A watched batch's result and stream, shared by the worker and the watcher under the encoder's lock.
private final class WatchBox<T>: @unchecked Sendable {
    var value: Result<T, Error>?
    var stream: Int?
    var finished = false
}

/// A GPU batch that made no progress for `seconds`: the device or its driver hung while `stage`.
struct GPUStalled: RuntimeLoggableError {
    let seconds: Double, stage: String
    var description: String { "no progress for \(Int(seconds.rounded()))s while \(stage)" }
}

/// Long-lived threads for the GPU's batches: Android starts a new thread with no load history, which can put it on a
/// small core. A thread that hangs in the driver stays out of the pool.
final class AntWorkers: @unchecked Sendable {
    private let cond = AntCondition()
    private var jobs: [() -> Void] = []
    private var waiting = 0
    private var closed = false

    func submit(_ body: @escaping () -> Void) {
        cond.lock()
        jobs.append(body)
        let spawn = waiting < jobs.count
        cond.broadcast()
        cond.unlock()
        if spawn { antDetach { [self] in loop() } }
    }

    /// Idle threads end, and busy ones once their job is done.
    func close() { cond.lock(); closed = true; cond.broadcast(); cond.unlock() }

    // One read of `jobs` a turn: the waiting loop nested in this one, with a second read after it, crashes the Swift
    // 6.4.1 SIL verifier at -O (Windows CI's assert toolchain: "inconsistent active-operations sets").
    private func loop() {
        cond.lock()
        while true {
            if jobs.isEmpty {
                if closed { break }
                waiting += 1; cond.wait(); waiting -= 1
                continue
            }
            let job = jobs.removeFirst()
            cond.unlock()
            job()
            cond.lock()
        }
        cond.unlock()
    }
}

private final class DetachedBody: @unchecked Sendable { let body: () -> Void; init(_ body: @escaping () -> Void) { self.body = body } }

#if os(Android)

/// Runs `body` on a new detached thread: FoundationEssentials has no Thread.
func antDetach(_ body: @escaping () -> Void) {
    let arg = Unmanaged.passRetained(DetachedBody(body)).toOpaque()
    var t = pthread_t()
    let rc = pthread_create(&t, nil, { p in
        Unmanaged<DetachedBody>.fromOpaque(p!).takeRetainedValue().body()
        return nil
    }, arg)
    if rc == 0 { pthread_detach(t) } else { Unmanaged<DetachedBody>.fromOpaque(arg).takeRetainedValue().body() }
}
#else
/// Runs `body` on a new detached thread.
func antDetach(_ body: @escaping () -> Void) {
    let b = DetachedBody(body)
    Thread.detachNewThread { b.body() }
}
#endif

/// CUDA's greedy decode alone, of projections the CPU path holds (GPUTestHooks.split decode: the Ant Kernels' mel on the CPU,
/// the encoder and the decode on the GPU).
final class CUDADecode: DeviceDecoder, @unchecked Sendable {
    let t: any AntGPUTranscribing
    let width: Int, batch: Int
    init(_ t: any AntGPUTranscribing, width: Int, batch: Int) { self.t = t; self.width = width; self.batch = batch }

    func decode(projections: UnsafePointer<Element>, frames: Int, valid: [Int], blank: Int, durations: [Int]) throws
        -> (tokens: [[Int]], frames: [[Int]], ends: [[Int]]) {
        var tok = [[Int]](), frm = [[Int]](), end = [[Int]]()
        var w0 = 0
        while w0 < valid.count {
            let n = min(batch, valid.count - w0), v = Array(valid[w0..<(w0 + n)])
            var packed = [Float](repeating: 0, count: v.reduce(0, +) * width)
            var at = 0
            for (i, k) in v.enumerated() {
                let base = projections + (w0 + i) * width * frames
                for f in 0..<k { for d in 0..<width { packed[at + f * width + d] = Float(base[d * frames + f]) } }
                at += k * width
            }
            let r = try packed.withUnsafeBufferPointer { try t.decodeBatch(projections: $0.baseAddress!, valid: v) }
            for x in r { tok.append(x.tokens); frm.append(x.frames); end.append(zip(x.frames, x.durations).map { $0 + $1 }) }
            WindowProof.note(n, "cuda.decode")
            w0 += n
        }
        return (tok, frm, end)
    }
}

/// The greedy decode on the GPU beside its encoder (DecoderGPU), for groups decoded without a vocabulary bias. Not
/// bit-exact to the CPU kernels' step: fp16 weights, fp32 sums.
final class GPUDecode: DeviceDecoder, @unchecked Sendable {
    let decoder: DecoderGPU
    private let lock = AntLock()

    init(decoder: DecoderGPU) { self.decoder = decoder }

    /// nil unless the policy picks the GPU decode and it opens; the reason is logged.
    static func open(gpu: GPUEncoder, directory: URL, configuration c: Configuration) -> GPUDecode? {
        // The GPU decode runs on the Vulkan encoder's device.
        guard gpu.decodeOnGPU, let vulkan = gpu.gpu as? ConformerGPU else { return nil }
        do {
            let url = directory.appendingPathComponent("embedding.f16")
            let bytes = try Data(contentsOf: url)
            let rows = c.vocabSize + 1 + c.durations.count, vocab = c.vocabSize + 1
            guard bytes.count == vocab * c.predHidden * 2 else {
                throw VozError.invalidModel("embedding.f16 has \(bytes.count) bytes, expected \(vocab * c.predHidden * 2)")
            }
            let d = try bytes.withUnsafeBytes { b in
                try DecoderGPU(gpu: vulkan, embedding: b.bindMemory(to: UInt16.self).baseAddress!, rows: rows, vocab: vocab,
                               maxWindows: 64, maxTokens: 1024, lanes: 32)
            }
            Log.info("The GPU (\(gpu.device.name)) decodes, fp16 weights, not bit-exact to the CPU kernels.", source: VozModel.id)
            return GPUDecode(decoder: d)
        } catch {
            Log.warning("The GPU decode did not open (\(error)), so the CPU decodes.", source: VozModel.id)
            return nil
        }
    }

    func decode(projections: UnsafePointer<Element>, frames: Int, valid: [Int], blank: Int, durations: [Int]) throws
        -> (tokens: [[Int]], frames: [[Int]], ends: [[Int]]) {
        lock.lock(); defer { lock.unlock() }
        let t0 = StageClock.now()
        defer { StageClock.add("GPU decode", seconds: StageClock.now() - t0) }
        var t = [[Int]](), f = [[Int]](), e = [[Int]]()
        // At most maxWindows a call.
        var w0 = 0
        try GPUOpen.using {
            while w0 < valid.count {
                let n = min(decoder.maxWindows, valid.count - w0)
                let r = try decoder.decode(projections: projections + w0 * decoder.hidden * frames, frames: frames,
                                           valid: Array(valid[w0..<(w0 + n)]), blank: blank, durations: durations)
                t += r.tokens; f += r.frames; e += r.ends
                w0 += n
            }
        }
        return (t, f, e)
    }
}

/// Voz's featurizer in plain arithmetic, for the GPU mel's self-test: NeMo's at 16kHz (the Ant Kernels' mel), a window
/// shorter than 15s, so its tail is zeros. Centered STFT (n_fft 512, a symmetric Hann of 400, hop 160) of the
/// preemphasized signal (0.97), power, 128 Slaney mel bins up to 8kHz scaled by 4096, log with a guard of 2^-12, and

/// each bin normalized over the frames that hold audio (mean, the n - 1 standard deviation plus 1e-5). Slow: a DFT a
/// frame, for a few seconds of audio.
enum ReferenceMel {
    /// Features [frames][128] and the frame count, samples / 160 + 1.
    static func features(_ x: [Float]) -> (feats: [Float], frames: Int) {
        let n = x.count, frames = min(1500, n / 160 + 1)
        // The preemphasis runs on the padded signal, so the sample after the last one is -0.97 times it.
        var y = [Double](repeating: 0, count: n + 1)
        for i in 0...n { y[i] = (i < n ? Double(x[i]) : 0) - (i > 0 ? Double(Float(0.97)) * Double(x[i - 1]) : 0) }
        var w = [Double](repeating: 0, count: 512)
        for k in 0..<400 { w[56 + k] = 0.5 - 0.5 * cos(2 * Double.pi * Double(k) / 399) }
        let fb = filterbank()
        var logmel = [Double](repeating: 0, count: frames * 128)
        var power = [Double](repeating: 0, count: 257)
        for t in 0..<frames {
            for q in 0..<257 {
                var re = 0.0, im = 0.0
                for s in 56..<456 {
                    let k = t * 160 + s - 256
                    guard k >= 0, k <= n else { continue }
                    let ph = 2 * Double.pi * Double((q * s) % 512) / 512
                    re += w[s] * y[k] * cos(ph); im -= w[s] * y[k] * sin(ph)
                }
                power[q] = re * re + im * im
            }
            for m in 0..<128 {
                var acc = 0.0
                for q in 0..<257 { acc += fb[m * 257 + q] * power[q] }
                logmel[t * 128 + m] = log(acc + 1.0 / 4096)
            }
        }
        var out = [Float](repeating: 0, count: frames * 128)
        for m in 0..<128 {
            var mu = 0.0
            for t in 0..<frames { mu += logmel[t * 128 + m] }
            mu /= Double(frames)
            var q = 0.0
            for t in 0..<frames { let d = logmel[t * 128 + m] - mu; q += d * d }
            let sd = (q / Double(max(1, frames - 1))).squareRoot() + 1e-5
            for t in 0..<frames { out[t * 128 + m] = Float((logmel[t * 128 + m] - mu) / sd) }
        }
        return (out, frames)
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
}

/// A small deterministic generator for the self-test's noise.
struct SplitMix {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return z ^ (z >> 31)
    }
    mutating func unit() -> Double { Double(next() >> 11) / Double(1 << 53) }
}

/// The entry's "numerics" option, AG_FAST=1 or 0 overriding it: true for the fast path. A catalog entry sets "fast" only
/// with check-mode evidence of 0 mismatching ops on its class's driver (docs/notes/voz-gpu-gate/README.md).
enum AntGPUFast {
    static func on(policy numerics: String?) -> Bool {
        if let v = ProcessInfo.processInfo.environment["AG_FAST"], !v.isEmpty { return v != "0" }
        return numerics == "fast"
    }
}
#endif
