#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import AntKernels
import DesertAnt
#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
#if os(Android)
import Android
#else
import WASILibc
#endif
import FoundationEssentials

/// NSLock without Foundation, which FoundationEssentials does not have. The mutex is on the heap: pthread needs a
/// stable address, which a stored property does not promise.
final class AntLock: @unchecked Sendable {
    private let m = UnsafeMutablePointer<pthread_mutex_t>.allocate(capacity: 1)
    init() { pthread_mutex_init(m, nil) }
    deinit { pthread_mutex_destroy(m); m.deallocate() }
    func lock() { pthread_mutex_lock(m) }
    func unlock() { pthread_mutex_unlock(m) }
    func withLock<T>(_ body: () throws -> T) rethrows -> T { lock(); defer { unlock() }; return try body() }
}

/// NSCondition without Foundation: a mutex and a condition variable on the default realtime clock, both on the heap.
final class AntCondition: @unchecked Sendable {
    private let m = UnsafeMutablePointer<pthread_mutex_t>.allocate(capacity: 1)
    private let c = UnsafeMutablePointer<pthread_cond_t>.allocate(capacity: 1)
    init() { pthread_mutex_init(m, nil); pthread_cond_init(c, nil) }
    deinit { pthread_cond_destroy(c); pthread_mutex_destroy(m); c.deallocate(); m.deallocate() }
    func lock() { pthread_mutex_lock(m) }
    func unlock() { pthread_mutex_unlock(m) }
    func wait() { pthread_cond_wait(c, m) }
    /// False once `deadline` has passed.
    @discardableResult
    func wait(until deadline: Date) -> Bool {
        let t = deadline.timeIntervalSince1970
        var ts = timespec(tv_sec: Int(t), tv_nsec: Int((t - t.rounded(.down)) * 1e9))
        return pthread_cond_timedwait(c, m, &ts) == 0
    }
    func broadcast() { pthread_cond_broadcast(c) }
    func signal() { pthread_cond_signal(c) }
}
#else
import Foundation
typealias AntLock = NSLock
typealias AntCondition = NSCondition
#endif

/// Voz's encoder and decode step on the Ant Kernels, through the runtime's session (Inference.AntSession): the same
/// window from the mel's output (AntMel) to the encoder's projections, at the audio's exact length.
///
/// Exact length follows NeMo. The previous export ran every window as a full 15s with the
/// convolutions' pad mask all ones, so on a short window each layer's depthwise convolution reads the padding's
/// states, and over 24 layers that reaches every frame (cosine 0.85 against the checkpoint on a 3s clip, where a full
/// window agrees to 1.00000). Here the frames past the audio don't exist, as in NeMo. Keys past the window's attended
/// frames are left out, as the key bias masks them.
final class CPUEncoder {
    let session: AntSession
    /// Held for each window: a GPU slot whose GPU failed hands its windows to a CPU encoder another slot also uses.
    let lock = AntLock()
    let melFrames: Int, encFrames: Int, mels: Int, width: Int
    let hasDecoder: Bool, maxLanes: Int, logitsWidth: Int
    private var feats: [Float]

    /// Slot `slot` of the profile's encodeDepth, each on the next encoderThreads CPUs by speed rank.
    init(path: String, configuration c: Configuration, slot: Int, sharing: CPUEncoder?) throws {
        let profile = CPUProfile.current
        session = try AntSession(modelPath: path, options: AntOptions(threads: profile.encoderThreads, productThreads: profile.productThreads,
                                                                      pinBase: slot * profile.encoderThreads, sharing: sharing?.session,
                                                                      ownsLanes: true))
        let d = session.dimensions
        melFrames = c.validFrames; encFrames = c.encFrames; mels = c.nMels; width = c.jointHidden
        guard d["width"] == width, d["mels"] == mels, let maxFrames = d["maxFrames"], let lanes = d["lanes"] else {
            throw VozError.invalidModel("\(path): \(d["width"] ?? 0) outputs over \(d["mels"] ?? 0) mels, the bundle has \(width) over \(mels)")
        }
        hasDecoder = d["hidden"] != nil
        maxLanes = lanes
        logitsWidth = d["logits"] ?? 0
        if let hidden = d["hidden"] {
            guard c.predLayers == 2, hidden == c.predHidden, hidden == c.jointHidden, c.decodeWidth == 1,
                  logitsWidth >= c.vocabSize + 1 + c.durations.count else {
                throw VozError.invalidModel("\(path): the decode step's shapes are not the bundle's")
            }
        }
        let frames = (((melFrames - 1) / 2 + 1 - 1) / 2 + 1 - 1) / 2 + 1
        guard frames <= maxFrames, frames <= encFrames else {
            throw VozError.invalidModel("\(path): a window is \(frames) frames, the file's tables hold \(maxFrames)")
        }
        feats = [Float](repeating: 0, count: melFrames * mels)
    }

    /// Lane 0 of `slot`: mel [mels][melFrames] and its mask in, projections [width][encFrames] out.
    func encode(_ slot: PipelineBuffers.Frontend) throws {
        WindowProof.note(1, "cpu.encoder")
        guard let (n, keys) = Self.window(slot, melFrames: melFrames, mels: mels, encFrames: encFrames, into: &feats) else {
            slot.encOut.ptr.update(repeating: 0, count: width * encFrames)
            return
        }
        // Features that aren't finite come from audio that isn't (Voz refuses such samples before any window), not from
        // the encoder.
        guard feats[0..<(n * mels)].allSatisfy(\.isFinite) else {
            throw VozError.invalidAudio("a window's mel features aren't finite numbers")
        }
        let out = try session.runSync(inputs: ["mels": Tensor(float32: Array(feats[0..<(n * mels)]), shape: [n, mels]),
                                               "keys": Tensor(int32: [Int32(keys)], shape: [1])], outputs: ["frames"])[0]
        guard let frames = out.float32Values, out.shape.count == 2, out.shape[1] == width else {
            throw VozError.invalidModel("the CPU encoder refused \(n) mel frames")
        }
        guard frames.allSatisfy(\.isFinite) else { throw Self.nonFinite("encoder") }
        Self.store(frames, k: out.shape[0], width: width, encFrames: encFrames, into: slot)
    }

    /// The window in lane 0 of `slot` as features [n][mels] in `feats`, with its frames n and the keys it attends to
    /// (at least 1); nil when it holds no audio.
    static func window(_ slot: PipelineBuffers.Frontend, melFrames: Int, mels: Int, encFrames: Int, into feats: inout [Float]) -> (Int, Int)? {
        var n = 0
        while n < melFrames, slot.melMask.ptr[n] != 0 { n += 1 }
        guard n > 0 else { return nil }
        var keys = 0
        while keys < encFrames, slot.keyBias.ptr[keys] == 0 { keys += 1 }
        let m = slot.melOut.ptr
        for t in 0..<n { for f in 0..<mels { feats[t * mels + f] = Float(m[f * melFrames + t]) } }
        return (n, max(keys, 1))
    }

    /// Projections [k][width] into the slot's [width][encFrames], zero past k.
    static func store(_ frames: [Float], k: Int, width: Int, encFrames: Int, into slot: PipelineBuffers.Frontend) {
        let e = slot.encOut.ptr
        for d in 0..<width {
            for t in 0..<encFrames { e[d * encFrames + t] = t < k ? Element(frames[t * width + d]) : 0 }
        }
    }

    /// A value that isn't finite from finite inputs: the kernels are wrong on this CPU, and Voz has no other runtime
    /// for the encoder here.
    static func nonFinite(_ output: String) -> VozError {
        .unsupported("the Ant Kernels' \(output) computed a value that isn't finite from finite input")
    }

    /// One decode step for the active lanes of `lanes` (each lane's buffers at its index times their width), the
    /// other lanes' state left as it is.
    func decode(lanes active: [Int], of lanes: Int, embed: Buffer, hIn: Buffer, cIn: Buffer, enc: Buffer, logits: Buffer, hOut: Buffer,
                cOut: Buffer) throws {
        func tensor(_ b: Buffer, _ shape: [Int]) throws -> Tensor {
            if MemoryLayout<Element>.size == 4 {
                return try Tensor(element: .float32, shape: shape, bytes: Array(UnsafeRawBufferPointer(start: b.ptr, count: b.count * 4)))
            }
            return Tensor(float32: (0..<b.count).map { Float(b.ptr[$0]) }, shape: shape)
        }
        let H = embed.count / lanes
        let out = try session.runSync(inputs: ["lanes": Tensor(int32: active.map(Int32.init), shape: [active.count]),
                                               "embed": try tensor(embed, [lanes, H]), "h": try tensor(hIn, [lanes, 2, H]),
                                               "c": try tensor(cIn, [lanes, 2, H]), "enc": try tensor(enc, [lanes, H])],
                                      outputs: ["logits", "h", "c"])
        let stride = logits.count / lanes, count = min(stride, logitsWidth), W = logitsWidth
        let finite = out[0].bytes.withUnsafeBytes { lb in out[1].bytes.withUnsafeBytes { hb in out[2].bytes.withUnsafeBytes { cb in
            let l = lb.bindMemory(to: Float.self), h = hb.bindMemory(to: Float.self), c = cb.bindMemory(to: Float.self)
            // 0 times a NaN or an infinity is NaN, so the sum stays 0 only when every output is finite.
            var sum: Float = 0
            for lane in active {
                for k in 0..<count { logits.ptr[lane * stride + k] = Element(l[lane * W + k]); sum += 0 * l[lane * W + k] }
                for k in (lane * 2 * H)..<((lane + 1) * 2 * H) { hOut.ptr[k] = Element(h[k]); cOut.ptr[k] = Element(c[k]); sum += 0 * (h[k] + c[k]) }
            }
            return sum == 0
        }}}
        guard finite else { throw Self.nonFinite("decode step") }
    }
}

/// The Ant Kernels' encoders for an engine's slots: the GPU's slots first when the model's policy picks a GPU, then
/// the CPU encoders. The first CPU encoder also runs the decode step when its file has one.
final class AntEncoders {
    let cpus: [CPUEncoder]
    /// The slots the GPU takes, the first ones.
    let gpuSlots: Int
    /// The engine's encode depth.
    let depth: Int
    /// Whether the decode runs beside the encoders.
    let decodeBeside: Bool
    /// The entry encoding now, for the outcome log: the GPU's once it is open, else the CPU kernels'.
    var entry: (entry: String, deviceClass: String?) {
        #if canImport(CAntGPU)
        if let e = gpuSlot?.entry { return e }
        #endif
        return (RuntimePolicy.Entry.antCPU.id, nil)
    }
    #if canImport(CAntGPU)
    /// The policy's GPU, opening in the background; its slots go to the CPU encoders until it is open.
    let gpuSlot: GPUSlot?
    /// The GPU's encoder once open; first waits for the selection where the slot says to (GPUSlot.awaitSelection), so
    /// every path a window can take sees the same choice.
    var gpu: GPUEncoder? { gpuSlot?.awaitSelection(); return gpuSlot?.encoder }
    /// The decode on the GPU, when the policy's entry says "decode": "gpu" (or VOZ_DECODE=gpu), once the GPU is open.
    var gpuDecoder: GPUDecode? { gpuSlot?.awaitSelection(); return gpuSlot?.decoder }
    /// The GPU's own mel, encoder and decode, once the GPU is open, while it hasn't failed.
    var gpuTranscriber: DeviceTranscriber? {
        guard let g = gpu, g.transcriber != nil, g.failed == nil, g.split != .decode else { return nil }
        return g
    }
    /// CUDA's decode alone, under GPUTestHooks.split decode.
    var cudaDecoder: DeviceDecoder? {
        guard let g = gpu, let t = g.transcriber, g.failed == nil, g.split == .decode else { return nil }
        return CUDADecode(t, width: g.width, batch: g.batchWindows)
    }
    #endif

    /// The system's memory warning: the GPU's encoder and decoder go (GPUSlot.memoryWarning); the CPU encoders stay,
    /// since every window needs them. True when the GPU closed.
    func memoryWarning(now: Date) -> Bool {
        #if canImport(CAntGPU)
        return gpuSlot?.memoryWarning(now: now) ?? false
        #else
        return false
        #endif
    }

    /// Opens the GPU again once it is due after a memory warning (GPUSlot.reopenIfDue).
    func reopenAfterMemoryWarning(now: Date) {
        #if canImport(CAntGPU)
        gpuSlot?.reopenIfDue(now: now)
        #endif
    }

    /// nil when the directory has no Ant Kernels file; throws when it has one that doesn't load.
    static func open(directory: URL, configuration c: Configuration) throws -> AntEncoders? {
        #if canImport(CAntGPU)
        return try open(directory: directory, configuration: c, gpu: gpuPlan(directory: directory))
        #else
        return try open(directory: directory, configuration: c, gpu: nil)
        #endif
    }

    /// A GPU the runtime policy gives this device: its devices (the first, then the same GPU on other backends) and the
    /// first GPU entry.
    struct GPUPlan {
        let policy: RuntimePolicy, setup: RuntimeSelectionSetup, devices: [RuntimeDevice], first: RuntimePolicy.Entry
    }

    /// As above, with the GPU `gpuPlan` gave (nil: the CPU kernels alone).
    static func open(directory: URL, configuration c: Configuration, gpu: GPUPlan?) throws -> AntEncoders? {
        let path = directory.appendingPathComponent(VozModel.encoderCPU).path
        guard FileManager.default.fileExists(atPath: path) else { return nil }
        var cpus: [CPUEncoder] = []
        for slot in 0..<CPUProfile.current.encodeDepth {
            cpus.append(try CPUEncoder(path: path, configuration: c, slot: slot, sharing: cpus.first))
        }
        return AntEncoders(directory: directory, configuration: c, cpus: cpus, gpu: gpu)
    }

    private init(directory: URL, configuration c: Configuration, cpus: [CPUEncoder], gpu: GPUPlan?) {
        self.cpus = cpus
        #if canImport(CAntGPU)
        gpuSlot = gpu.map { Self.openGPU($0, directory: directory, configuration: c, cpu: cpus[0]) }
        if let g = gpuSlot {
            // The GPU's slots, then as many CPU encoders as the policy puts beside it.
            gpuSlots = g.slots
            depth = g.slots + min(g.cpuSlots, cpus.count)
            decodeBeside = g.decodeBeside ?? CPUProfile.current.decodeBesideEncoder
            placed = Array(repeating: nil, count: depth)
            if let w = GPUOpen.waitSet { g.wait(seconds: w) }
            return
        }
        #endif
        gpuSlots = 0
        depth = CPUProfile.current.encodeDepth
        decodeBeside = CPUProfile.current.decodeBesideEncoder
        placed = Array(repeating: nil, count: depth)
    }

    /// The policy's fixed split, when it has CPU slots beside the GPU and a cpuEvery.
    var fixedSplit: (gpuSlots: Int, every: Int)? {
        #if canImport(CAntGPU)
        if let g = gpuSlot, let every = g.cpuEvery, depth > gpuSlots { return (gpuSlots, every) }
        #endif
        return nil
    }

    /// Where each slot's last window was encoded (encodedOn(slot:)): `gpu-` and the GPU entry (gpu-vulkan-exact), or
    /// on the CPU kernels: `cpu-opening` for a GPU slot while its GPU opens, `cpu-fallback` once the GPU failed or
    /// didn't open, `cpu-short` for a GPU slot's window under ConformerGPU.minFrames encoder frames, `cpu-slot` for a
    /// CPU encoder's own slot.
    private var placed: [String?]
    private let placedLock = AntLock()
    func encodedOn(slot: Int) -> String? { placedLock.withLock { slot < placed.count ? placed[slot] : nil } }
    private func place(_ slot: Int, _ on: String) { placedLock.withLock { if slot < placed.count { placed[slot] = on } } }

    /// Slot `index`'s window: `mel` fills the slot's mel output, then the GPU or a CPU encoder encodes it.
    /// `mel` gets the CPU slot's session when its pool is idle until the encode (the mel may spread on it), else nil.
    func encode(slot index: Int, buffers: PipelineBuffers, mel: (AntSession?) throws -> Void) throws {
        let slot = buffers.slots[index]
        #if canImport(CAntGPU)
        if let gpuSlot, index < gpuSlots {
            gpuSlot.awaitSelection()
            guard let gpu = gpuSlot.encoder else {
                // Still opening (exact entries only, or past the wait), walking on after a failure, or off: a CPU encoder
                // takes the window.
                let opening = !gpuSlot.isSettled
                gpuSlot.noteStillOpening()
                let cpu = cpus[index % cpus.count]
                try mel(nil)
                try cpu.lock.withLock { try cpu.encode(slot) }
                place(index, opening ? "cpu-opening" : "cpu-fallback")
                return
            }
            let t0 = StageClock.now()
            try mel(nil)
            let t1 = StageClock.now()
            switch try encodeOnGPU(gpu, slot, slot: index) {
            case .gpu: place(index, "gpu-" + (gpuSlot.entry?.entry ?? "unknown").replacing(".", with: "-"))
            case .short: place(index, "cpu-short")
            case .fallback: place(index, "cpu-fallback")
            }
            StageClock.add("mel (sum over slots)", seconds: t1 - t0)
            StageClock.add("encode request (sum over slots)", seconds: StageClock.now() - t1)
            return
        }
        #endif
        place(index, "cpu-slot")
        let cpu = cpus[index - gpuSlots]
        if depth > 1 {
            try cpu.session.pinned {
                try mel(cpu.session)
                try cpu.lock.withLock { try cpu.encode(slot) }
            }
        } else {
            try mel(cpu.session)
            try cpu.lock.withLock { try cpu.encode(slot) }
        }
    }

    #if canImport(CAntGPU)
    /// Where encodeOnGPU encoded a window.
    enum GPUSlotPlace { case gpu, short, fallback }

    /// A GPU slot's window on the GPU; on a CPU encoder when it has under ConformerGPU.minFrames encoder frames (the CPU
    /// kernels' small-row products, which the GPU kernels don't implement) or once the GPU has failed.
    private func encodeOnGPU(_ gpu: GPUEncoder, _ slot: PipelineBuffers.Frontend, slot index: Int) throws -> GPUSlotPlace {
        var feats = [Float](repeating: 0, count: gpu.melFrames * gpu.mels)
        let encFrames = slot.encOut.count / gpu.width
        guard let (n, keys) = CPUEncoder.window(slot, melFrames: gpu.melFrames, mels: gpu.mels, encFrames: encFrames, into: &feats) else {
            slot.encOut.ptr.update(repeating: 0, count: slot.encOut.count)
            return .gpu
        }
        let cpu = cpus[index % cpus.count]
        if ConformerGPU.frames(melFrames: n) < ConformerGPU.minFrames {
            try cpu.lock.withLock { try cpu.encode(slot) }
            return .short
        }
        if gpu.failed == nil, let frames = try? gpu.encode(feats: Array(feats[0..<(n * gpu.mels)]), n: n, keys: keys) {
            CPUEncoder.store(frames, k: frames.count / gpu.width, width: gpu.width, encFrames: encFrames, into: slot)
            return .gpu
        }
        try cpu.lock.withLock { try cpu.encode(slot) }
        return .fallback
    }

    /// Whether a run-time failure of a GPU entry says nothing against the entry: a call that ran out of device memory
    /// (AntGPUOutOfMemory), as when another process filled the device after the open. Selection treats it as a failed
    /// open: the launch walks on, and no failedAtRunTime is kept. A lost device or wrong output still counts.
    static func isTransientGPUFailure(_ error: Error) -> Bool { error is AntGPUOutOfMemory }

    /// The GPU Voz's runtime policy gives this device, found on the caller's task (the open runs on a thread of its own,
    /// which task-locals don't reach). nil, with the reason logged, when there is none, so the policy's default runs.
    static func gpuPlan(directory: URL?) -> GPUPlan? {
        // An app keeps the GPU off with computeUnits: .cpuOnly. The variable stays for debug and bench builds only; a
        // release build that finds it set says so once (BuildSwitches).
        BuildSwitches.noteOnce()
        #if DEBUG || DESERTANT_BENCH
        if ProcessInfo.processInfo.environment["DESERTANT_ANT_GPU"] == "0" {
            Log.info("No Ant Kernels GPU: turned off by DESERTANT_ANT_GPU=0.", source: VozModel.id)
            return nil
        }
        #endif
        if let reason = GPUOpen.unusable {
            Log.info("No Ant Kernels GPU: \(reason).", source: VozModel.id)
            return nil
        }
        // Past the GPU entries the CPU kernels encode, whatever the platform's default.
        let policy = VozModel.activeRuntimePolicy.defaulting(to: .antCPU)
        // The open and the self-test are guarded too: a driver that crashes there would otherwise crash every launch. The
        // cost: an app the system ends while the GPU opens (the Adreno 810 compiles for a while) reads as a crash, and two
        // such launches in a row keep the GPU off on that device until its driver or the SDK changes. A normal exit
        // during the open counts for nothing.
        let setup = RuntimeSelectionSetup(model: VozModel.id, revision: VozModel.revision, sdk: VozModel.sdkVersion,
                                          directory: VozModel.selectionDirectory(modelDirectory: directory), guardEntries: true,
                                          graphs: directory.map { [.init(file: VozModel.encoderCPU, url: $0.appendingPathComponent(VozModel.encoderCPU))] } ?? [],
                                          // No open deadline: the open runs on the slot's own thread while the CPU kernels
                                          // encode, and requests wait for it at most GPUOpen.waitSeconds. Leaving a long cold
                                          // compile (the Adreno 810's) would keep that GPU off.
                                          openSeconds: nil)
        // The device, then the same GPU on the other backends (a 5090 through CUDA, then through Vulkan).
        let devices = RuntimeSelect.devices(backends: AntGPUBackends.all, policy: policy, setup: setup)
        guard let device = devices.first else {
            Log.info("No Ant Kernels GPU: no GPU the policy names.", source: VozModel.id)
            return nil
        }
        let plan = policy.plan(for: device)
        guard let first = plan.entries.first(where: { $0.backend.id == device.backend && AntGPUBackends.named($0.backend.id) != nil }) else {
            Log.info("No Ant Kernels GPU: the policy runs no GPU entry on \(device.name)"
                     + (plan.blocked.map { " (blocked: \($0.reason))" } ?? "") + ".", source: VozModel.id)
            return nil
        }
        return GPUPlan(policy: policy, setup: setup, devices: devices, first: first)
    }

    /// The plan's GPU, opening in the background; it takes windows once an entry passes its self-test against the CPU
    /// kernels. Every failure on the way leaves the CPU kernels encoding, as they did before selection.
    private static func openGPU(_ gpu: GPUPlan, directory: URL, configuration c: Configuration, cpu: CPUEncoder) -> GPUSlot {
        let (policy, devices, first, device) = (gpu.policy, gpu.devices, gpu.first, gpu.devices[0])
        let reference = CPUSelfTestReference(cpu: cpu) { try ModelLayout.antKernels.assets(directory) }
        var setup = gpu.setup
        // Kept self-test results are keyed by the file that opens here.
        setup.graphs = [.init(file: VozModel.encoderCPU, url: directory.appendingPathComponent(VozModel.encoderCPU))]
        // The engine's slots follow the first GPU entry's layout, fixed before the GPU opens.
        let l = first.layout, batch = max(1, l.batch ?? 8)
        let slot = GPUSlot(device: device, slots: max(1, l.gpuSlots ?? batch), cpuSlots: max(0, l.cpuSlots ?? 0),
                           cpuEvery: l.cpuEvery.flatMap { $0 > 1 ? $0 : nil }, decodeBeside: l.decodeBeside)
        let files = AntModelFiles(directory: directory)
        let path = directory.appendingPathComponent(VozModel.encoderCPU).path
        GPUOpen.setCacheDirectory()
        // The Vulkan compiler loads under the crash guard and a deadline: a driver that hangs or crashes there costs this
        // load its Vulkan entries, not the model's load.
        let guardian = setup.guardEntries ? setup.directory.map { RuntimeCrashGuard(directory: $0, sdk: setup.sdk) } : nil
        if !GPUOpen.prepareExit(devices: devices, guardian: guardian, seconds: setup.listSeconds) {
            Log.info("The Vulkan compiler isn't loaded after \(Int(setup.listSeconds))s, or crashes blocked it, so no Vulkan entry opens until it is.",
                     source: VozModel.id)
        }
        // The plan's GPU entries in the walk's order: the device's, then the same GPU's on the other backends.
        let order = devices.flatMap { d in policy.plan(for: d).entries.filter { !$0.backend.isCPU && $0.backend.id == d.backend } }
        let deviceClass = policy.plan(for: device).deviceClass
        slot.onRuntimeFailure = { [setup] entry, error in
            // A call that ran out of device memory is a full device, not a broken entry: this launch walks on, and the
            // outcome log gets an error row as for a failed open; no failedAtRunTime, so the next launch picks it again.
            if Self.isTransientGPUFailure(error) {
                Log.warning("\(entry) ran out of GPU memory in a call on \(device.name), so this launch walks on from the entry after it; "
                            + "the CPU kernels encode meanwhile, and the next launch tries \(entry) again.", source: VozModel.id)
                if let dir = setup.directory {
                    RuntimeOutcomeLog.update(directory: dir) {
                        $0.add(model: VozModel.id, deviceClass: deviceClass, entry: entry, result: "error", detail: RuntimeSelector.reason(error))
                    }
                }
                return
            }
            // Kept with the self-test results: the next launch tests the entry again, and passes it over after a second.
            // A failure because the process is exiting says nothing about the GPU.
            if !GPUOpen.isExiting, !(error is GPUOpen.Exiting), let e = order.first(where: { $0.id == entry }),
               let on = devices.first(where: { $0.backend == e.backend.id }) {
                RuntimeSelect.failedAtRunTime(setup, device: on, entry: entry)
            }
            Log.warning("\(entry) failed at run time on \(device.name) (\(RuntimeSelector.reason(error))), so selection walks on from "
                        + "the entry after it; the CPU kernels encode meanwhile.", source: VozModel.id)
            if let dir = setup.directory {
                RuntimeOutcomeLog.update(directory: dir) {
                    $0.add(model: VozModel.id, deviceClass: deviceClass, entry: entry, result: "failed", detail: RuntimeSelector.reason(error))
                }
            }
        }
        // Unowned: the slot keeps this closure for its later walks, and a walk runs only while the slot's thread holds it.
        slot.start(order: order) { [unowned slot] after in
            let s = RuntimeSelect.run(
                setup, policy: policy, device: device, siblings: Array(devices.dropFirst()), after: after,
                open: { e -> GPUEncoder? in
                    if GPUOpen.isExiting { throw GPUOpen.Exiting() }
                    if e.backend.id == VulkanRuntime.id, !GPUOpen.vulkanReady() { throw GPUOpen.CompilerNotLoaded() }
                    // The default entry is the CPU kernels, already encoding. A GPU entry opens on its own backend's device.
                    guard let on = devices.first(where: { $0.backend == e.backend.id }), let backend = AntGPUBackends.named(e.backend.id) else {
                        return nil
                    }
                    let opened = try backend.open(device: on, entry: e, files: files)
                    let el = e.layout
                    return try GPUEncoder(gpu: opened.encoding, device: on, path: path, numerics: e.numerics,
                                          tolerance: e.tolerance ?? e.backend.options["cosineFloor"].flatMap(Double.init),
                                          batch: max(1, el.batch ?? 8), cpuSlots: slot.cpuSlots, slots: slot.slots,
                                          decodeBeside: el.decodeBeside, decode: el.decode,
                                          melFrames: c.validFrames, mels: c.nMels, width: c.jointHidden, vocabSize: c.vocabSize,
                                          callWindows: e.backend.options["transcribeBatch"].flatMap(Int.init),
                                          poolRows: GPUTestHooks.poolRows ?? e.backend.options["poolRows"].flatMap(Int.init))
                },
                check: { _, g in
                    if GPUOpen.isExiting { throw GPUOpen.Exiting() }
                    guard let g else { return .passed }
                    return try g.selfTestCheck(against: reference)
                },
                // An encoder that isn't kept goes with its last reference, as before selection.
                close: { _ in })
            guard case .selected(let e, let opened, _) = s, let g = opened, !GPUOpen.isExiting else { return nil }
            slot.picked(e.id, deviceClass: deviceClass)
            g.cpuEvery = slot.cpuEvery
            let decoder = GPUOpen.openDecoder(device: g.device, guardian: guardian) { GPUDecode.open(gpu: g, directory: directory, configuration: c) }
            let took = Double(Int(-slot.started.timeIntervalSinceNow * 10)) / 10
            Log.info("\(g.placement.backend ?? device.name): \(e.id) encodes after \(took)s of opening, "
                     + (g.gpu.exact ? "exact numerics" : "fast numerics")
                     + (g.numerics == .approximate ? ", within a cosine of \(g.tolerance) of the CPU kernels." : ", the CPU kernels' bits."),
                     source: VozModel.id)
            return (g, decoder)
        }
        return slot
    }
    #endif
}
#endif
