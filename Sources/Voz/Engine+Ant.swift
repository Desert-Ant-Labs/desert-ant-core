#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import AntKernels
import DesertAnt
#if os(Android)
// Do not import Foundation on Android: it pulls in the full ICU payload.
import FoundationEssentials
#else
import Foundation
#endif
#if os(Windows) && canImport(CAntGPU)
import CAntGPU
#endif

/// Voz on Android, Linux and Windows: the whole pipeline on the Ant Kernels, driven with the pipeline's preallocated
/// buffers. Each slot's mel (AntMel), then the encoder on the GPU the model's policy picks or on the CPU kernels, then
/// their decode step; where the GPU runs all three (CUDA), the device's own (``deviceTranscriber``).
///
/// The decode step is the Ant Kernels file's: a file without one is refused, since no other runtime runs Voz here.
final class AntEngine: Engine {
    let decodeLanes: Int
    /// One window a call: a slot's encode is one window, and the GPU gathers windows from every slot into its calls.
    let encodeBatch = 1
    /// Raw logits: the host's argmax over the step's output is a memory walk.
    let reducesInGraph = false
    /// The slots the Ant Kernels run: the CPU's profile, or the GPU entry's layout.
    let encodeDepth: Int
    /// The GPU entry's decodeBeside when the policy sets one, else the CPU's profile.
    let decodeRunsBesideEncoder: Bool
    private let ant: AntEncoders
    /// Each slot's mel.
    private let mels: [AntMel]

    var fixedSplit: (gpuSlots: Int, every: Int)? { ant.fixedSplit }
    /// Transcriptions beside each other share the slots and lanes, the GPU's slots gathering windows from every slot
    /// into one call. Not under a fixed split, which assigns a recording's batches to slots by their index.
    var sharesWindows: Bool { fixedSplit == nil }
    func memoryWarning(now: Date) -> Bool { ant.memoryWarning(now: now) }
    func reopenAfterMemoryWarning(now: Date) { ant.reopenAfterMemoryWarning(now: now) }
    var loadEntry: String { ant.entry.entry }
    var loadDeviceClass: String? { ant.entry.deviceClass }
    func encodedOn(slot: Int) -> String? { ant.encodedOn(slot: slot) }

    /// Whether the policy planned a GPU for this load.
    var plannedGPU: Bool {
        #if canImport(CAntGPU)
        return ant.gpuSlot != nil
        #else
        return false
        #endif
    }

    /// Whether the GPU the policy planned settled without an entry: every GPU entry failed to open, failed its self-test,
    /// or failed at run time with no entry after it left (GPUSlot.failed). A GPU a memory warning closed didn't fail: it
    /// opens again later (GPUSlot.reopenIfDue).
    var gpuDidNotOpen: Bool {
        #if canImport(CAntGPU)
        return ant.gpuSlot.map { $0.isSettled && $0.encoder == nil && !$0.closedOnMemoryWarning } ?? false
        #else
        return false
        #endif
    }

    /// The Ant Kernels over the files in `directory` (``VozModel/runtimeFiles``), the GPU the model's policy gives this
    /// device opening in the background. A file this SDK is too old for says so; one that doesn't load on this device,
    /// or has no decode step, throws.
    static func load(directory: URL, configuration c: Configuration) throws -> (engine: AntEngine, buffers: PipelineBuffers) {
        let ant: AntEncoders
        do {
            guard let opened = try AntEncoders.open(directory: directory, configuration: c) else {
                throw VozError.invalidModel("no \(VozModel.encoderCPU) in \(directory.path)")
            }
            ant = opened
        } catch let error as VozError {
            throw error
        } catch {
            if let newer = antKernelsNeedNewerSDK(error, model: VozModel.product, file: VozModel.encoderCPU, sdk: VozModel.sdkVersion) {
                throw VozError.invalidModel(newer)
            }
            if let error = error as? InferenceError { throw VozError.unsupported(error.message) }
            throw VozError.unsupported("\(VozModel.encoderCPU) didn't load on the Ant Kernels: \(error)")
        }
        guard let cpu = ant.cpus.first, cpu.hasDecoder else {
            throw VozError.invalidModel("\(VozModel.encoderCPU) has no decode step, and Voz runs no other decode step here")
        }
        let mels = try (0..<ant.depth).map { _ in try AntMel(configuration: c) }
        let buffers = try PipelineBuffers(configuration: c, lanes: cpu.maxLanes, depth: ant.depth)
        return (AntEngine(lanes: cpu.maxLanes, ant: ant, mels: mels), buffers)
    }

    private init(lanes: Int, ant: AntEncoders, mels: [AntMel]) {
        decodeLanes = lanes
        encodeDepth = ant.depth
        decodeRunsBesideEncoder = ant.decodeBeside
        self.ant = ant
        self.mels = mels
    }

    func encode(slot index: Int, lanes: Int, buffers: PipelineBuffers, isolation: isolated (any Actor)?) async throws {
        let slot = buffers.slots[index], mel = mels[index]
        #if os(Windows) && canImport(CAntGPU)
        if let trace = AntTrace.shared {
            let t0 = trace.now()
            var t1 = t0
            try ant.encode(slot: index, buffers: buffers) { _ in
                mel.run(slot)
                t1 = trace.now()
            }
            trace.encoded(slot: index, gpu: index < ant.gpuSlots, start: t0, mel: t1 - t0, encode: trace.now() - t1)
            return
        }
        #endif
        try ant.encode(slot: index, buffers: buffers) { session in
            if let session { mel.run(slot, parallel: session.parallelFor) } else { mel.run(slot) }
        }
    }

    var deviceDecoder: DeviceDecoder? {
        #if canImport(CAntGPU)
        return ant.cudaDecoder ?? ant.gpuDecoder
        #else
        return nil
        #endif
    }

    var deviceTranscriber: DeviceTranscriber? {
        #if canImport(CAntGPU)
        return ant.gpuTranscriber
        #else
        return nil
        #endif
    }

    func runDecodeStep(embed: Buffer, hIn: Buffer, cIn: Buffer, encStep: Buffer,
                       logits: Buffer, tok: inout [Int32], dur: inout [Int32],
                       hOut: Buffer, cOut: Buffer, activeLanes: [Int],
                       isolation: isolated (any Actor)?) async throws {
        #if os(Windows) && canImport(CAntGPU)
        let t0 = AntTrace.shared?.now()
        defer { if let t0, let trace = AntTrace.shared { trace.decoded(trace.now() - t0) } }
        #endif
        try ant.cpus[0].decode(lanes: activeLanes, of: decodeLanes, embed: embed, hIn: hIn, cIn: cIn, enc: encStep, logits: logits,
                               hOut: hOut, cOut: cOut)
    }
}

#if os(Windows) && canImport(CAntGPU)
/// VOZ_ANT_TRACE=1: each window's mel and encode times, and the decode steps' total, on stderr.
final class AntTrace: @unchecked Sendable {
    static let shared: AntTrace? = ProcessInfo.processInfo.environment["VOZ_ANT_TRACE"] == "1" ? AntTrace() : nil
    private let lock = NSLock()
    private var decode = 0.0, steps = 0
    func now() -> Double { ag_now_ms() }
    func decoded(_ ms: Double) {
        lock.withLock { decode += ms; steps += 1 }
        let t = now()
        FileHandle.standardError.write("ant dec \(String(Int((t - ms) * 10))) \(String(Int(t * 10)))\n".data(using: .utf8)!)
    }
    func encoded(slot: Int, gpu: Bool, start: Double, mel: Double, encode: Double) {
        let (d, n) = lock.withLock { (decode, steps) }
        func r(_ x: Double) -> Int { Int(x.rounded()) }
        FileHandle.standardError.write("ant trace: slot \(slot) \(gpu ? "gpu" : "cpu") at \(r(start)) mel \(r(mel)) encode \(r(encode)) end \(r(start + mel + encode)) | decode \(r(d)) ms over \(n) steps\n".data(using: .utf8)!)
    }
}
#endif
#endif
