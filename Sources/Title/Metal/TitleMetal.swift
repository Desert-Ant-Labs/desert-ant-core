// Title's decoder on an Apple GPU through Metal, selected by Title's runtime policy: the
// metal.q4 entry on a device class of Apple GPU families, a self-test against the CPU kernels' reply, and the CPU
// kernels for any text the GPU fails on.
#if canImport(Metal)
import AntKernels
import DesertAnt
import Inference
import Foundation
import Metal

/// Title's decoder open on the system's Metal device. Calls queue: one generation at a time.
final class TitleMetal: @unchecked Sendable {
    /// SHA-256 of the gated `title.metal` source precompiled into `AntKernels.xcframework`.
    static var kernelSHA256: String { TitleMetalLibrary.kernelSHA256 }
    /// The self-test's reply length: enough tokens to cross a few decode steps, few enough to cost little on
    /// the CPU.
    static let selfTestTokens = 16
    /// How long the open and the GPU's part of the self-test may take before the CPU kernels serve, as RuntimeSelect
    /// gives every other GPU's.
    static let checkSeconds: Double = 60
    static let vendor: UInt32 = 0x106B

    let device: RuntimeDevice
    /// Nil once closed. Under `calls`.
    private var decoder: MetalDecoder?
    /// Held for each call into the decoder and for close, so close never frees the decoder under a call.
    private let calls = NSLock()
    /// Tests: an error the next generate throws in place of running, as a failure on the GPU would.
    var fault: TitleMetalError?

    init(path: String, device mtl: MTLDevice) throws {
        decoder = try MetalDecoder(path: path, device: mtl) { compiling in
            RuntimeCrashGuard.stage(compiling ? RuntimeCrashGuard.compileStage : nil)
        }
        device = Self.runtimeDevice(mtl)
    }

    /// The greedy reply to `prompt`, at most `maxTokens` (at least one) and no further than Title's context, ended by
    /// the file's stop tokens. `suspended` is asked between submissions (see MetalDecoder.generate).
    func generate(prompt: [Int], maxTokens: Int, suspended: () -> Bool = { false }) throws -> (tokens: [Int], stopped: Bool) {
        calls.lock(); defer { calls.unlock() }
        guard let decoder else { throw TitleMetalError.gpu("the Metal decoder is closed") }
        if let f = fault { fault = nil; throw f }
        let r = try decoder.generate(prompt: prompt, maxTokens: maxTokens, suspended: suspended)
        return (r.tokens, r.stopped)
    }

    /// `steps` greedy tokens after `prompt` and the last step's logits (see MetalDecoder.logits(after:steps:)).
    func logits(after prompt: [Int], steps: Int) throws -> (tokens: [Int], logits: [Float]) {
        calls.lock(); defer { calls.unlock() }
        guard let decoder else { throw TitleMetalError.gpu("the Metal decoder is closed") }
        if let f = fault { fault = nil; throw f }
        return try decoder.logits(after: prompt, steps: steps)
    }

    /// Frees the decoder, its cache and its buffers after the call in progress, if any, ends. Later calls throw.
    func close() {
        calls.lock(); defer { calls.unlock() }
        decoder = nil
    }

    /// Prefill products run on the matrix units since load (0 on a GPU that doesn't use them).
    var matrixUnitProducts: Int {
        calls.lock(); defer { calls.unlock() }
        return decoder?.matrixUnitProducts ?? 0
    }

    var isClosed: Bool {
        calls.lock(); defer { calls.unlock() }
        return decoder == nil
    }

    /// `d` as the policy matches it: vendor 0x106B, `device` the newest Apple GPU family it supports (MTLGPUFamily's raw
    /// value: 1007 for Apple7, 1010 for Apple10, 1011 for Apple11; nil below Apple7), `driverVersion` the OS's
    /// major * 100 + minor, and the registry id as the uuid.
    static func runtimeDevice(_ d: MTLDevice) -> RuntimeDevice {
        let family = appleFamily { raw in MTLGPUFamily(rawValue: raw).map { d.supportsFamily($0) } ?? false }
        let os = ProcessInfo.processInfo.operatingSystemVersion
        let uuid = withUnsafeBytes(of: d.registryID.littleEndian) { Array($0) } + [UInt8](repeating: 0, count: 8)
        return RuntimeDevice(backend: "metal", vendor: vendor, device: family, name: d.name, driverName: "Metal",
                             driverVersion: UInt32(clamping: os.majorVersion * 100 + os.minorVersion), uuid: uuid)
    }

    /// Whether the Metal decoder can load here at all: not in the simulator, and from macOS 15, iOS 18, tvOS 18 and
    /// visionOS 2, which the kernels' math options need (MetalDecoder refuses the same).
    static var canLoad: Bool {
        #if targetEnvironment(simulator)
        return false
        #else
        if #available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *) { return true }
        return false
        #endif
    }

    /// The newest Apple GPU family `supports` holds, as MTLGPUFamily's raw value, or nil below Apple7. Apple's families
    /// are cumulative and numbered in order, so this counts up from Apple7 by raw value and stops at the first family
    /// the device lacks: a family newer than this SDK names (Apple12 and on) still reports as itself.
    static func appleFamily(supports: (Int) -> Bool) -> UInt32? {
        guard supports(1007) else { return nil }
        var top = 1007
        while top < 1099, supports(top + 1) { top += 1 }
        return UInt32(top)
    }

    /// The Metal entry the policy puts first for `device`, or nil when the policy runs only the default entry there or
    /// the decoder can't load here (`canLoad`), so the CPU kernels write the replies. Loads nothing and, without
    /// `canLoad`, opens no device.
    static func plannedEntry(policy: RuntimePolicy, canLoad: Bool = TitleMetal.canLoad,
                             device: () -> MTLDevice? = { MTLCreateSystemDefaultDevice() }) -> RuntimePolicy.Entry? {
        guard canLoad, !policy.runsOnlyDefault, policy.runnableVendors(backend: "metal").contains(vendor), let d = device() else { return nil }
        guard let entry = policy.plan(for: runtimeDevice(d)).entries.first, entry.backend.id == "metal" else { return nil }
        return entry
    }

    /// The system's device when the policy puts a Metal entry first for it: opens the decoder there and runs the
    /// self-test on `prompt`, twice: the prompt's own logits, through the prefill kernels, and the logits after
    /// `selfTestTokens` greedy steps, through the decode kernels. Each is held against `reference`'s logits after the
    /// same tokens, the CPU kernels', by the entry's numerics: for an approximate entry the cosine of the two, at the
    /// entry's tolerance. A GPU error or a non-finite step fails it too. Nil, with the reason logged, when the policy
    /// runs only the default entry, there is no device or the policy gives it no Metal entry, or the load or the
    /// self-test fails: the CPU kernels then serve.
    ///
    /// With `directory` (the selection directory), the open and the self-test run under the crash guard: a driver that
    /// takes the process down there does so in at most two launches, after which this device and OS keep the CPU kernels.
    ///
    /// The GPU's part, the open and its logits, runs on its own thread for at most `checkSeconds`: past that the CPU
    /// kernels serve and the GPU's work is left to finish or hang on its own, never closed (closing a hung device can block
    /// too). `reference` runs on the calling thread once the GPU's part has returned, so an unfinished check never runs
    /// on the CPU model the requests use. `open` stands in for the decoder's load in tests.
    static func select(policy: RuntimePolicy, path: String, selfTestPrompt: [Int], directory: URL? = nil,
                       reference: ([Int]) throws -> [Float], checkSeconds: Double = TitleMetal.checkSeconds,
                       open: @escaping (String, MTLDevice) throws -> TitleMetal = { try TitleMetal(path: $0, device: $1) },
                       device: () -> MTLDevice? = { MTLCreateSystemDefaultDevice() }) -> TitleMetal? {
        guard !policy.runsOnlyDefault, policy.runnableVendors(backend: "metal").contains(vendor) else { return nil }
        do {
            guard let mtl = device() else { throw TitleMetalError.unsupported("no Metal device") }
            let rd = runtimeDevice(mtl)
            guard let entry = policy.plan(for: rd).entries.first, entry.backend.id == "metal" else {
                Log.info("Title stays on the CPU kernels: the policy runs no Metal entry on \(rd.name)", source: TitleModel.id)
                return nil
            }
            let guardian = directory.map { RuntimeCrashGuard(directory: $0, sdk: TitleModel.sdkVersion) }
            if let guardian, guardian.recover().contains(where: { $0.covers(rd) }) {
                Log.info("Title stays on the CPU kernels: Metal crashed in two launches in a row on \(rd.name)", source: TitleModel.id)
                return nil
            }
            let prompt = selfTestPrompt
            let gpu = try RuntimeSelect.deadline(checkSeconds, entry: entry.id, abandoned: .init()) {
                try guarded(guardian, rd) { () throws -> (opened: TitleMetal, runs: [(steps: Int, tokens: [Int], logits: [Float])]) in
                    let opened = try open(path, mtl)
                    do {
                        let runs = try [1, selfTestTokens].map { steps in
                            let mine = try opened.logits(after: prompt, steps: steps)
                            return (steps, mine.tokens, mine.logits)
                        }
                        return (opened, runs)
                    } catch {
                        opened.close()
                        throw error
                    }
                }
            }
            let opened = gpu.opened
            do {
                for run in gpu.runs {
                    let want = try reference(selfTestPrompt + run.tokens.dropLast())
                    if let differ = entry.numerics.mismatch(run.logits, want, tolerance: entry.tolerance ?? 1) {
                        throw TitleMetalError.selfTest("\(rd.name), \(entry.id), after \(run.steps) steps: \(differ)")
                    }
                }
            } catch {
                opened.close()
                throw error
            }
            Log.info("Title runs on Metal (\(entry.id)) on \(rd.name)", source: TitleModel.id)
            return opened
        } catch {
            Log.warning("Title stays on the CPU kernels: \(error)", source: TitleModel.id)
            return nil
        }
    }

    /// `body` under `guardian`'s marker for `device`, or as it is without one.
    private static func guarded<T>(_ guardian: RuntimeCrashGuard?, _ device: RuntimeDevice, _ body: () throws -> T) rethrows -> T {
        guard let guardian else { return try body() }
        return try guardian.guarding(.init(device), body)
    }
}
#endif
