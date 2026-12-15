// Title's decoder on an NVIDIA GPU, through libantcuda.so's akc_decoder_* calls. Builds wherever the CUDA shim does but
// Android, which never loads the library, so the fake library's tests run on Apple platforms and Linux; only Linux loads
// the real library, and only AntTitle on Linux selects it.
#if canImport(CAntCUDAShim) && !os(Android)
import CAntCUDAShim
import DesertAnt
import Foundation
import Inference

/// A failure on the CUDA path. Every one sends the text to the CPU kernels; `lost` also turns CUDA off for the process.
enum TitleCUDAError: Error, Equatable, CustomStringConvertible {
    /// libantcuda.so, its driver or the device refused: the status and the library's reason.
    case refused(status: UInt32, message: String)
    /// A step's logits held a NaN or an infinity.
    case nonFinite(message: String)
    /// A timeout or a lost device: the process's CUDA context can't be trusted again.
    case lost(message: String)
    /// The self-test's reply differs from the CPU kernels'.
    case selfTest(message: String)

    var description: String {
        switch self {
        case let .refused(status, message): "CUDA status \(status): \(message)"
        case let .nonFinite(message): "CUDA: \(message)"
        case let .lost(message): "CUDA is lost for this process: \(message)"
        case let .selfTest(message): "CUDA self-test: \(message)"
        }
    }
}

/// libantcuda.so, opened once per process for Title. A load that fails stays failed.
final class TitleCUDALibrary: @unchecked Sendable {
    let handle: OpaquePointer

    init(handle: OpaquePointer) { self.handle = handle }
    deinit { acs_release(handle) }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var loaded: Result<TitleCUDALibrary, TitleCUDAError>?

    /// The library on the default library path, loaded on the first call.
    static func shared() throws -> TitleCUDALibrary {
        lock.lock(); defer { lock.unlock() }
        if loaded == nil {
            var h: OpaquePointer?
            let (r, text) = titleWithError { acs_open_library(nil, &h, $0, $1) }
            if r == 0, let h { loaded = .success(TitleCUDALibrary(handle: h)) }
            else { loaded = .failure(.refused(status: UInt32(bitPattern: r), message: text)) }
        }
        switch loaded {
        case let .success(lib): return lib
        case let .failure(e): throw e
        case nil: throw TitleCUDAError.refused(status: AKC_INTERNAL.rawValue, message: "libantcuda.so did not load")
        }
    }

    var lost: Bool { acs_lost(handle) != 0 }
    var hasDecoder: Bool { acs_has_decoder(handle) != 0 }

    /// Throws for a failed status: `.lost` for a timeout or a lost device, `.nonFinite`, else `.refused`.
    func check(_ result: (Int32, String)) throws {
        let (r, text) = result
        let status = akc_status(rawValue: UInt32(bitPattern: r))
        if status == AKC_OK { return }
        if status == AKC_TIMEOUT || status == AKC_DEVICE_LOST { throw TitleCUDAError.lost(message: text) }
        if status == AKC_NON_FINITE { throw TitleCUDAError.nonFinite(message: text) }
        throw TitleCUDAError.refused(status: status.rawValue, message: text)
    }

    /// The devices CUDA lists, as RuntimePolicy matches them.
    func devices(timeoutMs: Int32 = 10_000) throws -> [RuntimeDevice] {
        var count: Int32 = 0
        let listed = titleWithError { acs_device_count(handle, timeoutMs, &count, $0, $1) }
        // the library reports a machine with no CUDA device as AKC_NO_DEVICE: an empty list, not a failure
        if akc_status(rawValue: UInt32(bitPattern: listed.0)) == AKC_NO_DEVICE { return [] }
        try check(listed)
        var build = [CChar](repeating: 0, count: 64)
        let driverBuild = acs_driver_build(&build, Int32(build.count)) != 0 ? titleText(build) : nil
        // libantcuda.so ships apart from the SDK: a kept self-test result is the build's that passed it.
        let library = String(cString: acs_build_info(handle))
        return try (0..<count).map { ordinal in
            var info = akc_device_info()
            try check(titleWithError { acs_device_info(handle, ordinal, &info, $0, $1) })
            let name = withUnsafeBytes(of: info.name) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
            return RuntimeDevice(backend: "cuda", vendor: 0x10DE, computeCapability: [Int(info.cc_major), Int(info.cc_minor)],
                                 name: name, driverName: "NVIDIA", driverVersion: UInt32(clamping: info.driver_version),
                                 driverBuild: driverBuild, uuid: withUnsafeBytes(of: info.uuid) { Array($0) }, library: library)
        }
    }
}

/// Title's decoder open on one CUDA device. Calls queue: the library serves one generation at a time per decoder.
final class TitleCUDA: @unchecked Sendable {
    /// One reply's deadline, with a margin for a slow GPU and a busy one.

    static let generateTimeoutMs: Int32 = 10_000
    static let openTimeoutMs: Int32 = 60_000
    /// The self-test's reply length: enough tokens to cross a few decode steps, few enough to cost little on the CPU.
    static let selfTestTokens = 16

    let lib: TitleCUDALibrary
    let device: RuntimeDevice
    let vocab: Int
    let context: Int
    private let decoder: OpaquePointer
    /// Held for each call into the decoder and for close, so close never frees the decoder under a call.
    private let calls = NSLock()
    private var closed = false

    /// Opens `path` on the CUDA device with `ordinal`, holding `context` positions (0: the library's default).
    init(lib: TitleCUDALibrary, ordinal: Int32, device: RuntimeDevice, path: String, context: Int) throws {
        guard lib.hasDecoder else {
            throw TitleCUDAError.refused(status: AKC_NO_LIBRARY.rawValue, message: "this libantcuda.so has no text decoder")
        }
        self.lib = lib
        self.device = device
        var d: OpaquePointer?
        var info = akc_decoder_info()
        try lib.check(path.withCString { p in
            var o = akc_decoder_options()
            o.struct_size = Int32(MemoryLayout<akc_decoder_options>.size)
            o.device = ordinal
            o.path = p
            o.context = Int32(clamping: context)
            o.open_timeout_ms = Self.openTimeoutMs
            return titleWithError { acs_decoder_open(lib.handle, &o, &d, &info, $0, $1) }
        })
        guard let d else { throw TitleCUDAError.refused(status: AKC_INTERNAL.rawValue, message: "akc_decoder_open returned no decoder") }
        decoder = d
        vocab = Int(info.vocab)
        self.context = Int(info.context)
    }

    deinit { close() }

    /// The greedy reply to `prompt`, at most `maxTokens`, ended by the file's stop tokens.
    func generate(prompt: [Int], maxTokens: Int) throws -> (tokens: [Int], stopped: Bool) {
        // Checked here so the narrowing below never traps on a caller's ids.
        guard !prompt.isEmpty, prompt.count <= context, prompt.allSatisfy({ $0 >= 0 && $0 < vocab }), maxTokens >= 0 else {
            throw TitleCUDAError.refused(status: AKC_BAD_ARGUMENT.rawValue,
                                         message: "a prompt of \(prompt.count) tokens for a context of \(context), max \(maxTokens)")
        }
        let ids = prompt.map { Int32($0) }
        var out = [Int32](repeating: 0, count: max(1, maxTokens))
        var count: Int32 = 0, stopped: Int32 = 0
        let limit = Int32(clamping: maxTokens)
        // The library serves one call at a time per decoder anyway, so holding the lock costs nothing.
        calls.lock(); defer { calls.unlock() }
        if closed { throw TitleCUDAError.refused(status: AKC_BAD_ARGUMENT.rawValue, message: "the CUDA decoder is closed") }
        try lib.check(titleWithError { err, len in
            acs_decoder_generate(lib.handle, decoder, ids, Int32(ids.count), limit, nil, 0, &out, &count, &stopped,
                                 Self.generateTimeoutMs, err, len)
        })
        return (out.prefix(Int(max(0, min(count, limit)))).map(Int.init), stopped != 0)
    }

    /// Frees the decoder after the call in progress, if any, ends (by its own deadline at the latest). A lost library
    /// leaks it instead. Later calls throw.
    func close() {
        calls.lock(); defer { calls.unlock() }
        if closed { return }
        closed = true
        acs_decoder_close(lib.handle, decoder)
    }

    /// The CUDA device Title runs on, through runtime selection (RuntimeSelect.run) as every GPU entry is: the devices
    /// whose plan starts with a CUDA entry, fastest class first (the policy's order), each walked in turn until one
    /// selects its CUDA entry. The open and the self-test (`prompt`'s reply against `reference`'s, token for token) run
    /// under the crash guard and the self-test under its deadline; a pass or a mismatch is kept for later loads, and the
    /// outcome log gets its rows. The selection directory sits under the model folder's parent, as TitleGPU's does. Nil,
    /// with the reason logged, when the policy runs only the default entry, no device qualifies, or no CUDA entry
    /// passes: the CPU kernels then serve. Tests pass their own `selection` directory, so no test serves another's
    /// kept result.
    ///
    /// `reference` runs on the CPU runner the requests use, so it is closed once selection returns: a self-test left
    /// running past its `checkSeconds` deadline that gets its GPU reply later never starts the CPU's.
    static func select(policy: RuntimePolicy, path: String, context: Int, selfTestPrompt: [Int],
                       reference: @escaping () throws -> (tokens: [Int], stopped: Bool), checkSeconds: Double = 60,
                       library: () throws -> TitleCUDALibrary = TitleCUDALibrary.shared, selection: URL? = nil) -> TitleCUDA? {
        guard !policy.runsOnlyDefault, policy.runnableVendors(backend: "cuda").contains(0x10DE) else { return nil }
        let model = URL(fileURLWithPath: path)
        let root = model.deletingLastPathComponent().deletingLastPathComponent()
        let setup = RuntimeSelectionSetup(model: TitleModel.id, revision: TitleModel.revision, sdk: TitleModel.sdkVersion,
                                          directory: selection ?? RuntimeSelect.directory(cacheRoot: root), checkSeconds: checkSeconds, guardEntries: true,
                                          graphs: [.init(file: TitleModel.antKernels, url: model)],
                                          // The library bounds the open itself (openTimeoutMs).
                                          openSeconds: nil)
        let guardian = setup.directory.map { RuntimeCrashGuard(directory: $0, sdk: setup.sdk) }
        let lib: TitleCUDALibrary, devices: [RuntimeDevice]
        do {
            lib = try library()
            if lib.lost { throw TitleCUDAError.lost(message: "an earlier call lost the device") }
            let build = String(cString: acs_build_info(lib.handle))
            if let guardian, guardian.recover().contains(where: { $0.blocks(backend: "cuda", library: build) }) {
                Log.info("Title stays on the CPU kernels: listing CUDA devices crashed in two launches in a row", source: TitleModel.id)
                return nil
            }
            // Listing runs cuInit: under the crash guard, as RuntimeSelect.devices lists a backend.
            devices = try guardian.map { g in try g.guarding(.init(backend: "cuda", library: build)) { try lib.devices() } } ?? lib.devices()
        } catch {
            Log.warning("Title stays on the CPU kernels: \(error)", source: TitleModel.id)
            return nil
        }
        let candidates = devices.enumerated().compactMap { ordinal, d -> (ordinal: Int32, device: RuntimeDevice, rank: Int)? in
            guard let rank = policy.rank(of: d), policy.plan(for: d).entries.first?.backend.id == "cuda" else { return nil }
            return (Int32(ordinal), d, rank)
        }.sorted { ($0.rank, $0.ordinal) < ($1.rank, $1.ordinal) }
        if candidates.isEmpty {
            Log.info("Title stays on the CPU kernels: no CUDA device the policy runs an entry on", source: TitleModel.id)
            return nil
        }
        // The CPU kernels' reply, once for every device, and never after selection returns.
        let want = Lazy(reference)
        defer { want.close() }
        for c in candidates {
            let s = RuntimeSelect.run(
                setup, policy: policy, device: c.device,
                open: { e -> TitleCUDA? in
                    guard e.backend.id == "cuda" else { return nil }
                    return try TitleCUDA(lib: lib, ordinal: c.ordinal, device: c.device, path: path, context: context)
                },
                check: { e, opened in
                    guard let opened else { return .passed }
                    let mine = try opened.generate(prompt: selfTestPrompt, maxTokens: selfTestTokens)
                    let want = try want.value()
                    guard mine.tokens == want.tokens, mine.stopped == want.stopped else {
                        return .mismatch("\(c.device.name), \(e.id): \(mine.tokens) against the CPU kernels' \(want.tokens)")
                    }
                    return .passed
                },
                close: { $0?.close() })
            if case .selected(let e, let opened, _) = s, e.backend.id == "cuda", let opened {
                Log.info("Title runs on CUDA (\(e.id)) on \(c.device.name)", source: TitleModel.id)
                return opened
            }
        }
        Log.info("Title stays on the CPU kernels: no CUDA entry passed its self-test", source: TitleModel.id)
        return nil
    }

    /// A value made on first use and kept, failure included. Once closed, a value not yet made is never made.
    private final class Lazy<T>: @unchecked Sendable {
        private let make: () throws -> T
        private var made: Result<T, Error>?
        private var closed = false
        private let lock = NSLock(), flag = NSLock()
        init(_ make: @escaping () throws -> T) { self.make = make }
        func value() throws -> T {
            lock.lock(); defer { lock.unlock() }
            if made == nil {
                if flag.withLock({ closed }) { throw TitleCUDAError.selfTest(message: "selection returned before the GPU's reply") }
                made = Result { try make() }
            }
            return try made!.get()
        }
        /// Never waits for a value being made: selection returns at once.
        func close() { flag.withLock { closed = true } }
    }
}

/// Runs `body` with an error buffer and returns its status with the text.
func titleWithError(_ body: (UnsafeMutablePointer<CChar>, Int32) -> Int32) -> (Int32, String) {
    var buf = [CChar](repeating: 0, count: 512)
    let r = buf.withUnsafeMutableBufferPointer { body($0.baseAddress!, Int32($0.count)) }
    return (r, titleText(buf))
}

func titleText(_ buf: [CChar]) -> String {
    String(decoding: buf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
}
#endif
