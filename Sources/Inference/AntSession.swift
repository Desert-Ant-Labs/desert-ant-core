// Desert Ant's own runtime: the Ant Kernels behind the same session every other runtime has. The file's header names
// its model family, and that family's runner does the work: named tensors in and out, like Core ML. A
// family is added with `AntSession.register`, so a model never names the kernels it runs on.
#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows) || DAL_WASM_ANT || DAL_ANT_NATIVE)
import AntKernels
import PlatformSupport
import Synchronization
#if os(Android) || os(WASI)
import FoundationEssentials
#else
import Foundation
#endif
#if canImport(Glibc)
import Glibc
#elseif canImport(Android)
import Android
#elseif canImport(ucrt)
import ucrt
#elseif canImport(WASILibc)
import WASILibc
#else
import Darwin
#endif

/// One family's runner behind an ``AntSession``.
public protocol AntRunner: AnyObject {
    func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor]
    func inputWidth(_ name: String) -> Int?
    /// The file's dimensions a caller sizes its buffers from, by name.
    var dimensions: [String: Int] { get }
    /// Run `body` with the calling thread on the runner's first CPU, where its workers are pinned.
    func pinned<T>(_ body: () throws -> T) rethrows -> T
    /// Run body(a, b) over chunks of [0, count) on the runner's pool while no run holds it, and wait for all of them.
    func parallelFor(_ count: Int, _ body: (Int, Int) -> Void)
}

public extension AntRunner {
    var dimensions: [String: Int] { [:] }
    func pinned<T>(_ body: () throws -> T) rethrows -> T { try body() }
    /// A runner without a pool runs the whole range on the calling thread.
    func parallelFor(_ count: Int, _ body: (Int, Int) -> Void) { if count > 0 { body(0, count) } }
}

public struct AntOptions: Sendable {
    /// Threads every op runs on; 0 lets the runner choose.
    public var threads: Int
    /// Little cores past `threads` that join the matrix products.
    public var productThreads: Int
    /// Workers pin from the `pinBase`-th fastest CPU.
    public var pinBase: Int
    /// Another session on the same file whose weights and repacked matrices this one shares.
    public var sharing: AntSession?
    /// One caller runs every decode step, so the session may keep the prediction state of lanes whose input didn't
    /// change. Otherwise each step runs every lane it's given, and its result depends on that call alone.
    public var ownsLanes: Bool
    /// The function this session runs, in a file that holds several (an image transformer's).
    public var function: String?
    /// Where a GPU may run the file (an image transformer's): its policy and selection settings. Nil, the default, keeps
    /// every run on the CPU kernels.
    public var gpu: AntGPUSelection?

    public init(threads: Int = 0, productThreads: Int = 0, pinBase: Int = 0, sharing: AntSession? = nil, ownsLanes: Bool = false,
                function: String? = nil, gpu: AntGPUSelection? = nil) {
        self.threads = threads; self.productThreads = productThreads; self.pinBase = pinBase; self.sharing = sharing; self.ownsLanes = ownsLanes
        self.function = function; self.gpu = gpu
    }
}

/// A model's GPU selection for an Ant Kernels file: the runtime policy by GPU class and what selection keys its
/// self-test results and crash markers by.
public struct AntGPUSelection: Sendable {
    public var policy: RuntimePolicy
    public var model: String
    public var revision: String
    public var sdk: String
    /// Where selection keeps its results; nil: beside the model's folder.
    public var cacheRoot: URL?

    public init(policy: RuntimePolicy, model: String, revision: String, sdk: String, cacheRoot: URL? = nil) {
        self.policy = policy; self.model = model; self.revision = revision; self.sdk = sdk; self.cacheRoot = cacheRoot
    }
}

public final class AntSession: InferenceSession, @unchecked Sendable {
    public typealias Make = @Sendable (_ path: String, _ options: AntOptions) throws -> any AntRunner
    private static let families = Mutex<[UInt32: Make]>([
        AntFamily.conformer.rawValue: { try ConformerRunner(path: $0, options: $1) },
        AntFamily.vision.rawValue: { try VisionRunner(path: $0, options: $1) },
        AntFamily.text.rawValue: { try TextRunner(path: $0, options: $1) },
        AntFamily.decoder.rawValue: { try AntDecoderRunner(path: $0, options: $1) },
        AntFamily.audio.rawValue: { try AudioRunner(path: $0, options: $1) },
        AntFamily.vit.rawValue: { try ViTRunner(path: $0, options: $1) },
        AntFamily.audiocnn.rawValue: { try AudioCNNRunner(path: $0, options: $1) },
        AntFamily.enhance.rawValue: { try EnhanceRunner(path: $0, options: $1) },
        AntFamily.diarizer.rawValue: { try DiarizerRunner(path: $0, options: $1) },
    ])

    /// Once a process, at the first session: ANT_ISA that names a set this CPU doesn't run, or no set at all, says so.
    private static let isaChecked: Void = {
        if let warning = CPUProfile.currentISAWarning { Log.warning(warning, source: "core") }
    }()

    /// Run `family`'s files with the runner `make` builds.
    public static func register(_ family: UInt32, _ make: @escaping Make) { families.withLock { $0[family] = make } }

    /// Runners that replace a family's for the sessions one task (and its child tasks) opens, and no others: what a test
    /// injects stays out of the sessions other tasks open in the same process.
    @TaskLocal public static var overrides: [UInt32: Make] = [:]

    /// `body` with `family`'s files run by the runner `make` builds, for the sessions it opens.
    public static func with<T>(_ family: UInt32, _ make: @escaping Make, _ body: () async throws -> T) async rethrows -> T {
        try await $overrides.withValue(overrides.merging([family: make]) { $1 }, operation: body)
    }

    public let family: UInt32
    public let runner: any AntRunner
    private let placement: GraphPlacement

    public init(modelPath: String, options: AntOptions = AntOptions()) throws {
        guard let header = AntContainer.header(atPath: modelPath) else {
            throw InferenceError.sessionUnavailable("\(modelPath) is not an Ant Kernels file")
        }
        let family = header.family
        // A version or family newer than this SDK's is the app's to fix, by updating the SDK, so it gets its own error.
        let versions = AntContainer.versions
        if header.version > versions.upperBound { throw AntKernelsError.newer(version: header.version, family: family) }
        guard versions.contains(header.version) else {
            throw InferenceError.sessionUnavailable(
                "\(modelPath) is an Ant Kernels file of version \(header.version), older than this SDK reads (\(versions.lowerBound)-\(versions.upperBound))")
        }
        guard let make = AntSession.overrides[family] ?? AntSession.families.withLock({ $0[family] }) else {
            throw AntKernelsError.newer(version: header.version, family: family)
        }
        _ = AntSession.isaChecked
        if let failure = kernelSelfTest() {
            throw InferenceError.sessionUnavailable("the Ant Kernels' self-test failed on this CPU: \(failure)")
        }
        self.family = family
        runner = try make(modelPath, options)
        placement = .antKernels(graph: GraphPlacement.graphName(modelPath: modelPath, modelBytes: nil),
                                backend: "CPU, \(CPUProfile.current.kind.rawValue)")
    }

    /// A second caller waits: each runner holds a lock for every run that shares its buffers. A conformer's encoder and a
    /// decode step on its own pool can run at the same time.
    public var runsConcurrently: Bool { false }

    /// WEB PROTOTYPE: a conformer session's model, which the browser's GPU port of the layers reads
    /// (its subsampler, weights and projection); nil for other families.
    public var conformerModel: ConformerModel? { (runner as? ConformerRunner)?.model }

    public func inputWidth(_ name: String) -> Int? { runner.inputWidth(name) }
    public var dimensions: [String: Int] { runner.dimensions }
    public func pinned<T>(_ body: () throws -> T) rethrows -> T { try runner.pinned(body) }
    /// Run body(a, b) over chunks of [0, count) on the session's pool, between runs (a conformer's encoder pool, under the
    /// lock its runs take), and wait for all of them. A caller's own work spread on the threads the session already has,
    /// such as a window's mel before its encode; a session without a pool runs it on the calling thread.
    public func parallelFor(_ count: Int, _ body: (Int, Int) -> Void) { runner.parallelFor(count, body) }

    public func run(inputs: [String: Tensor], outputs: [String], deviceId: String?) async throws -> [Tensor] {
        #if os(WASI)
        // A real suspension first. Wasm has no tail calls, so an `await` that returns without suspending resumes its
        // caller one call deeper: a caller looping over batches (Clips' 34 a transcript, Moderator's) grew the stack
        // every batch until Safari's worker ran out in the second call (RangeError, which no promise caught). Resumed
        // from the event loop, each batch starts on an empty stack.
        await Task.yield()
        #endif
        return try runSync(inputs: inputs, outputs: outputs)
    }

    /// `run` for callers that are not async: the kernels never suspend.
    public func runSync(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
        let out = try runner.run(inputs: inputs, outputs: outputs)
        #if !os(WASI)
        InferenceContext.runRecorder?.record(placement)
        #endif
        return out
    }
}

func float32(_ t: Tensor?, _ name: String, shape: [Int]? = nil) throws -> [Float] {
    guard let t, shape == nil || t.shape == shape!, let v = t.float32Values else {
        throw InferenceError.invalidTensor("\(name) must be float32\(shape.map { " \($0)" } ?? "")")
    }
    return v
}

/// A conformer (family 1): `mels` float32 [n, mels] and `keys` int32 [1] (frames attended to) give `frames` float32
/// [frames, width]; a TDT decode step gives `logits` [lanes, logits], `h` and `c` [lanes, 2, hidden] from `embed`
/// [lanes, hidden], `h`, `c` and `enc` [lanes, hidden], for the lanes `lanes` int32 [k] names. Lanes the step leaves out
/// keep their `h` and `c`.
final class ConformerRunner: AntRunner {
    let model: ConformerModel
    private var frames: [Float] = []
    private let encoding = Mutex(()), decoding = Mutex(())
    private let decodesAlone: Bool, ownsLanes: Bool

    init(path: String, options o: AntOptions) throws {
        let profile = CPUProfile.current
        let threads = o.threads > 0 ? o.threads : profile.encoderThreads
        let shared = (o.sharing?.runner as? ConformerRunner)?.model
        model = try ConformerModel(path: path, threads: threads, productThreads: max(o.productThreads, o.threads > 0 ? 0 : profile.productThreads),
                                   pinBase: o.pinBase, sharing: shared)
        decodesAlone = model.decodesBesideEncoder
        ownsLanes = o.ownsLanes
        var d = ["mels": model.encoder.mels, "width": model.outWidth, "maxFrames": model.encoder.maxFrames, "lanes": model.maxLanes]
        if let s = model.encoder.decodeStep { d["hidden"] = s.hidden; d["logits"] = s.logits }
        dimensions = d
    }

    func inputWidth(_ name: String) -> Int? { name == "mels" ? model.encoder.mels : nil }

    /// mels, width (frames' width), maxFrames, lanes (decode lanes at once), and with a decode step hidden and logits.
    /// Set once at init, so threads reading it first never race.
    let dimensions: [String: Int]

    func pinned<T>(_ body: () throws -> T) rethrows -> T { try model.pinned(body) }

    /// On the encoder's pool, under the lock an encode (and a decode step on that pool) holds.
    func parallelFor(_ count: Int, _ body: (Int, Int) -> Void) { encoding.withLock { _ in model.parallelFor(count, body) } }

    func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
        if outputs == ["frames"] { return [try encoding.withLock { _ in try encode(inputs) }] }
        if outputs == ["logits", "h", "c"] {
            return try decodesAlone ? decoding.withLock { _ in try decode(inputs) } : encoding.withLock { _ in try decode(inputs) }
        }
        throw InferenceError.invalidTensor("a conformer gives [frames] or [logits, h, c], not \(outputs)")
    }

    private func encode(_ inputs: [String: Tensor]) throws -> Tensor {
        let M = model.encoder.mels, W = model.outWidth
        guard let m = inputs["mels"], m.shape.count == 2, m.shape[1] == M, let mels = m.float32Values,
              let keys = inputs["keys"]?.int32Values?.first else {
            throw InferenceError.invalidTensor("mels [n, \(M)] float32 and keys [1] int32")
        }
        guard m.shape[0] > 0 else { throw InferenceError.invalidTensor("mels [n, \(M)] needs at least one frame, not 0") }
        let n = m.shape[0], most = (((n - 1) / 2 + 1 - 1) / 2 + 1 - 1) / 2 + 1
        if frames.count < most * W { frames = [Float](repeating: 0, count: most * W) }
        let k = mels.withUnsafeBufferPointer { mp in
            frames.withUnsafeMutableBufferPointer { model.encode(mels: mp.baseAddress!, n: n, keys: Int(keys), out: $0.baseAddress!) }
        }
        guard k > 0 else { throw InferenceError.runFailed("the conformer refused \(n) mel frames") }
        return Tensor(float32: Array(frames[0..<(k * W)]), shape: [k, W])
    }

    private func decode(_ inputs: [String: Tensor]) throws -> [Tensor] {
        guard let d = model.encoder.decodeStep else { throw InferenceError.sessionUnavailable("the file has no decode step") }
        let H = d.hidden
        guard let lanes = inputs["lanes"]?.int32Values, let e = inputs["embed"], e.element == .float32, e.shape.count == 2, e.shape[1] == H else {
            throw InferenceError.invalidTensor("lanes [k] int32 and embed [lanes, \(H)] float32")
        }
        let L = e.shape[0]
        guard L <= model.maxLanes, lanes.count <= L, Set(lanes).count == lanes.count, lanes.allSatisfy({ (0..<L).contains(Int($0)) }) else {
            throw InferenceError.invalidTensor("lanes: at most \(L), each once, each below \(L)")
        }
        func input(_ name: String, _ shape: [Int]) throws -> Tensor {
            guard let t = inputs[name], t.element == .float32, t.shape == shape else { throw InferenceError.invalidTensor("\(name) must be float32 \(shape)") }
            return t
        }
        let enc = try input("enc", [L, H]), hIn = try input("h", [L, 2, H]), cIn = try input("c", [L, 2, H])
        // The step leaves the lanes it doesn't run as they came in.
        var h = hIn.bytes, c = cIn.bytes, logits = [UInt8](repeating: 0, count: L * d.logits * 4)
        let active = lanes.map(Int.init)
        // Callers share the lane indices, so a cached lane may hold another caller's state, and the number of rows the
        // prediction network runs over changes its bits.
        if !ownsLanes { model.forgetDecodeLanes() }
        e.bytes.withUnsafeBytes { ep in enc.bytes.withUnsafeBytes { np in hIn.bytes.withUnsafeBytes { hi in cIn.bytes.withUnsafeBytes { ci in
            logits.withUnsafeMutableBytes { lp in h.withUnsafeMutableBytes { ho in c.withUnsafeMutableBytes { co in
                func f(_ p: UnsafeRawBufferPointer) -> UnsafePointer<Float> { p.baseAddress!.assumingMemoryBound(to: Float.self) }
                func m(_ p: UnsafeMutableRawBufferPointer) -> UnsafeMutablePointer<Float> { p.baseAddress!.assumingMemoryBound(to: Float.self) }
                model.decodeSteps(lanes: active, embed: f(ep), hIn: f(hi), cIn: f(ci), enc: f(np), logits: m(lp), logitStride: d.logits, count: d.logits,
                                  hOut: m(ho), cOut: m(co))
            }}}
        }}}}
        return [try Tensor(element: .float32, shape: [L, d.logits], bytes: logits), try Tensor(element: .float32, shape: [L, 2, H], bytes: h),
                try Tensor(element: .float32, shape: [L, 2, H], bytes: c)]
    }
}

/// An audio and text convolution network (family 9, Align's cascade): `mel` float32 [n, 1, mels, frames], `text_bytes`
/// int32 [n, text_len], `language_id` and `boundary_kind` int32 [n] give one stage's `logits` float32 [n, frames], the
/// stage named by the output (the file's stage names, "coarse" and "fine" for Align). An id outside its table is refused.
final class AudioCNNRunner: AntRunner {
    let net: AudioCNNNet
    private let running = Mutex(())

    /// Threads: the CPU profile's item count (every CPU up to 8 on Arm phones), unless the options say; a batch's items
    /// go to them one at a time.
    init(path: String, options o: AntOptions) throws {
        net = try AudioCNNNet(path: path, threads: o.threads > 0 ? o.threads : CPUProfile.current.itemThreads)
        var d = ["mels": net.mels, "text_len": net.textLen]
        for (name, f) in zip(net.names, net.frames) { d["frames.\(name)"] = f }
        dimensions = d
    }

    /// mels, text_len, and frames.<stage> per stage. Set once at init.
    let dimensions: [String: Int]

    func inputWidth(_ name: String) -> Int? {
        switch name {
        case "mel": net.mels
        case "text_bytes": net.textLen
        default: nil
        }
    }

    func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
        guard outputs.count == 1, let stage = net.stage(named: outputs[0]) else {
            throw InferenceError.invalidTensor("an audiocnn file gives one stage's logits, named \(net.names), not \(outputs)")
        }
        let T = net.frames[stage], M = net.mels, L = net.textLen
        guard let m = inputs["mel"], m.shape.count == 4, m.shape[1] == 1, m.shape[2] == M, m.shape[3] == T, let mel = m.float32Values else {
            throw InferenceError.invalidTensor("mel must be float32 [n, 1, \(M), \(T)]")
        }
        let n = m.shape[0]
        guard n > 0 else { return [Tensor(float32: [], shape: [0, T])] }
        func ids(_ name: String, _ shape: [Int]) throws -> [Int32] {
            guard let t = inputs[name], t.shape == shape, let v = t.int32Values else {
                throw InferenceError.invalidTensor("\(name) must be int32 \(shape)")
            }
            return v
        }
        let bytes = try ids("text_bytes", [n, L]), langs = try ids("language_id", [n]), kinds = try ids("boundary_kind", [n])
        var logits = [Float](repeating: 0, count: n * T)
        try bytes.withUnsafeBufferPointer { b in try langs.withUnsafeBufferPointer { l in try kinds.withUnsafeBufferPointer { k in
            if let why = net.refusal(bytes: b, langs: l, kinds: k) { throw InferenceError.invalidTensor(why) }
            mel.withUnsafeBufferPointer { mp in logits.withUnsafeMutableBufferPointer { out in
                running.withLock { _ in
                    net.run(stage: stage, n: n, mel: mp.baseAddress!, bytes: b.baseAddress!, langs: l.baseAddress!, kinds: k.baseAddress!,
                            into: out.baseAddress!)
                }
            }}
        }}}
        return [Tensor(float32: logits, shape: [n, T])]
    }
}

/// A query-based speaker diarizer (family 7, Who's EEND-M2F), as the two graphs per window the model calls: `mel`
/// float32 [1, T, mels] gives `memory` [1, T / down, width] and `frames` [1, T, width]; `memory` with the frames in
/// pieces `frames_0`, `frames_1`, ... [1, T_i, width] gives `presence` [1, queries], `queries` [1, queries, width] and
/// the mask logits in the same pieces, `masks_0`, ... [1, queries, T_i]. T is any multiple of `down` up to the file's
/// `maxFrames`, so one file serves every window.
final class DiarizerRunner: AntRunner {
    let model: DiarizerModel
    private let running = Mutex(())
    let dimensions: [String: Int]

    init(path: String, options o: AntOptions) throws {
        model = try DiarizerModel(path: path, threads: o.threads > 0 ? o.threads : CPUProfile.current.encoderThreads, pinBase: o.pinBase)
        dimensions = ["mels": model.mels, "width": model.width, "queries": model.queryCount, "down": model.down, "maxFrames": model.maxFrames]
    }

    func inputWidth(_ name: String) -> Int? {
        name == "mel" ? model.mels : name == "memory" || name.hasPrefix("frames_") ? model.width : nil
    }

    func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
        let W = model.width, N = model.queryCount
        do {
            if let mel = inputs["mel"] {
                guard mel.shape.count == 3, mel.shape[0] == 1, mel.shape[2] == model.mels else {
                    throw InferenceError.invalidTensor("mel must be float32 [1, frames, \(model.mels)]")
                }
                let T = mel.shape[1], L = T / model.down
                let x = try float32(mel, "mel")
                var memory = [Float](repeating: 0, count: L * W), frames = [Float](repeating: 0, count: T * W)
                try running.withLock { _ in
                    try x.withUnsafeBufferPointer { m in
                        try memory.withUnsafeMutableBufferPointer { mm in
                            try frames.withUnsafeMutableBufferPointer { f in
                                try model.encode(mel: m.baseAddress!, frames: T, memory: mm.baseAddress!, into: f.baseAddress!)
                            }
                        }
                    }
                }
                return try outputs.map {
                    switch $0 {
                    case "memory": Tensor(float32: memory, shape: [1, L, W])
                    case "frames": Tensor(float32: frames, shape: [1, T, W])
                    default: throw InferenceError.invalidTensor("the encoder gives memory and frames, not \($0)")
                    }
                }
            }
            guard let mem = inputs["memory"], mem.shape.count == 3, mem.shape[0] == 1, mem.shape[2] == W else {
                throw InferenceError.invalidTensor("a diarizer run takes mel, or memory float32 [1, low, \(W)] and frames_0, ...")
            }
            var pieces: [Int] = [], frames: [Float] = []
            while let t = inputs["frames_\(pieces.count)"] {
                guard t.shape.count == 3, t.shape[0] == 1, t.shape[2] == W else {
                    throw InferenceError.invalidTensor("frames_\(pieces.count) must be float32 [1, frames, \(W)]")
                }
                frames += try float32(t, "frames_\(pieces.count)")
                pieces.append(t.shape[1])
            }
            guard !pieces.isEmpty else { throw InferenceError.invalidTensor("the queries take frames_0, frames_1, ...") }
            let T = pieces.reduce(0, +), L = mem.shape[1]
            let memory = try float32(mem, "memory")
            var presence = [Float](repeating: 0, count: N), queries = [Float](repeating: 0, count: N * W), masks = [Float](repeating: 0, count: N * T)
            try running.withLock { _ in
                try memory.withUnsafeBufferPointer { m in
                    try frames.withUnsafeBufferPointer { f in
                        try presence.withUnsafeMutableBufferPointer { p in
                            try queries.withUnsafeMutableBufferPointer { q in
                                try masks.withUnsafeMutableBufferPointer { k in
                                    try model.queries(memory: m.baseAddress!, low: L, frames: f.baseAddress!, count: T, presence: p.baseAddress!,
                                                      queries: q.baseAddress!, masks: k.baseAddress!)
                                }
                            }
                        }
                    }
                }
            }
            var starts = [0]
            for p in pieces { starts.append(starts.last! + p) }
            return try outputs.map { name in
                switch name {
                case "presence": return Tensor(float32: presence, shape: [1, N])
                case "queries": return Tensor(float32: queries, shape: [1, N, W])
                default:
                    guard name.hasPrefix("masks_"), let i = Int(name.dropFirst(6)), pieces.indices.contains(i) else {
                        throw InferenceError.invalidTensor("the queries give presence, queries and masks_0 to masks_\(pieces.count - 1), not \(name)")
                    }
                    var out = [Float](repeating: 0, count: N * pieces[i])
                    for n in 0..<N {
                        out.replaceSubrange((n * pieces[i])..<((n + 1) * pieces[i]), with: masks[(n * T + starts[i])..<(n * T + starts[i + 1])])
                    }
                    return Tensor(float32: out, shape: [1, N, pieces[i]])
                }
            }
        } catch let e as DiarizerInputError {
            throw InferenceError.invalidTensor(e.description)
        }
    }
}

/// An image network (family 2): `image` float32 [1, H, W, C] pixels in 0-255 give `scores` float32 [1, outputs], or,
/// for a file of heads, each head by its name as float32 [1, channels, height, width].
final class VisionRunner: AntRunner {
    #if arch(arm64) || arch(x86_64) || os(WASI)
    let net: VisionNet
    private let running = Mutex(())

    /// Threads: the CPU profile's (CPUProfile.visionThreads), unless the options say. Activation scales per 32 inputs:
    /// on 164 photos, using one scale per pixel instead doubled the distance from fp32.
    init(path: String, options o: AntOptions) throws {
        net = try VisionNet(path: path, threads: o.threads > 0 ? o.threads : CPUProfile.current.visionThreads, activationBlock: 32)
    }

    func inputWidth(_ name: String) -> Int? { name == "image" ? net.inputWidth : nil }

    /// One tensor per requested name, in the order asked.
    func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
        let names = net.heads.isEmpty ? ["scores"] : net.heads.map(\.name)
        if let unknown = outputs.first(where: { !names.contains($0) }) {
            throw InferenceError.invalidTensor("this image network gives \(names.joined(separator: ", ")), not \(unknown)")
        }
        guard !outputs.isEmpty else { return [] }
        let shape = [1, net.inputHeight, net.inputWidth, net.inputChannels]
        let pixels = try float32(inputs["image"], "image", shape: shape)
        if net.heads.isEmpty {
            let scores = Tensor(float32: running.withLock { _ in net.run(pixels: pixels) }, shape: [1, net.outputs])
            return outputs.map { _ in scores }
        }
        let counts = net.heads.map { $0.channels * $0.height * $0.width }
        let buffers = counts.map { UnsafeMutablePointer<Float>.allocate(capacity: $0) }
        defer { for b in buffers { b.deallocate() } }
        running.withLock { _ in pixels.withUnsafeBufferPointer { net.run(pixels: $0.baseAddress!, heads: buffers) } }
        return outputs.map { name in
            let j = net.heads.firstIndex { $0.name == name }!, h = net.heads[j]
            return Tensor(float32: Array(UnsafeBufferPointer(start: buffers[j], count: counts[j])), shape: [1, h.channels, h.height, h.width])
        }
    }
    #else
    init(path: String, options: AntOptions) throws { throw InferenceError.sessionUnavailable("image networks run on arm64 and x86-64 only") }
    func inputWidth(_ name: String) -> Int? { nil }
    func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] { [] }
    #endif
}

#if os(WASI)
import CAntKernels

/// WEB PROTOTYPE: a session on an Ant Kernels file the page handed over as bytes. A browser has no
/// file system to map from, so the bytes are copied once into the module's memory and registered under `name`, where
/// the kernels' map finds them; they stay for the module's life.
/// The file the page wrote into this module's memory itself (antRegisterWebFile), if any: the session opens on it.
nonisolated(unsafe) public var antWebFile: String? = nil

public func antRegisterWebFile(name: String, pointer: Int, bytes: Int) {
    ant_register_file(name, UnsafeMutableRawPointer(bitPattern: pointer), bytes)
    antWebFile = name
}

/// A session on the file the page registered.
public func antWebSession(registered name: String, function: String? = nil, sharing: AntSession? = nil) throws -> AntSession {
    try AntSession(modelPath: name, options: AntOptions(threads: 1, productThreads: 1, sharing: sharing, ownsLanes: true, function: function))
}

/// A licensed session on the file the page registered, for multi-file or multi-function models in ant-web.
public func antWebLicensedSession(registered name: String, function: String? = nil, sharing: AntSession? = nil,
                                  sdk: SDKInfo) throws -> any InferenceSession {
    licensed(try antWebSession(registered: name, function: function, sharing: sharing), sdk: sdk)
}

public func antWebSession(name: String, bytes: [UInt8]) throws -> AntSession {
    let p = UnsafeMutableRawPointer.allocate(byteCount: max(bytes.count, 1), alignment: 64)
    bytes.withUnsafeBytes { p.copyMemory(from: $0.baseAddress!, byteCount: bytes.count) }
    ant_register_file(name, p, bytes.count)
    return try AntSession(modelPath: name, options: AntOptions(threads: 1, productThreads: 1, ownsLanes: true))
}
#endif

/// An image transformer (family 5): one function of the file per session. `image` float32 [1, C, H, W] in 0-1 gives
/// the function's outputs by name, float32 [1, c, h, w]. Sessions on the same file share one model through
/// `AntOptions.sharing`, and take turns on it.
final class ViTRunner: AntRunner {
    final class Shared {
        let model: ViTModel
        let running = Mutex(())
        #if canImport(CAntGPU)
        /// The GPU every function runs on, under `running`; nil after a run-time failure, which leaves the CPU kernels.
        var gpu: ViTVulkan?
        #endif
        init(_ model: ViTModel) { self.model = model }
    }
    let shared: Shared
    let function: ViTModel.Function

    init(path: String, options o: AntOptions) throws {
        if let other = o.sharing?.runner as? ViTRunner {
            shared = other.shared
        } else {
            let p = CPUProfile.current
            let v = p.vitThreads
            let threads = o.threads > 0 ? o.threads : v.threads
            shared = Shared(try ViTModel(path: path, threads: threads, productThreads: max(o.productThreads, o.threads > 0 ? 0 : v.product),
                                         pinBase: o.pinBase))
            #if canImport(CAntGPU)
            if let g = o.gpu { shared.gpu = Self.selectGPU(shared, path: path, selection: g) }
            #endif
        }
        let fns = shared.model.functions
        guard let name = o.function ?? (fns.count == 1 ? fns[0].name : nil) else {
            throw InferenceError.sessionUnavailable("the file holds \(fns.map(\.name)); name the function to run")
        }
        guard let f = fns.first(where: { $0.name == name }) else {
            throw InferenceError.sessionUnavailable("the file has no function \(name): \(fns.map(\.name))")
        }
        function = f
    }

    #if canImport(CAntGPU)
    /// The GPU `s`'s functions run on, if one passes selection. The self-test's CPU side takes the requests' turn on the
    /// model (`running`): one left past its deadline goes on after selection returns, and never runs beside a request.
    static func selectGPU(_ s: Shared, path: String, selection g: AntGPUSelection) -> ViTVulkan? {
        ViTGPU.select(model: s.model, path: path, selection: g) { name, image, shape in
            try s.running.withLock { _ in try s.model.run(name, image: image, shape: shape) }
        }
    }
    #endif

    func inputWidth(_ name: String) -> Int? {
        function.ink ? (name == "x" ? function.channels : nil) : (name == "image" ? function.width : nil)
    }
    /// An ink function's points (`height`) and channels; an image function's height, width and channels.
    var dimensions: [String: Int] { ["height": function.height, "width": function.width, "channels": function.channels] }
    func pinned<T>(_ body: () throws -> T) rethrows -> T { try shared.model.pinned(body) }

    /// One tensor per requested name, in the order asked.
    func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
        if let unknown = outputs.first(where: { function.shape(of: $0) == nil }) {
            throw InferenceError.invalidTensor("\(function.name) gives \(function.outputs.map(\.name)), not \(unknown)")
        }
        if function.ink { return try runInk(inputs: inputs, outputs: outputs) }
        let shape = [1, function.channels, function.height, function.width]
        let image = try float32(inputs["image"], "image", shape: shape)
        let out = try shared.running.withLock { _ in
            #if canImport(CAntGPU)
            if let g = shared.gpu {
                do { return try image.withUnsafeBufferPointer { try g.run(function.name, image: $0.baseAddress!, shape: shape) } } catch {
                    Log.warning("\(g.deviceName) failed running \(function.name) (\(error)); the CPU kernels run it from now on.", source: "ant")
                    shared.gpu = nil
                }
            }
            #endif
            return try image.withUnsafeBufferPointer { try shared.model.run(function.name, image: $0.baseAddress!, shape: shape) }
        }
        return outputs.map { Tensor(float32: out[$0]!.values, shape: out[$0]!.shape) }
    }

    /// An ink function: `x` float32 [1, S, C] and `stroke` int32 [1, S], on the CPU kernels.
    private func runInk(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
        let S = function.height
        let x = try float32(inputs["x"], "x", shape: [1, S, function.channels])
        guard let st = inputs["stroke"], st.shape == [1, S], let stroke = st.int32Values else {
            throw InferenceError.invalidTensor("stroke must be int32 [1, \(S)]")
        }
        let out: [String: (shape: [Int], values: [Float])]
        do {
            out = try shared.running.withLock { _ in
                try x.withUnsafeBufferPointer { xp in
                    try stroke.withUnsafeBufferPointer { try shared.model.run(function.name, x: xp.baseAddress!, stroke: $0.baseAddress!) }
                }
            }
        } catch ViTModel.Failure.stroke(let point, let id, let strokes) {
            throw InferenceError.invalidTensor("stroke: point \(point) has stroke \(id), outside 0-\(strokes - 1)")
        }
        return outputs.map { Tensor(float32: out[$0]!.values, shape: out[$0]!.shape) }
    }
}
#endif
