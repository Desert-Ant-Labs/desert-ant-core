// What this CPU is, and the settings each class of CPU runs fastest with: chosen once, from its features and topology.
import CAntKernels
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

/// An ANT_* switch: on only when set to "1"; unset, empty, "0" or anything else is off.
func antFlag(_ name: String) -> Bool { antSetting(name) == "1" }
/// An ANT_* setting's value, nil when unset or empty.
func antSetting(_ name: String) -> String? { getenv(name).map { String(cString: $0) }.flatMap { $0.isEmpty ? nil : $0 } }

/// The kernels this process runs: the profile's instruction set, with its attention cutoff.
let kernels: ant_kernels = {
    ant_set_attention_direct_bytes(CPUProfile.current.attentionDirectBytes)
    return ant_kernels_for(CPUProfile.current.isa)!.pointee
}()

/// The settings a class of CPU runs Voz's encoder and decode step fastest with.
public struct CPUProfile: Sendable {
    public enum Kind: String, Sendable {
        /// Arm with the dot product, every core alike (Raspberry Pi 5).
        case armBig
        /// Arm with the dot product, big and little cores (QCS8275, phones).
        case armBigLittle
        /// Armv8.0 without the dot product (Raspberry Pi 4).
        case armV8
        /// x86 with AVX-512 VNNI (Zen 4).
        case x86AVX512
        /// Other x86: AVX2 or AVX-VNNI, hybrid P and E cores included (Lunar Lake).
        case x86
    }

    public let kind: Kind
    /// The instruction set whose kernels run.
    let isa: ant_isa
    /// One-row products run at memory speed, so a few threads read the weights as fast as many.
    let fastOneRow: Bool
    /// x86: the per-row VNNI products and attention, and the transposed activations of the block-scaled ones.
    let vnni: Bool
    /// CPUs this process may use, and how many of them are big.
    public let cpus: Int, bigCores: Int
    /// Encoders running at once, each on its own share of the cores.
    public let encodeDepth: Int
    /// Threads per encoder for every op but the matrix products.
    public let encoderThreads: Int
    /// Threads per encoder for the matrix products: past encoderThreads, little cores join.
    public let productThreads: Int
    /// Panels a little core leaves to the big ones, per big thread, so a little core never finishes last.
    let littleReserve: Int
    /// Keep the encoder's calling thread on the fastest CPU for each window.
    let pinCaller: Bool
    /// Microseconds a pool worker spins between jobs before it sleeps.
    let spinMicros: Int
    /// Products with K at most tokenBlockMaxK over more tokens than this split the tokens into blocks of this many,
    /// so a block's activations stay in cache across the panels (0: off). tokenBlockPanels panels per chunk (0: all of
    /// a block's), one panel at a time over the block's tiles when panelOuter.
    let tokenBlock: Int, tokenBlockMaxK: Int, tokenBlockPanels: Int, panelOuter: Bool
    /// A chunk of a product takes max(1, panels / 128) x max(1, K / chunkK) panels.
    let chunkK: Int
    /// The Armv8.0 product over K in blocks of this many inputs once K is longer (0: off).
    let kSplit: Int
    /// Little cores take attention's query blocks too.
    let wideAttention: Bool
    /// Little cores take the row and channel ops too: the products' quantize (with the down projections' SiLU), the
    /// depthwise convolution, GLU, LayerNorm and the subsampler's flatten. Measured slower wide, and left to the big
    /// cores: attention's per-head prep, the subsampler's convolutions and the residual LayerNorm pairs.
    let wideRows: Bool
    /// Windows the decode step runs side by side.
    public let decodeLanes: Int
    /// The decode step on a thread of its own, beside the encoder. Which windows share a step then depends on when the
    /// encoder finishes them, which changes no transcript: a product sums each row in the same order however many rows
    /// it takes (ant_block_mul_fn), so a window decodes to the same bits beside any others and at any lane count.
    public let decodeBesideEncoder: Bool
    /// Threads of the decode step's own pool when it runs after the encoder (0: the encoder's pool).
    let decodeThreads: Int
    /// x86: inputs per activation scale of the per-row int8 product, and of attention's score products (0: the row).
    let productGroup: Int, attentionGroup: Int
    /// Threads for a mel graph run beside the kernels (0: that runtime's own choice). Nothing reads it since the Ant
    /// Kernels compute Voz's mel themselves.
    public let melThreads: Int
    /// The decoder's attention takes its direct form while one key-value head's keys and values fit in this many bytes,
    /// its tiled form past that: the point where the direct form's stream of them falls out of cache. ANT_ATTENTION_DIRECT
    /// (bytes) overrides it.
    public let attentionDirectBytes: Int
    /// Threads an image network (VisionNet) runs every op on, the caller included.
    public let visionThreads: Int
    /// Physical cores among the big CPUs (ant_cpu_big_cores).
    public let physicalCores: Int
    /// Threads for independent items handed out one at a time, as audiocnn's crops are: on Arm phones every CPU up to 8,
    /// since a slower core just takes fewer items and nothing waits on an even split (Galaxy S8+, Snapdragon 835: Align
    /// 308ms a refine on 7 against 403ms on 4; A059: 104ms against 112ms). Elsewhere the vision count.
    public let itemThreads: Int

    public static let current = CPUProfile()
    static let isaNames: [String: ant_isa] = ["scalar": ANT_ISA_SCALAR, "neon": ANT_ISA_NEON, "dotprod": ANT_ISA_DOTPROD, "i8mm": ANT_ISA_I8MM,
                                              "avx2": ANT_ISA_AVX2, "avxvnni": ANT_ISA_AVXVNNI, "avx512": ANT_ISA_AVX512, "sme2": ANT_ISA_SME2]

    /// Every core up to 4 where the cores are alike (Raspberry Pi 5: 4 threads at 26ms a crop against 47ms on the 2 that
    /// half the cores gave). On big and little cores, the big ones, and no fewer than half the CPUs: an op splits evenly
    /// and its last share sets its time, and 4 threads on phones' 8 cores measured fastest. 4 at most on Arm: past that
    /// the ops are too small to split. On x86 one thread per physical core of the big ones, up to 8, within the CPUs the
    /// process may use: Moderator's 384x384 crop took 4.78ms on 8 threads against 7.70ms on 4 (Ryzen 7 255, 8 cores) and
    /// 3.60ms against 4.90ms (Ryzen 9 9950X3D), and a core's second hardware thread adds nothing to these products.
    static func visionThreads(kind: Kind, cpus: Int, bigCores: Int, physicalCores: Int) -> Int {
        let cores = max(1, cpus)
        switch kind {
        case .armBigLittle: return min(4, max(bigCores, cores / 2), cores)
        case .armBig, .armV8: return min(4, cores)
        case .x86AVX512, .x86: return min(8, max(1, physicalCores), cores)
        }
    }

    /// Threads a ViT (ViTRunner) runs every op on, and the product threads beside them. On x86 visionThreads for both,
    /// not encoderThreads, which is a quarter of the CPUs so Voz's four encoders can run at once; a ViT runs one function
    /// at a time. Same bits at both counts; median of 5 alternating rounds, visionThreads against encoderThreads:
    ///
    ///     Host (encoderThreads, visionThreads)  Eye photo_peak  Eye faces_analyze  Ear            Groove         Shapes
    ///     Ryzen 7 255, Linux (4, 8)             60.5 / 100.5ms  2.63 / 3.57ms      37.4 / 65.5ms  46.3 / 80.5ms  1.54 / 2.43ms
    ///     Ryzen 7 7730U, Windows (2, 8)         201 / 338ms     4.08 / 6.62ms      121 / 220ms    104 / 220ms    4.37 / 7.21ms
    ///     Ryzen 9 9950X3D, Linux (8, 8)         29.8 / 29.7ms   0.93 / 0.93ms      19.1 / 19.1ms  30.5 / 30.5ms  0.80 / 0.81ms
    ///
    /// 16 threads on the 9950X3D would help Ear (14.0 against 19.2ms) and Groove (20.8 against 30.4ms) but cost Shapes
    /// (0.92 against 0.80ms) and Eye's faces_analyze (1.50 against 0.94ms), so the cap stays 8. Arm keeps encoderThreads
    /// and productThreads.
    static func vitThreads(kind: Kind, encoderThreads: Int, productThreads: Int, visionThreads: Int) -> (threads: Int, product: Int) {
        switch kind {
        case .x86AVX512, .x86: return (visionThreads, visionThreads)
        case .armBig, .armBigLittle, .armV8: return (encoderThreads, productThreads)
        }
    }

    /// ``vitThreads(kind:encoderThreads:productThreads:visionThreads:)`` for this CPU.
    public var vitThreads: (threads: Int, product: Int) {
        Self.vitThreads(kind: kind, encoderThreads: encoderThreads, productThreads: productThreads, visionThreads: visionThreads)
    }

    /// Threads a text encoder (TextRunner) runs every op on, and the product threads beside them. On x86 one per physical
    /// core for both, with no cap: encoderThreads x encodeDepth gave every CPU, SMT siblings included, and products a
    /// quarter of them. Unlike a ViT's ops, a text window's products and attention keep 16 cores busy, so the ViTs' cap
    /// of 8 would cost the 9950X3D 9% on a full window. Same bits at every count; median ms over 40 runs, the old
    /// counts (threads/products) against one per physical core:
    ///
    ///     Host (old, new)                     Toxic 126 tokens  Toxic 32 tokens  Gist 126 tokens  Emo 32 tokens
    ///     Ryzen 7 255, Linux (16/4, 8)        24.8 / 22.5       4.96 / 4.39      2.04 / 2.04      0.27 / 0.22
    ///     Ryzen 9 9950X3D, Linux (32/8, 16)   15.4 / 13.8       3.15 / 2.61      1.25 / 1.20      0.26 / 0.21
    ///     Ryzen 7 7730U, Windows (8/2, 8)     69.4 / 66.4       13.7 / 12.5      2.61 / 2.57      0.46 / 0.39
    ///
    /// The 9950X3D at 8 took 16.9ms on the full window. Arm keeps encoderThreads x encodeDepth and productThreads.
    static func textThreads(kind: Kind, encoderThreads: Int, encodeDepth: Int, productThreads: Int, cpus: Int,
                            physicalCores: Int) -> (threads: Int, product: Int) {
        switch kind {
        case .x86AVX512, .x86:
            let n = min(max(1, physicalCores), max(1, cpus))
            return (n, n)
        case .armBig, .armBigLittle, .armV8: return (encoderThreads * encodeDepth, productThreads)
        }
    }

    /// ``textThreads(kind:encoderThreads:encodeDepth:productThreads:cpus:physicalCores:)`` for this CPU.
    public var textThreads: (threads: Int, product: Int) {
        Self.textThreads(kind: kind, encoderThreads: encoderThreads, encodeDepth: encodeDepth, productThreads: productThreads, cpus: cpus,
                         physicalCores: physicalCores)
    }

    /// What to warn about ANT_ISA when it doesn't name the kernel set that runs (`ran`): nil when it does or is unset.
    public static func isaWarning(requested: String?, ran: ant_isa) -> String? {
        guard let requested, !requested.isEmpty else { return nil }
        let running = String(cString: ant_isa_name(ran))
        if requested == running { return nil }
        if ant_isa_named(requested) >= 0 { return "ANT_ISA=\(requested) doesn't run on this CPU, so \(running) runs" }
        return "ANT_ISA=\(requested) names no kernel set (scalar, neon, dotprod, i8mm, sme2 on Arm; scalar, avx2, avxvnni, avx512 "
            + "on x86), so \(running) runs"
    }
    /// isaWarning for this process.
    public static var currentISAWarning: String? {
        isaWarning(requested: getenv("ANT_ISA").map { String(cString: $0) }, ran: current.isa)
    }

    static func itemThreads(kind: Kind, cpus: Int, bigCores: Int, physicalCores: Int = 8) -> Int {
        switch kind {
        case .armV8, .armBigLittle: return min(8, max(1, cpus))
        case .armBig, .x86AVX512, .x86: return visionThreads(kind: kind, cpus: cpus, bigCores: bigCores, physicalCores: physicalCores)
        }
    }
    init() {
        var n: Int32 = 0, b: Int32 = 0
        ant_cpu_topology(&n, &b)
        cpus = max(1, Int(n)); bigCores = max(1, min(Int(b), cpus))
        let best = ant_cpu_isa()
        #if canImport(Darwin)
        // Apple cores issue SMMLA at half the dot product's rate.
        var chosen = best == ANT_ISA_I8MM ? ANT_ISA_DOTPROD : best
        #else
        var chosen = best
        #endif
        // ANT_ISA (scalar, neon, dotprod, i8mm, sme2, avx2, avxvnni, avx512) picks a set this CPU runs, for tests.
        if let v = antSetting("ANT_ISA"),
           let forced = CPUProfile.isaNames[v], forced.rawValue <= best.rawValue, ant_kernels_for(forced) != nil {
            chosen = forced
        }
        isa = chosen
        switch isa {
        case ANT_ISA_AVX512: kind = .x86AVX512
        case ANT_ISA_AVX2, ANT_ISA_AVXVNNI: kind = .x86
        case ANT_ISA_DOTPROD, ANT_ISA_I8MM, ANT_ISA_SME2: kind = bigCores < cpus ? .armBigLittle : .armBig
        default:
            #if arch(x86_64)
            kind = .x86
            #else
            kind = .armV8
            #endif
        }
        let fastLittle = kind == .armBigLittle && ant_cpu_slowest_percent() >= 55
        fastOneRow = isa != ANT_ISA_SCALAR && isa != ANT_ISA_NEON
        vnni = isa == ANT_ISA_AVXVNNI || isa == ANT_ISA_AVX512
        switch kind {
        case .armBig:
            encodeDepth = 1; encoderThreads = min(4, cpus); productThreads = encoderThreads
            littleReserve = 0; pinCaller = false; spinMicros = 2000
            tokenBlock = 96; tokenBlockMaxK = 4096; tokenBlockPanels = 8; panelOuter = true; chunkK = 1024; kSplit = 0
            wideAttention = false; decodeLanes = 24; decodeBesideEncoder = false; decodeThreads = 0; melThreads = 0
        case .armBigLittle:
            encodeDepth = 1; encoderThreads = min(4, bigCores); productThreads = max(encoderThreads, cpus - 1)
            // No items held back from little cores at 55% or more of the prime core's speed: with the row ops wide too,
            // holding 2 per big thread back made the big cores finish every product alone (S26: 45.3x against 43.2x hot,
            // 3 rounds). Slower little cores (42-44% on the other phones and the QCS8275) keep the reserve.
            littleReserve = fastLittle ? 0 : 2; pinCaller = true; spinMicros = 8000
            tokenBlock = 256; tokenBlockMaxK = 512; tokenBlockPanels = 0; panelOuter = false; chunkK = 4096; kSplit = 0
            wideAttention = true; decodeLanes = 7; decodeBesideEncoder = true; decodeThreads = 0; melThreads = cpus
        case .armV8:
            encodeDepth = 1; encoderThreads = min(4, cpus); productThreads = encoderThreads
            littleReserve = 0; pinCaller = true; spinMicros = 2000
            tokenBlock = 0; tokenBlockMaxK = 0; tokenBlockPanels = 0; panelOuter = false; chunkK = 1024; kSplit = 1024
            wideAttention = false; decodeLanes = 24; decodeBesideEncoder = false; decodeThreads = 0; melThreads = 0
        case .x86AVX512:
            encodeDepth = 4; encoderThreads = max(1, cpus / 4); productThreads = encoderThreads
            littleReserve = 0; pinCaller = false; spinMicros = 2000
            tokenBlock = 0; tokenBlockMaxK = 0; tokenBlockPanels = 0; panelOuter = false; chunkK = 1024; kSplit = 0
            wideAttention = false; decodeLanes = 24; decodeBesideEncoder = false; decodeThreads = max(1, cpus / 2); melThreads = 0
        case .x86:
            encodeDepth = 4; encoderThreads = max(1, cpus / 4); productThreads = encoderThreads
            littleReserve = 0; pinCaller = false; spinMicros = 8000
            tokenBlock = 0; tokenBlockMaxK = 0; tokenBlockPanels = 0; panelOuter = false; chunkK = 1024; kSplit = 0
            wideAttention = false; decodeLanes = 7; decodeBesideEncoder = true; decodeThreads = 0; melThreads = 0
        }
        wideRows = fastLittle
        let direct: Int = switch kind {
        case .armBig: 256 << 10
        case .armBigLittle: 1 << 20
        case .armV8: 128 << 10
        case .x86AVX512, .x86: 1 << 20
        }
        attentionDirectBytes = antSetting("ANT_ATTENTION_DIRECT").flatMap { Int($0) } ?? direct
        physicalCores = max(1, Int(ant_cpu_big_cores()))
        visionThreads = Self.visionThreads(kind: kind, cpus: cpus, bigCores: bigCores, physicalCores: physicalCores)
        itemThreads = Self.itemThreads(kind: kind, cpus: cpus, bigCores: bigCores, physicalCores: physicalCores)
        (productGroup, attentionGroup) = CPUProfile.activationGroups(isa)
    }

    /// Both VNNI instruction sets run the same per-row product and int8 attention, so they take the same activation
    /// scales: a lane that scaled per row instead would give other transcripts from the same weights.
    static func activationGroups(_ isa: ant_isa) -> (product: Int, attention: Int) {
        isa == ANT_ISA_AVXVNNI || isa == ANT_ISA_AVX512 ? (1024, 32) : (0, 0)
    }
}
