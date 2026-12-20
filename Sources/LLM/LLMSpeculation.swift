#if canImport(AntKernels)
#if os(Android)
// Not Foundation on Android: it links ICU into the library. The tokenizer and chat templates use the host's regex
// and JSON there instead.
import FoundationEssentials
#else
import Foundation
#endif
#if os(Windows)
import WinSDK
#endif
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
#if canImport(CAntCUDAShim)
import CAntCUDAShim
#endif

extension LLMSpeculativeMethod {
    /// The draft a model of this family has when it doesn't say which one ran: Gemma 4 may have either kind.
    init?(family: UInt32) {
        switch family {
        case AntLLMFamily.qwen35.rawValue, AntLLMFamily.hybrid.rawValue, AntLLMFamily.inkling.rawValue: self = .mtp
        case AntLLMFamily.dense.rawValue, AntLLMFamily.gptoss.rawValue: self = .eagle3
        case museGlimmerFamilyID: self = .dflash
        default: return nil
        }
    }

    /// The draft the CUDA library runs for a family. It has no Gemma 4 assistant, so Gemma 4 speculates with EAGLE-3.
    init?(cudaFamily family: UInt32) {
        if family == AntLLMFamily.gemma4.rawValue { self = .eagle3 } else { self.init(family: family) }
    }

    #if ANTKERNELS_HAS_DRAFT_KIND && canImport(Metal)
    /// The draft a Metal model says its last call ran; nil when it decoded plainly.
    init?(_ kind: SpeculativeDraftKind) {
        switch kind {
        case .assistant: self = .assistant
        case .eagle3: self = .eagle3
        default: return nil
        }
    }
    #endif

    #if ANTKERNELS_HAS_SPECULATION_METHOD && (canImport(Metal) || ANTKERNELS_HAS_VULKAN_SPECULATION)
    /// The kernels' name for the draft, passed through as is.
    init(_ method: SpeculationMethod) {
        self.init(rawValue: method.rawValue)
    }
    #endif
}

/// What speculative decoding did in one generate call: its verify rounds, the tokens it drafted, the drafts the
/// model accepted and the draft that proposed them. No rounds when the call did not speculate.
struct LLMSpeculationCounts: Sendable, Equatable {
    var rounds = 0
    var drafted = 0
    var accepted = 0
    var method: LLMSpeculativeMethod?
}

/// A model with a draft whose speculative decoding a session switches on or off before each call and reads back after.
protocol LLMSpeculatingModel: AnyObject {
    /// Speculative decoding on or off from the next generate call on.
    func setSpeculating(_ on: Bool)
    /// What speculative decoding did in the last generate call, or nil when it didn't run or the model can't say.
    var speculationCounts: LLMSpeculationCounts? { get }
    /// Whether the model says what speculative decoding did. When false, nil counts mean "can't say", not "didn't run".
    var reportsSpeculation: Bool { get }
}

extension LLMSpeculatingModel {
    var reportsSpeculation: Bool { true }
}

extension LLMSpeculationCounts {
    /// nil when no round ran, so a call that never speculated reads the same however the model says so.
    static func ran(rounds: Int, drafted: Int, accepted: Int,
                    method: LLMSpeculativeMethod? = nil) -> LLMSpeculationCounts? {
        rounds > 0 ? LLMSpeculationCounts(rounds: rounds, drafted: drafted, accepted: accepted, method: method) : nil
    }

    // SpeculationStats comes with the Metal switch (`control`) or with the Vulkan one, which off Apple is the only one.
    #if (ANTKERNELS_HAS_SPECULATION_CONTROL && canImport(Metal)) || ANTKERNELS_HAS_VULKAN_SPECULATION
    /// The model's report, with `fallback` as the method when the model doesn't name one.
    init?(_ stats: SpeculationStats?, fallback: LLMSpeculativeMethod?) {
        #if ANTKERNELS_HAS_SPECULATION_METHOD
        let method = stats?.method.map(LLMSpeculativeMethod.init) ?? fallback
        #else
        let method = fallback
        #endif
        guard let stats, let ran = Self.ran(rounds: stats.rounds, drafted: stats.drafted, accepted: stats.accepted,
                                            method: method)
        else { return nil }
        self = ran
    }
    #endif

    init?(_ stats: Eagle3Stats?, method: LLMSpeculativeMethod?) {
        guard let stats, let ran = Self.ran(rounds: stats.verifyRounds, drafted: stats.draftProposed,
                                            accepted: stats.draftAccepted, method: method)
        else { return nil }
        self = ran
    }
}

// Metal: every model routes its own generate call to its draft, by `speculativeMode`.
#if canImport(Metal)
extension Qwen35MetalModel: LLMSpeculatingModel {
    func setSpeculating(_ on: Bool) { speculativeMode = on ? .auto : .off }
    #if ANTKERNELS_HAS_SPECULATION_CONTROL
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculationStats, fallback: .mtp) }
    #else
    // Kernels before the switch run MTP without saying how it went.
    var speculationCounts: LLMSpeculationCounts? { nil }
    var reportsSpeculation: Bool { false }
    #endif
}

extension HybridMetalModel: LLMSpeculatingModel {
    func setSpeculating(_ on: Bool) { speculativeMode = on ? .auto : .off }
    #if ANTKERNELS_HAS_SPECULATION_CONTROL
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculationStats, fallback: .mtp) }
    #else
    // Kernels before the switch run MTP without saying how it went.
    var speculationCounts: LLMSpeculationCounts? { nil }
    var reportsSpeculation: Bool { false }
    #endif
}

extension InklingMetalModel: LLMSpeculatingModel {
    func setSpeculating(_ on: Bool) { speculativeMode = on ? .auto : .off }
    #if ANTKERNELS_HAS_SPECULATION_CONTROL
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculationStats, fallback: .mtp) }
    #else
    // Kernels before the switch run MTP without saying how it went.
    var speculationCounts: LLMSpeculationCounts? { nil }
    var reportsSpeculation: Bool { false }
    #endif
}

// A Gemma 4 model may carry an EAGLE-3 draft or an assistant draft, so only the model can say which one ran.
extension Gemma4MetalModel: LLMSpeculatingModel {
    func setSpeculating(_ on: Bool) { speculativeMode = on ? .auto : .off }
    #if ANTKERNELS_HAS_SPECULATION_CONTROL && ANTKERNELS_HAS_DRAFT_KIND
    var speculationCounts: LLMSpeculationCounts? {
        LLMSpeculationCounts(lastSpeculationStats, fallback: LLMSpeculativeMethod(lastDraftKind))
    }
    #elseif ANTKERNELS_HAS_SPECULATION_CONTROL
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculationStats, fallback: nil) }
    #else
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculativeStats, method: nil) }
    #endif
}

extension DenseMetalModel: LLMSpeculatingModel {
    func setSpeculating(_ on: Bool) { speculativeMode = on ? .auto : .off }
    #if ANTKERNELS_HAS_SPECULATION_CONTROL
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculationStats, fallback: .eagle3) }
    #else
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculativeStats, method: .eagle3) }
    #endif
}

// GPT-OSS is out of the lineup and has no SpeculationStats, so with kernels that report through them it decodes
// plainly rather than report through the older Eagle3Stats.
extension GptOssMetalModel: LLMSpeculatingModel {
    #if ANTKERNELS_HAS_SPECULATION_CONTROL
    func setSpeculating(_ on: Bool) { speculativeMode = .off }
    var speculationCounts: LLMSpeculationCounts? { nil }
    #else
    func setSpeculating(_ on: Bool) { speculativeMode = on ? .auto : .off }
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculativeStats, method: .eagle3) }
    #endif
}

#if ANTKERNELS_HAS_MUSE_GLIMMER
extension MuseGlimmerMetalModel: LLMSpeculatingModel {
    func setSpeculating(_ on: Bool) { useDFlash = on }
    #if ANTKERNELS_HAS_SPECULATION_CONTROL
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculationStats, fallback: .dflash) }
    #else
    var speculationCounts: LLMSpeculationCounts? {
        guard let st = lastSpeculationStats else { return nil }
        return .ran(rounds: st.rounds, drafted: st.drafted, accepted: st.accepted, method: .dflash)
    }
    #endif
}
#endif
#endif

// Vulkan: with the switch, Gemma 4, dense, Inkling, Qwen3.5 and hybrid models route their own generate call to their
// draft, as Metal does. Before it, Gemma 4 and dense models speculate only through generateEagle3 and
// generateAssistant, which the session calls itself (LLMSession.runLocked).
#if canImport(CAntGPU) && ANTKERNELS_HAS_VULKAN_SPECULATION
extension Gemma4VulkanModel: LLMSpeculatingModel {
    func setSpeculating(_ on: Bool) { speculative = on }
    // generate drafts with the assistant when the file has one, else with the EAGLE-3 head.
    var speculationCounts: LLMSpeculationCounts? {
        LLMSpeculationCounts(lastSpeculationStats, fallback: hasAssistant ? .assistant : .eagle3)
    }
}

extension DenseVulkanModel: LLMSpeculatingModel {
    func setSpeculating(_ on: Bool) { speculative = on }
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculationStats, fallback: .eagle3) }
}

extension InklingVulkanModel: LLMSpeculatingModel {
    func setSpeculating(_ on: Bool) { speculative = on }
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculationStats, fallback: .mtp) }
}

extension Qwen35VulkanModel: LLMSpeculatingModel {
    func setSpeculating(_ on: Bool) { speculative = on }
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculationStats, fallback: .mtp) }
}

extension HybridVulkanModel: LLMSpeculatingModel {
    func setSpeculating(_ on: Bool) { speculative = on }
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculationStats, fallback: .mtp) }
}

#if ANTKERNELS_HAS_MUSE_GLIMMER
extension MuseGlimmerVulkanModel: LLMSpeculatingModel {
    func setSpeculating(_ on: Bool) { useDFlash = on }
    var speculationCounts: LLMSpeculationCounts? { LLMSpeculationCounts(lastSpeculationStats, fallback: .dflash) }
}
#endif
#elseif canImport(CAntGPU)
extension Gemma4VulkanModel {
    /// What the last generateEagle3 or generateAssistant call did, by the draft it ran; read only right after one.
    func eagle3Counts(method: LLMSpeculativeMethod) -> LLMSpeculationCounts? {
        LLMSpeculationCounts.ran(rounds: lastEagle3Rounds, drafted: lastEagle3Proposed, accepted: lastEagle3Accepted,
                                 method: method)
    }
}

extension DenseVulkanModel {
    /// What the last generateEagle3 call did; read only right after one.
    func eagle3Counts(method: LLMSpeculativeMethod) -> LLMSpeculationCounts? {
        LLMSpeculationCounts.ran(rounds: lastEagle3Rounds, drafted: lastEagle3Proposed, accepted: lastEagle3Accepted,
                                 method: method)
    }
}
#endif

/// Whether Qwen3.5 MTP drafts on the CPU, and how far ahead. Drafting on the CPU pays only where verifying a few
/// tokens costs little more than decoding one; elsewhere it decodes slower than plain, with the same tokens. A call
/// that drafts keeps drafting to its end: the kernels don't back off to plain decoding when drafts miss.
enum CPUMTPPolicy {
    /// What the policy reads about an x86-64 CPU.
    struct CPU: Equatable {
        var vendor: String
        var family: Int?
        var model: Int?
        var avx512f: Bool
    }

    /// The draft length for this CPU, or nil to decode one token at a time. Only the CPUs measured faster than plain
    /// on every speed prompt, with the same tokens, draft: AMD Zen 4 and Zen 5, the AMD parts with AVX-512. Intel Lunar
    /// Lake (AVX-VNNI) and Apple M4 drafted slower than plain, and CPUs nobody measured decode plainly too.
    static func draftLength(cpu: CPU? = current()) -> Int? {
        guard let cpu else { return nil }
        if cpu.vendor == "AuthenticAMD" && cpu.avx512f { return 1 }
        return nil
    }

    /// The x86-64 CPU this process runs on; nil on other architectures or when the system doesn't say.
    static func current() -> CPU? {
        #if arch(x86_64)
        #if os(Windows)
        // Such as "Intel64 Family 6 Model 189 Stepping 1, GenuineIntel".
        guard let id = ProcessInfo.processInfo.environment["PROCESSOR_IDENTIFIER"],
              let vendor = ["AuthenticAMD", "GenuineIntel"].first(where: { id.contains($0) })
        else { return nil }
        let words = id.split(whereSeparator: { $0 == " " || $0 == "," })
        func number(after key: String) -> Int? {
            guard let k = words.firstIndex(where: { $0 == key }), k + 1 < words.count else { return nil }
            return Int(words[k + 1])
        }
        let PF_AVX512F_INSTRUCTIONS_AVAILABLE: DWORD = 41
        return CPU(vendor: vendor, family: number(after: "Family"), model: number(after: "Model"),
                   avx512f: IsProcessorFeaturePresent(PF_AVX512F_INSTRUCTIONS_AVAILABLE) != false)
        #elseif canImport(Darwin)
        func sysctlString(_ name: String) -> String? {
            var size = 0
            guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 1 else { return nil }
            var bytes = [CChar](repeating: 0, count: size)
            guard sysctlbyname(name, &bytes, &size, nil, 0) == 0 else { return nil }
            return String(cString: bytes)
        }
        func sysctlInt(_ name: String) -> Int? {
            var value: Int32 = 0
            var size = MemoryLayout<Int32>.size
            return sysctlbyname(name, &value, &size, nil, 0) == 0 ? Int(value) : nil
        }
        guard let vendor = sysctlString("machdep.cpu.vendor") else { return nil }
        return CPU(vendor: vendor, family: sysctlInt("machdep.cpu.family"), model: sysctlInt("machdep.cpu.model"),
                   avx512f: sysctlInt("hw.optional.avx512f") == 1)
        #else
        guard let info = try? String(contentsOfFile: "/proc/cpuinfo", encoding: .utf8) else { return nil }
        return parse(cpuinfo: info)
        #endif
        #else
        return nil
        #endif
    }

    /// The first processor in a Linux /proc/cpuinfo.
    static func parse(cpuinfo: String) -> CPU? {
        var fields: [String: String] = [:]
        for line in cpuinfo.split(separator: "\n", omittingEmptySubsequences: false) {
            if line.trimmingCharacters(in: .whitespaces).isEmpty { if !fields.isEmpty { break } else { continue } }
            guard let colon = line.firstIndex(of: ":") else { continue }
            let key = line[..<colon].trimmingCharacters(in: .whitespaces)
            if fields[key] == nil { fields[key] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces) }
        }
        guard let vendor = fields["vendor_id"] else { return nil }
        let flags = Set((fields["flags"] ?? "").split(separator: " ").map(String.init))
        return CPU(vendor: vendor, family: fields["cpu family"].flatMap { Int($0) },
                   model: fields["model"].flatMap { Int($0) }, avx512f: flags.contains("avx512f"))
    }
}
#endif

/// The kernels speculation APIs this build compiled in, by their DAL_ANTKERNELS_SPECULATION names.
enum LLMKernelsBuild {
    static let speculationAPIs: Set<String> = {
        var apis: Set<String> = []
        #if ANTKERNELS_HAS_SPECULATION_CONTROL
        apis.insert("control")
        #endif
        #if ANTKERNELS_HAS_SPECULATION_METHOD
        apis.insert("method")
        #endif
        #if ANTKERNELS_HAS_VULKAN_SPECULATION
        apis.insert("vulkan")
        #endif
        #if ANTKERNELS_HAS_CPU_MTP_STREAMING
        apis.insert("cpu-mtp")
        #endif
        #if ANTKERNELS_HAS_DRAFT_KIND
        apis.insert("draft-kind")
        #endif
        return apis
    }()
}
