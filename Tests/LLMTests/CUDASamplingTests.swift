#if canImport(CAntCUDAShim) && canImport(CAntCUDAFake)
import CAntCUDAFake
import CAntCUDAShim
import Testing
#if os(Linux) || os(Windows)
import AntKernels
import Foundation
@testable import LLM
#endif

/// GPU sampling through the shim, against the fake libantcuda_llm.so: a library with both sampling exports draws on the
/// GPU with the caller's settings, one with either missing samples on the host, and settings past the library's limits
/// never reach it. Serialized: the fake counts its sampled calls in one place.
@Suite(.serialized) struct CUDASamplingTests {
    static let prompt: [Int32] = [11, 22, 33]

    /// The fake's sampled reply: token i is (seed + top_k + 7 i) mod its vocabulary.
    static func expected(seed: UInt64, topK: Int, count: Int) -> [Int32] {
        (0..<count).map { Int32((seed + UInt64(topK) + 7 * UInt64($0)) % UInt64(ACS_FAKE_VOCAB)) }
    }

    static func open(_ exports: Int32) throws -> (lib: OpaquePointer, model: OpaquePointer) {
        var mode = exports
        var lib: OpaquePointer?
        var err = [CChar](repeating: 0, count: 256)
        let r = acs_open_llm_resolver(acs_fake_llm_resolve, &mode, &lib, &err, Int32(err.count))
        try #require(r == AKC_OK.rawValue)
        let opened = try #require(lib)
        var model: OpaquePointer?
        var info = akc_llm_info()
        var opts = akc_llm_options(struct_size: Int32(MemoryLayout<akc_llm_options>.size), device: 0, path: nil,
                                   context: 64, open_timeout_ms: 0)
        try #require(acs_llm_open(opened, &opts, &model, &info, &err, Int32(err.count)) == AKC_OK.rawValue)
        return (opened, try #require(model))
    }

    static func settings(topK: Int32, temperature: Float = 0.6, seed: UInt64 = 7) -> akc_llm_sampling {
        akc_llm_sampling(struct_size: Int32(MemoryLayout<akc_llm_sampling>.size), top_k: topK, top_p: 0.9,
                         temperature: temperature, seed: seed)
    }

    final class Seen { var tokens: [Int32] = [] }

    static func sample(_ h: (lib: OpaquePointer, model: OpaquePointer), _ s: akc_llm_sampling, max: Int32 = 5)
        -> (status: Int32, tokens: [Int32], seen: [Int32], error: String)
    {
        var s = s
        var out = [Int32](repeating: -1, count: Int(max))
        var count: Int32 = 0
        var stopped: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)
        let seen = Seen()
        let r = withExtendedLifetime(seen) {
            acs_llm_generate_sampled(h.lib, h.model, prompt, Int32(prompt.count), max, nil, 0, &s, &out, &count,
                                     &stopped, { tok, ctx in
                                         Unmanaged<Seen>.fromOpaque(ctx!).takeUnretainedValue().tokens.append(tok)
                                         return 1
                                     }, Unmanaged.passUnretained(seen).toOpaque(), 0, &err, Int32(err.count))
        }
        let text = String(decoding: err.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
        return (r, Array(out.prefix(Int(count))), seen.tokens, text)
    }

    @Test func bothExportsSampleOnTheGPUWithTheCallersSettings() throws {
        let h = try Self.open(Int32(ACS_FAKE_LLM_SAMPLES))
        defer { acs_llm_close(h.lib, h.model); acs_release(h.lib) }
        #expect(acs_has_llm_sampling(h.lib) == 1)
        var s = Self.settings(topK: 40, seed: 1234)
        #expect(acs_llm_can_sample(h.lib, h.model, &s) == 1)

        let before = acs_fake_llm_sampled_calls()
        let run = Self.sample(h, s)
        #expect(run.status == AKC_OK.rawValue)
        #expect(acs_fake_llm_sampled_calls() == before + 1)
        #expect(run.tokens == Self.expected(seed: 1234, topK: 40, count: 5))
        #expect(run.seen == run.tokens)
        var k: Int32 = 0, p: Float = 0, t: Float = 0
        var seed: UInt64 = 0
        acs_fake_llm_last_sampling(&k, &p, &t, &seed)
        #expect(k == 40 && p == 0.9 && t == 0.6 && seed == 1234)
    }

    @Test func settingsPastTheLibrarysLimitsAreRefused() throws {
        let h = try Self.open(Int32(ACS_FAKE_LLM_SAMPLES))
        defer { acs_llm_close(h.lib, h.model); acs_release(h.lib) }
        for var s in [Self.settings(topK: AKC_LLM_MAX_TOP_K + 1), Self.settings(topK: 40, temperature: .infinity)] {
            #expect(acs_llm_can_sample(h.lib, h.model, &s) == 0)
            let before = acs_fake_llm_sampled_calls()
            let run = Self.sample(h, s)
            #expect(run.status == AKC_BAD_ARGUMENT.rawValue)
            #expect(run.tokens.isEmpty && run.seen.isEmpty)
            #expect(acs_fake_llm_sampled_calls() == before)
        }
        var atLimit = Self.settings(topK: AKC_LLM_MAX_TOP_K)
        #expect(acs_llm_can_sample(h.lib, h.model, &atLimit) == 1)
    }

    @Test(arguments: [Int32(ACS_FAKE_LLM_NO_SAMPLING), Int32(ACS_FAKE_LLM_HALF_SAMPLING)])
    func eitherExportMissingSamplesOnTheHost(_ exports: Int32) throws {
        let h = try Self.open(exports)
        defer { acs_llm_close(h.lib, h.model); acs_release(h.lib) }
        #expect(acs_has_llm(h.lib) == 1)
        #expect(acs_has_llm_sampling(h.lib) == 0)
        var s = Self.settings(topK: 40)
        #expect(acs_llm_can_sample(h.lib, h.model, &s) == 0)
        let before = acs_fake_llm_sampled_calls()
        let run = Self.sample(h, s)
        #expect(run.status == AKC_NO_LIBRARY.rawValue)
        #expect(run.error.contains("samples on the host only"))
        #expect(acs_fake_llm_sampled_calls() == before)
    }

    @Test func theSpeculationSwitchReachesTheLibraryAndItsReportComesBack() throws {
        let h = try Self.open(Int32(ACS_FAKE_LLM_SAMPLES))
        defer { acs_llm_close(h.lib, h.model); acs_release(h.lib); acs_fake_llm_set_speculative(1) }
        #expect(acs_has_llm_speculation(h.lib) == 1)
        var err = [CChar](repeating: 0, count: 256)
        var spec = akc_llm_spec_stats()

        #expect(acs_llm_set_speculative(h.lib, h.model, 1, &err, Int32(err.count)) == AKC_OK.rawValue)
        #expect(Self.sample(h, Self.settings(topK: 40), max: 6).status == AKC_OK.rawValue)
        #expect(acs_llm_last_spec_stats(h.lib, h.model, &spec, &err, Int32(err.count)) == AKC_OK.rawValue)
        #expect(spec.rounds == 3 && spec.drafted == 6 && spec.accepted == 3)

        #expect(acs_llm_set_speculative(h.lib, h.model, 0, &err, Int32(err.count)) == AKC_OK.rawValue)
        #expect(acs_fake_llm_speculative() == 0)
        #expect(Self.sample(h, Self.settings(topK: 40), max: 6).status == AKC_OK.rawValue)
        #expect(acs_llm_last_spec_stats(h.lib, h.model, &spec, &err, Int32(err.count)) == AKC_OK.rawValue)
        #expect(spec.rounds == 0 && spec.drafted == 0 && spec.accepted == 0)
    }

    @Test(arguments: [Int32(ACS_FAKE_LLM_NO_SPECULATION), Int32(ACS_FAKE_LLM_HALF_SPECULATION),
                      Int32(ACS_FAKE_LLM_NO_SAMPLING)])
    func aLibraryWithoutBothSpeculationExportsReportsNone(_ exports: Int32) throws {
        let h = try Self.open(exports)
        defer { acs_llm_close(h.lib, h.model); acs_release(h.lib) }
        #expect(acs_has_llm(h.lib) == 1)
        #expect(acs_has_llm_speculation(h.lib) == 0)
        var err = [CChar](repeating: 0, count: 256)
        #expect(acs_llm_set_speculative(h.lib, h.model, 0, &err, Int32(err.count)) == AKC_NO_LIBRARY.rawValue)
        var spec = akc_llm_spec_stats(struct_size: 0, rounds: 9, drafted: 9, accepted: 9)
        #expect(acs_llm_last_spec_stats(h.lib, h.model, &spec, &err, Int32(err.count)) == AKC_NO_LIBRARY.rawValue)
        #expect(spec.rounds == 0 && spec.drafted == 0 && spec.accepted == 0)
    }

    #if os(Linux) || os(Windows)
    static func handle(_ exports: Int32) throws -> CUDALLMHandle {
        var mode = exports
        var lib: OpaquePointer?
        var err = [CChar](repeating: 0, count: 256)
        try #require(acs_open_llm_resolver(acs_fake_llm_resolve, &mode, &lib, &err, Int32(err.count)) == AKC_OK.rawValue)
        return try CUDALLMHandle(library: try #require(lib), path: "fake", context: 64)
    }

    @Test func requestsOpenOnCUDAOnlyWhenTheLibraryCanDrawThem() {
        let sampled = Sampling.topP(k: 40, p: 0.9, temperature: 0.6, seed: 1)
        #expect(CUDALLMHandle.mayRun(.greedy, isDiffusion: false, librarySamples: false))
        #expect(CUDALLMHandle.mayRun(.topP(k: 1, p: 0.9, temperature: 0.6, seed: 1), isDiffusion: false, librarySamples: false))
        #expect(CUDALLMHandle.mayRun(.topP(k: 40, p: 0.9, temperature: 0, seed: 1), isDiffusion: false, librarySamples: false))
        #expect(!CUDALLMHandle.mayRun(sampled, isDiffusion: false, librarySamples: false))
        #expect(CUDALLMHandle.mayRun(sampled, isDiffusion: false, librarySamples: true))
        #expect(CUDALLMHandle.mayRun(sampled, isDiffusion: true, librarySamples: false))
        #expect(!CUDALLMHandle.mayRun(.topP(k: 2048, p: 0.9, temperature: 0.6, seed: 1), isDiffusion: false,
                                      librarySamples: true))
        #expect(!CUDALLMHandle.mayRun(.topP(k: 40, p: 0.9, temperature: .infinity, seed: 1), isDiffusion: false,
                                      librarySamples: true))
    }

    @Test func theHandleForwardsSettingsAndCallback() throws {
        let h = try Self.handle(Int32(ACS_FAKE_LLM_SAMPLES))
        let sampled = Sampling.topP(k: 40, p: 0.9, temperature: 0.6, seed: 99)
        #expect(h.canSample(sampled))
        #expect(!h.canSample(.topP(k: 2048, p: 0.9, temperature: 0.6, seed: 99)))
        var seen: [Int] = []
        let before = acs_fake_llm_sampled_calls()
        let g = try h.generate(prompt: Self.prompt.map(Int.init), maxTokens: 4, sampling: sampled, stop: [],
                               resetCache: true) { seen.append($0); return true }
        #expect(acs_fake_llm_sampled_calls() == before + 1)
        #expect(g.tokens == Self.expected(seed: 99, topK: 40, count: 4).map(Int.init))
        #expect(seen == g.tokens)
        var k: Int32 = 0, p: Float = 0, t: Float = 0
        var seed: UInt64 = 0
        acs_fake_llm_last_sampling(&k, &p, &t, &seed)
        #expect(k == 40 && p == 0.9 && t == 0.6 && seed == 99)
    }

    @Test func theHandleSwitchesSpeculationPerCallAndReadsItBack() throws {
        let h = try Self.handle(Int32(ACS_FAKE_LLM_SAMPLES))
        defer { acs_fake_llm_set_speculative(1) }
        #expect(h.canSwitchSpeculation)
        let prompt = Self.prompt.map(Int.init)
        let sampled = Sampling.topP(k: 40, p: 0.9, temperature: 0.6, seed: 5)
        for sampling in [Sampling.greedy, sampled] {
            _ = try h.generate(prompt: prompt, maxTokens: 6, sampling: sampling, stop: [], resetCache: true,
                               speculative: false, onToken: nil)
            #expect(acs_fake_llm_speculative() == 0)
            #expect(h.lastSpeculationCounts == nil)
            _ = try h.generate(prompt: prompt, maxTokens: 6, sampling: sampling, stop: [], resetCache: false,
                               speculative: true, onToken: nil)
            #expect(acs_fake_llm_speculative() == 1)
            #expect(h.lastSpeculationCounts == LLMSpeculationCounts(rounds: 3, drafted: 6, accepted: 3, method: h.defaultSpeculationMethod))
        }
        // Under two tokens the fake drafts nothing, and the handle drops the last call's counts.
        _ = try h.generate(prompt: prompt, maxTokens: 1, sampling: .greedy, stop: [], resetCache: true, onToken: nil)
        #expect(h.lastSpeculationCounts == nil)
    }

    @Test func aReportThatFailsLeavesTheHandleUnableToSay() throws {
        let h = try Self.handle(Int32(ACS_FAKE_LLM_SAMPLES))
        defer { acs_fake_llm_fail_spec_stats(0) }
        let prompt = Self.prompt.map(Int.init)
        _ = try h.generate(prompt: prompt, maxTokens: 6, sampling: .greedy, stop: [], resetCache: true, onToken: nil)
        #expect(h.reportsSpeculation)
        #expect(h.lastSpeculationCounts != nil)
        acs_fake_llm_fail_spec_stats(1)
        let g = try h.generate(prompt: prompt, maxTokens: 6, sampling: .greedy, stop: [], resetCache: true,
                               onToken: nil)
        #expect(g.tokens.count == 6)
        #expect(!h.reportsSpeculation)
        #expect(h.lastSpeculationCounts == nil)
        acs_fake_llm_fail_spec_stats(0)
        _ = try h.generate(prompt: prompt, maxTokens: 1, sampling: .greedy, stop: [], resetCache: true, onToken: nil)
        // An answered report with no rounds is a confident "no draft ran".
        #expect(h.reportsSpeculation)
        #expect(h.lastSpeculationCounts == nil)
    }

    @Test(arguments: [Int32(ACS_FAKE_LLM_NO_SPECULATION), Int32(ACS_FAKE_LLM_HALF_SPECULATION)])
    func aHandleWithoutTheSwitchGeneratesAndReportsNoSpeculation(_ exports: Int32) throws {
        let h = try Self.handle(exports)
        #expect(!h.canSwitchSpeculation)
        for speculative in [true, false] {
            let g = try h.generate(prompt: Self.prompt.map(Int.init), maxTokens: 6, sampling: .greedy, stop: [],
                                   resetCache: true, speculative: speculative, onToken: nil)
            #expect(g.tokens.count == 6)
            #expect(h.lastSpeculationCounts == nil)
            #expect(!h.reportsSpeculation)
        }
    }

    @Test(arguments: [Int32(ACS_FAKE_LLM_NO_SAMPLING), Int32(ACS_FAKE_LLM_HALF_SAMPLING)])
    func aHandleWithoutSamplingSendsSampledRequestsElsewhere(_ exports: Int32) throws {
        let h = try Self.handle(exports)
        // runLocked switches backends when canSample is false, so a sampled request never reaches the library.
        #expect(!h.canSample(.topP(k: 40, p: 0.9, temperature: 0.6, seed: 1)))
        #expect(h.canSample(.greedy))
        let before = acs_fake_llm_sampled_calls()
        let g = try h.generate(prompt: Self.prompt.map(Int.init), maxTokens: 4, sampling: .greedy, stop: [],
                               resetCache: true, onToken: nil)
        #expect(g.tokens.count == 4)
        #expect(acs_fake_llm_sampled_calls() == before)
    }

    @Test func generationSplitsPrefillAndDecodeTimingFromFirstToken() throws {
        let split = CUDALLMHandle.splitGenerationTiming(t0: 10.0, firstTokenTime: 10.035, tEnd: 10.235)
        #expect(abs(split.prefillSeconds - 0.035) < 1e-9)
        #expect(abs(split.decodeSeconds - 0.200) < 1e-9)

        let noToken = CUDALLMHandle.splitGenerationTiming(t0: 10.0, firstTokenTime: nil, tEnd: 10.04)
        #expect(abs(noToken.prefillSeconds - 0.04) < 1e-9)
        #expect(noToken.decodeSeconds == 0)

        let beforeStart = CUDALLMHandle.splitGenerationTiming(t0: 10.0, firstTokenTime: 9.5, tEnd: 10.2)
        #expect(beforeStart.prefillSeconds == 0)
        #expect(abs(beforeStart.decodeSeconds - 0.2) < 1e-9)

        let afterEnd = CUDALLMHandle.splitGenerationTiming(t0: 10.0, firstTokenTime: 10.5, tEnd: 10.2)
        #expect(abs(afterEnd.prefillSeconds - 0.2) < 1e-9)
        #expect(afterEnd.decodeSeconds == 0)

        let h = try Self.handle(Int32(ACS_FAKE_LLM_SAMPLES))
        // Non-streaming (onToken: nil) still installs the timing callback and splits prefill/decode.
        let nonStream = try h.generate(prompt: Self.prompt.map(Int.init), maxTokens: 4, sampling: .greedy, stop: [],
                                       resetCache: true, onToken: nil)
        #expect(nonStream.tokens.count == 4)
        #expect(nonStream.prefillSeconds >= 0)
        #expect(nonStream.decodeSeconds >= 0)

        // Zero-token generation attributes total elapsed to prefill and 0 to decode.
        let zeroTok = try h.generate(prompt: Self.prompt.map(Int.init), maxTokens: 0, sampling: .greedy, stop: [],
                                     resetCache: true, onToken: nil)
        #expect(zeroTok.tokens.isEmpty)
        #expect(zeroTok.prefillSeconds >= 0)
        #expect(zeroTok.decodeSeconds == 0)

        var seen = 0
        let g = try h.generate(prompt: Self.prompt.map(Int.init), maxTokens: 4, sampling: .greedy, stop: [],
                               resetCache: true) { _ in
            seen += 1
            if seen == 1 {
                Thread.sleep(forTimeInterval: 0.01)
            }
            return true
        }
        #expect(g.tokens.count == 4)
        #expect(g.prefillSeconds >= 0)
        #expect(g.decodeSeconds >= 0.005)
    }

    @Test func cStopsUsesEmptyArrayForAutoregressiveAndSentinelForDiffusion() {
        #expect(CUDALLMHandle.cStops(nil, eos: 2, isDiffusion: false) == [2])
        #expect(CUDALLMHandle.cStops(nil, eos: 2, isDiffusion: true) == [2])
        #expect(CUDALLMHandle.cStops([], eos: 2, isDiffusion: false) == [])
        #expect(CUDALLMHandle.cStops([], eos: 2, isDiffusion: true) == [-1])
        #expect(Set(CUDALLMHandle.cStops([7, 42], eos: 2, isDiffusion: false)) == [7, 42])
        #expect(Set(CUDALLMHandle.cStops([7, 42], eos: 2, isDiffusion: true)) == [7, 42])
    }
    #endif
}
#endif
