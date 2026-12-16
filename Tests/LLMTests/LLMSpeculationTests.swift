#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
import Foundation
@testable import LLM
import Testing

/// The speculation switch on LLMOptions and what LLMGenerationStats says about it, without a GPU: the option's
/// default, the stats' arithmetic, and the CPU Qwen3.5 MTP path on a tiny model.
@Suite struct LLMSpeculationTests {
    /// The APIs a build without DAL_ANTKERNELS_SPECULATION turns on, which every app build gets: the ones the pinned
    /// kernels release has. Update this with the pin and the default in Package.swift.
    static let pinnedKernelsSpeculationAPIs: Set<String> = ["control", "vulkan"]

    /// An app build names no speculation set, so it gets Package.swift's default; that default must be what the pinned
    /// kernels have, or the release ships with speculation compiled out. A build that names its own set is a local
    /// experiment against other kernels, and the check stands aside for it.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["DAL_ANTKERNELS_SPECULATION"] == nil))
    func aBuildWithTheDefaultSetHasThePinnedKernelsSpeculationAPIs() {
        #expect(LLMKernelsBuild.speculationAPIs == Self.pinnedKernelsSpeculationAPIs)
    }

    @Test func speculationIsOnUnlessTurnedOff() {
        #expect(LLMOptions().speculative)
        #expect(LLMOptions.default.speculative)
        #expect(LLMOptions(maxTokens: 8, temperature: 0.6).speculative)
        let off = LLMOptions(maxTokens: 8, speculative: false)
        #expect(!off.speculative)
        #expect(!LLMOptions(maxTokens: 8, temperature: 0.6, topP: 0.95, topK: 40, seed: 3, speculative: false).speculative)
        #expect(off != LLMOptions(maxTokens: 8))
        var flipped = off
        flipped.speculative = true
        #expect(flipped == LLMOptions(maxTokens: 8))
    }

    @Test func statsSaySpeculationRanOnlyWhenARoundVerified() {
        let plain = LLMGenerationStats(promptTokens: 4, generatedTokens: 10, prefillSeconds: 0.1, decodeSeconds: 1)
        #expect(plain.usedSpeculation == false)
        #expect(plain.verifySteps == 0 && plain.draftedTokens == 0 && plain.acceptedDraftTokens == 0)
        #expect(plain.draftAcceptance == nil)

        let spec = LLMGenerationStats(promptTokens: 4, generatedTokens: 10, prefillSeconds: 0.1, decodeSeconds: 1,
                                      verifySteps: 4, draftedTokens: 8, acceptedDraftTokens: 6,
                                      speculativeMethod: .eagle3)
        #expect(spec.usedSpeculation == true)
        #expect(spec.draftAcceptance == 0.75)
        #expect(spec.speculativeMethod == .eagle3)
        #expect(spec.speculativeMethod?.rawValue == "eagle3")
        #expect(spec != plain)
        #expect(plain.speculativeMethod == nil)

        // A method without a verify round names a draft that never ran, so the stats drop it.
        let noRounds = LLMGenerationStats(promptTokens: 4, generatedTokens: 10, prefillSeconds: 0.1, decodeSeconds: 1,
                                          speculativeMethod: .mtp)
        #expect(noRounds.speculativeMethod == nil)

        // A backend that can't say whether it drafted reports nil, not false.
        let unknown = LLMGenerationStats(promptTokens: 4, generatedTokens: 10, prefillSeconds: 0.1, decodeSeconds: 1,
                                         speculationReported: false)
        #expect(unknown.usedSpeculation == nil && unknown.speculativeMethod == nil)
        // A method the kernels name that this release doesn't know still comes through.
        #expect(LLMSpeculativeMethod(rawValue: "medusa").rawValue == "medusa")

        // A backend that reports rounds but not what they drafted still counts as speculating.
        let roundsOnly = LLMGenerationStats(promptTokens: 4, generatedTokens: 10, prefillSeconds: 0.1,
                                            decodeSeconds: 1, verifySteps: 3, acceptedDraftTokens: 2)
        #expect(roundsOnly.usedSpeculation == true)
        #expect(roundsOnly.draftAcceptance == nil)
    }

    @Test func countsWithoutARoundReadAsNoSpeculation() {
        #expect(LLMSpeculationCounts.ran(rounds: 0, drafted: 0, accepted: 0) == nil)
        #expect(LLMSpeculationCounts.ran(rounds: 0, drafted: 4, accepted: 1) == nil)
        #expect(LLMSpeculationCounts.ran(rounds: 2, drafted: 4, accepted: 1)
                == LLMSpeculationCounts(rounds: 2, drafted: 4, accepted: 1))
        #expect(LLMSpeculationCounts(Eagle3Stats(verifyRounds: 0, draftProposed: 0, draftAccepted: 0,
                                                 totalEmitted: 0), method: .eagle3) == nil)
        #expect(LLMSpeculationCounts(Eagle3Stats(verifyRounds: 3, draftProposed: 9, draftAccepted: 5, totalEmitted: 8),
                                     method: .eagle3)
                == LLMSpeculationCounts(rounds: 3, drafted: 9, accepted: 5, method: .eagle3))
        #expect(LLMSpeculationCounts(Optional<Eagle3Stats>.none, method: .eagle3) == nil)
    }

    @Test func eachFamilyNamesItsDraftWhenTheBackendDoesNot() {
        #expect(LLMSpeculativeMethod(family: AntLLMFamily.qwen35.rawValue) == .mtp)
        #expect(LLMSpeculativeMethod(family: AntLLMFamily.hybrid.rawValue) == .mtp)
        #expect(LLMSpeculativeMethod(family: AntLLMFamily.inkling.rawValue) == .mtp)
        #expect(LLMSpeculativeMethod(family: AntLLMFamily.dense.rawValue) == .eagle3)
        // A Gemma 4 file may carry an EAGLE-3 draft or an assistant, so only the model can say.
        #expect(LLMSpeculativeMethod(family: AntLLMFamily.gemma4.rawValue) == nil)
        #expect(LLMSpeculativeMethod(family: AntLLMFamily.diffusionGemma.rawValue) == nil)
        // The CUDA library drafts Gemma 4 with EAGLE-3 only, and names the rest as the family does.
        #expect(LLMSpeculativeMethod(cudaFamily: AntLLMFamily.gemma4.rawValue) == .eagle3)
        #expect(LLMSpeculativeMethod(cudaFamily: AntLLMFamily.dense.rawValue) == .eagle3)
        #expect(LLMSpeculativeMethod(cudaFamily: AntLLMFamily.qwen35.rawValue) == .mtp)
        #expect(LLMSpeculativeMethod(cudaFamily: AntLLMFamily.hybrid.rawValue) == .mtp)
        #expect(LLMSpeculativeMethod(cudaFamily: AntLLMFamily.inkling.rawValue) == .mtp)
        #expect(LLMSpeculativeMethod(cudaFamily: AntLLMFamily.diffusionGemma.rawValue) == nil)
        // No round, no method: the stats name a draft only when one ran.
        #expect(LLMSpeculationCounts.ran(rounds: 0, drafted: 0, accepted: 0, method: .eagle3) == nil)
        let plain = LLMGenerationStats(promptTokens: 4, generatedTokens: 8, prefillSeconds: 0.1, decodeSeconds: 0.2,
                                       speculativeMethod: .eagle3)
        #expect(plain.usedSpeculation == false && plain.speculativeMethod == nil)
        #expect(LLMSpeculativeMethod.mtp.rawValue == "mtp")
        #expect(LLMSpeculativeMethod.eagle3.rawValue == "eagle3")
        #expect(LLMSpeculativeMethod.assistant.rawValue == "assistant")
    }

    #if (ANTKERNELS_HAS_SPECULATION_CONTROL && canImport(Metal)) || ANTKERNELS_HAS_VULKAN_SPECULATION
    @Test func countsFromTheKernelsStats() {
        #expect(LLMSpeculationCounts(SpeculationStats(), fallback: .mtp) == nil)
        #expect(LLMSpeculationCounts(SpeculationStats(rounds: 5, drafted: 10, accepted: 7), fallback: .mtp)
                == LLMSpeculationCounts(rounds: 5, drafted: 10, accepted: 7, method: .mtp))
        #if ANTKERNELS_HAS_SPECULATION_METHOD
        #expect(LLMSpeculationCounts(SpeculationStats(rounds: 5, drafted: 10, accepted: 7, method: .assistant),
                                     fallback: nil)
                == LLMSpeculationCounts(rounds: 5, drafted: 10, accepted: 7, method: .assistant))
        #expect(LLMSpeculationCounts(SpeculationStats(rounds: 2, drafted: 4, accepted: 1, method: .eagle3),
                                     fallback: .mtp)?.method == .eagle3)
        #endif
        #expect(LLMSpeculationCounts(Optional<SpeculationStats>.none, fallback: .mtp) == nil)
    }
    #endif

    /// CPU MTP drafts one token a round on AMD Zen 4 and Zen 5, the AMD parts with AVX-512, where that measured faster
    /// than plain on every speed prompt, and decodes plainly on every CPU nobody measured.
    @Test func cpuMTPDraftsOnlyWhereItMeasuredFaster() throws {
        let zen5 = CPUMTPPolicy.CPU(vendor: "AuthenticAMD", family: 26, model: 68, avx512f: true)
        let zen3 = CPUMTPPolicy.CPU(vendor: "AuthenticAMD", family: 25, model: 33, avx512f: false)
        let lunarLake = CPUMTPPolicy.CPU(vendor: "GenuineIntel", family: 6, model: 189, avx512f: false)
        #expect(CPUMTPPolicy.draftLength(cpu: zen5) == 1)
        #expect(CPUMTPPolicy.draftLength(cpu: zen3) == nil)
        #expect(CPUMTPPolicy.draftLength(cpu: lunarLake) == nil)
        #expect(CPUMTPPolicy.draftLength(cpu: nil) == nil)
        #if !arch(x86_64)
        #expect(CPUMTPPolicy.current() == nil)
        #endif

        let cpuinfo = """
            processor\t: 0
            vendor_id\t: AuthenticAMD
            cpu family\t: 26
            model\t\t: 68
            model name\t: AMD Ryzen 9 9950X3D 16-Core Processor
            flags\t\t: fpu vme avx2 avx512f avx512dq

            processor\t: 1
            vendor_id\t: GenuineIntel
            """
        #expect(CPUMTPPolicy.parse(cpuinfo: cpuinfo) == zen5)
        #expect(CPUMTPPolicy.parse(cpuinfo: "processor\t: 0\nflags\t: fpu\n") == nil)

        // With no override, the host's CPU decides, and the stats say what ran.
        let path = try LLMModuleTests.makeTinyQwen35(includeMTP: true)
        defer { try? FileManager.default.removeItem(atPath: path) }
        let llm = try LLM.load(path: path, context: 64, threads: 2, backend: .cpu)
        let session = try llm.session(context: 64)
        _ = try session.generate(prompt: [1, 2], options: .init(maxTokens: 8, stopTokens: []))
        #expect(try #require(session.lastGenerationStats).usedSpeculation == (CPUMTPPolicy.draftLength() != nil))
    }

    /// The tiny Qwen3.5 with an MTP head on the CPU, drafting whatever the host's CPU: the default drafts and says so,
    /// `speculative: false` decodes one token at a time and says so, and both give the same greedy tokens.
    @Test func cpuQwen35MTPRunsAndReportsBySwitch() throws {
        let path = try LLMModuleTests.makeTinyQwen35(includeMTP: true)
        defer { try? FileManager.default.removeItem(atPath: path) }
        let llm = try LLM.load(path: path, context: 64, threads: 2, backend: .cpu)

        let on = try llm.session(context: 64)
        on.cpuMTPDraftLengthOverride = 1
        let drafted = try on.generate(prompt: [1, 2], options: .init(maxTokens: 8, stopTokens: []))
        let onStats = try #require(on.lastGenerationStats)
        #expect(onStats.usedSpeculation == true)
        #expect(onStats.verifySteps > 0)
        #expect(onStats.draftedTokens >= onStats.verifySteps)
        #expect(onStats.acceptedDraftTokens <= onStats.draftedTokens)
        #expect(onStats.generatedTokens == drafted.tokens.count)
        #expect(onStats.speculativeMethod == .mtp)

        let off = try llm.session(context: 64)
        let plain = try off.generate(prompt: [1, 2], options: .init(maxTokens: 8, stopTokens: [], speculative: false))
        let offStats = try #require(off.lastGenerationStats)
        #expect(offStats.usedSpeculation == false)
        #expect(offStats.verifySteps == 0 && offStats.draftedTokens == 0 && offStats.acceptedDraftTokens == 0)
        #expect(plain.tokens == drafted.tokens)

        let followUp = try on.send(tokens: [3], options: .init(maxTokens: 4, stopTokens: []))
        #if ANTKERNELS_HAS_CPU_MTP_STREAMING
        // A follow-up after an MTP turn replays the history from a clean cache, so it drafts too.
        #expect(try #require(on.lastGenerationStats).usedSpeculation == true)
        #else
        // Before streaming kernels, CPU MTP runs only on a turn that resets the cache.
        #expect(try #require(on.lastGenerationStats).usedSpeculation == false)
        #endif
        let followUpOff = try off.send(tokens: [3], options: .init(maxTokens: 4, stopTokens: [], speculative: false))
        #expect(try #require(off.lastGenerationStats).usedSpeculation == false)
        #expect(followUp.tokens == followUpOff.tokens)

        let streamed = try llm.session(context: 64)
        streamed.cpuMTPDraftLengthOverride = 1
        var seen: [Int] = []
        let s = try streamed.generate(prompt: [1, 2], options: .init(maxTokens: 8, stopTokens: []), onToken: {
            seen.append($0)
            return true
        })
        #expect(seen == s.tokens && s.tokens == drafted.tokens)
        #if ANTKERNELS_HAS_CPU_MTP_STREAMING
        // With kernels that stream it, CPU MTP hands each token over as it picks it, and samples as plain decoding does.
        #expect(try #require(streamed.lastGenerationStats).usedSpeculation == true)
        let sampled = LLMOptions(maxTokens: 8, temperature: 0.9, topP: 0.95, topK: 8, seed: 11, stopTokens: [])
        var sampledOff = sampled
        sampledOff.speculative = false
        let sampler = try llm.session(context: 64)
        sampler.cpuMTPDraftLengthOverride = 1
        let sOn = try sampler.generate(prompt: [1, 2], options: sampled)
        let sOff = try llm.session(context: 64).generate(prompt: [1, 2], options: sampledOff)
        #expect(sOn.tokens == sOff.tokens)
        #else
        // Before it, streaming on the CPU decodes one token at a time: MTP hands its tokens back only at the end.
        #expect(try #require(streamed.lastGenerationStats).usedSpeculation == false)
        #endif
    }
}
#endif
