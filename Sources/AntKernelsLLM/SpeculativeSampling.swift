// Sampled verification for speculative decoding: the target picks at each verified position with the same Picker plain
// decoding uses, so a seed writes the same tokens with speculation on or off.

import AntKernels
import CAntKernels
#if canImport(Glibc)
import Glibc
#elseif canImport(Android)
import Android
#elseif canImport(ucrt)
import ucrt
#elseif canImport(WASILibc)
import WASILibc
#elseif canImport(Darwin)
import Darwin
#endif

/// What one verify round settled: the tree nodes whose inputs the cache now keeps (the root first) and the token
/// picked at each, one a node. A round ends early when the caller stops taking tokens (`halted`), or at a node whose
/// logits are not all finite (`nonFinite`). That node picks nothing but stays the last of `nodes`: plain decoding has
/// fed its input when it throws, so the cache keeps it too.
struct SpeculativeRound {
    var nodes: [Int] = []
    var tokens: [Int] = []
    var halted = false
    var nonFinite = false

    /// The drafts the target picked: every kept node after the root.
    var draftsAccepted: Int { max(0, nodes.count - 1) }
}

enum SpeculativeSampling {
    /// Walks a verified draft tree from the root: `pick` gives the target's token at a node (nil when its logits are
    /// not all finite), `emit` takes each token as it is picked and says whether to go on. The walk moves to the child
    /// whose draft token is the pick and ends at the first pick no child drafted, so a sampling `pick` draws exactly
    /// once per token, as plain decoding does. A linear chain is the tree whose node j has the one child j + 1;
    /// `drafts[j]` is node j's token.
    static func walk(children: [[Int]], drafts: UnsafePointer<Int32>, pick: (Int) -> Int?,
                     emit: (Int) -> Bool) -> SpeculativeRound {
        var round = SpeculativeRound()
        var node = 0
        while true {
            guard let t = pick(node) else {
                round.nodes.append(node)
                round.nonFinite = true
                return round
            }
            round.nodes.append(node)
            round.tokens.append(t)
            if !emit(t) {
                round.halted = true
                return round
            }
            guard let child = children[node].first(where: { Int(drafts[$0]) == t }) else { return round }
            node = child
        }
    }

    /// Picks from node `node`'s row of `logits`, `vocab` floats a node, or nil when the row is not all finite or
    /// `step`, the count of tokens already written, is the step `poison` a test marks as non-finite.
    static func pick(_ picker: inout Picker, logits: UnsafePointer<Float>, vocab: Int, node: Int, step: Int = 0,
                     poison: Int? = nil) -> Int? {
        let row = UnsafeBufferPointer(start: logits + node * vocab, count: vocab)
        guard pickable(row, step: step, poison: poison) else { return nil }
        return picker.pick(row)
    }

    /// Whether logits can be picked from at `step`: all finite, and not the step `poison` a test marks as non-finite.
    static func pickable(_ logits: UnsafeBufferPointer<Float>, step: Int, poison: Int?) -> Bool {
        step != poison && Picker.allFinite(logits)
    }

    /// The children of a draft chain of `k` tokens after the root.
    static func chain(_ k: Int) -> [[Int]] {
        (0...k).map { $0 < k ? [$0 + 1] : [] }
    }

    /// Writes tests' chosen drafts over a round's: each node's last child takes `tokens[position + depth]`, the token
    /// the test expects at that cache position, and its other children, and every child where the test expects
    /// nothing, take other tokens. The root sits at `position`.
    static func overrideDrafts(_ drafts: UnsafeMutablePointer<Int32>, children: [[Int]], position: Int,
                               tokens: [Int: Int], vocab: Int) {
        var depth = [Int](repeating: 0, count: children.count)
        for u in children.indices {
            let want = tokens[position + depth[u] + 1]
            for (i, c) in children[u].enumerated() {
                depth[c] = depth[u] + 1
                let other = ((want ?? 0) + 1 + i) % vocab
                drafts[c] = Int32(i == children[u].count - 1 ? (want ?? other) : other)
            }
        }
    }
}

/// What `.auto` does on Metal; docs/speculation.md has the rule and the measurements behind each choice.
///
/// `sampled` lets a dense or Gemma 4 file with no `.auto` chain, off a Mac, draft sampled calls with EAGLE-3 anyway;
/// it is off, and only tests turn it on. On a Mac every family's own chain (`batchedAssistantChain`,
/// `DenseMetalModel.autoChain`, Qwen3.5's and Inkling's) covers greedy and sampled calls alike.
///
/// `batchedAssistant` lets `.auto` verify a Gemma 4 Silver file's assistant chain with the batched kernels (fp16
/// activations, fp32 sums) on every Mac (`batchedAssistantChain`) until `exactAssistantChain` is set;
/// `qwen35SilverExactAuto` does the same for Qwen3.5 Silver. Batched rows are not decode's bit for bit, so a drafted
/// reply can differ from plain decoding's where two tokens nearly tie; Silver files ship them under the quality bar.
/// Standard files (`ModelEdition`) only ever verify exactly, and explicit modes keep the exact verify. Dense and
/// Inkling `.auto` verify with decode's arithmetic.
/// A model file's edition, from its feed-forward weights: Silver files store them in NL3 or NL2, below 4 bits, and
/// Standard files in NL4, NV4, MX8 or wider. Silver files are judged on quality, Standard files on bit-identical replies.
package enum ModelEdition: Equatable, Sendable {
    case standard, silver

    package init(feedForwardKinds kinds: [AntLLMQuant]) {
        self = kinds.contains { $0 == .nl3 || $0 == .nl2 } ? .silver : .standard
    }
}

enum MetalAutoSpeculation {
    static let sampled = false
    static let batchedAssistant = true

    /// The chain a Gemma 4 file's assistant drafts under `.auto` with the batched verify while `exactAssistantChain`
    /// is nil, on every Mac (`drafts`), nil elsewhere: 3 for E2B (width 1536), 2 for E4B (width 2560). Chain 3 ran
    /// fastest on E2B Silver and E2B NL4; on E4B Silver and E4B NL4 chain 2 matched chain 3's means on the M3 Ultra,
    /// M4 and M6 and kept every prompt above 1.05x where chain 3 dropped some below plain.
    static func batchedAssistantChain(drafts: Bool, width: Int) -> Int? {
        drafts ? (width <= 1536 ? 3 : 2) : nil
    }

    /// Whether a Qwen3.5 Silver file's `.auto` verifies its chain with decode's arithmetic; the one switch for that
    /// family's Silver files. Standard files always verify exactly. Off: 4B and 9B Silver pass the quality bar on the
    /// batched verify (GSM8K and HumanEval scores equal to plain, no degenerate output, 144 of 144 repeats identical),
    /// and it runs 2.44x and 2.35x plain on 9B Silver on the M4 against exact's 1.38x and 1.34x.
    static let qwen35SilverExactAuto = false

    /// Whether `.auto` may verify a file's drafts with a path whose replies can differ from plain decoding's. Only
    /// Silver files may, under the quality bar; a Standard file's drafted replies are plain decoding's bit for bit, so it
    /// takes an exact verify or decodes plainly.
    static func allowsInexactVerify(_ edition: ModelEdition) -> Bool {
        edition == .silver
    }

    /// The chain every Gemma 4 file's assistant drafts under `.auto` on a Mac with the exact verify, or nil while that
    /// verify doesn't pay. This is the one switch: set, every Gemma file drafts this chain with decode's arithmetic and
    /// leaves the batched verify. Nil for now: decode's kernels re-read every weight for each verified row,
    /// and chains 2 and 3 measured 0.94-0.98x plain on E2B Silver, E2B NL4 and E4B Silver across the M3 Ultra, M4
    /// and M6, under the Mac rule's 1.05x. Until it is set, every Gemma file drafts with the
    /// batched verify at `batchedAssistantChain`.
    static let exactAssistantChain: Int? = nil

    /// Whether `.auto` drafts: on an Apple silicon GPU (`draftsByDefault(device:)`) in a macOS build, so every Apple
    /// silicon Mac and a macOS VM on one, and not an Intel Mac's GPU, an iPhone, or an M-series iPad or Vision Pro.
    /// There is no table of chips: an M1 drafts as an M6 does, with the model's one chain.
    /// Whether ANT_LLM_NO_SPEC=1 is set: every Metal family's `.auto` then decodes plainly, for debugging. Explicit
    /// modes still draft.
    static var disabledByEnvironment: Bool {
        getenv("ANT_LLM_NO_SPEC").map { String(cString: $0) } == "1"
    }

    static func draftsByDefault(appleSiliconGPU: Bool, onMac: Bool) -> Bool {
        onMac && appleSiliconGPU
    }

    #if os(macOS)
    static let isMacOS = true
    #else
    static let isMacOS = false
    #endif
}

/// The calls a backend gives `HostSpeculation.run`, which picks every token on the host. Logits are the vocabulary's
/// floats as plain decoding picks from (softcapped where the model caps them); a greedy call asks for argmaxes instead.
struct HostSpeculationHooks {
    var vocab: Int
    var maxContext: Int
    /// The cache position.
    var position: () -> Int
    /// Runs the prompt; returns the argmax of its last position, or writes that position's logits when given a buffer.
    var prefill: (_ logits: UnsafeMutablePointer<Float>?) throws -> Int
    /// Lays out a round's nodes from the anchor (node 0): writes their tokens and parents, returns the node count.
    var draft: (_ anchor: Int, _ toks: UnsafeMutablePointer<Int32>, _ parents: UnsafeMutablePointer<Int32>) throws -> Int
    /// Runs the target over the `n` nodes in `toks` without moving the position; writes each node's argmax unless
    /// `wantLogits`, when `logitsRow` reads them.
    var verify: (_ toks: UnsafePointer<Int32>, _ n: Int, _ wantLogits: Bool, _ argmax: UnsafeMutablePointer<Int32>) throws -> Void
    var logitsRow: (_ row: Int, _ out: UnsafeMutablePointer<Float>) throws -> Void
    /// Keeps the round's nodes `path` (root first) with the token picked at each and moves the position past them. A
    /// last node whose logits were not finite takes token 0; the call throws next, and `finish` leaves that position
    /// waiting for the next call's first token, as after any last position.
    var commit: (_ path: [Int32], _ tokens: [Int32]) throws -> Void
    /// One plain decode step on `tok`, as `prefill` returns its result.
    var plainStep: (_ tok: Int, _ logits: UnsafeMutablePointer<Float>?) throws -> Int
    /// Ends the call, settling the cache and the draft's state for a follow-up call.
    var finish: () throws -> Void
    /// The node count a round needs, to fall back to plain steps near the end of the context.
    var roundNodes: Int
    /// Tests' drafts: given a round's nodes, children and root position, may write other draft tokens.
    var overrideDrafts: ((_ toks: UnsafeMutablePointer<Int32>, _ children: [[Int]], _ position: Int) -> Void)? = nil
    /// The sampled step whose logits tests treat as non-finite.
    var nonFiniteStep: Int? = nil
}

/// Which draft a model's last generate call decoded with, so a caller can report the speculative method it ran.
public enum SpeculativeDraftKind: String, Sendable {
    /// The call decoded plainly: speculation was off, the model has no usable draft, or `.auto` chose plain.
    case none
    case assistant
    case eagle3
}

enum HostSpeculation {
    /// One speculative call: the same tokens, stops and cache contract as the backend's plain decoding, with every token
    /// picked on the host from the target's logits (or argmax), one pick a token, so a seed draws the same tokens. It
    /// drafts every round until the call ends; only a round that would run past the context decodes one plain step.
    static func run(prompt: [Int], maxTokens: Int, sampling: Sampling, stops: Set<Int>,
                    onToken: ((Int) -> Bool)?, hooks h: HostSpeculationHooks) throws -> (Generation, SpeculationStats?) {
        let greedy: Bool
        if case .greedy = sampling { greedy = true } else { greedy = false }
        var picker = Picker(sampling)
        var out: [Int] = [], stopped = false
        var logits = [Float](repeating: 0, count: greedy ? 0 : h.vocab)
        var rowLogits = [Float](repeating: 0, count: greedy ? 0 : h.vocab)
        var toks = [Int32](repeating: 0, count: 32), parents = [Int32](repeating: -1, count: 32)
        var argmax = [Int32](repeating: 0, count: 32)
        var rounds = 0, drafted = 0, accepted = 0

        func emit(_ t: Int) -> Bool {
            if stops.contains(t) { stopped = true; return false }
            out.append(t)
            if let onToken, !onToken(t) { return false }
            return out.count < maxTokens
        }
        func pickLogits() throws -> Int {
            try logits.withUnsafeBufferPointer { lp in
                guard SpeculativeSampling.pickable(lp, step: out.count, poison: h.nonFiniteStep) else {
                    throw NonFiniteLogits(step: out.count)
                }
                return picker.pick(lp)
            }
        }
        func step(_ tok: Int?) throws -> Int {
            try logits.withUnsafeMutableBufferPointer { lp in
                let ptr = greedy ? nil : lp.baseAddress
                return try tok.map { try h.plainStep($0, ptr) } ?? h.prefill(ptr)
            }
        }
        func stats() -> SpeculationStats? {
            rounds > 0 ? SpeculationStats(rounds: rounds, drafted: drafted, accepted: accepted) : nil
        }

        let t0 = ant_now()
        let first = try step(nil)
        let t1 = ant_now()
        var anchor = first
        do {
            if !greedy { anchor = try pickLogits() }
            var going = maxTokens > 0 && emit(anchor)
            while going {
                if h.position() + h.roundNodes > h.maxContext {
                    let r = try step(anchor)
                    let next = greedy ? r : try pickLogits()
                    going = emit(next)
                    anchor = next
                    continue
                }
                let n = try toks.withUnsafeMutableBufferPointer { tp in
                    try parents.withUnsafeMutableBufferPointer { pp in try h.draft(anchor, tp.baseAddress!, pp.baseAddress!) }
                }
                var children = [[Int]](repeating: [], count: n)
                for c in 1..<max(1, n) where parents[c] >= 0 { children[Int(parents[c])].append(c) }
                if let override = h.overrideDrafts {
                    toks.withUnsafeMutableBufferPointer { override($0.baseAddress!, children, h.position()) }
                }
                try toks.withUnsafeBufferPointer { tp in
                    try argmax.withUnsafeMutableBufferPointer { ap in try h.verify(tp.baseAddress!, n, !greedy, ap.baseAddress!) }
                }
                rounds += 1
                drafted += n - 1
                var pickError: Error?
                let round = toks.withUnsafeBufferPointer { tp in
                    SpeculativeSampling.walk(children: children, drafts: tp.baseAddress!, pick: { node in
                        if greedy { return Int(argmax[node]) }
                        do {
                            try rowLogits.withUnsafeMutableBufferPointer { try h.logitsRow(node, $0.baseAddress!) }
                        } catch {
                            pickError = error
                            return nil
                        }
                        return rowLogits.withUnsafeBufferPointer { rp in
                            SpeculativeSampling.pickable(rp, step: out.count, poison: h.nonFiniteStep) ? picker.pick(rp) : nil
                        }
                    }, emit: emit)
                }
                if !round.nodes.isEmpty {
                    try h.commit(round.nodes.map { Int32($0) }, round.tokens.map { Int32($0) } + (round.nonFinite ? [0] : []))
                }
                accepted += round.draftsAccepted
                if let pickError { throw pickError }
                if round.nonFinite { throw NonFiniteLogits(step: out.count) }
                going = !round.halted
                if let last = round.tokens.last { anchor = last }
            }
            try h.finish()
        } catch {
            try? h.finish()
            throw error
        }
        let gen = Generation(tokens: out, stopped: stopped, promptTokens: prompt.count,
                             prefillSeconds: t1 - t0, decodeSeconds: ant_now() - t1)
        return (gen, stats())
    }
}

#if canImport(CAntGPU)
/// Whether a Vulkan model drafts by default: where drafting has measured at least 1.05x plain decoding with no prompt
/// under 0.98x, greedy on 4 prompts of 256 tokens with a follow-up each, replies identical to plain on every run.
/// - NVIDIA discrete GPUs: on the RTX 5090, Gemma 4 E2B with the assistant ran 2.37x and Ministral 3 with EAGLE-3 1.56x.
/// - The Radeon 780M on RADV, named "AMD Radeon 780M Graphics (RADV PHOENIX)" on every host measured (Ryzen 7 255 and
///   others), where verify runs multi-row twins of decode's matvecs: E2B with the assistant ran 2.99x, E4B with the
///   assistant 3.09x and Ministral 3 with EAGLE-3 1.63x. Other RADV GPUs stay plain until measured.
/// Every other device decodes plainly until it is measured. On the Intel Arc 140V a 5-row verify takes 97ms against a
/// 30ms plain step (E2B 1.03x, Ministral 1.02x). On the Radeon 820M with AMD's own driver, the Gemma 4 assistant's
/// drafts were never accepted (E2B 0.97x) and Ministral accepted every draft, which its plain output has to explain
/// first.
enum VulkanAutoSpeculation {
    static func drafts(deviceName: String) -> Bool {
        guard case .success(let devices) = GPUDevice.list(),
              let d = devices.first(where: { $0.name == deviceName }) else { return false }
        return (d.vendor == 0x10DE && d.discrete) || deviceName == "AMD Radeon 780M Graphics (RADV PHOENIX)"
    }
}
#endif
