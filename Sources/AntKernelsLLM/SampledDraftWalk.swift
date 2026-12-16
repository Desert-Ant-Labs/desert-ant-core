import AntKernels
// Sampled speculative decoding for the MTP models: the target model's picks write every token, so a seed gives the same
// text with speculation on or off.

/// One verification round under sampling. The drafts are verified in order: at each position `picker` picks from the
/// target model's logits there, one draw per pick as in plain sampling. A pick equal to a drafted child's token accepts
/// that child and the walk goes on from it; any other pick is the correction and ends the round. After a full accept,
/// the pick at the last drafted position is the bonus token.
struct SampledDraftWalk {
    /// The nodes picked at, the root first, and a node whose logits were not finite: the positions the round commits
    /// to the cache, the same positions plain decoding has fed when it stops there.
    var nodes: [Int] = []
    /// The last pick: the next round's root token, unless `ended`.
    var last = 0
    /// Whether the generation ends in this round: `emit` ended it, or a verified node's logits were not finite.
    var ended = false
    /// The step whose logits were not finite, if a verified node's were. The caller commits `nodes` as usual, then
    /// throws `NonFiniteLogits(step:)`, so the cache is where plain decoding leaves it when it throws.
    var nonFiniteStep: Int?

    /// `logits(node)` is the target model's logits at a verified node, `child(node, token)` the drafted child of a node
    /// holding `token`, if any. `emit` takes each pick in order and returns false to end the generation: a stop token,
    /// the token limit, or the caller's callback. `written` is the count of tokens already written, and `poison` a
    /// step the tests treat as non-finite.
    static func run(written: Int, picker: inout Picker, poison: Int? = nil, logits: (Int) -> UnsafeBufferPointer<Float>,
                    child: (Int, Int) -> Int?, emit: (Int) throws -> Bool) rethrows -> SampledDraftWalk {
        var walk = SampledDraftWalk()
        var node = 0
        while true {
            let step = written + walk.nodes.count
            let l = logits(node)
            guard pickable(l, step: step, poison: poison) else {
                walk.nodes.append(node)
                walk.ended = true
                walk.nonFiniteStep = step
                return walk
            }
            let tok = picker.pick(l)
            walk.nodes.append(node)
            walk.last = tok
            guard try emit(tok) else { walk.ended = true; return walk }
            guard let next = child(node, tok) else { return walk }
            node = next
        }
    }

    /// The same walk on a chain of drafts, node j + 1 the child of node j, with `count` verified nodes.
    static func chain(count: Int, drafted: (Int) -> Int, written: Int, picker: inout Picker, poison: Int? = nil,
                      logits: (Int) -> UnsafeBufferPointer<Float>, emit: (Int) throws -> Bool) rethrows -> SampledDraftWalk {
        try run(written: written, picker: &picker, poison: poison, logits: logits,
                child: { node, tok in node + 1 < count && drafted(node + 1) == tok ? node + 1 : nil }, emit: emit)
    }
}

/// Whether logits can be picked from: all finite, and not the step `poison` that a test marks as non-finite.
func pickable(_ logits: UnsafeBufferPointer<Float>, step: Int, poison: Int?) -> Bool {
    step != poison && Picker.allFinite(logits)
}
