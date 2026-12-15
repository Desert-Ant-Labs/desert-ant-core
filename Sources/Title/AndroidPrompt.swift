import DesertAnt

extension Titles {
    /// Tokens for the prompt and the reply together: the Ant Kernels' cache, less where the file or the memory budget
    /// holds fewer. Training saw prompts of at most 768 tokens.
    static let contextTokens = 2048

    /// The prompt's tokens within `context`: room for the reply and the runtime's start token.
    static func promptBudget(context: Int = contextTokens, maxTokens: Int) -> Int { context - maxTokens - 1 }

    /// The text-only, single-user-message path of Granite's chat template.
    static func androidPrompt(_ passage: String) -> String {
        let instruction = prompt.replacing("{clip}", with: passage)
        return """
            <|start_of_role|>system<|end_of_role|>You are a helpful assistant. Please ensure responses are professional, accurate, and safe.<|end_of_text|>
            <|start_of_role|>user<|end_of_role|>\(instruction)<|end_of_text|>
            <|start_of_role|>assistant<|end_of_role|>
            """
    }

    static func fittedAndroidPrompt(
        _ passage: String, budget: Int, tokenCount: (String) throws -> Int
    ) throws -> String? {
        try fittedPrompt(passage, budget: budget, render: androidPrompt, tokenCount: tokenCount)
    }

    /// `render` of the longest prefix of `passage` whose prompt is at most `budget` tokens, or nil when the empty
    /// passage's is over it.
    static func fittedPrompt(
        _ passage: String, budget: Int, render whole: (String) -> String, tokenCount: (String) throws -> Int
    ) throws -> String? {
        func render(_ prefix: Substring) -> String {
            // The counting API takes a C string, while prefill takes a byte count.
            whole(String(prefix).replacing("\0", with: "\u{FFFD}"))
        }

        var best = whole("")
        var lo = 0
        var hi = 512
        // Probe progressively so dense text reaches the token budget before we
        // pay to tokenize the rest of the passage.
        while true {
            let prefix = passage.prefix(hi)
            let candidate = render(prefix)
            if try tokenCount(candidate) > budget {
                hi = prefix.count
                break
            }
            if prefix.endIndex == passage.endIndex { return candidate }
            best = candidate
            lo = hi
            hi *= 2
        }
        if lo == 0, try tokenCount(best) > budget { return nil }

        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2
            let candidate = render(passage.prefix(mid))
            if try tokenCount(candidate) <= budget {
                lo = mid
                best = candidate
            } else {
                hi = mid
            }
        }
        return best
    }
}
