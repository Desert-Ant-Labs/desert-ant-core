import AntKernels
import CAntKernels

/// Draft files a model can pick up from its own folder when it holds no draft: `<stem>-eagle3.antk` and
/// `<stem>-assistant-mtp.antk`, where the stem may leave off the model's quantization tags (gemma4-e2b-eagle3.antk next to
/// gemma4-e2b-nl4.antk). Only a file of the draft's family whose shape fits the model counts.
enum DraftSidecar {
    /// The EAGLE-3 draft next to the model at `path` for a target `width` wide with `vocab` tokens, if there is one.
    static func eagle3(nextTo path: String, width: Int, vocab: Int) -> String? {
        find(path, kind: ANT_DRAFT_EAGLE3, width: width, vocab: vocab)
    }

    /// The Gemma 4 assistant draft next to the model at `path` for a target `width` wide with `vocab` tokens, if any.
    static func assistant(nextTo path: String, width: Int, vocab: Int) -> String? {
        find(path, kind: ANT_DRAFT_ASSISTANT, width: width, vocab: vocab)
    }

    /// `make()`, or nil when it throws and `optional` is set. A draft found next to the model is optional: one that won't
    /// load leaves the model without a draft rather than keeping it from opening. A draft the caller named still throws.
    static func load<T>(optional: Bool, _ make: () throws -> T?) rethrows -> T? {
        if optional { return (try? make()) ?? nil }
        return try make()
    }

    private static func find(_ path: String, kind: Int32, width: Int, vocab: Int) -> String? {
        guard let w = UInt32(exactly: width), let v = UInt32(exactly: vocab) else { return nil }
        var buf = [CChar](repeating: 0, count: 4096)
        guard ant_draft_sibling(path, kind, w, v, &buf, buf.count) != 0 else { return nil }
        return buf.withUnsafeBufferPointer { String(decoding: $0.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }, as: UTF8.self) }
    }
}
