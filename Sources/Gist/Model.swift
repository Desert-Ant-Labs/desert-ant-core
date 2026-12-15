import DesertAnt

/// Runs the two-stream pipeline: tokenize -> semantic pool + hashed n-grams ->
/// concat -> the MLP head -> per-topic probabilities. Only the head is in the
/// model artifact.
final class Model: @unchecked Sendable {
    let slugs: [String]
    let names: [String: String]
    let threshold: Double

    private let tokenizer: Tokenizer
    /// The table and pool in Swift, for Core ML's head; nil on the Ant Kernels, whose file holds both.
    private let embedding: Embedding?
    private let session: any InferenceSession
    private let ngramDim: Int

    struct Config: Decodable { let slugs: [String]; let ngram_dim: Int; let threshold: Double }

    init(assets: ModelAssets) throws {
        guard let tok = Tokenizer(bytes: assets.tokenizer) else { throw GistError.modelNotFound }
        tokenizer = tok
        embedding = assets.antKernels ? nil : try Embedding(rows: assets.embedding, metaJSON: assets.embeddingMetaJSON)
        let cfg = try JSONDecoder().decode(Config.self, from: assets.configJSON)
        slugs = cfg.slugs
        ngramDim = cfg.ngram_dim
        threshold = cfg.threshold
        names = try Model.parseNames(assets.taxonomyJSON)
        session = assets.session
    }

    private struct Taxonomy: Decodable {
        struct Topic: Decodable { let slug: String; let name: String }
        let topics: [Topic]
    }
    private static func parseNames(_ json: String) throws -> [String: String] {
        let tax = try JSONDecoder().decode(Taxonomy.self, from: json)
        return Dictionary(uniqueKeysWithValues: tax.topics.map { ($0.slug, $0.name) })
    }

    /// Full 36-topic probability distribution for `text`.
    func scores(_ text: String) async throws -> [String: Double] {
        let ids = tokenizer.encode(text)
        let ngrams = NGrams.features(text, dim: ngramDim)
        let inputs: [String: Tensor]
        if let embedding {
            inputs = ["features": Tensor(float32: embedding.pool(ids: ids) + ngrams, shape: [1, embedding.dim + ngrams.count])]
        } else {
            // The file pools every token, however many. A text with none still passes one id, masked, so the tensors
            // are never empty; the pool of no kept token is zeros, as the Swift pool's.
            let kept = ids.map { Int32($0) }
            let row = kept.isEmpty ? [0] : kept
            inputs = ["ids": Tensor(int32: row, shape: [1, row.count]),
                      "mask": Tensor(int32: [Int32](repeating: kept.isEmpty ? 0 : 1, count: row.count), shape: [1, row.count]),
                      "ngrams": Tensor(float32: ngrams, shape: [1, ngrams.count])]
        }
        let out = try await session.run(inputs: inputs, outputs: ["topic_probs"])[0]
        guard let probs = out.float32Values, probs.count >= slugs.count else {
            throw GistError.predictionFailed
        }
        var result: [String: Double] = [:]
        for (i, slug) in slugs.enumerated() { result[slug] = Double(probs[i]) }
        return result
    }
}
