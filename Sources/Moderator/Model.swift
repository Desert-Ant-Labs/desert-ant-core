import DesertAnt

/// Crops an image, scores every crop, and keeps the per-head max.
/// Normalization is inside the model, so a crop goes in as raw pixels.
final class Model: Sendable {
    private let session: any InferenceSession
    private let antKernels: Bool

    /// Head order of the graph's `scores` output.
    private static let heads = 5

    init(assets: ModelAssets) {
        session = assets.session
        antKernels = assets.antKernels
    }

    func regions(for image: ImagePixels, quality: Quality) async throws -> Regions {
        let crops = try await Preprocess.crops(image, quality: quality)
        let peaks = Peaks(count: crops.count)
        let session = self.session, antKernels = self.antKernels
        try await ParallelRuns.run(count: crops.count, sessions: [session]) { i, session in
            try Task.checkCancellation()
            await peaks.set(i, try await Self.score(crops[i], session: session, antKernels: antKernels))
        }
        let p = await peaks.max()
        return Regions(nipples: p[0], genitals: p[1], buttocks: p[2], nude: p[3], sexAct: p[4])
    }

    /// Pixels are 0-255, so a score that isn't finite from the Ant Kernels means they are wrong on this CPU, and
    /// Moderator has no other runtime here: unsupported.
    static func score(_ rgb: [UInt8], side: Int = Preprocess.side, session: any InferenceSession, antKernels: Bool) async throws -> [Double] {
        let pixels = Tensor(float32: rgb.map(Float.init), shape: [1, side, side, 3])
        let out = try await session.run(inputs: ["image": pixels], outputs: ["scores"])
        guard let scores = out.first?.float32Values, scores.count == heads else { throw ModeratorError.predictionFailed }
        guard scores.allSatisfy(\.isFinite) else {
            throw antKernels ? ModeratorError.unsupported("the Ant Kernels computed a score that isn't finite") : ModeratorError.predictionFailed
        }
        return scores.map(Double.init)
    }
}

/// One slot per crop, filled by concurrent runs.
private actor Peaks {
    private var rows: [[Double]]

    init(count: Int) { rows = Array(repeating: [], count: count) }

    func set(_ index: Int, _ scores: [Double]) { rows[index] = scores }

    func max() -> [Double] {
        (0..<5).map { h in rows.map { $0[h] }.max() ?? 0 }
    }
}
