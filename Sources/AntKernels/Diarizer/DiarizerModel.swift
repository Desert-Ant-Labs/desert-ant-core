// A query-based speaker diarizer (Who's EEND-M2F) on the Ant Kernels' CPU backend: the filterbank of one window to
// its 100ms memory and 10ms frames (`encode`), then to each speaker query's presence logit and mask logits over the
// frames (`queries`), as Who's two graphs per window split it. One file serves every window whose frames are a
// multiple of `down` up to `maxFrames`.

/// Why a window was refused before any kernel ran.
public enum DiarizerInputError: Error, Equatable, CustomStringConvertible {
    case frames(Int, down: Int, max: Int)
    case memory(Int, frames: Int, down: Int)

    public var description: String {
        switch self {
        case .frames(let t, let down, let max): "\(t) frames: a window is a multiple of \(down) frames, 1 to \(max)"
        case .memory(let l, let t, let down): "a memory of \(l) frames for \(t) frames, which need \(t / down)"
        }
    }
}

public final class DiarizerModel: @unchecked Sendable {
    public let weights: DiarizerWeights
    let backend: CPUBackend
    let runner: DiarizerRunner<CPUBackend>

    /// `threads` run every op. Workers pin from the `pinBase`-th fastest CPU.
    public init(path: String, threads: Int, pinBase: Int = 0) throws {
        weights = try DiarizerWeights(path: path)
        let pool = Pool(threads: max(threads, 1), pinBase: pinBase)
        backend = CPUBackend(pool: pool, gemvThreads: max(threads, 1))
        runner = DiarizerRunner(backend: backend)
        backend.prepare(weights.matrices)
    }

    public var mels: Int { weights.mels }
    public var width: Int { weights.width }
    public var queryCount: Int { weights.queries }
    public var down: Int { weights.down }
    public var maxFrames: Int { weights.maxFrames }

    /// The filterbank `mel` [frames][mels] to the 100ms memory [frames / down][width] and the 10ms frames
    /// [frames][width].
    public func encode(mel: UnsafePointer<Float>, frames T: Int, memory: UnsafeMutablePointer<Float>, into frames: UnsafeMutablePointer<Float>) throws {
        guard T > 0, T % down == 0, T <= maxFrames else { throw DiarizerInputError.frames(T, down: down, max: maxFrames) }
        backend.pool.withCaller(pinned: backend.profile.pinCaller, always: true) {
            let L = runner.encode(weights, mel: mel, frames: T, into: frames, pool: backend.pool)
            memory.update(from: runner.x, count: L * width)
        }
    }

    /// The memory [low][width] and frames [frames][width] `encode` gave to presence logits [queries], the normed
    /// queries [queries][width] and mask logits [queries][frames].
    public func queries(memory: UnsafePointer<Float>, low L: Int, frames: UnsafePointer<Float>, count T: Int, presence: UnsafeMutablePointer<Float>,
                        queries: UnsafeMutablePointer<Float>, masks: UnsafeMutablePointer<Float>) throws {
        guard T > 0, T % down == 0, T <= maxFrames else { throw DiarizerInputError.frames(T, down: down, max: maxFrames) }
        guard L == T / down else { throw DiarizerInputError.memory(L, frames: T, down: down) }
        backend.pool.withCaller(pinned: backend.profile.pinCaller, always: true) {
            runner.queries(weights, memory: UnsafeMutablePointer(mutating: memory), low: L, frames: UnsafeMutablePointer(mutating: frames), count: T,
                           presence: presence, queries: queries, masks: masks)
        }
    }
}
