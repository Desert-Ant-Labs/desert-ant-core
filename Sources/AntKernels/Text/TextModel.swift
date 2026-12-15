// A text encoder on the Ant Kernels: token ids and their mask to each function's outputs, the trunk computed on the
// kept tokens only.

public final class TextModel: @unchecked Sendable {
    public let encoder: TextEncoder
    let backend: CPUBackend
    let runner: TextRunner<CPUBackend>

    /// `threads` run every op, `productThreads` (little cores past `threads`) join the matrix products. Workers pin
    /// from the `pinBase`-th fastest CPU. `sharing` reuses another model's weights and repacked matrices.
    public init(path: String, threads: Int, productThreads: Int, pinBase: Int = 0, sharing: TextModel? = nil) throws {
        encoder = try sharing?.encoder ?? TextEncoder(path: path)
        backend = CPUBackend(pool: Pool(threads: max(productThreads, threads), narrow: threads, pinBase: pinBase), gemvThreads: threads)
        runner = TextRunner(backend: backend, encoder: encoder)
        // xlm-roberta's outlier channels take a per-row activation scale apart: one scale per 32 inputs instead.
        backend.activationBlock = 32
        backend.textOrder = true
        if let other = sharing { backend.packed = other.backend.packed } else { backend.prepare(encoder.matrices) }
    }

    public enum Failure: Error, Equatable {
        case noFunction(String)
        case tooLong(sequence: Int, tokens: Int, most: Int)
        case token(Int)
        /// The n-gram bag's inputs are missing, extra, or outside its tables.
        case bagInputs(String)
        /// Buffers for this many sequences and tokens would not fit in memory's addresses.
        case tooLarge(sequences: Int, tokens: Int)
        /// A kept token's position is outside the rows of a table read by position (the positions table, the RoPE
        /// angles): a mask that keeps a token further along the row than the file has positions for.
        case position(sequence: Int, position: Int, rows: Int)
    }

    /// `function`'s outputs for `sequences` rows of `width` token ids and their mask (a token is kept where its mask is
    /// not 0), the function's float input [sequences][extraWidth] when it has one, and its n-gram bag's inputs when it
    /// has a bag. Each output [sequences][width].
    public func run(_ function: String, ids: UnsafePointer<Int32>, mask: UnsafePointer<Int32>, sequences: Int, width T: Int,
                    extra: UnsafePointer<Float>?, bag: BagInputs? = nil) throws -> [[Float]] {
        let f = encoder
        guard let fn = f.functions.first(where: { $0.name == function }) else { throw Failure.noFunction(function) }
        try check(bag, for: fn, sequences: sequences)
        // Every kept token's position indexes each table read by position: it must be one of their rows. Without such
        // a table, `positions` is still the most tokens a sequence may hold, wherever they sit in the row.
        let rows = f.positionRows
        // A file with no layers pools by summing table rows: a text keeps every token, as Gist's pool always has, and
        // nothing holds more than a row per sequence.
        let streamed = f.layers == 0
        // Every buffer is sized from the sequences and the widest tensor, or the kept tokens and the width: bound both
        // before anything is allocated.
        let widest = (fn.widths + [fn.extraWidth]).map { ($0 + 31) / 32 * 32 }.max()!
        let (rowsT, o1) = sequences.multipliedReportingOverflow(by: T), (perRow, o2) = sequences.multipliedReportingOverflow(by: widest)
        let (trunkRows, o3) = rowsT.multipliedReportingOverflow(by: max(f.width, 3 * f.width, f.ff))
        guard sequences >= 0, T >= 0, !o1, !o2, !o3, perRow <= Int(Int32.max), streamed || trunkRows <= Int(Int32.max) else {
            throw Failure.tooLarge(sequences: sequences, tokens: T)
        }
        var kept: [Int] = [], positions: [Int] = [], places: [Int] = [], spans: [(start: Int, count: Int)] = []
        for r in 0..<sequences {
            let start = kept.count
            var counted = 0
            for i in 0..<T {
                let id = Int(ids[r * T + i])
                guard (0..<f.vocab).contains(id) else { throw Failure.token(id) }
                // RoBERTa numbers the ids that are not its padding id, from first, over the whole row; BERT numbers
                // places.
                let position: Int
                if let pad = f.pad {
                    if id != pad { counted += 1 }
                    position = id == pad ? pad : f.first + counted - 1
                } else {
                    position = f.first + i
                }
                guard mask[r * T + i] != 0 else { continue }
                if let rows, !(0..<rows).contains(position) { throw Failure.position(sequence: r, position: position, rows: rows) }
                guard streamed || kept.count - start < min(fn.maxTokens, f.positions) else {
                    throw Failure.tooLong(sequence: r, tokens: kept.count - start + 1, most: min(fn.maxTokens, f.positions - f.first))
                }
                kept.append(id)
                positions.append(position)
                places.append(r * T + i)
            }
            spans.append((start, kept.count - start))
        }
        return backend.pool.withCaller(pinned: backend.profile.pinCaller, always: true) {
            if !kept.isEmpty && !streamed { runner.encode(f, ids: kept, positions: positions, spans: spans) }
            return runner.heads(f, fn, spans: spans, extra: extra, places: places, tokens: T, ids: kept, bag: bag)
        }
    }

    public func pinned<T>(_ body: () throws -> T) rethrows -> T { try backend.pool.withCaller(pinned: true, body) }
}
