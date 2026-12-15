// Q4 and Q8 weights (layouts in CAntKernels/reference.c) and Q8 activations.
import CAntKernels

/// A quantized matrix: Q4 (default) or Q8 codes, four rows per group, fp16 scales as bits.
public struct Q4Matrix: @unchecked Sendable {
    public let rows: Int, cols: Int
    public var q8 = false
    /// Q8C: one fp32 scale per row, codes in eight-row panels of eight-byte tiles (scales unused).
    public var rowScales: UnsafePointer<Float>? = nil
    /// Q6C: Q8C with six-bit codes, 48-byte tiles in Q8C's order (ant_q6_panel).
    public var q6 = false
    public let codes: UnsafePointer<UInt8>
    public let scales: UnsafePointer<UInt16>
    public var blocks: Int { cols / 32 }
    public var groups: Int { rows / 4 }
    public init(rows: Int, cols: Int, codes: UnsafePointer<UInt8>, scales: UnsafePointer<UInt16>) {
        self.rows = rows; self.cols = cols; self.codes = codes; self.scales = scales
    }
}

public extension Q4Matrix {
    /// The matrix as int8 rows [rows][cols] and one scale a row (ant_i8_rows), split by rows over `pool`'s threads when
    /// given: each row is converted on its own, so the bytes are the same however many threads share the rows.
    func int8Rows(into w: UnsafeMutablePointer<Int8>, scales s: UnsafeMutablePointer<Float>, pool: Pool? = nil) {
        let q = Int32(q8 ? 1 : 0), K = Int32(cols)
        guard let pool, rows > 1 else { ant_i8_rows(codes, scales, q, K, w, s, 0, Int32(rows)); return }
        pool.parallelFor(rows) { a, b in ant_i8_rows(codes, scales, q, K, w, s, Int32(a), Int32(b)) }
    }
}

/// Activation rows as int8, per 32-block scale (including the weights' 1/16).
public struct Q8Rows: @unchecked Sendable {
    public let cols: Int, capacity: Int
    public let codes: UnsafeMutablePointer<Int8>     // [capacity][cols]
    public let scales: UnsafeMutablePointer<Float>   // [capacity][cols/32]
    /// The rows again, transposed into the block-scaled product's tiles once per quantize instead of once per matrix
    /// call (x86 with VNNI), and how many rows they hold (-1: stale).
    public let transposed: UnsafeMutablePointer<UInt8>?, transposedScales: UnsafeMutablePointer<Float>?
    let transposedRows: UnsafeMutablePointer<Int>
    /// Rows per transposed tile (0: none).
    let tile: Int
    public init(cols: Int, capacity: Int) {
        self.cols = cols; self.capacity = capacity
        codes = .allocate(capacity: cols * capacity)
        scales = .allocate(capacity: cols / 32 * capacity)
        transposedRows = .allocate(capacity: 1); transposedRows.initialize(to: -1)
        tile = Int(kernels.tile_rows)
        if tile > 0 {
            let rows = (capacity + tile - 1) / tile * tile
            transposed = .allocate(capacity: rows * cols); transposedScales = .allocate(capacity: rows * cols / 16)
        } else {
            transposed = nil; transposedScales = nil
        }
    }

    /// The owner calls this once.
    public func free() {
        codes.deallocate(); scales.deallocate(); transposedRows.deallocate()
        transposed?.deallocate(); transposedScales?.deallocate()
    }

    /// The pre-transposed rows when they hold exactly rows [0, n).
    @inline(__always)
    func transposedFor(_ n: Int) -> (UnsafePointer<UInt8>, UnsafePointer<Float>)? {
        guard transposedRows.pointee == n, let t = transposed, let s = transposedScales else { return nil }
        return (UnsafePointer(t), UnsafePointer(s))
    }

    @inline(__always)
    public func quantize(_ x: UnsafePointer<Float>, _ n: Int) {
        quantize(x, 0, n)
        if let t = transposed, let s = transposedScales, n >= 8 {
            kernels.transpose!(codes, scales, Int32(n), Int32(cols), t, s)
            transposedRows.pointee = n
        }
    }

    @inline(__always)
    public func quantize(_ x: UnsafePointer<Float>, _ j0: Int, _ j1: Int) {
        transposedRows.pointee = -1
        kernels.quantize_rows!(x, Int32(cols), Int32(j0), Int32(j1), codes, scales)
    }
}
