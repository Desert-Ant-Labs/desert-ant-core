// Elementwise helpers. NEON intrinsics only: Swift's generic SIMD conversions, min/max and reductions compile to calls.
import CAntKernels

@inline(__always)
func load4(_ p: UnsafeRawPointer, _ i: Int) -> SIMD4<Float> { p.loadUnaligned(fromByteOffset: i * 4, as: SIMD4<Float>.self) }
@inline(__always)
func store4(_ p: UnsafeMutableRawPointer, _ i: Int, _ v: SIMD4<Float>) { p.storeBytes(of: v, toByteOffset: i * 4, as: SIMD4<Float>.self) }

/// `count`: a multiple of 4.
@inline(__always)
func addInPlace(_ x: UnsafeMutablePointer<Float>, _ y: UnsafePointer<Float>, _ count: Int) {
    let a = UnsafeMutableRawPointer(x), b = UnsafeRawPointer(y)
    for i in stride(from: 0, to: count, by: 4) { store4(a, i, load4(a, i) + load4(b, i)) }
}

/// `count`: a multiple of 4.
@inline(__always)
func reluInPlace(_ x: UnsafeMutablePointer<Float>, _ count: Int) {
    let r = UnsafeMutableRawPointer(x)
    for i in stride(from: 0, to: count, by: 4) { store4(r, i, vmaxq_f32(load4(r, i), .zero)) }
}
