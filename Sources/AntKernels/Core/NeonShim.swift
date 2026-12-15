// The NEON intrinsic the Swift side calls, in plain Swift SIMD for builds off Arm. On Arm it comes from <arm_neon.h>
// through CAntKernels.
#if !arch(arm64)
@inline(__always) func vmaxq_f32(_ a: SIMD4<Float>, _ b: SIMD4<Float>) -> SIMD4<Float> { pointwiseMax(a, b) }
#endif
