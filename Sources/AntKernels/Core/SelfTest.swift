import CAntKernels

/// Kernels the self-test checks instead of the CPU's own, for the task that sets them: tests inject a fault this way
/// without touching sessions other tests load at the same time.
package enum SelfTestKernels {
    package struct Set: @unchecked Sendable { let kernels: ant_kernels }
    @TaskLocal package static var current: Set?

    /// `body` with the self-test checking `kernels` instead of the CPU's own.
    package static func with<T>(_ kernels: ant_kernels, _ body: () throws -> T) rethrows -> T {
        try $current.withValue(Set(kernels: kernels), operation: body)
    }

    package static func with<T>(_ kernels: ant_kernels, _ body: () async throws -> T) async rethrows -> T {
        try await $current.withValue(Set(kernels: kernels), operation: body)
    }
}

/// Why this CPU's kernels disagree with the scalar reference on a small fixed input, or nil when they agree.
public func kernelSelfTest() -> String? {
    var k = SelfTestKernels.current?.kernels ?? kernels, r = ant_kernels_for(ANT_ISA_SCALAR)!.pointee
    let stage = Int(ant_self_test(&k, &r))
    guard stage > 0 else { return nil }
    let stages = ["quantize_rows", "q4_mul or q8_mul", "i8_quantize or i8_mul", "x86_i8_quantize or x86_i8_mul", "layer_norm", "silu", "gelu", "the decoder's kernels",
                  "i6_mul", "i8b_quantize or i8b_mul", "i8w_mul", "x86_i8s_quantize or x86_i8s_mul", "x86_i6_mul or x86_i6s_mul",
                  "x86_b4_quantize or x86_b4_mul"]
    return "\(k.isa) kernels differ from the scalar reference in \(stages[min(stage, stages.count) - 1])"
}
