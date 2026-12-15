package ai.desertant.core

/**
 * The hardware a model may run on, the same on every platform as the Swift SDK's `ComputeUnits`.
 *
 * A GPU or NPU preference falls back to the fastest path that passes on this device, and logs the reason once.
 */
enum class ComputeUnits(internal val nativeValue: Int) {
    /** The fastest path that passes its self-test on this device, as the runtime policy picks it. Default. */
    ALL(0),

    /** The CPU only. No GPU or NPU is listed or opened. */
    CPU_ONLY(1),

    /** A preference for the GPU; the SDK falls back to the fastest path that passes on this device. */
    CPU_AND_GPU(2),

    /** A preference for the NPU; the SDK falls back to the fastest path that passes on this device. Android has no NPU path yet, so the model loads as with [ALL]. */
    CPU_AND_NPU(3),
}
