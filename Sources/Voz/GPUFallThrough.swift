#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
import FoundationEssentials
#else
import Foundation
#endif
import DesertAnt

/// Where Voz runs once a GPU the policy planned for the Ant Kernels fails to open or fails its self-test: the CPU kernels
/// rebuilt with their own layout, the engine a `.cpuOnly` load gets, not the failed GPU's layout with CPU encoders in its
/// slots. Nothing downloads for them. The GPU opens in the background while the CPU kernels encode, so the move happens
/// at the first transcription after the open settled without a GPU. `Next` is what that runtime loads as (Voz's
/// Pipeline; anything in tests).
struct GPUFallThrough<Next> {
    /// Whether the planned GPU's open has settled without a GPU.
    let gpuFailed: () -> Bool
    /// The CPU kernels' runtime, or nil when they keep the GPU's layout.
    let next: () -> Next?
    private var spent = false

    init(gpuFailed: @escaping () -> Bool, next: @escaping () -> Next?) {
        self.gpuFailed = gpuFailed; self.next = next
    }

    /// The move after a planned GPU: `cpuKernels` builds the CPU kernels with their own layout. It logs where Voz runs
    /// from then on through `say`; a rebuild that fails leaves the CPU kernels already encoding, in the GPU's layout. The
    /// move hands `moved` the entry that runs Voz next, for selection's outcomes.
    static func after(gpuFailed: @escaping () -> Bool, cpuKernels: @escaping () throws -> Next?,
                      say: @escaping (String) -> Void = { Log.info($0, source: VozModel.id) },
                      moved: @escaping (RuntimePolicy.Entry) -> Void = { _ in }) -> GPUFallThrough {
        GPUFallThrough(gpuFailed: gpuFailed, next: {
            moved(.antCPU)
            do {
                let rebuilt = try cpuKernels()
                say("The GPU the policy picked didn't open, so the CPU kernels run Voz from now on.")
                return rebuilt
            } catch {
                say("The GPU the policy picked didn't open, so the CPU kernels run Voz from now on; they keep the GPU's "
                    + "layout, since rebuilding them failed (\(error)).")
                return nil
            }
        })
    }

    /// The next runtime, once: nil while the GPU may still open or has opened, and after the first answer.
    mutating func take() -> Next? {
        guard !spent, gpuFailed() else { return nil }
        spent = true
        return next()
    }
}
