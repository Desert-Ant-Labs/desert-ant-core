import DesertAnt

extension EyeModel {
    package static var runtimePolicy: RuntimePolicy {
        #if os(macOS) && canImport(CoreML)
        // Core ML can keep the generated transformer on the Mac GPU even when the Neural Engine runs it faster.
        if CoreMLPolicy.hasNeuralEngine {
            return CoreMLPolicy.policy(today: .cpuAndNPU)
        }
        #endif
        return CoreMLPolicy.policy(today: .all)
    }
}
