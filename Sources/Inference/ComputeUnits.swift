import PlatformSupport

/// The hardware a model may run on, the same on every platform and modeled on Core ML's `MLComputeUnits`.
///
/// Every model takes these units, and they mean the same in each (a model that takes `ComputeUnits?` reads nil as
/// ``all``):
///
/// - ``all`` uses the model's preferred order.
/// - ``cpuOnly`` limits the model to the CPU.
/// - ``cpuAndGPU`` tries the GPU first.
/// - ``cpuAndNPU`` tries the Neural Engine on Apple platforms and acts like ``all`` elsewhere.
///
/// On Apple platforms, if a Core ML program fails to open on the preferred compute units, the SDK tries the
/// model's usual order. Other platforms use the Ant Kernels' runtime policy and GPU self-tests.
public enum ComputeUnits: Sendable, Hashable {
    /// The model's preferred order.
    case all
    /// The CPU only.
    case cpuOnly
    /// Prefer the GPU.
    case cpuAndGPU
    /// Prefer the NPU.
    case cpuAndNPU

    /// The Neural Engine and the CPU: ``cpuAndNPU``.
    @available(*, deprecated, renamed: "cpuAndNPU")
    public static var cpuAndNeuralEngine: ComputeUnits { .cpuAndNPU }

    /// Whether a GPU may run: every value but ``cpuOnly``, since a preference falls back to the fastest path.
    public var allowsGPU: Bool { self != .cpuOnly }

    /// The units for a device where `model` has no NPU path: ``cpuAndNPU`` loads as ``all`` and logs one line. Every
    /// other value comes back unchanged.
    public func withoutNPUPath(model: String) -> ComputeUnits {
        withoutNPUPath { Log.info($0, source: model) }
    }

    /// The same, with the log line going to `note`.
    func withoutNPUPath(note: (String) -> Void) -> ComputeUnits {
        guard self == .cpuAndNPU else { return self }
        note("No NPU path on this device, so the fastest path that passes runs the model.")
        return .all
    }

    /// The units on this platform, where the SDK's only NPU path is Core ML's: unchanged on Apple platforms, and
    /// ``withoutNPUPath(model:)`` everywhere else.
    public func onThisPlatform(model: String) -> ComputeUnits {
        #if canImport(CoreML)
        return self
        #else
        return withoutNPUPath(model: model)
        #endif
    }

    /// The units a host binding passes as a number, the Kotlin SDK's `ComputeUnits.nativeValue`: 0 all, 1 cpuOnly,
    /// 2 cpuAndGPU, 3 cpuAndNPU. Any other number reads as ``all``.
    public init(bindingValue: Int32) {
        switch bindingValue {
        case 1: self = .cpuOnly
        case 2: self = .cpuAndGPU
        case 3: self = .cpuAndNPU
        default: self = .all
        }
    }

    /// The number ``init(bindingValue:)`` reads.
    public var bindingValue: Int32 {
        switch self {
        case .all: 0
        case .cpuOnly: 1
        case .cpuAndGPU: 2
        case .cpuAndNPU: 3
        }
    }
}

/// A precision hint retained for compatibility. Current backends choose their own precision.
package enum GPUPrecision: Int32, Sendable {
    /// fp16 math with fp32 accumulation.
    case fp16WithFp32Accumulation = 3
    /// fp32 throughout, for a graph whose outputs still drift too far at fp16
    /// with fp32 accumulation (Toxic's heads on Adreno).
    case fp32 = 2
}
