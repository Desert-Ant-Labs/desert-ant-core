// Core ML opens the model on the app's preferred compute units first, then in the model's own order.
#if os(Android) || os(WASI)
import FoundationEssentials
#else
import Foundation
#endif
import ModelStore
import Usage

public extension RuntimeBackend {
    /// The option of a "coreml" entry that names its compute units: "all", "cpuAndNeuralEngine", "cpuAndGPU" or "cpuOnly".
    static let computeUnitsOption = "computeUnits"
    static let fileOption = "file"

    static func coreML(_ units: ComputeUnits) -> RuntimeBackend { RuntimeBackend("coreml", options: [computeUnitsOption: units.optionName]) }
}

public extension ComputeUnits {
    /// The name a "coreml" entry's computeUnits option carries.
    var optionName: String {
        switch self {
        case .all: "all"
        case .cpuAndNPU: "cpuAndNeuralEngine"
        case .cpuAndGPU: "cpuAndGPU"
        case .cpuOnly: "cpuOnly"
        }
    }

    init?(optionName: String) {
        switch optionName {
        case "all": self = .all
        case "cpuAndNeuralEngine": self = .cpuAndNPU
        case "cpuAndGPU": self = .cpuAndGPU
        case "cpuOnly": self = .cpuOnly
        default: return nil
        }
    }
}

public enum CoreMLPolicy {
    /// Apple's PCI vendor id.
    public static let appleVendor: UInt32 = 0x106B

    /// Every Apple device, with no OS bound, so nothing Apple counts as an unknown device.
    public static let appleClass = RuntimePolicy.DeviceClass(id: "apple", vendor: appleVendor)

    /// The entry that runs `units` through Core ML.
    public static func entry(_ units: ComputeUnits) -> RuntimePolicy.Entry {
        RuntimePolicy.Entry(id: "coreml-\(units.optionName)", backend: .coreML(units))
    }

    /// A model's policy on Apple platforms: `today` first and as the fallback, then cpuOnly.
    public static func policy(today: ComputeUnits) -> RuntimePolicy {
        var entries = [entry(today)]
        if today != .cpuOnly { entries.append(entry(.cpuOnly)) }
        return RuntimePolicy(preferences: [.init(deviceClass: appleClass, entries: entries)], fallback: entry(today))
    }

    /// A preference tries its units first, then the model's order. `.all` keeps that order and `.cpuOnly` limits it
    /// to the CPU.
    public static func policy(_ units: ComputeUnits, model: RuntimePolicy) -> RuntimePolicy {
        switch units {
        case .all: return model
        case .cpuOnly: return policy(today: .cpuOnly)
        case .cpuAndGPU, .cpuAndNPU:
            let first = entry(units)
            var p = model
            p.preferences = model.preferences.map { .init(deviceClass: $0.deviceClass, entries: [first] + $0.entries.filter { $0.id != first.id }) }
            return p
        }
    }

    /// The units a session opens on with no selection (a model file outside the store): `model`'s default
    /// units for `.all`, and `units` as they are otherwise, once ``ComputeUnits/onThisPlatform(model:)`` has read
    /// `.cpuAndNPU` where there is no NPU path. `id` names the model in that log line.
    public static func units(_ units: ComputeUnits, model: RuntimePolicy, id: String) -> ComputeUnits {
        let units = units.onThisPlatform(model: id)
        return units == .all ? defaultUnits(of: model) ?? .all : units
    }

    /// The compute units a policy's default entry names: the model's units before selection existed.
    public static func defaultUnits(of policy: RuntimePolicy) -> ComputeUnits? {
        policy.defaultEntry.backend.options[RuntimeBackend.computeUnitsOption].flatMap(ComputeUnits.init(optionName:))
    }
}

/// One Core ML program a model opens: its file relative to the model's directory and, in a multifunction package,
/// the function.
package struct CoreMLGraph: Sendable, Hashable {
    package var file: String
    package var function: String?
    package init(_ file: String, function: String? = nil) { self.file = file; self.function = function }
}

package extension StoredModel {
    /// All graphs open on the same compute units. A failed open retries the whole group on the next choice.
    func policySessions(_ graphs: [CoreMLGraph], policy: RuntimePolicy, requested: ComputeUnits?,
                        gpuPrecision: GPUPrecision = .fp16WithFp32Accumulation, model: String,
                        sdk: SDKInfo) async throws -> [any InferenceSession] {
        #if canImport(CoreML)
        if graphs.allSatisfy({ $0.file.hasSuffix(".mlmodelc") }) {
            let policy = CoreMLPolicy.policy(requested ?? .all, model: policy)
            let sessions = try CoreMLPolicy.open(model: model, policy: policy) { units in
                try graphs.map { try CoreMLSession(modelPath: self.path($0.file), computeUnits: units, functionName: $0.function) }
            }
            return sessions.map { licensed($0, sdk: sdk) }
        }
        #endif
        let units = CoreMLPolicy.units(requested ?? .all, model: policy, id: model)
        var sessions: [any InferenceSession] = []
        for g in graphs {
            sessions.append(try await inferenceSession(model: g.file, computeUnits: units, gpuPrecision: gpuPrecision,
                                                       functionName: g.function, sdk: sdk))
        }
        return sessions
    }

    func policySession(_ file: String, function: String? = nil, policy: RuntimePolicy, requested: ComputeUnits?,
                       gpuPrecision: GPUPrecision = .fp16WithFp32Accumulation, model: String,
                       sdk: SDKInfo) async throws -> any InferenceSession {
        try await policySessions([CoreMLGraph(file, function: function)], policy: policy, requested: requested,
                                 gpuPrecision: gpuPrecision, model: model, sdk: sdk)[0]
    }
}

#if canImport(CoreML)
import CoreML
import PlatformSupport

extension CoreMLPolicy {
    package static let hasNeuralEngine: Bool = {
        guard #available(iOS 17.0, macOS 14.0, tvOS 17.0, visionOS 1.0, *) else { return false }
        return MLModel.availableComputeDevices.contains {
            if case .neuralEngine = $0 { return true }
            return false
        }
    }()

    /// Whether one configuration runs whatever an entry asks for: the Simulator, or a CI job that pins
    /// DAL_COREML_COMPUTE_UNITS. CoreMLSession.configuration(for:) applies both.
    package static var configurationPinned: Bool {
        #if targetEnvironment(simulator)
        return true
        #else
        return environmentVariable("DAL_COREML_COMPUTE_UNITS") != nil
        #endif
    }

    /// Return the first model that opens. Trying a pinned configuration again would repeat the same load.
    package static func open<Opened>(model: String, policy: RuntimePolicy, pinned: Bool = configurationPinned,
                                     _ load: (ComputeUnits) throws -> Opened) throws -> Opened {
        let fallback = defaultUnits(of: policy) ?? .all
        guard !pinned, let preference = policy.preferences.first(where: { $0.deviceClass == appleClass }) else {
            return try load(fallback)
        }
        var defaultError: Error?
        for entry in preference.entries {
            guard let name = entry.backend.options[RuntimeBackend.computeUnitsOption],
                  let units = ComputeUnits(optionName: name) else { continue }
            do { return try load(units) }
            catch {
                if units == fallback { defaultError = error }
                Log.info("\(model) couldn't open on \(name)", source: "coreml")
            }
        }
        if let defaultError { throw defaultError }
        return try load(fallback)
    }
}
#endif
