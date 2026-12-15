// Checks a model's Core ML golden vectors against its prepared files on each compute unit this machine runs.
#if canImport(CoreML)
import AntCompile
import CoreML
import Foundation
import Testing
import DesertAnt

public struct CoreMLReference: Sendable {
    public let source: String?
    public let vector: CoreMLGolden

    public init(source: String?, vector: CoreMLGolden) {
        self.source = source
        self.vector = vector
    }

    /// Generated programs vary by device. Match the source weights when the compiler recorded them.
    public func applies(to url: URL, model: MLModel) -> Bool {
        let metadata = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
        if let hash = metadata?[AntCompiler.sourceKey] {
            return metadata?[AntCompiler.versionKey] == AntCompiler.version && hash == source
        }
        return vector.applies(to: url)
    }
}

/// The compute units to check: the one DAL_COREML_COMPUTE_UNITS pins, or every unit Core ML offers here.
public var coreMLUnitsUnderTest: [MLComputeUnits] {
    switch environmentVariable("DAL_COREML_COMPUTE_UNITS") {
    case "cpu", "cpuOnly": [.cpuOnly]
    case "cpuAndGPU": [.cpuAndGPU]
    case "cpuAndNeuralEngine": [.cpuAndNeuralEngine]
    case "all": [.all]
    default: hasNeuralEngine ? [.cpuOnly, .cpuAndGPU, .cpuAndNeuralEngine, .all] : [.cpuOnly, .cpuAndGPU, .all]
    }
}

/// Every golden vector of a model, on every unit under test: each output finite, and its labels or cosine within the
/// golden's bounds.
/// Returns how many graphs it checked, so a test can require that the reference matched the source weights.
@discardableResult
public func checkCoreMLGoldens(_ references: [CoreMLReference], in files: StoredModel,
                               sourceLocation: SourceLocation = #_sourceLocation) throws -> Int {
    var checked = 0
    for reference in references {
        let golden = reference.vector
        let url = URL(fileURLWithPath: files.path(golden.file))
        for units in coreMLUnitsUnderTest {
            let configuration = MLModelConfiguration()
            configuration.computeUnits = units
            if let function = golden.function {
                guard #available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *) else { continue }
                configuration.functionName = function
            }
            let compiled = url.pathExtension == "mlmodel" ? try MLModel.compileModel(at: url) : url
            let model = try MLModel(contentsOf: compiled, configuration: configuration)
            try #require(reference.applies(to: url, model: model), "No matching reference for \(golden.file)", sourceLocation: sourceLocation)
            let verdict = try golden.check(model)
            #expect(verdict == .match, "\(golden.file) on compute units \(units.rawValue): \(verdict)", sourceLocation: sourceLocation)
        }
        checked += 1
    }
    return checked
}
#endif
