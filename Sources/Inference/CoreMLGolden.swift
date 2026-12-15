
/// A synthetic input for checking a Core ML graph against a reference output.
/// The input is regenerated from the seed and fill rules. Each value is exact in float16.
public struct CoreMLGolden: Sendable {
    /// How one input is filled.
    public enum Fill: Sendable, Equatable {
        /// `scale * m / 1024` with m seeded in [-1024, 1024). Keep `scale` a power of two so every value is exact in
        /// float16.
        case grid(Float)
        /// Seeded integers in [lo, hi).
        case ints(Int32, Int32)
        /// The same value everywhere.
        case constant(Float)
        /// 0, 1, 2, ... along the last axis.
        case positions
    }

    /// What a check found.
    public enum Verdict: Sendable, Equatable {
        case match
        /// Finite output with the same labels but a direction off the reference: a sample cosine under the floor. The
        /// references come from one Mac, so this alone never moves a model off its usual compute units: on them it is
        /// only logged. On a later entry such as the CPU alone, reached only when the usual units didn't open or gave
        /// broken or wrong output, it passes and is logged: drifted beats broken.
        case drifted(String)
        /// Finite output with a different task-level result: labels that disagree.
        case wrong(String)
        /// An output missing, empty or not finite.
        case broken(String)

        /// The worse of two verdicts: broken over wrong over drifted over match.
        func worse(_ other: Verdict) -> Verdict {
            switch (self, other) {
            case (.broken, _): return self
            case (_, .broken): return other
            case (.wrong, _): return self
            case (_, .wrong): return other
            case (.drifted, _): return self
            default: return other
            }
        }
    }

    /// One output of the reference run.
    public struct Reference: Sendable, Equatable {
        public var count: Int
        /// The L2 norm of the whole output, for the record.

        public var norm: Double
        /// The values at `count * k / sample.count`.
        public var sample: [Float]

        public init(count: Int, norm: Double, sample: [Float]) { self.count = count; self.norm = norm; self.sample = sample }
    }

    /// The labels an output picks along one axis (its argmax) at the positions where the reference's winner led the
    /// runner-up clearly: a near tie flips between compute units and says nothing about the model.
    public struct Tokens: Sendable, Equatable {
        public var axis: Int
        /// Indices into the argmax of the whole output.
        public var positions: [Int]
        public var values: [Int32]
        /// The lowest fraction of those positions that must agree.
        public var agreement: Double

        public init(axis: Int, positions: [Int], values: [Int32], agreement: Double = 0.9) {
            self.axis = axis; self.positions = positions; self.values = values; self.agreement = agreement
        }
    }

    /// The generated Core ML program or the SoundAnalysis classifier, relative to the prepared folder.
    public var file: String
    /// The function of a multifunction package, or nil for its default.
    public var function: String?
    /// The fingerprint for a standalone classifier or a program supplied by the app.
    public var fingerprint: UInt64?
    public var seed: UInt64
    public var inputs: [String: Fill]
    public var outputs: [String: Reference]
    /// Outputs whose labels decide the check. The others, when they hold at least `minimumSample` values, are checked
    /// by cosine.
    public var tokens: [String: Tokens]
    /// The lowest sample cosine an output without labels may give. Broken or unrelated output gives near 0. A cosine
    /// under the floor gives `drifted`, which never moves a model off its usual compute units, so a CPU path near the
    /// floor can't slow a model down.
    public var cosine: Double

    /// Outputs smaller than this, such as a single score, are checked for finite values only.
    public static let minimumSample = 4

    public init(file: String, function: String? = nil, fingerprint: UInt64? = nil, seed: UInt64, inputs: [String: Fill],
                outputs: [String: Reference], tokens: [String: Tokens] = [:], cosine: Double = 0.8) {
        self.file = file; self.function = function; self.fingerprint = fingerprint; self.seed = seed; self.inputs = inputs
        self.outputs = outputs; self.tokens = tokens; self.cosine = cosine
    }

    /// Thrown by a check when the run itself fails, as distinct from a run whose output is broken or wrong.
    public struct RunFailed: Error, CustomStringConvertible {
        public var description: String
    }

    /// Values in the reference sample.
    public static let sampleCount = 128

    /// The root mean square below which an output is all but zero: rounding alone sets its direction and its winners,
    /// so a check reads only that it is finite.
    public static let silentRMS = 1e-4

    static func isSilent(norm: Double, count: Int) -> Bool { count == 0 || norm / Double(count).squareRoot() < silentRMS }

    /// The reference for `values`, as the script that writes golden files records it.
    public static func reference(_ values: [Float]) -> Reference {
        let n = values.count
        let k = min(sampleCount, n)
        return Reference(count: n, norm: norm(values), sample: (0..<k).map { values[$0 * n / k] })
    }

    /// The labels of `values` along `axis` at the positions whose winner leads the runner-up by at least `margin` of
    /// the output's whole range, as the script that writes golden files records them.
    public static func confidentTokens(_ values: [Float], shape: [Int], axis: Int, margin: Float = 0.1,
                                       agreement: Double = 0.9) -> Tokens {
        let (labels, gaps) = argmaxWithGap(values, shape: shape, axis: axis)
        if isSilent(norm: norm(values), count: values.count) { return Tokens(axis: axis, positions: [], values: [], agreement: agreement) }
        let range = (values.max() ?? 0) - (values.min() ?? 0)
        let positions = gaps.indices.filter { gaps[$0] >= margin * range }
        return Tokens(axis: axis, positions: positions, values: positions.map { labels[$0] }, agreement: agreement)
    }

    /// How one output compares with its reference and labels.
    public static func verdict(_ values: [Float], shape: [Int], reference: Reference?, tokens: Tokens?, cosine floor: Double) -> Verdict {
        if values.isEmpty { return .broken("empty") }
        if let bad = values.firstIndex(where: { !$0.isFinite }) {
            let count = values.lazy.filter { !$0.isFinite }.count
            return .broken("\(count) of \(values.count) values are not finite, the first at \(bad)")
        }
        if let reference, values.count != reference.count {
            return .broken("\(values.count) values, the reference has \(reference.count)")
        }
        if let tokens, !tokens.positions.isEmpty {
            let labels = argmaxWithGap(values, shape: shape, axis: tokens.axis).labels
            guard tokens.positions.allSatisfy({ $0 < labels.count }) else { return .broken("\(labels.count) labels") }
            let agree = zip(tokens.positions, tokens.values).filter { labels[$0] == $1 }.count
            return Double(agree) >= tokens.agreement * Double(tokens.positions.count)
                ? .match : .wrong("\(agree) of \(tokens.positions.count) labels agree")
        }
        guard let reference, reference.count >= minimumSample, !isSilent(norm: reference.norm, count: reference.count)
        else { return .match }
        let c = sampleCosine(values, reference)
        return c >= floor ? .match : .drifted("cosine \(c), the floor is \(floor)")
    }

    /// The cosine between `values` at the reference's sample positions and the reference sample.
    public static func sampleCosine(_ values: [Float], _ reference: Reference) -> Double {
        let k = reference.sample.count
        guard k > 0, values.count == reference.count else { return 0 }
        var dot = 0.0, a = 0.0, b = 0.0
        for (j, y) in reference.sample.enumerated() {
            let x = Double(values[j * values.count / k]), y = Double(y)
            dot += x * y; a += x * x; b += y * y
        }
        if a == 0 && b == 0 { return 1 }
        return a > 0 && b > 0 ? dot / (a.squareRoot() * b.squareRoot()) : 0
    }

    /// The index of the largest value along `axis` of a row-major tensor, for every position of the other axes.
    public static func argmax(_ values: [Float], shape: [Int], axis: Int) -> [Int32] {
        argmaxWithGap(values, shape: shape, axis: axis).labels
    }

    /// The argmax along `axis` and how far each winner leads its runner-up.
    static func argmaxWithGap(_ values: [Float], shape: [Int], axis: Int) -> (labels: [Int32], gaps: [Float]) {
        guard axis < shape.count, values.count == shape.reduce(1, *) else { return ([], []) }
        let n = shape[axis]
        let inner = shape[(axis + 1)...].reduce(1, *)
        let outer = shape[..<axis].reduce(1, *)
        var labels: [Int32] = [], gaps: [Float] = []
        labels.reserveCapacity(outer * inner); gaps.reserveCapacity(outer * inner)
        for o in 0..<outer {
            for i in 0..<inner {
                var best = 0
                var top = -Float.infinity, second = -Float.infinity
                for k in 0..<n {
                    let v = values[(o * n + k) * inner + i]
                    if v > top { second = top; top = v; best = k } else if v > second { second = v }
                }
                labels.append(Int32(best))
                gaps.append(n > 1 ? top - second : 0)
            }
        }
        return (labels, gaps)
    }

    static func norm(_ values: [Float]) -> Double { values.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot() }

    static func value(_ fill: Fill, _ i: Int, _ last: Int, _ rng: inout SplitMix64) -> Float {
        switch fill {
        case .grid(let scale): return scale * Float(Int(rng.next() % 2048) - 1024) / 1024
        case .ints(let lo, let hi): return Float(Int64(lo) + Int64(rng.next() % UInt64(max(1, Int64(hi) - Int64(lo)))))
        case .constant(let v): return v
        case .positions: return Float(i % last)
        }
    }

    static func fnv1a(_ s: String) -> UInt64 {
        var h: UInt64 = 0xcbf29ce484222325
        for b in s.utf8 { h = (h ^ UInt64(b)) &* 0x100000001b3 }
        return h
    }

    struct SplitMix64 {
        var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state &+= 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }
    }
}

#if canImport(CoreML)
import CoreML
import Foundation

public extension CoreMLGolden {
    /// FNV-1a over file paths and sizes identifies a local program without reading every weight.
    static func fingerprint(of url: URL) -> UInt64? {
        let root = url.standardizedFileURL.resolvingSymlinksInPath()
        // A model that ships uncompiled (Uhm's labeler) is one file.
        if let values = try? root.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]), values.isRegularFile == true {
            return fnv1a("\(root.lastPathComponent)=\(values.fileSize ?? 0)")
        }
        guard let walker = FileManager.default.enumerator(at: root, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey],
                                                              options: [.skipsHiddenFiles])
        else { return nil }
        var files: [(String, Int)] = []
        let prefix = root.path.count + 1
        for case let file as URL in walker {
            guard let values = try? file.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]), values.isRegularFile == true
            else { continue }
            let path = file.standardizedFileURL.resolvingSymlinksInPath().path
            files.append((String(path.dropFirst(min(prefix, path.count))), values.fileSize ?? 0))
        }
        guard !files.isEmpty else { return nil }
        return fnv1a(files.sorted { $0.0 < $1.0 }.map { "\($0.0)=\($0.1)" }.joined(separator: "\n"))
    }

    /// Whether this vector covers the program at `url`.
    func applies(to url: URL) -> Bool {
        guard let fingerprint else { return true }
        return Self.fingerprint(of: url) == fingerprint
    }

    /// Runs the golden input through `model` and judges every output. Throws ``RunFailed`` when the model can't run the
    /// input at all, which is neither broken nor wrong output.
    func check(_ model: MLModel) throws -> Verdict {
        let outputs = try runShaped(model)
        var verdict = Verdict.match
        for name in Set(self.outputs.keys).union(tokens.keys).sorted() {
            guard let (values, shape) = outputs[name] else { return .broken("\(file): no output \(name)") }
            switch Self.verdict(values, shape: shape, reference: self.outputs[name], tokens: tokens[name], cosine: cosine) {
            case .match: continue
            case .wrong(let why): verdict = verdict.worse(.wrong("\(file) \(name): \(why)"))
            case .drifted(let why): verdict = verdict.worse(.drifted("\(file) \(name): \(why)"))
            case .broken(let why): return .broken("\(file) \(name): \(why)")
            }
        }
        return verdict
    }

    /// The golden input's outputs, as row-major float32, by name.
    public func run(_ model: MLModel) throws -> [String: [Float]] { try runShaped(model).mapValues(\.0) }

    /// The same, with each output's shape.
    public func runShaped(_ model: MLModel) throws -> [String: ([Float], [Int])] {
        let provider: MLDictionaryFeatureProvider
        let prediction: MLFeatureProvider
        do {
            provider = try MLDictionaryFeatureProvider(dictionary: try arrays(for: model.modelDescription))
            prediction = try model.prediction(from: provider)
        } catch let error as RunFailed {
            throw error
        } catch {
            throw RunFailed(description: "\(file): \(error)")
        }
        var out: [String: ([Float], [Int])] = [:]
        for name in outputs.isEmpty ? prediction.featureNames : Set(outputs.keys).union(tokens.keys) {
            guard let value = prediction.featureValue(for: name) else { continue }
            if let array = value.multiArrayValue {
                out[name] = (MLShapedArray<Float>(converting: array).scalars, array.shape.map(\.intValue))
            } else if value.type == .dictionary {
                // A classifier's probabilities, by label: the values in label order.
                let pairs = value.dictionaryValue.map { (String(describing: $0.key), $0.value.floatValue) }.sorted { $0.0 < $1.0 }
                out[name] = (pairs.map(\.1), [pairs.count])
            }
        }
        return out
    }

    internal func arrays(for description: MLModelDescription) throws -> [String: MLFeatureValue] {
        var out: [String: MLFeatureValue] = [:]
        for (name, input) in description.inputDescriptionsByName {
            guard let constraint = input.multiArrayConstraint else {
                throw RunFailed(description: "\(file): input \(name) is not a multiarray")
            }
            guard let fill = inputs[name] else { throw RunFailed(description: "\(file): no fill for input \(name)") }
            let shape = constraint.shape.map(\.intValue)
            let count = shape.reduce(1, *)
            let isInt = constraint.dataType == .int32
            let array = try MLMultiArray(shape: constraint.shape, dataType: isInt ? .int32 : .float32)
            var rng = SplitMix64(seed: seed ^ Self.fnv1a(name))
            let last = max(1, shape.last ?? 1)
            if isInt {
                let p = array.dataPointer.bindMemory(to: Int32.self, capacity: count)
                for i in 0..<count { p[i] = Int32(Self.value(fill, i, last, &rng)) }
            } else {
                let p = array.dataPointer.bindMemory(to: Float.self, capacity: count)
                for i in 0..<count { p[i] = Self.value(fill, i, last, &rng) }
            }
            out[name] = MLFeatureValue(multiArray: array)
        }
        return out
    }

}
#endif
