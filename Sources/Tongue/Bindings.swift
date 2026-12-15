// What Tongue's compiled cores (`Web`, `Native`) call. A host language holds a
// model by its handle and reads a detection as JSON, so both hosts parse the
// same text and neither needs a binding for each field.

import JSON
#if !os(WASI)
import Dispatch
#endif

package enum TongueBindings {
    nonisolated(unsafe) private static var models: [Int: Tongue] = [:]
    nonisolated(unsafe) private static var lastHandle = 0

    /// Loads a model and asks for its license. Throws `TongueError` for bytes that are not a model.
    package static func create(metadataJSON: String, weightBytes: [UInt8]) throws -> Int {
        let model = try Tongue(metadataJSON: metadataJSON, weightBytes: weightBytes)
        return withLock {
            lastHandle += 1
            models[lastHandle] = model
            return lastHandle
        }
    }

    /// The detection as JSON, or `nil` for a handle that holds no model.
    package static func detect(handle: Int, text: String, topK: Int, deviceId: String?) -> String? {
        guard let model = withLock({ models[handle] }) else { return nil }
        let detection = InferenceContext.$deviceId.withValue(deviceId) { model.detect(text, topK: topK) }
        return try? JSONEncoder().encodeToString(Wire(detection))
    }

    package static func destroy(handle: Int) {
        withLock { models[handle] = nil }
    }

#if os(WASI)
    private static func withLock<T>(_ body: () -> T) -> T { body() }
#else
    private static let lock = DispatchSemaphore(value: 1)

    private static func withLock<T>(_ body: () -> T) -> T {
        lock.wait()
        defer { lock.signal() }
        return body()
    }
#endif
}

private struct Wire: Encodable {
    struct Candidate: Encodable {
        var language: String
        var probability: Double
    }

    struct Route: Encodable {
        var verdict: String
        var candidates: [String]
        var script: String?
    }

    var normalized: String
    var candidates: [Candidate]
    var reliability: String
    var route: Route
    var isTooCloseToCall: Bool

    init(_ detection: Detection) {
        normalized = detection.normalized
        candidates = detection.candidates.map { Candidate(language: $0.language, probability: $0.probability) }
        reliability = detection.reliability.rawValue
        route = Route(
            verdict: detection.route.verdict.rawValue, candidates: detection.route.candidates,
            script: detection.route.script?.rawValue)
        isTooCloseToCall = detection.isTooCloseToCall
    }
}
