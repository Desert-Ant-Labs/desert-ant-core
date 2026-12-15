// What the Android and WebAssembly cores hand their hosts: a model by handle and a detection as JSON.

import Foundation
import Testing
@testable import TongueCore

@Suite struct TongueBindingsTests {
    private static let metadata = #"{"labels":["en","fr"],"num_buckets":1,"dim":1,"ngram_orders":[1],"embed_scale":1,"latin_labels":["en","fr"]}"#

    private func json(_ text: String) throws -> [String: Any] {
        try #require(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
    }

    @Test func aDetectionCrossesAsJSONWithEveryField() throws {
        let handle = try TongueBindings.create(metadataJSON: Self.metadata, weightBytes: [UInt8](repeating: 0, count: 17))
        defer { TongueBindings.destroy(handle: handle) }
        let text = try #require(TongueBindings.detect(handle: handle, text: "This input is long enough", topK: 1, deviceId: nil))
        let detection = try json(text)
        #expect(detection["normalized"] as? String == "this input is long enough")
        #expect(detection["reliability"] as? String == "tentative")
        #expect(detection["isTooCloseToCall"] as? Bool == true)
        let candidates = try #require(detection["candidates"] as? [[String: Any]])
        #expect(candidates.count == 1)
        #expect(candidates[0]["probability"] as? Double == 0.5)
        let route = try #require(detection["route"] as? [String: Any])
        #expect(route["verdict"] as? String == "ambiguous")
        #expect(route["script"] as? String == "Latin")
    }

    @Test func emptyTextHasNoCandidates() throws {
        let handle = try TongueBindings.create(metadataJSON: Self.metadata, weightBytes: [UInt8](repeating: 0, count: 17))
        defer { TongueBindings.destroy(handle: handle) }
        let detection = try json(try #require(TongueBindings.detect(handle: handle, text: "   ", topK: 3, deviceId: nil)))
        #expect(detection["reliability"] as? String == "empty")
        #expect((detection["candidates"] as? [Any])?.isEmpty == true)
    }

    @Test func bytesThatAreNotAModelThrowAndAReleasedHandleDetectsNothing() throws {
        #expect(throws: TongueError.self) { try TongueBindings.create(metadataJSON: "{", weightBytes: []) }
        let handle = try TongueBindings.create(metadataJSON: Self.metadata, weightBytes: [UInt8](repeating: 0, count: 17))
        TongueBindings.destroy(handle: handle)
        #expect(TongueBindings.detect(handle: handle, text: "hello", topK: 3, deviceId: nil) == nil)
    }

    // A host language passes the app's number through. A negative one must not stop the process.
    @Test func aNegativeTopKHasNoCandidates() throws {
        let handle = try TongueBindings.create(metadataJSON: Self.metadata, weightBytes: [UInt8](repeating: 0, count: 17))
        defer { TongueBindings.destroy(handle: handle) }
        for topK in [-1, Int.min] {
            let detection = try json(try #require(TongueBindings.detect(handle: handle, text: "This input is long enough", topK: topK, deviceId: nil)))
            #expect((detection["candidates"] as? [Any])?.isEmpty == true)
            #expect(detection["normalized"] as? String == "this input is long enough")
        }
    }
}
