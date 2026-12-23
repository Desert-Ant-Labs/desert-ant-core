import DesertAnt
@testable import Redact
import Testing

struct BindingOptionsTests {
    @Test func absentPayloadUsesDefaults() throws {
        let options = try #require(decodeRedactOptions(FFIReader([])))
        #expect(options.minimumConfidence == 0.6)
        #expect(options.labels == nil)
    }

    @Test func zeroLabelCountDisablesAllLabels() throws {
        // Kotlin writes an f64 followed by a big-endian u32 count.
        let bytes: [UInt8] = [0x3f, 0xe0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        let options = try #require(decodeRedactOptions(FFIReader(bytes)))
        #expect(options.minimumConfidence == 0.5)
        #expect(options.labels == [])
    }

    @Test func explicitLabelsKeepOnlyRecognizedNames() throws {
        var payload = FFIWriter()
        payload.f64(0.75)
        payload.u32(3)
        payload.string("EMAIL")
        payload.string("ORG")
        payload.string("UNKNOWN")
        let options = try #require(decodeRedactOptions(FFIReader(payload.bytes)))
        #expect(options.minimumConfidence == 0.75)
        #expect(options.labels == [.email, .org])
    }

    @Test func missingLabelCountRejectsPayload() {
        var payload = FFIWriter()
        payload.f64(0.5)
        #expect(decodeRedactOptions(FFIReader(payload.bytes)) == nil)
    }
}
