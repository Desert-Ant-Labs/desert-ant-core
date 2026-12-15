#if canImport(ImageIO)
import Foundation
import Testing
import DesertAnt
import TestSupport
@testable import Moderator

/// The public decoders read pixels by the SDK-wide rules (ImageDecoding): alpha ignored with color as stored, and
/// an image over 2^25 pixels reduced while it decodes.
struct DecodeLimitsTests {
    /// The same bytes Pillow gives the models, and the Kotlin SDK reads from the same files.
    @Test func filesWithAlphaReadAsPillowReadsThem() throws {
        let fixtures = try ImageFixtures.alpha()
        for fixture in fixtures.images {
            for image in [try ImagePixels(contentsOf: fixture.url), try ImagePixels(data: Data(contentsOf: fixture.url))] {
                #expect(image.width == fixtures.width && image.height == fixtures.height)
                let rgb = stride(from: 0, to: image.bytes.count, by: image.channels).flatMap { image.bytes[$0..<($0 + 3)] }
                #expect(rgb == fixture.rgb, "\(fixture.url.lastPathComponent)")
            }
        }
    }

    @Test func aFileOverTheLimitDecodesReduced() throws {
        let image = try ImagePixels(data: ImageFixtures.blackPNG(width: 9000, height: 4000))
        #expect(image.width * image.height <= 1 << 25 && image.width * image.height > (1 << 25) * 99 / 100)
        #expect(abs(Double(image.width) / Double(image.height) - 2.25) < 0.01)
    }
}
#endif
