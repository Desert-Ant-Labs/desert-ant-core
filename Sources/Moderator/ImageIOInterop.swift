#if canImport(CoreGraphics) && canImport(ImageIO)
import CoreGraphics
import Foundation
import ImageIO
import PlatformSupport

// Apple-only ergonomics: analyze a `CGImage`, an image file, or encoded image
// data directly. Every path ends in `ImagePixels`, so the crops and scores are
// the ones every other platform computes.

public extension ImagePixels {
    /// The image's pixels as sRGB RGBA8, reduced to 2^25 pixels (keeping its aspect) when larger. Alpha is
    /// ignored: color is read straight, as stored, as the models were trained.
    init(_ image: CGImage) throws {
        guard let decoded = ImageDecoding.rgba(image) else { throw ModeratorError.invalidImage }
        try self.init(width: decoded.width, height: decoded.height, rgba: decoded.bytes)
    }

    /// Decode an image file (JPEG, PNG, HEIC, ...), upright per its EXIF orientation, reduced to 2^25 pixels when larger.
    init(contentsOf url: URL) throws {
        // Read, not mapped: a mapped file that shrinks while it is read faults the process.
        guard let data = try? Data(contentsOf: url) else { throw ModeratorError.invalidImage }
        try self.init(data: data)
    }

    /// Decode encoded image data (JPEG, PNG, HEIC, ...), upright per its EXIF orientation, reduced to 2^25 pixels when larger.
    init(data: Data) throws {
        guard let decoded = ImageDecoding.decode(data) else { throw ModeratorError.invalidImage }
        self = try ImagePixels(width: decoded.width, height: decoded.height, rgba: decoded.bytes).oriented(exif: decoded.orientation)
    }
}

#if canImport(UIKit)
import UIKit

public extension ImagePixels {
    /// A `UIImage`'s pixels at full resolution up to 2^25 pixels, upright per `imageOrientation`.
    init(_ image: UIImage) throws {
        if image.imageOrientation == .up, let cgImage = image.cgImage {
            try self.init(cgImage)
            return
        }
        // Renders at the image's own scale, so @2x/@3x and oriented images keep
        // every pixel; also covers CIImage-backed images, which have no cgImage.
        let format = UIGraphicsImageRendererFormat.default()
        // Rendered no larger than the decode limit: the renderer allocates its whole canvas.
        let points = Double(image.size.width) * Double(image.size.height)
        let fit = points > 0 ? (Double(ImageDecoding.maxPixels) / points).squareRoot() : image.scale
        format.scale = min(image.scale, fit)
        format.preferredRange = .standard  // 8-bit sRGB, not the device's extended range
        let rendered = UIGraphicsImageRenderer(size: image.size, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: image.size))
        }
        guard let cgImage = rendered.cgImage else { throw ModeratorError.invalidImage }
        try self.init(cgImage)
    }
}

public extension Moderator {
    /// Score a `UIImage` (orientation applied, full resolution up to 2^25 pixels).
    func analyze(_ image: UIImage, options: Options = .init()) async throws -> Moderation {
        try await analyze(ImagePixels(image), options: options)
    }
}
#elseif canImport(AppKit)
import AppKit

public extension ImagePixels {
    /// An `NSImage`'s pixels from its largest bitmap representation.
    init(_ image: NSImage) throws {
        // A rect in points would pick a low-resolution representation on Retina
        // images, so ask for the largest representation's pixel size.
        let best = image.representations.max { $0.pixelsWide * $0.pixelsHigh < $1.pixelsWide * $1.pixelsHigh }
        var rect = CGRect(origin: .zero, size: image.size)
        if let best, best.pixelsWide > 0, best.pixelsHigh > 0 {
            // No larger than the decode limit, so AppKit never renders the whole of a huge representation.
            let fit = ImageDecoding.boundedSize(width: best.pixelsWide, height: best.pixelsHigh)
            rect.size = CGSize(width: fit.width, height: fit.height)
        }
        guard let cgImage = image.cgImage(forProposedRect: &rect, context: nil, hints: nil) else {
            throw ModeratorError.invalidImage
        }
        try self.init(cgImage)
    }
}

public extension Moderator {
    /// Score an `NSImage` (its largest bitmap representation).
    func analyze(_ image: NSImage, options: Options = .init()) async throws -> Moderation {
        try await analyze(ImagePixels(image), options: options)
    }
}
#endif

public extension Moderator {
    /// Score a `CGImage`.
    func analyze(_ image: CGImage, options: Options = .init()) async throws -> Moderation {
        try await analyze(ImagePixels(image), options: options)
    }

    /// Score an image file (any format ImageIO reads; EXIF orientation applied).
    func analyze(contentsOf url: URL, options: Options = .init()) async throws -> Moderation {
        try await analyze(ImagePixels(contentsOf: url), options: options)
    }

    /// Score encoded image data (any format ImageIO reads; EXIF orientation applied).
    func analyze(data: Data, options: Options = .init()) async throws -> Moderation {
        try await analyze(ImagePixels(data: data), options: options)
    }
}
#endif
