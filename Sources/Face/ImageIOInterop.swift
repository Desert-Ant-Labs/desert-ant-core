#if canImport(CoreGraphics) && canImport(ImageIO)
import CoreGraphics
import Foundation
import ImageIO
import PlatformSupport

public extension ImagePixels {
    /// The image's pixels as sRGB RGBA8, reduced to 2^25 pixels (keeping its aspect) when larger. Alpha is
    /// ignored: color is read straight, as stored, as the models were trained.
    init(_ image: CGImage) throws {
        guard let decoded = ImageDecoding.rgba(image) else { throw FaceError.invalidImage }
        try self.init(width: decoded.width, height: decoded.height, rgba: decoded.bytes)
    }

    /// Decode an image file (JPEG, PNG, HEIC, ...), upright per its EXIF orientation, reduced to 2^25 pixels when larger.
    init(contentsOf url: URL) throws {
        // Read, not mapped: a mapped file that shrinks while it is read faults the process.
        guard let data = try? Data(contentsOf: url) else { throw FaceError.invalidImage }
        try self.init(data: data)
    }

    /// Decode encoded image data (JPEG, PNG, HEIC, ...), upright per its EXIF orientation, reduced to 2^25 pixels when larger.
    init(data: Data) throws {
        guard let decoded = ImageDecoding.decode(data) else { throw FaceError.invalidImage }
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
        let format = UIGraphicsImageRendererFormat.default()
        // Rendered no larger than the decode limit: the renderer allocates its whole canvas.
        let points = Double(image.size.width) * Double(image.size.height)
        let fit = points > 0 ? (Double(ImageDecoding.maxPixels) / points).squareRoot() : image.scale
        format.scale = min(image.scale, fit)
        format.preferredRange = .standard
        let rendered = UIGraphicsImageRenderer(size: image.size, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: image.size))
        }
        guard let cgImage = rendered.cgImage else { throw FaceError.invalidImage }
        try self.init(cgImage)
    }
}

#elseif canImport(AppKit)
import AppKit

public extension ImagePixels {
    /// An `NSImage`'s pixels from its largest bitmap representation.
    init(_ image: NSImage) throws {
        let best = image.representations.max { $0.pixelsWide * $0.pixelsHigh < $1.pixelsWide * $1.pixelsHigh }
        var rect = CGRect(origin: .zero, size: image.size)
        if let best, best.pixelsWide > 0, best.pixelsHigh > 0 {
            // No larger than the decode limit, so AppKit never renders the whole of a huge representation.
            let fit = ImageDecoding.boundedSize(width: best.pixelsWide, height: best.pixelsHigh)
            rect.size = CGSize(width: fit.width, height: fit.height)
        }
        guard let cgImage = image.cgImage(forProposedRect: &rect, context: nil, hints: nil) else {
            throw FaceError.invalidImage
        }
        try self.init(cgImage)
    }
}

#endif

#endif
