// How every image SDK turns an encoded or platform image into pixels, so a photo reaches each model as the same bytes
// on every platform. Two rules, documented in the model pages and matched by the Kotlin SDKs (ai.desertant.core.Pixels):
//
// - Alpha is ignored: color is read as stored, straight (not premultiplied), which is what Pillow's convert("RGB")
//   gives the training and evaluation pipelines. A premultiplied source is unpremultiplied first; where alpha is 0 its
//   color is gone and reads black.
// - An image of more than `maxPixels` pixels is reduced to fit while it decodes, keeping its aspect ratio, so a
//   40000 x 40000 PNG costs its reduced size in memory, never its full one. The models letterbox to 384 or 768.

package enum ImageDecoding {
    /// The most pixels an SDK decodes an image to: 2^25, above the 24MP of a phone's default photo, so those decode
    /// at full size, and a 48MP photo is reduced by about 0.83 on each side.
    package static let maxPixels = 1 << 25

    /// The size an image of `width` x `height` decodes to: itself when it fits in `limit` pixels, otherwise the
    /// largest size of the same aspect that does, at least 1 x 1. Each side is floored, so the product never exceeds
    /// `limit`. Sides that are not positive come back as they are, for the caller to refuse.
    package static func boundedSize(width: Int, height: Int, limit: Int = maxPixels) -> (width: Int, height: Int) {
        guard width > 0, height > 0 else { return (width, height) }
        let (area, overflow) = width.multipliedReportingOverflow(by: height)
        guard overflow || area > limit else { return (width, height) }
        let scale = (Double(limit) / (Double(width) * Double(height))).squareRoot()
        // A side the scale takes below 1 stays 1, and the other side gets what that leaves.
        var w = max(1, Int(Double(width) * scale))
        let h = max(1, min(Int(Double(height) * scale), limit / w))
        w = min(w, limit / h)
        return (w, h)
    }
}

#if canImport(CoreGraphics) && canImport(ImageIO)
import CoreGraphics
import Foundation
import ImageIO

package extension ImageDecoding {
    /// Encoded image data as sRGB RGBA8, color straight and alpha 255, reduced to `limit` pixels when larger, and its
    /// EXIF orientation (1 when it has none). A PNG with alpha is read here (PNGDecoding), since iOS's ImageIO
    /// premultiplies it; everything else through ImageIO. Nil when neither can read it.
    static func decode(_ data: Data, limit: Int = maxPixels) -> (width: Int, height: Int, bytes: [UInt8], orientation: Int)? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        #if canImport(Compression)
        if let png = PNGDecoding.straightRGBA(data, limit: limit) {
            let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
            return (png.width, png.height, png.bytes, (props?[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1)
        }
        #endif
        guard let decoded = image(source, limit: limit), let rgba = rgba(decoded.image, limit: limit) else { return nil }
        return (rgba.width, rgba.height, rgba.bytes, decoded.orientation)
    }

    /// The first image of `source`, reduced while it decodes when it is larger than `maxPixels`, and its EXIF
    /// orientation (1 when it has none). Nil when ImageIO cannot read it.
    static func image(_ source: CGImageSource, limit: Int = maxPixels) -> (image: CGImage, orientation: Int)? {
        guard let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any] else { return nil }
        let orientation = (props[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1
        let width = (props[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue ?? 0
        let height = (props[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue ?? 0
        let fit = boundedSize(width: width, height: height, limit: limit)
        if width > 0, height > 0, (fit.width, fit.height) != (width, height) {
            // A thumbnail decodes in strips into the reduced size: the full image is never held. ImageIO picks the
            // short side from the long one, so shrink the long side until its pick fits too.
            let long = max(width, height), short = min(width, height)
            var side = max(fit.width, fit.height)
            while side > 1, side * max(1, Int((Double(short) * Double(side) / Double(long)).rounded(.up))) > limit { side -= 1 }
            let options = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                           kCGImageSourceThumbnailMaxPixelSize: side,
                           kCGImageSourceCreateThumbnailWithTransform: false,
                           kCGImageSourceShouldCacheImmediately: true] as CFDictionary
            return CGImageSourceCreateThumbnailAtIndex(source, 0, options).map { ($0, orientation) }
        }
        let options = [kCGImageSourceShouldCacheImmediately: true] as CFDictionary
        return CGImageSourceCreateImageAtIndex(source, 0, options).map { ($0, orientation) }
    }

    /// `image` as sRGB RGBA8 at `boundedSize`, its color straight and every alpha byte 255. Nil when it cannot be
    /// drawn.
    static func rgba(_ image: CGImage, limit: Int = maxPixels) -> (width: Int, height: Int, bytes: [UInt8])? {
        let (width, height) = boundedSize(width: image.width, height: image.height, limit: limit)
        guard width > 0, height > 0, let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        // Straight alpha: the same pixels with the alpha channel marked as padding draw their stored color unchanged.
        // Premultiplied alpha (or a layout with no padding form): draw premultiplied, then divide the alpha out.
        let opaque = ignoringAlpha(image)
        let premultiplied = opaque == nil && image.alphaInfo != .none && image.alphaInfo != .noneSkipLast
            && image.alphaInfo != .noneSkipFirst
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        let drawn = bytes.withUnsafeMutableBytes { raw -> Bool in
            let info = premultiplied ? CGImageAlphaInfo.premultipliedLast : .noneSkipLast
            guard let context = CGContext(data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: width * 4, space: space, bitmapInfo: info.rawValue) else { return false }
            if (width, height) != (image.width, image.height) { context.interpolationQuality = .high }
            context.draw(opaque ?? image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { return nil }
        for i in stride(from: 0, to: bytes.count, by: 4) {
            if premultiplied { unpremultiply(&bytes, at: i) }
            bytes[i + 3] = 255
        }
        return (width, height, bytes)
    }

    /// Divide alpha out of the premultiplied pixel at `i`, rounding to nearest.
    @inline(__always)
    private static func unpremultiply(_ bytes: inout [UInt8], at i: Int) {
        let a = Int(bytes[i + 3])
        guard a != 255 else { return }
        for c in i..<(i + 3) { bytes[c] = a == 0 ? 0 : UInt8(min(255, (Int(bytes[c]) * 255 + a / 2) / a)) }
    }

    /// `image` with its straight alpha channel marked as padding, so drawing it reads the stored color; nil when its
    /// alpha is premultiplied or absent, or CoreGraphics has no padding form of its layout.
    private static func ignoringAlpha(_ image: CGImage) -> CGImage? {
        let skip: CGImageAlphaInfo
        switch image.alphaInfo {
        case .last: skip = .noneSkipLast
        case .first: skip = .noneSkipFirst
        default: return nil
        }
        guard let space = image.colorSpace, let provider = image.dataProvider else { return nil }
        let info = (image.bitmapInfo.rawValue & ~CGBitmapInfo.alphaInfoMask.rawValue) | skip.rawValue
        return CGImage(width: image.width, height: image.height, bitsPerComponent: image.bitsPerComponent,
                       bitsPerPixel: image.bitsPerPixel, bytesPerRow: image.bytesPerRow, space: space,
                       bitmapInfo: CGBitmapInfo(rawValue: info), provider: provider, decode: image.decode,
                       shouldInterpolate: false, intent: image.renderingIntent)
    }
}
#endif
