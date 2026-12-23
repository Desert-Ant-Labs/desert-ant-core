#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
#if os(Android)
import FoundationEssentials
#else
import Foundation
#endif
#if canImport(ImageIO) && canImport(CoreGraphics)
import CoreGraphics
import ImageIO
import PlatformSupport
#endif

// MARK: - Multimodal input types

/// An RGB8 image passed to a vision-capable language model.
public struct LLMImage: Sendable, Equatable {
    public let width: Int
    public let height: Int
    /// Interleaved RGB8 bytes in row-major order (`width * height * 3` bytes, 0...255).
    public let rgb: Data

    public init(width: Int, height: Int, rgb: Data) throws {
        guard width > 0, height > 0 else {
            throw LLMError.invalidInput("image dimensions \(width)x\(height) must be positive")
        }
        let expected = width * height * 3
        guard rgb.count == expected else {
            throw LLMError.invalidInput("image RGB buffer has \(rgb.count) bytes, expected \(expected) for \(width)x\(height)")
        }
        self.width = width
        self.height = height
        self.rgb = rgb
    }

    /// Creates an RGB8 image from RGBA8 bytes by dropping the alpha channel.
    public init(width: Int, height: Int, rgba: Data) throws {
        guard width > 0, height > 0 else {
            throw LLMError.invalidInput("image dimensions \(width)x\(height) must be positive")
        }
        guard rgba.count == width * height * 4 else {
            throw LLMError.invalidInput("image RGBA buffer has \(rgba.count) bytes, expected \(width * height * 4)")
        }
        var out = Data(count: width * height * 3)
        rgba.withUnsafeBytes { (srcRaw: UnsafeRawBufferPointer) in
            out.withUnsafeMutableBytes { (dstRaw: UnsafeMutableRawBufferPointer) in
                let src = srcRaw.bindMemory(to: UInt8.self)
                let dst = dstRaw.bindMemory(to: UInt8.self)
                let pixels = width * height
                for i in 0..<pixels {
                    dst[i * 3 + 0] = src[i * 4 + 0]
                    dst[i * 3 + 1] = src[i * 4 + 1]
                    dst[i * 3 + 2] = src[i * 4 + 2]
                }
            }
        }
        self.width = width
        self.height = height
        self.rgb = out
    }

    #if canImport(ImageIO) && canImport(CoreGraphics)
    /// Decodes encoded image bytes (PNG, JPEG, WebP, HEIC) into upright sRGB RGB8 on Apple platforms.
    /// Delegates bounded decoding (2^25 pixel cap) and straight-alpha extraction to `PlatformSupport.ImageDecoding`,
    /// then applies EXIF orientation and strips the alpha channel.
    public init(encodedData data: Data) throws {
        guard let decoded = ImageDecoding.decode(data) else {
            throw LLMError.invalidInput("could not decode image data")
        }
        let w = decoded.width
        let h = decoded.height
        guard w > 0, h > 0 else {
            throw LLMError.invalidInput("decoded image has zero dimensions")
        }
        let orientation = decoded.orientation
        let swaps = (5...8).contains(orientation)
        let outW = swaps ? h : w
        let outH = swaps ? w : h
        var rgbData = Data(count: outW * outH * 3)
        decoded.bytes.withUnsafeBufferPointer { src in
            rgbData.withUnsafeMutableBytes { (dstRaw: UnsafeMutableRawBufferPointer) in
                let dst = dstRaw.bindMemory(to: UInt8.self)
                if !(2...8).contains(orientation) {
                    let pixels = w * h
                    for i in 0..<pixels {
                        dst[i * 3 + 0] = src[i * 4 + 0]
                        dst[i * 3 + 1] = src[i * 4 + 1]
                        dst[i * 3 + 2] = src[i * 4 + 2]
                    }
                } else {
                    for y in 0..<outH {
                        for x in 0..<outW {
                            let (sx, sy): (Int, Int)
                            switch orientation {
                            case 2: (sx, sy) = (w - 1 - x, y)
                            case 3: (sx, sy) = (w - 1 - x, h - 1 - y)
                            case 4: (sx, sy) = (x, h - 1 - y)
                            case 5: (sx, sy) = (y, x)
                            case 6: (sx, sy) = (y, h - 1 - x)
                            case 7: (sx, sy) = (w - 1 - y, h - 1 - x)
                            default: (sx, sy) = (w - 1 - y, x)
                            }
                            let s = (sy * w + sx) * 4
                            let d = (y * outW + x) * 3
                            dst[d + 0] = src[s + 0]
                            dst[d + 1] = src[s + 1]
                            dst[d + 2] = src[s + 2]
                        }
                    }
                }
            }
        }
        self.width = outW
        self.height = outH
        self.rgb = rgbData
    }
    #endif
}

/// One typed part of a multimodal chat message.
public enum LLMContentPart: Sendable, Equatable {
    case text(String)
    case image(LLMImage)
}

// MARK: - Image preprocessing (exact upstream resize, pad, normalize, patchify)

internal struct LLMPreprocessedImage: Sendable, Equatable {
    /// Flattened patch tensor `[patchCount * patchCols]` float32 ready for the vision encoder.
    let pixelValues: [Float]
    /// Patch grid `(t, h, w)` before spatial merging.
    let gridTHW: (t: Int, h: Int, w: Int)
    /// Number of merged visual soft tokens inserted into the LLM prompt.
    let softTokenCount: Int

    static func == (lhs: LLMPreprocessedImage, rhs: LLMPreprocessedImage) -> Bool {
        lhs.gridTHW.t == rhs.gridTHW.t && lhs.gridTHW.h == rhs.gridTHW.h && lhs.gridTHW.w == rhs.gridTHW.w
            && lhs.softTokenCount == rhs.softTokenCount && lhs.pixelValues == rhs.pixelValues
    }
}

/// Exact image preprocessing matching upstream Hugging Face processors for each supported LLM family.
internal enum LLMVisionPreprocessor {
    // MARK: Bicubic resize (PIL / torchvision compatible Catmull-Rom a = -0.5)

    @inline(__always)
    private static func cubicWeight(_ x: Double) -> Double {
        let a = -0.5
        let ax = abs(x)
        if ax < 1.0 {
            return ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
        } else if ax < 2.0 {
            return (((a * ax - 5.0 * a) * ax + 8.0 * a) * ax - 4.0 * a)
        }
        return 0.0
    }

    /// Resizes RGB8 `[srcH, srcW, 3]` to `[dstH, dstW, 3]` float32 in `0...255` using separable bicubic interpolation.
    public static func resizeBicubicRGB(_ image: LLMImage, dstHeight: Int, dstWidth: Int) -> [Float] {
        let srcH = image.height, srcW = image.width
        if srcH == dstHeight && srcW == dstWidth {
            var out = [Float](repeating: 0, count: srcH * srcW * 3)
            image.rgb.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                let p = raw.bindMemory(to: UInt8.self)
                for i in 0..<out.count { out[i] = Float(p[i]) }
            }
            return out
        }

        let scaleX = Double(srcW) / Double(dstWidth)
        let scaleY = Double(srcH) / Double(dstHeight)
        let supportX = max(2.0, 2.0 * scaleX)
        let supportY = max(2.0, 2.0 * scaleY)
        let invScaleX = scaleX > 1.0 ? 1.0 / scaleX : 1.0
        let invScaleY = scaleY > 1.0 ? 1.0 / scaleY : 1.0

        // Horizontal pass: [srcH, dstW, 3]
        var horiz = [Float](repeating: 0, count: srcH * dstWidth * 3)
        image.rgb.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let src = raw.bindMemory(to: UInt8.self)
            for dx in 0..<dstWidth {
                let center = (Double(dx) + 0.5) * scaleX - 0.5
                let left = max(0, Int((center - supportX).rounded(.down)))
                let right = min(srcW - 1, Int((center + supportX).rounded(.up)))
                var weights: [Double] = []
                weights.reserveCapacity(right - left + 1)
                var wSum = 0.0
                for sx in left...right {
                    let w = cubicWeight((Double(sx) - center) * invScaleX)
                    weights.append(w)
                    wSum += w
                }
                let invSum = wSum != 0 ? 1.0 / wSum : 1.0
                for sy in 0..<srcH {
                    var r = 0.0, g = 0.0, b = 0.0
                    let rowOff = sy * srcW * 3
                    for (k, sx) in (left...right).enumerated() {
                        let w = weights[k] * invSum
                        let off = rowOff + sx * 3
                        r += Double(src[off + 0]) * w
                        g += Double(src[off + 1]) * w
                        b += Double(src[off + 2]) * w
                    }
                    let dstOff = (sy * dstWidth + dx) * 3
                    horiz[dstOff + 0] = Float(r)
                    horiz[dstOff + 1] = Float(g)
                    horiz[dstOff + 2] = Float(b)
                }
            }
        }

        // Vertical pass: [dstH, dstW, 3] clamped to 0...255
        var out = [Float](repeating: 0, count: dstHeight * dstWidth * 3)
        for dy in 0..<dstHeight {
            let center = (Double(dy) + 0.5) * scaleY - 0.5
            let top = max(0, Int((center - supportY).rounded(.down)))
            let bottom = min(srcH - 1, Int((center + supportY).rounded(.up)))
            var weights: [Double] = []
            weights.reserveCapacity(bottom - top + 1)
            var wSum = 0.0
            for sy in top...bottom {
                let w = cubicWeight((Double(sy) - center) * invScaleY)
                weights.append(w)
                wSum += w
            }
            let invSum = wSum != 0 ? 1.0 / wSum : 1.0
            for dx in 0..<dstWidth {
                var r = 0.0, g = 0.0, b = 0.0
                for (k, sy) in (top...bottom).enumerated() {
                    let w = weights[k] * invSum
                    let off = (sy * dstWidth + dx) * 3
                    r += Double(horiz[off + 0]) * w
                    g += Double(horiz[off + 1]) * w
                    b += Double(horiz[off + 2]) * w
                }
                let dstOff = (dy * dstWidth + dx) * 3
                out[dstOff + 0] = min(255.0, max(0.0, Float(r)))
                out[dstOff + 1] = min(255.0, max(0.0, Float(g)))
                out[dstOff + 2] = min(255.0, max(0.0, Float(b)))
            }
        }
        return out
    }

    // MARK: Serving resolution budgets

    /// Default per-image pixel ceiling used by `LLMSession` for Qwen VL (`~1024x1024`, ~1,024 soft tokens at patch 16,
    /// merge 2) so 12MP phone photos and 4K screenshots fit 4K-8K laptop contexts without tripping GPU timeouts.
    public static let defaultQwenMaxPixels = 1_048_576
    /// Default per-image pixel ceiling used by `LLMSession` for Inkling 2 (`~1024x1024`, ~640-700 soft tokens at cell 40).
    public static let defaultInklingMaxPixels = 1_048_576
    /// Default long-edge cap used by `LLMSession` for Inkling 2 when `options.maxImagePixels` is nil.
    public static let defaultInklingMaxLongEdge = 1600

    /// Resolves the per-image pixel budget for a multimodal turn. An explicit `requested` value from
    /// `LLMOptions.maxImagePixels` is respected (clamped >= `minPixels`); when `requested` is nil, the budget is
    /// capped by both `defaultMaxPixels` and the share of `availableVisualTokens` available per image.
    public static func effectiveMaxPixels(
        requested: Int?,
        availableVisualTokens: Int,
        pixelsPerToken: Int,
        defaultMaxPixels: Int,
        minPixels: Int = 65_536
    ) -> Int {
        if let requested {
            return max(minPixels, requested)
        }
        let contextPixels = max(minPixels, availableVisualTokens * max(1, pixelsPerToken))
        return max(minPixels, min(defaultMaxPixels, contextPixels))
    }

    // MARK: Qwen4 / Qwen3.5 (`Qwen2VLImageProcessorFast`)

    /// Computes Qwen4 / Qwen3.5 smart-resized `(height, width)` divisible by `factor = patchSize * mergeSize` (32).
    public static func qwenSmartResize(
        height: Int,
        width: Int,
        factor: Int = 32,
        minPixels: Int = 65_536,
        maxPixels: Int = 16_777_216
    ) -> (height: Int, width: Int) {
        let f = Double(factor)
        // Python's round() uses round-half-to-even (e.g., 720 / 32 = 22.5 -> 22 -> 704).
        var hBar = max(factor, Int((Double(height) / f).rounded(.toNearestOrEven)) * factor)
        var wBar = max(factor, Int((Double(width) / f).rounded(.toNearestOrEven)) * factor)
        if hBar * wBar > maxPixels {
            let beta = (Double(height * width) / Double(maxPixels)).squareRoot()
            hBar = max(factor, Int((Double(height) / beta / f).rounded(.down)) * factor)
            wBar = max(factor, Int((Double(width) / beta / f).rounded(.down)) * factor)
        } else if hBar * wBar < minPixels {
            let beta = (Double(minPixels) / Double(height * width)).squareRoot()
            hBar = max(factor, Int((Double(height) * beta / f).rounded(.up)) * factor)
            wBar = max(factor, Int((Double(width) * beta / f).rounded(.up)) * factor)
        }
        return (hBar, wBar)
    }

    /// Preprocesses one image for Qwen4 35B-A3B or Qwen3.5 4B/9B (`patch=16, temporal=2, merge=2, mean=std=0.5`).
    public static func preprocessQwenVL(
        _ image: LLMImage,
        patchSize: Int = 16,
        temporalPatchSize: Int = 2,
        mergeSize: Int = 2,
        minPixels: Int = 65_536,
        maxPixels: Int = 16_777_216
    ) -> LLMPreprocessedImage {
        let factor = patchSize * mergeSize
        let (h, w) = qwenSmartResize(
            height: image.height, width: image.width,
            factor: factor, minPixels: minPixels, maxPixels: maxPixels
        )
        let resized = resizeBicubicRGB(image, dstHeight: h, dstWidth: w)
        let gridH = h / patchSize
        let gridW = w / patchSize
        let blocksH = gridH / mergeSize
        let blocksW = gridW / mergeSize
        let patchCols = 3 * temporalPatchSize * patchSize * patchSize
        let totalPatches = gridH * gridW
        var out = [Float](repeating: 0, count: totalPatches * patchCols)

        // Layout per patch (matches Qwen2VLImageProcessorFast / Conv3d [C, T, pH, pW]):
        // block-major over (bh, bw, dh, dw), inside each patch: c -> t -> py -> px.
        var patchIdx = 0
        for bh in 0..<blocksH {
            for bw in 0..<blocksW {
                for dh in 0..<mergeSize {
                    for dw in 0..<mergeSize {
                        let y0 = (bh * mergeSize + dh) * patchSize
                        let x0 = (bw * mergeSize + dw) * patchSize
                        let dstBase = patchIdx * patchCols
                        for c in 0..<3 {
                            for t in 0..<temporalPatchSize {
                                let ctOff = dstBase + (c * temporalPatchSize + t) * patchSize * patchSize
                                for py in 0..<patchSize {
                                    let rowOff = (y0 + py) * w
                                    for px in 0..<patchSize {
                                        let v = resized[(rowOff + x0 + px) * 3 + c] * (1.0 / 255.0)
                                        out[ctOff + py * patchSize + px] = (v - 0.5) / 0.5
                                    }
                                }
                            }
                        }
                        patchIdx += 1
                    }
                }
            }
        }
        return LLMPreprocessedImage(
            pixelValues: out,
            gridTHW: (t: 1, h: gridH, w: gridW),
            softTokenCount: blocksH * blocksW
        )
    }

    // MARK: Inkling 2 Mini (`Inkling2ImageProcessor`)

    /// Preprocesses one image for Inkling 2 Mini: pads right/bottom to a multiple of `patchSize * mergeSize` (40px),
    /// rescales by `1/255`, normalizes with mean=0.5, std=0.5, and extracts `[gh * gw, 3 * 20 * 20]` patches.
    public static func preprocessInkling2(
        _ image: LLMImage,
        patchSize: Int = 20,
        mergeSize: Int = 2,
        maxLongEdge: Int = 4096,
        maxPixels: Int? = nil
    ) -> LLMPreprocessedImage {
        let cell = patchSize * mergeSize
        var srcW = image.width
        var srcH = image.height
        var ratio = 1.0
        if max(srcW, srcH) > maxLongEdge {
            ratio = min(ratio, Double(maxLongEdge) / Double(max(srcW, srcH)))
        }
        if let maxPixels, maxPixels > 0, Double(srcW) * Double(srcH) * ratio * ratio > Double(maxPixels) {
            ratio = min(ratio, (Double(maxPixels) / (Double(srcW) * Double(srcH))).squareRoot())
        }
        if ratio < 1.0 {
            srcW = max(1, Int((Double(srcW) * ratio + 0.5).rounded(.down)))
            srcH = max(1, Int((Double(srcH) * ratio + 0.5).rounded(.down)))
        }
        if let maxPixels, maxPixels > 0 {
            let maxCells = max(1, maxPixels / (cell * cell))
            var cellsW = (srcW + cell - 1) / cell
            var cellsH = (srcH + cell - 1) / cell
            if cellsW * cellsH > maxCells {
                // Keep the padded cell grid within maxCells so right/bottom padding never overshoots context.
                let cellScale = (Double(maxCells) / Double(cellsW * cellsH)).squareRoot()
                cellsW = max(1, Int((Double(cellsW) * cellScale).rounded(.down)))
                cellsH = max(1, Int((Double(cellsH) * cellScale).rounded(.down)))
                while cellsW * cellsH > maxCells {
                    if cellsW >= cellsH && cellsW > 1 { cellsW -= 1 }
                    else if cellsH > 1 { cellsH -= 1 }
                    else { break }
                }
                srcW = min(srcW, cellsW * cell)
                srcH = min(srcH, cellsH * cell)
            }
        }
        let pixels: [Float]
        if srcW != image.width || srcH != image.height {
            pixels = resizeBicubicRGB(image, dstHeight: srcH, dstWidth: srcW)
        } else {
            var buf = [Float](repeating: 0, count: srcH * srcW * 3)
            image.rgb.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                let p = raw.bindMemory(to: UInt8.self)
                for i in 0..<buf.count { buf[i] = Float(p[i]) }
            }
            pixels = buf
        }

        let padH = ((srcH + cell - 1) / cell) * cell
        let padW = ((srcW + cell - 1) / cell) * cell
        let gh = padH / patchSize
        let gw = padW / patchSize
        let patchCols = patchSize * patchSize * 3
        // Inkling2ImageProcessor pads with -1.0 on the 0..255 scale before rescaling/normalizing.
        let padVal: Float = (-1.0 / 255.0 - 0.5) / 0.5
        var out = [Float](repeating: padVal, count: gh * gw * patchCols)

        // Row-major grid of (gh, gw) patches, channels-last [pH, pW, 3] matching Inkling2VisionEmbeddings.
        for pr in 0..<gh {
            for pc in 0..<gw {
                let dstBase = (pr * gw + pc) * patchCols
                for py in 0..<patchSize {
                    let y = pr * patchSize + py
                    if y >= srcH { continue }
                    for px in 0..<patchSize {
                        let x = pc * patchSize + px
                        if x >= srcW { continue }
                        let srcOff = (y * srcW + x) * 3
                        let dstOff = dstBase + (py * patchSize + px) * 3
                        for c in 0..<3 {
                            let v = pixels[srcOff + c] * (1.0 / 255.0)
                            out[dstOff + c] = (v - 0.5) / 0.5
                        }
                    }
                }
            }
        }
        return LLMPreprocessedImage(
            pixelValues: out,
            gridTHW: (t: 1, h: gh, w: gw),
            softTokenCount: (gh / mergeSize) * (gw / mergeSize)
        )
    }
}

// MARK: - Prompt token interleaving & Qwen M-RoPE position ID builder

internal struct LLMMultimodalPromptPlan: Sendable, Equatable {
    public let tokens: [Int]
    /// `(tokenOffset, tokenCount)` in `tokens` for each image/video span in prompt order.
    public let spans: [(offset: Int, count: Int)]
    /// Optional 3D M-RoPE position IDs `[3 * tokens.count]` (T, H, W planes) for Qwen4 / Qwen3.5.
    public let mropePositionIDs: [Int32]?
    /// Added to 1D decode positions after prefill (`max(mropePos) + 1 - tokens.count`).
    public let mropePositionDelta: Int

    public static func == (lhs: LLMMultimodalPromptPlan, rhs: LLMMultimodalPromptPlan) -> Bool {
        lhs.tokens == rhs.tokens
            && lhs.spans.count == rhs.spans.count
            && zip(lhs.spans, rhs.spans).allSatisfy { $0.offset == $1.offset && $0.count == $1.count }
            && lhs.mropePositionIDs == rhs.mropePositionIDs
            && lhs.mropePositionDelta == rhs.mropePositionDelta
    }
}

internal enum LLMMultimodalInterleaver {
    /// Expands each single placeholder token (`placeholderTokenID`) in `unexpandedTokens` into `imageTokenCounts[i]`
    /// repeated placeholder tokens, recording the exact span offsets. For Qwen4 / Qwen3.5 (`gridTHWs != nil`), also
    /// builds the exact 3D interleaved M-RoPE position IDs matching `Qwen3_5Model.get_rope_index`.
    public static func expandImagePlaceholders(
        unexpandedTokens: [Int],
        placeholderTokenID: Int,
        imageTokenCounts: [Int],
        qwenGridTHWs: [(t: Int, h: Int, w: Int)]? = nil,
        spatialMergeSize: Int = 2
    ) throws -> LLMMultimodalPromptPlan {
        var expanded: [Int] = []
        expanded.reserveCapacity(unexpandedTokens.count + imageTokenCounts.reduce(0, +))
        var spans: [(offset: Int, count: Int)] = []
        spans.reserveCapacity(imageTokenCounts.count)
        var imgIdx = 0

        for tok in unexpandedTokens {
            if tok == placeholderTokenID {
                guard imgIdx < imageTokenCounts.count else {
                    throw LLMError.invalidInput("prompt contains more image placeholders than provided images (\(imageTokenCounts.count))")
                }
                let n = imageTokenCounts[imgIdx]
                guard n > 0 else {
                    throw LLMError.invalidInput("image \(imgIdx) produced 0 soft tokens")
                }
                let off = expanded.count
                expanded.append(contentsOf: repeatElement(placeholderTokenID, count: n))
                spans.append((offset: off, count: n))
                imgIdx += 1
            } else {
                expanded.append(tok)
            }
        }
        guard imgIdx == imageTokenCounts.count else {
            throw LLMError.invalidInput("prompt contains \(imgIdx) image placeholders, but \(imageTokenCounts.count) images were provided")
        }

        guard let grids = qwenGridTHWs else {
            return LLMMultimodalPromptPlan(tokens: expanded, spans: spans, mropePositionIDs: nil, mropePositionDelta: 0)
        }
        guard grids.count == spans.count else {
            throw LLMError.invalidInput("qwenGridTHWs count \(grids.count) != image count \(spans.count)")
        }

        let totalLen = expanded.count
        var posT = [Int32](repeating: 0, count: totalLen)
        var posH = [Int32](repeating: 0, count: totalLen)
        var posW = [Int32](repeating: 0, count: totalLen)

        var tokCursor = 0
        var currentPos = 0
        for (si, sp) in spans.enumerated() {
            // Text run before this image
            while tokCursor < sp.offset {
                let p = Int32(currentPos)
                posT[tokCursor] = p
                posH[tokCursor] = p
                posW[tokCursor] = p
                tokCursor += 1
                currentPos += 1
            }
            // Image grid
            let g = grids[si]
            let lh = g.h / spatialMergeSize
            let lw = g.w / spatialMergeSize
            guard g.t * lh * lw == sp.count else {
                throw LLMError.invalidInput("grid \(g) merged count \(g.t * lh * lw) != span count \(sp.count)")
            }
            for ti in 0..<g.t {
                for hi in 0..<lh {
                    for wi in 0..<lw {
                        posT[tokCursor] = Int32(currentPos + ti)
                        posH[tokCursor] = Int32(currentPos + hi)
                        posW[tokCursor] = Int32(currentPos + wi)
                        tokCursor += 1
                    }
                }
            }
            currentPos += max(g.t, max(lh, lw))
        }
        // Trailing text run
        while tokCursor < totalLen {
            let p = Int32(currentPos)
            posT[tokCursor] = p
            posH[tokCursor] = p
            posW[tokCursor] = p
            tokCursor += 1
            currentPos += 1
        }

        let maxPos = max(
            Int(posT.max() ?? 0),
            max(Int(posH.max() ?? 0), Int(posW.max() ?? 0))
        )
        let delta = totalLen > 0 ? (maxPos + 1 - totalLen) : 0
        return LLMMultimodalPromptPlan(
            tokens: expanded,
            spans: spans,
            mropePositionIDs: posT + posH + posW,
            mropePositionDelta: delta
        )
    }
}
#endif
