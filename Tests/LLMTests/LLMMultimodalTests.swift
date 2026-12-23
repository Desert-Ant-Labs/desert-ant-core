import Foundation
import Testing
#if canImport(CoreGraphics) && canImport(ImageIO)
import CoreGraphics
import ImageIO
#endif
#if canImport(CAntCUDAShim)
import CAntCUDAShim
#endif
@testable import LLM

@Suite("LLMMultimodal")
struct LLMMultimodalTests {
    private static func solidImage(width: Int, height: Int, r: UInt8, g: UInt8, b: UInt8) throws -> LLMImage {
        var bytes = Data(count: width * height * 3)
        bytes.withUnsafeMutableBytes { raw in
            let p = raw.bindMemory(to: UInt8.self)
            for i in 0..<(width * height) {
                p[i * 3 + 0] = r
                p[i * 3 + 1] = g
                p[i * 3 + 2] = b
            }
        }
        return try LLMImage(width: width, height: height, rgb: bytes)
    }

    @Test("Qwen VL smart resize and patchification match upstream geometry")
    func testQwenVLPreprocess() throws {
        let sz1 = LLMVisionPreprocessor.qwenSmartResize(height: 720, width: 1280)
        #expect(sz1.height == 704 && sz1.width == 1280)
        let sz2 = LLMVisionPreprocessor.qwenSmartResize(height: 1080, width: 1920)
        #expect(sz2.height == 1088 && sz2.width == 1920)

        let img = try Self.solidImage(width: 64, height: 64, r: 255, g: 128, b: 0)
        let prep = LLMVisionPreprocessor.preprocessQwenVL(img, minPixels: 4096)
        #expect(prep.gridTHW.t == 1 && prep.gridTHW.h == 4 && prep.gridTHW.w == 4)
        #expect(prep.softTokenCount == 4)
        #expect(prep.pixelValues.count == 16 * 3 * 2 * 16 * 16)
        // Channel 0 (R=255 -> 1.0 -> (1-0.5)/0.5 = +1.0), channel 2 (B=0 -> -1.0)
        #expect(abs(prep.pixelValues[0] - 1.0) < 1e-5)
        #expect(abs(prep.pixelValues[2 * 2 * 16 * 16] - (-1.0)) < 1e-5)
    }

    @Test("Inkling 2 padding to 40px cells and normalization")
    func testInkling2Preprocess() throws {
        // 50x70 pads to 80x80 (4x4 patches of 20px -> 2x2 = 4 soft tokens)
        let img = try Self.solidImage(width: 70, height: 50, r: 255, g: 255, b: 255)
        let prep = LLMVisionPreprocessor.preprocessInkling2(img)
        #expect(prep.gridTHW.t == 1 && prep.gridTHW.h == 4 && prep.gridTHW.w == 4)
        #expect(prep.softTokenCount == 4)
        #expect(prep.pixelValues.count == 16 * 3 * 20 * 20)
        // Top-left valid pixel is +1.0; bottom-right padded patch pixel is (-1/255 - 0.5)/0.5 = -1.007843
        let expectedPad: Float = (-1.0 / 255.0 - 0.5) / 0.5
        #expect(abs(prep.pixelValues[0] - 1.0) < 1e-5)
        #expect(abs(prep.pixelValues.last! - expectedPad) < 1e-5)
    }

    @Test("Bundled Jinja templates render multimodal image placeholders across all families")
    func testJinjaMultimodalRendering() throws {
        let img = try Self.solidImage(width: 40, height: 40, r: 0, g: 0, b: 0)
        let msg = LLMMessage.user("Describe this.", images: [img])

        let qwen4 = try LLMChatTemplate.bundled(for: .qwen4)!.render(messages: [msg], thinking: false)
        #expect(qwen4.contains("<|vision_start|><|image_pad|><|vision_end|>"))

        let qwen35 = try LLMChatTemplate.bundled(for: .chatML)!.render(messages: [msg], thinking: false)
        #expect(qwen35.contains("<|vision_start|><|image_pad|><|vision_end|>"))

        let inkling = try LLMChatTemplate.bundled(for: .inkling)!.render(messages: [msg], thinking: false)
        #expect(inkling.contains("<|content_image|><|unused_200054|><|end_message|>"))

        let gemma4 = try LLMChatTemplate.bundled(for: .gemma4)!.render(messages: [msg], thinking: false)
        #expect(gemma4.contains("<|image|>"))

        let mistral = try LLMChatTemplate.bundled(for: .mistral)!.render(messages: [msg], thinking: false)
        #expect(mistral.contains("[IMG]"))
    }

    @Test("Placeholder expansion and Qwen 3D M-RoPE position IDs match get_rope_index")
    func testPlaceholderExpansionAndMRoPE() throws {
        // Prompt: [10, 11, 248053 (<vision_start>), 248056 (<image_pad>), 248054 (<vision_end>), 12]
        // Image grid_thw = (1, 4, 6) with merge=2 -> merged 2x3 = 6 soft tokens
        let unexpanded = [10, 11, 248053, 248056, 248054, 12]
        let plan = try LLMMultimodalInterleaver.expandImagePlaceholders(
            unexpandedTokens: unexpanded,
            placeholderTokenID: 248056,
            imageTokenCounts: [6],
            qwenGridTHWs: [(t: 1, h: 4, w: 6)],
            spatialMergeSize: 2
        )
        #expect(plan.tokens == [10, 11, 248053, 248056, 248056, 248056, 248056, 248056, 248056, 248054, 12])
        #expect(plan.spans.count == 1 && plan.spans[0].offset == 3 && plan.spans[0].count == 6)

        let n = plan.tokens.count // 11
        let mrope = try #require(plan.mropePositionIDs)
        #expect(mrope.count == 3 * n)
        let posT = Array(mrope[0..<n])
        let posH = Array(mrope[n..<(2 * n)])
        let posW = Array(mrope[(2 * n)..<(3 * n)])

        // Leading text: 0, 1, 2; image starts at 3 with lh=2, lw=3 -> max(lh,lw)=3 -> trailing text starts at 6, 7
        #expect(posT == [0, 1, 2, 3, 3, 3, 3, 3, 3, 6, 7])
        #expect(posH == [0, 1, 2, 3, 3, 3, 4, 4, 4, 6, 7])
        #expect(posW == [0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7])
        // maxPos = 7, totalLen = 11 -> delta = 7 + 1 - 11 = -3
        #expect(plan.mropePositionDelta == -3)
    }

    @Test("Multi-image placeholder expansion and mismatch validation")
    func testMultiImageExpansionAndValidation() throws {
        // Two images: (1, 4, 4) -> 4 tokens (2x2), (1, 6, 4) -> 6 tokens (3x2)
        let unexpanded = [10, 248056, 11, 248056, 12]
        let plan = try LLMMultimodalInterleaver.expandImagePlaceholders(
            unexpandedTokens: unexpanded,
            placeholderTokenID: 248056,
            imageTokenCounts: [4, 6],
            qwenGridTHWs: [(t: 1, h: 4, w: 4), (t: 1, h: 6, w: 4)],
            spatialMergeSize: 2
        )
        #expect(plan.tokens.count == 13)
        #expect(plan.spans.count == 2)
        #expect(plan.spans[0].offset == 1 && plan.spans[0].count == 4)
        #expect(plan.spans[1].offset == 6 && plan.spans[1].count == 6)

        let n = plan.tokens.count
        let mrope = try #require(plan.mropePositionIDs)
        let posT = Array(mrope[0..<n])
        let posH = Array(mrope[n..<(2 * n)])
        let posW = Array(mrope[(2 * n)..<(3 * n)])
        // tok 0 -> pos 0; img1 (2x2) starts at 1, span max=2 -> tok 5 (11) at pos 3;
        // img2 (3x2) starts at 4, span max=3 -> tok 12 at pos 7.
        #expect(posT == [0, 1, 1, 1, 1, 3, 4, 4, 4, 4, 4, 4, 7])
        #expect(posH == [0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 6, 7])
        #expect(posW == [0, 1, 2, 1, 2, 3, 4, 5, 4, 5, 4, 5, 7])
        #expect(plan.mropePositionDelta == 7 + 1 - 13)

        // Mismatched placeholder count must throw LLMError.invalidInput
        #expect(throws: LLMError.self) {
            _ = try LLMMultimodalInterleaver.expandImagePlaceholders(
                unexpandedTokens: [10, 248056, 11],
                placeholderTokenID: 248056,
                imageTokenCounts: [4, 6]
            )
        }
    }

    @Test("LLMImage RGBA conversion and Apple encodedData straight-alpha decoding")
    func testImageConversionAndAlphaDecoding() throws {
        let rgba = Data([200, 100, 50, 128, 10, 20, 30, 255])
        let img = try LLMImage(width: 2, height: 1, rgba: rgba)
        #expect(Array(img.rgb) == [200, 100, 50, 10, 20, 30])

        #if canImport(CoreGraphics) && canImport(ImageIO)
        // Encode a 2x2 PNG with semi-transparent straight-alpha pixel (200, 100, 50, 128)
        // and verify LLMImage(encodedData:) recovers straight RGB (~200, 100, 50) without premultiplication darkening.
        let pixels: [UInt8] = [
            200, 100, 50, 128,   200, 100, 50, 128,
            200, 100, 50, 128,   200, 100, 50, 128,
        ]
        let cs = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let provider = try #require(CGDataProvider(data: Data(pixels) as CFData))
        let cg = try #require(CGImage(
            width: 2, height: 2, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 8,
            space: cs,
            bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.last.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let pngData = NSMutableData()
        let dest = try #require(CGImageDestinationCreateWithData(pngData, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(dest, cg, nil)
        #expect(CGImageDestinationFinalize(dest))

        let decoded = try LLMImage(encodedData: pngData as Data)
        #expect(decoded.width == 2 && decoded.height == 2)
        let r = decoded.rgb[0], g = decoded.rgb[1], b = decoded.rgb[2]
        #expect(abs(Int(r) - 200) <= 2 && abs(Int(g) - 100) <= 2 && abs(Int(b) - 50) <= 2,
                "expected straight RGB ~(200,100,50), got (\(r),\(g),\(b))")
        _ = pixels
        #endif
    }

    @Test("Non-Jinja LLMChatFormat.format preserves multimodal image placeholders")
    func testNonJinjaChatFormatMultimodalFallback() throws {
        let img = try LLMImage(width: 2, height: 2, rgb: Data(repeating: 128, count: 12))
        let msg = LLMMessage.user("Describe this", images: [img])
        let chatML = LLMChatFormat.chatML.format(messages: [msg], addGenerationPrompt: true, thinking: false)
        #expect(chatML.contains("<|vision_start|><|image_pad|><|vision_end|>"))
        #expect(chatML.contains("Describe this"))

        let qwen4 = LLMChatFormat.qwen4.format(messages: [msg], addGenerationPrompt: true, thinking: false)
        #expect(qwen4.contains("<|vision_start|><|image_pad|><|vision_end|>"))

        let inkling = LLMChatFormat.inkling.format(messages: [msg], addGenerationPrompt: true, thinking: false)
        #expect(inkling.contains("<|message_user|><|content_image|><|unused_200054|><|end_message|>"))
        #expect(inkling.contains("<|message_user|><|content_text|>Describe this<|end_message|>"))

        let gemma4 = LLMChatFormat.gemma4.format(messages: [msg], addGenerationPrompt: true, thinking: false)
        #expect(gemma4.contains("<|image|>"))

        let mistral = LLMChatFormat.mistral.format(messages: [msg], addGenerationPrompt: true, thinking: false)
        #expect(mistral.contains("[IMG]"))
    }

    @Test("Default image resolution budgets cap 12MP photos for 4K contexts and honor maxImagePixels overrides")
    func testServingResolutionBudgetsAndVisionMetalBudget() throws {
        // 12MP iPhone photo (4032x3024) under default Qwen VL budget (~1M px) stays <= 1024 soft tokens.
        let qwenMax = LLMVisionPreprocessor.effectiveMaxPixels(
            requested: nil,
            availableVisualTokens: 3000,
            pixelsPerToken: 32 * 32,
            defaultMaxPixels: LLMVisionPreprocessor.defaultQwenMaxPixels
        )
        #expect(qwenMax == LLMVisionPreprocessor.defaultQwenMaxPixels)
        let qwenSz = LLMVisionPreprocessor.qwenSmartResize(height: 3024, width: 4032, maxPixels: qwenMax)
        let qwenTokens = (qwenSz.height / 32) * (qwenSz.width / 32)
        #expect(qwenTokens > 0 && qwenTokens <= 1024)

        // Multi-image split on a tight 4K context shrinks per-image pixel ceiling automatically.
        let tightMax = LLMVisionPreprocessor.effectiveMaxPixels(
            requested: nil,
            availableVisualTokens: 400,
            pixelsPerToken: 32 * 32,
            defaultMaxPixels: LLMVisionPreprocessor.defaultQwenMaxPixels
        )
        #expect(tightMax == 400 * 32 * 32)

        // Explicit LLMOptions(maxImagePixels:) override is preserved.
        let opts = LLMOptions(maxTokens: 128, maxImagePixels: 4_194_304)
        #expect(opts.maxImagePixels == 4_194_304)
        let overrideMax = LLMVisionPreprocessor.effectiveMaxPixels(
            requested: opts.maxImagePixels,
            availableVisualTokens: 400,
            pixelsPerToken: 32 * 32,
            defaultMaxPixels: LLMVisionPreprocessor.defaultQwenMaxPixels
        )
        #expect(overrideMax == 4_194_304)

        // Inkling 2 maxPixels caps oversized images below 1024 soft tokens (test on 2000x1500 so resize stays fast).
        let big = try Self.solidImage(width: 2000, height: 1500, r: 128, g: 64, b: 32)
        let inkPrep = LLMVisionPreprocessor.preprocessInkling2(
            big,
            maxLongEdge: LLMVisionPreprocessor.defaultInklingMaxLongEdge,
            maxPixels: LLMVisionPreprocessor.defaultInklingMaxPixels
        )
        #expect(inkPrep.softTokenCount > 0 && inkPrep.softTokenCount <= 800)

        // Metal budget includes vision scratch headroom when hasVision is true.
        let shape = [24, 1024, 151_936, 32_768, 16, 4, 128, 64]
        let textBudget = try #require(LLMMetalBudget(
            family: 0x8000_0008, shape: shape, layerTypes: [UInt8](repeating: 1, count: 24),
            hasMTP: false, hasVision: false, residentBytes: 2_500_000_000
        ))
        let visBudget = try #require(LLMMetalBudget(
            family: 0x8000_0008, shape: shape, layerTypes: [UInt8](repeating: 1, count: 24),
            hasMTP: false, hasVision: true, residentBytes: 2_500_000_000
        ))
        #expect(visBudget.neededBytes(context: 4096) - textBudget.neededBytes(context: 4096) == LLMMetalBudget.visionScratchBytes)
    }

    @Test("End-to-end LLMSession multimodal respond, stream, multi-turn, multi-image, and diverse image sizes when ANT_REAL_LLM_SESSION_MODEL is set")
    func testRealLLMSessionMultimodalE2EIfConfigured() async throws {
        guard let modelPath = ProcessInfo.processInfo.environment["ANT_REAL_LLM_SESSION_MODEL"], !modelPath.isEmpty else {
            return
        }
        let backendPref: LLMBackendPreference
        switch ProcessInfo.processInfo.environment["ANT_REAL_LLM_SESSION_BACKEND"]?.lowercased() {
        case "metal": backendPref = .metal
        case "cuda": backendPref = .cuda
        case "vulkan": backendPref = .vulkan
        case "cpu": backendPref = .cpu
        default: backendPref = .auto
        }

        let llm = try LLM.load(path: modelPath, context: 4096, backend: backendPref)
        #expect(llm.info.supportsVision, "Loaded real vision model must report supportsVision == true")
        let session = try llm.session(context: 4096, backend: backendPref)
        #expect(session.supportsVision)

        func makeRedSquareBlueCircle(w: Int, h: Int) throws -> LLMImage {
            var rgb = Data(repeating: 255, count: w * h * 3)
            let side = min(w, h) / 2
            let sqX0 = w / 4 - side / 2, sqY0 = h / 2 - side / 2
            let cx = (w * 3) / 4, cy = h / 2, rad = min(w, h) / 4
            for y in 0..<h {
                for x in 0..<w {
                    let i = (y * w + x) * 3
                    if x >= sqX0 && x < sqX0 + side && y >= sqY0 && y < sqY0 + side {
                        rgb[i] = 220; rgb[i + 1] = 20; rgb[i + 2] = 20
                    } else {
                        let dx = x - cx, dy = y - cy
                        if dx * dx + dy * dy <= rad * rad {
                            rgb[i] = 20; rgb[i + 1] = 70; rgb[i + 2] = 225
                        }
                    }
                }
            }
            return try LLMImage(width: w, height: h, rgb: rgb)
        }
        func makeSolid(w: Int, h: Int, r: UInt8, g: UInt8, b: UInt8) throws -> LLMImage {
            var rgb = Data(count: w * h * 3)
            for i in stride(from: 0, to: rgb.count, by: 3) {
                rgb[i] = r; rgb[i + 1] = g; rgb[i + 2] = b
            }
            return try LLMImage(width: w, height: h, rgb: rgb)
        }

        let longBudget = session.family == .inkling ? 128 : 48
        let shortBudget = session.family == .inkling ? 96 : 24
        let opts = LLMOptions(maxTokens: longBudget, sampling: .greedy, thinking: false)
        let img320 = try makeRedSquareBlueCircle(w: 320, h: 320)

        // 1. Turn 1 multimodal respond + Turn 2 text follow-up (KV cache preserved, default MTP path)
        let t1 = try await session.respond(
            to: "Describe the shapes and their colors in one short sentence.",
            images: [img320],
            options: opts
        )
        let t2 = try await session.respond(
            to: "Which shape is on the left side? Answer in 3 words or fewer.",
            options: LLMOptions(maxTokens: shortBudget, sampling: .greedy, thinking: false)
        )
        print("E2E_SESSION [\(session.backend.displayName) \(session.family)] T1=\(t1.debugDescription) | T2=\(t2.debugDescription)")
        let t1Low = t1.lowercased()
        let t2Low = t2.lowercased()
        #expect(t1Low.contains("red") && (t1Low.contains("square") || t1Low.contains("rectangle")) && t1Low.contains("blue") && t1Low.contains("circle"),
                "Unexpected Turn 1 reply: \(t1)")
        #expect(t2Low.contains("square") || t2Low.contains("rectangle") || t2Low.contains("red"), "Unexpected Turn 2 reply: \(t2)")

        // 2. Streaming on cached vision encoder (reuses session vision encoder without reloading)
        session.reset()
        var streamed = ""
        var chunkCount = 0
        for try await piece in session.stream("What color is the circle? Answer in one word.", images: [img320], options: LLMOptions(maxTokens: shortBudget, sampling: .greedy, thinking: false)) {
            streamed += piece
            if !piece.isEmpty { chunkCount += 1 }
        }
        print("E2E_STREAM [\(session.backend.displayName) \(session.family)] chunks=\(chunkCount) out=\(streamed.debugDescription)")
        #expect(chunkCount > 0 && streamed.lowercased().contains("blue"), "Unexpected stream reply: \(streamed)")

        // 3. Multi-image prompt (2 distinct images in one message)
        session.reset()
        let redImg = try makeSolid(w: 160, h: 160, r: 225, g: 20, b: 20)
        let greenImg = try makeSolid(w: 160, h: 160, r: 20, g: 200, b: 40)
        let multi = try await session.respond(
            to: "What solid color is the first image and what solid color is the second image? Answer briefly.",
            images: [redImg, greenImg],
            options: opts
        )
        print("E2E_MULTI_IMAGE [\(session.backend.displayName) \(session.family)] out=\(multi.debugDescription)")
        let multiLow = multi.lowercased()
        #expect(multiLow.contains("red") && multiLow.contains("green"), "Unexpected multi-image reply: \(multi)")

        // 4. Non-square high-res 1920x1080 image (triggers max_pixels downscaling / non-square grid)
        session.reset()
        let wide1080 = try makeRedSquareBlueCircle(w: 1920, h: 1080)
        let wideReply = try await session.respond(
            to: "Name the two colored shapes in this widescreen image in one short sentence.",
            images: [wide1080],
            options: opts
        )
        print("E2E_1920x1080 [\(session.backend.displayName) \(session.family)] out=\(wideReply.debugDescription)")
        let wideLow = wideReply.lowercased()
        #expect(wideLow.contains("red") && wideLow.contains("blue"), "Unexpected 1920x1080 reply: \(wideReply)")

        // 5. Tiny 24x24 image (smaller than one 40px/32px merge cell -> upscales/pads cleanly)
        session.reset()
        let tiny24 = try makeSolid(w: 24, h: 24, r: 20, g: 60, b: 230)
        let tinyReply = try await session.respond(
            to: "What color is this image? Answer in one word.",
            images: [tiny24],
            options: LLMOptions(maxTokens: shortBudget, sampling: .greedy, thinking: false)
        )
        print("E2E_TINY_24x24 [\(session.backend.displayName) \(session.family)] out=\(tinyReply.debugDescription)")
        #expect(tinyReply.lowercased().contains("blue"), "Unexpected tiny 24x24 reply: \(tinyReply)")

        // 6. Real PNG encodedData decoding with alpha channel on Apple
        #if canImport(CoreGraphics) && canImport(ImageIO)
        session.reset()
        let pngW = 160, pngH = 160
        var rgba = [UInt8](repeating: 255, count: pngW * pngH * 4)
        for y in 0..<pngH {
            for x in 0..<pngW {
                let o = (y * pngW + x) * 4
                rgba[o] = 230; rgba[o + 1] = 200; rgba[o + 2] = 20; rgba[o + 3] = 200
            }
        }
        let cs = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let prov = try #require(CGDataProvider(data: Data(rgba) as CFData))
        let cg = try #require(CGImage(
            width: pngW, height: pngH, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: pngW * 4,
            space: cs,
            bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.last.rawValue),
            provider: prov, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let pngBuf = NSMutableData()
        let dst = try #require(CGImageDestinationCreateWithData(pngBuf, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(dst, cg, nil)
        #expect(CGImageDestinationFinalize(dst))
        let pngImg = try LLMImage(encodedData: pngBuf as Data)
        let pngReply = try await session.respond(
            to: "What color is this image? Answer in one word.",
            images: [pngImg],
            options: LLMOptions(maxTokens: 16, sampling: .greedy, thinking: false)
        )
        print("E2E_PNG_ALPHA [\(session.backend.displayName) \(session.family)] out=\(pngReply.debugDescription)")
        #expect(pngReply.lowercased().contains("yellow") || pngReply.lowercased().contains("gold"),
                "Unexpected PNG alpha reply: \(pngReply)")
        #endif
    }

    #if canImport(CAntCUDAShim)
    @Test("CUDA multimodal C ABI structs have expected layout and optional shim defaults")
    func testCUDAMultimodalCABI() {
        let span = akc_llm_mm_span(token_offset: 3, token_count: 6, embeddings: nil, bidirectional: 0)
        #expect(span.token_offset == 3 && span.token_count == 6)
        let mm = akc_llm_mm_input(
            struct_size: Int32(MemoryLayout<akc_llm_mm_input>.size),
            prompt: nil, prompt_len: 11, spans: nil, nspans: 1, mrope_pos: nil, mrope_delta: -3
        )
        #expect(mm.struct_size >= Int32(MemoryLayout<akc_llm_mm_input>.size))
        #expect(mm.mrope_delta == -3)
        #expect(acs_has_llm_vision(nil) == 0)
        #expect(acs_llm_has_vision(nil, nil) == 0)
    }
    #endif

    @Test("Stateless messages: reuses live KV cache on exact extension and resets on divergence or new image")
    func testStatelessMessagesKVReuseAndDivergenceReset() async throws {
        let spJSON = Data("""
        {
          "decoder": { "type": "Metaspace", "replacement": "▁" },
          "added_tokens": [
            { "id": 15, "content": "<|im_end|>", "special": true }
          ],
          "model": {
            "vocab": {
              "▁": 0, "h": 1, "i": 2, "a": 3, "b": 4, "c": 5, "d": 6, "e": 7,
              "f": 8, "g": 9, "j": 10, "k": 11, "l": 12, "m": 13, "n": 14
            },
            "merges": []
          }
        }
        """.utf8)
        let densePath = try LLMModuleTests.makeTinyDense(tied: true, tokenizerJSON: spJSON)
        defer { try? FileManager.default.removeItem(atPath: densePath) }

        let llm = try LLM.load(path: densePath, chatFormat: .plain, context: 32, threads: 1, backend: .cpu)
        let session = try llm.session(context: 32, backend: .cpu)
        let tokenizer = try #require(llm.tokenizer)
        let greedy2 = LLMOptions(maxTokens: 2, sampling: .greedy)

        let turn1Msgs: [LLMMessage] = [.user("hi")]
        let a1 = try await session.respond(to: turn1Msgs, options: greedy2)
        let turn1Stats = try #require(session.lastGenerationStats)

        // Exact prefix extension reuses live KV cache (resetCache == false, delta < full)
        let extendedMsgs: [LLMMessage] = [.user("hi"), .assistant(a1), .user("ab")]
        let reusePrep = try session.prepareMessagesTurnLocked(messages: extendedMsgs, thinking: nil, tokenizer: tokenizer)
        #expect(reusePrep.resetCache == false)
        #expect(reusePrep.needsMultimodalPrefill == false)
        #expect(reusePrep.runTokens.count < reusePrep.fullTokens.count)

        // Diverged assistant message (e.g. edited or stripped thinking block) forces a full reset
        let divergedAssistant: [LLMMessage] = [.user("hi"), .assistant(a1 + "zz"), .user("ab")]
        let divPrep = try session.prepareMessagesTurnLocked(messages: divergedAssistant, thinking: nil, tokenizer: tokenizer)
        #expect(divPrep.resetCache == true)

        // Diverged earlier user message forces a full reset
        let divergedUser: [LLMMessage] = [.user("cd"), .assistant(a1), .user("ab")]
        let divUserPrep = try session.prepareMessagesTurnLocked(messages: divergedUser, thinking: nil, tokenizer: tokenizer)
        #expect(divUserPrep.resetCache == true)

        // New image in follow-up forces multimodal prefill with resetCache == true
        let img = try LLMImage(width: 2, height: 2, rgb: Data(repeating: 128, count: 12))
        let mmFollowUp: [LLMMessage] = [.user("hi"), .assistant(a1), .user("ab", images: [img])]
        let mmPrep = try session.prepareMessagesTurnLocked(messages: mmFollowUp, thinking: nil, tokenizer: tokenizer)
        #expect(mmPrep.resetCache == true)
        #expect(mmPrep.needsMultimodalPrefill == true)

        // Execute extended turn and compare against a clean fresh session running the full history
        let a2Reused = try await session.respond(to: extendedMsgs, options: greedy2)
        let turn2Stats = try #require(session.lastGenerationStats)
        #expect(turn2Stats.promptTokens < reusePrep.fullTokens.count, "KV reuse should prefill only delta tokens (got \(turn2Stats.promptTokens) vs full \(reusePrep.fullTokens.count), turn1 \(turn1Stats.promptTokens))")

        let fresh = try llm.session(context: 32, backend: .cpu)
        let a2Fresh = try await fresh.respond(to: extendedMsgs, options: greedy2)
        #expect(a2Reused == a2Fresh, "KV-reused stateless messages: reply should match fresh full-history reply")
    }

    @Test("Unset maxTokens stays unset across stopTokens resolution so Inkling multimodal fits 4K context")
    func testInklingUnsetMaxTokensBudgetAfterExpansion() throws {
        var opts = LLMOptions()
        #expect(opts.maxTokensIsSet == false)
        opts.stopTokens = [1, 2]
        #expect(opts.maxTokensIsSet == false)

        let spJSON = Data("""
        {
          "decoder": { "type": "Metaspace", "replacement": "▁" },
          "added_tokens": [],
          "model": { "vocab": { "▁": 0, "a": 1, "b": 2 }, "merges": [] }
        }
        """.utf8)
        let densePath = try LLMModuleTests.makeTinyDense(tied: true, tokenizerJSON: spJSON)
        defer { try? FileManager.default.removeItem(atPath: densePath) }

        let llm = try LLM.load(path: densePath, chatFormat: .inkling, context: 32, threads: 1, backend: .cpu)
        let session = try llm.session(context: 32, backend: .cpu)
        let expandedPromptTokens = 20
        let resolved = session.chatMaxTokens(opts, promptTokens: expandedPromptTokens)
        #expect(expandedPromptTokens + resolved <= 32)
        #expect(resolved == 32 - expandedPromptTokens - 4)
    }

    #if canImport(CoreGraphics) && canImport(ImageIO)
    @Test("LLMImage(encodedData:) applies EXIF orientation and preserves straight RGB alpha via ImageDecoding")
    func testAppleEncodedDataEXIFOrientationAndStraightAlpha() throws {
        // 1. 4x2 asymmetric PNG with EXIF orientation 6 (90 deg CW -> upright 2x4).
        // Stored top-left pixel (0,0) is red; after 90 deg CW rotation, top-right (1,0) is red.
        let w = 4, h = 2
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<w {
                let o = (y * w + x) * 4
                let isTopLeft = (x == 0 && y == 0)
                rgba[o + 0] = isTopLeft ? 240 : 10
                rgba[o + 1] = isTopLeft ? 10 : 200
                rgba[o + 2] = 10
                rgba[o + 3] = 255
            }
        }
        let cs = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let prov = try #require(CGDataProvider(data: Data(rgba) as CFData))
        let cg = try #require(CGImage(
            width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
            space: cs,
            bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue),
            provider: prov, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let pngBuf = NSMutableData()
        let dst = try #require(CGImageDestinationCreateWithData(pngBuf, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(dst, cg, [kCGImagePropertyOrientation: 6] as CFDictionary)
        #expect(CGImageDestinationFinalize(dst))

        let upright = try LLMImage(encodedData: pngBuf as Data)
        #expect(upright.width == 2 && upright.height == 4)
        // Top-right pixel (x=1, y=0) in 2x4 upright image comes from stored (0, 0) = red.
        let tr = (0 * 2 + 1) * 3
        #expect(upright.rgb[tr + 0] > 200 && upright.rgb[tr + 1] < 40)

        // 2. Semi-transparent straight-alpha PNG preserves straight RGB values without premultiplication darkening.
        var alphaRGBA = [UInt8](repeating: 0, count: 4 * 4 * 4)
        for i in 0..<16 {
            alphaRGBA[i * 4 + 0] = 220
            alphaRGBA[i * 4 + 1] = 180
            alphaRGBA[i * 4 + 2] = 40
            alphaRGBA[i * 4 + 3] = 128
        }
        let provA = try #require(CGDataProvider(data: Data(alphaRGBA) as CFData))
        let cgA = try #require(CGImage(
            width: 4, height: 4, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 16,
            space: cs,
            bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.last.rawValue),
            provider: provA, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let alphaBuf = NSMutableData()
        let dstA = try #require(CGImageDestinationCreateWithData(alphaBuf, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(dstA, cgA, nil)
        #expect(CGImageDestinationFinalize(dstA))

        let straight = try LLMImage(encodedData: alphaBuf as Data)
        #expect(straight.width == 4 && straight.height == 4)
        #expect(straight.rgb[0] == 220 && straight.rgb[1] == 180 && straight.rgb[2] == 40)
    }
    #endif

    @Test("Inkling 2 padded cell grid never overshoots maxPixels visual token budget")
    func testInklingPaddedGridStaysWithinTokenBudget() throws {
        // Reproduces 2048 context, maxTokens 1500, 30 prompt tokens -> 518 visual tokens, 4:3 photo.
        let photo = try LLMImage(width: 1600, height: 1200, rgb: Data(repeating: 100, count: 1600 * 1200 * 3))
        let maxTokensShare = 518
        let maxPx = LLMVisionPreprocessor.effectiveMaxPixels(
            requested: nil,
            availableVisualTokens: maxTokensShare,
            pixelsPerToken: 40 * 40,
            defaultMaxPixels: LLMVisionPreprocessor.defaultInklingMaxPixels
        )
        let prep = LLMVisionPreprocessor.preprocessInkling2(photo, patchSize: 20, mergeSize: 2, maxLongEdge: 1600, maxPixels: maxPx)
        #expect(prep.softTokenCount <= maxTokensShare, "Inkling padded soft tokens \(prep.softTokenCount) exceeded share \(maxTokensShare)")
    }

    @Test("Curated descriptors advertise supportsVision accurately across Silver and Standard editions")
    func testCuratedDescriptorSupportsVision() {
        let expectedVisionIDs: Set<String> = [
            "qwen35-4b-silver", "qwen35-4b-nl4",
            "qwen35-9b-silver", "qwen35-9b-nl4",
            "inkling-2-mini-silver", "inkling-2-mini",
            "qwen4-35b-a3b-silver", "qwen4-35b-a3b-nl4",
        ]
        for descriptor in LLMDescriptor.silver + LLMDescriptor.standard {
            #expect(
                descriptor.supportsVision == expectedVisionIDs.contains(descriptor.id),
                "supportsVision mismatch for \(descriptor.id)"
            )
        }
    }
}
