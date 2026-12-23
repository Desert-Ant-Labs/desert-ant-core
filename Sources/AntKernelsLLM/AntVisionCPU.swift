// Dynamic-resolution LLM vision encoder on CPU, reusing Eye's ViT C kernels
// (`ant_vit_layer_norm`, `ant_vit_rope`, `ant_vit_attention_pack`, `ant_vit_attention`, `ant_vit_act`)
// and the LLM quantized GEMM kernels (`ant_llm_quant_x`, `ant_llm_matmul_rows_q8x`).
import AntKernels
import CAntKernels
#if canImport(Glibc)
import Glibc
#elseif canImport(Android)
import Android
#elseif canImport(ucrt)
import ucrt
#elseif canImport(WASILibc)
import WASILibc
#else
import Darwin
#endif

public final class AntVisionCPU: @unchecked Sendable {
    public let weights: AntVisionWeights
    public let threads: Int
    private let pool: Pool

    public init(weights: AntVisionWeights, threads: Int = 0) {
        self.weights = weights
        let n = threads > 0 ? threads : max(1, Int(ant_cpu_big_cores()))
        self.pool = Pool(threads: n)
        self.threads = pool.threads
    }

    public convenience init(path: String, threads: Int = 0) throws {
        self.init(weights: try AntVisionWeights(path: path), threads: threads)
    }

    // MARK: - Core primitives

    private func matmul(
        _ mat: AntLLMMatrix,
        _ x: UnsafePointer<Float>,
        rows n: Int,
        into y: UnsafeMutablePointer<Float>,
        bias: UnsafePointer<Float>? = nil
    ) {
        let R = mat.rows
        let C = mat.cols
        var cm = mat.cMat()
        // ARM64 i8mm packs activations into 8-token tiles, so size xq/xs for full tiles even when n is not a multiple of 8 (e.g. Inkling 2 CLS + patches).
        let nb = max(1, C / 32)
        let nTiles = max(1, (n + 7) / 8)
        var xq = [Int8](repeating: 0, count: max(n * C, nTiles * nb * 256))
        var xs = [Float](repeating: 0, count: max(n * nb, nTiles * nb * 8))
        xq.withUnsafeMutableBufferPointer { xqp in
            xs.withUnsafeMutableBufferPointer { xsp in
                ant_llm_quant_x(x, Int32(n), Int32(C), xqp.baseAddress!, xsp.baseAddress!)
                if threads == 1 || R < 64 {
                    ant_llm_matmul_rows_q8x(&cm, x, xqp.baseAddress!, xsp.baseAddress!, Int32(n), y, Int32(R), 0, Int32(R), 0)
                } else {
                    let align = 32
                    let slices = (R + align - 1) / align
                    let copy = cm
                    pool.parallelFor(slices) { a, b in
                        let r0 = a * align, r1 = min(R, b * align)
                        if r0 < r1 {
                            var local = copy
                            ant_llm_matmul_rows_q8x(&local, x, xqp.baseAddress!, xsp.baseAddress!, Int32(n), y, Int32(R), Int32(r0), Int32(r1), 0)
                        }
                    }
                }
            }
        }
        if let bias {
            pool.parallelFor(n) { r0, r1 in
                for r in r0..<r1 {
                    let row = y + r * R
                    for j in 0..<R { row[j] += bias[j] }
                }
            }
        }
    }

    private func layerNorm(
        _ x: UnsafePointer<Float>,
        w: UnsafePointer<Float>,
        b: UnsafePointer<Float>,
        rows n: Int,
        width W: Int,
        eps: Float,
        into y: UnsafeMutablePointer<Float>
    ) {
        if threads == 1 || n < 8 {
            ant_vit_layer_norm(x, W, w, b, Int32(W), eps, y, W, 0, Int32(n))
        } else {
            pool.parallelFor(n) { r0, r1 in
                ant_vit_layer_norm(x, W, w, b, Int32(W), eps, y, W, Int32(r0), Int32(r1))
            }
        }
    }

    private func patchEmbed(_ pixelValues: [Float], count S: Int, into out: inout [Float]) {
        let s = weights.shape
        let W = s.width
        let K = s.patchCols
        let isF16 = weights.patchIsF16
        let pwRaw = weights.patchW
        let pb = weights.patchB
        pixelValues.withUnsafeBufferPointer { pxp in
            out.withUnsafeMutableBufferPointer { op in
                let pxBase = pxp.baseAddress!
                let oBase = op.baseAddress!
                pool.parallelFor(S) { t0, t1 in
                    if isF16 {
                        let pw = pwRaw.assumingMemoryBound(to: UInt16.self)
                        for t in t0..<t1 {
                            let xRow = pxBase + t * K
                            let yRow = oBase + t * W
                            for r in 0..<W {
                                let wRow = pw + r * K
                                var acc: Float = pb != nil ? pb![r] : 0
                                for k in 0..<K {
                                    acc = fmaf(xRow[k], ant_half(wRow[k]), acc)
                                }
                                yRow[r] = acc
                            }
                        }
                    } else {
                        let pw = pwRaw.assumingMemoryBound(to: Float.self)
                        for t in t0..<t1 {
                            let xRow = pxBase + t * K
                            let yRow = oBase + t * W
                            for r in 0..<W {
                                let wRow = pw + r * K
                                var acc: Float = pb != nil ? pb![r] : 0
                                for k in 0..<K {
                                    acc = fmaf(xRow[k], wRow[k], acc)
                                }
                                yRow[r] = acc
                            }
                        }
                    }
                }
            }
        }
    }

    @inline(__always)
    private func readPosEmbed(_ idx: Int, _ c: Int, width W: Int) -> Float {
        if weights.posIsF16 {
            return ant_half(weights.posEmbed!.assumingMemoryBound(to: UInt16.self)[idx * W + c])
        }
        return weights.posEmbed!.assumingMemoryBound(to: Float.self)[idx * W + c]
    }

    private func geluInPlace(_ buf: UnsafeMutablePointer<Float>, count n: Int, tanhApprox: Bool) {
        if !tanhApprox {
            let chunk = 1024
            pool.parallelFor((n + chunk - 1) / chunk) { a, b in
                let i0 = a * chunk
                let i1 = min(b * chunk, n)
                ant_vit_act(buf + i0, i1 - i0, 2)
            }
            return
        }
        let k: Float = 0.7978845608028654 // sqrt(2 / pi)
        let chunk = 1024
        pool.parallelFor((n + chunk - 1) / chunk) { a, b in
            let i0 = a * chunk
            let i1 = min(b * chunk, n)
            for i in i0..<i1 {
                let x = buf[i]
                let inner = k * (x + 0.044715 * x * x * x)
                buf[i] = 0.5 * x * (1.0 + tanhf(inner))
            }
        }
    }

    private func attentionSegment(
        qkv: UnsafePointer<Float>,
        segLen: Int,
        into out: UnsafeMutablePointer<Float>
    ) {
        let s = weights.shape
        let W = s.width, H = s.heads, D = s.headDim
        let scale = weights.scalars.attnScale
        let kpStride = Int(ant_vit_packed_floats(Int32(segLen), Int32(D)))
        let vpStride = Int(ant_vit_packed_floats(Int32(D), Int32(segLen)))
        var kp = [Float](repeating: 0, count: H * kpStride)
        var vp = [Float](repeating: 0, count: H * vpStride)
        kp.withUnsafeMutableBufferPointer { kpp in
            vp.withUnsafeMutableBufferPointer { vpp in
                pool.parallelFor(H) { h0, h1 in
                    for hd in h0..<h1 {
                        ant_vit_attention_pack(qkv, Int32(segLen), Int32(W), Int32(H), kpp.baseAddress!, vpp.baseAddress!, Int32(hd))
                    }
                }
                let qBlock = 32
                let nb = (segLen + qBlock - 1) / qBlock
                pool.parallelFor(H * nb) { a, b in
                    let workFloats = Int(ant_vit_attention_work(Int32(segLen), Int32(qBlock)))
                    let work = ant_scratch(3, workFloats * 4)!.assumingMemoryBound(to: Float.self)
                    for item in a..<b {
                        let hd = item / nb
                        let i0 = (item % nb) * qBlock
                        let i1 = min(i0 + qBlock, segLen)
                        ant_vit_attention(qkv, Int32(segLen), Int32(W), Int32(H), kpp.baseAddress!, vpp.baseAddress!, scale, work, out, Int32(hd), Int32(i0), Int32(i1))
                    }
                }
            }
        }
    }

    // MARK: - Qwen4 / Qwen3.5 Vision Encoder

    /// Dispatches to the architecture-specific vision encoder for one image/video grid.
    public func encode(patches: [Float], gridTHW: (t: Int, h: Int, w: Int)) throws -> [Float] {
        switch weights.shape.arch {
        case .qwenVL:
            return try encodeQwen(pixelValues: patches, gridTHW: [gridTHW])
        case .inkling2:
            guard gridTHW.t == 1 else {
                throw AntKernelsError.format("Inkling 2 vision encoder expects t=1, got \(gridTHW.t)")
            }
            return try encodeInkling2(pixelValues: patches, gridHW: (h: gridTHW.h, w: gridTHW.w))
        default:
            throw AntKernelsError.format("unsupported vision arch \(weights.shape.arch)")
        }
    }

    /// Encode one or more Qwen4 / Qwen3.5 images/video frames.
    /// - Parameters:
    ///   - pixelValues: `[totalPatches * patchCols]` float32 patch vectors in block-major order.
    ///   - gridTHW: `(t, h, w)` patch grid dimensions for each image or video.
    /// - Returns: `[totalPatches / (mergeSize^2) * outWidth]` float32 embeddings ready for LLM prefill.
    public func encodeQwen(pixelValues: [Float], gridTHW: [(t: Int, h: Int, w: Int)]) throws -> [Float] {
        let s = weights.shape
        guard s.arch == .qwenVL else {
            throw AntKernelsError.format("encodeQwen called on arch \(s.arch)")
        }
        let ms = s.spatialMergeSize
        var totalPatches = 0
        var segLengths: [Int] = []
        for g in gridTHW {
            guard g.t > 0, g.h > 0, g.w > 0, g.h % ms == 0, g.w % ms == 0 else {
                throw AntKernelsError.format("invalid Qwen grid_thw \(g) for spatial_merge_size \(ms)")
            }
            totalPatches += g.t * g.h * g.w
            for _ in 0..<g.t { segLengths.append(g.h * g.w) }
        }
        guard pixelValues.count == totalPatches * s.patchCols else {
            throw AntKernelsError.format("pixelValues count \(pixelValues.count) != \(totalPatches * s.patchCols)")
        }

        let S = totalPatches
        let W = s.width
        let H = s.heads
        let D = s.headDim
        let eps = weights.scalars.normEps
        let tanhGelu = s.flags.contains(.geluTanh)

        // 1. Patch embed + bilinearly interpolated pos_embed
        var x = [Float](repeating: 0, count: S * W)
        patchEmbed(pixelValues, count: S, into: &x)

        let gH = s.posGridH
        let gW = s.posGridW
        var tokOff = 0
        for g in gridTHW {
            let h = g.h, w = g.w
            let hIdxs = (0..<h).map { h == 1 ? 0.0 : Double($0) * Double(gH - 1) / Double(h - 1) }
            let wIdxs = (0..<w).map { w == 1 ? 0.0 : Double($0) * Double(gW - 1) / Double(w - 1) }
            var framePE = [Float](repeating: 0, count: h * w * W)
            for bh in 0..<(h / ms) {
                for bw in 0..<(w / ms) {
                    for dh in 0..<ms {
                        for dw in 0..<ms {
                            let r = bh * ms + dh
                            let c = bw * ms + dw
                            let hi = hIdxs[r], wi = wIdxs[c]
                            let h0 = Int(floor(hi)), w0 = Int(floor(wi))
                            let h1 = min(h0 + 1, gH - 1), w1 = min(w0 + 1, gW - 1)
                            let fh = Float(hi - Double(h0)), fw = Float(wi - Double(w0))
                            let w00 = (1 - fh) * (1 - fw), w01 = (1 - fh) * fw
                            let w10 = fh * (1 - fw), w11 = fh * fw
                            let i00 = h0 * gW + w0, i01 = h0 * gW + w1
                            let i10 = h1 * gW + w0, i11 = h1 * gW + w1
                            let dstIdx = ((bh * (w / ms) + bw) * (ms * ms) + dh * ms + dw) * W
                            for k in 0..<W {
                                framePE[dstIdx + k] =
                                    readPosEmbed(i00, k, width: W) * w00
                                    + readPosEmbed(i01, k, width: W) * w01
                                    + readPosEmbed(i10, k, width: W) * w10
                                    + readPosEmbed(i11, k, width: W) * w11
                            }
                        }
                    }
                }
            }
            for _ in 0..<g.t {
                for idx in 0..<(h * w * W) {
                    x[tokOff * W + idx] += framePE[idx]
                }
                tokOff += h * w
            }
        }

        // 2. Build 2D RoPE [S][2 * D] table (D cosines then D sines, rotate-half)
        let ropeTable = Self.buildQwenRopeTable(gridTHW: gridTHW, headDim: D, mergeSize: ms, theta: weights.scalars.ropeTheta)

        // 3. Transformer blocks
        var hBuf = [Float](repeating: 0, count: S * W)
        var qkvBuf = [Float](repeating: 0, count: S * 3 * W)
        var attBuf = [Float](repeating: 0, count: S * W)
        var mlpBuf = [Float](repeating: 0, count: S * s.ffPad)

        for ly in weights.layers {
            x.withUnsafeBufferPointer { xp in
                hBuf.withUnsafeMutableBufferPointer { hp in
                    layerNorm(xp.baseAddress!, w: ly.norm1W, b: ly.norm1B!, rows: S, width: W, eps: eps, into: hp.baseAddress!)
                }
            }
            hBuf.withUnsafeBufferPointer { hp in
                qkvBuf.withUnsafeMutableBufferPointer { qp in
                    matmul(ly.qkv, hp.baseAddress!, rows: S, into: qp.baseAddress!, bias: ly.qkvB)
                }
            }
            qkvBuf.withUnsafeMutableBufferPointer { qp in
                ropeTable.withUnsafeBufferPointer { rp in
                    pool.parallelFor(S) { t0, t1 in
                        ant_vit_rope(qp.baseAddress!, Int32(S), Int32(W), Int32(H), rp.baseAddress!, Int32(t0), Int32(t1))
                    }
                }
            }
            qkvBuf.withUnsafeBufferPointer { qp in
                attBuf.withUnsafeMutableBufferPointer { ap in
                    var off = 0
                    for segLen in segLengths {
                        attentionSegment(qkv: qp.baseAddress! + off * 3 * W, segLen: segLen, into: ap.baseAddress! + off * W)
                        off += segLen
                    }
                }
            }
            attBuf.withUnsafeBufferPointer { ap in
                hBuf.withUnsafeMutableBufferPointer { hp in
                    matmul(ly.o, ap.baseAddress!, rows: S, into: hp.baseAddress!, bias: ly.oB)
                }
            }
            for i in 0..<(S * W) { x[i] += hBuf[i] }

            x.withUnsafeBufferPointer { xp in
                hBuf.withUnsafeMutableBufferPointer { hp in
                    layerNorm(xp.baseAddress!, w: ly.norm2W, b: ly.norm2B!, rows: S, width: W, eps: eps, into: hp.baseAddress!)
                }
            }
            hBuf.withUnsafeBufferPointer { hp in
                mlpBuf.withUnsafeMutableBufferPointer { mp in
                    matmul(ly.fc1!, hp.baseAddress!, rows: S, into: mp.baseAddress!, bias: ly.fc1B)
                    geluInPlace(mp.baseAddress!, count: S * s.ffPad, tanhApprox: tanhGelu)
                }
            }
            mlpBuf.withUnsafeBufferPointer { mp in
                hBuf.withUnsafeMutableBufferPointer { hp in
                    matmul(ly.fc2!, mp.baseAddress!, rows: S, into: hp.baseAddress!, bias: ly.fc2B)
                }
            }
            for i in 0..<(S * W) { x[i] += hBuf[i] }
        }

        // 4. Spatial patch merger: norm(x) -> reshape [S / 4, 4W] -> fc1 -> GELU(erf) -> fc2
        let outTokens = S / (ms * ms)
        x.withUnsafeBufferPointer { xp in
            hBuf.withUnsafeMutableBufferPointer { hp in
                layerNorm(xp.baseAddress!, w: weights.mergerNormW!, b: weights.mergerNormB!, rows: S, width: W, eps: eps, into: hp.baseAddress!)
            }
        }
        var mHidden = [Float](repeating: 0, count: outTokens * s.projHidden)
        hBuf.withUnsafeBufferPointer { hp in
            mHidden.withUnsafeMutableBufferPointer { mhp in
                matmul(weights.mergerFc1!, hp.baseAddress!, rows: outTokens, into: mhp.baseAddress!, bias: weights.mergerFc1B)
                geluInPlace(mhp.baseAddress!, count: outTokens * s.projHidden, tanhApprox: false)
            }
        }
        var out = [Float](repeating: 0, count: outTokens * s.outWidth)
        mHidden.withUnsafeBufferPointer { mhp in
            out.withUnsafeMutableBufferPointer { op in
                matmul(weights.mergerFc2, mhp.baseAddress!, rows: outTokens, into: op.baseAddress!, bias: weights.mergerFc2B)
            }
        }
        return out
    }

    // MARK: - Inkling 2 Mini Vision Encoder

    /// Encode one Inkling 2 Mini image.
    /// - Parameters:
    ///   - pixelValues: `[gh * gw * patchCols]` float32 patch vectors in row-major grid order.
    ///   - gridHW: `(gh, gw)` patch grid dimensions (both divisible by `spatialMergeSize == 2`).
    /// - Returns: `[(gh / 2) * (gw / 2) * outWidth]` float32 embeddings in Inkling's post-`embed_norm` decoder space.
    public func encodeInkling2(pixelValues: [Float], gridHW: (h: Int, w: Int)) throws -> [Float] {
        let s = weights.shape
        guard s.arch == .inkling2 else {
            throw AntKernelsError.format("encodeInkling2 called on arch \(s.arch)")
        }
        let gh = gridHW.h, gw = gridHW.w, ms = s.spatialMergeSize
        guard gh > 0, gw > 0, gh % ms == 0, gw % ms == 0 else {
            throw AntKernelsError.format("invalid Inkling 2 grid \(gridHW) for spatial_merge_size \(ms)")
        }
        let nPatches = gh * gw
        guard pixelValues.count == nPatches * s.patchCols else {
            throw AntKernelsError.format("pixelValues count \(pixelValues.count) != \(nPatches * s.patchCols)")
        }

        let S = nPatches + 1 // CLS token + spatial patches
        let W = s.width
        let H = s.heads
        let D = s.headDim
        let eps = weights.scalars.normEps

        var patches = [Float](repeating: 0, count: nPatches * W)
        patchEmbed(pixelValues, count: nPatches, into: &patches)

        // Bilinearly interpolate 2D pos_embed [posGridH, posGridW, W] -> [gh, gw, W] (align_corners=False)
        let gH = s.posGridH, gW = s.posGridW
        let hIdxs = (0..<gh).map { min(Double(gH - 1), max(0.0, (Double($0) + 0.5) * Double(gH) / Double(gh) - 0.5)) }
        let wIdxs = (0..<gw).map { min(Double(gW - 1), max(0.0, (Double($0) + 0.5) * Double(gW) / Double(gw) - 0.5)) }
        for r in 0..<gh {
            let hi = hIdxs[r]
            let h0 = Int(floor(hi)), h1 = min(h0 + 1, gH - 1)
            let fh = Float(hi - Double(h0))
            for c in 0..<gw {
                let wi = wIdxs[c]
                let w0 = Int(floor(wi)), w1 = min(w0 + 1, gW - 1)
                let fw = Float(wi - Double(w0))
                let w00 = (1 - fh) * (1 - fw), w01 = (1 - fh) * fw
                let w10 = fh * (1 - fw), w11 = fh * fw
                let i00 = h0 * gW + w0, i01 = h0 * gW + w1
                let i10 = h1 * gW + w0, i11 = h1 * gW + w1
                let dst = (r * gw + c) * W
                for k in 0..<W {
                    patches[dst + k] +=
                        readPosEmbed(i00, k, width: W) * w00
                        + readPosEmbed(i01, k, width: W) * w01
                        + readPosEmbed(i10, k, width: W) * w10
                        + readPosEmbed(i11, k, width: W) * w11
                }
            }
        }

        // Prepend CLS token + CLS position embedding, then apply ln_pre
        var x = [Float](repeating: 0, count: S * W)
        let clsE = weights.clsEmbed!, clsP = weights.clsPosEmbed!
        for k in 0..<W { x[k] = clsE[k] + clsP[k] }
        x.withUnsafeMutableBufferPointer { xp in
            patches.withUnsafeBufferPointer { pp in
                (xp.baseAddress! + W).update(from: pp.baseAddress!, count: nPatches * W)
            }
        }
        var hBuf = [Float](repeating: 0, count: S * W)
        x.withUnsafeBufferPointer { xp in
            hBuf.withUnsafeMutableBufferPointer { hp in
                layerNorm(xp.baseAddress!, w: weights.lnPreW!, b: weights.lnPreB!, rows: S, width: W, eps: eps, into: hp.baseAddress!)
            }
        }
        swap(&x, &hBuf)

        let ropeTable = Self.buildInkling2RopeTable(gh: gh, gw: gw, headDim: D, theta: weights.scalars.ropeTheta)

        var qkvBuf = [Float](repeating: 0, count: S * 3 * W)
        var attBuf = [Float](repeating: 0, count: S * W)
        var mlpBuf = [Float](repeating: 0, count: S * s.ffPad)

        for ly in weights.layers {
            x.withUnsafeBufferPointer { xp in
                hBuf.withUnsafeMutableBufferPointer { hp in
                    layerNorm(xp.baseAddress!, w: ly.norm1W, b: ly.norm1B!, rows: S, width: W, eps: eps, into: hp.baseAddress!)
                }
            }
            hBuf.withUnsafeBufferPointer { hp in
                qkvBuf.withUnsafeMutableBufferPointer { qp in
                    matmul(ly.qkv, hp.baseAddress!, rows: S, into: qp.baseAddress!, bias: ly.qkvB)
                }
            }
            qkvBuf.withUnsafeMutableBufferPointer { qp in
                ropeTable.withUnsafeBufferPointer { rp in
                    let base = qp.baseAddress!
                    let rope = rp.baseAddress!
                    let halfD = D / 2
                    pool.parallelFor(S) { t0, t1 in
                        for tok in t0..<t1 {
                            let qRow = base + tok * 3 * W
                            let kRow = qRow + W
                            let cPtr = rope + tok * 2 * D
                            let sPtr = cPtr + D
                            for h in 0..<H {
                                let qh = qRow + h * D
                                let kh = kRow + h * D
                                for p in 0..<halfD {
                                    let idx = 2 * p
                                    let c = cPtr[idx], sn = sPtr[idx]
                                    let q0 = qh[idx], q1 = qh[idx + 1]
                                    qh[idx] = q0 * c - q1 * sn
                                    qh[idx + 1] = q1 * c + q0 * sn
                                    let k0 = kh[idx], k1 = kh[idx + 1]
                                    kh[idx] = k0 * c - k1 * sn
                                    kh[idx + 1] = k1 * c + k0 * sn
                                }
                            }
                        }
                    }
                }
            }
            qkvBuf.withUnsafeBufferPointer { qp in
                attBuf.withUnsafeMutableBufferPointer { ap in
                    attentionSegment(qkv: qp.baseAddress!, segLen: S, into: ap.baseAddress!)
                }
            }
            attBuf.withUnsafeBufferPointer { ap in
                hBuf.withUnsafeMutableBufferPointer { hp in
                    matmul(ly.o, ap.baseAddress!, rows: S, into: hp.baseAddress!, bias: ly.oB)
                }
            }
            let ls1 = ly.ls1!
            for t in 0..<S {
                let off = t * W
                for k in 0..<W { x[off + k] += hBuf[off + k] * ls1[k] }
            }

            x.withUnsafeBufferPointer { xp in
                hBuf.withUnsafeMutableBufferPointer { hp in
                    layerNorm(xp.baseAddress!, w: ly.norm2W, b: ly.norm2B!, rows: S, width: W, eps: eps, into: hp.baseAddress!)
                }
            }
            hBuf.withUnsafeBufferPointer { hp in
                mlpBuf.withUnsafeMutableBufferPointer { mp in
                    matmul(ly.fc1!, hp.baseAddress!, rows: S, into: mp.baseAddress!, bias: ly.fc1B)
                    geluInPlace(mp.baseAddress!, count: S * s.ffPad, tanhApprox: s.flags.contains(.geluTanh))
                }
            }
            mlpBuf.withUnsafeBufferPointer { mp in
                hBuf.withUnsafeMutableBufferPointer { hp in
                    matmul(ly.fc2!, mp.baseAddress!, rows: S, into: hp.baseAddress!, bias: ly.fc2B)
                }
            }
            let ls2 = ly.ls2!
            for t in 0..<S {
                let off = t * W
                for k in 0..<W { x[off + k] += hBuf[off + k] * ls2[k] }
            }
        }

        // Drop CLS token, 2x2 spatial merge -> [outTokens, 4W] -> proj_in -> GELU(erf) -> proj_out
        let outH = gh / ms, outW = gw / ms
        let outTokens = outH * outW
        var merged = [Float](repeating: 0, count: outTokens * s.mergerInDim)
        for bh in 0..<outH {
            for bw in 0..<outW {
                let dstBase = (bh * outW + bw) * s.mergerInDim
                var sub = 0
                for dh in 0..<ms {
                    for dw in 0..<ms {
                        let srcTok = 1 + (bh * ms + dh) * gw + (bw * ms + dw)
                        let srcOff = srcTok * W
                        let dstOff = dstBase + sub * W
                        for k in 0..<W { merged[dstOff + k] = x[srcOff + k] }
                        sub += 1
                    }
                }
            }
        }
        var projH = [Float](repeating: 0, count: outTokens * s.projHidden)
        merged.withUnsafeBufferPointer { mp in
            projH.withUnsafeMutableBufferPointer { php in
                matmul(weights.mergerFc1!, mp.baseAddress!, rows: outTokens, into: php.baseAddress!, bias: weights.mergerFc1B)
                geluInPlace(php.baseAddress!, count: outTokens * s.projHidden, tanhApprox: false)
            }
        }
        var out = [Float](repeating: 0, count: outTokens * s.outWidth)
        projH.withUnsafeBufferPointer { php in
            out.withUnsafeMutableBufferPointer { op in
                matmul(weights.mergerFc2, php.baseAddress!, rows: outTokens, into: op.baseAddress!, bias: weights.mergerFc2B)
            }
        }
        return out
    }

    // MARK: - 2D RoPE table builders (shared by CPU and Metal)

    package static func buildQwenRopeTable(
        gridTHW: [(t: Int, h: Int, w: Int)],
        headDim D: Int,
        mergeSize ms: Int,
        theta: Float
    ) -> [Float] {
        let halfD = D / 2
        let axisPairs = halfD / 2
        var invFreq = [Float](repeating: 0, count: axisPairs)
        for i in 0..<axisPairs {
            invFreq[i] = 1.0 / powf(theta, Float(2 * i) / Float(halfD))
        }
        let totalS = gridTHW.reduce(0) { $0 + $1.t * $1.h * $1.w }
        var table = [Float](repeating: 0, count: totalS * 2 * D)
        var tok = 0
        for g in gridTHW {
            let h = g.h, w = g.w
            var frameRope = [Float](repeating: 0, count: h * w * 2 * D)
            var idx = 0
            for bh in 0..<(h / ms) {
                for bw in 0..<(w / ms) {
                    for dh in 0..<ms {
                        for dw in 0..<ms {
                            let r = Float(bh * ms + dh)
                            let c = Float(bw * ms + dw)
                            let base = idx * 2 * D
                            for i in 0..<axisPairs {
                                let ah = r * invFreq[i]
                                let aw = c * invFreq[i]
                                let ch = cosf(ah), sh = sinf(ah)
                                let cw = cosf(aw), sw = sinf(aw)
                                frameRope[base + i] = ch
                                frameRope[base + axisPairs + i] = cw
                                frameRope[base + halfD + i] = ch
                                frameRope[base + halfD + axisPairs + i] = cw
                                frameRope[base + D + i] = sh
                                frameRope[base + D + axisPairs + i] = sw
                                frameRope[base + D + halfD + i] = sh
                                frameRope[base + D + halfD + axisPairs + i] = sw
                            }
                            idx += 1
                        }
                    }
                }
            }
            for _ in 0..<g.t {
                table.withUnsafeMutableBufferPointer { tp in
                    frameRope.withUnsafeBufferPointer { fp in
                        (tp.baseAddress! + tok * 2 * D).update(from: fp.baseAddress!, count: h * w * 2 * D)
                    }
                }
                tok += h * w
            }
        }
        return table
    }

    package static func buildInkling2RopeTable(gh: Int, gw: Int, headDim D: Int, theta: Float) -> [Float] {
        // Inkling 2 pairwise 2D RoPE: width (x) frequencies first, then height (y), 1-indexed for patches,
        // 0 for CLS, each angle repeated across adjacent pairs (2p, 2p+1).
        let halfD = D / 2
        let axisPairs = halfD / 2
        var invFreq = [Float](repeating: 0, count: axisPairs)
        for i in 0..<axisPairs {
            invFreq[i] = 1.0 / powf(theta, Float(2 * i) / Float(halfD))
        }
        let S = 1 + gh * gw
        var table = [Float](repeating: 0, count: S * 2 * D)
        // CLS token (row 0): cos = 1, sin = 0
        for d in 0..<D { table[d] = 1.0 }
        var tok = 1
        for r in 0..<gh {
            let rf = Float(r + 1)
            for c in 0..<gw {
                let cf = Float(c + 1)
                let base = tok * 2 * D
                for i in 0..<axisPairs {
                    let aw = cf * invFreq[i]
                    let ah = rf * invFreq[i]
                    let cw = cosf(aw), sw = sinf(aw)
                    let ch = cosf(ah), sh = sinf(ah)
                    let wi = 2 * i
                    let hi = 2 * (axisPairs + i)
                    table[base + wi] = cw; table[base + wi + 1] = cw
                    table[base + hi] = ch; table[base + hi + 1] = ch
                    table[base + D + wi] = sw; table[base + D + wi + 1] = sw
                    table[base + D + hi] = sh; table[base + D + hi + 1] = sh
                }
                tok += 1
            }
        }
        return table
    }
}
