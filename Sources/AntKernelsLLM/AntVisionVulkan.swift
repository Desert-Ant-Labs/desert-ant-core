#if canImport(CAntGPU)
import AntKernels
import CAntGPU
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

/// Vulkan GPU vision encoder for dynamic-resolution LLM vision towers (family 0x800000E6: qwen_vl, inkling2).
/// Uploads all transformer and merger linear layers via `al_upload_mat_mm4` (batched `llm_mm4` SPIR-V for Q8/NL4,
/// `llm_mv` for F16/F32) and runs LayerNorm, 2D RoPE, and bidirectional attention using CAntKernels/vit.c.
public final class AntVisionVulkan: @unchecked Sendable {
    public let weights: AntVisionWeights
    public let deviceName: String
    private let ctx: OpaquePointer
    private let pool: Pool
    private let threads: Int

    private struct LayerMats {
        let qkv: OpaquePointer
        let o: OpaquePointer
        let fc1: OpaquePointer
        let fc2: OpaquePointer
    }

    private let layers: [LayerMats]
    private let mergerFc1: OpaquePointer?
    private let mergerFc2: OpaquePointer

    public convenience init(path: String, deviceIndex: Int = -1, threads: Int = 0) throws {
        try self.init(weights: try AntVisionWeights(path: path), deviceIndex: deviceIndex, threads: threads)
    }

    public init(weights: AntVisionWeights, deviceIndex: Int = -1, threads: Int = 0) throws {
        guard weights.shape.arch == .qwenVL || weights.shape.arch == .inkling2 else {
            throw AntKernelsError.format("AntVisionVulkan currently supports qwen_vl and inkling2, got \(weights.shape.arch)")
        }
        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)
        guard let c = al_open(Int32(deviceIndex), &code, &err, Int32(err.count)) else {
            let msg = String(decoding: err.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            throw AntKernelsError.format("AntVisionVulkan could not open Vulkan device (\(code)): \(msg)")
        }
        self.ctx = c
        self.weights = weights
        self.deviceName = String(cString: al_device_name(c))
        let n = threads > 0 ? threads : max(1, Int(ant_cpu_big_cores()))
        self.pool = Pool(threads: n)
        self.threads = pool.threads

        func matKindCode(_ k: AntLLMQuant) throws -> Int32 {
            switch k {
            case .q4: return 0
            case .q8: return 1
            case .f16: return 2
            case .f32: return 3
            case .nl4: return 5
            default:
                throw AntKernelsError.format("AntVisionVulkan unsupported matrix quant \(k)")
            }
        }
        func matByteSizes(_ m: AntLLMMatrix) -> (codes: Int, scales: Int) {
            switch m.kind {
            case .q8: return (m.rows * m.cols, m.rows * (m.cols / 32) * 2)
            case .nl4, .q4: return (m.rows * m.cols / 2, m.rows * (m.cols / 32) * 2)
            case .f16: return (m.rows * m.cols * 2, 0)
            case .f32: return (m.rows * m.cols * 4, 0)
            default: return (0, 0)
            }
        }
        func upload(_ m: AntLLMMatrix) throws -> OpaquePointer {
            let k = try matKindCode(m.kind)
            let sz = matByteSizes(m)
            var ucode: Int32 = 0
            guard let ptr = al_upload_mat_mm4(
                c, k, Int32(m.rows), Int32(m.cols),
                m.codes, sz.codes,
                m.scales, sz.scales,
                nil, 0,
                1.0, &ucode
            ) else {
                throw AntKernelsError.format("AntVisionVulkan failed to upload \(m.name) (\(ucode))")
            }
            return ptr
        }

        var uploadedLayers: [LayerMats] = []
        uploadedLayers.reserveCapacity(weights.layers.count)
        var mf1: OpaquePointer?
        do {
            for ly in weights.layers {
                guard let fc1 = ly.fc1, let fc2 = ly.fc2 else {
                    throw AntKernelsError.format("AntVisionVulkan expects standard MLP (fc1/fc2)")
                }
                let qkv = try upload(ly.qkv)
                let o: OpaquePointer
                do { o = try upload(ly.o) } catch { al_free_mat(c, qkv); throw error }
                let u1: OpaquePointer
                do { u1 = try upload(fc1) } catch { al_free_mat(c, qkv); al_free_mat(c, o); throw error }
                let u2: OpaquePointer
                do { u2 = try upload(fc2) } catch { al_free_mat(c, qkv); al_free_mat(c, o); al_free_mat(c, u1); throw error }
                uploadedLayers.append(LayerMats(qkv: qkv, o: o, fc1: u1, fc2: u2))
            }
            mf1 = try weights.mergerFc1.map { try upload($0) }
            let mf2 = try upload(weights.mergerFc2)
            self.layers = uploadedLayers
            self.mergerFc1 = mf1
            self.mergerFc2 = mf2
        } catch {
            if let mf1 { al_free_mat(c, mf1) }
            for lm in uploadedLayers {
                al_free_mat(c, lm.qkv)
                al_free_mat(c, lm.o)
                al_free_mat(c, lm.fc1)
                al_free_mat(c, lm.fc2)
            }
            al_close(c)
            throw error
        }
    }

    deinit {
        for lm in layers {
            al_free_mat(ctx, lm.qkv)
            al_free_mat(ctx, lm.o)
            al_free_mat(ctx, lm.fc1)
            al_free_mat(ctx, lm.fc2)
        }
        if let mf1 = mergerFc1 { al_free_mat(ctx, mf1) }
        al_free_mat(ctx, mergerFc2)
        al_close(ctx)
    }

    // MARK: - Primitives

    private func matmulGPU(
        _ mat: OpaquePointer,
        rows R: Int,
        x: UnsafePointer<Float>,
        tokens n: Int,
        into y: UnsafeMutablePointer<Float>,
        bias: UnsafePointer<Float>? = nil
    ) throws {
        let st = al_matmul_uploaded(ctx, mat, x, Int32(n), y, 0)
        guard st == AG_OK else {
            throw AntKernelsError.format("AntVisionVulkan matmul failed (\(st))")
        }
        if let b = bias {
            pool.parallelFor(n) { t0, t1 in
                for t in t0..<t1 {
                    let row = y + t * R
                    for r in 0..<R { row[r] += b[r] }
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
                let v = buf[i]
                buf[i] = 0.5 * v * (1.0 + tanhf(k * (v + 0.044715 * v * v * v)))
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
                        ant_vit_attention_pack(
                            qkv, Int32(segLen), Int32(W), Int32(H),
                            kpp.baseAddress!, vpp.baseAddress!, Int32(hd)
                        )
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
                        ant_vit_attention(
                            qkv, Int32(segLen), Int32(W), Int32(H),
                            kpp.baseAddress!, vpp.baseAddress!, scale, work, out,
                            Int32(hd), Int32(i0), Int32(i1)
                        )
                    }
                }
            }
        }
    }

    private func patchEmbed(_ pixelValues: [Float], totalPatches N: Int, into out: inout [Float]) {
        let s = weights.shape
        let W = s.width
        let C = s.patchCols
        let isF16 = weights.patchIsF16
        let pwRaw = weights.patchW
        let bias = weights.patchB
        out.withUnsafeMutableBufferPointer { op in
            pixelValues.withUnsafeBufferPointer { pp in
                let dst = op.baseAddress!
                let src = pp.baseAddress!
                pool.parallelFor(N) { a, b in
                    if isF16 {
                        let w16 = pwRaw.assumingMemoryBound(to: UInt16.self)
                        for n in a..<b {
                            let xr = src + n * C
                            let yr = dst + n * W
                            for r in 0..<W {
                                let wr = w16 + r * C
                                var acc: Float = bias != nil ? bias![r] : 0
                                for c in 0..<C { acc = fmaf(xr[c], ant_half(wr[c]), acc) }
                                yr[r] = acc
                            }
                        }
                    } else {
                        let w32 = pwRaw.assumingMemoryBound(to: Float.self)
                        for n in a..<b {
                            let xr = src + n * C
                            let yr = dst + n * W
                            for r in 0..<W {
                                let wr = w32 + r * C
                                var acc: Float = bias != nil ? bias![r] : 0
                                for c in 0..<C { acc = fmaf(xr[c], wr[c], acc) }
                                yr[r] = acc
                            }
                        }
                    }
                }
            }
        }
    }

    @inline(__always)
    private func readPosRow(_ idx: Int, into dst: UnsafeMutablePointer<Float>, width W: Int) {
        if weights.posIsF16 {
            let p16 = weights.posEmbed!.assumingMemoryBound(to: UInt16.self) + idx * W
            for d in 0..<W { dst[d] = ant_half(p16[d]) }
        } else {
            let p32 = weights.posEmbed!.assumingMemoryBound(to: Float.self) + idx * W
            memcpy(dst, p32, W * 4)
        }
    }

    private func addBilinearPosEmbed(
        into x: inout [Float],
        patchOffset: Int,
        gridH: Int,
        gridW: Int,
        blockMajor: Bool,
        alignCorners: Bool
    ) {
        let s = weights.shape
        let W = s.width
        let gH = s.posGridH
        let gW = s.posGridW
        let ms = s.spatialMergeSize
        var r00 = [Float](repeating: 0, count: W)
        var r01 = [Float](repeating: 0, count: W)
        var r10 = [Float](repeating: 0, count: W)
        var r11 = [Float](repeating: 0, count: W)

        x.withUnsafeMutableBufferPointer { xp in
            let base = xp.baseAddress!
            for hi in 0..<gridH {
                let fy: Float
                if alignCorners {
                    fy = gridH > 1 ? Float(hi) * Float(gH - 1) / Float(gridH - 1) : 0
                } else {
                    fy = min(Float(gH - 1), max(0, (Float(hi) + 0.5) * Float(gH) / Float(gridH) - 0.5))
                }
                let y0 = min(Int(floorf(fy)), gH - 1)
                let y1 = min(y0 + 1, gH - 1)
                let dy = fy - Float(y0)
                for wi in 0..<gridW {
                    let fx: Float
                    if alignCorners {
                        fx = gridW > 1 ? Float(wi) * Float(gW - 1) / Float(gridW - 1) : 0
                    } else {
                        fx = min(Float(gW - 1), max(0, (Float(wi) + 0.5) * Float(gW) / Float(gridW) - 0.5))
                    }
                    let x0 = min(Int(floorf(fx)), gW - 1)
                    let x1 = min(x0 + 1, gW - 1)
                    let dx = fx - Float(x0)

                    let w00 = (1 - dy) * (1 - dx)
                    let w01 = (1 - dy) * dx
                    let w10 = dy * (1 - dx)
                    let w11 = dy * dx

                    readPosRow(y0 * gW + x0, into: &r00, width: W)
                    readPosRow(y0 * gW + x1, into: &r01, width: W)
                    readPosRow(y1 * gW + x0, into: &r10, width: W)
                    readPosRow(y1 * gW + x1, into: &r11, width: W)

                    let idx: Int
                    if blockMajor {
                        let bh = hi / ms, dh = hi % ms
                        let bw = wi / ms, dw = wi % ms
                        idx = (((bh * (gridW / ms) + bw) * ms + dh) * ms + dw)
                    } else {
                        idx = hi * gridW + wi
                    }
                    let dst = base + (patchOffset + idx) * W
                    for d in 0..<W {
                        dst[d] += w00 * r00[d] + w01 * r01[d] + w10 * r10[d] + w11 * r11[d]
                    }
                }
            }
        }
    }

    private func build2DRoPE(coords: [(h: Int, w: Int)], headDim D: Int, theta: Float, widthFirst: Bool) -> [Float] {
        let N = coords.count
        let halfD = D / 2
        let qtr = halfD / 2
        var invFreq = [Float](repeating: 0, count: qtr)
        for i in 0..<qtr {
            invFreq[i] = 1.0 / powf(theta, Float(2 * i) / Float(halfD))
        }
        var table = [Float](repeating: 0, count: N * D)
        for n in 0..<N {
            let a0 = widthFirst ? Float(coords[n].w) : Float(coords[n].h)
            let a1 = widthFirst ? Float(coords[n].h) : Float(coords[n].w)
            let base = n * D
            for i in 0..<qtr {
                let t0 = a0 * invFreq[i]
                let t1 = a1 * invFreq[i]
                table[base + i] = cosf(t0)
                table[base + qtr + i] = cosf(t1)
                table[base + halfD + i] = sinf(t0)
                table[base + halfD + qtr + i] = sinf(t1)
            }
        }
        return table
    }

    private func runBlocks(
        x: inout [Float],
        totalTokens N: Int,
        segments: [(start: Int, len: Int)],
        ropeTable: [Float],
        pairwiseRope: Bool
    ) throws {
        let s = weights.shape
        let W = s.width
        let H = s.heads
        let D = s.headDim
        let ffPad = s.ffPad
        let eps = weights.scalars.normEps
        let geluTanh = s.flags.contains(.geluTanh)
        let zeroBias = [Float](repeating: 0, count: W)

        var normBuf = [Float](repeating: 0, count: N * W)
        var qkvBuf = [Float](repeating: 0, count: N * 3 * W)
        var attnOut = [Float](repeating: 0, count: N * W)
        var projBuf = [Float](repeating: 0, count: N * W)
        var mlpBuf = [Float](repeating: 0, count: N * ffPad)

        for (li, ly) in weights.layers.enumerated() {
            let lm = layers[li]
            x.withUnsafeBufferPointer { xp in
                normBuf.withUnsafeMutableBufferPointer { np in
                    zeroBias.withUnsafeBufferPointer { zp in
                        layerNorm(
                            xp.baseAddress!, w: ly.norm1W, b: ly.norm1B ?? zp.baseAddress!,
                            rows: N, width: W, eps: eps, into: np.baseAddress!
                        )
                    }
                }
            }
            try normBuf.withUnsafeBufferPointer { np in
                try qkvBuf.withUnsafeMutableBufferPointer { qp in
                    try matmulGPU(lm.qkv, rows: 3 * W, x: np.baseAddress!, tokens: N, into: qp.baseAddress!, bias: ly.qkvB)
                }
            }

            qkvBuf.withUnsafeMutableBufferPointer { qp in
                ropeTable.withUnsafeBufferPointer { rp in
                    let base = qp.baseAddress!
                    let rope = rp.baseAddress!
                    let halfD = D / 2
                    pool.parallelFor(N) { n0, n1 in
                        for n in n0..<n1 {
                            let qRow = base + n * 3 * W
                            let kRow = qRow + W
                            let cPtr = rope + n * D
                            let sPtr = cPtr + halfD
                            for h in 0..<H {
                                let qh = qRow + h * D
                                let kh = kRow + h * D
                                for d in 0..<halfD {
                                    let c = cPtr[d], sn = sPtr[d]
                                    if pairwiseRope {
                                        let p = 2 * d
                                        let q0 = qh[p], q1 = qh[p + 1]
                                        qh[p] = q0 * c - q1 * sn
                                        qh[p + 1] = q1 * c + q0 * sn
                                        let k0 = kh[p], k1 = kh[p + 1]
                                        kh[p] = k0 * c - k1 * sn
                                        kh[p + 1] = k1 * c + k0 * sn
                                    } else {
                                        let q0 = qh[d], q1 = qh[d + halfD]
                                        qh[d] = q0 * c - q1 * sn
                                        qh[d + halfD] = q1 * c + q0 * sn
                                        let k0 = kh[d], k1 = kh[d + halfD]
                                        kh[d] = k0 * c - k1 * sn
                                        kh[d + halfD] = k1 * c + k0 * sn
                                    }
                                }
                            }
                        }
                    }
                }
            }

            qkvBuf.withUnsafeBufferPointer { qp in
                attnOut.withUnsafeMutableBufferPointer { ap in
                    for seg in segments {
                        let segQkv = qp.baseAddress! + seg.start * 3 * W
                        let segOut = ap.baseAddress! + seg.start * W
                        attentionSegment(qkv: segQkv, segLen: seg.len, into: segOut)
                    }
                }
            }

            try attnOut.withUnsafeBufferPointer { ap in
                try projBuf.withUnsafeMutableBufferPointer { pp in
                    try matmulGPU(lm.o, rows: W, x: ap.baseAddress!, tokens: N, into: pp.baseAddress!, bias: ly.oB)
                }
            }
            if let ls1 = ly.ls1 {
                for n in 0..<N {
                    let off = n * W
                    for d in 0..<W { x[off + d] += projBuf[off + d] * ls1[d] }
                }
            } else {
                for i in 0..<(N * W) { x[i] += projBuf[i] }
            }

            x.withUnsafeBufferPointer { xp in
                normBuf.withUnsafeMutableBufferPointer { np in
                    zeroBias.withUnsafeBufferPointer { zp in
                        layerNorm(
                            xp.baseAddress!, w: ly.norm2W, b: ly.norm2B ?? zp.baseAddress!,
                            rows: N, width: W, eps: eps, into: np.baseAddress!
                        )
                    }
                }
            }
            try normBuf.withUnsafeBufferPointer { np in
                try mlpBuf.withUnsafeMutableBufferPointer { mp in
                    try matmulGPU(lm.fc1, rows: ffPad, x: np.baseAddress!, tokens: N, into: mp.baseAddress!, bias: ly.fc1B)
                }
            }
            mlpBuf.withUnsafeMutableBufferPointer { mp in
                geluInPlace(mp.baseAddress!, count: N * ffPad, tanhApprox: geluTanh)
            }
            try mlpBuf.withUnsafeBufferPointer { mp in
                try projBuf.withUnsafeMutableBufferPointer { pp in
                    try matmulGPU(lm.fc2, rows: W, x: mp.baseAddress!, tokens: N, into: pp.baseAddress!, bias: ly.fc2B)
                }
            }
            if let ls2 = ly.ls2 {
                for n in 0..<N {
                    let off = n * W
                    for d in 0..<W { x[off + d] += projBuf[off + d] * ls2[d] }
                }
            } else {
                for i in 0..<(N * W) { x[i] += projBuf[i] }
            }
        }
    }

    // MARK: - Public entry points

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

    public func encodeQwen(pixelValues: [Float], gridTHW: [(t: Int, h: Int, w: Int)]) throws -> [Float] {
        let s = weights.shape
        guard s.arch == .qwenVL else { throw AntKernelsError.format("expected qwen_vl vision weights") }
        let W = s.width
        let ms = s.spatialMergeSize
        var totalPatches = 0
        for g in gridTHW {
            guard g.t > 0, g.h > 0, g.w > 0, g.h % ms == 0, g.w % ms == 0 else {
                throw AntKernelsError.format("grid (\(g.t),\(g.h),\(g.w)) not divisible by merge \(ms)")
            }
            totalPatches += g.t * g.h * g.w
        }
        guard pixelValues.count == totalPatches * s.patchCols else {
            throw AntKernelsError.format("pixelValues count \(pixelValues.count) != \(totalPatches * s.patchCols)")
        }

        var x = [Float](repeating: 0, count: totalPatches * W)
        patchEmbed(pixelValues, totalPatches: totalPatches, into: &x)

        var coords: [(h: Int, w: Int)] = []
        coords.reserveCapacity(totalPatches)
        var segments: [(start: Int, len: Int)] = []
        var offset = 0
        for g in gridTHW {
            let bhCount = g.h / ms, bwCount = g.w / ms
            for _ in 0..<g.t {
                addBilinearPosEmbed(into: &x, patchOffset: offset, gridH: g.h, gridW: g.w, blockMajor: true, alignCorners: true)
                segments.append((start: offset, len: g.h * g.w))
                for bh in 0..<bhCount {
                    for bw in 0..<bwCount {
                        for dh in 0..<ms {
                            for dw in 0..<ms {
                                coords.append((h: bh * ms + dh, w: bw * ms + dw))
                            }
                        }
                    }
                }
                offset += g.h * g.w
            }
        }

        let rope = build2DRoPE(coords: coords, headDim: s.headDim, theta: weights.scalars.ropeTheta, widthFirst: false)
        try runBlocks(x: &x, totalTokens: totalPatches, segments: segments, ropeTable: rope, pairwiseRope: false)

        if let mw = weights.mergerNormW, let mb = weights.mergerNormB {
            var normed = [Float](repeating: 0, count: totalPatches * W)
            x.withUnsafeBufferPointer { xp in
                normed.withUnsafeMutableBufferPointer { np in
                    layerNorm(xp.baseAddress!, w: mw, b: mb, rows: totalPatches, width: W, eps: weights.scalars.normEps, into: np.baseAddress!)
                }
            }
            x = normed
        }

        let mergedTokens = totalPatches / (ms * ms)
        let projHidden = s.projHidden
        var h1 = [Float](repeating: 0, count: mergedTokens * projHidden)
        try x.withUnsafeBufferPointer { xp in
            try h1.withUnsafeMutableBufferPointer { h1p in
                try matmulGPU(mergerFc1!, rows: projHidden, x: xp.baseAddress!, tokens: mergedTokens, into: h1p.baseAddress!, bias: weights.mergerFc1B)
            }
        }
        h1.withUnsafeMutableBufferPointer { h1p in
            geluInPlace(h1p.baseAddress!, count: mergedTokens * projHidden, tanhApprox: false)
        }
        var out = [Float](repeating: 0, count: mergedTokens * s.outWidth)
        try h1.withUnsafeBufferPointer { h1p in
            try out.withUnsafeMutableBufferPointer { op in
                try matmulGPU(mergerFc2, rows: s.outWidth, x: h1p.baseAddress!, tokens: mergedTokens, into: op.baseAddress!, bias: weights.mergerFc2B)
            }
        }
        return out
    }

    public func encodeInkling2(pixelValues: [Float], gridHW: (h: Int, w: Int)) throws -> [Float] {
        let s = weights.shape
        guard s.arch == .inkling2 else { throw AntKernelsError.format("expected inkling2 vision weights") }
        let W = s.width
        let ms = s.spatialMergeSize
        guard gridHW.h > 0, gridHW.w > 0, gridHW.h % ms == 0, gridHW.w % ms == 0 else {
            throw AntKernelsError.format("Inkling 2 grid (\(gridHW.h),\(gridHW.w)) not divisible by merge \(ms)")
        }
        let nPatches = gridHW.h * gridHW.w
        guard pixelValues.count == nPatches * s.patchCols else {
            throw AntKernelsError.format("pixelValues count \(pixelValues.count) != \(nPatches * s.patchCols)")
        }

        var patches = [Float](repeating: 0, count: nPatches * W)
        patchEmbed(pixelValues, totalPatches: nPatches, into: &patches)
        addBilinearPosEmbed(into: &patches, patchOffset: 0, gridH: gridHW.h, gridW: gridHW.w, blockMajor: false, alignCorners: false)

        let N = nPatches + 1
        var x = [Float](repeating: 0, count: N * W)
        if let cls = weights.clsEmbed, let clsPos = weights.clsPosEmbed {
            for d in 0..<W { x[d] = cls[d] + clsPos[d] }
        }
        patches.withUnsafeBufferPointer { pp in
            x.withUnsafeMutableBufferPointer { xp in
                _ = memcpy(xp.baseAddress! + W, pp.baseAddress!, nPatches * W * 4)
            }
        }

        if let lnW = weights.lnPreW, let lnB = weights.lnPreB {
            var normed = [Float](repeating: 0, count: N * W)
            x.withUnsafeBufferPointer { xp in
                normed.withUnsafeMutableBufferPointer { np in
                    layerNorm(xp.baseAddress!, w: lnW, b: lnB, rows: N, width: W, eps: weights.scalars.normEps, into: np.baseAddress!)
                }
            }
            x = normed
        }

        var coords: [(h: Int, w: Int)] = [(h: 0, w: 0)]
        coords.reserveCapacity(N)
        for hi in 0..<gridHW.h {
            for wi in 0..<gridHW.w {
                coords.append((h: hi + 1, w: wi + 1))
            }
        }
        let rope = build2DRoPE(coords: coords, headDim: s.headDim, theta: weights.scalars.ropeTheta, widthFirst: true)
        try runBlocks(x: &x, totalTokens: N, segments: [(start: 0, len: N)], ropeTable: rope, pairwiseRope: true)

        let bhCount = gridHW.h / ms
        let bwCount = gridHW.w / ms
        let mergedTokens = bhCount * bwCount
        let projInDim = W * ms * ms
        var merged = [Float](repeating: 0, count: mergedTokens * projInDim)
        x.withUnsafeBufferPointer { xp in
            merged.withUnsafeMutableBufferPointer { mp in
                let src = xp.baseAddress! + W
                let dst = mp.baseAddress!
                var mIdx = 0
                for bh in 0..<bhCount {
                    for bw in 0..<bwCount {
                        var sub = 0
                        for dh in 0..<ms {
                            for dw in 0..<ms {
                                let pIdx = (bh * ms + dh) * gridHW.w + (bw * ms + dw)
                                memcpy(dst + mIdx * projInDim + sub * W, src + pIdx * W, W * 4)
                                sub += 1
                            }
                        }
                        mIdx += 1
                    }
                }
            }
        }

        var h1 = [Float](repeating: 0, count: mergedTokens * s.projHidden)
        try merged.withUnsafeBufferPointer { mp in
            try h1.withUnsafeMutableBufferPointer { h1p in
                try matmulGPU(mergerFc1!, rows: s.projHidden, x: mp.baseAddress!, tokens: mergedTokens, into: h1p.baseAddress!, bias: weights.mergerFc1B)
            }
        }
        h1.withUnsafeMutableBufferPointer { h1p in
            geluInPlace(h1p.baseAddress!, count: mergedTokens * s.projHidden, tanhApprox: false)
        }
        var out = [Float](repeating: 0, count: mergedTokens * s.outWidth)
        try h1.withUnsafeBufferPointer { h1p in
            try out.withUnsafeMutableBufferPointer { op in
                try matmulGPU(mergerFc2, rows: s.outWidth, x: h1p.baseAddress!, tokens: mergedTokens, into: op.baseAddress!, bias: weights.mergerFc2B)
            }
        }
        return out
    }
}
#endif
