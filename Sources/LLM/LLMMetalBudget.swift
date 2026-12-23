#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
#if os(Android)
// Not Foundation on Android: it links ICU into the library. The tokenizer and chat templates use the host's regex
// and JSON there instead.
import FoundationEssentials
#else
import Foundation
#endif

/// What a Metal model of one file keeps in GPU buffers, to check against the GPU's working set before the Metal open.
/// A model that outgrows the working set opens, then fails its first command buffer out of GPU memory, so the check
/// has to come first. The buffers are the weights the model keeps resident, which don't change with the context, and
/// the KV caches and RoPE tables, which do: an attention layer keeps f16 keys and values for every position up to the
/// context, or for a sliding-window layer, the window plus one pass's rows. Most Metal models start their caches small
/// and double them as the conversation grows, and each growth copies the old caches into new ones, so for a moment
/// both are held: that moment, not the final caches alone, has to fit.
package struct LLMMetalBudget: Sendable, Equatable {
    package struct Cache: Sendable, Equatable {
        /// Key and value bytes for one position.
        package let bytesPerPosition: UInt64
        /// The most positions a sliding-window ring holds; nil when the cache holds the whole context.
        package let ring: Int?
    }

    package struct PagedKVProfile: Sendable, Equatable {
        package let fullLayerCount: Int
        package let kvBytesPerPositionPerLayer: UInt64
        package let indexerBytesPerPositionPerLayer: UInt64
        package let pageTokens: Int
        package let minimumHotTokens: Int
    }

    /// The weights the Metal model keeps in GPU buffers.
    package let residentBytes: UInt64
    /// Fixed scratch buffers allocated at open that do not scale with context (for example DFlash-2 drafter scratch).
    package let scratchBytes: UInt64
    package let caches: [Cache]
    package let ropeBytesPerPosition: UInt64
    package let maxPositions: Int
    /// The positions the caches start with before they grow; nil when the model allocates the whole context at open.
    package let growsFrom: Int?
    /// True when the model replaces KV buffers one layer/buffer at a time inside `autoreleasepool` during growth
    /// (so transient peak memory is at most one layer's old cache instead of all layers simultaneously).
    package let growsBufferByBuffer: Bool
    /// Per-position shared scratch buffers (such as `gIdxScores` or non-indexed `gPART`) that grow alongside the
    /// per-layer loop and therefore hold old + new simultaneously even when `growsBufferByBuffer` is true.
    package let sharedGrowthBytesPerPosition: UInt64
    /// Sparse-indexed SSD-paged KV profile for `.hybrid` models when every full-attention layer carries an indexer.
    package let pagedKV: PagedKVProfile?

    /// Minimum free disk headroom left untouched beyond the paged KV backing file.
    package static let pagedKVDiskHeadroom: UInt64 = 10_000_000_000

    /// Room left for the activations, the speculation buffers and the command buffers themselves.
    package static let headroom: UInt64 = 512 * 1_048_576
    /// Extra GPU activation scratch budgeted when the container embeds a vision encoder (`vis.shape`).
    package static let visionScratchBytes: UInt64 = 128 * 1_048_576
    /// The smallest context a model runs at on the GPU when the caller didn't pick one; below it, it leaves Metal.
    package static let minimumContext = 4096
    /// The rows one pass writes at most, a prefill chunk, which a sliding-window ring holds beyond its window.
    static let passRows = 512
    /// The most KV caches a shape may name: layers, or Inkling's layer visits.
    static let maxCaches = 4096
    /// The largest head count, head size, window or position count a shape may name.
    static let maxDimension = 1 << 24
    /// Above this capacity, growing Metal caches step linearly by `linearGrowthStep` instead of doubling, matching
    /// `AntLLMKVDefaults` in the kernels.
    package static let linearGrowthThreshold = 65_536
    package static let linearGrowthStep = 32_768
    /// The positions a growing Metal model's caches start with, the kernels' first KV capacity on this platform.
    #if os(iOS) || os(tvOS) || os(visionOS)
    package static let initialCapacity = 2048
    #else
    package static let initialCapacity = 4096
    #endif

    package init(residentBytes: UInt64, scratchBytes: UInt64 = 0, caches: [Cache], ropeBytesPerPosition: UInt64 = 0,
                 maxPositions: Int, growsFrom: Int? = LLMMetalBudget.initialCapacity,
                 growsBufferByBuffer: Bool = false, sharedGrowthBytesPerPosition: UInt64 = 0,
                 pagedKV: PagedKVProfile? = nil) {
        self.residentBytes = residentBytes
        self.scratchBytes = scratchBytes
        self.caches = caches
        self.ropeBytesPerPosition = ropeBytesPerPosition
        self.maxPositions = maxPositions
        self.growsFrom = growsFrom
        self.growsBufferByBuffer = growsBufferByBuffer
        self.sharedGrowthBytesPerPosition = sharedGrowthBytesPerPosition
        self.pagedKV = pagedKV
    }

    /// The KV cache, growing scratch, and RoPE table bytes at `context` positions.
    package func contextBytes(_ context: Int) -> UInt64 {
        let positions: Int = max(1, context)
        var sum: UInt64 = (ropeBytesPerPosition + sharedGrowthBytesPerPosition) * UInt64(positions)
        for cache in caches {
            let held: Int = cache.ring.map { min(positions, $0) } ?? positions
            sum += cache.bytesPerPosition * UInt64(held)
        }
        return sum
    }

    /// The capacity the caches hold just before their last growth to `context`, doubling from `growsFrom` up to
    /// `linearGrowthThreshold` (65,536) and stepping by `linearGrowthStep` (32,768) above it; nil when they never
    /// grow on the way there.
    package func capacityBeforeLastGrowth(_ context: Int) -> Int? {
        guard let start = growsFrom, start < context else { return nil }
        var cap = max(1, start)
        while cap < Self.linearGrowthThreshold {
            let next = cap * 2
            if next >= context { return cap }
            cap = next
        }
        let steps = (context - 1 - cap) / Self.linearGrowthStep
        return cap + steps * Self.linearGrowthStep
    }

    /// Largest single growing layer's cache bytes at `context` positions (conservative upper bound for
    /// buffer-by-buffer growth, which replaces one K or V buffer at a time inside `autoreleasepool`).
    private func maxSingleGrowingCacheBytes(_ context: Int) -> UInt64 {
        let positions = UInt64(max(1, context))
        var maxLayer: UInt64 = 0
        for cache in caches where cache.ring == nil {
            maxLayer = max(maxLayer, cache.bytesPerPosition * positions)
        }
        return maxLayer
    }

    /// Everything the model needs from the working set at `context`, headroom included. A model whose caches grow
    /// needs the most during the last growth: all old caches simultaneously for whole-array growth, or one layer's
    /// old cache for buffer-by-buffer growth.
    package func neededBytes(context: Int) -> UInt64 {
        let caches: UInt64 = contextBytes(context)
        let replaced: UInt64
        if let prev = capacityBeforeLastGrowth(context) {
            if growsBufferByBuffer {
                replaced = maxSingleGrowingCacheBytes(prev) + sharedGrowthBytesPerPosition * UInt64(max(1, prev))
            } else {
                replaced = contextBytes(prev)
            }
        } else {
            replaced = 0
        }
        return residentBytes + scratchBytes + caches + replaced + Self.headroom
    }

    package func fits(context: Int, workingSet: UInt64) -> Bool {
        workingSet > 0 && neededBytes(context: context) <= workingSet
    }

    /// The context the model runs at on this GPU, or nil when it can't. A context the caller set runs only as set. With
    /// none set, the model runs at `defaultContext` when it fits, or else at the largest 4096-aligned context below it
    /// that fits (not below `minimumContext`, nor below `defaultContext` when that is smaller still).
    package func context(requested: Int?, defaultContext: Int, workingSet: UInt64) -> Int? {
        if let requested {
            let c = max(1, requested)
            return fits(context: c, workingSet: workingSet) ? c : nil
        }
        let target = min(max(1, defaultContext), maxPositions)
        if fits(context: target, workingSet: workingSet) {
            return target
        }
        let floor = min(Self.minimumContext, target)
        guard fits(context: floor, workingSet: workingSet) else { return nil }
        guard let largest = largestFittingContext(below: target, workingSet: workingSet) else {
            return floor
        }
        let step = 4096
        let aligned = (largest / step) * step
        let candidate = max(floor, aligned)
        if fits(context: candidate, workingSet: workingSet) {
            return candidate
        }
        return floor
    }

    /// The largest context below `limit` that fits, to a multiple of 256; nil when not even 256 positions fit.
    package func largestFittingContext(below limit: Int, workingSet: UInt64) -> Int? {
        let upper = min(max(1, limit), maxPositions == .max ? .max : maxPositions + 1)
        var lo = 0
        var hi = (upper - 1) / 256
        while lo < hi {
            let mid = lo + (hi - lo + 1) / 2
            if fits(context: mid * 256, workingSet: workingSet) { lo = mid } else { hi = mid - 1 }
        }
        return lo > 0 ? lo * 256 : nil
    }

    /// Why the model can't run on this GPU at `context`. For a context the caller set, it names the largest one that
    /// fits; for the default, it says that not even `minimumContext` does.
    package func refusal(context: Int, workingSet: UInt64, contextWasSet: Bool) -> String {
        let need = LLMDescriptor.formatMemory(neededBytes(context: context))
        let ws = LLMDescriptor.formatMemory(workingSet)
        let file = LLMDescriptor.formatMemory(residentBytes)
        guard contextWasSet else {
            return "Model file is \(file) and with its smallest context of \(context) tokens needs \(need), more than this GPU's \(ws) Metal working set"
        }
        let largest = largestFittingContext(below: context, workingSet: workingSet)
            .map { "the largest context that fits is \($0) tokens" } ?? "no context fits"
        return "Model file is \(file) and with a context of \(context) tokens needs \(need), more than this GPU's \(ws) Metal working set; \(largest)"
    }

    /// Why the context the caller left unset came out smaller than the target default or cap, for apps and the CLI to show.
    package func cappedNote(context: Int, defaultContext: Int, workingSet: UInt64, isRequestedLimit: Bool = false) -> String {
        let target: String
        if isRequestedLimit {
            target = "the requested limit of \(defaultContext)"
        } else if defaultContext == maxPositions {
            target = "the model's \(defaultContext)-token maximum"
        } else {
            target = "the default \(defaultContext)"
        }
        return "Context is \(context) tokens, not \(target): at \(defaultContext) tokens the model and its context cache need \(LLMDescriptor.formatMemory(neededBytes(context: defaultContext))), more than the \(LLMDescriptor.formatMemory(workingSet)) of available GPU memory"
    }

    /// Disk space required by the temporary SSD backing file at `context` positions for a sparse-indexed paged KV model.
    package func pagedKVDiskBytes(context: Int) -> UInt64 {
        guard let p = pagedKV else { return 0 }
        let c = max(1, context)
        let pages = UInt64((c + p.pageTokens - 1) / p.pageTokens)
        let recordBytes = ((UInt64(p.pageTokens) * p.kvBytesPerPositionPerLayer + 4095) / 4096) * 4096
        return UInt64(p.fullLayerCount) * pages * recordBytes
    }

    /// GPU memory required when running `context` logical positions with `hotTokens` resident per full-attention layer.
    package func pagedNeededGPUBytes(context: Int, hotTokens: Int) -> UInt64 {
        guard let p = pagedKV else { return neededBytes(context: context) }
        let c = UInt64(max(1, context))
        let h = UInt64(max(1, hotTokens))
        let prevCtx = UInt64(capacityBeforeLastGrowth(context) ?? 0)
        let prevHot = UInt64(capacityBeforeLastGrowth(hotTokens) ?? 0)
        var fixedRings: UInt64 = 0
        for cache in caches where cache.ring != nil {
            let held = UInt64(min(Int(c), cache.ring!))
            fixedRings += cache.bytesPerPosition * held
        }
        let fullCount = UInt64(p.fullLayerCount)
        let maxPages = (c + UInt64(p.pageTokens) - 1) / UInt64(p.pageTokens)
        let pageTables = fullCount * maxPages * 4
        let indexerAll = fullCount * p.indexerBytesPerPositionPerLayer * c
        let indexerTransient = p.indexerBytesPerPositionPerLayer * prevCtx
        let sharedScores = sharedGrowthBytesPerPosition * (c + prevCtx)
        let hotPools = fullCount * p.kvBytesPerPositionPerLayer * h
        // HybridMetalModel.ensureKVCapacity reallocates all full-attention layers' pools before
        // syncPagedCacheBuffers() releases the old kCaches/vCaches references, so peak transient
        // memory holds all full layers' previous pools simultaneously.
        let hotTransient = fullCount * p.kvBytesPerPositionPerLayer * prevHot
        return residentBytes + scratchBytes + fixedRings + pageTables
            + indexerAll + indexerTransient + sharedScores + hotPools + hotTransient + Self.headroom
    }

    /// Returns the largest 4096-aligned hot GPU token pool (`< context`) that lets a sparse-indexed `.hybrid` model
    /// run at `context` via SSD-paged KV on this GPU and disk, or `nil` when in-RAM KV already fits, the model does
    /// not support sparse-indexed paging, or GPU memory / free SSD space is insufficient.
    package func pagedHotTokens(forContext targetContext: Int, workingSet: UInt64, freeDiskBytes: UInt64) -> Int? {
        guard let p = pagedKV, workingSet > 0 else { return nil }
        let target = min(max(1, targetContext), maxPositions)
        if fits(context: target, workingSet: workingSet) { return nil }
        let diskNeeded = pagedKVDiskBytes(context: target)
        guard freeDiskBytes >= diskNeeded + Self.pagedKVDiskHeadroom else { return nil }
        let minHot = ((p.minimumHotTokens + 4095) / 4096) * 4096
        guard minHot < target, pagedNeededGPUBytes(context: target, hotTokens: minHot) <= workingSet else {
            return nil
        }
        var lo = minHot / 4096
        var hi = (target - 1) / 4096
        while lo < hi {
            let mid = lo + (hi - lo + 1) / 2
            if pagedNeededGPUBytes(context: target, hotTokens: mid * 4096) <= workingSet {
                lo = mid
            } else {
                hi = mid - 1
            }
        }
        return lo * 4096
    }

    /// Plain-English explanation of SSD-paged context mode for apps, CLI, and Web Chat.
    package func pagedKVNote(context: Int, hotTokens: Int, workingSet: UInt64) -> String {
        func shortTokens(_ n: Int) -> String {
            if n >= 1_048_576 && n % 1_048_576 == 0 { return "\(n / 1_048_576)M" }
            if n >= 1024 { return "\(n / 1024)K" }
            return "\(n)"
        }
        return "Uses up to \(shortTokens(hotTokens)) tokens in \(LLMDescriptor.formatMemory(workingSet)) of available GPU memory, then pages older context to SSD up to \(shortTokens(context)) tokens."
    }

    /// The budget of the model file at `path`, whose Metal model keeps `residentBytes` of it in GPU buffers; nil when
    /// the file's family or shape can't be read.
    package init?(path: String, residentBytes: UInt64) {
        guard let family = AntContainer.header(atPath: path)?.family,
              let shapeBytes = AntContainer.entryBytes(atPath: path, name: "shape"), shapeBytes.count % 4 == 0 else {
            return nil
        }
        // A word past Int's range, possible on a 32-bit platform such as wasm32, gives no budget instead of a trap.
        let shape: [Int] = stride(from: 0, to: shapeBytes.count, by: 4).compactMap { (o: Int) -> Int? in
            let b0: UInt32 = UInt32(shapeBytes[o])
            let b1: UInt32 = UInt32(shapeBytes[o + 1]) << 8
            let b2: UInt32 = UInt32(shapeBytes[o + 2]) << 16
            let b3: UInt32 = UInt32(shapeBytes[o + 3]) << 24
            return Int(exactly: b0 | b1 | b2 | b3)
        }
        guard shape.count == shapeBytes.count / 4 else { return nil }
        let mtp = AntContainer.entryBytes(atPath: path, name: "mtp.enorm") != nil
            || AntContainer.entryBytes(atPath: path, name: "mtp.shape") != nil
        let hasVision = AntContainer.entryBytes(atPath: path, name: "vis.shape") != nil
        var dflashShape: [Int]? = nil
        if family == museGlimmerFamilyID, let dfBytes = AntContainer.entryBytes(atPath: path, name: "dflash.shape") {
            guard dfBytes.count >= 16 * 4, dfBytes.count % 4 == 0 else { return nil }
            let words: [Int] = stride(from: 0, to: 16 * 4, by: 4).compactMap { (o: Int) -> Int? in
                let b0: UInt32 = UInt32(dfBytes[o])
                let b1: UInt32 = UInt32(dfBytes[o + 1]) << 8
                let b2: UInt32 = UInt32(dfBytes[o + 2]) << 16
                let b3: UInt32 = UInt32(dfBytes[o + 3]) << 24
                return Int(exactly: b0 | b1 | b2 | b3)
            }
            guard words.count == 16 else { return nil }
            dflashShape = words
        }
        self.init(family: family, shape: shape, layerTypes: AntContainer.entryBytes(atPath: path, name: "layer_types") ?? [],
                  hasMTP: mtp, hasVision: hasVision, dflashShape: dflashShape, residentBytes: residentBytes)
    }

    /// The budget of a model of container family `family` with these "shape" words and "layer_types" bytes, as its
    /// file holds them; nil for a family without a Metal model here or a shape that names no layers.
    package init?(family: UInt32, shape sh: [Int], layerTypes types: [UInt8], hasMTP: Bool,
                  hasVision: Bool = false, dflashShape: [Int]? = nil, residentBytes: UInt64) {
        func word(_ i: Int) -> Int { i < sh.count ? sh[i] : 0 }
        let layers = word(0)
        // A corrupt shape gets no budget, so the model's own open reports it, rather than this building a cache list
        // of billions of entries first. No published model comes near the bound.
        guard layers > 0, layers <= Self.maxCaches else { return nil }
        // A nonzero layer type marks a full-attention (global) layer in every family that has them.
        func isFull(_ i: Int) -> Bool { i < types.count ? types[i] != 0 : true }
        // Shape words reach the budget before the model's own checks, so one out of range marks the shape corrupt
        // here, rather than overflowing the arithmetic.
        var corrupt = false
        func dim(_ v: Int) -> UInt64 {
            guard v >= 0, v <= Self.maxDimension else { corrupt = true; return 0 }
            return UInt64(v)
        }
        func row(_ kvHeads: Int, _ headDim: Int) -> UInt64 { dim(kvHeads) * dim(headDim) * 2 * 2 }

        var caches: [Cache] = []
        var rope: UInt64 = 0
        var scratchBytes: UInt64 = 0
        var maxPositions = word(3)
        var growsFrom: Int? = Self.initialCapacity
        var growsBufferByBuffer = false
        var sharedGrowthBytesPerPosition: UInt64 = 0
        var pagedKV: PagedKVProfile? = nil
        if family == diffusionGemmaFamilyID {
            // DiffusionGemma allocates its caches for the whole context at open, so they never grow.
            growsFrom = nil
            // shape: layers, width, vocab, maxPositions, heads, slideKVHeads, fullKVHeads, slideHeadDim, fullHeadDim,
            // sharedFF, moeFF, experts, topK, slideWindow, canvasLength, eos
            let window = Int(dim(word(13))), chunk = max(256, Int(dim(word(14))))
            for i in 0..<layers {
                if isFull(i) || window <= 0 {
                    caches.append(Cache(bytesPerPosition: row(word(6), word(8)), ring: nil))
                } else {
                    caches.append(Cache(bytesPerPosition: row(word(5), word(7)), ring: window + chunk))
                }
            }
            rope = (dim(word(7)) + dim(word(8))) * 4
        } else if family == museGlimmerFamilyID {
            // shape: layers, width, vocab, maxPositions, heads, kvHeads, headDim, ropeDims, ff, slideWindow, eos, pad, flags.
            // Sliding layers use fixed FP16 rings of `window + chunk + 64` (defaultPrefillChunk = 576); global NoPE
            // layers grow lazily with Q8_0 (144 B/head = 9/8 B/val) when headDim == 128 && heads == 32 && kvHeads == 2,
            // else FP16. RoPE uses a 256B invFreq buffer on the fly (no per-position table).
            let heads = word(4), kvHeads = word(5), headDim = word(6), window = Int(dim(word(9)))
            let mgChunk = max(Self.passRows, 576)
            let useQ8Global = (headDim == 128 && heads == 32 && kvHeads == 2)
            let globalRow: UInt64 = useQ8Global ? (dim(kvHeads) * 144 * 2) : row(kvHeads, headDim)
            let fp16Row = row(kvHeads, headDim)
            for i in 0..<layers {
                if isFull(i) || window <= 0 {
                    caches.append(Cache(bytesPerPosition: globalRow, ring: nil))
                } else {
                    caches.append(Cache(bytesPerPosition: fp16Row, ring: window + mgChunk + 64))
                }
            }
            if let df = dflashShape {
                // dflash.shape: layers, hidden, heads, kvHeads, headDim, ff, block, nTaps, maskToken, convKernel,
                // convGroup, selRank, selTopK, window, vocab, flags.
                guard df.count >= 16 else { return nil }
                let dfLayers = df[0], dfHidden = dim(df[1]), dfHeads = dim(df[2])
                let dfKVHeads = df[3], dfHeadDim = df[4], dfFF = dim(df[5])
                let dfBlock = df[6], dfNTaps = df[7]
                let dfConvK = df[9], dfConvG = df[10], dfSelRank = df[11], dfSelTopK = df[12]
                let dfWindow = Int(dim(df[13])), dfFlags = df[15]
                let isDF2 = (dfFlags & 1) != 0
                guard dfLayers >= 1, dfLayers <= 8,
                      dfBlock >= 2, dfBlock <= 64,
                      dfNTaps >= 1, dfNTaps <= 64,
                      dfKVHeads > 0, dfHeadDim > 0, dfHeadDim <= 128,
                      (!isDF2 || (dfConvK >= 1 && dfConvK <= dfBlock && dfConvG >= 1 && dfSelRank >= 1 && dfSelTopK >= 1 && dfSelTopK <= 16))
                else { return nil }
                let dfRow = row(dfKVHeads, dfHeadDim)
                let dfRing: Int? = dfWindow > 0 ? dfWindow + mgChunk + 64 : nil
                for _ in 0..<dfLayers {
                    caches.append(Cache(bytesPerPosition: dfRow, ring: dfRing))
                }
                // Match MuseGlimmerMetalModel DFlash-2 scratch buffers (invFreq, gAuxH, gDFCtx*, gDFX..gDFVerifyIn).
                let scChunk = UInt64(max(max(32, dfBlock), min(mgChunk, max(1, maxPositions))))
                let b = UInt64(dfBlock)
                let convRows: UInt64 = isDF2 ? (2 * dim(dfConvK) * (dfHidden / max(1, dim(dfConvG)))) : 4
                let dfKVDim = dim(dfKVHeads) * dim(dfHeadDim)
                let dfQDim = dfHeads * dim(dfHeadDim)
                let maxChunkB = max(scChunk, b)
                var sc: UInt64 = 0
                func addScratch(_ term: UInt64) {
                    let (sum, overflow) = sc.addingReportingOverflow(term)
                    if overflow { corrupt = true } else { sc = sum }
                }
                addScratch((dim(dfHeadDim) / 2) * 4)
                addScratch(scChunk * UInt64(dfNTaps) * dfHidden * 2)  // gAuxH
                addScratch(scChunk * dfHidden * 4)                    // gDFCtx
                addScratch(scChunk * dfHidden * 2)                    // gDFCtxH
                addScratch(b * dfHidden * 4)                          // gDFX
                addScratch(b * dfHidden * 2)                          // gDFHN
                addScratch(b * dfHidden * 2)                          // gDFConvTmpH
                addScratch(b * convRows * 4)                          // gDFDelta
                addScratch(b * dfQDim * 4)                            // gDFQ
                addScratch(maxChunkB * dfKVDim * 4)                   // gDFK
                addScratch(maxChunkB * dfKVDim * 4)                   // gDFV
                addScratch(b * dfQDim * 2)                            // gDFAtt
                addScratch(b * dfFF * 4)                              // gDFGate
                addScratch(b * dfFF * 4)                              // gDFUp
                addScratch(b * dfFF * 2)                              // gDFMLP
                addScratch(b * dfHidden * 4)                          // gDFOut
                addScratch(b * UInt64(max(1, dfSelTopK)) * 4)         // gDFCandIds
                addScratch(b * UInt64(max(1, dfSelTopK)) * 4)         // gDFCandVals
                addScratch(b * UInt64(max(1, dfSelRank)) * 4)         // gDFSelProj
                addScratch(b * 4)                                     // gDFBlockTok
                addScratch(b * 4)                                     // gDFVerifyIn
                scratchBytes = sc
            }
            rope = 0
        } else {
            switch AntLLMFamily(rawValue: family) {
            case .qwen35:
                // shape: layers, width, vocab, maxPositions, heads, kvHeads, headDim, ropeDims, ...
                let r = row(word(5), word(6))
                caches = (0..<layers).filter(isFull).map { _ in Cache(bytesPerPosition: r, ring: nil) }
                if hasMTP { caches.append(Cache(bytesPerPosition: r, ring: nil)) }
                rope = dim(word(7)) * 4
            case .hybrid:
                // shape: layers, width, vocab, maxPositions, tokenizer, hc, hcRank, heads, kvHeads, headDim, ropeDims,
                // linKHeads, linVHeads, linKDim, linVDim, convKernel, experts, topK, expertFF, sharedFF,
                // idxHeads, idxDim, idxBudget, idxGroup, ...
                // HybridMetalModel stores K and V in Q8 (`kvHeads * (headDim + (headDim >> 5) * 2)` per tensor),
                // grows buffer-by-buffer inside autoreleasepool, and computes RoPE on the fly (fixed 256B buffer).
                let heads = dim(word(7)), kvHeads = dim(word(8)), headDim = dim(word(9))
                let q8HalfRow = kvHeads * (headDim + (headDim >> 5) * 2)
                let q8Row = q8HalfRow * 2
                let idxHeads = word(20), d = dim(word(21)), idxBudget = word(22), g = dim(word(23))
                let idxPerPos: UInt64
                if idxHeads > 0 && d > 0 && g > 0 {
                    let idxScaleBlocks = max(1, d >> 5)
                    idxPerPos = (d + idxScaleBlocks * 2 + g - 1) / g
                    // Growing gIdxScores: min(max(chunk, 4), 64) * ceil(cap / idxGroup) * 4 = 256 / idxGroup B/pos.
                    sharedGrowthBytesPerPosition = (256 + g - 1) / g
                } else {
                    idxPerPos = 0
                    // Non-indexed hybrid models grow gPART proportionally to context: 4 * heads * (cap/32) * (headDim + 4) * 4.
                    sharedGrowthBytesPerPosition = (heads * (headDim + 4) + 1) / 2
                }
                let fullCount = (0..<layers).filter(isFull).count
                let gdnCount = layers - fullCount
                caches = (0..<fullCount).map { _ in Cache(bytesPerPosition: q8Row + idxPerPos, ring: nil) }
                if idxHeads > 0 && d > 0 && g > 0 && idxBudget > 0 && fullCount > 0 {
                    let pageTokens = 32
                    let budgetG = max(1, idxBudget / Int(g))
                    let minHotPages = max(4, max(budgetG + 2, (idxBudget + Int(g) + pageTokens - 1) / pageTokens + 2))
                    pagedKV = PagedKVProfile(
                        fullLayerCount: fullCount,
                        kvBytesPerPositionPerLayer: q8Row,
                        indexerBytesPerPositionPerLayer: idxPerPos,
                        pageTokens: pageTokens,
                        minimumHotTokens: minHotPages * pageTokens
                    )
                }
                // HybridMetalModel keeps a fixed 4096-slot FP16 sliding ring for the MTP draft head (8 MiB).
                if hasMTP { caches.append(Cache(bytesPerPosition: row(word(8), word(9)), ring: 4096)) }
                // Persistent GDN conv + delta recurrent state across non-full layers, plus 3 MTP snapshots when enabled.
                let linKHeads = dim(word(11)), linVHeads = dim(word(12))
                let linKDim = dim(word(13)), linVDim = dim(word(14)), convK = dim(word(15))
                let (kProd, oK1) = linKHeads.multipliedReportingOverflow(by: linKDim)
                let (kTwo, oK2) = kProd.multipliedReportingOverflow(by: 2)
                let (vProd, oV1) = linVHeads.multipliedReportingOverflow(by: linVDim)
                let (qkvr, oQkv) = kTwo.addingReportingOverflow(vProd)
                let (convRows, oC1) = (convK > 1 ? convK - 1 : 0).multipliedReportingOverflow(by: qkvr)
                let (convBytes, oC2) = convRows.multipliedReportingOverflow(by: 4)
                let (deltaStep1, oD1) = linVHeads.multipliedReportingOverflow(by: linKDim)
                let (deltaStep2, oD2) = deltaStep1.multipliedReportingOverflow(by: linVDim)
                let (deltaBytes, oD3) = deltaStep2.multipliedReportingOverflow(by: 4)
                let (perLayerState, oSum) = convBytes.addingReportingOverflow(deltaBytes)
                let stateCopies: UInt64 = hasMTP ? 4 : 1
                let (statePerCopy, o1) = UInt64(gdnCount).multipliedReportingOverflow(by: perLayerState)
                let (totalState, o2) = statePerCopy.multipliedReportingOverflow(by: stateCopies)
                if oK1 || oK2 || oV1 || oQkv || oC1 || oC2 || oD1 || oD2 || oD3 || oSum || o1 || o2 {
                    corrupt = true
                } else {
                    scratchBytes = totalState
                }
                rope = 0
                growsBufferByBuffer = true
            case .inkling:
                // shape: layers, width, vocabPad, vocabUnpad, maxPositions, heads, kvHeads, headDim, ..., coreStart (16),
                // coreEnd (17), numPasses (18). Every visit of a layer keeps its own cache of the whole context.
                maxPositions = word(4)
                // InklingWeights' own checks, which a file passes before its model opens.
                let coreStart = word(16), coreEnd = word(17), passes = word(18)
                guard coreStart <= coreEnd, coreEnd <= layers, passes >= 1, passes <= Self.maxCaches else { return nil }
                let visits = layers + (passes - 1) * (coreEnd - coreStart)
                guard visits <= Self.maxCaches else { return nil }
                let r = row(word(6), word(7))
                caches = (0..<visits).map { _ in Cache(bytesPerPosition: r, ring: nil) }
                if hasMTP { caches.append(Cache(bytesPerPosition: r, ring: nil)) }
            case .gemma4:
                // shape: layers, width, vocab, maxPositions, heads, kvHeads, slideHeadDim, globalHeadDim, ff,
                // doubleWide, numKVShared, slideWindow, ... Layers past the first shared one reuse earlier caches.
                let window = word(11), owners = max(0, layers - word(10))
                for i in 0..<owners {
                    if isFull(i) || window <= 0 {
                        caches.append(Cache(bytesPerPosition: row(word(5), word(7)), ring: nil))
                    } else {
                        caches.append(Cache(bytesPerPosition: row(word(5), word(6)), ring: window + Self.passRows))
                    }
                }
                rope = (dim(word(6)) + dim(word(7))) * 4
            case .dense:
                // shape: layers, width, vocab, maxPositions, heads, kvHeads, headDim, ropeDims, ...
                let r = row(word(5), word(6))
                caches = (0..<layers).map { _ in Cache(bytesPerPosition: r, ring: nil) }
                rope = dim(word(7)) * 4
            case .gptoss:
                // shape: layers, width, vocab, maxPositions, heads, kvHeads, headDim, ff, experts, topK, slideWindow, ...
                let r = row(word(5), word(6)), window = word(10)
                caches = (0..<layers).map { i in
                    Cache(bytesPerPosition: r, ring: (isFull(i) || window <= 0) ? nil : window + Self.passRows)
                }
                rope = dim(word(6)) * 4
            default:
                return nil
            }
        }
        if hasVision {
            let (sum, overflow) = scratchBytes.addingReportingOverflow(Self.visionScratchBytes)
            if overflow { corrupt = true } else { scratchBytes = sum }
        }
        // Past 4GiB of cache a position, a shape is corrupt; below it, the budget's sums at any context fit UInt64.
        let perPosition = caches.reduce(UInt64(0)) { $0 + $1.bytesPerPosition } + rope + sharedGrowthBytesPerPosition
        guard maxPositions > 0, dim(maxPositions) > 0, !corrupt, perPosition <= 1 << 32, scratchBytes <= 1 << 36 else { return nil }
        self.init(residentBytes: residentBytes, scratchBytes: scratchBytes, caches: caches, ropeBytesPerPosition: rope,
                  maxPositions: maxPositions, growsFrom: growsFrom, growsBufferByBuffer: growsBufferByBuffer,
                  sharedGrowthBytesPerPosition: sharedGrowthBytesPerPosition, pagedKV: pagedKV)
    }
}
#endif
