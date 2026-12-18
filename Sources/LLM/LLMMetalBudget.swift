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

    /// The weights the Metal model keeps in GPU buffers.
    package let residentBytes: UInt64
    package let caches: [Cache]
    package let ropeBytesPerPosition: UInt64
    package let maxPositions: Int
    /// The positions the caches start with before they grow; nil when the model allocates the whole context at open.
    package let growsFrom: Int?

    /// Room left for the activations, the speculation buffers and the command buffers themselves.
    package static let headroom: UInt64 = 512 * 1_048_576
    /// The smallest context a model runs at on the GPU when the caller didn't pick one; below it, it leaves Metal.
    package static let minimumContext = 4096
    /// The rows one pass writes at most, a prefill chunk, which a sliding-window ring holds beyond its window.
    static let passRows = 512
    /// The most KV caches a shape may name: layers, or Inkling's layer visits.
    static let maxCaches = 4096
    /// The largest head count, head size, window or position count a shape may name.
    static let maxDimension = 1 << 24
    /// The positions a growing Metal model's caches start with, the kernels' first KV capacity on this platform.
    #if os(iOS) || os(tvOS) || os(visionOS)
    package static let initialCapacity = 2048
    #else
    package static let initialCapacity = 4096
    #endif

    package init(residentBytes: UInt64, caches: [Cache], ropeBytesPerPosition: UInt64 = 0, maxPositions: Int,
                 growsFrom: Int? = LLMMetalBudget.initialCapacity) {
        self.residentBytes = residentBytes
        self.caches = caches
        self.ropeBytesPerPosition = ropeBytesPerPosition
        self.maxPositions = maxPositions
        self.growsFrom = growsFrom
    }

    /// The KV cache and RoPE table bytes at `context` positions.
    package func contextBytes(_ context: Int) -> UInt64 {
        let positions: Int = max(1, context)
        var sum: UInt64 = ropeBytesPerPosition * UInt64(positions)
        for cache in caches {
            let held: Int = cache.ring.map { min(positions, $0) } ?? positions
            sum += cache.bytesPerPosition * UInt64(held)
        }
        return sum
    }

    /// The capacity the caches hold just before their last growth to `context`, which doubles from `growsFrom`; nil
    /// when they never grow on the way there.
    package func capacityBeforeLastGrowth(_ context: Int) -> Int? {
        guard let start = growsFrom, start < context else { return nil }
        var cap = max(1, start)
        while cap * 2 < context { cap *= 2 }
        return cap
    }

    /// Everything the model needs from the working set at `context`, headroom included. A model whose caches grow
    /// needs the most during the last growth, when it holds the caches at `context` and the ones they replace.
    package func neededBytes(context: Int) -> UInt64 {
        let caches: UInt64 = contextBytes(context)
        let replaced: UInt64 = capacityBeforeLastGrowth(context).map { contextBytes($0) } ?? 0
        return residentBytes + caches + replaced + Self.headroom
    }

    package func fits(context: Int, workingSet: UInt64) -> Bool {
        workingSet > 0 && neededBytes(context: context) <= workingSet
    }

    /// The context the model runs at on this GPU, or nil when it can't. A context the caller set runs only as set. With
    /// none set, the model runs at `defaultContext`, or else at the first half of it, and half of that, that fits, not
    /// below `minimumContext` (nor below `defaultContext`, when that is smaller still).
    package func context(requested: Int?, defaultContext: Int, workingSet: UInt64) -> Int? {
        if let requested {
            let c = max(1, requested)
            return fits(context: c, workingSet: workingSet) ? c : nil
        }
        var c = min(max(1, defaultContext), maxPositions)
        let floor = min(Self.minimumContext, c)
        while !fits(context: c, workingSet: workingSet) {
            guard c > floor else { return nil }
            c = max(floor, c / 2)
        }
        return c
    }

    /// The largest context below `limit` that fits, to a multiple of 256; nil when not even 256 positions fit.
    package func largestFittingContext(below limit: Int, workingSet: UInt64) -> Int? {
        var lo = 0, hi = min(max(1, limit), maxPositions + 1)
        while hi - lo > 256 {
            let mid = (lo + (hi - lo) / 2) / 256 * 256
            if mid <= lo { break }
            if fits(context: mid, workingSet: workingSet) { lo = mid } else { hi = mid }
        }
        return lo > 0 ? lo : nil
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

    /// Why the context the caller left unset came out smaller than the default, for apps and the CLI to show.
    package func cappedNote(context: Int, defaultContext: Int, workingSet: UInt64) -> String {
        "Context is \(context) tokens, not the default \(defaultContext): the model and its KV caches at \(defaultContext) tokens need \(LLMDescriptor.formatMemory(neededBytes(context: defaultContext))), more than this GPU's \(LLMDescriptor.formatMemory(workingSet)) Metal working set"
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
        self.init(family: family, shape: shape, layerTypes: AntContainer.entryBytes(atPath: path, name: "layer_types") ?? [],
                  hasMTP: mtp, residentBytes: residentBytes)
    }

    /// The budget of a model of container family `family` with these "shape" words and "layer_types" bytes, as its
    /// file holds them; nil for a family without a Metal model here or a shape that names no layers.
    package init?(family: UInt32, shape sh: [Int], layerTypes types: [UInt8], hasMTP: Bool, residentBytes: UInt64) {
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
        var maxPositions = word(3)
        var growsFrom: Int? = Self.initialCapacity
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
        } else {
            switch AntLLMFamily(rawValue: family) {
            case .qwen35:
                // shape: layers, width, vocab, maxPositions, heads, kvHeads, headDim, ropeDims, ...
                let r = row(word(5), word(6))
                caches = (0..<layers).filter(isFull).map { _ in Cache(bytesPerPosition: r, ring: nil) }
                if hasMTP { caches.append(Cache(bytesPerPosition: r, ring: nil)) }
                rope = dim(word(7)) * 4
            case .hybrid:
                // shape: layers, width, vocab, maxPositions, tokenizer, hc, hcRank, heads, kvHeads, headDim, ropeDims, ...
                let r = row(word(8), word(9))
                caches = (0..<layers).filter(isFull).map { _ in Cache(bytesPerPosition: r, ring: nil) }
                // HybridMetalModel keeps a fixed 4096-slot sliding ring for the MTP draft head (8 MiB).
                if hasMTP { caches.append(Cache(bytesPerPosition: r, ring: 4096)) }
                rope = dim(word(10)) * 4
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
        // Past 4GiB of cache a position, a shape is corrupt; below it, the budget's sums at any context fit UInt64.
        let perPosition = caches.reduce(UInt64(0)) { $0 + $1.bytesPerPosition } + rope
        guard maxPositions > 0, dim(maxPositions) > 0, !corrupt, perPosition <= 1 << 32 else { return nil }
        self.init(residentBytes: residentBytes, caches: caches, ropeBytesPerPosition: rope, maxPositions: maxPositions,
                  growsFrom: growsFrom)
    }
}
#endif
