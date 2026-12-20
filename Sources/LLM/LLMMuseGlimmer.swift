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

/// Container family identifier for Muse Glimmer `.antk` weight files (`0x8000_000D`).
public let museGlimmerFamilyID: UInt32 = 0x8000_000D

/// Lightweight container-header reader for Muse Glimmer `.antk` files when `AntKernels` does not yet expose
/// `MuseGlimmerWeights` (allows inspection, CUDA loading, and Metal memory budgeting before a kernels pin bump).
struct MuseGlimmerContainerShape: Sendable {
    let layers: Int
    let width: Int
    let vocab: Int
    let maxPositions: Int
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let ropeDims: Int
    let ff: Int
    let slideWindow: Int
    let eos: Int
    let pad: Int
    let flags: Int

    static func read(atPath path: String) throws -> MuseGlimmerContainerShape {
        guard let hdr = AntContainer.header(atPath: path), hdr.family == museGlimmerFamilyID else {
            throw LLMError.unsupportedFamily("expected Muse Glimmer family 0x8000000D")
        }
        guard let raw = AntContainer.entryBytes(atPath: path, name: "shape"), raw.count >= 13 * 4 else {
            throw LLMError.loadFailed("Muse Glimmer container missing 13-word shape entry")
        }
        var w: [Int] = []
        w.reserveCapacity(13)
        for i in 0..<13 {
            let o = i * 4
            let v = UInt32(raw[o])
                | (UInt32(raw[o + 1]) << 8)
                | (UInt32(raw[o + 2]) << 16)
                | (UInt32(raw[o + 3]) << 24)
            guard let i32 = Int32(exactly: v) else {
                throw LLMError.loadFailed("Muse Glimmer container shape word \(i) exceeds Int32 range")
            }
            w.append(Int(i32))
        }
        let layers = w[0], width = w[1], vocab = w[2], maxPositions = w[3]
        let heads = w[4], kvHeads = w[5], headDim = w[6], ropeDims = w[7]
        let ff = w[8], slideWindow = w[9], eos = w[10], pad = w[11], flags = w[12]
        guard layers > 0,
              width > 0, width % 32 == 0,
              vocab > 0,
              maxPositions > 0,
              heads > 0, kvHeads > 0, heads % kvHeads == 0,
              headDim > 0, headDim <= 128, headDim % 2 == 0,
              ropeDims > 0, ropeDims <= headDim, ropeDims % 2 == 0,
              ff > 0,
              slideWindow >= 0,
              eos >= 0, eos < vocab,
              pad >= 0, pad < vocab else {
            throw LLMError.loadFailed("Muse Glimmer container has invalid shape dimensions")
        }
        return MuseGlimmerContainerShape(
            layers: layers, width: width, vocab: vocab, maxPositions: maxPositions,
            heads: heads, kvHeads: kvHeads, headDim: headDim, ropeDims: ropeDims,
            ff: ff, slideWindow: slideWindow, eos: eos, pad: pad, flags: flags
        )
    }
}
#endif
