#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64))
import CAntKernels

/// One slot's log-mel features on the Ant Kernels (CAntKernels/mel.c), on the calling thread: the slot's staged rows and
/// mel mask in, features [mels][validFrames] out, zero past the window's valid frames. The same bits on every
/// instruction set the kernels run.
///
/// Padded as training's featurizer pads a window: preemphasis over the 15s window, then the STFT's zero padding, so
/// the preemphasized signal is zero past the window's `nSamples`, whatever the pipeline's tail fill left in the rows.
final class AntMel {
    private let mel: OpaquePointer
    private let samples: Int32
    /// Scratch for each part of a window's frames, `parts` of them `stride` bytes apart.
    private let scratch: UnsafeMutableRawPointer
    private let stride: Int
    /// A window's frames in this many parts, so a pool of up to this many threads shares them evenly.
    static let parts = 8

    init(configuration c: Configuration) throws {
        guard c.hopLength == 160, c.nFFT == 512, c.nMels == 128, c.sampleRate == 16_000, c.preemph == 0.97,
              let m = ant_mel_new(Int32(c.nRows), Int32(c.validFrames)) else {
            throw VozError.invalidModel("the Ant Kernels' mel takes 16kHz audio, 160-sample hops, 512-point frames, preemphasis 0.97, 128 mels "
                                        + "and rows = frames + 3; meta.json has \(c.sampleRate)Hz, \(c.hopLength), \(c.nFFT), "
                                        + "\(c.nMels) mels, \(c.nRows) rows over \(c.validFrames) frames")
        }
        mel = m
        samples = Int32(c.nSamples)
        stride = (ant_mel_scratch_bytes() + 63) & ~63
        scratch = UnsafeMutableRawPointer.allocate(byteCount: stride * Self.parts, alignment: 64)
    }

    deinit {
        ant_mel_free(mel)
        scratch.deallocate()
    }

    /// Lane 0 of `slot`: its rows and mel mask in, its mel output filled. Returns the valid frames.
    @discardableResult
    func run(_ slot: PipelineBuffers.Frontend) -> Int {
        Int(ant_mel_run(mel, slot.rows.ptr, slot.melMask.ptr, samples, slot.melOut.ptr))
    }

    /// `run` with the frames and the normalize spread by `parallel` (a session's parallelFor, on threads idle until the
    /// window's encode): the same bits, as each frame and each bin comes out the same whichever part computes it.
    @discardableResult
    func run(_ slot: PipelineBuffers.Frontend, parallel: (Int, (Int, Int) -> Void) -> Void) -> Int {
        let n = Int(ant_mel_prepare(mel, slot.rows.ptr, slot.melMask.ptr, samples))
        let mel = self.mel, out = slot.melOut.ptr, scratch = self.scratch, stride = self.stride, P = Self.parts
        parallel(P) { a, b in
            for i in a..<b { ant_mel_frames(mel, Int32(n * i / P), Int32(n * (i + 1) / P), out, scratch + i * stride) }
        }
        // Bins in groups of 8, as the normalize sums 8 side by side.
        let mels = 128, groups = mels / 8
        parallel(groups) { a, b in ant_mel_normalize(mel, Int32(n), out, Int32(a * 8), Int32(b * 8)) }
        return n
    }
}
#endif
