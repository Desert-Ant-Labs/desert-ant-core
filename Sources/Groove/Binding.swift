import DesertAnt

extension Groove: BoundModel {
    /// Input payload: `f32Array` samples (mono), then `f64 sampleRate`.
    ///
    /// Options payload: `f64 tempo`, then `f64 beatsPerBar`; 0 for either means
    /// the model decides. An empty payload means both are unknown.
    ///
    /// Result payload: `string` the Song as JSON (its `Codable` fields), the same
    /// fields every host decodes into its own types. A timeline is mostly long
    /// arrays of small records, and JSON keeps the hosts' decoders to their
    /// standard library.
    public func run(input: FFIReader, options: FFIReader) async -> [UInt8]? {
        var input = input
        var options = options

        let samples = input.f32Array()
        let sampleRate = input.f64()
        guard !samples.isEmpty, sampleRate > 0 else { return nil }

        var opts = Options()
        if !options.isEmpty {
            // 0 means not given. Anything else is passed on and checked by
            // `analyze`, after a check that it converts to Int without trapping.
            let tempo = options.f64()
            if tempo != 0 { opts.tempo = tempo }
            if !options.isEmpty {
                let meter = options.f64()
                guard meter.isFinite, meter == meter.rounded(), abs(meter) < 1_000 else { return nil }
                if meter != 0 { opts.beatsPerBar = Int(meter) }
            }
        }
        guard let song = try? await analyze(samples: samples, sampleRate: sampleRate, options: opts),
              let json = try? song.encodedJSON() else {
            return nil
        }
        var w = FFIWriter()
        w.string(json)
        return w.bytes
    }
}

/// How the generic bindings construct Groove.
public enum GrooveBinding: ModelBinding {
    public static let id = GrooveModel.id

    public static func make(cacheRoot: String?, directory: String?) -> any BoundModel {
        Groove(directory: directory, cacheRoot: cacheRoot)
    }
}
