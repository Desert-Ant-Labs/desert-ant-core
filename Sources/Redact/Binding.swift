import DesertAnt
import NativeBindings

extension Redact: BoundModel {
    /// Options payload: `f64 minimumConfidence`, then `u32 labelCount` and that
    /// many length-prefixed label names. A zero count disables all labels. An
    /// empty payload means the SDK defaults.
    ///
    /// Input payload: `string text`.
    ///
    /// Result payload: the length-prefixed redacted text, `u32 itemCount`, then
    /// per item the label, original, and placeholder strings, an `f64`
    /// confidence, and the UTF-16 start/end offsets as `u32`s.
    public func run(input: FFIReader, options: FFIReader) async -> [UInt8]? {
        var input = input
        let text = input.string()
        guard let resolved = decodeRedactOptions(options),
              let r = try? await redaction(of: text, options: resolved) else { return nil }

        var w = FFIWriter()
        w.string(r.redactedText)
        w.u32(r.items.count)
        for item in r.items {
            w.string(item.label.rawValue)
            w.string(item.original)
            w.string(item.placeholder)
            w.f64(item.confidence)
            w.u32(item.range.lowerBound.utf16Offset(in: text))
            w.u32(item.range.upperBound.utf16Offset(in: text))
        }
        return w.bytes
    }
}

func decodeRedactOptions(_ payload: FFIReader) -> Options? {
    if payload.isEmpty { return Options() }
    var payload = payload
    let minimumConfidence = payload.f64()
    // The reader returns zero on underflow, which would disable every label.
    guard payload.remaining >= 4 else { return nil }
    return Options(
        minimumConfidence: minimumConfidence,
        labels: Set(payload.strings().compactMap(Label.init(rawValue:))))
}

/// How the generic bindings construct Redact.
public enum RedactBinding: ComputeUnitsBinding {
    public static let id = RedactModel.id

    public static func make(cacheRoot: String?, directory: String?) -> any BoundModel {
        Redact(directory: directory, cacheRoot: cacheRoot)
    }

    public static func make(cacheRoot: String?, directory: String?, computeUnits: ComputeUnits) -> any BoundModel {
        Redact(directory: directory, cacheRoot: cacheRoot, computeUnits: computeUnits)
    }
}
