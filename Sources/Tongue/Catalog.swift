// Tongue is bundled, not downloaded: 2 MB of int8 weights plus a metadata JSON,
// shipped inside every package (a SwiftPM target resource, the npm package's
// dist/, the AAR's resources). The Hub repo mirrors the same bytes for the
// website demo, but no SDK resolves this manifest, so there are no Hub download
// tests for it.

import DesertAntBase

/// The tongue model: on-device language identification for short text.
public enum TongueModel: ModelIdentity {
    public static let id = "tongue"
    public static let product = "Tongue"
    /// The Hub tag pinning the mirrored weights (sha256-identical to the
    /// bundled copies). The SDKs never download them; the website demo does,
    /// and pins this tag rather than trailing main.
    public static let revision = "v1.0.0"
    public static let sdkVersion = "7.1.1"
    public static let summary = "On-device language identification for short text across 84 languages."

    /// The int8 embedding table and head; `Model.swift` documents the layout.
    public static let weights = "tongue_int8.bin"
    /// Vocabulary hashing constants, the language list, and calibration.
    public static let meta = "tongue_meta.json"
}
