// Everything that touches a file system is here. The pipeline in TongueCore has
// no platform code, so it compiles for Android and WebAssembly too.
#if canImport(Foundation) && !os(WASI)
#if os(Android)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#else
import Foundation
#endif

public extension Tongue {
    /// Load the model bundled with this package. The weights are ~2 MB, small
    /// enough to ship inside the package rather than download.
    init() throws {
        let bundle = Bundle.module
        guard let weightsURL = bundle.url(forResource: "tongue_int8", withExtension: "bin"),
              let metadataURL = bundle.url(forResource: "tongue_meta", withExtension: "json")
        else { throw TongueError.bundledModelMissing }
        try self.init(weightsURL: weightsURL, metadataURL: metadataURL)
    }

    /// Load from explicit file URLs, for an on-demand download or a custom build.
    init(weightsURL: URL, metadataURL: URL) throws {
        let metadataJSON = try String(contentsOf: metadataURL, encoding: .utf8)
        let weightBytes = [UInt8](try Data(contentsOf: weightsURL))
        try self.init(metadataJSON: metadataJSON, weightBytes: weightBytes)
    }

    /// Load `tongue_int8.bin` and `tongue_meta.json` from a directory.
    init(directory: URL) throws {
        try self.init(
            weightsURL: directory.appendingPathComponent("tongue_int8.bin"),
            metadataURL: directory.appendingPathComponent("tongue_meta.json")
        )
    }
}
#endif
