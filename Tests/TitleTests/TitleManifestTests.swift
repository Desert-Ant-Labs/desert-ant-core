#if !os(Android) && !os(WASI)
import Foundation
import Testing
import DesertAnt
@testable import Title

/// The manifest lists Title wherever its file runs: the Swift SDK on Apple platforms, Linux and Windows, and Android
/// through the Kotlin SDK, as TitleModel.antKernelsTargets builds it. The page and the README table come from here.
/// The repo's manifest, next to Tests/.
let titleManifest = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
    .deletingLastPathComponent().appendingPathComponent("manifest.json")

@Suite(.enabled(if: FileManager.default.fileExists(atPath: titleManifest.path)))
struct TitleManifestTests {
    @Test func titleIsListedEverywhereItsFileRuns() throws {
        let root = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: titleManifest)) as? [String: Any])
        let models = try #require(root["models"] as? [[String: Any]])
        let title = try #require(models.first { $0["id"] as? String == TitleModel.id })
        let sdks = try #require(title["sdks"] as? [String: [String: Any]])
        #expect(sdks["swift"]?["status"] as? String == "live")
        #expect(Set(sdks["swift"]?["platforms"] as? [String] ?? []) == ["apple", "linux", "windows"])
        #expect(sdks["kotlin"]?["status"] as? String == "live")
        #expect(sdks["kotlin"]?["platforms"] as? [String] == ["android"])
        let targets = TitleModel.antKernelsTargets
        #expect(targets.contains(.appleArm64) && targets.contains(.linuxAndAndroid) && targets.contains(.windowsX86_64))
    }
}
#endif
