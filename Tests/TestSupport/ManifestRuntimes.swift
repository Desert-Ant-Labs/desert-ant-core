import DesertAnt
import Foundation

/// Runtimes the catalog makes available from the files it downloads. Programs an app supplies
/// explicitly never appear in the model's manifest.
public enum ManifestRuntimes {
    /// The repo, from this file's path: Tests/TestSupport/<file>.
    public static let repoRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent()

    public static func runtimes(ofPath path: String) -> Set<String> {
        let extensions = [".mlmodelc": "coreml", ".mlpackage": "coreml", ".aimodel": "coreai",
                          ".onnx": "onnx", ".antk": "antkernels"]
        return Set(extensions.compactMap { path.contains($0.key) ? $0.value : nil })
    }

    public static func derived(_ model: any ModelDeclaration.Type) -> Set<String> {
        var paths = model.files.values.flatMap { $0 } + model.runtimeFiles.values.flatMap { $0 }
        // On Apple the file the SDK opens is a local build, so its extension only appears in the artifact name.
        paths += model.files.keys.map { model.artifact(for: $0) }
        let found = paths.reduce(into: Set<String>()) { $0.formUnion(runtimes(ofPath: $1)) }
        return found.isEmpty ? ["pure"] : found
    }

    /// manifest.json's `runtime` list for `id`, or nil when the manifest isn't there (a packaged checkout) or doesn't
    /// list the model.
    public static func listed(_ id: String) throws -> Set<String>? {
        let url = repoRoot.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let root = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]
        let models = root?["models"] as? [[String: Any]] ?? []
        return (models.first { $0["id"] as? String == id }?["runtime"] as? [String]).map(Set.init)
    }
}
