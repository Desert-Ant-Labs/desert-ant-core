// The compiler's entry: a recipe per model lowers its Ant Kernels file into a `Program`, and a backend writes it out and
// compiles it for this device.
#if canImport(CoreML)
import CoreML
import CryptoKit
import Foundation

public enum AntCompiler {
    /// Bumped whenever a lowering's output changes, so models compiled by an older SDK are built again.
    public static let version = "7"

    /// The model metadata keys a built program carries: the compiler version, and the source it was built from (the
    /// Ant Kernels file's SHA-256, or "definition").
    public static let versionKey = "antcompile.version", sourceKey = "antcompile.source"

    static let variantKey = "antcompile.variant"

    /// The folder, inside a model's directory, that holds its built programs and links to its other files.
    public static let builtFolder = ".antcompiled"

    /// Build the selected distribution's programs and sidecars. Other variants can share its download
    /// directory, so only open files the caller resolved and verified for this load.
    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @discardableResult
    public static func materializeAll(model: String, in directory: URL, files: [String], sha256: [String: String] = [:]) async throws -> URL {
        let out = directory.appendingPathComponent(builtFolder)
        guard let recipes = AntRecipes.all[model] else { throw AntkError("no Core ML recipes for \(model)") }
        let sources = Set(recipes.values.compactMap(\.antk))
        for input in files where input.hasSuffix(".antk") && !sources.contains(input) {
            throw AntkError("no Core ML recipe for \(model)'s \(input)")
        }
        for (file, recipe) in recipes.sorted(by: { $0.key < $1.key }) {
            if let a = recipe.antk, !files.contains(a) { continue }
            try Task.checkCancellation()
            try await materialize(recipe, file: file, from: directory, into: out, sha256: sha256)
        }
        for file in files { try link(file, into: out) }
        return out
    }

    /// Core ML handles device specialization after an OS update. Only a change to the graph itself
    /// requires the SDK to rebuild a cached program from the same weights.
    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    static func materialize(_ recipe: AntRecipe, file: String, from directory: URL, into out: URL, sha256: [String: String]) async throws {
        let target = out.appendingPathComponent(file)
        var source = "definition"
        if let a = recipe.antk { source = try sha256[a] ?? hash(directory.appendingPathComponent(a)) }
        var stamp = [versionKey: version, sourceKey: source]
        stamp[variantKey] = recipe.cacheVariant
        let fm = FileManager.default
        if fm.fileExists(atPath: target.path),
           recipe.sidecars.keys.allSatisfy({ fm.fileExists(atPath: out.appendingPathComponent($0).path) }),
           try await metadata(of: target) == stamp { return }
        let antk = try recipe.antk.map { try Antk(url: directory.appendingPathComponent($0)) }
        for (name, write) in recipe.sidecars {
            guard let antk else { throw AntkError("missing weights for \(name)") }
            let url = out.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(try write(antk)).write(to: url, options: .atomic)
        }
        try await compileCoreML(try recipe.lower(antk), to: target, metadata: stamp)
    }

    /// Relative links keep working when the app's container moves.
    static func link(_ file: String, into out: URL) throws {
        let fm = FileManager.default
        let path = file.split(separator: "/")
        guard !path.isEmpty, !path.contains(".."), !path.contains(".") else { throw AntkError("invalid input path \(file)") }
        let url = out.appendingPathComponent(file)
        let to = String(repeating: "../", count: path.count) + file
        if (try? fm.destinationOfSymbolicLink(atPath: url.path)) == to { return }
        try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        do {
            try fm.createSymbolicLink(atPath: url.path, withDestinationPath: to)
        } catch where (try? fm.destinationOfSymbolicLink(atPath: url.path)) == to {
            // Another load linked it first.
        }
    }

    /// The compiler's keys in a compiled program's metadata; empty for a program this compiler didn't build.
    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    static func metadata(of url: URL) async throws -> [String: String] {
        let all = (try? await MLModelAsset(url: url).modelDescription.metadata[.creatorDefinedKey]) as? [String: String] ?? [:]
        return all.filter { $0.key == versionKey || $0.key == sourceKey || $0.key == variantKey }
    }

    /// The file's SHA-256 as lowercase hex, read in 8 MB chunks.
    static func hash(_ url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var h = SHA256()
        while let chunk = try handle.read(upToCount: 8 << 20), !chunk.isEmpty { h.update(data: chunk) }
        return h.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Writes `program` as an `.mlpackage` and compiles it to an `.mlmodelc` at `destination` (replaced if there).
    @discardableResult
    public static func compileCoreML(_ program: Program, to destination: URL, blockScales: BlockScales = .dense,
                                     metadata: [String: String] = [:]) async throws -> URL {
        let fm = FileManager.default
        let work = fm.temporaryDirectory.appendingPathComponent("antk-\(UUID().uuidString)")
        try fm.createDirectory(at: work, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: work) }
        let package = work.appendingPathComponent("model.mlpackage")
        try CoreMLWriter.writePackage(program, to: package, blockScales: blockScales, metadata: metadata)
        let compiled = try await MLModel.compileModel(at: package)
        try fm.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        // Staged beside the destination (the compiler's output may be on another volume), then swapped in.
        let staged = destination.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString)-" + destination.lastPathComponent)
        try fm.moveItem(at: compiled, to: staged)
        defer { try? fm.removeItem(at: staged) }
        if fm.fileExists(atPath: destination.path) {
            _ = try fm.replaceItemAt(destination, withItemAt: staged, options: .usingNewMetadataOnly)
            return destination
        }
        do {
            try fm.moveItem(at: staged, to: destination)
        } catch where fm.fileExists(atPath: destination.path) {
            // Another load installed the same program first.
        }
        return destination
    }
}
#endif
