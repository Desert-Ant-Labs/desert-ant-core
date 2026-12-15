#if !os(WASI)
import DesertAnt
import Foundation
import Testing

@testable import Voz
#if canImport(CoreML)
import AntCompile
#endif

/// The async loader takes the weights. The synchronous initializer opens a prepared folder.
enum FolderLayout: String, CaseIterable, CustomStringConvertible {
    case hub, apple, antKernels

    var description: String { rawValue }

    var files: [String] {
        switch self {
        case .hub: return Array(Set(FolderLayout.apple.files + FolderLayout.antKernels.files)).sorted()
        case .apple: return ModelLayout.coreML.required().map { $0.hasSuffix(".mlmodelc") ? $0 + "/" : $0 }
        case .antKernels: return VozModel.runtimeFiles[.antKernels] ?? []
        }
    }

    /// Builds the layout in a fresh temporary folder and hands it to `body`, which may change it; the folder is
    /// removed afterwards.
    func withFolder<T>(_ body: (URL) async throws -> T) async throws -> T {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("voz-layout-\(self)-\(UInt32.random(in: 0...UInt32.max))")
        defer { try? fm.removeItem(at: root) }
        for file in files {
            if file.hasSuffix("/") {
                try fm.createDirectory(at: root.appendingPathComponent(file), withIntermediateDirectories: true)
                continue
            }
            let url = root.appendingPathComponent(file)
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            // A geometry that doesn't decode, so a load stops at the first file it reads and says which.
            let stub = file.hasSuffix(".json") ? "{}" : "stub"
            try Data(stub.utf8).write(to: url)
        }
        return try await body(root)
    }
}

private func invalidModelMessage(_ body: () throws -> Void) -> String? {
    do {
        try body()
        Issue.record("loaded")
    } catch VozError.invalidModel(let message) {
        return message
    } catch {
        Issue.record("threw \(type(of: error)), not a VozError: \(error)")
    }
    return nil
}

/// Where each loader finds its files in each layout: the folder it resolves to, relative to the one passed, or the file
/// it says is missing.
private enum Found: Equatable { case folder(String), missing(String) }

private func expected(_ layout: FolderLayout, _ loader: ModelLayout) -> Found {
    switch (layout, loader) {
    case (.hub, _), (.apple, .coreML), (.antKernels, .antKernels): return .folder("")
    // The shared geometry is there, and Core ML's programs aren't.
    case (.antKernels, .coreML): return .missing(VozModel.encoder)
    case (.apple, .antKernels): return .missing(VozModel.encoderCPU)
    }
}

@Test(arguments: FolderLayout.allCases)
func everyLoaderFindsItsFilesInEveryLayout(_ layout: FolderLayout) async throws {
    try await layout.withFolder { root in
        for loader in ModelLayout.allCases {
            let found: Found
            do {
                let folder = try loader.resolve(root)
                found = .folder(folder == root ? "" : folder.lastPathComponent)
            } catch VozError.invalidModel(let message) {
                let prefix = "\(root.path) has no "
                #expect(message.hasPrefix(prefix), "\(message)")
                found = .missing(String(message.dropFirst(prefix.count).prefix { $0 != "," }))
            }
            #expect(found == expected(layout, loader), "\(loader)")
        }
    }
}

/// Every file a loader needs, taken away in turn, is named in a VozError; so is a folder that isn't there.
@Test(arguments: ModelLayout.allCases)
func aMissingFileIsNamed(_ loader: ModelLayout) async throws {
    let fm = FileManager.default
    for name in loader.required() {
        try await FolderLayout.hub.withFolder { root in
            #expect(try loader.resolve(root) == root)
            try fm.removeItem(at: root.appendingPathComponent(name))
            let message = invalidModelMessage { _ = try loader.resolve(root) }
            #expect(message == "\(root.path) has no \(name), so it isn't Voz's model folder for this platform",
                    "\(loader) without \(name)")
        }
    }
    let gone = fm.temporaryDirectory.appendingPathComponent("voz-gone-\(UInt32.random(in: 0...UInt32.max))")
    #expect(invalidModelMessage { _ = try loader.resolve(gone) } == "no folder at \(gone.path)")
}

#if canImport(CoreML) || (canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows)) && (arch(arm64) || arch(x86_64)))
/// The layouts `Voz(directory:)` adopts as placed, offline: those that hold this platform's whole download set. Any
/// other folder is downloaded into.
private let adoptedLayouts: [FolderLayout] = [.hub, .antKernels]

/// Every file under `root` and its bytes, by path relative to `root`.
private func snapshot(_ root: URL) throws -> [String: Data] {
    var files: [String: Data] = [:]
    let fm = FileManager.default
    guard let walk = fm.enumerator(at: root, includingPropertiesForKeys: [.isRegularFileKey]) else { return files }
    let prefix = root.standardizedFileURL.path.count
    for case let url as URL in walk where (try url.resourceValues(forKeys: [.isRegularFileKey])).isRegularFile == true {
        files[String(url.standardizedFileURL.path.dropFirst(prefix))] = try Data(contentsOf: url)
    }
    return files
}

/// `Voz(directory:)` over a folder that holds this platform's files as placed there loads them as they are: no download
/// starts (none of the store's bookkeeping appears, and nothing lands in the cache root it is given), and every file is
/// byte for byte what was placed.
@Test(arguments: adoptedLayouts)
func aPlacedFolderLoadsOfflineAndIsLeftAsItWas(_ layout: FolderLayout) async throws {
    try await layout.withFolder { root in
        let cache = FileManager.default.temporaryDirectory.appendingPathComponent("voz-cache-\(UInt32.random(in: 0...UInt32.max))")
        defer { try? FileManager.default.removeItem(at: cache) }
        let before = try snapshot(root)
        do {
            _ = try await Voz(directory: root.path, cacheRoot: cache.path)
            Issue.record("loaded")
        } catch {
            #if canImport(CoreML)
            #expect(error is AntkError)
            #else
            #expect(error is VozError)
            #endif
        }
        #expect(try snapshot(root) == before, "\(layout): the placed files changed")
        #expect(!FileManager.default.fileExists(atPath: root.appendingPathComponent(".dal-meta").path), "\(layout): a download started")
        #expect(try snapshot(cache).isEmpty, "\(layout): files landed in the cache root")
    }
}

/// Each public initializer that takes a folder, on this platform.
private struct Loader: CustomStringConvertible, Sendable {
    let description: String
    let load: @Sendable (URL) throws -> Void
}

#if canImport(CoreML)
private let folderLoader = ModelLayout.coreML
private let loaders = [
    Loader(description: "init(modelDirectory:)") { _ = try Voz(modelDirectory: $0) },
    Loader(description: "init(modelDirectory:computeUnits:)") {
        _ = try Voz(modelDirectory: $0, computeUnits: .cpuOnly)
    },
]
#else
private let folderLoader = ModelLayout.antKernels
private let loaders: [Loader] = {
    var l = [Loader(description: "init(modelDirectory:)") { _ = try Voz(modelDirectory: $0) },
             Loader(description: "init(modelDirectory:computeUnits:)") { _ = try Voz(modelDirectory: $0, computeUnits: .cpuOnly) }]
    #if os(Windows)
    l.append(Loader(description: "init(modelDirectory:useGPU: false)") { _ = try Voz(modelDirectory: $0, useGPU: false) })
    #endif
    return l
}()
#endif

/// The files a load reads in `layout`: this platform's, in every layout.
private func folderLoader(_ layout: FolderLayout) -> ModelLayout { folderLoader }

/// What a stub load says when it found the folder: the geometry it read there doesn't decode.
private func geometryMessage(_ root: URL, _ found: Found, _ loader: ModelLayout = folderLoader) -> String {
    guard case .folder(let sub) = found else { return "" }
    let folder = sub.isEmpty ? root : root.appendingPathComponent(sub)
    return "\(folder.appendingPathComponent(loader.geometry).path) isn't Voz's geometry"
}

/// Every public initializer finds this platform's files in every layout that holds them, the same folder the resolver
/// names, and reads its geometry there; a layout without them, or with one file taken away, throws a VozError naming
/// it.
@Test(arguments: FolderLayout.allCases)
func everyInitializerLoadsEveryLayout(_ layout: FolderLayout) async throws {
    let reads = folderLoader(layout)
    for loader in loaders {
        let found = expected(layout, reads)
        try await layout.withFolder { root in
            let message = invalidModelMessage { try loader.load(root) }
            switch found {
            case .folder:
                #expect(message?.hasPrefix(geometryMessage(root, found, reads)) == true, "\(loader): \(message ?? "")")
            case .missing(let name):
                #expect(message == "\(root.path) has no \(name), so it isn't Voz's model folder for this platform",
                        "\(loader)")
            }
        }
        guard case .folder(let sub) = found else { continue }
        try await layout.withFolder { root in
            let folder = sub.isEmpty ? root : root.appendingPathComponent(sub)
            try FileManager.default.removeItem(at: folder.appendingPathComponent("vocab.json"))
            let prefix = sub.isEmpty ? "" : "\(sub)/"
            #expect(invalidModelMessage { try loader.load(root) }
                    == "\(root.path) has no \(prefix)vocab.json, so it isn't Voz's model folder for this platform", "\(loader)")
        }
        if !sub.isEmpty {
            // The export's own folder, passed directly.
            try await layout.withFolder { root in
                let folder = root.appendingPathComponent(sub)
                let message = invalidModelMessage { try loader.load(folder) }
                #expect(message?.hasPrefix(geometryMessage(folder, .folder(""), reads)) == true, "\(loader): \(message ?? "")")
            }
        }
    }

}
#endif
#endif
