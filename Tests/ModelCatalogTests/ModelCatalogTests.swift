import Foundation
import Testing
import DesertAnt
import ModelStore
@testable import Emo
@testable import Redact
@testable import Clear
@testable import Uhm
@testable import Gist
@testable import Tongue
@testable import Clips
@testable import Shapes
@testable import Align
@testable import Toxic

/// Every model in the monorepo that fetches files. The list lives here rather than beside the
/// `ModelDeclaration` protocol because each model's module depends on the
/// catalog's shared half, so the shared half cannot name them back. Tooling that
/// needs a registry (docs, go-live checks) can read this one.
let catalog: [any ModelDeclaration.Type] = [
    EmoModel.self,
    RedactModel.self,
    ClearModel.self,
    UhmModel.self,
    GistModel.self,
    ClipModel.self,
    ShapesModel.self,
    AlignModel.self,
    ToxicModel.self,
]

/// The catalog plus the models that ship their weights in the package, which
/// declare an identity and no files.
let identities: [any ModelIdentity.Type] = catalog + [TongueModel.self]

/// Invariants every catalog entry must hold, so a malformed declaration fails
/// here rather than at download time inside one SDK.
struct ModelCatalogTests {
    /// Where the platform default's runtime isn't in the build (LiteRT on arm64 Windows), no model downloads a file
    /// for it: each takes the Ant Kernels' files or refuses before downloading. Stood in on every host.
    @Test func noModelDownloadsFilesForARuntimeOutOfTheBuild() {
        let missing = ModelRuntime.platformDefault
        ModelRuntime.$outOfBuild.withValue([missing]) {
            for model in catalog {
                let files = model.distribution.currentFiles ?? []
                #expect(!files.contains { ModelRuntime.inferred(fromPath: $0) == missing }, "\(model.id): \(files)")
                #expect(!model.distribution.hasFallback, "\(model.id)")
            }
        }
    }

    @Test func everyEntryHasWellFormedCoordinates() {
        for model in identities {
            #expect(model.id == model.id.lowercased() && !model.id.isEmpty)
            #expect(model.id.count <= 64 && model.id.first != "-"
                    && model.id.allSatisfy { ("a"..."z").contains($0) || ("0"..."9").contains($0) || $0 == "-" },
                    "\(model.id): the license server takes ids matching ^[a-z0-9][a-z0-9-]{0,63}$")
            #expect(model.revision.count <= 64, "\(model.id): the license server takes a modelVersion of at most 64")
            #expect(model.repo == "desert-ant-labs/\(model.id)")
            // A model can pin a commit while it waits for a tag with every platform's files.
            let isCommitHash = model.revision.count == 40 && model.revision.allSatisfy(\.isHexDigit)
            #expect(model.revision.hasPrefix("v") || model.revision == "main" || isCommitHash,
                    "\(model.id): revision must be a v-tag (or a documented main/commit pin)")
            #expect(model.product.first?.isUppercase == true, "\(model.id): product is capitalized")
            #expect(!model.summary.isEmpty)
        }
    }

    @Test func idsAreUnique() {
        let ids = identities.map { $0.id }
        #expect(Set(ids).count == ids.count)
    }

    /// A model's `sdkVersion` is part of its declared identity, and it is declared
    /// here rather than read from the package files (Swift cannot see them at
    /// build time), so this test is what keeps the three copies honest.
    @Test func sdkVersionsMatchThePublishedPackages() throws {
        for model in identities {
            #expect(
                model.sdkVersion.split(separator: ".").count == 3,
                "\(model.id): sdkVersion must be X.Y.Z, got '\(model.sdkVersion)'")
            #expect(
                model.sdkInfo == SDKInfo(name: model.product, version: model.sdkVersion,
                                         model: model.id, modelVersion: model.revision),
                "\(model.id): the license identity must derive from the declaration")

            if let npm = try packageVersion(model, "packages/\(model.id)-node/package.json") {
                #expect(
                    npm == model.sdkVersion,
                    "\(model.id): npm package is \(npm), catalog says \(model.sdkVersion)")
            }
            if let maven = try packageVersion(model, "packages/\(model.id)-kotlin/build.gradle.kts") {
                #expect(
                    maven == model.sdkVersion,
                    "\(model.id): Maven module is \(maven), catalog says \(model.sdkVersion)")
            }
        }
    }

    /// An Apple download can supply the source weights for a program the SDK creates locally.
    @Test func manifestsContainTheirArtifactOrItsWeights() {
        for model in catalog {
            #expect(!model.files.isEmpty, "\(model.id): no platform manifests")
            for (platform, files) in model.files {
                #expect(!files.isEmpty, "\(model.id)/\(platform.rawValue): empty manifest")
                let artifact = model.artifact(for: platform)
                #expect(
                    files.contains(artifact) || files.contains(artifact + "/")
                        || (platform == .apple && artifact.hasSuffix(".mlmodelc") && files.contains { $0.hasSuffix(".antk") }),
                    "\(model.id)/\(platform.rawValue): manifest is missing artifact \(artifact)"
                )
                #expect(Set(files).count == files.count, "\(model.id)/\(platform.rawValue): duplicate entries")
            }
        }
    }

    /// The catalog id is the one fact an npm package restates: the native `dal_*`
    /// ABI takes it as an argument, so the JS side has to know it. (The wasm side
    /// does not: a core reports its own `modelInfo()`.)
    @Test func jsPackagesUseTheDeclaredId() throws {
        for model in catalog {
            guard let codec = try packageFile("packages/\(model.id)-node/codec.js") else { continue }
            #expect(
                codec.contains("MODEL_ID = \"\(model.id)\""),
                "\(model.id): codec.js does not use the catalog id")
            #expect(
                !codec.contains("MODEL_FILES"),
                "\(model.id): codec.js restates file names the core reports itself")
        }
    }

    @Test func uhmRunsOnTheAntKernelsOffAppleAndNothingInTheBrowserYet() {
        #expect(UhmModel.revision == "v1.2.1")
        #expect(UhmModel.artifact(for: .apple) == UhmModel.coreML)
        for platform in [ModelPlatform.android, .linux, .windows] {
            #expect(UhmModel.artifact(for: platform) == UhmModel.antKernels, "\(platform.rawValue)")
            #expect(UhmModel.files[platform] == nil, "\(platform.rawValue)")
            #expect(UhmModel.supports(platform), "\(platform.rawValue)")
        }
        #expect(UhmModel.runtimeFiles[.antKernels] == [UhmModel.antKernels])
        #expect(UhmModel.files[.web] == nil)
        #expect(!UhmModel.supports(.web))
        #expect(UhmModel.files[.apple] == [UhmModel.antKernels, UhmModel.labeler])
    }

    /// Off Apple Gist runs on the Ant Kernels alone, from one file that holds the table: no platform downloads
    /// LiteRT's export or the embedding sidecar, and the web, with no Ant path yet, ships nothing.
    @Test func gistDeclaresItsAntKernelsPath() {
        #expect(GistModel.antKernelsTargets == [.linuxAndAndroid, .windowsX86_64, .windowsArm64])
        for variant in GistVariant.allCases {
            #expect(variant.antKernels == (variant == .english ? "ant/gist-en.antk" : "ant/gist.antk"))
            #expect(variant.antKernelsFiles == [variant.antKernels, variant.tokenizer, variant.config, variant.taxonomy])
            #expect(variant.files == [.apple: variant.antKernelsFiles])
            #expect(variant.runtimeFiles == [.antKernels: variant.antKernelsFiles])
            #expect(variant.distribution.antKernelsTargets == GistModel.antKernelsTargets)
            #expect(variant.artifact(for: .apple) == variant.coreML)
            for platform in [ModelPlatform.android, .linux, .windows, .web] {
                #expect(variant.artifact(for: platform) == variant.antKernels, "\(platform.rawValue)")
            }
        }
        for platform in [ModelPlatform.android, .linux, .windows] { #expect(GistModel.supports(platform), "\(platform.rawValue)") }
        #expect(!GistModel.supports(.web))
        #expect(!GistModel.files.values.joined().contains { $0.hasSuffix(".tflite") })
    }

    @Test func distributionCarriesTheDeclaration() {
        #expect(RedactModel.distribution.repo == "desert-ant-labs/redact")
        #expect(RedactModel.distribution.revision == RedactModel.revision)
        #expect(RedactModel.distribution.files[.apple] == RedactModel.files[.apple])
        #expect(RedactModel.artifact(for: .apple) == RedactModel.coreML)
        #expect(EmoModel.artifact(for: .android) == EmoModel.antKernels)
        #expect(EmoModel.distribution.sha256 == ["ant/emo.antk": "80018fcb9e891c8e00213975550cbef377a5323d7259f5db8dbc15a57cd0666b"])
        #expect(!EmoModel.supports(.web))
        #expect(ShapesModel.artifact(for: .apple) == "coreml-palette4/shapes.mlmodelc")
        #expect(ShapesModel.files[.apple] == ["ant/shapes.antk", "shapes_meta.json"])
        for platform in [ModelPlatform.android, .linux, .windows, .web] {
            #expect(ShapesModel.files[platform] == nil, "\(platform.rawValue)")
            #expect(ShapesModel.artifact(for: platform) == "ant/shapes.antk" && ShapesModel.meta(for: platform) == "shapes_meta.json")
        }
        #if arch(arm64) || arch(x86_64)
        #expect(ShapesModel.runtimeFiles == [.antKernels: ["ant/shapes.antk", "shapes_meta.json"]])
        #endif
        #expect(ShapesModel.antKernelsTargets == [.linuxAndAndroid, .windowsX86_64, .windowsArm64])
        for platform in [ModelPlatform.android, .linux, .windows] {
            #expect(ShapesModel.supports(platform), "\(platform.rawValue)")
        }
        #expect(!ShapesModel.supports(.web), "the web has no Shapes path until the browser's Ant Kernels run it")
        #expect(AlignModel.files[.apple] == [AlignModel.antKernels] + AlignModel.sidecars)
        // Off Apple, Align downloads the Ant Kernels' file and the sidecars, and no LiteRT export.
        for platform in [ModelPlatform.android, .linux, .windows] {
            #expect(AlignModel.files[platform] == nil, "\(platform.rawValue)")
        }
        #expect(AlignModel.runtimeFiles == [.antKernels: ["ant/align.antk"] + AlignModel.sidecars])
        #expect(AlignModel.artifact(for: .linux) == AlignModel.antKernels)
        #expect(AlignModel.distribution.sha256 == ["ant/align.antk": "dac3e24c325d620b885a397c274a9507b108a9eb116b6c48ee5eebe6bd5aeb90"])
        #expect(!AlignModel.supports(.web))
    }
}

/// Shapes runs Core ML on Apple and the Ant Kernels everywhere else: no platform off Apple can reach a LiteRT file,
/// whether it downloads, opens, or falls back.
@Suite struct ShapesNoLiteRTTests {
    @Test func noLiteRTPathOffApple() {
        let liteRT = { (path: String) in path.hasSuffix(".tflite") || path.hasPrefix("litert") }
        for platform in ModelPlatform.allCases where platform != .apple {
            #expect(!(ShapesModel.files[platform] ?? []).contains(where: liteRT), "\(platform.rawValue) downloads a LiteRT file")
            #expect(!liteRT(ShapesModel.artifact(for: platform)), "\(platform.rawValue) opens a LiteRT file")
            #expect(!liteRT(ShapesModel.meta(for: platform)), "\(platform.rawValue) reads the LiteRT build's meta")
        }
        #expect(!ShapesModel.runtimeFiles.values.joined().contains(where: liteRT))
        let policy = ShapesModel.runtimePolicy
        let entries: [RuntimePolicy.Entry] = policy.preferences.flatMap(\.entries) + (policy.fallback.map { [$0] } ?? [])
        let files: [String] = entries.compactMap { $0.backend.options[RuntimeBackend.fileOption] }
        #expect(!entries.contains { $0.id == "litert" })
        #expect(!files.contains(where: liteRT))
        // What this build downloads, and no fallback to a LiteRT build when the Ant Kernels can't run.
        let d = ShapesModel.distribution
        #expect(!(d.currentFiles ?? []).contains(where: liteRT))
        if ModelPlatform.current != .apple { #expect(!d.hasFallback) }
    }
}

/// The first `X.Y.Z` on a `version` line of a package manifest, or nil when the
/// file is not reachable (a wasm/sandboxed run, or a package pruned from a
/// checkout) - the invariants above still run, only the cross-check is skipped.
private func packageVersion(_ model: any ModelIdentity.Type, _ relativePath: String) throws -> String? {
    guard let text = try packageFile(relativePath) else { return nil }
    // Only the module's own version line counts. Anchoring on the start of the
    // line matters: `build.gradle.kts` also carries the convention plugin's
    // version (`id("ai.desertant.model-sdk") version "0.4.2"`), which a looser
    // "any line mentioning version" match picks up first.
    for raw in text.split(separator: "\n") {
        let line = raw.drop { $0 == " " || $0 == "\t" }
        guard line.hasPrefix("version") || line.hasPrefix("\"version\"") else { continue }
        if let found = firstSemanticVersion(in: line) { return found }
    }
    return nil
}

/// A repo file's contents, or nil when it is not reachable (a wasm/sandboxed
/// run, or a package pruned from a checkout) - the invariants still run, only
/// the cross-check is skipped.
private func packageFile(_ relativePath: String) throws -> String? {
    // #filePath is Tests/ModelCatalogTests/<file>, so the repo root is two up.
    let root = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
    return try? String(contentsOf: root.appendingPathComponent(relativePath), encoding: .utf8)
}

/// The first `X.Y.Z` run in `line`. Hand-scanned rather than a regex literal:
/// this package builds in language mode 5, where bare `/.../` literals are off.
private func firstSemanticVersion(in line: Substring) -> String? {
    let chars = Array(line)
    var i = 0
    while i < chars.count {
        guard chars[i].isNumber, i == 0 || !chars[i - 1].isNumber else { i += 1; continue }
        var j = i
        var dots = 0
        while j < chars.count, chars[j].isNumber || chars[j] == "." {
            if chars[j] == "." { dots += 1 }
            j += 1
        }
        let candidate = String(chars[i..<j])
        if dots == 2, !candidate.hasSuffix("."), candidate.split(separator: ".").count == 3 {
            return candidate
        }
        i = j + 1
    }
    return nil
}

@Suite("Model OS floors")
struct ModelOSFloorTests {

    /// AntCompile uses the iOS 18 opset for every program it builds.
    @Test func generatedProgramsRequireTheCompilerFloor() {
        for model in catalog where model.files[.apple]?.contains(where: { $0.hasSuffix(".antk") }) == true {
            #expect(model.osFloor == .multifunction)
        }
    }

    #if !os(WASI)
    /// `OSFloor.packageFloor` is the floor `Package.swift` declares, so a model on the default floor claims what SwiftPM
    /// lets an app build for. Not on wasm, which runs without the repository on disk.
    @Test("The package floor is Package.swift's platforms")
    func packageFloorMatchesTheManifest() throws {
        let manifest = try #require(try packageFile("Package.swift"))
        let f = OSFloor.packageFloor
        #expect(manifest.contains("platforms: [.iOS(.v\(f.iOS)), .macOS(.v\(f.macOS)), .tvOS(.v\(f.tvOS)), .visionOS(.v\(f.visionOS))]"),
                "Package.swift's platforms differ from OSFloor.packageFloor")
    }
    #endif

    /// Every model states a floor, and none states one BELOW what the package supports.
    @Test("Declared floors are coherent with the package")
    func floorsAreCoherent() {
        for model in catalog {
            let f = model.osFloor
            #expect(f.iOS >= OSFloor.packageFloor.iOS,
                    "\(model.id) claims an iOS floor below the package's")
            #expect(f.macOS >= OSFloor.packageFloor.macOS,
                    "\(model.id) claims a macOS floor below the package's")
        }
    }
}
