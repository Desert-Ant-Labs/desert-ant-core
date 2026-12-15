#if !os(Android) && !os(WASI)
import Testing
import DesertAnt
import TestSupport
#if canImport(CoreML)
import AntCompile
#endif
@testable import Align
@testable import Clear
@testable import Clips
@testable import Ear
@testable import Emo
@testable import Eye
@testable import FaceCore
@testable import Gist
@testable import Groove
@testable import Moderator
@testable import Redact
@testable import Shapes
@testable import Title
@testable import Tongue
@testable import Toxic
@testable import Uhm
@testable import Who

/// manifest.json's `runtime` list for each model is what the SDK downloads and runs somewhere, as its catalog says
/// (``ManifestRuntimes``). Voz is a target of its own, so VozTests checks it.
@Suite(.enabled(if: (try? ManifestRuntimes.listed("emo")) != nil))
struct ManifestRuntimeTests {
    static let models: [any ModelDeclaration.Type] = [
        AlignModel.self, ClearModel.self, ClipModel.self, EarModel.self, EmoModel.self, EyeModel.self, FaceModel.self,
        GistModel.self, GrooveModel.self, ModeratorModel.self, RedactModel.self, ShapesModel.self, TitleModel.self,
        ToxicModel.self, UhmModel.self, WhoModel.self,
    ]

    @Test func runtimeListsWhatTheCatalogRuns() throws {
        for model in Self.models {
            let listed = try #require(try ManifestRuntimes.listed(model.id), "\(model.id) isn't in manifest.json")
            let derived = ManifestRuntimes.derived(model)
            #expect(listed == derived, "\(model.id): manifest.json lists \(listed.sorted()), the catalog runs \(derived.sorted())")
        }
    }

    @Test func appleDownloadsTheNativeWeightsAndSidecars() throws {
        var distributions = Self.models.filter { $0.id != TitleModel.id }.map { $0.distribution }
        distributions += [FaceModel.detectorFiles, FaceModel.embedderFiles, GistVariant.english.distribution,
                          type(of: ClearModel.variant).clearNatural.distribution]
        for distribution in distributions {
            let id = String(try #require(distribution.repo.split(separator: "/").last))
            let files = try #require(distribution.files[.apple], "\(id)")
            let native = try #require(distribution.runtimeFiles[.antKernels], "\(id)")
            let labeler = id == UhmModel.id ? [UhmModel.labeler] : []
            #expect(files == native + labeler, "\(id)")
            #expect(files.contains { $0.hasSuffix(".antk") })
            #expect(!native.contains { $0.hasSuffix("/") || $0.contains(".mlmodel") || $0.contains(".aimodel") })
            #expect(distribution.runtimeFiles[.coreAI] == nil)
            #if canImport(CoreML)
            #expect(distribution.currentRuntime == .coreML)
            #expect(distribution.currentFiles == files)
            #expect(!distribution.hasFallback)
            #expect(distribution.everyRuntime == nil)
            let recipes = try #require(AntRecipes.all[id], "\(id)")
            let inputs = Set(files.filter { $0.hasSuffix(".antk") })
            let selected = recipes.filter { $0.value.antk.map(inputs.contains) ?? true }
            #expect(Set(selected.values.compactMap(\.antk)) == inputs, "\(id)")
            #expect(Set(selected.values.flatMap { $0.sidecars.keys }).isDisjoint(with: files))
            #endif
        }
    }

    #if canImport(CoreML)
    @Test func recipesBuildEachAppleEntryPoint() throws {
        for model in Self.models where model.files[.apple]?.contains(where: { $0.hasSuffix(".antk") }) == true {
            let recipe = try #require(AntRecipes.recipe(model: model.id, file: model.artifact(for: .apple)))
            let weights = try #require(recipe.antk)
            #expect(model.files[.apple]?.contains(weights) == true)
        }
    }
    #endif

    /// Tongue downloads nothing and runs its model in Swift, so it has no catalog of files to read a runtime from.
    @Test func tongueRunsNoRuntime() throws {
        #expect(try ManifestRuntimes.listed(TongueModel.id) == ["pure"])
    }

    /// The extension reading the check rests on.
    @Test func extensionsNameTheirRuntime() {
        #expect(ManifestRuntimes.runtimes(ofPath: "ant/encoder.antk") == ["antkernels"])
        #expect(ManifestRuntimes.runtimes(ofPath: "clips.mlmodelc/") == ["coreml"])
        #expect(ManifestRuntimes.runtimes(ofPath: "onnx-fp16/mel.onnx") == ["onnx"])
        #expect(ManifestRuntimes.runtimes(ofPath: "vocab.json").isEmpty)
    }
}
#endif
