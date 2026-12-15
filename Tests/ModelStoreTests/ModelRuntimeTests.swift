#if !os(WASI)
import Foundation
import Testing
@testable import ModelStore

struct ModelRuntimeTests {
    @Test func aDistributionWithoutAlternateFilesRunsThePlatformDefault() {
        let d = ModelDistribution(repo: "r", revision: "v1", files: [.current: ["m.mlmodelc/"]])
        #expect(d.currentRuntime == .platformDefault)
        #expect(d.currentFiles == (ModelRuntime.platformDefault.inThisBuild ? ["m.mlmodelc/"] : nil))
        #expect(!d.hasFallback)
        #expect(d.platformDefault == d)
    }

    @Test func alternateFilesArePreferredOnlyWhereTheRuntimeIsCurrent() async {
        let d = ModelDistribution(repo: "r", revision: "v1", files: [.current: ["m.mlmodelc/"]],
                                  runtimeFiles: [.coreAI: ["m.aimodel/"]])
        if ModelRuntime.current == .coreAI {
            #expect(d.currentRuntime == .coreAI)
            #expect(d.currentFiles == ["m.aimodel/"])
            #expect(d.hasFallback)
            #expect(d.platformDefault.currentFiles == ["m.mlmodelc/"])
            #expect(!d.platformDefault.hasFallback)
        } else {
            #expect(d.currentRuntime == .platformDefault)
            #expect(d.currentFiles == (ModelRuntime.platformDefault.inThisBuild ? ["m.mlmodelc/"] : nil))
            #expect(!d.hasFallback)
        }
        let pinned = await d.resolving(.exact("v2"))
        #expect(pinned.revision == "v2")
        #expect(pinned.runtimeFiles == d.runtimeFiles)
    }

    @Test func theAntKernelsAreTheRuntimeOffApple() {
        let d = ModelDistribution(repo: "r", revision: "v1", files: [.apple: ["m.mlmodelc/"]],
                                  runtimeFiles: [.antKernels: ["ant/m.antk"]])
        #if (os(Linux) || os(Android)) && (arch(arm64) || arch(x86_64))
        #expect(ModelRuntime.current == .antKernels)
        #expect(d.currentFiles == ["ant/m.antk"])
        #expect(!d.hasFallback)
        #elseif os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
        #expect(ModelRuntime.current != .antKernels)
        #expect(d.currentFiles == ["m.mlmodelc/"])
        #endif
    }

    /// A model whose only files are the Ant Kernels', with this build among its targets, downloads them here, on an OS
    /// that ships Core AI too: Core AI is preferred only for a model that has Core AI files.
    @Test func aModelWithOnlyAntKernelsFilesDownloadsThemOnItsTargets() {
        let d = ModelDistribution(repo: "r", revision: "v1", files: [:], runtimeFiles: [.antKernels: ["ant/m.antk"]],
                                  antKernelsTargets: [.appleArm64, .linuxAndAndroid, .windowsX86_64])
        #expect(d.preferredRuntime(on: .appleArm64) == .antKernels)
        #expect(d.preferredRuntime(on: .appleX86_64) == .coreML)
        if d.antKernelsTargets.includesCurrent {
            #expect(d.preferredRuntime == .antKernels)
            #expect(d.currentRuntime == .antKernels)
            #expect(d.currentFiles == ["ant/m.antk"])
            #expect(!d.hasFallback)
        } else {
            #expect(d.currentFiles == nil)
        }
        #if (os(macOS) || os(iOS) || os(tvOS) || os(visionOS)) && arch(arm64)
        #expect(AntKernelsTargets.current == .appleArm64)
        #elseif os(macOS) && arch(x86_64)
        #expect(AntKernelsTargets.current == .appleX86_64)
        #elseif os(iOS) || os(tvOS) || os(visionOS)
        #expect(AntKernelsTargets.current.isEmpty)
        #endif
        // A model with Core AI files keeps Core AI first where the OS ships it.
        let both = ModelDistribution(repo: "r", revision: "v1", files: [.current: ["m.mlmodelc/"]],
                                     runtimeFiles: [.coreAI: ["m.aimodel/"], .antKernels: ["ant/m.antk"]],
                                     antKernelsTargets: [.appleArm64])
        if ModelRuntime.current == .coreAI { #expect(both.currentRuntime == .coreAI) }
    }

    /// `.everyRuntime` downloads the alternate's files and the platform default's in one list, the alternate's first,
    /// where an alternate is preferred; elsewhere it is the selected runtime's download.
    @Test func everyRuntimeListsTheAlternateThenThePlatformDefault() {
        let d = ModelDistribution(repo: "r", revision: "v1", files: [.current: ["m.tflite", "meta.json"]],
                                  runtimeFiles: [.antKernels: ["ant/m.antk", "meta.json"], .coreAI: ["m.aimodel/", "meta.json"]])
        if d.hasFallback {
            let every = d.everyRuntime
            #expect(every?.currentFiles == d.currentFiles! + ["m.tflite"])
            #expect(every?.repo == "r" && every?.revision == "v1")
            #expect(every?.hasFallback == false)
        } else {
            #expect(d.everyRuntime == nil)
        }
        #expect(ModelDistribution(repo: "r", revision: "v1", files: [.current: ["m.tflite"]]).everyRuntime == nil)
    }

    @Test func theRuntimeFollowsTheArtifactExtension() {
        #expect(ModelRuntime.inferred(fromPath: "/cache/clear-studio.aimodel") == .coreAI)
        #expect(ModelRuntime.inferred(fromPath: "clear-studio.mlmodelc") == .coreML)
        #expect(ModelRuntime.inferred(fromPath: "ant/clear-studio.antk") == .antKernels)
        #expect(ModelRuntime.inferred(fromPath: "weights.bin") == nil)
    }

    @Test func filesForARuntimeOutOfTheBuildRefuseBeforeAnyDownload() async throws {
        await ModelRuntime.$outOfBuild.withValue([ModelRuntime.platformDefault]) {
            let d = ModelDistribution(repo: "desert-ant-labs/no-such-model", revision: "v0.0.0",
                                      files: [.current: ["m.mlmodelc/"]], antKernelsTargets: [])
            #expect(!ModelRuntime.platformDefault.inThisBuild)
            #expect(d.currentFiles == nil && !d.hasFallback)
            #expect(!d.isInstalled())
            let dir = FileManager.default.temporaryDirectory.appendingPathComponent("outofbuild-\(UUID().uuidString)").path
            defer { try? FileManager.default.removeItem(atPath: dir) }
            await #expect { _ = try await d.resolve(cacheDirectory: dir) } throws: { error in
                guard case ModelStoreError.unsupportedPlatform = error else { return false }
                return true
            }
            #expect(!FileManager.default.fileExists(atPath: dir + "/m.mlmodelc"))
        }
    }

    @Test func noRuntimeIsLeftOutByDefault() {
        #expect(ModelRuntime.outOfBuild.isEmpty)
    }
}
#endif
