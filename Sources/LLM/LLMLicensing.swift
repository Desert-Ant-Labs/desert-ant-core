#if canImport(AntKernels)
#if os(Android)
import FoundationEssentials
#else
import Foundation
#endif
import Usage

extension LLMDescriptor {
    /// Curated descriptors shipped by Desert Ant Labs, indexed by catalog id.
    private static var curatedCatalog: [LLMDescriptor] {
        LLMDescriptor.silver + LLMDescriptor.standard
    }

    /// This LLM variant's identity for licensing: its exact catalog id and pinned revision for
    /// curated models, or `"llm"` for caller-constructed custom descriptors so private identifiers
    /// are never sent over the wire.
    package var sdkInfo: SDKInfo {
        guard let curated = Self.curatedCatalog.first(where: { $0.id == id }) else {
            return LLM.genericLicenseSDKInfo
        }
        let rawVersion = (revision ?? curated.revision ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let validVersion = rawVersion.count <= 64 && !rawVersion.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F })
            ? rawVersion : ""
        return SDKInfo(
            name: "LLM",
            version: defaultSDKVersion,
            model: curated.id,
            modelVersion: validVersion
        )
    }
}

extension LLM {
    /// Fallback licensing identity for a local or custom `.antk` file that does not match a curated catalog entry.
    package static var genericLicenseSDKInfo: SDKInfo {
        SDKInfo(name: "LLM", version: defaultSDKVersion, model: "llm", modelVersion: "")
    }

    /// Alternate published and CLI-discovered filenames mapped to their curated descriptor.
    private static let alternateFilenames: [(fileName: String, descriptor: LLMDescriptor)] = [
        ("qwen4-35b-a3b.antk", .qwen4_35B_A3BStandard),
        ("diffusion-gemma-26b-silver.antk", .diffusionGemma26BSilver),
        ("diffusion-gemma-26b-nl3.antk", .diffusionGemma26BSilver),
        ("diffusiongemma-26b-a4b-nl3.antk", .diffusionGemma26BSilver),
        ("diffusion-gemma-26b.antk", .diffusionGemma26BStandard),
        ("diffusion-gemma-26b-nl4.antk", .diffusionGemma26BStandard),
        ("inkling-2-mini.antk", .inkling2MiniStandard),
        ("qwen3.5-9b-silver.antk", .qwen35_9BSilver),
        ("qwen3.5-9b.antk", .qwen35_9BStandard),
        ("qwen3.5-9b-nl4.antk", .qwen35_9BStandard),
        ("gemma-4-e4b-silver.antk", .gemma4E4BSilver),
        ("gemma-4-e4b.antk", .gemma4E4BStandard),
        ("qwen3.5-4b-silver.antk", .qwen35_4BSilver),
        ("qwen3.5-4b.antk", .qwen35_4BStandard),
        ("qwen3.5-4b-nl4.antk", .qwen35_4BStandard),
        ("ministral3-3b-silver.antk", .ministral3_3BSilver),
        ("ministral-3-3b-silver.antk", .ministral3_3BSilver),
        ("ministral-3-3b.antk", .ministral3_3BStandard),
        ("gemma-4-e2b-silver.antk", .gemma4E2BSilver),
        ("gemma-4-e2b.antk", .gemma4E2BStandard),
        ("muse-glimmer-15-silver.antk", .museGlimmer15Silver),
        ("muse-glimmer-1.5.antk", .museGlimmer15Standard),
        ("muse-glimmer-15.antk", .museGlimmer15Standard),
    ]

    package static func descriptorFamilyID(_ descriptor: LLMDescriptor) -> UInt32 {
        descriptor.familyID
    }

    private static func matchCurated(fileName: String, familyID: UInt32) -> LLMDescriptor? {
        let lowered = fileName.lowercased()
        if let matched = (LLMDescriptor.silver + LLMDescriptor.standard).first(where: { descriptor in
            guard let file = descriptor.file else { return false }
            return URL(fileURLWithPath: file).lastPathComponent.lowercased() == lowered
                && descriptorFamilyID(descriptor) == familyID
        }) {
            return matched
        }
        return alternateFilenames.first(where: {
            $0.fileName == lowered && descriptorFamilyID($0.descriptor) == familyID
        })?.descriptor
    }

    /// Resolves the licensing identity for a local `.antk` file load. Checks the link name first
    /// (preserving Hugging Face snapshot filenames pointing to hashed blobs) and falls back to the
    /// resolved symlink target, always verifying the container family. Custom files fall back to `"llm"`.
    package static func licenseSDKInfo(forPath path: String, familyID: UInt32) -> SDKInfo {
        let url = URL(fileURLWithPath: path)
        if let matched = matchCurated(fileName: url.lastPathComponent, familyID: familyID) {
            return matched.sdkInfo
        }
        let resolvedName = url.resolvingSymlinksInPath().lastPathComponent
        if resolvedName != url.lastPathComponent,
           let matched = matchCurated(fileName: resolvedName, familyID: familyID) {
            return matched.sdkInfo
        }
        return genericLicenseSDKInfo
    }
}

enum LLMLicensing {
    /// Test hook overriding `licenseOnLoad` within the current task. Production always calls `licenseOnLoad`.
    @TaskLocal static var loadRecorder: LoadRecorder?
    /// Test hook overriding `licenseOnRun` within the current task. Production always calls `licenseOnRun`.
    @TaskLocal static var runRecorder: RunRecorder?

    // Structs, not bare closures: a release build on Xcode 26.6 crashes in TaskLocal.withValue when the
    // value is an optional closure.
    struct LoadRecorder: Sendable {
        let record: @Sendable (SDKInfo) -> Void
        init(_ record: @escaping @Sendable (SDKInfo) -> Void) { self.record = record }
    }
    struct RunRecorder: Sendable {
        let record: @Sendable (SDKInfo, String?) -> Void
        init(_ record: @escaping @Sendable (SDKInfo, String?) -> Void) { self.record = record }
    }

    /// Starts detached work for a run. A detached task drops task locals, so every entry point that
    /// leaves the caller's task starts here to keep the caller's device id and the run test hook.
    static func detached<T: Sendable>(
        priority: TaskPriority = .userInitiated,
        _ work: @escaping @Sendable () async throws -> T
    ) -> Task<T, Error> {
        let deviceId = InferenceContext.deviceId
        let runRecorder = runRecorder
        return Task.detached(priority: priority) {
            try await InferenceContext.$deviceId.withValue(deviceId) {
                try await $runRecorder.withValue(runRecorder, operation: work)
            }
        }
    }

    static func onLoad(_ sdk: SDKInfo) {
        if let loadRecorder {
            loadRecorder.record(sdk)
            return
        }
        licenseOnLoad(sdk)
    }

    static func onRun(_ sdk: SDKInfo, deviceId: String?) {
        if let runRecorder {
            runRecorder.record(sdk, deviceId)
            return
        }
        licenseOnRun(sdk, deviceId: deviceId)
    }
}
#endif
