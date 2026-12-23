#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
import Foundation
@testable import LLM
import PlatformSupport
import Testing
@testable import Usage

private final class LicenseEventBox: @unchecked Sendable {
    private let lock = NSLock()
    private var _loads: [SDKInfo] = []
    private var _runs: [(sdk: SDKInfo, deviceId: String?)] = []

    func recordLoad(_ sdk: SDKInfo) {
        lock.withLock { _loads.append(sdk) }
    }

    func recordRun(_ sdk: SDKInfo, deviceId: String?) {
        lock.withLock { _runs.append((sdk, deviceId)) }
    }

    var loads: [SDKInfo] { lock.withLock { _loads } }
    var runs: [(sdk: SDKInfo, deviceId: String?)] { lock.withLock { _runs } }
}

@Suite struct LLMLicensingTests {
    private static let minimalTokenizerJSON = Data(#"""
    {
      "version": "1.0",
      "model": {
        "type": "BPE",
        "vocab": {
          "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7,
          "i": 8, "j": 9, "k": 10, "l": 11, "m": 12, "n": 13, "o": 14, "<eos>": 15
        },
        "merges": []
      },
      "added_tokens": [
        { "id": 15, "content": "<eos>", "special": true }
      ]
    }
    """#.utf8)

    private static func isValidServerModelID(_ id: String) -> Bool {
        guard !id.isEmpty, id.count <= 64 else { return false }
        let bytes = Array(id.utf8)
        guard let first = bytes.first,
              (first >= 0x61 && first <= 0x7A) || (first >= 0x30 && first <= 0x39) else { return false }
        return bytes.allSatisfy { ($0 >= 0x61 && $0 <= 0x7A) || ($0 >= 0x30 && $0 <= 0x39) || $0 == 0x2D }
    }

    #if canImport(Foundation) && !os(WASI)
    private static func seedCachedDescriptor(
        _ descriptor: LLMDescriptor,
        weightSourcePath: String,
        cacheRoot: URL
    ) throws -> LLMDescriptor {
        let repo = try #require(descriptor.repo)
        let revision = try #require(descriptor.revision)
        let file = try #require(descriptor.file)

        let weightBytes = try Data(contentsOf: URL(fileURLWithPath: weightSourcePath))
        let weightSha = SHA256.hexDigest([UInt8](weightBytes))

        let modelDir = cacheRoot
            .appendingPathComponent("desert-ant-models")
            .appendingPathComponent(repo)
            .appendingPathComponent(revision)
        let weightDest = modelDir.appendingPathComponent(file)
        try FileManager.default.createDirectory(
            at: weightDest.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try weightBytes.write(to: weightDest)

        let metaDir = modelDir.appendingPathComponent(".dal-meta")
        try FileManager.default.createDirectory(at: metaDir, withIntermediateDirectories: true)
        let manifest = [
            "DAL1",
            "R\t\(file)",
            "F\t\(file)\t\(weightBytes.count)\t\(weightSha)",
        ].joined(separator: "\n")
        try Data(manifest.utf8).write(to: metaDir.appendingPathComponent("manifest"))

        return LLMDescriptor(
            id: descriptor.id,
            displayName: descriptor.displayName,
            family: descriptor.family,
            origin: descriptor.origin,
            upstreamModel: descriptor.upstreamModel,
            upstreamLicense: descriptor.upstreamLicense,
            repo: repo,
            revision: revision,
            file: file,
            sha256: weightSha,
            chatFormat: descriptor.chatFormat,
            tokenizerFile: nil,
            approximateBytes: UInt64(weightBytes.count),
            estimatedMemoryBytes: UInt64(weightBytes.count),
            estimatedDirtyMemoryBytes: 64 * 1_048_576,
            minimumMemoryBytes: 0,
            isDiffusion: descriptor.isDiffusion,
            maxPositions: 32
        )
    }
    #endif

    @Test func curatedDescriptorsProduceExactValidUniqueLicensingIdentity() {
        let all = LLMDescriptor.silver + LLMDescriptor.standard
        let ids = Set(all.map(\.id))
        #expect(ids.count == all.count)

        for descriptor in all {
            let sdk = descriptor.sdkInfo
            #expect(sdk.name == "LLM")
            #expect(sdk.version == defaultSDKVersion)
            #expect(sdk.model == descriptor.id)
            #expect(Self.isValidServerModelID(descriptor.id))
            #expect(sdk.modelVersion == descriptor.revision)
            #expect(!(descriptor.revision ?? "").isEmpty)
            #expect((descriptor.revision ?? "").count <= 64)

            if let file = descriptor.file {
                let familyID: UInt32 = descriptor.isDiffusion
                    ? diffusionGemmaFamilyID
                    : descriptor.family.rawValue
                let resolved = LLM.licenseSDKInfo(forPath: "/tmp/models/\(file)", familyID: familyID)
                #expect(resolved == sdk)
            }
        }
        #expect(Self.isValidServerModelID(LLM.genericLicenseSDKInfo.model ?? ""))
    }

    @Test func customDescriptorsNeverLeakPrivateIdentifiers() {
        let custom = LLMDescriptor(
            id: "Acme_Internal/Secret-Model",
            family: .dense,
            upstreamLicense: "Apache-2.0",
            revision: "main-private-branch"
        )
        #expect(custom.sdkInfo == LLM.genericLicenseSDKInfo)
    }

    @Test func pathMatchingHandlesCaseAlternatesAndSymlinks() throws {
        // Case-insensitive match and alternate filename (qwen4-35b-a3b.antk).
        #expect(
            LLM.licenseSDKInfo(forPath: "/models/Qwen35-4B-Silver.ANTK", familyID: AntLLMFamily.qwen35.rawValue)
                == LLMDescriptor.qwen35_4BSilver.sdkInfo
        )
        #expect(
            LLM.licenseSDKInfo(forPath: "/models/ant/qwen4-35b-a3b.antk", familyID: AntLLMFamily.hybrid.rawValue)
                == LLMDescriptor.qwen4_35B_A3BStandard.sdkInfo
        )
        #expect(
            LLM.licenseSDKInfo(forPath: "/models/ant/ministral-3-3b-silver.antk", familyID: AntLLMFamily.dense.rawValue)
                == LLMDescriptor.ministral3_3BSilver.sdkInfo
        )
        #expect(
            LLM.licenseSDKInfo(forPath: "/models/ant/muse-glimmer-15-silver.antk", familyID: museGlimmerFamilyID)
                == LLMDescriptor.museGlimmer15Silver.sdkInfo
        )
        #expect(
            LLM.licenseSDKInfo(forPath: "/models/ant/muse-glimmer-1.5.antk", familyID: museGlimmerFamilyID)
                == LLMDescriptor.museGlimmer15Standard.sdkInfo
        )
        #expect(
            LLM.licenseSDKInfo(forPath: "/models/ant/muse-glimmer-15.antk", familyID: museGlimmerFamilyID)
                == LLMDescriptor.museGlimmer15Standard.sdkInfo
        )
        // Wrong family on alternate filename must still fall back to generic "llm".
        #expect(
            LLM.licenseSDKInfo(forPath: "/models/ant/qwen4-35b-a3b.antk", familyID: AntLLMFamily.dense.rawValue)
                == LLM.genericLicenseSDKInfo
        )
        #expect(
            LLM.licenseSDKInfo(forPath: "/models/ant/muse-glimmer-15-silver.antk", familyID: AntLLMFamily.dense.rawValue)
                == LLM.genericLicenseSDKInfo
        )

        #if !os(WASI) && !os(Windows)
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("llm-license-symlinks-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        // 1. Hugging Face Hub style: curated link name -> hashed blob target.
        let blobURL = dir.appendingPathComponent("deadbeef1234")
        try Data([0]).write(to: blobURL)
        let hfLinkURL = dir.appendingPathComponent("gemma4-e4b-silver.antk")
        try FileManager.default.createSymbolicLink(at: hfLinkURL, withDestinationURL: blobURL)
        #expect(
            LLM.licenseSDKInfo(forPath: hfLinkURL.path, familyID: AntLLMFamily.gemma4.rawValue)
                == LLMDescriptor.gemma4E4BSilver.sdkInfo
        )

        // 2. User convenience link: arbitrary link name -> curated target filename.
        let targetURL = dir.appendingPathComponent("qwen35-4b-silver.antk")
        try Data([0]).write(to: targetURL)
        let userLinkURL = dir.appendingPathComponent("current-model.antk")
        try FileManager.default.createSymbolicLink(at: userLinkURL, withDestinationURL: targetURL)
        #expect(
            LLM.licenseSDKInfo(forPath: userLinkURL.path, familyID: AntLLMFamily.qwen35.rawValue)
                == LLMDescriptor.qwen35_4BSilver.sdkInfo
        )
        #endif
    }

    #if canImport(Foundation) && !os(WASI)
    @Test func descriptorLoadAndSessionOpenReportExactModelOnce() async throws {
        let weightPath = try LLMModuleTests.makeTinyDense(tokenizerJSON: Self.minimalTokenizerJSON)
        defer { try? FileManager.default.removeItem(atPath: weightPath) }

        let cacheRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("llm-license-cache-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: cacheRoot) }

        let descriptor = try Self.seedCachedDescriptor(
            .ministral3_3BSilver,
            weightSourcePath: weightPath,
            cacheRoot: cacheRoot
        )
        let events = LicenseEventBox()

        let llm = try await LLMLicensing.$loadRecorder.withValue(.init { events.recordLoad($0) }) {
            try await LLM.load(
                descriptor,
                context: 32,
                threads: 1,
                cacheRoot: cacheRoot.path,
                checkHardware: false,
                backend: .cpu
            )
        }

        #expect(llm.licenseSDK.model == LLMDescriptor.ministral3_3BSilver.id)
        #expect(llm.licenseSDK.modelVersion == LLMDescriptor.ministral3_3BSilver.revision)
        #expect(events.loads == [descriptor.sdkInfo])

        let session = try await LLMLicensing.$loadRecorder.withValue(.init { events.recordLoad($0) }) {
            try await LLMSession.open(
                descriptor,
                context: 32,
                threads: 1,
                cacheRoot: cacheRoot.path,
                checkHardware: false,
                backend: .cpu
            )
        }
        #expect(session.licenseSDK == descriptor.sdkInfo)
        #expect(events.loads == [descriptor.sdkInfo, descriptor.sdkInfo])
    }
    #endif

    @Test func barePathLoadMatchesCuratedFilenameAndFamilyElseFallsBackToGenericLLM() throws {
        let qwenPath = try LLMModuleTests.makeTinyQwen35()
        let densePath = try LLMModuleTests.makeTinyDense(tokenizerJSON: Self.minimalTokenizerJSON)
        defer {
            try? FileManager.default.removeItem(atPath: qwenPath)
            try? FileManager.default.removeItem(atPath: densePath)
        }

        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("llm-license-paths-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        // 1. Matching filename + matching family -> exact curated model id & revision.
        let matchedURL = dir.appendingPathComponent("qwen35-4b-silver.antk")
        try FileManager.default.copyItem(at: URL(fileURLWithPath: qwenPath), to: matchedURL)

        // 2. Matching filename + mismatched family (dense container named qwen35-4b-silver.antk) -> generic "llm".
        let wrongFamilyDir = dir.appendingPathComponent("mismatch")
        try FileManager.default.createDirectory(at: wrongFamilyDir, withIntermediateDirectories: true)
        let wrongFamilyURL = wrongFamilyDir.appendingPathComponent("qwen35-4b-silver.antk")
        try FileManager.default.copyItem(at: URL(fileURLWithPath: densePath), to: wrongFamilyURL)

        // 3. Custom filename -> generic "llm".
        let customURL = dir.appendingPathComponent("custom-finetune.antk")
        try FileManager.default.copyItem(at: URL(fileURLWithPath: densePath), to: customURL)

        let events = LicenseEventBox()
        try LLMLicensing.$loadRecorder.withValue(.init { events.recordLoad($0) }) {
            let matched = try LLM.load(path: matchedURL.path, context: 32, threads: 1, backend: .cpu, checkHardware: false)
            #expect(matched.licenseSDK == LLMDescriptor.qwen35_4BSilver.sdkInfo)

            let mismatched = try LLM.load(path: wrongFamilyURL.path, context: 32, threads: 1, backend: .cpu, checkHardware: false)
            #expect(mismatched.licenseSDK == LLM.genericLicenseSDKInfo)

            let custom = try LLM.load(path: customURL.path, context: 32, threads: 1, backend: .cpu, checkHardware: false)
            #expect(custom.licenseSDK == LLM.genericLicenseSDKInfo)
        }

        #expect(events.loads == [
            LLMDescriptor.qwen35_4BSilver.sdkInfo,
            LLM.genericLicenseSDKInfo,
            LLM.genericLicenseSDKInfo,
        ])
    }

    @Test func failedLoadDoesNotTriggerLicensing() {
        let events = LicenseEventBox()
        LLMLicensing.$loadRecorder.withValue(.init { events.recordLoad($0) }) {
            #expect(throws: LLMError.self) {
                _ = try LLM.load(path: "/nonexistent/qwen4-35b-a3b-silver.antk", context: 32, backend: .cpu)
            }
        }
        #expect(events.loads.isEmpty)
    }

    @Test func allRunEntryPointsPropagateDeviceIdAcrossDetachedTasks() async throws {
        let weightPath = try LLMModuleTests.makeTinyDense(tokenizerJSON: Self.minimalTokenizerJSON)
        defer { try? FileManager.default.removeItem(atPath: weightPath) }

        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("llm-license-runs-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let namedURL = dir.appendingPathComponent("ministral-3-3b-silver.antk")
        try FileManager.default.copyItem(at: URL(fileURLWithPath: weightPath), to: namedURL)

        let events = LicenseEventBox()
        let llm = try LLMLicensing.$loadRecorder.withValue(.init { events.recordLoad($0) }) {
            try LLM.load(
                path: namedURL.path,
                chatFormat: .plain,
                context: 32,
                threads: 1,
                backend: .cpu,
                checkHardware: false
            )
        }
        let expectedSDK = LLMDescriptor.ministral3_3BSilver.sdkInfo
        #expect(events.loads == [expectedSDK])

        try await LLMLicensing.$runRecorder.withValue(.init { events.recordRun($0, deviceId: $1) }) {
            // All 6 one-shot LLM entry points.
            try InferenceContext.$deviceId.withValue("device-1") {
                _ = try llm.generate(prompt: [1, 2], options: LLMOptions(maxTokens: 1))
            }
            try await InferenceContext.$deviceId.withValue("device-2") {
                _ = try await llm.respond(to: "a", options: LLMOptions(maxTokens: 1))
            }
            try await InferenceContext.$deviceId.withValue("device-3") {
                _ = try await llm.respond(to: [.user("a")], options: LLMOptions(maxTokens: 1))
            }
            try await InferenceContext.$deviceId.withValue("device-4") {
                for try await _ in llm.stream("a", options: LLMOptions(maxTokens: 1)) {}
            }
            try await InferenceContext.$deviceId.withValue("device-5") {
                for try await _ in llm.stream([.user("a")], options: LLMOptions(maxTokens: 1)) {}
            }
            try await InferenceContext.$deviceId.withValue("device-6") {
                for try await _ in llm.stream(prompt: [1, 2], options: LLMOptions(maxTokens: 1)) {}
            }

            // All 7 LLMSession entry points.
            let session = try llm.session()
            try InferenceContext.$deviceId.withValue("device-7") {
                try session.prefill(tokens: [1, 2], resetCache: true)
            }
            try InferenceContext.$deviceId.withValue("device-8") {
                _ = try session.send(tokens: [3], options: LLMOptions(maxTokens: 1))
            }
            try InferenceContext.$deviceId.withValue("device-9") {
                _ = try session.generate(prompt: [1, 2], options: LLMOptions(maxTokens: 1))
            }
            try await InferenceContext.$deviceId.withValue("device-10") {
                _ = try await session.respond(to: "a", options: LLMOptions(maxTokens: 1))
            }
            try await InferenceContext.$deviceId.withValue("device-11") {
                _ = try await session.respond(to: [.user("a")], options: LLMOptions(maxTokens: 1))
            }
            try await InferenceContext.$deviceId.withValue("device-12") {
                for try await _ in session.stream("a", options: LLMOptions(maxTokens: 1)) {}
            }
            try await InferenceContext.$deviceId.withValue("device-13") {
                for try await _ in session.stream([.user("a")], options: LLMOptions(maxTokens: 1)) {}
            }
        }

        let runs = events.runs
        #expect(runs.count == 13)
        #expect(runs.allSatisfy { $0.sdk == expectedSDK })
        #expect(runs.map(\.deviceId) == (1...13).map { "device-\($0)" })
    }

    // Exercises the real `licenseOnRun` path on the shared client when pointing at a closed local port.
    @Test(.enabled(if: defaultPlatform == "server" && hostProvidedLicenseEndpoint()?.hasPrefix("http://127.0.0.1:") == true))
    func realRunWithDeviceIdStartsDeviceLicenseHoldForExactModel() throws {
        let weightPath = try LLMModuleTests.makeTinyDense(tokenizerJSON: Self.minimalTokenizerJSON)
        defer { try? FileManager.default.removeItem(atPath: weightPath) }

        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("llm-license-e2e-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let namedURL = dir.appendingPathComponent("ministral-3-3b-silver.antk")
        try FileManager.default.copyItem(at: URL(fileURLWithPath: weightPath), to: namedURL)

        let llm = try LLM.load(path: namedURL.path, chatFormat: .plain, context: 32, threads: 1, backend: .cpu, checkHardware: false)
        let device = "llm-license-test-\(systemNowMs())"
        try InferenceContext.$deviceId.withValue(device) {
            _ = try llm.generate(prompt: [1, 2], options: LLMOptions(maxTokens: 1))
        }

        #expect(!DeviceLicenseClient.shared.holds.begin(
            deviceId: device,
            model: LLMDescriptor.ministral3_3BSilver.id,
            at: systemNowMs()
        ))
    }
}
#endif
