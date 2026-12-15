// The shared half of a catalog entry. Each model's own module (`Sources/Emo`,
// `Sources/Redact`, ...) holds only its data, so adding a model changes nothing here.

#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#else
import Foundation
#endif
import ModelStore
// `ModelIdentity`, which every declaration refines, with its `repo` and `sdkInfo`.
@_exported import Usage

/// One model in the Desert Ant Labs catalog that has files to fetch: its
/// identity (`ModelIdentity`, the base core's), where its files come from, and
/// which of them each platform needs.
public protocol ModelDeclaration: ModelIdentity {
    /// Files to download for each platform. Apple builds its Core ML programs from the listed weights.
    static var files: [ModelPlatform: [String]] { get }
    /// Files for other runtimes, including the native Ant Kernels.
    static var runtimeFiles: [ModelRuntime: [String]] { get }
    /// Devices that run the Ant Kernels directly. Other devices can use the same weights to build Core ML programs.
    static var antKernelsTargets: AntKernelsTargets { get }
    /// SHA-256 (lowercase hex) pinned per repo-relative file. The store refuses a pinned file with other bytes after a
    /// download, and the load refuses one before opening it, cached or placed in a directory, with ``refusal(_:)``.
    static var sha256: [String: String] { get }
    /// The model's own error for a file it can't open, such as a pinned file whose SHA-256 differs; `reason` names the
    /// file and both hashes. Defaults to ``ModelStoreError/pinMismatch(_:)``.
    static func refusal(_ reason: String) -> any Error

    /// The oldest OS that can run this model.
    static var osFloor: OSFloor { get }
    /// The runnable artifact for `platform`: the file the inference session is
    /// built from, as opposed to the sidecars around it.
    static func artifact(for platform: ModelPlatform) -> String
}

public extension ModelDeclaration {
    static var osFloor: OSFloor {
        files[.apple]?.contains(where: { $0.hasSuffix(".antk") }) == true ? .multifunction : .packageFloor
    }

    static var runtimeFiles: [ModelRuntime: [String]] { [:] }

    static var antKernelsTargets: AntKernelsTargets { .linuxAndAndroid }

    static var sha256: [String: String] { [:] }

    static func refusal(_ reason: String) -> any Error { ModelStoreError.pinMismatch(reason) }

    /// Everything an SDK needs to download, adopt, or verify its model.
    static var distribution: ModelDistribution {
        ModelDistribution(repo: repo, revision: revision, files: files, runtimeFiles: runtimeFiles,
                          antKernelsTargets: antKernelsTargets, sha256: sha256)
    }

    /// The runnable artifact on the platform being built for.
    static var artifact: String { artifact(for: ModelPlatform.current) }

    /// Whether this model ships anything for `platform`: its `files`, or a runtime's in `runtimeFiles` that runs
    /// there (the Ant Kernels' where ``antKernelsTargets`` include one of the platform's architectures).
    static func supports(_ platform: ModelPlatform) -> Bool {
        files[platform] != nil || runtimeFiles.keys.contains { $0.runs(on: platform, antKernelsTargets: antKernelsTargets) }
    }

    /// Resolve the model for `directory` (adopt files you placed there, else
    /// download to it); `nil` uses the managed platform cache. `scope` says
    /// whether a fallback runtime's files download too (see ``DownloadScope``).
    static func resolve(
        directory: String? = nil,
        cacheRoot: String? = nil,
        scope: DownloadScope = .selectedRuntime,
        progress: @Sendable @escaping (DownloadProgress) -> Void = { _ in }
    ) async throws -> StoredModel {
        try await distribution.resolve(cacheDirectory: directory, cacheRoot: cacheRoot, scope: scope, progress: progress)
    }

    /// Whether the model is usable offline for `directory`.
    static func isAvailable(directory: String? = nil, cacheRoot: String? = nil) -> Bool {
        distribution.isAvailable(cacheDirectory: directory, cacheRoot: cacheRoot)
    }
}

/// The oldest OS each Apple platform needs to run a model's artifact.
///
/// The SDK builds Core ML programs with the iOS 18 opset. Models that use the native kernels
/// can support older systems.
///
/// **This does not gate compilation.** `@available` cannot be computed from a value, so a
/// model that must not compile below some version still annotates its own declarations.
public struct OSFloor: Sendable, Equatable {
    public let iOS: Int
    public let macOS: Int
    public let tvOS: Int
    public let visionOS: Int
    public let watchOS: Int

    public init(iOS: Int, macOS: Int, tvOS: Int, visionOS: Int, watchOS: Int) {
        self.iOS = iOS; self.macOS = macOS; self.tvOS = tvOS
        self.visionOS = visionOS; self.watchOS = watchOS
    }

    /// What the SDK itself supports, for an artifact that adds no requirement: `Package.swift`'s `platforms`.
    public static let packageFloor = OSFloor(iOS: 17, macOS: 14, tvOS: 16, visionOS: 1, watchOS: 9)

    /// All generated Core ML programs use the iOS 18 opset, including the multifunction programs.
    public static let multifunction = OSFloor(iOS: 18, macOS: 15, tvOS: 18, visionOS: 2, watchOS: 11)

    /// Whether the running OS meets this floor.
    public var isSatisfiedHere: Bool {
        #if os(iOS)
        return ProcessInfo.processInfo.isOperatingSystemAtLeast(
            .init(majorVersion: iOS, minorVersion: 0, patchVersion: 0))
        #elseif os(macOS)
        return ProcessInfo.processInfo.isOperatingSystemAtLeast(
            .init(majorVersion: macOS, minorVersion: 0, patchVersion: 0))
        #elseif os(tvOS)
        return ProcessInfo.processInfo.isOperatingSystemAtLeast(
            .init(majorVersion: tvOS, minorVersion: 0, patchVersion: 0))
        #elseif os(visionOS)
        return ProcessInfo.processInfo.isOperatingSystemAtLeast(
            .init(majorVersion: visionOS, minorVersion: 0, patchVersion: 0))
        #elseif os(watchOS)
        return ProcessInfo.processInfo.isOperatingSystemAtLeast(
            .init(majorVersion: watchOS, minorVersion: 0, patchVersion: 0))
        #else
        return true          // non-Apple platforms do not run Core ML and are not gated by it
        #endif
    }

    /// A sentence a developer can act on, or nil when the OS is new enough.
    public func unmetReason(_ model: String) -> String? {
        isSatisfiedHere ? nil : "\(model) needs iOS \(iOS) / macOS \(macOS) / tvOS \(tvOS) / "
            + "visionOS \(visionOS) / watchOS \(watchOS); this system is older"
    }
}
