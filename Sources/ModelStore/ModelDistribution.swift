/// Runtime platforms that can have independent model file manifests.
public enum ModelPlatform: String, Sendable, Hashable, CaseIterable {
    case apple
    case android
    case linux
    case windows
    case web

    public static var current: ModelPlatform {
        #if os(WASI)
        .web
        #elseif os(Android)
        .android
        #elseif os(Linux)
        .linux
        #elseif os(Windows)
        .windows
        #else
        .apple
        #endif
    }
}

/// The platform and architecture pairs a model's Ant Kernels path runs on: its download list and its loader both read
/// it from the model's declaration, so the files a device fetches are the ones its loader opens.
public struct AntKernelsTargets: OptionSet, Sendable, Hashable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }

    public static let linuxArm64 = AntKernelsTargets(rawValue: 1 << 0)
    public static let linuxX86_64 = AntKernelsTargets(rawValue: 1 << 1)
    public static let androidArm64 = AntKernelsTargets(rawValue: 1 << 2)
    public static let androidX86_64 = AntKernelsTargets(rawValue: 1 << 3)
    public static let windowsX86_64 = AntKernelsTargets(rawValue: 1 << 4)
    public static let windowsArm64 = AntKernelsTargets(rawValue: 1 << 5)
    /// macOS, iOS, tvOS and visionOS on arm64, the simulators included.
    public static let appleArm64 = AntKernelsTargets(rawValue: 1 << 6)
    /// macOS on x86_64, Intel Macs: the CPU kernels' x86 lanes (AVX2, AVX-VNNI, AVX-512), as on Linux. The simulators
    /// on an Intel Mac are not included.
    public static let appleX86_64 = AntKernelsTargets(rawValue: 1 << 7)
    /// Linux and Android on arm64 and x86_64: what every model's Ant path ran on before targets were declared.
    public static let linuxAndAndroid: AntKernelsTargets = [.linuxArm64, .linuxX86_64, .androidArm64, .androidX86_64]

    /// The pair this build runs on; empty where no Ant Kernels path exists (the web, the simulators on an Intel Mac,
    /// other architectures).
    public static var current: AntKernelsTargets {
        #if os(Android) && arch(arm64)
        .androidArm64
        #elseif os(Android) && arch(x86_64)
        .androidX86_64
        #elseif os(Linux) && arch(arm64)
        .linuxArm64
        #elseif os(Linux) && arch(x86_64)
        .linuxX86_64
        #elseif os(Windows) && arch(x86_64)
        .windowsX86_64
        #elseif os(Windows) && arch(arm64)
        .windowsArm64
        #elseif (os(macOS) || os(iOS) || os(tvOS) || os(visionOS)) && arch(arm64)
        .appleArm64
        #elseif os(macOS) && arch(x86_64)
        .appleX86_64
        #else
        []
        #endif
    }

    /// Whether this build's platform and architecture is one of these.
    public var includesCurrent: Bool { !intersection(.current).isEmpty }

    /// Every architecture of `platform` there is an Ant Kernels path for; empty for the web.
    public static func on(_ platform: ModelPlatform) -> AntKernelsTargets {
        switch platform {
        case .linux: [.linuxArm64, .linuxX86_64]
        case .android: [.androidArm64, .androidX86_64]
        case .windows: [.windowsX86_64, .windowsArm64]
        case .apple: [.appleArm64, .appleX86_64]
        case .web: []
        }
    }
}

public enum ModelRuntime: String, Sendable, Hashable, CaseIterable {
    case coreML = "coreml"
    case coreAI = "coreai"
    case antKernels = "antkernels"

    public static var platformDefault: ModelRuntime {
        ModelPlatform.current == .apple ? .coreML : .antKernels
    }

    public static var current: ModelRuntime {
        #if canImport(CoreAI)
        if #available(macOS 27.0, iOS 27.0, tvOS 27.0, visionOS 27.0, watchOS 27.0, *) { return .coreAI }
        #endif
        return platformDefault
    }

    public var inThisBuild: Bool { !Self.outOfBuild.contains(self) }

    @TaskLocal package static var outOfBuild: Set<ModelRuntime> = []

    public func runs(on platform: ModelPlatform, antKernelsTargets: AntKernelsTargets) -> Bool {
        switch self {
        case .coreML, .coreAI: platform == .apple
        case .antKernels: !antKernelsTargets.intersection(.on(platform)).isEmpty
        }
    }

    public static func inferred(fromPath path: String) -> ModelRuntime? {
        let name = path.split(separator: "/").last.map(String.init) ?? path
        if name.hasSuffix(".aimodel") { return .coreAI }
        if name.hasSuffix(".mlmodelc") || name.hasSuffix(".mlpackage") { return .coreML }
        if name.hasSuffix(".antk") { return .antKernels }
        return nil
    }
}

/// Which runtimes' files a download fetches.
public enum DownloadScope: Sendable, Hashable {
    /// The files of the runtime this device loads. Another runtime's files download only when a load falls back to it.
    case selectedRuntime
    /// The files of every runtime a load can fall back to, so the model loads offline whichever of them runs.
    case everyRuntime
}

/// A model's Hub declaration: the complete file list for each platform.
///
/// Each platform owns its own list, so artifacts and sidecars may differ
/// entirely. Core selects the current platform's list and handles download,
/// verification, caching, and local-directory validation. Turning a resolved
/// `StoredModel` into runtime assets is the model package's concern.
///
/// On Apple, the default files can include Ant Kernels weights. The SDK builds the Core ML
/// programs from those weights after the store has verified them.
public struct ModelDistribution: Sendable, Equatable {
    public let repo: String
    public let revision: String
    /// Repo entries per platform. Directory entries end in `/`.
    public let files: [ModelPlatform: [String]]
    /// Repo entries for a runtime other than the platform's default.
    public let runtimeFiles: [ModelRuntime: [String]]
    /// Where this model's Ant Kernels path runs (see ``AntKernelsTargets``).
    public let antKernelsTargets: AntKernelsTargets
    /// SHA-256 (lowercase hex) pinned per repo-relative file. A pinned file is checked after it downloads and again
    /// before the model opens, cached or placed in a directory: other bytes are ``ModelStoreError/pinMismatch(_:)``.
    public let sha256: [String: String]

    public init(repo: String, revision: String, files: [ModelPlatform: [String]],
                runtimeFiles: [ModelRuntime: [String]] = [:], antKernelsTargets: AntKernelsTargets = .linuxAndAndroid,
                sha256: [String: String] = [:]) {
        self.repo = repo
        self.revision = revision
        self.files = files
        self.runtimeFiles = runtimeFiles
        self.antKernelsTargets = antKernelsTargets
        self.sha256 = sha256
    }

    /// The runtime this device prefers for this distribution.
    public var preferredRuntime: ModelRuntime { preferredRuntime(on: .current) }

    /// The same for a platform and architecture `target` (for tests of every target on one host); Core AI only for
    /// this host's own target.
    public func preferredRuntime(on target: AntKernelsTargets) -> ModelRuntime {
        #if canImport(CoreAI)
        // A model without Core AI files goes on to its Ant Kernels targets: Title on Apple has no other file.
        if #available(macOS 27.0, iOS 27.0, tvOS 27.0, visionOS 27.0, watchOS 27.0, *), target == .current,
           runtimeFiles[.coreAI] != nil {
            return .coreAI
        }
        #endif
        return !antKernelsTargets.intersection(target).isEmpty ? .antKernels : .coreML
    }

    /// The runtime this device opens: the preferred one when this model ships files for it.
    public var currentRuntime: ModelRuntime {
        let r = preferredRuntime
        return (r.inThisBuild && runtimeFiles[r] != nil) ? r : .platformDefault
    }

    public var currentFiles: [String]? {
        let r = preferredRuntime
        if r == .antKernels && antKernelsTargets.intersection(.current).isEmpty { return defaultFiles }
        return (r.inThisBuild ? runtimeFiles[r] : nil) ?? defaultFiles
    }

    /// The platform default's files where this build carries its runtime.
    var defaultFiles: [String]? { ModelRuntime.platformDefault.inThisBuild ? files[.current] : nil }

    /// Whether the current runtime is an alternate the platform default can stand in for.
    public var hasFallback: Bool { currentRuntime != .platformDefault && defaultFiles != nil }

    /// The current runtime's files and the platform default's in one list, or nil without a fallback. The alternate's
    /// come first, so `runtime(of:)` reads the result as the alternate.
    public var everyRuntime: ModelDistribution? {
        guard hasFallback, let alternate = currentFiles, let fallback = files[.current] else { return nil }
        var every = alternate
        for f in fallback where !every.contains(f) { every.append(f) }
        return ModelDistribution(repo: repo, revision: revision, files: [.current: every], sha256: sha256)
    }

    /// The same slice of the repo on the platform's default runtime.
    public var platformDefault: ModelDistribution {
        ModelDistribution(repo: repo, revision: revision, files: files, antKernelsTargets: antKernelsTargets, sha256: sha256)
    }

    /// Download and verify the current platform's file list, returning the
    /// cached model directory. A no-op (no network) once cached.
    /// - Parameter cacheDirectory: an explicit directory for this model's files
    ///   (direct layout), or `nil` for the managed nested layout.
    /// - Parameter cacheRoot: the platform base under which the managed layout
    ///   lives (the app cache dir on Android, node `~/.cache` on the web).
    ///   Ignored on Apple/Linux, where FileManager supplies a per-app base.
    public func install(
        cacheDirectory: String? = nil,
        cacheRoot: String? = nil,
        progress: @Sendable @escaping (DownloadProgress) -> Void = { _ in }
    ) async throws -> StoredModel {
        _ = try requiredFiles()
        let store = try ModelStore.platformDefault(cacheRoot: cacheRoot)
        return try await store.download(spec(cacheDirectory), progress: progress)
    }

    /// Adopt model files from one local directory instead of downloading. The
    /// directory must contain the current platform's declared paths.
    public func load(from directory: String) throws -> StoredModel {
        let files = try StoredModel.platformLocal(rootPath: directory)
        try files.requireFiles(try requiredFiles())
        return files
    }

    /// Whether the current platform's files are cached and intact (offline).
    public func isInstalled(cacheDirectory: String? = nil, cacheRoot: String? = nil) -> Bool {
        guard currentFiles != nil,
              let store = try? ModelStore.platformDefault(cacheRoot: cacheRoot) else {
            return false
        }
        return store.isDownloaded(spec(cacheDirectory))
    }

    /// Directories of every downloaded version of this model's repo in the
    /// managed cache (see ``ModelStore/downloadedModels(repo:)``): one path per
    /// revision, its last component the revision itself.
    public func installedModels(cacheRoot: String? = nil) -> [String] {
        guard let store = try? ModelStore.platformDefault(cacheRoot: cacheRoot) else { return [] }
        return store.downloadedModels(repo: repo)
    }

    /// This distribution re-pointed at the concrete revision a
    /// ``RevisionRequirement`` resolves to (see
    /// ``ModelStore/resolveRevision(_:repo:)`` for the network/cache/fallback
    /// order). `exact` never touches the network.
    public func resolving(_ requirement: RevisionRequirement, cacheRoot: String? = nil) async -> ModelDistribution {
        if let revision = requirement.exactRevision {
            return ModelDistribution(repo: repo, revision: revision, files: files, runtimeFiles: runtimeFiles,
                                     antKernelsTargets: antKernelsTargets, sha256: revision == self.revision ? sha256 : [:])
        }
        guard let store = try? ModelStore.platformDefault(cacheRoot: cacheRoot) else { return self }
        let revision = await store.resolveRevision(requirement, repo: repo)
        return ModelDistribution(repo: repo, revision: revision, files: files, runtimeFiles: runtimeFiles,
                                     antKernelsTargets: antKernelsTargets, sha256: revision == self.revision ? sha256 : [:])
    }

    /// The downloaded revisions of this repo satisfying `requirement` (offline;
    /// the managed cache only). The best match is last-sorted by the
    /// requirement's own ordering via ``RevisionRequirement/bestMatch(in:)``.
    public func downloadedRevisions(satisfying requirement: RevisionRequirement,
                                    cacheRoot: String? = nil) -> [String] {
        guard let store = try? ModelStore.platformDefault(cacheRoot: cacheRoot) else { return [] }
        return store.downloadedRevisions(repo: repo).filter { requirement.bestMatch(in: [$0]) != nil }
    }

    /// Get the model for `cacheDirectory`, downloading it there on demand. Files
    /// you placed there yourself are adopted offline; our own cache is reused
    /// offline; otherwise the model is downloaded. `nil` uses the managed cache.
    /// This is the one call a model SDK needs to obtain its files.
    /// `scope` `.everyRuntime` also downloads the platform default's files where an alternate runtime is preferred,
    /// in the same download, so a load that falls back to them needs no network.
    public func resolve(
        cacheDirectory: String? = nil,
        cacheRoot: String? = nil,
        scope: DownloadScope = .selectedRuntime,
        progress: @Sendable @escaping (DownloadProgress) -> Void = { _ in }
    ) async throws -> StoredModel {
        try await resolve(cacheDirectory: cacheDirectory, everyRuntime: scope == .everyRuntime ? everyRuntime : nil) {
            try await $0.install(cacheDirectory: cacheDirectory, cacheRoot: cacheRoot, progress: progress)
        }
    }

    /// ``resolve(cacheDirectory:cacheRoot:scope:progress:)`` with the download in `install`, trying `every` (both
    /// runtimes' files) first when given.
    func resolve(
        cacheDirectory: String?, everyRuntime every: ModelDistribution? = nil,
        install: (ModelDistribution) async throws -> StoredModel
    ) async throws -> StoredModel {
        // The store checks the files it downloads against their pins, and again when they change on disk
        // (``ModelStore/isDownloaded(_:)``); files you placed are hashed here, on every load.
        if let placed = userPlacedFiles(cacheDirectory) {
            do {
                return try checkPins(placed)
            } catch ModelStoreError.pinMismatch(let reason) where hasFallback {
                // The alternate runtime's file isn't the pinned one: the platform default's files, when placed beside it.
                guard let fallback = platformDefault.userPlacedFiles(cacheDirectory) else { throw ModelStoreError.pinMismatch(reason) }
                return try platformDefault.checkPins(fallback).asFallback
            }
        }
        guard hasFallback else { return try await install(self) }
        // The alternate runtime's files are preferred, and the platform default's stand in when
        // they are not in `cacheDirectory` or not in the repo at this revision. Any other failure,
        // a cancellation or a server that didn't answer, is the caller's.
        if let placed = platformDefault.userPlacedFiles(cacheDirectory) { return try platformDefault.checkPins(placed).asFallback }
        // Both runtimes' files when the scope asks for them; a file missing from the repo hands the load to the
        // alternate alone, while a pin mismatch or a cancellation throws here rather than starting another download.
        if let every {
            do {
                return try every.checkPins(try await install(every))
            } catch let error as ModelStoreError where error.isMissingFile {}
        }
        do {
            return try await install(self)
        } catch let error as ModelStoreError where error.isMissingFile {
            return try await install(platformDefault).asFallback
        }
    }

    /// `files`, placed in a directory, when every pinned file of this platform's list has its pinned SHA-256, hashed
    /// now, before anything opens it.
    func checkPins(_ files: StoredModel) throws -> StoredModel {
        for path in currentFiles ?? [] {
            guard let pinned = sha256[path] else { continue }
            let actual = try files.sha256(path)
            guard actual == pinned.lowercased() else {
                throw ModelStoreError.pinMismatch("\(path) has sha256 \(actual), not the pinned \(pinned)")
            }
        }
        return files
    }

    /// Whether a load on the alternate runtime that failed with `error` hands the model to the platform
    /// default: its files are missing, or they didn't load or failed the runtime's self-test. A
    /// cancellation and a store failure such as ``ModelStoreError/unreachable(_:)`` are the caller's.
    public static func fallsBack(after error: any Error) -> Bool {
        if error is CancellationError { return false }
        if let error = error as? ModelStoreError { return error.isMissingFile }
        return true
    }

    /// The runtime selected by ``resolve``, or the one the files in a manually opened folder support.
    public func runtime(of files: StoredModel) -> ModelRuntime {
        if let runtime = files.runtimeOverride { return runtime }
        guard hasFallback, let alternate = runtimeFiles[preferredRuntime] else { return currentRuntime }
        return (try? files.requireFiles(alternate)) != nil ? preferredRuntime : .platformDefault
    }

    /// Whether the model is available offline for `cacheDirectory`: files you
    /// placed there, or our verified cache. An interrupted download is not.
    public func isAvailable(cacheDirectory: String? = nil, cacheRoot: String? = nil) -> Bool {
        userPlacedFiles(cacheDirectory) != nil || isInstalled(cacheDirectory: cacheDirectory, cacheRoot: cacheRoot)
            || (hasFallback && platformDefault.isAvailable(cacheDirectory: cacheDirectory, cacheRoot: cacheRoot))
    }

    /// Whether `cacheDirectory` holds this platform's files as you placed them there (not downloaded by the store).
    public func isUserPlaced(cacheDirectory: String) -> Bool {
        userPlacedFiles(cacheDirectory) != nil
    }

    /// Records the files you placed in `cacheDirectory` in its manifest, so they stay usable offline after another
    /// distribution downloads into the same folder (see ``ModelStore/record(_:)``).
    public func record(cacheDirectory: String, cacheRoot: String? = nil) async throws {
        let store = try ModelStore.platformDefault(cacheRoot: cacheRoot)
        try await store.record(spec(cacheDirectory))
    }

    /// Files present in `cacheDirectory` that you provided (no in-progress
    /// download bookkeeping), or `nil`. A `\(ModelStore.metadataDirectory)`
    /// marker means the location is download-managed, so its validity is gated
    /// by the verified manifest rather than mere file existence.
    private func userPlacedFiles(_ cacheDirectory: String?) -> StoredModel? {
        guard let cacheDirectory, let files = try? load(from: cacheDirectory),
              !files.exists(ModelStore.metadataDirectory) else { return nil }
        return files
    }

    private func requiredFiles() throws -> [String] {
        guard let files = currentFiles else {
            if self.files[.current] != nil, !ModelRuntime.platformDefault.inThisBuild {
                throw ModelStoreError.unsupportedPlatform("arm64 Windows is not supported by this model")
            }
            throw ModelStoreError.unsupportedPlatform(ModelPlatform.current.rawValue)
        }
        return files
    }

    private func spec(_ cacheDirectory: String?) -> ModelSpec {
        ModelSpec(
            repo: repo,
            revision: revision,
            files: currentFiles ?? [],
            cacheDirectory: cacheDirectory,
            sha256: sha256
        )
    }
}
