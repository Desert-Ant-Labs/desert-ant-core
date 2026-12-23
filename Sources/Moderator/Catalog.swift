import DesertAnt

/// The moderator model: on-device NSFW image detection.
public enum ModeratorModel: ModelDeclaration {
    public static let id = "moderator"
    public static let product = "Moderator"
    public static let revision = "v1.3.0"
    public static let sdkVersion = "7.1.1"
    public static let summary = "On-device NSFW image detection, trained only on licensed and synthetic data."

    /// The Core ML program the SDK builds on Apple platforms.
    public static let coreML = "moderator.mlmodelc"
    /// The Ant Kernels' file (int8 per output channel, 9.3 MB), fine-tuned in the kernels' own int8 arithmetic:
    /// Linux, Android, Windows and the browser.
    public static let antKernels = "ant/moderator.antk"
    /// Its Ant path runs on arm64 and x86-64 Linux, Android and Windows: elsewhere neither the download nor the loader
    /// takes it. On x86-64 Windows every kernel set gives the dot product lane's scores. Apple keeps Core ML, Intel Macs
    /// included.
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]

    /// Core ML on Apple. Everywhere else Moderator runs the Ant Kernels' file: the browser in ant-web, which fetches it
    /// itself.
    public static let files: [ModelPlatform: [String]] = [.apple: [antKernels]]

    /// Linux, Android and Windows run Moderator on the Ant Kernels only: a device they can't run on gets
    /// `ModeratorError.unsupported`.
    public static var runtimeFiles: [ModelRuntime: [String]] {
        #if arch(arm64) || arch(x86_64)
        [.antKernels: [antKernels]]
        #else
        [:]
        #endif
    }

    /// Both exports share one signature: `image` `[1, 384, 384, 3]` RGB pixels
    /// in `0...255`, and `scores` `[1, 5]`.
    public static func artifact(for platform: ModelPlatform) -> String {
        platform == .apple ? coreML : antKernels
    }
}
