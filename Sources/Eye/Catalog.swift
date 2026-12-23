import DesertAnt

/// The eye model: on-device photo understanding.
///
/// One artifact per platform carries every task as a named function, the same
/// names in Core ML and the Ant Kernels: `photo_peak` (the centre crop:
/// embedding, type, scenes, quality scores, peak moment), `spatial` (the whole
/// frame: attention map, people and pet boxes, shot type, crop scores),
/// `faces_analyze`, and one `sharp_<aspect>` per input shape. `eye_meta.json`
/// beside it names every output index and holds the decoding constants. Faces
/// are found by Face's detector (``FaceModel/detectorFiles``), which Eye
/// downloads from Face's repo, so an app with both downloads it once.
public enum EyeModel: ModelDeclaration {
    public static let id = "eye"
    public static let product = "Eye"
    public static let revision = "v1.2.0"
    public static let sdkVersion = "7.1.0"
    public static let summary = "On-device photo understanding: scenes, quality, faces, people, pets, crops and sharpness."
    /// `eye.mlmodelc` is a multifunction package, an iOS 18 feature.
    public static let osFloor = OSFloor.multifunction

    /// Output names and decoding constants.
    public static let meta = "eye_meta.json"
    /// The multifunction Core ML program the SDK builds on Apple platforms.
    public static let coreML = "eye.mlmodelc"
    /// The Ant Kernels' file (77 MB, int8 weights, f16 where the bar needs them, every function): Linux, Android and
    /// Windows, on arm64 and x86_64.
    public static let antKernels = "ant/eye.antk"
    /// The SHA-256 of ``antKernels`` at ``revision``. The loader opens no other file.
    public static let antKernelsSHA256 = "965d93eca0da175d61569ea88524f847aa54b58f5755b6e80f8be6f5861efe5c"
    /// Where the Ant Kernels run Eye. They are its only runtime off Apple platforms: elsewhere Eye throws
    /// ``EyeError/unsupported(_:)``.
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]

    /// Android, Linux and Windows download the sidecar alone unless the Ant Kernels run there (``runtimeFiles``), so
    /// a device outside ``antKernelsTargets`` resolves its files and gets ``EyeError/unsupported(_:)`` at load.
    public static let files: [ModelPlatform: [String]] = [
        .apple: inputs,
        .android: [meta],
        .linux: [meta],
        .windows: [meta],
        .web: [meta],
    ]

    /// What a WebAssembly core built without `DAL_WASM_ANT` throws as ``EyeError/unsupported(_:)``. The browser build
    /// runs Eye through ant-web.
    @_spi(EyeBindings) public static let webUnsupported = "Eye doesn't run in the browser yet: it runs only on the Ant Kernels off Apple platforms, "
        + "and their web path doesn't carry Eye. In Node, import @desert-ant-labs/eye/native."

    private static let inputs = [antKernels, meta]
    public static let runtimeFiles: [ModelRuntime: [String]] = [.antKernels: inputs]

    public static func artifact(for platform: ModelPlatform) -> String {
        switch platform {
        case .apple: coreML
        case .web: meta
        case .android, .linux, .windows: antKernels
        }
    }

    /// Sharpness inputs, `(height, width)`: a photo goes to the closest aspect.
    static let sharpShapes: [(aspect: String, height: Int, width: Int)] = [
        ("4x3", 576, 768), ("3x4", 768, 576), ("16x9", 432, 768), ("9x16", 768, 432),
    ]

    /// Every function the SDK runs: shared by Core ML and the Ant Kernels.
    public static let functions = ["photo_peak", "spatial", "faces_analyze"]
        + sharpShapes.map { "sharp_\($0.aspect)" }
}

#if os(Linux) || os(Android) || os(Windows)
extension EyeModel {
    /// Where Eye's Ant Kernels file runs off Apple platforms, per GPU class: vulkan.float (the image transformer's ops on
    /// Vulkan, float activations over the file's int8 and f16 weights) where the class passed the accuracy bar on the
    /// gate's 200 calibration photos and ran the per-photo sequence faster than the best CPU path, else the CPU kernels.
    /// An entry is on only where its evidence is committed (docs/notes/eye-gpu/). The load-time self-test holds every
    /// output of every function to `vulkanCosine` against the CPU kernels. Classes not named here (the Adreno 722 and 810,
    /// slower than their CPUs, the 810 outside the bar too) stay on the CPU kernels.
    public static let antRuntimePolicy = RuntimePolicy(
        preferences: [
            .init(deviceClass: .init(id: "nvidia-rtx5090", vendor: 0x10de, nameEquals: "NVIDIA GeForce RTX 5090"),
                  entries: [vulkanFloat(state: .on, evidence: "docs/notes/eye-gpu/rtx5090.md"), .antCPU]),
            .init(deviceClass: .init(id: "intel-arc-140v", vendor: 0x8086, nameContains: "140V"),
                  entries: [vulkanFloat(state: .on, evidence: "docs/notes/eye-gpu/arc-140v.md"), .antCPU]),
            .init(deviceClass: .init(id: "amd-780m", vendor: 0x1002, nameContains: "780M"),
                  entries: [vulkanFloat(state: .on, evidence: "docs/notes/eye-gpu/radeon-780m.md"), .antCPU]),
            .init(deviceClass: .init(id: "amd-radeon-820m", vendor: 0x1002, nameContains: "820M"),
                  entries: [vulkanFloat(state: .on, evidence: "docs/notes/eye-gpu/radeon-820m.md"), .antCPU]),
            .init(deviceClass: .init(id: "samsung-xclipse960", vendor: 0x144d, nameContains: "Xclipse 960"),
                  entries: [vulkanFloat(state: .on, evidence: "docs/notes/eye-gpu/xclipse-960-warm-identity.md"), .antCPU]),
        ],
        fallback: .antCPU)

    /// The self-test's floor: each output's cosine against the CPU kernels on its fixed image (0.99994 the lowest on
    /// every class gated, spatial's crop scores).
    static let vulkanCosine = 0.999

    static func vulkanFloat(state: RuntimePolicy.State = .off, evidence: String? = nil) -> RuntimePolicy.Entry {
        .init(id: "vulkan.float", backend: .init("vulkan"), numerics: .approximate, tolerance: vulkanCosine, state: state, evidence: evidence)
    }
}
#endif
