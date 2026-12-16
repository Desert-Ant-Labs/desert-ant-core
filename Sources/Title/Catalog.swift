import DesertAnt
#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
import FoundationEssentials
#else
import Foundation
#endif

/// The title model: a short factual title and a one- to two-sentence description
/// for a passage of text.
///
/// Title runs one file, ``antKernels``, on the Ant Kernels everywhere it ships: Apple platforms, Android and Linux
/// (arm64 and x86_64), and Windows (x86_64). On an Apple GPU of the Apple7 family or later (M1 and A14 on), from
/// macOS 15 and iOS 18, the Metal decoder writes the replies once its self-test holds (see `runtimePolicy`); the CPU
/// kernels write them everywhere else: in the simulator, on older OS versions and GPUs, and after a Metal failure or a
/// memory warning. Off Apple, on a GPU class the policy turns on, CUDA (Linux, NVIDIA) and then Vulkan write them.
///
/// Writing a title is short autoregressive decode, which the Neural Engine is bandwidth-bound for, and Core ML can't
/// build a Neural Engine plan for the model. The `title-coreml/`, `title-coreai/` and `title-onnx/` exports in
/// `title-training/release/` are the losing exports kept as evidence, not a Core ML path waiting to be wired up.
///
public enum TitleModel: ModelDeclaration {
    public static let id = "title"
    public static let product = "Title"
    public static let revision = "v0.4.0"

    public static let sdkVersion = "7.0.1"
    public static let summary =
        "On-device titles and descriptions: a short factual title and a one- to two-sentence "
        + "description for any passage of text."

    /// Title's file for the Ant Kernels: a text decoder with the tokenizer and stop token inside. The CPU kernels and
    /// the Metal decoder read the same file.
    public static let antKernels = "ant/title.antk"

    public static let runtimeFiles: [ModelRuntime: [String]] = [.antKernels: [antKernels]]
    /// Every platform Title ships on: Apple arm64 (the CPU kernels' NEON lanes, and Metal where it serves), Intel Macs
    /// (the CPU kernels' AVX2 and AVX-512 lanes; Metal's entries match Apple GPU families only, so an Intel Mac's GPU
    /// never runs them), Linux and Android on arm64 and x86_64, and Windows on x86_64. Title has no other runtime, so a
    /// target left out here has no Title.
    public static let antKernelsTargets: AntKernelsTargets = [.appleArm64, .appleX86_64, .linuxAndAndroid, .windowsX86_64]

    /// No platform default: ``antKernels`` is Title's only file.
    public static let files: [ModelPlatform: [String]] = [:]

    /// Where Title's Ant Kernels run, compiled with the SDK. On an Apple GPU of the Apple7 family (M1, A14) or any later
    /// one, metal.q4 runs the 4-bit file on the GPU once its self-test holds the GPU's logits against the CPU kernels'
    /// (see `metalQ4`). The class names the lowest family rather than a list, so every later family, Apple11 and on,
    /// runs it the same way. Below Apple7, on a device whose self-test fails, and for any text the GPU fails on, the CPU
    /// kernels write the titles. Families without a gate run are on through the self-test alone.
    #if canImport(Metal)
    public static let runtimePolicy = RuntimePolicy(
        preferences: [.init(deviceClass: appleGPUs, entries: [metalQ4, .antCPU])],
        fallback: .antCPU)
    #else
    /// Off Apple platforms, where Title's decoder runs, per GPU class: on NVIDIA, cuda.q4 (the CUDA text decoder through
    /// libantcuda.so, Linux only, its self-test a short reply against the CPU kernels' token for token) first, the faster
    /// path where both run; vulkan.float (the decoder ops on Vulkan, float activations) where a class has gate evidence;
    /// else the CPU kernels. An entry is on only where its class's gate results are committed: cuda.q4 on the RTX 5090
    /// (docs/notes/title-cuda/rtx5090.md). The float paths agree with the PyTorch float reference, not with the CPU
    /// kernels' int8 bits, so each needs its own scored run per class before an app gets it. A phone class's entry also
    /// needs a long warm run-to-run identity result as its evidence (TitleRuntimePolicyTests).
    public static let runtimePolicy = RuntimePolicy(
        preferences: [
            .init(deviceClass: .init(id: "amd-780m", vendor: 0x1002, nameContains: "780M"), entries: [vulkanFloat(), .antCPU]),
            .init(deviceClass: .init(id: "intel-arc-140v", vendor: 0x8086, nameContains: "140V"), entries: [vulkanFloat(), .antCPU]),
            // The whole name: the RTX 5090 Laptop GPU and the RTX 5090 D, which hold it, were not gated. No driver
            // ceiling, by ruling: a later driver runs cuda.q4 with the load-time self-test as its only gate.
            .init(deviceClass: .init(id: "nvidia-rtx5090", vendor: 0x10de, nameEquals: "NVIDIA GeForce RTX 5090"),
                  entries: [cudaQ4(state: .on, evidence: "docs/notes/title-cuda/rtx5090.md"), vulkanFloat(), .antCPU]),
            .init(deviceClass: .init(id: "samsung-xclipse", vendor: 0x144d, nameContains: "Xclipse"), entries: [vulkanFloat(), .antCPU]),
            .init(deviceClass: .init(id: "qualcomm-adreno", vendor: 0x5143, nameContains: "Adreno"), entries: [vulkanFloat(), .antCPU]),
        ],
        fallback: .antCPU)

    /// The cosine floor of vulkan.float's self-test: the first step's logits against the CPU kernels'.

    static let vulkanCosine = 0.98

    static func vulkanFloat(state: RuntimePolicy.State = .off, evidence: String? = nil) -> RuntimePolicy.Entry {
        .init(id: "vulkan.float", backend: .init("vulkan"), numerics: .approximate, tolerance: vulkanCosine, state: state, evidence: evidence)
    }
    #endif

    /// Apple GPUs of the Apple7 family and later. Their device ids are MTLGPUFamily raw values, 1007 for Apple7. No
    /// ceiling on the family or the OS, by ruling: a family or OS released after the gate runs metal.q4 with the
    /// load-time self-test as its only gate.
    static let appleGPUs = RuntimePolicy.DeviceClass(id: "apple7-and-later", vendor: 0x106b, minDevice: 1007)

    /// metal.q4: the Metal text decoder on the shipped file at the prototype's M2 kernels. Approximate by design: the
    /// products take float inputs where the CPU kernels quantize them to int8, so a reply can part from the CPU's after
    /// some tokens. The self-test holds the cosine of the prompt's logits against the CPU kernels' at the lowest
    /// tolerance a measured family's gate runs gave; a device below it keeps the CPU kernels.
    static let metalQ4 = RuntimePolicy.Entry(id: "metal.q4", backend: .init("metal"), numerics: .approximate,
                                             tolerance: metalTolerance.values.min(), state: .on,
                                             evidence: "docs/notes/title-metal/README.md")

    /// Each measured family's cosine floor: 1 minus twice the worst distance from 1 seen in the family's runs (prefill
    /// or decode), rounded down to four places. The family's evidence file holds the runs.
    static let metalTolerance: [String: Double] = [
        "apple7": 0.9967, "apple8": 0.9968, "apple9": 0.9968, "apple10": 0.9967, "apple11": 0.9967,
    ]

    /// cuda.q4 on one device class: the CUDA text decoder on the shipped file, judged exact on the self-test's tokens.
    /// Off without gate evidence.
    static func cudaQ4(state: RuntimePolicy.State = .off, evidence: String? = nil) -> RuntimePolicy.Entry {
        .init(id: "cuda.q4", backend: .init("cuda"), numerics: .exact, state: state, evidence: evidence)
    }

    /// A policy in place of `runtimePolicy`, for tests: bound with `withValue` around the model's load.
    @TaskLocal public static var runtimePolicyOverride: RuntimePolicy?

    /// The policy a load uses: the override, else the compiled one with TITLE_GPU_POLICY (a policy's JSON, or a path
    /// to it) applied, else the compiled one. In a release build TITLE_GPU_POLICY only narrows the compiled policy;
    /// debug and bench builds (-D DESERTANT_BENCH) take it in place of the compiled one, so a gate can turn an entry on.
    /// A TITLE_GPU_POLICY that doesn't parse changes nothing.
    public static var activeRuntimePolicy: RuntimePolicy {
        if let p = runtimePolicyOverride { return p }
        guard let v = ProcessInfo.processInfo.environment["TITLE_GPU_POLICY"], !v.isEmpty else { return runtimePolicy }
        let data = v.hasPrefix("{") ? Data(v.utf8) : (try? Data(contentsOf: URL(fileURLWithPath: v)))
        guard let named = data.flatMap({ try? JSONDecoder().decode(RuntimePolicy.self, from: $0) }) else { return runtimePolicy }
        #if DEBUG || DESERTANT_BENCH
        return named
        #else
        return runtimePolicy.restricted(by: named)
        #endif
    }

    /// The Ant Kernels' file, the one artifact on every platform.
    public static func artifact(for platform: ModelPlatform) -> String { antKernels }
}
