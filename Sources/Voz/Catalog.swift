#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
import FoundationEssentials
#else
import Foundation
#endif
import DesertAnt

/// The voz model: on-device speech recognition.
///
/// On Apple the runtime drives Core ML directly rather than going through
/// `InferenceSession`, because the things that make it fast - preallocated
/// buffers, `outputBackings`, and a lane-batched decode loop - are not
/// expressible through a generic run(inputs:outputs:) shape.
///
/// The web entry is the same pipeline compiled to wasm, on the Ant Kernels'
/// wasm build in ant-web, over the same file Linux and Android run.
///
/// Android, Linux and Windows run the same pipeline on the Ant Kernels, mel, encoder and decode step, for the Apple
/// reason: the decode loop dispatches hundreds of times per minute of audio and lives on preallocated buffers a
/// marshalling API takes away.
public enum VozModel: ModelDeclaration {
    public static let id = "voz"
    public static let product = "Voz"
    public static let revision = "v0.7.0"
    /// Matches VERSION (check:version enforces it; this repo releases as one).
    public static let sdkVersion = "7.1.1"
    public static let summary =
        "On-device speech recognition: transcripts with word-level timestamps, 25 languages."

    /// Core ML caches device-specific programs by path. Keep each generated program at a stable path.
    public static let encoder = "encoder.mlmodelc"
    public static let mel = "mel.mlmodelc"
    public static let decodeStep = "decoder.mlmodelc"

    /// The revision the browser's files are served from: the same tag as every other platform's.
    public static let webRevision = revision

    public static let webMeta = "meta.web.json"

    /// The encoder and decode step for the Ant Kernels: Q4 encoder, Q8 decode step (388 MB), mapped once. Android,
    /// Linux and Windows run them after the Ant Kernels' mel (AntMel.swift), which needs no file.
    public static let encoderCPU = "ant/encoder.antk"

    static let sidecars = ["meta.json", "vocab.json", "embedding.f16"]
    private static let inputs = [encoderCPU] + sidecars

    public static let files: [ModelPlatform: [String]] = [
        .apple: inputs,
        .web: [encoderCPU, webMeta, "vocab.json", "embedding.f16"],
    ]

    public static let runtimeFiles: [ModelRuntime: [String]] = [.antKernels: inputs]

    /// Where the Ant Kernels run Voz: every platform but Apple and the browser, on arm64 and x86_64.
    public static let antKernelsTargets: AntKernelsTargets = [.linuxAndAndroid, .windowsX86_64, .windowsArm64]

    /// The frames one decode step of the Ant Kernels' file reads: its `enc` input is one frame a lane. `meta.json`'s
    /// `decode_width` is Core ML's step.
    static let antDecodeWidth = 1

    public static func artifact(for platform: ModelPlatform) -> String {
        switch platform {
        case .web, .android, .linux, .windows: return encoderCPU
        default: return encoder
        }
    }

    /// Where the Ant Kernels run on this device, compiled with the SDK. Each Vulkan entry carries the layout we measured
    /// on that device class. vulkan.exact is approximate: it matches the CPU kernels on almost all audio, but very
    /// short windows (0.56s or less) can differ in a few tokens. So it runs only on a device class with committed gate
    /// results, judged by a cosine floor. Only the RTX 5090 has them. cuda.lut runs the int8 products with the lut scales
    /// on NVIDIA's CUDA, self-tested on its own numerics against a 2.5s voiced signal; it runs on the H200, the RTX 5090,
    /// the A100, the A40 and the L4, the classes with its gate results. Where both list a GPU, CUDA's entry runs first
    /// and vulkan.exact on the same GPU next. Every other device runs the default entry, the CPU kernels, on Windows too
    /// (see ``windowsPreferences``).
    public static let runtimePolicy = RuntimePolicy(preferences: sharedPreferences + windowsPreferences, fallback: .antCPU)

    static let sharedPreferences: [RuntimePolicy.Preference] = [
        // Fastest first (RuntimePolicy.preferences): with two gated GPUs in one machine, the earlier class's runs Voz.
        // The H200, the RTX 5090 and the A100 rank by their spec sheets' dense int8 throughput (1,979, 838 and 624 TOPS),
        // not a run side by side; the A40 before the L4 by their gate runs (1.7x).
        .init(deviceClass: .init(id: "nvidia-h200", vendor: 0x10de, computeCapability: [9, 0], nameEquals: "NVIDIA H200"),
              entries: [cudaLut(state: .on, evidence: "docs/notes/voz-gpu-gate/cuda-lut-h200.md"), .antCPU]),
        // Classes match whole names (and on CUDA the compute capability), never a piece of one: "RTX 5090" is also part
        // of the RTX 5090 Laptop GPU and the RTX 5090 D, "H200" of the GH200, and a MIG slice carries its card's name.
        // None of those was gated, so they run the default entry. No class bounds the driver: a driver released after
        // the gate runs the class's entries with the load-time self-test as their only gate, by ruling.
        .init(deviceClass: .init(id: "nvidia-rtx5090", vendor: 0x10de, nameEquals: "NVIDIA GeForce RTX 5090"),
              entries: [cudaLut(state: .on, evidence: "docs/notes/voz-gpu-gate/cuda-lut-rtx5090.md"),
                        vulkanExact(layout: .init(batch: 8, cpuSlots: 0), state: .on, evidence: "docs/notes/voz-gpu-gate/vulkan-rtx5090.md"),
                        .antCPU]),
        // Every A100 (40GB and 80GB, PCIe and SXM), and no other Ampere part: the A30 and A800 run the CPU kernels.
        // Matched by name, since CUDA lists no PCI device id.
        .init(deviceClass: .init(id: "nvidia-a100", vendor: 0x10de, computeCapability: [8, 0],
                                 names: ["NVIDIA A100-SXM4-40GB", "NVIDIA A100-SXM4-80GB", "NVIDIA A100-PCIE-40GB", "NVIDIA A100 80GB PCIe"]),
              entries: [cudaLut(state: .on, evidence: "docs/notes/voz-gpu-gate/cuda-lut-a100.md"), .antCPU]),
        // The A40 and the L4 give the A100's bytes, so its gate results cover them. Their whole names, since "NVIDIA A40"
        // is part of "NVIDIA RTX A4000" and "NVIDIA L4" of "NVIDIA L40" and "NVIDIA L40S", which stay on the CPU.
        .init(deviceClass: .init(id: "nvidia-a40", vendor: 0x10de, computeCapability: [8, 6], nameEquals: "NVIDIA A40"),
              entries: [cudaLut(state: .on, evidence: "docs/notes/voz-gpu-gate/cuda-lut-a40.md"), .antCPU]),
        .init(deviceClass: .init(id: "nvidia-l4", vendor: 0x10de, computeCapability: [8, 9], nameEquals: "NVIDIA L4"),
              entries: [cudaLut(state: .on, evidence: "docs/notes/voz-gpu-gate/cuda-lut-l4.md"), .antCPU]),
        .init(deviceClass: .init(id: "amd-780m", vendor: 0x1002, nameContains: "780M"),
              entries: [vulkanExact(layout: .init(batch: 8)), .antCPU]),
        .init(deviceClass: .init(id: "samsung-xclipse960", vendor: 0x144d, nameContains: "Xclipse 960"),
              entries: [vulkanExact(layout: .init(batch: 4)), .antCPU]),
    ]

    /// Windows runs a gated Ant Kernels GPU entry first, then the CPU kernels; a GPU with no entry here starts on the CPU
    /// kernels. Both run exact: their self-test passes only on the CPU kernels' bits, which each class's GPU gives, so a
    /// recording's first windows encode on the CPU kernels while the GPU opens and the transcript doesn't depend on how
    /// long the open took. Both classes passed bars 1, 2 and 4 on b0372933, and every bar runs again, with the speed
    /// check on the head that ships; a class that fails there turns off again. Windows' drivers only: the same GPUs on
    /// Linux have none.
    #if os(Windows)
    static let windowsPreferences: [RuntimePolicy.Preference] = [
        .init(deviceClass: arc140V, entries: [vulkanExact(layout: arc140VLayout, numerics: .exact, state: .on,
                                                          evidence: "docs/notes/voz-gpu-gate/vulkan-arc140v.md"), .antCPU]),
        .init(deviceClass: radeon820M, entries: [vulkanExact(layout: radeon820MLayout, numerics: .exact, state: .on,
                                                             evidence: "docs/notes/voz-gpu-gate/vulkan-radeon820m.md"), .antCPU]),
    ]
    #else
    static let windowsPreferences: [RuntimePolicy.Preference] = []
    #endif

    /// The Arc 140V and the Radeon 820M, as DXGI and Vulkan name them. The runtime policy's Windows classes are these.
    static let arc140V = RuntimePolicy.DeviceClass(id: "intel-arc-140v", vendor: 0x8086, nameContains: "Arc(TM) 140V")
    static let radeon820M = RuntimePolicy.DeviceClass(id: "amd-radeon-820m", vendor: 0x1002, nameContains: "820M")

    /// The Arc 140V's vulkan.exact layout: eight windows a batch on the e9 product, which keeps the epilogue in registers
    /// over 4 by 2 subgroups (the default tile stages through shared memory, which the Arc penalizes). Fastest of the
    /// register-epilogue tiles with the activation groups of 1024 inputs an AVX-VNNI host takes; same arithmetic, same
    /// transcript. Every window on the GPU.
    static let arc140VLayout = RuntimePolicy.Layout(batch: 8, product: "e9")

    /// The Radeon 820M's: two windows a batch from four GPU slots, so the next pair's mel runs while the GPU encodes, with
    /// three CPU slots beside it (the GPU alone at batch 4 ran slower than the CPU kernels: 2 compute units, 2.67 TOPS
    /// int8). Every second batch goes to a CPU slot, a fixed split: vulkan.exact is approximate, so which windows the CPU
    /// encodes changes the transcript, and a split that followed whichever slot finished first would give another
    /// transcript each run.
    static let radeon820MLayout = RuntimePolicy.Layout(batch: 2, gpuSlots: 4, cpuSlots: 3, cpuEvery: 2, decodeBeside: true)

    /// The cosine floor of vulkan.exact's self-test, the one the approximate entries use.
    static let vulkanCosine = 0.99

    /// vulkan.exact on one device class: the exact kernels, judged as approximate unless the class's self-test gives the
    /// CPU kernels' bits (`numerics: .exact`). Off without gate evidence.
    static func vulkanExact(layout: RuntimePolicy.Layout, numerics: RuntimePolicy.Numerics = .approximate,
                            state: RuntimePolicy.State = .off, evidence: String? = nil) -> RuntimePolicy.Entry {
        .init(id: "vulkan.exact", backend: .init("vulkan"), numerics: numerics, tolerance: vulkanCosine, layout: layout,
              state: state, evidence: evidence)
    }

    /// The cosine floor of cuda.lut's self-test, the lut itself on the voiced signal: room below working output that
    /// still catches stale or garbage output.

    static let cudaCosine = 0.98

    /// cuda.lut on one device class: the backend's default numerics (lin=q+lut), 8 windows a batch on 2 streams, every
    /// window on the GPU. Off without gate evidence. lin=q alone is cuda.q, once called cuda.exact: no CUDA path gives
    /// the CPU kernels' bits, so every one is approximate and gated per class, and no class runs cuda.q today.
    static func cudaLut(state: RuntimePolicy.State = .off, evidence: String? = nil) -> RuntimePolicy.Entry {
        .init(id: "cuda.lut", backend: .init("cuda"), numerics: .approximate, tolerance: cudaCosine,
              layout: .init(batch: 8, cpuSlots: 0, streams: 2), state: state, evidence: evidence)
    }

    /// A policy in place of `runtimePolicy`, for tests: bound with `withValue` around the model's load.
    @TaskLocal public static var runtimePolicyOverride: RuntimePolicy?

    /// The policy for the compute units an app picked: with `.cpuOnly`, only the default entry (the CPU kernels), so no
    /// GPU is listed or opened; otherwise whatever override is bound, else nil for the active policy. Off Apple
    /// platforms the policy already runs a GPU first where one passes, so `.cpuAndGPU` loads as `.all`, and `.cpuAndNPU`
    /// too, with no NPU path.
    public static func runtimePolicy(computeUnits: ComputeUnits) -> RuntimePolicy? {
        computeUnits == .cpuOnly ? .defaultOnly : runtimePolicyOverride
    }

    /// The policy for an app's GPU choice: `runtimePolicy(computeUnits:)` with `.all` for true and `.cpuOnly` for false.
    @available(*, deprecated, message: "Use runtimePolicy(computeUnits:)")
    public static func runtimePolicy(useGPU: Bool) -> RuntimePolicy? {
        runtimePolicy(computeUnits: useGPU ? .all : .cpuOnly)
    }

    /// `body` with the policy for `computeUnits` bound, so the Ant Kernels' GPU plan inside it sees the app's choice.
    static func withComputeUnits<T>(_ computeUnits: ComputeUnits, _ body: () throws -> T) rethrows -> T {
        try $runtimePolicyOverride.withValue(runtimePolicy(computeUnits: computeUnits), operation: body)
    }

    /// The policy a load uses: the override, else the compiled one with VOZ_GPU_POLICY (a policy's JSON, or a path to
    /// it) applied, else the compiled one. In a release build VOZ_GPU_POLICY only narrows the compiled policy: it turns
    /// entries off and adds blocks, never turns one on or lifts a block. Debug builds and bench builds (compiled with
    /// -D DESERTANT_BENCH) take it in place of the compiled policy. A VOZ_GPU_POLICY that doesn't read or parse changes
    /// nothing, with a warning saying why.
    public static var activeRuntimePolicy: RuntimePolicy {
        if let p = runtimePolicyOverride { return p }
        guard let v = ProcessInfo.processInfo.environment["VOZ_GPU_POLICY"], !v.isEmpty,
              let named = environmentPolicy(v) else { return runtimePolicy }
        return policy(compiled: runtimePolicy, environment: named)
    }

    /// VOZ_GPU_POLICY's policy: `value` is its JSON, or a path to it. nil, logged with the reason, when it doesn't read
    /// or parse.
    static func environmentPolicy(_ value: String) -> RuntimePolicy? {
        do {
            let data = value.hasPrefix("{") ? Data(value.utf8) : try Data(contentsOf: URL(fileURLWithPath: value))
            return try JSONDecoder().decode(RuntimePolicy.self, from: data)
        } catch {
            Log.warning("VOZ_GPU_POLICY is ignored, so the compiled policy runs: \(error)", source: id)
            return nil
        }
    }

    /// What VOZ_GPU_POLICY's policy makes of `compiled` in this build.
    static func policy(compiled: RuntimePolicy, environment: RuntimePolicy) -> RuntimePolicy {
        #if DEBUG || DESERTANT_BENCH
        return environment
        #else
        return compiled.restricted(by: environment)
        #endif
    }
}
