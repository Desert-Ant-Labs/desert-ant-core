// swift-tools-version: 6.2
import PackageDescription
import Foundation

// Shared package for Desert Ant Labs' on-device model SDKs.
//
// The wasm backends need JavaScriptKit, which pulls swift-syntax (macros). A
// package dependency cannot carry a platform condition -- only the *product*
// dependencies below can -- so declaring it unconditionally makes every consumer
// (iOS, macOS, Linux, Android) clone JavaScriptKit + swift-syntax and build the
// host macro plugins, for code that is entirely `#if os(WASI)`. It also breaks
// Android's static-stdlib link, where host macros conflict with `-resource-dir`.
//
// So JavaScriptKit is opt-in: only a build that actually targets wasm sets
// DAL_WASM_BUILD=1, which is `mise run test:wasi` and `mise run build:wasm`.
// A wasm task that forgets it fails with "no product named
// 'EmoWeb'", because the *Web products below are declared with it. Everyone else
// resolves a graph without it. SWIFT_ANDROID_STATIC_BUILD stays honoured as a
// hard opt-out so an Android build can never pick it up by accident.
//
// `Package.resolved` differs between the two modes (SwiftPM prunes unused pins),
// which is why it stays gitignored -- switching modes just re-resolves.

let wasmBuild = ProcessInfo.processInfo.environment["DAL_WASM_BUILD"] != nil
let noJavaScriptKit = !wasmBuild
    || ProcessInfo.processInfo.environment["SWIFT_ANDROID_STATIC_BUILD"] != nil

// The Ant Kernels: CPU kernels for Voz's encoder and decode step, for image models and for Title, one build for every CPU
// of an architecture: each instruction set's kernels are compiled with their own target attributes and picked at load.
// Not on wasm, which has no threads or memory maps to run them on.
//
// Every target that links the Ant Kernels uses one of the two edges below, never its own platform list. The Swift Build
// backend (Xcode, and SwiftPM's default from 6.4) flattens a target's transitive dependencies and keeps the first edge's
// platform condition for a target it meets twice, so an edge naming fewer platforms can drop the Ant Kernels on the
// others for every target that reaches both: an Apple-only edge on Title once dropped them on Linux, and a Linux-only
// edge on Inference once dropped them on Apple.
//
// `antKernels` is for the targets that run them on Apple too (Title's Metal decoder and its CPU reference) and for any
// target that reaches one of those: it goes first in that target's list. `antKernelsOffApple` is for the targets that
// run them only on Linux, Android and Windows (Inference, Voz): on Apple, Swift metadata keeps the module alive past
// dead-stripping, and an iOS app linking Voz alone grew 578KB with the Ant Kernels in it.
let antKernelsApplePlatforms: [Platform] = [.macOS, .iOS, .tvOS, .visionOS]
// WEB PROTOTYPE: DAL_WASM_SIMD=simd128 or relaxed builds the CPU kernels for wasm32 with that instruction
// set and gives Voz the Ant Kernels on WASI; DAL_ANT_MAC=1 adds AntEncRun, the native encoder the wasm and WebGPU outputs
// are checked against, and gives Voz the web engine on macOS for VozAntRun, the same pipeline on the native kernels.
let wasmSimd = ProcessInfo.processInfo.environment["DAL_WASM_SIMD"]
// The switch for the code that runs on the Ant Kernels in wasm: only DAL_WASM_SIMD's build has them. `canImport` alone
// is no test, since a module elsewhere in the graph can be importable without its C half.
let wasmAnt: [SwiftSetting] = wasmSimd != nil ? [.define("DAL_WASM_ANT")] : []
let antMac = ProcessInfo.processInfo.environment["DAL_ANT_MAC"] != nil
let wasiTestFilesEnabled = ProcessInfo.processInfo.environment["DAL_WASI_TEST_FILES"] != nil
let androidBuild = ProcessInfo.processInfo.environment["SWIFT_ANDROID_STATIC_BUILD"] != nil
let androidAbi = ProcessInfo.processInfo.environment["DAL_ANDROID_ABI"] ?? "arm64-v8a"
let antKernelsOffApplePlatforms: [Platform] = [.linux, .android, .windows] + (wasmSimd != nil ? [.wasi] : [])
let antKernelsPlatforms: [Platform] = antKernelsApplePlatforms + antKernelsOffApplePlatforms

// DAL_KERNELS_PATH=<path to a local AntKernels Swift package> links AntKernels and its C targets directly from source
// instead of the pinned binary artifacts, for fast incremental kernel and SDK development.
let localKernelsPath: String? = {
    guard let p = ProcessInfo.processInfo.environment["DAL_KERNELS_PATH"], !p.isEmpty else { return nil }
    return p
}()
let localKernelsPackage: String? = localKernelsPath.map {
    URL(fileURLWithPath: $0, relativeTo: URL(fileURLWithPath: Context.packageDirectory))
        .standardizedFileURL.lastPathComponent
}
let localKernelsDependencies: [Package.Dependency] = localKernelsPath.map { [.package(path: $0)] } ?? []

func kernelDep(_ name: String, condition: TargetDependencyCondition? = nil) -> Target.Dependency {
    if let pkg = localKernelsPackage {
        return .product(name: name, package: pkg, condition: condition)
    }
    return .target(name: name, condition: condition)
}

let antKernels: Target.Dependency = kernelDep("AntKernels", condition: .when(platforms: antKernelsPlatforms))
let antCompile: Target.Dependency = .target(name: "AntCompile", condition: .when(platforms: [.macOS, .iOS, .tvOS, .visionOS, .watchOS]))
let antKernelsOffApple: Target.Dependency = localKernelsPath != nil
    ? antKernels
    : kernelDep("AntKernels", condition: .when(platforms: antKernelsOffApplePlatforms))

// Xet is opt-in for the same graph reason, though not for a macro: swift-xet is pure Swift with no
// plugin, but it pulls swift-nio, async-http-client and swift-nio-transport-services, and a
// package dependency cannot carry a platform condition. Declared as a default trait it would
// make every Linux, Android and wasm build clone and resolve the NIO stack for a transport only
// Apple platforms ever construct (and Android's static-stdlib link has no appetite for NIO's C
// targets). The product edge below carries both conditions, so even with the trait enabled the
// module is absent from a non-Apple build -- which is exactly what `#if canImport(Xet)` in
// Sources/ModelStore/XetTransport.swift tests.
//
// A consumer opts in with:  .package(url: ..., traits: ["Xet"])
// and gets chunk-deduplicated, parallel CAS downloads of the weights. Without it the store
// keeps the single-stream URLSession path, which is also what the Xet transport falls back to,
// so nothing about a model's files or their verification changes either way.
let xetDependencies: [Package.Dependency] = [
    .package(url: "https://github.com/huggingface/swift-xet.git", from: "0.2.3"),
]
let xetProducts: [Target.Dependency] = [
    .product(name: "Xet", package: "swift-xet",
             condition: .when(platforms: [.iOS, .macOS, .tvOS, .visionOS], traits: ["Xet"])),
]

let jsDependencies: [Package.Dependency] = noJavaScriptKit ? [] : [
    .package(url: "https://github.com/swiftwasm/JavaScriptKit", from: "0.56.1"),
]
let jsWasi: [Target.Dependency] = noJavaScriptKit ? [] : [
    .product(name: "JavaScriptKit", package: "JavaScriptKit", condition: .when(platforms: [.wasi])),
]
let jsEventLoop: [Target.Dependency] = noJavaScriptKit ? [] : [
    .product(name: "JavaScriptEventLoop", package: "JavaScriptKit", condition: .when(platforms: [.wasi])),
]
let jsTestSupport: [Target.Dependency] = noJavaScriptKit ? [] : [
    .product(name: "JavaScriptEventLoopTestSupport", package: "JavaScriptKit", condition: .when(platforms: [.wasi])),
]

// This is the only SwiftPM model list. Target-specific differences live here.
struct ModelPackage {
    let name: String
    var dependencies: [Target.Dependency] = []
    var resources: [Resource] = []
    var testDependencies: [Target.Dependency] = []
    /// Where the target's sources are, when not `Sources/<name>`. Its `Web/` entry
    /// point stays at `Sources/<name>/Web`.
    var path: String? = nil
    var testResources: [Resource] = []
    /// Whether this model has a `Web/` entry point and so a wasm product.
    var web: Bool = true
    /// Whether this model gets a `Node` dynamic library.
    var nodeLibrary: Bool = true
    var shipsOnAndroid = true
}

let models: [ModelPackage] = [
    .init(name: "Emo", testResources: [.copy("Resources/emo_ranking_golden.json")]),
    .init(name: "Clips", dependencies: ["Transcript"]),
    .init(
        name: "Clear",
        dependencies: ["AudioIO", "AudioDSP"],
        testDependencies: ["AudioIO"]
    ),
    .init(
        name: "Redact",
        dependencies: [.product(name: "RealModule", package: "swift-numerics")],
        testResources: [.copy("Resources/deterministic_corpus.json"), .copy("Resources/output_parity.json")]
    ),
    .init(
        name: "Uhm",
        dependencies: ["AudioIO", "AudioDSP"],
        testDependencies: ["AudioIO"],
        testResources: [.copy("Resources/filler-uh.wav"), .copy("Resources/filler-uh-attribution.md")]
    ),
    .init(
        name: "Groove",
        dependencies: ["AudioIO", "AudioDSP"],
        testResources: [
            .copy("Resources/groove_frontend_golden.json"),
            .copy("Resources/groove_analysis_golden.json"),
            .copy("Resources/groove_pipeline_golden.json"),
            .copy("Resources/groove_meta.json"),
            .copy("Resources/mel_filters.f32"),
        ]
    ),
    .init(
        name: "Ear",
        dependencies: ["AudioIO", "AudioDSP"],
        testResources: [.copy("Resources/ear_frontend_golden.json"), .copy("Resources/ear-parity.json"),
                        .copy("Resources/tiny_ear.antk")]
    ),
    // Five graphs tiled over a recording: Core ML programs on Apple platforms; elsewhere two
    // Ant Kernels files, `who.antk` for the windows' graphs and `voice.antk` for the voice graph.
    // The frontend runs on Accelerate or on plain arithmetic.
    .init(
        name: "Who",
        dependencies: ["AudioIO", .product(name: "RealModule", package: "swift-numerics")],
        testDependencies: ["AudioIO"],
        testResources: [
            .copy("Resources/who_frontend_golden.json"),
            .copy("Resources/who_parity_golden.json"),
            .copy("Resources/who_speech_sdk_golden.json"),
        ]
    ),
    .init(
        name: "Gist",
        dependencies: [.product(name: "RealModule", package: "swift-numerics")],
        testResources: [
            .copy("Resources/gist-sdk-oracle.json"),
            .copy("Resources/gist-feature-oracle.json"),
            .copy("Resources/gist_ranking_golden.json"),
        ]
    ),
    // The geometric fitters and snapping replace `simd` (Apple-only) with a
    // portable V2, so their transcendental math comes from swift-numerics.
    .init(
        name: "Shapes",
        dependencies: [.product(name: "RealModule", package: "swift-numerics")]
    ),
    // One multifunction model (a Core ML or Ant Kernels function per task);
    // pure-Swift Pillow resampling, whose Lanczos and bicubic kernels need sin.
    // Faces come from Face's detector (and faceprints from its embedder), in
    // FaceCore, which Eye re-exports for the types it shares with Face.
    .init(
        name: "Eye",
        dependencies: ["FaceCore", .product(name: "RealModule", package: "swift-numerics")],
        testResources: [
            .copy("Resources/eye_golden.json"),
            .copy("Resources/eye_fixture.gray"),
            .copy("Resources/eye_tag_cases.json"),
        ]
    ),
    // Image in, pure-Swift resampling (bit-exact with the Pillow eval pipeline). On arm64 Linux and Android
    // the Ant Kernels run it when the model directory has their file.
    .init(
        name: "Moderator",
        testResources: [
            .copy("Resources/moderator_golden.json"),
            .copy("Resources/sfw_beach.png"),
        ]
    ),
    // Text in, a byte-fallback BPE tokenizer in pure Swift, one graph per runtime under a folder per
    // runtime on the Hub; nothing beyond the core.
    .init(
        name: "Toxic",
        testResources: [
            .copy("Resources/toxic_golden.json"),
            .copy("Resources/toxic_tokenizer_oracle.json"),
            .copy("Resources/toxic_table_oracle.json"),
        ]
    ),
    .init(
        name: "Align",
        dependencies: ["AudioDSP", .product(name: "RealModule", package: "swift-numerics"), "TextNormalization"],
        testResources: [
            .copy("Resources/golden.json"),
            .copy("Resources/calibration_golden.json"),
        ]
    ),
] + [
    // Title runs on the Ant Kernels everywhere. On Apple platforms Metal writes the replies where the runtime policy
    // turns it on and its self-test holds; elsewhere Vulkan (CAntGPU, the decoder ops in AntGPU.swift) and on Linux
    // CUDA (through the shim) where the policy turns them on; the CPU kernels write them everywhere else and for any
    // text the GPU fails on. The CUDA shim and its fake build on Apple platforms too, for the fake's tests. In the
    // browser its core is the CPU kernels' wasm build, relaxed SIMD and SIMD128 (build:wasm builds both).
    ModelPackage(name: "Title",
                 dependencies: [.byName(name: "Transcript"), antKernels,
                                kernelDep("CAntGPU", condition: .when(platforms: [.linux, .android, .windows])),
                                kernelDep("CAntCUDAShim", condition: .when(platforms: [.macOS, .iOS, .tvOS, .visionOS, .linux, .android]))],
                 testDependencies: [kernelDep("CAntCUDAFake", condition: .when(platforms: [.macOS, .iOS, .tvOS, .visionOS, .linux, .android]))],
                 nodeLibrary: false),
    // The SDK half of Face (the library, grouping, the bindings); the detector,
    // the embedder and the catalog are FaceCore's (see `faceCoreTargets`).
    ModelPackage(name: "Face",
                 dependencies: ["FaceCore"],
                 testDependencies: ["FaceCore"],
                 path: "Sources/Face/SDK",
                 testResources: [
                     .copy("Resources/face_golden.json"),
                     .copy("Resources/single_a1.png"),
                     .copy("Resources/single_a2.png"),
                     .copy("Resources/single_b1.png"),
                     .copy("Resources/group.png"),
                     .copy("Resources/empty.png"),
                     .copy("Resources/aligned_a1.png"),
                     .copy("Resources/single_a1.rgb"),
                     .copy("Resources/single_a2.rgb"),
                     .copy("Resources/single_b1.rgb"),
                     .copy("Resources/group.rgb"),
                     .copy("Resources/empty.rgb"),
                     .copy("Resources/aligned_a1.rgb"),
                 ]),
]
let modelDependencies: [Target.Dependency] = models.map { .byName(name: $0.name) }

// Tongue is a pure model: a 2 MB int8 head plus a frozen normalizer/router
// specification, no inference runtime and no model download; the weights ship
// as target resources. It depends on the base core alone.
// What Face shares with Eye: the catalog, the detector and the embedder, and the
// types both return. Not a model (check:isolation lets two models share it), so
// Eye reaches Face's detector without carrying the Face SDK. It is
// `Sources/Face` itself, so `Sources/Face/Catalog.swift` stays where every tool
// that reads a model's catalog looks; the Face target is `Sources/Face/SDK`.
let faceCoreTargets: [Target] = [
    .target(
        name: "FaceCore",
        dependencies: [.byName(name: "DesertAnt"), .product(name: "RealModule", package: "swift-numerics")],
        path: "Sources/Face",
        exclude: ["SDK", "Web"]
    ),
]

let tongueProducts: [Product] = [
    .library(name: "Tongue", targets: ["Tongue"]),
]
+ (noJavaScriptKit ? [] : [.executable(name: "TongueWeb", targets: ["TongueWeb"])])

// v0.1.2 keeps v0.1.1's xcframework packaging: its platforms, minimum OS versions and versioned macOS bundle.
let antKernelsVersion = "v0.1.10"
let antKernelsXCFrameworkURL = "https://github.com/Desert-Ant-Labs/kernels/releases/download/\(antKernelsVersion)/AntKernels.xcframework.zip"
let antKernelsXCFrameworkChecksum = "aafad2a25017b4e69c345d2445036b54e938e1e33884d85b1750673a687b979a"

#if os(macOS)
let useAppleBinaryAntKernels = !wasmBuild && !androidBuild
#else
let useAppleBinaryAntKernels = false
#endif

// DAL_ANTKERNELS_XCFRAMEWORK=<path to an AntKernels.xcframework> builds against that one instead of the pinned
// release, to try kernels before they ship. SwiftPM takes a local binary target's path relative to the package only,
// so an absolute path is rewritten that way.
let localAntKernelsXCFramework = ProcessInfo.processInfo.environment["DAL_ANTKERNELS_XCFRAMEWORK"].map { path -> String in
    let base = URL(fileURLWithPath: Context.packageDirectory).standardizedFileURL.pathComponents
    let target = URL(fileURLWithPath: path, relativeTo: URL(fileURLWithPath: Context.packageDirectory))
        .standardizedFileURL.pathComponents
    var shared = 0
    while shared < min(base.count, target.count), base[shared] == target[shared] { shared += 1 }
    return (Array(repeating: "..", count: base.count - shared) + target[shared...]).joined(separator: "/")
}

let antKernelsHasDiffusionGemma = true
let antKernelsHasMuseGlimmer = true
let antKernelsHasVisionEncoder = true
let antKernelsHasHybridPagedKV = true
// The speculation APIs the Ant Kernels have, each its own compile condition, so core builds against kernels that
// ship some and not others; a model or backend whose API is missing decodes plainly and reports no speculation.
// Kernels v0.1.2 has control and vulkan, so a build turns those on. DAL_ANTKERNELS_SPECULATION names another set,
// comma separated, for kernels that have more or fewer: `all`, or `none` for v0.1.1 and earlier:
//   control  Metal models switch speculation per call and report it (SpeculationStats, lastSpeculationStats)
//   method   SpeculationStats names the draft that ran (SpeculationMethod)
//   vulkan   Vulkan Gemma 4, dense and Inkling models take `speculative` and report lastSpeculationStats
//   cpu-mtp  CPU Qwen3.5 MTP samples and streams (generateMTP's sampling and onToken)
//   draft-kind  Metal Gemma 4 and dense models say which draft their last call ran (lastDraftKind)
let antKernelsSpeculationAPIs: Set<String> = {
    let all: Set<String> = ["control", "method", "vulkan", "cpu-mtp", "draft-kind"]
    let named = (ProcessInfo.processInfo.environment["DAL_ANTKERNELS_SPECULATION"] ?? "control,vulkan")
        .split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces).lowercased() }
    return named.contains("all") || named.contains("1") ? all : all.intersection(named)
}()
let antKernelsSpeculationDefines: [String: String] = [
    "control": "ANTKERNELS_HAS_SPECULATION_CONTROL",
    "method": "ANTKERNELS_HAS_SPECULATION_METHOD",
    "vulkan": "ANTKERNELS_HAS_VULKAN_SPECULATION",
    "cpu-mtp": "ANTKERNELS_HAS_CPU_MTP_STREAMING",
    "draft-kind": "ANTKERNELS_HAS_DRAFT_KIND",
]

let antKernelsLLM: [Target.Dependency] = (useAppleBinaryAntKernels || localKernelsPath != nil)
    ? []
    : [.target(name: "AntKernelsLLM", condition: .when(platforms: antKernelsOffApplePlatforms))]

// Unified LLM runtime product (Hybrid, Inkling, Qwen3.5, Gemma 4, DiffusionGemma) sharing AntKernels inside one SDK.
let llmProducts: [Product] = [
    .library(name: "LLM", targets: ["LLM"]),
]

let llmSwiftSettings: [SwiftSetting] = (antKernelsHasDiffusionGemma ? [.define("ANTKERNELS_HAS_DIFFUSION_GEMMA")] : [])
    + (antKernelsHasMuseGlimmer ? [.define("ANTKERNELS_HAS_MUSE_GLIMMER")] : [])
    + (antKernelsHasVisionEncoder ? [.define("ANTKERNELS_HAS_VISION_ENCODER")] : [])
    + (antKernelsHasHybridPagedKV ? [.define("ANTKERNELS_HAS_HYBRID_PAGED_KV")] : [])
    + antKernelsSpeculationAPIs.sorted().compactMap { antKernelsSpeculationDefines[$0].map { .define($0) } }

let llmTargets: [Target] = [
    .target(
        name: "LLM",
        dependencies: [
            antKernels,
        ] + antKernelsLLM + [
            "ModelStore",
            "PlatformSupport",
            "Usage",
            kernelDep("CAntCUDAShim", condition: .when(platforms: [.linux, .windows, .macOS, .iOS, .tvOS, .visionOS])),
            // The host's regex, JSON and normalization, which stand in for Foundation's on Android.
            .target(name: "Regex", condition: .when(platforms: [.android])),
            .target(name: "JSON", condition: .when(platforms: [.android])),
            .target(name: "TextNormalization", condition: .when(platforms: [.android])),
        ],
        swiftSettings: llmSwiftSettings
    ),
    .testTarget(
        name: "LLMTests",
        dependencies: [
            "LLM",
            "PlatformSupport",
            "Usage",
            antKernels,
        ] + antKernelsLLM + [
            kernelDep("CAntCUDAShim", condition: .when(platforms: [.linux, .windows, .macOS, .iOS, .tvOS, .visionOS])),
            kernelDep("CAntCUDAFake", condition: .when(platforms: [.linux, .macOS, .iOS, .tvOS, .visionOS])),
        ],
        swiftSettings: llmSwiftSettings
    ),
]

let llmAndroidTargets: [Target] = androidBuild
    ? [.target(name: "LLMNative", dependencies: ["LLM", "ModelStore", "FFIBuffer", "DesertAnt", "NativeBindings"])]
    : []

let tongueTargets: [Target] = [
    // The model: the catalog entry, the pipeline and the license calls, with no
    // file system and no Foundation, so it compiles for Android and wasm. It is
    // `Sources/Tongue` itself, so `Sources/Tongue/Catalog.swift` stays where
    // every tool that reads a model's catalog looks, as FaceCore does.
    .target(
        name: "TongueCore",
        dependencies: [.byName(name: "DesertAntBase"), .byName(name: "Regex"), .byName(name: "TextNormalization")],
        path: "Sources/Tongue",
        exclude: ["SDK", "Web", "Native"]
    ),
    // What an app imports: TongueCore, the bundled weights and the loaders that read files.
    .target(
        name: "Tongue",
        dependencies: [.byName(name: "TongueCore")],
        path: "Sources/Tongue/SDK",
        resources: [
            .copy("Resources/tongue_int8.bin"),
            .copy("Resources/tongue_meta.json"),
            // No privacy manifest here: licensing's is `UsagePrivacy`'s,
            // which Tongue reaches through DesertAntBase -> Usage like every model.
        ]
    ),
    .target(
        name: "TongueNative",
        dependencies: [.byName(name: "TongueCore"), .byName(name: "BaseBindings")],
        path: "Sources/Tongue/Native"
    ),
] + (noJavaScriptKit ? [] : [
    .executableTarget(
        name: "TongueWeb",
        dependencies: [.byName(name: "TongueCore")] + jsWasi + jsEventLoop,
        path: "Sources/Tongue/Web",
        // `Bridge.swift` declares this module's exported JS surface with BridgeJS,
        // as `VozWeb` does.
        swiftSettings: [.enableExperimentalFeature("Extern")],
        plugins: [.plugin(name: "BridgeJS", package: "JavaScriptKit")]
    ),
]) + [
    .testTarget(
        name: "TongueTests",
        dependencies: ["Tongue", "TestSupport"],
        resources: [
            .copy("Resources/detection_vectors.json"),
            .copy("Resources/normalize_vectors.json"),
            .copy("Resources/script_vectors.json"),
            .copy("Resources/hashing_vectors.json"),
        ]
    ),
]

// Keep arrays typed separately to avoid manifest type-checker timeouts.
let products: [Product] = [
        .library(name: "DesertAnt", targets: ["DesertAnt"]),
        .library(name: "DesertAntBase", targets: ["DesertAntBase"]),
        .library(name: "Regex", targets: ["Regex"]),
        .library(name: "JSON", targets: ["JSON"]),
        .library(name: "TextNormalization", targets: ["TextNormalization"]),
        // Shared by every model and pipeline that reads a transcript.
        .library(name: "Transcript", targets: ["Transcript"]),
        .library(name: "FFIBuffer", targets: ["FFIBuffer"]),
        // Cross-platform audio: decode/encode (AudioIO) and STFT/mel/framing
        // DSP (AudioDSP), so audio model SDKs ship no per-platform audio code.
        .library(name: "AudioIO", targets: ["AudioIO"]),
        .library(name: "AudioDSP", targets: ["AudioDSP"]),
        .library(name: "ModelStore", targets: ["ModelStore"]),
        .library(name: "ModelCatalog", targets: ["ModelCatalog"]),
        .library(name: "PlatformSupport", targets: ["PlatformSupport"]),
        .library(name: "JSHost", targets: ["JSHost"]),
        .library(name: "Usage", targets: ["Usage"]),
        .library(name: "Inference", targets: ["Inference"]),
        .library(name: "HostBridge", targets: ["HostBridge"]),
        .library(name: "CHostBridge", targets: ["CHostBridge"]),
        .library(name: "WasmBindings", targets: ["WasmBindings"]),
]
// Dynamic libraries cannot link for wasm32, and these products exist for the
// Android and Node pipelines only. Declaring them in the wasm graph would fail
// a whole-package `swift build --swift-sdk <wasm>`, so they follow the same gate
// as the *Web products.
+ (noJavaScriptKit
    ? [.library(name: "CoreAndroidTests", type: .dynamic, targets: ["CoreAndroidTests"]),
       .library(name: "UnicodeAndroidTests", type: .dynamic, targets: ["UnicodeAndroidTests"])]
    : [])

let modelWasmProducts: [Product] = noJavaScriptKit ? [] : models.filter { $0.web }.map { model in
    .executable(name: "\(model.name)Web", targets: ["\(model.name)Web"])
}

let modelProducts: [Product] = models.flatMap { model -> [Product] in
    !noJavaScriptKit
        ? [.library(name: model.name, targets: [model.name])]
        : [.library(name: model.name, targets: [model.name])]
            + (model.nodeLibrary
                ? [.library(name: "\(model.name)Node", type: .dynamic, targets: [model.name])]
                : [])
} + modelWasmProducts

let modelWasmTargets: [Target] = noJavaScriptKit ? [] : models.filter { $0.web }.map { model in
    .executableTarget(
        name: "\(model.name)Web",
        dependencies: [
            .byName(name: model.name),
            .byName(name: "WasmBindings"),
        ] + (wasmSimd != nil ? [.byName(name: "AntKernels"), .byName(name: "CAntKernels"), .byName(name: "WasmAntBindings")] : [])
            + jsWasi + jsEventLoop,
        path: "Sources/\(model.name)/Web",
        // A core on the Ant Kernels (Title's) has a body only under DAL_WASM_ANT, which build:wasm sets for it.
        swiftSettings: wasmAnt,
        // WEB PROTOTYPE: the Ant Kernels' memory layout, as VozWeb's.
        linkerSettings: wasmSimd != nil
            ? [.unsafeFlags(["-Xlinker", "-z", "-Xlinker", "stack-size=16777216", "-Xlinker", "--global-base=41943040"])] : []
    )
}

// WEB PROTOTYPE: antAlloc and antRegister, for a core that loads an Ant Kernels file the page streams
// into its memory. Only DAL_WASM_SIMD's build has the target, so the shipping cores' exports stay js/index.d.ts' WasmCore.
let wasmAntTargets: [Target] = noJavaScriptKit || wasmSimd == nil ? [] : [
    .target(name: "WasmAntBindings", dependencies: ["Inference"] + jsWasi, path: "Tools/web-gpu/WasmAntBindings",
            swiftSettings: [.enableExperimentalFeature("Extern")] + wasmAnt,
            plugins: [.plugin(name: "BridgeJS", package: "JavaScriptKit")]),
    // VozWeb's own (Voz does not link WasmBindings): loadAnt and the GPU port's exports.
    .target(name: "VozWebAnt", dependencies: ["Voz", "CAntKernels"] + jsWasi, path: "Tools/web-gpu/VozWebAnt",
            swiftSettings: [.enableExperimentalFeature("Extern")] + wasmAnt,
            plugins: [.plugin(name: "BridgeJS", package: "JavaScriptKit")]),
]

let modelTargets: [Target] = models.map { model in
    .target(
        name: model.name,
        // The model's own edges first, so a model's own platform conditions win over the shared targets' when Swift
        // Build flattens the graph (see antKernels).
        dependencies: model.dependencies + [.byName(name: "DesertAnt"), .byName(name: "NativeBindings")],
        path: model.path ?? "Sources/\(model.name)",
        // Only models with a wasm entry point have a `Web/` directory to exclude. An exclude
        // naming a path that does not exist is a warning today and could become an error.
        exclude: !model.web || model.path != nil ? [] : ["Web"],
        resources: model.resources,
        swiftSettings: (antMac && ["Clips", "Title"].contains(model.name) ? [.define("DAL_ANT_NATIVE")] : []) + wasmAnt
    )
} + modelWasmTargets + wasmAntTargets

// The Ant Kernels' own targets; antKernelsPlatforms and the antKernels edge are at the top.
// Where Vulkan is the GPU API: the GPU kernels load it at run time and fall back to the CPU kernels without it.
let antGPUPlatforms: [Platform] = [.linux, .android, .windows]
// Where the CUDA shim builds: Linux, the one platform that loads libantcuda.so, and Android, where it fails cleanly. Not
// Windows, which has no pthreads for its device-listing deadline, and not Apple platforms, which have no CUDA: there
// CUDARuntime (gated on the shim) would only add code an app can never run.
let antCUDAShimPlatforms: [Platform] = [.linux, .android]
// Precompiled AntKernels binary artifacts pinned in kernels.lock.json (public Desert-Ant-Labs/kernels).
// Apple platforms consume AntKernels.xcframework.zip directly via SwiftPM .binaryTarget (zero raw shaders or
// unsafeFlags). Non-Apple platforms link the SHA-256-verified static libraries vendored into Vendor/antkernels/.

let antKernelsVendorRoot = "\(Context.packageDirectory)/Vendor/antkernels"

#if os(Linux)
#if arch(arm64)
let linuxAntKernelsLibDir = "\(antKernelsVendorRoot)/linux-arm64/lib"
#else
let linuxAntKernelsLibDir = "\(antKernelsVendorRoot)/linux-x86_64/lib"
#endif
#else
let linuxAntKernelsLibDir = "\(antKernelsVendorRoot)/linux-x86_64/lib"
#endif

#if os(Windows)
#if arch(arm64)
let windowsAntKernelsLibDir = "\(antKernelsVendorRoot)/windows-arm64/lib"
#else
let windowsAntKernelsLibDir = "\(antKernelsVendorRoot)/windows-x64/lib"
#endif
#else
let windowsAntKernelsLibDir = "\(antKernelsVendorRoot)/windows-x64/lib"
#endif

let androidAntKernelsLibDir = "\(antKernelsVendorRoot)/android-\(androidAbi)/lib"
let wasmAntKernelsLibDir = "\(antKernelsVendorRoot)/wasm32/lib/\(wasmSimd ?? "simd128")"
let wasmAntKernelsLibFlag = wasiTestFilesEnabled ? "-lantkernels_test" : "-lantkernels"

let cAntKernelsLinkerSettings: [LinkerSetting] = useAppleBinaryAntKernels ? [] : [
    .unsafeFlags(["-L\(linuxAntKernelsLibDir)", "-lantkernels"], .when(platforms: [.linux])),
    .linkedLibrary("m", .when(platforms: [.linux])),
    .unsafeFlags(["-L\(androidAntKernelsLibDir)", "-lantkernels"], .when(platforms: [.android])),
    .unsafeFlags(["-Xlinker", "/LIBPATH:\(windowsAntKernelsLibDir)"], .when(platforms: [.windows])),
    .linkedLibrary("antkernels", .when(platforms: [.windows])),
    .linkedLibrary("Synchronization", .when(platforms: [.windows])),
] + (wasmSimd != nil ? [
    .unsafeFlags(["-L\(wasmAntKernelsLibDir)", wasmAntKernelsLibFlag], .when(platforms: [.wasi])),
] : [])

let cAntGPULinkerSettings: [LinkerSetting] = useAppleBinaryAntKernels ? [] : [
    .unsafeFlags(["-L\(linuxAntKernelsLibDir)", "-lantgpu"], .when(platforms: [.linux])),
    .unsafeFlags(["-L\(androidAntKernelsLibDir)", "-lantgpu"], .when(platforms: [.android])),
    .unsafeFlags(["-Xlinker", "/LIBPATH:\(windowsAntKernelsLibDir)"], .when(platforms: [.windows])),
    .linkedLibrary("antgpu", .when(platforms: [.windows])),
    .linkedLibrary("dl", .when(platforms: [.linux, .android])),
]

let antKernelsTarget: Target = useAppleBinaryAntKernels
    ? (localAntKernelsXCFramework.map { .binaryTarget(name: "AntKernels", path: $0) } ?? .binaryTarget(
        name: "AntKernels",
        url: antKernelsXCFrameworkURL,
        checksum: antKernelsXCFrameworkChecksum
    ))
    : .target(
        name: "AntKernels",
        dependencies: [
            .target(name: "CAntKernels", condition: .when(platforms: antKernelsPlatforms)),
            .target(name: "CAntGPU", condition: .when(platforms: antGPUPlatforms)),
        ]
    )

// Keep LLM runners in their own target off Apple so specialist models (Title, Voz, etc.)
// do not compile or link the LLM Vulkan shaders and runners into their binaries.
let antKernelsLLMTargets: [Target] = useAppleBinaryAntKernels
    ? []
    : [
        .target(
            name: "AntKernelsLLM",
            dependencies: [
                antKernels,
                .target(name: "CAntKernels", condition: .when(platforms: antKernelsPlatforms)),
                .target(name: "CAntGPU", condition: .when(platforms: antGPUPlatforms)),
            ]
        ),
    ]

let cpuKernelTargets: [Target] = (localKernelsPath != nil ? [] : [
    .target(name: "CAntKernels", linkerSettings: cAntKernelsLinkerSettings),
    .target(name: "CAntGPU", linkerSettings: cAntGPULinkerSettings),
    antKernelsTarget,
] + antKernelsLLMTargets + [
    // libantcuda.so loaded at run time on Linux; elsewhere every call fails cleanly.
    .target(name: "CAntCUDAShim", linkerSettings: [.linkedLibrary("dl", .when(platforms: [.linux]))]),
    // The tests' fake libantcuda.so, one injected failure at a time.
    .target(name: "CAntCUDAFake", dependencies: ["CAntCUDAShim"], path: "Tests/CAntCUDAFake"),
]) + [
    // Builds Core ML models from an Ant Kernels file on Apple devices, so only the file ships.
    .target(name: "AntCompile"),
    .testTarget(name: "AntCompileTests", dependencies: ["AntCompile"]),
]

let modelTestTargets: [Target] = [
    .target(name: "TestSupport", dependencies: ["DesertAnt", "SelectionTestSupport", antCompile], path: "Tests/TestSupport"),
    // Its own empty selection directory per test, apart from TestSupport so InferenceTests needs no model.
    .target(name: "SelectionTestSupport", dependencies: ["Inference"], path: "Tests/SelectionTestSupport"),
] + models.map { model in
    .testTarget(
        name: "\(model.name)Tests",
        dependencies: [
            .byName(name: model.name),
            .byName(name: "DesertAnt"),
            .byName(name: "TestSupport"),
        ] + model.testDependencies,
        resources: model.testResources,
        swiftSettings: (antMac && ["Clips", "Title"].contains(model.name) ? [.define("DAL_ANT_NATIVE")] : [])
    )
}

let inferenceDependencies: [Target.Dependency] = [
        "ModelStore", "Usage", "CStrings",
        // AntSession and AntDecoder use them on Linux, Android and Windows (`#if os(...)`), and on macOS under DAL_ANT_MAC.
        antMac ? .byName(name: "AntKernels") : antKernelsOffApple,
        // Unconditional even though JSHost is empty off wasm: PackageToJS
        // walks target dependencies to collect the BridgeJS skeletons it
        // must generate glue from, and a platform-conditional edge is
        // invisible to that walk, so the module would import "JSHost"
        // functions the JS side was never told to supply.
        "JSHost",
    ] + jsWasi + jsEventLoop
let inferenceSwiftSettings: [SwiftSetting] = (antMac ? [.define("DAL_ANT_NATIVE")] : []) + wasmAnt
let jsHostSwiftSettings: [SwiftSetting] = (noJavaScriptKit ? [] : [.enableExperimentalFeature("Extern")]) + wasmAnt
let jsHostPlugins: [Target.PluginUsage] = noJavaScriptKit ? [] : [.plugin(name: "BridgeJS", package: "JavaScriptKit")]
let wasmBindingsDependencies: [Target.Dependency] =
    ["DesertAnt"] + (wasmSimd != nil ? [.byName(name: "AntKernels")] : []) + jsWasi + jsEventLoop

let coreLibraryTargets: [Target] = [
        // The base core: what every model loads (licensing, the API key, the
        // install and device ids, logging). No model store, no inference runtime.
        .target(
            name: "DesertAntBase",
            dependencies: ["PlatformSupport", "Usage", "JSON", "FFIBuffer", "HostBridge"]
        ),
        // The base core plus the layer for models that download files and run on
        // an inference runtime.
        .target(
            name: "DesertAnt",
            dependencies: [
                "DesertAntBase",
                "Regex", "TextNormalization",
                "ModelCatalog", "ModelStore", "Inference",
            ]
        ),
        .target(
            name: "CBCrypt",
            linkerSettings: [.linkedLibrary("bcrypt", .when(platforms: [.windows]))]
        ),
        // NUL-terminated C string decoding (see the file). Dependency-free so
        // the Android core can link it without Foundation.
        .target(name: "CStrings"),
        .target(
            name: "Inference",
            // DAL_ANT_MAC's edge first (WEB PROTOTYPE: the web models' native reference on this Mac's kernels).
            dependencies: inferenceDependencies,
            swiftSettings: inferenceSwiftSettings
        ),
        .target(
            name: "Regex",
            dependencies: [
                "CStrings",
                .target(name: "CHostBridge", condition: .when(platforms: [.android])),
            ] + jsWasi
        ),
        .target(
            name: "JSON",
            dependencies: [
                .target(name: "CHostBridge", condition: .when(platforms: [.android])),
            ] + jsWasi
        ),
        .target(name: "CHostBridge"),
        // The typed contract with the JavaScript host on wasm (see the file).
        // BridgeJS generates the call glue and the TypeScript type the JS side
        // must satisfy, so both settings are wasm-only exactly as for
        // WasmBindings.
        .target(
            name: "JSHost",
            dependencies: jsWasi,
            exclude: noJavaScriptKit
                ? ["bridge-js.config.json", "Host.swift"]
                : ["bridge-js.config.json", "Empty.swift"],
            // `Host.swift` is body-less `@JSFunction`/`@JSGetter` declarations,
            // which only parse where the BridgeJS macros exist. Swift parses
            // inactive `#if` branches for syntax, so `#if os(WASI)` does not save
            // an Apple or Android build on an older toolchain. A non-wasm build
            // therefore gets an empty source
            // file, and nothing off wasm imports this module.
            sources: noJavaScriptKit ? ["Empty.swift"] : ["Host.swift"],
            swiftSettings: jsHostSwiftSettings,
            plugins: jsHostPlugins
        ),
        .target(
            name: "TextNormalization",
            dependencies: [
                "CStrings",
                .target(name: "CHostBridge", condition: .when(platforms: [.android])),
            ] + jsWasi
        ),
]

let supportLibraryTargets: [Target] = [
        // Transcript vocabulary: words, sentences, clips, and time spans. No
        // dependencies, so every platform splits a transcript identically.
        .target(name: "Transcript"),
        .target(name: "FFIBuffer"),
        // The Android entry points a library on the base core alone needs.
        .target(name: "BaseBindings", dependencies: ["DesertAntBase"]),
        .target(name: "NativeBindings", dependencies: ["DesertAnt", "BaseBindings", "CStrings"]),
        // Bitcoin Core's SHA-256 (Sources/CSHA256/bitcoin), compiled through the wrappers beside it, Linux and Android only.
        // shim/ fills in the two C++20 headers Amazon Linux 2's libstdc++ lacks, for the Linux native cores.
        .target(name: "CSHA256", exclude: ["bitcoin", "shim"], cxxSettings: [.headerSearchPath("shim"), .headerSearchPath("bitcoin")]),
        .target(
            name: "PlatformSupport",
            dependencies: [
                "CStrings",
                .target(name: "CBCrypt", condition: .when(platforms: [.windows])),
                .target(name: "CHostBridge", condition: .when(platforms: [.android])),
                // SHA-256 where the OS has no hash to call.
                .target(name: "CSHA256", condition: .when(platforms: [.linux, .android])),
            ] + jsWasi + jsEventLoop,
            // Log's default sink on Android is logcat (liblog).
            linkerSettings: [.linkedLibrary("log", .when(platforms: [.android]))]
        ),
        .target(
            name: "Usage",
            dependencies: [
                "PlatformSupport", "JSON", "CStrings",
                .target(name: "CBCrypt", condition: .when(platforms: [.windows])),
                .target(name: "CHostBridge", condition: .when(platforms: [.android])),
                .target(name: "UsagePrivacy",
                        condition: .when(platforms: [.iOS, .macOS, .macCatalyst, .tvOS, .visionOS, .watchOS])),
            ] + jsWasi + jsEventLoop
        ),
        // Apple requires a privacy manifest from any SDK that collects data or
        // calls a required-reason API, and licensing above does both. Every
        // model links it through DesertAnt. It is its own target, reached only
        // on Apple, because a resource would make SwiftPM generate a Foundation
        // `Bundle.module` accessor for Usage, and Usage keeps Foundation off
        // Android and WASI. `.copy` so the file lands at the bundle root, where
        // Xcode's manifest aggregation looks.
        .target(
            name: "UsagePrivacy",
            resources: [.copy("Resources/PrivacyInfo.xcprivacy")]
        ),
        // Everything a model declares (its catalog entry), how it is loaded, and
        // what it implements to be reachable from another language.
        .target(
            name: "ModelCatalog",
            dependencies: ["ModelStore", "Usage", "PlatformSupport", "FFIBuffer", antCompile]
        ),
        // Pure-Swift DSP (STFT/ISTFT, windows, mel, framing, vector ops);
        // Accelerate-backed on Apple via canImport, so no explicit dependency.
        .target(name: "AudioDSP"),
        // Audio decode/encode: AVFoundation on Apple, the host decoder via
        // CHostBridge on Android, the JS host on wasm, the pure-Swift WAV
        // codec on Linux/other. FFIBuffer's FFIReader parses the host buffer.
        .target(
            name: "AudioIO",
            dependencies: [
                // FFIBuffer is only *used* on Android (HostAudioIO parses the
                // host's buffer), but the dependency is unconditional: Xcode
                // drops a target from a link entirely if any edge to it is
                // platform-conditional, which loses libFFIBuffer for every
                // other target that needs it on iOS.
                "FFIBuffer",
                .target(name: "CHostBridge", condition: .when(platforms: [.android])),
            ] + jsWasi + jsEventLoop
        ),
        .target(
            name: "ModelStore",
            dependencies: [
                "CStrings",
                "PlatformSupport",
                .target(name: "CHostBridge", condition: .when(platforms: [.android])),
                "JSHost",  // unconditional: see Inference
            ] + jsWasi + jsEventLoop + xetProducts
        ),
        .target(
            name: "HostBridge",
            dependencies: [
                "FFIBuffer", "CStrings",
                .target(name: "CHostBridge", condition: .when(platforms: [.android])),
            ]
        ),
        // `Exports.swift` declares the module's exported JS surface with
        // BridgeJS (`@JS`), which needs the `Extern` feature (the generated glue
        // uses `@_extern(wasm)`) and the plugin that generates that glue plus the
        // `.d.ts` every model package ships. Both are wasm-only: the target's
        // sources are `#if os(WASI)`, and a build without JavaScriptKit has no
        // plugin to apply.
        .target(
            name: "WasmBindings",
            dependencies: wasmBindingsDependencies,
            swiftSettings: jsHostSwiftSettings,
            plugins: jsHostPlugins
        ),
        .target(
            name: "UnicodeAndroidTests",
            dependencies: ["HostBridge", "Emo", "Gist", "Redact", "Toxic", "Voz"]
        ),
        .target(
            name: "CoreAndroidTests",
            dependencies: ["HostBridge", "ModelStore", "PlatformSupport", "Regex", "JSON", "TextNormalization", "Usage"]
        ),
]

let libraryTargets: [Target] = coreLibraryTargets + supportLibraryTargets

let testTargets: [Target] = [
        .testTarget(name: "HTTPTests", dependencies: ["PlatformSupport"] + jsWasi),
        .testTarget(
            name: "UsageTests",
            dependencies: ["Usage"] + jsWasi,
            resources: [.copy("Resources/license_vectors.json")]
        ),
        .testTarget(name: "LicenseE2ETests", dependencies: ["Usage", "Emo"]),
        .testTarget(name: "PlatformSupportTests", dependencies: ["PlatformSupport", "TestSupport", .target(name: "CSHA256", condition: .when(platforms: [.linux, .android]))]),
        .testTarget(name: "ModelStoreTests", dependencies: ["ModelStore", "PlatformSupport"] + jsWasi),
        .testTarget(
            name: "BindingsTests",
            dependencies: [antKernels, .byName(name: "DesertAnt"), .byName(name: "TestSupport")]
                + modelDependencies
        ),
        .testTarget(
            name: "ModelCatalogTests",
            dependencies: [antKernels, antCompile, .byName(name: "DesertAnt"), "Tongue", "TestSupport"] + modelDependencies
        ),
        .testTarget(name: "TextNormalizationTests", dependencies: ["TextNormalization"]),
        .testTarget(name: "TranscriptTests", dependencies: ["Transcript"]),
        .testTarget(name: "RegexTests", dependencies: ["Regex"]),
        .testTarget(name: "JSONTests", dependencies: ["JSON"]),
        .testTarget(
            name: "InferenceTests",
            dependencies: ["Inference", "SelectionTestSupport", antKernelsOffApple,
                           kernelDep("CAntGPU", condition: .when(platforms: antGPUPlatforms)),
                           // CUDALibraryDamageTests calls the shim directly; without this it compiles out.
                           kernelDep("CAntCUDAShim", condition: .when(platforms: [.linux]))]
        ),
        .testTarget(name: "AudioDSPTests", dependencies: ["AudioDSP"]),
        .testTarget(name: "AudioIOTests", dependencies: ["AudioIO", "TestSupport"]),
        .testTarget(name: "FFIBufferTests", dependencies: ["FFIBuffer"]),
]


// Voz runs on Apple (Core ML), Android, Linux and Windows (the Ant Kernels),
// and in the browser and Node (VozWeb, wasm). It bundles nothing: its models
// are downloaded on demand via Sources/Voz/Catalog.swift.
// It drives each runtime directly rather than going through
// `InferenceSession`, because preallocated buffers, output binding and a
// lane-batched decode loop are not expressible through a generic
// run(inputs:outputs:) call, and dropping them costs roughly 127x on load and
// about a third of decode throughput. Sources/Voz/Engine.swift is the seam.
let vozProducts: [Product] = [
    .library(name: "Voz", targets: ["Voz"]),
]
+ (noJavaScriptKit
    ? [
        .library(name: "VozNode", type: .dynamic, targets: ["Voz"]),
    ]
    : [.executable(name: "VozWeb", targets: ["VozWeb"])])

// Typed on their own: concatenated inline, these lists sit inside the
// `vozTargets` expression below, and Swift 6.2 (check:swift-floor) gives up
// type-checking the whole thing.
let vozDependencies: [Target.Dependency] = [
    .byName(name: "DesertAnt"),
    .byName(name: "AudioIO"),
    .byName(name: "NativeBindings"),
    .byName(name: "CStrings"),
    .target(name: "CHostBridge", condition: .when(platforms: [.android])),
    // Voz's whole pipeline off Apple (Engine+Ant.swift): the mel, encoder and decode step, and the CPU profile their
    // slots and lanes follow. SwiftPM counts Android apart from Linux. Under DAL_ANT_MAC, Voz also links AntKernels on macOS.
    antMac ? .byName(name: "AntKernels") : antKernelsOffApple,
    // CUDA's backend (CUDARuntime.swift): the shim fails cleanly where it doesn't load the library (see antCUDAShimPlatforms).
    kernelDep("CAntCUDAShim", condition: .when(platforms: antCUDAShimPlatforms)),
]
// AudioIO for the portable WAV decoder the end-to-end tests read their fixtures with.
let vozTestDependencies: [Target.Dependency] = [
    "Voz", "DesertAnt", "TestSupport", "AudioIO", antCompile,
    kernelDep("CAntGPU", condition: .when(platforms: antGPUPlatforms)),
    kernelDep("CAntCUDAFake", condition: .when(platforms: antCUDAShimPlatforms)),
]

let vozLibraryDependencies: [Target.Dependency] =
    (antMac ? ["CAntKernels"] : []) + vozDependencies
let vozLibrarySwiftSettings: [SwiftSetting] = (antMac ? [.define("DAL_ANT_NATIVE")] : []) + wasmAnt
let vozWebDependencies: [Target.Dependency] =
    [.byName(name: "Voz")]
    + (wasmSimd != nil ? [.byName(name: "AntKernels"), .byName(name: "CAntKernels"), .byName(name: "VozWebAnt")] : [])
    + jsWasi + jsEventLoop
let vozWebSwiftSettings: [SwiftSetting] = [.enableExperimentalFeature("Extern")] + wasmAnt
let vozWebLinkerSettings: [LinkerSetting] = wasmSimd != nil
    ? [.unsafeFlags(["-Xlinker", "-z", "-Xlinker", "stack-size=16777216", "-Xlinker", "--global-base=41943040"])] : []

let vozBaseTargets: [Target] = [
    .target(
        name: "Voz",
        // DAL_ANT_MAC's edges first: Swift Build keeps the first condition it meets for a target (see antKernels).
        dependencies: vozLibraryDependencies,
        // The wasm entry point is excluded from the library for the same reason
        // every other model's is: it is an executable target of its own, and a
        // `main.swift` inside a library target turns it into an executable.
        exclude: ["Web"],
        swiftSettings: vozLibrarySwiftSettings
    ),
    .testTarget(name: "VozTests", dependencies: vozTestDependencies),
]
let vozWebTargets: [Target] = noJavaScriptKit ? [] : [
    .executableTarget(
        name: "VozWeb",
        // No WasmBindings, unlike every other model's web entry. That module's
        // @JS surface is the single-session `dalModelHost` seam, which Voz does
        // not use: linking it would make a consumer supply an import Voz never
        // calls (the generated instantiator asks for it unconditionally) and
        // carry the FFI plumbing in the binary for nothing.
        dependencies: vozWebDependencies,
        path: "Sources/Voz/Web",
        // `Bridge.swift` declares this module's exported JS surface with
        // BridgeJS (`@JS`), so it needs the `Extern` feature the generated glue
        // uses and the plugin that generates it, exactly as `WasmBindings`
        // does. Unconditional because this target only exists when
        // JavaScriptKit is in the graph.
        swiftSettings: vozWebSwiftSettings,
        // WEB PROTOTYPE: a 16MB stack for the kernels' scratch, and the core's data from 40MB up, so the page's kernel
        // module (Tools/web-gpu/antpar.c) owns [1KB, 40MB) of the shared memory for its data and its threads' stacks.
        linkerSettings: vozWebLinkerSettings,
        plugins: [.plugin(name: "BridgeJS", package: "JavaScriptKit")]
    ),
]
let vozMacPrototypeTargets: [Target] = antMac ? [
    // WEB PROTOTYPE: the encoder on this CPU's kernels, the reference for the wasm and WebGPU outputs.
    .executableTarget(name: "AntEncRun", dependencies: ["AntKernels", "CAntKernels"], path: "Tools/web-gpu/AntEncRun"),
    // The browser's pipeline (Engine+AntWeb.swift) on the native kernels: the per-stage reference for the web profile.
    .executableTarget(name: "VozAntRun", dependencies: ["Voz", "AudioIO"], path: "Tools/web-gpu/VozAntRun"),
    // WEB PROTOTYPE: Clips and Title on this Mac's Ant Kernels through AntSession, the web models' reference.
    .executableTarget(name: "ModelAntRun", dependencies: ["Clips", "Title", "Moderator", "DesertAnt"], path: "Tools/web-gpu/ModelAntRun",
                      swiftSettings: [.define("DAL_ANT_NATIVE")]),
] : []

let vozTargets: [Target] = vozBaseTargets + vozWebTargets + vozMacPrototypeTargets

let coreTargets: [Target] =
    libraryTargets + testTargets + modelTargets + modelTestTargets + cpuKernelTargets
    + faceCoreTargets + tongueTargets + llmTargets + llmAndroidTargets + vozTargets

// On wasm every test target is its own runner (SwiftPM 6.4 builds one
// `<Target>-test-runner.wasm` per test target), so each needs JavaScriptKit's
// runtime and event loop itself: without them a runner that never links
// JavaScriptKit fails the JS runtime's version check, and one that awaits
// sleeps through WASI poll_oneoff, which the Node shim does not implement.
for target in coreTargets where target.type == .test {
    target.dependencies += jsTestSupport
}

let androidModelTargets = models.filter { $0.shipsOnAndroid }.map { $0.name } + ["Voz", "TongueNative", "LLMNative"]
let androidProducts: [Product] = androidBuild
    ? [.library(name: "DesertAntAndroid", type: .dynamic, targets: androidModelTargets)]
    : []

let package = Package(
    name: "DesertAnt",
    // The package floor lets apps use Title's CPU kernels and Tongue on older systems.
    // Building Core ML programs and running Title's Metal decoder require iOS 18, macOS 15,
    // tvOS 18 or visionOS 2. ModelOSFloorTests checks the catalog against these floors.
    // WEB PROTOTYPE: the native reference builds (DAL_ANT_MAC) take the Ant sessions, which need Mutex (macOS 15).
    platforms: [.iOS(.v17), .macOS(.v14), .tvOS(.v16), .visionOS(.v1)],
    products: products + modelProducts + tongueProducts + llmProducts + vozProducts + androidProducts,
    traits: [
        .trait(
            name: "Xet",
            description: "Download model weights over Hugging Face's Xet protocol. Apple "
                + "platforms only; pulls swift-xet and the NIO stack into the graph."
        ),
    ],
    dependencies: jsDependencies + xetDependencies + localKernelsDependencies + [
        .package(url: "https://github.com/apple/swift-numerics", from: "1.0.0"),
    ],
    targets: coreTargets,
    // CSHA256's vendored Bitcoin Core sources are C++20.
    cxxLanguageStandard: .cxx20
)

// WEB PROTOTYPE: DAL_ANT_MAC's native reference builds Title and Voz's web paths, which use Synchronization's Mutex
// (macOS 15). Only that build raises the floor; the shipping platforms line above stays as it is.
if antMac { package.platforms = [.iOS(.v17), .macOS(.v15), .tvOS(.v16), .visionOS(.v1)] }

// A wasm build keeps the checkout's absolute path out of its binaries. The map alone doesn't make two checkouts of one
// commit build the same bytes: Swift 6.4.1 still takes withoutActuallyEscaping's file-name length from the unmapped
// path. Tools/web-gpu/build-web.sh builds from one fixed path for that.
if wasmBuild {
    let map = "\(Context.packageDirectory)=."
    for target in package.targets where [.regular, .executable, .test].contains(target.type) {
        target.swiftSettings = (target.swiftSettings ?? [])
            + [.unsafeFlags(["-file-prefix-map", map, "-debug-prefix-map", map], .when(platforms: [.wasi]))]
        target.cSettings = (target.cSettings ?? []) + [.unsafeFlags(["-ffile-prefix-map=\(map)"], .when(platforms: [.wasi]))]
    }
}
