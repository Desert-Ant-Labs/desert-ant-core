#if (os(Android) || os(Linux) || os(Windows)) && canImport(CAntGPU)
import AntKernels
import DesertAnt
import Inference
#if os(Android) || os(WASI)
import FoundationEssentials
#else
import Foundation
#endif

/// Vulkan's devices for Title's selection. Title opens its decoder itself (TitleGPU.select), so `open` is never called.
enum TitleVulkan: AntGPUBackend {
    static let id = "vulkan"

    static func devices() -> Result<[AntGPUDeviceInfo], Error> {
        switch GPUDevice.list() {
        case .failure(let e): return .failure(e)
        case .success(let list): return .success(list.filter { !$0.cpu && $0.unsupported == nil }.map(info))
        }
    }

    static func info(_ d: GPUDevice) -> RuntimeDevice {
        RuntimeDevice(backend: id, vendor: d.vendor, device: d.device, name: d.name, driverName: d.driverName,
                      driverVersion: d.driverVersion, driverBuild: d.driverInfo, uuid: d.uuid)
    }

    static func open(device: AntGPUDeviceInfo, entry: RuntimePolicy.Entry, files: AntModelFiles) throws -> AntGPUOpened {
        throw InferenceError.sessionUnavailable("Title opens its decoder through TitleGPU.select")
    }
}

enum TitleGPU {
    /// The self-test's passage: public text, Title's prompt around it.
    static let selfTestText = "The Ant Kernels run on the CPU and on GPUs through Vulkan. The same file serves every device, and "
        + "selection picks the runtime that passes its self-test on this one."

    /// Selection for the model file at `path`: a kept result is keyed by that file, so a new title.antk tests again.
    static func setup(path: String) -> RuntimeSelectionSetup {
        let model = URL(fileURLWithPath: path)
        let root = model.deletingLastPathComponent().deletingLastPathComponent()
        return RuntimeSelectionSetup(model: TitleModel.id, revision: TitleModel.revision, sdk: TitleModel.sdkVersion,
                                     directory: RuntimeSelect.directory(cacheRoot: root), guardEntries: true,
                                     graphs: [.init(file: TitleModel.antKernels, url: model)])
    }

    /// Picks where `runner`'s greedy texts run: the policy's first entry that opens and passes its self-test on this
    /// device's GPU, else the CPU kernels. Selection's crash guard covers the open and the self-test, so a driver that
    /// crashes there keeps the GPU off after two launches.
    static func select(runner: AntDecoderRunner, path: String, context: Int, prompt: [Int],
                       policy: RuntimePolicy = TitleModel.runtimePolicyOverride ?? TitleModel.runtimePolicy) {
        let setup = Self.setup(path: path)
        let devices = RuntimeSelect.devices(backends: [TitleVulkan.self], policy: policy, setup: setup)
        guard let device = devices.first else {
            Log.info("Title stays on the CPU kernels: no GPU the policy runs a Vulkan entry on.", source: TitleModel.id)
            return
        }
        let s = RuntimeSelect.run(
            setup, policy: policy, device: device,
            open: { e -> VulkanDecoderModel? in
                guard e.backend.id == TitleVulkan.id else { return nil }
                guard let d = try GPUDevice.list().get().first(where: { TitleVulkan.info($0) == device }) else {
                    throw InferenceError.sessionUnavailable("the GPU \(device.name) is no longer listed")
                }
                return try runner.openGPU(device: d.index, context: context)
            },
            check: { e, g in
                guard let g else { return .passed }
                return try runner.selfTestCheck(g, prompt: prompt, tolerance: e.tolerance ?? TitleModel.vulkanCosine)
            },
            close: { _ in })
        if case .selected(_, let opened, _) = s, let g = opened {
            runner.attach(g)
            Log.info("\(g.deviceName): Title writes on the GPU, float activations.", source: TitleModel.id)
        } else {
            Log.info("Title stays on the CPU kernels on \(device.name): no Vulkan entry passed selection.", source: TitleModel.id)
        }
    }
}
#endif
