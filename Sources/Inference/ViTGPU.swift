// Where an image transformer file's functions run: the Vulkan ops (ViTVulkan, float activations over the file's int8 and
// f16 weights) on a GPU whose class the caller's policy turns on and whose load-time self-test agrees with the CPU
// kernels, else the CPU kernels. Selection walks the policy as Title's and Voz's do, under the crash guard, and a GPU
// that fails at run time hands its work back to the CPU kernels for the rest of the session.
#if canImport(AntKernels) && canImport(CAntGPU) && (os(Linux) || os(Android) || os(Windows))
import AntKernels
import CAntGPU
import PlatformSupport
#if os(Android)
import FoundationEssentials
#else
import Foundation
#endif
#if canImport(Glibc)
import Glibc
#elseif canImport(Android)
import Android
#elseif canImport(ucrt)
import ucrt
#endif

/// Vulkan's devices for an image transformer file's selection. ViTGPU opens the device itself, so `open` is never called.
enum ViTVulkanBackend: AntGPUBackend {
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
        throw InferenceError.sessionUnavailable("an image transformer file opens its GPU through ViTGPU.select")
    }
}

enum ViTGPU {
    /// The cosine an entry without its own tolerance holds every output of the self-test to, against the CPU kernels.
    static let cosine = 0.999

    /// How long a self-test may run before selection leaves it and the CPU kernels serve (tests shorten it).
    nonisolated(unsafe) static var checkSeconds: Double = 60
    /// How long the GPU's open (the device, the programs and the weights) may run before selection leaves it the same way.
    nonisolated(unsafe) static var openSeconds: Double = RuntimeSelect.openSeconds

    /// One function of the file on the CPU kernels, as a request runs it: `function`, `image`, its shape.
    typealias CPURun = (String, UnsafePointer<Float>, [Int]) throws -> [String: (shape: [Int], values: [Float])]

    /// The GPU `model`'s functions run on: the policy's first Vulkan entry that opens on this device's GPU and passes
    /// the self-test, else nil (the CPU kernels). The self-test's CPU side runs through `cpu`, which takes the requests'
    /// turn on the model: a self-test left running past its deadline goes on after selection has returned, and must
    /// never run the model beside a request (its thread pool takes one caller at a time).
    ///
    /// `open` holds `model` until it returns, so an open left past its deadline that returns after the runner is gone
    /// still reads a live model.
    static func select(model: ViTModel, path: String, selection gpu: AntGPUSelection, cpu: @escaping CPURun,
                       open: @escaping (ViTModel, Int) throws -> ViTVulkan = { try ViTVulkan(model: $0, device: $1) }) -> ViTVulkan? {
        let setup = setup(path: path, selection: gpu)
        let devices = RuntimeSelect.devices(backends: [ViTVulkanBackend.self], policy: gpu.policy, setup: setup)
        guard let device = devices.first else { return nil }
        let s = RuntimeSelect.run(
            setup, policy: gpu.policy, device: device,
            open: { e -> ViTVulkan? in
                guard e.backend.id == ViTVulkanBackend.id else { return nil }
                guard let d = try GPUDevice.list().get().first(where: { ViTVulkanBackend.info($0) == device }) else {
                    throw InferenceError.sessionUnavailable("the GPU \(device.name) is no longer listed")
                }
                return try open(model, d.index)
            },
            check: { e, g in
                guard let g else { return .passed }
                return try selfTest(g, functions: model.functions, cpu: cpu, tolerance: e.tolerance ?? cosine)
            },
            close: { _ in })
        if case .selected(_, let opened, _) = s, let g = opened {
            Log.info("\(g.deviceName): \(gpu.model) runs on the GPU, float activations.", source: gpu.model)
            return g
        }
        Log.info("\(gpu.model) stays on the CPU kernels on \(device.name): no Vulkan entry passed selection.", source: gpu.model)
        return nil
    }

    /// Selection's setup for the file at `path`: its self-test results are keyed by that file, so two files of one model
    /// (another export, a file an app put in its place) each get their own test on a GPU.
    static func setup(path: String, selection gpu: AntGPUSelection) -> RuntimeSelectionSetup {
        let url = URL(fileURLWithPath: path)
        let root = gpu.cacheRoot ?? url.deletingLastPathComponent().deletingLastPathComponent()
        return RuntimeSelectionSetup(model: gpu.model, revision: gpu.revision, sdk: gpu.sdk, directory: RuntimeSelect.directory(cacheRoot: root),
                                     checkSeconds: checkSeconds, guardEntries: true, graphs: [.init(file: url.lastPathComponent, url: url)],
                                     openSeconds: openSeconds)
    }

    /// Every function on one fixed image, on `g` and on the CPU kernels (`cpu`): each output's cosine held to
    /// `tolerance`, the worst verdict kept. The image is smooth, like a photo, since a model's outputs on noise say little
    /// about photos.
    static func selfTest(_ g: ViTVulkan, functions: [ViTModel.Function], cpu: CPURun, tolerance: Double) throws -> RuntimeCheck {
        var verdict = RuntimeCheck.passed
        for f in functions {
            let shape = [1, f.channels, f.height, f.width]
            let image = testImage(channels: f.channels, height: f.height, width: f.width)
            let mine = try image.withUnsafeBufferPointer { try g.run(f.name, image: $0.baseAddress!, shape: shape) }
            let theirs = try image.withUnsafeBufferPointer { try cpu(f.name, $0.baseAddress!, shape) }
            for (name, _) in f.outputs {
                guard let a = mine[name]?.values, let b = theirs[name]?.values else { return .mismatch("\(f.name) gave no \(name)") }
                guard a.allSatisfy({ $0.isFinite }) else { return .mismatch("\(f.name)'s \(name) on the GPU is not all finite") }
                // A single value has no direction to compare: its distance, relative to its size, stands in.
                let check: RuntimeCheck = a.count == 1
                    ? (abs(a[0] - b[0]) <= Float(1 - tolerance) * max(1, abs(b[0])) * 10 ? .passed : .mismatch("\(a[0]) against \(b[0])"))
                    : RuntimePolicy.Numerics.approximate.check(a, b, tolerance: tolerance)
                switch (verdict, check) {
                case (.mismatch, _): break
                case (_, .mismatch(let m)): verdict = .mismatch("\(f.name) \(name): \(m)")
                case (.nearFloor, _): break
                case (_, .nearFloor(let m)): verdict = .nearFloor("\(f.name) \(name): \(m)")
                default: break
                }
            }
        }
        return verdict
    }

    /// Planes [C][H][W] in 0..1: soft gradients and a few blobs, the same on every run.
    static func testImage(channels: Int, height: Int, width: Int) -> [Float] {
        var out = [Float](repeating: 0, count: channels * height * width)
        for c in 0..<channels {
            for y in 0..<height {
                for x in 0..<width {
                    let u = Double(x) / Double(max(1, width - 1)), v = Double(y) / Double(max(1, height - 1))
                    var s = 0.35 + 0.25 * u * Double(c + 1) / Double(channels) + 0.2 * v
                    s += 0.25 * exp(-((u - 0.4) * (u - 0.4) + (v - 0.45) * (v - 0.45)) * 18)
                    s += 0.1 * sin(u * 23 + Double(c)) * cos(v * 17)
                    out[(c * height + y) * width + x] = Float(min(1, max(0, s)))
                }
            }
        }
        return out
    }
}
#endif
