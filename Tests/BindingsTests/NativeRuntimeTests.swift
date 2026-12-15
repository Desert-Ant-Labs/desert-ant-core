#if !os(WASI)
import Dispatch
import Testing
import DesertAnt
import NativeBindings

/// The handle a host cancels runs on, and reads why one failed: what the Kotlin SDK's cancellation, close and typed
/// exceptions stand on.
@Suite(.serialized) struct NativeRuntimeTests {
    /// Runs until cancelled when the input's first byte is 1; otherwise throws `error`, or returns one byte.
    final class Fake: BoundModel, @unchecked Sendable {
        nonisolated(unsafe) static var error: (any Error)?
        nonisolated(unsafe) static var entered = DispatchSemaphore(value: 0)
        func isDownloaded() -> Bool { true }
        func download(progress: @Sendable @escaping (Double) -> Void) async throws {
            if let error = Self.error { throw error }
        }
        func run(input: FFIReader, options: FFIReader) async -> [UInt8]? { try? await runThrowing(input: input, options: options) }
        func runThrowing(input: FFIReader, options: FFIReader) async throws -> [UInt8] {
            var input = input
            if input.u32() == 1 {
                Self.entered.signal()
                while true {
                    try Task.checkCancellation()
                    try await Task.sleep(nanoseconds: 1_000_000)
                }
            }
            if let error = Self.error { throw error }
            return [7]
        }
        func failure(for error: any Error) -> ModelFailure? {
            (error as? Mistake).map { ModelFailure(.invalidInput, $0.what) }
        }
    }
    struct Mistake: Error { let what: String }
    enum Binding: ModelBinding {
        static let id = "fake"
        static func make(cacheRoot: String?, directory: String?) -> any BoundModel { Fake() }
    }

    func handle() -> UnsafeMutableRawPointer {
        nativeCreate(binding: Binding.self, modelId: "fake", cacheRoot: nil, directory: nil)!
    }

    func run(_ h: UnsafeMutableRawPointer, _ mode: Int) -> Bool {
        var w = FFIWriter()
        w.u32(mode)
        let input = w.bytes
        let out = input.withUnsafeBufferPointer {
            nativeRun(h, input: $0.baseAddress, inputLen: Int32($0.count), options: nil, optionsLen: 0, deviceId: nil)
        }
        defer { nativeBufferFree(out) }
        return out != nil
    }

    func failure(_ h: UnsafeMutableRawPointer) -> (UInt32, String)? {
        guard let bytes = nativeLastFailure(h) else { return nil }
        var r = FFIReader(bytes)
        let kind = r.u32()
        return (UInt32(kind), r.string())
    }

    @Test func aCancelStopsTheRunInFlight() {
        Fake.error = nil
        let h = handle()
        defer { nativeDestroy(h) }
        let finished = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var ok = true
        nonisolated(unsafe) let handle = h
        DispatchQueue.global().async {
            ok = self.run(handle, 1)
            finished.signal()
        }
        Fake.entered.wait()
        nativeCancel(h, run: 1)
        #expect(finished.wait(timeout: .now() + 5) == .success, "the run stopped")
        #expect(!ok)
        #expect(failure(h)?.0 == ModelFailure.Kind.cancelled.rawValue)
    }

    @Test func aCancelBeforeTheRunStartsStillStopsIt() {
        Fake.error = nil
        let h = handle()
        defer { nativeDestroy(h) }
        nativeCancel(h, run: 1)
        #expect(!run(h, 0))
        #expect(failure(h)?.0 == ModelFailure.Kind.cancelled.rawValue)
        // A cancel names its run: the next one is not cancelled, nor is one after a late cancel of a finished run.
        #expect(run(h, 0))
        #expect(failure(h) == nil)
        nativeCancel(h, run: 2)
        #expect(run(h, 0))
    }

    @Test func failuresKeepTheirKind() {
        let h = handle()
        defer { nativeDestroy(h) }
        let cases: [(any Error, ModelFailure.Kind)] = [
            (Mistake(what: "no samples"), .invalidInput),
            (ModelStoreError.notInRepo("fake/model.bin"), .modelUnavailable),
            (ModelStoreError.localFileMissing("/models/fake/model.bin"), .invalidModel),
            (ModelStoreError.unreachable("no network"), .unreachable),
            (ModelStoreError.io("read(/models/fake/model.bin)"), .failed),
            (CancellationError(), .cancelled),
        ]
        for (error, kind) in cases {
            Fake.error = error
            #expect(!run(h, 0))
            #expect(failure(h)?.0 == kind.rawValue, "\(error)")
            #expect(nativeDownload(h) == -1)
            #expect(failure(h)?.0 == kind.rawValue, "download: \(error)")
        }
        Fake.error = Mistake(what: "no samples")
        _ = run(h, 0)
        #expect(failure(h)?.1 == "no samples")
        Fake.error = nil
    }

    /// A model that records the compute units it was made with.
    enum UnitsBinding: ComputeUnitsBinding {
        static let id = "units"
        nonisolated(unsafe) static var made: [ComputeUnits?] = []
        static func make(cacheRoot: String?, directory: String?) -> any BoundModel { made.append(nil); return Fake() }
        static func make(cacheRoot: String?, directory: String?, computeUnits: ComputeUnits) -> any BoundModel {
            made.append(computeUnits); return Fake()
        }
        static func make(variant: String, cacheRoot: String?, directory: String?) -> (any BoundModel)? { made.append(nil); return Fake() }
    }

    /// The host's number reaches the model as its compute units; the old create, a variant and a model without units
    /// load as before.
    @Test func theHostsComputeUnitsReachTheModel() {
        UnitsBinding.made = []
        for value: Int32 in [0, 1, 2, 3, 9] {
            nativeDestroy(nativeCreate(binding: UnitsBinding.self, modelId: "units", cacheRoot: nil, directory: nil,
                                       computeUnits: ComputeUnits(bindingValue: value)))
        }
        #expect(UnitsBinding.made == [.all, .cpuOnly, .cpuAndGPU, .cpuAndNPU, .all])
        UnitsBinding.made = []
        nativeDestroy(nativeCreate(binding: UnitsBinding.self, modelId: "units", cacheRoot: nil, directory: nil))
        nativeDestroy(nativeCreate(binding: UnitsBinding.self, modelId: "units/other", cacheRoot: nil, directory: nil,
                                   computeUnits: .cpuOnly))
        #expect(UnitsBinding.made == [.all, nil])
        #expect(nativeCreate(binding: Binding.self, modelId: "fake", cacheRoot: nil, directory: nil, computeUnits: .cpuOnly)
            .map { nativeDestroy($0); return true } == true)
    }

    /// A model whose variants take compute units, as Eye's `faceprints` and Face's `detector` do.
    enum VariantUnitsBinding: ComputeUnitsBinding {
        static let id = "variants"
        nonisolated(unsafe) static var made: [String: ComputeUnits?] = [:]
        static func make(cacheRoot: String?, directory: String?) -> any BoundModel { made["model"] = .some(nil); return Fake() }
        static func make(cacheRoot: String?, directory: String?, computeUnits: ComputeUnits) -> any BoundModel {
            made["model"] = computeUnits; return Fake()
        }
        static func make(variant: String, cacheRoot: String?, directory: String?) -> (any BoundModel)? {
            made[variant] = .some(nil); return Fake()
        }
        static func make(variant: String, cacheRoot: String?, directory: String?,
                         computeUnits: ComputeUnits) -> (any BoundModel)? {
            guard variant == "detector" else { return nil }
            made[variant] = computeUnits; return Fake()
        }
    }

    /// A variant the host asks for by id gets the host's units, not `.all`; one the model doesn't have is nil.
    @Test func theHostsComputeUnitsReachAVariant() {
        VariantUnitsBinding.made = [:]
        nativeDestroy(nativeCreate(binding: VariantUnitsBinding.self, modelId: "variants/detector", cacheRoot: nil,
                                   directory: nil, computeUnits: .cpuOnly))
        #expect(VariantUnitsBinding.made == ["detector": .cpuOnly])
        #expect(nativeCreate(binding: VariantUnitsBinding.self, modelId: "variants/other", cacheRoot: nil, directory: nil,
                             computeUnits: .cpuOnly) == nil)
        #expect(nativeCreate(binding: VariantUnitsBinding.self, modelId: "elsewhere", cacheRoot: nil, directory: nil,
                             computeUnits: .cpuOnly) == nil)
    }
}
#endif
