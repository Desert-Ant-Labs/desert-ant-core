#if canImport(Metal) && !DAL_ANT_NATIVE
import CryptoKit
import Foundation
import Metal
import Testing
import TestSupport
import AntKernels
@testable import Inference
@testable import Title

/// Title's Metal backend: the policy's Apple device classes and the device field they match on, selection, and every
/// failure ending on the CPU kernels without a crash. The tiny decoder file stands in where no real weights are needed;
/// it is a file the Metal kernels refuse, so it also covers a load that fails validation.
@Suite(.serialized, .isolatedSelection) struct TitleMetalTests {
    static let tiny = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures/ant/tiny_decoder.antk")

    /// A private copy of the tiny file with its positions raised to 4096, which no weight depends on, so Title's prompt
    /// fits.
    static func tinyWithContext() throws -> String {
        var bytes = [UInt8](try Data(contentsOf: tiny))
        let at = try #require(TextDecoderEntries(path: tiny.path).offset("shape")) + 7 * 4
        withUnsafeBytes(of: UInt32(4096).littleEndian) { for i in 0..<4 { bytes[at + i] = $0[i] } }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("title-metal-tiny-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        let out = dir.appendingPathComponent("tiny_decoder.antk")
        try Data(bytes).write(to: out)
        return out.path
    }

    /// A policy with metal.q4 on for any Apple GPU, whatever its family.
    static let anyApple = RuntimePolicy(preferences: [.init(deviceClass: .init(id: "apple", vendor: 0x106b),
                                                            entries: [TitleModel.metalQ4, .antCPU])],
                                        fallback: .antCPU)

    /// An Apple GPU as Metal reports it, of MTLGPUFamily raw value `family` (nil: below Apple7).
    static func appleGPU(_ family: UInt32?) -> RuntimeDevice {
        RuntimeDevice(backend: "metal", vendor: 0x106b, device: family, name: "Apple GPU", driverName: "Metal", driverVersion: 2702,
                      uuid: [UInt8](repeating: 0, count: 16))
    }

    @Test func theKernelsAreTheGatedOnes() {
        // The kernels at a37ff42c, the commit the K5 gate ran, with Apple7's wide-lane products, precompiled into
        // AntKernels.xcframework.
        #expect(TitleMetal.kernelSHA256 == "337222257e39d9928aa6efffefc9a27bca478541f0adf904889f7e767fc6bded")
    }

    /// The compiled policy turns metal.q4 on for Apple7 and every later family, by the lowest family rather than a
    /// list: Apple7, Apple8, Apple9 and Apple10 and the families after them, at the lowest measured tolerance.
    @Test func theCompiledPolicyRunsMetalOnAppleSevenAndLater() {
        let p = TitleModel.runtimePolicy
        #expect(!p.runsOnlyDefault)
        #expect(p.preferences.count == 1)
        let c = p.preferences[0]
        #expect(c.deviceClass == .init(id: "apple7-and-later", vendor: 0x106b, minDevice: 1007))
        #expect(c.entries.map(\.id) == ["metal.q4", "ant-cpu"] && c.entries[0].state == .on)
        #expect(c.entries[0].numerics == .approximate && c.entries[0].tolerance == 0.9967 && c.entries[0].evidence != nil)
        for family: UInt32 in [1007, 1008, 1009, 1010, 1011, 1012] {
            #expect(p.plan(for: Self.appleGPU(family)).entries.map(\.id) == ["metal.q4", "ant-cpu"], "family \(family)")
        }
        for family: UInt32? in [nil, 1001, 1006] {
            #expect(p.plan(for: Self.appleGPU(family)).entries.map(\.id) == ["ant-cpu"], "family \(String(describing: family))")
        }
        var other = Self.appleGPU(1009)
        other.vendor = 0x10de
        #expect(p.plan(for: other).entries.map(\.id) == ["ant-cpu"])
    }

    @Test func aPolicyFromTheEnvironmentOnlyNarrowsInARelease() {
        let p = TitleModel.runtimePolicy
        #expect(p.restricted(by: p) == p)
        #expect(p.restricted(by: .defaultOnly).runsOnlyDefault)
        #expect(p.restricted(by: Self.anyApple).runsOnlyDefault)
        #expect(TitleModel.$runtimePolicyOverride.withValue(.defaultOnly) { TitleModel.activeRuntimePolicy } == .defaultOnly)
    }

    /// Where the Metal decoder can't load (below macOS 15 or iOS 18, or in the simulator), the compiled policy plans no
    /// Metal entry and opens no device, so the CPU kernels write the titles; where it can, the entry is metal.q4.
    @Test func whereTheDecoderCantLoadNoMetalEntryIsPlanned() {
        var asked = 0
        let device = { () -> MTLDevice? in asked += 1; return MTLCreateSystemDefaultDevice() }
        #expect(TitleMetal.plannedEntry(policy: TitleModel.runtimePolicy, canLoad: false, device: device) == nil)
        #expect(asked == 0)
        #if targetEnvironment(simulator)
        #expect(!TitleMetal.canLoad)
        #expect(TitleMetal.plannedEntry(policy: TitleModel.runtimePolicy, device: device) == nil)
        #expect(asked == 0)
        #else
        #expect(TitleMetal.canLoad)
        if let d = MTLCreateSystemDefaultDevice(), d.supportsFamily(.apple7) {
            #expect(TitleMetal.plannedEntry(policy: TitleModel.runtimePolicy, device: device)?.id == "metal.q4")
        } else {
            // An Intel Mac's GPU, or one below Apple7: no Metal entry, so the CPU kernels write the titles.
            #expect(TitleMetal.plannedEntry(policy: TitleModel.runtimePolicy, device: device) == nil)
        }
        #endif
    }

    /// A policy that runs only the default entry opens no Metal device.
    @Test func aPolicyWithMetalOffOpensNoDevice() {
        var asked = 0
        #expect(TitleMetal.plannedEntry(policy: .defaultOnly, device: { asked += 1; return MTLCreateSystemDefaultDevice() }) == nil)
        #expect(TitleMetal.select(policy: .defaultOnly, path: Self.tiny.path, selfTestPrompt: [1, 2],
                                  reference: { _ in [] }, device: { asked += 1; return MTLCreateSystemDefaultDevice() }) == nil)
        #expect(asked == 0)
    }

    /// For vendor 0x106B the device id is the newest Apple GPU family the device supports, MTLGPUFamily's raw value.
    @Test func anAppleDeviceIdIsItsGPUFamily() throws {
        let d = try #require(MTLCreateSystemDefaultDevice())
        let r = TitleMetal.runtimeDevice(d)
        #expect(r.backend == "metal" && r.vendor == 0x106b && r.driverName == "Metal" && r.name == d.name && r.uuid.count == 16)
        let os = ProcessInfo.processInfo.operatingSystemVersion
        #expect(r.driverVersion == UInt32(os.majorVersion * 100 + os.minorVersion))
        if let id = r.device {
            let family = try #require(MTLGPUFamily(rawValue: Int(id)))
            #expect(id >= 1007 && d.supportsFamily(family))
            if let newer = MTLGPUFamily(rawValue: Int(id) + 1) { #expect(!d.supportsFamily(newer)) }
            print("GPU family \(d.name): \(id)")
            #expect(RuntimePolicy.DeviceClass(id: "mine", vendor: 0x106b, devices: [id]).matches(r))
            #expect(!RuntimePolicy.DeviceClass(id: "other", vendor: 0x106b, devices: [id == 1007 ? 1009 : 1007]).matches(r))
            #expect(TitleModel.appleGPUs.matches(r))
        } else {
            #expect(!d.supportsFamily(.apple7))
            #expect(!TitleModel.appleGPUs.matches(r))
        }
        #expect(try JSONDecoder().decode(RuntimeDevice.self, from: JSONEncoder().encode(r)) == r)
    }

    /// The matrix-unit prefill runs on Apple10 and later from OS 26.2, not on 26.0 or 26.1, and never below Apple10.
    @Test func theMatrixUnitsWaitForOSTwentySixTwo() {
        func os(_ major: Int, _ minor: Int) -> OperatingSystemVersion { .init(majorVersion: major, minorVersion: minor, patchVersion: 0) }
        #expect(!MetalDecoder.usesMatrixUnits(apple10: true, os: os(26, 0)))
        #expect(!MetalDecoder.usesMatrixUnits(apple10: true, os: os(26, 1)))
        #expect(MetalDecoder.usesMatrixUnits(apple10: true, os: os(26, 2)))
        #expect(MetalDecoder.usesMatrixUnits(apple10: true, os: os(27, 0)))
        #expect(!MetalDecoder.usesMatrixUnits(apple10: false, os: os(27, 2)))
        #expect(!MetalDecoder.usesMatrixUnits(apple10: true, os: os(18, 6)))
    }

    /// The family is the newest one the device holds, counted up past the families this SDK names, so an M6 reports
    /// Apple11 and a later family itself; the policy's class takes each of them.
    @Test func anAppleFamilyCountsUpPastTheSDKsNames() {
        func upTo(_ top: Int) -> (Int) -> Bool { { $0 >= 1001 && $0 <= top } }
        #expect(TitleMetal.appleFamily(supports: upTo(1006)) == nil)
        #expect(TitleMetal.appleFamily(supports: upTo(1007)) == 1007)
        #expect(TitleMetal.appleFamily(supports: upTo(1008)) == 1008)
        #expect(TitleMetal.appleFamily(supports: upTo(1010)) == 1010)
        #expect(TitleMetal.appleFamily(supports: upTo(1011)) == 1011)
        #expect(TitleMetal.appleFamily(supports: upTo(1013)) == 1013)
        for top in [1007, 1008, 1009, 1010, 1011, 1013] {
            let id = TitleMetal.appleFamily(supports: upTo(top))
            #expect(TitleModel.runtimePolicy.plan(for: Self.appleGPU(id)).entries.map(\.id) == ["metal.q4", "ant-cpu"])
        }
    }

    @Test func metalEntriesApplyOnlyToMetalDevices() {
        #expect(RuntimeBackend("metal").listsDevices)
        let vulkan = RuntimeDevice(backend: "vulkan", vendor: 0x106b, device: 1009, name: "Apple M3 Ultra", driverName: "MoltenVK",
                                   driverVersion: 1, uuid: [UInt8](repeating: 0, count: 16))
        #expect(TitleModel.runtimePolicy.plan(for: vulkan).entries.map(\.id) == ["ant-cpu"])
        var metal = vulkan
        metal.backend = "metal"
        #expect(TitleModel.runtimePolicy.plan(for: metal).entries.map(\.id) == ["metal.q4", "ant-cpu"])
    }

    @Test func noMetalDeviceKeepsTheCPU() {
        #expect(TitleMetal.plannedEntry(policy: Self.anyApple, device: { nil }) == nil)
        #expect(TitleMetal.select(policy: Self.anyApple, path: Self.tiny.path, selfTestPrompt: [1, 2], reference: { _ in [] },
                                  device: { nil }) == nil)
    }

    /// An open that never returns (a shader build or command buffer that stops answering) keeps the CPU kernels once the
    /// self-test's deadline passes, instead of holding the load, and the CPU reference never runs for it.
    @Test func anOpenThatHangsKeepsTheCPU() {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let release = DispatchSemaphore(value: 0), returned = DispatchSemaphore(value: 0)
        final class Outcome: @unchecked Sendable { var selected = true; var references = 0 }
        let outcome = Outcome()
        Thread {
            let g = TitleMetal.select(policy: Self.anyApple, path: Self.tiny.path, selfTestPrompt: [1, 2],
                                      reference: { _ in outcome.references += 1; return [] }, checkSeconds: 1,
                                      open: { _, _ in release.wait(); throw TitleMetalError.unsupported("released by the test") })
            outcome.selected = g != nil
            returned.signal()
        }.start()
        let done = returned.wait(timeout: .now() + 20) == .success
        release.signal()
        if !done { _ = returned.wait(timeout: .now() + 20) }
        #expect(done, "the load waited on the hung open")
        #expect(!outcome.selected)
        #expect(outcome.references == 0)
    }

    /// The tiny file's shapes are none the Metal kernels take: the load refuses it, and AntTitle writes on the CPU.
    @Test func aFileTheKernelsRefuseKeepsTheCPU() throws {
        guard let d = MTLCreateSystemDefaultDevice() else { return }
        #if !targetEnvironment(simulator)
        if d.supportsFamily(.apple7) {
            #expect { try TitleMetal(path: Self.tiny.path, device: d) } throws: { e in
                if case TitleMetalError.unsupported = e { return true }
                return false
            }
        }
        #endif
        var reference = 0
        #expect(TitleMetal.select(policy: Self.anyApple, path: Self.tiny.path, selfTestPrompt: [1, 2],
                                  reference: { _ in reference += 1; return [] }) == nil)
        #expect(reference == 0)
        // the tiny file's own positions can't hold the self-test's prompt: no selection, and no error at load
        #expect(try !AntTitle(path: Self.tiny.path, maxTokens: 8, policy: Self.anyApple).onMetal)
        let path = try Self.tinyWithContext()
        defer { try? FileManager.default.removeItem(at: URL(fileURLWithPath: path).deletingLastPathComponent()) }
        let title = try AntTitle(path: path, maxTokens: 8, policy: Self.anyApple)
        #expect(!title.onMetal)
        let recorder = RunRecorder()
        _ = try InferenceContext.$runRecorder.withValue(recorder) { try title.describe("hello world") }
        #expect(recorder.recorded == [.antKernels(graph: "tiny_decoder.antk")])
    }

    /// Where the Metal decoder can't load, Title loads on the CPU kernels and writes there, under a policy that puts Metal
    /// first for every Apple GPU.
    @Test func whereTheDecoderCantLoadTheCPUKernelsWrite() async throws {
        let path = try Self.tinyWithContext()
        defer { try? FileManager.default.removeItem(at: URL(fileURLWithPath: path).deletingLastPathComponent()) }
        for policy in [Self.anyApple, TitleModel.runtimePolicy] {
            let title = try AntTitle(path: path, maxTokens: 8, policy: policy, metalCanLoad: false)
            #expect(!title.onMetal)
            #expect(!title.leftMetalOnMemoryWarning)
            let recorder = RunRecorder()
            _ = try InferenceContext.$runRecorder.withValue(recorder) { try title.describe("hello world") }
            #expect(recorder.recorded == [.antKernels(graph: "tiny_decoder.antk")])
            // a memory warning with no Metal decoder open changes nothing
            title.memoryWarning()
            #expect(!title.leftMetalOnMemoryWarning)
        }
        // Titles, where Metal refuses the file: the CPU kernels write its cards, suspended or not.
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("title-cpu-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("ant"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.copyItem(atPath: path, toPath: dir.appendingPathComponent(TitleModel.antKernels).path)
        let titles = try await TitleModel.$runtimePolicyOverride.withValue(Self.anyApple) {
            try await Titles(directory: dir, maxTokens: 8)
        }
        let recorder = RunRecorder()
        _ = try await InferenceContext.$runRecorder.withValue(recorder) { try await titles.describe("hello world") }
        #expect(recorder.recorded == [.antKernels(graph: "title.antk")])
        await titles.suspend()
        _ = try await titles.describe("hello world")
        await titles.resume()
    }

    #if targetEnvironment(simulator)
    /// The simulator's GPU never serves: Title writes on the CPU kernels there.
    @Test func theSimulatorKeepsTheCPU() throws {
        let d = try #require(MTLCreateSystemDefaultDevice())
        #expect(throws: TitleMetalError.unsupported("the simulator's GPU")) { try TitleMetal(path: Self.tiny.path, device: d) }
        let path = try Self.tinyWithContext()
        defer { try? FileManager.default.removeItem(at: URL(fileURLWithPath: path).deletingLastPathComponent()) }
        let title = try AntTitle(path: path, maxTokens: 8, policy: Self.anyApple)
        #expect(!title.onMetal)
        _ = try title.describe("hello world")
    }
    #endif
}

/// Title on the device's GPU: TITLE_ANTK names the shipped 4-bit file, read in place and never written. Through AntTitle
/// with metal.q4 on, Metal serves after its self-test and writes the CPU kernels' tokens; every failure moves a text,
/// or the model, to the CPU kernels.
/// The shipped file the device tests read: TITLE_ANTK, or `title.antk` in the iOS harness's bundle; none on the simulator.
let titleMetalFile: String? = {
    #if targetEnvironment(simulator)
    return nil
    #else
    if let f = ProcessInfo.processInfo.environment["TITLE_ANTK"] { return f }
    return Bundle.main.path(forResource: "title", ofType: "antk")
    #endif
}()

@Suite(.serialized, .enabled(if: titleMetalFile != nil)) struct TitleMetalDeviceTests {
    static let file = titleMetalFile
    static let env = ProcessInfo.processInfo.environment
    static let passages = [
        AntTitle.selfTestPassage,
        "Researchers measured how fast glaciers in the Alps retreated over the last decade and found the pace doubled since 2015.",
        "The recipe calls for two cups of flour, a pinch of salt and butter cut into small cubes before it goes into the oven.",
        String(repeating: "A long passage keeps going with more sentences about the harbor, its ships and the people who work there. ", count: 120),
    ]

    static func sha256(_ path: String) throws -> String {
        let h = SHA256.hash(data: try Data(contentsOf: URL(fileURLWithPath: path), options: .alwaysMapped))
        return h.map { String(format: "%02x", $0) }.joined()
    }

    static func open() throws -> AntTitle {
        try AntTitle(path: try #require(file), policy: TitleMetalTests.anyApple)
    }

    static func placement(_ title: AntTitle, _ text: String) throws -> [GraphPlacement] {
        let recorder = RunRecorder()
        _ = try InferenceContext.$runRecorder.withValue(recorder) { try title.describe(text) }
        return recorder.recorded
    }

    /// Metal serves, and its replies are compared with the CPU kernels' on the self-test passage and the public passages.
    @Test func metalServesAndWritesTheCPUKernelsTokens() throws {
        let path = try #require(Self.file)
        let before = try Self.sha256(path)
        print("model \(path) sha256 \(before), kernels \(TitleMetal.kernelSHA256)")
        let title = try Self.open()
        #expect(title.onMetal)
        var same = 0
        for (i, text) in Self.passages.enumerated() {
            let ids = try title.promptIDs(for: text)
            let gpu = try #require(try title.reply(to: ids, gpu: true)), cpu = try #require(try title.reply(to: ids, gpu: false))
            let first = zip(gpu, cpu).enumerated().first { $0.element.0 != $0.element.1 }?.offset ?? min(gpu.count, cpu.count)
            print("passage \(i): \(ids.count) prompt tokens, Metal \(gpu.count) and CPU \(cpu.count) reply tokens, \(gpu == cpu ? "identical" : "first differ at \(first)")")
            if gpu == cpu { same += 1 }
            let card = try title.describe(text)
            #expect(!card.title.isEmpty)
        }
        print("Metal against the CPU kernels: \(same) of \(Self.passages.count) identical")
        // M2 keeps the products' inputs in float where the CPU kernels quantize them to int8, so a reply can part from
        // the CPU's after a few tokens (on the M3 Ultra, passages 2 and 3 at tokens 18 and 15). metal.q4's numerics
        // claim waits on that decision; until then this records it.
        withKnownIssue("M2's replies can part from the CPU kernels'", isIntermittent: true) {
            #expect(same == Self.passages.count)
        }
        // A memory warning from the system moves Title to the CPU kernels, as it should; on the 16GB M1 one can
        // arrive mid-run.
        if title.leftMetalOnMemoryWarning { print("Title left Metal on a memory warning during the run") }
        #expect(title.onMetal || title.leftMetalOnMemoryWarning)
        #expect(try Self.sha256(path) == before)
    }

    /// The compiled policy runs Metal on this device's GPU, Apple7 or later, after the self-test; a policy with Metal
    /// off keeps the CPU kernels.
    @Test func theCompiledPolicyRunsOnMetal() throws {
        let path = try #require(Self.file)
        let title = try AntTitle(path: path, policy: TitleModel.runtimePolicy)
        #expect(title.onMetal)
        #expect(try Self.placement(title, Self.passages[1]).allSatisfy { $0.backend?.hasPrefix("metal ") == true })
        #expect(try !AntTitle(path: path, policy: .defaultOnly).onMetal)
    }

    /// Where the Metal decoder can't load, the shipped file writes on the CPU kernels: the CPU's own tokens, and no GPU
    /// placement.
    @Test func whereMetalCantLoadTheShippedFileWritesOnTheCPU() throws {
        let path = try #require(Self.file)
        let title = try AntTitle(path: path, policy: TitleModel.runtimePolicy, metalCanLoad: false)
        #expect(!title.onMetal)
        let ids = try title.promptIDs(for: Self.passages[1])
        #expect(try title.reply(to: ids, gpu: true) == nil)
        let cpu = try #require(try title.reply(to: ids, gpu: false))
        let placed = try Self.placement(title, Self.passages[1])
        #expect(placed.count == 1 && placed[0].backend == nil)
        #expect(try title.describe(Self.passages[1]) == Titles.parse(try TitleKernelsCPU(path: path).decode(cpu)))
    }

    /// The self-test's prefill runs on the matrix units wherever this GPU's prefill does, so it measures that path.
    @Test func theSelfTestRunsTheMatrixUnitsWhereTheyServe() throws {
        let path = try #require(Self.file)
        let mtl = try #require(MTLCreateSystemDefaultDevice())
        var apple10 = false
        if #available(macOS 26.0, iOS 26.0, *) { apple10 = mtl.supportsFamily(.apple10) }
        let probe = try AntTitle(path: path, policy: .defaultOnly).promptIDs(for: AntTitle.selfTestPassage)
        let gpu = try TitleMetal(path: path, device: mtl)
        defer { gpu.close() }
        #expect(gpu.matrixUnitProducts == 0)
        _ = try gpu.logits(after: probe, steps: 1)
        let used = gpu.matrixUnitProducts
        print("matrix units \(MetalDecoder.usesMatrixUnits(apple10: apple10) ? "on" : "off") on \(mtl.name): \(used) prefill products on them")
        #expect((used > 0) == MetalDecoder.usesMatrixUnits(apple10: apple10))
    }

    /// A reference the logits part from (the CPU's, negated), or one that throws, keeps the CPU kernels.
    @Test func aSelfTestThatDiffersKeepsTheCPU() throws {
        let path = try #require(Self.file)
        let cpu = try TitleKernelsCPU(path: path)
        let probe = [1, 2, 3]
        #expect(TitleMetal.select(policy: TitleMetalTests.anyApple, path: path, selfTestPrompt: probe,
                                  reference: { try cpu.promptLogits($0).map { -$0 } }) == nil)
        struct CPUFailed: Error {}
        #expect(TitleMetal.select(policy: TitleMetalTests.anyApple, path: path, selfTestPrompt: probe,
                                  reference: { _ in throw CPUFailed() }) == nil)
        // the CPU's own logits pass
        let gpu = try #require(TitleMetal.select(policy: TitleMetalTests.anyApple, path: path, selfTestPrompt: probe,
                                                 reference: { try cpu.promptLogits($0) }))
        gpu.close()
    }

    /// The cosine of Metal's logits against the CPU kernels' on Title's prompt for each passage (TITLE_PASSAGES, JSON
    /// lines with "id" and "text", else the passages here), after the prompt and after 16 greedy steps, as the self-test
    /// measures them: the runs each family's tolerance comes from. Every cosine must clear the self-test's tolerance.
    /// The controls show what a wrong answer scores.
    @Test func logitsAgainstTheCPUKernels() throws {
        let path = try #require(Self.file)
        let mtl = try #require(MTLCreateSystemDefaultDevice())
        let family = TitleMetal.runtimeDevice(mtl).device.map { "apple\($0 - 1000)" } ?? "none"
        var passages = Self.passages.enumerated().map { ("p\($0.offset)", $0.element) }
        if let f = Self.env["TITLE_PASSAGES"], !f.isEmpty {
            passages = try String(contentsOfFile: f, encoding: .utf8).split(separator: "\n").compactMap { line in
                guard let o = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
                      let id = o["id"] as? String, let text = o["text"] as? String else { return nil }
                return (id, text)
            }
        }
        passages.append(("self-test", AntTitle.selfTestPassage))
        let title = try AntTitle(path: path, policy: TitleModel.runtimePolicy)
        let cpu = try TitleKernelsCPU(path: path)
        let gpu = try TitleMetal(path: path, device: mtl)
        defer { gpu.close() }
        func f8(_ c: Double) -> String { String(format: "%.8f", c) }
        var worst = (prefill: 1.0, decode: 1.0)
        for (id, text) in passages {
            let ids = try title.promptIDs(for: text)
            var c: [Double] = []
            for steps in [1, TitleMetal.selfTestTokens] {
                let mine = try gpu.logits(after: ids, steps: steps)
                c.append(RuntimePolicy.Numerics.cosine(mine.logits, try cpu.promptLogits(ids + mine.tokens.dropLast())))
            }
            print("cosine \(family) \(mtl.name) \(id) \(ids.count) tokens: prefill \(f8(c[0])) decode \(f8(c[1]))")
            worst = (min(worst.prefill, c[0]), min(worst.decode, c[1]))
        }
        print("cosine \(family) \(mtl.name) min over \(passages.count) passages: prefill \(f8(worst.prefill)) decode \(f8(worst.decode))")
        // Controls on the CPU alone: the self-test prompt's logits against another passage's, against its own one token
        // short, and after 16 steps against after 15.
        let probe = try title.promptIDs(for: AntTitle.selfTestPassage)
        let base = try cpu.promptLogits(probe)
        let other = RuntimePolicy.Numerics.cosine(base, try cpu.promptLogits(try title.promptIDs(for: Self.passages[1])))
        let short = RuntimePolicy.Numerics.cosine(base, try cpu.promptLogits(Array(probe.dropLast())))
        let reply = try cpu.reply(to: probe, maxTokens: TitleMetal.selfTestTokens).tokens
        let step = RuntimePolicy.Numerics.cosine(try cpu.promptLogits(probe + reply.dropLast()), try cpu.promptLogits(probe + reply.dropLast(2)))
        print("cosine control: another passage \(f8(other)), one token short \(f8(short)), a decode step apart \(f8(step))")
        // The self-test's tolerance, which every family runs at; a measured family's own floor is in its evidence file.
        let floor = try #require(TitleModel.metalQ4.tolerance)
        if let own = TitleModel.metalTolerance[family] { print("cosine \(family) floor \(own), the self-test's \(floor)") }
        #expect(worst.prefill >= floor && worst.decode >= floor)
        #expect(other < floor && short < floor && step < floor)
    }

    /// The prompts of TITLE_CARDS (JSON lines with "id" and the prompt's token "ids") on the CPU kernels and on Metal: each
    /// reply's tokens, its card and its time, one JSON line per prompt and backend in TITLE_CARDS_OUT/cards.jsonl. Every
    /// reply must parse to a card with a title.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["TITLE_CARDS_OUT"] != nil))
    func cardsOnTheCPUAndOnMetal() throws {
        let path = try #require(Self.file)
        let title = try Self.open()
        try #require(title.onMetal)
        let cpu = try TitleKernelsCPU(path: path)
        let rows = try String(contentsOfFile: try #require(Self.env["TITLE_CARDS"]), encoding: .utf8).split(separator: "\n")
        var out: [String] = []
        for line in rows {
            let o = try #require(try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
            let id = try #require(o["id"] as? String), ids = try #require(o["ids"] as? [Int])
            for gpu in [false, true] {
                let start = DispatchTime.now().uptimeNanoseconds
                let tokens = try #require(try title.reply(to: ids, gpu: gpu))
                let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
                let card = Titles.parse(cpu.decode(tokens))
                #expect(!card.title.isEmpty, "\(id) \(gpu ? "metal" : "cpu")")
                let row: [String: Any] = ["id": id, "backend": gpu ? "metal" : "cpu", "tokens": tokens, "title": card.title,
                                          "description": card.description, "ms": ms]
                out.append(String(decoding: try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]), as: UTF8.self))
            }
        }
        let dir = URL(fileURLWithPath: try #require(Self.env["TITLE_CARDS_OUT"]))
        try (out.joined(separator: "\n") + "\n").write(to: dir.appendingPathComponent("cards.jsonl"), atomically: true, encoding: .utf8)
    }

    /// DecoderSweepTests' prompt lengths (TITLE_SWEEP_STRIDE past 64) on Metal: per length, the cosine of Metal's logits
    /// against the CPU kernels' after the prompt, and after Metal's first greedy token as the self-test holds them, with
    /// each backend's greedy token at both, written to TITLE_METAL_SWEEP_DIR/<file>-metal.txt as "length cosine1 metal1
    /// cpu1 cosine2 metal2 cpu2". Lengths whose two steps don't fit Title's 2,048 positions are left out. Every cosine at a
    /// length Title can send, its prompt template's tokens or more, must clear the self-test's tolerance; shorter ones are
    /// printed.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["TITLE_METAL_SWEEP_DIR"] != nil))
    func sweepAgainstTheCPUKernels() throws {
        let path = try #require(Self.file)
        let mtl = try #require(MTLCreateSystemDefaultDevice())
        let gpu = try TitleMetal(path: path, device: mtl)
        defer { gpu.close() }
        let cpu = try TitleKernelsCPU(path: path)
        let decoder = try DecoderModel(path: path)
        let V = decoder.decoder.vocab
        let floor = try #require(TitleModel.metalQ4.tolerance)
        func argmax(_ v: [Float]) -> Int { v.indices.max { v[$0] < v[$1] || (v[$0] == v[$1] && $0 > $1) }! }
        func f6(_ c: Double) -> String { String(format: "%.6f", c) }
        // The shortest prompt Title sends: its template around an empty passage.
        let shortest = try TitleKernelsCPU(path: path).encode(Titles.androidPrompt("")).count
        var lines: [String] = [], worst = 1.0, below = 1.0
        for n in Self.sweepLengths(stride: Int(Self.env["TITLE_SWEEP_STRIDE"] ?? "") ?? 8) where n + 2 <= Titles.contextTokens {
            let ids = (0..<n).map { ($0 * 7919 + 13) % V }
            do {
                let one = try gpu.logits(after: ids, steps: 1), two = try gpu.logits(after: ids, steps: 2)
                let c1 = try cpu.promptLogits(ids)
                let c2 = try cpu.promptLogits(ids + [one.tokens[0]])
                let k1 = RuntimePolicy.Numerics.cosine(one.logits, c1), k2 = RuntimePolicy.Numerics.cosine(two.logits, c2)
                if n >= shortest { worst = min(worst, k1, k2) } else { below = min(below, k1, k2) }
                lines.append("\(n) \(f6(k1)) \(one.tokens[0]) \(argmax(c1)) \(f6(k2)) \(two.tokens[1]) \(argmax(c2))")
            } catch {
                Issue.record("\(n) tokens: \(error)")
            }
        }
        let name = URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent
        let dir = URL(fileURLWithPath: try #require(Self.env["TITLE_METAL_SWEEP_DIR"]))
        try (lines.joined(separator: "\n") + "\n").write(to: dir.appendingPathComponent("\(name)-metal.txt"), atomically: true, encoding: .utf8)
        print("metal sweep \(mtl.name): \(lines.count) lengths, worst cosine \(f6(worst)), self-test floor \(floor)")
        print("metal sweep: worst cosine \(f6(worst)) from \(shortest) tokens, \(f6(below)) below")
        #expect(worst >= floor)
    }

    /// DecoderSweepTests.lengths: every length to 64, then every `stride`th with its offset turning through the residues
    /// of 8, each chunk's edges, Title's prompt budget, and 2,048.
    static func sweepLengths(stride s: Int) -> [Int] {
        var set = Set(1...64)
        var k = 0
        for base in Swift.stride(from: 64, through: 2048, by: s) { set.insert(min(2048, base + k % 8)); k += 1 }
        for edge in Swift.stride(from: 256, through: 2048, by: 256) { set.formUnion([edge - 1, edge, edge + 1]) }
        set.formUnion([1950, 1951, 1952, 2047, 2048])
        return set.filter { $0 <= 2048 }.sorted()
    }

    /// A non-finite step, and GPU work refused in the background, send that text to the CPU kernels; Metal stays.
    @Test(arguments: [TitleMetalError.nonFinite("injected"), .notPermitted("injected")])
    func aStepTheGPUFailsGoesToTheCPU(fault: TitleMetalError) throws {
        let title = try Self.open()
        try #require(title.onMetal)
        let text = Self.passages[1]
        title.injectMetalFault(fault)
        let cpu = try Self.placement(title, text)
        #expect(cpu.count == 1 && cpu[0].backend == nil)
        #expect(title.onMetal)
        let gpu = try Self.placement(title, text)
        #expect(gpu.count == 1 && gpu[0].backend?.hasPrefix("metal ") == true)
    }

    /// Any other GPU failure turns Metal off for the model; later texts run on the CPU kernels.
    @Test func aGPUErrorMovesTheModelToTheCPU() throws {
        let title = try Self.open()
        try #require(title.onMetal)
        title.injectMetalFault(.gpu("injected"))
        let cpu = try Self.placement(title, Self.passages[1])
        #expect(cpu.count == 1 && cpu[0].backend == nil)
        #expect(!title.onMetal)
        #expect(try Self.placement(title, Self.passages[2]).allSatisfy { $0.backend == nil })
    }

    /// A memory warning frees the Metal decoder; later texts run on the CPU kernels.
    @Test func aMemoryWarningMovesTheModelToTheCPU() throws {
        let title = try Self.open()
        try #require(title.onMetal)
        title.memoryWarning()
        #expect(!title.onMetal)
        #expect(title.leftMetalOnMemoryWarning)
        #expect(try Self.placement(title, Self.passages[1]).allSatisfy { $0.backend == nil })
        title.memoryWarning()
    }

    /// After a memory warning Metal loads again at the first text written in the foreground 10 minutes on, not before,
    /// and not while the app asks for no GPU work.
    @Test func metalLoadsAgainTenMinutesAfterAMemoryWarning() throws {
        let title = try Self.open()
        try #require(title.onMetal)
        let start = Date()
        var now = start
        title.setClock { now }
        title.memoryWarning()
        #expect(!title.onMetal)
        now = start.addingTimeInterval(AntTitle.metalRetryInterval - 1)
        #expect(try Self.placement(title, Self.passages[1]).allSatisfy { $0.backend == nil })
        #expect(!title.onMetal && title.leftMetalOnMemoryWarning)
        // Due, but in the background: the CPU kernels write it and nothing loads.
        now = start.addingTimeInterval(AntTitle.metalRetryInterval)
        title.allowGPU(false)
        #expect(try Self.placement(title, Self.passages[1]).allSatisfy { $0.backend == nil })
        #expect(!title.onMetal)
        // Back in the foreground: this text loads Metal, passes its self-test, and runs there.
        title.allowGPU(true)
        #expect(try Self.placement(title, Self.passages[1]).allSatisfy { $0.backend?.hasPrefix("metal ") == true })
        #expect(title.onMetal && !title.leftMetalOnMemoryWarning)
        // A second warning starts a new interval from its own time.
        now = start.addingTimeInterval(2 * AntTitle.metalRetryInterval)
        title.memoryWarning()
        now = start.addingTimeInterval(3 * AntTitle.metalRetryInterval - 1)
        #expect(try Self.placement(title, Self.passages[2]).allSatisfy { $0.backend == nil })
        now = start.addingTimeInterval(3 * AntTitle.metalRetryInterval)
        #expect(try Self.placement(title, Self.passages[2]).allSatisfy { $0.backend?.hasPrefix("metal ") == true })
    }

    /// A GPU error isn't a memory warning: Metal stays closed, however long after.
    @Test func aGPUErrorIsNotRetried() throws {
        let title = try Self.open()
        try #require(title.onMetal)
        let start = Date()
        var now = start
        title.setClock { now }
        title.injectMetalFault(.gpu("injected"))
        _ = try Self.placement(title, Self.passages[1])
        #expect(!title.onMetal)
        now = start.addingTimeInterval(10 * AntTitle.metalRetryInterval)
        #expect(try Self.placement(title, Self.passages[2]).allSatisfy { $0.backend == nil })
        #expect(!title.onMetal)
    }

    /// While the app asks for no GPU work, texts run on the CPU kernels; after, on Metal again.
    @Test func aSuspendedGPUSendsTextsToTheCPU() throws {
        let title = try Self.open()
        try #require(title.onMetal)
        title.allowGPU(false)
        #expect(try Self.placement(title, Self.passages[1]).allSatisfy { $0.backend == nil })
        title.allowGPU(true)
        #expect(try Self.placement(title, Self.passages[1]).allSatisfy { $0.backend?.hasPrefix("metal ") == true })
    }

    /// suspend() returns while Metal is writing a card, rather than waiting on the Titles actor for the card to end, and
    /// the card in progress stops at its next submission and is written on the CPU kernels.
    @Test func suspendReturnsWhileACardIsWriting() async throws {
        let source = URL(fileURLWithPath: try #require(Self.file)).resolvingSymlinksInPath()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("title-suspend-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("ant"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createSymbolicLink(at: dir.appendingPathComponent(TitleModel.antKernels), withDestinationURL: source)
        let titles = try await TitleModel.$runtimePolicyOverride.withValue(TitleMetalTests.anyApple) {
            try await Titles(directory: dir)
        }
        let engine = await titles.engineForTests
        try #require(engine.onMetal)
        // The card's first check between submissions holds it there, on the actor, until the test lets it go.
        let started = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0)
        let once = NSLock()
        nonisolated(unsafe) var held = false
        engine.setBetweenSubmissions {
            guard once.withLock({ let first = !held; held = true; return first }) else { return }
            started.signal()
            _ = release.wait(timeout: .now() + 20)
        }
        let card = Task {
            let recorder = RunRecorder()
            _ = try await InferenceContext.$runRecorder.withValue(recorder) { try await titles.describe(Self.passages[1]) }
            return recorder.recorded
        }
        await withCheckedContinuation { c in DispatchQueue.global().async { started.wait(); c.resume() } }
        let t0 = Date()
        await titles.suspend()
        let waited = Date().timeIntervalSince(t0)
        release.signal()
        #expect(waited < 5, "suspend() waited \(waited)s for the card")
        // Suspended mid-card: Metal stopped submitting, and the CPU kernels wrote the card.
        #expect(try await card.value == [.antKernels(graph: "title.antk")])
        engine.setBetweenSubmissions(nil)
        await titles.resume()
        let recorder = RunRecorder()
        _ = try await InferenceContext.$runRecorder.withValue(recorder) { try await titles.describe(Self.passages[1]) }
        #expect(recorder.recorded.allSatisfy { $0.backend?.hasPrefix("metal ") == true })
    }

    /// A copy of the file with a NaN in a norm, in a private folder: the load refuses it before any GPU work, and the
    /// shipped file is unchanged.
    @Test func aNonFiniteWeightIsRefusedAtLoad() throws {
        let source = URL(fileURLWithPath: try #require(Self.file)).resolvingSymlinksInPath()
        let before = try Self.sha256(source.path)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("title-metal-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? FileManager.default.removeItem(at: dir) }
        let copy = dir.appendingPathComponent("title.antk")
        try FileManager.default.copyItem(at: source, to: copy)
        // A shipped file may be read-only, and the copy keeps its mode.
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: copy.path)
        let values = try copy.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileResourceIdentifierKey])
        let sourceID = try source.resourceValues(forKeys: [.fileResourceIdentifierKey]).fileResourceIdentifier
        try #require(values.isRegularFile == true && values.isSymbolicLink != true)
        try #require(!(values.fileResourceIdentifier?.isEqual(sourceID) ?? true))
        let d = try TextDecoderEntries(path: copy.path)
        let at = try #require(d.offset("l0.norm_mlp"))
        let h = try FileHandle(forWritingTo: copy)
        try h.seek(toOffset: UInt64(at + 8))
        try h.write(contentsOf: withUnsafeBytes(of: Float.nan.bitPattern.littleEndian) { Data($0) })
        try h.close()
        let mtl = try #require(MTLCreateSystemDefaultDevice())
        #expect { try TitleMetal(path: copy.path, device: mtl) } throws: { e in "\(e)".contains("non-finite") }
        #expect(try Self.sha256(source.path) == before)
    }
}

/// The byte offsets of an .antk file's named entries, read from its index.
struct TextDecoderEntries {
    let bytes: Data
    init(path: String) throws { bytes = try Data(contentsOf: URL(fileURLWithPath: path), options: .alwaysMapped) }

    func offset(_ name: String) -> Int? {
        func u(_ o: Int, _ n: Int) -> Int { (0..<n).reduce(0) { $0 | Int(bytes[o + $1]) << (8 * $1) } }
        var o = 24
        for _ in 0..<u(16, 4) {
            let len = u(o, 2), key = String(decoding: bytes[(o + 2)..<(o + 2 + len)], as: UTF8.self)
            if key == name { return u(o + 2 + len, 8) }
            o += 18 + len
        }
        return nil
    }
}
#endif
