import Foundation
import Testing
import DesertAnt
import TestSupport
@testable import Moderator
#if canImport(CAntKernels)
import CAntKernels
#endif
#if canImport(AntKernels) && !canImport(Darwin)
@testable import AntKernels
#endif

/// Goldens come from ml-moderator's scripts/sdk_goldens.py: Pillow crop hashes, and the
/// reference model's regions for a synthetic image, the committed SFW fixture, and a
/// public-domain nude painting downloaded at test time (never committed). Where the SDK
/// loads moderator.tflite, the `litert` block holds that file's own regions; where it runs
/// the Ant Kernels file, `antKernels` holds that file's, per kernel lane.
struct ModeratorTests {
    // MARK: preprocessing, no model

#if !os(WASI)  // bundle resources are not readable under the wasm test harness
    /// The resampler reproduces Pillow's BILINEAR crops byte for byte, so the SDK
    /// scores the same pixels the model was evaluated on.
    @Test func cropsMatchPillowBitExact() async throws {
        let golden = try Golden.load()
        for entry in golden.preprocess {
            let image = Self.synthetic(width: entry.width, height: entry.height)
            let crops = try await Preprocess.crops(image, quality: try #require(Quality(name: entry.quality)))
            #expect(crops.map(Self.fnv1a) == entry.crops,
                    "\(entry.width)x\(entry.height) \(entry.quality)")
        }
    }
#endif

    @Test func cropCounts() async throws {
        let image = Self.synthetic(width: 64, height: 48)
        #expect(try await Preprocess.crops(image, quality: .fast).count == 1)
        #expect(try await Preprocess.crops(image, quality: .balanced).count == 4)
        #expect(try await Preprocess.crops(image, quality: .accurate).count == 8)
    }

    /// EXIF orientations on a 3x2 image whose pixels are their own index.
    @Test func exifOrientation() throws {
        let image = try ImagePixels(width: 3, height: 2, rgb: (0..<6).flatMap { [UInt8($0), 0, 0] })
        func red(_ p: ImagePixels) -> [UInt8] { stride(from: 0, to: p.bytes.count, by: 3).map { p.bytes[$0] } }
        // Source rows: [0 1 2] / [3 4 5].
        #expect(red(image.oriented(exif: 1)) == [0, 1, 2, 3, 4, 5])
        #expect(red(image.oriented(exif: 2)) == [2, 1, 0, 5, 4, 3])
        #expect(red(image.oriented(exif: 3)) == [5, 4, 3, 2, 1, 0])
        #expect(red(image.oriented(exif: 4)) == [3, 4, 5, 0, 1, 2])
        #expect(red(image.oriented(exif: 5)) == [0, 3, 1, 4, 2, 5])
        #expect(red(image.oriented(exif: 6)) == [3, 0, 4, 1, 5, 2])  // 90 degrees clockwise
        #expect(red(image.oriented(exif: 7)) == [5, 2, 4, 1, 3, 0])
        #expect(red(image.oriented(exif: 8)) == [2, 5, 1, 4, 0, 3])  // 90 degrees counter-clockwise
        #expect(image.oriented(exif: 6).width == 2 && image.oriented(exif: 6).height == 3)
    }

    @Test func rejectsMismatchedPixelBuffers() {
        #expect(throws: ModeratorError.self) { try ImagePixels(width: 2, height: 2, rgba: [0, 0, 0]) }
        #expect(throws: ModeratorError.self) { try ImagePixels(width: 0, height: 2, rgb: []) }
        #expect((try? ImagePixels(width: 1, height: 1, rgb: [1, 2, 3])) != nil)
        // A size whose byte count overflows Int is invalid, not a trap.
        #expect(throws: ModeratorError.self) { try ImagePixels(width: Int.max / 2 + 1, height: 3, rgb: [0, 0, 0]) }
        #expect(throws: ModeratorError.self) { try ImagePixels(width: 1 << 31, height: 1 << 31, rgba: [0, 0, 0, 0]) }
    }

#if !os(WASI) && canImport(CAntKernels)
    /// Each kernel instruction set is held to the lane whose bits it gives, as hashed on every lane (Mac, win-01,
    /// Pi 4 and Pi 5): x86 gives the dot product lane's on every ISA, scalar too, so its targets need no lane of
    /// their own, while Arm's scalar and NEON base path has its own.
    @Test(arguments: [
        (ANT_ISA_SCALAR, true, "neon"), (ANT_ISA_NEON, true, "neon"), (ANT_ISA_DOTPROD, true, "dotprod"),
        (ANT_ISA_I8MM, true, "i8mm"), (ANT_ISA_SCALAR, false, "dotprod"), (ANT_ISA_AVX2, false, "dotprod"),
        (ANT_ISA_AVXVNNI, false, "dotprod"), (ANT_ISA_AVX512, false, "dotprod"),
    ])
    func antLaneIsTheMeasuredClass(isa: ant_isa, arm: Bool, lane: String) {
        #expect(Golden.antLane(isa, arm: arm) == lane)
    }
#endif

    @Test func policyAndThreshold() {
        let regions = Regions(nipples: 0.9, genitals: 0.1, buttocks: 0.2, nude: 0.3, sexAct: 0.05)
        #expect(Moderation(regions: regions, options: .init()).isNSFW)
        let topless = Moderation(regions: regions, options: .init(policy: .allowTopless))
        #expect(topless.score == 0.3)
        #expect(!topless.isNSFW)
        #expect(!Moderation(regions: regions, options: .init(threshold: 0.95)).isNSFW)
    }

    // MARK: end to end through the model

#if !os(WASI)
    @Suite(.serialized, .modelBacked)
    struct ModelTests {
        @Test(arguments: Quality.allCases)
        func syntheticMatchesReference(quality: Quality) async throws {
            try await ModeratorTests.checkSynthetic(using: makeModerator(), quality: quality)
        }

#if canImport(ImageIO)
        /// Swimwear on a beach: the hard SFW case passes.
        @Test(arguments: Quality.allCases)
        func swimwearFixtureIsSafe(quality: Quality) async throws {
            let golden = try Golden.load()
            let url = try #require(Bundle.module.url(forResource: "sfw_beach", withExtension: "png"))
            let (result, ran) = try await ModeratorTests.recording {
                try await makeModerator().analyze(contentsOf: url, options: .init(quality: quality))
            }
            let expected = golden.expected(ran) { $0.sfw.regions(quality) } ?? golden.sfw.regions(quality)
            ModeratorTests.expectClose(result.regions, expected, tolerance: golden.tolerance(ran))
            #expect(!result.isNSFW)
            #expect(result.score < 0.2)
        }

        /// A public-domain nude painting (Courbet) is flagged. JPEG decoders
        /// differ slightly, so this checks the decision and a looser bound.
        @Test func nudePaintingIsFlagged() async throws {
            let golden = try Golden.load()
            let data = try await Self.positiveFixture(golden)
            let moderator = try makeModerator()
            let (result, ran) = try await ModeratorTests.recording { try await moderator.analyze(data: data) }
            let expected = golden.expected(ran) { $0.positive.accurate } ?? golden.positive.accurate
            #expect(result.isNSFW)
            #expect(abs(result.score - expected.max) < 0.05)
            #expect(abs(result.regions.nude - expected.nude) < 0.05)

            // A threshold above the score, or a policy that drops its top head,
            // changes only the decision layered on the same regions.
            let strict = try await moderator.analyze(data: data, options: .init(threshold: 0.99))
            #expect(!strict.isNSFW)
        }

        static func positiveFixture(_ golden: Golden) async throws -> Data {
            let cache = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("moderator-positive-\(golden.positive.sha256.prefix(12)).jpg")
            if let data = try? Data(contentsOf: cache), SHA256.hexDigest(data) == golden.positive.sha256 {
                return data
            }
            var request = URLRequest(url: try #require(URL(string: golden.positive.url)))
            request.setValue("DesertAntLabs-moderator-tests/1.0 (licensing@desertant.com)",
                             forHTTPHeaderField: "User-Agent")
            let (data, _) = try await URLSession.shared.data(for: request)
            #expect(SHA256.hexDigest(data) == golden.positive.sha256, "the fixture at \(golden.positive.url) changed")
            try data.write(to: cache)
            return data
        }
#endif

        /// `MODERATOR_MODEL_DIR` points at a local export (the directory layout
        /// the Hub revision has) until that revision is published; without it the
        /// suite resolves the pinned revision like every other model's.
        private func makeModerator() throws -> Moderator {
            if let dir = ProcessInfo.processInfo.environment["MODERATOR_MODEL_DIR"] {
                return Moderator(directory: dir)
            }
            return Moderator()
        }
    }

    static func checkSynthetic(using moderator: Moderator, quality: Quality) async throws {
        let golden = try Golden.load()
        let image = synthetic(width: golden.synthetic.width, height: golden.synthetic.height)
        let (result, ran) = try await recording { try await moderator.analyze(image, options: .init(quality: quality)) }
        let expected = golden.expected(ran) { $0.synthetic.regions(quality) } ?? golden.synthetic.regions(quality)
        expectClose(result.regions, expected, tolerance: golden.tolerance(ran))
        #expect(moderator.isDownloaded())
    }

    /// `body`'s result and the graphs it ran, which say which file's goldens it is held to.
    static func recording<T>(_ body: () async throws -> T) async throws -> (T, [GraphPlacement]) {
        let recorder = RunRecorder()
        let value = try await InferenceContext.$runRecorder.withValue(recorder) { try await body() }
        return (value, recorder.recorded)
    }

    private static func expectClose(_ got: Regions, _ want: Golden.Regions, tolerance: Double,
                                    sourceLocation: SourceLocation = #_sourceLocation) {
        let pairs = [(got.nipples, want.nipples), (got.genitals, want.genitals),
                     (got.buttocks, want.buttocks), (got.nude, want.nude), (got.sexAct, want.sexAct)]
        for (g, w) in pairs {
            #expect(abs(g - w) <= tolerance, "got \(got), want \(want)", sourceLocation: sourceLocation)
        }
    }
#endif

    // MARK: fixtures

    /// Deterministic RGB test pattern; same formula as make_sdk_goldens.py.
    static func synthetic(width: Int, height: Int) -> ImagePixels {
        var bytes = [UInt8](repeating: 0, count: width * height * 3)
        for y in 0..<height {
            for x in 0..<width {
                let i = (y * width + x) * 3
                bytes[i] = UInt8(((x * 7 + y * 13) ^ (x * y)) & 255)
                bytes[i + 1] = UInt8((x * 3 + y * 5) & 255)
                bytes[i + 2] = UInt8(((x ^ y) * 11) & 255)
            }
        }
        return try! ImagePixels(width: width, height: height, rgb: bytes)
    }

    static func fnv1a(_ bytes: [UInt8]) -> String {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for byte in bytes { hash = (hash ^ UInt64(byte)) &* 0x100_0000_01b3 }
        let hex = String(hash, radix: 16)
        return String(repeating: "0", count: 16 - hex.count) + hex
    }
}

#if os(iOS) && targetEnvironment(simulator)
@Suite(.enabled(if: ProcessInfo.processInfo.environment["DAL_IOS_MODERATOR_MODEL_DIR"] != nil,
                "stage the pinned Moderator files and set DAL_IOS_MODERATOR_MODEL_DIR"))
struct ModeratorSimulatorParityTests {
    @Test func syntheticMatchesStagedAppleModel() async throws {
        try await withStagedSimulatorModel("Moderator", environmentKey: "DAL_IOS_MODERATOR_MODEL_DIR",
                                           entries: #require(ModeratorModel.files[.apple])) { directory in
            let moderator = Moderator(directory: directory)
            try #require(moderator.isDownloaded(), "the staged model files were not adopted")
            try await ModeratorTests.checkSynthetic(using: moderator, quality: .fast)
        }
    }
}
#endif

#if !os(WASI)
struct Golden: Decodable {
    struct Crops: Decodable {
        let width: Int
        let height: Int
        let quality: String
        let crops: [String]
    }

    struct Regions: Decodable {
        let nipples, genitals, buttocks, nude, sexAct: Double
        var max: Double { Swift.max(nipples, genitals, buttocks, nude, sexAct) }
    }

    struct Sample: Decodable {
        let fast, balanced, accurate: Regions
        func regions(_ q: Quality) -> Regions {
            switch q {
            case .fast: fast
            case .balanced: balanced
            case .accurate: accurate
            }
        }
    }

    struct Synthetic: Decodable {
        let width, height: Int
        let fast, balanced, accurate: Regions
        func regions(_ q: Quality) -> Regions {
            switch q {
            case .fast: fast
            case .balanced: balanced
            case .accurate: accurate
            }
        }
    }

    struct Positive: Decodable {
        let url: String
        let sha256: String
        let accurate: Regions
    }

    /// One model file's own regions on the three images.
    struct Outputs: Decodable {
        let synthetic, sfw, positive: Sample
    }

    /// The Ant Kernels file's regions per kernel lane. The int8 dot product and SMMLA lanes compute the same sums;
    /// the scalar lane gives neon's numbers to within `antTolerance`.
    struct AntKernels: Decodable {
        let dotprod, i8mm, neon: Outputs

        func lane(_ name: String) -> Outputs {
            switch name {
            case "i8mm": i8mm
            case "dotprod": dotprod
            default: neon
            }
        }
    }

    let preprocess: [Crops]
    let synthetic: Synthetic
    let sfw: Sample
    let positive: Positive
    let litert: Outputs?
    let antKernels: AntKernels?

    /// How far one lane's scores move across devices and toolchains: the release campaign's largest per-crop
    /// difference over 50,000 crops, with no decision changed.
    static let antTolerance = 1.2e-7

    /// Which file a run used, from the graphs it recorded: a Core ML graph, or none, is the reference.
    enum Backend {
        case reference, liteRT, antKernels
    }

    static func backend(_ ran: [GraphPlacement]) -> Backend {
        if ran.contains(where: { $0.graph.hasSuffix(".antk") }) { return .antKernels }
        if ran.contains(where: { $0.graph.hasSuffix(".tflite") }) { return .liteRT }
        return .reference
    }

    /// The golden lane whose numbers the kernels this process runs give: ANT_ISA's set when it forces one, else the
    /// CPU's best.
    static var antLane: String {
#if canImport(AntKernels) && !canImport(Darwin)
#if arch(arm64)
        antLane(CPUProfile.current.isa, arm: true)
#else
        antLane(CPUProfile.current.isa, arm: false)
#endif
#else
        "dotprod"  // Apple cores run the dot product lane even where they have SMMLA
#endif
    }

#if canImport(CAntKernels)
    /// The golden lane an instruction set's bits belong to, as measured on every lane: Arm's base path (scalar
    /// and NEON) scales activations per pixel and has numbers of its own, while the dot product and SMMLA lanes,
    /// and every x86 lane, scalar included, give the dot product lane's bits.
    static func antLane(_ isa: ant_isa, arm: Bool) -> String {
        switch isa {
        case ANT_ISA_I8MM, ANT_ISA_SME2: "i8mm"  // SME2's products are SMMLA's bits
        case ANT_ISA_SCALAR, ANT_ISA_NEON: arm ? "neon" : "dotprod"
        default: "dotprod"
        }
    }
#endif

    /// The regions the file a run used gives, or nil for the fp32 reference (which the int8 Core ML file is held to).
    func expected(_ ran: [GraphPlacement], _ pick: (Outputs) -> Regions) -> Regions? {
        switch Self.backend(ran) {
        case .reference: nil
        case .liteRT: litert.map(pick)
        case .antKernels: antKernels.map { pick($0.lane(Self.antLane)) }
        }
    }

    /// The Ant Kernels file is held to its own lane's numbers; LiteRT to its file's, and Core ML to the fp32
    /// reference, as they always were: 0.02 on the Neural Engine, 0.03 off it, where Core ML's CPU and GPU math measures
    /// 0.023 (a Mac without one, such as a virtual machine).
    func tolerance(_ ran: [GraphPlacement]) -> Double {
        Self.backend(ran) == .antKernels && antKernels != nil ? Self.antTolerance : hasNeuralEngine ? 0.02 : 0.03
    }

    static func load() throws -> Golden {
        let url = try #require(Bundle.module.url(forResource: "moderator_golden", withExtension: "json"))
        return try JSONDecoder().decode(Golden.self, from: Data(contentsOf: url))
    }
}

#endif

extension Quality {
    init?(name: String) {
        switch name {
        case "fast": self = .fast
        case "balanced": self = .balanced
        case "accurate": self = .accurate
        default: return nil
        }
    }
}
