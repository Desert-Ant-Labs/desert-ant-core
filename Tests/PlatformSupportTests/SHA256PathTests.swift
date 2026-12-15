#if canImport(CSHA256) && !canImport(CryptoKit) && !os(Windows)
import CSHA256
@testable import PlatformSupport
import Testing

/// Bitcoin Core's SHA-256 on Linux and Android: each compression this CPU runs (SHA instructions, portable) against
/// Bitcoin Core's own test vectors (src/test/crypto_tests.cpp, sha256_testvectors) and against the Swift loop.
@Suite(.serialized) struct SHA256PathTests {
    static let vectors: [(String, String)] = [
        ("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        ("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        ("message digest", "f7846f55cf23e14eebeab5b4e1550cad5b509e3348fbc4efa3a1413d393cb650"),
        ("secure hash algorithm", "f30ceb2bb2829e79e4ca9753d35a8ecc00262d164cc077080295381cbd643f0d"),
        ("SHA256 is considered to be safe", "6819d915c73f4d1e77e4e1b52d1fa0f9cf9beaead3939f15874bd988e2a23630"),
        ("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
        ("For this sample, this 63-byte string will be used as input data",
         "f08a78cbbaee082b052ae0708f32fa1e50c5c421aa772ba5dbb406a2ea6be342"),
        ("This is exactly 64 bytes long, not counting the terminating byte",
         "ab64eff7e88e2e46165e29f2bce41826bd4c7b3552f6b382a9e7d3af47c245f8"),
        ("As Bitcoin relies on 80 byte header hashes, we want to have an example for that.",
         "7406e8de7d6e4fffc573daef05aefb8806e7790f55eab5576f31349743cca743"),
    ]

    /// Bitcoin Core's LongTestString: 200000 groups of five bytes, i shifted by 0, 4, 8, 12 and 16.
    static let long: [UInt8] = (0..<200_000).flatMap { i in [0, 4, 8, 12, 16].map { UInt8(truncatingIfNeeded: i >> $0) } }

    static var paths: [csha256_path] {
        csha256_hardware_available() != 0 ? [CSHA256_HARDWARE, CSHA256_PORTABLE] : [CSHA256_PORTABLE]
    }

    static func library(_ bytes: [UInt8], pieces: inout SystemRandomNumberGenerator) -> [UInt8] {
        var h = LibrarySHA256(), at = 0
        while at < bytes.count {
            let n = Int.random(in: 0...min(bytes.count - at, 300), using: &pieces)
            h.update(bytes[at..<at + n]); at += n
        }
        return h.finalize()
    }

    static func swiftLoop(_ bytes: [UInt8]) -> [UInt8] { var s = SoftwareSHA256(); s.update(bytes); return s.finalize() }

    /// Selects `path`, runs `body`, and goes back to the hardware path the SDK runs.
    static func on(_ path: csha256_path, _ body: (String) throws -> Void) rethrows {
        let name = String(cString: csha256_use(path))
        defer { _ = csha256_use(CSHA256_HARDWARE) }
        try body(name)
    }

    @Test func eachPathMatchesBitcoinCoresVectors() {
        var rng = SystemRandomNumberGenerator()
        let cases = Self.vectors.map { (Array($0.0.utf8), $0.1) } + [
            ([UInt8](repeating: UInt8(ascii: "a"), count: 1_000_000), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"),
            (Self.long, "a316d55510b49662420f49d145d42fb83f31ef8dc016aa4e32df049991a91e26"),
        ]
        for path in Self.paths {
            Self.on(path) { name in
                for (input, hex) in cases {
                    var whole = LibrarySHA256(); whole.update(input)
                    #expect(SHA256.hex(whole.finalize()) == hex, "\(name), \(input.count) bytes at once")
                    #expect(SHA256.hex(Self.library(input, pieces: &rng)) == hex, "\(name), \(input.count) bytes in pieces")
                }
            }
        }
    }

    @Test func eachPathMatchesTheSwiftLoop() {
        var rng = SystemRandomNumberGenerator()
        let bytes = (0..<70_000).map { _ in UInt8.random(in: 0...255, using: &rng) }
        let lengths = Array(0...200) + [255, 256, 1023, 1024, 4095, 65_535, 65_536, 70_000]
        for path in Self.paths {
            Self.on(path) { name in
                for n in lengths {
                    let input = Array(bytes[..<n])
                    #expect(Self.library(input, pieces: &rng) == Self.swiftLoop(input), "\(name), \(n) bytes")
                }
            }
        }
    }

    @Test func theHardwarePathRunsWhereTheCPUHasIt() {
        Self.on(CSHA256_HARDWARE) { name in
            #if arch(x86_64) || arch(arm64)
            #expect((csha256_hardware_available() != 0) == name.contains("shani"), "\(name)")
            #endif
        }
        Self.on(CSHA256_PORTABLE) { #expect($0 == "standard") }
    }

    @Test func aCopyHashesOnIndependently() {
        var a = LibrarySHA256(); a.update(Array("abc".utf8))
        var b = a
        b.update(Array("def".utf8))
        #expect(SHA256.hex(a.finalize()) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        #expect(SHA256.hex(b.finalize()) == SHA256.hexDigest(Array("abcdef".utf8)))
    }
}
#endif
