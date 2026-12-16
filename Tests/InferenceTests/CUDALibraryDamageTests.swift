// A libantcuda.so cut short (a partial copy, a full disk) is an error from the shim, never a crash: dlopen maps a
// shared object's segments by its headers, and touching one past the end of the file raised SIGBUS inside dlopen, which
// took the app down during selection. Both ways the shim finds the library are checked: a path, and LD_LIBRARY_PATH.
#if canImport(CAntCUDAShim) && os(Linux)
import CAntCUDAShim
import Foundation
import Testing

@Suite(.serialized) struct CUDALibraryDamageTests {
    /// Real ELF bytes from this process: its executable, a position-independent one with the same program headers a
    /// shared object has, or, when that is too short (a test runner that loads the tests as a library), the first
    /// mapped shared object that is long enough.
    static func elfBytes(_ count: Int) throws -> Data {
        // /proc files report a size of 0, so they're read to their end rather than by size.
        let maps = (try? FileHandle(forReadingFrom: URL(fileURLWithPath: "/proc/self/maps")).readToEnd())
            .flatMap { $0.map { String(decoding: $0, as: UTF8.self) } } ?? ""
        let mapped = maps.split(separator: "\n").compactMap { line in
            line.split(separator: " ", omittingEmptySubsequences: true).last.map(String.init)
        }.filter { $0.hasPrefix("/") && $0.contains(".so") }
        for path in ["/proc/self/exe"] + mapped {
            let url = URL(fileURLWithPath: path).resolvingSymlinksInPath()
            guard let bytes = try? Data(contentsOf: url, options: .alwaysMapped).prefix(count),
                  bytes.count == count, bytes.prefix(4) == Data([0x7f, 0x45, 0x4c, 0x46]) else { continue }
            return Data(bytes)
        }
        throw CocoaError(.fileReadCorruptFile)
    }

    /// A folder holding a libantcuda.so of `bytes` of a real library's first bytes.
    static func damaged(_ bytes: Int) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("antcuda-damaged-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try elfBytes(bytes).write(to: dir.appendingPathComponent("libantcuda.so"))
        return dir
    }

    func open(_ path: String?) -> (Int32, String) {
        var h: OpaquePointer?
        var err = [CChar](repeating: 0, count: 512)
        let r = acs_open_library(path, &h, &err, Int32(err.count))
        if r == 0 { acs_release(h) }
        return (r, String(cString: err))
    }

    @Test(arguments: [4096, 64 * 1024])
    func aLibraryCutShortIsAnError(bytes: Int) throws {
        let dir = try Self.damaged(bytes)
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("libantcuda.so").path
        let (r, why) = open(path)
        #expect(r == Int32(AKC_NO_LIBRARY.rawValue))
        #expect(why.contains("libantcuda.so at \(path) is damaged"), "\(why)")
    }

    @Test func oneFoundThroughTheLibraryPathIsCheckedToo() throws {
        let dir = try Self.damaged(4096)
        let before = ProcessInfo.processInfo.environment["LD_LIBRARY_PATH"]
        setenv("LD_LIBRARY_PATH", dir.path + (before.map { ":" + $0 } ?? ""), 1)
        defer {
            if let before { setenv("LD_LIBRARY_PATH", before, 1) } else { unsetenv("LD_LIBRARY_PATH") }
            try? FileManager.default.removeItem(at: dir)
        }
        let (r, why) = open(nil)
        #expect(r == Int32(AKC_NO_LIBRARY.rawValue))
        #expect(why.contains("is damaged"), "\(why)")
    }

    @Test func aFileThatIsntELFIsAnError() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("antcuda-text-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("libantcuda.so").path
        try Data("not a library".utf8).write(to: URL(fileURLWithPath: path))
        let (r, why) = open(path)
        #expect(r == Int32(AKC_NO_LIBRARY.rawValue))
        #expect(why.contains("not a 64-bit ELF shared object"), "\(why)")
    }

    /// Where the shim looks first: a libantcuda.so in the test executable's folder.
    static let besideExecutable = URL(fileURLWithPath: "/proc/self/exe").resolvingSymlinksInPath()
        .deletingLastPathComponent().appendingPathComponent("libantcuda.so").path

    /// A library beside the executable that its group can write is skipped, as one every user can write is: another
    /// member of the group could have replaced it. Without that bit, the same file is checked, and found not to be ELF.
    /// The test stands aside when a real library already sits there, rather than replace or misread it.
    @Test(.enabled(if: !FileManager.default.fileExists(atPath: CUDALibraryDamageTests.besideExecutable),
                   "a libantcuda.so already sits beside the test executable"))
    func oneBesideTheExecutableThatItsGroupCanWriteIsSkipped() throws {
        let path = Self.besideExecutable
        try Data("not a library".utf8).write(to: URL(fileURLWithPath: path))
        defer { try? FileManager.default.removeItem(atPath: path) }

        try #require(chmod(path, 0o664) == 0)
        let (r, why) = open(nil)
        // A machine with the real library elsewhere loads that one; only the reasons of a failed search say what happened.
        guard r != 0 else { return }
        #expect(why.contains("skipped \(path): it is writable by its group"), "\(why)")

        try #require(chmod(path, 0o644) == 0)
        let (r2, why2) = open(nil)
        guard r2 != 0 else { return }
        #expect(why2.contains("not a 64-bit ELF shared object"), "\(why2)")
    }
}
#endif
