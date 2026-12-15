// A libantcuda.so cut short (a partial copy, a full disk) is an error from the shim, never a crash: dlopen maps a
// shared object's segments by its headers, and touching one past the end of the file raised SIGBUS inside dlopen, which
// took the app down during selection. Both ways the shim finds the library are checked: a path, and LD_LIBRARY_PATH.
#if canImport(CAntCUDAShim) && os(Linux)
import CAntCUDAShim
import Foundation
import Testing

@Suite(.serialized) struct CUDALibraryDamageTests {
    /// This process's own executable, as the source of real ELF bytes: a position-independent one has the same program
    /// headers a shared object has.
    static func elfBytes(_ count: Int) throws -> Data {
        let exe = URL(fileURLWithPath: "/proc/self/exe").resolvingSymlinksInPath()
        let bytes = try Data(contentsOf: exe, options: .alwaysMapped).prefix(count)
        try #require(bytes.count == count && bytes.prefix(4) == Data([0x7f, 0x45, 0x4c, 0x46]))
        return bytes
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
}
#endif
