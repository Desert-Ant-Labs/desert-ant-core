// JSTransport (the wasm SDK's downloads, through the host's `fetch`) against the
// local echo server, which `mise run test:wasi` starts and names in
// DAL_ECHO_PORT: a body that goes quiet fails at the stall window, a slow but
// steady one arrives, and a trickle ends at the deadline.
#if os(WASI)
import Testing
import JavaScriptKit
import PlatformSupport
@testable import ModelStore

private let echoServer: String = {
    let port = JSObject.global.process.object?.env.object?["DAL_ECHO_PORT"].string ?? "8199"
    return "http://127.0.0.1:\(port)"
}()

/// A filesystem that keeps what the transport writes.
private final class Written: FileSystem, @unchecked Sendable {
    var files: [String: [UInt8]] = [:]
    func exists(_ path: String) -> Bool { files[path] != nil }
    func size(_ path: String) -> Int64? { files[path].map { Int64($0.count) } }
    func read(_ path: String) throws -> [UInt8] { files[path] ?? [] }
    func write(_ path: String, _ bytes: [UInt8]) throws { files[path] = bytes }
    func makeDirectory(_ path: String) throws {}
    func move(_ from: String, to: String) throws { files[to] = files.removeValue(forKey: from) }
    func remove(_ path: String) { files[path] = nil }
    func defaultCacheRoot() -> String { "/" }
}

@Suite(.serialized, .enabled(if: JSObject.global.process.object?.env.object?["DAL_ECHO_PORT"].string != nil,
                             "no echo server named in DAL_ECHO_PORT"))
struct JSTransportTests {
    private func limitMessage(_ path: String, size: Int64?, _ budget: DownloadBudget, into fs: Written) async -> String? {
        do {
            try await JSTransport(fileSystem: fs).download("\(echoServer)\(path)", to: "/f", expecting: size, within: budget,
                                                           onBytes: { _ in })
            return nil
        } catch ModelStoreError.unreachable(let message) { return message } catch { return "\(error)" }
    }

    @Test func aBodyThatGoesQuietFailsWithWhereItStalledAndWritesNothing() async {
        let fs = Written()
        let message = await limitMessage("/stall/8192", size: 32768, DownloadBudget(stallSeconds: 1, fetchSeconds: 60), into: fs)
        #expect(message == "fetching \(echoServer)/stall/8192 stalled at 8192 of 32768 bytes for 1s")
        #expect(fs.files.isEmpty)
    }

    @Test func aServerThatNeverAnswersFailsAtZeroBytes() async {
        let message = await limitMessage("/silent-download", size: nil, DownloadBudget(stallSeconds: 0.5, fetchSeconds: 60), into: Written())
        #expect(message == "fetching \(echoServer)/silent-download stalled at 0 of ? bytes for 0.5s")
    }

    @Test func aSlowButSteadyBodyArrives() async {
        let fs = Written()
        #expect(await limitMessage("/trickle/8192", size: 8192, DownloadBudget(stallSeconds: 1, fetchSeconds: 60), into: fs) == nil)
        #expect(fs.files["/f"] == [UInt8](repeating: 0x41, count: 8192))
    }

    @Test func aTrickleFailsAtTheDeadline() async {
        let fs = Written()
        let message = await limitMessage("/trickle/65536", size: 65536, DownloadBudget(stallSeconds: 30, fetchSeconds: 0.6), into: fs)
        #expect(message?.hasPrefix("fetching \(echoServer)/trickle/65536 took over the 0.6s a model's files may take (") == true)
        #expect(fs.files.isEmpty)
    }
}
#endif
