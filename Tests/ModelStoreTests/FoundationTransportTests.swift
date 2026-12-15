// FoundationTransport against the local echo server (Tools/EchoServer.swift,
// which `mise run test:swift` starts on 127.0.0.1:$DAL_ECHO_PORT, 8199 when
// unset, as HTTPTests documents).
// The store's own logic is covered with mock transports; what only a real
// server can show is what the download delegate does with a redirect, which is
// what every Hub weights URL answers with.
//
// macOS and Linux, like HTTPClientTests: those are the hosts where the task
// starts the server and cleartext localhost works.
#if os(macOS) || os(Linux)
import Testing
import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
#if canImport(Darwin)
import Darwin
private let streamSocketType = SOCK_STREAM
#else
import Glibc
private let streamSocketType = Int32(SOCK_STREAM.rawValue)
#endif
import PlatformSupport
@testable import ModelStore

private let echoPort: UInt16 =
    ProcessInfo.processInfo.environment["DAL_ECHO_PORT"].flatMap { UInt16($0) } ?? 8199
private let echoServer = "http://127.0.0.1:\(echoPort)"

/// Whether the echo server is up. Xcode's test runner doesn't start one (only
/// the mise tasks do), so the suite skips there instead of failing.
private let echoServerIsListening: Bool = {
    let fd = socket(AF_INET, streamSocketType, 0)
    guard fd >= 0 else { return false }
    defer { close(fd) }
    var addr = sockaddr_in()
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = echoPort.bigEndian
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr)
    return withUnsafePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) == 0
        }
    }
}()

// Serialized: the echo server answers one connection at a time, and a trickle holds it for seconds.
@Suite(.serialized, .enabled(if: echoServerIsListening, "no echo server on 127.0.0.1:\(echoPort)"))
struct FoundationTransportTests {
    private func temporaryPath() -> String {
        NSTemporaryDirectory() + "dal-transport-\(UUID().uuidString)"
    }

    /// The download must survive the hop: same destination, same progress
    /// closure, one continuation. The delegate follows a redirect on a task of
    /// its own (see `willPerformHTTPRedirection`), so a hop is where all three
    /// would be dropped.
    @Test func aRedirectChainEndsAtTheFile() async throws {
        let dest = temporaryPath()
        defer { try? FileManager.default.removeItem(atPath: dest) }
        let reported = Reported()

        try await FoundationTransport().download("\(echoServer)/redirect/2", to: dest,
                                                 onBytes: { reported.append($0) })

        let bytes = try #require(FileManager.default.contents(atPath: dest))
        #expect(bytes == Data(repeating: 0x41, count: 1024))  // what /bytes/1024 serves
        #expect(reported.values.last == 1024)
    }

    /// A chain longer than the delegate's limit has to end as an error. The
    /// failure mode it guards against is the continuation never being resumed,
    /// which is a hung download rather than a failed one.
    @Test func aRedirectLoopFailsRatherThanHanging() async throws {
        let dest = temporaryPath()
        defer { try? FileManager.default.removeItem(atPath: dest) }

        await #expect(throws: ModelStoreError.self) {
            try await FoundationTransport().download("\(echoServer)/redirect/99", to: dest,
                                                     onBytes: { _ in })
        }
        #expect(!FileManager.default.fileExists(atPath: dest))
    }

    /// The Hub answers 404 for the file listing of a tag it doesn't have yet: a caller can tell that from a failed
    /// connection and say the version isn't out.
    @Test func aMissingRevisionIsReportedAsSuch() async throws {
        let url = "\(echoServer)/missing/api/models/org/model/tree/v9.9.9?recursive=true"
        await #expect {
            _ = try await FoundationTransport().tree(url)
        } throws: { error in
            guard case .notInRepo(let what) = error as? ModelStoreError else { return false }
            return what == url
        }
    }

    /// The message a limit failed with, or nil when the download succeeded or failed some other way.
    private func limitMessage(_ url: String, to dest: String, size: Int64?, _ budget: DownloadBudget) async -> String? {
        do {
            try await FoundationTransport().download(url, to: dest, expecting: size, within: budget, onBytes: { _ in })
            return nil
        } catch ModelStoreError.unreachable(let message) { return message } catch { return "\(error)" }
    }

    private func seconds(since start: ContinuousClock.Instant) -> Double {
        let d = ContinuousClock.now - start
        return Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
    }

    /// A server that sends part of the body and goes quiet, holding the connection open: without a stall limit the
    /// download waits for ever. It fails once the stall window passes, naming where it stopped.
    @Test func aBodyThatGoesQuietFailsWithWhereItStalled() async throws {
        let dest = temporaryPath()
        defer { try? FileManager.default.removeItem(atPath: dest) }
        let start = ContinuousClock.now
        let message = await limitMessage("\(echoServer)/stall/8192", to: dest, size: 32768,
                                         DownloadBudget(stallSeconds: 1, fetchSeconds: 60))
        // The count is what URLSession reported writing, which Darwin's download tasks hold back on a small body.
        let counted = try #require(message.flatMap { m in
            ["\(echoServer)/stall/8192 stalled at ", " of 32768 bytes for 1s"].allSatisfy(m.contains) ? m : nil })
        let at = counted.split(separator: " ")[4]
        #expect(at == "8192" || at == "0", "\(counted)")
        #expect((0.9..<6).contains(seconds(since: start)))
        #expect(!FileManager.default.fileExists(atPath: dest))
    }

    /// No headers at all is a stall too, at 0 bytes.
    @Test func aServerThatNeverAnswersFailsAtZeroBytes() async throws {
        let dest = temporaryPath()
        let message = await limitMessage("\(echoServer)/silent-download", to: dest, size: nil,
                                         DownloadBudget(stallSeconds: 0.5, fetchSeconds: 60))
        #expect(message == "fetching \(echoServer)/silent-download stalled at 0 of ? bytes for 0.5s")
    }

    /// A body slower in all than the stall window, but never quiet that long, arrives whole.
    @Test func aSlowButSteadyBodyArrives() async throws {
        let dest = temporaryPath()
        defer { try? FileManager.default.removeItem(atPath: dest) }
        let start = ContinuousClock.now
        try await FoundationTransport().download("\(echoServer)/trickle/8192", to: dest, expecting: 8192,
                                                 within: DownloadBudget(stallSeconds: 1, fetchSeconds: 60), onBytes: { _ in })
        #expect(seconds(since: start) > 1.3)
        #expect(FileManager.default.contents(atPath: dest) == Data(repeating: 0x41, count: 8192))
    }

    /// The listing's message when a limit stopped it, or nil when it came back.
    private func listingMessage(_ url: String, _ budget: DownloadBudget) async -> String? {
        do {
            _ = try await FoundationTransport().tree(url, within: budget)
            return nil
        } catch ModelStoreError.unreachable(let message) { return message } catch { return "\(error)" }
    }

    /// The file listing counts against the model's deadline: a server that never answers it fails the load at the
    /// deadline, not after the much longer stall window.
    @Test func aListingThatNeverAnswersFailsAtTheDeadline() async throws {
        let start = ContinuousClock.now
        let message = await listingMessage("\(echoServer)/silent-tree", DownloadBudget(stallSeconds: 30, fetchSeconds: 0.6))
        #expect(message == "fetching \(echoServer)/silent-tree took over the 0.6s a model's files may take (0 of ? bytes)")
        // Well short of the 30s stall window, with room for a loaded CI machine (12s measured on one).
        #expect(seconds(since: start) < 20)
    }

    /// A listing that trickles in, never quiet for the stall window, still ends at the deadline.
    @Test func aTricklingListingFailsAtTheDeadline() async throws {
        let start = ContinuousClock.now
        let message = await listingMessage("\(echoServer)/trickle/65536", DownloadBudget(stallSeconds: 30, fetchSeconds: 0.6))
        #expect(message == "fetching \(echoServer)/trickle/65536 took over the 0.6s a model's files may take (0 of ? bytes)")
        // Well short of the 30s stall window, with room for a loaded CI machine (12s measured on one).
        #expect(seconds(since: start) < 20)
    }

    /// A deadline already passed fails the listing before it sends anything.
    @Test func aListingAfterTheDeadlineFailsAtOnce() async throws {
        let budget = DownloadBudget(stallSeconds: 30, fetchSeconds: 0.05)
        try await Task.sleep(nanoseconds: 100_000_000)
        let message = await listingMessage("\(echoServer)/silent-tree", budget)
        #expect(message == "fetching \(echoServer)/silent-tree took over the 0.05s a model's files may take (0 of ? bytes)")
    }

    /// Within its limits the listing's answer comes back to be read: two bytes that aren't a listing fail as JSON.
    @Test func aListingThatArrivesIsRead() async throws {
        await #expect(throws: DecodingError.self) {
            _ = try await FoundationTransport().tree("\(echoServer)/bytes/2", within: DownloadBudget(stallSeconds: 5, fetchSeconds: 10))
        }
    }

    /// A steady trickle still ends at the model's deadline.
    @Test func aTrickleFailsAtTheDeadline() async throws {
        let dest = temporaryPath()
        defer { try? FileManager.default.removeItem(atPath: dest) }
        let message = await limitMessage("\(echoServer)/trickle/65536", to: dest, size: 65536,
                                         DownloadBudget(stallSeconds: 30, fetchSeconds: 0.6)) ?? "succeeded"
        #expect(message.hasPrefix("fetching \(echoServer)/trickle/65536 took over the 0.6s a model's files may take ("))
        #expect(!FileManager.default.fileExists(atPath: dest))
    }

    /// URLSession's own idle timeout (`timeoutInterval`) on this Foundation, against the same stalled body: what
    /// the watchdog is there for where it doesn't fire. Reports rather than asserts; DAL_PROBE_IDLE_TIMEOUT=1 runs it.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["DAL_PROBE_IDLE_TIMEOUT"] == "1"))
    func probeURLSessionIdleTimeout() async throws {
        let request: URLRequest = {
            var r = URLRequest(url: URL(string: "\(echoServer)/stall/4096")!)
            r.timeoutInterval = 2
            return r
        }()
        let start = ContinuousClock.now
        let outcome = await withTaskGroup(of: String.self) { group in
            group.addTask {
                do { _ = try await URLSession.shared.data(for: request); return "completed" }
                catch let e as URLError { return "URLError \(e.code.rawValue)" } catch { return "\(error)" }
            }
            group.addTask { try? await Task.sleep(nanoseconds: 15_000_000_000); return "no timeout within 15s" }
            let first = await group.next()!
            group.cancelAll()
            return first
        }
        print("probe: URLSession timeoutInterval 2s against a stalled body: \(outcome) after \(seconds(since: start))s")
    }

    /// A destination the transport can't create fails the download with an
    /// error instead of ending the process.
    @Test func anUnwritableDestinationThrows() async throws {
        let dest = temporaryPath() + "/missing-directory/file"

        await #expect(throws: ModelStoreError.self) {
            try await FoundationTransport().download("\(echoServer)/bytes/1024", to: dest, onBytes: { _ in })
        }
    }

    #if os(Linux)
    /// Every write to /dev/full fails with ENOSPC, as a full disk does. A
    /// download task wrote through a `try!` inside corelibs-foundation and
    /// aborted the process here.
    @Test func aFullDiskThrows() async throws {
        await #expect(throws: ModelStoreError.self) {
            try await FoundationTransport().download("\(echoServer)/bytes/1024", to: "/dev/full", onBytes: { _ in })
        }
    }
    #endif
}

private final class Reported: @unchecked Sendable {
    private let lock = NSLock()
    private var bytes: [Int64] = []
    func append(_ value: Int64) { lock.withLock { bytes.append(value) } }
    var values: [Int64] { lock.withLock { bytes } }
}
#endif
