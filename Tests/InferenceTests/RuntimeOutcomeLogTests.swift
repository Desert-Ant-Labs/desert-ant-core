#if !os(WASI)
import Foundation
import Testing
@testable import Inference

/// The outcome log counts repeats in one row, keeps at most 32 rows in under 8KB, and keeps only the newest files.
@Suite struct RuntimeOutcomeLogTests {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("outcomes-\(UUID().uuidString)")

    @Test func aRepeatedOutcomeIsOneRowWithACount() {
        var log = RuntimeOutcomeLog(directory: dir, pid: 1)
        let s = RuntimeSelection<Int>.selected(.antCPU, 0, attempts: [.init(entry: "vulkan", result: .mismatch("bits")), .init(entry: "ant-cpu", result: .passed)])
        log.add(model: "voz", deviceClass: "qualcomm", s)
        log.add(model: "voz", deviceClass: "qualcomm", s)
        #expect(log.rows.count == 2)
        #expect(log.rows.map(\.count) == [2, 2])
        #expect(log.rows.map(\.result) == ["mismatch", "passed"])
    }

    @Test func noEntryPassedAndAKeptDefaultAreRecorded() {
        var log = RuntimeOutcomeLog(directory: dir, pid: 1)
        log.add(model: "redact", deviceClass: "apple", RuntimeSelection<Int>.noEntryPassed(attempts: [.init(entry: "a", result: .mismatch("x"))]))
        log.add(model: "redact", deviceClass: "apple", RuntimeSelection<Int>.keptDefault(.antCPU, 0, attempts: [.init(entry: "ant-cpu", result: .error("timeout"))]))
        #expect(log.rows.map(\.result) == ["mismatch", "noEntryPassed", "error", "kept"])
    }

    @Test func theLogStaysWithinItsRowsAndBytes() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        var log = RuntimeOutcomeLog(directory: dir, pid: 1)
        for i in 0..<100 {
            log.add(model: "m\(i)", deviceClass: String(repeating: "c", count: 200), entry: "e", result: "error",
                    detail: String(repeating: "d", count: 500), now: Date(timeIntervalSince1970: Double(i)))
        }
        #expect(log.rows.count == RuntimeOutcomeLog.maxRows)
        #expect(log.rows.allSatisfy { ($0.detail?.count ?? 0) <= 80 })
        log.save()
        let data = try Data(contentsOf: log.url)
        #expect(data.count < RuntimeOutcomeLog.maxBytes)
        let saved = try JSONDecoder().decode([RuntimeOutcomeLog.Row].self, from: data)
        #expect(!saved.isEmpty && saved.first?.model == "m99")
    }

    @Test func onlyTheNewestFilesAreKept() {
        defer { try? FileManager.default.removeItem(at: dir) }
        for pid in 1...12 {
            var log = RuntimeOutcomeLog(directory: dir, pid: Int32(pid))
            log.add(model: "voz", deviceClass: nil, entry: "ant-cpu", result: "passed")
            log.save()
        }
        #expect(RuntimeOutcomeLog.files(in: dir).count == RuntimeOutcomeLog.maxFiles)
    }
}
#endif
