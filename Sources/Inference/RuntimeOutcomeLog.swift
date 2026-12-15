// What selection did, kept on the device: self-test results and fallbacks, counted, with no content and no mismatch
// counts from running output. Nothing reads it off the device in this version.
//
// Each model load adds a "loaded" row, whichever runtime it lands on, with the CPU quota the process runs under and
// the periods its cgroup was throttled during the load and the first runs (RuntimeLoad).
//
// Each process writes its own file, outcomes-<pid>.json in the selection directory, so processes never contend: at
// most 32 rows, each row an outcome with a count and the last time it happened, the file under 8KB. Only the 8 newest
// files are kept. Every load in the process adds to its file (update), so a process that loads several models keeps
// each one's rows.

// Not on wasm: it never selects a runtime, and has no Dispatch, threads or atomic file writes.
#if !os(WASI)
#if os(Android) || os(WASI)
import FoundationEssentials
#else
import Foundation
#endif
import Dispatch

public struct RuntimeOutcomeLog: Sendable {
    public static let maxRows = 32
    public static let maxBytes = 8 * 1024
    public static let maxFiles = 8
    static let maxDetail = 80

    public struct Row: Codable, Sendable, Equatable {
        public var model: String
        public var deviceClass: String?
        public var entry: String
        /// passed, mismatch, error, kept (the default kept after its test failed to run), blocked, noEntryPassed, loaded,
        /// failed (an entry that passed selection failed at run time), fellThrough (a load moved past every GPU entry to
        /// the default's runtime).
        public var result: String
        public var detail: String?
        public var count: Int
        /// Seconds since 1970.
        public var last: Int
        /// On loaded rows: the cgroup CPU quota at the last load, in CPUs; nil without one or where none reads.
        public var cpuQuota: Double?
        /// On loaded rows: the periods throttled during the counted loads and their first runs, summed; nil where no
        /// cpu.stat reads.
        public var throttledPeriods: UInt64?

        public init(model: String, deviceClass: String?, entry: String, result: String, detail: String? = nil, count: Int,
                    last: Int, cpuQuota: Double? = nil, throttledPeriods: UInt64? = nil) {
            self.model = model; self.deviceClass = deviceClass; self.entry = entry; self.result = result; self.detail = detail
            self.count = count; self.last = last; self.cpuQuota = cpuQuota; self.throttledPeriods = throttledPeriods
        }

        /// The entry under its current name (RuntimePolicy.Entry.renamed).
        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            self.init(model: try c.decode(String.self, forKey: .model), deviceClass: try c.decodeIfPresent(String.self, forKey: .deviceClass),
                      entry: RuntimePolicy.Entry.currentID(try c.decode(String.self, forKey: .entry)),
                      result: try c.decode(String.self, forKey: .result), detail: try c.decodeIfPresent(String.self, forKey: .detail),
                      count: try c.decode(Int.self, forKey: .count), last: try c.decode(Int.self, forKey: .last),
                      cpuQuota: try c.decodeIfPresent(Double.self, forKey: .cpuQuota),
                      throttledPeriods: try c.decodeIfPresent(UInt64.self, forKey: .throttledPeriods))
        }
    }

    public let url: URL
    public private(set) var rows: [Row] = []

    public init(directory: URL, pid: Int32 = ProcessInfo.processInfo.processIdentifier) {
        url = directory.appendingPathComponent("outcomes-\(pid).json")
    }

    public mutating func add(model: String, deviceClass: String?, entry: String, result: String, detail: String? = nil,
                             now: Date = Date()) {
        _ = row(model: model, deviceClass: deviceClass, entry: entry, result: result, detail: detail, now: now)
    }

    /// A model load's row: the quota now, and the periods throttled during the load added to the row's sum.
    public mutating func addLoad(model: String, deviceClass: String?, entry: String, cpuQuota: Double?,
                                 throttledPeriods: UInt64?, now: Date = Date()) {
        guard let i = row(model: model, deviceClass: deviceClass, entry: entry, result: "loaded", detail: nil, now: now) else { return }
        rows[i].cpuQuota = cpuQuota
        rows[i].throttledPeriods = Self.sum(rows[i].throttledPeriods, throttledPeriods)
    }

    /// Periods throttled in a load's first runs, added to its row.
    public mutating func addThrottled(model: String, deviceClass: String?, entry: String, periods: UInt64?) {
        guard let p = periods, let i = rows.firstIndex(where: { $0.model == model && $0.deviceClass == deviceClass && $0.entry == entry
                                                               && $0.result == "loaded" }) else { return }
        rows[i].throttledPeriods = Self.sum(rows[i].throttledPeriods, p)
    }

    static func sum(_ a: UInt64?, _ b: UInt64?) -> UInt64? {
        guard let b else { return a }
        let (r, overflow) = (a ?? 0).addingReportingOverflow(b)
        return overflow ? .max : r
    }

    /// Counts the outcome, adding its row when new; the row's index, nil when trimming to maxRows dropped it.
    private mutating func row(model: String, deviceClass: String?, entry: String, result: String, detail: String?,
                              now: Date) -> Int? {
        let detail = detail.map { String($0.prefix(Self.maxDetail)) }
        let t = Int(now.timeIntervalSince1970)
        func matches(_ r: Row) -> Bool { r.model == model && r.deviceClass == deviceClass && r.entry == entry && r.result == result }
        if let i = rows.firstIndex(where: matches) {
            rows[i].count += 1; rows[i].last = t; rows[i].detail = detail
        } else {
            rows.append(Row(model: model, deviceClass: deviceClass, entry: entry, result: result, detail: detail, count: 1, last: t))
        }
        if rows.count > Self.maxRows { rows.sort { $0.last > $1.last }; rows.removeLast(rows.count - Self.maxRows) }
        return rows.firstIndex(where: matches)
    }

    /// The rows for one selection: every attempt, then how it ended when it didn't select an entry that passed.
    public mutating func add<O>(model: String, deviceClass: String?, _ s: RuntimeSelection<O>, now: Date = Date()) {
        for a in s.attempts {
            switch a.result {
            case .passed: add(model: model, deviceClass: deviceClass, entry: a.entry, result: "passed", now: now)
            case .mismatch(let d): add(model: model, deviceClass: deviceClass, entry: a.entry, result: "mismatch", detail: d, now: now)
            case .error(let d): add(model: model, deviceClass: deviceClass, entry: a.entry, result: "error", detail: d, now: now)
            }
        }
        switch s {
        case .keptDefault(let e, _, _): add(model: model, deviceClass: deviceClass, entry: e.id, result: "kept", now: now)
        case .noEntryPassed: add(model: model, deviceClass: deviceClass, entry: "", result: "noEntryPassed", now: now)
        case .selected, .unavailable: break
        }
    }

    /// Writes this process's file under maxBytes, dropping the oldest rows to fit, and removes all but the newest
    /// maxFiles files. A failure is ignored.
    public func save() {
        let enc = JSONEncoder()
        var keep = rows.sorted { $0.last > $1.last }
        var data = (try? enc.encode(keep)) ?? Data()
        while data.count >= Self.maxBytes, !keep.isEmpty { keep.removeLast(); data = (try? enc.encode(keep)) ?? Data() }
        let dir = url.deletingLastPathComponent()
        let fm = FileManager.default
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        try? data.write(to: url, options: .atomic)
        let files = Self.files(in: dir)
        for f in files.dropFirst(Self.maxFiles) { try? fm.removeItem(at: f) }
    }

    /// This process's log for `directory` as its file holds it; empty when the file is missing or unreadable.
    public static func reading(directory: URL, pid: Int32 = ProcessInfo.processInfo.processIdentifier) -> RuntimeOutcomeLog {
        var log = RuntimeOutcomeLog(directory: directory, pid: pid)
        if let data = try? Data(contentsOf: log.url), let rows = try? JSONDecoder().decode([Row].self, from: data) {
            log.rows = Array(rows.sorted { $0.last > $1.last }.prefix(maxRows))
        }
        return log
    }

    /// Reads this process's file, applies `body` and saves it, under a lock a process holds while it does, so each
    /// load adds to the file instead of replacing it. Rows another writer saved in between are kept too.
    public static func update(directory: URL, pid: Int32 = ProcessInfo.processInfo.processIdentifier,
                              _ body: (inout RuntimeOutcomeLog) -> Void) {
        lock.wait(); defer { lock.signal() }
        var log = reading(directory: directory, pid: pid)
        body(&log)
        log.save()
    }

    private static let lock = DispatchSemaphore(value: 1)

    /// The outcome files in `directory`, newest first.
    public static func files(in directory: URL) -> [URL] {
        let fm = FileManager.default
        let names = (try? fm.contentsOfDirectory(atPath: directory.path)) ?? []
        let urls = names.filter { $0.hasPrefix("outcomes-") && $0.hasSuffix(".json") }.map { directory.appendingPathComponent($0) }
        func mtime(_ u: URL) -> Date { ((try? fm.attributesOfItem(atPath: u.path))?[.modificationDate] as? Date) ?? .distantPast }
        return urls.sorted { mtime($0) > mtime($1) }
    }
}
#endif
