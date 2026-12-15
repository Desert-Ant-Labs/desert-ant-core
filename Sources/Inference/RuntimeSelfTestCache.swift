// Self-test results kept between launches, so a passing entry opens without its test and a failing one isn't opened,
// until the device's driver, the SDK, a backend library loaded apart from it, or the model changes, and in any case every 20 loads.
//
// One JSON file for every model: {"format":2,"sdk":"<sdkVersion>","entries":{"<key>":{"passed":bool,"loads":int}}}.
// A key names the device, driver and backend library, the model and revision, the entry, and the graphs the self-test checked with a
// fingerprint of each one's files, so two variants of a model, or a model directory an app filled itself, never share
// a result. A file in any other format or from another SDK, or one that doesn't parse, is discarded. Only a pass or a
// mismatch is kept: a test that failed to run says nothing about the entry. A save reads the file again and writes back
// only the keys this load touched, under a lock the process holds while it does, so concurrent loads in one process
// keep each other's results. Two processes saving at the same moment leave one file whole (atomic replace) and the
// other's results lost, which only costs a rerun.


// Not on wasm: it never selects a runtime, and has no Dispatch, threads or atomic file writes.
#if !os(WASI)
#if os(Android) || os(WASI)
#if os(Android)
import Android
#else
import WASILibc
#endif
import FoundationEssentials
#else
import Foundation
#endif
import Dispatch
import ModelStore

public struct RuntimeSelfTestCache: Sendable {
    /// 2: keys name the graphs checked.
    public static let format = 2
    /// Loads a result serves before the test runs again.
    public static let recheckEvery = 20

    public struct Record: Codable, Sendable, Equatable {
        public var passed: Bool
        /// Loads served from this result since the test ran.
        public var loads: Int
        /// The self-test ran past its deadline: kept like a mismatch, so later launches don't open the entry and wait out
        /// the deadline again, but logged as a hang, never as wrong output.
        public var hung: Bool?
        /// Times the entry failed at run time after passing (failedAtRunTime): the first has the next load test it
        /// again; from the second on the entry is passed over until its recheck.
        public var runFailures: Int?
    }

    struct File: Codable {
        var format: Int
        var sdk: String
        var entries: [String: Record]
    }

    public let url: URL
    public let sdk: String
    public private(set) var entries: [String: Record] = [:]
    /// The keys this load read or wrote: the only ones a save writes back.
    private(set) var touched: Set<String> = []

    /// The cache at `url`, empty when the file is missing, unreadable, in another format or from another SDK.
    public init(url: URL, sdk: String) {
        self.url = url; self.sdk = sdk
        entries = Self.read(url, sdk: sdk)
    }

    static func read(_ url: URL, sdk: String) -> [String: Record] {
        guard let data = try? Data(contentsOf: url), let f = try? JSONDecoder().decode(File.self, from: data),
              f.format == format, f.sdk == sdk else { return [:] }
        // A count outside 0...recheckEvery was never written by a load: a corrupted or hand-edited record, which would
        // serve its result past the recheck (or, for a pass, open a GPU no self-test checked). It runs the test again.
        let kept = f.entries.filter { (0...recheckEvery).contains($0.value.loads) }
        // A result kept under an entry's old name is the renamed entry's (RuntimePolicy.Entry.renamed), unless one is
        // kept under the new name too, which is the later.
        var out = kept.filter { currentKey($0.key) == $0.key }
        for (key, record) in kept where out[currentKey(key)] == nil { out[currentKey(key)] = record }
        return out
    }

    /// `key` with its entry, the ninth field, under the entry's current name.
    static func currentKey(_ key: String) -> String {
        var fields = key.split(separator: "|", omittingEmptySubsequences: false).map(String.init)
        guard fields.count >= 10 else { return key }
        fields[8] = RuntimePolicy.Entry.currentID(fields[8])
        return fields.joined(separator: "|")
    }

    /// The key for `model`'s `entry` on `device` at `revision`, checking `graphs` (Graph.key): what a result depends on.
    /// A backend library loaded apart from the SDK adds its build as an eleventh field, so a new libantcuda.so tests
    /// again; a device without one keeps the ten-field key.
    public static func key(device: RuntimeDevice, model: String, revision: String, entry: String, graphs: String) -> String {
        // Vendor and device id too: a Vulkan 1.0 device reports no uuid.
        [model, device.backend, String(device.vendor, radix: 16), device.device.map { String($0, radix: 16) } ?? "", device.uuidHex,
         String(device.driverVersion), device.driverBuild ?? "", revision, entry, graphs].joined(separator: "|")
            + (device.library.map { "|" + String($0.map { $0 == "|" ? "/" : $0 }) } ?? "")
    }

    /// A graph a self-test checks: its file relative to the model's directory, the function of a multifunction package,
    /// and where it is now.
    public struct Graph: Sendable, Hashable {
        public var file: String
        public var function: String?
        public var url: URL

        public init(file: String, function: String? = nil, url: URL) { self.file = file; self.function = function; self.url = url }

        /// Each graph once, as "file#function@fingerprint", sorted and comma-separated: the key's graph set.
        public static func key(_ graphs: [Graph]) -> String {
            var seen = Set<String>()
            return graphs.compactMap { g -> String? in
                let name = g.file + (g.function.map { "#" + $0 } ?? "")
                guard seen.insert(name).inserted else { return nil }
                return name + "@" + RuntimeSelfTestCache.fingerprint(of: g.url)
            }.sorted().joined(separator: ",")
        }
    }

    /// What identifies the model files at `url`. A file the model store downloaded or recorded is named by the sha256
    /// its manifest holds (storedSHA256): a retrained model of the same shape shares its size and often its first and
    /// last bytes, never its sha. For a single such file, "sha256:<hex>".
    ///
    /// Any other file, one loaded by path, falls back to its size and a hash of its first and last `sampleBytes`. Two
    /// reads of at most 256KB a file keep it cheap enough for every load; a change confined to the middle of such a file
    /// larger than 512KB goes unseen until the next recheck. A directory is FNV-1a, in hex, over every file but hidden
    /// ones, by relative path and that identity, in path order; a single file loaded by path, over its name, size and
    /// hash. "none" when nothing is there.
    public static func fingerprint(of url: URL) -> String {
        let root = url.standardizedFileURL.resolvingSymlinksInPath()
        let fm = FileManager.default
        func attributes(_ path: String) -> [FileAttributeKey: Any]? {
            try? fm.attributesOfItem(atPath: URL(fileURLWithPath: path).resolvingSymlinksInPath().path)
        }
        // Int, UInt64 or Int64 by platform; no NSNumber, which FoundationEssentials doesn't have.
        func size(_ a: [FileAttributeKey: Any]) -> Int {
            let v = a[.size]
            return v as? Int ?? (v as? UInt64).map(Int.init) ?? (v as? Int64).map(Int.init) ?? 0
        }
        guard let top = attributes(root.path) else { return "none" }
        guard top[.type] as? FileAttributeType == .typeDirectory else {
            if let sha = storedSHA256(root.path, size: size(top)) { return "sha256:" + sha }
            return hex("\(root.lastPathComponent)=\(size(top))#\(sample(root.path, size: size(top)))")
        }
        var files: [String] = []
        for p in (try? fm.subpathsOfDirectory(atPath: root.path)) ?? [] {
            if p.split(whereSeparator: { $0 == "/" || $0 == "\\" }).contains(where: { $0.hasPrefix(".") }) { continue }
            guard let a = attributes(root.appendingPathComponent(p).path), a[.type] as? FileAttributeType != .typeDirectory else { continue }
            let path = root.appendingPathComponent(p).path
            files.append("\(p)=" + (storedSHA256(path, size: size(a)).map { "sha256:" + $0 } ?? "\(size(a))#\(sample(path, size: size(a)))"))
        }
        guard !files.isEmpty else { return "none" }
        return hex(files.sorted().joined(separator: "\n"))
    }

    /// The sha256 the model store recorded for the file at `path`, from the manifest of the store location holding it
    /// (StoredFiles), which the store writes after the files it lists, each checked against that sha as it landed. Only
    /// while the file has the recorded size and is no newer than the manifest: a file replaced since, or one the store
    /// doesn't manage, has none.
    static func storedSHA256(_ path: String, size: Int) -> String? {
        let fm = FileManager.default
        guard let changed = (try? fm.attributesOfItem(atPath: path))?[.modificationDate] as? Date else { return nil }
        let file = URL(fileURLWithPath: path)
        var dir = file.deletingLastPathComponent(), relative = [file.lastPathComponent]
        // A store location is the model's root; its files sit a few folders down at most.
        for _ in 0..<8 {
            let manifest = dir.appendingPathComponent(StoredFiles.metadataDirectory).appendingPathComponent(StoredFiles.manifestName)
            if let a = try? fm.attributesOfItem(atPath: manifest.path) {
                guard let written = a[.modificationDate] as? Date, changed <= written,
                      let data = try? Data(contentsOf: manifest) else { return nil }
                return StoredFiles.recordedSHA256(manifest: Array(data), file: relative.reversed().joined(separator: "/"),
                                                  size: Int64(size))
            }
            let parent = dir.deletingLastPathComponent()
            if parent.path == dir.path { return nil }
            relative.append(dir.lastPathComponent); dir = parent
        }
        return nil
    }

    /// The bytes of each file's head and tail that its fingerprint hashes.
    static let sampleBytes = 256 * 1024

    /// FNV-1a, in hex, of the file's first and last sampleBytes (all of it when smaller); "unread" when it can't be read.
    static func sample(_ path: String, size: Int) -> String {
        var h: UInt64 = 0xcbf29ce484222325
        func add(_ d: Data) { for b in d { h = (h ^ UInt64(b)) &* 0x100000001b3 } }
        let n = sampleBytes
        #if os(Android)
        guard let f = fopen(path, "rb") else { return "unread" }
        defer { fclose(f) }
        func read(at offset: Int, count: Int) -> Data? {
            guard fseeko(f, off_t(offset), SEEK_SET) == 0 else { return nil }
            var buf = [UInt8](repeating: 0, count: count)
            let got = fread(&buf, 1, count, f)
            return got == count ? Data(buf) : nil
        }
        #else
        guard let f = FileHandle(forReadingAtPath: path) else { return "unread" }
        defer { try? f.close() }
        func read(at offset: Int, count: Int) -> Data? {
            guard (try? f.seek(toOffset: UInt64(offset))) != nil, let d = try? f.read(upToCount: count), d.count == count else { return nil }
            return d
        }
        #endif
        guard let head = read(at: 0, count: min(size, n)) else { return "unread" }
        add(head)
        if size > n {
            guard let tail = read(at: max(n, size - n), count: size - max(n, size - n)) else { return "unread" }
            add(tail)
        }
        return String(h, radix: 16)
    }

    static func hex(_ s: String) -> String {
        var h: UInt64 = 0xcbf29ce484222325
        for b in s.utf8 { h = (h ^ UInt64(b)) &* 0x100000001b3 }
        return String(h, radix: 16)
    }

    /// The kept result for `key`, counting this load; nil when the test must run (none kept, or recheckEvery loads served).
    public mutating func result(_ key: String) -> Bool? {
        guard var r = entries[key], r.loads >= 0, r.loads < Self.recheckEvery else { return nil }
        r.loads += 1
        entries[key] = r
        touched.insert(key)
        return r.passed
    }

    public mutating func record(_ key: String, passed: Bool) { record(key, passed ? .passed : .mismatch) }

    /// The kept result for `key` as RuntimeKept, counting this load; nil when the test must run.
    public mutating func kept(_ key: String) -> RuntimeKept? {
        guard let passed = result(key) else { return nil }
        guard !passed else { return .passed }
        if entries[key]?.hung == true { return .hung }
        return (entries[key]?.runFailures ?? 0) >= 2 ? .failedAtRunTime : .mismatch
    }

    /// Whether the last result kept for `key` is a pass, served or due for its recheck: a recheck that lands just under
    /// an approximate entry's floor keeps such a pass (RuntimeCheck.nearFloor).
    public func lastPassed(_ key: String) -> Bool { entries[key]?.passed == true }

    public mutating func record(_ key: String, _ kept: RuntimeKept) {
        // A pass after a run-time failure keeps the count, so a GPU that passes its test and keeps failing at run time
        // stays passed over; a mismatch or a hang is evidence enough on its own.
        let runFailures = kept == .passed || kept == .failedAtRunTime ? entries[key]?.runFailures : nil
        entries[key] = Record(passed: kept == .passed, loads: 0, hung: kept == .hung ? true : nil, runFailures: runFailures)
        touched.insert(key)
    }

    /// The entry under `key` passed selection and then failed at run time (a lost device, a stall, an error the self-test
    /// didn't see): the kept pass no longer serves. The first time, the next load runs the self-test again; from the
    /// second, the entry is passed over without opening it until its recheck, recheckEvery loads on.
    public mutating func failedAtRunTime(_ key: String) {
        let n = (entries[key]?.runFailures ?? 0) + 1
        entries[key] = n >= 2 ? Record(passed: false, loads: 0, hung: nil, runFailures: n)
                              : Record(passed: true, loads: Self.recheckEvery, hung: nil, runFailures: n)
        touched.insert(key)
    }

    /// Writes this load's keys into the file as it is now; a failure leaves the next launch to test again.
    public func save() {
        guard !touched.isEmpty else { return }
        Self.lock.wait(); defer { Self.lock.signal() }
        var merged = Self.read(url, sdk: sdk)
        for k in touched { merged[k] = entries[k] }
        guard let data = try? JSONEncoder().encode(File(format: Self.format, sdk: sdk, entries: merged)) else { return }
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? data.write(to: url, options: .atomic)
    }

    private static let lock = DispatchSemaphore(value: 1)
}
#endif
