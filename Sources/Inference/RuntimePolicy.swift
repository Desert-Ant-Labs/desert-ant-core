// Where a model's kernels run on this device: a policy compiled into the model's catalog entry, merged with an optional
// signed overlay from the license call (not fetched in this version).
//
// The policy lists, per device class, the runtimes to try in order, each one an explicit entry: a GPU backend first
// where our measurements put it, the Ant CPU kernels last. Selection walks that list: it skips what the blocklist
// names, opens the next entry, runs its self-test against the CPU kernels, and moves on to the next entry when the
// self-test fails. Nothing in selection waits on the network. A device the policy doesn't name, or one the blocklist
// does, gets the model's default entry: exactly the path the model took before selection existed.
//
// Rules for the overlay and the outcome log:
// 1. Nothing is sent before the privacy manifest and the docs declare it. This version sends nothing: outcomes are only
//    recorded on the device.
// 2. There is no runtime spot check in this version, so the outcome log records self-test results and fallbacks only,
//    with no mismatch counts.
// 3. An overlay can't lift a compiled blocklist entry.
// 4. An overlay is signed and bound to an SDK version, a model revision and an expiry; any other overlay is ignored.
//
// An overlay can turn an entry off, turn on an entry that is off but has committed gate evidence, and add blocklist
// entries. It never changes an entry's numerics or layout: it names entries by id and carries nothing else.
#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
import FoundationEssentials
#else
import Foundation
#endif

/// A runtime a policy entry can name: an id and its options. "ant-cpu", "vulkan", "cuda" and "metal" run today.
/// "coreml" carries a computeUnits option.
public struct RuntimeBackend: Codable, Sendable, Equatable, Hashable {
    public var id: String
    public var options: [String: String]

    public init(_ id: String, options: [String: String] = [:]) { self.id = id; self.options = options }

    public static let antCPU = RuntimeBackend("ant-cpu")
    public static let directML = RuntimeBackend("directml")
    public var isCPU: Bool { id == RuntimeBackend.antCPU.id }
    /// Whether the backend lists devices (Vulkan, CUDA, Metal), so its entries apply only to its own devices.
    public var listsDevices: Bool { id == "vulkan" || id == "cuda" || id == "metal" }
}

/// A device a backend can run on, as the backend reports it. Vulkan fills `device` (the PCI product id); CUDA fills
/// `computeCapability` instead. `driverVersion` is the backend's own number: Vulkan's driverVersion, CUDA's API level.
///
/// Device ids are scoped by vendor. For Apple GPUs (vendor 0x106B, backend "metal") `device` is the newest Apple GPU
/// family the device supports, as MTLGPUFamily's raw value: 1007 for Apple7 (M1, A14), 1008 for Apple8, 1009 for Apple9
/// (M3, M4, A17 Pro), 1010 for Apple10 (M5, A19), 1011 for Apple11 (M6), and on. A device class picks families through
/// `devices`, or a family and every later one through `minDevice`. `driverVersion` is the OS version as major times 100
/// plus minor (2602 for 26.2), and `uuid` holds the registry id, little endian.
public struct RuntimeDevice: Codable, Sendable, Equatable, Hashable {
    public var backend: String
    public var vendor: UInt32
    public var device: UInt32?
    public var computeCapability: [Int]?
    public var name: String
    public var driverName: String
    public var driverVersion: UInt32
    /// The driver's build, when the backend can read it (NVML on CUDA).
    public var driverBuild: String?
    /// 16 bytes, stable per GPU.
    public var uuid: [UInt8]
    /// The build of the library the backend loads apart from the SDK (libantcuda.so's akc_build_info), which a kept
    /// self-test result is keyed by; nil when the kernels ship inside the SDK, whose version keys the cache file.
    public var library: String?

    public init(backend: String, vendor: UInt32, device: UInt32? = nil, computeCapability: [Int]? = nil, name: String,
                driverName: String, driverVersion: UInt32, driverBuild: String? = nil, uuid: [UInt8], library: String? = nil) {
        self.backend = backend; self.vendor = vendor; self.device = device; self.computeCapability = computeCapability
        self.name = name; self.driverName = driverName; self.driverVersion = driverVersion; self.driverBuild = driverBuild
        self.uuid = uuid; self.library = library
    }

    /// Whether this is a MIG slice of an NVIDIA GPU, which CUDA names after its card ("NVIDIA A100-SXM4-40GB MIG 1g.5gb").
    public var isMIGSlice: Bool { vendor == 0x10de && name.split(separator: " ").contains("MIG") }

    /// The uuid as hex, for logs and the self-test cache key.
    public var uuidHex: String { uuid.map { ($0 < 16 ? "0" : "") + String($0, radix: 16) }.joined() }
}

public struct RuntimePolicy: Codable, Sendable, Equatable {
    /// A set of devices one entry list applies to. A device matches when its vendor does and every other field given
    /// does too.
    public struct DeviceClass: Codable, Sendable, Equatable {
        /// Stable: outcomes and overlays name classes by it.
        public var id: String
        public var vendor: UInt32
        public var devices: [UInt32]?
        /// The device id must be at least this: for a vendor whose ids rank its parts, as Apple's GPU families do, so a
        /// class covers every later part too.
        public var minDevice: UInt32?
        public var computeCapability: [Int]?
        /// The device's name must contain this, case ignored.
        public var nameContains: String?
        /// The device's name must be this, case ignored: for a part whose name is a prefix of others' (the L4's of the
        /// L40's).
        public var nameEquals: String?
        /// The device's name must be one of these, case ignored: a part sold under several exact names (the A100's).
        public var names: [String]?
        /// Whether a MIG slice of a matching GPU matches too. Off unless a gate measured slices: a slice has a fraction of
        /// the card's memory and units, so the whole card's layout and evidence don't describe it.
        public var migSlices: Bool?
        /// The driver's name must contain this, case ignored.
        public var driverContains: String?
        public var minDriverVersion: UInt32?
        /// The newest driver measured, so a driver released later counts as unknown and gets the default entry.
        public var maxDriverVersion: UInt32?

        public init(id: String, vendor: UInt32, devices: [UInt32]? = nil, computeCapability: [Int]? = nil, nameContains: String? = nil,
                    driverContains: String? = nil, minDriverVersion: UInt32? = nil, maxDriverVersion: UInt32? = nil,
                    nameEquals: String? = nil, minDevice: UInt32? = nil, names: [String]? = nil, migSlices: Bool? = nil) {
            self.id = id; self.vendor = vendor; self.devices = devices; self.computeCapability = computeCapability
            self.nameContains = nameContains; self.driverContains = driverContains; self.minDriverVersion = minDriverVersion
            self.maxDriverVersion = maxDriverVersion; self.nameEquals = nameEquals; self.minDevice = minDevice
            self.names = names; self.migSlices = migSlices
        }

        public func matches(_ d: RuntimeDevice) -> Bool {
            guard d.vendor == vendor else { return false }
            if let devices { guard let id = d.device, devices.contains(id) else { return false } }
            if let minDevice { guard let id = d.device, id >= minDevice else { return false } }
            if let computeCapability, d.computeCapability != computeCapability { return false }
            if let nameContains, !d.name.lowercased().contains(nameContains.lowercased()) { return false }
            if let nameEquals, d.name.lowercased() != nameEquals.lowercased() { return false }
            if let names, !names.contains(where: { $0.lowercased() == d.name.lowercased() }) { return false }
            if d.isMIGSlice, migSlices != true { return false }
            if let driverContains, !d.driverName.lowercased().contains(driverContains.lowercased()) { return false }
            if let minDriverVersion, d.driverVersion < minDriverVersion { return false }
            if let maxDriverVersion, d.driverVersion > maxDriverVersion { return false }
            return true
        }
    }

    /// Whether an entry runs. `offWithEvidence` is off, with gate evidence committed, so an overlay may turn it on.
    public enum State: String, Codable, Sendable { case on, off, offWithEvidence }

    /// "exact": the reference's results to the bit, which the self-test checks bit for bit. "approximate": within
    /// `tolerance` (the cosine of the projections), which only an entry with gate evidence may claim. The Vulkan
    /// entries are approximate: their kernels do the CPU kernels' arithmetic, and very short windows (0.56s or less)
    /// can differ in a few tokens (docs/notes/voz-gpu-gate/vulkan-rtx5090.md).
    public enum Numerics: String, Codable, Sendable {
        case exact, approximate

        /// A self-test's output against the reference's: nil when it passes, else what differs. Exact compares bits;
        /// approximate holds the cosine of the two to `tolerance`.
        public func mismatch(_ mine: [Float], _ reference: [Float], tolerance: Double) -> String? {
            guard mine.count == reference.count else { return "\(mine.count) values against the reference's \(reference.count)" }
            switch self {
            case .exact:
                let differ = zip(mine, reference).filter { $0.bitPattern != $1.bitPattern }.count
                return differ > 0 ? "\(differ) of \(mine.count) values differ" : nil
            case .approximate:
                let c = Self.cosine(mine, reference)
                return c >= tolerance ? nil : "cosine \(c) under \(tolerance)"
            }
        }

        /// A self-test's verdict on its output against the reference's: as `mismatch`, except that an approximate output
        /// under the floor by less than `margin(tolerance)` is .nearFloor, which keeps an entry whose last kept result
        /// is a pass (RuntimeSelector.walk), so a recheck near the floor doesn't flip the choice.
        public func check(_ mine: [Float], _ reference: [Float], tolerance: Double) -> RuntimeCheck {
            guard let m = mismatch(mine, reference, tolerance: tolerance) else { return .passed }
            if self == .approximate, mine.count == reference.count, Self.cosine(mine, reference) >= tolerance - Self.margin(tolerance) {
                return .nearFloor(m)
            }
            return .mismatch(m)
        }

        /// The hysteresis under an approximate floor: a tenth of its distance from 1 (0.002 under 0.98, 0.0003 under
        /// 0.9967), so it scales with how much room the gate gave the entry and stays far from garbage output.
        public static func margin(_ tolerance: Double) -> Double { max(0, 1 - tolerance) / 10 }

        /// The cosine of two outputs, as an approximate entry's self-test measures it.
        public static func cosine(_ a: [Float], _ b: [Float]) -> Double {
            var dot = 0.0, aa = 0.0, bb = 0.0
            for (x, y) in zip(a, b) { dot += Double(x) * Double(y); aa += Double(x) * Double(x); bb += Double(y) * Double(y) }
            return dot / max(1e-30, (aa * bb).squareRoot())
        }
    }

    /// How an entry spreads a model's windows: our measured, fixed layout for that device class.
    public struct Layout: Codable, Sendable, Equatable {
        /// Windows per GPU batch.
        public var batch: Int?
        /// Engine slots that feed the GPU.
        public var gpuSlots: Int?
        /// CPU encoders beside the GPU; 0 runs every window on the GPU.
        public var cpuSlots: Int?
        /// With CPU slots, every cpuEvery-th window goes to a CPU encoder: a fixed split.
        public var cpuEvery: Int?
        /// Batches in flight at once on the device.
        public var streams: Int?
        /// The product kernel's variant, when not the device's default.
        public var product: String?
        /// Whether the SiLU runs in the up product's epilogue.
        public var fuse: Bool?
        /// How the host waits for each batch: true polls the fence for the whole wait.
        public var spin: Bool?
        /// "cpu" or "gpu": where the greedy decode runs.
        public var decode: String?
        /// Whether the decode runs beside the encoders.
        public var decodeBeside: Bool?

        public init(batch: Int? = nil, gpuSlots: Int? = nil, cpuSlots: Int? = nil, cpuEvery: Int? = nil, streams: Int? = nil,
                    product: String? = nil, fuse: Bool? = nil, spin: Bool? = nil, decode: String? = nil, decodeBeside: Bool? = nil) {
            self.batch = batch; self.gpuSlots = gpuSlots; self.cpuSlots = cpuSlots; self.cpuEvery = cpuEvery; self.streams = streams
            self.product = product; self.fuse = fuse; self.spin = spin; self.decode = decode; self.decodeBeside = decodeBeside
        }
    }

    /// One runtime to try.
    public struct Entry: Codable, Sendable, Equatable {
        /// Stable: outcomes, the self-test cache and overlays name entries by it.
        public var id: String
        public var backend: RuntimeBackend
        public var numerics: Numerics
        /// The cosine floor of an approximate entry.
        public var tolerance: Double?
        public var layout: Layout
        public var state: State
        /// The gate's results file, required for an approximate entry to run.
        public var evidence: String?

        public init(id: String, backend: RuntimeBackend, numerics: Numerics = .exact, tolerance: Double? = nil, layout: Layout = Layout(),
                    state: State = .on, evidence: String? = nil) {
            self.id = id; self.backend = backend; self.numerics = numerics; self.tolerance = tolerance; self.layout = layout
            self.state = state; self.evidence = evidence
        }

        /// The ids entries were known by before a rename, each with the id it decodes as, so a policy, an overlay, a kept
        /// self-test result or an outcome row written under the old name reads as the new one. cuda.q, the CUDA
        /// backend's lin=q numerics (int8 products, an fp16 residual), was called cuda.exact, which no CUDA path is.
        public static let renamed: [String: String] = ["cuda.exact": "cuda.q"]

        /// `id` under its current name.
        public static func currentID(_ id: String) -> String { renamed[id] ?? id }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            self.init(id: Self.currentID(try c.decode(String.self, forKey: .id)),
                      backend: try c.decode(RuntimeBackend.self, forKey: .backend),
                      numerics: try c.decode(Numerics.self, forKey: .numerics),
                      tolerance: try c.decodeIfPresent(Double.self, forKey: .tolerance),
                      layout: try c.decode(Layout.self, forKey: .layout),
                      state: try c.decode(State.self, forKey: .state),
                      evidence: try c.decodeIfPresent(String.self, forKey: .evidence))
        }

        public static let antCPU = Entry(id: "ant-cpu", backend: .antCPU)
        /// ONNX Runtime on DirectML, a model's own float export: never self-tested against the CPU kernels, so only a
        /// default entry. The SDK ships no ONNX Runtime, and no model's policy names this entry.
        public static let directML = Entry(id: "directml", backend: .directML, numerics: .approximate)
    }

    /// The entries one device class tries, in order.
    public struct Preference: Codable, Sendable, Equatable {
        public var deviceClass: DeviceClass
        public var entries: [Entry]
        public init(deviceClass: DeviceClass, entries: [Entry]) { self.deviceClass = deviceClass; self.entries = entries }
    }

    /// A device and driver range known to fail: selection never opens it, whatever the entries or an overlay say.
    public struct Block: Codable, Sendable, Equatable {
        public var id: String
        public var deviceClass: DeviceClass
        /// The highest driver version known bad; nil blocks every version.
        public var maxDriverVersion: UInt32?
        public var reason: String

        public init(id: String, deviceClass: DeviceClass, maxDriverVersion: UInt32? = nil, reason: String) {
            self.id = id; self.deviceClass = deviceClass; self.maxDriverVersion = maxDriverVersion; self.reason = reason
        }

        public func matches(_ d: RuntimeDevice) -> Bool {
            deviceClass.matches(d) && (maxDriverVersion.map { d.driverVersion <= $0 } ?? true)
        }
    }

    /// The device classes, fastest first: where a machine has GPUs of several classes, selection prefers the one whose
    /// class comes first (RuntimeSelect.devices), so the list's order is the measured speed order, not a match order.
    /// Classes never overlap, so the order changes no device's plan.
    public var preferences: [Preference]
    public var blocklist: [Block]
    /// What the CPU kernels' gate covered, for the record.
    public var gate: String?
    /// The model's path before selection existed: what an unknown, unmatched or blocked device gets, and what selection
    /// keeps when its own machinery fails. Every plan holds it. Nil means the Ant CPU kernels. No overlay can turn it off.
    public var fallback: Entry?

    public init(preferences: [Preference] = [], blocklist: [Block] = [], gate: String? = nil, fallback: Entry? = nil) {
        self.preferences = preferences; self.blocklist = blocklist; self.gate = gate; self.fallback = fallback
    }

    /// A policy's JSON may leave out the blocklist: none.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(preferences: try c.decode([Preference].self, forKey: .preferences),
                  blocklist: try c.decodeIfPresent([Block].self, forKey: .blocklist) ?? [],
                  gate: try c.decodeIfPresent(String.self, forKey: .gate),
                  fallback: try c.decodeIfPresent(Entry.self, forKey: .fallback))
    }

    public var defaultEntry: Entry { fallback ?? .antCPU }

    /// This policy with `entry` as its default, in place of the old default wherever a class lists it too: for a
    /// platform whose default runtime differs, or for a runtime that runs after the default was passed over.
    public func defaulting(to entry: Entry) -> RuntimePolicy {
        var out = self
        let old = defaultEntry.id
        for i in out.preferences.indices { out.preferences[i].entries = out.preferences[i].entries.map { $0.id == old ? entry : $0 } }
        out.fallback = entry
        return out
    }

    /// A policy that runs only the default entry: an app's choice to keep a model off every GPU.
    public static let defaultOnly = RuntimePolicy()

    /// Whether no device can get anything but the default entry, so selection has no reason to list devices.
    public var runsOnlyDefault: Bool {
        !preferences.contains { p in
            p.entries.contains { e in
                e.id != defaultEntry.id && !e.backend.isCPU && e.state == .on && (e.numerics == .exact || e.evidence != nil)
            }
        }
    }

    /// The vendors whose devices could get an entry beyond the default on `backend`. Selection lists that backend's
    /// devices only where one of their drivers is installed, so a machine nothing can run on never loads it.
    public func runnableVendors(backend: String) -> Set<UInt32> {
        Set(preferences.filter { p in
            p.entries.contains { e in
                e.id != defaultEntry.id && e.backend.id == backend && e.state == .on && (e.numerics == .exact || e.evidence != nil)
            }
        }.map(\.deviceClass.vendor))
    }

    /// What a device gets: its class's entries that may run, in the class's order, with the default entry appended when
    /// the class doesn't list it; only the default entry for a device no class names or the blocklist does.
    public struct Plan: Sendable, Equatable {
        public var deviceClass: String?
        public var entries: [Entry]
        public var blocked: Block?
    }

    /// Where `d`'s class sits in the speed order (`preferences`), nil for a device no class names.
    public func rank(of d: RuntimeDevice) -> Int? { preferences.firstIndex { $0.deviceClass.matches(d) } }

    public func plan(for d: RuntimeDevice) -> Plan {
        let last = defaultEntry
        if let block = blocklist.first(where: { $0.matches(d) }) { return Plan(deviceClass: block.deviceClass.id, entries: [last], blocked: block) }
        guard let p = preferences.first(where: { $0.deviceClass.matches(d) }) else { return Plan(deviceClass: nil, entries: [last], blocked: nil) }
        var entries = p.entries.filter { e in
            if e.id == last.id || e.backend.isCPU { return true }
            if e.backend.listsDevices && e.backend.id != d.backend { return false }
            return e.state == .on && (e.numerics == .exact || e.evidence != nil)
        }
        if !entries.contains(where: { $0.id == last.id }) { entries.append(last) }
        return Plan(deviceClass: p.deviceClass.id, entries: entries, blocked: nil)
    }

    /// This policy with `overlay` applied, when the overlay is bound to this SDK version and model revision and has not
    /// expired; unchanged otherwise. The overlay names entries by id: it turns entries off, turns on entries that are off
    /// with evidence, and adds blocklist entries. Compiled blocklist entries stay.
    public func merged(with overlay: RuntimeOverlay?, sdkVersion: String, revision: String, now: Date = Date()) -> RuntimePolicy {
        guard let o = overlay, o.sdkVersion == sdkVersion, o.revision == revision, now < o.expires else { return self }
        var out = self
        for i in out.preferences.indices {
            for j in out.preferences[i].entries.indices {
                let e = out.preferences[i].entries[j]
                if e.backend.isCPU || e.id == defaultEntry.id { continue }
                if o.disable.contains(e.id) { out.preferences[i].entries[j].state = .off }
                else if o.enable.contains(e.id), e.state == .offWithEvidence, e.evidence != nil { out.preferences[i].entries[j].state = .on }
            }
        }
        out.blocklist += o.block.filter { b in !blocklist.contains { $0.id == b.id } }
        return out
    }

    /// This policy narrowed by `other`, for a policy a process's environment names in a release build: an entry stays
    /// on only where `other` lists it on under the same class id, and `other`'s blocklist entries are added. Nothing
    /// turns on, no class, entry or layout is added, and the compiled blocklist and default entry stay.
    public func restricted(by other: RuntimePolicy) -> RuntimePolicy {
        var out = self
        for i in out.preferences.indices {
            let theirs = other.preferences.first { $0.deviceClass.id == out.preferences[i].deviceClass.id }
            for j in out.preferences[i].entries.indices {
                let e = out.preferences[i].entries[j]
                if e.backend.isCPU || e.id == defaultEntry.id { continue }
                if theirs?.entries.first(where: { $0.id == e.id })?.state != .on { out.preferences[i].entries[j].state = .off }
            }
        }
        out.blocklist += other.blocklist.filter { b in !blocklist.contains { $0.id == b.id } }
        return out
    }
}

/// A signed change to a RuntimePolicy, bound to one SDK version and model revision until `expires`.
public struct RuntimeOverlay: Codable, Sendable, Equatable {
    public var sdkVersion: String
    public var revision: String
    public var expires: Date
    /// Entry ids to turn off.
    public var disable: [String]
    /// Entry ids to turn on; only entries that are off with evidence turn on.
    public var enable: [String]
    /// Blocklist entries to add.
    public var block: [RuntimePolicy.Block]

    public init(sdkVersion: String, revision: String, expires: Date, disable: [String] = [], enable: [String] = [],
                block: [RuntimePolicy.Block] = []) {
        self.sdkVersion = sdkVersion; self.revision = revision; self.expires = expires
        self.disable = disable; self.enable = enable; self.block = block
    }

    /// Entry ids under their current names (RuntimePolicy.Entry.renamed).
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(sdkVersion: try c.decode(String.self, forKey: .sdkVersion), revision: try c.decode(String.self, forKey: .revision),
                  expires: try c.decode(Date.self, forKey: .expires),
                  disable: try c.decode([String].self, forKey: .disable).map(RuntimePolicy.Entry.currentID),
                  enable: try c.decode([String].self, forKey: .enable).map(RuntimePolicy.Entry.currentID),
                  block: try c.decode([RuntimePolicy.Block].self, forKey: .block))
    }

    /// The overlay in `payload`, when `signature` verifies over those exact bytes; nil otherwise.
    public static func verified(payload: [UInt8], signature: [UInt8], verify: ([UInt8], [UInt8]) -> Bool) -> RuntimeOverlay? {
        guard verify(signature, payload) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .secondsSince1970
        return try? decoder.decode(RuntimeOverlay.self, from: Data(payload))
    }
}
