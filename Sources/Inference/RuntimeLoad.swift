// One model load in the outcome log, whichever runtime it lands on, CPU or GPU: the cgroup CPU quota the process runs
// under, and the periods its cgroup was throttled during the load and the model's first runs. A load that stalls
// under a container's quota then reads as throttling, not as a slow device. Both fields stay empty where no cgroup
// reads: Apple platforms, Windows, and any read error.


// Not on wasm: it never selects a runtime, and has no Dispatch, threads or atomic file writes.
#if !os(WASI)
#if os(Android) || os(WASI)
import FoundationEssentials
#else
import Foundation
#endif
import Dispatch
#if canImport(AntKernels) && (os(Linux) || os(Android))
import AntKernels
#endif

/// Where a load reads the quota and the throttled periods; tests point it at a fake cgroup tree.
public struct RuntimeHost: Sendable {
    public var quota: @Sendable () -> Double?
    public var throttledPeriods: @Sendable () -> UInt64?

    public init(quota: @escaping @Sendable () -> Double?, throttledPeriods: @escaping @Sendable () -> UInt64?) {
        self.quota = quota; self.throttledPeriods = throttledPeriods
    }

    /// The cgroup of the process in `procCgroup` (a /proc/self/cgroup style file), under `root`.
    public static func cgroup(procCgroup: String, root: String) -> RuntimeHost {
        #if canImport(AntKernels) && (os(Linux) || os(Android))
        return RuntimeHost(quota: { CgroupCPU.quota(procCgroup: procCgroup, root: root) },
                           throttledPeriods: { CgroupCPU.throttledPeriods(procCgroup: procCgroup, root: root) })
        #else
        return none
        #endif
    }

    public static let system = cgroup(procCgroup: "/proc/self/cgroup", root: "/sys/fs/cgroup")
    public static let none = RuntimeHost(quota: { nil }, throttledPeriods: { nil })
}

public final class RuntimeLoad: @unchecked Sendable {
    /// The runs after a load whose throttling counts toward it.
    public static let firstRuns = 3

    let model: String
    let directory: URL?
    let host: RuntimeHost
    private let start: UInt64?
    private let lock = DispatchSemaphore(value: 1)
    private var row: (entry: String, deviceClass: String?, mark: UInt64?)?
    private var runs = 0

    /// Marks the start of a load of `model`; `directory` is the selection directory, nil to keep no log.
    public init(model: String, directory: URL?, host: RuntimeHost = .system) {
        self.model = model; self.directory = directory; self.host = host
        start = host.throttledPeriods()
    }

    /// The load ended on `entry`: adds its row with the quota and the periods throttled since the start.
    public func loaded(entry: String, deviceClass: String? = nil) {
        let now = host.throttledPeriods(), quota = host.quota()
        lock.wait(); row = (entry, deviceClass, now); lock.signal()
        guard let dir = directory else { return }
        RuntimeOutcomeLog.update(directory: dir) {
            $0.addLoad(model: model, deviceClass: deviceClass, entry: entry, cpuQuota: quota,
                       throttledPeriods: Self.delta(start, now))
        }
    }

    /// A run on `entry` finished; after the first `firstRuns`, the periods throttled since the load go on its row. A run
    /// on another entry than the row's (a GPU that opened after the load) adds a loaded row for that entry, which
    /// takes the next `firstRuns` runs' throttling.
    public func ran(entry: String? = nil, deviceClass: String? = nil) {
        lock.wait()
        if let entry, let r = row, r.entry != entry || r.deviceClass != deviceClass {
            let now = host.throttledPeriods()
            row = (entry, deviceClass, now)
            runs = 0
            lock.signal()
            if let dir = directory {
                RuntimeOutcomeLog.update(directory: dir) {
                    $0.addLoad(model: model, deviceClass: deviceClass, entry: entry, cpuQuota: host.quota(), throttledPeriods: nil)
                }
            }
            lock.wait()
        }
        runs += 1
        guard runs == Self.firstRuns, let r = row else { lock.signal(); return }
        lock.signal()
        guard let dir = directory else { return }
        let periods = Self.delta(r.mark, host.throttledPeriods())
        RuntimeOutcomeLog.update(directory: dir) {
            $0.addThrottled(model: model, deviceClass: r.deviceClass, entry: r.entry, periods: periods)
        }
    }

    /// Periods between two reads; nil when either failed or the count went back (the process moved cgroups).
    static func delta(_ a: UInt64?, _ b: UInt64?) -> UInt64? {
        guard let a, let b, b >= a else { return nil }
        return b - a
    }
}
#endif
