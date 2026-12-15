// The cgroup CPU quota and throttling a process runs under, on Linux and Android, for the outcome log. The pool sizes
// itself from the same quota (shim.c).
import CAntKernels

public enum CgroupCPU {
    /// The smallest CPU quota on the path of the process in `procCgroup`, in CPUs; nil without one or on any read error.
    public static func quota(procCgroup: String = "/proc/self/cgroup", root: String = "/sys/fs/cgroup") -> Double? {
        let q = ant_cgroup_quota_at(procCgroup, root)
        return q > 0 ? q : nil
    }

    /// The periods throttled so far in the cgroup on that path with the most of them, from cpu.stat (v1 or v2); nil
    /// when no cpu.stat reads.
    public static func throttledPeriods(procCgroup: String = "/proc/self/cgroup", root: String = "/sys/fs/cgroup") -> UInt64? {
        var periods: UInt64 = 0, usec: UInt64 = 0
        return ant_cgroup_throttle_at(procCgroup, root, &periods, &usec) != 0 ? periods : nil
    }
}
