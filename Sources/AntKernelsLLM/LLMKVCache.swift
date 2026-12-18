import AntKernels

public enum AntLLMKVDefaults {
    #if os(iOS) || os(tvOS) || os(visionOS)
    public static let defaultInitialCapacity: Int = 2048
    #else
    public static let defaultInitialCapacity: Int = 4096
    #endif

    public static let resetShrinkThreshold: Int = 16_384
    public static let linearGrowthThreshold: Int = 65_536
    public static let linearGrowthStep: Int = 32_768

    package static func initialCapacity(for maxContext: Int) -> Int {
        min(max(1, maxContext), defaultInitialCapacity)
    }

    package static func nextCapacity(current: Int, needed: Int, maxContext: Int) -> Int {
        let clampedNeeded = min(maxContext, max(1, needed))
        var cap = max(1, current)
        while cap < clampedNeeded && cap < maxContext {
            if cap < linearGrowthThreshold {
                cap = min(maxContext, cap * 2)
            } else {
                cap = min(maxContext, cap + linearGrowthStep)
            }
        }
        return min(maxContext, max(cap, clampedNeeded))
    }

    /// Validates that rewinding from `currentPosition` to `newPosition` preserves every
    /// sliding-window KV entry needed by future queries at `newPosition` and beyond.
    ///
    /// A sliding-window ring buffer of capacity `ringCapacity` holds `[max(0, currentPosition - ringCapacity), currentPosition)`.
    /// After rewinding to `newPosition`, the next token at `newPosition` attends back to
    /// `first = max(0, newPosition - slideWindow + 1)`. Every entry in `[first, newPosition)` is intact
    /// if and only if either the ring never wrapped (`currentPosition <= ringCapacity`) or
    /// `first >= currentPosition - ringCapacity`.
    package static func validateSlidingWindowRewind(
        currentPosition: Int,
        newPosition: Int,
        slideWindow: Int,
        ringCapacity: Int
    ) throws {
        guard slideWindow > 0, ringCapacity > 0 else { return }
        guard newPosition > 0, newPosition < currentPosition else { return }
        if currentPosition <= ringCapacity { return }
        let oldestIntact = currentPosition - ringCapacity
        let firstNeeded = max(0, newPosition - slideWindow + 1)
        if firstNeeded < oldestIntact {
            throw AntKernelsError.format(
                "cannot rewind from position \(currentPosition) to \(newPosition): sliding window \(slideWindow) " +
                "needs position \(firstNeeded), but ring buffer (capacity \(ringCapacity)) overwrote positions < \(oldestIntact)"
            )
        }
    }
}

/// Tracks reset epochs and branch rewinds so a hybrid prefix snapshot can never be restored
/// after its underlying KV prefix slots (`0..<snapshot.position`) were reset or overwritten.
package struct AntLLMPrefixEpochTracker: Sendable {
    package private(set) var epoch: UInt64 = 0
    package private(set) var branchSeq: UInt64 = 0
    private var branchLog: [(seq: UInt64, pos: Int)] = []

    package init() {}

    package mutating func recordReset() {
        epoch &+= 1
        branchSeq = 0
        branchLog.removeAll(keepingCapacity: true)
    }

    package mutating func recordRewind(to pos: Int) {
        branchSeq &+= 1
        if let last = branchLog.last, last.pos == pos {
            branchLog[branchLog.count - 1] = (branchSeq, pos)
        } else {
            branchLog.append((branchSeq, pos))
        }
    }

    package func validateSnapshot(
        snapshotModelID: ObjectIdentifier,
        expectedModelID: ObjectIdentifier,
        snapshotEpoch: UInt64,
        snapshotCreatedSeq: UInt64,
        snapshotPosition: Int,
        currentPosition: Int,
        kvCapacity: Int
    ) throws {
        guard snapshotModelID == expectedModelID else {
            throw AntKernelsError.format("prefix snapshot belongs to a different model instance")
        }
        guard snapshotEpoch == epoch else {
            throw AntKernelsError.format("prefix snapshot invalidated by reset()")
        }
        guard snapshotPosition >= 0, snapshotPosition <= kvCapacity else {
            throw AntKernelsError.format("prefix snapshot position \(snapshotPosition) exceeds KV capacity \(kvCapacity)")
        }
        for entry in branchLog where entry.seq > snapshotCreatedSeq {
            if entry.pos < snapshotPosition {
                throw AntKernelsError.format(
                    "prefix snapshot at position \(snapshotPosition) was invalidated by an earlier rewind to position \(entry.pos)"
                )
            }
        }
        if snapshotPosition > currentPosition {
            throw AntKernelsError.format(
                "prefix snapshot position \(snapshotPosition) exceeds current position \(currentPosition)"
            )
        }
    }
}
