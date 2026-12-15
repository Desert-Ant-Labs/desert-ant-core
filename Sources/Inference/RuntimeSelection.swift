// The selection walk: a plan's entries in order, each opened and self-tested, the first that passes chosen.
//
// A self-test reports one of two things. A mismatch means the entry gave wrong output: the walk closes it and moves on,
// and an entry that mismatched never runs. A thrown error means the test machinery failed, not the entry: on the
// default entry (the model's path before selection existed) the walk keeps that entry, since selection must never
// change a working path by failing; on any other entry it moves on. When no entry passes and at least one gave wrong
// output, the outcome is noEntryPassed, which the model turns into an error instead of returning wrong output.
#if os(Android) || os(WASI)
import FoundationEssentials
#else
import Foundation
#endif
import PlatformSupport

/// What a self-test found. A failure of the test itself is a thrown error, never a mismatch.
public enum RuntimeCheck: Sendable, Equatable {
    case passed
    /// Output beyond the entry's tolerance, with what differed.
    case mismatch(String)
    /// An approximate entry's output under its floor by less than the hysteresis margin (Numerics.check): a mismatch,
    /// unless the entry's last kept result is a pass. A recheck that measures a hair under the floor where the last
    /// test measured a hair over it then keeps the entry, so the choice doesn't flip from one recheck to the next.
    case nearFloor(String)
}

/// A self-test result kept from an earlier launch.
public enum RuntimeKept: String, Sendable, Equatable {
    case passed, mismatch
    /// The self-test ran past its deadline.
    case hung
    /// The entry passed its self-test and then failed at run time in two launches (RuntimeSelfTestCache.failedAtRunTime).
    case failedAtRunTime
}

/// One entry the walk tried, for the outcome log.
public struct RuntimeAttempt: Sendable, Equatable {
    public enum Result: Sendable, Equatable {
        case passed
        case mismatch(String)
        /// The open or the self-test threw.
        case error(String)
    }

    public var entry: String
    public var result: Result
    /// The result was kept from an earlier launch: no open or no self-test ran for it now.
    public var kept: Bool

    public init(entry: String, result: Result, kept: Bool = false) { self.entry = entry; self.result = result; self.kept = kept }
}

public enum RuntimeSelection<Opened> {
    /// The entry passed its self-test.
    case selected(RuntimePolicy.Entry, Opened, attempts: [RuntimeAttempt])
    /// The default entry's self-test failed to run, so the default runs as it did before selection.
    case keptDefault(RuntimePolicy.Entry, Opened, attempts: [RuntimeAttempt])
    /// Every entry either gave wrong output or failed to open, and at least one gave wrong output: the model throws.
    case noEntryPassed(attempts: [RuntimeAttempt])
    /// No entry opened and none gave wrong output, the default included: the model loads as it did before selection.
    case unavailable(attempts: [RuntimeAttempt])

    public var attempts: [RuntimeAttempt] {
        switch self {
        case .selected(_, _, let a), .keptDefault(_, _, let a): a
        case .noEntryPassed(let a), .unavailable(let a): a
        }
    }
}

public enum RuntimeSelector {
    /// What the log says of an error: the description of one that is safe to log (RuntimeLoggableError), else
    /// "threw" and its type, so no path or content gets into the log or the outcome file.
    public static func reason(_ error: Error) -> String {
        (error as? RuntimeLoggableError)?.description ?? "threw \(type(of: error))"
    }

    /// Walks `plan`'s entries in order. `open` and `check` throw on a failure of the machinery; `close` frees an entry
    /// the walk doesn't keep. `defaultID` names the entry kept when its own self-test throws. `cached` gives a kept
    /// self-test result (RuntimeSelfTestCache.result), and `record` keeps a new pass or mismatch.
    public static func walk<Opened>(_ plan: RuntimePolicy.Plan, defaultID: String,
                                    open: (RuntimePolicy.Entry) throws -> Opened,
                                    check: (RuntimePolicy.Entry, Opened) throws -> RuntimeCheck,
                                    close: (Opened) -> Void,
                                    cached: (RuntimePolicy.Entry) -> Bool? = { _ in nil },
                                    record: (RuntimePolicy.Entry, Bool) -> Void = { _, _ in }) -> RuntimeSelection<Opened> {
        walk(plan, defaultID: defaultID, open: open, check: check, close: close,
             kept: { cached($0).map { $0 ? .passed : .mismatch } }, keep: { e, k in if k == .passed || k == .mismatch { record(e, k == .passed) } })
    }

    /// As above, with kept results as RuntimeKept: `kept` gives one to serve now, `lastPassed` whether the last one kept,
    /// served or due for its recheck, was a pass (for .nearFloor), and `keep` keeps a new pass, mismatch or hang. A
    /// self-test past its deadline (RuntimeSelfTestTimeout), or an open past its own (RuntimeOpenTimeout), on any entry but
    /// the default is kept as a hang: later launches pass the entry over without opening it until the recheck, as they
    /// do a mismatch.
    public static func walk<Opened>(_ plan: RuntimePolicy.Plan, defaultID: String,
                                    open: (RuntimePolicy.Entry) throws -> Opened,
                                    check: (RuntimePolicy.Entry, Opened) throws -> RuntimeCheck,
                                    close: (Opened) -> Void,
                                    kept: (RuntimePolicy.Entry) -> RuntimeKept?,
                                    lastPassed: (RuntimePolicy.Entry) -> Bool = { _ in false },
                                    keep: (RuntimePolicy.Entry, RuntimeKept) -> Void) -> RuntimeSelection<Opened> {
        var attempts: [RuntimeAttempt] = []
        for e in plan.entries {
            let k = kept(e)
            // A kept mismatch: the entry gave wrong output on this device, driver and model, so it isn't opened. A kept
            // hang: its self-test ran past the deadline, so it isn't opened either; that is no evidence of wrong output.
            if k == .mismatch { attempts.append(.init(entry: e.id, result: .mismatch("kept from an earlier self-test"), kept: true)); continue }
            if k == .hung { attempts.append(.init(entry: e.id, result: .error("self-test hung in an earlier launch"), kept: true)); continue }
            if k == .failedAtRunTime {
                attempts.append(.init(entry: e.id, result: .error("failed at run time in earlier launches"), kept: true))
                continue
            }
            let opened: Opened
            do { opened = try open(e) } catch {
                attempts.append(.init(entry: e.id, result: .error(reason(error))))
                // An open past its deadline is kept as a hang too, so later launches don't wait on it again.
                if error is RuntimeOpenTimeout, e.id != defaultID { keep(e, .hung) }
                continue
            }
            if k == .passed {
                attempts.append(.init(entry: e.id, result: .passed, kept: true))
                return .selected(e, opened, attempts: attempts)
            }
            let result: RuntimeCheck
            do { result = try check(e, opened) } catch {
                attempts.append(.init(entry: e.id, result: .error(reason(error))))
                if e.id == defaultID { return .keptDefault(e, opened, attempts: attempts) }
                if error is RuntimeSelfTestTimeout { keep(e, .hung) }
                close(opened)
                continue
            }
            switch result {
            case .passed:
                keep(e, .passed)
                attempts.append(.init(entry: e.id, result: .passed))
                return .selected(e, opened, attempts: attempts)
            case .nearFloor(let what) where lastPassed(e):
                Log.info("\(e.id): \(what), within the hysteresis margin of a kept pass, so the pass stands", source: "selection")
                keep(e, .passed)
                attempts.append(.init(entry: e.id, result: .passed))
                return .selected(e, opened, attempts: attempts)
            case .mismatch(let what), .nearFloor(let what):
                keep(e, .mismatch)
                attempts.append(.init(entry: e.id, result: .mismatch(what)))
                close(opened)
            }
        }
        let wrong = attempts.contains { if case .mismatch = $0.result { true } else { false } }
        return wrong ? .noEntryPassed(attempts: attempts) : .unavailable(attempts: attempts)
    }
}

/// A self-test that ran past its deadline.
public struct RuntimeSelfTestTimeout: RuntimeLoggableError {
    public var seconds: Double
    public init(seconds: Double) { self.seconds = seconds }
    public var description: String { "self-test ran past \(Int(seconds))s" }
}

/// An entry's open ran past its setup's `openSeconds`: selection left it and went on.
public struct RuntimeOpenTimeout: RuntimeLoggableError {
    public var seconds: Double
    public init(seconds: Double) { self.seconds = seconds }
    public var description: String { "open ran past \(Int(seconds))s" }
}

/// The OS refused to create a thread for a guarded selection call: this load falls back without recording a GPU hang.
public struct RuntimeThreadCreationError: RuntimeLoggableError {
    public init() {}
    public var description: String { "could not start a selection thread" }
}

/// An error whose description names no path and no content, so selection logs it as it is.
public protocol RuntimeLoggableError: Error, CustomStringConvertible {}

/// The error a model throws when selection found no entry whose output it could trust.
public enum RuntimeSelectionError: Error, Sendable, Equatable, CustomStringConvertible {
    /// Every entry `tried` gave wrong output or failed to open, by entry id.
    case noEntryPassed(model: String, tried: [RuntimeAttempt])

    public var description: String {
        switch self {
        case .noEntryPassed(let model, let tried):
            "\(model): no runtime gave correct output on this device (tried \(tried.map(\.entry).joined(separator: ", ")))"
        }
    }
}
