import Testing
@testable import Inference

/// The walk: the first entry that passes runs; a mismatch moves on and never runs; a failed test on the default entry
/// keeps it; wrong output everywhere is an error.
@Suite struct RuntimeSelectionTests {
    struct Broke: Error {}
    let ane = RuntimePolicy.Entry(id: "coreml.ane", backend: .init("coreml", options: ["computeUnits": "cpuAndNeuralEngine"]))
    let cpu = RuntimePolicy.Entry(id: "coreml.cpu", backend: .init("coreml", options: ["computeUnits": "cpuOnly"]))
    let lite = RuntimePolicy.Entry(id: "litert", backend: .init("litert"))
    var plan: RuntimePolicy.Plan { .init(deviceClass: "apple", entries: [ane, cpu, lite], blocked: nil) }

    /// Runs the walk with each entry's open and check outcome; returns the outcome and the ids it closed.
    func walk(open: [String: Bool] = [:], check: [String: RuntimeCheck?]) -> (RuntimeSelection<String>, [String]) {
        var closed: [String] = []
        let r = RuntimeSelector.walk(plan, defaultID: ane.id,
                                     open: { e in if open[e.id] == false { throw Broke() }; return e.id },
                                     check: { e, _ in guard let c = check[e.id] ?? .passed else { throw Broke() }; return c },
                                     close: { closed.append($0) })
        return (r, closed)
    }

    func chosen(_ r: RuntimeSelection<String>) -> String? {
        switch r { case .selected(let e, _, _): e.id; case .keptDefault(let e, _, _): "kept:" + e.id; default: nil }
    }

    @Test func theFirstEntryThatPassesRuns() {
        let (r, closed) = walk(check: [:])
        #expect(chosen(r) == "coreml.ane")
        #expect(closed.isEmpty)
    }

    @Test func aMismatchMovesOnAndTheWrongEntryIsClosed() {
        let (r, closed) = walk(check: ["coreml.ane": .mismatch("cosine 0.41")])
        #expect(chosen(r) == "coreml.cpu")
        #expect(closed == ["coreml.ane"])
        #expect(r.attempts.map(\.result) == [.mismatch("cosine 0.41"), .passed])
    }

    @Test func aTestThatFailsOnTheDefaultKeepsTheDefault() {
        let (r, closed) = walk(check: ["coreml.ane": RuntimeCheck?.none])
        #expect(chosen(r) == "kept:coreml.ane")
        #expect(closed.isEmpty)
    }

    @Test func aTestThatFailsOnAnotherEntryMovesOn() {
        let (r, closed) = walk(check: ["coreml.ane": .mismatch("x"), "coreml.cpu": RuntimeCheck?.none])
        #expect(chosen(r) == "litert")
        #expect(closed == ["coreml.ane", "coreml.cpu"])
    }

    @Test func anEntryThatFailsToOpenIsSkipped() {
        let (r, _) = walk(open: ["coreml.ane": false], check: [:])
        #expect(chosen(r) == "coreml.cpu")
    }

    @Test func wrongOutputEverywhereIsNoEntryPassed() {
        let (r, closed) = walk(open: ["litert": false], check: ["coreml.ane": .mismatch("a"), "coreml.cpu": .mismatch("b")])
        guard case .noEntryPassed(let tried) = r else { Issue.record("expected noEntryPassed, got \(r)"); return }
        #expect(tried.map(\.entry) == ["coreml.ane", "coreml.cpu", "litert"])
        #expect(closed == ["coreml.ane", "coreml.cpu"])
        let error = RuntimeSelectionError.noEntryPassed(model: "redact", tried: tried)
        #expect(error.description.contains("coreml.ane, coreml.cpu, litert"))
    }

    @Test func nothingOpeningAndNothingWrongIsUnavailable() {
        let (r, _) = walk(open: ["coreml.ane": false, "coreml.cpu": false, "litert": false], check: [:])
        guard case .unavailable = r else { Issue.record("expected unavailable, got \(r)"); return }
    }
}
