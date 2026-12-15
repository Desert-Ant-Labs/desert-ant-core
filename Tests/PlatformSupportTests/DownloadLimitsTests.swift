import Testing
@testable import PlatformSupport

struct DownloadLimitsTests {
    /// The defaults every platform shares, and a value that isn't seconds above 0 thrown with the message every
    /// SDK uses, before either limit changes.
    @Test func defaultsHoldAndBadValuesThrow() throws {
        #expect(DownloadLimits.defaultStallSeconds == 30)
        #expect(DownloadLimits.defaultFetchSeconds == 1800)
        let stall = DownloadLimits.stallSeconds, fetch = DownloadLimits.fetchSeconds
        for (bad, shown) in [(0.0, "0"), (-1, "-1"), (.nan, "NaN"), (-.infinity, "-Infinity"), (0.25 - 1, "-0.75")] {
            #expect(throws: DownloadLimitError(name: "fetchSeconds", value: bad)) {
                try DownloadLimits.set(stallSeconds: stall, fetchSeconds: bad)
            }
            #expect(DownloadLimitError(name: "stallSeconds", value: bad).message
                == "DesertAnt.setDownloadLimits: stallSeconds takes seconds above 0 (Infinity for no limit), not \(shown)")
        }
        #expect(DownloadLimits.stallSeconds == stall)
        #expect(DownloadLimits.fetchSeconds == fetch)
        try DownloadLimits.set(stallSeconds: stall, fetchSeconds: fetch)  // the same values: nothing else sees a change
        #expect(DownloadLimits.valid(.infinity))
    }

    /// The messages read the same as the browser's and Kotlin's.
    @Test func messagesNameTheURLTheBytesAndTheLimit() {
        let budget = DownloadBudget(stallSeconds: 30, fetchSeconds: 0.5)
        #expect(budget.stalled("https://x/a", at: 8192, of: 32768) == "fetching https://x/a stalled at 8192 of 32768 bytes for 30s")
        #expect(budget.stalled("https://x/a", at: 0, of: nil) == "fetching https://x/a stalled at 0 of ? bytes for 30s")
        #expect(budget.tooLong("https://x/a", at: 10, of: 20)
            == "fetching https://x/a took over the 0.5s a model's files may take (10 of 20 bytes)")
    }

    @Test func theDeadlineCountsDownAndNoneIsInfinite() {
        #expect(DownloadBudget(stallSeconds: 1, fetchSeconds: 60).remainingSeconds > 59)
        #expect(DownloadBudget(stallSeconds: 1, fetchSeconds: 0.000001).remainingSeconds < 0.001)
        #expect(DownloadBudget(stallSeconds: 1, fetchSeconds: .infinity).remainingSeconds == .infinity)
    }
}
