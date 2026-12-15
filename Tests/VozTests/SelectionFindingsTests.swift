import DesertAnt
import Foundation
import Testing
@testable import Inference
@testable import Voz

/// The selection audit's finding F20: a GPU layout with CPU slots places windows the same way every run. F10 and F11
/// were about timing DirectML on Windows, which Voz no longer runs.
@Suite struct SelectionFindingsTests {
    /// F20: every Voz layout that puts CPU slots beside a GPU entry fixes its split (cpuEvery above 1), so which windows
    /// the CPU encodes doesn't follow which slot finished first, and an approximate GPU entry gives one transcript.
    @Test func F20_aGPULayoutWithCPUSlotsFixesItsSplit() {
        let layouts = VozModel.sharedPreferences.flatMap(\.entries).filter { !$0.backend.isCPU }.map { ($0.id, $0.layout) }
            + [("arc140V", VozModel.arc140VLayout), ("radeon820M", VozModel.radeon820MLayout)]
        for (id, l) in layouts where (l.cpuSlots ?? 0) > 0 {
            #expect((l.cpuEvery ?? 0) > 1, "\(id)")
        }
        #expect(VozModel.radeon820MLayout.cpuSlots == 3 && VozModel.radeon820MLayout.cpuEvery == 2)
    }
}
