import Testing
@testable import PlatformSupport

@Suite(.serialized)
struct ModelLifetimeTests {
    // The suite runs serially and each test owns its log, so the log needs no lock (Mutex needs macOS 15).
    final class Events: @unchecked Sendable {
        var log: [String] = []
    }

    final class Runtime: Sendable {
        let events: Events
        init(_ events: Events) { self.events = events }
        deinit { events.log.append("runtime released") }
    }

    /// A holder whose runtime nothing else references; built here so no temporary in the test keeps the runtime.
    static func holder(_ events: Events) -> ModelLifetime<Runtime> {
        ModelLifetime(Runtime(events)) { events.log.append("trim") }
    }

    @Test func theRuntimeIsReleasedBeforeTheTrim() {
        let events = Events()
        var lifetime: ModelLifetime<Runtime>? = Self.holder(events)
        #expect(events.log.isEmpty)
        lifetime = nil
        let order = events.log
        #expect(order == ["runtime released", "trim"], "release order \(order)")
        _ = lifetime
    }

    @Test func aRuntimeStillInUseOutlivesItsHolder() {
        let events = Events()
        var lifetime: ModelLifetime<Runtime>? = Self.holder(events)
        let inUse = lifetime!.value
        lifetime = nil
        #expect(events.log == ["trim"])
        _ = inUse
    }

    final class Named: Sendable {
        let name: String, events: Events
        init(_ name: String, _ events: Events) { self.name = name; self.events = events }
        deinit { events.log.append("\(name) released") }
    }

    @Test func aReplaceReleasesTheOldValueThenTrimsThenHoldsTheNewOne() {
        let events = Events()
        let lifetime = ModelLifetime(Named("old", events)) { events.log.append("trim") }
        lifetime.replace(with: Named("new", events))
        #expect(events.log == ["old released", "trim"])
        #expect(lifetime.value.name == "new")
    }

    @Test func theTrimIsSkippedWhereTheCLibraryCantGiveMemoryBack() {
        #expect(FreedMemory.trim(with: nil) == false)
        #if os(Android) || canImport(Glibc)
        #expect(FreedMemory.giveBack != nil, "glibc has malloc_trim, Android has mallopt")
        #else
        #expect(FreedMemory.giveBack == nil, "only glibc and Android can give freed heap back")
        #expect(FreedMemory.trim() == false)
        #endif
    }

    @Test func aTrimRunsTheGivenFunctionOnce() {
        let events = Events()
        #expect(FreedMemory.trim(with: { events.log.append("give back"); return true }) == true)
        #expect(events.log == ["give back"])
    }
}
