#if !os(WASI)
import Testing
import DesertAnt
import NativeBindings
import Align
import Clear
import Ear
import Emo
import Eye
import Face
import Gist
import Moderator
import Redact
import Shapes
import Toxic
import Uhm
import Who

/// Every model a host binds takes the host's compute units, so the Kotlin SDK's `computeUnits` reaches each one
/// rather than loading it as `.all`.
@Suite struct ComputeUnitsBindingTests {
    static let bindings: [any ModelBinding.Type] = [
        AlignBinding.self, ClearBinding.self, EarBinding.self, EmoBinding.self, EyeBinding.self, FaceBinding.self,
        GistBinding.self, ModeratorBinding.self, RedactBinding.self, ShapesBinding.self, ToxicBinding.self,
        UhmBinding.self, WhoBinding.self,
    ]

    @Test(arguments: bindings.map { String(describing: $0) })
    func everyBindingTakesComputeUnits(_ name: String) throws {
        let binding = try #require(Self.bindings.first { String(describing: $0) == name })
        #expect(binding is any ComputeUnitsBinding.Type, "\(name) drops the host's compute units")
    }

    /// Eye's `faceprints` and Face's `detector` are variants a host asks for by id; they take the units too.
    @Test func variantsAreMadeWithComputeUnits() {
        #expect(EyeBinding.make(id: "eye/faceprints", cacheRoot: nil, directory: nil, computeUnits: .cpuOnly) != nil)
        #expect(FaceBinding.make(id: "face/detector", cacheRoot: nil, directory: nil, computeUnits: .cpuOnly) != nil)
        #expect(EyeBinding.make(id: "eye/other", cacheRoot: nil, directory: nil, computeUnits: .cpuOnly) == nil)
    }
}
#endif
