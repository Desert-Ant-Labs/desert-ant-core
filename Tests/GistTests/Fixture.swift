import Foundation
import DesertAnt
import TestSupport
@_spi(GistBindings) @testable import Gist

#if !os(WASI)
/// The tagger and the feature oracle share one load. On Apple the embedding table can be a
/// sidecar built by the loader, so read it from the same directory the tagger opens.
enum GistFixture {
    struct Loaded {
        /// The resolved model directory, for tests that read sidecars directly.
        let files: StoredModel
        /// A ready tagger over those files. Shared: do not mutate.
        let gist: Gist
    }

    // A static `let` Task is created lazily and exactly once, so concurrent
    // suites await the same load rather than racing to repeat it.
    private static let load = Task<Loaded, Error> {
        let files = try await ModelFixture.preparedFiles(GistModel.self)
        return Loaded(
            files: files,
            gist: Gist(assets: try await ModelAssets.gist(files: files, variant: .default)))
    }

    static func loaded() async throws -> Loaded { try await load.value }
}
#endif
