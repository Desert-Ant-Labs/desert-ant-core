#if !os(WASI)
import Foundation
import Testing
import DesertAnt
@testable import Gist

/// The variant a host asks for by id decides which files are fetched and looked for. No weights needed.
@Suite struct GistBindingTests {
    @Test func variantsShareNoFiles() {
        #expect(Set(GistVariant.english.antKernelsFiles).isDisjoint(with: GistVariant.multilingual.antKernelsFiles))
    }

    @Test(arguments: [("gist", GistVariant.multilingual), ("gist/english", .english)])
    func eachIdWantsOnlyItsOwnFiles(_ id: String, _ variant: GistVariant) throws {
        for held in GistVariant.allCases {
            let directory = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("gist-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: directory) }
            for file in held.antKernelsFiles {
                let url = directory.appendingPathComponent(file)
                try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data([0]).write(to: url)
            }
            let model = try #require(GistBinding.make(id: id, cacheRoot: nil, directory: directory.path,
                                                      computeUnits: .cpuOnly) as? Gist)
            #expect(model.isDownloaded() == (held == variant), "\(id) over the \(held.rawValue) files")
        }
    }

    @Test func unknownVariantIsRefused() {
        #expect(GistBinding.make(id: "gist/other", cacheRoot: nil, directory: nil, computeUnits: .cpuOnly) == nil)
    }
}
#endif
