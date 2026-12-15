#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#else
import Foundation
#endif
#if canImport(CoreML) && (arch(x86_64) || DAL_ANT_NATIVE)
import Accelerate
#endif

/// The model's host-side half: geometry, vocabulary, and the embedding table.
///
/// The compiled programs are the engine's (`Engine+CoreML.swift`,
/// `Engine+AntKernels.swift`); what stays here is everything the pipeline reads
/// itself, which is portable.
struct Assets {
    let configuration: Configuration
    let vocabulary: [String]
    /// Row-major `[vocab + 1, predHidden]` in the engine's element type, so a
    /// decode step copies a row without converting. The embedding stays outside
    /// the graph: a gather over an 8193 x 640 table has no Neural Engine kernel
    /// and is a table read the host does for free.
    private let embedding: [Element]

    /// Read from the model folder `directory`, whose geometry file is `meta`. `decodeWidth`: the frames the engine's
    /// decode step reads a step, where it isn't the geometry file's.
    init(directory: URL, meta: String, decodeWidth: Int? = nil) throws {
        try self.init(meta: Self.read(meta, in: directory), vocab: Self.read("vocab.json", in: directory),
                      embeddingBytes: Self.read("embedding.f16", in: directory, options: .mappedIfSafe),
                      metaName: directory.appendingPathComponent(meta).path, decodeWidth: decodeWidth)
    }

    /// The model file `name` in `directory`. A folder that doesn't exist, or one without the file, throws
    /// VozError.invalidModel saying which, rather than the file system's error.
    static func read(_ name: String, in directory: URL, options: Data.ReadingOptions = []) throws -> Data {
        do {
            return try Data(contentsOf: directory.appendingPathComponent(name), options: options)
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
            guard FileManager.default.fileExists(atPath: directory.path) else {
                throw VozError.invalidModel("no folder at \(directory.path)")
            }
            throw VozError.invalidModel("\(directory.path) has no \(name), so it isn't Voz's model folder for this platform")
        }
    }

    /// Build from the sidecars, whatever fetched them. A geometry or vocabulary file that doesn't decode throws
    /// VozError.invalidModel naming it, rather than the decoder's error.
    ///
    /// `embeddingBytes` is the raw `embedding.f16` file. On Apple that is
    /// already the layout a decode reads and it is used as is; off Apple the
    /// buffers are float32, so the table is widened once here rather than per
    /// row per step.
    init(meta: Data, vocab: Data, embeddingBytes: Data, metaName: String = "meta.json", decodeWidth: Int? = nil) throws {
        let decoder = JSONDecoder()
        do {
            let read = try decoder.decode(Configuration.self, from: meta)
            configuration = decodeWidth.map { read.decoding(width: $0) } ?? read
        } catch let error as DecodingError {
            throw VozError.invalidModel("\(metaName) isn't Voz's geometry (\(error))")
        }
        try configuration.validate()
        do {
            vocabulary = try decoder.decode([String].self, from: vocab)
        } catch let error as DecodingError {
            throw VozError.invalidModel("vocab.json isn't a list of tokens (\(error))")
        }
        guard vocabulary.count >= configuration.vocabSize else {
            throw VozError.invalidModel("vocabulary is smaller than the model's vocab size")
        }

        let expected = (configuration.vocabSize + 1) * configuration.predHidden
        guard embeddingBytes.count == expected * 2 else {
            throw VozError.invalidModel(
                "embedding.f16 has \(embeddingBytes.count) bytes, expected \(expected * 2)")
        }
        #if canImport(CoreML) && !arch(x86_64) && !DAL_ANT_NATIVE
        embedding = embeddingBytes.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: Element.self).prefix(expected))
        }
        #elseif canImport(CoreML)
        // The buffers are float32 on x86_64 (see Element), and Swift has no
        // Float16 there to widen through.
        embedding = embeddingBytes.withUnsafeBytes { raw in
            [Element](unsafeUninitializedCapacity: expected) { floats, filled in
                var source = vImage_Buffer(data: .init(mutating: raw.baseAddress!), height: 1,
                                           width: vImagePixelCount(expected), rowBytes: expected * 2)
                var destination = vImage_Buffer(data: floats.baseAddress!, height: 1,
                                                width: vImagePixelCount(expected), rowBytes: expected * 4)
                vImageConvert_Planar16FtoPlanarF(&source, &destination, 0)
                filled = expected
            }
        }
        #else
        // float16 is what the file holds and float32 is what the wasm boundary
        // carries, so the widening happens once, here.
        embedding = embeddingBytes.withUnsafeBytes { raw -> [Element] in
            let halves = raw.bindMemory(to: UInt16.self)
            return (0..<expected).map { Element(Float16(bitPattern: halves[$0])) }
        }
        #endif
    }

    /// The embedding table, for the decode step's per-lane row copy.
    func withEmbedding<T>(_ body: (UnsafeBufferPointer<Element>) throws -> T) rethrows -> T {
        try embedding.withUnsafeBufferPointer { try body($0) }
    }
}

/// Where each loader finds its files in a model folder. Every initializer that takes a folder resolves it here, so
/// they all accept the same layouts and fail the same way.
enum ModelLayout: CaseIterable, Sendable {
    /// Core ML's compiled programs and `meta.json`, at the folder's root.
    case coreML
    /// The Ant Kernels' file under `ant/`, with `meta.json` and the sidecars at the root (``VozModel/runtimeFiles``).
    case antKernels

    /// The file that says a folder is this loader's.
    var marker: String {
        switch self {
        case .coreML: return "meta.json"
        case .antKernels: return VozModel.encoderCPU
        }
    }

    /// The geometry file the loader reads.
    var geometry: String { "meta.json" }

    /// The frames the loader's decode step reads a step, where the geometry file describes another step: the Ant
    /// Kernels' file decodes one frame.
    var decodeWidth: Int? { self == .antKernels ? VozModel.antDecodeWidth : nil }

    /// Whether `directory` has the marker: the folder is meant for this loader, whether or not every file is there.
    func marks(_ directory: URL) -> Bool {
        FileManager.default.fileExists(atPath: directory.appendingPathComponent(marker).path)
    }

    /// The files the loader can't run without, from the catalog.
    func required() -> [String] {
        switch self {
        case .coreML:
            return [VozModel.encoder, VozModel.mel, VozModel.decodeStep] + VozModel.sidecars
        case .antKernels:
            return VozModel.runtimeFiles[.antKernels] ?? []
        }
    }

    /// `directory`, once it holds every file the loader needs. A folder that doesn't exist, or one missing a file,
    /// throws VozError.invalidModel naming it, never the file system's error.
    func resolve(_ directory: URL) throws -> URL {
        let fm = FileManager.default
        guard fm.fileExists(atPath: directory.path) else {
            throw VozError.invalidModel("no folder at \(directory.path)")
        }
        guard let missing = required().first(where: { !fm.fileExists(atPath: directory.appendingPathComponent($0).path) }) else {
            return directory
        }
        // A folder that isn't this loader's at all misses its marker: name that, not whatever file it lacks first.
        let name = marks(directory) ? missing : marker
        throw VozError.invalidModel("\(directory.path) has no \(name), so it isn't Voz's model folder for this platform")
    }

    /// Loads `directory`'s sidecars after resolving it.
    func assets(_ directory: URL) throws -> Assets {
        try Assets(directory: directory, meta: geometry, decodeWidth: decodeWidth)
    }
}
