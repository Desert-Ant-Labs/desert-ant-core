// The resolved file list for a downloaded model. The manifest is written last,
// so it is both the completion marker and the offline source of truth.
//
// Format (tab-separated, Foundation-free):
//   DAL1
//   R\t<requested path>
//   F\t<resolved path>\t<size>\t<sha256>
//
// Recording the requested paths matters. Two ModelSpecs can point at the same
// repo and revision but request different artifacts. A manifest for one must not
// make the other appear downloaded. They share the location's one manifest, which
// holds the union of what each asked for.

struct Manifest: Equatable {
    struct Entry: Equatable {
        var path: String
        var size: Int64
        var sha256: String
    }

    var requested: [String]
    var entries: [Entry]

    /// This manifest plus what `other` records and this one lacks. Two writers that each started
    /// from the same manifest (two browser tabs) use it to keep each other's entries.
    func adding(_ other: Manifest) -> Manifest {
        Manifest(requested: requested + other.requested.filter { !requested.contains($0) },
                 entries: entries + other.entries.filter { theirs in !entries.contains { $0.path == theirs.path } })
    }

    func serialized() -> [UInt8] {
        var lines = ["DAL1"]
        lines += requested.map { "R\t\($0)" }
        lines += entries.map { "F\t\($0.path)\t\($0.size)\t\($0.sha256)" }
        return Array(lines.joined(separator: "\n").utf8)
    }

    static func parse(_ bytes: [UInt8]) -> Manifest? {
        let lines = String(decoding: bytes, as: UTF8.self)
            .split(separator: "\n", omittingEmptySubsequences: false)
        guard lines.first == "DAL1" else { return nil }

        var requested: [String] = []
        var entries: [Entry] = []
        for line in lines.dropFirst() where !line.isEmpty {
            let columns = line.split(separator: "\t", omittingEmptySubsequences: false)
            switch columns.first {
            case "R" where columns.count == 2:
                requested.append(String(columns[1]))
            case "F" where columns.count == 4:
                guard let size = Int64(columns[2]) else { return nil }
                entries.append(Entry(path: String(columns[1]), size: size, sha256: String(columns[3])))
            default:
                return nil
            }
        }
        return Manifest(requested: requested, entries: entries)
    }
}

/// The ``FileStamp`` each file had when the store last hashed it, beside the SHA-256 it hashed to: a file whose stamp
/// is unchanged still has that SHA-256 without reading it again.
struct Stamps: Equatable {
    struct Entry: Equatable {
        var stamp: FileStamp
        var sha256: String
    }

    var entries: [String: Entry] = [:]

    func serialized() -> [UInt8] {
        var lines = ["DALS1"]
        lines += entries.keys.sorted().map { path in
            let e = entries[path]!
            return "S\t\(path)\t\(e.stamp.size)\t\(e.stamp.modified)\t\(e.stamp.inode)\t\(e.sha256)"
        }
        return Array(lines.joined(separator: "\n").utf8)
    }

    /// The stamps in `bytes`, or none when they don't parse: a lost stamp only costs a hash.
    static func parse(_ bytes: [UInt8]?) -> Stamps {
        guard let bytes else { return Stamps() }
        let lines = String(decoding: bytes, as: UTF8.self).split(separator: "\n", omittingEmptySubsequences: false)
        guard lines.first == "DALS1" else { return Stamps() }
        var stamps = Stamps()
        for line in lines.dropFirst() where !line.isEmpty {
            let c = line.split(separator: "\t", omittingEmptySubsequences: false)
            guard c.count == 6, let size = Int64(c[2]), let modified = Int64(c[3]), let inode = UInt64(c[4]) else {
                return Stamps()
            }
            stamps.entries[String(c[1])] = Entry(stamp: FileStamp(size: size, modified: modified, inode: inode),
                                                 sha256: String(c[5]))
        }
        return stamps
    }
}

/// What the store recorded about the files it manages, for callers that key results by a model file's contents.
public enum StoredFiles {
    /// The directory, inside a store location, that holds its manifest.
    public static let metadataDirectory = ModelStore.metadataDirectory
    /// The manifest's name in metadataDirectory.
    public static let manifestName = "manifest"

    /// The sha256 a location's manifest `bytes` records for the file at `relativePath` ("/"-separated), when it records
    /// that file at `size`; nil when the manifest doesn't parse, doesn't list the file, or lists another size.
    public static func recordedSHA256(manifest bytes: [UInt8], file relativePath: String, size: Int64) -> String? {
        guard let m = Manifest.parse(bytes), let e = m.entries.first(where: { $0.path == relativePath }), e.size == size,
              e.sha256.count == 64, e.sha256.allSatisfy({ $0.isHexDigit }) else { return nil }
        return e.sha256.lowercased()
    }
}
