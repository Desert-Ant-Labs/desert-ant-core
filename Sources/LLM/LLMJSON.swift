#if canImport(AntKernels)
#if os(Android)
import FoundationEssentials
import JSON
#else
import Foundation
#endif

/// JSON as untyped values, for tokenizer.json and tokenizer_config.json. Elsewhere this is `JSONSerialization`. On
/// Android, which has no Foundation in the library, the host parses the JSON (the `JSON` module), and a number reads
/// as `Int` when it is whole and `Double` otherwise, `null` as `LLMJSON.null`.
enum LLMJSON {
    #if os(Android)
    /// JSON's `null`, where Foundation would give `NSNull`.
    struct Null: Sendable {}
    static let null = Null()
    #endif

    static func object(from data: Data) throws -> Any {
        #if os(Android)
        try JSONDecoder().decode(Value.self, from: [UInt8](data)).any
        #else
        try JSONSerialization.jsonObject(with: data)
        #endif
    }

    /// A JSON number as an `Int`, or nil for anything else.
    static func int(_ value: Any?) -> Int? {
        #if os(Android)
        if let i = value as? Int { return i }
        if let d = value as? Double, d.rounded() == d, abs(d) < 9.2e18 { return Int(d) }
        return nil
        #else
        (value as? NSNumber)?.intValue
        #endif
    }

    static func isNull(_ value: Any?) -> Bool {
        #if os(Android)
        value is Null
        #else
        value is NSNull
        #endif
    }

    #if os(Android)
    /// Any JSON value, decoded through `Codable`, which is the `JSON` module's only interface.
    private enum Value: Decodable {
        case object([String: Value])
        case array([Value])
        case string(String)
        case number(Double)
        case bool(Bool)
        case null

        private struct Key: CodingKey {
            let stringValue: String
            var intValue: Int? { nil }
            init?(stringValue: String) { self.stringValue = stringValue }
            init?(intValue: Int) { nil }
        }

        init(from decoder: any Decoder) throws {
            if let keyed = try? decoder.container(keyedBy: Key.self) {
                var object: [String: Value] = [:]
                object.reserveCapacity(keyed.allKeys.count)
                for key in keyed.allKeys { object[key.stringValue] = try keyed.decode(Value.self, forKey: key) }
                self = .object(object)
            } else if var list = try? decoder.unkeyedContainer() {
                var array: [Value] = []
                if let count = list.count { array.reserveCapacity(count) }
                while !list.isAtEnd { array.append(try list.decode(Value.self)) }
                self = .array(array)
            } else {
                let single = try decoder.singleValueContainer()
                if single.decodeNil() {
                    self = .null
                } else if let b = try? single.decode(Bool.self) {
                    self = .bool(b)
                } else if let d = try? single.decode(Double.self) {
                    self = .number(d)
                } else {
                    self = .string(try single.decode(String.self))
                }
            }
        }

        var any: Any {
            switch self {
            case .object(let o): o.mapValues(\.any)
            case .array(let a): a.map(\.any)
            case .string(let s): s
            case .number(let d): d.rounded() == d && abs(d) < 9.2e18 ? Int(d) as Any : d as Any
            case .bool(let b): b
            case .null: LLMJSON.null
            }
        }
    }
    #endif
}
#endif
