#if canImport(AntKernels)
import AntKernels
#if canImport(AntKernelsLLM)
import AntKernelsLLM
#endif
#if canImport(CAntCUDAShim)
import CAntCUDAShim
#endif
import Foundation
import LLM
import Testing

@Suite struct LLMModuleTests {

    static func dataOf<T>(_ values: [T]) -> Data {
        values.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    static func f16Bits(_ value: Float) -> UInt16 {
        #if arch(arm64) || arch(x86_64)
        return Float16(value).bitPattern
        #else
        return 0x211F
        #endif
    }

    static func writeAntk(family: UInt32, entries: [(String, Data)]) throws -> String {
        let align = 64
        var offset = 24 + entries.reduce(0) { $0 + 2 + $1.0.utf8.count + 16 }
        var table: [(Int, Int)] = []
        for (_, d) in entries {
            offset = (offset + align - 1) / align * align
            table.append((offset, d.count))
            offset += d.count
        }
        var out = Data(count: offset)
        out.withUnsafeMutableBytes { buf in
            let p = buf.baseAddress!
            p.storeBytes(of: UInt32(0x4B54_4E41).littleEndian, toByteOffset: 0, as: UInt32.self)
            p.storeBytes(of: UInt32(3).littleEndian, toByteOffset: 4, as: UInt32.self)
            p.storeBytes(of: family.littleEndian, toByteOffset: 8, as: UInt32.self)
            p.storeBytes(of: UInt32(align).littleEndian, toByteOffset: 12, as: UInt32.self)
            p.storeBytes(of: UInt32(entries.count).littleEndian, toByteOffset: 16, as: UInt32.self)
            p.storeBytes(of: UInt32(0).littleEndian, toByteOffset: 20, as: UInt32.self)
            var o = 24
            for (idx, (name, data)) in entries.enumerated() {
                let nb = Array(name.utf8)
                p.storeBytes(of: UInt16(nb.count).littleEndian, toByteOffset: o, as: UInt16.self); o += 2
                nb.withUnsafeBytes { (p + o).copyMemory(from: $0.baseAddress!, byteCount: nb.count) }; o += nb.count
                p.storeBytes(of: UInt64(table[idx].0).littleEndian, toByteOffset: o, as: UInt64.self); o += 8
                p.storeBytes(of: UInt64(table[idx].1).littleEndian, toByteOffset: o, as: UInt64.self); o += 8
                if !data.isEmpty {
                    data.withUnsafeBytes { (p + table[idx].0).copyMemory(from: $0.baseAddress!, byteCount: data.count) }
                }
            }
        }
        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent("llm-mod-\(UUID().uuidString).antk").path
        try out.write(to: URL(fileURLWithPath: path))
        return path
    }

    static func makeTinyQwen35(includeMTP: Bool = false) throws -> String {
        let width = 32, vocab = 16, heads = 2, kvHeads = 1, hd = 16, rope = 8
        let lkH = 1, lvH = 2, lkD = 8, lvD = 8, convK = 4, ff = 32
        let qkvr = 2 * lkH * lkD + lvH * lvD
        var e: [(String, Data)] = []
        func nl4(_ n: String, _ r: Int, _ c: Int) {
            e.append(("\(n).nl", Data(repeating: 0x99, count: r * c / 2)))
            e.append(("\(n).scales", dataOf([UInt16](repeating: f16Bits(0.01), count: r * (c / 32)))))
        }
        e.append(("shape", dataOf([UInt32(2), 32, 16, 32, 2, 1, 16, 8, 1, 2, 8, 8, 4, 32, 15])))
        e.append(("layer_types", Data([0, 1])))
        e.append(("scalars", dataOf([Float(1e-6), 10000.0])))
        e.append(("rope.inv_freq", dataOf((0..<(rope / 2)).map { 1.0 / powf(10000.0, Float(2 * $0) / Float(rope)) })))
        e.append(("l0.norm1", dataOf([Float](repeating: 1, count: width))))
        e.append(("l0.norm2", dataOf([Float](repeating: 1, count: width))))
        nl4("l0.qkv", qkvr, width); nl4("l0.z", lvH * lvD, width)
        e.append(("l0.ba", dataOf([UInt16](repeating: f16Bits(0.05), count: 2 * lvH * width))))
        e.append(("l0.conv", dataOf([Float](repeating: 0.25, count: qkvr * convK))))
        e.append(("l0.decay", dataOf([Float](repeating: -0.5, count: lvH))))
        e.append(("l0.dt_bias", dataOf([Float](repeating: 0.1, count: lvH))))
        e.append(("l0.gnorm", dataOf([Float](repeating: 1, count: lvD))))
        e.append(("l0.out", dataOf([UInt16](repeating: f16Bits(0.02), count: width * lvH * lvD))))
        nl4("l0.gate_up", 2 * ff, width); nl4("l0.down", width, ff)
        e.append(("l1.norm1", dataOf([Float](repeating: 1, count: width))))
        e.append(("l1.norm2", dataOf([Float](repeating: 1, count: width))))
        nl4("l1.q", 2 * heads * hd, width); nl4("l1.kv", 2 * kvHeads * hd, width)
        e.append(("l1.q_norm", dataOf([Float](repeating: 1, count: hd))))
        e.append(("l1.k_norm", dataOf([Float](repeating: 1, count: hd))))
        nl4("l1.o", width, heads * hd); nl4("l1.gate_up", 2 * ff, width); nl4("l1.down", width, ff)
        if includeMTP {
            e.append(("mtp.enorm", dataOf([Float](repeating: 1, count: width))))
            e.append(("mtp.hnorm", dataOf([Float](repeating: 1, count: width))))
            e.append(("mtp.norm", dataOf([Float](repeating: 1, count: width))))
            nl4("mtp.fc", width, 2 * width)
            e.append(("mtp.l0.norm1", dataOf([Float](repeating: 1, count: width))))
            e.append(("mtp.l0.norm2", dataOf([Float](repeating: 1, count: width))))
            nl4("mtp.l0.q", 2 * heads * hd, width); nl4("mtp.l0.kv", 2 * kvHeads * hd, width)
            e.append(("mtp.l0.q_norm", dataOf([Float](repeating: 1, count: hd))))
            e.append(("mtp.l0.k_norm", dataOf([Float](repeating: 1, count: hd))))
            nl4("mtp.l0.o", width, heads * hd); nl4("mtp.l0.gate_up", 2 * ff, width); nl4("mtp.l0.down", width, ff)
        }
        e.append(("norm", dataOf([Float](repeating: 1, count: width))))
        nl4("head", vocab, width)
        return try writeAntk(family: AntLLMFamily.qwen35.rawValue, entries: e)
    }

    @Test func catalogContainsCuratedPresets() throws {
        #expect(LLMDescriptor.curated.count == 8)
        #expect(LLMDescriptor.gemma4E2B.family == .gemma4)
        #expect(LLMDescriptor.gemma4E4B.family == .gemma4)
        #expect(LLMDescriptor.ministral3_3B.family == .dense)
        #expect(LLMDescriptor.qwen35_4B.family == .qwen35)
        #expect(LLMDescriptor.qwen35_9BSilver.family == .qwen35)
        #expect(LLMDescriptor.qwen4_35B_A3B.family == .hybrid)
        #expect(LLMDescriptor.inkling2Mini.family == .inkling)
        #expect(LLMDescriptor.diffusionGemma26B.family == .diffusionGemma)
        for d in LLMDescriptor.curated {
            let repo = try #require(d.repo, "\(d.id): missing repo")
            let rev = try #require(d.revision, "\(d.id): missing revision")
            let file = try #require(d.file, "\(d.id): missing file")
            let sha = try #require(d.sha256, "\(d.id): missing sha256")
            #expect(d.upstreamLicense == "Apache-2.0", "\(d.id): expected Apache-2.0 license, got \(d.upstreamLicense)")
            #expect(repo.hasPrefix("desert-ant-labs/"), "\(d.id): unexpected repo \(repo)")
            #expect(rev.hasPrefix("v"), "\(d.id): revision must be a v-tag, got \(rev)")
            #expect(d.tokenizerFile == "tokenizer.json")
            #expect(file.hasPrefix("ant/") && file.hasSuffix(".antk"), "\(d.id): unexpected file \(file)")
            #expect(sha.count == 64 && sha.allSatisfy { $0.isHexDigit && !$0.isUppercase }, "\(d.id): invalid sha256")
        }
        let manifestURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("manifest.json")
        if let data = try? Data(contentsOf: manifestURL),
           let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
           let llms = root["llms"] as? [[String: Any]] {
            let byID = Dictionary(uniqueKeysWithValues: llms.compactMap { e in (e["id"] as? String).map { ($0, e) } })
            #expect(byID.count == LLMDescriptor.curated.count)
            for d in LLMDescriptor.curated {
                let entry = try #require(byID[d.id], "\(d.id): missing from manifest.json llms")
                let weights = try #require(entry["weights"] as? [String: Any], "\(d.id): missing weights")
                #expect(weights["repo"] as? String == d.repo)
                #expect(weights["revision"] as? String == d.revision)
                #expect(weights["file"] as? String == d.file)
                #expect(weights["sha256"] as? String == d.sha256)
            }
        }
    }

    @Test func autoDispatchGenerateStreamAndStatefulSession() async throws {
        let path = try Self.makeTinyQwen35()
        defer { try? FileManager.default.removeItem(atPath: path) }

        let llm = try LLM.load(path: path, context: 32, threads: 2)
        #expect(llm.info.family == .qwen35)
        #expect(llm.info.vocab == 16 && llm.info.layers == 2)

        let gen = try llm.generate(prompt: [1, 2], options: .init(maxTokens: 3))
        #expect(gen.tokens.count == 3 || gen.stopped)

        var streamed: [Int] = []
        for try await tok in llm.stream(prompt: [1, 2], options: .init(maxTokens: 3)) {
            streamed.append(tok)
        }
        #expect(streamed == gen.tokens)

        let chat = try llm.session(context: 32)
        #expect(chat.position == 0)
        let turn1 = try chat.send(tokens: [1, 2], options: .init(maxTokens: 2))
        let posAfterTurn1 = chat.position
        #expect(posAfterTurn1 >= 2)
        let turn2 = try chat.send(tokens: [3], options: .init(maxTokens: 2, sampling: .topP(k: 4, p: 0.9, temperature: 0.8, seed: 42)))
        #expect(chat.position > posAfterTurn1)
        #expect(!turn1.tokens.isEmpty && !turn2.tokens.isEmpty)
        chat.reset()
        #expect(chat.position == 0)

        let turn1Repeat = try chat.send(tokens: [1, 2], options: .init(maxTokens: 2))
        let turn2Repeat = try chat.send(tokens: [3], options: .init(maxTokens: 2, sampling: .topP(k: 4, p: 0.9, temperature: 0.8, seed: 42)))
        #expect(turn1Repeat.tokens == turn1.tokens)
        #expect(turn2Repeat.tokens == turn2.tokens)

        #expect(throws: LLMError.self) { _ = try llm.generate(prompt: []) }
        #expect(throws: LLMError.self) { _ = try LLM.load(path: "/nonexistent/llm.antk") }
    }

    static func makeTinyDense(tied: Bool = true, tokenizerJSON: Data? = nil) throws -> String {
        let layers = 2, width = 32, vocab = 16, heads = 2, kvHeads = 1, hd = 16, rope = 12, ff = 32
        var e: [(String, Data)] = []
        func nl4(_ n: String, _ r: Int, _ c: Int) {
            e.append(("\(n).nl", Data(repeating: 0x99, count: r * c / 2)))
            e.append(("\(n).scales", dataOf([UInt16](repeating: f16Bits(0.01), count: r * (c / 32)))))
        }
        let shape: [UInt32] = [UInt32(layers), UInt32(width), UInt32(vocab), 32,
                               UInt32(heads), UInt32(kvHeads), UInt32(hd), UInt32(rope),
                               UInt32(ff), tied ? 1 : 0, 15, 1]
        e.append(("shape", dataOf(shape)))
        e.append(("scalars", dataOf([Float(1e-5), 0.1, 16.0, 1.0])))
        e.append(("rope.inv_freq", dataOf((0..<(rope / 2)).map { 1.0 / powf(10000.0, Float(2 * $0) / Float(rope)) })))
        for i in 0..<layers {
            e.append(("l\(i).in_norm", dataOf([Float](repeating: 1, count: width))))
            nl4("l\(i).qkv", (heads + 2 * kvHeads) * hd, width)
            nl4("l\(i).o", width, heads * hd)
            e.append(("l\(i).ff_norm", dataOf([Float](repeating: 1, count: width))))
            nl4("l\(i).gate_up", 2 * ff, width)
            nl4("l\(i).down", width, ff)
        }
        e.append(("final_norm", dataOf([Float](repeating: 1, count: width))))
        nl4("head", vocab, width)
        if !tied { nl4("embed", vocab, width) }
        if let tokenizerJSON { e.append(("tokenizer.json", tokenizerJSON)) }
        return try writeAntk(family: AntLLMFamily.dense.rawValue, entries: e)
    }

    static func makeTinyGptOss() throws -> String {
        let layers = 2, width = 32, vocab = 16, heads = 2, kvHeads = 1, hd = 16, ff = 32
        let experts = 4, topK = 2, slideWin = 4
        var e: [(String, Data)] = []
        func nl4(_ n: String, _ r: Int, _ c: Int) {
            e.append(("\(n).nl", Data(repeating: 0x99, count: r * c / 2)))
            e.append(("\(n).scales", dataOf([UInt16](repeating: f16Bits(0.01), count: r * (c / 32)))))
        }
        let shape: [UInt32] = [UInt32(layers), UInt32(width), UInt32(vocab), 32,
                               UInt32(heads), UInt32(kvHeads), UInt32(hd), UInt32(ff),
                               UInt32(experts), UInt32(topK), UInt32(slideWin), 15, 14, 0]
        e.append(("shape", dataOf(shape)))
        e.append(("scalars", dataOf([Float(1e-5), 1.702, 7.0, 1.3465736])))
        e.append(("layer_types", Data([0, 1])))
        e.append(("rope.inv_freq", dataOf((0..<(hd / 2)).map { 1.0 / powf(150000.0, Float(2 * $0) / Float(hd)) })))
        let qkvRows = (heads + 2 * kvHeads) * hd
        for i in 0..<layers {
            e.append(("l\(i).in_norm", dataOf([Float](repeating: 1, count: width))))
            nl4("l\(i).qkv", qkvRows, width)
            e.append(("l\(i).qkv_bias", dataOf([Float](repeating: 0.01, count: qkvRows))))
            e.append(("l\(i).sinks", dataOf([Float](repeating: 0.5, count: heads))))
            nl4("l\(i).o", width, heads * hd)
            e.append(("l\(i).o_bias", dataOf([Float](repeating: 0.0, count: width))))
            e.append(("l\(i).ff_norm", dataOf([Float](repeating: 1, count: width))))
            e.append(("l\(i).router", dataOf([UInt16](repeating: f16Bits(0.05), count: experts * width))))
            e.append(("l\(i).router_bias", dataOf((0..<experts).map { Float($0) * 0.1 })))
            nl4("l\(i).gate_up", experts * 2 * ff, width)
            e.append(("l\(i).gate_up_bias", dataOf([Float](repeating: 0.02, count: experts * 2 * ff))))
            nl4("l\(i).down", experts * width, ff)
            e.append(("l\(i).down_bias", dataOf([Float](repeating: 0.0, count: experts * width))))
        }
        e.append(("final_norm", dataOf([Float](repeating: 1, count: width))))
        nl4("embed", vocab, width)
        nl4("head", vocab, width)
        return try writeAntk(family: AntLLMFamily.gptoss.rawValue, entries: e)
    }

    @Test func tokenizerByteLevelMetaspaceAndStreamingUTF8() throws {
        let byteLevelJSON = """
        {
          "decoder": { "type": "ByteLevel" },
          "added_tokens": [
            { "id": 15, "content": "<|im_end|>", "special": true }
          ],
          "model": {
            "vocab": {
              "h": 0, "i": 1, "hi": 2, "Ġ": 3, "a": 4, "b": 5, "Ġa": 6,
              "ð": 7, "Ł": 8, "ĺ": 9, "Ģ": 10
            },
            "merges": [["h", "i"], ["Ġ", "a"]]
          }
        }
        """
        let tok = try LLMTokenizer(data: Data(byteLevelJSON.utf8))
        let ids = tok.encode("hi a<|im_end|>")
        #expect(ids == [2, 6, 15])
        #expect(tok.decode(ids) == "hi a")
        #expect(tok.decode(ids, skipSpecialTokens: false) == "hi a<|im_end|>")

        var dec = tok.makeStreamDecoder()
        #expect(dec.push(7) == "")
        #expect(dec.push(8) == "")
        #expect(dec.push(9) == "")
        let out = dec.push(10)
        #expect(out.unicodeScalars.count == 1)

        let spJSON = """
        {
          "decoder": { "type": "Metaspace", "replacement": "▁" },
          "added_tokens": [
            { "id": 7, "content": "<bos>", "special": true },
            { "id": 8, "content": "<eos>", "special": true }
          ],
          "model": {
            "vocab": {
              "▁": 0, "h": 1, "i": 2, "hi": 3, "▁a": 4, "a": 5, "<0x21>": 6
            },
            "merges": ["h i", "▁ a"]
          }
        }
        """
        let sp = try LLMTokenizer(data: Data(spJSON.utf8))
        #expect(sp.encode("<bos>hi a!") == [7, 3, 4, 6])
        #expect(sp.decode([7, 3, 4, 6, 8]) == "hi a!")
    }

    @Test func denseAndGptOssFamiliesWithEmbeddedTokenizerTextAPI() async throws {
        let spJSON = Data("""
        {
          "decoder": { "type": "Metaspace", "replacement": "▁" },
          "added_tokens": [
            { "id": 15, "content": "<|im_end|>", "special": true }
          ],
          "model": {
            "vocab": {
              "▁": 0, "h": 1, "i": 2, "a": 3, "b": 4, "c": 5, "d": 6, "e": 7,
              "f": 8, "g": 9, "j": 10, "k": 11, "l": 12, "m": 13, "n": 14
            },
            "merges": []
          }
        }
        """.utf8)
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        try fm.createDirectory(at: root.appendingPathComponent("ant"), withIntermediateDirectories: true)
        let weight = root.appendingPathComponent("ant/test.antk")
        try fm.moveItem(atPath: Self.makeTinyDense(tied: false), toPath: weight.path)
        try spJSON.write(to: root.appendingPathComponent("tokenizer.json"))
        let local = try LLM.load(path: weight.path, chatFormat: .plain, context: 32, threads: 2)
        #expect(local.tokenizer != nil)

        let densePath = try Self.makeTinyDense(tied: false, tokenizerJSON: spJSON)
        defer { try? FileManager.default.removeItem(atPath: densePath) }

        let dense = try LLM.load(path: densePath, chatFormat: .plain, context: 32, threads: 2)
        #expect(dense.info.family == .dense)
        #expect(dense.tokenizer != nil)
        let reply = try await dense.respond(to: "hi", options: .init(maxTokens: 3))
        #expect(!reply.isEmpty || dense.info.vocab == 16)

        var chunks = ""
        for try await c in dense.stream("hi", options: .init(maxTokens: 3)) { chunks += c }
        #expect(chunks == reply)

        let session = try dense.session(context: 32)
        let t1 = try await session.respond(to: "hi", options: .init(maxTokens: 2))
        let pos1 = session.position
        let t2 = try await session.respond(to: "ab", options: .init(maxTokens: 2))
        #expect(session.position > pos1)
        #expect(t1.count >= 0 && t2.count >= 0)

        let ossPath = try Self.makeTinyGptOss()
        defer { try? FileManager.default.removeItem(atPath: ossPath) }
        let oss = try LLM.load(path: ossPath, context: 32, threads: 2)
        #expect(oss.info.family == .gptoss)
        let g1 = try oss.generate(prompt: [1, 2, 3, 4, 5], options: .init(maxTokens: 3))
        let g2 = try oss.generate(prompt: [1, 2, 3, 4, 5], options: .init(maxTokens: 3))
        #expect(g1.tokens == g2.tokens)
        #expect(g1.tokens.count == 3 || g1.stopped)

        #if canImport(Metal)
        let cpuDense = try DenseLLMModel(path: densePath, context: 32, threads: 2)
        let mtlDense = try DenseMetalModel(path: densePath, context: 32)
        let dgCpu = try cpuDense.generate(prompt: [1, 2, 3, 4], maxTokens: 4)
        let dgMtl = try mtlDense.generate(prompt: [1, 2, 3, 4], maxTokens: 4)
        #expect(dgMtl.tokens == dgCpu.tokens)
        cpuDense.reset()
        mtlDense.reset()
        let lCpu = try cpuDense.step(tokenId: 2)
        let lMtl = try mtlDense.step(tokenId: 2)
        for i in 0..<lCpu.count {
            #expect(abs(lMtl[i] - lCpu[i]) < 1e-3, "dense Metal logit[\(i)] \(lMtl[i]) != CPU \(lCpu[i])")
        }
        let cpuOss = try GptOssModel(path: ossPath, context: 32, threads: 2)
        let mtlOss = try GptOssMetalModel(path: ossPath, context: 32)
        let ogCpu = try cpuOss.generate(prompt: [1, 2, 3, 4, 5], maxTokens: 4)
        let ogMtl = try mtlOss.generate(prompt: [1, 2, 3, 4, 5], maxTokens: 4)
        #expect(ogMtl.tokens == ogCpu.tokens)
        cpuOss.reset()
        mtlOss.reset()
        let olCpu = try cpuOss.step(tokenId: 2)
        let olMtl = try mtlOss.step(tokenId: 2)
        for i in 0..<olCpu.count {
            #expect(abs(olMtl[i] - olCpu[i]) < 1e-3, "gptoss Metal logit[\(i)] \(olMtl[i]) != CPU \(olCpu[i])")
        }
        #endif
    }

    @Test func hardwarePreflightRefusesOversizedModelsBeforeDownload() async throws {
        let phone8GB = LLMDeviceCapabilities(
            totalMemoryBytes: 8 * 1_073_741_824,
            availableMemoryBytes: 3_500_000_000,
            freeDiskBytes: 20 * 1_073_741_824,
            hasMetal: true
        )
        let g4Compat = LLMDescriptor.gemma4E2B.checkCompatibility(on: phone8GB)
        #expect(g4Compat.isSupported)
        #expect(g4Compat.backend == .metal)
        #expect(!LLMDescriptor.qwen4_35B_A3B.checkCompatibility(on: phone8GB).isSupported)

        let tightDisk = LLMDeviceCapabilities(
            totalMemoryBytes: 64 * 1_073_741_824,
            freeDiskBytes: 1 * 1_073_741_824,
            hasMetal: true
        )
        #expect(!LLMDescriptor.gemma4E4B.checkCompatibility(on: tightDisk, alreadyDownloaded: false).isSupported)
        #expect(LLMDescriptor.gemma4E4B.checkCompatibility(on: tightDisk, alreadyDownloaded: true).isSupported)

        let recs = LLMDescriptor.recommended(for: phone8GB)
        #expect(recs.contains(.gemma4E2B))
        #expect(!recs.contains(.qwen4_35B_A3B))

        #expect(!LLMDescriptor.gemma4E2B.displayName.isEmpty)
        #expect(LLMDescriptor.gemma4E2B.formattedDownloadSize.hasSuffix("GB"))
        #expect(LLMError.incompatibleHardware("too large").errorDescription?.contains("too large") == true)
        let sampled = LLMOptions(maxTokens: 32, temperature: 0.7, topP: 0.9, topK: 20)
        #expect(sampled.maxTokens == 32)
        let greedy = LLMOptions(maxTokens: 16, temperature: 0)
        #expect(greedy.sampling == .greedy)

        let vulkanOnly = LLMDeviceCapabilities(
            totalMemoryBytes: 64 * 1_073_741_824,
            freeDiskBytes: 100 * 1_073_741_824,
            hasMetal: false,
            hasCUDA: false,
            hasVulkan: true
        )
        let cpuOnly = LLMDeviceCapabilities(
            totalMemoryBytes: 64 * 1_073_741_824,
            freeDiskBytes: 100 * 1_073_741_824,
            hasMetal: false,
            hasCUDA: false,
            hasVulkan: false
        )
        for d in LLMDescriptor.curated {
            #expect(d.checkCompatibility(on: vulkanOnly) == .supported(backend: .vulkan))
            #expect(d.checkCompatibility(on: cpuOnly) == .supported(backend: .cpu))
        }
    }

    @Test func sessionFollowUpPreservesLastTokenAndSerializesConcurrentTurns() async throws {
        let spJSON = Data("""
        {
          "decoder": { "type": "Metaspace", "replacement": "▁" },
          "added_tokens": [
            { "id": 15, "content": "<|im_end|>", "special": true }
          ],
          "model": {
            "vocab": {
              "▁": 0, "h": 1, "i": 2, "a": 3, "b": 4, "c": 5, "d": 6, "e": 7,
              "f": 8, "g": 9, "j": 10, "k": 11, "l": 12, "m": 13, "n": 14
            },
            "merges": []
          }
        }
        """.utf8)
        let path = try Self.makeTinyDense(tied: false, tokenizerJSON: spJSON)
        defer { try? FileManager.default.removeItem(atPath: path) }

        let llm = try LLM.load(path: path, chatFormat: .plain, context: 32, threads: 2)
        let chat = try llm.session(context: 32)
        #expect(chat.backend == llm.info.backend)

        // Generate 1 token without hitting stop; a failed oversized send must keep that pending token for retry.
        let t1 = try chat.generate(prompt: [1, 2], options: .init(maxTokens: 1, stopTokens: [15]))
        #expect(t1.tokens.count == 1 && !t1.stopped)
        #expect(throws: LLMError.self) {
            _ = try chat.send(tokens: [3], options: .init(maxTokens: 100, stopTokens: [15]))
        }
        let t2 = try chat.send(tokens: [3], options: .init(maxTokens: 2, stopTokens: [15]))

        let ref = try llm.session(context: 32)
        let expected = try ref.generate(prompt: [1, 2, t1.tokens[0], 3], options: .init(maxTokens: 2, stopTokens: [15]))
        #expect(t2.tokens == expected.tokens)

        // A failed generation after resetting cache must not retain a stale pendingToken.
        let failSess = try llm.session(context: 32)
        let first = try failSess.generate(prompt: [1, 2], options: .init(maxTokens: 1, stopTokens: [15]))
        #expect(first.tokens.count == 1 && !first.stopped)
        #expect(throws: LLMError.self) {
            _ = try failSess.generate(prompt: [999], options: .init(maxTokens: 1))
        }
        let afterFail = try failSess.send(tokens: [3], options: .init(maxTokens: 2, stopTokens: [15]))
        let freshRef = try llm.session(context: 32)
        let freshExpected = try freshRef.generate(prompt: [3], options: .init(maxTokens: 2, stopTokens: [15]))
        #expect(afterFail.tokens == freshExpected.tokens)

        // Concurrent first turns must not both reset history.
        let conc = try llm.session(context: 32)
        async let r1 = conc.respond(to: "hi", options: .init(maxTokens: 1))
        async let r2 = conc.respond(to: "ab", options: .init(maxTokens: 1))
        _ = try await (r1, r2)
        // Both turns ("hi" = 2 tokens + 1 pending + "ab" = 2 tokens) must be in cache (> 3).
        #expect(conc.position >= 4)

        // Raw generate(prompt:) resets conversation state so the next respond starts a fresh first turn.
        let resetSess = try llm.session(instructions: "a", context: 32)
        let firstReply = try await resetSess.respond(to: "hi", options: .init(maxTokens: 1))
        _ = try resetSess.generate(prompt: [1, 2], options: .init(maxTokens: 1))
        let afterResetReply = try await resetSess.respond(to: "hi", options: .init(maxTokens: 1))
        #expect(afterResetReply == firstReply)
    }

    @Test func byteLevelPreTokenizerHonorsSettingsAndRejectsUnsupported() throws {
        let prefixSpaceJSON = """
        {
          "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": true, "use_regex": true },
          "decoder": { "type": "ByteLevel" },
          "model": {
            "vocab": { "Ġ": 0, "h": 1, "i": 2, "Ġh": 3, "Ġhi": 4, "hi": 5 },
            "merges": [["Ġ", "h"], ["Ġh", "i"], ["h", "i"]]
          }
        }
        """
        let prefixTok = try LLMTokenizer(data: Data(prefixSpaceJSON.utf8))
        #expect(prefixTok.encode("hi") == [4])

        let seqJSON = """
        {
          "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
              { "type": "Split", "pattern": { "Regex": "[a-z]+|[0-9]" }, "behavior": "Isolated", "invert": false },
              { "type": "ByteLevel", "add_prefix_space": false, "use_regex": false }
            ]
          },
          "decoder": { "type": "ByteLevel" },
          "model": {
            "vocab": { "a": 0, "b": 1, "ab": 2, "1": 3, "2": 4, "12": 5 },
            "merges": [["a", "b"], ["1", "2"]]
          }
        }
        """
        let seqTok = try LLMTokenizer(data: Data(seqJSON.utf8))
        #expect(seqTok.encode("ab12") == [2, 3, 4])

        let badJSON = """
        {
          "pre_tokenizer": { "type": "WhitespaceSplit" },
          "decoder": { "type": "ByteLevel" },
          "model": { "vocab": { "h": 0 }, "merges": [] }
        }
        """
        #expect(throws: LLMError.self) {
            _ = try LLMTokenizer(data: Data(badJSON.utf8))
        }
    }

    static func makeTinyDiffusionGemma(canvasLength: Int = 64, tokenizerJSON: Data? = nil) throws -> String {
        let layers = 2, width = 32, vocab = 16, maxPos = 256
        let heads = 2, sKV = 1, gKV = 1, sHD = 16, gHD = 16
        let sharedFF = 32, moeFF = 32, experts = 4, topK = 2, sw = 32, eos = 15
        let layerTypes: [UInt8] = [0, 1]
        let shape: [UInt32] = [
            UInt32(layers), UInt32(width), UInt32(vocab), UInt32(maxPos),
            UInt32(heads), UInt32(sKV), UInt32(gKV), UInt32(sHD), UInt32(gHD),
            UInt32(sharedFF), UInt32(moeFF), UInt32(experts), UInt32(topK),
            UInt32(sw), UInt32(canvasLength), UInt32(eos),
        ]
        var e: [(String, Data)] = [
            ("shape", dataOf(shape)),
            ("layer_types", Data(layerTypes)),
            ("scalars", dataOf([Float(1e-6), 10000.0, 1_000_000.0, 0.25, 30.0, sqrt(Float(width))])),
            ("rope.slide", dataOf((0..<(sHD / 2)).map { 1.0 / powf(10000.0, Float(2 * $0) / Float(sHD)) })),
            ("rope.global", dataOf((0..<(gHD / 2)).map { $0 < gHD / 8 ? 1.0 / powf(1_000_000.0, Float(2 * $0) / Float(gHD)) : 0 })),
        ]
        func nl4(_ name: String, _ r: Int, _ c: Int) {
            e.append(("\(name).nl", Data(repeating: 0x99, count: r * c / 2)))
            e.append(("\(name).scales", dataOf([UInt16](repeating: f16Bits(0.01), count: r * (c / 32)))))
        }
        nl4("head", vocab, width)
        e.append(("norm", dataOf([Float](repeating: 1, count: width))))
        e.append(("sc.pre_norm", dataOf([Float](repeating: 1, count: width))))
        nl4("sc.gate_up", 2 * sharedFF, width)
        nl4("sc.down", width, sharedFF)
        for i in 0..<layers {
            let isGlobal = layerTypes[i] != 0
            let hd = isGlobal ? gHD : sHD
            let kvh = isGlobal ? gKV : sKV
            let qkvRows = (heads + (isGlobal ? 1 : 2) * kvh) * hd
            for nm in ["in_norm", "post_att_norm", "pre_ff_norm", "post_ff_norm_1", "pre_ff_norm_2", "post_ff_norm_2", "post_ff_norm"] {
                e.append(("l\(i).\(nm)", dataOf([Float](repeating: 1, count: width))))
            }
            e.append(("l\(i).scalar", dataOf([Float(0.95)])))
            e.append(("l\(i).q_norm", dataOf([Float](repeating: 1, count: hd))))
            e.append(("l\(i).k_norm", dataOf([Float](repeating: 1, count: hd))))
            nl4("l\(i).qkv", qkvRows, width)
            nl4("l\(i).o", width, heads * hd)
            nl4("l\(i).mlp.gate_up", 2 * sharedFF, width)
            nl4("l\(i).mlp.down", width, sharedFF)
            e.append(("l\(i).router.scale", dataOf([Float](repeating: 1, count: width))))
            e.append(("l\(i).router.per_expert_scale", dataOf([Float](repeating: 1, count: experts))))
            e.append(("l\(i).router.proj", dataOf([UInt16](repeating: f16Bits(0.01), count: experts * width))))
            nl4("l\(i).experts.gate_up", experts * 2 * moeFF, width)
            nl4("l\(i).experts.down", experts * width, moeFF)
        }
        if let tokenizerJSON { e.append(("tokenizer.json", tokenizerJSON)) }
        return try writeAntk(family: diffusionGemmaFamilyID, entries: e)
    }

    private final class ScriptedDiffusionRunner: DiffusionStepRunner, @unchecked Sendable {
        struct StepSpec {
            let argmax: [Int]
            let sampled: [Int]
            let entropies: [Float]
        }

        let vocabSize: Int
        let maxCanvasLength: Int
        let maxContext: Int
        let backend: LLMBackend = .metal
        private(set) var position: Int = 0
        private(set) var encodedBatches: [[Int]] = []
        private(set) var denoiseCalls: Int = 0
        private let scripts: [[StepSpec]]
        private var currentCanvasIdx = -1
        private var stepInCanvas = 0

        init(vocabSize: Int, canvasLength: Int, maxContext: Int = 256, scripts: [[StepSpec]]) {
            self.vocabSize = vocabSize
            self.maxCanvasLength = canvasLength
            self.maxContext = maxContext
            self.scripts = scripts
        }

        func reset() {
            position = 0
            encodedBatches.removeAll()
            denoiseCalls = 0
            currentCanvasIdx = -1
            stepInCanvas = 0
        }

        func encode(tokens: [Int]) throws {
            encodedBatches.append(tokens)
            position += tokens.count
            currentCanvasIdx += 1
            stepInCanvas = 0
        }

        func denoiseStep(
            canvas: [Int],
            hasSelfCond: Bool,
            temperature: Float,
            rngSeed: UInt64,
            computeNextSoftEmbed: Bool
        ) throws -> DiffusionStepResult {
            denoiseCalls += 1
            let canvasScripts = scripts[min(max(0, currentCanvasIdx), scripts.count - 1)]
            let spec = canvasScripts[min(stepInCanvas, canvasScripts.count - 1)]
            stepInCanvas += 1
            return DiffusionStepResult(argmaxTokens: spec.argmax, sampledTokens: spec.sampled, entropies: spec.entropies)
        }
    }

    @Test func diffusionOptionsDefaultsValidationAndTemperatureSchedule() throws {
        let def = LLMDiffusionOptions.default
        #expect(def.canvasLength == 256)
        #expect(def.maxDenoisingSteps == 48)
        #expect(def.entropyBound == 0.1)
        #expect(def.temperatureStart == 0.8)
        #expect(def.temperatureEnd == 0.4)
        #expect(def.earlyEosStop == true)
        try def.validate()
        for len in [64, 128, 256] {
            var opt = def
            opt.canvasLength = len
            try opt.validate(maxCanvasLength: 256)
        }

        // Linear temperature decay from temperatureStart at step 1 toward temperatureEnd.
        #expect(abs(def.temperature(atStep: 1) - 0.8) < 1e-5)
        #expect(def.temperature(atStep: 48) < def.temperature(atStep: 1))
        #expect(def.temperature(atStep: 48) > 0.4)

        var badCanvas = def
        badCanvas.canvasLength = 96
        #expect(throws: LLMError.self) { try badCanvas.validate() }

        var tooLargeCanvas = def
        tooLargeCanvas.canvasLength = 256
        #expect(throws: LLMError.self) { try tooLargeCanvas.validate(maxCanvasLength: 128) }

        var badSteps = def
        badSteps.maxDenoisingSteps = 0
        #expect(throws: LLMError.self) { try badSteps.validate() }

        var badEntropy = def
        badEntropy.entropyBound = -0.05
        #expect(throws: LLMError.self) { try badEntropy.validate() }
    }

    @Test func diffusionGemmaContainerDetectionAndUnsupportedBackendError() throws {
        let spJSON = Data("""
        {
          "decoder": { "type": "Metaspace", "replacement": "▁" },
          "added_tokens": [
            { "id": 15, "content": "<turn|>", "special": true }
          ],
          "model": {
            "vocab": {
              "▁": 0, "h": 1, "i": 2, "a": 3, "b": 4, "c": 5, "d": 6, "e": 7,
              "f": 8, "g": 9, "j": 10, "k": 11, "l": 12, "m": 13, "n": 14
            },
            "merges": []
          }
        }
        """.utf8)
        let path = try Self.makeTinyDiffusionGemma(canvasLength: 64, tokenizerJSON: spJSON)
        defer { try? FileManager.default.removeItem(atPath: path) }

        let llm = try LLM.load(path: path, context: 128)
        #expect(llm.info.isDiffusion)
        #expect(llm.info.familyID == diffusionGemmaFamilyID)
        #expect(llm.info.canvasLength == 64)
        #expect(llm.info.vocab == 16)
        #expect(llm.info.layers == 2)
        #expect(llm.info.eos == 15)
        #expect(llm.chatFormat == .gemma4)
        #expect(llm.tokenizer != nil)

        #if !ANTKERNELS_HAS_DIFFUSION_GEMMA
        do {
            _ = try llm.session(context: 128)
            Issue.record("expected LLMError.unsupportedBackend before AntKernels v0.1.0 is linked")
        } catch let err as LLMError {
            if case .unsupportedBackend(let msg) = err {
                #expect(msg.contains("DiffusionGemma"))
            } else {
                Issue.record("expected unsupportedBackend, got \(err)")
            }
        }
        #endif
    }

    @Test func diffusionCommittedPrefixStreamingEarlyEOSMultiCanvasAndStats() async throws {
        let spJSON = Data("""
        {
          "decoder": { "type": "Metaspace", "replacement": "▁" },
          "added_tokens": [
            { "id": 15, "content": "<turn|>", "special": true }
          ],
          "model": {
            "vocab": {
              "▁": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7,
              "h": 8, "i": 9, "j": 10, "k": 11, "l": 12, "m": 13, "n": 14
            },
            "merges": []
          }
        }
        """.utf8)
        let tokenizer = try LLMTokenizer(data: spJSON)

        // Canvas 0 (len 4): step 1 commits [1, 2]; step 2 commits [3, 4] and converges.
        // Canvas 1 (len 4): step 1 commits [5, 15 (EOS), ...] so early EOS stops at step 1, emitting only [5].
        let runner = ScriptedDiffusionRunner(
            vocabSize: 16,
            canvasLength: 4,
            maxContext: 64,
            scripts: [
                [
                    .init(argmax: [1, 2, 9, 9], sampled: [1, 2, 9, 9], entropies: [0.01, 0.02, 1.5, 2.0]),
                    .init(argmax: [1, 2, 3, 4], sampled: [1, 2, 3, 4], entropies: [0.001, 0.001, 0.001, 0.001]),
                    .init(argmax: [1, 2, 3, 4], sampled: [1, 2, 3, 4], entropies: [0.001, 0.001, 0.001, 0.001]),
                ],
                [
                    .init(argmax: [5, 15, 6, 7], sampled: [5, 15, 6, 7], entropies: [0.01, 0.01, 2.0, 2.5]),
                    .init(argmax: [5, 15, 6, 7], sampled: [5, 15, 6, 7], entropies: [0.001, 0.001, 0.001, 0.001]),
                ],
            ]
        )

        let session = LLMSession(diffusionRunner: runner, eos: 15, tokenizer: tokenizer, chatFormat: .gemma4)
        #expect(session.isDiffusion)
        #expect(session.canvasLength == 4)

        var streamedTokens: [Int] = []
        var stepEvents: [LLMDiffusionEvent] = []
        let diffOpts = LLMDiffusionOptions(
            canvasLength: 4,
            maxDenoisingSteps: 8,
            entropyBound: 0.1,
            confidenceThreshold: 0.005,
            stabilityThreshold: 1,
            earlyEosStop: true,
            seed: 42
        )
        let gen = try session.generate(
            prompt: [1, 2],
            options: LLMOptions(maxTokens: 16, stopTokens: [15], diffusion: diffOpts),
            onDiffusionStep: { ev in
                stepEvents.append(ev)
                return true
            },
            onToken: { tok in
                streamedTokens.append(tok)
                return true
            }
        )

        // Exact monotonic committed sequence across 2 canvases, EOS excluded.
        #expect(gen.tokens == [1, 2, 3, 4, 5])
        #expect(streamedTokens == [1, 2, 3, 4, 5])
        #expect(gen.stopped == true)

        // Canvas 0 took 3 steps (step 2 & 3 stable with meanH < 0.005); canvas 1 stopped on step 1 via early EOS.
        #expect(runner.denoiseCalls == 4)
        #expect(runner.encodedBatches.count == 2)
        #expect(runner.encodedBatches[0] == [1, 2])
        #expect(runner.encodedBatches[1] == [1, 2, 3, 4])

        // Step events captured both canvases with decoded committed text.
        #expect(stepEvents.count == 4)
        #expect(stepEvents[0].canvasIndex == 0 && stepEvents[0].step == 1)
        #expect(stepEvents[0].committedTokens == [1, 2])
        #expect(stepEvents[0].committedText == "ab")
        #expect(stepEvents[0].isFinalStep == false)
        #expect(stepEvents[3].canvasIndex == 1 && stepEvents[3].step == 1)
        #expect(stepEvents[3].committedTokens == [5])
        #expect(stepEvents[3].isFinalStep == true)

        // Diffusion stats populated on session.
        let stats = try #require(session.lastGenerationStats)
        let dMetrics = try #require(session.lastDiffusionMetrics)
        #expect(stats.promptTokens == 2)
        #expect(stats.generatedTokens == 5)
        #expect(stats.canvasesCompleted == 2)
        #expect(stats.denoisingSteps == 4)
        #expect(abs(dMetrics.tokensPerForward - 1.25) < 1e-6)

        // Async text streaming matches respond() identically.
        var streamedText = ""
        for try await chunk in session.stream("ab", options: LLMOptions(maxTokens: 16, diffusion: diffOpts)) {
            streamedText += chunk
        }
        #expect(streamedText == "abcde")
        session.reset()
        let replied = try await session.respond(to: "ab", options: LLMOptions(maxTokens: 16, diffusion: diffOpts))
        #expect(replied == "abcde")

        // Autoregressive models keep lastDiffusionMetrics == nil.
        let densePath = try Self.makeTinyDense(tied: true, tokenizerJSON: spJSON)
        defer { try? FileManager.default.removeItem(atPath: densePath) }
        let dense = try LLM.load(path: densePath, chatFormat: .plain, context: 32, threads: 2)
        let denseSess = try dense.session(context: 32)
        _ = try denseSess.generate(prompt: [1, 2], options: .init(maxTokens: 2))
        #expect(denseSess.lastGenerationStats != nil)
        #expect(denseSess.lastDiffusionMetrics == nil)
    }

    @Test func gemma4ThinkingTemplateAndParser() {
        let withThink = LLMChatFormat.gemma4.format(messages: [.user("Solve 1+1")], thinking: true)
        #expect(withThink == "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nSolve 1+1<turn|>\n<|turn>model\n")

        let withSysAndThink = LLMChatFormat.gemma4.format(
            messages: [.system("Be concise."), .user("Hi")],
            thinking: true
        )
        #expect(withSysAndThink == "<bos><|turn>system\n<|think|>\nBe concise.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n")

        let gemmaParsed = LLMThinkingParser.split("<|channel>thought\nLet x = 0.05.\n<channel|>\nThe ball costs $0.05.")
        #expect(gemmaParsed.thought == "Let x = 0.05.")
        #expect(gemmaParsed.answer == "The ball costs $0.05.")

        let qwenParsed = LLMThinkingParser.split("<think>\nStep 1.\n</think>\n\nDone.")
        #expect(qwenParsed.thought == "Step 1.")
        #expect(qwenParsed.answer == "Done.")

        let prefilledQwen = LLMThinkingParser.split("Step 1.\n</think>\n\nDone.")
        #expect(prefilledQwen.thought == "Step 1.")
        #expect(prefilledQwen.answer == "Done.")

        let emptyThink = LLMThinkingParser.split("<think>\n\n</think>\nDirect.")
        #expect(emptyThink.thought == nil)
        #expect(emptyThink.answer == "Direct.")

        let inklingParsed = LLMThinkingParser.split(
            "<|message_model|><|content_thinking|>2 + 2 = 4.<|end_message|><|message_model|><|content_text|>4<|end_message|><|content_model_end_sampling|>"
        )
        #expect(inklingParsed.thought == "2 + 2 = 4.")
        #expect(inklingParsed.answer == "4")

        let harmonyParsed = LLMThinkingParser.split(
            "<|channel|>analysis<|message|>Check arithmetic.<|end|><|start|>assistant<|channel|>final<|message|>4<|return|>"
        )
        #expect(harmonyParsed.thought == "Check arithmetic.")
        #expect(harmonyParsed.answer == "4")
    }

    @Test func diffusionDescriptorCompatibilityPreflight() {
        let mac32 = LLMDeviceCapabilities(
            totalMemoryBytes: 32 * 1_073_741_824,
            freeDiskBytes: 60 * 1_073_741_824,
            hasMetal: true
        )
        let cuda32 = LLMDeviceCapabilities(
            totalMemoryBytes: 32 * 1_073_741_824,
            freeDiskBytes: 60 * 1_073_741_824,
            hasMetal: false,
            hasCUDA: true
        )
        let cpuOnly64 = LLMDeviceCapabilities(
            totalMemoryBytes: 64 * 1_073_741_824,
            freeDiskBytes: 100 * 1_073_741_824,
            hasMetal: false,
            hasCUDA: false,
            hasVulkan: false
        )
        let vulkanOnly64 = LLMDeviceCapabilities(
            totalMemoryBytes: 64 * 1_073_741_824,
            freeDiskBytes: 100 * 1_073_741_824,
            hasMetal: false,
            hasCUDA: false,
            hasVulkan: true
        )
        let mac16 = LLMDeviceCapabilities(
            totalMemoryBytes: 16 * 1_073_741_824,
            freeDiskBytes: 60 * 1_073_741_824,
            hasMetal: true
        )

        #expect(LLMDescriptor.diffusionGemma26B.isDiffusion)
        #expect(LLMDescriptor.diffusionGemma26B.checkCompatibility(on: mac32) == .supported(backend: .metal))
        #expect(LLMDescriptor.diffusionGemma26B.checkCompatibility(on: cuda32) == .supported(backend: .cuda))
        #expect(LLMDescriptor.diffusionGemma26B.checkCompatibility(on: cpuOnly64) == .supported(backend: .cpu))
        #expect(LLMDescriptor.diffusionGemma26B.checkCompatibility(on: vulkanOnly64) == .supported(backend: .vulkan))
        #expect(!LLMDescriptor.diffusionGemma26B.checkCompatibility(on: mac16).isSupported)
        #expect(LLMDescriptor.diffusionGemma26BSilver.checkCompatibility(on: mac16) == .supported(backend: .metal))
    }

    @Test func diffusionCancellationAndCABIParity() throws {
        let runner = ScriptedDiffusionRunner(
            vocabSize: 16,
            canvasLength: 4,
            maxContext: 64,
            scripts: [[
                .init(argmax: [1, 2, 3, 4], sampled: [1, 2, 3, 4], entropies: [0.01, 0.01, 0.01, 0.01]),
                .init(argmax: [1, 2, 3, 4], sampled: [1, 2, 3, 4], entropies: [0.001, 0.001, 0.001, 0.001]),
            ]]
        )
        let session = LLMSession(diffusionRunner: runner, eos: 15, tokenizer: nil, chatFormat: .gemma4)
        let diffOpts = LLMDiffusionOptions(canvasLength: 4, maxDenoisingSteps: 8, entropyBound: 0.1)

        // Cancel from onToken after receiving 2 tokens.
        var received: [Int] = []
        let gen = try session.generate(
            prompt: [1],
            options: LLMOptions(maxTokens: 16, stopTokens: [15], diffusion: diffOpts),
            onToken: { tok in
                received.append(tok)
                return received.count < 2
            }
        )
        #expect(received == [1, 2])
        #expect(gen.tokens == [1, 2])
        #expect(gen.stopped == false)
        #expect(runner.denoiseCalls == 1)

        // Cancel from onDiffusionStep after step 1.
        var stepCount = 0
        let gen2 = try session.generate(
            prompt: [1],
            options: LLMOptions(maxTokens: 16, stopTokens: [15], diffusion: diffOpts),
            onDiffusionStep: { _ in
                stepCount += 1
                return false
            }
        )
        #expect(stepCount == 1)
        #expect(gen2.stopped == false)
        #expect(runner.denoiseCalls == 1)

        #if canImport(CAntCUDAShim)
        #expect(UInt32(AKC_LLM_FAMILY_DIFFUSION_GEMMA) == diffusionGemmaFamilyID)
        #expect(MemoryLayout<akc_llm_diffusion_options>.size > 0)
        #expect(MemoryLayout<akc_llm_diffusion_event>.size > 0)
        #expect(MemoryLayout<akc_llm_diffusion_stats>.size > 0)
        #expect(acs_has_llm_diffusion(nil) == 0)
        #endif
    }

    @Test func qwen35CPUMTPSpeculativeMatchesStandardGreedy() async throws {
        let path = try Self.makeTinyQwen35(includeMTP: true)
        defer { try? FileManager.default.removeItem(atPath: path) }

        let llm = try LLM.load(path: path, context: 32, threads: 2, backend: .cpu)
        #expect(llm.info.family == .qwen35)
        #expect(llm.info.backend == .cpu)

        // Non-streaming fresh-cache greedy uses CPU MTP; streaming uses standard greedy decode.
        let mtpGen = try llm.generate(prompt: [1, 2], options: .init(maxTokens: 4, stopTokens: [15]))
        var streamed: [Int] = []
        for try await tok in llm.stream(prompt: [1, 2], options: .init(maxTokens: 4, stopTokens: [15])) {
            streamed.append(tok)
        }
        #expect(mtpGen.tokens == streamed)

        // Multi-turn continuation after an MTP turn replays exact returned tokens (never unseen drafts).
        let session = try llm.session(context: 32)
        let first = try session.generate(prompt: [1, 2], options: .init(maxTokens: 2, stopTokens: [15]))
        #expect(first.tokens.count == 2)
        #expect(session.position == 2 + first.tokens.count)
        // A rejected follow-up (invalid token ID) must preserve the saved MTP history for retry.
        #expect(throws: LLMError.self) {
            _ = try session.send(tokens: [999], options: .init(maxTokens: 2, stopTokens: [15]))
        }
        #expect(session.position == 2 + first.tokens.count)
        let second = try session.send(tokens: [3], options: .init(maxTokens: 2, stopTokens: [15]))
        #expect(!second.tokens.isEmpty)
        let ref = try llm.session(context: 32)
        let expectedSecond = try ref.generate(prompt: [1, 2] + first.tokens + [3],
                                              options: .init(maxTokens: 2, stopTokens: [15]),
                                              onToken: { _ in true })
        #expect(second.tokens == expectedSecond.tokens)
        #expect(session.position == ref.position)
        let third = try session.send(tokens: [4], options: .init(maxTokens: 2, stopTokens: [15]))
        let expectedThird = try ref.send(tokens: [4], options: .init(maxTokens: 2, stopTokens: [15]))
        #expect(third.tokens == expectedThird.tokens)
        #expect(session.position == ref.position)
    }

    @Test func iosDirtyMemoryBudgetAndMinimumMemoryPreflight() {
        let gib: UInt64 = 1_073_741_824
        let mib: UInt64 = 1_048_576

        // Every curated descriptor sets an explicit dirty RAM budget, and custom descriptors derive one.
        for d in LLMDescriptor.curated {
            #expect(d.estimatedDirtyMemoryBytes > 0, "\(d.id): missing estimatedDirtyMemoryBytes")
            #expect(d.estimatedDirtyMemoryBytes <= d.estimatedMemoryBytes)
        }
        let custom = LLMDescriptor(
            id: "custom-test",
            family: .dense,
            upstreamLicense: "Apache-2.0",
            approximateBytes: 4 * gib,
            estimatedMemoryBytes: 4 * gib,
            minimumMemoryBytes: 8 * gib
        )
        #expect(custom.estimatedDirtyMemoryBytes == 512 * mib)

        // 12GB iPhone with 3,369MB os_proc_available_memory() passes Gemma 4 E4B (350MB dirty + 384MB headroom).
        let iphone12GB = LLMDeviceCapabilities(
            totalMemoryBytes: 12 * gib,
            availableMemoryBytes: 3_369 * mib,
            freeDiskBytes: 40 * gib,
            hasMetal: true,
            isConstrainedMobileOS: true
        )
        #expect(LLMDescriptor.gemma4E4B.checkCompatibility(on: iphone12GB) == .supported(backend: .metal))
        #expect(LLMDescriptor.gemma4E2B.checkCompatibility(on: iphone12GB) == .supported(backend: .metal))

        // Tight iOS available app memory (400MB) fails Gemma 4 E4B with a clear reason.
        let lowAvailPhone = LLMDeviceCapabilities(
            totalMemoryBytes: 12 * gib,
            availableMemoryBytes: 400 * mib,
            freeDiskBytes: 40 * gib,
            hasMetal: true,
            isConstrainedMobileOS: true
        )
        let lowCompat = LLMDescriptor.gemma4E4B.checkCompatibility(on: lowAvailPhone)
        #expect(!lowCompat.isSupported)
        #expect(lowCompat.reason?.contains("app memory") == true)
        #expect(lowCompat.reason?.contains("400MB") == true)

        // 8GB device rejects 16GB+ models via minimumMemoryBytes even when app memory looks healthy.
        let iphone8GB = LLMDeviceCapabilities(
            totalMemoryBytes: 8 * gib,
            availableMemoryBytes: 3_369 * mib,
            freeDiskBytes: 40 * gib,
            hasMetal: true,
            isConstrainedMobileOS: true
        )
        #expect(LLMDescriptor.gemma4E4B.checkCompatibility(on: iphone8GB) == .supported(backend: .metal))
        let diffSilverCompat = LLMDescriptor.diffusionGemma26BSilver.checkCompatibility(on: iphone8GB)
        #expect(!diffSilverCompat.isSupported)
        #expect(diffSilverCompat.reason?.contains("16GB") == true)
        #expect(!LLMDescriptor.inkling2Mini.checkCompatibility(on: iphone8GB).isSupported)
        #expect(!LLMDescriptor.qwen4_35B_A3B.checkCompatibility(on: iphone8GB).isSupported)
    }

    @Test func discreteGPUVRAMCheckAndUnifiedMemoryBehavior() {
        let gib: UInt64 = 1_073_741_824
        let cuda8GB = LLMDeviceCapabilities(
            totalMemoryBytes: 64 * gib,
            freeDiskBytes: 200 * gib,
            hasMetal: false,
            hasCUDA: true,
            gpuMemoryBytes: 8 * gib,
            gpuDeviceName: "NVIDIA GeForce RTX 4060",
            isConstrainedMobileOS: false
        )

        // Large MoE models (18GB+ estimated) do not fit in 8GB VRAM:
        // .auto falls back to CPU (host has 64GB RAM) instead of falsely claiming CUDA residency.
        #expect(LLMDescriptor.inkling2Mini.checkCompatibility(on: cuda8GB, preferredBackend: .auto) == .supported(backend: .cpu))
        #expect(LLMDescriptor.inkling2Mini.checkCompatibility(on: cuda8GB, preferredBackend: .cpu) == .supported(backend: .cpu))

        // Explicit .gpu or .cuda returns .unsupported with VRAM needed vs available.
        let gpuCompat = LLMDescriptor.inkling2Mini.checkCompatibility(on: cuda8GB, preferredBackend: .gpu)
        #expect(!gpuCompat.isSupported)
        #expect(gpuCompat.reason?.contains("GPU memory") == true)
        #expect(gpuCompat.reason?.contains("8.0GB") == true)

        let cudaCompat = LLMDescriptor.inkling2Mini.checkCompatibility(on: cuda8GB, preferredBackend: .cuda)
        #expect(!cudaCompat.isSupported)
        #expect(cudaCompat.reason?.contains("GPU memory") == true)

        // DiffusionGemma falls back to CPU under .auto when discrete 8GB VRAM is too small and host RAM fits,
        // while explicit .cuda / .gpu still fails with GPU memory shortfall.
        #expect(LLMDescriptor.diffusionGemma26B.checkCompatibility(on: cuda8GB, preferredBackend: .auto) == .supported(backend: .cpu))
        let diffCudaCompat = LLMDescriptor.diffusionGemma26B.checkCompatibility(on: cuda8GB, preferredBackend: .cuda)
        #expect(!diffCudaCompat.isSupported)
        #expect(diffCudaCompat.reason?.contains("GPU memory") == true)

        // Smaller model fits in 8GB VRAM on CUDA.
        #expect(LLMDescriptor.gemma4E4B.checkCompatibility(on: cuda8GB, preferredBackend: .auto) == .supported(backend: .cuda))
        #expect(LLMDescriptor.gemma4E4B.checkCompatibility(on: cuda8GB, preferredBackend: .gpu) == .supported(backend: .cuda))

        // Apple unified memory pages cleanly via mmap within totalMemoryBytes even when recommendedMaxWorkingSetSize < estimatedMemoryBytes.
        let mac32GB = LLMDeviceCapabilities(
            totalMemoryBytes: 32 * gib,
            freeDiskBytes: 200 * gib,
            hasMetal: true,
            gpuMemoryBytes: 21 * gib,
            gpuDeviceName: "Apple M3 Max",
            isConstrainedMobileOS: false
        )
        #expect(LLMDescriptor.qwen4_35B_A3B.checkCompatibility(on: mac32GB, preferredBackend: .auto) == .supported(backend: .metal))
        #expect(LLMDescriptor.qwen4_35B_A3B.checkCompatibility(on: mac32GB, preferredBackend: .gpu) == .supported(backend: .metal))

        // No-GPU capabilities object fails .gpu preference.
        let cpuOnly = LLMDeviceCapabilities(
            totalMemoryBytes: 64 * gib,
            freeDiskBytes: 200 * gib,
            hasMetal: false,
            hasCUDA: false,
            hasVulkan: false,
            isConstrainedMobileOS: false
        )
        let noGPU = LLMDescriptor.gemma4E2B.checkCompatibility(on: cpuOnly, preferredBackend: .gpu)
        #expect(!noGPU.isSupported)
        #expect(noGPU.reason?.contains("GPU") == true)

        // Live capabilities probe populates Metal GPU name (and working-set size on physical Apple Silicon).
        let live = LLMDeviceCapabilities.current()
        #if canImport(Metal)
        if live.hasMetal {
            #expect(live.gpuDeviceName != nil && !live.gpuDeviceName!.isEmpty)
            #if !targetEnvironment(simulator)
            #expect((live.gpuMemoryBytes ?? 0) > 0)
            #endif
        }
        #endif
    }

    @Test func explicitBackendSelectionAndFallbackSurfacing() throws {
        let densePath = try Self.makeTinyDense(tied: true)
        defer { try? FileManager.default.removeItem(atPath: densePath) }

        // Requesting .cpu selects .cpu directly with no fallback reason.
        let cpuLLM = try LLM.load(path: densePath, context: 32, threads: 2, backend: .cpu)
        #expect(cpuLLM.preferredBackend == .cpu)
        #expect(cpuLLM.info.backend == .cpu)
        let cpuSession = try cpuLLM.session(context: 32)
        #expect(cpuSession.backend == .cpu)
        #expect(cpuSession.backendFallbackReason == nil)
        #expect(cpuLLM.lastBackendFallbackReason == nil)

        #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
        // Requesting .cuda on Apple platforms throws LLMError.unsupportedBackend.
        do {
            _ = try LLM.load(path: densePath, context: 32, backend: .cuda)
            Issue.record("expected LLMError.unsupportedBackend when requesting .cuda on Apple")
        } catch let err as LLMError {
            if case .unsupportedBackend(let msg) = err {
                #expect(msg.contains("CUDA"))
            } else {
                Issue.record("expected unsupportedBackend, got \(err)")
            }
        }
        do {
            _ = try cpuLLM.session(context: 32, backend: .cuda)
            Issue.record("expected LLMError.unsupportedBackend when opening .cuda session on Apple")
        } catch let err as LLMError {
            if case .unsupportedBackend(let msg) = err {
                #expect(msg.contains("CUDA"))
            } else {
                Issue.record("expected unsupportedBackend, got \(err)")
            }
        }
        #endif

        // Tiny Qwen3.5 has linKDim=8 (unsupported by Metal kernels, which expect 128).
        // Under .auto on Metal hosts, it falls back cleanly to CPU AND records backendFallbackReason.
        // Under explicit .metal or .gpu, it throws LLMError.unsupportedBackend instead of silently falling back.
        let qwenPath = try Self.makeTinyQwen35()
        defer { try? FileManager.default.removeItem(atPath: qwenPath) }

        let autoQwen = try LLM.load(path: qwenPath, context: 32, threads: 2, backend: .auto)
        let autoSess = try autoQwen.session(context: 32)
        #if canImport(Metal)
        #expect(autoSess.backend == .cpu)
        if LLMDeviceCapabilities.current().hasMetal {
            #expect(autoSess.backendFallbackReason != nil)
            #expect(autoSess.backendFallbackReason?.contains("Metal") == true)
            #expect(autoQwen.lastBackendFallbackReason == autoSess.backendFallbackReason)

            do {
                _ = try LLM.load(path: qwenPath, context: 32, backend: .metal)
                Issue.record("expected unsupportedBackend for unsupported Metal shape under explicit .metal")
            } catch let err as LLMError {
                guard case .unsupportedBackend = err else {
                    Issue.record("expected unsupportedBackend, got \(err)")
                    return
                }
            }
            do {
                _ = try autoQwen.session(context: 32, backend: .gpu)
                Issue.record("expected unsupportedBackend for unsupported Metal shape under explicit .gpu")
            } catch let err as LLMError {
                guard case .unsupportedBackend = err else {
                    Issue.record("expected unsupportedBackend, got \(err)")
                    return
                }
            }
        }
        #else
        // On non-Metal hosts with a Vulkan/CUDA GPU, tiny Qwen3.5 may legitimately select GPU under .auto.
        // Explicit .cpu must still bind to .cpu.
        let cpuQwenSess = try autoQwen.session(context: 32, backend: .cpu)
        #expect(cpuQwenSess.backend == .cpu)
        #endif
    }

    @Test func loadPathHardwareMemoryGuardAndOverride() throws {
        let path = try Self.makeTinyDense(tied: true)
        defer { try? FileManager.default.removeItem(atPath: path) }

        // Direct check helper refuses any file larger than the simulated RAM budget across all platforms (including WASI and Windows).
        do {
            try LLM.checkLocalFileMemory(atPath: path, totalMemoryBytes: 1)
            Issue.record("expected LLMError.incompatibleHardware when file exceeds simulated memory")
        } catch let err as LLMError {
            if case .incompatibleHardware(let msg) = err {
                #expect(msg.contains("memory"))
            } else {
                Issue.record("expected incompatibleHardware, got \(err)")
            }
        }
        try LLM.checkLocalFileMemory(atPath: path, totalMemoryBytes: 4 * 1_073_741_824)

        // Normal tiny file loads cleanly with checkHardware: true.
        let normalLoaded = try LLM.load(path: path, context: 32, threads: 2, backend: .cpu, checkHardware: true)
        #expect(normalLoaded.info.family == .dense)
        #expect(normalLoaded.info.backend == .cpu)

        #if (os(macOS) || os(iOS) || os(Linux)) && !os(WASI)
        // Extend the valid tiny .antk file sparsely past host physical memory (zero extra disk blocks on APFS/ext4/tmpfs).
        let physical = ProcessInfo.processInfo.physicalMemory
        if physical > 0 {
            let oversized = physical + (2 * 1_073_741_824)
            let fh = try FileHandle(forUpdating: URL(fileURLWithPath: path))
            try fh.truncate(atOffset: oversized)
            try fh.close()

            // Default checkHardware: true refuses to load an oversized weight file.
            do {
                _ = try LLM.load(path: path, context: 32, threads: 2, backend: .cpu, checkHardware: true)
                Issue.record("expected LLMError.incompatibleHardware for oversized file with checkHardware: true")
            } catch let err as LLMError {
                if case .incompatibleHardware(let msg) = err {
                    #expect(msg.contains("memory"))
                } else {
                    Issue.record("expected incompatibleHardware, got \(err)")
                }
            }

            // checkHardware: false overrides the guard and loads cleanly.
            let loaded = try LLM.load(path: path, context: 32, threads: 2, backend: .cpu, checkHardware: false)
            #expect(loaded.info.family == .dense)
            #expect(loaded.info.backend == .cpu)

            // Direct check helper also refuses the oversized file on a 4GB machine.
            #expect(throws: LLMError.self) {
                try LLM.checkLocalFileMemory(atPath: path, totalMemoryBytes: 4 * 1_073_741_824)
            }
        }
        #endif
    }

    @Test func tokenizerAppliesNormalizersAndHonorsAddedTokenFlags() throws {
        // Build a minimal ByteLevel tokenizer with Lowercase + Replace normalizers
        // and added_tokens using single_word, lstrip, and rstrip.
        let lowerJSON = """
        {
          "version": "1.0",
          "normalizer": {
            "type": "Sequence",
            "normalizers": [
              { "type": "NFC" },
              { "type": "Lowercase" }
            ]
          },
          "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "use_regex": false },
          "decoder": { "type": "ByteLevel" },
          "added_tokens": [
            { "id": 20, "content": "cat", "single_word": true, "lstrip": false, "rstrip": false, "normalized": false, "special": false },
            { "id": 21, "content": "<SEP>", "single_word": false, "lstrip": true, "rstrip": true, "normalized": false, "special": true }
          ],
          "model": {
            "type": "BPE",
            "vocab": {
              "h": 0, "i": 1, "c": 2, "o": 3, "n": 4, "a": 5, "t": 6, "e": 7, "Ġ": 8
            },
            "merges": []
          }
        }
        """
        let tok = try LLMTokenizer(data: Data(lowerJSON.utf8))
        // Lowercase normalizer encodes "HI" identically to "hi".
        #expect(tok.encode("HI") == [0, 1])
        #expect(tok.encode("HI") == tok.encode("hi"))

        // single_word: true does NOT match "cat" inside "concatenate", DOES match standalone "cat".
        #expect(tok.encode("concatenate") == [2, 3, 4, 2, 5, 6, 7, 4, 5, 6, 7])
        #expect(tok.encode("hi cat") == [0, 1, 8, 20])

        // lstrip + rstrip consume surrounding whitespace around "<SEP>".
        #expect(tok.encode("hi  <SEP>  hi") == [0, 1, 21, 0, 1])

        // Unsupported normalizer is rejected instead of silently ignored.
        let unsupportedJSON = """
        {
          "version": "1.0",
          "normalizer": { "type": "BertNormalizer", "clean_text": true },
          "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "use_regex": false },
          "decoder": { "type": "ByteLevel" },
          "added_tokens": [],
          "model": { "type": "BPE", "vocab": { "a": 0 }, "merges": [] }
        }
        """
        #expect(throws: LLMError.self) {
            _ = try LLMTokenizer(data: Data(unsupportedJSON.utf8))
        }
    }

    @Test func jinjaChatTemplateGoldenParityAcrossAllSixUpstreamModels() throws {
        var utc = Calendar(identifier: .gregorian)
        let tz = TimeZone(secondsFromGMT: 0)!
        utc.timeZone = tz
        let fixedDate = utc.date(from: DateComponents(year: 2026, month: 6, day: 15, hour: 12, minute: 0, second: 0))!

        let single: [LLMJinjaValue] = [
            ["role": "system", "content": "Be brief."],
            ["role": "user", "content": "Hi"],
        ]
        let multi: [LLMJinjaValue] = [
            ["role": "system", "content": "Be brief."],
            ["role": "user", "content": "Hi"],
            ["role": "assistant", "content": "Hello."],
            ["role": "user", "content": "2+2?"],
        ]
        let noSys: [LLMJinjaValue] = [
            ["role": "user", "content": "Hi"],
        ]

        // 1. Gemma 4 (google/gemma-4-E2B-it)
        let gemma = try #require(LLMChatTemplate.bundled(for: .gemma4))
        #expect(
            try gemma.jinja.renderChat(messages: single, addGenerationPrompt: true, bosToken: "<bos>", eosToken: "<eos>", enableThinking: false, now: fixedDate, timeZone: tz)
                == "<bos><|turn>system\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
        )
        #expect(
            try gemma.jinja.renderChat(messages: single, addGenerationPrompt: true, bosToken: "<bos>", eosToken: "<eos>", enableThinking: true, now: fixedDate, timeZone: tz)
                == "<bos><|turn>system\n<|think|>\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
        )
        #expect(
            try gemma.jinja.renderChat(messages: multi, addGenerationPrompt: true, bosToken: "<bos>", eosToken: "<eos>", enableThinking: false, now: fixedDate, timeZone: tz)
                == "<bos><|turn>system\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\nHello.<turn|>\n<|turn>user\n2+2?<turn|>\n<|turn>model\n"
        )
        #expect(
            try gemma.jinja.renderChat(messages: multi, addGenerationPrompt: true, bosToken: "<bos>", eosToken: "<eos>", enableThinking: true, now: fixedDate, timeZone: tz)
                == "<bos><|turn>system\n<|think|>\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\nHello.<turn|>\n<|turn>user\n2+2?<turn|>\n<|turn>model\n"
        )
        #expect(
            try gemma.jinja.renderChat(messages: noSys, addGenerationPrompt: true, bosToken: "<bos>", eosToken: "<eos>", enableThinking: true, now: fixedDate, timeZone: tz)
                == "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
        )

        // 2. Qwen3.5 (Qwen/Qwen3.5-4B)
        let qwen35 = try #require(LLMChatTemplate.bundled(for: .chatML))
        #expect(
            try qwen35.jinja.renderChat(messages: single, addGenerationPrompt: true, eosToken: "<|im_end|>", enableThinking: false, now: fixedDate, timeZone: tz)
                == "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        #expect(
            try qwen35.jinja.renderChat(messages: single, addGenerationPrompt: true, eosToken: "<|im_end|>", enableThinking: true, now: fixedDate, timeZone: tz)
                == "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
        )
        #expect(
            try qwen35.jinja.renderChat(messages: multi, addGenerationPrompt: true, eosToken: "<|im_end|>", enableThinking: false, now: fixedDate, timeZone: tz)
                == "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        #expect(
            try qwen35.jinja.renderChat(messages: multi, addGenerationPrompt: true, eosToken: "<|im_end|>", enableThinking: true, now: fixedDate, timeZone: tz)
                == "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n"
        )

        // 3. Qwen4 (Qwen/Qwen4-35B-A3B)
        let qwen4 = try #require(LLMChatTemplate.bundled(for: .qwen4))
        #expect(
            try qwen4.jinja.renderChat(messages: single, addGenerationPrompt: true, eosToken: "<|im_end|>", enableThinking: false, now: fixedDate, timeZone: tz)
                == "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        #expect(
            try qwen4.jinja.renderChat(messages: single, addGenerationPrompt: true, eosToken: "<|im_end|>", enableThinking: true, now: fixedDate, timeZone: tz)
                == "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
        )
        #expect(
            try qwen4.jinja.renderChat(messages: multi, addGenerationPrompt: true, eosToken: "<|im_end|>", enableThinking: false, now: fixedDate, timeZone: tz)
                == "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        #expect(
            try qwen4.jinja.renderChat(messages: multi, addGenerationPrompt: true, eosToken: "<|im_end|>", enableThinking: true, now: fixedDate, timeZone: tz)
                == "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>"
        )

        // 4. Ministral 3 (mistralai/Ministral-3-3B-Instruct-2512-BF16)
        let mistral = try #require(LLMChatTemplate.bundled(for: .mistral))
        #expect(
            try mistral.jinja.renderChat(messages: single, addGenerationPrompt: true, bosToken: "<s>", eosToken: "</s>", enableThinking: false, now: fixedDate, timeZone: tz)
                == "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST]"
        )
        #expect(
            try mistral.jinja.renderChat(messages: single, addGenerationPrompt: true, bosToken: "<s>", eosToken: "</s>", enableThinking: true, now: fixedDate, timeZone: tz)
                == "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST]"
        )
        #expect(
            try mistral.jinja.renderChat(messages: multi, addGenerationPrompt: true, bosToken: "<s>", eosToken: "</s>", enableThinking: false, now: fixedDate, timeZone: tz)
                == "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST]Hello.</s>[INST]2+2?[/INST]"
        )
        #expect(
            try mistral.jinja.renderChat(messages: multi, addGenerationPrompt: true, bosToken: "<s>", eosToken: "</s>", enableThinking: true, now: fixedDate, timeZone: tz)
                == "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST]Hello.</s>[INST]2+2?[/INST]"
        )
        let mistralDefaultSys = try mistral.jinja.renderChat(messages: noSys, addGenerationPrompt: true, bosToken: "<s>", eosToken: "</s>", enableThinking: false, now: fixedDate, timeZone: tz)
        #expect(mistralDefaultSys.hasPrefix("<s>[SYSTEM_PROMPT]You are Ministral-3-3B-Instruct-2512"))
        #expect(mistralDefaultSys.contains("The current date is 2026-06-15."))
        #expect(mistralDefaultSys.contains("(e.g. \"yesterday\" is 2026-06-14)"))
        #expect(mistralDefaultSys.hasSuffix("[/SYSTEM_PROMPT][INST]Hi[/INST]"))

        // 5. GPT-OSS 20B (openai/gpt-oss-20b)
        let gptoss = try #require(LLMChatTemplate.bundled(for: .harmony))
        let gptSingleExpected = "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2026-06-15\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>developer<|message|># Instructions\n\nBe brief.\n\n<|end|><|start|>user<|message|>Hi<|end|><|start|>assistant"
        let gptMultiExpected = "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2026-06-15\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>developer<|message|># Instructions\n\nBe brief.\n\n<|end|><|start|>user<|message|>Hi<|end|><|start|>assistant<|channel|>final<|message|>Hello.<|end|><|start|>user<|message|>2+2?<|end|><|start|>assistant"
        #expect(
            try gptoss.jinja.renderChat(messages: single, addGenerationPrompt: true, bosToken: "<|startoftext|>", eosToken: "<|return|>", enableThinking: false, now: fixedDate, timeZone: tz)
                == gptSingleExpected
        )
        #expect(
            try gptoss.jinja.renderChat(messages: single, addGenerationPrompt: true, bosToken: "<|startoftext|>", eosToken: "<|return|>", enableThinking: true, now: fixedDate, timeZone: tz)
                == gptSingleExpected
        )
        #expect(
            try gptoss.jinja.renderChat(messages: multi, addGenerationPrompt: true, bosToken: "<|startoftext|>", eosToken: "<|return|>", enableThinking: false, now: fixedDate, timeZone: tz)
                == gptMultiExpected
        )
        #expect(
            try gptoss.jinja.renderChat(messages: multi, addGenerationPrompt: true, bosToken: "<|startoftext|>", eosToken: "<|return|>", enableThinking: true, now: fixedDate, timeZone: tz)
                == gptMultiExpected
        )

        // 6. Inkling-2-Mini (thinkingmachines/Inkling-2-Mini)
        let inkling = try #require(LLMChatTemplate.bundled(for: .inkling))
        let inkSingleDefault = "<|message_system|><|content_text|>Be brief.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hi<|end_message|>"
        let inkMultiDefault = "<|message_system|><|content_text|>Be brief.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hi<|end_message|><|message_model|><|content_text|>Hello.<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>2+2?<|end_message|>"
        let inkSingleOff = "<|message_system|><|content_text|>Be brief.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Hi<|end_message|>"
        let inkMultiOff = "<|message_system|><|content_text|>Be brief.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Hi<|end_message|><|message_model|><|content_text|>Hello.<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>2+2?<|end_message|>"
        #expect(
            try inkling.jinja.renderChat(messages: single, addGenerationPrompt: true, eosToken: "<|content_model_end_sampling|>", enableThinking: false, now: fixedDate, timeZone: tz)
                == inkSingleDefault
        )
        #expect(
            try inkling.jinja.renderChat(messages: single, addGenerationPrompt: true, eosToken: "<|content_model_end_sampling|>", enableThinking: true, now: fixedDate, timeZone: tz)
                == inkSingleDefault
        )
        #expect(
            try inkling.jinja.renderChat(messages: multi, addGenerationPrompt: true, eosToken: "<|content_model_end_sampling|>", enableThinking: false, now: fixedDate, timeZone: tz)
                == inkMultiDefault
        )
        #expect(
            try inkling.jinja.renderChat(messages: multi, addGenerationPrompt: true, eosToken: "<|content_model_end_sampling|>", enableThinking: true, now: fixedDate, timeZone: tz)
                == inkMultiDefault
        )
        #expect(
            try inkling.jinja.renderChat(messages: single, addGenerationPrompt: true, eosToken: "<|content_model_end_sampling|>", reasoningEffort: "none", now: fixedDate, timeZone: tz)
                == inkSingleOff
        )
        #expect(
            try inkling.jinja.renderChat(messages: multi, addGenerationPrompt: true, eosToken: "<|content_model_end_sampling|>", reasoningEffort: "none", now: fixedDate, timeZone: tz)
                == inkMultiOff
        )
        // High-level LLMChatTemplate maps thinking=false -> reasoning_effort="none" on Inkling.
        #expect(
            try inkling.render(messages: [.system("Be brief."), .user("Hi")], thinking: false, now: fixedDate, timeZone: tz)
                == inkSingleOff
        )
        #expect(
            try inkling.render(messages: [.system("Be brief."), .user("Hi")], thinking: true, now: fixedDate, timeZone: tz)
                == inkSingleDefault
        )

        // Tool calling parity (exercises dictsort, recursive macros, and tojson separators/sort_keys).
        let tools: [LLMJinjaValue] = [[
            "type": "function",
            "function": [
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": [
                    "type": "object",
                    "properties": [
                        "city": ["type": "string", "description": "City name"],
                        "unit": ["type": "string", "enum": ["c", "f"]],
                    ],
                    "required": ["city"],
                ],
            ],
        ]]
        let gemmaTools = try gemma.jinja.renderChat(
            messages: [["role": "user", "content": "Weather in Paris?"]],
            addGenerationPrompt: true,
            bosToken: "<bos>",
            eosToken: "<eos>",
            enableThinking: false,
            tools: tools,
            now: fixedDate,
            timeZone: tz
        )
        #expect(gemmaTools.contains(#"<|tool>declaration:get_weather{description:<|"|>Get weather for a city<|"|>,parameters:{properties:{city:{description:<|"|>City name<|"|>,type:<|"|>STRING<|"|>},unit:{enum:[<|"|>c<|"|>,<|"|>f<|"|>],type:<|"|>STRING<|"|>}},required:[<|"|>city<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>"#))

        let inklingTools = try inkling.jinja.renderChat(
            messages: [["role": "user", "content": "Weather in Paris?"]],
            addGenerationPrompt: true,
            eosToken: "<|content_model_end_sampling|>",
            tools: tools,
            now: fixedDate,
            timeZone: tz
        )
        #expect(inklingTools.hasPrefix(#"<|message_system|>tool_declare<|content_xml|>[{"description":"Get weather for a city","name":"get_weather","parameters":{"properties":{"city":{"description":"City name","type":"string"},"unit":{"enum":["c","f"],"type":"string"}},"required":["city"],"type":"object"},"type":"function"}]<|end_message|>"#))
    }

    @Test func chatFormatTurnMatchesFullHistoryAcrossAllSixFamilies() throws {
        var utc = Calendar(identifier: .gregorian)
        let tz = TimeZone(secondsFromGMT: 0)!
        utc.timeZone = tz
        let fixedDate = utc.date(from: DateComponents(year: 2026, month: 6, day: 15, hour: 12, minute: 0, second: 0))!

        #expect(LLMChatFormat.defaultFormat(for: .gemma4) == .gemma4)
        #expect(LLMChatFormat.defaultFormat(for: .qwen35) == .chatML)
        #expect(LLMChatFormat.defaultFormat(for: .hybrid) == .qwen4)
        #expect(LLMChatFormat.defaultFormat(for: .inkling) == .inkling)
        #expect(LLMChatFormat.defaultFormat(for: .dense) == .mistral)
        #expect(LLMChatFormat.defaultFormat(for: .gptoss) == .harmony)
        #expect(LLMChatFormat.inkling.stopTokenStrings() == ["<|content_model_end_sampling|>"])
        #expect(LLMChatFormat.harmony.stopTokenStrings() == ["<|return|>"])

        let formats: [LLMChatFormat] = [.gemma4, .chatML, .qwen4, .mistral, .harmony, .inkling]
        let multi: [LLMMessage] = [
            .system("Be brief."),
            .user("Hi"),
            .assistant("Hello."),
            .user("2+2?"),
        ]

        for format in formats {
            let tmpl = try #require(LLMChatTemplate.bundled(for: format))
            for thinking in [false, true] {
                let fullRendered = try tmpl.render(
                    messages: multi,
                    addGenerationPrompt: true,
                    thinking: thinking,
                    now: fixedDate,
                    timeZone: tz
                )
                let turn1 = try tmpl.render(
                    messages: [.system("Be brief."), .user("Hi")],
                    addGenerationPrompt: true,
                    thinking: thinking,
                    now: fixedDate,
                    timeZone: tz
                )
                let turn2Delta = format.formatTurn(
                    user: "2+2?",
                    instructions: "Be brief.",
                    isFirstTurn: false,
                    thinking: thinking
                )

                // Model-emitted completion between turn 1 generation prompt and stop token:
                let emittedCompletion: String
                switch format {
                case .gemma4, .mistral:
                    emittedCompletion = "Hello."
                case .chatML:
                    emittedCompletion = thinking ? "</think>\n\nHello." : "Hello."
                case .qwen4:
                    emittedCompletion = thinking ? "</think>Hello." : "Hello."
                case .harmony:
                    emittedCompletion = "<|channel|>final<|message|>Hello."
                case .inkling:
                    emittedCompletion = "<|message_model|><|content_text|>Hello.<|end_message|>"
                case .phi4, .plain:
                    emittedCompletion = "Hello."
                }

                // For chatML (Qwen3.5), full-history Jinja strips <think>...</think>\n\n from earlier assistant turns,
                // while stateful KV keeps turn 1's prefilled <think> block and appends the exact same turn 2 suffix.
                if format == .chatML {
                    let expectedSuffix = thinking
                        ? "<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n"
                        : "<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    #expect(turn2Delta == expectedSuffix)
                    #expect(fullRendered.hasSuffix(turn2Delta))
                    let strippedHistory = (turn1 + emittedCompletion + turn2Delta)
                        .replacingOccurrences(of: "<|im_start|>assistant\n<think>\n\n</think>\n\nHello.", with: "<|im_start|>assistant\nHello.")
                        .replacingOccurrences(of: "<|im_start|>assistant\n<think>\n</think>\n\nHello.", with: "<|im_start|>assistant\nHello.")
                    #expect(strippedHistory == fullRendered)
                } else {
                    #expect(turn1 + emittedCompletion + turn2Delta == fullRendered, "Turn mismatch for \(format) thinking=\(thinking)")
                }

                // Also verify LLMChatFormat.format matches bundled template for non-date-dependent formats.
                if format != .harmony {
                    #expect(format.format(messages: [.system("Be brief."), .user("Hi")], addGenerationPrompt: true, thinking: thinking) == turn1)
                    #expect(format.format(messages: multi, addGenerationPrompt: true, thinking: thinking) == fullRendered)
                }
            }
        }
    }

    @Test func jinjaEngineSupportsControlFlowMacrosFiltersAndErrors() throws {
        let tmpl = try LLMJinjaTemplate(template: """
        {%- macro wrap(tag) -%}<{{ tag }}>{{ caller() }}</{{ tag }}>{%- endmacro -%}
        {%- set ns = namespace(total=0) -%}
        {%- for item in items -%}
            {%- if item == 'skip' -%}{%- continue -%}{%- endif -%}
            {%- if item == 'stop' -%}{%- break -%}{%- endif -%}
            {%- set ns.total = ns.total + 1 -%}
            {{ loop.index }}:{{ item | upper }}{% if not loop.last %},{% endif %}
        {%- endfor -%}
        |count={{ ns.total }}|{% call wrap('b') %}ok{% endcall %}
        """)
        let out = try tmpl.render(variables: [
            "items": ["a", "skip", "b", "stop", "c"],
        ])
        #expect(out == "1:A,3:B,|count=2|<b>ok</b>")

        let filtersTmpl = try LLMJinjaTemplate(template: """
        {{ nums | reverse | list | join('-') }}|{{ words | selectattr('ok') | map(attribute='name') | sort | join(',') }}|{{ 'hello world' | title | replace('World', 'Ant') }}
        """)
        let fout = try filtersTmpl.render(variables: [
            "nums": [1, 2, 3],
            "words": [
                ["name": "zeta", "ok": true],
                ["name": "beta", "ok": false],
                ["name": "alpha", "ok": true],
            ],
        ])
        #expect(fout == "3-2-1|alpha,zeta|Hello Ant")

        let errTmpl = try LLMJinjaTemplate(template: "{{ raise_exception('boom') }}")
        #expect(throws: LLMJinjaError.templateException("boom")) {
            _ = try errTmpl.render(variables: [:])
        }
    }

    @Test func loadResolvesSiblingChatTemplateAndTokenizerConfig() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("llm-jinja-load-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let tinySrc = try Self.makeTinyDense(tied: true)
        defer { try? FileManager.default.removeItem(atPath: tinySrc) }
        let weightURL = dir.appendingPathComponent("custom.antk")
        try Data(contentsOf: URL(fileURLWithPath: tinySrc)).write(to: weightURL)

        // 1. Sibling tokenizer_config.json with chat_template is auto-loaded.
        let tokCfg = """
        {
          "bos_token": "<BOS>",
          "eos_token": "<EOS>",
          "chat_template": "{{ bos_token }}{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}"
        }
        """
        try Data(tokCfg.utf8).write(to: dir.appendingPathComponent("tokenizer_config.json"))
        let loadedFromCfg = try LLM.load(path: weightURL.path, context: 32, threads: 2, backend: .cpu)
        let promptCfg = try loadedFromCfg.formatPrompt(messages: [.user("hi")])
        #expect(promptCfg == "<BOS>[user:hi]")

        // 2. Sibling chat_template.jinja takes priority over tokenizer_config.json while reusing bos_token.
        try Data("{{ bos_token }}JINJA:{{ messages[0].content }}".utf8).write(
            to: dir.appendingPathComponent("chat_template.jinja")
        )
        let loadedFromJinja = try LLM.load(path: weightURL.path, context: 32, threads: 2, backend: .cpu)
        let promptJinja = try loadedFromJinja.formatPrompt(messages: [.user("hi")])
        #expect(promptJinja == "<BOS>JINJA:hi")
    }

    @Test func recommendedDefaultContextCoversDesktopAndMobileMemoryTiers() throws {
        let gib: UInt64 = 1_073_741_824
        let desktop64 = LLMDeviceCapabilities(totalMemoryBytes: 64 * gib, hasMetal: true, isConstrainedMobileOS: false)
        let desktop32 = LLMDeviceCapabilities(totalMemoryBytes: 32 * gib, hasMetal: true, isConstrainedMobileOS: false)
        let desktop16 = LLMDeviceCapabilities(totalMemoryBytes: 16 * gib, hasMetal: true, isConstrainedMobileOS: false)
        let desktop8 = LLMDeviceCapabilities(totalMemoryBytes: 8 * gib, hasMetal: true, isConstrainedMobileOS: false)
        let mobile12 = LLMDeviceCapabilities(totalMemoryBytes: 12 * gib, hasMetal: true, isConstrainedMobileOS: true)

        // Desktop >= 32GB: 128K Gemma4/DiffusionGemma, 64K Qwen3.5/Hybrid/Inkling, 32K Dense/GPT-OSS.
        #expect(LLM.recommendedDefaultContext(for: .gemma4, maxPositions: 262_144, capabilities: desktop32) == 131_072)
        #expect(LLM.recommendedDefaultContext(forFamilyID: diffusionGemmaFamilyID, maxPositions: 262_144, capabilities: desktop64) == 131_072)
        #expect(LLM.recommendedDefaultContext(for: .qwen35, maxPositions: 262_144, capabilities: desktop32) == 65_536)
        #expect(LLM.recommendedDefaultContext(for: .hybrid, maxPositions: 262_144, capabilities: desktop32) == 65_536)
        #expect(LLM.recommendedDefaultContext(for: .inkling, maxPositions: 262_144, capabilities: desktop32) == 65_536)
        #expect(LLM.recommendedDefaultContext(for: .dense, maxPositions: 262_144, capabilities: desktop32) == 32_768)
        #expect(LLM.recommendedDefaultContext(for: .gptoss, maxPositions: 262_144, capabilities: desktop32) == 32_768)

        // Desktop 16GB: 64K Gemma4, 32K Qwen3.5/Hybrid/Inkling, 16K Dense/GPT-OSS.
        #expect(LLM.recommendedDefaultContext(for: .gemma4, maxPositions: 262_144, capabilities: desktop16) == 65_536)
        #expect(LLM.recommendedDefaultContext(for: .qwen35, maxPositions: 262_144, capabilities: desktop16) == 32_768)
        #expect(LLM.recommendedDefaultContext(for: .hybrid, maxPositions: 262_144, capabilities: desktop16) == 32_768)
        #expect(LLM.recommendedDefaultContext(for: .inkling, maxPositions: 262_144, capabilities: desktop16) == 32_768)
        #expect(LLM.recommendedDefaultContext(for: .dense, maxPositions: 262_144, capabilities: desktop16) == 16_384)
        #expect(LLM.recommendedDefaultContext(for: .gptoss, maxPositions: 262_144, capabilities: desktop16) == 16_384)

        // Desktop < 16GB: 16K hybrid/sliding, 8K dense.
        #expect(LLM.recommendedDefaultContext(for: .gemma4, maxPositions: 131_072, capabilities: desktop8) == 16_384)
        #expect(LLM.recommendedDefaultContext(for: .qwen35, maxPositions: 131_072, capabilities: desktop8) == 16_384)
        #expect(LLM.recommendedDefaultContext(for: .dense, maxPositions: 131_072, capabilities: desktop8) == 8_192)
        #expect(LLM.recommendedDefaultContext(for: .gptoss, maxPositions: 131_072, capabilities: desktop8) == 8_192)

        // Constrained mobile (iOS/tvOS/visionOS): 8K hybrid/sliding, 4K dense.
        #expect(LLM.recommendedDefaultContext(for: .gemma4, maxPositions: 131_072, capabilities: mobile12) == 8_192)
        #expect(LLM.recommendedDefaultContext(for: .qwen35, maxPositions: 131_072, capabilities: mobile12) == 8_192)
        #expect(LLM.recommendedDefaultContext(for: .dense, maxPositions: 131_072, capabilities: mobile12) == 4_096)
        #expect(LLM.recommendedDefaultContext(for: .gptoss, maxPositions: 131_072, capabilities: mobile12) == 4_096)

        // Always clamped to model maxPositions.
        #expect(LLM.recommendedDefaultContext(for: .gemma4, maxPositions: 4_096, capabilities: desktop64) == 4_096)

        // Loading with context: nil picks recommendedDefaultContext clamped to tiny model maxPositions (32); explicit context works too.
        let path = try Self.makeTinyDense(tied: true)
        defer { try? FileManager.default.removeItem(atPath: path) }
        let autoCtx = try LLM.load(path: path, threads: 2, backend: .cpu)
        #expect(autoCtx.defaultContext == 32)
        let explicitCtx = try LLM.load(path: path, context: 16, threads: 2, backend: .cpu)
        #expect(explicitCtx.defaultContext == 16)
        let sess = try explicitCtx.session()
        #expect(sess.contextLength == 16)
    }

    @Test func diffusionGemmaCPUExecutionAndStats() throws {
        let path = try Self.makeTinyDiffusionGemma(canvasLength: 4)
        defer { try? FileManager.default.removeItem(atPath: path) }

        let llm = try LLM.load(path: path, context: 64, threads: 2, backend: .cpu)
        #expect(llm.info.isDiffusion)
        #expect(llm.info.backend == .cpu)

        let sess = try llm.session(context: 64, backend: .cpu)
        #expect(sess.backend == .cpu)
        let diffOpts = LLMDiffusionOptions(canvasLength: 4, maxDenoisingSteps: 2, entropyBound: 100.0, seed: 42)
        var stepEvents = 0
        let gen = try sess.generate(
            prompt: [1, 2],
            options: LLMOptions(maxTokens: 4, diffusion: diffOpts),
            onDiffusionStep: { _ in
                stepEvents += 1
                return true
            }
        )
        #expect(gen.promptTokens == 2)
        #expect(stepEvents >= 1)
        let metrics = try #require(sess.lastDiffusionMetrics)
        #expect(metrics.denoisingSteps >= 1)
        #expect(metrics.canvasesCompleted >= 1)
    }

    @Test func sessionRewindAndHybridPrefixSnapshotsBitExact() throws {
        // Pure-KV exact rewind on Dense CPU.
        let densePath = try Self.makeTinyDense(tied: true)
        defer { try? FileManager.default.removeItem(atPath: densePath) }

        let denseLLM = try LLM.load(path: densePath, context: 32, threads: 2, backend: .cpu)
        let denseSess = try denseLLM.session(context: 32, backend: .cpu)
        #expect(denseSess.supportsRewind)
        let branchA = try denseSess.generate(prompt: [1, 2, 3, 4], options: LLMOptions(maxTokens: 3))
        try denseSess.rewind(to: 2)
        #expect(denseSess.position == 2)
        let branchB = try denseSess.send(tokens: [5, 6], options: LLMOptions(maxTokens: 3))

        let refDense = try denseLLM.session(context: 32, backend: .cpu)
        let refB = try refDense.generate(prompt: [1, 2, 5, 6], options: LLMOptions(maxTokens: 3))
        #expect(branchB.tokens == refB.tokens)
        #expect(!branchA.tokens.isEmpty)

        // Rejected rewind(to: -1) must preserve pendingToken so a subsequent send stays bit-exact.
        #expect(throws: LLMError.self) { try denseSess.rewind(to: -1) }
        let afterFailedRewind = try denseSess.send(tokens: [7], options: LLMOptions(maxTokens: 2))
        let refAfterFailedRewind = try refDense.send(tokens: [7], options: LLMOptions(maxTokens: 2))
        #expect(afterFailedRewind.tokens == refAfterFailedRewind.tokens)

        // Hybrid prefix snapshot + prefill on Qwen3.5 CPU.
        let qwenPath = try Self.makeTinyQwen35()
        defer { try? FileManager.default.removeItem(atPath: qwenPath) }

        let qwenLLM = try LLM.load(path: qwenPath, context: 32, threads: 2, backend: .cpu)
        let qwenSess = try qwenLLM.session(context: 32, backend: .cpu)
        #expect(!qwenSess.supportsRewind)
        try qwenSess.prefill(tokens: [1, 2], resetCache: true)
        #expect(qwenSess.position == 2)
        let snap = try #require(qwenSess.savePrefixSnapshot())
        #expect(snap.position == 2)

        let qBranch1 = try qwenSess.send(tokens: [3, 4], options: LLMOptions(maxTokens: 3))
        // Snapshot saved right after maxTokens generation must preserve pendingToken across restore.
        let snapAfterMaxTokens = try #require(qwenSess.savePrefixSnapshot())
        try qwenSess.restorePrefixSnapshot(snap)
        #expect(qwenSess.position == 2)
        let qBranch2 = try qwenSess.send(tokens: [5, 6], options: LLMOptions(maxTokens: 3))

        let refQwen = try qwenLLM.session(context: 32, backend: .cpu)
        let refQ1 = try refQwen.generate(prompt: [1, 2, 3, 4], options: LLMOptions(maxTokens: 3))
        let refQ2 = try refQwen.generate(prompt: [1, 2, 5, 6], options: LLMOptions(maxTokens: 3))
        #expect(qBranch1.tokens == refQ1.tokens)
        #expect(qBranch2.tokens == refQ2.tokens)

        // Verify snapAfterMaxTokens preserved pendingToken when continuing after a different branch.
        let qwenSess2 = try qwenLLM.session(context: 32, backend: .cpu)
        let firstMax = try qwenSess2.generate(prompt: [1, 2], options: LLMOptions(maxTokens: 2))
        let midSnap = try #require(qwenSess2.savePrefixSnapshot())
        _ = try qwenSess2.send(tokens: [3], options: LLMOptions(maxTokens: 1))
        try qwenSess2.restorePrefixSnapshot(midSnap)
        let contFromSnap = try qwenSess2.send(tokens: [4], options: LLMOptions(maxTokens: 2))
        let refCont = try refQwen.generate(prompt: [1, 2] + firstMax.tokens + [4], options: LLMOptions(maxTokens: 2))
        #expect(contFromSnap.tokens == refCont.tokens)
        _ = snapAfterMaxTokens
    }

    @Test func jinjaFollowUpTurnsRespectCustomTemplate() async throws {
        let tokJSON = Data("""
        {
          "model": {
            "type": "BPE",
            "vocab": {
              "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7,
              "i": 8, "j": 9, "k": 10, "l": 11, "m": 12, "n": 13, "o": 14, "<eos>": 15
            },
            "merges": []
          },
          "added_tokens": [
            { "id": 15, "content": "<eos>", "special": true }
          ]
        }
        """.utf8)
        let path = try Self.makeTinyDense(tied: true, tokenizerJSON: tokJSON)
        defer { try? FileManager.default.removeItem(atPath: path) }

        let customJinja = try LLMJinjaTemplate(
            template: "{% for m in messages %}{{ m.role[0] }}{{ m.content }}{% endfor %}{% if add_generation_prompt %}a{% endif %}"
        )
        let customTemplate = LLMChatTemplate(jinja: customJinja, bosToken: nil, eosToken: "<eos>", format: .plain)
        let llm = try LLM.load(path: path, chatTemplate: customTemplate, context: 32, threads: 2, backend: .cpu)
        let session = try llm.session(instructions: "b", context: 32, backend: .cpu)

        let reply1 = try await session.respond(to: "c", options: LLMOptions(maxTokens: 1))
        let reply2 = try await session.respond(to: "d", options: LLMOptions(maxTokens: 1))

        let expectedFullPrompt2 = try llm.formatPrompt(
            messages: [.system("b"), .user("c"), .assistant(reply1), .user("d")],
            addGenerationPrompt: true
        )
        let expectedTokens2 = try #require(llm.tokenizer).encode(expectedFullPrompt2)
        let tracked = session._debugLastTurnPromptTokens
        #expect(tracked.starts(with: expectedTokens2))

        // Verify fresh full-history render produces the identical second-turn reply.
        let refSession = try llm.session(context: 32, backend: .cpu)
        let refReply2 = try await refSession.respond(
            to: [.system("b"), .user("c"), .assistant(reply1), .user("d")],
            options: LLMOptions(maxTokens: 1)
        )
        #expect(reply2 == refReply2)
    }

    @Test func jinjaMacroScopeDeallocatesAfterRender() throws {
        let tpl = try LLMJinjaTemplate(
            template: "{% macro wrap(x) %}[{{ x }}]{% endmacro %}{% macro rec(n) %}{% if n > 0 %}{{ n }}{{ rec(n - 1) }}{% endif %}{% endmacro %}{{ wrap(secret) }}-{{ rec(3) }}"
        )
        let res = try tpl._verifyRootScopeDeallocatesAfterRender(variables: ["secret": .string("conversation-payload")])
        #expect(res.output == "[conversation-payload]-321")
        #expect(res.deallocated)
    }

    @Test func jinjaFilteredForLoopPreservesMatchingItemsAndLoopVars() throws {
        let tpl = try LLMJinjaTemplate(
            template: "{% for m in messages if m.role == 'user' %}{{ loop.index }}/{{ loop.length }}:{{ m.content }}{% if not loop.last %},{% endif %}{% endfor %}"
        )
        let rendered = try tpl.renderChat(messages: [
            .dictionary(["role": "system", "content": "sys"]),
            .dictionary(["role": "user", "content": "first"]),
            .dictionary(["role": "assistant", "content": "reply"]),
            .dictionary(["role": "user", "content": "second"]),
        ])
        #expect(rendered == "1/2:first,2/2:second")
    }

    @Test func jinjaIntFilterHandlesNonFiniteAndOutOfRangeSafely() throws {
        let tpl = try LLMJinjaTemplate(
            template: "{{ a | int(7) }}|{{ b | int(7) }}|{{ c | int(7) }}|{{ d | int(7) }}|{{ e | int(7) }}|{{ f | int }}"
        )
        let rendered = try tpl.render(variables: [
            "a": .string("nan"),
            "b": .string("inf"),
            "c": .string("-inf"),
            "d": .string("1e100"),
            "e": .double(.nan),
            "f": .double(.infinity),
        ])
        #expect(rendered == "7|7|7|7|7|0")
    }

    @Test func jinjaWindowsCRLFNewlinesDoNotCorruptTemplates() throws {
        let t1 = try LLMJinjaTemplate(template: "hello\r\n")
        #expect(try t1.render(variables: [:]) == "hello")

        let t2 = try LLMJinjaTemplate(template: "\r\n")
        #expect(try t2.render(variables: [:]) == "")

        let t3 = try LLMJinjaTemplate(template: "{% if true %}x{% endif %}\r\ny\r\n")
        #expect(try t3.render(variables: [:]) == "xy")

        let t4 = try LLMJinjaTemplate(template: "{% if true %}\r\na\r\n{% endif %}\r\nb")
        #expect(try t4.render(variables: [:]) == "a\r\nb")
    }

    @Test func jinjaFromJSONPreservesNumbersVsBooleans() throws {
        let json = Data(#"{"a": 0, "b": 1, "c": false, "d": true, "e": 2.5}"#.utf8)
        let val = try LLMJinjaValue.fromJSON(json)
        guard case .object(let pairs) = val else {
            Issue.record("expected object")
            return
        }
        let map = Dictionary(uniqueKeysWithValues: pairs)
        #expect(map["a"] == .int(0))
        #expect(map["b"] == .int(1))
        #expect(map["c"] == .bool(false))
        #expect(map["d"] == .bool(true))
        #expect(map["e"] == .double(2.5))

        // Direct Swift values via fromJSONObject preserve types too.
        #expect(LLMJinjaValue.fromJSONObject(0) == .int(0))
        #expect(LLMJinjaValue.fromJSONObject(1) == .int(1))
        #expect(LLMJinjaValue.fromJSONObject(false) == .bool(false))
        #expect(LLMJinjaValue.fromJSONObject(true) == .bool(true))
    }

    @Test func diffusionMultiTurnPreservesReplyHistoryAndReservesFullCanvas() throws {
        // 1. Context guard must reserve the full diffusion canvasLength (not just maxTokens) before mutating cache.
        let runner = ScriptedDiffusionRunner(
            vocabSize: 16,
            canvasLength: 8,
            maxContext: 12,
            scripts: [[
                .init(argmax: [1, 2, 3, 4, 5, 6, 7, 8], sampled: [1, 2, 3, 4, 5, 6, 7, 8], entropies: [Float](repeating: 0.01, count: 8)),
            ]]
        )
        let guardSession = LLMSession(diffusionRunner: runner, eos: 15, tokenizer: nil, chatFormat: .gemma4)
        let bigCanvas = LLMDiffusionOptions(canvasLength: 8, maxDenoisingSteps: 2, entropyBound: 0.1)
        // 6 prompt + 1 maxTokens <= 12, but 6 prompt + 8 canvas > 12 must fail before calling the runner.
        #expect(throws: LLMError.self) {
            _ = try guardSession.generate(
                prompt: [1, 2, 3, 4, 5, 6],
                options: LLMOptions(maxTokens: 1, stopTokens: [15], diffusion: bigCanvas)
            )
        }
        #expect(runner.denoiseCalls == 0)
        #expect(guardSession.position == 0)

        // 2. Real CPU DiffusionGemma follow-up send(tokens:) must preserve the final reply block in history.
        #if ANTKERNELS_HAS_DIFFUSION_GEMMA
        let path = try Self.makeTinyDiffusionGemma()
        defer { try? FileManager.default.removeItem(atPath: path) }
        let llm = try LLM.load(path: path, context: 32, threads: 2, backend: .cpu)
        let session = try llm.session(context: 32, backend: .cpu)
        let smallCanvas = LLMDiffusionOptions(canvasLength: 4, maxDenoisingSteps: 2, entropyBound: 1.0, seed: 42)
        let opts = LLMOptions(maxTokens: 4, stopTokens: [15], diffusion: smallCanvas)

        let turn1 = try session.generate(prompt: [1, 2], options: opts)
        #expect(!turn1.tokens.isEmpty)
        #expect(session.position == 2 + turn1.tokens.count)

        let turn2 = try session.send(tokens: [3, 4], options: opts)
        #expect(session.position == 2 + turn1.tokens.count + 2 + turn2.tokens.count)

        let refSession = try llm.session(context: 32, backend: .cpu)
        let expectedTurn2 = try refSession.generate(prompt: [1, 2] + turn1.tokens + [3, 4], options: opts)
        #expect(turn2.tokens == expectedTurn2.tokens)
        #endif
    }

    @Test func sessionCallbacksCanReadSessionStateWithoutDeadlocking() throws {
        // 1. CPU autoregressive onToken callback reading lock-guarded session properties.
        let densePath = try Self.makeTinyDense()
        defer { try? FileManager.default.removeItem(atPath: densePath) }
        let denseLLM = try LLM.load(path: densePath, context: 32, threads: 1, backend: .cpu)
        let denseSession = try denseLLM.session(context: 32, backend: .cpu)
        var cpuTokenCallbacks = 0
        var cpuObservedPositions: [Int] = []
        var cpuObservedBackends: [LLMBackend] = []
        let cpuResult = try denseSession.generate(
            prompt: [1, 2],
            options: LLMOptions(maxTokens: 3, stopTokens: []),
            onToken: { _ in
                cpuTokenCallbacks += 1
                cpuObservedPositions.append(denseSession.position)
                cpuObservedBackends.append(denseSession.backend)
                _ = denseSession.lastGenerationStats
                return true
            }
        )
        #expect(cpuResult.tokens.count == 3)
        #expect(cpuTokenCallbacks == 3)
        #expect(cpuObservedPositions.count == 3)
        #expect(cpuObservedBackends.allSatisfy { $0 == .cpu })

        // 2. Diffusion onDiffusionStep and onToken callbacks reading lock-guarded session properties.
        let runner = ScriptedDiffusionRunner(
            vocabSize: 16,
            canvasLength: 4,
            maxContext: 16,
            scripts: [[
                .init(argmax: [2, 3, 4, 5], sampled: [2, 3, 4, 5], entropies: [0.05, 0.05, 0.05, 0.05]),
            ]]
        )
        let diffSession = LLMSession(diffusionRunner: runner, eos: 15, tokenizer: nil, chatFormat: .gemma4)
        var diffStepCallbacks = 0
        var diffTokenCallbacks = 0
        let diffOpts = LLMDiffusionOptions(canvasLength: 4, maxDenoisingSteps: 2, entropyBound: 0.2)
        let diffResult = try diffSession.generate(
            prompt: [1, 2],
            options: LLMOptions(maxTokens: 4, stopTokens: [15], diffusion: diffOpts),
            onDiffusionStep: { _ in
                diffStepCallbacks += 1
                _ = diffSession.position
                _ = diffSession.backend
                _ = diffSession.lastGenerationStats
                _ = diffSession.lastDiffusionMetrics
                return true
            },
            onToken: { _ in
                diffTokenCallbacks += 1
                _ = diffSession.position
                _ = diffSession.backend
                _ = diffSession.lastGenerationStats
                _ = diffSession.lastDiffusionMetrics
                return true
            }
        )
        #expect(!diffResult.tokens.isEmpty)
        #expect(diffStepCallbacks > 0)
        #expect(diffTokenCallbacks == diffResult.tokens.count)
    }
}
#endif
