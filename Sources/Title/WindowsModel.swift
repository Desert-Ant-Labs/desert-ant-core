#if os(Windows)
import CTitleRuntime
import CRT
import DesertAnt
import Foundation
import Synchronization

/// LiteRT-LM engine for the Windows Title SDK.
///
/// The Android and Linux SDKs use the same C bridge. Windows ships the same
/// `litert/title.litertlm` bundle and loads `litert-lm.dll` from beside the
/// executable or from the loader path.
final class LiteRTTitle: @unchecked Sendable {
    private static let contextTokens: Int32 = 1280
    private let engine: OpaquePointer
    private let lock = Mutex(())

    init(path: String) throws {
        var error = [CChar](repeating: 0, count: 512)
        guard let engine = dal_title_open(path, "cpu", Self.contextTokens, &error, error.count) else {
            throw InferenceError.sessionUnavailable(Self.message(error))
        }
        self.engine = engine
        licenseOnLoad(TitleModel.sdkInfo)
    }

    deinit { dal_title_close(engine) }

    func describe(_ text: String, maxTokens: Int) throws -> Card {
        try lock.withLock { _ in
            try Task.checkCancellation()
            let budget = Int(Self.contextTokens) - maxTokens - 1
            guard let prompt = try Titles.fittedAndroidPrompt(text, budget: budget, tokenCount: tokenCount) else {
                throw InferenceError.runFailed("Title's instructions exceed the context budget")
            }
            licenseOnRun(TitleModel.sdkInfo, deviceId: InferenceContext.deviceId)
            var error = [CChar](repeating: 0, count: 512)
            guard let reply = dal_title_generate(engine, prompt, prompt.utf8.count, Int32(maxTokens), &error, error.count) else {
                throw InferenceError.runFailed(Self.message(error))
            }
            defer { free(reply) }
            try Task.checkCancellation()
            return Titles.parse(String(cString: reply))
        }
    }

    private func tokenCount(_ prompt: String) throws -> Int {
        var error = [CChar](repeating: 0, count: 512)
        let count = dal_title_token_count(engine, prompt, &error, error.count)
        guard count >= 0 else { throw InferenceError.runFailed(Self.message(error)) }
        return Int(count)
    }

    private static func message(_ bytes: [CChar]) -> String {
        bytes.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
    }
}
#endif
