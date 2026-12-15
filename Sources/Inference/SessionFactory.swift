import ModelStore
import Usage
#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows))
import AntKernels
#endif

// The platform seam for building sessions, so model SDKs never name a concrete
// session type (and need no platform conditionals): declare the artifact per
// platform as data, resolve the files, and ask for "this platform's session".

/// The extension of an Ant Kernels file (``AntSession``), whatever its model family.
public let antKernelsExtension = ".antk"

/// The message for an app whose SDK is too old for `file`, one of `model`'s Ant Kernels files, when `error` says so;
/// nil for any other error.
package func antKernelsNeedNewerSDK(_ error: any Error, model: String, file: String, sdk: String) -> String? {
    #if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows))
    (error as? AntKernelsError)?.needsNewerSDK(model: model, file: file, sdk: sdk)
    #else
    nil
    #endif
}

/// This platform's inference session for a model artifact on disk: Core ML on
/// Apple platforms, and ``AntSession`` for an Ant Kernels file on Android,
/// Linux, and Windows.
public func inferenceSession(modelPath: String, computeUnits: ComputeUnits = .all,
                             functionName: String? = nil,
                             sdk: SDKInfo = SDKInfo()) throws -> any InferenceSession {
    try inferenceSession(modelPath: modelPath, computeUnits: computeUnits,
                         gpuPrecision: .fp16WithFp32Accumulation, functionName: functionName, sdk: sdk)
}

package func inferenceSession(modelPath: String, computeUnits: ComputeUnits = .all,
                              gpuPrecision: GPUPrecision, functionName: String? = nil,
                              sdk: SDKInfo = SDKInfo()) throws -> any InferenceSession {
    #if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows))
    if modelPath.hasSuffix(antKernelsExtension) { return licensed(try AntSession(modelPath: modelPath), sdk: sdk) }
    #endif
    #if canImport(CoreML)
    if modelPath.hasSuffix(".aimodel") {
        #if canImport(CoreAI)
        if #available(macOS 27.0, iOS 27.0, tvOS 27.0, visionOS 27.0, watchOS 27.0, *) {
            return licensed(try CoreAISession(modelPath: modelPath, computeUnits: computeUnits), sdk: sdk)
        }
        #endif
        throw InferenceError.sessionUnavailable("Core AI assets need iOS 27 / macOS 27")
    }
    return licensed(try CoreMLSession(modelPath: modelPath, computeUnits: computeUnits,
                                     functionName: functionName), sdk: sdk)
    #else
    throw InferenceError.sessionUnavailable("no on-device inference runtime on this platform")
    #endif
}

public func inferenceSession(modelBytes: [UInt8], sdk: SDKInfo = SDKInfo()) throws -> any InferenceSession {
    throw InferenceError.sessionUnavailable("in-memory model bytes are unsupported on this platform")
}

#if os(WASI)
/// An inference session driven by the JS host, for SDKs that had the host
/// compile the model itself (the `modelBaseUrl` path) rather than going through
/// `StoredModel.inferenceSession(model:)`. It is licensed like every other
/// platform's session.
public func inferenceSession(sdk: SDKInfo = SDKInfo()) throws -> any InferenceSession {
    licensed(JSInferenceSession(), sdk: sdk)
}

/// One signature of the model the JS host compiled itself, for a model with one
/// graph per task (the `modelBaseUrl` path of ``StoredModel/inferenceSessions(model:functions:computeUnits:sdk:)``).
public func inferenceSession(signature: String, sdk: SDKInfo = SDKInfo()) -> any InferenceSession {
    licensed(JSInferenceSession(signature: signature), sdk: sdk)
}

/// Another model the JS host compiled itself, by its file name: a core with more
/// than one artifact (Face's detector and embedder) on the `modelBaseUrl` path.
public func inferenceSession(model: String, signature: String? = nil, sdk: SDKInfo = SDKInfo()) -> any InferenceSession {
    licensed(JSInferenceSession(model: model, signature: signature), sdk: sdk)
}
#endif

public extension StoredModel {
    /// Build this platform's inference session for the resolved `model`
    /// artifact (a repo-relative file name). On Apple platforms that is Core
    /// ML; on Android, Linux and Windows, the Ant Kernels; on wasm an `.antk`
    /// file opens on the Ant Kernels' wasm build, and any other artifact goes to
    /// the JS host through the typed contract in `Sources/JSHost/Host.swift`. This is the one call a
    /// model SDK makes to go from resolved files to a runnable session.
    func inferenceSession(model: String, computeUnits: ComputeUnits = .all,
                          functionName: String? = nil,
                          sdk: SDKInfo = SDKInfo()) async throws -> any InferenceSession {
        try await inferenceSession(model: model, computeUnits: computeUnits,
                                   gpuPrecision: .fp16WithFp32Accumulation,
                                   functionName: functionName, sdk: sdk)
    }
}

package extension StoredModel {
    /// The same, with an explicit ``GPUPrecision``.
    func inferenceSession(model: String, computeUnits: ComputeUnits = .all,
                          gpuPrecision: GPUPrecision, functionName: String? = nil,
                          sdk: SDKInfo = SDKInfo()) async throws -> any InferenceSession {
        #if os(WASI)
        try await createJavaScriptSession(modelFile: model, name: JSInferenceSession.namespace + path(model))
        return licensed(JSInferenceSession(model: path(model)), sdk: sdk)
        #else
        return try Inference.inferenceSession(modelPath: path(model), computeUnits: computeUnits,
                                              gpuPrecision: gpuPrecision,
                                              functionName: functionName, sdk: sdk)  // already licensed
        #endif
    }
}

// Every session the factory builds starts its model's license checks, which never block the session.
package func licensed(_ session: any InferenceSession, sdk: SDKInfo) -> any InferenceSession {
    licenseOnLoad(sdk)
    return LicensedSession(base: session, sdk: sdk)
}

public extension StoredModel {
    func inferenceSessions(model: String, functions: [String], computeUnits: ComputeUnits = .all,
                           sdk: SDKInfo = SDKInfo()) async throws -> [String: any InferenceSession] {
        #if os(WASI)
        try await createJavaScriptSession(modelFile: model, name: JSInferenceSession.namespace + path(model))
        return Dictionary(uniqueKeysWithValues: functions.map {
            ($0, licensed(JSInferenceSession(model: path(model), signature: $0), sdk: sdk))
        })
        #elseif canImport(CoreML)
        var sessions: [String: any InferenceSession] = [:]
        for function in functions {
            sessions[function] = try Inference.inferenceSession(
                modelPath: path(model), computeUnits: computeUnits, functionName: function, sdk: sdk)
        }
        return sessions
        #else
        throw InferenceError.sessionUnavailable("no on-device inference runtime on this platform")
        #endif
    }
}
