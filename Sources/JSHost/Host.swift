// The contract between a wasm core and its JavaScript host. Declared with
// BridgeJS, so the build generates both the Swift call glue and the TypeScript
// type the JS host must satisfy (`dist/bridge-js.d.ts`, `Imports`).
//
// The host arrives through `getImports()` at instantiation rather than on a
// global: `globalThis` is shared by every SDK on a page, while imports belong to
// one instantiated module, so there is nothing to collide.
//
// The JS host is late-bound: a module instantiates at import time, but its
// session only exists once the app calls `load()`. No shipping host implements
// this contract: ant-web's worker answers every `JSHost` import with an error,
// because an Ant Kernels core opens its sessions in wasm.
#if os(WASI)
import JavaScriptKit

/// A tensor crossing to or from the JS host. Bytes cross raw (host byte order),
/// so the host rebuilds typed arrays over `data.buffer` with no per-element
/// marshalling; `type` is the ``Tensor.Element`` raw value ("float32", "int32",
/// "int64", "uint8").
@JS public struct HostTensor {
    public var data: JSUint8Array
    public var dims: [Int]
    public var type: String

    public init(data: JSUint8Array, dims: [Int], type: String) {
        self.data = data
        self.dims = dims
        self.type = type
    }
}

/// The model host: how a wasm core compiles and runs its models.
///
/// `createSessionFrom*` are two methods rather than one taking a path-or-bytes
/// union, because a union is not expressible in the bridge: node hands over the
/// cached file path, the browser the model bytes it fetched.
///
/// `name` keys a compiled model, so one core can hold several (Face's detector
/// and embedder): the artifact's file name, or empty for the model the page
/// compiled itself (the `modelBaseUrl` path). It comes last so a host that
/// ignores it still serves a core with one model.
@JSClass public struct DalModelHost {
    /// Compile the model at a cached path (node).
    @JSFunction public func createSessionFromPath(_ path: String, _ name: String) async throws(JSException)

    /// Compile the model from its bytes (browser).
    @JSFunction public func createSessionFromBytes(_ bytes: JSUint8Array, _ name: String) async throws(JSException)

    /// The last-dimension extent the compiled model declares for the input named `input`, or 0 when it
    /// declares none. Synchronous: the model is compiled by the time a session asks. A model whose input
    /// is narrower than its window (the Neural-Engine-style tiled graphs) is recognised by this.
    @JSFunction public func inputWidth(_ input: String, _ name: String) throws(JSException) -> Int

    /// Run a compiled model over named input tensors, returning named outputs.
    @JSFunction public func run(
        _ inputs: [String: HostTensor], _ name: String
    ) async throws(JSException) -> [String: HostTensor]

    /// Run one named signature of a compiled model: a model that carries one
    /// graph per task (Eye) compiles once and runs each by name.
    @JSFunction public func runSignature(
        _ signature: String, _ inputs: [String: HostTensor], _ name: String
    ) async throws(JSException) -> [String: HostTensor]
}

/// The host the JS seam supplied at instantiation.
@JSGetter public var dalModelHost: DalModelHost
#endif
