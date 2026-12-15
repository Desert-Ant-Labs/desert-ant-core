#if os(WASI)
import FoundationEssentials
import JavaScriptEventLoop
import JavaScriptKit

// Voz's browser core: the same `Pipeline` every platform runs, on the Ant Kernels' wasm build (Engine+AntWeb.swift),
// over the file ant-web's worker fetched into this module's memory. build:wasm builds it once per instruction set with
// DAL_WASM_ANT set; any other wasm build has no way to load a model (Bridge.swift).
//
// Not the shared surface in `WasmBindings`, which assumes a byte payload through one `run`. Voz returns a transcript
// with a word list and reads audio in pieces, so it exports its own BridgeJS-generated `@JS` surface. That surface
// lives in `Bridge.swift`.

JavaScriptEventLoop.installGlobalExecutor()
#endif
