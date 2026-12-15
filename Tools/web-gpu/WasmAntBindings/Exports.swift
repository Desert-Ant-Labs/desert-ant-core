#if os(WASI)
import Inference
import JavaScriptKit
import WASILibc

// WEB PROTOTYPE: the exports a model core needs to load an Ant Kernels file the page streams into its
// memory. A target of its own, in DAL_WASM_SIMD's build only, so the shipping cores' exports stay `WasmCore`.

/// Room for an Ant Kernels file in this module's memory, 64-byte aligned, for the page to write the file into as it
/// streams (0 when there is no room); never freed.
@JS public func antAlloc(bytes: Int) -> Int {
    guard bytes > 0, let p = malloc(bytes + 64) else { return 0 }
    return (Int(bitPattern: p) + 63) & ~63
}

/// The file the page wrote at `pointer` is the model's Ant Kernels file `name` (as its catalog names it): the next
/// `createSelfHosted` runs on a session over it.
@JS public func antRegister(name: String, pointer: Int, bytes: Int) {
    antRegisterWebFile(name: name, pointer: pointer, bytes: bytes)
}
#endif
