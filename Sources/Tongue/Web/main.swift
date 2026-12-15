#if os(WASI)
import JavaScriptEventLoop

// Tongue's WebAssembly entry point. Its exported surface is in `Bridge.swift`.

JavaScriptEventLoop.installGlobalExecutor()
#endif
