// The base core: what every model loads, whether or not it runs on an inference
// runtime. Licensing, the API key, the install and device ids, logging, and the
// platform plumbing under them (HTTP, storage, JSON, the Android host bridge).
//
// `DesertAnt` is this plus the model store and the inference runtime, and
// re-exports it, so a model on the Ant Kernels or Core ML still imports one
// module. A model with no runtime and no download (Tongue) imports this
// one, and so links neither.

// Environment, HTTP, logging, and licensing.
@_exported import PlatformSupport
@_exported import Usage
@_exported import JSON

// The Android JNI harness (empty off Android) and the length-prefixed buffer
// its calls cross in.
@_exported import FFIBuffer
@_exported import HostBridge
