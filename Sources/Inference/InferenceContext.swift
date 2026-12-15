// What a runtime adds to the per-call context. `InferenceContext` itself, with
// the device id, is the base core's (Sources/Usage).

@_exported import Usage

#if !os(WASI)
extension InferenceContext {
    /// Where the current call's sessions report the processors they ran
    /// on, or `nil` when nobody is recording. A task-local, so the work a call
    /// hands to `Task.detached` has to bind it again to be counted.
    @TaskLocal public static var runRecorder: RunRecorder?
}

// An older @desert-ant-labs/core binds this symbol at load, so it stays, as a no-op.
@_cdecl("dal_call_group_end")
public func dal_call_group_end(_ id: UnsafePointer<CChar>?) {}
#endif
