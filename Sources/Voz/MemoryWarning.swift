#if os(Android) || os(WASI)
// Do not import Foundation on Android: it pulls in the full ICU payload.
// Use FoundationEssentials to keep ICU out of the SDK.
import FoundationEssentials
#else
import Foundation
#endif

/// What Voz does on the system's memory warning (iOS's, or Android's onTrimMemory through the Kotlin SDK), as Title
/// does: it releases what it can load again (the GPU's encoder and decoder on Android and Linux, the narrow decode
/// steps on Apple platforms) and runs on what stays (the CPU kernels, the full decode step). The first transcription
/// that starts once `reopenInterval` has passed loads them again, and a load that fails is tried again an interval
/// later.
enum VozMemory {
    static let reopenInterval: TimeInterval = 600
}
