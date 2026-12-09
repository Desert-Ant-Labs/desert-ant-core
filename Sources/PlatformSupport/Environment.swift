import CStrings

#if os(Android)
import Android
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Darwin)
import Darwin
#elseif canImport(WASILibc)
import WASILibc
#elseif os(Windows)
import WinSDK
#endif

/// Read a process environment variable without importing Foundation or a
/// platform C module in model code.
public func environmentVariable(_ name: String) -> String? {
#if os(Windows)
    // The Win32 call, not the CRT's getenv family: the CRT answers from its
    // own copy of the environment, taken when it started, so it never sees a
    // variable the host set since through Win32, as Node's process.env does.
    // _putenv_s writes both, so nothing set through the CRT is lost here.
    name.withCString(encodedAs: UTF16.self) { key in
        var buffer = [WCHAR](repeating: 0, count: 256)
        while true {
            // Zero is both "not set" and "set to nothing"; only the error tells them apart.
            SetLastError(DWORD(ERROR_SUCCESS))
            let length = Int(GetEnvironmentVariableW(key, &buffer, DWORD(buffer.count)))
            if length == 0 { return GetLastError() == DWORD(ERROR_ENVVAR_NOT_FOUND) ? nil : "" }
            if length < buffer.count { return String(decoding: buffer[..<length], as: UTF16.self) }
            // Too small: the return was the size the value needs.
            buffer = [WCHAR](repeating: 0, count: length)
        }
    }
#else
    name.withCString { key in
        getenv(key).map { decodeCString($0) }
    }
#endif
}
