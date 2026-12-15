#if canImport(Darwin)
/// Intel Mac slices lack Swift's Float16, but the weights use IEEE binary16 on every Mac.
enum Half {
    @inline(__always) static func bits(_ value: Float) -> UInt16 {
        #if arch(x86_64)
        portableBits(value)
        #else
        Float16(value).bitPattern
        #endif
    }

    @inline(__always) static func value(_ bits: UInt16) -> Float {
        #if arch(x86_64)
        portableValue(bits)
        #else
        Float(Float16(bitPattern: bits))
        #endif
    }

    static func portableBits(_ value: Float) -> UInt16 {
        let sign = UInt16(value.bitPattern >> 16) & 0x8000
        let magnitude = value.magnitude
        if magnitude.isNaN { return sign | 0x7e00 }
        if magnitude >= 65520 { return sign | 0x7c00 }
        if magnitude < 0x1p-14 {
            // At 0.5 the Float spacing equals one binary16 subnormal step, so the addition rounds to even.
            return sign | UInt16((magnitude + 0.5).bitPattern - Float(0.5).bitPattern)
        }
        // Rebase the exponent from 127 to 15 and round the discarded 13 bits to nearest, ties to even.
        let bits = magnitude.bitPattern - (112 << 23)
        return sign | UInt16((bits + 0xfff + ((bits >> 13) & 1)) >> 13)
    }

    static func portableValue(_ bits: UInt16) -> Float {
        let magnitude = UInt32(bits & 0x7fff)
        let sign = UInt32(bits & 0x8000) << 16
        if magnitude < 0x400 {
            return Float(bitPattern: sign | (Float(magnitude) * 0x1p-24).bitPattern)
        }
        let bias: UInt32 = magnitude >= 0x7c00 ? 224 : 112
        return Float(bitPattern: sign | ((magnitude << 13) + (bias << 23)))
    }
}
#endif
