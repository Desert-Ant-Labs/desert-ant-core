#if canImport(CAntGPU)
import AntKernels
import CAntGPU
import CAntKernels

public enum LLMVulkanError: Error, Equatable, CustomStringConvertible {
    case unsupported(String)
    case gpu(String)
    case format(String)

    public var description: String {
        switch self {
        case .unsupported(let m): "LLMVulkan unsupported: \(m)"
        case .gpu(let m): "LLMVulkan GPU error: \(m)"
        case .format(let m): "LLMVulkan format error: \(m)"
        }
    }
}

public final class LLMVulkanContext: @unchecked Sendable {
    private let ctx: OpaquePointer
    public let deviceName: String

    public static var isAvailable: Bool {
        (try? LLMVulkanContext()) != nil
    }

    public init(deviceIndex: Int = -1) throws {
        var code: Int32 = 0
        var err = [CChar](repeating: 0, count: 256)
        guard let c = al_open(Int32(deviceIndex), &code, &err, Int32(err.count)) else {
            let len = err.firstIndex(of: 0) ?? err.count
            let msg = String(decoding: err.prefix(len).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            if code == AG_NO_LOADER || code == AG_NO_DEVICE || code == AG_UNSUPPORTED {
                throw LLMVulkanError.unsupported(msg)
            }
            throw LLMVulkanError.gpu(msg)
        }
        self.ctx = c
        self.deviceName = String(cString: al_device_name(c))
    }

    deinit {
        al_close(ctx)
    }

    private static func byteSizes(for mat: AntLLMMatrix) -> (codes: Int, scales: Int, high: Int) {
        let r = mat.rows, c = mat.cols
        switch mat.kind {
        case .q4, .nl4: return (r * c / 2, r * (c / 32) * 2, 0)
        case .q5: return (r * c / 2, r * (c / 32) * 2, r * c / 8)
        case .q8: return (r * c, r * (c / 32) * 2, 0)
        case .nl3: return (r * c / 4, r * (c / 32) * 2, r * c / 8)
        case .nl2: return (r * c / 4, r * (c / 32) * 2, 0)
        case .nv4: return (r * c / 2, r * (c / 16), 0)
        case .mx8: return (r * c, r * (c / 32), 0)
        case .f16: return (r * c * 2, 0, 0)
        case .f32: return (r * c * 4, 0, 0)
        }
    }

    public func matvec(_ mat: AntLLMMatrix, x: [Float], outerScale: Float = 1.0) throws -> [Float] {
        guard x.count == mat.cols else {
            throw LLMVulkanError.format("matvec x.count \(x.count) != cols \(mat.cols)")
        }
        let sizes = Self.byteSizes(for: mat)
        var y = [Float](repeating: 0, count: mat.rows)
        let st = x.withUnsafeBufferPointer { xp in
            y.withUnsafeMutableBufferPointer { yp in
                al_matvec(ctx, mat.kind.rawValue, Int32(mat.rows), Int32(mat.cols),
                          mat.codes, sizes.codes,
                          mat.scales, sizes.scales,
                          mat.high, sizes.high,
                          outerScale, xp.baseAddress!, yp.baseAddress!, 0)
            }
        }
        guard st == AG_OK else {
            throw LLMVulkanError.gpu("al_matvec failed (\(st))")
        }
        return y
    }

    public func rmsNorm(_ x: [Float], weight: [Float]?, weightOffset: Float = 0, eps: Float = 1e-6) throws -> [Float] {
        guard !x.isEmpty else { throw LLMVulkanError.format("rmsNorm empty input") }
        if let weight, weight.count != x.count {
            throw LLMVulkanError.format("rmsNorm weight count mismatch")
        }
        var out = [Float](repeating: 0, count: x.count)
        let st: Int32 = x.withUnsafeBufferPointer { xp in
            out.withUnsafeMutableBufferPointer { op in
                if let weight {
                    return weight.withUnsafeBufferPointer { wp in
                        al_rms_norm(ctx, xp.baseAddress!, wp.baseAddress!, weightOffset, eps, Int32(x.count), op.baseAddress!)
                    }
                }
                return al_rms_norm(ctx, xp.baseAddress!, nil, weightOffset, eps, Int32(x.count), op.baseAddress!)
            }
        }
        guard st == AG_OK else {
            throw LLMVulkanError.gpu("al_rms_norm failed (\(st))")
        }
        return out
    }
}
#endif
