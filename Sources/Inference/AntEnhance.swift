// Speech enhancement networks (family 8) behind AntSession.
#if canImport(AntKernels) && (os(Linux) || os(Android) || os(Windows) || DAL_WASM_ANT || DAL_ANT_NATIVE)
import AntKernels
import Synchronization

/// Clear's network: `spec` float32 [n, 2, freqs, frames], `feat_erb` [n, 1, erb, frames] and `feat_spec`
/// [n, 2, df, frames] give `spec_enhanced` [n, 2, freqs, frames], the real and imaginary planes with frames last (the
/// Core ML export's layout). Each of the n chunks is computed on its own, on one of the pool's threads.
final class EnhanceRunner: AntRunner {
    let net: EnhanceNet
    /// A run owns the network's pool until it returns, so callers sharing the session take turns.
    private let running = Mutex(())

    /// Threads: every CPU the profile gives its encoders, unless the options say; a batch's chunks split across them.
    init(path: String, options o: AntOptions) throws {
        let profile = CPUProfile.current
        net = try EnhanceNet(path: path, threads: o.threads > 0 ? o.threads : profile.encoderThreads * profile.encodeDepth)
        dimensions = ["frames": net.frames, "freqs": net.freqs, "erb": net.erb, "df": net.df, "threads": net.threads]
    }

    /// frames, freqs, erb and df from the file, and the threads a batch splits across. Set once at init.
    let dimensions: [String: Int]

    func inputWidth(_ name: String) -> Int? {
        switch name {
        case "spec": net.freqs
        case "feat_erb": net.erb
        case "feat_spec": net.df
        default: nil
        }
    }

    func run(inputs: [String: Tensor], outputs: [String]) throws -> [Tensor] {
        guard outputs == ["spec_enhanced"] else {
            throw InferenceError.invalidTensor("an enhance file gives spec_enhanced, not \(outputs)")
        }
        let T = net.frames, F = net.freqs, E = net.erb, D = net.df
        func planes(_ name: String, _ c: Int, _ rows: Int, n: Int?) throws -> (values: [Float], n: Int) {
            guard let t = inputs[name], t.shape.count == 4, n == nil || t.shape[0] == n!, t.shape[1] == c, t.shape[2] == rows,
                  t.shape[3] == T, let v = t.float32Values else {
                throw InferenceError.invalidTensor("\(name) must be float32 [\(n.map(String.init) ?? "n"), \(c), \(rows), \(T)]")
            }
            return (v, t.shape[0])
        }
        let spec = try planes("spec", 2, F, n: nil)
        let n = spec.n
        let erb = try planes("feat_erb", 1, E, n: n).values, dfs = try planes("feat_spec", 2, D, n: n).values
        guard n > 0 else { return [Tensor(float32: [], shape: [0, 2, F, T])] }
        var out = [Float](repeating: 0, count: n * 2 * F * T)
        spec.values.withUnsafeBufferPointer { sp in erb.withUnsafeBufferPointer { ep in dfs.withUnsafeBufferPointer { dp in
            out.withUnsafeMutableBufferPointer { op in
                running.withLock { _ in
                    net.run(n: n, spec: sp.baseAddress!, featErb: ep.baseAddress!, featSpec: dp.baseAddress!, into: op.baseAddress!)
                }
            }
        } } }
        return [Tensor(float32: out, shape: [n, 2, F, T])]
    }
}
#endif
