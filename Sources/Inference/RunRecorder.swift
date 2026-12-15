// Which graphs a model call ran, and on which processors, for the hosts' per-run
// records (DesertAnt.recentRuns() in Kotlin and in Node). The Ant Kernels
// report their backend; Core ML places work itself and says nothing about it,
// so its graphs carry no processors.

/// Processor bits shared with the host bindings.
public struct ProcessorSet: OptionSet, Sendable, Hashable {
    public let rawValue: Int32
    public init(rawValue: Int32) { self.rawValue = rawValue }

    public static let cpu = ProcessorSet(rawValue: 1)
    public static let gpu = ProcessorSet(rawValue: 2)
    public static let npu = ProcessorSet(rawValue: 4)
    static let known: ProcessorSet = [.cpu, .gpu, .npu]
}

/// Where one compiled graph runs, fixed when it is compiled.
public struct GraphPlacement: Sendable, Equatable {
    /// Why a graph that asked for an accelerator runs on the CPU, in the codes
    /// the hosts read.
    public enum Fallback: Int32, Sendable {
        case virtualDevice = 1
        case compileFailed = 2
        case buffersUnavailable = 3
        /// The accelerator's library never loaded.
        case acceleratorMissing = 4
    }

    /// The model file, plus the signature when the file has several.
    public let graph: String
    public let requested: ProcessorSet
    /// Empty when the runtime could not say where an accelerated compile runs.
    public let processors: ProcessorSet
    public let fallback: Fallback?
    /// On the Ant Kernels, the backend and what it runs on: the CPU's instruction set, or the GPU, its driver and the
    /// windows a batch with the CPU encoders beside it.
    public let backend: String?

    public init(graph: String, requested: ProcessorSet, processors: ProcessorSet, fallback: Fallback?, backend: String? = nil) {
        self.graph = graph
        self.requested = requested
        self.processors = processors
        self.fallback = fallback
        self.backend = backend
    }

    /// `registered` and
    /// `nonCpuFullyAccelerated` are -1 where the runtime was not asked. Without
    /// `registered` an accelerated compile's placement is unknown (no
    /// processors), because a compiled GPU|CPU set doesn't prove a GPU
    /// accelerator loaded.
    ///
    /// GPU and CPU together means the runtime left part of the graph on the CPU,
    /// or could not say it left none there.
    public static func resolve(requested: Int32, compiled: Int32, registered: Int32,
                               nonCpuFullyAccelerated: Int32, fallback: Int32)
        -> (processors: ProcessorSet, fallback: Fallback?)
    {
        if fallback != 0 { return (.cpu, Fallback(rawValue: fallback)) }
        let accelerators = ProcessorSet(rawValue: compiled).intersection(.known).subtracting(.cpu)
        if accelerators.isEmpty { return (.cpu, nil) }
        if registered < 0 { return ([], nil) }
        let loaded = accelerators.intersection(ProcessorSet(rawValue: registered))
        if loaded.isEmpty { return (.cpu, .acceleratorMissing) }
        return (nonCpuFullyAccelerated == 1 ? loaded : loaded.union(.cpu), nil)
    }

    /// A model file's name alone, on any platform's separators: the directory
    /// is the user's cache, which a log line has no business carrying. A model
    /// from memory is named by its size, so two of them in one call stay apart.
    public static func graphName(modelPath: String, modelBytes: [UInt8]?) -> String {
        if let modelBytes { return "in-memory model (\(modelBytes.count) bytes)" }
        let file = modelPath.split(whereSeparator: { $0 == "/" || $0 == "\\" }).last.map(String.init)
        return file ?? "model"
    }

    /// A graph Core ML runs, which places it itself and does not say where.
    public static func coreML(graph: String) -> GraphPlacement {
        GraphPlacement(graph: graph, requested: [], processors: [], fallback: nil)
    }

    /// A graph the Ant Kernels run: on the CPU, as asked.
    public static func antKernels(graph: String, backend: String? = nil) -> GraphPlacement {
        GraphPlacement(graph: graph, requested: .cpu, processors: .cpu, fallback: nil, backend: backend)
    }

    /// A graph the Ant Kernels run on a GPU, with `cpuSlots` CPU encoders beside it (CPU and GPU then).
    public static func antKernelsGPU(graph: String, backend: String, cpuSlots: Int) -> GraphPlacement {
        GraphPlacement(graph: graph, requested: .gpu, processors: cpuSlots > 0 ? [.gpu, .cpu] : .gpu, fallback: nil, backend: backend)
    }
}

extension [GraphPlacement] {
    /// Whether these are one run of each of `graphs`, in order, on the Ant Kernels' CPU path. Only the fields every
    /// build records are compared, so a model's test holds on a build that also records the backend that ran it.
    package func ranOnAntKernels(_ graphs: String...) -> Bool {
        count == graphs.count && zip(self, graphs).allSatisfy { placement, graph in
            let ant = GraphPlacement.antKernels(graph: graph)
            return placement.graph == ant.graph && placement.requested == ant.requested
                && placement.processors == ant.processors && placement.fallback == ant.fallback
        }
    }
}

#if !os(WASI)
/// Collects the placements of the graphs one model call runs, once per graph
/// however many times it runs (Voz's decoder steps hundreds of times a call).
/// Two graphs are one only when everything about them matches: a name can
/// repeat (two files called `encoder.antk`), and the one that fell back to the
/// CPU must not hide behind the one that did not.
/// `nativeRun` binds a fresh one around each call as
/// `InferenceContext.runRecorder`.
public final class RunRecorder: @unchecked Sendable {
    private let lock = PlatformMutex()
    private var graphs: [GraphPlacement] = []

    public init() {}

    public func record(_ placement: GraphPlacement) {
        lock.lock()
        defer { lock.unlock() }
        // A handful of graphs per model, so a scan beats a dictionary.
        if !graphs.contains(placement) { graphs.append(placement) }
    }

    /// The graphs recorded so far, in the order they first ran.
    public var recorded: [GraphPlacement] {
        lock.lock()
        defer { lock.unlock() }
        return graphs
    }
}
#endif
