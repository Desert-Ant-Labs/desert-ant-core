import DesertAnt

/// A binding whose model takes the compute units the host picked (the Kotlin SDK's `computeUnits`).
public protocol ComputeUnitsBinding: ModelBinding {
    /// `make(cacheRoot:directory:)`, on `computeUnits`.
    static func make(cacheRoot: String?, directory: String?, computeUnits: ComputeUnits) -> any BoundModel

    /// `make(variant:cacheRoot:directory:)`, on `computeUnits`. A binding with variants implements it, or its
    /// variants open as with `.all`.
    static func make(variant: String, cacheRoot: String?, directory: String?, computeUnits: ComputeUnits) -> (any BoundModel)?
}

public extension ComputeUnitsBinding {
    static func make(variant: String, cacheRoot: String?, directory: String?, computeUnits: ComputeUnits) -> (any BoundModel)? {
        make(variant: variant, cacheRoot: cacheRoot, directory: directory)
    }

    /// The instance a host asks for by `id`, the model or one of its variants, on `computeUnits`.
    static func make(id: String?, cacheRoot: String?, directory: String?, computeUnits: ComputeUnits) -> (any BoundModel)? {
        guard let id else { return nil }
        if id == Self.id { return make(cacheRoot: cacheRoot, directory: directory, computeUnits: computeUnits) }
        guard id.hasPrefix(Self.id + "/") else { return nil }
        return make(variant: String(id.dropFirst(Self.id.count + 1)), cacheRoot: cacheRoot, directory: directory,
                    computeUnits: computeUnits)
    }
}
