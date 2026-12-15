/// What every model declares about itself, whether or not it downloads files
/// or runs on an inference runtime: the facts a license names.
///
/// A model with files to download declares a `ModelDeclaration`, which adds
/// them. A model that ships its weights in the package (Tongue) stops here, so
/// it needs the base core only.
public protocol ModelIdentity: Sendable {
    /// Canonical lowercase id: Hub repo suffix, npm/Maven coordinate, directory
    /// name, the model a license names. Everything else derives from it.
    static var id: String { get }
    /// Capitalized name: Swift products, native library names, docs.
    static var product: String { get }
    /// Pinned model revision the SDK is built against (a `v`-prefixed tag).
    static var revision: String { get }
    /// The SDK's released version, as published to npm and Maven.
    /// `ModelCatalogTests` checks it against
    /// `packages/<id>-node/package.json` and `packages/<id>-kotlin/build.gradle.kts`.
    static var sdkVersion: String { get }
    /// One line describing what the model does.
    static var summary: String { get }
}

public extension ModelIdentity {
    /// Hugging Face repo id, e.g. `"desert-ant-labs/redact"`.
    static var repo: String { "desert-ant-labs/\(id)" }

    /// This model's identity for licensing: the catalog id and revision a grant
    /// names. Derived, so a model cannot forget it (which would skip its license)
    /// or let it go stale.
    static var sdkInfo: SDKInfo {
        SDKInfo(name: product, version: sdkVersion, model: id, modelVersion: revision)
    }
}
