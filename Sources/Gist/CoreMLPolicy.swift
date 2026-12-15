import DesertAnt

extension GistVariant {
    package var runtimePolicy: RuntimePolicy { CoreMLPolicy.policy(today: .all) }
}
