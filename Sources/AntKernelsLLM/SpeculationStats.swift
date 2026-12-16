import AntKernels
/// What speculative decoding did in a model's last call: verify rounds, drafted tokens and accepted drafts.
public struct SpeculationStats: Sendable, Equatable {
    public var rounds: Int
    public var drafted: Int
    public var accepted: Int

    public init(rounds: Int = 0, drafted: Int = 0, accepted: Int = 0) {
        self.rounds = rounds
        self.drafted = drafted
        self.accepted = accepted
    }
}
