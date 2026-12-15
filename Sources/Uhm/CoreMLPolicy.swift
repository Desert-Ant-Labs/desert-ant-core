import DesertAnt

extension UhmModel {
    package static let runtimePolicy = CoreMLPolicy.policy(today: .cpuAndNPU)
    package static let labelerID = "uhm-labeler"
    package static let labelerPolicy = CoreMLPolicy.policy(today: .all)
}
