import DesertAnt

extension FaceModel {
    package static let detectorID = "face-detect"
    package static let embedderID = "face-embed"

    package static let detectorPolicy = CoreMLPolicy.policy(today: .all)
    package static let embedderPolicy = CoreMLPolicy.policy(today: .all)
}
