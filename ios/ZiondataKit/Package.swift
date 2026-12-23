// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "ZiondataKit",
    platforms: [.iOS(.v17)],
    products: [.library(name: "ZiondataKit", targets: ["ZiondataKit"])],
    targets: [
        .target(name: "ZiondataKit"),
        .testTarget(name: "ZiondataKitTests", dependencies: ["ZiondataKit"]),
    ]
)
