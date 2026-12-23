// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "OpenplaudNative",
    platforms: [.iOS(.v15)],
    products: [
        .library(
            name: "OpenplaudNative",
            targets: ["OpenPlaudNativePlugin"]
        )
    ],
    dependencies: [
        .package(url: "https://github.com/ionic-team/capacitor-swift-pm.git", from: "8.0.0")
    ],
    targets: [
        .target(
            name: "OpenPlaudNativePlugin",
            dependencies: [
                .product(name: "Capacitor", package: "capacitor-swift-pm"),
                .product(name: "Cordova", package: "capacitor-swift-pm")
            ],
            path: "ios/Sources/OpenPlaudNativePlugin",
            linkerSettings: [
                .linkedLibrary("sqlite3")
            ]
        ),
        .testTarget(
            name: "OpenPlaudNativePluginTests",
            dependencies: ["OpenPlaudNativePlugin"],
            path: "ios/Tests/OpenPlaudNativePluginTests"
        )
    ]
)
