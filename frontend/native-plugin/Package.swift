// swift-tools-version: 5.9
import Foundation
import PackageDescription

let skipLlama = ProcessInfo.processInfo.environment["OPENPLAUD_SKIP_LLAMA"] == "1"
let llamaXCFrameworkPath = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent()
    .appendingPathComponent("Frameworks/llama.xcframework")
    .path
let useLlama = !skipLlama && FileManager.default.fileExists(atPath: llamaXCFrameworkPath)

var pluginDependencies: [Target.Dependency] = [
    .product(name: "Capacitor", package: "capacitor-swift-pm"),
    .product(name: "Cordova", package: "capacitor-swift-pm")
]
if useLlama {
    pluginDependencies.append(.target(name: "llama"))
}

var targets: [Target] = [
    .target(
        name: "OpenPlaudNativePlugin",
        dependencies: pluginDependencies,
        path: "ios/Sources/OpenPlaudNativePlugin",
        linkerSettings: [
            .linkedLibrary("sqlite3"),
            .linkedLibrary("c++"),
            .linkedFramework("Accelerate"),
            .linkedFramework("Metal"),
            .linkedFramework("MetalKit")
        ]
    ),
    .testTarget(
        name: "OpenPlaudNativePluginTests",
        dependencies: ["OpenPlaudNativePlugin"],
        path: "ios/Tests/OpenPlaudNativePluginTests"
    )
]
if useLlama {
    targets.append(
        .binaryTarget(
            name: "llama",
            path: "Frameworks/llama.xcframework"
        )
    )
}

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
    targets: targets
)
