// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "FlowSwift",
    platforms: [.macOS(.v14)],
    dependencies: [
        .package(url: "https://github.com/FluidInference/FluidAudio.git", exact: "0.18.5"),
    ],
    targets: [
        .target(
            name: "FlowCore",
            dependencies: [
                .product(name: "FluidAudio", package: "FluidAudio"),
            ],
            resources: [
                .copy("Resources/whisper_asr_worker.py"),
                .copy("Resources/cohere_asr_worker.py"),
                .copy("Resources/flow_whisper_runtime.py"),
                .copy("Resources/flow_whisper_transcription.py"),
                .copy("Resources/punctuation_worker.py"),
            ],
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .executableTarget(
            name: "FlowCLI",
            dependencies: ["FlowCore"],
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .executableTarget(
            name: "FlowApp",
            dependencies: ["FlowCore"],
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .testTarget(
            name: "FlowCoreTests",
            dependencies: ["FlowCore"],
            exclude: [
                "test_whisper_runtime.py",
                "test_whisper_transcription.py",
                "test_cohere_asr_worker.py",
                "test_punctuation_worker.py",
            ],
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
    ]
)
