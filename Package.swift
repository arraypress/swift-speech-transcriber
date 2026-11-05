// swift-tools-version: 6.2
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "SpeechTranscriber",
    platforms: [
        .macOS(.v26),
        .iOS(.v26)
    ],
    products: [
        // Apple SpeechAnalyzer engine — zero external dependencies.
        .library(
            name: "SpeechTranscriber",
            targets: ["SpeechTranscriber"]
        ),
        // Whisper engine (WhisperKit) — same Transcript types, opt-in dependency.
        .library(
            name: "WhisperTranscriber",
            targets: ["WhisperTranscriber"]
        ),
        // Speaker diarization (SpeakerKit / pyannote) — labels who spoke when.
        .library(
            name: "Diarizer",
            targets: ["Diarizer"]
        ),
        // Parakeet engine (NVIDIA Parakeet via FluidAudio, CoreML/ANE) — fast
        // offline transcription, same Transcript types, opt-in dependency.
        .library(
            name: "ParakeetTranscriber",
            targets: ["ParakeetTranscriber"]
        ),
    ],
    dependencies: [
        .package(url: "https://github.com/arraypress/swift-subtitle-kit.git", from: "0.1.0"),
        .package(url: "https://github.com/argmaxinc/argmax-oss-swift.git", from: "1.0.0"),
        .package(url: "https://github.com/FluidInference/FluidAudio.git", from: "0.9.1"),
    ],
    targets: [
        .target(
            name: "SpeechTranscriber",
            dependencies: [.product(name: "SubtitleKit", package: "swift-subtitle-kit")]
        ),
        .target(
            name: "WhisperTranscriber",
            dependencies: [
                "SpeechTranscriber",
                .product(name: "WhisperKit", package: "argmax-oss-swift"),
            ]
        ),
        .target(
            name: "Diarizer",
            dependencies: [
                "SpeechTranscriber",
                .product(name: "SpeakerKit", package: "argmax-oss-swift"),
            ]
        ),
        .target(
            name: "ParakeetTranscriber",
            dependencies: [
                "SpeechTranscriber",
                .product(name: "FluidAudio", package: "FluidAudio"),
            ]
        ),
        .testTarget(
            name: "DiarizerTests",
            dependencies: ["Diarizer", "SpeechTranscriber"]
        ),
        .testTarget(
            name: "SpeechTranscriberTests",
            dependencies: ["SpeechTranscriber"],
            resources: [
                .copy("Resources")
            ]
        ),
    ]
)

// Swift 7's import rule, today: a file must import every module whose members
// it uses, rather than leaning on another file's imports.
for target in package.targets where target.type != .system && target.type != .binary && target.type != .plugin {
    target.swiftSettings = (target.swiftSettings ?? []) + [.enableUpcomingFeature("MemberImportVisibility")]
}
