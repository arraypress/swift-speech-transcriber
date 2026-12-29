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
        // Speaker diarization (Nemotron 3 via FluidAudio, or pyannote via
        // SpeakerKit) — labels who spoke when.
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
        // MLX engine (GPU) — the newest open models: Cohere Transcribe 2.0 (own
        // port), Qwen3-ASR and IBM Granite Speech 5.0 (mlx-audio-swift). Same
        // Transcript types.
        .library(
            name: "MLXTranscriber",
            targets: ["MLXTranscriber"]
        ),
    ],
    dependencies: [
        .package(url: "https://github.com/arraypress/swift-subtitle-kit.git", from: "0.1.0"),
        .package(url: "https://github.com/argmaxinc/argmax-oss-swift.git", from: "1.1.1"),
        // Recognition and diarization only: its speech synthesis and text
        // normaliser would add a resource bundle and 8 MB nothing here uses.
        .package(url: "https://github.com/FluidInference/FluidAudio.git", from: "0.18.8", traits: ["Diarizer"]),
        .package(url: "https://github.com/Blaizzy/mlx-audio-swift.git", from: "0.2.1"),
        .package(url: "https://github.com/arraypress/swift-stdout-silencer.git", from: "0.1.0"),
        .package(url: "https://github.com/huggingface/swift-huggingface.git", .upToNextMajor(from: "1.0.1")),
        // Cohere's word timestamps re-encode the transcript with its tokenizer.
        .package(url: "https://github.com/huggingface/swift-transformers.git", .upToNextMajor(from: "1.4.0")),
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
                .product(name: "FluidAudio", package: "FluidAudio"),
            ]
        ),
        .target(
            name: "ParakeetTranscriber",
            dependencies: [
                "SpeechTranscriber",
                .product(name: "FluidAudio", package: "FluidAudio"),
            ]
        ),
        .target(
            name: "MLXTranscriber",
            dependencies: [
                "SpeechTranscriber",
                .product(name: "MLXAudioSTT", package: "mlx-audio-swift"),
                .product(name: "MLXAudioCore", package: "mlx-audio-swift"),
                .product(name: "StdoutSilencer", package: "swift-stdout-silencer"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .testTarget(
            name: "MLXTranscriberTests",
            dependencies: ["MLXTranscriber", "SpeechTranscriber"]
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
