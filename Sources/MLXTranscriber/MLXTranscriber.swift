//
//  MLXTranscriber.swift
//  MLXTranscriber
//
//  Created by David Sherlock on 2026.
//
//  Public API only. mlx-audio-swift is imported solely in `MLXEngine.swift`.
//

@preconcurrency import AVFoundation
import Foundation
import SpeechTranscriber

/// Transcribe audio and video on-device with the newest open speech models —
/// Qwen3-ASR, Cohere Transcribe and IBM Granite Speech 5.0 — on the GPU via
/// mlx-audio-swift.
///
/// A drop-in alternative to the Apple, Whisper and Parakeet engines: the same
/// inputs, the same ``Transcript`` type. Audio is cut into windows of at most
/// 30 seconds at the quietest moment near each boundary, so every model sees
/// clips it was trained on and each window becomes a timed segment.
///
/// The process needs MLX's Metal library: the `mlx-swift_Cmlx.bundle` built
/// beside the executable must ship with it.
public enum MLXTranscriber {

    /// Transcribes a local audio file or a remote audio URL.
    ///
    /// - Parameters:
    ///   - audioURL: A local file URL or a remote audio URL (downloaded first).
    ///   - model: Which model. Default ``MLXASRModel/qwen3``.
    ///   - language: An ISO language code to force, or `nil` to auto-detect.
    ///   - progress: An optional progress callback.
    public static func transcribe(
        audioURL: URL,
        model: MLXASRModel = .qwen3,
        language: String? = nil,
        progress: (@Sendable (TranscriptionProgress) -> Void)? = nil
    ) async throws -> Transcript {
        let localURL: URL
        let temporaryURL: URL?
        if audioURL.isFileURL {
            guard FileManager.default.fileExists(atPath: audioURL.path) else {
                throw TranscriptionError.audioFileNotFound
            }
            localURL = audioURL
            temporaryURL = nil
        } else {
            progress?(TranscriptionProgress(phase: .downloading, fraction: 0))
            localURL = try await MLXAudioSource.download(audioURL)
            temporaryURL = localURL
        }
        defer { if let temporaryURL { try? FileManager.default.removeItem(at: temporaryURL) } }
        return try await MLXEngine.run(localFile: localURL, model: model, language: language, progress: progress)
    }

    /// Transcribes the audio track of a local or remote video.
    public static func transcribe(
        videoURL: URL,
        model: MLXASRModel = .qwen3,
        language: String? = nil,
        progress: (@Sendable (TranscriptionProgress) -> Void)? = nil
    ) async throws -> Transcript {
        if videoURL.isFileURL, !FileManager.default.fileExists(atPath: videoURL.path) {
            throw TranscriptionError.audioFileNotFound
        }
        progress?(TranscriptionProgress(phase: .extractingAudio, fraction: 0))
        let audioURL = try await MLXAudioSource.extractAudio(fromVideo: videoURL)
        defer { try? FileManager.default.removeItem(at: audioURL) }
        return try await MLXEngine.run(localFile: audioURL, model: model, language: language, progress: progress)
    }

    /// Downloads a model's weights now (with progress), so a later
    /// transcription starts offline. Returns once the model has loaded.
    public static func install(_ model: MLXASRModel) async throws {
        _ = try await MLXEngine.load(model)
    }

    /// True when the model's weights are already on disk.
    public static func isInstalled(_ model: MLXASRModel) -> Bool {
        MLXEngine.isDownloaded(model)
    }
}
