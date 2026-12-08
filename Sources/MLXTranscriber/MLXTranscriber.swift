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
/// Cohere Transcribe 2.0, Qwen3-ASR and IBM Granite Speech 5.0 — on the GPU
/// via MLX.
///
/// A drop-in alternative to the Apple, Whisper and Parakeet engines: the same
/// inputs, the same ``Transcript`` type. Audio is cut into windows at the
/// quietest moment near each boundary — at most 35 seconds for Cohere (its
/// reference splitting), 30 for the others — so every model sees clips it was
/// trained on and each window becomes a timed segment.
///
/// The process needs MLX's Metal library: the `mlx-swift_Cmlx.bundle` built
/// beside the executable must ship with it.
public enum MLXTranscriber {

    /// Transcribes a local audio file or a remote audio URL.
    ///
    /// Cohere times every word (its own alignment heads, 10 ms resolution):
    /// ``Segmentation/word`` gives a segment per word, and
    /// ``Segmentation/sentence`` a segment per sentence placed by its words.
    /// The other models give one segment per window, whatever is asked.
    ///
    /// - Parameters:
    ///   - audioURL: A local file URL or a remote audio URL (downloaded first).
    ///   - model: Which model. Default ``MLXASRModel/cohere``.
    ///   - language: An ISO language code to force, or `nil` to auto-detect.
    ///   - segmentation: Sentences (default) or words; Cohere only.
    ///   - mode: Verbatim (default) or clean; Cohere only.
    ///   - progress: An optional progress callback.
    public static func transcribe(
        audioURL: URL,
        model: MLXASRModel = .cohere,
        language: String? = nil,
        segmentation: Segmentation = .sentence,
        mode: TranscriptMode = .verbatim,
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
        return try await MLXEngine.run(
            localFile: localURL, model: model, language: language, segmentation: segmentation, mode: mode,
            progress: progress)
    }

    /// Transcribes the audio track of a local or remote video.
    public static func transcribe(
        videoURL: URL,
        model: MLXASRModel = .cohere,
        language: String? = nil,
        segmentation: Segmentation = .sentence,
        mode: TranscriptMode = .verbatim,
        progress: (@Sendable (TranscriptionProgress) -> Void)? = nil
    ) async throws -> Transcript {
        if videoURL.isFileURL, !FileManager.default.fileExists(atPath: videoURL.path) {
            throw TranscriptionError.audioFileNotFound
        }
        progress?(TranscriptionProgress(phase: .extractingAudio, fraction: 0))
        let audioURL = try await MLXAudioSource.extractAudio(fromVideo: videoURL)
        defer { try? FileManager.default.removeItem(at: audioURL) }
        return try await MLXEngine.run(
            localFile: audioURL, model: model, language: language, segmentation: segmentation, mode: mode,
            progress: progress)
    }

    /// Transcribes mono samples already in memory (a dictation take, say)
    /// with Cohere Transcribe, without a file in between.
    ///
    /// - Parameters:
    ///   - samples: Mono samples in -1…1.
    ///   - sampleRate: Their rate; resampled to 16 kHz if it differs.
    ///   - model: ``MLXASRModel/cohere`` or ``MLXASRModel/cohereNano``.
    ///   - language: An ISO language code, or `nil` to let the model choose
    ///     (pass it for clips under about 4 s).
    ///   - segmentation: Sentences or words; `nil` (the default) skips word
    ///     timing, for the text alone a little sooner — one segment per
    ///     35-second window.
    ///   - mode: Verbatim (default) or clean.
    /// - Throws: ``TranscriptionError/modelInstallationFailed(_:)`` for a
    ///   model other than Cohere's.
    public static func transcribe(
        samples: [Float],
        sampleRate: Int,
        model: MLXASRModel = .cohere,
        language: String? = nil,
        segmentation: Segmentation? = nil,
        mode: TranscriptMode = .verbatim
    ) async throws -> Transcript {
        guard model.isCohere else {
            throw TranscriptionError.modelInstallationFailed("\(model.displayName) transcribes files only")
        }
        return try await MLXEngine.runCohere(
            waveform: { rate in try MLXEngine.waveform(samples: samples, sampleRate: sampleRate, to: rate) },
            model: model, language: language, segmentation: segmentation, mode: mode, emptyName: "samples",
            progress: nil)
    }

    /// Loads a Cohere model into memory now (downloading it first if
    /// needed) and keeps it for later calls in this process, so the next
    /// transcription skips the load. Made for dictation: start it as
    /// recording starts. Other models are only installed.
    public static func preload(_ model: MLXASRModel = .cohere) async throws {
        if model.isCohere {
            try await CohereSession.shared.preload(model)
        } else {
            try await MLXEngine.install(model)
        }
    }

    /// Downloads a model's weights now (with progress), so a later
    /// transcription starts offline. Returns once the model has loaded.
    public static func install(_ model: MLXASRModel) async throws {
        try await MLXEngine.install(model)
    }

    /// True when the model's weights are already on disk.
    public static func isInstalled(_ model: MLXASRModel) -> Bool {
        MLXEngine.isDownloaded(model)
    }
}
