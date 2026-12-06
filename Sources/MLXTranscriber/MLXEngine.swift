//
//  MLXEngine.swift
//  MLXTranscriber
//
//  Created by David Sherlock on 2026.
//
//  The only file that imports mlx-audio-swift. Maps its output into the shared
//  ``Transcript`` type.
//

import Foundation
import HuggingFace
import MLX
import MLXAudioCore
import MLXAudioSTT
import SpeechTranscriber
import StdoutSilencer

enum MLXEngine {

    /// Downloads (on first use) and loads a model. mlx-audio prints its
    /// download and load notes on stdout, which belongs to the caller (a
    /// CLI's JSON), so they are kept off it.
    static func load(_ model: MLXASRModel) async throws -> any STTGenerationModel {
        do {
            let repo = model.repoID
            return try await StandardOutput.silenced { try await STT.loadModel(modelRepo: repo) }
        } catch {
            throw TranscriptionError.modelInstallationFailed(String(describing: error))
        }
    }

    /// Where mlx-audio keeps a repo: `<HF cache>/mlx-audio/<owner>_<name>`.
    static func folder(_ model: MLXASRModel) -> URL {
        HubCache.default.cacheDirectory
            .appendingPathComponent("mlx-audio", isDirectory: true)
            .appendingPathComponent(model.repoID.replacingOccurrences(of: "/", with: "_"), isDirectory: true)
    }

    /// A config and a non-empty safetensors file: mlx-audio's own test.
    static func isDownloaded(_ model: MLXASRModel) -> Bool {
        let folder = folder(model)
        guard FileManager.default.fileExists(atPath: folder.appendingPathComponent("config.json").path),
              let files = try? FileManager.default.contentsOfDirectory(
                  at: folder, includingPropertiesForKeys: [.fileSizeKey]) else { return false }
        return files.contains {
            $0.pathExtension == "safetensors"
                && ((try? $0.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0) > 0
        }
    }

    static func run(
        localFile url: URL,
        model: MLXASRModel,
        language: String?,
        progress: (@Sendable (TranscriptionProgress) -> Void)?
    ) async throws -> Transcript {
        progress?(TranscriptionProgress(phase: .installingModel, fraction: 0))
        let backend = try await load(model)

        let rate = backend.sampleRate
        let samples: [Float]
        do {
            samples = try loadAudioArray(from: url, sampleRate: rate).1.asArray(Float.self)
        } catch {
            throw TranscriptionError.audioLoadFailed(String(describing: error))
        }
        guard !samples.isEmpty else { throw TranscriptionError.emptyAudio(url.lastPathComponent) }
        let duration = Double(samples.count) / Double(rate)

        let defaults = backend.defaultGenerationParameters
        let parameters = STTGenerateParameters(
            maxTokens: defaults.maxTokens, temperature: defaults.temperature, topP: defaults.topP,
            topK: defaults.topK, verbose: false, language: language ?? defaults.language,
            chunkDuration: defaults.chunkDuration, minChunkDuration: defaults.minChunkDuration,
            repetitionPenalty: defaults.repetitionPenalty, repetitionContextSize: defaults.repetitionContextSize
        )

        let started = Date()
        let windows = AudioWindows.cut(samples, sampleRate: rate)
        var segments: [TranscriptSegment] = []
        for (index, window) in windows.enumerated() {
            progress?(TranscriptionProgress(phase: .transcribing, fraction: Double(index) / Double(windows.count)))
            let chunk = MLXArray(Array(samples[window]))
            let output = StandardOutput.silenced { backend.generate(audio: chunk, generationParameters: parameters) }
            let text = output.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { continue }
            segments.append(TranscriptSegment(
                id: segments.count + 1, text: text,
                start: Double(window.lowerBound) / Double(rate),
                end: Double(window.upperBound) / Double(rate)))
        }
        progress?(TranscriptionProgress(phase: .complete, fraction: 1))
        guard !segments.isEmpty else { throw TranscriptionError.emptyTranscript }

        return Transcript(
            segments: segments,
            audioDuration: duration,
            transcriptionTime: Date().timeIntervalSince(started),
            localeIdentifier: language ?? (model == .granite ? "en" : "und")
        )
    }
}
