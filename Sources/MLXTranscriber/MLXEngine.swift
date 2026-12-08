//
//  MLXEngine.swift
//  MLXTranscriber
//
//  Created by David Sherlock on 2026.
//
//  The only file that imports mlx-audio-swift. Maps its output into the shared
//  ``Transcript`` type. Cohere Transcribe 2.0 runs on this package's own port
//  (`Cohere/`), as mlx-audio-swift has only Cohere's first model.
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

    /// Downloads (on first use) and loads any model, to check it works.
    static func install(_ model: MLXASRModel) async throws {
        if model.isCohere {
            _ = try await loadCohere(model)
        } else {
            _ = try await load(model)
        }
    }

    /// Where a model's files live. Cohere uses the shared Hugging Face hub
    /// snapshot (the one Python's mlx-audio also reads); the others use
    /// mlx-audio-swift's copy at `<HF cache>/mlx-audio/<owner>_<name>`.
    static func folder(_ model: MLXASRModel) -> URL {
        if model.isCohere, let snapshot = hubSnapshot(model) { return snapshot }
        return HubCache.default.cacheDirectory
            .appendingPathComponent("mlx-audio", isDirectory: true)
            .appendingPathComponent(model.repoID.replacingOccurrences(of: "/", with: "_"), isDirectory: true)
    }

    /// A config and a non-empty safetensors file: mlx-audio's own test.
    /// Cohere also needs its tokenizer.
    static func isDownloaded(_ model: MLXASRModel) -> Bool {
        let folder = folder(model)
        let required = model.isCohere ? ["config.json", "tokenizer.json"] : ["config.json"]
        guard required.allSatisfy({ FileManager.default.fileExists(atPath: folder.appendingPathComponent($0).path) }),
              let files = try? FileManager.default.contentsOfDirectory(
                  at: folder, includingPropertiesForKeys: nil) else { return false }
        return files.contains { file in
            // Hub snapshots hold symlinks into `blobs/`; measure the target.
            let path = file.resolvingSymlinksInPath().path
            let size = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int) ?? 0
            return file.pathExtension == "safetensors" && size > 0
        }
    }

    // MARK: - Cohere Transcribe 2.0

    /// The hub snapshot `refs/main` points at, if it is on disk.
    private static func hubSnapshot(_ model: MLXASRModel) -> URL? {
        guard let repo = Repo.ID(rawValue: model.repoID),
              let revision = HubCache.default.resolveRevision(repo: repo, kind: .model, ref: "main") else { return nil }
        let folder = HubCache.default.snapshotsDirectory(repo: repo, kind: .model)
            .appendingPathComponent(revision, isDirectory: true)
        return FileManager.default.fileExists(atPath: folder.path) ? folder : nil
    }

    /// Loads a Cohere checkpoint, downloading it into the hub cache first if
    /// it is not already there (no network when it is).
    static func loadCohere(_ model: MLXASRModel) async throws -> CohereTranscribeModel {
        do {
            let folder: URL
            if isDownloaded(model), let snapshot = hubSnapshot(model) {
                folder = snapshot
            } else {
                guard let repo = Repo.ID(rawValue: model.repoID) else {
                    throw TranscriptionError.modelInstallationFailed("Invalid repository \(model.repoID)")
                }
                folder = try await StandardOutput.silenced {
                    try await HubClient(cache: .default).downloadSnapshot(
                        of: repo, kind: .model, revision: "main", matching: ["*.json", "*.safetensors"])
                }
            }
            return try CohereTranscribeModel(directory: folder)
        } catch let error as TranscriptionError {
            throw error
        } catch {
            throw TranscriptionError.modelInstallationFailed(String(describing: error))
        }
    }

    /// The prompt language for Cohere: `auto` for none, else the base code of
    /// an identifier such as `en-GB`.
    static func cohereLanguage(_ language: String?) throws -> String {
        guard let language, !language.isEmpty, language.lowercased() != "auto" else { return "auto" }
        let code = language.lowercased().split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(String.init) ?? ""
        guard CohereTranscribeModel.languages.contains(code) else {
            throw TranscriptionError.localeNotSupported(language)
        }
        return code
    }

    /// A recording, decoded and resampled to the model's 16 kHz mono.
    static func waveform(of url: URL, sampleRate: Int) throws -> MLXArray {
        do {
            return try loadAudioArray(from: url, sampleRate: sampleRate).1
        } catch {
            throw TranscriptionError.audioLoadFailed(String(describing: error))
        }
    }

    /// Mono samples at any rate, resampled to the model's.
    static func waveform(samples: [Float], sampleRate: Int, to target: Int) throws -> MLXArray {
        guard sampleRate != target else { return MLXArray(samples) }
        do {
            return MLXArray(try resampleAudio(samples, from: sampleRate, to: target))
        } catch {
            throw TranscriptionError.audioLoadFailed(String(describing: error))
        }
    }

    static func runCohere(
        waveform: @Sendable (Int) throws -> MLXArray,
        model: MLXASRModel,
        language: String?,
        segmentation: Segmentation?,
        mode: TranscriptMode,
        emptyName: String,
        progress: (@Sendable (TranscriptionProgress) -> Void)?
    ) async throws -> Transcript {
        let code = try cohereLanguage(language)
        progress?(TranscriptionProgress(phase: .installingModel, fraction: 0))
        return try await CohereSession.shared.run(model) { cohere in
            let rate = cohere.sampleRate
            let samples = try waveform(rate)
            guard samples.size > 0 else { throw TranscriptionError.emptyAudio(emptyName) }

            let started = Date()
            let windows: [CohereTranscribeModel.Window]
            do {
                // Words are timed for sentence segments too: they place each
                // sentence, where a window's own times span up to 35 s.
                windows = try cohere.transcribe(
                    samples, language: code, mode: mode == .clean ? .clean : .verbatim,
                    wordTimestamps: segmentation != nil
                ) { fraction in
                    progress?(TranscriptionProgress(phase: .transcribing, fraction: fraction))
                }
            } catch {
                throw TranscriptionError.transcriptionFailed(String(describing: error))
            }
            progress?(TranscriptionProgress(phase: .complete, fraction: 1))
            let noSpace = CohereWordAligner.noSpaceLanguages.contains(code)
                || (code == "auto" && CohereWordAligner.isChineseOrJapaneseScript(windows.map(\.text).joined()))
            let segments = CohereSegments.make(
                windows, sampleRate: rate, segmentation: segmentation ?? .sentence, noSpace: noSpace)
            guard !segments.isEmpty else { throw TranscriptionError.emptyTranscript }
            return Transcript(
                segments: segments,
                audioDuration: Double(samples.size) / Double(rate),
                transcriptionTime: Date().timeIntervalSince(started),
                localeIdentifier: code == "auto" ? "und" : (language ?? code)
            )
        }
    }

    static func run(
        localFile url: URL,
        model: MLXASRModel,
        language: String?,
        segmentation: Segmentation = .sentence,
        mode: TranscriptMode = .verbatim,
        progress: (@Sendable (TranscriptionProgress) -> Void)?
    ) async throws -> Transcript {
        if model.isCohere {
            return try await runCohere(
                waveform: { rate in try waveform(of: url, sampleRate: rate) }, model: model, language: language,
                segmentation: segmentation, mode: mode, emptyName: url.lastPathComponent, progress: progress)
        }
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

extension MLXASRModel {
    /// Cohere Transcribe 2.0, which runs on this package's own port.
    var isCohere: Bool { self == .cohere || self == .cohereNano }
}
