//
//  Diarizer.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

import Foundation
import SpeechTranscriber

/// On-device speaker diarization ("who spoke when"): NVIDIA's Nemotron 3 Diarization, or pyannote.
///
/// Pair it with either transcription engine to turn a flat ``Transcript`` into a
/// speaker-labelled ``DiarizedTranscript`` — the differentiator for interviews
/// and podcasts. Runs fully on-device; the model (190 MB, or about 10 MB for
/// pyannote) downloads from Hugging Face on first use, then caches.
/// ``DiarizerOptions`` chooses the engine and its settings.
///
/// ```swift
/// import SpeechTranscriber
/// import Diarizer
///
/// let transcript = try await SpeechTranscriber.transcribe(audioURL: url)
/// let diarized   = try await Diarizer.diarize(transcript, audioURL: url)
///
/// print(diarized.speakerCount)   // 2
/// print(diarized.plainText)      // "Speaker 1: …\nSpeaker 2: …"
/// ```
public enum Diarizer {

    /// Diarizes an audio file into raw speaker turns ("who spoke when").
    ///
    /// - Parameters:
    ///   - audioURL: A local audio file URL.
    ///   - options: The engine and its settings.
    ///   - progress: Optional model-download progress (0–1), for Nemotron.
    /// - Throws: ``DiarizationError``.
    /// - Returns: Speaker turns in chronological order. With Nemotron two can
    ///   overlap, where two people talk at once.
    public static func diarize(
        audioURL: URL,
        options: DiarizerOptions = DiarizerOptions(),
        progress: (@Sendable (Double) -> Void)? = nil
    ) async throws -> [SpeakerTurn] {

        guard FileManager.default.fileExists(atPath: audioURL.path) else {
            throw DiarizationError.audioFileNotFound
        }
        return try await turns(in: try DiarizerAudioLoader.samples(from: audioURL), options: options, progress: progress)
    }

    /// Who spoke when in mono 16 kHz samples.
    static func turns(in samples: [Float], options: DiarizerOptions, progress: (@Sendable (Double) -> Void)? = nil) async throws -> [SpeakerTurn] {
        try options.validate()
        switch options.engine {
        case .nemotron: return try await NemotronEngine.turns(in: samples, options: options, progress: progress)
        case .pyannote: return try await PyannoteEngine.turns(in: samples)
        }
    }

    /// Whether the model these options need is on this machine already.
    /// `nil` for pyannote, whose package does not say.
    public static func isInstalled(_ options: DiarizerOptions = DiarizerOptions()) -> Bool? {
        options.engine == .nemotron ? NemotronEngine.isInstalled(options.profile) : nil
    }

    /// Applies speaker labels to an existing ``Transcript``.
    ///
    /// Runs diarization on the same audio, then assigns each transcript segment
    /// the speaker whose turn overlaps it most.
    ///
    /// - Parameters:
    ///   - transcript: A transcript produced by either engine.
    ///   - audioURL: The audio the transcript came from.
    ///   - options: The engine and its settings.
    ///   - progress: Optional model-download progress (0–1), for Nemotron.
    /// - Throws: ``DiarizationError``.
    /// - Returns: A ``DiarizedTranscript`` with per-segment speakers.
    public static func diarize(
        _ transcript: Transcript,
        audioURL: URL,
        options: DiarizerOptions = DiarizerOptions(),
        progress: (@Sendable (Double) -> Void)? = nil
    ) async throws -> DiarizedTranscript {

        labelled(transcript, turns: try await diarize(audioURL: audioURL, options: options, progress: progress))
    }

    /// Labels a ``Transcript`` from speaker turns already found: each segment
    /// gets the speaker whose turn overlaps it most.
    ///
    /// - Parameters:
    ///   - transcript: A transcript produced by either engine.
    ///   - turns: Who spoke when, in the transcript's own time.
    /// - Returns: A ``DiarizedTranscript`` with per-segment speakers.
    public static func labelled(_ transcript: Transcript, turns: [SpeakerTurn]) -> DiarizedTranscript {
        let labelled = transcript.segments.map { segment in
            DiarizedSegment(
                speaker: bestSpeaker(start: segment.start, end: segment.end, turns: turns),
                text: segment.text,
                start: segment.start,
                end: segment.end
            )
        }
        let speakerCount = Set(turns.map(\.speaker).filter { $0 >= 0 }).count
        return DiarizedTranscript(segments: labelled, speakerCount: speakerCount)
    }

    /// Picks the speaker turn with the greatest temporal overlap of `[start, end]`.
    static func bestSpeaker(start: Double, end: Double, turns: [SpeakerTurn]) -> Int {
        var best = -1
        var bestOverlap = 0.0
        for turn in turns {
            let overlap = min(end, turn.end) - max(start, turn.start)
            if overlap > bestOverlap {
                bestOverlap = overlap
                best = turn.speaker
            }
        }
        return best
    }
}
