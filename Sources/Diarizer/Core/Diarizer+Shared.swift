//
//  Diarizer+Shared.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

import Foundation

extension Diarizer {

    /// Diarizes several files as one recording, so a speaker has one number in
    /// all of them, and optionally finds a known voice among them.
    ///
    /// ```swift
    /// let shared = try await Diarizer.diarize(audioURLs: [a, b], reference: myVoice)
    /// shared.files[1].filter { $0.speaker == shared.me }   // me, in the second clip
    /// ```
    ///
    /// - Parameters:
    ///   - audioURLs: Local audio files.
    ///   - reference: A file of one voice alone, to find among them. Longer is
    ///     better: a voice with only about 3 s of speech can be merged into another.
    ///   - options: The engine and its settings.
    ///   - progress: Optional model-download progress (0–1), for Nemotron.
    /// - Throws: ``DiarizationError``.
    /// - Returns: Each file's turns in its own time, under one numbering.
    public static func diarize(audioURLs: [URL], reference: URL? = nil, options: DiarizerOptions = DiarizerOptions(),
                               progress: (@Sendable (Double) -> Void)? = nil) async throws -> SharedSpeakers {
        let urls = (reference.map { [$0] } ?? []) + audioURLs
        guard urls.allSatisfy({ FileManager.default.fileExists(atPath: $0.path) }) else {
            throw DiarizationError.audioFileNotFound
        }
        let rate = 16_000.0
        let silence = [Float](repeating: 0, count: Int(SpeakerJoin.gap * rate))
        var joined: [Float] = []
        var lengths: [Double] = []
        for url in urls {
            let samples = try DiarizerAudioLoader.samples(from: url)
            if !lengths.isEmpty { joined += silence }
            joined += samples
            lengths.append(Double(samples.count) / rate)
        }
        return SpeakerJoin.shared(try await turns(in: joined, options: options, progress: progress), lengths: lengths, hasReference: reference != nil)
    }
}
