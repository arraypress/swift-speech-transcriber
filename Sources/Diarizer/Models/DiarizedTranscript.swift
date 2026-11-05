//
//  DiarizedTranscript.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// A transcript with speaker labels applied.
///
/// ```swift
/// let diarized = try await Diarizer.diarize(transcript, audioURL: url)
/// print(diarized.speakerCount)        // e.g. 2
/// print(diarized.plainText)           // "Speaker 1: …\nSpeaker 2: …"
/// ```
public struct DiarizedTranscript: Sendable {

    /// The speaker-labelled segments, in chronological order.
    public let segments: [DiarizedSegment]

    /// The number of distinct speakers detected.
    public let speakerCount: Int

    public init(segments: [DiarizedSegment], speakerCount: Int) {
        self.segments = segments
        self.speakerCount = speakerCount
    }

    /// Speaker-prefixed text, merging consecutive segments by the same speaker.
    ///
    /// ```
    /// Speaker 1: Hello, thanks for joining.
    /// Speaker 2: Happy to be here.
    /// ```
    public var plainText: String {
        var lines: [String] = []
        var currentSpeaker: Int?
        var buffer: [String] = []
        func flush() {
            guard let speaker = currentSpeaker, !buffer.isEmpty else { return }
            let label = speaker >= 0 ? "Speaker \(speaker + 1)" : "Unknown"
            lines.append("\(label): \(buffer.joined(separator: " "))")
        }
        for segment in segments {
            if segment.speaker != currentSpeaker {
                flush()
                currentSpeaker = segment.speaker
                buffer = []
            }
            buffer.append(segment.text)
        }
        flush()
        return lines.joined(separator: "\n")
    }

    /// Timestamped, speaker-labelled lines (one per segment).
    ///
    /// ```
    /// [0:00] Speaker 1: Hello everyone
    /// [0:04] Speaker 2: Hi
    /// ```
    public var timestampedText: String {
        segments
            .map { "[\($0.formattedStart)] \($0.speakerLabel): \($0.text)" }
            .joined(separator: "\n")
    }
}
