//
//  DiarizedSegment.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// A transcript segment annotated with the speaker who said it.
public struct DiarizedSegment: Sendable, Equatable {

    /// The 0-based speaker index (`-1` if unknown).
    public let speaker: Int

    /// The recognised text.
    public let text: String

    /// Start time in seconds.
    public let start: Double

    /// End time in seconds.
    public let end: Double

    /// A display label such as `"Speaker 1"` (or `"Unknown"`).
    public var speakerLabel: String {
        speaker >= 0 ? "Speaker \(speaker + 1)" : "Unknown"
    }

    /// The start time formatted as `"M:SS"` or `"H:MM:SS"`.
    public var formattedStart: String { DiarizerTime.clock(start) }

    public init(speaker: Int, text: String, start: Double, end: Double) {
        self.speaker = speaker
        self.text = text
        self.start = start
        self.end = end
    }
}
