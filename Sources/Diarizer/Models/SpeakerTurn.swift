//
//  SpeakerTurn.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// A speaker turn — who spoke during a time window — from diarization.
public struct SpeakerTurn: Sendable, Equatable {

    /// The 0-based speaker index. `-1` means no speaker was assigned.
    public let speaker: Int

    /// Start time in seconds.
    public let start: Double

    /// End time in seconds.
    public let end: Double

    public init(speaker: Int, start: Double, end: Double) {
        self.speaker = speaker
        self.start = start
        self.end = end
    }
}
