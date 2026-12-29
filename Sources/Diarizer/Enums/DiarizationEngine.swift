//
//  DiarizationEngine.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

/// Which model finds the speakers.
public enum DiarizationEngine: String, CaseIterable, Sendable {

    /// NVIDIA's Nemotron 3 Diarization, through FluidAudio: up to eight
    /// speakers, and people talking over each other. The default: on
    /// podcasts, interviews and debates it made well under half of
    /// pyannote's errors.
    case nemotron

    /// pyannote, through SpeakerKit: no limit of eight, a much smaller
    /// download, and it hears more of the quiet speech in a meeting recorded
    /// from across the room.
    case pyannote
}
