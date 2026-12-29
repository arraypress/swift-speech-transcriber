//
//  DiarizationError.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// Errors that can occur during diarization.
public enum DiarizationError: Error, LocalizedError, Equatable, Sendable {

    /// The provided file URL does not point to an existing file.
    case audioFileNotFound

    /// The audio could not be loaded or resampled.
    case audioLoadFailed(String)

    /// The speaker models failed to load or download.
    case modelLoadFailed(String)

    /// Diarization failed while processing the audio.
    case diarizationFailed(String)

    /// An option is outside what it can be.
    case badOption(String)

    public var errorDescription: String? {
        switch self {
        case .audioFileNotFound:
            return "The audio file could not be found."
        case .audioLoadFailed(let message):
            return "The audio could not be loaded: \(message)"
        case .modelLoadFailed(let message):
            return "Speaker models failed to load: \(message)"
        case .diarizationFailed(let message):
            return "Diarization failed: \(message)"
        case .badOption(let message):
            return message
        }
    }
}
