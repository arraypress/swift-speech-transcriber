//
//  DiarizerOptions+Validation.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

extension DiarizerOptions {

    /// Refuses settings outside what they can be.
    func validate() throws {
        guard threshold > 0, threshold < 1 else { throw DiarizationError.badOption("The threshold is between 0 and 1, not \(threshold).") }
        guard minimumTurn >= 0, joinsPauses >= 0 else { throw DiarizationError.badOption("A turn's shortest length and the pauses joined cannot be negative.") }
    }
}
