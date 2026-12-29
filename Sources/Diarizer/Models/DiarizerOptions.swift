//
//  DiarizerOptions.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

/// What can be chosen about finding speakers.
///
/// All but ``engine`` are Nemotron's; pyannote takes none of them.
public struct DiarizerOptions: Sendable, Equatable {

    /// Which model finds the speakers.
    public var engine: DiarizationEngine

    /// How much Nemotron hears at a time.
    public var profile: NemotronProfile

    /// How sure Nemotron must be that someone is speaking, from 0 to 1.
    /// Lower hears quieter speech, and more that is not speech.
    public var threshold: Double

    /// The shortest turn kept, in seconds.
    public var minimumTurn: Double

    /// A pause shorter than this, in seconds, does not end a turn.
    public var joinsPauses: Double

    public init(engine: DiarizationEngine = .nemotron, profile: NemotronProfile = .offline, threshold: Double = 0.5,
                minimumTurn: Double = 0.2, joinsPauses: Double = 0.3) {
        self.engine = engine
        self.profile = profile
        self.threshold = threshold
        self.minimumTurn = minimumTurn
        self.joinsPauses = joinsPauses
    }
}
