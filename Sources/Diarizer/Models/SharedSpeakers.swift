//
//  SharedSpeakers.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// Who spoke when across several files, with one numbering for all of them.
///
/// ```swift
/// let shared = try await Diarizer.diarize(audioURLs: clips, reference: myVoice)
/// shared.files[1]      // the second clip's turns, in its own time
/// shared.me            // the speaker in the reference, in every clip
/// ```
public struct SharedSpeakers: Sendable, Equatable {

    /// Each file's speaker turns, in that file's own time and in order.
    /// A speaker has the same number in every file.
    public let files: [[SpeakerTurn]]

    /// The number of distinct speakers across the files, the reference's included.
    public let speakerCount: Int

    /// The speaker heard in the reference, when one was given and spoke.
    public let me: Int?

    /// How much of the reference's speech went to ``me``, 0–1: well under 1
    /// means the voice was split between two labels, so trust it less.
    public let meShare: Double?

    /// - Parameters:
    ///   - files: Each file's speaker turns, in its own time.
    ///   - speakerCount: The number of distinct speakers.
    ///   - me: The speaker heard in the reference.
    ///   - meShare: How much of the reference's speech went to that speaker.
    public init(files: [[SpeakerTurn]], speakerCount: Int, me: Int?, meShare: Double?) {
        self.files = files
        self.speakerCount = speakerCount
        self.me = me
        self.meShare = meShare
    }
}
