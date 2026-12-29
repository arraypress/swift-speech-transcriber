//
//  ActivityTurns.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

/// Speaker turns from how sure a model was of each speaker, moment by moment. Pure.
enum ActivityTurns {

    /// - Parameters:
    ///   - activity: Frame by frame, each speaker's likelihood of speaking.
    ///   - speakers: How many speakers each frame has a value for.
    ///   - frameSeconds: One frame's length.
    /// - Returns: The turns in time order, speakers numbered as the model has them.
    static func turns(_ activity: [Float], speakers: Int, frameSeconds: Double, options: DiarizerOptions) -> [SpeakerTurn] {
        let frames = speakers > 0 ? activity.count / speakers : 0
        let gap = Int((options.joinsPauses / frameSeconds).rounded()), shortest = Int((options.minimumTurn / frameSeconds).rounded())
        var turns: [SpeakerTurn] = []
        for speaker in 0..<speakers {
            var runs: [Range<Int>] = []
            var start: Int?
            for frame in 0...frames {
                let speaks = frame < frames && Double(activity[frame * speakers + speaker]) > options.threshold
                if speaks { start = start ?? frame } else if let from = start {
                    if let last = runs.last, from - last.upperBound <= gap { runs[runs.count - 1] = last.lowerBound..<frame } else { runs.append(from..<frame) }
                    start = nil
                }
            }
            turns += runs.filter { $0.count >= shortest }.map {
                SpeakerTurn(speaker: speaker, start: Double($0.lowerBound) * frameSeconds, end: Double($0.upperBound) * frameSeconds)
            }
        }
        return turns.sorted { ($0.start, $0.speaker) < ($1.start, $1.speaker) }
    }
}
