//
//  SpeakerJoin.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//
//  Files diarized one at a time each number their speakers afresh, so "Speaker
//  1" in one clip can be "Speaker 2" in the next. Heard as one recording they
//  are numbered once. This is the arithmetic of that: where each file sits in
//  the joined sound, what was found put back into each file's own time, and
//  one numbering for the lot. Pure: no sound comes in here, only turns.
//

import Foundation

enum SpeakerJoin {

    /// Seconds of silence between files, so that a turn cannot run from the
    /// end of one into the start of the next.
    static let gap = 1.0

    /// Where each file starts in the joined sound, in seconds.
    static func offsets(of lengths: [Double]) -> [Double] {
        var cursor = 0.0
        return lengths.map { length in
            defer { cursor += length + gap }
            return cursor
        }
    }

    /// The turns inside one stretch of the joined sound, in that stretch's own
    /// time; a turn across its edge is cut there, and unassigned ones are left out.
    static func turns(_ turns: [SpeakerTurn], from start: Double, length: Double) -> [SpeakerTurn] {
        turns.compactMap { turn in
            let low = max(turn.start, start), high = min(turn.end, start + length)
            guard turn.speaker >= 0, high > low else { return nil }
            return SpeakerTurn(speaker: turn.speaker, start: low - start, end: high - start)
        }.sorted { $0.start < $1.start }
    }

    /// The speaker who has the most of some turns, with their share of them.
    static func dominant(_ turns: [SpeakerTurn]) -> (speaker: Int, share: Double)? {
        var seconds: [Int: Double] = [:]
        for turn in turns { seconds[turn.speaker, default: 0] += turn.end - turn.start }
        let total = seconds.values.reduce(0, +)
        guard total > 0, let best = seconds.max(by: { $0.value < $1.value }) else { return nil }
        return (best.key, best.value / total)
    }

    /// One numbering from 0: `first`, if any, then everyone in the order they
    /// first speak. The model's own numbers are arbitrary.
    static func numbering(_ files: [[SpeakerTurn]], first: Int?) -> [Int: Int] {
        var numbers: [Int: Int] = [:]
        if let first { numbers[first] = 0 }
        for turn in files.flatMap({ $0 }) where numbers[turn.speaker] == nil {
            numbers[turn.speaker] = numbers.count
        }
        return numbers
    }

    /// Turns renumbered.
    static func renumbered(_ turns: [SpeakerTurn], by numbers: [Int: Int]) -> [SpeakerTurn] {
        turns.map { SpeakerTurn(speaker: numbers[$0.speaker] ?? $0.speaker, start: $0.start, end: $0.end) }
    }

    /// The turns of a joined recording back in each file's time, under one numbering.
    ///
    /// - Parameters:
    ///   - found: Who spoke when in the joined sound.
    ///   - lengths: Each file's length, in seconds, in the order joined.
    ///   - hasReference: Whether the first file is the reference, reported
    ///     through `me` and not among `files`.
    /// - Returns: The result.
    static func shared(_ found: [SpeakerTurn], lengths: [Double], hasReference: Bool) -> SharedSpeakers {
        let pieces = zip(offsets(of: lengths), lengths).map { turns(found, from: $0, length: $1) }
        let reference = hasReference ? pieces.first.flatMap(dominant) : nil
        let numbers = numbering(pieces, first: reference?.speaker)
        let files = pieces.dropFirst(hasReference ? 1 : 0).map { renumbered($0, by: numbers) }
        let speakers = Set(pieces.flatMap { $0 }.map(\.speaker))
        return SharedSpeakers(files: Array(files), speakerCount: speakers.count,
                              me: reference.flatMap { numbers[$0.speaker] }, meShare: reference?.share)
    }
}
