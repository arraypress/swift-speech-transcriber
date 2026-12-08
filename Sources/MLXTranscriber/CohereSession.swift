//
//  CohereSession.swift
//  MLXTranscriber
//
//  Created by David Sherlock on 2026.
//
//  Keeps one Cohere checkpoint loaded between transcriptions and runs them
//  one at a time, and turns its windows into transcript segments.
//

import Foundation
import SpeechTranscriber

/// The loaded Cohere checkpoint, kept so a second transcription (the next
/// file of a batch, the next dictation) skips the multi-second load. Runs are
/// serialised: the model's MLX graph is not shared between threads.
actor CohereSession {

    static let shared = CohereSession()

    private var loaded: (model: MLXASRModel, cohere: CohereTranscribeModel)?

    /// Loads `model` if it is not the one held (dropping the other first).
    func preload(_ model: MLXASRModel) async throws {
        _ = try await cohere(model)
    }

    /// Runs `body` with `model` loaded.
    func run<T: Sendable>(
        _ model: MLXASRModel, _ body: @Sendable (CohereTranscribeModel) throws -> T
    ) async throws -> T {
        try body(try await cohere(model))
    }

    private func cohere(_ model: MLXASRModel) async throws -> CohereTranscribeModel {
        if let loaded, loaded.model == model { return loaded.cohere }
        loaded = nil
        let cohere = try await MLXEngine.loadCohere(model)
        loaded = (model, cohere)
        return cohere
    }
}

/// Cohere's windows as transcript segments.
enum CohereSegments {

    /// Marks that end a sentence: Latin, CJK, and the Arabic question mark.
    /// (Greek's question mark is a semicolon; it is not split on.)
    static let sentenceEnds: Set<Character> = [".", "?", "!", "…", "。", "？", "！", "؟"]

    /// One segment per word, or per sentence placed by its words. A window
    /// whose words could not be timed stays one segment over the window.
    static func make(
        _ windows: [CohereTranscribeModel.Window], sampleRate: Int, segmentation: Segmentation, noSpace: Bool
    ) -> [TranscriptSegment] {
        var pieces: [(text: String, start: Double, end: Double)] = []
        for window in windows where !window.text.isEmpty {
            let timed: [(text: String, start: Double, end: Double)]
            switch (segmentation, window.words) {
            case (.word, let words?):
                timed = words.map { ($0.text, $0.start, $0.end) }
            case (.sentence, let words?):
                timed = sentences(window.text, words: words, noSpace: noSpace)
            default:
                timed = []
            }
            if timed.isEmpty {
                pieces.append((window.text,
                               Double(window.range.lowerBound) / Double(sampleRate),
                               Double(window.range.upperBound) / Double(sampleRate)))
            } else {
                pieces += timed
            }
        }
        return pieces.enumerated().map {
            TranscriptSegment(id: $0.offset + 1, text: $0.element.text, start: $0.element.start, end: $0.element.end)
        }
    }

    /// The text cut into sentences, each timed from the first to the last of
    /// its words. The text is kept exactly (punctuation the aligner skips
    /// included); a sentence with no timed word joins the one before.
    static func sentences(
        _ text: String, words: [CohereWord], noSpace: Bool
    ) -> [(text: String, start: Double, end: Double)] {
        // Sentence ranges: a mark ends one where a space follows (or anywhere
        // in Chinese and Japanese, which put none).
        var ranges: [Range<String.Index>] = []
        var start = text.startIndex
        var index = text.startIndex
        while index < text.endIndex {
            let next = text.index(after: index)
            if sentenceEnds.contains(text[index]), next == text.endIndex || noSpace || text[next].isWhitespace {
                // Runs of marks ("?!", "...") stay together.
                var end = next
                while end < text.endIndex, sentenceEnds.contains(text[end]) { end = text.index(after: end) }
                ranges.append(start..<end)
                start = end
                index = end
                continue
            }
            index = next
        }
        if start < text.endIndex { ranges.append(start..<text.endIndex) }

        // Each word, found in order in the text, times the sentence it starts in.
        var times = [(start: Double, end: Double)?](repeating: nil, count: ranges.count)
        var cursor = text.startIndex
        var sentence = 0
        for word in words {
            guard !word.text.isEmpty, let found = text.range(of: word.text, range: cursor..<text.endIndex) else { continue }
            cursor = found.upperBound
            while sentence < ranges.count - 1, found.lowerBound >= ranges[sentence].upperBound { sentence += 1 }
            if let time = times[sentence] {
                times[sentence] = (time.start, max(time.end, word.end))
            } else {
                times[sentence] = (word.start, word.end)
            }
        }

        var result: [(text: String, start: Double, end: Double)] = []
        for (range, time) in zip(ranges, times) {
            let piece = text[range].trimmingCharacters(in: .whitespacesAndNewlines)
            guard !piece.isEmpty else { continue }
            if let time {
                result.append((piece, time.start, time.end))
            } else if let last = result.popLast() {
                result.append((last.text + (noSpace ? "" : " ") + piece, last.start, last.end))
            } else {
                // Untimed opening: it takes the next sentence's start.
                result.append((piece, .nan, .nan))
            }
        }
        // An untimed opening sentence joins the first timed one.
        if result.count > 1, result[0].start.isNaN {
            let first = result.removeFirst()
            result[0] = (first.text + (noSpace ? "" : " ") + result[0].text, result[0].start, result[0].end)
        }
        return result.filter { !$0.start.isNaN }
    }
}
