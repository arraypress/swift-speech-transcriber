//
//  CohereAlignment.swift
//  MLXTranscriber
//
//  Word timestamps for Cohere Transcribe 2.0, ported from mlx-audio's Python
//  `cohere_asr_v2/alignment.py` (Copyright © 2026 Neywa Labs Inc., MIT),
//  itself adapted from the Apache-2.0 Transformers Cohere ASR v2 processor.
//  See THIRD_PARTY_NOTICES.md.
//
//  Each word is first placed by Viterbi CTC forced alignment on the word
//  timestamp head (80 ms frames), then its start and end are moved to the
//  10 ms spectrogram frames the word boundary head scores best, near those
//  anchors.
//

import Foundation
import Hub
import Tokenizers

/// One timed word, in seconds from the start of the recording.
struct CohereWord: Equatable, Sendable {
    let text: String
    let start: Double
    let end: Double
}

/// Times a transcript's words against the alignment heads' logits.
struct CohereWordAligner {

    /// Languages written without spaces: timed token by token.
    static let noSpaceLanguages: Set<String> = ["ja", "zh"]
    static let wordStart = "\u{2581}"
    static let unknownPiece = "<unk>"

    // The processor's `word_boundary_*` settings (mlx-audio hard-codes them).
    static let boundaryWindow = 48.0
    static let boundaryPenalty = 0.05
    static let minimumWordFrames = 6

    /// Encodes text as the model's tokenizer does (Precompiled NFKC, `▁`
    /// for spaces, BPE with byte fallback).
    private let encoder: any Tokenizer
    private let decoder: CohereTokenizer
    /// The CTC head's vocabulary: normalised pieces, `<unk>` first. The
    /// blank is the class after the last.
    let vocabulary: [String: Int]

    enum Failure: Error, CustomStringConvertible {
        case pieceOutsideVocabulary(String)
        case vocabularyMismatch(head: Int, tokenizer: Int)
        case tooFewFrames
        case noBoundaryPlacement
        var description: String {
            switch self {
            case .pieceOutsideVocabulary(let piece): "piece outside the CTC vocabulary: \(piece)"
            case .vocabularyMismatch(let head, let tokenizer):
                "word timestamp head has \(head) classes; the tokenizer gives \(tokenizer + 1)"
            case .tooFewFrames: "not enough audio frames for the transcript's CTC labels"
            case .noBoundaryPlacement: "no feasible word boundary alignment for this transcript"
            }
        }
    }

    /// Builds the encoder from `tokenizer.json` and `tokenizer_config.json`
    /// in a checkpoint folder, and the CTC vocabulary from the pieces.
    init(directory: URL, decoder: CohereTokenizer) throws {
        func json(_ name: String) throws -> [NSString: Any] {
            let data = try Data(contentsOf: directory.appendingPathComponent(name))
            return (try JSONSerialization.jsonObject(with: data) as? [NSString: Any]) ?? [:]
        }
        let tokenizerConfig = (try? json("tokenizer_config.json")) ?? ["tokenizer_class": "TokenizersBackend"]
        encoder = try AutoTokenizer.from(
            tokenizerConfig: Config(tokenizerConfig), tokenizerData: Config(try json("tokenizer.json")))
        self.decoder = decoder

        var vocabulary = [Self.unknownPiece: 0]
        for id in 0..<decoder.count where !decoder.isSpecial(id) {
            let normalized = Self.normalizePiece(decoder.piece(id))
            if !normalized.isEmpty, vocabulary[normalized] == nil {
                vocabulary[normalized] = vocabulary.count
            }
        }
        self.vocabulary = vocabulary
    }

    /// The transcript's words with their CTC labels; words that normalise to
    /// nothing (lone punctuation) are left out, as in the reference.
    func targets(_ text: String, language: String?) throws -> [(word: String, labels: [Int])] {
        var words: [(String, [Int])] = []
        let pieces = encoder.tokenize(text: text)
        for group in Self.groupWordPieces(pieces, language: language) {
            let word = decoder.decode(group.compactMap { encoder.convertTokenToId($0) }, skipSpecial: false, trim: false)
            let normalized = Self.normalizeText(word, language: language)
            var labels: [Int] = []
            for piece in normalized.isEmpty ? [] : encoder.tokenize(text: normalized) {
                let piece = piece == Self.unknownPiece ? piece : Self.normalizePiece(piece)
                if let label = vocabulary[piece] {
                    labels.append(label)
                } else if !piece.isEmpty {
                    throw Failure.pieceOutsideVocabulary(piece)
                }
            }
            if !labels.isEmpty { words.append((word, labels)) }
        }
        return words
    }

    /// Times the words of `text`.
    ///
    /// - Parameters:
    ///   - ctc: The word timestamp head's logits for the target classes,
    ///     `targetLogits(frame, state)`, see ``ctcTargets(_:blank:)``.
    ///   - boundary: Per spectrogram frame, the start and end logits.
    ///   - offset: Seconds added to every time (the window's start).
    static func place(
        words: [(word: String, labels: [Int])],
        ctcFrames: Int,
        targetLogits: [Float],
        boundary: [(start: Float, end: Float)],
        offset: Double
    ) throws -> [CohereWord] {
        let labels = words.flatMap(\.labels)
        guard !labels.isEmpty else { return [] }
        var spans = try ctcSpans(targetLogits, frames: ctcFrames, labelCount: labels.count, labels: labels).makeIterator()
        var anchors: [(Double, Double)] = []
        for word in words {
            let wordSpans = word.labels.map { _ in spans.next()! }
            anchors.append((Double(wordSpans[0].start * 8), Double(wordSpans[wordSpans.count - 1].end * 8)))
        }
        // log σ(x), as -logaddexp(0, -x), in double precision.
        func logSigmoid(_ x: Float) -> Double {
            let x = Double(x)
            return x >= 0 ? -log1p(exp(-x)) : x - log1p(exp(x))
        }
        var starts = boundary.map { logSigmoid($0.start) }
        var ends = boundary.map { logSigmoid($0.end) }
        starts.append(starts.last ?? 0)
        ends.append(ends.last ?? 0)
        guard let placed = placeWordBoundaries(
            startScores: starts, endScores: ends, anchors: anchors,
            window: boundaryWindow, penalty: boundaryPenalty, minimumDuration: minimumWordFrames)
        else { throw Failure.noBoundaryPlacement }
        return zip(words, placed).map { word, frames in
            CohereWord(text: word.word, start: offset + Double(frames.0) * 0.01, end: offset + Double(frames.1) * 0.01)
        }
    }

    /// The CTC classes each Viterbi state reads: blank, label, blank, … blank.
    static func ctcTargets(_ labels: [Int], blank: Int) -> [Int] {
        var targets = [Int](repeating: blank, count: 2 * labels.count + 1)
        for (index, label) in labels.enumerated() { targets[2 * index + 1] = label }
        return targets
    }

    // MARK: - Viterbi CTC alignment

    /// Viterbi CTC forced alignment: one frame span (`start..<end`) per label.
    ///
    /// - Parameter logits: `frames × states` row-major, the logit of each
    ///   state's class (``ctcTargets(_:blank:)``) at each frame.
    static func ctcSpans(_ logits: [Float], frames: Int, labelCount: Int, labels: [Int]) throws -> [(start: Int, end: Int)] {
        guard labelCount > 0 else { return [] }
        guard frames > 0 else { throw Failure.tooFewFrames }
        let states = 2 * labelCount + 1
        var skip = [Bool](repeating: false, count: states)
        for state in stride(from: 3, to: states, by: 2) where labels[state / 2] != labels[state / 2 - 1] {
            skip[state] = true
        }
        var previous = [Double](repeating: -.infinity, count: states)
        previous[0] = Double(logits[0])
        previous[1] = Double(logits[1])
        var back = [Int8](repeating: 0, count: frames * states)
        var current = previous
        for frame in 1..<frames {
            let row = frame * states
            for state in 0..<states {
                // The first of equal maxima, as numpy's argmax.
                var best = previous[state]
                var move: Int8 = 0
                if state >= 1, previous[state - 1] > best {
                    best = previous[state - 1]
                    move = 1
                }
                if skip[state], previous[state - 2] > best {
                    best = previous[state - 2]
                    move = 2
                }
                back[row + state] = move
                current[state] = best + Double(logits[row + state])
            }
            swap(&previous, &current)
        }
        var state = previous[states - 1] >= previous[states - 2] ? states - 1 : states - 2
        guard previous[state].isFinite else { throw Failure.tooFewFrames }
        var path = [Int](repeating: 0, count: frames)
        for frame in stride(from: frames - 1, through: 0, by: -1) {
            path[frame] = state
            state -= Int(back[frame * states + state])
        }
        var first = [Int](repeating: -1, count: labelCount)
        var last = [Int](repeating: -1, count: labelCount)
        for (frame, state) in path.enumerated() where state % 2 == 1 {
            let label = state / 2
            if first[label] < 0 { first[label] = frame }
            last[label] = frame
        }
        return (0..<labelCount).map { (first[$0], last[$0] + 1) }
    }

    // MARK: - Boundary placement

    /// The dynamic program that places every word's start and end:
    /// `start₁ < end₁ ≤ start₂ < end₂ ≤ …`, each word at least
    /// `minimumDuration` frames, each boundary within `window` frames of its
    /// anchor, maximising the boundary scores less `penalty` per frame away
    /// from the anchors. `nil` if no placement satisfies the constraints.
    static func placeWordBoundaries(
        startScores: [Double],
        endScores: [Double],
        anchors: [(Double, Double)],
        window: Double,
        penalty: Double,
        minimumDuration: Int
    ) -> [(Int, Int)]? {
        guard !anchors.isEmpty else { return [] }
        let positionCount = startScores.count
        let unreachable = -1e18
        var previousStart = 0
        var previousValues: [Double] = []
        var previousBest: [Double] = []
        var previousBestIndex: [Int] = []
        var backpointers: [(start: Int, index: [Int])?] = []
        for boundary in 0..<(2 * anchors.count) {
            let anchor = boundary % 2 == 0 ? anchors[boundary / 2].0 : anchors[boundary / 2].1
            let low = max(0, Int((anchor - window).rounded(.down)))
            let high = min(positionCount - 1, Int((anchor + window).rounded(.up)))
            if low > high { return nil }
            let source = boundary % 2 == 0 ? startScores : endScores
            var values = (low...high).map { source[$0] - penalty * abs(Double($0) - anchor) }
            if boundary == 0 {
                backpointers.append(nil)
            } else {
                // An end comes at least `minimumDuration` frames after its
                // start; a start no earlier than the previous end.
                let gap = boundary % 2 == 1 ? minimumDuration : 0
                var index = [Int](repeating: 0, count: values.count)
                for (offset, position) in (low...high).enumerated() {
                    let latest = min(position - gap, previousStart + previousValues.count - 1) - previousStart
                    let best = latest >= 0 ? previousBest[latest] : unreachable
                    values[offset] = best > unreachable / 2 ? values[offset] + best : unreachable
                    index[offset] = latest >= 0 ? previousBestIndex[latest] : 0
                }
                backpointers.append((previousStart, index))
            }
            guard let top = values.max(), top >= unreachable / 2 else { return nil }
            previousStart = low
            previousValues = values
            // Running maxima, and among equal ones the latest position.
            previousBest = values
            previousBestIndex = [Int](repeating: 0, count: values.count)
            for i in values.indices {
                if i > 0 { previousBest[i] = max(previousBest[i - 1], values[i]) }
                let candidate = values[i] >= previousBest[i] ? i : 0
                previousBestIndex[i] = i > 0 ? max(previousBestIndex[i - 1], candidate) : candidate
            }
        }
        let top = previousValues.max()!
        var position = previousStart + previousValues.firstIndex(of: top)!
        var path = [position]
        var windowStart = previousStart
        for boundary in stride(from: 2 * anchors.count - 1, to: 0, by: -1) {
            let (start, index) = backpointers[boundary]!
            position = start + index[position - windowStart]
            windowStart = start
            path.append(position)
        }
        path.reverse()
        return (0..<anchors.count).map { (path[2 * $0], path[2 * $0 + 1]) }
    }

    // MARK: - Text normalisation

    /// Text as the CTC vocabulary spells it: NFKC, case folded, no control
    /// characters, punctuation or symbols except a decimal point between
    /// digits, single spaces (none in Chinese and Japanese).
    static func normalizeText(_ text: String, keepSpaces: Bool = true, language: String? = nil) -> String {
        let keepSpaces = keepSpaces && !noSpaceLanguages.contains(language ?? "")
        let scalars = Array(text.precomposedStringWithCompatibilityMapping.unicodeScalars)
        var result = ""
        var lastWasSpace = false
        for (index, scalar) in scalars.enumerated() {
            if isSpace(scalar) {
                if keepSpaces, !result.isEmpty, !lastWasSpace {
                    result.append(" ")
                    lastWasSpace = true
                }
                continue
            }
            lastWasSpace = false
            switch majorCategory(scalar) {
            case "C":
                continue
            case "P", "S":
                let betweenDigits = index > 0 && index < scalars.count - 1
                    && isDigit(scalars[index - 1]) && isDigit(scalars[index + 1])
                // Without spaces there is no digit context: the point is kept.
                if scalar == "." || scalar == "\u{066B}", betweenDigits || !keepSpaces {
                    result.append(".")
                }
                continue
            default:
                result += String(Character(scalar)).folding(options: .caseInsensitive, locale: nil)
            }
        }
        let trimmed = result.trimmingCharacters(in: CharacterSet(charactersIn: " "))
        return keepSpaces ? trimmed : trimmed.replacingOccurrences(of: " ", with: "")
    }

    /// A tokenizer piece as a CTC vocabulary piece (empty if nothing is left).
    static func normalizePiece(_ piece: String) -> String {
        if isByteFallback(piece) { return piece }
        let prefix = piece.hasPrefix(wordStart) ? wordStart : ""
        let body = normalizeText(String(piece.dropFirst(prefix.count)), keepSpaces: false)
        return body.isEmpty ? "" : prefix + body
    }

    /// Pieces grouped into words (a word starts with `▁`); in Chinese and
    /// Japanese, one piece each.
    static func groupWordPieces(_ pieces: [String], language: String?) -> [[String]] {
        if noSpaceLanguages.contains(language ?? "") { return pieces.map { [$0] } }
        var words: [[String]] = []
        for piece in pieces {
            if !words.isEmpty, !piece.hasPrefix(wordStart) {
                words[words.count - 1].append(piece)
            } else {
                words.append([piece])
            }
        }
        return words
    }

    /// Whether most letters are Chinese characters or kana: a guess at a
    /// no-space language for `auto`, under which the model names none.
    static func isChineseOrJapaneseScript(_ text: String) -> Bool {
        let letters = text.unicodeScalars.filter { majorCategory($0) == "L" }
        let cjk = letters.filter { isChineseOrJapanese($0.value) }.count
        return 2 * cjk > letters.count
    }

    private static func isChineseOrJapanese(_ c: UInt32) -> Bool {
        (0x4E00...0x9FFF).contains(c) || (0x3400...0x4DBF).contains(c) || (0x20000...0x2A6DF).contains(c)
            || (0x2A700...0x2B73F).contains(c) || (0x2B740...0x2B81F).contains(c) || (0x2B820...0x2CEAF).contains(c)
            || (0xF900...0xFAFF).contains(c) || (0x2F800...0x2FA1F).contains(c) || (0x3040...0x30FF).contains(c)
            || (0x31F0...0x31FF).contains(c) || (0xFF66...0xFF9F).contains(c)
    }

    private static func isByteFallback(_ piece: String) -> Bool {
        let u = Array(piece.utf8)
        guard u.count == 6, piece.hasPrefix("<0x"), u[5] == UInt8(ascii: ">") else { return false }
        return u[3...4].allSatisfy { (48...57).contains($0) || (65...70).contains($0) || (97...102).contains($0) }
    }

    /// Python's `str.isspace`: White_Space, plus the information separators.
    private static func isSpace(_ s: Unicode.Scalar) -> Bool {
        s.properties.isWhitespace || (0x1C...0x1F).contains(s.value)
    }

    /// Python's `str.isdigit`.
    private static func isDigit(_ s: Unicode.Scalar) -> Bool {
        s.properties.numericType == .decimal || s.properties.numericType == .digit
    }

    /// The first letter of the Unicode general category.
    private static func majorCategory(_ s: Unicode.Scalar) -> Character {
        switch s.properties.generalCategory {
        case .control, .format, .surrogate, .privateUse, .unassigned: "C"
        case .connectorPunctuation, .dashPunctuation, .openPunctuation, .closePunctuation,
             .initialPunctuation, .finalPunctuation, .otherPunctuation: "P"
        case .mathSymbol, .currencySymbol, .modifierSymbol, .otherSymbol: "S"
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: "L"
        case .nonspacingMark, .spacingMark, .enclosingMark: "M"
        case .decimalNumber, .letterNumber, .otherNumber: "N"
        default: "Z"
        }
    }
}
