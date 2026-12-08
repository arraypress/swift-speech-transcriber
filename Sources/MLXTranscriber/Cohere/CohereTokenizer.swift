//
//  CohereTokenizer.swift
//  MLXTranscriber
//
//  The two things Cohere Transcribe needs from its `tokenizer.json`: the ids
//  of the prompt's special tokens, and decoding generated ids to text the way
//  Hugging Face `tokenizers` does for this file (`Replace ▁ → space`,
//  `ByteFallback`, `Fuse`, strip one leading space; special tokens skipped).
//

import Foundation

struct CohereTokenizer: Sendable {

    /// Token text by id.
    private let pieces: [String]
    /// Ids of special (added) tokens by their text.
    private let specialIDs: [String: Int]
    /// Ids skipped when decoding.
    private let skipped: Set<Int>

    enum Failure: Error, CustomStringConvertible {
        case malformed(String)
        case missingToken(String)
        var description: String {
            switch self {
            case .malformed(let why): "tokenizer.json: \(why)"
            case .missingToken(let token): "tokenizer.json has no \(token) token"
            }
        }
    }

    init(contentsOf url: URL) throws {
        try self.init(data: Data(contentsOf: url))
    }

    init(data: Data) throws {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let vocab = model["vocab"] as? [String: Int] else {
            throw Failure.malformed("no model.vocab map")
        }
        let added = root["added_tokens"] as? [[String: Any]] ?? []
        var pieces = [String](repeating: "", count: (vocab.values.max() ?? -1) + 1)
        for (piece, id) in vocab where id >= 0 { pieces[id] = piece }
        var specialIDs: [String: Int] = [:]
        var skipped: Set<Int> = []
        for token in added {
            guard let id = token["id"] as? Int, let content = token["content"] as? String else { continue }
            if id >= pieces.count { pieces += [String](repeating: "", count: id - pieces.count + 1) }
            pieces[id] = content
            specialIDs[content] = id
            if token["special"] as? Bool ?? false { skipped.insert(id) }
        }
        self.pieces = pieces
        self.specialIDs = specialIDs
        self.skipped = skipped
    }

    /// The decoder prompt: the start token, then
    /// `<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|lang|>`,
    /// where `lang` is a code or `unklang` to let the model choose.
    func prompt(startToken: Int, language: String, mode: String = "verbatim") throws -> [Int] {
        let language = language == "auto" ? "unklang" : language
        let names = ["startofcontext", "startoftranscript", "pnc", mode, language]
        return try [startToken] + names.map { name in
            guard let id = specialIDs["<|\(name)|>"] else { throw Failure.missingToken("<|\(name)|>") }
            return id
        }
    }

    /// The number of ids.
    var count: Int { pieces.count }

    /// The token text of an id.
    func piece(_ id: Int) -> String { pieces[id] }

    /// Whether an id is a special (added) token.
    func isSpecial(_ id: Int) -> Bool { skipped.contains(id) }

    /// Text for generated ids.
    ///
    /// - Parameters:
    ///   - skipSpecial: Leave out special tokens, as for a transcript.
    ///   - trim: Trim surrounding whitespace; otherwise only the one leading
    ///     space the `Strip` decoder removes goes, as `tokenizers` does.
    func decode(_ ids: [Int], skipSpecial: Bool = true, trim: Bool = true) -> String {
        var text = ""
        var bytes: [UInt8] = []
        func flushBytes() {
            guard !bytes.isEmpty else { return }
            if let string = String(validating: bytes, as: UTF8.self) {
                text += string
            } else {
                text += String(repeating: "\u{FFFD}", count: bytes.count)
            }
            bytes.removeAll()
        }
        for id in ids where id >= 0 && id < pieces.count && !(skipSpecial && skipped.contains(id)) {
            let piece = pieces[id].replacingOccurrences(of: "\u{2581}", with: " ")
            if let byte = Self.byteValue(piece) {
                bytes.append(byte)
            } else {
                flushBytes()
                text += piece
            }
        }
        flushBytes()
        if text.hasPrefix(" ") { text.removeFirst() }
        return trim ? text.trimmingCharacters(in: .whitespacesAndNewlines) : text
    }

    /// The byte a `<0xNN>` fallback token stands for.
    private static func byteValue(_ piece: String) -> UInt8? {
        guard piece.utf8.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">") else { return nil }
        return UInt8(piece.dropFirst(3).prefix(2), radix: 16)
    }
}
