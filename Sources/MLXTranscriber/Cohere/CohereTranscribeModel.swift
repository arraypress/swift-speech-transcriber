//
//  CohereTranscribeModel.swift
//  MLXTranscriber
//
//  Loading and greedy decoding for Cohere Transcribe 2.0, ported from
//  mlx-audio's Python `cohere_asr_v2.py` (Copyright © 2026 Neywa Labs Inc.,
//  MIT). See THIRD_PARTY_NOTICES.md.
//

import Foundation
import MLX
import MLXNN

/// A loaded Cohere Transcribe 2.0 checkpoint.
///
/// `@unchecked Sendable` so ``CohereSession`` can hold it: the session runs
/// one transcription at a time, which is the only way it is used.
final class CohereTranscribeModel: @unchecked Sendable {

    /// One decoded window of the recording.
    struct Window: Sendable {
        /// Sample range of the window in the recording.
        let range: Range<Int>
        /// Greedy token ids, without the prompt and end token.
        let tokens: [Int]
        let text: String
        /// Timed words, when asked for; `nil` if they were not, or if the
        /// transcript could not be aligned.
        var words: [CohereWord]?
        /// Why alignment failed, if it did.
        var alignmentError: String?
    }

    /// Verbatim keeps fillers and repetitions; clean leaves them out.
    enum Mode: String, Sendable {
        case verbatim, clean
    }

    /// Languages the prompt accepts; `auto` lets the model choose.
    static let languages: Set<String> = [
        "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
    ]

    let config: CohereConfig
    let network: CohereNetwork
    let tokenizer: CohereTokenizer
    let frontend: CohereFrontend
    let sampleRate = 16_000
    private let directory: URL
    private var aligner: CohereWordAligner?

    /// Whether the checkpoint has the word-timing heads.
    var hasWordTimestamps: Bool { network.wordTimestampHead != nil && network.wordBoundaryHead != nil }

    enum Failure: Error, CustomStringConvertible {
        case noWeights(URL)
        case unsupportedLanguage(String)
        var description: String {
            switch self {
            case .noWeights(let folder): "no model*.safetensors in \(folder.path)"
            case .unsupportedLanguage(let code): "Cohere Transcribe does not support language \(code)"
            }
        }
    }

    /// Loads `config.json`, `tokenizer.json`, `processor_config.json` and the
    /// `model*.safetensors` weights from a checkpoint folder.
    init(directory: URL) throws {
        let config = try JSONDecoder().decode(
            CohereConfig.self, from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        self.config = config
        self.directory = directory
        tokenizer = try CohereTokenizer(contentsOf: directory.appendingPathComponent("tokenizer.json"))

        var dither: Float = 1e-5
        let processor = directory.appendingPathComponent("processor_config.json")
        if let data = try? Data(contentsOf: processor),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let extractor = json["feature_extractor"] as? [String: Any],
           let value = extractor["dither"] as? Double {
            dither = Float(value)
        }
        frontend = CohereFrontend(melBins: config.encoder.numMelBins ?? 128, dither: dither)

        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasPrefix("model") && $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !files.isEmpty else { throw Failure.noWeights(directory) }
        var weights: [String: MLXArray] = [:]
        for file in files {
            weights.merge(try loadArrays(url: file)) { _, new in new }
        }
        weights = Self.sanitize(weights, tiedEmbeddings: config.tieWordEmbeddings, alignment: config.alignment != nil)

        let network = CohereNetwork(config)
        if let q = config.quantization {
            // Quantize exactly the layers the checkpoint stores quantized.
            quantize(model: network) { path, module in
                guard module is Linear || module is Embedding, weights["\(path).scales"] != nil else { return nil }
                return (q.groupSize, q.bits, .affine)
            }
        }
        try network.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        eval(network.parameters())
        network.train(false)
        self.network = network
    }

    /// Maps mlx-audio checkpoint keys onto this port's modules: drops the
    /// `model.` prefix, names the subsampler's convolutions, and drops the
    /// CTC head's layer index (`word_timestamp_head.8.` → `word_timestamp_head.`).
    /// With `alignment` false the word-timing heads are left out.
    static func sanitize(_ weights: [String: MLXArray], tiedEmbeddings: Bool, alignment: Bool) -> [String: MLXArray] {
        var result: [String: MLXArray] = [:]
        for (key, value) in weights {
            let isHead = key.hasPrefix("word_boundary_head.") || key.hasPrefix("word_timestamp_head.")
            if (isHead && !alignment)
                || key.hasPrefix("preprocessor.") || key.hasSuffix("num_batches_tracked")
                || (key == "proj_out.weight" && tiedEmbeddings) {
                continue
            }
            if key.hasPrefix("word_timestamp_head.") {
                let rest = key.dropFirst("word_timestamp_head.".count)
                let leaf = rest.firstIndex(of: ".").map { rest[rest.index(after: $0)...] } ?? rest
                result["word_timestamp_head.\(leaf)"] = value
                continue
            }
            var key = key.hasPrefix("model.") ? String(key.dropFirst("model.".count)) : key
            let prefix = "encoder.subsampler.layers."
            if key.hasPrefix(prefix) {
                let rest = key.dropFirst(prefix.count)
                if let dot = rest.firstIndex(of: "."), let index = Int(rest[..<dot]) {
                    let leaf = rest[rest.index(after: dot)...]
                    // Python layer list: conv, SiLU, then [depthwise, pointwise, SiLU] × n.
                    let name: String
                    if index == 0 {
                        name = "conv_in"
                    } else if (index - 2) % 3 == 0 {
                        name = "depthwise.\((index - 2) / 3)"
                    } else {
                        name = "pointwise.\((index - 3) / 3)"
                    }
                    key = "encoder.subsampler.\(name).\(leaf)"
                }
            }
            result[key] = value
        }
        return result
    }

    /// The window end Python picks: the start of the quietest 1,600-sample
    /// stretch in the last five seconds before a 35-second limit.
    static func windows(sampleCount: Int, sampleRate: Int, energy: (Range<Int>) -> Float) -> [Range<Int>] {
        let chunk = 35 * sampleRate
        let search = 5 * sampleRate
        let step = 1_600
        var ranges: [Range<Int>] = []
        var position = 0
        while position < sampleCount {
            var end = min(position + chunk, sampleCount)
            if end < sampleCount {
                var best = Float.infinity
                var bestStart = end - search
                for candidate in stride(from: end - search, to: end - step, by: step) {
                    let value = energy(candidate ..< candidate + step)
                    if value < best {
                        best = value
                        bestStart = candidate
                    }
                }
                end = bestStart
            }
            ranges.append(position ..< end)
            position = end
        }
        return ranges
    }

    /// Greedy transcription of a 16 kHz mono waveform, window by window.
    ///
    /// - Parameters:
    ///   - language: A supported code, or `auto`.
    ///   - mode: Verbatim (the default) or clean.
    ///   - wordTimestamps: Also time every word (needs the alignment heads).
    ///   - maxTokens: Per-window token limit; capped by the decoder's positions.
    ///   - progress: Called with the fraction of windows done.
    func transcribe(
        _ waveform: MLXArray,
        language: String,
        mode: Mode = .verbatim,
        wordTimestamps: Bool = false,
        maxTokens: Int = 8_192,
        progress: ((Double) -> Void)? = nil
    ) throws -> [Window] {
        guard language == "auto" || Self.languages.contains(language) else {
            throw Failure.unsupportedLanguage(language)
        }
        let timing = wordTimestamps && hasWordTimestamps
        let waveform = waveform.asType(.float32)
        let count = waveform.dim(0)
        guard count > 0 else { return [] }
        let prompt = try tokenizer.prompt(startToken: config.decoderStartTokenID, language: language, mode: mode.rawValue)
        let budget = min(maxTokens, (config.decoder.maxPositionEmbeddings ?? 4_096) - prompt.count)

        let ranges = Self.windows(sampleCount: count, sampleRate: sampleRate) { range in
            pow(waveform[range], 2).mean().item(Float.self)
        }
        let dtype = network.encoder.subsampler.convIn.weight.dtype
        let capture: Set<Int> = timing ? [config.alignment!.wordTimestampLayer, config.alignment!.wordBoundaryLayer] : []
        var windows: [Window] = []
        for (index, range) in ranges.enumerated() {
            progress?(Double(index) / Double(ranges.count))
            let (rawFeatures, length) = frontend(waveform[range])
            let features = rawFeatures.asType(dtype)
            let (encoded, valid, states) = network.encoder(features, length: length, capture: capture)
            let memory = network.decoder.proj(encoded)
            let cache = network.decoder.layers.map { _ in CohereLayerCache() }
            var ids = MLXArray(prompt.map(Int32.init)).expandedDimensions(axis: 0)
            var tokens: [Int] = []
            for _ in 0..<budget {
                let logits = network.logits(ids, memory: memory, valid: valid, cache: cache)
                let next = argMax(logits[0..., -1, 0...], axis: -1)
                let token = next.item(Int.self)
                if token == config.eosTokenID { break }
                tokens.append(token)
                ids = next.expandedDimensions(axis: 1)
            }
            var window = Window(range: range, tokens: tokens, text: tokenizer.decode(tokens))
            if timing {
                // As in mlx-audio, under `auto` a transcript mostly in Chinese
                // characters or kana is timed token by token.
                var alignmentLanguage: String? = language == "auto" ? nil : language
                if alignmentLanguage == nil, CohereWordAligner.isChineseOrJapaneseScript(window.text) {
                    alignmentLanguage = "zh"
                }
                do {
                    window.words = try alignWords(
                        window.text, language: alignmentLanguage, states: states, features: features,
                        length: length, offset: Double(range.lowerBound) / Double(sampleRate))
                } catch {
                    window.alignmentError = String(describing: error)
                }
            }
            windows.append(window)
        }
        progress?(1)
        return windows
    }

    /// Times the words of one window's transcript from the encoder states
    /// the heads read and the (model-dtype) spectrogram.
    private func alignWords(
        _ text: String, language: String?, states: [Int: MLXArray], features: MLXArray, length: Int, offset: Double
    ) throws -> [CohereWord] {
        guard let head = config.alignment, let ctcHead = network.wordTimestampHead,
              let boundaryHead = network.wordBoundaryHead else { return [] }
        if aligner == nil { aligner = try CohereWordAligner(directory: directory, decoder: tokenizer) }
        let aligner = aligner!
        guard aligner.vocabulary.count + 1 == head.wordTimestampVocabSize else {
            throw CohereWordAligner.Failure.vocabularyMismatch(
                head: head.wordTimestampVocabSize, tokenizer: aligner.vocabulary.count)
        }
        let words = try aligner.targets(text, language: language)
        let labels = words.flatMap(\.labels)
        guard !labels.isEmpty else { return [] }

        let encodedFrames = (length + 7) / 8
        let ctc = ctcHead(states[head.wordTimestampLayer]!.asType(.float32))[0, ..<encodedFrames, 0...]
        let targets = CohereWordAligner.ctcTargets(labels, blank: aligner.vocabulary.count)
        let targetLogits = take(ctc, MLXArray(targets.map(Int32.init)), axis: -1)
        let boundary = boundaryHead(
            states[head.wordBoundaryLayer]![0..., ..<encodedFrames, 0...].asType(.float32),
            features: features[0..., ..<length, 0...].asType(.float32))[0]
        eval(targetLogits, boundary)
        let pairs = boundary.asArray(Float.self)
        return try CohereWordAligner.place(
            words: words,
            ctcFrames: targetLogits.dim(0),
            targetLogits: targetLogits.asArray(Float.self),
            boundary: stride(from: 0, to: pairs.count, by: 2).map { (pairs[$0], pairs[$0 + 1]) },
            offset: offset)
    }
}
