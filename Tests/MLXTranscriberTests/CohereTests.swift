import Foundation
import MLX
import Testing
@testable import MLXTranscriber
import SpeechTranscriber

struct CohereWindowTests {

    @Test func shortAudioIsOneWindow() {
        let windows = CohereTranscribeModel.windows(sampleCount: 16_000 * 35, sampleRate: 16_000) { _ in 1 }
        #expect(windows == [0..<(16_000 * 35)])
    }

    @Test func longAudioIsCutAtTheStartOfTheQuietestStretch() {
        // 94 s of loud audio; quiet stretches inside each five-second search
        // span before the 35-second limit.
        let rate = 16_000
        var samples = [Float](repeating: 0.5, count: rate * 94)
        let quiet = [rate * 32 + 1_600 * 3, rate * 31 + 1_600 * 2 + rate * 35]
        for start in quiet { for i in start..<(start + 1_600) { samples[i] = 0 } }
        let windows = CohereTranscribeModel.windows(sampleCount: samples.count, sampleRate: rate) { range in
            samples[range].reduce(0) { $0 + $1 * $1 } / Float(range.count)
        }
        #expect(windows.count == 3)
        #expect(windows[0].upperBound == quiet[0])
        #expect(windows[1].upperBound == quiet[1])
        #expect(windows.last?.upperBound == samples.count)
        for (a, b) in zip(windows, windows.dropFirst()) { #expect(a.upperBound == b.lowerBound) }
        #expect(windows.allSatisfy { $0.count <= rate * 35 })
    }

    @Test func evenEnergyCutsAtTheFirstCandidate() {
        // Python's min() keeps the first of equal energies.
        let windows = CohereTranscribeModel.windows(sampleCount: 16_000 * 50, sampleRate: 16_000) { _ in 0 }
        #expect(windows.map(\.upperBound) == [16_000 * 30, 16_000 * 50])
    }
}

struct CohereLoadingTests {

    @Test func checkpointKeysMapOntoTheModules() {
        let one = MLXArray(Float(1))
        let keys = CohereTranscribeModel.sanitize([
            "model.encoder.subsampler.layers.0.weight": one,
            "model.encoder.subsampler.layers.2.weight": one,
            "model.encoder.subsampler.layers.3.bias": one,
            "model.encoder.subsampler.layers.5.weight": one,
            "model.encoder.subsampler.layers.6.weight": one,
            "model.encoder.subsampler.linear.scales": one,
            "model.decoder.embed_tokens.weight": one,
            "word_boundary_head.classifier.weight": one,
            "word_timestamp_head.8.bias": one,
            "proj_out.weight": one,
        ], tiedEmbeddings: true, alignment: false).keys.sorted()
        #expect(keys == [
            "decoder.embed_tokens.weight",
            "encoder.subsampler.conv_in.weight",
            "encoder.subsampler.depthwise.0.weight",
            "encoder.subsampler.depthwise.1.weight",
            "encoder.subsampler.linear.scales",
            "encoder.subsampler.pointwise.0.bias",
            "encoder.subsampler.pointwise.1.weight",
        ])
    }

    @Test func alignmentHeadsKeepTheirKeysWithoutTheLayerIndex() {
        let one = MLXArray(Float(1))
        let keys = CohereTranscribeModel.sanitize([
            "word_boundary_head.classifier.weight": one,
            "word_timestamp_head.8.bias": one,
            "word_timestamp_head.8.weight": one,
        ], tiedEmbeddings: true, alignment: true).keys.sorted()
        #expect(keys == ["word_boundary_head.classifier.weight", "word_timestamp_head.bias", "word_timestamp_head.weight"])
    }

    @Test func languagesMapToPromptCodes() throws {
        #expect(try MLXEngine.cohereLanguage(nil) == "auto")
        #expect(try MLXEngine.cohereLanguage("auto") == "auto")
        #expect(try MLXEngine.cohereLanguage("en-GB") == "en")
        #expect(try MLXEngine.cohereLanguage("ZH_Hans") == "zh")
        #expect(throws: TranscriptionError.self) { try MLXEngine.cohereLanguage("sv") }
    }

    @Test func modelsNameTheVersionTwoCheckpoints() {
        #expect(MLXASRModel.cohere.repoID == "mlx-community/cohere-transcribe-2.0-8bit")
        #expect(MLXASRModel.cohereNano.repoID == "mlx-community/cohere-transcribe-2.0-nano-8bit")
        #expect(MLXASRModel.cohere.isCohere && MLXASRModel.cohereNano.isCohere && !MLXASRModel.qwen3.isCohere)
    }
}

struct CohereTokenizerTests {

    /// A small tokenizer.json in the shape Cohere's uses.
    private static let json = """
    {"added_tokens": [
      {"id": 0, "content": "<unk>", "special": true},
      {"id": 3, "content": "<|endoftext|>", "special": true},
      {"id": 4, "content": "<|startoftranscript|>", "special": true},
      {"id": 5, "content": "<|pnc|>", "special": true},
      {"id": 7, "content": "<|startofcontext|>", "special": true},
      {"id": 8, "content": "<|verbatim|>", "special": true},
      {"id": 9, "content": "<|en|>", "special": true},
      {"id": 10, "content": "<|unklang|>", "special": true}],
     "model": {"type": "BPE", "vocab": {
      "<unk>": 0, "<|endoftext|>": 3, "\\u2581": 11, "\\u2581Hello": 12, "\\u2581world": 13, ".": 14,
      "<0xE2>": 15, "<0x82>": 16, "<0xAC>": 17, "<0xFF>": 18, "\\u2581costs": 19, "5": 20}}}
    """

    @Test func decodesPiecesBytesAndSkipsSpecialTokens() throws {
        let tokenizer = try CohereTokenizer(data: Data(Self.json.utf8))
        #expect(tokenizer.decode([12, 13, 14, 3]) == "Hello world.")
        // A byte-fallback run that is valid UTF-8 becomes its character…
        #expect(tokenizer.decode([19, 11, 15, 16, 17, 20]) == "costs €5")
        // …and one that is not becomes a replacement character per byte.
        #expect(tokenizer.decode([12, 18]) == "Hello\u{FFFD}")
    }

    @Test func buildsThePrompt() throws {
        let tokenizer = try CohereTokenizer(data: Data(Self.json.utf8))
        #expect(try tokenizer.prompt(startToken: 11, language: "en") == [11, 7, 4, 5, 8, 9])
        #expect(try tokenizer.prompt(startToken: 11, language: "auto") == [11, 7, 4, 5, 8, 10])
    }
}

/// These need Cohere Transcribe 2.0 Nano in the Hugging Face cache
/// (`MLXTranscriber.install(.cohereNano)`); they are skipped when it is not.
@Suite(.enabled(if: MLXTranscriber.isInstalled(.cohereNano)))
struct CohereCheckpointTests {

    private var folder: URL { MLXEngine.folder(.cohereNano) }

    @Test func promptMatchesTheReference() throws {
        let tokenizer = try CohereTokenizer(contentsOf: folder.appendingPathComponent("tokenizer.json"))
        // The ids mlx-audio's Python builds for the same prompts.
        #expect(try tokenizer.prompt(startToken: 13_764, language: "en") == [13_764, 7, 4, 5, 221, 62])
        #expect(try tokenizer.prompt(startToken: 13_764, language: "auto") == [13_764, 7, 4, 5, 221, 21])
    }

    @Test func decodesLikeHuggingFaceTokenizers() throws {
        let tokenizer = try CohereTokenizer(contentsOf: folder.appendingPathComponent("tokenizer.json"))
        // Ids and text from `tokenizers` for the same sentence.
        let ids = [749, 1575, 13781, 13802, 548, 1255, 1143, 623, 6977, 677, 2191, 14046, 13905, 5050,
                   974, 14551, 576, 630, 1016, 13764, 14663, 13764, 13501, 13785, 3]
        #expect(tokenizer.decode(ids) == "The café in Zürich opened at 9:45, naïve as ever — 東京.")
    }

    @Test func melFeaturesAreNormalisedAndMasked() {
        let frontend = CohereFrontend()
        #expect(frontend.filterbank.shape == [128, 257])
        let tone = MLXArray((0..<16_000).map { Float(sin(Double($0) * 0.1)) * 0.1 })
        let (features, length) = frontend(tone)
        #expect(features.shape == [1, 101, 128])
        #expect(length == 100)
        // Each mel bin has zero mean over the valid frames; the last frame is padding.
        let mean = features[0, ..<length, 0...].mean(axis: 0).abs().max().item(Float.self)
        #expect(mean < 1e-3)
        #expect(features[0, length, 0...].abs().max().item(Float.self) == 0)
    }

    @Test func alignmentVocabularyMatchesTheHead() throws {
        let model = try CohereTranscribeModel(directory: folder)
        #expect(model.hasWordTimestamps)
        let aligner = try CohereWordAligner(directory: folder, decoder: model.tokenizer)
        #expect(aligner.vocabulary.count + 1 == model.config.alignment?.wordTimestampVocabSize)
        // Words, their CTC labels, lone punctuation dropped.
        let targets = try aligner.targets("Hello, world — 3.5 km.", language: "en")
        #expect(targets.map(\.word) == ["Hello,", "world", "3.5", "km."])
        #expect(targets.allSatisfy { !$0.labels.isEmpty })
    }

    @Test func transcribesSilenceWithoutFailing() throws {
        let model = try CohereTranscribeModel(directory: folder)
        let silence = MLXArray.zeros([16_000 * 40], dtype: .float32)
        let windows = try model.transcribe(silence, language: "en", wordTimestamps: true, maxTokens: 64)
        #expect(windows.count == 2)
        #expect(windows.first?.range.lowerBound == 0)
        #expect(windows.last?.range.upperBound == 16_000 * 40)
        #expect(windows.allSatisfy { $0.tokens.count <= 64 })
        #expect(windows.allSatisfy { $0.alignmentError == nil })
        #expect(throws: CohereTranscribeModel.Failure.self) {
            try model.transcribe(silence, language: "sv")
        }
    }
}

/// Callers pick an engine before running it, so the language check is public.
@Test func cohereLanguageCheck() {
    #expect(MLXASRModel.cohere.supports(language: "en-GB"))
    #expect(MLXASRModel.cohere.supports(language: nil))
    #expect(MLXASRModel.cohere.supports(language: "auto"))
    #expect(!MLXASRModel.cohere.supports(language: "sv"))
    #expect(MLXASRModel.qwen3.supports(language: "sv"))
}

/// The alignment port against mlx-audio's `alignment.py`: expected values
/// were computed by the Python functions on the same inputs.
struct CohereAlignmentTests {

    @Test func viterbiSpansMatchTheReference() throws {
        let logits: [[Float]] = [
            [0.0, 0.3, -0.27, -0.89, -0.45], [-0.99, 0.06, 1.34, -0.49, -0.62], [0.49, 0.36, 0.11, -0.93, -0.03],
            [0.7, -1.34, -0.46, -1.9, -1.29], [-1.84, -0.24, -1.27, 0.27, 0.16], [-0.19, -2.52, -0.54, -0.05, 0.11],
            [-1.53, -0.48, -0.98, -0.81, 1.06], [-0.81, -0.03, 0.88, -0.58, -0.11], [0.11, 0.06, -1.23, 0.08, 1.36],
            [-1.55, 0.86, 0.12, -0.64, 2.0], [0.76, -1.2, 0.07, 0.58, -0.19], [0.68, -0.07, 0.67, 1.44, -0.68],
        ]
        let labels = [1, 3, 3, 2]
        let targets = CohereWordAligner.ctcTargets(labels, blank: 4)
        let gathered = logits.flatMap { row in targets.map { row[$0] } }
        let spans = try CohereWordAligner.ctcSpans(gathered, frames: logits.count, labelCount: labels.count, labels: labels)
        #expect(spans.map { [$0.start, $0.end] } == [[0, 3], [4, 5], [10, 11], [11, 12]])
        #expect(throws: CohereWordAligner.Failure.self) {
            try CohereWordAligner.ctcSpans(Array(gathered.prefix(targets.count)), frames: 1, labelCount: 4, labels: labels)
        }
    }

    @Test func boundaryPlacementMatchesTheReference() {
        let start = [0.2, -0.46, 0.13, -1.19, -0.58, -0.2, 0.9, 1.15, -1.32, -0.79, 0.65, -1.99, -0.46, -0.1, 1.26, 0.69,
                     -0.33, -0.37, -0.25, 1.52, -0.43, -0.3, 0.35, -0.12, -0.2, -1.11, -0.01, -0.44, 1.17, 0.65, -0.02,
                     0.67, -0.34, 1.05, -0.01, 0.58, -1.29, 0.35, -1.69, -2.04]
        let end = [-0.3, -0.9, 0.16, 2.24, -0.83, -0.62, 0.21, 0.49, -0.18, -0.21, 0.7, 0.52, -1.03, -0.08, 0.04, -1.05,
                   0.26, -0.86, 0.97, 0.19, 0.09, -0.59, -0.12, -2.0, -1.13, 0.36, -2.13, 0.85, -1.75, 0.76, -0.85, 0.78,
                   0.13, -1.54, 1.25, 1.44, -0.07, -0.27, -0.16, -0.98]
        let placed = CohereWordAligner.placeWordBoundaries(
            startScores: start, endScores: end, anchors: [(2, 10), (10, 18), (24, 33)],
            window: 6, penalty: 0.05, minimumDuration: 3)
        #expect(placed?.map { [$0.0, $0.1] } == [[7, 10], [14, 18], [19, 35]])
        #expect(CohereWordAligner.placeWordBoundaries(
            startScores: start, endScores: end, anchors: [(2, 3), (3, 4)],
            window: 1, penalty: 0.05, minimumDuration: 6) == nil)
    }

    @Test func textNormalisesLikePython() {
        let cases: [(String, String?, String)] = [
            ("Hello, World!", nil, "hello world"), ("Straße 3.5 km", nil, "strasse 3.5 km"), ("3.5", nil, "3.5"),
            ("東京、タワー。", "ja", "東京タワー"), ("  A  b\tC ", nil, "a b c"), ("٣٫٥ كم", "ar", "٣.٥ كم"),
            ("fiancé‐like", nil, "fiancélike"),
        ]
        for (text, language, expected) in cases {
            #expect(CohereWordAligner.normalizeText(text, language: language) == expected)
        }
        #expect(CohereWordAligner.normalizePiece("\u{2581}Hello") == "\u{2581}hello")
        #expect(CohereWordAligner.normalizePiece("\u{2581},") == "")
        #expect(CohereWordAligner.normalizePiece("<0xE2>") == "<0xE2>")
        #expect(CohereWordAligner.normalizePiece("'s") == "s")
        #expect(CohereWordAligner.groupWordPieces(["\u{2581}Hel", "lo", "\u{2581}you"], language: "en")
            == [["\u{2581}Hel", "lo"], ["\u{2581}you"]])
        #expect(CohereWordAligner.groupWordPieces(["東", "京"], language: "zh") == [["東"], ["京"]])
        #expect(CohereWordAligner.isChineseOrJapaneseScript("他被找到时身穿T恤衫"))
        #expect(!CohereWordAligner.isChineseOrJapaneseScript("29岁的Mala医生"))
    }

    @Test func sentencesKeepTheTextAndTakeTheirWordsTimes() {
        let words = [
            CohereWord(text: "Hello", start: 0.5, end: 0.9), CohereWord(text: "there.", start: 1.0, end: 1.4),
            CohereWord(text: "Is", start: 2.0, end: 2.1), CohereWord(text: "it", start: 2.1, end: 2.2),
            CohereWord(text: "3.5?", start: 2.3, end: 2.9),
        ]
        let sentences = CohereSegments.sentences("Hello there. — Is it 3.5?", words: words, noSpace: false)
        #expect(sentences.map(\.text) == ["Hello there.", "— Is it 3.5?"])
        #expect(sentences.map(\.start) == [0.5, 2.0])
        #expect(sentences.map(\.end) == [1.4, 2.9])

        let cjk = CohereSegments.sentences(
            "你好。再见。", words: [CohereWord(text: "你", start: 0, end: 0.2), CohereWord(text: "再", start: 1, end: 1.2)],
            noSpace: true)
        #expect(cjk.map(\.text) == ["你好。", "再见。"])
    }

    @Test func untimedWindowsStayWhole() {
        let window = CohereTranscribeModel.Window(range: 0..<32_000, tokens: [1], text: "Hello there.", words: nil)
        let segments = CohereSegments.make([window], sampleRate: 16_000, segmentation: .word, noSpace: false)
        #expect(segments == [TranscriptSegment(id: 1, text: "Hello there.", start: 0, end: 2)])
    }
}
