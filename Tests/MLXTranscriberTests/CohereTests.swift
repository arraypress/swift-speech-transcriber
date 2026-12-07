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
        ], tiedEmbeddings: true).keys.sorted()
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

    @Test func transcribesSilenceWithoutFailing() throws {
        let model = try CohereTranscribeModel(directory: folder)
        let silence = MLXArray.zeros([16_000 * 40], dtype: .float32)
        let windows = try model.transcribe(silence, language: "en", maxTokens: 64)
        #expect(windows.count == 2)
        #expect(windows.first?.range.lowerBound == 0)
        #expect(windows.last?.range.upperBound == 16_000 * 40)
        #expect(windows.allSatisfy { $0.tokens.count <= 64 })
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
