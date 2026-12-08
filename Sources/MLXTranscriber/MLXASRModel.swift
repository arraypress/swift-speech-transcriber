//
//  MLXASRModel.swift
//  MLXTranscriber
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// A speech-recognition model run on the GPU through mlx-audio-swift.
///
/// All are Apache-2.0 and sit at or near the top of the 2026 Open ASR
/// leaderboard, ahead of Whisper large-v3. Weights download from Hugging Face
/// on first use, then load offline.
///
/// ```swift
/// let transcript = try await MLXTranscriber.transcribe(audioURL: url, model: .cohere)
/// ```
public enum MLXASRModel: String, Sendable, CaseIterable {

    /// Qwen3-ASR 1.7B (Alibaba) — 30 languages and 22 Chinese dialects; strong
    /// on accents. 8-bit, about 2.5 GB.
    case qwen3

    /// Cohere Transcribe 2.0 (2.15B) — 14 languages; the most accurate here on
    /// a Scottish accent, and fast (a 31-second clip in under two seconds).
    /// 8-bit, about 2.4 GB. The default.
    case cohere

    /// Cohere Transcribe 2.0 Nano (0.45B) — the same languages, smaller and
    /// about three times faster. 8-bit, about 0.55 GB.
    case cohereNano

    /// IBM Granite Speech 5.0, 470M turbo CTC — the fastest here (a 15-second
    /// clip in about half a second). English and a few European languages.
    case granite

    /// The Hugging Face repository holding MLX-ready weights.
    public var repoID: String {
        switch self {
        case .qwen3: "mlx-community/Qwen3-ASR-1.7B-8bit"
        case .cohere: "mlx-community/cohere-transcribe-2.0-8bit"
        case .cohereNano: "mlx-community/cohere-transcribe-2.0-nano-8bit"
        case .granite: "ibm-granite/granite-speech-5.0-470m-turboctc"
        }
    }

    /// A human-readable name for a model picker.
    public var displayName: String {
        switch self {
        case .qwen3: "Qwen3-ASR 1.7B"
        case .cohere: "Cohere Transcribe 2.0"
        case .cohereNano: "Cohere Transcribe 2.0 Nano"
        case .granite: "Granite Speech 5.0 (470M)"
        }
    }

    /// The approximate download size in megabytes.
    public var approximateDownloadMB: Int {
        switch self {
        case .qwen3: 2_470
        case .cohere: 2_450
        case .cohereNano: 560
        case .granite: 1_000
        }
    }

    /// The model-weights licence.
    public var license: String { "Apache-2.0" }

    /// Whether this model hears a language, given as a code or identifier
    /// (`en`, `en-GB`); `nil`, empty or `auto` means "let the model decide"
    /// and is always accepted. Only Cohere's list is known here: the other
    /// models answer `true` and report an unsupported language themselves.
    public func supports(language: String?) -> Bool {
        switch self {
        case .cohere, .cohereNano:
            return (try? MLXEngine.cohereLanguage(language)) != nil
        case .qwen3, .granite:
            return true
        }
    }
}

/// How Cohere Transcribe writes what it hears. The other models have one way.
public enum TranscriptMode: String, Sendable, CaseIterable {
    /// As spoken: fillers ("uh", "um"), repetitions and false starts kept.
    case verbatim
    /// Readable: fillers and repetitions left out.
    case clean
}
