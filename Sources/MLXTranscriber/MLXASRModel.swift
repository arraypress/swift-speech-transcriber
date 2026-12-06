//
//  MLXASRModel.swift
//  MLXTranscriber
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// A speech-recognition model run on the GPU through mlx-audio-swift.
///
/// All three are Apache-2.0 and sit at or near the top of the 2026 Open ASR
/// leaderboard, ahead of Whisper large-v3. Weights download from Hugging Face
/// on first use, then load offline.
///
/// ```swift
/// let transcript = try await MLXTranscriber.transcribe(audioURL: url, model: .qwen3)
/// ```
public enum MLXASRModel: String, Sendable, CaseIterable {

    /// Qwen3-ASR 1.7B (Alibaba) — 30 languages and 22 Chinese dialects; strong
    /// on accents. 8-bit, about 2.5 GB.
    case qwen3

    /// Cohere Transcribe (March 2026) — 14 languages, near the top of the
    /// leaderboard on accuracy. fp16, about 4 GB.
    case cohere

    /// IBM Granite Speech 5.0, 470M turbo CTC — the fastest here (a 15-second
    /// clip in about half a second). English and a few European languages.
    case granite

    /// The Hugging Face repository holding MLX-ready weights.
    public var repoID: String {
        switch self {
        case .qwen3: "mlx-community/Qwen3-ASR-1.7B-8bit"
        // The conversion mlx-audio-swift's own Cohere port names and tests.
        case .cohere: "beshkenadze/cohere-transcribe-03-2026-mlx-fp16"
        case .granite: "ibm-granite/granite-speech-5.0-470m-turboctc"
        }
    }

    /// A human-readable name for a model picker.
    public var displayName: String {
        switch self {
        case .qwen3: "Qwen3-ASR 1.7B"
        case .cohere: "Cohere Transcribe"
        case .granite: "Granite Speech 5.0 (470M)"
        }
    }

    /// The approximate download size in megabytes.
    public var approximateDownloadMB: Int {
        switch self {
        case .qwen3: 2_470
        case .cohere: 4_100
        case .granite: 1_000
        }
    }

    /// The model-weights licence.
    public var license: String { "Apache-2.0" }
}
