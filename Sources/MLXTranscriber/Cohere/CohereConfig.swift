//
//  CohereConfig.swift
//  MLXTranscriber
//
//  Cohere Transcribe 2.0 (`cohere_asr_v2`), ported from mlx-audio's Python
//  implementation (Copyright © 2026 Neywa Labs Inc., MIT), itself adapted from
//  the Apache-2.0 Transformers Cohere ASR v2 model. See THIRD_PARTY_NOTICES.md.
//

import Foundation

/// The parts of a Cohere Transcribe 2.0 `config.json` the port reads.
struct CohereConfig: Decodable, Sendable {

    /// One stack's settings; the encoder and decoder share field names.
    struct Stack: Decodable, Sendable {
        let hiddenSize: Int
        let numHiddenLayers: Int
        let numAttentionHeads: Int
        let numKeyValueHeads: Int?
        let headDim: Int?
        let intermediateSize: Int
        let rmsNormEps: Float
        let ropeTheta: Float
        let attentionBias: Bool
        let mlpBias: Bool
        // Encoder only.
        let convolutionBias: Bool?
        let convKernelSize: Int?
        let subsamplingFactor: Int?
        let subsamplingConvChannels: Int?
        let subsamplingConvKernelSize: Int?
        let subsamplingConvStride: Int?
        let numMelBins: Int?
        // Decoder only.
        let vocabSize: Int?
        let maxPositionEmbeddings: Int?
        let encoderHiddenSize: Int?

        /// Per-head width: explicit, or the hidden size split across heads.
        var resolvedHeadDim: Int { headDim ?? hiddenSize / numAttentionHeads }

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case numHiddenLayers = "num_hidden_layers"
            case numAttentionHeads = "num_attention_heads"
            case numKeyValueHeads = "num_key_value_heads"
            case headDim = "head_dim"
            case intermediateSize = "intermediate_size"
            case rmsNormEps = "rms_norm_eps"
            case ropeParameters = "rope_parameters"
            case attentionBias = "attention_bias"
            case mlpBias = "mlp_bias"
            case convolutionBias = "convolution_bias"
            case convKernelSize = "conv_kernel_size"
            case subsamplingFactor = "subsampling_factor"
            case subsamplingConvChannels = "subsampling_conv_channels"
            case subsamplingConvKernelSize = "subsampling_conv_kernel_size"
            case subsamplingConvStride = "subsampling_conv_stride"
            case numMelBins = "num_mel_bins"
            case vocabSize = "vocab_size"
            case maxPositionEmbeddings = "max_position_embeddings"
            case encoderHiddenSize = "encoder_hidden_size"
        }

        private struct RopeParameters: Decodable {
            let ropeTheta: Float
            enum CodingKeys: String, CodingKey { case ropeTheta = "rope_theta" }
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
            numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
            numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
            numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads)
            headDim = try c.decodeIfPresent(Int.self, forKey: .headDim)
            intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
            rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
            ropeTheta = try c.decode(RopeParameters.self, forKey: .ropeParameters).ropeTheta
            attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
            mlpBias = try c.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? false
            convolutionBias = try c.decodeIfPresent(Bool.self, forKey: .convolutionBias)
            convKernelSize = try c.decodeIfPresent(Int.self, forKey: .convKernelSize)
            subsamplingFactor = try c.decodeIfPresent(Int.self, forKey: .subsamplingFactor)
            subsamplingConvChannels = try c.decodeIfPresent(Int.self, forKey: .subsamplingConvChannels)
            subsamplingConvKernelSize = try c.decodeIfPresent(Int.self, forKey: .subsamplingConvKernelSize)
            subsamplingConvStride = try c.decodeIfPresent(Int.self, forKey: .subsamplingConvStride)
            numMelBins = try c.decodeIfPresent(Int.self, forKey: .numMelBins)
            vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize)
            maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings)
            encoderHiddenSize = try c.decodeIfPresent(Int.self, forKey: .encoderHiddenSize)
        }
    }

    struct Quantization: Decodable, Sendable {
        let groupSize: Int
        let bits: Int
        enum CodingKeys: String, CodingKey {
            case groupSize = "group_size"
            case bits
        }
    }

    let encoder: Stack
    let decoder: Stack
    let vocabSize: Int
    let tieWordEmbeddings: Bool
    let eosTokenID: Int
    let decoderStartTokenID: Int
    let quantization: Quantization?

    enum CodingKeys: String, CodingKey {
        case encoder = "encoder_config"
        case decoder = "decoder_config"
        case vocabSize = "vocab_size"
        case tieWordEmbeddings = "tie_word_embeddings"
        case eosTokenID = "eos_token_id"
        case decoderStartTokenID = "decoder_start_token_id"
        case quantization
        case quantizationConfig = "quantization_config"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        encoder = try c.decode(Stack.self, forKey: .encoder)
        self.decoder = try c.decode(Stack.self, forKey: .decoder)
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 16_384
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
        eosTokenID = try c.decodeIfPresent(Int.self, forKey: .eosTokenID) ?? 3
        decoderStartTokenID = try c.decodeIfPresent(Int.self, forKey: .decoderStartTokenID) ?? 13_764
        quantization = try c.decodeIfPresent(Quantization.self, forKey: .quantization)
            ?? c.decodeIfPresent(Quantization.self, forKey: .quantizationConfig)
    }
}
