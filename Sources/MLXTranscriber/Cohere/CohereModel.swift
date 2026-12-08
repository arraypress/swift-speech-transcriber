//
//  CohereModel.swift
//  MLXTranscriber
//
//  Cohere Transcribe 2.0 (`cohere_asr_v2`): a Conformer encoder (RoPE
//  self-attention with q/k RMSNorm) and a Transformer decoder (grouped-query
//  self-attention, cross-attention). Ported from mlx-audio's Python
//  `cohere_asr_v2.py` (Copyright © 2026 Neywa Labs Inc., MIT), adapted from the
//  Apache-2.0 Transformers implementation; module structure and parameter
//  names follow it so its MLX checkpoints load unchanged, the two word-timing
//  heads included. See THIRD_PARTY_NOTICES.md.
//

import Foundation
import MLX
import MLXNN

// MARK: - Shared blocks

final class CohereFeedForward: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ c: CohereConfig.Stack) {
        _gateProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: c.mlpBias)
        _upProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: c.mlpBias)
        _downProj.wrappedValue = Linear(c.intermediateSize, c.hiddenSize, bias: c.mlpBias)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

/// A key/value cache grown in 256-step blocks, as mlx-lm's `KVCache`.
final class CohereKVCache {
    private var keys: MLXArray?
    private var values: MLXArray?
    private(set) var offset = 0
    private let step = 256

    func updateAndFetch(_ k: MLXArray, _ v: MLXArray) -> (MLXArray, MLXArray) {
        let previous = offset
        let incoming = k.dim(2)
        if keys == nil || previous + incoming > keys!.dim(2) {
            let steps = (step + incoming - 1) / step
            let kShape = [k.dim(0), k.dim(1), steps * step, k.dim(3)]
            let vShape = [v.dim(0), v.dim(1), steps * step, v.dim(3)]
            let newK = MLXArray.zeros(kShape, dtype: k.dtype)
            let newV = MLXArray.zeros(vShape, dtype: v.dtype)
            if var oldK = keys, var oldV = values {
                if previous % step != 0 {
                    oldK = oldK[.ellipsis, ..<previous, 0...]
                    oldV = oldV[.ellipsis, ..<previous, 0...]
                }
                keys = concatenated([oldK, newK], axis: 2)
                values = concatenated([oldV, newV], axis: 2)
            } else {
                keys = newK
                values = newV
            }
        }
        offset += incoming
        keys![.ellipsis, previous ..< offset, 0...] = k
        values![.ellipsis, previous ..< offset, 0...] = v
        return (keys![.ellipsis, ..<offset, 0...], values![.ellipsis, ..<offset, 0...])
    }
}

/// Per-layer decoder state: the self-attention cache and the cross-attention
/// keys/values, computed once from the encoder output.
final class CohereLayerCache {
    let selfAttention = CohereKVCache()
    var cross: (MLXArray, MLXArray)?
}

final class CohereAttention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let cross: Bool

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    let rope: RoPE?

    init(_ c: CohereConfig.Stack, encoder: Bool = false, cross: Bool = false) {
        heads = c.numAttentionHeads
        headDim = c.resolvedHeadDim
        kvHeads = encoder || cross ? heads : (c.numKeyValueHeads ?? heads)
        scale = Float(pow(Double(headDim), -0.5))
        self.cross = cross
        _qProj.wrappedValue = Linear(c.hiddenSize, heads * headDim, bias: c.attentionBias)
        _kProj.wrappedValue = Linear(c.hiddenSize, kvHeads * headDim, bias: c.attentionBias)
        _vProj.wrappedValue = Linear(c.hiddenSize, kvHeads * headDim, bias: c.attentionBias)
        _oProj.wrappedValue = Linear(heads * headDim, c.hiddenSize, bias: encoder || c.attentionBias)
        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: c.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: c.rmsNormEps)
        rope = cross ? nil : RoPE(dimensions: headDim, traditional: false, base: c.ropeTheta)
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: CohereLayerCache? = nil,
        memory: MLXArray? = nil
    ) -> MLXArray {
        let (b, t) = (x.dim(0), x.dim(1))
        var q = qNorm(qProj(x).reshaped(b, t, heads, headDim)).transposed(0, 2, 1, 3)
        var k: MLXArray
        var v: MLXArray
        if cross, let cached = cache?.cross {
            (k, v) = cached
        } else {
            let source = cross ? memory! : x
            k = kNorm(kProj(source).reshaped(b, -1, kvHeads, headDim)).transposed(0, 2, 1, 3)
            v = vProj(source).reshaped(b, -1, kvHeads, headDim).transposed(0, 2, 1, 3)
            if cross, let cache { cache.cross = (k, v) }
        }
        if let rope {
            let offset = cache?.selfAttention.offset ?? 0
            q = rope(q, offset: offset)
            k = rope(k, offset: offset)
            if let cache { (k, v) = cache.selfAttention.updateAndFetch(k, v) }
        }
        let y = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: mask)
        return oProj(y.transposed(0, 2, 1, 3).reshaped(b, t, -1))
    }
}

// MARK: - Encoder

final class CohereConvolution: Module {
    @ModuleInfo(key: "pointwise_conv1") var pointwiseConv1: Conv1d
    @ModuleInfo(key: "depthwise_conv") var depthwiseConv: Conv1d
    @ModuleInfo(key: "norm") var norm: BatchNorm
    @ModuleInfo(key: "pointwise_conv2") var pointwiseConv2: Conv1d

    init(_ c: CohereConfig.Stack) {
        let d = c.hiddenSize
        let k = c.convKernelSize ?? 9
        let bias = c.convolutionBias ?? true
        _pointwiseConv1.wrappedValue = Conv1d(inputChannels: d, outputChannels: 2 * d, kernelSize: 1, bias: bias)
        _depthwiseConv.wrappedValue = Conv1d(
            inputChannels: d, outputChannels: d, kernelSize: k, padding: k / 2, groups: d, bias: bias)
        _norm.wrappedValue = BatchNorm(featureCount: d, eps: 1e-5)
        _pointwiseConv2.wrappedValue = Conv1d(inputChannels: d, outputChannels: d, kernelSize: 1, bias: bias)
    }

    func callAsFunction(_ x: MLXArray, valid: MLXArray) -> MLXArray {
        let halves = split(pointwiseConv1(x), parts: 2, axis: -1)
        var x = halves[0] * sigmoid(halves[1])
        x = x * valid[0..., 0..., .newAxis].asType(x.dtype)
        return pointwiseConv2(silu(norm(depthwiseConv(x))))
    }
}

/// The 8x time/frequency subsampler. mlx-audio keeps its layers in one list
/// (`conv, SiLU, [depthwise, pointwise, SiLU] × n`); here the convolutions
/// are named, and ``CohereTranscribeModel/sanitize(_:)`` maps the keys.
final class CohereSubsampler: Module {
    @ModuleInfo(key: "conv_in") var convIn: Conv2d
    @ModuleInfo(key: "depthwise") var depthwise: [Conv2d]
    @ModuleInfo(key: "pointwise") var pointwise: [Conv2d]
    @ModuleInfo(key: "linear") var linear: Linear
    let stride: Int

    init(_ c: CohereConfig.Stack) {
        let k = c.subsamplingConvKernelSize ?? 3
        let s = c.subsamplingConvStride ?? 2
        let d = c.subsamplingConvChannels ?? 256
        let factor = c.subsamplingFactor ?? 8
        let mels = c.numMelBins ?? 128
        stride = s
        let count = Int(log2(Double(factor)))
        _convIn.wrappedValue = Conv2d(
            inputChannels: 1, outputChannels: d, kernelSize: .init(k), stride: .init(s), padding: .init(k / 2))
        _depthwise.wrappedValue = (0..<(count - 1)).map { _ in
            Conv2d(inputChannels: d, outputChannels: d, kernelSize: .init(k), stride: .init(s),
                   padding: .init(k / 2), groups: d)
        }
        _pointwise.wrappedValue = (0..<(count - 1)).map { _ in
            Conv2d(inputChannels: d, outputChannels: d, kernelSize: 1)
        }
        // mlx-audio sizes this as d * (mels // s**count); equal for 128 mels.
        _linear.wrappedValue = Linear(d * (mels / Int(pow(Double(s), Double(count)))), c.hiddenSize)
    }

    private static func mask(_ x: MLXArray, length: Int) -> MLXArray {
        let valid = MLXArray(Int32(0) ..< Int32(x.dim(1)))[.newAxis, 0...] .< Int32(length)
        return x * valid[0..., 0..., .newAxis, .newAxis].asType(x.dtype)
    }

    func callAsFunction(_ features: MLXArray, length: Int) -> (MLXArray, Int) {
        let timeValid = MLXArray(Int32(0) ..< Int32(features.dim(1)))[.newAxis, 0...] .< Int32(length)
        var x = features * timeValid[0..., 0..., .newAxis].asType(features.dtype)
        x = x[0..., 0..., 0..., .newAxis]
        var length = length

        x = convIn(x)
        length = (length - 1) / stride + 1
        x = silu(Self.mask(x, length: length))
        for (dw, pw) in zip(depthwise, pointwise) {
            x = dw(x)
            length = (length - 1) / stride + 1
            x = Self.mask(x, length: length)
            x = Self.mask(pw(x), length: length)
            x = silu(x)
        }
        // PyTorch's channel-major flattening within each time step.
        x = x.transposed(0, 1, 3, 2).reshaped(x.dim(0), x.dim(1), -1)
        return (linear(x), length)
    }
}

final class CohereEncoderLayer: Module {
    @ModuleInfo(key: "feed_forward1") var feedForward1: CohereFeedForward
    @ModuleInfo(key: "feed_forward2") var feedForward2: CohereFeedForward
    @ModuleInfo(key: "self_attn") var selfAttention: CohereAttention
    @ModuleInfo(key: "conv") var conv: CohereConvolution
    @ModuleInfo(key: "norm_feed_forward1") var normFeedForward1: RMSNorm
    @ModuleInfo(key: "norm_feed_forward2") var normFeedForward2: RMSNorm
    @ModuleInfo(key: "norm_self_att") var normSelfAttention: RMSNorm
    @ModuleInfo(key: "norm_conv") var normConv: RMSNorm

    init(_ c: CohereConfig.Stack) {
        _feedForward1.wrappedValue = CohereFeedForward(c)
        _feedForward2.wrappedValue = CohereFeedForward(c)
        _selfAttention.wrappedValue = CohereAttention(c, encoder: true)
        _conv.wrappedValue = CohereConvolution(c)
        _normFeedForward1.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _normFeedForward2.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _normSelfAttention.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _normConv.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, valid: MLXArray) -> MLXArray {
        var x = x + 0.5 * feedForward1(normFeedForward1(x))
        x = x + selfAttention(normSelfAttention(x), mask: .array(valid[0..., .newAxis, .newAxis, 0...]))
        x = x + conv(normConv(x), valid: valid)
        return x + 0.5 * feedForward2(normFeedForward2(x))
    }
}

final class CohereEncoder: Module {
    @ModuleInfo(key: "subsampler") var subsampler: CohereSubsampler
    @ModuleInfo(key: "layers") var layers: [CohereEncoderLayer]
    @ModuleInfo(key: "out_norm") var outNorm: RMSNorm

    init(_ c: CohereConfig.Stack) {
        _subsampler.wrappedValue = CohereSubsampler(c)
        _layers.wrappedValue = (0..<c.numHiddenLayers).map { _ in CohereEncoderLayer(c) }
        _outNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    /// The encoded frames, their validity mask `[1, frames]`, and the
    /// output of each layer (0-based) in `capture`, for the word-timing heads.
    func callAsFunction(
        _ features: MLXArray, length: Int, capture: Set<Int> = []
    ) -> (MLXArray, MLXArray, [Int: MLXArray]) {
        var (x, length) = subsampler(features, length: length)
        let valid = MLXArray(Int32(0) ..< Int32(x.dim(1)))[.newAxis, 0...] .< Int32(length)
        var states: [Int: MLXArray] = [:]
        for (index, layer) in layers.enumerated() {
            x = layer(x, valid: valid)
            if capture.contains(index) { states[index] = x }
            eval(x)
        }
        return (outNorm(x), valid, states)
    }
}

// MARK: - Decoder

final class CohereDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttention: CohereAttention
    @ModuleInfo(key: "encoder_attn") var encoderAttention: CohereAttention
    @ModuleInfo(key: "mlp") var mlp: CohereFeedForward
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "final_layernorm") var finalLayerNorm: RMSNorm

    init(_ c: CohereConfig.Stack) {
        _selfAttention.wrappedValue = CohereAttention(c)
        _encoderAttention.wrappedValue = CohereAttention(c, cross: true)
        _mlp.wrappedValue = CohereFeedForward(c)
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _finalLayerNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, memory: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode,
        crossMask: MLXArray, cache: CohereLayerCache
    ) -> MLXArray {
        var x = x + selfAttention(inputLayerNorm(x), mask: mask, cache: cache)
        x = x + encoderAttention(
            postAttentionLayerNorm(x), mask: .array(crossMask), cache: cache, memory: memory)
        return x + mlp(finalLayerNorm(x))
    }
}

final class CohereDecoder: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [CohereDecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "proj") var proj: Linear

    init(_ c: CohereConfig.Stack, vocabSize: Int) {
        _embedTokens.wrappedValue = Embedding(embeddingCount: c.vocabSize ?? vocabSize, dimensions: c.hiddenSize)
        _layers.wrappedValue = (0..<c.numHiddenLayers).map { _ in CohereDecoderLayer(c) }
        _norm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _proj.wrappedValue = Linear(c.encoderHiddenSize ?? c.hiddenSize, c.hiddenSize, bias: false)
    }

    func callAsFunction(
        _ ids: MLXArray, memory: MLXArray, valid: MLXArray, cache: [CohereLayerCache]
    ) -> MLXArray {
        var x = embedTokens(ids)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = ids.dim(1) > 1 ? .causal : .none
        let crossMask = valid[0..., .newAxis, .newAxis, 0...]
        for (layer, state) in zip(layers, cache) {
            x = layer(x, memory: memory, mask: mask, crossMask: crossMask, cache: state)
        }
        return norm(x)
    }
}

// MARK: - Word-timing heads

final class CohereBoundaryBlock: Module {
    @ModuleInfo(key: "norm") var norm: GroupNorm
    @ModuleInfo(key: "conv") var conv: Conv1d
    @ModuleInfo(key: "pointwise_conv") var pointwiseConv: Conv1d

    init(_ d: Int, kernel: Int, dilation: Int) {
        _norm.wrappedValue = GroupNorm(groupCount: 1, dimensions: d, eps: 1e-5, pytorchCompatible: true)
        _conv.wrappedValue = Conv1d(
            inputChannels: d, outputChannels: d, kernelSize: kernel,
            padding: dilation * (kernel / 2), dilation: dilation)
        _pointwiseConv.wrappedValue = Conv1d(inputChannels: d, outputChannels: d, kernelSize: 1)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x + pointwiseConv(gelu(conv(norm(x))))
    }
}

/// Scores every 10 ms spectrogram frame as a word start and a word end,
/// from an encoder layer's output (upsampled 8x) and the spectrogram.
final class CohereWordBoundaryHead: Module {
    @ModuleInfo(key: "encoder_projection") var encoderProjection: Linear
    @ParameterInfo(key: "subframe_embeddings") var subframeEmbeddings: MLXArray
    @ModuleInfo(key: "mel_projection") var melProjection: Conv1d
    @ModuleInfo(key: "blocks") var blocks: [CohereBoundaryBlock]
    @ModuleInfo(key: "classifier") var classifier: Conv1d

    init(_ config: CohereConfig, _ head: CohereConfig.Alignment) {
        let d = head.hiddenSize
        _encoderProjection.wrappedValue = Linear(config.encoder.hiddenSize, d)
        _subframeEmbeddings.wrappedValue = MLXArray.zeros([config.encoder.subsamplingFactor ?? 8, d])
        _melProjection.wrappedValue = Conv1d(
            inputChannels: config.encoder.numMelBins ?? 128, outputChannels: d, kernelSize: 5, padding: 2)
        _blocks.wrappedValue = head.dilations.map { CohereBoundaryBlock(d, kernel: head.kernelSize, dilation: $0) }
        _classifier.wrappedValue = Conv1d(inputChannels: d, outputChannels: 2, kernelSize: 1)
    }

    /// `[1, frames, 2]` start and end logits for `features` `[1, frames, mels]`.
    func callAsFunction(_ states: MLXArray, features: MLXArray) -> MLXArray {
        var x = encoderProjection(states)[0..., 0..., .newAxis, 0...] + subframeEmbeddings
        x = x.reshaped(x.dim(0), -1, x.dim(-1))
        let frames = features.dim(1)
        if x.dim(1) < frames {
            x = padded(x, widths: [.init(0), .init((0, frames - x.dim(1))), .init(0)])
        }
        x = x[0..., ..<frames, 0...] + melProjection(features)
        for block in blocks { x = block(x) }
        return classifier(x)
    }
}

// MARK: - Model

/// The encoder–decoder, keyed as mlx-audio's checkpoints are (`model.encoder…`,
/// `model.decoder…`, after ``CohereTranscribeModel/sanitize(_:)``).
final class CohereNetwork: Module {
    @ModuleInfo(key: "encoder") var encoder: CohereEncoder
    @ModuleInfo(key: "decoder") var decoder: CohereDecoder
    @ModuleInfo(key: "proj_out") var projOut: Linear?
    /// The CTC head on one encoder layer (mlx-audio keeps it at that layer's
    /// index in a list; ``CohereTranscribeModel/sanitize(_:tiedEmbeddings:alignment:)``
    /// drops the index).
    @ModuleInfo(key: "word_timestamp_head") var wordTimestampHead: Conv1d?
    @ModuleInfo(key: "word_boundary_head") var wordBoundaryHead: CohereWordBoundaryHead?

    init(_ config: CohereConfig) {
        _encoder.wrappedValue = CohereEncoder(config.encoder)
        _decoder.wrappedValue = CohereDecoder(config.decoder, vocabSize: config.vocabSize)
        _projOut.wrappedValue = config.tieWordEmbeddings
            ? nil : Linear(config.decoder.hiddenSize, config.vocabSize, bias: false)
        if let head = config.alignment {
            _wordTimestampHead.wrappedValue = Conv1d(
                inputChannels: config.encoder.hiddenSize, outputChannels: head.wordTimestampVocabSize, kernelSize: 1)
            _wordBoundaryHead.wrappedValue = CohereWordBoundaryHead(config, head)
        } else {
            _wordTimestampHead.wrappedValue = nil
            _wordBoundaryHead.wrappedValue = nil
        }
    }

    func logits(_ ids: MLXArray, memory: MLXArray, valid: MLXArray, cache: [CohereLayerCache]) -> MLXArray {
        let x = decoder(ids, memory: memory, valid: valid, cache: cache)
        if let projOut { return projOut(x) }
        return decoder.embedTokens.asLinear(x)
    }
}
