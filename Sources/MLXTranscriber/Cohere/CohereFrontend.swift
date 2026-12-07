//
//  CohereFrontend.swift
//  MLXTranscriber
//
//  Log-mel features for Cohere Transcribe, op for op as mlx-audio's Python
//  `CohereAudioFrontend` and `mlx_audio.dsp` compute them (MIT, Prince Canuma
//  and contributors), so the features — and so the decoded tokens — match.
//  See THIRD_PARTY_NOTICES.md.
//

import Foundation
import MLX

struct CohereFrontend {

    let sampleRate = 16_000
    let nFFT = 512
    let winLength = 400
    let hopLength = 160
    let melBins: Int
    let preemphasis: Float = 0.97
    let logGuard: Float = 5.960_464_477_539_063e-08  // 2^-24
    let normEpsilon: Float = 1e-5
    /// Gaussian noise added before analysis; seeded by the sample count, so
    /// the same audio always gets the same noise.
    let dither: Float

    /// The 512-point analysis window: a symmetric 400-point Hann, centred.
    let window: MLXArray
    /// Slaney-normalised mel filterbank, `[melBins, nFFT/2 + 1]`.
    let filterbank: MLXArray

    init(melBins: Int = 128, dither: Float = 1e-5) {
        self.melBins = melBins
        self.dither = dither
        let (size, fft) = (400, 512)
        let hann = (0..<size).map { n in
            Float(0.5 * (1 - cos(2 * Double.pi * Double(n) / Double(size - 1))))
        }
        let left = (fft - size) / 2
        var padded = [Float](repeating: 0, count: fft)
        padded.replaceSubrange(left..<(left + size), with: hann)
        window = MLXArray(padded)
        filterbank = Self.melFilters(sampleRate: 16_000, nFFT: fft, melBins: melBins)
        eval(window, filterbank)
    }

    /// Features `[1, frames, melBins]` (float32) and the valid frame count.
    func callAsFunction(_ waveform: MLXArray) -> (MLXArray, Int) {
        var waveform = waveform.asType(.float32)
        let count = waveform.dim(0)
        if dither > 0 {
            let key = MLXRandom.key(UInt64(count))
            let noise = MLXRandom.normal([count], dtype: .float32, key: key)
            waveform = waveform + dither * noise
        }

        var x = waveform
        if preemphasis > 0, count > 1 {
            x = concatenated([x[0..<1], x[1...] - preemphasis * x[..<(count - 1)]], axis: 0)
        }

        // STFT: centred with zero padding, frames hop by `hopLength`.
        let half = nFFT / 2
        x = padded(x, widths: [IntOrPair((half, half))])
        let frameCount = 1 + (x.dim(0) - nFFT) / hopLength
        let frames = asStrided(x, [frameCount, nFFT], strides: [hopLength, 1])
        let spectrum = rfft(frames * window)
        let power = square(abs(spectrum)).asType(.float32)
        var mel = matmul(filterbank.asType(power.dtype), power.T)
        mel = log(mel + logGuard)

        let sequenceLength = min(max(count / hopLength, 0), mel.dim(1))
        if sequenceLength > 0 {
            let valid = mel[0..., ..<sequenceLength]
            let mean = valid.mean(axis: 1, keepDims: true)
            let variance: MLXArray
            if sequenceLength > 1 {
                variance = pow(valid - mean, 2).sum(axis: 1, keepDims: true) / Float(sequenceLength - 1)
            } else {
                variance = zeros(like: mean)
            }
            mel = (mel - mean) / (sqrt(variance) + normEpsilon)
        }
        if sequenceLength < mel.dim(1) {
            let mask = MLXArray(Int32(0) ..< Int32(mel.dim(1)))[.newAxis, 0...] .< Int32(sequenceLength)
            mel = which(mask, mel, MLXArray(Float(0)))
        }
        return (mel.T.asType(.float32).expandedDimensions(axis: 0), sequenceLength)
    }

    /// mlx-audio's `mel_filters(norm="slaney", mel_scale="slaney")`, float32.
    static func melFilters(sampleRate: Int, nFFT: Int, melBins: Int) -> MLXArray {
        let fSp = 200.0 / 3
        let minLogHz = 1000.0
        let minLogMel = minLogHz / fSp
        let logStep = Foundation.log(6.4) / 27.0
        func hzToMel(_ f: Double) -> Double {
            f >= minLogHz ? minLogMel + Foundation.log(f / minLogHz) / logStep : f / fSp
        }

        let frequencyCount = nFFT / 2 + 1
        let allFrequencies = linspace(Double(0), Double(sampleRate / 2), count: frequencyCount, dtype: .float32)
        let melPoints = linspace(
            hzToMel(0), hzToMel(Double(sampleRate) / 2), count: melBins + 2, dtype: .float32)
        let linear = 0.0 + Float(fSp) * melPoints
        let logarithmic = Float(minLogHz) * exp(Float(logStep) * (melPoints - Float(minLogMel)))
        let points = which(melPoints .>= Float(minLogMel), logarithmic, linear)

        let differences = points[1...] - points[..<(melBins + 1)]
        let slopes = points.expandedDimensions(axis: 0) - allFrequencies.expandedDimensions(axis: 1)
        let down = (-slopes[0..., ..<melBins]) / differences[..<melBins]
        let up = slopes[0..., 2...] / differences[1...]
        var bank = maximum(zeros(like: down), minimum(down, up))
        let norm = 2.0 / (points[2 ..< (melBins + 2)] - points[..<melBins])
        bank = bank * norm.expandedDimensions(axis: 0)
        return bank.movedAxis(source: 0, destination: 1)
    }
}
