//
//  AudioWindows.swift
//  MLXTranscriber
//
//  Created by David Sherlock on 2026.
//

/// Cuts a long recording into windows a speech model can take whole.
///
/// Each cut falls at the quietest stretch in the last few seconds before the
/// window limit, so a word is rarely split in two; a recording no longer than
/// the limit is one window.
enum AudioWindows {

    /// Sample ranges covering `count` samples, each at most `maxSeconds` long.
    ///
    /// - Parameters:
    ///   - samples: Mono samples.
    ///   - sampleRate: Samples per second.
    ///   - maxSeconds: The longest window.
    ///   - searchSeconds: How far back from the limit to look for a quiet cut.
    static func cut(
        _ samples: [Float],
        sampleRate: Int,
        maxSeconds: Double = 30,
        searchSeconds: Double = 8
    ) -> [Range<Int>] {
        let count = samples.count
        let limit = max(1, Int(maxSeconds * Double(sampleRate)))
        guard count > limit else { return count == 0 ? [] : [0..<count] }

        let frame = max(1, sampleRate / 50)  // 20 ms energy frames
        let search = min(limit - frame, Int(searchSeconds * Double(sampleRate)))
        var ranges: [Range<Int>] = []
        var start = 0
        while count - start > limit {
            let hardEnd = start + limit
            var bestCut = hardEnd
            var bestEnergy = Float.greatestFiniteMagnitude
            var frameStart = hardEnd - search
            while frameStart + frame <= hardEnd {
                var energy: Float = 0
                for i in frameStart..<(frameStart + frame) { energy += samples[i] * samples[i] }
                if energy < bestEnergy {
                    bestEnergy = energy
                    bestCut = frameStart + frame / 2
                }
                frameStart += frame
            }
            ranges.append(start..<bestCut)
            start = bestCut
        }
        ranges.append(start..<count)
        return ranges
    }
}
