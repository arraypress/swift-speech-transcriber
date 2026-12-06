import Testing
@testable import MLXTranscriber

struct AudioWindowsTests {

    @Test func shortAudioIsOneWindow() {
        let samples = [Float](repeating: 0.5, count: 16_000 * 10)
        #expect(AudioWindows.cut(samples, sampleRate: 16_000) == [0..<samples.count])
    }

    @Test func emptyAudioHasNoWindows() {
        #expect(AudioWindows.cut([], sampleRate: 16_000).isEmpty)
    }

    @Test func longAudioIsCutAtTheQuietestMoment() {
        // 70 s of loud audio with a quiet half-second at 26 s and at 53 s.
        let rate = 16_000
        var samples = [Float](repeating: 0.5, count: rate * 70)
        for i in (rate * 26)..<(rate * 26 + rate / 2) { samples[i] = 0 }
        for i in (rate * 53)..<(rate * 53 + rate / 2) { samples[i] = 0 }
        let windows = AudioWindows.cut(samples, sampleRate: rate)

        #expect(windows.count == 3)
        #expect(windows.first?.lowerBound == 0)
        #expect(windows.last?.upperBound == samples.count)
        for (a, b) in zip(windows, windows.dropFirst()) { #expect(a.upperBound == b.lowerBound) }
        for window in windows { #expect(window.count <= rate * 30) }
        // Each cut lands inside a silent stretch.
        #expect(samples[windows[0].upperBound] == 0)
        #expect(samples[windows[1].upperBound] == 0)
    }

    @Test func withNoQuietMomentNoWindowExceedsTheLimit() {
        let rate = 16_000
        let samples = [Float](repeating: 0.5, count: rate * 95)
        let windows = AudioWindows.cut(samples, sampleRate: rate)
        #expect(windows.allSatisfy { $0.count <= rate * 30 })
        #expect(windows.map(\.count).reduce(0, +) == samples.count)
    }
}
