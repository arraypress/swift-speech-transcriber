//
//  ActivityTurnsTests.swift
//  SpeechTranscriber
//
//  Created by David Sherlock on 2026.
//

import FluidAudio
import Foundation
import Testing
@testable import Diarizer

@Suite struct ActivityTurnsTests {

    /// Two speakers' likelihoods, a character each a tenth of a second: `#` sure, `+` half sure, `.` silent.
    private func activity(_ first: String, _ second: String) -> [Float] {
        let level: [Character: Float] = ["#": 0.9, "+": 0.4, ".": 0.05]
        return zip(first, second).flatMap { [level[$0]!, level[$1]!] }
    }

    private func turns(_ first: String, _ second: String, _ options: DiarizerOptions) -> [SpeakerTurn] {
        ActivityTurns.turns(activity(first, second), speakers: 2, frameSeconds: 0.1, options: options)
            .map { SpeakerTurn(speaker: $0.speaker, start: ($0.start * 10).rounded() / 10, end: ($0.end * 10).rounded() / 10) }
    }

    @Test func turnsMayOverlapAndComeInTimeOrder() {
        #expect(turns("..######..", "#####.....", DiarizerOptions())
            == [SpeakerTurn(speaker: 1, start: 0, end: 0.5), SpeakerTurn(speaker: 0, start: 0.2, end: 0.8)])
    }

    @Test func shortPausesAreJoinedAndLongOnesAreNot() {
        #expect(turns("###...###....###", "................", DiarizerOptions(joinsPauses: 0.3))
            == [SpeakerTurn(speaker: 0, start: 0, end: 0.9), SpeakerTurn(speaker: 0, start: 1.3, end: 1.6)])
        #expect(turns("###.###", ".......", DiarizerOptions(joinsPauses: 0)).count == 2)
    }

    @Test func blipsAreDroppedAndTheThresholdCounts() {
        #expect(turns("#.....", "......", DiarizerOptions(minimumTurn: 0.2)).isEmpty)
        #expect(turns("++++", "....", DiarizerOptions()).isEmpty)
        #expect(turns("++++", "....", DiarizerOptions(threshold: 0.3)) == [SpeakerTurn(speaker: 0, start: 0, end: 0.4)])
        #expect(ActivityTurns.turns([], speakers: 8, frameSeconds: 0.01, options: DiarizerOptions()).isEmpty)
    }

    @Test func optionsAreChecked() {
        for bad in [DiarizerOptions(threshold: 0), DiarizerOptions(threshold: 1), DiarizerOptions(minimumTurn: -1), DiarizerOptions(joinsPauses: -1)] {
            #expect(throws: DiarizationError.self) { try bad.validate() }
        }
    }

    @Test func everyProfileIsAModel() throws {
        let names = try NemotronProfile.allCases.map { try NemotronEngine.config($0).modelFileName }
        #expect(Set(names).count == NemotronProfile.allCases.count)
    }

    /// Measured, where a clip and its true turns are: DIARIZER_CLIPS=<folder of name.wav + name.json, [[speaker, start, end]…]>.
    /// Writes each engine's turns as name.<engine>.json for scoring.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["DIARIZER_CLIPS"] != nil))
    func clipsAreDiarized() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["DIARIZER_CLIPS"]!)
        let clips = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil).filter { $0.pathExtension == "wav" }
        for engine in DiarizationEngine.allCases {
            for clip in clips {
                let turns = try await Diarizer.diarize(audioURL: clip, options: DiarizerOptions(engine: engine))
                #expect(!turns.isEmpty)
                try JSONSerialization.data(withJSONObject: ["took": 0, "turns": turns.map { [Double($0.speaker), $0.start, $0.end] }] as [String: Any])
                    .write(to: folder.appendingPathComponent("out/\(clip.deletingPathExtension().lastPathComponent).\(engine.rawValue).json"))
            }
        }
    }

    /// Measured: a voice from one file found in two others. DIARIZER_ME=<folder with me.wav, part0.wav, part1.wav>.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["DIARIZER_ME"] != nil))
    func aKnownVoiceIsFoundAcrossFiles() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["DIARIZER_ME"]!)
        for engine in DiarizationEngine.allCases {
            let shared = try await Diarizer.diarize(audioURLs: ["part0.wav", "part1.wav"].map(folder.appendingPathComponent),
                                                    reference: folder.appendingPathComponent("me.wav"), options: DiarizerOptions(engine: engine))
            #expect(shared.me == 0)
            for (index, turns) in shared.files.enumerated() {
                let mine = turns.filter { $0.speaker == shared.me }.map { [$0.start, $0.end] }
                try JSONSerialization.data(withJSONObject: mine).write(to: folder.appendingPathComponent("\(engine.rawValue).\(index).json"))
            }
            print("ME \(engine.rawValue): \(shared.speakerCount) speakers, share \(shared.meShare ?? 0)")
        }
    }
}
