//
//  SpeakerJoinTests.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//
//  One numbering for several files: where each sits in the joined sound, what
//  was found put back in its own time, and the voice in the reference named.
//  The arithmetic alone, with no model and no sound.
//

import XCTest
@testable import Diarizer

final class SpeakerJoinTests: XCTestCase {

    func turn(_ speaker: Int, _ start: Double, _ end: Double) -> SpeakerTurn {
        SpeakerTurn(speaker: speaker, start: start, end: end)
    }

    func testFilesSitOneAfterAnotherWithAGap() {
        XCTAssertEqual(SpeakerJoin.offsets(of: [10, 20, 5]), [0, 11, 32])
    }

    func testTurnsComeBackInTheirFilesOwnTimeCutAtTheEdges() {
        let found = [turn(7, 8, 12), turn(7, 12, 14), turn(-1, 12, 13), turn(3, 30, 40)]
        XCTAssertEqual(SpeakerJoin.turns(found, from: 11, length: 20), [turn(7, 0, 1), turn(7, 1, 3), turn(3, 19, 20)])
    }

    func testASpeakerHasOneNumberInEveryFileInOrderOfFirstSpeaking() {
        // The model calls them 5 and 2; the second file has them the other way round.
        let found = [turn(5, 0, 5), turn(2, 5, 10), turn(2, 11, 16), turn(5, 16, 21)]
        let shared = SpeakerJoin.shared(found, lengths: [10, 10], hasReference: false)
        XCTAssertEqual(shared.files, [[turn(0, 0, 5), turn(1, 5, 10)], [turn(1, 0, 5), turn(0, 5, 10)]])
        XCTAssertEqual(shared.speakerCount, 2)
        XCTAssertNil(shared.me)
        XCTAssertNil(shared.meShare)
    }

    func testTheReferencesVoiceIsNumberedFirstAndNotAFileOfItsOwn() {
        // A 10 s reference, mostly speaker 9; then one file where 4 speaks first.
        let found = [turn(9, 0, 9), turn(4, 9, 10), turn(4, 11, 15), turn(9, 15, 21)]
        let shared = SpeakerJoin.shared(found, lengths: [10, 10], hasReference: true)
        XCTAssertEqual(shared.files, [[turn(1, 0, 4), turn(0, 4, 10)]])
        XCTAssertEqual(shared.me, 0)
        XCTAssertEqual(try XCTUnwrap(shared.meShare), 0.9, accuracy: 1e-9)
    }

    func testAReferenceWithNoSpeechNamesNobody() {
        let shared = SpeakerJoin.shared([turn(1, 11, 15)], lengths: [10, 10], hasReference: true)
        XCTAssertNil(shared.me)
        XCTAssertEqual(shared.files, [[turn(0, 0, 4)]])
    }
}
