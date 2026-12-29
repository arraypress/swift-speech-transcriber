//
//  PyannoteEngine.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

import Foundation
import SpeakerKit

/// pyannote, through SpeakerKit.
enum PyannoteEngine {

    static func turns(in samples: [Float]) async throws -> [SpeakerTurn] {
        let speakerKit: SpeakerKit
        do {
            speakerKit = try await SpeakerKit()
        } catch {
            throw DiarizationError.modelLoadFailed(error.localizedDescription)
        }

        let result: DiarizationResult
        do {
            result = try await speakerKit.diarize(audioArray: samples)
        } catch {
            throw DiarizationError.diarizationFailed(error.localizedDescription)
        }

        return result.segments.map { segment in
            SpeakerTurn(
                speaker: segment.speaker.speakerId ?? -1,
                start: Double(segment.startTime),
                end: Double(segment.endTime)
            )
        }
    }
}
