//
//  DiarizerTime.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// Minimal time formatting (the equivalent helper in SpeechTranscriber is internal).
enum DiarizerTime {
    static func clock(_ seconds: Double) -> String {
        let total = Int(max(0, seconds))
        let h = total / 3600
        let m = (total % 3600) / 60
        let s = total % 60
        return h > 0
            ? String(format: "%d:%02d:%02d", h, m, s)
            : String(format: "%d:%02d", m, s)
    }
}
