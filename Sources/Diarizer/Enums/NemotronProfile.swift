//
//  NemotronProfile.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

/// How much Nemotron hears at a time: more is more accurate. Each profile is
/// a model of its own, 190 MB, or 95 MB for the `small` ones.
public enum NemotronProfile: String, CaseIterable, Sendable {

    /// 27 seconds at a time, on the GPU: the most accurate.
    case offline
    /// 10 seconds at a time.
    case fast128
    /// 2.6 seconds at a time.
    case fast32
    /// 0.7 seconds at a time, remembering more of what came before than ``fast``.
    case low
    /// 0.7 seconds at a time.
    case fast
    /// ``fast128`` in 8 bits, kept off the GPU.
    case small128 = "fast128-small"
    /// ``fast32`` in 8 bits, kept off the GPU.
    case small32 = "fast32-small"
}
