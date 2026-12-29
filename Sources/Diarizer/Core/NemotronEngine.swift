//
//  NemotronEngine.swift
//  Diarizer
//
//  Created by David Sherlock on 2026.
//

import FluidAudio
import Foundation

/// NVIDIA's Nemotron 3 Diarization, through FluidAudio's Core ML build of it.
enum NemotronEngine {

    static func turns(in samples: [Float], options: DiarizerOptions, progress: (@Sendable (Double) -> Void)?) async throws -> [SpeakerTurn] {
        guard !samples.isEmpty else { return [] }
        let config = try config(options.profile)
        let models: Nemotron3Models
        do {
            models = try await Nemotron3Models.loadFromHuggingFace(config: config, progressHandler: { progress?($0.fractionCompleted) })
        } catch {
            throw DiarizationError.modelLoadFailed(error.localizedDescription)
        }
        do {
            let (activity, frames) = try Nemotron3Diarizer(config: config, models: models).processComplete(samples)
            return ActivityTurns.turns(Array(activity.prefix(frames * config.numSpeakers)), speakers: config.numSpeakers,
                                       frameSeconds: Double(config.outputFrameSeconds), options: options)
        } catch {
            throw DiarizationError.diarizationFailed(error.localizedDescription)
        }
    }

    /// Where FluidAudio keeps it.
    static func isInstalled(_ profile: NemotronProfile) -> Bool {
        guard let config = try? config(profile) else { return false }
        let models = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("FluidAudio/Models/nemotron-3-diarization")
        return FileManager.default.fileExists(atPath: models.appendingPathComponent("\(config.hubSubdirectory)/\(config.modelFileName)/coremldata.bin").path)
    }

    static func config(_ profile: NemotronProfile) throws -> Nemotron3Config {
        let name = switch profile {
        case .small128: "c128-split-w8a8"
        case .small32: "fast32-split-w8a8"
        default: profile.rawValue
        }
        guard let config = Nemotron3Config.preset(named: name) else { throw DiarizationError.modelLoadFailed("FluidAudio has no \(name) profile") }
        return config
    }
}
