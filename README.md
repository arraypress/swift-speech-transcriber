# Swift Speech Transcriber

Transcribe audio and video to timestamped text entirely on-device. No network access, no third-party dependencies, no API keys, no per-minute cost — pure Apple `SpeechAnalyzer`.

Built on Apple's `SpeechAnalyzer` / `SpeechTranscriber` (macOS 26 / iOS 26). Accepts a local audio file, a remote audio URL, or a local/remote video URL, and returns a structured transcript with sentence-level timestamps and SRT/VTT/JSON export.

## Features

- 🎯 **Simple API** — transcribe with a single async call
- 🎙️ **On-device** — Apple `SpeechAnalyzer`, completely free, no data leaves the machine
- 🧠 **Two engines, one API** — Apple `SpeechAnalyzer` (fastest, zero-dependency) **or** Whisper via WhisperKit (accuracy + 100 languages); both return the same `Transcript`
- 🔗 **Audio or video** — local files or remote URLs; video audio tracks are extracted automatically
- 🔴 **Live streaming (both engines)** — Apple `audioInput` + mic, or Whisper live mic (VAD-gated); interim + final captions
- 🗣️ **Speaker diarization** — optional `Diarizer` product (NVIDIA Nemotron 3 Diarization, or pyannote) labels who spoke when
- 🌐 **Translate** — Whisper can transcribe-and-translate any language to English in one pass
- 🔤 **Custom vocabulary** — bias recognition toward names, jargon, and commands the model would otherwise mis-hear (Apple + Whisper); a real help for proper nouns and strong accents
- ⏱️ **Timestamped segments** — sentence-level (or word-level) timing for every line
- 💬 **Subtitle export** — SubRip (`.srt`) and WebVTT (`.vtt`) out of the box
- 📦 **JSON export** — `snake_case` JSON, great for LLM input or storage
- 🌍 **Locale management** — discover supported/installed languages and pre-download models
- 🎤 **Microphone helper** — built-in `MicrophoneCapture` for live transcription
- 📊 **Progress reporting** — real-time callbacks for UI integration
- 🔒 **Sandbox-friendly** — temp files only, no security-scoped grants required
- 🍎 **Cross-platform** — macOS 26+, iOS 26+
- 🔒 **Zero dependencies (Apple engine)** — the `SpeechTranscriber` product uses only Speech + AVFoundation; WhisperKit is an opt-in second product

## Requirements

- macOS 26.0+ / iOS 26.0+
- Swift 6.2+
- Xcode 26.0+

## Installation

### Swift Package Manager

Add the following to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/arraypress/swift-speech-transcriber.git", from: "1.0.0")
]
```

The package vends **five library products** — depend on whichever you need:

- **`SpeechTranscriber`** — the Apple `SpeechAnalyzer` engine. **Zero dependencies.**
- **`WhisperTranscriber`** — the Whisper engine (pulls in WhisperKit). Returns the same `Transcript` type.
- **`Diarizer`** — speaker diarization (pulls in FluidAudio and SpeakerKit). Labels an existing `Transcript` with who spoke.
- **`ParakeetTranscriber`** — NVIDIA Parakeet on the Neural Engine (pulls in FluidAudio). Fast.
- **`MLXTranscriber`** — the newest open models on the GPU (pulls in mlx-audio-swift): **Cohere Transcribe 2.0** (and its Nano), **Qwen3-ASR 1.7B** and **IBM Granite Speech 5.0**, all Apache-2.0 and ahead of Whisper large-v3 on the 2026 Open ASR leaderboard. Same `Transcript` type.

## Usage

### Basic Transcription

```swift
import SpeechTranscriber

// A local audio file
let transcript = try await SpeechTranscriber.transcribe(audioURL: fileURL)

// Plain text dump (great for LLM input)
print(transcript.plainText)

// Timestamped, one segment per line
for segment in transcript.segments {
    print("[\(segment.formattedStart)] \(segment.text)")
}
```

### Whisper Engine (optional)

Same call shape, same `Transcript` out — swap the engine when you want Whisper's
accuracy and 100-language coverage. Models download from Hugging Face on first
use and are cached. Use this as the "engine" toggle in your app's settings.

```swift
import WhisperTranscriber

let transcript = try await WhisperTranscriber.transcribe(
    audioURL: url,
    model: .largeV3Turbo,   // .auto picks per device; .tiny … .largeV3
    language: nil           // nil = auto-detect (since 2.1.1), or "en", "de", …
)

print(transcript.plainText)
let srt = transcript.srt    // same export helpers as the Apple engine
```

`transcript.localeIdentifier` is the language Whisper detected. Before 2.1.1 a `nil` language did not detect: WhisperKit's defaults (prefill on, detection off) forced English, so Thai or Russian came back as an English "translation".

Any other model in the repo can be named directly — distilled builds, other
quantizations, community fine-tunes:

```swift
model: .custom("distil-large-v3")
```

Worth knowing if you transcribe strong regional accents: the smaller models
degrade sharply on them, and the fix is sometimes a specific fine-tune rather
than simply a bigger model. The name is a glob matched against the repo, and an
unmatched one fails at load rather than quietly falling back — so a typo shows
up instead of costing you accuracy.

A typical settings-driven dispatch:

```swift
enum Engine { case apple, whisper }

func transcribe(_ url: URL, using engine: Engine) async throws -> Transcript {
    switch engine {
    case .apple:   return try await SpeechTranscriber.transcribe(audioURL: url)
    case .whisper: return try await WhisperTranscriber.transcribe(audioURL: url, model: .largeV3Turbo)
    }
}
```

### MLX Engine: Cohere Transcribe 2.0, Qwen3-ASR, Granite (optional)

```swift
import MLXTranscriber

let transcript = try await MLXTranscriber.transcribe(audioURL: url)  // Cohere Transcribe 2.0 (8-bit)
let quick = try await MLXTranscriber.transcribe(audioURL: url, model: .cohereNano, language: "en")
let words = try await MLXTranscriber.transcribe(audioURL: url, segmentation: .word)  // a segment per word
let tidy = try await MLXTranscriber.transcribe(audioURL: url, mode: .clean)         // no "uh", no repeats
try await MLXTranscriber.preload(.cohere)          // load now; later calls skip it
let take = try await MLXTranscriber.transcribe(samples: pcm, sampleRate: 48_000, language: "en")
try await MLXTranscriber.install(.granite)        // fetch ahead of time
MLXTranscriber.isInstalled(.cohere)              // weights on disk?
```

Cohere Transcribe 2.0 (`.cohere`, 2.15B, the default; `.cohereNano`, 0.45B) runs on this
package's own Swift port of mlx-audio's `cohere_asr_v2` (see `THIRD_PARTY_NOTICES.md`); its
greedy tokens match the Python reference. It takes 14 languages (`ar de el en es fr it ja
ko nl pl pt vi zh`); `nil` or `"auto"` lets it choose (pass the language for clips under about
4 s). `mode:` picks a verbatim (default) or clean transcript. Its weights live in the shared Hugging
Face cache, so a copy Python's mlx-audio already fetched is reused.

Cohere times every word with its own two alignment heads (CTC at 80 ms, refined by a word-boundary
head to 10 ms), from the same encoder pass: `.word` gives a segment per word, and `.sentence` (the
default) a segment per sentence, timed by its words. Chinese and Japanese are timed token by token.

Long recordings are cut into windows at the quietest moment near each limit — 35 seconds for
Cohere, 30 for the others. For Qwen3 and Granite each window becomes a timed segment. The executable needs MLX's Metal library: ship
the `mlx-swift_Cmlx.bundle` SwiftPM builds beside it.

### Whisper: Preload

Loading turbo takes several seconds; transcribing a short clip, well under one. Start the load
early — as recording starts, say — and the wait disappears behind the speech:

```swift
let loading = Task { try await WhisperTranscriber.preload(model: .largeV3Turbo) }
// … record …
try await loading.value
let transcript = try await WhisperTranscriber.transcribe(audioURL: take, model: .largeV3Turbo)
```

### Whisper: Live Microphone

Real-time captions from the mic, Whisper-powered (VAD-gated). Same
`LiveTranscriptionEvent` shape as the Apple engine's live API.

```swift
for try await event in WhisperTranscriber.transcribeLive(model: .small) {
    if event.isFinal { transcript += event.text + " " }
    else { liveCaption = event.text }   // updates as you speak
}
```

### Whisper: Translate to English

```swift
// Any language in → English transcript out, in one pass
let english = try await WhisperTranscriber.transcribe(audioURL: url, translate: true)
```

### Speaker Diarization

Label an existing transcript (from **either** engine) with who spoke when.

```swift
import Diarizer

let transcript = try await SpeechTranscriber.transcribe(audioURL: url)
let diarized   = try await Diarizer.diarize(transcript, audioURL: url)

print(diarized.speakerCount)   // e.g. 2
print(diarized.plainText)      // "Speaker 1: …\nSpeaker 2: …"

// Or just the raw turns ("who spoke when")
let turns = try await Diarizer.diarize(audioURL: url)

// Several files as one recording: a speaker has one number in all of them,
// and a recording of one voice alone finds that voice among them.
let shared = try await Diarizer.diarize(audioURLs: [a, b], reference: myVoice)
shared.files[1].filter { $0.speaker == shared.me }

// The engine and its settings
let options = DiarizerOptions(engine: .nemotron, profile: .offline, threshold: 0.5, minimumTurn: 0.2, joinsPauses: 0.3)
let quiet   = try await Diarizer.diarize(audioURL: url, options: DiarizerOptions(engine: .pyannote))
```

**Nemotron 3 Diarization** (NVIDIA, 190 MB, downloaded on first use) is the default: up to eight speakers, with overlapping speech.
**pyannote** (about 10 MB) has no limit of eight and hears more of the quiet speech in a meeting recorded from across the room.
Measured on recordings with known answers, as the share of speech wrongly labelled, missed or invented (diarization error rate, no
tolerance at the edges, overlap counted):

| Recordings | Nemotron | pyannote |
|---|---|---|
| VoxConverse: 12 clips of debates, interviews and podcasts, 1 to 8 speakers | **5.6%** | 14.0% |
| VoxConverse: 4 whole recordings, 67 minutes, 2 to 10 speakers | **5.6%** | 13.3% |
| AMI: 4 clips of meetings, one distant microphone | 24.5% | **21.9%** |

`profile` is how much Nemotron hears at a time (`offline` is the most accurate; the `small` ones are 95 MB and keep off the GPU), and
`threshold` how sure it must be that someone is speaking.

### From a Remote URL

```swift
// Remote audio — downloaded to a temp file, transcribed, cleaned up
let podcast = try await SpeechTranscriber.transcribe(
    audioURL: URL(string: "https://example.com/episode.mp3")!
)

// A video's audio track — extracted, then transcribed
let clip = try await SpeechTranscriber.transcribe(videoURL: videoURL)
```

### Check Availability

```swift
guard SpeechTranscriber.isAvailable else {
    // Present a fallback — this device/OS can't run the on-device engine
    return
}
```

### Custom Options

```swift
let options = TranscriptionOptions(
    locale: Locale(identifier: "de-DE"),  // any installed speech locale
    segmentation: .sentence,              // .sentence (default) or .word
    vocabulary: ["arraypress", "Kokoro"]  // bias toward these terms
)
let transcript = try await SpeechTranscriber.transcribe(audioURL: url, options: options)
```

### Custom Vocabulary

Give the recognizer a list of terms — names, brand names, jargon, commands — that
it would otherwise mis-hear. This is *contextual biasing* (making those terms more
likely), not a hard constraint, and it's especially helpful for proper nouns and
strong accents.

```swift
// Apple engine — via TranscriptionOptions
let options = TranscriptionOptions(vocabulary: ["arraypress", "Kokoro", "SwiftUI", "FODMAP"])
let transcript = try await SpeechTranscriber.transcribe(audioURL: url, options: options)

// Whisper engine — via the vocabulary parameter
let transcript = try await WhisperTranscriber.transcribe(
    audioURL: url,
    model: .largeV3Turbo,
    vocabulary: ["arraypress", "Kokoro", "SwiftUI", "FODMAP"]
)
```

Each engine maps it to its own mechanism: Apple's `SpeechAnalyzer` **contextual
strings**, and Whisper's **decoder prompt** (the terms are tokenized and seeded
into the prompt). Effectiveness varies by engine — Apple's contextual strings are
a firmer bias; Whisper's prompt is softer but also nudges spelling. (Parakeet does
not yet support custom vocabulary here.)

### Live Streaming

Feed captured audio (microphone, system audio, or a file read in chunks) and
receive interim (`isFinal == false`) and final captions as they're recognised:

```swift
let mic = try MicrophoneCapture()

for try await event in SpeechTranscriber.transcribe(audioInput: mic.stream()) {
    if event.isFinal {
        transcript += event.text + " "
    } else {
        liveCaption = event.text   // updates rapidly as you speak
    }
}
mic.stop()
```

Any source works — just yield `AudioInput` values into an `AsyncStream`:

```swift
let (stream, continuation) = AsyncStream<AudioInput>.makeStream()
// ...from your own AVAudioEngine tap, ScreenCaptureKit, or file reads...
continuation.yield(AudioInput(pcmBuffer))
continuation.finish()

for try await event in SpeechTranscriber.transcribe(audioInput: stream) { ... }
```

> Microphone access requires `NSMicrophoneUsageDescription` (and, on macOS, the
> audio-input entitlement). The OS prompts on first use.

### Locale Management

Discover supported and installed languages, and pre-download a model so the
first transcription doesn't pay the download cost:

```swift
let supported = await SpeechTranscriber.supportedLocales   // [Locale]
let installed = await SpeechTranscriber.installedLocales

if await SpeechTranscriber.isSupported(locale),
   await !SpeechTranscriber.isInstalled(locale) {
    try await SpeechTranscriber.prepare(locale: locale) { progress in
        print(progress.statusText)
    }
}
```

### Subtitle Export

```swift
let transcript = try await SpeechTranscriber.transcribe(videoURL: videoURL)

try transcript.srt.write(to: srtURL, atomically: true, encoding: .utf8)
try transcript.vtt.write(to: vttURL, atomically: true, encoding: .utf8)
```

### JSON Export

```swift
let transcript = try await SpeechTranscriber.transcribe(audioURL: url)

let json = try transcript.jsonString()       // pretty, snake_case
let data = try transcript.jsonData()          // for APIs / files
let compact = try transcript.jsonString(prettyPrinted: false)
```

### Progress Reporting

```swift
let transcript = try await SpeechTranscriber.transcribe(audioURL: url) { progress in
    print(progress.statusText)               // "Transcribing: 42%"
    progressBar.progress = progress.fraction // 0.0–1.0
}
```

### Error Handling

```swift
do {
    let transcript = try await SpeechTranscriber.transcribe(audioURL: url)
} catch TranscriptionError.unavailable {
    print("On-device transcription requires macOS 26 / iOS 26")
} catch TranscriptionError.noAudioTrack {
    print("That video has no audio")
} catch TranscriptionError.localeNotSupported(let id) {
    print("No speech model available for \(id)")
} catch {
    print("Error: \(error.localizedDescription)")
}
```

## How It Works

```
SpeechTranscriber.transcribe(audioURL:/videoURL:)
  ├─ Fetch       → download remote audio, or extract a video's audio track to .m4a
  ├─ Reserve     → reserve the locale and install its speech model on first use
  ├─ Analyze     → SpeechAnalyzer streams recognized text via AsyncSequence
  ├─ Segment     → NLTokenizer splits text; audioTimeRange gives per-segment timing
  └─ Transcript  → segments + plainText + SRT/VTT/JSON
```

All transcription happens on-device. The first run for a locale downloads Apple's
speech model; every run after that is fully offline. Temporary files are written
to the system temporary directory, so the library works inside the App Sandbox
without any security-scoped bookmarks.

## Models

| Property | Type | Description |
|----------|------|-------------|
| `segments` | `[TranscriptSegment]` | Timed segments in chronological order |
| `audioDuration` | `TimeInterval` | Total audio duration in seconds |
| `transcriptionTime` | `TimeInterval` | Wall-clock time spent transcribing |
| `plainText` | `String` | All segment text joined with spaces |
| `timestampedText` | `String` | `"[0:00] Hello everyone"`, one per line |
| `wordCount` | `Int` | Total words across all segments |
| `speedFactor` | `Double` | Transcription speed vs real time (e.g. 30×) |
| `srt` / `vtt` | `String` | SubRip / WebVTT subtitle documents |

## Use Cases

- **Podcasts** — turn an episode URL into a searchable, quotable transcript
- **Interviews** — private, on-device transcription for sensitive audio
- **Subtitles** — batch SRT/VTT for a back-catalogue of videos
- **Meeting recordings** — recorded calls into editable notes
- **Content repurposing** — pull quotes and chapters out of long-form audio

## Testing

```bash
swift test
```

Unit tests cover time formatting, segment and transcript models, SRT/VTT/JSON export, options, progress, error handling, and input validation. The integration test requires an `example.m4a` in the test resources directory and an available on-device engine — it skips gracefully when either is missing.

## License

MIT License — see LICENSE file for details.

## Author

Created by David Sherlock ([ArrayPress](https://github.com/arraypress)) in 2026.
