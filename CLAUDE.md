# CLAUDE.md — swift-speech-transcriber

Speech-to-text for macOS/iOS: four engines behind one shared result type. macOS 26 / iOS 26. Tagged **v2.0.0** (Cohere Transcribe 2.0 port in MLXTranscriber).

Sibling libraries: `swift-tts` (the TTS side), `swift-llm` (LLMKit).

## Build & test
```bash
swift build
swift test
```

## The four products

All return the same `Transcript` (segments, SRT/VTT/JSON export, `plainText`/`timestampedText`/`wordCount`/`speedFactor`) and the same `LiveTranscriptionEvent` (volatile/final), so engines are swappable at the call site.

| Product | Engine | Runtime | Batch | Live | Role |
|---|---|---|---|---|---|
| `SpeechTranscriber` | Apple SpeechAnalyzer | ANE | ✅ | ✅ | **The default.** Zero deps, instant, locale discovery, `MicrophoneCapture` |
| `WhisperTranscriber` | WhisperKit | GPU | ✅ | ✅ | **Accuracy tier.** `WhisperModel` tiny…largeV3Turbo, plus `translate` |
| `ParakeetTranscriber` | FluidAudio (NVIDIA Parakeet) | ANE | ✅ | ✅ | Fast, but **accent-weak** — niche only (see below) |
| `Diarizer` | FluidAudio (Nemotron 3, default) or SpeakerKit (pyannote) | — | ✅ | — | `diarize(transcript, audioURL:)` → speaker labels. File-only |

Deps: `argmaxinc/argmax-oss-swift` 1.0.0, `FluidInference/FluidAudio` from 0.9.1 (resolves 0.15.2).

## ⚠️ Accent finding — don't make Parakeet the default

Tested on a **Scottish accent** (2026-06-10):

- **Parakeet — poor.** US-English/LibriSpeech-skewed training makes it fragile on strong regional accents. Fast but wrong.
- **Apple SpeechAnalyzer — good.** Close to Wispr Flow. This is why it's the default.
- **Whisper Large v3 Turbo — the accent tier.** Trained on 680k hours of diverse accented audio; the strongest local bet for non-US accents.

Keep Parakeet only for the "fast, neutral-accent English" niche — it's an isolated target and costs nothing to leave in. Levers that further close the accent gap: **custom vocabulary/dictionary** (biases recognition, big help on mis-hears) and, downstream, telling a cleanup LLM the speaker's accent.

## Gotchas

- **`TranscriptionProgress` name clash.** WhisperKit exports its own `TranscriptionProgress` that collides with ours. Keep `import WhisperKit` isolated to a single file and use the `EngineProgress` alias (already done — don't undo it by adding the import elsewhere).
- **Whisper live flicker (fixed 2026-06-10).** WhisperKit's `currentText` becomes the placeholder `"Waiting for speech..."` and resets every cycle, so captions appeared then cleared. Volatile captions now read `unconfirmedSegments` instead. Don't switch back to `currentText`.
- **Whisper first-run silent hang (fixed).** Model download is now split from load via `WhisperKit.download` + `onModelProgress`, so first run reports progress instead of appearing frozen.
- **Apple live** is responsive; only the first-run model warm-up is slow. That's expected, not a bug.
- **Parakeet live is compile-verified only** — never runtime-tested (needs a mic plus a model download). Treat it as unproven.

## Parakeet API notes (non-obvious)

- **Batch:** `AsrModels.downloadAndLoad(version:progressHandler:)` → `AsrManager().loadModels(_:)` → `manager.transcribe(url, decoderState: &TdtDecoderState(), language: Language?)` → `ASRResult`. Models `.englishV2` (~600 MB) / `.multilingualV3` (~25 EU languages, ~650 MB).
- **Live:** `transcribeLive(model: ParakeetStreamModel)` via `StreamingModelVariant.createManager()` → `StreamingEouAsrManager`. `ParakeetStreamModel` is `.englishLowLatency` (160 ms) / `.englishBalanced` (320 ms, default) / `.multilingual` (1120 ms). **These are separate, smaller streaming models — not the batch v2/v3 ones.**
- Streaming partials are **cumulative** (decoded from `accumulatedTokenIds`, cleared only on `finish`), so Parakeet has no Whisper-style disappearing-text problem.
- `loadModels()` has **no** download-progress callback — only a coarse 0→1.
- Batch segmentation uses canonical-text sentence splitting with **proportional** timestamps. The text is exact; token-accurate segmentation is still a TODO.

## Planned 5th engine — Qwen3-ASR (not built)

MLX-based multilingual ASR with code-switching, via `soniqo/speech-swift` (community quants: `aufklarer/Qwen3-ASR-0.6B-MLX-4bit` ~600 MB, `…1.7B-MLX-8bit` ~1.9 GB). Add later, same isolated-target pattern as Parakeet — justified when code-switching is actually needed, or when MLX is already in the build for something else. It's the heaviest option (MLX static-links ~107 MB), and the author's own note puts it behind Whisper large-v3-turbo for Russian/mixed-English.

Surfaced via a third-party VoiceInk PR, which is **GPLv3 — reimplement, never copy**.

## Cohere Transcribe 2.0 — our own port

`MLXASRModel.cohere` / `.cohereNano` do **not** go through mlx-audio-swift (it has only Cohere v1). They run on `Sources/MLXTranscriber/Cohere/`, a port of mlx-audio 0.6.10's Python `cohere_asr_v2` (MIT; see `THIRD_PARTY_NOTICES.md`). It mirrors the Python op for op — frontend (seeded dither, Slaney mel), encoder, decoder, 256-step KV cache, 35 s quiet-point windows — and greedy token ids matched the Python exactly on both checkpoints (2026-12-08). Keep it op-for-op when editing, or parity is lost. Weights come from the shared HF hub snapshot (no mlx-audio copy).

Word timestamps (`CohereAlignment.swift`, port of mlx-audio's `alignment.py`) run on every Cohere transcription: the CTC head (encoder layer 8) is Viterbi-aligned, then the word-boundary head refines each word to 10 ms; sentence segments are placed by their words, `.word` gives a segment per word (as Whisper's `Segmentation.word` — `Transcript` still has no word type). The transcript is re-encoded with swift-transformers' `Tokenizers` (Precompiled normaliser + BPE byte fallback), which matched Python `tokenizers` on the test clips; the CTC vocabulary built from it must have `head classes − 1` entries (a test checks). Case folding is Foundation's `.caseInsensitive` folding (equals Python `casefold` except Cherokee and a few archaic Cyrillic letters). Parity 2026-12-08 on FLEURS clips from CohereLabs' repo: 2B 4/4 clips identical tokens, 142/144 words within 1.5 ms; Nano 7/8 identical tokens (fr diverges at token 105/118 — a near-tie that is there with or without timing, likely the MLX version, Python 0.32.5 vs mlx-swift 0.33), 218/220 words within 1.5 ms. Window failures to align fall back to one segment for the window (`Window.alignmentError`). `CohereSession` keeps one checkpoint loaded and serialises runs; `MLXTranscriber.preload` and `transcribe(samples:)` are for dictation. `TranscriptMode` (`verbatim`/`clean`) is the model's only other prompt control; it takes no vocabulary/prompt, no translation, no streaming, and auto language detection returns no label. Audio decoding is AVFoundation, not ffmpeg, so compressed inputs (AAC) can decode to slightly different samples than Python's and occasionally change a word.

## Conventions
- One engine per target, each isolated so its dependency doesn't leak into the others.
- Commit only when asked; branch off `main` first if needed.
