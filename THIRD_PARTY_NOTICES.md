# Third-party notices

## Cohere Transcribe 2.0 port (`Sources/MLXTranscriber/Cohere/`)

The Swift code in `Sources/MLXTranscriber/Cohere/` is a port of the
`cohere_asr_v2` model and the Cohere audio frontend from
[mlx-audio](https://github.com/Blaizzy/mlx-audio) 0.6.10
(`mlx_audio/stt/models/cohere_asr_v2/`, including its `alignment.py` word timing,
`mlx_audio/stt/models/cohere_asr/audio.py`,
`mlx_audio/dsp.py`). The `cohere_asr_v2` module is Copyright © 2026 Neywa Labs
Inc.; mlx-audio as a whole is released under the MIT License below.

That Python module is itself adapted from the Cohere ASR v2 implementation in
[Hugging Face Transformers](https://github.com/huggingface/transformers/tree/main/src/transformers/models/cohere_asr_v2),
licensed under the Apache License, Version 2.0
(<https://www.apache.org/licenses/LICENSE-2.0>).

The model weights (`mlx-community/cohere-transcribe-2.0-8bit`,
`mlx-community/cohere-transcribe-2.0-nano-8bit`, converted from
`CohereLabs/cohere-transcribe-2.0` and `-nano`) are not included in this
package; they are downloaded from Hugging Face at run time and are licensed by
Cohere under the Apache License, Version 2.0.

### mlx-audio — MIT License

```
MIT License

Copyright (c) 2024 Prince Canuma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Speaker diarization (`Sources/Diarizer/`)

Nemotron 3 Diarization is NVIDIA's, under the OpenMDW License 1.1. Its Core ML build
([FluidInference/nemotron-3-diarization-coreml](https://huggingface.co/FluidInference/nemotron-3-diarization-coreml),
the same licence) is not included in this package; it is downloaded from Hugging Face at run time and run by
[FluidAudio](https://github.com/FluidInference/FluidAudio) (Apache License, Version 2.0). pyannote runs through
[SpeakerKit](https://github.com/argmaxinc/argmax-oss-swift) (MIT).
