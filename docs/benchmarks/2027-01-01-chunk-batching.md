# Optional chunk batching: latency, memory, and quality (2027-01-01)

Implementation: `feat/chunk-batch` on top of v0.4.4 (`41878a1`), through
`c2eb6d6`. The new path is opt-in through `chunk_batch_size` /
`--chunk-batch-size`; batch size 1 keeps the serial loop.

## Environment

| Item | Value |
|---|---|
| Machine | Apple M4, 10 cores, 17 GB unified memory |
| OS | macOS 27.3.1 |
| Python | 3.11.15 |
| MLX | 0.33.0 |
| ASR model | `mlx-community/Qwen3-ASR-1.7B-8bit` (Chinese sample), `ph0ryn/Qwen3-ASR-1.7B-JA-MLX-8bit` (Japanese sample) |
| Aligner | `Qwen/Qwen3-ForcedAligner-0.6B` |
| Chinese sample | 10-minute public Chinese commentary clip, 32 chunks |
| Japanese sample | 10-minute Japanese dialogue clip, 31 chunks; not redistributable |

The Chinese timings were collected on `c8cd3ea`; the later `c2eb6d6` source
change only adds batch-entry validation and tests. Japanese timings were
collected on clean `c2eb6d6`. No server, streaming, or draft-model path is
measured.

## Method

- Load the model, tokenizer, and (for the SRT lane) aligner once, before timing.
  The same loaded objects are reused for every arm.
- For each arm, run one warm-up call, then three timed calls. Passes alternate
  between `1,2,4,8` and `8,4,2,1`; reports use the median. Calls inside one pass
  are sequential.
- Time the complete `transcribe()` call: chunking, mel frontend, encoder,
  batched decode, result assembly, and forced alignment in the SRT lane. Model,
  tokenizer, and aligner loading are excluded.
- `mx.reset_peak_memory()` runs before each timed call;
  `mx.get_peak_memory()` is read after it. Peak includes already-loaded model
  weights but not their load-time spike.
- Compare per-chunk text after NFKC normalization and removal of punctuation,
  separator, and control characters. Also compare each chunk's `start`, `end`,
  `chunk_index`, `language`, and `finish_reason`. The comparison does not
  include `generated_tokens`.
- The local benchmark harness and raw result JSON are not committed because
  they contain full transcript text and the Japanese source is not
  redistributable. The tables below are the sanitized aggregate evidence.

## Results

### Chinese ASR only

`return_timestamps=False`; 32 chunks; 1,984 generated tokens for every arm.
Each arm produced byte-identical text across its three timed runs.

| Batch | Median | Speedup | Peak MLX memory |
|---:|---:|---:|---:|
| 1 | 52.19 s | 1.000x | 2,857 MB |
| 2 | 33.91 s | 1.539x | 3,132 MB |
| 4 | 23.81 s | 2.192x | 3,321 MB |
| 8 | 19.13 s | 2.728x | 3,573 MB |

For batch 2, 4, and 8: 0 raw chunk differences, 0 normalized chunk differences,
and 0 diffs in the compared chunk fields against batch 1.

### Chinese with forced alignment

`return_timestamps=True`; 32 chunks; 2,797 aligned segments for every arm.
Each arm produced byte-identical text across its three timed runs.

| Batch | Median | Speedup | Peak MLX memory |
|---:|---:|---:|---:|
| 1 | 61.30 s | 1.000x | 4,658 MB |
| 2 | 42.40 s | 1.446x | 4,896 MB |
| 4 | 32.55 s | 1.883x | 5,084 MB |
| 8 | 29.99 s | 2.044x | 5,335 MB |

For batch 2, 4, and 8: 0 raw and 0 normalized chunk differences, segment count
2,797 -> 2,797, segment-text differences 0, and maximum segment-start delta
0.000 s.

### Japanese ASR only

`return_timestamps=False`; 31 chunks; no empty chunks in any arm. Each arm
produced a stable text hash across its three timed runs.

| Batch | Median | Speedup | Peak MLX memory | Generated tokens | Raw diffs | Normalized diffs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 53.67 s | 1.000x | 2,878 MB | 2,098 | - | - |
| 2 | 37.78 s | 1.420x | 3,166 MB | 2,094 | 2/31 | 2/31 |
| 4 | 27.15 s | 1.977x | 3,321 MB | 2,095 | 3/31 | 3/31 |
| 8 | 21.24 s | 2.526x | 3,508 MB | 2,094 | 2/31 | 2/31 |

The batch-4 differences are at chunks 8, 9, and 29. They are localized wording
changes within those chunks, not missing chunks or empty output, but they fail
the strict per-chunk equality gate. Chunk fields (`start`, `end`, `chunk_index`,
`language`, `finish_reason`) matched serial. Generated token totals differ, so
the outputs are not identical in metadata either.

## Interpretation and limits

- Batch 4 clears the planned quality and speed gates on the tested Chinese
  model and sample; 4 is the recommended starting value. Batch 8 is faster on
  this lane but uses more memory and was not selected as the default.
- The tested Japanese fine-tune does not clear the strict quality gate at any
  batch size above 1. Do not enable chunk batching for it on the basis of the
  Chinese result. Whether localized token changes are acceptable is a separate
  product decision.
- The original implementation padded shorter audio waveforms with silence.
  That increased the Japanese normalized differences to 9/13/18 chunks for
  batch 2/4/8 and was rejected. The final implementation computes mel frames
  from each real chunk, pads only the mel tensor for stacking, builds each
  prompt from its real audio-token count, and masks right-padded prompt
  positions during decode. The result is improved but still not exact on the
  Japanese sample.
- A separate equal-length probe (ten 20-second chunks, batch 2) matched serial
  exactly. Removing waveform padding and masking prompt padding reduced, but did
  not eliminate, the Japanese differences. We attribute the residual to batch
  floating-point reduction order changing borderline greedy choices; no single
  token-level cause was isolated. Batch output is therefore not byte-identical
  by contract.
- Results are from one 10-minute sample per language, one 8-bit model per
  language, and one Apple Silicon machine. They do not establish equivalence
  across models, quantizations, audio domains, or MLX versions.
- This change does not batch streaming, microphone input, draft-model
  speculative decoding, the HTTP server, alignment, or diarization. Only chunks
  inside each offline file are batched; files in `transcribe_batch()` remain
  sequential.

## Reproduce with your own audio

The loop below measures one call per batch after explicit loading. Repeat it
with warm-ups and alternating passes for median timings. Set
`return_timestamps=False` and omit the aligner for the ASR-only lane.

```python
import time

import mlx.core as mx

from mlx_qwen3_asr import ForcedAligner, load_audio, load_model, transcribe

audio = load_audio("path/to/audio.wav")
model, _ = load_model("mlx-community/Qwen3-ASR-1.7B-8bit", dtype=mx.float16)
aligner = ForcedAligner("Qwen/Qwen3-ForcedAligner-0.6B", dtype=mx.float16)

for batch_size in (1, 2, 4, 8):
    mx.reset_peak_memory()
    start = time.perf_counter()
    result = transcribe(
        audio,
        model=model,
        language="Chinese",
        dtype=mx.float16,
        return_chunks=True,
        return_timestamps=True,
        forced_aligner=aligner,
        chunk_batch_size=batch_size,
        verbose=False,
    )
    elapsed = time.perf_counter() - start
    print(
        batch_size,
        f"{elapsed:.2f}s",
        f"{mx.get_peak_memory() / (1024 * 1024):.0f}MB",
        len(result.chunks or []),
        len(result.segments or []),
    )
```
