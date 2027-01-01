# Optional chunk batching: latency, memory, and quality (2027-01-01)

Implementation: `feat/chunk-batch` on top of v0.4.4 (`41878a1`). The new path
is opt-in through `chunk_batch_size` / `--chunk-batch-size`; batch size 1 keeps
the serial loop. The Chinese 10-minute runs were collected on `c8cd3ea`, the
Japanese 10-minute runs on clean `c2eb6d6`, and the full-audio follow-up on
clean `5248cd9`. Commits after those measurements add validation, tests, and
documentation, not a different decode path. The Chinese harness initially
stamped a parent-project commit because it read Git from the parent directory;
those runs executed from upstream `c8cd3ea`. The attribution here uses the
measured checkout, and the harness was fixed to read the upstream repository
before the later runs.

## Environment

| Item | Value |
|---|---|
| Machine | Apple M4, 10 cores, 16 GiB unified memory |
| OS | macOS 27.3.1 |
| Python | 3.11.15 |
| MLX | 0.33.0 |
| ASR model | `mlx-community/Qwen3-ASR-1.7B-8bit` (Chinese sample), `ph0ryn/Qwen3-ASR-1.7B-JA-MLX-8bit` (Japanese sample) |
| Aligner | `Qwen/Qwen3-ForcedAligner-0.6B` |
| Chinese sample | 10-minute excerpt of the public Chinese recording used in the full-audio follow-up, 32 chunks |
| Japanese sample | 10-minute Japanese dialogue clip, 31 chunks; not redistributable |

No server, streaming, or draft-model path is measured.

## Method

- For the 10-minute benchmark, load the model, tokenizer, and (for the SRT
  lane) aligner once before timing. Reuse the same loaded objects for every arm.
- Run one untimed warm-up for each arm before the timed passes; garbage
  collection and MLX cache clearing follow each warm-up. Then run three timed
  passes in the order `1,2,4,8`, `8,4,2,1`, `1,2,4,8`, with one call per arm
  per pass. Calls inside a pass are sequential; reports use the per-arm median.
- Time the complete `transcribe()` call: chunking, mel frontend, encoder,
  batched decode, result assembly, and forced alignment in the SRT lane. Model,
  tokenizer, and aligner loading are excluded. Before each timed call, run
  garbage collection and `mx.clear_cache()`, then call `mx.reset_peak_memory()`
  immediately before starting the timer. Read `mx.get_peak_memory()`
  immediately after the call. Peak includes already-loaded model weights but
  not their load-time spike.
- Compare per-chunk text after NFKC normalization and removal of punctuation,
  separator, and control characters. Also compare each chunk's `start`, `end`,
  `chunk_index`, `language`, and `finish_reason`. The comparison does not
  include `generated_tokens`, so report its totals separately.
- The committed artifact is
  `docs/benchmarks/2027-01-01-chunk-batching.json`. It contains per-call
  timings, memory, token totals, comparison counts, and segment/cue deltas.
  Raw harness output is not committed because it also contains full transcript
  text and the Japanese source is not redistributable; the timing loop below is
  the exact method used.
- The real-model serial-versus-batch comparisons in this note are the
  batch-specific parity evidence for this path. The separate full release gate
  passed at `ce75cf2`; its reference-parity test exercises the default serial
  `generate()` path and does not set `chunk_batch_size` above 1. The gate adds
  official serial parity and quality evidence but does not replace these
  comparisons.

## Results

### Chinese ASR only

`return_timestamps=False`; 32 chunks; 1,984 generated tokens for every arm.
Each arm produced byte-identical text across its three timed runs.

| Batch | Median | Speedup | Peak MLX memory (MiB) |
|---:|---:|---:|---:|
| 1 | 52.19 s | 1.000x | 2,857 |
| 2 | 33.91 s | 1.539x | 3,132 |
| 4 | 23.81 s | 2.192x | 3,321 |
| 8 | 19.13 s | 2.728x | 3,573 |

For batch 2, 4, and 8: 0 raw chunk differences, 0 normalized chunk differences,
and 0 diffs in the compared chunk fields against batch 1.

### Chinese with forced alignment

`return_timestamps=True`; 32 chunks; 2,797 aligned segments for every arm.
Each arm produced byte-identical text across its three timed runs.

| Batch | Median | Speedup | Peak MLX memory (MiB) |
|---:|---:|---:|---:|
| 1 | 61.30 s | 1.000x | 4,658 |
| 2 | 42.40 s | 1.446x | 4,896 |
| 4 | 32.55 s | 1.883x | 5,084 |
| 8 | 29.99 s | 2.044x | 5,335 |

For batch 2, 4, and 8 against batch 1: 0 raw and 0 normalized chunk differences,
and 0 differences in the compared chunk fields. Segment count matched at 2,797,
with 0 differences in normalized segment text and maximum absolute start and end
deltas of 0.000 s.

### Japanese ASR only

`return_timestamps=False`; 31 chunks; no empty chunks in any arm. Each arm
produced a stable text hash across its three timed runs.

| Batch | Median | Speedup | Peak MLX memory (MiB) | Generated tokens | Raw diffs | Normalized diffs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 53.67 s | 1.000x | 2,878 | 2,098 | - | - |
| 2 | 37.78 s | 1.420x | 3,166 | 2,094 | 2/31 | 2/31 |
| 4 | 27.15 s | 1.977x | 3,321 | 2,095 | 3/31 | 3/31 |
| 8 | 21.24 s | 2.526x | 3,508 | 2,094 | 2/31 | 2/31 |

The batch-4 differences are at zero-based chunk indices 8, 9, and 29; batch 2
and 8 differ at 8 and 9. They are localized wording changes within those
chunks, not missing chunks or empty output, but they fail the strict per-chunk
equality gate. Chunk fields (`start`, `end`, `chunk_index`, `language`,
`finish_reason`) matched serial. Generated token totals differ, and those totals
are not part of the field comparison above; the complete outputs are not
identical.

## Chinese full-audio follow-up

After the 10-minute benchmark, one CLI pass per arm was run over the full public
Chinese recording (8,997.055 s, 477 chunks), including model and aligner
loading. The runs used the SRT output format, the same 1.7B 8-bit model, and
`/usr/bin/time -l`; timings are not a three-pass median.

| Batch | CLI wall | Reported `transcribe` | RTF | Process peak footprint | Maximum RSS |
|---:|---:|---:|---:|---:|---:|
| 1 | 794.48 s | 794.12 s | 0.0883 | 8,731,498,784 B (8.13 GiB) | 4,759,339,008 B (4.43 GiB) |
| 4 | 467.85 s | 467.54 s | 0.0520 | 9,777,286,840 B (9.11 GiB) | 3,193,618,432 B (2.97 GiB) |

Batch 4 reduced CLI wall time by 326.63 s (1.698x). The process peak footprint
and maximum RSS metrics cover the whole CLI process and are not the MLX-reported
peak used above.

The same-code batch-1 and batch-4 SRT outputs both had 2,069 cues and 34,538
text characters. Exactly one cue changed by one character; normalized text was
not equal. All cue starts and ends matched (maximum absolute delta 0.000 s),
including a last end of 8,988.494 s in both. The phrase-merged export likewise
had 1,321 cues per arm with the same single-character difference and zero
timestamp delta. The raw SRTs were not byte-identical. A pre-existing production
SRT was not used as the strict baseline because it differed from the same-code
batch-1 run on this setup.

## Interpretation and limits

- Within the tested Chinese 1.7B 8-bit lane, batch 4 matched the 10-minute
  sample's raw and normalized chunk text, compared chunk fields, and normalized
  segment text and start/end boundaries; it also cleared the speed checks.
  Batch 4 is the recommended starting value for this tested lane only. Batch 8
  is faster there but uses more memory and was not selected as the default.
- The full-audio Chinese follow-up at batch 4 was 1.698x faster, but one
  character in one cue differed. Timestamps and cue counts matched; the output
  was not byte-identical. Matching a 10-minute excerpt therefore does not
  guarantee whole-file equality, and the full recording is part of the tested
  scope and its limitation.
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
- Results cover one 10-minute sample per language plus one full Chinese
  recording, one 1.7B 8-bit model per language, and one Apple Silicon machine.
  They do not establish equivalence across models, quantizations, audio
  domains, or MLX versions.
- This change does not batch streaming, microphone input, draft-model
  speculative decoding, the HTTP server, alignment, or diarization. Only chunks
  inside each offline file are batched; files in `transcribe_batch()` remain
  sequential.

## Release gate

The full release gate passed at `ce75cf2` in a clean checkout of this branch:
ruff, mypy, full pytest, the dedicated official reference-parity test, and the
LibriSpeech quality lane all passed (total 9m24s).

- Full pytest: 768 passed, 1 skipped. The reference-parity test also ran in this
  full-suite run because `RUN_REFERENCE_PARITY=1` was exported for the whole
  command. With `torch` installed, the encoder reference test ran instead of
  skipping. The only skip was the opt-in live diarization integration test.
- Dedicated reference parity: 1 passed. It compared `Qwen/Qwen3-ASR-0.6B` fp16
  output from the official PyTorch `qwen_asr` implementation with MLX
  `generate()` on the same inputs and `max_new_tokens=64`.
- LibriSpeech `test-clean`, 20 samples across 20 speakers: WER 0.0204 (2.04%),
  CER 0.0041 (0.41%), mean latency 0.57 s, and RTF 0.054. Both thresholds
  passed.

The gate exercises the default serial path. It does not set `chunk_batch_size`
above 1, so it cannot replace the batch-specific comparisons above. Result
details and installed reference dependency versions are in
`docs/benchmarks/2027-01-01-chunk-batching-release-gate.json`.

## Reproduce with your own audio

The timing loop below matches the 10-minute method: explicit one-time loading,
one untimed warm-up per arm, then three alternating timed passes. Set
`return_timestamps=False` and use `aligner = None` for the ASR-only lane.

```python
import gc
import statistics
import time

import mlx.core as mx

from mlx_qwen3_asr import ForcedAligner, load_audio, load_model, transcribe

return_timestamps = True
audio = load_audio("path/to/audio.wav")
model, _ = load_model("mlx-community/Qwen3-ASR-1.7B-8bit", dtype=mx.float16)
aligner = (
    ForcedAligner("Qwen/Qwen3-ForcedAligner-0.6B", dtype=mx.float16)
    if return_timestamps
    else None
)
batches = (1, 2, 4, 8)


def run(batch_size):
    return transcribe(
        audio,
        model=model,
        language="Chinese",
        dtype=mx.float16,
        return_chunks=True,
        return_timestamps=return_timestamps,
        forced_aligner=aligner,
        chunk_batch_size=batch_size,
        verbose=False,
    )


for batch_size in batches:
    run(batch_size)
    gc.collect()
    mx.clear_cache()

times = {batch_size: [] for batch_size in batches}
peaks = {batch_size: [] for batch_size in batches}
outputs = {}
for pass_index in range(3):
    order = batches if pass_index % 2 == 0 else tuple(reversed(batches))
    for batch_size in order:
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        start = time.perf_counter()
        result = run(batch_size)
        times[batch_size].append(time.perf_counter() - start)
        peaks[batch_size].append(mx.get_peak_memory())
        outputs[batch_size] = (
            len(result.chunks or []),
            len(result.segments or []),
        )

for batch_size in batches:
    chunk_count, segment_count = outputs[batch_size]
    print(
        batch_size,
        f"{statistics.median(times[batch_size]):.2f}s",
        f"{statistics.median(peaks[batch_size]) / (1024 * 1024):.0f} MiB",
        chunk_count,
        segment_count,
    )
```

For the full-audio follow-up, use the installed CLI once per arm and time the
whole process, including loading. For example:

```bash
/usr/bin/time -l mlx-qwen3-asr AUDIO \
  --model mlx-community/Qwen3-ASR-1.7B-8bit \
  --language Chinese \
  --chunk-batch-size 1 \
  --output-format srt \
  --output-dir OUTPUT_DIR \
  --verbose
```

Repeat with `--chunk-batch-size 4` in a separate output directory. The reported
quality comparison used the resulting SRT files, not transcript text included in
this repository.
