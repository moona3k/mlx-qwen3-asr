"""High-level transcription pipeline for Qwen3-ASR."""

from __future__ import annotations

import asyncio
import functools
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional, Union

import mlx.core as mx
import numpy as np

from .audio import SAMPLE_RATE, compute_features, load_audio_np
from .chunking import split_audio_into_chunks
from .config import DEFAULT_MODEL_ID
from .diarization import (
    DEFAULT_DIARIZATION_DEVICE,
    DiarizationConfig,
    build_speaker_segments_from_turns,
    diarize_chunk_items,
    diarize_word_segments,
    infer_speaker_turns,
    validate_diarization_config,
)
from .forced_aligner import ForcedAligner
from .generate import (
    FINISH_REASON_LENGTH,
    GenerationConfig,
    GenerationResult,
    coerce_generation_result,
    generate_batch_with_info,
    generate_speculative_with_info,
    generate_with_info,
    resolve_max_new_tokens,
)
from .load_models import _ModelHolder
from .model import Qwen3ASRModel
from .tokenizer import (
    Tokenizer,
    _TokenizerHolder,
    canonicalize_language,
    join_text_parts,
    known_language_names,
    language_is_known,
    parse_asr_output,
)

# Internal alias: the pipeline calls these names but uses the metadata-returning
# variants. Kept patchable so tests can monkey-patch `transcribe.generate` to
# return a list[int] (legacy contract); `coerce_generation_result` accepts both.
generate = generate_with_info
generate_batch = generate_batch_with_info
generate_speculative = generate_speculative_with_info
AudioInput = Union[str, Path, np.ndarray, mx.array, tuple[np.ndarray, int]]
ProgressCallback = Callable[[dict[str, Any]], None]


def _validate_chunk_batch_size(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("chunk_batch_size must be an integer >= 1")
    if value < 1:
        raise ValueError(f"chunk_batch_size must be >= 1, got {value}")


@dataclass(frozen=True)
class TranscriptionResult:
    """Result of audio transcription.

    Attributes:
        text: The transcribed text
        language: Detected or forced language
        segments: Optional list of segments with timestamps [{text, start, end}, ...]
        chunks: Optional list of chunk-level transcripts
            [{text, start, end, chunk_index, language}, ...]
        speaker_segments: Optional list of speaker-attributed spans
            [{speaker, start, end, text}, ...]
        finish_reason: Aggregate generation stop reason.
        truncated: Whether any chunk stopped by exhausting max_new_tokens.
    """
    text: str
    language: str
    segments: Optional[list[dict]] = None
    chunks: Optional[list[dict]] = None
    speaker_segments: Optional[list[dict]] = None
    finish_reason: Optional[str] = None
    truncated: bool = False


@dataclass(frozen=True)
class TranscribeOptions:
    """Shared transcribe runtime options used across sync/async/session entry points."""

    context: str = ""
    language: Optional[str] = None
    return_timestamps: bool = False
    diarize: bool = False
    diarization_num_speakers: Optional[int] = None
    diarization_min_speakers: int = 1
    diarization_max_speakers: int = 8
    diarization_device: str = DEFAULT_DIARIZATION_DEVICE
    return_chunks: bool = False
    forced_aligner: Optional[Union[str, ForcedAligner]] = None
    dtype: mx.Dtype = mx.float16
    max_new_tokens: Optional[int] = None
    chunk_batch_size: int = 1
    num_draft_tokens: int = 4
    verbose: bool = False
    on_progress: Optional[ProgressCallback] = None

    def __post_init__(self) -> None:
        _validate_chunk_batch_size(self.chunk_batch_size)


@dataclass
class _BatchChunkRecord:
    offset: float
    duration_sec: float
    language: str
    text: str
    generation: GenerationResult
    segments: list[dict]


def _validate_draft_batch_combination(
    chunk_batch_size: int,
    draft_model: object,
) -> None:
    _validate_chunk_batch_size(chunk_batch_size)
    if chunk_batch_size > 1 and draft_model is not None:
        raise ValueError(
            "chunk_batch_size > 1 cannot be combined with draft_model; "
            "speculative decoding is not batched."
        )


def _validate_batch_options(
    options: TranscribeOptions,
    *,
    draft_model: object,
) -> None:
    _validate_draft_batch_combination(options.chunk_batch_size, draft_model)


def _clear_mlx_cache() -> None:
    """Release cached MLX buffers across old and new MLX API spellings."""
    clear_cache = getattr(mx, "clear_cache", None)
    if callable(clear_cache):
        clear_cache()
        return

    metal = getattr(mx, "metal", None)
    metal_clear_cache = getattr(metal, "clear_cache", None)
    if callable(metal_clear_cache):
        metal_clear_cache()


def _resolve_model_components(
    model: Union[str, Qwen3ASRModel],
    *,
    dtype: mx.Dtype,
) -> tuple[Qwen3ASRModel, str]:
    if isinstance(model, str):
        model_obj, _ = _ModelHolder.get(model, dtype=dtype)
        model_path = _ModelHolder.get_resolved_path(model, dtype=dtype)
    else:
        # load_model() records where a model came from; use it so a pre-loaded
        # 1.7B model does not silently pick up the default 0.6B tokenizer files.
        model_obj = model
        model_path = str(
            getattr(model, "_resolved_model_path", None)
            or getattr(model, "_source_model_id", None)
            or DEFAULT_MODEL_ID
        )
    return model_obj, model_path


def _resolve_runtime_options(
    options: TranscribeOptions,
) -> tuple[Optional[ForcedAligner], Optional[DiarizationConfig]]:
    """Resolve the aligner (timestamps or diarization need one) and diarization config."""
    diarization_config = _resolve_diarization_config(
        diarize=options.diarize,
        diarization_num_speakers=options.diarization_num_speakers,
        diarization_min_speakers=options.diarization_min_speakers,
        diarization_max_speakers=options.diarization_max_speakers,
        diarization_device=options.diarization_device,
    )
    effective_return_timestamps = bool(
        options.return_timestamps or diarization_config is not None
    )
    aligner = _resolve_aligner(effective_return_timestamps, options.forced_aligner)
    return aligner, diarization_config


def transcribe(
    audio: AudioInput,
    *,
    model: Union[str, Qwen3ASRModel] = DEFAULT_MODEL_ID,
    draft_model: Optional[Union[str, Qwen3ASRModel]] = None,
    context: str = "",
    language: Optional[str] = None,
    return_timestamps: bool = False,
    diarize: bool = False,
    diarization_num_speakers: Optional[int] = None,
    diarization_min_speakers: int = 1,
    diarization_max_speakers: int = 8,
    diarization_device: str = DEFAULT_DIARIZATION_DEVICE,
    return_chunks: bool = False,
    forced_aligner: Optional[Union[str, ForcedAligner]] = None,
    dtype: mx.Dtype = mx.float16,
    max_new_tokens: Optional[int] = None,
    chunk_batch_size: int = 1,
    num_draft_tokens: int = 4,
    verbose: bool = False,
    on_progress: Optional[ProgressCallback] = None,
) -> TranscriptionResult:
    """Transcribe audio to text using Qwen3-ASR.

    Pipeline:
    1. Load audio -> mono 16kHz
    2. Split into ~30 s chunks at low-energy points (see chunking.py)
    3. Per chunk: mel spectrogram -> encode -> build prompt -> decode -> parse
    4. Merge chunks
    5. Optional: forced aligner for word-level timestamps
    6. Optional: diarization speaker attribution

    Args:
        audio: Audio source - file path, numpy array, mx.array, or (array, sr) tuple
        model: Model name/path or pre-loaded model instance
        draft_model: Optional smaller model for speculative decoding.
            Must share tokenizer/vocabulary with ``model``.
        context: Domain-specific context string injected as the system prompt
            content. Provide space-separated terms (e.g., ``"交易 停滞"``) to
            bias the decoder toward domain vocabulary. Empty string by default,
            matching the official Qwen3-ASR implementation.
        language: Force language detection (e.g., "English", "Chinese")
        return_timestamps: Whether to return word-level timestamps.
        diarize: Whether to attach speaker labels to transcript output.
        diarization_num_speakers: Optional fixed speaker count override.
        diarization_min_speakers: Lower bound for auto speaker estimation.
        diarization_max_speakers: Upper bound for auto speaker estimation.
        diarization_device: Device for the pyannote pipeline ("auto", "cpu", "mps", "cuda").
        return_chunks: Whether to return chunk-level transcript metadata.
        forced_aligner: Path/name of forced aligner model or prebuilt aligner object.
        dtype: Model dtype
        max_new_tokens: Maximum tokens to generate per chunk. When unset,
            a duration-aware cap is chosen for each chunk.
        chunk_batch_size: Experimental maximum number of offline audio chunks
            decoded together. Values above 1 trade memory for throughput; the
            token budget and stop reason remain per chunk. Batch decode can
            change borderline greedy tokens, so validate output. Defaults to 1
            (serial).
        num_draft_tokens: Number of speculative draft tokens per verify step
        verbose: Print progress information
        on_progress: Optional callback receiving progress event dictionaries.

    Returns:
        TranscriptionResult with text, language, and optional segments
    """
    options = TranscribeOptions(
        context=context or "",
        language=language,
        return_timestamps=return_timestamps,
        diarize=diarize,
        diarization_num_speakers=diarization_num_speakers,
        diarization_min_speakers=diarization_min_speakers,
        diarization_max_speakers=diarization_max_speakers,
        diarization_device=diarization_device,
        return_chunks=return_chunks,
        forced_aligner=forced_aligner,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
        chunk_batch_size=chunk_batch_size,
        num_draft_tokens=num_draft_tokens,
        verbose=verbose,
        on_progress=on_progress,
    )
    _validate_batch_options(options, draft_model=draft_model)
    aligner, diarization_config = _resolve_runtime_options(options)

    # Load model
    model_obj, model_path = _resolve_model_components(model, dtype=options.dtype)

    draft_model_obj = _resolve_draft_model(
        draft_model=draft_model,
        dtype=options.dtype,
        target_model=model_obj,
    )

    # Load tokenizer (cached by model path)
    tokenizer = _TokenizerHolder.get(model_path)

    # Load audio
    audio_np = _to_audio_np(audio)

    if options.verbose:
        duration = len(audio_np) / SAMPLE_RATE
        print(f"Audio duration: {duration:.1f}s ({len(audio_np)} samples)")

    return _transcribe_loaded_components(
        audio_np=audio_np,
        model_obj=model_obj,
        tokenizer=tokenizer,
        draft_model_obj=draft_model_obj,
        options=options,
        aligner=aligner,
        diarization_config=diarization_config,
    )


async def transcribe_async(audio: AudioInput, **kwargs: Any) -> TranscriptionResult:
    """Run :func:`transcribe` on a worker thread; accepts the same keyword arguments."""
    return await asyncio.to_thread(functools.partial(transcribe, audio, **kwargs))


def transcribe_batch(
    audios: list[AudioInput],
    *,
    model: Union[str, Qwen3ASRModel] = DEFAULT_MODEL_ID,
    draft_model: Optional[Union[str, Qwen3ASRModel]] = None,
    context: Union[str, list[str]] = "",
    language: Optional[str] = None,
    return_timestamps: bool = False,
    diarize: bool = False,
    diarization_num_speakers: Optional[int] = None,
    diarization_min_speakers: int = 1,
    diarization_max_speakers: int = 8,
    diarization_device: str = DEFAULT_DIARIZATION_DEVICE,
    return_chunks: bool = False,
    forced_aligner: Optional[Union[str, ForcedAligner]] = None,
    dtype: mx.Dtype = mx.float16,
    max_new_tokens: Optional[int] = None,
    chunk_batch_size: int = 1,
    num_draft_tokens: int = 4,
    verbose: bool = False,
    on_progress: Optional[ProgressCallback] = None,
) -> list[TranscriptionResult]:
    """Transcribe multiple audio inputs while reusing loaded model/tokenizer.

    Args:
        context: Domain-specific context string or list of per-audio context
            strings. When a single string is given it applies to all audios.
            When a list is given it must have the same length as *audios*.
    """
    _validate_draft_batch_combination(chunk_batch_size, draft_model)
    if not audios:
        return []

    # Normalize context to per-audio list.
    if isinstance(context, str):
        contexts = [context or ""] * len(audios)
    else:
        if len(context) != len(audios):
            raise ValueError(
                f"context list length ({len(context)}) must match "
                f"audios length ({len(audios)})"
            )
        contexts = [c or "" for c in context]

    options = TranscribeOptions(
        language=language,
        return_timestamps=return_timestamps,
        diarize=diarize,
        diarization_num_speakers=diarization_num_speakers,
        diarization_min_speakers=diarization_min_speakers,
        diarization_max_speakers=diarization_max_speakers,
        diarization_device=diarization_device,
        return_chunks=return_chunks,
        forced_aligner=forced_aligner,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
        chunk_batch_size=chunk_batch_size,
        num_draft_tokens=num_draft_tokens,
        verbose=verbose,
        on_progress=on_progress,
    )
    _validate_batch_options(options, draft_model=draft_model)
    aligner, diarization_config = _resolve_runtime_options(options)
    model_obj, model_path = _resolve_model_components(model, dtype=options.dtype)

    draft_model_obj = _resolve_draft_model(
        draft_model=draft_model,
        dtype=options.dtype,
        target_model=model_obj,
    )
    tokenizer = _TokenizerHolder.get(model_path)

    outputs: list[TranscriptionResult] = []
    total = len(audios)
    for index, audio in enumerate(audios, start=1):
        if options.on_progress is not None:
            _emit_progress(
                options.on_progress,
                {
                    "event": "batch_file_started",
                    "file_index": index,
                    "file_total": total,
                },
            )
        audio_np = _to_audio_np(audio)
        result = _transcribe_loaded_components(
            audio_np=audio_np,
            model_obj=model_obj,
            tokenizer=tokenizer,
            draft_model_obj=draft_model_obj,
            options=replace(
                options,
                context=contexts[index - 1],
                on_progress=_batch_progress_adapter(
                    on_progress=options.on_progress,
                    file_index=index,
                    file_total=total,
                ),
            ),
            aligner=aligner,
            diarization_config=diarization_config,
        )
        outputs.append(result)
        if options.on_progress is not None:
            _emit_progress(
                options.on_progress,
                {
                    "event": "batch_file_completed",
                    "file_index": index,
                    "file_total": total,
                },
            )
    return outputs


async def transcribe_batch_async(
    audios: list[AudioInput], **kwargs: Any
) -> list[TranscriptionResult]:
    """Run :func:`transcribe_batch` on a worker thread; accepts the same keyword arguments."""
    return await asyncio.to_thread(functools.partial(transcribe_batch, audios, **kwargs))


def _to_audio_np(audio: AudioInput) -> np.ndarray:
    """Convert supported audio inputs to float32 numpy waveform at 16kHz."""
    if isinstance(audio, mx.array):
        return load_audio_np(np.array(audio), sr=SAMPLE_RATE)
    return load_audio_np(audio, sr=SAMPLE_RATE)


def _warn_if_unsupported_language(language: Optional[str], model_obj: Qwen3ASRModel) -> None:
    if language is None:
        return
    raw = str(language).strip()
    if not raw:
        return
    if language_is_known(raw):
        return

    # Preserve flexibility for model-provided language-code lists in config.
    support_languages = getattr(model_obj.config, "support_languages", None) or []
    normalized = raw.casefold().replace("_", "-")
    supported_codes = {
        str(code).strip().casefold().replace("_", "-")
        for code in support_languages
        if str(code).strip()
    }
    if normalized in supported_codes:
        return

    known = ", ".join(known_language_names())
    warnings.warn(
        f"Unsupported language '{raw}'. Known language aliases map to: {known}. "
        "Continuing anyway; recognition quality may degrade.",
        stacklevel=3,
    )


def _resolve_aligner(
    return_timestamps: bool,
    forced_aligner: Optional[Union[str, ForcedAligner]],
) -> Optional[ForcedAligner]:
    if not return_timestamps:
        return None
    if forced_aligner is None:
        return ForcedAligner()
    if isinstance(forced_aligner, str):
        return ForcedAligner(forced_aligner)
    return forced_aligner


def _resolve_draft_model(
    draft_model: Optional[Union[str, Qwen3ASRModel]],
    dtype: mx.Dtype,
    target_model: Qwen3ASRModel,
) -> Optional[Qwen3ASRModel]:
    if draft_model is None:
        return None
    if isinstance(draft_model, str):
        draft_model_obj, _ = _ModelHolder.get(draft_model, dtype=dtype)
    else:
        draft_model_obj = draft_model

    if (
        draft_model_obj.config.text_config.vocab_size
        != target_model.config.text_config.vocab_size
    ):
        raise ValueError(
            "Draft model vocabulary size mismatch: "
            f"target={target_model.config.text_config.vocab_size}, "
            f"draft={draft_model_obj.config.text_config.vocab_size}"
        )
    if draft_model_obj.audio_token_id != target_model.audio_token_id:
        raise ValueError(
            "Draft model audio token mismatch: "
            f"target={target_model.audio_token_id}, "
            f"draft={draft_model_obj.audio_token_id}"
        )
    return draft_model_obj


def _resolve_diarization_config(
    *,
    diarize: bool,
    diarization_num_speakers: Optional[int],
    diarization_min_speakers: int,
    diarization_max_speakers: int,
    diarization_device: str = DEFAULT_DIARIZATION_DEVICE,
) -> Optional[DiarizationConfig]:
    if not diarize:
        if diarization_num_speakers is not None:
            raise ValueError(
                "diarization_num_speakers requires diarize=True."
            )
        return None
    return validate_diarization_config(
        num_speakers=diarization_num_speakers,
        min_speakers=diarization_min_speakers,
        max_speakers=diarization_max_speakers,
        device=diarization_device,
    )


def _decode_chunk_generation(
    generation: GenerationResult,
    tokenizer: Tokenizer,
    forced_language: Optional[str],
) -> tuple[str, str]:
    raw_text = tokenizer.decode(generation.tokens)
    lang, text = parse_asr_output(raw_text, user_language=forced_language)
    return canonicalize_language(lang) or lang, text


def _chunk_metadata(
    *,
    text: str,
    offset: float,
    duration_sec: float,
    chunk_index: int,
    language: str,
    generation: GenerationResult,
) -> dict[str, Any]:
    return {
        "text": text,
        "start": float(offset),
        "end": float(offset + duration_sec),
        "chunk_index": int(chunk_index),
        "language": language,
        "finish_reason": generation.finish_reason,
        "truncated": generation.truncated,
        "generated_tokens": generation.generated_tokens,
        "max_new_tokens": generation.max_new_tokens,
    }


def _transcribe_loaded_components(
    *,
    audio_np: np.ndarray,
    model_obj: Qwen3ASRModel,
    tokenizer: Tokenizer,
    draft_model_obj: Optional[Qwen3ASRModel],
    options: TranscribeOptions,
    aligner: Optional[ForcedAligner],
    diarization_config: Optional[DiarizationConfig],
) -> TranscriptionResult:
    """Transcribe using already-loaded model/tokenizer components.

    ``aligner`` and ``diarization_config`` are resolved by the caller (see
    ``_resolve_runtime_options``) because both may load models.
    """
    _validate_batch_options(options, draft_model=draft_model_obj)
    dtype = options.dtype
    context = options.context
    language = options.language
    return_timestamps = options.return_timestamps
    return_chunks = options.return_chunks
    max_new_tokens = options.max_new_tokens
    chunk_batch_size = options.chunk_batch_size
    num_draft_tokens = options.num_draft_tokens
    verbose = options.verbose
    on_progress = options.on_progress

    chunks = split_audio_into_chunks(audio_np, sr=SAMPLE_RATE)
    forced_language = canonicalize_language(language)
    _warn_if_unsupported_language(language, model_obj)
    total_audio_sec = float(len(audio_np) / SAMPLE_RATE) if len(audio_np) > 0 else 0.0

    if verbose and len(chunks) > 1:
        print(f"Split into {len(chunks)} chunks")

    all_texts = []
    all_segments: list[dict] = []
    all_chunk_items: list[dict] = []
    all_finish_reasons: list[str] = []
    detected_language = forced_language or "unknown"
    processed_sec = 0.0
    needs_alignment = bool(return_timestamps or diarization_config is not None)

    _emit_progress(
        on_progress,
        {
            "event": "chunks_prepared",
            "total_chunks": len(chunks),
            "audio_duration_sec": total_audio_sec,
            "progress": 0.0,
        },
    )

    if chunk_batch_size > 1:
        order = sorted(
            range(len(chunks)),
            key=lambda index: (len(chunks[index][0]), index),
        )
        records: list[Optional[_BatchChunkRecord]] = [None] * len(chunks)
        completed_segments = 0

        for group_start in range(0, len(order), chunk_batch_size):
            group_indices = sorted(order[group_start : group_start + chunk_batch_size])
            group_chunks = [chunks[index] for index in group_indices]
            durations = [
                float(len(chunk_audio) / SAMPLE_RATE)
                for chunk_audio, _ in group_chunks
            ]
            budgets = [
                resolve_max_new_tokens(
                    max_new_tokens,
                    audio_duration_sec=duration,
                )
                for duration in durations
            ]
            gen_configs = [
                GenerationConfig(
                    max_new_tokens=budget,
                    temperature=0.0,
                    num_draft_tokens=num_draft_tokens,
                )
                for budget in budgets
            ]

            for row, chunk_idx in enumerate(group_indices):
                offset = float(chunks[chunk_idx][1])
                _emit_progress(
                    on_progress,
                    {
                        "event": "chunk_started",
                        "chunk_index": chunk_idx + 1,
                        "total_chunks": len(chunks),
                        "chunk_offset_sec": offset,
                        "chunk_duration_sec": durations[row],
                        "max_new_tokens": budgets[row],
                        "audio_duration_sec": total_audio_sec,
                        "processed_audio_sec": processed_sec,
                        "progress": _safe_progress(processed_sec, total_audio_sec),
                    },
                )
                if verbose:
                    print(
                        f"Processing chunk {chunk_idx + 1}/{len(chunks)} "
                        f"(offset={offset:.1f}s, duration={durations[row]:.1f}s)"
                    )

            mel_parts = []
            feature_lens_parts = []
            for chunk_audio, _ in group_chunks:
                mel, feature_lens = compute_features(chunk_audio)
                mel_parts.append(mel)
                feature_lens_parts.append(mx.reshape(feature_lens, (1,)))
            max_mel_frames = max(int(mel.shape[2]) for mel in mel_parts)
            for row, mel in enumerate(mel_parts):
                pad_frames = max_mel_frames - int(mel.shape[2])
                if pad_frames > 0:
                    mel_parts[row] = mx.concatenate(
                        [
                            mel,
                            mx.zeros(
                                (mel.shape[0], mel.shape[1], pad_frames),
                                dtype=mel.dtype,
                            ),
                        ],
                        axis=2,
                    )
            mel_batch = mx.concatenate(mel_parts, axis=0)
            feature_lens_batch = mx.concatenate(feature_lens_parts, axis=0)
            audio_features, audio_token_lens = model_obj.audio_tower(
                mel_batch.astype(dtype), feature_lens_batch
            )

            audio_token_counts = [
                int(count) for count in np.array(audio_token_lens).reshape(-1)
            ]
            if len(audio_token_counts) != len(group_indices):
                raise AssertionError(
                    "audio tower returned "
                    f"{len(audio_token_counts)} lengths for {len(group_indices)} chunks"
                )
            if verbose:
                print(f"  Audio features: {audio_token_counts} tokens per chunk")

            prompt_rows = [
                tokenizer.build_prompt_tokens(
                    n_audio_tokens=count,
                    language=forced_language,
                    context=context,
                )
                for count in audio_token_counts
            ]
            prompt_lengths = [len(tokens) for tokens in prompt_rows]
            max_prompt_len = max(prompt_lengths)
            input_ids = mx.array(
                [
                    tokens + [0] * (max_prompt_len - len(tokens))
                    for tokens in prompt_rows
                ]
            )
            positions_np: np.ndarray = np.zeros(
                (len(group_indices), 3, max_prompt_len), dtype=np.int32
            )
            for row, length in enumerate(prompt_lengths):
                positions_np[row, :, :length] = np.arange(
                    length, dtype=np.int32
                )[None, :]
            position_ids = mx.array(positions_np)

            generation_outputs = list(
                generate_batch(
                    model=model_obj,
                    input_ids=input_ids,
                    audio_features=audio_features,
                    position_ids=position_ids,
                    configs=gen_configs,
                    prompt_lengths=prompt_lengths,
                )
            )
            generations = [
                coerce_generation_result(output, config)
                for output, config in zip(
                    generation_outputs, gen_configs, strict=True
                )
            ]
            for row, chunk_idx in enumerate(group_indices):
                generation = generations[row]
                lang, text = _decode_chunk_generation(
                    generation, tokenizer, forced_language
                )
                records[chunk_idx] = _BatchChunkRecord(
                    offset=float(chunks[chunk_idx][1]),
                    duration_sec=durations[row],
                    language=lang,
                    text=text,
                    generation=generation,
                    segments=[],
                )

            del (
                mel_batch,
                feature_lens_batch,
                audio_features,
                audio_token_lens,
                input_ids,
                position_ids,
                generation_outputs,
                generations,
                mel_parts,
                feature_lens_parts,
                mel,
                feature_lens,
                prompt_rows,
                positions_np,
            )
            _clear_mlx_cache()

            for chunk_idx in group_indices:
                record = records[chunk_idx]
                assert record is not None
                chunk_audio, offset = chunks[chunk_idx]
                if needs_alignment and aligner is not None and record.text.strip():
                    align_lang = forced_language or record.language
                    if align_lang and align_lang != "unknown":
                        aligned = aligner.align(chunk_audio, record.text, align_lang)
                        record.segments = [
                            {
                                "text": item.text,
                                "start": item.start_time + offset,
                                "end": item.end_time + offset,
                            }
                            for item in aligned
                        ]
                if verbose:
                    print(
                        f"  [{record.language}] {record.text[:100]}"
                        f"{'...' if len(record.text) > 100 else ''}"
                    )
                processed_sec += record.duration_sec
                completed_segments += len(record.segments)
                _emit_progress(
                    on_progress,
                    {
                        "event": "chunk_completed",
                        "chunk_index": chunk_idx + 1,
                        "total_chunks": len(chunks),
                        "chunk_offset_sec": record.offset,
                        "chunk_duration_sec": record.duration_sec,
                        "audio_duration_sec": total_audio_sec,
                        "processed_audio_sec": processed_sec,
                        "progress": _safe_progress(processed_sec, total_audio_sec),
                        "language": record.language,
                        "segment_count": (
                            completed_segments if return_timestamps else 0
                        ),
                        "finish_reason": record.generation.finish_reason,
                        "truncated": record.generation.truncated,
                        "generated_tokens": record.generation.generated_tokens,
                        "max_new_tokens": record.generation.max_new_tokens,
                    },
                )

        for chunk_idx, record in enumerate(records):
            if record is None:
                raise AssertionError(f"batch omitted chunk {chunk_idx}")
            all_texts.append(record.text)
            all_finish_reasons.append(record.generation.finish_reason)
            if return_chunks:
                all_chunk_items.append(
                    _chunk_metadata(
                        text=record.text,
                        offset=record.offset,
                        duration_sec=record.duration_sec,
                        chunk_index=chunk_idx,
                        language=record.language,
                        generation=record.generation,
                    )
                )
            all_segments.extend(record.segments)
            if detected_language == "unknown":
                detected_language = record.language

    serial_chunks = chunks if chunk_batch_size == 1 else []
    for chunk_idx, (chunk_audio, offset) in enumerate(serial_chunks):
        chunk_duration_sec = float(len(chunk_audio) / SAMPLE_RATE)
        effective_max_new_tokens = resolve_max_new_tokens(
            max_new_tokens,
            audio_duration_sec=chunk_duration_sec,
        )
        gen_config = GenerationConfig(
            max_new_tokens=effective_max_new_tokens,
            temperature=0.0,
            num_draft_tokens=num_draft_tokens,
        )
        _emit_progress(
            on_progress,
            {
                "event": "chunk_started",
                "chunk_index": chunk_idx + 1,
                "total_chunks": len(chunks),
                "chunk_offset_sec": float(offset),
                "chunk_duration_sec": chunk_duration_sec,
                "max_new_tokens": effective_max_new_tokens,
                "audio_duration_sec": total_audio_sec,
                "processed_audio_sec": processed_sec,
                "progress": _safe_progress(processed_sec, total_audio_sec),
            },
        )
        if verbose:
            print(
                f"Processing chunk {chunk_idx + 1}/{len(chunks)} "
                f"(offset={offset:.1f}s, duration={len(chunk_audio)/SAMPLE_RATE:.1f}s)"
            )

        mel, feature_lens = compute_features(chunk_audio)
        audio_features, _ = model_obj.audio_tower(mel.astype(dtype), feature_lens)
        draft_audio_features = None
        if draft_model_obj is not None:
            draft_audio_features, _ = draft_model_obj.audio_tower(
                mel.astype(dtype), feature_lens
            )
        n_audio_tokens = audio_features.shape[1]

        if verbose:
            print(f"  Audio features: {n_audio_tokens} tokens")

        prompt_tokens = tokenizer.build_prompt_tokens(
            n_audio_tokens=n_audio_tokens,
            language=forced_language,
            context=context,
        )
        input_ids = mx.array([prompt_tokens])

        seq_len = input_ids.shape[1]
        positions = mx.arange(seq_len)[None, :]
        position_ids = mx.stack([positions, positions, positions], axis=1)

        if draft_model_obj is None:
            generation_output = generate(
                model=model_obj,
                input_ids=input_ids,
                audio_features=audio_features,
                position_ids=position_ids,
                config=gen_config,
            )
        else:
            assert draft_audio_features is not None
            generation_output = generate_speculative(
                model=model_obj,
                draft_model=draft_model_obj,
                input_ids=input_ids,
                audio_features=audio_features,
                draft_audio_features=draft_audio_features,
                position_ids=position_ids,
                config=gen_config,
            )
        generation = coerce_generation_result(generation_output, gen_config)
        all_finish_reasons.append(generation.finish_reason)

        lang, text = _decode_chunk_generation(
            generation, tokenizer, forced_language
        )

        if detected_language == "unknown":
            detected_language = lang

        all_texts.append(text)
        if return_chunks:
            all_chunk_items.append(
                _chunk_metadata(
                    text=text,
                    offset=offset,
                    duration_sec=chunk_duration_sec,
                    chunk_index=chunk_idx,
                    language=lang,
                    generation=generation,
                )
            )

        if needs_alignment and aligner is not None and text.strip():
            align_lang = forced_language or lang
            if align_lang and align_lang != "unknown":
                aligned = aligner.align(chunk_audio, text, align_lang)
                for item in aligned:
                    all_segments.append(
                        {
                            "text": item.text,
                            "start": item.start_time + offset,
                            "end": item.end_time + offset,
                        }
                    )

        if verbose:
            print(f"  [{lang}] {text[:100]}{'...' if len(text) > 100 else ''}")

        processed_sec += chunk_duration_sec
        _emit_progress(
            on_progress,
            {
                "event": "chunk_completed",
                "chunk_index": chunk_idx + 1,
                "total_chunks": len(chunks),
                "chunk_offset_sec": float(offset),
                "chunk_duration_sec": chunk_duration_sec,
                "audio_duration_sec": total_audio_sec,
                "processed_audio_sec": processed_sec,
                "progress": _safe_progress(processed_sec, total_audio_sec),
                "language": lang,
                "segment_count": len(all_segments) if return_timestamps else 0,
                "finish_reason": generation.finish_reason,
                "truncated": generation.truncated,
                "generated_tokens": generation.generated_tokens,
                "max_new_tokens": generation.max_new_tokens,
            },
        )

        # Release large per-chunk GPU tensors so the Metal allocator can reclaim
        # memory before the next chunk.  Without this, processing hour-long audio
        # causes unbounded memory growth (~90 GiB observed).
        del mel, feature_lens, audio_features, input_ids, positions, position_ids
        del generation_output, generation, draft_audio_features
        _clear_mlx_cache()

    final_language = canonicalize_language(detected_language) or detected_language
    out_segments: Optional[list[dict]] = all_segments if return_timestamps else None
    speaker_segments: Optional[list[dict]] = None
    labeled_segments: list[dict] = []
    if diarization_config is not None:
        speaker_turns = infer_speaker_turns(
            audio_np,
            sr=SAMPLE_RATE,
            config=diarization_config,
        )
        labeled_segments = diarize_word_segments(all_segments, speaker_turns=speaker_turns)
        speaker_segments = build_speaker_segments_from_turns(
            speaker_turns=speaker_turns,
            word_segments=labeled_segments or all_segments,
            language=final_language,
        )
        if return_timestamps:
            out_segments = labeled_segments
        if not speaker_segments:
            fallback_chunks = all_chunk_items
            if not fallback_chunks:
                fallback_chunks = [
                    {
                        "text": join_text_parts(all_texts, final_language),
                        "start": 0.0,
                        "end": total_audio_sec,
                    }
                ]
            speaker_segments = diarize_chunk_items(
                fallback_chunks,
                speaker_turns=speaker_turns,
                language=final_language,
            )
        _emit_progress(
            on_progress,
            {
                "event": "diarization_completed",
                "speaker_segment_count": len(speaker_segments or []),
                "word_segment_count": len(labeled_segments),
            },
        )

    aggregate_finish_reason = _aggregate_finish_reason(all_finish_reasons)
    aggregate_truncated = any(
        reason == FINISH_REASON_LENGTH for reason in all_finish_reasons
    )
    _emit_progress(
        on_progress,
        {
            "event": "completed",
            "total_chunks": len(chunks),
            "audio_duration_sec": total_audio_sec,
            "processed_audio_sec": processed_sec,
            "progress": 1.0,
            "language": final_language,
            "finish_reason": aggregate_finish_reason,
            "truncated": aggregate_truncated,
        },
    )
    return TranscriptionResult(
        text=join_text_parts(all_texts, final_language),
        language=final_language,
        segments=out_segments,
        chunks=all_chunk_items if return_chunks else None,
        speaker_segments=speaker_segments,
        finish_reason=aggregate_finish_reason,
        truncated=aggregate_truncated,
    )


def _aggregate_finish_reason(reasons: list[str]) -> Optional[str]:
    if not reasons:
        return None
    if FINISH_REASON_LENGTH in reasons:
        return FINISH_REASON_LENGTH
    unique = set(reasons)
    if len(unique) == 1:
        return reasons[0]
    return "mixed"


def _safe_progress(processed_audio_sec: float, total_audio_sec: float) -> float:
    if total_audio_sec <= 0:
        return 0.0
    return float(min(max(processed_audio_sec / total_audio_sec, 0.0), 1.0))


def _emit_progress(
    on_progress: Optional[ProgressCallback],
    payload: dict[str, Any],
) -> None:
    if on_progress is None:
        return
    on_progress(dict(payload))


def _batch_progress_adapter(
    *,
    on_progress: Optional[ProgressCallback],
    file_index: int,
    file_total: int,
) -> Optional[ProgressCallback]:
    if on_progress is None:
        return None

    def _callback(payload: dict[str, Any]) -> None:
        enriched = dict(payload)
        enriched["file_index"] = file_index
        enriched["file_total"] = file_total
        on_progress(enriched)

    return _callback
