"""Tests for mlx_qwen3_asr/transcribe.py."""

from __future__ import annotations

import asyncio
import importlib
import warnings
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_qwen3_asr.config import DEFAULT_MODEL_ID
from mlx_qwen3_asr.forced_aligner import AlignedWord
from mlx_qwen3_asr.transcribe import (
    TranscribeOptions,
    _to_audio_np,
    transcribe,
    transcribe_async,
    transcribe_batch,
)


class _DummyModel:
    audio_token_id = 151676
    config = SimpleNamespace(text_config=SimpleNamespace(vocab_size=151936))

    def audio_tower(self, mel: mx.array, feature_lens: mx.array):
        n = 2
        feats = mx.zeros((1, n, 2048), dtype=mx.float16)
        lens = mx.array([n], dtype=mx.int32)
        return feats, lens


class _DummyTokenizer:
    def __init__(self, model_path: str):
        self.model_path = model_path

    def build_prompt_tokens(
        self, n_audio_tokens: int, language: str | None = None, context: str = "",
    ) -> list[int]:
        return [1, 2, 3]

    def decode(self, ids: list[int]) -> str:
        return "language English<asr_text>hello world"


class _RecordingLanguageTokenizer(_DummyTokenizer):
    def __init__(self, model_path: str):
        super().__init__(model_path)
        self.languages: list[str | None] = []
        self.contexts: list[str] = []

    def build_prompt_tokens(
        self, n_audio_tokens: int, language: str | None = None, context: str = "",
    ) -> list[int]:
        self.languages.append(language)
        self.contexts.append(context)
        return [1, 2, 3]


class _DummyTokenizerHolder:
    @staticmethod
    def get(model_path: str):
        return _DummyTokenizer(model_path)


class _DummyAligner:
    def align(self, audio: np.ndarray, text: str, language: str):
        return [AlignedWord(text="hello", start_time=0.1, end_time=0.4)]


class _BatchMarkerModel(_DummyModel):
    def __init__(self):
        self.audio_tower_calls = []

    def audio_tower(self, mel: mx.array, feature_lens: mx.array):
        self.audio_tower_calls.append(
            (
                tuple(mel.shape),
                [int(value) for value in np.array(feature_lens).reshape(-1)],
            )
        )
        batch_size = int(mel.shape[0])
        markers = np.array(mel[:, 0, 0].astype(mx.float32))
        token_counts = [int(round(float(marker))) + 1 for marker in markers]
        feature_array = np.zeros((batch_size, max(token_counts), 2048), dtype=np.float32)
        for row, marker in enumerate(markers):
            feature_array[row, 0, 0] = float(marker)
        return mx.array(feature_array), mx.array(token_counts, dtype=mx.int32)


class _BatchMarkerTokenizer(_DummyTokenizer):
    def build_prompt_tokens(
        self, n_audio_tokens: int, language: str | None = None, context: str = "",
    ) -> list[int]:
        return [7] * n_audio_tokens + [8]

    def decode(self, ids: list[int]) -> str:
        languages = {1: "Chinese", 2: "English", 3: "Japanese", 4: "Chinese"}
        token = ids[0] if ids else 0
        return f"language {languages.get(token, 'Chinese')}<asr_text>text{token}"


class _BatchRecordingAligner:
    def __init__(self):
        self.calls: list[tuple[int, str, str]] = []

    def align(self, audio: np.ndarray, text: str, language: str):
        self.calls.append((len(audio), text, language))
        return [AlignedWord(text=text, start_time=0.1, end_time=0.4)]


def test_transcribe_basic(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])

    result = transcribe(np.zeros(3200, dtype=np.float32))
    assert result.language == "English"
    assert result.text == "hello world"
    assert result.segments is None
    assert result.speaker_segments is None


def test_transcribe_default_max_new_tokens_is_duration_aware(monkeypatch):
    gmod = importlib.import_module("mlx_qwen3_asr.generate")
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    captured_max_new_tokens = []

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )

    def fake_generate(**kwargs):  # noqa: ANN003
        config = kwargs["config"]
        captured_max_new_tokens.append(config.max_new_tokens)
        return gmod.GenerationResult(
            tokens=[10, 11, 12],
            finish_reason=gmod.FINISH_REASON_LENGTH,
            generated_tokens=3,
            max_new_tokens=config.max_new_tokens,
        )

    monkeypatch.setattr(tmod, "generate", fake_generate)

    result = transcribe(np.zeros(5 * tmod.SAMPLE_RATE, dtype=np.float32), return_chunks=True)

    assert captured_max_new_tokens == [128]
    assert result.finish_reason == "length"
    assert result.truncated is True
    assert result.chunks is not None
    assert result.chunks[0]["truncated"] is True
    assert result.chunks[0]["max_new_tokens"] == 128


def test_transcribe_preserves_explicit_max_new_tokens(monkeypatch):
    gmod = importlib.import_module("mlx_qwen3_asr.generate")
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    captured_max_new_tokens = []

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )

    def fake_generate(**kwargs):  # noqa: ANN003
        config = kwargs["config"]
        captured_max_new_tokens.append(config.max_new_tokens)
        return gmod.GenerationResult(
            tokens=[10, 11, 12],
            finish_reason=gmod.FINISH_REASON_EOS,
            generated_tokens=3,
            max_new_tokens=config.max_new_tokens,
        )

    monkeypatch.setattr(tmod, "generate", fake_generate)

    result = transcribe(
        np.zeros(5 * tmod.SAMPLE_RATE, dtype=np.float32),
        max_new_tokens=4096,
        return_chunks=True,
    )

    assert captured_max_new_tokens == [4096]
    assert result.finish_reason == "eos"
    assert result.truncated is False
    assert result.chunks is not None
    assert result.chunks[0]["max_new_tokens"] == 4096


def test_coerce_generation_result_detects_legacy_repetition():
    gmod = importlib.import_module("mlx_qwen3_asr.generate")
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    config = tmod.GenerationConfig(max_new_tokens=128, eos_token_ids=[999])

    result = tmod.coerce_generation_result([42] * 20, config)

    assert result.finish_reason == gmod.FINISH_REASON_REPETITION
    assert result.truncated is False


def test_coerce_generation_result_prefers_length_when_legacy_output_hits_cap():
    gmod = importlib.import_module("mlx_qwen3_asr.generate")
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    config = tmod.GenerationConfig(max_new_tokens=20, eos_token_ids=[999])

    result = tmod.coerce_generation_result([42] * 20, config)

    assert result.finish_reason == gmod.FINISH_REASON_LENGTH
    assert result.truncated is True


def test_clear_mlx_cache_uses_core_api(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    calls = []

    fake_mx = SimpleNamespace(clear_cache=lambda: calls.append("core"))
    monkeypatch.setattr(tmod, "mx", fake_mx)

    tmod._clear_mlx_cache()

    assert calls == ["core"]


def test_clear_mlx_cache_falls_back_to_metal_api(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    calls = []

    fake_mx = SimpleNamespace(
        metal=SimpleNamespace(clear_cache=lambda: calls.append("metal"))
    )
    monkeypatch.setattr(tmod, "mx", fake_mx)

    tmod._clear_mlx_cache()

    assert calls == ["metal"]


@pytest.mark.parametrize(
    "reasons,expected",
    [
        ([], None),
        (["eos"], "eos"),
        (["eos", "eos", "eos"], "eos"),
        (["repetition", "repetition"], "repetition"),
        (["length"], "length"),
        (["length", "length"], "length"),
        (["eos", "length"], "length"),
        (["length", "eos", "repetition"], "length"),
        (["eos", "repetition"], "mixed"),
        (["repetition", "eos", "eos"], "mixed"),
    ],
)
def test_aggregate_finish_reason(reasons, expected):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    assert tmod._aggregate_finish_reason(reasons) == expected


def test_transcribe_with_timestamps(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])
    monkeypatch.setattr(
        tmod,
        "split_audio_into_chunks",
        lambda audio, sr: [
            (np.zeros(16000, dtype=np.float32), 0.0),
            (np.zeros(16000, dtype=np.float32), 1.5),
        ],
    )
    monkeypatch.setattr(
        tmod,
        "parse_asr_output",
        lambda raw, user_language=None: ("English", "hello world"),
    )

    result = transcribe(
        np.zeros(32000, dtype=np.float32),
        return_timestamps=True,
        forced_aligner=_DummyAligner(),
    )

    assert result.language == "English"
    assert result.text == "hello world hello world"
    assert result.segments == [
        {"text": "hello", "start": 0.1, "end": 0.4},
        {"text": "hello", "start": 1.6, "end": 1.9},
    ]
    assert result.speaker_segments is None


def test_transcribe_diarize_returns_speaker_segments(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])
    monkeypatch.setattr(
        tmod,
        "parse_asr_output",
        lambda raw, user_language=None: ("English", "hello world"),
    )
    monkeypatch.setattr(
        tmod,
        "infer_speaker_turns",
        lambda audio, sr, config: [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": float(len(audio) / sr)}
        ],
    )

    result = transcribe(
        np.zeros(32000, dtype=np.float32),
        diarize=True,
        forced_aligner=_DummyAligner(),
    )

    assert result.language == "English"
    assert result.text == "hello world"
    assert result.segments is None
    assert result.speaker_segments is not None
    assert len(result.speaker_segments) >= 1
    assert result.speaker_segments[0]["speaker"] == "SPEAKER_00"


def test_transcribe_diarize_labels_word_segments_when_return_timestamps(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])
    monkeypatch.setattr(
        tmod,
        "parse_asr_output",
        lambda raw, user_language=None: ("English", "hello world"),
    )
    monkeypatch.setattr(
        tmod,
        "infer_speaker_turns",
        lambda audio, sr, config: [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": float(len(audio) / sr)}
        ],
    )

    result = transcribe(
        np.zeros(16000, dtype=np.float32),
        return_timestamps=True,
        diarize=True,
        forced_aligner=_DummyAligner(),
    )

    assert result.segments is not None
    assert result.segments[0]["speaker"] == "SPEAKER_00"
    assert result.speaker_segments is not None


def test_transcribe_diarize_speaker_segments_cover_turns_when_words_sparse(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])
    monkeypatch.setattr(
        tmod,
        "parse_asr_output",
        lambda raw, user_language=None: ("English", "hello world"),
    )
    monkeypatch.setattr(
        tmod,
        "infer_speaker_turns",
        lambda audio, sr, config: [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": 0.5},
            {"speaker": "SPEAKER_01", "start": 0.5, "end": 1.0},
        ],
    )

    result = transcribe(
        np.zeros(16000, dtype=np.float32),
        diarize=True,
        forced_aligner=_DummyAligner(),
    )

    assert result.speaker_segments is not None
    assert len(result.speaker_segments) == 2
    assert result.speaker_segments[0]["speaker"] == "SPEAKER_00"
    assert result.speaker_segments[0]["text"] == "hello"
    assert result.speaker_segments[1]["speaker"] == "SPEAKER_01"
    assert result.speaker_segments[1]["text"] == ""


def test_transcribe_rejects_invalid_diarization_bounds():
    with pytest.raises(ValueError, match="diarization_max_speakers"):
        transcribe(
            np.zeros(3200, dtype=np.float32),
            diarize=True,
            diarization_min_speakers=3,
            diarization_max_speakers=2,
        )


def test_transcribe_joins_cjk_chunks_without_spaces(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])
    monkeypatch.setattr(
        tmod,
        "split_audio_into_chunks",
        lambda audio, sr: [
            (np.zeros(16000, dtype=np.float32), 0.0),
            (np.zeros(16000, dtype=np.float32), 1.0),
        ],
    )
    monkeypatch.setattr(
        tmod,
        "parse_asr_output",
        lambda raw, user_language=None: ("Chinese", "你好"),
    )

    result = transcribe(np.zeros(32000, dtype=np.float32))
    assert result.language == "Chinese"
    assert result.text == "你好你好"


def test_transcribe_uses_default_model_id(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    called_paths = []

    def _fake_get(path, **kwargs):  # noqa: ANN001
        called_paths.append(path)
        return _DummyModel(), None

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", _fake_get)
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])

    _ = transcribe(np.zeros(3200, dtype=np.float32))
    assert called_paths == [DEFAULT_MODEL_ID]


def test_transcribe_uses_resolved_model_path_for_tokenizer(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    token_paths = []

    class _RecordingTokenizerHolder:
        @staticmethod
        def get(model_path: str):
            token_paths.append(model_path)
            return _DummyTokenizer(model_path)

    monkeypatch.setattr(tmod, "_TokenizerHolder", _RecordingTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: "/tmp/qwen3-resolved-model",
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])

    _ = transcribe(np.zeros(3200, dtype=np.float32))
    assert token_paths == ["/tmp/qwen3-resolved-model"]


def test_transcribe_uses_preloaded_model_origin_for_tokenizer(monkeypatch):
    """A pre-loaded model must not fall back to the default 0.6B tokenizer files."""
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    token_paths = []

    class _RecordingTokenizerHolder:
        @staticmethod
        def get(model_path: str):
            token_paths.append(model_path)
            return _DummyTokenizer(model_path)

    monkeypatch.setattr(tmod, "_TokenizerHolder", _RecordingTokenizerHolder)
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])

    model = _DummyModel()
    model._source_model_id = "Qwen/Qwen3-ASR-1.7B"
    model._resolved_model_path = "/models/qwen3-asr-1.7b"
    _ = transcribe(np.zeros(3200, dtype=np.float32), model=model)
    assert token_paths == ["/models/qwen3-asr-1.7b"]

    del model._resolved_model_path
    token_paths.clear()
    _ = transcribe(np.zeros(3200, dtype=np.float32), model=model)
    assert token_paths == ["Qwen/Qwen3-ASR-1.7B"]


def test_transcribe_canonicalizes_forced_language(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    tokenizer = _RecordingLanguageTokenizer("repo/a")

    class _RecordingTokenizerHolder:
        @staticmethod
        def get(model_path: str):
            return tokenizer

    monkeypatch.setattr(tmod, "_TokenizerHolder", _RecordingTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])
    monkeypatch.setattr(
        tmod,
        "parse_asr_output",
        lambda raw, user_language=None: (user_language or "unknown", "hallo welt"),
    )

    result = transcribe(np.zeros(3200, dtype=np.float32), language="de_de")

    assert tokenizer.languages == ["German"]
    assert result.language == "German"
    assert result.text == "hallo welt"


def test_transcribe_passes_context_to_tokenizer(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    tokenizer = _RecordingLanguageTokenizer("repo/a")

    class _RecordingTokenizerHolder:
        @staticmethod
        def get(model_path: str):
            return tokenizer

    monkeypatch.setattr(tmod, "_TokenizerHolder", _RecordingTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])

    result = transcribe(np.zeros(3200, dtype=np.float32), context="交易 停滞")

    assert tokenizer.contexts == ["交易 停滞"]
    assert result.text == "hello world"


def test_transcribe_default_context_is_empty(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    tokenizer = _RecordingLanguageTokenizer("repo/a")

    class _RecordingTokenizerHolder:
        @staticmethod
        def get(model_path: str):
            return tokenizer

    monkeypatch.setattr(tmod, "_TokenizerHolder", _RecordingTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])

    transcribe(np.zeros(3200, dtype=np.float32))

    assert tokenizer.contexts == [""]


def test_transcribe_batch_per_audio_context(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    tokenizer = _RecordingLanguageTokenizer("repo/a")

    class _RecordingTokenizerHolder:
        @staticmethod
        def get(model_path: str):
            return tokenizer

    monkeypatch.setattr(tmod, "_TokenizerHolder", _RecordingTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])

    results = transcribe_batch(
        [np.zeros(3200, dtype=np.float32), np.zeros(3200, dtype=np.float32)],
        context=["ctx_a", "ctx_b"],
    )

    assert len(results) == 2
    assert tokenizer.contexts == ["ctx_a", "ctx_b"]


def test_transcribe_batch_broadcasts_single_context(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    tokenizer = _RecordingLanguageTokenizer("repo/a")

    class _RecordingTokenizerHolder:
        @staticmethod
        def get(model_path: str):
            return tokenizer

    monkeypatch.setattr(tmod, "_TokenizerHolder", _RecordingTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])

    results = transcribe_batch(
        [np.zeros(3200, dtype=np.float32), np.zeros(3200, dtype=np.float32)],
        context="shared_ctx",
    )

    assert len(results) == 2
    assert tokenizer.contexts == ["shared_ctx", "shared_ctx"]


def test_transcribe_batch_context_length_mismatch():
    import pytest

    with pytest.raises(ValueError, match="context list length"):
        transcribe_batch(
            [np.zeros(3200, dtype=np.float32)],
            context=["a", "b"],
        )


def test_transcribe_uses_speculative_path_when_draft_model_is_set(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    get_calls = []

    def _fake_get(path, **kwargs):  # noqa: ANN001
        get_calls.append(path)
        return _DummyModel(), None

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", _fake_get)
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])

    calls = {"spec": 0}

    def _fake_speculative(**kwargs):  # noqa: ANN003
        calls["spec"] += 1
        return [10, 11, 12]

    monkeypatch.setattr(tmod, "generate_speculative", _fake_speculative)

    result = transcribe(
        np.zeros(3200, dtype=np.float32),
        model="Qwen/Qwen3-ASR-1.7B",
        draft_model="Qwen/Qwen3-ASR-0.6B",
    )

    assert result.language == "English"
    assert result.text == "hello world"
    assert calls["spec"] == 1
    assert get_calls == ["Qwen/Qwen3-ASR-1.7B", "Qwen/Qwen3-ASR-0.6B"]


def test_to_audio_np_uses_canonical_downmix_for_numpy():
    stereo = np.array([[1.0, 3.0], [5.0, 7.0]], dtype=np.float32)
    out = _to_audio_np(stereo)
    np.testing.assert_allclose(out, np.array([2.0, 6.0], dtype=np.float32), atol=1e-6)


def test_to_audio_np_normalizes_integer_pcm_numpy():
    pcm = np.array([16384, -16384], dtype=np.int16)
    out = _to_audio_np(pcm)
    np.testing.assert_allclose(out, np.array([0.5, -0.5], dtype=np.float32), atol=1e-6)


def test_to_audio_np_uses_numpy_loader_path(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    calls = []

    def _fake_load_audio_np(source, sr):  # noqa: ANN001
        calls.append((type(source).__name__, sr))
        return np.array([0.25, -0.25], dtype=np.float32)

    monkeypatch.setattr(tmod, "load_audio_np", _fake_load_audio_np)
    out = tmod._to_audio_np(np.array([1.0, -1.0], dtype=np.float32))

    np.testing.assert_allclose(out, np.array([0.25, -0.25], dtype=np.float32), atol=1e-6)
    assert calls == [("ndarray", 16000)]


def test_transcribe_warns_on_unknown_forced_language(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])

    with pytest.warns(UserWarning, match="Unsupported language"):
        result = transcribe(np.zeros(3200, dtype=np.float32), language="xx_unsupported")

    assert result.language == "xx_unsupported"


def test_transcribe_does_not_warn_when_language_supported_by_model_config(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    class _ModelWithSupport(_DummyModel):
        config = SimpleNamespace(
            text_config=SimpleNamespace(vocab_size=151936),
            support_languages=["xx-custom"],
        )

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_ModelWithSupport(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = transcribe(np.zeros(3200, dtype=np.float32), language="xx_custom")

    assert result.language == "xx_custom"
    assert not [w for w in records if issubclass(w.category, UserWarning)]


def test_transcribe_can_return_chunk_metadata(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])
    monkeypatch.setattr(
        tmod,
        "split_audio_into_chunks",
        lambda audio, sr: [
            (np.zeros(16000, dtype=np.float32), 0.0),
            (np.zeros(8000, dtype=np.float32), 1.0),
        ],
    )

    texts = iter([("english", "hello"), ("english", "world")])
    monkeypatch.setattr(tmod, "parse_asr_output", lambda raw, user_language=None: next(texts))

    result = transcribe(np.zeros(24000, dtype=np.float32), return_chunks=True)

    assert result.language == "English"
    assert result.text == "hello world"
    assert result.chunks is not None
    assert len(result.chunks) == 2
    assert result.chunks[0]["start"] == 0.0
    assert result.chunks[0]["end"] == 1.0
    assert result.chunks[1]["end"] == 1.5


def test_transcribe_progress_callback_emits_events(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])
    monkeypatch.setattr(
        tmod,
        "split_audio_into_chunks",
        lambda audio, sr: [
            (np.zeros(16000, dtype=np.float32), 0.0),
            (np.zeros(16000, dtype=np.float32), 1.0),
        ],
    )

    events: list[dict] = []
    result = transcribe(
        np.zeros(32000, dtype=np.float32),
        on_progress=events.append,
    )

    assert result.text == "hello world hello world"
    kinds = [event["event"] for event in events]
    assert "chunks_prepared" in kinds
    assert "chunk_started" in kinds
    assert "chunk_completed" in kinds
    assert kinds[-1] == "completed"
    assert events[-1]["progress"] == 1.0


def test_transcribe_diarize_progress_emits_diarization_event(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])
    monkeypatch.setattr(
        tmod,
        "infer_speaker_turns",
        lambda audio, sr, config: [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": float(len(audio) / sr)}
        ],
    )

    events: list[dict] = []
    _ = transcribe(
        np.zeros(3200, dtype=np.float32),
        diarize=True,
        forced_aligner=_DummyAligner(),
        on_progress=events.append,
    )

    kinds = [event["event"] for event in events]
    assert "diarization_completed" in kinds


def test_transcribe_batch_reuses_loaded_components(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    get_calls = []

    def _fake_get(path, **kwargs):  # noqa: ANN001
        get_calls.append(path)
        return _DummyModel(), None

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", _fake_get)
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])

    outs = transcribe_batch(
        [np.zeros(3200, dtype=np.float32), np.zeros(3200, dtype=np.float32)],
        model="Qwen/Qwen3-ASR-0.6B",
    )

    assert len(outs) == 2
    assert outs[0].text == "hello world"
    assert outs[1].text == "hello world"
    assert get_calls == ["Qwen/Qwen3-ASR-0.6B"]


def test_transcribe_async_wrapper(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    monkeypatch.setattr(tmod, "_TokenizerHolder", _DummyTokenizerHolder)
    monkeypatch.setattr(tmod._ModelHolder, "get", lambda *a, **k: (_DummyModel(), None))
    monkeypatch.setattr(
        tmod._ModelHolder,
        "get_resolved_path",
        lambda path, dtype=mx.float16: path,
    )
    monkeypatch.setattr(
        tmod,
        "compute_features",
        lambda audio: (mx.zeros((1, 128, 100), dtype=mx.float32), mx.array([100], dtype=mx.int32)),
    )
    monkeypatch.setattr(tmod, "generate", lambda **kwargs: [10, 11, 12])

    result = asyncio.run(transcribe_async(np.zeros(3200, dtype=np.float32)))
    assert result.text == "hello world"


@pytest.mark.parametrize("value", [0, -1, True, False, 1.0, "2"])
def test_chunk_batch_size_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="chunk_batch_size"):
        TranscribeOptions(chunk_batch_size=value)


def test_transcribe_batch_empty_still_validates_batch_options():
    assert transcribe_batch([]) == []
    with pytest.raises(ValueError, match="chunk_batch_size"):
        transcribe_batch([], chunk_batch_size=0)
    with pytest.raises(ValueError, match="draft_model"):
        transcribe_batch([], chunk_batch_size=2, draft_model="draft")


def test_chunk_batch_size_rejects_draft_model_before_loading(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")

    def fail_if_loaded(*args, **kwargs):
        raise AssertionError("batch options must be validated before loading")

    monkeypatch.setattr(tmod, "_resolve_runtime_options", fail_if_loaded)
    monkeypatch.setattr(tmod, "_resolve_model_components", fail_if_loaded)
    with pytest.raises(ValueError, match="draft_model"):
        transcribe(
            np.zeros(3200, dtype=np.float32),
            draft_model="Qwen/Qwen3-ASR-0.6B",
            chunk_batch_size=2,
        )


def test_transcribe_batches_chunks_restores_order_and_progress(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    gmod = importlib.import_module("mlx_qwen3_asr.generate")
    model = _BatchMarkerModel()
    tokenizer = _BatchMarkerTokenizer("repo/a")
    aligner = _BatchRecordingAligner()
    clear_calls = []

    class _Holder:
        @staticmethod
        def get(model_path: str):
            return tokenizer

    durations = [12, 9, 10, 11]
    markers = [2, 3, 4, 1]
    chunks = []
    offset = 0.0
    for duration, marker in zip(durations, markers, strict=True):
        samples = duration * tmod.SAMPLE_RATE
        chunks.append((np.full(samples, marker, dtype=np.float32), offset))
        offset += duration

    feature_lengths = []

    def fake_features(audio):
        feature_lengths.append(len(audio))
        marker = float(audio[0])
        frames = 100 + int(marker)
        return (
            mx.full((1, 128, frames), marker, dtype=mx.float32),
            mx.array([frames], dtype=mx.int32),
        )

    batches = []

    def fake_generate_batch(**kwargs):
        audio = np.array(kwargs["audio_features"], dtype=np.float32)
        configs = kwargs["configs"]
        row_markers = [
            int(round(float(audio[row, 0, 0]))) for row in range(audio.shape[0])
        ]
        batches.append(
            (
                tuple(kwargs["input_ids"].shape),
                tuple(kwargs["position_ids"].shape),
                row_markers,
                [config.max_new_tokens for config in configs],
                kwargs["prompt_lengths"],
            )
        )
        return [
            gmod.GenerationResult(
                tokens=[row_markers[row]],
                finish_reason=gmod.FINISH_REASON_EOS,
                generated_tokens=1,
                max_new_tokens=configs[row].max_new_tokens,
            )
            for row in range(audio.shape[0])
        ]

    monkeypatch.setattr(tmod, "_TokenizerHolder", _Holder)
    monkeypatch.setattr(tmod, "compute_features", fake_features)
    monkeypatch.setattr(tmod, "split_audio_into_chunks", lambda audio, sr: chunks)
    monkeypatch.setattr(tmod, "generate_batch", fake_generate_batch)
    monkeypatch.setattr(tmod, "_clear_mlx_cache", lambda: clear_calls.append("clear"))

    events = []
    result = transcribe(
        np.zeros(sum(durations) * tmod.SAMPLE_RATE, dtype=np.float32),
        model=model,
        return_timestamps=True,
        forced_aligner=aligner,
        return_chunks=True,
        chunk_batch_size=2,
        on_progress=events.append,
    )

    assert feature_lengths == [144000, 160000, 192000, 176000]
    assert model.audio_tower_calls == [
        ((2, 128, 104), [103, 104]),
        ((2, 128, 102), [102, 101]),
    ]
    assert batches == [
        ((2, 6), (2, 3, 6), [3, 4], [140, 152], [5, 6]),
        ((2, 4), (2, 3, 4), [2, 1], [176, 164], [4, 3]),
    ]
    assert aligner.calls == [
        (144000, "text3", "Japanese"),
        (160000, "text4", "Chinese"),
        (192000, "text2", "English"),
        (176000, "text1", "Chinese"),
    ]
    assert clear_calls == ["clear", "clear"]
    assert result.language == "English"
    assert result.text == "text2 text3 text4 text1"
    assert result.chunks is not None
    assert [item["text"] for item in result.chunks] == [
        "text2",
        "text3",
        "text4",
        "text1",
    ]
    assert [item["chunk_index"] for item in result.chunks] == [0, 1, 2, 3]
    assert [item["start"] for item in result.chunks] == [0.0, 12.0, 21.0, 31.0]
    assert [item["end"] for item in result.chunks] == [12.0, 21.0, 31.0, 42.0]
    assert result.segments is not None
    assert [item["text"] for item in result.segments] == [
        "text2",
        "text3",
        "text4",
        "text1",
    ]
    assert [item["start"] for item in result.segments] == [0.1, 12.1, 21.1, 31.1]
    assert [item["end"] for item in result.segments] == [0.4, 12.4, 21.4, 31.4]

    started = [event for event in events if event["event"] == "chunk_started"]
    completed = [event for event in events if event["event"] == "chunk_completed"]
    assert [event["chunk_index"] for event in started] == [2, 3, 1, 4]
    assert [event["chunk_index"] for event in completed] == [2, 3, 1, 4]
    assert [event["processed_audio_sec"] for event in completed] == [
        9.0,
        19.0,
        31.0,
        42.0,
    ]
    progress = [event["progress"] for event in completed]
    assert progress == pytest.approx([9 / 42, 19 / 42, 31 / 42, 1.0])
    assert events[-1]["event"] == "completed"
    assert events[-1]["progress"] == 1.0


def test_transcribe_batch_odd_tail_uses_smaller_group(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    gmod = importlib.import_module("mlx_qwen3_asr.generate")
    model = _BatchMarkerModel()
    tokenizer = _BatchMarkerTokenizer("repo/a")

    class _Holder:
        @staticmethod
        def get(model_path: str):
            return tokenizer

    def fake_features(audio):
        marker = float(audio[0])
        return (
            mx.full((1, 128, 100), marker, dtype=mx.float32),
            mx.array([100], dtype=mx.int32),
        )

    batch_sizes = []

    def fake_generate_batch(**kwargs):
        audio = np.array(kwargs["audio_features"], dtype=np.float32)
        batch_sizes.append(audio.shape[0])
        markers = [
            int(round(float(audio[row, 0, 0]))) for row in range(audio.shape[0])
        ]
        return [
            gmod.GenerationResult(
                tokens=[markers[row]],
                finish_reason=gmod.FINISH_REASON_EOS,
                generated_tokens=1,
                max_new_tokens=kwargs["configs"][row].max_new_tokens,
            )
            for row in range(audio.shape[0])
        ]

    chunks = [
        (np.full(tmod.SAMPLE_RATE, 2, dtype=np.float32), 0.0),
        (np.full(2 * tmod.SAMPLE_RATE, 3, dtype=np.float32), 1.0),
        (np.full(3 * tmod.SAMPLE_RATE, 4, dtype=np.float32), 3.0),
    ]
    monkeypatch.setattr(tmod, "_TokenizerHolder", _Holder)
    monkeypatch.setattr(tmod, "compute_features", fake_features)
    monkeypatch.setattr(tmod, "split_audio_into_chunks", lambda audio, sr: chunks)
    monkeypatch.setattr(tmod, "generate_batch", fake_generate_batch)

    result = transcribe(
        np.zeros(6 * tmod.SAMPLE_RATE, dtype=np.float32),
        model=model,
        chunk_batch_size=2,
    )

    assert batch_sizes == [2, 1]
    assert result.text == "text2 text3 text4"


def test_transcribe_batch_diarize_aligns_without_timestamps(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    gmod = importlib.import_module("mlx_qwen3_asr.generate")
    model = _BatchMarkerModel()
    tokenizer = _BatchMarkerTokenizer("repo/a")
    aligner = _BatchRecordingAligner()

    class _Holder:
        @staticmethod
        def get(model_path: str):
            return tokenizer

    def fake_features(audio):
        marker = float(audio[0])
        frames = 100 + int(marker)
        return (
            mx.full((1, 128, frames), marker, dtype=mx.float32),
            mx.array([frames], dtype=mx.int32),
        )

    def fake_generate_batch(**kwargs):
        audio = np.array(kwargs["audio_features"], dtype=np.float32)
        markers = [
            int(round(float(audio[row, 0, 0]))) for row in range(audio.shape[0])
        ]
        return [
            gmod.GenerationResult(
                tokens=[markers[row]],
                finish_reason=gmod.FINISH_REASON_EOS,
                generated_tokens=1,
                max_new_tokens=kwargs["configs"][row].max_new_tokens,
            )
            for row in range(audio.shape[0])
        ]

    chunks = [
        (np.full(tmod.SAMPLE_RATE, 1, dtype=np.float32), 0.0),
        (np.full(tmod.SAMPLE_RATE, 2, dtype=np.float32), 1.0),
    ]
    monkeypatch.setattr(tmod, "_TokenizerHolder", _Holder)
    monkeypatch.setattr(tmod, "compute_features", fake_features)
    monkeypatch.setattr(tmod, "split_audio_into_chunks", lambda audio, sr: chunks)
    monkeypatch.setattr(tmod, "generate_batch", fake_generate_batch)
    monkeypatch.setattr(
        tmod,
        "infer_speaker_turns",
        lambda audio, sr, config: [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": 2.0}
        ],
    )

    result = transcribe(
        np.zeros(2 * tmod.SAMPLE_RATE, dtype=np.float32),
        model=model,
        diarize=True,
        forced_aligner=aligner,
        chunk_batch_size=2,
    )

    assert aligner.calls == [
        (tmod.SAMPLE_RATE, "text1", "Chinese"),
        (tmod.SAMPLE_RATE, "text2", "English"),
    ]
    assert result.segments is None
    assert result.speaker_segments is not None
    assert result.speaker_segments[0]["speaker"] == "SPEAKER_00"
    assert result.speaker_segments[0]["text"] == "text1text2"


def test_transcribe_batch_aggregates_mixed_finish_reasons(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    gmod = importlib.import_module("mlx_qwen3_asr.generate")
    model = _BatchMarkerModel()
    tokenizer = _BatchMarkerTokenizer("repo/a")

    class _Holder:
        @staticmethod
        def get(model_path: str):
            return tokenizer

    def fake_features(audio):
        marker = float(audio[0])
        frames = 100 + int(marker)
        return (
            mx.full((1, 128, frames), marker, dtype=mx.float32),
            mx.array([frames], dtype=mx.int32),
        )

    def fake_generate_batch(**kwargs):
        audio = np.array(kwargs["audio_features"], dtype=np.float32)
        markers = [
            int(round(float(audio[row, 0, 0]))) for row in range(audio.shape[0])
        ]
        return [
            gmod.GenerationResult(
                tokens=[markers[row]],
                finish_reason=(
                    gmod.FINISH_REASON_LENGTH
                    if markers[row] == 2
                    else gmod.FINISH_REASON_EOS
                ),
                generated_tokens=1,
                max_new_tokens=1,
            )
            for row in range(audio.shape[0])
        ]

    chunks = [
        (np.full(tmod.SAMPLE_RATE, 1, dtype=np.float32), 0.0),
        (np.full(tmod.SAMPLE_RATE, 2, dtype=np.float32), 1.0),
        (np.full(tmod.SAMPLE_RATE, 3, dtype=np.float32), 2.0),
    ]
    monkeypatch.setattr(tmod, "_TokenizerHolder", _Holder)
    monkeypatch.setattr(tmod, "compute_features", fake_features)
    monkeypatch.setattr(tmod, "split_audio_into_chunks", lambda audio, sr: chunks)
    monkeypatch.setattr(tmod, "generate_batch", fake_generate_batch)

    result = transcribe(
        np.zeros(3 * tmod.SAMPLE_RATE, dtype=np.float32),
        model=model,
        max_new_tokens=1,
        return_chunks=True,
        chunk_batch_size=2,
    )

    assert result.finish_reason == gmod.FINISH_REASON_LENGTH
    assert result.truncated is True
    assert result.chunks is not None
    assert [item["finish_reason"] for item in result.chunks] == [
        gmod.FINISH_REASON_EOS,
        gmod.FINISH_REASON_LENGTH,
        gmod.FINISH_REASON_EOS,
    ]
    assert [item["truncated"] for item in result.chunks] == [False, True, False]


def test_transcribe_batch_forwards_chunk_batch_size(monkeypatch):
    tmod = importlib.import_module("mlx_qwen3_asr.transcribe")
    tokenizer = _BatchMarkerTokenizer("repo/a")

    class _Holder:
        @staticmethod
        def get(model_path: str):
            return tokenizer

    seen = []

    def fake_loaded(**kwargs):
        seen.append(kwargs["options"].chunk_batch_size)
        return tmod.TranscriptionResult(text="ok", language="English")

    monkeypatch.setattr(tmod, "_TokenizerHolder", _Holder)
    monkeypatch.setattr(tmod, "_transcribe_loaded_components", fake_loaded)

    results = transcribe_batch(
        [np.zeros(160, dtype=np.float32)],
        model=_BatchMarkerModel(),
        chunk_batch_size=3,
    )

    assert len(results) == 1
    assert seen == [3]


def test_every_public_entry_point_exposes_all_transcribe_options():
    """Every `TranscribeOptions` field must be a parameter of each explicit entry
    point, and the async wrappers must forward arbitrary keyword arguments.

    A wrapper missing a parameter does not raise; it silently drops the option
    and the caller gets the default. `dtype` is deliberately absent from the
    Session methods: the session owns the model and its dtype.
    """
    import dataclasses
    import inspect

    from mlx_qwen3_asr.session import Session
    from mlx_qwen3_asr.transcribe import (
        TranscribeOptions,
        transcribe,
        transcribe_async,
        transcribe_batch,
        transcribe_batch_async,
    )

    fields = {f.name for f in dataclasses.fields(TranscribeOptions)}
    for func, expected in [
        (transcribe, fields),
        (transcribe_batch, fields),
        (Session.transcribe, fields - {"dtype"}),
    ]:
        params = inspect.signature(func).parameters
        missing = expected - set(params)
        assert not missing, f"{func.__qualname__} does not expose {sorted(missing)}"
        inspect.signature(func).bind(
            *(("dummy.wav",) if func is not Session.transcribe else (None, "dummy.wav")),
            **{name: getattr(TranscribeOptions(), name) for name in expected},
        )

    for func in (transcribe_async, transcribe_batch_async, Session.transcribe_async):
        kinds = {p.kind for p in inspect.signature(func).parameters.values()}
        assert inspect.Parameter.VAR_KEYWORD in kinds, f"{func.__qualname__} must forward **kwargs"
