"""Tests for mlx_qwen3_asr/generate.py."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_qwen3_asr.generate import (
    FINISH_REASON_EOS,
    FINISH_REASON_LENGTH,
    FINISH_REASON_REPETITION,
    REPETITION_THRESHOLD,
    GenerationConfig,
    _build_decode_positions,
    _detect_repetition,
    _sample,
    generate,
    generate_batch_with_info,
    generate_speculative,
    generate_with_info,
    resolve_max_new_tokens,
)

# ---------------------------------------------------------------------------
# GenerationConfig
# ---------------------------------------------------------------------------


class TestGenerationConfig:
    """Test GenerationConfig defaults."""

    def test_default_max_new_tokens(self):
        cfg = GenerationConfig()
        assert cfg.max_new_tokens == 4096

    def test_default_temperature(self):
        cfg = GenerationConfig()
        assert cfg.temperature == 0.0

    def test_default_eos_token_ids(self):
        cfg = GenerationConfig()
        assert cfg.eos_token_ids == [151643, 151645]

    def test_default_eval_interval(self):
        cfg = GenerationConfig()
        assert cfg.eval_interval == 1

    def test_default_num_draft_tokens(self):
        cfg = GenerationConfig()
        assert cfg.num_draft_tokens == 4


class TestResolveMaxNewTokens:
    """Test duration-aware max token budget resolution."""

    def test_explicit_override_is_preserved(self):
        assert resolve_max_new_tokens(4096, audio_duration_sec=5.0) == 4096

    def test_short_audio_uses_floor(self):
        assert resolve_max_new_tokens(None, audio_duration_sec=5.0) == 128

    def test_thirty_second_chunk_is_duration_scaled(self):
        assert resolve_max_new_tokens(None, audio_duration_sec=30.0) == 392

    def test_long_chunk_is_capped(self):
        assert resolve_max_new_tokens(None, audio_duration_sec=120.0) == 512

    def test_rejects_negative_override(self):
        with pytest.raises(ValueError, match="max_new_tokens"):
            resolve_max_new_tokens(-1, audio_duration_sec=5.0)


# ---------------------------------------------------------------------------
# _detect_repetition
# ---------------------------------------------------------------------------


class TestDetectRepetition:
    """Test _detect_repetition() logic."""

    def test_short_sequence_returns_false(self):
        """Sequences shorter than threshold should return False."""
        tokens = [1, 2, 3, 4, 5]
        assert _detect_repetition(tokens) is False

    def test_no_repetition(self):
        """Varied tokens should not trigger repetition."""
        tokens = list(range(REPETITION_THRESHOLD + 10))
        assert _detect_repetition(tokens) is False

    def test_single_token_repeated(self):
        """A single token repeated >= threshold times should be detected."""
        tokens = [42] * (REPETITION_THRESHOLD + 5)
        assert _detect_repetition(tokens) is True

    def test_single_token_just_at_threshold(self):
        tokens = [42] * REPETITION_THRESHOLD
        assert _detect_repetition(tokens) is True

    def test_single_token_below_threshold(self):
        """Single token repeated fewer than threshold times (but sequence >= threshold).
        Must ensure no pattern detection triggers either."""
        # Use enough varied tokens, then repeat below both single and pattern thresholds.
        # Pattern threshold for len-2 is max(2, 20//2) = 10, so keep repeats < 10.
        varied = list(range(REPETITION_THRESHOLD))
        tokens = varied + [42] * 5  # 5 consecutive repeats, well below 20
        assert _detect_repetition(tokens) is False

    def test_pattern_repetition(self):
        """Pattern of 2+ tokens repeated many times should be detected."""
        pattern = [10, 20]
        # threshold // pattern_len = 20 // 2 = 10, need at least max(2, 10) = 10
        tokens = pattern * 12  # 12 repetitions, length 24 >= 20
        assert _detect_repetition(tokens) is True

    def test_pattern_3_tokens(self):
        """Pattern of 3 tokens repeated enough times."""
        pattern = [10, 20, 30]
        # threshold // 3 = 6 (rounded down), need >= max(2, 6) = 6
        # Use 8 repetitions, length = 24 >= 20
        tokens = pattern * 8
        assert _detect_repetition(tokens) is True

    def test_pattern_not_enough_repeats(self):
        """Pattern repeated fewer times than needed should return False."""
        pattern = [10, 20]
        # Only 3 repetitions, well below threshold
        varied = list(range(100, 120))
        tokens = varied + pattern * 3
        assert _detect_repetition(tokens) is False

    def test_empty_list(self):
        assert _detect_repetition([]) is False

    def test_exactly_threshold_length_no_repetition(self):
        tokens = list(range(REPETITION_THRESHOLD))
        assert _detect_repetition(tokens) is False


# ---------------------------------------------------------------------------
# _sample
# ---------------------------------------------------------------------------


class TestSample:
    """Test _sample() sampling logic."""

    def test_greedy_returns_argmax(self):
        """Temperature 0.0 (greedy) should return the argmax index."""
        logits = mx.array([[[0.1, 0.5, 0.3, 0.9, 0.2]]])
        token = _sample(logits, temperature=0.0)
        assert token == 3  # index of 0.9

    def test_greedy_with_negative_values(self):
        logits = mx.array([[[-10.0, -5.0, -1.0, -0.5, -2.0]]])
        token = _sample(logits, temperature=0.0)
        assert token == 3  # index of -0.5

    def test_greedy_with_2d_input(self):
        """_sample reshapes to 1D, so 2D input should work."""
        logits = mx.array([[0.1, 0.5, 0.9, 0.3]])
        token = _sample(logits, temperature=0.0)
        assert token == 2  # index of 0.9

    def test_temperature_sampling_returns_valid_index(self):
        """Temperature > 0 should return a valid index within vocab size."""
        vocab_size = 100
        logits = mx.random.normal((1, 1, vocab_size))
        token = _sample(logits, temperature=1.0)
        assert 0 <= token < vocab_size

    def test_negative_temperature_acts_as_greedy(self):
        """Negative temperature should act as greedy (temperature <= 0.0)."""
        logits = mx.array([[[0.1, 0.5, 0.9, 0.3]]])
        token = _sample(logits, temperature=-1.0)
        assert token == 2


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


class TestGenerate:
    """Test top-level generate() orchestration."""

    def test_generate_uses_model_prefill_and_step_interfaces(self):
        class _DummyModel:
            def __init__(self):
                self.calls = []
                self.cache_obj = object()

            def create_cache(self, max_seq_len=None):  # noqa: ANN001
                self.calls.append(("create_cache", max_seq_len))
                return self.cache_obj

            def prefill(self, input_ids, audio_features, position_ids, cache):  # noqa: ANN001
                self.calls.append(
                    (
                        "prefill",
                        tuple(input_ids.shape),
                        tuple(audio_features.shape),
                        tuple(position_ids.shape),
                        cache is self.cache_obj,
                    )
                )
                # greedy -> token 1
                return mx.array([[[0.0, 1.0, 0.0]]], dtype=mx.float32)

            def step(self, input_ids, position_ids, cache, *, validate_input_ids=True):  # noqa: ANN001,E501
                self.calls.append(
                    (
                        "step",
                        tuple(input_ids.shape),
                        tuple(position_ids.shape),
                        cache is self.cache_obj,
                    )
                )
                # greedy -> eos token 2
                return mx.array([[[0.0, 0.0, 1.0]]], dtype=mx.float32)

        model = _DummyModel()
        input_ids = mx.array([[10, 20, 30, 40, 50]])
        audio_features = mx.zeros((1, 8, 4))
        position_ids = mx.zeros((1, 3, 5), dtype=mx.int32)
        config = GenerationConfig(max_new_tokens=3, temperature=0.0, eos_token_ids=[2])

        out = generate(
            model=model,
            input_ids=input_ids,
            audio_features=audio_features,
            position_ids=position_ids,
            config=config,
        )

        assert out == [1]
        assert model.calls[0] == ("create_cache", 8)
        assert model.calls[1][0] == "prefill"
        assert model.calls[2][0] == "step"

    def test_generate_with_info_reports_eos(self):
        class _DummyModel:
            def create_cache(self, max_seq_len=None):  # noqa: ANN001
                return object()

            def prefill(self, input_ids, audio_features, position_ids, cache):  # noqa: ANN001
                return mx.array([[[0.0, 1.0, 0.0]]], dtype=mx.float32)

            def step(self, input_ids, position_ids, cache, *, validate_input_ids=True):  # noqa: ANN001,E501
                return mx.array([[[0.0, 0.0, 1.0]]], dtype=mx.float32)

        result = generate_with_info(
            model=_DummyModel(),
            input_ids=mx.array([[1, 2, 3]]),
            audio_features=mx.zeros((1, 2, 4)),
            position_ids=mx.zeros((1, 3, 3), dtype=mx.int32),
            config=GenerationConfig(max_new_tokens=3, temperature=0.0, eos_token_ids=[2]),
        )

        assert result.tokens == [1]
        assert result.finish_reason == FINISH_REASON_EOS
        assert result.truncated is False

    def test_generate_with_info_reports_length_without_eos(self):
        class _DummyModel:
            def create_cache(self, max_seq_len=None):  # noqa: ANN001
                return object()

            def prefill(self, input_ids, audio_features, position_ids, cache):  # noqa: ANN001
                return mx.array([[[0.0, 1.0, 0.0]]], dtype=mx.float32)

            def step(self, input_ids, position_ids, cache, *, validate_input_ids=True):  # noqa: ANN001,E501
                return mx.array([[[0.0, 1.0, 0.0]]], dtype=mx.float32)

        result = generate_with_info(
            model=_DummyModel(),
            input_ids=mx.array([[1, 2, 3]]),
            audio_features=mx.zeros((1, 2, 4)),
            position_ids=mx.zeros((1, 3, 3), dtype=mx.int32),
            config=GenerationConfig(max_new_tokens=3, temperature=0.0, eos_token_ids=[999]),
        )

        assert result.tokens == [1, 1, 1]
        assert result.finish_reason == FINISH_REASON_LENGTH
        assert result.truncated is True

    def test_generate_with_info_reports_repetition_before_length(self):
        class _DummyModel:
            def create_cache(self, max_seq_len=None):  # noqa: ANN001
                return object()

            def prefill(self, input_ids, audio_features, position_ids, cache):  # noqa: ANN001
                return mx.array([[[0.0, 1.0, 0.0]]], dtype=mx.float32)

            def step(self, input_ids, position_ids, cache, *, validate_input_ids=True):  # noqa: ANN001,E501
                return mx.array([[[0.0, 1.0, 0.0]]], dtype=mx.float32)

        result = generate_with_info(
            model=_DummyModel(),
            input_ids=mx.array([[1, 2, 3]]),
            audio_features=mx.zeros((1, 2, 4)),
            position_ids=mx.zeros((1, 3, 3), dtype=mx.int32),
            config=GenerationConfig(
                max_new_tokens=REPETITION_THRESHOLD + 5,
                temperature=0.0,
                eos_token_ids=[999],
            ),
        )

        assert result.finish_reason == FINISH_REASON_REPETITION
        assert result.truncated is False

    def test_generate_with_info_reports_length_when_cap_and_repetition_coincide(self):
        class _DummyModel:
            def create_cache(self, max_seq_len=None):  # noqa: ANN001
                return object()

            def prefill(self, input_ids, audio_features, position_ids, cache):  # noqa: ANN001
                return mx.array([[[0.0, 1.0, 0.0]]], dtype=mx.float32)

            def step(self, input_ids, position_ids, cache, *, validate_input_ids=True):  # noqa: ANN001,E501
                return mx.array([[[0.0, 1.0, 0.0]]], dtype=mx.float32)

        result = generate_with_info(
            model=_DummyModel(),
            input_ids=mx.array([[1, 2, 3]]),
            audio_features=mx.zeros((1, 2, 4)),
            position_ids=mx.zeros((1, 3, 3), dtype=mx.int32),
            config=GenerationConfig(
                max_new_tokens=REPETITION_THRESHOLD,
                temperature=0.0,
                eos_token_ids=[999],
            ),
        )

        assert result.finish_reason == FINISH_REASON_LENGTH
        assert result.truncated is True

    def test_generate_handles_max_new_tokens_one(self):
        class _DummyModel:
            def create_cache(self, max_seq_len=None):  # noqa: ANN001
                return object()

            def prefill(self, input_ids, audio_features, position_ids, cache):  # noqa: ANN001
                return mx.array([[[0.0, 1.0, 0.0]]], dtype=mx.float32)

            def step(self, input_ids, position_ids, cache, *, validate_input_ids=True):  # noqa: ANN001,E501
                raise AssertionError("step() should not be called for max_new_tokens=1")

        model = _DummyModel()
        out = generate(
            model=model,
            input_ids=mx.array([[1, 2, 3]]),
            audio_features=mx.zeros((1, 2, 4)),
            position_ids=mx.zeros((1, 3, 3), dtype=mx.int32),
            config=GenerationConfig(max_new_tokens=1, temperature=0.0, eos_token_ids=[999]),
        )
        assert out == [1]

    def test_generate_handles_max_new_tokens_zero(self):
        class _DummyModel:
            def create_cache(self, max_seq_len=None):  # noqa: ANN001
                raise AssertionError("create_cache() should not be called for max_new_tokens=0")

        model = _DummyModel()
        out = generate(
            model=model,
            input_ids=mx.array([[1, 2, 3]]),
            audio_features=mx.zeros((1, 2, 4)),
            position_ids=mx.zeros((1, 3, 3), dtype=mx.int32),
            config=GenerationConfig(max_new_tokens=0, temperature=0.0),
        )
        assert out == []

    def test_generate_rejects_negative_max_new_tokens(self):
        class _DummyModel:
            pass

        with pytest.raises(ValueError, match="max_new_tokens"):
            generate(
                model=_DummyModel(),
                input_ids=mx.array([[1, 2, 3]]),
                audio_features=mx.zeros((1, 2, 4)),
                position_ids=mx.zeros((1, 3, 3), dtype=mx.int32),
                config=GenerationConfig(max_new_tokens=-1, temperature=0.0),
            )


def _one_hot_logits(tokens: list[int], vocab_size: int = 8) -> mx.array:
    arr = np.zeros((len(tokens), 1, vocab_size), dtype=np.float32)
    for row, token in enumerate(tokens):
        arr[row, 0, token] = 1.0
    return mx.array(arr)


class _BatchDecodeModel:
    def __init__(self, first_tokens: list[int], step_tokens: list[list[int]]):
        self.first_tokens = first_tokens
        self.step_tokens = step_tokens
        self.max_seq_len: int | None = None
        self.prefill_shapes: list[tuple[tuple[int, ...], ...]] = []
        self.last_token_indices: list[list[int] | None] = []
        self.step_inputs: list[list[int]] = []
        self.step_positions: list[list[list[int]]] = []
        self.attention_masks: list[list[list[float]] | None] = []

    def create_cache(self, max_seq_len=None):  # noqa: ANN001
        self.max_seq_len = max_seq_len
        return object()

    def prefill(  # noqa: ANN001
        self,
        input_ids,
        audio_features,
        position_ids,
        cache,
        *,
        last_token_indices=None,
    ):
        self.prefill_shapes.append(
            (
                tuple(input_ids.shape),
                tuple(audio_features.shape),
                tuple(position_ids.shape),
            )
        )
        self.last_token_indices.append(
            None
            if last_token_indices is None
            else np.array(last_token_indices).reshape(-1).tolist()
        )
        return _one_hot_logits(self.first_tokens)

    def step(  # noqa: ANN001,E501
        self,
        input_ids,
        position_ids,
        cache,
        *,
        validate_input_ids=True,
        attention_mask=None,
    ):
        self.step_inputs.append(np.array(input_ids).reshape(-1).tolist())
        batch_size = int(input_ids.shape[0])
        self.step_positions.append(
            np.array(position_ids).reshape(batch_size, 3).tolist()
        )
        self.attention_masks.append(
            None
            if attention_mask is None
            else np.array(attention_mask).reshape(batch_size, -1).tolist()
        )
        return _one_hot_logits(self.step_tokens[len(self.step_inputs) - 1])


class TestGenerateBatch:
    """Test per-row greedy decoding and stop semantics for batches."""

    def test_rows_keep_independent_eos_and_length_stops(self):
        model = _BatchDecodeModel(first_tokens=[1, 3], step_tokens=[[2, 3]])
        results = generate_batch_with_info(
            model=model,
            input_ids=mx.zeros((2, 5), dtype=mx.int32),
            audio_features=mx.zeros((2, 7, 4)),
            position_ids=mx.zeros((2, 3, 5), dtype=mx.int32),
            configs=[
                GenerationConfig(max_new_tokens=4, eos_token_ids=[2]),
                GenerationConfig(max_new_tokens=2, eos_token_ids=[2]),
            ],
        )

        assert [result.tokens for result in results] == [[1], [3, 3]]
        assert [result.finish_reason for result in results] == [
            FINISH_REASON_EOS,
            FINISH_REASON_LENGTH,
        ]
        assert [result.generated_tokens for result in results] == [1, 2]
        assert [result.truncated for result in results] == [False, True]
        assert [result.max_new_tokens for result in results] == [4, 2]
        assert model.max_seq_len == 9
        assert model.prefill_shapes == [((2, 5), (2, 7, 4), (2, 3, 5))]
        assert model.step_inputs == [[1, 3]]

    def test_rows_keep_independent_eos_sets(self):
        model = _BatchDecodeModel(first_tokens=[5, 5], step_tokens=[[5, 5]])
        results = generate_batch_with_info(
            model=model,
            input_ids=mx.zeros((2, 5), dtype=mx.int32),
            audio_features=mx.zeros((2, 7, 4)),
            position_ids=mx.zeros((2, 3, 5), dtype=mx.int32),
            configs=[
                GenerationConfig(max_new_tokens=2, eos_token_ids=[5]),
                GenerationConfig(max_new_tokens=2, eos_token_ids=[6]),
            ],
        )

        assert [result.tokens for result in results] == [[], [5, 5]]
        assert [result.finish_reason for result in results] == [
            FINISH_REASON_EOS,
            FINISH_REASON_LENGTH,
        ]
        assert [result.generated_tokens for result in results] == [0, 2]
        assert model.step_inputs == [[5, 5]]

    def test_all_zero_budgets_skip_the_model(self):
        model = _BatchDecodeModel(first_tokens=[1, 2], step_tokens=[])
        results = generate_batch_with_info(
            model=model,
            input_ids=mx.zeros((2, 5), dtype=mx.int32),
            audio_features=mx.zeros((2, 7, 4)),
            position_ids=mx.zeros((2, 3, 5), dtype=mx.int32),
            configs=[GenerationConfig(max_new_tokens=0) for _ in range(2)],
        )

        assert [result.tokens for result in results] == [[], []]
        assert [result.finish_reason for result in results] == [
            FINISH_REASON_LENGTH,
            FINISH_REASON_LENGTH,
        ]
        assert [result.generated_tokens for result in results] == [0, 0]
        assert model.max_seq_len is None
        assert model.prefill_shapes == []

    def test_mixed_zero_budget_leaves_other_rows_running(self):
        model = _BatchDecodeModel(first_tokens=[4, 5], step_tokens=[[4, 6]])
        results = generate_batch_with_info(
            model=model,
            input_ids=mx.zeros((2, 5), dtype=mx.int32),
            audio_features=mx.zeros((2, 7, 4)),
            position_ids=mx.zeros((2, 3, 5), dtype=mx.int32),
            configs=[
                GenerationConfig(max_new_tokens=0, eos_token_ids=[7]),
                GenerationConfig(max_new_tokens=2, eos_token_ids=[7]),
            ],
        )

        assert results[0].tokens == []
        assert results[0].finish_reason == FINISH_REASON_LENGTH
        assert results[0].max_new_tokens == 0
        assert results[1].tokens == [5, 6]
        assert results[1].finish_reason == FINISH_REASON_LENGTH
        assert model.step_inputs == [[0, 5]]

    def test_eos_row_does_not_stop_repeating_row(self):
        steps = [[2, 1]] * (REPETITION_THRESHOLD - 1)
        model = _BatchDecodeModel(first_tokens=[2, 1], step_tokens=steps)
        results = generate_batch_with_info(
            model=model,
            input_ids=mx.zeros((2, 5), dtype=mx.int32),
            audio_features=mx.zeros((2, 7, 4)),
            position_ids=mx.zeros((2, 3, 5), dtype=mx.int32),
            configs=[
                GenerationConfig(max_new_tokens=3, eos_token_ids=[2]),
                GenerationConfig(
                    max_new_tokens=REPETITION_THRESHOLD + 5,
                    eos_token_ids=[2],
                ),
            ],
        )

        assert results[0].tokens == []
        assert results[0].finish_reason == FINISH_REASON_EOS
        assert results[1].tokens == [1] * REPETITION_THRESHOLD
        assert results[1].finish_reason == FINISH_REASON_REPETITION
        assert results[1].truncated is False
        assert len(model.step_inputs) == REPETITION_THRESHOLD - 1

    def test_prompt_padding_uses_row_indices_positions_and_mask(self):
        model = _BatchDecodeModel(first_tokens=[1, 5], step_tokens=[[2, 6]])
        results = generate_batch_with_info(
            model=model,
            input_ids=mx.array([[9, 9, 0, 0], [9, 9, 9, 9]], dtype=mx.int32),
            audio_features=mx.zeros((2, 7, 4)),
            position_ids=mx.array(
                [
                    [[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]],
                    [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]],
                ],
                dtype=mx.int32,
            ),
            configs=[
                GenerationConfig(max_new_tokens=1, eos_token_ids=[7]),
                GenerationConfig(max_new_tokens=2, eos_token_ids=[7]),
            ],
            prompt_lengths=[2, 4],
        )

        assert [result.tokens for result in results] == [[1], [5, 6]]
        assert model.last_token_indices == [[1, 3]]
        assert model.step_inputs == [[1, 5]]
        assert model.step_positions == [[[2, 2, 2], [4, 4, 4]]]
        assert model.attention_masks is not None
        mask = model.attention_masks[0]
        assert mask is not None
        assert mask[0][:2] == [0.0, 0.0]
        assert mask[0][2:4] == [-1e9, -1e9]
        assert mask[0][4] == 0.0
        assert mask[1] == [0.0, 0.0, 0.0, 0.0, 0.0]

    def test_rejects_invalid_prompt_lengths(self):
        model = _BatchDecodeModel(first_tokens=[1, 2], step_tokens=[])
        kwargs = {
            "model": model,
            "input_ids": mx.zeros((2, 5), dtype=mx.int32),
            "audio_features": mx.zeros((2, 7, 4)),
            "position_ids": mx.zeros((2, 3, 5), dtype=mx.int32),
            "configs": [GenerationConfig(max_new_tokens=1) for _ in range(2)],
        }

        with pytest.raises(ValueError, match="prompt_lengths length"):
            generate_batch_with_info(**kwargs, prompt_lengths=[5])
        with pytest.raises(ValueError, match="prompt_lengths must be"):
            generate_batch_with_info(**kwargs, prompt_lengths=[0, 5])
        with pytest.raises(ValueError, match="prompt_lengths must be"):
            generate_batch_with_info(**kwargs, prompt_lengths=[2, 6])

    def test_rejects_invalid_batch_configs(self):
        model = _BatchDecodeModel(first_tokens=[1], step_tokens=[])
        kwargs = {
            "model": model,
            "input_ids": mx.zeros((1, 5), dtype=mx.int32),
            "audio_features": mx.zeros((1, 7, 4)),
            "position_ids": mx.zeros((1, 3, 5), dtype=mx.int32),
        }

        with pytest.raises(ValueError, match="configs length"):
            generate_batch_with_info(**kwargs, configs=[])
        with pytest.raises(ValueError, match="max_new_tokens"):
            generate_batch_with_info(
                **kwargs, configs=[GenerationConfig(max_new_tokens=-1)]
            )
        with pytest.raises(ValueError, match="greedy"):
            generate_batch_with_info(
                **kwargs,
                configs=[GenerationConfig(max_new_tokens=1, temperature=0.1)],
            )
        with pytest.raises(ValueError, match="eval_interval"):
            generate_batch_with_info(
                model=model,
                input_ids=mx.zeros((2, 5), dtype=mx.int32),
                audio_features=mx.zeros((2, 7, 4)),
                position_ids=mx.zeros((2, 3, 5), dtype=mx.int32),
                configs=[
                    GenerationConfig(max_new_tokens=1, eval_interval=1),
                    GenerationConfig(max_new_tokens=1, eval_interval=2),
                ],
            )


class TestBuildDecodePositions:
    def test_returns_empty_tail_for_small_generation(self):
        pos = _build_decode_positions(seq_len=5, max_new_tokens=1, dtype=mx.int32)
        assert tuple(pos.shape) == (1, 3, 0)


class _SpecCache:
    def __init__(self):
        self.offset = 0
        self.trim_calls: list[int] = []

    def trim(self, num_tokens: int):
        self.trim_calls.append(num_tokens)
        self.offset -= num_tokens


class _SpecDummyModel:
    def __init__(self, transitions: dict[int, int], first_token: int, vocab_size: int = 32):
        self.transitions = transitions
        self.first_token = first_token
        self.vocab_size = vocab_size
        self.last_cache: _SpecCache | None = None

    def create_cache(self, max_seq_len=None):  # noqa: ANN001
        self.last_cache = _SpecCache()
        return self.last_cache

    def _logits(self, next_tokens: list[int]) -> mx.array:
        arr = np.full((1, len(next_tokens), self.vocab_size), -1e9, dtype=np.float32)
        for i, tok in enumerate(next_tokens):
            arr[0, i, tok] = 0.0
        return mx.array(arr)

    def prefill(self, input_ids, audio_features, position_ids, cache):  # noqa: ANN001
        cache.offset += int(input_ids.shape[1])
        return self._logits([self.first_token])

    def step(self, input_ids, position_ids, cache, *, validate_input_ids=True):  # noqa: ANN001
        tok = int(np.array(input_ids)[0, 0])
        cache.offset += 1
        return self._logits([self.transitions[tok]])

    def step_many(self, input_ids, position_ids, cache, *, validate_input_ids=True):  # noqa: ANN001,E501
        toks = np.array(input_ids)[0].tolist()
        cache.offset += int(len(toks))
        next_tokens = [self.transitions[int(t)] for t in toks]
        return self._logits(next_tokens)


class _CacheAlignedSpecModel(_SpecDummyModel):
    """Like _SpecDummyModel, but refuses a token whose position != cache length.

    A real KV cache only works when each fed token sits at exactly the next
    position; this double turns any target/draft cache drift into an error.
    """

    def _check(self, position_ids, cache):  # noqa: ANN001
        pos = int(np.array(position_ids)[0, 0, 0])
        if pos != cache.offset:
            raise AssertionError(f"token at position {pos} fed to cache of length {cache.offset}")

    def step(self, input_ids, position_ids, cache, *, validate_input_ids=True):  # noqa: ANN001
        self._check(position_ids, cache)
        return super().step(input_ids, position_ids, cache, validate_input_ids=validate_input_ids)

    def step_many(self, input_ids, position_ids, cache, *, validate_input_ids=True):  # noqa: ANN001,E501
        self._check(position_ids, cache)
        return super().step_many(
            input_ids, position_ids, cache, validate_input_ids=validate_input_ids
        )


class TestGenerateSpeculative:
    def _dummy_inputs(self):
        input_ids = mx.array([[10, 20, 30]])
        audio_features = mx.zeros((1, 2, 4))
        position_ids = mx.zeros((1, 3, 3), dtype=mx.int32)
        return input_ids, audio_features, position_ids

    @pytest.mark.parametrize("agreement", ["all", "none", "partial"])
    def test_draft_cache_stays_aligned_across_rounds(self, agreement):
        """Regression: the draft cache fell one token behind per verify round."""
        target_transitions = {i: i + 1 for i in range(0, 40)}
        if agreement == "all":
            draft_transitions = dict(target_transitions)
        elif agreement == "none":
            draft_transitions = {i: i + 2 for i in range(0, 40)}
        else:
            draft_transitions = {i: (i + 1 if i % 2 else i + 3) for i in range(0, 40)}
        target = _CacheAlignedSpecModel(transitions=target_transitions, first_token=1)
        draft = _CacheAlignedSpecModel(transitions=draft_transitions, first_token=1)
        input_ids, audio_features, position_ids = self._dummy_inputs()
        cfg = GenerationConfig(
            max_new_tokens=20, temperature=0.0, eos_token_ids=[999], num_draft_tokens=3
        )
        speculative = generate_speculative(
            model=target,
            input_ids=input_ids,
            audio_features=audio_features,
            position_ids=position_ids,
            draft_model=draft,
            draft_audio_features=audio_features,
            config=cfg,
        )
        assert speculative == list(range(1, 21))

    def test_matches_greedy_when_target_and_draft_agree(self):
        transitions = {i: i + 1 for i in range(0, 20)}
        target = _SpecDummyModel(transitions=transitions, first_token=1)
        draft = _SpecDummyModel(transitions=transitions, first_token=1)

        input_ids, audio_features, position_ids = self._dummy_inputs()
        cfg = GenerationConfig(
            max_new_tokens=6,
            temperature=0.0,
            eos_token_ids=[999],
            num_draft_tokens=3,
        )

        greedy = generate(
            model=target,
            input_ids=input_ids,
            audio_features=audio_features,
            position_ids=position_ids,
            config=cfg,
        )
        speculative = generate_speculative(
            model=target,
            draft_model=draft,
            input_ids=input_ids,
            audio_features=audio_features,
            draft_audio_features=audio_features,
            position_ids=position_ids,
            config=cfg,
        )

        assert speculative == greedy

    def test_matches_greedy_with_partial_rejections(self):
        target_transitions = {i: i + 1 for i in range(0, 40)}
        draft_transitions = {i: i + 1 for i in range(0, 40)}
        target_transitions[2] = 9  # diverges from draft here
        target_transitions[9] = 4
        target = _SpecDummyModel(transitions=target_transitions, first_token=1)
        draft = _SpecDummyModel(transitions=draft_transitions, first_token=1)

        input_ids, audio_features, position_ids = self._dummy_inputs()
        cfg = GenerationConfig(
            max_new_tokens=7,
            temperature=0.0,
            eos_token_ids=[999],
            num_draft_tokens=3,
        )

        greedy = generate(
            model=target,
            input_ids=input_ids,
            audio_features=audio_features,
            position_ids=position_ids,
            config=cfg,
        )
        speculative = generate_speculative(
            model=target,
            draft_model=draft,
            input_ids=input_ids,
            audio_features=audio_features,
            draft_audio_features=audio_features,
            position_ids=position_ids,
            config=cfg,
        )

        assert speculative == greedy
        assert any(v > 0 for v in target.last_cache.trim_calls)
        # The draft consumes one token fewer per round than the target verifies,
        # so its trims are one smaller; what must match is the resulting length.
        assert target.last_cache.offset == draft.last_cache.offset

    def test_rejects_non_greedy_mode(self):
        transitions = {i: i + 1 for i in range(0, 20)}
        target = _SpecDummyModel(transitions=transitions, first_token=1)
        draft = _SpecDummyModel(transitions=transitions, first_token=1)
        input_ids, audio_features, position_ids = self._dummy_inputs()
        cfg = GenerationConfig(max_new_tokens=4, temperature=0.7)

        with pytest.raises(ValueError, match="greedy mode"):
            generate_speculative(
                model=target,
                draft_model=draft,
                input_ids=input_ids,
                audio_features=audio_features,
                draft_audio_features=audio_features,
                position_ids=position_ids,
                config=cfg,
            )

    def test_handles_max_new_tokens_one(self):
        transitions = {i: i + 1 for i in range(0, 20)}
        target = _SpecDummyModel(transitions=transitions, first_token=1)
        draft = _SpecDummyModel(transitions=transitions, first_token=1)
        input_ids, audio_features, position_ids = self._dummy_inputs()
        cfg = GenerationConfig(max_new_tokens=1, temperature=0.0, eos_token_ids=[999])

        out = generate_speculative(
            model=target,
            draft_model=draft,
            input_ids=input_ids,
            audio_features=audio_features,
            draft_audio_features=audio_features,
            position_ids=position_ids,
            config=cfg,
        )
        assert out == [1]

    def test_handles_max_new_tokens_zero(self):
        transitions = {i: i + 1 for i in range(0, 20)}
        target = _SpecDummyModel(transitions=transitions, first_token=1)
        draft = _SpecDummyModel(transitions=transitions, first_token=1)
        input_ids, audio_features, position_ids = self._dummy_inputs()
        cfg = GenerationConfig(max_new_tokens=0, temperature=0.0, eos_token_ids=[999])

        out = generate_speculative(
            model=target,
            draft_model=draft,
            input_ids=input_ids,
            audio_features=audio_features,
            draft_audio_features=audio_features,
            position_ids=position_ids,
            config=cfg,
        )
        assert out == []

    def test_rejects_negative_max_new_tokens(self):
        transitions = {i: i + 1 for i in range(0, 20)}
        target = _SpecDummyModel(transitions=transitions, first_token=1)
        draft = _SpecDummyModel(transitions=transitions, first_token=1)
        input_ids, audio_features, position_ids = self._dummy_inputs()
        cfg = GenerationConfig(max_new_tokens=-1, temperature=0.0)

        with pytest.raises(ValueError, match="max_new_tokens"):
            generate_speculative(
                model=target,
                draft_model=draft,
                input_ids=input_ids,
                audio_features=audio_features,
                draft_audio_features=audio_features,
                position_ids=position_ids,
                config=cfg,
            )
