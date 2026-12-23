"""Silero VAD post-processing tests (pure logic, no model file)."""

from pathlib import Path

import numpy as np
import pytest

from podcastpreprocessor.vad import (
    VadResult,
    VadService,
    decide_silence_skip,
    pack_regions_into_windows,
    probabilities_to_regions,
    resolve_vad_mode,
)

WINDOW = 512  # samples per probability at 16 kHz (32 ms)


def _regions(probabilities: list[float], **kwargs: object) -> list[tuple[int, int]]:
    return probabilities_to_regions(
        probabilities,
        audio_length=len(probabilities) * WINDOW,
        **kwargs,  # type: ignore[arg-type]
    )


def test_regions_start_at_threshold_and_end_after_min_silence() -> None:
    # 10 silent, 20 speech, then silence: region ends where the
    # sustained silence began, not where it was confirmed.
    probabilities = [0.1] * 10 + [0.9] * 20 + [0.1] * 20
    regions = _regions(probabilities, padding_s=0.0, min_silence_s=0.3)
    assert regions == [(10 * WINDOW, 30 * WINDOW)]


def test_regions_use_hysteresis_below_threshold() -> None:
    # Probability between threshold-0.15 and threshold keeps the
    # region open (quiet speech tail), it does not end it.
    probabilities = [0.9] * 10 + [0.4] * 20 + [0.9] * 10 + [0.0] * 20
    regions = _regions(probabilities, padding_s=0.0, min_silence_s=0.3)
    assert regions == [(0, 40 * WINDOW)]


def test_short_silence_inside_speech_does_not_split_region() -> None:
    probabilities = [0.9] * 10 + [0.0] * 3 + [0.9] * 10 + [0.0] * 20
    regions = _regions(probabilities, padding_s=0.0, min_silence_s=0.3)
    assert regions == [(0, 23 * WINDOW)]


def test_blips_shorter_than_min_speech_are_dropped() -> None:
    probabilities = [0.0] * 10 + [0.9] * 2 + [0.0] * 20  # 64 ms blip
    assert _regions(probabilities, padding_s=0.0, min_speech_s=0.1) == []


def test_padding_extends_and_merges_regions() -> None:
    probabilities = [0.0] * 20 + [0.9] * 10 + [0.0] * 10 + [0.9] * 10 + [0.0] * 20
    regions = _regions(probabilities, padding_s=0.32, min_silence_s=0.1)
    # 0.32 s padding = 10 windows each side; the 10-window gap closes.
    assert regions == [(10 * WINDOW, 60 * WINDOW)]


def test_padding_clamps_to_audio_bounds() -> None:
    probabilities = [0.9] * 10 + [0.0] * 20
    regions = _regions(probabilities, padding_s=1.0)
    assert regions == [(0, 30 * WINDOW)]  # clamped to the audio end


def test_silence_only_and_empty_audio_have_no_regions() -> None:
    assert _regions([0.0] * 100) == []
    assert probabilities_to_regions([], audio_length=0) == []


def test_region_open_at_end_of_audio_is_kept() -> None:
    probabilities = [0.0] * 5 + [0.9] * 10
    regions = _regions(probabilities, padding_s=0.0)
    assert regions == [(5 * WINDOW, 15 * WINDOW)]


def test_probabilities_to_regions_validates_arguments() -> None:
    with pytest.raises(ValueError, match="threshold"):
        _regions([0.5], threshold=1.0)
    with pytest.raises(ValueError, match="non-negative"):
        _regions([0.5], padding_s=-0.1)
    with pytest.raises(ValueError, match="sample_rate"):
        probabilities_to_regions([0.5], audio_length=512, sample_rate=0)


def test_pack_bundles_regions_across_short_gaps() -> None:
    regions = [(0, 16000), (32000, 48000), (160000, 176000)]
    windows = pack_regions_into_windows(
        regions, max_window_samples=480000, max_gap_samples=32000
    )
    # First gap (1 s) stays inside the window; the 7 s gap is skipped.
    assert windows == [(0, 48000), (160000, 176000)]


def test_pack_respects_max_window_length() -> None:
    regions = [(0, 400000), (416000, 800000)]
    windows = pack_regions_into_windows(
        regions, max_window_samples=480000, max_gap_samples=32000
    )
    assert windows == [(0, 400000), (416000, 800000)]


def test_pack_passes_long_region_through_for_caller_to_split() -> None:
    windows = pack_regions_into_windows(
        [(0, 960000)], max_window_samples=480000, max_gap_samples=32000
    )
    assert windows == [(0, 960000)]


def test_pack_skips_empty_regions_and_validates() -> None:
    assert pack_regions_into_windows(
        [(100, 100), (0, 16000)],
        max_window_samples=480000,
        max_gap_samples=0,
    ) == [(0, 16000)]
    with pytest.raises(ValueError, match="max_window_samples"):
        pack_regions_into_windows([], max_window_samples=0, max_gap_samples=0)
    with pytest.raises(ValueError, match="max_gap_samples"):
        pack_regions_into_windows([], max_window_samples=1, max_gap_samples=-1)


def test_silero_detector_runs_windows_and_keeps_state() -> None:
    import numpy as np

    from podcastpreprocessor.vad import SileroVadDetector, SileroVadProvider

    class FakeSession:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, _outputs: object, inputs: dict) -> list:  # type: ignore[type-arg]
            self.calls += 1
            assert inputs["x"].shape == (1, WINDOW)
            loud = float(abs(inputs["x"]).max()) > 0.1
            probability = np.array([[0.9 if loud else 0.0]], dtype=np.float32)
            return [probability, inputs["h"], inputs["c"]]

    provider = object.__new__(SileroVadProvider)
    provider._session = FakeSession()  # type: ignore[attr-defined]
    provider.provider_id = "fake:session"
    detector = object.__new__(SileroVadDetector)
    detector._provider = provider  # type: ignore[attr-defined]
    detector._threshold = 0.5  # type: ignore[attr-defined]
    detector._min_silence_s = 0.1  # type: ignore[attr-defined]
    detector._min_speech_s = 0.1  # type: ignore[attr-defined]
    detector._padding_s = 0.0  # type: ignore[attr-defined]

    audio = np.zeros(WINDOW * 40, dtype=np.float32)
    audio[WINDOW * 10 : WINDOW * 30] = 0.5
    assert detector(audio) == [(WINDOW * 10, WINDOW * 30)]
    # A trailing partial window is zero-padded, not dropped.
    assert len(detector.speech_probabilities(audio[: WINDOW + 100])) == 2


# --- VAD layer: VadResult, VadService cache, auto decision ---


def _result(probabilities: list[float]) -> VadResult:
    return VadResult(
        probabilities=np.asarray(probabilities, dtype=np.float32),
        audio_samples=len(probabilities) * WINDOW,
        provider_id="fake:test",
    )


def test_vad_result_regions_speech_ratio_and_probability_at() -> None:
    result = _result([0.0] * 10 + [0.9] * 20 + [0.0] * 20)
    assert result.regions(padding_s=0.0) == [(10 * WINDOW, 30 * WINDOW)]
    assert result.speech_ratio() == pytest.approx(20 / 50)
    assert result.probability_at(15 * WINDOW / 16000) == pytest.approx(0.9)
    assert result.probability_at(9999.0) == pytest.approx(0.0)
    assert result.duration_s == pytest.approx(50 * WINDOW / 16000)


def test_vad_result_silence_regions_are_gaps_between_speech() -> None:
    result = _result([0.0] * 50 + [0.9] * 20 + [0.0] * 50)
    assert result.silence_regions(min_silence_s=0.3) == [
        (0, 50 * WINDOW),
        (70 * WINDOW, 120 * WINDOW),
    ]
    # Short gaps below the minimum are not reported.
    assert result.silence_regions(min_silence_s=3.0) == []


def test_vad_result_probabilities_are_read_only() -> None:
    result = _result([0.5, 0.5])
    with pytest.raises(ValueError, match="read-only"):
        result.probabilities[0] = 0.1


class _CountingProvider:
    provider_id = "fake:counting"
    window_samples = WINDOW
    sample_rate = 16000

    def __init__(self) -> None:
        self.calls = 0

    def probabilities(self, audio: np.ndarray) -> np.ndarray:
        self.calls += 1
        windows = -(-len(audio) // WINDOW)
        return np.full(windows, 0.9, dtype=np.float32)


def test_vad_service_memoizes_and_caches_on_disk(tmp_path: Path) -> None:
    provider = _CountingProvider()
    service = VadService(provider, cache_dir=tmp_path / "vad")
    audio = np.zeros(WINDOW * 10, dtype=np.float32)
    identity = {"path": "a.wav", "size": 1, "mtime_ns": 2, "stream_index": 0}
    first = service.analyze(audio, identity)
    second = service.analyze(audio, identity)
    assert first is second
    assert provider.calls == 1
    # A fresh service reuses the disk cache without running the provider.
    provider2 = _CountingProvider()
    service2 = VadService(provider2, cache_dir=tmp_path / "vad")
    loaded = service2.analyze(audio, identity)
    assert provider2.calls == 0
    assert np.allclose(loaded.probabilities, first.probabilities)
    assert loaded.provider_id == "fake:counting"


def test_vad_service_cache_key_ignores_threshold_but_not_identity(
    tmp_path: Path,
) -> None:
    provider = _CountingProvider()
    service = VadService(provider, cache_dir=tmp_path)
    audio = np.zeros(WINDOW * 4, dtype=np.float32)
    base = {"path": "a.wav", "size": 1, "mtime_ns": 2, "stream_index": 0}
    service.analyze(audio, base)
    # Different stream of the same file is a different source.
    service.analyze(audio, {**base, "stream_index": 1})
    assert provider.calls == 2


def test_vad_service_corrupt_cache_is_a_miss(tmp_path: Path) -> None:
    provider = _CountingProvider()
    service = VadService(provider, cache_dir=tmp_path)
    audio = np.zeros(WINDOW * 4, dtype=np.float32)
    identity = {"path": "a.wav", "size": 1, "mtime_ns": 2, "stream_index": 0}
    service.analyze(audio, identity)
    for entry in tmp_path.glob("*.npz"):
        entry.write_bytes(b"not a zip")
    fresh = VadService(provider, cache_dir=tmp_path)
    result = fresh.analyze(audio, identity)
    assert provider.calls == 2
    assert len(result.probabilities) == 4


def test_vad_service_without_cache_dir_still_memoizes() -> None:
    provider = _CountingProvider()
    service = VadService(provider)
    audio = np.zeros(WINDOW * 2, dtype=np.float32)
    identity = {"path": "a.wav"}
    service.analyze(audio, identity)
    service.analyze(audio, identity)
    assert provider.calls == 1


def test_decide_silence_skip_dense_speech_stays_off() -> None:
    # Speech everywhere: predicted input is the whole audio.
    decision = decide_silence_skip(_result([0.9] * 1000))
    assert not decision.enabled
    assert decision.predicted_ratio == pytest.approx(1.0)
    assert decision.speech_ratio == pytest.approx(1.0)


def test_decide_silence_skip_half_silence_turns_on() -> None:
    # 10 s speech, 20 s silence, 10 s speech (windows of 32 ms).
    windows_per_s = 16000 // WINDOW
    probabilities = (
        [0.9] * (10 * windows_per_s)
        + [0.0] * (20 * windows_per_s)
        + [0.9] * (10 * windows_per_s)
    )
    decision = decide_silence_skip(_result(probabilities), padding_s=0.0)
    assert decision.enabled
    assert decision.predicted_ratio == pytest.approx(0.5, abs=0.02)
    assert decision.saved_s == pytest.approx(20.0, abs=1.0)


def test_decide_silence_skip_absolute_saving_turns_on() -> None:
    # Ratio above the threshold but a very long recording: the
    # absolute saving alone enables skipping.
    windows_per_s = 16000 // WINDOW
    probabilities = [0.9] * (900 * windows_per_s) + [0.0] * (100 * windows_per_s)
    # One trailing silence longer than the gap limit is skipped;
    # predicted ratio is 90% but 100 s saved is below the default
    # 600 s, so use a smaller absolute threshold to exercise the OR.
    decision = decide_silence_skip(
        _result(probabilities), padding_s=0.0, min_saved_s=50.0
    )
    assert decision.predicted_ratio > 0.85
    assert decision.enabled


def test_decide_silence_skip_empty_audio() -> None:
    decision = decide_silence_skip(_result([]))
    assert not decision.enabled
    assert decision.saved_s == 0.0


def test_resolve_vad_mode_backend_explicit_wins() -> None:
    assert resolve_vad_mode("auto", None) == "auto"
    assert resolve_vad_mode("off", True) == "on"
    assert resolve_vad_mode("on", False) == "off"
    assert resolve_vad_mode("auto", False) == "off"
    with pytest.raises(ValueError, match="unknown VAD mode"):
        resolve_vad_mode("sometimes", None)
