"""Silero VAD post-processing tests (pure logic, no model file)."""

import pytest

from podcastpreprocessor.vad import (
    pack_regions_into_windows,
    probabilities_to_regions,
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

    from podcastpreprocessor.vad import SileroVadDetector

    class FakeSession:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, _outputs: object, inputs: dict) -> list:  # type: ignore[type-arg]
            self.calls += 1
            assert inputs["x"].shape == (1, WINDOW)
            loud = float(abs(inputs["x"]).max()) > 0.1
            probability = np.array([[0.9 if loud else 0.0]], dtype=np.float32)
            return [probability, inputs["h"], inputs["c"]]

    detector = object.__new__(SileroVadDetector)
    detector._session = FakeSession()  # type: ignore[attr-defined]
    detector._threshold = 0.5  # type: ignore[attr-defined]
    detector._min_silence_s = 0.1  # type: ignore[attr-defined]
    detector._min_speech_s = 0.1  # type: ignore[attr-defined]
    detector._padding_s = 0.0  # type: ignore[attr-defined]

    audio = np.zeros(WINDOW * 40, dtype=np.float32)
    audio[WINDOW * 10 : WINDOW * 30] = 0.5
    assert detector(audio) == [(WINDOW * 10, WINDOW * 30)]
    # A trailing partial window is zero-padded, not dropped.
    assert len(detector.speech_probabilities(audio[: WINDOW + 100])) == 2
