"""Speech-region utilities shared by the transcription backends."""

from collections.abc import Iterable
from typing import Any, Protocol


class SpeechSegment(Protocol):
    """The parts of a sherpa-onnx VAD segment this module reads."""

    start: float
    end: float


def speech_segments_to_regions(
    segments: Iterable[SpeechSegment],
    sample_rate: int,
    audio_length: int,
    padding_s: float = 0.25,
) -> list[tuple[int, int]]:
    """Convert sherpa VAD speech segments to padded sample ranges."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if audio_length < 0:
        raise ValueError("audio_length must be non-negative")
    if padding_s < 0:
        raise ValueError("padding_s must be non-negative")

    padding_samples = round(padding_s * sample_rate)
    regions: list[tuple[int, int]] = []
    for segment in segments:
        # sherpa-onnx SpeechSegment.start is an input-sample index, not seconds.
        start = round(float(segment.start))
        samples = getattr(segment, "samples", None)
        if samples is not None:
            end = start + len(samples)
        else:
            end = round(float(segment.end) * sample_rate)
        start = max(0, start - padding_samples)
        end = min(audio_length, end + padding_samples)
        if end <= start:
            continue
        if regions and start <= regions[-1][1]:
            regions[-1] = (regions[-1][0], max(regions[-1][1], end))
        else:
            regions.append((start, end))
    return regions


def vad_model_config(
    sherpa_onnx: Any,
    model_path: str,
    *,
    threshold: float,
    min_silence_duration: float,
    min_speech_duration: float,
    max_speech_duration: float,
    window_size: int,
    provider: str,
    num_threads: int,
) -> Any:
    """Build a sherpa-onnx Silero VAD configuration."""
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = model_path
    config.silero_vad.threshold = threshold
    config.silero_vad.min_silence_duration = min_silence_duration
    config.silero_vad.min_speech_duration = min_speech_duration
    config.silero_vad.max_speech_duration = max_speech_duration
    config.silero_vad.window_size = window_size
    config.sample_rate = 16000
    config.num_threads = num_threads
    config.provider = provider
    return config


# Silero VAD (v4, 16 kHz branch) consumes fixed 512-sample windows and
# carries LSTM state between them.
SILERO_WINDOW_SAMPLES = 512
SILERO_SAMPLE_RATE = 16000


def probabilities_to_regions(
    probabilities: Iterable[float],
    *,
    audio_length: int,
    sample_rate: int = SILERO_SAMPLE_RATE,
    window_samples: int = SILERO_WINDOW_SAMPLES,
    threshold: float = 0.5,
    min_silence_s: float = 0.3,
    min_speech_s: float = 0.1,
    padding_s: float = 0.3,
) -> list[tuple[int, int]]:
    """Turn per-window speech probabilities into padded sample ranges.

    A region starts at the first window at or above ``threshold`` and
    ends once the probability stays below ``threshold - 0.15`` (the
    hysteresis Silero's own post-processing uses) for
    ``min_silence_s``. Regions shorter than ``min_speech_s`` are
    dropped as blips, then every region grows by ``padding_s`` on both
    sides so quiet onsets, fillers and word tails are not clipped;
    overlapping padded regions merge.
    """
    _validate_region_arguments(
        sample_rate=sample_rate,
        window_samples=window_samples,
        audio_length=audio_length,
        threshold=threshold,
        durations=(min_silence_s, min_speech_s, padding_s),
    )

    window_s = window_samples / sample_rate
    min_silence_windows = max(1, round(min_silence_s / window_s))
    end_threshold = max(0.0, threshold - 0.15)
    regions: list[tuple[int, int]] = []
    speech_start: int | None = None
    silence_windows = 0
    last_window = -1
    for index, probability in enumerate(probabilities):
        last_window = index
        if speech_start is None:
            if probability >= threshold:
                speech_start = index
                silence_windows = 0
            continue
        if probability < end_threshold:
            silence_windows += 1
            if silence_windows >= min_silence_windows:
                end_window = index - silence_windows + 1
                regions.append((speech_start, end_window))
                speech_start = None
                silence_windows = 0
        else:
            silence_windows = 0
    if speech_start is not None:
        regions.append((speech_start, last_window + 1))

    return _pad_and_merge_regions(
        regions,
        audio_length=audio_length,
        window_samples=window_samples,
        min_speech_samples=round(min_speech_s * sample_rate),
        padding_samples=round(padding_s * sample_rate),
    )


def _validate_region_arguments(
    *,
    sample_rate: int,
    window_samples: int,
    audio_length: int,
    threshold: float,
    durations: tuple[float, ...],
) -> None:
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if window_samples <= 0:
        raise ValueError("window_samples must be positive")
    if audio_length < 0:
        raise ValueError("audio_length must be non-negative")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    if any(duration < 0 for duration in durations):
        raise ValueError("durations must be non-negative")


def _pad_and_merge_regions(
    regions: list[tuple[int, int]],
    *,
    audio_length: int,
    window_samples: int,
    min_speech_samples: int,
    padding_samples: int,
) -> list[tuple[int, int]]:
    padded: list[tuple[int, int]] = []
    for start_window, end_window in regions:
        start = start_window * window_samples
        end = min(end_window * window_samples, audio_length)
        if end - start < min_speech_samples:
            continue
        start = max(0, start - padding_samples)
        end = min(audio_length, end + padding_samples)
        if end <= start:
            continue
        if padded and start <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], end))
        else:
            padded.append((start, end))
    return padded


def pack_regions_into_windows(
    regions: Iterable[tuple[int, int]],
    *,
    max_window_samples: int,
    max_gap_samples: int,
) -> list[tuple[int, int]]:
    """Bundle speech regions into contiguous windows for inference.

    Adjacent regions join one window (silence between them included)
    while the gap stays within ``max_gap_samples`` and the window
    within ``max_window_samples``; longer silences are skipped
    entirely, which is where the compute saving comes from. Keeping
    short pauses inside the window preserves the acoustic context the
    ASR model expects around each utterance. A single region longer
    than the window limit is passed through as-is for the caller to
    split at quiet points.
    """
    if max_window_samples <= 0:
        raise ValueError("max_window_samples must be positive")
    if max_gap_samples < 0:
        raise ValueError("max_gap_samples must be non-negative")
    windows: list[tuple[int, int]] = []
    for start, end in regions:
        if end <= start:
            continue
        if windows:
            window_start, window_end = windows[-1]
            gap = start - window_end
            if gap <= max_gap_samples and end - window_start <= max_window_samples:
                windows[-1] = (window_start, max(window_end, end))
                continue
        windows.append((start, end))
    return windows


class SileroVadDetector:
    """Speech-region detection with the Silero VAD ONNX graph.

    Runs on onnxruntime (already a core dependency), so backends that
    do not install sherpa-onnx can still skip silence. The model file
    is the same pinned download the SenseVoice backend uses; see
    ``model_manager.VadModelManager``.
    """

    def __init__(
        self,
        model_path: str,
        *,
        threshold: float = 0.5,
        min_silence_s: float = 0.3,
        min_speech_s: float = 0.1,
        padding_s: float = 0.3,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as error:  # pragma: no cover - core dependency
            raise RuntimeError(
                "Silero VAD requires onnxruntime (a core dependency); "
                "reinstall the package to restore it"
            ) from error
        options = ort.SessionOptions()
        # One thread: the graph is tiny and runs window by window, so
        # extra threads only contend with the ASR sessions.
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            model_path, sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._threshold = threshold
        self._min_silence_s = min_silence_s
        self._min_speech_s = min_speech_s
        self._padding_s = padding_s

    def speech_probabilities(self, audio: Any) -> list[float]:
        """One speech probability per 512-sample window of 16 kHz audio."""
        import numpy as np

        samples = np.asarray(audio, dtype=np.float32)
        state_h = np.zeros((2, 1, 64), dtype=np.float32)
        state_c = np.zeros((2, 1, 64), dtype=np.float32)
        probabilities: list[float] = []
        for start in range(0, len(samples), SILERO_WINDOW_SAMPLES):
            chunk = samples[start : start + SILERO_WINDOW_SAMPLES]
            if len(chunk) < SILERO_WINDOW_SAMPLES:
                chunk = np.pad(chunk, (0, SILERO_WINDOW_SAMPLES - len(chunk)))
            probability, state_h, state_c = self._session.run(
                None, {"x": chunk[None, :], "h": state_h, "c": state_c}
            )
            probabilities.append(float(probability[0, 0]))
        return probabilities

    def __call__(self, audio: Any) -> list[tuple[int, int]]:
        """Padded speech regions as (start, end) sample ranges."""
        return probabilities_to_regions(
            self.speech_probabilities(audio),
            audio_length=len(audio),
            threshold=self._threshold,
            min_silence_s=self._min_silence_s,
            min_speech_s=self._min_speech_s,
            padding_s=self._padding_s,
        )
