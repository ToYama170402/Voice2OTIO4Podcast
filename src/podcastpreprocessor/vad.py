"""Speech-region utilities shared by the transcription backends.

This module is the common VAD layer: a provider turns 16 kHz audio
into one speech probability per 32 ms window, :class:`VadService`
memoizes and disk-caches that probability sequence per source, and
each consumer derives its own regions (threshold, padding, bundling)
from the shared :class:`VadResult`. The layer only reports the
probabilities; whether silence is actually skipped is each
consumer's policy (see :func:`decide_silence_skip`).
"""

import hashlib
import json
import math
import os
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray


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


@dataclass(frozen=True)
class VadResult:
    """Speech probabilities for one source, shared by every consumer.

    ``probabilities[i]`` covers samples
    ``[i * window_samples, (i + 1) * window_samples)`` of the original
    16 kHz audio, so every derived region stays on the original
    timeline. Consumers pick their own threshold and padding through
    :meth:`regions`; the sequence itself is threshold-free, which is
    why it (not the regions) is what gets cached.
    """

    probabilities: NDArray[np.float32]
    window_samples: int = SILERO_WINDOW_SAMPLES
    sample_rate: int = SILERO_SAMPLE_RATE
    audio_samples: int = 0
    provider_id: str = ""

    def __post_init__(self) -> None:
        probabilities = np.asarray(self.probabilities, dtype=np.float32)
        if probabilities.ndim != 1:
            raise ValueError("probabilities must be one-dimensional")
        if self.window_samples <= 0 or self.sample_rate <= 0:
            raise ValueError("window_samples and sample_rate must be positive")
        if self.audio_samples < 0:
            raise ValueError("audio_samples must be non-negative")
        probabilities.setflags(write=False)
        object.__setattr__(self, "probabilities", probabilities)

    @property
    def duration_s(self) -> float:
        return self.audio_samples / self.sample_rate

    def regions(
        self,
        *,
        threshold: float = 0.5,
        min_silence_s: float = 0.3,
        min_speech_s: float = 0.1,
        padding_s: float = 0.3,
    ) -> list[tuple[int, int]]:
        """Padded speech regions as (start, end) sample ranges."""
        return probabilities_to_regions(
            self.probabilities,
            audio_length=self.audio_samples,
            sample_rate=self.sample_rate,
            window_samples=self.window_samples,
            threshold=threshold,
            min_silence_s=min_silence_s,
            min_speech_s=min_speech_s,
            padding_s=padding_s,
        )

    def silence_regions(
        self,
        *,
        threshold: float = 0.5,
        min_silence_s: float = 0.3,
        min_speech_s: float = 0.1,
    ) -> list[tuple[int, int]]:
        """Gaps between speech regions at least ``min_silence_s`` long."""
        speech = self.regions(
            threshold=threshold,
            min_silence_s=min_silence_s,
            min_speech_s=min_speech_s,
            padding_s=0.0,
        )
        minimum = round(min_silence_s * self.sample_rate)
        gaps: list[tuple[int, int]] = []
        cursor = 0
        for start, end in speech:
            if start - cursor >= minimum and start > cursor:
                gaps.append((cursor, start))
            cursor = max(cursor, end)
        if self.audio_samples - cursor >= minimum and cursor < self.audio_samples:
            gaps.append((cursor, self.audio_samples))
        return gaps

    def speech_ratio(self, *, threshold: float = 0.5) -> float:
        """Fraction of windows at or above ``threshold``."""
        if len(self.probabilities) == 0:
            return 0.0
        return float(np.mean(self.probabilities >= threshold))

    def probability_at(self, seconds: float) -> float:
        """Speech probability of the window containing ``seconds``."""
        if len(self.probabilities) == 0:
            return 0.0
        index = int(seconds * self.sample_rate) // self.window_samples
        index = min(max(index, 0), len(self.probabilities) - 1)
        return float(self.probabilities[index])


class VadProvider(Protocol):
    """Turns 16 kHz mono audio into per-window speech probabilities."""

    provider_id: str
    window_samples: int
    sample_rate: int

    def probabilities(self, audio: NDArray[np.float32]) -> NDArray[np.float32]:
        """One speech probability per window of ``audio``."""
        ...


class SileroVadProvider:
    """Silero VAD ONNX graph run directly on onnxruntime.

    onnxruntime is a core dependency, so backends that do not install
    sherpa-onnx can still use the layer. The model file is the same
    pinned download the SenseVoice backend uses; see
    ``model_manager.VadModelManager``.
    """

    window_samples = SILERO_WINDOW_SAMPLES
    sample_rate = SILERO_SAMPLE_RATE

    def __init__(self, model_path: str, *, provider_id: str | None = None) -> None:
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
        if provider_id is None:
            digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
            provider_id = f"silero-vad-onnx:{digest}"
        self.provider_id = provider_id

    def probabilities(self, audio: NDArray[np.float32]) -> NDArray[np.float32]:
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
        return np.asarray(probabilities, dtype=np.float32)


def audio_identity(audio_path: str, stream_index: int = 0) -> dict[str, object]:
    """Identity of one source for cache keys.

    Same convention as the transcript and conversion caches: resolved
    path plus size and mtime, with the stream number for multi-track
    files. Content hashing is skipped for the same reason as there:
    reading a large file just to name it costs more than it saves.
    """
    stat = Path(audio_path).stat()
    return {
        "path": str(Path(audio_path).resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "stream_index": stream_index,
    }


class VadService:
    """Computes each source's probabilities once and shares them.

    Results are memoized for the run and, unless ``cache_dir`` is
    None, stored on disk keyed by the audio identity plus the
    provider identity. Thresholds and padding are deliberately not
    part of the key: regions are re-derived from the cached
    probabilities. Disk writes go to a unique temporary file followed
    by ``os.replace``, so a concurrent run never observes a partial
    file; a corrupt or mismatched entry is a cache miss, not an
    error.
    """

    def __init__(self, provider: VadProvider, cache_dir: Path | None = None) -> None:
        self._provider = provider
        self._cache_dir = cache_dir
        self._memo: dict[str, VadResult] = {}

    @property
    def provider_id(self) -> str:
        return self._provider.provider_id

    def analyze(
        self, audio: NDArray[np.float32], identity: Mapping[str, object]
    ) -> VadResult:
        """Probabilities for ``audio``, from memo, disk, or the provider."""
        samples = np.asarray(audio, dtype=np.float32)
        key = self._cache_key(identity, len(samples))
        memoized = self._memo.get(key)
        if memoized is not None:
            return memoized
        result = self._load(key, len(samples))
        if result is None:
            result = VadResult(
                probabilities=self._provider.probabilities(samples),
                window_samples=self._provider.window_samples,
                sample_rate=self._provider.sample_rate,
                audio_samples=len(samples),
                provider_id=self._provider.provider_id,
            )
            self._store(key, result)
        self._memo[key] = result
        return result

    def _cache_key(self, identity: Mapping[str, object], audio_samples: int) -> str:
        payload = {
            "audio": dict(identity),
            "audio_samples": audio_samples,
            "provider_id": self._provider.provider_id,
            "window_samples": self._provider.window_samples,
            "sample_rate": self._provider.sample_rate,
            "version": 1,
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _load(self, key: str, audio_samples: int) -> VadResult | None:
        if self._cache_dir is None:
            return None
        try:
            with np.load(self._cache_dir / f"{key}.npz", allow_pickle=False) as data:
                probabilities = np.asarray(data["probabilities"], dtype=np.float32)
                meta = json.loads(str(data["meta"]))
        except (OSError, ValueError, KeyError, TypeError):
            return None
        expected_windows = math.ceil(audio_samples / self._provider.window_samples)
        if (
            meta.get("provider_id") != self._provider.provider_id
            or meta.get("window_samples") != self._provider.window_samples
            or meta.get("sample_rate") != self._provider.sample_rate
            or meta.get("audio_samples") != audio_samples
            or len(probabilities) != expected_windows
        ):
            return None
        return VadResult(
            probabilities=probabilities,
            window_samples=self._provider.window_samples,
            sample_rate=self._provider.sample_rate,
            audio_samples=audio_samples,
            provider_id=self._provider.provider_id,
        )

    def _store(self, key: str, result: VadResult) -> None:
        if self._cache_dir is None:
            return
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            meta = json.dumps(
                {
                    "provider_id": result.provider_id,
                    "window_samples": result.window_samples,
                    "sample_rate": result.sample_rate,
                    "audio_samples": result.audio_samples,
                }
            )
            temporary = self._cache_dir / f"{key}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            with temporary.open("wb") as handle:
                np.savez(
                    handle, probabilities=result.probabilities, meta=np.array(meta)
                )
            temporary.replace(self._cache_dir / f"{key}.npz")
        except OSError:
            # A cache that cannot be written only costs a recomputation.
            pass


# Version of the auto-decision policy below. Transcript cache keys
# carry it, so changing the thresholds never reuses a transcript that
# was produced under a different decision rule.
VAD_POLICY_VERSION = 1


@dataclass(frozen=True)
class VadDecision:
    """Whether one consumer skips silence for one source, and why."""

    enabled: bool
    speech_ratio: float
    predicted_ratio: float
    saved_s: float
    policy_version: int = VAD_POLICY_VERSION


def decide_silence_skip(
    result: VadResult,
    *,
    threshold: float = 0.5,
    min_silence_s: float = 0.3,
    min_speech_s: float = 0.1,
    padding_s: float = 0.3,
    max_window_s: float = 30.0,
    max_gap_s: float = 2.0,
    max_predicted_ratio: float = 0.85,
    min_saved_s: float = 600.0,
) -> VadDecision:
    """Decide silence skipping from the predicted input reduction.

    The prediction packs the padded speech regions exactly the way
    the Cohere window planner does, so ``predicted_ratio`` is the
    share of the audio that would still reach the model. Skipping is
    enabled when that share drops to ``max_predicted_ratio`` or when
    the absolute saving reaches ``min_saved_s`` (a long recording can
    be worth skipping even at a modest ratio). The initial values
    come from two measured points: a dense 300 s sample predicted
    91% and skipping cost backchannel dropouts for a 5.5% speedup,
    while a half-silence sample predicted 48% and saved 37% of the
    inference time.
    """
    regions = result.regions(
        threshold=threshold,
        min_silence_s=min_silence_s,
        min_speech_s=min_speech_s,
        padding_s=padding_s,
    )
    windows = pack_regions_into_windows(
        regions,
        max_window_samples=int(max_window_s * result.sample_rate),
        max_gap_samples=int(max_gap_s * result.sample_rate),
    )
    window_samples = sum(end - start for start, end in windows)
    if result.audio_samples == 0:
        return VadDecision(
            enabled=False, speech_ratio=0.0, predicted_ratio=1.0, saved_s=0.0
        )
    predicted_ratio = window_samples / result.audio_samples
    saved_s = (result.audio_samples - window_samples) / result.sample_rate
    return VadDecision(
        enabled=predicted_ratio <= max_predicted_ratio or saved_s >= min_saved_s,
        speech_ratio=result.speech_ratio(threshold=threshold),
        predicted_ratio=predicted_ratio,
        saved_s=saved_s,
    )


def resolve_vad_mode(global_mode: str, backend_explicit: bool | None) -> str:
    """Resolve ``--vad`` against a backend-specific explicit flag.

    An explicit backend flag (``--cohere-vad`` / ``--no-cohere-vad``)
    wins over the global ``--vad`` mode, so existing command lines
    keep their meaning; otherwise the global mode applies.
    """
    if backend_explicit is not None:
        return "on" if backend_explicit else "off"
    if global_mode not in ("auto", "on", "off"):
        raise ValueError(f"unknown VAD mode: {global_mode}")
    return global_mode


class SileroVadDetector:
    """Speech regions from the Silero VAD graph (pre-layer interface).

    Kept for callers that only need regions; new consumers should go
    through :class:`VadService` so probabilities are shared.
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
        self._provider = SileroVadProvider(model_path)
        self._threshold = threshold
        self._min_silence_s = min_silence_s
        self._min_speech_s = min_speech_s
        self._padding_s = padding_s

    def speech_probabilities(self, audio: Any) -> list[float]:
        """One speech probability per 512-sample window of 16 kHz audio."""
        return [float(p) for p in self._provider.probabilities(audio)]

    def __call__(self, audio: Any) -> list[tuple[int, int]]:
        """Padded speech regions as (start, end) sample ranges."""
        result = VadResult(
            probabilities=self._provider.probabilities(audio),
            audio_samples=len(audio),
            provider_id=self._provider.provider_id,
        )
        return result.regions(
            threshold=self._threshold,
            min_silence_s=self._min_silence_s,
            min_speech_s=self._min_speech_s,
            padding_s=self._padding_s,
        )
