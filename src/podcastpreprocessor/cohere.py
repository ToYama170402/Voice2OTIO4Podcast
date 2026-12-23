"""Cohere Transcribe 2 backend (optional, ONNX Runtime).

Cohere Transcribe 2 (CohereLabs/cohere-transcribe-2.0, Apache 2.0) is an
open-weight ASR model whose ``verbatim`` mode keeps fillers and
repetitions that SenseVoice drops, and which emits per-token timestamps
for Japanese. That makes it a good fit for filler slicing: the filler
words are present in the transcript *and* timed.

This backend runs the 450M Nano variant as ONNX graphs on CPU through
onnxruntime (already a core dependency), so no torch is needed. The
graphs are a community int8 build that keeps both word-timestamp heads
(the 80 ms CTC head and the 10 ms word-boundary head); see
``model_manager.CohereModelManager`` for the pinned download. Word times
follow the official processor's algorithm: CTC forced alignment of the
transcript on the timestamp head, refined by the boundary head.

Requires the ``cohere`` extra (onnxruntime>=1.28, tokenizers,
soundfile).

With ``vad`` enabled, Silero VAD first finds the speech regions and
only windows covering them reach the model, so long silences (the
other speaker's turn on a per-speaker track, breaks, ...) do not
occupy the encoder/decoder. Timestamps stay on the original audio
timeline; nothing is time-compressed.
"""

import math
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from .audio_io import prepare_audio
from .model_manager import CohereModelManager, VadModelManager
from .models import AudioInput, RawSegment, WordTimestamp, as_audio_input
from .transcriber import PhaseCallback, ProgressCallback, TranscriptionResult
from .vad import (
    SileroVadProvider,
    VadResult,
    VadService,
    audio_identity,
    pack_regions_into_windows,
)

# Decoder prompt: [▁, <|startofcontext|>, <|startoftranscript|>, <|pnc|>,
# mode, language]. Mode is 221 (<|verbatim|>) or 222 (<|clean|>).
_PROMPT_PREFIX = (13764, 7, 4, 5)
_MODE_IDS = {"verbatim": 221, "clean": 222}
_LANGUAGE_IDS = {
    "ar": 28,
    "de": 76,
    "el": 77,
    "en": 62,
    "es": 169,
    "fr": 69,
    "it": 97,
    "ja": 98,
    "ko": 110,
    "nl": 60,
    "pl": 148,
    "pt": 149,
    "vi": 194,
    "zh": 50,
}
_NO_SPACE_LANGUAGES = {"ja", "zh"}
_EOS_ID = 3
_SPECIAL_ID_LIMIT = 255  # token ids below this are special and not text
_BLANK_ID = 14964  # alignment tokenizer id of "▁", the CTC blank
_SUBSAMPLING = 8  # spectrogram frames per CTC head frame
_HOP_SECONDS = 0.01  # 160-sample hop at 16 kHz
_SAMPLE_RATE = 16000
_MAX_WINDOW_SECONDS = 30.0  # the model takes at most ~35 s per window
_BOUNDARY_WINDOW_FRAMES = 48
_BOUNDARY_PENALTY = 0.05
_BOUNDARY_MIN_DURATION_FRAMES = 6


def _window_separator(previous: str, following: str, language: str) -> str:
    """Word separator to restore between two adjacent windows.

    Each window decodes on its own, so the first word of a window
    loses its leading separator (SentencePiece strips it at the
    start of a sequence) and would join the previous window's last
    word. Languages without word separators never get one, and a
    window starting with punctuation attaches to the previous word.
    """
    if language in _NO_SPACE_LANGUAGES or not previous or not following:
        return ""
    if previous[-1].isspace() or following[0].isspace():
        return ""
    if unicodedata.category(following[0]).startswith("P"):
        return ""
    return " "


@dataclass(frozen=True)
class TimedToken:
    """One transcribed token with its time span in seconds."""

    text: str
    start: float
    end: float


# Injectable for tests: (prepared audio path, window progress) -> tokens.
# The progress callback is per call so each source reports its own path.
WindowProgress = Callable[[float, float], None]
TokenRunner = Callable[[str, WindowProgress | None], list[TimedToken]]


@dataclass(frozen=True)
class CohereConfig:
    language: str = "ja"
    transcript_mode: str = "verbatim"
    model_dir: str | None = None
    cache_dir: str | None = None
    offline: bool = False
    num_threads: int = 4
    # Silero VAD: skip long silences instead of feeding them to the
    # model. Regions are padded and bundled into <=30 s windows;
    # pauses up to vad_max_gap_s stay inside a window as context.
    vad: bool = False
    vad_model: str | None = None
    vad_threshold: float = 0.5
    vad_min_silence_s: float = 0.3
    vad_min_speech_s: float = 0.1
    vad_padding_s: float = 0.3
    vad_max_gap_s: float = 2.0

    def __post_init__(self) -> None:
        if self.transcript_mode not in _MODE_IDS:
            raise ValueError("transcript_mode must be 'verbatim' or 'clean'")
        if self.language not in _LANGUAGE_IDS:
            supported = ", ".join(sorted(_LANGUAGE_IDS))
            raise ValueError(
                f"unsupported Cohere language {self.language!r}; supported: {supported}"
            )
        if not 0 < self.vad_threshold < 1:
            raise ValueError("vad_threshold must be between 0 and 1")
        if (
            self.vad_min_silence_s < 0
            or self.vad_min_speech_s < 0
            or self.vad_padding_s < 0
            or self.vad_max_gap_s < 0
        ):
            raise ValueError("VAD durations must be non-negative")


def _forced_align(log_probs: np.ndarray, labels: list[int], blank: int) -> list[int]:
    """CTC forced alignment; returns the aligned label per frame.

    Viterbi over the blank-interleaved state sequence, as in
    torchaudio's ``forced_align``.
    """
    frames = log_probs.shape[0]
    states = [blank]
    for label in labels:
        states += [label, blank]
    num_states = len(states)
    state_labels = np.array(states)
    neg = -1e30
    scores = np.full(num_states, neg)
    scores[0] = log_probs[0, blank]
    if num_states > 1:
        scores[1] = log_probs[0, states[1]]
    backpointers = np.zeros((frames, num_states), dtype=np.int32)
    for t in range(1, frames):
        candidates = np.stack(
            [
                scores,
                np.concatenate([[neg], scores[:-1]]),
                np.concatenate([[neg, neg], scores[:-2]]),
            ]
        )
        # Skipping a blank is only allowed into a label that differs
        # from the label two states back.
        skip_ok = np.ones(num_states, dtype=bool)
        skip_ok[2:] = state_labels[2:] != state_labels[:-2]
        skip_ok &= state_labels != blank
        candidates[2] = np.where(skip_ok, candidates[2], neg)
        choice = np.argmax(candidates, axis=0)
        backpointers[t] = np.arange(num_states) - choice
        scores = candidates[choice, np.arange(num_states)] + log_probs[t, state_labels]
    state = num_states - 1
    if num_states > 1 and scores[num_states - 2] > scores[state]:
        state = num_states - 2
    path = [state]
    for t in range(frames - 1, 0, -1):
        state = int(backpointers[t, state])
        path.append(state)
    path.reverse()
    return [states[s] for s in path]


def _merge_spans(frame_labels: list[int], blank: int) -> list[tuple[int, int]]:
    """One (start, end) frame span per non-blank label run, end exclusive."""
    spans: list[tuple[int, int]] = []
    start = 0
    previous = blank
    for i, label in enumerate(frame_labels):
        if label != previous:
            if previous != blank:
                spans.append((start, i))
            start = i
            previous = label
    if previous != blank:
        spans.append((start, len(frame_labels)))
    return spans


def _place_word_boundaries(
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    anchors: list[tuple[float, float]],
    window: float,
    penalty: float,
    min_duration: int,
) -> list[tuple[int, int]] | None:
    """Place word starts/ends near CTC anchors by boundary-head scores.

    Ported from transformers' ``_place_word_boundaries`` (Apache 2.0):
    a dynamic program over start_1 < end_1 <= start_2 < end_2 <= ...
    with each word at least ``min_duration`` frames long and each
    boundary within ``window`` frames of its anchor, maximizing the
    boundary scores minus ``penalty`` per frame from the anchors.
    Returns frame indices, or None if no placement is feasible.
    """
    if not anchors:
        return []
    num_positions = len(start_scores)
    unreachable = -1e18
    previous_start = 0
    previous_values: np.ndarray | None = None
    previous_best: np.ndarray | None = None
    previous_best_index: np.ndarray | None = None
    backpointers: list[tuple[int, np.ndarray] | None] = []
    for boundary in range(2 * len(anchors)):
        anchor = anchors[boundary // 2][boundary % 2]
        low = int(max(0, math.floor(anchor - window)))
        high = int(min(num_positions - 1, math.ceil(anchor + window)))
        if low > high:
            return None
        positions = np.arange(low, high + 1)
        scores = (start_scores if boundary % 2 == 0 else end_scores)[
            low : high + 1
        ] - penalty * np.abs(positions - anchor)
        if (
            previous_values is None
            or previous_best is None
            or previous_best_index is None
        ):
            values = scores
            backpointers.append(None)
        else:
            gap = min_duration if boundary % 2 == 1 else 0
            latest = (
                np.minimum(positions - gap, previous_start + len(previous_values) - 1)
                - previous_start
            )
            reachable = latest >= 0
            latest = np.clip(latest, 0, None)
            best = np.where(reachable, previous_best[latest], unreachable)
            values = np.where(best > unreachable / 2, scores + best, unreachable)
            backpointers.append(
                (previous_start, np.where(reachable, previous_best_index[latest], 0))
            )
        if values.max() < unreachable / 2:
            return None
        previous_start, previous_values = low, values
        previous_best = np.maximum.accumulate(values)
        indices = np.arange(len(values))
        previous_best_index = np.maximum.accumulate(
            np.where(values >= previous_best, indices, 0)
        )
    if previous_values is None:  # pragma: no cover - anchors is non-empty
        return None
    position = previous_start + int(np.argmax(previous_values))
    path = [position]
    window_start = previous_start
    for boundary in range(2 * len(anchors) - 1, 0, -1):
        entry = backpointers[boundary]
        if entry is None:  # pragma: no cover - only boundary 0 has no entry
            return None
        start, index = entry
        position = start + int(index[position - window_start])
        window_start = start
        path.append(position)
    path.reverse()
    return [(path[2 * w], path[2 * w + 1]) for w in range(len(anchors))]


def _split_windows(audio: np.ndarray) -> list[tuple[int, int]]:
    """Split samples into <=30 s windows at quiet points."""
    max_len = int(_MAX_WINDOW_SECONDS * _SAMPLE_RATE)
    windows: list[tuple[int, int]] = []
    start = 0
    while len(audio) - start > max_len:
        lo = start + int(max_len * 0.7)
        hi = start + max_len
        frame = int(0.2 * _SAMPLE_RATE)
        energies = [
            float(np.mean(audio[i : i + frame] ** 2))
            for i in range(lo, hi - frame, frame // 2)
        ]
        cut = lo + int(np.argmin(energies)) * (frame // 2) + frame // 2
        windows.append((start, cut))
        start = cut
    windows.append((start, len(audio)))
    return windows


class _DecodeIncompleteError(RuntimeError):
    """Greedy decoding hit the token cap without reaching EOS."""


def _quiet_cut(audio: np.ndarray) -> int:
    """Sample index of the quietest point near the middle of `audio`."""
    frame = int(0.2 * _SAMPLE_RATE)
    lo = len(audio) // 4
    hi = len(audio) - lo
    energies = [
        float(np.mean(audio[i : i + frame] ** 2))
        for i in range(lo, hi - frame, frame // 2)
    ]
    return lo + int(np.argmin(energies)) * (frame // 2) + frame // 2


class _OnnxRunner:
    """Greedy decoding + word alignment over the ONNX graphs."""

    def __init__(
        self,
        config: CohereConfig,
        vad_service: VadService | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as error:
            raise RuntimeError(
                "Cohere backend requires the cohere extra: "
                "uv sync --extra cohere (or pip install 'podcastpreprocessor[cohere]')"
            ) from error
        _check_onnxruntime_version(ort.__version__)
        model_dir = CohereModelManager(config.cache_dir).resolve(
            model_dir=config.model_dir, offline=config.offline
        )
        self._config = config
        self._preprocessor = self._session(ort, model_dir / "preprocessor.onnx")
        self._encoder = self._session(ort, model_dir / "encoder.q8f.onnx")
        self._decoder = self._session(ort, model_dir / "decoder.q8.onnx")
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._alignment_tokenizer = Tokenizer.from_file(
            str(model_dir / "alignment_tokenizer" / "tokenizer.json")
        )
        self._vad_service = vad_service
        if config.vad and self._vad_service is None:
            vad_model_path = VadModelManager(config.cache_dir).resolve(
                config.vad_model, offline=config.offline
            )
            self._vad_service = VadService(SileroVadProvider(str(vad_model_path)))

    def _session(self, ort: Any, path: Path) -> Any:
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, self._config.num_threads)
        options.inter_op_num_threads = 1
        return ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def __call__(
        self,
        audio_path: str,
        progress: WindowProgress | None = None,
        *,
        vad_enabled: bool | None = None,
        vad_identity: dict[str, object] | None = None,
    ) -> list[TimedToken]:
        import soundfile

        audio, sample_rate = soundfile.read(audio_path, dtype="float32")
        if sample_rate != _SAMPLE_RATE or audio.ndim != 1:
            raise RuntimeError(
                f"Cohere backend expects 16 kHz mono audio: {audio_path}"
            )
        duration = len(audio) / _SAMPLE_RATE
        tokens: list[TimedToken] = []
        enabled = self._config.vad if vad_enabled is None else vad_enabled
        vad_result = None
        if enabled and self._vad_service is not None:
            identity = vad_identity or audio_identity(audio_path)
            vad_result = self._vad_service.analyze(audio, identity)
        for start, end in self._plan_windows(audio, vad_result):
            window_tokens = self._transcribe_span(
                audio[start:end], start / _SAMPLE_RATE
            )
            if tokens and window_tokens:
                separator = _window_separator(
                    tokens[-1].text, window_tokens[0].text, self._config.language
                )
                if separator:
                    first = window_tokens[0]
                    window_tokens[0] = TimedToken(
                        separator + first.text, first.start, first.end
                    )
            tokens.extend(window_tokens)
            if progress is not None:
                progress(end / _SAMPLE_RATE, duration)
        return tokens

    def _plan_windows(
        self, audio: np.ndarray, vad_result: VadResult | None = None
    ) -> list[tuple[int, int]]:
        """Inference windows as (start, end) sample ranges.

        Without VAD the whole recording is cut into <=30 s windows at
        quiet points, silence included. With VAD only windows covering
        speech regions are planned, so long silences never reach the
        model; a speech region longer than one window is still split
        at quiet points. No speech at all plans no windows, which
        transcribes to an empty result instead of an error.
        """
        if vad_result is None:
            if not self._config.vad or self._vad_service is None:
                return _split_windows(audio)
            vad_result = self._vad_service.analyze(
                audio, {"path": "<in-memory>", "audio_samples": len(audio)}
            )
        regions = vad_result.regions(
            threshold=self._config.vad_threshold,
            min_silence_s=self._config.vad_min_silence_s,
            min_speech_s=self._config.vad_min_speech_s,
            padding_s=self._config.vad_padding_s,
        )
        max_window = int(_MAX_WINDOW_SECONDS * _SAMPLE_RATE)
        packed = pack_regions_into_windows(
            regions,
            max_window_samples=max_window,
            max_gap_samples=int(self._config.vad_max_gap_s * _SAMPLE_RATE),
        )
        windows: list[tuple[int, int]] = []
        for start, end in packed:
            if end - start <= max_window:
                windows.append((start, end))
            else:
                windows.extend(
                    (start + sub_start, start + sub_end)
                    for sub_start, sub_end in _split_windows(audio[start:end])
                )
        return windows

    def _transcribe_span(self, audio: np.ndarray, offset: float) -> list[TimedToken]:
        """Transcribe one span, splitting it if decoding runs away.

        Fast or filler-heavy speech can exceed the decode token cap
        for a long window; halving the span at a quiet point gives
        each half its own cap. Spans under 8 s are not split further:
        failing there means a genuine repetition loop.
        """
        try:
            window_tokens = self._transcribe_window(audio)
        except _DecodeIncompleteError:
            if len(audio) < 8 * _SAMPLE_RATE:
                raise
            cut = _quiet_cut(audio)
            left = self._transcribe_span(audio[:cut], offset)
            right = self._transcribe_span(audio[cut:], offset + cut / _SAMPLE_RATE)
            if left and right:
                separator = _window_separator(
                    left[-1].text, right[0].text, self._config.language
                )
                if separator:
                    first = right[0]
                    right[0] = TimedToken(
                        separator + first.text, first.start, first.end
                    )
            return left + right
        return [
            TimedToken(token.text, token.start + offset, token.end + offset)
            for token in window_tokens
        ]

    def _transcribe_window(self, audio: np.ndarray) -> list[TimedToken]:
        features = self._preprocessor.run(
            None, {"audio": audio[None, :].astype(np.float32)}
        )[0]
        num_frames = int(features.shape[1])
        enc_names = [o.name for o in self._encoder.get_outputs()]
        enc = dict(
            zip(
                enc_names,
                self._encoder.run(None, {"input_features": features}),
                strict=True,
            )
        )
        cross = {k: v for k, v in enc.items() if k.startswith("cross.")}
        generated = self._decode(cross, len(audio) / _SAMPLE_RATE)
        return self._align(
            generated, enc["ctc_logits"][0], enc["boundary_logits"][0], num_frames
        )

    def _decode(self, cross: dict[str, np.ndarray], seconds: float) -> list[int]:
        prompt = [
            *_PROMPT_PREFIX,
            _MODE_IDS[self._config.transcript_mode],
            _LANGUAGE_IDS[self._config.language],
        ]
        input_ids = np.array([prompt], dtype=np.int64)
        past = {
            f"past.{layer}.{kind}": np.zeros((1, 4, 0, 128), dtype=np.float32)
            for layer in range(4)
            for kind in ("key", "value")
        }
        # Cap generation: on noisy windows greedy decoding can repeat a
        # word until the cap. Fast verbatim Japanese exceeds 6 tokens
        # per second, so allow 12; _transcribe_span splits the window
        # and retries if even that is not enough.
        max_tokens = int(12 * seconds) + 16
        generated: list[int] = []
        finished = False
        for _ in range(max_tokens):
            outputs = self._decoder.run(None, {"input_ids": input_ids, **past, **cross})
            names = [o.name for o in self._decoder.get_outputs()]
            out = dict(zip(names, outputs, strict=True))
            next_id = int(np.argmax(out["logits"][0]))
            past = {
                f"past.{layer}.{kind}": out[f"present.{layer}.{kind}"]
                for layer in range(4)
                for kind in ("key", "value")
            }
            if next_id == _EOS_ID:
                finished = True
                break
            generated.append(next_id)
            input_ids = np.array([[next_id]], dtype=np.int64)
        if not finished:
            # Accepting the truncated transcript would cache it as a
            # success and skip re-inference on rerun.
            raise _DecodeIncompleteError(
                f"Cohere decoding did not reach EOS within {max_tokens} "
                f"tokens for a {seconds:.1f}s window; treating the "
                "transcript as incomplete"
            )
        return [token_id for token_id in generated if token_id >= _SPECIAL_ID_LIMIT]

    def _words_from_ids(self, token_ids: list[int]) -> list[tuple[str, list[int]]]:
        """Group generated ids into words with their CTC labels.

        Japanese/Chinese are timed token by token; other languages are
        grouped at the word-start marker. Byte-fallback pieces are kept
        with their neighbours so decoding yields whole characters.
        """
        no_space = self._config.language in _NO_SPACE_LANGUAGES
        groups: list[list[int]] = []
        for token_id in token_ids:
            piece = self._tokenizer.id_to_token(token_id) or ""
            is_byte = piece.startswith("<0x") and piece.endswith(">")
            starts_word = piece.startswith("▁")
            previous_is_byte = bool(groups) and _is_byte_piece(
                self._tokenizer.id_to_token(groups[-1][-1]) or ""
            )
            join_previous = (is_byte and previous_is_byte) or (
                not no_space and not starts_word and not previous_is_byte
            )
            if groups and join_previous:
                groups[-1].append(token_id)
            else:
                groups.append([token_id])
        texts = self._group_texts(token_ids, groups)
        words: list[tuple[str, list[int]]] = []
        for text in texts:
            labels = self._alignment_tokenizer.encode(
                unicodedata.normalize("NFKC", text).casefold(),
                add_special_tokens=False,
            ).ids
            words.append((text, [label for label in labels if label != _BLANK_ID]))
        return words

    def _group_texts(self, token_ids: list[int], groups: list[list[int]]) -> list[str]:
        """Decode each group, keeping separators between groups.

        Decoding a group alone drops its leading word separator
        (SentencePiece strips it at the start of a sequence), which
        would join English words together downstream. Slicing the
        whole-sequence decode by cumulative prefix lengths keeps the
        separator on the following word; languages without separators
        are unaffected.
        """
        full = self._tokenizer.decode(token_ids)
        texts: list[str] = []
        consumed_ids = 0
        consumed_chars = 0
        for group in groups:
            consumed_ids += len(group)
            prefix = self._tokenizer.decode(token_ids[:consumed_ids])
            if not full.startswith(prefix) or len(prefix) < consumed_chars:
                # Decoding is not prefix-stable here (normalization
                # merged across the boundary); fall back to per-group.
                return [self._tokenizer.decode(group) for group in groups]
            texts.append(prefix[consumed_chars:])
            consumed_chars = len(prefix)
        if "".join(texts) != full:
            return [self._tokenizer.decode(group) for group in groups]
        return texts

    def _align(
        self,
        token_ids: list[int],
        ctc_logits: np.ndarray,
        boundary_logits: np.ndarray,
        num_frames: int,
    ) -> list[TimedToken]:
        words = self._words_from_ids(token_ids)
        labels = [label for _, word_labels in words for label in word_labels]
        if not labels:
            return []
        repeats = sum(a == b for a, b in pairwise(labels))
        head_frames = -(-num_frames // _SUBSAMPLING)
        split = next(
            (parts for parts in (1, 2) if head_frames * parts >= len(labels) + repeats),
            None,
        )
        if split is None:
            # Too little audio for the transcript: accepting a partial
            # alignment would silently drop words and cache the result.
            raise RuntimeError(
                f"Cohere alignment failed: {head_frames} frames are too few "
                f"for {len(labels)} CTC labels with {repeats} repeats"
            )
        logits = ctc_logits[:head_frames].astype(np.float64)
        log_probs = logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)
        if split > 1:
            log_probs = np.repeat(log_probs, split, axis=0)
        frame_labels = _forced_align(log_probs, labels, _BLANK_ID)
        step = _SUBSAMPLING // split
        label_spans = [
            (s * step, e * step) for s, e in _merge_spans(frame_labels, _BLANK_ID)
        ]
        if len(label_spans) != len(labels):
            raise RuntimeError(
                f"Cohere alignment produced {len(label_spans)} spans "
                f"for {len(labels)} labels"
            )
        span_iter = iter(label_spans)
        pending_prefix = ""
        word_spans: list[tuple[str, int, int]] = []
        for word, word_labels in words:
            spans = [next(span_iter) for _ in word_labels]
            if not spans:
                # Punctuation-only word: keep its text on a neighbour.
                if word_spans:
                    text, s, e = word_spans[-1]
                    word_spans[-1] = (text + word, s, e)
                else:
                    pending_prefix += word
                continue
            word_spans.append((pending_prefix + word, spans[0][0], spans[-1][1]))
            pending_prefix = ""
        if pending_prefix and word_spans:
            text, s, e = word_spans[-1]
            word_spans[-1] = (text + pending_prefix, s, e)
        boundaries = self._refine_boundaries(boundary_logits, num_frames, word_spans)
        if boundaries is None:
            return [
                TimedToken(
                    text,
                    min(start, num_frames) * _HOP_SECONDS,
                    min(end, num_frames) * _HOP_SECONDS,
                )
                for text, start, end in word_spans
            ]
        return [
            TimedToken(text, start * _HOP_SECONDS, end * _HOP_SECONDS)
            for (text, _, _), (start, end) in zip(word_spans, boundaries, strict=True)
        ]

    def _refine_boundaries(
        self,
        boundary_logits: np.ndarray,
        num_frames: int,
        word_spans: list[tuple[str, int, int]],
    ) -> list[tuple[int, int]] | None:
        scores = boundary_logits[:num_frames].astype(np.float64)
        scores = -np.logaddexp(0.0, -scores)  # log-sigmoid
        scores = np.concatenate([scores, scores[-1:]])
        return _place_word_boundaries(
            scores[:, 0],
            scores[:, 1],
            [(float(s), float(e)) for _, s, e in word_spans],
            window=_BOUNDARY_WINDOW_FRAMES,
            penalty=_BOUNDARY_PENALTY,
            min_duration=_BOUNDARY_MIN_DURATION_FRAMES,
        )


def _check_onnxruntime_version(version: str) -> None:
    """The pinned graphs need onnxruntime>=1.28 (opset requirement).

    Platforms without such a wheel (Intel Mac) install the older base
    runtime, so fail with a clear message instead of an opset error.
    """
    parts = []
    for piece in version.split(".")[:2]:
        digits = "".join(char for char in piece if char.isdigit())
        parts.append(int(digits) if digits else 0)
    if tuple(parts) < (1, 28):
        raise RuntimeError(
            f"Cohere backend requires onnxruntime>=1.28, found {version}; "
            "this platform may not have a suitable wheel (e.g. Intel Mac)"
        )


def _is_byte_piece(piece: str) -> bool:
    return piece.startswith("<0x") and piece.endswith(">")


def tokens_to_segments(
    tokens: Sequence[TimedToken],
    source_id: str = "source_1",
    pause_s: float = 0.8,
    max_segment_s: float = 30.0,
) -> list[RawSegment]:
    """Group timed tokens into RawSegments at pauses.

    The segmentator refines boundaries further (bunsetsu-aware slicing);
    these segments only need to be coarse utterance units whose ``words``
    carry every token timestamp, fillers included.
    """
    segments: list[RawSegment] = []
    current: list[TimedToken] = []

    def flush() -> None:
        if not current:
            return
        words = [
            WordTimestamp(
                word=token.text,
                start=token.start,
                end=max(token.end, token.start),
                probability=1.0,
            )
            for token in current
        ]
        segments.append(
            RawSegment(
                id=len(segments),
                start=words[0].start,
                end=max(words[-1].end, words[0].start + 0.01),
                text="".join(word.word for word in words),
                no_speech_prob=0.0,
                words=words,
                source_id=source_id,
            )
        )
        current.clear()

    for token in tokens:
        if current:
            gap = token.start - current[-1].end
            span = token.end - current[0].start
            if gap >= pause_s or span > max_segment_s:
                flush()
        current.append(token)
    flush()
    return segments


def _media_duration(prepared_path: str) -> float | None:
    """Duration of the prepared WAV in seconds, when it can be probed."""
    try:
        import soundfile
    except ImportError:
        return None
    try:
        info: Any = soundfile.info(prepared_path)
    except Exception:  # noqa: BLE001 -- 探れない場合はセグメント末尾で代用する
        return None
    duration = float(info.duration)
    return duration if duration > 0 else None


class CohereTranscriber:
    """Transcriber protocol implementation backed by Cohere Transcribe 2."""

    def __init__(
        self,
        config: CohereConfig | None = None,
        runner: TokenRunner | None = None,
        vad_service: VadService | None = None,
        vad_decisions: dict[tuple[str, int], bool] | None = None,
    ) -> None:
        self._config = config or CohereConfig()
        self._runner = runner  # lazy: model load is expensive
        self._vad_service = vad_service
        # Per-source silence-skip decisions from the VAD layer's auto
        # policy, keyed by (path, stream_index). Sources without an
        # entry fall back to the config-wide ``vad`` flag.
        self._vad_decisions = vad_decisions or {}

    def transcribe(
        self, audio: AudioInput | str, source_id: str = "source_1"
    ) -> list[RawSegment]:
        return self._transcribe_one(as_audio_input(audio), source_id)[0]

    def transcribe_sources(
        self,
        audio_inputs: list[AudioInput],
        progress_callback: ProgressCallback | None = None,
        phase_callback: PhaseCallback | None = None,
    ) -> list[TranscriptionResult]:
        results: list[TranscriptionResult] = []
        for index, spec in enumerate(audio_inputs, start=1):
            source_id = f"source_{index}"
            segments, duration = self._transcribe_one(
                spec, source_id, progress_callback, phase_callback
            )
            results.append((source_id, spec.path, segments, duration))
        return results

    def _transcribe_one(
        self,
        spec: AudioInput,
        source_id: str,
        progress_callback: ProgressCallback | None = None,
        phase_callback: PhaseCallback | None = None,
    ) -> tuple[list[RawSegment], float | None]:
        if phase_callback is not None:
            phase_callback(spec.path, "読み込み・リサンプリング")
        prepared_path = prepare_audio(spec.path, stream_index=spec.stream_index)
        if phase_callback is not None:
            phase_callback(spec.path, "文字起こし")
        if self._runner is None:
            self._runner = _OnnxRunner(self._config, vad_service=self._vad_service)
        progress: WindowProgress | None = None
        if progress_callback is not None:

            def progress(processed: float, total: float) -> None:
                progress_callback(spec.path, processed, total)

        if isinstance(self._runner, _OnnxRunner):
            tokens = self._runner(
                prepared_path,
                progress,
                vad_enabled=self._vad_decisions.get(
                    (spec.path, spec.stream_index), self._config.vad
                ),
                vad_identity=audio_identity(spec.path, spec.stream_index),
            )
        else:
            tokens = self._runner(prepared_path, progress)
        segments = tokens_to_segments(tokens, source_id=source_id)
        duration = _media_duration(prepared_path)
        if duration is None:
            duration = max((segment.end for segment in segments), default=None)
        if progress_callback is not None:
            progress_callback(spec.path, duration or 0.0, duration)
        return segments, duration
