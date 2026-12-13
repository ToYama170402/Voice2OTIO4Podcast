"""Cohere Transcribe 2 backend (optional, transformers-based).

Cohere Transcribe 2 (CohereLabs/cohere-transcribe-2.0, Apache 2.0) is an
open-weight ASR model whose ``verbatim`` mode keeps fillers and
repetitions that SenseVoice drops, and which emits per-token timestamps
for Japanese. That makes it a good fit for filler slicing: the filler
words are present in the transcript *and* timed.

Requires the ``cohere`` extra (transformers, torch, torchaudio,
soundfile, soxr). The 450M Nano variant
(``CohereLabs/cohere-transcribe-2.0-nano``) is the default because it ran
at roughly 0.26x real time on CPU with about 2 GB RSS in local
evaluation; pass ``model_id`` to use the 2B model instead.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .audio_io import prepare_audio
from .models import AudioInput, RawSegment, WordTimestamp, as_audio_input
from .transcriber import PhaseCallback, ProgressCallback, TranscriptionResult

DEFAULT_MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"


@dataclass(frozen=True)
class TimedToken:
    """One transcribed token with its time span in seconds."""

    text: str
    start: float
    end: float


# Injectable for tests: prepared audio path -> timed tokens.
TokenRunner = Callable[[str], list[TimedToken]]


@dataclass(frozen=True)
class CohereConfig:
    model_id: str = DEFAULT_MODEL_ID
    language: str = "ja"
    transcript_mode: str = "verbatim"

    def __post_init__(self) -> None:
        if self.transcript_mode not in ("verbatim", "clean"):
            raise ValueError("transcript_mode must be 'verbatim' or 'clean'")


def _transformers_runner(config: CohereConfig) -> TokenRunner:
    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except ImportError as error:
        raise RuntimeError(
            "Cohere backend requires the cohere extra: "
            "uv sync --extra cohere (or pip install 'podcastpreprocessor[cohere]')"
        ) from error

    processor = AutoProcessor.from_pretrained(config.model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        config.model_id, dtype=torch.bfloat16
    )
    model.eval()

    def run(audio_path: str) -> list[TimedToken]:
        inputs = processor.apply_transcription_request(
            audio_path,
            language=config.language,
            transcript_mode=config.transcript_mode,
        ).to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            outputs = model.generate(**inputs, return_alignment_logits=True)
        transcripts = processor.decode(
            outputs.sequences,
            skip_special_tokens=True,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        aligned = processor.align_word_timestamps(
            transcripts,
            outputs.alignment_logits,
            inputs["attention_mask"],
            language=config.language,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        entry = aligned[0] if isinstance(aligned, list) else aligned
        return _tokens_from_aligned(entry)

    return run


def _tokens_from_aligned(entry: dict[str, Any]) -> list[TimedToken]:
    """Timed tokens from one ``align_word_timestamps`` result.

    Words the aligner could not time are reported in ``unaligned_words``
    and absent from ``chunks``; accepting the rest would silently drop
    them and cache the incomplete transcript, so fail instead.
    Punctuation-only words are likewise absent from ``chunks``, so the
    gaps between chunk texts in the full ``text`` (punctuation, word
    separators) are restored onto the neighbouring token.
    """
    unaligned = entry.get("unaligned_words") or []
    if unaligned:
        detail = entry.get("alignment_error") or "no alignment error reported"
        raise RuntimeError(
            f"Cohere alignment left {len(unaligned)} word(s) untimed: {detail}"
        )
    chunks = [chunk for chunk in entry.get("chunks", []) if chunk["text"]]
    texts = [str(chunk["text"]) for chunk in chunks]
    full_text = str(entry.get("text") or "")
    restored: list[str] = []
    position = 0
    for text in texts:
        index = full_text.find(text, position)
        if index < 0:
            restored = texts
            break
        gap = full_text[position:index]
        if gap and restored:
            restored[-1] += gap
            restored.append(text)
        else:
            restored.append(gap + text)
        position = index + len(text)
    else:
        if restored:
            restored[-1] += full_text[position:]
    return [
        TimedToken(
            text=text,
            start=float(chunk["timestamp"][0]),
            end=float(chunk["timestamp"][1]),
        )
        for text, chunk in zip(restored, chunks, strict=True)
    ]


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
    ) -> None:
        self._config = config or CohereConfig()
        self._runner = runner  # lazy: model load is expensive

    def _run(self, prepared_path: str) -> list[TimedToken]:
        if self._runner is None:
            self._runner = _transformers_runner(self._config)
        return self._runner(prepared_path)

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
        tokens = self._run(prepared_path)
        segments = tokens_to_segments(tokens, source_id=source_id)
        duration = _media_duration(prepared_path)
        if duration is None:
            duration = max((segment.end for segment in segments), default=None)
        if progress_callback is not None:
            progress_callback(spec.path, duration or 0.0, duration)
        return segments, duration
