"""Cohere backend tests with an injected fake token runner (no model)."""

import pytest

from podcastpreprocessor import cohere
from podcastpreprocessor.cohere import (
    CohereConfig,
    CohereTranscriber,
    TimedToken,
    tokens_to_segments,
)
from podcastpreprocessor.factory import build_transcriber
from podcastpreprocessor.models import AudioInput

TOKENS = [
    TimedToken("え", 0.10, 0.30),
    TimedToken("っ", 0.30, 0.40),
    TimedToken("と", 0.40, 0.60),
    TimedToken("あ", 0.80, 0.95),
    TimedToken("の", 0.95, 1.10),
    TimedToken("話", 1.10, 1.40),
    # 1.6s pause -> new segment
    TimedToken("次", 3.00, 3.30),
    TimedToken("で", 3.30, 3.50),
    TimedToken("す", 3.50, 3.70),
]


@pytest.fixture(autouse=True)
def _identity_prepare(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cohere, "prepare_audio", lambda path, stream_index=0: path)


def test_tokens_grouped_at_pauses_and_fillers_kept() -> None:
    segments = tokens_to_segments(TOKENS)
    assert [segment.text for segment in segments] == ["えっとあの話", "次です"]
    assert segments[0].words[0].word == "え"
    assert segments[1].start == 3.00


def test_tokens_split_at_max_segment_length() -> None:
    tokens = [TimedToken("あ", float(i), float(i) + 0.5) for i in range(40)]
    segments = tokens_to_segments(tokens, pause_s=10.0, max_segment_s=30.0)
    assert len(segments) == 2
    assert segments[0].end <= 30.5


def test_transcriber_uses_injected_runner() -> None:
    transcriber = CohereTranscriber(runner=lambda path: TOKENS)
    segments = transcriber.transcribe("dummy.wav", source_id="source_2")
    assert segments[0].source_id == "source_2"

    results = transcriber.transcribe_sources([AudioInput("a.wav"), AudioInput("b.wav")])
    assert [result[0] for result in results] == ["source_1", "source_2"]
    assert results[0][1] == "a.wav"
    # No readable media file: duration falls back to the last segment end.
    assert results[0][3] == 3.70


def test_transcriber_prepares_the_requested_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, int]] = []

    def fake_prepare(path: str, stream_index: int = 0) -> str:
        calls.append((path, stream_index))
        return f"{path}#stream{stream_index}"

    monkeypatch.setattr(cohere, "prepare_audio", fake_prepare)
    seen: list[str] = []
    transcriber = CohereTranscriber(runner=lambda path: seen.append(path) or TOKENS)
    phases: list[tuple[str, str]] = []
    progress: list[tuple[str, float, float | None]] = []

    transcriber.transcribe_sources(
        [AudioInput("multi.mkv", stream_index=1)],
        progress_callback=lambda *values: progress.append(values),
        phase_callback=lambda *values: phases.append(values),
    )

    assert calls == [("multi.mkv", 1)]
    assert seen == ["multi.mkv#stream1"]
    assert phases == [
        ("multi.mkv", "読み込み・リサンプリング"),
        ("multi.mkv", "文字起こし"),
    ]
    assert progress == [("multi.mkv", 3.70, 3.70)]


def test_transcriber_handles_no_tokens() -> None:
    transcriber = CohereTranscriber(runner=lambda path: [])
    results = transcriber.transcribe_sources([AudioInput("silent.wav")])
    assert results[0][2] == []
    assert results[0][3] is None


def test_aligned_tokens_restore_punctuation_and_separators() -> None:
    japanese = cohere._tokens_from_aligned(
        {
            "text": "今日は晴れです。",
            "chunks": [
                {"text": "今日は", "timestamp": (0.0, 0.5)},
                {"text": "晴れです", "timestamp": (0.5, 1.0)},
            ],
            "unaligned_words": [],
            "alignment_error": None,
        }
    )
    assert "".join(token.text for token in japanese) == "今日は晴れです。"

    english = cohere._tokens_from_aligned(
        {
            "text": "Hello world.",
            "chunks": [
                {"text": "Hello", "timestamp": (0.0, 0.5)},
                {"text": "world.", "timestamp": (0.5, 1.0)},
            ],
            "unaligned_words": [],
            "alignment_error": None,
        }
    )
    assert "".join(token.text for token in english) == "Hello world."


def test_aligned_tokens_reject_unaligned_words() -> None:
    with pytest.raises(RuntimeError, match="1 word"):
        cohere._tokens_from_aligned(
            {
                "text": "今日は晴れです",
                "chunks": [{"text": "今日は", "timestamp": (0.0, 0.5)}],
                "unaligned_words": [{"text": "晴れです", "index": 1}],
                "alignment_error": "ran past the audio",
            }
        )


def test_config_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="transcript_mode"):
        CohereConfig(transcript_mode="polite")


def test_factory_builds_cohere_without_loading_model() -> None:
    transcriber = build_transcriber(
        "cohere",
        "small",
        "auto",
        "default",
        "ignored",
        "ja",
        True,
        60,
        cohere_model="CohereLabs/cohere-transcribe-2.0",
        cohere_mode="clean",
    )
    assert isinstance(transcriber, CohereTranscriber)
