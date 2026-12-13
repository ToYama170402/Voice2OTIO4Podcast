"""Cohere backend tests with fakes (no model download)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from podcastpreprocessor import cohere
from podcastpreprocessor.cohere import (
    CohereConfig,
    CohereTranscriber,
    TimedToken,
    tokens_to_segments,
)
from podcastpreprocessor.factory import build_transcriber
from podcastpreprocessor.model_manager import CohereModelManager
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


def test_forced_align_places_labels_and_repeats() -> None:
    blank = 0
    # Frames peak at: blank, 1, 1, blank, 1 (repeat), 2, blank
    peaks = [blank, 1, 1, blank, 1, 2, blank]
    log_probs = np.full((len(peaks), 3), -10.0)
    for frame, label in enumerate(peaks):
        log_probs[frame, label] = 0.0
    frame_labels = cohere._forced_align(log_probs, [1, 1, 2], blank)
    assert frame_labels == peaks
    assert cohere._merge_spans(frame_labels, blank) == [(1, 3), (4, 5), (5, 6)]


def test_place_word_boundaries_follows_scores() -> None:
    start_scores = np.full(100, -5.0)
    end_scores = np.full(100, -5.0)
    start_scores[10] = 0.0
    end_scores[30] = 0.0
    start_scores[40] = 0.0
    end_scores[60] = 0.0
    placed = cohere._place_word_boundaries(
        start_scores,
        end_scores,
        anchors=[(12.0, 28.0), (42.0, 58.0)],
        window=48,
        penalty=0.05,
        min_duration=6,
    )
    assert placed == [(10, 30), (40, 60)]


def test_place_word_boundaries_infeasible() -> None:
    scores = np.zeros(20)
    placed = cohere._place_word_boundaries(
        scores,
        scores,
        anchors=[(0.0, 2.0), (3.0, 5.0), (6.0, 8.0)],
        window=2,
        penalty=0.05,
        min_duration=6,
    )
    assert placed is None


def test_split_windows_cuts_at_quiet_points() -> None:
    audio = np.ones(16000 * 70, dtype=np.float32)
    audio[16000 * 25 : 16000 * 26] = 0.0
    audio[16000 * 50 : 16000 * 51] = 0.0
    windows = cohere._split_windows(audio)
    assert windows[0][0] == 0
    assert windows[-1][1] == len(audio)
    for start, end in windows:
        assert end - start <= 16000 * 30
    # Cuts land inside the silent seconds.
    assert 16000 * 25 <= windows[0][1] <= 16000 * 26
    assert 16000 * 50 <= windows[1][1] <= 16000 * 51


class _FakeTokenizer:
    def __init__(self, pieces: dict[int, str]) -> None:
        self._pieces = pieces

    def id_to_token(self, token_id: int) -> str:
        return self._pieces[token_id]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._pieces[i] for i in token_ids).replace("▁", " ")


class _FakeAlignmentTokenizer:
    """Maps each character to a label id; punctuation gets none."""

    def encode(self, text: str, add_special_tokens: bool = True) -> SimpleNamespace:
        ids = [ord(char) for char in text if char.isalnum()]
        return SimpleNamespace(ids=ids)


def _runner_with_fakes(pieces: dict[int, str]) -> cohere._OnnxRunner:
    runner = object.__new__(cohere._OnnxRunner)
    runner._config = CohereConfig()
    runner._tokenizer = _FakeTokenizer(pieces)
    runner._alignment_tokenizer = _FakeAlignmentTokenizer()
    return runner


def test_words_from_ids_groups_byte_pieces() -> None:
    runner = _runner_with_fakes({300: "<0xE5>", 301: "<0x8B>", 302: "あ"})
    words = runner._words_from_ids([300, 301, 302])
    assert [word for word, _ in words] == ["<0xE5><0x8B>", "あ"]


def test_align_attaches_punctuation_and_times_words() -> None:
    runner = _runner_with_fakes({300: "あ", 301: "。"})
    num_frames = 80  # 0.8 s of spectrogram frames
    head_frames = num_frames // 8
    ctc_logits = np.full((head_frames, 200000), -10.0, dtype=np.float32)
    ctc_logits[:, cohere._BLANK_ID] = 0.0
    ctc_logits[2:5, ord("あ")] = 5.0
    boundary_logits = np.zeros((num_frames, 2), dtype=np.float32)
    tokens = runner._align([300, 301], ctc_logits, boundary_logits, num_frames)
    assert [token.text for token in tokens] == ["あ。"]
    assert 0.0 <= tokens[0].start < tokens[0].end <= 0.81


def test_align_rejects_too_few_frames() -> None:
    runner = _runner_with_fakes({300: "あいうえおかきくけこ"})
    ctc_logits = np.zeros((2, 200000), dtype=np.float32)
    boundary_logits = np.zeros((16, 2), dtype=np.float32)
    with pytest.raises(RuntimeError, match="too few"):
        runner._align([300], ctc_logits, boundary_logits, 16)


def test_config_rejects_unknown_mode_and_language() -> None:
    with pytest.raises(ValueError, match="transcript_mode"):
        CohereConfig(transcript_mode="polite")
    with pytest.raises(ValueError, match="unsupported Cohere language"):
        CohereConfig(language="xx")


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
        cohere_model_dir="/nonexistent",
        cohere_mode="clean",
    )
    assert isinstance(transcriber, CohereTranscriber)


def test_model_manager_validates_and_offline(tmp_path: Path) -> None:
    manager = CohereModelManager(cache_dir=tmp_path)
    with pytest.raises(RuntimeError, match="キャッシュにありません"):
        manager.resolve(offline=True)
    with pytest.raises(RuntimeError, match="必要なファイルがありません"):
        manager.resolve(model_dir=tmp_path)
