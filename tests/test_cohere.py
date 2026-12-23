"""Cohere backend tests with fakes (no model download)."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from podcastpreprocessor import cohere, model_manager
from podcastpreprocessor.cohere import (
    CohereConfig,
    CohereTranscriber,
    TimedToken,
    tokens_to_segments,
)
from podcastpreprocessor.factory import build_transcriber
from podcastpreprocessor.model_manager import (
    CohereModelManager,
    cohere_model_identity,
)
from podcastpreprocessor.models import AudioInput
from podcastpreprocessor.vad import VadResult, VadService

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
    transcriber = CohereTranscriber(runner=lambda path, progress=None: TOKENS)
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
    transcriber = CohereTranscriber(
        runner=lambda path, progress=None: seen.append(path) or TOKENS
    )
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
    transcriber = CohereTranscriber(runner=lambda path, progress=None: [])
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
        # SentencePiece strips the separator at the sequence start.
        text = "".join(self._pieces[i] for i in token_ids).replace("▁", " ")
        return text.lstrip(" ")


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
    with pytest.raises(RuntimeError, match="不足または破損"):
        manager.resolve(offline=True)
    with pytest.raises(RuntimeError, match="必要なファイルがありません"):
        manager.resolve(model_dir=tmp_path)


def test_words_from_ids_keeps_english_word_separators() -> None:
    runner = _runner_with_fakes({300: "▁Hello", 301: "▁world", 302: "▁again"})
    runner._config = CohereConfig(language="en")
    words = runner._words_from_ids([300, 301, 302])
    assert [word for word, _ in words] == ["Hello", " world", " again"]
    assert "".join(word for word, _ in words) == "Hello world again"


def test_window_separator_restores_english_word_boundary() -> None:
    assert cohere._window_separator("Hello", "world", "en") == " "
    assert cohere._window_separator("Hello", " world", "en") == ""
    assert cohere._window_separator("Hello ", "world", "en") == ""
    assert cohere._window_separator("Hello", ", world", "en") == ""
    assert cohere._window_separator("", "world", "en") == ""


def test_window_separator_adds_nothing_for_japanese_or_chinese() -> None:
    assert cohere._window_separator("こんにちは", "世界", "ja") == ""
    assert cohere._window_separator("你好", "世界", "zh") == ""


def test_words_from_ids_adds_no_separator_for_japanese() -> None:
    runner = _runner_with_fakes({300: "あ", 301: "い"})
    words = runner._words_from_ids([300, 301])
    assert [word for word, _ in words] == ["あ", "い"]


def test_align_clamps_word_start_to_window_length() -> None:
    runner = _runner_with_fakes({300: "あ", 301: "い", 302: "う"})
    num_frames = 9  # a 0.09 s tail window; boundary refinement infeasible
    ctc_logits = np.full((2, 200000), -10.0, dtype=np.float32)
    ctc_logits[:, cohere._BLANK_ID] = 0.0
    boundary_logits = np.zeros((num_frames, 2), dtype=np.float32)
    tokens = runner._align([300, 301, 302], ctc_logits, boundary_logits, num_frames)
    assert len(tokens) == 3
    for token in tokens:
        assert token.start <= token.end <= num_frames * cohere._HOP_SECONDS


class _FakeDecoderSession:
    """Greedy decoder fake emitting a fixed id sequence, then EOS."""

    def __init__(self, emitted: list[int]) -> None:
        self._emitted = emitted
        self._step = 0

    def get_outputs(self) -> list[SimpleNamespace]:
        names = ["logits"] + [
            f"present.{layer}.{kind}" for layer in range(4) for kind in ("key", "value")
        ]
        return [SimpleNamespace(name=name) for name in names]

    def run(self, _outputs: object, _inputs: object) -> list[np.ndarray]:
        next_id = self._emitted[min(self._step, len(self._emitted) - 1)]
        self._step += 1
        logits = np.full((1, 1000), -10.0, dtype=np.float32)
        logits[0, next_id] = 0.0
        present = [np.zeros((1, 4, 1, 128), dtype=np.float32) for _ in range(8)]
        return [logits, *present]


def test_decode_rejects_transcript_without_eos() -> None:
    runner = _runner_with_fakes({})
    runner._decoder = _FakeDecoderSession([300])  # never emits EOS
    with pytest.raises(RuntimeError, match="did not reach EOS"):
        runner._decode({}, seconds=1.0)


def test_decode_returns_tokens_up_to_eos() -> None:
    runner = _runner_with_fakes({})
    runner._decoder = _FakeDecoderSession([300, 301, cohere._EOS_ID])
    assert runner._decode({}, seconds=1.0) == [300, 301]


def test_decode_allows_fast_verbatim_speech() -> None:
    # 10 tokens/s in a 21.1 s window overflowed the old 6/s cap.
    runner = _runner_with_fakes({})
    runner._decoder = _FakeDecoderSession([300] * 211 + [cohere._EOS_ID])
    assert len(runner._decode({}, seconds=21.1)) == 211


def test_transcribe_span_splits_window_on_decode_overflow() -> None:
    runner = _runner_with_fakes({})
    calls: list[int] = []

    def fake_window(audio: np.ndarray) -> list[TimedToken]:
        calls.append(len(audio))
        if len(audio) >= 8 * cohere._SAMPLE_RATE:
            raise cohere._DecodeIncompleteError("overflow")
        return [TimedToken("あ", 0.0, 0.5)]

    runner._transcribe_window = fake_window  # type: ignore[method-assign]
    audio = np.zeros(21 * cohere._SAMPLE_RATE, dtype=np.float32)
    tokens = runner._transcribe_span(audio, offset=100.0)
    assert len(calls) > 1
    assert tokens[0].start == 100.0
    assert all(token.start >= 100.0 for token in tokens)
    assert [token.start for token in tokens] == sorted(token.start for token in tokens)


def test_transcribe_span_gives_up_on_short_window() -> None:
    runner = _runner_with_fakes({})

    def fake_window(audio: np.ndarray) -> list[TimedToken]:
        raise cohere._DecodeIncompleteError("overflow")

    runner._transcribe_window = fake_window  # type: ignore[method-assign]
    audio = np.zeros(4 * cohere._SAMPLE_RATE, dtype=np.float32)
    with pytest.raises(cohere._DecodeIncompleteError):
        runner._transcribe_span(audio, offset=0.0)


def test_progress_is_reported_for_each_source() -> None:
    seen: list[tuple[str, bool]] = []

    def runner(path: str, progress: cohere.WindowProgress | None) -> list[TimedToken]:
        seen.append((path, progress is not None))
        if progress is not None:
            progress(0.5, 1.0)
        return TOKENS

    transcriber = CohereTranscriber(runner=runner)
    # First source without a callback must not disable later progress.
    transcriber.transcribe_sources([AudioInput("a.wav")])
    events: list[tuple[str, float, float | None]] = []
    transcriber.transcribe_sources(
        [AudioInput("b.wav"), AudioInput("c.wav")],
        progress_callback=lambda *values: events.append(values),
    )
    assert seen == [("a.wav", False), ("b.wav", True), ("c.wav", True)]
    assert ("b.wav", 0.5, 1.0) in events
    assert ("c.wav", 0.5, 1.0) in events


def test_onnxruntime_version_check() -> None:
    cohere._check_onnxruntime_version("1.28.0")
    cohere._check_onnxruntime_version("1.32.0")
    with pytest.raises(RuntimeError, match=r"onnxruntime>=1\.28"):
        cohere._check_onnxruntime_version("1.23.2")


def _fake_model_files(
    monkeypatch: pytest.MonkeyPatch, contents: dict[str, bytes]
) -> dict[str, str]:
    files = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    monkeypatch.setattr(model_manager, "_COHERE_MODEL_FILES", files)
    return files


def test_model_manager_refetches_corrupted_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contents = {"tokenizer.json": b"{}", "encoder.onnx": b"weights"}
    _fake_model_files(monkeypatch, contents)
    manager = CohereModelManager(cache_dir=tmp_path)
    target = (
        tmp_path / "cohere" / f"nano-int8-{model_manager._COHERE_MODEL_REVISION[:7]}"
    )
    target.mkdir(parents=True)
    (target / "tokenizer.json").write_bytes(b"")  # corrupted after download
    (target / "encoder.onnx").write_bytes(contents["encoder.onnx"])

    with pytest.raises(RuntimeError, match=r"tokenizer\.json"):
        manager.resolve(offline=True)

    downloaded: list[str] = []

    def fake_download(name: str, _sha256: str, target_path: Path) -> None:
        downloaded.append(name)
        target_path.write_bytes(contents[name])

    monkeypatch.setattr(manager, "_download_file", fake_download)
    assert manager.resolve() == target
    assert downloaded == ["tokenizer.json"]
    # A healthy cache is reused without downloading.
    assert manager.resolve(offline=True) == target


def test_model_identity_distinguishes_explicit_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contents = {"tokenizer.json": b"{}", "encoder.onnx": b"weights"}
    _fake_model_files(monkeypatch, contents)
    assert cohere_model_identity(None).startswith("pinned:")

    first = tmp_path / "first"
    second = tmp_path / "second"
    for directory in (first, second):
        directory.mkdir()
        for name, data in contents.items():
            (directory / name).write_bytes(data)
    assert cohere_model_identity(first) != cohere_model_identity(second)

    before = cohere_model_identity(first)
    (first / "encoder.onnx").write_bytes(b"swapped")
    assert cohere_model_identity(first) != before


def test_config_rejects_invalid_vad_parameters() -> None:
    with pytest.raises(ValueError, match="vad_threshold"):
        CohereConfig(vad=True, vad_threshold=1.5)
    with pytest.raises(ValueError, match="VAD durations"):
        CohereConfig(vad=True, vad_padding_s=-0.1)


class _FakeVadService(VadService):
    """Sample-granular probabilities, high exactly inside the regions.

    Window size 1 keeps region bounds at the exact sample positions
    the window-planning tests assert on.
    """

    def __init__(self, regions: list[tuple[int, int]]) -> None:
        self._regions = regions

    def analyze(self, audio: np.ndarray, identity: object) -> VadResult:  # type: ignore[override]
        probabilities = np.zeros(len(audio), dtype=np.float32)
        for start, end in self._regions:
            probabilities[start:end] = 0.9
        return VadResult(
            probabilities=probabilities,
            window_samples=1,
            audio_samples=len(audio),
            provider_id="fake:regions",
        )


def _vad_runner(
    regions: list[tuple[int, int]], **config_kwargs: object
) -> cohere._OnnxRunner:
    runner = _runner_with_fakes({})
    config_kwargs.setdefault("vad_padding_s", 0.0)
    runner._config = CohereConfig(vad=True, **config_kwargs)  # type: ignore[arg-type]
    runner._vad_service = _FakeVadService(regions)
    return runner


def test_plan_windows_without_vad_covers_everything() -> None:
    runner = _runner_with_fakes({})
    runner._vad_service = None
    audio = np.zeros(10 * cohere._SAMPLE_RATE, dtype=np.float32)
    assert runner._plan_windows(audio) == [(0, len(audio))]


def test_plan_windows_with_vad_skips_long_silence() -> None:
    sr = cohere._SAMPLE_RATE
    # Speech at 0-5 s and 40-45 s; the 35 s silence between them is
    # not planned, and window bounds stay on the original timeline.
    runner = _vad_runner([(0, 5 * sr), (40 * sr, 45 * sr)])
    audio = np.zeros(50 * sr, dtype=np.float32)
    assert runner._plan_windows(audio) == [(0, 5 * sr), (40 * sr, 45 * sr)]


def test_plan_windows_with_vad_bundles_short_pauses() -> None:
    sr = cohere._SAMPLE_RATE
    runner = _vad_runner([(0, 5 * sr), (6 * sr, 10 * sr)])
    audio = np.zeros(20 * sr, dtype=np.float32)
    assert runner._plan_windows(audio) == [(0, 10 * sr)]


def test_plan_windows_with_vad_splits_long_speech_region() -> None:
    sr = cohere._SAMPLE_RATE
    runner = _vad_runner([(10 * sr, 80 * sr)])
    audio = np.ones(90 * sr, dtype=np.float32)
    audio[35 * sr : 36 * sr] = 0.0
    audio[60 * sr : 61 * sr] = 0.0
    windows = runner._plan_windows(audio)
    assert windows[0][0] == 10 * sr
    assert windows[-1][1] == 80 * sr
    assert all(end - start <= 30 * sr for start, end in windows)
    # Cuts land inside the quiet seconds, offset by the region start.
    assert 35 * sr <= windows[0][1] <= 36 * sr


def test_plan_windows_with_vad_and_no_speech_is_empty() -> None:
    runner = _vad_runner([])
    audio = np.zeros(60 * cohere._SAMPLE_RATE, dtype=np.float32)
    assert runner._plan_windows(audio) == []


def test_runner_with_vad_returns_no_tokens_for_silence(
    tmp_path: Path,
) -> None:
    import soundfile

    silent = tmp_path / "silent.wav"
    soundfile.write(silent, np.zeros(16000 * 5, dtype=np.float32), 16000)
    runner = _vad_runner([])
    progress: list[tuple[float, float]] = []
    tokens = runner(str(silent), lambda done, total: progress.append((done, total)))
    assert tokens == []
