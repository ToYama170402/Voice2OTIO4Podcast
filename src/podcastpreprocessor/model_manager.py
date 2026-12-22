"""Download and cache ASR models (SenseVoice, Silero VAD, Cohere)."""

import hashlib
import os
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, cast
from urllib.parse import urlparse
from urllib.request import urlopen


@dataclass(frozen=True)
class SenseVoiceModelSpec:
    quantization: str
    archive_url: str
    archive_name: str
    model_name: str
    sha256: str | None = None


@dataclass(frozen=True)
class VadModelSpec:
    model_name: str
    model_url: str
    sha256: str | None = None


_MODEL_RELEASE = "2024-07-17"
_MODEL_SPECS = {
    "int8": SenseVoiceModelSpec(
        quantization="int8",
        archive_url=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "asr-models/"
            "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2"
        ),
        archive_name="sherpa-onnx-sense-voice-int8.tar.bz2",
        model_name="model.int8.onnx",
        sha256="7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e",
    ),
}

_VAD_MODEL_SPEC = VadModelSpec(
    model_name="silero_vad.onnx",
    model_url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "asr-models/silero_vad.onnx"
    ),
    sha256="9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
)


class SenseVoiceModelManager:
    def __init__(
        self,
        cache_dir: str | Path | None = None,
        timeout: float = 60.0,
    ) -> None:
        default_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        self._cache_dir = Path(cache_dir or default_cache / "podcastpreprocessor")
        self._timeout = timeout

    def resolve(
        self,
        quantization: str = "int8",
        model_dir: str | Path | None = None,
        offline: bool = False,
    ) -> tuple[Path, Path]:
        if model_dir is not None:
            return self._validate_model_dir(Path(model_dir), quantization)
        try:
            spec = _MODEL_SPECS[quantization]
        except KeyError as error:
            supported = ", ".join(sorted(_MODEL_SPECS))
            raise RuntimeError(
                f"SenseVoiceの量子化モデル {quantization!r} は未提供です。"
                f"利用可能: {supported}"
            ) from error

        target_dir = self._cache_dir / "sensevoice" / _MODEL_RELEASE / quantization
        model_path = target_dir / spec.model_name
        tokens_path = target_dir / "tokens.txt"
        if model_path.is_file() and tokens_path.is_file():
            return model_path, tokens_path
        if offline:
            raise RuntimeError(
                f"SenseVoiceモデルがキャッシュにありません: {target_dir}."
                " --offlineを外して初回ダウンロードを実行してください。"
            )
        self._download_and_extract(spec, target_dir)
        return self._validate_model_dir(target_dir, quantization)

    def resolve_vad(
        self,
        model_path: str | Path | None = None,
        offline: bool = False,
    ) -> Path:
        """Resolve the Silero VAD model from an explicit path or cache."""
        return VadModelManager(self._cache_dir, timeout=self._timeout).resolve(
            model_path, offline=offline
        )

    def _download_and_extract(
        self, spec: SenseVoiceModelSpec, target_dir: Path
    ) -> None:
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="sensevoice-", dir=target_dir.parent) as temp:
            temp_dir = Path(temp)
            archive_path = temp_dir / spec.archive_name
            try:
                with (
                    _open_url(spec.archive_url, self._timeout) as response,
                    archive_path.open("wb") as output,
                ):
                    shutil.copyfileobj(response, output)
            except OSError as error:
                raise RuntimeError(
                    f"SenseVoiceモデルのダウンロードに失敗しました: {spec.archive_url}"
                ) from error
            if spec.sha256 is not None:
                digest = _sha256(archive_path)
                if digest != spec.sha256:
                    raise RuntimeError(
                        "SenseVoiceモデルのSHA256検証に失敗しました。"
                        f" expected={spec.sha256} actual={digest}"
                    )
            extract_dir = temp_dir / "extract"
            extract_dir.mkdir()
            _safe_extract(archive_path, extract_dir)
            model_file = next(extract_dir.rglob(spec.model_name), None)
            tokens_file = next(extract_dir.rglob("tokens.txt"), None)
            if model_file is None or tokens_file is None:
                raise RuntimeError(
                    "ダウンロードしたSenseVoiceモデルに model または "
                    "tokens.txt がありません"
                )
            if target_dir.exists():
                shutil.rmtree(target_dir)
            staging_dir = target_dir.with_name(f"{target_dir.name}.tmp")
            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            staging_dir.mkdir()
            shutil.copy2(model_file, staging_dir / spec.model_name)
            shutil.copy2(tokens_file, staging_dir / "tokens.txt")
            staging_dir.replace(target_dir)

    def _validate_model_dir(
        self, model_dir: Path, quantization: str
    ) -> tuple[Path, Path]:
        model_name = (
            "model.onnx" if quantization == "none" else f"model.{quantization}.onnx"
        )
        model_path = model_dir / model_name
        tokens_path = model_dir / "tokens.txt"
        if not model_path.is_file() or not tokens_path.is_file():
            raise RuntimeError(
                f"SenseVoiceモデルディレクトリに {model_name} と "
                f"tokens.txt が必要です: {model_dir}"
            )
        return model_path, tokens_path


class VadModelManager:
    """Resolve the Silero VAD ONNX model, downloading it on first use.

    Shared by every backend that skips silence: the SenseVoice backend
    feeds it to sherpa-onnx, the Cohere backend runs it directly on
    onnxruntime. The download is small (~0.6 MB) and SHA256-pinned.
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        timeout: float = 60.0,
    ) -> None:
        default_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        self._cache_dir = Path(cache_dir or default_cache / "podcastpreprocessor")
        self._timeout = timeout

    def resolve(
        self,
        model_path: str | Path | None = None,
        offline: bool = False,
    ) -> Path:
        """Resolve the Silero VAD model from an explicit path or cache."""
        spec = _VAD_MODEL_SPEC
        if model_path is not None:
            path = Path(model_path)
            if not path.is_file():
                raise RuntimeError(f"VADモデルが見つかりません: {path}")
            return path

        target_dir = self._cache_dir / "vad" / "silero"
        target_path = target_dir / spec.model_name
        if target_path.is_file():
            return target_path
        if offline:
            raise RuntimeError(
                f"VADモデルがキャッシュにありません: {target_path}."
                " --offlineを外して初回ダウンロードを実行してください。"
            )
        self._download_file(spec, target_path)
        return target_path

    def _download_file(self, spec: VadModelSpec, target_path: Path) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="vad-", dir=target_path.parent) as temp:
            temp_path = Path(temp) / spec.model_name
            try:
                with (
                    _open_url(spec.model_url, self._timeout) as response,
                    temp_path.open("wb") as output,
                ):
                    shutil.copyfileobj(response, output)
            except OSError as error:
                raise RuntimeError(
                    f"VADモデルのダウンロードに失敗しました: {spec.model_url}"
                ) from error
            if spec.sha256 is not None:
                digest = _sha256(temp_path)
                if digest != spec.sha256:
                    raise RuntimeError(
                        "VADモデルのSHA256検証に失敗しました。"
                        f" expected={spec.sha256} actual={digest}"
                    )
            temp_path.replace(target_path)


# Community ONNX build of Cohere Transcribe 2.0 Nano (Apache 2.0) that
# keeps both word-timestamp heads. Pinned to a revision and verified by
# SHA256 because it is not an official Cohere release.
_COHERE_MODEL_REPO = "Casual764636/cohere-transcribe-2.0-nano-onnx"
_COHERE_MODEL_REVISION = "2773f8b20cc00d289a0b3ee828b65132c4102e48"
_COHERE_MODEL_FILES = {
    "preprocessor.onnx": (
        "a2bbea3cb8695d43c63bbf25c2a06af1be20d210c7cde9b30cb01c708d20841d"
    ),
    "encoder.q8f.onnx": (
        "d7db49f12664c408760aaa5318e3e6c0cb8b5b9db3b212a2fa360e02cfe211d9"
    ),
    "encoder.q8f.onnx.data": (
        "7ea277e47559b903c49985624ac721a786159d6062ef785ce2ff484bff1f737f"
    ),
    "decoder.q8.onnx": (
        "4990bdab0ca8ba6a5d0d57e4f2deb0dd1a560d1bacb8c2efa1fd6be326277f6a"
    ),
    "decoder.q8.onnx.data": (
        "8ed89221bbcb0975f52b4631b3e1d02a0d4c8eb63818cb977aedd032eef3f575"
    ),
    "tokenizer.json": (
        "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"
    ),
    "alignment_tokenizer/tokenizer.json": (
        "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587"
    ),
    "alignment_tokenizer/tokenizer_config.json": (
        "0c661b8af99274bf302673793b8e85ae90050d330a8be42cf121f61c64c75f68"
    ),
}


class CohereModelManager:
    """Resolve the Cohere Transcribe ONNX model directory, downloading
    the pinned build into the cache on first use."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        timeout: float = 60.0,
    ) -> None:
        default_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        self._cache_dir = Path(cache_dir or default_cache / "podcastpreprocessor")
        self._timeout = timeout

    def resolve(
        self,
        model_dir: str | Path | None = None,
        offline: bool = False,
    ) -> Path:
        if model_dir is not None:
            return self._validate_model_dir(Path(model_dir))
        target_dir = (
            self._cache_dir / "cohere" / f"nano-int8-{_COHERE_MODEL_REVISION[:7]}"
        )
        # The cache is only trusted when every file still matches the
        # pinned hash; a corrupted file is re-fetched (or reported
        # offline) instead of failing the load on every run.
        stale = [
            name
            for name, sha256 in _COHERE_MODEL_FILES.items()
            if not (target_dir / name).is_file() or _sha256(target_dir / name) != sha256
        ]
        if not stale:
            return target_dir
        if offline:
            raise RuntimeError(
                "Cohereモデルのキャッシュが不足または破損しています: "
                f"{', '.join(stale)} ({target_dir}). "
                "--offlineを外して再取得してください。"
            )
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in stale:
            self._download_file(name, _COHERE_MODEL_FILES[name], target_dir / name)
        return self._validate_model_dir(target_dir)

    def _download_file(self, name: str, sha256: str, target_path: Path) -> None:
        url = (
            f"https://huggingface.co/{_COHERE_MODEL_REPO}"
            f"/resolve/{_COHERE_MODEL_REVISION}/{name}"
        )
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="cohere-", dir=target_path.parent) as temp:
            temp_path = Path(temp) / Path(name).name
            try:
                with (
                    _open_url(url, self._timeout) as response,
                    temp_path.open("wb") as output,
                ):
                    shutil.copyfileobj(response, output)
            except OSError as error:
                raise RuntimeError(
                    f"Cohereモデルのダウンロードに失敗しました: {url}"
                ) from error
            digest = _sha256(temp_path)
            if digest != sha256:
                raise RuntimeError(
                    "CohereモデルのSHA256検証に失敗しました。"
                    f" {name}: expected={sha256} actual={digest}"
                )
            temp_path.replace(target_path)

    def _validate_model_dir(self, model_dir: Path) -> Path:
        missing = [
            name for name in _COHERE_MODEL_FILES if not (model_dir / name).is_file()
        ]
        if missing:
            raise RuntimeError(
                "Cohereモデルディレクトリに必要なファイルがありません: "
                f"{', '.join(missing)} ({model_dir})"
            )
        return model_dir


def cohere_model_identity(model_dir: str | Path | None) -> str:
    """Identify the effective Cohere model for the transcript cache key.

    The auto-downloaded model is pinned, so its revision identifies it
    without touching the cache. An explicit directory is identified by
    its resolved path plus the hash of each model file, so a relative
    path that points elsewhere from another working directory, or a
    model swapped in place, does not reuse another model's transcripts.
    """
    if model_dir is None:
        return f"pinned:{_COHERE_MODEL_REPO}@{_COHERE_MODEL_REVISION}"
    resolved = Path(model_dir).resolve()
    parts = [f"dir:{resolved}"]
    for name in _COHERE_MODEL_FILES:
        path = resolved / name
        parts.append(f"{name}={_sha256(path) if path.is_file() else 'missing'}")
    return ";".join(parts)


def _open_url(url: str, timeout: float) -> IO[bytes]:
    """Open a model download URL; only https is permitted."""
    if urlparse(url).scheme != "https":
        raise RuntimeError(f"モデルの取得はhttpsのみ許可します: {url}")
    return cast("IO[bytes]", urlopen(url, timeout=timeout))  # noqa: S310 -- 固定リリースURLでhttps検証済み


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract(archive_path: Path, destination: Path) -> None:
    with tarfile.open(archive_path, "r:bz2") as archive:
        for member in archive.getmembers():
            member_path = (destination / member.name).resolve()
            if destination.resolve() not in member_path.parents:
                raise RuntimeError("モデルアーカイブに不正なパスが含まれています")
        archive.extractall(destination, filter="data")
