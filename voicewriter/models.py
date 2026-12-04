"""로컬 모델(SenseVoice, Parakeet TDT v3, Zipformer, Whisper, QuickMT, NLLB) 경로 관리 및 다운로드."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from voicewriter.config import AppPaths

logger = logging.getLogger("voicewriter.models")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    repo_id: str
    local_subdir: str
    required_files: tuple[str, ...]
    optional_files: tuple[str, ...] = ()


# 고정된 버전의 ONNX / 번역 모델 카탈로그 (명세서 13장)
MODEL_CATALOG: dict[str, ModelSpec] = {
    "sensevoice": ModelSpec(
        key="sensevoice",
        display_name="SenseVoice Small (다국어 ONNX int8)",
        repo_id="csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        local_subdir="sherpa/sensevoice",
        required_files=("model.int8.onnx", "tokens.txt"),
    ),
    "parakeet-tdt-v3": ModelSpec(
        key="parakeet-tdt-v3",
        display_name="NVIDIA Parakeet TDT 0.6B v3 (최신 ONNX int8)",
        repo_id="csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        local_subdir="sherpa/parakeet-tdt-v3",
        required_files=(
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "joiner.int8.onnx",
            "tokens.txt",
        ),
    ),
    "zipformer-ko": ModelSpec(
        key="zipformer-ko",
        display_name="한국어 Zipformer (0.5초 스트리밍 ONNX int8)",
        repo_id="csukuangfj/sherpa-onnx-streaming-zipformer-korean-2024-06-16",
        local_subdir="sherpa/zipformer-ko",
        required_files=(
            "encoder-epoch-99-avg-1.int8.onnx",
            "decoder-epoch-99-avg-1.onnx",
            "joiner-epoch-99-avg-1.int8.onnx",
            "tokens.txt",
        ),
    ),
    "quickmt-en-ko": ModelSpec(
        key="quickmt-en-ko",
        display_name="QuickMT 영어→한국어 (CTranslate2 int8)",
        repo_id="quickmt/quickmt-en-ko",
        local_subdir="translation/quickmt-en-ko",
        required_files=(
            "model.bin",
            "shared_vocabulary.json",
            "config.json",
            "src.spm.model",
            "tgt.spm.model",
        ),
        optional_files=("source_vocabulary.json", "target_vocabulary.json", "vocabulary.json"),
    ),
}

WHISPER_REPOS: dict[str, str] = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "large-v3": "Systran/faster-whisper-large-v3",
}


def get_model_dir(paths: AppPaths, key: str) -> Path:
    if key in MODEL_CATALOG:
        return paths.models_dir / MODEL_CATALOG[key].local_subdir
    if key == "moonshine-streaming-medium":
        return paths.models_dir / "moonshine"
    if key.startswith("whisper-"):
        wname = key.removeprefix("whisper-")
        return paths.models_dir / "whisper" / wname
    if key in WHISPER_REPOS:
        return paths.models_dir / "whisper" / key
    return paths.models_dir / key


def is_model_ready(paths: AppPaths, key: str) -> bool:
    """이미 로컬에 저장된 모델 파일이 모두 존재하는지 확인한다 (오프라인 우선 — 명세서 13장)."""
    mdir = get_model_dir(paths, key)
    if key == "moonshine-streaming-medium":
        return mdir.exists() and (any(mdir.rglob("*.ort")) or any(mdir.rglob("*.onnx")))
    if key in MODEL_CATALOG:
        spec = MODEL_CATALOG[key]
        if key == "quickmt-en-ko":
            has_bin = (mdir / "model.bin").exists()
            has_spm = (mdir / "src.spm.model").exists() or any(mdir.glob("*.spm*")) or any(
                mdir.glob("*.model")
            )
            return has_bin and has_spm
        return all((mdir / f).exists() for f in spec.required_files)
    # Whisper 계열
    return (mdir / "model.bin").exists() and (mdir / "config.json").exists()


def ensure_moonshine_model(
    paths: AppPaths,
    language: str = "en",
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[Path, Any]:
    """Moonshine Streaming Medium (245M) 모델을 data/models/moonshine/에 준비한다."""
    from moonshine_voice import ModelArch, get_model_for_language

    cache_root = paths.models_dir / "moonshine"
    cache_root.mkdir(parents=True, exist_ok=True)

    # 영어/자동은 공식 MEDIUM_STREAMING (245M) 사용, 한국어 명시 시 ko 모델 자동 매핑
    lang = "ko" if language == "ko" else "en"
    wanted_arch = ModelArch.MEDIUM_STREAMING if lang == "en" else None

    # 이미 로컬에 다운로드된 모델 폴더가 있으면 네트워크 호출 없이 즉시 반환 (오프라인 우선)
    if lang == "en":
        for cfg in cache_root.rglob("streaming_config.json"):
            mdir = cfg.parent
            if (mdir / "encoder.ort").exists() and (mdir / "tokenizer.bin").exists():
                return mdir, ModelArch.MEDIUM_STREAMING

    def _on_prog(frac: float, fname: str) -> None:
        if progress_cb:
            progress_cb(f"Moonshine Streaming Medium 준비 중 ({int(frac * 100)}%): {fname}")

    if progress_cb:
        progress_cb("Moonshine Streaming Medium (245M) 모델 확인 중...")

    model_path, actual_arch = get_model_for_language(
        wanted_language=lang,
        wanted_model_arch=wanted_arch,
        cache_root=cache_root,
        on_progress=_on_prog if progress_cb else None,
    )
    return Path(model_path), actual_arch


def ensure_catalog_model(
    paths: AppPaths,
    key: str,
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """카탈로그 모델이 로컬에 없으면 HuggingFace Hub에서 필요한 파일만 다운로드한다."""
    spec = MODEL_CATALOG[key]
    mdir = get_model_dir(paths, key)
    mdir.mkdir(parents=True, exist_ok=True)

    if is_model_ready(paths, key):
        return mdir

    if progress_cb:
        progress_cb(f"{spec.display_name} 모델 다운로드 중...")

    from huggingface_hub import hf_hub_download, snapshot_download

    if key == "quickmt-en-ko":
        # QuickMT 저장소는 파일 구성이 버전마다 약간 다를 수 있어 필요한 패턴을 받는다.
        snapshot_download(
            repo_id=spec.repo_id,
            local_dir=str(mdir),
            allow_patterns=["*.bin", "*.json", "*.model", "*.spm*", "*.txt", "eole-model/*"],
        )
        # 하위 폴더에 들어간 파일이 있으면 루트로 정리
        for sub in mdir.rglob("model.bin"):
            if sub.parent != mdir:
                for child in sub.parent.iterdir():
                    target = mdir / child.name
                    if child.is_file() and not target.exists():
                        child.replace(target)
                break
        return mdir

    for fname in spec.required_files:
        target = mdir / fname
        if target.exists():
            continue
        if progress_cb:
            progress_cb(f"{spec.display_name}: {fname} 다운로드 중...")
        hf_hub_download(
            repo_id=spec.repo_id,
            filename=fname,
            local_dir=str(mdir),
        )
    return mdir


def ensure_whisper_model(
    paths: AppPaths,
    model_size: str,
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """faster-whisper 모델을 data/models/whisper/<size>에 준비한다."""
    size = model_size.removeprefix("whisper-")
    mdir = paths.models_dir / "whisper" / size
    mdir.mkdir(parents=True, exist_ok=True)
    if is_model_ready(paths, size):
        return mdir

    repo_id = WHISPER_REPOS.get(size, size)
    if progress_cb:
        progress_cb(f"Whisper {size} 모델 다운로드 중...")
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(mdir),
        allow_patterns=["model.bin", "config.json", "tokenizer.json", "vocabulary.*", "preprocessor_config.json"],
    )
    return mdir


def prepare_selected_models(
    paths: AppPaths,
    *,
    live_enabled: bool,
    live_model: str,
    final_model: str,
    translate_en_to_ko: bool,
    translation_model: str = "quickmt-en-ko",
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, str]:
    """선택된 실시간 STT, 최종 변환, 번역 모델을 준비하고 로컬 경로 맵을 반환한다 (명세서 13장)."""
    results: dict[str, str] = {}

    if live_enabled:
        if live_model == "moonshine-streaming-medium":
            p, _arch = ensure_moonshine_model(paths, language="en", progress_cb=progress_cb)
            results[f"live:{live_model}"] = str(p)
        elif live_model in MODEL_CATALOG:
            p = ensure_catalog_model(paths, live_model, progress_cb=progress_cb)
            results[f"live:{live_model}"] = str(p)
        elif live_model.startswith("whisper-"):
            p = ensure_whisper_model(paths, live_model, progress_cb=progress_cb)
            results[f"live:{live_model}"] = str(p)

    if final_model in MODEL_CATALOG:
        p = ensure_catalog_model(paths, final_model, progress_cb=progress_cb)
        results[f"final:{final_model}"] = str(p)
    else:
        p = ensure_whisper_model(paths, final_model, progress_cb=progress_cb)
        results[f"final:{final_model}"] = str(p)

    if translate_en_to_ko and translation_model in MODEL_CATALOG:
        p = ensure_catalog_model(paths, translation_model, progress_cb=progress_cb)
        results[f"translation:{translation_model}"] = str(p)

    return results


# 모델 관리 UI용 전체 관리 목록
MANAGEABLE_MODELS: list[tuple[str, str, str]] = [
    ("moonshine-streaming-medium", "실시간 STT", "Moonshine Streaming Medium (245M · 기본)"),
    ("sensevoice", "실시간 STT", "SenseVoice Small (다국어 ONNX int8)"),
    ("parakeet-tdt-v3", "실시간/최종 STT", "NVIDIA Parakeet TDT 0.6B v3 (ONNX int8)"),
    ("zipformer-ko", "실시간 STT", "한국어 Zipformer (0.5초 스트리밍)"),
    ("whisper-tiny", "실시간 Whisper", "Whisper tiny"),
    ("base", "최종/실시간 Whisper", "Whisper base"),
    ("small", "최종/실시간 Whisper", "Whisper small (기본 최종)"),
    ("medium", "최종 Whisper", "Whisper medium"),
    ("large-v3-turbo", "최종/실시간 Whisper", "Whisper large-v3-turbo"),
    ("large-v3", "최종 Whisper", "Whisper large-v3"),
    ("quickmt-en-ko", "번역 (영→한)", "QuickMT En→Ko (CTranslate2 int8)"),
]


def get_dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def format_size_mb(size_bytes: int) -> str:
    if size_bytes <= 0:
        return "-"
    mb = size_bytes / (1024 * 1024)
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    return f"{mb:.1f} MB"


def list_manageable_models(paths: AppPaths) -> list[dict[str, Any]]:
    """설치 가능/설치된 전체 모델 목록과 용량 정보를 반환한다."""
    rows: list[dict[str, Any]] = []
    for key, category, name in MANAGEABLE_MODELS:
        mdir = get_model_dir(paths, key)
        installed = is_model_ready(paths, key)
        size_bytes = get_dir_size_bytes(mdir) if installed else 0
        rows.append(
            {
                "key": key,
                "category": category,
                "name": name,
                "installed": installed,
                "size_bytes": size_bytes,
                "size_text": format_size_mb(size_bytes),
                "path": str(mdir),
            }
        )
    return rows


def install_single_model(
    paths: AppPaths,
    model_key: str,
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """지정한 단일 모델 키를 로컬 data/models/에 설치한다."""
    if model_key == "moonshine-streaming-medium":
        p, _arch = ensure_moonshine_model(paths, language="en", progress_cb=progress_cb)
        return p
    if model_key in MODEL_CATALOG:
        return ensure_catalog_model(paths, model_key, progress_cb=progress_cb)
    return ensure_whisper_model(paths, model_key, progress_cb=progress_cb)


def delete_model(paths: AppPaths, model_key: str) -> bool:
    """로컬에 설치된 모델 폴더를 삭제한다. data/models/ 내부인지 안전 검증 후 제거한다."""
    mdir = get_model_dir(paths, model_key).resolve()
    models_root = paths.models_dir.resolve()
    if models_root not in mdir.parents:
        raise ValueError(f"안전하지 않은 모델 경로입니다: {mdir}")
    if not mdir.exists():
        return False
    shutil.rmtree(mdir)
    return True
