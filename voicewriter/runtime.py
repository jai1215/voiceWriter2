"""런타임 경로 해석, 로깅, 진단 오류 기록 유틸리티."""

from __future__ import annotations

import logging
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from voicewriter.config import AppPaths


def get_app_root() -> Path:
    """포터블(PyInstaller) 또는 소스 실행 시 실행 파일 옆 기준 경로를 반환한다."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_app_paths(root_dir: Path | None = None) -> AppPaths:
    paths = AppPaths(root_dir or get_app_root())
    paths.ensure_dirs()
    return paths


def setup_logging(paths: AppPaths, name: str = "voicewriter") -> logging.Logger:
    """일별 로그 파일(data/logs/voicewriter_YYYY-MM-DD.log)과 콘솔 로거를 설정한다."""
    paths.ensure_dirs()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    date_str = datetime.now().strftime("%Y-%m-%d")
    log_file = paths.logs_dir / f"voicewriter_{date_str}.log"

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)
    return logger


def record_error_diagnostic(
    paths: AppPaths,
    stage: str,
    message: str,
    *,
    exc: BaseException | None = None,
    exit_code: int | None = None,
    diag_file: Path | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """실패 단계, 예외, 프로세스 종료 코드, 진단 파일 위치를 errors.log에 기록한다 (명세서 11장)."""
    paths.ensure_dirs()
    timestamp = datetime.now().isoformat(timespec="seconds")
    lines = [
        f"=== [{timestamp}] stage={stage} ===",
        f"message: {message}",
    ]
    if exit_code is not None:
        lines.append(f"exit_code: {exit_code}")
    if diag_file is not None:
        lines.append(f"diagnostic_file: {diag_file}")
    if extra:
        for k, v in extra.items():
            lines.append(f"{k}: {v}")
    if exc is not None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        lines.append("traceback:")
        lines.append(tb.rstrip())
    lines.append("")

    with open(paths.errors_log, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return paths.errors_log


def open_in_explorer(path: Path) -> None:
    """Windows 탐색기에서 폴더를 연다."""
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(path))
