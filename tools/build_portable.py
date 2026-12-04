"""PyInstaller를 사용해 Python 별도 설치 없이 실행되는 포터블 폴더를 빌드한다 (명세서 14장)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist" / "VoiceWriter"


def build_portable() -> Path:
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name",
        "VoiceWriter",
        "--collect-all",
        "sherpa_onnx",
        "--collect-all",
        "moonshine_voice",
        "--collect-all",
        "faster_whisper",
        "--collect-all",
        "ctranslate2",
        "--collect-all",
        "pyaudiowpatch",
        "--add-data",
        f"{ROOT / 'voicewriter' / 'assets'};voicewriter/assets",
        "--hidden-import",
        "voicewriter.worker",
        str(ROOT / "run_voicewriter.py"),
    ]
    print("실행 명령:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    return DIST_DIR


if __name__ == "__main__":
    out = build_portable()
    print(f"포터블 빌드 완료: {out}")
