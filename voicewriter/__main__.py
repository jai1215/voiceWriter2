"""VoiceWriter CLI/GUI 진입점 (포터블 EXE의 --worker 모드 포함)."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        from voicewriter.worker import run_job_file

        return run_job_file(Path(sys.argv[2]))

    from voicewriter.gui import launch_gui

    return launch_gui()


if __name__ == "__main__":
    raise SystemExit(main())
