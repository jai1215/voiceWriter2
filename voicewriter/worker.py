"""별도 서브프로세스로 실행되는 AI 작업 워커 (최종 변환 / 저장 기록 번역 / 모델 준비).

AI 라이브러리가 비정상 종료되더라도 메인 GUI 앱과 녹음에 영향을 주지 않도록 프로세스를 격리한다 (명세서 11장).
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any

from voicewriter.config import AppPaths, AppSettings
from voicewriter.models import install_single_model, prepare_selected_models
from voicewriter.runtime import record_error_diagnostic
from voicewriter.storage import SessionStorage
from voicewriter.transcribe import transcribe_session
from voicewriter.translation import translate_transcript_segments


def _emit(event: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def run_job_file(job_file: Path) -> int:
    with open(job_file, "r", encoding="utf-8") as f:
        spec = json.load(f)

    job_id = str(spec["job_id"])
    kind = str(spec["kind"])
    session_id = str(spec.get("session_id", ""))
    paths = AppPaths(Path(spec["root_dir"]))
    paths.ensure_dirs()
    settings = AppSettings.from_dict(spec.get("settings", {}))

    stage = "초기화"
    try:
        if kind == "transcribe":
            stage = "전체 음성 변환"

            def _prog(st: str, pct: int) -> None:
                nonlocal stage
                stage = st
                _emit(
                    {
                        "type": "progress",
                        "job_id": job_id,
                        "session_id": session_id,
                        "stage": st,
                        "percent": pct,
                    }
                )

            result = transcribe_session(
                session_id,
                paths,
                settings,
                progress_cb=_prog,
            )
            _emit(
                {
                    "type": "done",
                    "job_id": job_id,
                    "session_id": session_id,
                    "kind": kind,
                    "no_speech_detected": bool(result.get("no_speech_detected", False)),
                    "warnings": result.get("warnings", []),
                }
            )
            return 0

        if kind == "translate":
            stage = "저장 기록 번역"
            storage = SessionStorage(paths)
            source_kind, data = storage.load_best_transcript(session_id)
            if data is None:
                raise FileNotFoundError("번역할 전사 기록이 없습니다.")

            _emit(
                {
                    "type": "progress",
                    "job_id": job_id,
                    "session_id": session_id,
                    "stage": "영어 → 한국어 번역 중",
                    "percent": 10,
                }
            )
            translated = translate_transcript_segments(
                data,
                paths,
                model_key=settings.translation_model,
                progress_cb=lambda frac: _emit(
                    {
                        "type": "progress",
                        "job_id": job_id,
                        "session_id": session_id,
                        "stage": "영어 → 한국어 번역 중",
                        "percent": 10 + int(frac * 85),
                    }
                ),
            )
            if source_kind == "final":
                storage.save_final_transcript(session_id, translated)
            else:
                storage.save_live_transcript(session_id, translated, translated=True)

            _emit(
                {
                    "type": "done",
                    "job_id": job_id,
                    "session_id": session_id,
                    "kind": kind,
                }
            )
            return 0

        if kind == "prepare_models":
            stage = "모델 준비"
            _emit(
                {
                    "type": "progress",
                    "job_id": job_id,
                    "session_id": session_id,
                    "stage": "모델 준비 중...",
                    "percent": -1,  # indeterminate 표시 (명세서 11장)
                }
            )
            prepared = prepare_selected_models(
                paths,
                live_enabled=settings.live_enabled,
                live_model=settings.live_model,
                final_model=settings.final_model,
                translate_en_to_ko=settings.translate_en_to_ko,
                translation_model=settings.translation_model,
                progress_cb=lambda msg: _emit(
                    {
                        "type": "progress",
                        "job_id": job_id,
                        "session_id": session_id,
                        "stage": msg,
                        "percent": -1,
                    }
                ),
            )
            _emit(
                {
                    "type": "done",
                    "job_id": job_id,
                    "session_id": session_id,
                    "kind": kind,
                    "prepared": prepared,
                }
            )
            return 0

        if kind == "install_model":
            model_key = str(spec.get("extra", {}).get("model_key", "") or session_id)
            stage = f"모델 설치 ({model_key})"
            _emit(
                {
                    "type": "progress",
                    "job_id": job_id,
                    "session_id": "",
                    "stage": f"{model_key} 설치 중...",
                    "percent": -1,
                }
            )
            installed_path = install_single_model(
                paths,
                model_key,
                progress_cb=lambda msg: _emit(
                    {
                        "type": "progress",
                        "job_id": job_id,
                        "session_id": "",
                        "stage": msg,
                        "percent": -1,
                    }
                ),
            )
            _emit(
                {
                    "type": "done",
                    "job_id": job_id,
                    "session_id": "",
                    "kind": kind,
                    "model_key": model_key,
                    "path": str(installed_path),
                }
            )
            return 0

        raise ValueError(f"알 수 없는 작업 유형: {kind}")

    except Exception as exc:
        diag = record_error_diagnostic(
            paths,
            stage=stage,
            message=str(exc),
            exc=exc,
            exit_code=1,
            diag_file=job_file,
            extra={"job_id": job_id, "kind": kind, "session_id": session_id},
        )
        _emit(
            {
                "type": "error",
                "job_id": job_id,
                "session_id": session_id,
                "kind": kind,
                "stage": stage,
                "message": str(exc),
                "traceback": traceback.format_exc(),
                "diagnostic_file": str(diag),
            }
        )
        return 1


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python -m voicewriter.worker <job_spec.json>", file=sys.stderr)
        return 2
    return run_job_file(Path(sys.argv[1]))


if __name__ == "__main__":
    raise SystemExit(main())
