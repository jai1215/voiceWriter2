"""백그라운드 AI 작업 대기열 및 서브프로세스 관리자 (명세서 5장, 11장)."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from voicewriter.config import AppPaths, AppSettings
from voicewriter.runtime import record_error_diagnostic
from voicewriter.storage import write_json_atomic

logger = logging.getLogger("voicewriter.jobs")


@dataclass
class JobSpec:
    job_id: str
    kind: str  # "transcribe", "translate", "prepare_models"
    session_id: str
    settings: AppSettings
    label: str = ""
    cancelled: bool = False
    created_order: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class JobManager:
    """최종 변환·번역·모델 준비를 FIFO 순서대로 한 번에 하나씩 별도 프로세스로 실행한다."""

    def __init__(
        self,
        paths: AppPaths,
        *,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        worker_command_factory: Callable[[Path], list[str]] | None = None,
    ) -> None:
        self.paths = paths
        self.paths.ensure_dirs()
        self.on_event = on_event
        self._worker_command_factory = worker_command_factory or self._default_worker_cmd

        self._lock = threading.Lock()
        self._queue: deque[JobSpec] = deque()
        self._current_job: JobSpec | None = None
        self._current_proc: subprocess.Popen[str] | None = None
        self._finalizing_sessions: set[str] = set()
        self._wake_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._order_counter = 0

        self._runner_thread = threading.Thread(
            target=self._runner_loop,
            name="voicewriter-job-runner",
            daemon=True,
        )
        self._runner_thread.start()

    @staticmethod
    def _default_worker_cmd(job_file: Path) -> list[str]:
        if getattr(sys, "frozen", False):
            return [sys.executable, "--worker", str(job_file)]
        return [sys.executable, "-m", "voicewriter.worker", str(job_file)]

    def mark_session_finalizing(self, session_id: str) -> None:
        """세션의 실시간 자막 종료 정리가 진행 중임을 표시한다."""
        with self._lock:
            self._finalizing_sessions.add(session_id)
        self._emit({"type": "queue_changed"})

    def mark_session_finalized(self, session_id: str) -> None:
        """세션의 실시간 종료 정리가 끝났음을 알리고 대기 중인 최종 변환을 깨운다."""
        with self._lock:
            self._finalizing_sessions.discard(session_id)
        self._wake_event.set()
        self._emit({"type": "queue_changed"})

    def is_session_busy(self, session_id: str) -> bool:
        """해당 세션이 종료 정리·변환·번역 중이거나 대기 중인지 반환한다 (명세서 5.1, 5.3)."""
        with self._lock:
            if session_id in self._finalizing_sessions:
                return True
            if self._current_job is not None and self._current_job.session_id == session_id:
                return True
            return any(j.session_id == session_id for j in self._queue)

    def get_session_job_state(self, session_id: str) -> str:
        """세션의 작업 상태 반환: 'running', 'queued', 'finalizing', 'idle'."""
        with self._lock:
            if self._current_job is not None and self._current_job.session_id == session_id:
                return "running"
            if session_id in self._finalizing_sessions:
                return "finalizing"
            if any(j.session_id == session_id for j in self._queue):
                return "queued"
            return "idle"

    def has_active_or_pending_jobs(self) -> bool:
        with self._lock:
            return (
                self._current_job is not None
                or len(self._queue) > 0
                or len(self._finalizing_sessions) > 0
            )

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def current_job(self) -> JobSpec | None:
        with self._lock:
            return self._current_job

    def get_queued_session_order(self) -> list[str]:
        """현재 대기열에 등록된 세션 ID 목록을 FIFO 순서대로 반환한다."""
        with self._lock:
            return [j.session_id for j in self._queue if j.session_id]

    def enqueue(
        self,
        kind: str,
        session_id: str,
        settings: AppSettings,
        *,
        label: str = "",
        extra: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """작업을 대기열에 등록한다. 같은 세션의 중복 작업은 차단한다 (명세서 5.1)."""
        with self._lock:
            if session_id:
                # 같은 세션에 이미 실행 중이거나 대기 중인 변환/번역 작업이 있으면 중복 방지
                if self._current_job is not None and self._current_job.session_id == session_id:
                    return False, "해당 세션의 작업이 이미 실행 중입니다."
                if any(j.session_id == session_id for j in self._queue):
                    return False, "해당 세션의 작업이 이미 대기열에 등록되어 있습니다."
            elif kind in {"prepare_models", "install_model"}:
                if self._current_job is not None or len(self._queue) > 0:
                    return False, "다른 변환 작업이 없을 때만 모델 설치/준비를 실행할 수 있습니다."

            self._order_counter += 1
            job = JobSpec(
                job_id=uuid.uuid4().hex[:12],
                kind=kind,
                session_id=session_id,
                settings=settings.copy(),  # 작업 등록 시 설정 복사 (명세서 5.1)
                label=label or kind,
                created_order=self._order_counter,
                extra=dict(extra or {}),
            )
            self._queue.append(job)

        self._wake_event.set()
        self._emit(
            {
                "type": "enqueued",
                "job_id": job.job_id,
                "kind": job.kind,
                "session_id": job.session_id,
                "pending_count": self.pending_count(),
            }
        )
        return True, job.job_id

    def cancel_current(self) -> bool:
        """현재 실행 중인 백그라운드 작업을 취소한다. 다음 대기 작업은 이어서 진행된다 (명세서 5.2, 11장)."""
        with self._lock:
            job = self._current_job
            proc = self._current_proc
            if job is None:
                return False
            job.cancelled = True

        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        return True

    def clear_queue(self) -> int:
        with self._lock:
            count = len(self._queue)
            self._queue.clear()
        self._emit({"type": "queue_changed"})
        return count

    def shutdown(self) -> None:
        """앱 종료 시 대기열 정리 및 현재 작업 취소 (명세서 11장)."""
        self._shutdown_event.set()
        self.clear_queue()
        self.cancel_current()
        self._wake_event.set()
        if self._runner_thread.is_alive():
            self._runner_thread.join(timeout=4.0)

    def _pick_next_ready_job_locked(self) -> JobSpec | None:
        """FIFO 순서를 유지하되, 실시간 종료 정리 중인 세션은 정리가 끝날 때까지 보류한다."""
        for idx, job in enumerate(self._queue):
            if job.session_id and job.session_id in self._finalizing_sessions:
                continue
            del self._queue[idx]
            return job
        return None

    def _runner_loop(self) -> None:
        while not self._shutdown_event.is_set():
            with self._lock:
                job = self._pick_next_ready_job_locked()
                if job is not None:
                    self._current_job = job
                else:
                    self._wake_event.clear()

            if job is None:
                self._wake_event.wait(timeout=0.5)
                continue

            self._execute_job(job)

            with self._lock:
                self._current_job = None
                self._current_proc = None
            self._emit({"type": "queue_changed"})

    def _execute_job(self, job: JobSpec) -> None:
        job_file = self.paths.jobs_dir / f"job_{job.job_id}.json"
        write_json_atomic(
            job_file,
            {
                "job_id": job.job_id,
                "kind": job.kind,
                "session_id": job.session_id,
                "root_dir": str(self.paths.root_dir),
                "settings": job.settings.to_dict(),
                "extra": job.extra,
            },
        )

        self._emit(
            {
                "type": "started",
                "job_id": job.job_id,
                "kind": job.kind,
                "session_id": job.session_id,
                "stage": f"{job.label} 시작",
                "percent": -1 if job.kind == "prepare_models" else 0,
                "pending_count": self.pending_count(),
            }
        )

        cmd = self._worker_command_factory(job_file)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        got_terminal_event = False
        last_stage = job.label

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=creationflags,
            )
            with self._lock:
                self._current_proc = proc

            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    logger.info("worker stdout(%s): %s", job.job_id, line)
                    continue
                ev.setdefault("job_id", job.job_id)
                ev.setdefault("session_id", job.session_id)
                ev.setdefault("kind", job.kind)
                if ev.get("type") == "progress":
                    last_stage = str(ev.get("stage", last_stage))
                elif ev.get("type") in {"done", "error"}:
                    got_terminal_event = True
                self._emit(ev)

            stderr_text = ""
            if proc.stderr is not None:
                try:
                    stderr_text = proc.stderr.read().strip()
                except Exception:
                    pass
            exit_code = proc.wait()

            if job.cancelled:
                self._emit(
                    {
                        "type": "cancelled",
                        "job_id": job.job_id,
                        "kind": job.kind,
                        "session_id": job.session_id,
                        "stage": "작업 취소됨",
                    }
                )
                return

            if exit_code != 0 and not got_terminal_event:
                # AI 라이브러리 비정상 종료(크래시 등) — 명세서 11장, 시나리오 17
                msg = f"작업 프로세스가 비정상 종료되었습니다 (종료 코드: {exit_code})."
                if stderr_text:
                    msg += f"\n{stderr_text[-400:]}"
                diag = record_error_diagnostic(
                    self.paths,
                    stage=last_stage,
                    message=msg,
                    exit_code=exit_code,
                    diag_file=job_file,
                    extra={"job_id": job.job_id, "kind": job.kind, "session_id": job.session_id},
                )
                self._emit(
                    {
                        "type": "error",
                        "job_id": job.job_id,
                        "kind": job.kind,
                        "session_id": job.session_id,
                        "stage": last_stage,
                        "exit_code": exit_code,
                        "message": msg,
                        "diagnostic_file": str(diag),
                    }
                )
        except Exception as exc:
            diag = record_error_diagnostic(
                self.paths,
                stage=last_stage,
                message=f"작업 프로세스 실행 오류: {exc}",
                exc=exc,
                diag_file=job_file,
                extra={"job_id": job.job_id, "kind": job.kind, "session_id": job.session_id},
            )
            self._emit(
                {
                    "type": "error",
                    "job_id": job.job_id,
                    "kind": job.kind,
                    "session_id": job.session_id,
                    "stage": last_stage,
                    "message": str(exc),
                    "diagnostic_file": str(diag),
                }
            )

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:
                logger.exception("JobManager 이벤트 콜백 오류")
