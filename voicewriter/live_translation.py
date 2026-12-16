"""실시간 자막 영어 → 한국어 비동기 번역 워커 (명세서 8장)."""

from __future__ import annotations

import logging
import queue
import threading
from typing import Callable

from voicewriter.config import AppPaths
from voicewriter.models import is_model_ready
from voicewriter.translation import QuickMTTranslator, is_english_only_text

logger = logging.getLogger("voicewriter.live_translation")


class LiveTranslationWorker:
    """안정된 영어 실시간 자막을 백그라운드에서 번역하고, 원문 수정 시 재번역을 반영한다."""

    def __init__(
        self,
        session_id: str,
        paths: AppPaths,
        *,
        model_key: str = "quickmt-en-ko",
        on_translated: Callable[[str, int, str, str], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
    ) -> None:
        self.session_id = session_id
        self.paths = paths
        self.model_key = model_key
        self.on_translated = on_translated
        self.on_error = on_error

        self._queue: queue.Queue[tuple[int, str] | None] = queue.Queue()
        self._last_submitted: dict[int, str] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._translator: QuickMTTranslator | None = None

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run,
            name=f"live-trans-{self.session_id}",
            daemon=True,
        )
        self._thread.start()

    def submit(self, segment_id: int, text: str) -> None:
        cleaned = (text or "").strip()
        if not is_english_only_text(cleaned):
            return
        if self._last_submitted.get(segment_id) == cleaned:
            return
        self._last_submitted[segment_id] = cleaned
        self._queue.put((segment_id, cleaned))

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self._queue.put(None)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        # 첫 자막을 기다리는 동안 이미 설치된 번역기만 미리 로드한다.
        if is_model_ready(self.paths, self.model_key):
            try:
                self._translator = QuickMTTranslator(self.paths, model_key=self.model_key)
            except Exception:
                logger.warning("번역기 사전 로드 실패, 첫 요청에서 재시도합니다.", exc_info=True)
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if item is None:
                break
            seg_id, src_text = item
            # 같은 세그먼트의 최신 원문으로 이미 덮어쓰였으면 이전 요청 건너뜀
            if self._last_submitted.get(seg_id) != src_text:
                continue
            try:
                if self._translator is None:
                    self._translator = QuickMTTranslator(self.paths, model_key=self.model_key)
                ko_text = self._translator.translate_one(src_text)
                if ko_text and self.on_translated is not None:
                    self.on_translated(self.session_id, seg_id, src_text, ko_text)
            except Exception as exc:
                logger.exception("실시간 번역 오류(%s)", self.session_id)
                if self.on_error is not None:
                    self.on_error(self.session_id, f"실시간 번역 오류: {exc}")
                # 오류 후 다음 요청이 계속 실패하지 않도록 잠시 대기
                self._stop_event.wait(1.0)
