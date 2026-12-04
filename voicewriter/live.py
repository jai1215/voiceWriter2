"""실시간 자막 처리 파이프라인 (SenseVoice, Parakeet TDT v3, 한국어 Zipformer, Whisper — 명세서 6장)."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

from voicewriter.chunks import LiveAudioBuffer, LiveSegmentMerger
from voicewriter.config import AppPaths, AppSettings, LIVE_FINALIZE_TIMEOUT_SEC
from voicewriter.fast_stt import BaseLiveSTTEngine, create_live_stt_engine, pcm16_to_float16k
from voicewriter.live_translation import LiveTranslationWorker
from voicewriter.storage import SessionStorage

logger = logging.getLogger("voicewriter.live")


class LiveTranscriber:
    """녹음 중 입력별 실시간 자막과 실시간 영→한 번역을 처리한다.

    세션 ID를 모든 이벤트에 포함하여 이전 세션의 늦은 이벤트가 새 세션에 적용되는 것을 방지한다.
    """

    def __init__(
        self,
        session_id: str,
        paths: AppPaths,
        settings: AppSettings,
        *,
        on_segments_updated: Callable[[str, list[dict[str, Any]], float], None] | None = None,
        on_status: Callable[[str, str], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
        on_finalized: Callable[[str], None] | None = None,
    ) -> None:
        self.session_id = session_id
        self.paths = paths
        self.settings = settings.copy()
        self.storage = SessionStorage(paths)
        self.on_segments_updated = on_segments_updated
        self.on_status = on_status
        self.on_error = on_error
        self.on_finalized = on_finalized

        self._buffers: dict[str, LiveAudioBuffer] = {}
        self._streams: dict[str, Any] = {}
        self._merger = LiveSegmentMerger()
        self._engine: BaseLiveSTTEngine | None = None
        self._translator: LiveTranslationWorker | None = None

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_monotonic = time.monotonic()
        self._latest_elapsed = 0.0
        self._last_error: str = ""

    def start(self) -> None:
        self._start_monotonic = time.monotonic()
        if self.settings.translate_en_to_ko:
            self._translator = LiveTranslationWorker(
                self.session_id,
                self.paths,
                model_key=self.settings.translation_model,
                on_translated=self._handle_live_translated,
                on_error=self._emit_error,
            )
            self._translator.start()

        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"live-stt-{self.session_id}",
            daemon=True,
        )
        self._thread.start()

    def feed_pcm(
        self,
        source: str,
        pcm_bytes: bytes,
        sample_rate: int,
        channels: int,
        elapsed_sec: float,
    ) -> None:
        """오디오 녹음 콜백에서 호출된다. 빠르게 16kHz 변환 후 입력별 버퍼에 추가한다."""
        if self._stop_event.is_set():
            return
        self._latest_elapsed = max(self._latest_elapsed, elapsed_sec)
        audio_16k = pcm16_to_float16k(pcm_bytes, sample_rate, channels)
        if audio_16k.size == 0:
            return
        buf = self._buffers.get(source)
        if buf is None:
            buf = LiveAudioBuffer(source=source)
            self._buffers[source] = buf
        buf.append(audio_16k)

    def stop_async(self) -> None:
        """녹음 종료 후 백그라운드에서 미처리 자막을 제한 시간 내 정리하고 저장한다 (명세서 5.1, 6장)."""
        self._stop_event.set()
        threading.Thread(
            target=self._finalize_worker,
            name=f"live-finalize-{self.session_id}",
            daemon=True,
        ).start()

    def _finalize_worker(self) -> None:
        try:
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=LIVE_FINALIZE_TIMEOUT_SEC)
            segments = self._merger.finalize_all()
            if self._translator is not None:
                for seg in segments:
                    self._translator.submit(int(seg["id"]), str(seg.get("text", "")))
                self._translator.stop(timeout=5.0)
                segments = self._merger.get_segments()

            self._save_live_snapshot(segments)
            if self.on_segments_updated is not None:
                self.on_segments_updated(self.session_id, segments, 0.0)
        except Exception as exc:
            logger.exception("실시간 자막 종료 정리 오류(%s)", self.session_id)
            self._emit_error(self.session_id, f"실시간 자막 종료 정리 오류: {exc}")
        finally:
            if self.on_finalized is not None:
                try:
                    self.on_finalized(self.session_id)
                except Exception:
                    logger.exception("실시간 종료 완료 콜백 오류")

    def _run_loop(self) -> None:
        interval = self.settings.effective_live_interval()
        self._emit_status(f"실시간 자막 모델 준비 중 ({self.settings.live_model})...")
        try:
            self._engine = create_live_stt_engine(
                self.paths,
                self.settings.live_model,
                compute_req=self.settings.stt_compute,
                language=self.settings.language,
            )
            self._emit_status(f"실시간 자막 활성 ({self.settings.live_model})")
        except Exception as exc:
            logger.exception("실시간 자막 엔진 초기화 실패(%s)", self.session_id)
            self._last_error = str(exc)
            self._emit_error(
                self.session_id,
                f"실시간 자막 엔진 초기화 실패 (원본 녹음은 계속됩니다): {exc}",
            )
            return

        while not self._stop_event.is_set():
            cycle_start = time.monotonic()
            self._process_buffers_once()
            elapsed_cycle = time.monotonic() - cycle_start
            sleep_sec = max(0.05, interval - elapsed_cycle)
            self._stop_event.wait(sleep_sec)

        # 종료 직전 남은 오디오 한 번 더 처리 후 엔진 리소스 정리
        try:
            self._process_buffers_once(final_pass=True)
        except Exception as exc:
            logger.warning("실시간 자막 최종 정리 패스 오류: %s", exc)
        finally:
            if self._engine is not None:
                try:
                    self._engine.close()
                except Exception:
                    pass
                self._engine = None

    def _process_buffers_once(self, *, final_pass: bool = False) -> None:
        if self._engine is None:
            return
        now_elapsed = max(self._latest_elapsed, time.monotonic() - self._start_monotonic)

        for source, buf in list(self._buffers.items()):
            try:
                if self._engine.is_streaming:
                    audio, start_s, end_s = buf.pop_new_audio()
                    if audio.size < 800 and not final_pass:
                        continue
                    stream = self._streams.get(source)
                    if stream is None:
                        stream = self._engine.create_stream()
                        self._streams[source] = stream
                    text = self._engine.feed_stream(stream, audio)
                    if text:
                        segs = self._merger.update_from_window(
                            source=source,
                            start_sec=start_s,
                            end_sec=end_s,
                            text=text,
                            provisional=not final_pass,
                        )
                        latency = max(0.0, now_elapsed - end_s)
                        self._on_new_segments(segs, latency)
                else:
                    audio, start_s, end_s, new_samples = buf.snapshot_window()
                    if new_samples < 3200 and not final_pass:
                        continue
                    # 처리가 심하게 밀린 경우(> 16초 지연) 생략 안내 표시 (명세서 6장)
                    if (now_elapsed - end_s) > 16.0 and not final_pass:
                        segs = self._merger.add_skipped_notice(source, start_s, end_s)
                        self._on_new_segments(segs, max(0.0, now_elapsed - end_s))
                        continue
                    res = self._engine.transcribe_window(audio, language=self.settings.language)
                    if res.text:
                        segs = self._merger.update_from_window(
                            source=source,
                            start_sec=start_s,
                            end_sec=end_s,
                            text=res.text,
                            provisional=not final_pass,
                        )
                        latency = max(0.0, (time.monotonic() - self._start_monotonic) - end_s)
                        self._on_new_segments(segs, latency)
            except Exception as exc:
                logger.exception("실시간 자막 추론 오류(%s/%s)", self.session_id, source)
                self._emit_error(
                    self.session_id,
                    f"실시간 자막 처리 오류 (원본 녹음은 계속됩니다): {exc}",
                )

    def _on_new_segments(self, segments: list[dict[str, Any]], latency_sec: float) -> None:
        if self._translator is not None:
            for seg in segments:
                # 확정되었거나 원문이 충분히 모인 경우 번역 요청 (명세서 8장)
                if not seg.get("provisional", True) or len(str(seg.get("text", ""))) >= 20:
                    self._translator.submit(int(seg["id"]), str(seg.get("text", "")))
        self._save_live_snapshot(segments)
        if self.on_segments_updated is not None:
            self.on_segments_updated(self.session_id, segments, round(latency_sec, 2))

    def _handle_live_translated(self, session_id: str, seg_id: int, src_text: str, ko_text: str) -> None:
        if session_id != self.session_id:
            return
        if self._merger.apply_translation(seg_id, src_text, ko_text):
            segs = self._merger.get_segments()
            self._save_live_snapshot(segs, translated=True)
            if self.on_segments_updated is not None:
                self.on_segments_updated(self.session_id, segs, 0.0)

    def _save_live_snapshot(self, segments: list[dict[str, Any]], *, translated: bool = False) -> None:
        payload = {
            "session_id": self.session_id,
            "segments": segments,
            "speaker_names": {},
            "settings": self.settings.to_dict(),
            "translation_requested": self.settings.translate_en_to_ko,
            "translation_model": self.settings.translation_model if self.settings.translate_en_to_ko else "",
        }
        try:
            self.storage.save_live_transcript(self.session_id, payload, translated=translated)
        except Exception:
            logger.exception("실시간 자막 저장 실패(%s)", self.session_id)

    def _emit_status(self, text: str) -> None:
        if self.on_status is not None:
            self.on_status(self.session_id, text)

    def _emit_error(self, session_id: str, message: str) -> None:
        if self.on_error is not None:
            self.on_error(session_id, message)
