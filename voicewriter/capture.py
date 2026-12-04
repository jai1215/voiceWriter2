"""WASAPI 마이크 및 PC 소리(Loopback) 동시 녹음, WAV PCM 16-bit 저장, 무음 패딩 및 음량 모니터링."""

from __future__ import annotations

import logging
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from voicewriter.audio import AudioDeviceInfo, classify_input_level, pcm16_rms_dbfs_and_norm

logger = logging.getLogger("voicewriter.capture")


@dataclass
class TrackCaptureState:
    source: str  # "microphone" or "system"
    device: AudioDeviceInfo
    wav_path: Path
    sample_rate: int
    channels: int
    offset_sec: float = 0.0
    frames_written: int = 0
    last_received_monotonic: float | None = None
    last_dbfs: float = -60.0
    last_norm: float = 0.0
    overflow_count: int = 0
    error: str | None = None
    _wav: wave.Wave_write | None = field(default=None, repr=False)
    _stream: Any = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class AudioRecorder:
    """마이크와 PC 소리를 동시에 녹음하여 세션 폴더에 WAV PCM 16-bit로 저장한다 (명세서 4장)."""

    def __init__(
        self,
        session_id: str,
        session_dir: Path,
        *,
        mic_device: AudioDeviceInfo | None = None,
        system_device: AudioDeviceInfo | None = None,
        on_pcm_chunk: Callable[[str, bytes, int, int, float], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
    ) -> None:
        self.session_id = session_id
        self.session_dir = Path(session_dir)
        self.mic_device = mic_device
        self.system_device = system_device
        self.on_pcm_chunk = on_pcm_chunk
        self.on_error = on_error

        self._pa: Any = None
        self._tracks: dict[str, TrackCaptureState] = {}
        self._start_monotonic: float | None = None
        self._stop_monotonic: float | None = None
        self._paused: bool = False
        self._pause_started_monotonic: float | None = None
        self._paused_total_sec: float = 0.0
        self._is_recording = False
        self._error_reported = False
        self._state_lock = threading.Lock()

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    @property
    def is_paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        """녹음을 일시정지한다."""
        with self._state_lock:
            if not self._is_recording or self._paused:
                return
            self._paused = True
            self._pause_started_monotonic = time.monotonic()

    def resume(self) -> None:
        """일시정지된 녹음을 재개한다."""
        with self._state_lock:
            if not self._is_recording or not self._paused:
                return
            if self._pause_started_monotonic is not None:
                self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_monotonic)
            self._pause_started_monotonic = None
            self._paused = False

    @property
    def elapsed_seconds(self) -> float:
        if self._start_monotonic is None:
            return 0.0
        end = self._stop_monotonic if self._stop_monotonic is not None else time.monotonic()
        paused = self._paused_total_sec
        if self._paused and self._pause_started_monotonic is not None and self._stop_monotonic is None:
            paused += max(0.0, end - self._pause_started_monotonic)
        return max(0.0, end - self._start_monotonic - paused)

    def start(self) -> None:
        import pyaudiowpatch as pyaudio

        if self.mic_device is None and self.system_device is None:
            raise ValueError("최소 한 개의 입력 장치가 필요합니다.")

        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._pa = pyaudio.PyAudio()
        self._start_monotonic = time.monotonic()
        self._stop_monotonic = None
        self._is_recording = True

        targets: list[tuple[str, AudioDeviceInfo, str]] = []
        if self.mic_device is not None:
            targets.append(("microphone", self.mic_device, "microphone.wav"))
        if self.system_device is not None:
            targets.append(("system", self.system_device, "system.wav"))

        try:
            for source, dev, fname in targets:
                wav_path = self.session_dir / fname
                sr = max(8000, int(dev.sample_rate))
                ch = min(2, max(1, int(dev.channels)))

                wf = wave.open(str(wav_path), "wb")
                wf.setnchannels(ch)
                wf.setsampwidth(2)  # PCM 16-bit
                wf.setframerate(sr)

                offset_sec = max(0.0, time.monotonic() - self._start_monotonic)
                state = TrackCaptureState(
                    source=source,
                    device=dev,
                    wav_path=wav_path,
                    sample_rate=sr,
                    channels=ch,
                    offset_sec=round(offset_sec, 4),
                    _wav=wf,
                )

                frames_per_buffer = max(512, int(sr * 0.05))  # 약 50ms 버퍼

                def _make_callback(st: TrackCaptureState):
                    def _callback(in_data, frame_count, time_info, status_flags):
                        if not self._is_recording:
                            return (None, pyaudio.paComplete)
                        if self._paused:
                            return (None, pyaudio.paContinue)
                        try:
                            if status_flags & pyaudio.paInputOverflow:
                                st.overflow_count += 1
                                if st.overflow_count >= 50:
                                    self._handle_stream_error(
                                        st,
                                        f"{st.source} 입력 버퍼 넘침이 반복 발생하여 녹음을 중단합니다.",
                                    )
                                    return (None, pyaudio.paAbort)

                            now = time.monotonic()
                            active_elapsed = self.elapsed_seconds
                            dbfs, norm = pcm16_rms_dbfs_and_norm(in_data)
                            with st._lock:
                                if st._wav is not None and in_data:
                                    # PC 소리(WASAPI loopback)는 무음 구간에 콜백이 오지 않으므로
                                    # 재개 시점의 경과 시간과의 차이를 무음으로 채워 타임라인을 맞춘다.
                                    if st.source == "system" and self._start_monotonic is not None:
                                        expected_frames = int(
                                            max(0.0, (active_elapsed - st.offset_sec)) * st.sample_rate
                                        )
                                        gap_frames = expected_frames - (st.frames_written + frame_count)
                                        if gap_frames > int(st.sample_rate * 0.25):
                                            silence = b"\x00" * (gap_frames * st.channels * 2)
                                            st._wav.writeframes(silence)
                                            st.frames_written += gap_frames

                                    st._wav.writeframes(in_data)
                                    st.frames_written += int(len(in_data) // (st.channels * 2))
                                st.last_received_monotonic = now
                                st.last_dbfs = dbfs
                                st.last_norm = norm

                            if self.on_pcm_chunk is not None and in_data:
                                try:
                                    self.on_pcm_chunk(
                                        st.source, in_data, st.sample_rate, st.channels, active_elapsed
                                    )
                                except Exception:
                                    logger.exception("실시간 청크 콜백 오류(%s)", st.source)

                            return (None, pyaudio.paContinue)
                        except Exception as exc:
                            self._handle_stream_error(st, f"{st.source} 원본 파일 기록 오류: {exc}")
                            return (None, pyaudio.paAbort)

                    return _callback

                stream = self._pa.open(
                    format=pyaudio.paInt16,
                    channels=ch,
                    rate=sr,
                    input=True,
                    input_device_index=dev.index,
                    frames_per_buffer=frames_per_buffer,
                    stream_callback=_make_callback(state),
                )
                state._stream = stream
                self._tracks[source] = state

            for st in self._tracks.values():
                if st._stream is not None:
                    st._stream.start_stream()

            # 장치 분리 감시 스레드 시작
            threading.Thread(
                target=self._watch_streams,
                name=f"audio-watch-{self.session_id}",
                daemon=True,
            ).start()
        except Exception:
            self.stop()
            raise

    def _watch_streams(self) -> None:
        """장치 분리 등으로 스트림이 예기치 않게 중지되었는지 감시한다 (명세서 11장)."""
        while self._is_recording:
            time.sleep(0.5)
            if not self._is_recording:
                break
            for st in list(self._tracks.values()):
                if st._stream is None:
                    continue
                try:
                    if not st._stream.is_active() and self._is_recording:
                        self._handle_stream_error(
                            st, f"오디오 장치({st.device.name})가 분리되거나 중단되었습니다."
                        )
                        return
                except Exception as exc:
                    self._handle_stream_error(
                        st, f"오디오 장치({st.device.name}) 상태 확인 오류: {exc}"
                    )
                    return

    def _handle_stream_error(self, st: TrackCaptureState, message: str) -> None:
        with self._state_lock:
            if self._error_reported:
                return
            self._error_reported = True
            st.error = message
        logger.error("녹음 스트림 오류(%s): %s", self.session_id, message)
        if self.on_error is not None:
            try:
                self.on_error(self.session_id, message)
            except Exception:
                logger.exception("녹음 오류 콜백 처리 실패")

    def get_input_status(self, source: str, *, enabled: bool) -> tuple[str, float]:
        """명세서 4.3 기준 입력별 상태 문구와 정규화 음량(0~1)을 반환한다."""
        if not self._is_recording:
            return classify_input_level(
                is_recording=False,
                enabled=enabled,
                last_received_age_sec=None,
                normalized_level=0.0,
            )
        if self._paused:
            return "일시정지" if enabled else "꺼짐", 0.0
        st = self._tracks.get(source)
        if st is None or not enabled:
            return classify_input_level(
                is_recording=True,
                enabled=False,
                last_received_age_sec=None,
                normalized_level=0.0,
            )
        with st._lock:
            last_t = st.last_received_monotonic
            norm = st.last_norm
        age = (time.monotonic() - last_t) if last_t is not None else None
        return classify_input_level(
            is_recording=True,
            enabled=True,
            last_received_age_sec=age,
            normalized_level=norm,
        )

    def stop(self) -> tuple[float, list[dict[str, Any]]]:
        """오디오 스트림을 닫고 PC 소리 무음 구간 패딩을 포함해 WAV를 안전하게 마무리한다 (명세서 4.2)."""
        with self._state_lock:
            if self._paused and self._pause_started_monotonic is not None:
                self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_monotonic)
                self._pause_started_monotonic = None
                self._paused = False
        self._is_recording = False
        if self._stop_monotonic is None:
            self._stop_monotonic = time.monotonic()
        duration = self.elapsed_seconds

        track_metas: list[dict[str, Any]] = []
        for source, st in list(self._tracks.items()):
            # 1. 스트림 종료
            if st._stream is not None:
                try:
                    if st._stream.is_active():
                        st._stream.stop_stream()
                except Exception:
                    pass
                try:
                    st._stream.close()
                except Exception:
                    pass
                st._stream = None

            # 2. WAV 마무리 (PC 소리는 경과 시간에 맞춰 부족한 끝 무음 패딩 — 명세서 4.2, 시나리오 2)
            with st._lock:
                if st._wav is not None:
                    try:
                        if source == "system":
                            target_frames = max(
                                int(round(max(0.0, duration - st.offset_sec) * st.sample_rate)),
                                int(st.sample_rate * 0.1),  # 최소 0.1초 유효 WAV 보장
                            )
                            missing = target_frames - st.frames_written
                            if missing > 0:
                                chunk_frames = st.sample_rate  # 1초 단위로 메모리 안전 기록
                                zero_1s = b"\x00" * (chunk_frames * st.channels * 2)
                                while missing > 0:
                                    n = min(missing, chunk_frames)
                                    st._wav.writeframes(
                                        zero_1s if n == chunk_frames else b"\x00" * (n * st.channels * 2)
                                    )
                                    st.frames_written += n
                                    missing -= n
                        st._wav.close()
                    except Exception:
                        logger.exception("WAV 마무리 오류(%s)", source)
                    finally:
                        st._wav = None

            track_metas.append(
                {
                    "source": source,
                    "file": st.wav_path.name,
                    "offset": st.offset_sec,
                    "device": st.device.name,
                    "rate": st.sample_rate,
                    "channels": st.channels,
                    "frames": st.frames_written,
                }
            )

        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None

        return round(duration, 3), track_metas
