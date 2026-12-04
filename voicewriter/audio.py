"""Windows WASAPI 오디오 장치(마이크 / 재생 장치 Loopback) 조회 및 PCM 음량 계산."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from voicewriter.config import (
    AUDIO_DBFS_MAX,
    AUDIO_DBFS_MIN,
    AUDIO_DETECT_NORM_THRESHOLD,
    AUDIO_SILENCE_TIMEOUT_SEC,
)


@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    kind: str  # "microphone" or "system"
    sample_rate: int
    channels: int
    is_default: bool = False
    is_loopback: bool = False

    @property
    def display_name(self) -> str:
        prefix = "[기본] " if self.is_default else ""
        return f"{prefix}{self.name}"


def pcm16_rms_dbfs_and_norm(pcm_bytes: bytes) -> tuple[float, float]:
    """PCM 16-bit 바이트열에서 dBFS(-60~0)와 정규화 음량(0.0~1.0)을 계산한다 (명세서 4.3)."""
    if not pcm_bytes:
        return AUDIO_DBFS_MIN, 0.0
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    if samples.size == 0:
        return AUDIO_DBFS_MIN, 0.0
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    if rms <= 1e-9:
        return AUDIO_DBFS_MIN, 0.0
    dbfs = 20.0 * math.log10(rms / 32768.0)
    clamped = max(AUDIO_DBFS_MIN, min(AUDIO_DBFS_MAX, dbfs))
    norm = (clamped - AUDIO_DBFS_MIN) / (AUDIO_DBFS_MAX - AUDIO_DBFS_MIN)
    return dbfs, max(0.0, min(1.0, norm))


def classify_input_level(
    *,
    is_recording: bool,
    enabled: bool,
    last_received_age_sec: float | None,
    normalized_level: float,
) -> tuple[str, float]:
    """명세서 4.3 표에 따라 입력 상태 문구와 표시 음량(0~1)을 반환한다."""
    if not is_recording:
        return "녹음 시작 후 입력 표시", 0.0
    if not enabled:
        return "꺼짐", 0.0
    if last_received_age_sec is None or last_received_age_sec > AUDIO_SILENCE_TIMEOUT_SEC:
        return "입력 신호 대기", 0.0
    if normalized_level < AUDIO_DETECT_NORM_THRESHOLD:
        return "입력 낮음 · 무음", max(0.0, min(1.0, normalized_level))
    return "● 입력 감지", max(0.0, min(1.0, normalized_level))


def list_audio_devices() -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
    """Windows WASAPI 마이크 목록과 재생 장치 Loopback 목록을 반환한다 (기본 장치 우선)."""
    mics: list[AudioDeviceInfo] = []
    loopbacks: list[AudioDeviceInfo] = []

    try:
        import pyaudiowpatch as pyaudio
    except Exception:
        return mics, loopbacks

    pa = pyaudio.PyAudio()
    try:
        try:
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        except Exception:
            wasapi_info = None

        wasapi_api_index = wasapi_info["index"] if wasapi_info else None
        default_in_idx = wasapi_info.get("defaultInputDevice", -1) if wasapi_info else -1
        default_out_idx = wasapi_info.get("defaultOutputDevice", -1) if wasapi_info else -1

        default_loopback_idx = -1
        if default_out_idx >= 0:
            try:
                default_speakers = pa.get_device_info_by_index(default_out_idx)
                if not default_speakers.get("isLoopbackDevice", False):
                    for lb in pa.get_loopback_device_info_generator():
                        if default_speakers["name"] in lb["name"]:
                            default_loopback_idx = int(lb["index"])
                            break
                else:
                    default_loopback_idx = int(default_speakers["index"])
            except Exception:
                pass

        # 1. 마이크 장치 (WASAPI 입력 우선, 없으면 전체 입력)
        device_count = pa.get_device_count()
        for idx in range(device_count):
            try:
                info: dict[str, Any] = pa.get_device_info_by_index(idx)
            except Exception:
                continue
            if info.get("isLoopbackDevice", False):
                continue
            max_in = int(info.get("maxInputChannels", 0))
            if max_in <= 0:
                continue
            if wasapi_api_index is not None and info.get("hostApi") != wasapi_api_index:
                continue
            mics.append(
                AudioDeviceInfo(
                    index=int(info["index"]),
                    name=str(info["name"]),
                    kind="microphone",
                    sample_rate=int(round(float(info.get("defaultSampleRate", 48000)))),
                    channels=min(2, max(1, max_in)),
                    is_default=(int(info["index"]) == default_in_idx),
                    is_loopback=False,
                )
            )

        # 2. PC 소리(WASAPI Loopback) 장치
        try:
            for lb in pa.get_loopback_device_info_generator():
                max_in = int(lb.get("maxInputChannels", 2))
                if max_in <= 0:
                    continue
                lb_idx = int(lb["index"])
                loopbacks.append(
                    AudioDeviceInfo(
                        index=lb_idx,
                        name=str(lb["name"]),
                        kind="system",
                        sample_rate=int(round(float(lb.get("defaultSampleRate", 48000)))),
                        channels=min(2, max(1, max_in)),
                        is_default=(lb_idx == default_loopback_idx),
                        is_loopback=True,
                    )
                )
        except Exception:
            pass
    finally:
        pa.terminate()

    # 기본 장치를 최상단으로 정렬
    mics.sort(key=lambda d: (not d.is_default, d.name.lower()))
    loopbacks.sort(key=lambda d: (not d.is_default, d.name.lower()))
    return mics, loopbacks


def validate_device_selection(
    *,
    mic_enabled: bool,
    mic_device: AudioDeviceInfo | None,
    system_enabled: bool,
    system_device: AudioDeviceInfo | None,
) -> tuple[bool, str]:
    """녹음 시작 전 입력 활성화 및 장치 유효성을 검증한다 (명세서 4.1)."""
    if not mic_enabled and not system_enabled:
        return False, "최소 한 개의 입력(마이크 또는 PC 소리)을 켜야 녹음을 시작할 수 있습니다."
    if mic_enabled and mic_device is None:
        return False, "마이크 녹음이 켜져 있지만 유효한 마이크 장치가 선택되지 않았습니다."
    if system_enabled and system_device is None:
        return False, "PC 소리 녹음이 켜져 있지만 유효한 재생(Loopback) 장치가 선택되지 않았습니다."
    return True, ""
