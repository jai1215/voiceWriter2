"""VoiceWriter 기능 명세서 16장 검수 시나리오 중심 자동화 테스트."""

from __future__ import annotations

import json
import math
import struct
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from voicewriter.audio import classify_input_level, pcm16_rms_dbfs_and_norm, validate_device_selection, AudioDeviceInfo
from voicewriter.chunks import LiveSegmentMerger, refine_with_overlap_consensus, should_split_row
from voicewriter.compute import (
    ComputeUnavailableError,
    HardwareInfo,
    resolve_diarization_compute,
    resolve_stt_compute,
)
from voicewriter.config import AppPaths, AppSettings
from voicewriter.diarization import assign_speakers_for_track
from voicewriter.jobs import JobManager
from voicewriter.storage import SessionStorage, format_duration_hms, format_srt_timestamp
from voicewriter.translation import is_english_only_text, translate_transcript_segments


def _write_test_wav(path: Path, duration_sec: float = 1.0, freq: float = 440.0, sr: int = 16000) -> None:
    n_samples = int(duration_sec * sr)
    t = np.arange(n_samples, dtype=np.float32) / sr
    samples = (0.3 * np.sin(2 * math.pi * freq * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


# ------------------------------------------------------------------
# 1. 음량 계산 및 입력 상태 분류 (시나리오 4, 명세서 4.3)
# ------------------------------------------------------------------
def test_audio_level_and_status_classification():
    # 무음 PCM
    silent_pcm = b"\x00\x00" * 1600
    dbfs_s, norm_s = pcm16_rms_dbfs_and_norm(silent_pcm)
    assert dbfs_s <= -59.9
    assert norm_s == 0.0

    # 소리 PCM (-12 dBFS 부근)
    amp = int(32767 * 0.25)
    loud_pcm = struct.pack("<h", amp) * 1600
    dbfs_l, norm_l = pcm16_rms_dbfs_and_norm(loud_pcm)
    assert dbfs_l > -20.0
    assert norm_l >= 0.5

    # 상태 분류 표 (명세서 4.3)
    assert classify_input_level(is_recording=False, enabled=True, last_received_age_sec=0.0, normalized_level=0.5) == (
        "녹음 시작 후 입력 표시",
        0.0,
    )
    assert classify_input_level(is_recording=True, enabled=False, last_received_age_sec=0.0, normalized_level=0.5) == (
        "꺼짐",
        0.0,
    )
    assert classify_input_level(is_recording=True, enabled=True, last_received_age_sec=0.6, normalized_level=0.5) == (
        "입력 신호 대기",
        0.0,
    )
    assert classify_input_level(is_recording=True, enabled=True, last_received_age_sec=0.1, normalized_level=0.05)[0] == (
        "입력 낮음 · 무음"
    )
    assert classify_input_level(is_recording=True, enabled=True, last_received_age_sec=0.1, normalized_level=0.3)[0] == (
        "● 입력 감지"
    )


def test_device_validation():
    mic = AudioDeviceInfo(0, "Test Mic", "microphone", 48000, 1, True, False)
    ok, _ = validate_device_selection(mic_enabled=False, mic_device=None, system_enabled=False, system_device=None)
    assert not ok
    ok2, _ = validate_device_selection(mic_enabled=True, mic_device=None, system_enabled=False, system_device=None)
    assert not ok2
    ok3, _ = validate_device_selection(mic_enabled=True, mic_device=mic, system_enabled=False, system_device=None)
    assert ok3


# ------------------------------------------------------------------
# 2. 노트북 GPU (CUDA / DirectML / CPU) 연산 정책 (명세서 13장)
# ------------------------------------------------------------------
def test_compute_selection_laptop_gpu_and_fallback():
    laptop_rtx = HardwareInfo(
        cuda_available=True,
        cuda_device_name="NVIDIA GeForce RTX 4050 Laptop GPU",
        cuda_vram_gb=4.0,
        ct2_cuda_count=1,
        ort_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        directml_available=True,
        ort_cuda_available=False,
    )
    # 4GB 노트북 GPU는 OOM 방지를 위해 int8_float16 자동 선택
    sel_w = resolve_stt_compute("auto", engine="faster-whisper", hw=laptop_rtx)
    assert sel_w.device == "cuda"
    assert sel_w.compute_type == "int8_float16"

    # ONNX 엔진은 DirectML 가능 시 DirectML 선택
    sel_onnx = resolve_stt_compute("auto", engine="sherpa-onnx", hw=laptop_rtx)
    assert sel_onnx.device == "directml"
    assert sel_onnx.provider == "dml"

    # GPU 없는 환경에서 CUDA 명시 선택 시 오류 발생
    cpu_only = HardwareInfo(cuda_available=False, ct2_cuda_count=0, ort_providers=["CPUExecutionProvider"])
    with pytest.raises(ComputeUnavailableError):
        resolve_stt_compute("cuda", engine="faster-whisper", hw=cpu_only)
    with pytest.raises(ComputeUnavailableError):
        resolve_diarization_compute("cuda", hw=cpu_only)

    # 자동 모드 폴백 시 사유 기록
    fb = resolve_stt_compute("auto", engine="faster-whisper", hw=cpu_only)
    assert fb.device == "cpu"
    assert fb.fallback_reason != ""


# ------------------------------------------------------------------
# 3. 저장, 화자 이름 변경, 시간 포함/제외 내보내기, 파일 가져오기 (시나리오 14, 15, 16)
# ------------------------------------------------------------------
def test_storage_export_rename_and_import(tmp_path: Path):
    paths = AppPaths(tmp_path)
    storage = SessionStorage(paths)
    sid, sdir = storage.create_session(status="recorded")

    data = {
        "session_id": sid,
        "segments": [
            {
                "start": 1.0,
                "end": 3.5,
                "source": "microphone",
                "speaker": "마이크 · 화자 1",
                "text": "Hello everyone.",
                "translation": "안녕하세요 여러분.",
                "translation_source": "Hello everyone.",
            }
        ],
        "speaker_names": {},
    }
    storage.save_partial_transcript(sid, data)
    assert (sdir / "transcript.partial.json").exists()

    storage.save_final_transcript(sid, data)
    # 최종 저장 후 partial 제거 (명세서 12장)
    assert not (sdir / "transcript.partial.json").exists()
    assert (sdir / "transcript.json").exists()
    assert (sdir / "transcript.txt").exists()
    assert (sdir / "transcript.srt").exists()

    # 화자 이름 변경 후 다시 열기 (시나리오 14)
    storage.update_speaker_names(sid, {"마이크 · 화자 1": "홍길동"})
    kind, loaded = storage.load_best_transcript(sid)
    assert kind == "final"
    assert loaded is not None
    assert loaded["speaker_names"]["마이크 · 화자 1"] == "홍길동"
    assert "홍길동" in (sdir / "transcript.txt").read_text(encoding="utf-8-sig")

    # 시간 제외 내보내기 (시나리오 15)
    txt_no_ts = tmp_path / "out_no_ts.txt"
    json_no_ts = tmp_path / "out_no_ts.json"
    storage.export_txt(loaded, txt_no_ts, exclude_timestamps=True)
    storage.export_json(loaded, json_no_ts, exclude_timestamps=True)
    txt_content = txt_no_ts.read_text(encoding="utf-8-sig")
    assert "[00:01" not in txt_content
    assert "[홍길동] Hello everyone." in txt_content
    exported_json = json.loads(json_no_ts.read_text(encoding="utf-8"))
    assert "start" not in exported_json["segments"][0]
    assert "end" not in exported_json["segments"][0]

    # 파일 가져오기 (시나리오 16)
    src_wav = tmp_path / "sample.wav"
    _write_test_wav(src_wav, duration_sec=0.5)
    imp_sid, imp_dir, imp_meta = storage.import_audio_file(src_wav)
    assert (imp_dir / "import.wav").exists()
    assert imp_meta["tracks"][0]["source"] == "file"
    assert format_duration_hms(3661) == "01:01:01"
    assert format_srt_timestamp(1.234) == "00:00:01,234"


# ------------------------------------------------------------------
# 4. 실시간 문장 병합 & 원문 수정 시 번역 일관성 (시나리오 13, 명세서 6장·8장)
# ------------------------------------------------------------------
def test_live_merger_and_translation_consistency():
    assert is_english_only_text("Hello world!")
    assert not is_english_only_text("Hello 안녕하세요")
    assert not is_english_only_text("한국어 문장")

    merger = LiveSegmentMerger()
    segs = merger.update_from_window(source="microphone", start_sec=0.0, end_sec=2.0, text="Hello wor", provisional=True)
    seg_id = segs[0]["id"]
    # 원문 수정
    segs = merger.update_from_window(
        source="microphone", start_sec=0.0, end_sec=3.0, text="Hello world.", provisional=False
    )
    # 이전 원문에 대한 늦은 번역은 거부되어야 함
    assert not merger.apply_translation(seg_id, "Hello wor", "안녕 세")
    # 수정된 원문에 대응하는 번역은 반영
    assert merger.apply_translation(seg_id, "Hello world.", "안녕하세요 세계.")
    final_segs = merger.get_segments()
    assert final_segs[0]["translation"] == "안녕하세요 세계."


def test_live_sliding_window_overlap_deduplication():
    """8초 슬라이딩 창이 1초씩 이동할 때 중복 행 없이 문장 단위로 합쳐지는지 검증한다."""
    merger = LiveSegmentMerger()
    windows = [
        (23, 31, "With DCVC, whereas flash column chromatography can drag on for hours and hours. Finally, I guess the biggest advantage."),
        (24, 32, "Whereas flash column chromatography can drag on for hours and hours. Finally, I guess the biggest advantage of DVC is."),
        (25, 33, "Chromography can drag on for hours and hours. Finally, I guess the biggest advantage of DVC is, in fact, that."),
        (26, 34, "For hours and hours. Finally, I guess the biggest advantage of DVC is, in fact, that you can scale it up very."),
        (27, 35, "Finally, I guess the biggest advantage of DVC is, in fact, that you can scale it up very easily and do."),
        (28, 36, "Finally, I guess the biggest advantage of D CBC is, in fact, that you can scale it up very easily and do move hundreds of grams of."),
        (29, 37, "I guess the biggest advantage of DVC is, in fact, that you can scale it up very easily and do hundreds of grams of purification."),
        (30, 38, "The biggest advantage of DVC is, in fact, that you can scale it up very easily and do hundreds of grams of purification so personally."),
        (31, 39, "Of DVC is, in fact, that you can scale it up very easily and do hundreds of grams of purification. So personally, I have done."),
        (32, 40, "In fact, that you can scale it up very easily and do hundreds of grams of purification. So personally, I've done 200 G of purification."),
        (33, 41, "You can scale it up very easily and do hundreds of grams of purification. So personally, I've done a 200 G of purification on several."),
        (34, 42, "Easily and hundreds of grams of purification. So personally, I have done a 200 G purification on several occasions and."),
        (35, 43, "Of grams of purification. So personally, I've done a 200 G purification on several occasions. And this is completely unthink."),
        (36, 44, "Purification. so personally, I've done a 200 G of purification on several occasions. And this is completely unthinkable in a standard lab."),
    ]
    for s, e, txt in windows:
        merger.update_from_window(source="system", start_sec=float(s), end_sec=float(e), text=txt, provisional=True)

    segs = merger.finalize_all()
    # 14개 슬라이딩 창이 중복 없이 4개 내외의 자연스러운 문장으로 병합되어야 함
    assert 3 <= len(segs) <= 5
    full_text = " ".join(s["text"] for s in segs)
    assert full_text.count("flash column chromatography") == 1
    assert full_text.count("biggest advantage") == 1
    assert full_text.count("200 G") == 1
    assert "completely unthinkable in a standard lab" in full_text


def test_overlap_consensus_boundary_refinement_and_moonshine_option():
    """연속 오버랩 창의 경계 오인식 보정과 Moonshine Streaming Medium(245M) 옵션을 검증한다."""
    prev_win = "Whereas flash column chromatography can drag on for hours and hours."
    curr_win = "Chromoography can drag on for hours and hours. Finally, I guess"
    refined = refine_with_overlap_consensus(prev_win, curr_win)
    assert refined.startswith("chromatography can drag on")

    # 설정 옵션에 moonshine-streaming-medium 존재 확인
    from voicewriter.config import LIVE_MODEL_OPTIONS

    keys = [k for k, _ in LIVE_MODEL_OPTIONS]
    assert "moonshine-streaming-medium" in keys

    # 한 행 내에서 확정된 앞부분(stable_len)과 미확정 뒷부분(italic) 구분 검증
    m = LiveSegmentMerger()
    s1 = m.update_from_window(
        source="system",
        start_sec=0.0,
        end_sec=3.0,
        text="Finally I guess the biggest advantage of DVC",
        provisional=True,
    )
    assert s1[0]["stable_len"] == 0
    s2 = m.update_from_window(
        source="system",
        start_sec=1.0,
        end_sec=5.0,
        text="Finally I guess the biggest advantage of DVC is that you can scale",
        provisional=True,
    )
    assert 0 < s2[0]["stable_len"] < len(s2[0]["text"])


# ------------------------------------------------------------------
# 5. 화자 구분 모드별 검증 (시나리오 12, 명세서 7.2)
# ------------------------------------------------------------------
def test_diarization_modes():
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # 두 가지 서로 다른 음색(저주파 vs 고주파) 생성
    spk1 = 0.4 * np.sin(2 * math.pi * 180 * t) + 0.2 * np.sin(2 * math.pi * 360 * t)
    spk2 = 0.4 * np.sin(2 * math.pi * 650 * t) + 0.2 * np.sin(2 * math.pi * 1300 * t)
    audio = np.concatenate([spk1, spk2, spk1, spk2]).astype(np.float32)
    segs = [
        {"start": 0.0, "end": 2.0, "source": "microphone", "text": "a"},
        {"start": 2.0, "end": 4.0, "source": "microphone", "text": "b"},
        {"start": 4.0, "end": 6.0, "source": "microphone", "text": "c"},
        {"start": 6.0, "end": 8.0, "source": "microphone", "text": "d"},
    ]

    res_none, _ = assign_speakers_for_track(audio, segs, source="microphone", speaker_count="none", compute_req="cpu")
    assert all(s["speaker"] == "마이크 · 미분류" for s in res_none)

    res_one, _ = assign_speakers_for_track(audio, segs, source="microphone", speaker_count="1", compute_req="cpu")
    assert all(s["speaker"] == "마이크 · 화자 1" for s in res_one)

    res_two, _ = assign_speakers_for_track(audio, segs, source="microphone", speaker_count="2", compute_req="cpu")
    assert res_two[0]["speaker"] == "마이크 · 화자 1"
    assert len({s["speaker"] for s in res_two}) == 2


# ------------------------------------------------------------------
# 6. 백그라운드 대기열 순서, 중복 방지, 취소, 비정상 종료 격리 (시나리오 7, 9, 17)
# ------------------------------------------------------------------
def test_job_manager_fifo_cancel_and_crash_isolation(tmp_path: Path):
    paths = AppPaths(tmp_path)
    events: list[dict] = []

    # 테스트용 경량 모의 워커 스크립트
    mock_worker = tmp_path / "mock_worker.py"
    mock_worker.write_text(
        """
import json, sys, time
spec = json.load(open(sys.argv[1], encoding="utf-8"))
sid = spec["session_id"]
if sid == "crash_session":
    sys.stderr.write("simulated native crash\\n")
    sys.exit(139)
if sid == "slow_session":
    print(json.dumps({"type": "progress", "stage": "작업 중", "percent": 25}), flush=True)
    time.sleep(10)
print(json.dumps({"type": "progress", "stage": "완료 직전", "percent": 90}), flush=True)
print(json.dumps({"type": "done", "session_id": sid, "kind": spec["kind"]}), flush=True)
""",
        encoding="utf-8",
    )

    jm = JobManager(
        paths,
        on_event=lambda ev: events.append(ev),
        worker_command_factory=lambda jf: [sys.executable, str(mock_worker), str(jf)],
    )
    try:
        settings = AppSettings()
        # 중복 등록 차단
        jm.mark_session_finalizing("sess_1")
        ok1, _ = jm.enqueue("transcribe", "sess_1", settings)
        ok_dup, _ = jm.enqueue("transcribe", "sess_1", settings)
        assert ok1 and not ok_dup

        # 실시간 종료 정리 전에는 실행되지 않고, 완료 후 실행됨
        ok2, _ = jm.enqueue("transcribe", "crash_session", settings)
        assert ok2
        jm.mark_session_finalized("sess_1")

        deadline = time.time() + 10.0
        while time.time() < deadline:
            done_sids = [e.get("session_id") for e in events if e.get("type") in {"done", "error"}]
            if "sess_1" in done_sids and "crash_session" in done_sids:
                break
            time.sleep(0.05)

        # 비정상 종료 시 errors.log에 진단 기록 남김 (시나리오 17)
        err_events = [e for e in events if e.get("type") == "error" and e.get("session_id") == "crash_session"]
        assert len(err_events) == 1
        assert err_events[0].get("exit_code") == 139
        assert paths.errors_log.exists()

        # 취소 후 다음 작업 진행 (시나리오 9)
        jm.enqueue("transcribe", "slow_session", settings)
        jm.enqueue("transcribe", "after_cancel", settings)
        time.sleep(0.4)
        assert jm.cancel_current()

        deadline = time.time() + 10.0
        while time.time() < deadline:
            if any(e.get("type") == "done" and e.get("session_id") == "after_cancel" for e in events):
                break
            time.sleep(0.05)
        assert any(e.get("type") == "cancelled" and e.get("session_id") == "slow_session" for e in events)
        assert any(e.get("type") == "done" and e.get("session_id") == "after_cancel" for e in events)
    finally:
        jm.shutdown()


# ------------------------------------------------------------------
# 7. GUI 위젯 초기화 및 기본 창 크기·설정 검증 (명세서 2장·3장)
# ------------------------------------------------------------------
def test_gui_window_smoke(tmp_path: Path):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from voicewriter.gui import VoiceWriterWindow

    app = QApplication.instance() or QApplication([])
    win = VoiceWriterWindow(paths=AppPaths(tmp_path))
    try:
        assert win.width() == 1200
        assert win.height() == 850
        assert win.minimumWidth() == 1000
        assert win.minimumHeight() == 700
        assert not win.settings_panel.isVisible()  # 기본 접힘
        assert win.cmb_live_model.currentData() == "moonshine-streaming-medium"
        assert not win.chk_transcribe_on_stop.isChecked()  # 종료 후 전체 변환 기본 꺼짐
        assert win.cmb_final_model.currentData() == "small"
        assert not win.btn_pause.isEnabled()
        assert win.history_panel.isHidden()
        win.btn_history.click()
        assert not win.history_panel.isHidden()
        win.btn_history.click()
        for index, expected in enumerate(((True, True), (False, True), (True, False))):
            win.cmb_input.setCurrentIndex(index)
            settings = win._collect_settings()
            assert (settings.mic_enabled, settings.system_enabled) == expected
        win.cmb_input.setCurrentIndex(0)
        win.btn_smaller.click()
        assert win.transcript_table.caption_size == 18
        win.btn_larger.click()
        assert win.transcript_table.caption_size == 20

        # 영어 → 한국어 토글 시 언어 영어 + Zipformer면 SenseVoice 전환 (명세서 8장)
        win._set_combo_by_data(win.cmb_live_model, "zipformer-ko")
        assert win.cmb_live_interval.currentData() == 0.5
        win.chk_translate.setChecked(True)
        assert win.cmb_language.currentData() == "en"
        assert win.cmb_live_model.currentData() == "sensevoice"

        # 모델 관리 목록/삭제 안전성 검증
        from voicewriter.models import delete_model, get_model_dir, list_manageable_models

        m_paths = AppPaths(tmp_path)
        dummy_dir = get_model_dir(m_paths, "sensevoice")
        dummy_dir.mkdir(parents=True, exist_ok=True)
        (dummy_dir / "model.int8.onnx").write_bytes(b"1234")
        (dummy_dir / "tokens.txt").write_text("a 0\n", encoding="utf-8")
        rows = list_manageable_models(m_paths)
        sv = next(r for r in rows if r["key"] == "sensevoice")
        assert sv["installed"] is True
        assert delete_model(m_paths, "sensevoice") is True
        rows_after = list_manageable_models(m_paths)
        sv_after = next(r for r in rows_after if r["key"] == "sensevoice")
        assert sv_after["installed"] is False

        tiny = get_model_dir(m_paths, "whisper-tiny")
        tiny.mkdir(parents=True)
        (tiny / "model.bin").write_bytes(b"test")
        (tiny / "config.json").write_text("{}", encoding="utf-8")
        win.chk_translate.setChecked(False)
        win._set_combo_by_data(win.cmb_live_model, "zipformer-ko")
        win.chk_translate.setChecked(True)
        assert win.cmb_live_model.currentData() == "whisper-tiny"
        assert win.cmb_live_interval.currentData() == 1.0
    finally:
        win.job_manager.shutdown()
        win.close()


def test_compact_transcript(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from voicewriter.transcript_table import ROLE_TRANSLATION, TranscriptTableWidget

    app = QApplication.instance() or QApplication([])
    table = TranscriptTableWidget()
    table.resize(840, 300)
    table.show()
    try:
        rows = [dict(start=i, text="Please check the results.", translation="결과를 확인해 주세요.") for i in range(30)]
        table.set_transcript(rows)
        app.processEvents()
        bilingual_height = table.rowHeight(0)
        assert table.rowHeight(29) > bilingual_height
        assert table.is_at_bottom()
        table.set_show_original(False)
        assert table.rowHeight(0) < bilingual_height
        assert table.item(0, 1).data(ROLE_TRANSLATION) == rows[0]["translation"]
        rows.append(dict(start=30, text="New caption", translation_source="Old", translation="이전 자막"))
        table.set_transcript(rows)
        assert table.rowHeight(29) == table.rowHeight(0)
        assert not table.item(30, 1).data(ROLE_TRANSLATION)
        assert table.item(30, 1).text() == "New caption"
        table.set_show_original(True)
        table.resize(225, 300)
        QTest.qWait(150)
        assert table.rowHeight(0) > bilingual_height
        assert table.is_at_bottom()
        table.scrollToTop()
        rows.append(dict(start=31, text="Next"))
        table.set_transcript(rows)
        assert table.verticalScrollBar().value() == 0
    finally:
        table.close()
