"""실시간 입력과 번역 저장은 장치나 모델 다운로드 없이 검증한다."""

from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from voicewriter.chunks import LiveAudioBuffer, LiveSegmentMerger, merge_active_text
from voicewriter.config import AppPaths, AppSettings
from voicewriter.live import LiveTranscriber
from voicewriter.models import ensure_catalog_model, is_model_ready


def test_loopback_gap_uses_recording_time_and_keeps_short_chunks():
    buf = LiveAudioBuffer("system")
    data = np.ones(800, dtype=np.float32)
    for i in range(4):
        buf.append(data, 60 + (i + 1) * 0.05)
        audio, start, end, fresh = buf.snapshot_window(min_samples=3200)
        if i < 3:
            assert audio.size == fresh == 0
    assert (start, end, fresh) == (60, 60.2, 3200)
    assert audio.size == 3200 and audio.all()
    assert buf.snapshot_window()[0].size == 0
    buf.append(data, 61.25)
    audio, start, end, fresh = buf.snapshot_window()
    assert (start, end, fresh) == (60, 61.25, 16800)
    assert not audio[3200:-800].any()
    buf.append(data, 3600.05)
    audio, start, end, fresh = buf.snapshot_window()
    assert (start, end, fresh) == (3600, 3600.05, 800)
    assert audio.size == 800


def test_stream_short_chunks_and_final_flush(tmp_path):
    calls = []

    def decode(stream, audio, *, final):
        calls.append((audio.size, final))
        return ("안녕하세요" if final else "안녕"), final

    live = LiveTranscriber("test", AppPaths(tmp_path), AppSettings(live_model="zipformer-ko"))
    live._engine = SimpleNamespace(is_streaming=True, create_stream=object, feed_stream=decode)
    for i in range(2):
        live.feed_pcm("microphone", bytes(800), 16000, 1, (i + 1) * 0.025)
        live._process_buffers_once()
    live._process_buffers_once(final_pass=True)
    assert calls == [(800, False), (0, True)]
    rows = live._merger.get_segments()
    assert len(rows) == 1 and rows[0]["text"] == "안녕하세요"
    assert not rows[0]["provisional"] and rows[0]["end"] == 0.05


def test_stream_revisions_keep_id_and_endpoints_preserve_repetitions():
    m = LiveSegmentMerger()
    m.update_from_stream("system", 0, 0.5, "오늘", False)
    m.update_from_stream("system", 0.5, 1, "오늘 회의", False)
    m.update_from_stream("system", 1, 1.5, "오늘 회의입니다", True)
    rows = m.update_from_stream("system", 4, 5, "오늘 회의입니다", True)
    assert [r["text"] for r in rows] == ["오늘 회의입니다"] * 2
    assert [r["id"] for r in rows] == [1, 2]
    assert merge_active_text("안녕하세요.", "안녕하세요 오늘은") == "안녕하세요 오늘은"


def test_idle_input_does_not_infer_or_skip_after_pause(tmp_path, monkeypatch):
    calls = []
    live = LiveTranscriber("test", AppPaths(tmp_path), AppSettings(live_model="sensevoice"))

    def recognize(audio, language):
        calls.append(audio.size)
        return SimpleNamespace(text="Testing audio")

    live._engine = SimpleNamespace(is_streaming=False, transcribe_window=recognize)
    monkeypatch.setattr("voicewriter.live.time.monotonic", lambda: 10000.0)
    for i in range(10):
        live.feed_pcm("microphone", bytes(64000), 16000, 1, 2 * (i + 1))
        live._process_buffers_once()
    assert not calls
    # 재생을 오래 쉬고 들어온 작은 신호도 반영한다.
    live.feed_pcm("system", np.full(3200, 64, dtype=np.int16).tobytes(), 16000, 1, 20.2)
    live._process_buffers_once()
    live.feed_pcm("system", bytes(32000), 16000, 1, 21.2)
    live._process_buffers_once()
    live._process_buffers_once(final_pass=True)
    assert calls == [3200]
    assert live._merger.get_segments()[0]["text"] == "Testing audio"


def test_final_translated_snapshot_includes_last_row(tmp_path):
    live = LiveTranscriber("test", AppPaths(tmp_path), AppSettings(translate_en_to_ko=True))
    live._translator = SimpleNamespace(submit=lambda *args: None, stop=lambda **kwargs: None)
    live._merger.update_from_stream("system", 0, 1, "Hello", True)
    live._handle_live_translated("test", 1, "Hello", "안녕")
    live._merger.update_from_stream("microphone", 2, 3, "마지막 문장", False)
    live._finalize_worker()
    kind, doc = live.storage.load_best_transcript("test")
    assert kind == "live_translated"
    assert doc["segments"][0]["translation"] == "안녕"
    assert doc["segments"][-1]["text"] == "마지막 문장"
    assert not any(row["provisional"] for row in doc["segments"])


@pytest.mark.parametrize("key", ["quickmt-en-ko", "zipformer-ko"])
def test_catalog_downloads_inference_files_only(tmp_path, monkeypatch, key):
    paths = AppPaths(tmp_path)
    files = []

    def download(*, repo_id, filename, local_dir):
        if key == "zipformer-ko":
            assert repo_id.startswith("k2-fsa/")
        files.append(filename)
        (Path(local_dir) / filename).write_bytes(b"x")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    folder = ensure_catalog_model(paths, key)
    assert is_model_ready(paths, key)
    assert len(files) == (6 if key == "quickmt-en-ko" else 4)
    assert all("/" not in file for file in files)
    if key == "quickmt-en-ko":
        (folder / "tgt.spm.model").unlink()
        assert not is_model_ready(paths, key)
