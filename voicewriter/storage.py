"""세션 저장, 원자적 JSON 쓰기, 전사 결과 로드 및 TXT/SRT/JSON 내보내기 (명세서 10장, 12장)."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from voicewriter.config import AppPaths, MAX_RECENT_SESSIONS, SOURCE_LABELS


def generate_session_id(now: datetime | None = None) -> str:
    """날짜·시간·마이크로초가 포함된 고유 세션 폴더명을 생성한다."""
    dt = now or datetime.now()
    return dt.strftime("%Y-%m-%d_%H-%M-%S_%f")


def write_json_atomic(path: Path, data: Any) -> None:
    """임시 파일 작성 후 교체(os.replace)하여 불완전한 JSON 읽기를 방지한다 (명세서 12장)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    content = json.dumps(data, ensure_ascii=False, indent=2)
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def format_timestamp(seconds: float) -> str:
    """초 단위 시간을 HH:MM:SS 또는 MM:SS 문자열로 변환한다."""
    sec = max(0.0, float(seconds))
    total = int(sec)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_duration_hms(seconds: float) -> str:
    """녹음 경과 시간을 HH:MM:SS로 표시한다 (명세서 4.2)."""
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_srt_timestamp(seconds: float) -> str:
    """초 단위 시간을 SRT 표준 타임코드(HH:MM:SS,mmm)로 변환한다."""
    ms_total = max(0, int(round(float(seconds) * 1000)))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def resolve_speaker_display(
    speaker_id: str,
    speaker_names: dict[str, str] | None = None,
    source: str = "",
) -> str:
    """화자 식별자를 사용자 지정 표시 이름 또는 기본 표시 이름으로 변환한다."""
    if speaker_names and speaker_id in speaker_names and speaker_names[speaker_id].strip():
        return speaker_names[speaker_id].strip()
    if speaker_id:
        return speaker_id
    src_label = SOURCE_LABELS.get(source, source or "입력")
    return f"{src_label} · 미분류"


class SessionStorage:
    """data/recordings/<session_id>/ 폴더 읽기·쓰기·내보내기 관리."""

    def __init__(self, paths: AppPaths) -> None:
        self.paths = paths
        self.paths.ensure_dirs()

    def session_dir(self, session_id: str) -> Path:
        return self.paths.recordings_dir / session_id

    def create_session(self, session_id: str | None = None, status: str = "recording") -> tuple[str, Path]:
        sid = session_id or generate_session_id()
        sdir = self.session_dir(sid)
        while sdir.exists():
            sid = generate_session_id()
            sdir = self.session_dir(sid)
        sdir.mkdir(parents=True, exist_ok=True)
        meta = {
            "session_id": sid,
            "created": datetime.now().isoformat(timespec="seconds"),
            "status": status,
            "duration": 0.0,
            "tracks": [],
        }
        write_json_atomic(sdir / "session.json", meta)
        return sid, sdir

    def save_session_meta(self, session_id: str, meta: dict[str, Any]) -> None:
        sdir = self.session_dir(session_id)
        sdir.mkdir(parents=True, exist_ok=True)
        meta = dict(meta)
        meta.setdefault("session_id", session_id)
        write_json_atomic(sdir / "session.json", meta)

    def load_session_meta(self, session_id: str) -> dict[str, Any] | None:
        return read_json_safe(self.session_dir(session_id) / "session.json")

    def update_session_status(
        self,
        session_id: str,
        status: str,
        *,
        duration: float | None = None,
        tracks: list[dict[str, Any]] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        meta = self.load_session_meta(session_id) or {
            "session_id": session_id,
            "created": datetime.now().isoformat(timespec="seconds"),
            "tracks": [],
        }
        meta["status"] = status
        if duration is not None:
            meta["duration"] = round(float(duration), 3)
        if tracks is not None:
            meta["tracks"] = tracks
        if error is not None:
            meta["error"] = error
        elif status != "error" and "error" in meta:
            del meta["error"]
        self.save_session_meta(session_id, meta)
        return meta

    def import_audio_file(self, src_path: Path) -> tuple[str, Path, dict[str, Any]]:
        """외부 오디오/비디오 파일을 새 세션 폴더에 import.<ext>로 복사한다 (명세서 9장, 12장)."""
        ext = src_path.suffix.lower()
        sid, sdir = self.create_session(status="recorded")
        dest_name = f"import{ext}"
        dest_path = sdir / dest_name
        shutil.copy2(src_path, dest_path)

        track = {
            "source": "file",
            "file": dest_name,
            "original_name": src_path.name,
            "offset": 0.0,
        }
        meta = self.update_session_status(sid, "recorded", duration=0.0, tracks=[track])
        return sid, sdir, meta

    def save_live_transcript(
        self,
        session_id: str,
        data: dict[str, Any],
        *,
        translated: bool = False,
    ) -> Path:
        live_dir = self.session_dir(session_id) / "live"
        live_dir.mkdir(parents=True, exist_ok=True)
        fname = "transcript.translated.json" if translated else "transcript.json"
        path = live_dir / fname
        write_json_atomic(path, data)
        return path

    def save_partial_transcript(self, session_id: str, data: dict[str, Any]) -> Path:
        path = self.session_dir(session_id) / "transcript.partial.json"
        write_json_atomic(path, data)
        return path

    def save_final_transcript(self, session_id: str, data: dict[str, Any]) -> Path:
        """최종 JSON·TXT·SRT를 자동 저장하고 중간 결과 파일을 제거한다 (명세서 7.1, 12장)."""
        sdir = self.session_dir(session_id)
        json_path = sdir / "transcript.json"
        write_json_atomic(json_path, data)

        # 자동 저장 TXT/SRT에는 항상 시간을 유지한다 (명세서 10.2)
        self.export_txt(data, sdir / "transcript.txt", exclude_timestamps=False)
        self.export_srt(data, sdir / "transcript.srt")

        # 최종 변환 성공 후 중간 결과 파일 제거 (명세서 12장)
        partial_path = sdir / "transcript.partial.json"
        if partial_path.exists():
            try:
                partial_path.unlink()
            except OSError:
                pass
        return json_path

    def update_speaker_names(self, session_id: str, speaker_names: dict[str, str]) -> dict[str, Any] | None:
        """최종 전사 결과의 화자 표시 이름을 변경하고 JSON·TXT·SRT에 반영한다 (명세서 7.2)."""
        sdir = self.session_dir(session_id)
        json_path = sdir / "transcript.json"
        data = read_json_safe(json_path)
        if data is None:
            return None
        data["speaker_names"] = dict(speaker_names)
        write_json_atomic(json_path, data)
        self.export_txt(data, sdir / "transcript.txt", exclude_timestamps=False)
        self.export_srt(data, sdir / "transcript.srt")
        return data

    def load_best_transcript(self, session_id: str) -> tuple[str, dict[str, Any] | None]:
        """최종 결과 → 중간 결과 → 실시간 번역 → 실시간 결과 순으로 읽는다 (명세서 9장)."""
        sdir = self.session_dir(session_id)
        candidates = [
            ("final", sdir / "transcript.json"),
            ("partial", sdir / "transcript.partial.json"),
            ("live_translated", sdir / "live" / "transcript.translated.json"),
            ("live", sdir / "live" / "transcript.json"),
        ]
        for kind, path in candidates:
            data = read_json_safe(path)
            if data is not None:
                return kind, data
        return "none", None

    def list_recent_sessions(self, limit: int = MAX_RECENT_SESSIONS) -> list[dict[str, Any]]:
        """저장된 기록을 최신순으로 최대 limit개 반환한다 (명세서 9장)."""
        if not self.paths.recordings_dir.exists():
            return []
        entries: list[dict[str, Any]] = []
        for child in sorted(self.paths.recordings_dir.iterdir(), key=lambda p: p.name, reverse=True):
            if not child.is_dir():
                continue
            meta = read_json_safe(child / "session.json")
            if meta is None:
                meta = {
                    "session_id": child.name,
                    "created": child.name,
                    "status": "recorded",
                    "duration": 0.0,
                    "tracks": [],
                }
            else:
                meta.setdefault("session_id", child.name)
            meta["has_final"] = (child / "transcript.json").exists()
            meta["has_partial"] = (child / "transcript.partial.json").exists()
            meta["has_live"] = (
                (child / "live" / "transcript.translated.json").exists()
                or (child / "live" / "transcript.json").exists()
            )
            entries.append(meta)
            if len(entries) >= limit:
                break
        return entries

    @staticmethod
    def export_txt(
        data: dict[str, Any],
        dest_path: Path,
        *,
        exclude_timestamps: bool = False,
    ) -> Path:
        """TXT로 내보낸다 (UTF-8 BOM, 시간 제외 옵션 지원 — 명세서 10.2)."""
        segments = data.get("segments", [])
        speaker_names = data.get("speaker_names", {})
        lines: list[str] = []
        for seg in segments:
            speaker = resolve_speaker_display(
                str(seg.get("speaker", "")),
                speaker_names,
                str(seg.get("source", "")),
            )
            text = str(seg.get("text", "")).strip()
            translation = str(seg.get("translation", "")).strip()
            if not text:
                continue
            if exclude_timestamps:
                header = f"[{speaker}]"
            else:
                start = format_timestamp(seg.get("start", 0.0))
                end = format_timestamp(seg.get("end", 0.0))
                header = f"[{start} - {end}] [{speaker}]"
            lines.append(f"{header} {text}")
            if translation:
                lines.append(f"  → {translation}")

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "w", encoding="utf-8-sig", newline="\n") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        return dest_path

    @staticmethod
    def export_srt(data: dict[str, Any], dest_path: Path) -> Path:
        """SRT로 내보낸다 (UTF-8 BOM, 시간 항상 유지 — 명세서 10.2)."""
        segments = data.get("segments", [])
        speaker_names = data.get("speaker_names", {})
        blocks: list[str] = []
        idx = 1
        for seg in segments:
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            speaker = resolve_speaker_display(
                str(seg.get("speaker", "")),
                speaker_names,
                str(seg.get("source", "")),
            )
            start = format_srt_timestamp(seg.get("start", 0.0))
            end_sec = max(float(seg.get("end", 0.0)), float(seg.get("start", 0.0)) + 0.1)
            end = format_srt_timestamp(end_sec)
            translation = str(seg.get("translation", "")).strip()
            block_lines = [str(idx), f"{start} --> {end}", f"[{speaker}] {text}"]
            if translation:
                block_lines.append(translation)
            blocks.append("\n".join(block_lines))
            idx += 1

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "w", encoding="utf-8-sig", newline="\n") as f:
            f.write("\n\n".join(blocks) + ("\n" if blocks else ""))
        return dest_path

    @staticmethod
    def export_json(
        data: dict[str, Any],
        dest_path: Path,
        *,
        exclude_timestamps: bool = False,
    ) -> Path:
        """JSON으로 내보낸다 (시간 제외 시 발화의 start/end 제거 — 명세서 10.2)."""
        payload = json.loads(json.dumps(data, ensure_ascii=False))
        if exclude_timestamps:
            cleaned = []
            for seg in payload.get("segments", []):
                item = dict(seg)
                item.pop("start", None)
                item.pop("end", None)
                cleaned.append(item)
            payload["segments"] = cleaned
            payload["timestamps_excluded"] = True
        write_json_atomic(dest_path, payload)
        return dest_path
