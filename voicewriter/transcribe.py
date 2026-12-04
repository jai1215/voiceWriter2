"""최종 전체 음성 변환, 화자 연결, 오프셋 병합, 중간 결과 저장 및 번역 연동 (명세서 7장, 8장)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np

from voicewriter.compute import resolve_stt_compute
from voicewriter.config import AppPaths, AppSettings, SOURCE_LABELS
from voicewriter.diarization import assign_speakers_for_track
from voicewriter.fast_stt import ParakeetTDTEngine, load_audio_16k
from voicewriter.models import ensure_whisper_model
from voicewriter.storage import SessionStorage
from voicewriter.translation import translate_transcript_segments

logger = logging.getLogger("voicewriter.transcribe")

MIN_VALID_AUDIO_SEC = 0.25


def _transcribe_track_whisper(
    audio_16k: np.ndarray,
    *,
    paths: AppPaths,
    model_size: str,
    language: str,
    compute_req: str,
    source: str,
    progress_cb: Callable[[float], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    compute = resolve_stt_compute(compute_req, engine="faster-whisper")
    mdir = ensure_whisper_model(paths, model_size)
    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(mdir),
        device=compute.device,
        compute_type=compute.compute_type,
    )
    lang_arg = None if language in {"", "auto"} else language
    duration_total = max(0.01, float(audio_16k.size) / 16000.0)

    seg_iter, info = model.transcribe(
        audio_16k.astype(np.float32),
        language=lang_arg,
        beam_size=5,
        vad_filter=True,
        word_timestamps=True,
    )

    segments: list[dict[str, Any]] = []
    for seg in seg_iter:
        text = (seg.text or "").strip()
        if not text:
            continue
        words = []
        if getattr(seg, "words", None):
            for w in seg.words:
                words.append(
                    {
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                        "word": str(w.word),
                    }
                )
        segments.append(
            {
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "source": source,
                "speaker": "",
                "text": text,
                "words": words,
            }
        )
        if progress_cb is not None:
            progress_cb(min(1.0, float(seg.end) / duration_total))

    compute_info = compute.to_dict()
    compute_info["detected_language"] = getattr(info, "language", language)
    return segments, compute_info


def _transcribe_track_parakeet(
    audio_16k: np.ndarray,
    *,
    paths: AppPaths,
    language: str,
    compute_req: str,
    source: str,
    progress_cb: Callable[[float], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """NVIDIA Parakeet TDT v3를 20초 단위 창으로 실행해 전체 트랙을 초고속 변환한다."""
    engine = ParakeetTDTEngine(paths, compute_req=compute_req)
    chunk_sec = 20.0
    chunk_samples = int(chunk_sec * 16000)
    total = audio_16k.size
    segments: list[dict[str, Any]] = []

    offset_samples = 0
    while offset_samples < total:
        end_samples = min(total, offset_samples + chunk_samples)
        chunk = audio_16k[offset_samples:end_samples]
        base_sec = offset_samples / 16000.0
        res = engine.transcribe_window(chunk, language=language)
        if res.text:
            seg_start = base_sec + (res.words[0].start if res.words else 0.0)
            seg_end = base_sec + (res.words[-1].end if res.words else (chunk.size / 16000.0))
            segments.append(
                {
                    "start": round(seg_start, 3),
                    "end": round(seg_end, 3),
                    "source": source,
                    "speaker": "",
                    "text": res.text,
                    "words": [
                        {
                            "start": round(base_sec + w.start, 3),
                            "end": round(base_sec + w.end, 3),
                            "word": w.word,
                        }
                        for w in res.words
                    ],
                }
            )
        offset_samples = end_samples
        if progress_cb is not None:
            progress_cb(min(1.0, offset_samples / max(1, total)))

    return segments, engine.compute.to_dict()


def transcribe_session(
    session_id: str,
    paths: AppPaths,
    settings: AppSettings,
    *,
    progress_cb: Callable[[str, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """세션의 전체 원본을 변환하고 화자 구분·번역·저장을 수행한다 (명세서 7장, 8장)."""
    storage = SessionStorage(paths)
    sdir = storage.session_dir(session_id)
    meta = storage.load_session_meta(session_id)
    if meta is None:
        raise FileNotFoundError(f"세션 정보를 찾을 수 없습니다: {session_id}")

    tracks = list(meta.get("tracks", []))
    if not tracks:
        raise ValueError("변환할 오디오 트랙이 없습니다.")

    last_pct = 0

    def emit(stage: str, pct: int) -> None:
        nonlocal last_pct
        # 한 작업 안에서 진행률이 감소하지 않도록 보장 (명세서 11장)
        clamped = max(last_pct, min(100, int(pct)))
        last_pct = clamped
        if progress_cb is not None:
            progress_cb(stage, clamped)

    def check_cancelled() -> None:
        if cancel_check is not None and cancel_check():
            raise InterruptedError("작업이 취소되었습니다.")

    emit("오디오 트랙 준비 중", 2)

    all_segments: list[dict[str, Any]] = []
    warnings: list[str] = []
    compute_report: dict[str, Any] = {}
    max_duration = float(meta.get("duration", 0.0))

    n_tracks = len(tracks)
    # 전체 진행률 배분: STT+화자구분 85%, 번역 10%, 저장 5%
    per_track_span = 82.0 / max(1, n_tracks)

    for t_idx, track in enumerate(tracks):
        check_cancelled()
        source = str(track.get("source", "file"))
        src_label = SOURCE_LABELS.get(source, source)
        file_name = str(track.get("file", ""))
        audio_path = sdir / file_name
        offset_sec = float(track.get("offset", 0.0))
        base_pct = 3.0 + t_idx * per_track_span

        emit(f"{src_label} 오디오 읽는 중", int(base_pct))
        audio_16k, dur_sec = load_audio_16k(audio_path)
        max_duration = max(max_duration, offset_sec + dur_sec)

        if dur_sec < MIN_VALID_AUDIO_SEC:
            msg = f"{src_label} 입력 파일({file_name})이 비어 있거나 너무 짧아({dur_sec:.2f}초) 건너뜁니다."
            logger.warning(msg)
            warnings.append(msg)
            emit(f"{src_label} 건너뜀", int(base_pct + per_track_span))
            continue

        # 1. 음성 인식
        emit(f"{src_label} 음성 변환 중 ({settings.final_model})", int(base_pct + per_track_span * 0.1))

        def _stt_prog(frac: float) -> None:
            check_cancelled()
            emit(
                f"{src_label} 음성 변환 중 ({int(frac * 100)}%)",
                int(base_pct + per_track_span * (0.1 + 0.65 * frac)),
            )

        if settings.final_model == "parakeet-tdt-v3":
            track_segs, stt_compute = _transcribe_track_parakeet(
                audio_16k,
                paths=paths,
                language=settings.language,
                compute_req=settings.stt_compute,
                source=source,
                progress_cb=_stt_prog,
            )
        else:
            track_segs, stt_compute = _transcribe_track_whisper(
                audio_16k,
                paths=paths,
                model_size=settings.final_model,
                language=settings.language,
                compute_req=settings.stt_compute,
                source=source,
                progress_cb=_stt_prog,
            )
        compute_report[f"stt:{source}"] = stt_compute

        # 2. 화자 구분
        check_cancelled()
        emit(f"{src_label} 화자 구분 중", int(base_pct + per_track_span * 0.8))
        track_segs, diar_compute = assign_speakers_for_track(
            audio_16k,
            track_segs,
            source=source,
            speaker_count=settings.speaker_count,
            compute_req=settings.diarization_compute,
        )
        compute_report[f"diarization:{source}"] = diar_compute.to_dict()

        # 3. 오프셋 적용 (녹음 시작 기준 시간으로 변환 — 명세서 7.1)
        for seg in track_segs:
            seg["start"] = round(float(seg["start"]) + offset_sec, 3)
            seg["end"] = round(float(seg["end"]) + offset_sec, 3)
            if "words" in seg:
                for w in seg["words"]:
                    w["start"] = round(float(w["start"]) + offset_sec, 3)
                    w["end"] = round(float(w["end"]) + offset_sec, 3)
            all_segments.append(seg)

        # 트랙 완료마다 중간 결과 저장 (명세서 7.1, 11장: 취소 시 중간 결과 보존)
        all_segments.sort(key=lambda s: (float(s.get("start", 0.0)), float(s.get("end", 0.0))))
        partial_payload = {
            "session_id": session_id,
            "segments": all_segments,
            "speaker_names": {},
            "settings": settings.to_dict(),
            "tracks": tracks,
            "compute": compute_report,
            "warnings": warnings,
        }
        storage.save_partial_transcript(session_id, partial_payload)
        emit(f"{src_label} 변환 완료", int(base_pct + per_track_span))

    # 시간순 최종 정렬
    all_segments.sort(key=lambda s: (float(s.get("start", 0.0)), float(s.get("end", 0.0))))

    result_data: dict[str, Any] = {
        "session_id": session_id,
        "segments": all_segments,
        "speaker_names": {},
        "settings": settings.to_dict(),
        "tracks": tracks,
        "compute": compute_report,
        "warnings": warnings,
        "no_speech_detected": len(all_segments) == 0,
    }

    # 4. 영어 → 한국어 번역 (옵션 활성화 시)
    if settings.translate_en_to_ko and all_segments:
        check_cancelled()
        emit("영어 → 한국어 번역 중", 86)
        try:
            result_data = translate_transcript_segments(
                result_data,
                paths,
                model_key=settings.translation_model,
                progress_cb=lambda f: emit("영어 → 한국어 번역 중", 86 + int(f * 10)),
            )
        except Exception as exc:
            # 번역 실패 시 원문 보존 (명세서 8장)
            result_data["translation_requested"] = True
            result_data["translation_model"] = settings.translation_model
            result_data["translation_error"] = str(exc)
            warnings.append(f"번역 실패(영어 원문은 보존됨): {exc}")

    # 5. 최종 결과 저장 (JSON, TXT, SRT + partial 삭제)
    emit("최종 결과 저장 중", 97)
    storage.save_final_transcript(session_id, result_data)
    storage.update_session_status(session_id, "transcribed", duration=max_duration)
    emit("변환 완료", 100)
    return result_data
