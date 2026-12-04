"""영어 → 한국어 로컬 번역 (QuickMT CTranslate2 int8 기본 + NLLB-200 옵션, 명세서 8장)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from voicewriter.compute import resolve_translation_compute
from voicewriter.config import AppPaths
from voicewriter.models import ensure_catalog_model

logger = logging.getLogger("voicewriter.translation")

_LATIN_RE = re.compile(r"[A-Za-z]")
_HANGUL_RE = re.compile(r"[가-힣ㄱ-ㅎㅏ-ㅣ]")


def is_english_only_text(text: str) -> bool:
    """영문자가 있고 한글이 없는 문장만 번역 대상으로 판정한다 (명세서 8장)."""
    if not text or not text.strip():
        return False
    return bool(_LATIN_RE.search(text)) and not bool(_HANGUL_RE.search(text))


class QuickMTTranslator:
    """QuickMT 영어→한국어 CTranslate2 int8 번역기 (CPU int8, 초고속 경량)."""

    def __init__(self, paths: AppPaths, model_key: str = "quickmt-en-ko") -> None:
        self.model_key = model_key
        self.compute = resolve_translation_compute()
        self.model_dir = ensure_catalog_model(paths, model_key)

        import ctranslate2
        import sentencepiece as spm

        self._translator = ctranslate2.Translator(
            str(self.model_dir),
            device=self.compute.device,
            compute_type=self.compute.compute_type,
            inter_threads=2,
            intra_threads=4,
        )

        src_spm_path = self._find_spm("src")
        tgt_spm_path = self._find_spm("tgt")
        self._src_sp = spm.SentencePieceProcessor(model_file=str(src_spm_path))
        self._tgt_sp = spm.SentencePieceProcessor(model_file=str(tgt_spm_path))

    def _find_spm(self, role: str) -> Path:
        candidates = [
            self.model_dir / f"{role}.spm.model",
            self.model_dir / f"{role}_spm.model",
            self.model_dir / "spm.model",
            self.model_dir / "sentencepiece.bpe.model",
        ]
        for c in candidates:
            if c.exists():
                return c
        for p in self.model_dir.rglob("*.model"):
            if role in p.name.lower():
                return p
        all_models = list(self.model_dir.rglob("*.model"))
        if all_models:
            return all_models[0]
        raise FileNotFoundError(f"QuickMT SentencePiece 토크나이저 파일({role})을 찾을 수 없습니다: {self.model_dir}")

    def translate_batch(self, texts: list[str]) -> list[str]:
        if not texts:
            return []
        tokenized = [self._src_sp.encode(t.strip(), out_type=str) for t in texts]
        results = self._translator.translate_batch(
            tokenized,
            beam_size=4,
            max_decoding_length=256,
            no_repeat_ngram_size=3,
        )
        outputs: list[str] = []
        for res in results:
            tokens = res.hypotheses[0] if res.hypotheses else []
            decoded = self._tgt_sp.decode(tokens)
            outputs.append(" ".join(decoded.split()).strip())
        return outputs

    def translate_one(self, text: str) -> str:
        res = self.translate_batch([text])
        return res[0] if res else ""


def translate_transcript_segments(
    data: dict[str, Any],
    paths: AppPaths,
    *,
    model_key: str = "quickmt-en-ko",
    translator: QuickMTTranslator | None = None,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """저장된 전사 데이터의 영어 전용 문장에 한국어 번역을 추가한다 (원문·시간·화자 유지, 명세서 8장)."""
    result = dict(data)
    segments = [dict(s) for s in data.get("segments", [])]
    result["segments"] = segments
    result["translation_requested"] = True
    result["translation_model"] = model_key
    result.pop("translation_error", None)

    target_indices = [
        i for i, seg in enumerate(segments) if is_english_only_text(str(seg.get("text", "")))
    ]
    if not target_indices:
        return result

    try:
        engine = translator or QuickMTTranslator(paths, model_key=model_key)
        batch_size = 16
        total = len(target_indices)
        for offset in range(0, total, batch_size):
            batch_idx = target_indices[offset : offset + batch_size]
            batch_texts = [str(segments[i]["text"]).strip() for i in batch_idx]
            translated = engine.translate_batch(batch_texts)
            for idx, ko_text in zip(batch_idx, translated):
                segments[idx]["translation"] = ko_text
                segments[idx]["translation_source"] = str(segments[idx]["text"]).strip()
            if progress_cb is not None:
                progress_cb(min(1.0, (offset + len(batch_idx)) / max(1, total)))
    except Exception as exc:
        logger.exception("영어 → 한국어 번역 실패")
        result["translation_error"] = str(exc)
        raise

    return result
