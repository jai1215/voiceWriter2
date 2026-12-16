"""실시간 음성 청크 버퍼링, 슬라이딩 윈도우 중복 제거(Overlap Alignment) 및 문장 단위 병합 (명세서 6장)."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

import numpy as np

from voicewriter.config import (
    LIVE_MAX_ROW_CHARS,
    LIVE_MAX_ROW_DURATION_SEC,
    LIVE_MIN_COMMIT_CHARS,
    LIVE_MIN_COMMIT_WORDS,
    LIVE_MIN_CONTEXT_SEC,
    LIVE_OVERLAP_GUARD_WORDS,
    LIVE_SENTENCE_GAP_SEC,
    SOURCE_LABELS,
)

_SENTENCE_END_RE = re.compile(r"[.?!。？！…]\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!。？！])\s+")
_NORM_PUNCT_RE = re.compile(r"[^\w가-힣]+", re.UNICODE)


def _norm_token(tok: str) -> str:
    return _NORM_PUNCT_RE.sub("", tok).lower()


def _tokens_similar(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    # 잘린 단어 접두사 일치 허용 (예: "wor" <-> "world", "unthink" <-> "unthinkable")
    if min(len(a), len(b)) >= 2 and (a.startswith(b) or b.startswith(a)):
        return True
    if len(a) >= 4 and len(b) >= 4:
        return SequenceMatcher(None, a, b).ratio() >= 0.72
    return False


def strip_committed_overlap(committed_tail_text: str, window_text: str) -> str:
    """슬라이딩 창 결과(window_text)에서 이미 확정된 텍스트(committed_tail_text)와 겹치는 앞부분을 제거한다."""
    win_words = window_text.split()
    if not win_words or not committed_tail_text.strip():
        return window_text.strip()

    # 최근 35단어만 앵커 탐색에 사용
    comm_words = committed_tail_text.split()[-35:]
    comm_norm = [_norm_token(w) for w in comm_words]
    win_norm = [_norm_token(w) for w in win_words]

    n_c = len(comm_norm)
    n_w = len(win_norm)

    # 1) 가장 강력한 앵커: committed_tail의 끝 k단어가 window 내부 어디엔가 등장하는 경우
    #    (8초 슬라이딩 창이 앞으로 밀릴 때 committed의 끝부분이 window 앞~중간에 걸림)
    max_k = min(10, n_c, n_w)
    for k in range(max_k, 1, -1):
        suffix = comm_norm[-k:]
        # window의 뒤쪽에서 앞쪽으로 검색하여 가장 최신 매칭 지점을 선택
        for i in range(n_w - k, -1, -1):
            matches = sum(1 for j in range(k) if _tokens_similar(suffix[j], win_norm[i + j]))
            # k==2는 정확히 2/2 일치, k>=3은 75% 이상 일치 허용
            req = k if k <= 2 else max(2, int(k * 0.75 + 0.999))
            if matches >= req:
                return " ".join(win_words[i + k :]).strip()

    # 2) window 전체가 이미 committed_tail 안에 완전히 포함되어 있는 경우 (새 단어 없음)
    if n_w >= 2 and n_w <= n_c:
        for i in range(n_c - n_w, -1, -1):
            matches = sum(1 for j in range(n_w) if _tokens_similar(comm_norm[i + j], win_norm[j]))
            if matches >= max(2, int(n_w * 0.8)):
                return ""

    # 3) committed_tail의 끝부분과 window의 시작부분이 겹치는 경우 (일반 suffix-prefix)
    max_ov = min(n_c, n_w)
    for ov in range(max_ov, 0, -1):
        matches = sum(
            1 for j in range(ov) if _tokens_similar(comm_norm[n_c - ov + j], win_norm[j])
        )
        req = ov if ov <= 2 else max(2, int(ov * 0.75 + 0.999))
        if matches >= req:
            return " ".join(win_words[ov:]).strip()

    # 4) 1단어라도 끝단어와 정확히 일치하고 window가 이미 committed 부분 문자열을 포함할 때
    if n_c >= 3 and n_w >= 3:
        # committed의 뒤쪽 2단어 이상이 window 앞부분에 걸린 경우 (앞단어가 약간 잘린 케이스)
        for skip in range(1, min(4, n_c - 1)):
            sub = comm_norm[-(skip + 2) : -skip]
            for i in range(min(6, n_w - 1)):
                if _tokens_similar(sub[0], win_norm[i]) and _tokens_similar(sub[1], win_norm[i + 1]):
                    cut = min(n_w, i + 2 + skip)
                    return " ".join(win_words[cut:]).strip()

    return window_text.strip()


def _lcs_match_ratio(short_tokens: list[str], long_tokens: list[str]) -> float:
    """short_tokens의 단어들이 long_tokens 안에 순서대로 얼마나 포함되는지(0~1) 계산한다."""
    if not short_tokens or not long_tokens:
        return 0.0
    m, n = len(short_tokens), len(long_tokens)
    dp = [0] * (n + 1)
    for i in range(m):
        prev = 0
        s_tok = short_tokens[i]
        for j in range(n):
            temp = dp[j + 1]
            if _tokens_similar(s_tok, long_tokens[j]):
                dp[j + 1] = prev + 1
            elif dp[j] > dp[j + 1]:
                dp[j + 1] = dp[j]
            prev = temp
    return dp[n] / m


def merge_active_text(existing: str, incoming: str) -> str:
    """진행 중(provisional) 행의 기존 텍스트와 새 슬라이딩 창 잔여 텍스트를 자연스럽게 합친다."""
    ex = existing.strip()
    inc = incoming.strip()
    if not ex:
        return inc
    if not inc:
        return ex

    ex_words = ex.split()
    inc_words = inc.split()
    ex_norm = [_norm_token(w) for w in ex_words]
    inc_norm = [_norm_token(w) for w in inc_words]

    if len(ex_norm) == 1 and _tokens_similar(ex_norm[0], inc_norm[0]):
        return inc

    # Case A: existing이 incoming의 앞부분(수정·확장본)에 대부분 포함되는 경우
    #         (단, incoming의 시작이 existing의 시작과 맞물릴 때만 통째로 교체하여 앞부분 유실 방지)
    if len(ex_norm) >= 2 and len(inc_norm) >= 2:
        starts_aligned = any(
            _tokens_similar(ex_norm[0], inc_norm[j]) for j in range(min(3, len(inc_norm)))
        ) or any(
            _tokens_similar(ex_norm[1], inc_norm[j]) for j in range(min(3, len(inc_norm)))
        )
        if starts_aligned:
            compare_slice = inc_norm[: len(ex_norm) + 4]
            lcs_r = _lcs_match_ratio(ex_norm, compare_slice)
            head2_match = _tokens_similar(ex_norm[0], inc_norm[0]) and _tokens_similar(ex_norm[1], inc_norm[1])
            if lcs_r >= 0.58 or (head2_match and lcs_r >= 0.5):
                return inc
        # 반대로 incoming이 더 짧고 이미 existing 내부에 포함되면 기존 유지
        if len(inc_norm) < len(ex_norm) and _lcs_match_ratio(inc_norm, ex_norm) >= 0.8:
            return ex

    # Case B: existing의 뒷부분과 incoming의 앞부분이 겹치는 경우 -> 겹치는 부분 이어붙이기
    max_ov = min(len(ex_norm), len(inc_norm))
    for ov in range(max_ov, 1, -1):
        matches = sum(
            1 for j in range(ov) if _tokens_similar(ex_norm[len(ex_norm) - ov + j], inc_norm[j])
        )
        req = ov if ov <= 2 else max(2, int(ov * 0.75 + 0.999))
        if matches >= req:
            prefix = ex_words[: len(ex_words) - ov]
            return " ".join(prefix + inc_words).strip()

    # Case C: incoming의 앞쪽 단어가 existing 중간~뒤쪽과 겹치는 경우 (창이 밀려 앞부분이 잘림)
    if len(inc_norm) >= 3 and len(ex_norm) >= 3:
        anchor_k = min(4, len(inc_norm))
        anchor = inc_norm[:anchor_k]
        for i in range(len(ex_norm) - 1, -1, -1):
            if i + anchor_k <= len(ex_norm):
                m = sum(1 for j in range(anchor_k) if _tokens_similar(ex_norm[i + j], anchor[j]))
                if m >= max(2, int(anchor_k * 0.75 + 0.999)):
                    return " ".join(ex_words[:i] + inc_words).strip()

    # Case D: 슬라이딩 창이 기존 텍스트의 앞부분 일부를 잘라먹고 뒤로 연장된 경우
    #         (예: existing 뒤쪽 4~8단어가 incoming 앞쪽에서 순서대로 매칭)
    if len(ex_norm) >= 4 and len(inc_norm) >= 3:
        tail_len = min(8, len(ex_norm))
        ex_tail = ex_norm[-tail_len:]
        if _lcs_match_ratio(ex_tail, inc_norm[: tail_len + 4]) >= 0.65:
            # existing에서 ex_tail 직전까지만 살리고 incoming을 이어붙임
            return " ".join(ex_words[:-tail_len] + inc_words).strip()

    return f"{ex} {inc}".strip()


def refine_with_overlap_consensus(prev_window_text: str, curr_window_text: str) -> str:
    """연속된 두 오버랩 창의 경계 오인식을 보정한다.

    - 현재 창 시작 경계(앞 1~2단어)는 오디오가 잘려 오인식되기 쉬우므로,
      직전 창에서 충분한 문맥 중앙에 있던 온전한 단어(예: Chromoography -> chromatography)로 보정한다.
    - 현재 창 후반부(새로 들어온 구간)는 뒤 문맥을 더 많이 본 현재 창의 표기를 채택한다.
    """
    prev_words = prev_window_text.split()
    curr_words = curr_window_text.split()
    if len(prev_words) < 4 or len(curr_words) < 4:
        return curr_window_text.strip()

    prev_norm = [_norm_token(w) for w in prev_words]
    curr_norm = [_norm_token(w) for w in curr_words]

    # 현재 창의 2~4번째 단어(인덱스 1..3)가 직전 창 내부에서 정확히 일치하는 앵커를 찾는다.
    anchor_len = min(3, len(curr_norm) - 1)
    if anchor_len < 2:
        return curr_window_text.strip()

    anchor = curr_norm[1 : 1 + anchor_len]
    for i in range(1, len(prev_norm) - anchor_len + 1):
        if all(_tokens_similar(prev_norm[i + j], anchor[j]) for j in range(anchor_len)):
            # 직전 창의 직전 단어(prev_words[i-1])가 현재 창의 잘린 첫 단어(curr_words[0])보다 온전하면 보정
            p_word = prev_words[i - 1]
            c_word = curr_words[0]
            p_n = prev_norm[i - 1]
            c_n = curr_norm[0]
            if p_n != c_n and (
                (len(c_n) < len(p_n) and (p_n.endswith(c_n) or p_n.startswith(c_n)))
                or (len(c_n) >= 3 and SequenceMatcher(None, p_n, c_n).ratio() >= 0.65)
            ):
                curr_words[0] = p_word
            break

    return " ".join(curr_words).strip()


def split_sentences(text: str) -> list[str]:
    """문장부호(. ? ! 。 ？ ！) 기준으로 문장을 분리한다."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts if parts else [cleaned]


def _is_complete_sentence_for_newline(sentence: str) -> bool:
    """짧은 파편('that.', 'quality.', 'eat.')은 줄바꿈하지 않고, 완성된 문장일 때만 True."""
    s = sentence.strip()
    if not s:
        return False
    if not _SENTENCE_END_RE.search(s):
        return False
    words = s.split()
    return len(words) >= LIVE_MIN_COMMIT_WORDS or len(s) >= LIVE_MIN_COMMIT_CHARS


def _group_sentences_avoiding_fragments(sentences: list[str]) -> list[str]:
    """짧은 조각 문장은 앞/뒤 문장에 합쳐서 1~2단어짜리 잦은 줄바꿈을 방지한다."""
    if len(sentences) <= 1:
        return sentences
    grouped: list[str] = []
    buf = ""
    for idx, sent in enumerate(sentences):
        candidate = f"{buf} {sent}".strip() if buf else sent.strip()
        is_last = idx == len(sentences) - 1
        if is_last:
            grouped.append(candidate)
            buf = ""
        elif _is_complete_sentence_for_newline(candidate):
            grouped.append(candidate)
            buf = ""
        else:
            buf = candidate
    if buf:
        grouped.append(buf)
    return grouped


@dataclass
class LiveAudioBuffer:
    """입력별(마이크 / PC 소리) 16kHz 모노 실시간 오디오 링/누적 버퍼."""

    source: str
    window_sec: float = LIVE_MIN_CONTEXT_SEC
    _chunks: list[np.ndarray] = field(default_factory=list)
    _total_samples: int = 0
    _last_processed_samples: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def append(self, audio_16k: np.ndarray, elapsed_sec: float | None = None, *, streaming: bool = False) -> None:
        if audio_16k.size == 0:
            return
        with self._lock:
            # WASAPI 재생 중단 중에는 콜백이 없다. 녹음 시간은 복원하되
            # 긴 공백 전체를 메모리에 할당하거나 디코더에 보내지 않는다.
            if self.source == "system" and elapsed_sec is not None:
                gap = round(elapsed_sec * 16000) - self._total_samples - audio_16k.size
                if gap > 4000:
                    if self._total_samples == 0 or (
                        not streaming and gap >= LIVE_SENTENCE_GAP_SEC * 16000
                        and self._last_processed_samples == self._total_samples
                    ):
                        # 새 발화 앞에 이미 지난 무음을 붙이면 인식 시각이 앞당겨진다.
                        self._chunks.clear()
                        self._last_processed_samples += gap
                    else:
                        limit = LIVE_SENTENCE_GAP_SEC if streaming else self.window_sec
                        self._chunks.append(np.zeros(min(gap, int(limit * 16000)), dtype=np.float32))
                    self._total_samples += gap
            self._chunks.append(audio_16k.astype(np.float32, copy=False))
            self._total_samples += int(audio_16k.size)

    def total_seconds(self) -> float:
        with self._lock:
            return self._total_samples / 16000.0

    def pop_new_audio(self, min_samples: int = 1) -> tuple[np.ndarray, float, float]:
        """스트리밍 엔진(Zipformer)용으로 마지막 처리 이후 새로 들어온 오디오만 꺼낸다."""
        with self._lock:
            if self._total_samples - self._last_processed_samples < min_samples:
                end = self._last_processed_samples / 16000.0
                return np.empty(0, dtype=np.float32), end, end
            merged = np.concatenate(self._chunks, axis=0)
            self._chunks = []
            start_sec = (self._total_samples - merged.size) / 16000.0
            self._last_processed_samples = self._total_samples
            end_sec = self._last_processed_samples / 16000.0
            return merged, start_sec, end_sec

    def snapshot_window(
        self, max_window_sec: float = LIVE_MIN_CONTEXT_SEC, *, min_samples: int = 1
    ) -> tuple[np.ndarray, float, float, int]:
        """비스트리밍 엔진(SenseVoice, Parakeet, Whisper)용으로 최근 문맥 창을 반환한다."""
        with self._lock:
            end_sec = self._total_samples / 16000.0
            new_samples = self._total_samples - self._last_processed_samples
            if new_samples < min_samples:
                return np.empty(0, dtype=np.float32), end_sec, end_sec, 0
            merged = np.concatenate(self._chunks, axis=0)
            max_samples = int(max(max_window_sec, LIVE_MIN_CONTEXT_SEC) * 16000)
            if merged.size > max_samples:
                merged = merged[-max_samples:]
            self._chunks = [merged]
            start_sec = max(0.0, end_sec - (merged.size / 16000.0))
            self._last_processed_samples = self._total_samples
            return merged, start_sec, end_sec, new_samples


def should_split_row(
    prev_seg: dict[str, Any],
    new_start: float,
    new_end: float,
    new_text: str,
) -> bool:
    """문장부호, 1.2초 발화 간격, 최대 12초 또는 240자 기준으로 행을 분리할지 결정한다 (명세서 6장)."""
    prev_text = str(prev_seg.get("text", "")).strip()
    if not prev_text:
        return False
    if _SENTENCE_END_RE.search(prev_text):
        return True
    gap = new_start - float(prev_seg.get("end", 0.0))
    if gap >= LIVE_SENTENCE_GAP_SEC:
        return True
    combined_dur = new_end - float(prev_seg.get("start", 0.0))
    if combined_dur >= LIVE_MAX_ROW_DURATION_SEC:
        return True
    if len(prev_text) + 1 + len(new_text.strip()) > LIVE_MAX_ROW_CHARS:
        return True
    return False


def _compute_stable_char_len(prev_text: str, new_text: str) -> int:
    """한 행 안에서 직전 창과 합의(확정)된 앞부분 글자 수를 계산한다.

    끝쪽 LIVE_OVERLAP_GUARD_WORDS 단어는 아직 보정될 수 있으므로 미확정(italic)으로 남긴다.
    """
    new_words = new_text.split()
    if len(new_words) <= LIVE_OVERLAP_GUARD_WORDS:
        return 0
    if not prev_text.strip():
        return 0

    prev_words = prev_text.split()
    max_stable_words = len(new_words) - LIVE_OVERLAP_GUARD_WORDS
    limit = min(len(prev_words), max_stable_words)

    matched = 0
    for i in range(limit):
        if _tokens_similar(_norm_token(prev_words[i]), _norm_token(new_words[i])):
            matched += 1
        else:
            break

    if matched <= 0:
        return 0
    stable_prefix = " ".join(new_words[:matched])
    # 뒤따르는 미확정 단어와의 공백까지 포함해 자연스럽게 분리
    if len(stable_prefix) < len(new_text) and new_text[len(stable_prefix)] == " ":
        return len(stable_prefix) + 1
    return min(len(stable_prefix), len(new_text))


class LiveSegmentMerger:
    """슬라이딩 윈도우 중복을 제거하고 문장 단위로 확정·병합하는 실시간 자막 병합기 (명세서 6장)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._segments: list[dict[str, Any]] = []
        self._active_idx_by_source: dict[str, int] = {}
        self._committed_tail_by_source: dict[str, str] = {}
        self._last_window_by_source: dict[str, str] = {}
        self._next_id = 1

    def update_from_stream(
        self, source: str, start_sec: float, end_sec: float, text: str, endpoint: bool
    ) -> list[dict[str, Any]]:
        """Zipformer는 발화 시작부터의 수정본을 반환한다. 끝점마다 새 행을 시작한다."""
        with self._lock:
            idx = self._active_idx_by_source.get(source)
            if idx is not None:
                seg = self._segments[idx]
                self._update_seg_text_locked(seg, text or seg["text"], end_sec, provisional=not endpoint)
                if endpoint:
                    self._active_idx_by_source.pop(source)
            elif text:
                speaker = f"{SOURCE_LABELS.get(source, source)} · 실시간 미리보기"
                self._append_new_locked(source, speaker, start_sec, end_sec, text, not endpoint)
            return self._sorted_copy_locked()

    def update_from_window(
        self,
        *,
        source: str,
        start_sec: float,
        end_sec: float,
        text: str,
        provisional: bool = True,
    ) -> list[dict[str, Any]]:
        """슬라이딩 창 결과에 오버랩 경계 보정을 적용하고, 확정 구간 중복을 제거해 문장 단위로 병합한다."""
        cleaned = " ".join((text or "").split()).strip()
        if not cleaned:
            return self.get_segments()

        src_label = SOURCE_LABELS.get(source, source)
        speaker = f"{src_label} · 실시간 미리보기"

        with self._lock:
            # 0. 직전 오버랩 창과의 경계 합의 보정 (앞쪽 잘린 단어 복원)
            prev_win = self._last_window_by_source.get(source, "")
            if prev_win:
                cleaned = refine_with_overlap_consensus(prev_win, cleaned)
            self._last_window_by_source[source] = cleaned

            # 1. 이미 확정(committed)된 문장들과 겹치는 앞부분 제거
            committed_tail = self._committed_tail_by_source.get(source, "")
            fresh_text = strip_committed_overlap(committed_tail, cleaned)
            if not fresh_text:
                return self._sorted_copy_locked()

            active_idx = self._active_idx_by_source.get(source)
            active_seg = (
                self._segments[active_idx]
                if (active_idx is not None and 0 <= active_idx < len(self._segments))
                else None
            )

            # 2. 발화 간격(1.2초 이상 공백)이 생기면 기존 임시 행을 먼저 확정
            if active_seg is not None and (start_sec - float(active_seg.get("end", 0.0))) >= LIVE_SENTENCE_GAP_SEC:
                self._commit_active_locked(source)
                active_seg = None
                committed_tail = self._committed_tail_by_source.get(source, "")
                fresh_text = strip_committed_overlap(committed_tail, cleaned)
                if not fresh_text:
                    return self._sorted_copy_locked()

            # 3. 기존 임시 행과 새 잔여 텍스트를 중복 없이 결합
            if active_seg is not None:
                combined = merge_active_text(str(active_seg.get("text", "")), fresh_text)
                row_start = float(active_seg["start"])
            else:
                combined = fresh_text
                row_start = max(0.0, start_sec)

            # 4. 문장 분리 + 짧은 조각 줄바꿈 방지 + 오버랩 경계 보호:
            #    한 문장이 충분히 완성되었고(최소 5단어/25자 + 문장부호) 뒤에 새 문장이 충분히 이어질 때만 줄바꿈한다.
            raw_sentences = split_sentences(combined)
            sentences = _group_sentences_avoiding_fragments(raw_sentences)
            if not sentences:
                return self._sorted_copy_locked()

            can_commit_prefix = (
                len(sentences) > 1
                and _is_complete_sentence_for_newline(sentences[0])
                and (
                    (not provisional)
                    or len(sentences) >= 3
                    or len(sentences[-1].split()) > LIVE_OVERLAP_GUARD_WORDS
                )
            )

            if can_commit_prefix:
                # 앞쪽 완성 문장들을 시간 비례로 분할하여 확정
                total_chars = max(1, sum(len(s) for s in sentences))
                span = max(0.2, end_sec - row_start)
                cur_t = row_start

                for s_idx, sent in enumerate(sentences[:-1]):
                    frac = len(sent) / total_chars
                    sent_end = min(end_sec, cur_t + span * frac)
                    if s_idx == 0 and active_seg is not None:
                        self._update_seg_text_locked(active_seg, sent, sent_end, provisional=False)
                        self._append_committed_tail_locked(source, sent)
                        self._active_idx_by_source.pop(source, None)
                        active_seg = None
                    else:
                        self._append_new_locked(source, speaker, cur_t, sent_end, sent, provisional=False)
                        self._append_committed_tail_locked(source, sent)
                    cur_t = sent_end

                # 마지막 문장은 아직 발화 중일 수 있으므로 provisional 상태로 새 행 유지
                tail_sent = sentences[-1]
                self._append_new_locked(
                    source, speaker, cur_t, end_sec, tail_sent, provisional=provisional
                )
                if not provisional:
                    self._commit_active_locked(source)
                return self._sorted_copy_locked()

            # 단일 문장이거나 꼬리 문장이 아직 경계 보류 상태인 경우
            only_sent = combined if len(sentences) > 1 else sentences[0]
            if active_seg is not None:
                self._update_seg_text_locked(active_seg, only_sent, end_sec, provisional=provisional)
            else:
                self._append_new_locked(
                    source, speaker, row_start, end_sec, only_sent, provisional=provisional
                )
                active_idx = self._active_idx_by_source.get(source)
                active_seg = self._segments[active_idx] if active_idx is not None else None

            # 최대 길이(12초 또는 240자) 초과 시 확정하여 행이 무한정 길어지지 않게 함
            if active_seg is not None:
                dur = float(active_seg["end"]) - float(active_seg["start"])
                if (not provisional) or dur >= LIVE_MAX_ROW_DURATION_SEC or len(only_sent) >= LIVE_MAX_ROW_CHARS:
                    self._commit_active_locked(source)

            return self._sorted_copy_locked()

    def add_skipped_notice(self, source: str, start_sec: float, end_sec: float) -> list[dict[str, Any]]:
        """처리 밀림 시 생략 구간을 표시한다 (명세서 6장)."""
        src_label = SOURCE_LABELS.get(source, source)
        speaker = f"{src_label} · 실시간 미리보기"
        with self._lock:
            self._commit_active_locked(source)
            self._append_new_locked(
                source,
                speaker,
                start_sec,
                end_sec,
                "[실시간 미리보기 일부 생략 — 종료 후 최종 변환에서 전체 처리]",
                provisional=False,
            )
            return self._sorted_copy_locked()

    def finalize_all(self) -> list[dict[str, Any]]:
        with self._lock:
            for source in list(self._active_idx_by_source.keys()):
                self._commit_active_locked(source)
            for seg in self._segments:
                seg["provisional"] = False
                seg.pop("stable_len", None)
            self._active_idx_by_source.clear()
            return self._sorted_copy_locked()

    def apply_translation(self, segment_id: int, source_text: str, ko_text: str) -> bool:
        """원문이 일치하는 발화에 한국어 번역을 적용한다 (원문 수정 시 불일치 번역 방지 — 명세서 8장)."""
        with self._lock:
            for seg in self._segments:
                if seg.get("id") == segment_id:
                    if str(seg.get("text", "")).strip() == source_text.strip():
                        seg["translation"] = ko_text
                        seg["translation_source"] = source_text.strip()
                        return True
                    return False
        return False

    def get_segments(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._sorted_copy_locked()

    def _update_seg_text_locked(
        self, seg: dict[str, Any], text: str, end_sec: float, *, provisional: bool
    ) -> None:
        prev_text = str(seg.get("text", ""))
        seg["end"] = round(max(float(seg["end"]), end_sec), 3)
        if prev_text != text:
            seg["text"] = text
            if seg.get("translation_source") != text:
                seg.pop("translation", None)
        seg["provisional"] = provisional
        if provisional:
            seg["stable_len"] = _compute_stable_char_len(prev_text, text)
        else:
            seg.pop("stable_len", None)

    def _commit_active_locked(self, source: str) -> None:
        idx = self._active_idx_by_source.pop(source, None)
        if idx is not None and 0 <= idx < len(self._segments):
            seg = self._segments[idx]
            seg["provisional"] = False
            seg.pop("stable_len", None)
            self._append_committed_tail_locked(source, str(seg.get("text", "")))

    def _append_committed_tail_locked(self, source: str, text: str) -> None:
        prev = self._committed_tail_by_source.get(source, "")
        combined = f"{prev} {text}".strip()
        # 최근 60단어까지만 유지
        words = combined.split()
        if len(words) > 60:
            words = words[-60:]
        self._committed_tail_by_source[source] = " ".join(words)

    def _append_new_locked(
        self,
        source: str,
        speaker: str,
        start_sec: float,
        end_sec: float,
        text: str,
        provisional: bool,
    ) -> None:
        seg = {
            "id": self._next_id,
            "start": round(max(0.0, start_sec), 3),
            "end": round(max(start_sec, end_sec), 3),
            "source": source,
            "speaker": speaker,
            "text": text,
            "provisional": provisional,
        }
        if provisional:
            seg["stable_len"] = 0
        self._next_id += 1
        self._segments.append(seg)
        if provisional:
            self._active_idx_by_source[source] = len(self._segments) - 1
        else:
            self._active_idx_by_source.pop(source, None)

    def _sorted_copy_locked(self) -> list[dict[str, Any]]:
        ordered = sorted(
            self._segments,
            key=lambda s: (float(s.get("start", 0.0)), int(s.get("id", 0))),
        )
        return [dict(s) for s in ordered]
