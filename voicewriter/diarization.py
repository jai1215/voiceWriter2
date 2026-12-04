"""입력 내부 화자 구분 (자동 / 분리 안 함 / 1 / 고정 화자 수, GPU/CPU 지원 — 명세서 7.2)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from voicewriter.compute import ComputeSelection, resolve_diarization_compute
from voicewriter.config import SOURCE_LABELS

logger = logging.getLogger("voicewriter.diarization")


@dataclass
class SpeakerSpan:
    start: float
    end: float
    speaker_index: int  # 1-based


def _extract_segment_embedding(
    audio_16k: np.ndarray,
    start_sec: float,
    end_sec: float,
    *,
    use_torch_cuda: bool = False,
) -> np.ndarray | None:
    """발화 구간에서 화자 음색 특징 벡터(MFCC + 델타 + 스펙트럼 중심/대역폭 통계)를 추출한다."""
    s = max(0, int(start_sec * 16000))
    e = min(audio_16k.size, int(end_sec * 16000))
    clip = audio_16k[s:e]
    if clip.size < 1600:  # 0.1초 미만은 특징 추출 생략
        return None

    # 에너지 정규화
    rms = float(np.sqrt(np.mean(clip**2)) + 1e-8)
    clip = clip / rms

    if use_torch_cuda:
        try:
            import torch
            import torchaudio

            wav_t = torch.from_numpy(clip).unsqueeze(0).to("cuda", dtype=torch.float32)
            mfcc_tf = torchaudio.transforms.MFCC(
                sample_rate=16000,
                n_mfcc=24,
                melkwargs={"n_fft": 512, "hop_length": 160, "n_mels": 64},
            ).to("cuda")
            mfcc = mfcc_tf(wav_t).squeeze(0)  # (24, T)
            if mfcc.shape[1] < 3:
                return None
            delta = mfcc[:, 1:] - mfcc[:, :-1]
            feat = torch.cat(
                [mfcc.mean(dim=1), mfcc.std(dim=1), delta.mean(dim=1), delta.std(dim=1)],
                dim=0,
            )
            vec = feat.detach().cpu().numpy().astype(np.float32)
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 1e-8 else None
        except Exception:
            pass

    # CPU 경로: 순수 NumPy/SciPy 기반 고속 로그 멜 스펙트로그램 + MFCC (numba JIT 지연 없음)
    from scipy.fftpack import dct

    frame_len = 512
    hop = 160
    n_frames = (clip.size - frame_len) // hop + 1
    if n_frames < 3:
        return None

    # 프레이밍 + Hann 윈도우
    indices = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = clip[indices] * np.hanning(frame_len).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames, n=frame_len, axis=1)) ** 2  # power spectrum (T, 257)

    # 40개 삼각 멜 필터뱅크
    n_mels = 40
    sr = 16000.0
    mel_min = 0.0
    mel_max = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((frame_len + 1) * hz_pts / sr).astype(int)
    bins = np.clip(bins, 0, mag.shape[1] - 1)

    fb = np.zeros((n_mels, mag.shape[1]), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = np.linspace(0.0, 1.0, center - left, endpoint=False)
        if right > center:
            fb[m - 1, center:right] = np.linspace(1.0, 0.0, right - center, endpoint=False)
        elif center < mag.shape[1]:
            fb[m - 1, center] = 1.0

    mel_spec = np.log(np.maximum(mag @ fb.T, 1e-10))
    mfcc = dct(mel_spec, type=2, axis=1, norm="ortho")[:, :24]  # (T, 24)
    delta = np.diff(mfcc, axis=0)
    vec = np.concatenate(
        [mfcc.mean(axis=0), mfcc.std(axis=0), delta.mean(axis=0), delta.std(axis=0)],
        axis=0,
    ).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else None


def assign_speakers_for_track(
    audio_16k: np.ndarray,
    segments: list[dict[str, Any]],
    *,
    source: str,
    speaker_count: str = "auto",
    compute_req: str = "auto",
) -> tuple[list[dict[str, Any]], ComputeSelection]:
    """트랙 내 발화들에 화자 식별자를 부여하고 입력별 첫 등장 순서로 번호를 정리한다 (명세서 7.2)."""
    src_label = SOURCE_LABELS.get(source, source)
    compute = resolve_diarization_compute(compute_req)

    out = [dict(s) for s in segments]
    if not out:
        return out, compute

    # 1. 분리 안 함 -> 미분류 (명세서 7.2)
    if speaker_count == "none":
        for seg in out:
            seg["speaker"] = f"{src_label} · 미분류"
        return out, compute

    # 2. 화자 수 1 -> 입력당 1명 (화자 분석 생략)
    if speaker_count == "1" or len(out) == 1:
        for seg in out:
            seg["speaker"] = f"{src_label} · 화자 1"
        return out, compute

    use_cuda = compute.device == "cuda"
    embeddings: list[np.ndarray] = []
    valid_indices: list[int] = []
    for idx, seg in enumerate(out):
        emb = _extract_segment_embedding(
            audio_16k,
            float(seg.get("start", 0.0)),
            float(seg.get("end", 0.0)),
            use_torch_cuda=use_cuda,
        )
        if emb is not None:
            embeddings.append(emb)
            valid_indices.append(idx)

    if len(embeddings) < 2:
        for seg in out:
            seg["speaker"] = f"{src_label} · 화자 1"
        return out, compute

    X = np.vstack(embeddings)
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    if speaker_count == "auto":
        # 최대 6명까지 후보 평가, 실루엣 점수가 충분히 높을 때만 분리
        max_k = min(6, len(embeddings) - 1)
        best_k = 1
        best_score = 0.22  # 단일 화자 과분리 방지 임계값
        best_labels = np.zeros(len(embeddings), dtype=int)
        for k in range(2, max_k + 1):
            try:
                clustering = AgglomerativeClustering(
                    n_clusters=k, metric="cosine", linkage="average"
                )
                labels = clustering.fit_predict(X)
                if len(set(labels)) < 2:
                    continue
                score = float(silhouette_score(X, labels, metric="cosine"))
                if score > best_score:
                    best_score = score
                    best_k = k
                    best_labels = labels
            except Exception:
                continue
        raw_labels = best_labels if best_k >= 2 else np.zeros(len(embeddings), dtype=int)
    else:
        try:
            k = max(1, min(int(speaker_count), len(embeddings)))
        except ValueError:
            k = 1
        if k == 1:
            raw_labels = np.zeros(len(embeddings), dtype=int)
        else:
            clustering = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
            raw_labels = clustering.fit_predict(X)

    # 첫 등장 순서대로 화자 번호 1, 2, 3... 부여 (명세서 7.2)
    order_map: dict[int, int] = {}
    next_num = 1
    assigned_by_idx: dict[int, int] = {}
    for seg_idx, raw_lbl in zip(valid_indices, raw_labels):
        lbl = int(raw_lbl)
        if lbl not in order_map:
            order_map[lbl] = next_num
            next_num += 1
        assigned_by_idx[seg_idx] = order_map[lbl]

    # 임베딩 추출 불가했던 짧은 발화는 가장 가까운 이전/다음 발화의 화자 상속
    last_spk = 1
    for idx, seg in enumerate(out):
        if idx in assigned_by_idx:
            last_spk = assigned_by_idx[idx]
        seg["speaker"] = f"{src_label} · 화자 {last_spk}"

    return out, compute
