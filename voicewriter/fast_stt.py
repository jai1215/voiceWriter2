"""오디오 디코딩(16kHz mono) 및 고속 STT 엔진(SenseVoice, Parakeet TDT v3, 한국어 Zipformer, faster-whisper)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voicewriter.compute import ComputeSelection, resolve_stt_compute
from voicewriter.config import AppPaths
from voicewriter.models import ensure_catalog_model, ensure_moonshine_model, ensure_whisper_model

logger = logging.getLogger("voicewriter.fast_stt")

_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|]+\|>")


@dataclass
class WordTiming:
    start: float
    end: float
    word: str


@dataclass
class STTResult:
    text: str
    words: list[WordTiming]
    language: str = ""
    compute: dict[str, Any] | None = None


def pcm16_to_float16k(pcm_bytes: bytes, sample_rate: int, channels: int) -> np.ndarray:
    """PCM 16-bit 바이트를 16kHz 모노 float32(-1~1) 배열로 변환한다."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        usable = (samples.size // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)
    if sample_rate != 16000 and samples.size > 0:
        import soxr

        samples = soxr.resample(samples, sample_rate, 16000, quality="HQ").astype(np.float32)
    return samples


def load_audio_16k(path: Path) -> tuple[np.ndarray, float]:
    """WAV/MP3/M4A/FLAC/OGG/MP4/WebM 파일을 16kHz 모노 float32 배열과 길이(초)로 읽는다."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros(0, dtype=np.float32), 0.0

    # WAV/FLAC/OGG는 soundfile로 빠르게 시도
    if path.suffix.lower() in {".wav", ".flac", ".ogg"}:
        try:
            import soundfile as sf

            audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
            if audio.size == 0:
                return np.zeros(0, dtype=np.float32), 0.0
            mono = audio.mean(axis=1).astype(np.float32)
            if sr != 16000:
                import soxr

                mono = soxr.resample(mono, sr, 16000, quality="HQ").astype(np.float32)
            return mono, float(mono.size) / 16000.0
        except Exception:
            pass

    # MP3, M4A, MP4, WebM 등은 PyAV로 디코딩
    import av

    chunks: list[np.ndarray] = []
    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return np.zeros(0, dtype=np.float32), 0.0
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        for frame in container.decode(audio_streams[0]):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames]
            for rf in resampled_frames:
                if rf is None:
                    continue
                arr = rf.to_ndarray()
                if arr.ndim == 2:
                    arr = arr[0]
                chunks.append(arr.astype(np.float32))
        # flush
        flushed = resampler.resample(None)
        if flushed:
            if not isinstance(flushed, list):
                flushed = [flushed]
            for rf in flushed:
                arr = rf.to_ndarray()
                if arr.ndim == 2:
                    arr = arr[0]
                chunks.append(arr.astype(np.float32))

    if not chunks:
        return np.zeros(0, dtype=np.float32), 0.0
    mono = np.concatenate(chunks, axis=0)
    return mono, float(mono.size) / 16000.0


def _clean_sensevoice_text(raw: str) -> str:
    cleaned = _SENSEVOICE_TAG_RE.sub("", raw or "")
    return " ".join(cleaned.split()).strip()


class BaseLiveSTTEngine:
    engine_name: str = "base"
    is_streaming: bool = False

    def __init__(self, compute: ComputeSelection) -> None:
        self.compute = compute

    def transcribe_window(self, audio_16k: np.ndarray, language: str = "auto") -> STTResult:
        raise NotImplementedError

    def create_stream(self) -> Any:
        return None

    def feed_stream(self, stream: Any, audio_16k: np.ndarray, *, final: bool = False) -> tuple[str, bool]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class SenseVoiceEngine(BaseLiveSTTEngine):
    """Alibaba SenseVoice Small (다국어 한/영/중/일 초고속 ONNX)."""

    engine_name = "sensevoice"
    is_streaming = False

    def __init__(self, paths: AppPaths, compute_req: str = "auto", language: str = "auto") -> None:
        compute = resolve_stt_compute(compute_req, engine="sherpa-onnx")
        super().__init__(compute)
        mdir = ensure_catalog_model(paths, "sensevoice")
        import sherpa_onnx

        lang = language if language in {"ko", "en", "zh", "ja", "yue"} else ""
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(mdir / "model.int8.onnx"),
            tokens=str(mdir / "tokens.txt"),
            num_threads=4,
            use_itn=True,
            language=lang,
            provider=compute.provider,
            debug=False,
        )

    def transcribe_window(self, audio_16k: np.ndarray, language: str = "auto") -> STTResult:
        if audio_16k.size < 1600:
            return STTResult(text="", words=[], compute=self.compute.to_dict())
        stream = self._recognizer.create_stream()
        stream.accept_waveform(16000, audio_16k.astype(np.float32))
        self._recognizer.decode_stream(stream)
        text = _clean_sensevoice_text(stream.result.text)
        return STTResult(text=text, words=[], language=language, compute=self.compute.to_dict())


class ParakeetTDTEngine(BaseLiveSTTEngine):
    """NVIDIA Parakeet TDT 0.6B v3 (2025 최신 NeMo TDT, Whisper 대비 초고속·고정확도)."""

    engine_name = "parakeet-tdt-v3"
    is_streaming = False

    def __init__(self, paths: AppPaths, compute_req: str = "auto") -> None:
        compute = resolve_stt_compute(compute_req, engine="sherpa-onnx")
        super().__init__(compute)
        mdir = ensure_catalog_model(paths, "parakeet-tdt-v3")
        import sherpa_onnx

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(mdir / "encoder.int8.onnx"),
            decoder=str(mdir / "decoder.int8.onnx"),
            joiner=str(mdir / "joiner.int8.onnx"),
            tokens=str(mdir / "tokens.txt"),
            num_threads=4,
            provider=compute.provider,
            decoding_method="greedy_search",
            model_type="nemo_transducer",
            debug=False,
        )

    def transcribe_window(self, audio_16k: np.ndarray, language: str = "auto") -> STTResult:
        if audio_16k.size < 1600:
            return STTResult(text="", words=[], compute=self.compute.to_dict())
        stream = self._recognizer.create_stream()
        stream.accept_waveform(16000, audio_16k.astype(np.float32))
        self._recognizer.decode_stream(stream)
        res = stream.result
        text = " ".join((res.text or "").split()).strip()
        words: list[WordTiming] = []
        tokens = getattr(res, "tokens", None) or []
        timestamps = getattr(res, "timestamps", None) or []
        durations = getattr(res, "durations", None) or []
        if tokens and timestamps:
            cur_word = ""
            cur_start = 0.0
            cur_end = 0.0
            for idx, (tok, ts) in enumerate(zip(tokens, timestamps)):
                dur = float(durations[idx]) if idx < len(durations) else 0.08
                piece = str(tok)
                if piece.startswith("▁") or piece.startswith(" "):
                    if cur_word.strip():
                        words.append(WordTiming(start=cur_start, end=max(cur_end, cur_start + 0.05), word=cur_word.strip()))
                    cur_word = piece.lstrip("▁ ")
                    cur_start = float(ts)
                    cur_end = float(ts) + dur
                else:
                    if not cur_word:
                        cur_start = float(ts)
                    cur_word += piece
                    cur_end = float(ts) + dur
            if cur_word.strip():
                words.append(WordTiming(start=cur_start, end=max(cur_end, cur_start + 0.05), word=cur_word.strip()))
        return STTResult(text=text, words=words, language=language, compute=self.compute.to_dict())


class ZipformerKoreanEngine(BaseLiveSTTEngine):
    """한국어 Zipformer 스트리밍 트랜스듀서 (0.5초 단위 공급, 입력별 디코더 상태 유지)."""

    engine_name = "zipformer-ko"
    is_streaming = True

    def __init__(self, paths: AppPaths, compute_req: str = "auto") -> None:
        compute = resolve_stt_compute(compute_req, engine="sherpa-onnx")
        super().__init__(compute)
        mdir = ensure_catalog_model(paths, "zipformer-ko")
        import sherpa_onnx

        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(mdir / "encoder-epoch-99-avg-1.int8.onnx"),
            decoder=str(mdir / "decoder-epoch-99-avg-1.onnx"),
            joiner=str(mdir / "joiner-epoch-99-avg-1.int8.onnx"),
            tokens=str(mdir / "tokens.txt"),
            num_threads=4,
            provider=compute.provider,
            decoding_method="greedy_search",
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=2.4,
            rule2_min_trailing_silence=1.2,
            rule3_min_utterance_length=20.0,
        )

    def create_stream(self) -> Any:
        return self._recognizer.create_stream()

    def feed_stream(self, stream: Any, audio_16k: np.ndarray, *, final: bool = False) -> tuple[str, bool]:
        if audio_16k.size > 0:
            stream.accept_waveform(16000, audio_16k)
        if final:
            stream.accept_waveform(16000, np.zeros(8000, dtype=np.float32))
            stream.input_finished()
        while self._recognizer.is_ready(stream):
            self._recognizer.decode_stream(stream)
        text = self._recognizer.get_result(stream)
        endpoint = final or self._recognizer.is_endpoint(stream)
        if endpoint and not final:
            self._recognizer.reset(stream)
        return " ".join((text or "").split()).strip(), endpoint

    def transcribe_window(self, audio_16k: np.ndarray, language: str = "ko") -> STTResult:
        st = self.create_stream()
        text, _ = self.feed_stream(st, audio_16k, final=True)
        return STTResult(text=text, words=[], language="ko", compute=self.compute.to_dict())


class FastWhisperLiveEngine(BaseLiveSTTEngine):
    """faster-whisper 기반 실시간 자막 엔진 (노트북 NVIDIA GPU CUDA 가속 지원)."""

    is_streaming = False

    def __init__(self, paths: AppPaths, model_key: str, compute_req: str = "auto") -> None:
        self.engine_name = model_key
        compute = resolve_stt_compute(compute_req, engine="faster-whisper")
        super().__init__(compute)
        mdir = ensure_whisper_model(paths, model_key)
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            str(mdir),
            device=compute.device,
            compute_type=compute.compute_type,
        )

    def transcribe_window(self, audio_16k: np.ndarray, language: str = "auto") -> STTResult:
        if audio_16k.size < 1600:
            return STTResult(text="", words=[], compute=self.compute.to_dict())
        lang_arg = None if language in {"", "auto"} else language
        segments, info = self._model.transcribe(
            audio_16k.astype(np.float32),
            language=lang_arg,
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        texts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        return STTResult(
            text=" ".join(texts).strip(),
            words=[],
            language=getattr(info, "language", language) or language,
            compute=self.compute.to_dict(),
        )


class MoonshineStreamingMediumEngine(BaseLiveSTTEngine):
    """Moonshine Streaming Medium (245M) — 최신 초저지연·고정확도 실시간 STT 엔진."""

    engine_name = "moonshine-streaming-medium"
    is_streaming = False  # 10초 오버랩 슬라이딩 창 + 합의 보정 파이프라인으로 최고 정확도 확보

    def __init__(self, paths: AppPaths, compute_req: str = "auto", language: str = "auto") -> None:
        compute = resolve_stt_compute(compute_req, engine="moonshine-onnx")
        super().__init__(compute)
        model_path, model_arch = ensure_moonshine_model(paths, language=language)
        from moonshine_voice import Transcriber

        self._transcriber = Transcriber(
            model_path=str(model_path),
            model_arch=model_arch,
        )

    def transcribe_window(self, audio_16k: np.ndarray, language: str = "auto") -> STTResult:
        if audio_16k.size < 1600:
            return STTResult(text="", words=[], language=language, compute=self.compute.to_dict())
        transcript = self._transcriber.transcribe_without_streaming(
            audio_16k.astype(np.float32).tolist(),
            sample_rate=16000,
        )
        lines = [
            " ".join((line.text or "").split()).strip()
            for line in getattr(transcript, "lines", [])
            if getattr(line, "text", None) and str(line.text).strip()
        ]
        text = " ".join(lines).strip()
        return STTResult(text=text, words=[], language=language, compute=self.compute.to_dict())

    def close(self) -> None:
        if getattr(self, "_transcriber", None) is not None:
            try:
                self._transcriber.close()
            except Exception:
                pass
            self._transcriber = None


def create_live_stt_engine(
    paths: AppPaths,
    live_model: str,
    *,
    compute_req: str = "auto",
    language: str = "auto",
) -> BaseLiveSTTEngine:
    if live_model == "sensevoice":
        return SenseVoiceEngine(paths, compute_req=compute_req, language=language)
    if live_model == "moonshine-streaming-medium":
        return MoonshineStreamingMediumEngine(paths, compute_req=compute_req, language=language)
    if live_model == "parakeet-tdt-v3":
        return ParakeetTDTEngine(paths, compute_req=compute_req)
    if live_model == "zipformer-ko":
        return ZipformerKoreanEngine(paths, compute_req=compute_req)
    if live_model.startswith("whisper-"):
        return FastWhisperLiveEngine(paths, live_model, compute_req=compute_req)
    raise ValueError(f"지원하지 않는 실시간 자막 모델입니다: {live_model}")
