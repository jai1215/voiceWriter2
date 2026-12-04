"""VoiceWriter 설정, 상수, 모델 카탈로그 및 데이터 모델 정의."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# UI 상수 (명세서 3장)
DEFAULT_WINDOW_WIDTH = 1200
DEFAULT_WINDOW_HEIGHT = 850
MIN_WINDOW_WIDTH = 1000
MIN_WINDOW_HEIGHT = 700
TABLE_FONT_SIZE_PT = 12
TABLE_MIN_ROW_HEIGHT_PX = 36
MAX_RECENT_SESSIONS = 60

# 오디오 / 레벨 미터 상수 (명세서 4장)
AUDIO_LEVEL_UPDATE_MS = 100
AUDIO_SILENCE_TIMEOUT_SEC = 0.5
AUDIO_DETECT_NORM_THRESHOLD = 0.1  # 약 -54 dBFS
AUDIO_DBFS_MIN = -60.0
AUDIO_DBFS_MAX = 0.0

# 실시간 자막 문장 병합 및 오버랩 보정 상수 (명세서 6장)
LIVE_MIN_CONTEXT_SEC = 10.0  # 충분한 문맥과 오버랩 구간 확보 (10초 슬라이딩 창)
LIVE_OVERLAP_GUARD_WORDS = 3  # 창 끝 경계 잘림 방지를 위한 보류 단어 수
LIVE_MIN_COMMIT_WORDS = 5  # 최소 5단어(또는 25자) 이상일 때만 문장 완성으로 줄바꿈
LIVE_MIN_COMMIT_CHARS = 25
LIVE_SENTENCE_GAP_SEC = 2.5  # 확실한 발화 공백(2.5초)일 때만 줄바꿈
LIVE_MAX_ROW_DURATION_SEC = 18.0
LIVE_MAX_ROW_CHARS = 220
LIVE_FINALIZE_TIMEOUT_SEC = 15.0

# 지원 가져오기 확장자 (명세서 9장)
SUPPORTED_IMPORT_EXTENSIONS = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".mp4", ".webm")

# 표시 이름 매핑
SOURCE_LABELS = {
    "microphone": "마이크",
    "system": "PC 소리",
    "file": "파일",
}

LANGUAGE_OPTIONS: list[tuple[str, str]] = [
    ("auto", "자동 감지"),
    ("ko", "한국어"),
    ("en", "English"),
]

# 실시간 자막 모델 (명세서 2장 + 최신 고성능 모델 Moonshine Streaming Medium 245M, Parakeet TDT v3 추가)
LIVE_MODEL_OPTIONS: list[tuple[str, str]] = [
    ("moonshine-streaming-medium", "Moonshine Streaming Medium (245M · 기본)"),
    ("sensevoice", "SenseVoice (다국어 · 초고속)"),
    ("parakeet-tdt-v3", "Parakeet TDT v3 (최신 0.6B · 영어/다국어)"),
    ("zipformer-ko", "한국어 Zipformer (0.5초 스트리밍)"),
    ("whisper-tiny", "Whisper tiny"),
    ("whisper-base", "Whisper base"),
    ("whisper-small", "Whisper small"),
    ("whisper-large-v3-turbo", "Whisper large-v3-turbo"),
]

LIVE_INTERVAL_OPTIONS: list[tuple[float, str]] = [
    (0.5, "0.5초"),
    (1.0, "1초"),
    (2.0, "2초"),
    (3.0, "3초"),
    (4.0, "4초"),
]

# 최종 변환 모델 (명세서 2장 + Parakeet TDT v3 옵션)
FINAL_MODEL_OPTIONS: list[tuple[str, str]] = [
    ("base", "Whisper base"),
    ("small", "Whisper small"),
    ("medium", "Whisper medium"),
    ("large-v3-turbo", "Whisper large-v3-turbo"),
    ("large-v3", "Whisper large-v3"),
    ("parakeet-tdt-v3", "Parakeet TDT v3 (최신 0.6B · 초고속)"),
]

SPEAKER_COUNT_OPTIONS: list[tuple[str, str]] = [
    ("auto", "자동"),
    ("none", "분리 안 함"),
    ("1", "1"),
    ("2", "2"),
    ("3", "3"),
    ("4", "4"),
    ("5", "5"),
    ("6", "6"),
    ("8", "8"),
]

# 연산 장치 선택 (명세서 2장 + 노트북 범용 GPU DirectML 지원)
COMPUTE_OPTIONS: list[tuple[str, str]] = [
    ("auto", "자동 (GPU 우선)"),
    ("cpu", "CPU"),
    ("cuda", "NVIDIA CUDA"),
    ("directml", "DirectML (노트북 GPU)"),
]

TRANSLATION_MODEL_OPTIONS: list[tuple[str, str]] = [
    ("quickmt-en-ko", "QuickMT En→Ko (경량 · 초고속)"),
    ("nllb-200-distilled-600M", "NLLB-200 600M (고품질 다국어)"),
]


@dataclass
class AppSettings:
    """사용자 설정 스냅샷 (녹음 시작 시 / 작업 등록 시 복사하여 불변 적용)."""

    mic_enabled: bool = True
    mic_device_index: int | None = None
    mic_device_name: str = ""
    system_enabled: bool = True
    system_device_index: int | None = None
    system_device_name: str = ""
    language: str = "auto"
    live_enabled: bool = True
    live_model: str = "moonshine-streaming-medium"
    live_interval: float = 2.0
    transcribe_on_stop: bool = False
    final_model: str = "small"
    speaker_count: str = "auto"
    stt_compute: str = "auto"
    diarization_compute: str = "auto"
    translate_en_to_ko: bool = False
    translation_model: str = "quickmt-en-ko"
    exclude_timestamps_on_export: bool = False
    settings_expanded: bool = False

    def copy(self) -> "AppSettings":
        return AppSettings(**asdict(self))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppSettings":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def effective_live_interval(self) -> float:
        """한국어 Zipformer는 갱신 간격을 0.5초로 고정한다 (명세서 2장)."""
        if self.live_model == "zipformer-ko":
            return 0.5
        return float(self.live_interval)


@dataclass
class AppPaths:
    """실행 파일 옆 data/ 디렉터리 경로 관리 (명세서 12장)."""

    root_dir: Path
    data_dir: Path = field(init=False)
    recordings_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    jobs_dir: Path = field(init=False)
    logs_dir: Path = field(init=False)
    errors_log: Path = field(init=False)

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir).resolve()
        self.data_dir = self.root_dir / "data"
        self.recordings_dir = self.data_dir / "recordings"
        self.models_dir = self.data_dir / "models"
        self.jobs_dir = self.data_dir / "jobs"
        self.logs_dir = self.data_dir / "logs"
        self.errors_log = self.data_dir / "errors.log"

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.recordings_dir,
            self.models_dir,
            self.jobs_dir,
            self.logs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
