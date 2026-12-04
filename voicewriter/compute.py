"""연산 장치(노트북 GPU: NVIDIA CUDA / Windows DirectML / CPU) 감지 및 정책 결정."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class ComputeUnavailableError(RuntimeError):
    """사용자가 명시적으로 선택한 GPU 연산 장치를 사용할 수 없을 때 발생."""


@dataclass
class HardwareInfo:
    cuda_available: bool = False
    cuda_device_name: str = ""
    cuda_vram_gb: float = 0.0
    ct2_cuda_count: int = 0
    ort_providers: list[str] | None = None
    directml_available: bool = False
    ort_cuda_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary_text(self) -> str:
        parts: list[str] = []
        if self.cuda_available:
            vram = f" ({self.cuda_vram_gb:.1f}GB)" if self.cuda_vram_gb > 0 else ""
            parts.append(f"NVIDIA CUDA: {self.cuda_device_name}{vram}")
        if self.directml_available:
            parts.append("DirectML GPU 지원")
        if not parts:
            parts.append("CPU 모드")
        return " | ".join(parts)


@dataclass
class ComputeSelection:
    """실제 결정된 엔진·장치·양자화 및 폴백 사유."""

    requested: str
    engine: str
    device: str  # "cuda", "directml", "cpu"
    provider: str  # "cuda", "dml", "cpu" (ONNX/sherpa) or "cuda"/"cpu" (CTranslate2/torch)
    compute_type: str  # "float16", "int8_float16", "int8", "float32"
    gpu_name: str = ""
    fallback_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_CACHED_HW: HardwareInfo | None = None


def detect_hardware(force_refresh: bool = False) -> HardwareInfo:
    """현재 PC/노트북의 CUDA, DirectML, ONNX Runtime, CTranslate2 가속 가능 여부를 조사한다."""
    global _CACHED_HW
    if _CACHED_HW is not None and not force_refresh:
        return _CACHED_HW

    info = HardwareInfo(ort_providers=[])

    # 1. PyTorch CUDA (노트북 RTX/GTX 포함)
    try:
        import torch

        if torch.cuda.is_available():
            info.cuda_available = True
            info.cuda_device_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info.cuda_vram_gb = round(props.total_memory / (1024**3), 2)
    except Exception:
        pass

    # 2. CTranslate2 CUDA
    try:
        import ctranslate2

        info.ct2_cuda_count = int(ctranslate2.get_cuda_device_count())
        if info.ct2_cuda_count > 0 and not info.cuda_available:
            info.cuda_available = True
            info.cuda_device_name = "NVIDIA CUDA GPU"
    except Exception:
        pass

    # 3. ONNX Runtime Execution Providers (DirectML / CUDA)
    try:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
        info.ort_providers = providers
        info.directml_available = "DmlExecutionProvider" in providers
        info.ort_cuda_available = "CUDAExecutionProvider" in providers
    except Exception:
        info.ort_providers = ["CPUExecutionProvider"]

    _CACHED_HW = info
    return info


def _laptop_whisper_compute_type(vram_gb: float) -> str:
    """노트북 GPU VRAM 용량에 맞춰 최적의 CTranslate2 정밀도를 선택한다."""
    # 4GB~6GB 노트북 GPU(예: RTX 3050/4050/4060 Laptop)에서 메모리 여유를 확보하기 위해
    # 5GB 미만은 int8_float16, 그 이상은 float16을 사용한다.
    if 0 < vram_gb < 5.0:
        return "int8_float16"
    return "float16"


def resolve_stt_compute(
    requested: str,
    engine: str = "faster-whisper",
    hw: HardwareInfo | None = None,
) -> ComputeSelection:
    """음성 인식 연산 장치를 결정한다 (명세서 13장 + 노트북 GPU 지원).

    - requested == "cuda": CUDA 불가 시 ComputeUnavailableError 발생
    - requested == "directml": DirectML 불가 시 ComputeUnavailableError 발생
    - requested == "auto": 사용 가능한 GPU 자동 선택, 불가 시 CPU 폴백 및 사유 기록
    - requested == "cpu": CPU int8
    """
    hw = hw or detect_hardware()
    req = (requested or "auto").lower()

    if req == "cpu":
        return ComputeSelection(
            requested=req,
            engine=engine,
            device="cpu",
            provider="cpu",
            compute_type="int8",
        )

    if engine == "faster-whisper":
        cuda_ok = hw.ct2_cuda_count > 0
        if req == "cuda":
            if not cuda_ok:
                raise ComputeUnavailableError(
                    "NVIDIA CUDA를 선택했지만 CTranslate2 CUDA GPU를 사용할 수 없습니다. "
                    "NVIDIA 드라이버 및 CUDA 런타임을 확인하거나 '자동' 또는 'CPU'를 선택하세요."
                )
            return ComputeSelection(
                requested=req,
                engine=engine,
                device="cuda",
                provider="cuda",
                compute_type=_laptop_whisper_compute_type(hw.cuda_vram_gb),
                gpu_name=hw.cuda_device_name,
            )
        if req == "directml":
            raise ComputeUnavailableError(
                "faster-whisper(CTranslate2)는 DirectML을 직접 지원하지 않습니다. "
                "노트북 비-NVIDIA GPU에서는 실시간 모델(SenseVoice/Parakeet)이나 '자동' 모드를 사용하세요."
            )
        # auto
        if cuda_ok:
            return ComputeSelection(
                requested=req,
                engine=engine,
                device="cuda",
                provider="cuda",
                compute_type=_laptop_whisper_compute_type(hw.cuda_vram_gb),
                gpu_name=hw.cuda_device_name,
            )
        return ComputeSelection(
            requested=req,
            engine=engine,
            device="cpu",
            provider="cpu",
            compute_type="int8",
            fallback_reason="CTranslate2 CUDA GPU를 감지하지 못해 CPU(int8)로 전환했습니다.",
        )

    # ONNX / sherpa-onnx 엔진 (SenseVoice, Parakeet TDT v3, Zipformer)
    if req == "cuda":
        if not (hw.cuda_available and hw.ort_cuda_available):
            # sherpa-onnx 기본 wheel이 CPU 전용이거나 CUDAExecutionProvider가 없는 경우
            if hw.cuda_available and not hw.ort_cuda_available:
                raise ComputeUnavailableError(
                    "NVIDIA GPU는 감지되었으나 ONNX Runtime CUDA 프로바이더가 설치되어 있지 않습니다. "
                    "GPU 지원 ONNX 빌드를 설치하거나 '자동' 모드를 선택하세요."
                )
            raise ComputeUnavailableError(
                "NVIDIA CUDA GPU를 감지하지 못했습니다. '자동' 또는 'CPU'를 선택하세요."
            )
        return ComputeSelection(
            requested=req,
            engine=engine,
            device="cuda",
            provider="cuda",
            compute_type="int8",
            gpu_name=hw.cuda_device_name,
        )

    if req == "directml":
        if not hw.directml_available:
            raise ComputeUnavailableError(
                "DirectML(DmlExecutionProvider)을 사용할 수 없습니다. "
                "`onnxruntime-directml` 패키지가 필요합니다."
            )
        return ComputeSelection(
            requested=req,
            engine=engine,
            device="directml",
            provider="dml",
            compute_type="int8",
            gpu_name="DirectML GPU",
        )

    # auto for sherpa-onnx / onnx
    if hw.cuda_available and hw.ort_cuda_available:
        return ComputeSelection(
            requested=req,
            engine=engine,
            device="cuda",
            provider="cuda",
            compute_type="int8",
            gpu_name=hw.cuda_device_name,
        )
    if hw.directml_available:
        return ComputeSelection(
            requested=req,
            engine=engine,
            device="directml",
            provider="dml",
            compute_type="int8",
            gpu_name="DirectML GPU",
        )
    reason = (
        "현재 ONNX 런타임은 CPU 전용 빌드이므로 CPU(int8)로 실행합니다."
        if hw.cuda_available
        else "사용 가능한 GPU ONNX 프로바이더가 없어 CPU(int8)로 전환했습니다."
    )
    return ComputeSelection(
        requested=req,
        engine=engine,
        device="cpu",
        provider="cpu",
        compute_type="int8",
        fallback_reason=reason,
    )


def resolve_diarization_compute(
    requested: str,
    hw: HardwareInfo | None = None,
) -> ComputeSelection:
    """화자 구분 연산 장치를 결정한다."""
    hw = hw or detect_hardware()
    req = (requested or "auto").lower()

    if req == "cpu":
        return ComputeSelection(
            requested=req,
            engine="diarization",
            device="cpu",
            provider="cpu",
            compute_type="float32",
        )

    if req == "cuda":
        if not hw.cuda_available:
            raise ComputeUnavailableError(
                "화자 구분 연산으로 NVIDIA CUDA를 선택했지만 사용 가능한 CUDA GPU가 없습니다."
            )
        return ComputeSelection(
            requested=req,
            engine="diarization",
            device="cuda",
            provider="cuda",
            compute_type="float16",
            gpu_name=hw.cuda_device_name,
        )

    if req == "directml":
        if not hw.directml_available:
            raise ComputeUnavailableError(
                "화자 구분 연산으로 DirectML을 선택했지만 DmlExecutionProvider를 사용할 수 없습니다."
            )
        return ComputeSelection(
            requested=req,
            engine="diarization",
            device="directml",
            provider="dml",
            compute_type="float32",
            gpu_name="DirectML GPU",
        )

    # auto
    if hw.cuda_available:
        return ComputeSelection(
            requested=req,
            engine="diarization",
            device="cuda",
            provider="cuda",
            compute_type="float16",
            gpu_name=hw.cuda_device_name,
        )
    if hw.directml_available:
        return ComputeSelection(
            requested=req,
            engine="diarization",
            device="directml",
            provider="dml",
            compute_type="float32",
            gpu_name="DirectML GPU",
        )
    return ComputeSelection(
        requested=req,
        engine="diarization",
        device="cpu",
        provider="cpu",
        compute_type="float32",
        fallback_reason="사용 가능한 GPU가 없어 화자 구분을 CPU로 실행합니다.",
    )


def resolve_translation_compute(hw: HardwareInfo | None = None) -> ComputeSelection:
    """번역 연산 장치를 결정한다 (명세서 8장·13장: 기본 CPU int8, 독립 동작)."""
    return ComputeSelection(
        requested="cpu",
        engine="ctranslate2-translation",
        device="cpu",
        provider="cpu",
        compute_type="int8",
    )
