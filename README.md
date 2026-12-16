# VoiceWriter v2.0

Windows 10/11 (64비트) 환경에서 **마이크와 PC 재생 소리(WASAPI Loopback)**를 동시에 녹음하고, **최신 로컬 AI 모델**로 실시간 자막·최종 전체 변환·화자 구분·영어→한국어 번역을 수행하는 데스크톱 앱입니다.

> **참고**: Git 저장소에는 소스 코드와 실행 환경 설정만 포함되며, 대용량 AI 모델 파일(`data/models/`)과 녹음 파일(`data/recordings/`)은 포함되지 않습니다. 필요한 모델은 앱 상단의 **`모델 관리`** 창에서 직접 설치·삭제할 수 있습니다.

## 노트북에서 시작하기

| 사용 환경 | 실시간 모델 | 시작 설정 |
|---|---|---|
| CPU로 영어 회의 번역 | 네이티브 Moonshine Base 또는 Python Whisper tiny | 영어, 1초, QuickMT 켜기 |
| CPU로 한국어 자막 | 한국어 Zipformer | 한국어, 0.5초 고정. 오타가 많으면 SenseVoice도 비교 |
| 한국어와 영어를 번갈아 사용 | SenseVoice 또는 Whisper | 자동 감지. 번역을 켜면 언어가 영어로 바뀌므로 확인 |
| CUDA 사용 가능한 Python 환경에서 한국어 정확도 우선 | Whisper small | 한국어, 1초. 긴 회의에서는 온도와 지연도 확인 |

사용하지 않는 입력을 끄면 추론량을 줄일 수 있습니다. 저전력 CPU에서는 실시간 자막에 작은 모델을 쓰고, 정확도가 필요한 녹음만 종료 후 Whisper small로 다시 변환하는 것을 권장합니다. [측정 결과와 재현 방법](BENCHMARKS.md)을 참고하세요.

---

## 자막 화면

기본 화면에서는 대화 목록과 장치 설정이 접혀 있습니다. 최신 자막은 **20px**, 이전 자막은 **16px**로 표시하며, 한국어 번역 아래에 원문을 **14px**로 표시합니다.

- **가− / 가+** 버튼으로 최신 자막 크기를 14~30px 범위에서 조절하면 이전 자막과 원문 크기도 함께 바뀝니다.
- **원문 함께 보기**를 끄면 번역된 문장만 한 줄씩 표시합니다. 번역을 기다리는 동안에는 원문이 보입니다.
- 스크롤을 올리면 읽던 위치를 유지합니다. **최신 자막**을 누르면 다시 맨 아래로 이동합니다.
- **대화 목록**에서 저장한 기록을 열 수 있습니다. 녹음 입력은 하단에서 마이크와 PC 소리를 함께 쓰거나 하나만 선택할 수 있습니다.

## 주요 기능

- **WASAPI 동시 녹음 & 일시정지**: 마이크 + PC 소리(Loopback) 동시 녹음, 무음 구간 패딩, 실시간 음량 미터, **`⏸ 일시정지` / `▶ 재개`**
- **최신 실시간 STT 모델 + 10초 오버랩 보정**:
  - 기본 모델은 Python의 Moonshine Streaming Medium과 네이티브의 Moonshine Base(영어 전용)로 다릅니다. 두 버전 모두 SenseVoice Small, NVIDIA Parakeet TDT 0.6B v3, 한국어 Zipformer, Whisper tiny 등을 지원합니다.
  - 10초 슬라이딩 오버랩 경계 보정 및 한 줄 내 **확정 정체 / 미확정 *italic* 체** 표시
- **동시 작업 & 기록 목록 인라인 변환**:
  - 종료 후 자동 변환 기본 꺼짐 → 왼쪽 기록 목록 각 항목의 **`변환하기`** 버튼으로 원하는 기록만 선택 변환
  - 여러 항목을 등록하면 FIFO 순서대로 하나씩 처리하며, 항목 내부에 **진행 바 + 예상 남은 시간(ETA)** 표시
- **노트북 GPU 가속 지원**:
  - Python 버전: NVIDIA CUDA (`float16`/`int8_float16` VRAM 자동 최적화) + DirectML 옵션
  - Windows 네이티브 버전: **Vulkan GPU** (NVIDIA / AMD / Intel 모든 노트북 GPU 자동 지원) + CPU 폴백
- **영어 → 한국어 번역 & 내보내기**:
  - 실시간 및 후처리 영→한 번역, 화자 구분/이름 변경, UTF-8 BOM TXT/SRT 및 JSON 내보내기(시간 제외 옵션 지원)
- **Antigravity Dark UI**: 다크 테마, 선명한 체크박스(`✓`), 화자 열 숨김 및 시작 시간 표시

---

## 실행 방법 (2가지 버전 제공)

이 저장소에는 목적에 따라 선택할 수 있는 **두 가지 독립 구현**이 들어 있습니다.

### 방법 1. Python 버전 (`voicewriter/`, `run_voicewriter.py`)

#### 요구 환경
- Windows 10/11 64비트
- Python 3.12+
- *(선택)* NVIDIA GPU 사용 시 최신 NVIDIA 드라이버 (CUDA 12.x 호환)
- *(선택)* AMD/Intel 노트북 GPU 가속 시 `pip install onnxruntime-directml`

#### 설치 및 실행
```powershell
pip install -r requirements.txt
python run_voicewriter.py
```

#### 테스트 실행
```powershell
pytest -v
```

---

### 방법 2. Windows 네이티브 앱 (`native_app/` — C# WPF .NET 8, 모델 제외 ~83 MB / ZIP ~27 MB)

앱과 받아쓰기는 Python 없이 실행할 수 있습니다. QuickMT 번역에는 PATH에서 실행되는 Python과 `python -m pip install ctranslate2 sentencepiece`가 필요합니다. Python 없이 번역할 때는 모델 관리에서 NLLB-200 ONNX를 설치해 선택하세요.

#### 요구 환경
- **실행 시**: Windows 10/11 64비트 + [.NET 8 Desktop Runtime (x64)](https://dotnet.microsoft.com/download/dotnet/8.0)
- **빌드 시**: [.NET 8 SDK (x64)](https://dotnet.microsoft.com/download/dotnet/8.0)

#### 빌드 및 실행
```powershell
# 실행
dotnet run --project native_app/VoiceWriterNative.csproj -c Release

# 포터블 폴더 및 ZIP 생성 (모델 미포함, ~83 MB / ZIP ~27 MB)
powershell -ExecutionPolicy Bypass -File native_app/publish_portable.ps1
```

기존 포터블 앱 또는 ZIP이 있으면 `native_app/publish/<빌드 시각>/` 아래에 새 폴더와 ZIP을 만듭니다. 기존 폴더의 모델과 녹음은 그대로 보존되며 새 실행 폴더에서는 별도의 `data/`를 사용합니다.

---

## 최초 실행 후 모델 설치

1. 앱을 실행한 뒤 상단의 **`모델 관리`** 버튼을 클릭합니다.
2. 필요한 모델(예: `Moonshine Streaming Medium (245M)`, `SenseVoice`, `Whisper small`, `QuickMT En→Ko`)의 **`설치`** 버튼을 눌러 다운로드합니다.
3. 사용하지 않는 모델은 같은 창에서 **`삭제`** 버튼으로 언제든 정리할 수 있습니다.
