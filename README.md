# VoiceWriter v2.0

Windows 10/11 (64비트) 환경에서 **마이크와 PC 재생 소리(WASAPI Loopback)**를 동시에 녹음하고, **최신 로컬 AI 모델**로 실시간 자막·최종 전체 변환·화자 구분·영어→한국어 번역을 수행하는 데스크톱 앱입니다.

> **참고**: Git 저장소에는 소스 코드와 실행 환경 설정만 포함되며, 대용량 AI 모델 파일(`data/models/`)과 녹음 파일(`data/recordings/`)은 포함되지 않습니다. 필요한 모델은 앱 상단의 **`모델 관리`** 창에서 직접 설치·삭제할 수 있습니다.

---

## 주요 기능

- **WASAPI 동시 녹음 & 일시정지**: 마이크 + PC 소리(Loopback) 동시 녹음, 무음 구간 패딩, 실시간 음량 미터, **`⏸ 일시정지` / `▶ 재개`**
- **최신 실시간 STT 모델 + 10초 오버랩 보정**:
  - **Moonshine Streaming Medium (245M · 기본)**, **SenseVoice Small**, **NVIDIA Parakeet TDT 0.6B v3**, **한국어 Zipformer**, **Whisper 계열**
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

Python 설치 없이 Windows에서 바로 실행할 수 있는 네이티브 `.exe` 버전입니다.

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

---

## 최초 실행 후 모델 설치

1. 앱을 실행한 뒤 상단의 **`모델 관리`** 버튼을 클릭합니다.
2. 필요한 모델(예: `Moonshine Streaming Medium (245M)`, `SenseVoice`, `Whisper small`, `QuickMT En→Ko`)의 **`설치`** 버튼을 눌러 다운로드합니다.
3. 사용하지 않는 모델은 같은 창에서 **`삭제`** 버튼으로 언제든 정리할 수 있습니다.
