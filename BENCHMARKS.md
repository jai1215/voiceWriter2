# VoiceWriter 실시간 자막 측정 기록

2026-12-16에 Windows 데스크톱(Ryzen 5 7500F 6코어, RAM 32GB, RTX 4060 Ti 8GB)에서 측정했다. 노트북의 지속 성능, 배터리 소모, 실제 마이크 잡음 환경은 측정하지 않았다. 사용자 녹음은 사용하지 않았다.

## Python에서 동일한 입력으로 비교

Windows Zira와 Heami로 각 언어 4개 문장을 합성했다. 16kHz 모노로 바꾼 뒤 끝에 무음을 붙여 10초로 맞췄다. 언어를 지정하고 모델을 한 번 예열한 뒤 4개 문장을 3회씩 실행한 처리 시간의 중앙값이다. 모델 로딩, 자막 갱신 대기, UI 표시, 번역은 제외했다. 아래 용량은 디스크 사용량이며 실행 중 메모리와 다르다.

| 모델 | 용량 | 영어 CPU | 한국어 CPU | 한국어 CUDA | 한국어 문자 오류 수(CPU / CUDA) |
|---|---:|---:|---:|---:|---:|
| SenseVoice Small int8 | 228 MiB | 263 ms | 257 ms | 미측정 | 2 / — |
| Moonshine Streaming Medium | 258 MiB | 511 ms | 미측정 | 미측정 | — |
| [Whisper tiny](https://huggingface.co/Systran/faster-whisper-tiny) | 75 MiB | 262 ms | 280 ms | 80 ms | 35 / 7 |
| Whisper base | 141 MiB | 494 ms | 508 ms | 108 ms | 9 / 9 |
| Whisper small | 464 MiB | 1,442 ms | 1,477 ms | 166 ms | 4 / 4 |

영어 CUDA 처리 시간은 Whisper tiny, base, small 순으로 78, 98, 161ms였다. 영어는 대소문자와 문장부호를 무시한 66단어에서 SenseVoice가 3개, 나머지가 각 2개 달랐다. 모든 모델이 ‘nine thirty’를 숫자로 표기하면서 오류가 2개씩 집계됐다. 한국어는 공백과 문장부호를 제외한 127자에 대해 삽입·삭제·대체 횟수를 계산했다. SenseVoice는 띄어쓰기 오류가 많았고, CPU Whisper tiny는 첫 문장의 뒷부분을 누락했다. 작은 표본이라 모델 간 일반적인 우열을 단정하기 어렵다.

**한국어 Zipformer**는 0.5초씩 새 소리를 넣고 상태를 유지한다. 합성 음성에서 한 조각당 중앙값 20ms, 문자 오류 13/127이었다. 매번 최대 10초를 다시 처리하는 위 모델들과 처리 단위가 다르다. 모델은 약 134MiB다.

**실제 한국어 음성**으로 [sherpa-onnx 한국어 Zipformer 공식 배포본](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html#sherpa-onnx-streaming-zipformer-korean-2024-06-16-korean)의 test_wavs 4개도 비교했다. 정답 76자에서 Whisper small은 CPU와 CUDA 모두 0개, CPU의 SenseVoice와 Whisper base는 각 5개, Whisper tiny는 8개, Zipformer는 11개가 달랐다. 음성별로 한 번씩 실행했으며 Zipformer는 각 파일에서 마지막으로 나온 비어 있지 않은 결과를 사용했다.

## 실시간 동작과 번역

- Python에서 20초 분량의 PC 소리(처음 약 7.2초 영어, 나머지 무음)와 무음 마이크를 50ms 단위로 입력했다. SenseVoice CPU, 갱신 2초로 종료 처리까지 비교했을 때 기존 22회 추론이 4회로 줄었다. 무음 마이크에서 나오던 영문 자막도 사라졌다. 발화가 이어지는 상황에서는 절감 폭이 작아진다.
- 네이티브 CPU에서 동일한 영어 한 문장을 10초로 맞춰 예열 후 3회 처리했다. [Moonshine Base](https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8)는 중앙값 140ms, Whisper tiny는 354ms였다. Python의 Moonshine Medium과 다른 모델이다.
- QuickMT CPU는 Python에서 영어 원문 4개를 각각 3회 번역한 중앙값이 56ms였다. 네이티브에서 한 문장으로 측정한 첫 요청은 약 4.4초, 이후 3회 중앙값은 42ms였다. 번역을 켜면 녹음 시작과 함께 설치된 QuickMT를 불러온다. 초기 로딩 시간 자체는 남는다.
- 네이티브의 30초 재생 공백 후 입력 테스트에서 Moonshine Base와 QuickMT의 영어 원문·한국어 번역, Zipformer와 Whisper tiny의 한국어 자막을 저장 후 다시 확인했다. Python도 Zipformer와 Whisper tiny + QuickMT로 종료 직전 입력을 확인했다.

## 노트북에서 다시 측정하기

Python 버전의 모델 관리에서 비교할 모델을 먼저 설치한다. 아래 도구는 Windows의 Microsoft Zira Desktop과 Microsoft Heami Desktop 음성으로 임시 WAV를 만들고, 설치된 모델만 측정한다. 한 가지 음성만 있으면 `--languages en` 또는 `--languages ko`를 붙인다. CUDA 옵션은 Whisper에만 적용된다. 공개 녹음 및 네이티브 수치는 별도로 측정했다.

```powershell
python -m tools.benchmark_live --verbose
python -m tools.benchmark_live --device cuda
python -m tools.benchmark_live --languages ko --models zipformer-ko sensevoice whisper-small
python -m pytest -q
```

테스트 환경은 Python 3.12.10, faster-whisper 1.1.1, CTranslate2 4.6.0, sherpa-onnx 2.0.3, moonshine-voice 0.1.6이다. 한 입력당 추론 시간에 갱신 대기 시간이 추가된다. 마이크와 PC 소리에 동시에 말소리가 있으면 두 입력을 순서대로 처리하므로 두 처리 시간의 합이 갱신 간격에 근접할 때는 갱신 간격을 늘리거나 더 작은 모델을 선택한다.
