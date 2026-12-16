"""Run from the repository root with python -m tools.benchmark_live (Windows)."""

import argparse
import base64
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from voicewriter.fast_stt import create_live_stt_engine, load_audio_16k
from voicewriter.models import is_model_ready
from voicewriter.runtime import get_app_paths
from voicewriter.translation import QuickMTTranslator


SAMPLES = {
    "en": [
        "Good morning everyone. Today we will review the project schedule and discuss the results of the last experiment.",
        "Please send the updated report to the engineering team before the meeting on Friday afternoon.",
        "Can you hear me clearly? I will share my screen and explain how the new translation system works.",
        "The train leaves at nine thirty tomorrow morning. We should arrive at the station early.",
    ],
    "ko": [
        "안녕하세요. 오늘 회의에서는 다음 주 일정과 지난 실험 결과를 함께 검토하겠습니다.",
        "금요일 오후 회의가 시작되기 전에 개발팀에 수정된 보고서를 보내 주세요.",
        "제 목소리가 잘 들리시나요? 화면을 공유하고 새로운 번역 기능을 설명하겠습니다.",
        "내일 아침 아홉 시 반에 기차가 출발하니까 역에 조금 일찍 도착해야 합니다.",
    ],
}


def synthesize(lang, folder):
    voice = {"ko": "Microsoft Heami Desktop", "en": "Microsoft Zira Desktop"}[lang]
    script = f"""
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'
    Add-Type -AssemblyName System.Speech
    $s = [System.Speech.Synthesis.SpeechSynthesizer]::new()
    $s.SelectVoice('{voice}')
    """
    for i, sentence in enumerate(SAMPLES[lang]):
        script += f"""
        $s.SetOutputToWaveFile((Join-Path $PWD '{i}.wav'))
        $s.Speak('{sentence.replace("'", "''")}')
        $s.SetOutputToNull()
        """
    encoded = base64.b64encode((script + "$s.Dispose()").encode("utf-16le")).decode()
    subprocess.run(["powershell.exe", "-NoProfile", "-EncodedCommand", encoded], cwd=folder, check=True)
    windows = []
    for i in range(len(SAMPLES[lang])):
        wav, duration = load_audio_16k(folder / f"{i}.wav")
        if not 0 < duration <= 10:
            raise ValueError(f"{lang}/{i}: {duration:.2f}s")
        windows.append(np.pad(wav, (0, 160000 - wav.size)))
    return windows


def units(text, lang):
    text = re.sub(r"[^\w\s]", "", text.lower())
    return text.split() if lang == "en" else "".join(text.split())


def distance(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        prev, row = row, [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (a != b)))
    return row[-1]


def measure(fn, samples, repeat):
    fn(samples[0])
    times = []
    for _ in range(repeat):
        outputs = []
        for sample in samples:
            start = time.perf_counter()
            outputs.append(fn(sample))
            times.append(1000 * (time.perf_counter() - start))
    return outputs, round(statistics.median(times))


def measure_stream(engine, windows, repeat):
    times = []
    for run in range(repeat + 1):
        outputs = []
        for window in windows:
            stream = engine.create_stream()
            parts = []
            for i, chunk in enumerate(np.split(window, 20)):
                start = time.perf_counter()
                text, endpoint = engine.feed_stream(stream, chunk, final=i == 19)
                if run and i != 19:
                    times.append(1000 * (time.perf_counter() - start))
                if endpoint and text:
                    parts.append(text)
            outputs.append(" ".join(parts))
    return outputs, round(statistics.median(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--languages", nargs="+", choices=SAMPLES, default=list(SAMPLES))
    parser.add_argument("--models", nargs="+", default=[
        "sensevoice", "moonshine-streaming-medium", "zipformer-ko", "whisper-tiny", "whisper-base", "whisper-small",
    ])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    paths = get_app_paths()
    for lang in args.languages:
        with tempfile.TemporaryDirectory() as tmp:
            windows = synthesize(lang, Path(tmp))
        for model in args.models:
            if not is_model_ready(paths, model):
                continue
            if model.startswith("moonshine") and lang != "en":
                continue
            if model == "zipformer-ko" and lang != "ko":
                continue
            if args.device == "cuda" and not model.startswith("whisper-"):
                continue
            engine = create_live_stt_engine(paths, model, compute_req=args.device, language=lang)
            try:
                if engine.is_streaming:
                    outputs, ms = measure_stream(engine, windows, args.repeat)
                else:
                    outputs, ms = measure(lambda w: engine.transcribe_window(w, lang).text, windows, args.repeat)
                refs = [units(s, lang) for s in SAMPLES[lang]]
                errors = sum(distance(r, units(o, lang)) for r, o in zip(refs, outputs))
                unit = "ms/0.5s" if engine.is_streaming else "ms/10s"
                metric = "WER" if lang == "en" else "CER"
                print(lang, model, args.device, ms, unit, metric, f"{errors}/{sum(map(len, refs))}", flush=True)
                if args.verbose:
                    print(*outputs, sep="\n")
            finally:
                engine.close()
                del engine
    if args.device == "cpu" and "en" in args.languages and is_model_ready(paths, "quickmt-en-ko"):
        translator = QuickMTTranslator(paths)
        outputs, ms = measure(translator.translate_one, SAMPLES["en"], args.repeat)
        print("QuickMT CPU", ms, "ms")
        if args.verbose:
            print(*outputs, sep="\n")


if __name__ == "__main__":
    main()
