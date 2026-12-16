using System.IO;
using System.Net.Http;

namespace VoiceWriterNative.Core;

public sealed class ModelStatusInfo
{
    public required ModelSpec Spec { get; init; }
    public bool Installed { get; init; }
    public long SizeBytes { get; init; }
    public string SizeText => FormatBytes(SizeBytes);
    public string LocalDir { get; init; } = "";

    public static string FormatBytes(long bytes)
    {
        if (bytes <= 0) return "-";
        double mb = bytes / (1024.0 * 1024.0);
        return mb >= 1024.0 ? $"{mb / 1024.0:F2} GB" : $"{mb:F1} MB";
    }
}

/// <summary>
/// 배포에 모델을 포함하지 않고 앱 내에서 직접 모델 다운로드(설치) · 삭제를 관리한다.
/// </summary>
public sealed class ModelManager
{
    private static readonly HttpClient Http = new()
    {
        Timeout = TimeSpan.FromMinutes(30)
    };

    public AppPaths Paths { get; }

    public static IReadOnlyList<ModelSpec> Catalog { get; } = new List<ModelSpec>
    {
        new(
            Key: "moonshine-v2-medium",
            Category: "실시간 STT",
            DisplayName: "Moonshine Base (영어 전용 · 기본)",
            SubDir: Path.Combine("sherpa", "moonshine-v2-medium"),
            Files: new[]
            {
                new ModelFileSpec("encode.int8.onnx", "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/main/encode.int8.onnx"),
                new ModelFileSpec("preprocess.onnx", "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/main/preprocess.onnx"),
                new ModelFileSpec("uncached_decode.int8.onnx", "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/main/uncached_decode.int8.onnx"),
                new ModelFileSpec("cached_decode.int8.onnx", "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/main/cached_decode.int8.onnx"),
                new ModelFileSpec("tokens.txt", "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/main/tokens.txt")
            },
            ApproxSizeText: "~274 MiB"
        ),
        new(
            Key: "sensevoice",
            Category: "실시간 STT",
            DisplayName: "SenseVoice Small (한/영/중/일 · 초고속)",
            SubDir: Path.Combine("sherpa", "sensevoice"),
            Files: new[]
            {
                new ModelFileSpec("model.int8.onnx", "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx"),
                new ModelFileSpec("tokens.txt", "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt")
            },
            ApproxSizeText: "~228 MB"
        ),
        new(
            Key: "parakeet-tdt-v3",
            Category: "실시간/최종 STT",
            DisplayName: "NVIDIA Parakeet TDT 0.6B v3 (최신 ONNX int8)",
            SubDir: Path.Combine("sherpa", "parakeet-tdt-v3"),
            Files: new[]
            {
                new ModelFileSpec("encoder.int8.onnx", "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/encoder.int8.onnx"),
                new ModelFileSpec("decoder.int8.onnx", "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/decoder.int8.onnx"),
                new ModelFileSpec("joiner.int8.onnx", "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/joiner.int8.onnx"),
                new ModelFileSpec("tokens.txt", "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/tokens.txt")
            },
            ApproxSizeText: "~640 MB"
        ),
        new(
            Key: "zipformer-ko",
            Category: "실시간 STT",
            DisplayName: "한국어 Zipformer (0.5초 스트리밍)",
            SubDir: Path.Combine("sherpa", "zipformer-ko"),
            Files: new[]
            {
                new ModelFileSpec("encoder-epoch-99-avg-1.int8.onnx", "https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16/resolve/main/encoder-epoch-99-avg-1.int8.onnx"),
                new ModelFileSpec("decoder-epoch-99-avg-1.onnx", "https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16/resolve/main/decoder-epoch-99-avg-1.onnx"),
                new ModelFileSpec("joiner-epoch-99-avg-1.int8.onnx", "https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16/resolve/main/joiner-epoch-99-avg-1.int8.onnx"),
                new ModelFileSpec("tokens.txt", "https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16/resolve/main/tokens.txt")
            },
            ApproxSizeText: "~135 MiB"
        ),
        new(
            Key: "ggml-tiny",
            Category: "실시간 Whisper",
            DisplayName: "Whisper tiny (다국어 · 경량)",
            SubDir: Path.Combine("whisper", "ggml-tiny"),
            Files: new[] { new ModelFileSpec("ggml-tiny.bin", "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin") },
            ApproxSizeText: "~74 MiB"
        ),
        new(
            Key: "ggml-base",
            Category: "최종/실시간 Whisper",
            DisplayName: "Whisper base (GGML · GPU Vulkan 가속)",
            SubDir: Path.Combine("whisper", "ggml-base"),
            Files: new[] { new ModelFileSpec("ggml-base.bin", "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin") },
            ApproxSizeText: "~148 MB"
        ),
        new(
            Key: "ggml-small",
            Category: "최종 Whisper",
            DisplayName: "Whisper small (GGML · 기본 최종, GPU Vulkan)",
            SubDir: Path.Combine("whisper", "ggml-small"),
            Files: new[] { new ModelFileSpec("ggml-small.bin", "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin") },
            ApproxSizeText: "~488 MB"
        ),
        new(
            Key: "ggml-medium",
            Category: "최종 Whisper",
            DisplayName: "Whisper medium (GGML · GPU Vulkan)",
            SubDir: Path.Combine("whisper", "ggml-medium"),
            Files: new[] { new ModelFileSpec("ggml-medium.bin", "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin") },
            ApproxSizeText: "~1.5 GB"
        ),
        new(
            Key: "ggml-large-v3-turbo",
            Category: "최종/실시간 Whisper",
            DisplayName: "Whisper large-v3-turbo (GGML · 고속 고성능)",
            SubDir: Path.Combine("whisper", "ggml-large-v3-turbo"),
            Files: new[] { new ModelFileSpec("ggml-large-v3-turbo-q5_0.bin", "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin") },
            ApproxSizeText: "~574 MB"
        ),
        new(
            Key: "ggml-large-v3",
            Category: "최종 Whisper",
            DisplayName: "Whisper large-v3 (GGML · 최고 정확도)",
            SubDir: Path.Combine("whisper", "ggml-large-v3"),
            Files: new[] { new ModelFileSpec("ggml-large-v3-q5_0.bin", "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-q5_0.bin") },
            ApproxSizeText: "~1.08 GB"
        ),
        new(
            Key: "quickmt-en-ko",
            Category: "번역 (영→한 · 오프라인)",
            DisplayName: "QuickMT En→Ko (경량 · 고속 추천)",
            SubDir: Path.Combine("translation", "quickmt-en-ko"),
            Files: new[]
            {
                new ModelFileSpec("model.bin", "https://huggingface.co/quickmt/quickmt-en-ko/resolve/main/model.bin"),
                new ModelFileSpec("config.json", "https://huggingface.co/quickmt/quickmt-en-ko/resolve/main/config.json"),
                new ModelFileSpec("source_vocabulary.json", "https://huggingface.co/quickmt/quickmt-en-ko/resolve/main/source_vocabulary.json"),
                new ModelFileSpec("target_vocabulary.json", "https://huggingface.co/quickmt/quickmt-en-ko/resolve/main/target_vocabulary.json"),
                new ModelFileSpec("src.spm.model", "https://huggingface.co/quickmt/quickmt-en-ko/resolve/main/src.spm.model"),
                new ModelFileSpec("tgt.spm.model", "https://huggingface.co/quickmt/quickmt-en-ko/resolve/main/tgt.spm.model")
            },
            ApproxSizeText: "~346 MB"
        ),
        new(
            Key: "nllb-200-en-ko",
            Category: "번역 (영→한 · 오프라인)",
            DisplayName: "NLLB-200 600M En→Ko (오프라인 ONNX int8)",
            SubDir: Path.Combine("translation", "nllb-200-en-ko"),
            Files: new[]
            {
                new ModelFileSpec("encoder_model_quantized.onnx", "https://huggingface.co/Xenova/nllb-200-distilled-600M/resolve/main/onnx/encoder_model_quantized.onnx"),
                new ModelFileSpec("decoder_model_quantized.onnx", "https://huggingface.co/Xenova/nllb-200-distilled-600M/resolve/main/onnx/decoder_model_quantized.onnx"),
                new ModelFileSpec("tokenizer.json", "https://huggingface.co/Xenova/nllb-200-distilled-600M/resolve/main/tokenizer.json")
            },
            ApproxSizeText: "~865 MB"
        )
    };

    public static IReadOnlyList<string> RecommendedModelKeys { get; } = new[]
    {
        "moonshine-v2-medium",
        "ggml-small",
        "quickmt-en-ko"
    };

    public ModelManager(AppPaths paths)
    {
        Paths = paths;
        Paths.EnsureDirectories();
    }

    public static ModelSpec? FindSpec(string key) => Catalog.FirstOrDefault(m => m.Key == key);

    public string GetModelDir(ModelSpec spec) => Path.Combine(Paths.ModelsDir, spec.SubDir);

    public string GetModelDir(string key)
    {
        var spec = FindSpec(key) ?? throw new ArgumentException($"알 수 없는 모델: {key}");
        return GetModelDir(spec);
    }

    public bool IsModelReady(string key)
    {
        var spec = FindSpec(key);
        if (spec is null) return false;
        var dir = GetModelDir(spec);
        return spec.Files.All(f => File.Exists(Path.Combine(dir, f.FileName)));
    }

    public List<ModelStatusInfo> ListAllStatuses()
    {
        var list = new List<ModelStatusInfo>();
        foreach (var spec in Catalog)
        {
            var dir = GetModelDir(spec);
            bool ready = spec.Files.All(f => File.Exists(Path.Combine(dir, f.FileName)));
            long size = ready ? GetDirectorySize(dir) : 0;
            list.Add(new ModelStatusInfo
            {
                Spec = spec,
                Installed = ready,
                SizeBytes = size,
                LocalDir = dir
            });
        }
        return list;
    }

    public async Task InstallModelAsync(
        string key,
        Action<string, int>? onProgress = null,
        CancellationToken ct = default)
    {
        var spec = FindSpec(key) ?? throw new ArgumentException($"알 수 없는 모델: {key}");
        var dir = GetModelDir(spec);
        Directory.CreateDirectory(dir);

        int totalFiles = spec.Files.Count;
        for (int i = 0; i < totalFiles; i++)
        {
            ct.ThrowIfCancellationRequested();
            var f = spec.Files[i];
            var dest = Path.Combine(dir, f.FileName);
            if (File.Exists(dest) && new FileInfo(dest).Length > 0) continue;

            var tmp = dest + ".download";
            onProgress?.Invoke($"{spec.DisplayName}: {f.FileName} 다운로드 중...", (int)((i * 100.0) / totalFiles));

            using var resp = await Http.GetAsync(f.Url, HttpCompletionOption.ResponseHeadersRead, ct);
            resp.EnsureSuccessStatusCode();
            long? contentLen = resp.Content.Headers.ContentLength;

            await using (var srcStream = await resp.Content.ReadAsStreamAsync(ct))
            await using (var dstStream = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None, 81920, useAsync: true))
            {
                var buffer = new byte[81920];
                long downloaded = 0;
                int read;
                long lastReportTick = 0;
                while ((read = await srcStream.ReadAsync(buffer, ct)) > 0)
                {
                    await dstStream.WriteAsync(buffer.AsMemory(0, read), ct);
                    downloaded += read;
                    if (contentLen.HasValue && contentLen.Value > 0 && Environment.TickCount64 - lastReportTick > 250)
                    {
                        lastReportTick = Environment.TickCount64;
                        double fileFrac = (double)downloaded / contentLen.Value;
                        int pct = Math.Clamp((int)(((i + fileFrac) / totalFiles) * 100.0), 0, 99);
                        onProgress?.Invoke($"{spec.DisplayName}: {f.FileName} ({pct}%)", pct);
                    }
                }
            }
            File.Move(tmp, dest, overwrite: true);
        }
        onProgress?.Invoke($"{spec.DisplayName} 설치 완료", 100);
    }

    public bool DeleteModel(string key)
    {
        var spec = FindSpec(key) ?? throw new ArgumentException($"알 수 없는 모델: {key}");
        var dir = Path.GetFullPath(GetModelDir(spec));
        var root = Path.GetFullPath(Paths.ModelsDir);
        if (!dir.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException("안전하지 않은 모델 경로입니다.");
        if (!Directory.Exists(dir)) return false;
        Directory.Delete(dir, recursive: true);
        return true;
    }

    private static long GetDirectorySize(string dir)
    {
        if (!Directory.Exists(dir)) return 0;
        long sum = 0;
        foreach (var f in Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories))
        {
            try { sum += new FileInfo(f).Length; } catch { }
        }
        return sum;
    }
}
