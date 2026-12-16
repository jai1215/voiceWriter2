using System.IO;
using System.Text.RegularExpressions;
using SherpaOnnx;
using Whisper.net;

namespace VoiceWriterNative.Core;

public interface ILiveSttEngine : IDisposable
{
    string ModelKey { get; }
    bool IsStreaming { get; }
    string ComputeInfo { get; }
    string TranscribeWindow(float[] audio16k, string language);
    object? CreateStream() => null;
    (string Text, bool Endpoint) FeedStream(object stream, float[] audio16k, bool final) => ("", false);
}

public static class SttEngineFactory
{
    private static readonly Regex SenseVoiceTagRe = new(@"<\|[^|]+\|>", RegexOptions.Compiled);

    public static string CleanSenseVoice(string raw) =>
        string.Join(' ', SenseVoiceTagRe.Replace(raw ?? "", "").Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).Trim();

    public static ILiveSttEngine CreateLiveEngine(ModelManager models, string modelKey, string language, string computeReq)
    {
        if (!models.IsModelReady(modelKey))
            throw new FileNotFoundException($"'{modelKey}' 모델이 설치되어 있지 않습니다. 상단 [모델 관리]에서 먼저 설치하세요.");

        return modelKey switch
        {
            "moonshine-v2-medium" => new SherpaMoonshineEngine(models.GetModelDir(modelKey)),
            "sensevoice" => new SherpaSenseVoiceEngine(models.GetModelDir(modelKey), language),
            "parakeet-tdt-v3" => new SherpaParakeetEngine(models.GetModelDir(modelKey)),
            "zipformer-ko" => new SherpaZipformerEngine(models.GetModelDir(modelKey)),
            _ when modelKey.StartsWith("ggml-", StringComparison.OrdinalIgnoreCase) =>
                new WhisperNetLiveEngine(models.GetModelDir(modelKey), modelKey, computeReq),
            _ => throw new NotSupportedException($"지원하지 않는 실시간 모델입니다: {modelKey}")
        };
    }

    public static async Task<(List<TranscriptSegment> Segments, string ComputeInfo)> TranscribeFullTrackAsync(
        ModelManager models,
        float[] audio16k,
        string source,
        string finalModelKey,
        string language,
        string computeReq,
        Action<double>? onProgress = null,
        CancellationToken ct = default)
    {
        if (!models.IsModelReady(finalModelKey))
            throw new FileNotFoundException($"최종 변환 모델 '{finalModelKey}'이(가) 설치되어 있지 않습니다. [모델 관리]에서 먼저 설치하세요.");

        if (finalModelKey == "parakeet-tdt-v3")
        {
            using var engine = new SherpaParakeetEngine(models.GetModelDir(finalModelKey));
            var segs = new List<TranscriptSegment>();
            int chunkSamples = 20 * 16000;
            for (int off = 0; off < audio16k.Length; off += chunkSamples)
            {
                ct.ThrowIfCancellationRequested();
                int len = Math.Min(chunkSamples, audio16k.Length - off);
                var slice = new float[len];
                Array.Copy(audio16k, off, slice, 0, len);
                var text = engine.TranscribeWindow(slice, language);
                if (!string.IsNullOrWhiteSpace(text))
                {
                    segs.Add(new TranscriptSegment
                    {
                        Start = Math.Round(off / 16000.0, 3),
                        End = Math.Round((off + len) / 16000.0, 3),
                        Source = source,
                        Text = text
                    });
                }
                onProgress?.Invoke(Math.Min(1.0, (double)(off + len) / Math.Max(1, audio16k.Length)));
            }
            return (segs, engine.ComputeInfo);
        }

        // Whisper.net (whisper.cpp + Vulkan 노트북 GPU / CPU 자동 가속)
        var modelDir = models.GetModelDir(finalModelKey);
        var binPath = Directory.EnumerateFiles(modelDir, "*.bin").FirstOrDefault()
            ?? throw new FileNotFoundException($"GGML 모델 파일을 찾을 수 없습니다: {modelDir}");

        bool useGpu = !string.Equals(computeReq, "cpu", StringComparison.OrdinalIgnoreCase);
        var options = new WhisperFactoryOptions { UseGpu = useGpu };
        using var factory = WhisperFactory.FromPath(binPath, options);
        var builder = factory.CreateBuilder();
        if (!string.IsNullOrEmpty(language) && language != "auto")
            builder = builder.WithLanguage(language);
        else
            builder = builder.WithLanguageDetection();

        using var processor = builder.Build();
        var segments = new List<TranscriptSegment>();
        double totalSec = Math.Max(0.1, audio16k.Length / 16000.0);

        await foreach (var res in processor.ProcessAsync(audio16k, ct))
        {
            var txt = (res.Text ?? "").Trim();
            if (string.IsNullOrWhiteSpace(txt)) continue;
            segments.Add(new TranscriptSegment
            {
                Start = Math.Round(res.Start.TotalSeconds, 3),
                End = Math.Round(res.End.TotalSeconds, 3),
                Source = source,
                Text = txt
            });
            onProgress?.Invoke(Math.Min(1.0, res.End.TotalSeconds / totalSec));
        }
        return (segments, useGpu ? "whisper.cpp (Vulkan GPU/Auto)" : "whisper.cpp (CPU)");
    }
}

internal sealed class SherpaMoonshineEngine : ILiveSttEngine
{
    private readonly OfflineRecognizer _recognizer;
    public string ModelKey => "moonshine-v2-medium";
    public bool IsStreaming => false;
    public string ComputeInfo => "sherpa-onnx (Moonshine CPU int8)";

    public SherpaMoonshineEngine(string modelDir)
    {
        // 이전 버전에서 .ort 확장자로 저장된 ONNX 파일이 있으면 자동 마이그레이션
        var legacyOrt = Path.Combine(modelDir, "encoder_model.ort");
        var encOnnx = Path.Combine(modelDir, "encode.int8.onnx");
        if (!File.Exists(encOnnx) && File.Exists(legacyOrt))
            File.Move(legacyOrt, encOnnx, overwrite: true);

        var cfg = new OfflineRecognizerConfig();
        cfg.FeatConfig.SampleRate = 16000;
        cfg.FeatConfig.FeatureDim = 80;
        cfg.DecodingMethod = "greedy_search";
        cfg.ModelConfig.Moonshine.Preprocessor = Path.Combine(modelDir, "preprocess.onnx");
        cfg.ModelConfig.Moonshine.Encoder = encOnnx;
        cfg.ModelConfig.Moonshine.UncachedDecoder = Path.Combine(modelDir, "uncached_decode.int8.onnx");
        cfg.ModelConfig.Moonshine.CachedDecoder = Path.Combine(modelDir, "cached_decode.int8.onnx");
        cfg.ModelConfig.Tokens = Path.Combine(modelDir, "tokens.txt");
        cfg.ModelConfig.NumThreads = 4;
        cfg.ModelConfig.Provider = "cpu";
        _recognizer = new OfflineRecognizer(cfg);
    }

    public string TranscribeWindow(float[] audio16k, string language)
    {
        if (audio16k.Length < 1600) return "";
        using var stream = _recognizer.CreateStream();
        if (stream is null) return "";
        stream.AcceptWaveform(16000, audio16k);
        _recognizer.Decode(stream);
        var raw = stream.Result?.Text ?? "";
        return string.Join(' ', raw.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).Trim();
    }

    public void Dispose() => _recognizer.Dispose();
}

internal sealed class SherpaSenseVoiceEngine : ILiveSttEngine
{
    private readonly OfflineRecognizer _recognizer;
    public string ModelKey => "sensevoice";
    public bool IsStreaming => false;
    public string ComputeInfo => "sherpa-onnx (SenseVoice CPU int8)";

    public SherpaSenseVoiceEngine(string modelDir, string language)
    {
        var cfg = new OfflineRecognizerConfig();
        cfg.FeatConfig.SampleRate = 16000;
        cfg.FeatConfig.FeatureDim = 80;
        cfg.DecodingMethod = "greedy_search";
        cfg.ModelConfig.SenseVoice.Model = Path.Combine(modelDir, "model.int8.onnx");
        cfg.ModelConfig.SenseVoice.Language = language is "ko" or "en" or "zh" or "ja" ? language : "";
        cfg.ModelConfig.SenseVoice.UseInverseTextNormalization = 1;
        cfg.ModelConfig.Tokens = Path.Combine(modelDir, "tokens.txt");
        cfg.ModelConfig.NumThreads = 4;
        cfg.ModelConfig.Provider = "cpu";
        _recognizer = new OfflineRecognizer(cfg);
    }

    public string TranscribeWindow(float[] audio16k, string language)
    {
        if (audio16k.Length < 1600) return "";
        using var stream = _recognizer.CreateStream();
        if (stream is null) return "";
        stream.AcceptWaveform(16000, audio16k);
        _recognizer.Decode(stream);
        return SttEngineFactory.CleanSenseVoice(stream.Result?.Text ?? "");
    }

    public void Dispose() => _recognizer.Dispose();
}

internal sealed class SherpaParakeetEngine : ILiveSttEngine
{
    private readonly OfflineRecognizer _recognizer;
    public string ModelKey => "parakeet-tdt-v3";
    public bool IsStreaming => false;
    public string ComputeInfo => "sherpa-onnx (Parakeet TDT v3 CPU int8)";

    public SherpaParakeetEngine(string modelDir)
    {
        var cfg = new OfflineRecognizerConfig();
        cfg.FeatConfig.SampleRate = 16000;
        cfg.FeatConfig.FeatureDim = 80;
        cfg.DecodingMethod = "greedy_search";
        cfg.ModelConfig.Transducer.Encoder = Path.Combine(modelDir, "encoder.int8.onnx");
        cfg.ModelConfig.Transducer.Decoder = Path.Combine(modelDir, "decoder.int8.onnx");
        cfg.ModelConfig.Transducer.Joiner = Path.Combine(modelDir, "joiner.int8.onnx");
        cfg.ModelConfig.ModelType = "nemo_transducer";
        cfg.ModelConfig.Tokens = Path.Combine(modelDir, "tokens.txt");
        cfg.ModelConfig.NumThreads = 4;
        cfg.ModelConfig.Provider = "cpu";
        _recognizer = new OfflineRecognizer(cfg);
    }

    public string TranscribeWindow(float[] audio16k, string language)
    {
        if (audio16k.Length < 1600) return "";
        using var stream = _recognizer.CreateStream();
        if (stream is null) return "";
        stream.AcceptWaveform(16000, audio16k);
        _recognizer.Decode(stream);
        var raw = stream.Result?.Text ?? "";
        return string.Join(' ', raw.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).Trim();
    }

    public void Dispose() => _recognizer.Dispose();
}

internal sealed class SherpaZipformerEngine : ILiveSttEngine
{
    private readonly OnlineRecognizer _recognizer;
    public string ModelKey => "zipformer-ko";
    public bool IsStreaming => true;
    public string ComputeInfo => "sherpa-onnx (Zipformer Korean 0.5s)";

    public SherpaZipformerEngine(string modelDir)
    {
        var cfg = new OnlineRecognizerConfig();
        cfg.ModelConfig.Transducer.Encoder = Path.Combine(modelDir, "encoder-epoch-99-avg-1.int8.onnx");
        cfg.ModelConfig.Transducer.Decoder = Path.Combine(modelDir, "decoder-epoch-99-avg-1.onnx");
        cfg.ModelConfig.Transducer.Joiner = Path.Combine(modelDir, "joiner-epoch-99-avg-1.int8.onnx");
        cfg.ModelConfig.Tokens = Path.Combine(modelDir, "tokens.txt");
        cfg.ModelConfig.NumThreads = 4;
        cfg.ModelConfig.Provider = "cpu";
        cfg.EnableEndpoint = 1;
        cfg.Rule1MinTrailingSilence = 2.4f;
        cfg.Rule2MinTrailingSilence = 1.2f;
        cfg.Rule3MinUtteranceLength = 20.0f;
        _recognizer = new OnlineRecognizer(cfg);
    }

    public object CreateStream() => _recognizer.CreateStream();

    public (string Text, bool Endpoint) FeedStream(object streamObj, float[] audio16k, bool final)
    {
        var stream = (OnlineStream)streamObj;
        if (audio16k.Length > 0) stream.AcceptWaveform(16000, audio16k);
        if (final)
        {
            stream.AcceptWaveform(16000, new float[8000]);
            stream.InputFinished();
        }
        while (_recognizer.IsReady(stream)) _recognizer.Decode(stream);
        var text = _recognizer.GetResult(stream).Text ?? "";
        bool endpoint = final || _recognizer.IsEndpoint(stream);
        if (endpoint && !final) _recognizer.Reset(stream);
        return (string.Join(' ', text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).Trim(), endpoint);
    }

    public string TranscribeWindow(float[] audio16k, string language)
    {
        using var st = _recognizer.CreateStream();
        return FeedStream(st, audio16k, final: true).Text;
    }

    public void Dispose() => _recognizer.Dispose();
}

internal sealed class WhisperNetLiveEngine : ILiveSttEngine
{
    private readonly WhisperFactory _factory;
    public string ModelKey { get; }
    public bool IsStreaming => false;
    public string ComputeInfo { get; }

    public WhisperNetLiveEngine(string modelDir, string key, string computeReq)
    {
        ModelKey = key;
        var binPath = Directory.EnumerateFiles(modelDir, "*.bin").FirstOrDefault()
            ?? throw new FileNotFoundException($"GGML 모델 파일이 없습니다: {modelDir}");
        bool useGpu = !string.Equals(computeReq, "cpu", StringComparison.OrdinalIgnoreCase);
        ComputeInfo = useGpu ? "whisper.cpp (Vulkan GPU/Auto)" : "whisper.cpp (CPU)";
        _factory = WhisperFactory.FromPath(binPath, new WhisperFactoryOptions { UseGpu = useGpu });
    }

    public string TranscribeWindow(float[] audio16k, string language)
    {
        if (audio16k.Length < 1600) return "";
        var builder = _factory.CreateBuilder();
        builder = (!string.IsNullOrEmpty(language) && language != "auto")
            ? builder.WithLanguage(language)
            : builder.WithLanguageDetection();
        using var proc = builder.Build();
        var parts = new List<string>();
        var task = Task.Run(async () =>
        {
            await foreach (var r in proc.ProcessAsync(audio16k))
            {
                if (!string.IsNullOrWhiteSpace(r.Text)) parts.Add(r.Text.Trim());
            }
        });
        task.Wait();
        return string.Join(' ', parts).Trim();
    }

    public void Dispose() => _factory.Dispose();
}
