using System.IO;
using System.Text.Json.Serialization;

namespace VoiceWriterNative.Core;

public sealed class AppPaths
{
    public string RootDir { get; }
    public string DataDir => Path.Combine(RootDir, "data");
    public string RecordingsDir => Path.Combine(DataDir, "recordings");
    public string ModelsDir => Path.Combine(DataDir, "models");
    public string JobsDir => Path.Combine(DataDir, "jobs");
    public string LogsDir => Path.Combine(DataDir, "logs");
    public string ErrorsLog => Path.Combine(DataDir, "errors.log");

    public AppPaths(string? rootDir = null)
    {
        RootDir = Path.GetFullPath(rootDir ?? AppContext.BaseDirectory);
    }

    public void EnsureDirectories()
    {
        Directory.CreateDirectory(DataDir);
        Directory.CreateDirectory(RecordingsDir);
        Directory.CreateDirectory(ModelsDir);
        Directory.CreateDirectory(JobsDir);
        Directory.CreateDirectory(LogsDir);
    }
}

public sealed class AppSettings
{
    public bool MicEnabled { get; set; } = true;
    public string MicDeviceId { get; set; } = "";
    public string MicDeviceName { get; set; } = "";
    public bool SystemEnabled { get; set; } = true;
    public string SystemDeviceId { get; set; } = "";
    public string SystemDeviceName { get; set; } = "";

    public string Language { get; set; } = "auto"; // auto, ko, en
    public bool LiveEnabled { get; set; } = true;
    public string LiveModel { get; set; } = "moonshine-v2-medium"; // 기본 Moonshine
    public double LiveIntervalSec { get; set; } = 2.0;

    public bool TranscribeOnStop { get; set; } = false; // 기본 꺼짐 (기록 목록에서 수동 변환)
    public string FinalModel { get; set; } = "ggml-small";
    public string SpeakerCount { get; set; } = "auto"; // auto, none, 1, 2, 3, 4, 5, 6, 8
    public string SttCompute { get; set; } = "auto"; // auto, cpu, gpu
    public string DiarizationCompute { get; set; } = "auto";
    public bool TranslateEnToKo { get; set; } = false;
    public string TranslationModel { get; set; } = "quickmt-en-ko"; // quickmt-en-ko | nllb-200-en-ko
    public bool ExcludeTimestampsOnExport { get; set; } = false;
    public bool SettingsExpanded { get; set; } = false;

    public AppSettings Clone() => (AppSettings)MemberwiseClone();

    public double EffectiveLiveInterval() => LiveModel == "zipformer-ko" ? 0.5 : LiveIntervalSec;
}

public sealed class AudioDeviceEntry
{
    public string Id { get; init; } = "";
    public string Name { get; init; } = "";
    public string Kind { get; init; } = "microphone"; // microphone | system
    public bool IsDefault { get; init; }
    public int SampleRate { get; init; } = 48000;
    public int Channels { get; init; } = 2;

    public string DisplayName => IsDefault ? $"[기본] {Name}" : Name;
    public override string ToString() => DisplayName;
}

public sealed class TrackMeta
{
    [JsonPropertyName("source")] public string Source { get; set; } = "";
    [JsonPropertyName("file")] public string File { get; set; } = "";
    [JsonPropertyName("offset")] public double Offset { get; set; }
    [JsonPropertyName("device")] public string Device { get; set; } = "";
    [JsonPropertyName("rate")] public int Rate { get; set; }
    [JsonPropertyName("channels")] public int Channels { get; set; }
    [JsonPropertyName("frames")] public long Frames { get; set; }
    [JsonPropertyName("original_name")] public string? OriginalName { get; set; }
}

public sealed class SessionMeta
{
    [JsonPropertyName("session_id")] public string SessionId { get; set; } = "";
    [JsonPropertyName("created")] public string Created { get; set; } = "";
    [JsonPropertyName("status")] public string Status { get; set; } = "recorded"; // recording, recorded, transcribed, error
    [JsonPropertyName("duration")] public double Duration { get; set; }
    [JsonPropertyName("tracks")] public List<TrackMeta> Tracks { get; set; } = new();
    [JsonPropertyName("error")] public string? Error { get; set; }

    [JsonIgnore] public bool HasFinal { get; set; }
    [JsonIgnore] public bool HasPartial { get; set; }
    [JsonIgnore] public bool HasLive { get; set; }
}

public sealed class TranscriptSegment
{
    [JsonPropertyName("id")] public int Id { get; set; }
    [JsonPropertyName("start")] public double Start { get; set; }
    [JsonPropertyName("end")] public double End { get; set; }
    [JsonPropertyName("source")] public string Source { get; set; } = "";
    [JsonPropertyName("speaker")] public string Speaker { get; set; } = "";
    [JsonPropertyName("text")] public string Text { get; set; } = "";
    [JsonPropertyName("translation")] public string? Translation { get; set; }
    [JsonPropertyName("translation_source")] public string? TranslationSource { get; set; }
    [JsonPropertyName("provisional")] public bool Provisional { get; set; }
    [JsonPropertyName("stable_len")] public int StableLen { get; set; }

    public TranscriptSegment Clone() => (TranscriptSegment)MemberwiseClone();
}

public sealed class TranscriptDocument
{
    [JsonPropertyName("session_id")] public string SessionId { get; set; } = "";
    [JsonPropertyName("segments")] public List<TranscriptSegment> Segments { get; set; } = new();
    [JsonPropertyName("speaker_names")] public Dictionary<string, string> SpeakerNames { get; set; } = new();
    [JsonPropertyName("settings")] public AppSettings? Settings { get; set; }
    [JsonPropertyName("tracks")] public List<TrackMeta> Tracks { get; set; } = new();
    [JsonPropertyName("compute")] public Dictionary<string, string> Compute { get; set; } = new();
    [JsonPropertyName("translation_requested")] public bool TranslationRequested { get; set; }
    [JsonPropertyName("translation_model")] public string? TranslationModel { get; set; }
    [JsonPropertyName("translation_error")] public string? TranslationError { get; set; }
    [JsonPropertyName("warnings")] public List<string> Warnings { get; set; } = new();
}

public sealed record ModelFileSpec(string FileName, string Url);

public sealed record ModelSpec(
    string Key,
    string Category,
    string DisplayName,
    string SubDir,
    IReadOnlyList<ModelFileSpec> Files,
    string ApproxSizeText
);

public static class SourceLabels
{
    public static string Get(string source) => source switch
    {
        "microphone" => "마이크",
        "system" => "PC 소리",
        "file" => "파일",
        _ => string.IsNullOrWhiteSpace(source) ? "입력" : source
    };
}
