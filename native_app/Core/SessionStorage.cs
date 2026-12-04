using System.IO;
using System.Text;
using System.Text.Json;

namespace VoiceWriterNative.Core;

public sealed class SessionStorage
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping
    };

    public AppPaths Paths { get; }

    public SessionStorage(AppPaths paths)
    {
        Paths = paths;
        Paths.EnsureDirectories();
    }

    public string GetSessionDir(string sessionId) => Path.Combine(Paths.RecordingsDir, sessionId);

    public static string GenerateSessionId() => DateTime.Now.ToString("yyyy-MM-dd_HH-mm-ss_ffffff");

    public static void WriteJsonAtomic<T>(string path, T data)
    {
        var dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        var tmp = path + ".tmp";
        var json = JsonSerializer.Serialize(data, JsonOpts);
        File.WriteAllText(tmp, json, new UTF8Encoding(false));
        File.Move(tmp, path, overwrite: true);
    }

    public static T? ReadJsonSafe<T>(string path) where T : class
    {
        if (!File.Exists(path)) return null;
        try
        {
            var json = File.ReadAllText(path, Encoding.UTF8);
            return JsonSerializer.Deserialize<T>(json, JsonOpts);
        }
        catch
        {
            return null;
        }
    }

    public (string SessionId, string SessionDir) CreateSession(string status = "recording")
    {
        var sid = GenerateSessionId();
        var sdir = GetSessionDir(sid);
        while (Directory.Exists(sdir))
        {
            Thread.Sleep(1);
            sid = GenerateSessionId();
            sdir = GetSessionDir(sid);
        }
        Directory.CreateDirectory(sdir);
        var meta = new SessionMeta
        {
            SessionId = sid,
            Created = DateTime.Now.ToString("yyyy-MM-ddTHH:mm:ss"),
            Status = status,
            Duration = 0.0
        };
        WriteJsonAtomic(Path.Combine(sdir, "session.json"), meta);
        return (sid, sdir);
    }

    public SessionMeta? LoadSessionMeta(string sessionId) =>
        ReadJsonSafe<SessionMeta>(Path.Combine(GetSessionDir(sessionId), "session.json"));

    public SessionMeta UpdateSessionStatus(
        string sessionId,
        string status,
        double? duration = null,
        List<TrackMeta>? tracks = null,
        string? error = null)
    {
        var meta = LoadSessionMeta(sessionId) ?? new SessionMeta
        {
            SessionId = sessionId,
            Created = DateTime.Now.ToString("yyyy-MM-ddTHH:mm:ss")
        };
        meta.Status = status;
        if (duration.HasValue) meta.Duration = Math.Round(duration.Value, 3);
        if (tracks is not null) meta.Tracks = tracks;
        meta.Error = status == "error" ? error : null;
        WriteJsonAtomic(Path.Combine(GetSessionDir(sessionId), "session.json"), meta);
        return meta;
    }

    public (string SessionId, string SessionDir, SessionMeta Meta) ImportAudioFile(string srcPath)
    {
        var ext = Path.GetExtension(srcPath).ToLowerInvariant();
        var (sid, sdir) = CreateSession("recorded");
        var destName = $"import{ext}";
        File.Copy(srcPath, Path.Combine(sdir, destName), overwrite: true);
        var track = new TrackMeta
        {
            Source = "file",
            File = destName,
            OriginalName = Path.GetFileName(srcPath),
            Offset = 0.0
        };
        var meta = UpdateSessionStatus(sid, "recorded", 0.0, new List<TrackMeta> { track });
        return (sid, sdir, meta);
    }

    public void SaveLiveTranscript(string sessionId, TranscriptDocument doc, bool translated = false)
    {
        var liveDir = Path.Combine(GetSessionDir(sessionId), "live");
        Directory.CreateDirectory(liveDir);
        var fname = translated ? "transcript.translated.json" : "transcript.json";
        WriteJsonAtomic(Path.Combine(liveDir, fname), doc);
    }

    public void SavePartialTranscript(string sessionId, TranscriptDocument doc) =>
        WriteJsonAtomic(Path.Combine(GetSessionDir(sessionId), "transcript.partial.json"), doc);

    public void SaveFinalTranscript(string sessionId, TranscriptDocument doc)
    {
        var sdir = GetSessionDir(sessionId);
        WriteJsonAtomic(Path.Combine(sdir, "transcript.json"), doc);
        ExportTxt(doc, Path.Combine(sdir, "transcript.txt"), excludeTimestamps: false);
        ExportSrt(doc, Path.Combine(sdir, "transcript.srt"));

        var partial = Path.Combine(sdir, "transcript.partial.json");
        if (File.Exists(partial))
        {
            try { File.Delete(partial); } catch { }
        }
    }

    public TranscriptDocument? UpdateSpeakerNames(string sessionId, Dictionary<string, string> speakerNames)
    {
        var sdir = GetSessionDir(sessionId);
        var jsonPath = Path.Combine(sdir, "transcript.json");
        var doc = ReadJsonSafe<TranscriptDocument>(jsonPath);
        if (doc is null) return null;
        doc.SpeakerNames = new Dictionary<string, string>(speakerNames);
        WriteJsonAtomic(jsonPath, doc);
        ExportTxt(doc, Path.Combine(sdir, "transcript.txt"), excludeTimestamps: false);
        ExportSrt(doc, Path.Combine(sdir, "transcript.srt"));
        return doc;
    }

    public (string Kind, TranscriptDocument? Doc) LoadBestTranscript(string sessionId)
    {
        var sdir = GetSessionDir(sessionId);
        var candidates = new (string Kind, string Path)[]
        {
            ("final", Path.Combine(sdir, "transcript.json")),
            ("partial", Path.Combine(sdir, "transcript.partial.json")),
            ("live_translated", Path.Combine(sdir, "live", "transcript.translated.json")),
            ("live", Path.Combine(sdir, "live", "transcript.json"))
        };
        foreach (var (kind, path) in candidates)
        {
            var doc = ReadJsonSafe<TranscriptDocument>(path);
            if (doc is not null) return (kind, doc);
        }
        return ("none", null);
    }

    public List<SessionMeta> ListRecentSessions(int limit = 60)
    {
        var list = new List<SessionMeta>();
        if (!Directory.Exists(Paths.RecordingsDir)) return list;

        var dirs = new DirectoryInfo(Paths.RecordingsDir)
            .GetDirectories()
            .OrderByDescending(d => d.Name, StringComparer.Ordinal);

        foreach (var d in dirs)
        {
            var meta = ReadJsonSafe<SessionMeta>(Path.Combine(d.FullName, "session.json")) ?? new SessionMeta
            {
                SessionId = d.Name,
                Created = d.Name,
                Status = "recorded"
            };
            if (string.IsNullOrEmpty(meta.SessionId)) meta.SessionId = d.Name;
            meta.HasFinal = File.Exists(Path.Combine(d.FullName, "transcript.json"));
            meta.HasPartial = File.Exists(Path.Combine(d.FullName, "transcript.partial.json"));
            meta.HasLive = File.Exists(Path.Combine(d.FullName, "live", "transcript.translated.json"))
                        || File.Exists(Path.Combine(d.FullName, "live", "transcript.json"));
            list.Add(meta);
            if (list.Count >= limit) break;
        }
        return list;
    }

    public static string FormatTimestamp(double seconds)
    {
        var total = (int)Math.Max(0, Math.Floor(seconds));
        var h = total / 3600;
        var m = (total % 3600) / 60;
        var s = total % 60;
        return h > 0 ? $"{h:D2}:{m:D2}:{s:D2}" : $"{m:D2}:{s:D2}";
    }

    public static string FormatDurationHms(double seconds)
    {
        var total = (int)Math.Max(0, Math.Floor(seconds));
        var h = total / 3600;
        var m = (total % 3600) / 60;
        var s = total % 60;
        return $"{h:D2}:{m:D2}:{s:D2}";
    }

    public static string FormatSrtTimestamp(double seconds)
    {
        var msTotal = (long)Math.Max(0, Math.Round(seconds * 1000.0));
        var h = msTotal / 3_600_000;
        var m = (msTotal % 3_600_000) / 60_000;
        var s = (msTotal % 60_000) / 1000;
        var ms = msTotal % 1000;
        return $"{h:D2}:{m:D2}:{s:D2},{ms:D3}";
    }

    public static string ResolveSpeakerDisplay(string speakerId, Dictionary<string, string>? names, string source = "")
    {
        if (names is not null && names.TryGetValue(speakerId, out var custom) && !string.IsNullOrWhiteSpace(custom))
            return custom.Trim();
        if (!string.IsNullOrWhiteSpace(speakerId)) return speakerId;
        return $"{SourceLabels.Get(source)} · 미분류";
    }

    public static void ExportTxt(TranscriptDocument doc, string destPath, bool excludeTimestamps)
    {
        var sb = new StringBuilder();
        foreach (var seg in doc.Segments)
        {
            var text = (seg.Text ?? "").Trim();
            if (string.IsNullOrEmpty(text)) continue;
            var spk = ResolveSpeakerDisplay(seg.Speaker, doc.SpeakerNames, seg.Source);
            var header = excludeTimestamps
                ? $"[{spk}]"
                : $"[{FormatTimestamp(seg.Start)} - {FormatTimestamp(seg.End)}] [{spk}]";
            sb.AppendLine($"{header} {text}");
            if (!string.IsNullOrWhiteSpace(seg.Translation))
                sb.AppendLine($"  → {seg.Translation.Trim()}");
        }
        var dir = Path.GetDirectoryName(destPath);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        File.WriteAllText(destPath, sb.ToString(), new UTF8Encoding(encoderShouldEmitUTF8Identifier: true));
    }

    public static void ExportSrt(TranscriptDocument doc, string destPath)
    {
        var sb = new StringBuilder();
        var idx = 1;
        foreach (var seg in doc.Segments)
        {
            var text = (seg.Text ?? "").Trim();
            if (string.IsNullOrEmpty(text)) continue;
            var spk = ResolveSpeakerDisplay(seg.Speaker, doc.SpeakerNames, seg.Source);
            var end = Math.Max(seg.End, seg.Start + 0.1);
            sb.AppendLine(idx.ToString());
            sb.AppendLine($"{FormatSrtTimestamp(seg.Start)} --> {FormatSrtTimestamp(end)}");
            sb.AppendLine($"[{spk}] {text}");
            if (!string.IsNullOrWhiteSpace(seg.Translation))
                sb.AppendLine(seg.Translation.Trim());
            sb.AppendLine();
            idx++;
        }
        var dir = Path.GetDirectoryName(destPath);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        File.WriteAllText(destPath, sb.ToString(), new UTF8Encoding(encoderShouldEmitUTF8Identifier: true));
    }

    public static void ExportJson(TranscriptDocument doc, string destPath, bool excludeTimestamps)
    {
        if (!excludeTimestamps)
        {
            WriteJsonAtomic(destPath, doc);
            return;
        }
        var stripped = new
        {
            session_id = doc.SessionId,
            timestamps_excluded = true,
            speaker_names = doc.SpeakerNames,
            segments = doc.Segments.Select(s => new
            {
                source = s.Source,
                speaker = s.Speaker,
                text = s.Text,
                translation = s.Translation
            }).ToList()
        };
        WriteJsonAtomic(destPath, stripped);
    }

    public void LogErrorDiagnostic(string stage, string message, Exception? ex = null)
    {
        try
        {
            Paths.EnsureDirectories();
            var sb = new StringBuilder();
            sb.AppendLine($"=== [{DateTime.Now:yyyy-MM-ddTHH:mm:ss}] stage={stage} ===");
            sb.AppendLine($"message: {message}");
            if (ex is not null)
            {
                sb.AppendLine("exception:");
                sb.AppendLine(ex.ToString());
            }
            sb.AppendLine();
            File.AppendAllText(Paths.ErrorsLog, sb.ToString(), Encoding.UTF8);
        }
        catch { }
    }
}
