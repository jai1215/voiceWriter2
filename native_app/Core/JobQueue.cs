using System.Diagnostics;
using System.IO;

namespace VoiceWriterNative.Core;

public sealed record JobEvent(
    string Type,       // enqueued, started, progress, done, cancelled, error, queue_changed
    string JobId,
    string Kind,       // transcribe, translate, install_model
    string SessionId,
    string Stage = "",
    int Percent = 0,
    string? Message = null,
    string? ModelKey = null,
    bool NoSpeechDetected = false
);

public sealed class JobItem
{
    public required string JobId { get; init; }
    public required string Kind { get; init; }
    public required string SessionId { get; init; }
    public required AppSettings Settings { get; init; }
    public string Label { get; init; } = "";
    public string? ModelKey { get; init; }
}

/// <summary>
/// FIFO 순차 처리 백그라운드 작업 대기열 (중복 방지, 취소, 실시간 종료 정리 동기화, ETA 추정).
/// </summary>
public sealed class JobQueue : IDisposable
{
    private readonly SessionStorage _storage;
    private readonly ModelManager _models;
    private readonly EnToKoTranslator _translator;
    private readonly Action<JobEvent> _onEvent;

    private readonly object _lock = new();
    private readonly List<JobItem> _queue = new();
    private readonly HashSet<string> _finalizingSessions = new();
    private JobItem? _currentJob;
    private CancellationTokenSource? _currentCts;
    private readonly Stopwatch _currentSw = new();
    private int _currentPercent;
    private readonly AutoResetEvent _wake = new(false);
    private volatile bool _shutdown;
    private readonly Thread _runner;

    public JobQueue(SessionStorage storage, ModelManager models, Action<JobEvent> onEvent)
    {
        _storage = storage;
        _models = models;
        _translator = new EnToKoTranslator(models);
        _onEvent = onEvent;
        _runner = new Thread(RunnerLoop) { IsBackground = true, Name = "VoiceWriter-JobQueue" };
        _runner.Start();
    }

    public void MarkSessionFinalizing(string sessionId)
    {
        lock (_lock) _finalizingSessions.Add(sessionId);
        Emit(new JobEvent("queue_changed", "", "", sessionId));
    }

    public void MarkSessionFinalized(string sessionId)
    {
        lock (_lock) _finalizingSessions.Remove(sessionId);
        _wake.Set();
        Emit(new JobEvent("queue_changed", "", "", sessionId));
    }

    public string GetSessionState(string sessionId)
    {
        lock (_lock)
        {
            if (_currentJob?.SessionId == sessionId) return "running";
            if (_finalizingSessions.Contains(sessionId)) return "finalizing";
            if (_queue.Any(j => j.SessionId == sessionId)) return "queued";
            return "idle";
        }
    }

    public bool IsSessionBusy(string sessionId) => GetSessionState(sessionId) != "idle";

    public bool HasActiveOrPendingJobs()
    {
        lock (_lock) return _currentJob is not null || _queue.Count > 0 || _finalizingSessions.Count > 0;
    }

    public int PendingCount { get { lock (_lock) return _queue.Count; } }
    public JobItem? CurrentJob { get { lock (_lock) return _currentJob; } }
    public double CurrentElapsedSeconds => _currentSw.IsRunning ? _currentSw.Elapsed.TotalSeconds : 0.0;
    public int CurrentPercent { get { lock (_lock) return _currentPercent; } }

    public List<string> GetQueuedSessionOrder()
    {
        lock (_lock) return _queue.Where(j => !string.IsNullOrEmpty(j.SessionId)).Select(j => j.SessionId).ToList();
    }

    public List<string> GetQueuedModelInstallOrder()
    {
        lock (_lock) return _queue.Where(j => j.Kind == "install_model" && !string.IsNullOrEmpty(j.ModelKey)).Select(j => j.ModelKey!).ToList();
    }

    public string GetModelInstallState(string modelKey)
    {
        lock (_lock)
        {
            if (_currentJob is not null && _currentJob.Kind == "install_model" && _currentJob.ModelKey == modelKey)
                return "running";
            if (_queue.Any(j => j.Kind == "install_model" && j.ModelKey == modelKey))
                return "queued";
            return "idle";
        }
    }

    public (bool Ok, string Message) Enqueue(string kind, string sessionId, AppSettings settings, string label = "", string? modelKey = null)
    {
        var job = new JobItem
        {
            JobId = Guid.NewGuid().ToString("N")[..10],
            Kind = kind,
            SessionId = sessionId,
            Settings = settings.Clone(),
            Label = string.IsNullOrEmpty(label) ? kind : label,
            ModelKey = modelKey
        };

        lock (_lock)
        {
            if (!string.IsNullOrEmpty(sessionId))
            {
                if (_currentJob?.SessionId == sessionId)
                    return (false, "해당 세션의 작업이 이미 실행 중입니다.");
                if (_queue.Any(j => j.SessionId == sessionId))
                    return (false, "해당 세션의 작업이 이미 대기열에 있습니다.");
            }
            else if (kind == "install_model" && !string.IsNullOrEmpty(modelKey))
            {
                if (_currentJob?.Kind == "install_model" && _currentJob.ModelKey == modelKey)
                    return (false, "해당 모델은 이미 설치 중입니다.");
                if (_queue.Any(j => j.Kind == "install_model" && j.ModelKey == modelKey))
                    return (false, "해당 모델은 이미 설치 대기열에 있습니다.");
            }
            _queue.Add(job);
        }

        _wake.Set();
        Emit(new JobEvent("enqueued", job.JobId, job.Kind, job.SessionId, Stage: job.Label, ModelKey: job.ModelKey));
        return (true, job.JobId);
    }

    public bool CancelCurrent()
    {
        CancellationTokenSource? cts;
        lock (_lock)
        {
            if (_currentJob is null) return false;
            cts = _currentCts;
        }
        try { cts?.Cancel(); } catch { }
        return true;
    }

    public void ClearQueue()
    {
        lock (_lock) _queue.Clear();
        Emit(new JobEvent("queue_changed", "", "", ""));
    }

    public void Dispose()
    {
        _shutdown = true;
        ClearQueue();
        CancelCurrent();
        _wake.Set();
        _runner.Join(3000);
        _wake.Dispose();
        _translator.Dispose();
    }

    private JobItem? PickNextReadyLocked()
    {
        for (int i = 0; i < _queue.Count; i++)
        {
            var j = _queue[i];
            if (!string.IsNullOrEmpty(j.SessionId) && _finalizingSessions.Contains(j.SessionId))
                continue;
            _queue.RemoveAt(i);
            return j;
        }
        return null;
    }

    private void RunnerLoop()
    {
        while (!_shutdown)
        {
            JobItem? job;
            CancellationTokenSource? cts = null;
            lock (_lock)
            {
                job = PickNextReadyLocked();
                if (job is not null)
                {
                    _currentJob = job;
                    _currentPercent = 0;
                    cts = new CancellationTokenSource();
                    _currentCts = cts;
                }
            }

            if (job is null)
            {
                _wake.WaitOne(400);
                continue;
            }

            _currentSw.Restart();
            try
            {
                ExecuteJobAsync(job, cts!.Token).GetAwaiter().GetResult();
            }
            catch (OperationCanceledException)
            {
                Emit(new JobEvent("cancelled", job.JobId, job.Kind, job.SessionId, Stage: "작업 취소됨", ModelKey: job.ModelKey));
            }
            catch (Exception ex)
            {
                _storage.LogErrorDiagnostic(job.Label, ex.Message, ex);
                if (!string.IsNullOrEmpty(job.SessionId))
                    _storage.UpdateSessionStatus(job.SessionId, "error", error: ex.Message);
                Emit(new JobEvent("error", job.JobId, job.Kind, job.SessionId, Stage: job.Label, Message: ex.Message, ModelKey: job.ModelKey));
            }
            finally
            {
                _currentSw.Stop();
                cts?.Dispose();
                lock (_lock)
                {
                    _currentJob = null;
                    _currentCts = null;
                    _currentPercent = 0;
                }
                Emit(new JobEvent("queue_changed", "", "", ""));
            }
        }
    }

    private async Task ExecuteJobAsync(JobItem job, CancellationToken ct)
    {
        Emit(new JobEvent("started", job.JobId, job.Kind, job.SessionId, Stage: $"{job.Label} 시작", Percent: 0, ModelKey: job.ModelKey));

        int lastPct = 0;
        void Report(string stage, int pct)
        {
            int clamped = Math.Max(lastPct, Math.Clamp(pct, 0, 100));
            lastPct = clamped;
            lock (_lock) _currentPercent = clamped;
            Emit(new JobEvent("progress", job.JobId, job.Kind, job.SessionId, Stage: stage, Percent: clamped, ModelKey: job.ModelKey));
        }

        if (job.Kind == "install_model")
        {
            var key = job.ModelKey ?? "";
            await _models.InstallModelAsync(key, (stage, pct) => Report(stage, pct), ct);
            Emit(new JobEvent("done", job.JobId, job.Kind, "", Stage: "설치 완료", Percent: 100, ModelKey: key));
            return;
        }

        if (job.Kind == "translate")
        {
            var (kind, doc) = _storage.LoadBestTranscript(job.SessionId);
            if (doc is null) throw new FileNotFoundException("번역할 전사 기록이 없습니다.");
            Report("영어 → 한국어 번역 중", 10);
            await _translator.TranslateDocumentAsync(doc, job.Settings.TranslationModel, frac => Report("영어 → 한국어 번역 중", 10 + (int)(frac * 85)), ct);
            if (kind == "final") _storage.SaveFinalTranscript(job.SessionId, doc);
            else _storage.SaveLiveTranscript(job.SessionId, doc, translated: true);
            Emit(new JobEvent("done", job.JobId, job.Kind, job.SessionId, Stage: "번역 완료", Percent: 100));
            return;
        }

        if (job.Kind == "transcribe")
        {
            var meta = _storage.LoadSessionMeta(job.SessionId)
                ?? throw new FileNotFoundException($"세션 정보를 찾을 수 없습니다: {job.SessionId}");
            if (meta.Tracks.Count == 0) throw new InvalidOperationException("변환할 오디오 트랙이 없습니다.");

            var sdir = _storage.GetSessionDir(job.SessionId);
            var allSegs = new List<TranscriptSegment>();
            var warnings = new List<string>();
            var computeInfo = new Dictionary<string, string>();
            double maxDur = meta.Duration;

            double perTrack = 82.0 / Math.Max(1, meta.Tracks.Count);
            for (int t = 0; t < meta.Tracks.Count; t++)
            {
                ct.ThrowIfCancellationRequested();
                var track = meta.Tracks[t];
                var srcLabel = SourceLabels.Get(track.Source);
                double basePct = 3.0 + t * perTrack;

                Report($"{srcLabel} 오디오 읽는 중", (int)basePct);
                var audioPath = Path.Combine(sdir, track.File);
                var (audio16k, durSec) = AudioDevices.LoadAudio16kMono(audioPath);
                maxDur = Math.Max(maxDur, track.Offset + durSec);

                if (durSec < 0.25)
                {
                    warnings.Add($"{srcLabel} 파일({track.File})이 너무 짧아({durSec:F2}초) 건너뜁니다.");
                    Report($"{srcLabel} 건너뜀", (int)(basePct + perTrack));
                    continue;
                }

                Report($"{srcLabel} 음성 변환 중 ({job.Settings.FinalModel})", (int)(basePct + perTrack * 0.1));
                var (trackSegs, comp) = await SttEngineFactory.TranscribeFullTrackAsync(
                    _models,
                    audio16k,
                    track.Source,
                    job.Settings.FinalModel,
                    job.Settings.Language,
                    job.Settings.SttCompute,
                    frac => Report($"{srcLabel} 음성 변환 중 ({(int)(frac * 100)}%)", (int)(basePct + perTrack * (0.1 + 0.65 * frac))),
                    ct);
                computeInfo[$"stt:{track.Source}"] = comp;

                ct.ThrowIfCancellationRequested();
                Report($"{srcLabel} 화자 구분 중", (int)(basePct + perTrack * 0.8));
                trackSegs = Diarizer.AssignSpeakers(audio16k, trackSegs, track.Source, job.Settings.SpeakerCount);

                foreach (var seg in trackSegs)
                {
                    seg.Start = Math.Round(seg.Start + track.Offset, 3);
                    seg.End = Math.Round(seg.End + track.Offset, 3);
                    allSegs.Add(seg);
                }

                allSegs = allSegs.OrderBy(s => s.Start).ThenBy(s => s.End).ToList();
                _storage.SavePartialTranscript(job.SessionId, new TranscriptDocument
                {
                    SessionId = job.SessionId,
                    Segments = allSegs,
                    Settings = job.Settings,
                    Tracks = meta.Tracks,
                    Compute = computeInfo,
                    Warnings = warnings
                });
                Report($"{srcLabel} 완료", (int)(basePct + perTrack));
            }

            allSegs = allSegs.OrderBy(s => s.Start).ThenBy(s => s.End).ToList();
            var finalDoc = new TranscriptDocument
            {
                SessionId = job.SessionId,
                Segments = allSegs,
                Settings = job.Settings,
                Tracks = meta.Tracks,
                Compute = computeInfo,
                Warnings = warnings
            };

            if (job.Settings.TranslateEnToKo && allSegs.Count > 0)
            {
                ct.ThrowIfCancellationRequested();
                Report("영어 → 한국어 번역 중", 86);
                try
                {
                    await _translator.TranslateDocumentAsync(finalDoc, job.Settings.TranslationModel, f => Report("영어 → 한국어 번역 중", 86 + (int)(f * 10)), ct);
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    warnings.Add($"번역 실패(영어 원문 보존): {ex.Message}");
                }
            }

            Report("최종 결과 저장 중", 97);
            _storage.SaveFinalTranscript(job.SessionId, finalDoc);
            _storage.UpdateSessionStatus(job.SessionId, "transcribed", duration: maxDur);
            Emit(new JobEvent("done", job.JobId, job.Kind, job.SessionId, Stage: "변환 완료", Percent: 100, NoSpeechDetected: allSegs.Count == 0));
        }
    }

    private void Emit(JobEvent ev)
    {
        try { _onEvent(ev); } catch { }
    }
}
