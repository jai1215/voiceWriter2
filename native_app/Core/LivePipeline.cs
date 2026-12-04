using System.Collections.Concurrent;
using System.Diagnostics;

namespace VoiceWriterNative.Core;

public sealed class LivePipeline
{
    private sealed class SourceBuffer
    {
        private readonly object _lock = new();
        private readonly List<float> _samples = new();
        private long _totalSamples;
        private long _lastProcessedSamples;

        public void Append(float[] chunk)
        {
            if (chunk.Length == 0) return;
            lock (_lock)
            {
                _samples.AddRange(chunk);
                _totalSamples += chunk.Length;
                int maxKeep = 12 * 16000;
                if (_samples.Count > maxKeep)
                    _samples.RemoveRange(0, _samples.Count - maxKeep);
            }
        }

        public (float[] Window, double StartSec, double EndSec, long NewSamples) SnapshotWindow(double maxWindowSec = 10.0)
        {
            lock (_lock)
            {
                if (_samples.Count == 0) return (Array.Empty<float>(), 0, 0, 0);
                int maxSamples = (int)(maxWindowSec * 16000);
                int take = Math.Min(_samples.Count, maxSamples);
                var arr = _samples.GetRange(_samples.Count - take, take).ToArray();
                double endSec = _totalSamples / 16000.0;
                double startSec = Math.Max(0.0, endSec - (take / 16000.0));
                long newSamp = Math.Max(0, _totalSamples - _lastProcessedSamples);
                _lastProcessedSamples = _totalSamples;
                return (arr, startSec, endSec, newSamp);
            }
        }

        public (float[] NewAudio, double StartSec, double EndSec) PopNewAudio()
        {
            lock (_lock)
            {
                long avail = _totalSamples - _lastProcessedSamples;
                if (avail <= 0 || _samples.Count == 0)
                    return (Array.Empty<float>(), _lastProcessedSamples / 16000.0, _lastProcessedSamples / 16000.0);
                int take = (int)Math.Min(avail, _samples.Count);
                var arr = _samples.GetRange(_samples.Count - take, take).ToArray();
                double startSec = _lastProcessedSamples / 16000.0;
                _lastProcessedSamples = _totalSamples;
                double endSec = _lastProcessedSamples / 16000.0;
                return (arr, startSec, endSec);
            }
        }
    }

    public string SessionId { get; }
    private readonly SessionStorage _storage;
    private readonly ModelManager _models;
    private readonly AppSettings _settings;
    private readonly Action<string, List<TranscriptSegment>, double>? _onSegments;
    private readonly Action<string, string>? _onStatus;
    private readonly Action<string, string>? _onError;
    private readonly Action<string>? _onFinalized;

    private readonly ConcurrentDictionary<string, SourceBuffer> _buffers = new();
    private readonly Dictionary<string, object> _streams = new();
    private readonly OverlapMerger _merger = new();
    private readonly EnToKoTranslator _translator;
    private readonly ConcurrentDictionary<int, string> _lastTransSubmitted = new();
    private readonly CancellationTokenSource _cts = new();
    private readonly Stopwatch _sw = new();
    private Task? _workerTask;
    private ILiveSttEngine? _engine;

    public LivePipeline(
        string sessionId,
        SessionStorage storage,
        ModelManager models,
        AppSettings settings,
        Action<string, List<TranscriptSegment>, double>? onSegments = null,
        Action<string, string>? onStatus = null,
        Action<string, string>? onError = null,
        Action<string>? onFinalized = null)
    {
        SessionId = sessionId;
        _storage = storage;
        _models = models;
        _translator = new EnToKoTranslator(models);
        _settings = settings.Clone();
        _onSegments = onSegments;
        _onStatus = onStatus;
        _onError = onError;
        _onFinalized = onFinalized;
    }

    public void Start()
    {
        _sw.Restart();
        _workerTask = Task.Run(() => RunLoopAsync(_cts.Token));
    }

    public void FeedFloat16k(string source, float[] chunk, double _elapsedSec)
    {
        if (_cts.IsCancellationRequested || chunk.Length == 0) return;
        _buffers.GetOrAdd(source, _ => new SourceBuffer()).Append(chunk);
    }

    public void StopAsync()
    {
        _cts.Cancel();
        _ = Task.Run(async () =>
        {
            try
            {
                if (_workerTask is not null)
                    await Task.WhenAny(_workerTask, Task.Delay(TimeSpan.FromSeconds(15)));
                var segs = _merger.FinalizeAll();
                SaveSnapshot(segs, translated: false);
                _onSegments?.Invoke(SessionId, segs, 0.0);
            }
            catch (Exception ex)
            {
                _onError?.Invoke(SessionId, $"실시간 종료 정리 오류: {ex.Message}");
            }
            finally
            {
                _onFinalized?.Invoke(SessionId);
            }
        });
    }

    private async Task RunLoopAsync(CancellationToken ct)
    {
        double interval = _settings.EffectiveLiveInterval();
        _onStatus?.Invoke(SessionId, $"실시간 자막 모델 로딩 중 ({_settings.LiveModel})...");
        try
        {
            _engine = SttEngineFactory.CreateLiveEngine(_models, _settings.LiveModel, _settings.Language, _settings.SttCompute);
            _onStatus?.Invoke(SessionId, $"실시간 자막 활성 ({_settings.LiveModel})");
        }
        catch (Exception ex)
        {
            _onError?.Invoke(SessionId, $"실시간 자막 초기화 실패 (원본 녹음은 계속됩니다): {ex.Message}");
            return;
        }

        try
        {
            while (!ct.IsCancellationRequested)
            {
                var t0 = _sw.Elapsed.TotalSeconds;
                ProcessOnce(finalPass: false);
                double used = _sw.Elapsed.TotalSeconds - t0;
                double wait = Math.Max(0.05, interval - used);
                try { await Task.Delay(TimeSpan.FromSeconds(wait), ct); } catch (OperationCanceledException) { break; }
            }
            ProcessOnce(finalPass: true);
        }
        finally
        {
            foreach (var st in _streams.Values)
                if (st is IDisposable d) { try { d.Dispose(); } catch { } }
            _streams.Clear();
            try { _engine?.Dispose(); } catch { }
            _engine = null;
            try { _translator.Dispose(); } catch { }
        }
    }

    private void ProcessOnce(bool finalPass)
    {
        if (_engine is null) return;
        foreach (var (source, buf) in _buffers)
        {
            try
            {
                if (_engine.IsStreaming)
                {
                    var (audio, sSec, eSec) = buf.PopNewAudio();
                    if (audio.Length < 800 && !finalPass) continue;
                    if (!_streams.TryGetValue(source, out var st))
                    {
                        st = _engine.CreateStream()!;
                        _streams[source] = st;
                    }
                    var text = _engine.FeedStream(st, audio);
                    if (!string.IsNullOrWhiteSpace(text))
                    {
                        var segs = _merger.UpdateFromWindow(source, sSec, eSec, text, provisional: !finalPass);
                        OnNewSegments(segs, Math.Max(0.0, _sw.Elapsed.TotalSeconds - eSec));
                    }
                }
                else
                {
                    var (audio, sSec, eSec, newSamp) = buf.SnapshotWindow(10.0);
                    if (newSamp < 3200 && !finalPass) continue;
                    // 새로 들어온 끝 구간이 사실상 무음(RMS < 0.004)이면 추론을 생략해 무음 환각 반복 방지
                    if (!finalPass && !HasSpeechEnergy(audio, (int)Math.Min(audio.Length, Math.Max(16000, newSamp))))
                        continue;
                    var text = _engine.TranscribeWindow(audio, _settings.Language);
                    if (!string.IsNullOrWhiteSpace(text))
                    {
                        var segs = _merger.UpdateFromWindow(source, sSec, eSec, text, provisional: !finalPass);
                        OnNewSegments(segs, Math.Max(0.0, _sw.Elapsed.TotalSeconds - eSec));
                    }
                }
            }
            catch (Exception ex)
            {
                _onError?.Invoke(SessionId, $"실시간 자막 처리 오류 (원본 녹음 지속): {ex.Message}");
            }
        }
    }

    private static bool HasSpeechEnergy(float[] audio, int tailSamples)
    {
        if (audio.Length == 0 || tailSamples <= 0) return false;
        int start = Math.Max(0, audio.Length - tailSamples);
        double sumSq = 0;
        for (int i = start; i < audio.Length; i++) sumSq += audio[i] * audio[i];
        double rms = Math.Sqrt(sumSq / (audio.Length - start));
        return rms >= 0.004;
    }

    private void OnNewSegments(List<TranscriptSegment> segs, double latency)
    {
        SaveSnapshot(segs, translated: false);
        _onSegments?.Invoke(SessionId, segs, Math.Round(latency, 2));

        if (_settings.TranslateEnToKo)
        {
            foreach (var seg in segs)
            {
                if (!EnToKoTranslator.IsEnglishOnly(seg.Text)) continue;
                if (seg.Provisional && seg.Text.Length < 20) continue;
                var srcText = seg.Text.Trim();
                if (_lastTransSubmitted.TryGetValue(seg.Id, out var prev) && prev == srcText) continue;
                _lastTransSubmitted[seg.Id] = srcText;

                int sid = seg.Id;
                _ = Task.Run(async () =>
                {
                    try
                    {
                        var ko = await _translator.TranslateOneAsync(srcText, _settings.TranslationModel);
                        if (!string.IsNullOrEmpty(ko) && _merger.ApplyTranslation(sid, srcText, ko))
                        {
                            var updated = _merger.GetSegments();
                            SaveSnapshot(updated, translated: true);
                            _onSegments?.Invoke(SessionId, updated, 0.0);
                        }
                    }
                    catch { }
                });
            }
        }
    }

    private void SaveSnapshot(List<TranscriptSegment> segs, bool translated)
    {
        try
        {
            var doc = new TranscriptDocument
            {
                SessionId = SessionId,
                Segments = segs,
                Settings = _settings,
                TranslationRequested = _settings.TranslateEnToKo
            };
            _storage.SaveLiveTranscript(SessionId, doc, translated);
        }
        catch { }
    }
}
