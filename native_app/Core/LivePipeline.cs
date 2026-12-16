using System.Collections.Concurrent;
using System.Diagnostics;
using System.Threading.Channels;

namespace VoiceWriterNative.Core;

public sealed class LivePipeline
{
    private sealed class SourceBuffer
    {
        private readonly object _lock = new();
        private readonly float[] _ring = new float[12 * 16000];
        private long _total;
        private int _valid;
        private long _processed;
        private long _received;

        public void Append(float[] chunk, double? systemElapsed, bool streaming)
        {
            lock (_lock)
            {
                _received = Stopwatch.GetTimestamp();
                // WASAPI 루프백은 소리가 없을 때 콜백이 오지 않는다.
                if (systemElapsed.HasValue)
                {
                    long gap = (long)Math.Round(systemElapsed.Value * 16000) - _total - chunk.Length;
                    if (gap > 4000)
                    {
                        const int pause = (int)(OverlapMerger.SentenceGapSec * 16000);
                        if (_total == 0 || (!streaming && gap >= pause && _processed == _total))
                        {
                            _valid = 0;
                            _total += gap;
                            _processed = _total;
                        }
                        else
                        {
                            int zeros = (int)Math.Min(gap, streaming ? pause : _ring.Length);
                            _total += gap - zeros;
                            if (gap > zeros) _valid = 0;
                            Write(zeros, default);
                        }
                    }
                }
                int keep = Math.Min(chunk.Length, _ring.Length);
                _total += chunk.Length - keep;
                Write(keep, chunk.AsSpan(chunk.Length - keep));
            }
        }

        private void Write(int length, ReadOnlySpan<float> samples)
        {
            int pos = (int)(_total % _ring.Length);
            int first = Math.Min(length, _ring.Length - pos);
            if (samples.IsEmpty)
            {
                Array.Clear(_ring, pos, first);
                Array.Clear(_ring, 0, length - first);
            }
            else
            {
                samples[..first].CopyTo(_ring.AsSpan(pos));
                samples[first..].CopyTo(_ring);
            }
            _total += length;
            _valid = Math.Min(_ring.Length, _valid + length);
        }

        public (float[] Audio, double Start, double End, int Fresh, long Received) Read(bool streaming, bool final)
        {
            lock (_lock)
            {
                int fresh = (int)Math.Min(_total - _processed, _valid);
                if (fresh == 0 || (!final && fresh < (streaming ? 800 : 3200)))
                    return (Array.Empty<float>(), _processed / 16000.0, _processed / 16000.0, 0, _received);

                int count = streaming ? fresh : Math.Min(_valid, 10 * 16000);
                int pos = (int)((_total - count) % _ring.Length);
                int first = Math.Min(count, _ring.Length - pos);
                var audio = new float[count];
                Array.Copy(_ring, pos, audio, 0, first);
                Array.Copy(_ring, 0, audio, first, count - first);
                _processed = _total;
                return (audio, (_total - count) / 16000.0, _total / 16000.0, Math.Min(count, fresh), _received);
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
    private readonly Dictionary<int, string> _lastTransSubmitted = new();
    private readonly Dictionary<int, string> _pending = new();
    private readonly Channel<int> _translationQueue = Channel.CreateUnbounded<int>(
        new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
    private readonly CancellationTokenSource _translationStop = new();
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
        _workerTask = Task.Run(async () =>
        {
            var translations = _settings.TranslateEnToKo
                ? Task.Run(() => TranslateLoopAsync(_translationStop.Token))
                : Task.CompletedTask;
            try
            {
                await RunLoopAsync(_cts.Token);
                if (_settings.TranslateEnToKo) SubmitTranslations(_merger.FinalizeAll());
            }
            finally
            {
                _translationQueue.Writer.TryComplete();
                _translationStop.CancelAfter(TimeSpan.FromSeconds(8));
                try { await translations; }
                catch (OperationCanceledException) when (_translationStop.IsCancellationRequested)
                {
                    _onError?.Invoke(SessionId, "종료 대기 시간이 지나 일부 번역을 완료하지 못했습니다.");
                }
                finally { _translator.Dispose(); }
            }
        });
    }

    public void FeedFloat16k(string source, float[] chunk, double elapsedSec)
    {
        if (_cts.IsCancellationRequested || chunk.Length == 0) return;
        _buffers.GetOrAdd(source, _ => new SourceBuffer())
            .Append(chunk, source == "system" ? elapsedSec : null, _settings.LiveModel == "zipformer-ko");
    }

    public void StopAsync()
    {
        if (_cts.IsCancellationRequested) return;
        _cts.Cancel();
        _ = Task.Run(async () =>
        {
            try
            {
                if (_workerTask is not null)
                    await _workerTask;
                var segs = _merger.FinalizeAll();
                SaveSnapshot(segs, translated: false);
                if (_settings.TranslateEnToKo) SaveSnapshot(segs, translated: true);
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
        }
    }

    private void ProcessOnce(bool finalPass)
    {
        if (_engine is null) return;
        foreach (var (source, buf) in _buffers)
        {
            try
            {
                var (audio, sSec, eSec, fresh, received) = buf.Read(_engine.IsStreaming, finalPass);
                if (_engine.IsStreaming)
                {
                    if (fresh == 0 && (!finalPass || !_streams.ContainsKey(source))) continue;
                    if (!_streams.TryGetValue(source, out var st))
                    {
                        st = _engine.CreateStream()!;
                        _streams[source] = st;
                    }
                    var (text, endpoint) = _engine.FeedStream(st, audio, finalPass);
                    if (!string.IsNullOrWhiteSpace(text) || endpoint)
                    {
                        var segs = _merger.UpdateFromStream(source, sSec, eSec, text, endpoint);
                        OnNewSegments(segs, Stopwatch.GetElapsedTime(received).TotalSeconds);
                    }
                }
                else
                {
                    if (fresh == 0 || !HasSpeechEnergy(audio, fresh)) continue;
                    var text = _engine.TranscribeWindow(audio, _settings.Language);
                    if (!string.IsNullOrWhiteSpace(text))
                    {
                        var segs = _merger.UpdateFromWindow(source, sSec, eSec, text, provisional: !finalPass);
                        OnNewSegments(segs, Stopwatch.GetElapsedTime(received).TotalSeconds);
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
        // 짧은 발화가 긴 무음에 묻히지 않도록 100ms 단위로 RMS를 검사한다.
        for (int start = audio.Length - tailSamples; start < audio.Length; start += 1600)
        {
            int end = Math.Min(audio.Length, start + 1600);
            double sumSq = 0;
            for (int i = start; i < end; i++) sumSq += audio[i] * audio[i];
            if (sumSq >= 0.004 * 0.004 * (end - start)) return true;
        }
        return false;
    }

    private void OnNewSegments(List<TranscriptSegment> segs, double latency)
    {
        SaveSnapshot(segs, translated: false);
        _onSegments?.Invoke(SessionId, segs, Math.Round(latency, 2));

        if (_settings.TranslateEnToKo) SubmitTranslations(segs);
    }

    private void SubmitTranslations(List<TranscriptSegment> segs)
    {
        foreach (var seg in segs)
        {
            string text = seg.Text.Trim();
            if (_lastTransSubmitted.TryGetValue(seg.Id, out var prev) && prev == text) continue;
            if ((seg.Provisional && text.Length < 20) || !EnToKoTranslator.IsEnglishOnly(text)) continue;
            _lastTransSubmitted[seg.Id] = text;
            // 행당 대기 항목은 하나만 유지하고, 읽기 직전까지 원문을 갱신한다.
            lock (_pending)
            {
                if (!_pending.ContainsKey(seg.Id)) _translationQueue.Writer.TryWrite(seg.Id);
                _pending[seg.Id] = text;
            }
        }
    }

    private async Task TranslateLoopAsync(CancellationToken ct)
    {
        if (_settings.TranslationModel == EnToKoTranslator.DefaultModelKey)
            _translator.PrepareQuickMt(ct);
        await foreach (int id in _translationQueue.Reader.ReadAllAsync(ct))
        {
            string text;
            lock (_pending)
            {
                text = _pending[id];
                _pending.Remove(id);
            }
            try
            {
                string ko = _translator.TranslateOne(text, _settings.TranslationModel, ct);
                if (!string.IsNullOrEmpty(ko) && _merger.ApplyTranslation(id, text, ko))
                {
                    var updated = _merger.GetSegments();
                    SaveSnapshot(updated, translated: true);
                    _onSegments?.Invoke(SessionId, updated, 0.0);
                }
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                _onError?.Invoke(SessionId, $"실시간 번역 오류: {ex.Message}");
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
                TranslationRequested = _settings.TranslateEnToKo,
                TranslationModel = _settings.TranslateEnToKo ? _settings.TranslationModel : null
            };
            _storage.SaveLiveTranscript(SessionId, doc, translated);
        }
        catch (Exception ex) { _onError?.Invoke(SessionId, $"실시간 자막 저장 실패: {ex.Message}"); }
    }
}
