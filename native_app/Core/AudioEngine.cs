using System.Diagnostics;
using System.IO;
using NAudio.CoreAudioApi;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace VoiceWriterNative.Core;

public static class AudioDevices
{
    public static (List<AudioDeviceEntry> Mics, List<AudioDeviceEntry> Systems) ListWasapiDevices()
    {
        var mics = new List<AudioDeviceEntry>();
        var systems = new List<AudioDeviceEntry>();
        try
        {
            using var enumerator = new MMDeviceEnumerator();
            string? defaultMicId = null;
            string? defaultOutId = null;
            try { defaultMicId = enumerator.GetDefaultAudioEndpoint(DataFlow.Capture, Role.Console).ID; } catch { }
            try { defaultOutId = enumerator.GetDefaultAudioEndpoint(DataFlow.Render, Role.Console).ID; } catch { }

            foreach (var dev in enumerator.EnumerateAudioEndPoints(DataFlow.Capture, DeviceState.Active))
            {
                var fmt = dev.AudioClient.MixFormat;
                mics.Add(new AudioDeviceEntry
                {
                    Id = dev.ID,
                    Name = dev.FriendlyName,
                    Kind = "microphone",
                    IsDefault = dev.ID == defaultMicId,
                    SampleRate = fmt.SampleRate,
                    Channels = Math.Clamp(fmt.Channels, 1, 2)
                });
            }

            foreach (var dev in enumerator.EnumerateAudioEndPoints(DataFlow.Render, DeviceState.Active))
            {
                var fmt = dev.AudioClient.MixFormat;
                systems.Add(new AudioDeviceEntry
                {
                    Id = dev.ID,
                    Name = dev.FriendlyName,
                    Kind = "system",
                    IsDefault = dev.ID == defaultOutId,
                    SampleRate = fmt.SampleRate,
                    Channels = Math.Clamp(fmt.Channels, 1, 2)
                });
            }
        }
        catch { }

        mics.Sort((a, b) => a.IsDefault != b.IsDefault ? (a.IsDefault ? -1 : 1) : string.Compare(a.Name, b.Name, StringComparison.OrdinalIgnoreCase));
        systems.Sort((a, b) => a.IsDefault != b.IsDefault ? (a.IsDefault ? -1 : 1) : string.Compare(a.Name, b.Name, StringComparison.OrdinalIgnoreCase));
        return (mics, systems);
    }

    public static (double Dbfs, double Norm) ComputePcm16Level(byte[] pcm16, int count)
    {
        if (count < 2) return (-60.0, 0.0);
        int samples = count / 2;
        double sumSq = 0;
        for (int i = 0; i < samples; i++)
        {
            short s = BitConverter.ToInt16(pcm16, i * 2);
            sumSq += (double)s * s;
        }
        double rms = Math.Sqrt(sumSq / samples);
        if (rms <= 1e-9) return (-60.0, 0.0);
        double dbfs = 20.0 * Math.Log10(rms / 32768.0);
        double clamped = Math.Clamp(dbfs, -60.0, 0.0);
        double norm = (clamped + 60.0) / 60.0;
        return (dbfs, Math.Clamp(norm, 0.0, 1.0));
    }

    public static (string Status, double Level) ClassifyInputLevel(bool isRecording, bool isPaused, bool enabled, double? lastAgeSec, double normLevel)
    {
        if (!isRecording) return ("녹음 시작 후 입력 표시", 0.0);
        if (!enabled) return ("꺼짐", 0.0);
        if (isPaused) return ("일시정지", 0.0);
        if (lastAgeSec is null || lastAgeSec.Value > 0.5) return ("입력 신호 대기", 0.0);
        if (normLevel < 0.1) return ("입력 낮음 · 무음", Math.Clamp(normLevel, 0.0, 1.0));
        return ("● 입력 감지", Math.Clamp(normLevel, 0.0, 1.0));
    }

    /// <summary>
    /// WAV/MP3/M4A/FLAC/OGG/MP4/WebM 파일을 16kHz 모노 float32(-1~1) 배열로 디코딩한다 (Windows MediaFoundation 내장).
    /// </summary>
    public static (float[] Samples, double DurationSec) LoadAudio16kMono(string filePath)
    {
        if (!File.Exists(filePath) || new FileInfo(filePath).Length == 0)
            return (Array.Empty<float>(), 0.0);

        using WaveStream reader = Path.GetExtension(filePath).Equals(".wav", StringComparison.OrdinalIgnoreCase)
            ? new WaveFileReader(filePath)
            : new MediaFoundationReader(filePath);

        ISampleProvider provider = reader.ToSampleProvider();
        if (provider.WaveFormat.Channels > 1)
            provider = new StereoToMonoSampleProvider(provider);
        if (provider.WaveFormat.SampleRate != 16000)
            provider = new WdlResamplingSampleProvider(provider, 16000);

        var chunks = new List<float>();
        var buf = new float[16000];
        int read;
        while ((read = provider.Read(buf, 0, buf.Length)) > 0)
        {
            for (int i = 0; i < read; i++) chunks.Add(buf[i]);
        }
        var arr = chunks.ToArray();
        return (arr, arr.Length / 16000.0);
    }

    public static float[] Pcm16ToFloat16kMono(byte[] pcm16, int count, int sampleRate, int channels)
    {
        if (count < 2) return Array.Empty<float>();
        int frameBytes = channels * 2;
        int frames = count / frameBytes;
        if (frames == 0) return Array.Empty<float>();

        var mono = new float[frames];
        for (int i = 0; i < frames; i++)
        {
            float sum = 0;
            for (int c = 0; c < channels; c++)
                sum += BitConverter.ToInt16(pcm16, i * frameBytes + c * 2) / 32768f;
            mono[i] = sum / channels;
        }
        if (sampleRate == 16000) return mono;

        // 선형 보간 고속 리샘플링 (실시간 청크용)
        int outLen = Math.Max(1, (int)Math.Round(frames * (16000.0 / sampleRate)));
        var resampled = new float[outLen];
        double ratio = (double)(frames - 1) / Math.Max(1, outLen - 1);
        for (int i = 0; i < outLen; i++)
        {
            double pos = i * ratio;
            int idx = (int)pos;
            double frac = pos - idx;
            float a = mono[Math.Min(idx, frames - 1)];
            float b = mono[Math.Min(idx + 1, frames - 1)];
            resampled[i] = (float)(a + (b - a) * frac);
        }
        return resampled;
    }
}

public sealed class AudioRecorder : IDisposable
{
    private sealed class TrackState
    {
        public required string Source;
        public required AudioDeviceEntry Device;
        public required string WavFileName;
        public required int SampleRate;
        public required int Channels;
        public double OffsetSec;
        public long FramesWritten;
        public long LastReceivedTick;
        public double LastNorm;
        public IWaveIn? Capture;
        public WaveFileWriter? Writer;
        public readonly object Lock = new();
    }

    public string SessionId { get; }
    public string SessionDir { get; }
    private readonly AudioDeviceEntry? _micDev;
    private readonly AudioDeviceEntry? _sysDev;
    private readonly Action<string, float[], double>? _onFloat16kChunk;
    private readonly Action<string, string>? _onError;

    private readonly Dictionary<string, TrackState> _tracks = new();
    private readonly Stopwatch _sw = new();
    private readonly object _stateLock = new();
    private double _pausedTotalSec;
    private double? _pauseStartedSec;
    private volatile bool _isRecording;
    private volatile bool _isPaused;
    private bool _errorReported;

    public bool IsRecording => _isRecording;
    public bool IsPaused => _isPaused;

    public double ElapsedSeconds
    {
        get
        {
            double raw = _sw.Elapsed.TotalSeconds;
            double paused = _pausedTotalSec;
            if (_isPaused && _pauseStartedSec.HasValue)
                paused += Math.Max(0.0, raw - _pauseStartedSec.Value);
            return Math.Max(0.0, raw - paused);
        }
    }

    public AudioRecorder(
        string sessionId,
        string sessionDir,
        AudioDeviceEntry? micDevice,
        AudioDeviceEntry? systemDevice,
        Action<string, float[], double>? onFloat16kChunk = null,
        Action<string, string>? onError = null)
    {
        SessionId = sessionId;
        SessionDir = sessionDir;
        _micDev = micDevice;
        _sysDev = systemDevice;
        _onFloat16kChunk = onFloat16kChunk;
        _onError = onError;
    }

    public void Start()
    {
        if (_micDev is null && _sysDev is null)
            throw new InvalidOperationException("최소 한 개의 입력 장치가 필요합니다.");

        Directory.CreateDirectory(SessionDir);
        using var enumerator = new MMDeviceEnumerator();
        _sw.Restart();
        _isRecording = true;

        try
        {
            if (_micDev is not null)
            {
                var mm = enumerator.GetDevice(_micDev.Id);
                var cap = new WasapiCapture(mm);
                SetupTrack("microphone", _micDev, "microphone.wav", cap);
            }
            if (_sysDev is not null)
            {
                var mm = enumerator.GetDevice(_sysDev.Id);
                var cap = new WasapiLoopbackCapture(mm);
                SetupTrack("system", _sysDev, "system.wav", cap);
            }

            foreach (var st in _tracks.Values)
                st.Capture?.StartRecording();
        }
        catch
        {
            Stop();
            throw;
        }
    }

    private void SetupTrack(string source, AudioDeviceEntry dev, string wavName, IWaveIn capture)
    {
        var fmt = capture.WaveFormat;
        int sr = fmt.SampleRate;
        int ch = Math.Clamp(fmt.Channels, 1, 2);
        var outFmt = new WaveFormat(sr, 16, ch); // PCM 16-bit WAV (명세서 4.2)
        var writer = new WaveFileWriter(Path.Combine(SessionDir, wavName), outFmt);

        var st = new TrackState
        {
            Source = source,
            Device = dev,
            WavFileName = wavName,
            SampleRate = sr,
            Channels = ch,
            OffsetSec = Math.Round(_sw.Elapsed.TotalSeconds, 4),
            Capture = capture,
            Writer = writer
        };

        capture.DataAvailable += (_, e) =>
        {
            if (!_isRecording || _isPaused || e.BytesRecorded <= 0) return;
            try
            {
                var pcm16 = ConvertToPcm16(e.Buffer, e.BytesRecorded, fmt, ch);
                var (_, norm) = AudioDevices.ComputePcm16Level(pcm16, pcm16.Length);
                double activeElapsed = ElapsedSeconds;
                int framesInChunk = pcm16.Length / (ch * 2);

                lock (st.Lock)
                {
                    if (st.Writer is not null)
                    {
                        if (source == "system")
                        {
                            long expected = (long)(Math.Max(0.0, activeElapsed - st.OffsetSec) * st.SampleRate);
                            long gap = expected - (st.FramesWritten + framesInChunk);
                            if (gap > st.SampleRate / 4)
                            {
                                WriteSilenceLocked(st, gap);
                            }
                        }
                        st.Writer.Write(pcm16, 0, pcm16.Length);
                        st.FramesWritten += framesInChunk;
                    }
                    st.LastReceivedTick = Environment.TickCount64;
                    st.LastNorm = norm;
                }

                if (_onFloat16kChunk is not null)
                {
                    var f16 = AudioDevices.Pcm16ToFloat16kMono(pcm16, pcm16.Length, sr, ch);
                    if (f16.Length > 0) _onFloat16kChunk(source, f16, activeElapsed);
                }
            }
            catch (Exception ex)
            {
                ReportError($"{source} 오디오 기록 오류: {ex.Message}");
            }
        };

        capture.RecordingStopped += (_, e) =>
        {
            if (e.Exception is not null && _isRecording)
                ReportError($"{dev.Name} 장치 중단 오류: {e.Exception.Message}");
        };

        _tracks[source] = st;
    }

    private static byte[] ConvertToPcm16(byte[] src, int bytesRecorded, WaveFormat srcFmt, int targetChannels)
    {
        int srcCh = srcFmt.Channels;
        if (srcFmt.Encoding == WaveFormatEncoding.IeeeFloat)
        {
            int frames = bytesRecorded / (srcCh * 4);
            var dst = new byte[frames * targetChannels * 2];
            for (int f = 0; f < frames; f++)
            {
                for (int c = 0; c < targetChannels; c++)
                {
                    int sc = Math.Min(c, srcCh - 1);
                    float sample = BitConverter.ToSingle(src, (f * srcCh + sc) * 4);
                    short s16 = (short)Math.Clamp((int)Math.Round(sample * 32767f), short.MinValue, short.MaxValue);
                    int off = (f * targetChannels + c) * 2;
                    dst[off] = (byte)(s16 & 0xFF);
                    dst[off + 1] = (byte)((s16 >> 8) & 0xFF);
                }
            }
            return dst;
        }
        // 이미 PCM 16-bit인 경우
        if (srcFmt.BitsPerSample == 16 && srcCh == targetChannels)
        {
            var copy = new byte[bytesRecorded];
            Buffer.BlockCopy(src, 0, copy, 0, bytesRecorded);
            return copy;
        }
        // 기타 PCM 비트 깊이 폴백
        int frames2 = bytesRecorded / Math.Max(1, srcFmt.BlockAlign);
        var dst2 = new byte[frames2 * targetChannels * 2];
        int bps = Math.Max(1, srcFmt.BitsPerSample / 8);
        for (int f = 0; f < frames2; f++)
        {
            for (int c = 0; c < targetChannels; c++)
            {
                int sc = Math.Min(c, srcCh - 1);
                int idx = f * srcFmt.BlockAlign + sc * bps;
                short s16 = bps >= 2 && idx + 1 < bytesRecorded ? BitConverter.ToInt16(src, idx) : (short)0;
                int off = (f * targetChannels + c) * 2;
                dst2[off] = (byte)(s16 & 0xFF);
                dst2[off + 1] = (byte)((s16 >> 8) & 0xFF);
            }
        }
        return dst2;
    }

    private static void WriteSilenceLocked(TrackState st, long frames)
    {
        if (st.Writer is null || frames <= 0) return;
        int chunkFrames = st.SampleRate;
        var zero = new byte[chunkFrames * st.Channels * 2];
        while (frames > 0)
        {
            int n = (int)Math.Min(frames, chunkFrames);
            st.Writer.Write(zero, 0, n * st.Channels * 2);
            st.FramesWritten += n;
            frames -= n;
        }
    }

    public void Pause()
    {
        lock (_stateLock)
        {
            if (!_isRecording || _isPaused) return;
            _isPaused = true;
            _pauseStartedSec = _sw.Elapsed.TotalSeconds;
        }
    }

    public void Resume()
    {
        lock (_stateLock)
        {
            if (!_isRecording || !_isPaused) return;
            if (_pauseStartedSec.HasValue)
                _pausedTotalSec += Math.Max(0.0, _sw.Elapsed.TotalSeconds - _pauseStartedSec.Value);
            _pauseStartedSec = null;
            _isPaused = false;
        }
    }

    public (string Status, double Level) GetInputStatus(string source, bool enabled)
    {
        if (!_isRecording) return AudioDevices.ClassifyInputLevel(false, false, enabled, null, 0.0);
        if (!enabled || !_tracks.TryGetValue(source, out var st))
            return AudioDevices.ClassifyInputLevel(true, _isPaused, false, null, 0.0);

        long lastTick;
        double norm;
        lock (st.Lock)
        {
            lastTick = st.LastReceivedTick;
            norm = st.LastNorm;
        }
        double? age = lastTick > 0 ? (Environment.TickCount64 - lastTick) / 1000.0 : null;
        return AudioDevices.ClassifyInputLevel(true, _isPaused, true, age, norm);
    }

    public (double DurationSec, List<TrackMeta> Tracks) Stop()
    {
        lock (_stateLock)
        {
            if (_isPaused && _pauseStartedSec.HasValue)
            {
                _pausedTotalSec += Math.Max(0.0, _sw.Elapsed.TotalSeconds - _pauseStartedSec.Value);
                _pauseStartedSec = null;
                _isPaused = false;
            }
        }
        _isRecording = false;
        _sw.Stop();
        double duration = ElapsedSeconds;
        var metas = new List<TrackMeta>();

        foreach (var st in _tracks.Values)
        {
            try { st.Capture?.StopRecording(); } catch { }
            try { st.Capture?.Dispose(); } catch { }
            st.Capture = null;

            lock (st.Lock)
            {
                if (st.Writer is not null)
                {
                    try
                    {
                        if (st.Source == "system")
                        {
                            long target = Math.Max((long)Math.Round(Math.Max(0.0, duration - st.OffsetSec) * st.SampleRate), st.SampleRate / 10);
                            if (target > st.FramesWritten) WriteSilenceLocked(st, target - st.FramesWritten);
                        }
                        st.Writer.Flush();
                        st.Writer.Dispose();
                    }
                    catch { }
                    st.Writer = null;
                }
            }

            metas.Add(new TrackMeta
            {
                Source = st.Source,
                File = st.WavFileName,
                Offset = st.OffsetSec,
                Device = st.Device.Name,
                Rate = st.SampleRate,
                Channels = st.Channels,
                Frames = st.FramesWritten
            });
        }

        _tracks.Clear();
        return (Math.Round(duration, 3), metas);
    }

    private void ReportError(string msg)
    {
        lock (_stateLock)
        {
            if (_errorReported) return;
            _errorReported = true;
        }
        _onError?.Invoke(SessionId, msg);
    }

    public void Dispose()
    {
        if (_isRecording) Stop();
    }
}
