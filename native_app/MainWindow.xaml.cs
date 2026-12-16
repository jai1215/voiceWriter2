using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Threading;
using Microsoft.Win32;
using VoiceWriterNative.Core;

namespace VoiceWriterNative;

public partial class MainWindow : Window
{
    public sealed class ComboItem
    {
        public required string Value { get; init; }
        public required string Label { get; init; }
        public bool IsEnabled { get; init; } = true;
        public override string ToString() => Label;
    }

    public sealed class TranscriptRowVm : INotifyPropertyChanged
    {
        private TranscriptSegment _segment = new();
        public TranscriptSegment Segment => _segment;

        private string _startTimeText = "";
        public string StartTimeText { get => _startTimeText; private set { if (_startTimeText != value) { _startTimeText = value; Changed(nameof(StartTimeText)); } } }

        private string _stableText = "";
        public string StableText { get => _stableText; private set { if (_stableText != value) { _stableText = value; Changed(nameof(StableText)); } } }

        private string _unstableText = "";
        public string UnstableText { get => _unstableText; private set { if (_unstableText != value) { _unstableText = value; Changed(nameof(UnstableText)); } } }

        private string _translationText = "";
        public string TranslationText => _translationText;
        public bool HasTranslation => _translationText.Length > 0;
        public Visibility TranslationVisibility => HasTranslation ? Visibility.Visible : Visibility.Collapsed;

        public bool IsLatest { get; private set; }

        public TranscriptRowVm(TranscriptSegment seg, bool latest) => UpdateFrom(seg, latest);

        public void UpdateFrom(TranscriptSegment seg, bool latest)
        {
            _segment = seg;
            StartTimeText = SessionStorage.FormatTimestamp(seg.Start);
            if (IsLatest != latest)
            {
                IsLatest = latest;
                Changed(nameof(IsLatest));
            }
            var t = seg.Text ?? "";
            if (!seg.Provisional)
            {
                StableText = t;
                UnstableText = "";
            }
            else
            {
                int cut = Math.Clamp(seg.StableLen, 0, t.Length);
                StableText = t[..cut];
                UnstableText = t[cut..];
            }
            // 새 원문에 이전 번역이 붙어 있으면 최신 번역이 도착할 때까지 원문만 표시한다.
            string translation = !string.IsNullOrEmpty(seg.TranslationSource) && seg.TranslationSource.Trim() != t.Trim()
                ? "" : seg.Translation?.Trim() ?? "";
            if (_translationText != translation)
            {
                _translationText = translation;
                Changed(nameof(TranslationText));
                Changed(nameof(HasTranslation));
                Changed(nameof(TranslationVisibility));
            }
        }

        public event PropertyChangedEventHandler? PropertyChanged;
        private void Changed(string name) => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
    }

    public sealed class SessionRowVm : INotifyPropertyChanged
    {
        public required string SessionId { get; init; }
        public double DurationSec { get; set; }

        private string _titleText = "";
        public string TitleText { get => _titleText; set { _titleText = value; Changed(nameof(TitleText)); } }

        private string _convertButtonText = "변환하기";
        public string ConvertButtonText { get => _convertButtonText; set { _convertButtonText = value; Changed(nameof(ConvertButtonText)); } }

        private bool _canConvert = true;
        public bool CanConvert { get => _canConvert; set { _canConvert = value; Changed(nameof(CanConvert)); } }

        private Visibility _progressVisibility = Visibility.Collapsed;
        public Visibility ProgressVisibility { get => _progressVisibility; set { _progressVisibility = value; Changed(nameof(ProgressVisibility)); } }

        private int _progressPercent;
        public int ProgressPercent { get => _progressPercent; set { _progressPercent = value; Changed(nameof(ProgressPercent)); } }

        private string _etaText = "";
        public string EtaText { get => _etaText; set { _etaText = value; Changed(nameof(EtaText)); } }

        public event PropertyChangedEventHandler? PropertyChanged;
        private void Changed(string name) => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
    }

    private readonly AppPaths _paths;
    private readonly SessionStorage _storage;
    private readonly ModelManager _models;
    private readonly JobQueue _jobs;
    private readonly DispatcherTimer _meterTimer;

    private List<AudioDeviceEntry> _mics = new();
    private List<AudioDeviceEntry> _systems = new();
    private AudioRecorder? _recorder;
    private string? _recordingSessionId;
    private bool _recordingTransition;
    private readonly Dictionary<string, LivePipeline> _livePipelines = new();

    private string? _viewedSessionId;
    private string _viewedKind = "none";
    private TranscriptDocument? _viewedDoc;

    private readonly ObservableCollection<SessionRowVm> _sessionRows = new();
    private readonly Dictionary<string, SessionRowVm> _sessionRowMap = new();
    private readonly ObservableCollection<TranscriptRowVm> _transcriptRows = new();
    private double _historyWidth = 300;
    private int _captionSize = 20;
    private ModelManagerWindow? _modelDialog;

    public MainWindow()
    {
        InitializeComponent();
        _paths = new AppPaths();
        _paths.EnsureDirectories();
        _storage = new SessionStorage(_paths);
        _models = new ModelManager(_paths);
        _jobs = new JobQueue(_storage, _models, ev => Dispatcher.BeginInvoke(() => OnJobEvent(ev)));

        ListSessions.ItemsSource = _sessionRows;
        GridTranscript.ItemsSource = _transcriptRows;
        SetCaptionSize(_captionSize);

        PopulateSettingCombos();
        RefreshDevices();
        RefreshSessionList();
        SyncUiStates();

        _meterTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(100) };
        _meterTimer.Tick += (_, _) => UpdateAudioMetersAndEta();
        _meterTimer.Start();

        Loaded += (_, _) => WarnIfNoModelsInstalled();
    }

    private void WarnIfNoModelsInstalled()
    {
        bool anyInstalled = _models.ListAllStatuses().Any(s => s.Installed);
        if (!anyInstalled)
        {
            var r = MessageBox.Show(
                this,
                "설치된 음성 인식 모델이 없습니다.\n상단 [모델 관리]에서 사용할 모델을 먼저 다운로드해 주세요.\n\n지금 모델 관리 창을 여시겠습니까?",
                "모델 미설치 안내",
                MessageBoxButton.YesNo,
                MessageBoxImage.Warning);
            if (r == MessageBoxResult.Yes)
                BtnModelManager_Click(this, new RoutedEventArgs());
        }
    }

    private void RefreshModelCombos()
    {
        var prevLive = GetComboValue(CmbLiveModel, "moonshine-v2-medium");
        var prevFinal = GetComboValue(CmbFinalModel, "ggml-small");

        var liveDefs = new (string Key, string Name)[]
        {
            ("moonshine-v2-medium", "Moonshine Base (영어 전용 · 기본)"),
            ("sensevoice", "SenseVoice (다국어 · 초고속)"),
            ("parakeet-tdt-v3", "Parakeet TDT v3 (0.6B · 최신)"),
            ("zipformer-ko", "한국어 Zipformer (0.5초 스트리밍)"),
            ("ggml-tiny", "Whisper tiny (다국어 · 경량)"),
            ("ggml-base", "Whisper base (Vulkan GPU)"),
            ("ggml-small", "Whisper small (Vulkan GPU)"),
            ("ggml-large-v3-turbo", "Whisper large-v3-turbo")
        };

        var liveItems = liveDefs.Select(d =>
        {
            bool ready = _models.IsModelReady(d.Key);
            return new ComboItem
            {
                Value = d.Key,
                Label = ready ? d.Name : $"[미설치] {d.Name}",
                IsEnabled = ready
            };
        }).ToList();

        CmbLiveModel.ItemsSource = liveItems;
        var selLive = liveItems.FirstOrDefault(i => i.Value == prevLive && i.IsEnabled)
                   ?? liveItems.FirstOrDefault(i => i.IsEnabled);
        CmbLiveModel.SelectedItem = selLive;

        var finalDefs = new (string Key, string Name)[]
        {
            ("ggml-base", "Whisper base"),
            ("ggml-small", "Whisper small (기본)"),
            ("ggml-medium", "Whisper medium"),
            ("ggml-large-v3-turbo", "Whisper large-v3-turbo"),
            ("ggml-large-v3", "Whisper large-v3"),
            ("parakeet-tdt-v3", "Parakeet TDT v3 (초고속)")
        };

        var finalItems = finalDefs.Select(d =>
        {
            bool ready = _models.IsModelReady(d.Key);
            return new ComboItem
            {
                Value = d.Key,
                Label = ready ? d.Name : $"[미설치] {d.Name}",
                IsEnabled = ready
            };
        }).ToList();

        CmbFinalModel.ItemsSource = finalItems;
        var selFinal = finalItems.FirstOrDefault(i => i.Value == prevFinal && i.IsEnabled)
                    ?? finalItems.FirstOrDefault(i => i.IsEnabled);
        CmbFinalModel.SelectedItem = selFinal;

        var prevTrans = GetComboValue(CmbTranslationModel, "quickmt-en-ko");
        var transDefs = new (string Key, string Name)[]
        {
            ("quickmt-en-ko", "QuickMT En→Ko (경량 · 고속 추천)"),
            ("nllb-200-en-ko", "NLLB-200 600M En→Ko (오프라인 ONNX)")
        };
        var transItems = transDefs.Select(d =>
        {
            bool ready = _models.IsModelReady(d.Key);
            return new ComboItem
            {
                Value = d.Key,
                Label = ready ? d.Name : $"[미설치] {d.Name}",
                IsEnabled = ready
            };
        }).ToList();
        CmbTranslationModel.ItemsSource = transItems;
        CmbTranslationModel.SelectedItem = transItems.FirstOrDefault(i => i.Value == prevTrans && i.IsEnabled)
                                        ?? transItems.FirstOrDefault(i => i.IsEnabled);
    }

    private void PopulateSettingCombos()
    {
        CmbInput.ItemsSource = new[]
        {
            new ComboItem { Value = "both", Label = "마이크 + PC 소리" },
            new ComboItem { Value = "system", Label = "PC 소리만" },
            new ComboItem { Value = "microphone", Label = "마이크만" }
        };
        SelectCombo(CmbInput, "both");

        CmbLanguage.ItemsSource = new[]
        {
            new ComboItem { Value = "auto", Label = "자동 감지" },
            new ComboItem { Value = "ko", Label = "한국어" },
            new ComboItem { Value = "en", Label = "English" }
        };
        SelectCombo(CmbLanguage, "auto");

        CmbLiveInterval.ItemsSource = new[]
        {
            new ComboItem { Value = "0.5", Label = "0.5초" },
            new ComboItem { Value = "1.0", Label = "1초" },
            new ComboItem { Value = "2.0", Label = "2초" },
            new ComboItem { Value = "3.0", Label = "3초" },
            new ComboItem { Value = "4.0", Label = "4초" }
        };
        SelectCombo(CmbLiveInterval, "2.0");

        RefreshModelCombos();

        CmbSpeakers.ItemsSource = new[]
        {
            new ComboItem { Value = "auto", Label = "자동" },
            new ComboItem { Value = "none", Label = "분리 안 함" },
            new ComboItem { Value = "1", Label = "1" },
            new ComboItem { Value = "2", Label = "2" },
            new ComboItem { Value = "3", Label = "3" },
            new ComboItem { Value = "4", Label = "4" },
            new ComboItem { Value = "5", Label = "5" },
            new ComboItem { Value = "6", Label = "6" },
            new ComboItem { Value = "8", Label = "8" }
        };
        SelectCombo(CmbSpeakers, "auto");

        CmbCompute.ItemsSource = new[]
        {
            new ComboItem { Value = "auto", Label = "자동 (GPU 우선)" },
            new ComboItem { Value = "gpu", Label = "GPU (Vulkan)" },
            new ComboItem { Value = "cpu", Label = "CPU" }
        };
        SelectCombo(CmbCompute, "auto");
    }

    private static void SelectCombo(ComboBox cmb, string value)
    {
        if (cmb.ItemsSource is IEnumerable<ComboItem> items)
        {
            foreach (var it in items)
                if (it.Value == value) { cmb.SelectedItem = it; return; }
        }
    }

    private static string GetComboValue(ComboBox cmb, string fallback) =>
        (cmb.SelectedItem as ComboItem)?.Value ?? fallback;

    private bool MicEnabled => GetComboValue(CmbInput, "both") != "system";
    private bool SystemEnabled => GetComboValue(CmbInput, "both") != "microphone";

    private AppSettings CollectSettings()
    {
        var mic = CmbMic.SelectedItem as AudioDeviceEntry;
        var sys = CmbSys.SelectedItem as AudioDeviceEntry;
        return new AppSettings
        {
            MicEnabled = MicEnabled,
            MicDeviceId = mic?.Id ?? "",
            MicDeviceName = mic?.Name ?? "",
            SystemEnabled = SystemEnabled,
            SystemDeviceId = sys?.Id ?? "",
            SystemDeviceName = sys?.Name ?? "",
            Language = GetComboValue(CmbLanguage, "auto"),
            LiveEnabled = ChkLive.IsChecked == true,
            LiveModel = GetComboValue(CmbLiveModel, "moonshine-v2-medium"),
            LiveIntervalSec = double.TryParse(GetComboValue(CmbLiveInterval, "2.0"), out var iv) ? iv : 2.0,
            TranscribeOnStop = ChkTranscribeOnStop.IsChecked == true,
            FinalModel = GetComboValue(CmbFinalModel, "ggml-small"),
            SpeakerCount = GetComboValue(CmbSpeakers, "auto"),
            SttCompute = GetComboValue(CmbCompute, "auto"),
            DiarizationCompute = GetComboValue(CmbCompute, "auto"),
            TranslateEnToKo = ChkTranslate.IsChecked == true,
            TranslationModel = GetComboValue(CmbTranslationModel, "quickmt-en-ko"),
            ExcludeTimestampsOnExport = ChkExcludeTime.IsChecked == true
        };
    }

    private void RefreshDevices()
    {
        var prevMic = (CmbMic.SelectedItem as AudioDeviceEntry)?.Id;
        var prevSys = (CmbSys.SelectedItem as AudioDeviceEntry)?.Id;
        (_mics, _systems) = AudioDevices.ListWasapiDevices();

        CmbMic.ItemsSource = _mics;
        CmbMic.SelectedItem = _mics.FirstOrDefault(d => d.Id == prevMic) ?? _mics.FirstOrDefault();

        CmbSys.ItemsSource = _systems;
        CmbSys.SelectedItem = _systems.FirstOrDefault(d => d.Id == prevSys) ?? _systems.FirstOrDefault();
    }

    private void BtnRefreshDevices_Click(object sender, RoutedEventArgs e) => RefreshDevices();

    private void BtnToggleSettings_Click(object sender, RoutedEventArgs e)
    {
        bool show = PanelSettings.Visibility != Visibility.Visible;
        PanelSettings.Visibility = show ? Visibility.Visible : Visibility.Collapsed;
        BtnToggleSettings.Content = show ? "설정 ▴" : "설정 ▾";
    }

    private void BtnHistory_Click(object sender, RoutedEventArgs e)
    {
        bool open = HistoryPane.Visibility == Visibility.Collapsed;
        if (!open) _historyWidth = HistoryColumn.ActualWidth;
        HistoryColumn.MinWidth = open ? 260 : 0;
        HistoryColumn.Width = new GridLength(open ? Math.Min(_historyWidth, ActualWidth * 0.5) : 0);
        SplitColumn.Width = new GridLength(open ? 8 : 0);
        HistoryPane.Visibility = open ? Visibility.Visible : Visibility.Collapsed;
        BtnHistory.Content = open ? "☰  목록 접기" : "☰  대화 목록";
    }

    private void BtnFont_Click(object sender, RoutedEventArgs e) =>
        SetCaptionSize(_captionSize + (sender == BtnLarger ? 2 : -2));

    private void SetCaptionSize(int size)
    {
        _captionSize = Math.Clamp(size, 14, 30);
        GridTranscript.Resources["CurrentSize"] = (double)_captionSize;
        GridTranscript.Resources["HistorySize"] = Math.Max(13.0, _captionSize - 4);
        GridTranscript.Resources["SourceSize"] = Math.Max(12.0, _captionSize - 6);
        TxtSize.Text = $"{_captionSize}px";
        BtnSmaller.IsEnabled = _captionSize > 14;
        BtnLarger.IsEnabled = _captionSize < 30;
    }

    private void Transcript_ScrollChanged(object sender, ScrollChangedEventArgs e)
    {
        if (e.OriginalSource is not ScrollViewer viewer) return;
        double remaining = viewer.ScrollableHeight - viewer.VerticalOffset;
        // 창 폭, 글꼴, 원문 표시가 바뀌어 줄 수가 늘어도 읽던 위치를 지킨다.
        double oldRemaining = remaining - e.ExtentHeightChange + e.ViewportHeightChange + e.VerticalChange;
        if (remaining > 4 && oldRemaining <= 4 && e.ExtentHeightChange > e.ViewportHeightChange)
        {
            viewer.ScrollToEnd();
            return;
        }
        BtnLatest.Visibility = remaining > 4 ? Visibility.Visible : Visibility.Collapsed;
    }

    private void BtnLatest_Click(object sender, RoutedEventArgs e) =>
        FindVisualChild<ScrollViewer>(GridTranscript)?.ScrollToEnd();

    private void ChkTranslate_Changed(object sender, RoutedEventArgs e)
    {
        if (ChkTranslate.IsChecked == true)
        {
            var transKey = GetComboValue(CmbTranslationModel, "quickmt-en-ko");
            if (!_models.IsModelReady(transKey))
            {
                ChkTranslate.IsChecked = false;
                var r = MessageBox.Show(
                    this,
                    "설치된 오프라인 번역 모델이 없습니다.\n[모델 관리]에서 QuickMT En→Ko 또는 NLLB-200 En→Ko 모델을 먼저 설치해 주세요.\n\n지금 모델 관리 창을 여시겠습니까?",
                    "번역 모델 미설치",
                    MessageBoxButton.YesNo,
                    MessageBoxImage.Warning);
                if (r == MessageBoxResult.Yes)
                    BtnModelManager_Click(this, new RoutedEventArgs());
                return;
            }
            SelectCombo(CmbLanguage, "en");
            if (GetComboValue(CmbLiveModel, "") == "zipformer-ko")
            {
                var english = CmbLiveModel.Items.OfType<ComboItem>()
                    .FirstOrDefault(item => item.IsEnabled && item.Value != "zipformer-ko");
                if (english is not null)
                {
                    CmbLiveModel.SelectedItem = english;
                    SelectCombo(CmbLiveInterval, "1.0");
                }
            }
        }
    }

    private void CmbLiveModel_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        bool isZip = GetComboValue(CmbLiveModel, "") == "zipformer-ko";
        if (isZip) SelectCombo(CmbLiveInterval, "0.5");
        if (CmbLiveInterval is not null)
            CmbLiveInterval.IsEnabled = !isZip && _recorder is null;
    }

    // ------------------------------------------------------------------
    // 녹음 시작 / 일시정지 / 종료 · 저장
    // ------------------------------------------------------------------
    private void BtnRecord_Click(object sender, RoutedEventArgs e)
    {
        if (_recorder is not null || _recordingTransition) return;
        var settings = CollectSettings();
        var micDev = settings.MicEnabled ? CmbMic.SelectedItem as AudioDeviceEntry : null;
        var sysDev = settings.SystemEnabled ? CmbSys.SelectedItem as AudioDeviceEntry : null;

        if (!settings.MicEnabled && !settings.SystemEnabled)
        {
            MessageBox.Show(this, "최소 한 개의 입력(마이크 또는 PC 소리)을 켜야 녹음을 시작할 수 있습니다.", "입력 확인", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }
        if (settings.MicEnabled && micDev is null)
        {
            MessageBox.Show(this, "유효한 마이크 장치가 선택되지 않았습니다.", "입력 확인", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }
        if (settings.SystemEnabled && sysDev is null)
        {
            MessageBox.Show(this, "유효한 PC 소리(재생) 장치가 선택되지 않았습니다.", "입력 확인", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }
        if (settings.LiveEnabled && !_models.IsModelReady(settings.LiveModel))
        {
            var r = MessageBox.Show(
                this,
                "설치된 실시간 자막 모델이 없습니다.\n[모델 관리]에서 모델을 먼저 설치하거나, 상세 설정에서 [실시간 자막]을 끄고 원본만 녹음할 수 있습니다.\n\n지금 모델 관리 창을 여시겠습니까?",
                "실시간 모델 미설치",
                MessageBoxButton.YesNo,
                MessageBoxImage.Warning);
            if (r == MessageBoxResult.Yes)
                BtnModelManager_Click(this, new RoutedEventArgs());
            return;
        }
        if (settings.LiveEnabled && settings.LiveModel == "moonshine-v2-medium" && settings.Language == "ko")
        {
            var answer = MessageBox.Show(this, "Moonshine Base는 영어 전용입니다. 한국어 자막에는 Zipformer, SenseVoice 또는 Whisper를 권장합니다.\n현재 설정으로 녹음을 계속할까요?", "모델 확인", MessageBoxButton.YesNo, MessageBoxImage.Warning);
            if (answer != MessageBoxResult.Yes) return;
        }
        if (settings.LiveEnabled && settings.LiveModel == "zipformer-ko" && settings.Language == "en")
        {
            MessageBox.Show(this, "한국어 Zipformer는 영어를 지원하지 않습니다. Moonshine 또는 SenseVoice를 선택하세요.", "모델 확인", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        _recordingTransition = true;
        SyncUiStates();
        try
        {
            var (sid, sdir) = _storage.CreateSession("recording");
            LivePipeline? live = null;
            if (settings.LiveEnabled)
            {
                live = new LivePipeline(
                    sid, _storage, _models, settings,
                    onSegments: (s, segs, lat) => Dispatcher.BeginInvoke(() => OnLiveSegments(s, segs, lat)),
                    onStatus: (s, msg) => Dispatcher.BeginInvoke(() => { if (s == _recordingSessionId) TxtLiveStatus.Text = msg; }),
                    onError: (s, msg) => Dispatcher.BeginInvoke(() => { if (s == _recordingSessionId) TxtLiveStatus.Text = $"⚠ {msg}"; }),
                    onFinalized: s => Dispatcher.BeginInvoke(() => OnLiveFinalized(s))
                );
                _livePipelines[sid] = live;
                live.Start();
            }

            var rec = new AudioRecorder(
                sid, sdir, micDev, sysDev,
                onFloat16kChunk: live is not null ? live.FeedFloat16k : null,
                onError: (s, msg) => Dispatcher.BeginInvoke(() => OnCaptureError(s, msg))
            );
            rec.Start();

            _recorder = rec;
            _recordingSessionId = sid;
            _viewedSessionId = sid;
            _viewedKind = "live";
            _viewedDoc = null;
            TxtCurrentSession.Text = $"녹음 중: {sid}";
            SetTranscriptView(new List<TranscriptSegment>(), settings.TranslateEnToKo, reset: true);
            TxtLiveStatus.Text = settings.LiveEnabled ? "● 녹음 중 · 실시간 자막 준비" : "● 녹음 중";
            TxtLiveLatency.Text = "자막 지연: -";
            RefreshSessionList();
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, $"녹음을 시작하지 못했습니다:\n{ex.Message}", "녹음 오류", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        finally
        {
            _recordingTransition = false;
            SyncUiStates();
        }
    }

    private void BtnPause_Click(object sender, RoutedEventArgs e)
    {
        if (_recorder is null || _recordingTransition) return;
        if (_recorder.IsPaused)
        {
            _recorder.Resume();
            BtnPause.Content = "⏸ 일시정지";
            TxtLiveStatus.Text = "● 녹음 중 (재개됨)";
        }
        else
        {
            _recorder.Pause();
            BtnPause.Content = "▶ 재개";
            TxtLiveStatus.Text = "⏸ 녹음 일시정지";
        }
    }

    private void BtnStop_Click(object sender, RoutedEventArgs e)
    {
        if (_recorder is null || _recordingTransition) return;
        _recordingTransition = true;
        SyncUiStates();

        var rec = _recorder;
        var sid = _recordingSessionId;
        var settings = CollectSettings();
        try
        {
            var (dur, tracks) = rec.Stop();
            _recorder = null;
            _recordingSessionId = null;

            if (!string.IsNullOrEmpty(sid))
            {
                _storage.UpdateSessionStatus(sid, "recorded", dur, tracks);
                if (_livePipelines.TryGetValue(sid, out var live))
                {
                    _jobs.MarkSessionFinalizing(sid);
                    live.StopAsync();
                }
                if (settings.TranscribeOnStop)
                    _jobs.Enqueue("transcribe", sid, settings, $"전체 변환 ({sid})");
            }
            TxtLiveStatus.Text = "녹음 저장 완료 · 대기";
            TxtLiveLatency.Text = "자막 지연: -";
            RefreshSessionList();
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, $"녹음 종료 오류:\n{ex.Message}", "오류", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        finally
        {
            _recordingTransition = false;
            SyncUiStates();
        }
    }

    private void OnCaptureError(string sid, string msg)
    {
        if (sid != _recordingSessionId) return;
        MessageBox.Show(this, $"녹음 중 오류가 발생하여 중단합니다:\n{msg}", "녹음 중단", MessageBoxButton.OK, MessageBoxImage.Warning);
        BtnStop_Click(this, new RoutedEventArgs());
    }

    // ------------------------------------------------------------------
    // 음량 미터 & 기록 목록 인라인 ETA 실시간 갱신
    // ------------------------------------------------------------------
    private void UpdateAudioMetersAndEta()
    {
        if (_recorder is not null && _recorder.IsRecording)
        {
            TxtTimer.Text = SessionStorage.FormatDurationHms(_recorder.ElapsedSeconds);
            var (mTxt, mLv) = _recorder.GetInputStatus("microphone", MicEnabled);
            var (sTxt, sLv) = _recorder.GetInputStatus("system", SystemEnabled);
            TxtMicStatus.Text = mTxt;
            BarMic.Value = mLv * 100.0;
            TxtSysStatus.Text = sTxt;
            BarSys.Value = sLv * 100.0;
        }
        else
        {
            TxtMicStatus.Text = "녹음 시작 후 입력 표시";
            BarMic.Value = 0;
            TxtSysStatus.Text = "녹음 시작 후 입력 표시";
            BarSys.Value = 0;
        }

        UpdateInlineProgressAndEta();
    }

    private double EstimateSessionSeconds(string sid)
    {
        double dur = _sessionRowMap.TryGetValue(sid, out var vm) ? Math.Max(4.0, vm.DurationSec) : 15.0;
        return Math.Max(5.0, dur * 0.35);
    }

    private void UpdateInlineProgressAndEta()
    {
        var cur = _jobs.CurrentJob;
        double activeRem = 0.0;
        if (cur is not null && !string.IsNullOrEmpty(cur.SessionId) && _sessionRowMap.TryGetValue(cur.SessionId, out var activeVm))
        {
            int pct = _jobs.CurrentPercent;
            double elapsed = Math.Max(0.1, _jobs.CurrentElapsedSeconds);
            activeRem = pct >= 5
                ? Math.Max(1.0, elapsed * (100.0 - pct) / pct)
                : Math.Max(1.0, EstimateSessionSeconds(cur.SessionId) - elapsed);

            activeVm.ProgressVisibility = Visibility.Visible;
            activeVm.ProgressPercent = pct;
            activeVm.EtaText = $"{pct}% · 약 {SessionStorage.FormatTimestamp(activeRem)} 남음";
        }

        var queued = _jobs.GetQueuedSessionOrder();
        double cumulative = activeRem;
        for (int i = 0; i < queued.Count; i++)
        {
            var qsid = queued[i];
            cumulative += EstimateSessionSeconds(qsid);
            if (_sessionRowMap.TryGetValue(qsid, out var qvm))
            {
                qvm.ProgressVisibility = Visibility.Visible;
                qvm.ProgressPercent = 0;
                qvm.EtaText = $"대기 #{i + 1} · 예상 약 {SessionStorage.FormatTimestamp(cumulative)}";
            }
        }
    }

    // ------------------------------------------------------------------
    // 실시간 자막 & 작업 이벤트
    // ------------------------------------------------------------------
    private void OnLiveSegments(string sid, List<TranscriptSegment> segs, double latency)
    {
        if (sid != _viewedSessionId) return;
        SetTranscriptView(segs, ChkTranslate.IsChecked == true);
        if (sid == _recordingSessionId && latency > 0)
            TxtLiveLatency.Text = $"자막 지연: {latency:F2}초";
    }

    private void OnLiveFinalized(string sid)
    {
        _livePipelines.Remove(sid);
        _jobs.MarkSessionFinalized(sid);
        RefreshSessionList();
        SyncUiStates();
    }

    private void OnJobEvent(JobEvent ev)
    {
        TxtQueueCount.Text = $"대기: {_jobs.PendingCount}건";

        if (ev.Kind == "install_model")
        {
            if (ev.Type == "started")
            {
                TxtJobStage.Text = ev.Stage;
                _modelDialog?.RefreshList();
                _modelDialog?.UpdateDownloadStatus(ev.Stage, ev.Percent, finished: false);
            }
            else if (ev.Type == "progress")
            {
                TxtJobStage.Text = ev.Stage;
                _modelDialog?.UpdateDownloadStatus(ev.Stage, ev.Percent, finished: false);
            }
            else if (ev.Type == "done")
            {
                TxtJobStage.Text = "모델 설치 완료";
                RefreshModelCombos();
                bool morePending = _jobs.GetQueuedModelInstallOrder().Count > 0;
                _modelDialog?.UpdateDownloadStatus(
                    morePending ? "설치 완료 — 다음 대기 모델 설치를 시작합니다..." : "모든 모델 설치가 완료되었습니다.",
                    100,
                    finished: !morePending);
                if (morePending) _modelDialog?.RefreshList();
            }
            else if (ev.Type is "error" or "cancelled")
            {
                TxtJobStage.Text = ev.Type == "cancelled" ? "설치 취소됨" : $"설치 오류: {ev.Message}";
                _modelDialog?.UpdateDownloadStatus(TxtJobStage.Text, 0, finished: true);
                if (ev.Type == "error")
                    MessageBox.Show(this, ev.Message ?? "모델 설치 실패", "모델 설치 오류", MessageBoxButton.OK, MessageBoxImage.Warning);
            }
            SyncUiStates();
            return;
        }

        if (ev.Type == "progress")
        {
            TxtJobStage.Text = ev.Stage;
            UpdateInlineProgressAndEta();
            return;
        }

        if (ev.Type == "started")
        {
            TxtJobStage.Text = ev.Stage;
            RefreshSessionList();
            SyncUiStates();
            return;
        }

        if (ev.Type == "done")
        {
            TxtJobStage.Text = "작업 완료";
            if (!string.IsNullOrEmpty(ev.SessionId) && ev.SessionId == _viewedSessionId && _recorder is null)
                OpenSession(ev.SessionId);
            if (ev.NoSpeechDetected && ev.SessionId == _viewedSessionId)
                MessageBox.Show(this, "감지된 발화가 없습니다.", "변환 안내", MessageBoxButton.OK, MessageBoxImage.Information);
        }
        else if (ev.Type == "cancelled")
        {
            TxtJobStage.Text = "작업 취소됨";
            if (!string.IsNullOrEmpty(ev.SessionId) && ev.SessionId == _viewedSessionId && _recorder is null)
                OpenSession(ev.SessionId);
        }
        else if (ev.Type == "error")
        {
            TxtJobStage.Text = $"오류: {ev.Stage}";
            MessageBox.Show(this, ev.Message ?? "작업 오류", "작업 오류", MessageBoxButton.OK, MessageBoxImage.Warning);
        }

        RefreshSessionList();
        SyncUiStates();
    }

    // ------------------------------------------------------------------
    // 기록 목록 & 대화 기록 표
    // ------------------------------------------------------------------
    private void RefreshSessionList()
    {
        var sessions = _storage.ListRecentSessions(60);
        var queued = _jobs.GetQueuedSessionOrder();
        _sessionRows.Clear();
        _sessionRowMap.Clear();

        foreach (var meta in sessions)
        {
            var sid = meta.SessionId;
            var jState = _jobs.GetSessionState(sid);
            bool isFinal = meta.Status == "transcribed" || meta.HasFinal;
            string badge = sid == _recordingSessionId ? "[녹음 중]"
                : jState == "running" ? "[변환 중]"
                : jState == "finalizing" ? "[정리 중]"
                : jState == "queued" ? "[대기]"
                : isFinal ? "[완료]"
                : meta.Status == "error" ? "[오류]"
                : "[원본]";

            string shortSid = sid.Length > 19 ? sid[..19] : sid;
            string btnText = sid == _recordingSessionId ? "녹음 중"
                : jState == "running" ? "변환 중"
                : jState == "finalizing" ? "정리 중"
                : jState == "queued" ? $"대기 #{(queued.IndexOf(sid) + 1)}"
                : isFinal ? "재변환" : "변환하기";

            var vm = new SessionRowVm
            {
                SessionId = sid,
                DurationSec = meta.Duration,
                TitleText = $"{badge} {shortSid} ({SessionStorage.FormatDurationHms(meta.Duration)})",
                ConvertButtonText = btnText,
                CanConvert = sid != _recordingSessionId && jState == "idle",
                ProgressVisibility = jState is "running" or "queued" ? Visibility.Visible : Visibility.Collapsed,
                ProgressPercent = jState == "running" ? _jobs.CurrentPercent : 0,
                EtaText = jState is "running" or "queued" ? "계산 중..." : ""
            };
            _sessionRows.Add(vm);
            _sessionRowMap[sid] = vm;
        }
        UpdateInlineProgressAndEta();
    }

    private void BtnRefreshList_Click(object sender, RoutedEventArgs e) => RefreshSessionList();

    private void BtnRowConvert_Click(object sender, RoutedEventArgs e)
    {
        e.Handled = true;
        if (sender is not Button btn || btn.Tag is not string sid) return;
        var settings = CollectSettings();
        if (!_models.IsModelReady(settings.FinalModel))
        {
            var r = MessageBox.Show(
                this,
                "설치된 최종 변환 모델이 없습니다.\n[모델 관리]에서 Whisper 또는 Parakeet 모델을 먼저 설치해 주세요.\n\n지금 모델 관리 창을 여시겠습니까?",
                "변환 모델 미설치",
                MessageBoxButton.YesNo,
                MessageBoxImage.Warning);
            if (r == MessageBoxResult.Yes)
                BtnModelManager_Click(this, new RoutedEventArgs());
            return;
        }
        var (ok, msg) = _jobs.Enqueue("transcribe", sid, settings, $"전체 변환 ({sid})");
        if (!ok) MessageBox.Show(this, msg, "변환", MessageBoxButton.OK, MessageBoxImage.Information);
        RefreshSessionList();
        SyncUiStates();
    }

    private void ListSessions_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_recorder is not null) return;
        if (ListSessions.SelectedItem is SessionRowVm vm)
            OpenSession(vm.SessionId);
    }

    private void OpenSession(string sid)
    {
        _viewedSessionId = sid;
        var (kind, doc) = _storage.LoadBestTranscript(sid);
        _viewedKind = kind;
        _viewedDoc = doc;

        string kindLabel = kind switch
        {
            "final" => "최종 기록",
            "partial" => "중간 기록",
            "live_translated" => "실시간 기록(번역)",
            "live" => "실시간 기록",
            _ => "변환 전 원본"
        };
        TxtCurrentSession.Text = $"{sid} · {kindLabel}";

        if (doc is not null)
        {
            bool showTr = doc.TranslationRequested || doc.Segments.Any(s => !string.IsNullOrWhiteSpace(s.Translation));
            SetTranscriptView(doc.Segments, showTr, reset: true);
        }
        else
        {
            SetTranscriptView(new List<TranscriptSegment>(), false, reset: true);
        }
        SyncUiStates();
    }

    private void SetTranscriptView(List<TranscriptSegment> segs, bool showTranslation, bool reset = false)
    {
        var sv = FindVisualChild<ScrollViewer>(GridTranscript);
        bool atBottom = reset || sv is null || sv.ScrollableHeight - sv.VerticalOffset <= 4;

        bool hasAnyTr = showTranslation || segs.Any(s => !string.IsNullOrWhiteSpace(s.Translation));
        ChkOriginal.IsEnabled = hasAnyTr;

        if (reset) _transcriptRows.Clear();

        // In-place 차분 업데이트: 기존 행을 Clear하지 않고 변경된 속성만 갱신하여 번쩍임 0%
        int common = Math.Min(_transcriptRows.Count, segs.Count);
        for (int i = 0; i < common; i++)
            _transcriptRows[i].UpdateFrom(segs[i], i == segs.Count - 1);

        for (int i = common; i < segs.Count; i++)
            _transcriptRows.Add(new TranscriptRowVm(segs[i], i == segs.Count - 1));

        while (_transcriptRows.Count > segs.Count)
            _transcriptRows.RemoveAt(_transcriptRows.Count - 1);

        if (atBottom && _transcriptRows.Count > 0)
        {
            if (sv is null) GridTranscript.ScrollIntoView(_transcriptRows[^1]);
            else sv.ScrollToEnd();
        }
    }

    private static T? FindVisualChild<T>(DependencyObject parent) where T : DependencyObject
    {
        for (int i = 0; i < VisualTreeHelper.GetChildrenCount(parent); i++)
        {
            var child = VisualTreeHelper.GetChild(parent, i);
            if (child is T t) return t;
            var res = FindVisualChild<T>(child);
            if (res is not null) return res;
        }
        return null;
    }

    // ------------------------------------------------------------------
    // 도구 버튼들 (파일 가져오기, 모델 관리, 번역, 화자 이름, 내보내기, 복사/전문 보기)
    // ------------------------------------------------------------------
    private void BtnImport_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Title = "오디오 / 비디오 파일 가져오기",
            Filter = "미디어 파일 (*.wav;*.mp3;*.m4a;*.flac;*.ogg;*.mp4;*.webm)|*.wav;*.mp3;*.m4a;*.flac;*.ogg;*.mp4;*.webm|모든 파일 (*.*)|*.*"
        };
        if (dlg.ShowDialog(this) != true) return;
        try
        {
            var (sid, _, _) = _storage.ImportAudioFile(dlg.FileName);
            _jobs.Enqueue("transcribe", sid, CollectSettings(), $"파일 변환 ({Path.GetFileName(dlg.FileName)})");
            RefreshSessionList();
            if (_recorder is null) OpenSession(sid);
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, ex.Message, "파일 가져오기 오류", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void BtnModelManager_Click(object sender, RoutedEventArgs e)
    {
        if (_modelDialog is null || !_modelDialog.IsLoaded)
        {
            _modelDialog = new ModelManagerWindow(_models, _jobs, CollectSettings, () => _recorder is not null)
            {
                Owner = this
            };
            _modelDialog.Closed += (_, _) => RefreshModelCombos();
        }
        _modelDialog.RefreshList();
        _modelDialog.Show();
        _modelDialog.Activate();
    }

    private void BtnRetranscribe_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrEmpty(_viewedSessionId)) return;
        var (ok, msg) = _jobs.Enqueue("transcribe", _viewedSessionId, CollectSettings(), $"다시 변환 ({_viewedSessionId})");
        if (!ok) MessageBox.Show(this, msg, "다시 변환", MessageBoxButton.OK, MessageBoxImage.Information);
        RefreshSessionList();
        SyncUiStates();
    }

    private void BtnTranslateSession_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrEmpty(_viewedSessionId)) return;
        var settings = CollectSettings();
        if (!_models.IsModelReady(settings.TranslationModel))
        {
            var r = MessageBox.Show(
                this,
                "설치된 오프라인 번역 모델이 없습니다.\n[모델 관리]에서 QuickMT En→Ko 또는 NLLB-200 En→Ko 모델을 먼저 설치해 주세요.\n\n지금 모델 관리 창을 여시겠습니까?",
                "번역 모델 미설치",
                MessageBoxButton.YesNo,
                MessageBoxImage.Warning);
            if (r == MessageBoxResult.Yes)
                BtnModelManager_Click(this, new RoutedEventArgs());
            return;
        }
        var (ok, msg) = _jobs.Enqueue("translate", _viewedSessionId, settings, $"번역 ({_viewedSessionId})");
        if (!ok) MessageBox.Show(this, msg, "번역", MessageBoxButton.OK, MessageBoxImage.Information);
        RefreshSessionList();
        SyncUiStates();
    }

    private void BtnRenameSpeakers_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrEmpty(_viewedSessionId) || _viewedKind != "final" || _viewedDoc is null) return;
        var speakers = _viewedDoc.Segments.Select(s => s.Speaker).Where(s => !string.IsNullOrWhiteSpace(s)).Distinct().ToList();
        if (speakers.Count == 0)
        {
            MessageBox.Show(this, "변경할 화자가 없습니다.", "화자 이름", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        var win = new Window
        {
            Title = "화자 이름 변경",
            Width = 420,
            Height = Math.Max(220, 100 + speakers.Count * 40),
            WindowStartupLocation = WindowStartupLocation.CenterOwner,
            Owner = this,
            Background = new SolidColorBrush(Color.FromRgb(15, 17, 23)),
            Foreground = Brushes.White
        };
        var root = new StackPanel { Margin = new Thickness(14) };
        var boxes = new Dictionary<string, TextBox>();
        foreach (var spk in speakers)
        {
            var row = new DockPanel { Margin = new Thickness(0, 0, 0, 8) };
            row.Children.Add(new TextBlock { Text = spk, Width = 150, VerticalAlignment = VerticalAlignment.Center });
            var tb = new TextBox
            {
                Text = _viewedDoc.SpeakerNames.GetValueOrDefault(spk, ""),
                Background = new SolidColorBrush(Color.FromRgb(28, 33, 46)),
                Foreground = Brushes.White,
                Padding = new Thickness(6, 4, 6, 4)
            };
            boxes[spk] = tb;
            row.Children.Add(tb);
            root.Children.Add(row);
        }
        var btnOk = new Button { Content = "저장", Width = 80, HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(0, 8, 0, 0) };
        btnOk.Click += (_, _) => { win.DialogResult = true; win.Close(); };
        root.Children.Add(btnOk);
        win.Content = root;

        if (win.ShowDialog() == true)
        {
            var map = new Dictionary<string, string>();
            foreach (var (k, tb) in boxes)
                if (!string.IsNullOrWhiteSpace(tb.Text)) map[k] = tb.Text.Trim();
            var updated = _storage.UpdateSpeakerNames(_viewedSessionId, map);
            if (updated is not null) _viewedDoc = updated;
        }
    }

    private void BtnExport_Click(object sender, RoutedEventArgs e)
    {
        if (_viewedDoc is null)
        {
            MessageBox.Show(this, "내보낼 대화 기록이 없습니다.", "내보내기", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        bool excludeTs = ChkExcludeTime.IsChecked == true;
        var dlg = new SaveFileDialog
        {
            Title = "대화 기록 내보내기",
            FileName = $"{_viewedSessionId ?? "transcript"}.txt",
            Filter = excludeTs
                ? "텍스트 파일 (*.txt)|*.txt|JSON 파일 (*.json)|*.json"
                : "텍스트 파일 (*.txt)|*.txt|SRT 자막 (*.srt)|*.srt|JSON 파일 (*.json)|*.json"
        };
        if (dlg.ShowDialog(this) != true) return;
        try
        {
            var ext = Path.GetExtension(dlg.FileName).ToLowerInvariant();
            if (ext == ".srt") SessionStorage.ExportSrt(_viewedDoc, dlg.FileName);
            else if (ext == ".json") SessionStorage.ExportJson(_viewedDoc, dlg.FileName, excludeTs);
            else SessionStorage.ExportTxt(_viewedDoc, dlg.FileName, excludeTs);
            MessageBox.Show(this, $"저장했습니다:\n{dlg.FileName}", "내보내기 완료", MessageBoxButton.OK, MessageBoxImage.Information);
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, ex.Message, "내보내기 오류", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void BtnCancelJob_Click(object sender, RoutedEventArgs e) => _jobs.CancelCurrent();

    private void BtnOpenRecordings_Click(object sender, RoutedEventArgs e) =>
        Process.Start(new ProcessStartInfo("explorer.exe", _paths.RecordingsDir) { UseShellExecute = true });

    private void BtnOpenLogs_Click(object sender, RoutedEventArgs e) =>
        Process.Start(new ProcessStartInfo("explorer.exe", _paths.LogsDir) { UseShellExecute = true });

    private void GridTranscript_MouseDoubleClick(object sender, MouseButtonEventArgs e) => ShowSelectedSegmentDetail();

    private void GridTranscript_PreviewKeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter)
        {
            ShowSelectedSegmentDetail();
            e.Handled = true;
        }
        else if (e.Key == Key.C && (Keyboard.Modifiers & ModifierKeys.Control) == ModifierKeys.Control)
        {
            var selected = GridTranscript.SelectedItems.OfType<TranscriptRowVm>().ToList();
            if (selected.Count > 0)
            {
                var lines = selected.Select(r =>
                    string.IsNullOrWhiteSpace(r.TranslationText)
                        ? $"{r.StartTimeText}\t{r.Segment.Text}"
                        : $"{r.StartTimeText}\t{r.Segment.Text}\t{r.TranslationText}");
                Clipboard.SetText(string.Join(Environment.NewLine, lines));
                e.Handled = true;
            }
        }
    }

    private void ShowSelectedSegmentDetail()
    {
        if (GridTranscript.SelectedItem is not TranscriptRowVm vm) return;
        var body = vm.Segment.Text;
        if (!string.IsNullOrWhiteSpace(vm.TranslationText))
            body += $"\n\n[한국어 번역]\n{vm.TranslationText}";
        MessageBox.Show(this, body, $"발화 전문 ({vm.StartTimeText})", MessageBoxButton.OK, MessageBoxImage.Information);
    }

    private void SyncUiStates()
    {
        bool isRec = _recorder is not null;
        bool inTr = _recordingTransition;
        bool hasJob = _jobs.CurrentJob is not null;
        bool viewedBusy = !string.IsNullOrEmpty(_viewedSessionId) && _jobs.IsSessionBusy(_viewedSessionId);

        BtnRecord.IsEnabled = !isRec && !inTr;
        BtnRecord.Visibility = isRec ? Visibility.Collapsed : Visibility.Visible;
        BtnPause.Visibility = BtnStop.Visibility = isRec ? Visibility.Visible : Visibility.Collapsed;
        SessionActions.Visibility = !isRec && !string.IsNullOrEmpty(_viewedSessionId)
            ? Visibility.Visible : Visibility.Collapsed;
        BtnPause.IsEnabled = isRec && !inTr;
        if (!isRec) BtnPause.Content = "⏸ 일시정지";
        BtnStop.IsEnabled = isRec && !inTr;

        bool editable = !isRec;
        CmbInput.IsEnabled = editable;
        CmbMic.IsEnabled = editable;
        CmbSys.IsEnabled = editable;
        BtnRefreshDevices.IsEnabled = editable;
        ChkTranslate.IsEnabled = editable;
        CmbLanguage.IsEnabled = editable;
        ChkLive.IsEnabled = editable;
        CmbLiveModel.IsEnabled = editable;
        CmbLiveInterval.IsEnabled = editable && GetComboValue(CmbLiveModel, "") != "zipformer-ko";
        ChkTranscribeOnStop.IsEnabled = editable;
        CmbFinalModel.IsEnabled = editable;
        CmbSpeakers.IsEnabled = editable;
        CmbCompute.IsEnabled = editable;
        CmbTranslationModel.IsEnabled = editable;

        ListSessions.IsEnabled = !isRec;
        BtnCancelJob.IsEnabled = hasJob;

        bool canAct = !string.IsNullOrEmpty(_viewedSessionId) && !isRec && !viewedBusy;
        BtnRetranscribe.IsEnabled = canAct;
        BtnTranslateSession.IsEnabled = canAct && _viewedDoc is not null;
        BtnRenameSpeakers.IsEnabled = canAct && _viewedKind == "final";
        BtnExport.IsEnabled = _viewedDoc is not null;
    }

    private void Window_Closing(object? sender, CancelEventArgs e)
    {
        bool isRec = _recorder is not null;
        bool hasJobs = _jobs.HasActiveOrPendingJobs();
        if (isRec || hasJobs)
        {
            var r = MessageBox.Show(
                this,
                "진행 중인 녹음 또는 변환 작업이 있습니다.\n원본을 저장하고 진행 중인 작업을 취소한 뒤 종료하시겠습니까?",
                "종료 확인",
                MessageBoxButton.YesNo,
                MessageBoxImage.Question);
            if (r != MessageBoxResult.Yes) { e.Cancel = true; return; }
        }

        if (_recorder is not null)
        {
            try
            {
                var (dur, tracks) = _recorder.Stop();
                if (!string.IsNullOrEmpty(_recordingSessionId))
                    _storage.UpdateSessionStatus(_recordingSessionId, "recorded", dur, tracks);
            }
            catch { }
            _recorder = null;
        }
        foreach (var live in _livePipelines.Values.ToList()) live.StopAsync();
        _livePipelines.Clear();
        _jobs.Dispose();
    }
}
