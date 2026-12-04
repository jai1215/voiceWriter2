using System.Windows;
using System.Windows.Controls;
using VoiceWriterNative.Core;

namespace VoiceWriterNative;

public partial class ModelManagerWindow : Window
{
    public sealed class ModelRowVm
    {
        public required string Key { get; init; }
        public required string Category { get; init; }
        public required string DisplayName { get; init; }
        public required string StatusText { get; init; }
        public required string SizeDisplay { get; init; }
        public bool CanInstall { get; init; }
        public bool CanDelete { get; init; }
    }

    private readonly ModelManager _models;
    private readonly JobQueue _jobs;
    private readonly Func<AppSettings> _getSettings;
    private readonly Func<bool> _isRecording;

    public ModelManagerWindow(ModelManager models, JobQueue jobs, Func<AppSettings> getSettings, Func<bool> isRecording)
    {
        InitializeComponent();
        _models = models;
        _jobs = jobs;
        _getSettings = getSettings;
        _isRecording = isRecording;
        RefreshList();
    }

    public void RefreshList()
    {
        bool recording = _isRecording();
        var queuedModels = _jobs.GetQueuedModelInstallOrder();
        var statuses = _models.ListAllStatuses();

        GridModels.ItemsSource = statuses.Select(s =>
        {
            var mState = _jobs.GetModelInstallState(s.Spec.Key);
            string stText;
            if (s.Installed) stText = "● 설치됨";
            else if (mState == "running") stText = "설치 중...";
            else if (mState == "queued") stText = $"대기 #{queuedModels.IndexOf(s.Spec.Key) + 1}";
            else stText = "미설치";

            return new ModelRowVm
            {
                Key = s.Spec.Key,
                Category = s.Spec.Category,
                DisplayName = s.Spec.DisplayName,
                StatusText = stText,
                SizeDisplay = s.Installed ? s.SizeText : s.Spec.ApproxSizeText,
                // 설치는 대기열에 여러 개 쌓을 수 있음! (이미 설치됐거나 대기/설치 중이면 비활성)
                CanInstall = !s.Installed && mState == "idle",
                CanDelete = s.Installed && !recording && mState == "idle"
            };
        }).ToList();

        bool anyRecMissing = ModelManager.RecommendedModelKeys.Any(
            k => !_models.IsModelReady(k) && _jobs.GetModelInstallState(k) == "idle");
        BtnInstallRecommended.IsEnabled = anyRecMissing;
    }

    private void BtnInstallRecommended_Click(object sender, RoutedEventArgs e)
    {
        var settings = _getSettings();
        int added = 0;
        foreach (var key in ModelManager.RecommendedModelKeys)
        {
            if (_models.IsModelReady(key)) continue;
            if (_jobs.GetModelInstallState(key) != "idle") continue;
            var spec = ModelManager.FindSpec(key);
            var (ok, _) = _jobs.Enqueue("install_model", "", settings, $"모델 설치 ({spec?.DisplayName ?? key})", modelKey: key);
            if (ok) added++;
        }
        if (added == 0)
            TxtStatus.Text = "추천 모델 3종(Moonshine · Whisper small · QuickMT En→Ko)이 이미 설치되었거나 대기열에 있습니다.";
        else
            TxtStatus.Text = $"추천 모델 {added}개를 설치 대기열에 추가했습니다. 순서대로 설치됩니다.";
        RefreshList();
    }

    public void UpdateDownloadStatus(string stage, int percent, bool finished = false)
    {
        TxtStatus.Text = stage;
        if (finished)
        {
            BarDownload.Visibility = Visibility.Collapsed;
            BarDownload.Value = 0;
            RefreshList();
        }
        else
        {
            BarDownload.Visibility = Visibility.Visible;
            BarDownload.Value = Math.Clamp(percent, 0, 100);
        }
    }

    private void BtnInstall_Click(object sender, RoutedEventArgs e)
    {
        if (sender is not Button btn || btn.Tag is not string key) return;
        var spec = ModelManager.FindSpec(key);
        var (ok, msg) = _jobs.Enqueue("install_model", "", _getSettings(), $"모델 설치 ({spec?.DisplayName ?? key})", modelKey: key);
        if (!ok)
        {
            MessageBox.Show(this, msg, "모델 설치", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        UpdateDownloadStatus($"{spec?.DisplayName ?? key} 설치 준비 중...", 0, finished: false);
        RefreshList();
    }

    private void BtnDelete_Click(object sender, RoutedEventArgs e)
    {
        if (sender is not Button btn || btn.Tag is not string key) return;
        var spec = ModelManager.FindSpec(key);
        var res = MessageBox.Show(
            this,
            $"'{spec?.DisplayName ?? key}' 모델 파일을 삭제하시겠습니까?\n(필요할 때 다시 설치할 수 있습니다.)",
            "모델 삭제 확인",
            MessageBoxButton.YesNo,
            MessageBoxImage.Question);
        if (res != MessageBoxResult.Yes) return;

        try
        {
            _models.DeleteModel(key);
            TxtStatus.Text = $"'{spec?.DisplayName ?? key}' 모델을 삭제했습니다.";
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, ex.Message, "삭제 오류", MessageBoxButton.OK, MessageBoxImage.Warning);
        }
        RefreshList();
    }

    private void BtnRefresh_Click(object sender, RoutedEventArgs e) => RefreshList();
    private void BtnClose_Click(object sender, RoutedEventArgs e) => Close();
}
