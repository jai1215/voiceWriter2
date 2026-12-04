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
        bool busy = _jobs.HasActiveOrPendingJobs() || _isRecording();
        var statuses = _models.ListAllStatuses();
        GridModels.ItemsSource = statuses.Select(s => new ModelRowVm
        {
            Key = s.Spec.Key,
            Category = s.Spec.Category,
            DisplayName = s.Spec.DisplayName,
            StatusText = s.Installed ? "● 설치됨" : "미설치",
            SizeDisplay = s.Installed ? s.SizeText : s.Spec.ApproxSizeText,
            CanInstall = !s.Installed && !busy,
            CanDelete = s.Installed && !busy
        }).ToList();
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
