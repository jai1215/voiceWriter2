using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Animation;

namespace VoiceWriterNative.Core;

/// <summary>
/// 한글 번역 2줄 표시 셀:
/// - 윗줄: 현재까지 완료(안정)된 번역 (선명한 정체)
/// - 아랫줄: 현재 작업 중인 새 번역 (은은한 블루 italic)
/// 문장이 완료(IsProvisional=false)되면 윗줄이 스스르 사라지고 아랫줄이 위로 천천히 올라와 완료 줄로 안착한다.
/// </summary>
public sealed class SmoothTranslationCell : StackPanel
{
    public static readonly DependencyProperty TranslationTextProperty =
        DependencyProperty.Register(
            nameof(TranslationText),
            typeof(string),
            typeof(SmoothTranslationCell),
            new PropertyMetadata("", OnPropsChanged));

    public static readonly DependencyProperty IsProvisionalProperty =
        DependencyProperty.Register(
            nameof(IsProvisional),
            typeof(bool),
            typeof(SmoothTranslationCell),
            new PropertyMetadata(false, OnPropsChanged));

    public string TranslationText
    {
        get => (string)GetValue(TranslationTextProperty);
        set => SetValue(TranslationTextProperty, value);
    }

    public bool IsProvisional
    {
        get => (bool)GetValue(IsProvisionalProperty);
        set => SetValue(IsProvisionalProperty, value);
    }

    private readonly TextBlock _completedBlock;
    private readonly TextBlock _workingBlock;
    private readonly TranslateTransform _completedTrans = new();
    private readonly TranslateTransform _workingTrans = new();
    private string _completedText = "";
    private string _workingText = "";
    private bool _promoting;

    public SmoothTranslationCell()
    {
        Orientation = Orientation.Vertical;
        VerticalAlignment = VerticalAlignment.Center;
        Margin = new Thickness(4, 4, 4, 4);

        _completedBlock = new TextBlock
        {
            TextWrapping = TextWrapping.Wrap,
            Foreground = new SolidColorBrush(Color.FromRgb(230, 237, 243)),
            FontStyle = FontStyles.Normal,
            Visibility = Visibility.Collapsed,
            RenderTransform = _completedTrans
        };

        _workingBlock = new TextBlock
        {
            TextWrapping = TextWrapping.Wrap,
            Foreground = new SolidColorBrush(Color.FromRgb(147, 197, 253)),
            FontStyle = FontStyles.Italic,
            Margin = new Thickness(0, 3, 0, 0),
            Visibility = Visibility.Collapsed,
            RenderTransform = _workingTrans
        };

        Children.Add(_completedBlock);
        Children.Add(_workingBlock);
    }

    private static void OnPropsChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is SmoothTranslationCell cell)
            cell.SyncState();
    }

    private void SyncState()
    {
        var text = (TranslationText ?? "").Trim();
        bool prov = IsProvisional;

        if (string.IsNullOrEmpty(text))
        {
            if (!_promoting)
            {
                _completedText = "";
                _workingText = "";
                _completedBlock.Text = "";
                _completedBlock.Visibility = Visibility.Collapsed;
                _workingBlock.Text = "";
                _workingBlock.Visibility = Visibility.Collapsed;
            }
            return;
        }

        if (prov)
        {
            // 작업 중(Provisional=true):
            // 1) 아직 완료 줄이 비어 있으면 최초 번역은 윗줄(현재 기준)에 두고, 이후 갱신분은 아랫줄에 작업 표시
            if (string.IsNullOrEmpty(_completedText))
            {
                _completedText = text;
                _completedBlock.Text = text;
                _completedBlock.Opacity = 0.85;
                _completedBlock.Visibility = Visibility.Visible;
                _workingBlock.Visibility = Visibility.Collapsed;
            }
            else if (text != _completedText)
            {
                // 기존 완료본은 윗줄에 그대로 유지하고, 새로 번역된 작업본은 아랫줄에 표시
                _completedBlock.Text = _completedText;
                _completedBlock.Opacity = 0.82;
                _completedBlock.Visibility = Visibility.Visible;

                _workingText = text;
                _workingBlock.Text = text;
                _workingBlock.Opacity = 0.95;
                _workingTrans.Y = 0;
                _workingBlock.Visibility = Visibility.Visible;
            }
            return;
        }

        // 완료됨(Provisional=false):
        // 아랫줄에 작업 중이던 내용이 있거나 텍스트가 달라졌으면 스스르 사라지고 위로 천천히 올라가는 전환 실행
        if (!_promoting && _workingBlock.Visibility == Visibility.Visible && !string.IsNullOrEmpty(_completedText))
        {
            PromoteWorkingToCompleted(text);
        }
        else if (!_promoting)
        {
            _completedText = text;
            _workingText = "";
            _completedBlock.Text = text;
            _completedBlock.Opacity = 1.0;
            _completedTrans.Y = 0;
            _completedBlock.Visibility = Visibility.Visible;
            _workingBlock.Text = "";
            _workingBlock.Visibility = Visibility.Collapsed;
        }
    }

    private void PromoteWorkingToCompleted(string finalText)
    {
        _promoting = true;
        _workingText = finalText;
        _workingBlock.Text = finalText;
        _workingBlock.Visibility = Visibility.Visible;

        var ease = new CubicEase { EasingMode = EasingMode.EaseOut };
        var dur = TimeSpan.FromMilliseconds(420);

        // 윗줄 기존 글 스스르 사라짐
        var oldFadeOut = new DoubleAnimation(_completedBlock.Opacity, 0.0, dur) { EasingFunction = ease };
        var oldSlideUp = new DoubleAnimation(0.0, -8.0, dur) { EasingFunction = ease };

        // 아랫줄 작업 글이 위로 천천히 올라옴
        double liftY = -Math.Max(14.0, _completedBlock.ActualHeight + 3.0);
        var newSlideUp = new DoubleAnimation(0.0, liftY, dur) { EasingFunction = ease };
        var newFullOpacity = new DoubleAnimation(_workingBlock.Opacity, 1.0, dur) { EasingFunction = ease };

        var sb = new Storyboard();
        Storyboard.SetTarget(oldFadeOut, _completedBlock);
        Storyboard.SetTargetProperty(oldFadeOut, new PropertyPath(OpacityProperty));

        Storyboard.SetTarget(oldSlideUp, _completedBlock);
        Storyboard.SetTargetProperty(oldSlideUp, new PropertyPath("(UIElement.RenderTransform).(TranslateTransform.Y)"));

        Storyboard.SetTarget(newSlideUp, _workingBlock);
        Storyboard.SetTargetProperty(newSlideUp, new PropertyPath("(UIElement.RenderTransform).(TranslateTransform.Y)"));

        Storyboard.SetTarget(newFullOpacity, _workingBlock);
        Storyboard.SetTargetProperty(newFullOpacity, new PropertyPath(OpacityProperty));

        sb.Children.Add(oldFadeOut);
        sb.Children.Add(oldSlideUp);
        sb.Children.Add(newSlideUp);
        sb.Children.Add(newFullOpacity);

        sb.Completed += (_, _) =>
        {
            _completedBlock.BeginAnimation(OpacityProperty, null);
            _completedTrans.BeginAnimation(TranslateTransform.YProperty, null);
            _workingBlock.BeginAnimation(OpacityProperty, null);
            _workingTrans.BeginAnimation(TranslateTransform.YProperty, null);

            _completedText = finalText;
            _workingText = "";
            _completedBlock.Text = finalText;
            _completedBlock.Opacity = 1.0;
            _completedTrans.Y = 0;
            _completedBlock.Visibility = Visibility.Visible;

            _workingBlock.Text = "";
            _workingBlock.Visibility = Visibility.Collapsed;
            _workingTrans.Y = 0;

            _promoting = false;
        };

        sb.Begin(this);
    }
}
