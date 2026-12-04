using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Animation;

namespace VoiceWriterNative.Core;

/// <summary>
/// 번역 텍스트가 갱신될 때 번쩍임을 방지하는 부드러운 전환 셀.
/// 현재 번역은 유지한 채 새 번역을 아랫줄에 표시했다가, 기존 번역이 스스르 사라지며 새 번역이 위로 천천히 올라온다.
/// </summary>
public sealed class SmoothTranslationCell : Grid
{
    public static readonly DependencyProperty TranslationTextProperty =
        DependencyProperty.Register(
            nameof(TranslationText),
            typeof(string),
            typeof(SmoothTranslationCell),
            new PropertyMetadata("", OnTranslationChanged));

    public string TranslationText
    {
        get => (string)GetValue(TranslationTextProperty);
        set => SetValue(TranslationTextProperty, value);
    }

    private readonly TextBlock _oldBlock;
    private readonly TextBlock _newBlock;
    private readonly TranslateTransform _oldTrans = new();
    private readonly TranslateTransform _newTrans = new();
    private string _displayedText = "";
    private bool _animating;
    private string? _queuedText;

    public SmoothTranslationCell()
    {
        ClipToBounds = true;
        Margin = new Thickness(4, 4, 4, 4);

        _oldBlock = new TextBlock
        {
            TextWrapping = TextWrapping.Wrap,
            VerticalAlignment = VerticalAlignment.Center,
            Foreground = new SolidColorBrush(Color.FromRgb(203, 213, 225)),
            RenderTransform = _oldTrans
        };

        _newBlock = new TextBlock
        {
            TextWrapping = TextWrapping.Wrap,
            VerticalAlignment = VerticalAlignment.Center,
            Foreground = new SolidColorBrush(Color.FromRgb(147, 197, 253)),
            Opacity = 0.0,
            Visibility = Visibility.Collapsed,
            RenderTransform = _newTrans
        };

        Children.Add(_oldBlock);
        Children.Add(_newBlock);
    }

    private static void OnTranslationChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is SmoothTranslationCell cell)
            cell.HandleNewText((e.NewValue as string) ?? "");
    }

    private void HandleNewText(string next)
    {
        var trimmed = next.Trim();
        if (trimmed == _displayedText) return;

        // 최초 표시이거나 빈 값이면 애니메이션 없이 부드럽게 즉시 표시
        if (string.IsNullOrEmpty(_displayedText) || string.IsNullOrEmpty(trimmed))
        {
            _displayedText = trimmed;
            _oldBlock.Text = trimmed;
            _oldBlock.Opacity = 1.0;
            _oldTrans.Y = 0;
            _newBlock.Visibility = Visibility.Collapsed;
            _newBlock.Text = "";
            return;
        }

        if (_animating)
        {
            _queuedText = trimmed;
            return;
        }

        StartTransition(trimmed);
    }

    private void StartTransition(string next)
    {
        _animating = true;
        _newBlock.Text = next;
        _newBlock.Visibility = Visibility.Visible;
        _newBlock.Opacity = 0.0;
        _newTrans.Y = 18.0;

        var ease = new CubicEase { EasingMode = EasingMode.EaseOut };

        // 1단계(0~160ms): 아랫줄에 새 번역이 은은하게 등장
        var newFadeIn = new DoubleAnimation(0.0, 0.9, TimeSpan.FromMilliseconds(160)) { EasingFunction = ease };
        // 2단계(160~520ms): 기존 번역이 스스르 사라지며 위로 살짝 빠지고, 새 번역이 위로 천천히 올라옴
        var oldFadeOut = new DoubleAnimation(1.0, 0.0, TimeSpan.FromMilliseconds(360))
        {
            BeginTime = TimeSpan.FromMilliseconds(160),
            EasingFunction = ease
        };
        var oldSlideUp = new DoubleAnimation(0.0, -10.0, TimeSpan.FromMilliseconds(360))
        {
            BeginTime = TimeSpan.FromMilliseconds(160),
            EasingFunction = ease
        };
        var newSlideUp = new DoubleAnimation(18.0, 0.0, TimeSpan.FromMilliseconds(360))
        {
            BeginTime = TimeSpan.FromMilliseconds(160),
            EasingFunction = ease
        };
        var newFullOpacity = new DoubleAnimation(0.9, 1.0, TimeSpan.FromMilliseconds(360))
        {
            BeginTime = TimeSpan.FromMilliseconds(160),
            EasingFunction = ease
        };

        var sb = new Storyboard();
        Storyboard.SetTarget(newFadeIn, _newBlock);
        Storyboard.SetTargetProperty(newFadeIn, new PropertyPath(OpacityProperty));

        Storyboard.SetTarget(oldFadeOut, _oldBlock);
        Storyboard.SetTargetProperty(oldFadeOut, new PropertyPath(OpacityProperty));

        Storyboard.SetTarget(oldSlideUp, _oldBlock);
        Storyboard.SetTargetProperty(oldSlideUp, new PropertyPath("(UIElement.RenderTransform).(TranslateTransform.Y)"));

        Storyboard.SetTarget(newSlideUp, _newBlock);
        Storyboard.SetTargetProperty(newSlideUp, new PropertyPath("(UIElement.RenderTransform).(TranslateTransform.Y)"));

        Storyboard.SetTarget(newFullOpacity, _newBlock);
        Storyboard.SetTargetProperty(newFullOpacity, new PropertyPath(OpacityProperty));

        sb.Children.Add(newFadeIn);
        sb.Children.Add(oldFadeOut);
        sb.Children.Add(oldSlideUp);
        sb.Children.Add(newSlideUp);
        sb.Children.Add(newFullOpacity);

        sb.Completed += (_, _) =>
        {
            _displayedText = next;
            _oldBlock.BeginAnimation(OpacityProperty, null);
            _oldBlock.RenderTransform = _oldTrans;
            _oldTrans.BeginAnimation(TranslateTransform.YProperty, null);
            _newBlock.BeginAnimation(OpacityProperty, null);
            _newTrans.BeginAnimation(TranslateTransform.YProperty, null);

            _oldBlock.Text = next;
            _oldBlock.Opacity = 1.0;
            _oldTrans.Y = 0;

            _newBlock.Visibility = Visibility.Collapsed;
            _newBlock.Text = "";
            _newBlock.Opacity = 0.0;
            _newTrans.Y = 0;

            _animating = false;
            if (_queuedText is not null && _queuedText != _displayedText)
            {
                var q = _queuedText;
                _queuedText = null;
                StartTransition(q);
            }
            else
            {
                _queuedText = null;
            }
        };

        sb.Begin(this);
    }
}
