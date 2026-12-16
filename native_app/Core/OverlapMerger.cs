using System.Text.RegularExpressions;

namespace VoiceWriterNative.Core;

/// <summary>
/// 10초 오버랩 슬라이딩 창 경계 보정 + 확정 중복 제거 + 한 줄 내 확정/미확정(StableLen) 계산기.
/// </summary>
public sealed class OverlapMerger
{
    public const int OverlapGuardWords = 3;
    public const int MinCommitWords = 5;
    public const int MinCommitChars = 25;
    public const double SentenceGapSec = 2.5;
    public const double MaxRowDurationSec = 18.0;
    public const int MaxRowChars = 220;

    private static readonly Regex SentenceEndRe = new(@"[.?!。？！…]\s*$", RegexOptions.Compiled);
    private static readonly Regex SentenceSplitRe = new(@"(?<=[.?!。？！])\s+", RegexOptions.Compiled);
    private static readonly Regex NormPunctRe = new(@"[^\w가-힣]+", RegexOptions.Compiled);

    private readonly object _lock = new();
    private readonly List<TranscriptSegment> _segments = new();
    private readonly Dictionary<string, int> _activeIdxBySource = new();
    private readonly Dictionary<string, string> _committedTailBySource = new();
    private readonly Dictionary<string, string> _lastWindowBySource = new();
    private int _nextId = 1;

    private static string NormToken(string tok) => NormPunctRe.Replace(tok, "").ToLowerInvariant();

    private static double CharSimilarity(string a, string b)
    {
        if (a == b) return 1.0;
        int m = a.Length, n = b.Length;
        if (m == 0 || n == 0) return 0.0;
        var dp = new int[n + 1];
        for (int i = 0; i < m; i++)
        {
            int prev = 0;
            for (int j = 0; j < n; j++)
            {
                int temp = dp[j + 1];
                dp[j + 1] = a[i] == b[j] ? prev + 1 : Math.Max(dp[j], dp[j + 1]);
                prev = temp;
            }
        }
        return (2.0 * dp[n]) / (m + n);
    }

    private static bool TokensSimilar(string a, string b)
    {
        if (string.IsNullOrEmpty(a) || string.IsNullOrEmpty(b)) return false;
        if (a == b) return true;
        if (Math.Min(a.Length, b.Length) >= 2 && (a.StartsWith(b, StringComparison.Ordinal) || b.StartsWith(a, StringComparison.Ordinal)))
            return true;
        if (a.Length >= 4 && b.Length >= 4)
            return CharSimilarity(a, b) >= 0.72;
        return false;
    }

    private static double LcsMatchRatio(string[] shortTokens, string[] longTokens, int maxLongLen)
    {
        int m = shortTokens.Length;
        int n = Math.Min(longTokens.Length, maxLongLen);
        if (m == 0 || n == 0) return 0.0;
        var dp = new int[n + 1];
        for (int i = 0; i < m; i++)
        {
            int prev = 0;
            for (int j = 0; j < n; j++)
            {
                int temp = dp[j + 1];
                dp[j + 1] = TokensSimilar(shortTokens[i], longTokens[j]) ? prev + 1 : Math.Max(dp[j], dp[j + 1]);
                prev = temp;
            }
        }
        return (double)dp[n] / m;
    }

    public static string RefineWithOverlapConsensus(string prevWindow, string currWindow)
    {
        var prevWords = prevWindow.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var currWords = currWindow.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (prevWords.Length < 4 || currWords.Length < 4) return currWindow.Trim();

        var prevNorm = prevWords.Select(NormToken).ToArray();
        var currNorm = currWords.Select(NormToken).ToArray();
        int anchorLen = Math.Min(3, currNorm.Length - 1);
        if (anchorLen < 2) return currWindow.Trim();

        for (int i = 1; i <= prevNorm.Length - anchorLen; i++)
        {
            bool ok = true;
            for (int j = 0; j < anchorLen; j++)
            {
                if (!TokensSimilar(prevNorm[i + j], currNorm[1 + j])) { ok = false; break; }
            }
            if (ok)
            {
                var pN = prevNorm[i - 1];
                var cN = currNorm[0];
                if (pN != cN && (
                    (cN.Length < pN.Length && (pN.EndsWith(cN) || pN.StartsWith(cN))) ||
                    (cN.Length >= 3 && CharSimilarity(pN, cN) >= 0.65)))
                {
                    currWords[0] = prevWords[i - 1];
                }
                break;
            }
        }
        return string.Join(' ', currWords).Trim();
    }

    public static string StripCommittedOverlap(string committedTail, string windowText)
    {
        var winWords = windowText.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (winWords.Length == 0 || string.IsNullOrWhiteSpace(committedTail)) return windowText.Trim();

        var allComm = committedTail.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var commWords = allComm.Length > 35 ? allComm[^35..] : allComm;
        var commNorm = commWords.Select(NormToken).ToArray();
        var winNorm = winWords.Select(NormToken).ToArray();

        int nC = commNorm.Length, nW = winNorm.Length;
        int maxK = Math.Min(10, Math.Min(nC, nW));

        for (int k = maxK; k >= 2; k--)
        {
            int req = k <= 2 ? k : Math.Max(2, (int)Math.Ceiling(k * 0.75));
            for (int i = nW - k; i >= 0; i--)
            {
                int matches = 0;
                for (int j = 0; j < k; j++)
                    if (TokensSimilar(commNorm[nC - k + j], winNorm[i + j])) matches++;
                if (matches >= req)
                    return string.Join(' ', winWords[(i + k)..]).Trim();
            }
        }

        if (nW >= 2 && nW <= nC)
        {
            int req = Math.Max(2, (int)(nW * 0.8));
            for (int i = nC - nW; i >= 0; i--)
            {
                int matches = 0;
                for (int j = 0; j < nW; j++)
                    if (TokensSimilar(commNorm[i + j], winNorm[j])) matches++;
                if (matches >= req) return "";
            }
        }

        int maxOv = Math.Min(nC, nW);
        for (int ov = maxOv; ov >= 1; ov--)
        {
            int req = ov <= 2 ? ov : Math.Max(2, (int)Math.Ceiling(ov * 0.75));
            int matches = 0;
            for (int j = 0; j < ov; j++)
                if (TokensSimilar(commNorm[nC - ov + j], winNorm[j])) matches++;
            if (matches >= req)
                return string.Join(' ', winWords[ov..]).Trim();
        }

        return windowText.Trim();
    }

    public static string MergeActiveText(string existing, string incoming)
    {
        var ex = existing.Trim();
        var inc = incoming.Trim();
        if (string.IsNullOrEmpty(ex)) return inc;
        if (string.IsNullOrEmpty(inc)) return ex;

        var exWords = ex.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var incWords = inc.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var exNorm = exWords.Select(NormToken).ToArray();
        var incNorm = incWords.Select(NormToken).ToArray();

        if (exNorm.Length == 1 && TokensSimilar(exNorm[0], incNorm[0])) return inc;

        if (exNorm.Length >= 2 && incNorm.Length >= 2)
        {
            bool startsAligned = false;
            for (int j = 0; j < Math.Min(3, incNorm.Length); j++)
                if (TokensSimilar(exNorm[0], incNorm[j]) || TokensSimilar(exNorm[1], incNorm[j]))
                    startsAligned = true;

            if (startsAligned)
            {
                double lcsR = LcsMatchRatio(exNorm, incNorm, exNorm.Length + 4);
                bool head2 = TokensSimilar(exNorm[0], incNorm[0]) && TokensSimilar(exNorm[1], incNorm[1]);
                if (lcsR >= 0.58 || (head2 && lcsR >= 0.5)) return inc;
            }
            if (incNorm.Length < exNorm.Length && LcsMatchRatio(incNorm, exNorm, exNorm.Length) >= 0.8)
                return ex;
        }

        int maxOv = Math.Min(exNorm.Length, incNorm.Length);
        for (int ov = maxOv; ov >= 2; ov--)
        {
            int req = ov <= 2 ? ov : Math.Max(2, (int)Math.Ceiling(ov * 0.75));
            int matches = 0;
            for (int j = 0; j < ov; j++)
                if (TokensSimilar(exNorm[exNorm.Length - ov + j], incNorm[j])) matches++;
            if (matches >= req)
                return string.Join(' ', exWords[..(exWords.Length - ov)].Concat(incWords)).Trim();
        }

        if (incNorm.Length >= 3 && exNorm.Length >= 3)
        {
            int anchorK = Math.Min(4, incNorm.Length);
            int req = Math.Max(2, (int)Math.Ceiling(anchorK * 0.75));
            for (int i = exNorm.Length - anchorK; i >= 0; i--)
            {
                int m = 0;
                for (int j = 0; j < anchorK; j++)
                    if (TokensSimilar(exNorm[i + j], incNorm[j])) m++;
                if (m >= req)
                    return string.Join(' ', exWords[..i].Concat(incWords)).Trim();
            }
        }

        if (exNorm.Length >= 4 && incNorm.Length >= 3)
        {
            int tailLen = Math.Min(8, exNorm.Length);
            var exTail = exNorm[^tailLen..];
            if (LcsMatchRatio(exTail, incNorm, tailLen + 4) >= 0.65)
                return string.Join(' ', exWords[..^tailLen].Concat(incWords)).Trim();
        }

        return $"{ex} {inc}".Trim();
    }

    private static bool IsCompleteSentence(string s)
    {
        var t = s.Trim();
        if (string.IsNullOrEmpty(t) || !SentenceEndRe.IsMatch(t)) return false;
        return t.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length >= MinCommitWords || t.Length >= MinCommitChars;
    }

    private static bool IsNearDuplicateSentence(string a, string b)
    {
        var wa = a.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(NormToken).Where(x => x.Length > 0).ToArray();
        var wb = b.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(NormToken).Where(x => x.Length > 0).ToArray();
        if (wa.Length == 0 || wb.Length == 0) return false;

        // 1. 정확히 같은 정규화 문장
        if (wa.Length == wb.Length && wa.SequenceEqual(wb)) return true;

        // 2. 짧은 쪽이 긴 쪽에 80% 이상 순서대로 포함되고 길이 차이가 크지 않으면 중복
        var (shorter, longer) = wa.Length <= wb.Length ? (wa, wb) : (wb, wa);
        if (shorter.Length >= 3)
        {
            double lcs = LcsMatchRatio(shorter, longer, longer.Length);
            if (lcs >= 0.82 && (double)shorter.Length / longer.Length >= 0.65)
                return true;
        }
        return false;
    }

    private static List<string> GroupSentences(string text)
    {
        var raw = SentenceSplitRe.Split(text.Trim()).Where(x => !string.IsNullOrWhiteSpace(x)).Select(x => x.Trim()).ToList();
        if (raw.Count == 0) return raw;

        // 창 내부에서 디코더 환각으로 동일 문장이 연속 반복되는 경우 1개만 남기고 제거
        var deduped = new List<string> { raw[0] };
        for (int i = 1; i < raw.Count; i++)
        {
            if (!IsNearDuplicateSentence(deduped[^1], raw[i]))
                deduped.Add(raw[i]);
        }

        if (deduped.Count <= 1) return deduped;
        var grouped = new List<string>();
        string buf = "";
        for (int i = 0; i < deduped.Count; i++)
        {
            var cand = string.IsNullOrEmpty(buf) ? deduped[i] : $"{buf} {deduped[i]}";
            if (i == deduped.Count - 1 || IsCompleteSentence(cand))
            {
                grouped.Add(cand);
                buf = "";
            }
            else
            {
                buf = cand;
            }
        }
        if (!string.IsNullOrEmpty(buf)) grouped.Add(buf);
        return grouped;
    }

    private bool IsDuplicateOfRecentCommittedLocked(string source, string candidate, double currentEndSec)
    {
        // 최근 25초 이내 같은 소스의 최근 6개 확정 행과 중복/거의 동일하면 차단
        int checkedCount = 0;
        for (int i = _segments.Count - 1; i >= 0 && checkedCount < 6; i--)
        {
            var seg = _segments[i];
            if (seg.Source != source || seg.Provisional) continue;
            if (currentEndSec - seg.End > 25.0) break;
            checkedCount++;
            if (IsNearDuplicateSentence(seg.Text, candidate))
                return true;
        }
        return false;
    }

    private static int ComputeStableCharLen(string prevText, string newText)
    {
        var newWords = newText.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (newWords.Length <= OverlapGuardWords || string.IsNullOrWhiteSpace(prevText)) return 0;
        var prevWords = prevText.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        int limit = Math.Min(prevWords.Length, newWords.Length - OverlapGuardWords);
        int matched = 0;
        for (int i = 0; i < limit; i++)
        {
            if (TokensSimilar(NormToken(prevWords[i]), NormToken(newWords[i]))) matched++;
            else break;
        }
        if (matched <= 0) return 0;
        var prefix = string.Join(' ', newWords[..matched]);
        if (prefix.Length < newText.Length && newText[prefix.Length] == ' ')
            return prefix.Length + 1;
        return Math.Min(prefix.Length, newText.Length);
    }

    // Zipformer 결과는 현재 발화의 전체 수정본이다. 창 간 중복 제거를 적용하면 단어가 반복된다.
    public List<TranscriptSegment> UpdateFromStream(string source, double startSec, double endSec, string text, bool endpoint)
    {
        lock (_lock)
        {
            if (_activeIdxBySource.TryGetValue(source, out int index))
            {
                var seg = _segments[index];
                UpdateSegLocked(seg, string.IsNullOrEmpty(text) ? seg.Text : text, endSec, !endpoint);
                if (endpoint) _activeIdxBySource.Remove(source);
            }
            else if (!string.IsNullOrEmpty(text))
            {
                AppendNewLocked(source, $"{SourceLabels.Get(source)} · 실시간 미리보기", startSec, endSec, text, !endpoint);
            }
            return SortedCopyLocked();
        }
    }

    public List<TranscriptSegment> UpdateFromWindow(string source, double startSec, double endSec, string text, bool provisional = true)
    {
        var cleaned = string.Join(' ', (text ?? "").Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).Trim();
        if (string.IsNullOrEmpty(cleaned)) return GetSegments();

        var speaker = $"{SourceLabels.Get(source)} · 실시간 미리보기";

        lock (_lock)
        {
            if (_lastWindowBySource.TryGetValue(source, out var prevWin) && !string.IsNullOrEmpty(prevWin))
                cleaned = RefineWithOverlapConsensus(prevWin, cleaned);
            _lastWindowBySource[source] = cleaned;

            var commTail = _committedTailBySource.GetValueOrDefault(source, "");
            var fresh = StripCommittedOverlap(commTail, cleaned);
            if (string.IsNullOrEmpty(fresh)) return SortedCopyLocked();

            TranscriptSegment? activeSeg = null;
            if (_activeIdxBySource.TryGetValue(source, out var aIdx) && aIdx >= 0 && aIdx < _segments.Count)
                activeSeg = _segments[aIdx];

            if (activeSeg is not null && (startSec - activeSeg.End) >= SentenceGapSec)
            {
                CommitActiveLocked(source);
                activeSeg = null;
                commTail = _committedTailBySource.GetValueOrDefault(source, "");
                fresh = StripCommittedOverlap(commTail, cleaned);
                if (string.IsNullOrEmpty(fresh)) return SortedCopyLocked();
            }

            string combined;
            double rowStart;
            if (activeSeg is not null)
            {
                combined = MergeActiveText(activeSeg.Text, fresh);
                rowStart = activeSeg.Start;
            }
            else
            {
                combined = fresh;
                rowStart = Math.Max(0.0, startSec);
            }

            var sentences = GroupSentences(combined);
            // 최근 25초 이내 이미 확정된 문장과 동일/유사한 환각·중복 문장 제거
            sentences = sentences.Where(s => !IsDuplicateOfRecentCommittedLocked(source, s, endSec)).ToList();
            if (sentences.Count == 0) return SortedCopyLocked();

            bool canCommitPrefix = sentences.Count > 1
                && IsCompleteSentence(sentences[0])
                && (!provisional || sentences.Count >= 3 || sentences[^1].Split(' ', StringSplitOptions.RemoveEmptyEntries).Length > OverlapGuardWords);

            if (canCommitPrefix)
            {
                int totalChars = Math.Max(1, sentences.Sum(s => s.Length));
                double span = Math.Max(0.2, endSec - rowStart);
                double curT = rowStart;
                for (int i = 0; i < sentences.Count - 1; i++)
                {
                    var sent = sentences[i];
                    double sentEnd = Math.Min(endSec, curT + span * ((double)sent.Length / totalChars));
                    if (i == 0 && activeSeg is not null)
                    {
                        UpdateSegLocked(activeSeg, sent, sentEnd, provisional: false);
                        AppendCommittedTailLocked(source, sent);
                        _activeIdxBySource.Remove(source);
                        activeSeg = null;
                    }
                    else
                    {
                        AppendNewLocked(source, speaker, curT, sentEnd, sent, provisional: false);
                        AppendCommittedTailLocked(source, sent);
                    }
                    curT = sentEnd;
                }
                AppendNewLocked(source, speaker, curT, endSec, sentences[^1], provisional: provisional);
                if (!provisional) CommitActiveLocked(source);
                return SortedCopyLocked();
            }

            var only = sentences.Count > 1 ? combined : sentences[0];
            if (activeSeg is not null)
            {
                UpdateSegLocked(activeSeg, only, endSec, provisional: provisional);
            }
            else
            {
                AppendNewLocked(source, speaker, rowStart, endSec, only, provisional: provisional);
                if (_activeIdxBySource.TryGetValue(source, out var ni)) activeSeg = _segments[ni];
            }

            if (activeSeg is not null)
            {
                double dur = activeSeg.End - activeSeg.Start;
                if (!provisional || dur >= MaxRowDurationSec || only.Length >= MaxRowChars)
                    CommitActiveLocked(source);
            }
            return SortedCopyLocked();
        }
    }

    public bool ApplyTranslation(int segmentId, string sourceText, string koText)
    {
        lock (_lock)
        {
            var seg = _segments.FirstOrDefault(s => s.Id == segmentId);
            if (seg is null) return false;
            if (!string.Equals(seg.Text.Trim(), sourceText.Trim(), StringComparison.Ordinal)) return false;
            seg.Translation = koText;
            seg.TranslationSource = sourceText.Trim();
            return true;
        }
    }

    public List<TranscriptSegment> FinalizeAll()
    {
        lock (_lock)
        {
            foreach (var src in _activeIdxBySource.Keys.ToList())
                CommitActiveLocked(src);
            foreach (var seg in _segments)
            {
                seg.Provisional = false;
                seg.StableLen = seg.Text.Length;
            }
            _activeIdxBySource.Clear();
            return SortedCopyLocked();
        }
    }

    public List<TranscriptSegment> GetSegments()
    {
        lock (_lock) return SortedCopyLocked();
    }

    private void UpdateSegLocked(TranscriptSegment seg, string text, double endSec, bool provisional)
    {
        var prev = seg.Text;
        seg.End = Math.Round(Math.Max(seg.End, endSec), 3);
        if (prev != text)
        {
            seg.Text = text;
            // 기존 번역은 새 번역이 도착할 때까지 지우지 않고 유지하여 화면 번쩍임을 방지한다.
        }
        seg.Provisional = provisional;
        seg.StableLen = provisional ? ComputeStableCharLen(prev, text) : text.Length;
    }

    private void CommitActiveLocked(string source)
    {
        if (_activeIdxBySource.Remove(source, out var idx) && idx >= 0 && idx < _segments.Count)
        {
            var seg = _segments[idx];
            seg.Provisional = false;
            seg.StableLen = seg.Text.Length;
            AppendCommittedTailLocked(source, seg.Text);
        }
    }

    private void AppendCommittedTailLocked(string source, string text)
    {
        var prev = _committedTailBySource.GetValueOrDefault(source, "");
        var words = $"{prev} {text}".Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (words.Length > 60) words = words[^60..];
        _committedTailBySource[source] = string.Join(' ', words);
    }

    private void AppendNewLocked(string source, string speaker, double startSec, double endSec, string text, bool provisional)
    {
        var seg = new TranscriptSegment
        {
            Id = _nextId++,
            Start = Math.Round(Math.Max(0.0, startSec), 3),
            End = Math.Round(Math.Max(startSec, endSec), 3),
            Source = source,
            Speaker = speaker,
            Text = text,
            Provisional = provisional,
            StableLen = provisional ? 0 : text.Length
        };
        _segments.Add(seg);
        if (provisional) _activeIdxBySource[source] = _segments.Count - 1;
        else _activeIdxBySource.Remove(source);
    }

    private List<TranscriptSegment> SortedCopyLocked() =>
        _segments.OrderBy(s => s.Start).ThenBy(s => s.Id).Select(s => s.Clone()).ToList();
}
