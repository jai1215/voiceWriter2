using System.Net.Http;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace VoiceWriterNative.Core;

/// <summary>
/// 영어 → 한국어 번역기 (영문자만 있는 문장 선별, 실패 시 원문 보존 — 명세서 8장).
/// </summary>
public sealed class EnToKoTranslator
{
    private static readonly Regex LatinRe = new(@"[A-Za-z]", RegexOptions.Compiled);
    private static readonly Regex HangulRe = new(@"[가-힣ㄱ-ㅎㅏ-ㅣ]", RegexOptions.Compiled);
    private static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(12) };

    public static bool IsEnglishOnly(string? text)
    {
        if (string.IsNullOrWhiteSpace(text)) return false;
        return LatinRe.IsMatch(text) && !HangulRe.IsMatch(text);
    }

    public async Task<string> TranslateOneAsync(string englishText, CancellationToken ct = default)
    {
        var q = englishText.Trim();
        if (!IsEnglishOnly(q)) return "";

        var url = $"https://translate.googleapis.com/translate_a/single?client=gtx&sl=en&tl=ko&dt=t&q={Uri.EscapeDataString(q)}";
        using var resp = await Http.GetAsync(url, ct);
        resp.EnsureSuccessStatusCode();
        var body = await resp.Content.ReadAsStringAsync(ct);

        using var doc = JsonDocument.Parse(body);
        if (doc.RootElement.ValueKind != JsonValueKind.Array || doc.RootElement.GetArrayLength() == 0)
            return "";

        var parts = new List<string>();
        foreach (var item in doc.RootElement[0].EnumerateArray())
        {
            if (item.ValueKind == JsonValueKind.Array && item.GetArrayLength() > 0 && item[0].ValueKind == JsonValueKind.String)
            {
                var piece = item[0].GetString();
                if (!string.IsNullOrEmpty(piece)) parts.Add(piece);
            }
        }
        return string.Join("", parts).Trim();
    }

    public async Task TranslateDocumentAsync(
        TranscriptDocument doc,
        Action<double>? onProgress = null,
        CancellationToken ct = default)
    {
        doc.TranslationRequested = true;
        doc.TranslationModel = "en-ko-native";
        doc.TranslationError = null;

        var targets = new List<int>();
        for (int i = 0; i < doc.Segments.Count; i++)
            if (IsEnglishOnly(doc.Segments[i].Text)) targets.Add(i);

        if (targets.Count == 0) return;

        try
        {
            for (int k = 0; k < targets.Count; k++)
            {
                ct.ThrowIfCancellationRequested();
                int idx = targets[k];
                var src = doc.Segments[idx].Text.Trim();
                var ko = await TranslateOneAsync(src, ct);
                if (!string.IsNullOrEmpty(ko))
                {
                    doc.Segments[idx].Translation = ko;
                    doc.Segments[idx].TranslationSource = src;
                }
                onProgress?.Invoke((double)(k + 1) / targets.Count);
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            doc.TranslationError = ex.Message;
            throw;
        }
    }
}
