using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace VoiceWriterNative.Core;

/// <summary>
/// 100% 오프라인 로컬 ONNX 영어 → 한국어 번역기 (NLLB-200 Distilled 600M quantized ONNX).
/// 인터넷 연결을 전혀 사용하지 않으며, 모델은 [모델 관리]에서 설치/삭제한다.
/// </summary>
public sealed class EnToKoTranslator : IDisposable
{
    public const string DefaultModelKey = "quickmt-en-ko";
    public const string OnnxModelKey = "nllb-200-en-ko";
    private const long EosTokenId = 2;
    private const long UnkTokenId = 3;
    private const int MaxGeneratedTokens = 128;

    private static readonly Regex LatinRe = new(@"[A-Za-z]", RegexOptions.Compiled);
    private static readonly Regex HangulRe = new(@"[가-힣ㄱ-ㅎㅏ-ㅣ]", RegexOptions.Compiled);

    private readonly ModelManager _models;
    private readonly object _sessionLock = new();
    private InferenceSession? _encoder;
    private InferenceSession? _decoder;
    private NllbTokenizer? _tokenizer;
    private string? _loadedDir;

    // QuickMT 상주 UTF-8 워커 프로세스 (모델 1회 로드 -> 초고속 번역 & 한글 인코딩 보장)
    private readonly object _quickMtLock = new();
    private System.Diagnostics.Process? _quickMtProc;
    private string? _quickMtLoadedDir;

    public EnToKoTranslator(ModelManager models)
    {
        _models = models;
    }

    public static bool IsEnglishOnly(string? text)
    {
        if (string.IsNullOrWhiteSpace(text)) return false;
        return LatinRe.IsMatch(text) && !HangulRe.IsMatch(text);
    }

    public bool IsOfflineModelReady(string? modelKey = null)
    {
        var key = string.IsNullOrWhiteSpace(modelKey) ? DefaultModelKey : modelKey;
        return _models.IsModelReady(key);
    }

    public bool IsAnyOfflineModelReady() =>
        _models.IsModelReady(DefaultModelKey) || _models.IsModelReady(OnnxModelKey);

    private void EnsureOnnxLoadedLocked()
    {
        if (!_models.IsModelReady(OnnxModelKey))
            throw new FileNotFoundException(
                "오프라인 ONNX 번역 모델(NLLB-200 En→Ko)이 설치되어 있지 않습니다. [모델 관리]에서 설치해 주세요.");

        var dir = _models.GetModelDir(OnnxModelKey);
        if (_encoder is not null && _decoder is not null && _tokenizer is not null && _loadedDir == dir)
            return;

        DisposeSessionsLocked();

        var opts = new SessionOptions
        {
            IntraOpNumThreads = Math.Max(2, Environment.ProcessorCount / 2),
            InterOpNumThreads = 1,
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
        };

        _tokenizer = NllbTokenizer.Load(Path.Combine(dir, "tokenizer.json"));
        _encoder = new InferenceSession(Path.Combine(dir, "encoder_model_quantized.onnx"), opts);
        _decoder = new InferenceSession(Path.Combine(dir, "decoder_model_quantized.onnx"), opts);
        _loadedDir = dir;
    }

    public Task<string> TranslateOneAsync(string englishText, string? modelKey = null, CancellationToken ct = default) =>
        Task.Run(() => TranslateOne(englishText, modelKey, ct), ct);

    public string TranslateOne(string englishText, string? modelKey = null, CancellationToken ct = default)
    {
        var q = (englishText ?? "").Trim();
        if (!IsEnglishOnly(q)) return "";

        var key = string.IsNullOrWhiteSpace(modelKey) ? DefaultModelKey : modelKey;
        if (key == DefaultModelKey && _models.IsModelReady(DefaultModelKey))
        {
            var quickRes = TryTranslateQuickMtLocal(q, _models.GetModelDir(DefaultModelKey), ct);
            if (!string.IsNullOrEmpty(quickRes)) return quickRes;
            if (!_models.IsModelReady(OnnxModelKey))
                throw new InvalidOperationException(
                    "QuickMT En→Ko 추론에 필요한 로컬 ctranslate2 런타임을 찾지 못했습니다. " +
                    "Python 없이 순수 오프라인 번역을 쓰려면 [모델 관리]에서 'NLLB-200 600M En→Ko (ONNX)'를 설치해 주세요.");
        }

        lock (_sessionLock)
        {
            ct.ThrowIfCancellationRequested();
            EnsureOnnxLoadedLocked();

            var tok = _tokenizer!;
            var enc = _encoder!;
            var dec = _decoder!;

            var srcIds = tok.EncodeEnglish(q);
            int seqLen = srcIds.Length;
            var inputIdsTensor = new DenseTensor<long>(srcIds, new[] { 1, seqLen });
            var attnMask = new long[seqLen];
            Array.Fill(attnMask, 1L);
            var attnMaskTensor = new DenseTensor<long>(attnMask, new[] { 1, seqLen });

            // 1. Encoder 실행
            var encInputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", inputIdsTensor),
                NamedOnnxValue.CreateFromTensor("attention_mask", attnMaskTensor)
            };
            using var encResults = enc.Run(encInputs);
            var hiddenTensor = encResults.First().AsTensor<float>();
            var hiddenDims = hiddenTensor.Dimensions.ToArray();
            var hiddenCopy = new DenseTensor<float>(hiddenTensor.ToArray(), hiddenDims);

            // 2. Decoder 자기회귀 생성 ([eos(2), kor_Hang])
            var generated = new List<long> { EosTokenId, tok.KorLangId };
            int maxSteps = Math.Min(MaxGeneratedTokens, Math.Max(24, seqLen * 3));

            for (int step = 0; step < maxSteps; step++)
            {
                ct.ThrowIfCancellationRequested();
                var decIdsTensor = new DenseTensor<long>(generated.ToArray(), new[] { 1, generated.Count });
                var decInputs = new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor("input_ids", decIdsTensor),
                    NamedOnnxValue.CreateFromTensor("encoder_hidden_states", hiddenCopy),
                    NamedOnnxValue.CreateFromTensor("encoder_attention_mask", attnMaskTensor)
                };

                using var decResults = dec.Run(decInputs);
                var logits = decResults.First().AsTensor<float>();
                int vocabSize = logits.Dimensions[2];
                int lastPos = generated.Count - 1;

                long bestId = EosTokenId;
                float bestScore = float.NegativeInfinity;

                // 간단한 반복 방지 (직전 2토큰 동일 반복 억제)
                long prev1 = generated.Count >= 1 ? generated[^1] : -1;
                long prev2 = generated.Count >= 2 ? generated[^2] : -1;

                for (int v = 0; v < vocabSize; v++)
                {
                    float score = logits[0, lastPos, v];
                    if (v == prev1 && v == prev2) score -= 5.0f;
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestId = v;
                    }
                }

                if (bestId == EosTokenId) break;
                generated.Add(bestId);
            }

            return tok.Decode(generated);
        }
    }

    public void PrepareQuickMt(CancellationToken ct)
    {
        if (_models.IsModelReady(DefaultModelKey))
            TryTranslateQuickMtLocal(null, _models.GetModelDir(DefaultModelKey), ct);
    }

    private string? TryTranslateQuickMtLocal(string? text, string modelDir, CancellationToken ct)
    {
        lock (_quickMtLock)
        {
            ct.ThrowIfCancellationRequested();
            try
            {
                if (_quickMtProc is null || _quickMtProc.HasExited || _quickMtLoadedDir != modelDir)
                {
                    StopQuickMtWorkerLocked();
                    const string script =
                        "import sys, os, json, ctranslate2, sentencepiece as spm; " +
                        "sys.stdin.reconfigure(encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8'); " +
                        "d=sys.argv[1]; " +
                        "tr=ctranslate2.Translator(d, device='cpu', compute_type='int8', inter_threads=2, intra_threads=4); " +
                        "sp_s=spm.SentencePieceProcessor(model_file=os.path.join(d,'src.spm.model')); " +
                        "sp_t=spm.SentencePieceProcessor(model_file=os.path.join(d,'tgt.spm.model')); " +
                        "print(json.dumps({'ready': True}), flush=True)\n" +
                        "for line in sys.stdin:\n" +
                        "  line=line.strip()\n" +
                        "  if not line: continue\n" +
                        "  req=json.loads(line)\n" +
                        "  t=req.get('text','').strip()\n" +
                        "  if not t:\n" +
                        "    print(json.dumps({'ko': ''}, ensure_ascii=False), flush=True); continue\n" +
                        "  res=tr.translate_batch([sp_s.encode(t, out_type=str)], beam_size=4, max_decoding_length=256, no_repeat_ngram_size=3)\n" +
                        "  ko=sp_t.decode(res[0].hypotheses[0]).strip()\n" +
                        "  print(json.dumps({'ko': ko}, ensure_ascii=False), flush=True)";

                    var psi = new System.Diagnostics.ProcessStartInfo("python", $"-X utf8 -u -c \"{script}\" \"{modelDir}\"")
                    {
                        RedirectStandardInput = true,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        UseShellExecute = false,
                        CreateNoWindow = true,
                        StandardInputEncoding = new UTF8Encoding(false),
                        StandardOutputEncoding = new UTF8Encoding(false)
                    };
                    psi.Environment["PYTHONUTF8"] = "1";
                    psi.Environment["PYTHONIOENCODING"] = "utf-8";

                    var proc = System.Diagnostics.Process.Start(psi);
                    if (proc is null) return null;
                    _quickMtProc = proc;
                    proc.BeginErrorReadLine();
                    var readyLine = proc.StandardOutput.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(30), ct).GetAwaiter().GetResult();
                    if (string.IsNullOrEmpty(readyLine))
                    {
                        StopQuickMtWorkerLocked();
                        return null;
                    }
                    _quickMtLoadedDir = modelDir;
                }

                if (text is null) return "";
                var reqJson = JsonSerializer.Serialize(new { text });
                _quickMtProc.StandardInput.WriteLine(reqJson);
                _quickMtProc.StandardInput.Flush();

                var respLine = _quickMtProc.StandardOutput.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(30), ct).GetAwaiter().GetResult();
                if (string.IsNullOrEmpty(respLine))
                {
                    StopQuickMtWorkerLocked();
                    return null;
                }
                using var jdoc = JsonDocument.Parse(respLine);
                return jdoc.RootElement.TryGetProperty("ko", out var koEl) ? koEl.GetString() : null;
            }
            catch
            {
                StopQuickMtWorkerLocked();
                ct.ThrowIfCancellationRequested();
                return null;
            }
        }
    }

    private void StopQuickMtWorkerLocked()
    {
        if (_quickMtProc is not null)
        {
            try { if (!_quickMtProc.HasExited) _quickMtProc.Kill(); } catch { }
            try { _quickMtProc.Dispose(); } catch { }
            _quickMtProc = null;
            _quickMtLoadedDir = null;
        }
    }

    public async Task TranslateDocumentAsync(
        TranscriptDocument doc,
        string? modelKey = null,
        Action<double>? onProgress = null,
        CancellationToken ct = default)
    {
        var key = string.IsNullOrWhiteSpace(modelKey) ? DefaultModelKey : modelKey;
        doc.TranslationRequested = true;
        doc.TranslationModel = key;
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
                var ko = await TranslateOneAsync(src, key, ct);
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

    private void DisposeSessionsLocked()
    {
        try { _encoder?.Dispose(); } catch { }
        try { _decoder?.Dispose(); } catch { }
        _encoder = null;
        _decoder = null;
        _tokenizer = null;
        _loadedDir = null;
    }

    public void Dispose()
    {
        lock (_sessionLock) DisposeSessionsLocked();
        lock (_quickMtLock) StopQuickMtWorkerLocked();
    }

    /// <summary>
    /// HuggingFace tokenizer.json 기반 순수 C# NLLB SentencePiece BPE 토크나이저.
    /// </summary>
    private sealed class NllbTokenizer
    {
        private readonly Dictionary<string, long> _vocab = new(StringComparer.Ordinal);
        private readonly Dictionary<long, string> _idToToken = new();
        private readonly Dictionary<(string, string), int> _mergeRanks = new();
        private readonly HashSet<long> _specialIds = new() { 0, 1, 2, 3 };

        public long EngLangId { get; private set; } = 256047;
        public long KorLangId { get; private set; } = 256098;

        public static NllbTokenizer Load(string tokenizerJsonPath)
        {
            var tok = new NllbTokenizer();
            using var fs = File.OpenRead(tokenizerJsonPath);
            using var jdoc = JsonDocument.Parse(fs);
            var root = jdoc.RootElement;

            // 1. added_tokens (언어 태그 eng_Latn, kor_Hang 등)
            if (root.TryGetProperty("added_tokens", out var added) && added.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in added.EnumerateArray())
                {
                    long id = item.GetProperty("id").GetInt64();
                    string content = item.GetProperty("content").GetString() ?? "";
                    bool special = item.TryGetProperty("special", out var sp) && sp.GetBoolean();
                    tok._vocab[content] = id;
                    tok._idToToken[id] = content;
                    if (special || content.EndsWith("_Latn") || content.EndsWith("_Hang"))
                        tok._specialIds.Add(id);
                    if (content == "eng_Latn") tok.EngLangId = id;
                    if (content == "kor_Hang") tok.KorLangId = id;
                }
            }

            // 2. model.vocab
            if (root.TryGetProperty("model", out var model))
            {
                if (model.TryGetProperty("vocab", out var vocab))
                {
                    if (vocab.ValueKind == JsonValueKind.Object)
                    {
                        foreach (var prop in vocab.EnumerateObject())
                        {
                            long id = prop.Value.GetInt64();
                            tok._vocab[prop.Name] = id;
                            tok._idToToken[id] = prop.Name;
                        }
                    }
                    else if (vocab.ValueKind == JsonValueKind.Array)
                    {
                        long idx = 0;
                        foreach (var pair in vocab.EnumerateArray())
                        {
                            string piece = pair[0].GetString() ?? "";
                            tok._vocab[piece] = idx;
                            tok._idToToken[idx] = piece;
                            idx++;
                        }
                    }
                }

                // 3. model.merges (BPE)
                if (model.TryGetProperty("merges", out var merges) && merges.ValueKind == JsonValueKind.Array)
                {
                    int rank = 0;
                    foreach (var m in merges.EnumerateArray())
                    {
                        if (m.ValueKind == JsonValueKind.String)
                        {
                            var parts = (m.GetString() ?? "").Split(' ');
                            if (parts.Length == 2) tok._mergeRanks[(parts[0], parts[1])] = rank++;
                        }
                        else if (m.ValueKind == JsonValueKind.Array && m.GetArrayLength() == 2)
                        {
                            tok._mergeRanks[(m[0].GetString() ?? "", m[1].GetString() ?? "")] = rank++;
                        }
                    }
                }
            }
            return tok;
        }

        public long[] EncodeEnglish(string text)
        {
            var ids = new List<long> { EngLangId };
            var normalized = "\u2581" + string.Join("\u2581", text.Trim().Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));

            if (_mergeRanks.Count > 0)
            {
                // BPE 병합
                var symbols = normalized.Select(c => c.ToString()).ToList();
                while (symbols.Count >= 2)
                {
                    int bestRank = int.MaxValue;
                    int bestIdx = -1;
                    for (int i = 0; i < symbols.Count - 1; i++)
                    {
                        if (_mergeRanks.TryGetValue((symbols[i], symbols[i + 1]), out int r) && r < bestRank)
                        {
                            bestRank = r;
                            bestIdx = i;
                        }
                    }
                    if (bestIdx < 0) break;
                    symbols[bestIdx] = symbols[bestIdx] + symbols[bestIdx + 1];
                    symbols.RemoveAt(bestIdx + 1);
                }
                foreach (var s in symbols)
                    ids.Add(_vocab.TryGetValue(s, out var id) ? id : UnkTokenId);
            }
            else
            {
                // Unigram 최장 일치 분할 폴백
                int pos = 0;
                while (pos < normalized.Length)
                {
                    int maxLen = Math.Min(24, normalized.Length - pos);
                    long foundId = UnkTokenId;
                    int foundLen = 1;
                    for (int len = maxLen; len >= 1; len--)
                    {
                        var sub = normalized.Substring(pos, len);
                        if (_vocab.TryGetValue(sub, out var id))
                        {
                            foundId = id;
                            foundLen = len;
                            break;
                        }
                    }
                    ids.Add(foundId);
                    pos += foundLen;
                }
            }

            ids.Add(EosTokenId);
            return ids.ToArray();
        }

        public string Decode(IReadOnlyList<long> ids)
        {
            var sb = new StringBuilder();
            foreach (var id in ids)
            {
                if (_specialIds.Contains(id)) continue;
                if (_idToToken.TryGetValue(id, out var piece))
                    sb.Append(piece);
            }
            return sb.ToString().Replace('\u2581', ' ').Trim();
        }
    }
}
