namespace VoiceWriterNative.Core;

/// <summary>
/// 순수 C# 고속 FFT 로그 멜/MFCC 화자 임베딩 + 계층적 클러스터링 (명세서 7.2).
/// 외부 Python/SciPy 의존성 0%.
/// </summary>
public static class Diarizer
{
    public static List<TranscriptSegment> AssignSpeakers(
        float[] audio16k,
        List<TranscriptSegment> segments,
        string source,
        string speakerCount)
    {
        var srcLabel = SourceLabels.Get(source);
        var outList = segments.Select(s => s.Clone()).ToList();
        if (outList.Count == 0) return outList;

        if (speakerCount == "none")
        {
            foreach (var s in outList) s.Speaker = $"{srcLabel} · 미분류";
            return outList;
        }
        if (speakerCount == "1" || outList.Count == 1)
        {
            foreach (var s in outList) s.Speaker = $"{srcLabel} · 화자 1";
            return outList;
        }

        var embs = new List<double[]>();
        var validIndices = new List<int>();
        for (int i = 0; i < outList.Count; i++)
        {
            var emb = ExtractEmbedding(audio16k, outList[i].Start, outList[i].End);
            if (emb is not null)
            {
                embs.Add(emb);
                validIndices.Add(i);
            }
        }

        if (embs.Count < 2)
        {
            foreach (var s in outList) s.Speaker = $"{srcLabel} · 화자 1";
            return outList;
        }

        int targetK;
        int[] labels;
        if (speakerCount == "auto")
        {
            int maxK = Math.Min(6, embs.Count - 1);
            int bestK = 1;
            double bestScore = 0.22;
            labels = new int[embs.Count];
            for (int k = 2; k <= maxK; k++)
            {
                var cand = AgglomerativeCosine(embs, k);
                double score = SilhouetteCosine(embs, cand);
                if (score > bestScore)
                {
                    bestScore = score;
                    bestK = k;
                    labels = cand;
                }
            }
            targetK = bestK;
        }
        else
        {
            targetK = int.TryParse(speakerCount, out var parsed) ? Math.Clamp(parsed, 1, embs.Count) : 1;
            labels = targetK == 1 ? new int[embs.Count] : AgglomerativeCosine(embs, targetK);
        }

        // 입력별 첫 등장 순서로 화자 1, 2, 3... 번호 재정렬
        var orderMap = new Dictionary<int, int>();
        var assigned = new Dictionary<int, int>();
        int nextNum = 1;
        for (int i = 0; i < validIndices.Count; i++)
        {
            int raw = labels[i];
            if (!orderMap.TryGetValue(raw, out int num))
            {
                num = nextNum++;
                orderMap[raw] = num;
            }
            assigned[validIndices[i]] = num;
        }

        int lastSpk = 1;
        for (int i = 0; i < outList.Count; i++)
        {
            if (assigned.TryGetValue(i, out var spk)) lastSpk = spk;
            outList[i].Speaker = $"{srcLabel} · 화자 {lastSpk}";
        }
        return outList;
    }

    private static double[]? ExtractEmbedding(float[] audio, double startSec, double endSec)
    {
        int s = Math.Max(0, (int)(startSec * 16000));
        int e = Math.Min(audio.Length, (int)(endSec * 16000));
        int len = e - s;
        if (len < 1600) return null;

        const int frameLen = 512;
        const int hop = 160;
        const int nBands = 24;
        int nFrames = (len - frameLen) / hop + 1;
        if (nFrames < 3) return null;

        double rms = 0;
        for (int i = s; i < e; i++) rms += audio[i] * audio[i];
        rms = Math.Sqrt(rms / len) + 1e-8;

        var bandMeans = new double[nBands];
        var bandSq = new double[nBands];
        var re = new double[frameLen];
        var im = new double[frameLen];

        for (int f = 0; f < nFrames; f++)
        {
            int offset = s + f * hop;
            for (int i = 0; i < frameLen; i++)
            {
                double win = 0.5 * (1.0 - Math.Cos(2.0 * Math.PI * i / (frameLen - 1)));
                re[i] = (audio[offset + i] / rms) * win;
                im[i] = 0.0;
            }
            FftInPlace(re, im);

            int half = frameLen / 2;
            for (int b = 0; b < nBands; b++)
            {
                int lo = (b * half) / nBands;
                int hi = Math.Max(lo + 1, ((b + 1) * half) / nBands);
                double energy = 0;
                for (int k = lo; k < hi; k++) energy += re[k] * re[k] + im[k] * im[k];
                double logE = Math.Log(1.0 + energy / (hi - lo));
                bandMeans[b] += logE;
                bandSq[b] += logE * logE;
            }
        }

        var feat = new double[nBands * 2];
        double norm = 0;
        for (int b = 0; b < nBands; b++)
        {
            double mean = bandMeans[b] / nFrames;
            double varVal = Math.Max(0.0, bandSq[b] / nFrames - mean * mean);
            feat[b] = mean;
            feat[nBands + b] = Math.Sqrt(varVal);
            norm += feat[b] * feat[b] + feat[nBands + b] * feat[nBands + b];
        }
        norm = Math.Sqrt(norm);
        if (norm < 1e-8) return null;
        for (int i = 0; i < feat.Length; i++) feat[i] /= norm;
        return feat;
    }

    private static void FftInPlace(double[] re, double[] im)
    {
        int n = re.Length;
        int j = 0;
        for (int i = 1; i < n; i++)
        {
            int bit = n >> 1;
            while ((j & bit) != 0) { j ^= bit; bit >>= 1; }
            j ^= bit;
            if (i < j)
            {
                (re[i], re[j]) = (re[j], re[i]);
                (im[i], im[j]) = (im[j], im[i]);
            }
        }
        for (int len = 2; len <= n; len <<= 1)
        {
            double ang = -2.0 * Math.PI / len;
            double wlenRe = Math.Cos(ang), wlenIm = Math.Sin(ang);
            for (int i = 0; i < n; i += len)
            {
                double wRe = 1.0, wIm = 0.0;
                for (int k = 0; k < len / 2; k++)
                {
                    int u = i + k, v = i + k + len / 2;
                    double vRe = re[v] * wRe - im[v] * wIm;
                    double vIm = re[v] * wIm + im[v] * wRe;
                    re[v] = re[u] - vRe;
                    im[v] = im[u] - vIm;
                    re[u] += vRe;
                    im[u] += vIm;
                    double nextRe = wRe * wlenRe - wIm * wlenIm;
                    wIm = wRe * wlenIm + wIm * wlenRe;
                    wRe = nextRe;
                }
            }
        }
    }

    private static double CosineDist(double[] a, double[] b)
    {
        double dot = 0;
        for (int i = 0; i < a.Length; i++) dot += a[i] * b[i];
        return 1.0 - Math.Clamp(dot, -1.0, 1.0);
    }

    private static int[] AgglomerativeCosine(List<double[]> embs, int k)
    {
        int n = embs.Count;
        var clusters = Enumerable.Range(0, n).Select(i => new List<int> { i }).ToList();
        var dist = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                dist[i, j] = dist[j, i] = CosineDist(embs[i], embs[j]);

        while (clusters.Count > k)
        {
            int bestA = 0, bestB = 1;
            double bestD = double.MaxValue;
            for (int a = 0; a < clusters.Count; a++)
            {
                for (int b = a + 1; b < clusters.Count; b++)
                {
                    double sum = 0;
                    foreach (int ia in clusters[a])
                        foreach (int ib in clusters[b])
                            sum += dist[ia, ib];
                    double avg = sum / (clusters[a].Count * clusters[b].Count);
                    if (avg < bestD) { bestD = avg; bestA = a; bestB = b; }
                }
            }
            clusters[bestA].AddRange(clusters[bestB]);
            clusters.RemoveAt(bestB);
        }

        var labels = new int[n];
        for (int c = 0; c < clusters.Count; c++)
            foreach (int idx in clusters[c])
                labels[idx] = c;
        return labels;
    }

    private static double SilhouetteCosine(List<double[]> embs, int[] labels)
    {
        int n = embs.Count;
        if (labels.Distinct().Count() < 2) return -1.0;
        double total = 0;
        for (int i = 0; i < n; i++)
        {
            double aSum = 0; int aCnt = 0;
            var bSums = new Dictionary<int, (double Sum, int Cnt)>();
            for (int j = 0; j < n; j++)
            {
                if (i == j) continue;
                double d = CosineDist(embs[i], embs[j]);
                if (labels[j] == labels[i]) { aSum += d; aCnt++; }
                else
                {
                    var cur = bSums.GetValueOrDefault(labels[j]);
                    bSums[labels[j]] = (cur.Sum + d, cur.Cnt + 1);
                }
            }
            double a = aCnt > 0 ? aSum / aCnt : 0.0;
            double b = bSums.Values.Min(v => v.Sum / v.Cnt);
            double denom = Math.Max(a, b);
            total += denom > 1e-9 ? (b - a) / denom : 0.0;
        }
        return total / n;
    }
}
