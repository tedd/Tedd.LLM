// Purpose: attention of decode and of small or unusual prefill batches: query heads against the K and V rows of the KV cache.
// Responsibilities: scores, softmax and weighted sums for a group of query heads that share one KV head, and the dispatch of these groups for successive tokens of one sequence.
// Design intent: each K and V row is read once per group, in storage order. All callers use the same kernel, thus the result does not depend on the batch size, the threads,
// the grouping of the heads or the row layout. FP16 rows are decoded and then use the same arithmetic.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Model;

namespace Tedd.LLM.Kernels;

public static unsafe partial class CpuTensorOps
{
    // Rows per step of the K kernel: 4 x 2 accumulators and 2 query registers.
    private const int KeyRows = 4;

    // Rows per step of the V kernel. Contiguous rows: 8 KB of one head with HeadDim 128. Plain rows: 8, because rows that are 4 KB apart share one 8-way L1 set.
    private const int ValueRows = 16, PlainValueRows = 8;

    /// <summary>One token of one sequence against the positions [StartPos, EndPos).</summary>
    private struct KvAttentionTask
    {
        public float* Q, Out; // [query head][HeadDim]
        public byte* KCache, VCache;
        public KvCacheType KvType;
        public KvLayout Layout;
        public int HeadsPerKv, StartPos, EndPos;
        public float Scale;
    }

    private static bool HasVectorAttention(int headDim) => Avx2.IsSupported && Fma.IsSupported && headDim % 32 == 0;

    /// <summary>Attention of <paramref name="heads"/> query heads from <paramref name="h0"/> that share one KV head.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AttendHeads(ref KvAttentionTask s, int h0, int heads)
    {
        var headDim = s.Layout.HeadDim;
        var output = s.Out + (long)h0 * headDim;
        new Span<float>(output, heads * headDim).Clear();
        var positions = s.EndPos - s.StartPos;
        if (positions <= 0) return;

        // The K kernel writes complete groups of scores, thus up to 3 past the end.
        var stride = (positions + KeyRows + 7) & ~7;
        var scores = (float*)PackedGemm.ThreadScratch.Get(0, (long)stride * heads * sizeof(float));
        var kvHead = h0 / s.HeadsPerKv;
        var q = s.Q + (long)h0 * headDim;
        var vector = HasVectorAttention(headDim);
        if (vector) ScoreKeys(ref s, kvHead, q, heads, scores, stride);
        else ScoreKeysAnyShape(ref s, kvHead, q, heads, scores, stride);
        for (var j = 0; j < heads; j++) SoftmaxInPlace(scores + (long)j * stride, positions);
        if (vector) SumValues(ref s, kvHead, scores, stride, output, heads);
        else SumValuesAnyShape(ref s, kvHead, scores, stride, output, heads);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    private static void ScoreKeys(ref KvAttentionTask s, int kvHead, float* q, int heads, float* scores, int scoreStride)
    {
        const int Ahead = 2 * KeyRows;
        var layout = s.Layout;
        var headDim = layout.HeadDim;
        var f16 = s.KvType == KvCacheType.F16;
        var lineElements = f16 ? 32 : 16;
        var elementSize = f16 ? sizeof(ushort) : sizeof(float);
        long step = layout.RowStep;
        var decoded = stackalloc float[f16 ? KeyRows * headDim : 1];
        var scale = Vector128.Create(s.Scale);
        for (var p = s.StartPos; p < s.EndPos;)
        {
            var runEnd = layout.RunEnd(p, s.EndPos);
            var offset = layout.Offset(p, kvHead);
            while (p < runEnd)
            {
                var n = Math.Min(KeyRows, runEnd - p);
                // A prefetch past the last position is harmless: a prefetch of an invalid address does not fault.
                var ahead = s.KCache + (p + Ahead < runEnd ? offset + Ahead * step : layout.Offset(p + Ahead, kvHead)) * elementSize;
                for (var r = 0; r < KeyRows; r++, ahead += step * elementSize)
                    for (var d = 0; d < headDim; d += lineElements) Sse.Prefetch0(ahead + d * elementSize);

                var k0 = (float*)s.KCache + offset;
                var rowStep = step;
                if (f16)
                {
                    for (var r = 0; r < n; r++) GgmlQuant.DecodeFp16Row((ushort*)s.KCache + offset + r * step, decoded + r * headDim, headDim);
                    k0 = decoded;
                    rowStep = headDim;
                }
                // Missing rows repeat row 0. Their scores are overwritten or not used.
                var k1 = n > 1 ? k0 + rowStep : k0;
                var k2 = n > 2 ? k0 + 2 * rowStep : k0;
                var k3 = n > 3 ? k0 + 3 * rowStep : k0;
                for (var j = 0; j < heads; j++)
                    Sse.Store(scores + (long)j * scoreStride + (p - s.StartPos), Sse.Multiply(DotRows(q + (long)j * headDim, k0, k1, k2, k3, headDim), scale));
                p += n;
                offset += n * step;
            }
        }
    }

    /// <summary>Dot products of q with 4 rows. Each lane has its own accumulators, thus the value for a row does not depend on the other rows.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> DotRows(float* q, float* k0, float* k1, float* k2, float* k3, int n)
    {
        var a0 = Vector256<float>.Zero; var a1 = Vector256<float>.Zero;
        var b0 = Vector256<float>.Zero; var b1 = Vector256<float>.Zero;
        var c0 = Vector256<float>.Zero; var c1 = Vector256<float>.Zero;
        var d0 = Vector256<float>.Zero; var d1 = Vector256<float>.Zero;
        for (nint i = 0; i < n; i += 16)
        {
            var q0 = Avx.LoadVector256(q + i);
            var q1 = Avx.LoadVector256(q + i + 8);
            a0 = Fma.MultiplyAdd(q0, Avx.LoadVector256(k0 + i), a0); a1 = Fma.MultiplyAdd(q1, Avx.LoadVector256(k0 + i + 8), a1);
            b0 = Fma.MultiplyAdd(q0, Avx.LoadVector256(k1 + i), b0); b1 = Fma.MultiplyAdd(q1, Avx.LoadVector256(k1 + i + 8), b1);
            c0 = Fma.MultiplyAdd(q0, Avx.LoadVector256(k2 + i), c0); c1 = Fma.MultiplyAdd(q1, Avx.LoadVector256(k2 + i + 8), c1);
            d0 = Fma.MultiplyAdd(q0, Avx.LoadVector256(k3 + i), d0); d1 = Fma.MultiplyAdd(q1, Avx.LoadVector256(k3 + i + 8), d1);
        }
        var ab = Avx.HorizontalAdd(Avx.Add(a0, a1), Avx.Add(b0, b1));
        var cd = Avx.HorizontalAdd(Avx.Add(c0, c1), Avx.Add(d0, d1));
        var sum = Avx.HorizontalAdd(ab, cd);
        return Sse.Add(sum.GetLower(), sum.GetUpper());
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    private static void SumValues(ref KvAttentionTask s, int kvHead, float* weights, int weightStride, float* output, int heads)
    {
        var layout = s.Layout;
        var headDim = layout.HeadDim;
        var f16 = s.KvType == KvCacheType.F16;
        var maxRows = layout.ChunkShift == 0 ? PlainValueRows : ValueRows;
        long step = layout.RowStep;
        var decoded = stackalloc float[f16 ? maxRows * headDim : 1];
        for (var p = s.StartPos; p < s.EndPos;)
        {
            var runEnd = layout.RunEnd(p, s.EndPos);
            var offset = layout.Offset(p, kvHead);
            while (p < runEnd)
            {
                var n = Math.Min(maxRows, runEnd - p);
                var ahead = (p + maxRows < runEnd ? maxRows * step : layout.Offset(p + maxRows, kvHead) - offset);
                var values = (float*)s.VCache + offset;
                var rowStep = step;
                if (f16)
                {
                    var src = (ushort*)s.VCache + offset;
                    for (var r = 0; r < n; r++, src += step)
                    {
                        for (var d = 0; d < headDim; d += 32) Sse.Prefetch1(src + ahead + d);
                        GgmlQuant.DecodeFp16Row(src, decoded + r * headDim, headDim);
                    }
                    values = decoded;
                    rowStep = headDim;
                    ahead = 0;
                }
                for (var j = 0; j < heads; j += 3)
                    SumRows(values, rowStep, j == 0 ? ahead : 0, n, weights + (long)j * weightStride + (p - s.StartPos), weightStride, output + (long)j * headDim, headDim, Math.Min(3, heads - j));
                p += n;
                offset += n * step;
            }
        }
    }

    /// <summary>
    /// output[h] += sum of weights[h][i] * values[i] over the rows, for 1 to 3 heads. 32-float columns: 3 heads x 4 accumulators + 3 weights fit in 16 YMM registers.
    /// Every lane adds the rows in order, so the split into blocks has no effect on the result.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SumRows(float* values, long rowStep, long prefetchStep, int rows, float* w0, int weightStride, float* output, int headDim, int heads)
    {
        var w1 = w0 + weightStride;
        var w2 = w1 + weightStride;
        for (var d = 0; d < headDim; d += 32)
        {
            var oa = output + d;
            var a0 = Avx.LoadVector256(oa); var a1 = Avx.LoadVector256(oa + 8);
            var a2 = Avx.LoadVector256(oa + 16); var a3 = Avx.LoadVector256(oa + 24);
            var vp = values + d;
            if (heads == 1)
            {
                for (var i = 0; i < rows; i++, vp += rowStep)
                {
                    Sse.Prefetch1(vp + prefetchStep);
                    Sse.Prefetch1(vp + prefetchStep + 16);
                    var w = Vector256.Create(w0[i]);
                    a0 = Fma.MultiplyAdd(Avx.LoadVector256(vp), w, a0);
                    a1 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 8), w, a1);
                    a2 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 16), w, a2);
                    a3 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 24), w, a3);
                }
            }
            else
            {
                var ob = oa + headDim;
                var b0 = Avx.LoadVector256(ob); var b1 = Avx.LoadVector256(ob + 8);
                var b2 = Avx.LoadVector256(ob + 16); var b3 = Avx.LoadVector256(ob + 24);
                if (heads == 2)
                {
                    for (var i = 0; i < rows; i++, vp += rowStep)
                    {
                        Sse.Prefetch1(vp + prefetchStep);
                        Sse.Prefetch1(vp + prefetchStep + 16);
                        var v0 = Avx.LoadVector256(vp); var v1 = Avx.LoadVector256(vp + 8);
                        var v2 = Avx.LoadVector256(vp + 16); var v3 = Avx.LoadVector256(vp + 24);
                        var w = Vector256.Create(w0[i]);
                        a0 = Fma.MultiplyAdd(v0, w, a0); a1 = Fma.MultiplyAdd(v1, w, a1);
                        a2 = Fma.MultiplyAdd(v2, w, a2); a3 = Fma.MultiplyAdd(v3, w, a3);
                        w = Vector256.Create(w1[i]);
                        b0 = Fma.MultiplyAdd(v0, w, b0); b1 = Fma.MultiplyAdd(v1, w, b1);
                        b2 = Fma.MultiplyAdd(v2, w, b2); b3 = Fma.MultiplyAdd(v3, w, b3);
                    }
                }
                else
                {
                    var oc = ob + headDim;
                    var c0 = Avx.LoadVector256(oc); var c1 = Avx.LoadVector256(oc + 8);
                    var c2 = Avx.LoadVector256(oc + 16); var c3 = Avx.LoadVector256(oc + 24);
                    for (var i = 0; i < rows; i++, vp += rowStep)
                    {
                        Sse.Prefetch1(vp + prefetchStep);
                        Sse.Prefetch1(vp + prefetchStep + 16);
                        var w = Vector256.Create(w0[i]);
                        a0 = Fma.MultiplyAdd(Avx.LoadVector256(vp), w, a0);
                        a1 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 8), w, a1);
                        a2 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 16), w, a2);
                        a3 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 24), w, a3);
                        w = Vector256.Create(w1[i]);
                        b0 = Fma.MultiplyAdd(Avx.LoadVector256(vp), w, b0);
                        b1 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 8), w, b1);
                        b2 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 16), w, b2);
                        b3 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 24), w, b3);
                        w = Vector256.Create(w2[i]);
                        c0 = Fma.MultiplyAdd(Avx.LoadVector256(vp), w, c0);
                        c1 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 8), w, c1);
                        c2 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 16), w, c2);
                        c3 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 24), w, c3);
                    }
                    Avx.Store(oc, c0); Avx.Store(oc + 8, c1); Avx.Store(oc + 16, c2); Avx.Store(oc + 24, c3);
                }
                Avx.Store(ob, b0); Avx.Store(ob + 8, b1); Avx.Store(ob + 16, b2); Avx.Store(ob + 24, b3);
            }
            Avx.Store(oa, a0); Avx.Store(oa + 8, a1); Avx.Store(oa + 16, a2); Avx.Store(oa + 24, a3);
        }
    }

    // The two steps for head sizes that are not a multiple of 32 and for CPUs without AVX2 and FMA.

    private static void ScoreKeysAnyShape(ref KvAttentionTask s, int kvHead, float* q, int heads, float* scores, int scoreStride)
    {
        var headDim = s.Layout.HeadDim;
        var decoded = stackalloc float[headDim];
        for (var p = s.StartPos; p < s.EndPos; p++)
        {
            var row = KvRow(ref s, s.KCache, p, kvHead, decoded);
            for (var j = 0; j < heads; j++)
                scores[(long)j * scoreStride + (p - s.StartPos)] = GgmlQuant.VecDotF32(q + (long)j * headDim, row, headDim) * s.Scale;
        }
    }

    private static void SumValuesAnyShape(ref KvAttentionTask s, int kvHead, float* weights, int weightStride, float* output, int heads)
    {
        var headDim = s.Layout.HeadDim;
        var decoded = stackalloc float[headDim];
        for (var p = s.StartPos; p < s.EndPos; p++)
        {
            var row = KvRow(ref s, s.VCache, p, kvHead, decoded);
            for (var j = 0; j < heads; j++)
                MulAddInPlace(output + (long)j * headDim, row, weights[(long)j * weightStride + (p - s.StartPos)], headDim);
        }
    }

    private static float* KvRow(ref KvAttentionTask s, byte* cache, int position, int kvHead, float* decoded)
    {
        var offset = s.Layout.Offset(position, kvHead);
        if (s.KvType != KvCacheType.F16) return (float*)cache + offset;
        GgmlQuant.Fp16ToFp32Bulk((ushort*)cache + offset, decoded, s.Layout.HeadDim);
        return decoded;
    }

    private static void SoftmaxInPlace(float* scores, int n)
    {
        var maxScore = float.NegativeInfinity;
        for (var i = 0; i < n; i++)
            if (scores[i] > maxScore) maxScore = scores[i];

        var idx = 0;
        var sumExp = 0f;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var vMax = Vector256.Create(maxScore);
            var vSum = Vector256<float>.Zero;
            for (; idx <= n - 8; idx += 8)
            {
                var w = GgmlQuant.FastExp256(Avx.Subtract(Avx.LoadVector256(scores + idx), vMax));
                Avx.Store(scores + idx, w);
                vSum = Avx.Add(vSum, w);
            }
            sumExp = HorizontalSum256F(vSum);
        }
        for (; idx < n; idx++)
        {
            var w = MathF.Exp(scores[idx] - maxScore);
            scores[idx] = w;
            sumExp += w;
        }
        ScaleInPlace(scores, n, sumExp > 0f ? 1f / sumExp : 0f);
    }

    // =========================================================================
    // Successive tokens of one sequence
    // =========================================================================

    /// <summary>Largest group of query heads: it bounds the scores of a unit.</summary>
    private const int MaxGroupHeads = 12;

    private struct GqaBatchTask
    {
        public KvAttentionTask First; // The task of the first token.
        public int KvLen, Window, QDim, GroupsPerKv, UnitsPerToken, Units;
        private fixed long _pad[8];
        public int NextUnit;
    }

    private static void GqaBatchWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(GqaBatchTask*)state;
        for (int claim; (claim = Interlocked.Increment(ref s.NextUnit) - 1) < s.Units;)
        {
            // The last token attends to the most positions and goes first.
            var unit = s.Units - 1 - claim;
            var t = unit / s.UnitsPerToken;
            var kvHead = (unit - t * s.UnitsPerToken) / s.GroupsPerKv;
            var group = unit - t * s.UnitsPerToken - kvHead * s.GroupsPerKv;
            var pos = s.First.StartPos + t;
            var sub = s.First;
            sub.Q += (long)t * s.QDim;
            sub.Out += (long)t * s.QDim;
            sub.StartPos = s.Window > 0 ? Math.Max(0, pos - s.Window + 1) : 0;
            sub.EndPos = Math.Min(pos + 1, s.KvLen);
            var h0 = group * sub.HeadsPerKv / s.GroupsPerKv;
            var h1 = (group + 1) * sub.HeadsPerKv / s.GroupsPerKv;
            AttendHeads(ref sub, kvHead * sub.HeadsPerKv + h0, h1 - h0);
        }
    }

    /// <summary>Causal attention of one query token at <paramref name="pos"/> with an optional sliding window. The cache has plain rows [position][KV head][headDim].</summary>
    public static void GqaAttentionSingle(
        float* q, float* kCache, float* vCache, float* attnOut,
        int nHeads, int nKvHeads, int headDim, int pos, int kvLen, int swaWindow, float scale, int threads) =>
        GqaAttentionBatch(q, (byte*)kCache, (byte*)vCache, KvCacheType.F32, attnOut, nHeads, nKvHeads, headDim, pos, 1, kvLen, swaWindow, scale, threads);

    /// <summary>Causal attention of <paramref name="nTok"/> successive query tokens in one dispatch. The cache has plain rows [position][KV head][headDim].</summary>
    public static void GqaAttentionBatch(
        float* q, float* kCache, float* vCache, float* attnOut,
        int nHeads, int nKvHeads, int headDim, int startPos, int nTok, int kvLen, int swaWindow, float scale, int threads) =>
        GqaAttentionBatch(q, (byte*)kCache, (byte*)vCache, KvCacheType.F32, attnOut, nHeads, nKvHeads, headDim, startPos, nTok, kvLen, swaWindow, scale, threads);

    internal static void GqaAttentionBatch(
        float* q, byte* kCache, byte* vCache, KvCacheType kvType, float* attnOut,
        int nHeads, int nKvHeads, int headDim, int startPos, int nTok, int kvLen, int swaWindow, float scale, int threads, KvLayout layout = default)
    {
        // Query heads of one KV head share the rows that they read. Split them only when there are too few units for the threads.
        var headsPerKv = nHeads / nKvHeads;
        var groups = (headsPerKv + MaxGroupHeads - 1) / MaxGroupHeads;
        if (threads > 1)
            groups = Math.Max(groups, nTok == 1 ? Math.Max((headsPerKv + 2) / 3, (4 + nKvHeads - 1) / nKvHeads) : (2 * threads + nTok * nKvHeads - 1) / (nTok * nKvHeads));
        groups = Math.Min(groups, headsPerKv);
        var task = new GqaBatchTask
        {
            First = new KvAttentionTask
            {
                Q = q, Out = attnOut, KCache = kCache, VCache = vCache, KvType = kvType, Layout = layout.OrPlainRows(nKvHeads, headDim),
                HeadsPerKv = headsPerKv, StartPos = startPos, Scale = scale
            },
            KvLen = kvLen, Window = swaWindow, QDim = nHeads * headDim, GroupsPerKv = groups, UnitsPerToken = groups * nKvHeads, Units = nTok * groups * nKvHeads
        };
        var attend = swaWindow > 0 ? Math.Min(swaWindow, kvLen) : kvLen;
        if (threads <= 1 || task.Units <= 2 || (long)attend * nHeads * nTok < 1024) GqaBatchWorker(0, 1, &task);
        else CpuWorkerPool.Shared.Run(Math.Min(threads, task.Units), &GqaBatchWorker, &task, workSharing: true);
    }
}
