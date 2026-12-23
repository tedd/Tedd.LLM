// Purpose: attention of decode and of small or unusual prefill batches: query heads against the K and V rows of the KV cache.
// Responsibilities: scores, softmax and weighted sums of one block of positions for the queries that share a KV head, the division into these units, and the sum of the blocks.
// Design intent: a unit reads its K and V rows once for all its queries, in storage order, and has a small private result. Thus the workers can share the positions of a long
// context, and the pool can repeat the unit of a late worker. The blocks have fixed positions and all callers use the same kernels, so the result does not depend on the batch
// size, the threads, the division into units or the row layout. FP16 rows are decoded and then use the same arithmetic.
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

    /// <summary>Positions of one unit: 128 KB of K and the same of V for an FP32 head with HeadDim 128. A block starts at a multiple of this number.</summary>
    private const int AttentionBlock = 256;

    // The K kernel writes complete groups of scores, thus up to 3 past the end, and the softmax reads complete vectors.
    private const int BlockStride = AttentionBlock + 8;

    /// <summary>Largest number of queries in a unit: it bounds the scores on the stack.</summary>
    private const int MaxUnitQueries = 12;

    /// <summary>Largest number of query tokens in one dispatch. It bounds the size of the results.</summary>
    private const int MaxQueryTokens = 8;

    /// <summary>Largest number of sequences in one dispatch.</summary>
    internal const int MaxKvSources = 32;

    /// <summary>The KV rows of one sequence. Each of its query tokens attends to the positions up to its own.</summary>
    private struct KvSource
    {
        public byte* K, V;
        public KvCacheType Type;
        public int StartPos; // Position of the first query token
        public int FirstBlock, Blocks; // Blocks that hold the attended positions of all query tokens
        public int FirstUnit;
    }

    [InlineArray(MaxKvSources)]
    private struct KvSources
    {
        private KvSource _first;
    }

    /// <summary>Successive query tokens of one sequence, or one query token of each of several sequences. A query is one head of one token.</summary>
    private struct KvAttentionTask
    {
        public float* Queries; // [source][KV head][token][head of the KV head][HeadDim]
        public float* Results; // [unit][ResultStride]
        public KvLayout Layout;
        public int HeadsPerKv, Tokens, KvLen, Window;
        public float Scale;
        public int Count; // Used sources
        public int Groups; // Groups of the queries that share a KV head
        public int ResultStride;
        public KvSources Sources; // The last field: the pool copies only the used part.

        public readonly int QueriesPerKv => HeadsPerKv * Tokens;
        public readonly int UnitsPerBlock => Layout.KvHeads * Groups;
        public readonly int UsedBytes => sizeof(KvAttentionTask) - (MaxKvSources - Count) * sizeof(KvSource);
        public readonly long QueryFloats => (long)Count * Layout.KvHeads * QueriesPerKv * Layout.HeadDim;

        /// <summary>Divide the work into units and return their number.</summary>
        public int SetUnits(int threads)
        {
            var blocks = 0;
            for (var i = 0; i < Count; i++)
            {
                ref var kv = ref Sources[i];
                kv.FirstBlock = (Window > 0 ? Math.Max(0, kv.StartPos - Window + 1) : 0) / AttentionBlock;
                kv.Blocks = Math.Max(0, (Math.Min(kv.StartPos + Tokens, KvLen) + AttentionBlock - 1) / AttentionBlock - kv.FirstBlock);
                kv.FirstUnit = blocks;
                blocks += kv.Blocks;
            }

            // Each group reads the K and V rows again. Thus use only as many groups as the results and the threads need.
            var resultFloats = Layout.HeadDim + 2;
            var maxCount = Math.Min(MaxUnitQueries, CpuWorkerPool.MaxUnitResultBytes / (resultFloats * sizeof(float)));
            if (maxCount == 0) throw new NotSupportedException($"An attention head of size {Layout.HeadDim} is not supported.");
            Groups = (QueriesPerKv + maxCount - 1) / maxCount;
            if (threads > 1)
            {
                var unitsPerGroup = Math.Max(1, blocks * Layout.KvHeads);
                Groups = Math.Max(Groups, Math.Min((threads + unitsPerGroup - 1) / unitsPerGroup, (QueriesPerKv + 2) / 3));
                if (unitsPerGroup * Groups < 4) Groups = Math.Min(QueriesPerKv, (unitsPerGroup + 3) / unitsPerGroup);
            }
            for (var i = 0; i < Count; i++) Sources[i].FirstUnit *= UnitsPerBlock;
            ResultStride = (QueriesPerKv + Groups - 1) / Groups * resultFloats;
            return blocks * UnitsPerBlock;
        }

        public readonly int GroupStart(int group) => group * QueriesPerKv / Groups;

        /// <summary>Positions of a block that query token <paramref name="token"/> attends to.</summary>
        public readonly void GetRange(in KvSource kv, int token, int block, out int from, out int to)
        {
            var pos = kv.StartPos + token;
            var start = (kv.FirstBlock + block) * AttentionBlock;
            from = Math.Max(start, Window > 0 ? pos - Window + 1 : 0);
            to = Math.Max(from, Math.Min(start + AttentionBlock, Math.Min(pos + 1, KvLen)));
        }
    }

    private static bool HasVectorAttention(int headDim) => Avx2.IsSupported && Fma.IsSupported && headDim % 32 == 0;

    /// <summary>
    /// One block of positions for a group of queries. The result has, per query, the sum of exp(score - maximum) * V, and after all sums, per query, the sum of
    /// these weights and the maximum score. The maximum is that of the block, so that no unit waits for another one.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    private static void ComputeAttentionUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(KvAttentionTask*)task;
        var source = s.Count - 1;
        while (s.Sources[source].FirstUnit > unit) source--;
        ref var kv = ref s.Sources[source];
        unit -= kv.FirstUnit;
        var block = unit / s.UnitsPerBlock;
        var kvHead = (unit - block * s.UnitsPerBlock) / s.Groups;
        var group = unit - block * s.UnitsPerBlock - kvHead * s.Groups;
        var q0 = s.GroupStart(group);
        var count = s.GroupStart(group + 1) - q0;

        var headDim = s.Layout.HeadDim;
        var queries = s.Queries + (((long)source * s.Layout.KvHeads + kvHead) * s.QueriesPerKv + q0) * headDim;
        var sums = (float*)result;
        var totals = sums + (long)count * headDim;
        var weights = stackalloc float[MaxUnitQueries * BlockStride];
        var vector = HasVectorAttention(headDim);
        new Span<float>(sums, count * headDim).Clear();
        for (int q = 0, end; q < count; q = end)
        {
            // The queries of several tokens share the rows of most blocks. Only the first and the last block can have a different range per token.
            var token = (q0 + q) / s.HeadsPerKv;
            s.GetRange(kv, token, block, out var from, out var to);
            for (end = (token + 1) * s.HeadsPerKv - q0; end < count; end += s.HeadsPerKv)
            {
                s.GetRange(kv, ++token, block, out var nextFrom, out var nextTo);
                if (nextFrom != from || nextTo != to) break;
            }
            end = Math.Min(end, count);

            if (from < to)
            {
                if (vector) ScoreKeys(ref s, ref kv, kvHead, from, to, queries + (long)q * headDim, end - q, weights);
                else ScoreKeysAnyShape(ref s, ref kv, kvHead, from, to, queries + (long)q * headDim, end - q, weights);
            }
            for (var i = q; i < end; i++) totals[2 * i] = ExpInPlace(weights + (long)(i - q) * BlockStride, to - from, out totals[2 * i + 1]);
            if (from < to)
            {
                if (vector) SumValues(ref s, ref kv, kvHead, from, to, weights, sums + (long)q * headDim, end - q);
                else SumValuesAnyShape(ref s, ref kv, kvHead, from, to, weights, sums + (long)q * headDim, end - q);
            }
        }
    }

    private static void CommitAttentionUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(KvAttentionTask*)task;
        new ReadOnlySpan<float>(result, s.ResultStride).CopyTo(new Span<float>(s.Results + (long)unit * s.ResultStride, s.ResultStride));
    }

    /// <summary>
    /// Compute all queries of <paramref name="s"/> and write output [source][token][head][HeadDim]. The caller has divided the work with <see cref="KvAttentionTask.SetUnits"/>
    /// and owns the pool. Without a pool, the calling thread does everything. <paramref name="caches"/>: the arrays of all K and V rows, if a late worker may read them after this call.
    /// </summary>
    private static void RunAttention(CpuWorkerPool pool, ref KvAttentionTask s, int units, int threads, float* output, ReadOnlySpan<Array> caches)
    {
        if (pool != null)
            pool.RunUnitsOwned(threads, units, &ComputeAttentionUnit, &CommitAttentionUnit, ref s, canRepeat: !caches.IsEmpty, caches, s.UsedBytes);
        else
            fixed (KvAttentionTask* task = &s)
                for (var u = 0; u < units; u++) ComputeAttentionUnit(task, u, (byte*)(s.Results + (long)u * s.ResultStride));

        var headDim = s.Layout.HeadDim;
        var tokenFloats = (long)s.Layout.KvHeads * s.HeadsPerKv * headDim;
        for (var source = 0; source < s.Count; source++, output += s.Tokens * tokenFloats)
            for (var kvHead = 0; kvHead < s.Layout.KvHeads; kvHead++)
                for (var group = 0; group < s.Groups; group++)
                {
                    var q0 = s.GroupStart(group);
                    var count = s.GroupStart(group + 1) - q0;
                    var blocks = s.Results + (s.Sources[source].FirstUnit + kvHead * (long)s.Groups + group) * s.ResultStride;
                    for (var q = 0; q < count; q++)
                    {
                        var token = (q0 + q) / s.HeadsPerKv;
                        var head = kvHead * s.HeadsPerKv + (q0 + q - token * s.HeadsPerKv);
                        SumBlocks(ref s, blocks, s.Sources[source].Blocks, count, q, output + token * tokenFloats + (long)head * headDim);
                    }
                }
    }

    /// <summary>The attention output of one query from the results of its blocks, in ascending order of the positions.</summary>
    private static void SumBlocks(ref KvAttentionTask s, float* first, int blocks, int count, int q, float* output)
    {
        var headDim = s.Layout.HeadDim;
        var step = (long)s.UnitsPerBlock * s.ResultStride;
        var totals = first + (long)count * headDim + 2 * q;
        var max = float.NegativeInfinity;
        for (var b = 0; b < blocks; b++) max = Math.Max(max, totals[b * step + 1]);
        new Span<float>(output, headDim).Clear();
        var total = 0f;
        for (var b = 0; b < blocks; b++)
        {
            var blockMax = totals[b * step + 1];
            if (blockMax == float.NegativeInfinity) continue; // No position of this block, or no finite score
            var factor = MathF.Exp(blockMax - max);
            total += factor * totals[b * step];
            MulAddInPlace(output, first + b * step + (long)q * headDim, factor, headDim);
        }
        ScaleInPlace(output, headDim, total > 0f ? 1f / total : 0f);
    }

    /// <summary>x[i] = exp(x[i] - max) for the first <paramref name="n"/> values. Returns the sum. Reads and writes complete vectors.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float ExpInPlace(float* x, int n, out float max)
    {
        max = float.NegativeInfinity;
        if (n <= 0) return 0f;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            // Lanes past the end count as minus infinity, and their result is 0.
            var tail = Avx2.CompareGreaterThan(Vector256.Create(((n - 1) & 7) + 1), Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7)).AsSingle();
            var last = x + ((n - 1) & ~7);
            var vMax = Avx.BlendVariable(Vector256.Create(float.NegativeInfinity), Avx.LoadVector256(last), tail);
            for (var p = x; p < last; p += 8) vMax = Avx.Max(vMax, Avx.LoadVector256(p));
            var half = Sse.Max(vMax.GetLower(), vMax.GetUpper());
            half = Sse.Max(half, Sse.MoveHighToLow(half, half));
            max = Sse.MaxScalar(half, Sse.Shuffle(half, half, 0x55)).ToScalar();

            vMax = Vector256.Create(max);
            var vSum = Vector256<float>.Zero;
            for (var p = x; p <= last; p += 8)
            {
                var w = GgmlQuant.FastExp256(Avx.Subtract(Avx.LoadVector256(p), vMax));
                if (p == last) w = Avx.And(w, tail);
                Avx.Store(p, w);
                vSum = Avx.Add(vSum, w);
            }
            return HorizontalSum256F(vSum);
        }

        for (var i = 0; i < n; i++) max = Math.Max(max, x[i]);
        var sum = 0f;
        for (var i = 0; i < n; i++)
        {
            x[i] = MathF.Exp(x[i] - max);
            sum += x[i];
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    private static void ScoreKeys(ref KvAttentionTask s, ref KvSource kv, int kvHead, int from, int to, float* q, int queries, float* scores)
    {
        const int Ahead = 2 * KeyRows;
        var layout = s.Layout;
        var headDim = layout.HeadDim;
        var f16 = kv.Type == KvCacheType.F16;
        var lineElements = f16 ? 32 : 16;
        var elementSize = f16 ? sizeof(ushort) : sizeof(float);
        long step = layout.RowStep;
        var decoded = stackalloc float[f16 ? KeyRows * headDim : 1];
        var scale = Vector128.Create(s.Scale);
        for (var p = from; p < to;)
        {
            var runEnd = layout.RunEnd(p, to);
            var offset = layout.Offset(p, kvHead);
            while (p < runEnd)
            {
                var n = Math.Min(KeyRows, runEnd - p);
                if (p + Ahead < to)
                {
                    // A prefetch past the last position is harmless: a prefetch of an invalid address does not fault.
                    var ahead = kv.K + (p + Ahead < runEnd ? offset + Ahead * step : layout.Offset(p + Ahead, kvHead)) * elementSize;
                    for (var r = 0; r < KeyRows; r++, ahead += step * elementSize)
                        for (var d = 0; d < headDim; d += lineElements) Sse.Prefetch0(ahead + d * elementSize);
                }

                var k0 = (float*)kv.K + offset;
                var rowStep = step;
                if (f16)
                {
                    for (var r = 0; r < n; r++) GgmlQuant.DecodeFp16Row((ushort*)kv.K + offset + r * step, decoded + r * headDim, headDim);
                    k0 = decoded;
                    rowStep = headDim;
                }
                // Missing rows repeat row 0. Their scores are overwritten or not used.
                var k1 = n > 1 ? k0 + rowStep : k0;
                var k2 = n > 2 ? k0 + 2 * rowStep : k0;
                var k3 = n > 3 ? k0 + 3 * rowStep : k0;
                for (var j = 0; j < queries; j++)
                    Sse.Store(scores + (long)j * BlockStride + (p - from), Sse.Multiply(DotRows(q + (long)j * headDim, k0, k1, k2, k3, headDim), scale));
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
    private static void SumValues(ref KvAttentionTask s, ref KvSource kv, int kvHead, int from, int to, float* weights, float* output, int queries)
    {
        var layout = s.Layout;
        var headDim = layout.HeadDim;
        var f16 = kv.Type == KvCacheType.F16;
        var maxRows = layout.ChunkShift == 0 ? PlainValueRows : ValueRows;
        long step = layout.RowStep;
        var decoded = stackalloc float[f16 ? maxRows * headDim : 1];
        for (var p = from; p < to;)
        {
            var runEnd = layout.RunEnd(p, to);
            var offset = layout.Offset(p, kvHead);
            while (p < runEnd)
            {
                var n = Math.Min(maxRows, runEnd - p);
                var ahead = p + maxRows >= to ? 0 : p + maxRows < runEnd ? maxRows * step : layout.Offset(p + maxRows, kvHead) - offset;
                var values = (float*)kv.V + offset;
                var rowStep = step;
                if (f16)
                {
                    var src = (ushort*)kv.V + offset;
                    for (var r = 0; r < n; r++, src += step)
                    {
                        for (var d = 0; d < headDim; d += 32) Sse.Prefetch1(src + ahead + d);
                        GgmlQuant.DecodeFp16Row(src, decoded + r * headDim, headDim);
                    }
                    values = decoded;
                    rowStep = headDim;
                    ahead = 0;
                }
                for (var j = 0; j < queries; j += 3)
                    SumRows(values, rowStep, j == 0 ? ahead : 0, n, weights + (long)j * BlockStride + (p - from), BlockStride, output + (long)j * headDim, headDim, Math.Min(3, queries - j));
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

    private static void ScoreKeysAnyShape(ref KvAttentionTask s, ref KvSource kv, int kvHead, int from, int to, float* q, int queries, float* scores)
    {
        var headDim = s.Layout.HeadDim;
        var decoded = stackalloc float[headDim];
        for (var p = from; p < to; p++)
        {
            var row = KvRow(ref s, kv.Type, kv.K, p, kvHead, decoded);
            for (var j = 0; j < queries; j++)
                scores[(long)j * BlockStride + (p - from)] = GgmlQuant.VecDotF32(q + (long)j * headDim, row, headDim) * s.Scale;
        }
    }

    private static void SumValuesAnyShape(ref KvAttentionTask s, ref KvSource kv, int kvHead, int from, int to, float* weights, float* output, int queries)
    {
        var headDim = s.Layout.HeadDim;
        var decoded = stackalloc float[headDim];
        for (var p = from; p < to; p++)
        {
            var row = KvRow(ref s, kv.Type, kv.V, p, kvHead, decoded);
            for (var j = 0; j < queries; j++)
                MulAddInPlace(output + (long)j * headDim, row, weights[(long)j * BlockStride + (p - from)], headDim);
        }
    }

    private static float* KvRow(ref KvAttentionTask s, KvCacheType type, byte* cache, int position, int kvHead, float* decoded)
    {
        var offset = s.Layout.Offset(position, kvHead);
        if (type != KvCacheType.F16) return (float*)cache + offset;
        GgmlQuant.Fp16ToFp32Bulk((ushort*)cache + offset, decoded, s.Layout.HeadDim);
        return decoded;
    }

    // =========================================================================
    // Successive tokens of one sequence
    // =========================================================================

    /// <summary>Causal attention of one query token at <paramref name="pos"/> with an optional sliding window. The cache has plain rows [position][KV head][headDim].</summary>
    public static void GqaAttentionSingle(
        float* q, float* kCache, float* vCache, float* attnOut,
        int nHeads, int nKvHeads, int headDim, int pos, int kvLen, int swaWindow, float scale, int threads) =>
        GqaAttentionBatch(q, (byte*)kCache, (byte*)vCache, KvCacheType.F32, attnOut, nHeads, nKvHeads, headDim, pos, 1, kvLen, swaWindow, scale, threads);

    /// <summary>Causal attention of <paramref name="nTok"/> successive query tokens. The cache has plain rows [position][KV head][headDim].</summary>
    public static void GqaAttentionBatch(
        float* q, float* kCache, float* vCache, float* attnOut,
        int nHeads, int nKvHeads, int headDim, int startPos, int nTok, int kvLen, int swaWindow, float scale, int threads) =>
        GqaAttentionBatch(q, (byte*)kCache, (byte*)vCache, KvCacheType.F32, attnOut, nHeads, nKvHeads, headDim, startPos, nTok, kvLen, swaWindow, scale, threads);

    /// <summary>The same for any row layout. <paramref name="caches"/>: the arrays of <paramref name="kCache"/> and <paramref name="vCache"/>, see <see cref="RunAttention"/>.</summary>
    internal static void GqaAttentionBatch(
        float* q, byte* kCache, byte* vCache, KvCacheType kvType, float* attnOut,
        int nHeads, int nKvHeads, int headDim, int startPos, int nTok, int kvLen, int swaWindow, float scale, int threads,
        KvLayout layout = default, ReadOnlySpan<Array> caches = default)
    {
        var attend = swaWindow > 0 ? Math.Min(swaWindow, kvLen) : kvLen;
        if ((long)attend * nHeads * nTok < 1024) threads = 1;
        var qDim = (long)nHeads * headDim;
        for (var t0 = 0; t0 < nTok; t0 += MaxQueryTokens)
        {
            var task = new KvAttentionTask
            {
                Layout = layout.OrPlainRows(nKvHeads, headDim), HeadsPerKv = nHeads / nKvHeads, Tokens = Math.Min(MaxQueryTokens, nTok - t0),
                KvLen = kvLen, Window = swaWindow, Scale = scale, Count = 1
            };
            task.Sources[0] = new KvSource { K = kCache, V = vCache, Type = kvType, StartPos = startPos + t0 };
            var units = task.SetUnits(threads);
            var pool = threads > 1 && units > 2 && CpuWorkerPool.Shared.TryAcquire() ? CpuWorkerPool.Shared : null;
            try
            {
                AllocateAttention(pool, ref task, units);
                var heads = task.HeadsPerKv;
                var target = task.Queries;
                for (var kvHead = 0; kvHead < nKvHeads; kvHead++)
                    for (var t = t0; t < t0 + task.Tokens; t++, target += heads * headDim)
                        new ReadOnlySpan<float>(q + t * qDim + (long)kvHead * heads * headDim, heads * headDim).CopyTo(new Span<float>(target, heads * headDim));
                RunAttention(pool, ref task, units, threads, attnOut + t0 * qDim, caches);
            }
            finally
            {
                pool?.Release();
            }
        }
    }

    /// <summary>Queries and results are in the scratch buffer of the pool, which stays allocated while a late worker reads it.</summary>
    private static void AllocateAttention(CpuWorkerPool pool, ref KvAttentionTask s, int units)
    {
        var queryBytes = (s.QueryFloats * sizeof(float) + 63) & ~63L;
        var bytes = queryBytes + (long)units * s.ResultStride * sizeof(float);
        var scratch = pool != null ? pool.GetAlignedScratchA((nuint)bytes) : PackedGemm.ThreadScratch.Get(0, bytes);
        s.Queries = (float*)scratch;
        s.Results = (float*)(scratch + queryBytes);
    }
}
