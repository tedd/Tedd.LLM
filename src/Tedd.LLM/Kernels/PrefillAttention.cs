// Purpose: prefill attention on AVX2+FMA CPUs as two register-blocked float GEMMs: scores = K * Q^T, output = softmax(scores)^T * V.
// Responsibilities: normalize and rotate K, store K and V in the KV cache, pack them per KV head, normalize, rotate and interleave the queries of 16 tokens, and run a 6x16 FMA kernel with causal and sliding-window masks.
// Design intent: K and V are read once per 16 tokens instead of once per token (MEM-11), every lane belongs to one token so the softmax is vertical (SIMD-09), and a worker stays on one KV head while that head has work.
// Only K and V are shared between workers. The queries, scores and sums of a tile stay in the private memory of the worker that computes it, so the caller can compute the tile of a late worker again.
// The result differs from CpuTensorOps.GqaAttentionBatch only by rounding. That operator stays the path for small batches and other shapes.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Model;

namespace Tedd.LLM.Kernels;

/// <summary>Inputs and geometry of the attention of one layer for a batch of prompt tokens.</summary>
internal unsafe struct PrefillAttentionArgs
{
    /// <summary>Projected queries [token][head][HeadDim], before normalization and RoPE. With <see cref="GatedQ"/>: [token][head][2][HeadDim], a query and an output gate per head.</summary>
    public float* Q;

    /// <summary>Multiply the output of each head by the sigmoid of its gate (Qwen3.5).</summary>
    public bool GatedQ;

    /// <summary>Attention output [token][head][HeadDim].</summary>
    public float* Out;

    /// <summary>Projected keys and values [token][KV head][HeadDim], before normalization and RoPE. Null when the KV cache already has the rows of these tokens.</summary>
    public float* K, V;

    /// <summary>KV cache rows. The rows of K and V are stored at StartPos.</summary>
    public byte* KCache, VCache;
    public KvCacheType KvType;

    /// <summary>Row order of the KV cache. The default is plain rows.</summary>
    public KvLayout Layout;

    /// <summary>Optional RMSNorm weights of the queries and keys.</summary>
    public float* QNormW, KNormW;

    /// <summary>RMSNorm of the values without a weight (Gemma 4).</summary>
    public bool NormalizeV;

    /// <summary>RoPE tables [position][RotDim / 2].</summary>
    public float* Cos, Sin;
    public RopeMode RopeMode;
    public int Tokens, StartPos, Heads, KvHeads, HeadDim, RotDim;

    /// <summary>Sliding window in positions, or 0 for full causal attention.</summary>
    public int Window;
    public float Eps, Scale;
}

[SkipLocalsInit]
internal static unsafe class PrefillAttention
{
    /// <summary>Tokens per tile: 2 YMM registers.</summary>
    internal const int Lanes = 16;

    /// <summary>Smallest batch that was measured. The gain is a few percent without earlier positions, and more than 50% with 1000 of them.</summary>
    internal const int MinTokens = 8;

    // Rows of the micro-kernel: 6 x 2 accumulators, 2 loads and 1 broadcast use 15 of the 16 YMM registers.
    private const int KernelRows = 6;

    // Positions per value block: 8 KB of weights and 8 KB of one value column stay in L1 for the 16 tokens of a tile.
    private const int BlockPositions = 128;

    // Positions of one unit of the preparation
    private const int PackPositions = 16;

    internal static bool Supports(int heads, int kvHeads, int headDim) =>
        Avx2.IsSupported && Fma.IsSupported && headDim % 16 == 0 && heads % kvHeads == 0;

    [StructLayout(LayoutKind.Sequential)]
    private struct Job
    {
        public PrefillAttentionArgs A;
        public int HeadsPerKv, Tiles, Blocks;
        // Packed positions: [LowPos, LowPos + Positions).
        public int LowPos, Positions;
        // KP[kv head][position][HeadDim], VP[kv head][column of 16 floats][position][16].
        public float* KP, VP;
        public long ColumnStride;
    }

    /// <summary>
    /// Run the attention in one dispatch. The caller checks <see cref="Supports"/> and <see cref="MinTokens"/>. <paramref name="inputs"/>: the managed arrays of Q, K, V, the
    /// KV cache and the RoPE tables. Without them, the caller waits for each late worker.
    /// </summary>
    internal static void Run(in PrefillAttentionArgs args, int threads, params ReadOnlySpan<Array> inputs)
    {
        Job job = default;
        job.A = args;
        job.A.Layout = args.Layout.OrPlainRows(args.KvHeads, args.HeadDim);
        job.HeadsPerKv = args.Heads / args.KvHeads;
        job.Tiles = (args.Tokens + Lanes - 1) / Lanes;
        job.LowPos = FirstPosition(args, args.StartPos);
        job.Positions = args.StartPos + args.Tokens - job.LowPos;
        job.Blocks = (job.Positions + PackPositions - 1) / PackPositions;
        // An odd number of lines per column puts the columns of one position in different L1 sets.
        job.ColumnStride = (job.Positions | 1) * 16L;

        var kFloats = (long)args.KvHeads * job.Positions * args.HeadDim;
        var vFloats = args.KvHeads * (args.HeadDim / 16) * job.ColumnStride;
        var bytes = (kFloats + vFloats) * sizeof(float);
        var units = args.KvHeads * job.HeadsPerKv * job.Tiles;
        var blocks = args.KvHeads * job.Blocks;
        // The sums of a tile and their scales, the interleaved queries, and the scores
        var resultBytes = (2L * Lanes * args.HeadDim + Lanes + (long)job.Positions * Lanes) * sizeof(float);
        resultBytes = Math.Max(resultBytes, PackPositions * args.HeadDim * (2L * sizeof(float) + 2L * sizeof(ushort)));

        var pool = CpuWorkerPool.Shared;
        var acquired = pool.TryAcquire();
        try
        {
            var buf = acquired ? pool.GetAlignedScratchA((nuint)bytes) : PackedGemm.ThreadScratch.Get(1, bytes);
            job.KP = (float*)buf;
            job.VP = job.KP + kFloats;
            if (acquired)
            {
                // Also a slow core computes 5 products per nanosecond. K and V of a head stay in the L2 caches of the workers that start there.
                var slowest = 2L * Lanes * args.HeadDim * job.Positions / 5_000;
                pool.RunUnitsOwned(threads, units, &AttendTile, &CommitTile, ref job, canRepeat: !inputs.IsEmpty, inputs, resultBytes: resultBytes,
                    maxLateMicroseconds: (int)Math.Clamp(slowest, 100, 10_000), prepare: &PackBlock, commitPrepared: &CommitBlock, prepareUnits: blocks, canRepeatPrepare: !inputs.IsEmpty,
                    ranges: args.KvHeads <= CpuWorkerPool.MaxUnitRanges ? args.KvHeads : 1);
            }
            else
            {
                var memory = PackedGemm.ThreadScratch.Get(0, resultBytes);
                for (var u = 0; u < blocks; u++)
                {
                    PackBlock(&job, u, memory);
                    CommitBlock(&job, u, memory);
                }
                for (var u = 0; u < units; u++)
                {
                    AttendTile(&job, u, memory);
                    CommitTile(&job, u, memory);
                }
            }
        }
        finally
        {
            if (acquired) pool.Release();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FirstPosition(in PrefillAttentionArgs a, int pos) => a.Window > 0 ? Math.Max(0, pos - a.Window + 1) : 0;

    // =========================================================================
    // Preparation: store and pack K and V
    // =========================================================================

    /// <summary>
    /// The K and V rows of 16 positions of one KV head, in the private memory of a worker. The rows of new tokens are computed with the operators of the per-token
    /// path, so the cache content is identical. For an F16 cache, KHalf and VHalf are the rows of the new tokens for the cache, and K and V are their decoded values.
    /// </summary>
    private struct PackedRows(ref Job j, int unit, byte* memory)
    {
        private readonly int _headDim = j.A.HeadDim;
        public readonly int KvHead = unit / j.Blocks;
        public readonly int Start = unit % j.Blocks * PackPositions, End = Math.Min(j.Positions, (unit % j.Blocks + 1) * PackPositions);
        public readonly float* K(int p) => (float*)memory + (p - Start) * _headDim;
        public readonly float* V(int p) => K(p) + PackPositions * _headDim;
        public readonly byte* KHalf(int p) => (byte*)((ushort*)((float*)memory + 2 * PackPositions * _headDim) + (p - Start) * _headDim);
        public readonly byte* VHalf(int p) => KHalf(p) + PackPositions * _headDim * sizeof(ushort);
    }

    /// <summary>Compute or load 16 positions of K and V of one KV head. No tile starts before all blocks are complete.</summary>
    private static void PackBlock(void* task, int unit, byte* memory)
    {
        ref var j = ref *(Job*)task;
        ref var a = ref j.A;
        var headDim = a.HeadDim;
        var rows = new PackedRows(ref j, unit, memory);
        for (var p = rows.Start; p < rows.End; p++)
        {
            var pos = j.LowPos + p;
            float* k = rows.K(p), v = rows.V(p);
            byte* kHalf = a.KCache, vHalf = a.VCache;
            var offset = a.Layout.Offset(pos, rows.KvHead);
            if (pos >= a.StartPos && a.K != null)
            {
                var source = ((long)(pos - a.StartPos) * a.KvHeads + rows.KvHead) * headDim;
                NormalizeAndRotate(ref a, a.K + source, a.KNormW, k, pos);
                if (a.NormalizeV) CpuTensorOps.RmsNorm(a.V + source, null, v, headDim, a.Eps);
                else Copy(a.V + source, v, headDim);
                if (a.KvType != KvCacheType.F16) continue;
                CpuTensorOps.StoreKvRow(k, kHalf = rows.KHalf(p), a.KvType, 0, headDim);
                CpuTensorOps.StoreKvRow(v, vHalf = rows.VHalf(p), a.KvType, 0, headDim);
                offset = 0;
            }
            if (a.KvType == KvCacheType.F16)
            {
                GgmlQuant.DecodeFp16Row((ushort*)kHalf + offset, k, headDim);
                GgmlQuant.DecodeFp16Row((ushort*)vHalf + offset, v, headDim);
            }
            else
            {
                Copy((float*)a.KCache + offset, k, headDim);
                Copy((float*)a.VCache + offset, v, headDim);
            }
        }
    }

    /// <summary>Write a block to the panels, and its new rows to the KV cache.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void CommitBlock(void* task, int unit, byte* memory)
    {
        ref var j = ref *(Job*)task;
        ref var a = ref j.A;
        var headDim = a.HeadDim;
        var rows = new PackedRows(ref j, unit, memory);
        var isHalf = a.KvType == KvCacheType.F16;
        var elementBytes = isHalf ? sizeof(ushort) : sizeof(float);
        for (var p = rows.Start; p < rows.End; p++)
        {
            var pos = j.LowPos + p;
            float* k = rows.K(p), v = rows.V(p);
            if (pos >= a.StartPos && a.K != null)
            {
                var offset = a.Layout.Offset(pos, rows.KvHead) * elementBytes;
                long bytes = headDim * elementBytes;
                Buffer.MemoryCopy(isHalf ? rows.KHalf(p) : k, a.KCache + offset, bytes, bytes);
                Buffer.MemoryCopy(isHalf ? rows.VHalf(p) : v, a.VCache + offset, bytes, bytes);
            }
            Copy(k, j.KP + ((long)rows.KvHead * j.Positions + p) * headDim, headDim);
            var column = j.VP + rows.KvHead * (headDim / 16) * j.ColumnStride + p * 16L;
            for (var d = 0; d < headDim; d += 16, column += j.ColumnStride)
            {
                Avx.Store(column, Avx.LoadVector256(v + d));
                Avx.Store(column + 8, Avx.LoadVector256(v + d + 8));
            }
        }
    }

    private static void Copy(float* source, float* target, int count) => new ReadOnlySpan<float>(source, count).CopyTo(new Span<float>(target, count));

    /// <summary>row = RoPE(RmsNorm(src)) at position <paramref name="pos"/>.</summary>
    private static void NormalizeAndRotate(ref PrefillAttentionArgs a, float* src, float* normW, float* row, int pos)
    {
        var half = a.RotDim / 2;
        var table = (long)pos * half;
        if (normW != null) CpuTensorOps.RmsNorm(src, normW, row, a.HeadDim, a.Eps);
        else Copy(src, row, a.HeadDim);
        CpuTensorOps.ApplyRoPEWithTables(row, 1, a.HeadDim, half, a.RopeMode, a.Cos + table, a.Sin + table);
    }

    // =========================================================================
    // Units: one query head for 16 tokens
    // =========================================================================

    /// <summary>The KV head, the query head and the tile of a unit. The last tile attends to the most positions and goes first.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static (int KvHead, int Head, int Tile) Locate(ref Job j, int unit)
    {
        var (g, u) = Math.DivRem(unit, j.HeadsPerKv * j.Tiles);
        var (tile, h) = Math.DivRem(u, j.HeadsPerKv);
        return (g, g * j.HeadsPerKv + h, j.Tiles - 1 - tile);
    }

    private static void AttendTile(void* task, int unit, byte* memory)
    {
        ref var j = ref *(Job*)task;
        var (g, h, tile) = Locate(ref j, unit);
        ref var a = ref j.A;
        var headDim = a.HeadDim;
        var rows = (float*)memory;
        var invSum = rows + Lanes * headDim;
        var queries = invSum + Lanes;
        var scores = queries + Lanes * headDim;
        var queryStride = a.GatedQ ? 2 * headDim : headDim;
        var t0 = tile * Lanes;
        var n = Math.Min(Lanes, a.Tokens - t0);
        var tilePos = a.StartPos + t0;
        var first = FirstPosition(a, tilePos);
        var len = tilePos + n - first;
        var skip = first - j.LowPos;

        for (var t = 0; t < n; t++)
            NormalizeAndRotate(ref a, a.Q + ((long)(t0 + t) * a.Heads + h) * queryStride, a.QNormW, rows + t * headDim, tilePos + t);
        new Span<float>(rows + n * headDim, (Lanes - n) * headDim).Clear();
        InterleaveQueries(rows, headDim, a.Scale, queries);

        // scores[p][t] = K[p] * Q[t]
        var k = j.KP + ((long)g * j.Positions + skip) * headDim;
        for (var p = 0; p < len; p += KernelRows)
            MultiplyRows(Math.Min(KernelRows, len - p), k + (long)p * headDim, headDim, 1, queries, headDim, scores + (long)p * Lanes, Lanes, add: false);

        for (var lane = 0; lane < n; lane += 8)
            Softmax8(scores + lane, len, first - tilePos - lane, n - lane, a.Window, invSum + lane);

        // rows[t] = sum over p of weight[p][t] * V[p] (overwrite on p == 0 instead of clearing rows first)
        var v = j.VP + g * (headDim / 16) * j.ColumnStride + skip * 16L;
        if (len <= 0)
        {
            new Span<float>(rows, n * headDim).Clear();
        }
        else
        {
            for (var p = 0; p < len; p += BlockPositions)
            {
                var depth = Math.Min(BlockPositions, len - p);
                var add = p > 0;
                for (var c = 0; c < headDim / 16; c++)
                    for (var t = 0; t < n; t += KernelRows)
                        MultiplyRows(Math.Min(KernelRows, n - t), scores + (long)p * Lanes + t, 1, Lanes, v + c * j.ColumnStride + p * 16L, depth, rows + t * headDim + c * 16, headDim, add: add);
            }
        }
    }

    private static void CommitTile(void* task, int unit, byte* memory)
    {
        ref var j = ref *(Job*)task;
        var (_, h, tile) = Locate(ref j, unit);
        ref var a = ref j.A;
        var headDim = a.HeadDim;
        var rows = (float*)memory;
        var invSum = rows + Lanes * headDim;
        for (var t = 0; t < Math.Min(Lanes, a.Tokens - tile * Lanes); t++)
        {
            var row = (long)(tile * Lanes + t) * a.Heads + h;
            WriteOutput(rows + t * headDim, invSum[t], a.GatedQ ? a.Q + (2 * row + 1) * headDim : null, a.Out + row * headDim, headDim);
        }
    }

    /// <summary>panel[d][t] = scale * rows[t][d]. With the scale in the queries, the kernel gives the final scores.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void InterleaveQueries(float* rows, int headDim, float scale, float* panel)
    {
        Vector256<int>* v = stackalloc Vector256<int>[8];
        var s = Vector256.Create(scale);
        for (var half = 0; half < 2; half++, rows += 8L * headDim, panel += 8)
        {
            for (var d = 0; d < headDim; d += 8)
            {
                for (var t = 0; t < 8; t++) v[t] = Avx.Multiply(Avx.LoadVector256(rows + (long)t * headDim + d), s).AsInt32();
                Transpose8x8(v);
                for (var i = 0; i < 8; i++) Avx.Store((int*)(panel + (long)(d + i) * Lanes), v[i]);
            }
        }
    }

    /// <summary>
    /// Vertical softmax of 8 tokens: lane t of row p is the score of token t for position p. Row 0 is <paramref name="firstOffset"/> positions after token 0 (normally negative).
    /// A token attends to its own position and to earlier positions inside the window. All other weights become zero.
    /// The weights are not normalized: the caller multiplies the output by <paramref name="invSum"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Softmax8(float* scores, int len, int firstOffset, int tokens, int window, float* invSum)
    {
        // Rows [openFrom, openTo) are visible to all tokens.
        var openFrom = window > 0 ? Math.Clamp(Math.Min(tokens, 8) - window - firstOffset, 0, len) : 0;
        var openTo = Math.Max(openFrom, Math.Min(len, 1 - firstOffset));

        var lowest = Vector256.Create(float.NegativeInfinity);
        var max = lowest;
        for (var p = 0; p < len; p++)
        {
            var s = Avx.LoadVector256(scores + (long)p * Lanes);
            if (p < openFrom || p >= openTo) s = Avx.BlendVariable(lowest, s, VisibleTokens(firstOffset + p, window));
            max = Avx.Max(s, max);
        }

        var sum = Vector256<float>.Zero;
        for (var p = 0; p < len; p++)
        {
            var w = GgmlQuant.FastExp256(Avx.Subtract(Avx.LoadVector256(scores + (long)p * Lanes), max));
            if (p < openFrom || p >= openTo) w = Avx.And(w, VisibleTokens(firstOffset + p, window));
            Avx.Store(scores + (long)p * Lanes, w);
            sum = Avx.Add(sum, w);
        }
        Avx.Store(invSum, Avx.And(Avx.Divide(Vector256.Create(1f), sum), Avx.CompareGreaterThan(sum, Vector256<float>.Zero)));
    }

    /// <summary>Mask of the tokens that attend to the position <paramref name="offset"/> positions after token 0.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> VisibleTokens(int offset, int window)
    {
        var tokens = Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7);
        var visible = Avx2.CompareGreaterThan(tokens, Vector256.Create(offset - 1));
        if (window > 0) visible = Avx2.And(visible, Avx2.CompareGreaterThan(Vector256.Create(offset + window), tokens));
        return visible.AsSingle();
    }

    /// <summary>dst = scale * src, multiplied by sigmoid(gate) if there is a gate.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void WriteOutput(float* src, float scale, float* gate, float* dst, int n)
    {
        var s = Vector256.Create(scale);
        for (var i = 0; i < n; i += 8)
            Avx.Store(dst + i, Avx.Multiply(Avx.LoadVector256(src + i), s));
        if (gate != null) CpuTensorOps.SigmoidMulInPlace(dst, gate, n);
    }

    // =========================================================================
    // Micro-kernel: 1..6 rows x 16 lanes
    // =========================================================================

    /// <summary>Row count of a kernel instantiation. The JIT folds it, so the code for absent rows disappears.</summary>
    private interface IRows { static abstract int N { get; } }
    private readonly struct R1 : IRows { public static int N => 1; }
    private readonly struct R2 : IRows { public static int N => 2; }
    private readonly struct R3 : IRows { public static int N => 3; }
    private readonly struct R4 : IRows { public static int N => 4; }
    private readonly struct R5 : IRows { public static int N => 5; }
    private readonly struct R6 : IRows { public static int N => 6; }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void MultiplyRows(int rows, float* a, nint aRow, nint aStep, float* b, int depth, float* dst, nint dstRow, bool add)
    {
        switch (rows)
        {
            case 6: Kernel<R6>(a, aRow, aStep, b, depth, dst, dstRow, add); break;
            case 5: Kernel<R5>(a, aRow, aStep, b, depth, dst, dstRow, add); break;
            case 4: Kernel<R4>(a, aRow, aStep, b, depth, dst, dstRow, add); break;
            case 3: Kernel<R3>(a, aRow, aStep, b, depth, dst, dstRow, add); break;
            case 2: Kernel<R2>(a, aRow, aStep, b, depth, dst, dstRow, add); break;
            default: Kernel<R1>(a, aRow, aStep, b, depth, dst, dstRow, add); break;
        }
    }

    /// <summary>dst[r][0..15] (+)= sum over i of a[r * aRow + i * aStep] * b[i][0..15].</summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void Kernel<TR>(float* a, nint aRow, nint aStep, float* b, int depth, float* dst, nint dstRow, bool add) where TR : struct, IRows
    {
        var a00 = Vector256<float>.Zero; var a01 = a00; var a10 = a00; var a11 = a00; var a20 = a00; var a21 = a00;
        var a30 = a00; var a31 = a00; var a40 = a00; var a41 = a00; var a50 = a00; var a51 = a00;
        var a3 = a + 3 * aRow;
        for (; depth > 0; depth--)
        {
            var b0 = Avx.LoadVector256(b);
            var b1 = Avx.LoadVector256(b + 8);
            b += Lanes;
            var x = Avx.BroadcastScalarToVector256(a);
            a00 = Fma.MultiplyAdd(b0, x, a00);
            a01 = Fma.MultiplyAdd(b1, x, a01);
            if (TR.N > 1) { x = Avx.BroadcastScalarToVector256(a + aRow); a10 = Fma.MultiplyAdd(b0, x, a10); a11 = Fma.MultiplyAdd(b1, x, a11); }
            if (TR.N > 2) { x = Avx.BroadcastScalarToVector256(a + 2 * aRow); a20 = Fma.MultiplyAdd(b0, x, a20); a21 = Fma.MultiplyAdd(b1, x, a21); }
            if (TR.N > 3) { x = Avx.BroadcastScalarToVector256(a3); a30 = Fma.MultiplyAdd(b0, x, a30); a31 = Fma.MultiplyAdd(b1, x, a31); }
            if (TR.N > 4) { x = Avx.BroadcastScalarToVector256(a3 + aRow); a40 = Fma.MultiplyAdd(b0, x, a40); a41 = Fma.MultiplyAdd(b1, x, a41); }
            if (TR.N > 5) { x = Avx.BroadcastScalarToVector256(a3 + 2 * aRow); a50 = Fma.MultiplyAdd(b0, x, a50); a51 = Fma.MultiplyAdd(b1, x, a51); }
            a += aStep;
            a3 += aStep;
        }
        StoreRow(dst, a00, a01, add);
        if (TR.N > 1) StoreRow(dst + dstRow, a10, a11, add);
        if (TR.N > 2) StoreRow(dst + 2 * dstRow, a20, a21, add);
        if (TR.N > 3) StoreRow(dst + 3 * dstRow, a30, a31, add);
        if (TR.N > 4) StoreRow(dst + 4 * dstRow, a40, a41, add);
        if (TR.N > 5) StoreRow(dst + 5 * dstRow, a50, a51, add);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreRow(float* dst, Vector256<float> v0, Vector256<float> v1, bool add)
    {
        if (add)
        {
            v0 = Avx.Add(v0, Avx.LoadVector256(dst));
            v1 = Avx.Add(v1, Avx.LoadVector256(dst + 8));
        }
        Avx.Store(dst, v0);
        Avx.Store(dst + 8, v1);
    }

    /// <summary>Transpose 8 rows of 8 dwords. Output i holds dword i of each row.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Transpose8x8(Vector256<int>* v)
    {
        var t0 = Avx2.UnpackLow(v[0], v[1]); var t1 = Avx2.UnpackHigh(v[0], v[1]);
        var t2 = Avx2.UnpackLow(v[2], v[3]); var t3 = Avx2.UnpackHigh(v[2], v[3]);
        var t4 = Avx2.UnpackLow(v[4], v[5]); var t5 = Avx2.UnpackHigh(v[4], v[5]);
        var t6 = Avx2.UnpackLow(v[6], v[7]); var t7 = Avx2.UnpackHigh(v[6], v[7]);
        var u0 = Avx2.UnpackLow(t0.AsInt64(), t2.AsInt64()); var u1 = Avx2.UnpackHigh(t0.AsInt64(), t2.AsInt64());
        var u2 = Avx2.UnpackLow(t1.AsInt64(), t3.AsInt64()); var u3 = Avx2.UnpackHigh(t1.AsInt64(), t3.AsInt64());
        var u4 = Avx2.UnpackLow(t4.AsInt64(), t6.AsInt64()); var u5 = Avx2.UnpackHigh(t4.AsInt64(), t6.AsInt64());
        var u6 = Avx2.UnpackLow(t5.AsInt64(), t7.AsInt64()); var u7 = Avx2.UnpackHigh(t5.AsInt64(), t7.AsInt64());
        v[0] = Avx2.Permute2x128(u0, u4, 0x20).AsInt32(); v[1] = Avx2.Permute2x128(u1, u5, 0x20).AsInt32();
        v[2] = Avx2.Permute2x128(u2, u6, 0x20).AsInt32(); v[3] = Avx2.Permute2x128(u3, u7, 0x20).AsInt32();
        v[4] = Avx2.Permute2x128(u0, u4, 0x31).AsInt32(); v[5] = Avx2.Permute2x128(u1, u5, 0x31).AsInt32();
        v[6] = Avx2.Permute2x128(u2, u6, 0x31).AsInt32(); v[7] = Avx2.Permute2x128(u3, u7, 0x31).AsInt32();
    }

    /// <summary>Names the methods that the first prompt needs, those with the longest compile time first.</summary>
    internal static void AddFirstMethods(KernelPreparation list)
    {
        list.Add(typeof(PrefillAttention), nameof(CommitBlock), nameof(Softmax8), nameof(InterleaveQueries), nameof(Run), nameof(AttendTile), nameof(PackBlock));
        // Each length of the prompt needs the kernel for 6 rows, and one or two others.
        foreach (var rows in (Type[])[typeof(R6), typeof(R4), typeof(R2), typeof(R5), typeof(R3), typeof(R1)]) list.Add(typeof(PrefillAttention), nameof(Kernel), [rows]);
        list.Add(typeof(PrefillAttention), nameof(CommitTile), nameof(MultiplyRows), nameof(WriteOutput));
    }
}
