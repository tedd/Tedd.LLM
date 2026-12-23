// Purpose: prefill attention on AVX2+FMA CPUs as two register-blocked float GEMMs: scores = K * Q^T, output = softmax(scores)^T * V.
// Responsibilities: normalize and rotate K, store K and V in the KV cache, pack them per KV head, normalize, rotate and interleave the queries of 16 tokens, and run a 6x16 FMA kernel with causal and sliding-window masks.
// Design intent: K and V are read once per 16 tokens instead of once per token (MEM-11), every lane belongs to one token so the softmax is vertical (SIMD-09), and a worker stays on one KV head while that head has work.
// Only K and V are shared between workers. The queries, scores and sums of a tile stay in the private memory of the worker that computes it.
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

    // Positions that one claim stores and packs.
    private const int PackPositions = 16;

    private const int CounterInts = 16; // one cache line per claim counter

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
        // Claim counters: one per KV head for each phase.
        public int* NextBlock, NextTile;
        private fixed long _pad0[8];
        public int PackedBlocks;
        private fixed long _pad1[8];
    }

    /// <summary>Run the attention in one dispatch. The caller checks <see cref="Supports"/> and <see cref="MinTokens"/>.</summary>
    internal static void Run(in PrefillAttentionArgs args, int threads)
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

        var countersBytes = 2L * args.KvHeads * CounterInts * sizeof(int);
        var kFloats = (long)args.KvHeads * job.Positions * args.HeadDim;
        var vFloats = args.KvHeads * (args.HeadDim / 16) * job.ColumnStride;
        var bytes = countersBytes + (kFloats + vFloats) * sizeof(float);

        var pool = CpuWorkerPool.Shared;
        var acquired = pool.TryAcquire();
        try
        {
            var buf = acquired ? pool.GetAlignedScratchA((nuint)bytes) : PackedGemm.ThreadScratch.Get(1, bytes);
            NativeMemory.Clear(buf, (nuint)countersBytes);
            job.NextBlock = (int*)buf;
            job.NextTile = job.NextBlock + args.KvHeads * CounterInts;
            job.KP = (float*)(buf + countersBytes);
            job.VP = job.KP + kFloats;
            if (acquired) pool.RunOwned(Math.Min(Math.Max(1, threads), args.KvHeads * Math.Max(job.Blocks, job.HeadsPerKv * job.Tiles)), &Worker, &job, workSharing: true);
            else Worker(0, 1, &job);
        }
        finally
        {
            if (acquired) pool.Release();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FirstPosition(in PrefillAttentionArgs a, int pos) => a.Window > 0 ? Math.Max(0, pos - a.Window + 1) : 0;

    /// <summary>
    /// Claim the next unit of KV head <paramref name="g"/>, or of the heads after it when it has none left. K and V of a head are in the L2 caches of the workers that start there.
    /// </summary>
    private static bool TryClaim(int* counters, int units, int kvHeads, ref int g, ref int emptyHeads, out int unit)
    {
        for (; emptyHeads < kvHeads; emptyHeads++, g = g + 1 == kvHeads ? 0 : g + 1)
        {
            ref var next = ref counters[g * CounterInts];
            if (Volatile.Read(ref next) >= units) continue;
            unit = Interlocked.Increment(ref next) - 1;
            if (unit < units) return true;
        }
        unit = 0;
        return false;
    }

    private static void Worker(int tid, int nThreads, void* state)
    {
        ref var j = ref *(Job*)state;
        var kvHeads = j.A.KvHeads;
        // Rows and interleaved queries of one tile, then its scores. Allocated before the first claim, so that a failure cannot leave a claimed unit incomplete.
        var tileFloats = (long)Lanes * j.A.HeadDim;
        var rows = (float*)PackedGemm.ThreadScratch.Get(0, (2 * tileFloats + (long)j.Positions * Lanes) * sizeof(float));
        var queries = rows + tileFloats;
        var scores = queries + tileFloats;
        var home = (int)((long)tid * kvHeads / nThreads);

        // Phase 1: store and pack K and V. No worker reads the panels before all blocks are complete.
        int g = home, empty = 0, packed = 0;
        for (; TryClaim(j.NextBlock, j.Blocks, kvHeads, ref g, ref empty, out var block); packed++)
            PackBlock(ref j, g, block, rows);
        if (nThreads > 1)
        {
            if (packed > 0) Interlocked.Add(ref j.PackedBlocks, packed);
            var spins = 0;
            while (Volatile.Read(ref j.PackedBlocks) != kvHeads * j.Blocks)
            {
                if (spins++ < 2_000) X86Base.Pause(); else Thread.Yield();
            }
        }

        // Phase 2: (query head, tile) units. The last tile attends to the most positions and goes first.
        g = home;
        empty = 0;
        while (TryClaim(j.NextTile, j.HeadsPerKv * j.Tiles, kvHeads, ref g, ref empty, out var unit))
            AttendTile(ref j, g, g * j.HeadsPerKv + unit % j.HeadsPerKv, j.Tiles - 1 - unit / j.HeadsPerKv, rows, queries, scores);
    }

    // =========================================================================
    // Phase 1: store and pack K and V
    // =========================================================================

    private static void PackBlock(ref Job j, int g, int block, float* row)
    {
        var end = Math.Min(j.Positions, (block + 1) * PackPositions);
        for (var p = block * PackPositions; p < end; p++)
        {
            var t = j.LowPos + p - j.A.StartPos;
            if (t >= 0 && j.A.K != null) StorePosition(ref j.A, g, t, row);
            PackPosition(ref j, g, p, row);
        }
    }

    /// <summary>QK-norm, RoPE and KV cache store of one token for KV head <paramref name="g"/>, with the operators of the per-token path. The cache content is therefore identical.</summary>
    private static void StorePosition(ref PrefillAttentionArgs a, int g, int t, float* row)
    {
        var headDim = a.HeadDim;
        var pos = a.StartPos + t;
        var source = ((long)t * a.KvHeads + g) * headDim;
        var target = a.Layout.Offset(pos, g);
        NormalizeAndRotate(ref a, a.K + source, a.KNormW, row, pos);
        CpuTensorOps.StoreKvRow(row, a.KCache, a.KvType, target, headDim);
        var v = a.V + source;
        if (a.NormalizeV)
        {
            CpuTensorOps.RmsNorm(v, null, row, headDim, a.Eps);
            v = row;
        }
        CpuTensorOps.StoreKvRow(v, a.VCache, a.KvType, target, headDim);
    }

    /// <summary>row = RoPE(RmsNorm(src)) at position <paramref name="pos"/>.</summary>
    private static void NormalizeAndRotate(ref PrefillAttentionArgs a, float* src, float* normW, float* row, int pos)
    {
        var half = a.RotDim / 2;
        var table = (long)pos * half;
        if (normW != null) CpuTensorOps.RmsNorm(src, normW, row, a.HeadDim, a.Eps);
        else new ReadOnlySpan<float>(src, a.HeadDim).CopyTo(new Span<float>(row, a.HeadDim));
        CpuTensorOps.ApplyRoPEWithTables(row, 1, a.HeadDim, half, a.RopeMode, a.Cos + table, a.Sin + table);
    }

    /// <summary>Copy the K and V rows of one position from the KV cache into the panels. An F16 row is decoded into <paramref name="row"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackPosition(ref Job j, int g, int p, float* row)
    {
        ref var a = ref j.A;
        var headDim = a.HeadDim;
        var offset = a.Layout.Offset(j.LowPos + p, g);
        var k = j.KP + ((long)g * j.Positions + p) * headDim;
        float* v;
        if (a.KvType == KvCacheType.F16)
        {
            GgmlQuant.DecodeFp16Row((ushort*)a.KCache + offset, k, headDim);
            GgmlQuant.DecodeFp16Row((ushort*)a.VCache + offset, row, headDim);
            v = row;
        }
        else
        {
            new ReadOnlySpan<float>((float*)a.KCache + offset, headDim).CopyTo(new Span<float>(k, headDim));
            v = (float*)a.VCache + offset;
        }
        var column = j.VP + g * (headDim / 16) * j.ColumnStride + p * 16L;
        for (var d = 0; d < headDim; d += 16, column += j.ColumnStride)
        {
            Avx.Store(column, Avx.LoadVector256(v + d));
            Avx.Store(column + 8, Avx.LoadVector256(v + d + 8));
        }
    }

    // =========================================================================
    // Phase 2: one query head for 16 tokens
    // =========================================================================

    private static void AttendTile(ref Job j, int g, int h, int tile, float* rows, float* queries, float* scores)
    {
        ref var a = ref j.A;
        var headDim = a.HeadDim;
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

        float* invSum = stackalloc float[Lanes];
        for (var lane = 0; lane < n; lane += 8)
            Softmax8(scores + lane, len, first - tilePos - lane, n - lane, a.Window, invSum + lane);

        // rows[t] = sum over p of weight[p][t] * V[p]
        new Span<float>(rows, n * headDim).Clear();
        var v = j.VP + g * (headDim / 16) * j.ColumnStride + skip * 16L;
        for (var p = 0; p < len; p += BlockPositions)
        {
            var depth = Math.Min(BlockPositions, len - p);
            for (var c = 0; c < headDim / 16; c++)
                for (var t = 0; t < n; t += KernelRows)
                    MultiplyRows(Math.Min(KernelRows, n - t), scores + (long)p * Lanes + t, 1, Lanes, v + c * j.ColumnStride + p * 16L, depth, rows + t * headDim + c * 16, headDim, add: true);
        }

        for (var t = 0; t < n; t++)
        {
            var row = (long)(t0 + t) * a.Heads + h;
            WriteOutput(rows + t * headDim, invSum[t], a.GatedQ ? a.Q + row * queryStride + headDim : null, a.Out + row * headDim, headDim);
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
}
