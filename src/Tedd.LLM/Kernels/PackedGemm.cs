// Purpose: row-interleaved GEMM for prefill and batched decode on AVX2+FMA CPUs.
// Responsibilities: quantize the activations, pack 16 weight rows at a time into u8 panels, and run 16-row x 1..4-token micro-kernels for the K-quants, Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0.
// The F32 panels and kernels of the types without quantization are in PackedGemm.Float.cs.
// Design intent: every SIMD lane belongs to one weight row, so the inner loop has no horizontal reductions (SIMD-09) and stays in int16 for as long as the weight width permits (SIMD-10).
// Weights are packed just in time into an L1-sized buffer, from the interleaved panels of decode when the tensor has them, else from the GGUF rows.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Kernels;

/// <summary>One weight matrix of a packed GEMM job: Out[t, r] = X[t] * W[r] (+ Bias[r]).</summary>
internal unsafe struct GemmProjection(GgmlType type, byte* w, long rowBytes, int m, float* output, float* bias = null)
{
    /// <summary>Add the result to Out instead of replacing it. Not for jobs with an activation function.</summary>
    public bool Adds;

    public byte* W = w;
    public long RowBytes = rowBytes;
    public GgmlType Type = type;
    public int M = m;
    public float* Out = output;
    public float* Bias = bias;

    /// <summary>The same weights as panels of <see cref="InterleavedMatVec"/>, or null. PanelBytes is the size of one panel of 8 rows.</summary>
    public byte* Panels;
    public long PanelBytes;

    /// <summary>The weights are native memory that stays allocated until <see cref="CpuWorkerPool.WaitForLateWorkers"/> has returned.</summary>
    public bool OutlivesWorkers;

    public static GemmProjection From(GgufTensorInfo w, float* output, float* bias = null) =>
        new(w.Type, w.DataPointer, w.RowBytes, checked((int)w.Ne1), output, bias)
        {
            Panels = w.Interleaved, PanelBytes = w.InterleavedRowBytes * InterleavedMatVec.Rows, OutlivesWorkers = true
        };

    /// <summary>The two interleaved panels of the 16-row group at <paramref name="row"/>, or null when the group must use the GGUF rows.</summary>
    public readonly byte* PanelsOf(int row) => Panels != null && row + PackedGemm.Rows <= M ? Panels + row / InterleavedMatVec.Rows * PanelBytes : null;
}

internal enum GemmActivation { None, SwiGlu, GeGlu }

/// <summary>
/// Work that prepares the activations of a GEMM: State[t] += Residual[t] (optional), then X[t] = RmsNorm(State[t], Weight).
/// The GEMM runs it per token in its quantize phase, which removes one dispatch and keeps the token in L1 between the steps.
/// The weight must outlive the late workers, see <see cref="GemmProjection.OutlivesWorkers"/>.
/// </summary>
internal unsafe struct GemmPrologue(float* state, float* residual, float* weight, float eps)
{
    public float* State = state;
    public float* Residual = residual;
    public float* Weight = weight;
    public float Eps = eps;

    /// <summary>Nobody reads X after the packed GEMM, so it does not write X.</summary>
    public bool DropsX;

    /// <summary>x = the prepared activations of token t. With a residual, <paramref name="state"/> receives the new state of the token. No shared memory changes.</summary>
    public readonly void RunToken(int t, float* x, float* state, int k)
    {
        var source = State + (long)t * k;
        if (Residual != null)
        {
            CpuTensorOps.Add(source, Residual + (long)t * k, state, k);
            source = state;
        }
        CpuTensorOps.RmsNorm(source, Weight, x, k, Eps);
    }

    /// <summary>Run the prologue as a separate step, for callers that cannot use the packed GEMM.</summary>
    public readonly void RunAll(float* x, int k, int tokens, int threads)
    {
        if (State == null) return;
        if (Residual != null) CpuTensorOps.AddAndRmsNormBatch(State, Residual, Weight, x, tokens, k, Eps, threads);
        else CpuTensorOps.RmsNormBatch(State, Weight, x, tokens, k, Eps, threads);
    }
}

[SkipLocalsInit]
internal static unsafe partial class PackedGemm
{
    /// <summary>Rows per panel.</summary>
    internal const int Rows = 16;

    /// <summary>Below this batch size the cost to pack the weights is larger than the kernel gain.</summary>
    internal const int MinTokens = 8;

    // Columns per packed panel: 1024 columns x 16 rows is about 20 KB, which leaves L1 space for the activations of 4 tokens.
    private const int BlockCols = 1024;

    // K-quant panel, one 256-column super-block of 16 rows:
    // float D[16] | float Dmin[16] | min pairs int16 4x32 | scales int16 8x32 | u8 weights [64 steps][16 rows][4 columns].
    private const int KMins = 128, KScales = 384, KWeights = 896, KPanelBytes = KWeights + 4096;

    // IQ4_XS panel: the same, but the weights (the values + 128) are two planes for each 32 columns: low nibbles, then high nibbles. Each plane has its scales, and Dmin is not used.
    private const int KTwoWeights = KScales + 1024, KTwoPanelBytes = KTwoWeights + 8192;

    // Q6_K panel: float D[16] | scales int16 16x32 | u8 weights. Q3_K uses the same panel: 8 * (its weights + 4), with D / 8.
    // The 2-bit IQ types have two weight planes for each 16 columns. The sum of the two is the value.
    private const int K6Scales = 64, K6Weights = K6Scales + 1024, K6PanelBytes = K6Weights + 4096, K6TwoPanelBytes = K6Weights + 8192;

    // Q2_K panel: float D[16] | float Dmin[16] | min pairs int16 8x32 | scales int16 16x32 | u8 weights.
    private const int K2Mins = 128, K2Scales = K2Mins + 512, K2Weights = K2Scales + 1024, K2PanelBytes = K2Weights + 4096;

    // 32-column block of 16 rows: float D[16] | u8 weights [8 steps][16 rows][4 columns]. Q8_0 has two such weight planes: low nibbles, then high nibbles.
    // Q4_1 and Q5_1 have the value of the middle code (8 or 16) as float [16] after D.
    private const int BWeights = 64, BPanelBytes = BWeights + 512, B8PanelBytes = BWeights + 1024, B1Weights = 128, B1PanelBytes = B1Weights + 512;

    // Activation metadata. K: 128 bytes per 256 columns = float D | pad | int16 sums of 32 columns [8] | int16 column sums of 16 columns, times -32 [16][2] | int16 sums of 16 columns [16].
    // B: 8 bytes per 32 columns = float D | int16 negative column sums [2].
    private const int KMetaBytes = 128, KSums32 = 16, KPairs16 = 32, KSums16 = 96, BMetaBytes = 8;

    internal static bool Supports(GgmlType type, int k) =>
        Avx2.IsSupported && Fma.IsSupported && !CpuTensorOps.UseExactFloat32Dot &&
        (GgmlTypeInfo.IsKQuant(type) ? k % 256 == 0 : GgmlTypeInfo.IsBlock32(type) ? k % 32 == 0 : GgmlTypeInfo.IsFloat(type));

    private static int BlockColsOf(GgmlType type) => GgmlTypeInfo.IsFloat(type) ? FBlockCols : BlockCols;

    // =========================================================================
    // Job dispatch
    // =========================================================================

    // Tokens of one unit of the preparation, and largest number of tokens of one unit of the multiplication.
    private const int PrepareTokens = 2, MaxTileTokens = 256;

    // Private memory of a unit: a weight panel, then the sums of up to 2 projections [token][16 rows].
    // Private memory of a unit of the preparation, per token: x and the state (only with a prologue), then the quantized activations and their metadata for each kind of weights.
    private const int PanelBytes = BlockCols / 256 * KTwoPanelBytes; // The largest panel

    [StructLayout(LayoutKind.Sequential)]
    private struct Job
    {
        public GemmProjection P0, P1, P2, P3;
        public int Count, K, Tokens, TileTokens, Groups, Units, Threads;
        public GemmActivation Act;
        public GemmPrologue Prologue;
        public float* X;
        public sbyte* QK, QB;
        public byte* MetaK, MetaB;
        public float* XF; // Copy of X for float weights: [block of 256 columns][token][column], so that a kernel reads one contiguous range
        public long QStride, MetaKStride, MetaBStride;
        public long PreparedK, PreparedB, PreparedF, PreparedStride; // Offsets in the private memory of a token, and its size
    }

    /// <summary>
    /// Run up to 4 projections of the same activations in one dispatch. With an activation function, projection 0 is the gate, projection 1 is the up
    /// projection, and only projection 0 has an output. Returns false when the batch or a weight type is not suitable; the caller then uses its own path.
    /// <paramref name="inputs"/>: the managed arrays of <paramref name="x"/>, or those of the state and the residual of the prologue. Without them, the caller waits for a
    /// worker that is late while it prepares the activations.
    /// </summary>
    internal static bool TryRun(
        ReadOnlySpan<GemmProjection> projections, float* x, int k, int tokens, int threads, GemmActivation act = GemmActivation.None, GemmPrologue prologue = default,
        ReadOnlySpan<Array> inputs = default)
    {
        if (tokens < MinTokens) return false;
        bool needK = false, needB = false, needF = false;
        foreach (ref readonly var p in projections)
        {
            if (!Supports(p.Type, k)) return false;
            if (GgmlTypeInfo.IsKQuant(p.Type)) needK = true; else if (GgmlTypeInfo.IsFloat(p.Type)) needF = true; else needB = true;
        }

        Job job = default;
        job.Count = projections.Length;
        job.K = k; job.Tokens = tokens; job.Act = act; job.X = x; job.Prologue = prologue;
        var dst = &job.P0;
        var canRepeat = true;
        for (var i = 0; i < projections.Length; i++)
        {
            dst[i] = projections[i];
            canRepeat &= projections[i].OutlivesWorkers;
            if (act == GemmActivation.None || i == 0) job.Groups += (projections[i].M + Rows - 1) / Rows;
        }

        // A unit is 16 rows times a tile of tokens. Smaller units end the job more evenly and make a second computation short.
        var tiles = (tokens + MaxTileTokens - 1) / MaxTileTokens;
        job.TileTokens = ((tokens + tiles - 1) / tiles + 3) & ~3;
        job.Units = job.Groups * tiles;
        job.Threads = Math.Max(1, threads);
        var resultBytes = PanelBytes + (act == GemmActivation.None ? 1L : 2L) * job.TileTokens * Rows * sizeof(float);
        var prepareUnits = (tokens + PrepareTokens - 1) / PrepareTokens;

        // The extra 64 bytes per token keep equal columns of successive tokens in different L1 sets.
        job.QStride = ((k + 63) & ~63) + 64;
        job.MetaKStride = k / 256 * KMetaBytes;
        job.MetaBStride = (k / 32 * BMetaBytes + 63) & ~63;
        var bytesK = needK ? (job.QStride + job.MetaKStride) * tokens : 0;
        var bytesB = needB ? (job.QStride + job.MetaBStride) * tokens : 0;
        var bytesF = needF ? (long)(k + FBlockCols - 1) / FBlockCols * FBlockCols * sizeof(float) * tokens : 0;
        job.PreparedK = prologue.State != null ? 2L * k * sizeof(float) : 0;
        job.PreparedB = job.PreparedK + (needK ? job.QStride + job.MetaKStride : 0);
        job.PreparedStride = job.PreparedB + (needB ? job.QStride + job.MetaBStride : 0);
        if (needF && prologue.State == null) // The prologue has x at the start of its memory.
        {
            job.PreparedF = job.PreparedStride;
            job.PreparedStride += ((long)k * sizeof(float) + 63) & ~63L;
        }
        resultBytes = Math.Max(resultBytes, PrepareTokens * job.PreparedStride);

        var pool = CpuWorkerPool.Shared;
        var acquired = pool.TryAcquire();
        try
        {
            var buf = acquired ? pool.GetAlignedScratchA((nuint)(bytesK + bytesB + bytesF)) : ThreadScratch.Get(1, bytesK + bytesB + bytesF);
            if (needK) { job.QK = (sbyte*)buf; job.MetaK = buf + job.QStride * tokens; }
            if (needB) { job.QB = (sbyte*)(buf + bytesK); job.MetaB = buf + bytesK + job.QStride * tokens; }
            if (needF) job.XF = (float*)(buf + bytesK + bytesB);
            if (acquired)
            {
                // Also a slow core with a busy second thread computes 10 products per nanosecond.
                var slowest = (long)k * job.TileTokens * Rows * (act == GemmActivation.None ? 1 : 2) / 10_000;
                pool.RunUnitsOwned(threads, job.Units, &ComputeUnit, &CommitUnit, ref job, canRepeat, inputs, resultBytes: resultBytes, maxLateMicroseconds: (int)Math.Clamp(slowest, 100, 10_000),
                    prepare: &PrepareUnit, commitPrepared: &CommitPrepared, prepareUnits: prepareUnits, canRepeatPrepare: canRepeat && !inputs.IsEmpty);
            }
            else
            {
                var memory = ThreadScratch.Get(0, resultBytes);
                for (var u = 0; u < prepareUnits; u++)
                {
                    PrepareUnit(&job, u, memory);
                    CommitPrepared(&job, u, memory);
                }
                for (var u = 0; u < job.Units; u++)
                {
                    ComputeUnit(&job, u, memory);
                    CommitUnit(&job, u, memory);
                }
            }
        }
        finally
        {
            if (acquired) pool.Release();
        }
        return true;
    }

    /// <summary>Per-thread aligned buffers. Slot 0 holds the private data of a worker, slot 1 holds the shared data of a caller that does not own the pool.</summary>
    internal sealed class ThreadScratch
    {
        [ThreadStatic] private static ThreadScratch t_instance;
        private readonly nint[] _ptr = new nint[2];
        private readonly long[] _capacity = new long[2];

        public static byte* Get(int slot, long bytes)
        {
            var s = t_instance ??= new ThreadScratch();
            if (s._capacity[slot] < bytes)
            {
                // Allocate first: if this throws, the old buffer stays valid.
                var grown = (nint)NativeMemory.AlignedAlloc((nuint)bytes, 4096);
                NativeMemory.AlignedFree((void*)s._ptr[slot]);
                s._ptr[slot] = grown;
                s._capacity[slot] = bytes;
            }
            return (byte*)s._ptr[slot];
        }

        ~ThreadScratch()
        {
            foreach (var p in _ptr) NativeMemory.AlignedFree((void*)p);
        }
    }

    /// <summary>Prepare and quantize the activations of a few tokens. No unit of the multiplication starts before all tokens are complete.</summary>
    private static void PrepareUnit(void* task, int unit, byte* memory)
    {
        ref var j = ref *(Job*)task;
        for (var t = unit * PrepareTokens; t < Math.Min(j.Tokens, (unit + 1) * PrepareTokens); t++, memory += j.PreparedStride)
        {
            var x = j.X + (long)t * j.K;
            if (j.Prologue.State != null)
            {
                x = (float*)memory;
                j.Prologue.RunToken(t, x, x + j.K, j.K);
            }
            if (j.QK != null) QuantizeK(x, (sbyte*)memory + j.PreparedK, memory + j.PreparedK + j.QStride, j.K);
            if (j.QB != null) QuantizeB(x, (sbyte*)memory + j.PreparedB, (float*)(memory + j.PreparedB + j.QStride), j.K);
            if (j.XF != null && j.Prologue.State == null) Copy(x, memory + j.PreparedF, (long)j.K * sizeof(float));
        }
    }

    private static void CommitPrepared(void* task, int unit, byte* memory)
    {
        ref var j = ref *(Job*)task;
        var rowBytes = (long)j.K * sizeof(float);
        for (var t = unit * PrepareTokens; t < Math.Min(j.Tokens, (unit + 1) * PrepareTokens); t++, memory += j.PreparedStride)
        {
            if (j.Prologue.State != null)
            {
                if (!j.Prologue.DropsX) Copy(memory, j.X + (long)t * j.K, rowBytes);
                if (j.Prologue.Residual != null) Copy(memory + rowBytes, j.Prologue.State + (long)t * j.K, rowBytes);
            }
            if (j.QK != null)
            {
                Copy(memory + j.PreparedK, j.QK + t * j.QStride, j.K);
                Copy(memory + j.PreparedK + j.QStride, j.MetaK + t * j.MetaKStride, j.MetaKStride);
            }
            if (j.QB != null)
            {
                Copy(memory + j.PreparedB, j.QB + t * j.QStride, j.K);
                Copy(memory + j.PreparedB + j.QStride, j.MetaB + t * j.MetaBStride, j.MetaBStride);
            }
            if (j.XF != null)
            {
                var x = (float*)(memory + j.PreparedF);
                for (var c = 0; c < j.K; c += FBlockCols)
                    Copy(x + c, j.XF + (long)c * j.Tokens + t * FBlockCols, Math.Min(FBlockCols, j.K - c) * sizeof(float));
            }
        }
    }

    private static void Copy(void* source, void* target, long bytes) => Buffer.MemoryCopy(source, target, bytes, bytes);

    /// <summary>Multiply 16 rows with a tile of tokens. Reads only the quantized activations and the weights, and writes only to <paramref name="memory"/>.</summary>
    private static void ComputeUnit(void* task, int unit, byte* memory)
    {
        ref var j = ref *(Job*)task;
        var projections = (GemmProjection*)task;
        var gated = j.Act != GemmActivation.None;
        var tile = GetTile(ref j, unit, out var g);
        Locate(projections, g, gated, out var p, out var r0);
        var sums = (float*)(memory + PanelBytes);
        var target = p->Out + (long)tile.Start * p->M + r0;

        // The workers claim the units in turn, so the next unit of this worker is about one round ahead. Its weights arrive from DRAM while the kernels of this unit run.
        GemmProjection* nextP = null;
        var nextRow = 0;
        if (unit + j.Threads < j.Units) Locate(projections, (unit + j.Threads) % j.Groups, gated, out nextP, out nextRow);
        if (gated)
        {
            RunGroup(ref j, tile, p, r0, sums, memory, p + 1, r0, null, 0);
            RunGroup(ref j, tile, p + 1, r0, sums + (long)j.TileTokens * Rows, memory, nextP, nextRow, target, p->M);
            ApplyActivationInPlace(sums, sums + (long)j.TileTokens * Rows, tile.Count, j.Act == GemmActivation.GeGlu);
        }
        else
        {
            RunGroup(ref j, tile, p, r0, sums, memory, nextP, nextRow, target, p->M);
        }
    }

    private static void CommitUnit(void* task, int unit, byte* memory)
    {
        ref var j = ref *(Job*)task;
        var gated = j.Act != GemmActivation.None;
        var tile = GetTile(ref j, unit, out var g);
        Locate((GemmProjection*)task, g, gated, out var p, out var r0);
        var sums = (float*)(memory + PanelBytes);
        var target = p->Out + (long)tile.Start * p->M + r0;
        var rows = Math.Min(Rows, p->M - r0);
        CopyGroup(sums, target, p->M, gated || p->Bias == null ? null : p->Bias + r0, rows, tile.Count, !gated && p->Adds);
    }

    /// <summary>The tokens and the group of a unit. The units of one tile are consecutive, so that a worker keeps the activations of the tile in its L2 cache.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static (int Start, int Count) GetTile(ref Job j, int unit, out int group)
    {
        var (tile, g) = Math.DivRem(unit, j.Groups);
        group = g;
        var start = tile * j.TileTokens;
        return (start, Math.Min(j.TileTokens, j.Tokens - start));
    }

    /// <summary>Map a group index of the job to its projection and its first row. With an activation, a group covers the same rows of projections 0 and 1.</summary>
    private static void Locate(GemmProjection* projections, int g, bool gated, out GemmProjection* p, out int row)
    {
        p = projections;
        if (!gated)
            for (int n; g >= (n = (p->M + Rows - 1) / Rows); p++) g -= n;
        row = g * Rows;
    }

    /// <summary>Copy a finished group into the output matrix, or add it. Each output line is written once: outputs that are not 64-byte aligned share lines between neighbouring groups.</summary>
    private static void CopyGroup(float* src, float* dst, long stride, float* bias, int rows, int tokens, bool add)
    {
        for (var t = 0; t < tokens; t++, src += Rows, dst += stride)
        {
            if (rows == Rows)
            {
                var v0 = Avx.LoadVector256(src);
                var v1 = Avx.LoadVector256(src + 8);
                if (bias != null)
                {
                    v0 = Avx.Add(v0, Avx.LoadVector256(bias));
                    v1 = Avx.Add(v1, Avx.LoadVector256(bias + 8));
                }
                if (add)
                {
                    v0 = Avx.Add(Avx.LoadVector256(dst), v0);
                    v1 = Avx.Add(Avx.LoadVector256(dst + 8), v1);
                }
                Avx.Store(dst, v0);
                Avx.Store(dst + 8, v1);
            }
            else
            {
                for (var r = 0; r < rows; r++)
                {
                    var v = src[r] + (bias != null ? bias[r] : 0f);
                    dst[r] = add ? dst[r] + v : v;
                }
            }
        }
    }

    private static void ApplyActivationInPlace(float* gate, float* up, int tokens, bool gelu)
    {
        for (var t = 0; t < tokens; t++, gate += Rows, up += Rows)
        {
            CpuTensorOps.ApplyAct8(gate, up, gate, gelu);
            CpuTensorOps.ApplyAct8(gate + 8, up + 8, gate + 8, gelu);
        }
    }

    /// <summary>acc[t][0..15] = X[t] * W[r0..r0+15] for all tokens of a tile. Rows past the end of the matrix are computed as zero.</summary>
    private static void RunGroup(ref Job j, (int Start, int Count) tile, GemmProjection* p, int r0, float* acc, byte* panel, GemmProjection* nextP, int nextRow, float* output, long outputStride)
    {
        // The 16 rows of a panel are 16 short streams, which the hardware prefetcher does not follow. Without software prefetch, packing waits for
        // DRAM for most of its time. Between kernel calls, fetch the weights of the next block into L2, a few lines at a time.
        var tokens = tile.Count;
        var isFloat = GgmlTypeInfo.IsFloat(p->Type);
        var maxStep = isFloat ? FTokens : 4;
        var kernelCalls = (tokens + maxStep - 1) / maxStep;
        var blockCols = BlockColsOf(p->Type);
        new WeightPrefetch(p, r0, j.K, 0).Advance(int.MaxValue); // Cheap when an earlier unit has fetched these weights
        var rows = Math.Min(Rows, p->M - r0);
        var w = p->W + r0 * p->RowBytes;
        var panels = p->PanelsOf(r0);
        var isK = GgmlTypeInfo.IsKQuant(p->Type);

        for (var c = 0; c < j.K; c += blockCols)
        {
            var first = c == 0;
            var cols = Math.Min(blockCols, j.K - c);
            if (panels != null) PackInterleaved(p->Type, panels, p->PanelBytes, j.K, c, cols, panel);
            else Pack(p->Type, w, p->RowBytes, rows, c, cols, panel);
            var x = j.XF + (long)c * j.Tokens + (long)tile.Start * FBlockCols;
            var metaStride = isK ? j.MetaKStride : j.MetaBStride;
            var q = (isK ? j.QK : j.QB) + tile.Start * j.QStride + c;
            var meta = (isK ? j.MetaK + c / 256 * KMetaBytes : j.MetaB + c / 32 * BMetaBytes) + tile.Start * metaStride;
            var next = c + blockCols < j.K ? new WeightPrefetch(p, r0, j.K, c + blockCols)
                : nextP != null ? new WeightPrefetch(nextP, nextRow, j.K, 0) : default;
            var linesPerCall = next.Lines / kernelCalls + 1;
            for (int t = 0, n; t < tokens; t += n)
            {
                // Medium steps are faster than a full step and a small step, because the small step waits for the latency of its sums.
                var left = tokens - t;
                n = Math.Min(maxStep, left);
                if (isFloat && left is > FTokens and <= 2 * FTokens + 1) n = left == 2 * FTokens + 1 ? FTokens - 1 : (left + 1) / 2;
                next.Advance(linesPerCall);
                if (output != null && c + blockCols >= j.K)
                {
                    // The caller writes these lines after the last block. Each token has its own line, so the stores would miss one after the other.
                    for (var i = 0; i < n; i++)
                    {
                        Sse.Prefetch0(output + (t + i) * outputStride);
                        Sse.Prefetch0(output + (t + i) * outputStride + Rows - 1);
                    }
                }
                if (isFloat)
                {
                    // Less than 4 tokens occur only in the last tile of a pass with thousands of tokens.
                    switch (n)
                    {
                        case 6: KernelF<N6>((float*)panel, cols, x + t * FBlockCols, acc + t * Rows, first); break;
                        case 5: KernelF<N5>((float*)panel, cols, x + t * FBlockCols, acc + t * Rows, first); break;
                        case 4: KernelF<N4>((float*)panel, cols, x + t * FBlockCols, acc + t * Rows, first); break;
                        case 3: KernelF<N3>((float*)panel, cols, x + t * FBlockCols, acc + t * Rows, first); break;
                        case 2: KernelF<N2>((float*)panel, cols, x + t * FBlockCols, acc + t * Rows, first); break;
                        default: KernelF<N1>((float*)panel, cols, x + t * FBlockCols, acc + t * Rows, first); break;
                    }
                    continue;
                }
                switch (n)
                {
                    case 4: Kernel<N4>(p->Type, panel, cols, q + t * j.QStride, j.QStride, meta + t * metaStride, metaStride, acc + t * Rows, Rows, first); break;
                    case 3: Kernel<N3>(p->Type, panel, cols, q + t * j.QStride, j.QStride, meta + t * metaStride, metaStride, acc + t * Rows, Rows, first); break;
                    case 2: Kernel<N2>(p->Type, panel, cols, q + t * j.QStride, j.QStride, meta + t * metaStride, metaStride, acc + t * Rows, Rows, first); break;
                    default: Kernel<N1>(p->Type, panel, cols, q + t * j.QStride, j.QStride, meta + t * metaStride, metaStride, acc + t * Rows, Rows, first); break;
                }
            }
            next.Advance(int.MaxValue);
        }
    }

    /// <summary>Incremental L2 prefetch of one weight block: up to 1024 columns (float weights: 256) of up to 16 rows, as 16 row segments or as 2 panel segments.</summary>
    private struct WeightPrefetch
    {
        private byte* _row, _line;
        private readonly long _rowBytes, _segmentBytes;
        private int _rowsLeft;
        public readonly int Lines;

        public WeightPrefetch(GemmProjection* p, int row, int k, int col)
        {
            var cols = Math.Min(BlockColsOf(p->Type), k - col);
            var panels = p->PanelsOf(row);
            if (panels != null)
            {
                // The first block also fetches the scales of all columns, which are at the start of the panel.
                var (columns, vectorBytes, scales) = InterleavedMatVec.Shape(p->Type);
                var vectors = InterleavedMatVec.ScaleBytes(k / columns, scales);
                var start = col == 0 ? 0 : vectors + col / columns * vectorBytes;
                _rowBytes = p->PanelBytes;
                _segmentBytes = (col + cols == k ? p->PanelBytes : vectors + (col + cols) / columns * vectorBytes) - start;
                _rowsLeft = Rows / InterleavedMatVec.Rows;
                _row = panels + start;
            }
            else
            {
                var blockSize = GgmlTypeInfo.BlockSize(p->Type);
                var typeSize = GgmlTypeInfo.TypeSize(p->Type);
                _rowBytes = p->RowBytes;
                _segmentBytes = cols / blockSize * typeSize;
                _rowsLeft = Math.Min(Rows, p->M - row);
                _row = p->W + row * _rowBytes + col / blockSize * typeSize;
            }
            if (_segmentBytes == _rowBytes)
            {
                // The block covers full rows, so the rows are one contiguous range.
                _segmentBytes *= _rowsLeft;
                _rowsLeft = 1;
            }
            _line = _row;
            Lines = (int)(_segmentBytes / 64 + 1) * _rowsLeft;
        }

        public void Advance(int lines)
        {
            while (_rowsLeft > 0)
            {
                for (var end = _row + _segmentBytes; _line < end; _line += 64)
                {
                    if (lines-- <= 0) return;
                    Sse.Prefetch1(_line);
                }
                _row += _rowBytes;
                _line = _row;
                _rowsLeft--;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Kernel<TN>(GgmlType type, byte* panel, int cols, sbyte* q, long qStride, byte* meta, long metaStride, float* acc, long accStride, bool first) where TN : struct, ITokens
    {
        switch (type)
        {
            case GgmlType.Q4_K: KernelK<TN, Q4KFormat>(panel, cols / 256, q, qStride, meta, metaStride, acc, accStride, first); break;
            case GgmlType.Q5_K: KernelK<TN, Q5KFormat>(panel, cols / 256, q, qStride, meta, metaStride, acc, accStride, first); break;
            case GgmlType.Q2_K: KernelK16<TN, Q2KFormat>(panel, cols / 256, q, qStride, meta, metaStride, acc, accStride, first); break;
            case GgmlType.IQ4_XS: KernelK<TN, IQ4XSFormat>(panel, cols / 256, q, qStride, meta, metaStride, acc, accStride, first); break;
            case GgmlType.IQ3_S: KernelK<TN, Q4KFormat>(panel, cols / 256, q, qStride, meta, metaStride, acc, accStride, first); break;
            case GgmlType.IQ2_S:
            case GgmlType.IQ2_XS:
            case GgmlType.IQ2_XXS: KernelK16<TN, IQ2Format>(panel, cols / 256, q, qStride, meta, metaStride, acc, accStride, first); break;
            case GgmlType.IQ3_XXS:
            case GgmlType.Q3_K:
            case GgmlType.Q6_K: KernelK16<TN, Q6KFormat>(panel, cols / 256, q, qStride, meta, metaStride, acc, accStride, first); break;
            case GgmlType.Q4_0: KernelB<TN, Q40Format>(panel, cols / 32, q, qStride, meta, metaStride, acc, accStride, first); break;
            case GgmlType.Q4_1: KernelB<TN, Q41Format>(panel, cols / 32, q, qStride, meta, metaStride, acc, accStride, first); break;
            case GgmlType.Q5_0: KernelB<TN, Q50Format>(panel, cols / 32, q, qStride, meta, metaStride, acc, accStride, first); break;
            case GgmlType.Q5_1: KernelB<TN, Q51Format>(panel, cols / 32, q, qStride, meta, metaStride, acc, accStride, first); break;
            default: KernelB<TN, Q80Format>(panel, cols / 32, q, qStride, meta, metaStride, acc, accStride, first); break;
        }
    }

    // =========================================================================
    // Activation quantization
    // =========================================================================

    /// <summary>Q8_K quantization (same values as <see cref="GgmlQuant.QuantizeRowQ8_K"/>) into contiguous int8 columns plus the metadata of each 256 columns.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void QuantizeK(float* x, sbyte* q, byte* meta, int k)
    {
        for (var end = x + k; x < end; x += 256, q += 256, meta += KMetaBytes)
        {
            var lo = Avx.LoadVector256(x);
            var hi = lo;
            for (var i = 8; i < 256; i += 8)
            {
                var v = Avx.LoadVector256(x + i);
                lo = Avx.Min(lo, v);
                hi = Avx.Max(hi, v);
            }
            var min = HorizontalMin(lo);
            var max = -HorizontalMin(Avx.Xor(hi, Vector256.Create(-0f)));
            var peak = -min > max ? min : max;
            if (peak == 0f)
            {
                new Span<byte>(q, 256).Clear();
                new Span<byte>(meta, KMetaBytes).Clear();
                continue;
            }

            // The element with the largest magnitude maps to -127. The sign of the scale cancels in the product D * q.
            var iscale = -127f / peak;
            *(float*)meta = 1f / iscale;
            var scale = Vector256.Create(iscale);
            var pairs0 = Quantize128(x, q, scale);
            var pairs1 = Quantize128(x + 128, q + 128, scale);
            // Low lane: 16-column sums 0-3, 8-11. High lane: 4-7, 12-15.
            var sums = Avx2.HorizontalAdd(pairs0, pairs1);
            Avx.Store((short*)(meta + KSums16), Avx2.Permute4x64(sums.AsInt64(), 0b11_01_10_00).AsInt16());
            // Low lane: 32-column sums 0, 1, 4, 5. High lane: 2, 3, 6, 7.
            sums = Avx2.HorizontalAdd(sums, sums);
            Sse2.Store((int*)(meta + KSums32), Sse2.UnpackLow(sums.GetLower().AsInt32(), sums.GetUpper().AsInt32()));
            Avx.Store((short*)(meta + KPairs16), Avx2.ShiftLeftLogical(Avx2.Subtract(Vector256<short>.Zero, pairs0), 5));
            Avx.Store((short*)(meta + KPairs16) + 16, Avx2.ShiftLeftLogical(Avx2.Subtract(Vector256<short>.Zero, pairs1), 5));
        }
    }

    /// <summary>Quantize 128 columns. Result: for each 16 columns, the int16 sums of the columns (4i, 4i + 1) and of the columns (4i + 2, 4i + 3).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> Quantize128(float* x, sbyte* q, Vector256<float> scale)
    {
        var ones = Vector256.Create((byte)1);
        var a = Quantize32(x, scale);
        var b = Quantize32(x + 32, scale);
        var c = Quantize32(x + 64, scale);
        var d = Quantize32(x + 96, scale);
        Avx.Store(q, a);
        Avx.Store(q + 32, b);
        Avx.Store(q + 64, c);
        Avx.Store(q + 96, d);
        var pa = Avx2.MultiplyAddAdjacent(ones, a).AsInt32();
        var pb = Avx2.MultiplyAddAdjacent(ones, b).AsInt32();
        var pc = Avx2.MultiplyAddAdjacent(ones, c).AsInt32();
        var pd = Avx2.MultiplyAddAdjacent(ones, d).AsInt32();
        var ab = Avx2.Add(Avx2.UnpackLow(pa, pb).AsInt16(), Avx2.UnpackHigh(pa, pb).AsInt16()).AsInt64();
        var cd = Avx2.Add(Avx2.UnpackLow(pc, pd).AsInt16(), Avx2.UnpackHigh(pc, pd).AsInt16()).AsInt64();
        var sums = Avx2.Add(Avx2.UnpackLow(ab, cd).AsInt16(), Avx2.UnpackHigh(ab, cd).AsInt16());
        // The low lane has the first 16 columns of a, b, c and d; the high lane has the second 16 columns.
        return Avx2.PermuteVar8x32(sums.AsInt32(), Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7)).AsInt16();
    }

    /// <summary>Q8_0-style quantization (32-column blocks) into contiguous int8 columns plus 8 bytes of metadata per block: the scale, and the negative int16 sums of the columns (4i, 4i + 1) and (4i + 2, 4i + 3).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void QuantizeB(float* x, sbyte* q, float* meta, int k)
    {
        var abs = Vector256.Create(0x7FFFFFFF).AsSingle();
        var onesU8 = Vector256.Create((byte)1);
        for (var end = x + k; x < end; x += 32, q += 32, meta += 2)
        {
            var m = Avx.Max(
                Avx.Max(Avx.And(Avx.LoadVector256(x), abs), Avx.And(Avx.LoadVector256(x + 8), abs)),
                Avx.Max(Avx.And(Avx.LoadVector256(x + 16), abs), Avx.And(Avx.LoadVector256(x + 24), abs)));
            var amax = -HorizontalMin(Avx.Xor(m, Vector256.Create(-0f)));
            var v = Quantize32(x, Vector256.Create(amax != 0f ? 127f / amax : 0f));
            Avx.Store(q, v);
            meta[0] = amax / 127f;
            var pairs = Avx2.MultiplyAddAdjacent(onesU8, v);
            var s = Sse2.Add(pairs.GetLower(), pairs.GetUpper());
            s = Sse2.Add(s, Sse2.Shuffle(s.AsInt32(), 0b01_00_11_10).AsInt16());
            s = Sse2.Add(s, Sse2.Shuffle(s.AsInt32(), 0b00_00_00_01).AsInt16());
            ((int*)meta)[1] = Sse2.Subtract(Vector128<short>.Zero, s).AsInt32().ToScalar();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<sbyte> Quantize32(float* x, Vector256<float> scale)
    {
        var i0 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(x), scale));
        var i1 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(x + 8), scale));
        var i2 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(x + 16), scale));
        var i3 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(x + 24), scale));
        var bytes = Avx2.PackSignedSaturate(Avx2.PackSignedSaturate(i0, i1), Avx2.PackSignedSaturate(i2, i3));
        return Avx2.PermuteVar8x32(bytes.AsInt32(), Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7)).AsSByte();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalMin(Vector256<float> v)
    {
        var m = Sse.Min(v.GetLower(), v.GetUpper());
        m = Sse.Min(m, Sse.MoveHighToLow(m, m));
        return Sse.MinScalar(m, Sse.Shuffle(m, m, 0x55)).ToScalar();
    }

    // =========================================================================
    // Weight packing
    // =========================================================================

    /// <summary>Pack columns [col, col + cols) of up to 16 rows. Missing rows become zero.</summary>
    internal static void Pack(GgmlType type, byte* w, long rowBytes, int rows, int col, int cols, byte* panel)
    {
        var blockSize = GgmlTypeInfo.BlockSize(type);
        var typeSize = GgmlTypeInfo.TypeSize(type);
        var blocks = cols / blockSize;
        w += (long)(col / blockSize) * typeSize;
        if (rows < Rows)
        {
            const int MaxSegmentBytes = BlockCols / 32 * 34;
            byte* padded = stackalloc byte[Rows * MaxSegmentBytes];
            var segmentBytes = blocks * typeSize;
            for (var r = 0; r < Rows; r++)
            {
                var row = new Span<byte>(padded + r * segmentBytes, segmentBytes);
                if (r < rows) new ReadOnlySpan<byte>(w + r * rowBytes, segmentBytes).CopyTo(row); else row.Clear();
            }
            PackBlocks(type, padded, segmentBytes, blocks, panel);
            return;
        }
        PackBlocks(type, w, rowBytes, blocks, panel);
    }

    private static void PackBlocks(GgmlType type, byte* w, long rowBytes, int blocks, byte* panel)
    {
        var fp16 = GgmlQuant.Fp16Table;
        switch (type)
        {
            case GgmlType.Q4_K: PackQ4K(w, rowBytes, blocks, panel, fp16); break;
            case GgmlType.Q5_K: PackQ5K(w, rowBytes, blocks, panel, fp16); break;
            case GgmlType.Q6_K: PackQ6K(w, rowBytes, blocks, panel, fp16); break;
            case GgmlType.Q4_0: PackQ40(w, rowBytes, blocks, panel, fp16); break;
            case GgmlType.Q5_0: PackQ50(w, rowBytes, blocks, panel, fp16); break;
            case GgmlType.Q8_0: PackQ80(w, rowBytes, blocks, panel, fp16); break;
            case GgmlType.F32: PackF<F32Weights>(w, rowBytes, blocks, (float*)panel); break;
            case GgmlType.F16: PackF<F16Weights>(w, rowBytes, blocks, (float*)panel); break;
            case GgmlType.BF16: PackF<BF16Weights>(w, rowBytes, blocks, (float*)panel); break;
            default: PackThroughInterleaved(type, w, rowBytes, blocks * GgmlTypeInfo.BlockSize(type), panel); break;
        }
    }

    /// <summary>For the less usual types: first the layout of decode. Only the last rows of a matrix, and matrices without an interleaved copy, need this.</summary>
    private static void PackThroughInterleaved(GgmlType type, byte* w, long rowBytes, int cols, byte* panel)
    {
        var panelBytes = InterleavedMatVec.PanelBytes(type, cols);
        byte* interleaved = stackalloc byte[Rows / InterleavedMatVec.Rows * (int)panelBytes];
        for (var p = 0; p < Rows / InterleavedMatVec.Rows; p++)
            InterleavedMatVec.Interleave(type, w + p * InterleavedMatVec.Rows * rowBytes, rowBytes, cols, interleaved + p * panelBytes);
        PackInterleaved(type, interleaved, panelBytes, cols, 0, cols, panel);
    }

    /// <summary>Transpose 16 bytes of 8 rows as dwords. Output i holds dword i of each row.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Transpose4(byte* p, long rowBytes, out Vector256<byte> v0, out Vector256<byte> v1, out Vector256<byte> v2, out Vector256<byte> v3)
    {
        var r4 = p + 4 * rowBytes;
        var r3 = 3 * rowBytes;
        var a0 = Avx2.InsertVector128(Sse2.LoadVector128((int*)p).ToVector256Unsafe(), Sse2.LoadVector128((int*)r4), 1);
        var a1 = Avx2.InsertVector128(Sse2.LoadVector128((int*)(p + rowBytes)).ToVector256Unsafe(), Sse2.LoadVector128((int*)(r4 + rowBytes)), 1);
        var a2 = Avx2.InsertVector128(Sse2.LoadVector128((int*)(p + 2 * rowBytes)).ToVector256Unsafe(), Sse2.LoadVector128((int*)(r4 + 2 * rowBytes)), 1);
        var a3 = Avx2.InsertVector128(Sse2.LoadVector128((int*)(p + r3)).ToVector256Unsafe(), Sse2.LoadVector128((int*)(r4 + r3)), 1);
        var t0 = Avx2.UnpackLow(a0, a1).AsInt64();
        var t1 = Avx2.UnpackHigh(a0, a1).AsInt64();
        var t2 = Avx2.UnpackLow(a2, a3).AsInt64();
        var t3 = Avx2.UnpackHigh(a2, a3).AsInt64();
        v0 = Avx2.UnpackLow(t0, t2).AsByte();
        v1 = Avx2.UnpackHigh(t0, t2).AsByte();
        v2 = Avx2.UnpackLow(t1, t3).AsByte();
        v3 = Avx2.UnpackHigh(t1, t3).AsByte();
    }

    /// <summary>Store the low nibbles of v at o and its high nibbles at (o + distance).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreNibbles(byte* o, int distance, Vector256<byte> v, Vector256<byte> mask)
    {
        Avx.Store(o, Avx2.And(v, mask));
        Avx.Store(o + distance, Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), mask));
    }

    /// <summary>The FP16 values at w of 16 rows as FP32.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackFloats(byte* w, long rowBytes, float* dst, float* fp16)
    {
        for (var r = 0; r < Rows; r += 4, w += 4 * rowBytes)
        {
            dst[r] = fp16[*(ushort*)w];
            dst[r + 1] = fp16[*(ushort*)(w + rowBytes)];
            dst[r + 2] = fp16[*(ushort*)(w + 2 * rowBytes)];
            dst[r + 3] = fp16[*(ushort*)(w + 3 * rowBytes)];
        }
    }

    /// <summary>D, Dmin, 6-bit scales and 6-bit mins of Q4_K and Q5_K (both types have the same 16-byte header).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackKHeader(byte* w, long rowBytes, byte* dst, float* fp16)
    {
        PackFloats(w, rowBytes, (float*)dst, fp16);
        PackFloats(w + 2, rowBytes, (float*)dst + 16, fp16);
        for (var half = 0; half < 2; half++)
        {
            Transpose4(w + half * 8 * rowBytes, rowBytes, out _, out var u0, out var u1, out var u2);
            PackKScales(u0, u1, u2, dst + half * 32);
        }
    }

    /// <summary>The 12 bytes of 6-bit scales and mins of 8 rows (dword i of each row in u_i) as int16 pairs.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackKScales(Vector256<byte> u0, Vector256<byte> u1, Vector256<byte> u2, byte* dst)
    {
        var mask3F = Vector256.Create((byte)0x3F);
        var mask0F = Vector256.Create((byte)0x0F);
        var mask30 = Vector256.Create((byte)0x30);
        var scales0 = Avx2.And(u0, mask3F);
        var scales1 = Avx2.Or(Avx2.And(u2, mask0F), Avx2.And(Avx2.ShiftRightLogical(u0.AsUInt16(), 2).AsByte(), mask30));
        var mins0 = Avx2.And(u1, mask3F);
        var mins1 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(u2.AsUInt16(), 4).AsByte(), mask0F), Avx2.And(Avx2.ShiftRightLogical(u1.AsUInt16(), 2).AsByte(), mask30));
        var o = dst + KScales;
        for (var i = 0; i < 4; i++)
        {
            // Byte i of each row as an int16 pair (s, s).
            var pick = Avx2.Or(Vector256.Create(0x80008000u).AsByte(), Avx2.Add(RowDwords, Vector256.Create((uint)(i | i << 16)).AsByte()));
            Avx.Store(o + i * 64, Avx2.Shuffle(scales0, pick));
            Avx.Store(o + i * 64 + 256, Avx2.Shuffle(scales1, pick));
        }
        o = dst + KMins;
        for (var i = 0; i < 2; i++)
        {
            // Bytes 2i and 2i + 1 of each row as an int16 pair.
            var pick = Avx2.Or(Vector256.Create(0x80008000u).AsByte(), Avx2.Add(RowDwords, Vector256.Create((uint)(2 * i | (2 * i + 1) << 16)).AsByte()));
            Avx.Store(o + i * 64, Avx2.Shuffle(mins0, pick));
            Avx.Store(o + i * 64 + 128, Avx2.Shuffle(mins1, pick));
        }
    }

    /// <summary>Shuffle base: the byte offset of its dword in bytes 0 and 2 of each dword.</summary>
    private static Vector256<byte> RowDwords
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Vector256.Create(0u, 0x00040004u, 0x00080008u, 0x000C000Cu, 0u, 0x00040004u, 0x00080008u, 0x000C000Cu).AsByte();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ4K(byte* w, long rowBytes, int blocks, byte* dst, float* fp16)
    {
        var mask = Vector256.Create((byte)0x0F);
        for (; blocks > 0; blocks--, w += sizeof(BlockQ4_K), dst += KPanelBytes)
        {
            PackKHeader(w, rowBytes, dst, fp16);
            for (var half = 0; half < 2; half++)
            {
                var p = w + half * 8 * rowBytes + 16;
                var o = dst + KWeights + half * 32;
                for (var c = 0; c < 4; c++, p += 32, o += 1024)
                {
                    Transpose4(p, rowBytes, out var v0, out var v1, out var v2, out var v3);
                    StoreNibbles(o, 512, v0, mask);
                    StoreNibbles(o + 64, 512, v1, mask);
                    StoreNibbles(o + 128, 512, v2, mask);
                    StoreNibbles(o + 192, 512, v3, mask);
                    Transpose4(p + 16, rowBytes, out v0, out v1, out v2, out v3);
                    StoreNibbles(o + 256, 512, v0, mask);
                    StoreNibbles(o + 320, 512, v1, mask);
                    StoreNibbles(o + 384, 512, v2, mask);
                    StoreNibbles(o + 448, 512, v3, mask);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ5K(byte* w, long rowBytes, int blocks, byte* dst, float* fp16)
    {
        for (; blocks > 0; blocks--, w += sizeof(BlockQ5_K), dst += KPanelBytes)
        {
            PackKHeader(w, rowBytes, dst, fp16);
            for (var half = 0; half < 2; half++)
            {
                for (var part = 0; part < 2; part++)
                {
                    var p = w + half * 8 * rowBytes + 16 + part * 16;
                    var o = dst + KWeights + half * 32 + part * 256;
                    Transpose4(p, rowBytes, out var h0, out var h1, out var h2, out var h3);
                    p += 32;
                    for (var c = 0; c < 4; c++, p += 32, o += 1024)
                    {
                        Transpose4(p, rowBytes, out var v0, out var v1, out var v2, out var v3);
                        StoreNibblesBit4(o, 512, v0, h0);
                        StoreNibblesBit4(o + 64, 512, v1, h1);
                        StoreNibblesBit4(o + 128, 512, v2, h2);
                        StoreNibblesBit4(o + 192, 512, v3, h3);
                        // The next 32 columns use the next two high bits.
                        h0 = Avx2.ShiftRightLogical(h0.AsUInt16(), 2).AsByte();
                        h1 = Avx2.ShiftRightLogical(h1.AsUInt16(), 2).AsByte();
                        h2 = Avx2.ShiftRightLogical(h2.AsUInt16(), 2).AsByte();
                        h3 = Avx2.ShiftRightLogical(h3.AsUInt16(), 2).AsByte();
                    }
                }
            }
        }
    }

    /// <summary>Store the low nibbles of v at o and its high nibbles at (o + distance), with bit 0 and bit 1 of h as their fifth bit.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreNibblesBit4(byte* o, int distance, Vector256<byte> v, Vector256<byte> h)
    {
        var mask = Vector256.Create((byte)0x0F);
        var bit4 = Vector256.Create((byte)0x10);
        Avx.Store(o, Avx2.Or(Avx2.And(v, mask), Avx2.And(Avx2.ShiftLeftLogical(h.AsUInt16(), 4).AsByte(), bit4)));
        Avx.Store(o + distance, Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), mask), Avx2.And(Avx2.ShiftLeftLogical(h.AsUInt16(), 3).AsByte(), bit4)));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ6K(byte* w, long rowBytes, int blocks, byte* dst, float* fp16)
    {
        for (; blocks > 0; blocks--, w += sizeof(BlockQ6_K), dst += K6PanelBytes)
        {
            PackFloats(w + 208, rowBytes, (float*)dst, fp16);
            for (var half = 0; half < 2; half++)
            {
                var wh = w + half * 8 * rowBytes;
                Transpose4(wh + 192, rowBytes, out var s0, out var s1, out var s2, out var s3);
                PackQ6KScales(s0, dst + K6Scales + half * 32);
                PackQ6KScales(s1, dst + K6Scales + half * 32 + 256);
                PackQ6KScales(s2, dst + K6Scales + half * 32 + 512);
                PackQ6KScales(s3, dst + K6Scales + half * 32 + 768);
                for (var n = 0; n < 2; n++)
                {
                    for (var part = 0; part < 2; part++)
                    {
                        var o = dst + K6Weights + n * 2048 + half * 32 + part * 256;
                        Transpose4(wh + n * 64 + part * 16, rowBytes, out var a0, out var a1, out var a2, out var a3);
                        Transpose4(wh + 128 + n * 32 + part * 16, rowBytes, out var h0, out var h1, out var h2, out var h3);
                        StoreQ6K(o, a0, Avx2.ShiftLeftLogical(h0.AsUInt16(), 4).AsByte(), h0);
                        StoreQ6K(o + 64, a1, Avx2.ShiftLeftLogical(h1.AsUInt16(), 4).AsByte(), h1);
                        StoreQ6K(o + 128, a2, Avx2.ShiftLeftLogical(h2.AsUInt16(), 4).AsByte(), h2);
                        StoreQ6K(o + 192, a3, Avx2.ShiftLeftLogical(h3.AsUInt16(), 4).AsByte(), h3);
                        Transpose4(wh + n * 64 + 32 + part * 16, rowBytes, out a0, out a1, out a2, out a3);
                        StoreQ6K(o + 512, a0, Avx2.ShiftLeftLogical(h0.AsUInt16(), 2).AsByte(), Avx2.ShiftRightLogical(h0.AsUInt16(), 2).AsByte());
                        StoreQ6K(o + 576, a1, Avx2.ShiftLeftLogical(h1.AsUInt16(), 2).AsByte(), Avx2.ShiftRightLogical(h1.AsUInt16(), 2).AsByte());
                        StoreQ6K(o + 640, a2, Avx2.ShiftLeftLogical(h2.AsUInt16(), 2).AsByte(), Avx2.ShiftRightLogical(h2.AsUInt16(), 2).AsByte());
                        StoreQ6K(o + 704, a3, Avx2.ShiftLeftLogical(h3.AsUInt16(), 2).AsByte(), Avx2.ShiftRightLogical(h3.AsUInt16(), 2).AsByte());
                    }
                }
            }
        }
    }

    /// <summary>Low and high nibbles of v with bits 4-5 of hLow and hHigh. The high nibbles are 64 columns after the low nibbles.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreQ6K(byte* o, Vector256<byte> v, Vector256<byte> hLow, Vector256<byte> hHigh)
    {
        var mask = Vector256.Create((byte)0x0F);
        var bits = Vector256.Create((byte)0x30);
        Avx.Store(o, Avx2.Or(Avx2.And(v, mask), Avx2.And(hLow, bits)));
        Avx.Store(o + 1024, Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), mask), Avx2.And(hHigh, bits)));
    }

    /// <summary>Four int8 scales of 8 rows (one dword per row): each scale as an int16 pair (s, s).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackQ6KScales(Vector256<byte> v, byte* scales)
    {
        // Move byte i to the high half of the int16 lanes, then sign-extend with an arithmetic shift.
        for (var i = 0; i < 4; i++)
        {
            var pick = Avx2.Or(Vector256.Create(0x00800080u).AsByte(), Avx2.ShiftLeftLogical(Avx2.Add(RowDwords, Vector256.Create((uint)(i | i << 16)).AsByte()).AsUInt16(), 8).AsByte());
            Avx.Store((short*)(scales + i * 64), Avx2.ShiftRightArithmetic(Avx2.Shuffle(v, pick).AsInt16(), 8));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ40(byte* w, long rowBytes, int blocks, byte* dst, float* fp16)
    {
        var mask = Vector256.Create((byte)0x0F);
        for (; blocks > 0; blocks--, w += sizeof(BlockQ4_0), dst += BPanelBytes)
        {
            PackFloats(w, rowBytes, (float*)dst, fp16);
            for (var half = 0; half < 2; half++)
            {
                var o = dst + BWeights + half * 32;
                Transpose4(w + half * 8 * rowBytes + 2, rowBytes, out var v0, out var v1, out var v2, out var v3);
                StoreNibbles(o, 256, v0, mask);
                StoreNibbles(o + 64, 256, v1, mask);
                StoreNibbles(o + 128, 256, v2, mask);
                StoreNibbles(o + 192, 256, v3, mask);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ50(byte* w, long rowBytes, int blocks, byte* dst, float* fp16)
    {
        var mask = Vector256.Create((byte)0x0F);
        for (; blocks > 0; blocks--, w += sizeof(BlockQ5_0), dst += BPanelBytes)
        {
            PackFloats(w, rowBytes, (float*)dst, fp16);
            for (var half = 0; half < 2; half++)
            {
                var o = dst + BWeights + half * 32;
                var wh = w + half * 8 * rowBytes;
                Transpose4(wh + 2, rowBytes, out var h, out _, out _, out _);
                Transpose4(wh + 6, rowBytes, out var v0, out var v1, out var v2, out var v3);
                var hi0 = Avx2.And(Avx2.ShiftRightLogical(v0.AsUInt16(), 4).AsByte(), mask);
                var hi1 = Avx2.And(Avx2.ShiftRightLogical(v1.AsUInt16(), 4).AsByte(), mask);
                var hi2 = Avx2.And(Avx2.ShiftRightLogical(v2.AsUInt16(), 4).AsByte(), mask);
                var hi3 = Avx2.And(Avx2.ShiftRightLogical(v3.AsUInt16(), 4).AsByte(), mask);
                // Byte b of the 32 high bits belongs to columns 8b..8b + 7.
                StoreQ50(o, Avx2.And(v0, mask), Avx2.And(v1, mask), h, 0);
                StoreQ50(o + 128, Avx2.And(v2, mask), Avx2.And(v3, mask), h, 1);
                StoreQ50(o + 256, hi0, hi1, h, 2);
                StoreQ50(o + 384, hi2, hi3, h, 3);
            }
        }
    }

    /// <summary>Two steps of 4 columns: u4 weights a and b plus the bits 0-3 and 4-7 of byte (index) of the high bits.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreQ50(byte* o, Vector256<byte> a, Vector256<byte> b, Vector256<byte> h, int index)
    {
        var bit4 = Vector256.Create((byte)0x10);
        var selectA = Vector256.Create(0x08040201u).AsByte();
        var selectB = Vector256.Create(0x80402010u).AsByte();
        var bits = Avx2.Shuffle(h, Vector256.Create(
            0x01010101u * (uint)index, 0x01010101u * (uint)(index + 4), 0x01010101u * (uint)(index + 8), 0x01010101u * (uint)(index + 12),
            0x01010101u * (uint)index, 0x01010101u * (uint)(index + 4), 0x01010101u * (uint)(index + 8), 0x01010101u * (uint)(index + 12)).AsByte());
        Avx.Store(o, Avx2.Or(a, Avx2.And(Avx2.CompareEqual(Avx2.And(bits, selectA), selectA), bit4)));
        Avx.Store(o + 64, Avx2.Or(b, Avx2.And(Avx2.CompareEqual(Avx2.And(bits, selectB), selectB), bit4)));
    }

    /// <summary>Q8_0 in offset-binary form (w + 128): the low nibbles in one plane, and the high nibbles in a second plane.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ80(byte* w, long rowBytes, int blocks, byte* dst, float* fp16)
    {
        var mask = Vector256.Create((byte)0x0F);
        var sign = Vector256.Create((byte)0x80);
        for (; blocks > 0; blocks--, w += sizeof(BlockQ8_0), dst += B8PanelBytes)
        {
            PackFloats(w, rowBytes, (float*)dst, fp16);
            for (var half = 0; half < 2; half++)
            {
                var o = dst + BWeights + half * 32;
                var p = w + half * 8 * rowBytes + 2;
                Transpose4(p, rowBytes, out var v0, out var v1, out var v2, out var v3);
                StoreNibbles(o, 512, Avx2.Xor(v0, sign), mask);
                StoreNibbles(o + 64, 512, Avx2.Xor(v1, sign), mask);
                StoreNibbles(o + 128, 512, Avx2.Xor(v2, sign), mask);
                StoreNibbles(o + 192, 512, Avx2.Xor(v3, sign), mask);
                Transpose4(p + 16, rowBytes, out v0, out v1, out v2, out v3);
                StoreNibbles(o + 256, 512, Avx2.Xor(v0, sign), mask);
                StoreNibbles(o + 320, 512, Avx2.Xor(v1, sign), mask);
                StoreNibbles(o + 384, 512, Avx2.Xor(v2, sign), mask);
                StoreNibbles(o + 448, 512, Avx2.Xor(v3, sign), mask);
            }
        }
    }

    // =========================================================================
    // Micro-kernels: 16 rows x 1..4 tokens (float weights: 4..6 tokens)
    // =========================================================================

    private interface ITokens { static abstract int N { get; } }
    private readonly struct N1 : ITokens { public static int N => 1; }
    private readonly struct N2 : ITokens { public static int N => 2; }
    private readonly struct N3 : ITokens { public static int N => 3; }
    private readonly struct N4 : ITokens { public static int N => 4; }
    private readonly struct N5 : ITokens { public static int N => 5; }
    private readonly struct N6 : ITokens { public static int N => 6; }

    /// <summary>
    /// Splits = number of int16 sums per 32 columns. OffsetShift: the unsigned weights are offset by 2^OffsetShift. TwoPlanes: u8 weights as two u4 planes.
    /// HasMinimum: the file has a minimum for each block (KernelK always uses it).
    /// </summary>
    private interface IFormat
    {
        static virtual int Splits => 1;
        static virtual int OffsetShift => 0;
        static virtual bool TwoPlanes => false;
        static virtual bool HasMinimum => false;
    }
    private readonly struct Q2KFormat : IFormat { public static bool HasMinimum => true; }
    private readonly struct Q4KFormat : IFormat;
    private readonly struct Q5KFormat : IFormat { public static int Splits => 2; }
    private readonly struct IQ4XSFormat : IFormat { public static bool TwoPlanes => true; }
    private readonly struct Q6KFormat : IFormat;
    private readonly struct IQ2Format : IFormat { public static bool TwoPlanes => true; }
    private readonly struct Q40Format : IFormat { public static int OffsetShift => 3; }
    private readonly struct Q41Format : IFormat { public static int OffsetShift => 3; public static bool HasMinimum => true; }
    private readonly struct Q50Format : IFormat { public static int OffsetShift => 4; }
    private readonly struct Q51Format : IFormat { public static int OffsetShift => 4; public static bool HasMinimum => true; }
    private readonly struct Q80Format : IFormat { public static int OffsetShift => 3; public static bool TwoPlanes => true; }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<sbyte> Columns4(sbyte* q) => Avx2.BroadcastScalarToVector256((int*)q).AsSByte();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddInt32(int* p, Vector256<int> v) => Avx.Store(p, Avx2.Add(Avx.LoadVector256(p), v));

    /// <summary>
    /// 4 columns of 16 rows. The order (products of two tokens, then their additions) is intentional: on Zen 3 it is about 14% faster than an
    /// alternating order, because an addition can occupy a pipe that the next product needs.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Step<TN>(byte* w, sbyte* q, nint q1, nint q2, nint q3, int step,
        ref Vector256<short> a00, ref Vector256<short> a01, ref Vector256<short> a10, ref Vector256<short> a11,
        ref Vector256<short> a20, ref Vector256<short> a21, ref Vector256<short> a30, ref Vector256<short> a31)
        where TN : struct, ITokens
    {
        var w0 = Avx.LoadVector256(w + step * 64);
        var w1 = Avx.LoadVector256(w + step * 64 + 32);
        Vector256<short> p2 = default, p3 = default;
        var b = Columns4(q + step * 4);
        var p0 = Avx2.MultiplyAddAdjacent(w0, b);
        var p1 = Avx2.MultiplyAddAdjacent(w1, b);
        if (TN.N > 1)
        {
            b = Columns4(q + q1 + step * 4);
            p2 = Avx2.MultiplyAddAdjacent(w0, b);
            p3 = Avx2.MultiplyAddAdjacent(w1, b);
        }
        a00 = Avx2.Add(a00, p0);
        a01 = Avx2.Add(a01, p1);
        if (TN.N > 1)
        {
            a10 = Avx2.Add(a10, p2);
            a11 = Avx2.Add(a11, p3);
        }
        if (TN.N > 2)
        {
            b = Columns4(q + q2 + step * 4);
            p0 = Avx2.MultiplyAddAdjacent(w0, b);
            p1 = Avx2.MultiplyAddAdjacent(w1, b);
            if (TN.N > 3)
            {
                b = Columns4(q + q3 + step * 4);
                p2 = Avx2.MultiplyAddAdjacent(w0, b);
                p3 = Avx2.MultiplyAddAdjacent(w1, b);
            }
            a20 = Avx2.Add(a20, p0);
            a21 = Avx2.Add(a21, p1);
            if (TN.N > 3)
            {
                a30 = Avx2.Add(a30, p2);
                a31 = Avx2.Add(a31, p3);
            }
        }
    }

    /// <summary>
    /// Q4_K / Q5_K: u4 products can be summed 8 times in int16 (15 * 127 * 2 * 8 = 30480), u5 products 4 times.
    /// IQ4_XS is (low nibble + 16 * high nibble - 128) and runs as two planes of 32 columns, because u8 products saturate int16. The scales of the high plane contain the factor 16.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KernelK<TN, TF>(byte* w, int superBlocks, sbyte* q, long qStride, byte* meta, long metaStride, float* acc, long accStride, bool first)
        where TN : struct, ITokens where TF : struct, IFormat
    {
        byte* raw = stackalloc byte[8 * 32 + 32];
        var sum = (int*)(((nint)raw + 31) & ~31);
        nint q1 = (nint)qStride, q2 = 2 * q1, q3 = 3 * q1;
        for (var sb = 0; sb < superBlocks; sb++, w += TF.TwoPlanes ? KTwoPanelBytes : KPanelBytes, meta += KMetaBytes)
        {
            var wp = w + (TF.TwoPlanes ? KTwoWeights : KWeights);
            var sc = (short*)(w + KScales);
            var firstPart = TF.TwoPlanes ? 16 : 8 * TF.Splits;
            for (var part = firstPart; part > 0; part--)
            {
                var a00 = Vector256<short>.Zero; var a01 = a00; var a10 = a00; var a11 = a00; var a20 = a00; var a21 = a00; var a30 = a00; var a31 = a00;
                Step<TN>(wp, q, q1, q2, q3, 0, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
                Step<TN>(wp, q, q1, q2, q3, 1, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
                Step<TN>(wp, q, q1, q2, q3, 2, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
                Step<TN>(wp, q, q1, q2, q3, 3, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
                if (TF.Splits == 1)
                {
                    Step<TN>(wp, q, q1, q2, q3, 4, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
                    Step<TN>(wp, q, q1, q2, q3, 5, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
                    Step<TN>(wp, q, q1, q2, q3, 6, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
                    Step<TN>(wp, q, q1, q2, q3, 7, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
                }
                wp += 512 / TF.Splits;
                if (!TF.TwoPlanes || (part & 1) != 0) q += 32 / TF.Splits;
                var s0 = Avx.LoadVector256(sc);
                var s1 = Avx.LoadVector256(sc + 16);
                if (part == firstPart)
                {
                    Avx.Store(sum, Avx2.MultiplyAddAdjacent(a00, s0));
                    Avx.Store(sum + 8, Avx2.MultiplyAddAdjacent(a01, s1));
                    if (TN.N > 1) { Avx.Store(sum + 16, Avx2.MultiplyAddAdjacent(a10, s0)); Avx.Store(sum + 24, Avx2.MultiplyAddAdjacent(a11, s1)); }
                    if (TN.N > 2) { Avx.Store(sum + 32, Avx2.MultiplyAddAdjacent(a20, s0)); Avx.Store(sum + 40, Avx2.MultiplyAddAdjacent(a21, s1)); }
                    if (TN.N > 3) { Avx.Store(sum + 48, Avx2.MultiplyAddAdjacent(a30, s0)); Avx.Store(sum + 56, Avx2.MultiplyAddAdjacent(a31, s1)); }
                }
                else
                {
                    AddInt32(sum, Avx2.MultiplyAddAdjacent(a00, s0));
                    AddInt32(sum + 8, Avx2.MultiplyAddAdjacent(a01, s1));
                    if (TN.N > 1) { AddInt32(sum + 16, Avx2.MultiplyAddAdjacent(a10, s0)); AddInt32(sum + 24, Avx2.MultiplyAddAdjacent(a11, s1)); }
                    if (TN.N > 2) { AddInt32(sum + 32, Avx2.MultiplyAddAdjacent(a20, s0)); AddInt32(sum + 40, Avx2.MultiplyAddAdjacent(a21, s1)); }
                    if (TN.N > 3) { AddInt32(sum + 48, Avx2.MultiplyAddAdjacent(a30, s0)); AddInt32(sum + 56, Avx2.MultiplyAddAdjacent(a31, s1)); }
                }
                // A scale covers 32 columns.
                if (TF.Splits == 1 || (part & 1) != 0) sc += 32;
            }

            var overwrite = first && sb == 0;
            var wD0 = Avx.LoadVector256((float*)w);
            var wD1 = Avx.LoadVector256((float*)w + 8);
            var wDm0 = TF.TwoPlanes ? Vector256<float>.Zero : Avx.LoadVector256((float*)w + 16);
            var wDm1 = TF.TwoPlanes ? Vector256<float>.Zero : Avx.LoadVector256((float*)w + 24);
            var mp0 = (short*)(w + KMins);
            var m00 = Avx.LoadVector256(mp0);
            var m01 = Avx.LoadVector256(mp0 + 32);
            var m02 = Avx.LoadVector256(mp0 + 64);
            var m03 = Avx.LoadVector256(mp0 + 96);
            var m10 = Avx.LoadVector256(mp0 + 16);
            var m11 = Avx.LoadVector256(mp0 + 48);
            var m12 = Avx.LoadVector256(mp0 + 80);
            var m13 = Avx.LoadVector256(mp0 + 112);
            for (var t = 0; t < TN.N; t++)
            {
                var mt = meta + t * metaStride;
                var d = Avx.BroadcastScalarToVector256((float*)mt);
                var b01 = Avx2.BroadcastScalarToVector256((int*)(mt + KSums32)).AsInt16();
                var b23 = Avx2.BroadcastScalarToVector256((int*)(mt + KSums32) + 1).AsInt16();
                var b45 = Avx2.BroadcastScalarToVector256((int*)(mt + KSums32) + 2).AsInt16();
                var b67 = Avx2.BroadcastScalarToVector256((int*)(mt + KSums32) + 3).AsInt16();
                var mins0 = Avx2.Add(
                    Avx2.Add(Avx2.MultiplyAddAdjacent(b01, m00), Avx2.MultiplyAddAdjacent(b23, m01)),
                    Avx2.Add(Avx2.MultiplyAddAdjacent(b45, m02), Avx2.MultiplyAddAdjacent(b67, m03)));
                var mins1 = Avx2.Add(
                    Avx2.Add(Avx2.MultiplyAddAdjacent(b01, m10), Avx2.MultiplyAddAdjacent(b23, m11)),
                    Avx2.Add(Avx2.MultiplyAddAdjacent(b45, m12), Avx2.MultiplyAddAdjacent(b67, m13)));
                var a = acc + t * accStride;
                var prev0 = overwrite ? Vector256<float>.Zero : Avx.LoadVector256(a);
                var prev1 = overwrite ? Vector256<float>.Zero : Avx.LoadVector256(a + 8);
                if (TF.TwoPlanes)
                {
                    var total0 = Avx2.Subtract(Avx.LoadVector256(sum + t * 16), mins0);
                    var total1 = Avx2.Subtract(Avx.LoadVector256(sum + t * 16 + 8), mins1);
                    Avx.Store(a, Fma.MultiplyAdd(Avx.Multiply(d, wD0), Avx.ConvertToVector256Single(total0), prev0));
                    Avx.Store(a + 8, Fma.MultiplyAdd(Avx.Multiply(d, wD1), Avx.ConvertToVector256Single(total1), prev1));
                }
                else
                {
                    var f0 = Fma.MultiplyAddNegated(Avx.Multiply(d, wDm0), Avx.ConvertToVector256Single(mins0), prev0);
                    var f1 = Fma.MultiplyAddNegated(Avx.Multiply(d, wDm1), Avx.ConvertToVector256Single(mins1), prev1);
                    Avx.Store(a, Fma.MultiplyAdd(Avx.Multiply(d, wD0), Avx.ConvertToVector256Single(Avx.LoadVector256(sum + t * 16)), f0));
                    Avx.Store(a + 8, Fma.MultiplyAdd(Avx.Multiply(d, wD1), Avx.ConvertToVector256Single(Avx.LoadVector256(sum + t * 16 + 8)), f1));
                }
            }
        }
    }

    /// <summary>
    /// Q2_K / Q3_K / Q6_K: 16 columns have one scale per row. For Q6_K and Q3_K, the int16 sums start at (-32 * column sums), so they end at the exact sums of the
    /// signed weights. Additions wrap, therefore only the end value must fit in int16: at most 32 * 127 * 2 * 4 = 32512.
    /// The values of the 2-bit IQ types are larger (43), so they are two planes with the same scales.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KernelK16<TN, TF>(byte* w, int superBlocks, sbyte* q, long qStride, byte* meta, long metaStride, float* acc, long accStride, bool first)
        where TN : struct, ITokens where TF : struct, IFormat
    {
        byte* raw = stackalloc byte[8 * 32 + 32];
        var sum = (int*)(((nint)raw + 31) & ~31);
        nint q1 = (nint)qStride, q2 = 2 * q1, q3 = 3 * q1;
        nint m1 = (nint)metaStride, m2 = 2 * m1, m3 = 3 * m1;
        for (var sb = 0; sb < superBlocks; sb++, w += TF.HasMinimum ? K2PanelBytes : TF.TwoPlanes ? K6TwoPanelBytes : K6PanelBytes, meta += KMetaBytes)
        {
            var wp = w + (TF.HasMinimum ? K2Weights : K6Weights);
            var sc = (short*)(w + (TF.HasMinimum ? K2Scales : K6Scales));
            var start = meta + KPairs16;
            var firstGroup = TF.TwoPlanes ? 32 : 16;
            for (var group = firstGroup; group > 0; group--)
            {
                var a00 = TF.HasMinimum ? Vector256<short>.Zero : Avx2.BroadcastScalarToVector256((int*)start).AsInt16(); var a01 = a00;
                var a10 = TN.N > 1 && !TF.HasMinimum ? Avx2.BroadcastScalarToVector256((int*)(start + m1)).AsInt16() : Vector256<short>.Zero; var a11 = a10;
                var a20 = TN.N > 2 && !TF.HasMinimum ? Avx2.BroadcastScalarToVector256((int*)(start + m2)).AsInt16() : Vector256<short>.Zero; var a21 = a20;
                var a30 = TN.N > 3 && !TF.HasMinimum ? Avx2.BroadcastScalarToVector256((int*)(start + m3)).AsInt16() : Vector256<short>.Zero; var a31 = a30;
                Step<TN>(wp, q, q1, q2, q3, 0, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
                Step<TN>(wp, q, q1, q2, q3, 1, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
                Step<TN>(wp, q, q1, q2, q3, 2, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
                Step<TN>(wp, q, q1, q2, q3, 3, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
                var s0 = Avx.LoadVector256(sc);
                var s1 = Avx.LoadVector256(sc + 16);
                if (group == firstGroup)
                {
                    Avx.Store(sum, Avx2.MultiplyAddAdjacent(a00, s0));
                    Avx.Store(sum + 8, Avx2.MultiplyAddAdjacent(a01, s1));
                    if (TN.N > 1) { Avx.Store(sum + 16, Avx2.MultiplyAddAdjacent(a10, s0)); Avx.Store(sum + 24, Avx2.MultiplyAddAdjacent(a11, s1)); }
                    if (TN.N > 2) { Avx.Store(sum + 32, Avx2.MultiplyAddAdjacent(a20, s0)); Avx.Store(sum + 40, Avx2.MultiplyAddAdjacent(a21, s1)); }
                    if (TN.N > 3) { Avx.Store(sum + 48, Avx2.MultiplyAddAdjacent(a30, s0)); Avx.Store(sum + 56, Avx2.MultiplyAddAdjacent(a31, s1)); }
                }
                else
                {
                    AddInt32(sum, Avx2.MultiplyAddAdjacent(a00, s0));
                    AddInt32(sum + 8, Avx2.MultiplyAddAdjacent(a01, s1));
                    if (TN.N > 1) { AddInt32(sum + 16, Avx2.MultiplyAddAdjacent(a10, s0)); AddInt32(sum + 24, Avx2.MultiplyAddAdjacent(a11, s1)); }
                    if (TN.N > 2) { AddInt32(sum + 32, Avx2.MultiplyAddAdjacent(a20, s0)); AddInt32(sum + 40, Avx2.MultiplyAddAdjacent(a21, s1)); }
                    if (TN.N > 3) { AddInt32(sum + 48, Avx2.MultiplyAddAdjacent(a30, s0)); AddInt32(sum + 56, Avx2.MultiplyAddAdjacent(a31, s1)); }
                }
                wp += 256;
                if (TF.TwoPlanes && (group & 1) == 0) continue; // The second plane is next.
                q += 16; sc += 32; start += 4;
            }

            var overwrite = first && sb == 0;
            var wD0 = Avx.LoadVector256((float*)w);
            var wD1 = Avx.LoadVector256((float*)w + 8);
            var wDm0 = TF.HasMinimum ? Avx.LoadVector256((float*)w + 16) : Vector256<float>.Zero;
            var wDm1 = TF.HasMinimum ? Avx.LoadVector256((float*)w + 24) : Vector256<float>.Zero;
            for (var t = 0; t < TN.N; t++)
            {
                var d = Avx.BroadcastScalarToVector256((float*)(meta + t * metaStride));
                var a = acc + t * accStride;
                var prev0 = overwrite ? Vector256<float>.Zero : Avx.LoadVector256(a);
                var prev1 = overwrite ? Vector256<float>.Zero : Avx.LoadVector256(a + 8);
                if (TF.HasMinimum)
                {
                    var mins0 = Vector256<int>.Zero;
                    var mins1 = Vector256<int>.Zero;
                    for (var i = 0; i < 8; i++)
                    {
                        var b = Avx2.BroadcastScalarToVector256((int*)(meta + t * metaStride + KSums16) + i).AsInt16();
                        mins0 = Avx2.Add(mins0, Avx2.MultiplyAddAdjacent(b, Avx.LoadVector256((short*)(w + K2Mins + i * 64))));
                        mins1 = Avx2.Add(mins1, Avx2.MultiplyAddAdjacent(b, Avx.LoadVector256((short*)(w + K2Mins + i * 64 + 32))));
                    }
                    prev0 = Fma.MultiplyAddNegated(Avx.Multiply(d, wDm0), Avx.ConvertToVector256Single(mins0), prev0);
                    prev1 = Fma.MultiplyAddNegated(Avx.Multiply(d, wDm1), Avx.ConvertToVector256Single(mins1), prev1);
                }
                Avx.Store(a, Fma.MultiplyAdd(Avx.Multiply(d, wD0), Avx.ConvertToVector256Single(Avx.LoadVector256(sum + t * 16)), prev0));
                Avx.Store(a + 8, Fma.MultiplyAdd(Avx.Multiply(d, wD1), Avx.ConvertToVector256Single(Avx.LoadVector256(sum + t * 16 + 8)), prev1));
            }
        }
    }

    /// <summary>
    /// Q4_0 / Q5_0 / Q8_0: each 32-column block has a float scale. The sums start at (-offset * column sums), so they end at the exact sums of the
    /// signed weights. Additions wrap, therefore only the end value must fit in int16: at most 16 * 127 * 2 * 8 = 32512 for Q5_0.
    /// Q8_0 is (low nibble + 16 * (high nibble - 8)) and runs as two planes, because u8 products saturate int16.
    /// Q4_1 / Q5_1 are the same with one more product: (the value of the middle code) * (the sum of the columns).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KernelB<TN, TF>(byte* w, int blocks, sbyte* q, long qStride, byte* meta, long metaStride, float* acc, long accStride, bool first)
        where TN : struct, ITokens where TF : struct, IFormat
    {
        byte* raw = stackalloc byte[8 * 32 + 32];
        var low = (int*)(((nint)raw + 31) & ~31);
        nint q1 = (nint)qStride, q2 = 2 * q1, q3 = 3 * q1;
        var ones = Vector256.Create((short)1);
        for (var bl = 0; bl < blocks; bl++, meta += BMetaBytes, q += 32)
        {
            var wp = w + (TF.HasMinimum ? B1Weights : BWeights);
            if (TF.TwoPlanes)
            {
                var l00 = Vector256<short>.Zero; var l01 = l00; var l10 = l00; var l11 = l00; var l20 = l00; var l21 = l00; var l30 = l00; var l31 = l00;
                Step<TN>(wp, q, q1, q2, q3, 0, ref l00, ref l01, ref l10, ref l11, ref l20, ref l21, ref l30, ref l31);
                Step<TN>(wp, q, q1, q2, q3, 1, ref l00, ref l01, ref l10, ref l11, ref l20, ref l21, ref l30, ref l31);
                Step<TN>(wp, q, q1, q2, q3, 2, ref l00, ref l01, ref l10, ref l11, ref l20, ref l21, ref l30, ref l31);
                Step<TN>(wp, q, q1, q2, q3, 3, ref l00, ref l01, ref l10, ref l11, ref l20, ref l21, ref l30, ref l31);
                Step<TN>(wp, q, q1, q2, q3, 4, ref l00, ref l01, ref l10, ref l11, ref l20, ref l21, ref l30, ref l31);
                Step<TN>(wp, q, q1, q2, q3, 5, ref l00, ref l01, ref l10, ref l11, ref l20, ref l21, ref l30, ref l31);
                Step<TN>(wp, q, q1, q2, q3, 6, ref l00, ref l01, ref l10, ref l11, ref l20, ref l21, ref l30, ref l31);
                Step<TN>(wp, q, q1, q2, q3, 7, ref l00, ref l01, ref l10, ref l11, ref l20, ref l21, ref l30, ref l31);
                Avx.Store(low, Avx2.MultiplyAddAdjacent(l00, ones));
                Avx.Store(low + 8, Avx2.MultiplyAddAdjacent(l01, ones));
                if (TN.N > 1) { Avx.Store(low + 16, Avx2.MultiplyAddAdjacent(l10, ones)); Avx.Store(low + 24, Avx2.MultiplyAddAdjacent(l11, ones)); }
                if (TN.N > 2) { Avx.Store(low + 32, Avx2.MultiplyAddAdjacent(l20, ones)); Avx.Store(low + 40, Avx2.MultiplyAddAdjacent(l21, ones)); }
                if (TN.N > 3) { Avx.Store(low + 48, Avx2.MultiplyAddAdjacent(l30, ones)); Avx.Store(low + 56, Avx2.MultiplyAddAdjacent(l31, ones)); }
                wp += 512;
            }

            var a00 = NegativeOffset<TF>(meta); var a01 = a00;
            var a10 = TN.N > 1 ? NegativeOffset<TF>(meta + metaStride) : default; var a11 = a10;
            var a20 = TN.N > 2 ? NegativeOffset<TF>(meta + 2 * metaStride) : default; var a21 = a20;
            var a30 = TN.N > 3 ? NegativeOffset<TF>(meta + 3 * metaStride) : default; var a31 = a30;
            Step<TN>(wp, q, q1, q2, q3, 0, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
            Step<TN>(wp, q, q1, q2, q3, 1, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
            Step<TN>(wp, q, q1, q2, q3, 2, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
            Step<TN>(wp, q, q1, q2, q3, 3, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
            Step<TN>(wp, q, q1, q2, q3, 4, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
            Step<TN>(wp, q, q1, q2, q3, 5, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
            Step<TN>(wp, q, q1, q2, q3, 6, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
            Step<TN>(wp, q, q1, q2, q3, 7, ref a00, ref a01, ref a10, ref a11, ref a20, ref a21, ref a30, ref a31);
            var overwrite = first && bl == 0;
            FinishB<TF>(w, a00, a01, low, meta, acc, overwrite);
            if (TN.N > 1) FinishB<TF>(w, a10, a11, low + 16, meta + metaStride, acc + accStride, overwrite);
            if (TN.N > 2) FinishB<TF>(w, a20, a21, low + 32, meta + 2 * metaStride, acc + 2 * accStride, overwrite);
            if (TN.N > 3) FinishB<TF>(w, a30, a31, low + 48, meta + 3 * metaStride, acc + 3 * accStride, overwrite);
            w = wp + 512;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> NegativeOffset<TF>(byte* meta) where TF : struct, IFormat =>
        TF.OffsetShift == 3
            ? Avx2.ShiftLeftLogical(Avx2.BroadcastScalarToVector256((int*)meta + 1).AsInt16(), 3)
            : Avx2.ShiftLeftLogical(Avx2.BroadcastScalarToVector256((int*)meta + 1).AsInt16(), 4);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FinishB<TF>(byte* w, Vector256<short> a0, Vector256<short> a1, int* low, byte* meta, float* acc, bool overwrite) where TF : struct, IFormat
    {
        var unit = Vector256.Create((short)(TF.TwoPlanes ? 16 : 1));
        var i0 = Avx2.MultiplyAddAdjacent(a0, unit);
        var i1 = Avx2.MultiplyAddAdjacent(a1, unit);
        if (TF.TwoPlanes)
        {
            i0 = Avx2.Add(i0, Avx.LoadVector256(low));
            i1 = Avx2.Add(i1, Avx.LoadVector256(low + 8));
        }
        var d = Avx.BroadcastScalarToVector256((float*)meta);
        var prev0 = overwrite ? Vector256<float>.Zero : Avx.LoadVector256(acc);
        var prev1 = overwrite ? Vector256<float>.Zero : Avx.LoadVector256(acc + 8);
        var r0 = Fma.MultiplyAdd(Avx.Multiply(d, Avx.LoadVector256((float*)w)), Avx.ConvertToVector256Single(i0), prev0);
        var r1 = Fma.MultiplyAdd(Avx.Multiply(d, Avx.LoadVector256((float*)w + 8)), Avx.ConvertToVector256Single(i1), prev1);
        if (TF.HasMinimum)
        {
            var negativeSum = Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.BroadcastScalarToVector256((int*)meta + 1).AsInt16(), Vector256<short>.One));
            var sum = Avx.Multiply(d, negativeSum);
            r0 = Fma.MultiplyAddNegated(sum, Avx.LoadVector256((float*)w + 16), r0);
            r1 = Fma.MultiplyAddNegated(sum, Avx.LoadVector256((float*)w + 24), r1);
        }
        Avx.Store(acc, r0);
        Avx.Store(acc + 8, r1);
    }

    /// <summary>Names the methods that the first prompt needs for interleaved weights of this format.</summary>
    internal static void AddFirstMethods(KernelPreparation list, GgmlType type)
    {
        var self = typeof(PackedGemm);
        switch (type)
        {
            case GgmlType.Q2_K: AddQuantized(nameof(QuantizeK), nameof(PackInterleavedQ2K), nameof(KernelK16), typeof(Q2KFormat)); break;
            case GgmlType.Q3_K: AddQuantized(nameof(QuantizeK), nameof(PackInterleavedQ3K), nameof(KernelK16), typeof(Q6KFormat)); break;
            case GgmlType.Q4_K: AddQuantized(nameof(QuantizeK), nameof(PackInterleavedQ4K), nameof(KernelK), typeof(Q4KFormat)); break;
            case GgmlType.Q5_K: AddQuantized(nameof(QuantizeK), nameof(PackInterleavedQ5K), nameof(KernelK), typeof(Q5KFormat)); break;
            case GgmlType.Q6_K: AddQuantized(nameof(QuantizeK), nameof(PackInterleavedQ6K), nameof(KernelK16), typeof(Q6KFormat)); break;
            case GgmlType.Q4_0: AddQuantized(nameof(QuantizeB), nameof(PackInterleavedQ4), nameof(KernelB), typeof(Q40Format)); break;
            case GgmlType.Q4_1: AddQuantized(nameof(QuantizeB), nameof(PackInterleavedQ4), nameof(KernelB), typeof(Q41Format)); break;
            case GgmlType.Q5_0: AddQuantized(nameof(QuantizeB), nameof(PackInterleavedQ5), nameof(KernelB), typeof(Q50Format)); break;
            case GgmlType.Q5_1: AddQuantized(nameof(QuantizeB), nameof(PackInterleavedQ5), nameof(KernelB), typeof(Q51Format)); break;
            case GgmlType.Q8_0: AddQuantized(nameof(QuantizeB), nameof(PackInterleavedQ80), nameof(KernelB), typeof(Q80Format)); break;
            case GgmlType.IQ4_NL: AddQuantized(nameof(QuantizeB), nameof(PackInterleavedIQ4NL), nameof(KernelB), typeof(Q80Format)); break;
            case GgmlType.IQ4_XS: AddQuantized(nameof(QuantizeK), nameof(PackInterleavedIQ4XS), nameof(KernelK), typeof(IQ4XSFormat)); break;
            case GgmlType.IQ3_S: AddQuantized(nameof(QuantizeK), nameof(PackInterleavedIQ3S), nameof(KernelK), typeof(Q4KFormat)); break;
            case GgmlType.IQ3_XXS: AddQuantized(nameof(QuantizeK), nameof(PackInterleavedCodes16), nameof(KernelK16), typeof(Q6KFormat)); break;
            case GgmlType.IQ2_S:
            case GgmlType.IQ2_XS:
            case GgmlType.IQ2_XXS: AddQuantized(nameof(QuantizeK), nameof(PackInterleavedCodes16), nameof(KernelK16), typeof(IQ2Format)); break;
            case GgmlType.F32: AddFloat(typeof(F32Weights)); break;
            case GgmlType.F16: AddFloat(typeof(F16Weights)); break;
            case GgmlType.BF16: AddFloat(typeof(BF16Weights)); break;
            default: return;
        }
        list.Add(self, nameof(ApplyActivationInPlace), nameof(TryRun), nameof(RunGroup), nameof(CommitPrepared), nameof(PrepareUnit), nameof(CopyGroup));

        // The length of a prompt decides which kernels for less than the largest number of tokens it needs.
        void AddQuantized(string quantize, string pack, string kernel, Type format)
        {
            list.Add(self, quantize, pack);
            foreach (var tokens in (Type[])[typeof(N4), typeof(N1), typeof(N2), typeof(N3)]) list.Add(self, kernel, [tokens, format]);
        }

        void AddFloat(Type format)
        {
            list.Add(self, nameof(PackF), [format]);
            foreach (var tokens in (Type[])[typeof(N6), typeof(N4), typeof(N5)]) list.Add(self, nameof(KernelF), [tokens]);
            list.Add(self, nameof(Pack));
        }
    }
}
