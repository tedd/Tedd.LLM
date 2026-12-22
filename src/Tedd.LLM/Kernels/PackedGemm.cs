// Purpose: row-interleaved quantized GEMM for prefill and batched decode on AVX2+FMA CPUs.
// Responsibilities: quantize the activations, pack 16 weight rows at a time into u8 panels, and run 16-row x 1..4-token micro-kernels for Q4_K, Q5_K, Q6_K, Q4_0, Q5_0 and Q8_0.
// Design intent: every SIMD lane belongs to one weight row, so the inner loop has no horizontal reductions (SIMD-09) and stays in int16 for as long as the weight width permits (SIMD-10).
// Weights are packed just in time into an L1-sized buffer. The mapped GGUF stays the only copy of the model.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Kernels;

/// <summary>One weight matrix of a packed GEMM job: Out[t, r] = X[t] * W[r] (+ Bias[r]).</summary>
internal unsafe struct GemmProjection(GgmlType type, byte* w, long rowBytes, int m, float* output, float* bias = null)
{
    public byte* W = w;
    public long RowBytes = rowBytes;
    public GgmlType Type = type;
    public int M = m;
    public float* Out = output;
    public float* Bias = bias;

    public static GemmProjection From(GgufTensorInfo w, float* output, float* bias = null) =>
        new(w.Type, w.DataPointer, w.RowBytes, checked((int)w.Ne1), output, bias);
}

internal enum GemmActivation { None, SwiGlu, GeGlu }

/// <summary>
/// Work that prepares the activations of a GEMM: State[t] += Residual[t] (optional), then X[t] = RmsNorm(State[t], Weight).
/// The GEMM runs it per token in its quantize phase, which removes one dispatch and keeps the token in L1 between the steps.
/// </summary>
internal unsafe struct GemmPrologue(float* state, float* residual, float* weight, float eps)
{
    public float* State = state;
    public float* Residual = residual;
    public float* Weight = weight;
    public float Eps = eps;

    public readonly void RunToken(int t, float* x, int k)
    {
        var off = (long)t * k;
        if (Residual != null) CpuTensorOps.AddInPlace(State + off, Residual + off, k);
        CpuTensorOps.RmsNorm(State + off, Weight, x + off, k, Eps);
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
internal static unsafe class PackedGemm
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

    // Q6_K panel: float D[16] | scale pairs int16 8x32 | scales int16 16x32 | u8 weights.
    private const int K6Pairs = 64, K6Scales = 576, K6Weights = 1600, K6PanelBytes = K6Weights + 4096;

    // 32-column block of 16 rows: float D[16] | u8 weights [8 steps][16 rows][4 columns].
    private const int BWeights = 64, BPanelBytes = BWeights + 512;

    // Activation metadata. K: 64 bytes per 256 columns = float D | pad | int16 sums of 32 [8] | int16 sums of 16 [16]. B: 8 bytes per 32 columns = float D | int32 sum.
    private const int KMetaBytes = 64, KSums32 = 16, KSums16 = 32, BMetaBytes = 8;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsK(GgmlType type) => type is GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K;

    internal static bool Supports(GgmlType type, int k) =>
        Avx2.IsSupported && Fma.IsSupported && !CpuTensorOps.UseExactFloat32Dot &&
        (IsK(type) ? k % 256 == 0 : type is GgmlType.Q4_0 or GgmlType.Q5_0 or GgmlType.Q8_0 && k % 32 == 0);

    // =========================================================================
    // Job dispatch
    // =========================================================================

    [StructLayout(LayoutKind.Sequential)]
    private struct Job
    {
        public GemmProjection P0, P1, P2, P3;
        public int Count, K, Tokens, Groups;
        public GemmActivation Act;
        public GemmPrologue Prologue;
        public float* X;
        public sbyte* QK, QB;
        public byte* MetaK, MetaB;
        public long QStride, MetaKStride, MetaBStride;
        private fixed long _pad0[8];
        public int NextToken;
        private fixed long _pad1[8];
        public int QuantizedTokens;
        private fixed long _pad2[8];
        public int NextGroup;
        private fixed long _pad3[8];
    }

    /// <summary>
    /// Run up to 4 projections of the same activations in one dispatch. With an activation function, projection 0 is the gate, projection 1 is the up
    /// projection, and only projection 0 has an output. Returns false when the batch or a weight type is not suitable; the caller then uses its own path.
    /// </summary>
    internal static bool TryRun(ReadOnlySpan<GemmProjection> projections, float* x, int k, int tokens, int threads, GemmActivation act = GemmActivation.None, GemmPrologue prologue = default)
    {
        if (tokens < MinTokens) return false;
        bool needK = false, needB = false;
        foreach (ref readonly var p in projections)
        {
            if (!Supports(p.Type, k)) return false;
            if (IsK(p.Type)) needK = true; else needB = true;
        }

        Job job = default;
        job.Count = projections.Length;
        job.K = k; job.Tokens = tokens; job.Act = act; job.X = x; job.Prologue = prologue;
        var dst = &job.P0;
        for (var i = 0; i < projections.Length; i++)
        {
            dst[i] = projections[i];
            if (act == GemmActivation.None || i == 0) job.Groups += (projections[i].M + Rows - 1) / Rows;
        }

        // The extra 64 bytes per token keep equal columns of successive tokens in different L1 sets.
        job.QStride = ((k + 63) & ~63) + 64;
        job.MetaKStride = k / 256 * KMetaBytes;
        job.MetaBStride = (k / 32 * BMetaBytes + 63) & ~63;
        var bytesK = needK ? (job.QStride + job.MetaKStride) * tokens : 0;
        var bytesB = needB ? (job.QStride + job.MetaBStride) * tokens : 0;

        var pool = CpuWorkerPool.Shared;
        var acquired = pool.TryAcquire();
        try
        {
            var buf = acquired ? pool.GetAlignedScratchA((nuint)(bytesK + bytesB)) : ThreadScratch.Get(1, bytesK + bytesB);
            if (needK) { job.QK = (sbyte*)buf; job.MetaK = buf + job.QStride * tokens; }
            if (needB) { job.QB = (sbyte*)(buf + bytesK); job.MetaB = buf + bytesK + job.QStride * tokens; }
            if (acquired) pool.RunOwned(Math.Min(Math.Max(1, threads), Math.Max(job.Groups, 1)), &Worker, &job, workSharing: true);
            else Worker(0, 1, &job);
        }
        finally
        {
            if (acquired) pool.Release();
        }
        return true;
    }

    /// <summary>Per-thread aligned buffers. Slot 0 holds panels, slot 1 holds activations of a caller that does not own the pool.</summary>
    private sealed class ThreadScratch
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

    private static void Worker(int tid, int nThreads, void* state)
    {
        ref var j = ref *(Job*)state;

        // Phase 1: prepare and quantize the activations. No worker reads the result before all tokens are complete.
        const int TokenChunk = 2;
        var quantized = 0;
        while (true)
        {
            var t0 = Interlocked.Add(ref j.NextToken, TokenChunk) - TokenChunk;
            if (t0 >= j.Tokens) break;
            for (var t = t0; t < Math.Min(j.Tokens, t0 + TokenChunk); t++, quantized++)
            {
                var xt = j.X + (long)t * j.K;
                if (j.Prologue.State != null) j.Prologue.RunToken(t, j.X, j.K);
                if (j.QK != null) QuantizeK(xt, j.QK + t * j.QStride, j.MetaK + t * j.MetaKStride, j.K);
                if (j.QB != null) QuantizeB(xt, j.QB + t * j.QStride, (float*)(j.MetaB + t * j.MetaBStride), j.K);
            }
        }
        if (nThreads > 1)
        {
            if (quantized > 0) Interlocked.Add(ref j.QuantizedTokens, quantized);
            var spins = 0;
            while (Volatile.Read(ref j.QuantizedTokens) != j.Tokens)
            {
                if (spins++ < 2_000) X86Base.Pause(); else Thread.Yield();
            }
        }

        // Phase 2: 16-row groups, claimed one at a time.
        const long PanelBytes = BlockCols / 256 * K6PanelBytes;
        var tmpBytes = (long)j.Tokens * Rows * sizeof(float);
        var scratch = ThreadScratch.Get(0, PanelBytes + 2 * tmpBytes);
        var tmp0 = (float*)(scratch + PanelBytes);
        var tmp1 = tmp0 + (long)j.Tokens * Rows;
        var projections = (GemmProjection*)Unsafe.AsPointer(ref j.P0);
        var gated = j.Act != GemmActivation.None;
        var claimed = -1;
        var warm = false;
        while (true)
        {
            var g = claimed >= 0 ? claimed : Interlocked.Increment(ref j.NextGroup) - 1;
            if (g >= j.Groups) return;

            // Claim the next group early, so that its weights arrive from DRAM while the kernels of this group run. Not near the end:
            // there, a claimed group that waits for its worker would delay the whole job.
            claimed = g + 2 * nThreads < j.Groups ? Interlocked.Increment(ref j.NextGroup) - 1 : -1;
            GemmProjection* nextP = null;
            var nextRow = 0;
            if (claimed >= 0 && claimed < j.Groups) Locate(projections, claimed, gated, out nextP, out nextRow);

            if (gated)
            {
                RunGroup(ref j, projections, g * Rows, tmp0, Rows, scratch, warm, projections + 1, g * Rows);
                RunGroup(ref j, projections + 1, g * Rows, tmp1, Rows, scratch, true, nextP, nextRow);
                warm = nextP != null;
                ApplyActivation(tmp0, tmp1, projections->Out + g * Rows, projections->M, j.Tokens, Math.Min(Rows, projections->M - g * Rows), j.Act == GemmActivation.GeGlu);
                continue;
            }

            Locate(projections, g, false, out var p, out var r0);
            var rows = Math.Min(Rows, p->M - r0);
            RunGroup(ref j, p, r0, tmp0, Rows, scratch, warm, nextP, nextRow);
            warm = nextP != null;
            CopyGroup(tmp0, p->Out + r0, p->M, p->Bias == null ? null : p->Bias + r0, rows, j.Tokens);
        }
    }

    /// <summary>Map a group index of the job to its projection and its first row. With an activation, a group covers the same rows of projections 0 and 1.</summary>
    private static void Locate(GemmProjection* projections, int g, bool gated, out GemmProjection* p, out int row)
    {
        p = projections;
        if (!gated)
            for (int n; g >= (n = (p->M + Rows - 1) / Rows); p++) g -= n;
        row = g * Rows;
    }

    /// <summary>Copy a finished group into the output matrix. Each output line is written once: managed output arrays are not 64-byte aligned, so neighbouring groups share lines.</summary>
    private static void CopyGroup(float* src, float* dst, long stride, float* bias, int rows, int tokens)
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
                Avx.Store(dst, v0);
                Avx.Store(dst + 8, v1);
            }
            else
            {
                for (var r = 0; r < rows; r++) dst[r] = src[r] + (bias != null ? bias[r] : 0f);
            }
        }
    }

    private static void ApplyActivation(float* gate, float* up, float* dst, long stride, int tokens, int rows, bool gelu)
    {
        float* buf = stackalloc float[Rows];
        for (var t = 0; t < tokens; t++, gate += Rows, up += Rows, dst += stride)
        {
            var o = rows == Rows ? dst : buf;
            CpuTensorOps.ApplyAct8(gate, up, o, gelu);
            CpuTensorOps.ApplyAct8(gate + 8, up + 8, o + 8, gelu);
            if (rows != Rows)
                for (var r = 0; r < rows; r++) dst[r] = buf[r];
        }
    }

    /// <summary>acc[t, 0..15] = X[t] * W[r0..r0+15] for all tokens. Rows past the end of the matrix are computed as zero.</summary>
    private static void RunGroup(ref Job j, GemmProjection* p, int r0, float* acc, long accStride, byte* panel, bool warm, GemmProjection* nextP, int nextRow)
    {
        // The 16 rows of a panel are 16 short streams, which the hardware prefetcher does not follow. Without software prefetch, packing waits for
        // DRAM for most of its time. Between kernel calls, fetch the weights of the next block into L2, a few lines at a time.
        var kernelCalls = (j.Tokens + 3) / 4;
        if (!warm) new WeightPrefetch(p, r0, 0, Math.Min(BlockCols, j.K)).Advance(int.MaxValue);
        var rows = Math.Min(Rows, p->M - r0);
        var w = p->W + r0 * p->RowBytes;
        var isK = IsK(p->Type);
        for (var t = 0; t < j.Tokens; t++)
        {
            Avx.Store(acc + t * accStride, Vector256<float>.Zero);
            Avx.Store(acc + t * accStride + 8, Vector256<float>.Zero);
        }

        for (var c = 0; c < j.K; c += BlockCols)
        {
            var cols = Math.Min(BlockCols, j.K - c);
            Pack(p->Type, w, p->RowBytes, rows, c, cols, panel);
            var q = (isK ? j.QK : j.QB) + c;
            var meta = isK ? j.MetaK + c / 256 * KMetaBytes : j.MetaB + c / 32 * BMetaBytes;
            var metaStride = isK ? j.MetaKStride : j.MetaBStride;
            var next = c + BlockCols < j.K ? new WeightPrefetch(p, r0, c + BlockCols, Math.Min(BlockCols, j.K - c - BlockCols))
                : nextP != null ? new WeightPrefetch(nextP, nextRow, 0, Math.Min(BlockCols, j.K)) : default;
            var linesPerCall = next.Lines / kernelCalls + 1;
            var t = 0;
            for (; t <= j.Tokens - 4; t += 4)
            {
                next.Advance(linesPerCall);
                Kernel<N4>(p->Type, panel, cols, q + t * j.QStride, j.QStride, meta + t * metaStride, metaStride, acc + t * accStride, accStride);
            }
            next.Advance(int.MaxValue);
            switch (j.Tokens - t)
            {
                case 3: Kernel<N3>(p->Type, panel, cols, q + t * j.QStride, j.QStride, meta + t * metaStride, metaStride, acc + t * accStride, accStride); break;
                case 2: Kernel<N2>(p->Type, panel, cols, q + t * j.QStride, j.QStride, meta + t * metaStride, metaStride, acc + t * accStride, accStride); break;
                case 1: Kernel<N1>(p->Type, panel, cols, q + t * j.QStride, j.QStride, meta + t * metaStride, metaStride, acc + t * accStride, accStride); break;
            }
        }
    }

    /// <summary>Incremental L2 prefetch of one weight block: a range of columns of up to 16 rows.</summary>
    private struct WeightPrefetch
    {
        private byte* _row, _line;
        private readonly long _rowBytes, _segmentBytes;
        private int _rowsLeft;
        public readonly int Lines;

        public WeightPrefetch(GemmProjection* p, int row, int col, int cols)
        {
            var blockSize = GgmlTypeInfo.BlockSize(p->Type);
            var typeSize = GgmlTypeInfo.TypeSize(p->Type);
            _rowBytes = p->RowBytes;
            _segmentBytes = cols / blockSize * typeSize;
            _rowsLeft = Math.Min(Rows, p->M - row);
            _row = p->W + row * _rowBytes + col / blockSize * typeSize;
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
    private static void Kernel<TN>(GgmlType type, byte* panel, int cols, sbyte* q, long qStride, byte* meta, long metaStride, float* acc, long accStride) where TN : struct, ITokens
    {
        switch (type)
        {
            case GgmlType.Q4_K: KernelK<TN, Q4KFormat>(panel, cols / 256, q, qStride, meta, metaStride, acc, accStride); break;
            case GgmlType.Q5_K: KernelK<TN, Q5KFormat>(panel, cols / 256, q, qStride, meta, metaStride, acc, accStride); break;
            case GgmlType.Q6_K: KernelQ6K<TN>(panel, cols / 256, q, qStride, meta, metaStride, acc, accStride); break;
            case GgmlType.Q4_0: KernelB<TN, Q40Format>(panel, cols / 32, q, qStride, meta, metaStride, acc, accStride); break;
            case GgmlType.Q5_0: KernelB<TN, Q50Format>(panel, cols / 32, q, qStride, meta, metaStride, acc, accStride); break;
            default: KernelB<TN, Q80Format>(panel, cols / 32, q, qStride, meta, metaStride, acc, accStride); break;
        }
    }

    // =========================================================================
    // Activation quantization
    // =========================================================================

    /// <summary>Q8_K quantization (same values as <see cref="GgmlQuant.QuantizeRowQ8_K"/>) into contiguous int8 columns plus 64 bytes of metadata per 256 columns.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void QuantizeK(float* x, sbyte* q, byte* meta, int k)
    {
        var onesU8 = Vector256.Create((byte)1);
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
            Vector256<short> s0 = default, s1 = default, s2 = default, s3 = default;
            for (var i = 0; i < 4; i++)
            {
                var a = Quantize32(x + i * 64, scale);
                var b = Quantize32(x + i * 64 + 32, scale);
                Avx.Store(q + i * 64, a);
                Avx.Store(q + i * 64 + 32, b);
                var pair = Avx2.HorizontalAdd(Avx2.MultiplyAddAdjacent(onesU8, a), Avx2.MultiplyAddAdjacent(onesU8, b));
                if (i == 0) s0 = pair; else if (i == 1) s1 = pair; else if (i == 2) s2 = pair; else s3 = pair;
            }
            // Low lane: sums of columns 0-15 of each 32-column block. High lane: sums of columns 16-31.
            var sums = Avx2.HorizontalAdd(Avx2.HorizontalAdd(s0, s1), Avx2.HorizontalAdd(s2, s3));
            var first = sums.GetLower();
            var second = sums.GetUpper();
            Sse2.Store((short*)(meta + KSums32), Sse2.Add(first, second));
            Sse2.Store((short*)(meta + KSums16), Sse2.UnpackLow(first, second));
            Sse2.Store((short*)(meta + KSums16) + 8, Sse2.UnpackHigh(first, second));
        }
    }

    /// <summary>Q8_0-style quantization (32-column blocks) into contiguous int8 columns plus {float scale, int32 sum} per block.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void QuantizeB(float* x, sbyte* q, float* meta, int k)
    {
        var abs = Vector256.Create(0x7FFFFFFF).AsSingle();
        var onesU8 = Vector256.Create((byte)1);
        var onesI16 = Vector256.Create((short)1);
        for (var end = x + k; x < end; x += 32, q += 32, meta += 2)
        {
            var m = Avx.Max(
                Avx.Max(Avx.And(Avx.LoadVector256(x), abs), Avx.And(Avx.LoadVector256(x + 8), abs)),
                Avx.Max(Avx.And(Avx.LoadVector256(x + 16), abs), Avx.And(Avx.LoadVector256(x + 24), abs)));
            var amax = -HorizontalMin(Avx.Xor(m, Vector256.Create(-0f)));
            var v = Quantize32(x, Vector256.Create(amax != 0f ? 127f / amax : 0f));
            Avx.Store(q, v);
            meta[0] = amax / 127f;
            var s = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(onesU8, v), onesI16);
            var s128 = Sse2.Add(s.GetLower(), s.GetUpper());
            s128 = Sse2.Add(s128, Sse2.Shuffle(s128, 0b01_00_11_10));
            s128 = Sse2.Add(s128, Sse2.Shuffle(s128, 0b00_00_00_01));
            ((int*)meta)[1] = s128.ToScalar();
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
        switch (type)
        {
            case GgmlType.Q4_K:
                w += col / 256 * sizeof(BlockQ4_K);
                for (var i = 0; i < cols / 256; i++) PackQ4K(w + i * sizeof(BlockQ4_K), rowBytes, rows, panel + i * KPanelBytes);
                break;
            case GgmlType.Q5_K:
                w += col / 256 * sizeof(BlockQ5_K);
                for (var i = 0; i < cols / 256; i++) PackQ5K(w + i * sizeof(BlockQ5_K), rowBytes, rows, panel + i * KPanelBytes);
                break;
            case GgmlType.Q6_K:
                w += col / 256 * sizeof(BlockQ6_K);
                for (var i = 0; i < cols / 256; i++) PackQ6K(w + i * sizeof(BlockQ6_K), rowBytes, rows, panel + i * K6PanelBytes);
                break;
            case GgmlType.Q4_0:
                w += col / 32 * sizeof(BlockQ4_0);
                for (var i = 0; i < cols / 32; i++) PackB(type, w + i * sizeof(BlockQ4_0), rowBytes, rows, panel + i * BPanelBytes);
                break;
            case GgmlType.Q5_0:
                w += col / 32 * sizeof(BlockQ5_0);
                for (var i = 0; i < cols / 32; i++) PackB(type, w + i * sizeof(BlockQ5_0), rowBytes, rows, panel + i * BPanelBytes);
                break;
            default:
                w += col / 32 * sizeof(BlockQ8_0);
                for (var i = 0; i < cols / 32; i++) PackB(type, w + i * sizeof(BlockQ8_0), rowBytes, rows, panel + i * BPanelBytes);
                break;
        }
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

    /// <summary>Load the same 32 bytes of 8 rows (rows past the end give zero) and transpose them.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void LoadTransposed(byte* w, long rowBytes, int rows, Vector256<int>* v)
    {
        for (var r = 0; r < 8; r++)
            v[r] = r < rows ? Avx.LoadVector256((int*)(w + r * rowBytes)) : Vector256<int>.Zero;
        Transpose8x8(v);
    }

    /// <summary>Transpose 16 rows of 16 bytes. Output i holds byte i of each row.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Transpose16x16(Vector128<byte>* v)
    {
        Vector128<byte>* t = stackalloc Vector128<byte>[16];
        for (var pass = 0; pass < 2; pass++)
        {
            for (var i = 0; i < 8; i++) { t[2 * i] = Sse2.UnpackLow(v[i], v[i + 8]); t[2 * i + 1] = Sse2.UnpackHigh(v[i], v[i + 8]); }
            for (var i = 0; i < 8; i++) { v[2 * i] = Sse2.UnpackLow(t[i], t[i + 8]); v[2 * i + 1] = Sse2.UnpackHigh(t[i], t[i + 8]); }
        }
    }

    /// <summary>D, Dmin, 6-bit scales and 6-bit mins of Q4_K and Q5_K (both types have the same 16-byte header).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackKHeader(byte* w, long rowBytes, int rows, byte* dst)
    {
        Vector128<byte>* t = stackalloc Vector128<byte>[Rows];
        var d = (float*)dst;
        for (var r = 0; r < Rows; r++)
        {
            if (r >= rows) { t[r] = Vector128<byte>.Zero; d[r] = 0f; d[r + 16] = 0f; continue; }
            var x = (BlockQ4_K*)(w + r * rowBytes);
            d[r] = GgmlQuant.Fp16ToFp32(x->D);
            d[r + 16] = GgmlQuant.Fp16ToFp32(x->Dmin);
            var u0 = Unsafe.ReadUnaligned<uint>(x->Scales);
            var u1 = Unsafe.ReadUnaligned<uint>(x->Scales + 4);
            var u2 = Unsafe.ReadUnaligned<uint>(x->Scales + 8);
            var scales = (u0 & 0x3F3F3F3Fu) | (ulong)((u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2)) << 32;
            var mins = (u1 & 0x3F3F3F3Fu) | (ulong)(((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2)) << 32;
            t[r] = Vector128.Create(scales, mins).AsByte();
        }
        Transpose16x16(t);
        for (var i = 0; i < 8; i++)
            StoreInt16Pairs(t[i], t[i], (short*)(dst + KScales + i * 64));
        for (var i = 0; i < 4; i++)
            StoreInt16Pairs(t[8 + 2 * i], t[9 + 2 * i], (short*)(dst + KMins + i * 64));
    }

    /// <summary>Store 16 int16 pairs (a[r], b[r]) from unsigned or small positive bytes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreInt16Pairs(Vector128<byte> a, Vector128<byte> b, short* dst)
    {
        Avx.Store(dst, Avx2.ConvertToVector256Int16(Sse2.UnpackLow(a, b)));
        Avx.Store(dst + 16, Avx2.ConvertToVector256Int16(Sse2.UnpackHigh(a, b)));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ4K(byte* w, long rowBytes, int rows, byte* dst)
    {
        PackKHeader(w, rowBytes, rows, dst);
        var mask = Vector256.Create((byte)0x0F);
        Vector256<int>* v = stackalloc Vector256<int>[8];
        for (var half = 0; half < 2; half++)
        {
            var wh = w + half * 8 * rowBytes + 16;
            for (var c = 0; c < 4; c++)
            {
                LoadTransposed(wh + c * 32, rowBytes, rows - half * 8, v);
                var o = dst + KWeights + c * 1024 + half * 32;
                for (var s = 0; s < 8; s++)
                {
                    Avx.Store(o + s * 64, Avx2.And(v[s].AsByte(), mask));
                    Avx.Store(o + s * 64 + 512, Avx2.And(Avx2.ShiftRightLogical(v[s].AsUInt16(), 4).AsByte(), mask));
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ5K(byte* w, long rowBytes, int rows, byte* dst)
    {
        PackKHeader(w, rowBytes, rows, dst);
        var mask = Vector256.Create((byte)0x0F);
        var bit4 = Vector256.Create((byte)0x10);
        Vector256<int>* v = stackalloc Vector256<int>[8];
        Vector256<int>* h = stackalloc Vector256<int>[8];
        for (var half = 0; half < 2; half++)
        {
            var wh = w + half * 8 * rowBytes + 16;
            LoadTransposed(wh, rowBytes, rows - half * 8, h);
            for (var c = 0; c < 4; c++)
            {
                LoadTransposed(wh + 32 + c * 32, rowBytes, rows - half * 8, v);
                var shift = Vector128.CreateScalar((ulong)(2 * c)).AsUInt16();
                var o = dst + KWeights + c * 1024 + half * 32;
                for (var s = 0; s < 8; s++)
                {
                    // Bits 2c and 2c + 1 of the high byte belong to the low and the high nibble.
                    var hb = Avx2.ShiftRightLogical(h[s].AsUInt16(), shift).AsByte();
                    var loBit = Avx2.And(Avx2.ShiftLeftLogical(hb.AsUInt16(), 4).AsByte(), bit4);
                    var hiBit = Avx2.And(Avx2.ShiftLeftLogical(hb.AsUInt16(), 3).AsByte(), bit4);
                    Avx.Store(o + s * 64, Avx2.Or(Avx2.And(v[s].AsByte(), mask), loBit));
                    Avx.Store(o + s * 64 + 512, Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(v[s].AsUInt16(), 4).AsByte(), mask), hiBit));
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ6K(byte* w, long rowBytes, int rows, byte* dst)
    {
        Vector128<byte>* t = stackalloc Vector128<byte>[Rows];
        for (var r = 0; r < Rows; r++)
        {
            if (r >= rows) { t[r] = Vector128<byte>.Zero; ((float*)dst)[r] = 0f; continue; }
            var x = (BlockQ6_K*)(w + r * rowBytes);
            ((float*)dst)[r] = GgmlQuant.Fp16ToFp32(x->D);
            t[r] = Sse2.LoadVector128((byte*)x->Scales);
        }
        Transpose16x16(t);
        for (var i = 0; i < 16; i++)
        {
            var o = (short*)(dst + K6Scales + i * 64);
            Avx.Store(o, Avx2.ConvertToVector256Int16(Sse2.UnpackLow(t[i], t[i]).AsSByte()));
            Avx.Store(o + 16, Avx2.ConvertToVector256Int16(Sse2.UnpackHigh(t[i], t[i]).AsSByte()));
        }
        for (var i = 0; i < 8; i++)
        {
            var o = (short*)(dst + K6Pairs + i * 64);
            Avx.Store(o, Avx2.ConvertToVector256Int16(Sse2.UnpackLow(t[2 * i], t[2 * i + 1]).AsSByte()));
            Avx.Store(o + 16, Avx2.ConvertToVector256Int16(Sse2.UnpackHigh(t[2 * i], t[2 * i + 1]).AsSByte()));
        }

        var mask0F = Vector256.Create((byte)0x0F);
        var mask30 = Vector256.Create((byte)0x30);
        Vector256<int>* lo0 = stackalloc Vector256<int>[8];
        Vector256<int>* lo1 = stackalloc Vector256<int>[8];
        Vector256<int>* hi = stackalloc Vector256<int>[8];
        for (var half = 0; half < 2; half++)
        {
            var wh = w + half * 8 * rowBytes;
            for (var n = 0; n < 2; n++)
            {
                LoadTransposed(wh + n * 64, rowBytes, rows - half * 8, lo0);
                LoadTransposed(wh + n * 64 + 32, rowBytes, rows - half * 8, lo1);
                LoadTransposed(wh + 128 + n * 32, rowBytes, rows - half * 8, hi);
                var o = dst + K6Weights + n * 2048 + half * 32;
                for (var s = 0; s < 8; s++)
                {
                    var h = hi[s].AsUInt16();
                    var a = lo0[s].AsByte();
                    var b = lo1[s].AsByte();
                    Avx.Store(o + s * 64, Avx2.Or(Avx2.And(a, mask0F), Avx2.And(Avx2.ShiftLeftLogical(h, 4).AsByte(), mask30)));
                    Avx.Store(o + s * 64 + 512, Avx2.Or(Avx2.And(b, mask0F), Avx2.And(Avx2.ShiftLeftLogical(h, 2).AsByte(), mask30)));
                    Avx.Store(o + s * 64 + 1024, Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(a.AsUInt16(), 4).AsByte(), mask0F), Avx2.And(h.AsByte(), mask30)));
                    Avx.Store(o + s * 64 + 1536, Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(b.AsUInt16(), 4).AsByte(), mask0F), Avx2.And(Avx2.ShiftRightLogical(h, 2).AsByte(), mask30)));
                }
            }
        }
    }

    /// <summary>One 32-column block of Q4_0 (u4), Q5_0 (u5) or Q8_0 (offset-binary u8) for 16 rows.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackB(GgmlType type, byte* w, long rowBytes, int rows, byte* dst)
    {
        var mask0F = Vector256.Create((byte)0x0F);
        var bitSelect = Vector256.Create(0x8040201008040201UL).AsByte();
        var bitSpread = Vector256.Create(0x0000000000000000UL, 0x0101010101010101UL, 0x0202020202020202UL, 0x0303030303030303UL).AsByte();
        Vector256<int>* v = stackalloc Vector256<int>[8];
        for (var half = 0; half < 2; half++)
        {
            for (var i = 0; i < 8; i++)
            {
                var r = half * 8 + i;
                if (r >= rows) { v[i] = Vector256<int>.Zero; ((float*)dst)[r] = 0f; continue; }
                var x = w + r * rowBytes;
                ((float*)dst)[r] = GgmlQuant.Fp16ToFp32(*(ushort*)x);
                if (type == GgmlType.Q8_0)
                {
                    v[i] = Avx2.Xor(Avx.LoadVector256(x + 2), Vector256.Create((byte)0x80)).AsInt32();
                    continue;
                }
                var n = Sse2.LoadVector128(x + (type == GgmlType.Q5_0 ? 6 : 2));
                var u = Avx2.And(Vector256.Create(n, Sse2.ShiftRightLogical(n.AsUInt16(), 4).AsByte()), mask0F);
                if (type == GgmlType.Q5_0)
                {
                    var bits = Avx2.And(Avx2.Shuffle(Vector256.Create(*(uint*)(x + 2)).AsByte(), bitSpread), bitSelect);
                    u = Avx2.Or(u, Avx2.And(Avx2.CompareEqual(bits, bitSelect), Vector256.Create((byte)0x10)));
                }
                v[i] = u.AsInt32();
            }
            Transpose8x8(v);
            for (var s = 0; s < 8; s++) Avx.Store((int*)(dst + BWeights + s * 64 + half * 32), v[s]);
        }
    }

    // =========================================================================
    // Micro-kernels: 16 rows x 1..4 tokens
    // =========================================================================

    /// <summary>Token count of a kernel instantiation. The JIT folds it, so the code for absent tokens disappears.</summary>
    private interface ITokens { static abstract int N { get; } }
    private readonly struct N1 : ITokens { public static int N => 1; }
    private readonly struct N2 : ITokens { public static int N => 2; }
    private readonly struct N3 : ITokens { public static int N => 3; }
    private readonly struct N4 : ITokens { public static int N => 4; }

    /// <summary>Accumulation limits of a 32-column unit: Splits = number of int16 sums per unit before they widen to int32.</summary>
    private interface IFormat { static abstract int Splits { get; } static abstract int OffsetShift { get; } static abstract bool TwoPlanes { get; } }
    private readonly struct Q4KFormat : IFormat { public static int Splits => 1; public static int OffsetShift => 0; public static bool TwoPlanes => false; }
    private readonly struct Q5KFormat : IFormat { public static int Splits => 2; public static int OffsetShift => 0; public static bool TwoPlanes => false; }
    private readonly struct Q40Format : IFormat { public static int Splits => 1; public static int OffsetShift => 3; public static bool TwoPlanes => false; }
    private readonly struct Q50Format : IFormat { public static int Splits => 2; public static int OffsetShift => 4; public static bool TwoPlanes => false; }
    private readonly struct Q80Format : IFormat { public static int Splits => 1; public static int OffsetShift => 7; public static bool TwoPlanes => true; }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<sbyte> Columns4(sbyte* q) => Avx2.BroadcastScalarToVector256((int*)q).AsSByte();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddInt32(int* p, Vector256<int> v) => Avx.Store(p, Avx2.Add(Avx.LoadVector256(p), v));

    /// <summary>Q4_K / Q5_K: u4 products can be summed 8 times in int16 (15 * 127 * 2 * 8 = 30480), u5 products 4 times.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KernelK<TN, TF>(byte* w, int superBlocks, sbyte* q, long qStride, byte* meta, long metaStride, float* acc, long accStride)
        where TN : struct, ITokens where TF : struct, IFormat
    {
        byte* raw = stackalloc byte[8 * 32 + 32];
        var sum = (int*)(((nint)raw + 31) & ~31);
        for (var sb = 0; sb < superBlocks; sb++, w += KPanelBytes, meta += KMetaBytes)
        {
            var wp = w + KWeights;
            for (var i = 0; i < 2 * TN.N; i++) Avx.Store(sum + i * 8, Vector256<int>.Zero);
            for (var sub = 0; sub < 8; sub++)
            {
                var sc = (short*)(w + KScales + sub * 64);
                for (var split = 0; split < TF.Splits; split++)
                {
                    var a00 = Vector256<short>.Zero; var a01 = a00; var a10 = a00; var a11 = a00; var a20 = a00; var a21 = a00; var a30 = a00; var a31 = a00;
                    for (var s = 8 / TF.Splits; s > 0; s--)
                    {
                        var w0 = Avx.LoadVector256(wp);
                        var w1 = Avx.LoadVector256(wp + 32);
                        wp += 64;
                        var b = Columns4(q);
                        a00 = Avx2.Add(a00, Avx2.MultiplyAddAdjacent(w0, b));
                        a01 = Avx2.Add(a01, Avx2.MultiplyAddAdjacent(w1, b));
                        if (TN.N > 1)
                        {
                            b = Columns4(q + qStride);
                            a10 = Avx2.Add(a10, Avx2.MultiplyAddAdjacent(w0, b));
                            a11 = Avx2.Add(a11, Avx2.MultiplyAddAdjacent(w1, b));
                        }
                        if (TN.N > 2)
                        {
                            b = Columns4(q + 2 * qStride);
                            a20 = Avx2.Add(a20, Avx2.MultiplyAddAdjacent(w0, b));
                            a21 = Avx2.Add(a21, Avx2.MultiplyAddAdjacent(w1, b));
                        }
                        if (TN.N > 3)
                        {
                            b = Columns4(q + 3 * qStride);
                            a30 = Avx2.Add(a30, Avx2.MultiplyAddAdjacent(w0, b));
                            a31 = Avx2.Add(a31, Avx2.MultiplyAddAdjacent(w1, b));
                        }
                        q += 4;
                    }
                    var s0 = Avx.LoadVector256(sc);
                    var s1 = Avx.LoadVector256(sc + 16);
                    AddInt32(sum, Avx2.MultiplyAddAdjacent(a00, s0));
                    AddInt32(sum + 8, Avx2.MultiplyAddAdjacent(a01, s1));
                    if (TN.N > 1) { AddInt32(sum + 16, Avx2.MultiplyAddAdjacent(a10, s0)); AddInt32(sum + 24, Avx2.MultiplyAddAdjacent(a11, s1)); }
                    if (TN.N > 2) { AddInt32(sum + 32, Avx2.MultiplyAddAdjacent(a20, s0)); AddInt32(sum + 40, Avx2.MultiplyAddAdjacent(a21, s1)); }
                    if (TN.N > 3) { AddInt32(sum + 48, Avx2.MultiplyAddAdjacent(a30, s0)); AddInt32(sum + 56, Avx2.MultiplyAddAdjacent(a31, s1)); }
                }
            }

            for (var t = 0; t < TN.N; t++)
            {
                var mt = meta + t * metaStride;
                var d = Avx.BroadcastScalarToVector256((float*)mt);
                var b01 = Avx2.BroadcastScalarToVector256((int*)(mt + KSums32)).AsInt16();
                var b23 = Avx2.BroadcastScalarToVector256((int*)(mt + KSums32) + 1).AsInt16();
                var b45 = Avx2.BroadcastScalarToVector256((int*)(mt + KSums32) + 2).AsInt16();
                var b67 = Avx2.BroadcastScalarToVector256((int*)(mt + KSums32) + 3).AsInt16();
                for (var v = 0; v < 2; v++)
                {
                    var mp = (short*)(w + KMins + v * 32);
                    var mins = Avx2.Add(
                        Avx2.Add(Avx2.MultiplyAddAdjacent(b01, Avx.LoadVector256(mp)), Avx2.MultiplyAddAdjacent(b23, Avx.LoadVector256(mp + 32))),
                        Avx2.Add(Avx2.MultiplyAddAdjacent(b45, Avx.LoadVector256(mp + 64)), Avx2.MultiplyAddAdjacent(b67, Avx.LoadVector256(mp + 96))));
                    var a = acc + t * accStride + v * 8;
                    var f = Fma.MultiplyAddNegated(Avx.Multiply(d, Avx.LoadVector256((float*)w + 16 + v * 8)), Avx.ConvertToVector256Single(mins), Avx.LoadVector256(a));
                    Avx.Store(a, Fma.MultiplyAdd(Avx.Multiply(d, Avx.LoadVector256((float*)w + v * 8)), Avx.ConvertToVector256Single(Avx.LoadVector256(sum + t * 16 + v * 8)), f));
                }
            }
        }
    }

    /// <summary>Q6_K: u6 products can be summed only twice in int16 (63 * 127 * 2 * 2 = 32004), so each 8-row half keeps its int32 sums in registers.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KernelQ6K<TN>(byte* w, int superBlocks, sbyte* q, long qStride, byte* meta, long metaStride, float* acc, long accStride)
        where TN : struct, ITokens
    {
        for (var sb = 0; sb < superBlocks; sb++, w += K6PanelBytes, meta += KMetaBytes, q += 256)
        {
            for (var half = 0; half < 2; half++)
            {
                var wp = w + K6Weights + half * 32;
                var sc = (short*)(w + K6Scales + half * 32);
                var qp = q;
                var s0 = Vector256<int>.Zero; var s1 = s0; var s2 = s0; var s3 = s0;
                for (var i = 0; i < 32; i++)
                {
                    var w0 = Avx.LoadVector256(wp);
                    var w1 = Avx.LoadVector256(wp + 64);
                    wp += 128;
                    var scale = Avx.LoadVector256(sc + (i >> 1) * 32);
                    s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.Add(Avx2.MultiplyAddAdjacent(w0, Columns4(qp)), Avx2.MultiplyAddAdjacent(w1, Columns4(qp + 4))), scale));
                    if (TN.N > 1) s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.Add(Avx2.MultiplyAddAdjacent(w0, Columns4(qp + qStride)), Avx2.MultiplyAddAdjacent(w1, Columns4(qp + qStride + 4))), scale));
                    if (TN.N > 2) s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.Add(Avx2.MultiplyAddAdjacent(w0, Columns4(qp + 2 * qStride)), Avx2.MultiplyAddAdjacent(w1, Columns4(qp + 2 * qStride + 4))), scale));
                    if (TN.N > 3) s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.Add(Avx2.MultiplyAddAdjacent(w0, Columns4(qp + 3 * qStride)), Avx2.MultiplyAddAdjacent(w1, Columns4(qp + 3 * qStride + 4))), scale));
                    qp += 8;
                }
                FinishQ6K(w, half, s0, meta, acc);
                if (TN.N > 1) FinishQ6K(w, half, s1, meta + metaStride, acc + accStride);
                if (TN.N > 2) FinishQ6K(w, half, s2, meta + 2 * metaStride, acc + 2 * accStride);
                if (TN.N > 3) FinishQ6K(w, half, s3, meta + 3 * metaStride, acc + 3 * accStride);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FinishQ6K(byte* w, int half, Vector256<int> sum, byte* meta, float* acc)
    {
        var pairs = (short*)(w + K6Pairs + half * 32);
        var sums = (int*)(meta + KSums16);
        var bias = Avx2.MultiplyAddAdjacent(Avx2.BroadcastScalarToVector256(sums).AsInt16(), Avx.LoadVector256(pairs));
        for (var i = 1; i < 8; i++)
            bias = Avx2.Add(bias, Avx2.MultiplyAddAdjacent(Avx2.BroadcastScalarToVector256(sums + i).AsInt16(), Avx.LoadVector256(pairs + i * 32)));
        // The weights are offset by 32, so the exact integer sum is (sum - 32 * bias).
        var exact = Avx2.Subtract(sum, Avx2.ShiftLeftLogical(bias, 5));
        var a = acc + half * 8;
        var d = Avx.Multiply(Avx.BroadcastScalarToVector256((float*)meta), Avx.LoadVector256((float*)w + half * 8));
        Avx.Store(a, Fma.MultiplyAdd(d, Avx.ConvertToVector256Single(exact), Avx.LoadVector256(a)));
    }

    /// <summary>Q4_0 / Q5_0 / Q8_0: each 32-column block has a float scale. Q8_0 runs as two u4 planes, because u8 products saturate int16.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KernelB<TN, TF>(byte* w, int blocks, sbyte* q, long qStride, byte* meta, long metaStride, float* acc, long accStride)
        where TN : struct, ITokens where TF : struct, IFormat
    {
        byte* raw = stackalloc byte[8 * 32 + 32];
        var sum = (int*)(((nint)raw + 31) & ~31);
        for (var bl = 0; bl < blocks; bl++, w += BPanelBytes, meta += BMetaBytes)
        {
            var parts = TF.TwoPlanes ? 2 : TF.Splits;
            for (var part = 0; part < parts; part++)
            {
                var a00 = Vector256<short>.Zero; var a01 = a00; var a10 = a00; var a11 = a00; var a20 = a00; var a21 = a00; var a30 = a00; var a31 = a00;
                var wp = w + BWeights + (TF.TwoPlanes ? 0 : part * 512 / TF.Splits);
                var qp = q + (TF.TwoPlanes ? 0 : part * 32 / TF.Splits);
                for (var s = 8 / TF.Splits; s > 0; s--)
                {
                    var w0 = Avx.LoadVector256(wp);
                    var w1 = Avx.LoadVector256(wp + 32);
                    if (TF.TwoPlanes)
                    {
                        if (part == 1)
                        {
                            w0 = Avx2.ShiftRightLogical(w0.AsUInt16(), 4).AsByte();
                            w1 = Avx2.ShiftRightLogical(w1.AsUInt16(), 4).AsByte();
                        }
                        w0 = Avx2.And(w0, Vector256.Create((byte)0x0F));
                        w1 = Avx2.And(w1, Vector256.Create((byte)0x0F));
                    }
                    wp += 64;
                    var b = Columns4(qp);
                    a00 = Avx2.Add(a00, Avx2.MultiplyAddAdjacent(w0, b));
                    a01 = Avx2.Add(a01, Avx2.MultiplyAddAdjacent(w1, b));
                    if (TN.N > 1)
                    {
                        b = Columns4(qp + qStride);
                        a10 = Avx2.Add(a10, Avx2.MultiplyAddAdjacent(w0, b));
                        a11 = Avx2.Add(a11, Avx2.MultiplyAddAdjacent(w1, b));
                    }
                    if (TN.N > 2)
                    {
                        b = Columns4(qp + 2 * qStride);
                        a20 = Avx2.Add(a20, Avx2.MultiplyAddAdjacent(w0, b));
                        a21 = Avx2.Add(a21, Avx2.MultiplyAddAdjacent(w1, b));
                    }
                    if (TN.N > 3)
                    {
                        b = Columns4(qp + 3 * qStride);
                        a30 = Avx2.Add(a30, Avx2.MultiplyAddAdjacent(w0, b));
                        a31 = Avx2.Add(a31, Avx2.MultiplyAddAdjacent(w1, b));
                    }
                    qp += 4;
                }

                var unit = Vector256.Create((short)(TF.TwoPlanes && part == 1 ? 16 : 1));
                if (part < parts - 1)
                {
                    Avx.Store(sum, Avx2.MultiplyAddAdjacent(a00, unit));
                    Avx.Store(sum + 8, Avx2.MultiplyAddAdjacent(a01, unit));
                    if (TN.N > 1) { Avx.Store(sum + 16, Avx2.MultiplyAddAdjacent(a10, unit)); Avx.Store(sum + 24, Avx2.MultiplyAddAdjacent(a11, unit)); }
                    if (TN.N > 2) { Avx.Store(sum + 32, Avx2.MultiplyAddAdjacent(a20, unit)); Avx.Store(sum + 40, Avx2.MultiplyAddAdjacent(a21, unit)); }
                    if (TN.N > 3) { Avx.Store(sum + 48, Avx2.MultiplyAddAdjacent(a30, unit)); Avx.Store(sum + 56, Avx2.MultiplyAddAdjacent(a31, unit)); }
                }
                else
                {
                    FinishB<TF>(w, a00, a01, unit, sum, meta, acc, parts > 1);
                    if (TN.N > 1) FinishB<TF>(w, a10, a11, unit, sum + 16, meta + metaStride, acc + accStride, parts > 1);
                    if (TN.N > 2) FinishB<TF>(w, a20, a21, unit, sum + 32, meta + 2 * metaStride, acc + 2 * accStride, parts > 1);
                    if (TN.N > 3) FinishB<TF>(w, a30, a31, unit, sum + 48, meta + 3 * metaStride, acc + 3 * accStride, parts > 1);
                }
            }
            q += 32;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FinishB<TF>(byte* w, Vector256<short> a0, Vector256<short> a1, Vector256<short> unit, int* sum, byte* meta, float* acc, bool addSum) where TF : struct, IFormat
    {
        // The weights are offset by 2^OffsetShift, so the exact integer sum is (sum - offset * sum(q)).
        var offset = Avx2.ShiftLeftLogical(Avx2.BroadcastScalarToVector256((int*)meta + 1), (byte)TF.OffsetShift);
        var i0 = Avx2.Subtract(Avx2.MultiplyAddAdjacent(a0, unit), offset);
        var i1 = Avx2.Subtract(Avx2.MultiplyAddAdjacent(a1, unit), offset);
        if (addSum)
        {
            i0 = Avx2.Add(i0, Avx.LoadVector256(sum));
            i1 = Avx2.Add(i1, Avx.LoadVector256(sum + 8));
        }
        var d = Avx.BroadcastScalarToVector256((float*)meta);
        Avx.Store(acc, Fma.MultiplyAdd(Avx.Multiply(d, Avx.LoadVector256((float*)w)), Avx.ConvertToVector256Single(i0), Avx.LoadVector256(acc)));
        Avx.Store(acc + 8, Fma.MultiplyAdd(Avx.Multiply(d, Avx.LoadVector256((float*)w + 8)), Avx.ConvertToVector256Single(i1), Avx.LoadVector256(acc + 8)));
    }
}
