// Purpose: multi-threaded AVX2/FMA CPU tensor operations for all six supported LLM architectures.
// Responsibilities: implement parallel quantized MatVec/MatMul, fused QKV and FFN Gate+Up+Act projections, RMSNorm, L2Norm, RoPE, SwiGLU/GeGLU, GQA/SWA Attention, LFM2 ShortConv, and Qwen3.5 Gated DeltaNet.
// Design intent: zero-allocation spin-barrier threading (PAR-01/PAR-04/PAR-05), aligned scratch reuse (MEM-05), and unswitched quantized inner loops (JIT-11).
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Gguf;
using Tedd.LLM.Model;

namespace Tedd.LLM.Kernels;

/// <summary>RoPE pairing convention.</summary>
public enum RopeMode
{
    /// <summary>Adjacent pairs (2i, 2i+1), used by Llama / SmolLM2.</summary>
    Normal = 0,
    /// <summary>Split halves (i, i + rotDim/2), used by Qwen2/3/3.5, LFM2, and Gemma 4.</summary>
    NeoX = 1,
}

/// <summary>High-performance AVX2/FMA CPU tensor kernels used by the pure-C# inference engine.</summary>
public static unsafe partial class CpuTensorOps
{
    /// <summary>When true, bypass Q8 activation quantization and use exact F32 dequantized dot products for numerical verification.</summary>
    public static bool UseExactFloat32Dot;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool NeedsQ8K(GgmlType type, int k) =>
        !UseExactFloat32Dot && type is GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K && (k % 256 == 0);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool NeedsQ80(GgmlType type, int k) =>
        !UseExactFloat32Dot && type is GgmlType.Q8_0 or GgmlType.Q5_0 or GgmlType.Q4_0 && (k % 32 == 0);

    // Prefetch lead (bytes): ~2 KB covers DRAM latency at 10-17 GB/s per core; 1 KB is late at 16 threads, 8 KB evicts L1 lines before use.
    private const int PrefetchLeadBytes = 2048;

    /// <summary>Byte distance from a row group to the same position in a later group (MEM-14). The 2-4 parallel row streams defeat the hardware prefetcher, so cold weights otherwise stall on DRAM. Returns 0 (own line, harmless) when that group is outside [r, rEnd).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long PrefetchOffset(long rowBytes, int groupRows, int r, int rEnd)
    {
        var group = rowBytes * groupRows;
        var ahead = (int)((PrefetchLeadBytes + group - 1) / group);
        return r + (ahead + 1) * groupRows <= rEnd ? ahead * group : 0;
    }

    // =========================================================================
    // Unswitched per-type row-range kernels (JIT-11: hoist type switch out of row loop)
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeMatVecRows(
        GgmlType type, byte* wPtr, long rowBytes, float* x, BlockQ8_1* q81, BlockQ8_K* q8k,
        float* output, float* bias, int k, int r0, int r1, int prefetchEnd)
    {
        if (InterleavedMatVec.IsTagged(type))
        {
            InterleavedMatVec.MatVecRows(type, wPtr, rowBytes, q81, q8k, output, bias, k, r0, r1, prefetchEnd);
            return;
        }
        if (bias == null)
        {
            switch (type)
            {
                case GgmlType.Q4_K when q8k != null:
                {
                    var r = r0;
                    for (; r <= r1 - 4; r += 4)
                        GgmlQuant.MatVec4RowsQ4_K_Q8_K(wPtr + r * rowBytes, rowBytes, q8k, k, output + r, PrefetchOffset(rowBytes, 4, r, prefetchEnd));
                    for (; r <= r1 - 2; r += 2)
                        GgmlQuant.MatVec2RowsQ4_K_Q8_K(wPtr + r * rowBytes, rowBytes, q8k, k, output + r, PrefetchOffset(rowBytes, 2, r, prefetchEnd));
                    for (; r < r1; r++)
                        output[r] = GgmlQuant.VecDotQ4_K_Q8_K((BlockQ4_K*)(wPtr + r * rowBytes), q8k, k);
                    return;
                }
                case GgmlType.Q6_K when q8k != null:
                {
                    var r = r0;
                    for (; r <= r1 - 2; r += 2)
                        GgmlQuant.MatVec2RowsQ6_K_Q8_K(wPtr + r * rowBytes, rowBytes, q8k, k, output + r, PrefetchOffset(rowBytes, 2, r, prefetchEnd));
                    for (; r < r1; r++)
                        output[r] = GgmlQuant.VecDotQ6_K_Q8_K((BlockQ6_K*)(wPtr + r * rowBytes), q8k, k);
                    return;
                }
                case GgmlType.Q5_K when q8k != null:
                    for (var r = r0; r < r1; r++)
                        output[r] = GgmlQuant.VecDotQ5_K_Q8_K((BlockQ5_K*)(wPtr + r * rowBytes), q8k, k);
                    return;
                case GgmlType.Q8_0 when q81 != null:
                {
                    var r = r0;
                    for (; r <= r1 - 4; r += 4)
                        GgmlQuant.MatVec4RowsQ8_0_Q8_1(wPtr + r * rowBytes, rowBytes, q81, k, output + r, PrefetchOffset(rowBytes, 4, r, prefetchEnd));
                    for (; r < r1; r++)
                        output[r] = GgmlQuant.VecDotQ8_0_Q8_1((BlockQ8_0*)(wPtr + r * rowBytes), q81, k);
                    return;
                }
                case GgmlType.Q5_0 when q81 != null:
                {
                    var r = r0;
                    for (; r <= r1 - 4; r += 4)
                        GgmlQuant.MatVec4RowsQ5_0_Q8_1(wPtr + r * rowBytes, rowBytes, q81, k, output + r, PrefetchOffset(rowBytes, 4, r, prefetchEnd));
                    for (; r < r1; r++)
                        output[r] = GgmlQuant.VecDotQ5_0_Q8_1((BlockQ5_0*)(wPtr + r * rowBytes), q81, k);
                    return;
                }
                case GgmlType.Q4_0 when q81 != null:
                {
                    var r = r0;
                    for (; r <= r1 - 4; r += 4)
                        GgmlQuant.MatVec4RowsQ4_0_Q8_1(wPtr + r * rowBytes, rowBytes, q81, k, output + r, PrefetchOffset(rowBytes, 4, r, prefetchEnd));
                    for (; r < r1; r++)
                        output[r] = GgmlQuant.VecDotQ4_0_Q8_1((BlockQ4_0*)(wPtr + r * rowBytes), q81, k);
                    return;
                }
                case GgmlType.F32:
                    for (var r = r0; r < r1; r++)
                        output[r] = GgmlQuant.VecDotF32((float*)(wPtr + r * rowBytes), x, k);
                    return;
                case GgmlType.BF16:
                    for (var r = r0; r < r1; r++)
                        output[r] = GgmlQuant.VecDotBF16((ushort*)(wPtr + r * rowBytes), x, k);
                    return;
                case GgmlType.F16:
                    for (var r = r0; r < r1; r++)
                        output[r] = GgmlQuant.VecDotF16((ushort*)(wPtr + r * rowBytes), x, k);
                    return;
                default:
                    for (var r = r0; r < r1; r++)
                        output[r] = GgmlQuant.VecDot(type, wPtr + r * rowBytes, x, null, q8k, k);
                    return;
            }
        }

        // With bias: compute dot products via fast path then add bias.
        ComputeMatVecRows(type, wPtr, rowBytes, x, q81, q8k, output, null, k, r0, r1, prefetchEnd);
        for (var r = r0; r < r1; r++) output[r] += bias[r];
    }

    // Rows that all tokens of a small batch process before the next rows. The gate and up rows of one group (up to 17 KB) stay in L1. A multiple of 4 keeps
    // the row groups of the micro-kernels, and thus the bits, of an ungrouped range.
    private const int SmallBatchRowGroup = 8;

    /// <summary>
    /// Rows [r0, r1) for a batch below <see cref="PackedGemm.MinTokens"/> tokens. Each row group is read from memory for the first token and from L1 for the others.
    /// Every token uses the same kernels as single-token decode, so a batch gives the same bits as one call per token.
    /// </summary>
    private static void ComputeSmallBatchRows(
        GgmlType type, byte* wPtr, long rowBytes, float* xBatch, BlockQ8_1* q81, BlockQ8_K* q8k,
        float* outputBatch, float* bias, int k, int m, int tokenCount, int r0, int r1)
    {
        var group = tokenCount == 1 ? r1 - r0 : SmallBatchRowGroup;
        for (var r = r0; r < r1; r += group)
        {
            for (var t = 0; t < tokenCount; t++)
            {
                ComputeMatVecRows(
                    type, wPtr, rowBytes, xBatch + (long)t * k, q81 == null ? null : q81 + (long)t * (k / 32), q8k == null ? null : q8k + (long)t * (k / 256),
                    outputBatch + (long)t * m, bias, k, r, Math.Min(r1, r + group), prefetchEnd: t == 0 ? r1 : 0);
            }
        }
    }

    /// <summary>Transpose 4 rows x 8 tokens from row-major buf[4][8] and store 4 contiguous floats per token into outBase[t*m + r..r+3] (+ optional bias).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store4x8Transposed(float* buf, float* outBase, int m, int r, float* bias)
    {
        var r0Lo = Sse.LoadVector128(buf);
        var r1Lo = Sse.LoadVector128(buf + 8);
        var r2Lo = Sse.LoadVector128(buf + 16);
        var r3Lo = Sse.LoadVector128(buf + 24);
        var t0 = Sse.UnpackLow(r0Lo, r1Lo);
        var t1 = Sse.UnpackHigh(r0Lo, r1Lo);
        var t2 = Sse.UnpackLow(r2Lo, r3Lo);
        var t3 = Sse.UnpackHigh(r2Lo, r3Lo);
        var c0 = Sse.MoveLowToHigh(t0, t2);
        var c1 = Sse.MoveHighToLow(t2, t0);
        var c2 = Sse.MoveLowToHigh(t1, t3);
        var c3 = Sse.MoveHighToLow(t3, t1);

        var r0Hi = Sse.LoadVector128(buf + 4);
        var r1Hi = Sse.LoadVector128(buf + 12);
        var r2Hi = Sse.LoadVector128(buf + 20);
        var r3Hi = Sse.LoadVector128(buf + 28);
        var u0 = Sse.UnpackLow(r0Hi, r1Hi);
        var u1 = Sse.UnpackHigh(r0Hi, r1Hi);
        var u2 = Sse.UnpackLow(r2Hi, r3Hi);
        var u3 = Sse.UnpackHigh(r2Hi, r3Hi);
        var c4 = Sse.MoveLowToHigh(u0, u2);
        var c5 = Sse.MoveHighToLow(u2, u0);
        var c6 = Sse.MoveLowToHigh(u1, u3);
        var c7 = Sse.MoveHighToLow(u3, u1);

        if (bias != null)
        {
            var b = Sse.LoadVector128(bias + r);
            c0 = Sse.Add(c0, b); c1 = Sse.Add(c1, b); c2 = Sse.Add(c2, b); c3 = Sse.Add(c3, b);
            c4 = Sse.Add(c4, b); c5 = Sse.Add(c5, b); c6 = Sse.Add(c6, b); c7 = Sse.Add(c7, b);
        }

        var o = outBase + r;
        Sse.Store(o, c0);
        Sse.Store(o + m, c1);
        Sse.Store(o + 2L * m, c2);
        Sse.Store(o + 3L * m, c3);
        Sse.Store(o + 4L * m, c4);
        Sse.Store(o + 5L * m, c5);
        Sse.Store(o + 6L * m, c6);
        Sse.Store(o + 7L * m, c7);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ApplyAct8(float* gTmp, float* uTmp, float* dst8, bool isGelu)
    {
        if (!isGelu && Avx2.IsSupported && Fma.IsSupported)
        {
            var g = Avx.LoadVector256(gTmp);
            var u = Avx.LoadVector256(uTmp);
            var negG = Avx.Xor(g, Vector256.Create(-0.0f));
            var sig = Avx.Divide(g, Avx.Add(Vector256.Create(1f), GgmlQuant.FastExp256(negG)));
            Avx.Store(dst8, Avx.Multiply(sig, u));
            return;
        }
        for (var j = 0; j < 8; j++) dst8[j] = ApplyAct(gTmp[j], uTmp[j], isGelu);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool SupportsPackedPanel(GgmlType type) =>
        Avx2.IsSupported && Fma.IsSupported && type is GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K or GgmlType.Q5_0 or GgmlType.Q8_0 or GgmlType.Q4_0;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeMatMulRows(
        GgmlType type, byte* wPtr, long rowBytes, float* xBatch,
        BlockQ8_1* q81All, BlockQ8_K* q8kAll, PanelQ81_8* p81All, PanelQ8K_8* p8kAll,
        float* outputBatch, float* bias, int k, int m, int tokenCount, int blocksPerTok0, int blocksPerTokK, int r0, int r1)
    {
        const int RowBlock = 64;
        float* buf = stackalloc float[32]; // 4 rows x 8 tokens for transposed 16B stores (breaks 4K cache-set aliasing!)
        var numTiles = tokenCount >> 3;
        var tailStart = numTiles << 3;

        switch (type)
        {
            case GgmlType.Q4_K when p8kAll != null:
                for (var rb = r0; rb < r1; rb += RowBlock)
                {
                    var rbEnd = Math.Min(r1, rb + RowBlock);
                    for (var tile = 0; tile < numTiles; tile++)
                    {
                        var panel = p8kAll + (long)tile * blocksPerTokK;
                        var outBase = outputBatch + (long)(tile << 3) * m;
                        var r = rb;
                        for (; r <= rbEnd - 4; r += 4)
                        {
                            GgmlQuant.MatMul1x8Q4_K_Packed((BlockQ4_K*)(wPtr + r * rowBytes), panel, k, buf);
                            GgmlQuant.MatMul1x8Q4_K_Packed((BlockQ4_K*)(wPtr + (r + 1) * rowBytes), panel, k, buf + 8);
                            GgmlQuant.MatMul1x8Q4_K_Packed((BlockQ4_K*)(wPtr + (r + 2) * rowBytes), panel, k, buf + 16);
                            GgmlQuant.MatMul1x8Q4_K_Packed((BlockQ4_K*)(wPtr + (r + 3) * rowBytes), panel, k, buf + 24);
                            Store4x8Transposed(buf, outBase, m, r, bias);
                        }
                        for (; r < rbEnd; r++)
                        {
                            GgmlQuant.MatMul1x8Q4_K_Packed((BlockQ4_K*)(wPtr + r * rowBytes), panel, k, buf);
                            var b = bias != null ? bias[r] : 0f;
                            var o = outBase + r;
                            o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                            o[4L * m] = buf[4] + b; o[5L * m] = buf[5] + b; o[6L * m] = buf[6] + b; o[7L * m] = buf[7] + b;
                        }
                    }
                    if (tailStart < tokenCount && q8kAll != null)
                    {
                        var t = tailStart;
                        for (; t <= tokenCount - 4; t += 4)
                        {
                            var yBase = q8kAll + (long)(t - tailStart) * blocksPerTokK;
                            var outBase = outputBatch + (long)t * m;
                            for (var r = rb; r < rbEnd; r++)
                            {
                                GgmlQuant.MatMul1x4Q4_K_Q8_K((BlockQ4_K*)(wPtr + r * rowBytes), yBase, blocksPerTokK, k, buf);
                                var b = bias != null ? bias[r] : 0f;
                                var o = outBase + r;
                                o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                            }
                        }
                        for (; t < tokenCount; t++)
                        {
                            var qt = q8kAll + (long)(t - tailStart) * blocksPerTokK;
                            var outBase = outputBatch + (long)t * m;
                            for (var r = rb; r < rbEnd; r++)
                                outBase[r] = GgmlQuant.VecDotQ4_K_Q8_K((BlockQ4_K*)(wPtr + r * rowBytes), qt, k) + (bias != null ? bias[r] : 0f);
                        }
                    }
                }
                return;

            case GgmlType.Q5_K when p8kAll != null:
                for (var rb = r0; rb < r1; rb += RowBlock)
                {
                    var rbEnd = Math.Min(r1, rb + RowBlock);
                    for (var tile = 0; tile < numTiles; tile++)
                    {
                        var panel = p8kAll + (long)tile * blocksPerTokK;
                        var outBase = outputBatch + (long)(tile << 3) * m;
                        var r = rb;
                        for (; r <= rbEnd - 4; r += 4)
                        {
                            GgmlQuant.MatMul1x8Q5_K_Packed((BlockQ5_K*)(wPtr + r * rowBytes), panel, k, buf);
                            GgmlQuant.MatMul1x8Q5_K_Packed((BlockQ5_K*)(wPtr + (r + 1) * rowBytes), panel, k, buf + 8);
                            GgmlQuant.MatMul1x8Q5_K_Packed((BlockQ5_K*)(wPtr + (r + 2) * rowBytes), panel, k, buf + 16);
                            GgmlQuant.MatMul1x8Q5_K_Packed((BlockQ5_K*)(wPtr + (r + 3) * rowBytes), panel, k, buf + 24);
                            Store4x8Transposed(buf, outBase, m, r, bias);
                        }
                        for (; r < rbEnd; r++)
                        {
                            GgmlQuant.MatMul1x8Q5_K_Packed((BlockQ5_K*)(wPtr + r * rowBytes), panel, k, buf);
                            var b = bias != null ? bias[r] : 0f;
                            var o = outBase + r;
                            o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                            o[4L * m] = buf[4] + b; o[5L * m] = buf[5] + b; o[6L * m] = buf[6] + b; o[7L * m] = buf[7] + b;
                        }
                    }
                    for (var t = tailStart; t < tokenCount && q8kAll != null; t++)
                    {
                        var qt = q8kAll + (long)(t - tailStart) * blocksPerTokK;
                        var outBase = outputBatch + (long)t * m;
                        for (var r = rb; r < rbEnd; r++)
                            outBase[r] = GgmlQuant.VecDotQ5_K_Q8_K((BlockQ5_K*)(wPtr + r * rowBytes), qt, k) + (bias != null ? bias[r] : 0f);
                    }
                }
                return;

            case GgmlType.Q6_K when p8kAll != null:
                for (var rb = r0; rb < r1; rb += RowBlock)
                {
                    var rbEnd = Math.Min(r1, rb + RowBlock);
                    for (var tile = 0; tile < numTiles; tile++)
                    {
                        var panel = p8kAll + (long)tile * blocksPerTokK;
                        var outBase = outputBatch + (long)(tile << 3) * m;
                        var r = rb;
                        for (; r <= rbEnd - 4; r += 4)
                        {
                            GgmlQuant.MatMul1x8Q6_K_Packed((BlockQ6_K*)(wPtr + r * rowBytes), panel, k, buf);
                            GgmlQuant.MatMul1x8Q6_K_Packed((BlockQ6_K*)(wPtr + (r + 1) * rowBytes), panel, k, buf + 8);
                            GgmlQuant.MatMul1x8Q6_K_Packed((BlockQ6_K*)(wPtr + (r + 2) * rowBytes), panel, k, buf + 16);
                            GgmlQuant.MatMul1x8Q6_K_Packed((BlockQ6_K*)(wPtr + (r + 3) * rowBytes), panel, k, buf + 24);
                            Store4x8Transposed(buf, outBase, m, r, bias);
                        }
                        for (; r < rbEnd; r++)
                        {
                            GgmlQuant.MatMul1x8Q6_K_Packed((BlockQ6_K*)(wPtr + r * rowBytes), panel, k, buf);
                            var b = bias != null ? bias[r] : 0f;
                            var o = outBase + r;
                            o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                            o[4L * m] = buf[4] + b; o[5L * m] = buf[5] + b; o[6L * m] = buf[6] + b; o[7L * m] = buf[7] + b;
                        }
                    }
                    if (tailStart < tokenCount && q8kAll != null)
                    {
                        var t = tailStart;
                        for (; t <= tokenCount - 4; t += 4)
                        {
                            var yBase = q8kAll + (long)(t - tailStart) * blocksPerTokK;
                            var outBase = outputBatch + (long)t * m;
                            for (var r = rb; r < rbEnd; r++)
                            {
                                GgmlQuant.MatMul1x4Q6_K_Q8_K((BlockQ6_K*)(wPtr + r * rowBytes), yBase, blocksPerTokK, k, buf);
                                var b = bias != null ? bias[r] : 0f;
                                var o = outBase + r;
                                o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                            }
                        }
                        for (; t < tokenCount; t++)
                        {
                            var qt = q8kAll + (long)(t - tailStart) * blocksPerTokK;
                            var outBase = outputBatch + (long)t * m;
                            for (var r = rb; r < rbEnd; r++)
                                outBase[r] = GgmlQuant.VecDotQ6_K_Q8_K((BlockQ6_K*)(wPtr + r * rowBytes), qt, k) + (bias != null ? bias[r] : 0f);
                        }
                    }
                }
                return;

            case GgmlType.Q5_0 when p81All != null:
                for (var rb = r0; rb < r1; rb += RowBlock)
                {
                    var rbEnd = Math.Min(r1, rb + RowBlock);
                    for (var tile = 0; tile < numTiles; tile++)
                    {
                        var panel = p81All + (long)tile * blocksPerTok0;
                        var outBase = outputBatch + (long)(tile << 3) * m;
                        var r = rb;
                        for (; r <= rbEnd - 4; r += 4)
                        {
                            GgmlQuant.MatMul1x8Q5_0_Packed((BlockQ5_0*)(wPtr + r * rowBytes), panel, k, buf);
                            GgmlQuant.MatMul1x8Q5_0_Packed((BlockQ5_0*)(wPtr + (r + 1) * rowBytes), panel, k, buf + 8);
                            GgmlQuant.MatMul1x8Q5_0_Packed((BlockQ5_0*)(wPtr + (r + 2) * rowBytes), panel, k, buf + 16);
                            GgmlQuant.MatMul1x8Q5_0_Packed((BlockQ5_0*)(wPtr + (r + 3) * rowBytes), panel, k, buf + 24);
                            Store4x8Transposed(buf, outBase, m, r, bias);
                        }
                        for (; r < rbEnd; r++)
                        {
                            GgmlQuant.MatMul1x8Q5_0_Packed((BlockQ5_0*)(wPtr + r * rowBytes), panel, k, buf);
                            var b = bias != null ? bias[r] : 0f;
                            var o = outBase + r;
                            o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                            o[4L * m] = buf[4] + b; o[5L * m] = buf[5] + b; o[6L * m] = buf[6] + b; o[7L * m] = buf[7] + b;
                        }
                    }
                    if (tailStart < tokenCount && q81All != null)
                    {
                        var t = tailStart;
                        for (; t <= tokenCount - 4; t += 4)
                        {
                            var yBase = q81All + (long)(t - tailStart) * blocksPerTok0;
                            var outBase = outputBatch + (long)t * m;
                            for (var r = rb; r < rbEnd; r++)
                            {
                                GgmlQuant.MatMul1x4Q5_0_Q8_1((BlockQ5_0*)(wPtr + r * rowBytes), yBase, blocksPerTok0, k, buf);
                                var b = bias != null ? bias[r] : 0f;
                                var o = outBase + r;
                                o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                            }
                        }
                        for (; t < tokenCount; t++)
                        {
                            var qt = q81All + (long)(t - tailStart) * blocksPerTok0;
                            var outBase = outputBatch + (long)t * m;
                            for (var r = rb; r < rbEnd; r++)
                                outBase[r] = GgmlQuant.VecDotQ5_0_Q8_1((BlockQ5_0*)(wPtr + r * rowBytes), qt, k) + (bias != null ? bias[r] : 0f);
                        }
                    }
                }
                return;

            case GgmlType.Q8_0 when p81All != null:
                for (var rb = r0; rb < r1; rb += RowBlock)
                {
                    var rbEnd = Math.Min(r1, rb + RowBlock);
                    for (var tile = 0; tile < numTiles; tile++)
                    {
                        var panel = p81All + (long)tile * blocksPerTok0;
                        var outBase = outputBatch + (long)(tile << 3) * m;
                        var r = rb;
                        for (; r <= rbEnd - 4; r += 4)
                        {
                            GgmlQuant.MatMul1x8Q8_0_Packed((BlockQ8_0*)(wPtr + r * rowBytes), panel, k, buf);
                            GgmlQuant.MatMul1x8Q8_0_Packed((BlockQ8_0*)(wPtr + (r + 1) * rowBytes), panel, k, buf + 8);
                            GgmlQuant.MatMul1x8Q8_0_Packed((BlockQ8_0*)(wPtr + (r + 2) * rowBytes), panel, k, buf + 16);
                            GgmlQuant.MatMul1x8Q8_0_Packed((BlockQ8_0*)(wPtr + (r + 3) * rowBytes), panel, k, buf + 24);
                            Store4x8Transposed(buf, outBase, m, r, bias);
                        }
                        for (; r < rbEnd; r++)
                        {
                            GgmlQuant.MatMul1x8Q8_0_Packed((BlockQ8_0*)(wPtr + r * rowBytes), panel, k, buf);
                            var b = bias != null ? bias[r] : 0f;
                            var o = outBase + r;
                            o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                            o[4L * m] = buf[4] + b; o[5L * m] = buf[5] + b; o[6L * m] = buf[6] + b; o[7L * m] = buf[7] + b;
                        }
                    }
                    if (tailStart < tokenCount && q81All != null)
                    {
                        var t = tailStart;
                        for (; t <= tokenCount - 4; t += 4)
                        {
                            var yBase = q81All + (long)(t - tailStart) * blocksPerTok0;
                            var outBase = outputBatch + (long)t * m;
                            for (var r = rb; r < rbEnd; r++)
                            {
                                GgmlQuant.MatMul1x4Q8_0_Q8_1((BlockQ8_0*)(wPtr + r * rowBytes), yBase, blocksPerTok0, k, buf);
                                var b = bias != null ? bias[r] : 0f;
                                var o = outBase + r;
                                o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                            }
                        }
                        for (; t < tokenCount; t++)
                        {
                            var qt = q81All + (long)(t - tailStart) * blocksPerTok0;
                            var outBase = outputBatch + (long)t * m;
                            for (var r = rb; r < rbEnd; r++)
                                outBase[r] = GgmlQuant.VecDotQ8_0_Q8_1((BlockQ8_0*)(wPtr + r * rowBytes), qt, k) + (bias != null ? bias[r] : 0f);
                        }
                    }
                }
                return;

            case GgmlType.Q4_0 when p81All != null:
                for (var rb = r0; rb < r1; rb += RowBlock)
                {
                    var rbEnd = Math.Min(r1, rb + RowBlock);
                    for (var tile = 0; tile < numTiles; tile++)
                    {
                        var panel = p81All + (long)tile * blocksPerTok0;
                        var outBase = outputBatch + (long)(tile << 3) * m;
                        var r = rb;
                        for (; r <= rbEnd - 4; r += 4)
                        {
                            GgmlQuant.MatMul1x8Q4_0_Packed((BlockQ4_0*)(wPtr + r * rowBytes), panel, k, buf);
                            GgmlQuant.MatMul1x8Q4_0_Packed((BlockQ4_0*)(wPtr + (r + 1) * rowBytes), panel, k, buf + 8);
                            GgmlQuant.MatMul1x8Q4_0_Packed((BlockQ4_0*)(wPtr + (r + 2) * rowBytes), panel, k, buf + 16);
                            GgmlQuant.MatMul1x8Q4_0_Packed((BlockQ4_0*)(wPtr + (r + 3) * rowBytes), panel, k, buf + 24);
                            Store4x8Transposed(buf, outBase, m, r, bias);
                        }
                        for (; r < rbEnd; r++)
                        {
                            GgmlQuant.MatMul1x8Q4_0_Packed((BlockQ4_0*)(wPtr + r * rowBytes), panel, k, buf);
                            var b = bias != null ? bias[r] : 0f;
                            var o = outBase + r;
                            o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                            o[4L * m] = buf[4] + b; o[5L * m] = buf[5] + b; o[6L * m] = buf[6] + b; o[7L * m] = buf[7] + b;
                        }
                    }
                    for (var t = tailStart; t < tokenCount && q81All != null; t++)
                    {
                        var qt = q81All + (long)(t - tailStart) * blocksPerTok0;
                        var outBase = outputBatch + (long)t * m;
                        for (var r = rb; r < rbEnd; r++)
                            outBase[r] = GgmlQuant.VecDotQ4_0_Q8_1((BlockQ4_0*)(wPtr + r * rowBytes), qt, k) + (bias != null ? bias[r] : 0f);
                    }
                }
                return;

            case GgmlType.Q4_K when q8kAll != null:
                for (var r = r0; r < r1; r++)
                {
                    var rowPtr = (BlockQ4_K*)(wPtr + r * rowBytes);
                    var b = bias != null ? bias[r] : 0f;
                    var t = 0;
                    for (; t <= tokenCount - 4; t += 4)
                    {
                        GgmlQuant.MatMul1x4Q4_K_Q8_K(rowPtr, q8kAll + (long)t * blocksPerTokK, blocksPerTokK, k, buf);
                        var o = outputBatch + (long)t * m + r;
                        o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                    }
                    for (; t < tokenCount; t++)
                        outputBatch[(long)t * m + r] = GgmlQuant.VecDotQ4_K_Q8_K(rowPtr, q8kAll + (long)t * blocksPerTokK, k) + b;
                }
                return;

            case GgmlType.Q6_K when q8kAll != null:
                for (var r = r0; r < r1; r++)
                {
                    var rowPtr = (BlockQ6_K*)(wPtr + r * rowBytes);
                    var b = bias != null ? bias[r] : 0f;
                    var t = 0;
                    for (; t <= tokenCount - 4; t += 4)
                    {
                        GgmlQuant.MatMul1x4Q6_K_Q8_K(rowPtr, q8kAll + (long)t * blocksPerTokK, blocksPerTokK, k, buf);
                        var o = outputBatch + (long)t * m + r;
                        o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                    }
                    for (; t < tokenCount; t++)
                        outputBatch[(long)t * m + r] = GgmlQuant.VecDotQ6_K_Q8_K(rowPtr, q8kAll + (long)t * blocksPerTokK, k) + b;
                }
                return;

            case GgmlType.Q5_0 when q81All != null:
                for (var r = r0; r < r1; r++)
                {
                    var rowPtr = (BlockQ5_0*)(wPtr + r * rowBytes);
                    var b = bias != null ? bias[r] : 0f;
                    var t = 0;
                    for (; t <= tokenCount - 4; t += 4)
                    {
                        GgmlQuant.MatMul1x4Q5_0_Q8_1(rowPtr, q81All + (long)t * blocksPerTok0, blocksPerTok0, k, buf);
                        var o = outputBatch + (long)t * m + r;
                        o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                    }
                    for (; t < tokenCount; t++)
                        outputBatch[(long)t * m + r] = GgmlQuant.VecDotQ5_0_Q8_1(rowPtr, q81All + (long)t * blocksPerTok0, k) + b;
                }
                return;

            case GgmlType.Q8_0 when q81All != null:
                for (var r = r0; r < r1; r++)
                {
                    var rowPtr = (BlockQ8_0*)(wPtr + r * rowBytes);
                    var b = bias != null ? bias[r] : 0f;
                    var t = 0;
                    for (; t <= tokenCount - 4; t += 4)
                    {
                        GgmlQuant.MatMul1x4Q8_0_Q8_1(rowPtr, q81All + (long)t * blocksPerTok0, blocksPerTok0, k, buf);
                        var o = outputBatch + (long)t * m + r;
                        o[0] = buf[0] + b; o[m] = buf[1] + b; o[2L * m] = buf[2] + b; o[3L * m] = buf[3] + b;
                    }
                    for (; t < tokenCount; t++)
                        outputBatch[(long)t * m + r] = GgmlQuant.VecDotQ8_0_Q8_1(rowPtr, q81All + (long)t * blocksPerTok0, k) + b;
                }
                return;

            case GgmlType.Q4_0 when q81All != null:
                for (var r = r0; r < r1; r++)
                {
                    var rowPtr = (BlockQ4_0*)(wPtr + r * rowBytes);
                    var b = bias != null ? bias[r] : 0f;
                    for (var t = 0; t < tokenCount; t++)
                        outputBatch[(long)t * m + r] = GgmlQuant.VecDotQ4_0_Q8_1(rowPtr, q81All + (long)t * blocksPerTok0, k) + b;
                }
                return;

            case GgmlType.Q5_K when q8kAll != null:
                for (var r = r0; r < r1; r++)
                {
                    var rowPtr = (BlockQ5_K*)(wPtr + r * rowBytes);
                    var b = bias != null ? bias[r] : 0f;
                    for (var t = 0; t < tokenCount; t++)
                        outputBatch[(long)t * m + r] = GgmlQuant.VecDotQ5_K_Q8_K(rowPtr, q8kAll + (long)t * blocksPerTokK, k) + b;
                }
                return;

            default:
                for (var r = r0; r < r1; r++)
                {
                    var rowPtr = wPtr + r * rowBytes;
                    var b = bias != null ? bias[r] : 0f;
                    for (var t = 0; t < tokenCount; t++)
                    {
                        var xt = xBatch + (long)t * k;
                        var qt8k = q8kAll != null ? q8kAll + (long)t * blocksPerTokK : null;
                        outputBatch[(long)t * m + r] = GgmlQuant.VecDot(type, rowPtr, xt, null, qt8k, k) + b;
                    }
                }
                return;
        }
    }

    // =========================================================================
    // Single MatVec / MatMul (zero-alloc spin-barrier + dynamic work-stealing!)
    // =========================================================================

    /// <summary>The weight rows that a dispatch reads: for a small batch the interleaved panels when the tensor has them, else the GGUF rows.</summary>
    private readonly struct WeightRows
    {
        public readonly byte* Ptr;
        public readonly long RowBytes;
        public readonly GgmlType Type;

        public WeightRows(GgufTensorInfo w, bool interleaved)
        {
            Ptr = interleaved ? w.Interleaved : w.DataPointer;
            RowBytes = interleaved ? w.InterleavedRowBytes : w.RowBytes;
            Type = interleaved ? InterleavedMatVec.Tagged(w.Type) : w.Type;
        }
    }

    private static bool HasInterleaved(GgufTensorInfo w) => w.Interleaved != null && !UseExactFloat32Dot;

    private static WeightRows RowsFor(GgufTensorInfo w, int tokenCount) => new(w, tokenCount < PackedGemm.MinTokens && HasInterleaved(w));

    private struct MatVecTask
    {
        public byte* WPtr;
        public long RowBytes;
        public float* X;
        public BlockQ8_1* Q81;
        public BlockQ8_K* Q8K;
        public float* Output;
        public float* Bias;
        public int K;
        public int M;
        public int TokenCount;
        public int Chunk;
        public GgmlType Type;
        public long _pad0, _pad1, _pad2, _pad3, _pad4, _pad5, _pad6, _pad7;
        public int NextRow;
    }

    private static void MatVecWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(MatVecTask*)state;
        var chunk = s.Chunk;
        var m = s.M;
        while (true)
        {
            var r0 = Interlocked.Add(ref s.NextRow, chunk) - chunk;
            if (r0 >= m) return;
            var r1 = Math.Min(m, r0 + chunk);
            ComputeSmallBatchRows(s.Type, s.WPtr, s.RowBytes, s.X, s.Q81, s.Q8K, s.Output, s.Bias, s.K, m, s.TokenCount, r0, r1);
        }
    }

    /// <summary>Parallel quantized matrix-vector multiply: out[M] = W[M x K] * x[K].</summary>
    public static void MatVec(GgufTensorInfo weight, float* x, float* output, int threads, float* bias = null) =>
        MatMulSmallBatch(weight, x, output, 1, threads, bias);

    /// <summary>Matrix multiply for a batch below <see cref="PackedGemm.MinTokens"/> tokens, with the bits of one <see cref="MatVec"/> per token.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MatMulSmallBatch(GgufTensorInfo weight, float* x, float* output, int tokenCount, int threads, float* bias)
    {
        var k = checked((int)weight.Ne0);
        var m = checked((int)weight.Ne1);
        var type = weight.Type;
        var rows = RowsFor(weight, tokenCount);
        var needsQ8K = NeedsQ8K(type, k);
        var needsQ81 = NeedsQ80(type, k);

        var pool = CpuWorkerPool.Shared;
        var acquired = pool.TryAcquire();
        BlockQ8_K[] rentedQ8K = null;
        BlockQ8_1[] rentedQ81 = null;
        try
        {
            BlockQ8_K* q8k = null;
            BlockQ8_1* q81 = null;
            if (acquired)
            {
                if (needsQ8K) q8k = (BlockQ8_K*)pool.GetAlignedScratchA((nuint)(tokenCount * (k / 256)) * (nuint)sizeof(BlockQ8_K));
                else if (needsQ81) q81 = (BlockQ8_1*)pool.GetAlignedScratchA((nuint)(tokenCount * (k / 32)) * (nuint)sizeof(BlockQ8_1));
                QuantizeSmallBatch(x, q8k, q81, tokenCount, k);

                if (threads <= 1 || m < 64)
                {
                    ComputeSmallBatchRows(rows.Type, rows.Ptr, rows.RowBytes, x, q81, q8k, output, bias, k, m, tokenCount, 0, m);
                }
                else
                {
                    var chunk = m >= 16384 ? 128 : (m >= 2048 ? 64 : 32);
                    var task = new MatVecTask
                    {
                        WPtr = rows.Ptr,
                        RowBytes = rows.RowBytes,
                        X = x,
                        Q81 = q81,
                        Q8K = q8k,
                        Output = output,
                        Bias = bias,
                        K = k,
                        M = m,
                        TokenCount = tokenCount,
                        Chunk = chunk,
                        Type = rows.Type,
                        NextRow = 0
                    };
                    pool.RunOwned(Math.Min(threads, (m + chunk - 1) / chunk), &MatVecWorker, &task, workSharing: true);
                }
                return;
            }

            if (needsQ8K) rentedQ8K = ArrayPool<BlockQ8_K>.Shared.Rent(tokenCount * (k / 256));
            else if (needsQ81) rentedQ81 = ArrayPool<BlockQ8_1>.Shared.Rent(tokenCount * (k / 32));
            fixed (BlockQ8_K* pK = rentedQ8K)
            fixed (BlockQ8_1* p1 = rentedQ81)
            {
                q8k = pK;
                q81 = p1;
                QuantizeSmallBatch(x, q8k, q81, tokenCount, k);
                ComputeSmallBatchRows(rows.Type, rows.Ptr, rows.RowBytes, x, q81, q8k, output, bias, k, m, tokenCount, 0, m);
            }
        }
        finally
        {
            if (acquired) pool.Release();
            if (rentedQ8K != null) ArrayPool<BlockQ8_K>.Shared.Return(rentedQ8K);
            if (rentedQ81 != null) ArrayPool<BlockQ8_1>.Shared.Return(rentedQ81);
        }
    }

    /// <summary>Quantize the activations of a small batch on the calling thread. A null destination is skipped.</summary>
    private static void QuantizeSmallBatch(float* xBatch, BlockQ8_K* q8k, BlockQ8_1* q81, int tokenCount, int k)
    {
        for (var t = 0; t < tokenCount; t++)
        {
            var xt = xBatch + (long)t * k;
            if (q8k != null) GgmlQuant.QuantizeRowQ8_K(xt, q8k + (long)t * (k / 256), k);
            if (q81 != null) GgmlQuant.QuantizeRowQ8_1(xt, q81 + (long)t * (k / 32), k);
        }
    }

    private struct QuantBatchTask
    {
        public float* XBatch;
        public BlockQ8_K* Q8K;
        public BlockQ8_1* Q81;
        public PanelQ8K_8* P8K;
        public PanelQ81_8* P81;
        public int K;
        public int TokenCount;
        public int NumTiles;
        public int BlocksPerTokK;
        public int BlocksPerTok0;
    }

    private static void QuantBatchWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(QuantBatchTask*)state;
        var numTiles = s.NumTiles;
        if (s.P8K != null || s.P81 != null)
        {
            for (var tile = tid; tile < numTiles; tile += nThreads)
            {
                var xTile = s.XBatch + (long)(tile << 3) * s.K;
                if (s.P8K != null) GgmlQuant.QuantizePanel8Q8_K(xTile, s.K, s.P8K + (long)tile * s.BlocksPerTokK);
                if (s.P81 != null) GgmlQuant.QuantizePanel8Q8_1(xTile, s.K, s.P81 + (long)tile * s.BlocksPerTok0);
            }
            var tailStart = numTiles << 3;
            for (var t = tailStart + tid; t < s.TokenCount; t += nThreads)
            {
                var xt = s.XBatch + (long)t * s.K;
                var lt = t - tailStart;
                if (s.Q8K != null) GgmlQuant.QuantizeRowQ8_K(xt, s.Q8K + (long)lt * s.BlocksPerTokK, s.K);
                if (s.Q81 != null) GgmlQuant.QuantizeRowQ8_1(xt, s.Q81 + (long)lt * s.BlocksPerTok0, s.K);
            }
            return;
        }

        var per = (s.TokenCount + nThreads - 1) / nThreads;
        var t0 = tid * per;
        if (t0 >= s.TokenCount) return;
        var t1 = Math.Min(s.TokenCount, t0 + per);
        for (var t = t0; t < t1; t++)
        {
            var xt = s.XBatch + (long)t * s.K;
            if (s.Q8K != null) GgmlQuant.QuantizeRowQ8_K(xt, s.Q8K + (long)t * s.BlocksPerTokK, s.K);
            if (s.Q81 != null) GgmlQuant.QuantizeRowQ8_1(xt, s.Q81 + (long)t * s.BlocksPerTok0, s.K);
        }
    }

    private static void AllocateQuantScratch(
        CpuWorkerPool pool, bool needsQ8K, bool needsQ81, bool packK, bool pack1,
        int tokenCount, int blocksPerTokK, int blocksPerTok0,
        out BlockQ8_K* q8k, out BlockQ8_1* q81, out PanelQ8K_8* p8k, out PanelQ81_8* p81)
    {
        q8k = null; q81 = null; p8k = null; p81 = null;
        var numTiles = tokenCount >> 3;
        var tailCount = tokenCount - (numTiles << 3);

        if (needsQ8K)
        {
            if (packK && numTiles > 0)
            {
                var panelBytes = (nuint)((long)numTiles * blocksPerTokK) * (nuint)sizeof(PanelQ8K_8);
                var tailOff = (panelBytes + (nuint)63) & ~(nuint)63;
                var tailBytes = (nuint)((long)tailCount * blocksPerTokK) * (nuint)sizeof(BlockQ8_K);
                var basePtr = pool.GetAlignedScratchA(tailOff + tailBytes);
                p8k = (PanelQ8K_8*)basePtr;
                q8k = tailCount > 0 ? (BlockQ8_K*)(basePtr + tailOff) : null;
            }
            else
            {
                q8k = (BlockQ8_K*)pool.GetAlignedScratchA((nuint)((long)tokenCount * blocksPerTokK) * (nuint)sizeof(BlockQ8_K));
            }
        }
        if (needsQ81)
        {
            if (pack1 && numTiles > 0)
            {
                var panelBytes = (nuint)((long)numTiles * blocksPerTok0) * (nuint)sizeof(PanelQ81_8);
                var tailOff = (panelBytes + (nuint)63) & ~(nuint)63;
                var tailBytes = (nuint)((long)tailCount * blocksPerTok0) * (nuint)sizeof(BlockQ8_1);
                var basePtr = pool.GetAlignedScratchB(tailOff + tailBytes);
                p81 = (PanelQ81_8*)basePtr;
                q81 = tailCount > 0 ? (BlockQ8_1*)(basePtr + tailOff) : null;
            }
            else
            {
                q81 = (BlockQ8_1*)pool.GetAlignedScratchB((nuint)((long)tokenCount * blocksPerTok0) * (nuint)sizeof(BlockQ8_1));
            }
        }
    }

    private struct MatMulTask
    {
        public byte* WPtr;
        public long RowBytes;
        public float* XBatch;
        public BlockQ8_1* Q81;
        public BlockQ8_K* Q8K;
        public PanelQ81_8* P81;
        public PanelQ8K_8* P8K;
        public float* OutputBatch;
        public float* Bias;
        public int K;
        public int M;
        public int TokenCount;
        public int BlocksPerTok0;
        public int BlocksPerTokK;
        public int Chunk;
        public GgmlType Type;
        public long _pad0, _pad1, _pad2, _pad3, _pad4, _pad5, _pad6, _pad7;
        public int NextRow;
    }

    private static void MatMulWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(MatMulTask*)state;
        var chunk = s.Chunk;
        var m = s.M;
        while (true)
        {
            var r0 = Interlocked.Add(ref s.NextRow, chunk) - chunk;
            if (r0 >= m) return;
            var r1 = Math.Min(m, r0 + chunk);
            ComputeMatMulRows(s.Type, s.WPtr, s.RowBytes, s.XBatch, s.Q81, s.Q8K, s.P81, s.P8K, s.OutputBatch, s.Bias, s.K, s.M, s.TokenCount, s.BlocksPerTok0, s.BlocksPerTokK, r0, r1);
        }
    }

    /// <summary>Parallel quantized matrix-matrix multiply for prefill/batched decode: out[T x M] = X[T x K] * W^T[M x K].</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MatMul(GgufTensorInfo weight, float* xBatch, float* outputBatch, int tokenCount, int threads, float* bias = null)
    {
        if (tokenCount < PackedGemm.MinTokens)
        {
            MatMulSmallBatch(weight, xBatch, outputBatch, tokenCount, threads, bias);
            return;
        }

        var k = checked((int)weight.Ne0);
        if (PackedGemm.TryRun([GemmProjection.From(weight, outputBatch, bias)], xBatch, k, tokenCount, threads))
            return;
        var m = checked((int)weight.Ne1);
        var type = weight.Type;
        var needsQ8K = NeedsQ8K(type, k);
        var needsQ81 = NeedsQ80(type, k);
        var blocksPerTokK = k / 256;
        var blocksPerTok0 = k / 32;

        var pool = CpuWorkerPool.Shared;
        var acquired = pool.TryAcquire();
        BlockQ8_K[] rentedQ8K = null;
        BlockQ8_1[] rentedQ81 = null;
        try
        {
            if (acquired)
            {
                var canPack = SupportsPackedPanel(type);
                AllocateQuantScratch(pool, needsQ8K, needsQ81, canPack, canPack, tokenCount, blocksPerTokK, blocksPerTok0,
                    out var q8k, out var q81, out var p8k, out var p81);

                if (q8k != null || q81 != null || p8k != null || p81 != null)
                {
                    var qt = new QuantBatchTask
                    {
                        XBatch = xBatch, Q8K = q8k, Q81 = q81, P8K = p8k, P81 = p81,
                        K = k, TokenCount = tokenCount, NumTiles = tokenCount >> 3,
                        BlocksPerTokK = blocksPerTokK, BlocksPerTok0 = blocksPerTok0
                    };
                    var qThreads = (p8k != null || p81 != null) ? Math.Min(threads, Math.Max(1, tokenCount >> 3)) : Math.Min(threads, tokenCount);
                    pool.RunOwned(qThreads, &QuantBatchWorker, &qt);
                }

                var chunk = 16;
                var mt = new MatMulTask
                {
                    WPtr = weight.DataPointer, RowBytes = weight.RowBytes, XBatch = xBatch,
                    Q81 = q81, Q8K = q8k, P81 = p81, P8K = p8k,
                    OutputBatch = outputBatch, Bias = bias, K = k, M = m, TokenCount = tokenCount,
                    BlocksPerTok0 = blocksPerTok0, BlocksPerTokK = blocksPerTokK, Chunk = chunk, Type = type, NextRow = 0
                };
                pool.RunOwned(Math.Min(Math.Max(1, threads), (m + chunk - 1) / chunk), &MatMulWorker, &mt, workSharing: true);
                return;
            }

            if (needsQ8K) rentedQ8K = ArrayPool<BlockQ8_K>.Shared.Rent(tokenCount * blocksPerTokK);
            if (needsQ81) rentedQ81 = ArrayPool<BlockQ8_1>.Shared.Rent(tokenCount * blocksPerTok0);
            fixed (BlockQ8_K* pK = rentedQ8K)
            fixed (BlockQ8_1* p1 = rentedQ81)
            {
                var q8k = needsQ8K ? pK : null;
                var q81 = needsQ81 ? p1 : null;
                for (var t = 0; t < tokenCount; t++)
                {
                    if (q8k != null) GgmlQuant.QuantizeRowQ8_K(xBatch + (long)t * k, q8k + (long)t * blocksPerTokK, k);
                    if (q81 != null) GgmlQuant.QuantizeRowQ8_1(xBatch + (long)t * k, q81 + (long)t * blocksPerTok0, k);
                }
                ComputeMatMulRows(type, weight.DataPointer, weight.RowBytes, xBatch, q81, q8k, null, null, outputBatch, bias, k, m, tokenCount, blocksPerTok0, blocksPerTokK, 0, m);
            }
        }
        finally
        {
            if (acquired) pool.Release();
            if (rentedQ8K != null) ArrayPool<BlockQ8_K>.Shared.Return(rentedQ8K);
            if (rentedQ81 != null) ArrayPool<BlockQ8_1>.Shared.Return(rentedQ81);
        }
    }

    // =========================================================================
    // Fused Q+K+V single-barrier projection (dynamic work-stealing across Q/K/V!)
    // =========================================================================

    private struct FusedQkvTask
    {
        public byte* Wq, Wk, Wv;
        public long RbQ, RbK, RbV;
        public GgmlType Tq, Tk, Tv;
        public int Mq, Mk, Mv;
        public float* Bq, Bk, Bv;
        public float* OutQ, OutK, OutV;
        public float* XBatch;
        public BlockQ8_1* Q81;
        public BlockQ8_K* Q8K;
        public PanelQ81_8* P81;
        public PanelQ8K_8* P8K;
        public int K;
        public int TokenCount;
        public int BlocksPerTok0;
        public int BlocksPerTokK;
        public int Chunk;
        public long _pad0, _pad1, _pad2, _pad3, _pad4, _pad5, _pad6, _pad7;
        public int NextRow;
    }

    private static void FusedQkvWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(FusedQkvTask*)state;
        var totalRows = s.Mq + s.Mk + s.Mv;
        var qEnd = s.Mq;
        var kEnd = qEnd + s.Mk;
        var chunk = s.Chunk;

        while (true)
        {
            var g0 = Interlocked.Add(ref s.NextRow, chunk) - chunk;
            if (g0 >= totalRows) return;
            var g1 = Math.Min(totalRows, g0 + chunk);

            if (s.TokenCount < PackedGemm.MinTokens)
            {
                if (g0 < qEnd)
                    ComputeSmallBatchRows(s.Tq, s.Wq, s.RbQ, s.XBatch, s.Q81, s.Q8K, s.OutQ, s.Bq, s.K, s.Mq, s.TokenCount, g0, Math.Min(g1, qEnd));
                if (g1 > qEnd && g0 < kEnd)
                    ComputeSmallBatchRows(s.Tk, s.Wk, s.RbK, s.XBatch, s.Q81, s.Q8K, s.OutK, s.Bk, s.K, s.Mk, s.TokenCount, Math.Max(g0, qEnd) - qEnd, Math.Min(g1, kEnd) - qEnd);
                if (g1 > kEnd && s.Wv != null)
                    ComputeSmallBatchRows(s.Tv, s.Wv, s.RbV, s.XBatch, s.Q81, s.Q8K, s.OutV, s.Bv, s.K, s.Mv, s.TokenCount, Math.Max(g0, kEnd) - kEnd, g1 - kEnd);
            }
            else
            {
                if (g0 < qEnd)
                    ComputeMatMulRows(s.Tq, s.Wq, s.RbQ, s.XBatch, s.Q81, s.Q8K, s.P81, s.P8K, s.OutQ, s.Bq, s.K, s.Mq, s.TokenCount, s.BlocksPerTok0, s.BlocksPerTokK, g0, Math.Min(g1, qEnd));
                if (g1 > qEnd && g0 < kEnd)
                    ComputeMatMulRows(s.Tk, s.Wk, s.RbK, s.XBatch, s.Q81, s.Q8K, s.P81, s.P8K, s.OutK, s.Bk, s.K, s.Mk, s.TokenCount, s.BlocksPerTok0, s.BlocksPerTokK, Math.Max(g0, qEnd) - qEnd, Math.Min(g1, kEnd) - qEnd);
                if (g1 > kEnd && s.Wv != null)
                    ComputeMatMulRows(s.Tv, s.Wv, s.RbV, s.XBatch, s.Q81, s.Q8K, s.P81, s.P8K, s.OutV, s.Bv, s.K, s.Mv, s.TokenCount, s.BlocksPerTok0, s.BlocksPerTokK, Math.Max(g0, kEnd) - kEnd, g1 - kEnd);
            }
        }
    }

    /// <summary>Fused single-barrier Q, K, (optional V) projection sharing the same input activations.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MatMulQkv(
        GgufTensorInfo wQ, GgufTensorInfo wK, GgufTensorInfo wV,
        float* xBatch, float* outQ, float* outK, float* outV,
        int tokenCount, int threads,
        float* biasQ = null, float* biasK = null, float* biasV = null) =>
        MatMulQkv(wQ, wK, wV, xBatch, outQ, outK, outV, tokenCount, threads, biasQ, biasK, biasV, default);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMulQkv(
        GgufTensorInfo wQ, GgufTensorInfo wK, GgufTensorInfo wV,
        float* xBatch, float* outQ, float* outK, float* outV,
        int tokenCount, int threads,
        float* biasQ, float* biasK, float* biasV, GemmPrologue prologue)
    {
        var k = checked((int)wQ.Ne0);
        var mQ = checked((int)wQ.Ne1);
        var mK = checked((int)wK.Ne1);
        var mV = wV != null ? checked((int)wV.Ne1) : 0;

        var q = GemmProjection.From(wQ, outQ, biasQ);
        var kp = GemmProjection.From(wK, outK, biasK);
        if (wV != null
            ? PackedGemm.TryRun([q, kp, GemmProjection.From(wV, outV, biasV)], xBatch, k, tokenCount, threads, prologue: prologue)
            : PackedGemm.TryRun([q, kp], xBatch, k, tokenCount, threads, prologue: prologue))
            return;
        prologue.RunAll(xBatch, k, tokenCount, threads);

        var needsQ8K = NeedsQ8K(wQ.Type, k) || NeedsQ8K(wK.Type, k) || (wV != null && NeedsQ8K(wV.Type, k));
        var needsQ81 = NeedsQ80(wQ.Type, k) || NeedsQ80(wK.Type, k) || (wV != null && NeedsQ80(wV.Type, k));
        var blocksPerTokK = k / 256;
        var blocksPerTok0 = k / 32;

        var pool = CpuWorkerPool.Shared;
        if (!pool.TryAcquire())
        {
            MatMul(wQ, xBatch, outQ, tokenCount, threads, biasQ);
            MatMul(wK, xBatch, outK, tokenCount, threads, biasK);
            if (wV != null) MatMul(wV, xBatch, outV, tokenCount, threads, biasV);
            return;
        }

        try
        {
            BlockQ8_K* q8k = null; BlockQ8_1* q81 = null; PanelQ8K_8* p8k = null; PanelQ81_8* p81 = null;
            if (tokenCount < PackedGemm.MinTokens)
            {
                if (needsQ8K) q8k = (BlockQ8_K*)pool.GetAlignedScratchA((nuint)(tokenCount * blocksPerTokK) * (nuint)sizeof(BlockQ8_K));
                if (needsQ81) q81 = (BlockQ8_1*)pool.GetAlignedScratchB((nuint)(tokenCount * blocksPerTok0) * (nuint)sizeof(BlockQ8_1));
                QuantizeSmallBatch(xBatch, q8k, q81, tokenCount, k);
            }
            else
            {
                var packK = (!NeedsQ8K(wQ.Type, k) || SupportsPackedPanel(wQ.Type))
                         && (!NeedsQ8K(wK.Type, k) || SupportsPackedPanel(wK.Type))
                         && (wV == null || !NeedsQ8K(wV.Type, k) || SupportsPackedPanel(wV.Type));
                var pack1 = (!NeedsQ80(wQ.Type, k) || SupportsPackedPanel(wQ.Type))
                         && (!NeedsQ80(wK.Type, k) || SupportsPackedPanel(wK.Type))
                         && (wV == null || !NeedsQ80(wV.Type, k) || SupportsPackedPanel(wV.Type));
                AllocateQuantScratch(pool, needsQ8K, needsQ81, packK, pack1, tokenCount, blocksPerTokK, blocksPerTok0,
                    out q8k, out q81, out p8k, out p81);

                if (q8k != null || q81 != null || p8k != null || p81 != null)
                {
                    var qt = new QuantBatchTask
                    {
                        XBatch = xBatch, Q8K = q8k, Q81 = q81, P8K = p8k, P81 = p81,
                        K = k, TokenCount = tokenCount, NumTiles = tokenCount >> 3,
                        BlocksPerTokK = blocksPerTokK, BlocksPerTok0 = blocksPerTok0
                    };
                    var qThreads = (p8k != null || p81 != null) ? Math.Min(threads, Math.Max(1, tokenCount >> 3)) : Math.Min(threads, tokenCount);
                    pool.RunOwned(qThreads, &QuantBatchWorker, &qt);
                }
            }

            var totalRows = mQ + mK + mV;
            var chunk = tokenCount < PackedGemm.MinTokens ? 32 : 16;
            var rowsQ = RowsFor(wQ, tokenCount);
            var rowsK = RowsFor(wK, tokenCount);
            var rowsV = wV != null ? RowsFor(wV, tokenCount) : default;
            var task = new FusedQkvTask
            {
                Wq = rowsQ.Ptr, RbQ = rowsQ.RowBytes, Tq = rowsQ.Type, Mq = mQ, Bq = biasQ, OutQ = outQ,
                Wk = rowsK.Ptr, RbK = rowsK.RowBytes, Tk = rowsK.Type, Mk = mK, Bk = biasK, OutK = outK,
                Wv = rowsV.Ptr, RbV = rowsV.RowBytes, Tv = rowsV.Type, Mv = mV, Bv = biasV, OutV = outV,
                XBatch = xBatch, Q81 = q81, Q8K = q8k, P81 = p81, P8K = p8k, K = k, TokenCount = tokenCount,
                BlocksPerTok0 = blocksPerTok0, BlocksPerTokK = blocksPerTokK, Chunk = chunk, NextRow = 0
            };
            pool.RunOwned(Math.Min(Math.Max(1, threads), (totalRows + chunk - 1) / chunk), &FusedQkvWorker, &task, workSharing: true);
        }
        finally
        {
            pool.Release();
        }
    }

    // =========================================================================
    // Fused 4-Projection MatMul (Qwen3.5 SsmQkv + SsmGate + SsmAlpha + SsmBeta: 1 quant + 1 barrier!)
    // =========================================================================

    private struct FusedMatMul4Task
    {
        public byte* W0, W1, W2, W3;
        public long Rb0, Rb1, Rb2, Rb3;
        public GgmlType T0, T1, T2, T3;
        public int M0, M1, M2, M3;
        public float* Out0, Out1, Out2, Out3;
        public float* XBatch;
        public BlockQ8_1* Q81;
        public BlockQ8_K* Q8K;
        public PanelQ81_8* P81;
        public PanelQ8K_8* P8K;
        public int K;
        public int TokenCount;
        public int BlocksPerTok0;
        public int BlocksPerTokK;
        public int Chunk;
        public long _pad0, _pad1, _pad2, _pad3, _pad4, _pad5, _pad6, _pad7;
        public int NextRow;
    }

    private static void FusedMatMul4Worker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(FusedMatMul4Task*)state;
        var e0 = s.M0;
        var e1 = e0 + s.M1;
        var e2 = e1 + s.M2;
        var total = e2 + s.M3;
        var chunk = s.Chunk;
        while (true)
        {
            var g0 = Interlocked.Add(ref s.NextRow, chunk) - chunk;
            if (g0 >= total) return;
            var g1 = Math.Min(total, g0 + chunk);

            if (s.TokenCount < PackedGemm.MinTokens)
            {
                if (g0 < e0) ComputeSmallBatchRows(s.T0, s.W0, s.Rb0, s.XBatch, s.Q81, s.Q8K, s.Out0, null, s.K, s.M0, s.TokenCount, g0, Math.Min(g1, e0));
                if (g1 > e0 && g0 < e1) ComputeSmallBatchRows(s.T1, s.W1, s.Rb1, s.XBatch, s.Q81, s.Q8K, s.Out1, null, s.K, s.M1, s.TokenCount, Math.Max(g0, e0) - e0, Math.Min(g1, e1) - e0);
                if (g1 > e1 && g0 < e2) ComputeSmallBatchRows(s.T2, s.W2, s.Rb2, s.XBatch, s.Q81, s.Q8K, s.Out2, null, s.K, s.M2, s.TokenCount, Math.Max(g0, e1) - e1, Math.Min(g1, e2) - e1);
                if (g1 > e2) ComputeSmallBatchRows(s.T3, s.W3, s.Rb3, s.XBatch, s.Q81, s.Q8K, s.Out3, null, s.K, s.M3, s.TokenCount, Math.Max(g0, e2) - e2, g1 - e2);
            }
            else
            {
                if (g0 < e0) ComputeMatMulRows(s.T0, s.W0, s.Rb0, s.XBatch, s.Q81, s.Q8K, s.P81, s.P8K, s.Out0, null, s.K, s.M0, s.TokenCount, s.BlocksPerTok0, s.BlocksPerTokK, g0, Math.Min(g1, e0));
                if (g1 > e0 && g0 < e1) ComputeMatMulRows(s.T1, s.W1, s.Rb1, s.XBatch, s.Q81, s.Q8K, s.P81, s.P8K, s.Out1, null, s.K, s.M1, s.TokenCount, s.BlocksPerTok0, s.BlocksPerTokK, Math.Max(g0, e0) - e0, Math.Min(g1, e1) - e0);
                if (g1 > e1 && g0 < e2) ComputeMatMulRows(s.T2, s.W2, s.Rb2, s.XBatch, s.Q81, s.Q8K, s.P81, s.P8K, s.Out2, null, s.K, s.M2, s.TokenCount, s.BlocksPerTok0, s.BlocksPerTokK, Math.Max(g0, e1) - e1, Math.Min(g1, e2) - e1);
                if (g1 > e2) ComputeMatMulRows(s.T3, s.W3, s.Rb3, s.XBatch, s.Q81, s.Q8K, s.P81, s.P8K, s.Out3, null, s.K, s.M3, s.TokenCount, s.BlocksPerTok0, s.BlocksPerTokK, Math.Max(g0, e2) - e2, g1 - e2);
            }
        }
    }

    /// <summary>Fused single-barrier 4-matrix projection sharing input activation quantization.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul4(
        GgufTensorInfo w0, GgufTensorInfo w1, GgufTensorInfo w2, GgufTensorInfo w3,
        float* xBatch, float* out0, float* out1, float* out2, float* out3,
        int tokenCount, int threads, GemmPrologue prologue = default)
    {
        var k = checked((int)w0.Ne0);
        var m0 = checked((int)w0.Ne1);
        var m1 = checked((int)w1.Ne1);
        var m2 = checked((int)w2.Ne1);
        var m3 = checked((int)w3.Ne1);

        if (tokenCount >= PackedGemm.MinTokens && PackedGemm.Supports(w0.Type, k) && PackedGemm.Supports(w1.Type, k))
        {
            // The two large matrices share one job. The small ones join it when their type permits.
            if (PackedGemm.Supports(w2.Type, k) && PackedGemm.Supports(w3.Type, k)
                && PackedGemm.TryRun([GemmProjection.From(w0, out0), GemmProjection.From(w1, out1), GemmProjection.From(w2, out2), GemmProjection.From(w3, out3)], xBatch, k, tokenCount, threads, prologue: prologue))
                return;
            if (PackedGemm.TryRun([GemmProjection.From(w0, out0), GemmProjection.From(w1, out1)], xBatch, k, tokenCount, threads, prologue: prologue))
            {
                MatMul(w2, xBatch, out2, tokenCount, threads);
                MatMul(w3, xBatch, out3, tokenCount, threads);
                return;
            }
        }
        prologue.RunAll(xBatch, k, tokenCount, threads);

        var needsQ8K = NeedsQ8K(w0.Type, k) || NeedsQ8K(w1.Type, k) || NeedsQ8K(w2.Type, k) || NeedsQ8K(w3.Type, k);
        var needsQ81 = NeedsQ80(w0.Type, k) || NeedsQ80(w1.Type, k) || NeedsQ80(w2.Type, k) || NeedsQ80(w3.Type, k);
        var blocksPerTokK = k / 256;
        var blocksPerTok0 = k / 32;

        var pool = CpuWorkerPool.Shared;
        if (!pool.TryAcquire())
        {
            MatMul(w0, xBatch, out0, tokenCount, threads);
            MatMul(w1, xBatch, out1, tokenCount, threads);
            MatMul(w2, xBatch, out2, tokenCount, threads);
            MatMul(w3, xBatch, out3, tokenCount, threads);
            return;
        }

        try
        {
            BlockQ8_K* q8k = null; BlockQ8_1* q81 = null; PanelQ8K_8* p8k = null; PanelQ81_8* p81 = null;
            if (tokenCount < PackedGemm.MinTokens)
            {
                if (needsQ8K) q8k = (BlockQ8_K*)pool.GetAlignedScratchA((nuint)(tokenCount * blocksPerTokK) * (nuint)sizeof(BlockQ8_K));
                if (needsQ81) q81 = (BlockQ8_1*)pool.GetAlignedScratchB((nuint)(tokenCount * blocksPerTok0) * (nuint)sizeof(BlockQ8_1));
                QuantizeSmallBatch(xBatch, q8k, q81, tokenCount, k);
            }
            else
            {
                var packK = (!NeedsQ8K(w0.Type, k) || SupportsPackedPanel(w0.Type))
                         && (!NeedsQ8K(w1.Type, k) || SupportsPackedPanel(w1.Type))
                         && (!NeedsQ8K(w2.Type, k) || SupportsPackedPanel(w2.Type))
                         && (!NeedsQ8K(w3.Type, k) || SupportsPackedPanel(w3.Type));
                var pack1 = (!NeedsQ80(w0.Type, k) || SupportsPackedPanel(w0.Type))
                         && (!NeedsQ80(w1.Type, k) || SupportsPackedPanel(w1.Type))
                         && (!NeedsQ80(w2.Type, k) || SupportsPackedPanel(w2.Type))
                         && (!NeedsQ80(w3.Type, k) || SupportsPackedPanel(w3.Type));
                AllocateQuantScratch(pool, needsQ8K, needsQ81, packK, pack1, tokenCount, blocksPerTokK, blocksPerTok0,
                    out q8k, out q81, out p8k, out p81);

                if (q8k != null || q81 != null || p8k != null || p81 != null)
                {
                    var qt = new QuantBatchTask
                    {
                        XBatch = xBatch, Q8K = q8k, Q81 = q81, P8K = p8k, P81 = p81,
                        K = k, TokenCount = tokenCount, NumTiles = tokenCount >> 3,
                        BlocksPerTokK = blocksPerTokK, BlocksPerTok0 = blocksPerTok0
                    };
                    var qThreads = (p8k != null || p81 != null) ? Math.Min(threads, Math.Max(1, tokenCount >> 3)) : Math.Min(threads, tokenCount);
                    pool.RunOwned(qThreads, &QuantBatchWorker, &qt);
                }
            }

            var totalRows = m0 + m1 + m2 + m3;
            var chunk = tokenCount < PackedGemm.MinTokens ? 32 : 16;
            var rows0 = RowsFor(w0, tokenCount);
            var rows1 = RowsFor(w1, tokenCount);
            var rows2 = RowsFor(w2, tokenCount);
            var rows3 = RowsFor(w3, tokenCount);
            var task = new FusedMatMul4Task
            {
                W0 = rows0.Ptr, Rb0 = rows0.RowBytes, T0 = rows0.Type, M0 = m0, Out0 = out0,
                W1 = rows1.Ptr, Rb1 = rows1.RowBytes, T1 = rows1.Type, M1 = m1, Out1 = out1,
                W2 = rows2.Ptr, Rb2 = rows2.RowBytes, T2 = rows2.Type, M2 = m2, Out2 = out2,
                W3 = rows3.Ptr, Rb3 = rows3.RowBytes, T3 = rows3.Type, M3 = m3, Out3 = out3,
                XBatch = xBatch, Q81 = q81, Q8K = q8k, P81 = p81, P8K = p8k, K = k, TokenCount = tokenCount,
                BlocksPerTok0 = blocksPerTok0, BlocksPerTokK = blocksPerTokK, Chunk = chunk, NextRow = 0
            };
            pool.RunOwned(Math.Min(Math.Max(1, threads), (totalRows + chunk - 1) / chunk), &FusedMatMul4Worker, &task, workSharing: true);
        }
        finally
        {
            pool.Release();
        }
    }

    // =========================================================================
    // Fused FFN Gate + Up + SwiGLU/GeGLU single-barrier projection (work-stealing + packed 1x8 + AVX2 SwiGLU!)
    // =========================================================================

    private struct FusedGateUpTask
    {
        public byte* WGate, WUp;
        public long RbGate, RbUp;
        public GgmlType TGate, TUp;
        public float* XBatch;
        public BlockQ8_1* Q81;
        public BlockQ8_K* Q8K;
        public PanelQ81_8* P81;
        public PanelQ8K_8* P8K;
        public float* OutAct;
        public int K;
        public int M;
        public int TokenCount;
        public int BlocksPerTok0;
        public int BlocksPerTokK;
        public int Chunk;
        public bool IsGelu;
        public long _pad0, _pad1, _pad2, _pad3, _pad4, _pad5, _pad6, _pad7;
        public int NextRow;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ApplyAct(float g, float u, bool isGelu)
    {
        if (!isGelu)
            return (g / (1f + MathF.Exp(-g))) * u;
        const float Sqrt2OverPi = 0.7978845608028654f;
        const float Coeff = 0.044715f;
        return 0.5f * g * (1f + MathF.Tanh(Sqrt2OverPi * g * (1f + Coeff * g * g))) * u;
    }

    /// <summary>Gate, up and activation of token <paramref name="t"/> of a small batch for rows [r0, r1).</summary>
    private static void ComputeGateUpTokenRows(ref FusedGateUpTask s, int t, int r0, int r1, int prefetchEnd)
    {
        var k = s.K;
        var isGelu = s.IsGelu;
        var wGate = s.WGate;
        var wUp = s.WUp;
        var rbGate = s.RbGate;
        var rbUp = s.RbUp;
        var x = s.XBatch + (long)t * k;
        var q8k = s.Q8K == null ? null : s.Q8K + (long)t * s.BlocksPerTokK;
        var q81 = s.Q81 == null ? null : s.Q81 + (long)t * s.BlocksPerTok0;
        var outAct = s.OutAct + (long)t * s.M;
        float* gBuf = stackalloc float[8];
        float* uBuf = stackalloc float[8];
        if (InterleavedMatVec.IsTagged(s.TGate))
        {
            // r0 and r1 are multiples of 8: the chunk is 32 rows and an interleaved matrix has a multiple of 8 rows.
            var lastGate = InterleavedMatVec.LastLine(wGate, rbGate, Math.Max(r1, prefetchEnd));
            var lastUp = InterleavedMatVec.LastLine(wUp, rbUp, Math.Max(r1, prefetchEnd));
            for (var r = r0; r < r1; r += InterleavedMatVec.Rows)
            {
                InterleavedMatVec.Panel(s.TGate, wGate + r * rbGate, lastGate, q81, q8k, k, gBuf);
                InterleavedMatVec.Panel(s.TUp, wUp + r * rbUp, lastUp, q81, q8k, k, uBuf);
                ApplyAct8(gBuf, uBuf, outAct + r, isGelu);
            }
            return;
        }
        if (s.TGate == s.TUp)
        {
            switch (s.TGate)
            {
                case GgmlType.Q4_K when q8k != null:
                {
                    var r = r0;
                    for (; r <= r1 - 4; r += 4)
                    {
                        GgmlQuant.MatVec4RowsQ4_K_Q8_K(wGate + r * rbGate, rbGate, q8k, k, gBuf, PrefetchOffset(rbGate, 4, r, prefetchEnd));
                        GgmlQuant.MatVec4RowsQ4_K_Q8_K(wUp + r * rbUp, rbUp, q8k, k, uBuf, PrefetchOffset(rbUp, 4, r, prefetchEnd));
                        outAct[r] = ApplyAct(gBuf[0], uBuf[0], isGelu);
                        outAct[r + 1] = ApplyAct(gBuf[1], uBuf[1], isGelu);
                        outAct[r + 2] = ApplyAct(gBuf[2], uBuf[2], isGelu);
                        outAct[r + 3] = ApplyAct(gBuf[3], uBuf[3], isGelu);
                    }
                    for (; r <= r1 - 2; r += 2)
                    {
                        GgmlQuant.MatVec2RowsQ4_K_Q8_K(wGate + r * rbGate, rbGate, q8k, k, gBuf, PrefetchOffset(rbGate, 2, r, prefetchEnd));
                        GgmlQuant.MatVec2RowsQ4_K_Q8_K(wUp + r * rbUp, rbUp, q8k, k, uBuf, PrefetchOffset(rbUp, 2, r, prefetchEnd));
                        outAct[r] = ApplyAct(gBuf[0], uBuf[0], isGelu);
                        outAct[r + 1] = ApplyAct(gBuf[1], uBuf[1], isGelu);
                    }
                    for (; r < r1; r++)
                        outAct[r] = ApplyAct(GgmlQuant.VecDotQ4_K_Q8_K((BlockQ4_K*)(wGate + r * rbGate), q8k, k), GgmlQuant.VecDotQ4_K_Q8_K((BlockQ4_K*)(wUp + r * rbUp), q8k, k), isGelu);
                    return;
                }
                case GgmlType.Q5_0 when q81 != null:
                {
                    var r = r0;
                    for (; r <= r1 - 4; r += 4)
                    {
                        GgmlQuant.MatVec4RowsQ5_0_Q8_1(wGate + r * rbGate, rbGate, q81, k, gBuf, PrefetchOffset(rbGate, 4, r, prefetchEnd));
                        GgmlQuant.MatVec4RowsQ5_0_Q8_1(wUp + r * rbUp, rbUp, q81, k, uBuf, PrefetchOffset(rbUp, 4, r, prefetchEnd));
                        outAct[r] = ApplyAct(gBuf[0], uBuf[0], isGelu);
                        outAct[r + 1] = ApplyAct(gBuf[1], uBuf[1], isGelu);
                        outAct[r + 2] = ApplyAct(gBuf[2], uBuf[2], isGelu);
                        outAct[r + 3] = ApplyAct(gBuf[3], uBuf[3], isGelu);
                    }
                    for (; r < r1; r++)
                        outAct[r] = ApplyAct(GgmlQuant.VecDotQ5_0_Q8_1((BlockQ5_0*)(wGate + r * rbGate), q81, k), GgmlQuant.VecDotQ5_0_Q8_1((BlockQ5_0*)(wUp + r * rbUp), q81, k), isGelu);
                    return;
                }
                case GgmlType.Q8_0 when q81 != null:
                {
                    var r = r0;
                    for (; r <= r1 - 4; r += 4)
                    {
                        GgmlQuant.MatVec4RowsQ8_0_Q8_1(wGate + r * rbGate, rbGate, q81, k, gBuf, PrefetchOffset(rbGate, 4, r, prefetchEnd));
                        GgmlQuant.MatVec4RowsQ8_0_Q8_1(wUp + r * rbUp, rbUp, q81, k, uBuf, PrefetchOffset(rbUp, 4, r, prefetchEnd));
                        outAct[r] = ApplyAct(gBuf[0], uBuf[0], isGelu);
                        outAct[r + 1] = ApplyAct(gBuf[1], uBuf[1], isGelu);
                        outAct[r + 2] = ApplyAct(gBuf[2], uBuf[2], isGelu);
                        outAct[r + 3] = ApplyAct(gBuf[3], uBuf[3], isGelu);
                    }
                    for (; r < r1; r++)
                        outAct[r] = ApplyAct(GgmlQuant.VecDotQ8_0_Q8_1((BlockQ8_0*)(wGate + r * rbGate), q81, k), GgmlQuant.VecDotQ8_0_Q8_1((BlockQ8_0*)(wUp + r * rbUp), q81, k), isGelu);
                    return;
                }
                case GgmlType.Q6_K when q8k != null:
                {
                    var r = r0;
                    for (; r <= r1 - 2; r += 2)
                    {
                        GgmlQuant.MatVec2RowsQ6_K_Q8_K(wGate + r * rbGate, rbGate, q8k, k, gBuf, PrefetchOffset(rbGate, 2, r, prefetchEnd));
                        GgmlQuant.MatVec2RowsQ6_K_Q8_K(wUp + r * rbUp, rbUp, q8k, k, uBuf, PrefetchOffset(rbUp, 2, r, prefetchEnd));
                        outAct[r] = ApplyAct(gBuf[0], uBuf[0], isGelu);
                        outAct[r + 1] = ApplyAct(gBuf[1], uBuf[1], isGelu);
                    }
                    for (; r < r1; r++)
                        outAct[r] = ApplyAct(GgmlQuant.VecDotQ6_K_Q8_K((BlockQ6_K*)(wGate + r * rbGate), q8k, k), GgmlQuant.VecDotQ6_K_Q8_K((BlockQ6_K*)(wUp + r * rbUp), q8k, k), isGelu);
                    return;
                }
            }
        }

        for (var r = r0; r < r1; r++)
        {
            var g = GgmlQuant.VecDot(s.TGate, wGate + r * rbGate, x, null, q8k, k);
            var u = GgmlQuant.VecDot(s.TUp, wUp + r * rbUp, x, null, q8k, k);
            outAct[r] = ApplyAct(g, u, isGelu);
        }
    }

    private static void ComputeFusedGateUpRange(ref FusedGateUpTask s, int r0, int r1)
    {
        if (s.TokenCount < PackedGemm.MinTokens)
        {
            var group = s.TokenCount == 1 ? r1 - r0 : SmallBatchRowGroup;
            for (var r = r0; r < r1; r += group)
                for (var t = 0; t < s.TokenCount; t++)
                    ComputeGateUpTokenRows(ref s, t, r, Math.Min(r1, r + group), prefetchEnd: t == 0 ? r1 : 0);
            return;
        }

        var k = s.K;
        var isGelu = s.IsGelu;
        var wGate = s.WGate;
        var wUp = s.WUp;
        var rbGate = s.RbGate;
        var rbUp = s.RbUp;

        // Batched prefill fused Gate + Up + AVX2 SwiGLU + 4x8 transposed stores!
        var nTok = s.TokenCount;
        var m = s.M;
        var outB = s.OutAct;
        var numTiles = nTok >> 3;
        var tailStart = numTiles << 3;
        float* gTmp = stackalloc float[8];
        float* uTmp = stackalloc float[8];
        float* actBuf = stackalloc float[32];

        if (s.TGate == s.TUp)
        {
            switch (s.TGate)
            {
                case GgmlType.Q4_K when s.P8K != null:
                    for (var tile = 0; tile < numTiles; tile++)
                    {
                        var panel = s.P8K + (long)tile * s.BlocksPerTokK;
                        var outBase = outB + (long)(tile << 3) * m;
                        var r = r0;
                        for (; r <= r1 - 4; r += 4)
                        {
                            for (var j = 0; j < 4; j++)
                            {
                                GgmlQuant.MatMul1x8Q4_K_Packed((BlockQ4_K*)(wGate + (r + j) * rbGate), panel, k, gTmp);
                                GgmlQuant.MatMul1x8Q4_K_Packed((BlockQ4_K*)(wUp + (r + j) * rbUp), panel, k, uTmp);
                                ApplyAct8(gTmp, uTmp, actBuf + j * 8, isGelu);
                            }
                            Store4x8Transposed(actBuf, outBase, m, r, null);
                        }
                        for (; r < r1; r++)
                        {
                            GgmlQuant.MatMul1x8Q4_K_Packed((BlockQ4_K*)(wGate + r * rbGate), panel, k, gTmp);
                            GgmlQuant.MatMul1x8Q4_K_Packed((BlockQ4_K*)(wUp + r * rbUp), panel, k, uTmp);
                            ApplyAct8(gTmp, uTmp, actBuf, isGelu);
                            var o = outBase + r;
                            for (var j = 0; j < 8; j++) o[(long)j * m] = actBuf[j];
                        }
                    }
                    if (tailStart < nTok && s.Q8K != null)
                    {
                        for (var t = tailStart; t < nTok; t++)
                        {
                            var qt = s.Q8K + (long)(t - tailStart) * s.BlocksPerTokK;
                            var outBase = outB + (long)t * m;
                            for (var r = r0; r < r1; r++)
                                outBase[r] = ApplyAct(GgmlQuant.VecDotQ4_K_Q8_K((BlockQ4_K*)(wGate + r * rbGate), qt, k), GgmlQuant.VecDotQ4_K_Q8_K((BlockQ4_K*)(wUp + r * rbUp), qt, k), isGelu);
                        }
                    }
                    return;

                case GgmlType.Q5_0 when s.P81 != null:
                    for (var tile = 0; tile < numTiles; tile++)
                    {
                        var panel = s.P81 + (long)tile * s.BlocksPerTok0;
                        var outBase = outB + (long)(tile << 3) * m;
                        var r = r0;
                        for (; r <= r1 - 4; r += 4)
                        {
                            for (var j = 0; j < 4; j++)
                            {
                                GgmlQuant.MatMul1x8Q5_0_Packed((BlockQ5_0*)(wGate + (r + j) * rbGate), panel, k, gTmp);
                                GgmlQuant.MatMul1x8Q5_0_Packed((BlockQ5_0*)(wUp + (r + j) * rbUp), panel, k, uTmp);
                                ApplyAct8(gTmp, uTmp, actBuf + j * 8, isGelu);
                            }
                            Store4x8Transposed(actBuf, outBase, m, r, null);
                        }
                        for (; r < r1; r++)
                        {
                            GgmlQuant.MatMul1x8Q5_0_Packed((BlockQ5_0*)(wGate + r * rbGate), panel, k, gTmp);
                            GgmlQuant.MatMul1x8Q5_0_Packed((BlockQ5_0*)(wUp + r * rbUp), panel, k, uTmp);
                            ApplyAct8(gTmp, uTmp, actBuf, isGelu);
                            var o = outBase + r;
                            for (var j = 0; j < 8; j++) o[(long)j * m] = actBuf[j];
                        }
                    }
                    if (tailStart < nTok && s.Q81 != null)
                    {
                        for (var t = tailStart; t < nTok; t++)
                        {
                            var qt = s.Q81 + (long)(t - tailStart) * s.BlocksPerTok0;
                            var outBase = outB + (long)t * m;
                            for (var r = r0; r < r1; r++)
                                outBase[r] = ApplyAct(GgmlQuant.VecDotQ5_0_Q8_1((BlockQ5_0*)(wGate + r * rbGate), qt, k), GgmlQuant.VecDotQ5_0_Q8_1((BlockQ5_0*)(wUp + r * rbUp), qt, k), isGelu);
                        }
                    }
                    return;

                case GgmlType.Q8_0 when s.P81 != null:
                    for (var tile = 0; tile < numTiles; tile++)
                    {
                        var panel = s.P81 + (long)tile * s.BlocksPerTok0;
                        var outBase = outB + (long)(tile << 3) * m;
                        var r = r0;
                        for (; r <= r1 - 4; r += 4)
                        {
                            for (var j = 0; j < 4; j++)
                            {
                                GgmlQuant.MatMul1x8Q8_0_Packed((BlockQ8_0*)(wGate + (r + j) * rbGate), panel, k, gTmp);
                                GgmlQuant.MatMul1x8Q8_0_Packed((BlockQ8_0*)(wUp + (r + j) * rbUp), panel, k, uTmp);
                                ApplyAct8(gTmp, uTmp, actBuf + j * 8, isGelu);
                            }
                            Store4x8Transposed(actBuf, outBase, m, r, null);
                        }
                        for (; r < r1; r++)
                        {
                            GgmlQuant.MatMul1x8Q8_0_Packed((BlockQ8_0*)(wGate + r * rbGate), panel, k, gTmp);
                            GgmlQuant.MatMul1x8Q8_0_Packed((BlockQ8_0*)(wUp + r * rbUp), panel, k, uTmp);
                            ApplyAct8(gTmp, uTmp, actBuf, isGelu);
                            var o = outBase + r;
                            for (var j = 0; j < 8; j++) o[(long)j * m] = actBuf[j];
                        }
                    }
                    if (tailStart < nTok && s.Q81 != null)
                    {
                        for (var t = tailStart; t < nTok; t++)
                        {
                            var qt = s.Q81 + (long)(t - tailStart) * s.BlocksPerTok0;
                            var outBase = outB + (long)t * m;
                            for (var r = r0; r < r1; r++)
                                outBase[r] = ApplyAct(GgmlQuant.VecDotQ8_0_Q8_1((BlockQ8_0*)(wGate + r * rbGate), qt, k), GgmlQuant.VecDotQ8_0_Q8_1((BlockQ8_0*)(wUp + r * rbUp), qt, k), isGelu);
                        }
                    }
                    return;

                case GgmlType.Q5_K when s.P8K != null:
                    for (var tile = 0; tile < numTiles; tile++)
                    {
                        var panel = s.P8K + (long)tile * s.BlocksPerTokK;
                        var outBase = outB + (long)(tile << 3) * m;
                        var r = r0;
                        for (; r <= r1 - 4; r += 4)
                        {
                            for (var j = 0; j < 4; j++)
                            {
                                GgmlQuant.MatMul1x8Q5_K_Packed((BlockQ5_K*)(wGate + (r + j) * rbGate), panel, k, gTmp);
                                GgmlQuant.MatMul1x8Q5_K_Packed((BlockQ5_K*)(wUp + (r + j) * rbUp), panel, k, uTmp);
                                ApplyAct8(gTmp, uTmp, actBuf + j * 8, isGelu);
                            }
                            Store4x8Transposed(actBuf, outBase, m, r, null);
                        }
                        for (; r < r1; r++)
                        {
                            GgmlQuant.MatMul1x8Q5_K_Packed((BlockQ5_K*)(wGate + r * rbGate), panel, k, gTmp);
                            GgmlQuant.MatMul1x8Q5_K_Packed((BlockQ5_K*)(wUp + r * rbUp), panel, k, uTmp);
                            ApplyAct8(gTmp, uTmp, actBuf, isGelu);
                            var o = outBase + r;
                            for (var j = 0; j < 8; j++) o[(long)j * m] = actBuf[j];
                        }
                    }
                    if (tailStart < nTok && s.Q8K != null)
                    {
                        for (var t = tailStart; t < nTok; t++)
                        {
                            var qt = s.Q8K + (long)(t - tailStart) * s.BlocksPerTokK;
                            var outBase = outB + (long)t * m;
                            for (var r = r0; r < r1; r++)
                                outBase[r] = ApplyAct(GgmlQuant.VecDotQ5_K_Q8_K((BlockQ5_K*)(wGate + r * rbGate), qt, k), GgmlQuant.VecDotQ5_K_Q8_K((BlockQ5_K*)(wUp + r * rbUp), qt, k), isGelu);
                        }
                    }
                    return;

                case GgmlType.Q6_K when s.P8K != null:
                    for (var tile = 0; tile < numTiles; tile++)
                    {
                        var panel = s.P8K + (long)tile * s.BlocksPerTokK;
                        var outBase = outB + (long)(tile << 3) * m;
                        var r = r0;
                        for (; r <= r1 - 4; r += 4)
                        {
                            for (var j = 0; j < 4; j++)
                            {
                                GgmlQuant.MatMul1x8Q6_K_Packed((BlockQ6_K*)(wGate + (r + j) * rbGate), panel, k, gTmp);
                                GgmlQuant.MatMul1x8Q6_K_Packed((BlockQ6_K*)(wUp + (r + j) * rbUp), panel, k, uTmp);
                                ApplyAct8(gTmp, uTmp, actBuf + j * 8, isGelu);
                            }
                            Store4x8Transposed(actBuf, outBase, m, r, null);
                        }
                        for (; r < r1; r++)
                        {
                            GgmlQuant.MatMul1x8Q6_K_Packed((BlockQ6_K*)(wGate + r * rbGate), panel, k, gTmp);
                            GgmlQuant.MatMul1x8Q6_K_Packed((BlockQ6_K*)(wUp + r * rbUp), panel, k, uTmp);
                            ApplyAct8(gTmp, uTmp, actBuf, isGelu);
                            var o = outBase + r;
                            for (var j = 0; j < 8; j++) o[(long)j * m] = actBuf[j];
                        }
                    }
                    if (tailStart < nTok && s.Q8K != null)
                    {
                        for (var t = tailStart; t < nTok; t++)
                        {
                            var qt = s.Q8K + (long)(t - tailStart) * s.BlocksPerTokK;
                            var outBase = outB + (long)t * m;
                            for (var r = r0; r < r1; r++)
                                outBase[r] = ApplyAct(GgmlQuant.VecDotQ6_K_Q8_K((BlockQ6_K*)(wGate + r * rbGate), qt, k), GgmlQuant.VecDotQ6_K_Q8_K((BlockQ6_K*)(wUp + r * rbUp), qt, k), isGelu);
                        }
                    }
                    return;

                case GgmlType.Q4_K when s.Q8K != null:
                    for (var t = 0; t < nTok; t++)
                    {
                        var qt = s.Q8K + (long)t * s.BlocksPerTokK;
                        var outBase = outB + (long)t * m;
                        for (var r = r0; r < r1; r++)
                            outBase[r] = ApplyAct(GgmlQuant.VecDotQ4_K_Q8_K((BlockQ4_K*)(wGate + r * rbGate), qt, k), GgmlQuant.VecDotQ4_K_Q8_K((BlockQ4_K*)(wUp + r * rbUp), qt, k), isGelu);
                    }
                    return;

                case GgmlType.Q5_0 when s.Q81 != null:
                    for (var t = 0; t < nTok; t++)
                    {
                        var qt = s.Q81 + (long)t * s.BlocksPerTok0;
                        var outBase = outB + (long)t * m;
                        for (var r = r0; r < r1; r++)
                            outBase[r] = ApplyAct(GgmlQuant.VecDotQ5_0_Q8_1((BlockQ5_0*)(wGate + r * rbGate), qt, k), GgmlQuant.VecDotQ5_0_Q8_1((BlockQ5_0*)(wUp + r * rbUp), qt, k), isGelu);
                    }
                    return;

                case GgmlType.Q8_0 when s.Q81 != null:
                    for (var t = 0; t < nTok; t++)
                    {
                        var qt = s.Q81 + (long)t * s.BlocksPerTok0;
                        var outBase = outB + (long)t * m;
                        for (var r = r0; r < r1; r++)
                            outBase[r] = ApplyAct(GgmlQuant.VecDotQ8_0_Q8_1((BlockQ8_0*)(wGate + r * rbGate), qt, k), GgmlQuant.VecDotQ8_0_Q8_1((BlockQ8_0*)(wUp + r * rbUp), qt, k), isGelu);
                    }
                    return;

                case GgmlType.Q6_K when s.Q8K != null:
                    for (var t = 0; t < nTok; t++)
                    {
                        var qt = s.Q8K + (long)t * s.BlocksPerTokK;
                        var outBase = outB + (long)t * m;
                        for (var r = r0; r < r1; r++)
                            outBase[r] = ApplyAct(GgmlQuant.VecDotQ6_K_Q8_K((BlockQ6_K*)(wGate + r * rbGate), qt, k), GgmlQuant.VecDotQ6_K_Q8_K((BlockQ6_K*)(wUp + r * rbUp), qt, k), isGelu);
                    }
                    return;
            }
        }

        for (var r = r0; r < r1; r++)
        {
            var gRow = wGate + r * rbGate;
            var uRow = wUp + r * rbUp;
            for (var t = 0; t < nTok; t++)
            {
                var xt = s.XBatch + (long)t * k;
                var qt8k = s.Q8K != null ? s.Q8K + (long)t * s.BlocksPerTokK : null;
                var g = GgmlQuant.VecDot(s.TGate, gRow, xt, null, qt8k, k);
                var u = GgmlQuant.VecDot(s.TUp, uRow, xt, null, qt8k, k);
                outB[(long)t * m + r] = ApplyAct(g, u, isGelu);
            }
        }
    }

    private static void FusedGateUpWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(FusedGateUpTask*)state;
        var chunk = s.Chunk;
        var m = s.M;
        while (true)
        {
            var r0 = Interlocked.Add(ref s.NextRow, chunk) - chunk;
            if (r0 >= m) return;
            var r1 = Math.Min(m, r0 + chunk);
            ComputeFusedGateUpRange(ref s, r0, r1);
        }
    }

    /// <summary>Fused single-barrier FFN Gate + Up + SwiGLU/GeGLU computation: outAct = act(Gate*x) * (Up*x).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MatMulFusedGateUpAct(
        GgufTensorInfo wGate, GgufTensorInfo wUp,
        float* xBatch, float* outAct,
        int tokenCount, bool isGelu, int threads) =>
        MatMulFusedGateUpAct(wGate, wUp, xBatch, outAct, tokenCount, isGelu, threads, default);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMulFusedGateUpAct(
        GgufTensorInfo wGate, GgufTensorInfo wUp,
        float* xBatch, float* outAct,
        int tokenCount, bool isGelu, int threads, GemmPrologue prologue)
    {
        var k = checked((int)wGate.Ne0);
        var m = checked((int)wGate.Ne1);
        if (PackedGemm.TryRun([GemmProjection.From(wGate, outAct), GemmProjection.From(wUp, null)], xBatch, k, tokenCount, threads, isGelu ? GemmActivation.GeGlu : GemmActivation.SwiGlu, prologue))
            return;
        prologue.RunAll(xBatch, k, tokenCount, threads);
        var needsQ8K = NeedsQ8K(wGate.Type, k) || NeedsQ8K(wUp.Type, k);
        var needsQ81 = NeedsQ80(wGate.Type, k) || NeedsQ80(wUp.Type, k);
        var blocksPerTokK = k / 256;
        var blocksPerTok0 = k / 32;

        var pool = CpuWorkerPool.Shared;
        if (!pool.TryAcquire())
        {
            var gTmp = ArrayPool<float>.Shared.Rent(tokenCount * m);
            var uTmp = ArrayPool<float>.Shared.Rent(tokenCount * m);
            try
            {
                fixed (float* pG = gTmp)
                fixed (float* pU = uTmp)
                {
                    MatMul(wGate, xBatch, pG, tokenCount, threads);
                    MatMul(wUp, xBatch, pU, tokenCount, threads);
                    if (isGelu) GeGlu(pG, pU, outAct, tokenCount * m);
                    else SwiGlu(pG, pU, outAct, tokenCount * m);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(gTmp);
                ArrayPool<float>.Shared.Return(uTmp);
            }
            return;
        }

        try
        {
            BlockQ8_K* q8k = null; BlockQ8_1* q81 = null; PanelQ8K_8* p8k = null; PanelQ81_8* p81 = null;
            if (tokenCount < PackedGemm.MinTokens)
            {
                if (needsQ8K) q8k = (BlockQ8_K*)pool.GetAlignedScratchA((nuint)(tokenCount * blocksPerTokK) * (nuint)sizeof(BlockQ8_K));
                if (needsQ81) q81 = (BlockQ8_1*)pool.GetAlignedScratchB((nuint)(tokenCount * blocksPerTok0) * (nuint)sizeof(BlockQ8_1));
                QuantizeSmallBatch(xBatch, q8k, q81, tokenCount, k);
            }
            else
            {
                var sameAndPack = wGate.Type == wUp.Type && SupportsPackedPanel(wGate.Type);
                AllocateQuantScratch(pool, needsQ8K, needsQ81, sameAndPack, sameAndPack, tokenCount, blocksPerTokK, blocksPerTok0,
                    out q8k, out q81, out p8k, out p81);

                if (q8k != null || q81 != null || p8k != null || p81 != null)
                {
                    var qt = new QuantBatchTask
                    {
                        XBatch = xBatch, Q8K = q8k, Q81 = q81, P8K = p8k, P81 = p81,
                        K = k, TokenCount = tokenCount, NumTiles = tokenCount >> 3,
                        BlocksPerTokK = blocksPerTokK, BlocksPerTok0 = blocksPerTok0
                    };
                    var qThreads = (p8k != null || p81 != null) ? Math.Min(threads, Math.Max(1, tokenCount >> 3)) : Math.Min(threads, tokenCount);
                    pool.RunOwned(qThreads, &QuantBatchWorker, &qt);
                }
            }

            var chunk = tokenCount < PackedGemm.MinTokens ? 32 : 16;
            // The worker reads both matrices in the same layout.
            var interleaved = tokenCount < PackedGemm.MinTokens && HasInterleaved(wGate) && HasInterleaved(wUp);
            var rowsGate = new WeightRows(wGate, interleaved);
            var rowsUp = new WeightRows(wUp, interleaved);
            var task = new FusedGateUpTask
            {
                WGate = rowsGate.Ptr, RbGate = rowsGate.RowBytes, TGate = rowsGate.Type,
                WUp = rowsUp.Ptr, RbUp = rowsUp.RowBytes, TUp = rowsUp.Type,
                XBatch = xBatch, Q81 = q81, Q8K = q8k, P81 = p81, P8K = p8k, OutAct = outAct,
                K = k, M = m, TokenCount = tokenCount,
                BlocksPerTok0 = blocksPerTok0, BlocksPerTokK = blocksPerTokK,
                Chunk = chunk, IsGelu = isGelu, NextRow = 0
            };
            pool.RunOwned(Math.Min(Math.Max(1, threads), (m + chunk - 1) / chunk), &FusedGateUpWorker, &task, workSharing: true);
        }
        finally
        {
            pool.Release();
        }
    }

    // =========================================================================
    // Elementwise & Normalization Operators
    // =========================================================================

    /// <summary>RMSNorm: dst[i] = (src[i] / sqrt(mean(src^2) + eps)) * (weight ? weight[i] : 1).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RmsNorm(float* src, float* weight, float* dst, int n, float eps)
    {
        var ss = GgmlQuant.VecDotF32(src, src, n);
        var scale = 1f / MathF.Sqrt(ss / n + eps);

        var i = 0;
        if (Avx.IsSupported && n >= 8)
        {
            var vScale = Vector256.Create(scale);
            if (weight != null)
            {
                for (; i <= n - 8; i += 8)
                    Avx.Store(dst + i, Avx.Multiply(Avx.Multiply(Avx.LoadVector256(src + i), vScale), Avx.LoadVector256(weight + i)));
            }
            else
            {
                for (; i <= n - 8; i += 8)
                    Avx.Store(dst + i, Avx.Multiply(Avx.LoadVector256(src + i), vScale));
            }
        }
        if (weight != null)
        {
            for (; i < n; i++) dst[i] = src[i] * scale * weight[i];
        }
        else
        {
            for (; i < n; i++) dst[i] = src[i] * scale;
        }
    }

    /// <summary>L2Norm (used by Qwen3.5 Gated DeltaNet): vec[i] *= 1 / sqrt(sum(vec^2) + eps).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void L2NormInPlace(float* vec, int n, float eps)
    {
        var ss = GgmlQuant.VecDotF32(vec, vec, n);
        var scale = 1f / MathF.Sqrt(ss + eps);
        ScaleInPlace(vec, n, scale);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ScaleInPlace(float* vec, int n, float scale)
    {
        var i = 0;
        if (Avx.IsSupported && n >= 8)
        {
            var vs = Vector256.Create(scale);
            for (; i <= n - 8; i += 8)
                Avx.Store(vec + i, Avx.Multiply(Avx.LoadVector256(vec + i), vs));
        }
        for (; i < n; i++) vec[i] *= scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void AddInPlace(float* dst, float* src, int n)
    {
        var i = 0;
        if (Avx.IsSupported && n >= 8)
        {
            for (; i <= n - 8; i += 8)
                Avx.Store(dst + i, Avx.Add(Avx.LoadVector256(dst + i), Avx.LoadVector256(src + i)));
        }
        for (; i < n; i++) dst[i] += src[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MulInPlace(float* dst, float* src, int n)
    {
        var i = 0;
        if (Avx.IsSupported && n >= 8)
        {
            for (; i <= n - 8; i += 8)
                Avx.Store(dst + i, Avx.Multiply(Avx.LoadVector256(dst + i), Avx.LoadVector256(src + i)));
        }
        for (; i < n; i++) dst[i] *= src[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MulAddInPlace(float* dst, float* src, float scalar, int n)
    {
        var i = 0;
        if (Fma.IsSupported && n >= 8)
        {
            var vs = Vector256.Create(scalar);
            for (; i <= n - 8; i += 8)
                Avx.Store(dst + i, Fma.MultiplyAdd(Avx.LoadVector256(src + i), vs, Avx.LoadVector256(dst + i)));
        }
        for (; i < n; i++) dst[i] += src[i] * scalar;
    }

    /// <summary>SwiGLU: dst[i] = SiLU(gate[i]) * up[i].</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SwiGlu(float* gate, float* up, float* dst, int n)
    {
        var i = 0;
        if (Avx2.IsSupported && Fma.IsSupported && n >= 8)
        {
            var vOne = Vector256.Create(1f);
            var vNegZero = Vector256.Create(-0.0f);
            for (; i <= n - 8; i += 8)
            {
                var g = Avx.LoadVector256(gate + i);
                var u = Avx.LoadVector256(up + i);
                var silu = Avx.Divide(g, Avx.Add(vOne, GgmlQuant.FastExp256(Avx.Xor(g, vNegZero))));
                Avx.Store(dst + i, Avx.Multiply(silu, u));
            }
        }
        for (; i < n; i++)
        {
            var g = gate[i];
            dst[i] = (g / (1f + MathF.Exp(-g))) * up[i];
        }
    }

    /// <summary>GeGLU (tanh approximation matching ggml_gelu): dst[i] = GELU(gate[i]) * up[i].</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GeGlu(float* gate, float* up, float* dst, int n)
    {
        const float Sqrt2OverPi = 0.7978845608028654f;
        const float Coeff = 0.044715f;
        for (var i = 0; i < n; i++)
        {
            var x = gate[i];
            var gelu = 0.5f * x * (1f + MathF.Tanh(Sqrt2OverPi * x * (1f + Coeff * x * x)));
            dst[i] = gelu * up[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GeluInPlace(float* data, int n)
    {
        const float Sqrt2OverPi = 0.7978845608028654f;
        const float Coeff = 0.044715f;
        for (var i = 0; i < n; i++)
        {
            var x = data[i];
            data[i] = 0.5f * x * (1f + MathF.Tanh(Sqrt2OverPi * x * (1f + Coeff * x * x)));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SiluInPlace(float* data, int n)
    {
        var i = 0;
        if (Avx2.IsSupported && Fma.IsSupported && n >= 8)
        {
            var vOne = Vector256.Create(1f);
            var vNegZero = Vector256.Create(-0.0f);
            for (; i <= n - 8; i += 8)
            {
                var x = Avx.LoadVector256(data + i);
                Avx.Store(data + i, Avx.Divide(x, Avx.Add(vOne, GgmlQuant.FastExp256(Avx.Xor(x, vNegZero)))));
            }
        }
        for (; i < n; i++)
        {
            var x = data[i];
            data[i] = x / (1f + MathF.Exp(-x));
        }
    }

    /// <summary>AVX2+FMA sigmoid output gating: dst[i] *= sigmoid(gate[i]).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void SigmoidMulInPlace(float* dst, float* gate, int n)
    {
        var i = 0;
        if (Avx2.IsSupported && Fma.IsSupported && n >= 8)
        {
            var vOne = Vector256.Create(1f);
            var vNegZero = Vector256.Create(-0.0f);
            for (; i <= n - 8; i += 8)
            {
                var g = Avx.LoadVector256(gate + i);
                var sig = Avx.Divide(vOne, Avx.Add(vOne, GgmlQuant.FastExp256(Avx.Xor(g, vNegZero))));
                Avx.Store(dst + i, Avx.Multiply(Avx.LoadVector256(dst + i), sig));
            }
        }
        for (; i < n; i++)
            dst[i] *= 1f / (1f + MathF.Exp(-gate[i]));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Softplus(float x) => x > 20f ? x : MathF.Log(1f + MathF.Exp(x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ApplyRoPEWithTables(float* data, int nHeads, int headDim, int half, RopeMode mode, float* cosBuf, float* sinBuf)
    {
        if (mode == RopeMode.Normal)
        {
            if (Avx.IsSupported && Fma.IsSupported && half >= 4)
            {
                for (var h = 0; h < nHeads; h++)
                {
                    var p = data + h * headDim;
                    var i = 0;
                    for (; i <= half - 4; i += 4)
                    {
                        var x = Avx.LoadVector256(p + 2 * i);
                        var xSwap = Avx.Permute(x, 0xB1);
                        var c4 = Sse.LoadVector128(cosBuf + i);
                        var s4 = Sse.LoadVector128(sinBuf + i);
                        var cDup = Vector256.Create(Sse.UnpackLow(c4, c4), Sse.UnpackHigh(c4, c4));
                        var sDup = Vector256.Create(Sse.UnpackLow(s4, s4), Sse.UnpackHigh(s4, s4));
                        // Even lanes: x0*c - y0*s; Odd lanes: y0*c + x0*s
                        Avx.Store(p + 2 * i, Fma.MultiplyAddSubtract(x, cDup, Avx.Multiply(xSwap, sDup)));
                    }
                    for (; i < half; i++)
                    {
                        var x0 = p[2 * i];
                        var x1 = p[2 * i + 1];
                        var c = cosBuf[i];
                        var s = sinBuf[i];
                        p[2 * i] = x0 * c - x1 * s;
                        p[2 * i + 1] = x0 * s + x1 * c;
                    }
                }
            }
            else
            {
                for (var h = 0; h < nHeads; h++)
                {
                    var p = data + h * headDim;
                    for (var i = 0; i < half; i++)
                    {
                        var x0 = p[2 * i];
                        var x1 = p[2 * i + 1];
                        var c = cosBuf[i];
                        var s = sinBuf[i];
                        p[2 * i] = x0 * c - x1 * s;
                        p[2 * i + 1] = x0 * s + x1 * c;
                    }
                }
            }
        }
        else if (Avx.IsSupported && Fma.IsSupported && half >= 8)
        {
            for (var h = 0; h < nHeads; h++)
            {
                var p = data + h * headDim;
                var i = 0;
                for (; i <= half - 8; i += 8)
                {
                    var x0 = Avx.LoadVector256(p + i);
                    var x1 = Avx.LoadVector256(p + i + half);
                    var c = Avx.LoadVector256(cosBuf + i);
                    var s = Avx.LoadVector256(sinBuf + i);
                    Avx.Store(p + i, Fma.MultiplySubtract(x0, c, Avx.Multiply(x1, s)));
                    Avx.Store(p + i + half, Fma.MultiplyAdd(x0, s, Avx.Multiply(x1, c)));
                }
                for (; i < half; i++)
                {
                    var x0 = p[i];
                    var x1 = p[i + half];
                    var c = cosBuf[i];
                    var s = sinBuf[i];
                    p[i] = x0 * c - x1 * s;
                    p[i + half] = x0 * s + x1 * c;
                }
            }
        }
        else
        {
            for (var h = 0; h < nHeads; h++)
            {
                var p = data + h * headDim;
                for (var i = 0; i < half; i++)
                {
                    var x0 = p[i];
                    var x1 = p[i + half];
                    var c = cosBuf[i];
                    var s = sinBuf[i];
                    p[i] = x0 * c - x1 * s;
                    p[i + half] = x0 * s + x1 * c;
                }
            }
        }
    }

    /// <summary>Apply RoPE in-place to <paramref name="nHeads"/> heads of dimension <paramref name="headDim"/> at position <paramref name="pos"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyRoPE(
        float* data,
        int nHeads,
        int headDim,
        int rotDim,
        int pos,
        float freqBase,
        RopeMode mode,
        float* freqFactors = null)
    {
        var half = rotDim / 2;
        var thetaScale = MathF.Pow(freqBase, -2f / rotDim);
        var theta = (float)pos;

        float* cosBuf = stackalloc float[half];
        float* sinBuf = stackalloc float[half];
        var invFreq = 1.0f;
        for (var i = 0; i < half; i++)
        {
            var f = freqFactors != null ? invFreq / freqFactors[i] : invFreq;
            (sinBuf[i], cosBuf[i]) = MathF.SinCos(theta * f);
            invFreq *= thetaScale;
        }
        ApplyRoPEWithTables(data, nHeads, headDim, half, mode, cosBuf, sinBuf);
    }

    private struct BatchNormTask
    {
        public float* X;
        public float* Proj;
        public float* Weight;
        public float* Dst;
        public int NTok;
        public int Dim;
        public float Eps;
        private fixed long _pad[8];
        public int NextToken;
    }

    private static void RmsNormBatchWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(BatchNormTask*)state;
        const int Chunk = 4;
        var dim = s.Dim;
        while (true)
        {
            var t0 = Interlocked.Add(ref s.NextToken, Chunk) - Chunk;
            if (t0 >= s.NTok) return;
            for (var t = t0; t < Math.Min(s.NTok, t0 + Chunk); t++)
            {
                var off = (long)t * dim;
                if (s.Proj != null) AddInPlace(s.X + off, s.Proj + off, dim);
                if (s.Dst != null) RmsNorm(s.X + off, s.Weight, s.Dst + off, dim, s.Eps);
            }
        }
    }

    /// <summary>Parallel batch RMSNorm across prefill tokens.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void RmsNormBatch(float* src, float* weight, float* dst, int nTok, int dim, float eps, int threads)
    {
        if (nTok < 8 || threads <= 1)
        {
            for (var t = 0; t < nTok; t++)
                RmsNorm(src + (long)t * dim, weight, dst + (long)t * dim, dim, eps);
            return;
        }
        var task = new BatchNormTask { X = src, Proj = null, Weight = weight, Dst = dst, NTok = nTok, Dim = dim, Eps = eps };
        CpuWorkerPool.Shared.Run(Math.Min(threads, nTok), &RmsNormBatchWorker, &task, workSharing: true);
    }

    /// <summary>Parallel fused residual-add + next RMSNorm: x[t] += proj[t]; dst[t] = RmsNorm(x[t], weight).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AddAndRmsNormBatch(float* x, float* proj, float* weight, float* dst, int nTok, int dim, float eps, int threads)
    {
        if (nTok < 8 || threads <= 1)
        {
            for (var t = 0; t < nTok; t++)
            {
                var off = (long)t * dim;
                AddInPlace(x + off, proj + off, dim);
                if (dst != null) RmsNorm(x + off, weight, dst + off, dim, eps);
            }
            return;
        }
        var task = new BatchNormTask { X = x, Proj = proj, Weight = weight, Dst = dst, NTok = nTok, Dim = dim, Eps = eps };
        CpuWorkerPool.Shared.Run(Math.Min(threads, nTok), &RmsNormBatchWorker, &task, workSharing: true);
    }

    private struct QkNormRopeKvTask
    {
        public float* Q, K, V, QNormW, KNormW, FreqFactors, CachedCos, CachedSin;
        public byte* KCache, VCache;
        public KvCacheType KvType;
        public int NTok, StartPos, NHeads, NKvHeads, HeadDim, RotDim;
        public float Eps, FreqBase, ThetaScale;
        public RopeMode Mode;
        public bool NormalizeV;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeQkNormRopeKvRange(ref QkNormRopeKvTask s, int t0, int t1)
    {
        var half = s.RotDim / 2;
        var hasCached = s.CachedCos != null && s.CachedSin != null;
        float* invFreqs = stackalloc float[hasCached ? 1 : half];
        float* cosBuf = stackalloc float[hasCached ? 1 : half];
        float* sinBuf = stackalloc float[hasCached ? 1 : half];
        if (!hasCached)
        {
            var inv = 1.0f;
            var ff = s.FreqFactors;
            for (var i = 0; i < half; i++)
            {
                invFreqs[i] = ff != null ? inv / ff[i] : inv;
                inv *= s.ThetaScale;
            }
        }

        var headDim = s.HeadDim;
        var nHeads = s.NHeads;
        var nKvHeads = s.NKvHeads;
        var qDim = nHeads * headDim;
        var kvDim = nKvHeads * headDim;

        for (var t = t0; t < t1; t++)
        {
            var pos = s.StartPos + t;
            float* cPtr, sPtr;
            if (hasCached)
            {
                var off = (long)pos * half;
                cPtr = s.CachedCos + off;
                sPtr = s.CachedSin + off;
            }
            else
            {
                var theta = (float)pos;
                for (var i = 0; i < half; i++)
                    (sinBuf[i], cosBuf[i]) = MathF.SinCos(theta * invFreqs[i]);
                cPtr = cosBuf;
                sPtr = sinBuf;
            }

            var qT = s.Q + (long)t * qDim;
            if (s.QNormW != null)
                for (var h = 0; h < nHeads; h++)
                    RmsNorm(qT + h * headDim, s.QNormW, qT + h * headDim, headDim, s.Eps);
            ApplyRoPEWithTables(qT, nHeads, headDim, half, s.Mode, cPtr, sPtr);

            var kT = s.K + (long)t * kvDim;
            var vT = s.V + (long)t * kvDim;
            if (s.KNormW != null)
                for (var h = 0; h < nKvHeads; h++)
                    RmsNorm(kT + h * headDim, s.KNormW, kT + h * headDim, headDim, s.Eps);
            if (s.NormalizeV)
                for (var h = 0; h < nKvHeads; h++)
                    RmsNorm(vT + h * headDim, null, vT + h * headDim, headDim, s.Eps);
            ApplyRoPEWithTables(kT, nKvHeads, headDim, half, s.Mode, cPtr, sPtr);

            StoreKvRow(kT, s.KCache, s.KvType, pos, kvDim);
            StoreKvRow(vT, s.VCache, s.KvType, pos, kvDim);
        }
    }

    /// <summary>
    /// Store one K or V row at position <paramref name="pos"/>. An F16 cache rounds to nearest even, as llama.cpp does.
    /// Values beyond the FP16 range saturate at 65504, so the cache never holds Inf. NaN stays NaN, as in an F32 cache.
    /// </summary>
    internal static void StoreKvRow(float* row, byte* cache, KvCacheType type, int pos, int kvDim)
    {
        var offset = (long)pos * kvDim;
        if (type == KvCacheType.F16)
        {
            var dst = (ushort*)cache + offset;
            GgmlQuant.Fp32ToFp16Bulk(row, dst, kvDim);
            GgmlQuant.SaturateFp16(dst, kvDim);
            return;
        }
        var bytes = kvDim * 4L;
        Buffer.MemoryCopy(row, (float*)cache + offset, bytes, bytes);
    }

    private static void QkNormRopeKvWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(QkNormRopeKvTask*)state;
        var per = (s.NTok + nThreads - 1) / nThreads;
        var t0 = tid * per;
        if (t0 >= s.NTok) return;
        var t1 = Math.Min(s.NTok, t0 + per);
        ComputeQkNormRopeKvRange(ref s, t0, t1);
    }

    /// <summary>Fused single-barrier QK-Norm + shared-table RoPE(Q &amp; K) + KV cache store across all tokens.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ApplyQkNormRopeAndStoreKv(
        float* q, float* k, float* v, byte* kCache, byte* vCache, KvCacheType kvType,
        float* qNormW, float* kNormW, bool normalizeV,
        int nTok, int startPos, int nHeads, int nKvHeads, int headDim, int rotDim,
        float eps, float freqBase, RopeMode mode, float* freqFactors, int threads,
        float* cachedCos = null, float* cachedSin = null)
    {
        var task = new QkNormRopeKvTask
        {
            Q = q, K = k, V = v, KCache = kCache, VCache = vCache, KvType = kvType,
            QNormW = qNormW, KNormW = kNormW, FreqFactors = freqFactors,
            CachedCos = cachedCos, CachedSin = cachedSin,
            NTok = nTok, StartPos = startPos, NHeads = nHeads, NKvHeads = nKvHeads,
            HeadDim = headDim, RotDim = rotDim, Eps = eps, FreqBase = freqBase,
            ThetaScale = cachedCos == null ? MathF.Pow(freqBase, -2f / rotDim) : 0f,
            Mode = mode, NormalizeV = normalizeV
        };
        if (nTok < 8 || threads <= 1)
            ComputeQkNormRopeKvRange(ref task, 0, nTok);
        else
            CpuWorkerPool.Shared.Run(Math.Min(threads, nTok), &QkNormRopeKvWorker, &task);
    }

    // =========================================================================
    // Attention, Softcap, ShortConv, Gated DeltaNet (2-pass AVX2 GQA + LPT work-stealing!)
    // =========================================================================

    // Longest attended range of the 2-pass kernels; the per-head score buffer is on the stack.
    private const int MaxTwoPassAttend = 2048;

    private struct GqaTask
    {
        public float* Q, AttnOut;
        public byte* KCache, VCache;
        public KvCacheType KvType;
        public int NHeads, HeadsPerKv, HeadDim, KvStride, StartPos, EndPos, UnitsPerKv, Units;
        public float Scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeGqaHead(ref GqaTask s, int h)
    {
        if (s.KvType == KvCacheType.F16)
        {
            if (CanShareKv(s.HeadDim, s.EndPos - s.StartPos)) ComputeGqaSharedKv(ref s, h, 1);
            else ComputeGqaHeadF16Streaming(ref s, h);
            return;
        }

        var headDim = s.HeadDim;
        var qh = s.Q + h * headDim;
        var kvh = h / s.HeadsPerKv;
        var outH = s.AttnOut + h * headDim;
        var kvOff = kvh * headDim;
        var kvStride = s.KvStride;
        var kCache = (float*)s.KCache;
        var vCache = (float*)s.VCache;
        var scale = s.Scale;
        var startPos = s.StartPos;
        var endPos = s.EndPos;
        var attendLen = endPos - startPos;

        // Fast 2-pass AVX2 GQA for attendLen <= 2048: zero ScaleInPlace rescales, AVX2 FastExp256 softmax, register-blocked V accumulation!
        if (attendLen <= MaxTwoPassAttend && Avx2.IsSupported && Fma.IsSupported)
        {
            float* scores = stackalloc float[attendLen];
            var maxScore = float.NegativeInfinity;
            var kBase = kCache + (long)startPos * kvStride + kvOff;
            for (var i = 0; i < attendLen; i++)
            {
                var sc = GgmlQuant.VecDotF32(qh, kBase + (long)i * kvStride, headDim) * scale;
                scores[i] = sc;
                if (sc > maxScore) maxScore = sc;
            }

            // Pass 2: vectorized AVX2 FastExp256 + sum + normalize
            var vMax = Vector256.Create(maxScore);
            var vSum = Vector256<float>.Zero;
            var idx = 0;
            for (; idx <= attendLen - 8; idx += 8)
            {
                var w = GgmlQuant.FastExp256(Avx.Subtract(Avx.LoadVector256(scores + idx), vMax));
                Avx.Store(scores + idx, w);
                vSum = Avx.Add(vSum, w);
            }
            var s128 = Sse.Add(vSum.GetLower(), Avx.ExtractVector128(vSum, 1));
            s128 = Sse.Add(s128, Sse.MoveHighToLow(s128, s128));
            var sumExp = Sse.AddScalar(s128, Sse.Shuffle(s128, s128, 0x55)).ToScalar();
            for (; idx < attendLen; idx++)
            {
                var w = MathF.Exp(scores[idx] - maxScore);
                scores[idx] = w;
                sumExp += w;
            }

            var invSum = sumExp > 0f ? 1f / sumExp : 0f;
            var vInv = Vector256.Create(invSum);
            idx = 0;
            for (; idx <= attendLen - 8; idx += 8)
                Avx.Store(scores + idx, Avx.Multiply(Avx.LoadVector256(scores + idx), vInv));
            for (; idx < attendLen; idx++)
                scores[idx] *= invSum;

            // Pass 3: register-blocked V accumulation (64 floats = 8 YMM regs at a time -> ZERO outH reloads inside t-loop!)
            var vBase = vCache + (long)startPos * kvStride + kvOff;
            var d = 0;
            for (; d <= headDim - 64; d += 64)
            {
                var a0 = Vector256<float>.Zero; var a1 = Vector256<float>.Zero;
                var a2 = Vector256<float>.Zero; var a3 = Vector256<float>.Zero;
                var a4 = Vector256<float>.Zero; var a5 = Vector256<float>.Zero;
                var a6 = Vector256<float>.Zero; var a7 = Vector256<float>.Zero;
                var vp = vBase + d;
                for (var i = 0; i < attendLen; i++, vp += kvStride)
                {
                    var w = Vector256.Create(scores[i]);
                    a0 = Fma.MultiplyAdd(Avx.LoadVector256(vp), w, a0);
                    a1 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 8), w, a1);
                    a2 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 16), w, a2);
                    a3 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 24), w, a3);
                    a4 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 32), w, a4);
                    a5 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 40), w, a5);
                    a6 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 48), w, a6);
                    a7 = Fma.MultiplyAdd(Avx.LoadVector256(vp + 56), w, a7);
                }
                Avx.Store(outH + d, a0); Avx.Store(outH + d + 8, a1);
                Avx.Store(outH + d + 16, a2); Avx.Store(outH + d + 24, a3);
                Avx.Store(outH + d + 32, a4); Avx.Store(outH + d + 40, a5);
                Avx.Store(outH + d + 48, a6); Avx.Store(outH + d + 56, a7);
            }
            if (d < headDim)
            {
                new Span<float>(outH + d, headDim - d).Clear();
                var rem = headDim - d;
                for (var i = 0; i < attendLen; i++)
                    MulAddInPlace(outH + d, vBase + (long)i * kvStride + d, scores[i], rem);
            }
            return;
        }

        // Long-context (>2048) streaming online softmax fallback
        new Span<float>(outH, headDim).Clear();
        var maxS = float.NegativeInfinity;
        var sumE = 0f;
        for (var t = startPos; t < endPos; t++)
        {
            var kt = kCache + (long)t * kvStride + kvOff;
            var score = GgmlQuant.VecDotF32(qh, kt, headDim) * scale;
            var vt = vCache + (long)t * kvStride + kvOff;

            if (score > maxS)
            {
                var rescale = maxS == float.NegativeInfinity ? 0f : MathF.Exp(maxS - score);
                ScaleInPlace(outH, headDim, rescale);
                sumE = sumE * rescale + 1f;
                maxS = score;
                AddInPlace(outH, vt, headDim);
            }
            else
            {
                var w = MathF.Exp(score - maxS);
                sumE += w;
                MulAddInPlace(outH, vt, w, headDim);
            }
        }
        if (sumE > 0f)
            ScaleInPlace(outH, headDim, 1f / sumE);
    }

    // Geometry and length limits of ComputeGqaSharedKv.
    private static bool CanShareKv(int headDim, int attendLen) =>
        attendLen <= MaxTwoPassAttend && headDim % 32 == 0 && Avx2.IsSupported && Fma.IsSupported;

    /// <summary>Online-softmax attention over FP16 rows for long ranges, unusual head sizes and CPUs without AVX2. Each row is decoded to FP32 first.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeGqaHeadF16Streaming(ref GqaTask s, int h)
    {
        var headDim = s.HeadDim;
        var qh = s.Q + (long)h * headDim;
        var outH = s.AttnOut + (long)h * headDim;
        var kvOff = (long)(h / s.HeadsPerKv) * headDim;
        var row = stackalloc float[headDim];

        new Span<float>(outH, headDim).Clear();
        var maxScore = float.NegativeInfinity;
        var sum = 0f;
        for (var t = s.StartPos; t < s.EndPos; t++)
        {
            var offset = (long)t * s.KvStride + kvOff;
            GgmlQuant.Fp16ToFp32Bulk((ushort*)s.KCache + offset, row, headDim);
            var score = GgmlQuant.VecDotF32(qh, row, headDim) * s.Scale;
            GgmlQuant.Fp16ToFp32Bulk((ushort*)s.VCache + offset, row, headDim);
            if (score > maxScore)
            {
                var rescale = maxScore == float.NegativeInfinity ? 0f : MathF.Exp(maxScore - score);
                ScaleInPlace(outH, headDim, rescale);
                sum = sum * rescale + 1f;
                maxScore = score;
                AddInPlace(outH, row, headDim);
            }
            else
            {
                var w = MathF.Exp(score - maxScore);
                sum += w;
                MulAddInPlace(outH, row, w, headDim);
            }
        }
        if (sum > 0f)
            ScaleInPlace(outH, headDim, 1f / sum);
    }

    /// <summary>
    /// Attention for query heads that share one KV head (MEM-11/MEM-14): each K/V line is fetched once for all of them.
    /// Later positions are prefetched, because the per-position stride (up to one 4 KB page) defeats the hardware prefetcher.
    /// Results are bit-identical to <see cref="ComputeGqaHead"/>: same dot product and same per-lane accumulation order.
    /// FP16 rows are decoded once into an L1 buffer and then use the same arithmetic, thus F16 differs from F32 only by the rounding of K and V.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    private static void ComputeGqaSharedKv(ref GqaTask s, int h0, int heads)
    {
        const int PrefetchPositions = 6;
        var headDim = s.HeadDim;
        var stride = (long)s.KvStride;
        var kvOff = (long)(h0 / s.HeadsPerKv) * headDim;
        var attendLen = s.EndPos - s.StartPos;
        var first = s.StartPos * stride + kvOff;
        var q0 = s.Q + (long)h0 * headDim;
        var out0 = s.AttnOut + (long)h0 * headDim;
        float* scores = stackalloc float[attendLen * heads];

        // Pass 1: K dot products for every query head while the K row is in L1.
        if (s.KvType == KvCacheType.F16)
        {
            ScoreKeysF16((ushort*)s.KCache + first, stride, attendLen, q0, headDim, heads, s.Scale, scores);
        }
        else
        {
            var kBase = (float*)s.KCache + first;
            for (var i = 0; i < attendLen; i++)
            {
                var kp = kBase + i * stride;
                if (i + PrefetchPositions < attendLen)
                {
                    var pf = kp + PrefetchPositions * stride;
                    for (var d = 0; d < headDim; d += 16) Sse.Prefetch0(pf + d);
                }
                for (var j = 0; j < heads; j++)
                    scores[j * attendLen + i] = GgmlQuant.VecDotF32(q0 + (long)j * headDim, kp, headDim) * s.Scale;
            }
        }

        // Pass 2: softmax per head.
        for (var j = 0; j < heads; j++)
            SoftmaxInPlace(scores + j * attendLen, attendLen);

        // Pass 3: V accumulation.
        new Span<float>(out0, headDim * heads).Clear();
        if (s.KvType == KvCacheType.F16)
            AccumulateValuesF16((ushort*)s.VCache + first, stride, attendLen, scores, out0, headDim, heads);
        else
            AccumulateValuesF32((float*)s.VCache + first, stride, attendLen, scores, out0, headDim, heads);
    }

    // Positions per V block. 8 rows of one KV head stay in L1 while all their columns are read.
    private const int ValueBlock = 8;

    /// <summary>Pass 1 of <see cref="ComputeGqaSharedKv"/> for FP16 rows: each row is decoded once for all query heads.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    private static void ScoreKeysF16(ushort* keys, long stride, int positions, float* q, int headDim, int heads, float scale, float* scores)
    {
        const int PrefetchPositions = 6;
        float* row = stackalloc float[headDim];
        for (var i = 0; i < positions; i++, keys += stride)
        {
            // A prefetch past the last position is harmless: a prefetch of an invalid address does not fault.
            for (var d = 0; d < headDim; d += 32) Sse.Prefetch0(keys + PrefetchPositions * stride + d);
            GgmlQuant.DecodeFp16Row(keys, row, headDim);
            for (var j = 0; j < heads; j++)
                scores[(long)j * positions + i] = GgmlQuant.VecDotF32(q + (long)j * headDim, row, headDim) * scale;
        }
    }

    /// <summary>Pass 3 of <see cref="ComputeGqaSharedKv"/> for FP32 rows. With more than 3 query heads, each block stays in L1 for all head groups.</summary>
    private static void AccumulateValuesF32(float* values, long stride, int positions, float* scores, float* output, int headDim, int heads)
    {
        if (heads <= 3)
        {
            AccumulateValues(values, stride, ValueBlock * stride, positions, scores, positions, output, headDim, heads);
            return;
        }
        for (var i0 = 0; i0 < positions; i0 += ValueBlock)
            for (var j = 0; j < heads; j += 3)
                AccumulateValues(
                    values + i0 * stride, stride, ValueBlock * stride, Math.Min(ValueBlock, positions - i0),
                    scores + (long)j * positions + i0, positions, output + (long)j * headDim, headDim, Math.Min(3, heads - j));
    }

    /// <summary>Pass 3 of <see cref="ComputeGqaSharedKv"/> for FP16 rows: each block is decoded once for all query heads.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    private static void AccumulateValuesF16(ushort* values, long stride, int positions, float* scores, float* output, int headDim, int heads)
    {
        float* block = stackalloc float[ValueBlock * headDim];
        for (var i0 = 0; i0 < positions; i0 += ValueBlock)
        {
            var n = Math.Min(ValueBlock, positions - i0);
            for (var i = 0; i < n; i++, values += stride)
            {
                for (var d = 0; d < headDim; d += 32) Sse.Prefetch1(values + ValueBlock * stride + d);
                GgmlQuant.DecodeFp16Row(values, block + (long)i * headDim, headDim);
            }
            for (var j = 0; j < heads; j += 3)
                AccumulateValues(block, headDim, 0, n, scores + (long)j * positions + i0, positions, output + (long)j * headDim, headDim, Math.Min(3, heads - j));
        }
    }

    /// <summary>
    /// output[h] += sum of weight[h][i] * value[i] over all positions, for 1 to 3 heads.
    /// Blocks of 8 positions, so each V row is consumed while it is in L1. A full-length column sweep would alias when the stride is 4 KB
    /// (every row maps to one 8-way L1 set). The next block goes to L2 for the same reason.
    /// 32-float columns: 3 heads x 4 accumulators + 3 weights fit in 16 YMM registers.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateValues(
        float* values, long rowStep, long prefetchStep, int count, float* weights, int weightStride, float* output, int headDim, int heads)
    {
        for (var i0 = 0; i0 < count; i0 += ValueBlock)
        {
            var positions = Math.Min(ValueBlock, count - i0);
            var block = values + i0 * rowStep;
            var w0 = weights + i0;
            var w1 = w0 + weightStride;
            var w2 = w1 + weightStride;
            for (var d = 0; d < headDim; d += 32)
            {
                var oa = output + d;
                var a0 = Avx.LoadVector256(oa); var a1 = Avx.LoadVector256(oa + 8);
                var a2 = Avx.LoadVector256(oa + 16); var a3 = Avx.LoadVector256(oa + 24);
                var vp = block + d;
                if (heads == 1)
                {
                    for (var i = 0; i < positions; i++, vp += rowStep)
                    {
                        // A prefetch past the last position is harmless: a prefetch of an invalid address does not fault.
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
                        for (var i = 0; i < positions; i++, vp += rowStep)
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
                        for (var i = 0; i < positions; i++, vp += rowStep)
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
    }

    /// <summary>AVX2 softmax over <paramref name="n"/> scores; identical arithmetic to pass 2 of <see cref="ComputeGqaHead"/>.</summary>
    private static void SoftmaxInPlace(float* scores, int n)
    {
        var maxScore = float.NegativeInfinity;
        for (var i = 0; i < n; i++)
            if (scores[i] > maxScore) maxScore = scores[i];

        var vMax = Vector256.Create(maxScore);
        var vSum = Vector256<float>.Zero;
        var idx = 0;
        for (; idx <= n - 8; idx += 8)
        {
            var w = GgmlQuant.FastExp256(Avx.Subtract(Avx.LoadVector256(scores + idx), vMax));
            Avx.Store(scores + idx, w);
            vSum = Avx.Add(vSum, w);
        }
        var s128 = Sse.Add(vSum.GetLower(), Avx.ExtractVector128(vSum, 1));
        s128 = Sse.Add(s128, Sse.MoveHighToLow(s128, s128));
        var sumExp = Sse.AddScalar(s128, Sse.Shuffle(s128, s128, 0x55)).ToScalar();
        for (; idx < n; idx++)
        {
            var w = MathF.Exp(scores[idx] - maxScore);
            scores[idx] = w;
            sumExp += w;
        }

        var invSum = sumExp > 0f ? 1f / sumExp : 0f;
        var vInv = Vector256.Create(invSum);
        idx = 0;
        for (; idx <= n - 8; idx += 8)
            Avx.Store(scores + idx, Avx.Multiply(Avx.LoadVector256(scores + idx), vInv));
        for (; idx < n; idx++)
            scores[idx] *= invSum;
    }

    // One work unit = up to 3 query heads of the same KV head, so workers rarely fetch the same K/V rows twice.
    private static int GqaUnitsPerKv(int headsPerKv, int nKvHeads) =>
        Math.Min(headsPerKv, Math.Max((headsPerKv + 2) / 3, (4 + nKvHeads - 1) / nKvHeads));

    private static void ComputeGqaUnit(ref GqaTask s, int unit)
    {
        var perKv = s.UnitsPerKv;
        var kvh = unit / perKv;
        var sub = unit - kvh * perKv;
        var h0 = sub * s.HeadsPerKv / perKv;
        var h1 = (sub + 1) * s.HeadsPerKv / perKv;
        ComputeGqaSharedKv(ref s, kvh * s.HeadsPerKv + h0, h1 - h0);
    }

    private static void GqaUnitWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(GqaTask*)state;
        for (var u = tid; u < s.Units; u += nThreads)
            ComputeGqaUnit(ref s, u);
    }

    private static void GqaWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(GqaTask*)state;
        for (var h = tid; h < s.NHeads; h += nThreads)
            ComputeGqaHead(ref s, h);
    }

    /// <summary>GQA causal attention for one query token at <paramref name="pos"/> with optional SWA window.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GqaAttentionSingle(
        float* q,
        float* kCache,
        float* vCache,
        float* attnOut,
        int nHeads,
        int nKvHeads,
        int headDim,
        int pos,
        int kvLen,
        int swaWindow,
        float scale,
        int threads) =>
        GqaAttentionSingle(q, (byte*)kCache, (byte*)vCache, KvCacheType.F32, attnOut, nHeads, nKvHeads, headDim, pos, kvLen, swaWindow, scale, threads);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void GqaAttentionSingle(
        float* q, byte* kCache, byte* vCache, KvCacheType kvType, float* attnOut,
        int nHeads, int nKvHeads, int headDim, int pos, int kvLen, int swaWindow, float scale, int threads)
    {
        var startPos = swaWindow > 0 ? Math.Max(0, pos - swaWindow + 1) : 0;
        var endPos = Math.Min(pos + 1, kvLen);
        var attendLen = endPos - startPos;
        if (attendLen <= 0)
        {
            new Span<float>(attnOut, nHeads * headDim).Clear();
            return;
        }

        var task = new GqaTask
        {
            Q = q, KCache = kCache, VCache = vCache, KvType = kvType, AttnOut = attnOut,
            NHeads = nHeads, HeadsPerKv = nHeads / nKvHeads, HeadDim = headDim,
            KvStride = nKvHeads * headDim, StartPos = startPos, EndPos = endPos, Scale = scale
        };

        // Shared-KV path: query heads grouped by KV head. The stack score buffer bounds the attended length.
        if (CanShareKv(headDim, attendLen) && nHeads % nKvHeads == 0)
        {
            task.UnitsPerKv = GqaUnitsPerKv(task.HeadsPerKv, nKvHeads);
            task.Units = task.UnitsPerKv * nKvHeads;
            if (threads <= 1 || task.Units <= 2 || attendLen * nHeads < 1024)
            {
                for (var u = 0; u < task.Units; u++) ComputeGqaUnit(ref task, u);
            }
            else
            {
                CpuWorkerPool.Shared.Run(Math.Min(threads, task.Units), &GqaUnitWorker, &task);
            }
            return;
        }

        // Avoid waking all workers across CCDs for tiny < 10 us attention steps.
        if (threads <= 1 || nHeads <= 2 || attendLen * nHeads < 1024)
        {
            for (var h = 0; h < nHeads; h++) ComputeGqaHead(ref task, h);
        }
        else
        {
            var effThreads = attendLen < 256 ? Math.Min(threads, Math.Max(2, nHeads / 2)) : Math.Min(threads, nHeads);
            CpuWorkerPool.Shared.Run(effThreads, &GqaWorker, &task);
        }
    }

    private struct GqaPrefillTask
    {
        public float* Q, AttnOut;
        public byte* KCache, VCache;
        public KvCacheType KvType;
        // Work items per token: query heads, or shared-KV units when UnitsPerKv > 0.
        public int ItemsPerTok, UnitsPerKv;
        public int NHeads, HeadsPerKv, HeadDim, KvStride, StartPos, NTok, KvLen, SwaWindow;
        public float Scale;
        public long _pad0, _pad1, _pad2, _pad3, _pad4, _pad5, _pad6, _pad7;
        public int NextIdx;
    }

    private static void GqaPrefillWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(GqaPrefillTask*)state;
        var total = s.NTok * s.ItemsPerTok;
        var qDim = s.NHeads * s.HeadDim;
        const int Chunk = 4;

        // LPT (longest-processing-time first: reverse token order) dynamic work-stealing eliminates causal tail imbalance!
        while (true)
        {
            var c0 = Interlocked.Add(ref s.NextIdx, Chunk) - Chunk;
            if (c0 >= total) return;
            var c1 = Math.Min(total, c0 + Chunk);
            for (var rev = c0; rev < c1; rev++)
            {
                var idx = total - 1 - rev;
                var t = idx / s.ItemsPerTok;
                var item = idx - t * s.ItemsPerTok;
                var pos = s.StartPos + t;
                var sp = s.SwaWindow > 0 ? Math.Max(0, pos - s.SwaWindow + 1) : 0;
                var ep = Math.Min(pos + 1, s.KvLen);
                var sub = new GqaTask
                {
                    Q = s.Q + (long)t * qDim,
                    KCache = s.KCache,
                    VCache = s.VCache,
                    KvType = s.KvType,
                    UnitsPerKv = s.UnitsPerKv,
                    AttnOut = s.AttnOut + (long)t * qDim,
                    NHeads = s.NHeads,
                    HeadsPerKv = s.HeadsPerKv,
                    HeadDim = s.HeadDim,
                    KvStride = s.KvStride,
                    StartPos = sp,
                    EndPos = ep,
                    Scale = s.Scale
                };
                if (s.UnitsPerKv > 0) ComputeGqaUnit(ref sub, item);
                else ComputeGqaHead(ref sub, item);
            }
        }
    }

    /// <summary>Parallel GQA causal attention across all <paramref name="nTok"/> prefill tokens and heads in one barrier.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GqaAttentionBatch(
        float* q,
        float* kCache,
        float* vCache,
        float* attnOut,
        int nHeads,
        int nKvHeads,
        int headDim,
        int startPos,
        int nTok,
        int kvLen,
        int swaWindow,
        float scale,
        int threads) =>
        GqaAttentionBatch(q, (byte*)kCache, (byte*)vCache, KvCacheType.F32, attnOut, nHeads, nKvHeads, headDim, startPos, nTok, kvLen, swaWindow, scale, threads);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void GqaAttentionBatch(
        float* q, byte* kCache, byte* vCache, KvCacheType kvType, float* attnOut,
        int nHeads, int nKvHeads, int headDim, int startPos, int nTok, int kvLen, int swaWindow, float scale, int threads)
    {
        if (nTok == 1)
        {
            GqaAttentionSingle(q, kCache, vCache, kvType, attnOut, nHeads, nKvHeads, headDim, startPos, kvLen, swaWindow, scale, threads);
            return;
        }

        var task = new GqaPrefillTask
        {
            Q = q, KCache = kCache, VCache = vCache, KvType = kvType, AttnOut = attnOut, ItemsPerTok = nHeads,
            NHeads = nHeads, HeadsPerKv = nHeads / nKvHeads, HeadDim = headDim,
            KvStride = nKvHeads * headDim, StartPos = startPos, NTok = nTok,
            KvLen = kvLen, SwaWindow = swaWindow, Scale = scale, NextIdx = 0
        };
        // Query heads of one KV head share each K and V row. Split them only when there are too few items for the threads.
        var maxAttend = swaWindow > 0 ? Math.Min(swaWindow, kvLen) : kvLen;
        if (nHeads % nKvHeads == 0 && CanShareKv(headDim, maxAttend))
        {
            var maxHeads = nTok * nKvHeads >= 4 * threads ? 12 : 3; // 12 heads need 96 KB of stack for the scores
            task.UnitsPerKv = (task.HeadsPerKv + maxHeads - 1) / maxHeads;
            task.ItemsPerTok = task.UnitsPerKv * nKvHeads;
        }
        CpuWorkerPool.Shared.Run(Math.Min(Math.Max(1, threads), nTok * task.ItemsPerTok), &GqaPrefillWorker, &task);
    }

    private struct GqaMultiSeqTask
    {
        public float* QBatch, AttnOutBatch;
        public byte** KCaches, VCaches;
        public KvCacheType* KvTypes;
        public int* Positions;
        public int BCount, NHeads, HeadsPerKv, HeadDim, KvStride, SwaWindow;
        public float Scale;
    }

    private static void GqaMultiSeqWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(GqaMultiSeqTask*)state;
        var total = s.BCount * s.NHeads;
        var qDim = s.NHeads * s.HeadDim;
        for (var idx = tid; idx < total; idx += nThreads)
        {
            var b = idx / s.NHeads;
            var h = idx - b * s.NHeads;
            var pos = s.Positions[b];
            var sp = s.SwaWindow > 0 ? Math.Max(0, pos - s.SwaWindow + 1) : 0;
            var sub = new GqaTask
            {
                Q = s.QBatch + (long)b * qDim,
                KCache = s.KCaches[b],
                VCache = s.VCaches[b],
                KvType = s.KvTypes[b],
                AttnOut = s.AttnOutBatch + (long)b * qDim,
                NHeads = s.NHeads,
                HeadsPerKv = s.HeadsPerKv,
                HeadDim = s.HeadDim,
                KvStride = s.KvStride,
                StartPos = sp,
                EndPos = pos + 1,
                Scale = s.Scale
            };
            ComputeGqaHead(ref sub, h);
        }
    }

    /// <summary>Single-barrier parallel GQA causal attention across B independent sequences in lockstep batch decode.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void GqaAttentionMultiSeq(
        float* qBatch, byte** kCaches, byte** vCaches, KvCacheType* kvTypes, int* positions, float* attnOutBatch,
        int bCount, int nHeads, int nKvHeads, int headDim, int swaWindow, float scale, int threads)
    {
        var task = new GqaMultiSeqTask
        {
            QBatch = qBatch, AttnOutBatch = attnOutBatch,
            KCaches = kCaches, VCaches = vCaches, KvTypes = kvTypes, Positions = positions,
            BCount = bCount, NHeads = nHeads, HeadsPerKv = nHeads / nKvHeads,
            HeadDim = headDim, KvStride = nKvHeads * headDim, SwaWindow = swaWindow, Scale = scale
        };
        var total = bCount * nHeads;
        if (threads <= 1 || total <= 2)
            GqaMultiSeqWorker(0, 1, &task);
        else
            CpuWorkerPool.Shared.Run(Math.Min(threads, total), &GqaMultiSeqWorker, &task);
    }

    private struct SoftcapTask
    {
        public float* Logits;
        public int N;
        public float Cap;
        public float InvCap;
        private fixed long _pad[8];
        public int Next;
    }

    private static void SoftcapWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(SoftcapTask*)state;
        const int Chunk = 2048;
        var p = s.Logits;
        var cap = s.Cap;
        var inv = s.InvCap;
        while (true)
        {
            var i0 = Interlocked.Add(ref s.Next, Chunk) - Chunk;
            if (i0 >= s.N) return;
            for (var i = i0; i < Math.Min(s.N, i0 + Chunk); i++) p[i] = cap * MathF.Tanh(p[i] * inv);
        }
    }

    /// <summary>Gemma 4 final logit softcapping: logits[i] = cap * tanh(logits[i] / cap).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SoftcapInPlace(float* logits, int n, float cap, int threads)
    {
        var invCap = 1f / cap;
        if (threads <= 1 || n < 8192)
        {
            for (var i = 0; i < n; i++) logits[i] = cap * MathF.Tanh(logits[i] * invCap);
            return;
        }
        var task = new SoftcapTask { Logits = logits, N = n, Cap = cap, InvCap = invCap };
        CpuWorkerPool.Shared.Run(threads, &SoftcapWorker, &task, workSharing: true);
    }

    /// <summary>Causal depthwise 1D convolution step for one token (updating sliding history state of length kernelSize-1).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void CausalConv1DStep(
        float* input,
        float* convState,
        float* convWeight,
        float* output,
        int channels,
        int kernelSize,
        bool applySilu)
    {
        var histLen = kernelSize - 1;
        for (var c = 0; c < channels; c++)
        {
            var st = convState + c * histLen;
            var w = convWeight + c * kernelSize;
            var acc = 0f;
            for (var k = 0; k < histLen; k++)
                acc += st[k] * w[k];
            var cur = input[c];
            acc += cur * w[histLen];

            for (var k = 0; k < histLen - 1; k++)
                st[k] = st[k + 1];
            if (histLen > 0)
                st[histLen - 1] = cur;

            output[c] = applySilu ? acc / (1f + MathF.Exp(-acc)) : acc;
        }
    }

    private struct Conv1DBatchTask
    {
        public float* InputBatch, ConvState, ConvWeight, OutputBatch;
        public int Channels, KernelSize, NTok;
        public bool ApplySilu;
        private fixed long _pad[8];
        public int NextChannel;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeCausalConv1DRange(ref Conv1DBatchTask s, int c0, int c1)
    {
        var channels = s.Channels;
        var kernel = s.KernelSize;
        var nTok = s.NTok;
        var applySilu = s.ApplySilu;
        var inp = s.InputBatch;
        var convState = s.ConvState;
        var convWeight = s.ConvWeight;
        var outp = s.OutputBatch;

        var c = c0;
        if (kernel == 4 && Avx2.IsSupported && Fma.IsSupported)
        {
            var vOne = Vector256.Create(1f);
            var vNegZero = Vector256.Create(-0.0f);
            float* tmp0 = stackalloc float[8];
            float* tmp1 = stackalloc float[8];
            float* tmp2 = stackalloc float[8];
            for (; c <= c1 - 8; c += 8)
            {
                // Gather 4 weights and 3 history taps for 8 contiguous channels ONCE outside the token loop!
                var wBase = convWeight + c * 4;
                var stBase = convState + c * 3;
                var w0 = Vector256.Create(wBase[0], wBase[4], wBase[8], wBase[12], wBase[16], wBase[20], wBase[24], wBase[28]);
                var w1 = Vector256.Create(wBase[1], wBase[5], wBase[9], wBase[13], wBase[17], wBase[21], wBase[25], wBase[29]);
                var w2 = Vector256.Create(wBase[2], wBase[6], wBase[10], wBase[14], wBase[18], wBase[22], wBase[26], wBase[30]);
                var w3 = Vector256.Create(wBase[3], wBase[7], wBase[11], wBase[15], wBase[19], wBase[23], wBase[27], wBase[31]);

                var s0 = Vector256.Create(stBase[0], stBase[3], stBase[6], stBase[9], stBase[12], stBase[15], stBase[18], stBase[21]);
                var s1 = Vector256.Create(stBase[1], stBase[4], stBase[7], stBase[10], stBase[13], stBase[16], stBase[19], stBase[22]);
                var s2 = Vector256.Create(stBase[2], stBase[5], stBase[8], stBase[11], stBase[14], stBase[17], stBase[20], stBase[23]);

                for (var t = 0; t < nTok; t++)
                {
                    var off = (long)t * channels + c;
                    var cur = Avx.LoadVector256(inp + off);
                    var acc = Fma.MultiplyAdd(s0, w0, Fma.MultiplyAdd(s1, w1, Fma.MultiplyAdd(s2, w2, Avx.Multiply(cur, w3))));
                    s0 = s1;
                    s1 = s2;
                    s2 = cur;
                    if (applySilu)
                        acc = Avx.Divide(acc, Avx.Add(vOne, GgmlQuant.FastExp256(Avx.Xor(acc, vNegZero))));
                    Avx.Store(outp + off, acc);
                }

                // Store final 3 taps back ONCE after all nTok tokens!
                Avx.Store(tmp0, s0);
                Avx.Store(tmp1, s1);
                Avx.Store(tmp2, s2);
                for (var i = 0; i < 8; i++)
                {
                    stBase[i * 3 + 0] = tmp0[i];
                    stBase[i * 3 + 1] = tmp1[i];
                    stBase[i * 3 + 2] = tmp2[i];
                }
            }
        }

        var histLen = kernel - 1;
        for (; c < c1; c++)
        {
            var st = convState + c * histLen;
            var w = convWeight + c * kernel;
            if (kernel == 4)
            {
                float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
                float s0 = st[0], s1 = st[1], s2 = st[2];
                for (var t = 0; t < nTok; t++)
                {
                    var off = (long)t * channels + c;
                    var cur = inp[off];
                    var acc = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
                    s0 = s1; s1 = s2; s2 = cur;
                    outp[off] = applySilu ? acc / (1f + MathF.Exp(-acc)) : acc;
                }
                st[0] = s0; st[1] = s1; st[2] = s2;
            }
            else
            {
                for (var t = 0; t < nTok; t++)
                {
                    var off = (long)t * channels + c;
                    var acc = 0f;
                    for (var k = 0; k < histLen; k++) acc += st[k] * w[k];
                    var cur = inp[off];
                    acc += cur * w[histLen];
                    for (var k = 0; k < histLen - 1; k++) st[k] = st[k + 1];
                    if (histLen > 0) st[histLen - 1] = cur;
                    outp[off] = applySilu ? acc / (1f + MathF.Exp(-acc)) : acc;
                }
            }
        }
    }

    private static void CausalConv1DBatchWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(Conv1DBatchTask*)state;
        // 64 channels per claim: a multiple of the vector width, and one output line per token.
        const int Chunk = 64;
        while (true)
        {
            var c0 = Interlocked.Add(ref s.NextChannel, Chunk) - Chunk;
            if (c0 >= s.Channels) return;
            ComputeCausalConv1DRange(ref s, c0, Math.Min(s.Channels, c0 + Chunk));
        }
    }

    /// <summary>Parallel AVX2+FMA multi-token causal Conv1D with register-cached history state and FastExp256 SiLU.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void CausalConv1DBatch(
        float* inputBatch, float* convState, float* convWeight, float* outputBatch,
        int channels, int kernelSize, int nTok, bool applySilu, int threads)
    {
        var task = new Conv1DBatchTask
        {
            InputBatch = inputBatch, ConvState = convState, ConvWeight = convWeight, OutputBatch = outputBatch,
            Channels = channels, KernelSize = kernelSize, NTok = nTok, ApplySilu = applySilu
        };
        if (threads <= 1 || (long)nTok * channels < 8192)
            ComputeCausalConv1DRange(ref task, 0, channels);
        else
            CpuWorkerPool.Shared.Run(Math.Min(threads, Math.Max(1, channels / 64)), &CausalConv1DBatchWorker, &task, workSharing: true);
    }

    private struct GdnBatchTask
    {
        public float* ConvOutBatch, ZBatch, AlphaBatch, BetaBatch, SsmA, DtBias, SsmNormW, SsmState, AttnOutBatch;
        public float* QkvBatch, ConvState, ConvWeight; // Input of the fused convolution. ConvWeight is null when ConvOutBatch holds the convolved rows.
        public int NKHeads, NVHeads, HeadDim, NTok;
        public float RmsEps, Scale;
        private fixed long _pad[8];
        public long ClaimedHeads;
    }

    /// <summary>
    /// Next head for worker <paramref name="tid"/>, or -1. A worker takes its own heads first, because their recurrent state is in its cache from the last pass,
    /// and then the heads that no worker has started.
    /// </summary>
    private static int ClaimHead(ref long claimed, int heads, int tid, int nThreads)
    {
        for (var h = tid; h < heads; h += nThreads)
            if (TryClaim(ref claimed, h)) return h;
        for (var h = 0; h < heads; h++)
            if (TryClaim(ref claimed, h)) return h;
        return -1;

        static bool TryClaim(ref long claimed, int h) =>
            (Volatile.Read(ref claimed) & (1L << h)) == 0 && (Interlocked.Or(ref claimed, 1L << h) & (1L << h)) == 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalSum256F(Vector256<float> v)
    {
        var s = Sse.Add(v.GetLower(), Avx.ExtractVector128(v, 1));
        s = Sse.Add(s, Sse.MoveHighToLow(s, s));
        return Sse.AddScalar(s, Sse.Shuffle(s, s, 0x55)).ToScalar();
    }

    // Dedicated zero-spill 2-row-blocked AVX2+FMA Gated DeltaNet inner kernel (amortizes kVec/qVec loads across 2 L1-resident rows!).
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void ComputeGdnChunkAvx2(
        float* m, float* kChunk, float* qChunk, float* decayChunk, float* betaChunk,
        float* vRows, float* outRows, int headDim, int tc, long vStride, float scale)
    {
        var j = 0;
        for (; j <= headDim - 2; j += 2)
        {
            var row0 = m + (long)j * headDim;
            var row1 = row0 + headDim;
            for (var lt = 0; lt < tc; lt++)
            {
                var kVec = kChunk + lt * headDim;
                var qVec = qChunk + lt * headDim;

                // Pass 1: 2-row dot(row0, k) and dot(row1, k) sharing every kVec load!
                var a0 = Vector256<float>.Zero;
                var a1 = Vector256<float>.Zero;
                var b0 = Vector256<float>.Zero;
                var b1 = Vector256<float>.Zero;
                var c = 0;
                for (; c <= headDim - 16; c += 16)
                {
                    var k0 = Avx.LoadVector256(kVec + c);
                    var k1 = Avx.LoadVector256(kVec + c + 8);
                    a0 = Fma.MultiplyAdd(Avx.LoadVector256(row0 + c), k0, a0);
                    a1 = Fma.MultiplyAdd(Avx.LoadVector256(row0 + c + 8), k1, a1);
                    b0 = Fma.MultiplyAdd(Avx.LoadVector256(row1 + c), k0, b0);
                    b1 = Fma.MultiplyAdd(Avx.LoadVector256(row1 + c + 8), k1, b1);
                }
                a0 = Avx.Add(a0, a1);
                b0 = Avx.Add(b0, b1);
                for (; c <= headDim - 8; c += 8)
                {
                    var kv = Avx.LoadVector256(kVec + c);
                    a0 = Fma.MultiplyAdd(Avx.LoadVector256(row0 + c), kv, a0);
                    b0 = Fma.MultiplyAdd(Avx.LoadVector256(row1 + c), kv, b0);
                }
                var rawPred0 = HorizontalSum256F(a0);
                var rawPred1 = HorizontalSum256F(b0);
                for (; c < headDim; c++) { rawPred0 += row0[c] * kVec[c]; rawPred1 += row1[c] * kVec[c]; }

                var decay = decayChunk[lt];
                var beta = betaChunk[lt];
                var vOff = lt * vStride + j;
                var delta0 = (vRows[vOff] - rawPred0 * decay) * beta;
                var delta1 = (vRows[vOff + 1] - rawPred1 * decay) * beta;
                var vDecay = Vector256.Create(decay);
                var vD0 = Vector256.Create(delta0);
                var vD1 = Vector256.Create(delta1);

                // Pass 2: 2-row fused state update + output dot sharing every kVec & qVec load!
                var o0 = Vector256<float>.Zero;
                var o1 = Vector256<float>.Zero;
                var p0 = Vector256<float>.Zero;
                var p1 = Vector256<float>.Zero;
                c = 0;
                for (; c <= headDim - 16; c += 16)
                {
                    var k0 = Avx.LoadVector256(kVec + c);
                    var q0 = Avx.LoadVector256(qVec + c);
                    var r0 = Fma.MultiplyAdd(Avx.LoadVector256(row0 + c), vDecay, Avx.Multiply(vD0, k0));
                    var s0 = Fma.MultiplyAdd(Avx.LoadVector256(row1 + c), vDecay, Avx.Multiply(vD1, k0));
                    Avx.Store(row0 + c, r0);
                    Avx.Store(row1 + c, s0);
                    o0 = Fma.MultiplyAdd(r0, q0, o0);
                    p0 = Fma.MultiplyAdd(s0, q0, p0);

                    var k1 = Avx.LoadVector256(kVec + c + 8);
                    var q1 = Avx.LoadVector256(qVec + c + 8);
                    var r1 = Fma.MultiplyAdd(Avx.LoadVector256(row0 + c + 8), vDecay, Avx.Multiply(vD0, k1));
                    var s1 = Fma.MultiplyAdd(Avx.LoadVector256(row1 + c + 8), vDecay, Avx.Multiply(vD1, k1));
                    Avx.Store(row0 + c + 8, r1);
                    Avx.Store(row1 + c + 8, s1);
                    o1 = Fma.MultiplyAdd(r1, q1, o1);
                    p1 = Fma.MultiplyAdd(s1, q1, p1);
                }
                o0 = Avx.Add(o0, o1);
                p0 = Avx.Add(p0, p1);
                for (; c <= headDim - 8; c += 8)
                {
                    var kv = Avx.LoadVector256(kVec + c);
                    var qv = Avx.LoadVector256(qVec + c);
                    var r0 = Fma.MultiplyAdd(Avx.LoadVector256(row0 + c), vDecay, Avx.Multiply(vD0, kv));
                    var s0 = Fma.MultiplyAdd(Avx.LoadVector256(row1 + c), vDecay, Avx.Multiply(vD1, kv));
                    Avx.Store(row0 + c, r0);
                    Avx.Store(row1 + c, s0);
                    o0 = Fma.MultiplyAdd(r0, qv, o0);
                    p0 = Fma.MultiplyAdd(s0, qv, p0);
                }
                var out0 = HorizontalSum256F(o0);
                var out1 = HorizontalSum256F(p0);
                for (; c < headDim; c++)
                {
                    var r0 = row0[c] * decay + delta0 * kVec[c]; row0[c] = r0; out0 += r0 * qVec[c];
                    var s0 = row1[c] * decay + delta1 * kVec[c]; row1[c] = s0; out1 += s0 * qVec[c];
                }
                var outOff = (long)lt * headDim + j;
                outRows[outOff] = out0 * scale;
                outRows[outOff + 1] = out1 * scale;
            }
        }
        for (; j < headDim; j++)
        {
            var row = m + (long)j * headDim;
            for (var lt = 0; lt < tc; lt++)
            {
                var kVec = kChunk + lt * headDim;
                var qVec = qChunk + lt * headDim;
                var rawPred = GgmlQuant.VecDotF32(row, kVec, headDim);
                var decay = decayChunk[lt];
                var delta = (vRows[lt * vStride + j] - rawPred * decay) * betaChunk[lt];
                var outJ = 0f;
                for (var c = 0; c < headDim; c++) { var rv = row[c] * decay + delta * kVec[c]; row[c] = rv; outJ += rv * qVec[c]; }
                outRows[(long)lt * headDim + j] = outJ * scale;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeGdnChunkScalar(
        float* m, float* kChunk, float* qChunk, float* decayChunk, float* betaChunk,
        float* vRows, float* outRows, int headDim, int tc, long vStride, float scale)
    {
        for (var j = 0; j < headDim; j++)
        {
            var row = m + (long)j * headDim;
            for (var lt = 0; lt < tc; lt++)
            {
                var kVec = kChunk + lt * headDim;
                var qVec = qChunk + lt * headDim;
                var rawPred = 0f;
                for (var c = 0; c < headDim; c++) rawPred += row[c] * kVec[c];
                var decay = decayChunk[lt];
                var delta = (vRows[lt * vStride + j] - rawPred * decay) * betaChunk[lt];
                var outJ = 0f;
                for (var c = 0; c < headDim; c++)
                {
                    var rv = row[c] * decay + delta * kVec[c];
                    row[c] = rv;
                    outJ += rv * qVec[c];
                }
                outRows[lt * headDim + j] = outJ * scale;
            }
        }
    }

    // Blocked recurrence for 4 tokens. With S the state before the block, d the decays, b the write strengths, D(t) = d0..dt and w(t,i) = d(i+1)..dt:
    //   delta(t) = b(t) v(t) - b(t) D(t) (S k(t)) - sum[i < t] b(t) w(t,i) (k(i).k(t)) delta(i)
    //   out(t)   = D(t) (S q(t)) + sum[i <= t] w(t,i) (k(i).q(t)) delta(i)
    //   S'       = D(3) S + sum[i] w(3,i) delta(i) k(i)^T
    // This equals the token-by-token recurrence except for rounding. It reads and writes each state row once per 4 tokens, and the update of one block and
    // the 8 dot products of the next block share that pass. Keys and queries of a block are interleaved per vector: [n / 8][k0 k1 k2 k3 q0 q1 q2 q3][8].
    private const int GdnBlockTokens = 4;
    private const int GdnPanelRows = 2 * GdnBlockTokens;

    private struct GdnBlockCoefs
    {
        public fixed float Beta[4];      // b(t)
        public fixed float BetaDecay[4]; // b(t) D(t)
        public fixed float KeyKey[16];   // [t][i]: b(t) w(t,i) (k(i).k(t)), i < t
        public fixed float OutDecay[4];  // scale D(t)
        public fixed float KeyQuery[16]; // [t][i]: scale w(t,i) (k(i).q(t)), i <= t
        public fixed float Update[4];    // w(3,i)
        public float Decay;              // D(3)
    }

    /// <summary>Horizontal sums of 8 vectors.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> HorizontalSum8x256(
        Vector256<float> a0, Vector256<float> a1, Vector256<float> a2, Vector256<float> a3,
        Vector256<float> a4, Vector256<float> a5, Vector256<float> a6, Vector256<float> a7)
    {
        a0 = Avx.Add(Avx.Blend(a0, a1, 0b11001100), Avx.Shuffle(a0, a1, 0b01_00_11_10));
        a2 = Avx.Add(Avx.Blend(a2, a3, 0b11001100), Avx.Shuffle(a2, a3, 0b01_00_11_10));
        a4 = Avx.Add(Avx.Blend(a4, a5, 0b11001100), Avx.Shuffle(a4, a5, 0b01_00_11_10));
        a6 = Avx.Add(Avx.Blend(a6, a7, 0b11001100), Avx.Shuffle(a6, a7, 0b01_00_11_10));
        a0 = Avx.Add(Avx.Shuffle(a0, a2, 0b10_00_10_00), Avx.Shuffle(a0, a2, 0b11_01_11_01));
        a4 = Avx.Add(Avx.Shuffle(a4, a6, 0b10_00_10_00), Avx.Shuffle(a4, a6, 0b11_01_11_01));
        return Avx.Add(Avx.Permute2x128(a0, a4, 0x20), Avx.Permute2x128(a0, a4, 0x31));
    }

    /// <summary>Dot products of <paramref name="rows"/> vectors with the 8 vectors of a panel, to dots[rows][8]. Successive 8-float parts of a vector are xStep floats apart.</summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void GdnPanelDots(float* x, int xStep, int xStride, int rows, float* panel, int n, float* dots)
    {
        for (var r = 0; r < rows; r++, x += xStride, dots += GdnPanelRows)
        {
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default, a4 = default, a5 = default, a6 = default, a7 = default;
            float* p = panel, px = x;
            for (var c = 0; c < n; c += 8, p += 8 * GdnPanelRows, px += xStep)
            {
                var s = Avx.LoadVector256(px);
                a0 = Fma.MultiplyAdd(s, Avx.LoadVector256(p), a0);
                a1 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 8), a1);
                a2 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 16), a2);
                a3 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 24), a3);
                a4 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 32), a4);
                a5 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 40), a5);
                a6 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 48), a6);
                a7 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 56), a7);
            }
            Avx.Store(dots, HorizontalSum8x256(a0, a1, a2, a3, a4, a5, a6, a7));
        }
    }

    /// <summary>For 8 state rows: row = row * decay + sum[i] delta[i][row] * k(i) of the previous panel, then the dot products of the new row with this panel.</summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void GdnUpdateAndDots8(float* row, int n, float* prevPanel, float decay, float* delta, float* panel, float* dots)
    {
        var vDecay = Vector256.Create(decay);
        for (var r = 0; r < 8; r++, row += n, delta++, dots += GdnPanelRows)
        {
            var d0 = Avx.BroadcastScalarToVector256(delta);
            var d1 = Avx.BroadcastScalarToVector256(delta + 8);
            var d2 = Avx.BroadcastScalarToVector256(delta + 16);
            var d3 = Avx.BroadcastScalarToVector256(delta + 24);
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default, a4 = default, a5 = default, a6 = default, a7 = default;
            float* p = panel, pp = prevPanel;
            for (var c = 0; c < n; c += 8, p += 8 * GdnPanelRows, pp += 8 * GdnPanelRows)
            {
                var s = Avx.Multiply(vDecay, Avx.LoadVector256(row + c));
                s = Fma.MultiplyAdd(d0, Avx.LoadVector256(pp), s);
                s = Fma.MultiplyAdd(d1, Avx.LoadVector256(pp + 8), s);
                s = Fma.MultiplyAdd(d2, Avx.LoadVector256(pp + 16), s);
                s = Fma.MultiplyAdd(d3, Avx.LoadVector256(pp + 24), s);
                Avx.Store(row + c, s);
                a0 = Fma.MultiplyAdd(s, Avx.LoadVector256(p), a0);
                a1 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 8), a1);
                a2 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 16), a2);
                a3 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 24), a3);
                a4 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 32), a4);
                a5 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 40), a5);
                a6 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 48), a6);
                a7 = Fma.MultiplyAdd(s, Avx.LoadVector256(p + 56), a7);
            }
            Avx.Store(dots, HorizontalSum8x256(a0, a1, a2, a3, a4, a5, a6, a7));
        }
    }

    /// <summary>For 8 state rows: row = row * decay + sum[i] delta[i][row] * k(i).</summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void GdnUpdate8(float* row, int n, float* panel, float decay, float* delta)
    {
        var vDecay = Vector256.Create(decay);
        for (var r = 0; r < 8; r++, row += n, delta++)
        {
            var d0 = Avx.BroadcastScalarToVector256(delta);
            var d1 = Avx.BroadcastScalarToVector256(delta + 8);
            var d2 = Avx.BroadcastScalarToVector256(delta + 16);
            var d3 = Avx.BroadcastScalarToVector256(delta + 24);
            var p = panel;
            for (var c = 0; c < n; c += 8, p += 8 * GdnPanelRows)
            {
                var s = Avx.Multiply(vDecay, Avx.LoadVector256(row + c));
                s = Fma.MultiplyAdd(d0, Avx.LoadVector256(p), s);
                s = Fma.MultiplyAdd(d1, Avx.LoadVector256(p + 8), s);
                s = Fma.MultiplyAdd(d2, Avx.LoadVector256(p + 16), s);
                s = Fma.MultiplyAdd(d3, Avx.LoadVector256(p + 24), s);
                Avx.Store(row + c, s);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeGdnBlockCoefs(float* panel, int n, float* decay, float* beta, float scale, GdnBlockCoefs* coefs)
    {
        // keyDots[i] = k(i) . [k0 k1 k2 k3 q0 q1 q2 q3]
        float* keyDots = stackalloc float[GdnBlockTokens * GdnPanelRows];
        GdnPanelDots(panel, 8 * GdnPanelRows, 8, GdnBlockTokens, panel, n, keyDots);
        var product = 1f;
        for (var t = 0; t < GdnBlockTokens; t++)
        {
            product *= decay[t];
            coefs->Beta[t] = beta[t];
            coefs->BetaDecay[t] = beta[t] * product;
            coefs->OutDecay[t] = scale * product;
            var w = 1f;
            for (var i = t; i >= 0; i--)
            {
                coefs->KeyKey[t * 4 + i] = beta[t] * w * keyDots[i * GdnPanelRows + t];
                coefs->KeyQuery[t * 4 + i] = scale * w * keyDots[i * GdnPanelRows + GdnBlockTokens + t];
                if (t == GdnBlockTokens - 1) coefs->Update[i] = w;
                w *= decay[i];
            }
        }
        coefs->Decay = product;
    }

    /// <summary>Solve the deltas of 4 tokens for 8 rows. Writes the outputs and the deltas of the state update.</summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void GdnSolve8(float* dots, GdnBlockCoefs* f, float* v, long vStride, float* output, int outStride, float* delta)
    {
        TransposeRows(dots, out var sk0, out var sk1, out var sk2, out var sk3);
        var d0 = Fma.MultiplyAddNegated(sk0, Dup(f->BetaDecay), Avx.Multiply(Dup(f->Beta), Avx.LoadVector256(v)));
        var d1 = Fma.MultiplyAddNegated(sk1, Dup(f->BetaDecay + 1), Avx.Multiply(Dup(f->Beta + 1), Avx.LoadVector256(v + vStride)));
        d1 = Fma.MultiplyAddNegated(d0, Dup(f->KeyKey + 4), d1);
        var d2 = Fma.MultiplyAddNegated(sk2, Dup(f->BetaDecay + 2), Avx.Multiply(Dup(f->Beta + 2), Avx.LoadVector256(v + 2 * vStride)));
        d2 = Fma.MultiplyAddNegated(d0, Dup(f->KeyKey + 8), d2);
        d2 = Fma.MultiplyAddNegated(d1, Dup(f->KeyKey + 9), d2);
        var d3 = Fma.MultiplyAddNegated(sk3, Dup(f->BetaDecay + 3), Avx.Multiply(Dup(f->Beta + 3), Avx.LoadVector256(v + 3 * vStride)));
        d3 = Fma.MultiplyAddNegated(d0, Dup(f->KeyKey + 12), d3);
        d3 = Fma.MultiplyAddNegated(d1, Dup(f->KeyKey + 13), d3);
        d3 = Fma.MultiplyAddNegated(d2, Dup(f->KeyKey + 14), d3);

        TransposeRows(dots + GdnBlockTokens, out var sq0, out var sq1, out var sq2, out var sq3);
        var o0 = Fma.MultiplyAdd(d0, Dup(f->KeyQuery), Avx.Multiply(sq0, Dup(f->OutDecay)));
        var o1 = Fma.MultiplyAdd(d0, Dup(f->KeyQuery + 4), Avx.Multiply(sq1, Dup(f->OutDecay + 1)));
        o1 = Fma.MultiplyAdd(d1, Dup(f->KeyQuery + 5), o1);
        var o2 = Fma.MultiplyAdd(d0, Dup(f->KeyQuery + 8), Avx.Multiply(sq2, Dup(f->OutDecay + 2)));
        o2 = Fma.MultiplyAdd(d1, Dup(f->KeyQuery + 9), o2);
        o2 = Fma.MultiplyAdd(d2, Dup(f->KeyQuery + 10), o2);
        var o3 = Fma.MultiplyAdd(d0, Dup(f->KeyQuery + 12), Avx.Multiply(sq3, Dup(f->OutDecay + 3)));
        o3 = Fma.MultiplyAdd(d1, Dup(f->KeyQuery + 13), o3);
        o3 = Fma.MultiplyAdd(d2, Dup(f->KeyQuery + 14), o3);
        o3 = Fma.MultiplyAdd(d3, Dup(f->KeyQuery + 15), o3);
        Avx.Store(output, o0);
        Avx.Store(output + outStride, o1);
        Avx.Store(output + 2 * outStride, o2);
        Avx.Store(output + 3 * outStride, o3);

        Avx.Store(delta, Avx.Multiply(d0, Dup(f->Update)));
        Avx.Store(delta + 8, Avx.Multiply(d1, Dup(f->Update + 1)));
        Avx.Store(delta + 16, Avx.Multiply(d2, Dup(f->Update + 2)));
        Avx.Store(delta + 24, d3);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<float> Dup(float* p) => Avx.BroadcastScalarToVector256(p);

        // Columns 0-3 of 8 rows of 8 floats.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void TransposeRows(float* p, out Vector256<float> c0, out Vector256<float> c1, out Vector256<float> c2, out Vector256<float> c3)
        {
            var r04 = Vector256.Create(Sse.LoadVector128(p), Sse.LoadVector128(p + 32));
            var r15 = Vector256.Create(Sse.LoadVector128(p + 8), Sse.LoadVector128(p + 40));
            var r26 = Vector256.Create(Sse.LoadVector128(p + 16), Sse.LoadVector128(p + 48));
            var r37 = Vector256.Create(Sse.LoadVector128(p + 24), Sse.LoadVector128(p + 56));
            var lo01 = Avx.UnpackLow(r04, r15);
            var hi01 = Avx.UnpackHigh(r04, r15);
            var lo23 = Avx.UnpackLow(r26, r37);
            var hi23 = Avx.UnpackHigh(r26, r37);
            c0 = Avx.Shuffle(lo01, lo23, 0b01_00_01_00);
            c1 = Avx.Shuffle(lo01, lo23, 0b11_10_11_10);
            c2 = Avx.Shuffle(hi01, hi23, 0b01_00_01_00);
            c3 = Avx.Shuffle(hi01, hi23, 0b11_10_11_10);
        }
    }

    /// <summary>Recurrence of one head for <paramref name="blocks"/> blocks of 4 tokens, n % 8 == 0. The state is complete when this returns.</summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void ComputeGdnBlocksAvx2(
        float* m, float* panels, float* decay, float* beta, float* vRows, long vStride, float* outRows, int n, int blocks, float scale)
    {
        // Two groups of 8 rows take turns, so that the deltas of one group are ready before its next sweep needs them.
        const int GroupRows = 16;
        var panelFloats = (long)n * GdnPanelRows;
        var coefs = stackalloc GdnBlockCoefs[blocks];
        float* scratch = stackalloc float[8 * GdnPanelRows + GroupRows * GdnBlockTokens + 8];
        var dots = (float*)(((nint)scratch + 31) & ~31);
        var deltas = dots + 8 * GdnPanelRows;
        for (var b = 0; b < blocks; b++)
            ComputeGdnBlockCoefs(panels + b * panelFloats, n, decay + b * GdnBlockTokens, beta + b * GdnBlockTokens, scale, coefs + b);

        for (var j0 = 0; j0 < n; j0 += GroupRows)
        {
            var j1 = Math.Min(n, j0 + GroupRows);
            for (var b = 0; b <= blocks; b++)
            {
                var panel = panels + b * panelFloats;
                var t = (long)b * GdnBlockTokens;
                for (var j = j0; j < j1; j += 8)
                {
                    var rows = m + (long)j * n;
                    var delta = deltas + (j - j0) * GdnBlockTokens;
                    if (b == blocks)
                    {
                        GdnUpdate8(rows, n, panel - panelFloats, coefs[b - 1].Decay, delta);
                        continue;
                    }
                    if (b == 0) GdnPanelDots(rows, 8, n, 8, panel, n, dots);
                    else GdnUpdateAndDots8(rows, n, panel - panelFloats, coefs[b - 1].Decay, delta, panel, dots);
                    GdnSolve8(dots, coefs + b, vRows + t * vStride + j, vStride, outRows + t * n + j, n, delta);
                }
            }
        }
    }

    /// <summary>
    /// dst = src / sqrt(sum(src^2) + eps). The arrays may be the same. Successive 8-float parts are <paramref name="dstStep"/> floats apart in dst;
    /// n % 8 == 0 unless dstStep is 8.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void L2NormTo(float* src, float* dst, int dstStep, int n, float eps)
    {
        var inv = 1f / MathF.Sqrt(GgmlQuant.VecDotF32(src, src, n) + eps);
        var i = 0;
        if (Avx.IsSupported)
        {
            var vInv = Vector256.Create(inv);
            for (; i <= n - 8; i += 8, dst += dstStep) Avx.Store(dst, Avx.Multiply(Avx.LoadVector256(src + i), vInv));
        }
        for (; i < n; i++, dst++) *dst = src[i] * inv;
    }

    /// <summary>dst = RmsNorm(src, weight) * SiLU(z). dst may be src.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GatedRmsNorm(float* src, float* weight, float* z, float* dst, int n, float eps)
    {
        var inv = 1f / MathF.Sqrt(GgmlQuant.VecDotF32(src, src, n) / n + eps);
        var i = 0;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var vInv = Vector256.Create(inv);
            var vOne = Vector256.Create(1f);
            var vNegZero = Vector256.Create(-0.0f);
            for (; i <= n - 8; i += 8)
            {
                var ov = Avx.Multiply(Avx.Multiply(Avx.LoadVector256(src + i), vInv), Avx.LoadVector256(weight + i));
                var zv = Avx.LoadVector256(z + i);
                var siluZ = Avx.Divide(zv, Avx.Add(vOne, GgmlQuant.FastExp256(Avx.Xor(zv, vNegZero))));
                Avx.Store(dst + i, Avx.Multiply(ov, siluZ));
            }
        }
        for (; i < n; i++) dst[i] = src[i] * inv * weight[i] * (z[i] / (1f + MathF.Exp(-z[i])));
    }

    /// <summary>State decay exp(ssmA * softplus(alpha + dtBias)) and write strength sigmoid(beta) of one head and token.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ComputeGdnGates(ref GdnBatchTask s, int hv, int t, out float decay, out float beta)
    {
        var off = (long)t * s.NVHeads + hv;
        decay = MathF.Exp(s.SsmA[hv] * Softplus(s.AlphaBatch[off] + s.DtBias[hv]));
        beta = Sigmoid(s.BetaBatch[off]);
    }

    /// <summary>
    /// Causal Conv1D (kernel 4) + SiLU of <paramref name="n"/> contiguous channels, n % 8 == 0. <paramref name="hist"/> holds pointers to the 3 rows before
    /// <paramref name="x"/>, oldest first, and advances to the last 3 rows. The token loop is outside: with the channel loop outside, the loads of all tokens
    /// hit one L1 set when the row stride of x is a multiple of 4 KB (Qwen3.5: 24 KB).
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void ConvSiluRows(float* x, long xStride, float** hist, float* w, float* dst, int n, int tokens)
    {
        var vOne = Vector256.Create(1f);
        var vNegZero = Vector256.Create(-0.0f);
        float* w0 = w, w1 = w + n, w2 = w1 + n, w3 = w2 + n;
        float* s0 = hist[0], s1 = hist[1], s2 = hist[2];
        for (var t = 0; t < tokens; t++, x += xStride, dst += n)
        {
            for (var c = 0; c < n; c += 8)
            {
                var acc = Fma.MultiplyAdd(Avx.LoadVector256(s0 + c), Avx.LoadVector256(w0 + c),
                    Fma.MultiplyAdd(Avx.LoadVector256(s1 + c), Avx.LoadVector256(w1 + c),
                        Fma.MultiplyAdd(Avx.LoadVector256(s2 + c), Avx.LoadVector256(w2 + c),
                            Avx.Multiply(Avx.LoadVector256(x + c), Avx.LoadVector256(w3 + c)))));
                Avx.Store(dst + c, Avx.Divide(acc, Avx.Add(vOne, GgmlQuant.FastExp256(Avx.Xor(acc, vNegZero)))));
            }
            s0 = s1; s1 = s2; s2 = x;
        }
        hist[0] = s0; hist[1] = s1; hist[2] = s2;
    }

    /// <summary>Copy 4 values per channel from src [n][4] to dst [4][n], n % 8 == 0.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Deinterleave4(float* src, float* dst, int n)
    {
        for (var c = 0; c < n; c += 8, src += 32)
        {
            var c04 = Vector256.Create(Sse.LoadVector128(src), Sse.LoadVector128(src + 16));
            var c15 = Vector256.Create(Sse.LoadVector128(src + 4), Sse.LoadVector128(src + 20));
            var c26 = Vector256.Create(Sse.LoadVector128(src + 8), Sse.LoadVector128(src + 24));
            var c37 = Vector256.Create(Sse.LoadVector128(src + 12), Sse.LoadVector128(src + 28));
            var lo01 = Avx.UnpackLow(c04, c15);
            var hi01 = Avx.UnpackHigh(c04, c15);
            var lo23 = Avx.UnpackLow(c26, c37);
            var hi23 = Avx.UnpackHigh(c26, c37);
            Avx.Store(dst + c, Avx.Shuffle(lo01, lo23, 0b01_00_01_00));
            Avx.Store(dst + n + c, Avx.Shuffle(lo01, lo23, 0b11_10_11_10));
            Avx.Store(dst + 2 * n + c, Avx.Shuffle(hi01, hi23, 0b01_00_01_00));
            Avx.Store(dst + 3 * n + c, Avx.Shuffle(hi01, hi23, 0b11_10_11_10));
        }
    }

    /// <summary>Copy 3 values per channel from src [n][3] to dst [3][n], n % 8 == 0.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Deinterleave3(float* src, float* dst, int n)
    {
        for (var c = 0; c < n; c += 8, src += 24)
        {
            var x0 = Vector256.Create(Sse.LoadVector128(src), Sse.LoadVector128(src + 12)); // a0 b0 c0 a1
            var x1 = Vector256.Create(Sse.LoadVector128(src + 4), Sse.LoadVector128(src + 16)); // b1 c1 a2 b2
            var x2 = Vector256.Create(Sse.LoadVector128(src + 8), Sse.LoadVector128(src + 20)); // c2 a3 b3 c3
            var bc01 = Avx.Shuffle(x0, x1, 0b01_00_10_01);
            var ab23 = Avx.Shuffle(x1, x2, 0b10_01_11_10);
            Avx.Store(dst + c, Avx.Shuffle(x0, ab23, 0b10_00_11_00));
            Avx.Store(dst + n + c, Avx.Shuffle(bc01, ab23, 0b11_01_10_00));
            Avx.Store(dst + 2 * n + c, Avx.Shuffle(bc01, x2, 0b11_00_11_01));
        }
    }

    /// <summary>Inverse of <see cref="Deinterleave3"/> for 3 separate rows.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Interleave3(float** rows, float* dst, int n)
    {
        for (var i = 0; i < n; i += 8, dst += 24)
        {
            var a = Avx.LoadVector256(rows[0] + i);
            var b = Avx.LoadVector256(rows[1] + i);
            var c = Avx.LoadVector256(rows[2] + i);
            var ab = Avx.Shuffle(a, b, 0b10_00_10_00); // a0 a2 b0 b2
            var bc = Avx.Shuffle(b, c, 0b11_01_11_01); // b1 b3 c1 c3
            var ca = Avx.Shuffle(c, a, 0b11_01_10_00); // c0 c2 a1 a3
            var x0 = Avx.Shuffle(ab, ca, 0b10_00_10_00);
            var x1 = Avx.Shuffle(bc, ab, 0b11_01_10_00);
            var x2 = Avx.Shuffle(ca, bc, 0b11_01_11_01);
            Sse.Store(dst, x0.GetLower());
            Sse.Store(dst + 4, x1.GetLower());
            Sse.Store(dst + 8, x2.GetLower());
            Avx.ExtractVector128(x0, 1).Store(dst + 12);
            Avx.ExtractVector128(x1, 1).Store(dst + 16);
            Avx.ExtractVector128(x2, 1).Store(dst + 20);
        }
    }

    /// <summary>
    /// One V head for all tokens: L2Norm of q and k, recurrence, and gated RMSNorm, in chunks that stay in the private caches of the worker. With ConvWeight
    /// set, the causal Conv1D of the q, k and v channels of the head runs here too, so its output does not move to another core.
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeGdnAndNormHeadBatch(ref GdnBatchTask s, int hv)
    {
        var headDim = s.HeadDim;
        var nTok = s.NTok;
        var keyDim = s.NKHeads * headDim;
        var valDim = s.NVHeads * headDim;
        var convDim = keyDim * 2 + valDim;
        var m = s.SsmState + (long)hv * headDim * headDim;
        var rmsEps = s.RmsEps;
        var scale = s.Scale;
        var fused = s.ConvWeight != null;
        var hasAvxFma = Avx2.IsSupported && Fma.IsSupported && headDim >= 16;

        // First channel of the q, k and v segment of this head.
        var segments = stackalloc long[3];
        segments[0] = hv % s.NKHeads * headDim;
        segments[1] = keyDim + segments[0];
        segments[2] = 2 * keyDim + hv * headDim;

        // Up to 32 tokens per chunk (32 KB of q and k fits in L2 while the current state rows stay pinned in L1D!)
        var maxChunk = Math.Min(nTok, Math.Clamp(4096 / headDim, 1, 32));
        var chunkFloats = maxChunk * headDim;
        var scratchFloats = 3 * chunkFloats + (fused ? chunkFloats + (2 * GdnBlockTokens + 21) * headDim : 0);
        float* scratch = stackalloc float[scratchFloats + 8];
        var qkChunk = (float*)(((nint)scratch + 31) & ~31); // Panels of the full blocks, then the q rows and the k rows of the remaining tokens.
        var outChunk = qkChunk + 2 * chunkFloats;
        var vChunk = outChunk + chunkFloats;
        var qConv = vChunk + chunkFloats;
        var kConv = qConv + GdnBlockTokens * headDim;
        var weights = kConv + GdnBlockTokens * headDim; // [3 segments][4 taps][headDim]
        float** hist = stackalloc float*[9]; // [3 segments][3 rows]
        float* decayChunk = stackalloc float[maxChunk];
        float* betaChunk = stackalloc float[maxChunk];

        if (fused)
        {
            for (var i = 0; i < 9; i++) hist[i] = weights + (12 + i) * headDim;
            for (var i = 0; i < 3; i++)
            {
                Deinterleave4(s.ConvWeight + segments[i] * 4, weights + i * 4 * headDim, headDim);
                Deinterleave3(s.ConvState + segments[i] * 3, hist[i * 3], headDim);
            }
        }

        for (var t0 = 0; t0 < nTok; t0 += maxChunk)
        {
            var tc = Math.Min(maxChunk, nTok - t0);

            // Batches below the packed GEMM limit run token by token, so that they keep the bits of single-token decode.
            var blocks = hasAvxFma && headDim % 8 == 0 && nTok >= PackedGemm.MinTokens ? tc / GdnBlockTokens : 0;
            var blockTokens = blocks * GdnBlockTokens;
            var restTokens = tc - blockTokens;
            var qRest = qkChunk + 2 * blockTokens * headDim;
            var kRest = qRest + restTokens * headDim;

            // 1. Convolved v rows: from this worker, or from an earlier step.
            var x = (fused ? s.QkvBatch : s.ConvOutBatch) + (long)t0 * convDim;
            var vRows = fused ? vChunk : x + segments[2];
            long vStride = fused ? headDim : convDim;
            if (fused) ConvSiluRows(x + segments[2], convDim, hist + 6, weights + 8 * headDim, vChunk, headDim, tc);

            // 2. The same for Q and K, but normalized into panels or contiguous rows + compute decay/beta.
            for (var lt = 0; lt < tc; lt += GdnBlockTokens, x += (long)GdnBlockTokens * convDim)
            {
                var count = Math.Min(GdnBlockTokens, tc - lt);
                if (fused)
                {
                    ConvSiluRows(x + segments[0], convDim, hist, weights, qConv, headDim, count);
                    ConvSiluRows(x + segments[1], convDim, hist + 3, weights + 4 * headDim, kConv, headDim, count);
                }
                for (var i = 0; i < count; i++)
                {
                    var qSrc = fused ? qConv + i * headDim : x + i * (long)convDim + segments[0];
                    var kSrc = fused ? kConv + i * headDim : x + i * (long)convDim + segments[1];
                    if (lt < blockTokens)
                    {
                        var kPanel = qkChunk + 2 * lt * headDim + i * 8;
                        L2NormTo(kSrc, kPanel, 8 * GdnPanelRows, headDim, rmsEps);
                        L2NormTo(qSrc, kPanel + 8 * GdnBlockTokens, 8 * GdnPanelRows, headDim, rmsEps);
                    }
                    else
                    {
                        var row = (lt - blockTokens + i) * headDim;
                        L2NormTo(qSrc, qRest + row, 8, headDim, rmsEps);
                        L2NormTo(kSrc, kRest + row, 8, headDim, rmsEps);
                    }
                    ComputeGdnGates(ref s, hv, t0 + lt + i, out decayChunk[lt + i], out betaChunk[lt + i]);
                }
            }

            // 3. Row-outer, token-inner L1-resident recurrence: full blocks, then the remaining tokens one by one.
            if (blocks > 0)
                ComputeGdnBlocksAvx2(m, qkChunk, decayChunk, betaChunk, vRows, vStride, outChunk, headDim, blocks, scale);
            if (restTokens > 0)
            {
                float* decayRest = decayChunk + blockTokens, betaRest = betaChunk + blockTokens;
                float* vRest = vRows + blockTokens * vStride, outRest = outChunk + blockTokens * headDim;
                if (hasAvxFma) ComputeGdnChunkAvx2(m, kRest, qRest, decayRest, betaRest, vRest, outRest, headDim, restTokens, vStride, scale);
                else ComputeGdnChunkScalar(m, kRest, qRest, decayRest, betaRest, vRest, outRest, headDim, restTokens, vStride, scale);
            }

            // 4. Gated RMSNorm: attnOut = RMSNorm(out, ssmNormW) * SiLU(z) inside the SAME barrier!
            for (var lt = 0; lt < tc; lt++)
            {
                var off = (long)(t0 + lt) * valDim + hv * headDim;
                GatedRmsNorm(outChunk + lt * headDim, s.SsmNormW, s.ZBatch + off, s.AttnOutBatch + off, headDim, rmsEps);
            }
        }

        if (fused)
            for (var i = 0; i < 3; i++) Interleave3(hist + i * 3, s.ConvState + segments[i] * 3, headDim);
    }

    /// <summary>The recurrent states of one sequence of a lockstep step.</summary>
    internal struct DeltaNetState
    {
        public float* Conv, Ssm;
    }

    private struct GdnMultiSeqTask
    {
        public GdnBatchTask* Sequences;
        public long* Claimed; // One bit per unit. Unit = sequence * NVHeads + head.
        public int Units;
    }

    private static void GdnMultiSeqWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(GdnMultiSeqTask*)state;
        for (var u = tid; u < s.Units; u += nThreads) ClaimAndCompute(ref s, u);

        // Then the units that no worker has started. Each worker looks from its own point, so that two workers rarely want the same unit.
        var first = (int)((long)tid * s.Units / nThreads);
        for (var i = 0; i < s.Units; i++) ClaimAndCompute(ref s, first + i < s.Units ? first + i : first + i - s.Units);

        static void ClaimAndCompute(ref GdnMultiSeqTask s, int unit)
        {
            ref var claimed = ref s.Claimed[unit >> 6];
            var bit = 1L << unit;
            if ((Volatile.Read(ref claimed) & bit) != 0 || (Interlocked.Or(ref claimed, bit) & bit) != 0) return;
            var heads = s.Sequences->NVHeads;
            ComputeGdnAndNormHeadBatch(ref s.Sequences[unit / heads], unit % heads);
        }
    }

    /// <summary>
    /// <see cref="ConvGatedDeltaNetAndNormBatch"/> for the next token of several sequences. All heads of all sequences share one dispatch.
    /// The shape must satisfy <see cref="FusesDeltaNetConv"/>.
    /// </summary>
    internal static void ConvGatedDeltaNetAndNormMultiSeq(
        float* qkvBatch, float* convWeight, float* zBatch, float* alphaBatch, float* betaBatch,
        float* ssmA, float* dtBias, float* ssmNormW, DeltaNetState* states, float* attnOutBatch,
        int nKHeads, int nVHeads, int headDim, int sequences, float rmsEps, int threads)
    {
        var valDim = nVHeads * headDim;
        var convDim = 2 * nKHeads * headDim + valDim;
        var tasks = stackalloc GdnBatchTask[sequences];
        for (var b = 0; b < sequences; b++)
        {
            tasks[b] = new GdnBatchTask
            {
                QkvBatch = qkvBatch + (long)b * convDim, ConvState = states[b].Conv, ConvWeight = convWeight, ZBatch = zBatch + (long)b * valDim,
                AlphaBatch = alphaBatch + (long)b * nVHeads, BetaBatch = betaBatch + (long)b * nVHeads,
                SsmA = ssmA, DtBias = dtBias, SsmNormW = ssmNormW, SsmState = states[b].Ssm, AttnOutBatch = attnOutBatch + (long)b * valDim,
                NKHeads = nKHeads, NVHeads = nVHeads, HeadDim = headDim, NTok = 1,
                RmsEps = rmsEps, Scale = 1f / MathF.Sqrt(headDim)
            };
        }

        var units = sequences * nVHeads;
        var claimedWords = (units + 63) / 64;
        var claimed = stackalloc long[claimedWords];
        new Span<long>(claimed, claimedWords).Clear();
        var task = new GdnMultiSeqTask { Sequences = tasks, Claimed = claimed, Units = units };
        if (threads <= 1) GdnMultiSeqWorker(0, 1, &task);
        else CpuWorkerPool.Shared.Run(Math.Min(threads, units), &GdnMultiSeqWorker, &task, workSharing: true);
    }

    private static void GdnBatchWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(GdnBatchTask*)state;
        if (s.NVHeads <= 64)
        {
            for (int hv; (hv = ClaimHead(ref s.ClaimedHeads, s.NVHeads, tid, nThreads)) >= 0;)
                ComputeGdnAndNormHeadBatch(ref s, hv);
            return;
        }
        for (var hv = tid; hv < s.NVHeads; hv += nThreads)
            ComputeGdnAndNormHeadBatch(ref s, hv);
    }

    /// <summary>
    /// True when <see cref="ConvGatedDeltaNetAndNormBatch"/> runs the convolution inside the head workers and does not use its convOutBatch. This needs one K head
    /// per V head, so that each worker owns its q, k and v channels, and the shape of the vector kernel.
    /// </summary>
    internal static bool FusesDeltaNetConv(int nKHeads, int nVHeads, int headDim, int kernelSize) =>
        Avx2.IsSupported && Fma.IsSupported && nKHeads == nVHeads && kernelSize == 4 && headDim % 8 == 0 && headDim is >= 16 and <= 512;

    /// <summary>Causal Conv1D + SiLU of q, k and v, L2Norm, Gated DeltaNet, and gated RMSNorm for successive tokens of one sequence.</summary>
    internal static void ConvGatedDeltaNetAndNormBatch(
        float* qkvBatch, float* convState, float* convWeight, float* convOutBatch, int kernelSize,
        float* zBatch, float* alphaBatch, float* betaBatch,
        float* ssmA, float* dtBias, float* ssmNormW, float* ssmState, float* attnOutBatch,
        int nKHeads, int nVHeads, int headDim, int nTok, float rmsEps, int threads)
    {
        if (!FusesDeltaNetConv(nKHeads, nVHeads, headDim, kernelSize))
        {
            CausalConv1DBatch(qkvBatch, convState, convWeight, convOutBatch, (2 * nKHeads + nVHeads) * headDim, kernelSize, nTok, applySilu: true, threads);
            GatedDeltaNetAndNormBatch(convOutBatch, zBatch, alphaBatch, betaBatch, ssmA, dtBias, ssmNormW, ssmState, attnOutBatch,
                nKHeads, nVHeads, headDim, nTok, rmsEps, threads);
            return;
        }
        var task = new GdnBatchTask
        {
            QkvBatch = qkvBatch, ConvState = convState, ConvWeight = convWeight, ZBatch = zBatch, AlphaBatch = alphaBatch, BetaBatch = betaBatch,
            SsmA = ssmA, DtBias = dtBias, SsmNormW = ssmNormW, SsmState = ssmState, AttnOutBatch = attnOutBatch,
            NKHeads = nKHeads, NVHeads = nVHeads, HeadDim = headDim, NTok = nTok,
            RmsEps = rmsEps, Scale = 1f / MathF.Sqrt(headDim)
        };
        RunGdnBatch(&task, threads);
    }

    /// <summary>Single-barrier head-parallel L2Norm + L1-resident Gated DeltaNet + AVX2 Gated RMSNorm across all tokens.</summary>
    internal static void GatedDeltaNetAndNormBatch(
        float* convOutBatch, float* zBatch, float* alphaBatch, float* betaBatch,
        float* ssmA, float* dtBias, float* ssmNormW, float* ssmState, float* attnOutBatch,
        int nKHeads, int nVHeads, int headDim, int nTok, float rmsEps, int threads)
    {
        var task = new GdnBatchTask
        {
            ConvOutBatch = convOutBatch, ZBatch = zBatch, AlphaBatch = alphaBatch, BetaBatch = betaBatch,
            SsmA = ssmA, DtBias = dtBias, SsmNormW = ssmNormW, SsmState = ssmState, AttnOutBatch = attnOutBatch,
            NKHeads = nKHeads, NVHeads = nVHeads, HeadDim = headDim, NTok = nTok,
            RmsEps = rmsEps, Scale = 1f / MathF.Sqrt(headDim)
        };
        RunGdnBatch(&task, threads);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunGdnBatch(GdnBatchTask* task, int threads)
    {
        var nVHeads = task->NVHeads;
        if (threads <= 1 || nVHeads <= 1)
        {
            for (var hv = 0; hv < nVHeads; hv++) ComputeGdnAndNormHeadBatch(ref *task, hv);
        }
        else
        {
            CpuWorkerPool.Shared.Run(Math.Min(threads, nVHeads), &GdnBatchWorker, task, workSharing: nVHeads <= 64);
        }
    }

    private struct GdnTask
    {
        public float* Q, K, V, G, Beta, SsmState, AttnOut;
        public int NKHeads, NVHeads, HeadDim, StatePerHead;
        public float Scale;
        private fixed long _pad[8];
        public long ClaimedHeads;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeGdnHead(ref GdnTask s, int hv)
    {
        var headDim = s.HeadDim;
        var hk = hv % s.NKHeads;
        var qh = s.Q + hk * headDim;
        var kh = s.K + hk * headDim;
        var vh = s.V + hv * headDim;
        var outH = s.AttnOut + hv * headDim;
        var m = s.SsmState + hv * s.StatePerHead;
        var decay = MathF.Exp(s.G[hv]);
        var betaVal = s.Beta[hv];

        ScaleInPlace(m, s.StatePerHead, decay);

        for (var j = 0; j < headDim; j++)
        {
            var row = m + j * headDim;
            var pred = GgmlQuant.VecDotF32(row, kh, headDim);
            var delta = (vh[j] - pred) * betaVal;
            MulAddInPlace(row, kh, delta, headDim);
            outH[j] = GgmlQuant.VecDotF32(row, qh, headDim) * s.Scale;
        }
    }

    private static void GdnWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(GdnTask*)state;
        if (s.NVHeads <= 64)
        {
            for (int hv; (hv = ClaimHead(ref s.ClaimedHeads, s.NVHeads, tid, nThreads)) >= 0;)
                ComputeGdnHead(ref s, hv);
            return;
        }
        for (var hv = tid; hv < s.NVHeads; hv += nThreads)
            ComputeGdnHead(ref s, hv);
    }

    /// <summary>Qwen3.5 Gated DeltaNet recurrent step for one token across all V heads (exact match to ggml_compute_forward_gated_delta_net).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GatedDeltaNetStep(
        float* q,
        float* k,
        float* v,
        float* g,
        float* beta,
        float* ssmState,
        float* attnOut,
        int nKHeads,
        int nVHeads,
        int headDim,
        int threads)
    {
        var task = new GdnTask
        {
            Q = q, K = k, V = v, G = g, Beta = beta, SsmState = ssmState, AttnOut = attnOut,
            NKHeads = nKHeads, NVHeads = nVHeads, HeadDim = headDim,
            StatePerHead = headDim * headDim, Scale = 1f / MathF.Sqrt(headDim)
        };

        if (threads <= 1 || nVHeads <= 2)
        {
            for (var hv = 0; hv < nVHeads; hv++) ComputeGdnHead(ref task, hv);
        }
        else
        {
            CpuWorkerPool.Shared.Run(Math.Min(threads, nVHeads), &GdnWorker, &task, workSharing: nVHeads <= 64);
        }
    }
}
