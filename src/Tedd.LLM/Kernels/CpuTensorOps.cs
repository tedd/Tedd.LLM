// Purpose: multi-threaded AVX2/FMA CPU tensor operations for all six supported LLM architectures.
// Responsibilities: implement parallel quantized MatVec/MatMul, fused QKV and FFN Gate+Up+Act projections, RMSNorm, L2Norm, RoPE, SwiGLU/GeGLU, GQA/SWA Attention, LFM2 ShortConv, and Qwen3.5 Gated DeltaNet.
// Design intent: zero-allocation spin-barrier threading (PAR-01/PAR-04/PAR-05), aligned scratch reuse (MEM-05), and unswitched quantized inner loops (JIT-11).
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Gguf;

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
public static unsafe class CpuTensorOps
{
    /// <summary>When true, bypass Q8 activation quantization and use exact F32 dequantized dot products for numerical verification.</summary>
    public static bool UseExactFloat32Dot;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool NeedsQ8K(GgmlType type, int k) =>
        !UseExactFloat32Dot && type is GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K && (k % 256 == 0);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool NeedsQ80(GgmlType type, int k) =>
        !UseExactFloat32Dot && type is GgmlType.Q8_0 or GgmlType.Q5_0 or GgmlType.Q4_0 && (k % 32 == 0);

    // =========================================================================
    // Unswitched per-type row-range kernels (JIT-11: hoist type switch out of row loop)
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeMatVecRows(
        GgmlType type, byte* wPtr, long rowBytes, float* x, BlockQ8_1* q81, BlockQ8_K* q8k,
        float* output, float* bias, int k, int r0, int r1)
    {
        if (bias == null)
        {
            switch (type)
            {
                case GgmlType.Q4_K when q8k != null:
                {
                    var r = r0;
                    for (; r <= r1 - 2; r += 2)
                        GgmlQuant.MatVec2RowsQ4_K_Q8_K(wPtr + r * rowBytes, rowBytes, q8k, k, output + r);
                    for (; r < r1; r++)
                        output[r] = GgmlQuant.VecDotQ4_K_Q8_K((BlockQ4_K*)(wPtr + r * rowBytes), q8k, k);
                    return;
                }
                case GgmlType.Q6_K when q8k != null:
                {
                    var r = r0;
                    for (; r <= r1 - 2; r += 2)
                        GgmlQuant.MatVec2RowsQ6_K_Q8_K(wPtr + r * rowBytes, rowBytes, q8k, k, output + r);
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
                        GgmlQuant.MatVec4RowsQ8_0_Q8_1(wPtr + r * rowBytes, rowBytes, q81, k, output + r);
                    for (; r < r1; r++)
                        output[r] = GgmlQuant.VecDotQ8_0_Q8_1((BlockQ8_0*)(wPtr + r * rowBytes), q81, k);
                    return;
                }
                case GgmlType.Q5_0 when q81 != null:
                {
                    var r = r0;
                    for (; r <= r1 - 4; r += 4)
                        GgmlQuant.MatVec4RowsQ5_0_Q8_1(wPtr + r * rowBytes, rowBytes, q81, k, output + r);
                    for (; r < r1; r++)
                        output[r] = GgmlQuant.VecDotQ5_0_Q8_1((BlockQ5_0*)(wPtr + r * rowBytes), q81, k);
                    return;
                }
                case GgmlType.Q4_0 when q81 != null:
                {
                    var r = r0;
                    for (; r <= r1 - 4; r += 4)
                        GgmlQuant.MatVec4RowsQ4_0_Q8_1(wPtr + r * rowBytes, rowBytes, q81, k, output + r);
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
        ComputeMatVecRows(type, wPtr, rowBytes, x, q81, q8k, output, null, k, r0, r1);
        for (var r = r0; r < r1; r++) output[r] += bias[r];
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
    private static void ApplyAct8(float* gTmp, float* uTmp, float* dst8, bool isGelu)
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
        Avx2.IsSupported && Fma.IsSupported && type is GgmlType.Q4_K or GgmlType.Q6_K or GgmlType.Q5_0 or GgmlType.Q8_0 or GgmlType.Q4_0;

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
            ComputeMatVecRows(s.Type, s.WPtr, s.RowBytes, s.X, s.Q81, s.Q8K, s.Output, s.Bias, s.K, r0, r1);
        }
    }

    /// <summary>Parallel quantized matrix-vector multiply: out[M] = W[M x K] * x[K].</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MatVec(GgufTensorInfo weight, float* x, float* output, int threads, float* bias = null)
    {
        var k = checked((int)weight.Ne0);
        var m = checked((int)weight.Ne1);
        var type = weight.Type;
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
                if (needsQ8K)
                {
                    q8k = (BlockQ8_K*)pool.GetAlignedScratchA((nuint)(k / 256) * (nuint)sizeof(BlockQ8_K));
                    GgmlQuant.QuantizeRowQ8_K(x, q8k, k);
                }
                else if (needsQ81)
                {
                    q81 = (BlockQ8_1*)pool.GetAlignedScratchA((nuint)(k / 32) * (nuint)sizeof(BlockQ8_1));
                    GgmlQuant.QuantizeRowQ8_1(x, q81, k);
                }

                if (threads <= 1 || m < 64)
                {
                    ComputeMatVecRows(type, weight.DataPointer, weight.RowBytes, x, q81, q8k, output, bias, k, 0, m);
                }
                else
                {
                    var chunk = m >= 16384 ? 128 : (m >= 2048 ? 64 : 32);
                    var task = new MatVecTask
                    {
                        WPtr = weight.DataPointer,
                        RowBytes = weight.RowBytes,
                        X = x,
                        Q81 = q81,
                        Q8K = q8k,
                        Output = output,
                        Bias = bias,
                        K = k,
                        M = m,
                        Chunk = chunk,
                        Type = type,
                        NextRow = 0
                    };
                    pool.RunOwned(Math.Min(threads, (m + chunk - 1) / chunk), &MatVecWorker, &task);
                }
                return;
            }

            if (needsQ8K) rentedQ8K = ArrayPool<BlockQ8_K>.Shared.Rent(k / 256);
            else if (needsQ81) rentedQ81 = ArrayPool<BlockQ8_1>.Shared.Rent(k / 32);
            fixed (BlockQ8_K* pK = rentedQ8K)
            fixed (BlockQ8_1* p1 = rentedQ81)
            {
                if (needsQ8K) { q8k = pK; GgmlQuant.QuantizeRowQ8_K(x, q8k, k); }
                else if (needsQ81) { q81 = p1; GgmlQuant.QuantizeRowQ8_1(x, q81, k); }
                ComputeMatVecRows(type, weight.DataPointer, weight.RowBytes, x, q81, q8k, output, bias, k, 0, m);
            }
        }
        finally
        {
            if (acquired) pool.Release();
            if (rentedQ8K != null) ArrayPool<BlockQ8_K>.Shared.Return(rentedQ8K);
            if (rentedQ81 != null) ArrayPool<BlockQ8_1>.Shared.Return(rentedQ81);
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
        if (tokenCount == 1)
        {
            MatVec(weight, xBatch, outputBatch, threads, bias);
            return;
        }

        var k = checked((int)weight.Ne0);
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
                pool.RunOwned(Math.Min(Math.Max(1, threads), (m + chunk - 1) / chunk), &MatMulWorker, &mt);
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

            if (s.TokenCount == 1)
            {
                if (g0 < qEnd)
                    ComputeMatVecRows(s.Tq, s.Wq, s.RbQ, s.XBatch, s.Q81, s.Q8K, s.OutQ, s.Bq, s.K, g0, Math.Min(g1, qEnd));
                if (g1 > qEnd && g0 < kEnd)
                    ComputeMatVecRows(s.Tk, s.Wk, s.RbK, s.XBatch, s.Q81, s.Q8K, s.OutK, s.Bk, s.K, Math.Max(g0, qEnd) - qEnd, Math.Min(g1, kEnd) - qEnd);
                if (g1 > kEnd && s.Wv != null)
                    ComputeMatVecRows(s.Tv, s.Wv, s.RbV, s.XBatch, s.Q81, s.Q8K, s.OutV, s.Bv, s.K, Math.Max(g0, kEnd) - kEnd, g1 - kEnd);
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
        float* biasQ = null, float* biasK = null, float* biasV = null)
    {
        var k = checked((int)wQ.Ne0);
        var mQ = checked((int)wQ.Ne1);
        var mK = checked((int)wK.Ne1);
        var mV = wV != null ? checked((int)wV.Ne1) : 0;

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
            if (tokenCount == 1)
            {
                if (needsQ8K) { q8k = (BlockQ8_K*)pool.GetAlignedScratchA((nuint)blocksPerTokK * (nuint)sizeof(BlockQ8_K)); GgmlQuant.QuantizeRowQ8_K(xBatch, q8k, k); }
                if (needsQ81) { q81 = (BlockQ8_1*)pool.GetAlignedScratchB((nuint)blocksPerTok0 * (nuint)sizeof(BlockQ8_1)); GgmlQuant.QuantizeRowQ8_1(xBatch, q81, k); }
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
            var chunk = tokenCount == 1 ? 32 : 16;
            var task = new FusedQkvTask
            {
                Wq = wQ.DataPointer, RbQ = wQ.RowBytes, Tq = wQ.Type, Mq = mQ, Bq = biasQ, OutQ = outQ,
                Wk = wK.DataPointer, RbK = wK.RowBytes, Tk = wK.Type, Mk = mK, Bk = biasK, OutK = outK,
                Wv = wV != null ? wV.DataPointer : null, RbV = wV?.RowBytes ?? 0, Tv = wV?.Type ?? GgmlType.F32, Mv = mV, Bv = biasV, OutV = outV,
                XBatch = xBatch, Q81 = q81, Q8K = q8k, P81 = p81, P8K = p8k, K = k, TokenCount = tokenCount,
                BlocksPerTok0 = blocksPerTok0, BlocksPerTokK = blocksPerTokK, Chunk = chunk, NextRow = 0
            };
            pool.RunOwned(Math.Min(Math.Max(1, threads), (totalRows + chunk - 1) / chunk), &FusedQkvWorker, &task);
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

    private static void ComputeFusedGateUpRange(ref FusedGateUpTask s, int r0, int r1)
    {
        var k = s.K;
        var isGelu = s.IsGelu;
        var wGate = s.WGate;
        var wUp = s.WUp;
        var rbGate = s.RbGate;
        var rbUp = s.RbUp;

        if (s.TokenCount == 1)
        {
            var outAct = s.OutAct;
            float* gBuf = stackalloc float[4];
            float* uBuf = stackalloc float[4];
            if (s.TGate == s.TUp)
            {
                switch (s.TGate)
                {
                    case GgmlType.Q4_K when s.Q8K != null:
                    {
                        var r = r0;
                        for (; r <= r1 - 2; r += 2)
                        {
                            GgmlQuant.MatVec2RowsQ4_K_Q8_K(wGate + r * rbGate, rbGate, s.Q8K, k, gBuf);
                            GgmlQuant.MatVec2RowsQ4_K_Q8_K(wUp + r * rbUp, rbUp, s.Q8K, k, uBuf);
                            outAct[r] = ApplyAct(gBuf[0], uBuf[0], isGelu);
                            outAct[r + 1] = ApplyAct(gBuf[1], uBuf[1], isGelu);
                        }
                        for (; r < r1; r++)
                            outAct[r] = ApplyAct(GgmlQuant.VecDotQ4_K_Q8_K((BlockQ4_K*)(wGate + r * rbGate), s.Q8K, k), GgmlQuant.VecDotQ4_K_Q8_K((BlockQ4_K*)(wUp + r * rbUp), s.Q8K, k), isGelu);
                        return;
                    }
                    case GgmlType.Q5_0 when s.Q81 != null:
                    {
                        var r = r0;
                        for (; r <= r1 - 4; r += 4)
                        {
                            GgmlQuant.MatVec4RowsQ5_0_Q8_1(wGate + r * rbGate, rbGate, s.Q81, k, gBuf);
                            GgmlQuant.MatVec4RowsQ5_0_Q8_1(wUp + r * rbUp, rbUp, s.Q81, k, uBuf);
                            outAct[r] = ApplyAct(gBuf[0], uBuf[0], isGelu);
                            outAct[r + 1] = ApplyAct(gBuf[1], uBuf[1], isGelu);
                            outAct[r + 2] = ApplyAct(gBuf[2], uBuf[2], isGelu);
                            outAct[r + 3] = ApplyAct(gBuf[3], uBuf[3], isGelu);
                        }
                        for (; r < r1; r++)
                            outAct[r] = ApplyAct(GgmlQuant.VecDotQ5_0_Q8_1((BlockQ5_0*)(wGate + r * rbGate), s.Q81, k), GgmlQuant.VecDotQ5_0_Q8_1((BlockQ5_0*)(wUp + r * rbUp), s.Q81, k), isGelu);
                        return;
                    }
                    case GgmlType.Q8_0 when s.Q81 != null:
                    {
                        var r = r0;
                        for (; r <= r1 - 4; r += 4)
                        {
                            GgmlQuant.MatVec4RowsQ8_0_Q8_1(wGate + r * rbGate, rbGate, s.Q81, k, gBuf);
                            GgmlQuant.MatVec4RowsQ8_0_Q8_1(wUp + r * rbUp, rbUp, s.Q81, k, uBuf);
                            outAct[r] = ApplyAct(gBuf[0], uBuf[0], isGelu);
                            outAct[r + 1] = ApplyAct(gBuf[1], uBuf[1], isGelu);
                            outAct[r + 2] = ApplyAct(gBuf[2], uBuf[2], isGelu);
                            outAct[r + 3] = ApplyAct(gBuf[3], uBuf[3], isGelu);
                        }
                        for (; r < r1; r++)
                            outAct[r] = ApplyAct(GgmlQuant.VecDotQ8_0_Q8_1((BlockQ8_0*)(wGate + r * rbGate), s.Q81, k), GgmlQuant.VecDotQ8_0_Q8_1((BlockQ8_0*)(wUp + r * rbUp), s.Q81, k), isGelu);
                        return;
                    }
                    case GgmlType.Q6_K when s.Q8K != null:
                    {
                        var r = r0;
                        for (; r <= r1 - 2; r += 2)
                        {
                            GgmlQuant.MatVec2RowsQ6_K_Q8_K(wGate + r * rbGate, rbGate, s.Q8K, k, gBuf);
                            GgmlQuant.MatVec2RowsQ6_K_Q8_K(wUp + r * rbUp, rbUp, s.Q8K, k, uBuf);
                            outAct[r] = ApplyAct(gBuf[0], uBuf[0], isGelu);
                            outAct[r + 1] = ApplyAct(gBuf[1], uBuf[1], isGelu);
                        }
                        for (; r < r1; r++)
                            outAct[r] = ApplyAct(GgmlQuant.VecDotQ6_K_Q8_K((BlockQ6_K*)(wGate + r * rbGate), s.Q8K, k), GgmlQuant.VecDotQ6_K_Q8_K((BlockQ6_K*)(wUp + r * rbUp), s.Q8K, k), isGelu);
                        return;
                    }
                }
            }

            for (var r = r0; r < r1; r++)
            {
                var g = GgmlQuant.VecDot(s.TGate, wGate + r * rbGate, s.XBatch, null, s.Q8K, k);
                var u = GgmlQuant.VecDot(s.TUp, wUp + r * rbUp, s.XBatch, null, s.Q8K, k);
                outAct[r] = ApplyAct(g, u, isGelu);
            }
            return;
        }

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
        int tokenCount, bool isGelu, int threads)
    {
        var k = checked((int)wGate.Ne0);
        var m = checked((int)wGate.Ne1);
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
            if (tokenCount == 1)
            {
                if (needsQ8K) { q8k = (BlockQ8_K*)pool.GetAlignedScratchA((nuint)blocksPerTokK * (nuint)sizeof(BlockQ8_K)); GgmlQuant.QuantizeRowQ8_K(xBatch, q8k, k); }
                if (needsQ81) { q81 = (BlockQ8_1*)pool.GetAlignedScratchB((nuint)blocksPerTok0 * (nuint)sizeof(BlockQ8_1)); GgmlQuant.QuantizeRowQ8_1(xBatch, q81, k); }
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

            var chunk = tokenCount == 1 ? 32 : 16;
            var task = new FusedGateUpTask
            {
                WGate = wGate.DataPointer, RbGate = wGate.RowBytes, TGate = wGate.Type,
                WUp = wUp.DataPointer, RbUp = wUp.RowBytes, TUp = wUp.Type,
                XBatch = xBatch, Q81 = q81, Q8K = q8k, P81 = p81, P8K = p8k, OutAct = outAct,
                K = k, M = m, TokenCount = tokenCount,
                BlocksPerTok0 = blocksPerTok0, BlocksPerTokK = blocksPerTokK,
                Chunk = chunk, IsGelu = isGelu, NextRow = 0
            };
            pool.RunOwned(Math.Min(Math.Max(1, threads), (m + chunk - 1) / chunk), &FusedGateUpWorker, &task);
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
        for (var i = 0; i < n; i++)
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
        for (var i = 0; i < n; i++)
        {
            var x = data[i];
            data[i] = x / (1f + MathF.Exp(-x));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Softplus(float x) => x > 20f ? x : MathF.Log(1f + MathF.Exp(x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ApplyRoPEWithTables(float* data, int nHeads, int headDim, int half, RopeMode mode, float* cosBuf, float* sinBuf)
    {
        if (mode == RopeMode.Normal)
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
    }

    private static void RmsNormBatchWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(BatchNormTask*)state;
        var per = (s.NTok + nThreads - 1) / nThreads;
        var t0 = tid * per;
        if (t0 >= s.NTok) return;
        var t1 = Math.Min(s.NTok, t0 + per);
        var dim = s.Dim;
        for (var t = t0; t < t1; t++)
        {
            var off = (long)t * dim;
            if (s.Proj != null) AddInPlace(s.X + off, s.Proj + off, dim);
            if (s.Dst != null) RmsNorm(s.X + off, s.Weight, s.Dst + off, dim, s.Eps);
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
        CpuWorkerPool.Shared.Run(Math.Min(threads, nTok), &RmsNormBatchWorker, &task);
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
        CpuWorkerPool.Shared.Run(Math.Min(threads, nTok), &RmsNormBatchWorker, &task);
    }

    private struct QkNormRopeKvTask
    {
        public float* Q, K, V, KCache, VCache, QNormW, KNormW, FreqFactors;
        public int NTok, StartPos, NHeads, NKvHeads, HeadDim, RotDim;
        public float Eps, FreqBase, ThetaScale;
        public RopeMode Mode;
        public bool NormalizeV;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeQkNormRopeKvRange(ref QkNormRopeKvTask s, int t0, int t1)
    {
        var half = s.RotDim / 2;
        float* invFreqs = stackalloc float[half];
        float* cosBuf = stackalloc float[half];
        float* sinBuf = stackalloc float[half];
        var inv = 1.0f;
        var ff = s.FreqFactors;
        for (var i = 0; i < half; i++)
        {
            invFreqs[i] = ff != null ? inv / ff[i] : inv;
            inv *= s.ThetaScale;
        }

        var headDim = s.HeadDim;
        var nHeads = s.NHeads;
        var nKvHeads = s.NKvHeads;
        var qDim = nHeads * headDim;
        var kvDim = nKvHeads * headDim;
        var kvBytes = kvDim * 4L;

        for (var t = t0; t < t1; t++)
        {
            var theta = (float)(s.StartPos + t);
            for (var i = 0; i < half; i++)
                (sinBuf[i], cosBuf[i]) = MathF.SinCos(theta * invFreqs[i]);

            var qT = s.Q + (long)t * qDim;
            if (s.QNormW != null)
                for (var h = 0; h < nHeads; h++)
                    RmsNorm(qT + h * headDim, s.QNormW, qT + h * headDim, headDim, s.Eps);
            ApplyRoPEWithTables(qT, nHeads, headDim, half, s.Mode, cosBuf, sinBuf);

            var kT = s.K + (long)t * kvDim;
            var vT = s.V + (long)t * kvDim;
            if (s.KNormW != null)
                for (var h = 0; h < nKvHeads; h++)
                    RmsNorm(kT + h * headDim, s.KNormW, kT + h * headDim, headDim, s.Eps);
            if (s.NormalizeV)
                for (var h = 0; h < nKvHeads; h++)
                    RmsNorm(vT + h * headDim, null, vT + h * headDim, headDim, s.Eps);
            ApplyRoPEWithTables(kT, nKvHeads, headDim, half, s.Mode, cosBuf, sinBuf);

            var dstOff = (long)(s.StartPos + t) * kvDim;
            Buffer.MemoryCopy(kT, s.KCache + dstOff, kvBytes, kvBytes);
            Buffer.MemoryCopy(vT, s.VCache + dstOff, kvBytes, kvBytes);
        }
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
        float* q, float* k, float* v, float* kCache, float* vCache,
        float* qNormW, float* kNormW, bool normalizeV,
        int nTok, int startPos, int nHeads, int nKvHeads, int headDim, int rotDim,
        float eps, float freqBase, RopeMode mode, float* freqFactors, int threads)
    {
        var task = new QkNormRopeKvTask
        {
            Q = q, K = k, V = v, KCache = kCache, VCache = vCache,
            QNormW = qNormW, KNormW = kNormW, FreqFactors = freqFactors,
            NTok = nTok, StartPos = startPos, NHeads = nHeads, NKvHeads = nKvHeads,
            HeadDim = headDim, RotDim = rotDim, Eps = eps, FreqBase = freqBase,
            ThetaScale = MathF.Pow(freqBase, -2f / rotDim), Mode = mode, NormalizeV = normalizeV
        };
        if (nTok < 8 || threads <= 1)
            ComputeQkNormRopeKvRange(ref task, 0, nTok);
        else
            CpuWorkerPool.Shared.Run(Math.Min(threads, nTok), &QkNormRopeKvWorker, &task);
    }

    // =========================================================================
    // Attention, Softcap, ShortConv, Gated DeltaNet (2-pass AVX2 GQA + LPT work-stealing!)
    // =========================================================================

    private struct GqaTask
    {
        public float* Q, KCache, VCache, AttnOut;
        public int NHeads, HeadsPerKv, HeadDim, KvStride, StartPos, EndPos;
        public float Scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeGqaHead(ref GqaTask s, int h)
    {
        var headDim = s.HeadDim;
        var qh = s.Q + h * headDim;
        var kvh = h / s.HeadsPerKv;
        var outH = s.AttnOut + h * headDim;
        var kvOff = kvh * headDim;
        var kvStride = s.KvStride;
        var kCache = s.KCache;
        var vCache = s.VCache;
        var scale = s.Scale;
        var startPos = s.StartPos;
        var endPos = s.EndPos;
        var attendLen = endPos - startPos;

        // Fast 2-pass AVX2 GQA for attendLen <= 2048: zero ScaleInPlace rescales, AVX2 FastExp256 softmax, register-blocked V accumulation!
        if (attendLen <= 2048 && Avx2.IsSupported && Fma.IsSupported)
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
        int threads)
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
            Q = q, KCache = kCache, VCache = vCache, AttnOut = attnOut,
            NHeads = nHeads, HeadsPerKv = nHeads / nKvHeads, HeadDim = headDim,
            KvStride = nKvHeads * headDim, StartPos = startPos, EndPos = endPos, Scale = scale
        };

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
        public float* Q, KCache, VCache, AttnOut;
        public int NHeads, HeadsPerKv, HeadDim, KvStride, StartPos, NTok, KvLen, SwaWindow;
        public float Scale;
        public long _pad0, _pad1, _pad2, _pad3, _pad4, _pad5, _pad6, _pad7;
        public int NextIdx;
    }

    private static void GqaPrefillWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(GqaPrefillTask*)state;
        var total = s.NTok * s.NHeads;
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
                var t = idx / s.NHeads;
                var h = idx - t * s.NHeads;
                var pos = s.StartPos + t;
                var sp = s.SwaWindow > 0 ? Math.Max(0, pos - s.SwaWindow + 1) : 0;
                var ep = Math.Min(pos + 1, s.KvLen);
                var sub = new GqaTask
                {
                    Q = s.Q + (long)t * qDim,
                    KCache = s.KCache,
                    VCache = s.VCache,
                    AttnOut = s.AttnOut + (long)t * qDim,
                    NHeads = s.NHeads,
                    HeadsPerKv = s.HeadsPerKv,
                    HeadDim = s.HeadDim,
                    KvStride = s.KvStride,
                    StartPos = sp,
                    EndPos = ep,
                    Scale = s.Scale
                };
                ComputeGqaHead(ref sub, h);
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
        int threads)
    {
        if (nTok == 1)
        {
            GqaAttentionSingle(q, kCache, vCache, attnOut, nHeads, nKvHeads, headDim, startPos, kvLen, swaWindow, scale, threads);
            return;
        }

        var task = new GqaPrefillTask
        {
            Q = q, KCache = kCache, VCache = vCache, AttnOut = attnOut,
            NHeads = nHeads, HeadsPerKv = nHeads / nKvHeads, HeadDim = headDim,
            KvStride = nKvHeads * headDim, StartPos = startPos, NTok = nTok,
            KvLen = kvLen, SwaWindow = swaWindow, Scale = scale, NextIdx = 0
        };
        CpuWorkerPool.Shared.Run(Math.Min(Math.Max(1, threads), nTok * nHeads), &GqaPrefillWorker, &task);
    }

    private struct SoftcapTask
    {
        public float* Logits;
        public int N;
        public float Cap;
        public float InvCap;
    }

    private static void SoftcapWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(SoftcapTask*)state;
        var per = (s.N + nThreads - 1) / nThreads;
        var i0 = tid * per;
        if (i0 >= s.N) return;
        var i1 = Math.Min(s.N, i0 + per);
        var p = s.Logits;
        var cap = s.Cap;
        var inv = s.InvCap;
        for (var i = i0; i < i1; i++) p[i] = cap * MathF.Tanh(p[i] * inv);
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
        CpuWorkerPool.Shared.Run(threads, &SoftcapWorker, &task);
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

    private struct GdnTask
    {
        public float* Q, K, V, G, Beta, SsmState, AttnOut;
        public int NKHeads, NVHeads, HeadDim, StatePerHead;
        public float Scale;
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
            CpuWorkerPool.Shared.Run(Math.Min(threads, nVHeads), &GdnWorker, &task);
        }
    }
}
