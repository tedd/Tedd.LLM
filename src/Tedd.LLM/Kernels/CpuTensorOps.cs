// Purpose: multi-threaded AVX2/FMA CPU tensor operations for all six supported LLM architectures.
// Responsibilities: implement parallel quantized MatVec/MatMul, RMSNorm, L2Norm, RoPE (Norm/NeoX/partial/rope_freqs), SwiGLU/GeGLU, Softmax, GQA/SWA Attention, LFM2 ShortConv, and Qwen3.5 Gated DeltaNet.
// Design intent: amortizes quantized weight loads across prefill tokens and threads while remaining bit-exact to llama.cpp math across all architectures.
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

    /// <summary>Parallel quantized matrix-vector multiply: out[M] = W[M x K] * x[K].</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MatVec(GgufTensorInfo weight, float* x, float* output, int threads, float* bias = null)
    {
        var k = checked((int)weight.Ne0);
        var m = checked((int)weight.Ne1);
        var type = weight.Type;
        var wPtr = weight.DataPointer;
        var rowBytes = weight.RowBytes;

        var needsQ8K = !UseExactFloat32Dot && type is GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K && (k % 256 == 0);
        var needsQ80 = !UseExactFloat32Dot && type is GgmlType.Q8_0 or GgmlType.Q5_0 or GgmlType.Q4_0 && (k % 32 == 0);

        BlockQ8_K[] rentedQ8K = null;
        BlockQ8_0[] rentedQ80 = null;
        try
        {
            if (needsQ8K)
            {
                rentedQ8K = ArrayPool<BlockQ8_K>.Shared.Rent(k / 256);
                fixed (BlockQ8_K* q8kPtr = rentedQ8K)
                    GgmlQuant.QuantizeRowQ8_K(x, q8kPtr, k);
            }
            else if (needsQ80)
            {
                rentedQ80 = ArrayPool<BlockQ8_0>.Shared.Rent(k / 32);
                fixed (BlockQ8_0* q80Ptr = rentedQ80)
                    GgmlQuant.QuantizeRowQ8_0(x, q80Ptr, k);
            }

            fixed (BlockQ8_K* q8kPin = rentedQ8K)
            fixed (BlockQ8_0* q80Pin = rentedQ80)
            {
                var q8k = needsQ8K ? q8kPin : null;
                var q80 = needsQ80 ? q80Pin : null;

                if (threads <= 1 || m < 64)
                {
                    for (var r = 0; r < m; r++)
                    {
                        var v = GgmlQuant.VecDot(type, wPtr + r * rowBytes, x, q80, q8k, k);
                        output[r] = bias != null ? v + bias[r] : v;
                    }
                }
                else
                {
                    var chunks = Math.Min(m, threads * 4);
                    var rowsPerChunk = (m + chunks - 1) / chunks;
                    var opts = new ParallelOptions { MaxDegreeOfParallelism = threads };
                    Parallel.For(0, chunks, opts, chunk =>
                    {
                        var r0 = chunk * rowsPerChunk;
                        var r1 = Math.Min(m, r0 + rowsPerChunk);
                        for (var r = r0; r < r1; r++)
                        {
                            var v = GgmlQuant.VecDot(type, wPtr + r * rowBytes, x, q80, q8k, k);
                            output[r] = bias != null ? v + bias[r] : v;
                        }
                    });
                }
            }
        }
        finally
        {
            if (rentedQ8K != null) ArrayPool<BlockQ8_K>.Shared.Return(rentedQ8K);
            if (rentedQ80 != null) ArrayPool<BlockQ8_0>.Shared.Return(rentedQ80);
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
        var wPtr = weight.DataPointer;
        var rowBytes = weight.RowBytes;

        var needsQ8K = !UseExactFloat32Dot && type is GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K && (k % 256 == 0);
        var needsQ80 = !UseExactFloat32Dot && type is GgmlType.Q8_0 or GgmlType.Q5_0 or GgmlType.Q4_0 && (k % 32 == 0);
        var blocksPerTokK = k / 256;
        var blocksPerTok0 = k / 32;

        BlockQ8_K[] rentedQ8K = null;
        BlockQ8_0[] rentedQ80 = null;
        try
        {
            if (needsQ8K)
            {
                rentedQ8K = ArrayPool<BlockQ8_K>.Shared.Rent(tokenCount * blocksPerTokK);
                fixed (BlockQ8_K* q8kAll = rentedQ8K)
                {
                    var pQ8K = q8kAll;
                    Parallel.For(0, tokenCount, new ParallelOptions { MaxDegreeOfParallelism = threads }, t =>
                        GgmlQuant.QuantizeRowQ8_K(xBatch + (long)t * k, pQ8K + (long)t * blocksPerTokK, k));
                }
            }
            else if (needsQ80)
            {
                rentedQ80 = ArrayPool<BlockQ8_0>.Shared.Rent(tokenCount * blocksPerTok0);
                fixed (BlockQ8_0* q80All = rentedQ80)
                {
                    var pQ80 = q80All;
                    Parallel.For(0, tokenCount, new ParallelOptions { MaxDegreeOfParallelism = threads }, t =>
                        GgmlQuant.QuantizeRowQ8_0(xBatch + (long)t * k, pQ80 + (long)t * blocksPerTok0, k));
                }
            }

            fixed (BlockQ8_K* q8kPin = rentedQ8K)
            fixed (BlockQ8_0* q80Pin = rentedQ80)
            {
                var q8k = needsQ8K ? q8kPin : null;
                var q80 = needsQ80 ? q80Pin : null;
                // Parallelize across output rows so each weight row is read from RAM once and reused across all T tokens in L1 cache!
                var chunks = Math.Min(m, Math.Max(1, threads) * 4);
                var rowsPerChunk = (m + chunks - 1) / chunks;
                var opts = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, threads) };
                Parallel.For(0, chunks, opts, chunk =>
                {
                    var r0 = chunk * rowsPerChunk;
                    var r1 = Math.Min(m, r0 + rowsPerChunk);
                    for (var r = r0; r < r1; r++)
                    {
                        var rowPtr = wPtr + r * rowBytes;
                        var b = bias != null ? bias[r] : 0f;
                        for (var t = 0; t < tokenCount; t++)
                        {
                            var xt = xBatch + (long)t * k;
                            var qt80 = q80 != null ? q80 + (long)t * blocksPerTok0 : null;
                            var qt8k = q8k != null ? q8k + (long)t * blocksPerTokK : null;
                            outputBatch[(long)t * m + r] = GgmlQuant.VecDot(type, rowPtr, xt, qt80, qt8k, k) + b;
                        }
                    }
                });
            }
        }
        finally
        {
            if (rentedQ8K != null) ArrayPool<BlockQ8_K>.Shared.Return(rentedQ8K);
            if (rentedQ80 != null) ArrayPool<BlockQ8_0>.Shared.Return(rentedQ80);
        }
    }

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

        // Precompute cos/sin for this position once across all heads.
        float* cosBuf = stackalloc float[half];
        float* sinBuf = stackalloc float[half];
        var invFreq = 1.0f;
        for (var i = 0; i < half; i++)
        {
            var f = freqFactors != null ? invFreq / freqFactors[i] : invFreq;
            var angle = theta * f;
            (sinBuf[i], cosBuf[i]) = MathF.SinCos(angle);
            invFreq *= thetaScale;
        }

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

    /// <summary>GQA causal attention for one query token at <paramref name="pos"/> with optional SWA window.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GqaAttentionSingle(
        float* q,               // [nHeads * headDim]
        float* kCache,          // [seqLen * nKvHeads * headDim]
        float* vCache,          // [seqLen * nKvHeads * headDim]
        float* attnOut,         // [nHeads * headDim]
        int nHeads,
        int nKvHeads,
        int headDim,
        int pos,
        int kvLen,
        int swaWindow,
        float scale,
        int threads)
    {
        var kvStride = nKvHeads * headDim;
        var headsPerKv = nHeads / nKvHeads;
        var startPos = swaWindow > 0 ? Math.Max(0, pos - swaWindow + 1) : 0;
        var endPos = Math.Min(pos + 1, kvLen);
        var attendLen = endPos - startPos;
        if (attendLen <= 0)
        {
            new Span<float>(attnOut, nHeads * headDim).Clear();
            return;
        }

        void ComputeHead(int h)
        {
            var qh = q + h * headDim;
            var kvh = h / headsPerKv;
            var outH = attnOut + h * headDim;
            new Span<float>(outH, headDim).Clear();

            // Online FlashAttention softmax (zero score buffer allocation regardless of context length!).
            var maxScore = float.NegativeInfinity;
            var sumExp = 0f;
            var kvOff = kvh * headDim;

            for (var t = startPos; t < endPos; t++)
            {
                var kt = kCache + (long)t * kvStride + kvOff;
                var score = GgmlQuant.VecDotF32(qh, kt, headDim) * scale;
                var vt = vCache + (long)t * kvStride + kvOff;

                if (score > maxScore)
                {
                    var rescale = maxScore == float.NegativeInfinity ? 0f : MathF.Exp(maxScore - score);
                    ScaleInPlace(outH, headDim, rescale);
                    sumExp = sumExp * rescale + 1f;
                    maxScore = score;
                    AddInPlace(outH, vt, headDim);
                }
                else
                {
                    var w = MathF.Exp(score - maxScore);
                    sumExp += w;
                    MulAddInPlace(outH, vt, w, headDim);
                }
            }

            if (sumExp > 0f)
                ScaleInPlace(outH, headDim, 1f / sumExp);
        }

        if (threads <= 1 || nHeads <= 2 || attendLen < 32)
        {
            for (var h = 0; h < nHeads; h++) ComputeHead(h);
        }
        else
        {
            Parallel.For(0, nHeads, new ParallelOptions { MaxDegreeOfParallelism = threads }, ComputeHead);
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
        var chunks = threads * 4;
        var per = (n + chunks - 1) / chunks;
        Parallel.For(0, chunks, new ParallelOptions { MaxDegreeOfParallelism = threads }, c =>
        {
            var i0 = c * per;
            var i1 = Math.Min(n, i0 + per);
            for (var i = i0; i < i1; i++) logits[i] = cap * MathF.Tanh(logits[i] * invCap);
        });
    }

    /// <summary>Causal depthwise 1D convolution step for one token (updating sliding history state of length kernelSize-1).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void CausalConv1DStep(
        float* input,       // [channels]
        float* convState,   // [channels * (kernelSize - 1)] layout: channel c has state[c * histLen + 0..histLen-1]
        float* convWeight,  // [channels * kernelSize] layout: channel c has weight[c * kernelSize + 0..kernelSize-1]
        float* output,      // [channels]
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

            // Shift history left and append current input.
            for (var k = 0; k < histLen - 1; k++)
                st[k] = st[k + 1];
            if (histLen > 0)
                st[histLen - 1] = cur;

            output[c] = applySilu ? acc / (1f + MathF.Exp(-acc)) : acc;
        }
    }

    /// <summary>Qwen3.5 Gated DeltaNet recurrent step for one token across all V heads (exact match to ggml_compute_forward_gated_delta_net).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GatedDeltaNetStep(
        float* q,           // [nKHeads * headDim] (already L2-normalized)
        float* k,           // [nKHeads * headDim] (already L2-normalized)
        float* v,           // [nVHeads * headDim]
        float* g,           // [nVHeads] (log decay: ssm_a * softplus(alpha + dt_bias))
        float* beta,        // [nVHeads] (sigmoid(beta_raw))
        float* ssmState,    // [nVHeads * headDim * headDim] (transposed rows M[j][i] = S[i][j])
        float* attnOut,     // [nVHeads * headDim]
        int nKHeads,
        int nVHeads,
        int headDim,
        int threads)
    {
        var scale = 1f / MathF.Sqrt(headDim);
        var statePerHead = headDim * headDim;

        void RunHead(int hv)
        {
            var hk = hv % nKHeads;
            var qh = q + hk * headDim;
            var kh = k + hk * headDim;
            var vh = v + hv * headDim;
            var outH = attnOut + hv * headDim;
            var m = ssmState + hv * statePerHead;
            var decay = MathF.Exp(g[hv]);
            var betaVal = beta[hv];

            // 1. Decay state: M *= exp(g)
            ScaleInPlace(m, statePerHead, decay);

            // 2. Delta rule update + output projection per row j:
            //    delta_j = (v[j] - dot(M[j], k)) * beta
            //    M[j] += delta_j * k
            //    out[j] = dot(M[j], q) * scale
            for (var j = 0; j < headDim; j++)
            {
                var row = m + j * headDim;
                var pred = GgmlQuant.VecDotF32(row, kh, headDim);
                var delta = (vh[j] - pred) * betaVal;
                MulAddInPlace(row, kh, delta, headDim);
                outH[j] = GgmlQuant.VecDotF32(row, qh, headDim) * scale;
            }
        }

        if (threads <= 1 || nVHeads <= 2)
        {
            for (var hv = 0; hv < nVHeads; hv++) RunHead(hv);
        }
        else
        {
            Parallel.For(0, nVHeads, new ParallelOptions { MaxDegreeOfParallelism = threads }, RunHead);
        }
    }
}
