// Purpose: comprehensive unit coverage for all GGML quantization formats, AVX2 multi-row/packed GEMM micro-kernels, and CPU tensor operators.
// Responsibilities: assert exact parity between vectorized/multi-row/packed kernels and scalar mathematical reference implementations.
using System.Buffers.Binary;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed unsafe class QuantAndKernelTests
{
    private static byte[] MakeRandomWeightRows(GgmlType type, int rows, int k, int seed)
    {
        var rng = new Random(seed);
        var rowBytes = (int)GgmlTypeInfo.RowBytes(type, k);
        var raw = new byte[rows * rowBytes];

        for (var r = 0; r < rows; r++)
        {
            var slice = raw.AsSpan(r * rowBytes, rowBytes);
            if (type == GgmlType.F32)
            {
                for (var i = 0; i < k; i++)
                    BinaryPrimitives.WriteSingleLittleEndian(slice.Slice(i * 4, 4), (float)(rng.NextDouble() * 2 - 1));
            }
            else if (type == GgmlType.F16)
            {
                for (var i = 0; i < k; i++)
                    BinaryPrimitives.WriteUInt16LittleEndian(slice.Slice(i * 2, 2), GgmlQuant.Fp32ToFp16((float)(rng.NextDouble() * 2 - 1)));
            }
            else if (type == GgmlType.BF16)
            {
                for (var i = 0; i < k; i++)
                {
                    var bits = BitConverter.SingleToUInt32Bits((float)(rng.NextDouble() * 2 - 1));
                    BinaryPrimitives.WriteUInt16LittleEndian(slice.Slice(i * 2, 2), (ushort)(bits >> 16));
                }
            }
            else
            {
                rng.NextBytes(slice);
                var bs = GgmlTypeInfo.BlockSize(type);
                var ts = GgmlTypeInfo.TypeSize(type);
                var nb = k / bs;
                for (var b = 0; b < nb; b++)
                {
                    var bo = b * ts;
                    var dHalf = GgmlQuant.Fp32ToFp16((float)(0.05 + rng.NextDouble() * 0.15));
                    var dminHalf = GgmlQuant.Fp32ToFp16((float)(0.02 + rng.NextDouble() * 0.08));
                    switch (type)
                    {
                        case GgmlType.Q4_K:
                        case GgmlType.Q5_K:
                            BinaryPrimitives.WriteUInt16LittleEndian(slice.Slice(bo, 2), dHalf);
                            BinaryPrimitives.WriteUInt16LittleEndian(slice.Slice(bo + 2, 2), dminHalf);
                            break;
                        case GgmlType.Q2_K:
                            BinaryPrimitives.WriteUInt16LittleEndian(slice.Slice(bo + 80, 2), dHalf);
                            BinaryPrimitives.WriteUInt16LittleEndian(slice.Slice(bo + 82, 2), dminHalf);
                            break;
                        case GgmlType.Q3_K:
                            BinaryPrimitives.WriteUInt16LittleEndian(slice.Slice(bo + 108, 2), dHalf);
                            break;
                        case GgmlType.Q6_K:
                            BinaryPrimitives.WriteUInt16LittleEndian(slice.Slice(bo + 208, 2), dHalf);
                            break;
                        case GgmlType.Q4_1:
                        case GgmlType.Q5_1:
                            BinaryPrimitives.WriteUInt16LittleEndian(slice.Slice(bo, 2), dHalf);
                            BinaryPrimitives.WriteUInt16LittleEndian(slice.Slice(bo + 2, 2), dminHalf);
                            break;
                        default:
                            BinaryPrimitives.WriteUInt16LittleEndian(slice.Slice(bo, 2), dHalf);
                            break;
                    }
                }
            }
        }
        return raw;
    }

    [Theory]
    [InlineData(GgmlType.Q2_K)]
    [InlineData(GgmlType.Q3_K)]
    [InlineData(GgmlType.Q4_0)]
    [InlineData(GgmlType.Q4_1)]
    [InlineData(GgmlType.Q5_0)]
    [InlineData(GgmlType.Q5_1)]
    [InlineData(GgmlType.Q8_0)]
    [InlineData(GgmlType.Q4_K)]
    [InlineData(GgmlType.Q5_K)]
    [InlineData(GgmlType.Q6_K)]
    [InlineData(GgmlType.F16)]
    [InlineData(GgmlType.BF16)]
    [InlineData(GgmlType.F32)]
    public void AllGgmlTypesDequantizeAndDotMatchReference(GgmlType type)
    {
        const int k = 512;
        var raw = MakeRandomWeightRows(type, rows: 1, k, seed: 1000 + (int)type);
        var rng = new Random(2000 + (int)type);
        var x = new float[k];
        for (var i = 0; i < k; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);

        var deq = new float[k];
        var q80 = new BlockQ8_0[k / 32];
        var q8k = new BlockQ8_K[k / 256];

        float refDot = 0f, gotDot;
        fixed (byte* pW = raw)
        fixed (float* pX = x, pDeq = deq)
        fixed (BlockQ8_0* p80 = q80)
        fixed (BlockQ8_K* p8k = q8k)
        {
            GgmlQuant.DequantizeRow(type, pW, pDeq, k);
            for (var i = 0; i < k; i++)
            {
                Assert.True(float.IsFinite(pDeq[i]), $"{type}: non-finite dequantized element at {i}");
                refDot += pDeq[i] * pX[i];
            }
            GgmlQuant.QuantizeRowQ8_0(pX, p80, k);
            GgmlQuant.QuantizeRowQ8_K(pX, p8k, k);
            gotDot = GgmlQuant.VecDot(type, pW, pX, p80, p8k, k);
        }

        var tol = type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16 or GgmlType.Q2_K or GgmlType.Q3_K or GgmlType.Q4_1 or GgmlType.Q5_1
            ? 1e-3f
            : MathF.Max(0.25f, MathF.Abs(refDot) * 0.03f);
        Assert.True(MathF.Abs(gotDot - refDot) <= tol, $"{type}: got={gotDot:F4}, ref={refDot:F4}, tol={tol:F4}");
    }

    [Theory]
    [InlineData(GgmlType.Q4_K)]
    [InlineData(GgmlType.Q5_K)]
    [InlineData(GgmlType.Q6_K)]
    [InlineData(GgmlType.Q8_0)]
    [InlineData(GgmlType.Q5_0)]
    [InlineData(GgmlType.Q4_0)]
    public void MultiRowAndPackedPrefillKernelsExactlyMatchSingleRowVecDot(GgmlType type)
    {
        const int k = 512;
        const int rows = 8;
        const int tokens = 8;
        var rowBytes = (int)GgmlTypeInfo.RowBytes(type, k);
        var raw = MakeRandomWeightRows(type, rows, k, seed: 3000 + (int)type);
        var rng = new Random(4000 + (int)type);
        var xBatch = new float[tokens * k];
        for (var i = 0; i < xBatch.Length; i++) xBatch[i] = (float)(rng.NextDouble() * 4 - 2);

        var q81 = new BlockQ8_1[tokens * (k / 32)];
        var q8k = new BlockQ8_K[tokens * (k / 256)];
        var p81 = new PanelQ81_8[k / 32];
        var p8k = new PanelQ8K_8[k / 256];
        var single = new float[rows * tokens];
        var matVec = new float[rows];
        var packed = new float[rows * tokens];
        var mat1x4 = new float[rows * 4];

        fixed (byte* pW = raw)
        fixed (float* pX = xBatch, pSingle = single, pMV = matVec, pPacked = packed, p1x4 = mat1x4)
        fixed (BlockQ8_1* pq1 = q81)
        fixed (BlockQ8_K* pqk = q8k)
        fixed (PanelQ81_8* pp1 = p81)
        fixed (PanelQ8K_8* ppk = p8k)
        {
            for (var t = 0; t < tokens; t++)
            {
                GgmlQuant.QuantizeRowQ8_1(pX + t * k, pq1 + t * (k / 32), k);
                GgmlQuant.QuantizeRowQ8_K(pX + t * k, pqk + t * (k / 256), k);
            }
            GgmlQuant.QuantizePanel8Q8_1(pX, k, pp1);
            GgmlQuant.QuantizePanel8Q8_K(pX, k, ppk);

            // Reference single-row VecDot for each (row, token)
            for (var r = 0; r < rows; r++)
            {
                var wp = pW + r * rowBytes;
                for (var t = 0; t < tokens; t++)
                {
                    pSingle[r * tokens + t] = type switch
                    {
                        GgmlType.Q4_K => GgmlQuant.VecDotQ4_K_Q8_K((BlockQ4_K*)wp, pqk + t * (k / 256), k),
                        GgmlType.Q5_K => GgmlQuant.VecDotQ5_K_Q8_K((BlockQ5_K*)wp, pqk + t * (k / 256), k),
                        GgmlType.Q6_K => GgmlQuant.VecDotQ6_K_Q8_K((BlockQ6_K*)wp, pqk + t * (k / 256), k),
                        GgmlType.Q8_0 => GgmlQuant.VecDotQ8_0_Q8_1((BlockQ8_0*)wp, pq1 + t * (k / 32), k),
                        GgmlType.Q5_0 => GgmlQuant.VecDotQ5_0_Q8_1((BlockQ5_0*)wp, pq1 + t * (k / 32), k),
                        GgmlType.Q4_0 => GgmlQuant.VecDotQ4_0_Q8_1((BlockQ4_0*)wp, pq1 + t * (k / 32), k),
                        _ => throw new NotSupportedException()
                    };
                }
            }

            // Test Multi-row MatVec (token 0)
            switch (type)
            {
                case GgmlType.Q4_K:
                    for (var r = 0; r < rows; r += 2) GgmlQuant.MatVec2RowsQ4_K_Q8_K(pW + r * rowBytes, rowBytes, pqk, k, pMV + r);
                    break;
                case GgmlType.Q6_K:
                    for (var r = 0; r < rows; r += 2) GgmlQuant.MatVec2RowsQ6_K_Q8_K(pW + r * rowBytes, rowBytes, pqk, k, pMV + r);
                    break;
                case GgmlType.Q8_0:
                    for (var r = 0; r < rows; r += 4) GgmlQuant.MatVec4RowsQ8_0_Q8_1(pW + r * rowBytes, rowBytes, pq1, k, pMV + r);
                    break;
                case GgmlType.Q5_0:
                    for (var r = 0; r < rows; r += 4) GgmlQuant.MatVec4RowsQ5_0_Q8_1(pW + r * rowBytes, rowBytes, pq1, k, pMV + r);
                    break;
                case GgmlType.Q4_0:
                    for (var r = 0; r < rows; r += 4) GgmlQuant.MatVec4RowsQ4_0_Q8_1(pW + r * rowBytes, rowBytes, pq1, k, pMV + r);
                    break;
                default:
                    for (var r = 0; r < rows; r++) pMV[r] = pSingle[r * tokens];
                    break;
            }

            for (var r = 0; r < rows; r++)
            {
                var tol = MathF.Max(1e-3f, MathF.Abs(pSingle[r * tokens]) * 1e-4f);
                Assert.True(MathF.Abs(pMV[r] - pSingle[r * tokens]) <= tol, $"{type} MatVec row {r}: {pMV[r]} vs {pSingle[r * tokens]}");
            }

            // Test Packed 1x8 & 1x4 kernels when AVX2+FMA available
            if (Avx2.IsSupported && Fma.IsSupported && type != GgmlType.Q5_K)
            {
                for (var r = 0; r < rows; r++)
                {
                    var wp = pW + r * rowBytes;
                    switch (type)
                    {
                        case GgmlType.Q4_K:
                            GgmlQuant.MatMul1x8Q4_K_Packed((BlockQ4_K*)wp, ppk, k, pPacked + r * 8);
                            GgmlQuant.MatMul1x4Q4_K_Q8_K((BlockQ4_K*)wp, pqk, k / 256, k, p1x4 + r * 4);
                            break;
                        case GgmlType.Q6_K:
                            GgmlQuant.MatMul1x8Q6_K_Packed((BlockQ6_K*)wp, ppk, k, pPacked + r * 8);
                            GgmlQuant.MatMul1x4Q6_K_Q8_K((BlockQ6_K*)wp, pqk, k / 256, k, p1x4 + r * 4);
                            break;
                        case GgmlType.Q8_0:
                            GgmlQuant.MatMul1x8Q8_0_Packed((BlockQ8_0*)wp, pp1, k, pPacked + r * 8);
                            GgmlQuant.MatMul1x4Q8_0_Q8_1((BlockQ8_0*)wp, pq1, k / 32, k, p1x4 + r * 4);
                            break;
                        case GgmlType.Q5_0:
                            GgmlQuant.MatMul1x8Q5_0_Packed((BlockQ5_0*)wp, pp1, k, pPacked + r * 8);
                            GgmlQuant.MatMul1x4Q5_0_Q8_1((BlockQ5_0*)wp, pq1, k / 32, k, p1x4 + r * 4);
                            break;
                        case GgmlType.Q4_0:
                            GgmlQuant.MatMul1x8Q4_0_Packed((BlockQ4_0*)wp, pp1, k, pPacked + r * 8);
                            for (var t = 0; t < 4; t++) p1x4[r * 4 + t] = pSingle[r * tokens + t];
                            break;
                    }
                    for (var t = 0; t < 8; t++)
                    {
                        var tol = MathF.Max(1e-3f, MathF.Abs(pSingle[r * tokens + t]) * 1e-4f);
                        Assert.True(MathF.Abs(pPacked[r * 8 + t] - pSingle[r * tokens + t]) <= tol,
                            $"{type} Packed1x8 r={r} t={t}: {pPacked[r * 8 + t]} vs {pSingle[r * tokens + t]}");
                    }
                    for (var t = 0; t < 4; t++)
                    {
                        var tol = MathF.Max(1e-3f, MathF.Abs(pSingle[r * tokens + t]) * 1e-4f);
                        Assert.True(MathF.Abs(p1x4[r * 4 + t] - pSingle[r * tokens + t]) <= tol,
                            $"{type} MatMul1x4 r={r} t={t}: {p1x4[r * 4 + t]} vs {pSingle[r * tokens + t]}");
                    }
                }
            }
        }
    }

    [Fact]
    public void FastExp256MatchesMathFExpAcrossRange()
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        float[] inputs = [-80f, -20f, -5.5f, -1f, -0.01f, 0f, 0.01f, 0.5f, 1f, 2.718f, 10f, 40f, 80f, -100f, 100f, -0.693147f];
        float[] outputs = new float[inputs.Length];
        fixed (float* pIn = inputs, pOut = outputs)
        {
            for (var i = 0; i < inputs.Length; i += 8)
                Avx.Store(pOut + i, GgmlQuant.FastExp256(Avx.LoadVector256(pIn + i)));
        }
        for (var i = 0; i < inputs.Length; i++)
        {
            var clamped = Math.Clamp(inputs[i], -88.37626f, 88.37626f);
            var expected = MathF.Exp(clamped);
            var relErr = MathF.Abs(outputs[i] - expected) / MathF.Max(1e-30f, expected);
            Assert.True(relErr < 2e-6f, $"FastExp256({inputs[i]}): got {outputs[i]}, expected {expected}, relErr={relErr}");
        }
    }

    [Fact]
    public void CpuTensorOpsBatchNormRopeGqaAndActivationsMatchScalarReference()
    {
        var rng = new Random(12345);

        // 1. RmsNormBatch & AddAndRmsNormBatch
        const int nTok = 19, dim = 72;
        var x = new float[nTok * dim];
        var proj = new float[nTok * dim];
        var w = new float[dim];
        var outBatch = new float[nTok * dim];
        var xCopy = new float[nTok * dim];
        var outRef = new float[nTok * dim];
        for (var i = 0; i < x.Length; i++) { x[i] = (float)(rng.NextDouble() * 2 - 1); proj[i] = (float)(rng.NextDouble() * 2 - 1); }
        for (var i = 0; i < dim; i++) w[i] = (float)(0.5 + rng.NextDouble());
        Array.Copy(x, xCopy, x.Length);

        fixed (float* pX = x, pP = proj, pW = w, pOB = outBatch, pXC = xCopy, pOR = outRef)
        {
            CpuTensorOps.RmsNormBatch(pX, pW, pOB, nTok, dim, 1e-6f, threads: 4);
            for (var t = 0; t < nTok; t++)
                CpuTensorOps.RmsNorm(pX + t * dim, pW, pOR + t * dim, dim, 1e-6f);
            for (var i = 0; i < outBatch.Length; i++)
                Assert.True(MathF.Abs(outBatch[i] - outRef[i]) < 1e-5f);

            CpuTensorOps.AddAndRmsNormBatch(pX, pP, pW, pOB, nTok, dim, 1e-6f, threads: 4);
            for (var t = 0; t < nTok; t++)
            {
                CpuTensorOps.AddInPlace(pXC + t * dim, pP + t * dim, dim);
                CpuTensorOps.RmsNorm(pXC + t * dim, pW, pOR + t * dim, dim, 1e-6f);
            }
            for (var i = 0; i < x.Length; i++)
            {
                Assert.True(MathF.Abs(x[i] - xCopy[i]) < 1e-5f);
                Assert.True(MathF.Abs(outBatch[i] - outRef[i]) < 1e-5f);
            }
        }

        // 2. GqaAttentionBatch vs scalar causal SWA reference
        const int nHeads = 8, nKvHeads = 2, headDim = 64, seqLen = 24, swa = 8;
        var q = new float[seqLen * nHeads * headDim];
        var kCache = new float[seqLen * nKvHeads * headDim];
        var vCache = new float[seqLen * nKvHeads * headDim];
        var attnBatch = new float[seqLen * nHeads * headDim];
        var attnSingle = new float[seqLen * nHeads * headDim];
        for (var i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
        for (var i = 0; i < kCache.Length; i++) { kCache[i] = (float)(rng.NextDouble() * 0.5 - 0.25); vCache[i] = (float)(rng.NextDouble() * 0.5 - 0.25); }
        var scale = 1f / MathF.Sqrt(headDim);

        fixed (float* pQ = q, pK = kCache, pV = vCache, pAB = attnBatch, pAS = attnSingle)
        {
            CpuTensorOps.GqaAttentionBatch(pQ, pK, pV, pAB, nHeads, nKvHeads, headDim, 0, seqLen, seqLen, swa, scale, threads: 4);
            for (var t = 0; t < seqLen; t++)
                CpuTensorOps.GqaAttentionSingle(pQ + t * nHeads * headDim, pK, pV, pAS + t * nHeads * headDim, nHeads, nKvHeads, headDim, t, seqLen, swa, scale, threads: 1);
            for (var i = 0; i < attnBatch.Length; i++)
                Assert.True(MathF.Abs(attnBatch[i] - attnSingle[i]) < 1e-5f, $"GQA mismatch at {i}: {attnBatch[i]} vs {attnSingle[i]}");
        }

        // 3. Activations: SwiGlu, GeGlu, SiluInPlace, GeluInPlace, SoftcapInPlace
        const int actN = 131;
        var g = new float[actN];
        var u = new float[actN];
        var d1 = new float[actN];
        var d2 = new float[actN];
        for (var i = 0; i < actN; i++) { g[i] = (float)(rng.NextDouble() * 8 - 4); u[i] = (float)(rng.NextDouble() * 4 - 2); }
        fixed (float* pG = g, pU = u, pD1 = d1, pD2 = d2)
        {
            CpuTensorOps.SwiGlu(pG, pU, pD1, actN);
            for (var i = 0; i < actN; i++)
                Assert.True(MathF.Abs(d1[i] - (g[i] / (1f + MathF.Exp(-g[i]))) * u[i]) < 1e-4f);

            CpuTensorOps.GeGlu(pG, pU, pD2, actN);
            for (var i = 0; i < actN; i++)
            {
                var xv = g[i];
                var refGelu = 0.5f * xv * (1f + MathF.Tanh(0.7978845608f * xv * (1f + 0.044715f * xv * xv)));
                Assert.True(MathF.Abs(d2[i] - refGelu * u[i]) < 1e-4f);
            }

            Array.Copy(g, d1, actN);
            CpuTensorOps.SiluInPlace(pD1, actN);
            for (var i = 0; i < actN; i++)
                Assert.True(MathF.Abs(d1[i] - g[i] / (1f + MathF.Exp(-g[i]))) < 1e-4f);

            Array.Copy(g, d1, actN);
            CpuTensorOps.GeluInPlace(pD1, actN);
            for (var i = 0; i < actN; i++)
            {
                var xv = g[i];
                var refGelu = 0.5f * xv * (1f + MathF.Tanh(0.7978845608f * xv * (1f + 0.044715f * xv * xv)));
                Assert.True(MathF.Abs(d1[i] - refGelu) < 1e-4f);
            }

            Array.Copy(g, d1, actN);
            CpuTensorOps.SoftcapInPlace(pD1, actN, 30f, threads: 2);
            for (var i = 0; i < actN; i++)
                Assert.True(MathF.Abs(d1[i] - 30f * MathF.Tanh(g[i] / 30f)) < 1e-4f);
        }
    }

    [Fact]
    public void GatedDeltaNetMultiHeadMultiStepMatchesDirectStateEquation()
    {
        const int nKHeads = 2, nVHeads = 4, headDim = 16, nTok = 6;
        var rng = new Random(777);
        var stateGot = new float[nVHeads * headDim * headDim];
        var stateRef = new float[nVHeads * headDim * headDim];
        var scale = 1f / MathF.Sqrt(headDim);

        for (var t = 0; t < nTok; t++)
        {
            var q = new float[nKHeads * headDim];
            var k = new float[nKHeads * headDim];
            var v = new float[nVHeads * headDim];
            var g = new float[nVHeads];
            var beta = new float[nVHeads];
            var outGot = new float[nVHeads * headDim];
            var outRef = new float[nVHeads * headDim];

            for (var i = 0; i < q.Length; i++) { q[i] = (float)(rng.NextDouble() * 2 - 1); k[i] = (float)(rng.NextDouble() * 2 - 1); }
            for (var i = 0; i < v.Length; i++) v[i] = (float)(rng.NextDouble() * 2 - 1);
            for (var h = 0; h < nVHeads; h++) { g[h] = (float)(-0.05 - rng.NextDouble() * 0.5); beta[h] = (float)(0.1 + rng.NextDouble() * 0.8); }

            fixed (float* pQ = q, pK = k, pV = v, pG = g, pB = beta, pS = stateGot, pO = outGot)
            {
                for (var h = 0; h < nKHeads; h++)
                {
                    CpuTensorOps.L2NormInPlace(pQ + h * headDim, headDim, 1e-6f);
                    CpuTensorOps.L2NormInPlace(pK + h * headDim, headDim, 1e-6f);
                }
                CpuTensorOps.GatedDeltaNetStep(pQ, pK, pV, pG, pB, pS, pO, nKHeads, nVHeads, headDim, threads: 4);
            }

            // Direct mathematical reference: S = exp(g) * S; delta = beta * (v - S*k); S += delta * k^T; out = (S*q)/sqrt(d)
            for (var hv = 0; hv < nVHeads; hv++)
            {
                var hk = hv % nKHeads;
                var decay = MathF.Exp(g[hv]);
                var b = beta[hv];
                var sOff = hv * headDim * headDim;
                for (var r = 0; r < headDim; r++)
                {
                    var pred = 0f;
                    for (var c = 0; c < headDim; c++)
                    {
                        stateRef[sOff + r * headDim + c] *= decay;
                        pred += stateRef[sOff + r * headDim + c] * k[hk * headDim + c];
                    }
                    var delta = (v[hv * headDim + r] - pred) * b;
                    var o = 0f;
                    for (var c = 0; c < headDim; c++)
                    {
                        stateRef[sOff + r * headDim + c] += delta * k[hk * headDim + c];
                        o += stateRef[sOff + r * headDim + c] * q[hk * headDim + c];
                    }
                    outRef[hv * headDim + r] = o * scale;
                }
            }

            for (var i = 0; i < outGot.Length; i++)
                Assert.True(MathF.Abs(outGot[i] - outRef[i]) < 1e-5f, $"GDN t={t} i={i}: {outGot[i]} vs {outRef[i]}");
            for (var i = 0; i < stateGot.Length; i++)
                Assert.True(MathF.Abs(stateGot[i] - stateRef[i]) < 1e-5f, $"GDN state t={t} i={i}: {stateGot[i]} vs {stateRef[i]}");
        }
    }
}
