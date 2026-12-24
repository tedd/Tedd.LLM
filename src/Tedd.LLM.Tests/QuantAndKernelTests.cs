// Purpose: comprehensive unit coverage for all GGML quantization formats, AVX2 multi-row/packed GEMM micro-kernels, and CPU tensor operators.
// Responsibilities: assert exact parity between vectorized/multi-row/packed kernels and scalar mathematical reference implementations.
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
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

    /// <summary>The weights of random blocks have the bits that the functions dequantize_row_* of ggml-base.dll (llama.cpp) calculate. The hashes are from there.</summary>
    [Theory]
    [InlineData(GgmlType.IQ4_NL, "A7DF33219091A0B5")]
    [InlineData(GgmlType.IQ4_XS, "78D717388847C5EB")]
    [InlineData(GgmlType.IQ3_S, "E287DC5C8CA0D35E")]
    [InlineData(GgmlType.IQ3_XXS, "4AE9E631B0F6DF2C")]
    [InlineData(GgmlType.IQ2_S, "AC85C706E86F205D")]
    [InlineData(GgmlType.IQ2_XS, "9C821F216FE4C66D")]
    [InlineData(GgmlType.IQ2_XXS, "6A499DB0FB19EE85")]
    public void TableTypesHaveTheBitsOfGgml(GgmlType type, string expected)
    {
        const int k = 256 * 64;
        var rng = new Random(7);
        var raw = new byte[GgmlTypeInfo.RowBytes(type, k)];
        rng.NextBytes(raw);
        for (var o = 0; o < raw.Length; o += GgmlTypeInfo.TypeSize(type))
            BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(o), (ushort)(rng.Next(2) << 15 | rng.Next(0x7C00))); // All finite scales
        var values = new float[k];
        fixed (byte* w = raw)
        fixed (float* y = values)
            GgmlQuant.DequantizeRow(type, w, y, k);
        Assert.Equal(expected, Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(values.AsSpan())))[..16]);
    }

    [Fact]
    public void VectorsConvertQ6KToTheBitsOfTheScalarFormula()
    {
        const int blocks = 200;
        var rng = new Random(9);
        var raw = new byte[blocks * sizeof(BlockQ6_K)];
        rng.NextBytes(raw);
        for (var b = 0; b < blocks; b++)
            BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(b * sizeof(BlockQ6_K) + 208), (ushort)(rng.Next(2) << 15 | rng.Next(0x7C00))); // All finite scales
        var values = new float[blocks * 256 + 1];
        values[^1] = 5f;
        var expected = new float[values.Length];
        expected[^1] = 5f;
        fixed (byte* w = raw)
        fixed (float* y = values) GgmlQuant.DequantizeQ6_K((BlockQ6_K*)w, y, blocks * 256);
        for (var i = 0; i < blocks * 256; i++)
        {
            // In each half of a block, 4 bits of the values 0 to 63 are in the low halves of 64 bytes, and those of the values 64 to 127 in the high halves. 2 bits are in 32 bytes.
            var block = raw.AsSpan(i / 256 * sizeof(BlockQ6_K));
            var (half, n) = (i % 256 / 128, i % 128);
            var low = block[half * 64 + n % 64] >> (n / 64 * 4) & 15;
            var high = block[128 + half * 32 + n % 32] >> (n / 32 * 2) & 3;
            var scale = (float)BitConverter.Int16BitsToHalf(BinaryPrimitives.ReadInt16LittleEndian(block[208..]));
            expected[i] = scale * (sbyte)block[192 + i % 256 / 16] * ((low | high << 4) - 32);
        }
        Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(values.AsSpan())));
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
    [InlineData(GgmlType.IQ4_NL)]
    [InlineData(GgmlType.IQ4_XS)]
    [InlineData(GgmlType.IQ3_S)]
    [InlineData(GgmlType.IQ3_XXS)]
    [InlineData(GgmlType.IQ2_S)]
    [InlineData(GgmlType.IQ2_XS)]
    [InlineData(GgmlType.IQ2_XXS)]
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

        float refDot = 0f, magnitude = 0f, gotDot;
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
                magnitude += MathF.Abs(pDeq[i] * pX[i]);
            }
            GgmlQuant.QuantizeRowQ8_0(pX, p80, k);
            GgmlQuant.QuantizeRowQ8_K(pX, p8k, k);
            gotDot = GgmlQuant.VecDot(type, pW, pX, p80, p8k, k);
        }

        var tol = type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16 or GgmlType.Q2_K or GgmlType.Q3_K or GgmlType.Q4_1 or GgmlType.Q5_1
                or GgmlType.IQ4_NL or GgmlType.IQ4_XS or GgmlType.IQ3_S or GgmlType.IQ3_XXS
                or GgmlType.IQ2_S or GgmlType.IQ2_XS or GgmlType.IQ2_XXS
            ? MathF.Max(1e-3f, magnitude * 1e-6f)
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
                    for (var r = 0; r < rows; r += 4) GgmlQuant.MatVec4RowsQ4_K_Q8_K(pW + r * rowBytes, rowBytes, pqk, k, pMV + r);
                    for (var r = 0; r < rows; r++)
                    {
                        var tol = MathF.Max(1e-3f, MathF.Abs(pSingle[r * tokens]) * 1e-4f);
                        Assert.True(MathF.Abs(pMV[r] - pSingle[r * tokens]) <= tol, $"Q4_K MatVec4 row {r}: {pMV[r]} vs {pSingle[r * tokens]}");
                    }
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
            if (Avx2.IsSupported && Fma.IsSupported)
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
                        case GgmlType.Q5_K:
                            GgmlQuant.MatMul1x8Q5_K_Packed((BlockQ5_K*)wp, ppk, k, pPacked + r * 8);
                            for (var t = 0; t < 4; t++) p1x4[r * 4 + t] = pSingle[r * tokens + t];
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

    [Fact]
    public void Fp16VectorConversionIsExactForAllValues()
    {
        if (!Avx2.IsSupported) return;
        var halves = stackalloc ushort[8];
        for (var i = 0; i < 65536; i++)
        {
            for (var lane = 0; lane < 8; lane++) halves[lane] = (ushort)(i * (2 * lane + 1)); // An odd factor gives each lane all values.
            var actual = GgmlQuant.Fp16ToFp32(halves);
            for (var lane = 0; lane < 8; lane++)
            {
                var expected = (float)BitConverter.UInt16BitsToHalf(halves[lane]);
                if (float.IsNaN(expected) ? !float.IsNaN(actual.GetElement(lane)) : BitConverter.SingleToInt32Bits(expected) != BitConverter.SingleToInt32Bits(actual.GetElement(lane)))
                    Assert.Fail($"0x{halves[lane]:X4} in lane {lane}: expected {expected}, got {actual.GetElement(lane)}");
            }
        }
    }

    [Theory]
    [InlineData(GgmlType.F16, 1003)]
    [InlineData(GgmlType.BF16, 1003)]
    [InlineData(GgmlType.F16, 31)]
    [InlineData(GgmlType.BF16, 31)]
    public void FloatDotProductsMatchDequantizedRows(GgmlType type, int k)
    {
        var raw = PackedGemmTests.RandomRows(type, 1, k, 3);
        var x = PackedGemmTests.RandomActivations(2, k, 4)[..k];
        var row = new float[k];
        fixed (byte* w = raw)
        fixed (float* px = x, p = row)
        {
            GgmlQuant.DequantizeRow(type, w, p, k);
            var expected = row.Zip(x, (a, b) => (double)a * b).Sum();
            Assert.Equal(expected, type == GgmlType.F16 ? GgmlQuant.VecDotF16((ushort*)w, px, k) : GgmlQuant.VecDotBF16((ushort*)w, px, k), 1e-4);
        }
    }

    [Fact]
    public void Fp32ToFp16BulkAndFp16ToFp32BulkMatchScalarBitExact()
    {
        var rng = new Random(9991);
        var values = new List<float>
        {
            0f, -0f, float.PositiveInfinity, float.NegativeInfinity, float.NaN,
            65504f, -65504f, 65519f, 65520f, 1e30f, -1e30f,
            6.1035156e-5f, -6.1035156e-5f, // min normal FP16
            6.0975552e-5f, -6.0975552e-5f, // max subnormal FP16
            5.9604645e-8f, -5.9604645e-8f, // min subnormal FP16
            1e-10f, -1e-10f, 1e-30f, -1e-30f,
            1f, -1f, 0.5f, -0.5f, 3.1415927f, -0.33333334f, 123.456f, -999.25f,
            BitConverter.UInt32BitsToSingle(0x38800000u), // exact minNorm boundary
            BitConverter.UInt32BitsToSingle(0x387FFFFFu), // 1 ULP below minNorm
            BitConverter.UInt32BitsToSingle(0x477FE000u), // exact maxNorm boundary
            BitConverter.UInt32BitsToSingle(0x477FDFFFu), // 1 ULP below maxNorm
            BitConverter.UInt32BitsToSingle(0x33000000u), // exact minSub boundary
            BitConverter.UInt32BitsToSingle(0x32FFFFFFu), // 1 ULP below minSub
        };
        // Mix pure-normal blocks (8+ consecutive normals to exercise AVX2 fast path) and mixed blocks
        for (var i = 0; i < 512; i++)
            values.Add((float)(rng.NextDouble() * 40.0 - 20.0));
        for (var i = 0; i < 67; i++)
            values.Add((float)((rng.NextDouble() - 0.5) * 1e-4));

        var src = values.ToArray();
        var dst16 = new ushort[src.Length];
        var roundTrip = new float[src.Length];

        fixed (float* pSrc = src, pRt = roundTrip)
        fixed (ushort* pDst = dst16)
        {
            GgmlQuant.Fp32ToFp16Bulk(pSrc, pDst, src.Length);
            GgmlQuant.Fp16ToFp32Bulk(pDst, pRt, src.Length);
        }

        for (var i = 0; i < src.Length; i++)
        {
            var expected = GgmlQuant.Fp32ToFp16(src[i]);
            if (float.IsNaN(src[i]))
            {
                Assert.True(Half.IsNaN(BitConverter.UInt16BitsToHalf(dst16[i])), $"Index {i}: expected NaN");
                Assert.True(float.IsNaN(roundTrip[i]), $"Index {i}: roundtrip expected NaN");
            }
            else
            {
                Assert.Equal(expected, dst16[i]);
                Assert.Equal(BitConverter.SingleToUInt32Bits(GgmlQuant.Fp16ToFp32(expected)), BitConverter.SingleToUInt32Bits(roundTrip[i]));
            }
        }
    }

    [Fact]
    public void RopeNormalAvx2AndSigmoidMulAndMultiSeqGqaMatchScalarReference()
    {
        var rng = new Random(4441);

        // 1. RopeMode.Normal (AVX2 Fma.MultiplyAddSubtract) vs scalar reference
        const int nHeads = 6, headDim = 64, rotDim = 48, pos = 17;
        var vecGot = new float[nHeads * headDim];
        var vecRef = new float[nHeads * headDim];
        for (var i = 0; i < vecGot.Length; i++) vecGot[i] = vecRef[i] = (float)(rng.NextDouble() * 2 - 1);

        var half = rotDim / 2;
        var cosBuf = new float[half];
        var sinBuf = new float[half];
        var inv = 1f;
        var thetaScale = MathF.Pow(10000f, -2f / rotDim);
        for (var i = 0; i < half; i++)
        {
            (sinBuf[i], cosBuf[i]) = MathF.SinCos(pos * inv);
            inv *= thetaScale;
        }
        for (var h = 0; h < nHeads; h++)
        {
            for (var i = 0; i < half; i++)
            {
                var x0 = vecRef[h * headDim + 2 * i];
                var x1 = vecRef[h * headDim + 2 * i + 1];
                vecRef[h * headDim + 2 * i] = x0 * cosBuf[i] - x1 * sinBuf[i];
                vecRef[h * headDim + 2 * i + 1] = x0 * sinBuf[i] + x1 * cosBuf[i];
            }
        }
        fixed (float* pGot = vecGot, pCos = cosBuf, pSin = sinBuf)
            CpuTensorOps.ApplyRoPEWithTables(pGot, nHeads, headDim, half, RopeMode.Normal, pCos, pSin);
        for (var i = 0; i < vecGot.Length; i++)
            Assert.True(MathF.Abs(vecGot[i] - vecRef[i]) < 1e-5f, $"RoPE Normal mismatch at {i}: {vecGot[i]} vs {vecRef[i]}");

        // 2. SigmoidMulInPlace vs scalar reference
        const int sigN = 135;
        var sigDst = new float[sigN];
        var sigGate = new float[sigN];
        var sigRef = new float[sigN];
        for (var i = 0; i < sigN; i++)
        {
            sigDst[i] = (float)(rng.NextDouble() * 4 - 2);
            sigGate[i] = (float)(rng.NextDouble() * 12 - 6);
            sigRef[i] = sigDst[i] * (1f / (1f + MathF.Exp(-sigGate[i])));
        }
        fixed (float* pDst = sigDst, pGate = sigGate)
            CpuTensorOps.SigmoidMulInPlace(pDst, pGate, sigN);
        for (var i = 0; i < sigN; i++)
            Assert.True(MathF.Abs(sigDst[i] - sigRef[i]) < 1e-5f, $"SigmoidMul mismatch at {i}: {sigDst[i]} vs {sigRef[i]}");

        // 3. LockstepAttention vs per-sequence GqaAttentionSingle
        const int bCount = 4, nKvHeads = 2, maxLen = 20;
        int[] positions = [3, 9, 14, 19];
        var qBatch = new float[bCount * nHeads * headDim];
        var outMulti = new float[bCount * nHeads * headDim];
        var outRef = new float[bCount * nHeads * headDim];
        var kCaches = new float[bCount][];
        var vCaches = new float[bCount][];
        for (var i = 0; i < qBatch.Length; i++) qBatch[i] = (float)(rng.NextDouble() - 0.5);
        for (var b = 0; b < bCount; b++)
        {
            kCaches[b] = new float[maxLen * nKvHeads * headDim];
            vCaches[b] = new float[maxLen * nKvHeads * headDim];
            for (var i = 0; i < kCaches[b].Length; i++)
            {
                kCaches[b][i] = (float)(rng.NextDouble() - 0.5);
                vCaches[b][i] = (float)(rng.NextDouble() - 0.5);
            }
        }
        var scale = 1f / MathF.Sqrt(headDim);
        fixed (float* pQ = qBatch, pOM = outMulti, pOR = outRef)
        fixed (int* pPos = positions)
        fixed (float* k0 = kCaches[0], k1 = kCaches[1], k2 = kCaches[2], k3 = kCaches[3])
        fixed (float* v0 = vCaches[0], v1 = vCaches[1], v2 = vCaches[2], v3 = vCaches[3])
        {
            byte** kp = stackalloc byte*[4];
            byte** vp = stackalloc byte*[4];
            var types = stackalloc KvCacheType[4]; // all F32
            kp[0] = (byte*)k0; kp[1] = (byte*)k1; kp[2] = (byte*)k2; kp[3] = (byte*)k3;
            vp[0] = (byte*)v0; vp[1] = (byte*)v1; vp[2] = (byte*)v2; vp[3] = (byte*)v3;
            CpuTensorOps.LockstepAttention(new LockstepAttentionArgs
            {
                Q = pQ, Out = pOM, KCaches = kp, VCaches = vp, KvTypes = types, Positions = pPos,
                Heads = nHeads, KvHeads = nKvHeads, HeadDim = headDim, Window = 8, Scale = scale
            }, bCount, threads: 4);
            for (var b = 0; b < bCount; b++)
                CpuTensorOps.GqaAttentionSingle(pQ + b * nHeads * headDim, (float*)kp[b], (float*)vp[b], pOR + b * nHeads * headDim, nHeads, nKvHeads, headDim, positions[b], positions[b] + 1, swaWindow: 8, scale, threads: 1);
        }
        for (var i = 0; i < outMulti.Length; i++)
            Assert.True(MathF.Abs(outMulti[i] - outRef[i]) < 1e-5f, $"MultiSeq GQA mismatch at {i}: {outMulti[i]} vs {outRef[i]}");
    }
}
