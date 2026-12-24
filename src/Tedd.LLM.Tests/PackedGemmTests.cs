// Purpose: verify the packed prefill GEMM against scalar references.
// Responsibilities: cover every supported weight type, group and token tails, mixed projections, bias, and gated activations.
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed unsafe class PackedGemmTests
{
    /// <summary>The positions of the half-precision scale, and of the minimum if the type has one, in a block.</summary>
    internal static int[] ScaleOffsets(GgmlType type) => type switch
    {
        GgmlType.Q2_K => [80, 82],
        GgmlType.Q3_K => [108],
        GgmlType.Q6_K => [208],
        GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q4_1 or GgmlType.Q5_1 => [0, 2],
        _ => [0]
    };

    internal static byte[] RandomRows(GgmlType type, int rows, int k, int seed)
    {
        var rng = new Random(seed);
        var raw = new byte[rows * (int)GgmlTypeInfo.RowBytes(type, k)];
        rng.NextBytes(raw);
        var ts = GgmlTypeInfo.TypeSize(type);
        for (var o = 0; o < raw.Length; o += ts)
        {
            if (GgmlTypeInfo.IsFloat(type))
            {
                var v = (float)(rng.NextDouble() * 0.4 - 0.2) * (rng.Next(50) == 0 ? 1e-4f : 1f); // Some values are subnormal in F16.
                if (type == GgmlType.F32) BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(o), v);
                else BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(o), type == GgmlType.F16 ? GgmlQuant.Fp32ToFp16(v) : (ushort)(BitConverter.SingleToInt32Bits(v) >> 16));
                continue;
            }
            var offsets = ScaleOffsets(type);
            var scale = GgmlQuant.Fp32ToFp16((float)(0.05 + rng.NextDouble() * 0.15) * (rng.Next(2) == 0 ? 1 : -1));
            BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(o + offsets[0], 2), scale);
            if (offsets.Length > 1)
                BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(o + offsets[1], 2), GgmlQuant.Fp32ToFp16((float)(0.02 + rng.NextDouble() * 0.08)));
        }
        return raw;
    }

    internal static float[] RandomActivations(int tokens, int k, int seed)
    {
        var rng = new Random(seed);
        var x = new float[tokens * k];
        for (var i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 4 - 2);
        x.AsSpan(k, k).Clear(); // An all-zero token has a zero activation scale.
        return x;
    }

    /// <summary>The product of a row and the quantized activations (types without quantization: the activations <paramref name="x"/>), from their exact values.</summary>
    private static float Exact(GgmlType type, byte* w, float* x, BlockQ8_K* q8k, BlockQ8_1* q81, int k)
    {
        var row = new float[k];
        fixed (float* p = row) GgmlQuant.DequantizeRow(type, w, p, k);
        var sum = 0.0;
        for (var i = 0; i < k; i++)
            sum += (double)row[i] * (GgmlTypeInfo.IsFloat(type) ? x[i] : GgmlTypeInfo.IsKQuant(type) ? (double)q8k[i / 256].D * q8k[i / 256].Qs[i % 256] : (double)q81[i / 32].D * q81[i / 32].Qs[i % 32]);
        return (float)sum;
    }

    /// <summary>Per-token, per-row results of the single-row kernels, which the other tests check against dequantized rows. Types without such a kernel use the exact values.</summary>
    internal static float[] Reference(GgmlType type, byte* w, int rows, float* x, int tokens, int k)
    {
        var rowBytes = (int)GgmlTypeInfo.RowBytes(type, k);
        var result = new float[tokens * rows];
        var q8k = new BlockQ8_K[Math.Max(1, k / 256)];
        var q81 = new BlockQ8_1[k / 32];
        fixed (BlockQ8_K* pk = q8k)
        fixed (BlockQ8_1* p1 = q81)
        {
            for (var t = 0; t < tokens; t++)
            {
                if (GgmlTypeInfo.IsKQuant(type)) GgmlQuant.QuantizeRowQ8_K(x + (long)t * k, pk, k);
                else GgmlQuant.QuantizeRowQ8_1(x + (long)t * k, p1, k);
                for (var r = 0; r < rows; r++)
                {
                    var wp = w + (long)r * rowBytes;
                    result[t * rows + r] = type switch
                    {
                        GgmlType.Q4_K => GgmlQuant.VecDotQ4_K_Q8_K((BlockQ4_K*)wp, pk, k),
                        GgmlType.Q5_K => GgmlQuant.VecDotQ5_K_Q8_K((BlockQ5_K*)wp, pk, k),
                        GgmlType.Q6_K => GgmlQuant.VecDotQ6_K_Q8_K((BlockQ6_K*)wp, pk, k),
                        GgmlType.Q8_0 => GgmlQuant.VecDotQ8_0_Q8_1((BlockQ8_0*)wp, p1, k),
                        GgmlType.Q5_0 => GgmlQuant.VecDotQ5_0_Q8_1((BlockQ5_0*)wp, p1, k),
                        GgmlType.Q4_0 => GgmlQuant.VecDotQ4_0_Q8_1((BlockQ4_0*)wp, p1, k),
                        _ => Exact(type, wp, x + (long)t * k, pk, p1, k)
                    };
                }
            }
        }
        return result;
    }

    internal static void AssertClose(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, string what)
    {
        var scale = 0f;
        foreach (var v in expected) scale = MathF.Max(scale, MathF.Abs(v));
        for (var i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= scale * 2e-5f + 1e-4f, $"{what}[{i}]: expected {expected[i]}, got {actual[i]}");
    }

    [Theory]
    [InlineData(GgmlType.Q2_K, 1280)]
    [InlineData(GgmlType.Q3_K, 1280)]
    [InlineData(GgmlType.Q4_K, 1280)]
    [InlineData(GgmlType.Q5_K, 1280)]
    [InlineData(GgmlType.Q6_K, 1280)]
    [InlineData(GgmlType.Q4_0, 1120)]
    [InlineData(GgmlType.Q4_1, 1120)]
    [InlineData(GgmlType.Q5_0, 1120)]
    [InlineData(GgmlType.Q5_1, 1120)]
    [InlineData(GgmlType.Q8_0, 1120)]
    [InlineData(GgmlType.IQ4_NL, 1120)]
    [InlineData(GgmlType.IQ4_XS, 1280)]
    [InlineData(GgmlType.IQ3_S, 1280)]
    [InlineData(GgmlType.IQ3_XXS, 1280)]
    [InlineData(GgmlType.IQ2_S, 1280)]
    [InlineData(GgmlType.IQ2_XS, 1280)]
    [InlineData(GgmlType.IQ2_XXS, 1280)]
    [InlineData(GgmlType.F32, 1120)]
    [InlineData(GgmlType.F16, 1003)]
    [InlineData(GgmlType.BF16, 517)]
    [InlineData(GgmlType.F32, 7)]
    public void MatchesSingleRowKernelsForAllShapes(GgmlType type, int k)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        foreach (var rows in new[] { 1, 15, 16, 37 })
        foreach (var tokens in new[] { 8, 9, 10, 11, 21 })
        foreach (var threads in new[] { 1, 4 })
        {
            var raw = RandomRows(type, rows, k, 100 + (int)type);
            var x = RandomActivations(tokens, k, 200 + tokens);
            var got = new float[tokens * rows];
            var guard = new float[tokens * rows + 32];
            guard.AsSpan().Fill(float.NaN);
            fixed (byte* pw = raw)
            fixed (float* px = x, pg = guard)
            {
                var expected = Reference(type, pw, rows, px, tokens, k);
                var projection = new GemmProjection(type, pw, GgmlTypeInfo.RowBytes(type, k), rows, pg + 16);
                Assert.True(PackedGemm.TryRun([projection], px, k, tokens, threads));
                AssertClose(expected, guard.AsSpan(16, tokens * rows), $"{type} rows={rows} tokens={tokens} threads={threads}");
            }
            // The kernel must not write outside the output matrix.
            Assert.True(guard.AsSpan(0, 16).ToArray().All(float.IsNaN) && guard.AsSpan(16 + tokens * rows).ToArray().All(float.IsNaN));
        }
    }

    /// <summary>Weights and activations at their limits give the largest int16 sums. The result must be exact, so a wrapped or saturated sum fails.</summary>
    [Theory]
    [InlineData(GgmlType.Q2_K)]
    [InlineData(GgmlType.Q3_K)]
    [InlineData(GgmlType.Q4_K)]
    [InlineData(GgmlType.Q5_K)]
    [InlineData(GgmlType.Q6_K)]
    [InlineData(GgmlType.Q4_0)]
    [InlineData(GgmlType.Q4_1)]
    [InlineData(GgmlType.Q5_0)]
    [InlineData(GgmlType.Q5_1)]
    [InlineData(GgmlType.Q8_0)]
    [InlineData(GgmlType.IQ4_NL)]
    [InlineData(GgmlType.IQ4_XS)]
    [InlineData(GgmlType.IQ3_S)]
    [InlineData(GgmlType.IQ3_XXS)]
    [InlineData(GgmlType.IQ2_S)]
    [InlineData(GgmlType.IQ2_XS)]
    [InlineData(GgmlType.IQ2_XXS)]
    public void ExtremeValuesDoNotOverflow(GgmlType type)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        const int k = 512, tokens = 11;
        byte[] fills = type == GgmlType.Q8_0 ? [0x00, 0x7F, 0x81, 0xFF] : [0x00, 0xFF, 0x0F, 0xF0];
        var rows = fills.Length * 4;
        var rowBytes = (int)GgmlTypeInfo.RowBytes(type, k);
        var raw = RandomRows(type, rows, k, 1);
        var ts = GgmlTypeInfo.TypeSize(type);
        for (var r = 0; r < rows; r++)
        for (var o = r * rowBytes; o < (r + 1) * rowBytes; o += ts)
        {
            var block = raw.AsSpan(o, ts);
            var before = block.ToArray();
            block.Fill(fills[r % fills.Length]);
            foreach (var scale in ScaleOffsets(type)) before.AsSpan(scale, 2).CopyTo(block[scale..]);
        }
        // Activations of +1 and -1 quantize to +127 and -127 without a rounding error.
        var x = new float[tokens * k];
        for (var t = 0; t < tokens; t++)
        for (var i = 0; i < k; i++)
            x[t * k + i] = (t % 4) switch { 0 => 1f, 1 => -1f, 2 => (i & 1) == 0 ? 1f : -1f, _ => (i & 2) == 0 ? 1f : -1f };
        var got = new float[tokens * rows];
        var dense = new float[k];
        fixed (byte* pw = raw)
        fixed (float* px = x, pg = got, pd = dense)
        {
            Assert.True(PackedGemm.TryRun([new(type, pw, rowBytes, rows, pg)], px, k, tokens, 1));
            for (var r = 0; r < rows; r++)
            {
                GgmlQuant.DequantizeRow(type, pw + (long)r * rowBytes, pd, k);
                var magnitude = dense.Sum(v => Math.Abs((double)v));
                for (var t = 0; t < tokens; t++)
                {
                    var expected = 0.0;
                    for (var i = 0; i < k; i++) expected += (double)dense[i] * x[t * k + i];
                    Assert.True(Math.Abs(expected - got[t * rows + r]) <= magnitude * 2e-6 + 1e-4, $"{type} row {r} token {t}: expected {expected}, got {got[t * rows + r]}");
                }
            }
        }
    }

    [Theory]
    [InlineData(GgmlType.Q4_K, GgmlType.Q8_0, GgmlType.Q6_K, GgmlType.Q5_0)]
    [InlineData(GgmlType.Q3_K, GgmlType.Q4_1, GgmlType.Q2_K, GgmlType.Q5_1)]
    [InlineData(GgmlType.IQ4_XS, GgmlType.IQ4_NL, GgmlType.IQ3_S, GgmlType.IQ3_XXS)]
    [InlineData(GgmlType.IQ2_S, GgmlType.IQ2_XXS, GgmlType.IQ2_XS, GgmlType.IQ2_S)]
    [InlineData(GgmlType.F16, GgmlType.Q4_K, GgmlType.BF16, GgmlType.Q8_0)]
    [InlineData(GgmlType.BF16, GgmlType.F32, GgmlType.F16, GgmlType.F32)]
    public void MixedProjectionsShareOneActivationPass(params GgmlType[] types)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        const int k = 512, tokens = 13;
        int[] rows = [48, 17, 33, 5];
        var x = RandomActivations(tokens, k, 7);
        var raw = types.Select((t, i) => RandomRows(t, rows[i], k, 300 + i)).ToArray();
        var output = rows.Select(r => new float[r * tokens]).ToArray();
        var bias = Enumerable.Range(0, 17).Select(i => i * 0.25f - 2f).ToArray();
        var pins = raw.Select(a => GCHandle.Alloc(a, GCHandleType.Pinned)).Concat(output.Select(a => GCHandle.Alloc(a, GCHandleType.Pinned))).ToArray();
        try
        {
            fixed (float* px = x, pb = bias)
            {
                var projections = new GemmProjection[4];
                for (var i = 0; i < 4; i++)
                    projections[i] = new GemmProjection(types[i], (byte*)pins[i].AddrOfPinnedObject(), GgmlTypeInfo.RowBytes(types[i], k), rows[i], (float*)pins[i + 4].AddrOfPinnedObject(), i == 1 ? pb : null);
                Assert.True(PackedGemm.TryRun(projections, px, k, tokens, 4));
                for (var i = 0; i < 4; i++)
                {
                    var expected = Reference(types[i], (byte*)pins[i].AddrOfPinnedObject(), rows[i], px, tokens, k);
                    if (i == 1) for (var j = 0; j < expected.Length; j++) expected[j] += bias[j % 17];
                    AssertClose(expected, output[i], $"projection {i} ({types[i]})");
                }
            }
        }
        finally { foreach (var p in pins) p.Free(); }
    }

    [Theory]
    [InlineData(GgmlType.Q4_K, GgmlType.Q6_K)]
    [InlineData(GgmlType.F16, GgmlType.F32)]
    public void GatedActivationMultipliesTheActivatedGate(GgmlType gateType, GgmlType upType)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        const int k = 512, tokens = 9, rows = 40;
        var gate = RandomRows(gateType, rows, k, 1);
        var up = RandomRows(upType, rows, k, 2);
        var x = RandomActivations(tokens, k, 3);
        for (var i = 0; i < x.Length; i++) x[i] *= 0.05f; // Keep the gate in the range where SiLU is not linear.
        float[] g = new float[rows * tokens], u = new float[rows * tokens];
        fixed (byte* pgw = gate, puw = up)
        fixed (float* px = x, pg = g, pu = u)
        {
            var eg = Reference(gateType, pgw, rows, px, tokens, k);
            var eu = Reference(upType, puw, rows, px, tokens, k);
            Assert.True(PackedGemm.TryRun([new(gateType, pgw, GgmlTypeInfo.RowBytes(gateType, k), rows, pg), new(upType, puw, GgmlTypeInfo.RowBytes(upType, k), rows, pu)], px, k, tokens, 4, GemmActivation.SwiGlu));
            for (var i = 0; i < eg.Length; i++)
            {
                var expected = eg[i] / (1f + MathF.Exp(-eg[i])) * eu[i];
                Assert.True(MathF.Abs(expected - g[i]) <= MathF.Abs(expected) * 2e-3f + 2e-3f, $"[{i}]: expected {expected}, got {g[i]} (gate {eg[i]}, up {eu[i]})");
            }
        }
    }

    [Theory]
    [InlineData(GgmlType.Q4_K)]
    [InlineData(GgmlType.BF16)]
    public void PrologueGivesTheSameBitsAsSeparateResidualAndNorm(GgmlType type)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        const int k = 512, tokens = 11, rows = 40;
        var w = RandomRows(type, rows, k, 5);
        float[] state1 = RandomActivations(tokens, k, 6), residual = RandomActivations(tokens, k, 7), norm = RandomActivations(2, k, 8)[..k];
        var state2 = (float[])state1.Clone();
        float[] x1 = new float[tokens * k], x2 = new float[tokens * k], out1 = new float[tokens * rows], out2 = new float[tokens * rows];
        fixed (byte* pw = w)
        fixed (float* s1 = state1, s2 = state2, r = residual, n = norm, px1 = x1, px2 = x2, o1 = out1, o2 = out2)
        {
            var rowBytes = GgmlTypeInfo.RowBytes(type, k);
            new GemmPrologue(s1, r, n, 1e-5f).RunAll(px1, k, tokens, 4);
            Assert.True(PackedGemm.TryRun([new(type, pw, rowBytes, rows, o1)], px1, k, tokens, 4));
            Assert.True(PackedGemm.TryRun([new(type, pw, rowBytes, rows, o2)], px2, k, tokens, 4, prologue: new GemmPrologue(s2, r, n, 1e-5f)));
        }
        Assert.Equal(state1, state2);
        Assert.Equal(x1, x2);
        Assert.Equal(out1, out2);
    }

    [Fact]
    public void RejectsUnsupportedWork()
    {
        var x = stackalloc float[256 * 8];
        var w = stackalloc byte[4096];
        var o = stackalloc float[64];
        Assert.False(PackedGemm.TryRun([new(GgmlType.Q8_1, w, 288, 1, o)], x, 256, 8, 1));
        Assert.False(PackedGemm.TryRun([new(GgmlType.Q4_K, w, 144, 1, o)], x, 128, 8, 1));
        Assert.False(PackedGemm.TryRun([new(GgmlType.Q4_K, w, 144, 1, o)], x, 256, PackedGemm.MinTokens - 1, 1));
    }
}
