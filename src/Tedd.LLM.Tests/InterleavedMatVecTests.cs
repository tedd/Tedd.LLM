// Purpose: verify the interleaved decode kernels against the single-row kernels.
// Responsibilities: cover every supported weight type, extreme values, subnormal scales, partial row ranges, and bias.
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed unsafe class InterleavedMatVecTests
{
    private static readonly GgmlType[] Types =
    [
        GgmlType.Q4_0, GgmlType.Q4_1, GgmlType.Q5_0, GgmlType.Q5_1, GgmlType.Q8_0, GgmlType.Q2_K, GgmlType.Q3_K, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K,
        GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.IQ3_S, GgmlType.IQ3_XXS, GgmlType.IQ2_S, GgmlType.IQ2_XS, GgmlType.IQ2_XXS
    ];

    private static bool IsK(GgmlType type) => GgmlTypeInfo.IsKQuant(type);

    private static int[] Widths(GgmlType type) => IsK(type) ? [256, 1024, 2560] : [32, 96, 896, 960, 1024];

    private static float[] Run(GgmlType type, byte[] raw, int rows, float[] x, int k, float[] bias = null, int r0 = 0, int r1 = -1)
    {
        var rowBytes = (long)GgmlTypeInfo.RowBytes(type, k);
        var panelBytes = InterleavedMatVec.PanelBytes(type, k);
        var output = new float[rows];
        var q8k = new BlockQ8_K[Math.Max(1, k / 256)];
        var q81 = new BlockQ8_1[k / 32];
        var panels = (byte*)NativeMemory.AlignedAlloc((nuint)(panelBytes * (rows / 8)), 64);
        try
        {
            fixed (byte* w = raw)
            fixed (float* px = x)
            fixed (float* po = output)
            fixed (float* pb = bias)
            fixed (BlockQ8_K* pk = q8k)
            fixed (BlockQ8_1* p1 = q81)
            {
                for (var p = 0; p < rows / 8; p++)
                    InterleavedMatVec.Interleave(type, w + p * 8 * rowBytes, rowBytes, k, panels + p * panelBytes);
                if (IsK(type)) GgmlQuant.QuantizeRowQ8_K(px, pk, k);
                else GgmlQuant.QuantizeRowQ8_1(px, p1, k);
                InterleavedMatVec.MatVecRows(InterleavedMatVec.Tagged(type), panels, panelBytes / 8, p1, pk, po, pb, k, r0, r1 < 0 ? rows : r1);
            }
        }
        finally
        {
            NativeMemory.AlignedFree(panels);
        }
        return output;
    }

    private static float[] Expected(GgmlType type, byte[] raw, int rows, float[] x, int k)
    {
        fixed (byte* w = raw)
        fixed (float* px = x)
            return PackedGemmTests.Reference(type, w, rows, px, 1, k);
    }

    private static void SetScales(GgmlType type, byte[] raw, Func<int, ushort> scale)
    {
        var size = GgmlTypeInfo.TypeSize(type);
        for (int o = 0, i = 0; o < raw.Length; o += size)
            foreach (var offset in PackedGemmTests.ScaleOffsets(type))
                BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(o + offset, 2), scale(i++));
    }

    [Fact]
    public void PrefillPanelsAreEqualFromBothLayouts()
    {
        var rng = new Random(11);
        foreach (var type in Types)
        {
            foreach (var k in Widths(type))
            {
                if (!InterleavedMatVec.Supports(type, k, 16)) return;
                var rowBytes = GgmlTypeInfo.RowBytes(type, k);
                var raw = new byte[16 * rowBytes];
                rng.NextBytes(raw); // All bit patterns of the values and of the integer scales.
                SetScales(type, raw, i => (ushort)((i & 1) << 15 | rng.Next(0x7C00))); // All finite half-precision values.
                var panelBytes = InterleavedMatVec.PanelBytes(type, k);
                var interleaved = (byte*)NativeMemory.AlignedAlloc((nuint)(2 * panelBytes), 64);
                const int Size = 64 * 1024;
                var expected = (byte*)NativeMemory.AlignedAlloc(Size, 64);
                var actual = (byte*)NativeMemory.AlignedAlloc(Size, 64);
                try
                {
                    fixed (byte* w = raw)
                    {
                        for (var p = 0; p < 2; p++)
                            InterleavedMatVec.Interleave(type, w + p * 8 * rowBytes, rowBytes, k, interleaved + p * panelBytes);
                        for (var col = 0; col < k; col += 1024)
                        {
                            new Span<byte>(expected, Size).Fill(0xA5);
                            new Span<byte>(actual, Size).Fill(0xA5);
                            var cols = Math.Min(1024, k - col);
                            PackedGemm.Pack(type, w, rowBytes, 16, col, cols, expected);
                            PackedGemm.PackInterleaved(type, interleaved, panelBytes, k, col, cols, actual);
                            Assert.True(new ReadOnlySpan<byte>(expected, Size).SequenceEqual(new ReadOnlySpan<byte>(actual, Size)), $"{type} k={k} col={col}");
                        }
                    }
                }
                finally
                {
                    NativeMemory.AlignedFree(interleaved);
                    NativeMemory.AlignedFree(expected);
                    NativeMemory.AlignedFree(actual);
                }
            }
        }
    }

    [Fact]
    public void MatchesTheRowKernels()
    {
        foreach (var type in Types)
        {
            foreach (var k in Widths(type))
            {
                if (!InterleavedMatVec.Supports(type, k, 24)) return;
                var raw = PackedGemmTests.RandomRows(type, 24, k, 11 + k);
                var x = PackedGemmTests.RandomActivations(2, k, 5).AsSpan(0, k).ToArray();
                PackedGemmTests.AssertClose(Expected(type, raw, 24, x, k), Run(type, raw, 24, x, k), $"{type} k={k}");
                Assert.All(Run(type, raw, 24, new float[k], k), v => Assert.Equal(0f, v));
            }
        }
    }

    /// <summary>A matrix without a copy: the bits of a row do not depend on the range, and the kernel writes only the rows of the range.</summary>
    [Fact]
    public void RowsWithoutACopyDoNotDependOnTheRange()
    {
        const int rows = 21;
        foreach (var type in Types)
        {
            foreach (var k in Widths(type))
            {
                if (!InterleavedMatVec.Supports(type, k, 8)) return;
                var raw = PackedGemmTests.RandomRows(type, rows, k, 31 + k);
                var x = PackedGemmTests.RandomActivations(2, k, 6).AsSpan(0, k).ToArray();
                var whole = RunGgufRows(type, raw, rows, x, k, 0, rows);
                PackedGemmTests.AssertClose(Expected(type, raw, rows, x, k), whole, $"{type} k={k}");
                foreach (var (r0, r1) in new[] { (0, 1), (3, 12), (8, 16), (13, 21), (20, 21) })
                {
                    var part = RunGgufRows(type, raw, rows, x, k, r0, r1);
                    for (var r = 0; r < rows; r++)
                        Assert.Equal(r >= r0 && r < r1 ? whole[r] : float.NaN, part[r]);
                }
            }
        }
    }

    private static float[] RunGgufRows(GgmlType type, byte[] raw, int rows, float[] x, int k, int r0, int r1)
    {
        var output = new float[rows];
        Array.Fill(output, float.NaN);
        var q8k = new BlockQ8_K[Math.Max(1, k / 256)];
        var q81 = new BlockQ8_1[k / 32];
        fixed (byte* w = raw)
        fixed (float* px = x, po = output)
        fixed (BlockQ8_K* pk = q8k)
        fixed (BlockQ8_1* p1 = q81)
        {
            if (IsK(type)) GgmlQuant.QuantizeRowQ8_K(px, pk, k);
            else GgmlQuant.QuantizeRowQ8_1(px, p1, k);
            InterleavedMatVec.GgufRows(type, w, GgmlTypeInfo.RowBytes(type, k), p1, pk, k, po, r0, r1);
        }
        return output;
    }

    [Fact]
    public void CopiesMustFitInThePhysicalMemory()
    {
        using var w = new SmallBatchDecodeTests.Matrix(GgmlType.Q4_K, 64, 512, 1);
        if (!InterleavedMatVec.Supports(GgmlType.Q4_K, 512, 64)) return;
        var bytes = 8 * InterleavedMatVec.PanelBytes(GgmlType.Q4_K, 512);
        Assert.Null(InterleavedWeights.TryCreate([w.Info], 2, physicalMemory: bytes));
        Assert.True(w.Info.Interleaved == null);
        using var copies = InterleavedWeights.TryCreate([w.Info], 2, physicalMemory: 2 * bytes);
        Assert.NotNull(copies);
        Assert.True(w.Info.Interleaved != null);
    }

    [Fact]
    public void ExtremeValuesDoNotOverflow()
    {
        foreach (var type in Types)
        {
            foreach (var fill in new byte[] { 0x00, 0x7F, 0x80, 0xFF })
            {
                foreach (var pattern in new Func<int, float>[] { _ => 1f, _ => -1f, i => (i & 1) == 0 ? 1f : -1f, i => (i & 16) == 0 ? 1f : -1f })
                {
                    const int k = 512;
                    if (!InterleavedMatVec.Supports(type, k, 8)) return;
                    var raw = new byte[8 * (int)GgmlTypeInfo.RowBytes(type, k)];
                    Array.Fill(raw, fill);
                    SetScales(type, raw, _ => GgmlQuant.Fp32ToFp16(0.01f));
                    var x = Enumerable.Range(0, k).Select(pattern).ToArray();
                    PackedGemmTests.AssertClose(Expected(type, raw, 8, x, k), Run(type, raw, 8, x, k), $"{type} fill={fill:X2}");
                }
            }
        }
    }

    [Fact]
    public void SubnormalAndSignedScalesAreExact()
    {
        ushort[] scales = [0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x8400, 0x0000, 0x8000, 0x0200, 0x3C00, 0xBC00];
        foreach (var type in Types)
        {
            foreach (var scale in scales)
            {
                const int k = 256;
                if (!InterleavedMatVec.Supports(type, k, 8)) return;
                var raw = PackedGemmTests.RandomRows(type, 8, k, 3);
                SetScales(type, raw, _ => scale);
                var x = PackedGemmTests.RandomActivations(2, k, 9).AsSpan(0, k).ToArray();
                PackedGemmTests.AssertClose(Expected(type, raw, 8, x, k), Run(type, raw, 8, x, k), $"{type} scale={scale:X4}");
            }
        }
    }

    [Fact]
    public void PartialRangesAndBias()
    {
        foreach (var type in Types)
        {
            const int k = 512;
            if (!InterleavedMatVec.Supports(type, k, 24)) return;
            var raw = PackedGemmTests.RandomRows(type, 24, k, 21);
            var x = PackedGemmTests.RandomActivations(2, k, 22).AsSpan(0, k).ToArray();
            var bias = Enumerable.Range(0, 24).Select(i => i - 11.5f).ToArray();
            var whole = Run(type, raw, 24, x, k);
            foreach (var (r0, r1) in new[] { (0, 24), (3, 21), (9, 14), (8, 16), (7, 8) })
            {
                var part = Run(type, raw, 24, x, k, bias, r0, r1);
                for (var r = 0; r < 24; r++)
                    Assert.Equal(r >= r0 && r < r1 ? whole[r] + bias[r] : 0f, part[r]);
            }
        }
    }
}
