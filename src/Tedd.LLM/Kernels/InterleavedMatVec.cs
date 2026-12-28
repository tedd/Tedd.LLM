using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Kernels;

/// <summary>
/// Weight layout and kernels for single-token decode. A panel holds 8 rows that are interleaved in units of 4 bytes. One vector load thus has 4 bytes of each row,
/// one broadcast of 4 activations serves 8 rows, and the weights of a panel are one sequential stream.
/// A panel has the bytes of 8 GGUF rows: first the half-precision block scales, padded to a cache line so that all vectors stay aligned, then the vectors.
/// </summary>
internal static unsafe class InterleavedMatVec
{
    internal const int Rows = 8;

    // A type with this bit means "8-row panels of the base type". Only the decode dispatches make such a value.
    private const int Tag = 0x100;
    private const int PrefetchLead = 2048;

    internal static bool IsTagged(GgmlType type) => ((int)type & Tag) != 0;
    internal static GgmlType Tagged(GgmlType type) => (GgmlType)((int)type | Tag);

    internal static bool Supports(GgmlType type, long k, long m) =>
        Avx2.IsSupported && Fma.IsSupported && m > 0 && m % Rows == 0 && k > 0 && type switch
        {
            _ when GgmlTypeInfo.IsBlock32(type) => k % 32 == 0,
            _ when GgmlTypeInfo.IsKQuant(type) => k % 256 == 0,
            _ => false
        };

    /// <summary>Columns of a block, vector bytes of 8 blocks, and half-precision values of a block.</summary>
    internal static (int Columns, int VectorBytes, int Scales) Shape(GgmlType type) => type switch
    {
        GgmlType.Q4_0 => (32, 128, 1),
        GgmlType.Q4_1 => (32, 128, 2),
        GgmlType.Q5_0 => (32, 160, 1),
        GgmlType.Q5_1 => (32, 160, 2),
        GgmlType.Q8_0 => (32, 256, 1),
        GgmlType.Q2_K => (256, 640, 2),
        GgmlType.Q3_K => (256, 864, 1),
        GgmlType.Q4_K => (256, 1120, 2),
        GgmlType.Q5_K => (256, 1376, 2),
        GgmlType.Q6_K => (256, 1664, 1),
        GgmlType.IQ4_NL => (32, 128, 1),
        _ when Codebook.ScaleBytes(type) != 0 => (256, Rows * (Codebook.ScaleBytes(type) + Codebook.CodeBytes), 1),
        _ => throw new NotSupportedException(type.ToString())
    };

    internal static long ScaleBytes(int blocks, int scales) => ((long)blocks * scales * Rows * sizeof(ushort) + 63) & ~63L;

    internal static long PanelBytes(GgmlType type, int k)
    {
        var (columns, vectorBytes, scales) = Shape(type);
        return ScaleBytes(k / columns, scales) + (((long)(k / columns) * vectorBytes + 63) & ~63L);
    }

    /// <summary>
    /// Address to prefetch while the kernel reads <paramref name="p"/>. It does not go past <paramref name="last"/>, the last cache line of the claimed rows:
    /// the lines after it belong to another thread, and a second transfer of them costs memory bandwidth, which is the limit of decode with many threads.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte* Ahead(byte* p, byte* last)
    {
        p += PrefetchLead;
        return p > last ? last : p;
    }

    /// <summary>Prefetch <paramref name="bytes"/> (a constant) for the block that is <see cref="PrefetchLead"/> bytes after <paramref name="p"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PrefetchBlock(byte* p, byte* last, [ConstantExpected] int bytes)
    {
        p = Ahead(p, last - (bytes - 64));
        Sse.Prefetch0(p);
        Sse.Prefetch0(p + 64);
        if (bytes > 128) Sse.Prefetch0(p + 128);
        if (bytes > 192) Sse.Prefetch0(p + 192);
    }

    /// <summary>The kernels prefetch from their vectors on. This covers the lines that the scales of the panel shift that window.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte* Vectors(byte* panel, long scaleBytes, byte* last)
    {
        for (long o = 0; o < scaleBytes; o += 64)
            Sse.Prefetch0(Ahead(panel + o, last));
        return panel + scaleBytes;
    }

    // =========================================================================
    // Layout conversion
    // =========================================================================

    /// <summary>Convert 8 GGUF rows into one panel.</summary>
    internal static void Interleave(GgmlType type, byte* src, long rowBytes, int k, byte* panel)
    {
        var (columns, vectorBytes, scaleCount) = Shape(type);
        var n = k / columns;
        var scales = (ushort*)panel;
        byte* decoded = stackalloc byte[Rows * Codebook.MaxDecodedBytes];
        panel += ScaleBytes(n, scaleCount);
        for (var i = 0; i < n; i++, panel += vectorBytes)
        {
            switch (type)
            {
                case GgmlType.Q4_0:
                case GgmlType.Q4_1:
                case GgmlType.IQ4_NL:
                    Scale(src, rowBytes, 0, ref scales);
                    if (type == GgmlType.Q4_1) Scale(src, rowBytes, 2, ref scales);
                    src += 2 * scaleCount;
                    Dwords(src, rowBytes, 4, panel);
                    src += 16;
                    break;
                case GgmlType.Q5_0:
                case GgmlType.Q5_1:
                    Scale(src, rowBytes, 0, ref scales);
                    if (type == GgmlType.Q5_1) Scale(src, rowBytes, 2, ref scales);
                    src += 2 * scaleCount;
                    for (var r = 0; r < Rows; r++)
                        ((uint*)panel)[r] = SpreadHighBits(Unsafe.ReadUnaligned<uint>(src + r * rowBytes));
                    Dwords(src + 4, rowBytes, 4, panel + 32);
                    src += 20;
                    break;
                case GgmlType.Q8_0:
                    Scale(src, rowBytes, 0, ref scales);
                    Dwords(src + 2, rowBytes, 8, panel);
                    src += sizeof(BlockQ8_0);
                    break;
                case GgmlType.Q2_K:
                    // 16 bytes with a scale and a minimum of 4 bits each, then the values.
                    Scale(src, rowBytes, 80, ref scales);
                    Scale(src, rowBytes, 82, ref scales);
                    Dwords(src, rowBytes, 20, panel);
                    src += sizeof(BlockQ2_K);
                    break;
                case GgmlType.Q3_K:
                    // 12 bytes of 6-bit scales, the high bits, then the low bits of the values.
                    Scale(src, rowBytes, 108, ref scales);
                    Dwords(src + 96, rowBytes, 3, panel);
                    Dwords(src, rowBytes, 24, panel + 96);
                    src += sizeof(BlockQ3_K);
                    break;
                case GgmlType.Q4_K:
                case GgmlType.Q5_K:
                    // d, dmin, 12 bytes of 6-bit scales and minimums, then the values (Q5_K: the high bits first).
                    Scale(src, rowBytes, 0, ref scales);
                    Scale(src, rowBytes, 2, ref scales);
                    Dwords(src + 4, rowBytes, (vectorBytes / Rows) / 4, panel);
                    src += type == GgmlType.Q4_K ? sizeof(BlockQ4_K) : sizeof(BlockQ5_K);
                    break;
                case GgmlType.Q6_K:
                    Scale(src, rowBytes, 208, ref scales);
                    Dwords(src + 192, rowBytes, 4, panel);
                    Dwords(src + 128, rowBytes, 16, panel + 128);
                    Dwords(src, rowBytes, 32, panel + 640);
                    src += sizeof(BlockQ6_K);
                    break;
                case GgmlType.IQ4_XS:
                case GgmlType.IQ3_S:
                case GgmlType.IQ3_XXS:
                case GgmlType.IQ2_S:
                case GgmlType.IQ2_XS:
                case GgmlType.IQ2_XXS:
                {
                    // 8 or 16 bytes with an integer scale each, then the codes.
                    Scale(src, rowBytes, 0, ref scales);
                    var decodedBytes = vectorBytes / Rows;
                    for (var r = 0; r < Rows; r++)
                        Codebook.Decode(type, src + r * rowBytes, (sbyte*)decoded + r * decodedBytes, decoded + r * decodedBytes + Codebook.ScaleBytes(type));
                    Dwords(decoded, decodedBytes, decodedBytes / 4, panel);
                    src += GgmlTypeInfo.TypeSize(type);
                    break;
                }
            }
        }
    }

    private static void Scale(byte* src, long rowBytes, int offset, ref ushort* scales)
    {
        for (var r = 0; r < Rows; r++)
            *scales++ = Unsafe.ReadUnaligned<ushort>(src + r * rowBytes + offset);
    }

    private static void Dwords(byte* src, long rowBytes, int count, byte* dst)
    {
        var i = 0;
        for (; i <= count - 4; i += 4, src += 16, dst += 128)
        {
            PackedGemm.Transpose4(src, rowBytes, out var v0, out var v1, out var v2, out var v3);
            Avx.Store(dst, v0);
            Avx.Store(dst + 32, v1);
            Avx.Store(dst + 64, v2);
            Avx.Store(dst + 96, v3);
        }
        var d = (uint*)dst;
        for (; i < count; i++, src += 4)
            for (var r = 0; r < Rows; r++)
                *d++ = Unsafe.ReadUnaligned<uint>(src + r * rowBytes);
    }

    /// <summary>Q5_0 and Q5_1: bit c is the high bit of column c. In a panel, byte b has the columns b + 4 s (bit 2 s) and b + 4 s + 16 (bit 2 s + 1).</summary>
    private static uint SpreadHighBits(uint bits)
    {
        var result = 0u;
        for (var b = 0; b < 4; b++)
            for (var s = 0; s < 4; s++)
                result |= (((bits >> (b + 4 * s)) & 1) | (((bits >> (b + 4 * s + 16)) & 1) << 1)) << (8 * b + 2 * s);
        return result;
    }

    // =========================================================================
    // Row ranges
    // =========================================================================

    /// <summary>
    /// output[r] = W[r] * x + bias[r] for r0 to r1. A range that starts or ends in a panel is permitted.
    /// <paramref name="prefetchEnd"/> is the end of the rows that the caller will read after r1, or 0.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    internal static void MatVecRows(GgmlType tagged, byte* w, long rowBytes, BlockQ8_1* q81, BlockQ8_K* q8k, float* output, float* bias, int k, int r0, int r1, int prefetchEnd = 0)
    {
        float* part = stackalloc float[Rows];
        var last = LastLine(w, rowBytes, Math.Max(r1, prefetchEnd));
        var baseType = (GgmlType)((int)tagged & ~Tag);
        if (baseType == GgmlType.Q6_K && k / 256 <= 64)
        {
            // Precompute activation-only Q6_K offset sums ONCE for the whole row chunk instead of once per 8-row panel!
            var n = k / 256;
            int* starts = stackalloc int[n * 16];
            PrecomputeQ6KStarts(q8k, n, starts);
            for (var r = r0 & ~(Rows - 1); r < r1; r += Rows)
            {
                if (r >= r0 && r + Rows <= r1)
                {
                    PanelQ6KPrepared(w + r * rowBytes, last, q8k, n, starts, output + r);
                    continue;
                }
                PanelQ6KPrepared(w + r * rowBytes, last, q8k, n, starts, part);
                for (var i = Math.Max(r, r0); i < Math.Min(r + Rows, r1); i++)
                    output[i] = part[i - r];
            }
            if (bias != null)
                for (var r = r0; r < r1; r++)
                    output[r] += bias[r];
            return;
        }
        for (var r = r0 & ~(Rows - 1); r < r1; r += Rows)
        {
            if (r >= r0 && r + Rows <= r1)
            {
                Panel(tagged, w + r * rowBytes, last, q81, q8k, k, output + r);
                continue;
            }
            Panel(tagged, w + r * rowBytes, last, q81, q8k, k, part);
            for (var i = Math.Max(r, r0); i < Math.Min(r + Rows, r1); i++)
                output[i] = part[i - r];
        }
        if (bias != null)
            for (var r = r0; r < r1; r++)
                output[r] += bias[r];
    }

    /// <summary>
    /// Rows [r0, r1) of a matrix that has no copy. Groups of 8 GGUF rows go through a temporary panel, 1024 columns at a time, so that it stays in L1.
    /// A row gets the same bits in each group of rows.
    /// </summary>
    [SkipLocalsInit]
    internal static void GgufRows(GgmlType type, byte* w, long rowBytes, BlockQ8_1* q81, BlockQ8_K* q8k, int k, float* output, int r0, int r1)
    {
        const int Columns = 1024;
        var panelBytes = (int)PanelBytes(type, Columns);
        var partBytes = GgmlTypeInfo.RowBytes(type, Columns);
        byte* memory = stackalloc byte[panelBytes + 63 + Rows * (int)partBytes];
        var panel = (byte*)(((nint)memory + 63) & ~63);
        var copy = panel + panelBytes;
        float* part = stackalloc float[Rows];
        for (var r = r0; r < r1; r += Rows)
        {
            var rows = Math.Min(Rows, r1 - r);
            var sums = Vector256<float>.Zero;
            for (var c = 0; c < k; c += Columns)
            {
                var columns = Math.Min(Columns, k - c);
                var source = w + r * rowBytes + GgmlTypeInfo.RowBytes(type, c);
                var stride = rowBytes;
                if (rows < Rows)
                {
                    // Repeat the last row, because a panel always has 8.
                    stride = GgmlTypeInfo.RowBytes(type, columns);
                    for (var i = 0; i < Rows; i++)
                        Unsafe.CopyBlockUnaligned(copy + i * stride, source + Math.Min(i, rows - 1) * rowBytes, (uint)stride);
                    source = copy;
                }
                Interleave(type, source, stride, columns, panel);
                Panel(type, panel, panel + panelBytes - 64, q81 + c / 32, q8k + c / 256, columns, part);
                sums = Avx.Add(sums, Avx.LoadVector256(part));
            }
            Avx.Store(part, sums);
            for (var i = 0; i < rows; i++) output[r + i] = part[i];
        }
    }

    /// <summary>The last cache line of the panels before row <paramref name="end"/>.</summary>
    internal static byte* LastLine(byte* w, long rowBytes, int end) => w + (end + Rows - 1) / Rows * (Rows * rowBytes) - 64;

    /// <summary>dst[0..8] = the dot products of the 8 rows of one panel. Prefetches stop at <paramref name="last"/>.</summary>
    internal static void Panel(GgmlType tagged, byte* w, byte* last, BlockQ8_1* q81, BlockQ8_K* q8k, int k, float* dst)
    {
        var type = (GgmlType)((int)tagged & ~Tag);
        switch (type)
        {
            case GgmlType.Q4_0: PanelQ4<Symmetric>(w, last, q81, k / 32, dst); break;
            case GgmlType.Q4_1: PanelQ4<WithMinimum>(w, last, q81, k / 32, dst); break;
            case GgmlType.Q5_0: PanelQ5<Symmetric>(w, last, q81, k / 32, dst); break;
            case GgmlType.Q5_1: PanelQ5<WithMinimum>(w, last, q81, k / 32, dst); break;
            case GgmlType.Q8_0: PanelQ80(w, last, q81, k / 32, dst); break;
            case GgmlType.Q2_K: PanelLowBits<WithMinimum>(w, last, q8k, k / 256, dst); break;
            case GgmlType.Q3_K: PanelLowBits<Symmetric>(w, last, q8k, k / 256, dst); break;
            case GgmlType.Q4_K: PanelQ4K(w, last, q8k, k / 256, dst); break;
            case GgmlType.Q5_K: PanelQ5K(w, last, q8k, k / 256, dst); break;
            case GgmlType.Q6_K: PanelQ6K(w, last, q8k, k / 256, dst); break;
            case GgmlType.IQ4_NL: PanelIQ4NL(w, last, q81, k / 32, dst); break;
            case GgmlType.IQ4_XS:
            case GgmlType.IQ2_XXS: PanelCodes<WideValues>(type, w, last, q8k, k / 256, dst); break;
            case GgmlType.IQ3_S:
            case GgmlType.IQ3_XXS: PanelCodes<NarrowValues>(type, w, last, q8k, k / 256, dst); break;
            case GgmlType.IQ2_S:
            case GgmlType.IQ2_XS: PanelCodes<TwoScales>(type, w, last, q8k, k / 256, dst); break;
            default: throw new NotSupportedException(type.ToString());
        }
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<sbyte> Four(sbyte* q) => Avx2.BroadcastScalarToVector256((int*)q).AsSByte();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<byte> High(Vector256<byte> v) => Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), Vector256.Create((byte)0x0F));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<byte> Left(Vector256<byte> v, [ConstantExpected] byte count, byte mask) => Avx2.And(Avx2.ShiftLeftLogical(v.AsUInt16(), count).AsByte(), Vector256.Create(mask));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<byte> Right(Vector256<byte> v, [ConstantExpected] byte count, byte mask) => Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), count).AsByte(), Vector256.Create(mask));

    /// <summary>8 half-precision values to float, exact for all finite values. Subnormal halves go through an integer conversion, because subnormal float operands are slow on some CPUs.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> Halves(ushort* p)
    {
        var h = Avx2.ConvertToVector256Int32(p);
        var magnitude = Avx2.And(h, Vector256.Create(0x7FFF));
        var sign = Avx2.ShiftLeftLogical(Avx2.Xor(h, magnitude), 16).AsSingle();
        var normal = Avx2.Add(Avx2.ShiftLeftLogical(magnitude, 13), Vector256.Create(112 << 23)).AsSingle();
        var subnormal = Avx.Multiply(Avx.ConvertToVector256Single(magnitude), Vector256.Create(5.9604644775390625e-8f)); // 2^-24
        var isSubnormal = Avx2.CompareGreaterThan(Vector256.Create(0x400), magnitude).AsSingle();
        return Avx.Or(Avx.BlendVariable(normal, subnormal, isSubnormal), sign);
    }

    /// <summary>The two kinds of blocks: the values have a constant offset (Q4_0, Q5_0, Q3_K), or a minimum in the file (Q4_1, Q5_1, Q2_K).</summary>
    private interface IOffset { static abstract bool HasMinimum { get; } }
    private readonly struct Symmetric : IOffset { public static bool HasMinimum => false; }
    private readonly struct WithMinimum : IOffset { public static bool HasMinimum => true; }

    // =========================================================================
    // 32-column blocks
    // =========================================================================

    /// <summary>acc + (the products of a block) * its scales, where <paramref name="sum"/> has the products of the stored values, and <paramref name="offset"/> is their constant offset.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> AddBlock<T>(Vector256<float> acc, ref ushort* scales, BlockQ8_1* y, Vector256<float> sum, [ConstantExpected] float offset) where T : struct, IOffset
    {
        var d = Avx.BroadcastScalarToVector256(&y->D);
        var value = T.HasMinimum ? Avx.Multiply(sum, d) : Fma.MultiplySubtract(sum, d, Vector256.Create(offset * y->S));
        acc = Fma.MultiplyAdd(Halves(scales), value, acc);
        scales += Rows;
        if (!T.HasMinimum) return acc;
        acc = Fma.MultiplyAdd(Halves(scales), Avx.BroadcastScalarToVector256(&y->S), acc);
        scales += Rows;
        return acc;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelQ4<T>(byte* w, byte* last, BlockQ8_1* y, int n, float* dst) where T : struct, IOffset
    {
        var scales = (ushort*)w;
        w = Vectors(w, ScaleBytes(n, T.HasMinimum ? 2 : 1), last);
        var low = Vector256.Create((byte)0x0F);
        var acc = Vector256<float>.Zero;
        for (; n > 0; n--, w += 128, y++)
        {
            PrefetchBlock(w, last, 128);
            var q = y->Qs;
            var v0 = Avx.LoadVector256(w);
            var v1 = Avx.LoadVector256(w + 32);
            // 8 products of 2 * 15 * 127 fit in int16.
            var a = Avx2.MultiplyAddAdjacent(Avx2.And(v0, low), Four(q));
            var b = Avx2.MultiplyAddAdjacent(High(v0), Four(q + 16));
            a = Avx2.Add(a, Avx2.MultiplyAddAdjacent(Avx2.And(v1, low), Four(q + 4)));
            b = Avx2.Add(b, Avx2.MultiplyAddAdjacent(High(v1), Four(q + 20)));
            v0 = Avx.LoadVector256(w + 64);
            v1 = Avx.LoadVector256(w + 96);
            a = Avx2.Add(a, Avx2.MultiplyAddAdjacent(Avx2.And(v0, low), Four(q + 8)));
            b = Avx2.Add(b, Avx2.MultiplyAddAdjacent(High(v0), Four(q + 24)));
            a = Avx2.Add(a, Avx2.MultiplyAddAdjacent(Avx2.And(v1, low), Four(q + 12)));
            b = Avx2.Add(b, Avx2.MultiplyAddAdjacent(High(v1), Four(q + 28)));
            acc = AddBlock<T>(acc, ref scales, y, Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.Add(a, b), Vector256<short>.One)), 8f);
        }
        Avx.Store(dst, acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelQ5<T>(byte* w, byte* last, BlockQ8_1* y, int n, float* dst) where T : struct, IOffset
    {
        var scales = (ushort*)w;
        w = Vectors(w, ScaleBytes(n, T.HasMinimum ? 2 : 1), last);
        var low = Vector256.Create((byte)0x0F);
        var acc = Vector256<float>.Zero;
        for (; n > 0; n--, w += 160, y++)
        {
            PrefetchBlock(w, last, 192);
            var q = y->Qs;
            var h = Avx.LoadVector256(w);
            var v = Avx.LoadVector256(w + 32);
            // 4 products of 2 * 31 * 127 fit in int16, 8 products do not. a and b thus stay apart until the sum is int32.
            var a = Avx2.MultiplyAddAdjacent(Avx2.Or(Avx2.And(v, low), Left(h, 4, 0x10)), Four(q));
            var b = Avx2.MultiplyAddAdjacent(Avx2.Or(High(v), Left(h, 3, 0x10)), Four(q + 16));
            v = Avx.LoadVector256(w + 64);
            a = Avx2.Add(a, Avx2.MultiplyAddAdjacent(Avx2.Or(Avx2.And(v, low), Left(h, 2, 0x10)), Four(q + 4)));
            b = Avx2.Add(b, Avx2.MultiplyAddAdjacent(Avx2.Or(High(v), Left(h, 1, 0x10)), Four(q + 20)));
            v = Avx.LoadVector256(w + 96);
            a = Avx2.Add(a, Avx2.MultiplyAddAdjacent(Avx2.Or(Avx2.And(v, low), Avx2.And(h, Vector256.Create((byte)0x10))), Four(q + 8)));
            b = Avx2.Add(b, Avx2.MultiplyAddAdjacent(Avx2.Or(High(v), Right(h, 1, 0x10)), Four(q + 24)));
            v = Avx.LoadVector256(w + 128);
            a = Avx2.Add(a, Avx2.MultiplyAddAdjacent(Avx2.Or(Avx2.And(v, low), Right(h, 2, 0x10)), Four(q + 12)));
            b = Avx2.Add(b, Avx2.MultiplyAddAdjacent(Avx2.Or(High(v), Right(h, 3, 0x10)), Four(q + 28)));
            var sum = Avx2.Add(Avx2.MultiplyAddAdjacent(a, Vector256<short>.One), Avx2.MultiplyAddAdjacent(b, Vector256<short>.One));
            acc = AddBlock<T>(acc, ref scales, y, Avx.ConvertToVector256Single(sum), 16f);
        }
        Avx.Store(dst, acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> SignedDot(byte* w, sbyte* q)
    {
        var v = Avx.LoadVector256((sbyte*)w);
        return Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(v), Avx2.Sign(Four(q), v)), Vector256<short>.One);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelQ80(byte* w, byte* last, BlockQ8_1* y, int n, float* dst)
    {
        var scales = (ushort*)w;
        w = Vectors(w, ScaleBytes(n, 1), last);
        var acc = Vector256<float>.Zero;
        for (; n > 0; n--, w += 256, y++, scales += Rows)
        {
            PrefetchBlock(w, last, 256);
            var q = y->Qs;
            var a = Avx2.Add(SignedDot(w, q), SignedDot(w + 64, q + 8));
            var b = Avx2.Add(SignedDot(w + 32, q + 4), SignedDot(w + 96, q + 12));
            a = Avx2.Add(a, SignedDot(w + 128, q + 16));
            b = Avx2.Add(b, SignedDot(w + 160, q + 20));
            a = Avx2.Add(a, SignedDot(w + 192, q + 24));
            b = Avx2.Add(b, SignedDot(w + 224, q + 28));
            var scale = Avx.Multiply(Halves(scales), Avx.BroadcastScalarToVector256(&y->D));
            acc = Fma.MultiplyAdd(scale, Avx.ConvertToVector256Single(Avx2.Add(a, b)), acc);
        }
        Avx.Store(dst, acc);
    }

    // =========================================================================
    // 256-column super-blocks
    // =========================================================================

    /// <summary>For each 4-byte lane: copy byte (index) of the lane into the low byte of both int16 values.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<byte> PickLow(uint index) =>
        Vector256.Create(0x80008000u, 0x80048004u, 0x80088008u, 0x800C800Cu, 0x80008000u, 0x80048004u, 0x80088008u, 0x800C800Cu).AsByte() + Vector256.Create(index * 0x00010001u).AsByte();

    /// <summary>The 6-bit scales and minimums of a Q4_K or Q5_K super-block, 4 values of each row in a vector, and the correction for the minimums.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> ScalesAndMinimums(byte* w, BlockQ8_K* y, out Vector256<byte> scale03, out Vector256<byte> scale47)
    {
        var low4 = Vector256.Create((byte)0x0F);
        var low6 = Vector256.Create((byte)0x3F);
        var u0 = Avx.LoadVector256(w);
        var u1 = Avx.LoadVector256(w + 32);
        var u2 = Avx.LoadVector256(w + 64);
        scale03 = Avx2.And(u0, low6);
        scale47 = Avx2.Or(Avx2.And(u2, low4), Right(u0, 2, 0x30));
        var min03 = Avx2.And(u1, low6);
        var min47 = Avx2.Or(High(u2), Right(u1, 2, 0x30));

        // Sums of 32 activations, in pairs that agree with two minimums.
        var half = Ssse3.HorizontalAdd(Sse2.LoadVector128(y->Bsums), Sse2.LoadVector128(y->Bsums + 8));
        var sums = Vector256.Create(half, half).AsInt32();
        var first = Vector256.Create(0x80018000u, 0x80058004u, 0x80098008u, 0x800D800Cu, 0x80018000u, 0x80058004u, 0x80098008u, 0x800D800Cu).AsByte();
        var second = first + Vector256.Create(0x00020002u).AsByte();
        return Avx2.Add(
            Avx2.Add(
                Avx2.MultiplyAddAdjacent(Avx2.Shuffle(min03, first).AsInt16(), Avx2.Shuffle(sums, 0x00).AsInt16()),
                Avx2.MultiplyAddAdjacent(Avx2.Shuffle(min03, second).AsInt16(), Avx2.Shuffle(sums, 0x55).AsInt16())),
            Avx2.Add(
                Avx2.MultiplyAddAdjacent(Avx2.Shuffle(min47, first).AsInt16(), Avx2.Shuffle(sums, 0xAA).AsInt16()),
                Avx2.MultiplyAddAdjacent(Avx2.Shuffle(min47, second).AsInt16(), Avx2.Shuffle(sums, 0xFF).AsInt16())));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Accumulate(Vector256<float> acc, ushort* scales, float activationScale, Vector256<int> sum, Vector256<int> minimums)
    {
        var d = Vector256.Create(activationScale);
        acc = Fma.MultiplyAdd(Avx.Multiply(Halves(scales), d), Avx.ConvertToVector256Single(sum), acc);
        return Fma.MultiplyAddNegated(Avx.Multiply(Halves(scales + Rows), d), Avx.ConvertToVector256Single(minimums), acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StepQ4K(byte* v, sbyte* q, ref Vector256<short> a, ref Vector256<short> b)
    {
        var x = Avx.LoadVector256(v);
        a = Avx2.Add(a, Avx2.MultiplyAddAdjacent(Avx2.And(x, Vector256.Create((byte)0x0F)), Four(q)));
        b = Avx2.Add(b, Avx2.MultiplyAddAdjacent(High(x), Four(q + 32)));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelQ4K(byte* w, byte* last, BlockQ8_K* y, int n, float* dst)
    {
        var scales = (ushort*)w;
        w = Vectors(w, ScaleBytes(n, 2), last);
        var acc = Vector256<float>.Zero;
        for (; n > 0; n--, y++, scales += 2 * Rows)
        {
            var minimums = ScalesAndMinimums(w, y, out var scale, out var scale47);
            w += 96;
            var q = y->Qs;
            var sum = Vector256<int>.Zero;
            var pick = PickLow(0);
            for (var c = 0; c < 4; c++, w += 256, q += 64)
            {
                PrefetchBlock(w, last, 256);
                var a = Vector256<short>.Zero;
                var b = Vector256<short>.Zero;
                StepQ4K(w, q, ref a, ref b);
                StepQ4K(w + 32, q + 4, ref a, ref b);
                StepQ4K(w + 64, q + 8, ref a, ref b);
                StepQ4K(w + 96, q + 12, ref a, ref b);
                StepQ4K(w + 128, q + 16, ref a, ref b);
                StepQ4K(w + 160, q + 20, ref a, ref b);
                StepQ4K(w + 192, q + 24, ref a, ref b);
                StepQ4K(w + 224, q + 28, ref a, ref b);
                sum = Avx2.Add(sum, Avx2.MultiplyAddAdjacent(a, Avx2.Shuffle(scale, pick).AsInt16()));
                sum = Avx2.Add(sum, Avx2.MultiplyAddAdjacent(b, Avx2.Shuffle(scale, pick + Vector256.Create(0x00010001u).AsByte()).AsInt16()));
                if (c == 1)
                {
                    scale = scale47;
                    pick = PickLow(0);
                }
                else
                {
                    pick += Vector256.Create(0x00020002u).AsByte();
                }
            }
            acc = Accumulate(acc, scales, y->D, sum, minimums);
        }
        Avx.Store(dst, acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StepQ5K(byte* v, byte* h, Vector128<ushort> shift, sbyte* q, ref Vector256<short> a, ref Vector256<short> b)
    {
        var x = Avx.LoadVector256(v);
        var bits = Avx2.ShiftRightLogical(Avx.LoadVector256((ushort*)h), shift).AsByte();
        a = Avx2.Add(a, Avx2.MultiplyAddAdjacent(Avx2.Or(Avx2.And(x, Vector256.Create((byte)0x0F)), Left(bits, 4, 0x10)), Four(q)));
        b = Avx2.Add(b, Avx2.MultiplyAddAdjacent(Avx2.Or(High(x), Left(bits, 3, 0x10)), Four(q + 32)));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelQ5K(byte* w, byte* last, BlockQ8_K* y, int n, float* dst)
    {
        var scales = (ushort*)w;
        w = Vectors(w, ScaleBytes(n, 2), last);
        var acc = Vector256<float>.Zero;
        for (; n > 0; n--, y++, scales += 2 * Rows)
        {
            var minimums = ScalesAndMinimums(w, y, out var scale, out var scale47);
            var h = w + 96;
            w += 96 + 256;
            var q = y->Qs;
            var sum = Vector256<int>.Zero;
            for (var c = 0; c < 4; c++, w += 256, q += 64)
            {
                PrefetchBlock(w, last, 256);
                if (c == 2) scale = scale47;
                var shift = Vector128.CreateScalar((ushort)(2 * c));
                var scaleA = Avx2.Shuffle(scale, PickLow((uint)(c & 1) * 2)).AsInt16();
                var scaleB = Avx2.Shuffle(scale, PickLow((uint)(c & 1) * 2 + 1)).AsInt16();
                // 4 products of 2 * 31 * 127 fit in int16.
                for (var s = 0; s < 8; s += 4)
                {
                    var a = Vector256<short>.Zero;
                    var b = Vector256<short>.Zero;
                    StepQ5K(w + s * 32, h + s * 32, shift, q + s * 4, ref a, ref b);
                    StepQ5K(w + s * 32 + 32, h + s * 32 + 32, shift, q + s * 4 + 4, ref a, ref b);
                    StepQ5K(w + s * 32 + 64, h + s * 32 + 64, shift, q + s * 4 + 8, ref a, ref b);
                    StepQ5K(w + s * 32 + 96, h + s * 32 + 96, shift, q + s * 4 + 12, ref a, ref b);
                    sum = Avx2.Add(sum, Avx2.Add(Avx2.MultiplyAddAdjacent(a, scaleA), Avx2.MultiplyAddAdjacent(b, scaleB)));
                }
            }
            acc = Accumulate(acc, scales, y->D, sum, minimums);
        }
        Avx.Store(dst, acc);
    }

    /// <summary>Copy signed byte (index) of each 4-byte lane into both int16 values of the lane.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> SignedScale(byte* scales, [ConstantExpected] uint index) => SignedScale(Avx.LoadVector256(scales), index);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> SignedScale(Vector256<byte> scales, [ConstantExpected] uint index)
    {
        var pick = Vector256.Create(
            0x00800080u + index * 0x01000100u, 0x04800480u + index * 0x01000100u, 0x08800880u + index * 0x01000100u, 0x0C800C80u + index * 0x01000100u,
            0x00800080u + index * 0x01000100u, 0x04800480u + index * 0x01000100u, 0x08800880u + index * 0x01000100u, 0x0C800C80u + index * 0x01000100u).AsByte();
        return Avx2.ShiftRightArithmetic(Avx2.Shuffle(scales, pick).AsInt16(), 8);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StepQ6K(byte* h, byte* l, sbyte* q, ref Vector256<short> t0, ref Vector256<short> t1, ref Vector256<short> t2, ref Vector256<short> t3)
    {
        var low = Vector256.Create((byte)0x0F);
        var bits = Avx.LoadVector256(h);
        var x = Avx.LoadVector256(l);
        t0 = Avx2.Add(t0, Avx2.MultiplyAddAdjacent(Avx2.Or(Avx2.And(x, low), Left(bits, 4, 0x30)), Four(q)));
        t2 = Avx2.Add(t2, Avx2.MultiplyAddAdjacent(Avx2.Or(High(x), Avx2.And(bits, Vector256.Create((byte)0x30))), Four(q + 64)));
        x = Avx.LoadVector256(l + 256);
        t1 = Avx2.Add(t1, Avx2.MultiplyAddAdjacent(Avx2.Or(Avx2.And(x, low), Left(bits, 2, 0x30)), Four(q + 32)));
        t3 = Avx2.Add(t3, Avx2.MultiplyAddAdjacent(Avx2.Or(High(x), Right(bits, 2, 0x30)), Four(q + 96)));
    }

    /// <summary>
    /// 4 scale groups of 16 columns. The stored values have an offset of 32. Each int16 sum starts at -32 * (its activations), and 4 products of 2 * 32 * 127 fit in int16.
    /// The sums can wrap before the last product, but the addition is modular, so that the last value is exact.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> HalfQ6K(byte* h, byte* l, sbyte* q, int* start, Vector256<byte> sc0, Vector256<byte> sc1, [ConstantExpected] uint first, [ConstantExpected] uint second)
    {
        var t0 = Avx2.BroadcastScalarToVector256(start + first).AsInt16();
        var t1 = Avx2.BroadcastScalarToVector256(start + second).AsInt16();
        var t2 = Avx2.BroadcastScalarToVector256(start + 4 + first).AsInt16();
        var t3 = Avx2.BroadcastScalarToVector256(start + 4 + second).AsInt16();
        StepQ6K(h, l, q, ref t0, ref t1, ref t2, ref t3);
        StepQ6K(h + 32, l + 32, q + 4, ref t0, ref t1, ref t2, ref t3);
        StepQ6K(h + 64, l + 64, q + 8, ref t0, ref t1, ref t2, ref t3);
        StepQ6K(h + 96, l + 96, q + 12, ref t0, ref t1, ref t2, ref t3);
        return Avx2.Add(
            Avx2.Add(Avx2.MultiplyAddAdjacent(t0, SignedScale(sc0, first)), Avx2.MultiplyAddAdjacent(t1, SignedScale(sc0, second))),
            Avx2.Add(Avx2.MultiplyAddAdjacent(t2, SignedScale(sc1, first)), Avx2.MultiplyAddAdjacent(t3, SignedScale(sc1, second))));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PrecomputeQ6KStarts(BlockQ8_K* y, int n, int* starts)
    {
        for (; n > 0; n--, y++, starts += 16)
        {
            for (var i = 0; i < 8; i++)
            {
                var pairs = Avx2.MultiplyAddAdjacent(Vector256<byte>.One, Avx.LoadVector256(y->Qs + i * 32)).AsInt32();
                var sums = Avx2.Add(pairs.AsInt16(), Avx2.Shuffle(pairs, 0x4E).AsInt16());
                sums = Avx2.Add(sums, Avx2.Shuffle(sums.AsInt32(), 0xB1).AsInt16());
                sums = Avx2.Subtract(Vector256<short>.Zero, Avx2.ShiftLeftLogical(sums, 5));
                starts[2 * i] = sums.AsInt32().GetElement(0);
                starts[2 * i + 1] = sums.AsInt32().GetElement(4);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    private static void PanelQ6KPrepared(byte* w, byte* last, BlockQ8_K* y, int n, int* start, float* dst)
    {
        var scales = (ushort*)w;
        w = Vectors(w, ScaleBytes(n, 1), last);
        var acc = Vector256<float>.Zero;
        for (; n > 0; n--, w += 1664, y++, scales += Rows, start += 16)
        {
            var sum = Vector256<int>.Zero;
            for (var g = 0; g < 2; g++)
            {
                var h = w + 128 + g * 256;
                var l = w + 640 + g * 512;
                PrefetchBlock(h, last, 256);
                PrefetchBlock(l, last, 256);
                PrefetchBlock(l + 256, last, 256);
                var sc0 = Avx.LoadVector256(w + g * 64);
                var sc1 = Avx.LoadVector256(w + g * 64 + 32);
                sum = Avx2.Add(sum, HalfQ6K(h, l, y->Qs + g * 128, start + g * 8, sc0, sc1, 0, 2));
                sum = Avx2.Add(sum, HalfQ6K(h + 128, l + 128, y->Qs + g * 128 + 16, start + g * 8, sc0, sc1, 1, 3));
            }
            acc = Fma.MultiplyAdd(Avx.Multiply(Halves(scales), Avx.BroadcastScalarToVector256(&y->D)), Avx.ConvertToVector256Single(sum), acc);
        }
        Avx.Store(dst, acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    private static void PanelQ6K(byte* w, byte* last, BlockQ8_K* y, int n, float* dst)
    {
        var scales = (ushort*)w;
        w = Vectors(w, ScaleBytes(n, 1), last);
        var start = stackalloc int[16];
        var acc = Vector256<float>.Zero;
        for (; n > 0; n--, w += 1664, y++, scales += Rows)
        {
            // For each group of 16 activations: -32 * (the sum of columns 0, 1 of each 4) and -32 * (the sum of columns 2, 3 of each 4).
            for (var i = 0; i < 8; i++)
            {
                var pairs = Avx2.MultiplyAddAdjacent(Vector256<byte>.One, Avx.LoadVector256(y->Qs + i * 32)).AsInt32();
                var sums = Avx2.Add(pairs.AsInt16(), Avx2.Shuffle(pairs, 0x4E).AsInt16());
                sums = Avx2.Add(sums, Avx2.Shuffle(sums.AsInt32(), 0xB1).AsInt16());
                sums = Avx2.Subtract(Vector256<short>.Zero, Avx2.ShiftLeftLogical(sums, 5));
                start[2 * i] = sums.AsInt32().GetElement(0);
                start[2 * i + 1] = sums.AsInt32().GetElement(4);
            }

            var sum = Vector256<int>.Zero;
            for (var g = 0; g < 2; g++)
            {
                var h = w + 128 + g * 256;
                var l = w + 640 + g * 512;
                PrefetchBlock(h, last, 256);
                PrefetchBlock(l, last, 256);
                PrefetchBlock(l + 256, last, 256);
                var sc0 = Avx.LoadVector256(w + g * 64);
                var sc1 = Avx.LoadVector256(w + g * 64 + 32);
                sum = Avx2.Add(sum, HalfQ6K(h, l, y->Qs + g * 128, start + g * 8, sc0, sc1, 0, 2));
                sum = Avx2.Add(sum, HalfQ6K(h + 128, l + 128, y->Qs + g * 128 + 16, start + g * 8, sc0, sc1, 1, 3));
            }
            acc = Fma.MultiplyAdd(Avx.Multiply(Halves(scales), Avx.BroadcastScalarToVector256(&y->D)), Avx.ConvertToVector256Single(sum), acc);
        }
        Avx.Store(dst, acc);
    }

    // Q2_K and Q3_K. Byte (c % 4) of dword (c % 32 / 4) has the low bits of column c, for four columns with a distance of 32. 16 columns have one scale.

    /// <summary>The four vectors with the 6-bit scales of a Q3_K super-block as signed bytes: scales 0-3, 4-7, 8-11 and 12-15 of each row.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ScalesQ3K(byte* w, out Vector256<byte> s0, out Vector256<byte> s1, out Vector256<byte> s2, out Vector256<byte> s3)
    {
        var low = Vector256.Create((byte)0x0F);
        var offset = Vector256.Create((byte)32);
        var u0 = Avx.LoadVector256(w);
        var u1 = Avx.LoadVector256(w + 32);
        var high = Avx.LoadVector256(w + 64);
        s0 = Avx2.Subtract(Avx2.Or(Avx2.And(u0, low), Left(high, 4, 0x30)), offset);
        s1 = Avx2.Subtract(Avx2.Or(Avx2.And(u1, low), Left(high, 2, 0x30)), offset);
        s2 = Avx2.Subtract(Avx2.Or(High(u0), Avx2.And(high, Vector256.Create((byte)0x30))), offset);
        s3 = Avx2.Subtract(Avx2.Or(High(u1), Right(high, 2, 0x30)), offset);
    }

    /// <summary>For each row: the sum of the products of 4 signed bytes with 4 sums of 16 activations.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> TimesSums(Vector256<byte> values, short* sums)
    {
        // Bytes 0, 1 and bytes 2, 3 of each lane in the high halves of two int16 values.
        var first = Vector256.Create(0x01800080u, 0x05800480u, 0x09800880u, 0x0D800C80u, 0x01800080u, 0x05800480u, 0x09800880u, 0x0D800C80u).AsByte();
        var second = first + Vector256.Create(0x02000200u).AsByte();
        return Avx2.Add(
            Avx2.MultiplyAddAdjacent(Avx2.ShiftRightArithmetic(Avx2.Shuffle(values, first).AsInt16(), 8), Avx2.BroadcastScalarToVector256((int*)sums).AsInt16()),
            Avx2.MultiplyAddAdjacent(Avx2.ShiftRightArithmetic(Avx2.Shuffle(values, second).AsInt16(), 8), Avx2.BroadcastScalarToVector256((int*)sums + 1).AsInt16()));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StepLowBits<T>(byte* v, byte* high, [ConstantExpected] byte shift, sbyte* q, ref Vector256<short> t0, ref Vector256<short> t1, ref Vector256<short> t2, ref Vector256<short> t3)
        where T : struct, IOffset
    {
        var x = Avx.LoadVector256(v);
        var u0 = Avx2.And(x, Vector256.Create((byte)3));
        var u1 = Right(x, 2, 3);
        var u2 = Right(x, 4, 3);
        var u3 = Right(x, 6, 3);
        if (!T.HasMinimum)
        {
            // Q3_K has a third bit.
            var bits = Avx.LoadVector256(high);
            if (shift != 0) bits = Avx2.ShiftRightLogical(bits.AsUInt16(), shift).AsByte();
            u0 = Avx2.Or(u0, Left(bits, 2, 4));
            u1 = Avx2.Or(u1, Left(bits, 1, 4));
            u2 = Avx2.Or(u2, Avx2.And(bits, Vector256.Create((byte)4)));
            u3 = Avx2.Or(u3, Right(bits, 1, 4));
        }
        t0 = Avx2.Add(t0, Avx2.MultiplyAddAdjacent(u0, Four(q)));
        t1 = Avx2.Add(t1, Avx2.MultiplyAddAdjacent(u1, Four(q + 32)));
        t2 = Avx2.Add(t2, Avx2.MultiplyAddAdjacent(u2, Four(q + 64)));
        t3 = Avx2.Add(t3, Avx2.MultiplyAddAdjacent(u3, Four(q + 96)));
    }

    /// <summary>4 scale groups of 16 columns with a distance of 32 columns. 4 products of 2 * 7 * 127 fit in int16.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> HalfLowBits<T>(byte* v, byte* high, [ConstantExpected] byte shift, sbyte* q, Vector256<byte> scales0, Vector256<byte> scales1,
        [ConstantExpected] uint first, [ConstantExpected] uint second)
        where T : struct, IOffset
    {
        var t0 = Vector256<short>.Zero;
        var t1 = Vector256<short>.Zero;
        var t2 = Vector256<short>.Zero;
        var t3 = Vector256<short>.Zero;
        StepLowBits<T>(v, high, shift, q, ref t0, ref t1, ref t2, ref t3);
        StepLowBits<T>(v + 32, high + 32, shift, q + 4, ref t0, ref t1, ref t2, ref t3);
        StepLowBits<T>(v + 64, high + 64, shift, q + 8, ref t0, ref t1, ref t2, ref t3);
        StepLowBits<T>(v + 96, high + 96, shift, q + 12, ref t0, ref t1, ref t2, ref t3);
        return Avx2.Add(
            Avx2.Add(Avx2.MultiplyAddAdjacent(t0, SignedScale(scales0, first)), Avx2.MultiplyAddAdjacent(t1, SignedScale(scales0, second))),
            Avx2.Add(Avx2.MultiplyAddAdjacent(t2, SignedScale(scales1, first)), Avx2.MultiplyAddAdjacent(t3, SignedScale(scales1, second))));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelLowBits<T>(byte* w, byte* last, BlockQ8_K* y, int n, float* dst) where T : struct, IOffset
    {
        var scales = (ushort*)w;
        w = Vectors(w, ScaleBytes(n, T.HasMinimum ? 2 : 1), last);
        var acc = Vector256<float>.Zero;
        for (; n > 0; n--, y++)
        {
            PrefetchBlock(w, last, 256);
            PrefetchBlock(w + 256, last, 256);
            if (T.HasMinimum)
            {
                PrefetchBlock(w + 512, last, 128);
            }
            else
            {
                PrefetchBlock(w + 512, last, 256);
                PrefetchBlock(w + 768, last, 128);
            }

            Vector256<byte> s0, s1, s2, s3;
            Vector256<int> offsets;
            byte* v;
            var high = w + 96;
            if (T.HasMinimum)
            {
                var u0 = Avx.LoadVector256(w);
                var u1 = Avx.LoadVector256(w + 32);
                var u2 = Avx.LoadVector256(w + 64);
                var u3 = Avx.LoadVector256(w + 96);
                offsets = Avx2.Add(
                    Avx2.Add(TimesSums(High(u0), y->Bsums), TimesSums(High(u1), y->Bsums + 4)),
                    Avx2.Add(TimesSums(High(u2), y->Bsums + 8), TimesSums(High(u3), y->Bsums + 12)));
                var low = Vector256.Create((byte)0x0F);
                s0 = Avx2.And(u0, low);
                s1 = Avx2.And(u1, low);
                s2 = Avx2.And(u2, low);
                s3 = Avx2.And(u3, low);
                v = w + 128;
            }
            else
            {
                // The values have an offset of 4.
                ScalesQ3K(w, out s0, out s1, out s2, out s3);
                offsets = Avx2.ShiftLeftLogical(Avx2.Add(
                    Avx2.Add(TimesSums(s0, y->Bsums), TimesSums(s1, y->Bsums + 4)),
                    Avx2.Add(TimesSums(s2, y->Bsums + 8), TimesSums(s3, y->Bsums + 12))), 2);
                v = w + 96 + 256;
            }

            var q = y->Qs;
            var sum = HalfLowBits<T>(v, high, 0, q, s0, s1, 0, 2);
            sum = Avx2.Add(sum, HalfLowBits<T>(v + 128, high + 128, 0, q + 16, s0, s1, 1, 3));
            sum = Avx2.Add(sum, HalfLowBits<T>(v + 256, high, 4, q + 128, s2, s3, 0, 2));
            sum = Avx2.Add(sum, HalfLowBits<T>(v + 384, high + 128, 4, q + 144, s2, s3, 1, 3));
            if (T.HasMinimum)
            {
                acc = Accumulate(acc, scales, y->D, sum, offsets);
                scales += 2 * Rows;
                w += 640;
            }
            else
            {
                acc = Fma.MultiplyAdd(Avx.Multiply(Halves(scales), Avx.BroadcastScalarToVector256(&y->D)), Avx.ConvertToVector256Single(Avx2.Subtract(sum, offsets)), acc);
                scales += Rows;
                w += 864;
            }
        }
        Avx.Store(dst, acc);
    }

    // =========================================================================
    // 4-bit codes of a table (see Codebook)
    // =========================================================================

    private interface ICodes
    {
        /// <summary>The values are at most 31, so that an int16 can hold the sum of 4 products with pairs of activations. Of larger values, it can hold only one.</summary>
        static virtual bool IsNarrow => false;
        /// <summary>The second 16 of each 32 columns have their own integer scale.</summary>
        static virtual bool HasTwoScales => false;
    }
    private readonly struct NarrowValues : ICodes { public static bool IsNarrow => true; }
    private readonly struct WideValues : ICodes;
    private readonly struct TwoScales : ICodes { public static bool HasTwoScales => true; }

    /// <summary>The products of 4 columns of 8 rows with their activations, as int16 pairs. A shuffle uses the low 4 bits of <paramref name="codes"/>, which must be less than 16.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> CodeDot(Vector256<byte> codes, Vector256<sbyte> table, sbyte* q)
    {
        var v = Avx2.Shuffle(table, codes.AsSByte());
        return Avx2.MultiplyAddAdjacent(Avx2.Abs(v), Avx2.Sign(Four(q), v));
    }

    /// <summary>The products of 32 columns, times the integer scales of their halves.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> CodeDot32<T>(byte* w, sbyte* q, Vector256<sbyte> table, Vector256<short> scale, Vector256<short> second) where T : struct, ICodes
    {
        var low = Vector256.Create((byte)0x0F);
        var x0 = Avx.LoadVector256(w);
        var x1 = Avx.LoadVector256(w + 32);
        var x2 = Avx.LoadVector256(w + 64);
        var x3 = Avx.LoadVector256(w + 96);
        var a0 = CodeDot(Avx2.And(x0, low), table, q);
        var a1 = CodeDot(Avx2.And(x1, low), table, q + 4);
        var a2 = CodeDot(Avx2.And(x2, low), table, q + 8);
        var a3 = CodeDot(Avx2.And(x3, low), table, q + 12);
        var b0 = CodeDot(High(x0), table, q + 16);
        var b1 = CodeDot(High(x1), table, q + 20);
        var b2 = CodeDot(High(x2), table, q + 24);
        var b3 = CodeDot(High(x3), table, q + 28);
        if (T.IsNarrow)
        {
            var a = Avx2.Add(Avx2.Add(a0, a1), Avx2.Add(a2, a3));
            var b = Avx2.Add(Avx2.Add(b0, b1), Avx2.Add(b2, b3));
            return Avx2.Add(Avx2.MultiplyAddAdjacent(a, scale), Avx2.MultiplyAddAdjacent(b, second));
        }
        var sum = Avx2.Add(Avx2.MultiplyAddAdjacent(a0, scale), Avx2.MultiplyAddAdjacent(a1, scale));
        sum = Avx2.Add(sum, Avx2.Add(Avx2.MultiplyAddAdjacent(a2, scale), Avx2.MultiplyAddAdjacent(a3, scale)));
        sum = Avx2.Add(sum, Avx2.Add(Avx2.MultiplyAddAdjacent(b0, second), Avx2.MultiplyAddAdjacent(b1, second)));
        return Avx2.Add(sum, Avx2.Add(Avx2.MultiplyAddAdjacent(b2, second), Avx2.MultiplyAddAdjacent(b3, second)));
    }

    /// <summary>Group <paramref name="index"/> of 32 columns in a half block.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> CodeGroup<T>(byte* w, sbyte* q, Vector256<sbyte> table, Vector256<byte> scales, Vector256<byte> second, [ConstantExpected] uint index) where T : struct, ICodes
    {
        var scale = SignedScale(scales, index);
        return CodeDot32<T>(w + 128 * index, q + 32 * index, table, scale, T.HasTwoScales ? SignedScale(second, index) : scale);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelIQ4NL(byte* w, byte* last, BlockQ8_1* y, int n, float* dst)
    {
        var scales = (ushort*)w;
        w = Vectors(w, ScaleBytes(n, 1), last);
        var table = Codebook.Table(GgmlType.IQ4_NL);
        var acc = Vector256<float>.Zero;
        for (; n > 0; n--, w += 128, y++, scales += Rows)
        {
            PrefetchBlock(w, last, 128);
            var sum = CodeDot32<WideValues>(w, y->Qs, table, Vector256<short>.One, Vector256<short>.One);
            acc = Fma.MultiplyAdd(Avx.Multiply(Halves(scales), Avx.BroadcastScalarToVector256(&y->D)), Avx.ConvertToVector256Single(sum), acc);
        }
        Avx.Store(dst, acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelCodes<T>(GgmlType type, byte* w, byte* last, BlockQ8_K* y, int n, float* dst) where T : struct, ICodes
    {
        var scales = (ushort*)w;
        w = Vectors(w, ScaleBytes(n, 1), last);
        var table = Codebook.Table(type);
        var unit = Codebook.Unit(type);
        var acc = Vector256<float>.Zero;
        for (; n > 0; n--, y++, scales += Rows)
        {
            var integerScales = w;
            var q = y->Qs;
            var sum = Vector256<int>.Zero;
            w += T.HasTwoScales ? 128 : 64;
            for (var half = 0; half < 2; half++, w += 512, q += 128)
            {
                PrefetchBlock(w, last, 256);
                PrefetchBlock(w + 256, last, 256);
                var first = Avx.LoadVector256(integerScales + half * 32);
                var second = T.HasTwoScales ? Avx.LoadVector256(integerScales + half * 32 + 64) : first;
                sum = Avx2.Add(sum, CodeGroup<T>(w, q, table, first, second, 0));
                sum = Avx2.Add(sum, CodeGroup<T>(w, q, table, first, second, 1));
                sum = Avx2.Add(sum, CodeGroup<T>(w, q, table, first, second, 2));
                sum = Avx2.Add(sum, CodeGroup<T>(w, q, table, first, second, 3));
            }
            acc = Fma.MultiplyAdd(Avx.Multiply(Halves(scales), Vector256.Create(y->D * unit)), Avx.ConvertToVector256Single(sum), acc);
        }
        Avx.Store(dst, acc);
    }

    /// <summary>Names the methods that the first prompt needs for weights of this format.</summary>
    internal static void AddFirstMethods(KernelPreparation list, GgmlType type)
    {
        var self = typeof(InterleavedMatVec);
        switch (type)
        {
            case GgmlType.Q2_K: list.Add(self, nameof(PanelLowBits), [typeof(WithMinimum)]); break;
            case GgmlType.Q3_K: list.Add(self, nameof(PanelLowBits), [typeof(Symmetric)]); break;
            case GgmlType.Q4_K: list.Add(self, nameof(PanelQ4K)); break;
            case GgmlType.Q5_K: list.Add(self, nameof(PanelQ5K)); break;
            case GgmlType.Q6_K: list.Add(self, nameof(PanelQ6K)); break;
            case GgmlType.Q4_0: list.Add(self, nameof(PanelQ4), [typeof(Symmetric)]); break;
            case GgmlType.Q4_1: list.Add(self, nameof(PanelQ4), [typeof(WithMinimum)]); break;
            case GgmlType.Q5_0: list.Add(self, nameof(PanelQ5), [typeof(Symmetric)]); break;
            case GgmlType.Q5_1: list.Add(self, nameof(PanelQ5), [typeof(WithMinimum)]); break;
            case GgmlType.Q8_0: list.Add(self, nameof(PanelQ80)); break;
            case GgmlType.IQ4_NL: list.Add(self, nameof(PanelIQ4NL)); break;
            case GgmlType.IQ4_XS:
            case GgmlType.IQ2_XXS: list.Add(self, nameof(PanelCodes), [typeof(WideValues)]); break;
            case GgmlType.IQ2_S:
            case GgmlType.IQ2_XS: list.Add(self, nameof(PanelCodes), [typeof(TwoScales)]); break;
            case GgmlType.IQ3_S:
            case GgmlType.IQ3_XXS: list.Add(self, nameof(PanelCodes), [typeof(NarrowValues)]); break;
            default: return;
        }
        list.Add(self, nameof(MatVecRows), nameof(Panel));
    }
}
