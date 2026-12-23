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
            GgmlType.Q4_0 or GgmlType.Q5_0 or GgmlType.Q8_0 => k % 32 == 0,
            GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K => k % 256 == 0,
            _ => false
        };

    /// <summary>Columns of a block, vector bytes of 8 blocks, and half-precision values of a block.</summary>
    internal static (int Columns, int VectorBytes, int Scales) Shape(GgmlType type) => type switch
    {
        GgmlType.Q4_0 => (32, 128, 1),
        GgmlType.Q5_0 => (32, 160, 1),
        GgmlType.Q8_0 => (32, 256, 1),
        GgmlType.Q4_K => (256, 1120, 2),
        GgmlType.Q5_K => (256, 1376, 2),
        GgmlType.Q6_K => (256, 1664, 1),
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
        panel += ScaleBytes(n, scaleCount);
        for (var i = 0; i < n; i++, panel += vectorBytes)
        {
            switch (type)
            {
                case GgmlType.Q4_0:
                    Scale(src, rowBytes, 0, ref scales);
                    Dwords(src + 2, rowBytes, 4, panel);
                    src += sizeof(BlockQ4_0);
                    break;
                case GgmlType.Q5_0:
                    Scale(src, rowBytes, 0, ref scales);
                    for (var r = 0; r < Rows; r++)
                        ((uint*)panel)[r] = SpreadHighBits(Unsafe.ReadUnaligned<uint>(src + r * rowBytes + 2));
                    Dwords(src + 6, rowBytes, 4, panel + 32);
                    src += sizeof(BlockQ5_0);
                    break;
                case GgmlType.Q8_0:
                    Scale(src, rowBytes, 0, ref scales);
                    Dwords(src + 2, rowBytes, 8, panel);
                    src += sizeof(BlockQ8_0);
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

    /// <summary>Q5_0 bit c is the high bit of column c. In a panel, byte b has the columns b + 4 s (bit 2 s) and b + 4 s + 16 (bit 2 s + 1).</summary>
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
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatVecRows(GgmlType tagged, byte* w, long rowBytes, BlockQ8_1* q81, BlockQ8_K* q8k, float* output, float* bias, int k, int r0, int r1, int prefetchEnd = 0)
    {
        float* part = stackalloc float[Rows];
        var last = LastLine(w, rowBytes, Math.Max(r1, prefetchEnd));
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

    /// <summary>The last cache line of the panels before row <paramref name="end"/>.</summary>
    internal static byte* LastLine(byte* w, long rowBytes, int end) => w + (end + Rows - 1) / Rows * (Rows * rowBytes) - 64;

    /// <summary>dst[0..8] = the dot products of the 8 rows of one panel. Prefetches stop at <paramref name="last"/>.</summary>
    internal static void Panel(GgmlType tagged, byte* w, byte* last, BlockQ8_1* q81, BlockQ8_K* q8k, int k, float* dst)
    {
        switch ((GgmlType)((int)tagged & ~Tag))
        {
            case GgmlType.Q4_0: PanelQ40(w, last, q81, k / 32, dst); break;
            case GgmlType.Q5_0: PanelQ50(w, last, q81, k / 32, dst); break;
            case GgmlType.Q8_0: PanelQ80(w, last, q81, k / 32, dst); break;
            case GgmlType.Q4_K: PanelQ4K(w, last, q8k, k / 256, dst); break;
            case GgmlType.Q5_K: PanelQ5K(w, last, q8k, k / 256, dst); break;
            case GgmlType.Q6_K: PanelQ6K(w, last, q8k, k / 256, dst); break;
            default: throw new NotSupportedException(tagged.ToString());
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

    // =========================================================================
    // 32-column blocks
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelQ40(byte* w, byte* last, BlockQ8_1* y, int n, float* dst)
    {
        var scales = (ushort*)w;
        w = Vectors(w, ScaleBytes(n, 1), last);
        var low = Vector256.Create((byte)0x0F);
        var acc = Vector256<float>.Zero;
        for (; n > 0; n--, w += 128, y++, scales += Rows)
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
            var sum = Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.Add(a, b), Vector256<short>.One));
            var value = Fma.MultiplySubtract(sum, Avx.BroadcastScalarToVector256(&y->D), Vector256.Create(8f * y->S));
            acc = Fma.MultiplyAdd(Halves(scales), value, acc);
        }
        Avx.Store(dst, acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelQ50(byte* w, byte* last, BlockQ8_1* y, int n, float* dst)
    {
        var scales = (ushort*)w;
        w = Vectors(w, ScaleBytes(n, 1), last);
        var low = Vector256.Create((byte)0x0F);
        var acc = Vector256<float>.Zero;
        for (; n > 0; n--, w += 160, y++, scales += Rows)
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
            var sum = Avx.ConvertToVector256Single(Avx2.Add(Avx2.MultiplyAddAdjacent(a, Vector256<short>.One), Avx2.MultiplyAddAdjacent(b, Vector256<short>.One)));
            var value = Fma.MultiplySubtract(sum, Avx.BroadcastScalarToVector256(&y->D), Vector256.Create(16f * y->S));
            acc = Fma.MultiplyAdd(Halves(scales), value, acc);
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
    private static Vector256<short> SignedScale(byte* scales, [ConstantExpected] uint index)
    {
        var pick = Vector256.Create(
            0x00800080u + index * 0x01000100u, 0x04800480u + index * 0x01000100u, 0x08800880u + index * 0x01000100u, 0x0C800C80u + index * 0x01000100u,
            0x00800080u + index * 0x01000100u, 0x04800480u + index * 0x01000100u, 0x08800880u + index * 0x01000100u, 0x0C800C80u + index * 0x01000100u).AsByte();
        return Avx2.ShiftRightArithmetic(Avx2.Shuffle(Avx.LoadVector256(scales), pick).AsInt16(), 8);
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
    private static Vector256<int> HalfQ6K(byte* h, byte* l, sbyte* q, int* start, byte* scales, [ConstantExpected] uint odd)
    {
        var t0 = Avx2.BroadcastScalarToVector256(start + odd).AsInt16();
        var t1 = Avx2.BroadcastScalarToVector256(start + 2 + odd).AsInt16();
        var t2 = Avx2.BroadcastScalarToVector256(start + 4 + odd).AsInt16();
        var t3 = Avx2.BroadcastScalarToVector256(start + 6 + odd).AsInt16();
        StepQ6K(h, l, q, ref t0, ref t1, ref t2, ref t3);
        StepQ6K(h + 32, l + 32, q + 4, ref t0, ref t1, ref t2, ref t3);
        StepQ6K(h + 64, l + 64, q + 8, ref t0, ref t1, ref t2, ref t3);
        StepQ6K(h + 96, l + 96, q + 12, ref t0, ref t1, ref t2, ref t3);
        return Avx2.Add(
            Avx2.Add(Avx2.MultiplyAddAdjacent(t0, SignedScale(scales, odd)), Avx2.MultiplyAddAdjacent(t1, SignedScale(scales, odd + 2))),
            Avx2.Add(Avx2.MultiplyAddAdjacent(t2, SignedScale(scales + 32, odd)), Avx2.MultiplyAddAdjacent(t3, SignedScale(scales + 32, odd + 2))));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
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
                sum = Avx2.Add(sum, HalfQ6K(h, l, y->Qs + g * 128, start + g * 8, w + g * 64, 0));
                sum = Avx2.Add(sum, HalfQ6K(h + 128, l + 128, y->Qs + g * 128 + 16, start + g * 8, w + g * 64, 1));
            }
            acc = Fma.MultiplyAdd(Avx.Multiply(Halves(scales), Avx.BroadcastScalarToVector256(&y->D)), Avx.ConvertToVector256Single(sum), acc);
        }
        Avx.Store(dst, acc);
    }
}
