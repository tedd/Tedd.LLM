// Purpose: pack the panels of the packed GEMM from the 8-row interleaved weights of decode.
// Responsibilities: produce the same panel bytes as the packing of GGUF rows, for all quantized types. Q2_K, Q3_K, Q4_1 and Q5_1 always take this way.
// Design intent: the interleaved weights are already transposed and are 2 sequential streams per group, so packing only has to split nibbles and widen scales.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Kernels;

internal static unsafe partial class PackedGemm
{
    /// <summary>Pack columns [col, col + cols) of 16 rows, which are two successive panels of <see cref="InterleavedMatVec"/> at <paramref name="w"/>.</summary>
    internal static void PackInterleaved(GgmlType type, byte* w, long panelBytes, int k, int col, int cols, byte* dst)
    {
        var (columns, vectorBytes, scaleCount) = InterleavedMatVec.Shape(type);
        var blocks = cols / columns;
        var scales = (ushort*)w + (long)(col / columns) * scaleCount * InterleavedMatVec.Rows;
        w += InterleavedMatVec.ScaleBytes(k / columns, scaleCount) + (long)(col / columns) * vectorBytes;
        switch (type)
        {
            case GgmlType.Q2_K: PackInterleavedQ2K(scales, w, panelBytes, blocks, dst); break;
            case GgmlType.Q3_K: PackInterleavedQ3K(scales, w, panelBytes, blocks, dst); break;
            case GgmlType.Q4_K: PackInterleavedQ4K(scales, w, panelBytes, blocks, dst); break;
            case GgmlType.Q5_K: PackInterleavedQ5K(scales, w, panelBytes, blocks, dst); break;
            case GgmlType.Q6_K: PackInterleavedQ6K(scales, w, panelBytes, blocks, dst); break;
            case GgmlType.Q4_0:
            case GgmlType.Q4_1: PackInterleavedQ4(scales, scaleCount == 2, w, panelBytes, blocks, dst); break;
            case GgmlType.Q5_0:
            case GgmlType.Q5_1: PackInterleavedQ5(scales, scaleCount == 2, w, panelBytes, blocks, dst); break;
            default: PackInterleavedQ80(scales, w, panelBytes, blocks, dst); break;
        }
    }

    /// <summary>The half-precision values of 8 + 8 rows as FP32.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void UnpackHalves(ushort* scales, long panelBytes, float* dst)
    {
        Avx.Store(dst, InterleavedMatVec.Halves(scales));
        Avx.Store(dst + 8, InterleavedMatVec.Halves((ushort*)((byte*)scales + panelBytes)));
    }

    /// <summary>The first part of a block with 32 columns: the scales, and the values of the middle code if the type has minimums. Returns the position of the weights.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte* UnpackBlockScales(ref ushort* scales, bool hasMinimum, float middle, long panelBytes, byte* dst)
    {
        UnpackHalves(scales, panelBytes, (float*)dst);
        scales += InterleavedMatVec.Rows;
        if (!hasMinimum) return dst + BWeights;
        var minimums = (float*)dst + Rows;
        UnpackHalves(scales, panelBytes, minimums);
        scales += InterleavedMatVec.Rows;
        for (var v = 0; v < Rows; v += 8)
            Avx.Store(minimums + v, Fma.MultiplyAdd(Avx.LoadVector256((float*)dst + v), Vector256.Create(middle), Avx.LoadVector256(minimums + v)));
        return dst + B1Weights;
    }

    /// <summary>Store the 2-bit values of v, each times 2^shift, for 4 groups of 4 columns with a distance of 32 columns, with the bits 0-3 of h as their third bit.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreLowBits(byte* o, Vector256<byte> v, Vector256<byte> h, bool isQ3K)
    {
        var x = v.AsUInt16();
        if (!isQ3K)
        {
            var mask = Vector256.Create((byte)3);
            Avx.Store(o, Avx2.And(v, mask));
            Avx.Store(o + 512, Avx2.And(Avx2.ShiftRightLogical(x, 2).AsByte(), mask));
            Avx.Store(o + 1024, Avx2.And(Avx2.ShiftRightLogical(x, 4).AsByte(), mask));
            Avx.Store(o + 1536, Avx2.And(Avx2.ShiftRightLogical(x, 6).AsByte(), mask));
            return;
        }
        var low = Vector256.Create((byte)0x18);
        var high = Vector256.Create((byte)0x20);
        var bits = h.AsUInt16();
        Avx.Store(o, Avx2.Or(Avx2.And(Avx2.ShiftLeftLogical(x, 3).AsByte(), low), Avx2.And(Avx2.ShiftLeftLogical(bits, 5).AsByte(), high)));
        Avx.Store(o + 512, Avx2.Or(Avx2.And(Avx2.ShiftLeftLogical(x, 1).AsByte(), low), Avx2.And(Avx2.ShiftLeftLogical(bits, 4).AsByte(), high)));
        Avx.Store(o + 1024, Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(x, 1).AsByte(), low), Avx2.And(Avx2.ShiftLeftLogical(bits, 3).AsByte(), high)));
        Avx.Store(o + 1536, Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(x, 3).AsByte(), low), Avx2.And(Avx2.ShiftLeftLogical(bits, 2).AsByte(), high)));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackInterleavedQ2K(ushort* scales, byte* w, long panelBytes, int blocks, byte* dst)
    {
        var mask = Vector256.Create((byte)0x0F);
        for (; blocks > 0; blocks--, scales += 2 * InterleavedMatVec.Rows, w += 640, dst += K2PanelBytes)
        {
            UnpackHalves(scales, panelBytes, (float*)dst);
            UnpackHalves(scales + InterleavedMatVec.Rows, panelBytes, (float*)dst + 16);
            for (var half = 0; half < 2; half++)
            {
                var p = w + half * panelBytes;
                for (var s = 0; s < 4; s++)
                {
                    var v = Avx.LoadVector256(p + s * 32);
                    PackQ6KScales(Avx2.And(v, mask), dst + K2Scales + half * 32 + s * 256);
                    var minimums = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), mask);
                    for (var i = 0; i < 2; i++)
                    {
                        // Bytes 2i and 2i + 1 of each row as an int16 pair.
                        var pick = Avx2.Or(Vector256.Create(0x80008000u).AsByte(), Avx2.Add(RowDwords, Vector256.Create((uint)(2 * i | (2 * i + 1) << 16)).AsByte()));
                        Avx.Store(dst + K2Mins + half * 32 + (2 * s + i) * 64, Avx2.Shuffle(minimums, pick));
                    }
                }
                p += 128;
                for (var g = 0; g < 2; g++, p += 256)
                    for (var s = 0; s < 8; s++)
                        StoreLowBits(dst + K2Weights + half * 32 + (g * 32 + s) * 64, Avx.LoadVector256(p + s * 32), default, isQ3K: false);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackInterleavedQ3K(ushort* scales, byte* w, long panelBytes, int blocks, byte* dst)
    {
        for (; blocks > 0; blocks--, scales += InterleavedMatVec.Rows, w += 864, dst += K6PanelBytes)
        {
            // The weights of the panel are 8 times as large.
            UnpackHalves(scales, panelBytes, (float*)dst);
            for (var v = 0; v < Rows; v += 8)
                Avx.Store((float*)dst + v, Avx.Multiply(Avx.LoadVector256((float*)dst + v), Vector256.Create(0.125f)));
            for (var half = 0; half < 2; half++)
            {
                var p = w + half * panelBytes;
                InterleavedMatVec.ScalesQ3K(p, out var s0, out var s1, out var s2, out var s3);
                var o = dst + K6Scales + half * 32;
                PackQ6KScales(s0, o);
                PackQ6KScales(s1, o + 256);
                PackQ6KScales(s2, o + 512);
                PackQ6KScales(s3, o + 768);
                for (var s = 0; s < 8; s++)
                {
                    var high = Avx.LoadVector256(p + 96 + s * 32);
                    var v = p + 96 + 256 + s * 32;
                    o = dst + K6Weights + half * 32 + s * 64;
                    StoreLowBits(o, Avx.LoadVector256(v), high, isQ3K: true);
                    StoreLowBits(o + 2048, Avx.LoadVector256(v + 256), Avx2.ShiftRightLogical(high.AsUInt16(), 4).AsByte(), isQ3K: true);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackInterleavedQ4K(ushort* scales, byte* w, long panelBytes, int blocks, byte* dst)
    {
        var mask = Vector256.Create((byte)0x0F);
        for (; blocks > 0; blocks--, scales += 2 * InterleavedMatVec.Rows, w += 1120, dst += KPanelBytes)
        {
            UnpackHalves(scales, panelBytes, (float*)dst);
            UnpackHalves(scales + InterleavedMatVec.Rows, panelBytes, (float*)dst + 16);
            for (var half = 0; half < 2; half++)
            {
                var p = w + half * panelBytes;
                PackKScales(Avx.LoadVector256(p), Avx.LoadVector256(p + 32), Avx.LoadVector256(p + 64), dst + half * 32);
                p += 96;
                var o = dst + KWeights + half * 32;
                for (var c = 0; c < 4; c++, p += 256, o += 1024)
                    for (var s = 0; s < 8; s++)
                        StoreNibbles(o + s * 64, 512, Avx.LoadVector256(p + s * 32), mask);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackInterleavedQ5K(ushort* scales, byte* w, long panelBytes, int blocks, byte* dst)
    {
        for (; blocks > 0; blocks--, scales += 2 * InterleavedMatVec.Rows, w += 1376, dst += KPanelBytes)
        {
            UnpackHalves(scales, panelBytes, (float*)dst);
            UnpackHalves(scales + InterleavedMatVec.Rows, panelBytes, (float*)dst + 16);
            for (var half = 0; half < 2; half++)
            {
                var p = w + half * panelBytes;
                PackKScales(Avx.LoadVector256(p), Avx.LoadVector256(p + 32), Avx.LoadVector256(p + 64), dst + half * 32);
                p += 96;
                for (var s = 0; s < 8; s++, p += 32)
                {
                    var h = Avx.LoadVector256(p);
                    var v = p + 256;
                    var o = dst + KWeights + half * 32 + s * 64;
                    for (var c = 0; c < 4; c++, v += 256, o += 1024)
                    {
                        StoreNibblesBit4(o, 512, Avx.LoadVector256(v), h);
                        h = Avx2.ShiftRightLogical(h.AsUInt16(), 2).AsByte();
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackInterleavedQ6K(ushort* scales, byte* w, long panelBytes, int blocks, byte* dst)
    {
        for (; blocks > 0; blocks--, scales += InterleavedMatVec.Rows, w += 1664, dst += K6PanelBytes)
        {
            UnpackHalves(scales, panelBytes, (float*)dst);
            for (var half = 0; half < 2; half++)
            {
                var p = w + half * panelBytes;
                for (var s = 0; s < 4; s++)
                    PackQ6KScales(Avx.LoadVector256(p + s * 32), dst + K6Scales + half * 32 + s * 256);
                for (var n = 0; n < 2; n++)
                {
                    var high = p + 128 + n * 256;
                    var low = p + 640 + n * 512;
                    var o = dst + K6Weights + n * 2048 + half * 32;
                    for (var s = 0; s < 8; s++, high += 32, low += 32, o += 64)
                    {
                        var h = Avx.LoadVector256(high);
                        StoreQ6K(o, Avx.LoadVector256(low), Avx2.ShiftLeftLogical(h.AsUInt16(), 4).AsByte(), h);
                        StoreQ6K(o + 512, Avx.LoadVector256(low + 256), Avx2.ShiftLeftLogical(h.AsUInt16(), 2).AsByte(), Avx2.ShiftRightLogical(h.AsUInt16(), 2).AsByte());
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackInterleavedQ4(ushort* scales, bool hasMinimum, byte* w, long panelBytes, int blocks, byte* dst)
    {
        var mask = Vector256.Create((byte)0x0F);
        for (; blocks > 0; blocks--, w += 128)
        {
            dst = UnpackBlockScales(ref scales, hasMinimum, 8f, panelBytes, dst);
            for (var s = 0; s < 4; s++)
            {
                StoreNibbles(dst + s * 64, 256, Avx.LoadVector256(w + s * 32), mask);
                StoreNibbles(dst + s * 64 + 32, 256, Avx.LoadVector256(w + s * 32 + panelBytes), mask);
            }
            dst += 512;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackInterleavedQ5(ushort* scales, bool hasMinimum, byte* w, long panelBytes, int blocks, byte* dst)
    {
        for (; blocks > 0; blocks--, w += 160)
        {
            dst = UnpackBlockScales(ref scales, hasMinimum, 16f, panelBytes, dst);
            var h0 = Avx.LoadVector256(w);
            var h1 = Avx.LoadVector256(w + panelBytes);
            for (var s = 0; s < 4; s++)
            {
                StoreNibblesBit4(dst + s * 64, 256, Avx.LoadVector256(w + 32 + s * 32), h0);
                StoreNibblesBit4(dst + s * 64 + 32, 256, Avx.LoadVector256(w + 32 + s * 32 + panelBytes), h1);
                h0 = Avx2.ShiftRightLogical(h0.AsUInt16(), 2).AsByte();
                h1 = Avx2.ShiftRightLogical(h1.AsUInt16(), 2).AsByte();
            }
            dst += 512;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackInterleavedQ80(ushort* scales, byte* w, long panelBytes, int blocks, byte* dst)
    {
        var mask = Vector256.Create((byte)0x0F);
        var sign = Vector256.Create((byte)0x80);
        for (; blocks > 0; blocks--, scales += InterleavedMatVec.Rows, w += 256, dst += B8PanelBytes)
        {
            UnpackHalves(scales, panelBytes, (float*)dst);
            for (var s = 0; s < 8; s++)
            {
                StoreNibbles(dst + BWeights + s * 64, 512, Avx2.Xor(Avx.LoadVector256(w + s * 32), sign), mask);
                StoreNibbles(dst + BWeights + s * 64 + 32, 512, Avx2.Xor(Avx.LoadVector256(w + s * 32 + panelBytes), sign), mask);
            }
        }
    }
}
