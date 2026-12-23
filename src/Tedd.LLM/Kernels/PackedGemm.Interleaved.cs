// Purpose: pack the panels of the packed GEMM from the 8-row interleaved weights of decode.
// Responsibilities: produce the same panel bytes as the packing of GGUF rows, for the 6 quantized types.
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
            case GgmlType.Q4_K: PackInterleavedQ4K(scales, w, panelBytes, blocks, dst); break;
            case GgmlType.Q5_K: PackInterleavedQ5K(scales, w, panelBytes, blocks, dst); break;
            case GgmlType.Q6_K: PackInterleavedQ6K(scales, w, panelBytes, blocks, dst); break;
            case GgmlType.Q4_0: PackInterleavedQ40(scales, w, panelBytes, blocks, dst); break;
            case GgmlType.Q5_0: PackInterleavedQ50(scales, w, panelBytes, blocks, dst); break;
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
    private static void PackInterleavedQ40(ushort* scales, byte* w, long panelBytes, int blocks, byte* dst)
    {
        var mask = Vector256.Create((byte)0x0F);
        for (; blocks > 0; blocks--, scales += InterleavedMatVec.Rows, w += 128, dst += BPanelBytes)
        {
            UnpackHalves(scales, panelBytes, (float*)dst);
            for (var s = 0; s < 4; s++)
            {
                StoreNibbles(dst + BWeights + s * 64, 256, Avx.LoadVector256(w + s * 32), mask);
                StoreNibbles(dst + BWeights + s * 64 + 32, 256, Avx.LoadVector256(w + s * 32 + panelBytes), mask);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackInterleavedQ50(ushort* scales, byte* w, long panelBytes, int blocks, byte* dst)
    {
        for (; blocks > 0; blocks--, scales += InterleavedMatVec.Rows, w += 160, dst += BPanelBytes)
        {
            UnpackHalves(scales, panelBytes, (float*)dst);
            var h0 = Avx.LoadVector256(w);
            var h1 = Avx.LoadVector256(w + panelBytes);
            for (var s = 0; s < 4; s++)
            {
                StoreNibblesBit4(dst + BWeights + s * 64, 256, Avx.LoadVector256(w + 32 + s * 32), h0);
                StoreNibblesBit4(dst + BWeights + s * 64 + 32, 256, Avx.LoadVector256(w + 32 + s * 32 + panelBytes), h1);
                h0 = Avx2.ShiftRightLogical(h0.AsUInt16(), 2).AsByte();
                h1 = Avx2.ShiftRightLogical(h1.AsUInt16(), 2).AsByte();
            }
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
