// Purpose: exact GGML quantization block layouts, dequantization, activation quantization, and AVX2/FMA SIMD dot-product kernels.
// Responsibilities: implement bit-exact F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K math matching ggml-quants.c.
// Design intent: quantizing each activation vector once into Q8_0/Q8_K enables integer AVX2 vpmaddubsw/vpmaddwd weight matvecs with 6-8x higher CPU throughput than float dequantization.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Kernels;

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public unsafe struct BlockQ4_0
{
    public ushort D;
    public fixed byte Qs[16];
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public unsafe struct BlockQ4_1
{
    public ushort D;
    public ushort M;
    public fixed byte Qs[16];
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public unsafe struct BlockQ5_0
{
    public ushort D;
    public fixed byte Qh[4];
    public fixed byte Qs[16];
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public unsafe struct BlockQ5_1
{
    public ushort D;
    public ushort M;
    public fixed byte Qh[4];
    public fixed byte Qs[16];
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public unsafe struct BlockQ8_0
{
    public ushort D;
    public fixed sbyte Qs[32];
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public unsafe struct BlockQ2_K
{
    public fixed byte Scales[16];
    public fixed byte Qs[64];
    public ushort D;
    public ushort Dmin;
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public unsafe struct BlockQ3_K
{
    public fixed byte Hmask[32];
    public fixed byte Qs[64];
    public fixed byte Scales[12];
    public ushort D;
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public unsafe struct BlockQ4_K
{
    public ushort D;
    public ushort Dmin;
    public fixed byte Scales[12];
    public fixed byte Qs[128];
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public unsafe struct BlockQ5_K
{
    public ushort D;
    public ushort Dmin;
    public fixed byte Scales[12];
    public fixed byte Qh[32];
    public fixed byte Qs[128];
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public unsafe struct BlockQ6_K
{
    public fixed byte Ql[128];
    public fixed byte Qh[64];
    public fixed sbyte Scales[16];
    public ushort D;
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public unsafe struct BlockQ8_K
{
    public float D;
    public fixed sbyte Qs[256];
    public fixed short Bsums[16];
}

/// <summary>Bit-exact GGML dequantization, activation quantization, and SIMD quantized dot products.</summary>
public static unsafe class GgmlQuant
{
    private static readonly float[] Fp16Table = BuildFp16Table();

    private static float[] BuildFp16Table()
    {
        var t = new float[65536];
        for (var i = 0; i < 65536; i++)
            t[i] = (float)BitConverter.UInt16BitsToHalf((ushort)i);
        return t;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Fp16ToFp32(ushort h) => Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(Fp16Table), (nuint)h);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort Fp32ToFp16(float f) => BitConverter.HalfToUInt16Bits((Half)f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Bf16ToFp32(ushort b) => BitConverter.Int32BitsToSingle((int)b << 16);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GetScaleMinK4(int j, byte* q, out byte sc, out byte m)
    {
        if (j < 4)
        {
            sc = (byte)(q[j] & 63);
            m = (byte)(q[j + 4] & 63);
        }
        else
        {
            sc = (byte)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
            m = (byte)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
    }

    /// <summary>Dequantize one row of <paramref name="k"/> elements of <paramref name="type"/> into <paramref name="dst"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void DequantizeRow(GgmlType type, byte* src, float* dst, int k)
    {
        switch (type)
        {
            case GgmlType.F32:
                Buffer.MemoryCopy(src, dst, (long)k * sizeof(float), (long)k * sizeof(float));
                return;
            case GgmlType.F16:
            {
                var p = (ushort*)src;
                for (var i = 0; i < k; i++) dst[i] = Fp16ToFp32(p[i]);
                return;
            }
            case GgmlType.BF16:
            {
                var p = (ushort*)src;
                for (var i = 0; i < k; i++) dst[i] = Bf16ToFp32(p[i]);
                return;
            }
            case GgmlType.Q4_0: DequantizeQ4_0((BlockQ4_0*)src, dst, k); return;
            case GgmlType.Q4_1: DequantizeQ4_1((BlockQ4_1*)src, dst, k); return;
            case GgmlType.Q5_0: DequantizeQ5_0((BlockQ5_0*)src, dst, k); return;
            case GgmlType.Q5_1: DequantizeQ5_1((BlockQ5_1*)src, dst, k); return;
            case GgmlType.Q8_0: DequantizeQ8_0((BlockQ8_0*)src, dst, k); return;
            case GgmlType.Q2_K: DequantizeQ2_K((BlockQ2_K*)src, dst, k); return;
            case GgmlType.Q3_K: DequantizeQ3_K((BlockQ3_K*)src, dst, k); return;
            case GgmlType.Q4_K: DequantizeQ4_K((BlockQ4_K*)src, dst, k); return;
            case GgmlType.Q5_K: DequantizeQ5_K((BlockQ5_K*)src, dst, k); return;
            case GgmlType.Q6_K: DequantizeQ6_K((BlockQ6_K*)src, dst, k); return;
            default:
                throw new NotSupportedException($"Dequantization not supported for GGML type {type}.");
        }
    }

    public static void DequantizeQ4_0(BlockQ4_0* x, float* y, int k)
    {
        var nb = k / 32;
        for (var i = 0; i < nb; i++)
        {
            var d = Fp16ToFp32(x[i].D);
            var qs = x[i].Qs;
            var yo = y + i * 32;
            for (var j = 0; j < 16; j++)
            {
                var b = qs[j];
                yo[j] = ((b & 0x0F) - 8) * d;
                yo[j + 16] = ((b >> 4) - 8) * d;
            }
        }
    }

    public static void DequantizeQ4_1(BlockQ4_1* x, float* y, int k)
    {
        var nb = k / 32;
        for (var i = 0; i < nb; i++)
        {
            var d = Fp16ToFp32(x[i].D);
            var m = Fp16ToFp32(x[i].M);
            var qs = x[i].Qs;
            var yo = y + i * 32;
            for (var j = 0; j < 16; j++)
            {
                var b = qs[j];
                yo[j] = (b & 0x0F) * d + m;
                yo[j + 16] = (b >> 4) * d + m;
            }
        }
    }

    public static void DequantizeQ5_0(BlockQ5_0* x, float* y, int k)
    {
        var nb = k / 32;
        for (var i = 0; i < nb; i++)
        {
            var d = Fp16ToFp32(x[i].D);
            var qh = Unsafe.ReadUnaligned<uint>(x[i].Qh);
            var qs = x[i].Qs;
            var yo = y + i * 32;
            for (var j = 0; j < 16; j++)
            {
                var b = qs[j];
                var xh0 = ((qh >> j) << 4) & 0x10u;
                var xh1 = (qh >> (j + 12)) & 0x10u;
                yo[j] = ((int)((b & 0x0Fu) | xh0) - 16) * d;
                yo[j + 16] = ((int)(((uint)b >> 4) | xh1) - 16) * d;
            }
        }
    }

    public static void DequantizeQ5_1(BlockQ5_1* x, float* y, int k)
    {
        var nb = k / 32;
        for (var i = 0; i < nb; i++)
        {
            var d = Fp16ToFp32(x[i].D);
            var m = Fp16ToFp32(x[i].M);
            var qh = Unsafe.ReadUnaligned<uint>(x[i].Qh);
            var qs = x[i].Qs;
            var yo = y + i * 32;
            for (var j = 0; j < 16; j++)
            {
                var b = qs[j];
                var xh0 = ((qh >> j) << 4) & 0x10u;
                var xh1 = (qh >> (j + 12)) & 0x10u;
                yo[j] = ((b & 0x0Fu) | xh0) * d + m;
                yo[j + 16] = (((uint)b >> 4) | xh1) * d + m;
            }
        }
    }

    public static void DequantizeQ8_0(BlockQ8_0* x, float* y, int k)
    {
        var nb = k / 32;
        for (var i = 0; i < nb; i++)
        {
            var d = Fp16ToFp32(x[i].D);
            var qs = x[i].Qs;
            var yo = y + i * 32;
            for (var j = 0; j < 32; j++)
                yo[j] = qs[j] * d;
        }
    }

    public static void DequantizeQ2_K(BlockQ2_K* x, float* y, int k)
    {
        var nb = k / 256;
        for (var i = 0; i < nb; i++)
        {
            var d = Fp16ToFp32(x[i].D);
            var min = Fp16ToFp32(x[i].Dmin);
            var q = x[i].Qs;
            var scArr = x[i].Scales;
            var isIdx = 0;
            for (var n = 0; n < 256; n += 128)
            {
                var shift = 0;
                for (var j = 0; j < 4; j++)
                {
                    var sc = scArr[isIdx++];
                    var dl = d * (sc & 0xF);
                    var ml = min * (sc >> 4);
                    for (var l = 0; l < 16; l++) *y++ = dl * ((q[l] >> shift) & 3) - ml;

                    sc = scArr[isIdx++];
                    dl = d * (sc & 0xF);
                    ml = min * (sc >> 4);
                    for (var l = 0; l < 16; l++) *y++ = dl * ((q[l + 16] >> shift) & 3) - ml;

                    shift += 2;
                }
                q += 32;
            }
        }
    }

    public static void DequantizeQ3_K(BlockQ3_K* x, float* y, int k)
    {
        var nb = k / 256;
        const uint kmask1 = 0x03030303u;
        const uint kmask2 = 0x0f0f0f0fu;
        uint* aux = stackalloc uint[4];
        var scales = (sbyte*)aux;

        for (var i = 0; i < nb; i++)
        {
            var dAll = Fp16ToFp32(x[i].D);
            var q = x[i].Qs;
            var hm = x[i].Hmask;
            byte m = 1;

            aux[0] = Unsafe.ReadUnaligned<uint>(x[i].Scales);
            aux[1] = Unsafe.ReadUnaligned<uint>(x[i].Scales + 4);
            var tmp = Unsafe.ReadUnaligned<uint>(x[i].Scales + 8);
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

            var isIdx = 0;
            for (var n = 0; n < 256; n += 128)
            {
                var shift = 0;
                for (var j = 0; j < 4; j++)
                {
                    var dl = dAll * (scales[isIdx++] - 32);
                    for (var l = 0; l < 16; l++)
                        *y++ = dl * (((q[l] >> shift) & 3) - ((hm[l] & m) != 0 ? 0 : 4));

                    dl = dAll * (scales[isIdx++] - 32);
                    for (var l = 0; l < 16; l++)
                        *y++ = dl * (((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) != 0 ? 0 : 4));

                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
    }

    public static void DequantizeQ4_K(BlockQ4_K* x, float* y, int k)
    {
        var nb = k / 256;
        for (var i = 0; i < nb; i++)
        {
            var q = x[i].Qs;
            var d = Fp16ToFp32(x[i].D);
            var min = Fp16ToFp32(x[i].Dmin);
            var isIdx = 0;
            for (var j = 0; j < 256; j += 64)
            {
                GetScaleMinK4(isIdx, x[i].Scales, out var sc1, out var m1);
                var d1 = d * sc1; var min1 = min * m1;
                GetScaleMinK4(isIdx + 1, x[i].Scales, out var sc2, out var m2);
                var d2 = d * sc2; var min2 = min * m2;
                for (var l = 0; l < 32; l++) *y++ = d1 * (q[l] & 0xF) - min1;
                for (var l = 0; l < 32; l++) *y++ = d2 * (q[l] >> 4) - min2;
                q += 32;
                isIdx += 2;
            }
        }
    }

    public static void DequantizeQ5_K(BlockQ5_K* x, float* y, int k)
    {
        var nb = k / 256;
        for (var i = 0; i < nb; i++)
        {
            var ql = x[i].Qs;
            var qh = x[i].Qh;
            var d = Fp16ToFp32(x[i].D);
            var min = Fp16ToFp32(x[i].Dmin);
            var isIdx = 0;
            byte u1 = 1, u2 = 2;
            for (var j = 0; j < 256; j += 64)
            {
                GetScaleMinK4(isIdx, x[i].Scales, out var sc1, out var m1);
                var d1 = d * sc1; var min1 = min * m1;
                GetScaleMinK4(isIdx + 1, x[i].Scales, out var sc2, out var m2);
                var d2 = d * sc2; var min2 = min * m2;
                for (var l = 0; l < 32; l++) *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) != 0 ? 16 : 0)) - min1;
                for (var l = 0; l < 32; l++) *y++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) != 0 ? 16 : 0)) - min2;
                ql += 32;
                isIdx += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }

    public static void DequantizeQ6_K(BlockQ6_K* x, float* y, int k)
    {
        var nb = k / 256;
        for (var i = 0; i < nb; i++)
        {
            var d = Fp16ToFp32(x[i].D);
            var ql = x[i].Ql;
            var qh = x[i].Qh;
            var sc = x[i].Scales;
            for (var n = 0; n < 256; n += 128)
            {
                for (var l = 0; l < 32; l++)
                {
                    var isIdx = l >> 4;
                    var q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    var q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    var q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    var q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l] = d * sc[isIdx + 0] * q1;
                    y[l + 32] = d * sc[isIdx + 2] * q2;
                    y[l + 64] = d * sc[isIdx + 4] * q3;
                    y[l + 96] = d * sc[isIdx + 6] * q4;
                }
                y += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Activation quantization (F32 -> Q8_0 / Q8_K) for SIMD integer matvecs
    // -------------------------------------------------------------------------

    /// <summary>Quantize an F32 activation vector into Q8_0 blocks (32 elements/block).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeRowQ8_0(float* x, BlockQ8_0* y, int k)
    {
        var nb = k / 32;
        for (var i = 0; i < nb; i++)
        {
            var xb = x + i * 32;
            float amax;
            if (Avx.IsSupported)
            {
                var signMask = Vector256.Create(0x7FFFFFFF).AsSingle();
                var m0 = Avx.And(Avx.LoadVector256(xb), signMask);
                var m1 = Avx.And(Avx.LoadVector256(xb + 8), signMask);
                var m2 = Avx.And(Avx.LoadVector256(xb + 16), signMask);
                var m3 = Avx.And(Avx.LoadVector256(xb + 24), signMask);
                var mv = Avx.Max(Avx.Max(m0, m1), Avx.Max(m2, m3));
                var lo = mv.GetLower();
                var hi = Avx.ExtractVector128(mv, 1);
                var m128 = Sse.Max(lo, hi);
                m128 = Sse.Max(m128, Sse.MoveHighToLow(m128, m128));
                m128 = Sse.MaxScalar(m128, Sse.Shuffle(m128, m128, 0x55));
                amax = m128.ToScalar();
            }
            else
            {
                amax = 0f;
                for (var j = 0; j < 32; j++)
                {
                    var v = MathF.Abs(xb[j]);
                    if (v > amax) amax = v;
                }
            }

            var d = amax / 127f;
            var id = d != 0f ? 127f / amax : 0f;
            y[i].D = Fp32ToFp16(d);
            var qs = y[i].Qs;

            if (Avx2.IsSupported)
            {
                var vid = Vector256.Create(id);
                var i0 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(xb), vid));
                var i1 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(xb + 8), vid));
                var i2 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(xb + 16), vid));
                var i3 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(xb + 24), vid));
                // Pack int32 -> int16 -> int8 with lane permute to restore order.
                var p01 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i0, i1).AsInt64(), 0b11_01_10_00).AsInt16();
                var p23 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i2, i3).AsInt64(), 0b11_01_10_00).AsInt16();
                var packed = Avx2.Permute4x64(Avx2.PackSignedSaturate(p01, p23).AsInt64(), 0b11_01_10_00).AsSByte();
                Avx.Store(qs, packed);
            }
            else
            {
                for (var j = 0; j < 32; j++)
                    qs[j] = (sbyte)Math.Clamp((int)MathF.Round(xb[j] * id), -127, 127);
            }
        }
    }

    /// <summary>Quantize an F32 activation vector into Q8_K super-blocks (256 elements/block) with 16-element sub-block sums.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeRowQ8_K(float* x, BlockQ8_K* y, int k)
    {
        var nb = k / 256;
        for (var i = 0; i < nb; i++)
        {
            var xb = x + i * 256;
            var max = 0f;
            var amax = 0f;
            for (var j = 0; j < 256; j++)
            {
                var v = xb[j];
                var av = MathF.Abs(v);
                if (av > amax) { amax = av; max = v; }
            }

            if (amax == 0f)
            {
                y[i].D = 0f;
                new Span<sbyte>(y[i].Qs, 256).Clear();
                new Span<short>(y[i].Bsums, 16).Clear();
                continue;
            }

            var iscale = -127f / max;
            y[i].D = 1f / iscale;
            var qs = y[i].Qs;
            var bsums = y[i].Bsums;

            for (var j = 0; j < 16; j++)
            {
                var sum = 0;
                var off = j * 16;
                for (var l = 0; l < 16; l++)
                {
                    var q = (int)MathF.Round(iscale * xb[off + l]);
                    var clamped = (sbyte)Math.Clamp(q, -128, 127);
                    qs[off + l] = clamped;
                    sum += clamped;
                }
                bsums[j] = (short)sum;
            }
        }
    }

    // -------------------------------------------------------------------------
    // AVX2/FMA Quantized Dot Products (weight row * quantized/float activation)
    // -------------------------------------------------------------------------

    /// <summary>Compute dot(weightRow, x) dispatching to the fastest SIMD kernel for <paramref name="type"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDot(GgmlType type, byte* wRow, float* xF32, BlockQ8_0* xQ8_0, BlockQ8_K* xQ8_K, int k) => type switch
    {
        GgmlType.Q4_K => xQ8_K != null ? VecDotQ4_K_Q8_K((BlockQ4_K*)wRow, xQ8_K, k) : VecDotGenericF32(type, wRow, xF32, k),
        GgmlType.Q6_K => xQ8_K != null ? VecDotQ6_K_Q8_K((BlockQ6_K*)wRow, xQ8_K, k) : VecDotGenericF32(type, wRow, xF32, k),
        GgmlType.Q5_K => xQ8_K != null ? VecDotQ5_K_Q8_K((BlockQ5_K*)wRow, xQ8_K, k) : VecDotGenericF32(type, wRow, xF32, k),
        GgmlType.Q8_0 => xQ8_0 != null ? VecDotQ8_0_Q8_0((BlockQ8_0*)wRow, xQ8_0, k) : VecDotGenericF32(type, wRow, xF32, k),
        GgmlType.Q5_0 => xQ8_0 != null ? VecDotQ5_0_Q8_0((BlockQ5_0*)wRow, xQ8_0, k) : VecDotGenericF32(type, wRow, xF32, k),
        GgmlType.Q4_0 => xQ8_0 != null ? VecDotQ4_0_Q8_0((BlockQ4_0*)wRow, xQ8_0, k) : VecDotGenericF32(type, wRow, xF32, k),
        GgmlType.F32 => VecDotF32((float*)wRow, xF32, k),
        GgmlType.BF16 => VecDotBF16((ushort*)wRow, xF32, k),
        GgmlType.F16 => VecDotF16((ushort*)wRow, xF32, k),
        _ => VecDotGenericF32(type, wRow, xF32, k)
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalSum256(Vector256<float> v)
    {
        var lo = v.GetLower();
        var hi = Avx.ExtractVector128(v, 1);
        var s = Sse.Add(lo, hi);
        s = Sse.Add(s, Sse.MoveHighToLow(s, s));
        s = Sse.AddScalar(s, Sse.Shuffle(s, s, 0x55));
        return s.ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int HorizontalSum256Int32(Vector256<int> v)
    {
        var lo = v.GetLower();
        var hi = Avx2.ExtractVector128(v, 1);
        var s = Sse2.Add(lo, hi);
        s = Sse2.Add(s, Sse2.Shuffle(s, 0b01_00_11_10));
        s = Sse2.Add(s, Sse2.Shuffle(s, 0b00_00_00_01));
        return s.ToScalar();
    }

    /// <summary>4x-unrolled AVX2+FMA float32 dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotF32(float* a, float* b, int n)
    {
        var i = 0;
        var sum = 0f;
        if (Fma.IsSupported && n >= 32)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;
            for (; i <= n - 32; i += 32)
            {
                acc0 = Fma.MultiplyAdd(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), acc0);
                acc1 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8), acc1);
                acc2 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16), acc2);
                acc3 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24), acc3);
            }
            var acc = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));
            for (; i <= n - 8; i += 8)
                acc = Fma.MultiplyAdd(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), acc);
            sum = HorizontalSum256(acc);
        }
        else if (Avx.IsSupported && n >= 8)
        {
            var acc = Vector256<float>.Zero;
            for (; i <= n - 8; i += 8)
                acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
            sum = HorizontalSum256(acc);
        }
        for (; i < n; i++) sum += a[i] * b[i];
        return sum;
    }

    /// <summary>AVX2+FMA BF16 × F32 dot product (shift-left 16 bits in vector registers).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotBF16(ushort* a, float* b, int n)
    {
        var i = 0;
        var sum = 0f;
        if (Avx2.IsSupported && Fma.IsSupported && n >= 16)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            for (; i <= n - 16; i += 16)
            {
                var w0 = Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(Sse2.LoadVector128(a + i)), 16).AsSingle();
                var w1 = Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(Sse2.LoadVector128(a + i + 8)), 16).AsSingle();
                acc0 = Fma.MultiplyAdd(w0, Avx.LoadVector256(b + i), acc0);
                acc1 = Fma.MultiplyAdd(w1, Avx.LoadVector256(b + i + 8), acc1);
            }
            sum = HorizontalSum256(Avx.Add(acc0, acc1));
        }
        for (; i < n; i++) sum += Bf16ToFp32(a[i]) * b[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotF16(ushort* a, float* b, int n)
    {
        var sum = 0f;
        for (var i = 0; i < n; i++) sum += Fp16ToFp32(a[i]) * b[i];
        return sum;
    }

    /// <summary>AVX2 integer Q8_0 × Q8_0 dot product using vpmaddubsw + vpmaddwd.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ8_0_Q8_0(BlockQ8_0* x, BlockQ8_0* y, int k)
    {
        var nb = k / 32;
        if (Avx2.IsSupported)
        {
            var ones = Vector256.Create((short)1);
            var acc = Vector256<float>.Zero;
            var sumScalar = 0f;
            for (var i = 0; i < nb; i++)
            {
                var vx = Avx.LoadVector256(x[i].Qs);
                var vy = Avx.LoadVector256(y[i].Qs);
                // Signed × Signed via abs(x) * sign(y, x) -> vpmaddubsw (uint8 * int8 -> int16).
                var ax = Avx2.Abs(vx);
                var sy = Avx2.Sign(vy, vx);
                var prod16 = Avx2.MultiplyAddAdjacent(ax, sy);
                var prod32 = Avx2.MultiplyAddAdjacent(prod16, ones);
                var d = Fp16ToFp32(x[i].D) * Fp16ToFp32(y[i].D);
                var f32 = Avx.ConvertToVector256Single(prod32);
                acc = Fma.IsSupported ? Fma.MultiplyAdd(Vector256.Create(d), f32, acc) : Avx.Add(acc, Avx.Multiply(Vector256.Create(d), f32));
            }
            return sumScalar + HorizontalSum256(acc);
        }

        var sum = 0f;
        for (var i = 0; i < nb; i++)
        {
            var isum = 0;
            var xq = x[i].Qs;
            var yq = y[i].Qs;
            for (var j = 0; j < 32; j++) isum += xq[j] * yq[j];
            sum += isum * (Fp16ToFp32(x[i].D) * Fp16ToFp32(y[i].D));
        }
        return sum;
    }

    /// <summary>AVX2 integer Q4_0 × Q8_0 dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ4_0_Q8_0(BlockQ4_0* x, BlockQ8_0* y, int k)
    {
        var nb = k / 32;
        if (Avx2.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var sub8 = Vector256.Create((sbyte)8);
            var ones = Vector256.Create((short)1);
            var acc = Vector256<float>.Zero;

            for (var i = 0; i < nb; i++)
            {
                var q128 = Sse2.LoadVector128(x[i].Qs);
                var qLo = q128;
                var qHi = Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte();
                var qBytes = Avx2.And(Vector256.Create(qLo, qHi), mask0F);
                var qSigned = Avx2.Subtract(qBytes.AsSByte(), sub8);
                var vy = Avx.LoadVector256(y[i].Qs);

                var ax = Avx2.Abs(qSigned);
                var sy = Avx2.Sign(vy, qSigned);
                var prod16 = Avx2.MultiplyAddAdjacent(ax, sy);
                var prod32 = Avx2.MultiplyAddAdjacent(prod16, ones);
                var d = Fp16ToFp32(x[i].D) * Fp16ToFp32(y[i].D);
                var f32 = Avx.ConvertToVector256Single(prod32);
                acc = Fma.IsSupported ? Fma.MultiplyAdd(Vector256.Create(d), f32, acc) : Avx.Add(acc, Avx.Multiply(Vector256.Create(d), f32));
            }
            return HorizontalSum256(acc);
        }

        var sum = 0f;
        for (var i = 0; i < nb; i++)
        {
            var isum = 0;
            var xq = x[i].Qs;
            var yq = y[i].Qs;
            for (var j = 0; j < 16; j++)
            {
                var b = xq[j];
                isum += ((b & 0x0F) - 8) * yq[j] + ((b >> 4) - 8) * yq[j + 16];
            }
            sum += isum * (Fp16ToFp32(x[i].D) * Fp16ToFp32(y[i].D));
        }
        return sum;
    }

    /// <summary>AVX2 integer Q5_0 × Q8_0 dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ5_0_Q8_0(BlockQ5_0* x, BlockQ8_0* y, int k)
    {
        var nb = k / 32;
        if (Avx2.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var bitMask = Vector256.Create(
                (byte)1, 2, 4, 8, 16, 32, 64, 128,
                1, 2, 4, 8, 16, 32, 64, 128,
                1, 2, 4, 8, 16, 32, 64, 128,
                1, 2, 4, 8, 16, 32, 64, 128);
            var byteShuffle = Vector256.Create(
                (byte)0, 0, 0, 0, 0, 0, 0, 0,
                1, 1, 1, 1, 1, 1, 1, 1,
                2, 2, 2, 2, 2, 2, 2, 2,
                3, 3, 3, 3, 3, 3, 3, 3);
            var sixteen = Vector256.Create((byte)16);
            var sub16 = Vector256.Create((sbyte)16);
            var ones = Vector256.Create((short)1);
            var acc = Vector256<float>.Zero;

            for (var i = 0; i < nb; i++)
            {
                var q128 = Sse2.LoadVector128(x[i].Qs);
                var qLo = q128;
                var qHi = Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte();
                var qLow4 = Avx2.And(Vector256.Create(qLo, qHi), mask0F);

                // Broadcast 4 high-bit bytes into all 32 lanes and extract bit j for lane j.
                var qh32 = Unsafe.ReadUnaligned<int>(x[i].Qh);
                var qhBroadcast = Vector256.Create(qh32).AsByte();
                var qhShuf = Avx2.Shuffle(qhBroadcast, byteShuffle);
                var hBitSet = Avx2.CompareEqual(Avx2.And(qhShuf, bitMask), bitMask);
                var hBit16 = Avx2.And(hBitSet, sixteen);

                var q5 = Avx2.Subtract(Avx2.Or(qLow4, hBit16).AsSByte(), sub16);
                var vy = Avx.LoadVector256(y[i].Qs);

                var ax = Avx2.Abs(q5);
                var sy = Avx2.Sign(vy, q5);
                var prod16 = Avx2.MultiplyAddAdjacent(ax, sy);
                var prod32 = Avx2.MultiplyAddAdjacent(prod16, ones);
                var d = Fp16ToFp32(x[i].D) * Fp16ToFp32(y[i].D);
                var f32 = Avx.ConvertToVector256Single(prod32);
                acc = Fma.IsSupported ? Fma.MultiplyAdd(Vector256.Create(d), f32, acc) : Avx.Add(acc, Avx.Multiply(Vector256.Create(d), f32));
            }
            return HorizontalSum256(acc);
        }

        var sum = 0f;
        for (var i = 0; i < nb; i++)
        {
            var qh = Unsafe.ReadUnaligned<uint>(x[i].Qh);
            var xq = x[i].Qs;
            var yq = y[i].Qs;
            var isum = 0;
            for (var j = 0; j < 16; j++)
            {
                var b = xq[j];
                var xh0 = ((qh >> j) << 4) & 0x10u;
                var xh1 = (qh >> (j + 12)) & 0x10u;
                isum += ((int)((b & 0x0Fu) | xh0) - 16) * yq[j] + ((int)(((uint)b >> 4) | xh1) - 16) * yq[j + 16];
            }
            sum += isum * (Fp16ToFp32(x[i].D) * Fp16ToFp32(y[i].D));
        }
        return sum;
    }

    /// <summary>AVX2 integer Q4_K × Q8_K dot product (matches ggml_vec_dot_q4_K_q8_K).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ4_K_Q8_K(BlockQ4_K* x, BlockQ8_K* y, int k)
    {
        var nb = k / 256;
        var sumf = 0f;
        if (Avx2.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var ones = Vector256.Create((short)1);

            for (var i = 0; i < nb; i++)
            {
                var d = y[i].D * Fp16ToFp32(x[i].D);
                var dmin = y[i].D * Fp16ToFp32(x[i].Dmin);
                var q4 = x[i].Qs;
                var q8 = y[i].Qs;
                var scPtr = x[i].Scales;
                var bsums = y[i].Bsums;

                // Accumulate mins using precomputed 16-element bsums.
                var sumMin = 0;
                var sumAcc = 0;
                for (var j = 0; j < 4; j++)
                {
                    GetScaleMinK4(2 * j, scPtr, out var sc0, out var m0);
                    GetScaleMinK4(2 * j + 1, scPtr, out var sc1, out var m1);
                    sumMin += m0 * (bsums[4 * j] + bsums[4 * j + 1]) + m1 * (bsums[4 * j + 2] + bsums[4 * j + 3]);

                    var qBytes = Avx.LoadVector256(q4 + j * 32);
                    var qLo = Avx2.And(qBytes, mask0F);
                    var qHi = Avx2.And(Avx2.ShiftRightLogical(qBytes.AsUInt16(), 4).AsByte(), mask0F);

                    var yLo = Avx.LoadVector256(q8 + j * 64);
                    var yHi = Avx.LoadVector256(q8 + j * 64 + 32);

                    var pLo = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(qLo, yLo), ones);
                    var pHi = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(qHi, yHi), ones);

                    sumAcc += sc0 * HorizontalSum256Int32(pLo) + sc1 * HorizontalSum256Int32(pHi);
                }

                sumf += d * sumAcc - dmin * sumMin;
            }
            return sumf;
        }

        for (var i = 0; i < nb; i++)
        {
            var d = y[i].D * Fp16ToFp32(x[i].D);
            var dmin = y[i].D * Fp16ToFp32(x[i].Dmin);
            var q4 = x[i].Qs;
            var q8 = y[i].Qs;
            var scPtr = x[i].Scales;
            var bsums = y[i].Bsums;
            var sumMin = 0;
            var sumAcc = 0;
            for (var j = 0; j < 4; j++)
            {
                GetScaleMinK4(2 * j, scPtr, out var sc0, out var m0);
                GetScaleMinK4(2 * j + 1, scPtr, out var sc1, out var m1);
                sumMin += m0 * (bsums[4 * j] + bsums[4 * j + 1]) + m1 * (bsums[4 * j + 2] + bsums[4 * j + 3]);
                var s0 = 0; var s1 = 0;
                for (var l = 0; l < 32; l++)
                {
                    var b = q4[j * 32 + l];
                    s0 += (b & 0xF) * q8[j * 64 + l];
                    s1 += (b >> 4) * q8[j * 64 + 32 + l];
                }
                sumAcc += sc0 * s0 + sc1 * s1;
            }
            sumf += d * sumAcc - dmin * sumMin;
        }
        return sumf;
    }

    /// <summary>AVX2 integer Q5_K × Q8_K dot product (matches ggml_vec_dot_q5_K_q8_K).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ5_K_Q8_K(BlockQ5_K* x, BlockQ8_K* y, int k)
    {
        var nb = k / 256;
        var sumf = 0f;
        if (Avx2.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var sixteen = Vector256.Create((byte)16);
            var ones = Vector256.Create((short)1);

            for (var i = 0; i < nb; i++)
            {
                var d = y[i].D * Fp16ToFp32(x[i].D);
                var dmin = y[i].D * Fp16ToFp32(x[i].Dmin);
                var ql = x[i].Qs;
                var qhVec = Avx.LoadVector256(x[i].Qh);
                var q8 = y[i].Qs;
                var scPtr = x[i].Scales;
                var bsums = y[i].Bsums;

                var sumMin = 0;
                var sumAcc = 0;
                byte u1 = 1, u2 = 2;

                for (var j = 0; j < 4; j++)
                {
                    GetScaleMinK4(2 * j, scPtr, out var sc0, out var m0);
                    GetScaleMinK4(2 * j + 1, scPtr, out var sc1, out var m1);
                    sumMin += m0 * (bsums[4 * j] + bsums[4 * j + 1]) + m1 * (bsums[4 * j + 2] + bsums[4 * j + 3]);

                    var qBytes = Avx.LoadVector256(ql + j * 32);
                    var vu1 = Vector256.Create(u1);
                    var vu2 = Vector256.Create(u2);
                    var h0 = Avx2.And(Avx2.CompareEqual(Avx2.And(qhVec, vu1), vu1), sixteen);
                    var h1 = Avx2.And(Avx2.CompareEqual(Avx2.And(qhVec, vu2), vu2), sixteen);

                    var qLo = Avx2.Or(Avx2.And(qBytes, mask0F), h0);
                    var qHi = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(qBytes.AsUInt16(), 4).AsByte(), mask0F), h1);

                    var yLo = Avx.LoadVector256(q8 + j * 64);
                    var yHi = Avx.LoadVector256(q8 + j * 64 + 32);

                    var pLo = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(qLo, yLo), ones);
                    var pHi = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(qHi, yHi), ones);
                    sumAcc += sc0 * HorizontalSum256Int32(pLo) + sc1 * HorizontalSum256Int32(pHi);

                    u1 <<= 2;
                    u2 <<= 2;
                }
                sumf += d * sumAcc - dmin * sumMin;
            }
            return sumf;
        }

        for (var i = 0; i < nb; i++)
        {
            var d = y[i].D * Fp16ToFp32(x[i].D);
            var dmin = y[i].D * Fp16ToFp32(x[i].Dmin);
            var ql = x[i].Qs;
            var qh = x[i].Qh;
            var q8 = y[i].Qs;
            var scPtr = x[i].Scales;
            var bsums = y[i].Bsums;
            var sumMin = 0;
            var sumAcc = 0;
            byte u1 = 1, u2 = 2;
            for (var j = 0; j < 4; j++)
            {
                GetScaleMinK4(2 * j, scPtr, out var sc0, out var m0);
                GetScaleMinK4(2 * j + 1, scPtr, out var sc1, out var m1);
                sumMin += m0 * (bsums[4 * j] + bsums[4 * j + 1]) + m1 * (bsums[4 * j + 2] + bsums[4 * j + 3]);
                var s0 = 0; var s1 = 0;
                for (var l = 0; l < 32; l++)
                {
                    var b = ql[j * 32 + l];
                    s0 += ((b & 0xF) + ((qh[l] & u1) != 0 ? 16 : 0)) * q8[j * 64 + l];
                    s1 += ((b >> 4) + ((qh[l] & u2) != 0 ? 16 : 0)) * q8[j * 64 + 32 + l];
                }
                sumAcc += sc0 * s0 + sc1 * s1;
                u1 <<= 2; u2 <<= 2;
            }
            sumf += d * sumAcc - dmin * sumMin;
        }
        return sumf;
    }

    /// <summary>AVX2 integer Q6_K × Q8_K dot product (matches ggml_vec_dot_q6_K_q8_K).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ6_K_Q8_K(BlockQ6_K* x, BlockQ8_K* y, int k)
    {
        var nb = k / 256;
        var sumf = 0f;
        if (Avx2.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var mask03 = Vector256.Create((byte)0x03);
            var ones = Vector256.Create((short)1);

            for (var i = 0; i < nb; i++)
            {
                var d = y[i].D * Fp16ToFp32(x[i].D);
                var ql = x[i].Ql;
                var qh = x[i].Qh;
                var sc = x[i].Scales;
                var q8 = y[i].Qs;
                var bsums = y[i].Bsums;

                // Why: q6_K values are (u6 - 32) where u6 in [0..63]. Using unsigned u6 with vpmaddubsw directly
                // avoids Sign/Abs overhead, and the -32*sum(q8) bias is recovered in O(1) from Q8_K.Bsums!
                var isum = 0;
                for (var n = 0; n < 2; n++)
                {
                    var ql0 = Avx.LoadVector256(ql + n * 64);
                    var ql1 = Avx.LoadVector256(ql + n * 64 + 32);
                    var qhv = Avx.LoadVector256(qh + n * 32);

                    var h0 = Avx2.ShiftLeftLogical(Avx2.And(qhv, mask03).AsUInt16(), 4).AsByte();
                    var h1 = Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 2).AsByte(), mask03).AsUInt16(), 4).AsByte();
                    var h2 = Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 4).AsByte(), mask03).AsUInt16(), 4).AsByte();
                    var h3 = Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 6).AsByte(), mask03).AsUInt16(), 4).AsByte();

                    var u0 = Avx2.Or(Avx2.And(ql0, mask0F), h0);
                    var u1 = Avx2.Or(Avx2.And(ql1, mask0F), h1);
                    var u2 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql0.AsUInt16(), 4).AsByte(), mask0F), h2);
                    var u3 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql1.AsUInt16(), 4).AsByte(), mask0F), h3);

                    var yBase = q8 + n * 128;
                    var scBase = sc + n * 8;
                    var bsBase = bsums + n * 8;

                    isum += WeightedHalfPair(u0, Avx.LoadVector256(yBase), ones, scBase[0], scBase[1], bsBase[0], bsBase[1]);
                    isum += WeightedHalfPair(u1, Avx.LoadVector256(yBase + 32), ones, scBase[2], scBase[3], bsBase[2], bsBase[3]);
                    isum += WeightedHalfPair(u2, Avx.LoadVector256(yBase + 64), ones, scBase[4], scBase[5], bsBase[4], bsBase[5]);
                    isum += WeightedHalfPair(u3, Avx.LoadVector256(yBase + 96), ones, scBase[6], scBase[7], bsBase[6], bsBase[7]);
                }

                sumf += d * isum;
            }
            return sumf;
        }

        for (var i = 0; i < nb; i++)
        {
            var d = y[i].D * Fp16ToFp32(x[i].D);
            var ql = x[i].Ql;
            var qh = x[i].Qh;
            var sc = x[i].Scales;
            var q8 = y[i].Qs;
            var isum = 0;
            for (var n = 0; n < 2; n++)
            {
                var qlb = ql + n * 64;
                var qhb = qh + n * 32;
                var scb = sc + n * 8;
                var yb = q8 + n * 128;
                for (var l = 0; l < 32; l++)
                {
                    var isIdx = l >> 4;
                    var q1 = ((qlb[l] & 0xF) | (((qhb[l] >> 0) & 3) << 4)) - 32;
                    var q2 = ((qlb[l + 32] & 0xF) | (((qhb[l] >> 2) & 3) << 4)) - 32;
                    var q3 = ((qlb[l] >> 4) | (((qhb[l] >> 4) & 3) << 4)) - 32;
                    var q4 = ((qlb[l + 32] >> 4) | (((qhb[l] >> 6) & 3) << 4)) - 32;
                    isum += scb[isIdx + 0] * q1 * yb[l]
                          + scb[isIdx + 2] * q2 * yb[l + 32]
                          + scb[isIdx + 4] * q3 * yb[l + 64]
                          + scb[isIdx + 6] * q4 * yb[l + 96];
                }
            }
            sumf += d * isum;
        }
        return sumf;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int WeightedHalfPair(Vector256<byte> u6, Vector256<sbyte> y, Vector256<short> ones, sbyte scLo, sbyte scHi, short bsLo, short bsHi)
    {
        var p32 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u6, y), ones);
        var lo128 = p32.GetLower();
        var hi128 = Avx2.ExtractVector128(p32, 1);
        lo128 = Sse2.Add(lo128, Sse2.Shuffle(lo128, 0b01_00_11_10));
        lo128 = Sse2.Add(lo128, Sse2.Shuffle(lo128, 0b00_00_00_01));
        hi128 = Sse2.Add(hi128, Sse2.Shuffle(hi128, 0b01_00_11_10));
        hi128 = Sse2.Add(hi128, Sse2.Shuffle(hi128, 0b00_00_00_01));
        return scLo * (lo128.ToScalar() - 32 * bsLo) + scHi * (hi128.ToScalar() - 32 * bsHi);
    }

    private static float VecDotGenericF32(GgmlType type, byte* wRow, float* xF32, int k)
    {
        const int Chunk = 256;
        float* tmp = stackalloc float[Chunk];
        var blockElems = GgmlTypeInfo.BlockSize(type);
        var stepElems = Math.Max(Chunk, blockElems);
        var stepBytes = GgmlTypeInfo.RowBytes(type, stepElems);
        var sum = 0f;
        var off = 0;
        while (off < k)
        {
            var len = Math.Min(stepElems, k - off);
            DequantizeRow(type, wRow + (off / stepElems) * stepBytes, tmp, len);
            sum += VecDotF32(tmp, xF32 + off, len);
            off += len;
        }
        return sum;
    }
}
