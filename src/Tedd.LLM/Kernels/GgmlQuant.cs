// Purpose: exact GGML quantization block layouts, dequantization, activation quantization, and AVX2/FMA SIMD dot-product & multi-row MatVec kernels.
// Responsibilities: implement bit-exact F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K math matching ggml-quants.c. The IQ types are in Codebook.cs.
// Design intent: aligned native FP16 LUT (MEM-05), F32-scale Q8_1 activations with precomputed sums (SIMD-10), branchless K-quant direct vpmaddwd scaling (zero inner horizontal sums, SIMD-09), and 4-row ILP MatVec micro-kernels (JIT-09).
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

/// <summary>F32-scale quantized activation block (32 elements) storing scale D and precomputed weighted sum S = D * sum(Qs) for zero-Abs/Sign Q4_0 and Q5_0 dot products.</summary>
[StructLayout(LayoutKind.Sequential, Pack = 4)]
internal unsafe struct BlockQ8_1
{
    public float D;
    public float S;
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

/// <summary>64-byte aligned packed 8-token Q8_1 panel (320 bytes = 5 cache lines): eliminates strided pointers and cache-line splits in 1x8 prefill GEMM.</summary>
[StructLayout(LayoutKind.Sequential, Pack = 1)]
internal unsafe struct PanelQ81_8
{
    public fixed float D[8];       // offset 0   (32B)
    public fixed float S[8];       // offset 32  (32B)
    public fixed sbyte Qs[256];    // offset 64  (256B = 8 tokens * 32B contiguous!)
}

/// <summary>64-byte aligned packed 8-token Q8_K panel (2368 bytes = 37 cache lines): chunk-major layout keeps all 8 tokens contiguous per 32-element chunk.</summary>
[StructLayout(LayoutKind.Sequential, Pack = 1)]
internal unsafe struct PanelQ8K_8
{
    public fixed float D[8];        // offset 0   (32B)
    public fixed short Bsums[128];  // offset 32  (256B = 8 tokens * 16 shorts)
    public fixed sbyte Qs[2048];    // offset 288 (2048B = 8 chunks * 8 tokens * 32B contiguous!)
    private fixed byte _pad[32];    // offset 2336 -> total 2368B = exact 37 * 64B!
}

/// <summary>Bit-exact GGML dequantization, activation quantization, and SIMD quantized dot products.</summary>
public static unsafe class GgmlQuant
{
    // 64-byte aligned native FP16->FP32 LUT eliminates managed array header offset and repeated static field reloads inside tight SIMD loops.
    private static readonly float* Fp16Ptr = BuildFp16NativeTable();

    /// <summary>FP32 value of each FP16 bit pattern.</summary>
    internal static float* Fp16Table => Fp16Ptr;

    private static float* BuildFp16NativeTable()
    {
        var p = (float*)NativeMemory.AlignedAlloc(65536 * sizeof(float), 64);
        for (var i = 0; i < 65536; i++)
            p[i] = (float)BitConverter.UInt16BitsToHalf((ushort)i);
        return p;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Fp16ToFp32(ushort h) => Fp16Ptr[h];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort Fp32ToFp16(float f) => BitConverter.HalfToUInt16Bits((Half)f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Bf16ToFp32(ushort b) => BitConverter.Int32BitsToSingle((int)b << 16);

    /// <summary>
    /// 8 FP16 values as FP32, exact for all values. .NET has no F16C intrinsic: the bits move to the FP32 position (exponent too small by 112), and a multiply
    /// by 2^112 corrects the exponent. A subnormal value costs about 40 cycles, but weights have few of them (<see cref="InterleavedMatVec.Halves"/> is for scales).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> Fp16ToFp32(ushort* p)
    {
        var h = Avx2.ConvertToVector256Int32((short*)p); // The copies of the sign bit do not pass the mask.
        var v = Avx.Multiply(Avx2.And(Avx2.ShiftLeftLogical(h, 13), Vector256.Create(0x8FFFE000u).AsInt32()).AsSingle(), Vector256.Create(0x77800000).AsSingle());
        var maxExponent = Vector256.Create(0x7C00); // Inf and NaN
        return Avx.Or(v, Avx2.And(Avx2.CompareEqual(Avx2.And(h, maxExponent), maxExponent), Vector256.Create(0x7F800000)).AsSingle());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> Bf16ToFp32(ushort* p) => Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(p), 16).AsSingle();

    /// <summary>Bit-exact AVX2 bulk FP32 -> FP16 conversion (fast-paths normal/zero floats at 8 lanes/iter, falls back to scalar Half for subnormal/overflow/Inf/NaN).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Fp32ToFp16Bulk(float* src, ushort* dst, int n)
    {
        var i = 0;
        if (Avx2.IsSupported && n >= 8)
        {
            var absMask = Vector256.Create(0x7FFFFFFFu);
            var signMask = Vector256.Create(0x80000000u);
            var minNorm = Vector256.Create(0x38800000u); // 2^-14
            var maxNorm = Vector256.Create(0x477FE000u); // largest finite normal before overflow to Inf
            var minSub = Vector256.Create(0x33000000u);  // below 2^-25 -> rounds to exact 0
            var expBias = Vector256.Create(0x38000000u);
            var roundConst = Vector256.Create(0x00000FFFu);
            var one = Vector256.Create(1u);
            var packShuf = Vector256.Create(
                (byte)0, 1, 4, 5, 8, 9, 12, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
                0, 1, 4, 5, 8, 9, 12, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80);

            for (; i <= n - 8; i += 8)
            {
                var u = Avx.LoadVector256((uint*)(src + i));
                var absU = Avx2.And(u, absMask);
                // Any lane in [minSub, minNorm) (subnormal) or >= maxNorm (overflow/Inf/NaN) triggers exact scalar fallback for this 8-lane chunk.
                // Unsigned compare via signed compare with bit-31 flipped (since absU < 0x80000000, signed compare IS unsigned compare!).
                var absI = absU.AsInt32();
                var isSmall = Avx2.CompareGreaterThan(minNorm.AsInt32(), absI);
                var isNotTiny = Avx2.CompareGreaterThan(absI, Avx2.Subtract(minSub.AsInt32(), one.AsInt32()));
                var isSub = Avx2.And(isSmall, isNotTiny);
                var isLarge = Avx2.CompareGreaterThan(absI, Avx2.Subtract(maxNorm.AsInt32(), one.AsInt32()));
                var anySpecial = Avx2.Or(isSub, isLarge);

                if (Avx.TestZ(anySpecial, anySpecial))
                {
                    var sign16 = Avx2.ShiftRightLogical(Avx2.And(u, signMask), 16);
                    var expMant = Avx2.Subtract(absU, expBias);
                    var rBias = Avx2.Add(roundConst, Avx2.And(Avx2.ShiftRightLogical(expMant, 13), one));
                    var norm16 = Avx2.ShiftRightLogical(Avx2.Add(expMant, rBias), 13);
                    // Zero out norm16 for tiny/zero lanes (where isSmall is all-1s)
                    var mag16 = Avx2.AndNot(isSmall.AsUInt32(), norm16);
                    var h32 = Avx2.Or(sign16, mag16);
                    var shuf = Avx2.Shuffle(h32.AsByte(), packShuf).AsUInt64();
                    var packed128 = Sse2.UnpackLow(shuf.GetLower(), Avx2.ExtractVector128(shuf, 1));
                    Sse2.Store((byte*)(dst + i), packed128.AsByte());
                }
                else
                {
                    for (var j = 0; j < 8; j++)
                        dst[i + j] = BitConverter.HalfToUInt16Bits((Half)src[i + j]);
                }
            }
        }
        for (; i < n; i++)
            dst[i] = BitConverter.HalfToUInt16Bits((Half)src[i]);
    }

    /// <summary>
    /// Fast FP16 -> FP32 decode of one KV row; <paramref name="n"/> must be a multiple of 16 and AVX2 must be available.
    /// .NET has no F16C intrinsic: the half bits move to the FP32 position (exponent too small by 112), and a multiply by 2^112 corrects the exponent.
    /// Exact for zero, subnormal and normal values; NaN gives NaN. The row must not contain Inf (see <see cref="SaturateFp16"/>), which would also give NaN.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void DecodeFp16Row(ushort* src, float* dst, int n)
    {
        var mask = Vector256.Create(0x8FFFE000u).AsInt32();
        var rebias = Vector256.Create(0x77800000u).AsSingle(); // 2^112
        var maxExponent = Vector256.Create(0x7C00);
        for (var i = 0; i < n; i += 16)
        {
            var a = Avx2.ConvertToVector256Int32((short*)(src + i));
            var b = Avx2.ConvertToVector256Int32((short*)(src + i + 8));
            var va = Avx.Multiply(Avx2.And(Avx2.ShiftLeftLogical(a, 13), mask).AsSingle(), rebias);
            var vb = Avx.Multiply(Avx2.And(Avx2.ShiftLeftLogical(b, 13), mask).AsSingle(), rebias);
            // All bits set is a NaN.
            Avx.Store(dst + i, Avx.Or(va, Avx2.CompareEqual(Avx2.And(a, maxExponent), maxExponent).AsSingle()));
            Avx.Store(dst + i + 8, Avx.Or(vb, Avx2.CompareEqual(Avx2.And(b, maxExponent), maxExponent).AsSingle()));
        }
    }

    /// <summary>Replace +Inf and -Inf in FP16 data with the largest finite value of the same sign. All other values, including NaN, stay unchanged.</summary>
    internal static void SaturateFp16(ushort* data, long n)
    {
        long i = 0;
        if (Avx2.IsSupported)
        {
            var magnitude = Vector256.Create((ushort)0x7FFF);
            var infinity = Vector256.Create((ushort)0x7C00);
            for (; i <= n - 16; i += 16)
            {
                var v = Avx.LoadVector256(data + i);
                var isInf = Avx2.CompareEqual(Avx2.And(v, magnitude), infinity); // 0xFFFF = -1
                Avx.Store(data + i, Avx2.Add(v, isInf));
            }
        }
        for (; i < n; i++)
            if ((data[i] & 0x7FFF) == 0x7C00) data[i]--;
    }

    /// <summary>Bit-exact AVX2 bulk FP16 -> FP32 conversion (fast-paths normal/zero floats at 8 lanes/iter with zero LUT traffic, falls back to LUT on subnormal/Inf/NaN).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Fp16ToFp32Bulk(ushort* src, float* dst, int n)
    {
        var fp16 = Fp16Ptr;
        var i = 0;
        if (Avx2.IsSupported && n >= 8)
        {
            var signMask = Vector256.Create(0x8000u);
            var magMask = Vector256.Create(0x7FFFu);
            var expMask = Vector256.Create(0x7C00u);
            var expBias = Vector256.Create(0x38000000u);
            var zero = Vector256<uint>.Zero;

            for (; i <= n - 8; i += 8)
            {
                var h = Avx2.ConvertToVector256Int32(Sse2.LoadVector128(src + i)).AsUInt32();
                var mag = Avx2.And(h, magMask);
                var exp = Avx2.And(h, expMask);
                var isZero = Avx2.CompareEqual(mag, zero);
                var isExpZero = Avx2.CompareEqual(exp, zero);
                var isSub = Avx2.AndNot(isZero, isExpZero);
                var isInfNan = Avx2.CompareEqual(exp, expMask);
                var anySpecial = Avx2.Or(isSub, isInfNan);

                if (Avx.TestZ(anySpecial, anySpecial))
                {
                    var sign = Avx2.ShiftLeftLogical(Avx2.And(h, signMask), 16);
                    var norm = Avx2.Add(Avx2.ShiftLeftLogical(mag, 13), expBias);
                    Avx.Store((uint*)(dst + i), Avx2.Or(sign, Avx2.AndNot(isZero, norm)));
                }
                else
                {
                    for (var j = 0; j < 8; j++)
                        dst[i + j] = fp16[src[i + j]];
                }
            }
        }
        for (; i < n; i++) dst[i] = fp16[src[i]];
    }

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
                Fp16ToFp32Bulk((ushort*)src, dst, k);
                return;
            case GgmlType.BF16:
            {
                var p = (ushort*)src;
                var i = 0;
                if (Avx2.IsSupported && k >= 16)
                {
                    for (; i <= k - 16; i += 16)
                    {
                        Avx.Store(dst + i, Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(Sse2.LoadVector128(p + i)), 16).AsSingle());
                        Avx.Store(dst + i + 8, Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(Sse2.LoadVector128(p + i + 8)), 16).AsSingle());
                    }
                }
                for (; i < k; i++) dst[i] = Bf16ToFp32(p[i]);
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
            case GgmlType.IQ4_NL:
            case GgmlType.IQ4_XS:
            case GgmlType.IQ3_S:
            case GgmlType.IQ3_XXS:
            case GgmlType.IQ2_S:
            case GgmlType.IQ2_XS:
            case GgmlType.IQ2_XXS:
                Codebook.Dequantize(type, src, dst, k);
                return;
            default:
                throw new NotSupportedException($"Dequantization not supported for GGML type {type}.");
        }
    }

    public static void DequantizeQ4_0(BlockQ4_0* x, float* y, int k)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        for (var i = 0; i < nb; i++)
        {
            var d = fp16[x[i].D];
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
        var fp16 = Fp16Ptr;
        for (var i = 0; i < nb; i++)
        {
            var d = fp16[x[i].D];
            var m = fp16[x[i].M];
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
        var fp16 = Fp16Ptr;
        for (var i = 0; i < nb; i++)
        {
            var d = fp16[x[i].D];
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
        var fp16 = Fp16Ptr;
        for (var i = 0; i < nb; i++)
        {
            var d = fp16[x[i].D];
            var m = fp16[x[i].M];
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

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void DequantizeQ8_0(BlockQ8_0* x, float* y, int k)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        if (Avx2.IsSupported)
        {
            for (var i = 0; i < nb; i++, x++, y += 32)
            {
                var vd = Vector256.Create(fp16[x->D]);
                var q01 = Sse2.LoadVector128(x->Qs);
                var q23 = Sse2.LoadVector128(x->Qs + 16);
                Avx.Store(y, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(q01)), vd));
                Avx.Store(y + 8, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(q01, 8))), vd));
                Avx.Store(y + 16, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(q23)), vd));
                Avx.Store(y + 24, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(q23, 8))), vd));
            }
            return;
        }
        for (var i = 0; i < nb; i++)
        {
            var d = fp16[x[i].D];
            var qs = x[i].Qs;
            var yo = y + i * 32;
            for (var j = 0; j < 32; j++)
                yo[j] = qs[j] * d;
        }
    }

    public static void DequantizeQ2_K(BlockQ2_K* x, float* y, int k)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        for (var i = 0; i < nb; i++)
        {
            var d = fp16[x[i].D];
            var min = fp16[x[i].Dmin];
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
        var fp16 = Fp16Ptr;
        const uint kmask1 = 0x03030303u;
        const uint kmask2 = 0x0f0f0f0fu;
        uint* aux = stackalloc uint[4];
        var scales = (sbyte*)aux;

        for (var i = 0; i < nb; i++)
        {
            var dAll = fp16[x[i].D];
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
        var fp16 = Fp16Ptr;
        for (var i = 0; i < nb; i++)
        {
            var q = x[i].Qs;
            var d = fp16[x[i].D];
            var min = fp16[x[i].Dmin];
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
        var fp16 = Fp16Ptr;
        for (var i = 0; i < nb; i++)
        {
            var ql = x[i].Qs;
            var qh = x[i].Qh;
            var d = fp16[x[i].D];
            var min = fp16[x[i].Dmin];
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
        if (Avx2.IsSupported)
        {
            DequantizeQ6_KAvx2(x, y, k);
            return;
        }
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        for (var i = 0; i < nb; i++)
        {
            var d = fp16[x[i].D];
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

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DequantizeQ6_KAvx2(BlockQ6_K* x, float* y, int k)
    {
        var fp16 = Fp16Ptr;
        var low = Vector256.Create((byte)0x0F);
        var high = Vector256.Create((byte)0x30);
        for (var nb = k / 256; nb > 0; nb--, x++)
        {
            var d = fp16[x->D];
            var ql = x->Ql;
            var qh = x->Qh;
            var sc = x->Scales;
            for (var n = 0; n < 2; n++, ql += 64, qh += 32, sc += 8, y += 128)
            {
                var a = Avx.LoadVector256(ql);
                var b = Avx.LoadVector256(ql + 32);
                var h = Avx.LoadVector256(qh).AsUInt16();
                StoreQ6(y, Avx2.Or(Avx2.And(a, low), Avx2.And(Avx2.ShiftLeftLogical(h, 4).AsByte(), high)), d * sc[0], d * sc[1]);
                StoreQ6(y + 32, Avx2.Or(Avx2.And(b, low), Avx2.And(Avx2.ShiftLeftLogical(h, 2).AsByte(), high)), d * sc[2], d * sc[3]);
                StoreQ6(y + 64, Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(a.AsUInt16(), 4).AsByte(), low), Avx2.And(h.AsByte(), high)), d * sc[4], d * sc[5]);
                StoreQ6(y + 96, Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(b.AsUInt16(), 4).AsByte(), low), Avx2.And(Avx2.ShiftRightLogical(h, 2).AsByte(), high)), d * sc[6], d * sc[7]);
            }
        }
    }

    /// <summary>y = scale * (q - 32) for 32 values. The second half has its own scale.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreQ6(float* y, Vector256<byte> q, float scale0, float scale1)
    {
        var offset = Vector256.Create(32);
        var (first, second) = (q.GetLower(), q.GetUpper());
        var (s0, s1) = (Vector256.Create(scale0), Vector256.Create(scale1));
        Avx.Store(y, Avx.Multiply(s0, Avx.ConvertToVector256Single(Avx2.Subtract(Avx2.ConvertToVector256Int32(first), offset))));
        Avx.Store(y + 8, Avx.Multiply(s0, Avx.ConvertToVector256Single(Avx2.Subtract(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(first, 8)), offset))));
        Avx.Store(y + 16, Avx.Multiply(s1, Avx.ConvertToVector256Single(Avx2.Subtract(Avx2.ConvertToVector256Int32(second), offset))));
        Avx.Store(y + 24, Avx.Multiply(s1, Avx.ConvertToVector256Single(Avx2.Subtract(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(second, 8)), offset))));
    }

    // -------------------------------------------------------------------------
    // Activation quantization (F32 -> Q8_0 / Q8_1 / Q8_K) for SIMD integer matvecs
    // -------------------------------------------------------------------------

    /// <summary>Quantize an F32 activation vector into Q8_0 blocks (32 elements/block).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeRowQ8_0(float* x, BlockQ8_0* y, int k)
    {
        var nb = k / 32;
        if (Avx2.IsSupported)
        {
            var signMask = Vector256.Create(0x7FFFFFFF).AsSingle();
            for (var i = 0; i < nb; i++)
            {
                var xb = x + i * 32;
                var v0 = Avx.LoadVector256(xb);
                var v1 = Avx.LoadVector256(xb + 8);
                var v2 = Avx.LoadVector256(xb + 16);
                var v3 = Avx.LoadVector256(xb + 24);
                var mv = Avx.Max(
                    Avx.Max(Avx.And(v0, signMask), Avx.And(v1, signMask)),
                    Avx.Max(Avx.And(v2, signMask), Avx.And(v3, signMask)));
                var m128 = Sse.Max(mv.GetLower(), Avx.ExtractVector128(mv, 1));
                m128 = Sse.Max(m128, Sse.MoveHighToLow(m128, m128));
                m128 = Sse.MaxScalar(m128, Sse.Shuffle(m128, m128, 0x55));
                var amax = m128.ToScalar();

                var d = amax / 127f;
                var id = d != 0f ? 127f / amax : 0f;
                y[i].D = Fp32ToFp16(d);

                var vid = Vector256.Create(id);
                var i0 = Avx.ConvertToVector256Int32(Avx.Multiply(v0, vid));
                var i1 = Avx.ConvertToVector256Int32(Avx.Multiply(v1, vid));
                var i2 = Avx.ConvertToVector256Int32(Avx.Multiply(v2, vid));
                var i3 = Avx.ConvertToVector256Int32(Avx.Multiply(v3, vid));
                var p01 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i0, i1).AsInt64(), 0b11_01_10_00).AsInt16();
                var p23 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i2, i3).AsInt64(), 0b11_01_10_00).AsInt16();
                var packed = Avx2.Permute4x64(Avx2.PackSignedSaturate(p01, p23).AsInt64(), 0b11_01_10_00).AsSByte();
                Avx.Store(y[i].Qs, packed);
            }
            return;
        }

        for (var i = 0; i < nb; i++)
        {
            var xb = x + i * 32;
            var amax = 0f;
            for (var j = 0; j < 32; j++)
            {
                var v = MathF.Abs(xb[j]);
                if (v > amax) amax = v;
            }
            var d = amax / 127f;
            var id = d != 0f ? 127f / amax : 0f;
            y[i].D = Fp32ToFp16(d);
            var qs = y[i].Qs;
            for (var j = 0; j < 32; j++)
                qs[j] = (sbyte)Math.Clamp((int)MathF.Round(xb[j] * id), -127, 127);
        }
    }

    /// <summary>Quantize an F32 activation vector into F32-scale Q8_1 blocks (32 elements/block) with precomputed S = D * sum(Qs).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void QuantizeRowQ8_1(float* x, BlockQ8_1* y, int k)
    {
        var nb = k / 32;
        if (Avx2.IsSupported)
        {
            var signMask = Vector256.Create(0x7FFFFFFF).AsSingle();
            var onesU8 = Vector256.Create((byte)1);
            var onesI16 = Vector256.Create((short)1);

            for (var i = 0; i < nb; i++, x += 32, y++)
            {
                var v0 = Avx.LoadVector256(x);
                var v1 = Avx.LoadVector256(x + 8);
                var v2 = Avx.LoadVector256(x + 16);
                var v3 = Avx.LoadVector256(x + 24);
                var mv = Avx.Max(
                    Avx.Max(Avx.And(v0, signMask), Avx.And(v1, signMask)),
                    Avx.Max(Avx.And(v2, signMask), Avx.And(v3, signMask)));
                var m128 = Sse.Max(mv.GetLower(), Avx.ExtractVector128(mv, 1));
                m128 = Sse.Max(m128, Sse.MoveHighToLow(m128, m128));
                m128 = Sse.MaxScalar(m128, Sse.Shuffle(m128, m128, 0x55));
                var amax = m128.ToScalar();

                var d = amax / 127f;
                var id = d != 0f ? 127f / amax : 0f;
                var vid = Vector256.Create(id);
                var i0 = Avx.ConvertToVector256Int32(Avx.Multiply(v0, vid));
                var i1 = Avx.ConvertToVector256Int32(Avx.Multiply(v1, vid));
                var i2 = Avx.ConvertToVector256Int32(Avx.Multiply(v2, vid));
                var i3 = Avx.ConvertToVector256Int32(Avx.Multiply(v3, vid));
                var p01 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i0, i1).AsInt64(), 0b11_01_10_00).AsInt16();
                var p23 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i2, i3).AsInt64(), 0b11_01_10_00).AsInt16();
                var packed = Avx2.Permute4x64(Avx2.PackSignedSaturate(p01, p23).AsInt64(), 0b11_01_10_00).AsSByte();
                Avx.Store(y->Qs, packed);

                var s32 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(onesU8, packed), onesI16);
                y->D = d;
                y->S = d * HorizontalSum256Int32(s32);
            }
            return;
        }

        for (var i = 0; i < nb; i++, x += 32, y++)
        {
            var amax = 0f;
            for (var j = 0; j < 32; j++)
            {
                var v = MathF.Abs(x[j]);
                if (v > amax) amax = v;
            }
            var d = amax / 127f;
            var id = d != 0f ? 127f / amax : 0f;
            var sum = 0;
            var qs = y->Qs;
            for (var j = 0; j < 32; j++)
            {
                var q = (sbyte)Math.Clamp((int)MathF.Round(x[j] * id), -127, 127);
                qs[j] = q;
                sum += q;
            }
            y->D = d;
            y->S = d * sum;
        }
    }

    /// <summary>AVX2-vectorized quantization of F32 activations into Q8_K super-blocks (256 elements/block) with 16-element sub-block sums.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeRowQ8_K(float* x, BlockQ8_K* y, int k)
    {
        var nb = k / 256;
        if (Avx2.IsSupported)
        {
            var absMask = Vector256.Create(0x7FFFFFFF).AsSingle();
            var onesU8 = Vector256.Create((byte)1);
            var onesI16 = Vector256.Create((short)1);

            for (var i = 0; i < nb; i++, x += 256, y++)
            {
                // Find signed value with maximum absolute magnitude across 256 floats using 4-way unrolled AVX2.
                var vMaxAbs = Vector256<float>.Zero;
                var vMaxVal = Vector256<float>.Zero;
                for (var j = 0; j < 256; j += 32)
                {
                    var a0 = Avx.LoadVector256(x + j);
                    var a1 = Avx.LoadVector256(x + j + 8);
                    var a2 = Avx.LoadVector256(x + j + 16);
                    var a3 = Avx.LoadVector256(x + j + 24);
                    var aa0 = Avx.And(a0, absMask);
                    var aa1 = Avx.And(a1, absMask);
                    var aa2 = Avx.And(a2, absMask);
                    var aa3 = Avx.And(a3, absMask);

                    var gt01 = Avx.CompareGreaterThan(aa1, aa0);
                    var mA01 = Avx.Max(aa0, aa1);
                    var mV01 = Avx.BlendVariable(a0, a1, gt01);

                    var gt23 = Avx.CompareGreaterThan(aa3, aa2);
                    var mA23 = Avx.Max(aa2, aa3);
                    var mV23 = Avx.BlendVariable(a2, a3, gt23);

                    var gt03 = Avx.CompareGreaterThan(mA23, mA01);
                    var mA = Avx.Max(mA01, mA23);
                    var mV = Avx.BlendVariable(mV01, mV23, gt03);

                    var gt = Avx.CompareGreaterThan(mA, vMaxAbs);
                    vMaxAbs = Avx.Max(mA, vMaxAbs);
                    vMaxVal = Avx.BlendVariable(vMaxVal, mV, gt);
                }

                // Reduce 8 lanes to single signed max matching largest abs.
                var loA = vMaxAbs.GetLower();
                var hiA = Avx.ExtractVector128(vMaxAbs, 1);
                var loV = vMaxVal.GetLower();
                var hiV = Avx.ExtractVector128(vMaxVal, 1);
                var gtH = Sse.CompareGreaterThan(hiA, loA);
                var m128A = Sse.Max(loA, hiA);
                var m128V = Sse41.BlendVariable(loV, hiV, gtH);

                var shA = Sse.MoveHighToLow(m128A, m128A);
                var shV = Sse.MoveHighToLow(m128V, m128V);
                gtH = Sse.CompareGreaterThan(shA, m128A);
                m128A = Sse.Max(m128A, shA);
                m128V = Sse41.BlendVariable(m128V, shV, gtH);

                shA = Sse.Shuffle(m128A, m128A, 0x55);
                shV = Sse.Shuffle(m128V, m128V, 0x55);
                gtH = Sse.CompareGreaterThan(shA, m128A);
                var amax = Sse.MaxScalar(m128A, shA).ToScalar();
                var max = Sse41.BlendVariable(m128V, shV, gtH).ToScalar();

                if (amax == 0f)
                {
                    y->D = 0f;
                    new Span<sbyte>(y->Qs, 256).Clear();
                    new Span<short>(y->Bsums, 16).Clear();
                    continue;
                }

                var iscale = -127f / max;
                y->D = 1f / iscale;
                var vIscale = Vector256.Create(iscale);
                var qs = y->Qs;
                var bsums = y->Bsums;

                // Quantize 32 floats at a time -> 32 sbytes + two 16-element bsums.
                for (var j = 0; j < 8; j++)
                {
                    var off = j * 32;
                    var i0 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(x + off), vIscale));
                    var i1 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(x + off + 8), vIscale));
                    var i2 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(x + off + 16), vIscale));
                    var i3 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(x + off + 24), vIscale));

                    var p01 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i0, i1).AsInt64(), 0b11_01_10_00).AsInt16();
                    var p23 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i2, i3).AsInt64(), 0b11_01_10_00).AsInt16();
                    var packed = Avx2.Permute4x64(Avx2.PackSignedSaturate(p01, p23).AsInt64(), 0b11_01_10_00).AsSByte();
                    Avx.Store(qs + off, packed);

                    var s32 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(onesU8, packed), onesI16);
                    var sLo = s32.GetLower();
                    sLo = Sse2.Add(sLo, Sse2.Shuffle(sLo, 0b01_00_11_10));
                    sLo = Sse2.Add(sLo, Sse2.Shuffle(sLo, 0b00_00_00_01));
                    var sHi = Avx2.ExtractVector128(s32, 1);
                    sHi = Sse2.Add(sHi, Sse2.Shuffle(sHi, 0b01_00_11_10));
                    sHi = Sse2.Add(sHi, Sse2.Shuffle(sHi, 0b00_00_00_01));
                    bsums[2 * j] = (short)sLo.ToScalar();
                    bsums[2 * j + 1] = (short)sHi.ToScalar();
                }
            }
            return;
        }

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
        var s = Sse.Add(v.GetLower(), Avx.ExtractVector128(v, 1));
        s = Sse.Add(s, Sse.MoveHighToLow(s, s));
        s = Sse.AddScalar(s, Sse.Shuffle(s, s, 0x55));
        return s.ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int HorizontalSum256Int32(Vector256<int> v)
    {
        var s = Sse2.Add(v.GetLower(), Avx2.ExtractVector128(v, 1));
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

    /// <summary>4x-unrolled AVX2+FMA BF16 × F32 dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotBF16(ushort* a, float* b, int n)
    {
        var i = 0;
        var sum = 0f;
        if (Avx2.IsSupported && Fma.IsSupported && n >= 32)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;
            for (; i <= n - 32; i += 32)
            {
                acc0 = Fma.MultiplyAdd(Bf16ToFp32(a + i), Avx.LoadVector256(b + i), acc0);
                acc1 = Fma.MultiplyAdd(Bf16ToFp32(a + i + 8), Avx.LoadVector256(b + i + 8), acc1);
                acc2 = Fma.MultiplyAdd(Bf16ToFp32(a + i + 16), Avx.LoadVector256(b + i + 16), acc2);
                acc3 = Fma.MultiplyAdd(Bf16ToFp32(a + i + 24), Avx.LoadVector256(b + i + 24), acc3);
            }
            sum = HorizontalSum256(Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3)));
        }
        for (; i < n; i++) sum += Bf16ToFp32(a[i]) * b[i];
        return sum;
    }

    /// <summary>4x-unrolled AVX2+FMA FP16 × F32 dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotF16(ushort* a, float* b, int n)
    {
        var i = 0;
        var sum = 0f;
        if (Avx2.IsSupported && Fma.IsSupported && n >= 32)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;
            for (; i <= n - 32; i += 32)
            {
                acc0 = Fma.MultiplyAdd(Fp16ToFp32(a + i), Avx.LoadVector256(b + i), acc0);
                acc1 = Fma.MultiplyAdd(Fp16ToFp32(a + i + 8), Avx.LoadVector256(b + i + 8), acc1);
                acc2 = Fma.MultiplyAdd(Fp16ToFp32(a + i + 16), Avx.LoadVector256(b + i + 16), acc2);
                acc3 = Fma.MultiplyAdd(Fp16ToFp32(a + i + 24), Avx.LoadVector256(b + i + 24), acc3);
            }
            sum = HorizontalSum256(Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3)));
        }
        for (; i < n; i++) sum += Fp16Ptr[a[i]] * b[i];
        return sum;
    }

    // -------------------------------------------------------------------------
    // Public Q8_0 / Q4_0 / Q5_0 single-row kernels (pointer-increment + 2x ILP)
    // -------------------------------------------------------------------------

    /// <summary>AVX2 integer Q8_0 × Q8_0 dot product using 2x-unrolled vpmaddubsw + vpmaddwd.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ8_0_Q8_0(BlockQ8_0* x, BlockQ8_0* y, int k)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var ones = Vector256.Create((short)1);
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var i = 0;
            for (; i <= nb - 2; i += 2, x += 2, y += 2)
            {
                var vx0 = Avx.LoadVector256(x[0].Qs);
                var vy0 = Avx.LoadVector256(y[0].Qs);
                var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(vx0), Avx2.Sign(vy0, vx0)), ones);
                var d0 = fp16[x[0].D] * fp16[y[0].D];
                acc0 = Fma.MultiplyAdd(Vector256.Create(d0), Avx.ConvertToVector256Single(p0), acc0);

                var vx1 = Avx.LoadVector256(x[1].Qs);
                var vy1 = Avx.LoadVector256(y[1].Qs);
                var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(vx1), Avx2.Sign(vy1, vx1)), ones);
                var d1 = fp16[x[1].D] * fp16[y[1].D];
                acc1 = Fma.MultiplyAdd(Vector256.Create(d1), Avx.ConvertToVector256Single(p1), acc1);
            }
            var acc = Avx.Add(acc0, acc1);
            for (; i < nb; i++, x++, y++)
            {
                var vx = Avx.LoadVector256(x->Qs);
                var vy = Avx.LoadVector256(y->Qs);
                var p = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(vx), Avx2.Sign(vy, vx)), ones);
                acc = Fma.MultiplyAdd(Vector256.Create(fp16[x->D] * fp16[y->D]), Avx.ConvertToVector256Single(p), acc);
            }
            return HorizontalSum256(acc);
        }

        var sum = 0f;
        for (var i = 0; i < nb; i++)
        {
            var isum = 0;
            var xq = x[i].Qs;
            var yq = y[i].Qs;
            for (var j = 0; j < 32; j++) isum += xq[j] * yq[j];
            sum += isum * (fp16[x[i].D] * fp16[y[i].D]);
        }
        return sum;
    }

    /// <summary>AVX2 integer Q4_0 × Q8_0 dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ4_0_Q8_0(BlockQ4_0* x, BlockQ8_0* y, int k)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var sub8 = Vector256.Create((sbyte)8);
            var ones = Vector256.Create((short)1);
            var acc = Vector256<float>.Zero;

            for (var i = 0; i < nb; i++, x++, y++)
            {
                var q128 = Sse2.LoadVector128(x->Qs);
                var qHi = Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte();
                var qSigned = Avx2.Subtract(Avx2.And(Vector256.Create(q128, qHi), mask0F).AsSByte(), sub8);
                var vy = Avx.LoadVector256(y->Qs);
                var prod32 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(qSigned), Avx2.Sign(vy, qSigned)), ones);
                acc = Fma.MultiplyAdd(Vector256.Create(fp16[x->D] * fp16[y->D]), Avx.ConvertToVector256Single(prod32), acc);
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
            sum += isum * (fp16[x[i].D] * fp16[y[i].D]);
        }
        return sum;
    }

    /// <summary>AVX2 integer Q5_0 × Q8_0 dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ5_0_Q8_0(BlockQ5_0* x, BlockQ8_0* y, int k)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        if (Avx2.IsSupported && Fma.IsSupported)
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

            for (var i = 0; i < nb; i++, x++, y++)
            {
                var q128 = Sse2.LoadVector128(x->Qs);
                var qHi = Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte();
                var qLow4 = Avx2.And(Vector256.Create(q128, qHi), mask0F);

                var qhBroadcast = Vector256.Create(Unsafe.ReadUnaligned<int>(x->Qh)).AsByte();
                var hBit16 = Avx2.And(Avx2.CompareEqual(Avx2.And(Avx2.Shuffle(qhBroadcast, byteShuffle), bitMask), bitMask), sixteen);

                var q5 = Avx2.Subtract(Avx2.Or(qLow4, hBit16).AsSByte(), sub16);
                var vy = Avx.LoadVector256(y->Qs);

                var prod32 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(q5), Avx2.Sign(vy, q5)), ones);
                acc = Fma.MultiplyAdd(Vector256.Create(fp16[x->D] * fp16[y->D]), Avx.ConvertToVector256Single(prod32), acc);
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
            sum += isum * (fp16[x[i].D] * fp16[y[i].D]);
        }
        return sum;
    }

    // -------------------------------------------------------------------------
    // High-throughput Q8_1 (F32 scale + precomputed sum) Single-Row & 4-Row Kernels!
    // -------------------------------------------------------------------------

    /// <summary>Zero-Abs/Sign AVX2 Q5_0 × Q8_1 dot product: dot = sum(d_w * d_x * (u5 . q8) - 16 * d_w * s_x).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float VecDotQ5_0_Q8_1(BlockQ5_0* x, BlockQ8_1* y, int k)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        if (Avx2.IsSupported && Fma.IsSupported)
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
            var ones = Vector256.Create((short)1);
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var bias0 = 0f;
            var bias1 = 0f;

            var i = 0;
            for (; i <= nb - 2; i += 2, x += 2, y += 2)
            {
                // Block 0
                var q128_0 = Sse2.LoadVector128(x[0].Qs);
                var qLow0 = Avx2.And(Vector256.Create(q128_0, Sse2.ShiftRightLogical(q128_0.AsUInt16(), 4).AsByte()), mask0F);
                var h0 = Avx2.And(Avx2.CompareEqual(Avx2.And(Avx2.Shuffle(Vector256.Create(Unsafe.ReadUnaligned<int>(x[0].Qh)).AsByte(), byteShuffle), bitMask), bitMask), sixteen);
                var u5_0 = Avx2.Or(qLow0, h0);
                var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5_0, Avx.LoadVector256(y[0].Qs)), ones);
                var dw0 = fp16[x[0].D];
                acc0 = Fma.MultiplyAdd(Vector256.Create(dw0 * y[0].D), Avx.ConvertToVector256Single(p0), acc0);
                bias0 = MathF.FusedMultiplyAdd(dw0, y[0].S, bias0);

                // Block 1
                var q128_1 = Sse2.LoadVector128(x[1].Qs);
                var qLow1 = Avx2.And(Vector256.Create(q128_1, Sse2.ShiftRightLogical(q128_1.AsUInt16(), 4).AsByte()), mask0F);
                var h1 = Avx2.And(Avx2.CompareEqual(Avx2.And(Avx2.Shuffle(Vector256.Create(Unsafe.ReadUnaligned<int>(x[1].Qh)).AsByte(), byteShuffle), bitMask), bitMask), sixteen);
                var u5_1 = Avx2.Or(qLow1, h1);
                var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5_1, Avx.LoadVector256(y[1].Qs)), ones);
                var dw1 = fp16[x[1].D];
                acc1 = Fma.MultiplyAdd(Vector256.Create(dw1 * y[1].D), Avx.ConvertToVector256Single(p1), acc1);
                bias1 = MathF.FusedMultiplyAdd(dw1, y[1].S, bias1);
            }
            var acc = Avx.Add(acc0, acc1);
            var bias = bias0 + bias1;
            for (; i < nb; i++, x++, y++)
            {
                var q128 = Sse2.LoadVector128(x->Qs);
                var qLow = Avx2.And(Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()), mask0F);
                var h = Avx2.And(Avx2.CompareEqual(Avx2.And(Avx2.Shuffle(Vector256.Create(Unsafe.ReadUnaligned<int>(x->Qh)).AsByte(), byteShuffle), bitMask), bitMask), sixteen);
                var u5 = Avx2.Or(qLow, h);
                var p = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(y->Qs)), ones);
                var dw = fp16[x->D];
                acc = Fma.MultiplyAdd(Vector256.Create(dw * y->D), Avx.ConvertToVector256Single(p), acc);
                bias = MathF.FusedMultiplyAdd(dw, y->S, bias);
            }
            return HorizontalSum256(acc) - 16f * bias;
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
                isum += (int)((b & 0x0Fu) | xh0) * yq[j] + (int)(((uint)b >> 4) | xh1) * yq[j + 16];
            }
            var dw = fp16[x[i].D];
            sum += dw * (isum * y[i].D - 16f * y[i].S);
        }
        return sum;
    }

    /// <summary>4-row ILP AVX2 Q5_0 × Q8_1 MatVec micro-kernel: shares Q8_1 load across 4 weight rows with zero Abs/Sign.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatVec4RowsQ5_0_Q8_1(byte* w0, long rowBytes, BlockQ8_1* y, int k, float* dst, long pf = 0)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        var x0 = (BlockQ5_0*)w0;
        var x1 = (BlockQ5_0*)(w0 + rowBytes);
        var x2 = (BlockQ5_0*)(w0 + rowBytes * 2);
        var x3 = (BlockQ5_0*)(w0 + rowBytes * 3);

        if (Avx2.IsSupported && Fma.IsSupported)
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
            var ones = Vector256.Create((short)1);

            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;
            var bias4 = Vector128<float>.Zero;

            for (var i = 0; i < nb; i++, x0++, x1++, x2++, x3++, y++)
            {
                Sse.Prefetch0((byte*)x0 + pf);
                Sse.Prefetch0((byte*)x1 + pf);
                Sse.Prefetch0((byte*)x2 + pf);
                Sse.Prefetch0((byte*)x3 + pf);
                var vy = Avx.LoadVector256(y->Qs);

                // Row 0
                var dw0 = fp16[x0->D];
                var dw4 = Vector128.CreateScalarUnsafe(dw0);
                {
                    var q128 = Sse2.LoadVector128(x0->Qs);
                    var qLow = Avx2.And(Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()), mask0F);
                    var h = Avx2.And(Avx2.CompareEqual(Avx2.And(Avx2.Shuffle(Vector256.Create(Unsafe.ReadUnaligned<int>(x0->Qh)).AsByte(), byteShuffle), bitMask), bitMask), sixteen);
                    var p = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Or(qLow, h), vy), ones);
                    acc0 = Fma.MultiplyAdd(Vector256.Create(dw0 * y->D), Avx.ConvertToVector256Single(p), acc0);
                }
                // Row 1
                var dw1 = fp16[x1->D];
                dw4 = Sse41.Insert(dw4, Vector128.CreateScalarUnsafe(dw1), 0x10);
                {
                    var q128 = Sse2.LoadVector128(x1->Qs);
                    var qLow = Avx2.And(Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()), mask0F);
                    var h = Avx2.And(Avx2.CompareEqual(Avx2.And(Avx2.Shuffle(Vector256.Create(Unsafe.ReadUnaligned<int>(x1->Qh)).AsByte(), byteShuffle), bitMask), bitMask), sixteen);
                    var p = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Or(qLow, h), vy), ones);
                    acc1 = Fma.MultiplyAdd(Vector256.Create(dw1 * y->D), Avx.ConvertToVector256Single(p), acc1);
                }
                // Row 2
                var dw2 = fp16[x2->D];
                dw4 = Sse41.Insert(dw4, Vector128.CreateScalarUnsafe(dw2), 0x20);
                {
                    var q128 = Sse2.LoadVector128(x2->Qs);
                    var qLow = Avx2.And(Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()), mask0F);
                    var h = Avx2.And(Avx2.CompareEqual(Avx2.And(Avx2.Shuffle(Vector256.Create(Unsafe.ReadUnaligned<int>(x2->Qh)).AsByte(), byteShuffle), bitMask), bitMask), sixteen);
                    var p = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Or(qLow, h), vy), ones);
                    acc2 = Fma.MultiplyAdd(Vector256.Create(dw2 * y->D), Avx.ConvertToVector256Single(p), acc2);
                }
                // Row 3
                var dw3 = fp16[x3->D];
                dw4 = Sse41.Insert(dw4, Vector128.CreateScalarUnsafe(dw3), 0x30);
                {
                    var q128 = Sse2.LoadVector128(x3->Qs);
                    var qLow = Avx2.And(Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()), mask0F);
                    var h = Avx2.And(Avx2.CompareEqual(Avx2.And(Avx2.Shuffle(Vector256.Create(Unsafe.ReadUnaligned<int>(x3->Qh)).AsByte(), byteShuffle), bitMask), bitMask), sixteen);
                    var p = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Or(qLow, h), vy), ones);
                    acc3 = Fma.MultiplyAdd(Vector256.Create(dw3 * y->D), Avx.ConvertToVector256Single(p), acc3);
                }
                bias4 = Fma.MultiplyAdd(dw4, Vector128.Create(y->S), bias4);
            }

            bias4 = Sse.Multiply(bias4, Vector128.Create(16f));
            dst[0] = HorizontalSum256(acc0) - bias4.GetElement(0);
            dst[1] = HorizontalSum256(acc1) - bias4.GetElement(1);
            dst[2] = HorizontalSum256(acc2) - bias4.GetElement(2);
            dst[3] = HorizontalSum256(acc3) - bias4.GetElement(3);
            return;
        }

        dst[0] = VecDotQ5_0_Q8_1(x0, y, k);
        dst[1] = VecDotQ5_0_Q8_1(x1, y, k);
        dst[2] = VecDotQ5_0_Q8_1(x2, y, k);
        dst[3] = VecDotQ5_0_Q8_1(x3, y, k);
    }

    /// <summary>Zero-Abs/Sign AVX2 Q4_0 × Q8_1 dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float VecDotQ4_0_Q8_1(BlockQ4_0* x, BlockQ8_1* y, int k)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var ones = Vector256.Create((short)1);
            var acc = Vector256<float>.Zero;
            var bias = 0f;

            for (var i = 0; i < nb; i++, x++, y++)
            {
                var q128 = Sse2.LoadVector128(x->Qs);
                var u4 = Avx2.And(Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()), mask0F);
                var p = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(y->Qs)), ones);
                var dw = fp16[x->D];
                acc = Fma.MultiplyAdd(Vector256.Create(dw * y->D), Avx.ConvertToVector256Single(p), acc);
                bias = MathF.FusedMultiplyAdd(dw, y->S, bias);
            }
            return HorizontalSum256(acc) - 8f * bias;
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
                isum += (b & 0x0F) * yq[j] + (b >> 4) * yq[j + 16];
            }
            var dw = fp16[x[i].D];
            sum += dw * (isum * y[i].D - 8f * y[i].S);
        }
        return sum;
    }

    /// <summary>4-row ILP AVX2 Q4_0 × Q8_1 MatVec micro-kernel.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatVec4RowsQ4_0_Q8_1(byte* w0, long rowBytes, BlockQ8_1* y, int k, float* dst, long pf = 0)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        var x0 = (BlockQ4_0*)w0;
        var x1 = (BlockQ4_0*)(w0 + rowBytes);
        var x2 = (BlockQ4_0*)(w0 + rowBytes * 2);
        var x3 = (BlockQ4_0*)(w0 + rowBytes * 3);

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var ones = Vector256.Create((short)1);
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;
            var bias4 = Vector128<float>.Zero;

            for (var i = 0; i < nb; i++, x0++, x1++, x2++, x3++, y++)
            {
                Sse.Prefetch0((byte*)x0 + pf);
                Sse.Prefetch0((byte*)x1 + pf);
                Sse.Prefetch0((byte*)x2 + pf);
                Sse.Prefetch0((byte*)x3 + pf);
                var vy = Avx.LoadVector256(y->Qs);
                var dy = y->D;

                var q0 = Sse2.LoadVector128(x0->Qs);
                var u0 = Avx2.And(Vector256.Create(q0, Sse2.ShiftRightLogical(q0.AsUInt16(), 4).AsByte()), mask0F);
                var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u0, vy), ones);
                var d0 = fp16[x0->D];
                var dw4 = Vector128.CreateScalarUnsafe(d0);
                acc0 = Fma.MultiplyAdd(Vector256.Create(d0 * dy), Avx.ConvertToVector256Single(p0), acc0);

                var q1 = Sse2.LoadVector128(x1->Qs);
                var u1 = Avx2.And(Vector256.Create(q1, Sse2.ShiftRightLogical(q1.AsUInt16(), 4).AsByte()), mask0F);
                var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u1, vy), ones);
                var d1 = fp16[x1->D];
                dw4 = Sse41.Insert(dw4, Vector128.CreateScalarUnsafe(d1), 0x10);
                acc1 = Fma.MultiplyAdd(Vector256.Create(d1 * dy), Avx.ConvertToVector256Single(p1), acc1);

                var q2 = Sse2.LoadVector128(x2->Qs);
                var u2 = Avx2.And(Vector256.Create(q2, Sse2.ShiftRightLogical(q2.AsUInt16(), 4).AsByte()), mask0F);
                var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u2, vy), ones);
                var d2 = fp16[x2->D];
                dw4 = Sse41.Insert(dw4, Vector128.CreateScalarUnsafe(d2), 0x20);
                acc2 = Fma.MultiplyAdd(Vector256.Create(d2 * dy), Avx.ConvertToVector256Single(p2), acc2);

                var q3 = Sse2.LoadVector128(x3->Qs);
                var u3 = Avx2.And(Vector256.Create(q3, Sse2.ShiftRightLogical(q3.AsUInt16(), 4).AsByte()), mask0F);
                var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u3, vy), ones);
                var d3 = fp16[x3->D];
                dw4 = Sse41.Insert(dw4, Vector128.CreateScalarUnsafe(d3), 0x30);
                acc3 = Fma.MultiplyAdd(Vector256.Create(d3 * dy), Avx.ConvertToVector256Single(p3), acc3);

                bias4 = Fma.MultiplyAdd(dw4, Vector128.Create(y->S), bias4);
            }

            bias4 = Sse.Multiply(bias4, Vector128.Create(8f));
            dst[0] = HorizontalSum256(acc0) - bias4.GetElement(0);
            dst[1] = HorizontalSum256(acc1) - bias4.GetElement(1);
            dst[2] = HorizontalSum256(acc2) - bias4.GetElement(2);
            dst[3] = HorizontalSum256(acc3) - bias4.GetElement(3);
            return;
        }

        dst[0] = VecDotQ4_0_Q8_1(x0, y, k);
        dst[1] = VecDotQ4_0_Q8_1(x1, y, k);
        dst[2] = VecDotQ4_0_Q8_1(x2, y, k);
        dst[3] = VecDotQ4_0_Q8_1(x3, y, k);
    }

    /// <summary>AVX2 Q8_0 × Q8_1 dot product (F32 activation scale, 2x unrolled ILP).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float VecDotQ8_0_Q8_1(BlockQ8_0* x, BlockQ8_1* y, int k)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var ones = Vector256.Create((short)1);
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var i = 0;
            for (; i <= nb - 2; i += 2, x += 2, y += 2)
            {
                var vx0 = Avx.LoadVector256(x[0].Qs);
                var vy0 = Avx.LoadVector256(y[0].Qs);
                var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(vx0), Avx2.Sign(vy0, vx0)), ones);
                acc0 = Fma.MultiplyAdd(Vector256.Create(fp16[x[0].D] * y[0].D), Avx.ConvertToVector256Single(p0), acc0);

                var vx1 = Avx.LoadVector256(x[1].Qs);
                var vy1 = Avx.LoadVector256(y[1].Qs);
                var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(vx1), Avx2.Sign(vy1, vx1)), ones);
                acc1 = Fma.MultiplyAdd(Vector256.Create(fp16[x[1].D] * y[1].D), Avx.ConvertToVector256Single(p1), acc1);
            }
            var acc = Avx.Add(acc0, acc1);
            for (; i < nb; i++, x++, y++)
            {
                var vx = Avx.LoadVector256(x->Qs);
                var vy = Avx.LoadVector256(y->Qs);
                var p = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(vx), Avx2.Sign(vy, vx)), ones);
                acc = Fma.MultiplyAdd(Vector256.Create(fp16[x->D] * y->D), Avx.ConvertToVector256Single(p), acc);
            }
            return HorizontalSum256(acc);
        }

        var sum = 0f;
        for (var i = 0; i < nb; i++)
        {
            var isum = 0;
            var xq = x[i].Qs;
            var yq = y[i].Qs;
            for (var j = 0; j < 32; j++) isum += xq[j] * yq[j];
            sum += isum * (fp16[x[i].D] * y[i].D);
        }
        return sum;
    }

    /// <summary>4-row ILP AVX2 Q8_0 × Q8_1 MatVec micro-kernel (huge win on tied Q8_0 LM head!).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatVec4RowsQ8_0_Q8_1(byte* w0, long rowBytes, BlockQ8_1* y, int k, float* dst, long pf = 0)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        var x0 = (BlockQ8_0*)w0;
        var x1 = (BlockQ8_0*)(w0 + rowBytes);
        var x2 = (BlockQ8_0*)(w0 + rowBytes * 2);
        var x3 = (BlockQ8_0*)(w0 + rowBytes * 3);

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var ones = Vector256.Create((short)1);
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;

            for (var i = 0; i < nb; i++, x0++, x1++, x2++, x3++, y++)
            {
                Sse.Prefetch0((byte*)x0 + pf);
                Sse.Prefetch0((byte*)x1 + pf);
                Sse.Prefetch0((byte*)x2 + pf);
                Sse.Prefetch0((byte*)x3 + pf);
                var vy = Avx.LoadVector256(y->Qs);
                var dy = y->D;

                var vx0 = Avx.LoadVector256(x0->Qs);
                var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(vx0), Avx2.Sign(vy, vx0)), ones);
                acc0 = Fma.MultiplyAdd(Vector256.Create(fp16[x0->D] * dy), Avx.ConvertToVector256Single(p0), acc0);

                var vx1 = Avx.LoadVector256(x1->Qs);
                var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(vx1), Avx2.Sign(vy, vx1)), ones);
                acc1 = Fma.MultiplyAdd(Vector256.Create(fp16[x1->D] * dy), Avx.ConvertToVector256Single(p1), acc1);

                var vx2 = Avx.LoadVector256(x2->Qs);
                var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(vx2), Avx2.Sign(vy, vx2)), ones);
                acc2 = Fma.MultiplyAdd(Vector256.Create(fp16[x2->D] * dy), Avx.ConvertToVector256Single(p2), acc2);

                var vx3 = Avx.LoadVector256(x3->Qs);
                var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(vx3), Avx2.Sign(vy, vx3)), ones);
                acc3 = Fma.MultiplyAdd(Vector256.Create(fp16[x3->D] * dy), Avx.ConvertToVector256Single(p3), acc3);
            }

            dst[0] = HorizontalSum256(acc0);
            dst[1] = HorizontalSum256(acc1);
            dst[2] = HorizontalSum256(acc2);
            dst[3] = HorizontalSum256(acc3);
            return;
        }

        dst[0] = VecDotQ8_0_Q8_1(x0, y, k);
        dst[1] = VecDotQ8_0_Q8_1(x1, y, k);
        dst[2] = VecDotQ8_0_Q8_1(x2, y, k);
        dst[3] = VecDotQ8_0_Q8_1(x3, y, k);
    }

    // -------------------------------------------------------------------------
    // Branchless Zero-Inner-HSum K-Quant AVX2/FMA Kernels (Q4_K, Q5_K, Q6_K)
    // -------------------------------------------------------------------------

    /// <summary>Branchless AVX2+FMA Q4_K × Q8_K dot product with direct vpmaddwd scaling (zero inner horizontal sums!).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ4_K_Q8_K(BlockQ4_K* x, BlockQ8_K* y, int k)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var acc = Vector256<float>.Zero;

            for (var i = 0; i < nb; i++, x++, y++)
            {
                var yd = y->D;
                var d = yd * fp16[x->D];
                var dmin = yd * fp16[x->Dmin];

                // Branchless 3-word unpack of all 8 6-bit scales and 8 6-bit mins.
                var ut0 = Unsafe.ReadUnaligned<uint>(x->Scales);
                var ut1 = Unsafe.ReadUnaligned<uint>(x->Scales + 4);
                var ut2 = Unsafe.ReadUnaligned<uint>(x->Scales + 8);
                var sLo4 = ut0 & 0x3F3F3F3Fu;
                var mLo4 = ut1 & 0x3F3F3F3Fu;
                var sHi4 = (ut2 & 0x0F0F0F0Fu) | ((ut0 & 0xC0C0C0C0u) >> 2);
                var mHi4 = ((ut2 >> 4) & 0x0F0F0F0Fu) | ((ut1 & 0xC0C0C0C0u) >> 2);

                // Vectorized min * bsums folded immediately into acc (frees YMM reg before main dot loop!)
                var mVec8 = Sse41.ConvertToVector128Int16(Vector128.CreateScalarUnsafe((ulong)mLo4 | ((ulong)mHi4 << 32)).AsByte());
                var mDup16 = Vector256.Create(Sse2.UnpackLow(mVec8, mVec8), Sse2.UnpackHigh(mVec8, mVec8));
                var minI = Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y->Bsums), mDup16);
                acc = Fma.MultiplyAddNegated(Vector256.Create(dmin), Avx.ConvertToVector256Single(minI), acc);

                var q4 = x->Qs;
                var q8 = y->Qs;

                // Unrolled j=0..3 with direct vpmaddwd(prod16, scale16) -> zero inner horizontal reductions!
                var qb0 = Avx.LoadVector256(q4);
                var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(qb0, mask0F), Avx.LoadVector256(q8)), Vector256.Create((short)(sLo4 & 0xFF)));
                var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(qb0.AsUInt16(), 4).AsByte(), mask0F), Avx.LoadVector256(q8 + 32)), Vector256.Create((short)((sLo4 >> 8) & 0xFF)));
                var sumi = Avx2.Add(p0, p1);

                var qb1 = Avx.LoadVector256(q4 + 32);
                var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(qb1, mask0F), Avx.LoadVector256(q8 + 64)), Vector256.Create((short)((sLo4 >> 16) & 0xFF)));
                var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(qb1.AsUInt16(), 4).AsByte(), mask0F), Avx.LoadVector256(q8 + 96)), Vector256.Create((short)(sLo4 >> 24)));
                sumi = Avx2.Add(sumi, Avx2.Add(p2, p3));

                var qb2 = Avx.LoadVector256(q4 + 64);
                var p4 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(qb2, mask0F), Avx.LoadVector256(q8 + 128)), Vector256.Create((short)(sHi4 & 0xFF)));
                var p5 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(qb2.AsUInt16(), 4).AsByte(), mask0F), Avx.LoadVector256(q8 + 160)), Vector256.Create((short)((sHi4 >> 8) & 0xFF)));
                sumi = Avx2.Add(sumi, Avx2.Add(p4, p5));

                var qb3 = Avx.LoadVector256(q4 + 96);
                var p6 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(qb3, mask0F), Avx.LoadVector256(q8 + 192)), Vector256.Create((short)((sHi4 >> 16) & 0xFF)));
                var p7 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(qb3.AsUInt16(), 4).AsByte(), mask0F), Avx.LoadVector256(q8 + 224)), Vector256.Create((short)(sHi4 >> 24)));
                sumi = Avx2.Add(sumi, Avx2.Add(p6, p7));

                acc = Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(sumi), acc);
            }
            return HorizontalSum256(acc);
        }

        var sumf = 0f;
        for (var i = 0; i < nb; i++)
        {
            var d = y[i].D * fp16[x[i].D];
            var dmin = y[i].D * fp16[x[i].Dmin];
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

    /// <summary>2-row ILP AVX2+FMA Q4_K × Q8_K MatVec micro-kernel (shares Q8_K vector loads across 2 weight rows with zero register spills).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatVec2RowsQ4_K_Q8_K(byte* w0, long rowBytes, BlockQ8_K* y, int k, float* dst, long pf = 0)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        var x0 = (BlockQ4_K*)w0;
        var x1 = (BlockQ4_K*)(w0 + rowBytes);

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;

            for (var i = 0; i < nb; i++, x0++, x1++, y++)
            {
                Sse.Prefetch0((byte*)x0 + pf); Sse.Prefetch0((byte*)x0 + pf + 64); Sse.Prefetch0((byte*)x0 + pf + 128);
                Sse.Prefetch0((byte*)x1 + pf); Sse.Prefetch0((byte*)x1 + pf + 64); Sse.Prefetch0((byte*)x1 + pf + 128);
                var yd = y->D;
                var bsumsVec = Avx.LoadVector256(y->Bsums);
                var q8 = y->Qs;

                // Unpack scales/mins for Row 0 and Row 1
                var u0_0 = Unsafe.ReadUnaligned<uint>(x0->Scales);
                var u0_1 = Unsafe.ReadUnaligned<uint>(x0->Scales + 4);
                var u0_2 = Unsafe.ReadUnaligned<uint>(x0->Scales + 8);
                var s0Lo = u0_0 & 0x3F3F3F3Fu;
                var m0Lo = u0_1 & 0x3F3F3F3Fu;
                var s0Hi = (u0_2 & 0x0F0F0F0Fu) | ((u0_0 & 0xC0C0C0C0u) >> 2);
                var m0Hi = ((u0_2 >> 4) & 0x0F0F0F0Fu) | ((u0_1 & 0xC0C0C0C0u) >> 2);

                var m0V = Sse41.ConvertToVector128Int16(Vector128.CreateScalarUnsafe((ulong)m0Lo | ((ulong)m0Hi << 32)).AsByte());
                var min0 = Avx2.MultiplyAddAdjacent(bsumsVec, Vector256.Create(Sse2.UnpackLow(m0V, m0V), Sse2.UnpackHigh(m0V, m0V)));
                acc0 = Fma.MultiplyAddNegated(Vector256.Create(yd * fp16[x0->Dmin]), Avx.ConvertToVector256Single(min0), acc0);

                var u1_0 = Unsafe.ReadUnaligned<uint>(x1->Scales);
                var u1_1 = Unsafe.ReadUnaligned<uint>(x1->Scales + 4);
                var u1_2 = Unsafe.ReadUnaligned<uint>(x1->Scales + 8);
                var s1Lo = u1_0 & 0x3F3F3F3Fu;
                var m1Lo = u1_1 & 0x3F3F3F3Fu;
                var s1Hi = (u1_2 & 0x0F0F0F0Fu) | ((u1_0 & 0xC0C0C0C0u) >> 2);
                var m1Hi = ((u1_2 >> 4) & 0x0F0F0F0Fu) | ((u1_1 & 0xC0C0C0C0u) >> 2);

                var m1V = Sse41.ConvertToVector128Int16(Vector128.CreateScalarUnsafe((ulong)m1Lo | ((ulong)m1Hi << 32)).AsByte());
                var min1 = Avx2.MultiplyAddAdjacent(bsumsVec, Vector256.Create(Sse2.UnpackLow(m1V, m1V), Sse2.UnpackHigh(m1V, m1V)));
                acc1 = Fma.MultiplyAddNegated(Vector256.Create(yd * fp16[x1->Dmin]), Avx.ConvertToVector256Single(min1), acc1);

                var q4_0 = x0->Qs;
                var q4_1 = x1->Qs;
                var sumi0 = Vector256<int>.Zero;
                var sumi1 = Vector256<int>.Zero;

                // Chunk 0 (loads y[0..63] ONCE for both rows!)
                {
                    var yLo = Avx.LoadVector256(q8);
                    var yHi = Avx.LoadVector256(q8 + 32);
                    var wA = Avx.LoadVector256(q4_0);
                    sumi0 = Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(wA, mask0F), yLo), Vector256.Create((short)(s0Lo & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(wA.AsUInt16(), 4).AsByte(), mask0F), yHi), Vector256.Create((short)((s0Lo >> 8) & 0xFF))));
                    var wB = Avx.LoadVector256(q4_1);
                    sumi1 = Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(wB, mask0F), yLo), Vector256.Create((short)(s1Lo & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(wB.AsUInt16(), 4).AsByte(), mask0F), yHi), Vector256.Create((short)((s1Lo >> 8) & 0xFF))));
                }
                // Chunk 1
                {
                    var yLo = Avx.LoadVector256(q8 + 64);
                    var yHi = Avx.LoadVector256(q8 + 96);
                    var wA = Avx.LoadVector256(q4_0 + 32);
                    sumi0 = Avx2.Add(sumi0, Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(wA, mask0F), yLo), Vector256.Create((short)((s0Lo >> 16) & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(wA.AsUInt16(), 4).AsByte(), mask0F), yHi), Vector256.Create((short)(s0Lo >> 24)))));
                    var wB = Avx.LoadVector256(q4_1 + 32);
                    sumi1 = Avx2.Add(sumi1, Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(wB, mask0F), yLo), Vector256.Create((short)((s1Lo >> 16) & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(wB.AsUInt16(), 4).AsByte(), mask0F), yHi), Vector256.Create((short)(s1Lo >> 24)))));
                }
                // Chunk 2
                {
                    var yLo = Avx.LoadVector256(q8 + 128);
                    var yHi = Avx.LoadVector256(q8 + 160);
                    var wA = Avx.LoadVector256(q4_0 + 64);
                    sumi0 = Avx2.Add(sumi0, Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(wA, mask0F), yLo), Vector256.Create((short)(s0Hi & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(wA.AsUInt16(), 4).AsByte(), mask0F), yHi), Vector256.Create((short)((s0Hi >> 8) & 0xFF)))));
                    var wB = Avx.LoadVector256(q4_1 + 64);
                    sumi1 = Avx2.Add(sumi1, Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(wB, mask0F), yLo), Vector256.Create((short)(s1Hi & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(wB.AsUInt16(), 4).AsByte(), mask0F), yHi), Vector256.Create((short)((s1Hi >> 8) & 0xFF)))));
                }
                // Chunk 3
                {
                    var yLo = Avx.LoadVector256(q8 + 192);
                    var yHi = Avx.LoadVector256(q8 + 224);
                    var wA = Avx.LoadVector256(q4_0 + 96);
                    sumi0 = Avx2.Add(sumi0, Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(wA, mask0F), yLo), Vector256.Create((short)((s0Hi >> 16) & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(wA.AsUInt16(), 4).AsByte(), mask0F), yHi), Vector256.Create((short)(s0Hi >> 24)))));
                    var wB = Avx.LoadVector256(q4_1 + 96);
                    sumi1 = Avx2.Add(sumi1, Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(wB, mask0F), yLo), Vector256.Create((short)((s1Hi >> 16) & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(wB.AsUInt16(), 4).AsByte(), mask0F), yHi), Vector256.Create((short)(s1Hi >> 24)))));
                }

                acc0 = Fma.MultiplyAdd(Vector256.Create(yd * fp16[x0->D]), Avx.ConvertToVector256Single(sumi0), acc0);
                acc1 = Fma.MultiplyAdd(Vector256.Create(yd * fp16[x1->D]), Avx.ConvertToVector256Single(sumi1), acc1);
            }

            dst[0] = HorizontalSum256(acc0);
            dst[1] = HorizontalSum256(acc1);
            return;
        }

        dst[0] = VecDotQ4_K_Q8_K(x0, y, k);
        dst[1] = VecDotQ4_K_Q8_K(x1, y, k);
    }

    /// <summary>4-row ILP AVX2+FMA Q4_K × Q8_K MatVec micro-kernel: shares every Q8_K activation load across 4 weight rows with zero spills.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatVec4RowsQ4_K_Q8_K(byte* w0, long rowBytes, BlockQ8_K* y, int k, float* dst, long pf = 0)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        var x0 = (BlockQ4_K*)w0;
        var x1 = (BlockQ4_K*)(w0 + rowBytes);
        var x2 = (BlockQ4_K*)(w0 + rowBytes * 2);
        var x3 = (BlockQ4_K*)(w0 + rowBytes * 3);

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;

            for (var i = 0; i < nb; i++, x0++, x1++, x2++, x3++, y++)
            {
                Sse.Prefetch0((byte*)x0 + pf); Sse.Prefetch0((byte*)x0 + pf + 64); Sse.Prefetch0((byte*)x0 + pf + 128);
                Sse.Prefetch0((byte*)x1 + pf); Sse.Prefetch0((byte*)x1 + pf + 64); Sse.Prefetch0((byte*)x1 + pf + 128);
                Sse.Prefetch0((byte*)x2 + pf); Sse.Prefetch0((byte*)x2 + pf + 64); Sse.Prefetch0((byte*)x2 + pf + 128);
                Sse.Prefetch0((byte*)x3 + pf); Sse.Prefetch0((byte*)x3 + pf + 64); Sse.Prefetch0((byte*)x3 + pf + 128);
                var yd = y->D;
                var bsumsVec = Avx.LoadVector256(y->Bsums);
                var q8 = y->Qs;

                ulong s0, s1, s2, s3;
                {
                    var u0 = Unsafe.ReadUnaligned<uint>(x0->Scales);
                    var u1 = Unsafe.ReadUnaligned<uint>(x0->Scales + 4);
                    var u2 = Unsafe.ReadUnaligned<uint>(x0->Scales + 8);
                    var sLo = u0 & 0x3F3F3F3Fu;
                    var mLo = u1 & 0x3F3F3F3Fu;
                    var sHi = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2);
                    var mHi = ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2);
                    s0 = (ulong)sLo | ((ulong)sHi << 32);
                    var mV = Sse41.ConvertToVector128Int16(Vector128.CreateScalarUnsafe((ulong)mLo | ((ulong)mHi << 32)).AsByte());
                    acc0 = Fma.MultiplyAddNegated(Vector256.Create(yd * fp16[x0->Dmin]), Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(bsumsVec, Vector256.Create(Sse2.UnpackLow(mV, mV), Sse2.UnpackHigh(mV, mV)))), acc0);
                }
                {
                    var u0 = Unsafe.ReadUnaligned<uint>(x1->Scales);
                    var u1 = Unsafe.ReadUnaligned<uint>(x1->Scales + 4);
                    var u2 = Unsafe.ReadUnaligned<uint>(x1->Scales + 8);
                    var sLo = u0 & 0x3F3F3F3Fu;
                    var mLo = u1 & 0x3F3F3F3Fu;
                    var sHi = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2);
                    var mHi = ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2);
                    s1 = (ulong)sLo | ((ulong)sHi << 32);
                    var mV = Sse41.ConvertToVector128Int16(Vector128.CreateScalarUnsafe((ulong)mLo | ((ulong)mHi << 32)).AsByte());
                    acc1 = Fma.MultiplyAddNegated(Vector256.Create(yd * fp16[x1->Dmin]), Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(bsumsVec, Vector256.Create(Sse2.UnpackLow(mV, mV), Sse2.UnpackHigh(mV, mV)))), acc1);
                }
                {
                    var u0 = Unsafe.ReadUnaligned<uint>(x2->Scales);
                    var u1 = Unsafe.ReadUnaligned<uint>(x2->Scales + 4);
                    var u2 = Unsafe.ReadUnaligned<uint>(x2->Scales + 8);
                    var sLo = u0 & 0x3F3F3F3Fu;
                    var mLo = u1 & 0x3F3F3F3Fu;
                    var sHi = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2);
                    var mHi = ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2);
                    s2 = (ulong)sLo | ((ulong)sHi << 32);
                    var mV = Sse41.ConvertToVector128Int16(Vector128.CreateScalarUnsafe((ulong)mLo | ((ulong)mHi << 32)).AsByte());
                    acc2 = Fma.MultiplyAddNegated(Vector256.Create(yd * fp16[x2->Dmin]), Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(bsumsVec, Vector256.Create(Sse2.UnpackLow(mV, mV), Sse2.UnpackHigh(mV, mV)))), acc2);
                }
                {
                    var u0 = Unsafe.ReadUnaligned<uint>(x3->Scales);
                    var u1 = Unsafe.ReadUnaligned<uint>(x3->Scales + 4);
                    var u2 = Unsafe.ReadUnaligned<uint>(x3->Scales + 8);
                    var sLo = u0 & 0x3F3F3F3Fu;
                    var mLo = u1 & 0x3F3F3F3Fu;
                    var sHi = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2);
                    var mHi = ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2);
                    s3 = (ulong)sLo | ((ulong)sHi << 32);
                    var mV = Sse41.ConvertToVector128Int16(Vector128.CreateScalarUnsafe((ulong)mLo | ((ulong)mHi << 32)).AsByte());
                    acc3 = Fma.MultiplyAddNegated(Vector256.Create(yd * fp16[x3->Dmin]), Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(bsumsVec, Vector256.Create(Sse2.UnpackLow(mV, mV), Sse2.UnpackHigh(mV, mV)))), acc3);
                }

                var q4_0 = x0->Qs; var q4_1 = x1->Qs; var q4_2 = x2->Qs; var q4_3 = x3->Qs;
                var sumi0 = Vector256<int>.Zero;
                var sumi1 = Vector256<int>.Zero;
                var sumi2 = Vector256<int>.Zero;
                var sumi3 = Vector256<int>.Zero;

                for (var j = 0; j < 4; j++, s0 >>= 16, s1 >>= 16, s2 >>= 16, s3 >>= 16)
                {
                    var qOff = j * 32;
                    var yOff = j * 64;

                    var yLo = Avx.LoadVector256(q8 + yOff);
                    var yHi = Avx.LoadVector256(q8 + yOff + 32);

                    var w = Avx.LoadVector256(q4_0 + qOff);
                    sumi0 = Avx2.Add(sumi0, Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(w, mask0F), yLo), Vector256.Create((short)(s0 & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(w.AsUInt16(), 4).AsByte(), mask0F), yHi), Vector256.Create((short)((s0 >> 8) & 0xFF)))));

                    w = Avx.LoadVector256(q4_1 + qOff);
                    sumi1 = Avx2.Add(sumi1, Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(w, mask0F), yLo), Vector256.Create((short)(s1 & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(w.AsUInt16(), 4).AsByte(), mask0F), yHi), Vector256.Create((short)((s1 >> 8) & 0xFF)))));

                    w = Avx.LoadVector256(q4_2 + qOff);
                    sumi2 = Avx2.Add(sumi2, Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(w, mask0F), yLo), Vector256.Create((short)(s2 & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(w.AsUInt16(), 4).AsByte(), mask0F), yHi), Vector256.Create((short)((s2 >> 8) & 0xFF)))));

                    w = Avx.LoadVector256(q4_3 + qOff);
                    sumi3 = Avx2.Add(sumi3, Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(w, mask0F), yLo), Vector256.Create((short)(s3 & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(w.AsUInt16(), 4).AsByte(), mask0F), yHi), Vector256.Create((short)((s3 >> 8) & 0xFF)))));
                }

                acc0 = Fma.MultiplyAdd(Vector256.Create(yd * fp16[x0->D]), Avx.ConvertToVector256Single(sumi0), acc0);
                acc1 = Fma.MultiplyAdd(Vector256.Create(yd * fp16[x1->D]), Avx.ConvertToVector256Single(sumi1), acc1);
                acc2 = Fma.MultiplyAdd(Vector256.Create(yd * fp16[x2->D]), Avx.ConvertToVector256Single(sumi2), acc2);
                acc3 = Fma.MultiplyAdd(Vector256.Create(yd * fp16[x3->D]), Avx.ConvertToVector256Single(sumi3), acc3);
            }

            dst[0] = HorizontalSum256(acc0);
            dst[1] = HorizontalSum256(acc1);
            dst[2] = HorizontalSum256(acc2);
            dst[3] = HorizontalSum256(acc3);
            return;
        }

        dst[0] = VecDotQ4_K_Q8_K(x0, y, k);
        dst[1] = VecDotQ4_K_Q8_K(x1, y, k);
        dst[2] = VecDotQ4_K_Q8_K(x2, y, k);
        dst[3] = VecDotQ4_K_Q8_K(x3, y, k);
    }

    /// <summary>Branchless AVX2+FMA Q5_K × Q8_K dot product with direct vpmaddwd scaling (zero inner horizontal sums!).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ5_K_Q8_K(BlockQ5_K* x, BlockQ8_K* y, int k)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var sixteen = Vector256.Create((byte)16);
            var acc = Vector256<float>.Zero;

            for (var i = 0; i < nb; i++, x++, y++)
            {
                var yd = y->D;
                var d = yd * fp16[x->D];
                var dmin = yd * fp16[x->Dmin];

                var ut0 = Unsafe.ReadUnaligned<uint>(x->Scales);
                var ut1 = Unsafe.ReadUnaligned<uint>(x->Scales + 4);
                var ut2 = Unsafe.ReadUnaligned<uint>(x->Scales + 8);
                var sLo4 = ut0 & 0x3F3F3F3Fu;
                var mLo4 = ut1 & 0x3F3F3F3Fu;
                var sHi4 = (ut2 & 0x0F0F0F0Fu) | ((ut0 & 0xC0C0C0C0u) >> 2);
                var mHi4 = ((ut2 >> 4) & 0x0F0F0F0Fu) | ((ut1 & 0xC0C0C0C0u) >> 2);

                var mVec8 = Sse41.ConvertToVector128Int16(Vector128.Create(mLo4, mHi4, 0u, 0u).AsByte());
                var mDup16 = Vector256.Create(Sse2.UnpackLow(mVec8, mVec8), Sse2.UnpackHigh(mVec8, mVec8));
                var minI = Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y->Bsums), mDup16);

                var ql = x->Qs;
                var qhVec = Avx.LoadVector256(x->Qh);
                var q8 = y->Qs;
                var sumi = Vector256<int>.Zero;

                // j = 0 (u1=1, u2=2)
                {
                    var qb = Avx.LoadVector256(ql);
                    var v1 = Vector256.Create((byte)1);
                    var v2 = Vector256.Create((byte)2);
                    var qLo = Avx2.Or(Avx2.And(qb, mask0F), Avx2.And(Avx2.CompareEqual(Avx2.And(qhVec, v1), v1), sixteen));
                    var qHi = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(qb.AsUInt16(), 4).AsByte(), mask0F), Avx2.And(Avx2.CompareEqual(Avx2.And(qhVec, v2), v2), sixteen));
                    sumi = Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(qLo, Avx.LoadVector256(q8)), Vector256.Create((short)(sLo4 & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(qHi, Avx.LoadVector256(q8 + 32)), Vector256.Create((short)((sLo4 >> 8) & 0xFF))));
                }
                // j = 1 (u1=4, u2=8)
                {
                    var qb = Avx.LoadVector256(ql + 32);
                    var v1 = Vector256.Create((byte)4);
                    var v2 = Vector256.Create((byte)8);
                    var qLo = Avx2.Or(Avx2.And(qb, mask0F), Avx2.And(Avx2.CompareEqual(Avx2.And(qhVec, v1), v1), sixteen));
                    var qHi = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(qb.AsUInt16(), 4).AsByte(), mask0F), Avx2.And(Avx2.CompareEqual(Avx2.And(qhVec, v2), v2), sixteen));
                    sumi = Avx2.Add(sumi, Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(qLo, Avx.LoadVector256(q8 + 64)), Vector256.Create((short)((sLo4 >> 16) & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(qHi, Avx.LoadVector256(q8 + 96)), Vector256.Create((short)(sLo4 >> 24)))));
                }
                // j = 2 (u1=16, u2=32)
                {
                    var qb = Avx.LoadVector256(ql + 64);
                    var v1 = Vector256.Create((byte)16);
                    var v2 = Vector256.Create((byte)32);
                    var qLo = Avx2.Or(Avx2.And(qb, mask0F), Avx2.And(Avx2.CompareEqual(Avx2.And(qhVec, v1), v1), sixteen));
                    var qHi = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(qb.AsUInt16(), 4).AsByte(), mask0F), Avx2.And(Avx2.CompareEqual(Avx2.And(qhVec, v2), v2), sixteen));
                    sumi = Avx2.Add(sumi, Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(qLo, Avx.LoadVector256(q8 + 128)), Vector256.Create((short)(sHi4 & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(qHi, Avx.LoadVector256(q8 + 160)), Vector256.Create((short)((sHi4 >> 8) & 0xFF)))));
                }
                // j = 3 (u1=64, u2=128)
                {
                    var qb = Avx.LoadVector256(ql + 96);
                    var v1 = Vector256.Create((byte)64);
                    var v2 = Vector256.Create((byte)128);
                    var qLo = Avx2.Or(Avx2.And(qb, mask0F), Avx2.And(Avx2.CompareEqual(Avx2.And(qhVec, v1), v1), sixteen));
                    var qHi = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(qb.AsUInt16(), 4).AsByte(), mask0F), Avx2.And(Avx2.CompareEqual(Avx2.And(qhVec, v2), v2), sixteen));
                    sumi = Avx2.Add(sumi, Avx2.Add(
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(qLo, Avx.LoadVector256(q8 + 192)), Vector256.Create((short)((sHi4 >> 16) & 0xFF))),
                        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(qHi, Avx.LoadVector256(q8 + 224)), Vector256.Create((short)(sHi4 >> 24)))));
                }

                acc = Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(sumi), acc);
                acc = Fma.MultiplyAddNegated(Vector256.Create(dmin), Avx.ConvertToVector256Single(minI), acc);
            }
            return HorizontalSum256(acc);
        }

        var sumf = 0f;
        for (var i = 0; i < nb; i++)
        {
            var d = y[i].D * fp16[x[i].D];
            var dmin = y[i].D * fp16[x[i].Dmin];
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

    // Shuffle masks to broadcast pair (short[2k], short[2k+1]) into lower/upper 128-bit lanes of Vector256<short> in 1 vpshufb!
    private static readonly Vector256<byte> ShufPair01 = Vector256.Create(
        (byte)0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3);
    private static readonly Vector256<byte> ShufPair23 = Vector256.Create(
        (byte)4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
        6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7);
    private static readonly Vector256<byte> ShufPair45 = Vector256.Create(
        (byte)8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11);
    private static readonly Vector256<byte> ShufPair67 = Vector256.Create(
        (byte)12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
        14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15);

    /// <summary>Zero-inner-HSum AVX2+FMA Q6_K × Q8_K dot product: vpshufb scale pairs + vpmaddwd direct scaling + 1-op vector bsums bias!</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ6_K_Q8_K(BlockQ6_K* x, BlockQ8_K* y, int k)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var mask03 = Vector256.Create((byte)0x03);
            var sh01 = ShufPair01;
            var sh23 = ShufPair23;
            var sh45 = ShufPair45;
            var sh67 = ShufPair67;
            var acc = Vector256<float>.Zero;

            for (var i = 0; i < nb; i++, x++, y++)
            {
                var d = y->D * fp16[x->D];
                var dVec = Vector256.Create(d);
                var scRaw = Sse2.LoadVector128(x->Scales);
                var sc16 = Avx2.ConvertToVector256Int16(scRaw);

                // Fold all 16 bias terms (-32 * d * sum(sc[k] * bsums[k])) immediately into acc -> zero register spills!
                var biasI = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(y->Bsums)), 5);
                acc = Fma.MultiplyAddNegated(dVec, Avx.ConvertToVector256Single(biasI), acc);

                var ql = x->Ql;
                var qh = x->Qh;
                var q8 = y->Qs;
                Vector256<int> sumi;

                // Half 0 (elements 0..127, scales 0..7)
                {
                    var scLo = sc16.GetLower();
                    var scDup = Vector256.Create(scLo, scLo).AsByte();
                    var ql0 = Avx.LoadVector256(ql);
                    var qhv = Avx.LoadVector256(qh);

                    var u0 = Avx2.Or(Avx2.And(ql0, mask0F), Avx2.ShiftLeftLogical(Avx2.And(qhv, mask03).AsUInt16(), 4).AsByte());
                    var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u0, Avx.LoadVector256(q8)), Avx2.Shuffle(scDup, sh01).AsInt16());

                    var u2 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql0.AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 4).AsByte(), mask03).AsUInt16(), 4).AsByte());
                    var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u2, Avx.LoadVector256(q8 + 64)), Avx2.Shuffle(scDup, sh45).AsInt16());
                    sumi = Avx2.Add(p0, p2);

                    var ql1 = Avx.LoadVector256(ql + 32);
                    var u1 = Avx2.Or(Avx2.And(ql1, mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 2).AsByte(), mask03).AsUInt16(), 4).AsByte());
                    var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u1, Avx.LoadVector256(q8 + 32)), Avx2.Shuffle(scDup, sh23).AsInt16());

                    var u3 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql1.AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 6).AsByte(), mask03).AsUInt16(), 4).AsByte());
                    var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u3, Avx.LoadVector256(q8 + 96)), Avx2.Shuffle(scDup, sh67).AsInt16());
                    sumi = Avx2.Add(sumi, Avx2.Add(p1, p3));
                }

                // Half 1 (elements 128..255, scales 8..15)
                {
                    var scHi = Avx2.ExtractVector128(sc16, 1);
                    var scDup = Vector256.Create(scHi, scHi).AsByte();
                    var ql0 = Avx.LoadVector256(ql + 64);
                    var qhv = Avx.LoadVector256(qh + 32);

                    var u0 = Avx2.Or(Avx2.And(ql0, mask0F), Avx2.ShiftLeftLogical(Avx2.And(qhv, mask03).AsUInt16(), 4).AsByte());
                    var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u0, Avx.LoadVector256(q8 + 128)), Avx2.Shuffle(scDup, sh01).AsInt16());

                    var u2 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql0.AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 4).AsByte(), mask03).AsUInt16(), 4).AsByte());
                    var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u2, Avx.LoadVector256(q8 + 192)), Avx2.Shuffle(scDup, sh45).AsInt16());
                    sumi = Avx2.Add(sumi, Avx2.Add(p0, p2));

                    var ql1 = Avx.LoadVector256(ql + 96);
                    var u1 = Avx2.Or(Avx2.And(ql1, mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 2).AsByte(), mask03).AsUInt16(), 4).AsByte());
                    var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u1, Avx.LoadVector256(q8 + 160)), Avx2.Shuffle(scDup, sh23).AsInt16());

                    var u3 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql1.AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 6).AsByte(), mask03).AsUInt16(), 4).AsByte());
                    var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u3, Avx.LoadVector256(q8 + 224)), Avx2.Shuffle(scDup, sh67).AsInt16());
                    sumi = Avx2.Add(sumi, Avx2.Add(p1, p3));
                }

                acc = Fma.MultiplyAdd(dVec, Avx.ConvertToVector256Single(sumi), acc);
            }
            return HorizontalSum256(acc);
        }

        var sumf = 0f;
        for (var i = 0; i < nb; i++)
        {
            var d = y[i].D * fp16[x[i].D];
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

    /// <summary>Zero-spill interleaved 2-row AVX2+FMA Q6_K × Q8_K MatVec micro-kernel: shares every Q8_K activation load across both rows with zero inner horizontal sums!</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatVec2RowsQ6_K_Q8_K(byte* w0, long rowBytes, BlockQ8_K* y, int k, float* dst, long pf = 0)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        var x0 = (BlockQ6_K*)w0;
        var x1 = (BlockQ6_K*)(w0 + rowBytes);

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var mask03 = Vector256.Create((byte)0x03);
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;

            for (var i = 0; i < nb; i++, x0++, x1++, y++)
            {
                Sse.Prefetch0((byte*)x0 + pf); Sse.Prefetch0((byte*)x0 + pf + 64); Sse.Prefetch0((byte*)x0 + pf + 128); Sse.Prefetch0((byte*)x0 + pf + 192);
                Sse.Prefetch0((byte*)x1 + pf); Sse.Prefetch0((byte*)x1 + pf + 64); Sse.Prefetch0((byte*)x1 + pf + 128); Sse.Prefetch0((byte*)x1 + pf + 192);
                var q8 = y->Qs;
                var yd = y->D;
                var bsums = Avx.LoadVector256(y->Bsums);

                var d0 = Vector256.Create(yd * fp16[x0->D]);
                var d1 = Vector256.Create(yd * fp16[x1->D]);

                var sc0Ptr = x0->Scales;
                var sc1Ptr = x1->Scales;
                var sc16_0 = Avx2.ConvertToVector256Int16(Sse2.LoadVector128(sc0Ptr));
                var sc16_1 = Avx2.ConvertToVector256Int16(Sse2.LoadVector128(sc1Ptr));
                var bias0 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(sc16_0, bsums), 5);
                var bias1 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(sc16_1, bsums), 5);
                acc0 = Fma.MultiplyAddNegated(d0, Avx.ConvertToVector256Single(bias0), acc0);
                acc1 = Fma.MultiplyAddNegated(d1, Avx.ConvertToVector256Single(bias1), acc1);

                var sumi0 = Vector256<int>.Zero;
                var sumi1 = Vector256<int>.Zero;
                var ql0Base = x0->Ql; var qh0Base = x0->Qh;
                var ql1Base = x1->Ql; var qh1Base = x1->Qh;

                for (var n = 0; n < 2; n++)
                {
                    var ql0 = ql0Base + n * 64; var qh0 = qh0Base + n * 32;
                    var ql1 = ql1Base + n * 64; var qh1 = qh1Base + n * 32;
                    var qOff = n * 128;
                    var scHalf0 = Sse41.ConvertToVector128Int16(sc0Ptr + n * 8);
                    var scDup0 = Vector256.Create(scHalf0, scHalf0).AsByte();
                    var scHalf1 = Sse41.ConvertToVector128Int16(sc1Ptr + n * 8);
                    var scDup1 = Vector256.Create(scHalf1, scHalf1).AsByte();

                    // Chunk 0 (elements 0..31): load y ONCE for both rows!
                    {
                        var yv = Avx.LoadVector256(q8 + qOff);
                        var u0 = Avx2.Or(Avx2.And(Avx.LoadVector256(ql0), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx.LoadVector256(qh0), mask03).AsUInt16(), 4).AsByte());
                        sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u0, yv), Avx2.Shuffle(scDup0, ShufPair01).AsInt16()));
                        var u1 = Avx2.Or(Avx2.And(Avx.LoadVector256(ql1), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx.LoadVector256(qh1), mask03).AsUInt16(), 4).AsByte());
                        sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u1, yv), Avx2.Shuffle(scDup1, ShufPair01).AsInt16()));
                    }
                    // Chunk 2 (elements 64..95)
                    {
                        var yv = Avx.LoadVector256(q8 + qOff + 64);
                        var u0 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(Avx.LoadVector256(ql0).AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(Avx.LoadVector256(qh0).AsUInt16(), 4).AsByte(), mask03).AsUInt16(), 4).AsByte());
                        sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u0, yv), Avx2.Shuffle(scDup0, ShufPair45).AsInt16()));
                        var u1 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(Avx.LoadVector256(ql1).AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(Avx.LoadVector256(qh1).AsUInt16(), 4).AsByte(), mask03).AsUInt16(), 4).AsByte());
                        sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u1, yv), Avx2.Shuffle(scDup1, ShufPair45).AsInt16()));
                    }
                    // Chunk 1 (elements 32..63)
                    {
                        var yv = Avx.LoadVector256(q8 + qOff + 32);
                        var u0 = Avx2.Or(Avx2.And(Avx.LoadVector256(ql0 + 32), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(Avx.LoadVector256(qh0).AsUInt16(), 2).AsByte(), mask03).AsUInt16(), 4).AsByte());
                        sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u0, yv), Avx2.Shuffle(scDup0, ShufPair23).AsInt16()));
                        var u1 = Avx2.Or(Avx2.And(Avx.LoadVector256(ql1 + 32), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(Avx.LoadVector256(qh1).AsUInt16(), 2).AsByte(), mask03).AsUInt16(), 4).AsByte());
                        sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u1, yv), Avx2.Shuffle(scDup1, ShufPair23).AsInt16()));
                    }
                    // Chunk 3 (elements 96..127)
                    {
                        var yv = Avx.LoadVector256(q8 + qOff + 96);
                        var u0 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(Avx.LoadVector256(ql0 + 32).AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(Avx.LoadVector256(qh0).AsUInt16(), 6).AsByte(), mask03).AsUInt16(), 4).AsByte());
                        sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u0, yv), Avx2.Shuffle(scDup0, ShufPair67).AsInt16()));
                        var u1 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(Avx.LoadVector256(ql1 + 32).AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(Avx.LoadVector256(qh1).AsUInt16(), 6).AsByte(), mask03).AsUInt16(), 4).AsByte());
                        sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u1, yv), Avx2.Shuffle(scDup1, ShufPair67).AsInt16()));
                    }
                }

                acc0 = Fma.MultiplyAdd(d0, Avx.ConvertToVector256Single(sumi0), acc0);
                acc1 = Fma.MultiplyAdd(d1, Avx.ConvertToVector256Single(sumi1), acc1);
            }

            dst[0] = HorizontalSum256(acc0);
            dst[1] = HorizontalSum256(acc1);
            return;
        }

        dst[0] = VecDotQ6_K_Q8_K(x0, y, k);
        dst[1] = VecDotQ6_K_Q8_K(x1, y, k);
    }

    // -------------------------------------------------------------------------
    // Register-Blocked 1x8 / 1x4 Prefill GEMM Micro-Kernels (unpack W once for 8/4 tokens!)
    // -------------------------------------------------------------------------

    /// <summary>Reduce 4 independent Vector256&lt;int&gt; lane accumulators into [sum0, sum1, sum2, sum3] in 5 SIMD ops.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> Reduce4x256Int32(Vector256<int> a, Vector256<int> b, Vector256<int> c, Vector256<int> d)
    {
        var h01 = Avx2.HorizontalAdd(a, b);
        var h23 = Avx2.HorizontalAdd(c, d);
        var h0123 = Avx2.HorizontalAdd(h01, h23);
        return Sse2.Add(h0123.GetLower(), Avx2.ExtractVector128(h0123, 1));
    }

    /// <summary>1x8 AVX2+FMA Q5_0 × Q8_1 prefill GEMM: unpacks each Q5_0 block once for 8 tokens (zero spills!).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x8Q5_0_Q8_1(BlockQ5_0* x, BlockQ8_1* yBase, long yStrideBlocks, int k, float* dst)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        var y0 = yBase;
        var y1 = yBase + yStrideBlocks;
        var y2 = yBase + yStrideBlocks * 2;
        var y3 = yBase + yStrideBlocks * 3;
        var stride4Bytes = yStrideBlocks * 4 * sizeof(BlockQ8_1);

        if (Avx2.IsSupported && Fma.IsSupported)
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
            var ones = Vector256.Create((short)1);

            var acc03 = Vector128<float>.Zero;
            var acc47 = Vector128<float>.Zero;
            var bias03 = Vector128<float>.Zero;
            var bias47 = Vector128<float>.Zero;

            for (var i = 0; i < nb; i++, x++, y0++, y1++, y2++, y3++)
            {
                // Unpack Q5_0 unsigned 5-bit weights ONCE for all 8 tokens!
                var q128 = Sse2.LoadVector128(x->Qs);
                var qLow = Avx2.And(Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()), mask0F);
                var h = Avx2.And(Avx2.CompareEqual(Avx2.And(Avx2.Shuffle(Vector256.Create(Unsafe.ReadUnaligned<int>(x->Qh)).AsByte(), byteShuffle), bitMask), bitMask), sixteen);
                var u5 = Avx2.Or(qLow, h);
                var dw = Vector128.Create(fp16[x->D]);

                // Tokens 0..3
                {
                    var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(y0->Qs)), ones);
                    var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(y1->Qs)), ones);
                    var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(y2->Qs)), ones);
                    var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(y3->Qs)), ones);
                    var tot = Reduce4x256Int32(p0, p1, p2, p3);
                    var ds01 = Sse.MoveLowToHigh(Sse2.LoadScalarVector128((double*)&y0->D).AsSingle(), Sse2.LoadScalarVector128((double*)&y1->D).AsSingle());
                    var ds23 = Sse.MoveLowToHigh(Sse2.LoadScalarVector128((double*)&y2->D).AsSingle(), Sse2.LoadScalarVector128((double*)&y3->D).AsSingle());
                    var yd = Sse.Shuffle(ds01, ds23, 0b10_00_10_00);
                    var ys = Sse.Shuffle(ds01, ds23, 0b11_01_11_01);
                    acc03 = Fma.MultiplyAdd(Sse.Multiply(dw, yd), Sse2.ConvertToVector128Single(tot), acc03);
                    bias03 = Fma.MultiplyAdd(dw, ys, bias03);
                }
                // Tokens 4..7
                {
                    var y4 = (BlockQ8_1*)((byte*)y0 + stride4Bytes);
                    var y5 = (BlockQ8_1*)((byte*)y1 + stride4Bytes);
                    var y6 = (BlockQ8_1*)((byte*)y2 + stride4Bytes);
                    var y7 = (BlockQ8_1*)((byte*)y3 + stride4Bytes);
                    var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(y4->Qs)), ones);
                    var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(y5->Qs)), ones);
                    var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(y6->Qs)), ones);
                    var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(y7->Qs)), ones);
                    var tot = Reduce4x256Int32(p0, p1, p2, p3);
                    var ds01 = Sse.MoveLowToHigh(Sse2.LoadScalarVector128((double*)&y4->D).AsSingle(), Sse2.LoadScalarVector128((double*)&y5->D).AsSingle());
                    var ds23 = Sse.MoveLowToHigh(Sse2.LoadScalarVector128((double*)&y6->D).AsSingle(), Sse2.LoadScalarVector128((double*)&y7->D).AsSingle());
                    var yd = Sse.Shuffle(ds01, ds23, 0b10_00_10_00);
                    var ys = Sse.Shuffle(ds01, ds23, 0b11_01_11_01);
                    acc47 = Fma.MultiplyAdd(Sse.Multiply(dw, yd), Sse2.ConvertToVector128Single(tot), acc47);
                    bias47 = Fma.MultiplyAdd(dw, ys, bias47);
                }
            }

            var v16 = Vector128.Create(16f);
            Sse.Store(dst, Fma.MultiplyAddNegated(v16, bias03, acc03));
            Sse.Store(dst + 4, Fma.MultiplyAddNegated(v16, bias47, acc47));
            return;
        }

        for (var t = 0; t < 8; t++) dst[t] = VecDotQ5_0_Q8_1(x, yBase + t * yStrideBlocks, k);
    }

    /// <summary>1x4 AVX2+FMA Q5_0 × Q8_1 prefill GEMM tail.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x4Q5_0_Q8_1(BlockQ5_0* x, BlockQ8_1* yBase, long yStrideBlocks, int k, float* dst)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        var y0 = yBase;
        var y1 = yBase + yStrideBlocks;
        var y2 = yBase + yStrideBlocks * 2;
        var y3 = yBase + yStrideBlocks * 3;

        if (Avx2.IsSupported && Fma.IsSupported)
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
            var ones = Vector256.Create((short)1);

            var acc03 = Vector128<float>.Zero;
            var bias03 = Vector128<float>.Zero;

            for (var i = 0; i < nb; i++, x++, y0++, y1++, y2++, y3++)
            {
                var q128 = Sse2.LoadVector128(x->Qs);
                var qLow = Avx2.And(Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()), mask0F);
                var h = Avx2.And(Avx2.CompareEqual(Avx2.And(Avx2.Shuffle(Vector256.Create(Unsafe.ReadUnaligned<int>(x->Qh)).AsByte(), byteShuffle), bitMask), bitMask), sixteen);
                var u5 = Avx2.Or(qLow, h);
                var dw = Vector128.Create(fp16[x->D]);

                var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(y0->Qs)), ones);
                var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(y1->Qs)), ones);
                var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(y2->Qs)), ones);
                var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(y3->Qs)), ones);
                var tot = Reduce4x256Int32(p0, p1, p2, p3);
                var ds01 = Sse.MoveLowToHigh(Sse2.LoadScalarVector128((double*)&y0->D).AsSingle(), Sse2.LoadScalarVector128((double*)&y1->D).AsSingle());
                var ds23 = Sse.MoveLowToHigh(Sse2.LoadScalarVector128((double*)&y2->D).AsSingle(), Sse2.LoadScalarVector128((double*)&y3->D).AsSingle());
                acc03 = Fma.MultiplyAdd(Sse.Multiply(dw, Sse.Shuffle(ds01, ds23, 0b10_00_10_00)), Sse2.ConvertToVector128Single(tot), acc03);
                bias03 = Fma.MultiplyAdd(dw, Sse.Shuffle(ds01, ds23, 0b11_01_11_01), bias03);
            }

            Sse.Store(dst, Fma.MultiplyAddNegated(Vector128.Create(16f), bias03, acc03));
            return;
        }

        for (var t = 0; t < 4; t++) dst[t] = VecDotQ5_0_Q8_1(x, yBase + t * yStrideBlocks, k);
    }

    /// <summary>1x8 AVX2+FMA Q4_0 × Q8_1 prefill GEMM: unpacks each Q4_0 block once for 8 tokens.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x8Q4_0_Q8_1(BlockQ4_0* x, BlockQ8_1* yBase, long yStrideBlocks, int k, float* dst)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        var y0 = yBase;
        var y1 = yBase + yStrideBlocks;
        var y2 = yBase + yStrideBlocks * 2;
        var y3 = yBase + yStrideBlocks * 3;
        var stride4Bytes = yStrideBlocks * 4 * sizeof(BlockQ8_1);

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var ones = Vector256.Create((short)1);
            var acc03 = Vector128<float>.Zero;
            var acc47 = Vector128<float>.Zero;
            var bias03 = Vector128<float>.Zero;
            var bias47 = Vector128<float>.Zero;

            for (var i = 0; i < nb; i++, x++, y0++, y1++, y2++, y3++)
            {
                var q128 = Sse2.LoadVector128(x->Qs);
                var u4 = Avx2.And(Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()), mask0F);
                var dw = Vector128.Create(fp16[x->D]);

                {
                    var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(y0->Qs)), ones);
                    var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(y1->Qs)), ones);
                    var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(y2->Qs)), ones);
                    var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(y3->Qs)), ones);
                    var tot = Reduce4x256Int32(p0, p1, p2, p3);
                    var ds01 = Sse.MoveLowToHigh(Sse2.LoadScalarVector128((double*)&y0->D).AsSingle(), Sse2.LoadScalarVector128((double*)&y1->D).AsSingle());
                    var ds23 = Sse.MoveLowToHigh(Sse2.LoadScalarVector128((double*)&y2->D).AsSingle(), Sse2.LoadScalarVector128((double*)&y3->D).AsSingle());
                    acc03 = Fma.MultiplyAdd(Sse.Multiply(dw, Sse.Shuffle(ds01, ds23, 0b10_00_10_00)), Sse2.ConvertToVector128Single(tot), acc03);
                    bias03 = Fma.MultiplyAdd(dw, Sse.Shuffle(ds01, ds23, 0b11_01_11_01), bias03);
                }
                {
                    var y4 = (BlockQ8_1*)((byte*)y0 + stride4Bytes);
                    var y5 = (BlockQ8_1*)((byte*)y1 + stride4Bytes);
                    var y6 = (BlockQ8_1*)((byte*)y2 + stride4Bytes);
                    var y7 = (BlockQ8_1*)((byte*)y3 + stride4Bytes);
                    var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(y4->Qs)), ones);
                    var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(y5->Qs)), ones);
                    var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(y6->Qs)), ones);
                    var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(y7->Qs)), ones);
                    var tot = Reduce4x256Int32(p0, p1, p2, p3);
                    var ds01 = Sse.MoveLowToHigh(Sse2.LoadScalarVector128((double*)&y4->D).AsSingle(), Sse2.LoadScalarVector128((double*)&y5->D).AsSingle());
                    var ds23 = Sse.MoveLowToHigh(Sse2.LoadScalarVector128((double*)&y6->D).AsSingle(), Sse2.LoadScalarVector128((double*)&y7->D).AsSingle());
                    acc47 = Fma.MultiplyAdd(Sse.Multiply(dw, Sse.Shuffle(ds01, ds23, 0b10_00_10_00)), Sse2.ConvertToVector128Single(tot), acc47);
                    bias47 = Fma.MultiplyAdd(dw, Sse.Shuffle(ds01, ds23, 0b11_01_11_01), bias47);
                }
            }

            var v8 = Vector128.Create(8f);
            Sse.Store(dst, Fma.MultiplyAddNegated(v8, bias03, acc03));
            Sse.Store(dst + 4, Fma.MultiplyAddNegated(v8, bias47, acc47));
            return;
        }

        for (var t = 0; t < 8; t++) dst[t] = VecDotQ4_0_Q8_1(x, yBase + t * yStrideBlocks, k);
    }

    /// <summary>1x8 AVX2+FMA Q8_0 × Q8_1 prefill GEMM: computes Abs(w) once for 8 tokens.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x8Q8_0_Q8_1(BlockQ8_0* x, BlockQ8_1* yBase, long yStrideBlocks, int k, float* dst)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        var y0 = yBase;
        var y1 = yBase + yStrideBlocks;
        var y2 = yBase + yStrideBlocks * 2;
        var y3 = yBase + yStrideBlocks * 3;
        var stride4Bytes = yStrideBlocks * 4 * sizeof(BlockQ8_1);

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var ones = Vector256.Create((short)1);
            var acc03 = Vector128<float>.Zero;
            var acc47 = Vector128<float>.Zero;

            for (var i = 0; i < nb; i++, x++, y0++, y1++, y2++, y3++)
            {
                var vx = Avx.LoadVector256(x->Qs);
                var absVx = Avx2.Abs(vx);
                var dw = Vector128.Create(fp16[x->D]);

                {
                    var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(y0->Qs), vx)), ones);
                    var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(y1->Qs), vx)), ones);
                    var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(y2->Qs), vx)), ones);
                    var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(y3->Qs), vx)), ones);
                    var tot = Reduce4x256Int32(p0, p1, p2, p3);
                    var yd = Vector128.Create(y0->D, y1->D, y2->D, y3->D);
                    acc03 = Fma.MultiplyAdd(Sse.Multiply(dw, yd), Sse2.ConvertToVector128Single(tot), acc03);
                }
                {
                    var y4 = (BlockQ8_1*)((byte*)y0 + stride4Bytes);
                    var y5 = (BlockQ8_1*)((byte*)y1 + stride4Bytes);
                    var y6 = (BlockQ8_1*)((byte*)y2 + stride4Bytes);
                    var y7 = (BlockQ8_1*)((byte*)y3 + stride4Bytes);
                    var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(y4->Qs), vx)), ones);
                    var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(y5->Qs), vx)), ones);
                    var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(y6->Qs), vx)), ones);
                    var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(y7->Qs), vx)), ones);
                    var tot = Reduce4x256Int32(p0, p1, p2, p3);
                    var yd = Vector128.Create(y4->D, y5->D, y6->D, y7->D);
                    acc47 = Fma.MultiplyAdd(Sse.Multiply(dw, yd), Sse2.ConvertToVector128Single(tot), acc47);
                }
            }

            Sse.Store(dst, acc03);
            Sse.Store(dst + 4, acc47);
            return;
        }

        for (var t = 0; t < 8; t++) dst[t] = VecDotQ8_0_Q8_1(x, yBase + t * yStrideBlocks, k);
    }

    /// <summary>1x4 AVX2+FMA Q8_0 × Q8_1 prefill GEMM tail.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x4Q8_0_Q8_1(BlockQ8_0* x, BlockQ8_1* yBase, long yStrideBlocks, int k, float* dst)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        var y0 = yBase;
        var y1 = yBase + yStrideBlocks;
        var y2 = yBase + yStrideBlocks * 2;
        var y3 = yBase + yStrideBlocks * 3;

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var ones = Vector256.Create((short)1);
            var acc03 = Vector128<float>.Zero;

            for (var i = 0; i < nb; i++, x++, y0++, y1++, y2++, y3++)
            {
                var vx = Avx.LoadVector256(x->Qs);
                var absVx = Avx2.Abs(vx);
                var dw = Vector128.Create(fp16[x->D]);
                var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(y0->Qs), vx)), ones);
                var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(y1->Qs), vx)), ones);
                var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(y2->Qs), vx)), ones);
                var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(y3->Qs), vx)), ones);
                var tot = Reduce4x256Int32(p0, p1, p2, p3);
                acc03 = Fma.MultiplyAdd(Sse.Multiply(dw, Vector128.Create(y0->D, y1->D, y2->D, y3->D)), Sse2.ConvertToVector128Single(tot), acc03);
            }

            Sse.Store(dst, acc03);
            return;
        }

        for (var t = 0; t < 4; t++) dst[t] = VecDotQ8_0_Q8_1(x, yBase + t * yStrideBlocks, k);
    }

    /// <summary>1x8 AVX2+FMA Q4_K × Q8_K prefill GEMM: unpacks scales, mins, and 4-bit weights ONCE for 8 tokens (2,048 MACs/super-block, zero spills!).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x8Q4_K_Q8_K(BlockQ4_K* x, BlockQ8_K* yBase, long yStrideBlocks, int k, float* dst)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        var y0 = yBase;
        var y1 = yBase + yStrideBlocks;
        var y2 = yBase + yStrideBlocks * 2;
        var y3 = yBase + yStrideBlocks * 3;
        var stride4Bytes = yStrideBlocks * 4 * sizeof(BlockQ8_K);

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var acc03 = Vector128<float>.Zero;
            var acc47 = Vector128<float>.Zero;

            for (var i = 0; i < nb; i++, x++, y0++, y1++, y2++, y3++)
            {
                var y4 = (BlockQ8_K*)((byte*)y0 + stride4Bytes);
                var y5 = (BlockQ8_K*)((byte*)y1 + stride4Bytes);
                var y6 = (BlockQ8_K*)((byte*)y2 + stride4Bytes);
                var y7 = (BlockQ8_K*)((byte*)y3 + stride4Bytes);

                var ut0 = Unsafe.ReadUnaligned<uint>(x->Scales);
                var ut1 = Unsafe.ReadUnaligned<uint>(x->Scales + 4);
                var ut2 = Unsafe.ReadUnaligned<uint>(x->Scales + 8);
                var sLo4 = ut0 & 0x3F3F3F3Fu;
                var mLo4 = ut1 & 0x3F3F3F3Fu;
                var sHi4 = (ut2 & 0x0F0F0F0Fu) | ((ut0 & 0xC0C0C0C0u) >> 2);
                var mHi4 = ((ut2 >> 4) & 0x0F0F0F0Fu) | ((ut1 & 0xC0C0C0C0u) >> 2);

                // Unpack mDup16 ONCE and subtract dmin * (m . bsums) for all 8 tokens immediately!
                var mVec8 = Sse41.ConvertToVector128Int16(Vector128.CreateScalarUnsafe((ulong)mLo4 | ((ulong)mHi4 << 32)).AsByte());
                var mDup16 = Vector256.Create(Sse2.UnpackLow(mVec8, mVec8), Sse2.UnpackHigh(mVec8, mVec8));
                var dminW = Vector128.Create(fp16[x->Dmin]);
                var min03 = Reduce4x256Int32(
                    Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y0->Bsums), mDup16),
                    Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y1->Bsums), mDup16),
                    Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y2->Bsums), mDup16),
                    Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y3->Bsums), mDup16));
                acc03 = Fma.MultiplyAddNegated(Sse.Multiply(dminW, Vector128.Create(y0->D, y1->D, y2->D, y3->D)), Sse2.ConvertToVector128Single(min03), acc03);
                var min47 = Reduce4x256Int32(
                    Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y4->Bsums), mDup16),
                    Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y5->Bsums), mDup16),
                    Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y6->Bsums), mDup16),
                    Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y7->Bsums), mDup16));
                acc47 = Fma.MultiplyAddNegated(Sse.Multiply(dminW, Vector128.Create(y4->D, y5->D, y6->D, y7->D)), Sse2.ConvertToVector128Single(min47), acc47);

                var q4 = x->Qs;
                var sumi0 = Vector256<int>.Zero;
                var sumi1 = Vector256<int>.Zero;
                var sumi2 = Vector256<int>.Zero;
                var sumi3 = Vector256<int>.Zero;
                var sumi4 = Vector256<int>.Zero;
                var sumi5 = Vector256<int>.Zero;
                var sumi6 = Vector256<int>.Zero;
                var sumi7 = Vector256<int>.Zero;

                for (var j = 0; j < 4; j++)
                {
                    var scPair = j < 2 ? (sLo4 >> (j * 16)) : (sHi4 >> ((j - 2) * 16));
                    var qb = Avx.LoadVector256(q4 + j * 32);
                    var qOff = j * 64;

                    // Low nibbles (32 weights unpacked ONCE for all 8 tokens!)
                    var u = Avx2.And(qb, mask0F);
                    var sc = Vector256.Create((short)(scPair & 0xFF));
                    sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y0->Qs + qOff)), sc));
                    sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y1->Qs + qOff)), sc));
                    sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y2->Qs + qOff)), sc));
                    sumi3 = Avx2.Add(sumi3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y3->Qs + qOff)), sc));
                    sumi4 = Avx2.Add(sumi4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y4->Qs + qOff)), sc));
                    sumi5 = Avx2.Add(sumi5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y5->Qs + qOff)), sc));
                    sumi6 = Avx2.Add(sumi6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y6->Qs + qOff)), sc));
                    sumi7 = Avx2.Add(sumi7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y7->Qs + qOff)), sc));

                    // High nibbles (32 weights unpacked ONCE for all 8 tokens!)
                    u = Avx2.And(Avx2.ShiftRightLogical(qb.AsUInt16(), 4).AsByte(), mask0F);
                    sc = Vector256.Create((short)((scPair >> 8) & 0xFF));
                    qOff += 32;
                    sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y0->Qs + qOff)), sc));
                    sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y1->Qs + qOff)), sc));
                    sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y2->Qs + qOff)), sc));
                    sumi3 = Avx2.Add(sumi3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y3->Qs + qOff)), sc));
                    sumi4 = Avx2.Add(sumi4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y4->Qs + qOff)), sc));
                    sumi5 = Avx2.Add(sumi5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y5->Qs + qOff)), sc));
                    sumi6 = Avx2.Add(sumi6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y6->Qs + qOff)), sc));
                    sumi7 = Avx2.Add(sumi7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y7->Qs + qOff)), sc));
                }

                var dW = Vector128.Create(fp16[x->D]);
                var tot03 = Reduce4x256Int32(sumi0, sumi1, sumi2, sumi3);
                acc03 = Fma.MultiplyAdd(Sse.Multiply(dW, Vector128.Create(y0->D, y1->D, y2->D, y3->D)), Sse2.ConvertToVector128Single(tot03), acc03);
                var tot47 = Reduce4x256Int32(sumi4, sumi5, sumi6, sumi7);
                acc47 = Fma.MultiplyAdd(Sse.Multiply(dW, Vector128.Create(y4->D, y5->D, y6->D, y7->D)), Sse2.ConvertToVector128Single(tot47), acc47);
            }

            Sse.Store(dst, acc03);
            Sse.Store(dst + 4, acc47);
            return;
        }

        for (var t = 0; t < 8; t++) dst[t] = VecDotQ4_K_Q8_K(x, yBase + t * yStrideBlocks, k);
    }

    /// <summary>1x4 AVX2+FMA Q4_K × Q8_K prefill GEMM tail.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x4Q4_K_Q8_K(BlockQ4_K* x, BlockQ8_K* yBase, long yStrideBlocks, int k, float* dst)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        var y0 = yBase;
        var y1 = yBase + yStrideBlocks;
        var y2 = yBase + yStrideBlocks * 2;
        var y3 = yBase + yStrideBlocks * 3;

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var acc03 = Vector128<float>.Zero;

            for (var i = 0; i < nb; i++, x++, y0++, y1++, y2++, y3++)
            {
                var ut0 = Unsafe.ReadUnaligned<uint>(x->Scales);
                var ut1 = Unsafe.ReadUnaligned<uint>(x->Scales + 4);
                var ut2 = Unsafe.ReadUnaligned<uint>(x->Scales + 8);
                var sLo4 = ut0 & 0x3F3F3F3Fu;
                var mLo4 = ut1 & 0x3F3F3F3Fu;
                var sHi4 = (ut2 & 0x0F0F0F0Fu) | ((ut0 & 0xC0C0C0C0u) >> 2);
                var mHi4 = ((ut2 >> 4) & 0x0F0F0F0Fu) | ((ut1 & 0xC0C0C0C0u) >> 2);

                var mVec8 = Sse41.ConvertToVector128Int16(Vector128.CreateScalarUnsafe((ulong)mLo4 | ((ulong)mHi4 << 32)).AsByte());
                var mDup16 = Vector256.Create(Sse2.UnpackLow(mVec8, mVec8), Sse2.UnpackHigh(mVec8, mVec8));
                var yd03 = Vector128.Create(y0->D, y1->D, y2->D, y3->D);
                var min03 = Reduce4x256Int32(
                    Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y0->Bsums), mDup16),
                    Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y1->Bsums), mDup16),
                    Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y2->Bsums), mDup16),
                    Avx2.MultiplyAddAdjacent(Avx.LoadVector256(y3->Bsums), mDup16));
                acc03 = Fma.MultiplyAddNegated(Sse.Multiply(Vector128.Create(fp16[x->Dmin]), yd03), Sse2.ConvertToVector128Single(min03), acc03);

                var q4 = x->Qs;
                var sumi0 = Vector256<int>.Zero;
                var sumi1 = Vector256<int>.Zero;
                var sumi2 = Vector256<int>.Zero;
                var sumi3 = Vector256<int>.Zero;

                for (var j = 0; j < 4; j++)
                {
                    var scPair = j < 2 ? (sLo4 >> (j * 16)) : (sHi4 >> ((j - 2) * 16));
                    var qb = Avx.LoadVector256(q4 + j * 32);
                    var qOff = j * 64;

                    var u = Avx2.And(qb, mask0F);
                    var sc = Vector256.Create((short)(scPair & 0xFF));
                    sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y0->Qs + qOff)), sc));
                    sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y1->Qs + qOff)), sc));
                    sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y2->Qs + qOff)), sc));
                    sumi3 = Avx2.Add(sumi3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y3->Qs + qOff)), sc));

                    u = Avx2.And(Avx2.ShiftRightLogical(qb.AsUInt16(), 4).AsByte(), mask0F);
                    sc = Vector256.Create((short)((scPair >> 8) & 0xFF));
                    qOff += 32;
                    sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y0->Qs + qOff)), sc));
                    sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y1->Qs + qOff)), sc));
                    sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y2->Qs + qOff)), sc));
                    sumi3 = Avx2.Add(sumi3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y3->Qs + qOff)), sc));
                }

                var tot03 = Reduce4x256Int32(sumi0, sumi1, sumi2, sumi3);
                acc03 = Fma.MultiplyAdd(Sse.Multiply(Vector128.Create(fp16[x->D]), yd03), Sse2.ConvertToVector128Single(tot03), acc03);
            }

            Sse.Store(dst, acc03);
            return;
        }

        for (var t = 0; t < 4; t++) dst[t] = VecDotQ4_K_Q8_K(x, yBase + t * yStrideBlocks, k);
    }

    /// <summary>1x8 AVX2+FMA Q6_K × Q8_K prefill GEMM: amortizes heavy 6-bit unpack over 8 tokens with zero shuffle-mask register pressure!</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x8Q6_K_Q8_K(BlockQ6_K* x, BlockQ8_K* yBase, long yStrideBlocks, int k, float* dst)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        var y0 = yBase;
        var y1 = yBase + yStrideBlocks;
        var y2 = yBase + yStrideBlocks * 2;
        var y3 = yBase + yStrideBlocks * 3;
        var stride4Bytes = yStrideBlocks * 4 * sizeof(BlockQ8_K);

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var mask03 = Vector256.Create((byte)0x03);
            var acc03 = Vector128<float>.Zero;
            var acc47 = Vector128<float>.Zero;

            for (var i = 0; i < nb; i++, x++, y0++, y1++, y2++, y3++)
            {
                var y4 = (BlockQ8_K*)((byte*)y0 + stride4Bytes);
                var y5 = (BlockQ8_K*)((byte*)y1 + stride4Bytes);
                var y6 = (BlockQ8_K*)((byte*)y2 + stride4Bytes);
                var y7 = (BlockQ8_K*)((byte*)y3 + stride4Bytes);

                var dW = Vector128.Create(fp16[x->D]);
                var scPtr = x->Scales;
                var sc16 = Avx2.ConvertToVector256Int16(Sse2.LoadVector128(scPtr));

                // Fold -32 * d * (sc . bsums) immediately into acc03 / acc47!
                var bias03 = Sse2.ShiftLeftLogical(Reduce4x256Int32(
                    Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(y0->Bsums)),
                    Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(y1->Bsums)),
                    Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(y2->Bsums)),
                    Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(y3->Bsums))), 5);
                acc03 = Fma.MultiplyAddNegated(Sse.Multiply(dW, Vector128.Create(y0->D, y1->D, y2->D, y3->D)), Sse2.ConvertToVector128Single(bias03), acc03);
                var bias47 = Sse2.ShiftLeftLogical(Reduce4x256Int32(
                    Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(y4->Bsums)),
                    Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(y5->Bsums)),
                    Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(y6->Bsums)),
                    Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(y7->Bsums))), 5);
                acc47 = Fma.MultiplyAddNegated(Sse.Multiply(dW, Vector128.Create(y4->D, y5->D, y6->D, y7->D)), Sse2.ConvertToVector128Single(bias47), acc47);

                var sumi0 = Vector256<int>.Zero;
                var sumi1 = Vector256<int>.Zero;
                var sumi2 = Vector256<int>.Zero;
                var sumi3 = Vector256<int>.Zero;
                var sumi4 = Vector256<int>.Zero;
                var sumi5 = Vector256<int>.Zero;
                var sumi6 = Vector256<int>.Zero;
                var sumi7 = Vector256<int>.Zero;

                var qlBase = x->Ql;
                var qhBase = x->Qh;

                for (var n = 0; n < 2; n++)
                {
                    var ql = qlBase + n * 64;
                    var qhv = Avx.LoadVector256(qhBase + n * 32);
                    var sc = scPtr + n * 8;
                    var qOff = n * 128;

                    // Chunk 0 (ql[0..31] low nibbles, qh bits 0..1, scales 0,1)
                    {
                        var ql0 = Avx.LoadVector256(ql);
                        var u = Avx2.Or(Avx2.And(ql0, mask0F), Avx2.ShiftLeftLogical(Avx2.And(qhv, mask03).AsUInt16(), 4).AsByte());
                        var scV = Vector256.Create(Vector128.Create((short)sc[0]), Vector128.Create((short)sc[1]));
                        sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y0->Qs + qOff)), scV));
                        sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y1->Qs + qOff)), scV));
                        sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y2->Qs + qOff)), scV));
                        sumi3 = Avx2.Add(sumi3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y3->Qs + qOff)), scV));
                        sumi4 = Avx2.Add(sumi4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y4->Qs + qOff)), scV));
                        sumi5 = Avx2.Add(sumi5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y5->Qs + qOff)), scV));
                        sumi6 = Avx2.Add(sumi6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y6->Qs + qOff)), scV));
                        sumi7 = Avx2.Add(sumi7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y7->Qs + qOff)), scV));

                        // Chunk 2 (ql[0..31] high nibbles, qh bits 4..5, scales 4,5)
                        u = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql0.AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 4).AsByte(), mask03).AsUInt16(), 4).AsByte());
                        scV = Vector256.Create(Vector128.Create((short)sc[4]), Vector128.Create((short)sc[5]));
                        var o2 = qOff + 64;
                        sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y0->Qs + o2)), scV));
                        sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y1->Qs + o2)), scV));
                        sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y2->Qs + o2)), scV));
                        sumi3 = Avx2.Add(sumi3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y3->Qs + o2)), scV));
                        sumi4 = Avx2.Add(sumi4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y4->Qs + o2)), scV));
                        sumi5 = Avx2.Add(sumi5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y5->Qs + o2)), scV));
                        sumi6 = Avx2.Add(sumi6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y6->Qs + o2)), scV));
                        sumi7 = Avx2.Add(sumi7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y7->Qs + o2)), scV));
                    }

                    // Chunk 1 (ql[32..63] low nibbles, qh bits 2..3, scales 2,3)
                    {
                        var ql1 = Avx.LoadVector256(ql + 32);
                        var u = Avx2.Or(Avx2.And(ql1, mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 2).AsByte(), mask03).AsUInt16(), 4).AsByte());
                        var scV = Vector256.Create(Vector128.Create((short)sc[2]), Vector128.Create((short)sc[3]));
                        var o1 = qOff + 32;
                        sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y0->Qs + o1)), scV));
                        sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y1->Qs + o1)), scV));
                        sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y2->Qs + o1)), scV));
                        sumi3 = Avx2.Add(sumi3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y3->Qs + o1)), scV));
                        sumi4 = Avx2.Add(sumi4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y4->Qs + o1)), scV));
                        sumi5 = Avx2.Add(sumi5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y5->Qs + o1)), scV));
                        sumi6 = Avx2.Add(sumi6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y6->Qs + o1)), scV));
                        sumi7 = Avx2.Add(sumi7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y7->Qs + o1)), scV));

                        // Chunk 3 (ql[32..63] high nibbles, qh bits 6..7, scales 6,7)
                        u = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql1.AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 6).AsByte(), mask03).AsUInt16(), 4).AsByte());
                        scV = Vector256.Create(Vector128.Create((short)sc[6]), Vector128.Create((short)sc[7]));
                        var o3 = qOff + 96;
                        sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y0->Qs + o3)), scV));
                        sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y1->Qs + o3)), scV));
                        sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y2->Qs + o3)), scV));
                        sumi3 = Avx2.Add(sumi3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y3->Qs + o3)), scV));
                        sumi4 = Avx2.Add(sumi4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y4->Qs + o3)), scV));
                        sumi5 = Avx2.Add(sumi5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y5->Qs + o3)), scV));
                        sumi6 = Avx2.Add(sumi6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y6->Qs + o3)), scV));
                        sumi7 = Avx2.Add(sumi7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y7->Qs + o3)), scV));
                    }
                }

                var tot03 = Reduce4x256Int32(sumi0, sumi1, sumi2, sumi3);
                acc03 = Fma.MultiplyAdd(Sse.Multiply(dW, Vector128.Create(y0->D, y1->D, y2->D, y3->D)), Sse2.ConvertToVector128Single(tot03), acc03);
                var tot47 = Reduce4x256Int32(sumi4, sumi5, sumi6, sumi7);
                acc47 = Fma.MultiplyAdd(Sse.Multiply(dW, Vector128.Create(y4->D, y5->D, y6->D, y7->D)), Sse2.ConvertToVector128Single(tot47), acc47);
            }

            Sse.Store(dst, acc03);
            Sse.Store(dst + 4, acc47);
            return;
        }

        for (var t = 0; t < 8; t++) dst[t] = VecDotQ6_K_Q8_K(x, yBase + t * yStrideBlocks, k);
    }

    /// <summary>1x4 AVX2+FMA Q6_K × Q8_K prefill GEMM tail.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x4Q6_K_Q8_K(BlockQ6_K* x, BlockQ8_K* yBase, long yStrideBlocks, int k, float* dst)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        var y0 = yBase;
        var y1 = yBase + yStrideBlocks;
        var y2 = yBase + yStrideBlocks * 2;
        var y3 = yBase + yStrideBlocks * 3;

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var mask03 = Vector256.Create((byte)0x03);
            var acc03 = Vector128<float>.Zero;

            for (var i = 0; i < nb; i++, x++, y0++, y1++, y2++, y3++)
            {
                var dW = Vector128.Create(fp16[x->D]);
                var yd03 = Vector128.Create(y0->D, y1->D, y2->D, y3->D);
                var scPtr = x->Scales;
                var sc16 = Avx2.ConvertToVector256Int16(Sse2.LoadVector128(scPtr));

                var bias03 = Sse2.ShiftLeftLogical(Reduce4x256Int32(
                    Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(y0->Bsums)),
                    Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(y1->Bsums)),
                    Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(y2->Bsums)),
                    Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(y3->Bsums))), 5);
                acc03 = Fma.MultiplyAddNegated(Sse.Multiply(dW, yd03), Sse2.ConvertToVector128Single(bias03), acc03);

                var sumi0 = Vector256<int>.Zero;
                var sumi1 = Vector256<int>.Zero;
                var sumi2 = Vector256<int>.Zero;
                var sumi3 = Vector256<int>.Zero;

                var qlBase = x->Ql;
                var qhBase = x->Qh;

                for (var n = 0; n < 2; n++)
                {
                    var ql = qlBase + n * 64;
                    var qhv = Avx.LoadVector256(qhBase + n * 32);
                    var sc = scPtr + n * 8;
                    var qOff = n * 128;

                    var ql0 = Avx.LoadVector256(ql);
                    var u = Avx2.Or(Avx2.And(ql0, mask0F), Avx2.ShiftLeftLogical(Avx2.And(qhv, mask03).AsUInt16(), 4).AsByte());
                    var scV = Vector256.Create(Vector128.Create((short)sc[0]), Vector128.Create((short)sc[1]));
                    sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y0->Qs + qOff)), scV));
                    sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y1->Qs + qOff)), scV));
                    sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y2->Qs + qOff)), scV));
                    sumi3 = Avx2.Add(sumi3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y3->Qs + qOff)), scV));

                    u = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql0.AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 4).AsByte(), mask03).AsUInt16(), 4).AsByte());
                    scV = Vector256.Create(Vector128.Create((short)sc[4]), Vector128.Create((short)sc[5]));
                    var o2 = qOff + 64;
                    sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y0->Qs + o2)), scV));
                    sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y1->Qs + o2)), scV));
                    sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y2->Qs + o2)), scV));
                    sumi3 = Avx2.Add(sumi3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y3->Qs + o2)), scV));

                    var ql1 = Avx.LoadVector256(ql + 32);
                    u = Avx2.Or(Avx2.And(ql1, mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 2).AsByte(), mask03).AsUInt16(), 4).AsByte());
                    scV = Vector256.Create(Vector128.Create((short)sc[2]), Vector128.Create((short)sc[3]));
                    var o1 = qOff + 32;
                    sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y0->Qs + o1)), scV));
                    sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y1->Qs + o1)), scV));
                    sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y2->Qs + o1)), scV));
                    sumi3 = Avx2.Add(sumi3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y3->Qs + o1)), scV));

                    u = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql1.AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 6).AsByte(), mask03).AsUInt16(), 4).AsByte());
                    scV = Vector256.Create(Vector128.Create((short)sc[6]), Vector128.Create((short)sc[7]));
                    var o3 = qOff + 96;
                    sumi0 = Avx2.Add(sumi0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y0->Qs + o3)), scV));
                    sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y1->Qs + o3)), scV));
                    sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y2->Qs + o3)), scV));
                    sumi3 = Avx2.Add(sumi3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(y3->Qs + o3)), scV));
                }

                var tot03 = Reduce4x256Int32(sumi0, sumi1, sumi2, sumi3);
                acc03 = Fma.MultiplyAdd(Sse.Multiply(dW, yd03), Sse2.ConvertToVector128Single(tot03), acc03);
            }

            Sse.Store(dst, acc03);
            return;
        }

        for (var t = 0; t < 4; t++) dst[t] = VecDotQ6_K_Q8_K(x, yBase + t * yStrideBlocks, k);
    }

    // -------------------------------------------------------------------------
    // Packed 64B-Aligned 8-Token Activation Panels & Zero-Split 1x8 Prefill GEMM!
    // -------------------------------------------------------------------------

    /// <summary>Fast AVX2+FMA exp(x) accurate to &lt; 1 ULP over [-88, 88] for vectorized SwiGLU and GQA softmax.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> FastExp256(Vector256<float> x)
    {
        x = Avx.Max(Vector256.Create(-88.3762626647949f), Avx.Min(Vector256.Create(88.3762626647949f), x));
        var n = Avx.RoundToNearestInteger(Avx.Multiply(x, Vector256.Create(1.4426950408889634f)));
        var r = Fma.MultiplyAddNegated(n, Vector256.Create(0.693145751953125f), x);
        r = Fma.MultiplyAddNegated(n, Vector256.Create(1.428606765330187e-6f), r);
        var p = Fma.MultiplyAdd(Vector256.Create(0.0013888889f), r, Vector256.Create(0.0083333338f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(0.041666668f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(0.16666667f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(0.5f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(1.0f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(1.0f));
        var pow2n = Avx2.ShiftLeftLogical(Avx2.Add(Avx.ConvertToVector256Int32(n), Vector256.Create(127)), 23).AsSingle();
        return Avx.Multiply(p, pow2n);
    }

    /// <summary>Quantize 8 consecutive tokens into contiguous 64B-aligned PanelQ81_8 blocks (nb = k/32 panels).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void QuantizePanel8Q8_1(float* xTile, int k, PanelQ81_8* panels)
    {
        var nb = k / 32;
        if (Avx2.IsSupported)
        {
            var signMask = Vector256.Create(0x7FFFFFFF).AsSingle();
            var onesU8 = Vector256.Create((byte)1);
            var onesI16 = Vector256.Create((short)1);

            for (var t = 0; t < 8; t++)
            {
                var x = xTile + (long)t * k;
                var qOff = t * 32;
                for (var b = 0; b < nb; b++, x += 32)
                {
                    var p = panels + b;
                    var v0 = Avx.LoadVector256(x);
                    var v1 = Avx.LoadVector256(x + 8);
                    var v2 = Avx.LoadVector256(x + 16);
                    var v3 = Avx.LoadVector256(x + 24);
                    var mv = Avx.Max(
                        Avx.Max(Avx.And(v0, signMask), Avx.And(v1, signMask)),
                        Avx.Max(Avx.And(v2, signMask), Avx.And(v3, signMask)));
                    var m128 = Sse.Max(mv.GetLower(), Avx.ExtractVector128(mv, 1));
                    m128 = Sse.Max(m128, Sse.MoveHighToLow(m128, m128));
                    m128 = Sse.MaxScalar(m128, Sse.Shuffle(m128, m128, 0x55));
                    var amax = m128.ToScalar();

                    var d = amax / 127f;
                    var id = d != 0f ? 127f / amax : 0f;
                    var vid = Vector256.Create(id);
                    var i0 = Avx.ConvertToVector256Int32(Avx.Multiply(v0, vid));
                    var i1 = Avx.ConvertToVector256Int32(Avx.Multiply(v1, vid));
                    var i2 = Avx.ConvertToVector256Int32(Avx.Multiply(v2, vid));
                    var i3 = Avx.ConvertToVector256Int32(Avx.Multiply(v3, vid));
                    var p01 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i0, i1).AsInt64(), 0b11_01_10_00).AsInt16();
                    var p23 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i2, i3).AsInt64(), 0b11_01_10_00).AsInt16();
                    var packed = Avx2.Permute4x64(Avx2.PackSignedSaturate(p01, p23).AsInt64(), 0b11_01_10_00).AsSByte();
                    Avx.Store(p->Qs + qOff, packed);

                    var s32 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(onesU8, packed), onesI16);
                    p->D[t] = d;
                    p->S[t] = d * HorizontalSum256Int32(s32);
                }
            }
            return;
        }

        BlockQ8_1 tmp = default;
        for (var t = 0; t < 8; t++)
        {
            var x = xTile + (long)t * k;
            for (var b = 0; b < nb; b++)
            {
                QuantizeRowQ8_1(x + b * 32, &tmp, 32);
                var p = panels + b;
                p->D[t] = tmp.D;
                p->S[t] = tmp.S;
                Buffer.MemoryCopy(tmp.Qs, p->Qs + t * 32, 32, 32);
            }
        }
    }

    /// <summary>Quantize 8 consecutive tokens into contiguous 64B-aligned chunk-major PanelQ8K_8 super-blocks (nb = k/256 panels).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void QuantizePanel8Q8_K(float* xTile, int k, PanelQ8K_8* panels)
    {
        var nb = k / 256;
        if (Avx2.IsSupported)
        {
            var absMask = Vector256.Create(0x7FFFFFFF).AsSingle();
            var onesU8 = Vector256.Create((byte)1);
            var onesI16 = Vector256.Create((short)1);

            for (var t = 0; t < 8; t++)
            {
                var x = xTile + (long)t * k;
                var bsumOff = t * 16;
                var tOff = t * 32;
                for (var b = 0; b < nb; b++, x += 256)
                {
                    var p = panels + b;
                    var vMaxAbs = Vector256<float>.Zero;
                    var vMaxVal = Vector256<float>.Zero;
                    for (var j = 0; j < 256; j += 32)
                    {
                        var a0 = Avx.LoadVector256(x + j);
                        var a1 = Avx.LoadVector256(x + j + 8);
                        var a2 = Avx.LoadVector256(x + j + 16);
                        var a3 = Avx.LoadVector256(x + j + 24);
                        var aa0 = Avx.And(a0, absMask);
                        var aa1 = Avx.And(a1, absMask);
                        var aa2 = Avx.And(a2, absMask);
                        var aa3 = Avx.And(a3, absMask);
                        var mA01 = Avx.Max(aa0, aa1);
                        var mV01 = Avx.BlendVariable(a0, a1, Avx.CompareGreaterThan(aa1, aa0));
                        var mA23 = Avx.Max(aa2, aa3);
                        var mV23 = Avx.BlendVariable(a2, a3, Avx.CompareGreaterThan(aa3, aa2));
                        var mA = Avx.Max(mA01, mA23);
                        var mV = Avx.BlendVariable(mV01, mV23, Avx.CompareGreaterThan(mA23, mA01));
                        var gt = Avx.CompareGreaterThan(mA, vMaxAbs);
                        vMaxAbs = Avx.Max(mA, vMaxAbs);
                        vMaxVal = Avx.BlendVariable(vMaxVal, mV, gt);
                    }

                    var loA = vMaxAbs.GetLower();
                    var hiA = Avx.ExtractVector128(vMaxAbs, 1);
                    var loV = vMaxVal.GetLower();
                    var hiV = Avx.ExtractVector128(vMaxVal, 1);
                    var m128A = Sse.Max(loA, hiA);
                    var m128V = Sse41.BlendVariable(loV, hiV, Sse.CompareGreaterThan(hiA, loA));
                    var shA = Sse.MoveHighToLow(m128A, m128A);
                    var shV = Sse.MoveHighToLow(m128V, m128V);
                    m128V = Sse41.BlendVariable(m128V, shV, Sse.CompareGreaterThan(shA, m128A));
                    m128A = Sse.Max(m128A, shA);
                    shA = Sse.Shuffle(m128A, m128A, 0x55);
                    shV = Sse.Shuffle(m128V, m128V, 0x55);
                    var amax = Sse.MaxScalar(m128A, shA).ToScalar();
                    var max = Sse41.BlendVariable(m128V, shV, Sse.CompareGreaterThan(shA, m128A)).ToScalar();

                    var bsums = p->Bsums + bsumOff;
                    var qsBase = p->Qs + tOff;
                    if (amax == 0f)
                    {
                        p->D[t] = 0f;
                        new Span<short>(bsums, 16).Clear();
                        for (var c = 0; c < 8; c++) Avx.Store(qsBase + c * 256, Vector256<sbyte>.Zero);
                        continue;
                    }

                    var iscale = -127f / max;
                    p->D[t] = 1f / iscale;
                    var vIscale = Vector256.Create(iscale);

                    for (var c = 0; c < 8; c++)
                    {
                        var off = c * 32;
                        var i0 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(x + off), vIscale));
                        var i1 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(x + off + 8), vIscale));
                        var i2 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(x + off + 16), vIscale));
                        var i3 = Avx.ConvertToVector256Int32(Avx.Multiply(Avx.LoadVector256(x + off + 24), vIscale));
                        var p01 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i0, i1).AsInt64(), 0b11_01_10_00).AsInt16();
                        var p23 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i2, i3).AsInt64(), 0b11_01_10_00).AsInt16();
                        var packed = Avx2.Permute4x64(Avx2.PackSignedSaturate(p01, p23).AsInt64(), 0b11_01_10_00).AsSByte();
                        Avx.Store(qsBase + c * 256, packed);

                        var s32 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(onesU8, packed), onesI16);
                        var sLo = s32.GetLower();
                        sLo = Sse2.Add(sLo, Sse2.Shuffle(sLo, 0b01_00_11_10));
                        sLo = Sse2.Add(sLo, Sse2.Shuffle(sLo, 0b00_00_00_01));
                        var sHi = Avx2.ExtractVector128(s32, 1);
                        sHi = Sse2.Add(sHi, Sse2.Shuffle(sHi, 0b01_00_11_10));
                        sHi = Sse2.Add(sHi, Sse2.Shuffle(sHi, 0b00_00_00_01));
                        bsums[2 * c] = (short)sLo.ToScalar();
                        bsums[2 * c + 1] = (short)sHi.ToScalar();
                    }
                }
            }
            return;
        }

        BlockQ8_K tmp = default;
        for (var t = 0; t < 8; t++)
        {
            var x = xTile + (long)t * k;
            for (var b = 0; b < nb; b++)
            {
                QuantizeRowQ8_K(x + b * 256, &tmp, 256);
                var p = panels + b;
                p->D[t] = tmp.D;
                Buffer.MemoryCopy(tmp.Bsums, p->Bsums + t * 16, 32, 32);
                for (var c = 0; c < 8; c++)
                    Buffer.MemoryCopy(tmp.Qs + c * 32, p->Qs + c * 256 + t * 32, 32, 32);
            }
        }
    }

    /// <summary>Zero-split 64B-aligned 1x8 Q4_K × PanelQ8K_8 prefill GEMM: 1 sequential pointer, 0 cache-line splits, fully unrolled!</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x8Q4_K_Packed(BlockQ4_K* x, PanelQ8K_8* p, int k, float* dst)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        var mask0F = Vector256.Create((byte)0x0F);
        var acc03 = Vector128<float>.Zero;
        var acc47 = Vector128<float>.Zero;

        for (var i = 0; i < nb; i++, x++, p++)
        {
            var ut0 = Unsafe.ReadUnaligned<uint>(x->Scales);
            var ut1 = Unsafe.ReadUnaligned<uint>(x->Scales + 4);
            var ut2 = Unsafe.ReadUnaligned<uint>(x->Scales + 8);
            var sLo4 = ut0 & 0x3F3F3F3Fu;
            var mLo4 = ut1 & 0x3F3F3F3Fu;
            var sHi4 = (ut2 & 0x0F0F0F0Fu) | ((ut0 & 0xC0C0C0C0u) >> 2);
            var mHi4 = ((ut2 >> 4) & 0x0F0F0F0Fu) | ((ut1 & 0xC0C0C0C0u) >> 2);

            var mVec8 = Sse41.ConvertToVector128Int16(Vector128.CreateScalarUnsafe((ulong)mLo4 | ((ulong)mHi4 << 32)).AsByte());
            var mDup16 = Vector256.Create(Sse2.UnpackLow(mVec8, mVec8), Sse2.UnpackHigh(mVec8, mVec8));
            var dminW = Vector128.Create(fp16[x->Dmin]);
            var bs = p->Bsums;
            var min03 = Reduce4x256Int32(
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs), mDup16),
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 16), mDup16),
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 32), mDup16),
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 48), mDup16));
            acc03 = Fma.MultiplyAddNegated(Sse.Multiply(dminW, Sse.LoadVector128(p->D)), Sse2.ConvertToVector128Single(min03), acc03);
            var min47 = Reduce4x256Int32(
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 64), mDup16),
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 80), mDup16),
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 96), mDup16),
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 112), mDup16));
            acc47 = Fma.MultiplyAddNegated(Sse.Multiply(dminW, Sse.LoadVector128(p->D + 4)), Sse2.ConvertToVector128Single(min47), acc47);

            var q4 = x->Qs;
            var pq = p->Qs;
            Vector256<int> s0, s1, s2, s3, s4, s5, s6, s7;

            // Chunk 0 (sub-blocks 0, 1)
            {
                var qb = Avx.LoadVector256(q4);
                var u = Avx2.And(qb, mask0F);
                var sc = Vector256.Create((short)(sLo4 & 0xFF));
                s0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq)), sc);
                s1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 32)), sc);
                s2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 64)), sc);
                s3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 96)), sc);
                s4 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 128)), sc);
                s5 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 160)), sc);
                s6 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 192)), sc);
                s7 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 224)), sc);

                u = Avx2.And(Avx2.ShiftRightLogical(qb.AsUInt16(), 4).AsByte(), mask0F);
                sc = Vector256.Create((short)((sLo4 >> 8) & 0xFF));
                s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 256)), sc));
                s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 288)), sc));
                s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 320)), sc));
                s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 352)), sc));
                s4 = Avx2.Add(s4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 384)), sc));
                s5 = Avx2.Add(s5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 416)), sc));
                s6 = Avx2.Add(s6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 448)), sc));
                s7 = Avx2.Add(s7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 480)), sc));
            }
            // Chunk 1 (sub-blocks 2, 3)
            {
                var qb = Avx.LoadVector256(q4 + 32);
                var u = Avx2.And(qb, mask0F);
                var sc = Vector256.Create((short)((sLo4 >> 16) & 0xFF));
                s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 512)), sc));
                s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 544)), sc));
                s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 576)), sc));
                s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 608)), sc));
                s4 = Avx2.Add(s4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 640)), sc));
                s5 = Avx2.Add(s5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 672)), sc));
                s6 = Avx2.Add(s6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 704)), sc));
                s7 = Avx2.Add(s7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 736)), sc));

                u = Avx2.And(Avx2.ShiftRightLogical(qb.AsUInt16(), 4).AsByte(), mask0F);
                sc = Vector256.Create((short)(sLo4 >> 24));
                s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 768)), sc));
                s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 800)), sc));
                s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 832)), sc));
                s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 864)), sc));
                s4 = Avx2.Add(s4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 896)), sc));
                s5 = Avx2.Add(s5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 928)), sc));
                s6 = Avx2.Add(s6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 960)), sc));
                s7 = Avx2.Add(s7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 992)), sc));
            }
            // Chunk 2 (sub-blocks 4, 5)
            {
                var qb = Avx.LoadVector256(q4 + 64);
                var u = Avx2.And(qb, mask0F);
                var sc = Vector256.Create((short)(sHi4 & 0xFF));
                s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1024)), sc));
                s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1056)), sc));
                s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1088)), sc));
                s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1120)), sc));
                s4 = Avx2.Add(s4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1152)), sc));
                s5 = Avx2.Add(s5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1184)), sc));
                s6 = Avx2.Add(s6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1216)), sc));
                s7 = Avx2.Add(s7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1248)), sc));

                u = Avx2.And(Avx2.ShiftRightLogical(qb.AsUInt16(), 4).AsByte(), mask0F);
                sc = Vector256.Create((short)((sHi4 >> 8) & 0xFF));
                s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1280)), sc));
                s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1312)), sc));
                s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1344)), sc));
                s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1376)), sc));
                s4 = Avx2.Add(s4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1408)), sc));
                s5 = Avx2.Add(s5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1440)), sc));
                s6 = Avx2.Add(s6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1472)), sc));
                s7 = Avx2.Add(s7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1504)), sc));
            }
            // Chunk 3 (sub-blocks 6, 7)
            {
                var qb = Avx.LoadVector256(q4 + 96);
                var u = Avx2.And(qb, mask0F);
                var sc = Vector256.Create((short)((sHi4 >> 16) & 0xFF));
                s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1536)), sc));
                s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1568)), sc));
                s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1600)), sc));
                s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1632)), sc));
                s4 = Avx2.Add(s4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1664)), sc));
                s5 = Avx2.Add(s5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1696)), sc));
                s6 = Avx2.Add(s6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1728)), sc));
                s7 = Avx2.Add(s7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1760)), sc));

                u = Avx2.And(Avx2.ShiftRightLogical(qb.AsUInt16(), 4).AsByte(), mask0F);
                sc = Vector256.Create((short)(sHi4 >> 24));
                s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1792)), sc));
                s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1824)), sc));
                s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1856)), sc));
                s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1888)), sc));
                s4 = Avx2.Add(s4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1920)), sc));
                s5 = Avx2.Add(s5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1952)), sc));
                s6 = Avx2.Add(s6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 1984)), sc));
                s7 = Avx2.Add(s7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 2016)), sc));
            }

            var dW = Vector128.Create(fp16[x->D]);
            var tot03 = Reduce4x256Int32(s0, s1, s2, s3);
            acc03 = Fma.MultiplyAdd(Sse.Multiply(dW, Sse.LoadVector128(p->D)), Sse2.ConvertToVector128Single(tot03), acc03);
            var tot47 = Reduce4x256Int32(s4, s5, s6, s7);
            acc47 = Fma.MultiplyAdd(Sse.Multiply(dW, Sse.LoadVector128(p->D + 4)), Sse2.ConvertToVector128Single(tot47), acc47);
        }

        Sse.Store(dst, acc03);
        Sse.Store(dst + 4, acc47);
    }

    /// <summary>Zero-split 64B-aligned 1x8 Q6_K × PanelQ8K_8 prefill GEMM: 1 sequential pointer, 0 cache-line splits!</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x8Q6_K_Packed(BlockQ6_K* x, PanelQ8K_8* p, int k, float* dst)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        var mask0F = Vector256.Create((byte)0x0F);
        var mask03 = Vector256.Create((byte)0x03);
        var acc03 = Vector128<float>.Zero;
        var acc47 = Vector128<float>.Zero;

        for (var i = 0; i < nb; i++, x++, p++)
        {
            var dW = Vector128.Create(fp16[x->D]);
            var scPtr = x->Scales;
            var sc16 = Avx2.ConvertToVector256Int16(Sse2.LoadVector128(scPtr));
            var bs = p->Bsums;

            var bias03 = Sse2.ShiftLeftLogical(Reduce4x256Int32(
                Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(bs)),
                Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(bs + 16)),
                Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(bs + 32)),
                Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(bs + 48))), 5);
            acc03 = Fma.MultiplyAddNegated(Sse.Multiply(dW, Sse.LoadVector128(p->D)), Sse2.ConvertToVector128Single(bias03), acc03);
            var bias47 = Sse2.ShiftLeftLogical(Reduce4x256Int32(
                Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(bs + 64)),
                Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(bs + 80)),
                Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(bs + 96)),
                Avx2.MultiplyAddAdjacent(sc16, Avx.LoadVector256(bs + 112))), 5);
            acc47 = Fma.MultiplyAddNegated(Sse.Multiply(dW, Sse.LoadVector128(p->D + 4)), Sse2.ConvertToVector128Single(bias47), acc47);

            var s0 = Vector256<int>.Zero;
            var s1 = Vector256<int>.Zero;
            var s2 = Vector256<int>.Zero;
            var s3 = Vector256<int>.Zero;
            var s4 = Vector256<int>.Zero;
            var s5 = Vector256<int>.Zero;
            var s6 = Vector256<int>.Zero;
            var s7 = Vector256<int>.Zero;

            var qlBase = x->Ql;
            var qhBase = x->Qh;
            var pqBase = p->Qs;

            for (var n = 0; n < 2; n++)
            {
                var ql = qlBase + n * 64;
                var qhv = Avx.LoadVector256(qhBase + n * 32);
                var sc = scPtr + n * 8;
                var pq = pqBase + n * 1024;

                var ql0 = Avx.LoadVector256(ql);
                var u = Avx2.Or(Avx2.And(ql0, mask0F), Avx2.ShiftLeftLogical(Avx2.And(qhv, mask03).AsUInt16(), 4).AsByte());
                var scV = Vector256.Create(Vector128.Create((short)sc[0]), Vector128.Create((short)sc[1]));
                s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq)), scV));
                s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 32)), scV));
                s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 64)), scV));
                s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 96)), scV));
                s4 = Avx2.Add(s4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 128)), scV));
                s5 = Avx2.Add(s5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 160)), scV));
                s6 = Avx2.Add(s6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 192)), scV));
                s7 = Avx2.Add(s7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 224)), scV));

                u = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql0.AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 4).AsByte(), mask03).AsUInt16(), 4).AsByte());
                scV = Vector256.Create(Vector128.Create((short)sc[4]), Vector128.Create((short)sc[5]));
                s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 512)), scV));
                s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 544)), scV));
                s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 576)), scV));
                s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 608)), scV));
                s4 = Avx2.Add(s4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 640)), scV));
                s5 = Avx2.Add(s5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 672)), scV));
                s6 = Avx2.Add(s6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 704)), scV));
                s7 = Avx2.Add(s7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 736)), scV));

                var ql1 = Avx.LoadVector256(ql + 32);
                u = Avx2.Or(Avx2.And(ql1, mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 2).AsByte(), mask03).AsUInt16(), 4).AsByte());
                scV = Vector256.Create(Vector128.Create((short)sc[2]), Vector128.Create((short)sc[3]));
                s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 256)), scV));
                s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 288)), scV));
                s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 320)), scV));
                s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 352)), scV));
                s4 = Avx2.Add(s4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 384)), scV));
                s5 = Avx2.Add(s5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 416)), scV));
                s6 = Avx2.Add(s6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 448)), scV));
                s7 = Avx2.Add(s7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 480)), scV));

                u = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql1.AsUInt16(), 4).AsByte(), mask0F), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 6).AsByte(), mask03).AsUInt16(), 4).AsByte());
                scV = Vector256.Create(Vector128.Create((short)sc[6]), Vector128.Create((short)sc[7]));
                s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 768)), scV));
                s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 800)), scV));
                s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 832)), scV));
                s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 864)), scV));
                s4 = Avx2.Add(s4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 896)), scV));
                s5 = Avx2.Add(s5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 928)), scV));
                s6 = Avx2.Add(s6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 960)), scV));
                s7 = Avx2.Add(s7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pq + 992)), scV));
            }

            var tot03 = Reduce4x256Int32(s0, s1, s2, s3);
            acc03 = Fma.MultiplyAdd(Sse.Multiply(dW, Sse.LoadVector128(p->D)), Sse2.ConvertToVector128Single(tot03), acc03);
            var tot47 = Reduce4x256Int32(s4, s5, s6, s7);
            acc47 = Fma.MultiplyAdd(Sse.Multiply(dW, Sse.LoadVector128(p->D + 4)), Sse2.ConvertToVector128Single(tot47), acc47);
        }

        Sse.Store(dst, acc03);
        Sse.Store(dst + 4, acc47);
    }

    /// <summary>Zero-split 64B-aligned 1x8 Q5_0 × PanelQ81_8 prefill GEMM: 1 sequential pointer, aligned D/S vector loads!</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x8Q5_0_Packed(BlockQ5_0* x, PanelQ81_8* p, int k, float* dst)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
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
        var ones = Vector256.Create((short)1);

        var acc03 = Vector128<float>.Zero;
        var acc47 = Vector128<float>.Zero;
        var bias03 = Vector128<float>.Zero;
        var bias47 = Vector128<float>.Zero;

        for (var i = 0; i < nb; i++, x++, p++)
        {
            var q128 = Sse2.LoadVector128(x->Qs);
            var qLow = Avx2.And(Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()), mask0F);
            var h = Avx2.And(Avx2.CompareEqual(Avx2.And(Avx2.Shuffle(Vector256.Create(Unsafe.ReadUnaligned<int>(x->Qh)).AsByte(), byteShuffle), bitMask), bitMask), sixteen);
            var u5 = Avx2.Or(qLow, h);
            var dw = Vector128.Create(fp16[x->D]);
            var pq = p->Qs;

            var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(pq)), ones);
            var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(pq + 32)), ones);
            var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(pq + 64)), ones);
            var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(pq + 96)), ones);
            var tot03 = Reduce4x256Int32(p0, p1, p2, p3);
            acc03 = Fma.MultiplyAdd(Sse.Multiply(dw, Sse.LoadVector128(p->D)), Sse2.ConvertToVector128Single(tot03), acc03);
            bias03 = Fma.MultiplyAdd(dw, Sse.LoadVector128(p->S), bias03);

            var p4 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(pq + 128)), ones);
            var p5 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(pq + 160)), ones);
            var p6 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(pq + 192)), ones);
            var p7 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, Avx.LoadVector256(pq + 224)), ones);
            var tot47 = Reduce4x256Int32(p4, p5, p6, p7);
            acc47 = Fma.MultiplyAdd(Sse.Multiply(dw, Sse.LoadVector128(p->D + 4)), Sse2.ConvertToVector128Single(tot47), acc47);
            bias47 = Fma.MultiplyAdd(dw, Sse.LoadVector128(p->S + 4), bias47);
        }

        var v16 = Vector128.Create(16f);
        Sse.Store(dst, Fma.MultiplyAddNegated(v16, bias03, acc03));
        Sse.Store(dst + 4, Fma.MultiplyAddNegated(v16, bias47, acc47));
    }

    /// <summary>Zero-split 64B-aligned 1x8 Q8_0 × PanelQ81_8 prefill GEMM.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x8Q8_0_Packed(BlockQ8_0* x, PanelQ81_8* p, int k, float* dst)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        var ones = Vector256.Create((short)1);
        var acc03 = Vector128<float>.Zero;
        var acc47 = Vector128<float>.Zero;

        for (var i = 0; i < nb; i++, x++, p++)
        {
            var vx = Avx.LoadVector256(x->Qs);
            var absVx = Avx2.Abs(vx);
            var dw = Vector128.Create(fp16[x->D]);
            var pq = p->Qs;

            var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(pq), vx)), ones);
            var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(pq + 32), vx)), ones);
            var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(pq + 64), vx)), ones);
            var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(pq + 96), vx)), ones);
            acc03 = Fma.MultiplyAdd(Sse.Multiply(dw, Sse.LoadVector128(p->D)), Sse2.ConvertToVector128Single(Reduce4x256Int32(p0, p1, p2, p3)), acc03);

            var p4 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(pq + 128), vx)), ones);
            var p5 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(pq + 160), vx)), ones);
            var p6 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(pq + 192), vx)), ones);
            var p7 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absVx, Avx2.Sign(Avx.LoadVector256(pq + 224), vx)), ones);
            acc47 = Fma.MultiplyAdd(Sse.Multiply(dw, Sse.LoadVector128(p->D + 4)), Sse2.ConvertToVector128Single(Reduce4x256Int32(p4, p5, p6, p7)), acc47);
        }

        Sse.Store(dst, acc03);
        Sse.Store(dst + 4, acc47);
    }

    /// <summary>Zero-split 64B-aligned 1x8 Q4_0 × PanelQ81_8 prefill GEMM.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x8Q4_0_Packed(BlockQ4_0* x, PanelQ81_8* p, int k, float* dst)
    {
        var nb = k / 32;
        var fp16 = Fp16Ptr;
        var mask0F = Vector256.Create((byte)0x0F);
        var ones = Vector256.Create((short)1);
        var acc03 = Vector128<float>.Zero;
        var acc47 = Vector128<float>.Zero;
        var bias03 = Vector128<float>.Zero;
        var bias47 = Vector128<float>.Zero;

        for (var i = 0; i < nb; i++, x++, p++)
        {
            var q128 = Sse2.LoadVector128(x->Qs);
            var u4 = Avx2.And(Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()), mask0F);
            var dw = Vector128.Create(fp16[x->D]);
            var pq = p->Qs;

            var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(pq)), ones);
            var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(pq + 32)), ones);
            var p2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(pq + 64)), ones);
            var p3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(pq + 96)), ones);
            acc03 = Fma.MultiplyAdd(Sse.Multiply(dw, Sse.LoadVector128(p->D)), Sse2.ConvertToVector128Single(Reduce4x256Int32(p0, p1, p2, p3)), acc03);
            bias03 = Fma.MultiplyAdd(dw, Sse.LoadVector128(p->S), bias03);

            var p4 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(pq + 128)), ones);
            var p5 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(pq + 160)), ones);
            var p6 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(pq + 192)), ones);
            var p7 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, Avx.LoadVector256(pq + 224)), ones);
            acc47 = Fma.MultiplyAdd(Sse.Multiply(dw, Sse.LoadVector128(p->D + 4)), Sse2.ConvertToVector128Single(Reduce4x256Int32(p4, p5, p6, p7)), acc47);
            bias47 = Fma.MultiplyAdd(dw, Sse.LoadVector128(p->S + 4), bias47);
        }

        var v8 = Vector128.Create(8f);
        Sse.Store(dst, Fma.MultiplyAddNegated(v8, bias03, acc03));
        Sse.Store(dst + 4, Fma.MultiplyAddNegated(v8, bias47, acc47));
    }

    /// <summary>Zero-split 64B-aligned 1x8 Q5_K × PanelQ8K_8 prefill GEMM.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MatMul1x8Q5_K_Packed(BlockQ5_K* x, PanelQ8K_8* p, int k, float* dst)
    {
        var nb = k / 256;
        var fp16 = Fp16Ptr;
        var mask0F = Vector256.Create((byte)0x0F);
        var sixteen = Vector256.Create((byte)16);
        var acc03 = Vector128<float>.Zero;
        var acc47 = Vector128<float>.Zero;

        for (var i = 0; i < nb; i++, x++, p++)
        {
            var ut0 = Unsafe.ReadUnaligned<uint>(x->Scales);
            var ut1 = Unsafe.ReadUnaligned<uint>(x->Scales + 4);
            var ut2 = Unsafe.ReadUnaligned<uint>(x->Scales + 8);
            var sLo4 = ut0 & 0x3F3F3F3Fu;
            var mLo4 = ut1 & 0x3F3F3F3Fu;
            var sHi4 = (ut2 & 0x0F0F0F0Fu) | ((ut0 & 0xC0C0C0C0u) >> 2);
            var mHi4 = ((ut2 >> 4) & 0x0F0F0F0Fu) | ((ut1 & 0xC0C0C0C0u) >> 2);

            var mVec8 = Sse41.ConvertToVector128Int16(Vector128.CreateScalarUnsafe((ulong)mLo4 | ((ulong)mHi4 << 32)).AsByte());
            var mDup16 = Vector256.Create(Sse2.UnpackLow(mVec8, mVec8), Sse2.UnpackHigh(mVec8, mVec8));
            var dminW = Vector128.Create(fp16[x->Dmin]);
            var bs = p->Bsums;
            var min03 = Reduce4x256Int32(
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs), mDup16),
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 16), mDup16),
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 32), mDup16),
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 48), mDup16));
            acc03 = Fma.MultiplyAddNegated(Sse.Multiply(dminW, Sse.LoadVector128(p->D)), Sse2.ConvertToVector128Single(min03), acc03);
            var min47 = Reduce4x256Int32(
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 64), mDup16),
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 80), mDup16),
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 96), mDup16),
                Avx2.MultiplyAddAdjacent(Avx.LoadVector256(bs + 112), mDup16));
            acc47 = Fma.MultiplyAddNegated(Sse.Multiply(dminW, Sse.LoadVector128(p->D + 4)), Sse2.ConvertToVector128Single(min47), acc47);

            var ql = x->Qs;
            var qhVec = Avx.LoadVector256(x->Qh);
            var pq = p->Qs;
            var s0 = Vector256<int>.Zero; var s1 = Vector256<int>.Zero; var s2 = Vector256<int>.Zero; var s3 = Vector256<int>.Zero;
            var s4 = Vector256<int>.Zero; var s5 = Vector256<int>.Zero; var s6 = Vector256<int>.Zero; var s7 = Vector256<int>.Zero;

            byte u1 = 1, u2 = 2;
            for (var j = 0; j < 4; j++, u1 <<= 2, u2 <<= 2)
            {
                var scPair = j < 2 ? (sLo4 >> (j * 16)) : (sHi4 >> ((j - 2) * 16));
                var qb = Avx.LoadVector256(ql + j * 32);
                var pqj = pq + j * 512;

                var v1 = Vector256.Create(u1);
                var u = Avx2.Or(Avx2.And(qb, mask0F), Avx2.And(Avx2.CompareEqual(Avx2.And(qhVec, v1), v1), sixteen));
                var sc = Vector256.Create((short)(scPair & 0xFF));
                s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj)), sc));
                s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 32)), sc));
                s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 64)), sc));
                s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 96)), sc));
                s4 = Avx2.Add(s4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 128)), sc));
                s5 = Avx2.Add(s5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 160)), sc));
                s6 = Avx2.Add(s6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 192)), sc));
                s7 = Avx2.Add(s7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 224)), sc));

                var v2 = Vector256.Create(u2);
                u = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(qb.AsUInt16(), 4).AsByte(), mask0F), Avx2.And(Avx2.CompareEqual(Avx2.And(qhVec, v2), v2), sixteen));
                sc = Vector256.Create((short)((scPair >> 8) & 0xFF));
                s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 256)), sc));
                s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 288)), sc));
                s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 320)), sc));
                s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 352)), sc));
                s4 = Avx2.Add(s4, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 384)), sc));
                s5 = Avx2.Add(s5, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 416)), sc));
                s6 = Avx2.Add(s6, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 448)), sc));
                s7 = Avx2.Add(s7, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx.LoadVector256(pqj + 480)), sc));
            }

            var dW = Vector128.Create(fp16[x->D]);
            acc03 = Fma.MultiplyAdd(Sse.Multiply(dW, Sse.LoadVector128(p->D)), Sse2.ConvertToVector128Single(Reduce4x256Int32(s0, s1, s2, s3)), acc03);
            acc47 = Fma.MultiplyAdd(Sse.Multiply(dW, Sse.LoadVector128(p->D + 4)), Sse2.ConvertToVector128Single(Reduce4x256Int32(s4, s5, s6, s7)), acc47);
        }

        Sse.Store(dst, acc03);
        Sse.Store(dst + 4, acc47);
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

    /// <summary>Names the methods that the first prompt needs for weights of this format.</summary>
    internal static void AddFirstMethods(KernelPreparation list, GgmlType type)
    {
        list.Add(typeof(GgmlQuant), nameof(DequantizeRow), nameof(VecDotF32));
        if (GgmlTypeInfo.IsKQuant(type)) list.Add(typeof(GgmlQuant), nameof(QuantizeRowQ8_K));
        else if (GgmlTypeInfo.IsBlock32(type)) list.Add(typeof(GgmlQuant), nameof(QuantizeRowQ8_1));
        else list.Add(typeof(GgmlQuant), nameof(VecDot));
        switch (type)
        {
            case GgmlType.Q8_0: list.Add(typeof(GgmlQuant), nameof(DequantizeQ8_0)); break;
            case GgmlType.F16: list.Add(typeof(GgmlQuant), nameof(VecDotF16), nameof(Fp16ToFp32Bulk)); break;
            case GgmlType.BF16: list.Add(typeof(GgmlQuant), nameof(VecDotBF16)); break;
        }
    }
}
