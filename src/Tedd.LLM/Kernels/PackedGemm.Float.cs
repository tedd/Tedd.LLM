// Purpose: the floating-point part of the packed GEMM, for F32, F16 and BF16 weights.
// Responsibilities: convert and transpose 16 weight rows at a time into F32 panels, and run 16-row x 1..6-token micro-kernels.
// Design intent: as in the quantized panels, every SIMD lane belongs to one weight row, so the units, the prefetch and the output are the same code for all types.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Tedd.LLM.Kernels;

internal static unsafe partial class PackedGemm
{
    // Float panel: F32 weights [column][16 rows]. 256 columns are 16 KB, which leaves L1 space for the same columns of 6 tokens.
    private const int FBlockCols = 256;

    // 6 tokens use 12 registers for the sums, and two FMA units with a latency of 4 cycles need at least 8.
    private const int FTokens = 6;

    private interface IFloatWeights
    {
        static abstract int Bytes { get; }

        /// <summary>8 weights as F32.</summary>
        static abstract Vector256<float> Load(byte* p);

        static abstract float Value(byte* p);
    }

    private readonly struct F32Weights : IFloatWeights
    {
        public static int Bytes => 4;
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector256<float> Load(byte* p) => Avx.LoadVector256((float*)p);
        public static float Value(byte* p) => *(float*)p;
    }

    private readonly struct F16Weights : IFloatWeights
    {
        public static int Bytes => 2;
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector256<float> Load(byte* p) => GgmlQuant.Fp16ToFp32((ushort*)p);
        public static float Value(byte* p) => GgmlQuant.Fp16ToFp32(*(ushort*)p);
    }

    private readonly struct BF16Weights : IFloatWeights
    {
        public static int Bytes => 2;
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector256<float> Load(byte* p) => GgmlQuant.Bf16ToFp32((ushort*)p);
        public static float Value(byte* p) => GgmlQuant.Bf16ToFp32(*(ushort*)p);
    }

    /// <summary>Convert and transpose <paramref name="cols"/> columns of 16 rows.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackF<TW>(byte* w, long rowBytes, int cols, float* panel) where TW : struct, IFloatWeights
    {
        for (var half = 0; half < Rows; half += 8, w += 8 * rowBytes)
        {
            var p = w;
            var o = panel + half;
            var c = 0;
            for (; c <= cols - 8; c += 8, p += 8 * TW.Bytes, o += 8 * Rows)
            {
                var p3 = p + 3 * rowBytes;
                var p6 = p3 + 3 * rowBytes;
                var r0 = TW.Load(p);
                var r1 = TW.Load(p + rowBytes);
                var r2 = TW.Load(p + 2 * rowBytes);
                var r3 = TW.Load(p3);
                var r4 = TW.Load(p3 + rowBytes);
                var r5 = TW.Load(p3 + 2 * rowBytes);
                var r6 = TW.Load(p6);
                var r7 = TW.Load(p6 + rowBytes);
                var a0 = Avx.UnpackLow(r0, r1);
                var a1 = Avx.UnpackHigh(r0, r1);
                var a2 = Avx.UnpackLow(r2, r3);
                var a3 = Avx.UnpackHigh(r2, r3);
                var a4 = Avx.UnpackLow(r4, r5);
                var a5 = Avx.UnpackHigh(r4, r5);
                var a6 = Avx.UnpackLow(r6, r7);
                var a7 = Avx.UnpackHigh(r6, r7);
                Store2(o, Avx.Shuffle(a0, a2, 0x44), Avx.Shuffle(a4, a6, 0x44));
                Store2(o + Rows, Avx.Shuffle(a0, a2, 0xEE), Avx.Shuffle(a4, a6, 0xEE));
                Store2(o + 2 * Rows, Avx.Shuffle(a1, a3, 0x44), Avx.Shuffle(a5, a7, 0x44));
                Store2(o + 3 * Rows, Avx.Shuffle(a1, a3, 0xEE), Avx.Shuffle(a5, a7, 0xEE));
            }
            for (; c < cols; c++, p += TW.Bytes, o += Rows)
                for (var r = 0; r < 8; r++) o[r] = TW.Value(p + r * rowBytes);
        }

        // The low lanes are column i, and the high lanes are column i + 4.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void Store2(float* o, Vector256<float> rows0To3, Vector256<float> rows4To7)
        {
            Avx.Store(o, Avx.Permute2x128(rows0To3, rows4To7, 0x20));
            Avx.Store(o + 4 * Rows, Avx.Permute2x128(rows0To3, rows4To7, 0x31));
        }
    }

    /// <summary>acc[t][0..15] += x[t] * (the 16 rows of the panel). The tokens of <paramref name="x"/> have a distance of <see cref="FBlockCols"/> columns.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KernelF<TN>(float* w, int cols, float* x, float* acc, bool first) where TN : struct, ITokens
    {
        var a00 = Vector256<float>.Zero; var a01 = Vector256<float>.Zero;
        var a10 = Vector256<float>.Zero; var a11 = Vector256<float>.Zero;
        var a20 = Vector256<float>.Zero; var a21 = Vector256<float>.Zero;
        var a30 = Vector256<float>.Zero; var a31 = Vector256<float>.Zero;
        var a40 = Vector256<float>.Zero; var a41 = Vector256<float>.Zero;
        var a50 = Vector256<float>.Zero; var a51 = Vector256<float>.Zero;
        for (var end = x + cols; x < end; x++, w += Rows)
        {
            var w0 = Avx.LoadVector256(w);
            var w1 = Avx.LoadVector256(w + 8);
            var v = Avx.BroadcastScalarToVector256(x);
            a00 = Fma.MultiplyAdd(v, w0, a00);
            a01 = Fma.MultiplyAdd(v, w1, a01);
            if (TN.N > 1)
            {
                v = Avx.BroadcastScalarToVector256(x + FBlockCols);
                a10 = Fma.MultiplyAdd(v, w0, a10);
                a11 = Fma.MultiplyAdd(v, w1, a11);
            }
            if (TN.N > 2)
            {
                v = Avx.BroadcastScalarToVector256(x + 2 * FBlockCols);
                a20 = Fma.MultiplyAdd(v, w0, a20);
                a21 = Fma.MultiplyAdd(v, w1, a21);
            }
            if (TN.N > 3)
            {
                v = Avx.BroadcastScalarToVector256(x + 3 * FBlockCols);
                a30 = Fma.MultiplyAdd(v, w0, a30);
                a31 = Fma.MultiplyAdd(v, w1, a31);
            }
            if (TN.N > 4)
            {
                v = Avx.BroadcastScalarToVector256(x + 4 * FBlockCols);
                a40 = Fma.MultiplyAdd(v, w0, a40);
                a41 = Fma.MultiplyAdd(v, w1, a41);
            }
            if (TN.N > 5)
            {
                v = Avx.BroadcastScalarToVector256(x + 5 * FBlockCols);
                a50 = Fma.MultiplyAdd(v, w0, a50);
                a51 = Fma.MultiplyAdd(v, w1, a51);
            }
        }
        StoreOrAdd(acc, a00, a01, first);
        if (TN.N > 1) StoreOrAdd(acc + Rows, a10, a11, first);
        if (TN.N > 2) StoreOrAdd(acc + 2 * Rows, a20, a21, first);
        if (TN.N > 3) StoreOrAdd(acc + 3 * Rows, a30, a31, first);
        if (TN.N > 4) StoreOrAdd(acc + 4 * Rows, a40, a41, first);
        if (TN.N > 5) StoreOrAdd(acc + 5 * Rows, a50, a51, first);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void StoreOrAdd(float* acc, Vector256<float> low, Vector256<float> high, bool first)
        {
            if (first)
            {
                Avx.Store(acc, low);
                Avx.Store(acc + 8, high);
            }
            else
            {
                Avx.Store(acc, Avx.Add(Avx.LoadVector256(acc), low));
                Avx.Store(acc + 8, Avx.Add(Avx.LoadVector256(acc + 8), high));
            }
        }
    }
}
