// Purpose: define GGML tensor quantization types and their exact block/byte geometry.
// Responsibilities: map GGUF tensor type IDs to block element counts, block byte sizes, and row byte calculations.
// Design intent: exact binary parity with upstream GGML quantization block formats across CPU and Vulkan backends.
namespace Tedd.LLM.Gguf;

/// <summary>GGML tensor element / quantization block type identifiers matching GGUF v2/v3.</summary>
public enum GgmlType : uint
{
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
}

/// <summary>Geometry helpers for GGML quantized and unquantized tensor blocks.</summary>
public static class GgmlTypeInfo
{
    public const int QkK = 256;
    public const int Qk0 = 32;

    /// <summary>True for the types with super-blocks of 256 columns. The CPU kernels multiply them with activations in the Q8_K format.</summary>
    internal static bool IsKQuant(GgmlType type) => type is GgmlType.Q2_K or GgmlType.Q3_K or GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K
        or GgmlType.IQ4_XS or GgmlType.IQ3_S or GgmlType.IQ3_XXS or GgmlType.IQ2_S or GgmlType.IQ2_XS or GgmlType.IQ2_XXS;

    /// <summary>True for the types with blocks of 32 columns. The CPU kernels multiply them with activations in blocks of 32 columns with one scale.</summary>
    internal static bool IsBlock32(GgmlType type) => type is GgmlType.Q4_0 or GgmlType.Q4_1 or GgmlType.Q5_0 or GgmlType.Q5_1 or GgmlType.Q8_0 or GgmlType.IQ4_NL;

    /// <summary>True for the types without quantization that a weight matrix can have.</summary>
    internal static bool IsFloat(GgmlType type) => type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16;

    /// <summary>Number of logical scalar elements packed in one quantization block.</summary>
    public static int BlockSize(GgmlType type) => type switch
    {
        GgmlType.F32 or GgmlType.F16 or GgmlType.BF16 or GgmlType.I8 or GgmlType.I16 or GgmlType.I32 or GgmlType.I64 or GgmlType.F64 => 1,
        GgmlType.Q4_0 or GgmlType.Q4_1 or GgmlType.Q5_0 or GgmlType.Q5_1 or GgmlType.Q8_0 or GgmlType.Q8_1 or GgmlType.IQ4_NL => 32,
        GgmlType.Q2_K or GgmlType.Q3_K or GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K or GgmlType.Q8_K
            or GgmlType.IQ2_XXS or GgmlType.IQ2_XS or GgmlType.IQ3_XXS or GgmlType.IQ1_S or GgmlType.IQ3_S or GgmlType.IQ2_S or GgmlType.IQ4_XS or GgmlType.IQ1_M => 256,
        _ => throw new NotSupportedException($"Unsupported GGML tensor type: {type} ({(uint)type}).")
    };

    /// <summary>Byte size of one quantization block.</summary>
    public static int TypeSize(GgmlType type) => type switch
    {
        GgmlType.F32 => 4,
        GgmlType.F16 => 2,
        GgmlType.BF16 => 2,
        GgmlType.I8 => 1,
        GgmlType.I16 => 2,
        GgmlType.I32 => 4,
        GgmlType.I64 => 8,
        GgmlType.F64 => 8,
        GgmlType.Q4_0 => 18,
        GgmlType.Q4_1 => 20,
        GgmlType.Q5_0 => 22,
        GgmlType.Q5_1 => 24,
        GgmlType.Q8_0 => 34,
        GgmlType.Q8_1 => 36,
        GgmlType.Q2_K => 84,
        GgmlType.Q3_K => 110,
        GgmlType.Q4_K => 144,
        GgmlType.Q5_K => 176,
        GgmlType.Q6_K => 210,
        GgmlType.Q8_K => 292,
        GgmlType.IQ4_NL => 18,
        GgmlType.IQ4_XS => 136,
        GgmlType.IQ3_S => 110,
        GgmlType.IQ3_XXS => 98,
        GgmlType.IQ2_S => 82,
        GgmlType.IQ2_XS => 74,
        GgmlType.IQ2_XXS => 66,
        _ => throw new NotSupportedException($"Unsupported GGML tensor type: {type} ({(uint)type}).")
    };

    /// <summary>Exact byte size of one row of <paramref name="ne0"/> elements.</summary>
    public static long RowBytes(GgmlType type, long ne0)
    {
        var bs = BlockSize(type);
        if (ne0 % bs != 0)
            throw new InvalidDataException($"Tensor row length {ne0} is not divisible by {type} block size {bs}.");
        return checked(ne0 / bs * TypeSize(type));
    }

    /// <summary>True for the types that the engine can use for matrices.</summary>
    internal static bool IsWeightType(GgmlType type) => type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16
        or GgmlType.Q4_0 or GgmlType.Q4_1 or GgmlType.Q5_0 or GgmlType.Q5_1 or GgmlType.Q8_0
        or GgmlType.Q2_K or GgmlType.Q3_K or GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K
        or GgmlType.IQ4_NL or GgmlType.IQ4_XS or GgmlType.IQ3_S or GgmlType.IQ3_XXS or GgmlType.IQ2_S or GgmlType.IQ2_XS or GgmlType.IQ2_XXS;

    /// <summary>Exact total byte size of a tensor with the given GGML dimensions.</summary>
    public static long TensorBytes(GgmlType type, long ne0, long ne1 = 1, long ne2 = 1, long ne3 = 1)
        => RowBytes(type, ne0) * ne1 * ne2 * ne3;
}
