// Purpose: compare the products of the less frequent weight types with a scalar sum, and run whole models with joined matrices and a prediction block in these types.
using System.Runtime.InteropServices;
using System.Text;
using System.Buffers.Binary;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;
using Matrix = Tedd.LLM.Tests.SmallBatchDecodeTests.Matrix;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed unsafe class RareWeightTypeTests
{
    public static TheoryData<GgmlType> Rare() => [GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.IQ3_S, GgmlType.IQ3_XXS, GgmlType.IQ2_S, GgmlType.IQ2_XS, GgmlType.IQ2_XXS,
        GgmlType.Q2_K, GgmlType.Q3_K, GgmlType.Q4_1, GgmlType.Q5_1];

    private static bool Same(ReadOnlySpan<float> a, ReadOnlySpan<float> b) => MemoryMarshal.AsBytes(a).SequenceEqual(MemoryMarshal.AsBytes(b));

    [Theory]
    [MemberData(nameof(Rare))]
    public void ProductsAgainstScalar(GgmlType type)
    {
        const int Max = 17;
        int[] widths = GgmlTypeInfo.IsKQuant(type) ? [256, 1024, 1280, 2304] : [32, 96, 1024, 1056, 2272];
        foreach (var k in widths)
        foreach (var rows in new[] { 1, 7, 8, 9, 15, 16, 21, 64, 77, 136 })
        {
            var x = new float[Max * k];
            var rng = new Random(k + rows);
            for (var i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 4 - 2);
            using var plain = new Matrix(type, rows, k, 5);
            using var copy = new Matrix(type, rows, k, 5, interleave: true);
            // Reference with exact weights
            var row = new float[k];
            var reference = new double[Max * rows];
            var size = new double[Max * rows];
            fixed (float* pr = row)
                for (var r = 0; r < rows; r++)
                {
                    GgmlQuant.DequantizeRow(type, plain.Info.GetRowPointer(r), pr, k);
                    for (var t = 0; t < Max; t++)
                        for (var c = 0; c < k; c++) { double p = (double)row[c] * x[t * k + c]; reference[t * rows + r] += p; size[t * rows + r] += p * p; }
                }
            float[] large = null;
            foreach (var w in new[] { plain, copy })
            {
                float[] first = null;
                foreach (var threads in new[] { 1, 2, 3, 5, 8 })
                foreach (var n in new[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 17 })
                {
                    var y = new float[n * rows + 8];
                    Array.Fill(y, float.NaN);
                    fixed (float* px = x, py = y) CpuTensorOps.MatMul(w.Info, px, py, n, threads);
                    for (var i = n * rows; i < y.Length; i++) Assert.True(float.IsNaN(y[i]), "written after the end");
                    for (var i = 0; i < n * rows; i++)
                        Assert.True(Math.Abs(y[i] - reference[i]) <= 0.05 * Math.Sqrt(size[i]) + 1e-4, $"{type} k={k} rows={rows} n={n} thr={threads} i={i}: {y[i]} {reference[i]}");
                    if (n < 8)
                    {
                        if (first == null) { first = new float[7 * rows]; fixed (float* px = x, pf = first) for (var t = 0; t < 7; t++) CpuTensorOps.MatVec(w.Info, px + t * k, pf + t * rows, 1); }
                        Assert.True(Same(first.AsSpan(0, n * rows), y.AsSpan(0, n * rows)), $"small bits {type} k={k} rows={rows} n={n} thr={threads}");
                    }
                    else
                    {
                        if (n == 17) { large ??= y; Assert.True(Same(large.AsSpan(0, n * rows), y.AsSpan(0, n * rows)), $"large bits {type} k={k} rows={rows} thr={threads}"); }
                    }
                }
            }
        }
    }

    [Theory]
    [MemberData(nameof(Rare))]
    public void JoinedModelWithMtp(GgmlType type)
    {
        foreach (var arch in new[] { "qwen35-mtp-joined", "qwen35-equal-mtp-joined" })
            WithFile(arch, type, null, path =>
            {
                foreach (var repack in new[] { true, false })
                {
                    float[] expected = null;
                    foreach (var threads in new[] { 1, 3, 8 })
                    foreach (var n in new[] { 1, 2, 5, 7 })
                    {
                        using var weights = LlmWeights.Load(path);
                        Assert.NotNull(weights.Nextn);
                        using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = threads, BatchThreads = threads, MultiTokenPrediction = true, RepackWeights = repack });
                        using var seq = engine.CreateSequence();
                        var logits = new float[64];
                        for (var at = 0; at < 14;)
                        {
                            var c = Math.Min(n, 14 - at);
                            engine.ForwardTokens(seq, Enumerable.Range(at + 4, c).ToArray(), logits);
                            at += c;
                        }
                        expected ??= logits;
                        Assert.DoesNotContain(logits, float.IsNaN);
                        Assert.True(Same(expected, logits), $"{arch} {type} repack={repack} thr={threads} n={n}");
                    }
                }
            });
    }

    internal static void WithFile(string arch, GgmlType type, Action<byte[]> change, Action<string> test, int repeats = 1)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"rare-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type, repeats);
            if (change != null) { var d = File.ReadAllBytes(path); change(d); File.WriteAllBytes(path, d); }
            test(path);
        }
        finally { File.Delete(path); }
    }

    private static int Find(byte[] d, string name)
    {
        var n = Encoding.UTF8.GetBytes(name);
        var key = new byte[8 + n.Length];
        BinaryPrimitives.WriteInt64LittleEndian(key, n.Length);
        n.CopyTo(key, 8);
        var at = d.AsSpan().IndexOf(key);
        Assert.True(at >= 0, name);
        return at + key.Length; // number of dimensions
    }

    [Theory]
    [InlineData(2, true)]
    [InlineData(5, false)]
    [InlineData(-1, false)]
    public void OtherNumbersOfPredictionBlocks(int blocks, bool loads) => WithFile("qwen35-mtp", GgmlType.Q4_K, d =>
        BinaryPrimitives.WriteInt32LittleEndian(d.AsSpan(Find(d, "qwen35.nextn_predict_layers") + 4), blocks), path =>
    {
        if (!loads) { Assert.ThrowsAny<Exception>(() => { using var bad = LlmWeights.Load(path); }); return; }
        using var w = LlmWeights.Load(path);
        Assert.Equal(3, w.Params.BlockCount);
        Assert.Null(w.Nextn);
        using var engine = new LlmEngine(w, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 3, BatchThreads = 3, MultiTokenPrediction = true });
        using var seq = engine.CreateSequence();
        var logits = new float[64];
        engine.ForwardTokens(seq, [4, 5, 6, 7, 8, 9, 10, 11, 12], logits);
        engine.ForwardTokens(seq, [13], logits);
        Assert.DoesNotContain(logits, float.IsNaN);
    });
}
