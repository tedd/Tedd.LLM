// Purpose: verify the look-ahead of the worker pool: a worker that waits loads the weights of the next operations.
// Responsibilities: prove that the weight sequence of a model has the order of a decode step, that each worker loads the rows that it computes, that the logits do not depend
// on the look-ahead, and that no worker reads weights after their release.
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed unsafe class LookAheadTests : IDisposable
{
    private readonly long _lookAheadBytes = CpuWorkerPool.LookAheadBytes;

    public void Dispose() => CpuWorkerPool.LookAheadBytes = _lookAheadBytes;

    private static void WithModel(string arch, Action<LlmWeights> test)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"look-ahead-{arch}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, GgmlType.Q4_K);
            using var weights = LlmWeights.Load(path);
            test(weights);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData("llama")]
    [InlineData("qwen2")]
    [InlineData("qwen3")]
    [InlineData("qwen35")]
    [InlineData("lfm2")]
    [InlineData("gemma4")]
    public void TheSequenceHasTheOrderOfADecodeStep(string arch) => WithModel(arch, weights =>
    {
        using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 2, BatchThreads = 2 });
        Assert.True(weights.DecodeDispatches > weights.Params.BlockCount);
        using var seq = engine.CreateSequence();
        var logits = new float[weights.Params.VocabSize];
        engine.ForwardTokens(seq, [4], logits);
        foreach (var tokens in new[] { new[] { 5 }, [6, 7, 8], [9] })
        {
            var before = CpuWorkerPool.Shared.DispatchesInOrder;
            engine.ForwardTokens(seq, tokens, logits);
            Assert.Equal(weights.DecodeDispatches, CpuWorkerPool.Shared.DispatchesInOrder - before);
        }
    });

    [Theory]
    [InlineData("llama")]
    [InlineData("qwen35")]
    [InlineData("gemma4")]
    public void TheLogitsDoNotDependOnTheLookAhead(string arch) => WithModel(arch, weights =>
    {
        float[] expected = null;
        foreach (var bytes in new long[] { 0, 1, 1000, 64 * 1024, 100_000_000 }) // The last one goes many times around the sequence.
        {
            CpuWorkerPool.LookAheadBytes = bytes;
            using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 4, BatchThreads = 4 });
            using var seq = engine.CreateSequence();
            var logits = new float[4 * weights.Params.VocabSize];
            for (var i = 0; i < 4; i++) engine.ForwardTokens(seq, [4 + i], logits.AsSpan(i * weights.Params.VocabSize, weights.Params.VocabSize));
            expected ??= logits;
            Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(logits.AsSpan())), $"{arch}, {bytes} bytes");
        }
    });

    [Fact]
    public void AWorkerLoadsTheRowsOfItsUnits()
    {
        var rng = new Random(7);
        for (var i = 0; i < 2000; i++)
        {
            int workers = rng.Next(1, 33), unitsPerWorker = rng.Next(1, 65), rows = rng.Next(workers * CpuWorkerPool.UnitRowGroup, 5000);
            Assert.Equal(0, CpuWorkerPool.FirstRowOf(0, workers, rows));
            Assert.Equal(rows, CpuWorkerPool.FirstRowOf(workers, workers, rows));
            for (var w = 0; w < workers; w++)
            {
                Assert.True(CpuWorkerPool.FirstRowOf(w, workers, rows) < CpuWorkerPool.FirstRowOf(w + 1, workers, rows), "Each worker has rows.");
                Assert.Equal(CpuWorkerPool.FirstRowOf(w, workers, rows), CpuWorkerPool.FirstRowOf(w * unitsPerWorker, workers * unitsPerWorker, rows));
            }
        }
    }

    /// <summary>The system unmaps the memory of the matrices when it is released. A worker that still reads them stops the test process.</summary>
    [Fact]
    public void NoWorkerReadsReleasedWeights()
    {
        const int k = 1024, rows = 2048;
        var threads = Math.Clamp(Environment.ProcessorCount, 2, 8);
        var rowBytes = GgmlTypeInfo.RowBytes(GgmlType.Q8_0, k);
        var x = new float[k];
        var y = new float[rows];
        CpuWorkerPool.LookAheadBytes = 100_000_000; // The workers never complete the look-ahead.
        for (var i = 0; i < 300; i++)
        {
            var memory = (byte*)NativeMemory.AllocZeroed((nuint)(2 * rows * rowBytes));
            GgufTensorInfo Matrix(int n) => new("w", [k, rows], GgmlType.Q8_0, 0, rows * rowBytes, rowBytes, memory + n * rows * rowBytes);
            GgufTensorInfo first = Matrix(0), second = Matrix(1);
            using (var sequence = new WeightSequence())
            {
                sequence.Add(paired: false, first);
                sequence.Add(paired: false, second);
                sequence.Link();
                fixed (float* px = x, py = y)
                {
                    CpuTensorOps.MatVec(first, px, py, threads);
                    if (i % 2 == 0) CpuTensorOps.MatVec(second, px, py, threads);
                }
            }
            CpuWorkerPool.Shared.WaitForLateWorkers();
            NativeMemory.Free(memory);
        }
    }
}
