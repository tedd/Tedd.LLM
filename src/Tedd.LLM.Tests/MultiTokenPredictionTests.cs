// Purpose: verify models with a block for multi-token prediction (MTP).
// Responsibilities: the block must not change the output of the model.
using Tedd.LLM.Gguf;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class MultiTokenPredictionTests
{
    [Theory]
    [InlineData("qwen35", GgmlType.F32, 1)]
    [InlineData("qwen35-equal", GgmlType.Q4_K, 2)]
    public void BlocksForPredictionAreNotAPartOfTheOutput(string arch, GgmlType type, int repeats)
    {
        Assert.Equal(Logits(arch, type, repeats, 0), Logits(arch + "-mtp", type, repeats, 1));
    }

    private static float[] Logits(string arch, GgmlType type, int repeats, int blocks)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synth-{arch}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type, repeats);
            using var weights = LlmWeights.Load(path);
            Assert.Equal(4 * repeats, weights.Params.BlockCount);
            Assert.Equal(blocks, weights.Params.NextnBlockCount);
            Assert.Equal(weights.Params.BlockCount, weights.Layers.Length);
            using var engine = new LlmEngine(weights, maxContextTokens: 64, decodeThreads: 2, batchThreads: 2);
            using var seq = engine.CreateSequence();
            var logits = new float[weights.Params.VocabSize * 2];
            engine.ForwardTokens(seq, [1, 4, 5, 6, 7, 8, 9, 10, 11, 12], logits);
            engine.ForwardTokens(seq, [13], logits.AsSpan(weights.Params.VocabSize));
            Assert.DoesNotContain(logits, float.IsNaN);
            return logits;
        }
        finally { File.Delete(path); }
    }
}
