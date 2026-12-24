// Purpose: prove that a file whose tensors do not agree with its metadata gives an error at the load, and not a wrong text or a stop of the process.
using System.Buffers.Binary;
using System.Text;
using Tedd.LLM.Gguf;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed class DamagedModelTests
{
    private static void WithModel(string arch, Action<string, byte[]> test, int vocab = 64)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"damaged-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, vocab: vocab);
            test(path, File.ReadAllBytes(path));
        }
        finally { File.Delete(path); }
    }

    /// <summary>The position after the name of a tensor: number of dimensions, dimensions, type.</summary>
    private static int FindInfo(byte[] file, string name)
    {
        byte[] text = [.. BitConverter.GetBytes((ulong)name.Length), .. Encoding.UTF8.GetBytes(name)];
        var at = file.AsSpan().IndexOf(text);
        Assert.True(at > 0, name);
        return at + text.Length;
    }

    private static Exception Load(string path, byte[] file)
    {
        File.WriteAllBytes(path, file);
        return Record.Exception(() => LlmWeights.Load(path).Dispose());
    }

    [Theory]
    [InlineData("llama")]
    [InlineData("qwen2")]
    [InlineData("qwen3")]
    [InlineData("qwen35")]
    [InlineData("qwen35-joined")]
    [InlineData("lfm2")]
    [InlineData("gemma4")]
    public void EachTensorMustHaveTheSizeAndTheTypeOfTheModel(string arch) => WithModel(arch, (path, good) =>
    {
        string[] names;
        using (var file = GgufFile.Open(path)) names = [.. file.Tensors.Keys];
        Assert.Null(Load(path, good));
        foreach (var name in names)
        {
            var at = FindInfo(good, name);
            var dimensions = BinaryPrimitives.ReadInt32LittleEndian(good.AsSpan(at));
            for (var d = 0; d < dimensions; d++)
            {
                var bad = (byte[])good.Clone();
                var size = bad.AsSpan(at + 4 + 8 * d);
                BinaryPrimitives.WriteInt64LittleEndian(size, BinaryPrimitives.ReadInt64LittleEndian(size) - 1);
                Assert.True(Load(path, bad) is InvalidDataException e && e.Message.Contains(name, StringComparison.Ordinal), $"{name}, dimension {d}");
            }

            var other = (byte[])good.Clone();
            BinaryPrimitives.WriteInt32LittleEndian(other.AsSpan(at + 4 + 8 * dimensions), (int)GgmlType.I16);
            Assert.True(Load(path, other) is InvalidDataException or NotSupportedException, name + ", type");

            other = (byte[])good.Clone();
            other[at - 1] ^= 1; // Another name: the tensor is missing. The output norm has two names.
            Assert.True(Load(path, other) is InvalidDataException or NotSupportedException || name == "rope_freqs.weight", name + ", missing");
        }
    });

    [Theory]
    [InlineData(1L << 62)]
    [InlineData(1L << 61)]
    [InlineData(long.MaxValue)]
    public void AnImpossibleSizeIsRefused(long size) => WithModel("llama", (path, file) =>
    {
        BinaryPrimitives.WriteInt64LittleEndian(file.AsSpan(FindInfo(file, "output_norm.weight") + 4), size);
        Assert.IsType<InvalidDataException>(Load(path, file));
        Assert.Throws<InvalidDataException>(() => GgufFile.Open(path)); // Already the reader of the file refuses it.
    });

    [Fact]
    public void ADamagedPredictionBlockIsNotUsed() => WithModel("qwen35-mtp", (path, good) =>
    {
        string[] names;
        using (var file = GgufFile.Open(path)) names = [.. file.Tensors.Keys.Where(n => n.StartsWith("blk.4.", StringComparison.Ordinal))];
        Assert.True(names.Length > 12);
        using (var weights = LlmWeights.Load(path)) Assert.NotNull(weights.Nextn);
        foreach (var name in names)
        {
            var bad = (byte[])good.Clone();
            var size = bad.AsSpan(FindInfo(bad, name) + 4);
            BinaryPrimitives.WriteInt64LittleEndian(size, BinaryPrimitives.ReadInt64LittleEndian(size) - 1);
            File.WriteAllBytes(path, bad);
            using var weights = LlmWeights.Load(path);
            Assert.True(weights.Nextn == null, name);
        }
    });

    [Fact]
    public void ATokenOutsideOfTheVocabularyChangesNothing() => WithModel("llama", (path, _) =>
    {
        using var weights = LlmWeights.Load(path);
        using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 1, BatchThreads = 1 });
        using var seq = engine.CreateSequence();
        var logits = new float[64];
        foreach (var token in new[] { 64, -1, int.MaxValue })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => engine.ForwardTokens(seq, [5, token], logits));
            Assert.Equal(0, seq.TokenCount);
        }
        engine.ForwardTokens(seq, [5, 63], logits);
        Assert.Equal(2, seq.TokenCount);
    });

    [Fact]
    public void ATensorThatTheEngineWouldIgnoreIsRefused()
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"unknown-{Guid.NewGuid():N}.gguf");
        try
        {
            foreach (var (name, isKnown) in new[] { ("blk.0.attn_output.bias", false), ("blk.1.ffn_up.bias", false), ("output.bias", false), ("v.blk.0.ln1.weight", true), ("mm.0.weight", true) })
            {
                ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, "llama", extraTensor: (name, 64));
                if (isKnown) LlmWeights.Load(path).Dispose(); // Other parts of a model for images
                else Assert.Contains(name, Assert.Throws<NotSupportedException>(() => LlmWeights.Load(path)).Message);
            }
        }
        finally { File.Delete(path); }
    }
}
