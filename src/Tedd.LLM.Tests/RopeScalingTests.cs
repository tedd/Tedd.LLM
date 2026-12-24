// Purpose: tests of the rotation changes that a model file requests.
// Responsibilities: which files change nothing, which are refused, and the divisors of the known kinds. NativeParityTests compares the results with llama.cpp.
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed class RopeScalingTests
{
    private const int Pairs = 8; // Of the synthetic models

    private static LlmHyperParams Load(string arch, (string, object)[] metadata = null, (string, int)? tensor = null)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"rope-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, metadata: metadata, extraTensor: tensor);
            using var weights = LlmWeights.Load(path);
            return weights.Params;
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void AFileWithoutAnEffectiveScaleKeepsTheRotation()
    {
        (string, object)[][] same =
        [
            [], [("llama.rope.scaling.type", "none"), ("llama.rope.scaling.factor", 4f)], [("llama.rope.scaling.type", "linear")], [("llama.rope.scaling.factor", 0f)],
            [("llama.rope.scaling.type", "yarn")], [("llama.rope.scaling.type", "longrope")]
        ];
        foreach (var metadata in same)
        {
            var hp = Load("llama", metadata);
            Assert.Null(hp.RopeFrequencyDivisors);
            Assert.Equal(0f, hp.AttentionScale);
        }
        Assert.Null(Load("qwen2", tensor: ("rope_freqs.weight", Pairs)).RopeFrequencyDivisors); // llama.cpp does not use it for this architecture.
    }

    [Fact]
    public void EachKindHasItsDivisors()
    {
        // The writer gives the tensor the values 1, 2, 3, ...
        Assert.Equal([1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f], Load("llama", tensor: ("rope_freqs.weight", Pairs)).RopeFrequencyDivisors);
        Assert.Equal([4f, 8f, 12f, 16f, 20f, 24f, 28f, 32f], Load("llama", [("llama.rope.scaling.factor", 4f)], ("rope_freqs.weight", Pairs)).RopeFrequencyDivisors);
        Assert.Equal(Enumerable.Repeat(4f, Pairs), Load("qwen3", [("qwen3.rope.scale_linear", 4f)]).RopeFrequencyDivisors);

        // YaRN with 128 positions, base 10000 and 16 values: the first pair keeps its frequency, and the last pairs have a quarter of it.
        var yarn = Load("llama", [("llama.rope.scaling.type", "yarn"), ("llama.rope.scaling.factor", 4f)]);
        Assert.Equal(1f, yarn.RopeFrequencyDivisors[0]);
        Assert.Equal(4f, yarn.RopeFrequencyDivisors[^1]);
        Assert.Equal(yarn.RopeFrequencyDivisors.Order(), yarn.RopeFrequencyDivisors);
        var magnitude = 1f + 0.1f * MathF.Log(4f);
        Assert.Equal(magnitude * magnitude / MathF.Sqrt(16), yarn.AttentionScale, 1e-6f);
    }

    [Fact]
    public void AnUnknownOrInvalidScaleIsAnError()
    {
        Assert.Contains("'su'", Assert.Throws<NotSupportedException>(() => Load("llama", [("llama.rope.scaling.type", "su")])).Message);
        Assert.Throws<NotSupportedException>(() => Load("llama", [("llama.rope.scaling.type", "longrope")], ("rope_factors_long.weight", Pairs)));
        Assert.Throws<InvalidDataException>(() => Load("llama", [("llama.rope.scaling.factor", -2f)]));
        Assert.Throws<InvalidDataException>(() => Load("llama", tensor: ("rope_freqs.weight", Pairs - 1)));
    }
}
