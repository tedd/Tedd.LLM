// Purpose: prove that a generation does not change when the engine computes only the logits that the sampler selects.
// Responsibilities: the selection of each kind of sampler, and complete generations with a vocabulary for which the engine uses the two-stage output layer.
// Design intent: the reference is a sampler with the same seed that reads all logits, or the same request before the engine has made its sketch of the output matrix.
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Tedd.LLM.Tests;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class LogitSelectionTests
{
    private static async Task WithFileAsync(string arch, int vocab, Func<string, string, Task> test)
    {
        var dir = Path.Combine(AppContext.BaseDirectory, $"selection-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            var path = Path.Combine(dir, "model.gguf");
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, GgmlType.Q4_K, vocab: vocab);
            await test(dir, path);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static readonly (string Name, SamplingParams Params, bool Selects)[] Samplers =
    [
        ("greedy", new() { Temperature = 0f, RepeatPenalty = 1f }, true),
        ("greedy top-k 1", new() { TopK = 1, RepeatPenalty = 1f }, true),
        ("greedy, penalties", new() { Temperature = 0f, RepeatPenalty = 1.5f, RepeatLastN = 20 }, true),
        ("greedy, reward for repeats", new() { Temperature = 0f, RepeatPenalty = 0.8f, PresencePenalty = -0.5f, RepeatLastN = 6 }, true),
        ("top-k", new() { TopK = 5, RepeatPenalty = 1f }, true),
        ("top-k, penalties", new() { TopK = 40, RepeatPenalty = 1.2f, FrequencyPenalty = 0.3f, PresencePenalty = 0.2f, RepeatLastN = 64 }, true),
        ("top-k, typical", new() { TopK = 20, TypicalP = 0.7f, TopP = 0.9f, MinP = 0.01f, Temperature = 1.4f }, true),
        ("no top-k", new() { TopK = 0 }, false),
        ("mirostat", new() { Mirostat = 2 }, false),
        ("mirostat 1", new() { Mirostat = 1, Temperature = 0f }, false),
        ("grammar", new() { GrammarText = "root ::= (\"abcd\" | \"abce\" | \"fgh\")+", TopK = 10 }, true),
        ("greedy grammar", new() { GrammarText = "root ::= (\"abcd\" | \"abce\" | \"fgh\")+", Temperature = 0f }, true),
        ("mirostat 1, temperature", new() { Mirostat = 1, Temperature = 0.8f }, false)
    ];

    [Fact]
    public Task TheSelectionHasAllLogitsThatTheSamplerReads() => WithFileAsync("llama", 300, (_, path) =>
    {
        using var weights = LlmWeights.Load(path);
        var vocab = weights.Params.VocabSize;
        foreach (var (name, sampling, selects) in Samplers)
            for (var seed = 1; seed <= 5; seed++)
            {
                var parameters = sampling.Clone();
                parameters.Seed = seed;
                var expected = new TokenSampler(weights.Tokenizer, parameters.Clone());
                var actual = new TokenSampler(weights.Tokenizer, parameters.Clone());
                var rng = new Random(seed);
                var history = Enumerable.Range(0, 30).Select(_ => rng.Next(vocab)).ToArray();
                if (seed > 1) { expected.SeedHistory(history); actual.SeedHistory(history); }
                for (var step = 0; step < 100; step++)
                {
                    // Coarse values, thus some logits are equal.
                    var logits = Enumerable.Range(0, vocab).Select(_ => rng.Next(-40, 40) / 8f).ToArray();
                    var selection = actual.Selection();
                    Assert.Equal(selects, !selection.IsAll);
                    var masked = logits;
                    if (!selection.IsAll)
                    {
                        var always = selection.Tokens.ToArray().ToHashSet();
                        var limit = selection.TopCount == 0 ? float.PositiveInfinity : Enumerable.Range(0, vocab).Where(t => !always.Contains(t)).Select(t => logits[t]).OrderDescending().ElementAt(selection.TopCount - 1);
                        masked = Enumerable.Range(0, vocab).Select(t => always.Contains(t) || logits[t] >= limit ? logits[t] : float.NegativeInfinity).ToArray();
                    }
                    Assert.True(expected.Sample(logits) == actual.Sample(masked), $"{name}, seed {seed}, step {step}");
                }
            }
        return Task.CompletedTask;
    });

    [Theory]
    [InlineData("qwen3")]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    [InlineData("gemma4")]
    public Task GenerationsAreIdenticalBeforeAndAfterTheSketch(string arch) => WithFileAsync(arch, 8192 + 40, async (dir, path) =>
    {
        var entry = new ModelStore(Path.Combine(dir, "models"), discoverOllamaStore: false).Resolve(path);
        using var model = LoadedModel.Load(entry, 256, 0, 4, 3, TimeSpan.FromMilliseconds(-1), parallel: 3);
        Task<GenerationResult> GenerateAsync(int sampler, bool lookup, bool select = true, int seed = 3)
        {
            var sampling = Samplers[sampler].Params.Clone();
            sampling.Seed = seed + sampler;
            sampling.MaxTokens = 40;
            return GenerationRunner.GenerateAsync(model, new GenerationRequest { Prompt = "abcdefg hijk abcdefg hijk", Sampling = sampling, Lookup = lookup, SelectLogits = select, CachePrompt = false }, null, freshlyLoaded: false, CancellationToken.None);
        }

        // Without a selection, the engine makes no sketch, and all logits come from the output matrix.
        var expected = new List<int[]>();
        for (var i = 0; i < Samplers.Length; i++) expected.Add((await GenerateAsync(i, lookup: false, select: false)).GeneratedTokens);
        var sketches = model.Weights.OutputSketches;
        Assert.Equal(0, sketches.Count);

        // The states for the sketch come from different tokens, thus some generations with other seeds can be necessary.
        for (var i = 0; i < Samplers.Length; i++) Assert.Equal(expected[i], (await GenerateAsync(i, lookup: false)).GeneratedTokens);
        for (var seed = 100; seed < 200 && sketches.Count < OutputSketch.StateCount; seed++) await GenerateAsync(6, lookup: false, seed: seed);
        sketches.WaitForBuild();
        Assert.NotNull(sketches.Sketch);
        for (var round = 0; round < 3; round++)
        {
            for (var i = 0; i < Samplers.Length; i++) Assert.Equal(expected[i], (await GenerateAsync(i, lookup: round == 1)).GeneratedTokens);
            var together = await Task.WhenAll(Enumerable.Range(0, Samplers.Length).Select(i => Task.Run(() => GenerateAsync(i, lookup: true))));
            for (var i = 0; i < Samplers.Length; i++) Assert.Equal(expected[i], together[i].GeneratedTokens);
        }
    });

    [Fact]
    public void TheSelectionIsAnOption()
    {
        Assert.True(LlamaCliOptions.Parse(["-m", "a.gguf"]).SelectLogits);
        Assert.False(LlamaCliOptions.Parse(["-m", "a.gguf", "--no-logit-selection"]).SelectLogits);
        Assert.True(LlamaCliOptions.Parse(["--no-logit-selection", "--logit-selection"]).SelectLogits);
    }
}
