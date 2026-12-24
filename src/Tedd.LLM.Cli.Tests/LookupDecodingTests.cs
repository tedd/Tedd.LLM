// Purpose: prove that lookup decoding (speculative decoding by n-gram lookup) does not change any result of a generation.
// Responsibilities: compare text, streamed chunks, stop reason and cached prefix with and without lookup, for all samplers and for conversations that reuse the KV prefix.
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Cli.Server;
using Tedd.LLM.Gguf;
using Tedd.LLM.Tests;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

/// <summary>Tests that must own the shared CPU worker pool: a projection that finds the pool busy can use another kernel, which changes the last bits of the logits.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class WorkerPoolOwnerCollection
{
    public const string Name = "WorkerPoolOwner";
}

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class LookupDecodingTests
{
    private const int Context = 128;
    private const string Repetitive = "abcdefg hijk abcdefg hijk abcdefg";

    internal static async Task WithModelsAsync(int count, Func<LoadedModel[], Task> test, int? parallel = null, int context = Context, string arch = null)
    {
        var dir = Path.Combine(AppContext.BaseDirectory, $"lookup-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        var models = new LoadedModel[count];
        try
        {
            var path = Path.Combine(dir, "tiny.gguf");
            if (arch == null) TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(path);
            else ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, GgmlType.F32);
            var entry = new ModelStore(Path.Combine(dir, "models"), discoverOllamaStore: false).Resolve(path);
            for (var i = 0; i < count; i++) models[i] = LoadedModel.Load(entry, context, 0, 4, 3, TimeSpan.FromMilliseconds(-1), parallel: parallel);
            await test(models);
        }
        finally
        {
            foreach (var model in models) model?.Dispose();
            Directory.Delete(dir, recursive: true);
        }
    }

    private static async Task<(GenerationResult Result, List<string> Chunks)> GenerateAsync(LoadedModel model, string prompt, SamplingParams sampling, bool lookup)
    {
        var chunks = new List<string>();
        var result = await GenerationRunner.GenerateAsync(
            model,
            new GenerationRequest { Prompt = prompt, Sampling = sampling.Clone(), Lookup = lookup },
            chunk => { chunks.Add(chunk); return Task.CompletedTask; },
            freshlyLoaded: false,
            CancellationToken.None);
        return (result, chunks);
    }

    public static TheoryData<string, string> Samplers()
    {
        var data = new TheoryData<string, string>();
        foreach (var arch in (string[])[null, "qwen35", "qwen35-equal", "lfm2"])
            foreach (var sampler in (string[])["greedy", "penalties", "seeded", "seeded-penalties", "mirostat", "grammar", "seeded-grammar", "stop", "short", "until-full"])
                data.Add(sampler, arch);
        return data;
    }

    internal static SamplingParams CreateSampling(string name, int seed)
    {
        var s = new SamplingParams { Temperature = 0f, RepeatPenalty = 1f, MaxTokens = 60, Seed = seed };
        switch (name)
        {
            case "penalties": s.RepeatPenalty = 1.1f; s.FrequencyPenalty = 0.1f; s.PresencePenalty = 0.1f; break;
            case "seeded": case "stop": s.Temperature = 0.3f; break;
            case "seeded-penalties": s.Temperature = 0.5f; s.RepeatPenalty = 1.05f; s.RepeatLastN = 16; break;
            case "mirostat": s.Temperature = 0.5f; s.Mirostat = 2; break;
            case "grammar": s.GrammarText = "root ::= (\"abcd\" | \"abce\" | \"fgh\")+"; break;
            case "seeded-grammar": s.Temperature = 0.7f; s.GrammarText = "root ::= (\"abcd\" | \"abce\" | \"fgh\")+"; break;
            case "short": s.MaxTokens = 1 + seed % 5; break;
            case "until-full": s.MaxTokens = -1; break;
        }
        return s;
    }

    [Theory]
    [MemberData(nameof(Samplers))]
    public Task ConversationsAreIdenticalWithAndWithoutLookup(string sampler, string arch) => WithModelsAsync(2, async models =>
    {
        models[1].Engine.DraftCost.Fixed = 0.1f; // In a pass of this small model, one more token costs too much for drafts.
        int accepted = 0, stopped = 0;
        for (var seed = 1; seed <= 12; seed++)
        {
            var conversation = seed % 3 == 0 ? "a quick brown fox" : Repetitive;
            for (var turn = 0; turn < 3; turn++)
            {
                var sampling = CreateSampling(sampler, seed);
                if (sampler == "stop")
                {
                    // The part of the real text that occurs for the first time as late as possible, so that drafts are accepted before the stop.
                    var text = (await GenerateAsync(models[0], conversation, sampling, lookup: false)).Result.FullText;
                    for (var i = text.Length - 3; i >= 0 && sampling.StopSequences.Count == 0; i--)
                        if (text.IndexOf(text.Substring(i, 3), StringComparison.Ordinal) == i) sampling.StopSequences.Add(text.Substring(i, 3));
                    await GenerateAsync(models[1], conversation, CreateSampling(sampler, seed), lookup: false);
                }

                var (expected, expectedChunks) = await GenerateAsync(models[0], conversation, sampling, lookup: false);
                var (actual, actualChunks) = await GenerateAsync(models[1], conversation, sampling, lookup: true);

                Assert.Equal(expected.FullText, actual.FullText);
                Assert.Equal(expected.GeneratedTokens, actual.GeneratedTokens);
                Assert.Equal(expectedChunks, actualChunks);
                Assert.Equal(expected.DoneReason, actual.DoneReason);
                Assert.Equal(expected.MatchedStop, actual.MatchedStop);
                Assert.Equal(expected.EvalCount, actual.EvalCount);
                Assert.Equal(expected.CachedPrefixCount, actual.CachedPrefixCount);
                Assert.Equal(expected.ContextTokens, actual.ContextTokens);
                Assert.Equal(models[0].Slots.All.Select(s => s.Cached.Span.ToArray()), models[1].Slots.All.Select(s => s.Cached.Span.ToArray()));
                Assert.Equal(models[0].Slots.All.Select(s => s.Sequence?.TokenCount), models[1].Slots.All.Select(s => s.Sequence?.TokenCount));
                Assert.Equal(0, expected.DraftedCount);
                accepted += actual.DraftAcceptedCount;
                if (actual.MatchedStop != null && actual.DraftAcceptedCount > 0) stopped++;
                conversation += actual.FullText + " abc";
                conversation = conversation[^Math.Min(conversation.Length, 60)..]; // It must fit in the context.
            }
        }
        if (sampler != "short") Assert.True(accepted > 0);
        if (sampler == "stop") Assert.True(stopped > 0);
    }, arch: arch);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public Task ACancelledGenerationDoesNotChangeTheNextOne(bool lookup) => WithModelsAsync(2, async models =>
    {
        var sampling = CreateSampling("greedy", 1);
        await GenerateAsync(models[0], Repetitive, sampling, lookup);
        using var cancel = new CancellationTokenSource();
        var chunks = 0;
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => GenerationRunner.GenerateAsync(
            models[0],
            new GenerationRequest { Prompt = "abcdefg zzzz zzzz zzzz zzzz", Sampling = sampling.Clone(), Lookup = lookup },
            _ => { if (++chunks == 9) cancel.Cancel(); return Task.CompletedTask; },
            freshlyLoaded: false,
            cancel.Token));

        var (actual, _) = await GenerateAsync(models[0], Repetitive, sampling, lookup);
        var (expected, _) = await GenerateAsync(models[1], Repetitive, sampling, lookup);
        Assert.Equal(expected.GeneratedTokens, actual.GeneratedTokens);
        Assert.Equal(actual.ContextTokens, models[0].Slots.All.MaxBy(s => s.LastUse).Cached.Span.ToArray().Append(actual.GeneratedTokens[^1]));
    });

    /// <summary>The number of tokens in the slots decides which cache the server removes first. It must not depend on drafts.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    [InlineData("lfm2")]
    public Task ACancelledGenerationLeavesNoDrafts(string arch) => WithModelsAsync(2, async models =>
    {
        models[1].Engine.DraftCost.Fixed = 0.1f;
        for (var seed = 1; seed <= 5; seed++)
        {
            var sampling = CreateSampling("seeded", seed);
            var total = (await GenerateAsync(models[0], Repetitive, sampling, lookup: false)).Chunks.Count;
            await GenerateAsync(models[1], Repetitive, sampling, lookup: false);
            for (var last = 1; last < total - 1; last++)
            {
                for (var m = 0; m < 2; m++)
                {
                    using var cancel = new CancellationTokenSource();
                    var chunks = 0;
                    await Assert.ThrowsAnyAsync<OperationCanceledException>(() => GenerationRunner.GenerateAsync(
                        models[m],
                        new GenerationRequest { Prompt = Repetitive, Sampling = sampling.Clone(), Lookup = m == 1 },
                        _ => { if (++chunks == last) cancel.Cancel(); return Task.CompletedTask; },
                        freshlyLoaded: false,
                        cancel.Token));
                }
                Assert.Equal(models[0].Slots.All.Select(s => s.Sequence?.TokenCount), models[1].Slots.All.Select(s => s.Sequence?.TokenCount));
            }
        }
    }, arch: arch);

    [Theory]
    [InlineData(null, true)]
    [InlineData("localhost", true)]
    [InlineData("127.0.0.1", true)]
    [InlineData("127.0.0.2", true)]
    [InlineData("::1", true)]
    [InlineData("[::1]", true)]
    [InlineData("0.0.0.0", false)]
    [InlineData("*", false)]
    [InlineData("::", false)]
    [InlineData("192.168.1.5", false)]
    public void ALocalServerIsRecognized(string host, bool isLocal) => Assert.Equal(isLocal, MiniHttpServer.IsLocalOnly(host));

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TheServerCanKeepTheTextsOfItsClientsSeparate(bool share)
    {
        var dir = Path.Combine(AppContext.BaseDirectory, $"share-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            var path = Path.Combine(dir, "tiny.gguf");
            TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(path);
            using var manager = new ModelManager(new ModelStore(Path.Combine(dir, "models"), discoverOllamaStore: false), 64, 0, 2) { ShareLookup = share };
            using var use = await manager.GetOrLoadAsync(path, null, null, null, null, CancellationToken.None);
            Assert.Equal(share, use.Model.Engine.SharedNgrams != null);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void LookupIsAnOption()
    {
        Assert.Null(LlamaCliOptions.Parse(["-m", "a.gguf"]).ShareLookup);
        Assert.True(LlamaCliOptions.Parse(["--share-lookup"]).ShareLookup);
        Assert.False(LlamaCliOptions.Parse(["--no-share-lookup"]).ShareLookup);
        Assert.True(LlamaCliOptions.Parse(["-m", "a.gguf"]).Lookup);
        Assert.False(LlamaCliOptions.Parse(["-m", "a.gguf", "--no-lookup"]).Lookup);
        Assert.True(LlamaCliOptions.Parse(["--no-lookup", "--lookup"]).Lookup);
    }
}
