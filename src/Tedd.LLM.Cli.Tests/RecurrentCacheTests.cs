// Purpose: prove that generations with recurrent layers (Qwen3.5, LFM2) reuse the KV cache of earlier prompts and give the results of an empty cache.
// Responsibilities: changed replies, a shared system prompt, prompts without turns, failed and simultaneous generations, and the selection and the limit of saved states.
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Gguf;
using Tedd.LLM.Model;
using Tedd.LLM.Tests;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class RecurrentCacheTests
{
    private const int Turn = ArchitectureAndVulkanParityTests.TurnToken;
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(60);

    /// <summary>Run a test with two instances of a model. The second one is for the results of an empty cache.</summary>
    private static async Task WithModelsAsync(string arch, GgmlType type, Func<LoadedModel, LoadedModel, Task> test, int context = 1024)
    {
        var dir = Path.Combine(AppContext.BaseDirectory, $"recurrent-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            var path = Path.Combine(dir, "tiny.gguf");
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type);
            var entry = new ModelStore(Path.Combine(dir, "models"), discoverOllamaStore: false).Resolve(path);
            using var model = LoadedModel.Load(entry, context, 0, 4, 4, TimeSpan.FromMilliseconds(-1), parallel: 4);
            using var reference = LoadedModel.Load(entry, context, 0, 4, 4, TimeSpan.FromMilliseconds(-1), parallel: 1);
            model.Engine.DraftCost.Fixed = 0.1f; // In a pass of this small model, one more token costs too much for drafts.
            await test(model, reference);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static Task<GenerationResult> GenerateAsync(LoadedModel model, int[] prompt, bool cache = true, int maxTokens = 6, Func<string, Task> onChunk = null, bool lookup = true) =>
        GenerationRunner.GenerateAsync(model, new GenerationRequest
        {
            PreTokenizedContext = prompt, CachePrompt = cache, Lookup = lookup, Sampling = new SamplingParams { Temperature = 0f, RepeatPenalty = 1f, MaxTokens = maxTokens }
        }, onChunk, freshlyLoaded: false, CancellationToken.None);

    /// <summary>Generate, and compare the result with that of an empty cache and without drafts.</summary>
    private static async Task<GenerationResult> CompareAsync(LoadedModel model, LoadedModel reference, int[] prompt)
    {
        var expected = await GenerateAsync(reference, prompt, cache: false, lookup: false);
        var actual = await GenerateAsync(model, prompt);
        Assert.Equal(0, expected.CachedPrefixCount);
        Assert.Equal(expected.GeneratedTokens, actual.GeneratedTokens);
        Assert.Equal(prompt.Length, actual.PromptEvalCount + actual.CachedPrefixCount);
        return actual;
    }

    [Fact]
    public Task APromptGetsOneBosToken() => WithModelsAsync("llama", GgmlType.F32, async (model, _) =>
    {
        async Task CheckAsync(int[] expected, string prompt, bool? addBos = null) => Assert.Equal(expected, (await GenerationRunner.GenerateAsync(model, new GenerationRequest
        {
            Prompt = prompt, AddBos = addBos, Sampling = new SamplingParams { MaxTokens = 0 }
        }, null, freshlyLoaded: false, CancellationToken.None)).ContextTokens);
        await CheckAsync([1, 4, 5], "ab");
        await CheckAsync([1, 4, 5], "<|bos|>ab");
        await CheckAsync([1, 1, 4, 5], "<|bos|>ab", addBos: true);
        await CheckAsync([1, 4, 5], "<|bos|>ab", addBos: false);
        await CheckAsync([1], "<|bos|>");
    });

    private static int[] Letters(Random rng, int count) => Enumerable.Range(0, count).Select(_ => rng.Next(4, 30)).ToArray();

    /// <summary>The reply as the client sends it back: its start is different, for example because the thoughts are removed.</summary>
    private static int[] Changed(GenerationResult result) => [result.GeneratedTokens is [9, ..] ? 10 : 9, .. result.GeneratedTokens];

    [Theory]
    [InlineData("qwen35", GgmlType.F32)]
    [InlineData("qwen35-equal", GgmlType.F32)]
    [InlineData("qwen35", GgmlType.Q8_0)]
    [InlineData("qwen35-equal", GgmlType.Q8_0)]
    [InlineData("lfm2", GgmlType.F32)]
    [InlineData("lfm2", GgmlType.Q4_K)]
    public Task AChangedReplyKeepsTheRestOfTheConversation(string arch, GgmlType type) => WithModelsAsync(arch, type, async (model, reference) =>
    {
        var rng = new Random(5);
        int[] prompt = [1, Turn, .. Letters(rng, 100), Turn, .. Letters(rng, 50), Turn, 5, 6];
        for (var turn = 0; turn < 12; turn++)
        {
            var result = await CompareAsync(model, reference, prompt);
            var lastTurn = Array.LastIndexOf(prompt, Turn);
            Assert.Contains(model.Slots.All.SelectMany(s => s.States), s => s.TokenCount == lastTurn - lastTurn % 4);

            // The same prompt again: only the last turn is evaluated.
            Assert.InRange((await CompareAsync(model, reference, prompt)).CachedPrefixCount, lastTurn - 3, lastTurn);
            if (result.GeneratedTokens.Length == 0) lastTurn = prompt.Length; // The present state is the state after the prompt.
            prompt = [.. prompt, .. Changed(result), Turn, .. Letters(rng, 50), Turn, 5, 6];
            Assert.InRange((await CompareAsync(model, reference, prompt)).CachedPrefixCount, lastTurn - 3, lastTurn);
        }
    });

    [Theory]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    [InlineData("lfm2")]
    public Task AReplyThatIsSentBackUnchangedIsNotEvaluatedAgain(string arch) => WithModelsAsync(arch, GgmlType.F32, async (model, reference) =>
    {
        var rng = new Random(6);
        int[] prompt = [Turn, .. Letters(rng, 60), Turn, 5, 6];
        for (var turn = 0; turn < 4; turn++)
        {
            var result = await CompareAsync(model, reference, prompt);
            var known = prompt.Length + result.GeneratedTokens.Length;
            prompt = [.. prompt, .. result.GeneratedTokens, Turn, .. Letters(rng, 30), Turn, 5, 6];
            Assert.InRange((await CompareAsync(model, reference, prompt)).CachedPrefixCount, known - 1, known);
        }
    });

    [Theory]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    [InlineData("lfm2")]
    public Task ConversationsShareTheStateAfterTheSystemPrompt(string arch) => WithModelsAsync(arch, GgmlType.F32, async (model, reference) =>
    {
        var rng = new Random(7);
        int[] system = [Turn, .. Letters(rng, 120)];
        var prompts = Enumerable.Range(0, 3).Select(_ => (int[])[.. system, Turn, .. Letters(rng, 60), Turn, 5, 6]).ToArray();
        for (var i = 0; i < prompts.Length; i++)
        {
            var result = await CompareAsync(model, reference, prompts[i]);
            Assert.InRange(result.CachedPrefixCount, i == 0 ? 0 : system.Length - 3, i == 0 ? 0 : system.Length);
            prompts[i] = [.. prompts[i], .. Changed(result), Turn, .. Letters(rng, 60), Turn, 5, 6];
        }

        // Each conversation still has its own cache.
        foreach (var prompt in prompts) Assert.True((await CompareAsync(model, reference, prompt)).CachedPrefixCount > system.Length + 50);
    });

    [Theory]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    [InlineData("lfm2")]
    public Task ThePositionWherePromptsDifferIsLearned(string arch) => WithModelsAsync(arch, GgmlType.F32, async (model, reference) =>
    {
        var rng = new Random(8);
        var examples = Letters(rng, 150);
        for (var i = 0; i < 5; i++)
        {
            // 3 is not a letter, thus each prompt differs from the others at the same position.
            int[] prompt = [.. examples, 31 + i, .. Letters(rng, 70)];
            var result = await CompareAsync(model, reference, prompt);
            Assert.InRange(result.CachedPrefixCount, i < 2 ? 0 : examples.Length - 3, i < 2 ? 0 : examples.Length);
            Assert.InRange((await CompareAsync(model, reference, prompt)).CachedPrefixCount, prompt.Length - 4, prompt.Length - 1);
        }
    });

    [Theory]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    [InlineData("lfm2")]
    public Task AFailedGenerationKeepsOnlyTheSavedStates(string arch) => WithModelsAsync(arch, GgmlType.F32, async (model, reference) =>
    {
        var rng = new Random(9);
        int[] prompt = [Turn, .. Letters(rng, 90), Turn, 5, 6];
        var failures = 0;
        for (var round = 0; round < 8; round++)
        {
            // Without text there is no failure.
            try { await GenerateAsync(model, prompt, maxTokens: 40, onChunk: _ => throw new IOException("The client is gone.")); }
            catch (IOException) { failures++; }
            var lastTurn = Array.LastIndexOf(prompt, Turn);
            Assert.InRange((await CompareAsync(model, reference, prompt)).CachedPrefixCount, lastTurn - 3, lastTurn);
            prompt = [.. prompt, .. Letters(rng, 20), Turn, .. Letters(rng, 40), Turn, 5, 6];
        }
        Assert.True(failures > 2);
    });

    [Theory]
    [InlineData("qwen35", GgmlType.F32)]
    [InlineData("qwen35-equal", GgmlType.F32)]
    [InlineData("lfm2", GgmlType.Q8_0)]
    public Task SimultaneousConversationsAreIdenticalToSeparateOnes(string arch, GgmlType type) => WithModelsAsync(arch, type, async (model, reference) =>
    {
        int[] system = [Turn, .. Letters(new Random(10), 100)];
        var turns = new List<(int[] Prompt, int[] Reply)>[7];
        await Task.WhenAll(Enumerable.Range(0, turns.Length).Select(client => Task.Run(async () =>
        {
            var rng = new Random(100 + client);
            turns[client] = [];
            int[] prompt = [.. system, Turn, .. Letters(rng, 40), Turn, 5, 6];
            for (var turn = 0; turn < 5; turn++)
            {
                var result = await GenerateAsync(model, prompt, maxTokens: 12, onChunk: _ => Task.Delay(1));
                turns[client].Add((prompt, result.GeneratedTokens));
                prompt = [.. prompt, .. turn % 2 == 0 ? Changed(result) : result.GeneratedTokens, Turn, .. Letters(rng, 20), Turn, 5, 6];
            }
        }))).WaitAsync(Limit);
        foreach (var (prompt, reply) in turns.SelectMany(t => t))
            Assert.Equal((await GenerateAsync(reference, prompt, cache: false, maxTokens: 12, lookup: false)).GeneratedTokens, reply);
        Assert.True(model.Scheduler.SharedBatches > 0);
    });

    [Fact]
    public void StatesAreSavedWhereLaterPromptsDiffer()
    {
        static int[] Prompt(params int[] turnLengths) => turnLengths.SelectMany(n => Enumerable.Repeat(5, n - 1).Prepend(Turn)).ToArray();
        static int[] Select(int[] prompt, int similar = 0, int start = 0, int lastState = 0) => SequenceSlots.SelectSavePositions(prompt, Turn, similar, start, lastState);

        Assert.Equal([100, 180], Select(Prompt(102, 80, 5))); // After the system prompt and before the reply.
        Assert.Equal([100, 180], Select([1, .. Prompt(101, 80, 5)])); // A BOS token is not a turn.
        Assert.Equal([100, 300, 360], Select(Prompt(100, 80, 120, 60, 5))); // Before the last question too.
        Assert.Equal([100, 300], Select(Prompt(100, 80, 120, 10, 5))); // The last question is short.
        Assert.Equal([], Select(Prompt(20, 5, 5)));
        Assert.Equal([200], Select(Prompt(200, 5)));
        Assert.Equal([100, 180, 380], Select(Prompt(100, 80, 201))); // The last turn is not a header for the reply.
        Assert.Equal([196], Select(new int[200])); // No turns.
        Assert.Equal([], Select(new int[30]));
        Assert.Equal([120, 196], Select(new int[200], similar: 123));
        Assert.Equal([180], Select(new int[200], similar: 180)); // The end is near the difference.
        Assert.Equal([300, 360], Select(Prompt(100, 80, 120, 60, 5), similar: 182, start: 182, lastState: 100));
        Assert.Equal([360], Select(Prompt(100, 80, 120, 60, 5), similar: 300, start: 300, lastState: 300));
        Assert.Equal([], Select([5]));
        Assert.Equal([], Select([Turn, 5]));
    }

    [Fact]
    public Task TheNumberOfStatesIsLimited() => WithModelsAsync("lfm2", GgmlType.F32, (model, _) =>
    {
        using var sequence = model.Engine.CreateSequence();
        var slot = new SequenceSlot();
        for (var i = 1; i <= 30; i++)
        {
            var states = model.Engine.ForwardTokensAndSave(sequence, Letters(new Random(i), 32), [], computeLogits: false, [i * 32]);
            var before = slot.States;
            SequenceSlots.AddStates(slot, states);
            Assert.InRange(slot.States.Length, Math.Min(i, 16), 16);
            Assert.Equal(32, slot.States[0].TokenCount);
            Assert.Same(states[0], slot.States[^1]);
            if (i > 1) Assert.Contains(before[^1], slot.States);
            Assert.Equal(slot.States.OrderBy(s => s.TokenCount), slot.States);
        }

        // The distances are smaller near the end.
        var positions = slot.States.Select(s => s.TokenCount).ToArray();
        Assert.True(positions[4] - positions[0] > positions[^1] - positions[^5], string.Join(' ', positions));
        return Task.CompletedTask;
    });
}
