// Purpose: prove that simultaneous generations of one model give the results of separate generations.
// Responsibilities: shared decode batches, slow and cancelled clients, the limit of slots, prefix reuse between conversations, and the memory of idle KV caches.
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Sampling;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class ParallelGenerationTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(60);

    private static readonly string[] Prompts =
    [
        "abcdefg hijk abcdefg hijk abcdefg", "a quick brown fox", "zyx wvu tsr zyx wvu", "one two one two one", "lmnop", "qrs qrs qrs", "the end of the end", "hello world hello", "b", "mn op mn op"
    ];

    private static Task<GenerationResult> GenerateAsync(LoadedModel model, string prompt, SamplingParams sampling, bool cache = false, Func<string, Task> onChunk = null, CancellationToken ct = default, bool lookup = true) =>
        GenerationRunner.GenerateAsync(model, new GenerationRequest { Prompt = prompt, Sampling = sampling.Clone(), CachePrompt = cache, Lookup = lookup }, onChunk, freshlyLoaded: false, ct);

    // Each generation continues after its first text only when all others have reached the same point, so that their decode phases overlap.
    private static Func<string, Task> WaitForOthers(TaskCompletionSource all, int[] arrived, int count)
    {
        var first = true;
        return _ =>
        {
            if (!first) return Task.CompletedTask;
            first = false;
            if (Interlocked.Increment(ref arrived[0]) == count) all.SetResult();
            return all.Task;
        };
    }

    [Theory]
    [InlineData("greedy", 2)]
    [InlineData("greedy", 7)]
    [InlineData("seeded-penalties", 4)]
    [InlineData("mirostat", 3)]
    [InlineData("grammar", 4)]
    [InlineData("seeded-grammar", 3)]
    public Task SimultaneousGenerationsAreIdenticalToSeparateOnes(string sampler, int count) => LookupDecodingTests.WithModelsAsync(1, async models =>
    {
        var model = models[0];
        var expected = new List<GenerationResult>();
        for (var i = 0; i < count; i++) expected.Add(await GenerateAsync(model, Prompts[i], LookupDecodingTests.CreateSampling(sampler, i + 1)));
        Assert.Equal(0, model.Scheduler.SharedBatches);
        var withText = expected.Count(r => r.FullText.Length > 0);
        Assert.True(withText > 1);

        for (var round = 0; round < 5; round++)
        {
            var all = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var arrived = new int[1];
            var results = await Task.WhenAll(Enumerable.Range(0, count).Select(i => Task.Run(() =>
                GenerateAsync(model, Prompts[i], LookupDecodingTests.CreateSampling(sampler, i + 1), onChunk: WaitForOthers(all, arrived, withText))))).WaitAsync(Limit);
            for (var i = 0; i < count; i++)
            {
                Assert.Equal(expected[i].GeneratedTokens, results[i].GeneratedTokens);
                Assert.Equal(expected[i].FullText, results[i].FullText);
                Assert.Equal(expected[i].DoneReason, results[i].DoneReason);
            }
        }
        Assert.True(model.Scheduler.SharedBatches > 0);
        Assert.Equal(0, model.Scheduler.DecoderCount);
        Assert.True(SpinWait.SpinUntil(() => !model.IsBusy, Limit)); // The idle caches are removed in the background.
        Assert.All(model.Slots.All, s => Assert.False(s.InUse));
    }, parallel: 7);

    [Fact]
    public Task MoreRequestsThanSlotsAllComplete() => LookupDecodingTests.WithModelsAsync(1, async models =>
    {
        var model = models[0];
        var sampling = LookupDecodingTests.CreateSampling("greedy", 1);
        var expected = new Dictionary<string, int[]>();
        foreach (var prompt in Prompts) expected[prompt] = (await GenerateAsync(model, prompt, sampling)).GeneratedTokens;
        var maxInUse = 0;
        var results = await Task.WhenAll(Enumerable.Range(0, 30).Select(i => Task.Run(async () =>
        {
            var prompt = Prompts[i % Prompts.Length];
            var result = await GenerateAsync(model, prompt, sampling, onChunk: _ =>
            {
                var inUse = model.Slots.All.Count(s => s.InUse);
                lock (expected) maxInUse = Math.Max(maxInUse, inUse);
                return Task.CompletedTask;
            });
            return (prompt, result.GeneratedTokens);
        }))).WaitAsync(Limit);
        Assert.All(results, r => Assert.Equal(expected[r.prompt], r.GeneratedTokens));
        Assert.InRange(maxInUse, 1, 3);
    }, parallel: 3);

    [Fact]
    public Task ASlowClientDoesNotStopTheOthers() => LookupDecodingTests.WithModelsAsync(1, async models =>
    {
        var model = models[0];
        var sampling = LookupDecodingTests.CreateSampling("greedy", 1);
        var expected = (await GenerateAsync(model, Prompts[0], sampling)).GeneratedTokens;
        var slowClient = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var slow = GenerateAsync(model, Prompts[0], sampling, onChunk: _ => { started.TrySetResult(); return slowClient.Task; });
        await started.Task.WaitAsync(Limit);
        for (var i = 1; i < 4; i++) await GenerateAsync(model, Prompts[i], sampling).WaitAsync(Limit);
        Assert.False(slow.IsCompleted);
        slowClient.SetResult();
        Assert.Equal(expected, (await slow.WaitAsync(Limit)).GeneratedTokens);
    }, parallel: 2);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public Task ACancelledOrFailedGenerationDoesNotChangeTheOthers(bool fail) => LookupDecodingTests.WithModelsAsync(1, async models =>
    {
        var model = models[0];
        var sampling = LookupDecodingTests.CreateSampling("greedy", 1);
        var expected = (await GenerateAsync(model, Prompts[1], sampling)).GeneratedTokens;
        for (var round = 0; round < 10; round++)
        {
            using var cancel = new CancellationTokenSource();
            var chunks = 0;
            var other = Assert.ThrowsAnyAsync<Exception>(() => GenerateAsync(model, Prompts[0], sampling, cache: true, ct: cancel.Token, onChunk: _ =>
            {
                if (++chunks < 3) return Task.CompletedTask;
                if (fail) throw new IOException("The client is gone.");
                cancel.Cancel();
                return Task.CompletedTask;
            }));
            var actual = await GenerateAsync(model, Prompts[1], sampling).WaitAsync(Limit);
            Assert.Equal(expected, actual.GeneratedTokens);
            var error = await other.WaitAsync(Limit);
            Assert.True(fail ? error is IOException : error is OperationCanceledException, error.ToString());
            Assert.Equal(0, model.Scheduler.DecoderCount);
        }
        Assert.False(model.IsBusy);
    }, parallel: 2);

    [Fact]
    public Task AlternatingConversationsKeepTheirCaches() => LookupDecodingTests.WithModelsAsync(2, async models =>
    {
        var model = models[0];
        var sampling = LookupDecodingTests.CreateSampling("short", 4);
        string a = "abcdefg hijk", b = "zyx wvu tsr";
        for (var turn = 0; turn < 3; turn++)
        {
            var ra = await GenerateAsync(model, a, sampling, cache: true);
            var rb = await GenerateAsync(model, b, sampling, cache: true);
            if (turn > 0)
            {
                Assert.True(ra.CachedPrefixCount > 10, $"{ra.CachedPrefixCount} cached tokens");
                Assert.True(rb.CachedPrefixCount > 10, $"{rb.CachedPrefixCount} cached tokens");
            }
            Assert.Equal((await GenerateAsync(models[1], a, sampling)).GeneratedTokens, ra.GeneratedTokens);
            Assert.Equal((await GenerateAsync(models[1], b, sampling)).GeneratedTokens, rb.GeneratedTokens);
            a += ra.FullText + " lm";
            b += rb.FullText + " no";
        }
    });

    [Fact]
    public Task ACommonPrefixIsCopiedAndTheFirstConversationStays() => LookupDecodingTests.WithModelsAsync(2, async models =>
    {
        var model = models[0];
        var sampling = LookupDecodingTests.CreateSampling("short", 4);
        const string System = "abcdefghijklmnopqrstuvwxyzabcdefghijkl";
        var first = System + "one one one one one one one one one one one";
        var ra = await GenerateAsync(model, first, sampling, cache: true);
        var rb = await GenerateAsync(model, System + "two", sampling, cache: true);
        Assert.InRange(rb.CachedPrefixCount, 32, System.Length + 1);
        Assert.Equal((await GenerateAsync(models[1], System + "two", sampling)).GeneratedTokens, rb.GeneratedTokens);

        var again = await GenerateAsync(model, first + ra.FullText + " x", sampling, cache: true);
        Assert.True(again.CachedPrefixCount >= ra.PromptEvalCount, $"{again.CachedPrefixCount} cached tokens");
        Assert.Equal((await GenerateAsync(models[1], first + ra.FullText + " x", sampling)).GeneratedTokens, again.GeneratedTokens);
    }, context: 512);

    [Fact]
    public Task IdleCachesNeedNotMoreThanOneContext() => LookupDecodingTests.WithModelsAsync(1, async models =>
    {
        var model = models[0];
        var sampling = LookupDecodingTests.CreateSampling("greedy", 1);
        for (var i = 0; i < 12; i++)
        {
            await GenerateAsync(model, new string((char)('a' + i), 50), sampling, cache: true);
            Assert.True(SpinWait.SpinUntil(() => !model.IsBusy, Limit));
            Assert.InRange(model.Slots.All.Sum(s => s.Cached.Count), 1, model.ContextLength);
        }
    });

    [Fact]
    public Task DisposeWaitsForRunningGenerations() => LookupDecodingTests.WithModelsAsync(1, async models =>
    {
        var model = models[0];
        var sampling = LookupDecodingTests.CreateSampling("greedy", 1);
        var client = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var running = GenerateAsync(model, Prompts[0], sampling, onChunk: _ => { started.TrySetResult(); return client.Task; });
        await started.Task.WaitAsync(Limit);
        var dispose = Task.Run(model.DisposeWhenIdle);
        await Task.Delay(50);
        Assert.False(dispose.IsCompleted);
        client.SetResult();
        Assert.NotEmpty((await running.WaitAsync(Limit)).GeneratedTokens);
        await dispose.WaitAsync(Limit);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => GenerateAsync(model, Prompts[0], sampling));
    });

    [Fact]
    public void ParallelIsAnOption()
    {
        Assert.Null(LlamaCliOptions.Parse(["-m", "a.gguf"]).Parallel);
        Assert.Equal(6, LlamaCliOptions.Parse(["-np", "6"]).Parallel);
        Assert.Equal(3, LoadedModel.ResolveParallel(3, gpu: true));
        Assert.Equal(LoadedModel.ResolveParallel(null, gpu: false), LoadedModel.ResolveParallel(-1, gpu: false));
    }
}
