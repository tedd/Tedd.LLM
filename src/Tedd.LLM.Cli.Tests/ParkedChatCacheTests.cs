// Purpose: verify automatic host-RAM multi-chat caching, GPU slot upload on resume, prefix branching from parked chats, RAM budget eviction, and HTTP /slots save/restore/erase.
// Responsibilities: prove that single-slot and multi-slot servers cache multiple interleaved conversations (including recurrent models with stripped thoughts) and persist slots safely.
using System.Net;
using System.Text;
using System.Text.Json;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Cli.Server;
using Tedd.LLM.Gguf;
using Tedd.LLM.Tests;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class ParkedChatCacheTests
{
    private const int Turn = ArchitectureAndVulkanParityTests.TurnToken;

    private static async Task WithModelsAsync(
        string arch,
        bool gpu,
        int parallel,
        long? cacheRamMib,
        Func<LoadedModel, LoadedModel, Task> test,
        int context = 512)
    {
        var dir = Path.Combine(AppContext.BaseDirectory, $"parked-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            var path = Path.Combine(dir, "tiny.gguf");
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, GgmlType.F32);
            var entry = new ModelStore(Path.Combine(dir, "models"), discoverOllamaStore: false).Resolve(path);
            using var model = LoadedModel.Load(entry, context, gpu ? -1 : 0, 4, 4, TimeSpan.FromMilliseconds(-1), parallel: parallel, cacheRamMib: cacheRamMib);
            if (gpu && !model.Engine.IsGpuActive) return; // Skip GPU variant cleanly on hosts without Vulkan 1.2 compute GPU.
            using var reference = LoadedModel.Load(entry, context, gpu ? -1 : 0, 4, 4, TimeSpan.FromMilliseconds(-1), parallel: 1, cacheRamMib: 0);
            model.Engine.DraftCost.Fixed = 0.1f;
            await test(model, reference);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static int[] Tokens(Random rng, int count) => Enumerable.Range(0, count).Select(_ => rng.Next(4, 30)).ToArray();

    private static Task<GenerationResult> GenerateAsync(LoadedModel model, int[] prompt, bool cache = true, int maxTokens = 6, bool lookup = true) =>
        GenerationRunner.GenerateAsync(model, new GenerationRequest
        {
            PreTokenizedContext = prompt,
            CachePrompt = cache,
            Lookup = lookup,
            Sampling = new SamplingParams { Temperature = 0f, RepeatPenalty = 1f, MaxTokens = maxTokens }
        }, null, freshlyLoaded: false, CancellationToken.None);

    [Theory]
    [InlineData("llama", false)]
    [InlineData("gemma4", false)]
    [InlineData("qwen35", false)]
    [InlineData("lfm2", false)]
    [InlineData("llama", true)]
    [InlineData("gemma4", true)]
    [InlineData("qwen35", true)]
    [InlineData("lfm2", true)]
    public Task SingleSlotSwapsMultipleInterleavedChatsViaRamAndUploadsToGpuOnResume(string arch, bool gpu) =>
        WithModelsAsync(arch, gpu, parallel: 1, cacheRamMib: 256, async (model, reference) =>
        {
            var rng = new Random(42);
            var system = (int[])[1, Turn, .. Tokens(rng, 48)];
            const int chatCount = 4;
            var prompts = Enumerable.Range(0, chatCount)
                .Select(_ => (int[])[.. system, Turn, .. Tokens(rng, 44), Turn, 5, 6])
                .ToArray();

            for (var turn = 0; turn < 3; turn++)
            {
                for (var c = 0; c < chatCount; c++)
                {
                    var beforeLen = prompts[c].Length;
                    var actual = await GenerateAsync(model, prompts[c]);
                    var expected = await GenerateAsync(reference, prompts[c], cache: false, lookup: false);

                    if (!gpu)
                        Assert.Equal(expected.GeneratedTokens, actual.GeneratedTokens);

                    if (turn > 0)
                    {
                        // Even with parallel=1 and 3 other chats evaluated in between, the resumed chat restores its full prior turn from RAM!
                        Assert.True(actual.CachedPrefixCount >= system.Length + 36,
                            $"{arch} (gpu={gpu}) turn {turn} chat {c} expected full chat restore, got {actual.CachedPrefixCount} cached of {beforeLen}");
                    }

                    // Alternate between unchanged replies and stripped-<think>/edited replies!
                    var replyPart = turn % 2 == 0
                        ? actual.GeneratedTokens
                        : [actual.GeneratedTokens is [9, ..] ? 10 : 9, .. actual.GeneratedTokens];
                    prompts[c] = [.. prompts[c], .. replyPart, Turn, .. Tokens(rng, 36), Turn, 5, 6];
                }
            }

            Assert.InRange(model.Slots.Parked.Count, chatCount - 1, chatCount);
            Assert.True(model.Slots.ParkedBytes > 0);
        });

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public Task BranchingFromAParkedSystemPromptKeepsTheOriginalParkedChatIntact(bool gpu) =>
        WithModelsAsync("llama", gpu, parallel: 1, cacheRamMib: 256, async (model, _) =>
        {
            var rng = new Random(101);
            int[] system = [1, .. Tokens(rng, 80)];
            int[] chatA1 = [.. system, .. Tokens(rng, 60)];
            int[] unrelatedB = [1, .. Enumerable.Repeat(29, 70)];
            int[] chatC = [.. system, .. Tokens(rng, 45)];

            // 1. Run Chat A (141+ tokens).
            var resA1 = await GenerateAsync(model, chatA1);
            // 2. Run completely unrelated Chat B -> evicts & parks Chat A into host RAM.
            await GenerateAsync(model, unrelatedB);
            Assert.Contains(model.Slots.Parked, p => p.Cached.Count >= chatA1.Length);

            // 3. Run new Chat C sharing the 81-token system prompt -> restores 81-token prefix from parked Chat A without consuming Chat A!
            var resC = await GenerateAsync(model, chatC);
            Assert.InRange(resC.CachedPrefixCount, system.Length, system.Length + 2);

            // 4. Resume Chat A Turn 2 -> Chat A's full 141+-token history is still parked and restores cleanly!
            int[] chatA2 = [.. chatA1, .. resA1.GeneratedTokens, .. Tokens(rng, 30)];
            var resA2 = await GenerateAsync(model, chatA2);
            Assert.True(resA2.CachedPrefixCount >= chatA1.Length, $"Expected >= {chatA1.Length} cached tokens for Chat A, got {resA2.CachedPrefixCount}");
        });

    [Fact]
    public Task CacheRamZeroDisablesParkingAndTightBudgetEvictsLeastRecentlyUsed() =>
        WithModelsAsync("llama", gpu: false, parallel: 1, cacheRamMib: 0, async (disabledModel, _) =>
        {
            var rng = new Random(77);
            int[] p1 = [1, .. Enumerable.Repeat(6, 70)];
            int[] p2 = [1, .. Enumerable.Repeat(12, 70)];

            await GenerateAsync(disabledModel, p1);
            await GenerateAsync(disabledModel, p2);
            Assert.Empty(disabledModel.Slots.Parked);
            var p1Again = await GenerateAsync(disabledModel, [.. p1, 8, 9, 10]);
            Assert.True(p1Again.CachedPrefixCount < 10);

            // Also verify CLI option & env var resolution.
            var parsed = LlamaCliOptions.Parse(["-m", "a.gguf", "-cram", "512", "--slot-save-path", "slots_dir"]);
            Assert.Equal(512, parsed.CacheRamMib);
            Assert.Equal("slots_dir", parsed.SlotSavePath);
            Assert.Equal(0, SequenceSlots.ResolveCacheRamBytes(0));
            Assert.Equal(long.MaxValue, SequenceSlots.ResolveCacheRamBytes(-1));
            Assert.Equal(512L << 20, SequenceSlots.ResolveCacheRamBytes(512));
            Assert.Equal(2L << 30, SequenceSlots.ResolveCacheRamBytes(null, 8L << 30));

            // Verify tight byte budget keeps only the N most recent parked chats (LRU eviction).
            var oneSnapBytes = Tedd.LLM.Model.LlmSequenceState.GetCheckpointByteSize(disabledModel.Weights.Params, 81);
            using var boundedSlots = new SequenceSlots(disabledModel.Engine, count: 1, maxIdleTokens: 512, maxCacheBytes: oneSnapBytes * 2);
            for (var i = 0; i < 5; i++)
            {
                int[] prompt = [1, .. Enumerable.Repeat(4 + i, 79), 5];
                await boundedSlots.EnterAsync(CancellationToken.None);
                var slot = boundedSlots.Take(prompt, reuse: true, out int cached, out int[] _);
                disabledModel.Engine.ForwardTokens(slot.Sequence, prompt.AsSpan(cached), new float[disabledModel.Weights.Params.VocabSize]);
                slot.Cached = new(prompt, slot.Sequence.TokenCount);
                boundedSlots.Exit(slot);
            }
            // Slot 0 holds prompt 4; Parked holds at most the 2 most recent evicted chats (prompts 2 and 3).
            Assert.Equal(2, boundedSlots.Parked.Count);
            Assert.True(boundedSlots.ParkedBytes <= boundedSlots.MaxCacheBytes);
            Assert.Contains(boundedSlots.Parked, p => p.Cached.Tokens[1] == 4 + 3);
            Assert.Contains(boundedSlots.Parked, p => p.Cached.Tokens[1] == 4 + 2);
        });

    [Fact]
    public async Task HttpSlotSaveRestoreAndErasePersistAcrossServerRestartAndBlockPathTraversal()
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        try
        {
            var ggufPath = Path.Combine(dir, "tiny.gguf");
            TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(ggufPath);
            var storeDir = Path.Combine(dir, "store");
            var slotsDir = Path.Combine(dir, "saved-slots");
            var store = new ModelStore(storeDir, discoverOllamaStore: false);
            var promptPrefix = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon ";
            var continuation = "phi chi psi omega";

            int savedTokens;
            string expectedFullReply;

            // 1. Server 1: evaluate promptPrefix, save slot 0 to disk, test erase, and verify path traversal rejection.
            using (var manager1 = new ModelManager(store, defaultGpuLayers: 0, parallel: 1, cacheRamMib: 0))
            {
                manager1.DefaultModelName = ggufPath;
                await using var server1 = new ApiServer(manager1, "127.0.0.1", 0, slotSavePath: slotsDir);
                server1.Start();
                var ep1 = new IPEndPoint(IPAddress.Loopback, server1.Port);

                // Compute uncached reference for full promptPrefix + continuation.
                var refResp = await PostJsonAsync(ep1, "/completion", new { model = ggufPath, prompt = promptPrefix + continuation, n_predict = 8, temperature = 0, cache_prompt = false });
                Assert.StartsWith("HTTP/1.1 200 OK", refResp.StatusLine);
                expectedFullReply = JsonDocument.Parse(refResp.Body).RootElement.GetProperty("content").GetString();

                // Populate slot 0 with promptPrefix.
                var warmResp = await PostJsonAsync(ep1, "/completion", new { model = ggufPath, prompt = promptPrefix, n_predict = 1, temperature = 0, id_slot = 0 });
                Assert.StartsWith("HTTP/1.1 200 OK", warmResp.StatusLine);

                var slotsInfo = await GetJsonAsync(ep1, "/slots");
                savedTokens = slotsInfo.RootElement[0].GetProperty("n_cached").GetInt32();
                Assert.True(savedTokens >= 32, $"Expected >= 32 cached tokens in slot 0, got {savedTokens}");

                // Block path traversal outside --slot-save-path.
                var traversal = await PostJsonAsync(ep1, "/slots/0?action=save", new { filename = "../escape.bin" });
                Assert.StartsWith("HTTP/1.1 400 Bad Request", traversal.StatusLine);
                Assert.False(File.Exists(Path.Combine(dir, "escape.bin")));

                // Save slot 0 to nested relative file.
                var saveResp = await PostJsonAsync(ep1, "/slots/0?action=save", new { filename = "user1/chat_a.bin" });
                Assert.StartsWith("HTTP/1.1 200 OK", saveResp.StatusLine);
                using var saveDoc = JsonDocument.Parse(saveResp.Body);
                Assert.Equal(0, saveDoc.RootElement.GetProperty("id_slot").GetInt32());
                Assert.Equal(savedTokens, saveDoc.RootElement.GetProperty("n_saved").GetInt32());
                Assert.True(File.Exists(Path.Combine(slotsDir, "user1", "chat_a.bin")));

                // Erase slot 0 and verify n_cached drops to 0.
                var eraseResp = await PostJsonAsync(ep1, "/slots/0?action=erase", new { });
                Assert.StartsWith("HTTP/1.1 200 OK", eraseResp.StatusLine);
                Assert.Equal(savedTokens, JsonDocument.Parse(eraseResp.Body).RootElement.GetProperty("n_erased").GetInt32());
                Assert.Equal(0, (await GetJsonAsync(ep1, "/slots")).RootElement[0].GetProperty("n_cached").GetInt32());
            }

            // 2. Server without --slot-save-path rejects save/restore with 400.
            using (var managerDisabled = new ModelManager(store, defaultGpuLayers: 0, parallel: 1))
            {
                managerDisabled.DefaultModelName = ggufPath;
                await using var serverDisabled = new ApiServer(managerDisabled, "127.0.0.1", 0);
                serverDisabled.Start();
                var epDisabled = new IPEndPoint(IPAddress.Loopback, serverDisabled.Port);
                var denied = await PostJsonAsync(epDisabled, "/slots/0?action=restore", new { filename = "user1/chat_a.bin" });
                Assert.StartsWith("HTTP/1.1 400 Bad Request", denied.StatusLine);
            }

            // 3. Server 2 (fresh process/engine state): restore slot 0 from disk and continue generation with cached prefix!
            using (var manager2 = new ModelManager(store, defaultGpuLayers: 0, parallel: 1, cacheRamMib: 0))
            {
                manager2.DefaultModelName = ggufPath;
                await using var server2 = new ApiServer(manager2, "127.0.0.1", 0, slotSavePath: slotsDir);
                server2.Start();
                var ep2 = new IPEndPoint(IPAddress.Loopback, server2.Port);

                var restoreResp = await PostJsonAsync(ep2, "/slots/0?action=restore", new { filename = "user1/chat_a.bin" });
                Assert.StartsWith("HTTP/1.1 200 OK", restoreResp.StatusLine);
                using var restoreDoc = JsonDocument.Parse(restoreResp.Body);
                Assert.Equal(savedTokens, restoreDoc.RootElement.GetProperty("n_restored").GetInt32());

                var contResp = await PostJsonAsync(ep2, "/completion", new { model = ggufPath, prompt = promptPrefix + continuation, n_predict = 8, temperature = 0, id_slot = 0 });
                Assert.StartsWith("HTTP/1.1 200 OK", contResp.StatusLine);
                using var contDoc = JsonDocument.Parse(contResp.Body);
                var tokensCached = contDoc.RootElement.GetProperty("tokens_cached").GetInt32();
                Assert.True(tokensCached >= savedTokens - 2, $"Expected restored slot prefix reuse (~{savedTokens}), got {tokensCached}");
                Assert.Equal(expectedFullReply, contDoc.RootElement.GetProperty("content").GetString());
            }
        }
        finally
        {
            TeddLlmCliTests.CleanupTempDir(dir);
        }
    }

    private static async Task<(string StatusLine, string Body)> PostJsonAsync(IPEndPoint server, string target, object payload)
    {
        var json = JsonSerializer.Serialize(payload);
        var bytes = Encoding.UTF8.GetByteCount(json);
        var raw = await MiniHttpServerTests.SendAsync(server, $"POST {target} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {bytes}\r\n\r\n{json}");
        return SplitHttp(raw);
    }

    private static async Task<JsonDocument> GetJsonAsync(IPEndPoint server, string target)
    {
        var raw = await MiniHttpServerTests.SendAsync(server, $"GET {target} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        var (status, body) = SplitHttp(raw);
        Assert.StartsWith("HTTP/1.1 200 OK", status);
        return JsonDocument.Parse(body);
    }

    private static (string StatusLine, string Body) SplitHttp(string raw)
    {
        var sep = raw.IndexOf("\r\n\r\n", StringComparison.Ordinal);
        var head = sep >= 0 ? raw[..sep] : raw;
        var body = sep >= 0 ? raw[(sep + 4)..] : string.Empty;
        var firstLineEnd = head.IndexOf("\r\n", StringComparison.Ordinal);
        return (firstLineEnd >= 0 ? head[..firstLineEnd] : head, body);
    }
}
