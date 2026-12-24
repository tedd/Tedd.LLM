// Purpose: prove that a model gets its draft model from the model store or from an option, and that this does not change its text.
// Responsibilities: manifests of pulled and of created models, deletions, defective files, options, and requests to the server.
// Design intent: the synthetic large model and its draft model have random weights. A fixed cost makes the draft model draft many tokens for them.
using System.Text;
using System.Text.Json;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Gguf;
using Tedd.LLM.Model;
using Tedd.LLM.Tests;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class DraftModelLoadingTests
{
    private const int Context = 128;

    /// <summary>Run a test with an empty store, and with a directory that has the files large.gguf and draft.gguf.</summary>
    private static async Task WithFilesAsync(Func<ModelStore, string, Task> test)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(Path.Combine(dir, "large.gguf"), "gemma4", GgmlType.Q8_0);
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(Path.Combine(dir, "draft.gguf"), "gemma4-assistant", GgmlType.Q8_0);
            await test(new ModelStore(Path.Combine(dir, "store"), discoverOllamaStore: false), dir);
        }
        finally { TeddLlmCliTests.CleanupTempDir(dir); }
    }

    private static Task WithFiles(Action<ModelStore, string> test) => WithFilesAsync((store, dir) =>
    {
        test(store, dir);
        return Task.CompletedTask;
    });

    private static string AddBlob(ModelStore store, byte[] data) => store.AddBlobAsync(new MemoryStream(data).ReadAsync, null, null, CancellationToken.None).GetAwaiter().GetResult().Digest;

    /// <summary>Add a model as a pull of the gemma4 models of the Ollama library does it. The result has the paths of its two GGUF files.</summary>
    private static (string Large, string Draft) Pull(ModelStore store, string dir, string name, string parameters = "{\"draft_num_predict\":3}", byte[] draftFile = null)
    {
        store.EnsureDirectories();
        var large = AddBlob(store, File.ReadAllBytes(Path.Combine(dir, "large.gguf")));
        var draft = AddBlob(store, draftFile ?? File.ReadAllBytes(Path.Combine(dir, "draft.gguf")));
        store.SavePulledManifest(name, $$"""
            {"schemaVersion":2,"layers":[
            {"mediaType":"application/vnd.ollama.image.model","digest":"{{large}}"},
            {"mediaType":"application/vnd.ollama.image.draft","digest":"{{draft}}"},
            {"mediaType":"application/vnd.ollama.image.params","digest":"{{AddBlob(store, Encoding.UTF8.GetBytes(parameters))}}"}]}
            """);
        return (store.GetBlobPath(store.PrimaryRoot, large), store.GetBlobPath(store.PrimaryRoot, draft));
    }

    private static LoadedModel Load(LocalModelEntry entry, DraftModelSettings draft = null, int parallel = 1)
    {
        var model = LoadedModel.Load(entry, Context, 0, 4, 3, TimeSpan.FromMilliseconds(-1), parallel: parallel, draft: draft);
        model.Engine.DraftCost.Fixed = 0f; // All drafts that the draft model can make.
        return model;
    }

    private static Task<GenerationResult> GenerateAsync(LoadedModel model, int[] prompt, SamplingParams sampling, bool lookup = false, Func<string, Task> onChunk = null) =>
        GenerationRunner.GenerateAsync(model, new GenerationRequest { PreTokenizedContext = prompt, Sampling = sampling, Lookup = lookup }, onChunk, freshlyLoaded: false, CancellationToken.None);

    private static int[] Letters(int seed, int count)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => rng.Next(4, 30)).ToArray();
    }

    // ---- Generations ----

    /// <summary>Add a model with its draft model, a model with its own block for multi-token prediction, or a model for which an ordinary model makes the drafts.</summary>
    private static LocalModelEntry AddModel(ModelStore store, string dir, string source)
    {
        if (source == "draft model")
        {
            Pull(store, dir, "a");
            return store.Resolve("a");
        }
        var isOrdinary = source == "ordinary model";
        var path = Path.Combine(dir, isOrdinary ? "qwen3.gguf" : "mtp.gguf");
        ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, isOrdinary ? "qwen3" : "qwen35-mtp", GgmlType.Q8_0);
        if (!isOrdinary) return store.Resolve(path);
        ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(Path.Combine(dir, "llama.gguf"), "llama", GgmlType.Q8_0);
        return store.CreateFromModelfile("b", ModelfileParser.Parse("FROM ./qwen3.gguf\nDRAFT ./llama.gguf\n"), dir);
    }

    [Theory]
    [InlineData("draft model", 1)]
    [InlineData("draft model", 3)] // Generations at the same time share their passes, thus they have drafts only while one of them is alone.
    [InlineData("block", 1)]
    [InlineData("block", 3)]
    [InlineData("ordinary model", 1)]
    [InlineData("ordinary model", 3)]
    public Task DraftsDoNotChangeTheText(string source, int count) => WithFilesAsync(async (store, dir) =>
    {
        var entry = AddModel(store, dir, source);
        using var plain = Load(entry, new DraftModelSettings(Enabled: false));
        using var model = Load(entry, parallel: count);
        Assert.False(plain.Engine.HasDraftModel);
        Assert.True(model.Engine.HasDraftModel);
        Assert.Equal(source == "block", model.Engine.DraftModel == null);
        Assert.EndsWith(source == "block" ? " + multi-token prediction" : " + draft model", model.PlacementDescription);
        int[] drafted = [0, 0], accepted = [0, 0]; // Without and with the n-gram lookup
        for (var turn = 0; turn < 8; turn++)
        {
            // Each prompt of a single client continues the last one, thus it uses the cache. More clients would find it by chance only, and a prompt from the cache has other last bits.
            int[] Prompt(int i) => Letters(count == 1 ? i : 100 * turn + i, 10 + 5 * turn);
            SamplingParams Sampling(int i) => LookupDecodingTests.CreateSampling(turn % 2 == 0 ? "greedy" : "seeded", turn + i);
            var expected = new List<GenerationResult>();
            for (var i = 0; i < count; i++) expected.Add(await GenerateAsync(plain, Prompt(i), Sampling(i)));
            var actual = await Task.WhenAll(Enumerable.Range(0, count).Select(i => Task.Run(() => GenerateAsync(model, Prompt(i), Sampling(i), lookup: turn % 4 < 2))));
            for (var i = 0; i < count; i++)
            {
                Assert.Equal(expected[i].GeneratedTokens, actual[i].GeneratedTokens);
                Assert.Equal(expected[i].DoneReason, actual[i].DoneReason);
                Assert.Equal(0, expected[i].DraftedCount);
                drafted[turn % 4 < 2 ? 1 : 0] += actual[i].DraftedCount;
                accepted[turn % 4 < 2 ? 1 : 0] += actual[i].DraftAcceptedCount;
            }
        }
        Assert.DoesNotContain(0, drafted);
        if (count == 1) Assert.InRange(accepted.Sum(), 1, drafted.Sum() - 1); // More generations have few drafts, perhaps without a correct one.
    });

    [Theory]
    [InlineData("block")]
    [InlineData("ordinary model")]
    public Task AChangeOfTheDraftsAppliesToALoadedModel(string source) => WithFilesAsync(async (store, dir) =>
    {
        AddModel(store, dir, source);
        var from = source == "block" ? "FROM ./mtp.gguf\n" : "FROM ./qwen3.gguf\nDRAFT ./llama.gguf\n";
        using var manager = new ModelManager(store, Context, 0, null, 2);
        async Task Check(string more, bool hasDrafts, bool isLoadedAgain)
        {
            store.CreateFromModelfile("b", ModelfileParser.Parse(from + more), dir);
            using var use = await manager.GetOrLoadAsync("b");
            Assert.Equal(hasDrafts, use.Model.Engine.HasDraftModel);
            Assert.Equal(isLoadedAgain, use.FreshlyLoaded);
        }
        await Check("", true, true);
        await Check("PARAMETER draft_num_predict 2\n", true, false);
        await Check("PARAMETER draft_num_predict 0\n", false, true);
        await Check("PARAMETER draft_num_predict 0\nPARAMETER top_k 5\n", false, false);
        await Check("", true, true);
    });

    [Theory]
    [InlineData("draft model")]
    [InlineData("block")]
    [InlineData("ordinary model")]
    public Task TheOptionForTheLookupAlsoAppliesWithADraftModel(string source) => WithFilesAsync(async (store, dir) =>
    {
        using var model = Load(AddModel(store, dir, source));
        async Task<bool> LearnsTheText(bool lookup)
        {
            var result = await GenerateAsync(model, Letters(1, 10), LookupDecodingTests.CreateSampling("greedy", 1), lookup);
            Assert.True(result.GeneratedTokens.Length > 1);
            var context = new NgramContext();
            context.Push(result.GeneratedTokens[0]);
            return model.Engine.SharedNgrams.TryPredict(context, out _, out _, out _);
        }
        Assert.False(await LearnsTheText(lookup: false));
        Assert.True(await LearnsTheText(lookup: true));
    });

    [Fact]
    public Task TheParameterOfOllamaTurnsTheDraftsOff() => WithFiles((store, dir) =>
    {
        Pull(store, dir, "a", parameters: "{\"draft_num_predict\":0}");
        using var model = Load(store.Resolve("a"));
        Assert.Null(model.Engine.DraftModel);
        using var other = Load(store.Resolve("a"), new DraftModelSettings(File: Path.Combine(dir, "draft.gguf")));
        Assert.NotNull(other.Engine.DraftModel);

        AddModel(store, dir, "block");
        foreach (var (number, isOn) in new[] { (0, false), (2, true) })
        {
            using var own = Load(store.CreateFromModelfile("b", ModelfileParser.Parse($"FROM ./mtp.gguf\nPARAMETER draft_num_predict {number}\n"), dir));
            Assert.Equal(isOn, own.Engine.HasDraftModel);
        }
    });

    // ---- The model store ----

    [Theory]
    [InlineData("create")]
    [InlineData("copy")]
    public Task ANewModelKeepsTheDraftModelOfItsSource(string change) => WithFiles((store, dir) =>
    {
        var (large, draft) = Pull(store, dir, "a");
        Assert.Equal(draft, store.Resolve("a").DraftModelPath);
        Assert.Contains($"DRAFT {draft}", store.Resolve("a").ModelfileText);
        if (change == "create") store.CreateFromModelfile("b", new ParsedModelfile { From = "a", System = "new" });
        else store.CopyModel("a", "b");
        Assert.True(store.DeleteModel("a"));
        Assert.Equal((large, draft), (store.Resolve("b").ModelPath, store.Resolve("b").DraftModelPath));
        using (var model = Load(store.Resolve("b"))) Assert.NotNull(model.Engine.DraftModel);
        Assert.True(store.DeleteModel("b"));
        Assert.False(File.Exists(large) || File.Exists(draft));
    });

    [Fact]
    public Task AModelfileCanNameADraftModel() => WithFiles((store, dir) =>
    {
        var created = store.CreateFromModelfile("a", ModelfileParser.Parse("FROM ./large.gguf\nDRAFT \"./draft.gguf\"\nPARAMETER top_k 5\n"), dir);
        Assert.Equal(Path.Combine(dir, "draft.gguf"), Path.GetFullPath(created.DraftModelPath));
        Assert.Equal("5", Assert.Single(created.Parameters["top_k"]));
        using (var model = Load(created)) Assert.NotNull(model.Engine.DraftModel);

        // A model from this one keeps its draft model, or gets another one.
        Assert.Equal(created.DraftModelPath, store.CreateFromModelfile("b", new ParsedModelfile { From = "a" }).DraftModelPath);
        var other = Path.Combine(dir, "other.gguf");
        File.Copy(created.DraftModelPath, other);
        Assert.Equal(other, store.CreateFromModelfile("b", new ParsedModelfile { From = "a", Draft = other }).DraftModelPath);

        Assert.Contains("none.gguf", Assert.Throws<FileNotFoundException>(() => store.CreateFromModelfile("c", ModelfileParser.Parse("FROM ./large.gguf\nDRAFT ./none.gguf\n"), dir)).Message);
        Assert.False(store.Contains("c"));
        foreach (var name in new[] { "a", "b" }) Assert.True(store.DeleteModel(name));
        Assert.True(File.Exists(other) && File.Exists(Path.Combine(dir, "draft.gguf"))); // The files of the user stay.
    });

    // ---- Defective files ----

    [Theory]
    [InlineData("missing")]
    [InlineData("damaged")]
    [InlineData("other model")]
    public Task ADefectiveDraftModelInTheStoreDoesNotPreventTheUseOfTheModel(string defect) => WithFilesAsync(async (store, dir) =>
    {
        var other = Path.Combine(dir, "other.gguf");
        ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(other, "gemma4-assistant", GgmlType.F32); // For a large model of another width.
        var (_, draft) = Pull(store, dir, "a", draftFile: defect == "damaged" ? File.ReadAllBytes(Path.Combine(dir, "draft.gguf"))[..5000] : defect == "other model" ? File.ReadAllBytes(other) : null);
        if (defect == "missing") File.Delete(draft);
        using var model = Load(store.Resolve("a"));
        Assert.Null(model.Engine.DraftModel);
        Assert.Equal(5, (await GenerateAsync(model, Letters(1, 10), new SamplingParams { Temperature = 0f, MaxTokens = 5 })).EvalCount);
        Assert.Equal(model.Entry.ModelPath, store.CreateFromModelfile("b", new ParsedModelfile { From = "a" }).ModelPath);
    });

    [Theory]
    [InlineData("none.gguf", typeof(FileNotFoundException))]
    [InlineData("other tokens.gguf", typeof(InvalidDataException))]
    public Task ADraftModelOfAnOptionMustBeUsable(string file, Type error) => WithFiles((store, dir) =>
    {
        var bytes = File.ReadAllBytes(Path.Combine(dir, "large.gguf"));
        "x40"u8.CopyTo(bytes.AsSpan(bytes.AsSpan().IndexOf("t40"u8)));
        File.WriteAllBytes(Path.Combine(dir, "other tokens.gguf"), bytes);
        var entry = store.Resolve(Path.Combine(dir, "large.gguf"));
        Assert.Throws(error, () => Load(entry, new DraftModelSettings(File: Path.Combine(dir, file))));
        File.Delete(entry.ModelPath); // The failed load has released the files.
    });

    // ---- Options and requests ----

    [Fact]
    public void TheOptionsOfLlamaServerAreAccepted()
    {
        foreach (var name in new[] { "-md", "--model-draft", "--spec-draft-model" })
            Assert.Equal("d.gguf", LlamaCliOptions.Parse(["-m", "a.gguf", name, "d.gguf", "--spec-type", "draft-mtp", "--spec-draft-n-max", "4"]).DraftModel);
        Assert.True(LlamaCliOptions.Parse(["-m", "a.gguf"]).UseDraftModel);
        Assert.False(LlamaCliOptions.Parse(["-m", "a.gguf", "--no-draft"]).UseDraftModel);
    }

    [Fact]
    public Task TheOptionOfAServerIsForItsModelOnly() => WithFilesAsync(async (store, dir) =>
    {
        string large = Path.Combine(dir, "large.gguf"), other = Path.Combine(dir, "other.gguf");
        File.Copy(large, other);
        using var manager = new ModelManager(store, Context, 0, 2, 2) { Draft = new DraftModelSettings(File: Path.Combine(dir, "draft.gguf"), ModelPath: large) };
        foreach (var (path, hasDraft) in new[] { (large, true), (other, false), (large, true) })
        {
            using var use = await manager.GetOrLoadAsync(path);
            Assert.True(use.FreshlyLoaded);
            Assert.Equal(hasDraft, use.Model.Engine.DraftModel != null);
        }
    });

    [Fact]
    public Task AServerCreatesAModelFromUploadedFiles() => WithFilesAsync(async (store, dir) =>
    {
        store.EnsureDirectories();
        using var manager = new ModelManager(store, Context, 0, 2, 2);
        await using var server = new Server.ApiServer(manager, "127.0.0.1", 0);
        server.Start();
        using var client = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{server.Port}"), Timeout = TimeSpan.FromSeconds(60) };
        async Task<(int Status, string Body)> PostAsync(string path, object body)
        {
            using var response = await client.PostAsync(path, new StringContent(JsonSerializer.Serialize(body), Encoding.UTF8, "application/json"));
            return ((int)response.StatusCode, await response.Content.ReadAsStringAsync());
        }

        var files = new Dictionary<string, string> { ["large.gguf"] = AddBlob(store, File.ReadAllBytes(Path.Combine(dir, "large.gguf"))) };
        var drafts = new Dictionary<string, string> { ["draft.gguf"] = "sha256:" + new string('0', 64) };
        Assert.Equal(404, (await PostAsync("/api/create", new { model = "a", files, draft_files = drafts, stream = false })).Status);
        drafts["draft.gguf"] = AddBlob(store, File.ReadAllBytes(Path.Combine(dir, "draft.gguf")));
        Assert.Equal(200, (await PostAsync("/api/create", new { model = "a", files, draft_files = drafts, template = "{{ .Prompt }}", renderer = "gemma4", stream = false })).Status);
        Assert.Null(store.Resolve("a").Template);

        using (var use = await manager.GetOrLoadAsync("a")) use.Model.Engine.DraftCost.Fixed = 0f;
        using var reply = JsonDocument.Parse((await PostAsync("/completion", new { model = "a", prompt = "abc", n_predict = 40, temperature = 0 })).Body);
        var timings = reply.RootElement.GetProperty("timings");
        Assert.InRange(timings.GetProperty("draft_n_accepted").GetInt32(), 0, timings.GetProperty("draft_n").GetInt32());
        manager.Dispose();
        Assert.True(store.DeleteModel("a"));
        Assert.Empty(Directory.GetFiles(store.BlobsDir));
    });
}
