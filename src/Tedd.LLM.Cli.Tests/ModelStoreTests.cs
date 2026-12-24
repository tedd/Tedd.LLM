// Purpose: prove that a change of one model in the store does not damage other models or files.
// Responsibilities: names that are paths, and changes of a model while requests or other programs read its files.
// Design intent: small stores in a new directory, without a server. An open file has the effect of a reader, and one test repeats a race.
using System.Diagnostics;
using System.Text;
using Tedd.LLM.Cli.Models;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

public sealed class ModelStoreTests
{
    /// <summary>Run a test with an empty store, which is some levels below the directory of the test.</summary>
    private static void WithStore(Action<ModelStore, string> test)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        try { test(new ModelStore(Path.Combine(dir, "a", "b", "store"), discoverOllamaStore: false), dir); }
        finally { TeddLlmCliTests.CleanupTempDir(dir); }
    }

    /// <summary>Add a model as a pull does it. The model has the files of the weights and of the system prompt. The result is the path of its weights.</summary>
    private static string Pull(ModelStore store, string dir, string name, string system = "old")
    {
        store.EnsureDirectories();
        var gguf = Path.Combine(dir, "pulled.gguf");
        TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(gguf);
        string AddBlob(byte[] data) => store.AddBlobAsync(new MemoryStream(data).ReadAsync, null, null, CancellationToken.None).GetAwaiter().GetResult().Digest;
        var weights = AddBlob(File.ReadAllBytes(gguf));
        store.SavePulledManifest(name, $$"""
            {"schemaVersion":2,"layers":[
            {"mediaType":"application/vnd.ollama.image.system","digest":"{{AddBlob(Encoding.UTF8.GetBytes(system))}}"},
            {"mediaType":"application/vnd.ollama.image.model","digest":"{{weights}}"}]}
            """);
        return store.GetBlobPath(store.PrimaryRoot, weights);
    }

    private static string ManifestOf(ModelStore store, string model) => store.GetManifestPath(store.PrimaryRoot, "registry.ollama.ai", "library", model, "latest");

    // ---- Names that are paths ----

    [Theory]
    [InlineData("../../..:file")]
    [InlineData("../..:file")]
    [InlineData("../../x:file")]
    [InlineData("x/../..:file")]
    public void ANameDoesNotReachAFileOutsideOfTheModels(string name) => WithStore((store, dir) =>
    {
        store.EnsureDirectories();
        for (var d = store.PrimaryRoot; d.Length >= dir.Length; d = Path.GetDirectoryName(d))
        {
            File.WriteAllText(Path.Combine(d, "file"), "not a manifest");
            Directory.CreateDirectory(Path.Combine(d, "x"));
            File.WriteAllText(Path.Combine(d, "x", "file"), "not a manifest");
        }
        var files = Directory.GetFiles(dir, "file", SearchOption.AllDirectories);
        Assert.Equal(8, files.Length);
        Assert.Null(store.Resolve(name));
        Assert.False(store.Contains(name));
        Assert.False(store.DeleteModel(name));
        Assert.All(files, f => Assert.True(File.Exists(f)));
    });

    // ---- Changes of manifests ----

    [Theory]
    [InlineData("create")]
    [InlineData("copy")]
    [InlineData("pull")]
    [InlineData("delete")]
    public void AChangeWaitsForAProgramThatReadsTheManifest(string change) => WithStore((store, dir) =>
    {
        Pull(store, dir, "a");
        Pull(store, dir, "b", "new");
        var reader = new FileStream(ManifestOf(store, "a"), FileMode.Open, FileAccess.Read, FileShare.Read);
        var end = Task.Run(async () =>
        {
            await Task.Delay(100);
            reader.Dispose();
        });
        switch (change)
        {
            case "create": store.CreateFromModelfile("a", new ParsedModelfile { From = Path.Combine(dir, "pulled.gguf"), System = "new" }); break;
            case "copy": Assert.True(store.CopyModel("b", "a")); break;
            case "pull": Pull(store, dir, "a", "new"); break;
            case "delete": Assert.True(store.DeleteModel("a")); break;
        }
        end.Wait();
        Assert.Equal(change == "delete" ? null : "new", store.Resolve("a")?.SystemPrompt);
        Assert.Empty(Directory.GetFiles(store.ManifestsDir)); // The new text was there first.
    });

    [Fact]
    public void RequestsReadTheStoreWhileOthersChangeIt() => WithStore((store, dir) =>
    {
        var file = new ParsedModelfile { From = Path.Combine(dir, "pulled.gguf"), System = "new" };
        Pull(store, dir, "a");
        using var stop = new CancellationTokenSource();
        Task Repeat(Action request) => Task.Run(() => { while (!stop.IsCancellationRequested) request(); });
        Task[] readers =
        [
            Repeat(() => Assert.NotNull(store.Resolve("a"))),
            Repeat(() => Assert.Contains(store.ListModels(), m => m.Name == "a:latest")),
            Repeat(() => store.Resolve("b")) // It is found or not, but there is no error.
        ];
        var changes = 0;
        for (var time = Stopwatch.StartNew(); time.ElapsedMilliseconds < 500; changes++)
        {
            store.CreateFromModelfile("a", file);
            store.CreateFromModelfile("b", file);
            Assert.True(store.DeleteModel("b"));
        }
        stop.Cancel();
        Task.WaitAll(readers);
        Assert.True(changes > 1);
    });

    [Fact]
    public void ACopyHasTheBytesOfItsSource() => WithStore((store, dir) =>
    {
        Pull(store, dir, "a");
        File.WriteAllText(ManifestOf(store, "a"), File.ReadAllText(ManifestOf(store, "a"))); // As a manifest of Ollama, which refuses a byte order mark.
        Assert.True(store.CopyModel("a", "b"));
        Assert.Equal(File.ReadAllBytes(ManifestOf(store, "a")), File.ReadAllBytes(ManifestOf(store, "b")));
    });
}
