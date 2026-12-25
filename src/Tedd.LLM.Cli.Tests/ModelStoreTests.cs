// Purpose: prove that a change of one model in the store does not damage other models or files.
// Responsibilities: names that are paths, changes of a model while requests or other programs read its files, and deletions of models that share files or whose files are in use.
// Design intent: small stores in a new directory, without a server. An open file has the effect of a reader. Two tests repeat a race, because there is no place for a gate between its steps.
using System.Diagnostics;
using System.Text;
using System.Text.Json.Nodes;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Gguf;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

public sealed class ModelStoreTests
{
    /// <summary>Run a test with an empty store, which is some levels below the directory of the test.</summary>
    private static void WithStore(Action<ModelStore, string> test, int inUseTimeoutMs = 60_000)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        try { test(new ModelStore(Path.Combine(dir, "a", "b", "store"), discoverOllamaStore: false) { InUseTimeout = TimeSpan.FromMilliseconds(inUseTimeoutMs) }, dir); }
        finally { TeddLlmCliTests.CleanupTempDir(dir); }
    }

    /// <summary>Add a model as a pull does it. The model has the files of the weights and of the system prompt. The result is the path of its weights.</summary>
    private static string Pull(ModelStore store, string dir, string name, string system = "old")
    {
        store.EnsureDirectories();
        var gguf = Path.Combine(dir, "pulled.gguf");
        TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(gguf);
        var weights = AddBlob(store, File.ReadAllBytes(gguf));
        store.SavePulledManifest(name, $$"""
            {"schemaVersion":2,"layers":[
            {"mediaType":"application/vnd.ollama.image.system","digest":"{{AddBlob(store, Encoding.UTF8.GetBytes(system))}}"},
            {"mediaType":"application/vnd.ollama.image.model","digest":"{{weights}}"}]}
            """);
        return store.GetBlobPath(store.PrimaryRoot, weights);
    }

    private static string AddBlob(ModelStore store, byte[] data) => store.AddBlobAsync(new MemoryStream(data).ReadAsync, null, null, CancellationToken.None).GetAwaiter().GetResult().Digest;

    private static string ManifestOf(ModelStore store, string model) => store.GetManifestPath(store.PrimaryRoot, "registry.ollama.ai", "library", model, "latest");

    // ---- Templates ----

    [Theory]
    [InlineData("""{"model_family":"gemma4","renderer":"gemma4","parser":"gemma4"}""", null)] // As the gemma4 models of the Ollama library
    [InlineData("""{"model_family":"gemma4","renderer":""}""", "{{ .Prompt }}")]
    [InlineData("""{"model_family":"gemma4"}""", "{{ .Prompt }}")] // A model for prompts without a chat format
    [InlineData("[]", "{{ .Prompt }}")]
    [InlineData("no JSON", "{{ .Prompt }}")]
    [InlineData(null, "{{ .Prompt }}")]
    public void TheTemplateOfAModelWithARendererIsNotUsed(string config, string template) => WithStore((store, dir) =>
    {
        var weights = Path.GetFileName(Pull(store, dir, "a"));
        var layer = config == null ? "{}" : $$"""{"digest":"{{AddBlob(store, Encoding.UTF8.GetBytes(config))}}"}""";
        store.SavePulledManifest("b", $$"""
            {"schemaVersion":2,"config":{{layer}},"layers":[
            {"mediaType":"application/vnd.ollama.image.template","digest":"{{AddBlob(store, "{{ .Prompt }}"u8.ToArray())}}"},
            {"mediaType":"application/vnd.ollama.image.model","digest":"{{weights}}"}]}
            """);
        Assert.Equal(template, store.Resolve("b").Template);

        store.CreateFromModelfile("c", ModelfileParser.Parse("FROM b"));
        Assert.Equal(template, store.Resolve("c").Template);
        Assert.True(store.CopyModel("c", "d"));
        Assert.Equal(template, store.Resolve("d").Template);
    });

    [Fact]
    public void AModelfileWithARendererHasNoTemplate() => WithStore((store, dir) =>
    {
        Pull(store, dir, "a");
        store.CreateFromModelfile("plain", ModelfileParser.Parse("FROM a\nTEMPLATE {{ .Prompt }}\nPARSER gemma4"));
        Assert.Equal("{{ .Prompt }}", store.Resolve("plain").Template);
        store.CreateFromModelfile("rendered", ModelfileParser.Parse("FROM a\nTEMPLATE {{ .Prompt }}\nRENDERER gemma4\nPARSER gemma4")); // As the text of ollama show --modelfile
        Assert.Null(store.Resolve("rendered").Template);
        store.CreateFromModelfile("child", ModelfileParser.Parse("FROM plain\nRENDERER gemma4"));
        Assert.Null(store.Resolve("child").Template);
    });

    [Fact]
    public void ThePlaceholderTemplateOfACopyFromAnEarlierVersionIsNotUsed() => WithStore((store, dir) =>
    {
        const string placeholder = "{{ .Prompt }}";
        var weights = Path.GetFileName(Pull(store, dir, "plain"));
        void Pulled(string name, string config) => store.SavePulledManifest(name, $$"""
            {"schemaVersion":2,"config":{"digest":"{{AddBlob(store, Encoding.UTF8.GetBytes(config))}}"},"layers":[
            {"mediaType":"application/vnd.ollama.image.template","digest":"{{AddBlob(store, "{{ .Prompt }}"u8.ToArray())}}"},
            {"mediaType":"application/vnd.ollama.image.model","digest":"{{weights}}"}]}
            """);
        Pulled("rendered", """{"renderer":"gemma4"}""");
        Pulled("other", "{}");
        string Child(string modelfile, string template = placeholder, string name = "child")
        {
            store.CreateFromModelfile(name, ModelfileParser.Parse(modelfile));
            var manifest = JsonNode.Parse(File.ReadAllText(ManifestOf(store, name)));
            manifest["template"] = template; // The earlier version wrote the template of the parent.
            File.WriteAllText(ManifestOf(store, name), manifest.ToJsonString());
            return store.Resolve(name).Template;
        }
        Assert.Null(Child("FROM rendered\nSYSTEM x"));
        Assert.Null(Child("FROM rendered", " " + placeholder + "\n"));
        Assert.Null(Child("FROM child", name: "grandchild"));
        Assert.Equal(placeholder, Child("FROM rendered\nTEMPLATE {{ .Prompt }}"));
        Assert.Equal(placeholder, Child("FROM grandchild\nTEMPLATE {{ .Prompt }}"));
        Assert.Equal("{{ .System }}{{ .Prompt }}", Child("FROM rendered", "{{ .System }}{{ .Prompt }}"));
        Assert.Equal(placeholder, Child("FROM plain"));
        Assert.Equal(placeholder, Child("FROM other"));
        Assert.Equal(placeholder, Child("FROM other", name: "other")); // Its own parent
        Assert.Null(Child("FROM rendered"));
        File.WriteAllText(ManifestOf(store, "rendered"), "no JSON");
        Assert.Equal(placeholder, store.Resolve("child").Template);
        store.DeleteModel("rendered");
        Assert.Equal(placeholder, store.Resolve("child").Template);
    });

    // ---- Names ----

    [Theory]
    [InlineData("a:")]
    [InlineData("a::")]
    [InlineData("::")]
    [InlineData(":")]
    [InlineData(":b")]
    [InlineData("/")]
    public void ANameWithoutAModelOrATagIsRefused(string name) => WithStore((store, dir) =>
    {
        Pull(store, dir, "a");
        Assert.Throws<ArgumentException>(() => store.CopyModel("a", name));
        Assert.Throws<ArgumentException>(() => store.DeleteModel(name));
        Assert.Equal("a:latest", Assert.Single(store.ListModels()).Name);
    });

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
        Assert.Equal(2, Directory.GetFiles(store.BlobsDir).Length); // The old system prompt is gone. The model "b" needs the other files.
    });

    [Fact]
    public void ADamagedManifestCanBeReplaced() => WithStore((store, dir) =>
    {
        Pull(store, dir, "a");
        File.WriteAllText(ManifestOf(store, "a"), "{");
        Pull(store, dir, "a", "new");
        Assert.Equal("new", store.Resolve("a").SystemPrompt);
    });

    [Fact]
    public void ARequestFindsAModelWhileItsFilesAreReplaced() => WithStore((store, dir) =>
    {
        Pull(store, dir, "a");
        using var stop = new CancellationTokenSource();
        var readers = Enumerable.Range(0, 3).Select(_ => Task.Run(() => { while (!stop.IsCancellationRequested) Assert.NotNull(store.Resolve("a")); })).ToArray();
        byte[][] files = [File.ReadAllBytes(Path.Combine(dir, "pulled.gguf")), [1, 2, 3]];
        var messages = string.Join(',', Enumerable.Repeat("""{"role":"user","content":"a"}""", 50_000)); // A request needs more time for them than a change. Thus its file is often gone at the end.
        var changes = 0;
        for (var time = Stopwatch.StartNew(); (time.ElapsedMilliseconds < 1000 || changes < 4) && !readers.Any(r => r.IsCompleted); changes++)
            store.SavePulledManifest("a", $$"""{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"{{AddBlob(store, files[changes % 2])}}"}],"messages":[{{messages}}]}""");
        stop.Cancel();
        Task.WaitAll(readers);
        Assert.True(changes > 1);
        store.DeleteReplacedBlobs(); // The readers had some files open.
        Assert.Single(Directory.GetFiles(store.BlobsDir));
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
            // It is found or not, but there is no error.
            Repeat(() => store.Resolve("b")), Repeat(() => store.Resolve("b")), Repeat(() => store.Resolve("b"))
        ];
        var changes = 0;
        for (var time = Stopwatch.StartNew(); time.ElapsedMilliseconds < 500 || changes < 2; changes++)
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
    public void ADeletionThatStartsAfterTheReadOfAManifestHasNoEffect() => WithStore((store, dir) =>
    {
        if (!OperatingSystem.IsWindows()) return; // Other systems remove the name at once.
        Pull(store, dir, "a");
        var manifest = ManifestOf(store, "a");
        var text = File.ReadAllBytes(manifest);
        using var stop = new CancellationTokenSource();
        var found = 0;
        var readers = Enumerable.Range(0, 3).Select(_ => Task.Run(() =>
        {
            while (!stop.IsCancellationRequested)
                if (store.Resolve("a") is { } entry)
                {
                    Assert.True(entry.ModifiedAt.Year > 2000, $"{entry.ModifiedAt}"); // Windows gives the year 1601 for a file that is not there.
                    Interlocked.Increment(ref found);
                }
        })).ToArray();
        for (var time = Stopwatch.StartNew(); time.ElapsedMilliseconds < 1000 && !readers.Any(r => r.IsFaulted);)
        {
            // The name stays until the last reader closes the file. Until then, each access with the name is refused.
            try
            {
                using var reader = new FileStream(manifest, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                new FileStream(manifest, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 1, FileOptions.DeleteOnClose).Dispose();
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
            try
            {
                File.WriteAllBytes(Path.Combine(dir, "next"), text);
                File.Move(Path.Combine(dir, "next"), manifest, overwrite: true);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
        stop.Cancel();
        Task.WaitAll(readers);
        Assert.True(found > 0);
    });

    [Fact]
    public void AModelWhoseDeletionIsNotCompleteIsNotFound() => WithStore((store, dir) =>
    {
        if (!OperatingSystem.IsWindows()) return; // Other systems remove the name at once.
        Pull(store, dir, "a");
        var manifest = ManifestOf(store, "a");
        using var reader = new FileStream(manifest, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        new FileStream(manifest, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 1, FileOptions.DeleteOnClose).Dispose();
        Assert.Throws<UnauthorizedAccessException>(() => File.OpenRead(manifest));
        Assert.True(File.Exists(manifest));
        var end = new Thread(() => { Thread.Sleep(30); reader.Dispose(); });
        end.Start();
        Assert.Null(store.Resolve("a"));
        end.Join();
    });

    [Fact]
    public void AManifestWithoutReadPermissionIsAnErrorAfterTheTimeLimit() => WithStore((store, dir) =>
    {
        if (!OperatingSystem.IsWindows()) return;
        Pull(store, dir, "a");
        var manifest = ManifestOf(store, "a");
        using var reader = new FileStream(manifest, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        new FileStream(manifest, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 1, FileOptions.DeleteOnClose).Dispose();
        Assert.Throws<UnauthorizedAccessException>(() => store.Resolve("a")); // Windows gives the same answer as for a file that this user must not read.
    }, inUseTimeoutMs: 100);

    [Fact]
    public void ACopyHasTheBytesOfItsSource() => WithStore((store, dir) =>
    {
        Pull(store, dir, "a");
        Assert.Equal((byte)'{', File.ReadAllBytes(ManifestOf(store, "a"))[0]); // Ollama refuses a byte order mark.
        Assert.True(store.CopyModel("a", "b"));
        Assert.Equal(File.ReadAllBytes(ManifestOf(store, "a")), File.ReadAllBytes(ManifestOf(store, "b")));
    });

    // ---- Models that share files ----

    [Fact]
    public void AModelCanBeCreatedFromAPulledModel() => WithStore((store, dir) =>
    {
        var weights = Pull(store, dir, "a");
        foreach (var (name, source) in new[] { ("b", "a"), ("c", "b") })
        {
            var created = store.CreateFromModelfile(name, new ParsedModelfile { From = source, System = name });
            Assert.Equal((weights, name, source + ":latest"), (created.ModelPath, created.SystemPrompt, created.ParentModel));
        }
        var manifest = ManifestOf(store, "b");
        File.WriteAllText(manifest, File.ReadAllText(manifest).Replace("sha256:", "")); // As earlier versions wrote it.
        Assert.Equal(weights, store.Resolve("b").ModelPath);
    });

    [Theory]
    [InlineData("copy")]
    [InlineData("model")]
    [InlineData("file")]
    public void AFileStaysUntilTheDeletionOfItsLastModel(string source) => WithStore((store, dir) =>
    {
        var weights = Pull(store, dir, "a");
        if (source == "copy") Assert.True(store.CopyModel("a", "b"));
        else store.CreateFromModelfile("b", new ParsedModelfile { From = source == "model" ? "a" : weights }); // A client that uploads its file creates the model from the path of the blob.
        Assert.True(store.DeleteModel("a"));
        Assert.True(File.Exists(weights));
        Assert.True(store.DeleteModel("b"));
        Assert.Empty(Directory.GetFiles(store.BlobsDir));
    });

    [Theory]
    [InlineData("manifest")]
    [InlineData("list with manifests")]
    [InlineData("list with digests")]
    public void AFileStaysWhileAModelOfOllamaNeedsIt(string form) => WithStore((store, dir) =>
    {
        var weights = Pull(store, dir, "a");
        var manifest = $$"""{"schemaVersion":2,"config":{},"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"{{Path.GetFileName(weights).Replace('-', ':')}}"}]}""";
        if (form == "list with manifests") manifest = $$"""{"schemaVersion":2,"manifests":[{"runner":"mlx"},{{manifest}}]}""";
        if (form == "list with digests") manifest = $$"""{"schemaVersion":2,"manifests":[{"digest":"{{AddBlob(store, Encoding.UTF8.GetBytes(manifest))}}"}]}""";
        var file = Path.Combine(store.PrimaryRoot, "manifests-v2", "ollama.com", "library", "x", "latest");
        Directory.CreateDirectory(Path.GetDirectoryName(file));
        File.WriteAllText(file, manifest);
        Assert.True(store.DeleteModel("a"));
        Assert.True(File.Exists(weights));
        Assert.Equal(form == "list with digests" ? 2 : 1, Directory.GetFiles(store.BlobsDir).Length); // The system prompt is gone.

        Pull(store, dir, "a");
        File.WriteAllText(file, manifest[..50]);
        Assert.Contains(file, Assert.Throws<IOException>(() => store.DeleteModel("a")).Message);
        File.Delete(file);
        Assert.True(store.DeleteModel("a"));
        Assert.False(File.Exists(weights));
    }, inUseTimeoutMs: 100);

    [Fact]
    public void AFileStaysWhileTheManifestOfAnEmptyTagNeedsIt() => WithStore((store, dir) =>
    {
        var weights = Pull(store, dir, "a");
        File.Copy(ManifestOf(store, "a"), Path.Combine(store.ManifestsDir, "registry.ollama.ai", "library", "b")); // An earlier version wrote it for the name "b:".
        Assert.True(store.DeleteModel("a"));
        Assert.True(File.Exists(weights));
    });

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ADeletionThatCannotReadAnotherManifestDeletesNothing(bool isDamaged) => WithStore((store, dir) =>
    {
        var weights = Pull(store, dir, "a");
        Assert.True(store.CopyModel("a", "b"));
        var manifest = ManifestOf(store, "b");
        if (isDamaged) File.WriteAllText(manifest, File.ReadAllText(manifest)[..100]);
        using (isDamaged ? null : new FileStream(manifest, FileMode.Open, FileAccess.Read, FileShare.None)) // As another program.
        {
            Assert.Contains(manifest, Assert.Throws<IOException>(() => store.DeleteModel("a")).Message);
            Assert.Equal("old", store.Resolve("a").SystemPrompt);
            Assert.True(File.Exists(weights));
        }
        if (isDamaged) Assert.True(store.DeleteModel("b")); // The way out.
        Assert.True(store.DeleteModel("a"));
        Assert.Equal(!isDamaged, File.Exists(weights));
        Assert.Equal(!isDamaged, store.Resolve("b") != null);
    }, inUseTimeoutMs: 100);

    [Theory]
    [InlineData(false)]
    [InlineData(true)] // The owner of the file has put it next to the blobs.
    public void ADeletionKeepsTheModelFileOfAUser(bool isNextToTheBlobs) => WithStore((store, dir) =>
    {
        store.EnsureDirectories();
        var gguf = Path.Combine(isNextToTheBlobs ? store.BlobsDir : dir, "own.gguf");
        TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(gguf);
        store.CreateFromModelfile("a", new ParsedModelfile { From = gguf });
        Assert.True(store.DeleteModel("a"));
        Assert.True(File.Exists(gguf));
    });

    [Fact]
    public void FilesThatAreNoManifestsDoNotPreventADeletion() => WithStore((store, dir) =>
    {
        Pull(store, dir, "a");
        Pull(store, dir, "b");
        File.WriteAllText(Path.Combine(store.ManifestsDir, "1.part"), "{");
        File.WriteAllText(Path.Combine(store.ManifestsDir, "registry.ollama.ai", "notes.txt"), "my models");
        File.WriteAllText(Path.Combine(Path.GetDirectoryName(ManifestOf(store, "b")), ".DS_Store"), "Bud1"); // From the Finder of macOS.
        Assert.True(store.DeleteModel("a"));
    });

    [Fact]
    public void ACopyDuringTheDeletionOfItsSourceIsCompleteOrFails() => WithStore((store, dir) =>
    {
        for (var i = 0; i < 100; i++)
        {
            Pull(store, dir, "a");
            var isCopied = false;
            Parallel.Invoke(() => isCopied = store.CopyModel("a", "b"), () => Assert.True(store.DeleteModel("a")));
            Assert.Equal(isCopied ? "old" : null, store.Resolve("b")?.SystemPrompt);
            Assert.Equal(isCopied, store.DeleteModel("b"));
            Assert.Empty(Directory.GetFiles(store.BlobsDir));
        }
    });

    [Fact]
    public void APullFailsIfADeletionHasRemovedAFileThatItFound() => WithStore((store, dir) =>
    {
        Pull(store, dir, "a");
        var manifest = File.ReadAllText(ManifestOf(store, "a")); // A pull of a model with the same files now finds them in the store.
        Assert.True(store.DeleteModel("a"));
        Assert.Throws<IOException>(() => store.SavePulledManifest("b", manifest));
        Assert.False(store.Contains("b"));
    });

    // ---- Files that are in use during the deletion ----

    [Fact]
    public void ADeletionWaitsForTheRequestsThatReadTheModelFile() => WithStore((store, dir) =>
    {
        var weights = Pull(store, dir, "a");
        var reader = GgufFile.Open(weights); // As /api/tags and /api/show.
        var copy = Task.Run(() => false);
        var end = Task.Run(async () =>
        {
            await Task.Delay(100);
            copy = Task.Run(() => store.CopyModel("a", "b"));
            await Task.Delay(100);
            reader.Dispose();
        });
        Assert.True(store.DeleteModel("a"));
        end.Wait();
        Assert.Empty(Directory.GetFiles(store.BlobsDir));
        Assert.False(copy.Result); // The copy waits for the end of the deletion. Otherwise it is a model without a file.
        Assert.Empty(store.ListModels());
    });

    [Fact]
    public void AModelStaysCompleteIfItsFileIsInUseForALongerTime() => WithStore((store, dir) =>
    {
        if (!OperatingSystem.IsWindows()) return; // Only Windows refuses to delete an open file.
        var weights = Pull(store, dir, "a");
        using (GgufFile.Open(weights))
        {
            Assert.Contains(weights, Assert.Throws<IOException>(() => store.DeleteModel("a")).Message);
            Assert.Equal("old", store.Resolve("a").SystemPrompt);
        }
        Assert.True(store.DeleteModel("a"));
        Assert.Empty(Directory.GetFiles(store.BlobsDir));
        Assert.False(store.DeleteModel("a"));
    }, inUseTimeoutMs: 100);
}
