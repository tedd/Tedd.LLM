// Purpose: prove that a pull adds only complete blobs to the store, and that a pull that does not end leaves nothing there.
// Responsibilities: pulls from a registry and from a URL, sources that fail or send wrong data, callers that cancel, and files that an ended process left.
// Design intent: a local server is the source, so that the tests need no network and control when the source stops to send.
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Server;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

public sealed class ModelPullerTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(60);

    /// <summary>Run a test with a model file and a source that offers it as a URL and as the model library/test of a registry.</summary>
    /// <param name="send">Sends the content of the model file.</param>
    private static async Task WithSourceAsync(Func<MiniHttpResponse, byte[], CancellationToken, Task> send, Func<ModelStore, Func<string, string>, byte[], Task> test, string digest = null)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "a.gguf");
            TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(path);
            var content = File.ReadAllBytes(path);
            digest ??= "sha256:" + Convert.ToHexString(SHA256.HashData(content)).ToLowerInvariant();
            var manifest = $"{{\"schemaVersion\":2,\"layers\":[{{\"mediaType\":\"application/vnd.ollama.image.model\",\"digest\":\"{digest}\",\"size\":{content.Length}}}]}}";
            await using var source = new MiniHttpServer("127.0.0.1", 0, (request, response, ct) =>
                request.Path.Contains("/manifests/") ? response.SendTextAsync(200, manifest, ct: ct) : send(response, content, ct));
            source.Start();
            var store = new ModelStore(Path.Combine(dir, "store"), discoverOllamaStore: false);
            await test(store, kind => kind == "url" ? $"{source.BaseUrl}/test.gguf" : $"{source.BoundEndPoint}/library/test", content);
        }
        finally { TeddLlmCliTests.CleanupTempDir(dir); }
    }

    private static Task SendAllAsync(MiniHttpResponse response, byte[] content, CancellationToken ct) => response.SendBytesAsync(200, content, "application/octet-stream", ct);

    [Theory]
    [InlineData("url", "test:latest")]
    [InlineData("registry", null)]
    public Task APullAddsTheModel(string kind, string name) => WithSourceAsync(SendAllAsync, async (store, reference, content) =>
    {
        var progress = new List<PullProgress>();
        var entry = await new ModelPuller(store, insecure: true).PullAsync(reference(kind), progress.Add, CancellationToken.None).WaitAsync(Limit);
        Assert.Equal(name ?? reference(kind) + ":latest", entry.Name);
        Assert.Equal(content, File.ReadAllBytes(entry.ModelPath));
        Assert.Equal(entry.ModelPath, Assert.Single(Directory.GetFiles(store.BlobsDir)));
        Assert.Equal("success", progress[^1].Status);
        Assert.Contains(progress, p => p.Total == content.Length && p.Completed == content.Length);
    });

    [Theory]
    [InlineData("url")]
    [InlineData("registry")]
    public Task ACancelledPullLeavesNoFile(string kind) => WithSourceAsync(async (response, content, ct) =>
    {
        await response.BeginStreamAsync(200, "application/octet-stream", ct);
        await response.WriteChunkAsync(content.AsMemory(0, 1000), ct);
        await Task.Delay(Timeout.Infinite, ct);
    }, async (store, reference, _) =>
    {
        using var cancel = new CancellationTokenSource();
        var pull = new ModelPuller(store, insecure: true).PullAsync(reference(kind), null, cancel.Token);
        while (!pull.IsCompleted && Directory.GetFiles(store.BlobsDir).Length == 0) await Task.Delay(5);
        cancel.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => pull.WaitAsync(Limit));
        Assert.Empty(Directory.GetFiles(store.BlobsDir));
        Assert.Empty(store.ListModels());
    });

    [Fact]
    public Task APullWithAnotherDigestLeavesNoFile() => WithSourceAsync(SendAllAsync, async (store, reference, _) =>
    {
        var error = await Assert.ThrowsAsync<InvalidDataException>(() => new ModelPuller(store, insecure: true).PullAsync(reference("registry"), null, CancellationToken.None).WaitAsync(Limit));
        Assert.Contains("digest mismatch", error.Message);
        Assert.Empty(Directory.GetFiles(store.BlobsDir));
    }, digest: "sha256:" + new string('0', 64));

    [Fact]
    public Task ARegistryCannotNameAFileOutsideOfTheStore() => WithSourceAsync(SendAllAsync, async (store, reference, _) =>
    {
        await Assert.ThrowsAsync<ArgumentException>(() => new ModelPuller(store, insecure: true).PullAsync(reference("registry"), null, CancellationToken.None).WaitAsync(Limit));
        Assert.Empty(store.ListModels());
    }, digest: "../../a.gguf");

    [Fact]
    public async Task TheStartOfTheServerDeletesThePartsThatAnEndedProcessLeft()
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        try
        {
            var store = new ModelStore(Path.Combine(dir, "store"), discoverOllamaStore: false);
            store.EnsureDirectories();
            void Add(string directory, string name, int days)
            {
                var path = Path.Combine(directory, name);
                File.WriteAllText(path, name);
                File.SetLastWriteTimeUtc(path, DateTime.UtcNow.AddDays(-days));
            }
            Add(store.BlobsDir, "download-1.part", 2);
            Add(store.BlobsDir, "sha256-1.part", 2);
            Add(store.BlobsDir, "running.part", 0); // Another process can still write this file.
            Add(store.BlobsDir, "sha256-1", 2);
            Add(store.ManifestsDir, "manifest.part", 2);
            using var manager = new ModelManager(store);
            await using var server = new ApiServer(manager, "127.0.0.1", 0);
            server.Start();
            Assert.Equal(["running.part", "sha256-1"], Directory.GetFiles(store.BlobsDir).Select(Path.GetFileName).Order(StringComparer.Ordinal));
            Assert.Empty(Directory.GetFiles(store.ManifestsDir));
        }
        finally { TeddLlmCliTests.CleanupTempDir(dir); }
    }
}
