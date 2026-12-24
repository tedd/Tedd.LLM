// Purpose: prove that a request to /api/blobs can only add a complete blob, never damages one that is already there, and does not reach files outside of the store.
// Responsibilities: clients that leave, blobs that are in use, and digests that are paths.
// Design intent: raw sockets, because the tests must control when the client closes the connection.
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using Tedd.LLM.Cli.Models;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

public sealed class BlobUploadTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(60);

    private static byte[] CreateData(int length)
    {
        var data = new byte[length];
        new Random(1).NextBytes(data);
        return data;
    }

    private static string DigestOf(byte[] data) => "sha256:" + Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();

    private static async Task<string> UploadAsync(IPEndPoint server, string digest, byte[] data, bool closeSend = false)
    {
        using var client = new TcpClient();
        await client.ConnectAsync(server);
        var stream = client.GetStream();
        await stream.WriteAsync(Encoding.ASCII.GetBytes($"POST /api/blobs/{digest} HTTP/1.1\r\nContent-Length: {data.Length}\r\n\r\n"));
        await stream.WriteAsync(data);
        if (closeSend) client.Client.Shutdown(SocketShutdown.Send);
        using var reader = new StreamReader(stream);
        return await reader.ReadToEndAsync().WaitAsync(Limit);
    }

    [Fact]
    public Task AnUploadIsCompleteAlsoWhenItsClientHasClosedItsSendDirection() => MiniHttpServerTests.WithServerAsync(async (server, store, _) =>
    {
        var data = CreateData(8_000_000); // The server sees the end of the connection before it has computed the digest.
        var digest = DigestOf(data);
        Assert.StartsWith("HTTP/1.1 201 Created\r\n", await UploadAsync(server, digest, data, closeSend: true));
        Assert.Equal(data, File.ReadAllBytes(store.GetBlobPath(store.PrimaryRoot, digest)));
        Assert.Single(Directory.GetFiles(store.BlobsDir));
    });

    [Fact]
    public Task AnUploadDoesNotWriteToABlobThatIsInUse() => MiniHttpServerTests.WithServerAsync(async (server, store, _) =>
    {
        var data = CreateData(1000);
        var digest = DigestOf(data);
        var path = store.GetBlobPath(store.PrimaryRoot, digest);
        store.EnsureDirectories();
        File.WriteAllBytes(path, data);
        using (new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read)) // As a loaded model.
            Assert.StartsWith("HTTP/1.1 200 OK\r\n", await UploadAsync(server, digest, data));
        Assert.Equal(data, File.ReadAllBytes(path));
        Assert.Single(Directory.GetFiles(store.BlobsDir));
    });

    [Fact]
    public Task AnUploadWithAnotherDigestLeavesNoFile() => MiniHttpServerTests.WithServerAsync(async (server, store, _) =>
    {
        var response = await UploadAsync(server, DigestOf(CreateData(10)), CreateData(1000));
        Assert.StartsWith("HTTP/1.1 400 Bad Request\r\n", response);
        Assert.Contains("digest mismatch", response);
        Assert.Empty(Directory.GetFiles(store.BlobsDir));
    });

    // ---- Digests that are paths ----

    [Theory]
    [InlineData("..%2F..%2Fsecret.txt")] // The file exists.
    [InlineData("..%2F..%2Fnothing.txt")]
    [InlineData("sha256:..%2F..%2F..%2Fsecret.txt")]
    [InlineData("sha256:0123456789abcdef")]
    [InlineData("sha512:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")]
    [InlineData("sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdeg")]
    [InlineData("sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef%0A")]
    public Task ATextThatIsNoDigestIsRefused(string digest) => MiniHttpServerTests.WithServerAsync(async (server, _, dir) =>
    {
        File.WriteAllText(Path.Combine(dir, "secret.txt"), "secret");
        foreach (var method in new[] { "HEAD", "POST" })
            Assert.StartsWith("HTTP/1.1 400 Bad Request\r\n", await MiniHttpServerTests.SendAsync(server, $"{method} /api/blobs/{digest} HTTP/1.1\r\n\r\n"));
    });

    [Fact]
    public Task BothFormsOfADigestNameTheSameBlob() => MiniHttpServerTests.WithServerAsync(async (server, store, _) =>
    {
        var data = CreateData(1000);
        var digest = DigestOf(data);
        var file = digest.Replace(':', '-');
        Task<string> FindAsync(string name) => MiniHttpServerTests.SendAsync(server, $"HEAD /api/blobs/{name} HTTP/1.1\r\n\r\n");
        Assert.StartsWith("HTTP/1.1 404 Not Found\r\n", await FindAsync(digest));
        Assert.StartsWith("HTTP/1.1 201 Created\r\n", await UploadAsync(server, file, data));
        Assert.StartsWith("HTTP/1.1 200 OK\r\n", await FindAsync(digest));
        Assert.StartsWith("HTTP/1.1 200 OK\r\n", await FindAsync(file));
        Assert.StartsWith("HTTP/1.1 200 OK\r\n", await FindAsync("sha256:" + digest[7..].ToUpperInvariant()));
        Assert.Equal(file, Path.GetFileName(Assert.Single(Directory.GetFiles(store.BlobsDir))));
    });

    [Fact]
    public Task AModelIsNotCreatedFromAPathInTheListOfItsBlobs() => MiniHttpServerTests.WithServerAsync(async (server, store, dir) =>
    {
        TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(Path.Combine(dir, "a.gguf"));
        const string body = "{\"model\":\"test\",\"files\":{\"a.gguf\":\"../../a.gguf\"}}";
        Assert.StartsWith("HTTP/1.1 400 Bad Request\r\n", await MiniHttpServerTests.SendAsync(server, $"POST /api/create HTTP/1.1\r\nContent-Length: {body.Length}\r\n\r\n{body}"));
        Assert.Empty(store.ListModels());
    });
}
