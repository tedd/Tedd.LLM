// Purpose: prove that a request to /api/blobs can only add a complete blob, never damages one that is already there, and does not reach files outside of the store.
// Responsibilities: clients that leave, blobs that are in use, blobs that are larger than the limit of other requests, requests that get an answer before their body, and digests that are paths.
// Design intent: raw sockets, because the tests must control when the client closes the connection.
using System.Diagnostics;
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

    // ---- Large blobs ----

    [Fact]
    public Task ABlobCanBeLargerThanTheLimitOfOtherRequests() => MiniHttpServerTests.WithServerAsync(async (server, store, _) =>
    {
        const int part = 1 << 20, parts = 65; // The limit is 64 MiB.
        var data = CreateData(part);
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        for (var i = 0; i < parts; i++) sha.AppendData(data);
        var digest = "sha256:" + Convert.ToHexString(sha.GetHashAndReset()).ToLowerInvariant();

        using var client = new TcpClient();
        await client.ConnectAsync(server);
        var stream = client.GetStream();
        await stream.WriteAsync(Encoding.ASCII.GetBytes($"POST /api/blobs/{digest} HTTP/1.1\r\nContent-Length: {(long)part * parts}\r\n\r\n"));
        for (var i = 0; i < parts; i++) await stream.WriteAsync(data);
        using var reader = new StreamReader(stream);
        Assert.Equal("HTTP/1.1 201 Created", await reader.ReadLineAsync().WaitAsync(Limit));
        Assert.Equal((long)part * parts, new FileInfo(store.GetBlobPath(store.PrimaryRoot, digest)).Length);
    });

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public Task AnUploadGoesToTheDiskAndLeavesNoFileIfItsClientLeaves(bool chunked) => MiniHttpServerTests.WithServerAsync(async (server, store, _) =>
    {
        var data = CreateData(1_000_000);
        store.EnsureDirectories();
        using var client = new TcpClient();
        await client.ConnectAsync(server);
        var stream = client.GetStream();
        var form = chunked ? $"Transfer-Encoding: chunked\r\n\r\n{data.Length:x}\r\n" : $"Content-Length: {data.Length}\r\n\r\n";
        await stream.WriteAsync(Encoding.ASCII.GetBytes($"POST /api/blobs/{DigestOf(data)} HTTP/1.1\r\n{form}"));
        await stream.WriteAsync(data.AsMemory(0, 600_000));
        var time = Stopwatch.StartNew();
        while (Directory.GetFiles(store.BlobsDir) is not [var part] || new FileInfo(part).Length == 0) // The server writes the first part before the client sends the rest.
        {
            Assert.True(time.Elapsed < TimeSpan.FromSeconds(5), "The server does not write the data to a file.");
            await Task.Delay(5);
        }
        client.Close();
        while (Directory.GetFiles(store.BlobsDir).Length > 0)
        {
            Assert.True(time.Elapsed < Limit, "The file is still there.");
            await Task.Delay(5);
        }
    });

    // ---- Answers before the body ----

    [Theory]
    [InlineData("no key", "HTTP/1.1 401 Unauthorized")]
    [InlineData("no digest", "HTTP/1.1 400 Bad Request")]
    [InlineData("known blob", "HTTP/1.1 200 OK")]
    [InlineData("new blob", "HTTP/1.1 100 Continue")]
    public Task AClientSendsOnlyABodyThatTheServerNeeds(string request, string status) => MiniHttpServerTests.WithServerAsync(async (server, store, _) =>
    {
        var data = CreateData(20_000_000);
        var digest = DigestOf(data);
        store.EnsureDirectories();
        if (request == "known blob") File.WriteAllBytes(store.GetBlobPath(store.PrimaryRoot, digest), data);
        var head = $"POST /api/blobs/{(request == "no digest" ? "a" : digest)} HTTP/1.1\r\nContent-Length: {data.Length}\r\n{(request == "no key" ? "" : "Authorization: Bearer key\r\n")}";

        async Task<string> GetStatusAsync(bool ask)
        {
            using var client = new TcpClient();
            await client.ConnectAsync(server);
            var stream = client.GetStream();
            await stream.WriteAsync(Encoding.ASCII.GetBytes(head + (ask ? "Expect: 100-continue\r\n\r\n" : "\r\n")));
            if (!ask) await stream.WriteAsync(data);
            using var reader = new StreamReader(stream);
            return await reader.ReadLineAsync().WaitAsync(Limit);
        }
        Assert.Equal(status, await GetStatusAsync(ask: true));
        // Some clients read the answer only after they have sent the complete body.
        Assert.Equal(request == "new blob" ? "HTTP/1.1 201 Created" : status, await GetStatusAsync(ask: false));
    }, apiKey: "key");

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
