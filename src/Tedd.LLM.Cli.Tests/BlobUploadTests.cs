// Purpose: prove that an upload to /api/blobs can only add a complete blob, and never damages one that is already there.
// Responsibilities: clients that leave, and blobs that are in use.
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
}
