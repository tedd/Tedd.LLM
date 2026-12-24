// Purpose: prove that a client gets its response in all cases in which it can still read it, and that the server notices the clients that are gone.
// Responsibilities: clients that close only their send direction, and clients that disappear without a packet.
// Design intent: raw sockets, because HttpClient hides how a connection ends and sends a request again when it gets no response.
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Server;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

public sealed class MiniHttpServerTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(60);

    /// <summary>Send a request and read until the server closes the connection.</summary>
    internal static async Task<string> SendAsync(IPEndPoint server, string request, bool closeSend = false)
    {
        using var client = new TcpClient();
        await client.ConnectAsync(server);
        var stream = client.GetStream();
        await stream.WriteAsync(Encoding.UTF8.GetBytes(request));
        if (closeSend) client.Client.Shutdown(SocketShutdown.Send);
        using var reader = new StreamReader(stream);
        return await reader.ReadToEndAsync().WaitAsync(Limit);
    }

    /// <summary>Run a test with a server that has an empty store.</summary>
    internal static async Task WithServerAsync(Func<IPEndPoint, ModelStore, string, Task> test, string apiKey = null)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        try
        {
            var store = new ModelStore(Path.Combine(dir, "store"), discoverOllamaStore: false);
            using var manager = new ModelManager(store);
            await using var server = new ApiServer(manager, "127.0.0.1", 0, apiKey);
            server.Start();
            await test(new IPEndPoint(IPAddress.Loopback, server.Port), store, dir);
        }
        finally { TeddLlmCliTests.CleanupTempDir(dir); }
    }

    // ---- Clients that close only their send direction ----

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AResponseDoesNotNeedTheSendDirectionOfItsClient(bool stream)
    {
        await using var server = new MiniHttpServer("127.0.0.1", 0, async (_, response, ct) =>
        {
            var cancelled = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            using var registration = ct.Register(cancelled.SetResult);
            await cancelled.Task; // The server has seen the end of the send direction.
            if (stream)
            {
                await response.BeginStreamAsync(200, "text/plain", ct);
                await response.WriteChunkAsync("late", ct);
            }
            else await response.SendTextAsync(200, "late", ct: ct);
        });
        server.Start();
        var response = await SendAsync(server.BoundEndPoint, "GET / HTTP/1.1\r\n\r\n", closeSend: true);
        Assert.EndsWith(stream ? "\r\n\r\n4\r\nlate\r\n0\r\n\r\n" : "\r\n\r\nlate", response);
    }

    [Theory]
    [InlineData("GET", "/", "200 OK", "Ollama is running")]
    [InlineData("GET", "/health", "200 OK", "\"ok\"")]
    [InlineData("GET", "/api/version", "200 OK", "\"version\"")]
    [InlineData("GET", "/api/ps", "200 OK", "\"models\"")]
    [InlineData("GET", "/api/tags", "200 OK", "\"models\"")]
    [InlineData("GET", "/v1/models", "200 OK", "\"list\"")]
    [InlineData("POST", "/api/show", "404 Not Found", " not found\"")]
    [InlineData("DELETE", "/api/delete", "404 Not Found", " not found\"")]
    [InlineData("GET", "/nothing", "404 Not Found", "page not found")]
    [InlineData("OPTIONS", "/api/chat", "204 No Content", "")]
    public Task AQuickRequestGetsItsResponseAfterTheClientHasClosedItsSendDirection(string method, string path, string status, string body) => WithServerAsync(async (server, _, _) =>
    {
        const string model = "{\"model\":\"none\"}";
        var response = await SendAsync(server, $"{method} {path} HTTP/1.0\r\nContent-Length: {model.Length}\r\n\r\n{model}", closeSend: true);
        Assert.StartsWith($"HTTP/1.1 {status}\r\n", response);
        Assert.Contains(body, response);
    });

    [Theory]
    [InlineData("modelfile")]
    [InlineData("path")]
    public Task AModelIsCreatedForAClientThatHasClosedItsSendDirection(string field) => WithServerAsync(async (server, store, dir) =>
    {
        var gguf = Path.Combine(dir, "a.gguf");
        TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(gguf);
        var modelfile = $"FROM {gguf}\n";
        var modelfilePath = Path.Combine(dir, "Modelfile");
        File.WriteAllText(modelfilePath, modelfile);
        var body = JsonSerializer.Serialize(new Dictionary<string, string> { ["model"] = "test", [field] = field == "path" ? modelfilePath : modelfile });
        var response = await SendAsync(server, $"POST /api/create HTTP/1.1\r\nContent-Length: {Encoding.UTF8.GetByteCount(body)}\r\n\r\n{body}", closeSend: true);
        Assert.EndsWith("{\"status\":\"success\"}\n\r\n0\r\n\r\n", response);
        Assert.NotNull(store.Resolve("test"));
    });

    // ---- Clients that disappear ----

    [Fact]
    public async Task TheSystemAsksASilentClientIfItIsStillThere()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        using var client = new TcpClient();
        await client.ConnectAsync((IPEndPoint)listener.LocalEndpoint);
        using var accepted = await listener.AcceptTcpClientAsync();
        MiniHttpServer.Configure(accepted.Client);
        Assert.NotEqual(0, (int)accepted.Client.GetSocketOption(SocketOptionLevel.Socket, SocketOptionName.KeepAlive));
        // The default of Windows and Linux is 2 hours.
        Assert.InRange((int)accepted.Client.GetSocketOption(SocketOptionLevel.Tcp, SocketOptionName.TcpKeepAliveTime), 1, 60);
        Assert.InRange((int)accepted.Client.GetSocketOption(SocketOptionLevel.Tcp, SocketOptionName.TcpKeepAliveInterval), 1, 60);
    }
}
