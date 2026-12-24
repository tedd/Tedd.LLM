// Purpose: prove that a client gets its response in all cases in which it can still read it, and that the server notices the clients that are gone.
// Responsibilities: clients that close only their send direction, clients that disappear without a packet, errors after the start of a stream, and errors of files and
// other connections, which are not errors of the connection to the client.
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

    // ---- Errors after the start of a stream ----

    private static string Chunk(string text) => $"{Encoding.UTF8.GetByteCount(text):x}\r\n{text}\r\n";

    [Theory]
    [InlineData("application/x-ndjson", "{\"error\":\"reason\"}\n")]
    [InlineData("text/event-stream", "data: {\"error\":{\"code\":500,\"message\":\"reason\",\"type\":\"server_error\"}}\n\n")]
    public async Task AnErrorAfterTheStartOfAStreamIsTheLastObjectOfTheStream(string type, string error)
    {
        await using var server = new MiniHttpServer("127.0.0.1", 0, async (_, response, ct) =>
        {
            await response.BeginStreamAsync(200, type, ct);
            await response.WriteChunkAsync("first\n", ct);
            throw new FormatException("reason");
        });
        server.Start();
        var response = await SendAsync(server.BoundEndPoint, "GET / HTTP/1.1\r\n\r\n");
        Assert.EndsWith($"\r\n\r\n{Chunk("first\n")}{Chunk(error)}0\r\n\r\n", response);
        Assert.Equal(0, response.LastIndexOf("HTTP/1.1", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public Task APullThatFailsTellsTheReason(bool stream) => WithServerAsync(async (server, _, _) =>
    {
        await using var registry = new MiniHttpServer("127.0.0.1", 0, (_, response, ct) => response.SendTextAsync(404, "no such model", ct: ct));
        registry.Start();
        var body = $"{{\"model\":\"{registry.BoundEndPoint}/library/test\",\"insecure\":true,\"stream\":{(stream ? "true" : "false")}}}";
        var response = await SendAsync(server, $"POST /api/pull HTTP/1.1\r\nContent-Length: {body.Length}\r\n\r\n{body}");
        Assert.StartsWith(stream ? "HTTP/1.1 200 OK\r\n" : "HTTP/1.1 400 Bad Request\r\n", response);
        Assert.Contains("{\"error\":\"Failed to pull manifest", response);
        Assert.Contains("(HTTP 404): no such model\"}", response);
        if (stream) Assert.EndsWith("\"}\n\r\n0\r\n\r\n", response);
    });

    /// <summary>A connection that calls the test before each write.</summary>
    private sealed class Connection(Func<string, Task> beforeWrite) : MemoryStream
    {
        public string Text => Encoding.UTF8.GetString(ToArray());

        public override async ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken ct = default)
        {
            await beforeWrite(Encoding.UTF8.GetString(buffer.Span));
            await base.WriteAsync(buffer, ct);
        }
    }

    [Fact]
    public async Task AnErrorWaitsForTheChunkThatAClientStillReads()
    {
        // A generation does not wait for its last chunk when it fails.
        var read = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var connection = new Connection(text => text == "slow\n" ? read.Task : Task.CompletedTask);
        var response = new MiniHttpResponse(connection, isHead: false, corsOrigin: null, writeTimeout: Limit);
        await response.BeginStreamAsync(200, "application/x-ndjson", CancellationToken.None);
        var chunk = response.WriteChunkAsync("slow\n", CancellationToken.None);
        var error = response.SendErrorAsync(500, "reason", CancellationToken.None);
        Assert.False(error.IsCompleted);
        read.SetResult();
        await chunk.WaitAsync(Limit);
        await error.WaitAsync(Limit);
        Assert.EndsWith($"\r\n\r\n{Chunk("slow\n")}{Chunk("{\"error\":\"reason\"}\n")}", connection.Text);
    }

    [Fact]
    public async Task NothingFollowsAChunkThatIsNotComplete()
    {
        var connection = new Connection(text => text == "lost\n" ? throw new IOException("The connection is gone.") : Task.CompletedTask);
        var response = new MiniHttpResponse(connection, isHead: false, corsOrigin: null, writeTimeout: Limit);
        await response.BeginStreamAsync(200, "application/x-ndjson", CancellationToken.None);
        await Assert.ThrowsAsync<IOException>(() => response.WriteChunkAsync("lost\n", CancellationToken.None));
        await response.SendErrorAsync(500, "reason", CancellationToken.None);
        await response.EndStreamAsync(CancellationToken.None);
        Assert.EndsWith("\r\n\r\n5\r\n", connection.Text);
    }

    // ---- Errors of files and other connections ----

    [Theory]
    [InlineData(typeof(IOException))]
    [InlineData(typeof(SocketException))]
    [InlineData(typeof(TaskCanceledException))] // The type for the time limit of an HTTP request, for example of a pull.
    public async Task AnErrorOfTheHandlerGetsAResponse(Type type)
    {
        await using var server = new MiniHttpServer("127.0.0.1", 0, (_, _, _) => throw (Exception)Activator.CreateInstance(type));
        server.Start();
        var response = await SendAsync(server.BoundEndPoint, "GET / HTTP/1.1\r\n\r\n");
        Assert.StartsWith("HTTP/1.1 500 Internal Server Error\r\n", response);
        Assert.Contains("\r\n\r\n{\"error\":\"", response);
    }

    [Fact]
    public Task AModelFileThatAnotherProgramWritesGivesAnError() => WithServerAsync(async (server, _, dir) =>
    {
        var path = Path.Combine(dir, "a.gguf");
        TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(path);
        using var writer = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        var body = JsonSerializer.Serialize(new { model = path, prompt = "a" });
        var response = await SendAsync(server, $"POST /api/generate HTTP/1.1\r\nContent-Length: {body.Length}\r\n\r\n{body}");
        Assert.StartsWith("HTTP/1.1 500 Internal Server Error\r\n", response);
        Assert.Contains("a.gguf", response);
    });

    [Fact]
    public Task APullWhoseSourceIsLostTellsTheReason() => WithServerAsync(async (server, _, _) =>
    {
        using var source = new TcpListener(IPAddress.Loopback, 0);
        source.Start();
        var download = Task.Run(async () =>
        {
            using var client = await source.AcceptTcpClientAsync();
            await client.GetStream().ReadAsync(new byte[1000]);
            await client.GetStream().WriteAsync("HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\nonly a part"u8.ToArray());
        });
        var body = $"{{\"model\":\"http://{source.LocalEndpoint}/test.gguf\"}}";
        var response = await SendAsync(server, $"POST /api/pull HTTP/1.1\r\nContent-Length: {body.Length}\r\n\r\n{body}");
        await download.WaitAsync(Limit);
        Assert.Contains("{\"error\":\"The response ended prematurely", response);
        Assert.EndsWith("\"}\n\r\n0\r\n\r\n", response);
    });
}
