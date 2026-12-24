// Purpose: zero-dependency async HTTP/1.1 server supporting Content-Length, Transfer-Encoding: chunked (request & response), NDJSON, SSE, CORS, and Expect: 100-continue.
// Responsibilities: listen on any IPv4/IPv6 endpoint without Windows URLACL/admin privileges, limit the memory for a request, dispatch HTTP requests cleanly to ApiServer, tell errors also in a
// stream that has started, end the requests of clients that do not read their response, and end the running requests before the owner releases the models.
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;

namespace Tedd.LLM.Cli.Server;

public sealed class MiniHttpRequest
{
    public string Method { get; init; } = "GET";
    public string RawTarget { get; init; } = "/";
    public string Path { get; init; } = "/";
    public string Query { get; init; } = string.Empty;
    public Dictionary<string, string> Headers { get; } = new(StringComparer.OrdinalIgnoreCase);
    /// <summary>The complete body. It is empty if the handler reads the body itself (see <see cref="MiniHttpServer.HandlerReadsBody"/>).</summary>
    public byte[] Body { get; internal set; } = [];
    internal MiniHttpBodyReader Reader { get; init; }

    public string BodyText => Body.Length == 0 ? string.Empty : Encoding.UTF8.GetString(Body);
}

/// <summary>An error of the client that the server finds before the handler gets the complete request.</summary>
internal sealed class MiniHttpException(int statusCode, string message) : Exception(message)
{
    public int StatusCode { get; } = statusCode;
}

/// <summary>Reads the body of a request while it arrives, and removes the sizes of its chunks.</summary>
internal sealed class MiniHttpBodyReader
{
    private readonly Stream _stream;
    private readonly byte[] _buffer; // From _start to _end: bytes that arrived together with the headers or with the size of a chunk.
    private int _start;
    private int _end;
    private long _left; // The rest of the body, or of the current chunk.
    private bool _moreChunks;
    private bool _afterChunk;
    private bool _asksFirst;

    /// <param name="asksFirst">The client sends the body only after the server has asked for it. Thus it does not send a body that the server refuses.</param>
    public MiniHttpBodyReader(Stream stream, byte[] buffer, int start, int end, long length, bool isChunked, bool asksFirst)
    {
        _stream = stream;
        _buffer = buffer;
        _start = start;
        _end = end;
        _left = length;
        _moreChunks = isChunked;
        _asksFirst = asksFirst;
    }

    private bool AtEnd => _left == 0 && !_moreChunks;

    /// <summary>Write the next bytes to a buffer. The result is their number, which is 0 at the end of the body.</summary>
    public async ValueTask<int> ReadAsync(Memory<byte> target, CancellationToken ct)
    {
        if (AtEnd) return 0;
        if (_asksFirst)
        {
            _asksFirst = false;
            await _stream.WriteAsync("HTTP/1.1 100 Continue\r\n\r\n"u8.ToArray(), ct);
        }
        if (_left == 0) await StartChunkAsync(ct);
        if (_left == 0) return 0;
        target = target[..(int)Math.Min(target.Length, _left)];
        int count;
        if (_start == _end) count = await _stream.ReadAsync(target, ct);
        else
        {
            count = Math.Min(target.Length, _end - _start);
            _buffer.AsMemory(_start, count).CopyTo(target);
            _start += count;
        }
        if (count == 0) throw NotComplete();
        _left -= count;
        return count;
    }

    /// <summary>Read the complete body into memory. If the client tells the length, a body above the limit gets its answer before the client sends it.</summary>
    public async Task<byte[]> ReadAllAsync(long limit, CancellationToken ct)
    {
        MiniHttpException TooLarge() => new(413, $"The request body is larger than the limit of {limit} bytes.");
        if (_left > limit) throw TooLarge();
        var body = new byte[_left];
        var length = 0;
        while (!AtEnd)
        {
            if (length == body.Length) Array.Resize(ref body, (int)Math.Min(Math.Max(4096, 2L * length), limit + 1)); // Chunks do not tell the length of the body.
            length += await ReadAsync(body.AsMemory(length), ct);
            if (length > limit) throw TooLarge();
        }
        Array.Resize(ref body, length);
        return body;
    }

    /// <summary>Read the line with the size of the next chunk. After the last chunk, also read the trailers, because the connection cannot end correctly while the client sends them.</summary>
    private async Task StartChunkAsync(CancellationToken ct)
    {
        if (_afterChunk && await ReadLineAsync(ct) != "") throw new MiniHttpException(400, "Invalid end of a chunk.");
        var line = await ReadLineAsync(ct);
        if (!long.TryParse(line.Split(';')[0].Trim(), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out var size) || size < 0)
            throw new MiniHttpException(400, $"Invalid chunk size '{line}'.");
        _afterChunk = true;
        if (size == 0)
        {
            while (await ReadLineAsync(ct) != "") { }
            _moreChunks = false;
        }
        _left = size;
    }

    private async Task<string> ReadLineAsync(CancellationToken ct)
    {
        const int maxLength = 4096;
        var line = new StringBuilder();
        while (line.Length < maxLength)
        {
            if (_start == _end)
            {
                _start = 0;
                _end = await _stream.ReadAsync(_buffer, ct);
                if (_end == 0) throw NotComplete();
            }
            line.Append((char)_buffer[_start++]);
            if (line.Length >= 2 && line[^2] == '\r' && line[^1] == '\n') return line.ToString(0, line.Length - 2);
        }
        throw new MiniHttpException(400, "A line between the chunks of the request body is too long.");
    }

    private static MiniHttpException NotComplete() => new(400, "The request body is not complete.");
}

/// <summary>
/// The response to one request. The token of the request ends the work for it, for example the wait for a model, but no write: a client that has closed only its send direction can still read. A write
/// ends when the server stops or when the client does not read for the time limit, and fails when the connection is gone.
/// </summary>
public sealed class MiniHttpResponse
{
    /// <summary>The time limit applies to each part of this size, thus a client that reads slowly also gets a large response.</summary>
    private const int MaxWriteBytes = 64 * 1024;

    private readonly Stream _stream;
    private readonly bool _isHead;
    private readonly string _corsOrigin;
    private readonly TimeSpan _writeTimeout;
    private readonly CancellationToken _stop;
    private bool _headersSent;
    private bool _chunked;
    private bool _isEventStream;
    private bool _ended;
    private bool _failed;
    private readonly SemaphoreSlim _write = new(1, 1); // For one chunk at a time. When a generation fails, its last chunk can still wait for a slow client.

    /// <param name="stop">Ends the writes when the server stops.</param>
    internal MiniHttpResponse(Stream stream, bool isHead, string corsOrigin, TimeSpan writeTimeout, CancellationToken stop = default)
    {
        _stream = stream;
        _isHead = isHead;
        _corsOrigin = corsOrigin;
        _writeTimeout = writeTimeout;
        _stop = stop;
    }

    public bool HeadersSent => _headersSent;

    public async Task SendJsonAsync<T>(int statusCode, T payload, JsonSerializerOptions options, CancellationToken ct)
    {
        if (_chunked)
        {
            // An error after the start of a stream cannot change the status. It is the last object of the stream, as in Ollama and llama.cpp.
            var json = JsonSerializer.Serialize(payload, options);
            await WriteChunkAsync(_isEventStream ? $"data: {json}\n\n" : json + "\n", ct);
            return;
        }
        var bytes = JsonSerializer.SerializeToUtf8Bytes(payload, options);
        await SendBytesAsync(statusCode, bytes, "application/json; charset=utf-8", ct);
    }

    /// <summary>
    /// Send an error, also after the start of a stream. In a stream of events it is an object, as in llama.cpp, because the clients of such streams look for its message. Everywhere else it is a text, as
    /// in Ollama.
    /// </summary>
    public Task SendErrorAsync(int statusCode, string message, CancellationToken ct) => _isEventStream
        ? SendJsonAsync(statusCode, new { error = new { code = statusCode, message, type = ErrorType(statusCode) } }, JsonSerializerOptions.Default, ct)
        : SendJsonAsync(statusCode, new { error = message }, JsonSerializerOptions.Default, ct);

    public async Task SendRawJsonAsync(int statusCode, string json, CancellationToken ct)
    {
        var bytes = Encoding.UTF8.GetBytes(json);
        await SendBytesAsync(statusCode, bytes, "application/json; charset=utf-8", ct);
    }

    public async Task SendTextAsync(int statusCode, string text, string contentType = "text/plain; charset=utf-8", CancellationToken ct = default)
    {
        var bytes = Encoding.UTF8.GetBytes(text ?? string.Empty);
        await SendBytesAsync(statusCode, bytes, contentType, ct);
    }

    public async Task SendStatusAsync(int statusCode, CancellationToken ct = default)
    {
        await SendBytesAsync(statusCode, [], null, ct);
    }

    public async Task SendBytesAsync(int statusCode, byte[] body, string contentType, CancellationToken ct)
    {
        if (_headersSent) return;
        _headersSent = true;
        _ended = true;

        var sb = new StringBuilder(256);
        sb.Append("HTTP/1.1 ").Append(statusCode).Append(' ').Append(ReasonPhrase(statusCode)).Append("\r\n");
        if (!string.IsNullOrEmpty(contentType))
            sb.Append("Content-Type: ").Append(contentType).Append("\r\n");
        sb.Append("Content-Length: ").Append(body.Length).Append("\r\n");
        AppendCommonHeaders(sb);
        sb.Append("\r\n");

        var headerBytes = Encoding.ASCII.GetBytes(sb.ToString());
        await WriteAsync(headerBytes);
        if (!_isHead && body.Length > 0)
            await WriteAsync(body);
        await _stream.FlushAsync(_stop);
    }

    public async Task BeginStreamAsync(int statusCode, string contentType, CancellationToken ct)
    {
        if (_headersSent) return;
        _headersSent = true;
        _chunked = true;
        _isEventStream = contentType == "text/event-stream";

        var sb = new StringBuilder(256);
        sb.Append("HTTP/1.1 ").Append(statusCode).Append(' ').Append(ReasonPhrase(statusCode)).Append("\r\n");
        sb.Append("Content-Type: ").Append(contentType).Append("\r\n");
        sb.Append("Transfer-Encoding: chunked\r\n");
        sb.Append("Cache-Control: no-cache\r\n");
        sb.Append("X-Accel-Buffering: no\r\n");
        AppendCommonHeaders(sb);
        sb.Append("\r\n");

        var headerBytes = Encoding.ASCII.GetBytes(sb.ToString());
        await WriteAsync(headerBytes);
        await _stream.FlushAsync(_stop);
    }

    public Task WriteChunkAsync(string text, CancellationToken ct)
        => WriteChunkAsync(Encoding.UTF8.GetBytes(text), ct);

    public async Task WriteChunkAsync(ReadOnlyMemory<byte> data, CancellationToken ct)
    {
        if (!_chunked || _ended || _isHead || data.IsEmpty) return;
        var prefix = Encoding.ASCII.GetBytes(data.Length.ToString("x", CultureInfo.InvariantCulture) + "\r\n");
        await _write.WaitAsync(_stop);
        try
        {
            await WriteAsync(prefix);
            await WriteAsync(data);
            await WriteAsync(CrLf);
            await _stream.FlushAsync(_stop);
        }
        finally { _write.Release(); }
    }

    public async Task EndStreamAsync(CancellationToken ct)
    {
        if (!_chunked || _ended) return;
        _ended = true;
        if (!_isHead)
        {
            await _write.WaitAsync(_stop); // Without a release, because nothing follows.
            await WriteAsync(FinalChunk);
            await _stream.FlushAsync(_stop);
        }
    }

    /// <summary>Write all bytes, or cancel the request if the client does not read for the time limit. After an error, a part of the data can be missing, thus nothing can follow.</summary>
    private async Task WriteAsync(ReadOnlyMemory<byte> data)
    {
        if (_failed) return;
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(_stop);
        for (var start = 0; start < data.Length; start += MaxWriteBytes)
        {
            limit.CancelAfter(_writeTimeout);
            try { await _stream.WriteAsync(data.Slice(start, Math.Min(MaxWriteBytes, data.Length - start)), limit.Token); }
            catch (Exception ex)
            {
                _failed = true;
                if (ex is OperationCanceledException && !_stop.IsCancellationRequested)
                    Console.Error.WriteLine($"A client did not read its response for {_writeTimeout.TotalSeconds:0} s. The response is not complete.");
                throw;
            }
        }
    }

    private void AppendCommonHeaders(StringBuilder sb)
    {
        sb.Append("Connection: close\r\n");
        sb.Append("Date: ").Append(DateTimeOffset.UtcNow.ToString("r", CultureInfo.InvariantCulture)).Append("\r\n");
        if (!string.IsNullOrEmpty(_corsOrigin))
        {
            sb.Append("Access-Control-Allow-Origin: ").Append(_corsOrigin).Append("\r\n");
            sb.Append("Access-Control-Allow-Methods: GET, POST, PUT, DELETE, HEAD, OPTIONS\r\n");
            sb.Append("Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, Accept, Origin\r\n");
            sb.Append("Access-Control-Expose-Headers: *\r\n");
        }
    }

    private static readonly byte[] CrLf = "\r\n"u8.ToArray();
    private static readonly byte[] FinalChunk = "0\r\n\r\n"u8.ToArray();

    /// <summary>The names in llama.cpp and in the OpenAI API.</summary>
    private static string ErrorType(int code) => code switch
    {
        400 => "invalid_request_error",
        404 => "not_found_error",
        _ => "server_error"
    };

    private static string ReasonPhrase(int code) => code switch
    {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "OK"
    };
}

public sealed class MiniHttpServer : IAsyncDisposable
{
    private readonly TcpListener _listener;
    private readonly Func<MiniHttpRequest, MiniHttpResponse, CancellationToken, Task> _handler;
    private readonly string[] _allowedOrigins;
    private readonly CancellationTokenSource _stopCts = new();
    private readonly HashSet<Task> _running = []; // One task for each open connection. The set is also the lock for its content.
    private Task _acceptLoop;
    private bool _disposed;

    /// <summary>Time that <see cref="StopAsync"/> waits for the running requests. They cannot stop during a forward pass or while a model is loaded.</summary>
    internal TimeSpan StopTimeout { get; init; } = TimeSpan.FromSeconds(5);

    /// <summary>
    /// Time that a write waits for a client that does not read. The request of this client uses a model, and without a limit no other model could take its place. The system reports free space for
    /// the client only after it has read approximately 64 KB, thus a client that reads the text aloud needs some minutes for each write.
    /// </summary>
    internal TimeSpan WriteTimeout { get; init; } = TimeSpan.FromMinutes(5);

    /// <summary>The largest body that the server keeps in memory for a handler.</summary>
    internal long MaxBodyBytes { get; init; } = 64L * 1024 * 1024;

    /// <summary>
    /// True for a request whose handler reads the body with <see cref="MiniHttpRequest.Reader"/>. Such a body has no limit, and the handler can answer before the client sends it.
    /// </summary>
    internal Func<MiniHttpRequest, bool> HandlerReadsBody { get; init; } = _ => false;

    /// <summary>A client that gets its answer before the end of its request must send the next part of the request within this time, or close the connection.</summary>
    internal TimeSpan LingerTimeout { get; init; } = TimeSpan.FromSeconds(10);

    public IPEndPoint BoundEndPoint => (IPEndPoint)_listener.LocalEndpoint;
    public string BaseUrl
    {
        get
        {
            var ep = BoundEndPoint;
            var host = ep.Address.Equals(IPAddress.Any) ? "127.0.0.1"
                : ep.Address.Equals(IPAddress.IPv6Any) ? "[::1]"
                : ep.Address.AddressFamily == AddressFamily.InterNetworkV6 ? $"[{ep.Address}]"
                : ep.Address.ToString();
            return $"http://{host}:{ep.Port}";
        }
    }

    public MiniHttpServer(string host, int port, Func<MiniHttpRequest, MiniHttpResponse, CancellationToken, Task> handler)
    {
        _handler = handler ?? throw new ArgumentNullException(nameof(handler));
        var ip = ResolveBindAddress(host);
        _listener = new TcpListener(ip, port);
        if (ip.AddressFamily == AddressFamily.InterNetworkV6 && ip.Equals(IPAddress.IPv6Any))
        {
            try { _listener.Server.DualMode = true; } catch { }
        }

        var originsEnv = Environment.GetEnvironmentVariable("OLLAMA_ORIGINS");
        _allowedOrigins = string.IsNullOrWhiteSpace(originsEnv)
            ? ["*"]
            : originsEnv.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
    }

    public void Start()
    {
        _listener.Start();
        _acceptLoop = Task.Run(() => AcceptLoopAsync(_stopCts.Token));
    }

    /// <summary>Cancel the running requests, close the port, and wait until the requests have ended or <see cref="StopTimeout"/> has passed.</summary>
    public async Task StopAsync()
    {
        if (_disposed) return;
        _stopCts.Cancel();
        try { _listener.Stop(); } catch { }
        if (_acceptLoop != null)
        {
            try { await _acceptLoop; } catch { }
        }
        Task[] running;
        lock (_running) running = [.. _running];
        try { await Task.WhenAll(running).WaitAsync(StopTimeout); } catch { } // Continue after the time limit. The errors of the requests are not important here.
    }

    private async Task AcceptLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            TcpClient client;
            try
            {
                client = await _listener.AcceptTcpClientAsync(ct);
            }
            catch (OperationCanceledException) { break; }
            catch (ObjectDisposedException) { break; }
            catch (SocketException) { if (ct.IsCancellationRequested) break; continue; }

            var request = Task.Run(() => HandleClientAsync(client, ct), CancellationToken.None);
            lock (_running) _running.Add(request);
            _ = request.ContinueWith(r => { lock (_running) _running.Remove(r); }, TaskScheduler.Default);
        }
    }

    private async Task HandleClientAsync(TcpClient client, CancellationToken serverCt)
    {
        using (client)
        {
            Configure(client.Client);
            await using var stream = client.GetStream();
            using var reqCts = CancellationTokenSource.CreateLinkedTokenSource(serverCt);
            var ct = reqCts.Token;
            var resp = new MiniHttpResponse(stream, isHead: false, corsOrigin: "*", WriteTimeout, serverCt); // For a request that the server cannot read.
            var isComplete = false;

            try
            {
                var req = await ReadHeadAsync(stream, ct);
                if (req == null) return;

                var corsOrigin = ResolveCorsOrigin(req.Headers.TryGetValue("Origin", out var orig) ? orig : null);
                resp = new MiniHttpResponse(stream, string.Equals(req.Method, "HEAD", StringComparison.OrdinalIgnoreCase), corsOrigin, WriteTimeout, serverCt);
                if (!HandlerReadsBody(req))
                {
                    req.Body = await req.Reader.ReadAllAsync(MaxBodyBytes, ct);
                    isComplete = true;
                    _ = CancelWhenClosedAsync(stream, reqCts);
                }

                if (string.Equals(req.Method, "OPTIONS", StringComparison.OrdinalIgnoreCase))
                {
                    await resp.SendStatusAsync(204, ct);
                    return;
                }

                await _handler(req, resp, ct);
                if (!resp.HeadersSent)
                    await resp.SendStatusAsync(204, ct);
                else
                    await resp.EndStreamAsync(ct);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested) { } // The client is gone, or the server stops.
            catch (Exception ex)
            {
                // Also an IOException, because it can come from a file or from the source of a pull. If this connection is broken, the write fails too, or has no effect.
                try
                {
                    await resp.SendErrorAsync(ex is MiniHttpException error ? error.StatusCode : 500, ex.Message, ct);
                    await resp.EndStreamAsync(ct);
                }
                catch { }
            }
            if (!isComplete) await LingerAsync(client.Client, stream, serverCt);
        }
    }

    /// <summary>
    /// End a connection whose client can still send a part of its request. If the server closed the connection immediately, the system would answer this part with a reset, and the client would lose
    /// the response. Thus the server first closes only its send direction, and reads until the client closes the connection or sends nothing for some time. The rest of a large file can take minutes.
    /// </summary>
    private async Task LingerAsync(Socket client, NetworkStream stream, CancellationToken serverCt)
    {
        try
        {
            client.Shutdown(SocketShutdown.Send);
            using var silence = CancellationTokenSource.CreateLinkedTokenSource(serverCt);
            var buffer = new byte[64 * 1024];
            do silence.CancelAfter(LingerTimeout);
            while (await stream.ReadAsync(buffer, silence.Token) > 0);
        }
        catch { } // The connection was reset, or the time is over.
    }

    /// <summary>
    /// Set the options of a connection. A client that loses its network or goes to sleep sends no packet, and the server would keep its request forever. Thus the system asks a silent client each 15 s
    /// if it is still there. It ends the connection after some minutes without an answer, and <see cref="CancelWhenClosedAsync"/> then cancels the request.
    /// </summary>
    internal static void Configure(Socket client)
    {
        client.NoDelay = true;
        client.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.KeepAlive, true);
        client.SetSocketOption(SocketOptionLevel.Tcp, SocketOptionName.TcpKeepAliveTime, 15);
        client.SetSocketOption(SocketOptionLevel.Tcp, SocketOptionName.TcpKeepAliveInterval, 15);
    }

    /// <summary>
    /// Cancel the work for a request when its client closes the connection, so that it does not wait for a model and does not generate text for nobody. Each connection has one request, thus the
    /// client sends nothing more. The server cannot see if the client closes only its send direction. As in Ollama, such a client gets no generated text. It gets the response to a request that needs no
    /// loaded model.
    /// </summary>
    private static async Task CancelWhenClosedAsync(NetworkStream stream, CancellationTokenSource request)
    {
        try
        {
            var buffer = new byte[256];
            while (await stream.ReadAsync(buffer, request.Token) > 0) { }
        }
        catch { } // The connection was reset, or the request has ended.
        try { request.Cancel(); }
        catch (ObjectDisposedException) { }
    }

    /// <summary>Read the first line and the headers. The result is null if the client sends no request.</summary>
    private static async Task<MiniHttpRequest> ReadHeadAsync(NetworkStream stream, CancellationToken ct)
    {
        // Read until \r\n\r\n (cap headers at 64 KiB).
        const int maxHeaderBytes = 64 * 1024;
        var headerBuf = new byte[4096];
        var ms = new MemoryStream(4096);
        var headerEnd = -1;

        while (headerEnd < 0)
        {
            var read = await stream.ReadAsync(headerBuf, ct);
            if (read == 0) return null;
            ms.Write(headerBuf, 0, read);
            if (ms.Length > maxHeaderBytes)
                throw new MiniHttpException(431, "HTTP request headers exceeded 64 KiB.");

            var span = ms.GetBuffer().AsSpan(0, (int)ms.Length);
            headerEnd = FindHeaderEnd(span);
        }

        var allBytes = ms.GetBuffer();
        var totalRead = (int)ms.Length;
        var headerText = Encoding.ASCII.GetString(allBytes, 0, headerEnd);

        var lines = headerText.Split("\r\n", StringSplitOptions.None);
        if (lines.Length == 0 || string.IsNullOrWhiteSpace(lines[0])) return null;

        var reqParts = lines[0].Split(' ', 3, StringSplitOptions.RemoveEmptyEntries);
        if (reqParts.Length < 2) return null;

        var method = reqParts[0].ToUpperInvariant();
        var rawTarget = reqParts[1];
        var qIdx = rawTarget.IndexOf('?');
        var path = qIdx >= 0 ? rawTarget[..qIdx] : rawTarget;
        var query = qIdx >= 0 ? rawTarget[(qIdx + 1)..] : string.Empty;

        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        for (var i = 1; i < lines.Length; i++)
        {
            var colon = lines[i].IndexOf(':');
            if (colon <= 0) continue;
            var k = lines[i][..colon].Trim();
            var v = lines[i][(colon + 1)..].Trim();
            headers[k] = headers.TryGetValue(k, out var existing) ? existing + ", " + v : v;
        }

        var isChunked = headers.TryGetValue("Transfer-Encoding", out var te) && te.Contains("chunked", StringComparison.OrdinalIgnoreCase);
        var length = headers.TryGetValue("Content-Length", out var clStr) && long.TryParse(clStr, NumberStyles.None, CultureInfo.InvariantCulture, out var contentLength) ? contentLength : 0;
        var asksFirst = headers.TryGetValue("Expect", out var expect) && expect.Contains("100-continue", StringComparison.OrdinalIgnoreCase);
        var req = new MiniHttpRequest
        {
            Method = method,
            RawTarget = rawTarget,
            Path = path,
            Query = query,
            Reader = new MiniHttpBodyReader(stream, allBytes, headerEnd + 4, totalRead, isChunked ? 0 : length, isChunked, asksFirst)
        };
        foreach (var (k, v) in headers) req.Headers[k] = v;
        return req;
    }

    private static int FindHeaderEnd(ReadOnlySpan<byte> buf)
    {
        for (var i = 0; i + 3 < buf.Length; i++)
            if (buf[i] == '\r' && buf[i + 1] == '\n' && buf[i + 2] == '\r' && buf[i + 3] == '\n')
                return i;
        return -1;
    }

    private string ResolveCorsOrigin(string requestOrigin)
    {
        if (_allowedOrigins.Length == 0) return null;
        if (_allowedOrigins.Contains("*")) return "*";
        if (string.IsNullOrEmpty(requestOrigin)) return _allowedOrigins[0];
        foreach (var allowed in _allowedOrigins)
            if (string.Equals(allowed, requestOrigin, StringComparison.OrdinalIgnoreCase))
                return requestOrigin;
        return null;
    }

    /// <summary>True if only programs on this computer can connect to a server on <paramref name="host"/>.</summary>
    internal static bool IsLocalOnly(string host) => IPAddress.IsLoopback(ResolveBindAddress(host));

    private static IPAddress ResolveBindAddress(string host)
    {
        if (string.IsNullOrWhiteSpace(host) || host is "localhost" or "127.0.0.1")
            return IPAddress.Loopback;
        if (host is "0.0.0.0" or "*")
            return IPAddress.Any;
        if (host is "::" or "[::]")
            return IPAddress.IPv6Any;
        if (host is "::1" or "[::1]")
            return IPAddress.IPv6Loopback;
        var clean = host.Trim('[', ']');
        if (IPAddress.TryParse(clean, out var parsed))
            return parsed;
        return IPAddress.Loopback;
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed) return;
        await StopAsync(); // Before _disposed is set: a disposed server does not stop again.
        _disposed = true;
        _stopCts.Dispose();
    }
}
