// Purpose: lightweight HTTP client used by Ollama CLI subcommands (ps, stop, create, rm, list, run) when a tedd-llm or Ollama server is already listening on OLLAMA_HOST.
using System.Text;
using System.Text.Json;

namespace Tedd.LLM.Cli.Commands;

public sealed class OllamaHttpClient : IDisposable
{
    private readonly HttpClient _http;
    public string BaseUrl { get; }

    public OllamaHttpClient(string baseUrl)
    {
        BaseUrl = baseUrl.TrimEnd('/');
        var uri = new Uri(BaseUrl);
        var handler = new HttpClientHandler { UseProxy = !uri.IsLoopback };
        _http = new HttpClient(handler) { BaseAddress = uri, Timeout = TimeSpan.FromHours(1) };
    }

    public static string ResolveClientBaseUrl()
    {
        var (host, port) = CliOptionsHelper.ResolveOllamaHost();
        if (host is "0.0.0.0" or "*" or "::" or "[::]") host = "127.0.0.1";
        return $"http://{host}:{port}";
    }

    public async Task<bool> IsReachableAsync(CancellationToken ct = default)
    {
        try
        {
            var uri = new Uri(BaseUrl);
            using var handler = new HttpClientHandler { UseProxy = !uri.IsLoopback };
            using var probe = new HttpClient(handler) { Timeout = TimeSpan.FromMilliseconds(500) };
            using var resp = await probe.GetAsync(BaseUrl + "/api/version", ct);
            return resp.IsSuccessStatusCode;
        }
        catch
        {
            return false;
        }
    }

    public async Task<JsonDocument> GetJsonAsync(string path, CancellationToken ct)
    {
        using var resp = await _http.GetAsync(path, ct);
        resp.EnsureSuccessStatusCode();
        var body = await resp.Content.ReadAsStringAsync(ct);
        return JsonDocument.Parse(body);
    }

    public async Task PostNdjsonAsync(string path, object payload, Action<JsonElement> onLine, CancellationToken ct)
    {
        var json = JsonSerializer.Serialize(payload);
        using var req = new HttpRequestMessage(HttpMethod.Post, path)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json")
        };
        using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct);
        if (!resp.IsSuccessStatusCode)
        {
            var err = await resp.Content.ReadAsStringAsync(ct);
            throw new InvalidOperationException($"Server returned HTTP {(int)resp.StatusCode}: {err}");
        }

        await using var stream = await resp.Content.ReadAsStreamAsync(ct);
        using var reader = new StreamReader(stream, Encoding.UTF8);
        string line;
        while ((line = await reader.ReadLineAsync(ct)) != null)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            using var doc = JsonDocument.Parse(line);
            if (doc.RootElement.TryGetProperty("error", out var errEl) && errEl.ValueKind == JsonValueKind.String)
                throw new InvalidOperationException(errEl.GetString());
            onLine?.Invoke(doc.RootElement);
        }
    }

    public async Task DeleteJsonAsync(string path, object payload, CancellationToken ct)
    {
        var json = JsonSerializer.Serialize(payload);
        using var req = new HttpRequestMessage(HttpMethod.Delete, path)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json")
        };
        using var resp = await _http.SendAsync(req, ct);
        if (!resp.IsSuccessStatusCode)
        {
            var err = await resp.Content.ReadAsStringAsync(ct);
            throw new InvalidOperationException($"Server returned HTTP {(int)resp.StatusCode}: {err}");
        }
    }

    public void Dispose() => _http.Dispose();
}

internal static class CliOptionsHelper
{
    public static (string Host, int Port) ResolveOllamaHost()
        => LlamaCliOptions.ResolveListenAddress(null, null, 11434);
}
