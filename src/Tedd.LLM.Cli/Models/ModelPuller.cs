// Purpose: download GGUF models from Ollama's OCI v2 registry, Hugging Face repositories, or direct HTTPS URLs into ModelStore.
// Responsibilities: stream blobs with SHA-256 verification, atomic rename, resume-safe temp files, and structured progress callbacks for CLI & /api/pull NDJSON.
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Tedd.LLM.Cli.Models;

public readonly record struct PullProgress(string Status, string Digest = null, long? Total = null, long? Completed = null);

public sealed class ModelPuller
{
    private readonly ModelStore _store;
    private readonly bool _insecure;

    public ModelPuller(ModelStore store, bool insecure = false)
    {
        _store = store;
        _insecure = insecure;
    }

    public async Task<LocalModelEntry> PullAsync(string modelRef, Action<PullProgress> onProgress, CancellationToken ct)
    {
        _store.EnsureDirectories();
        var trimmed = (modelRef ?? string.Empty).Trim();
        if (string.IsNullOrEmpty(trimmed))
            throw new ArgumentException("Model name is required.", nameof(modelRef));

        using var handler = new HttpClientHandler
        {
            AllowAutoRedirect = true,
            AutomaticDecompression = DecompressionMethods.GZip | DecompressionMethods.Deflate
        };
        if (_insecure)
            handler.ServerCertificateCustomValidationCallback = HttpClientHandler.DangerousAcceptAnyServerCertificateValidator;

        using var http = new HttpClient(handler) { Timeout = TimeSpan.FromHours(2) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("tedd-llm/0.1.0");

        if (trimmed.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
            trimmed.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
        {
            return await PullDirectUrlAsync(http, trimmed, onProgress, ct);
        }

        var (registry, ns, model, tag, display) = ModelStore.ParseModelName(trimmed);
        if (registry == "hf.co")
            return await PullHuggingFaceAsync(http, ns, model, tag, display, onProgress, ct);

        return await PullOciRegistryAsync(http, registry, ns, model, tag, display, onProgress, ct);
    }

    private async Task<LocalModelEntry> PullOciRegistryAsync(
        HttpClient http,
        string registry,
        string ns,
        string model,
        string tag,
        string display,
        Action<PullProgress> onProgress,
        CancellationToken ct)
    {
        onProgress?.Invoke(new PullProgress("pulling manifest"));

        var scheme = _insecure ? "http" : "https";
        var manifestUrl = $"{scheme}://{registry}/v2/{ns}/{model}/manifests/{tag}";
        using var req = new HttpRequestMessage(HttpMethod.Get, manifestUrl);
        req.Headers.Accept.ParseAdd("application/vnd.docker.distribution.manifest.v2+json");
        req.Headers.Accept.ParseAdd("application/vnd.oci.image.manifest.v1+json");

        using var resp = await SendWithBearerAuthAsync(http, req, ct);
        if (!resp.IsSuccessStatusCode)
        {
            var errBody = await resp.Content.ReadAsStringAsync(ct);
            throw new InvalidOperationException($"Failed to pull manifest for '{display}' (HTTP {(int)resp.StatusCode}): {errBody}");
        }

        var manifestJson = await resp.Content.ReadAsStringAsync(ct);
        using var doc = JsonDocument.Parse(manifestJson);

        var blobsToFetch = new List<(string Digest, long Size)>();
        if (doc.RootElement.TryGetProperty("config", out var cfg) && cfg.TryGetProperty("digest", out var cd))
        {
            var sz = cfg.TryGetProperty("size", out var csz) && csz.TryGetInt64(out var v) ? v : 0;
            blobsToFetch.Add((cd.GetString(), sz));
        }
        if (doc.RootElement.TryGetProperty("layers", out var layers) && layers.ValueKind == JsonValueKind.Array)
        {
            foreach (var layer in layers.EnumerateArray())
            {
                if (!layer.TryGetProperty("digest", out var ld)) continue;
                var sz = layer.TryGetProperty("size", out var lsz) && lsz.TryGetInt64(out var v) ? v : 0;
                blobsToFetch.Add((ld.GetString(), sz));
            }
        }

        foreach (var (digest, expectedSize) in blobsToFetch)
        {
            if (string.IsNullOrEmpty(digest)) continue;
            var destPath = _store.GetBlobPath(_store.PrimaryRoot, digest);
            if (File.Exists(destPath))
            {
                var existingLen = new FileInfo(destPath).Length;
                onProgress?.Invoke(new PullProgress($"pulling {ShortDigest(digest)}", digest, expectedSize > 0 ? expectedSize : existingLen, existingLen));
                continue;
            }

            var blobUrl = $"{scheme}://{registry}/v2/{ns}/{model}/blobs/{digest}";
            await DownloadBlobVerifiedAsync(http, blobUrl, destPath, digest, expectedSize, onProgress, ct);
        }

        onProgress?.Invoke(new PullProgress("verifying sha256 digest"));
        onProgress?.Invoke(new PullProgress("writing manifest"));
        var entry = _store.SavePulledManifest(display, manifestJson);
        onProgress?.Invoke(new PullProgress("success"));
        return entry;
    }

    private async Task<LocalModelEntry> PullHuggingFaceAsync(
        HttpClient http,
        string owner,
        string repo,
        string quantTag,
        string display,
        Action<PullProgress> onProgress,
        CancellationToken ct)
    {
        onProgress?.Invoke(new PullProgress("pulling manifest"));

        var hfToken = Environment.GetEnvironmentVariable("HF_TOKEN") ?? Environment.GetEnvironmentVariable("HUGGING_FACE_HUB_TOKEN");
        if (!string.IsNullOrWhiteSpace(hfToken))
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", hfToken);

        var treeUrl = $"https://huggingface.co/api/models/{owner}/{repo}/tree/main";
        using var treeResp = await http.GetAsync(treeUrl, ct);
        if (!treeResp.IsSuccessStatusCode)
            throw new InvalidOperationException($"Failed to query Hugging Face repo '{owner}/{repo}' (HTTP {(int)treeResp.StatusCode}).");

        var treeJson = await treeResp.Content.ReadAsStringAsync(ct);
        using var doc = JsonDocument.Parse(treeJson);

        var ggufs = new List<(string Path, long Size)>();
        foreach (var item in doc.RootElement.EnumerateArray())
        {
            var path = item.TryGetProperty("path", out var pe) ? pe.GetString() ?? "" : "";
            if (!path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)) continue;
            if (path.Contains("mmproj", StringComparison.OrdinalIgnoreCase)) continue;
            var size = item.TryGetProperty("size", out var se) && se.TryGetInt64(out var s) ? s : 0;
            ggufs.Add((path, size));
        }

        if (ggufs.Count == 0)
            throw new InvalidOperationException($"No .gguf files found in Hugging Face repository '{owner}/{repo}'.");

        var preferred = string.Equals(quantTag, "latest", StringComparison.OrdinalIgnoreCase)
            ? ggufs.FirstOrDefault(g => g.Path.Contains("Q4_K_M", StringComparison.OrdinalIgnoreCase))
            : ggufs.FirstOrDefault(g => g.Path.Contains(quantTag, StringComparison.OrdinalIgnoreCase));

        if (string.IsNullOrEmpty(preferred.Path))
            preferred = ggufs[0];

        var downloadUrl = $"https://huggingface.co/{owner}/{repo}/resolve/main/{Uri.EscapeDataString(preferred.Path).Replace("%2F", "/")}";
        var (digest, actualSize) = await DownloadUnknownDigestBlobAsync(http, downloadUrl, preferred.Size, onProgress, ct);

        var manifestJson = JsonSerializer.Serialize(new
        {
            schemaVersion = 2,
            mediaType = "application/vnd.docker.distribution.manifest.v2+json",
            layers = new[]
            {
                new
                {
                    mediaType = "application/vnd.ollama.image.model",
                    digest,
                    size = actualSize
                }
            }
        });

        onProgress?.Invoke(new PullProgress("writing manifest"));
        var entry = _store.SavePulledManifest(display, manifestJson);
        onProgress?.Invoke(new PullProgress("success"));
        return entry;
    }

    private async Task<LocalModelEntry> PullDirectUrlAsync(HttpClient http, string url, Action<PullProgress> onProgress, CancellationToken ct)
    {
        var uri = new Uri(url);
        var fileName = Path.GetFileNameWithoutExtension(uri.AbsolutePath);
        if (string.IsNullOrWhiteSpace(fileName)) fileName = "downloaded-model";
        var (digest, actualSize) = await DownloadUnknownDigestBlobAsync(http, url, 0, onProgress, ct);

        var manifestJson = JsonSerializer.Serialize(new
        {
            schemaVersion = 2,
            mediaType = "application/vnd.docker.distribution.manifest.v2+json",
            layers = new[]
            {
                new
                {
                    mediaType = "application/vnd.ollama.image.model",
                    digest,
                    size = actualSize
                }
            }
        });

        onProgress?.Invoke(new PullProgress("writing manifest"));
        var entry = _store.SavePulledManifest(fileName, manifestJson);
        onProgress?.Invoke(new PullProgress("success"));
        return entry;
    }

    private async Task DownloadBlobVerifiedAsync(
        HttpClient http,
        string url,
        string destPath,
        string expectedDigest,
        long expectedSize,
        Action<PullProgress> onProgress,
        CancellationToken ct)
    {
        var tmpPath = destPath + ".part";
        using var req = new HttpRequestMessage(HttpMethod.Get, url);
        using var resp = await SendWithBearerAuthAsync(http, req, ct);
        resp.EnsureSuccessStatusCode();

        var total = resp.Content.Headers.ContentLength ?? expectedSize;
        var status = $"pulling {ShortDigest(expectedDigest)}";
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);

        await using (var src = await resp.Content.ReadAsStreamAsync(ct))
        await using (var dst = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 256 * 1024, useAsync: true))
        {
            var buf = new byte[256 * 1024];
            long completed = 0;
            var lastReport = Environment.TickCount64;
            int read;
            while ((read = await src.ReadAsync(buf, ct)) > 0)
            {
                await dst.WriteAsync(buf.AsMemory(0, read), ct);
                sha.AppendData(buf, 0, read);
                completed += read;
                var now = Environment.TickCount64;
                if (now - lastReport >= 150 || (total > 0 && completed >= total))
                {
                    lastReport = now;
                    onProgress?.Invoke(new PullProgress(status, expectedDigest, total > 0 ? total : null, completed));
                }
            }
        }

        var actualDigest = "sha256:" + Convert.ToHexString(sha.GetHashAndReset()).ToLowerInvariant();
        if (expectedDigest.StartsWith("sha256:", StringComparison.OrdinalIgnoreCase) &&
            !string.Equals(actualDigest, expectedDigest, StringComparison.OrdinalIgnoreCase))
        {
            try { File.Delete(tmpPath); } catch { }
            throw new InvalidDataException($"SHA-256 digest mismatch for blob: expected {expectedDigest}, got {actualDigest}.");
        }

        File.Move(tmpPath, destPath, overwrite: true);
    }

    private async Task<(string Digest, long Size)> DownloadUnknownDigestBlobAsync(
        HttpClient http,
        string url,
        long expectedSize,
        Action<PullProgress> onProgress,
        CancellationToken ct)
    {
        var tmpPath = Path.Combine(_store.BlobsDir, $"download-{Guid.NewGuid():N}.part");
        using var resp = await http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, ct);
        resp.EnsureSuccessStatusCode();

        var total = resp.Content.Headers.ContentLength ?? expectedSize;
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        long completed = 0;

        await using (var src = await resp.Content.ReadAsStreamAsync(ct))
        await using (var dst = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 256 * 1024, useAsync: true))
        {
            var buf = new byte[256 * 1024];
            var lastReport = Environment.TickCount64;
            int read;
            while ((read = await src.ReadAsync(buf, ct)) > 0)
            {
                await dst.WriteAsync(buf.AsMemory(0, read), ct);
                sha.AppendData(buf, 0, read);
                completed += read;
                var now = Environment.TickCount64;
                if (now - lastReport >= 150 || (total > 0 && completed >= total))
                {
                    lastReport = now;
                    onProgress?.Invoke(new PullProgress("pulling model", null, total > 0 ? total : null, completed));
                }
            }
        }

        var digest = "sha256:" + Convert.ToHexString(sha.GetHashAndReset()).ToLowerInvariant();
        var destPath = _store.GetBlobPath(_store.PrimaryRoot, digest);
        if (File.Exists(destPath))
            File.Delete(tmpPath);
        else
            File.Move(tmpPath, destPath, overwrite: true);
        return (digest, completed);
    }

    private static async Task<HttpResponseMessage> SendWithBearerAuthAsync(HttpClient http, HttpRequestMessage req, CancellationToken ct)
    {
        var resp = await http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct);
        if (resp.StatusCode != HttpStatusCode.Unauthorized)
            return resp;

        var challenge = resp.Headers.WwwAuthenticate.FirstOrDefault(h => string.Equals(h.Scheme, "Bearer", StringComparison.OrdinalIgnoreCase));
        if (challenge == null || string.IsNullOrWhiteSpace(challenge.Parameter))
            return resp;

        var token = await FetchBearerTokenAsync(http, challenge.Parameter, ct);
        if (string.IsNullOrEmpty(token))
            return resp;

        resp.Dispose();
        using var retry = new HttpRequestMessage(req.Method, req.RequestUri);
        foreach (var h in req.Headers)
            retry.Headers.TryAddWithoutValidation(h.Key, h.Value);
        retry.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        return await http.SendAsync(retry, HttpCompletionOption.ResponseHeadersRead, ct);
    }

    private static async Task<string> FetchBearerTokenAsync(HttpClient http, string paramStr, CancellationToken ct)
    {
        string realm = null, service = null, scope = null;
        foreach (var part in paramStr.Split(',', StringSplitOptions.RemoveEmptyEntries))
        {
            var eq = part.IndexOf('=');
            if (eq <= 0) continue;
            var k = part[..eq].Trim();
            var v = part[(eq + 1)..].Trim().Trim('"');
            if (k.Equals("realm", StringComparison.OrdinalIgnoreCase)) realm = v;
            else if (k.Equals("service", StringComparison.OrdinalIgnoreCase)) service = v;
            else if (k.Equals("scope", StringComparison.OrdinalIgnoreCase)) scope = v;
        }
        if (string.IsNullOrEmpty(realm)) return null;

        var sb = new StringBuilder(realm);
        var sep = realm.Contains('?') ? '&' : '?';
        if (!string.IsNullOrEmpty(service)) { sb.Append(sep).Append("service=").Append(Uri.EscapeDataString(service)); sep = '&'; }
        if (!string.IsNullOrEmpty(scope)) { sb.Append(sep).Append("scope=").Append(Uri.EscapeDataString(scope)); }

        using var tokResp = await http.GetAsync(sb.ToString(), ct);
        if (!tokResp.IsSuccessStatusCode) return null;
        using var doc = JsonDocument.Parse(await tokResp.Content.ReadAsStringAsync(ct));
        if (doc.RootElement.TryGetProperty("token", out var t)) return t.GetString();
        if (doc.RootElement.TryGetProperty("access_token", out var at)) return at.GetString();
        return null;
    }

    private static string ShortDigest(string digest)
    {
        var raw = digest.Replace("sha256:", "", StringComparison.OrdinalIgnoreCase);
        return raw.Length > 12 ? raw[..12] : raw;
    }
}
