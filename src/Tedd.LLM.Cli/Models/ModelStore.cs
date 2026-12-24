// Purpose: local GGUF & Ollama-compatible model registry managing manifests, blobs, Modelfile definitions, and read-only Ollama store discovery.
// Responsibilities: resolve model names or direct .gguf paths, add verified blobs, list/create/copy/delete/inspect models, and format Ollama-compatible model metadata.
// Design intent: a file gets its name only when it is complete, so that requests can read the store without a lock while other requests or programs change it. The changes of the manifests exclude each
// other, because a deletion must know all models that need a blob.
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Tedd.LLM.Gguf;
using Tedd.LLM.Cli.Templates;

namespace Tedd.LLM.Cli.Models;

public sealed class LocalModelEntry
{
    public string Name { get; init; }
    public string ModelPath { get; init; }
    /// <summary>The draft model for speculative decoding that belongs to the model. Null if there is none.</summary>
    public string DraftModelPath { get; init; }
    public string Digest { get; init; }
    public long Size { get; init; }
    public DateTimeOffset ModifiedAt { get; init; }
    public string SystemPrompt { get; init; }
    public string Template { get; init; }
    public string License { get; init; }
    public Dictionary<string, List<string>> Parameters { get; init; } = new(StringComparer.OrdinalIgnoreCase);
    public List<ChatMessage> Messages { get; init; } = [];
    public string ParentModel { get; init; } = string.Empty;
    public string Family { get; init; } = "llama";
    public string ParameterSize { get; init; } = string.Empty;
    public string QuantizationLevel { get; init; } = string.Empty;
    public string ModelfileText { get; init; } = string.Empty;
    public bool IsExternalFile { get; init; }
    public bool IsFromOllamaStore { get; init; }
}

public sealed class ModelStore
{
    private const string MediaTypeModel = "application/vnd.ollama.image.model";
    private const string MediaTypeDraft = "application/vnd.ollama.image.draft";
    private const string MediaTypeTemplate = "application/vnd.ollama.image.template";
    private const string MediaTypeSystem = "application/vnd.ollama.image.system";
    private const string MediaTypeParams = "application/vnd.ollama.image.params";
    private const string MediaTypeLicense = "application/vnd.ollama.image.license";
    private const string MediaTypeMessages = "application/vnd.ollama.image.messages";

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    public string PrimaryRoot { get; }
    public string OllamaReadOnlyRoot { get; }

    private static readonly object _gate = new(); // For the changes of the manifests. Static, because two instances can use the same directory.

    private readonly HashSet<string> _replaced = []; // Blobs of replaced manifests that this store could not delete until now. The owner of _gate uses it.

    /// <summary>Time in which a change tries again while another request or program has the file open.</summary>
    internal TimeSpan InUseTimeout { get; init; } = TimeSpan.FromSeconds(2);

    public ModelStore(string explicitRoot = null, bool discoverOllamaStore = true)
    {
        var envModels = Environment.GetEnvironmentVariable("OLLAMA_MODELS");
        var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

        if (!string.IsNullOrWhiteSpace(explicitRoot))
        {
            PrimaryRoot = Path.GetFullPath(explicitRoot);
            OllamaReadOnlyRoot = null;
        }
        else if (!string.IsNullOrWhiteSpace(envModels))
        {
            PrimaryRoot = Path.GetFullPath(envModels);
            OllamaReadOnlyRoot = null;
        }
        else
        {
            PrimaryRoot = Path.Combine(home, ".tedd-llm", "models");
            var ollamaDefault = Path.Combine(home, ".ollama", "models");
            OllamaReadOnlyRoot = discoverOllamaStore && Directory.Exists(ollamaDefault) && !string.Equals(Path.GetFullPath(ollamaDefault), Path.GetFullPath(PrimaryRoot), StringComparison.OrdinalIgnoreCase)
                ? ollamaDefault
                : null;
        }
    }

    public string ManifestsDir => Path.Combine(PrimaryRoot, "manifests");
    public string BlobsDir => Path.Combine(PrimaryRoot, "blobs");

    public void EnsureDirectories()
    {
        Directory.CreateDirectory(ManifestsDir);
        Directory.CreateDirectory(BlobsDir);
    }

    /// <summary>Normalize a model reference into (registry, namespace, model, tag, displayName).</summary>
    public static (string Registry, string Namespace, string Model, string Tag, string DisplayName) ParseModelName(string raw)
    {
        var name = (raw ?? string.Empty).Trim();
        if (string.IsNullOrEmpty(name))
            throw new ArgumentException("Model name cannot be empty.", nameof(raw));

        // Strip leading scheme if someone passed https://hf.co/...
        if (name.StartsWith("https://", StringComparison.OrdinalIgnoreCase)) name = name[8..];
        else if (name.StartsWith("http://", StringComparison.OrdinalIgnoreCase)) name = name[7..];

        string tag = "latest";
        var lastSlash = name.LastIndexOf('/');
        var colon = name.LastIndexOf(':');
        if (colon > lastSlash)
        {
            tag = name[(colon + 1)..];
            name = name[..colon];
        }

        var parts = name.Split('/', StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0 || tag.Length == 0)
            throw new ArgumentException($"Invalid model name '{raw}'.", nameof(raw));
        string registry, ns, model;
        if (parts.Length == 1)
        {
            registry = "registry.ollama.ai";
            ns = "library";
            model = parts[0].ToLowerInvariant();
        }
        else if (parts.Length == 2)
        {
            if (parts[0].Contains('.') || parts[0].Contains(':') || parts[0].Equals("localhost", StringComparison.OrdinalIgnoreCase))
            {
                registry = parts[0].ToLowerInvariant();
                ns = "library";
                model = parts[1];
            }
            else
            {
                registry = "registry.ollama.ai";
                ns = parts[0].ToLowerInvariant();
                model = parts[1].ToLowerInvariant();
            }
        }
        else
        {
            registry = parts[0].ToLowerInvariant();
            ns = parts[1];
            model = string.Join("_", parts[2..]);
        }

        if (registry is "huggingface.co" or "www.huggingface.co")
            registry = "hf.co";

        var display = registry == "registry.ollama.ai"
            ? (ns == "library" ? $"{model}:{tag}" : $"{ns}/{model}:{tag}")
            : $"{registry}/{ns}/{model}:{tag}";

        return (registry, ns, model, tag, display);
    }

    public string GetManifestPath(string root, string registry, string ns, string model, string tag)
        => Path.Combine(root, "manifests", SanitizePathSegment(registry), SanitizePathSegment(ns), SanitizePathSegment(model), SanitizePathSegment(tag));

    public string GetBlobPath(string root, string digest)
        => Path.Combine(root, "blobs", digest.Replace(':', '-'));

    /// <summary>
    /// Check a digest from a client or from a registry, and return it in the form "sha256:" with lowercase digits. The digest is the name of a file, thus another text could name a file outside of the
    /// store.
    /// </summary>
    public static string ParseDigest(string digest)
    {
        if (digest is { Length: 71 } && (digest.StartsWith("sha256:", StringComparison.Ordinal) || digest.StartsWith("sha256-", StringComparison.Ordinal)) && digest[7..].All(char.IsAsciiHexDigit))
            return "sha256:" + digest[7..].ToLowerInvariant();
        throw new ArgumentException($"invalid digest '{digest}', it must be sha256: and 64 hexadecimal digits");
    }

    /// <summary>
    /// Add a blob from a source that gives its bytes in parts. The file gets the name of the blob only when it is complete, so that nobody finds a part of a blob. If the source fails or the caller
    /// cancels, no file stays.
    /// </summary>
    /// <param name="read">Writes the next bytes to the buffer and returns their number, which is 0 at the end.</param>
    /// <param name="expectedDigest">The digest that the bytes must have, or null if the source does not tell it.</param>
    /// <param name="onProgress">Gets the number of bytes that are written.</param>
    public async Task<(string Digest, long Size)> AddBlobAsync(Func<Memory<byte>, CancellationToken, ValueTask<int>> read, string expectedDigest, Action<long> onProgress, CancellationToken ct)
    {
        var part = Path.Combine(BlobsDir, $"{Guid.NewGuid():N}.part");
        try
        {
            using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            long size = 0;
            await using (var file = new FileStream(part, FileMode.CreateNew, FileAccess.Write, FileShare.None, 256 * 1024, useAsync: true))
            {
                var buffer = new byte[256 * 1024];
                int count;
                while ((count = await read(buffer, ct)) > 0)
                {
                    await file.WriteAsync(buffer.AsMemory(0, count), ct);
                    sha.AppendData(buffer, 0, count);
                    size += count;
                    onProgress?.Invoke(size);
                }
            }
            var digest = "sha256:" + Convert.ToHexString(sha.GetHashAndReset()).ToLowerInvariant();
            if (expectedDigest != null && !string.Equals(digest, expectedDigest, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"SHA-256 digest mismatch for blob: expected {expectedDigest}, got {digest}.");
            var path = GetBlobPath(PrimaryRoot, digest);
            try { File.Move(part, path); }
            catch (IOException) when (File.Exists(path)) { } // The store already has this blob, and a loaded model can use it.
            return (digest, size);
        }
        finally
        {
            try { File.Delete(part); } catch { } // No effect if the blob is complete. If it fails, DeleteOldParts deletes the file later.
        }
    }

    /// <summary>
    /// Delete the parts of blobs and manifests that stayed because their process ended. A file that is less than one day old can belong to another process that still writes it.
    /// </summary>
    public void DeleteOldParts()
    {
        foreach (var dir in new[] { BlobsDir, ManifestsDir })
        {
            if (!Directory.Exists(dir)) continue;
            foreach (var part in Directory.EnumerateFiles(dir, "*.part", new EnumerationOptions { IgnoreInaccessible = true }))
            {
                if (File.GetLastWriteTimeUtc(part) >= DateTime.UtcNow.AddDays(-1)) continue;
                try { File.Delete(part); } catch { } // The next start tries again.
            }
        }
    }

    /// <summary>
    /// Read a small file of the store. The result is null if the file is not there, for example because another request has deleted it. Windows needs the sharing mode: without it, the read fails
    /// while another request replaces the file, and a deletion fails during the read.
    /// </summary>
    private string ReadText(string path) => ReadText(path, out _);

    // The time comes from the open file. A query with the path fails while another request deletes the file.
    private string ReadText(string path, out DateTime modified)
    {
        modified = default;
        for (var time = Stopwatch.StartNew(); ;)
        {
            try
            {
                using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                modified = File.GetLastWriteTimeUtc(file.SafeFileHandle);
                using var reader = new StreamReader(file, Encoding.UTF8);
                return reader.ReadToEnd();
            }
            catch (Exception ex) when (ex is FileNotFoundException or DirectoryNotFoundException) { return null; }
            // The answer of Windows while the deletion runs. After it, the file is not there, or it is a new one. File.Exists would still find the old one.
            catch (UnauthorizedAccessException) when (OperatingSystem.IsWindows() && time.Elapsed < InUseTimeout) { Thread.Sleep(1); }
        }
    }

    /// <summary>
    /// Write a manifest. Readers find the old or the new text, but never a part of it, also if this process ends during the write. If it replaces the manifest of another version, the blobs of this
    /// version are deleted.
    /// </summary>
    /// <param name="write">Writes the manifest to a new file.</param>
    private void WriteManifest(string path, Action<string> write)
    {
        string old = null;
        var part = Path.Combine(ManifestsDir, $"{Guid.NewGuid():N}.part"); // Not in the directory of a model, because each file there is a tag.
        try
        {
            write(part);
            RetryWhileInUse(() =>
            {
                old = ReadText(path);
                Directory.CreateDirectory(Path.GetDirectoryName(path)!); // Each time, because the deletion of another model can remove the empty directory.
                File.Move(part, path, overwrite: true);
            });
        }
        finally
        {
            try { File.Delete(part); } catch { } // No effect if the manifest is complete. If it fails, DeleteOldParts deletes the file later.
        }
        if (old == null) return;
        try { _replaced.UnionWith(FindBlobs(old)); }
        catch (JsonException) { } // The manifest was damaged, thus its blobs are not known.
        DeleteReplacedBlobs();
    }

    /// <summary>
    /// Delete the blobs of replaced models that no other model needs. This does not wait and does not fail, because the new version is complete. Windows cannot delete the file of a loaded model, thus
    /// the owner of the loaded models calls this again after the release of each model.
    /// </summary>
    public void DeleteReplacedBlobs()
    {
        lock (_gate)
        {
            try
            {
                if (_replaced.Count == 0) return;
                _replaced.ExceptWith(FindNeededBlobs()); // The deletion of the models that need them deletes them.
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return; } // A manifest is not readable now.
            _replaced.RemoveWhere(blob =>
            {
                try
                {
                    File.Delete(blob);
                    return true;
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return false; }
            });
        }
    }

    /// <summary>Do a change of a file, and try again for a short time if it fails. In Windows, a file cannot be replaced while it is open, and other programs can also prevent its deletion.</summary>
    private void RetryWhileInUse(Action change)
    {
        var time = Stopwatch.StartNew();
        while (true)
        {
            try
            {
                change();
                return;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException && time.Elapsed < InUseTimeout) { Thread.Sleep(5); }
        }
    }

    /// <summary>Resolve a user-supplied model argument (direct .gguf file path OR registered model name).</summary>
    public LocalModelEntry Resolve(string nameOrPath)
    {
        if (string.IsNullOrWhiteSpace(nameOrPath))
            return null;

        // 1. Direct .gguf file path on disk?
        if (File.Exists(nameOrPath))
            return CreateEntryFromDirectFile(Path.GetFullPath(nameOrPath));

        // 2. Look up in primary store first, then read-only Ollama store.
        var (reg, ns, model, tag, display) = ParseModelName(nameOrPath);
        var primaryManifest = GetManifestPath(PrimaryRoot, reg, ns, model, tag);
        if (File.Exists(primaryManifest))
            return LoadManifestEntry(PrimaryRoot, primaryManifest, display, isOllamaStore: false);

        if (OllamaReadOnlyRoot != null)
        {
            var ollamaManifest = GetManifestPath(OllamaReadOnlyRoot, reg, ns, model, tag);
            if (File.Exists(ollamaManifest))
                return LoadManifestEntry(OllamaReadOnlyRoot, ollamaManifest, display, isOllamaStore: true);
        }

        // 3. Fallback case-insensitive match across listed models (handles exact or missing :latest).
        foreach (var entry in ListModels())
        {
            if (string.Equals(entry.Name, display, StringComparison.OrdinalIgnoreCase) ||
                string.Equals(entry.Name, nameOrPath, StringComparison.OrdinalIgnoreCase))
                return entry;
        }

        return null;
    }

    public List<LocalModelEntry> ListModels()
    {
        var results = new Dictionary<string, LocalModelEntry>(StringComparer.OrdinalIgnoreCase);

        void ScanRoot(string root, bool isOllamaStore)
        {
            if (string.IsNullOrEmpty(root)) return;
            var manifestsRoot = Path.Combine(root, "manifests");
            if (!Directory.Exists(manifestsRoot)) return;

            // Another request can delete a model at this time. Then its directory is not accessible.
            foreach (var file in Directory.EnumerateFiles(manifestsRoot, "*", new EnumerationOptions { RecurseSubdirectories = true, IgnoreInaccessible = true, AttributesToSkip = 0 }))
            {
                try
                {
                    var rel = Path.GetRelativePath(manifestsRoot, file);
                    var parts = rel.Split(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
                    if (parts.Length < 4) continue;
                    var reg = parts[0];
                    var ns = parts[1];
                    var model = parts[2];
                    var tag = parts[3];
                    var display = reg == "registry.ollama.ai"
                        ? (ns == "library" ? $"{model}:{tag}" : $"{ns}/{model}:{tag}")
                        : $"{reg}/{ns}/{model}:{tag}";

                    if (results.ContainsKey(display)) continue;
                    var entry = LoadManifestEntry(root, file, display, isOllamaStore);
                    if (entry != null)
                        results[display] = entry;
                }
                catch
                {
                    // Skip corrupt or partial manifests gracefully.
                }
            }
        }

        ScanRoot(PrimaryRoot, isOllamaStore: false);
        if (OllamaReadOnlyRoot != null)
            ScanRoot(OllamaReadOnlyRoot, isOllamaStore: true);

        return results.Values.OrderByDescending(m => m.ModifiedAt).ToList();
    }

    /// <summary>The text for FROM that finds the model again. The name of a model file has no directory, thus it is not sufficient for a file outside of the working directory.</summary>
    public string GetReference(LocalModelEntry entry) => Resolve(entry.Name)?.ModelPath == entry.ModelPath ? entry.Name : entry.ModelPath;

    /// <summary>Create or overwrite a local model manifest from a parsed Modelfile (supporting FROM local.gguf or FROM existing-model).</summary>
    public LocalModelEntry CreateFromModelfile(string modelName, ParsedModelfile mf, string baseDirectory = null)
    {
        lock (_gate) return Create(modelName, mf, baseDirectory);
    }

    private LocalModelEntry Create(string modelName, ParsedModelfile mf, string baseDirectory)
    {
        if (string.IsNullOrWhiteSpace(mf.From))
            throw new InvalidOperationException("Modelfile is missing required FROM directive.");

        EnsureDirectories();
        var (reg, ns, model, tag, display) = ParseModelName(modelName);

        string ggufPath = null;
        LocalModelEntry parent = null;
        bool isExternal = false;

        string FindFile(string path) => !string.IsNullOrWhiteSpace(baseDirectory) && File.Exists(Path.Combine(baseDirectory, path)) ? Path.Combine(baseDirectory, path) : path;

        var candidatePath = FindFile(mf.From);
        if (File.Exists(candidatePath))
        {
            ggufPath = Path.GetFullPath(candidatePath);
            isExternal = true;
        }
        else
        {
            parent = Resolve(mf.From)
                ?? throw new FileNotFoundException($"Base model or GGUF file '{mf.From}' not found.");
            ggufPath = parent.ModelPath;
            isExternal = parent.IsExternalFile;
        }

        var fi = new FileInfo(ggufPath);
        if (!fi.Exists)
            throw new FileNotFoundException($"GGUF model file not found: '{ggufPath}'.", ggufPath);

        var draftPath = File.Exists(parent?.DraftModelPath) ? parent.DraftModelPath : null;
        if (!string.IsNullOrWhiteSpace(mf.Draft))
        {
            draftPath = Path.GetFullPath(FindFile(mf.Draft));
            if (!File.Exists(draftPath))
                throw new FileNotFoundException($"Draft model file not found: '{mf.Draft}'.", draftPath);
        }

        // Quick validate that the file is a real GGUF before registering.
        var (family, paramSize, quantLevel) = ProbeGgufDetails(ggufPath);

        // Merge inherited parent metadata with Modelfile overrides.
        var system = mf.System ?? parent?.SystemPrompt;
        var template = string.IsNullOrEmpty(mf.Renderer) ? mf.Template ?? parent?.Template : null;
        var license = mf.License ?? parent?.License;

        var mergedParams = new Dictionary<string, List<string>>(StringComparer.OrdinalIgnoreCase);
        if (parent != null)
        {
            foreach (var (k, v) in parent.Parameters)
                mergedParams[k] = [.. v];
        }
        foreach (var (k, v) in mf.Parameters)
            mergedParams[k] = [.. v];

        var messages = mf.Messages.Count > 0 || parent == null ? mf.Messages : parent.Messages; // As in Ollama, new messages replace those of the parent.

        // Compute fast stable digest for external files (avoids reading multi-GB files on create),
        // or reuse existing blob digest for blob-backed models.
        var digest = ComputeFastFileDigest(ggufPath, fi.Length, fi.LastWriteTimeUtc);

        var manifest = new StoredManifest
        {
            SchemaVersion = 2,
            MediaType = "application/vnd.docker.distribution.manifest.v2+json",
            ExternalModelPath = isExternal ? ggufPath : null,
            ModelSize = fi.Length,
            ModelDigest = digest,
            ParentModel = parent?.Name ?? string.Empty,
            Family = family,
            ParameterSize = paramSize,
            QuantizationLevel = quantLevel,
            SystemPrompt = system,
            Template = template,
            License = license,
            Parameters = mergedParams.Count > 0 ? mergedParams : null,
            Messages = messages.Count > 0 ? messages : null,
            Modelfile = mf.RawText,
            Layers =
            [
                new StoredLayer
                {
                    MediaType = MediaTypeModel,
                    Digest = (isExternal ? null : FindDigest(Path.GetFileName(ggufPath))) ?? digest,
                    Size = fi.Length
                }
            ]
        };

        // If parent was blob-backed (e.g. from Ollama store), copy external path reference so it remains resolvable.
        if (!isExternal && parent != null && parent.IsFromOllamaStore)
            manifest.ExternalModelPath = ggufPath;

        // A blob of this store is a layer. Then it is found again after a move of the store.
        if (draftPath != null && FindDigest(Path.GetFileName(draftPath)) is { } draftDigest && draftPath == GetBlobPath(PrimaryRoot, draftDigest))
            manifest.Layers.Add(new StoredLayer { MediaType = MediaTypeDraft, Digest = draftDigest, Size = new FileInfo(draftPath).Length });
        else
            manifest.ExternalDraftPath = draftPath;

        var manifestPath = GetManifestPath(PrimaryRoot, reg, ns, model, tag);
        // Ollama does not know the fields of this manifest. The byte order mark makes it refuse the manifest, and it deletes no blobs of a directory with such a manifest.
        WriteManifest(manifestPath, part => File.WriteAllText(part, JsonSerializer.Serialize(manifest, JsonOpts), Encoding.UTF8));

        return LoadManifestEntry(PrimaryRoot, manifestPath, display, isOllamaStore: false);
    }

    /// <summary>Register a pulled OCI manifest + blob digests in the primary store.</summary>
    public LocalModelEntry SavePulledManifest(string modelName, string manifestJson)
    {
        EnsureDirectories();
        var (reg, ns, model, tag, display) = ParseModelName(modelName);
        var manifestPath = GetManifestPath(PrimaryRoot, reg, ns, model, tag);
        lock (_gate)
        {
            if (FindBlobs(manifestJson).FirstOrDefault(b => !File.Exists(b)) is { } missing)
                throw new IOException($"The deletion of another model has removed the file '{Path.GetFileName(missing)}' during the pull of '{display}'. Pull it again.");
            WriteManifest(manifestPath, part => File.WriteAllText(part, manifestJson)); // Without a byte order mark. Ollama refuses it.
            return LoadManifestEntry(PrimaryRoot, manifestPath, display, isOllamaStore: false);
        }
    }

    public bool CopyModel(string sourceName, string destinationName)
    {
        lock (_gate) return Copy(sourceName, destinationName);
    }

    private bool Copy(string sourceName, string destinationName)
    {
        var src = Resolve(sourceName);
        if (src == null) return false;

        var mf = new ParsedModelfile
        {
            From = src.IsExternalFile ? src.ModelPath : src.Name,
            System = src.SystemPrompt,
            Template = src.Template,
            License = src.License,
            RawText = string.IsNullOrWhiteSpace(src.ModelfileText) ? $"FROM {src.Name}\n" : src.ModelfileText
        };
        foreach (var (k, vals) in src.Parameters)
            foreach (var v in vals) mf.AddParameter(k, v);
        mf.Messages.AddRange(src.Messages);

        // Direct manifest copy if source lives in our primary store and has OCI blobs.
        var (sReg, sNs, sModel, sTag, _) = ParseModelName(sourceName);
        var (dReg, dNs, dModel, dTag, _) = ParseModelName(destinationName);
        var srcManifest = GetManifestPath(PrimaryRoot, sReg, sNs, sModel, sTag);
        if (File.Exists(srcManifest))
        {
            WriteManifest(GetManifestPath(PrimaryRoot, dReg, dNs, dModel, dTag), part => File.Copy(srcManifest, part));
            return true;
        }

        CreateFromModelfile(destinationName, mf);
        return true;
    }

    private string GetManifestPath(string modelName)
    {
        var (reg, ns, model, tag, _) = ParseModelName(modelName);
        return GetManifestPath(PrimaryRoot, reg, ns, model, tag);
    }

    /// <summary>True for a model that <see cref="DeleteModel"/> can delete: not a model file, and not a model of the read-only Ollama store.</summary>
    public bool Contains(string modelName) => File.Exists(GetManifestPath(modelName));

    /// <summary>
    /// Delete a model, and the blobs that no other model needs. The deletion fails if the manifest of another model is not readable, because this is not known then, or if a file is in use for a longer
    /// time. The caller can repeat it later, because the manifest of the model is deleted last.
    /// </summary>
    public bool DeleteModel(string modelName)
    {
        lock (_gate)
        {
            var manifestPath = GetManifestPath(modelName);
            if (ReadText(manifestPath) is not { } manifest) return false;

            HashSet<string> blobs = [], needed = [];
            try { blobs = FindBlobs(manifest); }
            catch (JsonException) { } // Its blobs are not known. But the deletion must remove a damaged manifest, because it prevents all other deletions.
            if (blobs.Count > 0) RetryWhileInUse(() => needed = FindNeededBlobs(except: manifestPath));

            // The largest file first: only the file with the weights can be in use for a longer time, and if it stays, the model is still complete.
            foreach (var blob in blobs.Where(b => !needed.Contains(b) && File.Exists(b)).OrderByDescending(b => new FileInfo(b).Length))
            {
                try { RetryWhileInUse(() => File.Delete(blob)); }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    throw new IOException($"The deletion of '{modelName}' is not complete, because a file cannot be deleted. {ex.Message} Delete the model again later.", ex);
                }
            }
            RetryWhileInUse(() => File.Delete(manifestPath));
            CleanupEmptyParents(Path.GetDirectoryName(manifestPath), ManifestsDir);
            return true;
        }
    }

    /// <summary>
    /// The blobs that the models of this directory need. Ollama can use the same directory: it writes its manifests to "manifests-v2" since version 0.40, and this store does not read these models.
    /// </summary>
    /// <param name="except">The manifest of a model that the caller deletes.</param>
    private HashSet<string> FindNeededBlobs(string except = null)
    {
        var needed = new HashSet<string>();
        foreach (var root in new[] { ManifestsDir, Path.Combine(PrimaryRoot, "manifests-v2") })
        {
            if (!Directory.Exists(root)) continue;
            foreach (var file in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories))
            {
                var depth = Path.GetRelativePath(root, file).Split(Path.DirectorySeparatorChar).Length;
                if (depth == 1 || string.Equals(file, except, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal)) continue;
                try
                {
                    if (ReadText(file) is { } manifest) needed.UnionWith(FindBlobs(manifest));
                }
                catch (JsonException) when (depth != 4 || Path.GetFileName(file).StartsWith('.')) { } // Not a manifest, but for example a .DS_Store of macOS.
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
                {
                    throw new IOException($"Nothing is deleted, because the manifest '{file}' is not readable, and its model can need the same files. {ex.Message}", ex);
                }
            }
        }
        return needed;
    }

    /// <summary>The paths of the blobs that the model of a manifest needs.</summary>
    private HashSet<string> FindBlobs(string manifest)
    {
        var blobs = new HashSet<string>();
        AddText(manifest);
        return blobs;

        void AddText(string text)
        {
            using var doc = JsonDocument.Parse(text);
            if (doc.RootElement.ValueKind != JsonValueKind.Object) throw new JsonException("The manifest is not a JSON object.");
            AddManifest(doc.RootElement);
        }

        void AddManifest(JsonElement manifest)
        {
            // The name of an uploaded file is its digest. All other external files do not belong to the store.
            if (manifest.TryGetProperty("externalModelPath", out var external) && external.ValueKind == JsonValueKind.String) AddBlob(Path.GetFileName(external.GetString()));
            if (manifest.TryGetProperty("config", out var config)) AddLayer(config);
            foreach (var layer in GetObjects("layers")) AddLayer(layer);

            // Ollama can have more than one manifest for a model. Its list contains them or names their blobs.
            foreach (var child in GetObjects("manifests"))
            {
                AddManifest(child);
                if (AddLayer(child) is { } blob && ReadText(blob) is { } text) AddText(text);
            }

            IEnumerable<JsonElement> GetObjects(string name) =>
                manifest.TryGetProperty(name, out var list) && list.ValueKind == JsonValueKind.Array ? list.EnumerateArray().Where(e => e.ValueKind == JsonValueKind.Object) : [];
        }

        string AddLayer(JsonElement layer) =>
            layer.ValueKind == JsonValueKind.Object && layer.TryGetProperty("digest", out var digest) && digest.ValueKind == JsonValueKind.String ? AddBlob(digest.GetString()) : null;

        // The result is null for a text that is not a digest, and for a blob that the caller has found before.
        string AddBlob(string name) => FindDigest(name) is { } digest && GetBlobPath(PrimaryRoot, digest) is { } path && blobs.Add(path) ? path : null;
    }

    /// <summary>The digest in the name of a blob or in a manifest, where earlier versions wrote it without "sha256:". Null if the text has none.</summary>
    private static string FindDigest(string name) =>
        name.Length >= 64 && name[^64..].All(char.IsAsciiHexDigit) ? "sha256:" + name[^64..].ToLowerInvariant() : null;

    private static readonly ConcurrentDictionary<string, (long Length, DateTime Written, (string, string, string) Values)> _details = new(); // Each request resolves its model.

    public static (string Family, string ParameterSize, string QuantizationLevel) ProbeGgufDetails(string ggufPath)
    {
        try
        {
            var file = new FileInfo(ggufPath);
            var (length, written) = (file.Length, file.LastWriteTimeUtc);
            if (_details.TryGetValue(ggufPath, out var known) && known.Length == length && known.Written == written) return known.Values;

            using var gguf = GgufFile.Open(ggufPath);
            var family = gguf.GetString("general.architecture") ?? "llama";
            var quant = gguf.GetString("general.file_type") ?? InferQuantizationFromTensors(gguf);
            var paramSize = gguf.GetString("general.size_label") ?? EstimateParamSize(gguf);
            _details[ggufPath] = (length, written, (family, paramSize, quant));
            return (family, paramSize, quant);
        }
        catch
        {
            return ("unknown", "", "");
        }
    }

    public static Dictionary<string, object> ReadModelInfo(string ggufPath)
    {
        var info = new Dictionary<string, object>(StringComparer.Ordinal);
        try
        {
            using var gguf = GgufFile.Open(ggufPath);
            foreach (var k in gguf.Metadata.Keys)
            {
                // Skip huge tokenizer vocabulary/merge arrays in /api/show model_info (matches Ollama behavior).
                if (k is "tokenizer.ggml.tokens" or "tokenizer.ggml.merges" or "tokenizer.ggml.scores" or "tokenizer.ggml.token_type")
                    continue;
                var v = gguf.Metadata[k];
                if (v is Array arr && arr.Length > 64)
                    continue;
                info[k] = v;
            }
        }
        catch { }
        return info;
    }

    private LocalModelEntry LoadManifestEntry(string root, string manifestPath, string displayName, bool isOllamaStore)
    {
        var json = ReadText(manifestPath, out var modified);
        if (json == null) return null;
        using var doc = JsonDocument.Parse(json);
        var el = doc.RootElement;

        string modelPath = null;
        string digest = null;
        long size = 0;
        bool isExternal = false;
        string draftPath = el.TryGetProperty("externalDraftPath", out var dp) && dp.ValueKind == JsonValueKind.String ? dp.GetString() : null;
        string system = el.TryGetProperty("systemPrompt", out var sp) && sp.ValueKind == JsonValueKind.String ? sp.GetString() : null;
        string template = el.TryGetProperty("template", out var tp) && tp.ValueKind == JsonValueKind.String ? tp.GetString() : null;
        string license = el.TryGetProperty("license", out var lp) && lp.ValueKind == JsonValueKind.String ? lp.GetString() : null;
        string parentModel = el.TryGetProperty("parentModel", out var pm) && pm.ValueKind == JsonValueKind.String ? pm.GetString() : string.Empty;
        string family = el.TryGetProperty("family", out var fm) && fm.ValueKind == JsonValueKind.String ? fm.GetString() : null;
        string paramSize = el.TryGetProperty("parameterSize", out var ps) && ps.ValueKind == JsonValueKind.String ? ps.GetString() : null;
        string quantLevel = el.TryGetProperty("quantizationLevel", out var ql) && ql.ValueKind == JsonValueKind.String ? ql.GetString() : null;
        string modelfile = el.TryGetProperty("modelfile", out var mfEl) && mfEl.ValueKind == JsonValueKind.String ? mfEl.GetString() : null;
        var parameters = new Dictionary<string, List<string>>(StringComparer.OrdinalIgnoreCase);
        var messages = new List<ChatMessage>();

        if (el.TryGetProperty("parameters", out var paramsEl) && paramsEl.ValueKind == JsonValueKind.Object)
        {
            foreach (var p in paramsEl.EnumerateObject())
            {
                var vals = new List<string>();
                if (p.Value.ValueKind == JsonValueKind.Array)
                    foreach (var item in p.Value.EnumerateArray()) vals.Add(item.ToString());
                else
                    vals.Add(p.Value.ToString());
                parameters[p.Name] = vals;
            }
        }

        if (el.TryGetProperty("messages", out var msgsEl) && msgsEl.ValueKind == JsonValueKind.Array)
        {
            foreach (var m in msgsEl.EnumerateArray())
            {
                var r = m.TryGetProperty("role", out var re) ? re.GetString() : "user";
                var c = m.TryGetProperty("content", out var ce) ? ce.GetString() : string.Empty;
                messages.Add(new ChatMessage(r, c));
            }
        }

        if (el.TryGetProperty("externalModelPath", out var extEl) && extEl.ValueKind == JsonValueKind.String)
        {
            modelPath = extEl.GetString();
            isExternal = true;
            if (el.TryGetProperty("modelDigest", out var md) && md.ValueKind == JsonValueKind.String)
                digest = md.GetString();
            if (el.TryGetProperty("modelSize", out var ms) && ms.TryGetInt64(out var sz))
                size = sz;
        }

        // Parse standard Ollama OCI layers (works for pulled models & ~/.ollama/models!).
        if (el.TryGetProperty("layers", out var layersEl) && layersEl.ValueKind == JsonValueKind.Array)
        {
            foreach (var layer in layersEl.EnumerateArray())
            {
                var mediaType = layer.TryGetProperty("mediaType", out var mt) ? mt.GetString() ?? "" : "";
                var layerDigest = layer.TryGetProperty("digest", out var dg) ? dg.GetString() ?? "" : "";
                layerDigest = FindDigest(layerDigest) ?? layerDigest;
                var layerSize = layer.TryGetProperty("size", out var szEl) && szEl.TryGetInt64(out var lsz) ? lsz : 0;

                if (mediaType == MediaTypeModel && string.IsNullOrEmpty(modelPath) && !string.IsNullOrEmpty(layerDigest))
                {
                    var blobPath = GetBlobPath(root, layerDigest);
                    if (File.Exists(blobPath))
                    {
                        modelPath = blobPath;
                        digest = layerDigest;
                        size = layerSize > 0 ? layerSize : new FileInfo(blobPath).Length;
                    }
                }
                else if (mediaType == MediaTypeDraft && !string.IsNullOrEmpty(layerDigest))
                    draftPath ??= GetBlobPath(root, layerDigest);
                else if (!string.IsNullOrEmpty(layerDigest))
                {
                    var blobPath = GetBlobPath(root, layerDigest);
                    if (!File.Exists(blobPath)) continue;

                    if (mediaType == MediaTypeTemplate && template == null)
                        template = ReadText(blobPath);
                    else if (mediaType == MediaTypeSystem && system == null)
                        system = ReadText(blobPath);
                    else if (mediaType == MediaTypeLicense && license == null)
                        license = ReadText(blobPath);
                    else if (mediaType == MediaTypeParams && parameters.Count == 0)
                        ParseOllamaParamsBlob(ReadText(blobPath), parameters);
                    else if (mediaType == MediaTypeMessages && messages.Count == 0)
                        ParseOllamaMessagesBlob(ReadText(blobPath), messages);
                }
            }
        }

        // With a renderer, the prompt gets the format that the GGUF file shows. An earlier version copied the placeholder of such a model to the models that were created from it.
        if (template != null && (HasRenderer(root, el)
            || template.Trim() == "{{ .Prompt }}" && modelfile != null && ModelfileParser.Parse(modelfile).Template == null && IsFromRendererModel(parentModel))) template = null;

        if (string.IsNullOrEmpty(modelPath) || !File.Exists(modelPath)) // Another request can have replaced the manifest after the read, and deleted the old file.
            return ReadText(manifestPath) is { } now && now != json ? LoadManifestEntry(root, manifestPath, displayName, isOllamaStore) : null;

        if (size <= 0)
            size = new FileInfo(modelPath).Length;

        if (string.IsNullOrEmpty(family) || string.IsNullOrEmpty(quantLevel))
        {
            var probed = ProbeGgufDetails(modelPath);
            family ??= probed.Family;
            paramSize ??= probed.ParameterSize;
            quantLevel ??= probed.QuantizationLevel;
        }

        var cleanDigest = (digest ?? ComputeFastFileDigest(modelPath, size, File.GetLastWriteTimeUtc(modelPath)))
            .Replace("sha256:", "", StringComparison.OrdinalIgnoreCase);

        return new LocalModelEntry
        {
            Name = displayName,
            ModelPath = modelPath,
            DraftModelPath = draftPath,
            Digest = cleanDigest,
            Size = size,
            ModifiedAt = modified,
            SystemPrompt = system,
            Template = template,
            License = license,
            Parameters = parameters,
            Messages = messages,
            ParentModel = parentModel,
            Family = family ?? "llama",
            ParameterSize = paramSize ?? string.Empty,
            QuantizationLevel = quantLevel ?? string.Empty,
            ModelfileText = string.IsNullOrWhiteSpace(modelfile) ? BuildSyntheticModelfile(modelPath, draftPath, system, template, license, parameters, messages) : modelfile,
            IsExternalFile = isExternal,
            IsFromOllamaStore = isOllamaStore,
        };
    }

    /// <summary>
    /// True if the configuration of a model names a renderer. Then Ollama makes the prompt with program code, and the template of the model is only a placeholder.
    /// </summary>
    private bool HasRenderer(string root, JsonElement manifest)
    {
        if (!manifest.TryGetProperty("config", out var layer) || layer.ValueKind != JsonValueKind.Object
            || !layer.TryGetProperty("digest", out var digest) || digest.ValueKind != JsonValueKind.String
            || FindDigest(digest.GetString()) is not { } blob || ReadText(GetBlobPath(root, blob)) is not { } text) return false;
        try
        {
            using var config = JsonDocument.Parse(text);
            return config.RootElement.ValueKind == JsonValueKind.Object && config.RootElement.TryGetProperty("renderer", out var renderer)
                && renderer.ValueKind == JsonValueKind.String && renderer.GetString().Length > 0;
        }
        catch (JsonException) { return false; }
    }

    /// <summary>True if the model <paramref name="name"/> or one of its parents has a renderer.</summary>
    private bool IsFromRendererModel(string name)
    {
        for (var generation = 0; generation < 16 && !string.IsNullOrEmpty(name); generation++) // A model can be its own parent.
        {
            var (reg, ns, model, tag, _) = ParseModelName(name);
            var root = new[] { PrimaryRoot, OllamaReadOnlyRoot }.FirstOrDefault(r => r != null && File.Exists(GetManifestPath(r, reg, ns, model, tag)));
            if (root == null || ReadText(GetManifestPath(root, reg, ns, model, tag)) is not { } json) return false;
            try
            {
                using var manifest = JsonDocument.Parse(json);
                if (HasRenderer(root, manifest.RootElement)) return true;
                name = manifest.RootElement.TryGetProperty("parentModel", out var parent) && parent.ValueKind == JsonValueKind.String ? parent.GetString() : null;
            }
            catch (JsonException) { return false; }
        }
        return false;
    }

    private static LocalModelEntry CreateEntryFromDirectFile(string fullPath)
    {
        var fi = new FileInfo(fullPath);
        var (family, paramSize, quant) = ProbeGgufDetails(fullPath);
        var digest = ComputeFastFileDigest(fullPath, fi.Length, fi.LastWriteTimeUtc)
            .Replace("sha256:", "", StringComparison.OrdinalIgnoreCase);

        return new LocalModelEntry
        {
            Name = Path.GetFileName(fullPath),
            ModelPath = fullPath,
            Digest = digest,
            Size = fi.Length,
            ModifiedAt = fi.LastWriteTimeUtc,
            Family = family,
            ParameterSize = paramSize,
            QuantizationLevel = quant,
            ModelfileText = $"FROM \"{fullPath}\"\n",
            IsExternalFile = true,
            IsFromOllamaStore = false,
        };
    }

    private static void ParseOllamaParamsBlob(string json, Dictionary<string, List<string>> target)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return;
            foreach (var p in doc.RootElement.EnumerateObject())
            {
                var list = new List<string>();
                if (p.Value.ValueKind == JsonValueKind.Array)
                    foreach (var item in p.Value.EnumerateArray()) list.Add(item.ToString());
                else
                    list.Add(p.Value.ToString());
                target[p.Name] = list;
            }
        }
        catch { }
    }

    private static void ParseOllamaMessagesBlob(string json, List<ChatMessage> target)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.ValueKind != JsonValueKind.Array) return;
            foreach (var item in doc.RootElement.EnumerateArray())
            {
                var r = item.TryGetProperty("role", out var re) ? re.GetString() : "user";
                var c = item.TryGetProperty("content", out var ce) ? ce.GetString() : string.Empty;
                target.Add(new ChatMessage(r, c));
            }
        }
        catch { }
    }

    private static string BuildSyntheticModelfile(string modelPath, string draftPath, string system, string template, string license, Dictionary<string, List<string>> parameters, List<ChatMessage> messages)
    {
        // The parser removes quotation marks and spaces at the ends of a line. It does not change a text in triple quotation marks.
        static string Quote(string value) => value.Length == 0 || value.Contains('\n') || value.Contains('\r') || value[0] is ' ' or '\t' or '"' or '\'' || value[^1] is ' ' or '\t' or '"' or '\''
            ? $"\"\"\"{value}\"\"\""
            : value;

        var sb = new StringBuilder();
        sb.AppendLine($"FROM {modelPath}");
        if (draftPath != null)
            sb.AppendLine($"DRAFT {draftPath}");
        if (!string.IsNullOrEmpty(template))
            sb.AppendLine($"TEMPLATE \"\"\"{template}\"\"\"");
        if (!string.IsNullOrEmpty(system))
            sb.AppendLine($"SYSTEM \"\"\"{system}\"\"\"");
        foreach (var (k, vals) in parameters)
            foreach (var v in vals)
                sb.AppendLine($"PARAMETER {k} {Quote(v)}");
        if (!string.IsNullOrEmpty(license))
            sb.AppendLine($"LICENSE \"\"\"{license}\"\"\"");
        foreach (var message in messages)
            sb.AppendLine($"MESSAGE {message.Role} {Quote(message.Content ?? string.Empty)}");
        return sb.ToString();
    }

    private static void CleanupEmptyParents(string dir, string stopAt)
    {
        var stopFull = Path.GetFullPath(stopAt);
        while (!string.IsNullOrEmpty(dir))
        {
            var curFull = Path.GetFullPath(dir);
            if (string.Equals(curFull, stopFull, StringComparison.OrdinalIgnoreCase)) break;
            if (Directory.Exists(curFull) && !Directory.EnumerateFileSystemEntries(curFull).Any())
            {
                try { Directory.Delete(curFull); } catch { break; }
                dir = Path.GetDirectoryName(curFull);
            }
            else break;
        }
    }

    private static string ComputeFastFileDigest(string path, long size, DateTime lastWriteUtc)
    {
        var payload = $"{Path.GetFullPath(path)}|{size}|{lastWriteUtc.Ticks}";
        return "sha256:" + Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(payload))).ToLowerInvariant();
    }

    private static string InferQuantizationFromTensors(GgufFile gguf)
    {
        foreach (var t in gguf.Tensors.Values)
        {
            if (t.Name.EndsWith("ffn_gate.weight", StringComparison.Ordinal) || t.Name.EndsWith("attn_q.weight", StringComparison.Ordinal))
                return t.Type.ToString();
        }
        return gguf.Tensors.Values.FirstOrDefault()?.Type.ToString() ?? "F32";
    }

    private static string EstimateParamSize(GgufFile gguf)
    {
        long total = 0;
        foreach (var t in gguf.Tensors.Values)
            total += t.ElementCount;
        if (total >= 1_000_000_000)
            return string.Create(CultureInfo.InvariantCulture, $"{total / 1e9:F1}B");
        if (total >= 1_000_000)
            return string.Create(CultureInfo.InvariantCulture, $"{total / 1e6:F0}M");
        return string.Create(CultureInfo.InvariantCulture, $"{total / 1e3:F0}K");
    }

    private static string SanitizePathSegment(string seg)
    {
        if (seg is "." or "..") return new string('_', seg.Length); // As the name of a directory, they leave the store.
        var invalid = Path.GetInvalidFileNameChars();
        var sb = new StringBuilder(seg.Length);
        foreach (var c in seg)
            sb.Append(invalid.Contains(c) ? '_' : c);
        return sb.ToString();
    }

    private sealed class StoredManifest
    {
        public int SchemaVersion { get; set; }
        public string MediaType { get; set; }
        public string ExternalModelPath { get; set; }
        public string ExternalDraftPath { get; set; }
        public long ModelSize { get; set; }
        public string ModelDigest { get; set; }
        public string ParentModel { get; set; }
        public string Family { get; set; }
        public string ParameterSize { get; set; }
        public string QuantizationLevel { get; set; }
        public string SystemPrompt { get; set; }
        public string Template { get; set; }
        public string License { get; set; }
        public Dictionary<string, List<string>> Parameters { get; set; }
        public List<ChatMessage> Messages { get; set; }
        public string Modelfile { get; set; }
        public List<StoredLayer> Layers { get; set; }
    }

    private sealed class StoredLayer
    {
        public string MediaType { get; set; }
        public string Digest { get; set; }
        public long Size { get; set; }
    }
}
