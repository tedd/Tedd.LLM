// Purpose: thread-safe resident model cache for the unified Ollama/OpenAI/llama.cpp HTTP server.
// Responsibilities: load models on demand, enforce OLLAMA_MAX_LOADED_MODELS & keep_alive eviction, expose /api/ps running models, and support explicit unloading.
// Design intent: a request gets a model together with its use count, thus no other request can release the model before or during the use. A model in use stays available for each request that
// can use it: a request that needs its place or another configuration waits until it is unused, and keep_alive 0 only ends its keep-alive time. Loads and unloads of one model follow each
// other, because a second copy of a large model can exhaust the memory; they do not delay the requests for other loaded models.
using Tedd.LLM.Cli.Models;

namespace Tedd.LLM.Cli.Runtime;

public sealed class ModelManager : IDisposable
{
    private readonly ModelStore _store;
    private readonly int _maxLoaded;
    private readonly int? _defaultCtx;
    private readonly int? _defaultGpuLayers;
    private readonly int? _defaultThreads;
    private readonly int? _defaultBatchThreads;
    private readonly KvCacheSettings _kvCache;
    private readonly int? _parallel;
    private readonly bool? _repackWeights;
    private readonly object _gate = new();
    private readonly Dictionary<string, LoadedModel> _loaded = new(StringComparer.OrdinalIgnoreCase);
    // Models that a request loads or unloads now. A key (see KeyOf) is never in both dictionaries.
    private readonly Dictionary<string, TaskCompletionSource> _changing = new(StringComparer.OrdinalIgnoreCase);
    private readonly Timer _evictionTimer;
    private bool _disposed;

    public ModelStore Store => _store;
    public string DefaultModelName { get; set; }

    /// <summary>Simultaneous generations of a model without GPU layers.</summary>
    public int DefaultParallel => LoadedModel.ResolveParallel(_parallel, gpu: false);

    /// <summary>Called before each load, for tests.</summary>
    internal Action<LocalModelEntry> Loading { get; set; }

    public ModelManager(
        ModelStore store,
        int? defaultCtx = null,
        int? defaultGpuLayers = null,
        int? defaultThreads = null,
        int? defaultBatchThreads = null,
        KvCacheSettings kvCache = null,
        int? parallel = null,
        bool? repackWeights = null)
    {
        _store = store ?? throw new ArgumentNullException(nameof(store));
        _defaultCtx = defaultCtx;
        _defaultGpuLayers = defaultGpuLayers;
        _defaultThreads = defaultThreads;
        _defaultBatchThreads = defaultBatchThreads;
        _kvCache = kvCache;
        _parallel = parallel;
        _repackWeights = repackWeights;

        var envMax = Environment.GetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS");
        _maxLoaded = int.TryParse(envMax, out var parsed) && parsed > 0 ? parsed : 1;
        _evictionTimer = new Timer(_ => EvictExpired(), null, TimeSpan.FromSeconds(15), TimeSpan.FromSeconds(15));
    }

    /// <summary>
    /// Get a model that stays loaded until the caller disposes the result. The caller must do this before it calls <see cref="Unload"/>, which waits for the end of all uses.
    /// </summary>
    /// <param name="ct">Ends the wait for other requests, which can take many minutes. A load that has started continues.</param>
    public async Task<LoadedModel.ModelUse> GetOrLoadAsync(
        string modelName,
        int? numCtx = null,
        int? numGpu = null,
        int? numThread = null,
        TimeSpan? keepAlive = null,
        CancellationToken ct = default)
    {
        var effectiveName = string.IsNullOrWhiteSpace(modelName) ? DefaultModelName : modelName;
        if (string.IsNullOrWhiteSpace(effectiveName))
            throw new InvalidOperationException("No model specified and no default model loaded.");

        var entry = _store.Resolve(effectiveName)
            ?? throw new FileNotFoundException($"model '{effectiveName}' not found, try pulling it first", effectiveName);

        var effCtx = numCtx ?? _defaultCtx;
        var effGpu = numGpu ?? _defaultGpuLayers;
        var effThreads = numThread ?? _defaultThreads;

        // Also check Modelfile default parameters when request didn't override them.
        if (entry.Parameters.Count > 0)
        {
            if (!effCtx.HasValue && entry.Parameters.TryGetValue("num_ctx", out var ctxVals) && ctxVals.Count > 0 && int.TryParse(ctxVals[^1], out var mfCtx))
                effCtx = mfCtx;
            if (!effGpu.HasValue && entry.Parameters.TryGetValue("num_gpu", out var gpuVals) && gpuVals.Count > 0 && int.TryParse(gpuVals[^1], out var mfGpu))
                effGpu = mfGpu;
            if (!effThreads.HasValue && entry.Parameters.TryGetValue("num_thread", out var thVals) && thVals.Count > 0 && int.TryParse(thVals[^1], out var mfTh))
                effThreads = mfTh;
        }

        var key = KeyOf(entry);
        LoadedModel existing;
        while (true)
        {
            Task wait;
            lock (_gate)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                if (_loaded.TryGetValue(key, out existing) && IsSameFile(existing.Entry, entry) && existing.MatchesConfig(effCtx, effGpu, effThreads))
                {
                    existing.Touch(keepAlive);
                    return existing.Use();
                }
                if (_changing.TryGetValue(key, out var change)) wait = change.Task;
                else if (existing is { IsBusy: true }) wait = existing.WhenUnused();
                else
                {
                    BeginChange(key);
                    break;
                }
            }
            await wait.WaitAsync(ct); // Then look again: another request can have started a new use or loaded a different configuration, or its load failed.
        }

        LoadedModel model;
        try
        {
            existing?.DisposeWhenIdle();
            await EvictOldestAsync(ct);
            Loading?.Invoke(entry);
            model = LoadedModel.Load(entry, effCtx, effGpu, effThreads, _defaultBatchThreads, keepAlive, _kvCache, _repackWeights, _parallel);
        }
        catch
        {
            lock (_gate) EndChange(key);
            throw;
        }

        lock (_gate)
        {
            EndChange(key);
            if (!_disposed)
            {
                _loaded.Add(key, model);
                return model.Use(freshlyLoaded: true);
            }
        }
        model.Dispose();
        throw new ObjectDisposedException(nameof(ModelManager));
    }

    /// <summary>
    /// The path identifies a model file, because its name does not contain the directory. The name identifies a model of the store: it always has a tag, and it stays the same when the model is
    /// created again from another file.
    /// </summary>
    private static string KeyOf(LocalModelEntry entry) => entry.Name == Path.GetFileName(entry.ModelPath) ? entry.ModelPath : entry.Name;

    /// <summary>A model of the store can have a new file. Paths that differ only in case are different files on some systems.</summary>
    private static bool IsSameFile(LocalModelEntry a, LocalModelEntry b) =>
        string.Equals(a.ModelPath, b.ModelPath, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);

    // The callers of the following three methods hold _gate.

    /// <summary>Remove a model from the loaded models. Requests for it wait until <see cref="EndChange"/>.</summary>
    private void BeginChange(string key)
    {
        _loaded.Remove(key);
        _changing.Add(key, new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously));
    }

    private void EndChange(string key)
    {
        _changing.Remove(key, out var change);
        change.SetResult();
    }

    /// <summary>Files in different directories can have the same name.</summary>
    private List<LoadedModel> FindByName(string modelName)
    {
        string display = null;
        try { (_, _, _, _, display) = ModelStore.ParseModelName(modelName); } // The name in the store, with its tag.
        catch { }
        return _loaded.Values.Where(m => m.Entry.Name.Equals(modelName, StringComparison.OrdinalIgnoreCase) || m.Entry.Name.Equals(display, StringComparison.OrdinalIgnoreCase)).ToList();
    }

    /// <summary>Release a model after <see cref="BeginChange"/>, when its last use has ended.</summary>
    private void Release(LoadedModel model)
    {
        try { model.DisposeWhenIdle(); }
        finally { lock (_gate) EndChange(KeyOf(model.Entry)); }
    }

    /// <summary>
    /// Unload the oldest unused models until one more is permitted, before its GPU memory is allocated. While all models are in use, this waits and does not select one of them, because the
    /// requests for it would then wait too.
    /// </summary>
    private async Task EvictOldestAsync(CancellationToken ct)
    {
        while (true)
        {
            LoadedModel victim;
            Task unused = null;
            lock (_gate)
            {
                if (_loaded.Count < _maxLoaded) return;
                victim = _loaded.Values.Where(m => !m.IsBusy).MinBy(m => m.ExpiresAtUtc);
                if (victim != null) BeginChange(KeyOf(victim.Entry));
                else unused = Task.WhenAny(_loaded.Values.Select(m => m.WhenUnused()));
            }
            if (victim != null) Release(victim);
            else await unused.WaitAsync(ct);
        }
    }

    /// <summary>
    /// End the keep-alive time of the models with this name, or of one model file if this is its path. They are unloaded as soon as nothing uses them. This does not wait for the requests that use
    /// them, and new requests can use them until then.
    /// </summary>
    public void Expire(string modelName)
    {
        if (string.IsNullOrWhiteSpace(modelName)) return;
        string path = null;
        try { path = Path.GetFullPath(modelName); }
        catch { } // This name cannot be a path.
        List<LoadedModel> models;
        lock (_gate)
        {
            models = path != null && _loaded.TryGetValue(path, out var file) ? [file] : FindByName(modelName);
            foreach (var model in models) model.Touch(TimeSpan.Zero);
        }
        foreach (var model in models) EvictWhenUnused(model);
    }

    /// <summary>
    /// Unload a model as soon as nothing uses it, which can be now, and not at the next timer event. This does not wait. The model stays loaded if a later request has extended its keep-alive time.
    /// </summary>
    public void EvictWhenUnused(LoadedModel model)
    {
        if (model.IsBusy) model.WhenUnused().ContinueWith(_ => EvictExpired(), TaskScheduler.Default);
        else EvictExpired();
    }

    /// <summary>
    /// Unload the models with this name and wait for the end of all uses, because the caller will remove their files. New requests for them wait too. Use <see cref="Expire"/> if only the memory
    /// is needed.
    /// </summary>
    public bool Unload(string modelName)
    {
        if (string.IsNullOrWhiteSpace(modelName)) return false;
        List<LoadedModel> victims;
        lock (_gate)
        {
            victims = FindByName(modelName);
            foreach (var victim in victims) BeginChange(KeyOf(victim.Entry));
        }
        foreach (var victim in victims) Release(victim);
        return victims.Count > 0;
    }

    public List<LoadedModel> GetRunningModels()
    {
        lock (_gate)
            return _loaded.Values.ToList();
    }

    /// <summary>Unload the unused models whose keep-alive time has ended. The timer calls this.</summary>
    internal void EvictExpired()
    {
        var now = DateTimeOffset.UtcNow;
        List<LoadedModel> expired = null;
        lock (_gate)
        {
            foreach (var m in _loaded.Values)
            {
                if (m.ExpiresAtUtc <= now && !m.IsBusy)
                {
                    expired ??= [];
                    expired.Add(m);
                }
            }
            if (expired != null)
                foreach (var m in expired) BeginChange(KeyOf(m.Entry));
        }
        if (expired != null)
            foreach (var m in expired) Release(m);
    }

    /// <summary>Release all models. A model that is in use after a time limit, or that is still being loaded, is released later by the request that uses or loads it.</summary>
    public void Dispose()
    {
        List<LoadedModel> all;
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            all = _loaded.Values.ToList();
            _loaded.Clear();
        }
        _evictionTimer.Dispose();
        foreach (var m in all) m.Dispose();
    }
}
