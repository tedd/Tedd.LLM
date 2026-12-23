// Purpose: thread-safe resident model cache for the unified Ollama/OpenAI/llama.cpp HTTP server.
// Responsibilities: load models on demand, enforce OLLAMA_MAX_LOADED_MODELS & keep_alive eviction, expose /api/ps running models, and support explicit unloading.
// Design intent: a request gets a model together with its use count, thus no other request can release the model before or during the use. Loads and unloads of one name follow each
// other, because a second copy of a large model can exhaust the memory; they do not delay the requests for other names.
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
    // Names that a thread loads or unloads now. A name is never in both dictionaries.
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
    public IDisposable GetOrLoad(
        string modelName,
        out LoadedModel model,
        out bool freshlyLoaded,
        int? numCtx = null,
        int? numGpu = null,
        int? numThread = null,
        TimeSpan? keepAlive = null)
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

        LoadedModel existing;
        while (true)
        {
            TaskCompletionSource change;
            lock (_gate)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                if (_loaded.TryGetValue(entry.Name, out existing) && IsSameFile(existing.Entry, entry) && existing.MatchesConfig(effCtx, effGpu, effThreads))
                {
                    existing.Touch(keepAlive);
                    model = existing;
                    freshlyLoaded = false;
                    return existing.Use();
                }
                if (!_changing.TryGetValue(entry.Name, out change))
                {
                    BeginChange(entry.Name);
                    break;
                }
            }
            change.Task.Wait(); // Then look again: the other request can have loaded a different configuration, or its load failed.
        }

        try
        {
            existing?.DisposeWhenIdle();
            EvictOldest();
            Loading?.Invoke(entry);
            model = LoadedModel.Load(entry, effCtx, effGpu, effThreads, _defaultBatchThreads, keepAlive, _kvCache, _repackWeights, _parallel);
        }
        catch
        {
            lock (_gate) EndChange(entry.Name);
            throw;
        }

        lock (_gate)
        {
            EndChange(entry.Name);
            if (!_disposed)
            {
                _loaded.Add(entry.Name, model);
                freshlyLoaded = true;
                return model.Use();
            }
        }
        model.Dispose();
        throw new ObjectDisposedException(nameof(ModelManager));
    }

    /// <summary>The name of a model file does not contain its directory, thus different files can have the same name.</summary>
    private static bool IsSameFile(LocalModelEntry a, LocalModelEntry b) =>
        string.Equals(a.ModelPath, b.ModelPath, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);

    // The callers of the following two methods hold _gate.

    /// <summary>Remove the name from the loaded models. Requests for it wait until <see cref="EndChange"/>.</summary>
    private void BeginChange(string name)
    {
        _loaded.Remove(name);
        _changing.Add(name, new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously));
    }

    private void EndChange(string name)
    {
        _changing.Remove(name, out var change);
        change.SetResult();
    }

    /// <summary>Release a model after <see cref="BeginChange"/>, when its last use has ended.</summary>
    private void Release(LoadedModel model)
    {
        try { model.DisposeWhenIdle(); }
        finally { lock (_gate) EndChange(model.Entry.Name); }
    }

    /// <summary>Unload the oldest models until one more is permitted, before its GPU memory is allocated.</summary>
    private void EvictOldest()
    {
        while (true)
        {
            LoadedModel victim;
            lock (_gate)
            {
                if (_loaded.Count < _maxLoaded) return;
                victim = _loaded.Values.MinBy(m => m.ExpiresAtUtc);
                BeginChange(victim.Entry.Name);
            }
            Release(victim);
        }
    }

    public bool Unload(string modelName)
    {
        if (string.IsNullOrWhiteSpace(modelName)) return false;
        LoadedModel victim = null;
        lock (_gate)
        {
            if (!_loaded.TryGetValue(modelName, out victim))
            {
                // Try normalized display name too.
                try
                {
                    var (_, _, _, _, display) = ModelStore.ParseModelName(modelName);
                    _loaded.TryGetValue(display, out victim);
                }
                catch { }
            }
            if (victim != null)
                BeginChange(victim.Entry.Name);
        }

        if (victim == null) return false;
        Release(victim);
        return true;
    }

    public List<LoadedModel> GetRunningModels()
    {
        lock (_gate)
            return _loaded.Values.ToList();
    }

    /// <summary>Unload the models that no request has used during their keep-alive time. The timer calls this.</summary>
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
                foreach (var m in expired) BeginChange(m.Entry.Name);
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
