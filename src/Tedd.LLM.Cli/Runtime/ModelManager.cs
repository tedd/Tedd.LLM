// Purpose: thread-safe resident model cache for the unified Ollama/OpenAI/llama.cpp HTTP server.
// Responsibilities: load models on demand, enforce OLLAMA_MAX_LOADED_MODELS & keep_alive eviction, expose /api/ps running models, and support explicit unloading.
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
    private readonly Timer _evictionTimer;
    private bool _disposed;

    public ModelStore Store => _store;
    public string DefaultModelName { get; set; }

    /// <summary>Simultaneous generations of a model without GPU layers.</summary>
    public int DefaultParallel => LoadedModel.ResolveParallel(_parallel, gpu: false);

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

    public LoadedModel GetOrLoad(
        string modelName,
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

        LoadedModel toDispose = null;
        lock (_gate)
        {
            if (_loaded.TryGetValue(entry.Name, out var existing))
            {
                if (existing.MatchesConfig(effCtx, effGpu, effThreads))
                {
                    existing.Touch(keepAlive);
                    freshlyLoaded = false;
                    return existing;
                }
                _loaded.Remove(entry.Name);
                toDispose = existing;
            }
        }
        toDispose?.DisposeWhenIdle();

        // Evict oldest models if over capacity before allocating new GPU VRAM.
        List<LoadedModel> evicted = null;
        lock (_gate)
        {
            while (_loaded.Count >= _maxLoaded)
            {
                var victim = _loaded.Values.OrderBy(m => m.ExpiresAtUtc).First();
                _loaded.Remove(victim.Entry.Name);
                evicted ??= [];
                evicted.Add(victim);
            }
        }
        if (evicted != null)
            foreach (var v in evicted) v.DisposeWhenIdle();

        var loaded = LoadedModel.Load(entry, effCtx, effGpu, effThreads, _defaultBatchThreads, keepAlive, _kvCache, _repackWeights, _parallel);

        lock (_gate)
        {
            if (_loaded.TryGetValue(entry.Name, out var raced))
            {
                loaded.Dispose();
                raced.Touch(keepAlive);
                freshlyLoaded = false;
                return raced;
            }
            _loaded[entry.Name] = loaded;
        }

        freshlyLoaded = true;
        return loaded;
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
                _loaded.Remove(victim.Entry.Name);
        }

        if (victim == null) return false;
        victim.DisposeWhenIdle();
        return true;
    }

    public List<LoadedModel> GetRunningModels()
    {
        lock (_gate)
            return _loaded.Values.ToList();
    }

    private void EvictExpired()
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
                foreach (var m in expired) _loaded.Remove(m.Entry.Name);
        }
        if (expired != null)
            foreach (var m in expired) m.DisposeWhenIdle();
    }


    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _evictionTimer.Dispose();
        List<LoadedModel> all;
        lock (_gate)
        {
            all = _loaded.Values.ToList();
            _loaded.Clear();
        }
        foreach (var m in all) m.Dispose();
    }
}
