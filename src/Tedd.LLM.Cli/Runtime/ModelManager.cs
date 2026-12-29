// Purpose: thread-safe resident model cache for the unified Ollama/OpenAI/llama.cpp HTTP server.
// Responsibilities: load models on demand, enforce OLLAMA_MAX_LOADED_MODELS & keep_alive eviction, give the waiting requests their turns, expose /api/ps running models, and support explicit unloading.
// Design intent: a request gets a model together with its use count, thus no other request can release the model before or during the use. One method, GiveTurns, makes all decisions. Each event
// calls it, and it looks at the waiting requests in the order of their arrival. Thus the result does not depend on the thread that runs first, and no request needs a timer that can get lost.
// Loads and releases run outside of the lock. Those of one model follow each other, because a second copy of a large model can exhaust the memory.
using Tedd.LLM.Cli.Models;

namespace Tedd.LLM.Cli.Runtime;

/// <summary>The models in memory, and the queue of the requests that wait for one of them.</summary>
/// <remarks>
/// Requests for a loaded model run together. A request for another model needs a place in memory: a free one, or the place of a model that nothing uses. A request for another configuration of a
/// loaded model needs the place of this model. While these models are in use, the request waits:
/// <list type="bullet">
/// <item>Later requests can use the models only for the time <see cref="Patience"/>. After it, no new use starts until the request has its place.</item>
/// <item>The first place that becomes free goes to the oldest request that can take it, whatever model was there.</item>
/// <item>All requests that wait for the load of a model can use the model when the load ends.</item>
/// </list>
/// Thus the wait has a limit that does not depend on chance. With n older requests in the queue, a request gets its model after (n + 1) * (load + patience + use) + load at the latest. Here, "load" is
/// the longest time to release a model and to load another one, and "use" is the longest use of a model by one request. A request can need one more turn if its model is created again from another
/// file during the wait.
/// </remarks>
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
    private readonly long? _cacheRamMib;
    private readonly object _gate = new();
    private readonly List<Place> _places = []; // Never more than _maxLoaded, and never two with the same key.
    private readonly List<Request> _waiting = []; // In the order of arrival.
    private readonly HashSet<string> _deleting = new(StringComparer.OrdinalIgnoreCase); // Keys of the models whose files a request deletes now.
    private readonly Timer _evictionTimer;
    private bool _disposed;

    public ModelStore Store => _store;
    public string DefaultModelName { get; set; }
    public DraftModelSettings Draft { get; set; } = new();

    /// <summary>See <see cref="Tedd.LLM.Model.LlmEngineOptions.ShareLookup"/>.</summary>
    public bool ShareLookup { get; init; } = true;

    /// <summary>Simultaneous generations of a model without GPU layers.</summary>
    public int DefaultParallel => LoadedModel.ResolveParallel(_parallel, gpu: false);

    /// <summary>
    /// Time for which later requests can use a loaded model although a request waits for its place or for another configuration of it. It starts when the request arrives, or when the model is loaded
    /// if this is later. After it, they wait too. Without this limit, requests that overlap could delay the waiting request without end.
    /// </summary>
    internal TimeSpan Patience { get; init; } = TimeSpan.FromSeconds(10);

    /// <summary>The clock of the queue and of the keep-alive times, for tests.</summary>
    internal TimeProvider Time { get; init; } = TimeProvider.System;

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
        bool? repackWeights = null,
        long? cacheRamMib = null)
    {
        _store = store ?? throw new ArgumentNullException(nameof(store));
        _defaultCtx = defaultCtx;
        _defaultGpuLayers = defaultGpuLayers;
        _defaultThreads = defaultThreads;
        _defaultBatchThreads = defaultBatchThreads;
        _kvCache = kvCache;
        _parallel = parallel;
        _repackWeights = repackWeights;
        _cacheRamMib = cacheRamMib;

        var envMax = Environment.GetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS");
        _maxLoaded = int.TryParse(envMax, out var parsed) && parsed > 0 ? parsed : 1;
        _evictionTimer = new Timer(_ => EvictExpired(), null, TimeSpan.FromSeconds(15), TimeSpan.FromSeconds(15));
    }

    /// <summary>What a request needs. For the key, see <see cref="KeyOf"/>. A deletion has no entry.</summary>
    private sealed record Demand(LocalModelEntry Entry, string Key, int? Context, int? GpuLayers, int? Threads)
    {
        public bool IsDeletion => Entry == null;
        public bool IsMetBy(LoadedModel model, DraftModelSettings draft) =>
            !IsDeletion && IsSameFile(model.Entry, Entry) && model.MatchesConfig(Context, GpuLayers, Threads) && model.HasDraftsOf(Entry, draft);
    }

    private sealed class Request
    {
        public long Arrival { get; init; }
        public TimeSpan? KeepAlive;
        public Demand Demand;
        public TaskCompletionSource<Turn> Wait;
        public bool HasWaited; // It did not get its turn immediately.
    }

    /// <summary>What a request gets: a use of its model, or a place to load it. If it gets nothing, it must look for its model again.</summary>
    private readonly record struct Turn(LoadedModel.ModelUse Use, Place Place);

    /// <summary>The place of one model in memory. It is occupied from the decision to load the model until its memory is free again.</summary>
    private sealed class Place(string key, Request loader)
    {
        public string Key { get; } = key;
        public Request Loader { get; } = loader;
        public LoadedModel Model; // Null while the loader loads it.
        public long LoadedAt;
        public bool IsReleasing;
        public bool IsReady => Model != null && !IsReleasing;
    }

    private Demand Resolve(string modelName, int? numCtx, int? numGpu, int? numThread)
    {
        var entry = _store.Resolve(modelName)
            ?? throw new FileNotFoundException($"model '{modelName}' not found, try pulling it first", modelName);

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
        return new(entry, KeyOf(entry), effCtx, effGpu, effThreads);
    }

    /// <summary>
    /// Get a model that stays loaded until the caller disposes the result. The caller must do this before it calls <see cref="DeleteAsync"/>, which waits for the end of all uses.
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

        var request = new Request { Arrival = Time.GetTimestamp(), KeepAlive = keepAlive, Demand = Resolve(effectiveName, numCtx, numGpu, numThread) };
        while (true)
        {
            var (use, place) = await WaitForTurnAsync(request, ct);
            LoadedModel.ModelUse result = null;
            try
            {
                // The model can have been created again or deleted during the wait. The request keeps its turn while it reads the store, thus this time does not delay it.
                if (request.HasWaited) request.Demand = Resolve(effectiveName, numCtx, numGpu, numThread);
                if (use != null && request.Demand.IsMetBy(use.Model, Draft))
                {
                    use.Model.Entry = request.Demand.Entry; // The model can have been created again from the same file with other values.
                    result = use;
                }
                else if (place != null && IsSameKey(place.Key, request.Demand.Key)) result = Load(place, request);
            }
            catch (FileNotFoundException) when (place != null)
            {
                // If the model was created again after the read of the store, its old file does not exist any more. Then the request tries again with the new one.
                var old = request.Demand.Entry;
                request.Demand = Resolve(effectiveName, numCtx, numGpu, numThread);
                if (IsSameFile(old, request.Demand.Entry)) throw;
            }
            finally
            {
                if (result == null) GiveBack(use, place);
            }
            if (result != null) return result;
        }
    }

    private LoadedModel.ModelUse Load(Place place, Request request)
    {
        var demand = request.Demand;
        Loading?.Invoke(demand.Entry);
        var model = LoadedModel.Load(demand.Entry, demand.Context, demand.GpuLayers, demand.Threads, _defaultBatchThreads, keepAlive: null, _kvCache, _repackWeights, _parallel, Time, Draft, ShareLookup, _cacheRamMib);
        var use = model.Use(freshlyLoaded: true);
        lock (_gate)
        {
            if (!_disposed)
            {
                model.Unused = GiveTurns;
                model.SetKeepAlive(request.KeepAlive); // Not before the end of the load, because an unload request can change it during the load.
                place.Model = model;
                place.LoadedAt = Time.GetTimestamp();
                RenewDemands(place.Key, except: model); // Their model can be this one: it can have been created again from another file after their arrival.
                GiveTurns();
                return use;
            }
        }
        use.Dispose();
        model.Dispose();
        throw new ObjectDisposedException(nameof(ModelManager));
    }

    /// <summary>End the turn of a request that cannot use its result, because its load failed or its model has another meaning now.</summary>
    private void GiveBack(LoadedModel.ModelUse use, Place place)
    {
        use?.Dispose();
        lock (_gate)
        {
            _places.Remove(place);
            GiveTurns();
        }
    }

    /// <summary>Delete a model of the store after the end of its last use. New requests for it wait until then, and do not find it.</summary>
    public async Task<bool> DeleteAsync(string modelName, CancellationToken ct = default)
    {
        if (!_store.Contains(modelName)) return false;
        var key = ModelStore.ParseModelName(modelName).DisplayName;
        await WaitForTurnAsync(new Request { Arrival = Time.GetTimestamp(), Demand = new(null, key, null, null, null) }, ct);
        try { return _store.DeleteModel(modelName); }
        finally
        {
            lock (_gate)
            {
                _deleting.Remove(key);
                RenewDemands(key); // The requests for this model must know that it does not exist any more. They must not wait for a place first.
                GiveTurns();
            }
        }
    }

    /// <summary>
    /// The path identifies a model file, because its name does not contain the directory. The name identifies a model of the store: it always has a tag, and it stays the same when the model is
    /// created again from another file.
    /// </summary>
    private static string KeyOf(LocalModelEntry entry) => entry.Name == Path.GetFileName(entry.ModelPath) ? entry.ModelPath : entry.Name;

    /// <summary>A model of the store can have a new file. Paths that differ only in case are different files on some systems.</summary>
    private static bool IsSameFile(LocalModelEntry a, LocalModelEntry b) =>
        string.Equals(a.ModelPath, b.ModelPath, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);

    private static bool IsSameKey(string a, string b) => string.Equals(a, b, StringComparison.OrdinalIgnoreCase);

    /// <summary>Wait for the turn of a request. A request that waits again keeps its place in the order of arrival.</summary>
    private async Task<Turn> WaitForTurnAsync(Request request, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            request.Wait = new(TaskCreationOptions.RunContinuationsAsynchronously);
            _waiting.Insert(_waiting.FindLastIndex(r => r.Arrival <= request.Arrival) + 1, request);
            GiveTurns();
            request.HasWaited = !request.Wait.Task.IsCompleted;
        }
        using var cancellation = ct.UnsafeRegister((_, token) =>
        {
            lock (_gate)
            {
                if (!_waiting.Remove(request)) return; // It has its turn already.
                request.Wait.SetCanceled(token);
                GiveTurns();
            }
        }, null);
        return await request.Wait.Task;
    }

    /// <summary>The caller holds _gate.</summary>
    private void GiveTurn(Request request, Turn turn)
    {
        _waiting.Remove(request);
        request.Wait.SetResult(turn);
    }

    /// <summary>
    /// Let the requests that wait for a model read the store again, but not those that can use the model <paramref name="except"/>. They keep their position in the queue. The caller holds _gate.
    /// </summary>
    private void RenewDemands(string key, LoadedModel except = null)
    {
        foreach (var request in _waiting.Where(r => !r.Demand.IsDeletion && IsSameKey(r.Demand.Key, key) && (except == null || !r.Demand.IsMetBy(except, Draft))).ToArray()) GiveTurn(request, default);
    }

    /// <summary>
    /// Give each waiting request what it can have now, in the order of arrival, and unload the unused models whose keep-alive time has ended. Each event that can change the result must call this: a new
    /// request, a cancelled one, an unload request, and the end of a load, of a release, of a deletion or of the last use of a model.
    /// </summary>
    private void GiveTurns()
    {
        lock (_gate)
        {
            if (_disposed) return;
            var now = Time.GetTimestamp();
            int free = _maxLoaded - _places.Count, freeSoon = _places.Count(p => p.IsReleasing);
            var closed = new HashSet<Place>(); // Models that take no new use, because an older request has no patience left.
            var taken = new HashSet<string>(StringComparer.OrdinalIgnoreCase); // Models that an older request loads or deletes next.
            foreach (var request in _waiting.ToArray())
            {
                var key = request.Demand.Key;
                var own = _places.Find(p => IsSameKey(p.Key, key));
                if (own is { Model: null } || _deleting.Contains(key)) continue; // The end of the load or of the deletion calls this again.
                if (own is { IsReady: true })
                {
                    if (request.Demand.IsMetBy(own.Model, Draft))
                    {
                        if (closed.Contains(own)) continue;
                        own.Model.SetKeepAlive(request.KeepAlive);
                        GiveTurn(request, new(own.Model.Use(), null));
                        continue;
                    }
                    if (!TryUnload([own], request)) continue; // The model has another configuration or another file, or the request deletes it.
                    freeSoon++;
                }
                if (!taken.Add(key)) continue; // An older request loads or deletes this model next.
                if (request.Demand.IsDeletion)
                {
                    if (own != null) continue; // The end of the release calls this again.
                    _deleting.Add(key);
                    GiveTurn(request, default);
                }
                else if (own == null && free > 0)
                {
                    free--;
                    var place = new Place(key, request);
                    _places.Add(place);
                    GiveTurn(request, new(null, place));
                }
                else if (freeSoon > 0) freeSoon--; // This request gets the place at the end of the release.
                else TryUnload(_places.Where(p => p.IsReady), request);
            }
            foreach (var place in _places)
                if (place.IsReady && place.Model.ExpiresAtUtc <= Time.GetUtcNow()) TryRelease(place);

            // Unload the first of these models that nothing uses. If all are in use, the request waits for the first one that becomes unused, and after its patience, new uses must not delay this.
            bool TryUnload(IEnumerable<Place> places, Request request)
            {
                if (places.OrderBy(p => p.Model.ExpiresAtUtc).Any(TryRelease)) return true;
                closed.UnionWith(places.Where(p => request.Demand.IsDeletion || Time.GetElapsedTime(Math.Max(request.Arrival, p.LoadedAt), now) >= Patience));
                return false;
            }
        }
    }

    /// <summary>Unload a model if nothing uses it. Its place is free when its memory is free, which can take some time for a large model.</summary>
    private bool TryRelease(Place place)
    {
        if (!place.Model.TryClose()) return false;
        place.IsReleasing = true;
        _ = Task.Run(() =>
        {
            try { place.Model.DisposeWhenIdle(); }
            catch (Exception e) { Console.Error.WriteLine("Cannot release the memory of a model: " + e.Message); }
            lock (_gate)
            {
                _places.Remove(place);
                GiveTurns();
            }
            _store.DeleteReplacedBlobs();
        });
        return true;
    }

    /// <summary>
    /// End the keep-alive time of the models with this name, or of one model file if this is its path. They are unloaded as soon as nothing uses them. This does not wait for the requests that use
    /// them, and new requests can use them until then. It includes the models that a request loads now or waits for. Only a later request with its own keep-alive time changes the time again.
    /// </summary>
    public void Expire(string modelName)
    {
        if (string.IsNullOrWhiteSpace(modelName)) return;
        string path = null, display = null;
        try { path = Path.GetFullPath(modelName); }
        catch { } // This name cannot be a path.
        try { (_, _, _, _, display) = ModelStore.ParseModelName(modelName); } // The name in the store, with its tag.
        catch { }
        lock (_gate)
        {
            var requests = _places.Where(p => p.Model == null).Select(p => p.Loader).Concat(_waiting.Where(r => !r.Demand.IsDeletion)).ToList();
            var isPath = _places.Any(p => p.IsReady && IsSameKey(p.Key, path)) || requests.Any(r => IsSameKey(r.Demand.Key, path));
            foreach (var place in _places)
                if (place.IsReady && IsMeant(place.Key, place.Model.Entry)) place.Model.SetKeepAlive(TimeSpan.Zero);
            foreach (var request in requests)
                if (IsMeant(request.Demand.Key, request.Demand.Entry)) request.KeepAlive = TimeSpan.Zero;
            GiveTurns();

            // Files in different directories can have the same name.
            bool IsMeant(string key, LocalModelEntry entry) => isPath
                ? IsSameKey(key, path)
                : entry.Name.Equals(modelName, StringComparison.OrdinalIgnoreCase) || entry.Name.Equals(display, StringComparison.OrdinalIgnoreCase);
        }
    }

    /// <summary>
    /// Unload a model without keep-alive time as soon as nothing uses it, which can be now, and not at the next timer event. This does not wait, because the end of the last use unloads a model in use.
    /// </summary>
    public void EvictWhenUnused(LoadedModel model)
    {
        if (!model.IsBusy) EvictExpired();
    }

    /// <summary>The loaded models, also those that take no new use because a request waits for their end.</summary>
    public List<LoadedModel> GetRunningModels()
    {
        lock (_gate)
            return _places.Where(p => p.IsReady).Select(p => p.Model).ToList();
    }

    /// <summary>Unload the unused models whose keep-alive time has ended. The timer calls this.</summary>
    internal void EvictExpired() => GiveTurns();

    /// <summary>For tests: the timer also gives the turns, and thus it can hide an event that forgets them.</summary>
    internal void StopTimer() => _evictionTimer.Change(Timeout.Infinite, Timeout.Infinite);

    /// <summary>Release all models. A model that is in use after a time limit, or that is still being loaded, is released later by the request that uses or loads it.</summary>
    public void Dispose()
    {
        List<LoadedModel> all;
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            all = _places.Where(p => p.Model != null).Select(p => p.Model).ToList(); // Also wait for the releases that have started.
            _places.Clear();
            foreach (var request in _waiting) request.Wait.SetException(new ObjectDisposedException(nameof(ModelManager)));
            _waiting.Clear();
        }
        _evictionTimer.Dispose();
        foreach (var m in all) m.Dispose();
        _store.DeleteReplacedBlobs();
    }
}
