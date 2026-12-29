// Purpose: live loaded model wrapper owning LlmWeights, LlmEngine (+ optional Vulkan GPU backend or draft model), the KV cache slots, and the engine scheduler.
// Responsibilities: select the number of simultaneous generations, stay alive until the last use of the model ends, track load latency & keep-alive expiration, and cleanly dispose native Vulkan/mmap handles.
using System.Diagnostics;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Model;
using Tedd.LLM.Vulkan;

namespace Tedd.LLM.Cli.Runtime;

public sealed class LoadedModel : IDisposable
{
    /// <summary>A model that is created again from the same file gets a new entry, with other default values.</summary>
    public LocalModelEntry Entry { get; internal set; }
    public LlmWeights Weights { get; }
    public LlmEngine Engine { get; }
    public int ContextLength { get; }
    public int DecodeThreads { get; }
    public int BatchThreads { get; }
    public int RequestedGpuLayers { get; }
    public string GpuDiagnostic { get; }
    public long LoadDurationNs { get; }
    public long SizeVramBytes => Engine.IsGpuActive ? Entry.Size : 0;
    public string PlacementDescription => Engine.PlacementDescription + (Engine.DraftModel != null ? " + draft model" : Engine.HasDraftModel ? " + multi-token prediction" : string.Empty);

    /// <summary>End of the keep-alive time, which starts at the end of the last use. While something uses the model, this is the complete time from now on.</summary>
    public DateTimeOffset ExpiresAtUtc
    {
        get
        {
            lock (_useGate)
            {
                var start = _users > 0 ? _time.GetUtcNow() : _unusedSince;
                return _keepAlive < TimeSpan.Zero || _keepAlive > DateTimeOffset.MaxValue - start ? DateTimeOffset.MaxValue : start + _keepAlive;
            }
        }
    }

    /// <summary>Generations that can run at the same time. Each one can use the complete <see cref="ContextLength"/>.</summary>
    public int Parallel => Slots.Count;

    /// <summary>Maximum host-RAM bytes used to cache evicted conversations (0 when disabled).</summary>
    public long MaxCacheRamBytes => Slots.MaxCacheBytes;

    internal SequenceSlots Slots { get; }
    internal EngineScheduler Scheduler { get; }

    /// <summary>Time that <see cref="Dispose"/> waits for the end of the last use.</summary>
    private static readonly TimeSpan DisposeLimit = TimeSpan.FromSeconds(2);

    private readonly object _useGate = new();
    private readonly TaskCompletionSource _released = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly TimeProvider _time;
    private TimeSpan _keepAlive; // Without end if it is negative.
    private DateTimeOffset _unusedSince;
    private int _users;
    private bool _trimming;
    private bool _closing; // The last use releases the model.
    private bool _disposed;

    private LoadedModel(
        LocalModelEntry entry,
        LlmWeights weights,
        LlmEngine engine,
        int contextLength,
        int decodeThreads,
        int batchThreads,
        int requestedGpuLayers,
        string gpuDiagnostic,
        long loadDurationNs,
        TimeSpan keepAlive,
        int parallel,
        long maxCacheBytes,
        TimeProvider time)
    {
        Entry = entry;
        Weights = weights;
        Engine = engine;
        ContextLength = contextLength;
        DecodeThreads = decodeThreads;
        BatchThreads = batchThreads;
        RequestedGpuLayers = requestedGpuLayers;
        GpuDiagnostic = gpuDiagnostic;
        LoadDurationNs = loadDurationNs;
        _time = time;
        _keepAlive = keepAlive;
        _unusedSince = time.GetUtcNow();
        Slots = new SequenceSlots(engine, parallel, maxIdleTokens: contextLength, maxCacheBytes: maxCacheBytes);
        Scheduler = new EngineScheduler(engine);
    }

    public static LoadedModel Load(
        LocalModelEntry entry,
        int? requestedContext = null,
        int? requestedGpuLayers = null,
        int? decodeThreads = null,
        int? batchThreads = null,
        TimeSpan? keepAlive = null,
        KvCacheSettings kvCache = null,
        bool? repackWeights = null,
        int? parallel = null,
        TimeProvider time = null,
        DraftModelSettings draft = null,
        bool shareLookup = true,
        long? cacheRamMib = null)
    {
        var sw = Stopwatch.StartNew();
        var weights = LlmWeights.Load(entry.ModelPath);
        DraftModel draftModel = null;
        VulkanComputeBackend gpu = null; // The engine owns it, but only from the end of its constructor.
        LlmEngine engine = null;
        try
        {
            var nativeCtx = weights.Params.ContextLength > 0 ? weights.Params.ContextLength : 4096;
            var defaultCtx = Math.Min(nativeCtx, GetDefaultContextLength());
            var ctx = requestedContext switch
            {
                null => defaultCtx,
                0 => nativeCtx,
                int v when v > 0 => v,
                _ => defaultCtx
            };
            ctx = Math.Max(64, ctx);

            var defaultThreads = Math.Max(1, Environment.ProcessorCount / 2);
            var dThreads = decodeThreads.HasValue && decodeThreads.Value > 0 ? decodeThreads.Value : defaultThreads;
            var bThreads = batchThreads.HasValue && batchThreads.Value > 0 ? batchThreads.Value : Math.Max(dThreads, Environment.ProcessorCount);
            var ngl = requestedGpuLayers ?? -1;

            string gpuDiag = null;
            if (ngl != 0)
            {
                // Request full offload when ngl < 0 or ngl >= BlockCount.
                var effectiveNgl = ngl < 0 || ngl >= weights.Params.BlockCount ? -1 : ngl;
                gpu = VulkanComputeBackend.TryCreate(weights, effectiveNgl, out gpuDiag);
                // A computer without a suitable GPU is normal, but then nobody asks for GPU layers.
                if (gpu == null && (requestedGpuLayers != null || gpuDiag?.StartsWith(VulkanComputeBackend.NoMemory, StringComparison.Ordinal) == true))
                    Console.Error.WriteLine($"Warning: '{entry.Name}' runs on the CPU. {gpuDiag}");
            }
            else
            {
                gpuDiag = "CPU-only mode requested.";
            }

            var repack = repackWeights ?? GetDefaultRepack();
            draft ??= new DraftModelSettings();
            if (gpu == null) draftModel = draft.Load(entry, weights, bThreads, repack);
            else if (draft is { Enabled: true, File: not null }) Console.Error.WriteLine("The draft model is not used, because it needs a model without GPU layers (-ngl 0).");

            engine = new LlmEngine(weights, new LlmEngineOptions
            {
                MaxContextTokens = ctx,
                DecodeThreads = dThreads,
                BatchThreads = bThreads,
                GpuBackend = gpu,
                Compatibility = kvCache?.Compatibility ?? LlmCompatibility.None,
                KvCacheType = kvCache?.Type,
                RepackWeights = repack,
                ShareLookup = shareLookup,
                DraftModel = draftModel,
                MultiTokenPrediction = draft.UsesPredictionOf(entry)
            });
            sw.Stop();
            var loadNs = (long)(sw.Elapsed.TotalSeconds * 1_000_000_000.0);

            var kvNote = kvCache?.TakeVulkanNote(engine.IsGpuActive);
            if (kvNote != null)
                Console.Error.WriteLine(kvNote);

            return new LoadedModel(entry, weights, engine, ctx, dThreads, bThreads, ngl, gpuDiag, loadNs, keepAlive ?? GetDefaultKeepAlive(), ResolveParallel(parallel, engine.IsGpuActive), SequenceSlots.ResolveCacheRamBytes(cacheRamMib), time ?? TimeProvider.System)
            {
                _draftSource = draft.SourceOf(entry)
            };
        }
        catch
        {
            if (engine != null) engine.Dispose();
            else gpu?.Dispose();
            draftModel?.Dispose();
            weights.Dispose();
            throw;
        }
    }

    /// <summary>LLAMA_ARG_REPACK, as in llama.cpp: a false value keeps only the mapped GGUF weights.</summary>
    private static bool GetDefaultRepack() =>
        Environment.GetEnvironmentVariable("LLAMA_ARG_REPACK")?.Trim().ToLowerInvariant() is not ("0" or "false" or "off" or "disabled" or "no");

    /// <summary>
    /// Simultaneous generations: the option, else OLLAMA_NUM_PARALLEL or LLAMA_ARG_N_PARALLEL, else 4 on the CPU, as in llama-server. A sequence needs memory only when it is used.
    /// The GPU backend reserves the memory of each sequence, thus its default is 1.
    /// </summary>
    internal static int ResolveParallel(int? requested, bool gpu)
    {
        if (requested is > 0) return requested.Value;
        foreach (var name in new[] { "OLLAMA_NUM_PARALLEL", "LLAMA_ARG_N_PARALLEL" })
            if (int.TryParse(Environment.GetEnvironmentVariable(name), out var n) && n > 0) return n;
        return gpu ? 1 : 4;
    }

    /// <summary>Keep the model loaded until the result is disposed.</summary>
    internal ModelUse Use(bool freshlyLoaded = false)
    {
        lock (_useGate)
        {
            ObjectDisposedException.ThrowIf(_closing && _users == 0, this);
            _users++;
        }
        return new ModelUse(this, freshlyLoaded);
    }

    /// <summary>Only the first call of <see cref="Dispose"/> counts: a request that unloads the model must end its use before the end of its scope.</summary>
    public sealed record ModelUse(LoadedModel Model, bool FreshlyLoaded) : IDisposable
    {
        private int _ended;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _ended, 1) == 0) Model.EndUse();
        }
    }

    /// <summary>Called after each end of the last use. A new use can have started since then.</summary>
    internal Action Unused { get; set; }

    private void EndUse()
    {
        bool unused;
        lock (_useGate)
        {
            unused = --_users == 0;
            if (unused) _unusedSince = _time.GetUtcNow();
        }
        ReleaseIfUnused();
        if (unused) Unused?.Invoke();
    }

    /// <summary>True while at least one request uses the model, or while old KV caches are removed.</summary>
    public bool IsBusy { get { lock (_useGate) return _users > 0; } }

    /// <summary>True when the memory of the model is free.</summary>
    internal bool IsReleased => _released.Task.IsCompleted;

    /// <summary>Permit no new use, but only if nothing uses the model now. The caller must then call <see cref="DisposeWhenIdle"/>, which releases the memory without a wait.</summary>
    internal bool TryClose()
    {
        lock (_useGate) return _users == 0 && (_closing = true);
    }

    /// <summary>Reduce the idle KV caches in the background when they need too much memory.</summary>
    internal async void TrimIdleCaches()
    {
        if (!Slots.NeedsTrim) return;
        lock (_useGate)
        {
            if (_closing || _trimming) return;
            _trimming = true;
            _users++;
        }
        try
        {
            while (true)
            {
                await Scheduler.RunAsync(Slots.Trim);
                lock (_useGate)
                {
                    // A generation that ended after the trim has seen _trimming and started no other one.
                    _trimming = Slots.NeedsTrim;
                    if (!_trimming) return;
                }
            }
        }
        catch (Exception e)
        {
            lock (_useGate) _trimming = false;
            Console.Error.WriteLine("Cannot remove idle KV caches: " + e.Message);
        }
        finally { EndUse(); }
    }

    /// <summary>Wait until nothing uses the model, then release it. The caller must have ended its own use.</summary>
    public void DisposeWhenIdle() => Close(Timeout.InfiniteTimeSpan);

    /// <summary>
    /// Release the model, but never while something uses it: a forward pass that reads released weights stops the process. A pass can take longer than the caller can wait,
    /// thus the wait has a limit. After it, the end of the last use releases the model.
    /// </summary>
    public void Dispose() => Close(DisposeLimit);

    private void Close(TimeSpan limit)
    {
        lock (_useGate) _closing = true;
        ReleaseIfUnused();
        _released.Task.Wait(limit);
    }

    private void ReleaseIfUnused()
    {
        lock (_useGate)
        {
            if (!_closing || _users > 0 || _disposed) return;
            _disposed = true; // In the same lock as the test, so that no new use starts between them.
        }
        try
        {
            Slots.Dispose();
            Scheduler.Dispose();
            Engine.Dispose();
            Engine.DraftModel?.Dispose();
            Weights.Dispose();
        }
        finally { _released.SetResult(); }
    }

    private string _draftSource;

    /// <summary>False if the entry, which has the same model file, wants other drafts than the entry at the time of the load.</summary>
    internal bool HasDraftsOf(LocalModelEntry entry, DraftModelSettings draft) => _draftSource == (draft ?? new DraftModelSettings()).SourceOf(entry);

    public bool MatchesConfig(int? requestedCtx, int? requestedGpuLayers, int? requestedThreads)
    {
        if (requestedCtx.HasValue && requestedCtx.Value > 0 && requestedCtx.Value > ContextLength)
            return false;
        if (requestedGpuLayers.HasValue)
        {
            var wantGpu = requestedGpuLayers.Value != 0;
            var hadGpuRequest = RequestedGpuLayers != 0;
            if (wantGpu != hadGpuRequest)
                return false;
        }
        if (requestedThreads.HasValue && requestedThreads.Value > 0 && requestedThreads.Value != DecodeThreads)
            return false;
        return true;
    }

    /// <summary>Change the time that the model stays loaded after its last use. A request without a value keeps the value of the others, as in Ollama.</summary>
    public void SetKeepAlive(TimeSpan? keepAlive)
    {
        if (keepAlive is { } value)
            lock (_useGate) _keepAlive = value;
    }

    public static TimeSpan ParseKeepAlive(string raw, TimeSpan fallback)
    {
        if (string.IsNullOrWhiteSpace(raw)) return fallback;
        var s = raw.Trim().ToLowerInvariant();
        if (s is "-1" or "infinite" or "forever") return TimeSpan.FromMilliseconds(-1);
        if (s is "0" or "0s" or "0m") return TimeSpan.Zero;

        if (double.TryParse(s, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var secs))
            return ToKeepAlive(secs);

        // Parse Go-style duration like "5m", "30s", "2h", "1h30m", "500ms".
        double totalSec = 0;
        var i = 0;
        var parsedAny = false;
        while (i < s.Length)
        {
            var numStart = i;
            if (s[i] == '-') i++;
            while (i < s.Length && (char.IsAsciiDigit(s[i]) || s[i] == '.')) i++;
            if (i == numStart) break;
            var val = double.Parse(s[numStart..i], System.Globalization.CultureInfo.InvariantCulture);
            var unitStart = i;
            while (i < s.Length && char.IsAsciiLetter(s[i])) i++;
            var unit = s[unitStart..i];
            totalSec += unit switch
            {
                "ms" => val / 1000.0,
                "s" or "" => val,
                "m" => val * 60.0,
                "h" => val * 3600.0,
                _ => val
            };
            parsedAny = true;
        }
        if (!parsedAny) return fallback;
        return ToKeepAlive(totalSec);
    }

    /// <summary>A negative number of seconds, or one that is too large for a timer, is forever.</summary>
    internal static TimeSpan ToKeepAlive(double seconds) => seconds is >= 0 and <= int.MaxValue ? TimeSpan.FromSeconds(seconds) : Timeout.InfiniteTimeSpan;

    public static TimeSpan GetDefaultKeepAlive()
    {
        var env = Environment.GetEnvironmentVariable("OLLAMA_KEEP_ALIVE");
        return string.IsNullOrWhiteSpace(env) ? TimeSpan.FromMinutes(5) : ParseKeepAlive(env, TimeSpan.FromMinutes(5));
    }

    public static int GetDefaultContextLength()
    {
        var env = Environment.GetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH");
        return int.TryParse(env, out var v) && v >= 64 ? v : 4096;
    }
}
