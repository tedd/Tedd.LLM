// Purpose: unified pure-C# forward-pass engine supporting Llama, Qwen2, Qwen3, Qwen3.5, LFM2, and Gemma 4.
// Responsibilities: execute chunked prompt prefill, single-token decode, and lockstep multi-sequence batched decode across CPU (and optional Vulkan GPU offload).
// Design intent: exact mathematical parity with upstream llama.cpp graph builders while minimizing scratch allocations through reusable activation buffers.
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;

namespace Tedd.LLM.Model;

/// <summary>Optional GPU execution backend plugged into <see cref="LlmEngine"/> when Vulkan offload is active.</summary>
public interface ILlmGpuBackend : IDisposable
{
    int OffloadedLayerCount { get; }
    string DeviceName { get; }
    bool SupportsSequenceOffload { get; }
    int AllocateSequenceSlot(int maxContextTokens);
    void FreeSequenceSlot(int slotId);
    void CopySequenceSlot(int srcSlotId, int dstSlotId, int tokenCount);
    void RewindSequenceSlot(int slotId, int newTokenCount);
    byte[] SerializeSlot(int slotId, int prefixTokens);
    void DeserializeSlot(int slotId, byte[] snapshot, int prefixTokens);
    void DeserializeSlot(int slotId, byte[] snapshot, int prefixTokens, LlmRecurrentState recurrentState);
    void SaveRecurrentSlot(int slotId, LlmRecurrentState dst);
    void RestoreRecurrentSlot(int slotId, LlmRecurrentState src);
    void ForwardTokens(int slotId, int startPos, ReadOnlySpan<int> tokens, Span<float> outLastLogits, bool computeLogits);
    void ForwardBatchSingleToken(ReadOnlySpan<int> slotIds, ReadOnlySpan<int> positions, ReadOnlySpan<int> tokens, float[][] outLogits);
}

/// <summary>Pure-C# inference engine driving resident <see cref="LlmWeights"/> on CPU or Vulkan compute GPU.</summary>
public sealed unsafe partial class LlmEngine : IDisposable
{
    private readonly LlmWeights _weights;
    private readonly LlmHyperParams _hp;
    private readonly ILlmGpuBackend _gpu;
    private readonly int _decodeThreads;
    private readonly int _batchThreads;
    private readonly int _maxContextTokens;
    private readonly bool _exceedsSingleL3;
    private readonly KvCacheType _kvCacheType = LlmEngineOptions.DefaultKvCacheType;
    private bool _disposed;

    // Reusable CPU activation scratch buffers (grown lazily to max batch size).
    private WorkBuffer _x, _norm, _q, _k, _v, _gate, _attnOut, _proj, _ffnAct;
    private WorkBuffer _ssmQkv, _ssmConvOut, _ssmZ, _ssmAlpha, _ssmBeta;
    private float[] _batchLogits = [];
    private float[] _ropeCos = [];
    private float[] _ropeSin = [];
    private int _ropeFilledPos;
    private float[] _ropeCosSwa = [];
    private float[] _ropeSinSwa = [];
    private int _ropeFilledPosSwa;
    private WorkBuffer _pleAll, _pleTok, _pleGate, _pleProjOut;
    private WorkBuffer _bcx, _bx, _convOut;
    private LlmRecurrentState[] _saved = []; // States that the running pass must fill.
    private RecurrentLog _log; // Not null while a pass of speculative decoding with recurrent layers runs.
    private RecurrentLog _freeLog;

    public LlmWeights Weights => _weights;
    public int MaxContextTokens => _maxContextTokens;
    public bool IsGpuActive => _gpu != null && _gpu.SupportsSequenceOffload;

    /// <summary>The draft model of <see cref="LlmEngineOptions.DraftModel"/>. Null if there is none, or if the GPU backend is active.</summary>
    public DraftModel DraftModel { get; }

    /// <summary>The cost of drafts, for all decoders of this engine.</summary>
    internal DraftCost DraftCost { get; }

    /// <summary>The texts that the decoders of this engine have generated without a draft model. Null without <see cref="LlmEngineOptions.ShareLookup"/>.</summary>
    internal SharedNgrams SharedNgrams { get; } = new();

    /// <summary>KV cache element type of new sequences. The Vulkan backend always uses <see cref="Model.KvCacheType.F32"/>.</summary>
    public KvCacheType KvCacheType => IsGpuActive ? Model.KvCacheType.F32 : _kvCacheType;

    /// <summary>Device, threads or offloaded layers, and the KV cache type when it is not the default of the device.</summary>
    public string PlacementDescription => _gpu != null
        ? $"Vulkan ({_gpu.DeviceName}); GPU layers {_gpu.OffloadedLayerCount}/{_hp.BlockCount}"
        : $"CPU ({_decodeThreads}d/{_batchThreads}b threads{KvSuffix})";

    private string KvSuffix => _kvCacheType == LlmEngineOptions.DefaultKvCacheType ? "" : $", {_kvCacheType} KV";

    /// <param name="weights">The model. The caller keeps ownership.</param>
    /// <param name="maxContextTokens">Context limit of each sequence.</param>
    /// <param name="decodeThreads">CPU threads for single-token steps.</param>
    /// <param name="batchThreads">CPU threads for batches.</param>
    /// <param name="gpuBackend">Optional GPU backend.</param>
    /// <param name="repackWeights">Copy the CPU projection matrices into the layout of the decode kernels. This makes decode faster and needs private memory of about the size of the model file.</param>
    public LlmEngine(LlmWeights weights, int maxContextTokens, int decodeThreads, int batchThreads, ILlmGpuBackend gpuBackend = null, bool repackWeights = true)
    {
        _weights = weights ?? throw new ArgumentNullException(nameof(weights));
        _hp = weights.Params;
        _maxContextTokens = maxContextTokens;
        _decodeThreads = Math.Max(1, decodeThreads);
        _batchThreads = Math.Max(1, batchThreads);
        _gpu = gpuBackend;
        var l3Bytes = CpuTopology.Current.LastL3CacheBytes;
        if (l3Bytes > 0)
        {
            long totalWeightBytes = 0;
            foreach (var t in weights.File.Tensors.Values)
            {
                totalWeightBytes += t.ByteLength;
                if (totalWeightBytes > l3Bytes) { _exceedsSingleL3 = true; break; }
            }
        }
        DraftCost = new DraftCost(_decodeThreads);
        if (repackWeights && !IsGpuActive)
        {
            _ = KernelPreparation.Start(weights.File.Tensors.Values.Where(t => t.RowCount > 1).Select(t => t.Type), AddFirstMethods);
            weights.InterleaveForDecode(_decodeThreads);
        }
        _ = weights.Tokenizer; // It was built at the same time. An error in its data must appear before the first use of the engine.
    }

    /// <summary>Names the methods that the first prompt needs.</summary>
    internal void AddFirstMethods(KernelPreparation list)
    {
        list.Add(typeof(LlmEngine), nameof(RunAttentionCpu), nameof(EnsureRopeTables), nameof(ForwardCpuTokens), nameof(ComputeLogits), nameof(EnsureScratch), nameof(ForwardTokensSelectedLogits), nameof(AddProjection));
        switch (_hp.Architecture)
        {
            case LlmArchitectureKind.Qwen35:
                list.Add(typeof(LlmEngine), nameof(RunDeltaNet));
                CpuTensorOps.AddDeltaNetMethods(list);
                break;
            case LlmArchitectureKind.Lfm2:
                list.Add(typeof(LlmEngine), nameof(RunLfm2ShortConvCpu));
                CpuTensorOps.AddShortConvMethods(list);
                break;
            case LlmArchitectureKind.Gemma4:
                CpuTensorOps.AddGemmaMethods(list);
                break;
        }
    }

    /// <summary>Create an engine from <paramref name="options"/>, including the KV cache type and the compatibility preset.</summary>
    public LlmEngine(LlmWeights weights, LlmEngineOptions options)
        : this(weights, (options ?? throw new ArgumentNullException(nameof(options))).MaxContextTokens, options.DecodeThreads, options.BatchThreads, options.GpuBackend, options.RepackWeights)
    {
        _kvCacheType = options.EffectiveKvCacheType;
        if (!options.ShareLookup) SharedNgrams = null;
        if (options.MultiTokenPrediction && options.DraftModel == null && !IsGpuActive && weights.Nextn != null)
        {
            _nextn = weights.Nextn;
            NextnSearch = new DraftSearch(weights, DraftSearch.GetPassBytes(weights));
        }
        if (options.DraftModel == null) return;
        if (!ReferenceEquals(options.DraftModel.Target, weights)) throw new ArgumentException("The draft model was loaded for other weights.", nameof(options));
        if (IsGpuActive) return;
        DraftModel = options.DraftModel;
        DraftCost = new DraftCost(_decodeThreads, DraftModel.InitialStepCost);
    }

    /// <summary>Create a new empty sequence state (attached to a GPU slot if Vulkan full offload is active).</summary>
    public LlmSequenceState CreateSequence()
    {
        if (IsGpuActive)
        {
            var seq = new LlmSequenceState(_hp, _maxContextTokens, Model.KvCacheType.F32, initialCapacity: 0);
            seq.GpuSlotId = _gpu.AllocateSequenceSlot(_maxContextTokens);
            seq.OnDisposeGpuSlot = _gpu.FreeSequenceSlot;
            return seq;
        }
        return new LlmSequenceState(_hp, _maxContextTokens, _kvCacheType);
    }

    /// <summary>Fork an existing sequence state (copies KV/recurrent state on GPU or CPU).</summary>
    public LlmSequenceState ForkSequence(LlmSequenceState source) => ForkSequence(source, source.TokenCount);

    /// <summary>Copy the first <paramref name="prefixTokens"/> tokens of a sequence into a new one. Models with recurrent layers permit only a copy of all tokens.</summary>
    public LlmSequenceState ForkSequence(LlmSequenceState source, int prefixTokens)
    {
        if (IsGpuActive && source.GpuSlotId >= 0)
        {
            if (prefixTokens < 0 || prefixTokens > source.TokenCount)
                throw new ArgumentOutOfRangeException(nameof(prefixTokens));
            if (_hp.HasAnyRecurrentLayer && prefixTokens != source.TokenCount)
                throw new InvalidOperationException("Hybrid recurrent sequences have no state for a shorter prefix.");
            var fork = CreateSequence();
            _gpu.CopySequenceSlot(source.GpuSlotId, fork.GpuSlotId, prefixTokens);
            fork.TokenCount = prefixTokens;
            return fork;
        }
        return source.Fork(prefixTokens);
    }

    /// <summary>Save the current recurrent layer states of <paramref name="seq"/> (works on both CPU and GPU).</summary>
    public LlmRecurrentState SaveRecurrentState(LlmSequenceState seq)
    {
        ArgumentNullException.ThrowIfNull(seq);
        if (IsGpuActive && seq.GpuSlotId >= 0)
        {
            var saved = new LlmRecurrentState(_hp) { TokenCount = seq.TokenCount };
            _gpu.SaveRecurrentSlot(seq.GpuSlotId, saved);
            return saved;
        }
        return seq.SaveRecurrentState();
    }

    /// <summary>Copy the first tokens of a sequence, up to the position of <paramref name="saved"/>, into a new one.</summary>
    public LlmSequenceState ForkSequence(LlmSequenceState source, LlmRecurrentState saved)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (IsGpuActive && source.GpuSlotId >= 0)
        {
            CheckGpuSavedState(source, saved);
            var fork = CreateSequence();
            try
            {
                _gpu.CopySequenceSlot(source.GpuSlotId, fork.GpuSlotId, saved.TokenCount);
                _gpu.RestoreRecurrentSlot(fork.GpuSlotId, saved);
                fork.TokenCount = saved.TokenCount;
                return fork;
            }
            catch
            {
                fork.Dispose();
                throw;
            }
        }
        return source.Fork(saved);
    }

    /// <summary>Go back to the position of <paramref name="saved"/>, which must come from the same tokens.</summary>
    public void RewindSequence(LlmSequenceState seq, LlmRecurrentState saved)
    {
        ArgumentNullException.ThrowIfNull(seq);
        if (IsGpuActive && seq.GpuSlotId >= 0)
        {
            CheckGpuSavedState(seq, saved);
            _gpu.RestoreRecurrentSlot(seq.GpuSlotId, saved);
            seq.TokenCount = saved.TokenCount;
            return;
        }
        seq.Rewind(saved);
    }

    private void CheckGpuSavedState(LlmSequenceState seq, LlmRecurrentState saved)
    {
        ArgumentNullException.ThrowIfNull(saved);
        if (!ReferenceEquals(saved.Params, _hp))
            throw new ArgumentException("The recurrent state is from another model.", nameof(saved));
        if (saved.TokenCount < 0 || saved.TokenCount > seq.TokenCount)
            throw new ArgumentOutOfRangeException(nameof(saved), "The sequence has fewer tokens than the recurrent state.");
    }

    /// <summary>Rewind a sequence back to <paramref name="newTokenCount"/> tokens.</summary>
    public void RewindSequence(LlmSequenceState seq, int newTokenCount)
    {
        if (IsGpuActive && seq.GpuSlotId >= 0)
        {
            if (newTokenCount < 0 || newTokenCount > seq.TokenCount)
                throw new ArgumentOutOfRangeException(nameof(newTokenCount));
            if (newTokenCount == seq.TokenCount && newTokenCount > 0) return;
            if (_hp.HasAnyRecurrentLayer && newTokenCount > 0)
                throw new InvalidOperationException("Hybrid recurrent sequences cannot partially rewind on the GPU; use a checkpoint or reset to 0.");
            _gpu.RewindSequenceSlot(seq.GpuSlotId, newTokenCount);
            seq.TokenCount = newTokenCount;
            return;
        }
        seq.Rewind(newTokenCount);
    }

    /// <summary>Serialize all evaluated tokens of <paramref name="seq"/> into a compact FP16 RAM/disk checkpoint.</summary>
    public byte[] SerializeCheckpoint(LlmSequenceState seq)
    {
        ArgumentNullException.ThrowIfNull(seq);
        return SerializeCheckpoint(seq, seq.TokenCount);
    }

    /// <summary>Serialize a sequence prefix into a RAM checkpoint byte buffer.</summary>
    public byte[] SerializeCheckpoint(LlmSequenceState seq, int prefixTokens)
    {
        ArgumentNullException.ThrowIfNull(seq);
        if (IsGpuActive && seq.GpuSlotId >= 0)
        {
            if (prefixTokens < 0 || prefixTokens > seq.TokenCount)
                throw new ArgumentOutOfRangeException(nameof(prefixTokens));
            LlmSequenceState.CheckSnapshotLength(_hp, seq.TokenCount, prefixTokens);
            return _gpu.SerializeSlot(seq.GpuSlotId, prefixTokens);
        }
        return seq.SerializeCheckpoint(prefixTokens);
    }

    /// <summary>Restore all tokens of a RAM/disk checkpoint into a new sequence state (uploading to a GPU slot when Vulkan offload is active).</summary>
    public LlmSequenceState DeserializeCheckpoint(byte[] snapshot)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        return DeserializeCheckpoint(snapshot, LlmSequenceState.GetCheckpointTokenCount(snapshot));
    }

    /// <summary>Restore a sequence state (or its first <paramref name="prefixTokens"/> tokens) from a RAM checkpoint byte buffer.</summary>
    public LlmSequenceState DeserializeCheckpoint(byte[] snapshot, int prefixTokens)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        if (IsGpuActive)
        {
            var seq = CreateSequence();
            try
            {
                RestoreCheckpoint(seq, snapshot, prefixTokens, null);
                return seq;
            }
            catch
            {
                seq.Dispose();
                throw;
            }
        }
        return LlmSequenceState.DeserializeCheckpoint(_hp, _maxContextTokens, snapshot, prefixTokens, _kvCacheType);
    }

    /// <summary>Restore all tokens of <paramref name="snapshot"/> into an existing sequence state (uploading directly into its GPU slot when Vulkan is active).</summary>
    public void RestoreCheckpoint(LlmSequenceState seq, byte[] snapshot)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        RestoreCheckpoint(seq, snapshot, LlmSequenceState.GetCheckpointTokenCount(snapshot), null);
    }

    /// <summary>Restore the first <paramref name="prefixTokens"/> tokens of <paramref name="snapshot"/> into an existing sequence state, optionally applying a saved <paramref name="recurrentState"/>.</summary>
    public void RestoreCheckpoint(LlmSequenceState seq, byte[] snapshot, int prefixTokens, LlmRecurrentState recurrentState = null)
    {
        ArgumentNullException.ThrowIfNull(seq);
        ArgumentNullException.ThrowIfNull(snapshot);
        if (!ReferenceEquals(seq.Params, _hp))
            throw new ArgumentException("The sequence belongs to another model.", nameof(seq));
        if (IsGpuActive && seq.GpuSlotId >= 0)
        {
            _gpu.DeserializeSlot(seq.GpuSlotId, snapshot, prefixTokens, recurrentState);
            seq.TokenCount = prefixTokens;
            return;
        }
        seq.RestoreCheckpoint(snapshot, prefixTokens, recurrentState);
    }

    /// <summary>Process one or more tokens for <paramref name="seq"/>, optionally computing output logits for the final token.</summary>
    public void ForwardTokens(LlmSequenceState seq, ReadOnlySpan<int> tokens, Span<float> outLogits, bool computeLogits = true)
    {
        if (tokens.IsEmpty) return;
        if (seq.TokenCount + tokens.Length > _maxContextTokens)
            throw new InvalidOperationException($"Sequence length {seq.TokenCount + tokens.Length} exceeds context limit {_maxContextTokens}.");

        if (IsGpuActive && seq.GpuSlotId >= 0)
        {
            _gpu.ForwardTokens(seq.GpuSlotId, seq.TokenCount, tokens, outLogits, computeLogits);
            seq.TokenCount += tokens.Length;
            return;
        }

        var threads = tokens.Length > 1 ? _batchThreads : _decodeThreads;
        var mode = tokens.Length == 1 && _exceedsSingleL3 ? CpuWorkerPool.BurstMode.DramBandwidth : CpuWorkerPool.BurstMode.ComputeOrCache;
        CpuWorkerPool.Shared.BeginBurst(threads, mode);
        try { ForwardCpuTokens(seq, tokens, outLogits, computeLogits ? tokens.Length - 1 : tokens.Length, threads); }
        finally { CpuWorkerPool.Shared.EndBurst(); }
    }

    /// <summary>
    /// Process <paramref name="tokens"/> and write the logits after the last one. Logits that are not in <paramref name="selection"/> can be negative infinity: the
    /// CPU then reads only a part of the output matrix.
    /// </summary>
    public void ForwardTokensSelectedLogits(LlmSequenceState seq, ReadOnlySpan<int> tokens, Span<float> outLogits, LogitSelection selection)
    {
        if (tokens.IsEmpty) return;
        if (selection.IsAll || (IsGpuActive && seq.GpuSlotId >= 0))
        {
            ForwardTokens(seq, tokens, outLogits);
            return;
        }
        if (outLogits.Length < _hp.VocabSize)
            throw new ArgumentException($"The buffer must hold {_hp.VocabSize} logits.", nameof(outLogits));
        if (seq.TokenCount + tokens.Length > _maxContextTokens)
            throw new InvalidOperationException($"Sequence length {seq.TokenCount + tokens.Length} exceeds context limit {_maxContextTokens}.");

        var threads = tokens.Length > 1 ? _batchThreads : _decodeThreads;
        var mode = tokens.Length == 1 && _exceedsSingleL3 ? CpuWorkerPool.BurstMode.DramBandwidth : CpuWorkerPool.BurstMode.ComputeOrCache;
        CpuWorkerPool.Shared.BeginBurst(threads, mode);
        try { ForwardCpuTokens(seq, tokens, outLogits, tokens.Length - 1, threads, [selection]); }
        finally { CpuWorkerPool.Shared.EndBurst(); }
    }

    /// <summary>
    /// As <see cref="ForwardTokensSelectedLogits(LlmSequenceState, ReadOnlySpan{int}, Span{float}, LogitSelection)"/>, and return the recurrent state after each of the
    /// <paramref name="savedLengths"/>: token counts of the sequence in ascending order, from the count before the call to the count after it. The states are copied
    /// during the pass, thus they do not split it. CPU only.
    /// </summary>
    public LlmRecurrentState[] ForwardTokensAndSave(LlmSequenceState seq, ReadOnlySpan<int> tokens, Span<float> outLogits, bool computeLogits, ReadOnlySpan<int> savedLengths, LogitSelection selection = default)
    {
        if (IsGpuActive && !savedLengths.IsEmpty) throw new NotSupportedException("The recurrent state can be saved on the CPU only.");
        var saved = savedLengths.IsEmpty ? [] : new LlmRecurrentState[savedLengths.Length];
        for (var i = 0; i < saved.Length; i++)
        {
            if (savedLengths[i] < (i == 0 ? seq.TokenCount : savedLengths[i - 1]) || savedLengths[i] > seq.TokenCount + tokens.Length)
                throw new ArgumentOutOfRangeException(nameof(savedLengths), "The lengths must be in ascending order and inside the batch.");
            saved[i] = new LlmRecurrentState(_hp) { TokenCount = savedLengths[i] };
        }
        _saved = saved;
        try
        {
            if (computeLogits) ForwardTokensSelectedLogits(seq, tokens, outLogits, selection);
            else ForwardTokens(seq, tokens, outLogits, computeLogits: false);
        }
        finally { _saved = []; }
        return saved;
    }

    /// <summary>
    /// As <see cref="ForwardTokens"/>, but return only the logits of <paramref name="selected"/>, in any order. All other logits are negative infinity.
    /// An empty selection returns all logits. Use this when a grammar permits few tokens: on the CPU, the other rows of the output matrix are not computed.
    /// </summary>
    public void ForwardTokensSelectedLogits(LlmSequenceState seq, ReadOnlySpan<int> tokens, Span<float> outLogits, ReadOnlySpan<int> selected)
    {
        if (tokens.IsEmpty) return;
        if (selected.IsEmpty)
        {
            ForwardTokens(seq, tokens, outLogits);
            return;
        }
        if (outLogits.Length < _hp.VocabSize)
            throw new ArgumentException($"The buffer must hold {_hp.VocabSize} logits.", nameof(outLogits));
        if (IsGpuActive && seq.GpuSlotId >= 0)
        {
            ForwardTokens(seq, tokens, outLogits);
            var kept = System.Buffers.ArrayPool<float>.Shared.Rent(selected.Length);
            for (var i = 0; i < selected.Length; i++) kept[i] = (uint)selected[i] < (uint)_hp.VocabSize ? outLogits[selected[i]] : 0f;
            outLogits[.._hp.VocabSize].Fill(float.NegativeInfinity);
            for (var i = 0; i < selected.Length; i++)
                if ((uint)selected[i] < (uint)_hp.VocabSize) outLogits[selected[i]] = kept[i];
            System.Buffers.ArrayPool<float>.Shared.Return(kept);
            return;
        }
        ForwardTokensSelectedLogits(seq, tokens, outLogits, LogitSelection.Only(selected.ToArray()));
    }

    /// <summary>
    /// Write the most probable tokens after <paramref name="token"/>, which comes after the tokens of <paramref name="seq"/>, but is not yet a part of it. The engine must
    /// have <see cref="HasDraftModel"/>. The last draft is the one before an end-of-generation token, or before the estimated probability that the model accepts all drafts is
    /// less than <paramref name="limit"/>. If this probability is less than <paramref name="stepLimit"/>, the next draft is not calculated. If a grammar permits only a few
    /// tokens after <paramref name="token"/>, give them in <paramref name="accepted"/>. Returns the number of drafts. <paramref name="steps"/> is the number of calculated
    /// tokens, and <paramref name="expected"/> the estimated number of drafts that the model accepts. <paramref name="text"/>: the tokens of the sequence, if the draft model
    /// needs them.
    /// </summary>
    internal int Draft(LlmSequenceState seq, int token, ReadOnlySpan<int> accepted, Span<int> drafts, float limit, float stepLimit, out int steps, out float expected, ReadOnlySpan<int> text = default)
    {
        steps = 0;
        expected = 0f;
        var count = 0;
        var product = 1f;
        CpuWorkerPool.Shared.BeginBurst(_decodeThreads, _exceedsSingleL3 ? CpuWorkerPool.BurstMode.DramBandwidth : CpuWorkerPool.BurstMode.ComputeOrCache);
        try
        {
            if (drafts.IsEmpty || !(DraftModel?.Begin(seq, token, text, DraftCost) ?? BeginNextn(seq, token, drafts.Length)))
            {
                DraftCost.AddSteps(0, 0);
                return 0;
            }
            var start = Stopwatch.GetTimestamp();
            do
            {
                var permitted = count == 0 ? accepted : default;
                var draft = DraftModel != null ? DraftModel.Next(permitted, _decodeThreads, out var probability) : NextNextn(permitted, _decodeThreads, out probability);
                steps++;
                product *= DraftModel?.GetAcceptance(probability) ?? probability;
                if (!(product >= limit) || (uint)draft >= (uint)_hp.VocabSize || _weights.Tokenizer.IsEndOfGeneration(draft)) break;
                drafts[count++] = draft;
                expected += product;
            }
            while (count < drafts.Length && product >= stepLimit);
            DraftCost.AddSteps(steps, Stopwatch.GetTimestamp() - start);
            return count;
        }
        finally { CpuWorkerPool.Shared.EndBurst(); }
    }

    /// <summary>
    /// Process <paramref name="tokens"/> on the CPU and return the normalized hidden state after the last one, without logits. It is valid until the next pass of this engine.
    /// </summary>
    internal float* ForwardToHidden(LlmSequenceState seq, ReadOnlySpan<int> tokens, int threads)
    {
        ArgumentOutOfRangeException.ThrowIfZero(tokens.Length);
        CpuWorkerPool.Shared.BeginBurst(threads);
        try { ForwardCpuTokens(seq, tokens, default, tokens.Length - 1, threads); }
        finally { CpuWorkerPool.Shared.EndBurst(); }
        if (_weights.OutputSketches is { IsComplete: false } source) source.Add(tokens[^1], _norm.Pointer);
        return _norm.Pointer;
    }

    /// <summary>Longest batch of <see cref="ForwardTokensAllLogits(LlmSequenceState, ReadOnlySpan{int}, Span{float})"/>.</summary>
    public const int MaxAllLogitsTokens = PackedGemm.MinTokens - 1;

    /// <summary>
    /// Process 1 to <see cref="MaxAllLogitsTokens"/> tokens on the CPU with the decode threads and return the logits of every position in <paramref name="logits"/>
    /// ([tokens x vocabulary]). The logits and the sequence state have the same bits as one <see cref="ForwardTokens"/> call per token, but the weights are read
    /// from memory only once. This is the verification step of speculative decoding.
    /// </summary>
    public void ForwardTokensAllLogits(LlmSequenceState seq, ReadOnlySpan<int> tokens, Span<float> logits) => ForwardTokensAllLogits(seq, tokens, logits, default);

    /// <summary>The same with a <paramref name="selection"/> that applies to each position. Logits that are not in the selection can be negative infinity.</summary>
    public void ForwardTokensAllLogits(LlmSequenceState seq, ReadOnlySpan<int> tokens, Span<float> logits, LogitSelection selection)
    {
        if (tokens.IsEmpty || tokens.Length > MaxAllLogitsTokens)
            throw new ArgumentOutOfRangeException(nameof(tokens), $"The batch must have 1 to {MaxAllLogitsTokens} tokens.");
        if (logits.Length < tokens.Length * _hp.VocabSize)
            throw new ArgumentException($"The buffer must hold {tokens.Length} x {_hp.VocabSize} logits.", nameof(logits));
        if (IsGpuActive)
            throw new NotSupportedException("The logits of all positions are available on the CPU only.");
        if (seq.TokenCount + tokens.Length > _maxContextTokens)
            throw new InvalidOperationException($"Sequence length {seq.TokenCount + tokens.Length} exceeds context limit {_maxContextTokens}.");

        CpuWorkerPool.Shared.BeginBurst(_decodeThreads, _exceedsSingleL3 ? CpuWorkerPool.BurstMode.DramBandwidth : CpuWorkerPool.BurstMode.ComputeOrCache);
        try { ForwardCpuTokens(seq, tokens, logits, firstLogit: 0, _decodeThreads, [selection]); }
        finally { CpuWorkerPool.Shared.EndBurst(); }
    }

    /// <summary>
    /// One pass of speculative decoding: <see cref="ForwardTokensSelectedLogits(LlmSequenceState, ReadOnlySpan{int}, Span{float}, LogitSelection)"/> for one token, or
    /// <see cref="ForwardTokensAllLogits(LlmSequenceState, ReadOnlySpan{int}, Span{float}, LogitSelection)"/> for a token and its drafts. A model with recurrent layers needs
    /// a <paramref name="log"/> for drafts, and the caller must tell it with <see cref="RecurrentLog.Keep"/> which drafts are correct.
    /// </summary>
    internal void ForwardDrafts(LlmSequenceState seq, ReadOnlySpan<int> tokens, Span<float> logits, LogitSelection selection, RecurrentLog log)
    {
        if (log != null && log.Count + tokens.Length > RecurrentLog.Capacity)
            throw new ArgumentException($"The log has {log.Count} tokens, and the pass has {tokens.Length}.", nameof(tokens));
        _log = log;
        try
        {
            if (tokens.Length == 1) ForwardTokensSelectedLogits(seq, tokens, logits, selection);
            else ForwardTokensAllLogits(seq, tokens, logits, selection);
        }
        finally { _log = null; }
        log?.EndPass(tokens.Length);
    }

    /// <summary>Get a log for one decoder. Null if the model has no recurrent layers. Give it back with <see cref="ReturnLog"/>.</summary>
    internal RecurrentLog RentLog() => _hp.HasAnyRecurrentLayer ? Interlocked.Exchange(ref _freeLog, null) ?? new RecurrentLog(_hp) : null;

    /// <summary>
    /// Add the tokens of the log to the recurrent state of <paramref name="seq"/>, so that all other passes can use the sequence, and take the log back. A pass for another
    /// sequence can run at the same time. Thus this uses only the calling thread: with a busy worker pool, the pass would use other kernels, which have other rounding.
    /// </summary>
    internal void ReturnLog(LlmSequenceState seq, RecurrentLog log)
    {
        for (var il = 0; il < _hp.BlockCount && log.Count > 0; il++)
        {
            if (!_hp.IsRecurrentLayer[il]) continue;
            if (_hp.Architecture == LlmArchitectureKind.Qwen35)
            {
                RunDeltaNet(seq, _weights.Layers[il], log.Rows(il), log.ConvOut, null, log.Alpha(il), log.Beta(il), null, 0, threads: 1, log, []);
                continue;
            }
            fixed (float* state = seq.ConvStates[il])
                CpuTensorOps.SaveConvState(log.Rows(il), state, _hp.EmbeddingLength, _hp.ShortConvLCache, log.Count, state);
        }
        log.EndPass(1);
        Volatile.Write(ref _freeLog, log);
    }

    /// <summary>Lockstep multi-sequence decode: advance <paramref name="seqs"/> by 1 token each in one batched weight pass.</summary>
    public void ForwardBatchSingleToken(IReadOnlyList<LlmSequenceState> seqs, ReadOnlySpan<int> tokens, float[][] outLogits) => ForwardBatchSingleToken(seqs, tokens, outLogits, default);

    /// <summary>
    /// The same with one selection for each sequence, or an empty list for all logits. Logits that are not in the selection of a sequence can be negative infinity.
    /// </summary>
    public void ForwardBatchSingleToken(IReadOnlyList<LlmSequenceState> seqs, ReadOnlySpan<int> tokens, float[][] outLogits, ReadOnlySpan<LogitSelection> selections)
    {
        var count = seqs.Count;
        if (count == 0) return;
        if (!selections.IsEmpty && selections.Length != count) throw new ArgumentException("Each sequence must have one selection.", nameof(selections));
        if (count == 1)
        {
            ForwardTokensSelectedLogits(seqs[0], tokens.Slice(0, 1), outLogits[0], selections.IsEmpty ? default : selections[0]);
            return;
        }

        if (IsGpuActive)
        {
            Span<int> slots = stackalloc int[count];
            Span<int> positions = stackalloc int[count];
            for (var i = 0; i < count; i++)
            {
                if (seqs[i].TokenCount + 1 > _maxContextTokens)
                    throw new InvalidOperationException("Batch sequence exceeded context limit.");
                slots[i] = seqs[i].GpuSlotId;
                positions[i] = seqs[i].TokenCount;
            }
            _gpu.ForwardBatchSingleToken(slots, positions, tokens, outLogits);
            for (var i = 0; i < count; i++) seqs[i].TokenCount++;
            return;
        }

        // CPU batched multi-sequence decode: run shared weight MatMuls across all B sequences together!
        var mode = count < PackedGemm.MinTokens && _exceedsSingleL3 ? CpuWorkerPool.BurstMode.DramBandwidth : CpuWorkerPool.BurstMode.ComputeOrCache;
        CpuWorkerPool.Shared.BeginBurst(_batchThreads, mode);
        try { ForwardCpuBatchSingleToken(seqs, tokens, outLogits, selections); }
        finally { CpuWorkerPool.Shared.EndBurst(); }
    }

    // =========================================================================
    // CPU Forward Pass (Single-Sequence Chunked Prefill / Single-Token Decode)
    // =========================================================================

    // Writes the logits of the tokens from firstLogit to the last one. firstLogit = tokens.Length: no logits. Without a buffer for logits, the normalized hidden states of these
    // tokens stay in _norm.
    private void ForwardCpuTokens(LlmSequenceState seq, ReadOnlySpan<int> tokens, Span<float> outLogits, int firstLogit, int threads, ReadOnlySpan<LogitSelection> selections = default)
    {
        if (_nextn != null) WriteWaitingRows(seq, threads);
        var nTok = tokens.Length;
        var startPos = seq.TokenCount;
        seq.EnsureKvCapacity(startPos + nTok);
        EnsureScratch(nTok);

        var embd = _hp.EmbeddingLength;
        var isGemma4 = _hp.Architecture == LlmArchitectureKind.Gemma4;
        var embdScale = isGemma4 ? MathF.Sqrt(embd) : 1f;
        var first = 0; // The layers calculate the tokens from here.

        var xPtr = _x.Pointer;
        var normPtr = _norm.Pointer;
        var qPtr = _q.Pointer;
        var kPtr = _k.Pointer;
        var vPtr = _v.Pointer;
        var gatePtr = _gate.Pointer;
        var attnOutPtr = _attnOut.Pointer;
        var projPtr = _proj.Pointer;
        var ffnActPtr = _ffnAct.Pointer;

        // 1. Token embeddings lookup (+ sqrt(embd) scaling for Gemma 4).
        for (var t = 0; t < nTok; t++)
        {
            var tokId = tokens[t];
            var xt = xPtr + (long)t * embd;
            GgmlQuant.DequantizeRow(_weights.TokenEmbd.Type, _weights.TokenEmbd.GetRowPointer(tokId), xt, embd);
            if (isGemma4)
                CpuTensorOps.ScaleInPlace(xt, embd, embdScale);
        }

        // 2. Gemma 4 Per-Layer Embeddings (PLE): compute once up front from initial scaled embeddings.
        if (isGemma4 && _weights.PerLayerTokenEmbd != null)
            ComputeGemma4Ple(tokens, xPtr, nTok, threads);

        // 3. Transformer / Hybrid layers.
        // The last projection of each block adds its result to x, or leaves a residual to the first projection of the next block. That one also runs the RMSNorm in
        // its quantize phase. Thus these steps have no dispatch of their own.
        float* residual = null;
        for (var il = 0; il < _hp.BlockCount; il++)
        {
            // Only the logits from firstLogit leave this function. The tokens before it have no further use after the last layer that updates a KV or recurrent state.
            // Gemma 4 has layers after that one: they read the KV cache of an earlier layer.
            var firstOut = il == _hp.LastStateLayer ? firstLogit : 0;
            var layer = _weights.Layers[il];
            var attnPrologue = Prologue(xPtr, residual, layer.AttnNorm);
            residual = null;

            if (_hp.IsRecurrentLayer[il])
            {
                if (_hp.Architecture == LlmArchitectureKind.Qwen35)
                    residual = RunQwen35DeltaNetCpu(seq, layer, normPtr, projPtr, nTok, threads, attnPrologue, firstOut);
                else if (_hp.Architecture == LlmArchitectureKind.Lfm2)
                    residual = RunLfm2ShortConvCpu(seq, layer, normPtr, projPtr, nTok, threads, attnPrologue, firstOut);
            }
            else
            {
                residual = RunAttentionCpu(seq, layer, normPtr, qPtr, kPtr, vPtr, gatePtr, attnOutPtr, projPtr, startPos, nTok, threads, attnPrologue, firstOut);
            }

            if (firstOut > 0)
            {
                first = firstOut;
                nTok -= firstOut;
                startPos += firstOut;
                xPtr += (long)firstOut * embd;
                projPtr += (long)firstOut * embd;
                if (nTok == 0) break;
            }

            // Post-attention norm (Gemma 4 only; Qwen3.5's post_attention_norm is pre-FFN!)
            if (isGemma4 && layer.AttnPostNorm != null)
                CpuTensorOps.RmsNormBatch(projPtr, (float*)layer.AttnPostNorm.DataPointer, projPtr, nTok, embd, _hp.RmsNormEps, threads);

            residual = RunFfnCpu(layer, xPtr, residual, projPtr, normPtr, ffnActPtr, nTok, threads);

            if (isGemma4 && layer.FfnPostNorm != null)
                CpuTensorOps.RmsNormBatch(projPtr, (float*)layer.FfnPostNorm.DataPointer, projPtr, nTok, embd, _hp.RmsNormEps, threads);

            // The next layer adds the residual when nothing reads x before that.
            if (residual != null && (isGemma4 || layer.LayerOutputScale != null || il == _hp.BlockCount - 1))
            {
                CpuTensorOps.AddAndRmsNormBatch(xPtr, residual, null, null, nTok, embd, _hp.RmsNormEps, threads);
                residual = null;
            }

            // Gemma 4 Per-Layer Embedding residual + layer output scale
            if (isGemma4 && layer.PleInpGate != null)
                ApplyGemma4PleLayer(layer, il, xPtr, first, nTok, threads);

            if (layer.LayerOutputScale != null)
            {
                var scale = *((float*)layer.LayerOutputScale.DataPointer);
                CpuTensorOps.ScaleInPlace(xPtr, nTok * embd, scale);
            }
        }

        seq.TokenCount = startPos + nTok;

        // 4. Final norm + LM head for the requested tokens only.
        if (nTok > 0)
        {
            CpuTensorOps.RmsNormBatch(xPtr, (float*)_weights.OutputNorm.DataPointer, normPtr, nTok, embd, _hp.RmsNormEps, threads);
            if (!outLogits.IsEmpty)
                fixed (float* logitsPtr = outLogits)
                    ComputeLogits(tokens[first..], normPtr, logitsPtr, threads, selections);
        }
        if (_nextn != null) AppendNextn(seq, tokens, startPos + nTok - tokens.Length, normPtr, nTok, threads);
        else seq.KeepHidden(startPos, KeepsHidden ? new ReadOnlySpan<float>(normPtr, nTok * embd) : default);
        GC.KeepAlive(this); // Its work buffers must stay allocated until the pass is complete.
    }

    /// <summary>
    /// Output matrix and softcap for the normalized hidden states after <paramref name="tokens"/>. <paramref name="selections"/>: one for each state, one for all states,
    /// or an empty list for all logits.
    /// </summary>
    private void ComputeLogits(ReadOnlySpan<int> tokens, float* norm, float* logits, int threads, ReadOnlySpan<LogitSelection> selections)
    {
        var weight = _weights.OutputWeight;
        var softcap = _hp.FinalLogitSoftcapping;
        if (tokens.Length >= PackedGemm.MinTokens) selections = default; // The packed GEMM gives other bits than a pass for each state.
        if (AreShortLists(selections, tokens.Length))
        {
            for (var t = 0; t < tokens.Length; t++)
                CpuTensorOps.MatVecSelected(weight, norm + (long)t * _hp.EmbeddingLength, logits + (long)t * _hp.VocabSize, selections[selections.Length == 1 ? 0 : t].Tokens.Span, threads, softcap);
            return;
        }

        if (_weights.OutputSketches is { } source && OutputSketch.Accepts(selections, tokens.Length) && CpuTensorOps.HasInterleaved(weight))
        {
            var sketch = source.Sketch;
            if (sketch == null)
            {
                for (var t = 0; t < tokens.Length; t++) source.Add(tokens[t], norm + (long)t * _hp.EmbeddingLength);
            }
            else if (sketch.IsUseful())
            {
                for (var open = sketch.Run(norm, tokens.Length, logits, selections, threads, softcap); open != 0; open &= open - 1)
                {
                    var t = System.Numerics.BitOperations.TrailingZeroCount(open);
                    ComputeAllLogits(norm + (long)t * _hp.EmbeddingLength, logits + (long)t * _hp.VocabSize, 1, threads);
                }
                return;
            }
        }
        ComputeAllLogits(norm, logits, tokens.Length, threads);
    }

    /// <summary>True if each selection is a list of tokens. For more than one state, long lists return false: one pass over the complete matrix is then faster.</summary>
    private static bool AreShortLists(ReadOnlySpan<LogitSelection> selections, int states)
    {
        foreach (ref readonly var selection in selections)
            if (selection.TopCount > 0 || selection.Tokens.IsEmpty || (states > 1 && selection.Tokens.Length > OutputSketch.MaxAlways)) return false;
        return !selections.IsEmpty;
    }

    private void ComputeAllLogits(float* norm, float* logits, int count, int threads)
    {
        CpuTensorOps.MatMul(_weights.OutputWeight, norm, logits, count, threads, null, default, [_norm.Array]);
        if (_hp.FinalLogitSoftcapping > 0f)
            CpuTensorOps.SoftcapInPlace(logits, count * _hp.VocabSize, _hp.FinalLogitSoftcapping, threads);
    }

    /// <summary>x += residual, then x += FFN(RmsNorm(x)). For <paramref name="residual"/> and the result see <see cref="AddProjection"/>.</summary>
    private float* RunFfnCpu(LlmLayerWeights layer, float* xPtr, float* residual, float* projPtr, float* normPtr, float* ffnActPtr, int nTok, int threads)
    {
        var prologue = Prologue(xPtr, residual, layer.FfnNorm);
        CpuTensorOps.MatMulFusedGateUpAct(layer.FfnGate, layer.FfnUp, normPtr, ffnActPtr, nTok, _hp.Architecture == LlmArchitectureKind.Gemma4, threads, prologue, [_x.Array, _proj.Array]);
        return AddProjection(layer.FfnDown, ffnActPtr, _ffnAct.Array, xPtr, projPtr, nTok, threads);
    }

    /// <summary>
    /// The last projection of a block: x += input * W. The packed GEMM adds each result directly to x, which saves one pass through memory. Then the method returns null.
    /// Otherwise the result is in <paramref name="projPtr"/>, and the caller must add the returned residual to x. The next prologue can do this. No <paramref name="xPtr"/>:
    /// always a residual.
    /// </summary>
    private float* AddProjection(GgufTensorInfo w, float* input, Array inputArray, float* xPtr, float* projPtr, int nTok, int threads)
    {
        // Gemma 4 normalizes the projection before the addition.
        var addsDirectly = _hp.Architecture != LlmArchitectureKind.Gemma4;
        if (addsDirectly && xPtr != null && PackedGemm.TryRun([GemmProjection.From(w, xPtr) with { Adds = true }], input, checked((int)w.Ne0), nTok, threads, inputs: [inputArray])) return null;
        CpuTensorOps.MatMul(w, input, projPtr, nTok, threads, null, default, [inputArray]);
        return projPtr;
    }

    /// <summary>x += residual (if there is one), then the RMSNorm for the first projection of a block. Only that projection reads the normalized state.</summary>
    private GemmPrologue Prologue(float* xPtr, float* residual, GgufTensorInfo norm) =>
        new(xPtr, residual, (float*)norm.DataPointer, _hp.RmsNormEps) { DropsX = true };

    // Lockstep CPU multi-sequence decode: runs every linear projection as a batch-B MatMul!
    private void ForwardCpuBatchSingleToken(IReadOnlyList<LlmSequenceState> seqs, ReadOnlySpan<int> tokens, float[][] outLogits, ReadOnlySpan<LogitSelection> selections)
    {
        var bCount = seqs.Count;
        Span<int> positions = stackalloc int[bCount];
        for (var b = 0; b < bCount; b++)
        {
            positions[b] = seqs[b].TokenCount;
            seqs[b].EnsureKvCapacity(positions[b] + 1);
        }
        EnsureScratch(bCount);

        var threads = _batchThreads;
        var embd = _hp.EmbeddingLength;
        var isGemma4 = _hp.Architecture == LlmArchitectureKind.Gemma4;
        var embdScale = isGemma4 ? MathF.Sqrt(embd) : 1f;

        var xPtr = _x.Pointer;
        var normPtr = _norm.Pointer;
        var qPtr = _q.Pointer;
        var kPtr = _k.Pointer;
        var vPtr = _v.Pointer;
        var attnOutPtr = _attnOut.Pointer;
        var projPtr = _proj.Pointer;
        var ffnActPtr = _ffnAct.Pointer;

        for (var b = 0; b < bCount; b++)
        {
            var xb = xPtr + (long)b * embd;
            GgmlQuant.DequantizeRow(_weights.TokenEmbd.Type, _weights.TokenEmbd.GetRowPointer(tokens[b]), xb, embd);
            if (isGemma4) CpuTensorOps.ScaleInPlace(xb, embd, embdScale);
        }

        if (isGemma4 && _weights.PerLayerTokenEmbd != null)
            ComputeGemma4Ple(tokens, xPtr, bCount, threads);

        // The residuals are as in ForwardCpuTokens.
        float* residual = null;
        for (var il = 0; il < _hp.BlockCount; il++)
        {
            var layer = _weights.Layers[il];
            var attnPrologue = Prologue(xPtr, residual, layer.AttnNorm);
            residual = null;

            if (_hp.IsRecurrentLayer[il])
            {
                if (_hp.Architecture == LlmArchitectureKind.Qwen35)
                {
                    residual = RunQwen35DeltaNetBatchCpu(seqs, layer, normPtr, projPtr, bCount, threads, attnPrologue);
                }
                else if (_hp.Architecture == LlmArchitectureKind.Lfm2)
                {
                    attnPrologue.RunAll(normPtr, embd, bCount, threads);
                    for (var b = 0; b < bCount; b++)
                        RunLfm2ShortConvCpu(seqs[b], layer, normPtr + (long)b * embd, projPtr + (long)b * embd, 1, threads);
                    residual = projPtr;
                }
            }
            else
            {
                residual = RunAttentionBatchCpu(seqs, positions, layer, normPtr, qPtr, kPtr, vPtr, attnOutPtr, projPtr, bCount, threads, attnPrologue);
            }

            if (isGemma4 && layer.AttnPostNorm != null)
                CpuTensorOps.RmsNormBatch(projPtr, (float*)layer.AttnPostNorm.DataPointer, projPtr, bCount, embd, _hp.RmsNormEps, threads);

            residual = RunFfnCpu(layer, xPtr, residual, projPtr, normPtr, ffnActPtr, bCount, threads);

            if (isGemma4 && layer.FfnPostNorm != null)
                CpuTensorOps.RmsNormBatch(projPtr, (float*)layer.FfnPostNorm.DataPointer, projPtr, bCount, embd, _hp.RmsNormEps, threads);

            if (residual != null && (isGemma4 || layer.LayerOutputScale != null || il == _hp.BlockCount - 1))
            {
                CpuTensorOps.AddAndRmsNormBatch(xPtr, residual, null, null, bCount, embd, _hp.RmsNormEps, threads);
                residual = null;
            }

            if (isGemma4 && layer.PleInpGate != null)
                ApplyGemma4PleLayer(layer, il, xPtr, 0, bCount, threads);

            if (layer.LayerOutputScale != null)
            {
                var scale = *((float*)layer.LayerOutputScale.DataPointer);
                CpuTensorOps.ScaleInPlace(xPtr, bCount * embd, scale);
            }
        }

        for (var b = 0; b < bCount; b++)
            seqs[b].TokenCount = positions[b] + 1;
        CpuTensorOps.RmsNormBatch(xPtr, (float*)_weights.OutputNorm.DataPointer, normPtr, bCount, embd, _hp.RmsNormEps, threads);

        // Batched LM head across all B sequences using reusable _batchLogits scratch (zero LOH allocs!).
        EnsureSize(ref _batchLogits, bCount * _hp.VocabSize);
        fixed (float* flatPtr = _batchLogits)
            ComputeLogits(tokens[..bCount], normPtr, flatPtr, threads, selections);
        for (var b = 0; b < bCount; b++)
        {
            Array.Copy(_batchLogits, b * _hp.VocabSize, outLogits[b], 0, _hp.VocabSize);
            var state = new ReadOnlySpan<float>(normPtr + (long)b * embd, embd);
            if (_nextn != null) seqs[b].AddWaiting(positions[b], tokens[b], state);
            else seqs[b].KeepHidden(positions[b], KeepsHidden ? state : default);
        }
        foreach (var seq in seqs)
            if (seq.WaitingTokens.Length >= MaxWaitingRows) WriteWaitingRows(seq, threads);
        GC.KeepAlive(this); // As in ForwardCpuTokens
    }

    // Each function of a block returns the residual that the caller must add to x, or null. See AddProjection.
    private float* RunAttentionCpu(
        LlmSequenceState seq,
        LlmLayerWeights layer,
        float* normPtr,
        float* qPtr,
        float* kPtr,
        float* vPtr,
        float* gatePtr,
        float* attnOutPtr,
        float* projPtr,
        int startPos,
        int nTok,
        int threads,
        GemmPrologue prologue,
        int firstOut)
    {
        var il = layer.Index;
        var isGemma4 = _hp.Architecture == LlmArchitectureKind.Gemma4;
        var isQwen35 = _hp.Architecture == LlmArchitectureKind.Qwen35;
        var isSwa = _hp.IsSwaLayer[il];
        var nHeads = _hp.HeadCount;
        var nKvHeads = _hp.HeadCountKv(il);
        var headDim = _hp.HeadDim(il);
        var qDim = nHeads * headDim;
        var kvDim = nKvHeads * headDim;
        var hasOwnKv = _hp.HasOwnKv(il);
        var isNextn = il >= _hp.BlockCount;
        var kvLayer = isNextn ? seq.NextnKv : seq.KvLayers[_hp.EffectiveKvLayer(il)];
        var rotDim = isSwa ? _hp.RopeDimCountSwa : _hp.RopeDimCount;
        var freqBase = isSwa ? _hp.RopeFreqBaseSwa : _hp.RopeFreqBase;
        var scale = _hp.AttentionScale > 0f ? _hp.AttentionScale : 1f / MathF.Sqrt(headDim);
        var swaWindow = isSwa ? _hp.SlidingWindow : isNextn && seq.NextnStart > 0 ? startPos + nTok - seq.NextnStart : 0;

        // The last layer keeps the per-token path, because at most one token has an output there.
        var packed = firstOut == 0 && nTok >= PrefillAttention.MinTokens && PrefillAttention.Supports(nHeads, nKvHeads, headDim);

        // 1 & 2. Q, K, V projections + cached-table RoPE (single barrier & single activation quant for all own-KV attention!).
        var qNormW = layer.AttnQNorm != null ? (float*)layer.AttnQNorm.DataPointer : null;
        EnsureRopeTables(isSwa, startPos + nTok, out var cosArr, out var sinArr);
        var qgPtr = _ssmQkv.Pointer;
        fixed (float* cosPtr = cosArr)
        fixed (float* sinPtr = sinArr)
        {
            if (hasOwnKv)
            {
                var qBias = layer.AttnQBias != null ? (float*)layer.AttnQBias.DataPointer : null;
                var kBias = layer.AttnKBias != null ? (float*)layer.AttnKBias.DataPointer : null;
                var vBias = layer.AttnVBias != null ? (float*)layer.AttnVBias.DataPointer : null;

                if (isNextn && firstOut >= nTok)
                {
                    CpuTensorOps.MatMulQkv(layer.AttnK, layer.AttnV, null, normPtr, kPtr, vPtr, null, nTok, threads, kBias, vBias, null, prologue, [_x.Array, _proj.Array]);
                }
                else if (isQwen35)
                {
                    CpuTensorOps.MatMulQkv(layer.AttnQ, layer.AttnK, layer.AttnV, normPtr, qgPtr, kPtr, vPtr, nTok, threads, qBias, kBias, vBias, prologue, [_x.Array, _proj.Array]);
                    var headBytes = headDim * 4L;
                    for (var t = firstOut; t < nTok && !packed; t++)
                    {
                        var srcT = qgPtr + (long)t * (2 * qDim);
                        var qT = qPtr + (long)t * qDim;
                        var gT = gatePtr + (long)t * qDim;
                        for (var h = 0; h < nHeads; h++)
                        {
                            Buffer.MemoryCopy(srcT + (2 * h) * headDim, qT + h * headDim, headBytes, headBytes);
                            Buffer.MemoryCopy(srcT + (2 * h + 1) * headDim, gT + h * headDim, headBytes, headBytes);
                        }
                    }
                }
                else
                {
                    CpuTensorOps.MatMulQkv(layer.AttnQ, layer.AttnK, layer.AttnV, normPtr, qPtr, kPtr, vPtr, nTok, threads, qBias, kBias, vBias, prologue, [_x.Array, _proj.Array]);
                }

                if (layer.AttnV == null)
                    Buffer.MemoryCopy(kPtr, vPtr, (long)nTok * kvDim * 4, (long)nTok * kvDim * 4);
            }
            else
            {
                var qBias = layer.AttnQBias != null ? (float*)layer.AttnQBias.DataPointer : null;
                CpuTensorOps.MatMul(layer.AttnQ, normPtr, qPtr, nTok, threads, qBias, prologue, [_x.Array, _proj.Array]);
            }

            var kNormW = layer.AttnKNorm != null ? (float*)layer.AttnKNorm.DataPointer : null;
            fixed (byte* kCachePtr = &kvLayer.KData)
            fixed (byte* vCachePtr = &kvLayer.VData)
            {
                if (packed)
                {
                    PrefillAttention.Run(new PrefillAttentionArgs
                    {
                        Q = isQwen35 ? qgPtr : qPtr, GatedQ = isQwen35, K = hasOwnKv ? kPtr : null, V = vPtr, Out = attnOutPtr,
                        KCache = kCachePtr, VCache = vCachePtr, KvType = kvLayer.Type, Layout = kvLayer.Layout,
                        QNormW = qNormW, KNormW = kNormW, NormalizeV = isGemma4, Cos = cosPtr, Sin = sinPtr, RopeMode = _hp.RopeMode,
                        Tokens = nTok, StartPos = startPos, Heads = nHeads, KvHeads = nKvHeads, HeadDim = headDim, RotDim = rotDim,
                        Window = swaWindow, Eps = _hp.RmsNormEps, Scale = scale
                    }, threads, isQwen35 ? _ssmQkv.Array : _q.Array, _k.Array, _v.Array, kvLayer.KArray, kvLayer.VArray, cosArr, sinArr);
                }
                else if (hasOwnKv)
                {
                    CpuTensorOps.ApplyQkNormRopeAndStoreKv(
                        qPtr, kPtr, vPtr, kCachePtr, vCachePtr, kvLayer.Type,
                        qNormW, kNormW, isGemma4,
                        nTok, startPos, nHeads, nKvHeads, headDim, rotDim,
                        _hp.RmsNormEps, freqBase, _hp.RopeMode, null, threads,
                        cosPtr, sinPtr, kvLayer.Layout, firstOut, [_q.Array, _k.Array, _v.Array, cosArr, sinArr]);
                }
                else
                {
                    var half = rotDim / 2;
                    for (var t = 0; t < nTok; t++)
                    {
                        var qT = qPtr + (long)t * qDim;
                        if (qNormW != null)
                            for (var h = 0; h < nHeads; h++)
                                CpuTensorOps.RmsNorm(qT + h * headDim, qNormW, qT + h * headDim, headDim, _hp.RmsNormEps);
                        var ropeOff = (long)(startPos + t) * half;
                        CpuTensorOps.ApplyRoPEWithTables(qT, nHeads, headDim, half, _hp.RopeMode, cosPtr + ropeOff, sinPtr + ropeOff);
                    }
                }
            }
        }

        // The KV cache is complete. Continue only with the tokens whose output is needed.
        if (firstOut >= nTok) return null;
        if (firstOut > 0)
        {
            qPtr += (long)firstOut * qDim;
            gatePtr += (long)firstOut * qDim;
            attnOutPtr += (long)firstOut * qDim;
            projPtr += (long)firstOut * _hp.EmbeddingLength;
            startPos += firstOut;
            nTok -= firstOut;
        }

        // 3. Causal GQA/SWA Attention (single-barrier across all tokens and heads during prefill!)
        if (!packed)
        {
            fixed (byte* kCachePtr = &kvLayer.KData)
            fixed (byte* vCachePtr = &kvLayer.VData)
            {
                CpuTensorOps.GqaAttentionBatch(
                    qPtr, kCachePtr, vCachePtr, kvLayer.Type, attnOutPtr,
                    nHeads, nKvHeads, headDim, startPos, nTok, startPos + nTok, swaWindow, scale, threads, kvLayer.Layout, [kvLayer.KArray, kvLayer.VArray]);
            }
        }

        // Qwen3.5 full-attention output sigmoid gating (AVX2+FMA FastExp256!). The packed attention applies the gate itself.
        if (isQwen35 && !packed)
            CpuTensorOps.SigmoidMulInPlace(attnOutPtr, gatePtr, nTok * qDim);

        // 4. Output projection
        return AddProjection(layer.AttnO, attnOutPtr, _attnOut.Array, prologue.State + (long)firstOut * _hp.EmbeddingLength, projPtr, nTok, threads);
    }

    private float* RunAttentionBatchCpu(
        IReadOnlyList<LlmSequenceState> seqs,
        ReadOnlySpan<int> positions,
        LlmLayerWeights layer,
        float* normPtr,
        float* qPtr,
        float* kPtr,
        float* vPtr,
        float* attnOutPtr,
        float* projPtr,
        int bCount,
        int threads,
        GemmPrologue prologue)
    {
        var il = layer.Index;
        var isGemma4 = _hp.Architecture == LlmArchitectureKind.Gemma4;
        var isQwen35 = _hp.Architecture == LlmArchitectureKind.Qwen35;
        var isSwa = _hp.IsSwaLayer[il];
        var nHeads = _hp.HeadCount;
        var nKvHeads = _hp.HeadCountKv(il);
        var headDim = _hp.HeadDim(il);
        var qDim = nHeads * headDim;
        var kvDim = nKvHeads * headDim;
        var hasOwnKv = _hp.HasOwnKv(il);
        var rotDim = isSwa ? _hp.RopeDimCountSwa : _hp.RopeDimCount;
        var half = rotDim / 2;
        var scale = _hp.AttentionScale > 0f ? _hp.AttentionScale : 1f / MathF.Sqrt(headDim);
        var swaWindow = isSwa ? _hp.SlidingWindow : 0;

        var maxPos = 0;
        for (var b = 0; b < bCount; b++)
            if (positions[b] > maxPos) maxPos = positions[b];
        EnsureRopeTables(isSwa, maxPos + 1, out var cosArr, out var sinArr);

        var qBias = layer.AttnQBias != null ? (float*)layer.AttnQBias.DataPointer : null;
        var kBias = layer.AttnKBias != null ? (float*)layer.AttnKBias.DataPointer : null;
        var vBias = layer.AttnVBias != null ? (float*)layer.AttnVBias.DataPointer : null;

        var qgPtr = _ssmQkv.Pointer;
        fixed (float* cosPtr = cosArr)
        fixed (float* sinPtr = sinArr)
        fixed (int* posPtr = positions)
        {
            // Qwen3.5 projects [q | output gate] per head.
            var qOut = isQwen35 ? qgPtr : qPtr;
            if (hasOwnKv)
            {
                CpuTensorOps.MatMulQkv(layer.AttnQ, layer.AttnK, layer.AttnV, normPtr, qOut, kPtr, vPtr, bCount, threads, qBias, kBias, vBias, prologue, [_x.Array, _proj.Array]);
            }
            else
            {
                CpuTensorOps.MatMul(layer.AttnQ, normPtr, qOut, bCount, threads, qBias, prologue, [_x.Array, _proj.Array]);
            }

            const int MaxPinChunk = CpuTensorOps.MaxKvSources;
            var kCaches = stackalloc byte*[MaxPinChunk];
            var vCaches = stackalloc byte*[MaxPinChunk];
            var kvTypes = stackalloc KvCacheType[MaxPinChunk];
            var arrays = new KvArrays();
            for (var b0 = 0; b0 < bCount; b0 += MaxPinChunk)
            {
                var kRows = hasOwnKv ? kPtr + (long)b0 * kvDim : null;
                RunLockstepAttentionPinned(seqs, _hp.EffectiveKvLayer(il), b0, 0, Math.Min(MaxPinChunk, bCount - b0), new LockstepAttentionArgs
                {
                    Q = qOut + (long)b0 * (isQwen35 ? 2 * qDim : qDim), K = kRows, V = layer.AttnV == null ? kRows : vPtr + (long)b0 * kvDim,
                    Out = attnOutPtr + (long)b0 * qDim, KCaches = kCaches, VCaches = vCaches, KvTypes = kvTypes, Positions = posPtr + b0, Layout = seqs[0].KvLayers[_hp.EffectiveKvLayer(il)].Layout,
                    QNormW = layer.AttnQNorm != null ? (float*)layer.AttnQNorm.DataPointer : null,
                    KNormW = layer.AttnKNorm != null ? (float*)layer.AttnKNorm.DataPointer : null,
                    Cos = cosPtr, Sin = sinPtr, RopeMode = _hp.RopeMode, Gated = isQwen35, NormalizeV = isGemma4,
                    Heads = nHeads, KvHeads = nKvHeads, HeadDim = headDim, RotDim = rotDim, Window = swaWindow, Eps = _hp.RmsNormEps, Scale = scale
                }, threads, arrays);
            }
        }

        return AddProjection(layer.AttnO, attnOutPtr, _attnOut.Array, prologue.State, projPtr, bCount, threads);
    }

    [InlineArray(2 * CpuTensorOps.MaxKvSources)]
    private struct KvArrays
    {
        private Array _first;
    }

    // Pins the KV rows of all sequences, then runs their attention.
    private static void RunLockstepAttentionPinned(IReadOnlyList<LlmSequenceState> seqs, int kvLayer, int seqOffset, int localIdx, int count, in LockstepAttentionArgs args, int threads, Span<Array> arrays)
    {
        if (localIdx == count)
        {
            CpuTensorOps.LockstepAttention(args, count, threads, arrays[..(2 * count)]);
            return;
        }
        var kv = seqs[seqOffset + localIdx].KvLayers[kvLayer];
        arrays[2 * localIdx] = kv.KArray;
        arrays[2 * localIdx + 1] = kv.VArray;
        fixed (byte* k = &kv.KData)
        fixed (byte* v = &kv.VData)
        {
            args.KCaches[localIdx] = k;
            args.VCaches[localIdx] = v;
            args.KvTypes[localIdx] = kv.Type;
            RunLockstepAttentionPinned(seqs, kvLayer, seqOffset, localIdx + 1, count, args, threads, arrays);
        }
    }

    private float* RunQwen35DeltaNetBatchCpu(IReadOnlyList<LlmSequenceState> seqs, LlmLayerWeights layer, float* normPtr, float* projPtr, int bCount, int threads, GemmPrologue prologue)
    {
        var il = layer.Index;
        var headDim = _hp.SsmStateSize;
        var nKHeads = _hp.SsmGroupCount;
        var nVHeads = _hp.SsmTimeStepRank;
        var keyDim = headDim * nKHeads;
        var valDim = headDim * nVHeads;
        var convDim = keyDim * 2 + valDim;
        var kernel = _hp.SsmConvKernel;

        var convWeight = (float*)layer.SsmConv1d.DataPointer;
        var ssmA = (float*)layer.SsmA.DataPointer;
        var ssmDtBias = (float*)layer.SsmDtBias.DataPointer;
        var ssmNormW = (float*)layer.SsmNorm.DataPointer;

        var qkvPtr = _ssmQkv.Pointer;
        var convOutPtr = _ssmConvOut.Pointer;
        var zPtr = _ssmZ.Pointer;
        var alphaPtr = _ssmAlpha.Pointer;
        var betaPtr = _ssmBeta.Pointer;
        var attnOutPtr = _attnOut.Pointer;

        // Share all 4 input projections across B sequences in ONE batched MatMul4!
        CpuTensorOps.MatMul4(
            layer.SsmQkv, layer.SsmGate, layer.SsmAlpha, layer.SsmBeta,
            normPtr, qkvPtr, zPtr, alphaPtr, betaPtr, bCount, threads, prologue, [_x.Array, _proj.Array]);

        var fused = CpuTensorOps.FusesDeltaNetConv(nKHeads, nVHeads, headDim, kernel);
        if (fused)
        {
            const int MaxPinChunk = 32;
            var states = stackalloc CpuTensorOps.DeltaNetState[MaxPinChunk];
            for (var b0 = 0; b0 < bCount; b0 += MaxPinChunk)
            {
                RunDeltaNetMultiSeqPinned(seqs, il, b0, 0, Math.Min(MaxPinChunk, bCount - b0), states,
                    qkvPtr + (long)b0 * convDim, convWeight, zPtr + (long)b0 * valDim, alphaPtr + (long)b0 * nVHeads, betaPtr + (long)b0 * nVHeads,
                    ssmA, ssmDtBias, ssmNormW, attnOutPtr + (long)b0 * valDim, nKHeads, nVHeads, headDim, threads);
            }
        }

        for (var b = 0; b < bCount && !fused; b++)
        {
            fixed (float* convStatePtr = seqs[b].ConvStates[il])
            fixed (float* ssmStatePtr = seqs[b].SsmStates[il])
            {
                CpuTensorOps.ConvGatedDeltaNetAndNormBatch(
                    qkvPtr + (long)b * convDim, convStatePtr, convWeight, convOutPtr, kernel, zPtr + (long)b * valDim,
                    alphaPtr + (long)b * nVHeads, betaPtr + (long)b * nVHeads,
                    ssmA, ssmDtBias, ssmNormW, ssmStatePtr, attnOutPtr + (long)b * valDim,
                    nKHeads, nVHeads, headDim, 1, _hp.RmsNormEps, threads);
            }
        }

        // Share output projection across all B sequences in ONE batched MatMul!
        return AddProjection(layer.SsmOut, attnOutPtr, _attnOut.Array, prologue.State, projPtr, bCount, threads);
    }

    // Pins the recurrent states of all sequences, then runs their heads in one dispatch.
    private void RunDeltaNetMultiSeqPinned(
        IReadOnlyList<LlmSequenceState> seqs, int il, int seqOffset, int localIdx, int count, CpuTensorOps.DeltaNetState* states,
        float* qkvPtr, float* convWeight, float* zPtr, float* alphaPtr, float* betaPtr, float* ssmA, float* ssmDtBias, float* ssmNormW, float* attnOutPtr,
        int nKHeads, int nVHeads, int headDim, int threads)
    {
        if (localIdx == count)
        {
            CpuTensorOps.ConvGatedDeltaNetAndNormMultiSeq(
                qkvPtr, convWeight, zPtr, alphaPtr, betaPtr, ssmA, ssmDtBias, ssmNormW, states, attnOutPtr,
                nKHeads, nVHeads, headDim, count, _hp.RmsNormEps, threads);
            return;
        }
        fixed (float* conv = seqs[seqOffset + localIdx].ConvStates[il])
        fixed (float* ssm = seqs[seqOffset + localIdx].SsmStates[il])
        {
            states[localIdx].Conv = conv;
            states[localIdx].Ssm = ssm;
            RunDeltaNetMultiSeqPinned(seqs, il, seqOffset, localIdx + 1, count, states,
                qkvPtr, convWeight, zPtr, alphaPtr, betaPtr, ssmA, ssmDtBias, ssmNormW, attnOutPtr, nKHeads, nVHeads, headDim, threads);
        }
    }

    private void EnsureRopeTables(bool isSwa, int requiredPositions, out float[] cosArr, out float[] sinArr)
    {
        var rotDim = isSwa ? _hp.RopeDimCountSwa : _hp.RopeDimCount;
        var half = rotDim / 2;
        ref var cos = ref (isSwa ? ref _ropeCosSwa : ref _ropeCos);
        ref var sin = ref (isSwa ? ref _ropeSinSwa : ref _ropeSin);
        ref var filled = ref (isSwa ? ref _ropeFilledPosSwa : ref _ropeFilledPos);

        if (requiredPositions <= filled)
        {
            cosArr = cos;
            sinArr = sin;
            return;
        }

        var neededLen = requiredPositions * half;
        if (cos.Length < neededLen)
        {
            var newPosCap = Math.Max(256, Math.Max(requiredPositions, cos.Length == 0 ? 256 : (cos.Length / half) * 2));
            newPosCap = Math.Min(Math.Max(requiredPositions, newPosCap), Math.Max(requiredPositions, _maxContextTokens));
            var newCos = new float[newPosCap * half];
            var newSin = new float[newPosCap * half];
            if (filled > 0)
            {
                Array.Copy(cos, newCos, filled * half);
                Array.Copy(sin, newSin, filled * half);
            }
            cos = newCos;
            sin = newSin;
        }

        var freqBase = isSwa ? _hp.RopeFreqBaseSwa : _hp.RopeFreqBase;
        var thetaScale = MathF.Pow(freqBase, -2f / rotDim);
        var divisors = isSwa ? null : _hp.RopeFrequencyDivisors;

        float* invFreqs = stackalloc float[half];
        var inv = 1.0f;
        for (var i = 0; i < half; i++)
        {
            invFreqs[i] = divisors != null ? inv / divisors[i] : inv;
            inv *= thetaScale;
        }

        for (var pos = filled; pos < requiredPositions; pos++)
        {
            var theta = (float)pos;
            var rowOff = pos * half;
            for (var i = 0; i < half; i++)
                (sin[rowOff + i], cos[rowOff + i]) = MathF.SinCos(theta * invFreqs[i]);
        }
        filled = requiredPositions;
        cosArr = cos;
        sinArr = sin;
    }

    private float* RunQwen35DeltaNetCpu(LlmSequenceState seq, LlmLayerWeights layer, float* normPtr, float* projPtr, int nTok, int threads, GemmPrologue prologue, int firstOut)
    {
        var il = layer.Index;
        var valDim = _hp.SsmStateSize * _hp.SsmTimeStepRank;
        var convDim = _hp.SsmStateSize * _hp.SsmGroupCount * 2 + valDim;
        var attnOutPtr = _attnOut.Pointer;

        // With a log, the new rows follow after the known ones.
        var known = _log?.Count ?? 0;
        var qkvPtr = _log != null ? _log.Rows(il) : _ssmQkv.Pointer;
        var alphaPtr = _log != null ? _log.Alpha(il) : _ssmAlpha.Pointer;
        var betaPtr = _log != null ? _log.Beta(il) : _ssmBeta.Pointer;

        // Fused single-barrier 4-projection MatMul (quantizes normPtr ONCE instead of 4x!)
        CpuTensorOps.MatMul4(
            layer.SsmQkv, layer.SsmGate, layer.SsmAlpha, layer.SsmBeta,
            normPtr, qkvPtr + (long)known * convDim, _ssmZ.Pointer, alphaPtr + known * _hp.SsmTimeStepRank, betaPtr + known * _hp.SsmTimeStepRank,
            nTok, threads, prologue, [_x.Array, _proj.Array]);
        RunDeltaNet(seq, layer, qkvPtr, _log != null ? _log.ConvOut : _ssmConvOut.Pointer, _ssmZ.Pointer, alphaPtr, betaPtr, attnOutPtr, nTok, threads, _log, _saved);

        if (firstOut >= nTok) return null;
        var firstX = (long)firstOut * _hp.EmbeddingLength;
        return AddProjection(layer.SsmOut, attnOutPtr + (long)firstOut * valDim, _attnOut.Array, prologue.State + firstX, projPtr + firstX, nTok - firstOut, threads);
    }

    // The tokens of the log, and nTok new ones. The rows of qkv, alpha and beta have both, z and attnOut only the new tokens. ReturnLog calls this beside a pass, thus it
    // must not use the fields of the running pass.
    private void RunDeltaNet(
        LlmSequenceState seq, LlmLayerWeights layer, float* qkv, float* convOut, float* z, float* alpha, float* beta, float* attnOut, int nTok, int threads, RecurrentLog log,
        LlmRecurrentState[] saved)
    {
        var il = layer.Index;
        var headDim = _hp.SsmStateSize;
        var nVHeads = _hp.SsmTimeStepRank;
        var known = log?.Count ?? 0;
        var knownOut = (long)known * nVHeads * headDim;
        var hasDrafts = log != null && nTok > 1;

        // Single-barrier head-parallel causal Conv1D + SiLU, L2Norm, L1-resident row-outer Gated DeltaNet, and AVX2 Gated RMSNorm!
        var savePoints = stackalloc RecurrentSavePoint[saved.Length];
        for (var i = 0; i < saved.Length; i++)
        {
            savePoints[i] = new RecurrentSavePoint
            {
                Token = saved[i].TokenCount - seq.TokenCount,
                Conv = (float*)Marshal.UnsafeAddrOfPinnedArrayElement(saved[i].Conv[il], 0),
                Ssm = (float*)Marshal.UnsafeAddrOfPinnedArrayElement(saved[i].Ssm[il], 0)
            };
        }
        fixed (float* oldConv = seq.ConvStates[il], oldSsm = seq.SsmStates[il])
        fixed (float* conv = hasDrafts ? log.Next.Conv[il] : seq.ConvStates[il], ssm = hasDrafts ? log.Next.Ssm[il] : seq.SsmStates[il])
        {
            CpuTensorOps.ConvGatedDeltaNetAndNormBatch(
                qkv, conv, (float*)layer.SsmConv1d.DataPointer, convOut, _hp.SsmConvKernel, z - knownOut, alpha, beta,
                (float*)layer.SsmA.DataPointer, (float*)layer.SsmDtBias.DataPointer, (float*)layer.SsmNorm.DataPointer, ssm, attnOut - knownOut,
                _hp.SsmGroupCount, nVHeads, headDim, known + nTok, _hp.RmsNormEps, threads, savePoints, saved.Length,
                [_ssmQkv.Array, _ssmConvOut.Array, _ssmZ.Array, _ssmAlpha.Array, _ssmBeta.Array, log?.Array ?? [], seq.ConvStates[il], seq.SsmStates[il]],
                oldConv, oldSsm, known);
        }
    }

    private float* RunLfm2ShortConvCpu(LlmSequenceState seq, LlmLayerWeights layer, float* normPtr, float* projPtr, int nTok, int threads, GemmPrologue prologue = default, int firstOut = 0)
    {
        var il = layer.Index;
        var embd = _hp.EmbeddingLength;
        var kernel = _hp.ShortConvLCache;
        var convWeight = (float*)layer.ShortConvConv.DataPointer;

        var bcxPtr = _bcx.Pointer;
        var bxPtr = _bx.Pointer;
        var convOutPtr = _convOut.Pointer;
        fixed (float* oldStatePtr = seq.ConvStates[il], convStatePtr = _log != null && nTok > 1 ? _log.Next.Conv[il] : seq.ConvStates[il])
        {
            CpuTensorOps.MatMul(layer.ShortConvInProj, normPtr, bcxPtr, nTok, threads, null, prologue, [_x.Array, _proj.Array, _norm.Array]);

            if (_log != null) CpuTensorOps.SaveConvState(_log.Rows(il), oldStatePtr, embd, kernel, _log.Count, convStatePtr);
            var save = 0;
            for (var t = 0; t <= nTok; t++)
            {
                for (; save < _saved.Length && _saved[save].TokenCount == seq.TokenCount + t; save++) seq.ConvStates[il].CopyTo(_saved[save].Conv[il], 0);
                if (t == nTok) break;
                var bcxT = bcxPtr + (long)t * (3 * embd);
                var bT = bcxT;
                var cT = bcxT + embd;
                var xT = bcxT + 2 * embd;
                if (_log != null) bxPtr = _log.Rows(il) + (long)(_log.Count + t) * embd;
                for (var i = 0; i < embd; i++) bxPtr[i] = bT[i] * xT[i];

                var outT = convOutPtr + (long)t * embd;
                CpuTensorOps.CausalConv1DStep(bxPtr, convStatePtr, convWeight, outT, embd, kernel, applySilu: false);
                CpuTensorOps.MulInPlace(outT, cT, embd);
            }

        }
        if (firstOut >= nTok) return null;
        var firstX = (long)firstOut * embd;
        return AddProjection(layer.ShortConvOutProj, convOutPtr + firstX, _convOut.Array, prologue.State == null ? null : prologue.State + firstX, projPtr + firstX, nTok - firstOut, threads);
    }

    private void ComputeGemma4Ple(ReadOnlySpan<int> tokens, float* scaledEmbPtr, int nTok, int threads)
    {
        var pleDim = _hp.EmbeddingLengthPerLayer;
        var nLayers = _hp.BlockCount;
        var totalPlePerTok = nLayers * pleDim;
        var tokScale = MathF.Sqrt(pleDim) / MathF.Sqrt(2.0f);
        var invSqrt2 = 1f / MathF.Sqrt(2.0f);
        var projEps = _hp.RmsNormEps * _hp.EmbeddingLength;
        var projNormW = (float*)_weights.PerLayerProjNorm.DataPointer;

        var pleAllPtr = _pleAll.Pointer;
        var pleTokPtr = _pleTok.Pointer;

        // Model projection: per_layer_model_proj * scaledEmbPtr -> [nTok, nLayers * pleDim]
        CpuTensorOps.MatMul(_weights.PerLayerModelProj, scaledEmbPtr, pleAllPtr, nTok, threads, null, default, [_x.Array]);

        for (var t = 0; t < nTok; t++)
        {
            GgmlQuant.DequantizeRow(_weights.PerLayerTokenEmbd.Type, _weights.PerLayerTokenEmbd.GetRowPointer(tokens[t]), pleTokPtr, totalPlePerTok);
            CpuTensorOps.ScaleInPlace(pleTokPtr, totalPlePerTok, tokScale);

            var projT = pleAllPtr + (long)t * totalPlePerTok;
            for (var il = 0; il < nLayers; il++)
            {
                var pSlice = projT + il * pleDim;
                var tSlice = pleTokPtr + il * pleDim;
                CpuTensorOps.RmsNorm(pSlice, projNormW, pSlice, pleDim, projEps);
                CpuTensorOps.ScaleInPlace(pSlice, pleDim, invSqrt2);
                CpuTensorOps.AddInPlace(pSlice, tSlice, pleDim);
            }
        }
    }

    // first: index in the batch of the first token in xPtr.
    private void ApplyGemma4PleLayer(LlmLayerWeights layer, int il, float* xPtr, int first, int nTok, int threads)
    {
        var embd = _hp.EmbeddingLength;
        var pleDim = _hp.EmbeddingLengthPerLayer;
        var totalPlePerTok = _hp.BlockCount * pleDim;
        var postNormW = (float*)layer.PlePostNorm.DataPointer;

        var pleAllPtr = _pleAll.Pointer + (long)first * totalPlePerTok;
        var pleGatePtr = _pleGate.Pointer;
        var pleProjOutPtr = _pleProjOut.Pointer;

        CpuTensorOps.MatMul(layer.PleInpGate, xPtr, pleGatePtr, nTok, threads, null, default, [_x.Array]);
        CpuTensorOps.GeluInPlace(pleGatePtr, nTok * pleDim);

        for (var t = 0; t < nTok; t++)
        {
            var gSlice = pleGatePtr + (long)t * pleDim;
            var pleSlice = pleAllPtr + (long)t * totalPlePerTok + il * pleDim;
            CpuTensorOps.MulInPlace(gSlice, pleSlice, pleDim);
        }

        CpuTensorOps.MatMul(layer.PleProj, pleGatePtr, pleProjOutPtr, nTok, threads, null, default, [_pleGate.Array]);
        for (var t = 0; t < nTok; t++)
            CpuTensorOps.RmsNorm(pleProjOutPtr + (long)t * embd, postNormW, pleProjOutPtr + (long)t * embd, embd, _hp.RmsNormEps);

        CpuTensorOps.AddInPlace(xPtr, pleProjOutPtr, nTok * embd);
    }

    private void EnsureScratch(int nTok)
    {
        var embd = _hp.EmbeddingLength;
        var maxHeadDim = Math.Max(_hp.KeyLength, _hp.KeyLengthSwa);
        var maxQDim = _hp.HeadCount * maxHeadDim;
        var maxKvHeads = 1;
        var blocks = _hp.BlockCount + (_nextn != null ? 1 : 0);
        for (var i = 0; i < blocks; i++) maxKvHeads = Math.Max(maxKvHeads, _hp.HeadCountKv(i));
        var maxKvDim = maxKvHeads * maxHeadDim;
        var maxFf = 0;
        for (var i = 0; i < blocks; i++) maxFf = Math.Max(maxFf, _hp.FeedForwardLength(i));

        WorkBuffer.Ensure(ref _x, nTok * embd);
        WorkBuffer.Ensure(ref _norm, nTok * embd);
        WorkBuffer.Ensure(ref _q, nTok * maxQDim);
        WorkBuffer.Ensure(ref _k, nTok * maxKvDim);
        WorkBuffer.Ensure(ref _v, nTok * maxKvDim);
        WorkBuffer.Ensure(ref _proj, nTok * embd);
        WorkBuffer.Ensure(ref _ffnAct, nTok * maxFf);

        var attnDim = maxQDim;
        if (_hp.Architecture == LlmArchitectureKind.Qwen35)
        {
            var keyDim = _hp.SsmStateSize * _hp.SsmGroupCount;
            var valDim = _hp.SsmStateSize * _hp.SsmTimeStepRank;
            var convDim = keyDim * 2 + valDim;
            attnDim = Math.Max(attnDim, valDim);
            WorkBuffer.Ensure(ref _ssmQkv, nTok * Math.Max(convDim, 2 * maxQDim));
            WorkBuffer.Ensure(ref _gate, nTok * maxQDim);
            if (!CpuTensorOps.FusesDeltaNetConv(_hp.SsmGroupCount, _hp.SsmTimeStepRank, _hp.SsmStateSize, _hp.SsmConvKernel))
                WorkBuffer.Ensure(ref _ssmConvOut, nTok * convDim);
            WorkBuffer.Ensure(ref _ssmZ, nTok * valDim);
            WorkBuffer.Ensure(ref _ssmAlpha, nTok * _hp.SsmTimeStepRank);
            WorkBuffer.Ensure(ref _ssmBeta, nTok * _hp.SsmTimeStepRank);
        }
        WorkBuffer.Ensure(ref _attnOut, nTok * attnDim);

        if (_hp.Architecture == LlmArchitectureKind.Lfm2)
        {
            WorkBuffer.Ensure(ref _bcx, nTok * 3 * embd);
            WorkBuffer.Ensure(ref _bx, embd);
            WorkBuffer.Ensure(ref _convOut, nTok * embd);
        }

        if (_hp.Architecture == LlmArchitectureKind.Gemma4 && _hp.EmbeddingLengthPerLayer > 0)
        {
            var pleTotal = _hp.BlockCount * _hp.EmbeddingLengthPerLayer;
            WorkBuffer.Ensure(ref _pleAll, nTok * pleTotal);
            WorkBuffer.Ensure(ref _pleTok, pleTotal);
            WorkBuffer.Ensure(ref _pleGate, nTok * _hp.EmbeddingLengthPerLayer);
            WorkBuffer.Ensure(ref _pleProjOut, nTok * embd);
        }
    }

    private static void EnsureSize(ref float[] arr, int required)
    {
        if (arr.Length < required) arr = new float[required];
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _gpu?.Dispose();
    }
}
