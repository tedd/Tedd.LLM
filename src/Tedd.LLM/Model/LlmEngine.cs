// Purpose: unified pure-C# forward-pass engine supporting Llama, Qwen2, Qwen3, Qwen3.5, LFM2, and Gemma 4.
// Responsibilities: execute chunked prompt prefill, single-token decode, and lockstep multi-sequence batched decode across CPU (and optional Vulkan GPU offload).
// Design intent: exact mathematical parity with upstream llama.cpp graph builders while minimizing scratch allocations through reusable activation buffers.
using System.Runtime.CompilerServices;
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
    void ForwardTokens(int slotId, int startPos, ReadOnlySpan<int> tokens, Span<float> outLastLogits, bool computeLogits);
    void ForwardBatchSingleToken(ReadOnlySpan<int> slotIds, ReadOnlySpan<int> positions, ReadOnlySpan<int> tokens, float[][] outLogits);
}

/// <summary>Pure-C# inference engine driving resident <see cref="LlmWeights"/> on CPU or Vulkan compute GPU.</summary>
public sealed unsafe class LlmEngine : IDisposable
{
    private readonly LlmWeights _weights;
    private readonly LlmHyperParams _hp;
    private readonly ILlmGpuBackend _gpu;
    private readonly int _decodeThreads;
    private readonly int _batchThreads;
    private readonly int _maxContextTokens;
    private readonly KvCacheType _kvCacheType;
    private bool _disposed;

    // Reusable CPU activation scratch buffers (grown lazily to max batch size).
    private float[] _x = [];
    private float[] _norm = [];
    private float[] _q = [];
    private float[] _k = [];
    private float[] _v = [];
    private float[] _gate = [];
    private float[] _attnOut = [];
    private float[] _proj = [];
    private float[] _ffnGate = [];
    private float[] _ffnUp = [];
    private float[] _ffnAct = [];
    private float[] _ssmQkv = [];
    private float[] _ssmConvOut = [];
    private float[] _ssmZ = [];
    private float[] _ssmAlpha = [];
    private float[] _ssmBeta = [];
    private float[] _batchLogits = [];
    private float[] _ropeCos = [];
    private float[] _ropeSin = [];
    private int _ropeFilledPos;
    private float[] _ropeCosSwa = [];
    private float[] _ropeSinSwa = [];
    private int _ropeFilledPosSwa;
    private float[] _pleAll = [];
    private float[] _pleTok = [];
    private float[] _pleGate = [];
    private float[] _pleProjOut = [];
    private float[] _bcx = [];
    private float[] _bx = [];
    private float[] _convOut = [];
    private LlmRecurrentState[] _saved = []; // States that the running pass must fill.

    public LlmWeights Weights => _weights;
    public int MaxContextTokens => _maxContextTokens;
    public bool IsGpuActive => _gpu != null && _gpu.SupportsSequenceOffload;

    /// <summary>KV cache element type of new sequences. The Vulkan backend always uses <see cref="Model.KvCacheType.F32"/>.</summary>
    public KvCacheType KvCacheType => IsGpuActive ? Model.KvCacheType.F32 : _kvCacheType;

    /// <summary>Device, threads or offloaded layers, and the KV cache type when it is not the default.</summary>
    public string PlacementDescription => _gpu != null
        ? $"Vulkan ({_gpu.DeviceName}); GPU layers {_gpu.OffloadedLayerCount}/{_hp.BlockCount}{KvSuffix}"
        : $"CPU ({_decodeThreads}d/{_batchThreads}b threads{KvSuffix})";

    private string KvSuffix => KvCacheType == Model.KvCacheType.F16 ? ", F16 KV" : "";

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
        if (repackWeights && !IsGpuActive)
            weights.InterleaveForDecode(_decodeThreads);
    }

    /// <summary>Create an engine from <paramref name="options"/>, including the KV cache type and the compatibility preset.</summary>
    public LlmEngine(LlmWeights weights, LlmEngineOptions options)
        : this(weights, (options ?? throw new ArgumentNullException(nameof(options))).MaxContextTokens, options.DecodeThreads, options.BatchThreads, options.GpuBackend, options.RepackWeights)
    {
        _kvCacheType = options.EffectiveKvCacheType;
    }

    /// <summary>Create a new empty sequence state (attached to a GPU slot if Vulkan full offload is active).</summary>
    public LlmSequenceState CreateSequence()
    {
        if (IsGpuActive)
        {
            var seq = new LlmSequenceState(_hp, _maxContextTokens, initialCapacity: 0);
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

    /// <summary>Copy the first tokens of a sequence, up to the position of <paramref name="saved"/>, into a new one.</summary>
    public LlmSequenceState ForkSequence(LlmSequenceState source, LlmRecurrentState saved) => source.Fork(saved);

    /// <summary>Go back to the position of <paramref name="saved"/>, which must come from the same tokens.</summary>
    public void RewindSequence(LlmSequenceState seq, LlmRecurrentState saved) => seq.Rewind(saved);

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

    /// <summary>Serialize a sequence prefix into a RAM checkpoint byte buffer.</summary>
    public byte[] SerializeCheckpoint(LlmSequenceState seq, int prefixTokens)
    {
        if (IsGpuActive && seq.GpuSlotId >= 0)
        {
            LlmSequenceState.CheckSnapshotLength(_hp, seq.TokenCount, prefixTokens);
            return _gpu.SerializeSlot(seq.GpuSlotId, prefixTokens);
        }
        return seq.SerializeCheckpoint(prefixTokens);
    }

    /// <summary>Restore a sequence state from a RAM checkpoint byte buffer.</summary>
    public LlmSequenceState DeserializeCheckpoint(byte[] snapshot, int prefixTokens)
    {
        if (IsGpuActive)
        {
            var seq = CreateSequence();
            try { _gpu.DeserializeSlot(seq.GpuSlotId, snapshot, prefixTokens); }
            catch
            {
                seq.Dispose();
                throw;
            }
            seq.TokenCount = prefixTokens;
            return seq;
        }
        return LlmSequenceState.DeserializeCheckpoint(_hp, _maxContextTokens, snapshot, _kvCacheType);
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
        CpuWorkerPool.Shared.BeginBurst(threads);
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
        CpuWorkerPool.Shared.BeginBurst(threads);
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

        CpuWorkerPool.Shared.BeginBurst(_decodeThreads);
        try { ForwardCpuTokens(seq, tokens, logits, firstLogit: 0, _decodeThreads, [selection]); }
        finally { CpuWorkerPool.Shared.EndBurst(); }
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
        CpuWorkerPool.Shared.BeginBurst(_batchThreads);
        try { ForwardCpuBatchSingleToken(seqs, tokens, outLogits, selections); }
        finally { CpuWorkerPool.Shared.EndBurst(); }
    }

    // =========================================================================
    // CPU Forward Pass (Single-Sequence Chunked Prefill / Single-Token Decode)
    // =========================================================================

    // Writes the logits of the tokens from firstLogit to the last one. firstLogit = tokens.Length: no logits.
    private void ForwardCpuTokens(LlmSequenceState seq, ReadOnlySpan<int> tokens, Span<float> outLogits, int firstLogit, int threads, ReadOnlySpan<LogitSelection> selections = default)
    {
        var nTok = tokens.Length;
        var startPos = seq.TokenCount;
        seq.EnsureKvCapacity(startPos + nTok);
        EnsureScratch(nTok);

        var embd = _hp.EmbeddingLength;
        var isGemma4 = _hp.Architecture == LlmArchitectureKind.Gemma4;
        var embdScale = isGemma4 ? MathF.Sqrt(embd) : 1f;

        fixed (float* xPtr = _x)
        fixed (float* normPtr = _norm)
        fixed (float* qPtr = _q)
        fixed (float* kPtr = _k)
        fixed (float* vPtr = _v)
        fixed (float* gatePtr = _gate)
        fixed (float* attnOutPtr = _attnOut)
        fixed (float* projPtr = _proj)
        fixed (float* ffnGatePtr = _ffnGate)
        fixed (float* ffnUpPtr = _ffnUp)
        fixed (float* ffnActPtr = _ffnAct)
        {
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
            // The first projection of each block runs the residual add and the RMSNorm in its quantize phase, so these steps have no dispatch of their own.
            float* pendingResidual = null;
            for (var il = 0; il < _hp.BlockCount; il++)
            {
                var layer = _weights.Layers[il];
                var attnPrologue = new GemmPrologue(xPtr, pendingResidual, (float*)layer.AttnNorm.DataPointer, _hp.RmsNormEps);
                pendingResidual = null;

                // Only the logits from firstLogit leave this function. After the last layer has updated its KV or recurrent state,
                // the tokens before firstLogit have no further use.
                var firstOut = il == _hp.BlockCount - 1 && !isGemma4 ? firstLogit : 0;

                if (_hp.IsRecurrentLayer[il])
                {
                    if (_hp.Architecture == LlmArchitectureKind.Qwen35)
                        RunQwen35DeltaNetCpu(seq, layer, normPtr, projPtr, nTok, threads, attnPrologue, firstOut);
                    else if (_hp.Architecture == LlmArchitectureKind.Lfm2)
                        RunLfm2ShortConvCpu(seq, layer, normPtr, projPtr, nTok, threads, attnPrologue, firstOut);
                }
                else
                {
                    RunAttentionCpu(seq, layer, normPtr, qPtr, kPtr, vPtr, gatePtr, attnOutPtr, projPtr, startPos, nTok, threads, attnPrologue, firstOut);
                }

                if (firstOut > 0)
                {
                    if (firstOut < nTok)
                    {
                        var off = (long)firstOut * embd;
                        RunFfnCpu(layer, xPtr + off, projPtr + off, normPtr, ffnActPtr, nTok - firstOut, threads);
                        CpuTensorOps.AddInPlace(xPtr + off, projPtr + off, (nTok - firstOut) * embd);
                        if (layer.LayerOutputScale != null)
                            CpuTensorOps.ScaleInPlace(xPtr + off, (nTok - firstOut) * embd, *(float*)layer.LayerOutputScale.DataPointer);
                    }
                    break;
                }

                // Post-attention norm (Gemma 4 only; Qwen3.5's post_attention_norm is pre-FFN!)
                if (isGemma4 && layer.AttnPostNorm != null)
                    CpuTensorOps.RmsNormBatch(projPtr, (float*)layer.AttnPostNorm.DataPointer, projPtr, nTok, embd, _hp.RmsNormEps, threads);

                RunFfnCpu(layer, xPtr, projPtr, normPtr, ffnActPtr, nTok, threads);

                if (isGemma4 && layer.FfnPostNorm != null)
                    CpuTensorOps.RmsNormBatch(projPtr, (float*)layer.FfnPostNorm.DataPointer, projPtr, nTok, embd, _hp.RmsNormEps, threads);

                // FFN residual: x += proj. The next layer adds it together with its RMSNorm when nothing reads x before that.
                if (!isGemma4 && layer.LayerOutputScale == null && il < _hp.BlockCount - 1)
                {
                    pendingResidual = projPtr;
                    continue;
                }
                CpuTensorOps.AddAndRmsNormBatch(xPtr, projPtr, null, null, nTok, embd, _hp.RmsNormEps, threads);

                // Gemma 4 Per-Layer Embedding residual + layer output scale
                if (isGemma4 && layer.PleInpGate != null)
                    ApplyGemma4PleLayer(layer, il, xPtr, nTok, threads);

                if (layer.LayerOutputScale != null)
                {
                    var scale = *((float*)layer.LayerOutputScale.DataPointer);
                    CpuTensorOps.ScaleInPlace(xPtr, nTok * embd, scale);
                }
            }

            seq.TokenCount = startPos + nTok;

            // 4. Final norm + LM head for the requested tokens only.
            var nLogits = nTok - firstLogit;
            if (nLogits > 0)
            {
                CpuTensorOps.RmsNormBatch(xPtr + (long)firstLogit * embd, (float*)_weights.OutputNorm.DataPointer, normPtr, nLogits, embd, _hp.RmsNormEps, threads);
                fixed (float* logitsPtr = outLogits)
                    ComputeLogits(tokens[firstLogit..], normPtr, logitsPtr, threads, selections);
            }
        }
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
        CpuTensorOps.MatMul(_weights.OutputWeight, norm, logits, count, threads);
        if (_hp.FinalLogitSoftcapping > 0f)
            CpuTensorOps.SoftcapInPlace(logits, count * _hp.VocabSize, _hp.FinalLogitSoftcapping, threads);
    }

    /// <summary>x += proj (attention residual); proj = FFN(RmsNorm(x)). The caller adds the FFN residual.</summary>
    private void RunFfnCpu(LlmLayerWeights layer, float* xPtr, float* projPtr, float* normPtr, float* ffnActPtr, int nTok, int threads)
    {
        var prologue = new GemmPrologue(xPtr, projPtr, (float*)layer.FfnNorm.DataPointer, _hp.RmsNormEps);
        CpuTensorOps.MatMulFusedGateUpAct(layer.FfnGate, layer.FfnUp, normPtr, ffnActPtr, nTok, _hp.Architecture == LlmArchitectureKind.Gemma4, threads, prologue);
        CpuTensorOps.MatMul(layer.FfnDown, ffnActPtr, projPtr, nTok, threads);
    }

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

        fixed (float* xPtr = _x)
        fixed (float* normPtr = _norm)
        fixed (float* qPtr = _q)
        fixed (float* kPtr = _k)
        fixed (float* vPtr = _v)
        fixed (float* attnOutPtr = _attnOut)
        fixed (float* projPtr = _proj)
        fixed (float* ffnGatePtr = _ffnGate)
        fixed (float* ffnUpPtr = _ffnUp)
        fixed (float* ffnActPtr = _ffnAct)
        {
            for (var b = 0; b < bCount; b++)
            {
                var xb = xPtr + (long)b * embd;
                GgmlQuant.DequantizeRow(_weights.TokenEmbd.Type, _weights.TokenEmbd.GetRowPointer(tokens[b]), xb, embd);
                if (isGemma4) CpuTensorOps.ScaleInPlace(xb, embd, embdScale);
            }

            if (isGemma4 && _weights.PerLayerTokenEmbd != null)
                ComputeGemma4Ple(tokens, xPtr, bCount, threads);

            // As in ForwardCpuTokens, the first projection of each block runs the residual add and the RMSNorm.
            float* pendingResidual = null;
            for (var il = 0; il < _hp.BlockCount; il++)
            {
                var layer = _weights.Layers[il];
                var attnPrologue = new GemmPrologue(xPtr, pendingResidual, (float*)layer.AttnNorm.DataPointer, _hp.RmsNormEps);
                pendingResidual = null;

                if (_hp.IsRecurrentLayer[il])
                {
                    if (_hp.Architecture == LlmArchitectureKind.Qwen35)
                    {
                        RunQwen35DeltaNetBatchCpu(seqs, layer, normPtr, projPtr, bCount, threads, attnPrologue);
                    }
                    else if (_hp.Architecture == LlmArchitectureKind.Lfm2)
                    {
                        attnPrologue.RunAll(normPtr, embd, bCount, threads);
                        for (var b = 0; b < bCount; b++)
                            RunLfm2ShortConvCpu(seqs[b], layer, normPtr + (long)b * embd, projPtr + (long)b * embd, 1, threads);
                    }
                }
                else
                {
                    RunAttentionBatchCpu(seqs, positions, layer, normPtr, qPtr, kPtr, vPtr, attnOutPtr, projPtr, bCount, threads, attnPrologue);
                }

                if (isGemma4 && layer.AttnPostNorm != null)
                    CpuTensorOps.RmsNormBatch(projPtr, (float*)layer.AttnPostNorm.DataPointer, projPtr, bCount, embd, _hp.RmsNormEps, threads);

                RunFfnCpu(layer, xPtr, projPtr, normPtr, ffnActPtr, bCount, threads);

                if (isGemma4 && layer.FfnPostNorm != null)
                    CpuTensorOps.RmsNormBatch(projPtr, (float*)layer.FfnPostNorm.DataPointer, projPtr, bCount, embd, _hp.RmsNormEps, threads);

                if (!isGemma4 && layer.LayerOutputScale == null && il < _hp.BlockCount - 1)
                {
                    pendingResidual = projPtr;
                    continue;
                }
                CpuTensorOps.AddAndRmsNormBatch(xPtr, projPtr, null, null, bCount, embd, _hp.RmsNormEps, threads);

                if (isGemma4 && layer.PleInpGate != null)
                    ApplyGemma4PleLayer(layer, il, xPtr, bCount, threads);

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
                Array.Copy(_batchLogits, b * _hp.VocabSize, outLogits[b], 0, _hp.VocabSize);
        }
    }

    private void RunAttentionCpu(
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
        var kvLayer = seq.KvLayers[_hp.EffectiveKvLayer(il)];
        var rotDim = isSwa ? _hp.RopeDimCountSwa : _hp.RopeDimCount;
        var freqBase = isSwa ? _hp.RopeFreqBaseSwa : _hp.RopeFreqBase;
        var freqFactors = (isGemma4 && !isSwa && _weights.RopeFreqs != null) ? (float*)_weights.RopeFreqs.DataPointer : null;
        var scale = _hp.AttentionScale > 0f ? _hp.AttentionScale : 1f / MathF.Sqrt(headDim);
        var swaWindow = isSwa ? _hp.SlidingWindow : 0;

        // The last layer keeps the per-token path, because at most one token has an output there.
        var packed = firstOut == 0 && nTok >= PrefillAttention.MinTokens && PrefillAttention.Supports(nHeads, nKvHeads, headDim);

        // 1 & 2. Q, K, V projections + cached-table RoPE (single barrier & single activation quant for all own-KV attention!).
        var qNormW = layer.AttnQNorm != null ? (float*)layer.AttnQNorm.DataPointer : null;
        EnsureRopeTables(isSwa, startPos + nTok, out var cosArr, out var sinArr);
        fixed (float* cosPtr = cosArr)
        fixed (float* sinPtr = sinArr)
        fixed (float* qgPtr = _ssmQkv)
        {
            if (hasOwnKv)
            {
                var qBias = layer.AttnQBias != null ? (float*)layer.AttnQBias.DataPointer : null;
                var kBias = layer.AttnKBias != null ? (float*)layer.AttnKBias.DataPointer : null;
                var vBias = layer.AttnVBias != null ? (float*)layer.AttnVBias.DataPointer : null;

                if (isQwen35)
                {
                    CpuTensorOps.MatMulQkv(layer.AttnQ, layer.AttnK, layer.AttnV, normPtr, qgPtr, kPtr, vPtr, nTok, threads, qBias, kBias, vBias, prologue);
                    var headBytes = headDim * 4L;
                    for (var t = 0; t < nTok && !packed; t++)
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
                    CpuTensorOps.MatMulQkv(layer.AttnQ, layer.AttnK, layer.AttnV, normPtr, qPtr, kPtr, vPtr, nTok, threads, qBias, kBias, vBias, prologue);
                }

                if (layer.AttnV == null)
                    Buffer.MemoryCopy(kPtr, vPtr, (long)nTok * kvDim * 4, (long)nTok * kvDim * 4);
            }
            else
            {
                var qBias = layer.AttnQBias != null ? (float*)layer.AttnQBias.DataPointer : null;
                prologue.RunAll(normPtr, _hp.EmbeddingLength, nTok, threads);
                CpuTensorOps.MatMul(layer.AttnQ, normPtr, qPtr, nTok, threads, qBias);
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
                    }, threads);
                }
                else if (hasOwnKv)
                {
                    CpuTensorOps.ApplyQkNormRopeAndStoreKv(
                        qPtr, kPtr, vPtr, kCachePtr, vCachePtr, kvLayer.Type,
                        qNormW, kNormW, isGemma4,
                        nTok, startPos, nHeads, nKvHeads, headDim, rotDim,
                        _hp.RmsNormEps, freqBase, _hp.RopeMode, freqFactors, threads,
                        cosPtr, sinPtr, kvLayer.Layout);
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
        if (firstOut >= nTok) return;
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
        CpuTensorOps.MatMul(layer.AttnO, attnOutPtr, projPtr, nTok, threads);
    }

    private void RunAttentionBatchCpu(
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

        fixed (float* cosPtr = cosArr)
        fixed (float* sinPtr = sinArr)
        fixed (int* posPtr = positions)
        fixed (float* qgPtr = _ssmQkv)
        {
            // Qwen3.5 projects [q | output gate] per head.
            var qOut = isQwen35 ? qgPtr : qPtr;
            if (hasOwnKv)
            {
                CpuTensorOps.MatMulQkv(layer.AttnQ, layer.AttnK, layer.AttnV, normPtr, qOut, kPtr, vPtr, bCount, threads, qBias, kBias, vBias, prologue);
            }
            else
            {
                prologue.RunAll(normPtr, _hp.EmbeddingLength, bCount, threads);
                CpuTensorOps.MatMul(layer.AttnQ, normPtr, qOut, bCount, threads, qBias);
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

        CpuTensorOps.MatMul(layer.AttnO, attnOutPtr, projPtr, bCount, threads);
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

    private void RunQwen35DeltaNetBatchCpu(IReadOnlyList<LlmSequenceState> seqs, LlmLayerWeights layer, float* normPtr, float* projPtr, int bCount, int threads, GemmPrologue prologue)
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

        fixed (float* qkvPtr = _ssmQkv)
        fixed (float* convOutPtr = _ssmConvOut)
        fixed (float* zPtr = _ssmZ)
        fixed (float* alphaPtr = _ssmAlpha)
        fixed (float* betaPtr = _ssmBeta)
        fixed (float* attnOutPtr = _attnOut)
        {
            // Share all 4 input projections across B sequences in ONE batched MatMul4!
            CpuTensorOps.MatMul4(
                layer.SsmQkv, layer.SsmGate, layer.SsmAlpha, layer.SsmBeta,
                normPtr, qkvPtr, zPtr, alphaPtr, betaPtr, bCount, threads, prologue);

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
            CpuTensorOps.MatMul(layer.SsmOut, attnOutPtr, projPtr, bCount, threads);
        }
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
        var freqFactors = (_hp.Architecture == LlmArchitectureKind.Gemma4 && !isSwa && _weights.RopeFreqs != null)
            ? (float*)_weights.RopeFreqs.DataPointer
            : null;

        float* invFreqs = stackalloc float[half];
        var inv = 1.0f;
        for (var i = 0; i < half; i++)
        {
            invFreqs[i] = freqFactors != null ? inv / freqFactors[i] : inv;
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

    private void RunQwen35DeltaNetCpu(LlmSequenceState seq, LlmLayerWeights layer, float* normPtr, float* projPtr, int nTok, int threads, GemmPrologue prologue, int firstOut)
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

        fixed (float* qkvPtr = _ssmQkv)
        fixed (float* convOutPtr = _ssmConvOut)
        fixed (float* zPtr = _ssmZ)
        fixed (float* alphaPtr = _ssmAlpha)
        fixed (float* betaPtr = _ssmBeta)
        fixed (float* attnOutPtr = _attnOut)
        fixed (float* convStatePtr = seq.ConvStates[il])
        fixed (float* ssmStatePtr = seq.SsmStates[il])
        {
            // Fused single-barrier 4-projection MatMul (quantizes normPtr ONCE instead of 4x!)
            CpuTensorOps.MatMul4(
                layer.SsmQkv, layer.SsmGate, layer.SsmAlpha, layer.SsmBeta,
                normPtr, qkvPtr, zPtr, alphaPtr, betaPtr, nTok, threads, prologue);

            // Single-barrier head-parallel causal Conv1D + SiLU, L2Norm, L1-resident row-outer Gated DeltaNet, and AVX2 Gated RMSNorm!
            var savePoints = stackalloc RecurrentSavePoint[_saved.Length];
            for (var i = 0; i < _saved.Length; i++)
                savePoints[i] = new RecurrentSavePoint { Token = _saved[i].TokenCount - seq.TokenCount, Conv = _saved[i].Conv(il), Ssm = _saved[i].Ssm(il) };
            CpuTensorOps.ConvGatedDeltaNetAndNormBatch(
                qkvPtr, convStatePtr, convWeight, convOutPtr, kernel, zPtr, alphaPtr, betaPtr, ssmA, ssmDtBias, ssmNormW,
                ssmStatePtr, attnOutPtr, nKHeads, nVHeads, headDim, nTok, _hp.RmsNormEps, threads, savePoints, _saved.Length);

            if (firstOut < nTok)
                CpuTensorOps.MatMul(layer.SsmOut, attnOutPtr + (long)firstOut * valDim, projPtr + (long)firstOut * _hp.EmbeddingLength, nTok - firstOut, threads);
        }
    }

    private void RunLfm2ShortConvCpu(LlmSequenceState seq, LlmLayerWeights layer, float* normPtr, float* projPtr, int nTok, int threads, GemmPrologue prologue = default, int firstOut = 0)
    {
        var il = layer.Index;
        var embd = _hp.EmbeddingLength;
        var kernel = _hp.ShortConvLCache;
        var convWeight = (float*)layer.ShortConvConv.DataPointer;

        fixed (float* bcxPtr = _bcx)
        fixed (float* bxPtr = _bx)
        fixed (float* convOutPtr = _convOut)
        fixed (float* convStatePtr = seq.ConvStates[il])
        {
            prologue.RunAll(normPtr, embd, nTok, threads);
            CpuTensorOps.MatMul(layer.ShortConvInProj, normPtr, bcxPtr, nTok, threads);

            var save = 0;
            for (var t = 0; t <= nTok; t++)
            {
                for (; save < _saved.Length && _saved[save].TokenCount == seq.TokenCount + t; save++) seq.ConvStates[il].CopyTo(_saved[save].ConvSpan(il));
                if (t == nTok) break;
                var bcxT = bcxPtr + (long)t * (3 * embd);
                var bT = bcxT;
                var cT = bcxT + embd;
                var xT = bcxT + 2 * embd;
                for (var i = 0; i < embd; i++) bxPtr[i] = bT[i] * xT[i];

                var outT = convOutPtr + (long)t * embd;
                CpuTensorOps.CausalConv1DStep(bxPtr, convStatePtr, convWeight, outT, embd, kernel, applySilu: false);
                CpuTensorOps.MulInPlace(outT, cT, embd);
            }

            if (firstOut < nTok)
                CpuTensorOps.MatMul(layer.ShortConvOutProj, convOutPtr + (long)firstOut * embd, projPtr + (long)firstOut * embd, nTok - firstOut, threads);
        }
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

        fixed (float* pleAllPtr = _pleAll)
        fixed (float* pleTokPtr = _pleTok)
        {
            // Model projection: per_layer_model_proj * scaledEmbPtr -> [nTok, nLayers * pleDim]
            CpuTensorOps.MatMul(_weights.PerLayerModelProj, scaledEmbPtr, pleAllPtr, nTok, threads);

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
    }

    private void ApplyGemma4PleLayer(LlmLayerWeights layer, int il, float* xPtr, int nTok, int threads)
    {
        var embd = _hp.EmbeddingLength;
        var pleDim = _hp.EmbeddingLengthPerLayer;
        var totalPlePerTok = _hp.BlockCount * pleDim;
        var postNormW = (float*)layer.PlePostNorm.DataPointer;

        fixed (float* pleAllPtr = _pleAll)
        fixed (float* pleGatePtr = _pleGate)
        fixed (float* pleProjOutPtr = _pleProjOut)
        {
            CpuTensorOps.MatMul(layer.PleInpGate, xPtr, pleGatePtr, nTok, threads);
            CpuTensorOps.GeluInPlace(pleGatePtr, nTok * pleDim);

            for (var t = 0; t < nTok; t++)
            {
                var gSlice = pleGatePtr + (long)t * pleDim;
                var pleSlice = pleAllPtr + (long)t * totalPlePerTok + il * pleDim;
                CpuTensorOps.MulInPlace(gSlice, pleSlice, pleDim);
            }

            CpuTensorOps.MatMul(layer.PleProj, pleGatePtr, pleProjOutPtr, nTok, threads);
            for (var t = 0; t < nTok; t++)
                CpuTensorOps.RmsNorm(pleProjOutPtr + (long)t * embd, postNormW, pleProjOutPtr + (long)t * embd, embd, _hp.RmsNormEps);

            CpuTensorOps.AddInPlace(xPtr, pleProjOutPtr, nTok * embd);
        }
    }

    private void EnsureScratch(int nTok)
    {
        var embd = _hp.EmbeddingLength;
        var maxHeadDim = Math.Max(_hp.KeyLength, _hp.KeyLengthSwa);
        var maxQDim = _hp.HeadCount * maxHeadDim;
        var maxKvHeads = 1;
        for (var i = 0; i < _hp.BlockCount; i++) maxKvHeads = Math.Max(maxKvHeads, _hp.HeadCountKv(i));
        var maxKvDim = maxKvHeads * maxHeadDim;
        var maxFf = 0;
        for (var i = 0; i < _hp.BlockCount; i++) maxFf = Math.Max(maxFf, _hp.FeedForwardLength(i));

        EnsureSize(ref _x, nTok * embd);
        EnsureSize(ref _norm, nTok * embd);
        EnsureSize(ref _q, nTok * maxQDim);
        EnsureSize(ref _k, nTok * maxKvDim);
        EnsureSize(ref _v, nTok * maxKvDim);
        EnsureSize(ref _gate, nTok * maxQDim);
        EnsureSize(ref _proj, nTok * embd);
        EnsureSize(ref _ffnGate, nTok * maxFf);
        EnsureSize(ref _ffnUp, nTok * maxFf);
        EnsureSize(ref _ffnAct, nTok * maxFf);

        var attnDim = maxQDim;
        if (_hp.Architecture == LlmArchitectureKind.Qwen35)
        {
            var keyDim = _hp.SsmStateSize * _hp.SsmGroupCount;
            var valDim = _hp.SsmStateSize * _hp.SsmTimeStepRank;
            var convDim = keyDim * 2 + valDim;
            attnDim = Math.Max(attnDim, valDim);
            EnsureSize(ref _ssmQkv, nTok * Math.Max(convDim, 2 * maxQDim));
            if (!CpuTensorOps.FusesDeltaNetConv(_hp.SsmGroupCount, _hp.SsmTimeStepRank, _hp.SsmStateSize, _hp.SsmConvKernel))
                EnsureSize(ref _ssmConvOut, nTok * convDim);
            EnsureSize(ref _ssmZ, nTok * valDim);
            EnsureSize(ref _ssmAlpha, nTok * _hp.SsmTimeStepRank);
            EnsureSize(ref _ssmBeta, nTok * _hp.SsmTimeStepRank);
        }
        EnsureSize(ref _attnOut, nTok * attnDim);

        if (_hp.Architecture == LlmArchitectureKind.Lfm2)
        {
            EnsureSize(ref _bcx, nTok * 3 * embd);
            EnsureSize(ref _bx, embd);
            EnsureSize(ref _convOut, nTok * embd);
        }

        if (_hp.Architecture == LlmArchitectureKind.Gemma4 && _hp.EmbeddingLengthPerLayer > 0)
        {
            var pleTotal = _hp.BlockCount * _hp.EmbeddingLengthPerLayer;
            EnsureSize(ref _pleAll, nTok * pleTotal);
            EnsureSize(ref _pleTok, pleTotal);
            EnsureSize(ref _pleGate, nTok * _hp.EmbeddingLengthPerLayer);
            EnsureSize(ref _pleProjOut, nTok * embd);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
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
