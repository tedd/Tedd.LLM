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
    private float[] _ssmG = [];
    private float[] _pleAll = [];
    private float[] _pleTok = [];
    private float[] _pleGate = [];
    private float[] _pleProjOut = [];
    private float[] _bcx = [];
    private float[] _bx = [];
    private float[] _convOut = [];

    public LlmWeights Weights => _weights;
    public int MaxContextTokens => _maxContextTokens;
    public bool IsGpuActive => _gpu != null && _gpu.SupportsSequenceOffload;
    public string PlacementDescription => _gpu != null
        ? $"Vulkan ({_gpu.DeviceName}); GPU layers {_gpu.OffloadedLayerCount}/{_hp.BlockCount}"
        : $"CPU ({_decodeThreads}d/{_batchThreads}b threads)";

    public LlmEngine(LlmWeights weights, int maxContextTokens, int decodeThreads, int batchThreads, ILlmGpuBackend gpuBackend = null)
    {
        _weights = weights ?? throw new ArgumentNullException(nameof(weights));
        _hp = weights.Params;
        _maxContextTokens = maxContextTokens;
        _decodeThreads = Math.Max(1, decodeThreads);
        _batchThreads = Math.Max(1, batchThreads);
        _gpu = gpuBackend;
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
        return new LlmSequenceState(_hp, _maxContextTokens);
    }

    /// <summary>Fork an existing sequence state (copies KV/recurrent state on GPU or CPU).</summary>
    public LlmSequenceState ForkSequence(LlmSequenceState source)
    {
        if (IsGpuActive && source.GpuSlotId >= 0)
        {
            var fork = CreateSequence();
            _gpu.CopySequenceSlot(source.GpuSlotId, fork.GpuSlotId, source.TokenCount);
            fork.TokenCount = source.TokenCount;
            return fork;
        }
        return source.Fork();
    }

    /// <summary>Rewind a sequence back to <paramref name="newTokenCount"/> tokens.</summary>
    public void RewindSequence(LlmSequenceState seq, int newTokenCount)
    {
        if (IsGpuActive && seq.GpuSlotId >= 0)
        {
            if (newTokenCount < seq.TokenCount)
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
            return _gpu.SerializeSlot(seq.GpuSlotId, prefixTokens);
        return seq.SerializeCheckpoint(prefixTokens);
    }

    /// <summary>Restore a sequence state from a RAM checkpoint byte buffer.</summary>
    public LlmSequenceState DeserializeCheckpoint(byte[] snapshot, int prefixTokens)
    {
        if (IsGpuActive)
        {
            var seq = CreateSequence();
            _gpu.DeserializeSlot(seq.GpuSlotId, snapshot, prefixTokens);
            seq.TokenCount = prefixTokens;
            return seq;
        }
        return LlmSequenceState.DeserializeCheckpoint(_hp, _maxContextTokens, snapshot);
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

        ForwardCpuTokens(seq, tokens, outLogits, computeLogits);
    }

    /// <summary>Lockstep multi-sequence decode: advance <paramref name="seqs"/> by 1 token each in one batched weight pass.</summary>
    public void ForwardBatchSingleToken(IReadOnlyList<LlmSequenceState> seqs, ReadOnlySpan<int> tokens, float[][] outLogits)
    {
        var count = seqs.Count;
        if (count == 0) return;
        if (count == 1)
        {
            ForwardTokens(seqs[0], tokens.Slice(0, 1), outLogits[0], computeLogits: true);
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
        ForwardCpuBatchSingleToken(seqs, tokens, outLogits);
    }

    // =========================================================================
    // CPU Forward Pass (Single-Sequence Chunked Prefill / Single-Token Decode)
    // =========================================================================

    private void ForwardCpuTokens(LlmSequenceState seq, ReadOnlySpan<int> tokens, Span<float> outLogits, bool computeLogits)
    {
        var nTok = tokens.Length;
        var startPos = seq.TokenCount;
        seq.EnsureKvCapacity(startPos + nTok);
        EnsureScratch(nTok);

        var threads = nTok > 1 ? _batchThreads : _decodeThreads;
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
            for (var il = 0; il < _hp.BlockCount; il++)
            {
                var layer = _weights.Layers[il];
                var attnNormW = (float*)layer.AttnNorm.DataPointer;

                // Pre-attention RMSNorm (parallel across prefill tokens!)
                CpuTensorOps.RmsNormBatch(xPtr, attnNormW, normPtr, nTok, embd, _hp.RmsNormEps, threads);

                if (_hp.IsRecurrentLayer[il])
                {
                    if (_hp.Architecture == LlmArchitectureKind.Qwen35)
                        RunQwen35DeltaNetCpu(seq, layer, normPtr, projPtr, nTok, threads);
                    else if (_hp.Architecture == LlmArchitectureKind.Lfm2)
                        RunLfm2ShortConvCpu(seq, layer, normPtr, projPtr, nTok, threads);
                }
                else
                {
                    RunAttentionCpu(seq, layer, normPtr, qPtr, kPtr, vPtr, gatePtr, attnOutPtr, projPtr, startPos, nTok, threads);
                }

                // Post-attention norm (Gemma 4 only; Qwen3.5's post_attention_norm is pre-FFN!)
                if (isGemma4 && layer.AttnPostNorm != null)
                    CpuTensorOps.RmsNormBatch(projPtr, (float*)layer.AttnPostNorm.DataPointer, projPtr, nTok, embd, _hp.RmsNormEps, threads);

                // Fused attention residual + FFN RMSNorm (1 pass, parallel across prefill tokens!)
                var ffnNormW = (float*)layer.FfnNorm.DataPointer;
                CpuTensorOps.AddAndRmsNormBatch(xPtr, projPtr, ffnNormW, normPtr, nTok, embd, _hp.RmsNormEps, threads);

                CpuTensorOps.MatMulFusedGateUpAct(layer.FfnGate, layer.FfnUp, normPtr, ffnActPtr, nTok, isGelu: isGemma4, threads);
                CpuTensorOps.MatMul(layer.FfnDown, ffnActPtr, projPtr, nTok, threads);

                if (isGemma4 && layer.FfnPostNorm != null)
                    CpuTensorOps.RmsNormBatch(projPtr, (float*)layer.FfnPostNorm.DataPointer, projPtr, nTok, embd, _hp.RmsNormEps, threads);

                // FFN residual: x += proj (parallel when batched!)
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

            // 4. Final norm + LM head for last token only.
            if (computeLogits)
            {
                var lastX = xPtr + (long)(nTok - 1) * embd;
                CpuTensorOps.RmsNorm(lastX, (float*)_weights.OutputNorm.DataPointer, normPtr, embd, _hp.RmsNormEps);
                fixed (float* logitsPtr = outLogits)
                {
                    CpuTensorOps.MatVec(_weights.OutputWeight, normPtr, logitsPtr, threads);
                    if (_hp.FinalLogitSoftcapping > 0f)
                        CpuTensorOps.SoftcapInPlace(logitsPtr, _hp.VocabSize, _hp.FinalLogitSoftcapping, threads);
                }
            }
        }
    }

    // Lockstep CPU multi-sequence decode: runs every linear projection as a batch-B MatMul!
    private void ForwardCpuBatchSingleToken(IReadOnlyList<LlmSequenceState> seqs, ReadOnlySpan<int> tokens, float[][] outLogits)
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
        fixed (float* gatePtr = _gate)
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

            for (var il = 0; il < _hp.BlockCount; il++)
            {
                var layer = _weights.Layers[il];
                var attnNormW = (float*)layer.AttnNorm.DataPointer;
                for (var b = 0; b < bCount; b++)
                    CpuTensorOps.RmsNorm(xPtr + (long)b * embd, attnNormW, normPtr + (long)b * embd, embd, _hp.RmsNormEps);

                if (_hp.IsRecurrentLayer[il])
                {
                    for (var b = 0; b < bCount; b++)
                    {
                        if (_hp.Architecture == LlmArchitectureKind.Qwen35)
                            RunQwen35DeltaNetCpu(seqs[b], layer, normPtr + (long)b * embd, projPtr + (long)b * embd, 1, threads);
                        else if (_hp.Architecture == LlmArchitectureKind.Lfm2)
                            RunLfm2ShortConvCpu(seqs[b], layer, normPtr + (long)b * embd, projPtr + (long)b * embd, 1, threads);
                    }
                }
                else
                {
                    RunAttentionBatchCpu(seqs, positions, layer, normPtr, qPtr, kPtr, vPtr, gatePtr, attnOutPtr, projPtr, bCount, threads);
                }

                if (isGemma4 && layer.AttnPostNorm != null)
                {
                    var postW = (float*)layer.AttnPostNorm.DataPointer;
                    for (var b = 0; b < bCount; b++)
                        CpuTensorOps.RmsNorm(projPtr + (long)b * embd, postW, projPtr + (long)b * embd, embd, _hp.RmsNormEps);
                }

                CpuTensorOps.AddInPlace(xPtr, projPtr, bCount * embd);

                var ffnNormW = (float*)layer.FfnNorm.DataPointer;
                var nFf = _hp.FeedForwardLength(il);
                for (var b = 0; b < bCount; b++)
                    CpuTensorOps.RmsNorm(xPtr + (long)b * embd, ffnNormW, normPtr + (long)b * embd, embd, _hp.RmsNormEps);

                CpuTensorOps.MatMulFusedGateUpAct(layer.FfnGate, layer.FfnUp, normPtr, ffnActPtr, bCount, isGelu: isGemma4, threads);
                CpuTensorOps.MatMul(layer.FfnDown, ffnActPtr, projPtr, bCount, threads);

                if (isGemma4 && layer.FfnPostNorm != null)
                {
                    var ffnPostW = (float*)layer.FfnPostNorm.DataPointer;
                    for (var b = 0; b < bCount; b++)
                        CpuTensorOps.RmsNorm(projPtr + (long)b * embd, ffnPostW, projPtr + (long)b * embd, embd, _hp.RmsNormEps);
                }

                CpuTensorOps.AddInPlace(xPtr, projPtr, bCount * embd);

                if (isGemma4 && layer.PleInpGate != null)
                    ApplyGemma4PleLayer(layer, il, xPtr, bCount, threads);

                if (layer.LayerOutputScale != null)
                {
                    var scale = *((float*)layer.LayerOutputScale.DataPointer);
                    CpuTensorOps.ScaleInPlace(xPtr, bCount * embd, scale);
                }
            }

            for (var b = 0; b < bCount; b++)
            {
                seqs[b].TokenCount = positions[b] + 1;
                CpuTensorOps.RmsNorm(xPtr + (long)b * embd, (float*)_weights.OutputNorm.DataPointer, normPtr + (long)b * embd, embd, _hp.RmsNormEps);
            }

            // Batched LM head across all B sequences: read output weights ONCE!
            var flatLogits = new float[bCount * _hp.VocabSize];
            fixed (float* flatPtr = flatLogits)
            {
                CpuTensorOps.MatMul(_weights.OutputWeight, normPtr, flatPtr, bCount, threads);
                if (_hp.FinalLogitSoftcapping > 0f)
                    CpuTensorOps.SoftcapInPlace(flatPtr, bCount * _hp.VocabSize, _hp.FinalLogitSoftcapping, threads);
            }
            for (var b = 0; b < bCount; b++)
                Array.Copy(flatLogits, b * _hp.VocabSize, outLogits[b], 0, _hp.VocabSize);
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
        int threads)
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

        // 1 & 2. Q, K, V projections (fused into one single barrier + one activation quantization when standard attention owns KV).
        var qNormW = layer.AttnQNorm != null ? (float*)layer.AttnQNorm.DataPointer : null;
        if (!isQwen35 && hasOwnKv)
        {
            var qBias = layer.AttnQBias != null ? (float*)layer.AttnQBias.DataPointer : null;
            var kBias = layer.AttnKBias != null ? (float*)layer.AttnKBias.DataPointer : null;
            var vBias = layer.AttnVBias != null ? (float*)layer.AttnVBias.DataPointer : null;
            CpuTensorOps.MatMulQkv(layer.AttnQ, layer.AttnK, layer.AttnV, normPtr, qPtr, kPtr, vPtr, nTok, threads, qBias, kBias, vBias);
            if (layer.AttnV == null)
                Buffer.MemoryCopy(kPtr, vPtr, (long)nTok * kvDim * 4, (long)nTok * kvDim * 4);

            var kNormW = layer.AttnKNorm != null ? (float*)layer.AttnKNorm.DataPointer : null;
            fixed (float* kCachePtr = kvLayer.K)
            fixed (float* vCachePtr = kvLayer.V)
            {
                CpuTensorOps.ApplyQkNormRopeAndStoreKv(
                    qPtr, kPtr, vPtr, kCachePtr, vCachePtr,
                    qNormW, kNormW, isGemma4,
                    nTok, startPos, nHeads, nKvHeads, headDim, rotDim,
                    _hp.RmsNormEps, freqBase, _hp.RopeMode, freqFactors, threads);
            }
        }
        else
        {
            if (isQwen35)
            {
                fixed (float* qgPtr = _ssmQkv)
                {
                    CpuTensorOps.MatMul(layer.AttnQ, normPtr, qgPtr, nTok, threads);
                    for (var t = 0; t < nTok; t++)
                    {
                        var srcT = qgPtr + (long)t * (2 * qDim);
                        var qT = qPtr + (long)t * qDim;
                        var gT = gatePtr + (long)t * qDim;
                        for (var h = 0; h < nHeads; h++)
                        {
                            Buffer.MemoryCopy(srcT + (2 * h) * headDim, qT + h * headDim, headDim * 4L, headDim * 4L);
                            Buffer.MemoryCopy(srcT + (2 * h + 1) * headDim, gT + h * headDim, headDim * 4L, headDim * 4L);
                        }
                    }
                }
            }
            else
            {
                var qBias = layer.AttnQBias != null ? (float*)layer.AttnQBias.DataPointer : null;
                CpuTensorOps.MatMul(layer.AttnQ, normPtr, qPtr, nTok, threads, qBias);
            }

            for (var t = 0; t < nTok; t++)
            {
                var qT = qPtr + (long)t * qDim;
                if (qNormW != null)
                {
                    for (var h = 0; h < nHeads; h++)
                        CpuTensorOps.RmsNorm(qT + h * headDim, qNormW, qT + h * headDim, headDim, _hp.RmsNormEps);
                }
                CpuTensorOps.ApplyRoPE(qT, nHeads, headDim, rotDim, startPos + t, freqBase, _hp.RopeMode, freqFactors);
            }

            if (hasOwnKv)
            {
                var kBias = layer.AttnKBias != null ? (float*)layer.AttnKBias.DataPointer : null;
                var vBias = layer.AttnVBias != null ? (float*)layer.AttnVBias.DataPointer : null;
                CpuTensorOps.MatMul(layer.AttnK, normPtr, kPtr, nTok, threads, kBias);
                if (layer.AttnV != null)
                    CpuTensorOps.MatMul(layer.AttnV, normPtr, vPtr, nTok, threads, vBias);
                else
                    Buffer.MemoryCopy(kPtr, vPtr, (long)nTok * kvDim * 4, (long)nTok * kvDim * 4);

                var kNormW = layer.AttnKNorm != null ? (float*)layer.AttnKNorm.DataPointer : null;
                fixed (float* kCachePtr = kvLayer.K)
                fixed (float* vCachePtr = kvLayer.V)
                {
                    for (var t = 0; t < nTok; t++)
                    {
                        var kT = kPtr + (long)t * kvDim;
                        var vT = vPtr + (long)t * kvDim;
                        if (kNormW != null)
                        {
                            for (var h = 0; h < nKvHeads; h++)
                                CpuTensorOps.RmsNorm(kT + h * headDim, kNormW, kT + h * headDim, headDim, _hp.RmsNormEps);
                        }
                        if (isGemma4)
                        {
                            for (var h = 0; h < nKvHeads; h++)
                                CpuTensorOps.RmsNorm(vT + h * headDim, null, vT + h * headDim, headDim, _hp.RmsNormEps);
                        }
                        CpuTensorOps.ApplyRoPE(kT, nKvHeads, headDim, rotDim, startPos + t, freqBase, _hp.RopeMode, freqFactors);

                        var dstOff = (long)(startPos + t) * kvDim;
                        Buffer.MemoryCopy(kT, kCachePtr + dstOff, kvDim * 4L, kvDim * 4L);
                        Buffer.MemoryCopy(vT, vCachePtr + dstOff, kvDim * 4L, kvDim * 4L);
                    }
                }
            }
        }

        // 3. Causal GQA/SWA Attention (single-barrier across all tokens and heads during prefill!)
        fixed (float* kCachePtr = kvLayer.K)
        fixed (float* vCachePtr = kvLayer.V)
        {
            var kvLen = startPos + nTok;
            CpuTensorOps.GqaAttentionBatch(
                qPtr, kCachePtr, vCachePtr, attnOutPtr,
                nHeads, nKvHeads, headDim, startPos, nTok, kvLen, swaWindow, scale, threads);
        }

        // Qwen3.5 full-attention output sigmoid gating
        if (isQwen35)
        {
            var total = nTok * qDim;
            for (var i = 0; i < total; i++)
                attnOutPtr[i] *= CpuTensorOps.Sigmoid(gatePtr[i]);
        }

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
        float* gatePtr,
        float* attnOutPtr,
        float* projPtr,
        int bCount,
        int threads)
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
        var freqBase = isSwa ? _hp.RopeFreqBaseSwa : _hp.RopeFreqBase;
        var freqFactors = (isGemma4 && !isSwa && _weights.RopeFreqs != null) ? (float*)_weights.RopeFreqs.DataPointer : null;
        var scale = _hp.AttentionScale > 0f ? _hp.AttentionScale : 1f / MathF.Sqrt(headDim);
        var swaWindow = isSwa ? _hp.SlidingWindow : 0;

        if (isQwen35)
        {
            fixed (float* qgPtr = _ssmQkv)
            {
                CpuTensorOps.MatMul(layer.AttnQ, normPtr, qgPtr, bCount, threads);
                for (var b = 0; b < bCount; b++)
                {
                    var srcB = qgPtr + (long)b * (2 * qDim);
                    var qB = qPtr + (long)b * qDim;
                    var gB = gatePtr + (long)b * qDim;
                    for (var h = 0; h < nHeads; h++)
                    {
                        Buffer.MemoryCopy(srcB + (2 * h) * headDim, qB + h * headDim, headDim * 4L, headDim * 4L);
                        Buffer.MemoryCopy(srcB + (2 * h + 1) * headDim, gB + h * headDim, headDim * 4L, headDim * 4L);
                    }
                }
            }
        }
        else
        {
            var qBias = layer.AttnQBias != null ? (float*)layer.AttnQBias.DataPointer : null;
            CpuTensorOps.MatMul(layer.AttnQ, normPtr, qPtr, bCount, threads, qBias);
        }

        var qNormW = layer.AttnQNorm != null ? (float*)layer.AttnQNorm.DataPointer : null;
        for (var b = 0; b < bCount; b++)
        {
            var qB = qPtr + (long)b * qDim;
            if (qNormW != null)
                for (var h = 0; h < nHeads; h++)
                    CpuTensorOps.RmsNorm(qB + h * headDim, qNormW, qB + h * headDim, headDim, _hp.RmsNormEps);
            CpuTensorOps.ApplyRoPE(qB, nHeads, headDim, rotDim, positions[b], freqBase, _hp.RopeMode, freqFactors);
        }

        if (hasOwnKv)
        {
            var kBias = layer.AttnKBias != null ? (float*)layer.AttnKBias.DataPointer : null;
            var vBias = layer.AttnVBias != null ? (float*)layer.AttnVBias.DataPointer : null;
            CpuTensorOps.MatMul(layer.AttnK, normPtr, kPtr, bCount, threads, kBias);
            if (layer.AttnV != null) CpuTensorOps.MatMul(layer.AttnV, normPtr, vPtr, bCount, threads, vBias);
            else Buffer.MemoryCopy(kPtr, vPtr, (long)bCount * kvDim * 4, (long)bCount * kvDim * 4);

            var kNormW = layer.AttnKNorm != null ? (float*)layer.AttnKNorm.DataPointer : null;
            for (var b = 0; b < bCount; b++)
            {
                var kB = kPtr + (long)b * kvDim;
                var vB = vPtr + (long)b * kvDim;
                if (kNormW != null)
                    for (var h = 0; h < nKvHeads; h++)
                        CpuTensorOps.RmsNorm(kB + h * headDim, kNormW, kB + h * headDim, headDim, _hp.RmsNormEps);
                if (isGemma4)
                    for (var h = 0; h < nKvHeads; h++)
                        CpuTensorOps.RmsNorm(vB + h * headDim, null, vB + h * headDim, headDim, _hp.RmsNormEps);
                CpuTensorOps.ApplyRoPE(kB, nKvHeads, headDim, rotDim, positions[b], freqBase, _hp.RopeMode, freqFactors);

                var kvLayer = seqs[b].KvLayers[il];
                var dstOff = (long)positions[b] * kvDim;
                fixed (float* kc = kvLayer.K)
                fixed (float* vc = kvLayer.V)
                {
                    Buffer.MemoryCopy(kB, kc + dstOff, kvDim * 4L, kvDim * 4L);
                    Buffer.MemoryCopy(vB, vc + dstOff, kvDim * 4L, kvDim * 4L);
                }
            }
        }

        var effLayer = _hp.EffectiveKvLayer(il);
        for (var b = 0; b < bCount; b++)
        {
            var kvLayer = seqs[b].KvLayers[effLayer];
            fixed (float* kc = kvLayer.K)
            fixed (float* vc = kvLayer.V)
            {
                CpuTensorOps.GqaAttentionSingle(
                    qPtr + (long)b * qDim, kc, vc, attnOutPtr + (long)b * qDim,
                    nHeads, nKvHeads, headDim, positions[b], positions[b] + 1, swaWindow, scale, threads);
            }
        }

        if (isQwen35)
        {
            var total = bCount * qDim;
            for (var i = 0; i < total; i++) attnOutPtr[i] *= CpuTensorOps.Sigmoid(gatePtr[i]);
        }

        CpuTensorOps.MatMul(layer.AttnO, attnOutPtr, projPtr, bCount, threads);
    }

    private void RunQwen35DeltaNetCpu(LlmSequenceState seq, LlmLayerWeights layer, float* normPtr, float* projPtr, int nTok, int threads)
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
        fixed (float* gPtr = _ssmG)
        fixed (float* attnOutPtr = _attnOut)
        fixed (float* convStatePtr = seq.ConvStates[il])
        fixed (float* ssmStatePtr = seq.SsmStates[il])
        {
            // Batched projections across all nTok tokens!
            CpuTensorOps.MatMul(layer.SsmQkv, normPtr, qkvPtr, nTok, threads);
            CpuTensorOps.MatMul(layer.SsmGate, normPtr, zPtr, nTok, threads);
            CpuTensorOps.MatMul(layer.SsmAlpha, normPtr, alphaPtr, nTok, threads);
            CpuTensorOps.MatMul(layer.SsmBeta, normPtr, betaPtr, nTok, threads);

            for (var t = 0; t < nTok; t++)
            {
                var qkvT = qkvPtr + (long)t * convDim;
                var convOutT = convOutPtr;
                CpuTensorOps.CausalConv1DStep(qkvT, convStatePtr, convWeight, convOutT, convDim, kernel, applySilu: true);

                var qT = convOutT;
                var kT = convOutT + keyDim;
                var vT = convOutT + 2 * keyDim;

                for (var h = 0; h < nKHeads; h++)
                {
                    CpuTensorOps.L2NormInPlace(qT + h * headDim, headDim, _hp.RmsNormEps);
                    CpuTensorOps.L2NormInPlace(kT + h * headDim, headDim, _hp.RmsNormEps);
                }

                var aT = alphaPtr + (long)t * nVHeads;
                var bT = betaPtr + (long)t * nVHeads;
                for (var h = 0; h < nVHeads; h++)
                {
                    bT[h] = CpuTensorOps.Sigmoid(bT[h]);
                    gPtr[h] = ssmA[h] * CpuTensorOps.Softplus(aT[h] + ssmDtBias[h]);
                }

                var outT = attnOutPtr + (long)t * valDim;
                CpuTensorOps.GatedDeltaNetStep(qT, kT, vT, gPtr, bT, ssmStatePtr, outT, nKHeads, nVHeads, headDim, threads);

                // Gated RMSNorm: RMSNorm(out_h, ssm_norm) * SiLU(z_h)
                var zT = zPtr + (long)t * valDim;
                for (var h = 0; h < nVHeads; h++)
                {
                    var oh = outT + h * headDim;
                    var zh = zT + h * headDim;
                    CpuTensorOps.RmsNorm(oh, ssmNormW, oh, headDim, _hp.RmsNormEps);
                    for (var i = 0; i < headDim; i++)
                    {
                        var zv = zh[i];
                        oh[i] *= zv / (1f + MathF.Exp(-zv));
                    }
                }
            }

            CpuTensorOps.MatMul(layer.SsmOut, attnOutPtr, projPtr, nTok, threads);
        }
    }

    private void RunLfm2ShortConvCpu(LlmSequenceState seq, LlmLayerWeights layer, float* normPtr, float* projPtr, int nTok, int threads)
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
            CpuTensorOps.MatMul(layer.ShortConvInProj, normPtr, bcxPtr, nTok, threads);

            for (var t = 0; t < nTok; t++)
            {
                var bcxT = bcxPtr + (long)t * (3 * embd);
                var bT = bcxT;
                var cT = bcxT + embd;
                var xT = bcxT + 2 * embd;
                for (var i = 0; i < embd; i++) bxPtr[i] = bT[i] * xT[i];

                var outT = convOutPtr + (long)t * embd;
                CpuTensorOps.CausalConv1DStep(bxPtr, convStatePtr, convWeight, outT, embd, kernel, applySilu: false);
                CpuTensorOps.MulInPlace(outT, cT, embd);
            }

            CpuTensorOps.MatMul(layer.ShortConvOutProj, convOutPtr, projPtr, nTok, threads);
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
            EnsureSize(ref _ssmConvOut, convDim);
            EnsureSize(ref _ssmZ, nTok * valDim);
            EnsureSize(ref _ssmAlpha, nTok * _hp.SsmTimeStepRank);
            EnsureSize(ref _ssmBeta, nTok * _hp.SsmTimeStepRank);
            EnsureSize(ref _ssmG, _hp.SsmTimeStepRank);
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
