// Purpose: manage per-sequence KV cache and recurrent state (ShortConv / Gated DeltaNet) with fork, rewind, and RAM snapshot serialization.
// Responsibilities: allocate bounded lazy KV capacity per own-KV layer, support O(1) prefix rewind, fast deep fork from shared prefix, and compact binary RAM snapshots.
// Design intent: gives prefix-caching callers exact prefix reuse, hot-slot pooling, and RAM checkpointing without any native llama.cpp context allocation limits.
using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.InteropServices;

namespace Tedd.LLM.Model;

/// <summary>Per-layer key/value ring or linear cache owned by one <see cref="LlmSequenceState"/>.</summary>
public sealed class LlmLayerKvCache : IDisposable
{
    // Dedicated pool with 256 arrays/bucket handles up to 128-layer models (K+V) without LOH churn or Gen2 GC stalls.
    private static readonly ArrayPool<float> KvPool = ArrayPool<float>.Create(16 * 1024 * 1024, 256);

    public readonly int KvDim;
    public readonly int MaxTokens;
    public float[] K { get; private set; }
    public float[] V { get; private set; }
    public int CapacityTokens { get; private set; }
    private bool _pooled;

    public LlmLayerKvCache(int kvDim, int maxTokens, int initialCapacity = 256, bool skipZeroInit = false)
    {
        KvDim = kvDim;
        MaxTokens = maxTokens;
        if (initialCapacity <= 0)
        {
            CapacityTokens = 0;
            K = [];
            V = [];
            return;
        }
        CapacityTokens = Math.Min(maxTokens, Math.Max(64, initialCapacity));
        var len = CapacityTokens * kvDim;
        K = KvPool.Rent(len);
        V = KvPool.Rent(len);
        _pooled = true;
    }

    public void EnsureCapacity(int requiredTokens)
    {
        if (requiredTokens <= CapacityTokens) return;
        var next = CapacityTokens > 0 ? CapacityTokens : Math.Min(MaxTokens, 64);
        while (next < requiredTokens) next = Math.Min(MaxTokens, next * 2);
        if (next < requiredTokens)
            throw new InvalidOperationException($"KV cache exceeded configured context limit ({MaxTokens} tokens).");
        var newK = KvPool.Rent(next * KvDim);
        var newV = KvPool.Rent(next * KvDim);
        if (CapacityTokens > 0)
        {
            Array.Copy(K, newK, CapacityTokens * KvDim);
            Array.Copy(V, newV, CapacityTokens * KvDim);
        }
        if (_pooled)
        {
            KvPool.Return(K);
            KvPool.Return(V);
        }
        K = newK;
        V = newV;
        CapacityTokens = next;
        _pooled = true;
    }

    public LlmLayerKvCache Clone(int activeTokens)
    {
        var copy = new LlmLayerKvCache(KvDim, MaxTokens, Math.Max(64, activeTokens), skipZeroInit: true);
        var floats = activeTokens * KvDim;
        if (floats > 0)
        {
            Array.Copy(K, copy.K, floats);
            Array.Copy(V, copy.V, floats);
        }
        return copy;
    }

    public void Dispose()
    {
        if (_pooled)
        {
            _pooled = false;
            var k = K;
            var v = V;
            K = [];
            V = [];
            CapacityTokens = 0;
            if (k.Length > 0) KvPool.Return(k);
            if (v.Length > 0) KvPool.Return(v);
        }
    }
}

/// <summary>Per-sequence inference state holding KV caches, recurrent conv/SSM states, and optional GPU slot binding.</summary>
public sealed class LlmSequenceState : IDisposable
{
    public LlmHyperParams Params { get; }
    public int MaxContextTokens { get; }
    public int TokenCount { get; internal set; }

    // Indexed by layer index; null for recurrent or KV-shared layers.
    public LlmLayerKvCache[] KvLayers { get; }
    // Indexed by layer index; non-null for recurrent layers (Qwen3.5 Conv1D / LFM2 ShortConv).
    public float[][] ConvStates { get; }
    // Indexed by layer index; non-null for Qwen3.5 Gated DeltaNet layers ([nVHeads * headDim * headDim]).
    public float[][] SsmStates { get; }

    /// <summary>Optional GPU cache slot ID when attached to VulkanComputeBackend (-1 if host-only).</summary>
    internal int GpuSlotId { get; set; } = -1;
    internal Action<int> OnDisposeGpuSlot { get; set; }
    private bool _disposed;

    public LlmSequenceState(LlmHyperParams hparams, int maxContextTokens, int initialCapacity = 256)
        : this(hparams, maxContextTokens, initialCapacity, skipKvZeroInit: false)
    {
    }

    private LlmSequenceState(LlmHyperParams hparams, int maxContextTokens, int initialCapacity, bool skipKvZeroInit)
    {
        Params = hparams;
        MaxContextTokens = maxContextTokens;
        KvLayers = new LlmLayerKvCache[hparams.BlockCount];
        ConvStates = new float[hparams.BlockCount][];
        SsmStates = new float[hparams.BlockCount][];

        for (var il = 0; il < hparams.BlockCount; il++)
        {
            if (hparams.HasOwnKv(il))
            {
                var kvDim = hparams.HeadCountKv(il) * hparams.HeadDim(il);
                KvLayers[il] = new LlmLayerKvCache(kvDim, maxContextTokens, initialCapacity, skipZeroInit: skipKvZeroInit);
            }
            else if (hparams.IsRecurrentLayer[il])
            {
                if (hparams.Architecture == LlmArchitectureKind.Qwen35)
                {
                    var keyDim = hparams.SsmStateSize * hparams.SsmGroupCount;
                    var valDim = hparams.SsmStateSize * hparams.SsmTimeStepRank;
                    var convDim = keyDim * 2 + valDim;
                    ConvStates[il] = new float[convDim * (hparams.SsmConvKernel - 1)];
                    SsmStates[il] = new float[hparams.SsmTimeStepRank * hparams.SsmStateSize * hparams.SsmStateSize];
                }
                else if (hparams.Architecture == LlmArchitectureKind.Lfm2)
                {
                    ConvStates[il] = new float[hparams.EmbeddingLength * (hparams.ShortConvLCache - 1)];
                }
            }
        }
    }

    private LlmSequenceState(LlmHyperParams hparams, int maxContextTokens, int tokenCount, LlmLayerKvCache[] kvLayers, float[][] convStates, float[][] ssmStates)
    {
        Params = hparams;
        MaxContextTokens = maxContextTokens;
        TokenCount = tokenCount;
        KvLayers = kvLayers;
        ConvStates = convStates;
        SsmStates = ssmStates;
    }

    public void EnsureKvCapacity(int requiredTokens)
    {
        for (var il = 0; il < KvLayers.Length; il++)
            KvLayers[il]?.EnsureCapacity(requiredTokens);
    }

    /// <summary>Rewind KV sequence length back to <paramref name="newTokenCount"/> in O(1).</summary>
    public void Rewind(int newTokenCount)
    {
        if (newTokenCount < 0 || newTokenCount > TokenCount)
            throw new ArgumentOutOfRangeException(nameof(newTokenCount));
        if (newTokenCount == TokenCount) return;
        if (Params.HasAnyRecurrentLayer && newTokenCount > 0)
            throw new InvalidOperationException("Hybrid recurrent sequences cannot partially rewind; fork from a checkpoint or reset to 0.");
        TokenCount = newTokenCount;
        if (newTokenCount == 0)
        {
            for (var il = 0; il < ConvStates.Length; il++)
            {
                if (ConvStates[il] != null) Array.Clear(ConvStates[il]);
                if (SsmStates[il] != null) Array.Clear(SsmStates[il]);
            }
        }
    }

    /// <summary>Create an independent deep copy of this sequence state (used to fork from shared system prefix).</summary>
    public LlmSequenceState Fork()
    {
        var kv = new LlmLayerKvCache[KvLayers.Length];
        var conv = new float[ConvStates.Length][];
        var ssm = new float[SsmStates.Length][];
        for (var il = 0; il < KvLayers.Length; il++)
        {
            if (KvLayers[il] != null) kv[il] = KvLayers[il].Clone(TokenCount);
            if (ConvStates[il] != null) conv[il] = (float[])ConvStates[il].Clone();
            if (SsmStates[il] != null) ssm[il] = (float[])SsmStates[il].Clone();
        }
        return new LlmSequenceState(Params, MaxContextTokens, TokenCount, kv, conv, ssm);
    }

    private unsafe struct CheckpointTask
    {
        public byte* Buffer;
        public float** KPtrs;
        public float** VPtrs;
        public int* DataOffsets;
        public int* Floats;
        public int Count;
        public bool Serialize;
    }

    private static unsafe void CheckpointWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(CheckpointTask*)state;
        for (var i = tid; i < s.Count; i += nThreads)
        {
            var floats = s.Floats[i];
            var pDst = s.Buffer + s.DataOffsets[i];
            if (s.Serialize)
            {
                Kernels.GgmlQuant.Fp32ToFp16Bulk(s.KPtrs[i], (ushort*)pDst, floats);
                Kernels.GgmlQuant.Fp32ToFp16Bulk(s.VPtrs[i], (ushort*)(pDst + floats * 2), floats);
            }
            else
            {
                Kernels.GgmlQuant.Fp16ToFp32Bulk((ushort*)pDst, s.KPtrs[i], floats);
                Kernels.GgmlQuant.Fp16ToFp32Bulk((ushort*)(pDst + floats * 2), s.VPtrs[i], floats);
            }
        }
    }

    private static unsafe void RunCheckpointPinned(
        LlmLayerKvCache[] kvLayers, int* layerIndices, int* dataOffsets, int* floatsArr,
        int baseIdx, int localIdx, int count,
        float** kPtrs, float** vPtrs, byte* bufPtr, bool serialize)
    {
        if (localIdx == count)
        {
            var task = new CheckpointTask
            {
                Buffer = bufPtr, KPtrs = kPtrs, VPtrs = vPtrs,
                DataOffsets = dataOffsets + baseIdx, Floats = floatsArr + baseIdx,
                Count = count, Serialize = serialize
            };
            var threads = Math.Min(count, Math.Max(1, Environment.ProcessorCount / 2));
            if (threads <= 1)
                CheckpointWorker(0, 1, &task);
            else
                Kernels.CpuWorkerPool.Shared.Run(threads, &CheckpointWorker, &task);
            return;
        }
        var layer = kvLayers[layerIndices[baseIdx + localIdx]];
        fixed (float* pk = layer.K)
        fixed (float* pv = layer.V)
        {
            kPtrs[localIdx] = pk;
            vPtrs[localIdx] = pv;
            RunCheckpointPinned(kvLayers, layerIndices, dataOffsets, floatsArr, baseIdx, localIdx + 1, count, kPtrs, vPtrs, bufPtr, serialize);
        }
    }

    /// <summary>Serialize the active prefix up to <paramref name="prefixTokens"/> into a compact FP16 byte snapshot for RAM caching.</summary>
    public unsafe byte[] SerializeCheckpoint(int prefixTokens)
    {
        if (prefixTokens < 0 || prefixTokens > TokenCount)
            throw new ArgumentOutOfRangeException(nameof(prefixTokens));

        var nLayers = KvLayers.Length;
        Span<int> activeIndices = nLayers <= 256 ? stackalloc int[nLayers] : new int[nLayers];
        Span<int> dataOffsets = nLayers <= 256 ? stackalloc int[nLayers] : new int[nLayers];
        Span<int> floatsArr = nLayers <= 256 ? stackalloc int[nLayers] : new int[nLayers];
        var activeCount = 0;
        var totalBytes = 12L;
        for (var il = 0; il < nLayers; il++)
        {
            if (KvLayers[il] != null)
            {
                var floats = prefixTokens * KvLayers[il].KvDim;
                activeIndices[activeCount] = il;
                dataOffsets[activeCount] = checked((int)(totalBytes + 4));
                floatsArr[activeCount] = floats;
                activeCount++;
                totalBytes += 4 + (long)floats * 2 * sizeof(ushort);
            }
        }

        // Uninitialized allocation avoids OS/GC zero-fill on LOH buffer immediately overwritten in full (MEM-04).
        var buffer = GC.AllocateUninitializedArray<byte>(checked((int)totalBytes));
        var span = buffer.AsSpan();
        BinaryPrimitives.WriteUInt32LittleEndian(span[0..4], 0x4B564353u); // "SCVK"
        BinaryPrimitives.WriteInt32LittleEndian(span[4..8], prefixTokens);
        BinaryPrimitives.WriteInt32LittleEndian(span[8..12], nLayers);

        for (var i = 0; i < activeCount; i++)
            BinaryPrimitives.WriteInt32LittleEndian(span.Slice(dataOffsets[i] - 4, 4), activeIndices[i]);

        if (activeCount > 0 && prefixTokens > 0)
        {
            const int MaxPinChunk = 32;
            float** kPtrs = stackalloc float*[MaxPinChunk];
            float** vPtrs = stackalloc float*[MaxPinChunk];
            fixed (byte* pBuf = buffer)
            fixed (int* pIdx = activeIndices, pOff = dataOffsets, pFl = floatsArr)
            {
                for (var b0 = 0; b0 < activeCount; b0 += MaxPinChunk)
                {
                    var cnt = Math.Min(MaxPinChunk, activeCount - b0);
                    RunCheckpointPinned(KvLayers, pIdx, pOff, pFl, b0, 0, cnt, kPtrs, vPtrs, pBuf, serialize: true);
                }
            }
        }
        return buffer;
    }

    /// <summary>Restore a sequence state from a RAM checkpoint produced by <see cref="SerializeCheckpoint"/>.</summary>
    public static unsafe LlmSequenceState DeserializeCheckpoint(LlmHyperParams hparams, int maxContextTokens, byte[] snapshot)
    {
        var span = snapshot.AsSpan();
        if (span.Length < 12 || BinaryPrimitives.ReadUInt32LittleEndian(span[0..4]) != 0x4B564353u)
            throw new InvalidDataException("Invalid LLM KV cache snapshot header.");

        var prefixTokens = BinaryPrimitives.ReadInt32LittleEndian(span[4..8]);
        var layerCount = BinaryPrimitives.ReadInt32LittleEndian(span[8..12]);
        if (layerCount != hparams.BlockCount || prefixTokens > maxContextTokens)
            throw new InvalidDataException("LLM KV cache snapshot does not match model geometry.");

        // Skip zero-fill on KV arrays immediately populated from snapshot (MEM-04).
        var state = new LlmSequenceState(hparams, maxContextTokens, Math.Max(64, prefixTokens), skipKvZeroInit: true);
        state.TokenCount = prefixTokens;

        Span<int> layerIndices = layerCount <= 256 ? stackalloc int[layerCount] : new int[layerCount];
        Span<int> dataOffsets = layerCount <= 256 ? stackalloc int[layerCount] : new int[layerCount];
        Span<int> floatsArr = layerCount <= 256 ? stackalloc int[layerCount] : new int[layerCount];
        var entryCount = 0;
        var pos = 12;
        while (pos < span.Length)
        {
            var il = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(pos, 4));
            pos += 4;
            var layer = state.KvLayers[il] ?? throw new InvalidDataException($"Snapshot contains KV for non-KV layer {il}.");
            var floats = prefixTokens * layer.KvDim;
            layerIndices[entryCount] = il;
            dataOffsets[entryCount] = pos;
            floatsArr[entryCount] = floats;
            entryCount++;
            pos += floats * 4;
        }

        if (entryCount > 0 && prefixTokens > 0)
        {
            const int MaxPinChunk = 32;
            float** kPtrs = stackalloc float*[MaxPinChunk];
            float** vPtrs = stackalloc float*[MaxPinChunk];
            fixed (byte* pSnap = snapshot)
            fixed (int* pIdx = layerIndices, pOff = dataOffsets, pFl = floatsArr)
            {
                for (var b0 = 0; b0 < entryCount; b0 += MaxPinChunk)
                {
                    var cnt = Math.Min(MaxPinChunk, entryCount - b0);
                    RunCheckpointPinned(state.KvLayers, pIdx, pOff, pFl, b0, 0, cnt, kPtrs, vPtrs, pSnap, serialize: false);
                }
            }
        }
        return state;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (GpuSlotId >= 0)
        {
            var slot = GpuSlotId;
            GpuSlotId = -1;
            OnDisposeGpuSlot?.Invoke(slot);
        }
        for (var il = 0; il < KvLayers.Length; il++)
            KvLayers[il]?.Dispose();
    }
}
