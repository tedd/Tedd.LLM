// Purpose: manage per-sequence KV cache and recurrent state (ShortConv / Gated DeltaNet) with fork, rewind, and RAM snapshot serialization.
// Responsibilities: allocate bounded lazy KV capacity per own-KV layer, support O(1) prefix rewind, fast deep fork from shared prefix, and compact binary RAM snapshots.
// Design intent: gives prefix-caching callers exact prefix reuse, hot-slot pooling, and RAM checkpointing without any native llama.cpp context allocation limits.
using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Tedd.LLM.Model;

/// <summary>Per-layer key/value ring or linear cache owned by one <see cref="LlmSequenceState"/>.</summary>
public sealed class LlmLayerKvCache : IDisposable
{
    // Dedicated pools with 256 arrays/bucket handle up to 128-layer models (K+V) without LOH churn or Gen2 GC stalls.
    private static readonly ArrayPool<float> KvPool = ArrayPool<float>.Create(16 * 1024 * 1024, 256);
    private static readonly ArrayPool<ushort> KvPool16 = ArrayPool<ushort>.Create(16 * 1024 * 1024, 256);

    public readonly int KvDim;
    public readonly int MaxTokens;
    private float[] _k = [], _v = [];
    private ushort[] _k16 = [], _v16 = [];
    private bool _pooled;

    /// <summary>Element type of the stored rows.</summary>
    public KvCacheType Type { get; }

    /// <summary>FP32 key rows. Empty when <see cref="Type"/> is <see cref="KvCacheType.F16"/>.</summary>
    public float[] K => _k;

    /// <summary>FP32 value rows. Empty when <see cref="Type"/> is <see cref="KvCacheType.F16"/>.</summary>
    public float[] V => _v;

    /// <summary>FP16 key rows (IEEE half bits). Empty when <see cref="Type"/> is <see cref="KvCacheType.F32"/>.</summary>
    public ushort[] K16 => _k16;

    /// <summary>FP16 value rows (IEEE half bits). Empty when <see cref="Type"/> is <see cref="KvCacheType.F32"/>.</summary>
    public ushort[] V16 => _v16;

    public int CapacityTokens { get; private set; }

    /// <summary>First byte of the key rows, for pinning independent of <see cref="Type"/>.</summary>
    internal ref byte KData => ref DataOf(_k, _k16);

    /// <summary>First byte of the value rows, for pinning independent of <see cref="Type"/>.</summary>
    internal ref byte VData => ref DataOf(_v, _v16);

    public LlmLayerKvCache(int kvDim, int maxTokens, int initialCapacity = 256, bool skipZeroInit = false)
        : this(kvDim, maxTokens, KvCacheType.F32, initialCapacity)
    {
    }

    public LlmLayerKvCache(int kvDim, int maxTokens, KvCacheType type, int initialCapacity = 256)
    {
        KvDim = kvDim;
        MaxTokens = maxTokens;
        Type = type;
        if (initialCapacity > 0) Grow(Math.Min(maxTokens, Math.Max(64, initialCapacity)));
    }

    public void EnsureCapacity(int requiredTokens)
    {
        if (requiredTokens <= CapacityTokens) return;
        var next = CapacityTokens > 0 ? CapacityTokens : Math.Min(MaxTokens, 64);
        while (next < requiredTokens && next < MaxTokens) next = Math.Min(MaxTokens, next * 2);
        if (next < requiredTokens)
            throw new InvalidOperationException($"KV cache exceeded configured context limit ({MaxTokens} tokens).");
        Grow(next);
    }

    private void Grow(int tokens)
    {
        var used = CapacityTokens * KvDim;
        var length = tokens * KvDim;
        if (Type == KvCacheType.F16)
        {
            GrowArray(KvPool16, ref _k16, used, length, _pooled);
            GrowArray(KvPool16, ref _v16, used, length, _pooled);
        }
        else
        {
            GrowArray(KvPool, ref _k, used, length, _pooled);
            GrowArray(KvPool, ref _v, used, length, _pooled);
        }
        CapacityTokens = tokens;
        _pooled = true;
    }

    private static void GrowArray<T>(ArrayPool<T> pool, ref T[] array, int used, int length, bool pooled)
    {
        var next = pool.Rent(length);
        if (used > 0) Array.Copy(array, next, used);
        if (pooled) pool.Return(array);
        array = next;
    }

    // A null reference while there is no storage: "fixed" then gives a null pointer, as it does for an empty array.
    private ref byte DataOf(float[] f32, ushort[] f16)
    {
        if (CapacityTokens == 0) return ref Unsafe.NullRef<byte>();
        return ref Type == KvCacheType.F16
            ? ref Unsafe.As<ushort, byte>(ref MemoryMarshal.GetArrayDataReference(f16))
            : ref Unsafe.As<float, byte>(ref MemoryMarshal.GetArrayDataReference(f32));
    }

    public LlmLayerKvCache Clone(int activeTokens)
    {
        var copy = new LlmLayerKvCache(KvDim, MaxTokens, Type, Math.Max(64, activeTokens));
        var elements = activeTokens * KvDim;
        if (elements > 0)
        {
            if (Type == KvCacheType.F16)
            {
                Array.Copy(_k16, copy._k16, elements);
                Array.Copy(_v16, copy._v16, elements);
            }
            else
            {
                Array.Copy(_k, copy._k, elements);
                Array.Copy(_v, copy._v, elements);
            }
        }
        return copy;
    }

    public void Dispose()
    {
        if (!_pooled) return;
        _pooled = false;
        CapacityTokens = 0;
        ReturnArray(KvPool, ref _k);
        ReturnArray(KvPool, ref _v);
        ReturnArray(KvPool16, ref _k16);
        ReturnArray(KvPool16, ref _v16);
    }

    private static void ReturnArray<T>(ArrayPool<T> pool, ref T[] array)
    {
        var old = array;
        array = [];
        if (old.Length > 0) pool.Return(old);
    }
}

/// <summary>Per-sequence inference state holding KV caches, recurrent conv/SSM states, and optional GPU slot binding.</summary>
public sealed class LlmSequenceState : IDisposable
{
    public LlmHyperParams Params { get; }
    public int MaxContextTokens { get; }
    public int TokenCount { get; internal set; }

    /// <summary>Element type of the host KV cache. Not used while the sequence is attached to a GPU slot.</summary>
    public KvCacheType KvCacheType { get; }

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
        : this(hparams, maxContextTokens, KvCacheType.F32, initialCapacity)
    {
    }

    public LlmSequenceState(LlmHyperParams hparams, int maxContextTokens, KvCacheType kvCacheType, int initialCapacity = 256)
    {
        Params = hparams;
        MaxContextTokens = maxContextTokens;
        KvCacheType = kvCacheType;
        KvLayers = new LlmLayerKvCache[hparams.BlockCount];
        ConvStates = new float[hparams.BlockCount][];
        SsmStates = new float[hparams.BlockCount][];

        for (var il = 0; il < hparams.BlockCount; il++)
        {
            if (hparams.HasOwnKv(il))
            {
                var kvDim = hparams.HeadCountKv(il) * hparams.HeadDim(il);
                KvLayers[il] = new LlmLayerKvCache(kvDim, maxContextTokens, kvCacheType, initialCapacity);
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

    private LlmSequenceState(LlmHyperParams hparams, int maxContextTokens, KvCacheType kvCacheType, int tokenCount, LlmLayerKvCache[] kvLayers, float[][] convStates, float[][] ssmStates)
    {
        Params = hparams;
        MaxContextTokens = maxContextTokens;
        KvCacheType = kvCacheType;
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
        return new LlmSequenceState(Params, MaxContextTokens, KvCacheType, TokenCount, kv, conv, ssm);
    }

    private unsafe struct CheckpointTask
    {
        public byte* Buffer;
        public byte** KPtrs;
        public byte** VPtrs;
        public int* DataOffsets;
        public int* Floats;
        public int Count;
        public bool Serialize;
        public bool KvF16;
    }

    private static unsafe void CheckpointWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(CheckpointTask*)state;
        for (var i = tid; i < s.Count; i += nThreads)
        {
            var floats = s.Floats[i];
            var pK = s.Buffer + s.DataOffsets[i];
            var pV = pK + (long)floats * sizeof(ushort);
            if (s.KvF16)
            {
                // The snapshot format is FP16, thus an FP16 cache is saved and restored without rounding.
                var bytes = (long)floats * sizeof(ushort);
                Buffer.MemoryCopy(s.Serialize ? s.KPtrs[i] : pK, s.Serialize ? pK : s.KPtrs[i], bytes, bytes);
                Buffer.MemoryCopy(s.Serialize ? s.VPtrs[i] : pV, s.Serialize ? pV : s.VPtrs[i], bytes, bytes);
                if (!s.Serialize)
                {
                    // A snapshot of an FP32 cache can contain Inf for values beyond the FP16 range.
                    Kernels.GgmlQuant.SaturateFp16((ushort*)s.KPtrs[i], floats);
                    Kernels.GgmlQuant.SaturateFp16((ushort*)s.VPtrs[i], floats);
                }
            }
            else if (s.Serialize)
            {
                Kernels.GgmlQuant.Fp32ToFp16Bulk((float*)s.KPtrs[i], (ushort*)pK, floats);
                Kernels.GgmlQuant.Fp32ToFp16Bulk((float*)s.VPtrs[i], (ushort*)pV, floats);
            }
            else
            {
                Kernels.GgmlQuant.Fp16ToFp32Bulk((ushort*)pK, (float*)s.KPtrs[i], floats);
                Kernels.GgmlQuant.Fp16ToFp32Bulk((ushort*)pV, (float*)s.VPtrs[i], floats);
            }
        }
    }

    private static unsafe void RunCheckpointPinned(
        LlmLayerKvCache[] kvLayers, int* layerIndices, int* dataOffsets, int* floatsArr,
        int baseIdx, int localIdx, int count,
        byte** kPtrs, byte** vPtrs, byte* bufPtr, bool serialize)
    {
        if (localIdx == count)
        {
            var task = new CheckpointTask
            {
                Buffer = bufPtr, KPtrs = kPtrs, VPtrs = vPtrs,
                DataOffsets = dataOffsets + baseIdx, Floats = floatsArr + baseIdx,
                Count = count, Serialize = serialize,
                KvF16 = kvLayers[layerIndices[baseIdx]].Type == KvCacheType.F16
            };
            var threads = Math.Min(count, Math.Max(1, Environment.ProcessorCount / 2));
            if (threads <= 1)
                CheckpointWorker(0, 1, &task);
            else
                Kernels.CpuWorkerPool.Shared.Run(threads, &CheckpointWorker, &task);
            return;
        }
        var layer = kvLayers[layerIndices[baseIdx + localIdx]];
        fixed (byte* pk = &layer.KData)
        fixed (byte* pv = &layer.VData)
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
                if (prefixTokens > KvLayers[il].CapacityTokens)
                    throw new InvalidOperationException("The sequence has no KV data in host memory: it is disposed or attached to a GPU slot.");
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
            byte** kPtrs = stackalloc byte*[MaxPinChunk];
            byte** vPtrs = stackalloc byte*[MaxPinChunk];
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
    public static LlmSequenceState DeserializeCheckpoint(LlmHyperParams hparams, int maxContextTokens, byte[] snapshot) =>
        DeserializeCheckpoint(hparams, maxContextTokens, snapshot, KvCacheType.F32);

    /// <summary>Restore a sequence state with KV cache type <paramref name="kvCacheType"/> from a RAM checkpoint. Snapshots do not depend on the cache type.</summary>
    public static unsafe LlmSequenceState DeserializeCheckpoint(LlmHyperParams hparams, int maxContextTokens, byte[] snapshot, KvCacheType kvCacheType)
    {
        var span = snapshot.AsSpan();
        if (span.Length < 12 || BinaryPrimitives.ReadUInt32LittleEndian(span[0..4]) != 0x4B564353u)
            throw new InvalidDataException("Invalid LLM KV cache snapshot header.");

        var prefixTokens = BinaryPrimitives.ReadInt32LittleEndian(span[4..8]);
        var layerCount = BinaryPrimitives.ReadInt32LittleEndian(span[8..12]);
        if (layerCount != hparams.BlockCount || prefixTokens > maxContextTokens)
            throw new InvalidDataException("LLM KV cache snapshot does not match model geometry.");

        var state = new LlmSequenceState(hparams, maxContextTokens, kvCacheType, Math.Max(64, prefixTokens));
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
            byte** kPtrs = stackalloc byte*[MaxPinChunk];
            byte** vPtrs = stackalloc byte*[MaxPinChunk];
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
