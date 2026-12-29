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
    internal readonly KvLayout Layout;
    private float[] _k = [], _v = [];
    private ushort[] _k16 = [], _v16 = [];
    private bool _pooled;

    /// <summary>Element type of the stored rows.</summary>
    public KvCacheType Type { get; }

    /// <summary>FP32 key rows, in the order [chunk of 64 positions][KV head][position in the chunk][head size]. Empty when <see cref="Type"/> is <see cref="KvCacheType.F16"/>.</summary>
    public float[] K => _k;

    /// <summary>FP32 value rows, in the order of <see cref="K"/>. Empty when <see cref="Type"/> is <see cref="KvCacheType.F16"/>.</summary>
    public float[] V => _v;

    /// <summary>FP16 key rows (IEEE half bits), in the order of <see cref="K"/>. Empty when <see cref="Type"/> is <see cref="KvCacheType.F32"/>.</summary>
    public ushort[] K16 => _k16;

    /// <summary>FP16 value rows (IEEE half bits), in the order of <see cref="K"/>. Empty when <see cref="Type"/> is <see cref="KvCacheType.F32"/>.</summary>
    public ushort[] V16 => _v16;

    public int CapacityTokens { get; private set; }

    /// <summary>The array of the key rows, independent of <see cref="Type"/>.</summary>
    internal Array KArray => Type == KvCacheType.F16 ? _k16 : _k;

    /// <summary>The array of the value rows, independent of <see cref="Type"/>.</summary>
    internal Array VArray => Type == KvCacheType.F16 ? _v16 : _v;

    /// <summary>First byte of the key rows, for pinning independent of <see cref="Type"/>.</summary>
    internal ref byte KData => ref DataOf(_k, _k16);

    /// <summary>First byte of the value rows, for pinning independent of <see cref="Type"/>.</summary>
    internal ref byte VData => ref DataOf(_v, _v16);

    /// <summary>An FP32 cache for one KV head of size <paramref name="kvDim"/>.</summary>
    public LlmLayerKvCache(int kvDim, int maxTokens, int initialCapacity = 256, bool skipZeroInit = false)
        : this(kvDim, maxTokens, KvCacheType.F32, initialCapacity)
    {
    }

    /// <summary>A cache for one KV head of size <paramref name="kvDim"/>.</summary>
    public LlmLayerKvCache(int kvDim, int maxTokens, KvCacheType type, int initialCapacity = 256)
        : this(new KvLayout(1, kvDim, KvLayout.EngineChunkShift), maxTokens, type, initialCapacity)
    {
    }

    internal LlmLayerKvCache(KvLayout layout, int maxTokens, KvCacheType type, int initialCapacity)
    {
        Layout = layout;
        KvDim = layout.KvHeads * layout.HeadDim;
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
        // A larger cache keeps the order of the complete chunks.
        var used = Layout.Elements(CapacityTokens);
        var length = Layout.Elements(tokens);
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
        var copy = new LlmLayerKvCache(Layout, MaxTokens, Type, Math.Max(64, activeTokens));
        var elements = Layout.Elements(activeTokens);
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
    public int TokenCount
    {
        get => _tokenCount;
        internal set
        {
            _tokenCount = value;
            NextnEnd = Math.Min(NextnEnd, value); // The rows of removed tokens do not become valid again.
            var waiting = Math.Clamp(value - WaitingStart, 0, _waiting.Count);
            _waiting.RemoveRange(waiting, _waiting.Count - waiting);
            DraftSequence?.Limit(value);
        }
    }

    /// <summary>Element type of the host KV cache. Not used while the sequence is attached to a GPU slot.</summary>
    public KvCacheType KvCacheType { get; }

    // Indexed by layer index; null for recurrent or KV-shared layers.
    public LlmLayerKvCache[] KvLayers { get; }
    // Indexed by layer index; non-null for recurrent layers (Qwen3.5 Conv1D / LFM2 ShortConv).
    public float[][] ConvStates => _recurrent.Conv;
    // Indexed by layer index; non-null for Qwen3.5 Gated DeltaNet layers ([nVHeads * headDim * headDim]).
    public float[][] SsmStates => _recurrent.Ssm;
    private LlmRecurrentState _recurrent; // After TokenCount tokens, except inside of speculative decoding. The token count of the object itself is not used.

    /// <summary>Optional GPU cache slot ID when attached to VulkanComputeBackend (-1 if host-only).</summary>
    internal int GpuSlotId { get; set; } = -1;
    internal Action<int> OnDisposeGpuSlot { get; set; }
    private bool _disposed;
    private int _tokenCount;

    /// <summary>KV cache of the block for multi-token prediction, with the positions of the model. Null before the first pass that writes a row.</summary>
    internal LlmLayerKvCache NextnKv { get; set; }

    /// <summary>The rows of <see cref="NextnKv"/> from the first position up to the second one are valid.</summary>
    internal int NextnStart { get; set; }
    internal int NextnEnd { get; set; }

    // Tokens of shared passes, which did not write the rows of the block. Their hidden states follow the one of the token before them in _hidden.
    private readonly List<int> _waiting = [];
    internal int WaitingStart { get; private set; }
    internal ReadOnlySpan<int> WaitingTokens => System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_waiting);

    /// <summary>The rows of the waiting tokens are written. Only the state of the last one is necessary for the next row.</summary>
    internal void ClearWaiting()
    {
        _waiting.Clear();
        var embd = Params.EmbeddingLength;
        if (_hiddenCount <= 1) return;
        _hidden.AsSpan((_hiddenCount - 1) * embd, embd).CopyTo(_hidden);
        (_hiddenStart, _hiddenCount) = (_hiddenStart + _hiddenCount - 1, 1);
    }

    /// <summary>The number of hidden states in memory, for tests.</summary>
    internal int HiddenCount => _hiddenCount;

    /// <summary>Statistics of the text for the drafts of this block, or null. The sequence of an ordinary draft model has them too.</summary>
    internal VocabularyUse Vocabulary { get; set; }

    /// <summary>The sequence of an ordinary draft model for this text. Null before its first use, and in a copy of a sequence.</summary>
    internal DraftSequence DraftSequence { get; set; }

    // Normalized hidden states of successive tokens: those whose logits the last pass calculated. A draft model starts from them.
    private float[] _hidden = [];
    private int _hiddenStart, _hiddenCount;

    /// <summary>An empty sequence with the default KV cache type (<see cref="KvCacheType.F16"/>). <see cref="LlmEngine.CreateSequence"/> uses the type of the engine.</summary>
    public LlmSequenceState(LlmHyperParams hparams, int maxContextTokens, int initialCapacity = 256)
        : this(hparams, maxContextTokens, LlmEngineOptions.DefaultKvCacheType, initialCapacity)
    {
    }

    public LlmSequenceState(LlmHyperParams hparams, int maxContextTokens, KvCacheType kvCacheType, int initialCapacity = 256)
    {
        Params = hparams;
        MaxContextTokens = maxContextTokens;
        KvCacheType = kvCacheType;
        KvLayers = new LlmLayerKvCache[hparams.BlockCount];
        _recurrent = new LlmRecurrentState(hparams, isInitialized: true);

        for (var il = 0; il < hparams.BlockCount; il++)
        {
            if (hparams.HasOwnKv(il))
            {
                var layout = new KvLayout(hparams.HeadCountKv(il), hparams.HeadDim(il), KvLayout.EngineChunkShift);
                KvLayers[il] = new LlmLayerKvCache(layout, maxContextTokens, kvCacheType, initialCapacity);
            }
        }
    }

    private LlmSequenceState(LlmHyperParams hparams, int maxContextTokens, KvCacheType kvCacheType, int tokenCount, LlmLayerKvCache[] kvLayers, LlmRecurrentState recurrent)
    {
        Params = hparams;
        MaxContextTokens = maxContextTokens;
        KvCacheType = kvCacheType;
        TokenCount = tokenCount;
        KvLayers = kvLayers;
        _recurrent = recurrent;
    }

    /// <summary>Copy the hidden states of the tokens from position <paramref name="start"/> on. An empty list removes the states of an earlier pass.</summary>
    internal void KeepHidden(int start, ReadOnlySpan<float> states)
    {
        if (_hidden.Length < states.Length) _hidden = new float[states.Length];
        states.CopyTo(_hidden);
        _hiddenStart = start;
        _hiddenCount = states.Length / Params.EmbeddingLength;
    }

    /// <summary>Keep a token of a shared pass and its hidden state until the block writes its row.</summary>
    internal void AddWaiting(int position, int token, ReadOnlySpan<float> state)
    {
        if (_waiting.Count == 0) WaitingStart = position;
        _waiting.Add(token);
        var row = position - _hiddenStart;
        if (row < 0 || row > _hiddenCount) (_hiddenStart, row) = (position, 0);
        _hiddenCount = row + 1; // The states of removed tokens end here.
        var end = _hiddenCount * state.Length;
        if (_hidden.Length < end) Array.Resize(ref _hidden, Math.Max(end, 2 * _hidden.Length));
        state.CopyTo(_hidden.AsSpan(row * state.Length));
    }

    /// <summary>The normalized hidden state of the last token, or an empty list if the last pass did not calculate it.</summary>
    internal ReadOnlySpan<float> LastHidden => HiddenAt(TokenCount - 1);

    /// <summary>The normalized hidden state of the token at <paramref name="position"/>, or an empty list if the last pass did not calculate it.</summary>
    internal ReadOnlySpan<float> HiddenAt(int position)
    {
        var row = position - _hiddenStart;
        return (uint)row < (uint)_hiddenCount ? _hidden.AsSpan(row * Params.EmbeddingLength, Params.EmbeddingLength) : default;
    }

    public void EnsureKvCapacity(int requiredTokens)
    {
        for (var il = 0; il < KvLayers.Length; il++)
            KvLayers[il]?.EnsureCapacity(requiredTokens);
        NextnKv?.EnsureCapacity(requiredTokens);
    }

    /// <summary>Rewind KV sequence length back to <paramref name="newTokenCount"/> in O(1).</summary>
    public void Rewind(int newTokenCount)
    {
        if (newTokenCount < 0 || newTokenCount > TokenCount)
            throw new ArgumentOutOfRangeException(nameof(newTokenCount));
        // A pass that failed can leave a recurrent state without a token, thus 0 always clears it.
        if (newTokenCount == TokenCount && (newTokenCount > 0 || !Params.HasAnyRecurrentLayer)) return;
        if (Params.HasAnyRecurrentLayer && newTokenCount > 0)
            throw new InvalidOperationException("Hybrid recurrent sequences cannot partially rewind without a saved recurrent state; use a saved state or reset to 0.");
        TokenCount = newTokenCount;
        if (newTokenCount == 0) _recurrent.Clear();
    }

    /// <summary>Copy the state of the recurrent layers, so that the sequence can go back to its present length later.</summary>
    public LlmRecurrentState SaveRecurrentState()
    {
        if (GpuSlotId >= 0) throw new NotSupportedException("The recurrent state of a GPU sequence cannot be saved.");
        var saved = new LlmRecurrentState(Params) { TokenCount = TokenCount };
        saved.CopyFrom(_recurrent);
        return saved;
    }

    /// <summary>The same in the memory of <paramref name="saved"/>, if it is not null.</summary>
    internal void SaveRecurrentState(ref LlmRecurrentState saved)
    {
        saved ??= new LlmRecurrentState(Params);
        saved.CopyFrom(_recurrent);
        saved.TokenCount = TokenCount;
    }

    /// <summary>Go back to the position of <paramref name="saved"/>, which must come from the same tokens. This also works for models without recurrent layers.</summary>
    public void Rewind(LlmRecurrentState saved)
    {
        CheckSaved(saved);
        _recurrent.CopyFrom(saved);
        TokenCount = saved.TokenCount;
    }

    /// <summary>Use another object for the state of the recurrent layers, which has the state after the present tokens. The caller gets the old object.</summary>
    internal void ExchangeRecurrentState(ref LlmRecurrentState state) => (_recurrent, state) = (state, _recurrent);

    private void CheckSaved(LlmRecurrentState saved)
    {
        ArgumentNullException.ThrowIfNull(saved);
        if (GpuSlotId >= 0) throw new NotSupportedException("A GPU sequence cannot use a saved recurrent state.");
        if (!ReferenceEquals(saved.Params, Params)) throw new ArgumentException("The recurrent state is from another model.", nameof(saved));
        if (saved.TokenCount > TokenCount) throw new ArgumentOutOfRangeException(nameof(saved), "The sequence has fewer tokens than the recurrent state.");
    }

    /// <summary>Create an independent deep copy of this sequence state (used to fork from shared system prefix).</summary>
    public LlmSequenceState Fork() => Fork(TokenCount);

    /// <summary>Create an independent deep copy of the first <paramref name="prefixTokens"/> tokens. Recurrent layers permit only a copy of all tokens.</summary>
    public LlmSequenceState Fork(int prefixTokens)
    {
        if (prefixTokens < 0 || prefixTokens > TokenCount)
            throw new ArgumentOutOfRangeException(nameof(prefixTokens));
        if (Params.HasAnyRecurrentLayer && prefixTokens != TokenCount)
            throw new InvalidOperationException("Hybrid recurrent sequences have no state for a shorter prefix.");
        return Copy(prefixTokens, null);
    }

    /// <summary>Create an independent deep copy of the first tokens of this sequence, up to the position of <paramref name="saved"/>.</summary>
    public LlmSequenceState Fork(LlmRecurrentState saved)
    {
        CheckSaved(saved);
        return Copy(saved.TokenCount, saved);
    }

    // The recurrent state of the copy comes from `saved`, or from this sequence.
    private LlmSequenceState Copy(int prefixTokens, LlmRecurrentState saved)
    {
        var recurrent = new LlmRecurrentState(Params);
        recurrent.CopyFrom(saved ?? _recurrent);
        var copy = new LlmSequenceState(Params, MaxContextTokens, KvCacheType, prefixTokens, [.. KvLayers.Select(kv => kv?.Clone(prefixTokens))], recurrent);
        var rows = Math.Min(NextnEnd, prefixTokens);
        var isWaiting = _waiting.Count > 0 && WaitingStart < prefixTokens;
        if (NextnStart < rows && rows == (isWaiting ? WaitingStart : prefixTokens))
        {
            copy.NextnKv = NextnKv.Clone(rows);
            (copy.NextnStart, copy.NextnEnd) = (NextnStart, rows);
        }
        if (isWaiting)
        {
            copy.KeepHidden(_hiddenStart, _hidden.AsSpan(0, Math.Min(_hiddenCount, prefixTokens - _hiddenStart) * Params.EmbeddingLength));
            copy._waiting.AddRange(_waiting[..(prefixTokens - WaitingStart)]);
            copy.WaitingStart = WaitingStart;
        }
        else if (prefixTokens == TokenCount && !LastHidden.IsEmpty) copy.KeepHidden(TokenCount - 1, LastHidden);
        copy.Vocabulary = Vocabulary?.Clone();
        return copy;
    }

    private unsafe struct CheckpointTask
    {
        public byte* Buffer;
        public byte** KPtrs;
        public byte** VPtrs;
        public KvLayout* Layouts;
        public int* DataOffsets;
        public int Count;
        public int Tokens;
        public int SnapshotTokens;
        public bool Serialize;
        public bool KvF16;
    }

    // The snapshot has plain FP16 rows [position][KV head][head size]: all K rows of a layer, then all V rows.
    private static unsafe void CheckpointWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(CheckpointTask*)state;
        for (var i = tid; i < s.Count; i += nThreads)
        {
            var layout = s.Layouts[i];
            var pK = (ushort*)(s.Buffer + s.DataOffsets[i]);
            var pV = pK + (long)s.SnapshotTokens * layout.KvHeads * layout.HeadDim;
            for (var p = 0; p < s.Tokens; p++)
            {
                for (var h = 0; h < layout.KvHeads; h++, pK += layout.HeadDim, pV += layout.HeadDim)
                {
                    var offset = layout.Offset(p, h);
                    CopyCheckpointRow(ref s, s.KPtrs[i], offset, pK, layout.HeadDim);
                    CopyCheckpointRow(ref s, s.VPtrs[i], offset, pV, layout.HeadDim);
                }
            }
        }
    }

    private static unsafe void CopyCheckpointRow(ref CheckpointTask s, byte* cache, long offset, ushort* snapshot, int n)
    {
        if (s.KvF16)
        {
            // An FP16 cache is saved and restored without rounding.
            var row = (ushort*)cache + offset;
            var bytes = n * (long)sizeof(ushort);
            Buffer.MemoryCopy(s.Serialize ? row : snapshot, s.Serialize ? snapshot : row, bytes, bytes);
            // A snapshot of an FP32 cache can contain Inf for values beyond the FP16 range.
            if (!s.Serialize) Kernels.GgmlQuant.SaturateFp16(row, n);
        }
        else if (s.Serialize) Kernels.GgmlQuant.Fp32ToFp16Bulk((float*)cache + offset, snapshot, n);
        else Kernels.GgmlQuant.Fp16ToFp32Bulk(snapshot, (float*)cache + offset, n);
    }

    private static unsafe void RunCheckpointPinned(
        LlmLayerKvCache[] kvLayers, int* layerIndices, int* dataOffsets, int tokens, int snapshotTokens,
        int baseIdx, int localIdx, int count,
        byte** kPtrs, byte** vPtrs, KvLayout* layouts, byte* bufPtr, bool serialize)
    {
        if (localIdx == count)
        {
            var task = new CheckpointTask
            {
                Buffer = bufPtr, KPtrs = kPtrs, VPtrs = vPtrs, Layouts = layouts,
                DataOffsets = dataOffsets + baseIdx, Tokens = tokens, SnapshotTokens = snapshotTokens,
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
            layouts[localIdx] = layer.Layout;
            RunCheckpointPinned(kvLayers, layerIndices, dataOffsets, tokens, snapshotTokens, baseIdx, localIdx + 1, count, kPtrs, vPtrs, layouts, bufPtr, serialize);
        }
    }

    /// <summary>Return the number of tokens stored in a checkpoint produced by <see cref="SerializeCheckpoint(int)"/>.</summary>
    public static int GetCheckpointTokenCount(ReadOnlySpan<byte> snapshot)
    {
        if (snapshot.Length < 12 || BinaryPrimitives.ReadUInt32LittleEndian(snapshot[0..4]) != 0x4B564353u)
            throw new InvalidDataException("Invalid LLM KV cache snapshot header.");
        var tokens = BinaryPrimitives.ReadInt32LittleEndian(snapshot[4..8]);
        if (tokens < 0)
            throw new InvalidDataException("Invalid LLM KV cache snapshot token count.");
        return tokens;
    }

    /// <summary>Exact byte size of a checkpoint for <paramref name="prefixTokens"/> tokens of <paramref name="hparams"/>.</summary>
    public static long GetCheckpointByteSize(LlmHyperParams hparams, int prefixTokens)
    {
        ArgumentNullException.ThrowIfNull(hparams);
        if (prefixTokens < 0) throw new ArgumentOutOfRangeException(nameof(prefixTokens));
        var totalBytes = 12L;
        for (var il = 0; il < hparams.BlockCount; il++)
        {
            if (hparams.HasOwnKv(il))
                totalBytes += 4 + (long)prefixTokens * hparams.HeadCountKv(il) * hparams.HeadDim(il) * 2 * sizeof(ushort);
        }
        if (prefixTokens > 0) totalBytes += LlmRecurrentState.SnapshotBytes(hparams);
        return totalBytes;
    }

    /// <summary>Serialize all evaluated tokens of this sequence into a compact FP16 byte snapshot for RAM or disk caching.</summary>
    public byte[] SerializeCheckpoint() => SerializeCheckpoint(TokenCount);

    /// <summary>
    /// Serialize the active prefix up to <paramref name="prefixTokens"/> into a compact FP16 byte snapshot for RAM caching. The state of recurrent layers is stored
    /// without rounding, and exists only for all tokens of the sequence.
    /// </summary>
    public unsafe byte[] SerializeCheckpoint(int prefixTokens)
    {
        if (prefixTokens < 0 || prefixTokens > TokenCount)
            throw new ArgumentOutOfRangeException(nameof(prefixTokens));
        CheckSnapshotLength(Params, TokenCount, prefixTokens);

        var nLayers = KvLayers.Length;
        Span<int> activeIndices = nLayers <= 256 ? stackalloc int[nLayers] : new int[nLayers];
        Span<int> dataOffsets = nLayers <= 256 ? stackalloc int[nLayers] : new int[nLayers];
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
                activeCount++;
                totalBytes += 4 + (long)floats * 2 * sizeof(ushort);
            }
        }

        var recurrentOffset = totalBytes;
        if (prefixTokens > 0) totalBytes += LlmRecurrentState.SnapshotBytes(Params);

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
            KvLayout* layouts = stackalloc KvLayout[MaxPinChunk];
            fixed (byte* pBuf = buffer)
            fixed (int* pIdx = activeIndices, pOff = dataOffsets)
            {
                for (var b0 = 0; b0 < activeCount; b0 += MaxPinChunk)
                {
                    var cnt = Math.Min(MaxPinChunk, activeCount - b0);
                    RunCheckpointPinned(KvLayers, pIdx, pOff, prefixTokens, prefixTokens, b0, 0, cnt, kPtrs, vPtrs, layouts, pBuf, serialize: true);
                }
            }
        }

        // Each recurrent layer: [layer index][Conv1D history][DeltaNet matrices], FP32.
        var rest = span[(int)recurrentOffset..];
        for (var il = 0; il < nLayers && !rest.IsEmpty; il++)
        {
            if (!Params.IsRecurrentLayer[il]) continue;
            BinaryPrimitives.WriteInt32LittleEndian(rest, il);
            rest = rest[4..];
            foreach (var part in new[] { ConvStates[il], SsmStates[il] })
            {
                var bytes = MemoryMarshal.AsBytes(part.AsSpan());
                bytes.CopyTo(rest);
                rest = rest[bytes.Length..];
            }
        }
        return buffer;
    }

    internal static void CheckSnapshotState(LlmHyperParams hparams, int prefixTokens, long recurrentBytes)
    {
        if (prefixTokens > 0 && recurrentBytes != LlmRecurrentState.SnapshotBytes(hparams))
            throw new InvalidDataException("The snapshot has no state for the recurrent layers of the model.");
    }

    internal static void CheckSnapshotLength(LlmHyperParams hparams, int tokenCount, int prefixTokens)
    {
        if (hparams.HasAnyRecurrentLayer && prefixTokens != tokenCount && prefixTokens != 0)
            throw new InvalidOperationException("Hybrid recurrent sequences have no state for a shorter prefix.");
    }

    /// <summary>Restore all tokens of <paramref name="snapshot"/> into this host sequence state.</summary>
    public void RestoreCheckpoint(byte[] snapshot)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        RestoreCheckpoint(snapshot, GetCheckpointTokenCount(snapshot), null);
    }

    /// <summary>Restore the first <paramref name="prefixTokens"/> tokens of <paramref name="snapshot"/> into this host sequence state, optionally applying a saved <paramref name="recurrentState"/>.</summary>
    public unsafe void RestoreCheckpoint(byte[] snapshot, int prefixTokens, LlmRecurrentState recurrentState = null)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        if (_disposed || GpuSlotId >= 0)
            throw new InvalidOperationException("Cannot restore a host checkpoint directly onto a disposed or GPU-attached sequence; use LlmEngine.RestoreCheckpoint.");

        var span = snapshot.AsSpan();
        if (span.Length < 12 || BinaryPrimitives.ReadUInt32LittleEndian(span[0..4]) != 0x4B564353u)
            throw new InvalidDataException("Invalid LLM KV cache snapshot header.");

        var snapshotTokens = BinaryPrimitives.ReadInt32LittleEndian(span[4..8]);
        var layerCount = BinaryPrimitives.ReadInt32LittleEndian(span[8..12]);
        if (layerCount != Params.BlockCount || snapshotTokens < 0 || prefixTokens > MaxContextTokens)
            throw new InvalidDataException("LLM KV cache snapshot does not match model geometry.");
        if (prefixTokens < 0 || prefixTokens > snapshotTokens)
            throw new InvalidDataException($"Requested prefix ({prefixTokens} tokens) exceeds snapshot length ({snapshotTokens} tokens).");

        if (recurrentState != null)
        {
            if (!ReferenceEquals(recurrentState.Params, Params) || recurrentState.TokenCount != prefixTokens)
                throw new ArgumentException("The recurrent state does not match the model or prefix length.", nameof(recurrentState));
        }
        else if (Params.HasAnyRecurrentLayer && prefixTokens != snapshotTokens && prefixTokens != 0)
        {
            throw new InvalidDataException("Hybrid recurrent snapshots cannot be partially restored without a saved recurrent state.");
        }

        Span<int> layerIndices = layerCount <= 256 ? stackalloc int[layerCount] : new int[layerCount];
        Span<int> dataOffsets = layerCount <= 256 ? stackalloc int[layerCount] : new int[layerCount];
        Span<int> recIndices = layerCount <= 256 ? stackalloc int[layerCount] : new int[layerCount];
        Span<int> recOffsets = layerCount <= 256 ? stackalloc int[layerCount] : new int[layerCount];
        var entryCount = 0;
        var recCount = 0;
        var recurrentBytes = 0L;
        var pos = 12;
        while (pos < span.Length)
        {
            if (span.Length - pos < 4) throw new InvalidDataException("The snapshot is incomplete.");
            var il = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(pos, 4));
            if ((uint)il >= (uint)layerCount) throw new InvalidDataException($"Snapshot contains invalid layer index {il}.");
            pos += 4;
            if (Params.IsRecurrentLayer[il])
            {
                var recLen = (LlmRecurrentState.ConvLength(Params, il) + LlmRecurrentState.SsmLength(Params, il)) * sizeof(float);
                if (span.Length - pos < recLen) throw new InvalidDataException("The snapshot is incomplete.");
                recIndices[recCount] = il;
                recOffsets[recCount] = pos;
                recCount++;
                pos += recLen;
                recurrentBytes += 4L + recLen;
                continue;
            }
            var layer = KvLayers[il] ?? throw new InvalidDataException($"Snapshot contains KV for non-KV layer {il}.");
            var bytes = (long)snapshotTokens * layer.KvDim * 4;
            if (span.Length - pos < bytes) throw new InvalidDataException("The snapshot is incomplete.");
            layerIndices[entryCount] = il;
            dataOffsets[entryCount] = pos;
            entryCount++;
            pos += checked((int)bytes);
        }
        CheckSnapshotState(Params, snapshotTokens, recurrentBytes);

        EnsureKvCapacity(Math.Max(64, prefixTokens));
        TokenCount = 0;
        NextnStart = 0;
        _hiddenStart = 0;
        _hiddenCount = 0;
        Vocabulary = null;
        TokenCount = prefixTokens;

        if (prefixTokens == 0)
        {
            _recurrent.Clear();
        }
        else if (recurrentState != null)
        {
            _recurrent.CopyFrom(recurrentState);
        }
        else
        {
            for (var r = 0; r < recCount; r++)
            {
                var il = recIndices[r];
                var rPos = recOffsets[r];
                foreach (var part in new[] { ConvStates[il], SsmStates[il] })
                {
                    var bytes = MemoryMarshal.AsBytes(part.AsSpan());
                    span.Slice(rPos, bytes.Length).CopyTo(bytes);
                    rPos += bytes.Length;
                }
            }
        }

        if (entryCount > 0 && prefixTokens > 0)
        {
            const int MaxPinChunk = 32;
            byte** kPtrs = stackalloc byte*[MaxPinChunk];
            byte** vPtrs = stackalloc byte*[MaxPinChunk];
            KvLayout* layouts = stackalloc KvLayout[MaxPinChunk];
            fixed (byte* pSnap = snapshot)
            fixed (int* pIdx = layerIndices, pOff = dataOffsets)
            {
                for (var b0 = 0; b0 < entryCount; b0 += MaxPinChunk)
                {
                    var cnt = Math.Min(MaxPinChunk, entryCount - b0);
                    RunCheckpointPinned(KvLayers, pIdx, pOff, prefixTokens, snapshotTokens, b0, 0, cnt, kPtrs, vPtrs, layouts, pSnap, serialize: false);
                }
            }
        }
    }

    /// <summary>Restore a sequence state with the default KV cache type (<see cref="KvCacheType.F16"/>) from a RAM checkpoint produced by <see cref="SerializeCheckpoint(int)"/>.</summary>
    public static LlmSequenceState DeserializeCheckpoint(LlmHyperParams hparams, int maxContextTokens, byte[] snapshot) =>
        DeserializeCheckpoint(hparams, maxContextTokens, snapshot, LlmEngineOptions.DefaultKvCacheType);

    /// <summary>Restore a sequence state with KV cache type <paramref name="kvCacheType"/> from a RAM checkpoint. Snapshots do not depend on the cache type.</summary>
    public static LlmSequenceState DeserializeCheckpoint(LlmHyperParams hparams, int maxContextTokens, byte[] snapshot, KvCacheType kvCacheType)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        return DeserializeCheckpoint(hparams, maxContextTokens, snapshot, GetCheckpointTokenCount(snapshot), kvCacheType);
    }

    /// <summary>Restore the first <paramref name="prefixTokens"/> tokens of a RAM checkpoint into a new sequence state.</summary>
    public static LlmSequenceState DeserializeCheckpoint(LlmHyperParams hparams, int maxContextTokens, byte[] snapshot, int prefixTokens, KvCacheType kvCacheType)
    {
        ArgumentNullException.ThrowIfNull(hparams);
        ArgumentNullException.ThrowIfNull(snapshot);
        var initial = Math.Clamp(Math.Max(64, prefixTokens), 64, Math.Max(64, maxContextTokens));
        var state = new LlmSequenceState(hparams, maxContextTokens, kvCacheType, initial);
        try
        {
            state.RestoreCheckpoint(snapshot, prefixTokens, null);
            return state;
        }
        catch
        {
            state.Dispose();
            throw;
        }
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
        NextnKv?.Dispose();
        DraftSequence?.Dispose();
    }
}
