// Purpose: manage per-sequence KV cache and recurrent state (ShortConv / Gated DeltaNet) with fork, rewind, and RAM snapshot serialization.
// Responsibilities: allocate bounded lazy KV capacity per own-KV layer, support O(1) prefix rewind, fast deep fork from shared prefix, and compact binary RAM snapshots.
// Design intent: gives prefix-caching callers exact prefix reuse, hot-slot pooling, and RAM checkpointing without any native llama.cpp context allocation limits.
using System.Buffers.Binary;
using System.Runtime.InteropServices;

namespace Tedd.LLM.Model;

/// <summary>Per-layer key/value ring or linear cache owned by one <see cref="LlmSequenceState"/>.</summary>
public sealed class LlmLayerKvCache
{
    public readonly int KvDim;
    public readonly int MaxTokens;
    public float[] K { get; private set; }
    public float[] V { get; private set; }
    public int CapacityTokens { get; private set; }

    public LlmLayerKvCache(int kvDim, int maxTokens, int initialCapacity = 256)
    {
        KvDim = kvDim;
        MaxTokens = maxTokens;
        CapacityTokens = Math.Min(maxTokens, Math.Max(64, initialCapacity));
        K = new float[CapacityTokens * kvDim];
        V = new float[CapacityTokens * kvDim];
    }

    public void EnsureCapacity(int requiredTokens)
    {
        if (requiredTokens <= CapacityTokens) return;
        var next = CapacityTokens;
        while (next < requiredTokens) next = Math.Min(MaxTokens, next * 2);
        if (next < requiredTokens)
            throw new InvalidOperationException($"KV cache exceeded configured context limit ({MaxTokens} tokens).");
        var newK = new float[next * KvDim];
        var newV = new float[next * KvDim];
        Array.Copy(K, newK, CapacityTokens * KvDim);
        Array.Copy(V, newV, CapacityTokens * KvDim);
        K = newK;
        V = newV;
        CapacityTokens = next;
    }

    public LlmLayerKvCache Clone(int activeTokens)
    {
        var copy = new LlmLayerKvCache(KvDim, MaxTokens, Math.Max(64, activeTokens));
        var floats = activeTokens * KvDim;
        if (floats > 0)
        {
            Array.Copy(K, copy.K, floats);
            Array.Copy(V, copy.V, floats);
        }
        return copy;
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
                KvLayers[il] = new LlmLayerKvCache(kvDim, maxContextTokens, initialCapacity);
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

    /// <summary>Serialize the active prefix up to <paramref name="prefixTokens"/> into a compact FP16 byte snapshot for RAM caching.</summary>
    public byte[] SerializeCheckpoint(int prefixTokens)
    {
        if (prefixTokens < 0 || prefixTokens > TokenCount)
            throw new ArgumentOutOfRangeException(nameof(prefixTokens));

        // Header: magic (4) + prefixTokens (4) + layerCount (4)
        var totalBytes = 12L;
        for (var il = 0; il < KvLayers.Length; il++)
        {
            if (KvLayers[il] != null)
                totalBytes += 4 + (long)prefixTokens * KvLayers[il].KvDim * 2 * sizeof(ushort);
        }

        var buffer = new byte[checked((int)totalBytes)];
        var span = buffer.AsSpan();
        BinaryPrimitives.WriteUInt32LittleEndian(span[0..4], 0x4B564353u); // "SCVK"
        BinaryPrimitives.WriteInt32LittleEndian(span[4..8], prefixTokens);
        BinaryPrimitives.WriteInt32LittleEndian(span[8..12], KvLayers.Length);
        var pos = 12;

        for (var il = 0; il < KvLayers.Length; il++)
        {
            var layer = KvLayers[il];
            if (layer == null) continue;
            var floats = prefixTokens * layer.KvDim;
            BinaryPrimitives.WriteInt32LittleEndian(span.Slice(pos, 4), il);
            pos += 4;
            WriteFp16(layer.K.AsSpan(0, floats), span.Slice(pos, floats * 2));
            pos += floats * 2;
            WriteFp16(layer.V.AsSpan(0, floats), span.Slice(pos, floats * 2));
            pos += floats * 2;
        }
        return buffer;
    }

    /// <summary>Restore a sequence state from a RAM checkpoint produced by <see cref="SerializeCheckpoint"/>.</summary>
    public static LlmSequenceState DeserializeCheckpoint(LlmHyperParams hparams, int maxContextTokens, byte[] snapshot)
    {
        var span = snapshot.AsSpan();
        if (span.Length < 12 || BinaryPrimitives.ReadUInt32LittleEndian(span[0..4]) != 0x4B564353u)
            throw new InvalidDataException("Invalid LLM KV cache snapshot header.");

        var prefixTokens = BinaryPrimitives.ReadInt32LittleEndian(span[4..8]);
        var layerCount = BinaryPrimitives.ReadInt32LittleEndian(span[8..12]);
        if (layerCount != hparams.BlockCount || prefixTokens > maxContextTokens)
            throw new InvalidDataException("LLM KV cache snapshot does not match model geometry.");

        var state = new LlmSequenceState(hparams, maxContextTokens, Math.Max(64, prefixTokens));
        state.TokenCount = prefixTokens;
        var pos = 12;

        while (pos < span.Length)
        {
            var il = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(pos, 4));
            pos += 4;
            var layer = state.KvLayers[il] ?? throw new InvalidDataException($"Snapshot contains KV for non-KV layer {il}.");
            var floats = prefixTokens * layer.KvDim;
            ReadFp16(span.Slice(pos, floats * 2), layer.K.AsSpan(0, floats));
            pos += floats * 2;
            ReadFp16(span.Slice(pos, floats * 2), layer.V.AsSpan(0, floats));
            pos += floats * 2;
        }
        return state;
    }

    private static void WriteFp16(ReadOnlySpan<float> src, Span<byte> dst)
    {
        var dstU16 = MemoryMarshal.Cast<byte, ushort>(dst);
        for (var i = 0; i < src.Length; i++)
            dstU16[i] = Kernels.GgmlQuant.Fp32ToFp16(src[i]);
    }

    private static void ReadFp16(ReadOnlySpan<byte> src, Span<float> dst)
    {
        var srcU16 = MemoryMarshal.Cast<byte, ushort>(src);
        for (var i = 0; i < dst.Length; i++)
            dst[i] = Kernels.GgmlQuant.Fp16ToFp32(srcU16[i]);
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
    }
}
