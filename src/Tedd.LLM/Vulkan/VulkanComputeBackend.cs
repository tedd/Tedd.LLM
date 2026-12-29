// Purpose: full-offload Vulkan 1.2 compute backend for LlmEngine supporting all six architectures and multi-sequence batching.
// Responsibilities: upload quantized GGUF tensors to VRAM, manage per-sequence GPU KV/conv/SSM slots, and execute entire forward passes in a single Vulkan command buffer submission.
// Design intent: delivers RTX 4090 GPU speed with zero LLamaSharp/llama.cpp native binaries and clean OOM fallback to CPU.
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Silk.NET.Vulkan;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;

namespace Tedd.LLM.Vulkan;

/// <summary>Vulkan 1.2 compute backend executing all six architectures directly on GPU VRAM.</summary>
public sealed unsafe class VulkanComputeBackend : ILlmGpuBackend
{
    private readonly record struct GpuTensor(VulkanBuffer Buffer, GgmlType Type, uint K, uint M, uint RowBytes)
    {
        public ulong Addr => Buffer?.DeviceAddress ?? 0UL;
    }

    private sealed class GpuLayer
    {
        public GpuTensor AttnNorm, AttnQ, AttnK, AttnV, AttnO;
        public GpuTensor AttnQBias, AttnKBias, AttnVBias, AttnQNorm, AttnKNorm, AttnPostNorm;
        public GpuTensor FfnNorm, FfnGate, FfnUp, FfnDown, FfnPostNorm;
        public GpuTensor SsmQkv, SsmGate, SsmConv1d, SsmDtBias, SsmA, SsmAlpha, SsmBeta, SsmNorm, SsmOut;
        public GpuTensor ShortConvInProj, ShortConvConv, ShortConvOutProj;
        public GpuTensor PleInpGate, PleProj, PlePostNorm, LayerOutputScale;
    }

    private sealed class GpuSlot : IDisposable
    {
        public VulkanBuffer[] K;
        public VulkanBuffer[] V;
        public VulkanBuffer[] Conv;
        public VulkanBuffer[] Ssm;
        public int MaxTokens;

        public void Dispose()
        {
            DisposeAll(K);
            DisposeAll(V);
            DisposeAll(Conv);
            DisposeAll(Ssm);
        }

        private static void DisposeAll(VulkanBuffer[] arr)
        {
            if (arr == null) return;
            for (var i = 0; i < arr.Length; i++) arr[i]?.Dispose();
        }
    }

    private readonly VulkanContext _ctx;
    private readonly VulkanShaderLibrary _shaders;
    private readonly LlmWeights _weights;
    private readonly LlmHyperParams _hp;
    private readonly List<VulkanBuffer> _weightBuffers = [];
    private readonly GpuLayer[] _layers;
    private readonly GpuTensor _outputNorm;
    private readonly GpuTensor _outputWeight;
    private readonly GpuTensor _perLayerModelProj;
    private readonly GpuTensor _perLayerProjNorm;
    private readonly GpuTensor _ropeFreqs;

    // Sequence slots keyed by integer slot ID + small VRAM slot pool (avoids 64x vkAllocateMemory stalls per sequence!).
    private readonly Dictionary<int, GpuSlot> _slots = new();
    private readonly List<GpuSlot> _slotPool = [];
    private int _nextSlotId = 1;

    // Reusable GPU scratch buffers (grown lazily for max tokens per batch)
    private int _scratchMaxTok;
    private VulkanBuffer _xBuf, _normBuf, _qBuf, _kBuf, _vBuf, _gateBuf, _attnOutBuf, _projBuf;
    private VulkanBuffer _ffnGateBuf, _ffnUpBuf, _ffnActBuf, _logitsBuf;
    private VulkanBuffer _ssmQkvBuf, _ssmConvOutBuf, _ssmZBuf, _ssmAlphaBuf, _ssmBetaBuf;
    private VulkanBuffer _bcxBuf, _convOutBuf;
    private VulkanBuffer _pleAllBuf, _pleTokBuf, _pleGateBuf, _pleProjOutBuf;
    // Small host-visible metadata buffers for per-token positions, token IDs, and batch slot table addresses
    private VulkanBuffer _posHostBuf;
    private VulkanBuffer _tokHostBuf;
    private VulkanBuffer _tableAHostBuf;
    private VulkanBuffer _tableBHostBuf;
    private readonly bool _hasGpuTokenEmbd;
    private readonly uint _tokenEmbdTypeCode;
    private float[] _hostEmbedScratch = [];
    private float[] _hostPleTokScratch = [];
    private GpuSlot[] _batchSlotsScratch = [];
    // Reusable single-token decode, prefill, and multi-sequence batch command buffer caches!
    private CommandBuffer _activeCmd;
    private Pipeline _lastBoundPipeline;
    private int _scratchGen;
    private int _tableGen;
    private GpuSlot _cachedDecodeSlot;
    private bool _cachedDecodeComputeLogits;
    private bool _cachedDecodeGpuEmbed;
    private int _cachedDecodeScratchGen = -1;
    private GpuSlot _cachedPrefillSlot;
    private int _cachedPrefillNTok;
    private bool _cachedPrefillComputeLogits;
    private bool _cachedPrefillGpuEmbed;
    private int _cachedPrefillScratchGen = -1;
    private int _cachedBatchCount;
    private bool _cachedBatchGpuEmbed;
    private int _cachedBatchScratchGen = -1;
    private int _cachedBatchTableGen = -1;
    private bool _disposed;

    public int OffloadedLayerCount => _hp.BlockCount;
    public string DeviceName => _ctx.DeviceName;
    public bool SupportsSequenceOffload => true;

    private VulkanComputeBackend(
        VulkanContext ctx,
        VulkanShaderLibrary shaders,
        LlmWeights weights,
        List<VulkanBuffer> weightBuffers,
        GpuLayer[] layers,
        GpuTensor outputNorm,
        GpuTensor outputWeight,
        GpuTensor perLayerModelProj,
        GpuTensor perLayerProjNorm,
        GpuTensor ropeFreqs)
    {
        _ctx = ctx;
        _shaders = shaders;
        _weights = weights;
        _hp = weights.Params;
        _weightBuffers = weightBuffers;
        _layers = layers;
        _outputNorm = outputNorm;
        _outputWeight = outputWeight;
        _perLayerModelProj = perLayerModelProj;
        _perLayerProjNorm = perLayerProjNorm;
        _ropeFreqs = ropeFreqs;
        _posHostBuf = _ctx.AllocateBuffer(4096 * sizeof(int), deviceLocal: false, mapHost: true);
        _tokHostBuf = _ctx.AllocateBuffer(4096 * sizeof(int), deviceLocal: false, mapHost: true);
        _tableAHostBuf = _ctx.AllocateBuffer(64 * sizeof(ulong), deviceLocal: false, mapHost: true);
        _tableBHostBuf = _ctx.AllocateBuffer(64 * sizeof(ulong), deviceLocal: false, mapHost: true);
        var embCode = GetEmbedTypeCode(outputWeight.Type);
        _hasGpuTokenEmbd = ReferenceEquals(weights.TokenEmbd, weights.OutputWeight) && embCode >= 0;
        _tokenEmbdTypeCode = embCode >= 0 ? (uint)embCode : 0u;
    }

    private static int GetEmbedTypeCode(GgmlType type) => type switch
    {
        GgmlType.F32 => 0,
        GgmlType.F16 => 1,
        GgmlType.BF16 => 2,
        GgmlType.Q8_0 => 3,
        GgmlType.Q6_K => 4,
        GgmlType.Q4_K => 5,
        GgmlType.Q5_0 => 6,
        GgmlType.Q4_0 => 7,
        _ => -1
    };

    /// <summary>Attempt to initialize a full-GPU Vulkan compute backend for <paramref name="weights"/>.</summary>
    public static VulkanComputeBackend TryCreate(LlmWeights weights, int requestedGpuLayers, out string diagnostic)
    {
        diagnostic = null;
        if (requestedGpuLayers == 0)
        {
            diagnostic = "CPU-only mode requested.";
            return null;
        }
        // Only offload full model when requested layers cover all blocks (or < 0 = all).
        // Partial layer counts smaller than BlockCount fall back cleanly via caller's fallback chain or CPU.
        if (requestedGpuLayers > 0 && requestedGpuLayers < weights.Params.BlockCount)
        {
            diagnostic = $"Requested {requestedGpuLayers} GPU layers < {weights.Params.BlockCount}; full-offload Vulkan requires all layers or CPU fallback.";
            return null;
        }

        var ctx = VulkanContext.TryCreate(out diagnostic);
        if (ctx == null) return null;

        VulkanShaderLibrary shaders = null;
        var uploaded = new List<VulkanBuffer>();
        var cache = new Dictionary<GgufTensorInfo, GpuTensor>();
        try
        {
            var shaderList = new List<(string Name, string Source)>(VulkanComputeShaders.GetAll());
            if (ctx.SupportsCooperativeMatrix)
                shaderList.AddRange(VulkanComputeShaders.GetCooperativeMatrixShaders());
            shaders = VulkanShaderLibrary.Create(ctx, shaderList);

            GpuTensor Upload(GgufTensorInfo t)
            {
                if (t == null) return default;
                if (cache.TryGetValue(t, out var existing)) return existing;

                var type = t.Type;
                var k = checked((uint)t.Ne0);
                var m = checked((uint)t.RowCount);
                if (IsDirectGpuQuant(type))
                {
                    var buf = ctx.AllocateBuffer((ulong)t.ByteLength, deviceLocal: true);
                    uploaded.Add(buf);
                    ctx.UploadToDevice(buf, t.DataPointer, (ulong)t.ByteLength);
                    var gt = new GpuTensor(buf, type, k, m, checked((uint)t.RowBytes));
                    cache[t] = gt;
                    return gt;
                }
                else
                {
                    // The shaders do not read this type (e.g. Q2_K, Q3_K, Q4_1, Q5_1 and the IQ types), so the device gets it as F16.
                    // Many rows go into one transfer, because each transfer waits for the device.
                    const uint TransferBytes = 16 << 20;
                    var rowBytes = (ulong)k * 2UL;
                    var totalBytes = rowBytes * m;
                    var buf = ctx.AllocateBuffer(totalBytes, deviceLocal: true);
                    uploaded.Add(buf);
                    var rows = (uint)Math.Clamp(TransferBytes / rowBytes, 1UL, m);
                    var half = new ushort[(ulong)rows * k];
                    fixed (ushort* pinned = half)
                    {
                        var target = (nint)pinned;
                        for (uint r = 0; r < m; r += rows)
                        {
                            var first = r;
                            var count = Math.Min(rows, m - first);
                            Parallel.For(0, (int)count, () => new float[k], (i, _, values) =>
                            {
                                fixed (float* v = values)
                                {
                                    GgmlQuant.DequantizeRow(type, t.GetRowPointer(first + (uint)i), v, (int)k);
                                    GgmlQuant.Fp32ToFp16Bulk(v, (ushort*)target + (long)i * k, (int)k);
                                }
                                return values;
                            }, _ => { });
                            ctx.UploadToDevice(buf, (byte*)pinned, count * rowBytes, first * rowBytes);
                        }
                    }
                    var gt = new GpuTensor(buf, GgmlType.F16, k, m, checked((uint)rowBytes));
                    cache[t] = gt;
                    return gt;
                }
            }

            var outputNorm = Upload(weights.OutputNorm);
            var outputWeight = Upload(weights.OutputWeight);
            var pleProj = Upload(weights.PerLayerModelProj);
            var pleNorm = Upload(weights.PerLayerProjNorm);

            var hp = weights.Params;
            GpuTensor ropeFreqs = default;
            if (hp.RopeFrequencyDivisors is { } divisors)
            {
                var size = (uint)divisors.Length * sizeof(float);
                var buf = ctx.AllocateBuffer(size, deviceLocal: true);
                uploaded.Add(buf);
                fixed (float* p = divisors) ctx.UploadToDevice(buf, (byte*)p, size);
                ropeFreqs = new GpuTensor(buf, GgmlType.F32, (uint)divisors.Length, 1, size);
            }
            var layers = new GpuLayer[hp.BlockCount];
            for (var il = 0; il < hp.BlockCount; il++)
            {
                var src = weights.Layers[il];
                var isSharedKv = !hp.HasOwnKv(il);
                layers[il] = new GpuLayer
                {
                    AttnNorm = Upload(src.AttnNorm),
                    AttnQ = Upload(src.AttnQ),
                    AttnK = isSharedKv ? default : Upload(src.AttnK),
                    AttnV = isSharedKv ? default : Upload(src.AttnV),
                    AttnO = Upload(src.AttnO),
                    AttnQBias = Upload(src.AttnQBias),
                    AttnKBias = isSharedKv ? default : Upload(src.AttnKBias),
                    AttnVBias = isSharedKv ? default : Upload(src.AttnVBias),
                    AttnQNorm = Upload(src.AttnQNorm),
                    AttnKNorm = isSharedKv ? default : Upload(src.AttnKNorm),
                    AttnPostNorm = Upload(src.AttnPostNorm),
                    FfnNorm = Upload(src.FfnNorm),
                    FfnGate = Upload(src.FfnGate),
                    FfnUp = Upload(src.FfnUp),
                    FfnDown = Upload(src.FfnDown),
                    FfnPostNorm = Upload(src.FfnPostNorm),
                    SsmQkv = Upload(src.SsmQkv),
                    SsmGate = Upload(src.SsmGate),
                    SsmConv1d = Upload(src.SsmConv1d),
                    SsmDtBias = Upload(src.SsmDtBias),
                    SsmA = Upload(src.SsmA),
                    SsmAlpha = Upload(src.SsmAlpha),
                    SsmBeta = Upload(src.SsmBeta),
                    SsmNorm = Upload(src.SsmNorm),
                    SsmOut = Upload(src.SsmOut),
                    ShortConvInProj = Upload(src.ShortConvInProj),
                    ShortConvConv = Upload(src.ShortConvConv),
                    ShortConvOutProj = Upload(src.ShortConvOutProj),
                    PleInpGate = Upload(src.PleInpGate),
                    PleProj = Upload(src.PleProj),
                    PlePostNorm = Upload(src.PlePostNorm),
                    LayerOutputScale = Upload(src.LayerOutputScale),
                };
            }

            return new VulkanComputeBackend(ctx, shaders, weights, uploaded, layers, outputNorm, outputWeight, pleProj, pleNorm, ropeFreqs);
        }
        catch (OutOfMemoryException oom)
        {
            diagnostic = NoMemory + oom.Message;
            foreach (var b in uploaded) b.Dispose();
            shaders?.Dispose();
            ctx.Dispose();
            return null;
        }
        catch (Exception ex)
        {
            diagnostic = ex.Message;
            foreach (var b in uploaded) b.Dispose();
            shaders?.Dispose();
            ctx.Dispose();
            return null;
        }
    }

    /// <summary>The start of the diagnostic if the memory of the GPU is not sufficient for the model.</summary>
    public const string NoMemory = "The GPU does not have sufficient memory. ";

    private static bool IsDirectGpuQuant(GgmlType type) => type is
        GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K or
        GgmlType.Q8_0 or GgmlType.Q5_0 or GgmlType.Q4_0 or
        GgmlType.BF16 or GgmlType.F16 or GgmlType.F32;

    // =========================================================================
    // Sequence Slot Lifecycle (VRAM KV / Conv / SSM Buffers)
    // =========================================================================

    public int AllocateSequenceSlot(int maxContextTokens)
    {
        // Reuse a pooled VRAM slot with matching context length to eliminate cold vkAllocateMemory page-fault stalls!
        for (var pi = _slotPool.Count - 1; pi >= 0; pi--)
        {
            if (_slotPool[pi].MaxTokens == maxContextTokens)
            {
                var reused = _slotPool[pi];
                _slotPool.RemoveAt(pi);
                if (_hp.HasAnyRecurrentLayer) ZeroRecurrentSlot(reused);
                var rid = _nextSlotId++;
                _slots[rid] = reused;
                return rid;
            }
        }

        var slot = new GpuSlot
        {
            MaxTokens = maxContextTokens,
            K = new VulkanBuffer[_hp.BlockCount],
            V = new VulkanBuffer[_hp.BlockCount],
            Conv = new VulkanBuffer[_hp.BlockCount],
            Ssm = new VulkanBuffer[_hp.BlockCount],
        };
        try
        {
            for (var il = 0; il < _hp.BlockCount; il++)
            {
                if (_hp.HasOwnKv(il))
                {
                    var bytes = (ulong)maxContextTokens * (ulong)_hp.HeadCountKv(il) * (ulong)_hp.HeadDim(il) * sizeof(float);
                    slot.K[il] = _ctx.AllocateBuffer(bytes, deviceLocal: true);
                    slot.V[il] = _ctx.AllocateBuffer(bytes, deviceLocal: true);
                }
                else if (_hp.IsRecurrentLayer[il])
                {
                    if (_hp.Architecture == LlmArchitectureKind.Qwen35)
                    {
                        var keyDim = _hp.SsmStateSize * _hp.SsmGroupCount;
                        var valDim = _hp.SsmStateSize * _hp.SsmTimeStepRank;
                        var convBytes = (ulong)(keyDim * 2 + valDim) * (ulong)(_hp.SsmConvKernel - 1) * sizeof(float);
                        var ssmBytes = (ulong)_hp.SsmTimeStepRank * (ulong)_hp.SsmStateSize * (ulong)_hp.SsmStateSize * sizeof(float);
                        slot.Conv[il] = _ctx.AllocateBuffer(convBytes, deviceLocal: true);
                        slot.Ssm[il] = _ctx.AllocateBuffer(ssmBytes, deviceLocal: true);
                    }
                    else if (_hp.Architecture == LlmArchitectureKind.Lfm2)
                    {
                        var convBytes = (ulong)_hp.EmbeddingLength * (ulong)(_hp.ShortConvLCache - 1) * sizeof(float);
                        slot.Conv[il] = _ctx.AllocateBuffer(convBytes, deviceLocal: true);
                    }
                }
            }

            // Zero recurrent buffers so initial state is deterministic.
            ZeroRecurrentSlot(slot);
            var id = _nextSlotId++;
            _slots[id] = slot;
            return id;
        }
        catch
        {
            slot.Dispose();
            throw;
        }
    }

    public void FreeSequenceSlot(int slotId)
    {
        if (_slots.Remove(slotId, out var slot))
        {
            if (_slotPool.Count < 4)
                _slotPool.Add(slot);
            else
            {
                if (ReferenceEquals(_cachedDecodeSlot, slot)) _cachedDecodeSlot = null;
                if (ReferenceEquals(_cachedPrefillSlot, slot)) _cachedPrefillSlot = null;
                slot.Dispose();
            }
        }
    }

    public void CopySequenceSlot(int srcSlotId, int dstSlotId, int tokenCount)
    {
        var src = _slots[srcSlotId];
        var dst = _slots[dstSlotId];
        _ctx.BeginCommandBuffer();
        for (var il = 0; il < _hp.BlockCount; il++)
        {
            if (src.K[il] != null && tokenCount > 0)
            {
                var bytes = (ulong)tokenCount * (ulong)_hp.HeadCountKv(il) * (ulong)_hp.HeadDim(il) * sizeof(float);
                var r = new BufferCopy { Size = bytes };
                _ctx.Vk.CmdCopyBuffer(_ctx.CommandBuffer, src.K[il].Handle, dst.K[il].Handle, 1, &r);
                _ctx.Vk.CmdCopyBuffer(_ctx.CommandBuffer, src.V[il].Handle, dst.V[il].Handle, 1, &r);
            }
            if (src.Conv[il] != null)
            {
                var r = new BufferCopy { Size = src.Conv[il].Size };
                _ctx.Vk.CmdCopyBuffer(_ctx.CommandBuffer, src.Conv[il].Handle, dst.Conv[il].Handle, 1, &r);
            }
            if (src.Ssm[il] != null)
            {
                var r = new BufferCopy { Size = src.Ssm[il].Size };
                _ctx.Vk.CmdCopyBuffer(_ctx.CommandBuffer, src.Ssm[il].Handle, dst.Ssm[il].Handle, 1, &r);
            }
        }
        _ctx.EndSubmitAndWait();
    }

    public void RewindSequenceSlot(int slotId, int newTokenCount)
    {
        if (newTokenCount == 0 && _hp.HasAnyRecurrentLayer)
            ZeroRecurrentSlot(_slots[slotId]);
    }

    private readonly record struct DownloadSlice(VulkanBuffer Src, ulong SrcOffset, ulong ByteLength, int DstByteOffset, bool ConvertFp32ToFp16, bool TransposeSsm);
    private readonly record struct UploadSlice(VulkanBuffer Dst, ulong DstOffset, ulong ByteLength, int SrcByteOffset, bool ConvertFp16ToFp32, bool TransposeSsm);

    private static void CopyTransposedHeads(float* src, float* dst, int heads, int dim)
    {
        var mat = (long)dim * dim;
        for (var h = 0; h < heads; h++)
        {
            var s = src + h * mat;
            var d = dst + h * mat;
            for (var r = 0; r < dim; r++)
                for (var c = 0; c < dim; c++)
                    d[c * dim + r] = s[r * dim + c];
        }
    }

    public byte[] SerializeSlot(int slotId, int prefixTokens)
    {
        var slot = _slots[slotId];
        var totalBytes = LlmSequenceState.GetCheckpointByteSize(_hp, prefixTokens);
        var buffer = GC.AllocateUninitializedArray<byte>(checked((int)totalBytes));
        var span = buffer.AsSpan();
        BinaryPrimitives.WriteUInt32LittleEndian(span[0..4], 0x4B564353u);
        BinaryPrimitives.WriteInt32LittleEndian(span[4..8], prefixTokens);
        BinaryPrimitives.WriteInt32LittleEndian(span[8..12], _hp.BlockCount);
        var pos = 12;

        const int maxStagingFloats = (int)(VulkanContext.StagingSizeBytes / sizeof(float));
        var slices = prefixTokens > 0 ? new List<DownloadSlice>(_hp.BlockCount * 2) : null;

        void QueueDownload(VulkanBuffer src, int count, bool fp16, bool transposeSsm = false)
        {
            if (fp16)
            {
                for (var off = 0; off < count; off += maxStagingFloats)
                {
                    var chunk = Math.Min(maxStagingFloats, count - off);
                    slices?.Add(new DownloadSlice(src, (ulong)off * sizeof(float), (ulong)chunk * sizeof(float), pos + off * sizeof(ushort), true, false));
                }
                pos += count * sizeof(ushort);
            }
            else if (transposeSsm)
            {
                slices?.Add(new DownloadSlice(src, 0, (ulong)count, pos, false, true));
                pos += count;
            }
            else
            {
                for (var off = 0; off < count; off += (int)VulkanContext.StagingSizeBytes)
                {
                    var chunk = Math.Min((int)VulkanContext.StagingSizeBytes, count - off);
                    slices?.Add(new DownloadSlice(src, (ulong)off, (ulong)chunk, pos + off, false, false));
                }
                pos += count;
            }
        }

        for (var il = 0; il < _hp.BlockCount; il++)
        {
            if (slot.K[il] == null) continue;
            var floats = prefixTokens * _hp.HeadCountKv(il) * _hp.HeadDim(il);
            BinaryPrimitives.WriteInt32LittleEndian(span.Slice(pos, 4), il);
            pos += 4;
            QueueDownload(slot.K[il], floats, fp16: true);
            QueueDownload(slot.V[il], floats, fp16: true);
        }
        for (var il = 0; il < _hp.BlockCount && pos < buffer.Length; il++)
        {
            if (!_hp.IsRecurrentLayer[il]) continue;
            BinaryPrimitives.WriteInt32LittleEndian(span.Slice(pos, 4), il);
            pos += 4;
            foreach (var (part, length) in RecurrentParts(slot, il))
                QueueDownload(part, length, fp16: false, transposeSsm: ReferenceEquals(part, slot.Ssm[il]));
        }

        if (slices is { Count: > 0 })
        {
            var stagingPtr = (byte*)_ctx.Staging.MappedPtr;
            fixed (byte* pBuf = buffer)
            {
                var idx = 0;
                while (idx < slices.Count)
                {
                    _ctx.BeginCommandBuffer();
                    ulong staged = 0;
                    var batchStart = idx;
                    while (idx < slices.Count && staged + slices[idx].ByteLength <= VulkanContext.StagingSizeBytes)
                    {
                        var s = slices[idx];
                        var region = new BufferCopy { SrcOffset = s.SrcOffset, DstOffset = staged, Size = s.ByteLength };
                        _ctx.Vk.CmdCopyBuffer(_ctx.CommandBuffer, s.Src.Handle, _ctx.Staging.Handle, 1, &region);
                        staged += s.ByteLength;
                        idx++;
                    }
                    _ctx.EndSubmitAndWait();

                    ulong readOff = 0;
                    for (var j = batchStart; j < idx; j++)
                    {
                        var s = slices[j];
                        if (s.ConvertFp32ToFp16)
                            GgmlQuant.Fp32ToFp16Bulk((float*)(stagingPtr + readOff), (ushort*)(pBuf + s.DstByteOffset), (int)(s.ByteLength / sizeof(float)));
                        else if (s.TransposeSsm)
                            CopyTransposedHeads((float*)(stagingPtr + readOff), (float*)(pBuf + s.DstByteOffset), _hp.SsmTimeStepRank, _hp.SsmStateSize);
                        else
                            System.Buffer.MemoryCopy(stagingPtr + readOff, pBuf + s.DstByteOffset, (long)s.ByteLength, (long)s.ByteLength);
                        readOff += s.ByteLength;
                    }
                }
            }
        }
        return buffer;
    }

    // The buffers of a recurrent layer and their size in bytes, in the order of a snapshot.
    private (VulkanBuffer Buffer, int Length)[] RecurrentParts(GpuSlot slot, int il)
    {
        var conv = (slot.Conv[il], LlmRecurrentState.ConvLength(_hp, il) * sizeof(float));
        return slot.Ssm[il] == null ? [conv] : [conv, (slot.Ssm[il], LlmRecurrentState.SsmLength(_hp, il) * sizeof(float))];
    }

    public void DeserializeSlot(int slotId, byte[] snapshot, int prefixTokens) =>
        DeserializeSlot(slotId, snapshot, prefixTokens, null);

    public void DeserializeSlot(int slotId, byte[] snapshot, int prefixTokens, LlmRecurrentState recurrentState)
    {
        var slot = _slots[slotId];
        var span = snapshot.AsSpan();
        if (span.Length < 12 || BinaryPrimitives.ReadUInt32LittleEndian(span[0..4]) != 0x4B564353u)
            throw new InvalidDataException("Invalid GPU KV snapshot header.");
        var snapshotTokens = BinaryPrimitives.ReadInt32LittleEndian(span[4..8]);
        var layerCount = BinaryPrimitives.ReadInt32LittleEndian(span[8..12]);
        if (layerCount != _hp.BlockCount || snapshotTokens < 0 || prefixTokens < 0 || prefixTokens > snapshotTokens || prefixTokens > slot.MaxTokens)
            throw new InvalidDataException("The snapshot has another token count or layer count.");

        if (recurrentState != null)
        {
            if (!ReferenceEquals(recurrentState.Params, _hp) || recurrentState.TokenCount != prefixTokens)
                throw new ArgumentException("The recurrent state does not match the model or prefix length.", nameof(recurrentState));
        }
        else if (_hp.HasAnyRecurrentLayer && prefixTokens != snapshotTokens && prefixTokens != 0)
        {
            throw new InvalidDataException("The snapshot has another token count for recurrent layers.");
        }

        const int maxStagingFloats = (int)(VulkanContext.StagingSizeBytes / sizeof(float));
        var slices = prefixTokens > 0 ? new List<UploadSlice>(_hp.BlockCount * 2) : null;

        void QueueUpload(VulkanBuffer dst, int srcByteOffset, int count, bool fp16, bool transposeSsm = false)
        {
            if (fp16)
            {
                for (var off = 0; off < count; off += maxStagingFloats)
                {
                    var chunk = Math.Min(maxStagingFloats, count - off);
                    slices?.Add(new UploadSlice(dst, (ulong)off * sizeof(float), (ulong)chunk * sizeof(float), srcByteOffset + off * sizeof(ushort), true, false));
                }
            }
            else if (transposeSsm)
            {
                slices?.Add(new UploadSlice(dst, 0, (ulong)count, srcByteOffset, false, true));
            }
            else
            {
                for (var off = 0; off < count; off += (int)VulkanContext.StagingSizeBytes)
                {
                    var chunk = Math.Min((int)VulkanContext.StagingSizeBytes, count - off);
                    slices?.Add(new UploadSlice(dst, (ulong)off, (ulong)chunk, srcByteOffset + off, false, false));
                }
            }
        }

        var pos = 12;
        var recurrentBytes = 0L;
        while (pos < span.Length)
        {
            if (span.Length - pos < 4) throw new InvalidDataException("The snapshot is incomplete.");
            var il = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(pos, 4));
            if ((uint)il >= (uint)layerCount) throw new InvalidDataException($"Snapshot contains invalid layer index {il}.");
            pos += 4;
            if (_hp.IsRecurrentLayer[il])
            {
                foreach (var (part, length) in RecurrentParts(slot, il))
                {
                    if (length > span.Length - pos) throw new InvalidDataException("The snapshot is incomplete.");
                    if (recurrentState == null && prefixTokens > 0)
                        QueueUpload(part, pos, length, fp16: false, transposeSsm: ReferenceEquals(part, slot.Ssm[il]));
                    pos += length;
                    recurrentBytes += length;
                }
                recurrentBytes += 4;
                continue;
            }
            if (slot.K[il] == null) throw new InvalidDataException($"Snapshot contains KV for non-KV layer {il}.");
            var kvDim = _hp.HeadCountKv(il) * _hp.HeadDim(il);
            var snapshotFloats = snapshotTokens * kvDim;
            var layerBytes = (long)snapshotFloats * 4;
            if (span.Length - pos < layerBytes) throw new InvalidDataException("The snapshot is incomplete.");
            var prefixFloats = prefixTokens * kvDim;
            if (prefixFloats > 0)
            {
                QueueUpload(slot.K[il], pos, prefixFloats, fp16: true);
                QueueUpload(slot.V[il], pos + snapshotFloats * sizeof(ushort), prefixFloats, fp16: true);
            }
            pos += checked((int)layerBytes);
        }
        LlmSequenceState.CheckSnapshotState(_hp, snapshotTokens, recurrentBytes);

        if (prefixTokens == 0)
        {
            if (_hp.HasAnyRecurrentLayer) ZeroRecurrentSlot(slot);
            return;
        }

        if (slices is { Count: > 0 })
        {
            var stagingPtr = (byte*)_ctx.Staging.MappedPtr;
            fixed (byte* pSnap = snapshot)
            {
                var idx = 0;
                while (idx < slices.Count)
                {
                    ulong staged = 0;
                    var batchStart = idx;
                    while (idx < slices.Count && staged + slices[idx].ByteLength <= VulkanContext.StagingSizeBytes)
                    {
                        var s = slices[idx];
                        if (s.ConvertFp16ToFp32)
                            GgmlQuant.Fp16ToFp32Bulk((ushort*)(pSnap + s.SrcByteOffset), (float*)(stagingPtr + staged), (int)(s.ByteLength / sizeof(float)));
                        else if (s.TransposeSsm)
                            CopyTransposedHeads((float*)(pSnap + s.SrcByteOffset), (float*)(stagingPtr + staged), _hp.SsmTimeStepRank, _hp.SsmStateSize);
                        else
                            System.Buffer.MemoryCopy(pSnap + s.SrcByteOffset, stagingPtr + staged, (long)s.ByteLength, (long)s.ByteLength);
                        staged += s.ByteLength;
                        idx++;
                    }

                    _ctx.BeginCommandBuffer();
                    ulong srcOff = 0;
                    for (var j = batchStart; j < idx; j++)
                    {
                        var s = slices[j];
                        var region = new BufferCopy { SrcOffset = srcOff, DstOffset = s.DstOffset, Size = s.ByteLength };
                        _ctx.Vk.CmdCopyBuffer(_ctx.CommandBuffer, _ctx.Staging.Handle, s.Dst.Handle, 1, &region);
                        srcOff += s.ByteLength;
                    }
                    _ctx.EndSubmitAndWait();
                }
            }
        }

        if (recurrentState != null)
            RestoreRecurrentSlot(slotId, recurrentState);
    }

    public void SaveRecurrentSlot(int slotId, LlmRecurrentState dst)
    {
        ArgumentNullException.ThrowIfNull(dst);
        if (!_hp.HasAnyRecurrentLayer) return;
        var slot = _slots[slotId];
        var items = new List<(VulkanBuffer Src, float[] Dst, ulong Offset, ulong Bytes, bool Transpose)>(_hp.BlockCount * 2);
        for (var il = 0; il < _hp.BlockCount; il++)
        {
            if (!_hp.IsRecurrentLayer[il]) continue;
            AddChunks(slot.Conv[il], dst.Conv[il], transpose: false);
            AddChunks(slot.Ssm[il], dst.Ssm[il], transpose: true);
        }

        void AddChunks(VulkanBuffer buf, float[] arr, bool transpose)
        {
            if (buf == null || arr == null || arr.Length == 0) return;
            var total = (ulong)arr.Length * sizeof(float);
            if (transpose)
            {
                items.Add((buf, arr, 0, total, true));
                return;
            }
            for (ulong off = 0; off < total; off += VulkanContext.StagingSizeBytes)
                items.Add((buf, arr, off, Math.Min(VulkanContext.StagingSizeBytes, total - off), false));
        }

        var stagingPtr = (byte*)_ctx.Staging.MappedPtr;
        var idx = 0;
        while (idx < items.Count)
        {
            _ctx.BeginCommandBuffer();
            ulong staged = 0;
            var batchStart = idx;
            while (idx < items.Count && staged + items[idx].Bytes <= VulkanContext.StagingSizeBytes)
            {
                var it = items[idx];
                var region = new BufferCopy { SrcOffset = it.Offset, DstOffset = staged, Size = it.Bytes };
                _ctx.Vk.CmdCopyBuffer(_ctx.CommandBuffer, it.Src.Handle, _ctx.Staging.Handle, 1, &region);
                staged += it.Bytes;
                idx++;
            }
            _ctx.EndSubmitAndWait();

            ulong readOff = 0;
            for (var j = batchStart; j < idx; j++)
            {
                var it = items[j];
                fixed (float* pDst = it.Dst)
                {
                    if (it.Transpose)
                        CopyTransposedHeads((float*)(stagingPtr + readOff), pDst, _hp.SsmTimeStepRank, _hp.SsmStateSize);
                    else
                        System.Buffer.MemoryCopy(stagingPtr + readOff, (byte*)pDst + it.Offset, (long)it.Bytes, (long)it.Bytes);
                }
                readOff += it.Bytes;
            }
        }
    }

    public void RestoreRecurrentSlot(int slotId, LlmRecurrentState src)
    {
        ArgumentNullException.ThrowIfNull(src);
        if (!_hp.HasAnyRecurrentLayer) return;
        var slot = _slots[slotId];
        var items = new List<(float[] Src, VulkanBuffer Dst, ulong Offset, ulong Bytes, bool Transpose)>(_hp.BlockCount * 2);
        for (var il = 0; il < _hp.BlockCount; il++)
        {
            if (!_hp.IsRecurrentLayer[il]) continue;
            AddChunks(src.Conv[il], slot.Conv[il], transpose: false);
            AddChunks(src.Ssm[il], slot.Ssm[il], transpose: true);
        }

        void AddChunks(float[] arr, VulkanBuffer buf, bool transpose)
        {
            if (buf == null || arr == null || arr.Length == 0) return;
            var total = (ulong)arr.Length * sizeof(float);
            if (transpose)
            {
                items.Add((arr, buf, 0, total, true));
                return;
            }
            for (ulong off = 0; off < total; off += VulkanContext.StagingSizeBytes)
                items.Add((arr, buf, off, Math.Min(VulkanContext.StagingSizeBytes, total - off), false));
        }

        var stagingPtr = (byte*)_ctx.Staging.MappedPtr;
        var idx = 0;
        while (idx < items.Count)
        {
            ulong staged = 0;
            var batchStart = idx;
            while (idx < items.Count && staged + items[idx].Bytes <= VulkanContext.StagingSizeBytes)
            {
                var it = items[idx];
                fixed (float* pSrc = it.Src)
                {
                    if (it.Transpose)
                        CopyTransposedHeads(pSrc, (float*)(stagingPtr + staged), _hp.SsmTimeStepRank, _hp.SsmStateSize);
                    else
                        System.Buffer.MemoryCopy((byte*)pSrc + it.Offset, stagingPtr + staged, (long)it.Bytes, (long)it.Bytes);
                }
                staged += it.Bytes;
                idx++;
            }

            _ctx.BeginCommandBuffer();
            ulong srcOff = 0;
            for (var j = batchStart; j < idx; j++)
            {
                var it = items[j];
                var region = new BufferCopy { SrcOffset = srcOff, DstOffset = it.Offset, Size = it.Bytes };
                _ctx.Vk.CmdCopyBuffer(_ctx.CommandBuffer, _ctx.Staging.Handle, it.Dst.Handle, 1, &region);
                srcOff += it.Bytes;
            }
            _ctx.EndSubmitAndWait();
        }
    }

    private void ZeroRecurrentSlot(GpuSlot slot)
    {
        var any = false;
        for (var il = 0; il < _hp.BlockCount; il++)
            if (slot.Conv[il] != null || slot.Ssm[il] != null) { any = true; break; }
        if (!any) return;

        _ctx.BeginCommandBuffer();
        for (var il = 0; il < _hp.BlockCount; il++)
        {
            if (slot.Conv[il] != null) _ctx.Vk.CmdFillBuffer(_ctx.CommandBuffer, slot.Conv[il].Handle, 0, slot.Conv[il].Size, 0);
            if (slot.Ssm[il] != null) _ctx.Vk.CmdFillBuffer(_ctx.CommandBuffer, slot.Ssm[il].Handle, 0, slot.Ssm[il].Size, 0);
        }
        _ctx.EndSubmitAndWait();
    }

    // =========================================================================
    // Single-Command-Buffer Forward Pass (Prefill / Single-Token / Lockstep Batch)
    // =========================================================================

    public void ForwardTokens(int slotId, int startPos, ReadOnlySpan<int> tokens, Span<float> outLastLogits, bool computeLogits)
    {
        var nTok = tokens.Length;
        var slot = _slots[slotId];
        EnsureScratch(nTok, minLogitRows: 1);

        // Write positions into host-visible buffer
        var posPtr = (int*)_posHostBuf.MappedPtr;
        for (var t = 0; t < nTok; t++) posPtr[t] = startPos + t;

        var xBytes = (ulong)nTok * (ulong)_hp.EmbeddingLength * sizeof(float);
        var isGemma4Ple = _hp.Architecture == LlmArchitectureKind.Gemma4 && _weights.PerLayerTokenEmbd != null;
        var useGpuEmbed = _hasGpuTokenEmbd && !isGemma4Ple;
        var pleOff = (xBytes + 15UL) & ~15UL;
        var pleBytes = isGemma4Ple ? (ulong)nTok * (ulong)(_hp.BlockCount * _hp.EmbeddingLengthPerLayer) * sizeof(float) : 0UL;
        var logitsBytes = computeLogits ? (ulong)_hp.VocabSize * sizeof(float) : 0UL;

        // Why: fusing embedding lookup/upload, forward graph, and logits download into one command-buffer submission
        // eliminates 2-3 WDDM vkQueueSubmit + vkWaitForFences round-trips per decoded token.
        var fusedUpload = !useGpuEmbed && (pleOff + pleBytes) <= VulkanContext.StagingSizeBytes;
        var fusedDownload = computeLogits && logitsBytes <= VulkanContext.StagingSizeBytes;

        if (useGpuEmbed)
        {
            var tokPtr = (int*)_tokHostBuf.MappedPtr;
            for (var t = 0; t < nTok; t++) tokPtr[t] = tokens[t];
        }
        else if (fusedUpload)
            WriteEmbeddingsToBuffer(tokens, (float*)_ctx.Staging.MappedPtr, isGemma4Ple ? (float*)((byte*)_ctx.Staging.MappedPtr + pleOff) : null);
        else
            UploadEmbeddings(tokens);

        // Fast path 1: pre-recorded reusable command buffer for single-token decode!
        // Why: every BDA address and push constant is invariant across consecutive decode tokens on the same GpuSlot;
        // only _tokHostBuf/_posHostBuf (or Staging) change, eliminating ~1.2 ms/tok of CPU command recording.
        if (nTok == 1 && (useGpuEmbed || fusedUpload) && (!computeLogits || fusedDownload))
        {
            if (!ReferenceEquals(_cachedDecodeSlot, slot) || _cachedDecodeComputeLogits != computeLogits || _cachedDecodeGpuEmbed != useGpuEmbed || _cachedDecodeScratchGen != _scratchGen)
            {
                _activeCmd = _ctx.DecodeCommandBuffer;
                _lastBoundPipeline = default;
                _ctx.BeginCommandBuffer(_activeCmd, oneTime: false);
                if (useGpuEmbed)
                {
                    var embdScale = _hp.Architecture == LlmArchitectureKind.Gemma4 ? MathF.Sqrt(_hp.EmbeddingLength) : 1f;
                    DispatchEmbedLookup(_outputWeight, _tokHostBuf.DeviceAddress, _xBuf.DeviceAddress, 1u, embdScale);
                    ComputeBarrier();
                }
                else
                {
                    var rx = new BufferCopy { SrcOffset = 0, DstOffset = 0, Size = xBytes };
                    _ctx.Vk.CmdCopyBuffer(_activeCmd, _ctx.Staging.Handle, _xBuf.Handle, 1, &rx);
                    if (isGemma4Ple)
                    {
                        var rp = new BufferCopy { SrcOffset = pleOff, DstOffset = 0, Size = pleBytes };
                        _ctx.Vk.CmdCopyBuffer(_activeCmd, _ctx.Staging.Handle, _pleTokBuf.Handle, 1, &rp);
                    }
                    _ctx.TransferBarrier(_activeCmd);
                }

                RecordForwardGraph(slot, isBatch: false, nTok: 1, computeLogits: computeLogits, logitsOnlyLast: true);

                if (fusedDownload)
                {
                    _ctx.TransferBarrier(_activeCmd);
                    var rl = new BufferCopy { SrcOffset = 0, DstOffset = 0, Size = logitsBytes };
                    _ctx.Vk.CmdCopyBuffer(_activeCmd, _logitsBuf.Handle, _ctx.Staging.Handle, 1, &rl);
                }
                _ctx.EndCommandBuffer(_activeCmd);
                _cachedDecodeSlot = slot;
                _cachedDecodeComputeLogits = computeLogits;
                _cachedDecodeGpuEmbed = useGpuEmbed;
                _cachedDecodeScratchGen = _scratchGen;
            }
            _ctx.SubmitAndWait(_ctx.DecodeCommandBuffer);
        }
        // Fast path 2: pre-recorded reusable command buffer for repeated multi-token prefill shapes!
        else if (nTok > 1 && (useGpuEmbed || fusedUpload) && (!computeLogits || fusedDownload))
        {
            if (!ReferenceEquals(_cachedPrefillSlot, slot) || _cachedPrefillNTok != nTok || _cachedPrefillComputeLogits != computeLogits || _cachedPrefillGpuEmbed != useGpuEmbed || _cachedPrefillScratchGen != _scratchGen)
            {
                _activeCmd = _ctx.PrefillCommandBuffer;
                _lastBoundPipeline = default;
                _ctx.BeginCommandBuffer(_activeCmd, oneTime: false);
                if (useGpuEmbed)
                {
                    var embdScale = _hp.Architecture == LlmArchitectureKind.Gemma4 ? MathF.Sqrt(_hp.EmbeddingLength) : 1f;
                    DispatchEmbedLookup(_outputWeight, _tokHostBuf.DeviceAddress, _xBuf.DeviceAddress, (uint)nTok, embdScale);
                    ComputeBarrier();
                }
                else
                {
                    var rx = new BufferCopy { SrcOffset = 0, DstOffset = 0, Size = xBytes };
                    _ctx.Vk.CmdCopyBuffer(_activeCmd, _ctx.Staging.Handle, _xBuf.Handle, 1, &rx);
                    if (isGemma4Ple)
                    {
                        var rp = new BufferCopy { SrcOffset = pleOff, DstOffset = 0, Size = pleBytes };
                        _ctx.Vk.CmdCopyBuffer(_activeCmd, _ctx.Staging.Handle, _pleTokBuf.Handle, 1, &rp);
                    }
                    _ctx.TransferBarrier(_activeCmd);
                }

                RecordForwardGraph(slot, isBatch: false, nTok: nTok, computeLogits: computeLogits, logitsOnlyLast: true);

                if (fusedDownload)
                {
                    _ctx.TransferBarrier(_activeCmd);
                    var rl = new BufferCopy { SrcOffset = 0, DstOffset = 0, Size = logitsBytes };
                    _ctx.Vk.CmdCopyBuffer(_activeCmd, _logitsBuf.Handle, _ctx.Staging.Handle, 1, &rl);
                }
                _ctx.EndCommandBuffer(_activeCmd);
                _cachedPrefillSlot = slot;
                _cachedPrefillNTok = nTok;
                _cachedPrefillComputeLogits = computeLogits;
                _cachedPrefillGpuEmbed = useGpuEmbed;
                _cachedPrefillScratchGen = _scratchGen;
            }
            _ctx.SubmitAndWait(_ctx.PrefillCommandBuffer);
        }
        else
        {
            _activeCmd = _ctx.CommandBuffer;
            _lastBoundPipeline = default;
            _ctx.BeginCommandBuffer(_activeCmd, oneTime: true);
            if (useGpuEmbed)
            {
                var embdScale = _hp.Architecture == LlmArchitectureKind.Gemma4 ? MathF.Sqrt(_hp.EmbeddingLength) : 1f;
                DispatchEmbedLookup(_outputWeight, _tokHostBuf.DeviceAddress, _xBuf.DeviceAddress, (uint)nTok, embdScale);
                ComputeBarrier();
            }
            else if (fusedUpload)
            {
                var rx = new BufferCopy { SrcOffset = 0, DstOffset = 0, Size = xBytes };
                _ctx.Vk.CmdCopyBuffer(_activeCmd, _ctx.Staging.Handle, _xBuf.Handle, 1, &rx);
                if (isGemma4Ple)
                {
                    var rp = new BufferCopy { SrcOffset = pleOff, DstOffset = 0, Size = pleBytes };
                    _ctx.Vk.CmdCopyBuffer(_activeCmd, _ctx.Staging.Handle, _pleTokBuf.Handle, 1, &rp);
                }
                _ctx.TransferBarrier(_activeCmd);
            }

            RecordForwardGraph(slot, isBatch: false, nTok: nTok, computeLogits: computeLogits, logitsOnlyLast: true);

            if (fusedDownload)
            {
                _ctx.TransferBarrier(_activeCmd);
                var rl = new BufferCopy { SrcOffset = 0, DstOffset = 0, Size = logitsBytes };
                _ctx.Vk.CmdCopyBuffer(_activeCmd, _logitsBuf.Handle, _ctx.Staging.Handle, 1, &rl);
            }
            _ctx.EndCommandBuffer(_activeCmd);
            _ctx.SubmitAndWait(_activeCmd);
        }

        if (computeLogits)
        {
            fixed (float* pOut = outLastLogits)
            {
                if (fusedDownload)
                    System.Buffer.MemoryCopy(_ctx.Staging.MappedPtr, pOut, (long)logitsBytes, (long)logitsBytes);
                else
                    _ctx.DownloadFromDevice(_logitsBuf, (byte*)pOut, logitsBytes);
            }
        }
    }

    public void ForwardBatchSingleToken(ReadOnlySpan<int> slotIds, ReadOnlySpan<int> positions, ReadOnlySpan<int> tokens, float[][] outLogits)
    {
        var bCount = slotIds.Length;
        EnsureScratch(bCount, minLogitRows: bCount);
        EnsureBatchTables(bCount);

        if (_batchSlotsScratch.Length < bCount) _batchSlotsScratch = new GpuSlot[bCount];
        var posPtr = (int*)_posHostBuf.MappedPtr;
        for (var b = 0; b < bCount; b++)
        {
            posPtr[b] = positions[b];
            _batchSlotsScratch[b] = _slots[slotIds[b]];
        }

        // Update host-visible per-layer slot BDA address tables BEFORE submitting the cached BatchCommandBuffer!
        var tableAPtr = (ulong*)_tableAHostBuf.MappedPtr;
        var tableBPtr = (ulong*)_tableBHostBuf.MappedPtr;
        for (var il = 0; il < _hp.BlockCount; il++)
        {
            var rowOff = il * bCount;
            if (_hp.IsRecurrentLayer[il])
            {
                for (var b = 0; b < bCount; b++)
                {
                    tableAPtr[rowOff + b] = _batchSlotsScratch[b].Conv[il]?.DeviceAddress ?? 0UL;
                    tableBPtr[rowOff + b] = _batchSlotsScratch[b].Ssm[il]?.DeviceAddress ?? 0UL;
                }
            }
            else
            {
                var eff = _hp.EffectiveKvLayer(il);
                for (var b = 0; b < bCount; b++)
                {
                    tableAPtr[rowOff + b] = _batchSlotsScratch[b].K[eff].DeviceAddress;
                    tableBPtr[rowOff + b] = _batchSlotsScratch[b].V[eff].DeviceAddress;
                }
            }
        }

        var xBytes = (ulong)bCount * (ulong)_hp.EmbeddingLength * sizeof(float);
        var isGemma4Ple = _hp.Architecture == LlmArchitectureKind.Gemma4 && _weights.PerLayerTokenEmbd != null;
        var useGpuEmbed = _hasGpuTokenEmbd && !isGemma4Ple;
        var pleOff = (xBytes + 15UL) & ~15UL;
        var pleBytes = isGemma4Ple ? (ulong)bCount * (ulong)(_hp.BlockCount * _hp.EmbeddingLengthPerLayer) * sizeof(float) : 0UL;
        var totalFloats = (ulong)bCount * (ulong)_hp.VocabSize;
        var logitsBytes = totalFloats * sizeof(float);

        var fusedUpload = !useGpuEmbed && (pleOff + pleBytes) <= VulkanContext.StagingSizeBytes;
        var fusedDownload = logitsBytes <= VulkanContext.StagingSizeBytes;

        if (useGpuEmbed)
        {
            var tokPtr = (int*)_tokHostBuf.MappedPtr;
            for (var b = 0; b < bCount; b++) tokPtr[b] = tokens[b];
        }
        else if (fusedUpload)
            WriteEmbeddingsToBuffer(tokens, (float*)_ctx.Staging.MappedPtr, isGemma4Ple ? (float*)((byte*)_ctx.Staging.MappedPtr + pleOff) : null);
        else
            UploadEmbeddings(tokens);

        // Fast path: reusable pre-recorded BatchCommandBuffer (invariant across ANY slots of the same bCount!).
        if ((useGpuEmbed || fusedUpload) && fusedDownload)
        {
            if (_cachedBatchCount != bCount || _cachedBatchGpuEmbed != useGpuEmbed || _cachedBatchScratchGen != _scratchGen || _cachedBatchTableGen != _tableGen)
            {
                _activeCmd = _ctx.BatchCommandBuffer;
                _lastBoundPipeline = default;
                _ctx.BeginCommandBuffer(_activeCmd, oneTime: false);
                if (useGpuEmbed)
                {
                    var embdScale = _hp.Architecture == LlmArchitectureKind.Gemma4 ? MathF.Sqrt(_hp.EmbeddingLength) : 1f;
                    DispatchEmbedLookup(_outputWeight, _tokHostBuf.DeviceAddress, _xBuf.DeviceAddress, (uint)bCount, embdScale);
                    ComputeBarrier();
                }
                else
                {
                    var rx = new BufferCopy { SrcOffset = 0, DstOffset = 0, Size = xBytes };
                    _ctx.Vk.CmdCopyBuffer(_activeCmd, _ctx.Staging.Handle, _xBuf.Handle, 1, &rx);
                    if (isGemma4Ple)
                    {
                        var rp = new BufferCopy { SrcOffset = pleOff, DstOffset = 0, Size = pleBytes };
                        _ctx.Vk.CmdCopyBuffer(_activeCmd, _ctx.Staging.Handle, _pleTokBuf.Handle, 1, &rp);
                    }
                    _ctx.TransferBarrier(_activeCmd);
                }

                RecordForwardGraph(singleSlot: null, isBatch: true, nTok: bCount, computeLogits: true, logitsOnlyLast: false);

                _ctx.TransferBarrier(_activeCmd);
                var rl = new BufferCopy { SrcOffset = 0, DstOffset = 0, Size = logitsBytes };
                _ctx.Vk.CmdCopyBuffer(_activeCmd, _logitsBuf.Handle, _ctx.Staging.Handle, 1, &rl);
                _ctx.EndCommandBuffer(_activeCmd);

                _cachedBatchCount = bCount;
                _cachedBatchGpuEmbed = useGpuEmbed;
                _cachedBatchScratchGen = _scratchGen;
                _cachedBatchTableGen = _tableGen;
            }
            _ctx.SubmitAndWait(_ctx.BatchCommandBuffer);
        }
        else
        {
            _activeCmd = _ctx.CommandBuffer;
            _lastBoundPipeline = default;
            _ctx.BeginCommandBuffer(_activeCmd, oneTime: true);
            if (useGpuEmbed)
            {
                var embdScale = _hp.Architecture == LlmArchitectureKind.Gemma4 ? MathF.Sqrt(_hp.EmbeddingLength) : 1f;
                DispatchEmbedLookup(_outputWeight, _tokHostBuf.DeviceAddress, _xBuf.DeviceAddress, (uint)bCount, embdScale);
                ComputeBarrier();
            }
            else if (fusedUpload)
            {
                var rx = new BufferCopy { SrcOffset = 0, DstOffset = 0, Size = xBytes };
                _ctx.Vk.CmdCopyBuffer(_activeCmd, _ctx.Staging.Handle, _xBuf.Handle, 1, &rx);
                if (isGemma4Ple)
                {
                    var rp = new BufferCopy { SrcOffset = pleOff, DstOffset = 0, Size = pleBytes };
                    _ctx.Vk.CmdCopyBuffer(_activeCmd, _ctx.Staging.Handle, _pleTokBuf.Handle, 1, &rp);
                }
                _ctx.TransferBarrier(_activeCmd);
            }

            RecordForwardGraph(singleSlot: null, isBatch: true, nTok: bCount, computeLogits: true, logitsOnlyLast: false);

            if (fusedDownload)
            {
                _ctx.TransferBarrier(_activeCmd);
                var rl = new BufferCopy { SrcOffset = 0, DstOffset = 0, Size = logitsBytes };
                _ctx.Vk.CmdCopyBuffer(_activeCmd, _logitsBuf.Handle, _ctx.Staging.Handle, 1, &rl);
            }
            _ctx.EndCommandBuffer(_activeCmd);
            _ctx.SubmitAndWait(_activeCmd);
        }

        if (fusedDownload)
        {
            var srcF = (float*)_ctx.Staging.MappedPtr;
            var rowBytes = (long)_hp.VocabSize * sizeof(float);
            for (var b = 0; b < bCount; b++)
            {
                fixed (float* pDst = outLogits[b])
                    System.Buffer.MemoryCopy(srcF + (long)b * _hp.VocabSize, pDst, rowBytes, rowBytes);
            }
        }
        else
        {
            var flat = new float[checked((int)totalFloats)];
            fixed (float* pFlat = flat)
                _ctx.DownloadFromDevice(_logitsBuf, (byte*)pFlat, logitsBytes);
            for (var b = 0; b < bCount; b++)
                Array.Copy(flat, b * _hp.VocabSize, outLogits[b], 0, _hp.VocabSize);
        }
    }

    private void WriteEmbeddingsToBuffer(ReadOnlySpan<int> tokens, float* dstEmb, float* dstPle)
    {
        var nTok = tokens.Length;
        var embd = _hp.EmbeddingLength;
        var isGemma4 = _hp.Architecture == LlmArchitectureKind.Gemma4;
        var embdScale = isGemma4 ? MathF.Sqrt(embd) : 1f;

        for (var t = 0; t < nTok; t++)
        {
            var dst = dstEmb + (long)t * embd;
            GgmlQuant.DequantizeRow(_weights.TokenEmbd.Type, _weights.TokenEmbd.GetRowPointer(tokens[t]), dst, embd);
            if (isGemma4) CpuTensorOps.ScaleInPlace(dst, embd, embdScale);
        }

        if (dstPle != null && isGemma4 && _weights.PerLayerTokenEmbd != null)
        {
            var pleTotal = _hp.BlockCount * _hp.EmbeddingLengthPerLayer;
            var tokScale = MathF.Sqrt(_hp.EmbeddingLengthPerLayer) / MathF.Sqrt(2.0f);
            for (var t = 0; t < nTok; t++)
            {
                var dst = dstPle + (long)t * pleTotal;
                GgmlQuant.DequantizeRow(_weights.PerLayerTokenEmbd.Type, _weights.PerLayerTokenEmbd.GetRowPointer(tokens[t]), dst, pleTotal);
                CpuTensorOps.ScaleInPlace(dst, pleTotal, tokScale);
            }
        }
    }

    private void UploadEmbeddings(ReadOnlySpan<int> tokens)
    {
        var nTok = tokens.Length;
        var embd = _hp.EmbeddingLength;
        var isGemma4Ple = _hp.Architecture == LlmArchitectureKind.Gemma4 && _weights.PerLayerTokenEmbd != null;
        var pleTotal = _hp.BlockCount * _hp.EmbeddingLengthPerLayer;

        if (_hostEmbedScratch.Length < nTok * embd) _hostEmbedScratch = new float[nTok * embd];
        if (isGemma4Ple && _hostPleTokScratch.Length < nTok * pleTotal) _hostPleTokScratch = new float[nTok * pleTotal];
        fixed (float* pEmb = _hostEmbedScratch)
        fixed (float* pPle = _hostPleTokScratch)
        {
            WriteEmbeddingsToBuffer(tokens, pEmb, isGemma4Ple ? pPle : null);
            _ctx.UploadToDevice(_xBuf, (byte*)pEmb, (ulong)nTok * (ulong)embd * sizeof(float));
            if (isGemma4Ple)
                _ctx.UploadToDevice(_pleTokBuf, (byte*)pPle, (ulong)nTok * (ulong)pleTotal * sizeof(float));
        }
    }

    private void EnsureBatchTables(int bCount)
    {
        var needed = (ulong)_hp.BlockCount * (ulong)bCount * sizeof(ulong);
        if (_tableAHostBuf.Size < needed)
        {
            _tableAHostBuf.Dispose();
            _tableBHostBuf.Dispose();
            _tableAHostBuf = _ctx.AllocateBuffer(needed, deviceLocal: false, mapHost: true);
            _tableBHostBuf = _ctx.AllocateBuffer(needed, deviceLocal: false, mapHost: true);
            _tableGen++;
        }
    }

    private void RecordForwardGraph(GpuSlot singleSlot, bool isBatch, int nTok, bool computeLogits, bool logitsOnlyLast)
    {
        var embd = (uint)_hp.EmbeddingLength;
        var isGemma4 = _hp.Architecture == LlmArchitectureKind.Gemma4;
        var isQwen35 = _hp.Architecture == LlmArchitectureKind.Qwen35;
        var isLfm2 = _hp.Architecture == LlmArchitectureKind.Lfm2;

        // Gemma 4 PLE projection up front from initial scaled embeddings.
        if (isGemma4 && _perLayerModelProj.Buffer != null)
        {
            var pleDim = (uint)_hp.EmbeddingLengthPerLayer;
            var totalPleRows = (uint)(nTok * _hp.BlockCount);
            DispatchMatMul(_perLayerModelProj, _xBuf.DeviceAddress, _pleAllBuf.DeviceAddress, 0UL, (uint)nTok);
            ComputeBarrier();
            DispatchGemma4PleCombine(_pleAllBuf.DeviceAddress, _pleTokBuf.DeviceAddress, _perLayerProjNorm.Addr,
                pleDim, totalPleRows, _hp.RmsNormEps * _hp.EmbeddingLength, 1f / MathF.Sqrt(2.0f));
            ComputeBarrier();
        }

        // Pre-attention RMSNorm for layer 0 (subsequent layers fuse residual add + next pre-attention RMSNorm!).
        var normReady = false;
        if (_hp.BlockCount > 0)
        {
            DispatchRmsNorm(_xBuf.DeviceAddress, _layers[0].AttnNorm.Addr, _normBuf.DeviceAddress, embd, (uint)nTok, _hp.RmsNormEps, 1f);
            ComputeBarrier();
            normReady = true;
        }

        for (var il = 0; il < _hp.BlockCount; il++)
        {
            var layer = _layers[il];

            if (!normReady)
            {
                DispatchRmsNorm(_xBuf.DeviceAddress, layer.AttnNorm.Addr, _normBuf.DeviceAddress, embd, (uint)nTok, _hp.RmsNormEps, 1f);
                ComputeBarrier();
            }
            normReady = false;

            if (_hp.IsRecurrentLayer[il])
            {
                var convAddr = isBatch ? _tableAHostBuf.DeviceAddress + (ulong)(il * nTok) * sizeof(ulong) : singleSlot.Conv[il].DeviceAddress;
                if (isQwen35)
                {
                    var ssmAddr = isBatch ? _tableBHostBuf.DeviceAddress + (ulong)(il * nTok) * sizeof(ulong) : singleSlot.Ssm[il].DeviceAddress;
                    var headDim = (uint)_hp.SsmStateSize;
                    var nK = (uint)_hp.SsmGroupCount;
                    var nV = (uint)_hp.SsmTimeStepRank;
                    var convDim = headDim * nK * 2u + headDim * nV;

                    DispatchMatMul(layer.SsmQkv, _normBuf.DeviceAddress, _ssmQkvBuf.DeviceAddress, 0UL, (uint)nTok);
                    DispatchMatMul(layer.SsmGate, _normBuf.DeviceAddress, _ssmZBuf.DeviceAddress, 0UL, (uint)nTok);
                    DispatchMatMul(layer.SsmAlpha, _normBuf.DeviceAddress, _ssmAlphaBuf.DeviceAddress, 0UL, (uint)nTok);
                    DispatchMatMul(layer.SsmBeta, _normBuf.DeviceAddress, _ssmBetaBuf.DeviceAddress, 0UL, (uint)nTok);
                    ComputeBarrier();

                    DispatchQwen35Conv1D(_ssmQkvBuf.DeviceAddress, convAddr, layer.SsmConv1d.Addr, _ssmConvOutBuf.DeviceAddress,
                        convDim, (uint)_hp.SsmConvKernel, (uint)nTok, isBatch ? 1u : 0u);
                    ComputeBarrier();

                    DispatchQwen35Gdn(_ssmConvOutBuf.DeviceAddress, _ssmAlphaBuf.DeviceAddress, _ssmBetaBuf.DeviceAddress,
                        layer.SsmA.Addr, layer.SsmDtBias.Addr, ssmAddr, _attnOutBuf.DeviceAddress,
                        nK, nV, headDim, (uint)nTok, isBatch ? 1u : 0u, _hp.RmsNormEps);
                    ComputeBarrier();

                    DispatchQwen35GatedNorm(_attnOutBuf.DeviceAddress, layer.SsmNorm.Addr, _ssmZBuf.DeviceAddress,
                        headDim, (uint)nTok * nV, _hp.RmsNormEps);
                    ComputeBarrier();

                    DispatchMatMul(layer.SsmOut, _attnOutBuf.DeviceAddress, _projBuf.DeviceAddress, 0UL, (uint)nTok);
                }
                else if (isLfm2)
                {
                    DispatchMatMul(layer.ShortConvInProj, _normBuf.DeviceAddress, _bcxBuf.DeviceAddress, 0UL, (uint)nTok);
                    ComputeBarrier();

                    DispatchLfm2ShortConv(_bcxBuf.DeviceAddress, convAddr, layer.ShortConvConv.Addr, _convOutBuf.DeviceAddress,
                        embd, (uint)_hp.ShortConvLCache, (uint)nTok, isBatch ? 1u : 0u);
                    ComputeBarrier();

                    DispatchMatMul(layer.ShortConvOutProj, _convOutBuf.DeviceAddress, _projBuf.DeviceAddress, 0UL, (uint)nTok);
                }
            }
            else
            {
                var isSwa = _hp.IsSwaLayer[il];
                var nHeads = (uint)_hp.HeadCount;
                var nKvHeads = (uint)_hp.HeadCountKv(il);
                var headDim = (uint)_hp.HeadDim(il);
                var qDim = nHeads * headDim;
                var hasOwnKv = _hp.HasOwnKv(il);
                var effKv = _hp.EffectiveKvLayer(il);
                var rotDim = (uint)(isSwa ? _hp.RopeDimCountSwa : _hp.RopeDimCount);
                var freqBase = isSwa ? _hp.RopeFreqBaseSwa : _hp.RopeFreqBase;
                var freqFactorsAddr = isSwa ? 0UL : _ropeFreqs.Addr;
                var attnScale = _hp.AttentionScale > 0f ? _hp.AttentionScale : 1f / MathF.Sqrt(headDim);
                var swaWindow = (uint)(isSwa ? _hp.SlidingWindow : 0);

                // Q, K, V projections run concurrently in the same wave before a single barrier!
                if (isQwen35)
                    DispatchMatMul(layer.AttnQ, _normBuf.DeviceAddress, _ssmQkvBuf.DeviceAddress, 0UL, (uint)nTok);
                else
                    DispatchMatMul(layer.AttnQ, _normBuf.DeviceAddress, _qBuf.DeviceAddress, layer.AttnQBias.Addr, (uint)nTok);

                if (hasOwnKv)
                {
                    DispatchMatMul(layer.AttnK, _normBuf.DeviceAddress, _kBuf.DeviceAddress, layer.AttnKBias.Addr, (uint)nTok);
                    if (layer.AttnV.Buffer != null)
                        DispatchMatMul(layer.AttnV, _normBuf.DeviceAddress, _vBuf.DeviceAddress, layer.AttnVBias.Addr, (uint)nTok);
                    else
                    {
                        _ctx.TransferBarrier(_activeCmd);
                        var copyLen = (ulong)nTok * (ulong)(nKvHeads * headDim) * sizeof(float);
                        var r = new BufferCopy { Size = copyLen };
                        _ctx.Vk.CmdCopyBuffer(_activeCmd, _kBuf.Handle, _vBuf.Handle, 1, &r);
                        _ctx.TransferBarrier(_activeCmd);
                    }
                }
                _ctx.ComputeBarrier(_activeCmd);

                if (isQwen35)
                {
                    DispatchQwen35SplitQg(_ssmQkvBuf.DeviceAddress, _qBuf.DeviceAddress, _gateBuf.DeviceAddress, nHeads, headDim, (uint)nTok);
                    ComputeBarrier();
                }

                var kCacheAddr = isBatch ? _tableAHostBuf.DeviceAddress + (ulong)(il * nTok) * sizeof(ulong) : singleSlot.K[effKv].DeviceAddress;
                var vCacheAddr = isBatch ? _tableBHostBuf.DeviceAddress + (ulong)(il * nTok) * sizeof(ulong) : singleSlot.V[effKv].DeviceAddress;

                // Fused QK-Norm + RoPE(Q & K) + optional V-Norm + KV Cache Store (replaces up to 5 dispatches & 3 barriers with 1!).
                if (headDim <= 512u)
                {
                    var flags = (isBatch ? 1u : 0u) | (hasOwnKv ? 2u : 0u) | ((hasOwnKv && isGemma4) ? 4u : 0u);
                    DispatchQkNormRopeKvStore(
                        _qBuf.DeviceAddress, _kBuf.DeviceAddress, _vBuf.DeviceAddress,
                        layer.AttnQNorm.Addr, hasOwnKv ? layer.AttnKNorm.Addr : 0UL,
                        kCacheAddr, vCacheAddr, _posHostBuf.DeviceAddress, freqFactorsAddr,
                        nHeads, nKvHeads, headDim, rotDim, (uint)_hp.RopeMode, flags,
                        _hp.RmsNormEps, freqBase, (uint)nTok);
                    ComputeBarrier();
                }
                else
                {
                    var anyNorm = false;
                    if (layer.AttnQNorm.Buffer != null)
                    {
                        DispatchRmsNorm(_qBuf.DeviceAddress, layer.AttnQNorm.Addr, _qBuf.DeviceAddress, headDim, (uint)nTok * nHeads, _hp.RmsNormEps, 1f);
                        anyNorm = true;
                    }
                    if (hasOwnKv && layer.AttnKNorm.Buffer != null)
                    {
                        DispatchRmsNorm(_kBuf.DeviceAddress, layer.AttnKNorm.Addr, _kBuf.DeviceAddress, headDim, (uint)nTok * nKvHeads, _hp.RmsNormEps, 1f);
                        anyNorm = true;
                    }
                    if (hasOwnKv && isGemma4)
                    {
                        DispatchRmsNorm(_vBuf.DeviceAddress, 0UL, _vBuf.DeviceAddress, headDim, (uint)nTok * nKvHeads, _hp.RmsNormEps, 1f);
                        anyNorm = true;
                    }
                    if (anyNorm) ComputeBarrier();

                    DispatchRoPE(_qBuf.DeviceAddress, _posHostBuf.DeviceAddress, freqFactorsAddr, nHeads, headDim, rotDim, (uint)nTok, (uint)_hp.RopeMode, freqBase);
                    if (hasOwnKv)
                        DispatchRoPE(_kBuf.DeviceAddress, _posHostBuf.DeviceAddress, freqFactorsAddr, nKvHeads, headDim, rotDim, (uint)nTok, (uint)_hp.RopeMode, freqBase);
                    ComputeBarrier();

                    if (hasOwnKv)
                    {
                        DispatchKvStore(_kBuf.DeviceAddress, _vBuf.DeviceAddress, kCacheAddr, vCacheAddr, _posHostBuf.DeviceAddress, nKvHeads * headDim, (uint)nTok, isBatch ? 1u : 0u);
                        ComputeBarrier();
                    }
                }

                DispatchGqaAttn(_qBuf.DeviceAddress, kCacheAddr, vCacheAddr, _attnOutBuf.DeviceAddress, _posHostBuf.DeviceAddress,
                    nHeads, nKvHeads, headDim, (uint)nTok, swaWindow, isBatch ? 1u : 0u, attnScale);
                ComputeBarrier();

                if (isQwen35)
                {
                    DispatchElemOp(_attnOutBuf.DeviceAddress, _gateBuf.DeviceAddress, _attnOutBuf.DeviceAddress, (uint)nTok * qDim, mode: 5u, 0f);
                    ComputeBarrier();
                }

                DispatchMatMul(layer.AttnO, _attnOutBuf.DeviceAddress, _projBuf.DeviceAddress, 0UL, (uint)nTok);
            }
            ComputeBarrier();

            // Post-attention norm (Gemma 4 only) + fused residual add & FFN RMSNorm!
            var nFf = (uint)_hp.FeedForwardLength(il);
            if (isGemma4 && layer.AttnPostNorm.Buffer != null)
            {
                DispatchRmsNorm(_projBuf.DeviceAddress, layer.AttnPostNorm.Addr, _projBuf.DeviceAddress, embd, (uint)nTok, _hp.RmsNormEps, 1f);
                ComputeBarrier();
            }
            DispatchAddRmsNorm(_xBuf.DeviceAddress, _projBuf.DeviceAddress, layer.FfnNorm.Addr, _normBuf.DeviceAddress, embd, (uint)nTok, _hp.RmsNormEps, 1f);
            ComputeBarrier();

            // FFN Gate + Up + Activation (fused 1-barrier shader for decode/small-batch AND fused Tensor Core CoopMat for prefill!)
            if (nTok < 16 && CanFuseGateUp(layer.FfnGate, layer.FfnUp))
            {
                DispatchMatMulGateUp(layer.FfnGate, layer.FfnUp, _normBuf.DeviceAddress, _ffnActBuf.DeviceAddress, (uint)nTok, isGemma4 ? 1u : 0u);
                ComputeBarrier();
            }
            else if (nTok >= 16 && _ctx.SupportsCooperativeMatrix && CanFuseGateUpCoop(layer.FfnGate, layer.FfnUp))
            {
                DispatchMatMulGateUpCoop(layer.FfnGate, layer.FfnUp, _normBuf.DeviceAddress, _ffnActBuf.DeviceAddress, (uint)nTok, isGemma4 ? 1u : 0u);
                ComputeBarrier();
            }
            else
            {
                DispatchMatMul(layer.FfnGate, _normBuf.DeviceAddress, _ffnGateBuf.DeviceAddress, 0UL, (uint)nTok);
                DispatchMatMul(layer.FfnUp, _normBuf.DeviceAddress, _ffnUpBuf.DeviceAddress, 0UL, (uint)nTok);
                ComputeBarrier();

                DispatchElemOp(_ffnGateBuf.DeviceAddress, _ffnUpBuf.DeviceAddress, _ffnActBuf.DeviceAddress, (uint)nTok * nFf, mode: isGemma4 ? 1u : 0u, 0f);
                ComputeBarrier();
            }

            DispatchMatMul(layer.FfnDown, _ffnActBuf.DeviceAddress, _projBuf.DeviceAddress, 0UL, (uint)nTok);
            ComputeBarrier();

            var hasPostFfnExtras = (isGemma4 && (layer.FfnPostNorm.Buffer != null || layer.PleInpGate.Buffer != null)) || layer.LayerOutputScale.Buffer != null;
            if (!hasPostFfnExtras && il + 1 < _hp.BlockCount)
            {
                // Fuse FFN residual add + NEXT layer's pre-attention RMSNorm in 1 dispatch & 1 barrier!
                DispatchAddRmsNorm(_xBuf.DeviceAddress, _projBuf.DeviceAddress, _layers[il + 1].AttnNorm.Addr, _normBuf.DeviceAddress, embd, (uint)nTok, _hp.RmsNormEps, 1f);
                ComputeBarrier();
                normReady = true;
            }
            else if (!hasPostFfnExtras && il + 1 == _hp.BlockCount && computeLogits && (!logitsOnlyLast || nTok == 1))
            {
                // Fuse final layer FFN residual add + OutputNorm in 1 dispatch & 1 barrier!
                DispatchAddRmsNorm(_xBuf.DeviceAddress, _projBuf.DeviceAddress, _outputNorm.Addr, _normBuf.DeviceAddress, embd, (uint)nTok, _hp.RmsNormEps, 1f);
                ComputeBarrier();
                normReady = true;
            }
            else
            {
                if (isGemma4 && layer.FfnPostNorm.Buffer != null)
                {
                    DispatchRmsNorm(_projBuf.DeviceAddress, layer.FfnPostNorm.Addr, _projBuf.DeviceAddress, embd, (uint)nTok, _hp.RmsNormEps, 1f);
                    ComputeBarrier();
                }

                // FFN residual x += proj
                DispatchElemOp(_xBuf.DeviceAddress, _projBuf.DeviceAddress, _xBuf.DeviceAddress, (uint)nTok * embd, mode: 2u, 0f);
                ComputeBarrier();

                // Gemma 4 PLE layer gate + fused gelu*pleAll + proj + post_norm + residual
                if (isGemma4 && layer.PleInpGate.Buffer != null)
                {
                    var pleDim = (uint)_hp.EmbeddingLengthPerLayer;
                    DispatchMatMul(layer.PleInpGate, _xBuf.DeviceAddress, _pleGateBuf.DeviceAddress, 0UL, (uint)nTok);
                    ComputeBarrier();
                    DispatchGemma4PleMul(_pleGateBuf.DeviceAddress, _pleAllBuf.DeviceAddress, pleDim, (uint)_hp.BlockCount, (uint)il, (uint)nTok);
                    ComputeBarrier();
                    DispatchMatMul(layer.PleProj, _pleGateBuf.DeviceAddress, _pleProjOutBuf.DeviceAddress, 0UL, (uint)nTok);
                    ComputeBarrier();
                    DispatchRmsNorm(_pleProjOutBuf.DeviceAddress, layer.PlePostNorm.Addr, _pleProjOutBuf.DeviceAddress, embd, (uint)nTok, _hp.RmsNormEps, 1f);
                    ComputeBarrier();
                    DispatchElemOp(_xBuf.DeviceAddress, _pleProjOutBuf.DeviceAddress, _xBuf.DeviceAddress, (uint)nTok * embd, mode: 2u, 0f);
                    ComputeBarrier();
                }

                if (layer.LayerOutputScale.Buffer != null)
                {
                    DispatchElemOp(_xBuf.DeviceAddress, layer.LayerOutputScale.Addr, _xBuf.DeviceAddress, (uint)nTok * embd, mode: 8u, 0f);
                    ComputeBarrier();
                }
            }
        }

        // Final norm + LM head
        if (computeLogits)
        {
            var outToks = logitsOnlyLast ? 1u : (uint)nTok;
            if (!normReady)
            {
                var srcXAddr = logitsOnlyLast
                    ? _xBuf.DeviceAddress + (ulong)(nTok - 1) * embd * sizeof(float)
                    : _xBuf.DeviceAddress;
                DispatchRmsNorm(srcXAddr, _outputNorm.Addr, _normBuf.DeviceAddress, embd, outToks, _hp.RmsNormEps, 1f);
                ComputeBarrier();
            }

            DispatchMatMul(_outputWeight, _normBuf.DeviceAddress, _logitsBuf.DeviceAddress, 0UL, outToks);
            if (_hp.FinalLogitSoftcapping > 0f)
            {
                ComputeBarrier();
                DispatchElemOp(_logitsBuf.DeviceAddress, 0UL, _logitsBuf.DeviceAddress, outToks * (uint)_hp.VocabSize, mode: 7u, _hp.FinalLogitSoftcapping);
            }
        }
    }

    // =========================================================================
    // Typed Push-Constant Dispatch Helpers
    // =========================================================================

    [StructLayout(LayoutKind.Sequential)]
    private struct MatMulPush { public ulong W, X, Y, Bias; public uint K, M, N, RowBytes; }

    private void ComputeBarrier() => _ctx.ComputeBarrier(_activeCmd);

    private void DispatchMatMul(GpuTensor w, ulong xAddr, ulong yAddr, ulong biasAddr, uint nTok)
    {
        // Use VK_KHR_cooperative_matrix (16x16x16 FP16->FP32 Tensor Cores) for prefill when supported!
        // Skip CoopMat for tiny M <= 32 (e.g., Qwen3.5 ssmAlpha/Beta M=16) where matmul_* launches 32x more WGs!
        if (nTok >= 16u && w.M > 32u && _ctx.SupportsCooperativeMatrix)
        {
            // High-occupancy 2-warp 16x32x64 Tensor Core shader for small M <= 512 (e.g., K/V projections M=128..512 where coop32 under-fills SMs).
            if (w.M <= 512u)
            {
                var coop16x32 = w.Type switch
                {
                    GgmlType.Q4_K when (w.K & 255u) == 0u => "matmul_coop16x32_q4_k",
                    GgmlType.Q6_K when (w.K & 255u) == 0u => "matmul_coop16x32_q6_k",
                    GgmlType.Q5_0 when (w.K & 63u) == 0u => "matmul_coop16x32_q5_0",
                    _ => null
                };
                if (coop16x32 != null)
                {
                    var c16x32 = new MatMulPush { W = w.Addr, X = xAddr, Y = yAddr, Bias = biasAddr, K = w.K, M = w.M, N = nTok, RowBytes = w.RowBytes };
                    BindAndDispatch(coop16x32, &c16x32, (uint)sizeof(MatMulPush), (w.M + 15u) / 16u, (nTok + 31u) / 32u, 1u);
                    return;
                }
            }

            var coopShader = w.Type switch
            {
                GgmlType.Q4_K when (w.K & 255u) == 0u => "matmul_coop32_q4_k",
                GgmlType.Q6_K when (w.K & 255u) == 0u => "matmul_coop32_q6_k",
                GgmlType.Q5_0 when (w.K & 63u) == 0u => "matmul_coop32_q5_0",
                GgmlType.Q8_0 when (w.K & 63u) == 0u => "matmul_coop32_q8_0",
                GgmlType.Q4_0 when (w.K & 63u) == 0u => "matmul_coop32_q4_0",
                _ => null
            };
            if (coopShader != null)
            {
                var cpc = new MatMulPush { W = w.Addr, X = xAddr, Y = yAddr, Bias = biasAddr, K = w.K, M = w.M, N = nTok, RowBytes = w.RowBytes };
                BindAndDispatch(coopShader, &cpc, (uint)sizeof(MatMulPush), (w.M + 31u) / 32u, (nTok + 31u) / 32u, 1u);
                return;
            }
        }

        // Multi-warp Split-K decode fast path (1 row/WG -> 2x-4x SM occupancy & shorter K loop on M <= 8192)!
        if (nTok == 1u && w.M <= 8192u)
        {
            var splitShader = w.Type switch
            {
                GgmlType.Q4_K when w.K >= 1024u => "matmul_split4_q4_k",
                GgmlType.Q6_K when w.K >= 1024u => "matmul_split4_q6_k",
                GgmlType.Q5_0 when w.K >= 512u => "matmul_split2_q5_0",
                GgmlType.Q8_0 when w.K >= 512u => "matmul_split2_q8_0",
                _ => null
            };
            if (splitShader != null)
            {
                var spc = new MatMulPush { W = w.Addr, X = xAddr, Y = yAddr, Bias = biasAddr, K = w.K, M = w.M, N = 1u, RowBytes = w.RowBytes };
                BindAndDispatch(splitShader, &spc, (uint)sizeof(MatMulPush), w.M, 1u, 1u);
                return;
            }
        }

        // Pure FP32 32x32x32 shared-memory tiled GEMM fallback for non-coopmat GPUs (Q5_0/Q8_0/Q4_0).
        if (nTok >= 16u)
        {
            var tileShader = w.Type switch
            {
                GgmlType.Q5_0 when (w.K & 31u) == 0u => "matmul_tile32_q5_0",
                GgmlType.Q8_0 when (w.K & 31u) == 0u => "matmul_tile32_q8_0",
                GgmlType.Q4_0 when (w.K & 31u) == 0u => "matmul_tile32_q4_0",
                _ => null
            };
            if (tileShader != null)
            {
                var tpc = new MatMulPush { W = w.Addr, X = xAddr, Y = yAddr, Bias = biasAddr, K = w.K, M = w.M, N = nTok, RowBytes = w.RowBytes };
                BindAndDispatch(tileShader, &tpc, (uint)sizeof(MatMulPush), (w.M + 31u) / 32u, (nTok + 31u) / 32u, 1u);
                return;
            }
        }

        var shaderName = w.Type switch
        {
            GgmlType.Q4_K => "matmul_q4_k",
            GgmlType.Q5_K => "matmul_q5_k",
            GgmlType.Q6_K => "matmul_q6_k",
            GgmlType.Q8_0 => "matmul_q8_0",
            GgmlType.Q5_0 => "matmul_q5_0",
            GgmlType.Q4_0 => "matmul_q4_0",
            GgmlType.BF16 => "matmul_bf16",
            GgmlType.F16 => "matmul_f16",
            GgmlType.F32 => "matmul_f32",
            _ => throw new NotSupportedException($"Unsupported GPU MatMul type {w.Type}")
        };
        var pc = new MatMulPush { W = w.Addr, X = xAddr, Y = yAddr, Bias = biasAddr, K = w.K, M = w.M, N = nTok, RowBytes = w.RowBytes };
        BindAndDispatch(shaderName, &pc, (uint)sizeof(MatMulPush), (w.M + 1u) / 2u, (nTok + 3u) / 4u, 1u);
    }

    private static bool CanFuseGateUp(GpuTensor wGate, GpuTensor wUp) =>
        wGate.Type == wUp.Type && wGate.RowBytes == wUp.RowBytes && wGate.Type is GgmlType.Q4_K or GgmlType.Q6_K or GgmlType.Q5_0 or GgmlType.Q8_0;

    private static bool CanFuseGateUpCoop(GpuTensor wGate, GpuTensor wUp) =>
        wGate.Type == wUp.Type && wGate.RowBytes == wUp.RowBytes && (
            (wGate.Type == GgmlType.Q4_K && (wGate.K & 255u) == 0u) ||
            (wGate.Type == GgmlType.Q5_0 && (wGate.K & 63u) == 0u));

    [StructLayout(LayoutKind.Sequential)]
    private struct GateUpPush { public ulong WGate, WUp, X, Y; public uint K, M, N, RowBytes, ActMode; }

    private void DispatchMatMulGateUpCoop(GpuTensor wGate, GpuTensor wUp, ulong xAddr, ulong yAddr, uint nTok, uint actMode)
    {
        var pc = new GateUpPush { WGate = wGate.Addr, WUp = wUp.Addr, X = xAddr, Y = yAddr, K = wGate.K, M = wGate.M, N = nTok, RowBytes = wGate.RowBytes, ActMode = actMode };
        var shader = wGate.Type == GgmlType.Q4_K ? "matmul_coop32_gate_up_q4_k" : "matmul_coop32_gate_up_q5_0";
        BindAndDispatch(shader, &pc, (uint)sizeof(GateUpPush), (wGate.M + 31u) / 32u, (nTok + 31u) / 32u, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct EmbedPush { public ulong W, TokIds, Out; public uint Embd, NTok, RowBytes, TypeCode; public float Scale; }

    private void DispatchEmbedLookup(GpuTensor embdTensor, ulong tokAddr, ulong outAddr, uint nTok, float scale)
    {
        var pc = new EmbedPush { W = embdTensor.Addr, TokIds = tokAddr, Out = outAddr, Embd = embdTensor.K, NTok = nTok, RowBytes = embdTensor.RowBytes, TypeCode = _tokenEmbdTypeCode, Scale = scale };
        BindAndDispatch("embed_lookup", &pc, (uint)sizeof(EmbedPush), (embdTensor.K + 255u) / 256u, nTok, 1u);
    }

    private void DispatchMatMulGateUp(GpuTensor wGate, GpuTensor wUp, ulong xAddr, ulong yAddr, uint nTok, uint actMode)
    {
        var pc = new GateUpPush { WGate = wGate.Addr, WUp = wUp.Addr, X = xAddr, Y = yAddr, K = wGate.K, M = wGate.M, N = nTok, RowBytes = wGate.RowBytes, ActMode = actMode };
        if (nTok == 1u && wGate.M <= 8192u)
        {
            if (wGate.Type == GgmlType.Q4_K && wGate.K >= 1024u)
            {
                BindAndDispatch("matmul_gate_up_split4_q4_k", &pc, (uint)sizeof(GateUpPush), wGate.M, 1u, 1u);
                return;
            }
            if (wGate.Type == GgmlType.Q5_0 && wGate.K >= 512u)
            {
                BindAndDispatch("matmul_gate_up_split2_q5_0", &pc, (uint)sizeof(GateUpPush), wGate.M, 1u, 1u);
                return;
            }
        }

        var shaderName = wGate.Type switch
        {
            GgmlType.Q4_K => "matmul_gate_up_q4_k",
            GgmlType.Q6_K => "matmul_gate_up_q6_k",
            GgmlType.Q5_0 => "matmul_gate_up_q5_0",
            GgmlType.Q8_0 => "matmul_gate_up_q8_0",
            _ => throw new NotSupportedException($"Unsupported fused Gate+Up type {wGate.Type}")
        };
        BindAndDispatch(shaderName, &pc, (uint)sizeof(GateUpPush), (wGate.M + 1u) / 2u, nTok, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct RmsNormPush { public ulong Src, W, Dst; public uint N, Rows; public float Eps, ExtraScale; }

    private void DispatchRmsNorm(ulong src, ulong w, ulong dst, uint n, uint rows, float eps, float extraScale)
    {
        var pc = new RmsNormPush { Src = src, W = w, Dst = dst, N = n, Rows = rows, Eps = eps, ExtraScale = extraScale };
        BindAndDispatch("rms_norm", &pc, (uint)sizeof(RmsNormPush), rows, 1u, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AddRmsNormPush { public ulong X, Proj, W, Dst; public uint N, Rows; public float Eps, ExtraScale; }

    private void DispatchAddRmsNorm(ulong x, ulong proj, ulong w, ulong dst, uint n, uint rows, float eps, float extraScale)
    {
        var pc = new AddRmsNormPush { X = x, Proj = proj, W = w, Dst = dst, N = n, Rows = rows, Eps = eps, ExtraScale = extraScale };
        BindAndDispatch("add_rms_norm", &pc, (uint)sizeof(AddRmsNormPush), rows, 1u, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct QkNormRopeKvPush
    {
        public ulong Q, K, V, QNorm, KNorm, KCache, VCache, Pos, FreqFactors;
        public uint NHeads, NKvHeads, HeadDim, RotDim, Mode, Flags;
        public float Eps, FreqBase;
    }

    private void DispatchQkNormRopeKvStore(
        ulong q, ulong k, ulong v, ulong qNorm, ulong kNorm, ulong kCache, ulong vCache, ulong pos, ulong freqFactors,
        uint nHeads, uint nKvHeads, uint headDim, uint rotDim, uint mode, uint flags, float eps, float freqBase, uint nTok)
    {
        var pc = new QkNormRopeKvPush
        {
            Q = q, K = k, V = v, QNorm = qNorm, KNorm = kNorm, KCache = kCache, VCache = vCache, Pos = pos, FreqFactors = freqFactors,
            NHeads = nHeads, NKvHeads = nKvHeads, HeadDim = headDim, RotDim = rotDim, Mode = mode, Flags = flags, Eps = eps, FreqBase = freqBase
        };
        var wgX = (flags & 2u) != 0u ? (nHeads + nKvHeads) : nHeads;
        var shader = (headDim <= 128u && rotDim == headDim && (flags & 4u) == 0u)
            ? "qk_norm_rope_kv_store_1w"
            : "qk_norm_rope_kv_store";
        BindAndDispatch(shader, &pc, (uint)sizeof(QkNormRopeKvPush), wgX, nTok, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct RopePush { public ulong Data, Pos, FreqFactors; public uint NHeads, HeadDim, RotDim, NTok, Mode; public float FreqBase; }

    private void DispatchRoPE(ulong data, ulong pos, ulong freqFactors, uint nHeads, uint headDim, uint rotDim, uint nTok, uint mode, float freqBase)
    {
        var pc = new RopePush { Data = data, Pos = pos, FreqFactors = freqFactors, NHeads = nHeads, HeadDim = headDim, RotDim = rotDim, NTok = nTok, Mode = mode, FreqBase = freqBase };
        var totalPairs = nTok * nHeads * (rotDim >> 1);
        BindAndDispatch("rope", &pc, (uint)sizeof(RopePush), (totalPairs + 63u) / 64u, 1u, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ElemOpPush { public ulong A, B, Dst; public uint N, Mode; public float Scalar; }

    private void DispatchElemOp(ulong a, ulong b, ulong dst, uint n, uint mode, float scalar)
    {
        var pc = new ElemOpPush { A = a, B = b, Dst = dst, N = n, Mode = mode, Scalar = scalar };
        BindAndDispatch("elem_op", &pc, (uint)sizeof(ElemOpPush), (n + 255u) / 256u, 1u, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct SplitQgPush { public ulong Src, Q, Gate; public uint NHeads, HeadDim, NTok; }

    private void DispatchQwen35SplitQg(ulong src, ulong q, ulong gate, uint nHeads, uint headDim, uint nTok)
    {
        var pc = new SplitQgPush { Src = src, Q = q, Gate = gate, NHeads = nHeads, HeadDim = headDim, NTok = nTok };
        var total = nTok * nHeads * headDim;
        BindAndDispatch("qwen35_split_qg", &pc, (uint)sizeof(SplitQgPush), (total + 255u) / 256u, 1u, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct GatedNormPush { public ulong X, W, Z; public uint HeadDim, TotalHeads; public float Eps; }

    private void DispatchQwen35GatedNorm(ulong x, ulong w, ulong z, uint headDim, uint totalHeads, float eps)
    {
        var pc = new GatedNormPush { X = x, W = w, Z = z, HeadDim = headDim, TotalHeads = totalHeads, Eps = eps };
        BindAndDispatch("qwen35_gated_norm", &pc, (uint)sizeof(GatedNormPush), totalHeads, 1u, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct KvStorePush { public ulong KSrc, VSrc, KDst, VDst, Pos; public uint KvDim, NTok, TableMode; }

    private void DispatchKvStore(ulong kSrc, ulong vSrc, ulong kDst, ulong vDst, ulong pos, uint kvDim, uint nTok, uint tableMode)
    {
        var pc = new KvStorePush { KSrc = kSrc, VSrc = vSrc, KDst = kDst, VDst = vDst, Pos = pos, KvDim = kvDim, NTok = nTok, TableMode = tableMode };
        var total = nTok * kvDim;
        BindAndDispatch("kv_store", &pc, (uint)sizeof(KvStorePush), (total + 255u) / 256u, 1u, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct GqaAttnPush { public ulong Q, KC, VC, Out, Pos; public uint NHeads, NKvHeads, HeadDim, NTok, SwaWindow, TableMode; public float Scale; }

    private void DispatchGqaAttn(ulong q, ulong kc, ulong vc, ulong outAddr, ulong pos, uint nHeads, uint nKvHeads, uint headDim, uint nTok, uint swaWindow, uint tableMode, float scale)
    {
        var pc = new GqaAttnPush { Q = q, KC = kc, VC = vc, Out = outAddr, Pos = pos, NHeads = nHeads, NKvHeads = nKvHeads, HeadDim = headDim, NTok = nTok, SwaWindow = swaWindow, TableMode = tableMode, Scale = scale };
        if (tableMode == 0u && nTok >= 16u && (headDim == 64u || headDim == 128u))
        {
            BindAndDispatch("gqa_attn_prefill", &pc, (uint)sizeof(GqaAttnPush), nHeads, (nTok + 7u) / 8u, 1u);
            return;
        }
        var shader = (nTok == 1u && (headDim == 64u || headDim == 128u)) ? "gqa_attn_decode" : "gqa_attn";
        BindAndDispatch(shader, &pc, (uint)sizeof(GqaAttnPush), nHeads, nTok, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ShortConvPush { public ulong Bcx, State, W, Out; public uint Embd, KernelSize, NTok, TableMode; }

    private void DispatchLfm2ShortConv(ulong bcx, ulong state, ulong w, ulong outAddr, uint embd, uint kernel, uint nTok, uint tableMode)
    {
        var pc = new ShortConvPush { Bcx = bcx, State = state, W = w, Out = outAddr, Embd = embd, KernelSize = kernel, NTok = nTok, TableMode = tableMode };
        BindAndDispatch("lfm2_shortconv", &pc, (uint)sizeof(ShortConvPush), (embd + 255u) / 256u, tableMode != 0u ? nTok : 1u, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Conv1DPush { public ulong Qkv, State, W, Out; public uint Channels, KernelSize, NTok, TableMode; }

    private void DispatchQwen35Conv1D(ulong qkv, ulong state, ulong w, ulong outAddr, uint channels, uint kernel, uint nTok, uint tableMode)
    {
        var pc = new Conv1DPush { Qkv = qkv, State = state, W = w, Out = outAddr, Channels = channels, KernelSize = kernel, NTok = nTok, TableMode = tableMode };
        BindAndDispatch("qwen35_conv1d", &pc, (uint)sizeof(Conv1DPush), (channels + 31u) / 32u, tableMode != 0u ? nTok : 1u, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct GdnPush { public ulong ConvOut, Alpha, Beta, SsmA, DtBias, SsmState, Out; public uint NKHeads, NVHeads, HeadDim, NTok, TableMode; public float Eps; }

    private void DispatchQwen35Gdn(ulong convOut, ulong alpha, ulong beta, ulong ssmA, ulong dtBias, ulong ssmState, ulong outAddr, uint nK, uint nV, uint headDim, uint nTok, uint tableMode, float eps)
    {
        var pc = new GdnPush { ConvOut = convOut, Alpha = alpha, Beta = beta, SsmA = ssmA, DtBias = dtBias, SsmState = ssmState, Out = outAddr, NKHeads = nK, NVHeads = nV, HeadDim = headDim, NTok = nTok, TableMode = tableMode, Eps = eps };
        if (headDim == 128u && _ctx.SubgroupSize == 32u && _ctx.SupportsSubgroupShuffle)
            BindAndDispatch("qwen35_gdn_128", &pc, (uint)sizeof(GdnPush), nV * 32u, tableMode != 0u ? nTok : 1u, 1u);
        else
            BindAndDispatch("qwen35_gdn", &pc, (uint)sizeof(GdnPush), nV, tableMode != 0u ? nTok : 1u, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PleCombinePush { public ulong PleProj, PleTok, NormW; public uint PleDim, TotalRows; public float ProjEps, InvSqrt2; }

    private void DispatchGemma4PleCombine(ulong pleProj, ulong pleTok, ulong normW, uint pleDim, uint totalRows, float projEps, float invSqrt2)
    {
        var pc = new PleCombinePush { PleProj = pleProj, PleTok = pleTok, NormW = normW, PleDim = pleDim, TotalRows = totalRows, ProjEps = projEps, InvSqrt2 = invSqrt2 };
        BindAndDispatch("gemma4_ple_combine", &pc, (uint)sizeof(PleCombinePush), totalRows, 1u, 1u);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PleMulPush { public ulong PleGate, PleAll; public uint PleDim, NLayers, LayerIdx, NTok; }

    private void DispatchGemma4PleMul(ulong pleGate, ulong pleAll, uint pleDim, uint nLayers, uint layerIdx, uint nTok)
    {
        var pc = new PleMulPush { PleGate = pleGate, PleAll = pleAll, PleDim = pleDim, NLayers = nLayers, LayerIdx = layerIdx, NTok = nTok };
        var total = nTok * pleDim;
        BindAndDispatch("gemma4_ple_mul", &pc, (uint)sizeof(PleMulPush), (total + 255u) / 256u, 1u, 1u);
    }

    private void BindAndDispatch(string shaderName, void* pushConstants, uint pcBytes, uint gx, uint gy, uint gz)
    {
        var pipe = _shaders.Get(shaderName);
        if (pipe.Handle != _lastBoundPipeline.Handle)
        {
            _ctx.Vk.CmdBindPipeline(_activeCmd, PipelineBindPoint.Compute, pipe);
            _lastBoundPipeline = pipe;
        }
        _ctx.Vk.CmdPushConstants(_activeCmd, _shaders.Layout, ShaderStageFlags.ComputeBit, 0, pcBytes, pushConstants);
        _ctx.Vk.CmdDispatch(_activeCmd, gx, gy, gz);
    }

    private int _scratchLogitRows;

    private void EnsureScratch(int nTok, int minLogitRows)
    {
        var neededPosBytes = (ulong)nTok * sizeof(int);
        if (neededPosBytes > _posHostBuf.Size)
        {
            _posHostBuf.Dispose();
            _posHostBuf = _ctx.AllocateBuffer(neededPosBytes, deviceLocal: false, mapHost: true);
            _tokHostBuf.Dispose();
            _tokHostBuf = _ctx.AllocateBuffer(neededPosBytes, deviceLocal: false, mapHost: true);
            _scratchGen++;
        }

        if (nTok <= _scratchMaxTok && minLogitRows <= _scratchLogitRows) return;
        DisposeScratch();
        _scratchGen++;
        _scratchMaxTok = Math.Max(nTok, 16);
        _scratchLogitRows = Math.Max(minLogitRows, 16);

        var embd = (ulong)_hp.EmbeddingLength;
        var maxHeadDim = (ulong)Math.Max(_hp.KeyLength, _hp.KeyLengthSwa);
        var maxQDim = (ulong)_hp.HeadCount * maxHeadDim;
        var maxKvHeads = 1UL;
        for (var i = 0; i < _hp.BlockCount; i++) maxKvHeads = Math.Max(maxKvHeads, (ulong)_hp.HeadCountKv(i));
        var maxKvDim = maxKvHeads * maxHeadDim;
        var maxFf = 0UL;
        for (var i = 0; i < _hp.BlockCount; i++) maxFf = Math.Max(maxFf, (ulong)_hp.FeedForwardLength(i));

        var nt = (ulong)_scratchMaxTok;
        _xBuf = _ctx.AllocateBuffer(nt * embd * 4, true);
        _normBuf = _ctx.AllocateBuffer(nt * embd * 4, true);
        _qBuf = _ctx.AllocateBuffer(nt * maxQDim * 4, true);
        _kBuf = _ctx.AllocateBuffer(nt * maxKvDim * 4, true);
        _vBuf = _ctx.AllocateBuffer(nt * maxKvDim * 4, true);
        _gateBuf = _ctx.AllocateBuffer(nt * maxQDim * 4, true);
        _projBuf = _ctx.AllocateBuffer(nt * embd * 4, true);
        _ffnGateBuf = _ctx.AllocateBuffer(nt * maxFf * 4, true);
        _ffnUpBuf = _ctx.AllocateBuffer(nt * maxFf * 4, true);
        _ffnActBuf = _ctx.AllocateBuffer(nt * maxFf * 4, true);

        // Logits buffer holds at least _scratchLogitRows vocab rows (covers single-token prefill & multi-sequence batch decode).
        _logitsBuf = _ctx.AllocateBuffer((ulong)_scratchLogitRows * (ulong)_hp.VocabSize * 4, true);

        var attnDim = maxQDim;
        if (_hp.Architecture == LlmArchitectureKind.Qwen35)
        {
            var keyDim = (ulong)(_hp.SsmStateSize * _hp.SsmGroupCount);
            var valDim = (ulong)(_hp.SsmStateSize * _hp.SsmTimeStepRank);
            var convDim = keyDim * 2 + valDim;
            attnDim = Math.Max(attnDim, valDim);
            _ssmQkvBuf = _ctx.AllocateBuffer(nt * Math.Max(convDim, 2 * maxQDim) * 4, true);
            _ssmConvOutBuf = _ctx.AllocateBuffer(nt * convDim * 4, true);
            _ssmZBuf = _ctx.AllocateBuffer(nt * valDim * 4, true);
            _ssmAlphaBuf = _ctx.AllocateBuffer(nt * (ulong)_hp.SsmTimeStepRank * 4, true);
            _ssmBetaBuf = _ctx.AllocateBuffer(nt * (ulong)_hp.SsmTimeStepRank * 4, true);
        }
        _attnOutBuf = _ctx.AllocateBuffer(nt * attnDim * 4, true);

        if (_hp.Architecture == LlmArchitectureKind.Lfm2)
        {
            _bcxBuf = _ctx.AllocateBuffer(nt * 3 * embd * 4, true);
            _convOutBuf = _ctx.AllocateBuffer(nt * embd * 4, true);
        }

        if (_hp.Architecture == LlmArchitectureKind.Gemma4 && _hp.EmbeddingLengthPerLayer > 0)
        {
            var pleDim = (ulong)_hp.EmbeddingLengthPerLayer;
            var pleTotal = (ulong)_hp.BlockCount * pleDim;
            _pleAllBuf = _ctx.AllocateBuffer(nt * pleTotal * 4, true);
            _pleTokBuf = _ctx.AllocateBuffer(nt * pleTotal * 4, true);
            _pleGateBuf = _ctx.AllocateBuffer(nt * pleDim * 4, true);
            _pleProjOutBuf = _ctx.AllocateBuffer(nt * embd * 4, true);
        }
    }

    private void DisposeScratch()
    {
        VulkanBuffer[] bufs =
        [
            _xBuf, _normBuf, _qBuf, _kBuf, _vBuf, _gateBuf, _attnOutBuf, _projBuf,
            _ffnGateBuf, _ffnUpBuf, _ffnActBuf, _logitsBuf,
            _ssmQkvBuf, _ssmConvOutBuf, _ssmZBuf, _ssmAlphaBuf, _ssmBetaBuf,
            _bcxBuf, _convOutBuf, _pleAllBuf, _pleTokBuf, _pleGateBuf, _pleProjOutBuf
        ];
        foreach (var b in bufs) b?.Dispose();
        _scratchMaxTok = 0;
        _scratchLogitRows = 0;
        _cachedDecodeSlot = null;
        _cachedPrefillSlot = null;
        _cachedBatchCount = 0;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var s in _slots.Values) s.Dispose();
        _slots.Clear();
        foreach (var s in _slotPool) s.Dispose();
        _slotPool.Clear();
        DisposeScratch();
        _posHostBuf?.Dispose();
        _tokHostBuf?.Dispose();
        _tableAHostBuf?.Dispose();
        _tableBHostBuf?.Dispose();
        foreach (var b in _weightBuffers) b.Dispose();
        _weightBuffers.Clear();
        _shaders.Dispose();
        _ctx.Dispose();
    }
}
