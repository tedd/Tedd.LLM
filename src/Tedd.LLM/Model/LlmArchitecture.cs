// Purpose: parse and normalize GGUF hyperparameters across all six supported LLM architectures.
// Responsibilities: map GGUF metadata keys into typed per-layer attention, SWA, KV-sharing, RoPE, PLE, ShortConv, and Gated DeltaNet geometry.
// Design intent: centralizes architecture quirks (Gemma 4 shared KV & dual RoPE, Qwen3.5 recurrent layers & partial RoPE, LFM2 per-layer KV heads) in one validated descriptor.
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;

namespace Tedd.LLM.Model;

/// <summary>Supported GGUF model architectures.</summary>
public enum LlmArchitectureKind
{
    Llama,
    Qwen2,
    Qwen3,
    Qwen35,
    Lfm2,
    Gemma4,

    /// <summary>The draft model of Gemma 4, see <see cref="Gemma4DraftModel"/>. It cannot run alone.</summary>
    Gemma4Assistant,
}

/// <summary>Validated architectural hyperparameters derived from GGUF metadata.</summary>
public sealed class LlmHyperParams
{
    public LlmArchitectureKind Architecture { get; init; }
    public string ArchitectureName { get; init; }
    /// <summary>Number of blocks between the token embedding and the output layer.</summary>
    public int BlockCount { get; init; }
    /// <summary>Number of blocks after those of <see cref="BlockCount"/>, which predict the tokens after the next one (multi-token prediction). They are not a part of the model output.</summary>
    public int NextnBlockCount { get; init; }
    public int ContextLength { get; init; }
    public int EmbeddingLength { get; init; }
    public int VocabSize { get; init; }
    public int HeadCount { get; init; }
    public int[] HeadCountKvPerLayer { get; init; }
    public int[] FeedForwardLengthPerLayer { get; init; }
    public int KeyLength { get; init; }
    public int ValueLength { get; init; }
    public int KeyLengthSwa { get; init; }
    public int ValueLengthSwa { get; init; }
    public float RmsNormEps { get; init; }
    public RopeMode RopeMode { get; init; }
    public float RopeFreqBase { get; init; }
    public float RopeFreqBaseSwa { get; init; }
    public int RopeDimCount { get; init; }
    public int RopeDimCountSwa { get; init; }
    /// <summary>Divisors of the rotation frequencies in the layers without a sliding window, or null when all are 1.</summary>
    internal float[] RopeFrequencyDivisors { get; init; }
    public float AttentionScale { get; init; }
    public float FinalLogitSoftcapping { get; init; }
    public int SlidingWindow { get; init; }
    public bool[] IsSwaLayer { get; init; }
    public int SharedKvLayers { get; init; }
    public int[] KvSourceLayer { get; init; } // -1 when layer owns its KV cache; else index of source layer
    public int EmbeddingLengthPerLayer { get; init; }
    public bool[] IsRecurrentLayer { get; init; }
    public bool HasAnyRecurrentLayer { get; init; }
    public int SsmConvKernel { get; init; }
    public int SsmStateSize { get; init; }
    public int SsmGroupCount { get; init; }
    public int SsmTimeStepRank { get; init; }
    public int SsmInnerSize { get; init; }
    public int ShortConvLCache { get; init; }

    public int HeadDim(int layer) => IsSwaLayer[layer] && KeyLengthSwa > 0 ? KeyLengthSwa : KeyLength;
    public int HeadCountKv(int layer) => HeadCountKvPerLayer[layer];
    public int FeedForwardLength(int layer) => FeedForwardLengthPerLayer[layer];
    /// <summary>The last layer that writes a KV cache or a recurrent state. Only the output of the model depends on the layers after it.</summary>
    public int LastStateLayer { get; init; }

    public bool HasOwnKv(int layer) => !IsRecurrentLayer[layer] && KvSourceLayer[layer] < 0 && HeadCountKvPerLayer[layer] > 0;
    public int EffectiveKvLayer(int layer) => KvSourceLayer[layer] >= 0 ? KvSourceLayer[layer] : layer;

    internal static (string Name, LlmArchitectureKind Kind) ReadArchitecture(GgufFile gguf)
    {
        var name = (gguf.GetString("general.architecture") ?? throw new InvalidDataException("GGUF missing general.architecture.")).Trim().ToLowerInvariant();
        return (name, name switch
        {
            "llama" => LlmArchitectureKind.Llama,
            "qwen2" => LlmArchitectureKind.Qwen2,
            "qwen3" => LlmArchitectureKind.Qwen3,
            "qwen35" => LlmArchitectureKind.Qwen35,
            "lfm2" => LlmArchitectureKind.Lfm2,
            "gemma4" => LlmArchitectureKind.Gemma4,
            "gemma4-assistant" => LlmArchitectureKind.Gemma4Assistant,
            _ => throw new NotSupportedException($"Unsupported GGUF architecture '{name}'.")
        });
    }

    /// <summary>Parse all hyperparameters for the GGUF model's architecture.</summary>
    public static LlmHyperParams FromGguf(GgufFile gguf, int vocabSize)
    {
        var (archName, arch) = ReadArchitecture(gguf);

        string Key(string suffix) => archName + "." + suffix;

        var blockCount = gguf.GetInt(Key("block_count"));
        if (blockCount <= 0 || blockCount > gguf.Tensors.Count) throw new InvalidDataException($"Invalid {Key("block_count")} = {blockCount} for {gguf.Tensors.Count} tensors.");

        // In the draft model of Gemma 4, all blocks are for multi-token prediction. Its own count is then the same.
        var nextnBlocks = arch == LlmArchitectureKind.Gemma4Assistant ? 0 : gguf.GetInt(Key("nextn_predict_layers"), 0);
        if (nextnBlocks < 0 || nextnBlocks >= blockCount) throw new InvalidDataException($"Invalid {Key("nextn_predict_layers")} = {nextnBlocks} for {blockCount} blocks.");
        var allBlocks = blockCount;
        blockCount -= nextnBlocks;

        var contextLength = gguf.GetInt(Key("context_length"), 4096);
        var embd = gguf.GetInt(Key("embedding_length"));
        var headCount = gguf.GetInt(Key("attention.head_count"));

        if (embd <= 0 || headCount <= 0) throw new InvalidDataException($"Invalid {Key("embedding_length")} = {embd} or {Key("attention.head_count")} = {headCount}.");

        // The arrays also have the values of the blocks for multi-token prediction.
        var kvArr = ExpandPerLayer(gguf.GetIntArray(Key("attention.head_count_kv")), allBlocks, headCount);
        var ffArr = ExpandPerLayer(gguf.GetIntArray(Key("feed_forward_length")), allBlocks, 0);

        var defaultHeadDim = embd / headCount;
        var keyLen = gguf.GetInt(Key("attention.key_length"), defaultHeadDim);
        var valLen = gguf.GetInt(Key("attention.value_length"), keyLen);
        var keyLenSwa = gguf.GetInt(Key("attention.key_length_swa"), 0);
        var valLenSwa = gguf.GetInt(Key("attention.value_length_swa"), keyLenSwa);

        var rmsEps = gguf.GetFloat(Key("attention.layer_norm_rms_epsilon"), 1e-5f);
        var ropeFreqBase = gguf.GetFloat(Key("rope.freq_base"), 10000f);
        var ropeFreqBaseSwa = gguf.GetFloat(Key("rope.freq_base_swa"), ropeFreqBase);
        var ropeDim = gguf.GetInt(Key("rope.dimension_count"), keyLen);
        var ropeDimSwa = gguf.GetInt(Key("rope.dimension_count_swa"), keyLenSwa > 0 ? keyLenSwa : ropeDim);

        var ropeMode = arch == LlmArchitectureKind.Llama ? RopeMode.Normal : RopeMode.NeoX;
        var attnScale = arch is LlmArchitectureKind.Gemma4 or LlmArchitectureKind.Gemma4Assistant ? 1.0f : 0f;
        var ropeScaling = RopeScaling.Read(gguf, arch, archName, ropeDim, ropeFreqBase, contextLength);
        if (ropeScaling.ScoreScale != 1f)
        {
            if (ropeDim != keyLen || keyLenSwa > 0) throw new NotSupportedException($"Unsupported magnitude of the RoPE scaling: {Key("rope.dimension_count")} is not {Key("attention.key_length")}.");
            attnScale = (attnScale > 0f ? attnScale : 1f / MathF.Sqrt(keyLen)) * ropeScaling.ScoreScale;
        }
        var softcap = gguf.GetFloat(Key("final_logit_softcapping"), 0f);
        var slidingWindow = gguf.GetInt(Key("attention.sliding_window"), 0);

        var isSwa = new bool[allBlocks];
        var swaPattern = gguf.GetBoolArray(Key("attention.sliding_window_pattern"));
        if (swaPattern != null)
        {
            for (var i = 0; i < blockCount; i++)
                isSwa[i] = i < swaPattern.Length && swaPattern[i];
        }

        var sharedKv = gguf.GetInt(Key("attention.shared_kv_layers"), 0);
        if (sharedKv < 0 || sharedKv >= blockCount) throw new InvalidDataException($"Invalid {Key("attention.shared_kv_layers")} = {sharedKv} for {blockCount} blocks.");
        var kvSource = new int[allBlocks];
        Array.Fill(kvSource, -1);
        if (arch == LlmArchitectureKind.Gemma4 && sharedKv > 0)
        {
            var nKvFromStart = blockCount - sharedKv;
            // Matches llama_model_gemma4::load_arch_hparams: shared layers reuse the last non-shared layer of matching SWA type.
            for (var il = nKvFromStart; il < blockCount; il++)
                kvSource[il] = nKvFromStart - (isSwa[il] ? 2 : 1);
        }

        var embdPerLayer = gguf.GetInt(Key("embedding_length_per_layer_input"), 0);

        var isRecr = new bool[allBlocks];
        if (arch == LlmArchitectureKind.Qwen35)
        {
            var recrArr = gguf.GetBoolArray(Key("attention.recurrent_layers"));
            if (recrArr != null && recrArr.Length >= blockCount)
            {
                Array.Copy(recrArr, isRecr, blockCount);
            }
            else
            {
                var fullInterval = gguf.GetInt(Key("full_attention_interval"), 4);
                for (var i = 0; i < blockCount; i++)
                    isRecr[i] = ((i + 1) % fullInterval) != 0;
            }
        }
        else if (arch == LlmArchitectureKind.Lfm2)
        {
            for (var i = 0; i < blockCount; i++)
                isRecr[i] = kvArr[i] == 0;
        }

        var hasRecr = false;
        for (var i = 0; i < blockCount; i++)
            if (isRecr[i]) { hasRecr = true; break; }

        var lastState = blockCount - 1;
        while (lastState > 0 && kvSource[lastState] >= 0) lastState--;

        return new LlmHyperParams
        {
            Architecture = arch,
            ArchitectureName = archName,
            BlockCount = blockCount,
            NextnBlockCount = nextnBlocks,
            ContextLength = contextLength,
            EmbeddingLength = embd,
            VocabSize = vocabSize,
            HeadCount = headCount,
            HeadCountKvPerLayer = kvArr,
            FeedForwardLengthPerLayer = ffArr,
            KeyLength = keyLen,
            ValueLength = valLen,
            KeyLengthSwa = keyLenSwa,
            ValueLengthSwa = valLenSwa,
            RmsNormEps = rmsEps,
            RopeMode = ropeMode,
            RopeFreqBase = ropeFreqBase,
            RopeFreqBaseSwa = ropeFreqBaseSwa,
            RopeDimCount = ropeDim,
            RopeDimCountSwa = ropeDimSwa,
            RopeFrequencyDivisors = ropeScaling.FrequencyDivisors,
            AttentionScale = attnScale,
            FinalLogitSoftcapping = softcap,
            SlidingWindow = slidingWindow,
            IsSwaLayer = isSwa,
            SharedKvLayers = sharedKv,
            KvSourceLayer = kvSource,
            EmbeddingLengthPerLayer = embdPerLayer,
            IsRecurrentLayer = isRecr,
            HasAnyRecurrentLayer = hasRecr,
            LastStateLayer = lastState,
            SsmConvKernel = gguf.GetInt(Key("ssm.conv_kernel"), 0),
            SsmStateSize = gguf.GetInt(Key("ssm.state_size"), 0),
            SsmGroupCount = gguf.GetInt(Key("ssm.group_count"), 0),
            SsmTimeStepRank = gguf.GetInt(Key("ssm.time_step_rank"), 0),
            SsmInnerSize = gguf.GetInt(Key("ssm.inner_size"), 0),
            ShortConvLCache = gguf.GetInt(Key("shortconv.l_cache"), 0),
        };
    }

    private static int[] ExpandPerLayer(int[] values, int blockCount, int fallback)
    {
        var result = new int[blockCount];
        if (values == null || values.Length == 0)
        {
            Array.Fill(result, fallback);
            return result;
        }
        if (values.Length == 1)
        {
            Array.Fill(result, values[0]);
            return result;
        }
        for (var i = 0; i < blockCount; i++)
            result[i] = i < values.Length ? values[i] : values[^1];
        return result;
    }
}
