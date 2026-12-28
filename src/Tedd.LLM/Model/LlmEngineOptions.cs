// Purpose: engine construction options, including the KV cache element type and compatibility presets for other runtimes.
// Responsibilities: resolve the effective KV cache type from an explicit choice or a compatibility preset.
// Design intent: K/V are FP16 by default, as in llama.cpp and Ollama: half the memory, and faster decode with a long context. Callers that need K/V without rounding can select FP32.
namespace Tedd.LLM.Model;

/// <summary>Element type of the CPU key/value cache.</summary>
public enum KvCacheType
{
    /// <summary>32-bit float. No rounding of K/V. The Vulkan backend always uses this type.</summary>
    F32 = 0,

    /// <summary>IEEE half precision, rounded to nearest even. Half the memory of <see cref="F32"/>. This is the default, as in llama.cpp and Ollama.</summary>
    F16 = 1
}

/// <summary>Preset that selects the default KV cache type of another runtime. At this time, all presets select <see cref="KvCacheType.F16"/>. It changes no other setting. The --compat option of tedd-llm also selects sampling defaults.</summary>
public enum LlmCompatibility
{
    /// <summary>Tedd.LLM defaults (<see cref="KvCacheType.F16"/>).</summary>
    None = 0,

    /// <summary>llama.cpp defaults (<see cref="KvCacheType.F16"/>).</summary>
    LlamaCpp = 1,

    /// <summary>Ollama defaults (<see cref="KvCacheType.F16"/>).</summary>
    Ollama = 2
}

/// <summary>Options for <see cref="LlmEngine"/>.</summary>
public sealed class LlmEngineOptions
{
    /// <summary>KV cache element type for CPU inference without an explicit type or a compatibility preset.</summary>
    internal const KvCacheType DefaultKvCacheType = Model.KvCacheType.F16;

    /// <summary>Maximum number of tokens in one sequence.</summary>
    public int MaxContextTokens { get; init; } = 4096;

    /// <summary>CPU threads for single-token decode.</summary>
    public int DecodeThreads { get; init; } = Kernels.CpuTopology.Current.RecommendedDecodeThreads;

    /// <summary>CPU threads for prompt prefill and multi-sequence decode.</summary>
    public int BatchThreads { get; init; } = Kernels.CpuTopology.Current.PhysicalCoreCount;

    /// <summary>Optional GPU backend. The Vulkan backend always keeps K/V in FP32.</summary>
    public ILlmGpuBackend GpuBackend { get; init; }

    /// <summary>
    /// Copy the CPU projection matrices into the layout of the decode kernels. This makes decode faster and needs private memory of about the size of the model file.
    /// </summary>
    public bool RepackWeights { get; init; } = true;

    /// <summary>
    /// Optional draft model, which must be loaded for the weights of the engine. <see cref="SpeculativeDecoder"/> uses it. The caller keeps ownership, and must not use it
    /// with a second engine at the same time. The GPU backend does not use it.
    /// </summary>
    public DraftModel DraftModel { get; init; }

    /// <summary>
    /// Let <see cref="SpeculativeDecoder"/> use the block for multi-token prediction, which some Qwen3.5 models have. Without such a block, this has no effect. It adds a small
    /// part to the time of a prompt. The GPU backend does not use the block.
    /// </summary>
    public bool MultiTokenPrediction { get; init; }

    /// <summary>
    /// The n-gram lookup of <see cref="SpeculativeDecoder"/> learns from the texts that the engine generated for all sequences, and not only from the sequence itself. This changes
    /// the time of a text and the number of its drafts, but never the text. Set it to false if the sequences belong to users who must not learn from each other: the user of a
    /// sequence can find parts of the other texts by the time or by the number of drafts.
    /// </summary>
    public bool ShareLookup { get; init; } = true;

    /// <summary>Compatibility preset. It supplies defaults only; an explicit option such as <see cref="KvCacheType"/> has priority.</summary>
    public LlmCompatibility Compatibility { get; init; }

    /// <summary>KV cache element type for CPU inference, or null to use the default of <see cref="Compatibility"/>.</summary>
    public KvCacheType? KvCacheType { get; init; }

    /// <summary>KV cache element type after <see cref="Compatibility"/> is applied.</summary>
    public KvCacheType EffectiveKvCacheType
    {
        get
        {
            var type = KvCacheType ?? GetDefaultKvCacheType(Compatibility);
            return type is Model.KvCacheType.F32 or Model.KvCacheType.F16
                ? type
                : throw new ArgumentOutOfRangeException(nameof(KvCacheType), type, "Unsupported KV cache type.");
        }
    }

    /// <summary>Default KV cache element type of <paramref name="compatibility"/>.</summary>
    public static KvCacheType GetDefaultKvCacheType(LlmCompatibility compatibility) => compatibility switch
    {
        LlmCompatibility.None => DefaultKvCacheType,
        LlmCompatibility.LlamaCpp or LlmCompatibility.Ollama => Model.KvCacheType.F16,
        _ => throw new ArgumentOutOfRangeException(nameof(compatibility))
    };
}
