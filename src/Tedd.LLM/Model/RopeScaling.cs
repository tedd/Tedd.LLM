// Purpose: the changes that a model file makes to the rotation frequencies of its positions (RoPE).
// Responsibilities: read rope_freqs.weight (Llama 3.1 and 3.2, Gemma 4) and the rope.scaling.* keys (linear, YaRN), and combine them.
// Design intent: each kind is one divisor for each frequency and one constant for the attention scores. The CPU and the GPU get the same numbers, so neither needs its own code for a kind.
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Model;

/// <summary>Rotation changes of a model. The formulas are those of llama.cpp b13554 (llama-model.cpp, llama-context.cpp, and ggml_rope).</summary>
/// <param name="FrequencyDivisors">One divisor for each pair of values, or null when all are 1.</param>
/// <param name="ScoreScale">Factor of the attention scores. YaRN multiplies the rotated queries and keys by a magnitude, thus their product by its square.</param>
internal readonly record struct RopeScaling(float[] FrequencyDivisors, float ScoreScale)
{
    public static unsafe RopeScaling Read(GgufFile gguf, LlmArchitectureKind arch, string archName, int dimensions, float freqBase, int contextLength)
    {
        string Key(string name) => $"{archName}.rope.{name}";
        var type = (gguf.GetString(Key("scaling.type")) ?? "linear").Trim().ToLowerInvariant();
        // Long RoPE selects one of two tables by the context length.
        if (type is not ("none" or "linear" or "yarn") && (type != "longrope" || gguf.TryGetTensor("rope_factors_long.weight", out _) || gguf.TryGetTensor("rope_factors_short.weight", out _)))
            throw new NotSupportedException($"Unsupported {Key("scaling.type")} '{type}'.");

        var factor = type == "none" ? 1f : gguf.GetFloat(Key("scaling.factor"), gguf.GetFloat(Key("scale_linear"), 1f));
        if (factor == 0f) factor = 1f;
        if (!(factor > 0f && float.IsFinite(factor))) throw new InvalidDataException($"Invalid {Key("scaling.factor")} = {factor}.");

        var extension = gguf.GetFloat(Key("scaling.yarn_ext_factor"), -1f);
        if (extension < 0f) extension = type == "yarn" ? 1f : 0f;
        var magnitude = gguf.GetFloat(Key("scaling.attn_factor"), 1f);
        float low = 0f, high = 0f;
        if (extension != 0f)
        {
            if (factor > 1f) magnitude *= 1f + 0.1f * MathF.Log(factor);
            var original = gguf.GetInt(Key("scaling.original_context_length"), contextLength);
            if (original <= 0) original = contextLength;
            // The pair that makes this number of turns in the original context.
            float Pair(float turns) => dimensions * MathF.Log(original / (turns * 2f * MathF.PI)) / (2f * MathF.Log(freqBase));
            low = MathF.Max(0f, MathF.Floor(Pair(gguf.GetFloat(Key("scaling.yarn_beta_fast"), 32f))));
            high = MathF.Min(dimensions - 1, MathF.Ceiling(Pair(gguf.GetFloat(Key("scaling.yarn_beta_slow"), 1f))));
        }
        else
        {
            magnitude *= gguf.GetFloat(Key("scaling.yarn_attn_factor"), 1f);
        }

        var table = ReadTable(gguf, arch, dimensions / 2);
        if (table == null && factor == 1f) return new(null, magnitude * magnitude);

        var divisors = new float[dimensions / 2];
        for (var i = 0; i < divisors.Length; i++)
        {
            var scale = 1f / factor;
            if (extension != 0f)
            {
                // YaRN keeps the high frequencies, scales the low ones, and mixes both between them.
                var keep = (1f - Math.Clamp((i - low) / MathF.Max(0.001f, high - low), 0f, 1f)) * extension;
                scale = scale * (1f - keep) + keep;
            }
            divisors[i] = scale == 1f ? table?[i] ?? 1f : (table?[i] ?? 1f) / scale;
        }
        return new(divisors, magnitude * magnitude);
    }

    // Only these architectures use the tensor in llama.cpp.
    private static unsafe float[] ReadTable(GgufFile gguf, LlmArchitectureKind arch, int pairs)
    {
        if (arch is not (LlmArchitectureKind.Llama or LlmArchitectureKind.Gemma4 or LlmArchitectureKind.Gemma4Assistant)) return null;
        if (!gguf.TryGetTensor("rope_freqs.weight", out var tensor)) return null;
        if (tensor.Type != GgmlType.F32 || tensor.ElementCount != pairs) throw new InvalidDataException($"rope_freqs.weight must have {pairs} F32 values.");
        var table = new ReadOnlySpan<float>(tensor.DataPointer, pairs).ToArray();
        if (Array.Exists(table, f => !(f > 0f && float.IsFinite(f)))) throw new InvalidDataException("rope_freqs.weight has an invalid value.");
        return table;
    }
}
