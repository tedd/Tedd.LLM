// Purpose: unified sampling configuration matching Ollama RequestOptions and llama.cpp common_params_sampling.
// Responsibilities: hold temperature, top-k, top-p, min-p, typical-p, repetition/frequency/presence penalties, mirostat, seed, grammar/JSON schema, and stop sequences.
using Tedd.LLM.Grammar;

namespace Tedd.LLM.Cli.Sampling;

public sealed class SamplingParams
{
    public float Temperature { get; set; } = 0.8f;
    public int TopK { get; set; } = 40;
    public float TopP { get; set; } = 0.95f;
    public float MinP { get; set; } = 0.05f;
    public float TypicalP { get; set; } = 1.0f;
    public float RepeatPenalty { get; set; } = 1.1f;
    public int RepeatLastN { get; set; } = 64;
    public float PresencePenalty { get; set; } = 0.0f;
    public float FrequencyPenalty { get; set; } = 0.0f;
    public int Mirostat { get; set; } = 0; // 0 = disabled, 1 = v1, 2 = v2
    public float MirostatTau { get; set; } = 5.0f;
    public float MirostatEta { get; set; } = 0.1f;
    public long Seed { get; set; } = -1; // -1 = random
    public int MaxTokens { get; set; } = -1; // -1 = unlimited (until EOG/ctx), -2 = fill context
    public string GrammarText { get; set; }
    public string JsonSchemaText { get; set; }
    public bool JsonFormat { get; set; }
    public List<string> StopSequences { get; set; } = [];

    public SamplingParams Clone() => new()
    {
        Temperature = Temperature,
        TopK = TopK,
        TopP = TopP,
        MinP = MinP,
        TypicalP = TypicalP,
        RepeatPenalty = RepeatPenalty,
        RepeatLastN = RepeatLastN,
        PresencePenalty = PresencePenalty,
        FrequencyPenalty = FrequencyPenalty,
        Mirostat = Mirostat,
        MirostatTau = MirostatTau,
        MirostatEta = MirostatEta,
        Seed = Seed,
        MaxTokens = MaxTokens,
        GrammarText = GrammarText,
        JsonSchemaText = JsonSchemaText,
        JsonFormat = JsonFormat,
        StopSequences = [.. StopSequences],
    };

    /// <summary>Resolve any configured GBNF grammar, JSON Schema, or "json" format into a compiled GbnfGrammar.</summary>
    public GbnfGrammar CompileGrammar()
    {
        if (!string.IsNullOrWhiteSpace(GrammarText))
            return GbnfGrammar.Parse(GrammarText);

        if (!string.IsNullOrWhiteSpace(JsonSchemaText))
        {
            var gbnf = JsonSchemaToGbnf.Convert(JsonSchemaText);
            try { return GbnfGrammar.Parse(gbnf); }
            catch (FormatException ex) { throw new FormatException($"The JSON schema cannot be used: {ex.Message}", ex); }
        }

        if (JsonFormat)
            return GbnfGrammar.Parse(JsonSchemaToGbnf.GenericJsonGrammar);

        return null;
    }
}
