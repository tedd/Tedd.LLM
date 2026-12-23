// Purpose: sampling defaults of --compat for the commands that generate text (llama-cli mode, run, serve/server).
// Responsibilities: hold the default values of Ollama and llama.cpp, read the sampling values in a GGUF file, and apply the priority option > Modelfile > GGUF file > preset.
// Design intent: a GGUF file and a Modelfile contain values for one model, so the values are made for each model. "--compat none" has no preset, and each command then keeps its own defaults.
using System.Globalization;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Model;

namespace Tedd.LLM.Cli.Sampling;

/// <summary>Sampling values that the user gave as options or with /set, in the same order. A later value replaces an earlier one, but stop sequences add up.</summary>
public sealed class SamplingArguments
{
    private readonly List<Action<SamplingParams>> _assignments = [];

    public void Add<T>(T value, Action<SamplingParams, T> assign) => _assignments.Add(s => assign(s, value));

    public void ApplyTo(SamplingParams sampling)
    {
        foreach (var assign in _assignments) assign(sampling);
    }
}

/// <summary>Sampling defaults of another tool. They set values only: the order of the samplers and the random generator stay those of Tedd.LLM.</summary>
public sealed class SamplingPreset
{
    private readonly LlmCompatibility _compatibility;
    private readonly SamplingArguments _arguments;

    private SamplingPreset(LlmCompatibility compatibility, SamplingArguments arguments)
    {
        _compatibility = compatibility;
        _arguments = arguments;
    }

    /// <summary>Get the preset of --compat, or null for "none". <paramref name="arguments"/> can get more values later.</summary>
    public static SamplingPreset Create(LlmCompatibility compatibility, SamplingArguments arguments) =>
        compatibility == LlmCompatibility.None ? null : new SamplingPreset(compatibility, arguments);

    /// <summary>Make the sampling values for a model. Each source replaces the values of the one before it: preset, GGUF file, Modelfile, options. The fields of a request come after these. Stop sequences add up.</summary>
    public SamplingParams CreateFor(LoadedModel model)
    {
        var sampling = CreateFor(model.Weights.File.Metadata, model.Entry.Parameters);
        sampling.RepeatLastN = Math.Min(sampling.RepeatLastN, model.ContextLength); // The sampler allocates this window, and a GGUF file can contain any number.
        return sampling;
    }

    internal SamplingParams CreateFor(IReadOnlyDictionary<string, object> gguf, Dictionary<string, List<string>> modelfile)
    {
        var sampling = CreateDefaults();
        ApplyGguf(gguf, sampling);
        ParsedModelfile.ApplySampling(modelfile, sampling);
        _arguments.ApplyTo(sampling);
        return sampling;
    }

    // Ollama v0.40.21: DefaultOptions in api/types.go. llama.cpp b13554: common_params_sampling in common/common.h.
    private SamplingParams CreateDefaults()
    {
        var ollama = _compatibility == LlmCompatibility.Ollama;
        return new SamplingParams
        {
            Temperature = 0.8f,
            TopK = 40,
            TopP = ollama ? 0.9f : 0.95f,
            MinP = ollama ? 0f : 0.05f,
            TypicalP = 1f,
            RepeatPenalty = 1f,
            RepeatLastN = 64,
            PresencePenalty = 0f,
            FrequencyPenalty = 0f,
            Mirostat = 0,
            MirostatTau = 5f,
            MirostatEta = 0.1f
        };
    }

    // Both tools use these values as defaults. Tedd.LLM has no XTC sampler and a fixed sampler order, so it ignores xtc_probability, xtc_threshold and sequence.
    private void ApplyGguf(IReadOnlyDictionary<string, object> gguf, SamplingParams s)
    {
        if (TryGet("top_k", out var value)) s.TopK = ToInt(value);
        if (TryGet("top_p", out value)) s.TopP = (float)value;
        if (TryGet("min_p", out value)) s.MinP = (float)value;
        if (TryGet("temp", out value)) s.Temperature = (float)value;
        if (TryGet("penalty_last_n", out value)) s.RepeatLastN = ToInt(value);
        if (TryGet("penalty_repeat", out value)) s.RepeatPenalty = (float)value;
        if (TryGet("mirostat", out value)) s.Mirostat = ToInt(value);
        if (TryGet("mirostat_tau", out value)) s.MirostatTau = (float)value;
        if (TryGet("mirostat_eta", out value)) s.MirostatEta = (float)value;

        if (_compatibility != LlmCompatibility.Ollama) return;
        if (TryGet("typ_p", out value)) s.TypicalP = (float)value;
        if (TryGet("penalty_present", out value)) s.PresencePenalty = (float)value;
        if (TryGet("penalty_freq", out value)) s.FrequencyPenalty = (float)value;

        // Some files store a whole number as an integer, or an integer as a float.
        bool TryGet(string name, out double number)
        {
            number = gguf.TryGetValue("general.sampling." + name, out var raw) && raw is byte or sbyte or ushort or short or uint or int or ulong or long or float or double
                ? Convert.ToDouble(raw, CultureInfo.InvariantCulture)
                : double.NaN;
            return double.IsFinite(number);
        }

        static int ToInt(double number) => (int)Math.Clamp(number, int.MinValue, int.MaxValue);
    }
}
