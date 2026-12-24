// Purpose: sampling values for the commands that generate text (llama-cli mode, run, serve/server).
// Responsibilities: hold the defaults of Tedd.LLM and, for --compat, of Ollama and llama.cpp, read the sampling values in a GGUF file, and apply the priority option > Modelfile > GGUF file > default.
// Design intent: a GGUF file and a Modelfile contain values for one model, so the values are made for each model. --compat selects only the defaults, and which values llama.cpp reads from the GGUF file.
using System.Globalization;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Model;

namespace Tedd.LLM.Cli.Sampling;

/// <summary>Sampling values that the user gave as options or with /set, in the same order. A later value replaces an earlier one, but stop sequences add up.</summary>
public sealed class SamplingArguments
{
    private readonly List<Action<SamplingParams>> _assignments = [];

    /// <summary>The values that have a name in a Modelfile, thus /save can store them.</summary>
    public Dictionary<string, List<string>> Parameters { get; } = new(StringComparer.OrdinalIgnoreCase);

    public void Add<T>(T value, Action<SamplingParams, T> assign) => _assignments.Add(s => assign(s, value));

    /// <summary>Set a parameter with its name in a Modelfile. It replaces the earlier values of this name, also stop sequences.</summary>
    public void Set(string name, params string[] values)
    {
        if (ParsedModelfile.CheckParameter(name, values) is { } error) throw new ArgumentException(error);
        Parameters[name.ToLowerInvariant()] = [.. values];
    }

    public void ApplyTo(SamplingParams sampling)
    {
        foreach (var assign in _assignments) assign(sampling);
        ParsedModelfile.ApplySampling(Parameters, sampling);
    }
}

/// <summary>Sampling defaults of Tedd.LLM or, with --compat, of another tool. They set values only: the order of the samplers and the random generator stay those of Tedd.LLM.</summary>
/// <param name="compatibility">The tool that supplies the defaults.</param>
/// <param name="arguments">The options of the command. It can get more values later.</param>
public sealed class SamplingPreset(LlmCompatibility compatibility, SamplingArguments arguments)
{
    /// <summary>Make the sampling values for a model. Each source replaces the values of the one before it: defaults, GGUF file, Modelfile, options. The fields of a request come after these. Stop sequences add up.</summary>
    public SamplingParams CreateFor(LoadedModel model) => CreateFor(model.Weights.File.Metadata, model.Entry.Parameters);

    /// <summary>The token limit of the options (-n), or a negative number if they have none.</summary>
    public int OptionLimit
    {
        get
        {
            var sampling = new SamplingParams();
            arguments.ApplyTo(sampling);
            return sampling.MaxTokens;
        }
    }

    internal SamplingParams CreateFor(IReadOnlyDictionary<string, object> gguf, Dictionary<string, List<string>> modelfile)
    {
        var sampling = CreateDefaults();
        ApplyGguf(gguf, sampling);
        ParsedModelfile.ApplySampling(modelfile, sampling);
        arguments.ApplyTo(sampling);
        return sampling;
    }

    // Ollama v0.40.21: DefaultOptions in api/types.go. llama.cpp b13554: common_params_sampling in common/common.h.
    private SamplingParams CreateDefaults()
    {
        if (compatibility == LlmCompatibility.None) return new SamplingParams();
        var ollama = compatibility == LlmCompatibility.Ollama;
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

    // The values that the author of the model recommends. Both tools use them as defaults, but llama.cpp does not read the last three. Tedd.LLM has no XTC sampler and a fixed sampler order, so it
    // ignores xtc_probability, xtc_threshold and sequence.
    private void ApplyGguf(IReadOnlyDictionary<string, object> gguf, SamplingParams s)
    {
        if (TryGet("top_k", out var value)) s.TopK = ToInt(value);
        if (TryGet("top_p", out value)) s.TopP = (float)value;
        if (TryGet("min_p", out value)) s.MinP = (float)value;
        if (TryGet("temp", out value)) s.Temperature = (float)value;
        if (TryGet("penalty_last_n", out value)) s.RepeatLastN = ToInt(compatibility == LlmCompatibility.LlamaCpp ? Math.Max(value, 0) : value); // Only there, a negative number is no window.
        if (TryGet("penalty_repeat", out value) && value > 0) s.RepeatPenalty = (float)value;
        if (TryGet("mirostat", out value)) s.Mirostat = ToInt(value);
        if (TryGet("mirostat_tau", out value)) s.MirostatTau = (float)value;
        if (TryGet("mirostat_eta", out value)) s.MirostatEta = (float)value;

        if (compatibility == LlmCompatibility.LlamaCpp) return;
        if (TryGet("typ_p", out value)) s.TypicalP = (float)value;
        if (TryGet("penalty_present", out value)) s.PresencePenalty = (float)value;
        if (TryGet("penalty_freq", out value)) s.FrequencyPenalty = (float)value;

        // Some files store a whole number as an integer, or an integer as a float.
        bool TryGet(string name, out double number)
        {
            number = gguf.TryGetValue("general.sampling." + name, out var raw) && raw is byte or sbyte or ushort or short or uint or int or ulong or long or float or double
                ? Convert.ToDouble(raw, CultureInfo.InvariantCulture)
                : double.NaN;
            return float.IsFinite((float)number);
        }

        static int ToInt(double number) => (int)Math.Clamp(number, int.MinValue, int.MaxValue);
    }
}
