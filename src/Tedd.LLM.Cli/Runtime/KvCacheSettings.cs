// Purpose: KV cache type selection shared by every command that loads a model (llama-cli mode, run, serve/server, bench).
// Responsibilities: parse --compat (SamplingPreset uses it too), -ctk and -ctv, apply the priority option > OLLAMA_KV_CACHE_TYPE > preset > default (F16), and report when the active backend does not use the requested type.
// Design intent: resolution does no I/O and receives the environment value as a parameter. The preset-to-type mapping stays in LlmEngineOptions.
using Tedd.LLM.Model;

namespace Tedd.LLM.Cli.Runtime;

/// <summary>KV cache options from one command line, before the environment and the preset are applied.</summary>
public sealed class KvCacheArguments
{
    public LlmCompatibility Compatibility { get; private set; }
    public KvCacheType? TypeK { get; private set; }
    public KvCacheType? TypeV { get; private set; }

    /// <summary>Type from -ctk/-ctv, or null when neither is given. Throws when the two differ.</summary>
    public KvCacheType? GetExplicitType()
    {
        if (TypeK.HasValue && TypeV.HasValue && TypeK != TypeV)
            throw new ArgumentException(
                $"--cache-type-k ({KvCacheSettings.Format(TypeK.Value)}) and --cache-type-v ({KvCacheSettings.Format(TypeV.Value)}) differ. " +
                "K and V share one storage type: use the same value for both, or give only one of the options.");
        return TypeK ?? TypeV;
    }

    /// <summary>Handle <paramref name="option"/> ("--name" or "--name=value") if it is a KV cache option. Returns false for all other options.</summary>
    public bool TryConsume(string option, Func<string> next)
    {
        var eq = option.IndexOf('=');
        var name = eq > 0 ? option[..eq] : option;
        string Value() => eq > 0 ? option[(eq + 1)..] : next();

        switch (name)
        {
            case "--compat": case "-compat": Compatibility = ParseCompatibility(Value()); return true;
            case "-ctk": case "--cache-type-k": TypeK = ParseType(name, Value()); return true;
            case "-ctv": case "--cache-type-v": TypeV = ParseType(name, Value()); return true;
            default: return false;
        }
    }

    private static LlmCompatibility ParseCompatibility(string value) => value.Trim().ToLowerInvariant() switch
    {
        "none" => LlmCompatibility.None,
        "ollama" => LlmCompatibility.Ollama,
        "llama.cpp" or "llamacpp" or "llama-cpp" => LlmCompatibility.LlamaCpp,
        _ => throw new ArgumentException($"Invalid value '{value}' for --compat. Valid values: none, ollama, llama.cpp (also llamacpp, llama-cpp).")
    };

    private static KvCacheType ParseType(string option, string value) => KvCacheSettings.TryParseType(value, out var type)
        ? type
        : throw new ArgumentException($"KV cache type '{value}' for {option} is not supported. Supported types: f32, f16.");
}

/// <summary>Resolved KV cache selection of one command. All models that the command loads share it.</summary>
public sealed class KvCacheSettings
{
    public const string EnvironmentVariable = "OLLAMA_KV_CACHE_TYPE";

    private readonly bool _quiet;
    private int _vulkanNoteTaken;

    public LlmCompatibility Compatibility { get; }

    /// <summary>Type from an option or the environment, or null to use the default of <see cref="Compatibility"/>.</summary>
    public KvCacheType? Type { get; }

    /// <summary>Message about an unsupported environment value, or null.</summary>
    public string Warning { get; }

    private KvCacheSettings(LlmCompatibility compatibility, KvCacheType? type, string warning, bool quiet)
    {
        Compatibility = compatibility;
        Type = type;
        Warning = warning;
        _quiet = quiet;
    }

    /// <summary>Resolve with the environment of this process and, unless <paramref name="quiet"/> is set, print the warning to stderr. Call once per command.</summary>
    public static KvCacheSettings ResolveFromEnvironment(KvCacheArguments args, bool quiet = false)
    {
        var settings = Resolve(args, Environment.GetEnvironmentVariable(EnvironmentVariable), quiet);
        if (!quiet && settings.Warning != null)
            Console.Error.WriteLine(settings.Warning);
        return settings;
    }

    /// <summary>Apply the priority -ctk/-ctv, then <paramref name="environmentValue"/>, then the --compat preset. An unsupported environment value selects F16.</summary>
    public static KvCacheSettings Resolve(KvCacheArguments args, string environmentValue, bool quiet = false)
    {
        var type = args.GetExplicitType();
        var envName = environmentValue?.Trim().Trim('"', '\''); // Ollama also removes quotes
        string warning = null;
        if (type == null && !string.IsNullOrEmpty(envName))
        {
            if (TryParseType(envName, out var envType))
            {
                type = envType;
            }
            else
            {
                type = KvCacheType.F16;
                warning = $"Warning: {EnvironmentVariable}='{envName}' is not supported (supported: f32, f16). Using f16 for CPU inference.";
            }
        }
        return new KvCacheSettings(args.Compatibility, type, warning, quiet);
    }

    /// <summary>Note for a user who requested F16 with an option, the environment or a preset while the Vulkan backend is active. The default is not a request. Returned once per instance; null when there is nothing to report.</summary>
    public string TakeVulkanNote(bool vulkanActive)
    {
        if (_quiet || !vulkanActive || (Type == null && Compatibility == LlmCompatibility.None) ||
            (Type ?? LlmEngineOptions.GetDefaultKvCacheType(Compatibility)) != KvCacheType.F16)
            return null;
        return Interlocked.Exchange(ref _vulkanNoteTaken, 1) == 0
            ? "Note: the Vulkan backend keeps K/V in f32. The requested KV cache type f16 applies only to CPU inference."
            : null;
    }

    public static bool TryParseType(string value, out KvCacheType type)
    {
        switch (value.Trim().ToLowerInvariant())
        {
            case "f32": type = KvCacheType.F32; return true;
            case "f16": type = KvCacheType.F16; return true;
            default: type = default; return false;
        }
    }

    /// <summary>Name in llama.cpp notation, for example "f16".</summary>
    public static string Format(KvCacheType type) => type.ToString().ToLowerInvariant();
}
