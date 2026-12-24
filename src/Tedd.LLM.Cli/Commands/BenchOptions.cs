// Purpose: options of `tedd-llm bench`, with the names of llama-bench.
// Responsibilities: read the command line, accept the options of llama-bench that agree with what Tedd.LLM does, and refuse all others.
// Design intent: a benchmark with other conditions than the user asked for is a wrong result, so an option is never ignored without an error.
using System.Globalization;
using Tedd.LLM.Cli.Runtime;

namespace Tedd.LLM.Cli.Commands;

internal sealed record BenchOptions
{
    public string Model { get; private set; }
    public int PromptTokens { get; private set; } = 512;
    public int GeneratedTokens { get; private set; } = 128;
    public int Repetitions { get; private set; } = 3;
    public int WarmupRuns { get; private set; } = 1;
    public int? ContextSize { get; private set; }
    public int? Threads { get; private set; }
    public int? GpuLayers { get; private set; }
    /// <summary>The number of prompt tokens in one pass.</summary>
    public int PassTokens { get; private set; } = int.MaxValue;
    /// <summary>The end of the pass that starts at the prompt token <paramref name="start"/>.</summary>
    public int GetPassEnd(int start) => start + Math.Min(PassTokens, PromptTokens - start);
    public bool? RepackWeights { get; private set; }
    public bool Json { get; private set; }
    public KvCacheArguments KvCache { get; } = new();

    private static readonly string[] On = ["1", "on", "enabled", "true", "auto"], Off = ["0", "off", "disabled", "false"];

    /// <summary>Options of llama-bench that change nothing here, with the values that agree with Tedd.LLM. Without a list, the option has no value and controls only messages.</summary>
    private static readonly Dictionary<string, string[]> WithoutEffect = Expand(
        (["-fa", "--flash-attn"], [.. On, .. Off]), // There is one implementation of the attention.
        (["-lm", "--load-mode"], ["auto", "mmap"]),
        (["-mmp", "--mmap"], On),
        (["-sm", "--split-mode"], ["none", "layer"]), // There is one GPU.
        (["-mg", "--main-gpu"], ["0"]),
        (["-embd", "--embeddings"], Off),
        (["-ncmoe", "--n-cpu-moe"], ["0"]),
        (["--delay"], ["0"]),
        (["-oe", "--output-err"], ["none"]),
        (["--progress"], null),
        (["-v", "--verbose"], null),
        (["--offline"], null));

    private static Dictionary<string, string[]> Expand(params (string[] Names, string[] Values)[] options) =>
        options.SelectMany(o => o.Names.Select(name => (name, o.Values))).ToDictionary(o => o.name, o => o.Values);

    /// <summary>Read the options. Returns null if the user asks for help.</summary>
    public static BenchOptions Parse(string[] args)
    {
        var options = new BenchOptions();
        var given = new HashSet<string>();
        bool noDevice = false, cpuOnly = false;
        for (var i = 0; i < args.Length; i++)
        {
            var option = args[i];
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"Missing value for '{option}'.");

            int Number(int minimum)
            {
                var text = Next();
                return int.TryParse(text, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var value) && value >= minimum
                    ? value
                    : throw new ArgumentException($"Invalid value '{text}' for '{option}'. It must be one whole number, not less than {minimum}. 'bench' measures one combination of values in each run.");
            }

            string OneOf(params string[] values)
            {
                var text = Next().Trim().ToLowerInvariant();
                return values.Contains(text) ? text : throw new ArgumentException($"The value '{text}' for '{option}' is not supported. Supported values: {string.Join(", ", values)}.");
            }

            // llama-bench adds a test for each further value of these options.
            void Once(string name)
            {
                if (!given.Add(name)) throw new ArgumentException($"Option '{name}' is given more than once. 'bench' measures one combination of values in each run.");
            }

            switch (option)
            {
                case "-h": case "--help": return null;
                case "-m": case "--model": Once("-m"); options.Model = Next(); break;
                case "-p": case "--n-prompt": Once("-p"); options.PromptTokens = Number(0); break;
                case "-n": case "--n-gen": Once("-n"); options.GeneratedTokens = Number(0); break;
                case "-t": case "--threads": Once("-t"); options.Threads = Number(1); break;
                case "-r": case "--repetitions": options.Repetitions = Number(1); break;
                case "-w": case "--warmup": options.WarmupRuns = Number(0); break;
                case "--no-warmup": options.WarmupRuns = 0; break;
                case "-c": case "--ctx-size": options.ContextSize = Number(0); break;
                case "-b": case "--batch-size": Once("-b"); options.PassTokens = Math.Min(options.PassTokens, Number(1)); break;
                case "-ub": case "--ubatch-size": Once("-ub"); options.PassTokens = Math.Min(options.PassTokens, Number(1)); break;
                case "-ngl": case "--n-gpu-layers": case "--gpu-layers":
                    Once("-ngl");
                    if (i + 1 < args.Length && args[i + 1].Trim().ToLowerInvariant() is "all" or "auto") { options.GpuLayers = -1; i++; }
                    else options.GpuLayers = Number(-1);
                    break;
                case "-dev": case "--device": Once("-dev"); noDevice = OneOf("auto", "none", "cpu") != "auto"; break;
                case "-nkvo": case "--no-kv-offload": case "-nopo": case "--no-op-offload": cpuOnly |= On.Contains(OneOf([.. On, .. Off])); break;
                case "--repack": options.RepackWeights = On.Contains(OneOf([.. On, .. Off])); break;
                case "-o": case "--output": options.Json = OneOf("md", "json") == "json"; break;
                default:
                    if (options.KvCache.TryConsume(option, Next))
                    {
                        if (option.Split('=')[0] is "-ctk" or "--cache-type-k") Once("-ctk");
                        if (option.Split('=')[0] is "-ctv" or "--cache-type-v") Once("-ctv");
                    }
                    else if (!WithoutEffect.TryGetValue(option, out var values))
                        throw new ArgumentException($"{(option.StartsWith('-') ? "Unknown option" : "Unexpected argument")} '{option}' for 'bench'. Run 'tedd-llm bench --help' to see the supported options.");
                    else if (values != null) OneOf(values);
                    break;
            }
        }
        if (noDevice) options.GpuLayers = 0;
        if (cpuOnly && options.GpuLayers != 0) throw new ArgumentException("The options -nkvo 1 and -nopo 1 are supported only without a GPU (-ngl 0 or --device none).");
        return options;
    }
}
