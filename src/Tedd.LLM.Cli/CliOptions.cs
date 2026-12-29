// Purpose: unified CLI argument parsers for llama.cpp (llama-cli / llama-server / llama-bench) and Ollama host configuration.
// Responsibilities: parse every standard llama.cpp and Ollama flag cleanly so scripts and tools work as drop-in replacements.
using System.Globalization;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Sampling;

namespace Tedd.LLM.Cli;

public sealed class LlamaCliOptions
{
    public string Model { get; set; }
    public string HfRepo { get; set; }
    public string Prompt { get; set; }
    public string PromptFile { get; set; }
    public string SystemPrompt { get; set; }
    public string SystemPromptFile { get; set; }
    public string ChatTemplate { get; set; }
    public int? ContextSize { get; set; }
    public int? Threads { get; set; }
    public int? ThreadsBatch { get; set; }
    public int? GpuLayers { get; set; }
    public int BatchSize { get; set; } = 512;
    public bool? Repack { get; set; }
    public bool Lookup { get; set; } = true;

    /// <summary>Whether lookup in the server learns from the replies to all clients. Null: only if other computers cannot connect.</summary>
    public bool? ShareLookup { get; set; }
    public string DraftModel { get; set; }
    public bool UseDraftModel { get; set; } = true;
    public bool SelectLogits { get; set; } = true;
    /// <summary>Simultaneous generations of the server. Null or less than 1: automatic (see <see cref="Runtime.LoadedModel.ResolveParallel"/>).</summary>
    public int? Parallel { get; set; }
    /// <summary>Maximum host-RAM prompt cache size in MiB for evicted conversations (0 = disabled, negative = unlimited, null = automatic / <c>LLAMA_ARG_CACHE_RAM</c>).</summary>
    public long? CacheRamMib { get; set; }
    /// <summary>Directory enabling <c>POST /slots/{id}?action=save|restore</c> persistent slot checkpoints.</summary>
    public string SlotSavePath { get; set; }
    public bool Interactive { get; set; }
    public bool? Conversation { get; set; }
    public bool SingleTurn { get; set; }
    public bool Raw { get; set; }
    public bool? AddBos { get; set; }
    public bool PrintSpecial { get; set; }
    public bool NoDisplayPrompt { get; set; }
    public bool Escape { get; set; } = true;
    public bool Verbose { get; set; }
    public bool Quiet { get; set; }
    public bool NoPerf { get; set; }
    public bool? Think { get; set; }
    public bool HideThinking { get; set; }
    public bool ShowHelp { get; set; }
    public bool ShowVersion { get; set; }
    public string Host { get; set; }
    public int? Port { get; set; }
    public string ApiKey { get; set; }
    /// <summary>The sampling options of the command line. The defaults depend on the model, thus <see cref="SamplingPreset"/> adds them after the load.</summary>
    public SamplingArguments SamplingArguments { get; } = new();
    public KvCacheArguments KvCache { get; } = new();

    public static LlamaCliOptions Parse(string[] args, int startIndex = 0)
    {
        var opt = new LlamaCliOptions();
        for (var i = startIndex; i < args.Length; i++)
        {
            var raw = args[i];
            string arg = raw;
            string inlineVal = null;

            // Support --flag=value syntax as well as --flag value.
            var eqIdx = raw.IndexOf('=');
            if (eqIdx > 0 && raw.StartsWith('-'))
            {
                arg = raw[..eqIdx];
                inlineVal = raw[(eqIdx + 1)..];
            }

            string Next()
            {
                if (inlineVal != null) return inlineVal;
                if (i + 1 >= args.Length)
                    throw new ArgumentException($"Missing value for option '{arg}'.");
                return args[++i];
            }

            // llama.cpp options of the form [on|off|auto]. Older versions had no value.
            void SkipSwitchValue()
            {
                if (inlineVal == null && i + 1 < args.Length &&
                    args[i + 1] is "on" or "enabled" or "true" or "1" or "off" or "disabled" or "false" or "0" or "auto" or "-1")
                    i++;
            }

            switch (arg)
            {
                case "-h": case "--help": opt.ShowHelp = true; break;
                case "-v": case "--version": opt.ShowVersion = true; break;

                // Model / source
                case "-m": case "--model": opt.Model = Next(); break;
                case "-hf": case "--hf-repo": case "-hfr": opt.HfRepo = Next(); break;
                case "-hff": case "--hf-file": _ = Next(); break; // accepted for compatibility

                // Hardware / threading / context
                case "-c": case "--ctx-size": opt.ContextSize = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "-t": case "--threads": opt.Threads = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "-tb": case "--threads-batch": opt.ThreadsBatch = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "-b": case "--batch-size": opt.BatchSize = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "-ub": case "--ubatch-size": _ = Next(); break;
                case "--repack": opt.Repack = true; break;
                case "-nr": case "--no-repack": opt.Repack = false; break;
                case "--lookup": opt.Lookup = true; break;
                case "--no-lookup": opt.Lookup = false; break;
                case "--share-lookup": opt.ShareLookup = true; break;
                case "--no-share-lookup": opt.ShareLookup = false; break;
                case "-md": case "--model-draft": case "--spec-draft-model": opt.DraftModel = Next(); break;
                case "--no-draft": opt.UseDraftModel = false; break;
                // Accepted for compatibility: the file has the type of the draft model, and the number of drafts depends on their measured cost.
                case "--spec-type": case "--spec-draft-n-max": case "--draft": case "--draft-n": case "--draft-max": _ = Next(); break;
                case "--logit-selection": opt.SelectLogits = true; break;
                case "--no-logit-selection": opt.SelectLogits = false; break;
                case "-ngl": case "--gpu-layers": case "--n-gpu-layers":
                {
                    var v = Next().Trim().ToLowerInvariant();
                    opt.GpuLayers = v is "all" or "auto" or "max" ? -1 : int.Parse(v, CultureInfo.InvariantCulture);
                    break;
                }
                case "--device": case "-dev":
                {
                    var v = Next().Trim().ToLowerInvariant();
                    if (v is "none" or "cpu") opt.GpuLayers = 0;
                    break;
                }
                case "--no-mmap": case "--mlock": break;
                case "--flash-attn": case "-fa": SkipSwitchValue(); break; // no effect: there is one attention kernel

                // Prompt / chat / interactive
                case "-p": case "--prompt": opt.Prompt = Next(); break;
                case "-f": case "--file": opt.PromptFile = Next(); break;
                case "-sys": case "--system-prompt": case "-sp": opt.SystemPrompt = Next(); break;
                case "-sysf": case "--system-prompt-file": opt.SystemPromptFile = Next(); break;
                case "--chat-template": opt.ChatTemplate = Next(); break;
                case "--jinja": break;
                case "-i": case "--interactive": case "-if": case "--interactive-first": opt.Interactive = true; break;
                case "-cnv": case "--conversation": opt.Conversation = true; break;
                case "-no-cnv": case "--no-conversation": opt.Conversation = false; break;
                case "-st": case "--single-turn": opt.SingleTurn = true; break;
                case "--raw": opt.Raw = true; opt.Conversation = false; break;
                case "--no-bos": opt.AddBos = false; break;
                case "--bos": opt.AddBos = true; break;
                case "--special": opt.PrintSpecial = true; break;
                case "--no-display-prompt": opt.NoDisplayPrompt = true; break;
                case "-e": case "--escape": opt.Escape = true; break;
                case "--no-escape": opt.Escape = false; break;
                case "--color": case "-co": SkipSwitchValue(); break;
                case "--simple-io": case "--no-color": case "--multiline-input": break;
                case "--verbose": opt.Verbose = true; break;
                case "--log-disable": case "--quiet": case "-q": opt.Quiet = true; break;
                case "--no-perf": opt.NoPerf = true; break;
                case "-lv": case "--verbosity":
                {
                    var lv = int.Parse(Next(), CultureInfo.InvariantCulture);
                    if (lv <= 0) opt.Quiet = true;
                    else if (lv >= 3) opt.Verbose = true;
                    break;
                }
                case "--think": opt.Think = true; break;
                case "--no-think": opt.Think = false; break;
                case "--hidethinking": case "--hide-thinking": opt.HideThinking = true; break;
                case "--reasoning-budget":
                {
                    var b = int.Parse(Next(), CultureInfo.InvariantCulture);
                    if (b == 0) opt.Think = false;
                    break;
                }
                case "--reasoning-format": _ = Next(); break;

                // Generation & sampling
                case "-n": case "--predict": case "--n-predict": case "--num-predict":
                    opt.SamplingArguments.Add(int.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.MaxTokens = v); break;
                case "-s": case "--seed":
                    opt.SamplingArguments.Add(long.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.Seed = v); break;
                case "--temp": case "--temperature":
                    opt.SamplingArguments.Add(float.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.Temperature = v); break;
                case "--top-k":
                    opt.SamplingArguments.Add(int.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.TopK = v); break;
                case "--top-p":
                    opt.SamplingArguments.Add(float.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.TopP = v); break;
                case "--min-p":
                    opt.SamplingArguments.Add(float.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.MinP = v); break;
                case "--typical": case "--typical-p":
                    opt.SamplingArguments.Add(float.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.TypicalP = v); break;
                case "--repeat-penalty":
                    opt.SamplingArguments.Add(float.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.RepeatPenalty = v); break;
                case "--repeat-last-n":
                    opt.SamplingArguments.Add(int.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.RepeatLastN = v); break;
                case "--presence-penalty":
                    opt.SamplingArguments.Add(float.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.PresencePenalty = v); break;
                case "--frequency-penalty":
                    opt.SamplingArguments.Add(float.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.FrequencyPenalty = v); break;
                case "--mirostat":
                    opt.SamplingArguments.Add(int.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.Mirostat = v); break;
                case "--mirostat-ent": case "--mirostat-tau":
                    opt.SamplingArguments.Add(float.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.MirostatTau = v); break;
                case "--mirostat-lr": case "--mirostat-eta":
                    opt.SamplingArguments.Add(float.Parse(Next(), CultureInfo.InvariantCulture), (s, v) => s.MirostatEta = v); break;
                case "-r": case "--reverse-prompt": case "--stop":
                    opt.SamplingArguments.Add(UnescapeIfNeeded(Next(), opt.Escape), (s, v) => s.StopSequences.Add(v)); break;
                case "--grammar":
                    opt.SamplingArguments.Add(Next(), (s, v) => s.GrammarText = v); break;
                case "--grammar-file":
                    opt.SamplingArguments.Add(File.ReadAllText(Next()), (s, v) => s.GrammarText = v); break;
                case "-j": case "--json-schema":
                    opt.SamplingArguments.Add(Next(), (s, v) => s.JsonSchemaText = v); break;
                case "-jf": case "--json-schema-file":
                    opt.SamplingArguments.Add(File.ReadAllText(Next()), (s, v) => s.JsonSchemaText = v); break;
                case "--format":
                {
                    var f = Next();
                    if (string.Equals(f, "json", StringComparison.OrdinalIgnoreCase))
                        opt.SamplingArguments.Add(true, (s, v) => s.JsonFormat = v);
                    else if (f.TrimStart().StartsWith('{'))
                        opt.SamplingArguments.Add(f, (s, v) => s.JsonSchemaText = v);
                    break;
                }

                // Server options (llama-server / serve)
                case "--host": opt.Host = Next(); break;
                case "--port": opt.Port = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--api-key": opt.ApiKey = Next(); break;
                case "-a": case "--alias": _ = Next(); break;
                case "-np": case "--parallel":
                    opt.Parallel = int.Parse(Next(), CultureInfo.InvariantCulture);
                    break;
                case "-cram": case "--cache-ram":
                    opt.CacheRamMib = long.Parse(Next(), CultureInfo.InvariantCulture);
                    break;
                case "--slot-save-path":
                    opt.SlotSavePath = Next();
                    break;

                default:
                    if (opt.KvCache.TryConsume(arg, Next)) break;
                    if (arg.StartsWith('-'))
                        throw new ArgumentException($"Unknown option '{arg}'. Run with --help to see supported options.");
                    if (string.IsNullOrEmpty(opt.Model) && File.Exists(arg))
                        opt.Model = arg;
                    else if (string.IsNullOrEmpty(opt.Prompt))
                        opt.Prompt = arg;
                    break;
            }
        }
        _ = opt.KvCache.GetExplicitType(); // reject different K and V types
        return opt;
    }

    public static (string Host, int Port) ResolveListenAddress(string explicitHost, int? explicitPort, int defaultPort)
    {
        var envHost = Environment.GetEnvironmentVariable("OLLAMA_HOST");
        string host = "127.0.0.1";
        int port = defaultPort;

        if (!string.IsNullOrWhiteSpace(envHost))
        {
            var (h, p) = ParseHostPort(envHost, defaultPort);
            host = h;
            port = p;
        }

        if (!string.IsNullOrWhiteSpace(explicitHost))
        {
            if (explicitHost.Contains(':') && !explicitHost.StartsWith('['))
            {
                var (h, p) = ParseHostPort(explicitHost, port);
                host = h;
                port = p;
            }
            else
            {
                host = explicitHost;
            }
        }

        if (explicitPort.HasValue)
            port = explicitPort.Value;

        return (host, port);
    }

    public static (string Host, int Port) ParseHostPort(string raw, int defaultPort)
    {
        var s = raw.Trim();
        if (s.StartsWith("http://", StringComparison.OrdinalIgnoreCase)) s = s[7..];
        else if (s.StartsWith("https://", StringComparison.OrdinalIgnoreCase)) s = s[8..];
        var slash = s.IndexOf('/');
        if (slash >= 0) s = s[..slash];

        if (string.IsNullOrEmpty(s))
            return ("127.0.0.1", defaultPort);

        if (s.StartsWith(':'))
        {
            var p = int.TryParse(s[1..], NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsed) ? parsed : defaultPort;
            return ("0.0.0.0", p);
        }

        if (s.StartsWith('['))
        {
            var close = s.IndexOf(']');
            if (close > 0)
            {
                var ip = s[1..close];
                var port = defaultPort;
                if (close + 2 <= s.Length && s[close + 1] == ':' && int.TryParse(s[(close + 2)..], NumberStyles.Integer, CultureInfo.InvariantCulture, out var p))
                    port = p;
                return (ip, port);
            }
        }

        var colon = s.LastIndexOf(':');
        if (colon > 0 && int.TryParse(s[(colon + 1)..], NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsedPort))
            return (s[..colon], parsedPort);

        return (s, defaultPort);
    }

    public static string UnescapeIfNeeded(string text, bool escape)
    {
        if (!escape || string.IsNullOrEmpty(text)) return text;
        return text
            .Replace("\\n", "\n", StringComparison.Ordinal)
            .Replace("\\r", "\r", StringComparison.Ordinal)
            .Replace("\\t", "\t", StringComparison.Ordinal)
            .Replace("\\\"", "\"", StringComparison.Ordinal)
            .Replace("\\\\", "\\", StringComparison.Ordinal);
    }
}
