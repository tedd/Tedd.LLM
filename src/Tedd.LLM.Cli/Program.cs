// Purpose: entry point for tedd-llm, a pure-C# drop-in CLI and HTTP server replacement for both Ollama and llama.cpp (llama-cli / llama-server / llama-bench).
// Responsibilities: detect invocation persona (executable name or subcommand/flags), wire Ctrl+C cancellation, and dispatch cleanly.
using System.Text;
using Tedd.LLM.Cli.Commands;
using Tedd.LLM.Cli.Server;

namespace Tedd.LLM.Cli;

public static class Program
{
    private static readonly HashSet<string> OllamaSubcommands = new(StringComparer.OrdinalIgnoreCase)
    {
        "serve", "start", "run", "pull", "create", "list", "ls", "show", "ps", "cp", "rm", "stop", "push"
    };

    public static async Task<int> Main(string[] args)
    {
        try
        {
            Console.OutputEncoding = Encoding.UTF8;
            Console.InputEncoding = Encoding.UTF8;
        }
        catch
        {
            // Ignore when stdout/stdin is redirected to a non-console handle.
        }

        using var cts = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) =>
        {
            e.Cancel = true;
            cts.Cancel();
        };

        try
        {
            return await DispatchAsync(args, Environment.ProcessPath, cts.Token);
        }
        catch (OperationCanceledException)
        {
            return 130;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            if (Environment.GetEnvironmentVariable("OLLAMA_DEBUG") is "1" or "true")
                Console.Error.WriteLine(ex.ToString());
            return 1;
        }
    }

    public static async Task<int> DispatchAsync(string[] args, string executablePath, CancellationToken ct)
    {
        var exeName = Path.GetFileNameWithoutExtension(executablePath ?? "tedd-llm").ToLowerInvariant();

        // Persona detection when symlinked/renamed as llama-server or llama-bench.
        if (exeName is "llama-server" or "llama_server")
            return await OllamaCommandHandler.RunServeAsync(args, llamaServerMode: true, ct);
        if (exeName is "llama-bench" or "llama_bench")
            return BenchCommandHandler.Execute(args);
        if (exeName is "llama-cli" or "llama_cli" or "main")
            return await LlamaCliHandler.ExecuteAsync(args, ct);

        if (args.Length == 0)
        {
            PrintUsage();
            return 0;
        }

        var first = args[0];
        if (first is "-h" or "--help" or "help")
        {
            if (args.Length > 1 && OllamaSubcommands.Contains(args[1]))
                return await OllamaCommandHandler.ExecuteAsync(args[1], ["--help"], llamaServerDefaults: false, ct);
            if (args.Length > 1 && args[1].Equals("server", StringComparison.OrdinalIgnoreCase))
                return await OllamaCommandHandler.ExecuteAsync("server", ["--help"], llamaServerDefaults: true, ct);
            if (args.Length > 1 && args[1].Equals("bench", StringComparison.OrdinalIgnoreCase))
                return BenchCommandHandler.Execute(["--help"]);
            if (args.Length > 1 && args[1].Equals("cli", StringComparison.OrdinalIgnoreCase))
                return await LlamaCliHandler.ExecuteAsync(["--help"], ct);
            PrintUsage();
            return 0;
        }

        if (first is "-v" or "--version")
        {
            Console.WriteLine($"tedd-llm version is {ApiServer.ServerVersion}");
            return 0;
        }

        var rest = args.Length > 1 ? args[1..] : [];

        // Explicit Ollama subcommands (works whether invoked as `tedd-llm` or renamed/symlinked as `ollama`).
        if (OllamaSubcommands.Contains(first))
            return await OllamaCommandHandler.ExecuteAsync(first, rest, llamaServerDefaults: false, ct);

        // Explicit llama-server / llama-bench / llama-cli subcommands.
        if (first.Equals("server", StringComparison.OrdinalIgnoreCase))
            return await OllamaCommandHandler.RunServeAsync(rest, llamaServerMode: true, ct);

        if (first.Equals("bench", StringComparison.OrdinalIgnoreCase))
            return BenchCommandHandler.Execute(rest);

        if (first.Equals("cli", StringComparison.OrdinalIgnoreCase) ||
            first.Equals("complete", StringComparison.OrdinalIgnoreCase) ||
            first.Equals("chat", StringComparison.OrdinalIgnoreCase))
            return await LlamaCliHandler.ExecuteAsync(rest, ct);

        // Direct llama.cpp flags (e.g. `tedd-llm -m model.gguf -p "Hello" -n 64`).
        if (first.StartsWith('-') || File.Exists(first))
            return await LlamaCliHandler.ExecuteAsync(args, ct);

        Console.Error.WriteLine($"Error: unknown command '{first}'. Run 'tedd-llm --help' for usage.");
        return 1;
    }

    private static void PrintUsage()
    {
        Console.WriteLine($"""
            Tedd.LLM CLI v{ApiServer.ServerVersion} — pure-C# GGUF LLM runner & server (Vulkan 1.2 GPU + AVX2 CPU)
            Drop-in command-line & HTTP API replacement for Ollama and llama.cpp (zero native C++ inference binaries).

            Usage (Ollama-compatible mode):
              tedd-llm serve [--host 127.0.0.1] [--port 11434]    Start Ollama + OpenAI + llama.cpp HTTP API server
              tedd-llm run <model|file.gguf> [prompt]             Run interactive chat or single-shot prompt
              tedd-llm pull <model|hf.co/user/repo[:quant]>       Download GGUF model from Ollama registry or Hugging Face
              tedd-llm create <name> -f <Modelfile>               Create a model from a Modelfile
              tedd-llm list | ls                                  List local models (also discovers ~/.ollama/models)
              tedd-llm show <model> [--modelfile|--parameters]    Show model metadata and configuration
              tedd-llm ps                                         List running models on server
              tedd-llm cp <source> <destination>                  Copy a model
              tedd-llm rm <model>                                 Remove a model
              tedd-llm stop <model>                               Unload a running model from server

            Usage (llama.cpp-compatible mode):
              tedd-llm -m <model.gguf> -p "Prompt" -n 128         Raw completion (llama-cli compatible flags)
              tedd-llm -m <model.gguf> -cnv                       Interactive chat with auto-detected template
              tedd-llm -m <model.gguf> -j '<json-schema>' -p ...  GBNF / JSON Schema constrained generation
              tedd-llm server -m <model.gguf> --port 8080         Start llama-server + OpenAI + Ollama API server
              tedd-llm bench -m <model.gguf> -p 512 -n 128 -r 3   Measure prefill (pp) and decode (tg) tok/s

            Compatibility options (run, serve, server, bench and llama-cli flags):
              --compat <none|ollama|llama.cpp>                    Use the sampling defaults (except bench) and the KV cache type (f16) of another tool
              -ctk, -ctv <f32|f16>                                KV cache type on CPU (default: f16; overrides --compat and OLLAMA_KV_CACHE_TYPE)

            Drop-in executable aliases:
              Copy or symlink tedd-llm as `ollama`, `llama-cli`, `llama-server`, or `llama-bench` to use their
              command lines directly. The defaults of tedd-llm do not change, but --compat can change them.

            Environment variables:
              OLLAMA_HOST               Server listen host:port (default: 127.0.0.1:11434)
              OLLAMA_MODELS             Model storage directory (default: ~/.tedd-llm/models)
              OLLAMA_KEEP_ALIVE         Loaded model idle TTL (default: 5m; 0 = unload immediately, -1 = forever)
              OLLAMA_CONTEXT_LENGTH     Default context length (default: 4096)
              OLLAMA_KV_CACHE_TYPE      KV cache type on CPU: f32 or f16 (default: f16; other values select f16 with a warning)
              OLLAMA_MAX_LOADED_MODELS  Max concurrent resident models (default: 1)
              OLLAMA_ORIGINS            Comma-separated CORS allowed origins (default: *)
              HF_TOKEN                  Optional Hugging Face bearer token for gated models

            Run 'tedd-llm help <command>' or 'tedd-llm cli --help' for detailed flags.
            """);
    }
}
