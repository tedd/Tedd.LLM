// Purpose: CLI entry point orchestrating isolated-process benchmarks across Tedd.LLM (C# CPU/Vulkan), llama.cpp (LLamaSharp & llama-bench), and Ollama.
// Responsibilities: parse CLI options, spawn one clean worker process per engine so native backends and VRAM never interfere, verify greedy token parity, and print Markdown + JSON reports.
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Tedd.LLM.Benchmarks.Runners;

namespace Tedd.LLM.Benchmarks;

public static class Program
{
    private const string ResultMarker = "TEDD_BENCH_RESULT_JSON:";
    private static readonly JsonSerializerOptions JsonOpts = new() { WriteIndented = true };

    public static async Task<int> Main(string[] args)
    {
        var cfg = ParseArgs(args);
        if (string.IsNullOrWhiteSpace(cfg.ModelPath) || !File.Exists(cfg.ModelPath))
        {
            PrintUsage();
            Console.Error.WriteLine($"Error: GGUF model not found: '{cfg.ModelPath}'");
            return 1;
        }

        // Single-engine isolated worker mode
        if (!string.IsNullOrWhiteSpace(cfg.WorkerEngine))
        {
            var result = await ExecuteSingleEngineAsync(cfg, cfg.WorkerEngine);
            Console.WriteLine(ResultMarker + JsonSerializer.Serialize(result));
            return result.Error == null ? 0 : 2;
        }

        Console.WriteLine($"=== Tedd.LLM vs Native C/C++ (llama.cpp / Ollama) Benchmark ===");
        Console.WriteLine($"Model:   {Path.GetFileName(cfg.ModelPath)} ({new FileInfo(cfg.ModelPath).Length / (1024.0 * 1024.0):F1} MiB)");
        Console.WriteLine($"Shape:   pp={cfg.PromptTokens}, tg={cfg.GenTokens}, ctx={cfg.ContextSize}, threads={cfg.Threads}, warmup={cfg.WarmupRuns}, runs={cfg.Runs}");
        Console.WriteLine($"Engines: {string.Join(", ", cfg.Engines)}");
        Console.WriteLine();

        var results = new List<EngineBenchmarkResult>();
        foreach (var engine in cfg.Engines)
        {
            Console.Write($"Running {engine,-18} ... ");
            var res = RunInIsolatedWorker(cfg, engine);
            results.Add(res);
            if (res.Error != null)
            {
                Console.WriteLine($"ERROR: {res.Error}");
            }
            else
            {
                Console.WriteLine($"pp={res.PrefillTokPerSec,8:F1} t/s | tg={res.DecodeTokPerSec,7:F1} t/s ({res.DecodeMsPerTok,5:F2} ms/tok)");
            }
        }

        Console.WriteLine();
        PrintComparisonTable(results);
        PrintParityCheck(results);

        if (!string.IsNullOrWhiteSpace(cfg.JsonOutPath))
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(cfg.JsonOutPath))!);
            await File.WriteAllTextAsync(cfg.JsonOutPath, JsonSerializer.Serialize(results, JsonOpts));
            Console.WriteLine($"Saved JSON report to {cfg.JsonOutPath}");
        }

        return 0;
    }

    private static async Task<EngineBenchmarkResult> ExecuteSingleEngineAsync(BenchmarkConfig cfg, string engine) => engine.ToLowerInvariant() switch
    {
        "tedd-cpu" => TeddLlmRunner.Run(cfg, useGpu: false),
        "tedd-vulkan" => TeddLlmRunner.Run(cfg, useGpu: true),
        "llamasharp-cpu" => await LlamaSharpRunner.RunAsync(cfg, useGpu: false),
        "llamasharp-vulkan" => await LlamaSharpRunner.RunAsync(cfg, useGpu: true),
        "llama-bench-cpu" => LlamaBenchRunner.Run(cfg, useGpu: false),
        "llama-bench-gpu" => LlamaBenchRunner.Run(cfg, useGpu: true),
        "ollama-cpu" => await OllamaRunner.RunAsync(cfg, useGpu: false),
        "ollama-gpu" => await OllamaRunner.RunAsync(cfg, useGpu: true),
        _ => new EngineBenchmarkResult { Engine = engine, Error = $"Unknown engine '{engine}'." }
    };

    private static EngineBenchmarkResult RunInIsolatedWorker(BenchmarkConfig cfg, string engine)
    {
        var selfExe = Environment.ProcessPath;
        var entryAsm = System.Reflection.Assembly.GetEntryAssembly()?.Location;
        var isDotnetHost = selfExe != null && Path.GetFileNameWithoutExtension(selfExe).Equals("dotnet", StringComparison.OrdinalIgnoreCase);

        var workerArgs = new List<string>();
        if (isDotnetHost && !string.IsNullOrEmpty(entryAsm))
            workerArgs.Add($"\"{entryAsm}\"");

        workerArgs.Add($"--model \"{cfg.ModelPath}\"");
        workerArgs.Add($"--worker {engine}");
        workerArgs.Add($"--prompt-tokens {cfg.PromptTokens}");
        workerArgs.Add($"--gen-tokens {cfg.GenTokens}");
        workerArgs.Add($"--ctx {cfg.ContextSize}");
        workerArgs.Add($"--threads {cfg.Threads}");
        workerArgs.Add($"--warmup {cfg.WarmupRuns}");
        workerArgs.Add($"--runs {cfg.Runs}");
        if (!string.IsNullOrWhiteSpace(cfg.LlamaBenchPath)) workerArgs.Add($"--llama-bench \"{cfg.LlamaBenchPath}\"");
        if (!string.IsNullOrWhiteSpace(cfg.OllamaExePath)) workerArgs.Add($"--ollama-exe \"{cfg.OllamaExePath}\"");
        if (!string.IsNullOrWhiteSpace(cfg.OllamaUrl)) workerArgs.Add($"--ollama-url \"{cfg.OllamaUrl}\"");
        if (!string.IsNullOrWhiteSpace(cfg.OllamaModel)) workerArgs.Add($"--ollama-model \"{cfg.OllamaModel}\"");

        var psi = new ProcessStartInfo
        {
            FileName = selfExe ?? "dotnet",
            Arguments = string.Join(' ', workerArgs),
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        using var proc = Process.Start(psi) ?? throw new InvalidOperationException($"Failed to spawn worker for {engine}");
        var stdoutTask = proc.StandardOutput.ReadToEndAsync();
        var stderrTask = proc.StandardError.ReadToEndAsync();
        proc.WaitForExit();
        var stdout = stdoutTask.GetAwaiter().GetResult();
        var stderr = stderrTask.GetAwaiter().GetResult();

        var idx = stdout.LastIndexOf(ResultMarker, StringComparison.Ordinal);
        if (idx >= 0)
        {
            var json = stdout[(idx + ResultMarker.Length)..].Trim();
            var parsed = JsonSerializer.Deserialize<EngineBenchmarkResult>(json);
            if (parsed != null) return parsed;
        }

        return new EngineBenchmarkResult
        {
            Engine = engine,
            ModelName = Path.GetFileName(cfg.ModelPath),
            Error = $"Worker exited {proc.ExitCode}. stderr: {stderr.Trim()}"
        };
    }

    private static void PrintComparisonTable(List<EngineBenchmarkResult> results)
    {
        var teddCpu = results.FirstOrDefault(r => r.Engine == "tedd-cpu" && r.Error == null);
        var teddGpu = results.FirstOrDefault(r => r.Engine == "tedd-vulkan" && r.Error == null);

        Console.WriteLine("| Engine | Device | Prefill (t/s) | Decode (t/s) | ms/tok | Tedd Ratio (pp / tg) |");
        Console.WriteLine("| :--- | :--- | ---: | ---: | ---: | ---: |");
        foreach (var r in results)
        {
            if (r.Error != null)
            {
                Console.WriteLine($"| `{r.Engine}` | ERROR | - | - | - | {r.Error.Replace("|", "/")} |");
                continue;
            }

            var isGpu = r.Engine.Contains("vulkan", StringComparison.OrdinalIgnoreCase) || r.Engine.Contains("gpu", StringComparison.OrdinalIgnoreCase);
            var baseline = isGpu ? teddGpu : teddCpu;
            var ratio = "-";
            if (baseline != null && baseline != r && r.PrefillTokPerSec > 0 && r.DecodeTokPerSec > 0)
            {
                var ppRatio = baseline.PrefillTokPerSec / r.PrefillTokPerSec;
                var tgRatio = baseline.DecodeTokPerSec / r.DecodeTokPerSec;
                ratio = $"{ppRatio:F2}x / {tgRatio:F2}x";
            }
            else if (baseline == r)
            {
                ratio = "1.00x / 1.00x (C#)";
            }

            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| `{r.Engine}` | {r.Device} | {r.PrefillTokPerSec:F1} ± {r.PrefillStdDev:F1} | {r.DecodeTokPerSec:F1} ± {r.DecodeStdDev:F1} | {r.DecodeMsPerTok:F2} | {ratio} |"));
        }
        Console.WriteLine();
    }

    private static void PrintParityCheck(List<EngineBenchmarkResult> results)
    {
        var reference = results.FirstOrDefault(r => r.Engine == "llamasharp-cpu" && r.Error == null && r.GeneratedTokens.Length > 0)
                     ?? results.FirstOrDefault(r => r.Engine == "llamasharp-vulkan" && r.Error == null && r.GeneratedTokens.Length > 0);
        if (reference == null) return;

        Console.WriteLine($"=== Greedy Token Parity (reference: {reference.Engine}) ===");
        foreach (var r in results)
        {
            if (r.Error != null || r.GeneratedTokens.Length == 0 || r == reference) continue;
            var n = Math.Min(reference.GeneratedTokens.Length, r.GeneratedTokens.Length);
            var exactPrefix = 0;
            var exactMatches = 0;
            var prefixBroken = false;
            for (var i = 0; i < n; i++)
            {
                if (reference.GeneratedTokens[i] == r.GeneratedTokens[i])
                {
                    exactMatches++;
                    if (!prefixBroken) exactPrefix++;
                }
                else prefixBroken = true;
            }
            Console.WriteLine($"  {r.Engine,-18}: prefix match {exactPrefix}/{n}, total exact {exactMatches}/{n}");
        }
        Console.WriteLine();
    }

    private static BenchmarkConfig ParseArgs(string[] args)
    {
        var cfg = new BenchmarkConfig();
        for (var i = 0; i < args.Length; i++)
        {
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"Missing value for {args[i]}");
            switch (args[i].ToLowerInvariant())
            {
                case "--model": case "-m": cfg.ModelPath = Next(); break;
                case "--engines": case "-e":
                    var val = Next();
                    cfg.Engines = val.ToLowerInvariant() switch
                    {
                        "all" => ["tedd-cpu", "llamasharp-cpu", "llama-bench-cpu", "ollama-cpu", "tedd-vulkan", "llamasharp-vulkan", "llama-bench-gpu", "ollama-gpu"],
                        "cpu" => ["tedd-cpu", "llamasharp-cpu", "llama-bench-cpu", "ollama-cpu"],
                        "gpu" => ["tedd-vulkan", "llamasharp-vulkan", "llama-bench-gpu", "ollama-gpu"],
                        _ => val.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                    };
                    break;
                case "--prompt-tokens": case "-p": cfg.PromptTokens = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--gen-tokens": case "-n": cfg.GenTokens = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--ctx": case "-c": cfg.ContextSize = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--threads": case "-t": cfg.Threads = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--warmup": case "-w": cfg.WarmupRuns = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--runs": case "-r": cfg.Runs = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--llama-bench": cfg.LlamaBenchPath = Next(); break;
                case "--ollama-exe": cfg.OllamaExePath = Next(); break;
                case "--ollama-url": cfg.OllamaUrl = Next(); break;
                case "--ollama-model": cfg.OllamaModel = Next(); break;
                case "--json-out": cfg.JsonOutPath = Next(); break;
                case "--worker": cfg.WorkerEngine = Next(); break;
            }
        }
        return cfg;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: Tedd.LLM.Benchmarks --model <path.gguf> [--engines all|cpu|gpu|<csv>] [--prompt-tokens 128] [--gen-tokens 64] [--threads 16] [--runs 3]");
    }
}
