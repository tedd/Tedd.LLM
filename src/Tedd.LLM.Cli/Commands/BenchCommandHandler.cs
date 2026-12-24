// Purpose: llama-bench compatible throughput benchmark command (`tedd-llm bench -m model.gguf -p 512 -n 128 -r 3 [-o md|json]`).
// Responsibilities: measure prompt processing (pp) and token generation (tg) tok/s with mean ± stddev on CPU or Vulkan GPU.
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Grammar;

namespace Tedd.LLM.Cli.Commands;

public static class BenchCommandHandler
{
    public static int Execute(string[] args) => Execute(args, Console.Out);

    /// <summary>Run the benchmark and write the result table to <paramref name="output"/>.</summary>
    internal static int Execute(string[] args, TextWriter output)
    {
        string modelRef = null;
        int nPrompt = 512, nGen = 128, runs = 3, warmup = 1;
        int? ctxSize = null, threads = null, gpuLayers = null;
        string outputFormat = "md";
        var kvArgs = new KvCacheArguments();

        for (var i = 0; i < args.Length; i++)
        {
            var a = args[i];
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"Missing value for '{a}'.");
            switch (a)
            {
                case "-h": case "--help":
                    Console.WriteLine("Usage: tedd-llm bench -m <model.gguf> [-p 512] [-n 128] [-r 3] [-c 4096] [-t <n>] [-ngl 99|0] [-o md|json]");
                    Console.WriteLine("         [-ctk|--cache-type-k <f32|f16>] [-ctv|--cache-type-v <f32|f16>] [--compat <none|ollama|llama.cpp>]");
                    OllamaCommandHandler.PrintKvCacheHelp();
                    return 0;
                case "-m": case "--model": modelRef = Next(); break;
                case "-p": case "--n-prompt": nPrompt = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "-n": case "--n-gen": nGen = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "-r": case "--repetitions": runs = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "-w": case "--warmup": warmup = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "-c": case "--ctx-size": ctxSize = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "-t": case "--threads": threads = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "-ngl": case "--n-gpu-layers":
                {
                    var v = Next().Trim().ToLowerInvariant();
                    gpuLayers = v is "all" or "auto" ? -1 : int.Parse(v, CultureInfo.InvariantCulture);
                    break;
                }
                case "--device":
                    if (Next().Trim().ToLowerInvariant() is "none" or "cpu") gpuLayers = 0;
                    break;
                case "-o": case "--output": outputFormat = Next().Trim().ToLowerInvariant(); break;
                case "-nopo": _ = Next(); break; // llama-bench flag compatibility
                default: kvArgs.TryConsume(a, Next); break;
            }
        }

        if (string.IsNullOrWhiteSpace(modelRef))
        {
            Console.Error.WriteLine("Error: -m <model.gguf> is required for bench.");
            return 1;
        }

        var kvCache = KvCacheSettings.ResolveFromEnvironment(kvArgs);
        var store = new ModelStore();
        var entry = store.Resolve(modelRef);
        if (entry == null)
        {
            Console.Error.WriteLine($"Error: model not found: '{modelRef}'");
            return 1;
        }

        var minCtx = Math.Max(nPrompt + nGen + 32, ctxSize ?? 4096);
        using var loaded = LoadedModel.Load(entry, minCtx, gpuLayers, threads, threads, TimeSpan.FromMilliseconds(-1), kvCache, draft: new DraftModelSettings(Enabled: false));

        var vocab = loaded.Weights.Params.VocabSize;
        var promptTokens = new int[Math.Max(1, nPrompt)];
        var bos = loaded.Weights.Tokenizer.BosTokenId >= 0 ? loaded.Weights.Tokenizer.BosTokenId : 0;
        promptTokens[0] = bos;
        for (var i = 1; i < promptTokens.Length; i++)
            promptTokens[i] = (i * 17 + 5) % vocab;

        var logits = new float[vocab];
        var singleTok = new int[1];
        var ppRates = new List<double>(runs);
        var tgRates = new List<double>(runs);

        for (var r = 0; r < warmup + runs; r++)
        {
            using var seq = loaded.Engine.CreateSequence();
            if (nPrompt > 0)
            {
                var sw = Stopwatch.StartNew();
                loaded.Engine.ForwardTokens(seq, promptTokens, logits, computeLogits: true);
                sw.Stop();
                if (r >= warmup) ppRates.Add(nPrompt / sw.Elapsed.TotalSeconds);
            }
            if (nGen > 0)
            {
                var nextTok = nPrompt > 0 ? GreedyGrammarSampler.SimdArgMax(logits, out _) : bos;
                var sw = Stopwatch.StartNew();
                for (var step = 0; step < nGen; step++)
                {
                    singleTok[0] = nextTok;
                    loaded.Engine.ForwardTokens(seq, singleTok, logits, computeLogits: true);
                    nextTok = GreedyGrammarSampler.SimdArgMax(logits, out _);
                }
                sw.Stop();
                if (r >= warmup) tgRates.Add(nGen / sw.Elapsed.TotalSeconds);
            }
        }

        var (ppMean, ppStd) = MeanStd(ppRates);
        var (tgMean, tgStd) = MeanStd(tgRates);
        var backend = loaded.Engine.IsGpuActive ? $"Vulkan ({loaded.Engine.PlacementDescription})" : "CPU";
        var kvType = KvCacheSettings.Format(loaded.Engine.KvCacheType);

        if (outputFormat == "json")
        {
            var rows = new List<object>();
            if (nPrompt > 0)
            {
                rows.Add(new
                {
                    model_filename = entry.ModelPath,
                    model_type = entry.Family,
                    model_size = entry.Size,
                    n_threads = loaded.DecodeThreads,
                    type_k = kvType,
                    type_v = kvType,
                    n_gpu_layers = loaded.Engine.IsGpuActive ? loaded.Weights.Params.BlockCount : 0,
                    backends = backend,
                    n_prompt = nPrompt,
                    n_gen = 0,
                    avg_ts = ppMean,
                    stddev_ts = ppStd
                });
            }
            if (nGen > 0)
            {
                rows.Add(new
                {
                    model_filename = entry.ModelPath,
                    model_type = entry.Family,
                    model_size = entry.Size,
                    n_threads = loaded.DecodeThreads,
                    type_k = kvType,
                    type_v = kvType,
                    n_gpu_layers = loaded.Engine.IsGpuActive ? loaded.Weights.Params.BlockCount : 0,
                    backends = backend,
                    n_prompt = 0,
                    n_gen = nGen,
                    avg_ts = tgMean,
                    stddev_ts = tgStd
                });
            }
            output.WriteLine(JsonSerializer.Serialize(rows, new JsonSerializerOptions { WriteIndented = true }));
        }
        else
        {
            // PlacementDescription names the KV cache type when it is not the default (f32).
            output.WriteLine("| model | size | backend | threads | test | t/s |");
            output.WriteLine("| :--- | ---: | :--- | ---: | :--- | ---: |");
            if (nPrompt > 0)
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"| {entry.Name} | {OllamaCommandHandler.FormatSize(entry.Size)} | {loaded.Engine.PlacementDescription} | {loaded.BatchThreads} | pp{nPrompt} | {ppMean:F2} ± {ppStd:F2} |"));
            if (nGen > 0)
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"| {entry.Name} | {OllamaCommandHandler.FormatSize(entry.Size)} | {loaded.Engine.PlacementDescription} | {loaded.DecodeThreads} | tg{nGen} | {tgMean:F2} ± {tgStd:F2} |"));
        }

        return 0;
    }

    private static (double Mean, double StdDev) MeanStd(List<double> values)
    {
        if (values.Count == 0) return (0, 0);
        var mean = values.Average();
        if (values.Count == 1) return (mean, 0);
        var variance = values.Sum(v => (v - mean) * (v - mean)) / (values.Count - 1);
        return (mean, Math.Sqrt(variance));
    }
}
