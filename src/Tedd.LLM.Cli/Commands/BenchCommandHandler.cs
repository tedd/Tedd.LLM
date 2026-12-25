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
        if (BenchOptions.Parse(args) is not { } options)
        {
            Console.WriteLine("Usage: tedd-llm bench -m <model.gguf> [-p 512] [-n 128] [-r 3] [-w 1|--no-warmup] [-c 4096] [-t <n>] [-ngl 99|0] [--device auto|none]");
            Console.WriteLine("         [-b <n>] [-ub <n>] [--repack 0|1] [-ctk|--cache-type-k <f32|f16>] [-ctv|--cache-type-v <f32|f16>] [--compat <none|ollama|llama.cpp>] [-o md|json]");
            Console.WriteLine("  -b, -ub              The smaller value is the number of prompt tokens in one pass. Default: the complete prompt.");
            Console.WriteLine("  Decoding is measured without drafts (draft model, multi-token prediction, n-gram lookup), as in llama-bench.");
            Console.WriteLine("  Each option takes one value. Another option of llama-bench is an error, unless its value agrees with what Tedd.LLM does.");
            OllamaCommandHandler.PrintKvCacheHelp();
            return 0;
        }
        var (nPrompt, nGen, runs, warmup) = (options.PromptTokens, options.GeneratedTokens, options.Repetitions, options.WarmupRuns);

        if (string.IsNullOrWhiteSpace(options.Model))
        {
            Console.Error.WriteLine("Error: -m <model.gguf> is required for bench.");
            return 1;
        }

        var kvCache = KvCacheSettings.ResolveFromEnvironment(options.KvCache);
        var store = new ModelStore();
        var entry = store.Resolve(options.Model);
        if (entry == null)
        {
            Console.Error.WriteLine($"Error: model not found: '{options.Model}'");
            return 1;
        }

        var minCtx = Math.Max(nPrompt + nGen + 32, options.ContextSize ?? 4096);
        using var loaded = LoadedModel.Load(entry, minCtx, options.GpuLayers, options.Threads, options.Threads, TimeSpan.FromMilliseconds(-1), kvCache, options.RepackWeights, draft: new DraftModelSettings(Enabled: false));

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
                for (var start = 0; start < nPrompt;)
                {
                    var end = options.GetPassEnd(start);
                    loaded.Engine.ForwardTokens(seq, promptTokens.AsSpan(start, end - start), logits, computeLogits: end == nPrompt);
                    start = end;
                }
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

        if (options.Json)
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
            // PlacementDescription names the KV cache type when it is not the default (f16 on the CPU).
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
