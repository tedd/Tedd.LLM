// Purpose: benchmark runner for native C/C++ llama.cpp via LLamaSharp (CPU and Vulkan backends).
using System.Diagnostics;
using LLama;
using LLama.Batched;
using LLama.Common;
using LLama.Native;
using Tedd.LLM.Model;

namespace Tedd.LLM.Benchmarks.Runners;

public static class LlamaSharpRunner
{
    public static async Task<EngineBenchmarkResult> RunAsync(BenchmarkConfig cfg, bool useGpu)
    {
        var engineName = useGpu ? "llamasharp-vulkan" : "llamasharp-cpu";
        var modelInfo = new FileInfo(cfg.ModelPath);

        try
        {
            // Build exact prompt tokens using Tedd.LLM tokenizer first so both engines evaluate identical token IDs.
            int[] promptIds;
            using (var teddWeights = LlmWeights.Load(cfg.ModelPath))
            {
                (_, promptIds) = PromptHelper.BuildExactPrompt(teddWeights.Tokenizer, cfg.PromptTokens);
            }

            NativeLibraryConfig.All
                .WithCuda(false)
                .WithVulkan(useGpu)
                .WithAutoFallback(!useGpu)
                .WithLogCallback((_, _) => { });

            var loadSw = Stopwatch.StartNew();
            var mp = new ModelParams(cfg.ModelPath)
            {
                GpuLayerCount = useGpu ? int.MaxValue : 0,
                ContextSize = (uint)cfg.ContextSize,
                SeqMax = 1,
                BatchSize = 512,
                UBatchSize = 512,
                Threads = cfg.Threads,
                BatchThreads = cfg.Threads,
                NoKqvOffload = !useGpu,
                SwaFull = true,
                KVUnified = true
            };

            using var weights = LLamaWeights.LoadFromFile(mp);
            using var exec = new BatchedExecutor(weights, mp);
            loadSw.Stop();

            var llPrompt = new LLamaToken[promptIds.Length];
            for (var i = 0; i < promptIds.Length; i++) llPrompt[i] = (LLamaToken)promptIds[i];

            var generated = new int[cfg.GenTokens];
            var ppRates = new List<double>(cfg.Runs);
            var tgRates = new List<double>(cfg.Runs);

            var totalRuns = cfg.WarmupRuns + cfg.Runs;
            for (var r = 0; r < totalRuns; r++)
            {
                using var conv = exec.Create();

                // Prefill (pp)
                var sw = Stopwatch.StartNew();
                conv.Prompt(llPrompt);
                while (conv.RequiresInference)
                {
                    var res = await exec.Infer();
                    if (res != DecodeResult.Ok) throw new InvalidOperationException($"LLamaSharp prefill failed: {res}");
                }
                sw.Stop();
                var ppSec = sw.Elapsed.TotalSeconds;

                // Autoregressive greedy decode (tg)
                var nextTok = ArgMax(conv.Sample());
                sw.Restart();
                for (var step = 0; step < cfg.GenTokens; step++)
                {
                    generated[step] = nextTok;
                    conv.Prompt((LLamaToken)nextTok);
                    while (conv.RequiresInference)
                    {
                        var res = await exec.Infer();
                        if (res != DecodeResult.Ok) throw new InvalidOperationException($"LLamaSharp decode failed: {res}");
                    }
                    nextTok = ArgMax(conv.Sample());
                }
                sw.Stop();
                var tgSec = sw.Elapsed.TotalSeconds;

                if (r >= cfg.WarmupRuns)
                {
                    ppRates.Add(promptIds.Length / ppSec);
                    tgRates.Add(cfg.GenTokens / tgSec);
                }
            }

            var (ppMean, ppStd) = BenchmarkStats.Summarize(ppRates);
            var (tgMean, tgStd) = BenchmarkStats.Summarize(tgRates);

            string genText;
            using (var teddWeights = LlmWeights.Load(cfg.ModelPath))
                genText = PromptHelper.DecodeTokens(teddWeights.Tokenizer, generated);

            return new EngineBenchmarkResult
            {
                Engine = engineName,
                Device = useGpu ? "llama.cpp Vulkan (LLamaSharp 0.30)" : $"llama.cpp CPU ({cfg.Threads}t, LLamaSharp 0.30)",
                ModelName = modelInfo.Name,
                ModelBytes = modelInfo.Length,
                Threads = cfg.Threads,
                PromptTokens = promptIds.Length,
                GenTokens = cfg.GenTokens,
                PrefillTokPerSec = ppMean,
                PrefillStdDev = ppStd,
                DecodeTokPerSec = tgMean,
                DecodeStdDev = tgStd,
                DecodeMsPerTok = tgMean > 0 ? 1000.0 / tgMean : 0,
                LoadMs = loadSw.Elapsed.TotalMilliseconds,
                GeneratedTokens = generated,
                GeneratedText = genText,
                Notes = "in-process native llama.dll"
            };
        }
        catch (Exception ex)
        {
            return new EngineBenchmarkResult
            {
                Engine = engineName,
                ModelName = modelInfo.Name,
                ModelBytes = modelInfo.Exists ? modelInfo.Length : 0,
                Threads = cfg.Threads,
                PromptTokens = cfg.PromptTokens,
                GenTokens = cfg.GenTokens,
                Error = ex.Message
            };
        }
    }

    private static int ArgMax(ReadOnlySpan<float> logits)
    {
        var bestId = 0;
        var bestVal = float.NegativeInfinity;
        for (var i = 0; i < logits.Length; i++)
        {
            var v = logits[i];
            if (v > bestVal)
            {
                bestVal = v;
                bestId = i;
            }
        }
        return bestId;
    }
}
