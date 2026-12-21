// Purpose: benchmark runner for pure-C# Tedd.LLM (both AVX2/FMA CPU and Vulkan 1.2 GPU backends).
using System.Diagnostics;
using Tedd.LLM.Grammar;
using Tedd.LLM.Model;
using Tedd.LLM.Vulkan;

namespace Tedd.LLM.Benchmarks.Runners;

public static class TeddLlmRunner
{
    public static EngineBenchmarkResult Run(BenchmarkConfig cfg, bool useGpu)
    {
        var engineName = useGpu ? "tedd-vulkan" : "tedd-cpu";
        var modelInfo = new FileInfo(cfg.ModelPath);

        try
        {
            var loadSw = Stopwatch.StartNew();
            using var weights = LlmWeights.Load(cfg.ModelPath);
            VulkanComputeBackend gpu = null;
            string gpuDiag = null;
            if (useGpu)
            {
                gpu = VulkanComputeBackend.TryCreate(weights, requestedGpuLayers: -1, out gpuDiag);
                if (gpu == null)
                {
                    return new EngineBenchmarkResult
                    {
                        Engine = engineName,
                        Device = "Unavailable",
                        ModelName = modelInfo.Name,
                        ModelBytes = modelInfo.Length,
                        Threads = cfg.Threads,
                        PromptTokens = cfg.PromptTokens,
                        GenTokens = cfg.GenTokens,
                        Error = $"Vulkan initialization failed: {gpuDiag}"
                    };
                }
            }

            using var engine = new LlmEngine(weights, cfg.ContextSize, cfg.Threads, cfg.Threads, gpu);
            loadSw.Stop();

            var (_, promptTokens) = PromptHelper.BuildExactPrompt(weights.Tokenizer, cfg.PromptTokens);
            var logits = new float[weights.Params.VocabSize];
            var singleTok = new int[1];
            var generated = new int[cfg.GenTokens];

            var ppRates = new List<double>(cfg.Runs);
            var tgRates = new List<double>(cfg.Runs);

            var totalRuns = cfg.WarmupRuns + cfg.Runs;
            for (var r = 0; r < totalRuns; r++)
            {
                using var seq = engine.CreateSequence();

                // Prefill (pp)
                var sw = Stopwatch.StartNew();
                engine.ForwardTokens(seq, promptTokens, logits, computeLogits: true);
                sw.Stop();
                var ppSec = sw.Elapsed.TotalSeconds;

                // Autoregressive greedy decode (tg)
                var nextTok = GreedyGrammarSampler.SimdArgMax(logits, out _);
                sw.Restart();
                for (var step = 0; step < cfg.GenTokens; step++)
                {
                    generated[step] = nextTok;
                    singleTok[0] = nextTok;
                    engine.ForwardTokens(seq, singleTok, logits, computeLogits: true);
                    nextTok = GreedyGrammarSampler.SimdArgMax(logits, out _);
                }
                sw.Stop();
                var tgSec = sw.Elapsed.TotalSeconds;

                if (r >= cfg.WarmupRuns)
                {
                    ppRates.Add(promptTokens.Length / ppSec);
                    tgRates.Add(cfg.GenTokens / tgSec);
                }
            }

            var (ppMean, ppStd) = BenchmarkStats.Summarize(ppRates);
            var (tgMean, tgStd) = BenchmarkStats.Summarize(tgRates);

            return new EngineBenchmarkResult
            {
                Engine = engineName,
                Device = engine.PlacementDescription,
                ModelName = modelInfo.Name,
                ModelBytes = modelInfo.Length,
                Threads = cfg.Threads,
                PromptTokens = promptTokens.Length,
                GenTokens = cfg.GenTokens,
                PrefillTokPerSec = ppMean,
                PrefillStdDev = ppStd,
                DecodeTokPerSec = tgMean,
                DecodeStdDev = tgStd,
                DecodeMsPerTok = tgMean > 0 ? 1000.0 / tgMean : 0,
                LoadMs = loadSw.Elapsed.TotalMilliseconds,
                GeneratedTokens = generated,
                GeneratedText = PromptHelper.DecodeTokens(weights.Tokenizer, generated),
                Notes = $"arch={weights.Params.ArchitectureName}, layers={weights.Params.BlockCount}, embd={weights.Params.EmbeddingLength}"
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
}
