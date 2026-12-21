// Purpose: shared benchmark configuration, result DTOs, statistics helpers, and deterministic exact-length prompt construction.
// Responsibilities: ensure Tedd.LLM, LLamaSharp, llama-bench, and Ollama receive identical prompts, thread counts, and timing definitions.
using System.Text;
using Tedd.LLM.Tokenizer;

namespace Tedd.LLM.Benchmarks;

public sealed class BenchmarkConfig
{
    public string ModelPath { get; set; }
    public string[] Engines { get; set; } = ["tedd-cpu", "llamasharp-cpu", "llama-bench-cpu", "ollama-cpu", "tedd-vulkan", "llamasharp-vulkan", "llama-bench-gpu", "ollama-gpu"];
    public int PromptTokens { get; set; } = 128;
    public int GenTokens { get; set; } = 64;
    public int ContextSize { get; set; } = 2048;
    public int Threads { get; set; } = Math.Max(1, Environment.ProcessorCount / 2);
    public int WarmupRuns { get; set; } = 1;
    public int Runs { get; set; } = 3;
    public string LlamaBenchPath { get; set; }
    public string OllamaExePath { get; set; }
    public string OllamaUrl { get; set; } = "http://127.0.0.1:11434";
    public string OllamaModel { get; set; }
    public string JsonOutPath { get; set; }
    public string WorkerEngine { get; set; }
}

public sealed class EngineBenchmarkResult
{
    public string Engine { get; set; }
    public string Device { get; set; }
    public string ModelName { get; set; }
    public long ModelBytes { get; set; }
    public int Threads { get; set; }
    public int PromptTokens { get; set; }
    public int GenTokens { get; set; }
    public double PrefillTokPerSec { get; set; }
    public double PrefillStdDev { get; set; }
    public double DecodeTokPerSec { get; set; }
    public double DecodeStdDev { get; set; }
    public double DecodeMsPerTok { get; set; }
    public double LoadMs { get; set; }
    public int[] GeneratedTokens { get; set; } = [];
    public string GeneratedText { get; set; } = "";
    public string Notes { get; set; } = "";
    public string Error { get; set; }
}

public static class BenchmarkStats
{
    public static (double Mean, double StdDev) Summarize(IReadOnlyList<double> values)
    {
        if (values.Count == 0) return (0, 0);
        double sum = 0;
        for (var i = 0; i < values.Count; i++) sum += values[i];
        var mean = sum / values.Count;
        if (values.Count == 1) return (mean, 0);
        double varSum = 0;
        for (var i = 0; i < values.Count; i++)
        {
            var d = values[i] - mean;
            varSum += d * d;
        }
        return (mean, Math.Sqrt(varSum / (values.Count - 1)));
    }
}

public static class PromptHelper
{
    private static readonly string[] SeedParagraphs =
    [
        "Modern high-performance processors rely on deep out-of-order execution pipelines, multi-level cache hierarchies, hardware prefetchers, and wide SIMD vector units to sustain high arithmetic throughput.",
        "When executing quantized neural network matrix multiplications, memory bandwidth and register blocking determine whether a kernel approaches hardware roofline performance or stalls waiting on DRAM.",
        "Effective quantization packs four-bit or eight-bit weights with block scales so that inner products execute directly in integer vector lanes before accumulating into floating-point registers.",
        "Parallel work distribution across physical CPU cores avoids false sharing and barrier synchronization overhead by partitioning output rows cleanly along cache-line boundaries.",
        "Write a clear, detailed technical explanation of how CPU caches, branch prediction, SIMD instructions, and memory bandwidth work together during large language model inference:\n\n"
    ];

    /// <summary>Build a deterministic text prompt and exact <paramref name="targetTokens"/> token sequence for the loaded model.</summary>
    public static (string Text, int[] Tokens) BuildExactPrompt(LlmTokenizer tokenizer, int targetTokens)
    {
        var sb = new StringBuilder();
        var paraIdx = 0;
        while (true)
        {
            sb.Append(SeedParagraphs[paraIdx % SeedParagraphs.Length]).Append(' ');
            paraIdx++;
            var toks = tokenizer.Tokenize(sb.ToString(), addBos: tokenizer.AddBosDefault, parseSpecial: false);
            if (toks.Length >= targetTokens)
            {
                var exact = new int[targetTokens];
                Array.Copy(toks, exact, targetTokens);
                // Reconstruct text matching the exact token slice for text-based runners like Ollama.
                var textBytes = new List<byte>(targetTokens * 6);
                var startIdx = (tokenizer.AddBosDefault && tokenizer.BosTokenId >= 0 && exact[0] == tokenizer.BosTokenId) ? 1 : 0;
                for (var i = startIdx; i < exact.Length; i++)
                {
                    var piece = tokenizer.GetTokenBytes(exact[i], includeSpecial: false);
                    for (var j = 0; j < piece.Length; j++) textBytes.Add(piece[j]);
                }
                return (Encoding.UTF8.GetString(textBytes.ToArray()), exact);
            }
        }
    }

    public static string DecodeTokens(LlmTokenizer tokenizer, ReadOnlySpan<int> tokens)
    {
        var bytes = new List<byte>(tokens.Length * 6);
        for (var i = 0; i < tokens.Length; i++)
        {
            var piece = tokenizer.GetTokenBytes(tokens[i], includeSpecial: false);
            for (var j = 0; j < piece.Length; j++) bytes.Add(piece[j]);
        }
        return Encoding.UTF8.GetString(bytes.ToArray());
    }
}
