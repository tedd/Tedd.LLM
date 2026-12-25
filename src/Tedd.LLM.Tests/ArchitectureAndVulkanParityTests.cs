// Purpose: end-to-end architecture tests (Llama, Qwen2, Qwen3, Qwen3.5, LFM2, Gemma4) verifying CPU prefill/decode/batch/fork/rewind parity and Vulkan GPU vs CPU parity.
// Responsibilities: build compact synthetic GGUF models in every architecture and assert exact numerical agreement across execution paths.
using System.Runtime.InteropServices;
using System.Text;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Tedd.LLM.Vulkan;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed partial class ArchitectureAndVulkanParityTests
{
    [Theory]
    [InlineData("llama")]
    [InlineData("qwen2")]
    [InlineData("qwen3")]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    [InlineData("lfm2")]
    [InlineData("gemma4")]
    public void AllSixArchitecturesMatchBetweenPrefillSequentialDecodeBatchAndVulkan(string arch)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synth-{arch}-{Guid.NewGuid():N}.gguf");
        try
        {
            WriteSyntheticArchitectureGguf(path, arch);
            using var weights = LlmWeights.Load(path);

            var vocab = weights.Params.VocabSize;
            int[] prompt = [1, 4, 5, 6, 7, 8, 9, 10, 11, 12];
            int[] nextStep = [13];
            int[] batchToks = [13, 14, 15, 16];

            // 1. CPU prefill vs token-by-token sequential decode parity (catches Conv1D, GDN, RoPE, SWA, PLE batching bugs!)
            var logitsPrefill = new float[vocab];
            var logitsSeq = new float[vocab];
            var logitsNextCpu = new float[vocab];
            var batchCpu = new float[batchToks.Length][];
            for (var b = 0; b < batchToks.Length; b++) batchCpu[b] = new float[vocab];

            // F32, because the Vulkan backend also keeps K/V in FP32.
            using (var cpu = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 4, BatchThreads = 4, KvCacheType = KvCacheType.F32 }))
            {
                using var sPrefill = cpu.CreateSequence();
                cpu.ForwardTokens(sPrefill, prompt, logitsPrefill, computeLogits: true);

                using var sSeq = cpu.CreateSequence();
                for (var t = 0; t < prompt.Length; t++)
                    cpu.ForwardTokens(sSeq, prompt.AsSpan(t, 1), logitsSeq, computeLogits: t == prompt.Length - 1);

                AssertLogitsClose($"{arch} CPU prefill vs sequential", logitsPrefill, logitsSeq, 1e-4f);

                // Fork + batch decode parity
                var forks = new LlmSequenceState[batchToks.Length];
                for (var b = 0; b < batchToks.Length; b++) forks[b] = cpu.ForkSequence(sPrefill);
                try
                {
                    cpu.ForwardBatchSingleToken(forks, batchToks, batchCpu);
                    cpu.ForwardTokens(sPrefill, nextStep, logitsNextCpu, computeLogits: true);
                    AssertLogitsClose($"{arch} CPU batch[0] vs single", logitsNextCpu, batchCpu[0], 1e-4f);

                    // Verify distinct tokens in batch match independent sequential runs
                    using var sCheck = cpu.CreateSequence();
                    cpu.ForwardTokens(sCheck, prompt, logitsSeq, computeLogits: false);
                    cpu.ForwardTokens(sCheck, batchToks.AsSpan(2, 1), logitsSeq, computeLogits: true);
                    AssertLogitsClose($"{arch} CPU batch[2] vs independent", logitsSeq, batchCpu[2], 1e-4f);
                }
                finally
                {
                    foreach (var f in forks) f.Dispose();
                }

                // Rewind to 0 + re-prefill parity (especially important for recurrent conv/SSM zeroing!)
                cpu.RewindSequence(sSeq, 0);
                var logitsRewind = new float[vocab];
                cpu.ForwardTokens(sSeq, prompt, logitsRewind, computeLogits: true);
                AssertLogitsClose($"{arch} CPU rewind(0) + prefill", logitsPrefill, logitsRewind, 1e-4f);
            }

            // 2. Vulkan GPU vs CPU exact parity (runs whenever a Vulkan compute GPU is present!)
            var gpu = VulkanComputeBackend.TryCreate(weights, weights.Params.BlockCount, out _);
            if (gpu != null)
            {
                using var vkEngine = new LlmEngine(weights, maxContextTokens: 64, decodeThreads: 4, batchThreads: 4, gpuBackend: gpu);
                var logitsVkPrefill = new float[vocab];
                var logitsVkNext = new float[vocab];
                var batchVk = new float[batchToks.Length][];
                for (var b = 0; b < batchToks.Length; b++) batchVk[b] = new float[vocab];

                using var vkSeq = vkEngine.CreateSequence();
                vkEngine.ForwardTokens(vkSeq, prompt, logitsVkPrefill, computeLogits: true);
                AssertLogitsClose($"{arch} Vulkan vs CPU prefill", logitsPrefill, logitsVkPrefill, 2e-3f);

                var vkForks = new LlmSequenceState[batchToks.Length];
                for (var b = 0; b < batchToks.Length; b++) vkForks[b] = vkEngine.ForkSequence(vkSeq);
                try
                {
                    vkEngine.ForwardBatchSingleToken(vkForks, batchToks, batchVk);
                    vkEngine.ForwardTokens(vkSeq, nextStep, logitsVkNext, computeLogits: true);
                    AssertLogitsClose($"{arch} Vulkan vs CPU decode", logitsNextCpu, logitsVkNext, 2e-3f);
                    for (var b = 0; b < batchToks.Length; b++)
                        AssertLogitsClose($"{arch} Vulkan vs CPU batch[{b}]", batchCpu[b], batchVk[b], 2e-3f);
                }
                finally
                {
                    foreach (var f in vkForks) f.Dispose();
                }

                // Vulkan rewind(0) + re-prefill
                vkEngine.RewindSequence(vkSeq, 0);
                var logitsVkRewind = new float[vocab];
                vkEngine.ForwardTokens(vkSeq, prompt, logitsVkRewind, computeLogits: true);
                AssertLogitsClose($"{arch} Vulkan rewind(0) + prefill", logitsVkPrefill, logitsVkRewind, 1e-4f);
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    private static void AssertLogitsClose(string label, float[] expected, float[] actual, float maxTol)
    {
        Assert.Equal(expected.Length, actual.Length);
        var maxDiff = 0f;
        var worstIdx = 0;
        for (var i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(expected[i]) && float.IsFinite(actual[i]), $"{label}: non-finite at {i}");
            var d = MathF.Abs(expected[i] - actual[i]);
            if (d > maxDiff) { maxDiff = d; worstIdx = i; }
        }
        Assert.True(maxDiff <= maxTol, $"{label}: maxDiff={maxDiff:E3} > {maxTol:E3} at idx={worstIdx} ({expected[worstIdx]:F5} vs {actual[worstIdx]:F5})");
    }
}
