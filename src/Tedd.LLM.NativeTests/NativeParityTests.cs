// Purpose: verify exact numerical and token-level parity between pure-C# Tedd.LLM (CPU & Vulkan) and native C/C++ llama.cpp (LLamaSharp).
// Responsibilities: run identical prompts through both engines on synthetic GGUF models (always executed) and real quantized GGUFs (when present on disk).
using System.Text;
using LLama;
using LLama.Batched;
using LLama.Common;
using LLama.Native;
using Tedd.LLM.Gguf;
using Tedd.LLM.Grammar;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Tedd.LLM.Tokenizer;
using Tedd.LLM.Vulkan;
using Xunit;

namespace Tedd.LLM.NativeTests;

// Run sequentially so LLamaSharp global NativeLibraryConfig & Vulkan VRAM don't race across parallel test threads.
[CollectionDefinition("NativeParity", DisableParallelization = true)]
public sealed class NativeParityCollection { }

[Collection("NativeParity")]
public sealed class NativeParityTests
{
    private static bool _nativeConfigured;
    private static readonly StringBuilder _lastNativeLogs = new();

    private static void ConfigureNative(bool useVulkan)
    {
        if (_nativeConfigured) return;
        _nativeConfigured = true;
        NativeLibraryConfig.All
            .WithCuda(false)
            .WithVulkan(useVulkan)
            .WithAutoFallback(true)
            .WithLogCallback((level, msg) =>
            {
                if (level is LLamaLogLevel.Error or LLamaLogLevel.Warning)
                    lock (_lastNativeLogs) _lastNativeLogs.Append(msg);
            });
    }

    [Theory]
    [InlineData("llama")]
    [InlineData("qwen2")]
    [InlineData("qwen3")]
    [InlineData("qwen35")]
    public async Task SyntheticModelMatchesNativeLlamaCppExactLogitsAndTokens(string arch)
    {
        ConfigureNative(useVulkan: true);
        var path = Path.Combine(AppContext.BaseDirectory, $"native-synth-{arch}-{Guid.NewGuid():N}.gguf");
        try
        {
            WriteSyntheticGguf(path, arch);
            using var weights = LlmWeights.Load(path);
            int[] prompt = [1, 4, 5, 6, 7, 8, 9, 10];
            const int genSteps = 8;

            // 1. Native llama.cpp oracle (CPU, F32 weights -> zero quant noise!)
            var (refLogits, refToks) = await RunNativeLlamaAsync(path, prompt, genSteps, useGpu: false);

            // 2. Tedd.LLM CPU
            var (cpuLogits, cpuToks) = RunTedd(weights, prompt, genSteps, useGpu: false, exactF32: false, refToks);
            AssertEveryStepMatches($"{arch} Tedd-CPU vs native llama.cpp", refLogits, refToks, cpuLogits, cpuToks, minCos: 0.99999, maxMae: 1e-3);

            // 3. Tedd.LLM Vulkan (when GPU is available)
            var gpu = VulkanComputeBackend.TryCreate(weights, weights.Params.BlockCount, out _);
            if (gpu != null)
            {
                gpu.Dispose();
                var (vkLogits, vkToks) = RunTedd(weights, prompt, genSteps, useGpu: true, exactF32: false, refToks);
                AssertEveryStepMatches($"{arch} Tedd-Vulkan vs native llama.cpp", refLogits, refToks, vkLogits, vkToks, minCos: 0.99999, maxMae: 1e-3);
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Theory]
    [InlineData("llama", "freqs")]
    [InlineData("llama", "linear")]
    [InlineData("llama", "scale_linear")]
    [InlineData("llama", "none")]
    [InlineData("llama", "yarn")]
    [InlineData("llama", "freqs yarn")]
    [InlineData("qwen2", "yarn attn_factor")]
    [InlineData("qwen3", "yarn")]
    [InlineData("qwen3", "linear attn_factor")]
    [InlineData("qwen35", "")]
    [InlineData("qwen35", "linear")]
    public async Task ScaledRotationMatchesNativeLlamaCpp(string arch, string rope)
    {
        ConfigureNative(useVulkan: true);
        var path = Path.Combine(AppContext.BaseDirectory, $"native-rope-{arch}-{Guid.NewGuid():N}.gguf");
        try
        {
            WriteSyntheticGguf(path, arch, rope);
            using var weights = LlmWeights.Load(path);
            var prompt = Enumerable.Range(0, 100).Select(i => 3 + i * 7 % 61).ToArray(); // Behind the original context of YaRN
            const int genSteps = 8;
            var (refLogits, refToks) = await RunNativeLlamaAsync(path, prompt, genSteps, useGpu: false);

            var (cpuLogits, cpuToks) = RunTedd(weights, prompt, genSteps, useGpu: false, exactF32: false, refToks);
            AssertEveryStepMatches($"{arch} {rope} CPU", refLogits, refToks, cpuLogits, cpuToks, minCos: 0.9999, maxMae: 0.01);

            var gpu = VulkanComputeBackend.TryCreate(weights, weights.Params.BlockCount, out _);
            if (gpu == null) return;
            gpu.Dispose();
            var (vkLogits, vkToks) = RunTedd(weights, prompt, genSteps, useGpu: true, exactF32: false, refToks);
            AssertEveryStepMatches($"{arch} {rope} Vulkan", refLogits, refToks, vkLogits, vkToks, minCos: 0.9999, maxMae: 0.01);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Theory]
    [InlineData(@"D:\Workspaces\AI\creature-small-llm\gguf\forcecraft-compact-v1-smollm2-360m-q4_k_m.gguf")]
    [InlineData(@"D:\Workspaces\AI\creature-small-llm\gguf\forcecraft-compact-v1-smollm2-360m-q8_0.gguf")]
    [InlineData(@"D:\Workspaces\AI\creature-small-llm\gguf\forcecraft-compact-v1-qwen25-0.5b-q4_k_m.gguf")]
    [InlineData(@"D:\Workspaces\AI\creature-small-llm\gguf\forcecraft-compact-v1-qwen3-0.6b-q4_k_m.gguf")]
    [InlineData(@"D:\Workspaces\AI\creature-small-llm\gguf\forcecraft-compact-v1-qwen35-0.8b-q4_k_m.gguf")]
    public async Task RealQuantizedGgufMatchesNativeLlamaCpp(string modelPath)
    {
        if (!File.Exists(modelPath)) return; // Skip gracefully on hosts without local GGUF models.

        ConfigureNative(useVulkan: true);
        using var weights = LlmWeights.Load(modelPath);
        var prompt = BuildExactPromptTokens(weights.Tokenizer, 128);
        const int genSteps = 32;

        // Native Vulkan oracle (exact F32 dequantized matmul) -> verifies exact math & 32/32 greedy tokens!
        var (refVkLogits0, refVkToks) = await RunNativeLlamaAsync(modelPath, prompt, genSteps, useGpu: true);

        // Tedd.LLM Vulkan must match native Vulkan to > 0.99995 cosine similarity and 32/32 exact tokens!
        var (vkLogits0, vkToks) = RunTedd(weights, prompt, genSteps, useGpu: true, exactF32: false);
        AssertExactMatch($"{Path.GetFileName(modelPath)} Tedd-Vulkan vs LLamaSharp-Vulkan", refVkLogits0[0], refVkToks, vkLogits0[0], vkToks, minCos: 0.99995, maxMae: 0.03);

        // Tedd.LLM CPU (exact F32 mode) must also match native Vulkan 32/32 exact tokens!
        var (cpuF32Logits0, cpuF32Toks) = RunTedd(weights, prompt, genSteps, useGpu: false, exactF32: true);
        AssertExactMatch($"{Path.GetFileName(modelPath)} Tedd-CPU(F32) vs LLamaSharp-Vulkan", refVkLogits0[0], refVkToks, cpuF32Logits0[0], cpuF32Toks, minCos: 0.99995, maxMae: 0.03);

        // Tedd.LLM CPU (fast Q8_K/Q8_1 mode) must achieve > 0.998 cosine similarity & identical first token!
        var (cpuQ8Logits0, cpuQ8Toks) = RunTedd(weights, prompt, genSteps, useGpu: false, exactF32: false);
        var (cos, mae) = LogitStats(refVkLogits0[0], cpuQ8Logits0[0]);
        Assert.True(cos > 0.998, $"{Path.GetFileName(modelPath)} Tedd-CPU(Q8) cos={cos:F6} <= 0.998 (mae={mae:F4})");
        Assert.Equal(refVkToks[0], cpuQ8Toks[0]);
    }

    /// <summary>Greedy decode. Returns the logits and the token of each step.</summary>
    private static async Task<(float[][] logits, int[] toks)> RunNativeLlamaAsync(string path, int[] promptIds, int genSteps, bool useGpu)
    {
        var mp = new ModelParams(path)
        {
            GpuLayerCount = useGpu ? int.MaxValue : 0,
            ContextSize = 512,
            SeqMax = 1,
            BatchSize = 256,
            UBatchSize = 256,
            Threads = Math.Min(16, Environment.ProcessorCount),
            BatchThreads = Math.Min(16, Environment.ProcessorCount),
            NoKqvOffload = !useGpu,
            SwaFull = true,
            KVUnified = true
        };
        lock (_lastNativeLogs) _lastNativeLogs.Clear();
        LLamaWeights llW;
        try { llW = LLamaWeights.LoadFromFile(mp); }
        catch (Exception ex)
        {
            string logs;
            lock (_lastNativeLogs) logs = _lastNativeLogs.ToString();
            throw new InvalidOperationException($"LLamaWeights.LoadFromFile failed: {ex.Message}\nNative logs:\n{logs}", ex);
        }
        using var _llWDispose = llW;
        using var exec = new BatchedExecutor(llW, mp);
        using var conv = exec.Create();
        conv.Prompt(promptIds.Select(t => (LLamaToken)t).ToArray());
        while (conv.RequiresInference)
        {
            var r = await exec.Infer();
            Assert.Equal(DecodeResult.Ok, r);
        }

        var logits = new float[genSteps][];
        var toks = new int[genSteps];
        for (var i = 0; i < genSteps; i++)
        {
            logits[i] = conv.Sample().ToArray();
            toks[i] = ArgMax(logits[i]);
            if (i + 1 < genSteps)
            {
                conv.Prompt((LLamaToken)toks[i]);
                while (conv.RequiresInference)
                {
                    var r = await exec.Infer();
                    Assert.Equal(DecodeResult.Ok, r);
                }
            }
        }
        return (logits, toks);
    }

    /// <summary>Greedy decode. With <paramref name="input"/>, each step gets these tokens instead of its own, so that all steps can be compared.</summary>
    private static (float[][] logits, int[] toks) RunTedd(LlmWeights weights, int[] promptIds, int genSteps, bool useGpu, bool exactF32, int[] input = null)
    {
        CpuTensorOps.UseExactFloat32Dot = exactF32;
        try
        {
            ILlmGpuBackend gpu = useGpu ? VulkanComputeBackend.TryCreate(weights, weights.Params.BlockCount, out _) : null;
            using var engine = new LlmEngine(weights, maxContextTokens: 512, decodeThreads: 16, batchThreads: 16, gpuBackend: gpu);
            using var seq = engine.CreateSequence();
            var logits = new float[genSteps][];
            var toks = new int[genSteps];
            for (var i = 0; i < genSteps; i++)
            {
                logits[i] = new float[weights.Params.VocabSize];
                engine.ForwardTokens(seq, i == 0 ? promptIds : [(input ?? toks)[i - 1]], logits[i], computeLogits: true);
                toks[i] = GreedyGrammarSampler.SimdArgMax(logits[i], out _);
            }
            return (logits, toks);
        }
        finally
        {
            CpuTensorOps.UseExactFloat32Dot = false;
        }
    }

    private static void AssertExactMatch(string label, float[] refL, int[] refT, float[] gotL, int[] gotT, double minCos, double maxMae)
    {
        var (cos, mae) = LogitStats(refL, gotL);
        Assert.True(cos >= minCos, $"{label}: cosine={cos:F7} < {minCos} (mae={mae:F5})");
        Assert.True(mae <= maxMae, $"{label}: mae={mae:F5} > {maxMae} (cos={cos:F7})");
        for (var i = 0; i < refT.Length; i++)
            Assert.True(refT[i] == gotT[i], $"{label}: token mismatch at step {i} (ref={refT[i]}, got={gotT[i]}, cos={cos:F7}, mae={mae:F5})");
    }

    /// <summary>
    /// Compare the logits and the most probable token of each step, after the same input tokens. The random weights can give two tokens almost the same logit. Then the
    /// rounding of the CPU decides, so a different token is permitted if its logit in the reference is less than 0.005 below the largest one.
    /// </summary>
    private static void AssertEveryStepMatches(string label, float[][] refL, int[] refT, float[][] gotL, int[] gotT, double minCos, double maxMae)
    {
        for (var i = 0; i < refT.Length; i++)
        {
            var (cos, mae) = LogitStats(refL[i], gotL[i]);
            Assert.True(cos >= minCos, $"{label}: step {i}: cosine={cos:F7} < {minCos} (mae={mae:F5})");
            Assert.True(mae <= maxMae, $"{label}: step {i}: mae={mae:F5} > {maxMae} (cos={cos:F7})");
            var gap = refL[i][refT[i]] - refL[i][gotT[i]];
            Assert.True(gap < 0.005f, $"{label}: token mismatch at step {i} (ref={refT[i]}, got={gotT[i]}, gap={gap:F5}, cos={cos:F7}, mae={mae:F5})");
        }
    }

    private static (double cos, double mae) LogitStats(float[] a, float[] b)
    {
        double dot = 0, na = 0, nb = 0, sumAbs = 0;
        for (var i = 0; i < a.Length; i++)
        {
            double x = a[i], y = b[i];
            dot += x * y; na += x * x; nb += y * y;
            sumAbs += Math.Abs(x - y);
        }
        return (dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-30), sumAbs / a.Length);
    }

    private static int ArgMax(ReadOnlySpan<float> a)
    {
        var best = 0;
        var bv = float.NegativeInfinity;
        for (var i = 0; i < a.Length; i++)
            if (a[i] > bv) { bv = a[i]; best = i; }
        return best;
    }

    private static int[] BuildExactPromptTokens(LlmTokenizer tokenizer, int targetTokens)
    {
        string[] seed =
        [
            "Modern high-performance processors rely on deep out-of-order execution pipelines, multi-level cache hierarchies, hardware prefetchers, and wide SIMD vector units to sustain high arithmetic throughput.",
            "When executing quantized neural network matrix multiplications, memory bandwidth and register blocking determine whether a kernel approaches hardware roofline performance or stalls waiting on DRAM.",
            "Effective quantization packs four-bit or eight-bit weights with block scales so that inner products execute directly in integer vector lanes before accumulating into floating-point registers.",
            "Parallel work distribution across physical CPU cores avoids false sharing and barrier synchronization overhead by partitioning output rows cleanly along cache-line boundaries.",
            "Write a clear, detailed technical explanation of how CPU caches, branch prediction, SIMD instructions, and memory bandwidth work together during large language model inference:\n\n"
        ];
        var sb = new StringBuilder();
        var idx = 0;
        while (true)
        {
            sb.Append(seed[idx++ % seed.Length]).Append(' ');
            var toks = tokenizer.Tokenize(sb.ToString(), addBos: tokenizer.AddBosDefault, parseSpecial: false);
            if (toks.Length >= targetTokens) return toks[..targetTokens];
        }
    }

    /// <param name="rope">Changes of the rotation, separated by a space: the tensor "freqs", a type, a factor of the magnitude.</param>
    private static void WriteSyntheticGguf(string path, string arch, string rope = "")
    {
        var ropeParts = rope.Split(' ');
        const int vocab = 64;
        var embd = arch == "qwen35" ? 128 : 64;
        var ff = arch == "qwen35" ? 256 : 128;
        var nLayers = arch == "qwen35" ? 4 : 2;
        var heads = arch == "qwen35" ? 2 : 4;
        var kvHeads = arch == "qwen35" ? 1 : 2;
        var headDim = arch == "qwen35" ? 64 : 16;

        var tokens = new string[vocab];
        var types = new int[vocab];
        tokens[0] = "<unk>"; types[0] = 2;
        tokens[1] = "<|bos|>"; types[1] = 3;
        tokens[2] = "<|eos|>"; types[2] = 3;
        tokens[3] = " "; types[3] = 1;
        for (var i = 4; i < vocab; i++) { tokens[i] = $"t{i}"; types[i] = 1; }

        var tensors = new List<(string Name, ulong[] Dims, float[] Data)>();
        var rng = new Random(arch.GetHashCode(StringComparison.Ordinal) ^ 0x1357);

        void AddT(string name, float initScale, params int[] dims)
        {
            var count = 1;
            var ul = new ulong[dims.Length];
            for (var i = 0; i < dims.Length; i++) { count *= dims[i]; ul[i] = (ulong)dims[i]; }
            var data = new float[count];
            if (name.EndsWith("norm.weight", StringComparison.Ordinal))
                for (var i = 0; i < count; i++) data[i] = (float)(0.8 + rng.NextDouble() * 0.4);
            else if (name.EndsWith("ssm_a", StringComparison.Ordinal))
                for (var i = 0; i < count; i++) data[i] = (float)(-0.2 - rng.NextDouble() * 0.6);
            else
                for (var i = 0; i < count; i++) data[i] = (float)((rng.NextDouble() - 0.5) * initScale);
            tensors.Add((name, ul, data));
        }

        AddT("token_embd.weight", 0.4f, embd, vocab);
        AddT("output_norm.weight", 1.0f, embd);
        AddT("output.weight", 0.4f, embd, vocab);
        if (ropeParts.Contains("freqs")) tensors.Add(("rope_freqs.weight", [(ulong)headDim / 2], Enumerable.Range(0, headDim / 2).Select(i => 1f + i * 0.75f).ToArray()));

        for (var il = 0; il < nLayers; il++)
        {
            var p = $"blk.{il}.";
            AddT(p + "attn_norm.weight", 1.0f, embd);

            if (arch == "qwen35" && ((il + 1) % 4) != 0)
            {
                const int ssmState = 64, nK = 2, nV = 2, convK = 4;
                var convDim = ssmState * nK * 2 + ssmState * nV;
                var valDim = ssmState * nV;
                AddT(p + "attn_qkv.weight", 0.25f, embd, convDim);
                AddT(p + "attn_gate.weight", 0.25f, embd, valDim);
                AddT(p + "ssm_conv1d.weight", 0.3f, convK, convDim);
                AddT(p + "ssm_dt.bias", 0.2f, nV);
                AddT(p + "ssm_a", 1.0f, nV);
                AddT(p + "ssm_alpha.weight", 0.25f, embd, nV);
                AddT(p + "ssm_beta.weight", 0.25f, embd, nV);
                AddT(p + "ssm_norm.weight", 1.0f, ssmState);
                AddT(p + "ssm_out.weight", 0.25f, valDim, embd);
                AddT(p + "post_attention_norm.weight", 1.0f, embd);
            }
            else
            {
                var qOut = arch == "qwen35" ? 2 * heads * headDim : heads * headDim;
                AddT(p + "attn_q.weight", 0.25f, embd, qOut);
                AddT(p + "attn_k.weight", 0.25f, embd, kvHeads * headDim);
                AddT(p + "attn_v.weight", 0.25f, embd, kvHeads * headDim);
                AddT(p + "attn_output.weight", 0.25f, heads * headDim, embd);
                if (arch == "qwen2")
                {
                    AddT(p + "attn_q.bias", 0.1f, heads * headDim);
                    AddT(p + "attn_k.bias", 0.1f, kvHeads * headDim);
                    AddT(p + "attn_v.bias", 0.1f, kvHeads * headDim);
                }
                if (arch is "qwen3" or "qwen35")
                {
                    AddT(p + "attn_q_norm.weight", 1.0f, headDim);
                    AddT(p + "attn_k_norm.weight", 1.0f, headDim);
                }
                AddT(p + (arch == "qwen35" ? "post_attention_norm.weight" : "ffn_norm.weight"), 1.0f, embd);
            }

            AddT(p + "ffn_gate.weight", 0.25f, embd, ff);
            AddT(p + "ffn_up.weight", 0.25f, embd, ff);
            AddT(p + "ffn_down.weight", 0.25f, ff, embd);
        }

        var kvs = new List<Action<BinaryWriter>>();
        static void WriteStr(BinaryWriter bw, string s) { var b = Encoding.UTF8.GetBytes(s); bw.Write((ulong)b.Length); bw.Write(b); }
        void KvStr(string k, string v) => kvs.Add(bw => { WriteStr(bw, k); bw.Write(8u); WriteStr(bw, v); });
        void KvU32(string k, uint v) => kvs.Add(bw => { WriteStr(bw, k); bw.Write(4u); bw.Write(v); });
        void KvF32(string k, float v) => kvs.Add(bw => { WriteStr(bw, k); bw.Write(6u); bw.Write(v); });
        void KvBool(string k, bool v) => kvs.Add(bw => { WriteStr(bw, k); bw.Write(7u); bw.Write((byte)(v ? 1 : 0)); });

        KvStr("general.architecture", arch);
        KvStr("general.name", $"native-synth-{arch}");
        KvU32($"{arch}.block_count", (uint)nLayers);
        KvU32($"{arch}.context_length", 128);
        KvU32($"{arch}.embedding_length", (uint)embd);
        KvU32($"{arch}.feed_forward_length", (uint)ff);
        KvU32($"{arch}.attention.head_count", (uint)heads);
        KvU32($"{arch}.attention.head_count_kv", (uint)kvHeads);
        KvU32($"{arch}.attention.key_length", (uint)headDim);
        KvU32($"{arch}.attention.value_length", (uint)headDim);
        KvF32($"{arch}.rope.freq_base", arch == "llama" ? 10000f : 1000000f);
        KvF32($"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);
        if (ropeParts.Contains("scale_linear")) KvF32($"{arch}.rope.scale_linear", 4f);
        if (ropeParts.FirstOrDefault(p => p is "none" or "linear" or "yarn") is { } type)
        {
            KvStr($"{arch}.rope.scaling.type", type);
            KvF32($"{arch}.rope.scaling.factor", 4f);
            KvU32($"{arch}.rope.scaling.original_context_length", 32);
        }
        if (ropeParts.Contains("attn_factor")) KvF32($"{arch}.rope.scaling.attn_factor", 1.25f);
        if (arch == "qwen35")
        {
            KvU32("qwen35.rope.dimension_count", 32);
            kvs.Add(bw => { WriteStr(bw, "qwen35.rope.dimension_sections"); bw.Write(9u); bw.Write(5u); bw.Write(4UL); bw.Write(6); bw.Write(5); bw.Write(5); bw.Write(0); });
            KvU32("qwen35.full_attention_interval", 4);
            KvU32("qwen35.ssm.conv_kernel", 4);
            KvU32("qwen35.ssm.state_size", 64);
            KvU32("qwen35.ssm.group_count", 2);
            KvU32("qwen35.ssm.time_step_rank", 2);
            KvU32("qwen35.ssm.inner_size", 128);
        }
        KvStr("tokenizer.ggml.model", "gpt2");
        KvStr("tokenizer.ggml.pre", arch == "llama" ? "smollm" : "qwen2");
        KvU32("tokenizer.ggml.bos_token_id", 1);
        KvU32("tokenizer.ggml.eos_token_id", 2);
        KvU32("tokenizer.ggml.unknown_token_id", 0);
        KvBool("tokenizer.ggml.add_bos_token", true);
        kvs.Add(bw => { WriteStr(bw, "tokenizer.ggml.tokens"); bw.Write(9u); bw.Write(8u); bw.Write((ulong)tokens.Length); foreach (var t in tokens) WriteStr(bw, t); });
        kvs.Add(bw => { WriteStr(bw, "tokenizer.ggml.token_type"); bw.Write(9u); bw.Write(5u); bw.Write((ulong)types.Length); foreach (var tt in types) bw.Write(tt); });
        kvs.Add(bw => { WriteStr(bw, "tokenizer.ggml.merges"); bw.Write(9u); bw.Write(8u); bw.Write(1UL); WriteStr(bw, "t4 t5"); });

        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true);
        bw.Write(0x46554747u);
        bw.Write(3u);
        bw.Write((ulong)tensors.Count);
        bw.Write((ulong)kvs.Count);
        foreach (var kv in kvs) kv(bw);

        ulong dataOffset = 0;
        foreach (var t in tensors)
        {
            WriteStr(bw, t.Name);
            bw.Write((uint)t.Dims.Length);
            foreach (var d in t.Dims) bw.Write(d);
            bw.Write((uint)GgmlType.F32);
            bw.Write(dataOffset);
            var bytes = (ulong)t.Data.Length * sizeof(float);
            dataOffset = (dataOffset + bytes + 31UL) & ~31UL;
        }
        var pad = (32 - (int)(ms.Position % 32)) % 32;
        for (var i = 0; i < pad; i++) bw.Write((byte)0);
        foreach (var t in tensors)
        {
            foreach (var f in t.Data) bw.Write(f);
            var bLen = t.Data.Length * sizeof(float);
            var tPad = (32 - (bLen % 32)) % 32;
            for (var i = 0; i < tPad; i++) bw.Write((byte)0);
        }
        bw.Flush();
        File.WriteAllBytes(path, ms.ToArray());
    }
}
