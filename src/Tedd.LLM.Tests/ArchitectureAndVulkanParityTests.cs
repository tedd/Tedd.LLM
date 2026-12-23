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

public sealed class ArchitectureAndVulkanParityTests
{
    [Theory]
    [InlineData("llama")]
    [InlineData("qwen2")]
    [InlineData("qwen3")]
    [InlineData("qwen35")]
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

            using (var cpu = new LlmEngine(weights, maxContextTokens: 64, decodeThreads: 4, batchThreads: 4, gpuBackend: null))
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

    /// <summary>
    /// Write a random model. With a <paramref name="matrixType"/> other than F32, the model is wide enough for 256-column blocks, and every matrix with such rows
    /// has random blocks of that type.
    /// </summary>
    /// <param name="repeats">Repeats the layer pattern. With 1, the only attention layer of qwen35 and lfm2 is the last layer.</param>
    internal static void WriteSyntheticArchitectureGguf(string path, string arch, GgmlType matrixType = GgmlType.F32, int repeats = 1)
    {
        const int vocab = 64;
        var wide = matrixType != GgmlType.F32;
        var embd = wide ? 256 : arch == "qwen35" ? 128 : 64;
        var ff = wide ? 512 : arch == "qwen35" ? 256 : 128;
        if (repeats != 1 && arch == "gemma4") throw new ArgumentException("The shared KV layers of gemma4 have a fixed pattern.", nameof(repeats));
        var nLayers = (arch is "qwen35" or "gemma4" ? 4 : 2) * repeats;
        var heads = arch == "qwen35" && !wide ? 2 : 4;
        var kvHeads = arch == "qwen35" && !wide ? 1 : 2;
        var headDim = arch == "qwen35" || wide ? 64 : 16;
        GgmlType TypeOf(ulong[] dims) => wide && dims.Length == 2 && dims[0] % 256 == 0 ? matrixType : GgmlType.F32;

        var tokens = new string[vocab];
        var types = new int[vocab];
        tokens[0] = "<unk>"; types[0] = 2;
        tokens[1] = "<|bos|>"; types[1] = 3;
        tokens[2] = "<|eos|>"; types[2] = 3;
        tokens[3] = " "; types[3] = 1;
        for (var i = 4; i < vocab; i++)
        {
            tokens[i] = i < 30 ? ((char)('a' + (i - 4))).ToString() : $"t{i}";
            types[i] = 1;
        }

        var tensors = new List<(string Name, ulong[] Dims, float[] Data)>();
        // string.GetHashCode is random for each process; a stable seed gives the same model in each test run.
        var rng = new Random(arch.Aggregate(17, (hash, c) => unchecked(hash * 31 + c)) ^ 0x5A5A);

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
            else if (name.EndsWith("layer_output_scale.weight", StringComparison.Ordinal))
                for (var i = 0; i < count; i++) data[i] = 0.9f;
            else
                for (var i = 0; i < count; i++) data[i] = (float)((rng.NextDouble() - 0.5) * initScale);
            tensors.Add((name, ul, data));
        }

        AddT("token_embd.weight", 0.3f, embd, vocab);
        AddT("output_norm.weight", 1.0f, embd);

        if (arch == "gemma4")
        {
            const int pleDim = 16;
            AddT("per_layer_token_embd.weight", 0.2f, nLayers * pleDim, vocab);
            AddT("per_layer_model_proj.weight", 0.2f, embd, nLayers * pleDim);
            AddT("per_layer_proj_norm.weight", 1.0f, pleDim);
        }

        for (var il = 0; il < nLayers; il++)
        {
            var p = $"blk.{il}.";
            AddT(p + "attn_norm.weight", 1.0f, embd);

            if (arch == "qwen35" && ((il + 1) % 4) != 0)
            {
                const int ssmState = 64, nK = 2, nV = 4, convK = 4;
                var convDim = ssmState * nK * 2 + ssmState * nV;
                var valDim = ssmState * nV;
                AddT(p + "attn_qkv.weight", 0.2f, embd, convDim);
                AddT(p + "attn_gate.weight", 0.2f, embd, valDim);
                AddT(p + "ssm_conv1d.weight", 0.3f, convK, convDim);
                AddT(p + "ssm_dt.bias", 0.2f, nV);
                AddT(p + "ssm_a", 1.0f, nV);
                AddT(p + "ssm_alpha.weight", 0.2f, embd, nV);
                AddT(p + "ssm_beta.weight", 0.2f, embd, nV);
                AddT(p + "ssm_norm.weight", 1.0f, ssmState);
                AddT(p + "ssm_out.weight", 0.2f, valDim, embd);
                AddT(p + "post_attention_norm.weight", 1.0f, embd);
            }
            else if (arch == "lfm2" && (il % 2 == 0))
            {
                AddT(p + "shortconv.in_proj.weight", 0.2f, embd, 3 * embd);
                AddT(p + "shortconv.conv.weight", 0.3f, 3, embd);
                AddT(p + "shortconv.out_proj.weight", 0.2f, embd, embd);
                AddT(p + "ffn_norm.weight", 1.0f, embd);
            }
            else
            {
                var qOut = arch == "qwen35" ? 2 * heads * headDim : heads * headDim;
                AddT(p + "attn_q.weight", 0.2f, embd, qOut);
                var isGemmaShared = arch == "gemma4" && il >= 2;
                if (!isGemmaShared)
                {
                    AddT(p + "attn_k.weight", 0.2f, embd, kvHeads * headDim);
                    AddT(p + "attn_v.weight", 0.2f, embd, kvHeads * headDim);
                }
                AddT(p + "attn_output.weight", 0.2f, heads * headDim, embd);

                if (arch == "qwen2")
                {
                    AddT(p + "attn_q.bias", 0.1f, heads * headDim);
                    AddT(p + "attn_k.bias", 0.1f, kvHeads * headDim);
                    AddT(p + "attn_v.bias", 0.1f, kvHeads * headDim);
                }
                if (arch is "qwen3" or "qwen35" or "gemma4")
                {
                    AddT(p + "attn_q_norm.weight", 1.0f, headDim);
                    if (!isGemmaShared) AddT(p + "attn_k_norm.weight", 1.0f, headDim);
                }
                if (arch == "gemma4")
                {
                    AddT(p + "post_attention_norm.weight", 1.0f, embd);
                    AddT(p + "ffn_norm.weight", 1.0f, embd);
                    AddT(p + "post_ffw_norm.weight", 1.0f, embd);
                    AddT(p + "inp_gate.weight", 0.2f, embd, 16);
                    AddT(p + "proj.weight", 0.2f, 16, embd);
                    AddT(p + "post_norm.weight", 1.0f, embd);
                    AddT(p + "layer_output_scale.weight", 1.0f, 1);
                }
                else if (arch == "qwen35")
                {
                    AddT(p + "post_attention_norm.weight", 1.0f, embd);
                }
                else
                {
                    AddT(p + "ffn_norm.weight", 1.0f, embd);
                }
            }

            AddT(p + "ffn_gate.weight", 0.2f, embd, ff);
            AddT(p + "ffn_up.weight", 0.2f, embd, ff);
            AddT(p + "ffn_down.weight", 0.2f, ff, embd);
        }

        // Build metadata list
        var kvs = new List<Action<BinaryWriter>>();
        static void WriteStr(BinaryWriter bw, string s) { var b = Encoding.UTF8.GetBytes(s); bw.Write((ulong)b.Length); bw.Write(b); }
        void KvStr(string k, string v) => kvs.Add(bw => { WriteStr(bw, k); bw.Write(8u); WriteStr(bw, v); });
        void KvU32(string k, uint v) => kvs.Add(bw => { WriteStr(bw, k); bw.Write(4u); bw.Write(v); });
        void KvF32(string k, float v) => kvs.Add(bw => { WriteStr(bw, k); bw.Write(6u); bw.Write(v); });
        void KvBool(string k, bool v) => kvs.Add(bw => { WriteStr(bw, k); bw.Write(7u); bw.Write((byte)(v ? 1 : 0)); });
        void KvU32Arr(string k, uint[] vals) => kvs.Add(bw => { WriteStr(bw, k); bw.Write(9u); bw.Write(4u); bw.Write((ulong)vals.Length); foreach (var v in vals) bw.Write(v); });
        void KvBoolArr(string k, bool[] vals) => kvs.Add(bw => { WriteStr(bw, k); bw.Write(9u); bw.Write(7u); bw.Write((ulong)vals.Length); foreach (var v in vals) bw.Write((byte)(v ? 1 : 0)); });

        KvStr("general.architecture", arch);
        KvStr("general.name", $"synth-{arch}");
        KvU32($"{arch}.block_count", (uint)nLayers);
        KvU32($"{arch}.context_length", 128);
        KvU32($"{arch}.embedding_length", (uint)embd);
        KvU32($"{arch}.feed_forward_length", (uint)ff);
        KvU32($"{arch}.attention.head_count", (uint)heads);
        if (arch == "lfm2")
            KvU32Arr($"{arch}.attention.head_count_kv", Enumerable.Range(0, nLayers).Select(il => il % 2 == 0 ? 0u : (uint)kvHeads).ToArray());
        else
            KvU32($"{arch}.attention.head_count_kv", (uint)kvHeads);
        KvU32($"{arch}.attention.key_length", (uint)headDim);
        KvU32($"{arch}.attention.value_length", (uint)headDim);
        KvF32($"{arch}.rope.freq_base", arch == "llama" ? 10000f : 1000000f);
        KvF32($"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);

        if (arch == "qwen35")
        {
            KvU32("qwen35.rope.dimension_count", 32);
            KvU32("qwen35.full_attention_interval", 4);
            KvU32("qwen35.ssm.conv_kernel", 4);
            KvU32("qwen35.ssm.state_size", 64);
            KvU32("qwen35.ssm.group_count", 2);
            KvU32("qwen35.ssm.time_step_rank", 4);
            KvU32("qwen35.ssm.inner_size", 256);
        }
        else if (arch == "lfm2")
        {
            KvU32("lfm2.shortconv.l_cache", 3);
        }
        else if (arch == "gemma4")
        {
            KvU32("gemma4.attention.sliding_window", 4);
            KvBoolArr("gemma4.attention.sliding_window_pattern", [true, false, true, false]);
            KvU32("gemma4.attention.shared_kv_layers", 2);
            KvU32("gemma4.embedding_length_per_layer_input", 16);
            KvF32("gemma4.final_logit_softcapping", 30f);
        }

        KvStr("tokenizer.ggml.model", "gpt2");
        KvStr("tokenizer.ggml.pre", arch == "llama" ? "smollm" : "qwen2");
        KvU32("tokenizer.ggml.bos_token_id", 1);
        KvU32("tokenizer.ggml.eos_token_id", 2);
        KvU32("tokenizer.ggml.unknown_token_id", 0);
        KvBool("tokenizer.ggml.add_bos_token", true);
        kvs.Add(bw => { WriteStr(bw, "tokenizer.ggml.tokens"); bw.Write(9u); bw.Write(8u); bw.Write((ulong)tokens.Length); foreach (var t in tokens) WriteStr(bw, t); });
        kvs.Add(bw => { WriteStr(bw, "tokenizer.ggml.token_type"); bw.Write(9u); bw.Write(5u); bw.Write((ulong)types.Length); foreach (var tt in types) bw.Write(tt); });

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
            var type = TypeOf(t.Dims);
            bw.Write((uint)type);
            bw.Write(dataOffset);
            var bytes = (ulong)(GgmlTypeInfo.RowBytes(type, (long)t.Dims[0]) * (t.Data.Length / (int)t.Dims[0]));
            dataOffset = (dataOffset + bytes + 31UL) & ~31UL;
        }
        var pad = (32 - (int)(ms.Position % 32)) % 32;
        for (var i = 0; i < pad; i++) bw.Write((byte)0);
        foreach (var t in tensors)
        {
            var type = TypeOf(t.Dims);
            var raw = type == GgmlType.F32
                ? MemoryMarshal.AsBytes(t.Data.AsSpan()).ToArray()
                : SyntheticWeights.RandomRows(type, (int)t.Dims[1], (int)t.Dims[0], 0.1f, rng);
            bw.Write(raw);
            var bLen = raw.Length;
            var tPad = (32 - (bLen % 32)) % 32;
            for (var i = 0; i < tPad; i++) bw.Write((byte)0);
        }
        bw.Flush();
        File.WriteAllBytes(path, ms.ToArray());
    }
}
