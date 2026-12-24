// Purpose: synthetic GGUF models for tests, also linked into the CLI test project.
// Responsibilities: random weights of every GGML type, and small random models of every supported architecture.
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;

namespace Tedd.LLM.Tests;

/// <summary>Random but valid weight rows for every GGML type that the CPU decode supports.</summary>
internal static class SyntheticWeights
{
    public static readonly GgmlType[] AllTypes =
    [
        GgmlType.F32, GgmlType.F16, GgmlType.BF16, GgmlType.Q4_0, GgmlType.Q4_1, GgmlType.Q5_0, GgmlType.Q5_1, GgmlType.Q8_0,
        GgmlType.Q2_K, GgmlType.Q3_K, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K, GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.IQ3_S, GgmlType.IQ3_XXS,
        GgmlType.IQ2_S, GgmlType.IQ2_XS, GgmlType.IQ2_XXS
    ];

    /// <summary>Rows with values of about [-magnitude, magnitude]: random quants and block scales that match the integer range of the type.</summary>
    public static byte[] RandomRows(GgmlType type, int rows, int k, float magnitude, Random rng)
    {
        var raw = new byte[rows * (int)GgmlTypeInfo.RowBytes(type, k)];
        rng.NextBytes(raw);
        // Offset of the block scale, offset of the minimum (-1: none), integer range of the scaled quants, integer range of the scaled minimum.
        var (scaleAt, minAt, range, minRange) = type switch
        {
            GgmlType.Q4_0 => (0, -1, 8, 0),
            GgmlType.Q4_1 => (0, 2, 15, 1),
            GgmlType.Q5_0 => (0, -1, 16, 0),
            GgmlType.Q5_1 => (0, 2, 31, 1),
            GgmlType.Q8_0 => (0, -1, 127, 0),
            GgmlType.Q2_K => (80, 82, 15 * 3, 15),
            GgmlType.Q3_K => (108, -1, 32 * 4, 0),
            GgmlType.Q4_K => (0, 2, 63 * 15, 63),
            GgmlType.Q5_K => (0, 2, 63 * 31, 63),
            GgmlType.Q6_K => (208, -1, 128 * 32, 0),
            GgmlType.IQ4_NL => (0, -1, 127, 0),
            GgmlType.IQ4_XS => (0, -1, 32 * 127, 0),
            GgmlType.IQ3_S => (0, -1, 31 * 15, 0),
            GgmlType.IQ3_XXS => (0, -1, 31 * 31 / 2, 0),
            GgmlType.IQ2_S or GgmlType.IQ2_XS or GgmlType.IQ2_XXS => (0, -1, 31 * 43 / 8, 0),
            _ => (-1, -1, 1, 1)
        };
        float Scale() => magnitude * (float)(0.5 + rng.NextDouble());
        for (var o = 0; o < raw.Length; o += GgmlTypeInfo.TypeSize(type))
        {
            var at = raw.AsSpan(o);
            var value = magnitude * (float)(rng.NextDouble() * 2 - 1);
            if (type == GgmlType.F32) BinaryPrimitives.WriteSingleLittleEndian(at, value);
            else if (type == GgmlType.F16) BinaryPrimitives.WriteUInt16LittleEndian(at, GgmlQuant.Fp32ToFp16(value));
            else if (type == GgmlType.BF16) BinaryPrimitives.WriteUInt16LittleEndian(at, (ushort)(BitConverter.SingleToInt32Bits(value) >> 16));
            if (scaleAt >= 0) BinaryPrimitives.WriteUInt16LittleEndian(at[scaleAt..], GgmlQuant.Fp32ToFp16(2 * Scale() / range));
            // The K types subtract the minimum, Q4_1 and Q5_1 add it.
            if (minAt >= 0) BinaryPrimitives.WriteUInt16LittleEndian(at[minAt..], GgmlQuant.Fp32ToFp16((minRange == 1 ? -1 : 1) * Scale() / minRange));
        }
        return raw;
    }
}

public sealed partial class ArchitectureAndVulkanParityTests
{
    /// <summary>The token that starts a turn in the vocabulary of the synthetic models (ChatML).</summary>
    internal const int TurnToken = 30;

    /// <summary>
    /// Write a random model. With a <paramref name="matrixType"/> other than F32, the model is wide enough for 256-column blocks, and every matrix with such rows
    /// has random blocks of that type.
    /// </summary>
    /// <param name="arch">
    /// The architecture. "qwen35" has 2 K heads and 4 V heads in each DeltaNet, and "qwen35-equal" has 4 of both, as Qwen3.5-0.8B. The two use different kernels.
    /// With "-mtp" at the end, a block for multi-token prediction follows. All other weights are the same. With "-joined" at the end, the matrices of the DeltaNet with the same
    /// input are joined in pairs, as in the files of newer converters. The weights are the same if all matrices are FP32.
    /// </param>
    /// <param name="repeats">Repeats the layer pattern. With 1, the only attention layer of qwen35 and lfm2 is the last layer.</param>
    /// <param name="vocab">Number of tokens. The names of the tokens from 30 are "t" and their number.</param>
    /// <param name="metadata">More metadata: strings, floats and booleans. The keys must not be in the model already.</param>
    internal static void WriteSyntheticArchitectureGguf(string path, string arch, GgmlType matrixType = GgmlType.F32, int repeats = 1, int vocab = 64,
        (string Key, object Value)[] metadata = null, (string Name, int Count)? extraTensor = null)
    {
        var joined = arch.EndsWith("-joined", StringComparison.Ordinal);
        if (joined) arch = arch[..^7];
        var nextn = arch.EndsWith("-mtp", StringComparison.Ordinal) ? 1 : 0;
        if (nextn > 0) arch = arch[..^4];
        var ssmKeyHeads = arch == "qwen35-equal" ? 4 : 2;
        if (arch == "qwen35-equal") arch = "qwen35";
        var wide = matrixType != GgmlType.F32;
        var embd = wide ? 256 : arch == "qwen35" ? 128 : 64;
        var ff = wide ? 512 : arch == "qwen35" ? 256 : 128;
        if (repeats != 1 && arch == "gemma4") throw new ArgumentException("The shared KV layers of gemma4 have a fixed pattern.", nameof(repeats));
        var isDraft = arch == "gemma4-assistant"; // The draft model for "gemma4" with the same matrixType and vocab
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
        tokens[TurnToken] = "<|im_start|>"; types[TurnToken] = 3;

        var tensors = new List<(string Name, ulong[] Dims, float[] Data)>();
        // string.GetHashCode is random for each process; a stable seed gives the same model in each test run.
        var rng = new Random(arch.Aggregate(17, (hash, c) => unchecked(hash * 31 + c)) ^ 0x5A5A);
        var modelRng = rng;

        void AddT(string name, float initScale, params int[] dims)
        {
            var count = 1;
            var ul = new ulong[dims.Length];
            for (var i = 0; i < dims.Length; i++) { count *= dims[i]; ul[i] = (ulong)dims[i]; }
            var data = new float[count];
            if (name.EndsWith("norm.weight", StringComparison.Ordinal))
                for (var i = 0; i < count; i++) data[i] = (float)(0.8 + rng.NextDouble() * 0.4);
            else if (name == "rope_freqs.weight")
                for (var i = 0; i < count; i++) data[i] = 1f + i;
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
        if (extraTensor is { } extra) AddT(extra.Name, 1.0f, extra.Count);

        if (isDraft)
        {
            AddT("nextn.pre_projection.weight", 0.2f, 2 * embd, embd);
            AddT("nextn.post_projection.weight", 0.2f, embd, embd);
            AddT("rope_freqs.weight", 1.0f, headDim / 2);
        }

        if (arch == "gemma4")
        {
            const int pleDim = 16;
            AddT("per_layer_token_embd.weight", 0.2f, nLayers * pleDim, vocab);
            AddT("per_layer_model_proj.weight", 0.2f, embd, nLayers * pleDim);
            AddT("per_layer_proj_norm.weight", 1.0f, pleDim);
        }

        for (var il = 0; il < nLayers + nextn; il++)
        {
            var p = $"blk.{il}.";
            if (il == nLayers) rng = new Random(11);
            AddT(p + "attn_norm.weight", 1.0f, embd);

            if (arch == "qwen35" && ((il + 1) % 4) != 0 && il < nLayers)
            {
                const int ssmState = 64, nV = 4, convK = 4;
                var convDim = ssmState * ssmKeyHeads * 2 + ssmState * nV;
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
                var isGemmaShared = isDraft || (arch == "gemma4" && il >= 2);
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
                if (arch is "qwen3" or "qwen35" or "gemma4" || isDraft)
                {
                    AddT(p + "attn_q_norm.weight", 1.0f, headDim);
                    if (!isGemmaShared) AddT(p + "attn_k_norm.weight", 1.0f, headDim);
                }
                if (arch == "gemma4" || isDraft)
                {
                    AddT(p + "post_attention_norm.weight", 1.0f, embd);
                    AddT(p + "ffn_norm.weight", 1.0f, embd);
                    AddT(p + "post_ffw_norm.weight", 1.0f, embd);
                    if (!isDraft)
                    {
                        AddT(p + "inp_gate.weight", 0.2f, embd, 16);
                        AddT(p + "proj.weight", 0.2f, 16, embd);
                        AddT(p + "post_norm.weight", 1.0f, embd);
                    }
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
            if (il < nLayers) continue;
            AddT(p + "nextn.eh_proj.weight", 0.2f, 2 * embd, embd);
            AddT(p + "nextn.enorm.weight", 1.0f, embd);
            AddT(p + "nextn.hnorm.weight", 1.0f, embd);
            AddT(p + "nextn.shared_head_norm.weight", 1.0f, embd);
        }
        rng = modelRng;
        for (var il = 0; joined && il < nLayers; il++)
        {
            Join($"blk.{il}.attn_qkv_gate.weight", $"blk.{il}.attn_qkv.weight", $"blk.{il}.attn_gate.weight");
            Join($"blk.{il}.ssm_beta_alpha.weight", $"blk.{il}.ssm_beta.weight", $"blk.{il}.ssm_alpha.weight");
        }
        void Join(string name, string first, string second)
        {
            var (a, b) = (tensors.FindIndex(t => t.Name == first), tensors.FindIndex(t => t.Name == second));
            if (a < 0) return;
            tensors[a] = (name, [tensors[a].Dims[0], tensors[a].Dims[1] + tensors[b].Dims[1]], [.. tensors[a].Data, .. tensors[b].Data]);
            tensors.RemoveAt(b);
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
        KvU32($"{arch}.block_count", (uint)(nLayers + nextn));
        if (nextn > 0) KvU32($"{arch}.nextn_predict_layers", (uint)nextn);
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
            KvU32("qwen35.ssm.group_count", (uint)ssmKeyHeads);
            KvU32("qwen35.ssm.time_step_rank", 4);
            KvU32("qwen35.ssm.inner_size", 256);
        }
        else if (arch == "lfm2")
        {
            KvU32("lfm2.shortconv.l_cache", 3);
        }
        else if (isDraft)
        {
            KvU32($"{arch}.attention.sliding_window", 4);
            KvBoolArr($"{arch}.attention.sliding_window_pattern", [true, false]);
        }
        else if (arch == "gemma4")
        {
            KvU32("gemma4.attention.sliding_window", 4);
            KvBoolArr("gemma4.attention.sliding_window_pattern", [true, false, true, false]);
            KvU32("gemma4.attention.shared_kv_layers", 2);
            KvU32("gemma4.embedding_length_per_layer_input", 16);
            KvF32("gemma4.final_logit_softcapping", 30f);
        }

        foreach (var (key, value) in metadata ?? [])
        {
            if (value is string text) KvStr(key, text);
            else if (value is bool flag) KvBool(key, flag);
            else KvF32(key, (float)value);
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
