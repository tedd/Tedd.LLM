// Purpose: verify Tedd.LLM GGUF reader, GGML quantizers, tokenizer, GBNF grammar, SIMD greedy sampler, tensor kernels, engine state lifecycle, and SPIR-V 1.5 shader compilation.
// Responsibilities: provide deterministic GPU-independent unit coverage for every inference subsystem without requiring large downloaded GGUF files.
// Design intent: catches quantization, RoPE, SWA, Gated DeltaNet, GBNF, sampling, checkpointing, and GLSL regressions immediately across all target frameworks.
using System.Buffers.Binary;
using System.Text;
using Tedd.LLM.Gguf;
using Tedd.LLM.Grammar;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Tedd.LLM.Vulkan;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed unsafe class TeddLlmTests
{
    [Fact]
    public void GgmlQuantBlockSizesAndFp16RoundTripAreExact()
    {
        Assert.Equal((32, 18), (GgmlTypeInfo.BlockSize(GgmlType.Q4_0), GgmlTypeInfo.TypeSize(GgmlType.Q4_0)));
        Assert.Equal((32, 22), (GgmlTypeInfo.BlockSize(GgmlType.Q5_0), GgmlTypeInfo.TypeSize(GgmlType.Q5_0)));
        Assert.Equal((32, 34), (GgmlTypeInfo.BlockSize(GgmlType.Q8_0), GgmlTypeInfo.TypeSize(GgmlType.Q8_0)));
        Assert.Equal((256, 144), (GgmlTypeInfo.BlockSize(GgmlType.Q4_K), GgmlTypeInfo.TypeSize(GgmlType.Q4_K)));
        Assert.Equal((256, 176), (GgmlTypeInfo.BlockSize(GgmlType.Q5_K), GgmlTypeInfo.TypeSize(GgmlType.Q5_K)));
        Assert.Equal((256, 210), (GgmlTypeInfo.BlockSize(GgmlType.Q6_K), GgmlTypeInfo.TypeSize(GgmlType.Q6_K)));
        Assert.Equal(288L, GgmlTypeInfo.RowBytes(GgmlType.Q4_K, 512));

        float[] samples = [0f, -0f, 1f, -1f, 0.5f, 3.140625f, -42.5f, 65504f, 0.0001220703125f];
        foreach (var v in samples)
        {
            var h = GgmlQuant.Fp32ToFp16(v);
            var back = GgmlQuant.Fp16ToFp32(h);
            Assert.True(MathF.Abs(back - v) <= MathF.Max(1e-3f, MathF.Abs(v) * 1e-3f), $"FP16 mismatch for {v}: got {back}");
        }
    }

    [Theory]
    [InlineData(GgmlType.Q4_0)]
    [InlineData(GgmlType.Q5_0)]
    [InlineData(GgmlType.Q8_0)]
    [InlineData(GgmlType.Q4_K)]
    [InlineData(GgmlType.Q5_K)]
    [InlineData(GgmlType.Q6_K)]
    [InlineData(GgmlType.BF16)]
    [InlineData(GgmlType.F16)]
    [InlineData(GgmlType.F32)]
    public void SimdVecDotMatchesScalarDequantizedDot(GgmlType type)
    {
        const int n = 512;
        var rng = new Random((int)type * 97 + 13);
        var rowBytes = (int)GgmlTypeInfo.RowBytes(type, n);
        var raw = new byte[rowBytes];

        if (type == GgmlType.F32)
        {
            for (var i = 0; i < n; i++)
                BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(i * 4, 4), (float)(rng.NextDouble() * 2 - 1));
        }
        else if (type == GgmlType.F16)
        {
            for (var i = 0; i < n; i++)
                BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(i * 2, 2), GgmlQuant.Fp32ToFp16((float)(rng.NextDouble() * 2 - 1)));
        }
        else if (type == GgmlType.BF16)
        {
            for (var i = 0; i < n; i++)
            {
                var bits = BitConverter.SingleToUInt32Bits((float)(rng.NextDouble() * 2 - 1));
                BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(i * 2, 2), (ushort)(bits >> 16));
            }
        }
        else
        {
            rng.NextBytes(raw);
            var bs = GgmlTypeInfo.BlockSize(type);
            var ts = GgmlTypeInfo.TypeSize(type);
            var nb = n / bs;
            var dHalf = GgmlQuant.Fp32ToFp16(0.125f);
            var dminHalf = GgmlQuant.Fp32ToFp16(0.0625f);
            for (var b = 0; b < nb; b++)
            {
                var bo = b * ts;
                if (type is GgmlType.Q4_K or GgmlType.Q5_K)
                {
                    BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(bo, 2), dHalf);
                    BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(bo + 2, 2), dminHalf);
                }
                else if (type == GgmlType.Q6_K)
                {
                    BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(bo + 208, 2), dHalf);
                }
                else
                {
                    BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(bo, 2), dHalf);
                }
            }
        }

        var x = new float[n];
        for (var i = 0; i < n; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);

        var deq = new float[n];
        var q8_0 = new BlockQ8_0[n / 32];
        var q8_k = new BlockQ8_K[n / 256];

        float expected = 0f;
        float actual;
        fixed (byte* pRaw = raw)
        fixed (float* pX = x)
        fixed (float* pDeq = deq)
        fixed (BlockQ8_0* pQ80 = q8_0)
        fixed (BlockQ8_K* pQ8K = q8_k)
        {
            GgmlQuant.DequantizeRow(type, pRaw, pDeq, n);
            for (var i = 0; i < n; i++) expected += pDeq[i] * pX[i];

            GgmlQuant.QuantizeRowQ8_0(pX, pQ80, n);
            GgmlQuant.QuantizeRowQ8_K(pX, pQ8K, n);

            actual = GgmlQuant.VecDot(type, pRaw, pX, pQ80, pQ8K, n);
        }

        var tol = type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16
            ? 1e-3f
            : MathF.Max(0.25f, MathF.Abs(expected) * 0.03f);
        Assert.True(MathF.Abs(actual - expected) <= tol, $"{type}: actual={actual:F4}, expected={expected:F4}, tol={tol:F4}");
    }

    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(63)]
    [InlineData(64)]
    [InlineData(65)]
    [InlineData(129)]
    [InlineData(4099)]
    public void SimdArgMaxAndTopKMatchScalarOracleAcrossLengths(int length)
    {
        var rng = new Random(length * 37 + 11);
        var logits = new float[length];
        for (var i = 0; i < length; i++)
            logits[i] = (float)(rng.NextDouble() * 20.0 - 10.0);

        var expected = Enumerable.Range(0, length)
            .OrderByDescending(i => logits[i])
            .ThenBy(i => i)
            .ToArray();

        var argMax = GreedyGrammarSampler.SimdArgMax(logits, out var maxVal);
        Assert.Equal(expected[0], argMax);
        Assert.Equal(logits[expected[0]], maxVal);

        var topBuf = new TokenCandidate[GreedyGrammarSampler.TopKCandidateCount];
        var count = GreedyGrammarSampler.SimdTopK(logits, topBuf);
        var expectedCount = Math.Min(GreedyGrammarSampler.TopKCandidateCount, length);
        Assert.Equal(expectedCount, count);
        for (var i = 0; i < count; i++)
        {
            Assert.Equal(expected[i], topBuf[i].Id);
            Assert.Equal(logits[expected[i]], topBuf[i].Logit);
        }
    }

    [Fact]
    public void SimdTopKKeepsTheLowestIdsOfEqualLogits()
    {
        var rng = new Random(9);
        for (var round = 0; round < 200; round++)
        {
            var logits = Enumerable.Range(0, rng.Next(1, 400)).Select(_ => rng.Next(-6, 6) * 0.5f).ToArray();
            var topBuf = new TokenCandidate[rng.Next(1, 70)];
            var count = GreedyGrammarSampler.SimdTopK(logits, topBuf);
            var expected = Enumerable.Range(0, logits.Length).OrderByDescending(i => logits[i]).ThenBy(i => i).Take(topBuf.Length);
            Assert.Equal(expected, topBuf.Take(count).Select(c => c.Id));
        }
    }

    [Fact]
    public void SimdArgMaxBreaksTiesByLowestIdAndIgnoresNaN()
    {
        var logits = new float[128];
        Array.Fill(logits, -5f);
        logits[10] = float.NaN;
        logits[41] = 12.5f;
        logits[99] = 12.5f;
        logits[100] = float.NaN;

        var argMax = GreedyGrammarSampler.SimdArgMax(logits, out var maxVal);
        Assert.Equal(41, argMax);
        Assert.Equal(12.5f, maxVal);
    }

    [Fact]
    public void GbnfGrammarAcceptsValidStructuredJsonAndRejectsInvalidInputs()
    {
        const string gbnf = """
            root ::= "{" ws "\"action\":" ws ("\"move\"" | "\"wait\"") "," ws "\"x\":" ws number ("," ws "\"note\":" ws string)? "}" ws
            string ::= "\"" char* "\"" ws
            char ::= [^"\\\x00-\x1F\x7F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
            number ::= "-"? ("0" | [1-9] [0-9]{0,5}) ("." [0-9]{1,4})? ws
            ws ::= [ \t\n\r]{0,4}
            """;

        var grammar = GbnfGrammar.Parse(gbnf, "root");
        var state = grammar.CreateState();

        string[] valid =
        [
            """{"action":"wait","x":0}""",
            """{"action":"move","x":-12.5,"note":"Hello \"world\"!"}""",
            """{"action":"move","x":42,"note":"escaped \\ and \u003c"}"""
        ];

        foreach (var json in valid)
        {
            state.Reset();
            var bytes = Encoding.UTF8.GetBytes(json);
            Assert.True(state.CanAcceptUtf8(bytes), $"Expected grammar to accept: {json}");
            state.AcceptUtf8(bytes);
            Assert.True(state.CanTerminate, $"Expected grammar to terminate after: {json}");
        }

        state.Reset();
        state.AcceptUtf8(Encoding.UTF8.GetBytes("""{"action":"move","""));
        var cloned = state.Clone();
        Assert.True(cloned.CanAcceptUtf8(Encoding.UTF8.GetBytes("\"x\":3}")));
        Assert.False(cloned.CanAcceptUtf8(Encoding.UTF8.GetBytes("\"y\":3}")));
        Assert.False(state.CanTerminate);

        string[] invalid =
        [
            """{"action":"fly","x":1}""",
            """{"action":"move"}""",
            """{"action":"move","x":01}"""
        ];
        foreach (var bad in invalid)
        {
            state.Reset();
            Assert.False(state.CanAcceptUtf8(Encoding.UTF8.GetBytes(bad)), $"Expected grammar to reject: {bad}");
        }
    }

    [Fact]
    public void CpuTensorOpsMatchMathematicalDefinitionsForNormRopeConvAndDeltaNet()
    {
        float[] src = [3f, 4f, 0f, 0f];
        float[] w = [2f, 0.5f, 1f, 1f];
        float[] dst = new float[4];
        fixed (float* pS = src, pW = w, pD = dst)
        {
            CpuTensorOps.RmsNorm(pS, null, pD, 4, 0f);
            var rms = MathF.Sqrt((9f + 16f) / 4f);
            Assert.Equal(3f / rms, dst[0], precision: 5);
            Assert.Equal(4f / rms, dst[1], precision: 5);

            CpuTensorOps.RmsNorm(pS, pW, pD, 4, 0f);
            Assert.Equal(3f / rms * 2f, dst[0], precision: 5);
            Assert.Equal(4f / rms * 0.5f, dst[1], precision: 5);
        }

        float[] vNorm = [1f, 2f, 3f, 4f];
        float[] vNeox = [1f, 2f, 3f, 4f];
        fixed (float* pN = vNorm, pX = vNeox)
        {
            CpuTensorOps.ApplyRoPE(pN, 1, 4, 4, pos: 5, freqBase: 10000f, RopeMode.Normal, null);
            CpuTensorOps.ApplyRoPE(pX, 1, 4, 4, pos: 5, freqBase: 10000f, RopeMode.NeoX, null);
            Assert.Equal(30f, vNorm.Sum(a => a * a), precision: 4);
            Assert.Equal(30f, vNeox.Sum(a => a * a), precision: 4);
            Assert.NotEqual(vNorm[0], vNeox[0]);
        }

        float[] convState = new float[2 * 2];
        float[] convW = [1f, 2f, 3f, 0.5f, 1f, 2f];
        float[] convOut = new float[2];
        fixed (float* pSt = convState, pW = convW, pO = convOut)
        {
            float[] x0 = [1f, 2f];
            float[] x1 = [4f, 1f];
            fixed (float* p0 = x0, p1 = x1)
            {
                CpuTensorOps.CausalConv1DStep(p0, pSt, pW, pO, channels: 2, kernelSize: 3, applySilu: false);
                Assert.Equal(3f, convOut[0], precision: 5);
                Assert.Equal(4f, convOut[1], precision: 5);

                CpuTensorOps.CausalConv1DStep(p1, pSt, pW, pO, channels: 2, kernelSize: 3, applySilu: false);
                Assert.Equal(14f, convOut[0], precision: 5);
                Assert.Equal(4f, convOut[1], precision: 5);
            }
        }

        float[] q = [1f, 0f], k = [0f, 1f], v = [2f, 3f], g = [MathF.Log(0.5f)], beta = [0.25f];
        float[] ssm = [1f, 2f, 3f, 4f];
        float[] gdnOut = new float[2];
        fixed (float* pQ = q, pK = k, pV = v, pG = g, pB = beta, pS = ssm, pO = gdnOut)
        {
            CpuTensorOps.GatedDeltaNetStep(pQ, pK, pV, pG, pB, pS, pO, nKHeads: 1, nVHeads: 1, headDim: 2, threads: 1);
            var invSqrt2 = 1f / MathF.Sqrt(2f);
            Assert.Equal(0.5f * invSqrt2, gdnOut[0], precision: 5);
            Assert.Equal(1.5f * invSqrt2, gdnOut[1], precision: 5);
        }
    }

    [Fact]
    public void SyntheticGgufModelRoundTripsForwardForkRewindBatchAndCheckpoints()
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synthetic-llm-{Guid.NewGuid():N}.gguf");
        try
        {
            WriteSyntheticTinyLlamaGguf(path);
            using var weights = LlmWeights.Load(path);
            Assert.Equal(LlmArchitectureKind.Llama, weights.Params.Architecture);
            Assert.Equal(32, weights.Params.VocabSize);
            Assert.Equal(2, weights.Params.BlockCount);

            var toks = weights.Tokenizer.Tokenize("ab<|eos|>", addBos: true, parseSpecial: true);
            Assert.True(toks.Length >= 3);
            Assert.Equal(1, toks[0]);
            Assert.True(weights.Tokenizer.IsEndOfGeneration(2));
            Span<byte> scratch = stackalloc byte[32];
            Assert.True(weights.Tokenizer.TokenToSpan(toks[1], scratch, includeSpecial: false) > 0);

            using var engine = new LlmEngine(weights, maxContextTokens: 64, decodeThreads: 2, batchThreads: 2, gpuBackend: null);
            var vocab = weights.Params.VocabSize;
            var logitsA = new float[vocab];
            var logitsB = new float[vocab];
            var logitsRewind = new float[vocab];

            using var seqA = engine.CreateSequence();
            int[] prompt = [1, 4, 5, 6];
            engine.ForwardTokens(seqA, prompt, logitsA, computeLogits: true);
            Assert.Equal(4, seqA.TokenCount);
            Assert.All(logitsA, v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));

            using var fork = engine.ForkSequence(seqA);
            int[] step1 = [7];
            engine.ForwardTokens(seqA, step1, logitsA, computeLogits: true);
            engine.ForwardTokens(fork, step1, logitsB, computeLogits: true);
            for (var i = 0; i < vocab; i++)
                Assert.Equal(logitsA[i], logitsB[i], precision: 5);

            engine.RewindSequence(fork, 4);
            engine.ForwardTokens(fork, step1, logitsRewind, computeLogits: true);
            for (var i = 0; i < vocab; i++)
                Assert.Equal(logitsA[i], logitsRewind[i], precision: 5);

            using var b0 = engine.ForkSequence(seqA);
            using var b1 = engine.ForkSequence(seqA);
            using var b2 = engine.ForkSequence(seqA);
            var batchLogits = new[] { new float[vocab], new float[vocab], new float[vocab] };
            int[] batchToks = [8, 8, 8];
            engine.ForwardBatchSingleToken([b0, b1, b2], batchToks, batchLogits);
            engine.ForwardTokens(seqA, new[] { 8 }, logitsA, computeLogits: true);
            for (var b = 0; b < 3; b++)
                for (var i = 0; i < vocab; i++)
                    Assert.Equal(logitsA[i], batchLogits[b][i], precision: 5);

            var snap = engine.SerializeCheckpoint(seqA, seqA.TokenCount);
            using var restored = engine.DeserializeCheckpoint(snap, seqA.TokenCount);
            engine.ForwardTokens(seqA, new[] { 9 }, logitsA, computeLogits: true);
            engine.ForwardTokens(restored, new[] { 9 }, logitsB, computeLogits: true);
            for (var i = 0; i < vocab; i++)
                Assert.True(MathF.Abs(logitsA[i] - logitsB[i]) < 1e-2f, $"Checkpoint mismatch at {i}: {logitsA[i]} vs {logitsB[i]}");
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void AllVulkanComputeShadersCompileToValidSpirv15()
    {
        var all = VulkanComputeShaders.GetAll();
        Assert.Equal(43, all.Count);
        var spirvs = VulkanShaderLibrary.CompileAllToSpirv(all);
        Assert.Equal(all.Count, spirvs.Length);
        for (var i = 0; i < spirvs.Length; i++)
        {
            Assert.True(spirvs[i].Length >= 20, $"Shader {all[i].Name} produced empty SPIR-V.");
            var magic = BinaryPrimitives.ReadUInt32LittleEndian(spirvs[i]);
            Assert.Equal(0x07230203u, magic);
        }

        var coop = VulkanComputeShaders.GetCooperativeMatrixShaders();
        Assert.Equal(12, coop.Count);
        var coopSpirvs = VulkanShaderLibrary.CompileAllToSpirv(coop);
        Assert.Equal(coop.Count, coopSpirvs.Length);
        for (var i = 0; i < coopSpirvs.Length; i++)
        {
            Assert.True(coopSpirvs[i].Length >= 20, $"Shader {coop[i].Name} produced empty SPIR-V.");
            var magic = BinaryPrimitives.ReadUInt32LittleEndian(coopSpirvs[i]);
            Assert.Equal(0x07230203u, magic);
        }
    }

    private static void WriteSyntheticTinyLlamaGguf(string path)
    {
        const int vocab = 32, embd = 64, ff = 128, nLayers = 2, heads = 2, kvHeads = 1, headDim = 32;
        var tokens = new string[vocab];
        var types = new int[vocab];
        tokens[0] = "<unk>"; types[0] = 2;
        tokens[1] = "<|bos|>"; types[1] = 3;
        tokens[2] = "<|eos|>"; types[2] = 3;
        tokens[3] = " "; types[3] = 1;
        for (var i = 4; i < vocab; i++)
        {
            tokens[i] = ((char)('a' + (i - 4) % 26)).ToString();
            types[i] = 1;
        }

        var tensors = new List<(string Name, ulong[] Dims, float[] Data)>();
        var rng = new Random(42);
        void AddT(string name, params int[] dims)
        {
            var count = 1;
            var ul = new ulong[dims.Length];
            for (var i = 0; i < dims.Length; i++) { count *= dims[i]; ul[i] = (ulong)dims[i]; }
            var data = new float[count];
            var isNorm = name.EndsWith("_norm.weight", StringComparison.Ordinal);
            for (var i = 0; i < count; i++) data[i] = isNorm ? 1.0f : (float)((rng.NextDouble() - 0.5) * 0.2);
            tensors.Add((name, ul, data));
        }

        AddT("token_embd.weight", embd, vocab);
        AddT("output_norm.weight", embd);
        for (var il = 0; il < nLayers; il++)
        {
            AddT($"blk.{il}.attn_norm.weight", embd);
            AddT($"blk.{il}.attn_q.weight", embd, heads * headDim);
            AddT($"blk.{il}.attn_k.weight", embd, kvHeads * headDim);
            AddT($"blk.{il}.attn_v.weight", embd, kvHeads * headDim);
            AddT($"blk.{il}.attn_output.weight", heads * headDim, embd);
            AddT($"blk.{il}.ffn_norm.weight", embd);
            AddT($"blk.{il}.ffn_gate.weight", embd, ff);
            AddT($"blk.{il}.ffn_up.weight", embd, ff);
            AddT($"blk.{il}.ffn_down.weight", ff, embd);
        }

        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true);

        void WriteStr(string s) { var b = Encoding.UTF8.GetBytes(s); bw.Write((ulong)b.Length); bw.Write(b); }
        void KvStr(string k, string v) { WriteStr(k); bw.Write(8u); WriteStr(v); }
        void KvU32(string k, uint v) { WriteStr(k); bw.Write(4u); bw.Write(v); }
        void KvF32(string k, float v) { WriteStr(k); bw.Write(6u); bw.Write(v); }
        void KvBool(string k, bool v) { WriteStr(k); bw.Write(7u); bw.Write((byte)(v ? 1 : 0)); }

        bw.Write(0x46554747u);
        bw.Write(3u);
        bw.Write((ulong)tensors.Count);
        bw.Write(18UL);

        KvStr("general.architecture", "llama");
        KvStr("general.name", "synthetic-tiny");
        KvU32("llama.block_count", nLayers);
        KvU32("llama.context_length", 128);
        KvU32("llama.embedding_length", embd);
        KvU32("llama.feed_forward_length", ff);
        KvU32("llama.attention.head_count", heads);
        KvU32("llama.attention.head_count_kv", kvHeads);
        KvF32("llama.rope.freq_base", 10000f);
        KvF32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
        KvStr("tokenizer.ggml.model", "gpt2");
        KvStr("tokenizer.ggml.pre", "smollm");
        KvU32("tokenizer.ggml.bos_token_id", 1);
        KvU32("tokenizer.ggml.eos_token_id", 2);
        KvU32("tokenizer.ggml.unknown_token_id", 0);
        KvBool("tokenizer.ggml.add_bos_token", true);

        WriteStr("tokenizer.ggml.tokens");
        bw.Write(9u); bw.Write(8u); bw.Write((ulong)tokens.Length);
        foreach (var t in tokens) WriteStr(t);

        WriteStr("tokenizer.ggml.token_type");
        bw.Write(9u); bw.Write(5u); bw.Write((ulong)types.Length);
        foreach (var tt in types) bw.Write(tt);

        ulong dataOffset = 0;
        foreach (var t in tensors)
        {
            WriteStr(t.Name);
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
