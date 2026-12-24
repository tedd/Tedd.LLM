// Purpose: prove that the draft model of Gemma 4 calculates what its architecture defines, and that it changes nothing except the speed of the large model.
// Responsibilities: compare the drafts with a scalar reference, compare logits and sequences with token-by-token decode, and check the hidden states that the drafts start from.
// Design intent: the drafts of random weights are never good, thus the scripted caller accepts many of them. Its choices are free, and the logits must have the same bits for all of them.
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class DraftModelTests
{
    private const int Context = 160;

    private static void WithModels(GgmlType type, Action<LlmWeights, Gemma4DraftModel> test, bool repack = true, int vocab = 64)
    {
        var id = $"{type}-{Guid.NewGuid():N}.gguf";
        var (large, small) = (Path.Combine(AppContext.BaseDirectory, "large-" + id), Path.Combine(AppContext.BaseDirectory, "draft-" + id));
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(large, "gemma4", type, vocab: vocab);
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(small, "gemma4-assistant", type, vocab: vocab);
            using var weights = LlmWeights.Load(large);
            using var draft = Gemma4DraftModel.Load(small, weights, threads: 3, repack);
            test(weights, draft);
        }
        finally
        {
            File.Delete(large);
            File.Delete(small);
        }
    }

    private static LlmEngine CreateEngine(LlmWeights weights, Gemma4DraftModel draft, KvCacheType kv = KvCacheType.F32) =>
        new(weights, new LlmEngineOptions { MaxContextTokens = Context, DecodeThreads = 4, BatchThreads = 3, DraftModel = draft, KvCacheType = kv });

    private static int[] RandomTokens(LlmWeights weights, int count, Random rng) =>
        Enumerable.Range(0, count).Select(_ => rng.Next(4, weights.Params.VocabSize)).ToArray();

    private static bool SameBits(ReadOnlySpan<float> a, ReadOnlySpan<float> b) => MemoryMarshal.AsBytes(a).SequenceEqual(MemoryMarshal.AsBytes(b));

    // =========================================================================
    // Reference
    // =========================================================================

    internal static unsafe float[] Values(GgufTensorInfo t, int row = 0)
    {
        var values = new float[t.Ne0];
        fixed (float* p = values) GgmlQuant.DequantizeRow(t.Type, t.GetRowPointer(row), p, values.Length);
        return values;
    }

    internal static float[] Multiply(GgufTensorInfo w, float[] x) =>
        Enumerable.Range(0, (int)w.Ne1).Select(r => (float)Values(w, r).Zip(x, (a, b) => (double)a * b).Sum()).ToArray();

    internal static float[] Norm(float[] x, GgufTensorInfo w, float eps)
    {
        var scale = 1 / Math.Sqrt(x.Sum(v => (double)v * v) / x.Length + eps);
        return x.Zip(Values(w), (v, s) => (float)(v * scale * s)).ToArray();
    }

    /// <summary>One step of the draft model with scalar code: its probabilities for all tokens, and the hidden state for the next step.</summary>
    private static (double[] Probabilities, float[] Hidden) Reference(GgufFile file, LlmHyperParams hp, LlmWeights large, LlmSequenceState seq, int token, float[] hidden)
    {
        GgufTensorInfo T(string name) => file.RequireTensor(name + ".weight");
        var width = large.Params.EmbeddingLength;
        var x = Multiply(T("nextn.pre_projection"), [.. Values(large.TokenEmbd, token).Select(v => v * MathF.Sqrt(width)), .. hidden]);
        for (var il = 0; il < hp.BlockCount; il++)
        {
            var p = $"blk.{il}.";
            var isSwa = hp.IsSwaLayer[il];
            var kv = seq.KvLayers[isSwa ? 0 : 1]; // The synthetic large model has one layer of each kind with its own cache.
            var (tokens, headDim, heads, kvHeads) = (seq.TokenCount, hp.HeadDim(il), hp.HeadCount, kv.Layout.KvHeads);
            var (keys, values) = (kv.Layout.PlainRows(kv.K, tokens), kv.Layout.PlainRows(kv.V, tokens));
            var q = Multiply(T(p + "attn_q"), Norm(x, T(p + "attn_norm"), hp.RmsNormEps));
            var result = new float[heads * headDim];
            for (var h = 0; h < heads; h++)
            {
                var query = Norm(q[(h * headDim)..((h + 1) * headDim)], T(p + "attn_q_norm"), hp.RmsNormEps);
                var half = headDim / 2;
                for (var i = 0; i < half; i++)
                {
                    var angle = tokens * Math.Pow(hp.RopeFreqBase, -2.0 * i / headDim) / (isSwa ? 1 : Values(T("rope_freqs"))[i]);
                    (query[i], query[i + half]) = ((float)(query[i] * Math.Cos(angle) - query[i + half] * Math.Sin(angle)), (float)(query[i] * Math.Sin(angle) + query[i + half] * Math.Cos(angle)));
                }
                var first = isSwa ? Math.Max(0, tokens - hp.SlidingWindow + 1) : 0;
                var row = h / (heads / kvHeads) * headDim;
                var weights = Enumerable.Range(first, tokens - first).Select(t => Math.Exp(Enumerable.Range(0, headDim).Sum(i => (double)query[i] * keys[t * kvHeads * headDim + row + i]))).ToArray();
                for (var t = first; t < tokens; t++)
                    for (var i = 0; i < headDim; i++) result[h * headDim + i] += (float)(weights[t - first] / weights.Sum() * values[t * kvHeads * headDim + row + i]);
            }
            x = x.Zip(Norm(Multiply(T(p + "attn_output"), result), T(p + "post_attention_norm"), hp.RmsNormEps), (a, b) => a + b).ToArray();
            var input = Norm(x, T(p + "ffn_norm"), hp.RmsNormEps);
            var gated = Multiply(T(p + "ffn_gate"), input).Zip(Multiply(T(p + "ffn_up"), input), (g, u) => (float)(0.5 * g * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (g + 0.044715 * g * g * g))) * u)).ToArray();
            x = x.Zip(Norm(Multiply(T(p + "ffn_down"), gated), T(p + "post_ffw_norm"), hp.RmsNormEps), (a, b) => (a + b) * Values(T(p + "layer_output_scale"))[0]).ToArray();
        }
        var norm = Norm(x, T("output_norm"), hp.RmsNormEps);
        var logits = Multiply(T("token_embd"), norm);
        var best = logits.OrderDescending().Take(10).Sum(v => Math.Exp(v));
        return (logits.Select(v => Math.Exp(v) / best).ToArray(), Multiply(T("nextn.post_projection"), norm));
    }

    [Theory]
    [InlineData(GgmlType.F32, true)]
    [InlineData(GgmlType.F32, false)]
    [InlineData(GgmlType.Q8_0, true)]
    public void DraftsAreEqualToAScalarReference(GgmlType type, bool repack) => WithModels(type, (weights, draft) =>
    {
        var tolerance = type == GgmlType.F32 ? 1e-3 : 0.03; // The kernels also quantize the input of a quantized matrix.
        var rng = new Random(3);
        using var engine = CreateEngine(weights, draft);
        foreach (var length in new[] { 1, 3, 4, 5, 40 }) // The window of the first layer has 4 tokens.
        {
            using var seq = engine.CreateSequence();
            engine.ForwardTokens(seq, RandomTokens(weights, length, rng), new float[weights.Params.VocabSize]);
            var hidden = seq.LastHidden.ToArray();
            var token = rng.Next(4, weights.Params.VocabSize);
            Assert.True(draft.Begin(seq, token));
            for (var step = 0; step < 4; step++)
            {
                (var expected, hidden) = Reference(draft.File, draft.Params, weights, seq, token, hidden);
                int[] accepted = step == 2 ? [7, 11, 40] : [];
                token = draft.Next(accepted, 4, out var probability);
                if (accepted.Length > 0)
                {
                    Assert.Contains(token, accepted);
                    var sum = accepted.Sum(t => expected[t]);
                    for (var t = 0; t < expected.Length; t++) expected[t] = accepted.Contains(t) ? expected[t] / sum : 0;
                }
                Assert.InRange(expected[token], expected.Max() - tolerance, 1.001);
                Assert.InRange(probability, expected[token] - tolerance, expected[token] + tolerance);
            }
            Assert.Equal(12, draft.Next([12], 4, out var certain));
            Assert.Equal(1f, certain);
        }
    }, repack);

    [Fact]
    public void DraftsEndWhenTheirProbabilityIsLessThanTheLimit() => WithModels(GgmlType.F32, (weights, draft) =>
    {
        const int endOfSequence = 2;
        using var engine = CreateEngine(weights, draft);
        using var seq = engine.CreateSequence();
        engine.ForwardTokens(seq, RandomTokens(weights, 12, new Random(4)), new float[weights.Params.VocabSize]);
        Assert.True(draft.Begin(seq, 20));
        var tokens = new int[7];
        var product = 1f;
        var limits = new float[tokens.Length];
        for (var i = 0; i < tokens.Length; i++)
        {
            tokens[i] = draft.Next([], 4, out var probability);
            Assert.InRange(probability, 0.1f, 0.999f);
            limits[i] = product *= probability * probability;
        }
        Assert.DoesNotContain(endOfSequence, tokens);

        var drafts = new int[6];
        for (var count = 0; count <= drafts.Length; count++)
        {
            Array.Clear(drafts);
            var limit = (count == 0 ? 1f : limits[count - 1]) * 0.9999f;
            Assert.Equal(count, engine.Draft(seq, 20, [], drafts, limit, 0f, out var steps, out var expected));
            Assert.Equal(Math.Min(count + 1, drafts.Length), steps);
            Assert.Equal(limits[..count].Sum(), expected, 1e-6f);
            Assert.Equal(tokens[..count], drafts[..count]);
        }
        for (var count = 1; count <= drafts.Length; count++)
        {
            // The probability of the last draft is too low for one more step, but sufficient for its use.
            Assert.Equal(count, engine.Draft(seq, 20, [], drafts, 0f, limits[count - 1] * 1.0001f, out var steps, out var expected));
            Assert.Equal(count, steps);
            Assert.Equal(limits[..count].Sum(), expected, 1e-6f);
            Assert.Equal(tokens[..count], drafts[..count]);
        }
        Assert.Equal(2, engine.Draft(seq, 20, [], drafts.AsSpan(0, 2), 0f, 0f, out _, out _));
        Assert.Equal(0, engine.Draft(seq, 20, [], [], 0f, 0f, out var none, out _));
        Assert.Equal(0, none);

        // A grammar that ends the text, and lists without a token of the vocabulary
        Assert.Equal(0, engine.Draft(seq, 20, [endOfSequence], drafts, 0f, 0f, out _, out _));
        Assert.Equal(0, engine.Draft(seq, 20, [weights.Params.VocabSize], drafts, 0f, 0f, out _, out _));
        Assert.Equal(0, engine.Draft(seq, 20, [-1, weights.Params.VocabSize + 7], drafts, 0f, 0f, out _, out _));
        Assert.Equal(6, engine.Draft(seq, 20, [33], drafts, 0f, 0f, out _, out _));
        Assert.Equal(33, drafts[0]);
    });

    [Fact]
    public void TheSketchOfTheOutputMatrixDoesNotChangeTheDrafts() => WithModels(GgmlType.Q8_0, (weights, draft) =>
    {
        using var complete = Gemma4DraftModel.Load(draft.File.FilePath, weights); // It uses the complete matrix only.
        using var engine = CreateEngine(weights, draft);
        var rng = new Random(8);
        var logits = new float[weights.Params.VocabSize];
        using var seq = engine.CreateSequence();
        engine.ForwardTokens(seq, RandomTokens(weights, 9, rng), logits);
        var sketched = 0;
        for (var i = 0; i < 40; i++)
        {
            var token = rng.Next(4, weights.Params.VocabSize);
            Assert.True(draft.Begin(seq, token));
            Assert.True(complete.Begin(seq, token));
            for (var step = 0; step < 6; step++)
            {
                if (complete.OutputSketches.Sketch is { } unused) unused.MaxShare = -1f;
                Assert.Equal(complete.Next([], 4, out var expected), draft.Next([], 4, out var actual));
                Assert.Equal(expected, actual);
            }
            engine.ForwardTokens(seq, [token], logits);
            if (i == 30) draft.OutputSketches.WaitForBuild();
            if (draft.OutputSketches.Sketch != null) sketched++;
        }
        complete.OutputSketches.WaitForBuild();
        Assert.InRange(complete.OutputSketches.Sketch.StatesRun, 0, 1); // 1 if the build ended after the test for it.
        Assert.True(sketched >= 9);
        Assert.True(draft.OutputSketches.Sketch.StatesRun > draft.OutputSketches.Sketch.StatesOpen);
    }, vocab: 8192);

    [Fact]
    public void ExactDotProductsDoNotUseTheSketch() => WithModels(GgmlType.Q4_K, (weights, draft) =>
    {
        using var engine = CreateEngine(weights, draft);
        var rng = new Random(8);
        using var seq = engine.CreateSequence();
        engine.ForwardTokens(seq, RandomTokens(weights, 9, rng), new float[weights.Params.VocabSize]);
        for (var i = 0; i < 100; i++)
        {
            Assert.True(draft.Begin(seq, rng.Next(4, weights.Params.VocabSize)));
            draft.Next([], 4, out _);
        }
        draft.OutputSketches.WaitForBuild();
        Assert.NotNull(draft.OutputSketches.Sketch);
        CpuTensorOps.UseExactFloat32Dot = true;
        try
        {
            Assert.True(draft.Begin(seq, 20));
            draft.Next([], 4, out var probability);
            Assert.InRange(probability, 0.1f, 1f);
        }
        finally
        {
            CpuTensorOps.UseExactFloat32Dot = false;
        }
    }, vocab: 8192);

    // =========================================================================
    // Use in the decoder
    // =========================================================================

    public static TheoryData<GgmlType, KvCacheType, bool> Models() => new()
    {
        { GgmlType.F32, KvCacheType.F32, true }, { GgmlType.Q4_K, KvCacheType.F32, true }, { GgmlType.Q8_0, KvCacheType.F16, true }, { GgmlType.Q4_K, KvCacheType.F32, false }
    };

    [Theory]
    [MemberData(nameof(Models))]
    public void LogitsAndSequenceHaveTheBitsOfTokenByTokenDecode(GgmlType type, KvCacheType kv, bool repack) => WithModels(type, (weights, draft) =>
    {
        using var plain = CreateEngine(weights, null, kv);
        using var engine = CreateEngine(weights, draft, kv);
        var vocab = weights.Params.VocabSize;
        var rng = new Random(5);
        int drafted = 0, accepted = 0;
        for (var run = 0; run < 24; run++)
        {
            var prompt = RandomTokens(weights, rng.Next(1, 40), rng);
            var steps = rng.Next(1, 90);
            using var expected = plain.CreateSequence();
            using var actual = engine.CreateSequence();
            var single = new float[vocab];
            var first = new float[vocab];
            plain.ForwardTokens(expected, prompt, single);
            engine.ForwardTokens(actual, prompt, first);
            engine.DraftCost.Fixed = run % 2 == 0 ? 0f : 0.02f;
            var decoder = new SpeculativeDecoder(engine, actual, prompt, first);
            for (var step = 0; step < steps; step++)
            {
                // The caller accepts most of the drafts. A grammar can limit its choice.
                var token = decoder.Pending.Length > 0 && rng.Next(5) != 0 ? decoder.Pending[0] : rng.Next(4, vocab);
                int[] next = rng.Next(4) == 0 ? [rng.Next(4, vocab), rng.Next(4, vocab)] : [];
                plain.ForwardTokens(expected, [token], single);
                if (rng.Next(10) != 0) decoder.Advance(token, steps - step, next);
                else if (!decoder.AdvanceWithoutPass(token)) engine.ForwardTokens(actual, [token], first);
                if (next.Length == 0) Assert.True(SameBits(single, decoder.Logits), $"run {run}, step {step}");
                else foreach (var t in next) Assert.Equal(single[t], decoder.Logits[t]);
                Assert.InRange(actual.TokenCount, expected.TokenCount, prompt.Length + steps);
                if (rng.Next(12) == 0) decoder.Finish();
            }
            decoder.Finish();
            Assert.Equal(expected.TokenCount, actual.TokenCount);
            for (var il = 0; il < 2; il++)
            {
                var (a, b) = (expected.KvLayers[il], actual.KvLayers[il]);
                if (kv == KvCacheType.F32) Assert.True(SameBits(a.Layout.PlainRows(a.K, expected.TokenCount), a.Layout.PlainRows(b.K, expected.TokenCount)));
                else Assert.Equal(a.Layout.PlainRows(a.K16, expected.TokenCount), a.Layout.PlainRows(b.K16, expected.TokenCount));
            }
            drafted += decoder.DraftedTokens;
            accepted += decoder.AcceptedTokens;
        }
        Assert.InRange(accepted, 100, drafted - 100); // Both outcomes of a draft occurred.
    }, repack);

    [Fact]
    public void TheHiddenStateBelongsToTheLastToken() => WithModels(GgmlType.Q4_K, (weights, draft) =>
    {
        using var engine = CreateEngine(weights, draft);
        var vocab = weights.Params.VocabSize;
        var tokens = RandomTokens(weights, 30, new Random(9));
        var logits = new float[vocab];
        using var single = engine.CreateSequence();
        var states = new List<float[]>();
        foreach (var token in tokens)
        {
            engine.ForwardTokens(single, [token], logits);
            states.Add(single.LastHidden.ToArray());
            Assert.Equal(weights.Params.EmbeddingLength, states[^1].Length);
        }

        using var seq = engine.CreateSequence();
        Assert.True(seq.LastHidden.IsEmpty);
        engine.ForwardTokens(seq, tokens.AsSpan(0, 3), logits, computeLogits: false);
        Assert.True(seq.LastHidden.IsEmpty);
        Assert.False(draft.Begin(seq, 5));
        engine.ForwardTokensAllLogits(seq, tokens.AsSpan(3, 7), new float[7 * vocab]);
        for (var count = 10; count > 3; count--)
        {
            engine.RewindSequence(seq, count);
            Assert.True(SameBits(states[count - 1], seq.LastHidden), $"{count} tokens");
        }
        engine.RewindSequence(seq, 3);
        Assert.True(seq.LastHidden.IsEmpty);

        // The state of an earlier pass must not stay after a pass without logits.
        engine.ForwardTokensAllLogits(seq, tokens.AsSpan(3, 7), new float[7 * vocab]);
        engine.RewindSequence(seq, 5);
        engine.ForwardTokens(seq, [tokens[6]], logits, computeLogits: false);
        Assert.True(seq.LastHidden.IsEmpty);

        engine.RewindSequence(seq, 5);
        using var fork = engine.ForkSequence(single, 9);
        Assert.True(fork.LastHidden.IsEmpty);
        float[][] outputs = [new float[vocab], new float[vocab]];
        engine.ForwardBatchSingleToken([seq, fork], [tokens[5], tokens[9]], outputs);
        Assert.True(SameBits(states[5], seq.LastHidden));
        Assert.True(SameBits(states[9], fork.LastHidden));

        using var other = CreateEngine(weights, null);
        using var without = other.CreateSequence();
        other.ForwardTokens(without, tokens, logits);
        Assert.True(without.LastHidden.IsEmpty); // Without a draft model, a pass does not copy the state.
        Assert.False(seq.LastHidden.IsEmpty);
        other.ForwardTokens(seq, [tokens[6]], logits);
        Assert.True(seq.LastHidden.IsEmpty);

        // The same if the token takes the place of a token whose state is known.
        foreach (var isBatch in new[] { false, true })
        {
            engine.RewindSequence(seq, 5);
            engine.ForwardTokens(seq, [tokens[5]], logits);
            Assert.False(seq.LastHidden.IsEmpty);
            engine.RewindSequence(seq, 5);
            if (isBatch) other.ForwardBatchSingleToken([seq, without], [tokens[6], tokens[0]], outputs);
            else other.ForwardTokens(seq, [tokens[6]], logits);
            Assert.True(seq.LastHidden.IsEmpty);
        }
    });

    [Fact]
    public void DraftsBecomeRareWhenTheCallerDoesNotChooseThem() => WithModels(GgmlType.F32, (weights, draft) =>
    {
        using var engine = CreateEngine(weights, draft);
        engine.DraftCost.Fixed = 0.3f;
        SpeculativeDecoder Start(LlmSequenceState seq, bool lookup = false)
        {
            var logits = new float[weights.Params.VocabSize];
            engine.ForwardTokens(seq, [5, 6, 7], logits);
            return new SpeculativeDecoder(engine, seq, [5, 6, 7], logits, lookup);
        }
        using var first = engine.CreateSequence();
        using var second = engine.CreateSequence();
        using var third = engine.CreateSequence();
        var decoder = Start(first);
        int Drafts(int tokens, bool choose)
        {
            var before = decoder.DraftedTokens;
            for (var i = 0; i < tokens; i++)
            {
                var token = choose && decoder.Pending.Length > 0 ? decoder.Pending[0] : 40;
                decoder.Advance(token, 7, accepted: [33]); // The draft model is sure of the only permitted token.
            }
            return decoder.DraftedTokens - before;
        }
        Assert.InRange(Drafts(60, choose: false), 5, 15);
        Assert.Equal(0, decoder.AcceptedTokens);
        // Some passes without drafts, then the drafts come back.
        Assert.InRange(Drafts(30, choose: true), 1, 15);
        Assert.InRange(Drafts(20, choose: true), 9, 12);
        Assert.True(decoder.AcceptedTokens >= 15);

        // Good drafts lose their weight after some time.
        decoder = Start(second);
        Assert.InRange(Drafts(80, choose: true), 39, 41);
        Assert.InRange(Drafts(45, choose: false), 15, 35);

        // Good drafts of the lookup are no evidence for the draft model.
        decoder = Start(third, lookup: true);
        for (var i = 0; i < 80; i++) decoder.Advance(33, 7, accepted: [33]);
        Assert.InRange(decoder.AcceptedTokens, 60, 79);
        Assert.False(decoder.UsesModel);
        Assert.InRange(Drafts(45, choose: false), 4, 14);
    });

    [Fact]
    public void ExpensiveDraftsAreNotUsed() => WithModels(GgmlType.F32, (weights, draft) =>
    {
        using var engine = CreateEngine(weights, draft);
        var logits = new float[weights.Params.VocabSize];
        using var seq = engine.CreateSequence();
        engine.ForwardTokens(seq, [5, 6, 7], logits);
        engine.DraftCost.Fixed = 0.9f;
        var decoder = new SpeculativeDecoder(engine, seq, [5, 6, 7], logits, lookup: false);
        var stepCost = engine.DraftCost.StepCost;
        for (var i = 0; i < 20; i++) decoder.Advance(5 + i % 3, 20 - i);
        Assert.Equal(0, decoder.DraftedTokens);
        Assert.Equal(23, seq.TokenCount);
        Assert.Equal(stepCost, engine.DraftCost.StepCost); // The draft model did not run.
        engine.DraftCost.Fixed = 0f;
        decoder = new SpeculativeDecoder(engine, seq, [5, 6, 7], logits, lookup: false);
        for (var i = 0; i < 20; i++) decoder.Advance(5 + i % 3, 20 - i);
        Assert.InRange(decoder.DraftedTokens, 1, 120);
        Assert.NotEqual(stepCost, engine.DraftCost.StepCost);
    });

    /// <summary>Change numbers of a GGUF file. A number is at an offset after the key of a metadata value (type, value) or after the name of a tensor (count of dimensions, dimensions).</summary>
    private static string Damage(string path, params ReadOnlySpan<(string Name, int Offset, uint Value)> changes)
    {
        var bytes = File.ReadAllBytes(path);
        foreach (var (name, offset, value) in changes)
        {
            byte[] text = [.. BitConverter.GetBytes((ulong)name.Length), .. System.Text.Encoding.UTF8.GetBytes(name)];
            var at = bytes.AsSpan().IndexOf(text);
            Assert.True(at >= 0, name);
            Assert.True(BitConverter.TryWriteBytes(bytes.AsSpan(at + text.Length + offset), value));
        }
        path = Path.ChangeExtension(path, "damaged");
        File.WriteAllBytes(path, bytes);
        return path;
    }

    [Fact]
    public void ADamagedDraftModelIsNotLoaded() => WithModels(GgmlType.F32, (weights, draft) =>
    {
        const string arch = "gemma4-assistant.", heads = arch + "attention.head_count";
        var (count, dim) = ((uint)draft.Params.HeadCount, (uint)draft.Params.KeyLength);
        void Rejects(params ReadOnlySpan<(string, int, uint)> changes)
        {
            var path = Damage(draft.File.FilePath, changes);
            try { Assert.Throws<InvalidDataException>(() => Gemma4DraftModel.Load(path, weights)); }
            finally { File.Delete(path); } // Fails if the file is still open.
        }
        Rejects((heads, 4, count + (1u << 31) / dim * 2)); // The product with the size of a head is correct again without a test for an overflow.
        Rejects((heads, 4, 0));
        Rejects((heads, 4, uint.MaxValue));
        Rejects((arch + "feed_forward_length", 4, 0), ("blk.0.ffn_gate.weight", 12, 0), ("blk.0.ffn_up.weight", 12, 0), ("blk.0.ffn_down.weight", 4, 0),
            ("blk.1.ffn_gate.weight", 12, 0), ("blk.1.ffn_up.weight", 12, 0), ("blk.1.ffn_down.weight", 4, 0));
    });

    [Fact]
    public void ADraftModelNeedsItsLargeModel()
    {
        var folder = Path.Combine(AppContext.BaseDirectory, $"draft-files-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        string Write(string name, string arch, GgmlType type = GgmlType.F32, int vocab = 64)
        {
            var path = Path.Combine(folder, name);
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type, vocab: vocab);
            return path;
        }
        try
        {
            var large = Write("large", "gemma4");
            var small = Write("small", "gemma4-assistant");
            Assert.Contains("draft model", Assert.Throws<NotSupportedException>(() => LlmWeights.Load(small)).Message);
            using var weights = LlmWeights.Load(large);
            using var same = LlmWeights.Load(large);
            using var llama = LlmWeights.Load(Write("llama", "llama"));
            Assert.Throws<InvalidDataException>(() => Gemma4DraftModel.Load(large, weights));
            Assert.Throws<InvalidDataException>(() => Gemma4DraftModel.Load(small, llama));
            Assert.Throws<InvalidDataException>(() => Gemma4DraftModel.Load(Write("wide", "gemma4-assistant", GgmlType.Q8_0), weights));
            Assert.Throws<InvalidDataException>(() => Gemma4DraftModel.Load(Write("tokens", "gemma4-assistant", vocab: 72), weights));
            using var draft = Gemma4DraftModel.Load(small, weights);
            Assert.Throws<ArgumentException>(() => CreateEngine(same, draft));
            using var engine = CreateEngine(weights, draft);
            Assert.Same(draft, engine.DraftModel);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // =========================================================================
    // Cost of a token
    // =========================================================================

    [Theory]
    [InlineData(0.04)]
    [InlineData(0.3)]
    public void TheCostOfATokenFollowsTheTimeOfThePasses(double cost)
    {
        var rng = new Random(1);
        var drafts = new DraftCost(16);
        for (var i = 0; i < 600; i++)
        {
            var tokens = rng.Next(1, 8);
            // Sometimes another program stops the pass for a long time.
            drafts.AddPass(tokens, i % 50 == 49 ? 1e9 : 5000 * (1 + cost * (tokens - 1)) * (0.9 + 0.2 * rng.NextDouble()));
        }
        Assert.InRange(drafts.TokenCost, cost * 0.6, cost * 1.6);
        Assert.InRange(drafts.SingleTime, 4000, 6500);

        // The estimate goes back to its first value when nothing confirms it.
        for (var i = 0; i < 800; i++) drafts.AddPass(1, 5000);
        var initial = new DraftCost(16).TokenCost;
        Assert.InRange(initial, 0.08f, 0.13f);
        Assert.InRange(new DraftCost(1).TokenCost, 0.65f, 0.9f);
        Assert.InRange(drafts.TokenCost, 0.95f * initial, 1.05f * initial);
        Assert.InRange(drafts.SingleTime, 4990, 5010);
    }

    [Theory]
    [InlineData(0.05, 1.25)]
    [InlineData(0.05, 1.5)]
    [InlineData(0.05, 2)]
    [InlineData(0.05, 10)]
    [InlineData(0.2, 1.25)]
    [InlineData(0.2, 1.5)]
    [InlineData(0.2, 2)]
    [InlineData(0.2, 10)]
    public void ASlowFirstPassHasNoLongEffect(double cost, double slowdown)
    {
        foreach (var length in new[] { 1, 2, 4, 7 })
        {
            var drafts = new DraftCost(16);
            int stopped = 0, wrong = 0;
            for (var i = 0; i < 100; i++)
            {
                var tokens = i == 0 ? length : drafts.StepLimit < 1 ? 1 + i % 7 : 1;
                drafts.AddPass(tokens, 300 * (1 + cost * (tokens - 1)) * (i == 0 ? slowdown : 1));
                if (drafts.StepLimit >= 1) stopped++;
                if (drafts.TokenCost < 0.5 * cost || drafts.TokenCost > 2.5 * cost) wrong++;
            }
            Assert.InRange(stopped, 0, 2);
            Assert.InRange(wrong, 0, 8);
            Assert.InRange(drafts.TokenCost, cost * 0.9, cost * 1.2);
        }
    }

    [Fact]
    public void AChangeOfTheLoadStartsTheMeasurementAgain()
    {
        // Another program uses the computer and ends during a pass. Then a token costs less.
        var drafts = new DraftCost(16);
        for (var i = 0; i < 200; i++) drafts.AddPass(1 + i % 7, 900 * (1 + 0.3 * (i % 7)));
        Assert.InRange(drafts.TokenCost, 0.27f, 0.33f);
        var wrong = 0;
        for (var i = 0; i < 100; i++)
        {
            drafts.AddPass(1 + i % 7, 300 * (1 + 0.05 * (i % 7)) * (i == 0 ? 1.25 : 1));
            if (drafts.TokenCost < 0.025f || drafts.TokenCost > 0.125f) wrong++;
        }
        Assert.InRange(wrong, 0, 8);
    }

    [Fact]
    public void SlowFirstPassesOfARealTextDoNotStopTheDrafts()
    {
        var drafts = new DraftCost(16);
        foreach (var (tokens, time) in new[] { (7, 1596), (5, 578), (1, 271), (1, 325), (1, 333), (1, 310) })
        {
            drafts.AddPass(tokens, time);
            drafts.AddSteps(tokens - 1, 3 * (tokens - 1));
        }
        for (var i = 0; i < 3; i++) drafts.AddPass(1, 160);
        Assert.True(drafts.StepLimit < 1);
    }

    [Fact]
    public void ACostThatIsTooHighDoesNotStayWithAGrammar() => WithModels(GgmlType.F32, (weights, draft) =>
    {
        using var engine = CreateEngine(weights, draft);
        for (var i = 0; i < 100; i++) engine.DraftCost.AddPass(1 + i % 7, 1e9 * (1 + i % 7));
        var cost = engine.DraftCost.TokenCost;
        Assert.InRange(cost, 0.8f, 1f);

        // The grammar permits only a few tokens at each position.
        int[] list = [5, 6, 7];
        var logits = new float[weights.Params.VocabSize];
        var passes = 0;
        bool IsTooHigh() => passes < 1000 && engine.DraftCost.StepLimit >= 1;
        while (IsTooHigh())
        {
            using var seq = engine.CreateSequence();
            engine.ForwardTokens(seq, list, logits);
            var decoder = new SpeculativeDecoder(engine, seq, list, logits);
            for (var i = 0; i < 100 && IsTooHigh(); i++, passes++) decoder.Advance(5 + i % 3, 100 - i, LogitSelection.Only(list));
            Assert.Equal(0, decoder.DraftedTokens);
        }
        Assert.InRange(passes, 100, 400);
    });

    [Fact]
    public void PassesWithoutTimeKeepTheInitialCost()
    {
        // A grammar gives each pass of the first text a short list of tokens. Then nothing has measured a pass.
        var drafts = new DraftCost(16);
        var initial = drafts.TokenCost;
        for (var i = 0; i < 1000; i++) drafts.AddPassWithoutTime();
        Assert.Equal(initial, drafts.TokenCost);
        Assert.Equal(0, drafts.SingleTime);
        drafts.AddPass(1, 100);
        Assert.InRange(drafts.SingleTime, 99, 101);
    }

    [Fact]
    public void TheCostOfATokenHasLimits()
    {
        var drafts = new DraftCost(16);
        Assert.Equal(0, drafts.SingleTime);
        for (var i = 0; i < 100; i++) drafts.AddPass(1 + i % 7, i % 7 == 0 ? 1 : 1e12);
        Assert.InRange(drafts.TokenCost, 0.01f, 1f);
        Assert.True(double.IsFinite(drafts.SingleTime) && drafts.SingleTime > 0);
        drafts = new DraftCost(16);
        for (var i = 0; i < 100; i++) drafts.AddPass(1 + i % 7, 700 - 100 * (i % 7)); // More tokens are faster.
        Assert.Equal(0.01f, drafts.TokenCost);
        drafts = new DraftCost(16);
        for (var i = 0; i < 100; i++) drafts.AddPass(3, 0);
        Assert.InRange(drafts.TokenCost, 0.01f, 1f);
        Assert.False(double.IsNaN(drafts.SingleTime));
    }

    [Fact]
    public void TheCostOfTheDraftModelHasALimit()
    {
        var drafts = new DraftCost(16);
        var initial = drafts.StepCost;
        drafts.AddSteps(3, 1e9); // Without a pass, there is no unit.
        Assert.Equal(initial, drafts.StepCost);
        for (var i = 0; i < 200; i++) drafts.AddPass(1 + i % 7, 1000 + 40 * (i % 7));
        for (var i = 0; i < 200; i++) drafts.AddSteps(0, 1e9);
        Assert.Equal(initial, drafts.StepCost);
        for (var i = 0; i < 200; i++) drafts.AddSteps(3, 1e9);
        Assert.InRange(drafts.StepCost, 0.99f, 1f);
        // The decoder does not use the draft model now, but it tries again later.
        var passes = 0;
        for (; passes < 1000 && drafts.DraftTime > 0.6f; passes++) drafts.AddSteps(0, 0);
        Assert.InRange(passes, 100, 200);
        for (var i = 0; i < 200; i++) drafts.AddSteps(3, 3 * 10);
        Assert.InRange(drafts.StepCost, 0.008f, 0.012f);
    }
}
