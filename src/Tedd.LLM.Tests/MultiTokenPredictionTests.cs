// Purpose: prove that the block for multi-token prediction (MTP) calculates what its architecture defines, and that it changes nothing except the speed of the model.
// Responsibilities: compare the drafts with a scalar reference, check the KV rows of the block after all kinds of passes, and check that the model keeps its bits.
// Design intent: the tests of SpeculativeDecoder also use models with the block. A wrong KV row costs drafts only, thus no other test would find it.
using System.Runtime.InteropServices;
using System.Text;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;
using static Tedd.LLM.Tests.DraftModelTests;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class MultiTokenPredictionTests
{
    private const int Context = 160;

    private static void WithModel(string arch, GgmlType type, Action<LlmWeights> test, Action<byte[]> change = null, int vocab = 64)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"mtp-{arch}-{type}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type, vocab: vocab);
            if (change != null)
            {
                var data = File.ReadAllBytes(path);
                change(data);
                File.WriteAllBytes(path, data);
            }
            using var weights = LlmWeights.Load(path);
            test(weights);
        }
        finally { File.Delete(path); }
    }

    private static LlmEngine CreateEngine(LlmWeights weights, bool prediction = true, KvCacheType kv = KvCacheType.F32, bool repack = true) =>
        new(weights, new LlmEngineOptions { MaxContextTokens = Context, DecodeThreads = 4, BatchThreads = 3, MultiTokenPrediction = prediction, KvCacheType = kv, RepackWeights = repack });

    private static bool SameBits(ReadOnlySpan<float> a, ReadOnlySpan<float> b) => MemoryMarshal.AsBytes(a).SequenceEqual(MemoryMarshal.AsBytes(b));

    private static int[] RandomTokens(LlmWeights weights, int count, Random rng) => Enumerable.Range(0, count).Select(_ => rng.Next(4, weights.Params.VocabSize)).ToArray();

    [Theory]
    [InlineData("qwen35", GgmlType.F32, 1)]
    [InlineData("qwen35-equal", GgmlType.Q4_K, 2)]
    public void BlocksForPredictionAreNotAPartOfTheOutput(string arch, GgmlType type, int repeats)
    {
        Assert.Equal(Logits(arch, type, repeats, 0), Logits(arch + "-mtp", type, repeats, 1));
    }

    private static float[] Logits(string arch, GgmlType type, int repeats, int blocks)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synth-{arch}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type, repeats);
            using var weights = LlmWeights.Load(path);
            Assert.Equal(4 * repeats, weights.Params.BlockCount);
            Assert.Equal(blocks, weights.Params.NextnBlockCount);
            Assert.Equal(weights.Params.BlockCount, weights.Layers.Length);
            using var engine = CreateEngine(weights, prediction: false);
            Assert.False(engine.HasDraftModel);
            using var seq = engine.CreateSequence();
            var logits = new float[weights.Params.VocabSize * 2];
            engine.ForwardTokens(seq, [1, 4, 5, 6, 7, 8, 9, 10, 11, 12], logits);
            engine.ForwardTokens(seq, [13], logits.AsSpan(weights.Params.VocabSize));
            Assert.DoesNotContain(logits, float.IsNaN);
            Assert.Null(seq.NextnKv); // Without the option, the block costs nothing.
            return logits;
        }
        finally { File.Delete(path); }
    }

    // =========================================================================
    // Reference
    // =========================================================================

    /// <summary>The input vector of the block for a token, and for the hidden state of the token before it.</summary>
    private static float[] Input(LlmWeights weights, int token, float[] before)
    {
        GgufTensorInfo T(string name) => weights.File.RequireTensor($"blk.{weights.Params.BlockCount}.nextn.{name}.weight");
        var eps = weights.Params.RmsNormEps;
        return Multiply(T("eh_proj"), [.. Norm(Values(weights.TokenEmbd, token), T("enorm"), eps), .. Norm(before, T("hnorm"), eps)]);
    }

    /// <summary>
    /// The block with scalar code for the last one of <paramref name="inputs"/>, which start at position <paramref name="first"/>: its probabilities for all tokens, and the
    /// hidden state for the next step.
    /// </summary>
    private static (double[] Probabilities, float[] Hidden) Reference(LlmWeights weights, List<float[]> inputs, int first)
    {
        var (hp, il) = (weights.Params, weights.Params.BlockCount);
        GgufTensorInfo T(string name) => weights.File.RequireTensor($"blk.{il}.{name}.weight");
        var (heads, kvHeads, headDim, eps, half) = (hp.HeadCount, hp.HeadCountKv(il), hp.HeadDim(il), hp.RmsNormEps, hp.RopeDimCount / 2);

        float[] Head(float[] row, int head, string norm, int position) // The part for one head, with its norm and its rotation
        {
            var v = Norm(row[(head * headDim)..((head + 1) * headDim)], T(norm), eps);
            for (var i = 0; i < half; i++)
            {
                var angle = position * Math.Pow(hp.RopeFreqBase, -(double)i / half);
                (v[i], v[i + half]) = ((float)(v[i] * Math.Cos(angle) - v[i + half] * Math.Sin(angle)), (float)(v[i] * Math.Sin(angle) + v[i + half] * Math.Cos(angle)));
            }
            return v;
        }

        var normed = inputs.Select(v => Norm(v, T("attn_norm"), eps)).ToArray();
        var keys = normed.Select((v, i) =>
        {
            var row = Multiply(T("attn_k"), v);
            return Enumerable.Range(0, kvHeads).Select(h => Head(row, h, "attn_k_norm", first + i)).ToArray();
        }).ToArray();
        var values = normed.Select(v => Multiply(T("attn_v"), v)).ToArray();
        var queries = Multiply(T("attn_q"), normed[^1]); // [head][query, gate]
        var result = new float[heads * headDim];
        for (var h = 0; h < heads; h++)
        {
            var query = Head(queries, 2 * h, "attn_q_norm", first + inputs.Count - 1);
            var kvHead = h / (heads / kvHeads);
            var scores = keys.Select(k => Math.Exp(query.Zip(k[kvHead], (a, b) => (double)a * b).Sum() / Math.Sqrt(headDim))).ToArray();
            for (var i = 0; i < headDim; i++)
            {
                var value = scores.Select((s, p) => s * values[p][kvHead * headDim + i]).Sum() / scores.Sum();
                result[h * headDim + i] = (float)(value / (1 + Math.Exp(-queries[(2 * h + 1) * headDim + i])));
            }
        }
        var x = inputs[^1].Zip(Multiply(T("attn_output"), result), (a, b) => a + b).ToArray();
        var input = Norm(x, T("post_attention_norm"), eps);
        var gated = Multiply(T("ffn_gate"), input).Zip(Multiply(T("ffn_up"), input), (g, u) => (float)(g / (1 + Math.Exp(-g)) * u)).ToArray();
        x = x.Zip(Multiply(T("ffn_down"), gated), (a, b) => a + b).ToArray();
        var hidden = Norm(x, T("nextn.shared_head_norm"), eps);
        var logits = Multiply(weights.OutputWeight, hidden);
        var best = logits.OrderDescending().Take(10).Sum(v => Math.Exp(v));
        return (logits.Select(v => Math.Exp(v) / best).ToArray(), hidden);
    }

    /// <summary>The normalized hidden state of the model after each token.</summary>
    private static float[][] States(LlmEngine engine, int[] tokens)
    {
        using var seq = engine.CreateSequence();
        var logits = new float[engine.Weights.Params.VocabSize];
        return tokens.Select(token =>
        {
            engine.ForwardTokens(seq, [token], logits);
            return seq.LastHidden.ToArray();
        }).ToArray();
    }

    /// <summary>
    /// Compare four drafts with the reference. The block of <paramref name="seq"/> must have rows from position <paramref name="first"/> on. An empty state in
    /// <paramref name="states"/> is one that the engine cannot know.
    /// </summary>
    private static double Compare(LlmEngine engine, LlmSequenceState seq, int[] tokens, float[][] states, int first)
    {
        var weights = engine.Weights;
        float[] Before(int position) => position > 0 && states[position - 1].Length > 0 ? states[position - 1] : new float[weights.Params.EmbeddingLength];
        var inputs = Enumerable.Range(first, seq.TokenCount - first).Select(p => Input(weights, tokens[p], Before(p))).ToList();
        var hidden = states[seq.TokenCount - 1];
        var token = 5 + seq.TokenCount % 50;
        var largest = 0.0;
        Assert.True(engine.BeginNextn(seq, token, 4));
        for (var step = 0; step < 4; step++)
        {
            inputs.Add(Input(weights, token, hidden));
            (var expected, hidden) = Reference(weights, inputs, first);
            token = engine.NextNextn([], 4, out var probability);
            largest = Math.Max(largest, Math.Max(Math.Abs(probability - expected[token]), expected.Max() - expected[token]));
        }
        return largest;
    }

    [Theory]
    [InlineData("qwen35-mtp", GgmlType.F32, KvCacheType.F32, true, 1e-4)]
    [InlineData("qwen35-equal-mtp", GgmlType.F32, KvCacheType.F16, false, 1e-3)]
    [InlineData("qwen35-mtp", GgmlType.Q8_0, KvCacheType.F32, true, 0.03)] // The kernels also quantize the input of a quantized matrix.
    public void DraftsAreEqualToAScalarReference(string arch, GgmlType type, KvCacheType kv, bool repack, double tolerance) => WithModel(arch, type, weights =>
    {
        using var engine = CreateEngine(weights, kv: kv, repack: repack);
        var tokens = RandomTokens(weights, 90, new Random(3));
        var states = States(engine, tokens);
        var logits = new float[weights.Params.VocabSize];
        // The numbers of tokens of the passes. A negative number is a pass without logits.
        foreach (var passes in (int[][])[[1], [5], [8], [40], [-40], [-40, 1], [-30, 20], [-3, -9, 3], [20, 1, 1, 7, 2], [-70, -5, 15]])
        {
            using var seq = engine.CreateSequence();
            foreach (var pass in passes) engine.ForwardTokens(seq, tokens.AsSpan(seq.TokenCount, Math.Abs(pass)), logits, computeLogits: pass > 0);
            Assert.Equal((0, seq.TokenCount), (seq.NextnStart, seq.NextnEnd));
            var difference = Compare(engine, seq, tokens, states, 0);
            Assert.True(difference < tolerance, $"passes {string.Join(' ', passes)}: {difference}");
        }
    });

    [Fact]
    public void TheRowsOfSharedPassesFollowInParts() => WithModel("qwen35-mtp", GgmlType.F32, weights =>
    {
        using var engine = CreateEngine(weights);
        var vocab = weights.Params.VocabSize;
        var tokens = RandomTokens(weights, 155, new Random(12));
        var states = States(engine, tokens);
        var logits = new float[vocab];
        using var seq = engine.CreateSequence();
        using var other = engine.CreateSequence();
        engine.ForwardTokens(seq, tokens.AsSpan(0, 11), logits);
        void Share(int count)
        {
            for (var i = 0; i < count; i++)
            {
                engine.ForwardBatchSingleToken([other, seq], [tokens[i], tokens[seq.TokenCount]], [new float[vocab], logits]);
                Assert.Equal(seq.TokenCount, seq.NextnEnd + seq.WaitingTokens.Length);
                Assert.InRange(seq.WaitingTokens.Length, 0, LlmEngine.MaxWaitingRows - 1);
                Assert.InRange(seq.HiddenCount, 1, LlmEngine.MaxWaitingRows);
            }
        }
        Share(85);
        Assert.Equal(11 + 64, seq.NextnEnd);
        var saved = seq.SaveRecurrentState(); // At token 96, with 21 waiting tokens
        Share(5);
        using (var fork = engine.ForkSequence(seq, saved)) Assert.InRange(Compare(engine, fork, tokens, states, 0), 0, 1e-3);
        engine.RewindSequence(seq, saved);
        Assert.Equal(21, seq.WaitingTokens.Length);
        Share(2); // Fewer tokens than the 5 removed ones
        using (var fork = engine.ForkSequence(seq))
        {
            engine.ForwardTokens(fork, tokens.AsSpan(fork.TokenCount, 3), logits);
            Assert.InRange(Compare(engine, fork, tokens, states, 0), 0, 1e-3);
        }
        engine.RewindSequence(seq, saved);
        Share(2);
        engine.ForwardTokens(seq, tokens.AsSpan(seq.TokenCount, 3), logits);
        Assert.InRange(Compare(engine, seq, tokens, states, 0), 0, 1e-3);
        engine.RewindSequence(seq, saved);
        Share(9);
        Assert.InRange(Compare(engine, seq, tokens, states, 0), 0, 1e-3);
        Assert.Equal(0, seq.NextnStart);
        Assert.True(other.WaitingTokens.Length > 0);
        engine.RewindSequence(other, 0);
        Assert.Equal(0, other.WaitingTokens.Length);
        Share(3);
        Assert.Equal((0, 3), (other.WaitingStart, other.WaitingTokens.Length));
        Assert.InRange(Compare(engine, other, tokens, states, 0), 0, 1e-3);
    });

    [Fact]
    public void RowsBeforeAGapAreNotUsed() => WithModel("qwen35-mtp", GgmlType.F32, weights =>
    {
        using var engine = CreateEngine(weights);
        var vocab = weights.Params.VocabSize;
        var tokens = RandomTokens(weights, 60, new Random(8));
        var states = States(engine, tokens);
        var logits = new float[vocab];
        float[][] Without(int position) => [.. states.Select((s, p) => p == position ? [] : s)];
        void Check(LlmSequenceState s, float[][] known, int first)
        {
            Assert.InRange(Compare(engine, s, tokens, known, first), 0, 1e-3);
            Assert.Equal(first, s.NextnStart);
        }

        using var seq = engine.CreateSequence();
        engine.ForwardTokens(seq, tokens.AsSpan(0, 20), logits);
        using (var fork = engine.ForkSequence(seq))
        {
            Check(fork, states, 0);
            Assert.NotNull(fork.Vocabulary);
            Assert.NotSame(seq.Vocabulary, fork.Vocabulary);
        }

        // The rows of shared passes are written later: at the start of the next draft, or before the next pass of the sequence alone.
        using var other = engine.CreateSequence();
        engine.ForwardTokens(other, tokens.AsSpan(30, 10), logits);
        for (var i = 20; i < 23; i++) engine.ForwardBatchSingleToken([seq, other], [tokens[i], tokens[i + 20]], [logits, new float[vocab]]);
        Assert.Equal((20, 3), (seq.NextnEnd, seq.WaitingTokens.Length));
        using (var fork = engine.ForkSequence(seq)) Check(fork, states, 0);
        using (var fork = engine.ForkSequence(seq))
        {
            engine.ForwardTokens(fork, tokens.AsSpan(23, 9), logits);
            Check(fork, states, 0);
        }
        engine.ForwardTokens(seq, tokens.AsSpan(23, 9), logits);
        Check(seq, states, 0);
        using (var fork = engine.ForkSequence(seq)) Check(fork, states, 0);

        // A snapshot has no rows and no hidden state.
        using (var restored = LlmSequenceState.DeserializeCheckpoint(weights.Params, Context, seq.SerializeCheckpoint(seq.TokenCount)))
        {
            Assert.False(engine.BeginNextn(restored, 5, 1));
            engine.ForwardTokens(restored, tokens.AsSpan(32, 8), logits);
            Check(restored, Without(31), 32);
        }

        // The rows of removed tokens are not valid again.
        var saved = seq.SaveRecurrentState();
        engine.ForwardTokens(seq, tokens.AsSpan(40, 12), logits);
        using (var fork = engine.ForkSequence(seq, saved))
        {
            engine.ForwardTokens(fork, tokens.AsSpan(32, 10), logits);
            Check(fork, Without(31), 0);
        }
        engine.RewindSequence(seq, saved);
        Assert.False(engine.BeginNextn(seq, 5, 1));
        engine.ForwardTokens(seq, tokens.AsSpan(32, 10), logits);
        Check(seq, Without(31), 0);
        engine.RewindSequence(seq, 0);
        engine.ForwardTokens(seq, tokens.AsSpan(0, 4), logits);
        Check(seq, states, 0);
    });

    // =========================================================================
    // Part of the vocabulary
    // =========================================================================

    [Fact]
    public void TheSearchReadsAsManyRowsAsATextNeeds()
    {
        const int count = 248_320, small = 1 << 16, large = 1 << 17;
        const double time = 0.15 / count; // As with Qwen3.5-0.8B: a search in all rows needs 15 % of the time of a pass.
        static VocabularyUse Use(Func<int, int> token, int tokens = 400)
        {
            var use = new VocabularyUse();
            for (var i = 0; i < tokens; i++) use.Add(token(i));
            return use;
        }
        Assert.Equal(small, new VocabularyUse().GetRows(count, time));
        Assert.Equal(small, Use(i => i).GetRows(count, time));
        Assert.Equal(small, Use(i => i % 10 == 0 ? small + i : i).GetRows(count, time));
        Assert.Equal(large, Use(i => i % 2 == 0 ? small + i : i).GetRows(count, time));
        Assert.Equal(count, Use(i => i % 2 == 0 ? large + i : i).GetRows(count, time));
        Assert.Equal(small, Use(i => i % 2 == 0 ? large + i : i).GetRows(count, 10 * time)); // The time of the search is more important than all drafts.
        Assert.Equal(count, Use(i => i % 10 == 0 ? large + i : i).GetRows(count, time / 10));
        Assert.Equal(small, Use(i => large + i % 200).GetRows(count, time)); // A few tokens again and again
        Assert.Equal(count, Use(i => large + i % 300, 3000).GetRows(count, time)); // More than the list can keep

        // The language of a text can change.
        Assert.Equal(count, Use(i => i < 200 ? i : large + i, 250).GetRows(count, time));
        Assert.Equal(small, Use(i => i > 200 ? i : large + i).GetRows(count, time));

        foreach (var rows in new[] { 1000, small, small + 8, large, large + 8 }) Assert.InRange(Use(i => large + i).GetRows(rows, time), rows - 8, rows);
    }

    [Fact]
    public void TheLastRareTokensAreKept()
    {
        const int small = VocabularyUse.SmallPart, large = VocabularyUse.LargePart;
        static int[] Kept(VocabularyUse use, int rows)
        {
            var list = new int[VocabularyUse.MaxTokens];
            return [.. list[..use.CopyTokens(rows, list)].Order()];
        }
        var use = new VocabularyUse();
        foreach (var token in new[] { 5, small - 1, small, large - 1, large, large + 5, large, small }) use.Add(token);
        Assert.Equal([small, large - 1, large, large + 5], Kept(use, small));
        Assert.Equal([large, large + 5], Kept(use, large));
        Assert.Empty(Kept(use, 200_000));

        var copy = use.Clone();
        Assert.Equal(Kept(use, small), Kept(copy, small));
        Assert.Equal((large, small), (copy.GetRows(large, 2e-6), new VocabularyUse().GetRows(large, 2e-6)));
        for (var i = 0; i < 1000; i++) copy.Add(large + 10 + i);
        Assert.Equal(Enumerable.Range(large + 754, 256), Kept(copy, small));
        copy.Add(small); // It is not in the list any more, thus it replaces the oldest one.
        Assert.Equal([small, .. Enumerable.Range(large + 755, 255)], Kept(copy, small));
        Assert.Equal([small, large - 1, large, large + 5], Kept(use, small));
        Assert.Equal((small, large), (use.GetRows(large, 3e-6), copy.GetRows(large, 3e-6))); // The copy has its own statistics.
    }

    [Fact]
    public void ASearchInTheFirstRowsAlsoFindsTheKeptTokens() => WithModel("qwen35-mtp", GgmlType.Q8_0, weights =>
    {
        const int part = VocabularyUse.SmallPart;
        using var engine = CreateEngine(weights);
        using var full = CreateEngine(weights);
        full.NextnSearch.Rows = weights.Params.VocabSize;
        var rng = new Random(4);
        var (logits, all) = (new float[weights.Params.VocabSize], new float[weights.Params.VocabSize]);
        int kept = 0, first = 0, wrong = 0, parts = 0;
        for (var run = 0; run < 24; run++)
        {
            // Few different tokens at first, so that the sketch does not exist. A half of them is not in the first rows.
            var prompt = Enumerable.Range(0, 20).Select(i => i % 2 == 0 ? 4 + i : weights.Params.VocabSize - 1 - i).ToArray();
            if (run >= 12) prompt = [.. prompt, .. RandomTokens(weights, 40, rng)];
            // The automatic number of rows is the first part only if a text does not often use other tokens for the first time.
            engine.NextnSearch.Rows = run % 2 != 0 ? null : run % 4 == 0 ? part : 2048;
            if (run % 2 != 0) prompt = [.. prompt, .. Enumerable.Range(0, 96).Select(i => 4 + i % 10 * 2)];
            using var seq = engine.CreateSequence();
            using var other = full.CreateSequence();
            engine.ForwardTokens(seq, prompt, logits);
            full.ForwardTokens(other, prompt, logits);
            Assert.Equal(run >= 12, weights.OutputSketches.IsComplete);
            if (run == 12) weights.OutputSketches.WaitForBuild();
            Assert.Equal(run >= 12, weights.OutputSketches.Sketch != null);
            var list = prompt.Where(t => t >= part).ToHashSet();
            for (var step = 0; step < 4; step++)
            {
                var token = rng.Next(4, 60);
                Assert.True(full.BeginNextn(other, token, 1));
                var complete = full.NextNextn([], 4, out _);
                MatVec(weights, full.NextnState, all);
                if (run < 12) Assert.Equal(all.AsSpan().IndexOf(all.Max()), complete);
                if (step % 2 == 0) // The text had the best token of the other rows.
                {
                    var rare = Enumerable.Range(part, all.Length - part).MaxBy(t => all[t]);
                    seq.Vocabulary.Add(rare);
                    list.Add(rare);
                }
                Assert.True(engine.BeginNextn(seq, token, 1));
                var actual = engine.NextNextn([], 4, out var probability);
                Assert.True(SameBits(full.NextnState, engine.NextnState)); // The search has no effect on the block.
                var rows = engine.NextnSearch.LastRows;
                Assert.Equal(engine.NextnSearch.Rows ?? (rows == all.Length ? rows : part), rows);
                if (rows < all.Length) parts++;
                var best = Enumerable.Range(0, rows).Concat(list).OrderByDescending(t => all[t]).Take(10).ToArray();
                var expected = 1 / best.Sum(t => Math.Exp(all[t] - all[best[0]]));
                Assert.True(actual < rows || list.Contains(actual));
                if (actual != best[0]) wrong++;
                else Assert.InRange(probability, expected * 0.9999, run < 12 ? expected * 1.0001 : 1);
                if (best[0] >= part) kept++;
                else first++;
            }
        }
        Assert.InRange(parts, 72, 95);
        Assert.InRange(kept, 10, 86);
        Assert.InRange(first, 10, 86);
        Assert.InRange(wrong, 0, 4); // Only the sketch can hide the best token of a random model.
    }, vocab: VocabularyUse.SmallPart + 4096);

    private static unsafe void MatVec(LlmWeights weights, ReadOnlySpan<float> state, float[] logits)
    {
        fixed (float* x = state, y = logits) CpuTensorOps.MatVec(weights.OutputWeight, x, y, threads: 4);
    }

    // =========================================================================
    // Use in the decoder
    // =========================================================================

    [Theory]
    [InlineData("qwen35-mtp", GgmlType.F32, KvCacheType.F32, true)]
    [InlineData("qwen35-mtp", GgmlType.Q8_0, KvCacheType.F16, true)]
    [InlineData("qwen35-equal-mtp", GgmlType.Q4_K, KvCacheType.F32, true)]
    [InlineData("qwen35-equal-mtp", GgmlType.Q4_K, KvCacheType.F32, false)]
    [InlineData("qwen35-mtp", GgmlType.Q8_0, KvCacheType.F32, true, VocabularyUse.SmallPart + 4096)] // Searches a part of the vocabulary, and uses a sketch
    public void TheModelKeepsItsBitsAndTheRowsDoNotDependOnTheDrafts(string arch, GgmlType type, KvCacheType kv, bool repack, int size = 64) => WithModel(arch, type, weights =>
    {
        using var plain = CreateEngine(weights, prediction: false, kv, repack);
        using var engine = CreateEngine(weights, kv: kv, repack: repack);
        var vocab = weights.Params.VocabSize;
        var rng = new Random(5);
        int drafted = 0, accepted = 0, lookups = 0;
        for (var run = 0; run < 16; run++)
        {
            var prompt = RandomTokens(weights, rng.Next(1, 70), rng);
            var steps = rng.Next(1, 90);
            using var expected = plain.CreateSequence();
            using var single = engine.CreateSequence(); // With the block, but without drafts
            using var actual = engine.CreateSequence();
            var (logits, unused, first) = (new float[vocab], new float[vocab], new float[vocab]);
            var part = rng.Next(0, prompt.Length);
            foreach (var tokens in (int[][])[prompt[..part], prompt[part..]])
            {
                plain.ForwardTokens(expected, tokens, logits, computeLogits: tokens.Length > prompt.Length / 2);
                engine.ForwardTokens(single, tokens, unused, computeLogits: tokens.Length > prompt.Length / 2);
                engine.ForwardTokens(actual, tokens, first, computeLogits: tokens.Length > prompt.Length / 2);
            }
            Assert.True(SameBits(logits, first), $"prompt of run {run}");
            engine.DraftCost.Fixed = run % 2 == 0 ? 0f : 0.02f;
            var decoder = new SpeculativeDecoder(engine, actual, prompt, first);
            for (var step = 0; step < steps; step++)
            {
                // The caller accepts most of the drafts, or repeats the prompt. A grammar can limit its choice.
                if (decoder.Pending.Length > 0 && !decoder.UsesModel) lookups++;
                var token = run % 4 == 3 ? prompt[step % prompt.Length] : decoder.Pending.Length > 0 && rng.Next(5) != 0 ? decoder.Pending[0] : rng.Next(4, vocab);
                int[] next = rng.Next(4) == 0 ? [rng.Next(4, vocab), rng.Next(4, vocab)] : [];
                plain.ForwardTokens(expected, [token], logits);
                engine.ForwardTokens(single, [token], unused);
                decoder.Advance(token, steps - step, next);
                if (next.Length == 0) Assert.True(SameBits(logits, decoder.Logits), $"run {run}, step {step}");
                else foreach (var t in next) Assert.Equal(logits[t], decoder.Logits[t]);
                if (rng.Next(12) != 0) continue;
                decoder.Finish();
                CompareSequences();
            }
            decoder.Finish();
            CompareSequences();
            drafted += decoder.DraftedTokens;
            accepted += decoder.AcceptedTokens;

            void CompareSequences()
            {
                SmallBatchDecodeTests.AssertSameState(expected, actual, $"run {run}");
                Assert.Equal((0, expected.TokenCount), (actual.NextnStart, actual.NextnEnd));
                SmallBatchDecodeTests.AssertSameRows(single.NextnKv, actual.NextnKv, expected.TokenCount, $"run {run}, rows of the block");
                Assert.True(SameBits(single.LastHidden, actual.LastHidden));
            }
        }
        Assert.InRange(accepted, 100, drafted - 100); // Both outcomes of a draft occurred.
        Assert.InRange(lookups, 30, accepted);
        Assert.Equal(size > 64, weights.OutputSketches?.IsComplete == true);
    }, vocab: size);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheLookupMustBeSureBesideTheBlock(bool prediction) => WithModel("qwen35-mtp", GgmlType.F32, weights =>
    {
        using var engine = CreateEngine(weights, prediction);
        engine.DraftCost.Fixed = 0.001f;
        int[] text = [.. Enumerable.Range(5, 20)], prompt = [.. text, 40, .. text[..2]];
        using var seq = engine.CreateSequence();
        var logits = new float[weights.Params.VocabSize];
        engine.ForwardTokens(seq, prompt, logits);
        var decoder = new SpeculativeDecoder(engine, seq, prompt, logits);
        decoder.Advance(text[2], 20);
        if (prediction) Assert.True(decoder.UsesModel || decoder.Pending.IsEmpty); // The text has repeated only three tokens.
        else Assert.Equal(text[3..9], decoder.Pending);
        for (var i = 3; i < 13; i++) decoder.Advance(text[i], 20);
        Assert.False(decoder.UsesModel);
        Assert.Equal(text[13..16], decoder.Pending); // The pass of the token 9 had six drafts.
    });

    [Theory]
    [InlineData("nextn.eh_proj")]
    [InlineData("nextn.enorm")]
    [InlineData("nextn.hnorm")]
    [InlineData("nextn.shared_head_norm")]
    [InlineData("attn_norm")]
    [InlineData("attn_q.")]
    [InlineData("attn_k_norm")]
    [InlineData("post_attention_norm")]
    [InlineData("ffn_down")]
    public void ABlockWithoutOneOfItsTensorsIsNotUsed(string tensor) => WithModel("qwen35-mtp", GgmlType.F32, weights =>
    {
        Assert.Null(weights.Nextn);
        using var engine = CreateEngine(weights);
        Assert.False(engine.HasDraftModel);
        using var seq = engine.CreateSequence();
        var logits = new float[weights.Params.VocabSize];
        engine.ForwardTokens(seq, [5, 6, 7], logits);
        Assert.DoesNotContain(logits, float.IsNaN);
    }, data =>
    {
        var name = Encoding.ASCII.GetBytes($"blk.4.{tensor}");
        var at = data.AsSpan().IndexOf(name);
        Assert.True(at > 0);
        data[at + name.Length - 1] = (byte)'x';
    });
}
