// Purpose: prove that speculative decoding by n-gram lookup is invisible except for its speed.
// Responsibilities: compare the drafter with a dictionary reference, and compare logits, KV rows and token counts of the decoder with token-by-token decode.
// Design intent: the choices of the caller are free, so scripted token sequences cover accepted, partly accepted and rejected drafts at every length.
using System.Diagnostics;
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed class NgramDrafterTests
{
    private const float LowCost = 0.001f;

    private static int[] Draft(NgramDrafter drafter, int length = 6, float cost = LowCost)
    {
        var buffer = new int[length];
        return buffer[..drafter.Draft(buffer, cost)];
    }

    [Fact]
    public void ContinuesTextThatWasSeenBefore()
    {
        int[] text = [10, 11, 12, 13, 14, 15, 16, 17, 18];
        var drafter = new NgramDrafter([.. text, 99, 10]);
        Assert.Empty(Draft(drafter)); // One known token is not a context.
        drafter.Append(11);
        Assert.Equal([12, 13, 14, 15, 16, 17], Draft(drafter));
        Assert.Equal([12, 13], Draft(drafter, length: 2));
        Assert.Empty(Draft(drafter, length: 0));
        drafter.Append(12);
        Assert.Equal([13, 14, 15, 16, 17, 18], Draft(drafter));
        drafter.Append(98);
        Assert.Empty(Draft(drafter));
    }

    [Fact]
    public void DoesNotDraftWithoutRepetition()
    {
        var drafter = new NgramDrafter([]);
        Assert.Empty(Draft(drafter));
        for (var i = 0; i < 5000; i++)
        {
            drafter.Append(i);
            Assert.Empty(Draft(drafter));
        }
    }

    [Fact]
    public void PrefersTheLongestContextAndTheMostFrequentContinuation()
    {
        var drafter = new NgramDrafter([1, 2, 3, 40, 1, 2, 3, 40, 1, 2, 3, 40, 7, 2, 3, 50, 7, 2, 3, 50, 8, 1, 2, 3]);
        Assert.Equal(40, Draft(drafter, 1)[0]); // [1 2 3]
        drafter = new NgramDrafter([1, 2, 3, 40, 1, 2, 3, 40, 1, 2, 3, 40, 7, 2, 3, 50, 7, 2, 3, 50, 8, 7, 2, 3]);
        Assert.Equal(50, Draft(drafter, 1)[0]); // [7 2 3], although 40 is more frequent after [2 3]
        drafter = new NgramDrafter([1, 2, 3, 40, 1, 2, 3, 40, 1, 2, 3, 40, 7, 2, 3, 50, 7, 2, 3, 50, 8, 9, 2, 3]);
        Assert.Equal(40, Draft(drafter, 1)[0]); // [2 3]
    }

    [Fact]
    public void GivesOnlySureDraftsBesideADraftModel()
    {
        static int[] Sure(NgramDrafter drafter, int length = 6, float cost = LowCost)
        {
            var buffer = new int[length];
            return buffer[..drafter.Draft(buffer, cost, onlySure: true)];
        }
        int[] text = [.. Enumerable.Range(10, 20)];
        var drafter = new NgramDrafter([.. text, 99, 10, 11]);
        Assert.Empty(Sure(drafter)); // Tokens after a context that was seen only once are not sure before some correct predictions.
        Assert.Equal(6, Draft(drafter).Length);
        foreach (var token in text[2..10]) drafter.Append(token);
        Assert.Equal(text[10..16], Sure(drafter));
        Assert.Equal(text[10..13], Sure(drafter, length: 3));
        Assert.Empty(Sure(drafter, length: 2)); // Too short
        Assert.Equal(2, Draft(drafter, length: 2).Length);
        Assert.Empty(Sure(drafter, cost: 0.6f));
        Assert.NotEmpty(Draft(drafter, cost: 0.6f));
        drafter.Append(98);
        Assert.Empty(Sure(drafter));

        // Six tokens with 75 % for each of the first ones: the pass would give more than three tokens on average, but the draft model probably knows more.
        drafter = new NgramDrafter([.. text, 99, .. text, 98, 10, 11]);
        drafter.Append(12);
        Assert.Empty(Sure(drafter));
        Assert.Equal(6, Draft(drafter).Length);
        foreach (var token in text[3..6]) drafter.Append(token);
        Assert.Equal(text[6..12], Sure(drafter)); // 85 %
    }

    [Fact]
    public void DraftsLessWhenTokensAreExpensiveOrPredictionsFail()
    {
        // The same pair always has another continuation, so no prediction is ever correct.
        var drafter = new NgramDrafter([]);
        for (var i = 0; i < 40; i++)
            foreach (var token in new[] { 1, 2, 1000 + i }) drafter.Append(token);
        drafter.Append(1);
        drafter.Append(2);
        Assert.Empty(Draft(drafter, cost: 0.1f));

        // A loop is predictable, and the first drafts are accepted with more certainty than the last.
        drafter = new NgramDrafter([]);
        for (var i = 0; i < 40; i++) drafter.Append(i % 5);
        Assert.Equal([0, 1, 2, 3, 4, 0], Draft(drafter, cost: 0.4f));
        Assert.Empty(Draft(drafter, cost: 0.9f));
    }

    /// <summary>Dictionary implementation of the lookup, without hash collisions or table growth.</summary>
    private sealed class Reference
    {
        private readonly Dictionary<(int, int, int, int, int), List<(int Token, int Count)>> _table = [];
        private readonly List<int> _history = [];

        private static (int, int, int, int, int) Key(List<int> h, int order) =>
            (order, h[^1], h[^2], order > 2 ? h[^3] : 0, order > 3 ? h[^4] : 0);

        public void Append(int token)
        {
            for (var order = 2; order <= Math.Min(4, _history.Count); order++)
            {
                if (!_table.TryGetValue(Key(_history, order), out var top)) _table[Key(_history, order)] = top = [];
                var at = top.FindIndex(e => e.Token == token);
                if (at < 0)
                {
                    if (top.Count == 2) top.RemoveAt(1);
                    top.Add((token, 1));
                    at = top.Count - 1;
                }
                else
                {
                    top[at] = (token, top[at].Count + 1);
                }
                if (at == 1 && top[1].Count >= top[0].Count) (top[0], top[1]) = (top[1], top[0]);
            }
            _history.Add(token);
        }

        public int? Predict()
        {
            for (var order = Math.Min(4, _history.Count); order >= 2; order--)
                if (_table.TryGetValue(Key(_history, order), out var top)) return top[0].Token;
            return null;
        }
    }

    [Theory]
    [InlineData(3)]
    [InlineData(12)]
    [InlineData(60)]
    public void MatchesADictionaryReferenceWhileTheTableGrows(int alphabet)
    {
        var rng = new Random(alphabet);
        var drafter = new NgramDrafter([]);
        var reference = new Reference();
        var predictions = 0;
        for (var i = 0; i < 20_000; i++)
        {
            var token = rng.Next(alphabet) * (rng.Next(3) == 0 ? 1 : 70_001);
            drafter.Append(token);
            reference.Append(token);
            // The lowest possible cost: every prediction is a draft.
            var draft = Draft(drafter, 1, cost: 0f);
            Assert.Equal(reference.Predict(), draft.Length == 0 ? null : draft[0]);
            predictions += draft.Length;
        }
        Assert.True(predictions > 1000);
    }

    // ---- The texts of the other sequences ----

    private static NgramDrafter Generate(SharedNgrams shared, params int[] tokens)
    {
        var drafter = new NgramDrafter([], shared);
        foreach (var token in tokens) drafter.Append(token);
        return drafter;
    }

    [Fact]
    public void ContinuesTheTextsOfOtherSequences()
    {
        var shared = new SharedNgrams();
        Generate(shared, 10, 11, 12, 13);
        Assert.Equal([11, 12, 13], Draft(Generate(shared, 10))); // One token is a context here.
        Assert.Empty(Draft(Generate(shared, 10), cost: 0.2f)); // Few predictions of an unknown text are correct...
        for (var i = 0; i < 100; i++) Generate(shared, 10, 11, 12, 13);
        Assert.Equal([11, 12, 13], Draft(Generate(shared, 10), cost: 0.2f)); // ...but this model repeats its texts.
        Assert.Equal(13, Draft(Generate(shared, 90, 11, 12), 1)[0]);

        // The longest known context decides, up to three tokens.
        for (var i = 0; i < 9; i++)
        {
            Generate(shared, 31, 32, 33, 40);
            if (i % 2 == 0) Generate(shared, 37, 32, 33, 50);
        }
        Assert.Equal(40, Draft(Generate(shared, 91, 32, 33), 1, cost: 0f)[0]);
        Assert.Equal(50, Draft(Generate(shared, 37, 32, 33), 1, cost: 0f)[0]);

        // If the text of the sequence has another continuation, the more probable one is used.
        int Continue(SharedNgrams texts)
        {
            var drafter = new NgramDrafter([10, 11, 20, 10], texts);
            drafter.Append(11);
            return Draft(drafter, 1)[0];
        }
        Assert.Equal(12, Continue(shared));
        shared = new SharedNgrams();
        Generate(shared, 10, 11, 12);
        Assert.Equal(20, Continue(shared));
    }

    [Fact]
    public void OnlyFrequentAndCertainContinuationsOfOtherTextsAreUsed()
    {
        // The token after 10 is always the same, and the one after 20 is one of eight. Each new token comes twice, with different continuations.
        var shared = new SharedNgrams();
        var rng = new Random(1);
        for (var i = 0; i < 400; i++)
        {
            Generate(shared, 10, 11);
            Generate(shared, 20, 21 + rng.Next(8));
            Generate(shared, 1000 + i, 2000 + i);
            Generate(shared, 1000 + i, 3000 + i);
        }
        Generate(shared, 4000, 4001);
        Assert.Equal([11], Draft(Generate(shared, 10), cost: 0.3f));
        Assert.Empty(Draft(Generate(shared, 20), cost: 0.3f));
        Assert.Empty(Draft(Generate(shared, 4000), cost: 0.3f));
        Assert.Equal([4001], Draft(Generate(shared, 4000), cost: 0f)); // It is known, but probably wrong.
    }

    [Fact]
    public void OtherSequencesDoNotSeeAPrompt()
    {
        var shared = new SharedNgrams();
        var drafter = new NgramDrafter([10, 11, 12, 13, 10, 11], shared);
        Assert.Equal(12, Draft(drafter, 1)[0]);
        Assert.Empty(Draft(Generate(shared, 10)));
        Assert.Empty(Draft(Generate(shared, 10, 11)));
    }

    [Fact]
    public void SimultaneousSequencesCanShareTheirTexts()
    {
        var shared = new SharedNgrams();
        Parallel.For(0, 16, seed =>
        {
            var rng = new Random(seed);
            var drafter = new NgramDrafter([], shared);
            for (var i = 0; i < 20_000; i++)
            {
                drafter.Append(rng.Next(3) == 0 ? rng.Next(100_000) : i % 50);
                foreach (var token in Draft(drafter, cost: 0.01f)) Assert.InRange(token, 0, 99_999);
            }
        });
        Assert.Equal([8, 9, 10], Draft(Generate(shared, 5, 6, 7), 3, cost: 0f));

        // No observation is lost: 21 is a little more frequent than 22.
        Parallel.For(0, 16, _ =>
        {
            for (var i = 0; i < 5000; i++) Learn(21);
        });
        for (var i = 0; i < 16 * 5000 - 100; i++) Learn(22);
        Assert.Equal(21, Draft(Generate(shared, 20), 1, cost: 0f)[0]);

        void Learn(int next)
        {
            var context = new NgramContext();
            context.Push(20);
            shared.Learn(context, next);
        }
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(1, 3)]
    [InlineData(2, 4)]
    public void AFullTableForgetsRareContexts(int minOrder, int maxOrder)
    {
        const int Length = 1024;
        var table = new NgramTable(minOrder, maxOrder, 64, Length);
        var rng = new Random(1);
        var context = new NgramContext();
        int known = 0, rare = 0;
        for (var i = 0; i < 40_000; i++)
        {
            // Each round has the phrase 1 2 3 4 5 and then 11 new tokens.
            var token = i % 16 < 5 ? 1 + i % 16 : 1000 + i;
            if (i > 1000 && i % 16 == 4)
            {
                Assert.True(table.Find(context, out var entry) >= minOrder);
                Assert.Equal(5, entry.First);
                known++;
            }
            table.Learn(context, token);
            context.Push(token);
        }
        Assert.Equal(Length, table.Length);
        for (var i = 1000; i < 41_000; i++)
        {
            var old = new NgramContext();
            for (var k = maxOrder - 1; k >= 0; k--) old.Push(i - k);
            if (table.Find(old, out _) > 0) rare++;
        }
        Assert.InRange(rare, 1, Length);
        Assert.True(known > 2000);
    }
}

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class SpeculativeDecoderTests
{
    [Theory]
    [InlineData("llama")]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    [InlineData("lfm2")]
    public void PassesOfTheCallerAndOfTheDecoderCanAlternate(string arch) => WithModel(arch, GgmlType.Q4_K, engine =>
    {
        var rng = new Random(7);
        var pattern = Enumerable.Range(0, 9).Select(_ => rng.Next(3, 60)).ToArray();
        var prompt = Enumerable.Range(0, 27).Select(i => pattern[i % pattern.Length]).ToArray();
        var expected = new float[engine.Weights.Params.VocabSize];
        var logits = new float[expected.Length];
        using var plain = engine.CreateSequence();
        using var seq = engine.CreateSequence();
        engine.ForwardTokens(plain, prompt, expected);
        engine.ForwardTokens(seq, prompt, logits);
        engine.DraftCost.Fixed = 0f;
        var decoder = new SpeculativeDecoder(engine, seq, prompt, logits);
        for (var i = 0; i < 90; i++)
        {
            var token = i % 17 == 16 ? rng.Next(3, 60) : pattern[i % pattern.Length];
            engine.ForwardTokens(plain, [token], expected);
            if (i % 5 < 2) decoder.Advance(token, 90 - i);
            else if (!decoder.AdvanceWithoutPass(token)) engine.ForwardTokens(seq, [token], logits);
            Assert.True(SameBits(expected, decoder.Logits), $"token {i}");
        }
        decoder.Finish();
        Assert.True(decoder.AcceptedTokens > 0);
        AssertSameSequence(plain, seq);
    });

    [Fact]
    public void TheNextTextHasDraftsFromTheLastOne() => WithModel("llama", GgmlType.Q4_K, engine =>
    {
        Assert.Equal(new DraftCost(4).TokenCost, engine.DraftCost.TokenCost); // The first estimate is for the threads of this engine.
        engine.DraftCost.Fixed = 0f;
        int Decode(int first)
        {
            var expected = new float[engine.Weights.Params.VocabSize];
            var logits = new float[expected.Length];
            using var plain = engine.CreateSequence();
            using var seq = engine.CreateSequence();
            engine.ForwardTokens(plain, [first], expected);
            engine.ForwardTokens(seq, [first], logits);
            var decoder = new SpeculativeDecoder(engine, seq, [first], logits);
            for (var token = 10; token < 40; token++)
            {
                engine.ForwardTokens(plain, [token], expected);
                decoder.Advance(token, 40 - token);
                Assert.True(SameBits(expected, decoder.Logits), $"token {token}");
            }
            decoder.Finish();
            AssertSameSequence(plain, seq);
            return decoder.AcceptedTokens;
        }
        Assert.Equal(0, Decode(5)); // No token comes twice in this text.
        Assert.InRange(engine.DraftCost.SingleTime, 1, double.MaxValue);
        Assert.InRange(Decode(6), 20, 30);
    });

    private const int Context = 160;

    private static void WithModel(string arch, GgmlType type, Action<LlmEngine> test)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"speculative-{arch}-{type}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type);
            using var weights = LlmWeights.Load(path);
            var options = new LlmEngineOptions { MaxContextTokens = Context, DecodeThreads = 4, BatchThreads = 3, MultiTokenPrediction = arch.EndsWith("-mtp", StringComparison.Ordinal) };
            using var engine = new LlmEngine(weights, options);
            Assert.Equal(options.MultiTokenPrediction, engine.HasDraftModel);
            test(engine);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static bool SameBits(ReadOnlySpan<float> a, ReadOnlySpan<float> b) =>
        MemoryMarshal.AsBytes(a).SequenceEqual(MemoryMarshal.AsBytes(b));

    private static void AssertSameSequence(LlmSequenceState expected, LlmSequenceState actual) => SmallBatchDecodeTests.AssertSameState(expected, actual, "sequence");

    [Fact]
    public void AnEngineCanKeepTheTextsOfItsSequencesSeparate() => WithModel("llama", GgmlType.F32, first =>
    {
        foreach (var share in (bool[])[true, false])
        {
            using var engine = new LlmEngine(first.Weights, new LlmEngineOptions { MaxContextTokens = Context, DecodeThreads = 4, BatchThreads = 3, ShareLookup = share });
            engine.DraftCost.Fixed = 0f;
            Assert.Equal(share, engine.SharedNgrams != null);
            Assert.Equal(0, CountDrafts([5, 6, 7, 8, 9, 10], [20])); // Nothing repeats itself.
            Assert.Equal(share, CountDrafts([5, 6, 7, 8, 9, 10], [21]) > 0);
            Assert.True(CountDrafts([11, 12, 13, 14, 12, 13, 14, 12], [22]) > 0); // A text that repeats itself has drafts in each case.

            int CountDrafts(int[] text, int[] prompt)
            {
                using var seq = engine.CreateSequence();
                var logits = new float[engine.Weights.Params.VocabSize];
                engine.ForwardTokens(seq, prompt, logits);
                var decoder = new SpeculativeDecoder(engine, seq, prompt, logits);
                for (var i = 0; i < text.Length; i++) decoder.Advance(text[i], text.Length - i);
                decoder.Finish();
                return decoder.DraftedTokens;
            }
        }
    });

    /// <summary>The first text of an engine can have a grammar that permits few tokens at each position, so that no pass with all logits measures the cost of a draft.</summary>
    [Fact]
    public void ATextWithAGrammarHasDraftsInANewEngine() => WithModel("llama", GgmlType.F32, engine =>
    {
        int[] permitted = [5, 6, 7];
        var logits = new float[engine.Weights.Params.VocabSize];
        using var seq = engine.CreateSequence();
        engine.ForwardTokens(seq, [20], logits);
        var decoder = new SpeculativeDecoder(engine, seq, [20], logits);
        for (var i = 0; i < 30 && decoder.DraftedTokens == 0; i++) decoder.Advance(5 + i % 3, 40 - i, LogitSelection.Only(permitted));
        Assert.True(decoder.DraftedTokens > 0);
    });

    public static TheoryData<string, GgmlType> Models() => new()
    {
        { "llama", GgmlType.F32 }, { "llama", GgmlType.Q4_K }, { "qwen2", GgmlType.Q8_0 }, { "qwen3", GgmlType.Q4_K }, { "qwen3", GgmlType.Q6_K }, { "gemma4", GgmlType.Q4_K },
        { "qwen35", GgmlType.F32 }, { "qwen35", GgmlType.Q4_K }, { "qwen35-equal", GgmlType.F32 }, { "qwen35-equal", GgmlType.Q4_K }, { "lfm2", GgmlType.Q8_0 }, { "lfm2", GgmlType.Q4_K },
        { "qwen35-mtp", GgmlType.F32 }, { "qwen35-equal-mtp", GgmlType.Q4_K }
    };

    [Theory]
    [MemberData(nameof(Models))]
    public void LogitsAndSequenceHaveTheBitsOfTokenByTokenDecode(string arch, GgmlType type) => WithModel(arch, type, engine =>
    {
        var vocab = engine.Weights.Params.VocabSize;
        var rng = new Random(5);
        int drafted = 0, accepted = 0;
        for (var run = 0; run < 24; run++)
        {
            // A repeated phrase with random interruptions; every fourth sequence is random only.
            var phrase = new int[rng.Next(3, 12)];
            for (var i = 0; i < phrase.Length; i++) phrase[i] = rng.Next(4, vocab);
            var noise = run % 4 == 3 ? 1.0 : 0.03 * (run % 4);
            int Choose(int i) => rng.NextDouble() < noise ? rng.Next(4, vocab) : phrase[i % phrase.Length];
            var prompt = new int[rng.Next(1, 30)];
            for (var i = 0; i < prompt.Length; i++) prompt[i] = Choose(i);
            var steps = rng.Next(1, 90);

            using var expected = engine.CreateSequence();
            using var actual = engine.CreateSequence();
            var single = new float[vocab];
            var first = new float[vocab];
            engine.ForwardTokens(expected, prompt, single);
            engine.ForwardTokens(actual, prompt, first);
            engine.DraftCost.Fixed = 0.1f * (run % 4);
            var decoder = new SpeculativeDecoder(engine, actual, prompt, first);
            Assert.True(SameBits(single, decoder.Logits));
            for (var step = 0; step < steps; step++)
            {
                int[] token = [Choose(prompt.Length + step)];
                engine.ForwardTokens(expected, token, single);
                decoder.Advance(token[0], steps - step);
                Assert.True(SameBits(single, decoder.Logits), $"run {run}, step {step}");
                Assert.InRange(actual.TokenCount, expected.TokenCount, prompt.Length + steps);
                if (rng.Next(12) != 0) continue;

                // Finish is possible at every position, and decoding can go on after it.
                decoder.Finish();
                decoder.Finish();
                Assert.True(SameBits(single, decoder.Logits), $"run {run}, step {step} after Finish");
                AssertSameSequence(expected, actual);
            }
            decoder.Finish();
            AssertSameSequence(expected, actual);
            drafted += decoder.DraftedTokens;
            accepted += decoder.AcceptedTokens;
        }
        Assert.InRange(accepted, 1, drafted - 1); // Both outcomes of a draft occurred.
    });

    [Fact]
    public void DecodesUntilTheContextIsFull() => WithModel("llama", GgmlType.F32, engine =>
    {
        int[] prompt = [5, 6, 7, 8, 5, 6, 7, 8, 5];
        var logits = new float[engine.Weights.Params.VocabSize];
        using var seq = engine.CreateSequence();
        engine.ForwardTokens(seq, prompt, logits);
        engine.DraftCost.Fixed = 0.2f;
        var decoder = new SpeculativeDecoder(engine, seq, prompt, logits);
        for (var n = prompt.Length; n < Context; n++) decoder.Advance(5 + n % 4, int.MaxValue);
        decoder.Finish();
        Assert.Equal(Context, seq.TokenCount);
        Assert.True(decoder.AcceptedTokens > Context / 2);
    });

    [Theory]
    [InlineData("llama")]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    [InlineData("lfm2")]
    public void AFailedPassDoesNotChangeTheSequence(string arch) => WithModel(arch, GgmlType.F32, engine =>
    {
        // The sequence has less space than the engine expects, thus the pass with drafts fails.
        using var small = new LlmEngine(engine.Weights, 40, decodeThreads: 4, batchThreads: 3);
        var prompt = Enumerable.Range(0, 36).Select(i => 5 + i % 4).ToArray();
        var expected = new float[engine.Weights.Params.VocabSize];
        var logits = new float[expected.Length];
        using var plain = engine.CreateSequence();
        using var seq = small.CreateSequence();
        engine.ForwardTokens(plain, prompt, expected);
        engine.ForwardTokens(seq, prompt, logits);
        engine.DraftCost.Fixed = 0f;
        var decoder = new SpeculativeDecoder(engine, seq, prompt, logits);
        Assert.Throws<InvalidOperationException>(() => decoder.Advance(5, 100));
        Assert.True(decoder.Pending.IsEmpty);
        Assert.Equal(0, decoder.DraftedTokens);
        decoder.Finish();
        AssertSameSequence(plain, seq);

        engine.ForwardTokens(plain, [5], expected);
        decoder.Advance(5, 1);
        Assert.True(SameBits(expected, decoder.Logits));
        AssertSameSequence(plain, seq);
    });

    /// <summary>Wrong drafts in successive passes: the state of the sequence gets older with each pass, until the space of the log is too small for drafts.</summary>
    [Theory]
    [InlineData("qwen35", GgmlType.F32)]
    [InlineData("qwen35-equal", GgmlType.F32)]
    [InlineData("qwen35", GgmlType.Q8_0)]
    [InlineData("qwen35-equal", GgmlType.Q8_0)]
    [InlineData("qwen35-mtp", GgmlType.F32)]
    [InlineData("qwen35-equal-mtp", GgmlType.Q8_0)]
    [InlineData("lfm2", GgmlType.F32)]
    public void ManyWrongDraftsInSuccession(string arch, GgmlType type) => WithModel(arch, type, engine =>
    {
        var vocab = engine.Weights.Params.VocabSize;
        var expected = new float[vocab];
        var logits = new float[vocab];
        int[] prompt = [5, 6, 7, 8, 5, 6];
        engine.DraftCost.Fixed = 0f;
        var rng = new Random(3);
        var mostTokens = 0;
        for (var run = 0; run < 40; run++)
        {
            using var plain = engine.CreateSequence();
            using var seq = engine.CreateSequence();
            engine.ForwardTokens(plain, prompt, expected);
            engine.ForwardTokens(seq, prompt, logits);
            var decoder = new SpeculativeDecoder(engine, seq, prompt, logits);
            for (var i = 0; i < 40; i++)
            {
                // Choose some of the drafts, but never all of them.
                var draft = decoder.Pending;
                var token = draft.Length > 1 && rng.Next(3) > 0 ? draft[0] : draft.IsEmpty ? 5 + rng.Next(4) : draft[0] == 9 ? 10 : 9;
                engine.ForwardTokens(plain, [token], expected);
                decoder.Advance(token, 100);
                Assert.True(SameBits(expected, decoder.Logits), $"run {run}, token {i}");
                mostTokens = Math.Max(mostTokens, decoder.TokensInLog);
                if (rng.Next(20) > 0) continue;

                // The caller can do a pass itself at any position.
                engine.ForwardTokens(plain, [11], expected);
                var isDraft = decoder.AdvanceWithoutPass(11);
                if (!isDraft) engine.ForwardTokens(seq, [11], logits);
                Assert.True(SameBits(expected, decoder.Logits), $"run {run}, token {i}, own pass");
                if (isDraft) continue;
                Assert.Equal(0, decoder.TokensInLog);
                AssertSameSequence(plain, seq);
            }
            decoder.Finish();
            AssertSameSequence(plain, seq);
        }
        Assert.InRange(mostTokens, RecurrentLog.Capacity - LlmEngine.MaxAllLogitsTokens + 1, RecurrentLog.Capacity - 1);
    });

    [Theory]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    [InlineData("qwen35-equal-mtp")]
    [InlineData("lfm2")]
    public void SequencesWithDraftsDoNotShareTheirStates(string arch) => WithModel(arch, GgmlType.F32, engine =>
    {
        var vocab = engine.Weights.Params.VocabSize;
        engine.DraftCost.Fixed = 0f;
        var rng = new Random(4);
        var seqs = Enumerable.Range(0, 3).Select(_ => (Plain: engine.CreateSequence(), Seq: engine.CreateSequence(), Expected: new float[vocab], Logits: new float[vocab])).ToArray();
        var decoders = new SpeculativeDecoder[seqs.Length];
        for (var i = 0; i < 400; i++)
        {
            var k = rng.Next(seqs.Length);
            var (plain, seq, expected, logits) = seqs[k];
            if (decoders[k] == null)
            {
                int[] prompt = [5 + k, 6, 7, 5 + k, 6, 7];
                engine.RewindSequence(plain, 0);
                engine.RewindSequence(seq, 0);
                engine.ForwardTokens(plain, prompt, expected);
                engine.ForwardTokens(seq, prompt, logits);
                decoders[k] = new SpeculativeDecoder(engine, seq, prompt, logits);
            }
            var token = rng.Next(4) == 0 || decoders[k].Pending.IsEmpty ? 5 + rng.Next(5) : decoders[k].Pending[0];
            engine.ForwardTokens(plain, [token], expected);
            decoders[k].Advance(token, 100);
            Assert.True(SameBits(expected, decoders[k].Logits), $"token {i} of sequence {k}");
            if (rng.Next(15) > 0 && seq.TokenCount < Context - 20) continue;
            decoders[k].Finish();
            decoders[k] = null;
            AssertSameSequence(plain, seq);
        }
        foreach (var s in seqs)
        {
            s.Plain.Dispose();
            s.Seq.Dispose();
        }
    });

    /// <summary>The server ends a generation while the prompt of another one is evaluated, which can save states between two tokens.</summary>
    [Theory]
    [InlineData("qwen35", GgmlType.F32)]
    [InlineData("qwen35-equal", GgmlType.F32)]
    [InlineData("qwen35", GgmlType.Q8_0)]
    [InlineData("qwen35-equal", GgmlType.Q8_0)]
    [InlineData("qwen35", GgmlType.Q4_K)]
    [InlineData("qwen35-equal", GgmlType.Q4_K)]
    [InlineData("lfm2", GgmlType.Q8_0)]
    public void AGenerationCanEndDuringAPassThatSavesStates(string arch, GgmlType type) => WithModel(arch, type, engine =>
    {
        engine.DraftCost.Fixed = 0f;
        var vocab = engine.Weights.Params.VocabSize;
        int[] prompt = [5, 6, 7, 8, 5, 6, 7, 8, 5];
        var other = Enumerable.Range(0, 120).Select(i => 4 + i * 7 % 30).ToArray();
        int[] lengths = [.. Enumerable.Range(1, 11).Select(i => 10 * i)];
        LlmRecurrentState[] Evaluate()
        {
            using var seq = engine.CreateSequence();
            return engine.ForwardTokensAndSave(seq, other, new float[vocab], true, lengths);
        }
        var expected = Evaluate();

        using var plain = engine.CreateSequence();
        engine.ForwardTokens(plain, prompt, new float[vocab]);
        foreach (var token in (int[])[6, 7, 9, 4, 5]) engine.ForwardTokens(plain, [token], new float[vocab]);
        var start = Stopwatch.StartNew();
        for (var run = 0; run < 300 || (run < 3000 && start.ElapsedMilliseconds < 1000); run++)
        {
            var seqs = Enumerable.Range(0, 4).Select(_ => engine.CreateSequence()).ToArray();
            var decoders = seqs.Select(seq =>
            {
                var logits = new float[vocab];
                engine.ForwardTokens(seq, prompt, logits);
                var decoder = new SpeculativeDecoder(engine, seq, prompt, logits);
                foreach (var token in (int[])[6, 7, 9, 4, 5]) decoder.Advance(token, 100);
                return decoder;
            }).ToArray();
            LlmRecurrentState[] actual = null;
            var pass = new Thread(() => actual = Evaluate());
            pass.Start();
            foreach (var decoder in decoders)
            {
                Thread.SpinWait(run * 37 % 2000);
                decoder.Finish();
            }
            pass.Join();
            for (var i = 0; i < expected.Length; i++) RecurrentStateTests.AssertSameState(expected[i], actual[i]);
            foreach (var seq in seqs)
            {
                AssertSameSequence(plain, seq);
                seq.Dispose();
            }
        }
    });

    /// <summary>A pass that finds the pool busy uses other kernels. Thus the end of a generation must not use the pool while another generation can run.</summary>
    [Theory]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    [InlineData("lfm2")]
    public void TheEndOfAGenerationDoesNotUseTheWorkerPool(string arch) => WithModel(arch, GgmlType.F32, engine =>
    {
        engine.DraftCost.Fixed = 0f;
        int[] prompt = [5, 6, 7, 8, 5, 6, 7, 8, 5];
        var logits = new float[engine.Weights.Params.VocabSize];
        using var seq = engine.CreateSequence();
        engine.ForwardTokens(seq, prompt, logits);
        var decoder = new SpeculativeDecoder(engine, seq, prompt, logits);
        decoder.Advance(6, 100);
        Assert.False(decoder.Pending.IsEmpty); // These drafts are not used, thus the state must be calculated from the log.
        var dispatches = CpuWorkerPool.Shared.Dispatches;
        Assert.True(dispatches > 0);
        decoder.Finish();
        Assert.Equal(dispatches, CpuWorkerPool.Shared.Dispatches);
    });

    /// <summary>The memory of a log is large, thus the next generation uses it again.</summary>
    [Fact]
    public void TheNextDecoderUsesTheSameLog() => WithModel("qwen35", GgmlType.F32, engine =>
    {
        using var seq = engine.CreateSequence();
        var log = engine.RentLog();
        Assert.NotSame(log, engine.RentLog());
        engine.ReturnLog(seq, log);
        Assert.Same(log, engine.RentLog());
    });

    [Fact]
    public void ModelsWithoutRecurrentLayersNeedNoLog() => WithModel("llama", GgmlType.F32, engine => Assert.Null(engine.RentLog()));
}
