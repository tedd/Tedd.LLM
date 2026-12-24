// Purpose: prove that speculative decoding by n-gram lookup is invisible except for its speed.
// Responsibilities: compare the drafter with a dictionary reference, and compare logits, KV rows and token counts of the decoder with token-by-token decode.
// Design intent: the choices of the caller are free, so scripted token sequences cover accepted, partly accepted and rejected drafts at every length.
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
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
}

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class SpeculativeDecoderTests
{
    [Fact]
    public void PassesOfTheCallerAndOfTheDecoderCanAlternate() => WithModel("llama", GgmlType.Q4_K, engine =>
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
        var decoder = new SpeculativeDecoder(engine, seq, prompt, logits) { FixedCost = 0f };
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

    private const int Context = 160;

    private static void WithModel(string arch, GgmlType type, Action<LlmEngine> test)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"speculative-{arch}-{type}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type);
            using var weights = LlmWeights.Load(path);
            using var engine = new LlmEngine(weights, Context, decodeThreads: 4, batchThreads: 3);
            test(engine);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static bool SameBits(ReadOnlySpan<float> a, ReadOnlySpan<float> b) =>
        MemoryMarshal.AsBytes(a).SequenceEqual(MemoryMarshal.AsBytes(b));

    private static void AssertSameSequence(LlmSequenceState expected, LlmSequenceState actual)
    {
        Assert.Equal(expected.TokenCount, actual.TokenCount);
        for (var il = 0; il < expected.KvLayers.Length; il++)
        {
            if (expected.KvLayers[il] is not { } kv) continue;
            var tokens = expected.TokenCount;
            Assert.True(SameBits(kv.Layout.PlainRows(kv.K, tokens), kv.Layout.PlainRows(actual.KvLayers[il].K, tokens)));
            Assert.True(SameBits(kv.Layout.PlainRows(kv.V, tokens), kv.Layout.PlainRows(actual.KvLayers[il].V, tokens)));
        }
    }

    public static TheoryData<string, GgmlType> Models() => new()
    {
        { "llama", GgmlType.F32 }, { "llama", GgmlType.Q4_K }, { "qwen2", GgmlType.Q8_0 }, { "qwen3", GgmlType.Q4_K }, { "qwen3", GgmlType.Q6_K }, { "gemma4", GgmlType.Q4_K }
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
            var decoder = new SpeculativeDecoder(engine, actual, prompt, first) { FixedCost = 0.1f + 0.1f * (run % 3) };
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
        var decoder = new SpeculativeDecoder(engine, seq, prompt, logits) { FixedCost = 0.2f };
        for (var n = prompt.Length; n < Context; n++) decoder.Advance(5 + n % 4, int.MaxValue);
        decoder.Finish();
        Assert.Equal(Context, seq.TokenCount);
        Assert.True(decoder.AcceptedTokens > Context / 2);
    });

    [Fact]
    public void AFailedPassDoesNotChangeTheSequence() => WithModel("llama", GgmlType.F32, engine =>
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
        var decoder = new SpeculativeDecoder(engine, seq, prompt, logits) { FixedCost = 0f };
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

    [Theory]
    [InlineData("qwen35")]
    [InlineData("lfm2")]
    public void RecurrentModelsAreNotSupported(string arch) => WithModel(arch, GgmlType.F32, engine =>
    {
        Assert.False(SpeculativeDecoder.IsSupported(engine));
        using var seq = engine.CreateSequence();
        Assert.Throws<NotSupportedException>(() => new SpeculativeDecoder(engine, seq, [5], new float[engine.Weights.Params.VocabSize]));
    });
}
