// Purpose: prove that an ordinary small model predicts what it would predict alone for the same text, and that it changes nothing except the speed of the large model.
// Responsibilities: compare its drafts with an independent pass over the complete text after all kinds of changes, compare logits and sequences with token-by-token decode,
// and check the models and the texts that it cannot use.
// Design intent: random models. If the draft model is the large model itself, each draft is correct, thus an error in the text that it follows becomes visible.
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class OrdinaryDraftModelTests
{
    private const int Context = 2048;

    private static void WithFiles(Action<Func<string, GgmlType, int, string>> test)
    {
        var folder = Path.Combine(AppContext.BaseDirectory, $"ordinary-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            test((arch, type, vocab) =>
            {
                var path = Path.Combine(folder, $"{arch}-{type}-{vocab}.gguf");
                if (!File.Exists(path)) ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type, vocab: vocab);
                return path;
            });
        }
        finally { Directory.Delete(folder, recursive: true); }
    }

    private static void WithModels(string large, string small, GgmlType type, Action<LlmWeights, OrdinaryDraftModel> test, int vocab = 64) => WithFiles(create =>
    {
        using var weights = LlmWeights.Load(create(large, type, vocab));
        using var draft = OrdinaryDraftModel.Load(create(small, type, vocab), weights, threads: 3);
        test(weights, draft);
    });

    private static LlmEngine CreateEngine(LlmWeights weights, DraftModel draft) =>
        new(weights, new LlmEngineOptions { MaxContextTokens = Context, DecodeThreads = 4, BatchThreads = 3, DraftModel = draft, MultiTokenPrediction = true, ShareLookup = false });

    private static int[] RandomTokens(int count, Random rng, int vocab = 64) => Enumerable.Range(0, count).Select(_ => rng.Next(4, vocab)).ToArray();

    private static bool SameBits(ReadOnlySpan<float> a, ReadOnlySpan<float> b) => MemoryMarshal.AsBytes(a).SequenceEqual(MemoryMarshal.AsBytes(b));

    // ---- Drafts ----

    public static TheoryData<string, GgmlType> SmallModels => new()
    {
        { "llama", GgmlType.F32 }, { "qwen2", GgmlType.Q8_0 }, { "qwen3", GgmlType.Q4_K }, { "gemma4", GgmlType.Q4_K },
        { "qwen35", GgmlType.F32 }, { "qwen35-equal", GgmlType.Q4_K }, { "lfm2", GgmlType.Q4_K } // With recurrent layers
    };

    [Theory]
    [MemberData(nameof(SmallModels))]
    public void TheDraftsAreThoseOfTheSmallModelAlone(string arch, GgmlType type) => WithModels("llama", arch, type, (weights, draft) =>
    {
        // The passes of the two engines have other lengths. With quantized matrices, the length has an effect on the quantization of the activations.
        var tolerance = type == GgmlType.F32 ? 1e-3f : 0.1f;
        using var engine = CreateEngine(weights, draft);
        using var alone = new LlmEngine(draft.Weights, new LlmEngineOptions { MaxContextTokens = Context, DecodeThreads = 2, BatchThreads = 2, ShareLookup = false });
        var logits = new float[weights.Params.VocabSize];
        var rng = new Random(3);
        LlmSequenceState[] seqs = [engine.CreateSequence(), engine.CreateSequence()];
        List<int>[] texts = [[], []];
        for (var run = 0; run < 80; run++)
        {
            // The two sequences change as in a decoder with shared batches, and as in a server that uses its cache for another prompt.
            var k = rng.Next(2);
            var (seq, text) = (seqs[k], texts[k]);
            var change = rng.Next(8);
            if (change == 0 || text.Count > 200)
            {
                var kept = rng.Next(text.Count + 1);
                engine.RewindSequence(seq, kept);
                text.RemoveRange(kept, text.Count - kept);
            }
            if (change < 3)
            {
                var more = RandomTokens(rng.Next(1, 40), rng);
                engine.ForwardTokens(seq, more, logits);
                text.AddRange(more);
            }

            var token = rng.Next(4, 64);
            Assert.True(draft.Begin(seq, token, CollectionsMarshal.AsSpan(text)));
            using var expected = alone.CreateSequence();
            alone.ForwardTokens(expected, [.. text, token], logits);
            var drafts = new List<int>();
            for (var steps = rng.Next(1, 7); drafts.Count < steps;)
            {
                int[] accepted = drafts.Count == 0 && run % 4 == 3 ? [.. RandomTokens(3, rng).Distinct()] : [];
                var next = draft.Next(accepted, 4, out var probability);
                var best = (accepted.Length > 0 ? accepted.Select(t => logits[t]) : logits).OrderDescending().Take(10).ToArray();
                Assert.InRange(logits[next], best[0] - tolerance, best[0]);
                if (accepted.Length > 0) Assert.Contains(next, accepted);
                Assert.Equal(1 / best.Sum(l => Math.Exp(l - best[0])), probability, tolerance / 4);
                drafts.Add(next);
                alone.ForwardTokens(expected, [next], logits);
            }
            // The large model accepts a part of the drafts. The last one can be right although the draft model did not use it.
            int[] chosen = [token, .. drafts.Take(rng.Next(drafts.Count + 1))];
            engine.ForwardTokens(seq, chosen, logits);
            text.AddRange(chosen);
        }
        foreach (var seq in seqs)
        {
            var own = seq.DraftSequence.State;
            seq.Dispose();
            Assert.All(own.KvLayers, kv => Assert.Equal(0, kv?.CapacityTokens ?? 0)); // The large sequence has released it.
        }
    });

    [Fact]
    public void ACopyOfASequenceReadsTheTextAgain() => WithModels("llama", "llama", GgmlType.Q4_K, (weights, draft) =>
    {
        using var engine = CreateEngine(weights, draft);
        var logits = new float[64];
        var text = RandomTokens(30, new Random(1));
        using var seq = engine.CreateSequence();
        engine.ForwardTokens(seq, text, logits);
        Assert.True(draft.Begin(seq, 7, text));
        var expected = draft.Next([], 4, out _);
        using var copy = engine.ForkSequence(seq);
        Assert.Null(copy.DraftSequence);
        Assert.True(draft.Begin(copy, 7, text));
        Assert.Equal(expected, draft.Next([], 4, out _));
        Assert.NotSame(seq.DraftSequence, copy.DraftSequence);

        Assert.False(draft.Begin(seq, 7, text.AsSpan(1))); // The caller does not know the complete text.
        Assert.False(draft.Begin(seq, 7));
    });

    [Fact]
    public void ALongTextIsReadAfterTheLargeModelHasUsedTheSameTime() => WithModels("llama", "llama", GgmlType.Q8_0, (weights, draft) =>
    {
        const double pass = 1e12; // Ticks: each read of the small model needs much less.
        using var engine = CreateEngine(weights, draft);
        using var seq = engine.CreateSequence();
        var rng = new Random(2);
        var text = RandomTokens(1200, rng);
        seq.TokenCount = text.Length; // The draft model uses only the number of tokens.
        var cost = new DraftCost(4);
        for (var i = 0; i < 200; i++) Assert.False(draft.Begin(seq, 5, text, cost)); // The time of a pass is not known.
        Assert.Equal(0, seq.DraftSequence.State.TokenCount);

        // Both models have the same size. Before the first read, a token of the text is expected to need a tenth of a pass.
        cost.AddPass(1, pass);
        var waits = 0;
        while (seq.DraftSequence.State.TokenCount == 0)
        {
            Assert.False(draft.Begin(seq, 5, text, cost));
            Assert.True(++waits < 1000);
        }
        Assert.InRange(waits, 119, 121);
        Assert.Equal(512, seq.DraftSequence.State.TokenCount); // The large model can run a pass between two parts.
        Assert.False(draft.Begin(seq, 5, text, cost));
        Assert.Equal(1024, seq.DraftSequence.State.TokenCount);
        Assert.True(draft.Begin(seq, 5, text, cost));
        Assert.Equal(1200, seq.DraftSequence.State.TokenCount);

        // Now the time of a read is known, thus one long pass is sufficient. Short passes are not.
        int[] longer = [.. text, .. RandomTokens(17, rng)];
        seq.TokenCount = longer.Length;
        var fast = new DraftCost(4);
        fast.AddPass(1, 1e-3);
        for (var i = 0; i < 50; i++) Assert.False(draft.Begin(seq, 5, longer, fast));
        Assert.Equal(1200, seq.DraftSequence.State.TokenCount);
        Assert.True(draft.Begin(seq, 5, longer, cost));

        // A few missing tokens are a part of the next step.
        int[] last = [.. longer, .. RandomTokens(16, rng)];
        seq.TokenCount = last.Length;
        Assert.True(draft.Begin(seq, 5, last, fast));
        Assert.Equal(longer.Length, seq.DraftSequence.State.TokenCount);
        draft.Next([], 4, out _);
        Assert.Equal(last.Length + 1, seq.DraftSequence.State.TokenCount);
    });

    [Theory]
    [InlineData("gemma4")] // With a limit for the logits
    [InlineData("llama")]
    public void TheProbabilityComesFromTheLogitsOfTheModel(string arch) => WithModels("llama", arch, GgmlType.F32, (_, draft) =>
    {
        var weights = draft.Weights;
        var rng = new Random(6);
        var state = GC.AllocateArray<float>(weights.Params.EmbeddingLength, pinned: true);
        var softcap = weights.Params.FinalLogitSoftcapping;
        Assert.Equal(arch == "gemma4", softcap > 0);
        for (var run = 0; run < 50; run++)
        {
            foreach (ref var x in state.AsSpan()) x = (rng.NextSingle() - 0.5f) * (run % 5 + 1) * 5;
            int next;
            float probability;
            unsafe { next = draft.Search.Next((float*)Marshal.UnsafeAddrOfPinnedArrayElement(state, 0), null, [], 3, out probability); }
            var logits = DraftModelTests.Multiply(weights.OutputWeight, state).Select(l => softcap > 0 ? softcap * Math.Tanh(l / softcap) : l).ToArray();
            var best = logits.OrderDescending().Take(10).ToArray();
            Assert.InRange(logits[next], best[0] - 1e-3, best[0]);
            Assert.Equal(1 / best.Sum(l => Math.Exp(l - best[0])), probability, 1e-3);
        }
    });

    // ---- Decoder ----

    [Theory]
    [InlineData("llama", "llama", GgmlType.F32)]
    [InlineData("qwen3", "lfm2", GgmlType.Q4_K)]
    [InlineData("qwen35", "llama", GgmlType.Q4_K)]
    [InlineData("qwen35-equal", "qwen35", GgmlType.F32)]
    public void LogitsAndSequenceHaveTheBitsOfTokenByTokenDecode(string large, string small, GgmlType type) => WithModels(large, small, type, (weights, draft) =>
    {
        using var plain = CreateEngine(weights, null);
        using var engine = CreateEngine(weights, draft);
        var vocab = weights.Params.VocabSize;
        var rng = new Random(5);
        int drafted = 0, accepted = 0;
        for (var run = 0; run < 16; run++)
        {
            var prompt = RandomTokens(rng.Next(1, 40), rng);
            var steps = rng.Next(1, 90);
            using var expected = plain.CreateSequence();
            using var actual = engine.CreateSequence();
            float[] single = new float[vocab], first = new float[vocab];
            plain.ForwardTokens(expected, prompt, single);
            engine.ForwardTokens(actual, prompt, first);
            engine.DraftCost.Fixed = run % 2 == 0 ? 0f : 0.02f;
            var decoder = new SpeculativeDecoder(engine, actual, prompt, first, lookup: run % 4 < 2);
            for (var step = 0; step < steps; step++)
            {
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
            engine.ForwardTokens(actual, [7], first);
            plain.ForwardTokens(expected, [7], single);
            Assert.True(SameBits(single, first)); // Also the recurrent state is the same.
            drafted += decoder.DraftedTokens;
            accepted += decoder.AcceptedTokens;
        }
        Assert.InRange(accepted, 100, drafted - 100); // Both outcomes of a draft occurred.
    });

    [Theory]
    [InlineData("llama")]
    [InlineData("gemma4")]
    [InlineData("qwen35-equal")]
    [InlineData("lfm2")]
    public void DraftsOfTheSameModelAreCorrect(string arch) => WithModels(arch, arch, GgmlType.F32, (weights, draft) =>
    {
        using var engine = CreateEngine(weights, draft);
        engine.DraftCost.Fixed = 0f;
        var logits = new float[weights.Params.VocabSize];
        var rng = new Random(9);
        int tokens = 0, drafted = 0, accepted = 0, others = 0;
        using var seq = engine.CreateSequence();
        List<int> text = [];
        for (var turn = 0; turn < 6; turn++)
        {
            var prompt = RandomTokens(12, rng); // Each turn of the conversation continues the text of the last one.
            engine.ForwardTokens(seq, prompt, logits);
            text.AddRange(prompt);
            var decoder = new SpeculativeDecoder(engine, seq, CollectionsMarshal.AsSpan(text), logits, lookup: false);
            for (var i = 0; i < 60; i++)
            {
                var token = Enumerable.Range(0, weights.Params.VocabSize).MaxBy(t => decoder.Logits[t]);
                if (i % 20 == 19 || weights.Tokenizer.IsEndOfGeneration(token))
                {
                    others++;
                    token = 4 + rng.Next(20); // Not the token of the draft
                }
                decoder.Advance(token, 1000);
                text.Add(token);
            }
            decoder.Finish();
            decoder.Logits.CopyTo(logits);
            Assert.Equal(text.Count, seq.TokenCount);
            tokens += 60;
            drafted += decoder.DraftedTokens;
            accepted += decoder.AcceptedTokens;
        }
        Assert.InRange(accepted, 0.6 * tokens, tokens);
        Assert.InRange(drafted - accepted, 1, 6 * others); // Only the drafts after another token are wrong.
    });

    // ---- Files ----

    [Fact]
    public void TheModelsMustHaveTheSameTokens() => WithFiles(create =>
    {
        using var weights = LlmWeights.Load(create("qwen3", GgmlType.F32, 64));
        var path = create("llama", GgmlType.F32, 64);
        var bytes = File.ReadAllBytes(path);
        byte[] Name(string token) => [.. BitConverter.GetBytes((ulong)token.Length), .. System.Text.Encoding.UTF8.GetBytes(token)];
        var at = bytes.AsSpan().IndexOf(Name("t40"));
        Assert.True(at > 0);
        Name("x40").CopyTo(bytes, at);
        var other = path + ".other";
        File.WriteAllBytes(other, bytes);
        var message = Assert.Throws<InvalidDataException>(() => DraftModel.Load(other, weights)).Message;
        Assert.Contains("40", message);
        Assert.Contains("x40", message);
        File.Delete(other); // Fails if the file is still open.

        // Special tokens can have other names.
        bytes = File.ReadAllBytes(path);
        Name("<|zzz|>").CopyTo(bytes, bytes.AsSpan().IndexOf(Name("<|bos|>")));
        File.WriteAllBytes(other, bytes);
        DraftModel.Load(other, weights).Dispose();

        // A model that the engine does not support
        bytes = File.ReadAllBytes(path);
        "llamb"u8.CopyTo(bytes.AsSpan(bytes.AsSpan().IndexOf(Name("llama")) + sizeof(ulong)));
        File.WriteAllBytes(other, bytes);
        Assert.Contains("llamb", Assert.Throws<NotSupportedException>(() => DraftModel.Load(other, weights)).Message);
        File.Delete(other);
    });

    [Theory]
    [InlineData(48, 64)]
    [InlineData(64, 48)]
    public void TheModelsCanHaveADifferentNumberOfTokens(int small, int large) => WithFiles(create =>
    {
        using var weights = LlmWeights.Load(create("llama", GgmlType.F32, large));
        using var draft = OrdinaryDraftModel.Load(create("qwen3", GgmlType.F32, small), weights, threads: 2);
        using var engine = CreateEngine(weights, draft);
        engine.DraftCost.Fixed = 0f;
        var rng = new Random(4);
        var logits = new float[large];
        var drafts = new int[6];
        var (none, some, foreign) = (0, 0, 0);
        for (var run = 0; run < 200; run++)
        {
            using var seq = engine.CreateSequence();
            var text = RandomTokens(rng.Next(1, 5), rng, large);
            var token = rng.Next(4, large);
            engine.ForwardTokens(seq, text, logits);
            int[] accepted = run % 3 == 0 ? [rng.Next(4, large)] : [];
            var count = engine.Draft(seq, token, accepted, drafts, 0f, 0f, out _, out _, text);
            var isKnown = text.Append(token).All(t => t < small);
            if (!isKnown) Assert.Equal(0, count);
            foreach (var draftToken in drafts.AsSpan(0, count)) Assert.InRange(draftToken, 0, Math.Min(small, large) - 1);
            if (!isKnown) none++;
            else if (count > 0) some++;
            else foreign++;
        }
        Assert.True(some > 20);
        Assert.Equal(small < large, none > 20);
        _ = foreign;
    });

    [Fact]
    public void ADraftModelReplacesTheBlockForMultiTokenPrediction() => WithModels("qwen35-mtp", "qwen35", GgmlType.F32, (weights, draft) =>
    {
        using var engine = CreateEngine(weights, draft);
        using var own = CreateEngine(weights, null);
        var logits = new float[64];
        foreach (var (e, hasBlock) in new[] { (engine, false), (own, true) })
        {
            Assert.True(e.HasDraftModel);
            Assert.Equal(hasBlock, e.NextnSearch != null);
            using var seq = e.CreateSequence();
            e.ForwardTokens(seq, [5, 6, 7], logits);
            Assert.Equal(hasBlock, seq.NextnKv != null); // The passes do not run a block that nobody uses.
        }
    });

    [Fact]
    public void TheFirstEstimateOfTheCostIsTheSizeOfTheDraftModel() => WithFiles(create =>
    {
        using var weights = LlmWeights.Load(create("gemma4", GgmlType.Q8_0, 64));
        using var draft = OrdinaryDraftModel.Load(create("llama", GgmlType.Q8_0, 64), weights);
        using var engine = CreateEngine(weights, draft);
        var ratio = new FileInfo(create("llama", GgmlType.Q8_0, 64)).Length / (double)new FileInfo(create("gemma4", GgmlType.Q8_0, 64)).Length;
        Assert.InRange(ratio, 0.1, 0.9);
        Assert.Equal(ratio, engine.DraftCost.StepCost, 0.05);
    });
}
