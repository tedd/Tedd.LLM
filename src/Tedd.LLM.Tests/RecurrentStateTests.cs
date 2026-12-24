// Purpose: verify the saved state of recurrent layers (Qwen3.5 Gated DeltaNet, LFM2 ShortConv).
// Responsibilities: states that a pass saves between two tokens, rewind and fork to a saved state, and RAM checkpoints with recurrent layers on the CPU and the GPU.
using System.Buffers.Binary;
using Tedd.LLM.Gguf;
using Tedd.LLM.Model;
using Tedd.LLM.Vulkan;
using Xunit;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class RecurrentStateTests
{
    private const int Context = 128;

    private static void WithModel(string arch, GgmlType type, int repeats, Action<LlmWeights> test)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"recurrent-{arch}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type, repeats);
            using var weights = LlmWeights.Load(path);
            test(weights);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static int[] RandomTokens(int count, int vocab, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => rng.Next(3, vocab)).ToArray();
    }

    private static float[] Forward(LlmEngine engine, LlmSequenceState seq, ReadOnlySpan<int> tokens)
    {
        var logits = new float[engine.Weights.Params.VocabSize];
        engine.ForwardTokens(seq, tokens, logits);
        return logits;
    }

    private static void AssertClose(float[] expected, float[] actual, float tolerance, string what)
    {
        for (var i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= tolerance, $"{what} differs at {i}: {expected[i]:R} vs {actual[i]:R}");
    }

    internal static void AssertSameState(LlmRecurrentState expected, LlmRecurrentState actual)
    {
        Assert.Equal(expected.TokenCount, actual.TokenCount);
        Assert.Equal(expected.SizeInBytes, actual.SizeInBytes);
        for (var il = 0; il < expected.Params.BlockCount; il++)
        {
            Assert.True(expected.Conv[il].AsSpan().SequenceEqual(actual.Conv[il]), $"Conv1D history of layer {il} after {expected.TokenCount} tokens");
            Assert.True(expected.Ssm[il].AsSpan().SequenceEqual(actual.Ssm[il]), $"DeltaNet state of layer {il} after {expected.TokenCount} tokens");
        }
    }

    /// <summary>The DeltaNet of a newer file has [qkv | gate] and [beta | alpha] in one matrix each.</summary>
    [Theory]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    public void JoinedMatricesAreTheSameModel(string arch)
    {
        float[][] logits = [[], []];
        for (var i = 0; i < 2; i++)
        {
            WithModel(arch + (i == 0 ? "" : "-joined"), GgmlType.F32, 2, weights =>
            {
                Assert.Equal(i == 1, weights.File.TryGetTensor("blk.0.attn_qkv_gate.weight", out _));
                Assert.Equal(i == 1, weights.File.TryGetTensor("blk.0.ssm_beta_alpha.weight", out _));
                using var engine = new LlmEngine(weights, Context, 3, 3);
                using var seq = engine.CreateSequence();
                logits[i] = [.. Forward(engine, seq, RandomTokens(20, weights.Params.VocabSize, 5)), .. Forward(engine, seq, [7])];
            });
        }
        Assert.Equal(logits[0], logits[1]);
        Assert.True(logits[0].Max() > logits[0].Min());
    }

    [Theory]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    [InlineData("lfm2")]
    [InlineData("llama")] // No recurrent layer: a saved state is only a position.
    public void ASequenceContinuesFromEachSavedState(string arch) => WithModel(arch, GgmlType.F32, 2, weights =>
    {
        using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = Context, DecodeThreads = 2, BatchThreads = 4 });
        var tokens = RandomTokens(75, weights.Params.VocabSize, 3);
        using var seq = engine.CreateSequence();
        Forward(engine, seq, tokens.AsSpan(0, 10));
        int[] lengths = [10, 11, 13, 40, 41, 74, 75];
        var logits = new float[weights.Params.VocabSize];
        var saved = engine.ForwardTokensAndSave(seq, tokens.AsSpan(10), logits, computeLogits: true, lengths);
        Assert.Equal(lengths, saved.Select(s => s.TokenCount));
        Assert.Equal(75, seq.TokenCount);
        AssertSameState(seq.SaveRecurrentState(), saved[^1]);
        Assert.Equal(arch != "llama", saved[0].SizeInBytes > 0);

        using (var plain = engine.CreateSequence())
        {
            Forward(engine, plain, tokens.AsSpan(0, 10));
            AssertClose(logits, Forward(engine, plain, tokens.AsSpan(10)), 1e-4f, "logits without saved states");
        }

        // From the last state to the first one, so that each rewind goes back. All states stay valid.
        foreach (var state in Enumerable.Reverse(saved)) // For an array, .NET 8 selects the method that reverses in place.
        {
            var rest = tokens.AsSpan(state.TokenCount);
            using var fork = engine.ForkSequence(seq, state);
            Assert.Equal(state.TokenCount, fork.TokenCount);
            engine.RewindSequence(seq, state);
            Assert.Equal(state.TokenCount, seq.TokenCount);
            AssertSameState(state, seq.SaveRecurrentState());
            AssertSameState(state, fork.SaveRecurrentState());
            if (rest.IsEmpty) continue;
            AssertClose(logits, Forward(engine, seq, rest), 1e-4f, $"rewind to {state.TokenCount}");
            float[] last = null;
            foreach (var token in rest) last = Forward(engine, fork, [token]);
            AssertClose(logits, last, 1e-4f, $"fork at {state.TokenCount}");
        }
    });

    [Theory]
    [InlineData("qwen35", GgmlType.Q8_0)]
    [InlineData("qwen35-equal", GgmlType.Q8_0)]
    [InlineData("qwen35", GgmlType.Q4_K)]
    [InlineData("qwen35-equal", GgmlType.Q4_K)]
    [InlineData("lfm2", GgmlType.Q8_0)]
    [InlineData("lfm2", GgmlType.Q4_K)]
    public void AlignedSavePointsKeepTheBitsOfOnePass(string arch, GgmlType type) => WithModel(arch, type, 2, weights =>
    {
        // Quantized activations enlarge each difference in rounding, thus only the same bits prove the same steps.
        using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = Context, DecodeThreads = 2, BatchThreads = 4 });
        var tokens = RandomTokens(75, weights.Params.VocabSize, 3);
        using var plain = engine.CreateSequence();
        using var seq = engine.CreateSequence();
        var expected = Forward(engine, plain, tokens);
        var logits = new float[expected.Length];
        var saved = engine.ForwardTokensAndSave(seq, tokens, logits, computeLogits: true, [0, 4, 20, 32, 36, 60]);
        Assert.Equal(expected, logits);
        foreach (var state in Enumerable.Reverse(saved)) // For an array, .NET 8 selects the method that reverses in place.
        {
            Assert.Equal(0, state.TokenCount % LlmRecurrentState.TokenAlignment);
            engine.RewindSequence(seq, state);
            Assert.Equal(expected, Forward(engine, seq, tokens.AsSpan(state.TokenCount)));
        }
        AssertSameState(plain.SaveRecurrentState(), seq.SaveRecurrentState());
    });

    [Theory]
    [InlineData("qwen35", GgmlType.Q8_0)]
    [InlineData("qwen35-equal", GgmlType.Q8_0)]
    [InlineData("lfm2", GgmlType.Q8_0)]
    public void SmallBatchesSaveTheBitsOfTokenByTokenDecode(string arch, GgmlType type) => WithModel(arch, type, 1, weights =>
    {
        using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = Context, DecodeThreads = 2, BatchThreads = 2 });
        var tokens = RandomTokens(17, weights.Params.VocabSize, 4);
        using var batch = engine.CreateSequence();
        using var single = engine.CreateSequence();
        Forward(engine, batch, tokens.AsSpan(0, 10));
        Forward(engine, single, tokens.AsSpan(0, 10));
        var saved = engine.ForwardTokensAndSave(batch, tokens.AsSpan(10), [], computeLogits: false, [10, 11, 12, 13, 14, 15, 16, 17]);
        foreach (var state in saved)
        {
            if (state.TokenCount > 10) Forward(engine, single, tokens.AsSpan(state.TokenCount - 1, 1));
            AssertSameState(single.SaveRecurrentState(), state);
        }
    });

    [Fact]
    public void WrongUseOfSavedStatesIsRejected() => WithModel("lfm2", GgmlType.F32, 1, weights =>
    {
        using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = Context });
        using var seq = engine.CreateSequence();
        Forward(engine, seq, [5, 6, 7, 8]);
        var state = seq.SaveRecurrentState();
        Assert.Throws<InvalidOperationException>(() => engine.RewindSequence(seq, 3));
        Assert.Throws<InvalidOperationException>(() => engine.ForkSequence(seq, 3));
        Assert.Throws<ArgumentNullException>(() => engine.RewindSequence(seq, null));
        foreach (var lengths in new int[][] { [3], [7], [6, 5] })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => engine.ForwardTokensAndSave(seq, [9, 10], [], computeLogits: false, lengths));
            Assert.Equal(4, seq.TokenCount);
        }
        engine.RewindSequence(seq, 0);
        Assert.Throws<ArgumentOutOfRangeException>(() => engine.RewindSequence(seq, state));
        Assert.Throws<ArgumentOutOfRangeException>(() => engine.ForkSequence(seq, state));
        WithModel("lfm2", GgmlType.F32, 1, other =>
        {
            using var otherEngine = new LlmEngine(other, new LlmEngineOptions { MaxContextTokens = Context });
            using var otherSeq = otherEngine.CreateSequence();
            Forward(otherEngine, otherSeq, [5, 6, 7, 8]);
            Assert.Throws<ArgumentException>(() => otherEngine.RewindSequence(otherSeq, state));
        });
    });

    [Theory]
    [InlineData("qwen35", false)]
    [InlineData("qwen35-equal", false)]
    [InlineData("lfm2", false)]
    [InlineData("qwen3", false)]
    [InlineData("qwen35", true)]
    [InlineData("qwen35-equal", true)]
    [InlineData("lfm2", true)]
    [InlineData("qwen3", true)]
    public void ACheckpointRestoresTheRecurrentLayers(string arch, bool gpu) => WithModel(arch, GgmlType.F32, 2, weights =>
    {
        // The rows of an F16 cache do not change in a snapshot, thus the restored CPU sequence has the bits of the original.
        var backend = gpu ? VulkanComputeBackend.TryCreate(weights, weights.Params.BlockCount, out _) : null;
        if (gpu && backend == null) return;
        using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = Context, DecodeThreads = 2, BatchThreads = 4, KvCacheType = gpu ? KvCacheType.F32 : KvCacheType.F16, GpuBackend = backend });
        var tokens = RandomTokens(40, weights.Params.VocabSize, 6);
        using var seq = engine.CreateSequence();
        Forward(engine, seq, tokens.AsSpan(0, 30));
        var snapshot = engine.SerializeCheckpoint(seq, 30);
        using var restored = engine.DeserializeCheckpoint(snapshot, 30);
        Assert.Equal(30, restored.TokenCount);
        Assert.Equal(snapshot, engine.SerializeCheckpoint(restored, 30));
        foreach (var token in tokens.AsSpan(30))
        {
            var expected = Forward(engine, seq, [token]);
            AssertClose(expected, Forward(engine, restored, [token]), gpu ? 5e-3f : 0, "logits after the restore");
        }

        if (!weights.Params.HasAnyRecurrentLayer)
        {
            using var prefix = engine.DeserializeCheckpoint(engine.SerializeCheckpoint(seq, 12), 12);
            Assert.Equal(12, prefix.TokenCount);
            return;
        }
        Assert.Throws<InvalidOperationException>(() => engine.SerializeCheckpoint(seq, 12));
        Assert.Throws<InvalidOperationException>(() => engine.RewindSequence(seq, 12));

        // A snapshot of an earlier version has only the KV rows.
        var withoutState = snapshot.AsSpan(0, snapshot.Length - (int)LlmRecurrentState.SnapshotBytes(weights.Params)).ToArray();
        Assert.Throws<InvalidDataException>(() => engine.DeserializeCheckpoint(withoutState, 30));

        // Zero tokens have no state.
        using var empty = engine.CreateSequence();
        var emptySnapshot = engine.SerializeCheckpoint(empty, 0);
        Assert.Equal(0, BinaryPrimitives.ReadInt32LittleEndian(emptySnapshot.AsSpan(4)));
        using var restoredEmpty = engine.DeserializeCheckpoint(emptySnapshot, 0);
        AssertClose(Forward(engine, empty, tokens), Forward(engine, restoredEmpty, tokens), gpu ? 1e-4f : 0, "logits after an empty restore");
    });
}
