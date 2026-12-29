// Purpose: verify in-place checkpoint restoration, partial prefix restoration, GPU recurrent state checkpoints, and CPU<->GPU checkpoint portability.
// Responsibilities: test LlmEngine.RestoreCheckpoint, SerializeCheckpoint(), DeserializeCheckpoint(snapshot), and SaveRecurrentState across CPU and Vulkan GPU.
using Tedd.LLM.Gguf;
using Tedd.LLM.Model;
using Tedd.LLM.Vulkan;
using Xunit;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class CheckpointRestoreTests
{
    private const int Context = 128;

    private static void WithModel(string arch, Action<LlmWeights> test)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"ckpt-{arch}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, GgmlType.F32, arch == "gemma4" ? 1 : 2);
            using var weights = LlmWeights.Load(path);
            test(weights);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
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

    [Theory]
    [InlineData("llama", false)]
    [InlineData("gemma4", false)]
    [InlineData("qwen35", false)]
    [InlineData("lfm2", false)]
    [InlineData("llama", true)]
    [InlineData("gemma4", true)]
    [InlineData("qwen35", true)]
    [InlineData("lfm2", true)]
    public void InPlaceRestoreSwapsMultipleConversationsInOneSlot(string arch, bool gpu) => WithModel(arch, weights =>
    {
        var backend = gpu ? VulkanComputeBackend.TryCreate(weights, weights.Params.BlockCount, out _) : null;
        if (gpu && backend == null) return;
        using var engine = new LlmEngine(weights, new LlmEngineOptions
        {
            MaxContextTokens = Context,
            DecodeThreads = 2,
            BatchThreads = 4,
            KvCacheType = gpu ? KvCacheType.F32 : KvCacheType.F16,
            GpuBackend = backend
        });

        var chatA = RandomTokens(28, weights.Params.VocabSize, 11);
        var chatB = RandomTokens(34, weights.Params.VocabSize, 22);

        // Reference trajectories with dedicated un-evicted sequences.
        using var refA = engine.CreateSequence();
        Forward(engine, refA, chatA[..20]);
        var snapRefA = engine.SerializeCheckpoint(refA);
        Assert.Equal(20, LlmSequenceState.GetCheckpointTokenCount(snapRefA));

        using var refB = engine.CreateSequence();
        Forward(engine, refB, chatB[..24]);

        // Single active slot swapping between Chat A and Chat B via in-place RestoreCheckpoint.
        using var sharedSlot = engine.CreateSequence();
        Forward(engine, sharedSlot, chatA[..20]);
        var snapA = engine.SerializeCheckpoint(sharedSlot);

        engine.RewindSequence(sharedSlot, 0);
        Forward(engine, sharedSlot, chatB[..24]);
        var snapB = engine.SerializeCheckpoint(sharedSlot);

        // Resume Chat A into sharedSlot and decode next tokens.
        engine.RestoreCheckpoint(sharedSlot, snapA);
        Assert.Equal(20, sharedSlot.TokenCount);
        var tol = gpu ? 1e-2f : 0f;
        foreach (var tok in chatA[20..])
            AssertClose(Forward(engine, refA, [tok]), Forward(engine, sharedSlot, [tok]), tol, $"{arch} (gpu={gpu}) resumed Chat A");
        var snapA2 = engine.SerializeCheckpoint(sharedSlot);

        // Resume Chat B into sharedSlot and decode next tokens.
        engine.RestoreCheckpoint(sharedSlot, snapB);
        Assert.Equal(24, sharedSlot.TokenCount);
        foreach (var tok in chatB[24..])
            AssertClose(Forward(engine, refB, [tok]), Forward(engine, sharedSlot, [tok]), tol, $"{arch} (gpu={gpu}) resumed Chat B");

        // DeserializeCheckpoint(byte[]) convenience overload restores full length automatically.
        using var deserializedA2 = engine.DeserializeCheckpoint(snapA2);
        Assert.Equal(chatA.Length, deserializedA2.TokenCount);
    });

    [Theory]
    [InlineData("llama", false)]
    [InlineData("qwen3", false)]
    [InlineData("gemma4", false)]
    [InlineData("llama", true)]
    [InlineData("qwen3", true)]
    [InlineData("gemma4", true)]
    public void NonRecurrentSnapshotSupportsPartialPrefixRestore(string arch, bool gpu) => WithModel(arch, weights =>
    {
        var backend = gpu ? VulkanComputeBackend.TryCreate(weights, weights.Params.BlockCount, out _) : null;
        if (gpu && backend == null) return;
        using var engine = new LlmEngine(weights, new LlmEngineOptions
        {
            MaxContextTokens = Context,
            DecodeThreads = 2,
            BatchThreads = 4,
            KvCacheType = gpu ? KvCacheType.F32 : KvCacheType.F16,
            GpuBackend = backend
        });

        var full = RandomTokens(36, weights.Params.VocabSize, 33);
        var branch = RandomTokens(10, weights.Params.VocabSize, 44);

        using var seqFull = engine.CreateSequence();
        Forward(engine, seqFull, full);
        var snapshot = engine.SerializeCheckpoint(seqFull);

        // Reference: evaluate only the 16-token shared prefix, then branch.
        using var seqRef = engine.CreateSequence();
        Forward(engine, seqRef, full[..16]);
        var expected = Forward(engine, seqRef, branch);

        // Partial prefix restore (16 of 36 tokens) into an existing sequence and via DeserializeCheckpoint.
        using var seqExisting = engine.CreateSequence();
        Forward(engine, seqExisting, RandomTokens(25, weights.Params.VocabSize, 99));
        engine.RestoreCheckpoint(seqExisting, snapshot, 16);
        Assert.Equal(16, seqExisting.TokenCount);
        var tol = gpu ? 1e-2f : 0f;
        AssertClose(expected, Forward(engine, seqExisting, branch), tol, $"{arch} (gpu={gpu}) in-place partial prefix restore");

        using var seqNew = engine.DeserializeCheckpoint(snapshot, 16);
        Assert.Equal(16, seqNew.TokenCount);
        AssertClose(expected, Forward(engine, seqNew, branch), tol, $"{arch} (gpu={gpu}) deserialized partial prefix restore");

        Assert.Throws<InvalidDataException>(() => engine.RestoreCheckpoint(seqExisting, snapshot, 37));
        Assert.Throws<InvalidDataException>(() => engine.RestoreCheckpoint(seqExisting, snapshot, -1));
    });

    [Theory]
    [InlineData("qwen35", false)]
    [InlineData("lfm2", false)]
    [InlineData("qwen35", true)]
    [InlineData("lfm2", true)]
    public void RecurrentPrefixRestoreWithSavedStateWorksOnCpuAndGpu(string arch, bool gpu) => WithModel(arch, weights =>
    {
        var backend = gpu ? VulkanComputeBackend.TryCreate(weights, weights.Params.BlockCount, out _) : null;
        if (gpu && backend == null) return;
        using var engine = new LlmEngine(weights, new LlmEngineOptions
        {
            MaxContextTokens = Context,
            DecodeThreads = 2,
            BatchThreads = 4,
            KvCacheType = gpu ? KvCacheType.F32 : KvCacheType.F16,
            GpuBackend = backend
        });

        var prompt = RandomTokens(20, weights.Params.VocabSize, 51);
        var thoughtsAndReply = RandomTokens(16, weights.Params.VocabSize, 52);
        var turn2 = RandomTokens(12, weights.Params.VocabSize, 53);

        // Reference: prompt (20) followed directly by turn2 (12), as when <think> tokens are stripped on the next turn.
        using var seqRef = engine.CreateSequence();
        Forward(engine, seqRef, prompt);
        var expected = Forward(engine, seqRef, turn2);

        // Live sequence: save recurrent state at end of prompt (20), decode 16 thought/reply tokens (36 total), then park snapshot.
        using var seq = engine.CreateSequence();
        Forward(engine, seq, prompt);
        var savedAtPromptEnd = engine.SaveRecurrentState(seq);
        Assert.Equal(20, savedAtPromptEnd.TokenCount);
        Forward(engine, seq, thoughtsAndReply);
        var snapshot36 = engine.SerializeCheckpoint(seq);

        // 1. Rewind & Fork using saved recurrent state on both CPU and GPU.
        using var forked = engine.ForkSequence(seq, savedAtPromptEnd);
        Assert.Equal(20, forked.TokenCount);
        var tol = gpu ? 1e-2f : 0f;
        AssertClose(expected, Forward(engine, forked, turn2), tol, $"{arch} (gpu={gpu}) ForkSequence with saved recurrent state");

        engine.RewindSequence(seq, savedAtPromptEnd);
        Assert.Equal(20, seq.TokenCount);
        AssertClose(expected, Forward(engine, seq, turn2), tol, $"{arch} (gpu={gpu}) RewindSequence with saved recurrent state");

        // 2. Restore 20-token prefix + savedAtPromptEnd from the 36-token parked snapshot into another slot.
        using var restored = engine.CreateSequence();
        Forward(engine, restored, RandomTokens(30, weights.Params.VocabSize, 77));
        engine.RestoreCheckpoint(restored, snapshot36, 20, savedAtPromptEnd);
        Assert.Equal(20, restored.TokenCount);
        AssertClose(expected, Forward(engine, restored, turn2), tol, $"{arch} (gpu={gpu}) RestoreCheckpoint with saved recurrent state");

        // Partial restore without saved recurrent state must still be rejected.
        Assert.Throws<InvalidDataException>(() => engine.RestoreCheckpoint(restored, snapshot36, 20));
    });

    [Theory]
    [InlineData("llama")]
    [InlineData("qwen35")]
    [InlineData("lfm2")]
    [InlineData("gemma4")]
    public void CheckpointsArePortableBetweenCpuAndVulkanGpu(string arch) => WithModel(arch, weights =>
    {
        var backend = VulkanComputeBackend.TryCreate(weights, weights.Params.BlockCount, out _);
        if (backend == null) return;

        using var cpuEngine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = Context, DecodeThreads = 2, BatchThreads = 4, KvCacheType = KvCacheType.F16 });
        using var gpuEngine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = Context, DecodeThreads = 2, BatchThreads = 4, GpuBackend = backend });

        var prefix = RandomTokens(24, weights.Params.VocabSize, 81);
        var suffix = RandomTokens(8, weights.Params.VocabSize, 82);

        using var cpuSeq = cpuEngine.CreateSequence();
        Forward(cpuEngine, cpuSeq, prefix);
        var cpuSnap = cpuEngine.SerializeCheckpoint(cpuSeq);
        var cpuExpected = Forward(cpuEngine, cpuSeq, suffix);

        // Upload CPU snapshot into GPU VRAM slot and continue on GPU.
        using var gpuFromCpu = gpuEngine.DeserializeCheckpoint(cpuSnap);
        AssertClose(cpuExpected, Forward(gpuEngine, gpuFromCpu, suffix), 1.5e-2f, $"{arch} CPU snapshot uploaded to GPU");

        // Download GPU VRAM slot snapshot and restore onto CPU sequence.
        using var gpuSeq = gpuEngine.CreateSequence();
        Forward(gpuEngine, gpuSeq, prefix);
        var gpuSnap = gpuEngine.SerializeCheckpoint(gpuSeq);

        using var cpuFromGpu = cpuEngine.DeserializeCheckpoint(gpuSnap);
        AssertClose(cpuExpected, Forward(cpuEngine, cpuFromGpu, suffix), 1.5e-2f, $"{arch} GPU snapshot restored to CPU");
    });
}
