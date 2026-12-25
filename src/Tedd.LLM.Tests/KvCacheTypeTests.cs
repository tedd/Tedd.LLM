// Purpose: verify the FP16 KV cache, which is the default, (LlmEngineOptions.KvCacheType) and the compatibility presets.
// Responsibilities: prove that the FP16 decode is exact, that FP16 attention equals FP32 attention over rounded rows, and that every sequence operation keeps the FP16 rows.
// Design intent: F16 may differ from F32 only by the rounding of K and V, so most assertions are bit-exact.
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed unsafe class KvCacheTypeTests
{
    // Tests run in parallel. When another engine owns the worker pool, projections use a kernel with a different summation order, so logits can differ by up to about 7e-5.
    private const float SamePathTolerance = 3e-4f;

    private static float[] RandomFloats(Random rng, int n, float range = 1f)
    {
        var a = new float[n];
        for (var i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * range;
        return a;
    }

    /// <summary>Round to FP16; returns the half bits and the same values as FP32.</summary>
    private static (ushort[] Half, float[] Rounded) RoundToHalf(float[] source)
    {
        var half = new ushort[source.Length];
        var rounded = new float[source.Length];
        for (var i = 0; i < source.Length; i++)
        {
            half[i] = BitConverter.HalfToUInt16Bits((Half)source[i]);
            rounded[i] = (float)BitConverter.UInt16BitsToHalf(half[i]);
        }
        return (half, rounded);
    }

    [Fact]
    public void FastRowDecodeIsBitExactForEveryFiniteHalfAndKeepsNaN()
    {
        if (!System.Runtime.Intrinsics.X86.Avx2.IsSupported) return;
        var source = new ushort[65536];
        for (var i = 0; i < source.Length; i++) source[i] = (ushort)i;
        var decoded = new float[source.Length];
        fixed (ushort* s = source)
        fixed (float* d = decoded)
            GgmlQuant.DecodeFp16Row(s, d, source.Length);
        for (var i = 0; i < source.Length; i++)
        {
            var expected = BitConverter.UInt16BitsToHalf((ushort)i);
            if (!Half.IsFinite(expected))
            {
                Assert.True(float.IsNaN(decoded[i])); // Inf does not occur in a cache
                continue;
            }
            Assert.Equal(BitConverter.SingleToUInt32Bits((float)expected), BitConverter.SingleToUInt32Bits(decoded[i]));
        }
    }

    [Theory]
    [InlineData(16)]
    [InlineData(37)]
    [InlineData(1024)]
    public void StoredRowsRoundToNearestEvenAndSaturate(int kvDim)
    {
        var rng = new Random(kvDim);
        var row = RandomFloats(rng, kvDim, 40f);
        row[0] = 1e6f;
        row[1] = float.NegativeInfinity;
        row[2] = 65519.99f;           // rounds to 65504
        row[3] = 65520f;              // IEEE rounding gives Inf; the cache saturates
        row[4] = 1f + 1f / 2048f;     // tie, rounds down to even
        row[5] = 1f + 3f / 2048f;     // tie, rounds up to even
        row[6] = 3e-8f;               // rounds to the smallest subnormal
        row[kvDim - 1] = -1e9f;       // scalar tail for kvDim = 37
        row[7] = row[kvDim - 2] = float.NaN;
        var expected = new Half[kvDim];
        for (var i = 0; i < kvDim; i++) expected[i] = (Half)Math.Clamp(row[i], -65504f, 65504f); // Clamp keeps NaN

        var cache = new ushort[3 * kvDim];
        fixed (float* r = row)
        fixed (ushort* c = cache)
            CpuTensorOps.StoreKvRow(r, (byte*)c, KvCacheType.F16, offset: kvDim, kvDim);

        for (var i = 0; i < kvDim; i++)
        {
            Assert.Equal(0, cache[i]);
            if (Half.IsNaN(expected[i])) Assert.True(Half.IsNaN(BitConverter.UInt16BitsToHalf(cache[kvDim + i])));
            else Assert.Equal(BitConverter.HalfToUInt16Bits(expected[i]), cache[kvDim + i]);
            Assert.Equal(0, cache[2 * kvDim + i]);
        }
    }

    [Theory]
    [InlineData(15, 5, 64)]
    [InlineData(14, 2, 64)]
    [InlineData(16, 8, 128)]
    [InlineData(4, 4, 32)]
    [InlineData(8, 1, 96)]
    [InlineData(10, 1, 32)]
    public void F16AttentionIsBitIdenticalToF32AttentionOverRoundedRows(int nHeads, int nKvHeads, int headDim)
    {
        const int maxPos = 300, nTok = 9; // enough tokens for whole-KV-head units with 1 and 4 threads
        var qDim = nHeads * headDim;
        var kvDim = nKvHeads * headDim;
        var rng = new Random(nHeads * 17 + headDim);
        var q = RandomFloats(rng, nTok * qDim);
        var (k16, k32) = RoundToHalf(RandomFloats(rng, maxPos * kvDim));
        var (v16, v32) = RoundToHalf(RandomFloats(rng, maxPos * kvDim));
        var expected = new float[nTok * qDim];
        var actual = new float[nTok * qDim];
        var scale = 1f / MathF.Sqrt(headDim);

        fixed (float* qp = q, kp = k32, vp = v32, ep = expected, ap = actual)
        fixed (ushort* kh = k16, vh = v16)
        {
            foreach (var len in new[] { nTok, 10, 16, 150, maxPos })
            foreach (var window in new[] { 0, 7, 64 })
            foreach (var threads in new[] { 1, 4 })
            {
                var label = $"len={len} window={window} threads={threads}";
                CpuTensorOps.GqaAttentionBatch(qp, kp, vp, ep, nHeads, nKvHeads, headDim, len - nTok, nTok, len, window, scale, threads);
                Array.Fill(actual, float.NaN);
                CpuTensorOps.GqaAttentionBatch(qp, (byte*)kh, (byte*)vh, KvCacheType.F16, ap, nHeads, nKvHeads, headDim, len - nTok, nTok, len, window, scale, threads);
                Assert.True(expected.AsSpan().SequenceEqual(actual), "batch " + label);

                Array.Fill(actual, float.NaN);
                CpuTensorOps.GqaAttentionBatch(qp + (nTok - 1) * qDim, (byte*)kh, (byte*)vh, KvCacheType.F16, ap, nHeads, nKvHeads, headDim, len - 1, 1, len, window, scale, threads);
                Assert.True(expected.AsSpan((nTok - 1) * qDim).SequenceEqual(actual.AsSpan(0, qDim)), "single " + label);
            }

            // Sequences with different positions and different cache types in one batch.
            const int seqs = 4;
            var kc = stackalloc byte*[seqs] { (byte*)kh, (byte*)kp, (byte*)kh, (byte*)kp };
            var vc = stackalloc byte*[seqs] { (byte*)vh, (byte*)vp, (byte*)vh, (byte*)vp };
            var types = stackalloc KvCacheType[seqs] { KvCacheType.F16, KvCacheType.F32, KvCacheType.F16, KvCacheType.F32 };
            var positions = stackalloc int[seqs] { 3, 40, 299, 0 };
            // Without new rows and without rotation, only the attention remains.
            CpuTensorOps.LockstepAttention(new LockstepAttentionArgs
            {
                Q = qp, Out = ap, KCaches = kc, VCaches = vc, KvTypes = types, Positions = positions,
                Heads = nHeads, KvHeads = nKvHeads, HeadDim = headDim, Scale = scale
            }, seqs, threads: 4);
            for (var b = 0; b < seqs; b++)
                CpuTensorOps.GqaAttentionSingle(qp + b * qDim, kp, vp, ep + b * qDim, nHeads, nKvHeads, headDim, positions[b], positions[b] + 1, 0, scale, 1);
            Assert.True(expected.AsSpan(0, seqs * qDim).SequenceEqual(actual.AsSpan(0, seqs * qDim)), "multi-sequence");
        }
    }

    [Theory]
    [InlineData(4, 2, 48, 100)]   // head size is not a multiple of 32
    [InlineData(4, 2, 20, 100)]   // head size is not a multiple of 8
    [InlineData(6, 2, 64, 2100)]  // range is longer than the 2-pass limit
    public void F16StreamingAttentionMatchesF32Attention(int nHeads, int nKvHeads, int headDim, int len)
    {
        var qDim = nHeads * headDim;
        var kvDim = nKvHeads * headDim;
        var rng = new Random(len + headDim);
        var q = RandomFloats(rng, 2 * qDim, 2f);
        var (k16, k32) = RoundToHalf(RandomFloats(rng, len * kvDim, 2f));
        var (v16, v32) = RoundToHalf(RandomFloats(rng, len * kvDim, 2f));
        var expected = new float[2 * qDim];
        var actual = new float[2 * qDim];
        fixed (float* qp = q, kp = k32, vp = v32, ep = expected, ap = actual)
        fixed (ushort* kh = k16, vh = v16)
        {
            CpuTensorOps.GqaAttentionBatch(qp, kp, vp, ep, nHeads, nKvHeads, headDim, len - 2, 2, len, 0, 0.2f, 2);
            CpuTensorOps.GqaAttentionBatch(qp, (byte*)kh, (byte*)vh, KvCacheType.F16, ap, nHeads, nKvHeads, headDim, len - 2, 2, len, 0, 0.2f, 2);
            for (var i = 0; i < expected.Length; i++)
                Assert.True(MathF.Abs(expected[i] - actual[i]) < 2e-5f, $"batch at {i}: {expected[i]} vs {actual[i]}");
            CpuTensorOps.GqaAttentionBatch(qp + qDim, (byte*)kh, (byte*)vh, KvCacheType.F16, ap, nHeads, nKvHeads, headDim, len - 1, 1, len, 0, 0.2f, 2);
            for (var i = 0; i < qDim; i++)
                Assert.True(MathF.Abs(expected[qDim + i] - actual[i]) < 2e-5f, $"single at {i}: {expected[qDim + i]} vs {actual[i]}");
        }
    }

    [Theory]
    [InlineData(32)] // shared-KV path
    [InlineData(48)] // streaming path
    public void F16AttentionPropagatesNaN(int headDim)
    {
        const int len = 10;
        var q = RandomFloats(new Random(3), headDim);
        var k = new ushort[len * headDim];
        var v = new ushort[len * headDim];
        var o = new float[headDim];
        fixed (float* qp = q, op = o)
        fixed (ushort* kp = k, vp = v)
        {
            v[4 * headDim + 3] = 0x7E00;
            CpuTensorOps.GqaAttentionBatch(qp, (byte*)kp, (byte*)vp, KvCacheType.F16, op, 1, 1, headDim, len - 1, 1, len, 0, 1f, 1);
            Assert.True(float.IsNaN(o[3]));
            Assert.Equal(0f, o[2]);
        }
    }

    [Theory]
    [InlineData(KvCacheType.F32)]
    [InlineData(KvCacheType.F16)]
    public void CheckpointOfASequenceWithoutHostDataIsRejected(KvCacheType type)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synth-f16-disposed-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, "llama");
            using var weights = LlmWeights.Load(path);
            using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 1, BatchThreads = 1, KvCacheType = type });
            var sequence = engine.CreateSequence();
            engine.ForwardTokens(sequence, [1, 4, 5], new float[weights.Params.VocabSize], computeLogits: true);
            sequence.Dispose();
            Assert.Throws<InvalidOperationException>(() => sequence.SerializeCheckpoint(3));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void RestoredF16CacheSaturatesInfinityFromAnF32Snapshot()
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synth-f16-inf-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, "llama");
            using var weights = LlmWeights.Load(path);
            using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 1, BatchThreads = 1, KvCacheType = KvCacheType.F32 });
            using var sequence = engine.CreateSequence();
            engine.ForwardTokens(sequence, [1, 4, 5], new float[weights.Params.VocabSize], computeLogits: true);
            sequence.KvLayers[0].K[1] = 1e6f;
            sequence.KvLayers[0].V[2] = -70000f;
            sequence.KvLayers[0].V[3] = float.NaN;
            using var restored = LlmSequenceState.DeserializeCheckpoint(weights.Params, 64, sequence.SerializeCheckpoint(3), KvCacheType.F16);
            Assert.Equal(0x7BFF, restored.KvLayers[0].K16[1]);
            Assert.Equal(0xFBFF, restored.KvLayers[0].V16[2]);
            Assert.True(Half.IsNaN(BitConverter.UInt16BitsToHalf(restored.KvLayers[0].V16[3])));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Theory]
    [InlineData(KvCacheType.F32)]
    [InlineData(KvCacheType.F16)]
    public void LayerCacheGrowsClonesAndStopsAtTheContextLimit(KvCacheType type)
    {
        const int kvDim = 24, maxTokens = 500;
        using var cache = new LlmLayerKvCache(kvDim, maxTokens, type, 64);
        var f16 = type == KvCacheType.F16;
        Assert.Equal(!f16, cache.K.Length > 0);
        Assert.Equal(f16, cache.K16.Length > 0);

        for (var i = 0; i < 64 * kvDim; i++)
        {
            if (f16) { cache.K16[i] = (ushort)i; cache.V16[i] = (ushort)(i + 7); }
            else { cache.K[i] = i; cache.V[i] = i + 7; }
        }
        cache.EnsureCapacity(65);
        Assert.Equal(128, cache.CapacityTokens);
        cache.EnsureCapacity(maxTokens);
        Assert.Equal(maxTokens, cache.CapacityTokens);
        using var clone = cache.Clone(64);
        Assert.Equal(type, clone.Type);
        for (var i = 0; i < 64 * kvDim; i++)
        {
            Assert.Equal(i, f16 ? clone.K16[i] : clone.K[i]);
            Assert.Equal(i + 7, f16 ? clone.V16[i] : clone.V[i]);
            Assert.Equal(i, f16 ? cache.K16[i] : cache.K[i]);
        }
        Assert.Throws<InvalidOperationException>(() => cache.EnsureCapacity(maxTokens + 1));
    }

    [Theory]
    [InlineData("llama")]
    [InlineData("qwen2")]
    [InlineData("qwen3")]
    [InlineData("qwen35")]
    [InlineData("qwen35-equal")]
    [InlineData("lfm2")]
    [InlineData("gemma4")]
    public void F16EngineKeepsRoundedRowsThroughEverySequenceOperation(string arch)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synth-f16-{arch}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch);
            using var weights = LlmWeights.Load(path);
            var vocab = weights.Params.VocabSize;
            int[] prompt = [1, 4, 5, 6, 7, 8, 9, 10, 11, 12];
            var logitsF32 = new float[vocab];
            var logitsF16 = new float[vocab];
            var other = new float[vocab];

            using var f32 = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 2, BatchThreads = 4, KvCacheType = KvCacheType.F32 });
            using var f16 = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 2, BatchThreads = 4, KvCacheType = KvCacheType.F16 });
            Assert.Equal(KvCacheType.F32, f32.KvCacheType);
            Assert.Equal(KvCacheType.F16, f16.KvCacheType);
            Assert.Contains("F32 KV", f32.PlacementDescription);
            Assert.DoesNotContain("KV", f16.PlacementDescription);

            using var s32 = f32.CreateSequence();
            using var s16 = f16.CreateSequence();
            f32.ForwardTokens(s32, prompt, logitsF32, computeLogits: true);
            f16.ForwardTokens(s16, prompt, logitsF16, computeLogits: true);
            Assert.Equal(KvCacheType.F16, s16.KvCacheType);
            AssertClose(logitsF32, logitsF16, 2e-2f, "F32 vs F16 prefill");

            // The first attention layer has the same input in both engines, thus its F16 rows are the rounded F32 rows.
            var first = Array.FindIndex(s16.KvLayers, l => l != null);
            Assert.True(first >= 0);
            var row32 = s32.KvLayers[first];
            var row16 = s16.KvLayers[first];
            Assert.Empty(row16.K);
            Assert.Empty(row16.V);
            foreach (var i in row16.Layout.PlainIndices(prompt.Length))
            {
                AssertRounded(row32.K[i], row16.K16[i]);
                AssertRounded(row32.V[i], row16.V16[i]);
            }

            // Token-by-token decode.
            using (var sequential = f16.CreateSequence())
            {
                for (var t = 0; t < prompt.Length; t++)
                    f16.ForwardTokens(sequential, prompt.AsSpan(t, 1), other, computeLogits: true);
                AssertClose(logitsF16, other, 2e-2f, "prefill vs sequential");
            }

            // Checkpoint: the F16 cache is restored without rounding, and the snapshot can be read by either cache type.
            var snapshot = f16.SerializeCheckpoint(s16, prompt.Length);
            using var restored = f16.DeserializeCheckpoint(snapshot, prompt.Length);
            Assert.Equal(KvCacheType.F16, restored.KvCacheType);
            for (var il = 0; il < s16.KvLayers.Length; il++)
            {
                if (s16.KvLayers[il] == null) continue;
                var layout = s16.KvLayers[il].Layout;
                Assert.Equal(layout.PlainRows(s16.KvLayers[il].K16, prompt.Length), layout.PlainRows(restored.KvLayers[il].K16, prompt.Length));
                Assert.Equal(layout.PlainRows(s16.KvLayers[il].V16, prompt.Length), layout.PlainRows(restored.KvLayers[il].V16, prompt.Length));
            }
            Assert.Equal(snapshot, f16.SerializeCheckpoint(restored, prompt.Length));
            using var restored32 = f32.DeserializeCheckpoint(snapshot, prompt.Length);
            Assert.Equal(KvCacheType.F32, restored32.KvCacheType);
            Assert.Equal(snapshot, f32.SerializeCheckpoint(restored32, prompt.Length));

            // Fork, restored state, and an F32 restore of the same rows give the same next logits.
            int[] next = [13];
            var expected = new float[vocab];
            using var fork = f16.ForkSequence(s16);
            Assert.Equal(KvCacheType.F16, fork.KvCacheType);
            f16.ForwardTokens(s16, next, expected, computeLogits: true);
            f16.ForwardTokens(fork, next, other, computeLogits: true);
            AssertClose(expected, other, SamePathTolerance, "fork");
            if (!weights.Params.IsRecurrentLayer.Any(r => r)) // a snapshot has no conv/SSM state
            {
                f16.ForwardTokens(restored, next, other, computeLogits: true);
                AssertClose(expected, other, SamePathTolerance, "restored to F16");
                f32.ForwardTokens(restored32, next, other, computeLogits: true);
                // Only the row of the new token is not rounded. The largest difference in 250 random models was 3.3e-3 (gemma4).
                AssertClose(expected, other, 2e-2f, "restored to F32");
            }

            // Lockstep batch.
            using var b0 = f16.CreateSequence();
            f16.ForwardTokens(b0, prompt, other, computeLogits: false);
            using var b1 = f16.ForkSequence(b0);
            float[][] batch = [new float[vocab], new float[vocab]];
            f16.ForwardBatchSingleToken([b0, b1], [13, 14], batch);
            AssertClose(expected, batch[0], 1e-4f, "batch vs single");

            // Rewind and run again.
            f16.RewindSequence(s16, 0);
            f16.ForwardTokens(s16, prompt, other, computeLogits: true);
            AssertClose(logitsF16, other, SamePathTolerance, "rewind");
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Theory]
    [InlineData(LlmCompatibility.None, null, KvCacheType.F16)]
    [InlineData(LlmCompatibility.LlamaCpp, null, KvCacheType.F16)]
    [InlineData(LlmCompatibility.Ollama, null, KvCacheType.F16)]
    [InlineData(LlmCompatibility.None, KvCacheType.F32, KvCacheType.F32)]
    [InlineData(LlmCompatibility.None, KvCacheType.F16, KvCacheType.F16)]
    [InlineData(LlmCompatibility.Ollama, KvCacheType.F32, KvCacheType.F32)]
    public void ExplicitKvCacheTypeOverridesTheCompatibilityPreset(LlmCompatibility compatibility, KvCacheType? explicitType, KvCacheType expected)
    {
        var options = new LlmEngineOptions { Compatibility = compatibility, KvCacheType = explicitType };
        Assert.Equal(expected, options.EffectiveKvCacheType);
    }

    [Fact]
    public void EveryConstructorUsesF16ByDefault()
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synth-kv-default-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, "llama");
            using var weights = LlmWeights.Load(path);
            using var positional = new LlmEngine(weights, 64, 1, 1);
            using var options = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 1, BatchThreads = 1 });
            using var sequence = new LlmSequenceState(weights.Params, 64);
            using var restored = LlmSequenceState.DeserializeCheckpoint(weights.Params, 64, sequence.SerializeCheckpoint(0));
            foreach (var engine in new[] { positional, options })
            {
                using var created = engine.CreateSequence();
                Assert.Equal(KvCacheType.F16, engine.KvCacheType);
                Assert.Equal(KvCacheType.F16, created.KvCacheType);
            }
            Assert.Equal(KvCacheType.F16, sequence.KvCacheType);
            Assert.Equal(KvCacheType.F16, restored.KvCacheType);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void InvalidOptionsAreRejected()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => LlmEngineOptions.GetDefaultKvCacheType((LlmCompatibility)99));
        Assert.Throws<ArgumentOutOfRangeException>(() => _ = new LlmEngineOptions { KvCacheType = (KvCacheType)7 }.EffectiveKvCacheType);
    }

    /// <summary>The two engines can use projection kernels with a different summation order, so the half can also be a neighbor of the rounded value.</summary>
    private static void AssertRounded(float expected, ushort actual)
    {
        var value = (float)BitConverter.UInt16BitsToHalf(actual);
        Assert.True(MathF.Abs(expected - value) <= MathF.Max(MathF.Abs(expected) / 2048f, 6e-8f) + 1e-6f, $"{expected} vs {value}");
    }

    private static void AssertClose(float[] expected, float[] actual, float tolerance, string label)
    {
        for (var i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= tolerance, $"{label} at {i}: {expected[i]} vs {actual[i]}");
    }
}
