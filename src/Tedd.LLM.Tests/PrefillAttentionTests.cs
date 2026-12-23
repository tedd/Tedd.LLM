// Purpose: verify the packed prefill attention against a scalar reference and against the per-token operators.
// Responsibilities: cover GQA shapes, tile tails, start positions, sliding windows, both KV cache types, the KV cache content, QK-norm, both RoPE modes, the output gate, and the path of a caller that does not own the worker pool.
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

/// <summary>These tests hold the worker pool. The engine of a parallel test then uses other kernels with other rounding, so this class runs alone.</summary>
[CollectionDefinition(nameof(PrefillAttentionTests), DisableParallelization = true)]
public sealed class PrefillAttentionCollection;

[Collection(nameof(PrefillAttentionTests))]
public sealed unsafe class PrefillAttentionTests
{
    private const float Eps = 1e-6f;

    private static float[] RandomFloats(Random rng, int n, float range = 1f)
    {
        var a = new float[n];
        for (var i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * range;
        return a;
    }

    private static (float[] Cos, float[] Sin) RopeTables(int positions, int half)
    {
        var cos = new float[positions * half];
        var sin = new float[positions * half];
        for (var p = 0; p < positions; p++)
            for (var i = 0; i < half; i++)
                (sin[p * half + i], cos[p * half + i]) = MathF.SinCos(p * MathF.Pow(10000f, -(float)i / half));
        return (cos, sin);
    }

    /// <summary>One attention problem: the inputs of all positions, the KV caches after the old store path, and the queries after the old QK-norm and RoPE path.</summary>
    private sealed class Case
    {
        public readonly int Heads, KvHeads, HeadDim, RotDim, Tokens, StartPos, Window;
        public readonly KvCacheType Type;
        public readonly RopeMode Mode;
        public readonly bool NormalizeV;
        public readonly float Scale;
        public readonly float[] Q, K, V, NormQ, NormK, Cos, Sin, RotatedQ;
        public readonly byte[] KCache, VCache;

        public int Positions => StartPos + Tokens;
        public int QDim => Heads * HeadDim;
        public int KvDim => KvHeads * HeadDim;
        public int ElementSize => Type == KvCacheType.F16 ? 2 : 4;

        public Case(int heads, int kvHeads, int headDim, int tokens, int startPos, int window, KvCacheType type, RopeMode mode = RopeMode.NeoX, bool norm = false, bool normalizeV = false, int rotDim = 0, float range = 1f)
        {
            (Heads, KvHeads, HeadDim, Tokens, StartPos, Window, Type, Mode, NormalizeV) = (heads, kvHeads, headDim, tokens, startPos, window, type, mode, normalizeV);
            RotDim = rotDim > 0 ? rotDim : headDim;
            Scale = 1f / MathF.Sqrt(headDim);
            var rng = new Random(heads * 1009 + headDim * 31 + tokens * 7 + startPos + window);
            Q = RandomFloats(rng, tokens * QDim, range);
            K = RandomFloats(rng, Positions * KvDim, range);
            V = RandomFloats(rng, Positions * KvDim);
            NormQ = norm ? RandomFloats(rng, headDim, 2f) : null;
            NormK = norm ? RandomFloats(rng, headDim, 2f) : null;
            (Cos, Sin) = RopeTables(Positions, RotDim / 2);

            KCache = new byte[Positions * KvDim * ElementSize];
            VCache = new byte[KCache.Length];
            RotatedQ = (float[])Q.Clone();
            var k = (float[])K.Clone();
            var v = (float[])V.Clone();
            fixed (float* q = RotatedQ, kp = k, vp = v, nq = NormQ, nk = NormK, cos = Cos, sin = Sin)
            fixed (byte* kc = KCache, vc = VCache)
            {
                CpuTensorOps.ApplyQkNormRopeAndStoreKv(q, kp, vp, kc, vc, type, null, nk, normalizeV, Positions, 0, 0, kvHeads, headDim, RotDim, Eps, 0f, mode, null, 1, cos, sin);
                CpuTensorOps.ApplyQkNormRopeAndStoreKv(q, null, null, null, null, type, nq, null, false, tokens, startPos, heads, 0, headDim, RotDim, Eps, 0f, mode, null, 1, cos, sin);
            }
        }

        /// <summary>
        /// Packed attention. With <paramref name="fromCache"/>, the KV cache already holds the rows of the tokens (Gemma 4 layers without their own KV).
        /// Otherwise the call must store them, and the cache content must be identical to the content after the old store path.
        /// </summary>
        public float[] Run(int threads, bool fromCache = false, float[] gate = null)
        {
            var output = new float[Tokens * QDim + 1];
            Array.Fill(output, float.NaN);
            var kCache = (byte[])KCache.Clone();
            var vCache = (byte[])VCache.Clone();
            if (!fromCache)
            {
                kCache.AsSpan(StartPos * KvDim * ElementSize).Fill(0xFF);
                vCache.AsSpan(StartPos * KvDim * ElementSize).Fill(0xFF);
            }
            var k = K.AsSpan(StartPos * KvDim).ToArray();
            var v = V.AsSpan(StartPos * KvDim).ToArray();
            fixed (float* q = gate == null ? Q : Interleave(Q, gate), kp = k, vp = v, o = output, nq = NormQ, nk = NormK, cos = Cos, sin = Sin)
            fixed (byte* kc = kCache, vc = vCache)
            {
                PrefillAttention.Run(new PrefillAttentionArgs
                {
                    Q = q, GatedQ = gate != null, K = fromCache ? null : kp, V = fromCache ? null : vp, Out = o, KCache = kc, VCache = vc, KvType = Type,
                    QNormW = nq, KNormW = nk, NormalizeV = NormalizeV, Cos = cos, Sin = sin, RopeMode = Mode,
                    Tokens = Tokens, StartPos = StartPos, Heads = Heads, KvHeads = KvHeads, HeadDim = HeadDim, RotDim = RotDim,
                    Window = Window, Eps = Eps, Scale = Scale
                }, threads);
            }
            Assert.True(float.IsNaN(output[^1]), "write past the end of the output");
            Assert.True(KCache.AsSpan().SequenceEqual(kCache), "K cache");
            Assert.True(VCache.AsSpan().SequenceEqual(vCache), "V cache");
            return output[..^1];
        }

        /// <summary>[token][head][query | gate], the layout of the Qwen3.5 projection.</summary>
        private float[] Interleave(float[] queries, float[] gate)
        {
            var qg = new float[2 * queries.Length];
            for (var i = 0; i < queries.Length; i += HeadDim)
            {
                Array.Copy(queries, i, qg, 2 * i, HeadDim);
                Array.Copy(gate, i, qg, 2 * i + HeadDim, HeadDim);
            }
            return qg;
        }

        /// <summary>The per-token operator over the same cache.</summary>
        public float[] RunPerToken()
        {
            var output = new float[Tokens * QDim];
            fixed (float* q = RotatedQ, o = output)
            fixed (byte* kc = KCache, vc = VCache)
                CpuTensorOps.GqaAttentionBatch(q, kc, vc, Type, o, Heads, KvHeads, HeadDim, StartPos, Tokens, Positions, Window, Scale, 1);
            return output;
        }

        /// <summary>Scalar attention over the cache content.</summary>
        public float[] Reference()
        {
            var k = Decode(KCache);
            var v = Decode(VCache);
            var output = new float[Tokens * QDim];
            var weights = new double[Positions];
            for (var t = 0; t < Tokens; t++)
            for (var h = 0; h < Heads; h++)
            {
                var pos = StartPos + t;
                var first = Window > 0 ? Math.Max(0, pos - Window + 1) : 0;
                var kvHead = h / (Heads / KvHeads);
                var max = double.NegativeInfinity;
                for (var p = first; p <= pos; p++)
                {
                    var dot = 0.0;
                    for (var d = 0; d < HeadDim; d++) dot += (double)RotatedQ[t * QDim + h * HeadDim + d] * k[p * KvDim + kvHead * HeadDim + d];
                    weights[p] = dot * Scale;
                    max = Math.Max(max, weights[p]);
                }
                var sum = 0.0;
                for (var p = first; p <= pos; p++) sum += weights[p] = Math.Exp(weights[p] - max);
                for (var d = 0; d < HeadDim; d++)
                {
                    var o = 0.0;
                    for (var p = first; p <= pos; p++) o += weights[p] * v[p * KvDim + kvHead * HeadDim + d];
                    output[t * QDim + h * HeadDim + d] = (float)(o / sum);
                }
            }
            return output;
        }

        private float[] Decode(byte[] cache)
        {
            var values = new float[Positions * KvDim];
            for (var i = 0; i < values.Length; i++)
                values[i] = Type == KvCacheType.F16 ? (float)BitConverter.ToHalf(cache, i * 2) : BitConverter.ToSingle(cache, i * 4);
            return values;
        }
    }

    private static float MaxError(float[] expected, float[] actual)
    {
        var max = 0f;
        for (var i = 0; i < expected.Length; i++) max = MathF.Max(max, MathF.Abs(expected[i] - actual[i]));
        return max;
    }

    private static void AssertClose(float[] expected, float[] actual, string label, float tolerance = 3e-6f)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= tolerance, $"{label} at {i}: {expected[i]} vs {actual[i]}");
    }

    [Theory]
    [InlineData(15, 5, 64)]
    [InlineData(14, 2, 64)]
    [InlineData(16, 8, 128)]
    [InlineData(8, 2, 256)]
    public void MatchesTheScalarReference(int heads, int kvHeads, int headDim)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        Assert.True(PrefillAttention.Supports(heads, kvHeads, headDim));
        foreach (var tokens in new[] { 8, 15, 16, 17, 33, 128 })
        foreach (var startPos in new[] { 0, 50 })
        foreach (var window in new[] { 0, 5, 16, 40 })
        foreach (var type in new[] { KvCacheType.F32, KvCacheType.F16 })
        {
            var c = new Case(heads, kvHeads, headDim, tokens, startPos, window, type);
            var label = $"tokens={tokens} start={startPos} window={window} {type}";
            var expected = c.Reference();
            var single = c.Run(threads: 1);
            AssertClose(expected, single, label);
            // The result does not depend on the worker that computes a unit, or on where K and V come from.
            Assert.True(single.AsSpan().SequenceEqual(c.Run(threads: 6)), "threads " + label);
            Assert.True(single.AsSpan().SequenceEqual(c.Run(threads: 6, fromCache: true)), "from cache " + label);
        }
    }

    [Theory]
    [InlineData(RopeMode.Normal, false, 64)]
    [InlineData(RopeMode.Normal, true, 64)]
    [InlineData(RopeMode.NeoX, true, 64)]
    [InlineData(RopeMode.NeoX, true, 32)]   // partial RoPE (Qwen3.5)
    public void NormalizesRotatesAndStoresAsThePerTokenOperators(RopeMode mode, bool norm, int rotDim)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        foreach (var type in new[] { KvCacheType.F32, KvCacheType.F16 })
        {
            var c = new Case(6, 2, 64, 37, 11, 0, type, mode, norm, normalizeV: norm, rotDim);
            AssertClose(c.Reference(), c.Run(threads: 3), $"{mode} norm={norm} rot={rotDim} {type}");
        }
    }

    /// <summary>The store of a batch without attention, for example in the last layer. The sleep makes workers late, so that the caller computes their tokens again.</summary>
    [Theory]
    [InlineData(KvCacheType.F32, true)]
    [InlineData(KvCacheType.F32, false)]
    [InlineData(KvCacheType.F16, true)]
    [InlineData(KvCacheType.F16, false)]
    public void TheParallelStoreHasTheBitsOfTheSerialStore(KvCacheType type, bool cachedTables)
    {
        const int heads = 6, kvHeads = 2, headDim = 64, rotDim = 32, startPos = 59;
        var layout = new KvLayout(kvHeads, headDim, KvLayout.EngineChunkShift);
        var rng = new Random(11);
        float[] normQ = RandomFloats(rng, headDim, 2f), normK = RandomFloats(rng, headDim, 2f);
        var (cos, sin) = RopeTables(128, rotDim / 2);

        (float[] Q, byte[] K, byte[] V) Store(float[] q, float[] k, float[] v, int tokens, int firstQuery, int threads)
        {
            (q, k, v) = ((float[])q.Clone(), (float[])k.Clone(), (float[])v.Clone());
            var kCache = new byte[layout.Elements(startPos + tokens) * (type == KvCacheType.F16 ? 2 : 4)];
            var vCache = new byte[kCache.Length];
            fixed (float* pq = q, pk = k, pv = v, nq = normQ, nk = normK, pCos = cos, pSin = sin)
            fixed (byte* kc = kCache, vc = vCache)
                CpuTensorOps.ApplyQkNormRopeAndStoreKv(pq, pk, pv, kc, vc, type, nq, nk, true, tokens, startPos, heads, kvHeads, headDim, rotDim, Eps, 10000f, RopeMode.NeoX, null, threads,
                    cachedTables ? pCos : null, cachedTables ? pSin : null, layout, firstQuery, [q, k, v, normQ, normK, cos, sin]);
            return (q, kCache, vCache);
        }

        var pool = CpuWorkerPool.Shared;
        var repeated = pool.RepeatedUnits;
        try
        {
            // The caller can be so fast that no worker gets a unit in one round.
            for (var round = 0; round < 200 && pool.RepeatedUnits == repeated; round++)
            foreach (var tokens in new[] { 8, 9, 35 })
            foreach (var firstQuery in new[] { 0, 5, tokens - 1, tokens })
            {
                float[] q = RandomFloats(rng, tokens * heads * headDim), k = RandomFloats(rng, tokens * kvHeads * headDim), v = RandomFloats(rng, k.Length);
                pool.SleepEveryNthUnit = 0;
                var expected = Store(q, k, v, tokens, firstQuery, threads: 1);
                Assert.Equal(q[..(firstQuery * heads * headDim)], expected.Q[..(firstQuery * heads * headDim)]);
                foreach (var sleep in new[] { 0, 1 })
                {
                    pool.SleepEveryNthUnit = sleep;
                    var actual = Store(q, k, v, tokens, firstQuery, threads: 4);
                    var label = $"tokens={tokens} firstQuery={firstQuery} sleep={sleep}";
                    Assert.True(expected.Q.AsSpan().SequenceEqual(actual.Q), "queries " + label);
                    Assert.True(expected.K.AsSpan().SequenceEqual(actual.K), "K cache " + label);
                    Assert.True(expected.V.AsSpan().SequenceEqual(actual.V), "V cache " + label);
                }
            }
        }
        finally
        {
            pool.SleepEveryNthUnit = 0;
        }
        Assert.True(pool.RepeatedUnits > repeated);
    }

    [Theory]
    [InlineData(KvCacheType.F32)]
    [InlineData(KvCacheType.F16)]
    public void AppliesTheOutputGateOfAnInterleavedQueryBuffer(KvCacheType type)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        var c = new Case(8, 2, 256, 37, 11, 0, type, norm: true);
        var gate = RandomFloats(new Random(5), c.Tokens * c.QDim, 8f);
        var expected = c.Run(threads: 1);
        fixed (float* o = expected, g = gate) CpuTensorOps.SigmoidMulInPlace(o, g, expected.Length);
        Assert.True(expected.AsSpan().SequenceEqual(c.Run(threads: 4, gate: gate)));
    }

    [Theory]
    [InlineData(KvCacheType.F32)]
    [InlineData(KvCacheType.F16)]
    public void NaNInACachedValueReachesTheOutputsOfItsKvHead(KvCacheType type)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        const int position = 4, kvHead = 1, column = 3;
        var c = new Case(6, 2, 64, 37, 11, 0, type);
        var element = (position * c.KvDim + kvHead * c.HeadDim + column) * c.ElementSize;
        if (type == KvCacheType.F16) BitConverter.TryWriteBytes(c.VCache.AsSpan(element), Half.NaN);
        else BitConverter.TryWriteBytes(c.VCache.AsSpan(element), float.NaN);

        var perToken = c.RunPerToken();
        var packed = c.Run(threads: 4);
        for (var i = 0; i < packed.Length; i++)
        {
            var expected = i / c.HeadDim % c.Heads / (c.Heads / c.KvHeads) == kvHead && i % c.HeadDim == column;
            Assert.True(expected == float.IsNaN(perToken[i]), $"per token at {i}: {perToken[i]}");
            Assert.True(expected == float.IsNaN(packed[i]), $"packed at {i}: {packed[i]}");
        }
    }

    [Fact]
    public void LargeScoresAndLongRangesMatchTheScalarReference()
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        // Scores up to several hundred: most weights underflow, and one ULP of a score is a relative weight error of 3e-5.
        // The limit is therefore relative to the error of the per-token operator. A lane adds all products of a head in sequence, but the per-token
        // dot product adds 32 short chains, so a somewhat larger rounding error is normal. 700 positions use several value blocks.
        var c = new Case(4, 2, 32, 40, 660, 0, KvCacheType.F32, range: 20f);
        var expected = c.Reference();
        var (packed, perToken) = (MaxError(expected, c.Run(threads: 4)), MaxError(expected, c.RunPerToken()));
        Assert.True(packed <= 3f * perToken, $"packed {packed}, per token {perToken}");
        c = new Case(4, 2, 32, 40, 660, 300, KvCacheType.F16);
        AssertClose(c.Reference(), c.Run(threads: 4), "long window");
    }

    [Fact]
    public void CallerWithoutTheWorkerPoolGetsTheSameResult()
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        var c = new Case(15, 5, 64, 33, 20, 0, KvCacheType.F32);
        var expected = c.Run(threads: 4);
        var spin = new SpinWait();
        while (!CpuWorkerPool.Shared.TryAcquire()) spin.SpinOnce();
        try { Assert.True(expected.AsSpan().SequenceEqual(c.Run(threads: 4))); }
        finally { CpuWorkerPool.Shared.Release(); }
    }

    [Fact]
    public void UnsuitableShapesAreRejected()
    {
        Assert.False(PrefillAttention.Supports(4, 2, 24));
        Assert.False(PrefillAttention.Supports(5, 2, 64));
    }

    [Theory]
    [InlineData("llama", 1)]
    [InlineData("qwen2", 1)]
    [InlineData("qwen3", 1)]
    [InlineData("qwen35", 1)]
    [InlineData("qwen35", 2)] // Only an attention layer before the last layer uses the packed path.
    [InlineData("lfm2", 1)]
    [InlineData("lfm2", 2)]
    [InlineData("gemma4", 1)]
    public void EnginePrefillInChunksMatchesTokenByTokenEvaluation(string arch, int repeats)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synth-attn-{arch}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, repeats: repeats);
            using var weights = LlmWeights.Load(path);
            var vocab = weights.Params.VocabSize;
            var prompt = new int[45];
            for (var i = 0; i < prompt.Length; i++) prompt[i] = 4 + i * 5 % 12;
            foreach (var type in new[] { KvCacheType.F32, KvCacheType.F16 })
            {
                using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 1, BatchThreads = 4, KvCacheType = type });
                var expected = new float[vocab];
                using (var s = engine.CreateSequence())
                    foreach (var token in prompt) engine.ForwardTokens(s, [token], expected, computeLogits: true);

                foreach (var chunks in new int[][] { [45], [20, 25], [3, 8, 34] })
                {
                    var actual = new float[vocab];
                    using var s = engine.CreateSequence();
                    var done = 0;
                    foreach (var n in chunks)
                    {
                        engine.ForwardTokens(s, prompt.AsSpan(done, n), actual, computeLogits: true);
                        done += n;
                    }
                    AssertClose(expected, actual, $"{arch} {type} chunks={string.Join('+', chunks)}", 2e-2f);
                }
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }
}
