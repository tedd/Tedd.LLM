// Purpose: prove that the chunked row order of the KV cache has no effect on results.
// Responsibilities: compare offsets, cache growth, fork, snapshots and all attention operators with plain rows, bit for bit, and the attention with a double reference.
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

internal static class KvLayoutTestExtensions
{
    /// <summary>Cache index of each element of the first positions, in the order [position][KV head][element].</summary>
    public static IEnumerable<int> PlainIndices(this KvLayout layout, int tokens)
    {
        for (var p = 0; p < tokens; p++)
            for (var h = 0; h < layout.KvHeads; h++)
                for (var d = 0; d < layout.HeadDim; d++)
                    yield return (int)layout.Offset(p, h) + d;
    }

    public static T[] PlainRows<T>(this KvLayout layout, T[] cache, int tokens) => layout.PlainIndices(tokens).Select(i => cache[i]).ToArray();

    /// <summary>A cache in this row order from plain rows. Unused elements are filled with <paramref name="unused"/>.</summary>
    public static T[] FromPlainRows<T>(this KvLayout layout, T[] rows, T unused)
    {
        var tokens = rows.Length / (layout.KvHeads * layout.HeadDim);
        var cache = new T[layout.Elements(tokens)];
        Array.Fill(cache, unused);
        var next = 0;
        foreach (var i in layout.PlainIndices(tokens)) cache[i] = rows[next++];
        return cache;
    }
}

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed unsafe class KvLayoutTests
{
    private static float[] RandomFloats(Random rng, int n) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 4 - 2)).ToArray();

    private static ushort[] ToHalf(float[] values) => values.Select(v => BitConverter.HalfToUInt16Bits((Half)v)).ToArray();

    [Theory]
    [InlineData(1, 24, 6)]
    [InlineData(5, 64, 6)]
    [InlineData(3, 8, 0)]
    [InlineData(2, 16, 3)]
    public void EachRowHasItsOwnPlaceInThePrefix(int kvHeads, int headDim, int shift)
    {
        const int Tokens = 200;
        var layout = new KvLayout(kvHeads, headDim, shift);
        var used = new HashSet<int>();
        for (var p = 0; p < Tokens; p++)
            for (var h = 0; h < kvHeads; h++)
            {
                var offset = (int)layout.Offset(p, h);
                Assert.InRange(offset + headDim, headDim, layout.Elements(p + 1));
                for (var d = 0; d < headDim; d++) Assert.True(used.Add(offset + d));
                var end = layout.RunEnd(p, Tokens);
                Assert.InRange(end, p + 1, Tokens);
                for (var i = p; i < end; i++) Assert.Equal(offset + (long)(i - p) * layout.RowStep, layout.Offset(i, h));
            }
    }

    [Theory]
    [InlineData(KvCacheType.F32)]
    [InlineData(KvCacheType.F16)]
    public void GrowthAndCloneKeepTheRows(KvCacheType type)
    {
        const int KvHeads = 3, HeadDim = 16, MaxTokens = 333;
        using var cache = new LlmLayerKvCache(new KvLayout(KvHeads, HeadDim, KvLayout.EngineChunkShift), MaxTokens, type, 64);
        var written = 0;
        void Write(int tokens)
        {
            for (; written < tokens; written++)
                for (var h = 0; h < KvHeads; h++)
                    for (var d = 0; d < HeadDim; d++)
                    {
                        var i = (int)cache.Layout.Offset(written, h) + d;
                        if (type == KvCacheType.F16) { cache.K16[i] = (ushort)(written * 7 + h * 100 + d); cache.V16[i] = (ushort)(written * 11 + h * 100 + d); }
                        else { cache.K[i] = written * 7 + h * 100 + d; cache.V[i] = written * 11 + h * 100 + d; }
                    }
        }
        void Check(LlmLayerKvCache c, int tokens)
        {
            var next = 0;
            foreach (var i in c.Layout.PlainIndices(tokens))
            {
                int p = next / (KvHeads * HeadDim), h = next / HeadDim % KvHeads, d = next++ % HeadDim;
                Assert.Equal(p * 7 + h * 100 + d, type == KvCacheType.F16 ? c.K16[i] : (int)c.K[i]);
                Assert.Equal(p * 11 + h * 100 + d, type == KvCacheType.F16 ? c.V16[i] : (int)c.V[i]);
            }
        }
        foreach (var tokens in new[] { 10, 64, 65, 200, MaxTokens })
        {
            cache.EnsureCapacity(tokens);
            Assert.InRange(cache.CapacityTokens, tokens, MaxTokens);
            Write(tokens);
            Check(cache, tokens);
            using var clone = cache.Clone(tokens - 5);
            Check(clone, tokens - 5);
        }
        Assert.Throws<InvalidOperationException>(() => cache.EnsureCapacity(MaxTokens + 1));
    }

    [Theory]
    [InlineData(6, 2, 64)]
    [InlineData(15, 5, 32)]
    [InlineData(14, 1, 64)]  // more heads than one group can hold
    [InlineData(4, 2, 48)]   // not a multiple of 32
    [InlineData(4, 2, 20)]   // not a multiple of 8
    public void AttentionHasTheBitsOfPlainRowsAndAgreesWithTheReference(int heads, int kvHeads, int headDim)
    {
        const int Positions = 2200, Tokens = 9;
        var qDim = heads * headDim;
        var kvDim = kvHeads * headDim;
        var rng = new Random(heads * 31 + headDim);
        var q = RandomFloats(rng, Tokens * qDim);
        // The FP32 rows are representable in FP16, thus both cache types must give the same bits.
        var k = RandomFloats(rng, Positions * kvDim).Select(v => (float)(Half)v).ToArray();
        var v = RandomFloats(rng, Positions * kvDim).Select(v => (float)(Half)v).ToArray();
        var layout = new KvLayout(kvHeads, headDim, KvLayout.EngineChunkShift);
        float[] kc = layout.FromPlainRows(k, float.NaN), vc = layout.FromPlainRows(v, float.NaN);
        ushort[] kh = layout.FromPlainRows(ToHalf(k), (ushort)0x7E00), vh = layout.FromPlainRows(ToHalf(v), (ushort)0x7E00);
        var plain = new float[Tokens * qDim];
        var actual = new float[Tokens * qDim];
        var scale = 1f / MathF.Sqrt(headDim);
        fixed (float* qp = q, kp = k, vp = v, kcp = kc, vcp = vc, pp = plain, ap = actual)
        fixed (ushort* khp = kh, vhp = vh)
        {
            foreach (var len in new[] { Tokens, 63, 64, 65, 130, Positions })
            foreach (var window in new[] { 0, 7, 70 })
            {
                CpuTensorOps.GqaAttentionBatch(qp, kp, vp, pp, heads, kvHeads, headDim, len - Tokens, Tokens, len, window, scale, 1);
                AssertReference(q, k, v, plain, heads, kvHeads, headDim, len - Tokens, Tokens, window, scale);
                foreach (var threads in new[] { 1, 4 })
                {
                    var label = $"len={len} window={window} threads={threads}";
                    Array.Fill(actual, float.NaN);
                    CpuTensorOps.GqaAttentionBatch(qp, (byte*)kcp, (byte*)vcp, KvCacheType.F32, ap, heads, kvHeads, headDim, len - Tokens, Tokens, len, window, scale, threads, layout);
                    Assert.True(plain.AsSpan().SequenceEqual(actual), "F32 batch " + label);
                    Array.Fill(actual, float.NaN);
                    CpuTensorOps.GqaAttentionBatch(qp, (byte*)khp, (byte*)vhp, KvCacheType.F16, ap, heads, kvHeads, headDim, len - Tokens, Tokens, len, window, scale, threads, layout);
                    Assert.True(plain.AsSpan().SequenceEqual(actual), "F16 batch " + label);
                    Array.Fill(actual, float.NaN);
                    for (var t = 0; t < Tokens; t++)
                        CpuTensorOps.GqaAttentionBatch(qp + t * qDim, (byte*)kcp, (byte*)vcp, KvCacheType.F32, ap + t * qDim, heads, kvHeads, headDim, len - Tokens + t, 1, len, window, scale, threads, layout);
                    Assert.True(plain.AsSpan().SequenceEqual(actual), "single tokens " + label);

                    // The same tokens as lockstep sequences. No new rows and no rotation, thus only the attention remains.
                    var caches = stackalloc byte*[Tokens]; var values = stackalloc byte*[Tokens]; var types = stackalloc KvCacheType[Tokens]; var positions = stackalloc int[Tokens];
                    for (var t = 0; t < Tokens; t++)
                    {
                        types[t] = t % 2 == 0 ? KvCacheType.F32 : KvCacheType.F16;
                        caches[t] = t % 2 == 0 ? (byte*)kcp : (byte*)khp;
                        values[t] = t % 2 == 0 ? (byte*)vcp : (byte*)vhp;
                        positions[t] = len - Tokens + t;
                    }
                    Array.Fill(actual, float.NaN);
                    CpuTensorOps.LockstepAttention(new LockstepAttentionArgs
                    {
                        Q = qp, Out = ap, KCaches = caches, VCaches = values, KvTypes = types, Positions = positions, Layout = layout,
                        Heads = heads, KvHeads = kvHeads, HeadDim = headDim, Window = window, Scale = scale
                    }, Tokens, threads);
                    Assert.True(plain.AsSpan().SequenceEqual(actual), "lockstep " + label);
                }
            }
        }
    }

    private static void AssertReference(float[] q, float[] k, float[] v, float[] actual, int heads, int kvHeads, int headDim, int startPos, int tokens, int window, float scale)
    {
        int qDim = heads * headDim, kvDim = kvHeads * headDim;
        for (var t = 0; t < tokens; t += 4)
            for (var h = 0; h < heads; h++)
            {
                var pos = startPos + t;
                var first = window > 0 ? Math.Max(0, pos - window + 1) : 0;
                var kvOffset = h / (heads / kvHeads) * headDim;
                var scores = new double[pos + 1 - first];
                for (var p = first; p <= pos; p++)
                    for (var d = 0; d < headDim; d++) scores[p - first] += (double)q[t * qDim + h * headDim + d] * k[p * kvDim + kvOffset + d] * scale;
                var max = scores.Max();
                var sum = scores.Sum(x => Math.Exp(x - max));
                for (var d = 0; d < headDim; d++)
                {
                    var expected = 0d;
                    for (var p = first; p <= pos; p++) expected += Math.Exp(scores[p - first] - max) / sum * v[p * kvDim + kvOffset + d];
                    Assert.True(Math.Abs(expected - actual[t * qDim + h * headDim + d]) < 5e-6, $"token {t} head {h} element {d}: {expected} and {actual[t * qDim + h * headDim + d]}");
                }
            }
    }

    [Theory]
    [InlineData("qwen3", KvCacheType.F32)]
    [InlineData("qwen3", KvCacheType.F16)]
    [InlineData("qwen35", KvCacheType.F32)]
    public void AForkOfAPrefixContinuesAsTheOriginal(string arch, KvCacheType type)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"kv-fork-{arch}-{type}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, GgmlType.F32);
            using var weights = LlmWeights.Load(path);
            using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 120, KvCacheType = type });
            using var seq = engine.CreateSequence();
            var expected = new float[weights.Params.VocabSize];
            var actual = new float[expected.Length];
            var rng = new Random(5);
            engine.ForwardTokens(seq, Enumerable.Range(0, 90).Select(_ => rng.Next(3, expected.Length)).ToArray(), expected);
            Assert.Throws<ArgumentOutOfRangeException>(() => engine.ForkSequence(seq, 91));
            if (weights.Params.HasAnyRecurrentLayer)
            {
                Assert.Throws<InvalidOperationException>(() => engine.ForkSequence(seq, 89));
                return;
            }
            foreach (var prefix in new[] { 90, 70, 64, 63, 1 })
            {
                using var fork = engine.ForkSequence(seq, prefix);
                Assert.Equal(prefix, fork.TokenCount);
                engine.RewindSequence(seq, prefix);
                foreach (var token in new[] { 7, 9 })
                {
                    engine.ForwardTokens(seq, [token], expected);
                    engine.ForwardTokens(fork, [token], actual);
                    Assert.True(expected.AsSpan().SequenceEqual(actual), $"prefix {prefix}");
                }
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(KvCacheType.F32)]
    [InlineData(KvCacheType.F16)]
    public void SnapshotHasPlainRows(KvCacheType type)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"kv-layout-{type}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, "qwen3", GgmlType.F32);
            using var weights = LlmWeights.Load(path);
            using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 100, KvCacheType = type });
            using var seq = engine.CreateSequence();
            var logits = new float[weights.Params.VocabSize];
            var rng = new Random(5);
            engine.ForwardTokens(seq, Enumerable.Range(0, 90).Select(_ => rng.Next(3, logits.Length)).ToArray(), logits);
            const int Prefix = 77;
            var snapshot = engine.SerializeCheckpoint(seq, Prefix);
            var at = 12;
            foreach (var kv in seq.KvLayers.Where(l => l != null))
            {
                at += 4;
                foreach (var rows in type == KvCacheType.F16 ? new[] { kv.K16, kv.V16 } : new[] { ToHalf(kv.K), ToHalf(kv.V) })
                {
                    var expected = kv.Layout.PlainRows(rows, Prefix);
                    Assert.Equal(expected, MemoryMarshal.Cast<byte, ushort>(snapshot.AsSpan(at, expected.Length * 2)).ToArray());
                    at += expected.Length * 2;
                }
            }
            Assert.Equal(snapshot.Length, at);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
