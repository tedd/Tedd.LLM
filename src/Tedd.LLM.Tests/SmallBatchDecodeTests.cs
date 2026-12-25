// Purpose: prove that a CPU batch of 2-7 tokens has the bits of the same number of single-token calls.
// Responsibilities: compare every projection operator, the logits of all positions, the KV rows and the recurrent state byte for byte, for all weight types and architectures.
// Design intent: speculative decoding is only invisible when these results are identical, so no test in this file has a tolerance.
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

/// <summary>Tests that must own the shared worker pool: a projection that finds the pool busy runs on its caller, which can use another activation kernel.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class WorkerPoolOwnerCollection
{
    public const string Name = "WorkerPoolOwner";
}

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed unsafe class SmallBatchDecodeTests
{
    private const int MaxBatch = LlmEngine.MaxAllLogitsTokens;

    public static TheoryData<GgmlType> WeightTypes()
    {
        var data = new TheoryData<GgmlType>();
        foreach (var type in SyntheticWeights.AllTypes) data.Add(type);
        return data;
    }

    private static bool SameBits(ReadOnlySpan<float> a, ReadOnlySpan<float> b) =>
        MemoryMarshal.AsBytes(a).SequenceEqual(MemoryMarshal.AsBytes(b));

    private static float[] RandomActivations(int tokens, int k, int seed)
    {
        var rng = new Random(seed);
        var x = new float[tokens * k];
        for (var i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 4 - 2);
        x.AsSpan(k, k).Clear(); // An all-zero token has a zero activation scale.
        return x;
    }

    /// <summary>A pinned weight matrix.</summary>
    internal sealed class Matrix : IDisposable
    {
        private GCHandle _pin;
        public GgufTensorInfo Info { get; }

        public Matrix(GgmlType type, int rows, int k, int seed, bool interleave = false)
            : this(type, rows, k, SyntheticWeights.RandomRows(type, rows, k, 0.2f, new Random(seed)), interleave) { }

        public Matrix(GgmlType type, int rows, int k, byte[] raw, bool interleave = false)
        {
            _pin = GCHandle.Alloc(raw, GCHandleType.Pinned);
            Info = new GgufTensorInfo("w", [k, rows], type, 0, raw.Length, GgmlTypeInfo.RowBytes(type, k), (byte*)_pin.AddrOfPinnedObject());
            if (!interleave || !InterleavedMatVec.Supports(type, k, rows)) return;
            var panelBytes = InterleavedMatVec.PanelBytes(type, k);
            Info.InterleavedRowBytes = panelBytes / InterleavedMatVec.Rows;
            Info.Interleaved = (byte*)NativeMemory.AlignedAlloc((nuint)(rows / InterleavedMatVec.Rows * panelBytes), 64);
            for (var p = 0; p < rows / InterleavedMatVec.Rows; p++)
                InterleavedMatVec.Interleave(type, Info.GetRowPointer(p * InterleavedMatVec.Rows), Info.RowBytes, k, Info.Interleaved + p * panelBytes);
        }

        public void Dispose()
        {
            CpuWorkerPool.Shared.WaitForLateWorkers();
            if (Info.Interleaved != null) NativeMemory.AlignedFree(Info.Interleaved);
            Info.Interleaved = null;
            _pin.Free();
        }
    }

    [Theory]
    [MemberData(nameof(WeightTypes))]
    public void MatMulHasTheBitsOfOneMatVecPerToken(GgmlType type)
    {
        const int k = 512;
        var x = RandomActivations(MaxBatch, k, 3);
        foreach (var rows in new[] { 1, 6, 63, 64, 203, 2051 }) // below, at and above the serial limit, with row tails
        {
            using var w = new Matrix(type, rows, k, 10 + rows);
            var bias = RandomActivations(2, rows, 4)[..rows];
            var expected = new float[MaxBatch * rows];
            var actual = new float[MaxBatch * rows];
            fixed (float* px = x, pe = expected, pa = actual, pb = bias)
            {
                foreach (var threads in new[] { 1, 4 })
                foreach (var withBias in new[] { false, true })
                {
                    var b = withBias ? pb : null;
                    for (var t = 0; t < MaxBatch; t++) CpuTensorOps.MatVec(w.Info, px + t * k, pe + t * rows, threads, b);
                    for (var n = 2; n <= MaxBatch; n++)
                    {
                        Array.Fill(actual, float.NaN);
                        CpuTensorOps.MatMul(w.Info, px, pa, n, threads, b);
                        Assert.True(SameBits(expected.AsSpan(0, n * rows), actual.AsSpan(0, n * rows)), $"{type} rows={rows} n={n} threads={threads} bias={withBias}");
                        Assert.True(actual.AsSpan(n * rows).ToArray().All(float.IsNaN));
                    }
                }
            }
        }
    }

    [Theory]
    [MemberData(nameof(WeightTypes))]
    public void FusedProjectionsHaveTheBitsOfOneCallPerToken(GgmlType type)
    {
        const int k = 256, mQ = 203, mK = 70, mV = 38, m4 = 5; // Boundaries between the matrices are not at the start of a row group.
        // The second type makes one of the fused matrices use another activation format.
        foreach (var other in new[] { type, type == GgmlType.Q8_0 ? GgmlType.Q4_K : GgmlType.Q8_0 })
        {
            using var q = new Matrix(type, mQ, k, 1);
            using var kw = new Matrix(other, mK, k, 2);
            using var v = new Matrix(type, mV, k, 3);
            using var small = new Matrix(other, m4, k, 4);
            var x = RandomActivations(MaxBatch, k, 5);
            var bias = RandomActivations(2, mQ, 6)[..mQ];
            int[] rows = [mQ, mK, mV, m4];
            var expected = rows.Select(r => new float[MaxBatch * r]).ToArray();
            var actual = rows.Select(r => new float[MaxBatch * r]).ToArray();
            void Check(int n, int matrices, string what)
            {
                for (var i = 0; i < matrices; i++)
                {
                    Assert.True(SameBits(expected[i].AsSpan(0, n * rows[i]), actual[i].AsSpan(0, n * rows[i])), $"{type}/{other} {what} matrix {i} n={n}");
                    Array.Fill(actual[i], float.NaN);
                }
            }

            fixed (float* px = x, pb = bias)
            fixed (float* e0 = expected[0], e1 = expected[1], e2 = expected[2], e3 = expected[3], a0 = actual[0], a1 = actual[1], a2 = actual[2], a3 = actual[3])
            {
                foreach (var threads in new[] { 1, 4 })
                {
                    foreach (var withV in new[] { true, false })
                    {
                        for (var t = 0; t < MaxBatch; t++)
                            CpuTensorOps.MatMulQkv(q.Info, kw.Info, withV ? v.Info : null, px + t * k, e0 + t * mQ, e1 + t * mK, e2 + t * mV, 1, threads, pb, pb, null);
                        for (var n = 2; n <= MaxBatch; n++)
                        {
                            CpuTensorOps.MatMulQkv(q.Info, kw.Info, withV ? v.Info : null, px, a0, a1, a2, n, threads, pb, pb, null);
                            Check(n, withV ? 3 : 2, $"QKV threads={threads}");
                        }
                    }

                    for (var t = 0; t < MaxBatch; t++)
                        CpuTensorOps.MatMul4(q.Info, kw.Info, v.Info, small.Info, px + t * k, e0 + t * mQ, e1 + t * mK, e2 + t * mV, e3 + t * m4, 1, threads);
                    for (var n = 2; n <= MaxBatch; n++)
                    {
                        CpuTensorOps.MatMul4(q.Info, kw.Info, v.Info, small.Info, px, a0, a1, a2, a3, n, threads);
                        Check(n, 4, $"4 projections threads={threads}");
                    }
                }
            }
        }
    }

    [Theory]
    [MemberData(nameof(WeightTypes))]
    public void GateUpHasTheBitsOfOneCallPerToken(GgmlType type)
    {
        const int k = 256, m = 203;
        foreach (var upType in new[] { type, type == GgmlType.Q6_K ? GgmlType.F16 : GgmlType.Q6_K })
        {
            using var gate = new Matrix(type, m, k, 1);
            using var up = new Matrix(upType, m, k, 2);
            var x = RandomActivations(MaxBatch, k, 3);
            var expected = new float[MaxBatch * m];
            var actual = new float[MaxBatch * m];
            fixed (float* px = x, pe = expected, pa = actual)
            {
                foreach (var threads in new[] { 1, 4 })
                foreach (var gelu in new[] { false, true })
                {
                    for (var t = 0; t < MaxBatch; t++) CpuTensorOps.MatMulFusedGateUpAct(gate.Info, up.Info, px + t * k, pe + t * m, 1, gelu, threads);
                    for (var n = 2; n <= MaxBatch; n++)
                    {
                        Array.Fill(actual, float.NaN);
                        CpuTensorOps.MatMulFusedGateUpAct(gate.Info, up.Info, px, pa, n, gelu, threads);
                        Assert.True(SameBits(expected.AsSpan(0, n * m), actual.AsSpan(0, n * m)), $"{type}/{upType} n={n} threads={threads} gelu={gelu}");
                    }
                }
            }
        }
    }

    public static TheoryData<GgmlType> InterleavedTypes() =>
        [GgmlType.Q4_0, GgmlType.Q4_1, GgmlType.Q5_0, GgmlType.Q5_1, GgmlType.Q8_0, GgmlType.Q2_K, GgmlType.Q3_K, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K,
            GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.IQ3_S, GgmlType.IQ3_XXS, GgmlType.IQ2_S, GgmlType.IQ2_XS, GgmlType.IQ2_XXS];

    [Theory]
    [MemberData(nameof(InterleavedTypes))]
    public void InterleavedPanelsHaveTheBitsOfOneCallPerToken(GgmlType type)
    {
        const int k = 512, mQ = 200, mK = 72, mV = 38, m4 = 40; // V has no panels, because its row count is not a multiple of 8.
        using var q = new Matrix(type, mQ, k, 1, interleave: true);
        using var kw = new Matrix(type, mK, k, 2, interleave: true);
        using var v = new Matrix(type, mV, k, 3, interleave: true);
        using var last = new Matrix(type, m4, k, 4, interleave: true);
        if (!InterleavedMatVec.Supports(type, k, mQ)) return;
        Assert.True(q.Info.Interleaved != null && v.Info.Interleaved == null);
        var x = RandomActivations(MaxBatch, k, 5);
        var bias = RandomActivations(2, mQ, 6)[..mQ];
        int[] rows = [mQ, mK, mV, m4];
        var expected = rows.Select(r => new float[MaxBatch * r]).ToArray();
        var actual = rows.Select(r => new float[MaxBatch * r]).ToArray();
        void Check(int n, int matrices, string what)
        {
            for (var i = 0; i < matrices; i++)
            {
                Assert.True(SameBits(expected[i].AsSpan(0, n * rows[i]), actual[i].AsSpan(0, n * rows[i])), $"{type} {what} matrix {i} n={n}");
                Array.Fill(actual[i], float.NaN);
            }
        }

        fixed (float* px = x, pb = bias)
        fixed (float* e0 = expected[0], e1 = expected[1], e2 = expected[2], e3 = expected[3], a0 = actual[0], a1 = actual[1], a2 = actual[2], a3 = actual[3])
        {
            foreach (var threads in new[] { 1, 4 })
            {
                for (var t = 0; t < MaxBatch; t++) CpuTensorOps.MatVec(q.Info, px + t * k, e0 + t * mQ, threads, pb);
                for (var n = 2; n <= MaxBatch; n++) { CpuTensorOps.MatMul(q.Info, px, a0, n, threads, pb); Check(n, 1, $"MatMul threads={threads}"); }

                for (var t = 0; t < MaxBatch; t++) CpuTensorOps.MatMulQkv(q.Info, kw.Info, v.Info, px + t * k, e0 + t * mQ, e1 + t * mK, e2 + t * mV, 1, threads, pb, null, null);
                for (var n = 2; n <= MaxBatch; n++) { CpuTensorOps.MatMulQkv(q.Info, kw.Info, v.Info, px, a0, a1, a2, n, threads, pb, null, null); Check(n, 3, $"QKV threads={threads}"); }

                for (var t = 0; t < MaxBatch; t++) CpuTensorOps.MatMul4(q.Info, kw.Info, v.Info, last.Info, px + t * k, e0 + t * mQ, e1 + t * mK, e2 + t * mV, e3 + t * m4, 1, threads);
                for (var n = 2; n <= MaxBatch; n++) { CpuTensorOps.MatMul4(q.Info, kw.Info, v.Info, last.Info, px, a0, a1, a2, a3, n, threads); Check(n, 4, $"4 projections threads={threads}"); }

                // The packed GEMM of larger batches reads the panels in groups of 16 rows. 200 rows leave a group of 8, which uses the GGUF rows.
                using (var rowsOnly = new Matrix(type, mQ, k, 1))
                {
                    const int Large = 11;
                    var xl = RandomActivations(Large, k, 7);
                    var fromRows = new float[Large * mQ];
                    var fromPanels = new float[Large * mQ];
                    fixed (float* pl = xl, pr = fromRows, pp = fromPanels)
                    {
                        CpuTensorOps.MatMul(rowsOnly.Info, pl, pr, Large, threads, pb);
                        CpuTensorOps.MatMul(q.Info, pl, pp, Large, threads, pb);
                    }
                    Assert.True(SameBits(fromRows, fromPanels), $"{type} batch of {Large} threads={threads}");
                }

                foreach (var gelu in new[] { false, true })
                {
                    for (var t = 0; t < MaxBatch; t++) CpuTensorOps.MatMulFusedGateUpAct(q.Info, q.Info, px + t * k, e0 + t * mQ, 1, gelu, threads);
                    for (var n = 2; n <= MaxBatch; n++) { CpuTensorOps.MatMulFusedGateUpAct(q.Info, q.Info, px, a0, n, gelu, threads); Check(n, 1, $"gate/up threads={threads} gelu={gelu}"); }
                }
            }
        }
    }

    [Theory]
    [MemberData(nameof(WeightTypes))]
    public void SelectedRowsHaveTheBitsOfMatVec(GgmlType type)
    {
        const int k = 512;
        var x = RandomActivations(2, k, 3);
        var rng = new Random(4);
        foreach (var interleave in new[] { false, true })
        foreach (var rows in new[] { 1, 6, 64, 203, 2056 })
        {
            using var w = new Matrix(type, rows, k, 10 + rows, interleave);
            var all = new float[rows];
            var actual = new float[rows + 1];
            fixed (float* px = x, pe = all, pa = actual)
            {
                foreach (var threads in new[] { 1, 4 })
                foreach (var softcap in new[] { 0f, 30f })
                {
                    CpuTensorOps.MatVec(w.Info, px, pe, threads);
                    if (softcap > 0f) CpuTensorOps.SoftcapInPlace(pe, rows, softcap, threads);
                    foreach (var count in new[] { 0, 1, 3, 100, 2 * rows })
                    {
                        // Random order, with duplicates and with rows outside the matrix.
                        var selected = Enumerable.Range(0, count).Select(_ => rng.Next(-1, rows + 1)).ToArray();
                        var expected = Enumerable.Range(0, rows).Select(r => selected.Contains(r) ? all[r] : float.NegativeInfinity).ToArray();
                        Array.Fill(actual, float.NaN);
                        CpuTensorOps.MatVecSelected(w.Info, px, pa, selected, threads, softcap);
                        Assert.True(SameBits(expected, actual.AsSpan(0, rows)), $"{type} rows={rows} count={count} threads={threads} interleave={interleave} softcap={softcap}");
                        Assert.True(float.IsNaN(actual[rows]));
                    }
                }
            }
        }
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void SelectedLogitsHaveTheBitsOfAllLogits(string arch, GgmlType type, KvCacheType kv)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"selected-{arch}-{type}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type);
            using var weights = LlmWeights.Load(path);
            using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 4, BatchThreads = 3, KvCacheType = kv });
            var vocab = weights.Params.VocabSize;
            var rng = new Random(7);
            var all = new float[vocab];
            var actual = new float[vocab];
            using var a = engine.CreateSequence();
            using var b = engine.CreateSequence();
            foreach (var n in new[] { 3, 1, 1, 12, 1, 5 })
            {
                var tokens = Enumerable.Range(0, n).Select(_ => rng.Next(3, vocab)).ToArray();
                int[] selected = [vocab - 1, 0, rng.Next(vocab), rng.Next(vocab)];
                engine.ForwardTokens(a, tokens, all);
                engine.ForwardTokensSelectedLogits(b, tokens, actual, selected);
                var expected = Enumerable.Range(0, vocab).Select(t => selected.Contains(t) ? all[t] : float.NegativeInfinity).ToArray();
                Assert.True(SameBits(expected, actual), $"{arch} {type}: {n} tokens");
                AssertSameState(a, b, $"{arch} {type} after {n} tokens");
            }
            engine.ForwardTokens(a, [4], all);
            engine.ForwardTokensSelectedLogits(b, [4], actual, []);
            Assert.True(SameBits(all, actual), $"{arch} {type}: an empty selection");
        }
        finally
        {
            File.Delete(path);
        }
    }

    public static TheoryData<string, GgmlType, KvCacheType> Models()
    {
        var data = new TheoryData<string, GgmlType, KvCacheType>();
        foreach (var arch in new[] { "llama", "qwen2", "qwen3", "qwen35", "qwen35-equal", "lfm2", "gemma4" })
        {
            foreach (var type in new[] { GgmlType.F32, GgmlType.Q4_K, GgmlType.Q8_0 }) data.Add(arch, type, KvCacheType.F16);
            data.Add(arch, GgmlType.Q4_K, KvCacheType.F32);
        }
        foreach (var type in SyntheticWeights.AllTypes)
            if (type is not (GgmlType.F32 or GgmlType.Q4_K or GgmlType.Q8_0)) data.Add("qwen3", type, KvCacheType.F16);
        return data;
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void AllLogitsAndSequenceStateHaveTheBitsOfSingleTokenDecode(string arch, GgmlType type, KvCacheType kv)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"small-batch-{arch}-{type}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type);
            using var weights = LlmWeights.Load(path);
            using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 4, BatchThreads = 3, KvCacheType = kv });
            var vocab = weights.Params.VocabSize;
            var recurrent = weights.Params.HasAnyRecurrentLayer;
            var rng = new Random(7);
            int[] Tokens(int n) { var t = new int[n]; for (var i = 0; i < n; i++) t[i] = rng.Next(3, vocab); return t; }
            var single = new float[vocab];
            var all = new float[MaxBatch * vocab];

            using var expected = engine.CreateSequence();
            using var actual = engine.CreateSequence();
            // Start with an empty sequence, then continue behind the previous batches.
            foreach (var n in new[] { 3, 1, 2, 7, 4, 6, 5 })
            {
                var tokens = Tokens(n);
                engine.ForwardTokensAllLogits(actual, tokens, all);
                for (var t = 0; t < n; t++)
                {
                    engine.ForwardTokens(expected, tokens.AsSpan(t, 1), single);
                    Assert.True(single.All(float.IsFinite) && single.Distinct().Count() > 1);
                    Assert.True(SameBits(single, all.AsSpan(t * vocab, vocab)), $"{arch} {type}: logits of position {t} of {n}");
                }
                AssertSameState(expected, actual, $"{arch} {type} after a batch of {n}");
                if (recurrent) continue;

                // A rejected tail must not have an effect on the next tokens.
                foreach (var seq in new[] { expected, actual }) engine.RewindSequence(seq, seq.TokenCount - n / 2);
                int[] next = Tokens(1);
                engine.ForwardTokens(expected, next, single);
                engine.ForwardTokens(actual, next, all.AsSpan(0, vocab));
                Assert.True(SameBits(single, all.AsSpan(0, vocab)), $"{arch} {type}: decode after a rewind in a batch of {n}");
                AssertSameState(expected, actual, $"{arch} {type} after a rewind in a batch of {n}");
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void TokensWithoutLogitsChangeNeitherTheLogitsNorTheState(string arch, GgmlType type, KvCacheType kv)
    {
        // The layers behind the last KV cache or recurrent state calculate only the tokens whose logits the caller requests.
        var path = Path.Combine(AppContext.BaseDirectory, $"no-logits-{arch}-{type}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type);
            using var weights = LlmWeights.Load(path);
            Assert.Equal(arch == "gemma4" ? 1 : weights.Params.BlockCount - 1, weights.Params.LastStateLayer);
            using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 4, BatchThreads = 4, KvCacheType = kv });
            var vocab = weights.Params.VocabSize;
            var rng = new Random(11);
            var last = new float[vocab];
            var all = new float[MaxBatch * vocab];
            using var expected = engine.CreateSequence();
            using var withLast = engine.CreateSequence();
            using var without = engine.CreateSequence();
            foreach (var n in new[] { 3, 1, 2, 7, 4, 6, 5 })
            {
                var tokens = Enumerable.Range(0, n).Select(_ => rng.Next(3, vocab)).ToArray();
                engine.ForwardTokensAllLogits(expected, tokens, all);
                engine.ForwardTokens(withLast, tokens, last);
                engine.ForwardTokens(without, tokens, [], computeLogits: false);
                Assert.True(SameBits(all.AsSpan((n - 1) * vocab, vocab), last), $"{arch} {type}: last logits of {n} tokens");
                AssertSameState(expected, withLast, $"{arch} {type} after {n} tokens with the last logits");
                AssertSameState(expected, without, $"{arch} {type} after {n} tokens without logits");
            }
            // The packed GEMM of longer batches has other bits, but the logits must not have an effect on the state.
            var prompt = Enumerable.Range(0, 20).Select(_ => rng.Next(3, vocab)).ToArray();
            engine.ForwardTokens(withLast, prompt, last);
            engine.ForwardTokens(without, prompt, [], computeLogits: false);
            AssertSameState(withLast, without, $"{arch} {type} after a prompt");
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void LockstepDecodeHasTheBitsOfSingleTokenDecode(string arch, GgmlType type, KvCacheType kv)
    {
        const int Sequences = 7;
        var path = Path.Combine(AppContext.BaseDirectory, $"lockstep-{arch}-{type}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type);
            using var weights = LlmWeights.Load(path);
            using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 4, BatchThreads = 3, KvCacheType = kv });
            var vocab = weights.Params.VocabSize;
            var rng = new Random(7);
            var single = new float[vocab];
            var logits = Enumerable.Range(0, Sequences).Select(_ => new float[vocab]).ToArray();
            var expected = Enumerable.Range(0, Sequences).Select(_ => engine.CreateSequence()).ToArray();
            var actual = Enumerable.Range(0, Sequences).Select(_ => engine.CreateSequence()).ToArray();

            // Each sequence has its own length, one of them is empty.
            for (var s = 1; s < Sequences; s++)
            {
                var prompt = Enumerable.Range(0, 2 * s).Select(_ => rng.Next(3, vocab)).ToArray();
                engine.ForwardTokens(expected[s], prompt, single);
                engine.ForwardTokens(actual[s], prompt, single);
            }
            foreach (var count in new[] { 2, 7, 1, 5, 7 })
            {
                var tokens = Enumerable.Range(0, count).Select(_ => rng.Next(3, vocab)).ToArray();
                engine.ForwardBatchSingleToken(actual[..count], tokens, logits);
                for (var s = 0; s < count; s++)
                {
                    engine.ForwardTokens(expected[s], tokens.AsSpan(s, 1), single);
                    Assert.True(single.All(float.IsFinite) && single.Distinct().Count() > 1);
                    Assert.True(SameBits(single, logits[s]), $"{arch} {type}: logits of sequence {s} of {count}");
                    AssertSameState(expected[s], actual[s], $"{arch} {type}: sequence {s} of {count}");
                }
            }
            foreach (var s in expected.Concat(actual)) s.Dispose();
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData("llama", KvCacheType.F32, 1e-4f)]
    [InlineData("llama", KvCacheType.F16, 4e-3f)]
    [InlineData("qwen3", KvCacheType.F32, 1e-4f)]
    [InlineData("qwen3", KvCacheType.F16, 4e-3f)]
    [InlineData("qwen35", KvCacheType.F32, 1e-4f)]
    [InlineData("qwen35", KvCacheType.F16, 4e-3f)]
    [InlineData("qwen35-equal", KvCacheType.F32, 1e-4f)]
    [InlineData("qwen35-equal", KvCacheType.F16, 4e-3f)]
    [InlineData("lfm2", KvCacheType.F32, 1e-4f)]
    [InlineData("lfm2", KvCacheType.F16, 4e-3f)]
    [InlineData("gemma4", KvCacheType.F32, 1e-4f)]
    [InlineData("gemma4", KvCacheType.F16, 4e-3f)]
    public void LargeLockstepBatchAgreesWithSingleTokenDecode(string arch, KvCacheType kv, float tolerance)
    {
        // More sequences than one attention or DeltaNet dispatch can take. FP32 weights have no activation rounding, which would hide small errors.
        // The kernels of a large batch add in another order, so an F16 cache can round a value to the other neighbor. In 100 runs per model, the largest F16 error was 1.7e-3 (gemma4).
        const int Sequences = 40;
        var path = Path.Combine(AppContext.BaseDirectory, $"lockstep-large-{arch}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, GgmlType.F32);
            using var weights = LlmWeights.Load(path);
            using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 64, DecodeThreads = 4, BatchThreads = 3, KvCacheType = kv });
            var vocab = weights.Params.VocabSize;
            var rng = new Random(9);
            var single = new float[vocab];
            var logits = Enumerable.Range(0, Sequences).Select(_ => new float[vocab]).ToArray();
            var expected = Enumerable.Range(0, Sequences).Select(_ => engine.CreateSequence()).ToArray();
            var actual = Enumerable.Range(0, Sequences).Select(_ => engine.CreateSequence()).ToArray();
            for (var step = 0; step < 4; step++)
            {
                var tokens = Enumerable.Range(0, Sequences).Select(_ => rng.Next(3, vocab)).ToArray();
                engine.ForwardBatchSingleToken(actual, tokens, logits);
                for (var s = 0; s < Sequences; s++)
                {
                    engine.ForwardTokens(expected[s], tokens.AsSpan(s, 1), single);
                    var error = single.Zip(logits[s], (a, b) => MathF.Abs(a - b)).Max();
                    Assert.True(error <= tolerance * single.Max(MathF.Abs), $"{arch} {kv}: sequence {s}, step {step}, error {error}");
                }
            }
            foreach (var s in expected.Concat(actual)) s.Dispose();
        }
        finally
        {
            File.Delete(path);
        }
    }

    internal static void AssertSameRows(LlmLayerKvCache expected, LlmLayerKvCache actual, int tokens, string label)
    {
        var layout = expected.Layout;
        if (expected.Type == KvCacheType.F16)
        {
            Assert.True(layout.PlainRows(expected.K16, tokens).AsSpan().SequenceEqual(layout.PlainRows(actual.K16, tokens)), $"{label}: K rows");
            Assert.True(layout.PlainRows(expected.V16, tokens).AsSpan().SequenceEqual(layout.PlainRows(actual.V16, tokens)), $"{label}: V rows");
            return;
        }
        Assert.True(SameBits(layout.PlainRows(expected.K, tokens), layout.PlainRows(actual.K, tokens)), $"{label}: K rows");
        Assert.True(SameBits(layout.PlainRows(expected.V, tokens), layout.PlainRows(actual.V, tokens)), $"{label}: V rows");
    }

    internal static void AssertSameState(LlmSequenceState expected, LlmSequenceState actual, string label)
    {
        Assert.Equal(expected.TokenCount, actual.TokenCount);
        for (var il = 0; il < expected.KvLayers.Length; il++)
        {
            if (expected.KvLayers[il] != null) AssertSameRows(expected.KvLayers[il], actual.KvLayers[il], expected.TokenCount, $"{label}, layer {il}");
            if (expected.ConvStates[il] != null) Assert.True(SameBits(expected.ConvStates[il], actual.ConvStates[il]), $"{label}: convolution state of layer {il}");
            if (expected.SsmStates[il] != null) Assert.True(SameBits(expected.SsmStates[il], actual.SsmStates[il]), $"{label}: recurrent state of layer {il}");
        }
    }

    [Fact]
    public void AllLogitsRejectsUnsuitableCalls()
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"small-batch-limits-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, "llama");
            using var weights = LlmWeights.Load(path);
            using var engine = new LlmEngine(weights, maxContextTokens: 4, decodeThreads: 1, batchThreads: 1);
            using var seq = engine.CreateSequence();
            var logits = new float[(MaxBatch + 1) * weights.Params.VocabSize];
            Assert.Throws<ArgumentOutOfRangeException>(() => engine.ForwardTokensAllLogits(seq, [], logits));
            Assert.Throws<ArgumentOutOfRangeException>(() => engine.ForwardTokensAllLogits(seq, new int[MaxBatch + 1], logits));
            Assert.Throws<ArgumentException>(() => engine.ForwardTokensAllLogits(seq, [3, 4], logits.AsSpan(1, 2 * weights.Params.VocabSize - 1)));
            Assert.Throws<InvalidOperationException>(() => engine.ForwardTokensAllLogits(seq, [3, 4, 5, 6, 7], logits));
            Assert.Equal(0, seq.TokenCount);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
