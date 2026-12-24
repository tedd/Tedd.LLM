// Purpose: prove that the two-stage output layer returns the best tokens of the complete output matrix, with the same bits.
// Responsibilities: all weight types with a panel layout, 1 to 7 hidden states, lists of necessary tokens, the distribution of the errors, states that do not fit the
// statistics, a busy pool, the build and the release of the sketch, and all entry points of the engine that accept a selection.
// Design intent: the reference is always a pass over the complete matrix. Random matrices are harder than trained ones: many rows are near the best row.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Grammar;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;
using Matrix = Tedd.LLM.Tests.SmallBatchDecodeTests.Matrix;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed unsafe class OutputSketchTests
{
    private const int Rows = 9192; // The last block, the last unit of the estimates and the last unit of the scan are not complete.

    public static TheoryData<GgmlType, int> Matrices()
    {
        var data = new TheoryData<GgmlType, int>();
        foreach (var type in SyntheticWeights.AllTypes)
            foreach (var k in new[] { 160, 512, 1024 })
                if (InterleavedMatVec.Supports(type, k, Rows)) data.Add(type, k);
        return data;
    }

    // Hidden states as in a trained model: a common mean, a different energy in each column, and a component in the direction of some rows.
    private static float[] States(GgufTensorInfo weight, int count, int seed)
    {
        var k = (int)weight.Ne0;
        var common = new Random(1);
        var mean = Enumerable.Range(0, k).Select(_ => (float)(common.NextDouble() - 0.5)).ToArray();
        var size = Enumerable.Range(0, k).Select(_ => (float)Math.Exp(3 * common.NextDouble() - 2)).ToArray();
        var rng = new Random(seed);
        var states = new float[count * k];
        var row = new float[k];
        for (var s = 0; s < count; s++)
        {
            for (var j = 0; j < k; j++) states[s * k + j] = mean[j] + size[j] * (float)(rng.NextDouble() - 0.5);
            for (var n = 0; n < 3; n++)
            {
                fixed (float* p = row) GgmlQuant.DequantizeRow(weight.Type, weight.GetRowPointer(rng.Next(Rows)), p, k);
                for (var j = 0; j < k; j++) states[s * k + j] += (n + 1) * row[j];
            }
        }
        return states;
    }

    private static float[] AllLogits(GgufTensorInfo weight, float[] states, float softcap = 0f)
    {
        var logits = new float[states.Length / (int)weight.Ne0 * Rows];
        fixed (float* x = states, l = logits)
            for (var p = 0; p < logits.Length / Rows; p++)
            {
                CpuTensorOps.MatVec(weight, x + p * weight.Ne0, l + p * Rows, threads: 4);
                if (softcap > 0f) CpuTensorOps.SoftcapInPlace(l + p * Rows, Rows, softcap, threads: 1);
            }
        return logits;
    }

    private static uint Run(OutputSketch sketch, float[] states, int positions, float[] logits, LogitSelection[] selections, int threads, float softcap = 0f)
    {
        fixed (float* x = states, l = logits) return sketch.Run(x, positions, l, selections, threads, softcap);
    }

    /// <summary>The best tokens and the tokens in the list are present, and each logit is exact or negative infinity.</summary>
    internal static void AssertSelected(ReadOnlySpan<float> all, ReadOnlySpan<float> actual, LogitSelection selection, string message)
    {
        int wrong = 0, missing = 0;
        for (var r = 0; r < all.Length; r++)
            if (!float.IsNegativeInfinity(actual[r]) && BitConverter.SingleToInt32Bits(all[r]) != BitConverter.SingleToInt32Bits(actual[r])) wrong++;
        var always = new HashSet<int>();
        foreach (var token in selection.Tokens.Span)
            if ((uint)token < (uint)all.Length && always.Add(token) && float.IsNegativeInfinity(actual[token])) missing++;
        var logits = all.ToArray();
        foreach (var r in Enumerable.Range(0, all.Length).Where(r => !always.Contains(r)).OrderByDescending(r => logits[r]).Take(selection.TopCount))
            if (float.IsNegativeInfinity(actual[r])) missing++;
        Assert.True(wrong == 0 && missing == 0, $"{message}: {wrong} wrong and {missing} missing logits");
    }

    [Theory]
    [MemberData(nameof(Matrices))]
    public void SelectedLogitsHaveTheBitsOfAllLogits(GgmlType type, int k)
    {
        using var w = new Matrix(type, Rows, k, seed: 5, interleave: true);
        Assert.True(OutputSketch.Supports(w.Info));
        using var sketch = OutputSketch.TryBuild(w.Info, States(w.Info, OutputSketch.StateCount, seed: 2));
        Assert.NotNull(sketch);
        var rng = new Random(k);
        var actual = new float[OutputSketch.MaxPositions * Rows + 1];
        foreach (var softcap in new[] { 0f, 20f })
        {
            var states = States(w.Info, OutputSketch.MaxPositions, seed: 3 + (int)softcap);
            var all = AllLogits(w.Info, states, softcap);
            for (var positions = 1; positions <= OutputSketch.MaxPositions; positions++)
                foreach (var threads in new[] { 1, 4 })
                {
                    // Lists with duplicates and with tokens outside the matrix. The second state of a batch has only a list.
                    int[] Tokens(int count) => Enumerable.Range(0, count).Select(_ => rng.Next(-2, Rows + 2)).ToArray();
                    var selections = Enumerable.Range(0, positions).Select(p => p == 1 ? LogitSelection.Only(Tokens(9)) :
                        LogitSelection.Top(new[] { 1, 40, OutputSketch.MaxTop, 3 }[(p + positions) % 4], Tokens(new[] { 0, 64, OutputSketch.MaxAlways }[(p + threads) % 3]))).ToArray();
                    Assert.True(OutputSketch.Accepts(selections, positions));
                    Array.Fill(actual, float.NaN);
                    var open = Run(sketch, states, positions, actual, selections, threads, softcap);
                    Assert.Equal(0u, open >> positions);
                    for (var p = 0; p < positions; p++)
                        if ((open >> p & 1) == 0) AssertSelected(all.AsSpan(p * Rows, Rows), actual.AsSpan(p * Rows, Rows), selections[p], $"{type} k={k} softcap={softcap} threads={threads} state {p} of {positions}");
                    Assert.True(float.IsNaN(actual[positions * Rows]));

                    // One selection for all states.
                    open = Run(sketch, states, positions, actual, [selections[0]], threads, softcap);
                    for (var p = 0; p < positions; p++)
                        if ((open >> p & 1) == 0) AssertSelected(all.AsSpan(p * Rows, Rows), actual.AsSpan(p * Rows, Rows), selections[0], $"{type} k={k} softcap={softcap} threads={threads} state {p} of {positions}, common selection");
                }
        }
        Assert.Equal(0, sketch.StatesOpen);
        Assert.InRange(sketch.ExactRows, 1, sketch.StatesRun * Rows / 2);
    }

    private static Matrix Q8Matrix(int k, Action<int, float[]> fill)
    {
        var rowBytes = (int)GgmlTypeInfo.RowBytes(GgmlType.Q8_0, k);
        var raw = new byte[Rows * rowBytes];
        var row = new float[k];
        fixed (byte* p = raw)
        fixed (float* x = row)
            for (var r = 0; r < Rows; r++)
            {
                fill(r, row);
                GgmlQuant.QuantizeRowQ8_0(x, (BlockQ8_0*)(p + r * rowBytes), k);
            }
        return new Matrix(GgmlType.Q8_0, Rows, k, raw, interleave: true);
    }

    private static float Normal(Random rng) => (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));

    // Difference between the exact logits and the estimates, in predicted standard deviations
    private static float[] Errors(OutputSketch sketch, float[] state, ReadOnlySpan<float> logits)
    {
        var estimates = new float[Rows];
        var errors = new float[Rows];
        fixed (float* x = state, e = estimates, s = errors) sketch.Estimate(x, e, s);
        for (var r = 0; r < Rows; r++) errors[r] = (logits[r] - estimates[r]) / errors[r];
        return errors;
    }

    // The best rows have their largest weights in the columns where the state is far from the statistics. 2 bits cut such weights: if the columns are not mixed, the
    // estimates of all these rows are too low by the same amount.
    [Theory]
    [InlineData(160)]
    [InlineData(512)]
    [InlineData(1024)]
    public void LargeWeightsInTheColumnsOfAnUnusualState(int k)
    {
        const int period = 97;
        int[] hot = [7, k / 2 + 1, k - 40, k - 3];
        var rng = new Random(k);
        using var w = Q8Matrix(k, (r, row) =>
        {
            for (var j = 0; j < k; j++) row[j] = 0.01f * Normal(rng);
            if (r % period == 5)
                foreach (var j in hot) row[j] = 0.07f;
        });
        float[] States(int count, float unusual)
        {
            var states = new float[count * k];
            for (var i = 0; i < states.Length; i++) states[i] = 0.3f + Normal(rng);
            for (var s = 0; s < count; s++)
                foreach (var j in hot) states[s * k + j] = unusual + 0.3f * Normal(rng);
            return states;
        }
        using var sketch = OutputSketch.TryBuild(w.Info, States(OutputSketch.StateCount, 0f));
        var actual = new float[Rows];
        for (var i = 0; i < 40; i++)
        {
            var state = States(1, 0.25f * MathF.Sqrt(k));
            var all = AllLogits(w.Info, state);
            foreach (var top in new[] { 1, 40 })
            {
                Assert.Equal(0u, Run(sketch, state, 1, actual, [LogitSelection.Top(top)], threads: 4));
                AssertSelected(all, actual, LogitSelection.Top(top), $"k={k} state {i} top {top}");
            }
            var errors = Errors(sketch, state, all);
            Assert.InRange(MathF.Sqrt(errors.Average(z => z * z)), 0.9f, 1.1f);
            Assert.InRange(errors.Max(MathF.Abs), 0f, 6f);
            Assert.InRange(errors.Where((_, r) => r % period == 5).Average(), -0.6f, 0.6f);
        }
    }

    // Each row of a group has one large weight in a different column, and a small part that is the same for the group. The state is similar to this part. The rotation
    // must divide the large weights into many different values: with large steps, the quantizer changes the small part, and all errors of the group have the same sign.
    [Theory]
    [InlineData(1024)]
    [InlineData(1120)]
    [InlineData(5120)]
    public void RowsWithOneLargeWeight(int k)
    {
        const int period = 97, states = 40;
        var rng = new Random(5);
        var size = 1f / MathF.Sqrt(k);
        var common = Enumerable.Range(0, k).Select(j => j < k / 8 ? 0f : size * Normal(rng)).ToArray();
        using var w = Q8Matrix(k, (r, row) =>
        {
            for (var j = 0; j < k; j++) row[j] = size * Normal(rng);
            if (r % period != 5) return;
            for (var j = 0; j < k; j++) row[j] = 0.09f * (common[j] + 0.3f * row[j]);
            row[rng.Next(k / 8)] = 1f; // The norm of all rows is 1.
        });
        using var sketch = OutputSketch.TryBuild(w.Info, Enumerable.Range(0, OutputSketch.StateCount * k).Select(_ => Normal(rng)).ToArray());
        var actual = new float[Rows];
        double mean = 0;
        for (var i = 0; i < states; i++)
        {
            var state = common.Select((v, j) => 30f * (v + (j < k / 8 ? 0.05f : 0.5f) * size * Normal(rng))).ToArray();
            var all = AllLogits(w.Info, state);
            foreach (var top in new[] { 1, 40 })
                if (Run(sketch, state, 1, actual, [LogitSelection.Top(top)], threads: 4) == 0) AssertSelected(all, actual, LogitSelection.Top(top), $"k={k} state {i} top {top}");
            var errors = Errors(sketch, state, all);
            Assert.InRange(errors.Max(), 0f, 6f);
            mean += errors.Where((_, r) => r % period == 5).Average() / states;
        }
        Assert.InRange(mean, -1, 1);
    }

    // Few rows have nearly all their energy in one of the columns with 8 bits, and the state has a large value there. The exact kernel rounds the state to 8 bits, thus
    // the exact logit of such a row has a larger error than its estimate. A small sample of the rows does not show this.
    [Theory]
    [InlineData(896)]  // The kernel rounds blocks of 32 columns.
    [InlineData(1024)] // Blocks of 256 columns
    public void TheRoundingOfTheStateInTheExactKernelIsInTheError(int k)
    {
        using var w = Q8Matrix(k, (r, row) =>
        {
            var random = new Random(r);
            var large = random.Next(1000) == 0;
            for (var j = 0; j < k; j++) row[j] = (large ? 0.01f : 1f) * Normal(random);
            if (large) row[random.Next(32)] = (40 + 120 * random.NextSingle()) * (random.Next(2) * 2 - 1);
        });
        var rng = new Random(3);
        using var sketch = OutputSketch.TryBuild(w.Info, Enumerable.Range(0, OutputSketch.StateCount * k).Select(_ => Normal(rng)).ToArray());
        for (var i = 0; i < 100; i++)
        {
            var state = Enumerable.Range(0, k).Select(_ => 0.3f * Normal(rng)).ToArray();
            state[rng.Next(32)] = 13f * (rng.Next(2) * 2 - 1);
            var errors = Errors(sketch, state, AllLogits(w.Info, state));
            Assert.InRange(errors.Max(MathF.Abs), 0f, 6f);
        }
    }

    // One row has very large weights in the 32 columns where the states have their energy. With 8 bits relative to these weights, the usual weights are only half a
    // step. A group of rows with the same signs in these columns would thus get the same errors.
    [Fact]
    public void OneRowWithExtremeWeights()
    {
        const int k = 1024, period = 97;
        var hot = Enumerable.Range(0, 32).Select(i => i * 31 + 7).ToArray();
        var rng = new Random(8);
        var signs = hot.Select(_ => rng.Next(2) * 2 - 1).ToArray();
        using var w = Q8Matrix(k, (r, row) =>
        {
            for (var j = 0; j < k; j++) row[j] = 0.01f * Normal(rng);
            for (var i = 0; i < hot.Length; i++)
                if (r % period == 40) row[hot[i]] = 0.01f * signs[i];
                else if (r == 5000) row[hot[i]] = 2.55f * signs[i];
        });
        var states = Enumerable.Range(0, OutputSketch.StateCount * k).Select(i => (hot.Contains(i % k) ? 20f : 1f) * Normal(rng)).ToArray();
        using var sketch = OutputSketch.TryBuild(w.Info, states);
        var actual = new float[Rows];
        for (var i = 0; i < 20; i++)
        {
            var state = Enumerable.Range(0, k).Select(_ => Normal(rng)).ToArray();
            for (var j = 0; j < hot.Length; j++) state[hot[j]] = 20f * signs[j] * (0.7f + 0.6f * rng.NextSingle());
            var all = AllLogits(w.Info, state);
            if (Run(sketch, state, 1, actual, [LogitSelection.Top(40)], threads: 4) == 0) AssertSelected(all, actual, LogitSelection.Top(40), $"state {i}");
            var errors = Errors(sketch, state, all);
            Assert.InRange(errors.Max(MathF.Abs), 0f, 6f);
            Assert.InRange(errors.Where((_, r) => r % period == 40).Average(), -1f, 1f);
        }
    }

    // Large values in the 32 columns with 8 bits only: their rounding is the only error.
    [Fact]
    public void TheRoundingOfTheColumnsWith8BitsIsInTheError()
    {
        const int k = 512;
        var rng = new Random(3);
        using var w = Q8Matrix(k, (_, row) =>
        {
            for (var j = 0; j < k; j++) row[j] = 0.01f * Normal(rng);
        });
        float[] States(int count) => Enumerable.Range(0, count * k).Select(i => (i % 16 == 3 ? 10f : 1e-4f) * Normal(rng)).ToArray();
        using var sketch = OutputSketch.TryBuild(w.Info, States(OutputSketch.StateCount));
        var states = States(4);
        var all = AllLogits(w.Info, states);
        var actual = new float[4 * Rows];
        Assert.Equal(0u, Run(sketch, states, 4, actual, [LogitSelection.Top(40)], threads: 4));
        for (var p = 0; p < 4; p++)
        {
            AssertSelected(all.AsSpan(p * Rows, Rows), actual.AsSpan(p * Rows, Rows), LogitSelection.Top(40), $"state {p}");
            var errors = Errors(sketch, states[(p * k)..((p + 1) * k)], all.AsSpan(p * Rows, Rows));
            Assert.InRange(MathF.Sqrt(errors.Average(z => z * z)), 0.5f, 1.2f); // The part for the rounding of the state is an upper limit.
        }
    }

    [Fact]
    public void ABusyPoolGivesTheSameLogits()
    {
        using var w = new Matrix(GgmlType.Q4_K, Rows, 512, seed: 5, interleave: true);
        using var sketch = OutputSketch.TryBuild(w.Info, States(w.Info, OutputSketch.StateCount, seed: 2));
        var states = States(w.Info, 3, seed: 4);
        LogitSelection[] selections = [LogitSelection.Top(40, new[] { 7, 8 }), LogitSelection.Top(1), LogitSelection.Only(new[] { 3 })];
        var expected = new float[3 * Rows];
        var actual = new float[3 * Rows];
        Assert.Equal(0u, Run(sketch, states, 3, expected, selections, threads: 4));
        Assert.True(CpuWorkerPool.Shared.TryAcquire());
        try { Assert.Equal(0u, Run(sketch, states, 3, actual, selections, threads: 4)); }
        finally { CpuWorkerPool.Shared.Release(); }
        Assert.Equal(expected, actual);

        var draft = FindDraft(sketch, states[..512], 8192, [8192, 9000], threads: 4);
        Assert.True(CpuWorkerPool.Shared.TryAcquire());
        try { Assert.Equal(draft, FindDraft(sketch, states[..512], 8192, [8192, 9000], threads: 4)); }
        finally { CpuWorkerPool.Shared.Release(); }
    }

    [Theory]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    public void AStateWithoutFiniteValuesNeedsAllLogits(float value)
    {
        using var w = new Matrix(GgmlType.Q4_K, Rows, 512, seed: 5, interleave: true);
        using var sketch = OutputSketch.TryBuild(w.Info, States(w.Info, OutputSketch.StateCount, seed: 2));
        var states = States(w.Info, 3, seed: 4);
        states[512 + 100] = value;
        Assert.Equal(0b010u, Run(sketch, states, 3, new float[3 * Rows], [LogitSelection.Top(10)], threads: 4));
        Assert.Equal(1, sketch.StatesOpen);
        Assert.All(FindDraft(sketch, states[512..1024], Rows, [], threads: 4), c => Assert.InRange(c.Id, 0, Rows - 1)); // A draft can have any token.
    }

    // =========================================================================
    // Drafts
    // =========================================================================

    private static TokenCandidate[] FindDraft(OutputSketch sketch, float[] state, int rowCount, int[] more, int threads)
    {
        var best = new TokenCandidate[10];
        fixed (float* x = state) return best[..sketch.FindDraft(x, rowCount, more, best, threads)];
    }

    [Theory]
    [MemberData(nameof(Matrices))]
    public void DraftsHaveTheBestTokenOfAPartOfTheRows(GgmlType type, int k)
    {
        const int count = 24;
        using var w = new Matrix(type, Rows, k, seed: 3, interleave: true);
        using var sketch = OutputSketch.TryBuild(w.Info, States(w.Info, OutputSketch.StateCount, seed: 2));
        var states = States(w.Info, count, seed: 4);
        var all = AllLogits(w.Info, states);
        var rng = new Random(6);
        var missing = 0;
        foreach (var rowCount in new[] { Rows, 8192, 1000, 8 })
            for (var p = 0; p < count; p++)
            {
                var logits = all[(p * Rows)..((p + 1) * Rows)];
                // For three of four states, the list has some rows after the part, and the best one of them.
                int[] more = p % 4 == 0 || rowCount == Rows
                    ? []
                    : [.. Enumerable.Range(0, p % 4 * 30).Select(_ => rng.Next(rowCount, Rows)).Append(Enumerable.Range(rowCount, Rows - rowCount).MaxBy(r => logits[r])).Distinct()];
                int[] permitted = [.. Enumerable.Range(0, rowCount), .. more];
                var best = FindDraft(sketch, states[(p * k)..((p + 1) * k)], rowCount, more, threads: 1 + p % 3 * 3);
                Assert.Equal(Math.Min(10, permitted.Length), best.Length);
                Assert.Equal(best.Select(c => logits[c.Id]), best.Select(c => c.Logit)); // Equal bits
                Assert.Equal(best.OrderByDescending(c => c.Logit).ThenBy(c => Array.IndexOf(best, c)), best);
                Assert.Equal(best.Length, best.DistinctBy(c => c.Id).Count());
                Assert.Empty(best.Select(c => c.Id).Except(permitted));
                if (permitted.MaxBy(r => logits[r]) != best[0].Id) missing++;
            }
        Assert.InRange(missing, 0, 2); // Of 96. Only the estimates of rows with nearly equal logits can hide the best one.
    }

    [Fact]
    public void TheNumberOfThreadsOfTheConstructionHasNoEffect()
    {
        using var w = new Matrix(GgmlType.Q6_K, Rows, 512, seed: 5, interleave: true);
        var statistics = States(w.Info, OutputSketch.StateCount, seed: 2);
        var states = States(w.Info, 7, seed: 4);
        (float[], TokenCandidate[]) Results(int threads)
        {
            var before = OutputSketch.BuildThreads;
            OutputSketch.BuildThreads = threads;
            try
            {
                using var sketch = OutputSketch.TryBuild(w.Info, statistics);
                var logits = new float[7 * Rows];
                Assert.Equal(0u, Run(sketch, states, 7, logits, [LogitSelection.Top(40)], threads: 4));
                return (logits, FindDraft(sketch, states, 8192, [], threads: 4));
            }
            finally { OutputSketch.BuildThreads = before; }
        }
        var (expected, draft) = Results(1);
        foreach (var threads in new[] { 2, 8 })
        {
            var (actual, other) = Results(threads);
            Assert.Equal(expected, actual); // The rows with exact logits depend on all bits of the estimates.
            Assert.Equal(draft, other);
        }
    }

    [Theory]
    [InlineData(GgmlType.Q8_0, 160)]
    [InlineData(GgmlType.Q4_K, 512)]
    [InlineData(GgmlType.Q6_K, 1024)]
    public void SomeRowsHaveTheBitsOfAllLogits(GgmlType type, int k)
    {
        using var w = new Matrix(type, Rows, k, seed: 3, interleave: true);
        var state = States(w.Info, 1, seed: 4);
        var logits = AllLogits(w.Info, state);
        var rng = new Random(6);
        foreach (var count in new[] { 0, 1, 7, 8, 9, 33, 256, OutputSketch.MaxGivenRows })
            foreach (var threads in new[] { 1, 4 })
            {
                var rows = Enumerable.Range(0, count).Select(_ => rng.Next(Rows)).ToArray();
                var values = new float[count + 1];
                values[count] = 5f;
                fixed (float* x = state) OutputSketch.ComputeRows(w.Info, x, rows, values, threads);
                Assert.Equal([.. rows.Select(r => logits[r]), 5f], values);
            }
    }

    [Fact]
    public void EstimatesOfAnotherMatrixAreNotUsed()
    {
        using var w = new Matrix(GgmlType.Q8_0, Rows, 512, seed: 5, interleave: true);
        using var other = new Matrix(GgmlType.Q8_0, Rows, 512, seed: 6);
        using var sketch = OutputSketch.TryBuild(w.Info, States(w.Info, OutputSketch.StateCount, seed: 2));
        var states = States(w.Info, 4, seed: 4);
        Buffer.MemoryCopy(other.Info.DataPointer, w.Info.DataPointer, w.Info.ByteLength, w.Info.ByteLength);
        Assert.Equal(0b1111u, Run(sketch, states, 4, new float[4 * Rows], [LogitSelection.Top(10)], threads: 4));
    }

    [Fact]
    public void AFlatDistributionSwitchesTheSketchOff()
    {
        using var w = new Matrix(GgmlType.Q4_0, Rows, 160, seed: 5, interleave: true);
        using var sketch = OutputSketch.TryBuild(w.Info, States(w.Info, OutputSketch.StateCount, seed: 2));
        var states = States(w.Info, 1, seed: 4);
        sketch.MaxShare = 0.001f;
        var runs = 0;
        for (; sketch.IsUseful() && runs < 200; runs++) Run(sketch, states, 1, new float[Rows], [LogitSelection.Top(100)], threads: 1);
        Assert.InRange(runs, 1, 199);
        var skipped = 1;
        while (!sketch.IsUseful() && skipped < 20_000) skipped++;
        Assert.InRange(skipped, 2, 19_999); // It comes back.
    }

    [Fact]
    public void MatricesAndSelectionsWithoutSupport()
    {
        using var plain = new Matrix(GgmlType.Q4_K, Rows, 512, seed: 5);
        using var few = new Matrix(GgmlType.Q4_K, OutputSketch.MinRows - 8, 512, seed: 5, interleave: true);
        Assert.False(OutputSketch.Supports(plain.Info));
        Assert.False(OutputSketch.Supports(few.Info));

        Assert.False(OutputSketch.Accepts([], 1));
        Assert.False(OutputSketch.Accepts([LogitSelection.All], 1));
        Assert.False(OutputSketch.Accepts([LogitSelection.Top(1), LogitSelection.All], 2));
        Assert.False(OutputSketch.Accepts([LogitSelection.Top(OutputSketch.MaxTop + 1)], 1));
        Assert.False(OutputSketch.Accepts([LogitSelection.Top(1, new int[OutputSketch.MaxAlways + 1])], 1));
        Assert.False(OutputSketch.Accepts([LogitSelection.Top(1)], OutputSketch.MaxPositions + 1));
        Assert.True(OutputSketch.Accepts([LogitSelection.Top(1)], OutputSketch.MaxPositions));

        // A matrix or states without information give no sketch.
        using var w = new Matrix(GgmlType.Q4_K, Rows, 512, seed: 5, interleave: true);
        Assert.Null(OutputSketch.TryBuild(w.Info, new float[OutputSketch.StateCount * 512]));
        var states = States(w.Info, OutputSketch.StateCount, seed: 2);
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        Assert.Null(OutputSketch.TryBuild(w.Info, states, cancelled.Token));
        states[5] = float.NaN;
        Assert.Null(OutputSketch.TryBuild(w.Info, states));
    }

    [Fact]
    public void TheSourceBuildsTheSketchFromDifferentTokens()
    {
        using var w = new Matrix(GgmlType.Q4_K, Rows, 512, seed: 5, interleave: true);
        var states = States(w.Info, OutputSketch.StateCount, seed: 2);
        fixed (float* p = states)
        {
            var source = new OutputSketchSource(w.Info);
            for (var i = 0; i < OutputSketch.StateCount - 1; i++)
                for (var repeat = 0; repeat < 3; repeat++) source.Add(100 + i, p + i * 512);
            source.WaitForBuild();
            Assert.Null(source.Sketch);
            source.Add(5, p + (OutputSketch.StateCount - 1) * 512);
            source.WaitForBuild();
            Assert.NotNull(source.Sketch);
            source.Add(6, p);
            source.Dispose();
            Assert.Null(source.Sketch);
            source.Add(7, p);

            // The system can refuse a new thread. The decode call that completes the states then continues without a sketch.
            foreach (var error in new Exception[] { new OutOfMemoryException(), (Exception)RuntimeHelpers.GetUninitializedObject(typeof(ThreadStartException)) })
            {
                source = new OutputSketchSource(w.Info) { StartThread = _ => throw error };
                for (var i = 0; i < 2 * OutputSketch.StateCount; i++) source.Add(i, p + i % OutputSketch.StateCount * 512);
                source.WaitForBuild();
                Assert.Null(source.Sketch);
                source.Dispose();
            }

            // A release during the build
            for (var delay = 0; delay < 12; delay++)
            {
                source = new OutputSketchSource(w.Info);
                for (var i = 0; i < OutputSketch.StateCount; i++) source.Add(i, p + i * 512);
                Thread.Sleep(delay);
                source.Dispose();
                Assert.Null(source.Sketch);
            }
        }
    }

    // =========================================================================
    // Engine
    // =========================================================================

    private const int Vocab = OutputSketch.MinRows + 72;

    private static void WithModel(string arch, GgmlType type, Action<LlmEngine> test)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"sketch-{arch}-{type}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type, vocab: Vocab);
            using var weights = LlmWeights.Load(path);
            using var engine = new LlmEngine(weights, maxContextTokens: 512, decodeThreads: 4, batchThreads: 3);
            test(engine);
        }
        finally
        {
            File.Delete(path);
        }
    }

    // Decode different tokens until the engine has the sketch of its output matrix.
    private static OutputSketch BuildSketch(LlmEngine engine)
    {
        using var seq = engine.CreateSequence();
        var logits = new float[Vocab];
        Assert.Null(engine.Weights.OutputSketches.Sketch);
        for (var i = 0; i < OutputSketch.StateCount; i++) engine.ForwardTokensSelectedLogits(seq, [100 + 7 * i], logits, LogitSelection.Top(1));
        engine.Weights.OutputSketches.WaitForBuild();
        var sketch = engine.Weights.OutputSketches.Sketch;
        Assert.NotNull(sketch);
        sketch.MaxShare = float.MaxValue; // The logits of a random model are flat.
        return sketch;
    }

    public static TheoryData<string, GgmlType> Models() => new()
    {
        { "llama", GgmlType.Q4_K }, { "qwen2", GgmlType.Q8_0 }, { "qwen3", GgmlType.Q6_K }, { "qwen35", GgmlType.Q4_K }, { "lfm2", GgmlType.Q4_0 }, { "gemma4", GgmlType.Q5_K },
        { "qwen3", GgmlType.Q3_K }, { "llama", GgmlType.Q4_1 }
    };

    [Theory]
    [MemberData(nameof(Models))]
    public void AllEntryPointsReturnTheSelectedLogits(string arch, GgmlType type) => WithModel(arch, type, engine =>
    {
        var sketch = BuildSketch(engine);
        var rng = new Random(3);
        int[] Tokens(int count) => Enumerable.Range(0, count).Select(_ => rng.Next(3, Vocab)).ToArray();
        LogitSelection Next(int i) => i % 4 == 3 ? LogitSelection.Only(Tokens(5)) : LogitSelection.Top(new[] { 1, 40, 100 }[i % 4], Tokens(i % 2 * 30));
        var expected = new float[LlmEngine.MaxAllLogitsTokens * Vocab];
        var actual = new float[LlmEngine.MaxAllLogitsTokens * Vocab];

        foreach (var spread in new[] { sketch.MaxSpread, 0f }) // With 0, the engine computes all logits after each run of the sketch.
        {
            sketch.MaxSpread = spread;
            using var a = engine.CreateSequence();
            using var b = engine.CreateSequence();
            var step = 0;
            foreach (var n in new[] { 1, 9, 1, 1, 1, 3, 1, 20 }) // The last token of a prompt, and single tokens
            {
                var tokens = Tokens(n);
                var selection = Next(step++);
                engine.ForwardTokens(a, tokens, expected);
                engine.ForwardTokensSelectedLogits(b, tokens, actual, selection);
                AssertSelected(expected.AsSpan(0, Vocab), actual.AsSpan(0, Vocab), selection, $"{arch} {type}: {n} tokens");
                if (spread == 0f && selection.TopCount > 0) Assert.Equal(expected.AsSpan(0, Vocab), actual.AsSpan(0, Vocab));
            }

            for (var n = 1; n <= LlmEngine.MaxAllLogitsTokens; n++) // The verification step of speculative decoding
            {
                var tokens = Tokens(n);
                var selection = Next(n);
                engine.ForwardTokensAllLogits(a, tokens, expected);
                engine.ForwardTokensAllLogits(b, tokens, actual, selection);
                for (var p = 0; p < n; p++) AssertSelected(expected.AsSpan(p * Vocab, Vocab), actual.AsSpan(p * Vocab, Vocab), selection, $"{arch} {type}: position {p} of {n}");
            }

            foreach (var n in new[] { 1, 2, 5, 7, 8, 9 }) // A shared batch of several sequences
            {
                var first = Enumerable.Range(0, n).Select(_ => engine.CreateSequence()).ToArray();
                var second = Enumerable.Range(0, n).Select(_ => engine.CreateSequence()).ToArray();
                var logits = Enumerable.Range(0, 2 * n).Select(_ => new float[Vocab]).ToArray();
                for (var round = 0; round < 3; round++)
                {
                    var tokens = Tokens(n);
                    var selections = Enumerable.Range(0, n).Select(i => round == 2 ? LogitSelection.Only(Tokens(4)) : Next(i + round)).ToArray();
                    engine.ForwardBatchSingleToken(first, tokens, logits[..n]);
                    engine.ForwardBatchSingleToken(second, tokens, logits[n..], selections);
                    for (var i = 0; i < n; i++) AssertSelected(logits[i], logits[n + i], selections[i], $"{arch} {type}: sequence {i} of {n}, round {round}");
                }
                foreach (var seq in first.Concat(second)) seq.Dispose();
            }
        }
        Assert.True(sketch.StatesOpen > 0 && sketch.StatesRun > 2 * sketch.StatesOpen - 40, $"{sketch.StatesOpen} of {sketch.StatesRun}");
    });

    [Fact]
    public void EachSequenceOfABatchNeedsASelection() => WithModel("llama", GgmlType.Q4_K, engine =>
    {
        using var a = engine.CreateSequence();
        using var b = engine.CreateSequence();
        Assert.Throws<ArgumentException>(() => engine.ForwardBatchSingleToken([a, b], [5, 6], [new float[Vocab], new float[Vocab]], [LogitSelection.Top(1)]));
        Assert.Throws<ArgumentOutOfRangeException>(() => LogitSelection.Top(0));
        Assert.True(LogitSelection.Only(default).IsAll);
    });

    [Theory]
    [InlineData("only")]
    [InlineData("all")]
    [InlineData("top")]
    public void AnAcceptedDraftHasTheLogitsOfANewSelection(string next) => WithModel("qwen3", GgmlType.Q4_K, engine =>
    {
        BuildSketch(engine);
        var rng = new Random(1);
        var phrase = Enumerable.Range(0, 9).Select(_ => rng.Next(3, Vocab)).ToArray();
        var prompt = Enumerable.Range(0, 40).Select(i => phrase[i % phrase.Length]).ToArray();
        using var a = engine.CreateSequence();
        using var b = engine.CreateSequence();
        var single = new float[Vocab];
        var first = new float[Vocab];
        engine.ForwardTokens(a, prompt, single);
        engine.ForwardTokens(b, prompt, first);
        engine.DraftCost.Fixed = 0f;
        var decoder = new SpeculativeDecoder(engine, b, prompt, first);
        var other = next switch { "only" => LogitSelection.Only(new[] { 500, 6000 }), "all" => LogitSelection.All, _ => LogitSelection.Top(40) };
        for (var step = 0; step < 60; step++)
        {
            var token = phrase[(40 + step) % phrase.Length];
            var selection = step % 3 != 2 ? LogitSelection.Top(1) : other;
            engine.ForwardTokens(a, [token], single);
            if (step % 4 != 0) decoder.Advance(token, 60 - step, selection);
            else if (!decoder.AdvanceWithoutPass(token, selection)) engine.ForwardTokensSelectedLogits(b, [token], first, selection);
            if (selection.TopCount > 0) AssertSelected(single, decoder.Logits, selection, $"step {step}");
            else foreach (var t in selection.IsAll ? Enumerable.Range(0, Vocab) : selection.Tokens.ToArray()) Assert.Equal(single[t], decoder.Logits[t]);
        }
        Assert.True(decoder.AcceptedTokens > 5, $"{decoder.AcceptedTokens} accepted drafts");

        // A pass for the 3 best tokens does not know the fourth one.
        var length = 40 + 60;
        foreach (var count in new[] { 3, 2, 4 })
        {
            decoder.Finish();
            decoder.Advance(phrase[length++ % phrase.Length], 20, LogitSelection.Top(3));
            Assert.Equal(phrase[length % phrase.Length], decoder.Pending[0]);
            Assert.Equal(count <= 3, decoder.AdvanceWithoutPass(phrase[length++ % phrase.Length], LogitSelection.Top(count)));
        }
    });

    [Theory]
    [InlineData(1)]
    [InlineData(40)]
    public void SpeculativeDecodingWithASelectionGivesTheSameText(int topCount) => WithModel("qwen3", GgmlType.Q4_K, engine =>
    {
        var sketch = BuildSketch(engine);
        var run = sketch.StatesRun;
        var accepted = 0;
        for (var seed = 0; seed < 4; seed++)
        {
            // The caller reduces the logits of the last 8 tokens, thus their logits must be present at each position, also after an accepted draft.
            var rng = new Random(seed);
            var phrase = Enumerable.Range(0, 9).Select(_ => rng.Next(3, Vocab)).ToArray();
            var prompt = Enumerable.Range(0, 40).Select(i => phrase[i % phrase.Length]).ToArray();
            int Choose(ReadOnlySpan<float> logits, List<int> text, int step)
            {
                var changed = logits.ToArray();
                foreach (var token in text.TakeLast(8).Distinct())
                {
                    Assert.False(float.IsNegativeInfinity(changed[token]));
                    changed[token] -= 0.01f;
                }
                var best = Enumerable.Range(0, Vocab).OrderByDescending(t => changed[t]).ThenBy(t => t).Take(topCount).ToArray();
                return step % 3 != 0 ? phrase[text.Count % phrase.Length] : best[(step * 7 + seed) % topCount]; // Often the text of the draft
            }

            using var a = engine.CreateSequence();
            using var b = engine.CreateSequence();
            var single = new float[Vocab];
            var first = new float[Vocab];
            engine.ForwardTokens(a, prompt, single);
            engine.ForwardTokensSelectedLogits(b, prompt, first, LogitSelection.Top(topCount, prompt[^8..]));
            engine.DraftCost.Fixed = 0.1f;
            var decoder = new SpeculativeDecoder(engine, b, prompt, first);
            List<int> expected = [.. prompt], actual = [.. prompt];
            for (var step = 0; step < 80; step++)
            {
                expected.Add(Choose(single, expected, step));
                actual.Add(Choose(decoder.Logits, actual, step));
                Assert.Equal(expected[^1], actual[^1]);
                engine.ForwardTokens(a, [expected[^1]], single);
                decoder.Advance(actual[^1], 80 - step, LogitSelection.Top(topCount, actual.TakeLast(8).ToArray()));
            }
            accepted += decoder.AcceptedTokens;
        }
        Assert.True(accepted > 5, $"{accepted} accepted drafts");
        Assert.True(sketch.StatesRun > run);
    });
}
