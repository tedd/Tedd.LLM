// Purpose: verify the CPU single-token decode paths that depend on worker scheduling: the spin-barrier pool and the shared-KV attention kernel.
// Responsibilities: prove that each dispatched worker runs exactly once for any sequence of thread counts, and that grouped query heads give the same bits as the per-head kernel.
// Design intent: uses non-idempotent work items, so a duplicated or lost worker run changes the result.
using Tedd.LLM.Kernels;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed unsafe class CpuDecodeParallelTests
{
    private const int CounterStride = 16; // 64 bytes: one cache line per worker

    private static void IncrementOwnCounter(int tid, int nThreads, void* state) => ((int*)state)[tid * CounterStride]++;

    [Fact]
    public void WorkerPoolRunsEachWorkerExactlyOnceWhenThreadCountsVary()
    {
        var maxThreads = Math.Min(8, Environment.ProcessorCount);
        var pool = CpuWorkerPool.Shared;
        var rng = new Random(5);
        var counters = new int[maxThreads * CounterStride];
        var expected = new int[maxThreads];
        fixed (int* p = counters)
        {
            for (var i = 0; i < 20_000; i++)
            {
                if (i % 512 == 0) pool.BeginBurst(rng.Next(1, maxThreads + 1));
                if (i % 512 == 256) pool.EndBurst();
                if (i % 2_000 == 1_999) Thread.Sleep(2); // idle workers reach the monitor sleep
                var n = rng.Next(1, maxThreads + 1);
                pool.Run(n, &IncrementOwnCounter, p);
                for (var w = 0; w < n; w++) expected[w]++;
                if (i % 64 == 0)
                    for (var w = 0; w < maxThreads; w++) Assert.Equal(expected[w], counters[w * CounterStride]);
            }
        }
        pool.EndBurst();
        for (var w = 0; w < maxThreads; w++) Assert.Equal(expected[w], counters[w * CounterStride]);
    }

    [Theory]
    [InlineData(15, 5, 64)]
    [InlineData(14, 2, 64)]
    [InlineData(16, 8, 128)]
    [InlineData(4, 4, 32)]
    [InlineData(8, 1, 96)]
    public void SharedKvAttentionIsBitIdenticalToPerHeadAttention(int nHeads, int nKvHeads, int headDim)
    {
        const int maxPos = 700;
        var qDim = nHeads * headDim;
        var kvDim = nKvHeads * headDim;
        var rng = new Random(nHeads * 31 + headDim);
        float[] Random(int n)
        {
            var a = new float[n];
            for (var i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
            return a;
        }
        var q = Random(2 * qDim);
        var k = Random(maxPos * kvDim);
        var v = Random(maxPos * kvDim);
        var expected = new float[2 * qDim];
        var actual = new float[qDim];
        var scale = 1f / MathF.Sqrt(headDim);

        fixed (float* qp = q, kp = k, vp = v, ep = expected, ap = actual)
        {
            foreach (var len in new[] { 2, 7, 8, 9, 17, 150, maxPos })
            foreach (var window in new[] { 0, 5, 64 })
            foreach (var threads in new[] { 1, 4 })
            {
                // Two-token batches use the per-head kernel; their last token attends to the same positions as the single-token call.
                CpuTensorOps.GqaAttentionBatch(qp, kp, vp, ep, nHeads, nKvHeads, headDim, len - 2, 2, len, window, scale, threads);
                Array.Fill(actual, float.NaN);
                CpuTensorOps.GqaAttentionSingle(qp + qDim, kp, vp, ap, nHeads, nKvHeads, headDim, len - 1, len, window, scale, threads);
                Assert.True(expected.AsSpan(qDim).SequenceEqual(actual), $"len={len} window={window} threads={threads}");
            }
        }
    }
}
