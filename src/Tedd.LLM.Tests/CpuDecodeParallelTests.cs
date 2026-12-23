// Purpose: verify the CPU single-token decode paths that depend on worker scheduling: the spin-barrier pool and the shared-KV attention kernel.
// Responsibilities: prove that each dispatched worker runs exactly once for any sequence of thread counts, and that grouped query heads give the same bits as the per-head kernel.
// Design intent: uses non-idempotent work items, so a duplicated or lost worker run changes the result.
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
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

    private struct SharedWork
    {
        public int Units, Next, Live, Errors, Calls;
        public int* Counts;
    }

    private static void ClaimUnits(int tid, int nThreads, void* state)
    {
        ref var s = ref *(SharedWork*)state;
        if (Volatile.Read(ref s.Live) == 0) Interlocked.Increment(ref s.Errors); // The caller has already returned.
        Interlocked.Increment(ref s.Calls);
        while (true)
        {
            var u = Interlocked.Increment(ref s.Next) - 1;
            if (u >= s.Units) return;
            s.Counts[u]++;
            if ((u & 7) == 7) Thread.SpinWait(20);
            if (Volatile.Read(ref s.Live) == 0) Interlocked.Increment(ref s.Errors);
        }
    }

    [Fact]
    public void WorkSharingDispatchCompletesAllUnitsAndNeverRunsAfterItReturns()
    {
        const int maxUnits = 64;
        // More workers than processors makes late workers probable, which is the case that the caller must close.
        var maxThreads = Environment.ProcessorCount;
        var pool = CpuWorkerPool.Shared;
        var rng = new Random(11);
        var counts = new int[maxUnits];
        var expected = new int[maxUnits];
        var barrierCounters = new int[maxThreads * CounterStride];
        SharedWork work = default;
        fixed (int* pc = counts, pb = barrierCounters)
        {
            for (var i = 0; i < 20_000; i++)
            {
                if (i % 1_000 == 999) Thread.Sleep(2);
                var units = rng.Next(1, maxUnits + 1);
                var n = rng.Next(1, maxThreads + 1);
                work.Units = units; work.Next = 0; work.Counts = pc;
                Volatile.Write(ref work.Live, 1);
                pool.Run(n, &ClaimUnits, &work, workSharing: true);
                Volatile.Write(ref work.Live, 0);
                for (var u = 0; u < units; u++) expected[u]++;
                Assert.True(counts.AsSpan().SequenceEqual(expected), $"dispatch {i}: a unit ran twice or not at all");

                // A dispatch that needs all workers must still get all of them directly after workers were skipped.
                if (i % 16 != 0) continue;
                Array.Clear(barrierCounters);
                pool.Run(n, &IncrementOwnCounter, pb);
                for (var w = 0; w < n; w++) Assert.Equal(1, barrierCounters[w * CounterStride]);
            }
        }
        Assert.Equal(0, work.Errors);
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
                // Multi-sequence attention uses the per-head kernel.
                var kRef = (byte*)kp; var vRef = (byte*)vp; var type = KvCacheType.F32; var position = len - 1;
                CpuTensorOps.GqaAttentionMultiSeq(qp + qDim, &kRef, &vRef, &type, &position, ep + qDim, 1, nHeads, nKvHeads, headDim, window, scale, threads);
                Array.Fill(actual, float.NaN);
                CpuTensorOps.GqaAttentionSingle(qp + qDim, kp, vp, ap, nHeads, nKvHeads, headDim, len - 1, len, window, scale, threads);
                Assert.True(expected.AsSpan(qDim).SequenceEqual(actual), $"len={len} window={window} threads={threads}");
            }
        }
    }
}
