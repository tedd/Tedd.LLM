// Purpose: verify CPU L3 cache domain discovery, last-L3 / balanced-bandwidth thread placement, and CpuWorkerPool burst affinity restoration.
// Responsibilities: ensure CpuTopology reports valid hardware topology masks, confines shards to the last L3 domain when it has enough threads while avoiding Core 0, balances multi-CCD DRAM bandwidth placement, and restores caller thread affinity after nested BeginBurst/EndBurst calls.
using System.Numerics;
using System.Runtime.InteropServices;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed unsafe class CpuTopologyAndPoolTests
{
    [Fact]
    public void CpuTopology_DiscoversConsistentDomainsAndCoreCounts()
    {
        var topo = CpuTopology.Current;

        Assert.True(topo.LogicalProcessorCount >= 1);
        Assert.True(topo.PhysicalCoreCount >= 1);
        Assert.True(topo.PhysicalCoreCount <= topo.LogicalProcessorCount);
        Assert.InRange(topo.RecommendedDecodeThreads, 1, topo.PhysicalCoreCount);

        if (OperatingSystem.IsWindows())
        {
            Assert.True(topo.SupportsAffinity);
            Assert.True(topo.L3DomainCount >= 1);
            Assert.True(topo.LastL3LogicalCount >= topo.LastL3PhysicalCount);
            Assert.True(topo.LastL3PhysicalCount >= 1);

            foreach (var d in topo.Domains)
            {
                Assert.NotEqual((nuint)0, d.AllMask);
                Assert.Equal(d.LogicalCount, BitOperations.PopCount(d.AllMask));
                Assert.Equal(d.PhysicalCount, BitOperations.PopCount(d.PhysicalMask));
                Assert.True(d.PhysicalCount <= d.LogicalCount);
            }

            if (topo.HasMultipleL3Domains)
            {
                // Preferred (last) L3 domain avoids Core 0 when multiple L3 domains share the highest efficiency class.
                Assert.False(topo.Domains[0].ContainsCoreZero);
            }
        }
    }

    [Fact]
    public void TryGetPlacement_ConfinesToLastL3DomainWhenShardCountFits()
    {
        var topo = CpuTopology.Current;
        if (!topo.SupportsAffinity || topo.L3DomainCount == 0) return;

        var last = topo.Domains[0];
        var shardCount = Math.Min(4, last.PhysicalCount);
        for (var w = 0; w < shardCount; w++)
        {
            var ok = topo.TryGetPlacement(w, shardCount, pinSingleCore: false, confineToLastL3WhenLogicalFits: false, out var group, out var mask, out var ideal);
            Assert.True(ok);
            Assert.Equal(last.Group, group);
            Assert.Equal(last.PhysicalMask, mask);
            Assert.NotEqual((nuint)0, mask & ((nuint)1 << ideal));
            if (topo.HasMultipleL3Domains)
                Assert.Equal((nuint)0, mask & (nuint)1); // Core 0 excluded from last L3 domain
        }

        // Logical confinement: when BitOperations.PopCount(last.AllMask) >= shardCount, all shards stay inside last L3 domain.
        var logicalShards = last.LogicalCount;
        for (var w = 0; w < logicalShards; w++)
        {
            var ok = topo.TryGetPlacement(w, logicalShards, pinSingleCore: false, confineToLastL3WhenLogicalFits: true, out var group, out var mask, out var ideal);
            Assert.True(ok);
            Assert.Equal(last.Group, group);
            Assert.True((mask & ~last.AllMask) == 0);
            Assert.NotEqual((nuint)0, mask & ((nuint)1 << ideal));
        }
    }

    [Fact]
    public void TryGetBalancedBandwidthPlacement_SpreadsAcrossMultipleL3DomainsAndAvoidsCoreZero()
    {
        var topo = CpuTopology.Current;
        if (!topo.SupportsAffinity || !topo.HasMultipleL3Domains) return;

        var workerCount = Math.Min(8, topo.PhysicalCoreCount);
        if (workerCount < 4) return;

        var seenMasks = new HashSet<nuint>();
        for (var w = 0; w < workerCount; w++)
        {
            var ok = topo.TryGetBalancedBandwidthPlacement(w, workerCount, out _, out var mask, out var ideal);
            Assert.True(ok);
            Assert.NotEqual((nuint)0, mask);
            Assert.NotEqual((nuint)0, mask & ((nuint)1 << ideal));
            if (workerCount < topo.PhysicalCoreCount)
                Assert.Equal((nuint)0, mask & (nuint)1); // Core 0 excluded unless all physical cores are needed
            seenMasks.Add(mask);
        }

        // Balanced bandwidth mode uses multiple L3 domains to saturate all memory links.
        Assert.True(seenMasks.Count >= 2);

        // Allow-SMT mode expands domain mask to include logical siblings while keeping domain affinity.
        Assert.True(topo.TryGetBalancedBandwidthPlacement(0, workerCount, out _, out var smtMask, out _, allowSmt: true));
        Assert.Equal(topo.Domains[0].AllMask, smtMask);
    }

    [Fact]
    public void TryGetRelaxedMask_CoversPhysicalOrLogicalCores()
    {
        var topo = CpuTopology.Current;
        if (!topo.SupportsAffinity) return;

        Assert.True(topo.TryGetRelaxedMask(Math.Min(4, topo.PhysicalCoreCount), out _, out var physUnion));
        Assert.True(BitOperations.PopCount(physUnion) >= Math.Min(4, topo.PhysicalCoreCount));

        Assert.True(topo.TryGetRelaxedMask(topo.LogicalProcessorCount, out _, out var allUnion));
        Assert.True(BitOperations.PopCount(allUnion) >= BitOperations.PopCount(physUnion));
    }

    [Fact]
    public void BeginBurstAndEndBurst_RestoresCallerAffinityIncludingNestedCalls()
    {
        var pool = CpuWorkerPool.Shared;
        var topo = CpuTopology.Current;
        var threads = Math.Min(4, topo.PhysicalCoreCount);

        CpuTopology.GroupAffinity before = default;
        if (OperatingSystem.IsWindows())
            before = GetCurrentThreadGroupAffinity();

        pool.BeginBurst(threads, CpuWorkerPool.BurstMode.ComputeOrCache);
        try
        {
            pool.BeginBurst(threads, CpuWorkerPool.BurstMode.DramBandwidth);
            try
            {
                var count = 0;
                pool.Run(threads, &CountWorker, &count);
                Assert.Equal(threads, count);
            }
            finally
            {
                pool.EndBurst();
            }
        }
        finally
        {
            pool.EndBurst();
        }

        if (OperatingSystem.IsWindows() && before.Mask != 0)
        {
            var after = GetCurrentThreadGroupAffinity();
            Assert.Equal(before.Group, after.Group);
            Assert.Equal(before.Mask, after.Mask);
        }
    }

    [Fact]
    public void EngineOptions_DefaultsMatchHardwareTopology()
    {
        var opts = new LlmEngineOptions();
        Assert.Equal(CpuTopology.Current.RecommendedDecodeThreads, opts.DecodeThreads);
        Assert.Equal(CpuTopology.Current.PhysicalCoreCount, opts.BatchThreads);
    }

    private static void CountWorker(int tid, int nThreads, void* state) =>
        Interlocked.Increment(ref *(int*)state);

    [DllImport("kernel32.dll")]
    private static extern nint GetCurrentThread();

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetThreadGroupAffinity(nint hThread, in CpuTopology.GroupAffinity groupAffinity, out CpuTopology.GroupAffinity previousGroupAffinity);

    private static CpuTopology.GroupAffinity GetCurrentThreadGroupAffinity()
    {
        // Query via non-destructive SetThreadGroupAffinity roundtrip (restoring immediately).
        if (!CpuTopology.Current.TryGetRelaxedMask(CpuTopology.Current.LogicalProcessorCount, out var g, out var m))
            return default;
        var probe = new CpuTopology.GroupAffinity { Group = g, Mask = m };
        if (!SetThreadGroupAffinity(GetCurrentThread(), in probe, out var prev))
            return default;
        SetThreadGroupAffinity(GetCurrentThread(), in prev, out _);
        return prev;
    }
}
