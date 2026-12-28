// Purpose: verify cross-platform CPU L3/cluster domain discovery, last-L3 / balanced-bandwidth placement, Linux/macOS/Windows helpers, and CpuWorkerPool burst affinity restoration.
// Responsibilities: ensure CpuTopology reports valid hardware topology masks on Windows, Linux, and macOS, confines shards to the last L3 domain when it has enough threads while avoiding Core 0, balances multi-CCD DRAM bandwidth placement, classifies hybrid P+E cores (Apple Silicon / Intel / ARM), parses Linux sysfs and /proc/stat accurately, and restores caller thread affinity/QoS after nested BeginBurst/EndBurst calls.
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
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

        if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux() || OperatingSystem.IsMacOS())
        {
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

            if (topo.HasMultipleL3Domains && topo.Domains[0].MaxEfficiencyClass == topo.Domains[^1].MaxEfficiencyClass)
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
        var usePhys = shardCount < last.PhysicalCount || (topo.HasMultipleL3Domains && shardCount <= last.PhysicalCount);
        var expectedMask = usePhys ? last.PhysicalMask : last.AllMask;
        if (usePhys && last.ContainsCoreZero && shardCount < last.PhysicalCount && (expectedMask & ~(nuint)1) != 0)
            expectedMask &= ~(nuint)1;

        for (var w = 0; w < shardCount; w++)
        {
            var ok = topo.TryGetPlacement(w, shardCount, pinSingleCore: false, confineToLastL3WhenLogicalFits: false, out var group, out var mask, out var ideal, out var domainTag);
            Assert.True(ok);
            Assert.Equal(last.Group, group);
            Assert.Equal(expectedMask, mask);
            Assert.Equal(1, domainTag);
            Assert.NotEqual((nuint)0, mask & ((nuint)1 << ideal));
            if (shardCount < topo.PhysicalCoreCount && (last.PhysicalMask & ~(nuint)1) != 0)
                Assert.Equal((nuint)0, mask & (nuint)1); // Core 0 excluded whenever spare physical cores exist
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
            var ok = topo.TryGetBalancedBandwidthPlacement(w, workerCount, out _, out var mask, out var ideal, out var domainTag);
            Assert.True(ok);
            Assert.NotEqual((nuint)0, mask);
            Assert.True(domainTag >= 1);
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
    public void SimulatedLinuxDualCcdTopology_ConfinesToLastL3AndBalancesBandwidth()
    {
        // Linux Ryzen 9 5950X layout: physical 0-15, SMT 16-31; CCD0 = 0-7,16-23; CCD1 = 8-15,24-31.
        var l3 = new List<(ushort Group, nuint Mask, uint CacheBytes)>();
        foreach (var (g, m) in CpuTopology.ParseLinuxCpuListByGroup("0-7,16-23"))
            l3.Add((g, m, 32u * 1024 * 1024));
        foreach (var (g, m) in CpuTopology.ParseLinuxCpuListByGroup("8-15,24-31"))
            l3.Add((g, m, 32u * 1024 * 1024));

        var cores = new List<(ushort Group, nuint Mask, byte EfficiencyClass)>();
        for (var p = 0; p < 16; p++)
            cores.Add((0, ((nuint)1 << p) | ((nuint)1 << (p + 16)), 0));

        var topo = CpuTopology.BuildFromDomainsAndCores(l3, cores, supportsAffinity: true);

        Assert.Equal(32, topo.LogicalProcessorCount);
        Assert.Equal(16, topo.PhysicalCoreCount);
        Assert.Equal(2, topo.L3DomainCount);
        Assert.Equal(16, topo.RecommendedDecodeThreads);
        Assert.Equal(32L * 1024 * 1024, topo.LastL3CacheBytes);

        // Last L3 domain (CCD 1) must be preferred and must not contain Core 0.
        Assert.False(topo.Domains[0].ContainsCoreZero);
        Assert.Equal((nuint)0x0000FF00, topo.Domains[0].PhysicalMask);
        Assert.Equal((nuint)0xFF00FF00, topo.Domains[0].AllMask);

        // 8 shards confine to CCD 1 physical cores (no Core 0, no cross-CCD).
        for (var w = 0; w < 8; w++)
        {
            Assert.True(topo.TryGetPlacement(w, 8, pinSingleCore: false, confineToLastL3WhenLogicalFits: false, out _, out var mask, out var ideal));
            Assert.Equal((nuint)0x0000FF00, mask);
            Assert.InRange(ideal, (byte)8, (byte)15);
        }

        // 12 shards with confineToLastL3WhenLogicalFits=true stay inside CCD 1 logical mask (PopCount(0xFF00FF00) == 16 >= 12).
        for (var w = 0; w < 12; w++)
        {
            Assert.True(topo.TryGetPlacement(w, 12, pinSingleCore: false, confineToLastL3WhenLogicalFits: true, out _, out var mask, out _));
            Assert.Equal((nuint)0xFF00FF00, mask);
        }

        // 8-worker balanced bandwidth mode splits 4 on CCD 1 (0x0000FF00) and 4 on CCD 0 minus Core 0 (0x000000FE).
        Assert.True(topo.TryGetBalancedBandwidthPlacement(0, 8, out _, out var m0, out _));
        Assert.True(topo.TryGetBalancedBandwidthPlacement(4, 8, out _, out var m4, out _));
        Assert.Equal((nuint)0x0000FF00, m0);
        Assert.Equal((nuint)0x000000FE, m4);
    }

    [Fact]
    public void SimulatedLinux128ThreadEpyc_MultiGroupParsingAndPhysicalCoreCount()
    {
        // Linux 128-thread split-half layout: physical 0-63 in group 0, SMT 64-127 in group 1; 8 CCDs of 8 physical cores each.
        var l3 = new List<(ushort Group, nuint Mask, uint CacheBytes)>();
        for (var ccd = 0; ccd < 8; ccd++)
        {
            var lo = ccd * 8;
            var hi = lo + 7;
            foreach (var (g, m) in CpuTopology.ParseLinuxCpuListByGroup($"{lo}-{hi},{lo + 64}-{hi + 64}"))
                l3.Add((g, m, 32u * 1024 * 1024));
        }

        var cores = new List<(ushort Group, nuint Mask, byte EfficiencyClass)>();
        var crossBankSmt = new HashSet<int>();
        for (var p = 0; p < 64; p++)
        {
            cores.Add((0, (nuint)1 << p, 0));
            crossBankSmt.Add(p + 64);
        }

        var topo = CpuTopology.BuildFromDomainsAndCores(l3, cores, supportsAffinity: true, crossBankSmtCpus: crossBankSmt);

        Assert.Equal(64, topo.PhysicalCoreCount);
        Assert.Equal(128, topo.LogicalProcessorCount);
        Assert.Equal(8, topo.L3DomainCount);
        Assert.False(topo.Domains[0].ContainsCoreZero);
        Assert.Equal(8, topo.LastL3PhysicalCount);
    }

    [Fact]
    public void SimulatedAppleSiliconAndIntelMacTopologies_SelectCorrectCoresAndClusters()
    {
        // Apple M3 Max: 12 P-cores (3 clusters of 4, 16 MiB L2) + 4 E-cores (4 MiB L2), no SMT.
        var m3Max = CpuTopology.BuildMacTopologyFromSysctl(
            logical: 16, physical: 16, nPerfLevels: 2,
            pPhys: 12, pLog: 12, pL2Bytes: 16u * 1024 * 1024, pCpusPerL2: 4,
            ePhys: 4, eL2Bytes: 4u * 1024 * 1024, l3Bytes: 0, packages: 1);

        Assert.Equal(16, m3Max.LogicalProcessorCount);
        Assert.Equal(16, m3Max.PhysicalCoreCount);
        Assert.Equal(12, m3Max.RecommendedDecodeThreads); // P-cores only, avoiding E-core stragglers
        Assert.Equal(4, m3Max.L3DomainCount); // 3 P-clusters + 1 E-cluster
        Assert.Equal((byte)1, m3Max.Domains[0].MaxEfficiencyClass); // Preferred domain is a P-cluster
        Assert.False(m3Max.Domains[0].ContainsCoreZero);
        Assert.Equal(16L * 1024 * 1024, m3Max.LastL3CacheBytes);

        // Intel Mac: 8 physical / 16 logical (Hyper-Threading), 16 MiB L3.
        var intelMac = CpuTopology.BuildMacTopologyFromSysctl(
            logical: 16, physical: 8, nPerfLevels: 1,
            pPhys: 0, pLog: 0, pL2Bytes: 0, pCpusPerL2: 0,
            ePhys: 0, eL2Bytes: 0, l3Bytes: 16u * 1024 * 1024, packages: 1);

        Assert.Equal(16, intelMac.LogicalProcessorCount);
        Assert.Equal(8, intelMac.PhysicalCoreCount);
        Assert.Equal(8, intelMac.RecommendedDecodeThreads);
        Assert.Equal(1, intelMac.L3DomainCount);
        Assert.Equal(16L * 1024 * 1024, intelMac.LastL3CacheBytes);
    }

    [Fact]
    public void LinuxSysfsCacheSizeAndProcStatParsers_HandleValidAndMalformedInputs()
    {
        Assert.Equal(32u * 1024 * 1024, CpuTopology.ParseLinuxCacheSize("32768K"));
        Assert.Equal(64u * 1024 * 1024, CpuTopology.ParseLinuxCacheSize("64M"));
        Assert.Equal(0u, CpuTopology.ParseLinuxCacheSize(""));

        var sample = Encoding.ASCII.GetBytes("cpu  1000 50 300 8000 200 10 40 5 0 0\ncpu0 500 25 150 4000 100 5 20 2 0 0\n");
        Assert.True(CpuTopology.TryParseLinuxProcStat(sample, out var busy, out var total));
        Assert.Equal(1405UL, busy); // 1000 + 50 + 300 + 10 + 40 + 5
        Assert.Equal(9605UL, total); // busy + 8000 + 200

        Assert.False(CpuTopology.TryParseLinuxProcStat(Encoding.ASCII.GetBytes("intr 12345\n"), out _, out _));
    }

    [Fact]
    public void BeginBurstAndEndBurst_RestoresCallerAffinityIncludingNestedCalls()
    {
        var pool = CpuWorkerPool.Shared;
        var topo = CpuTopology.Current;
        var threads = Math.Min(4, topo.PhysicalCoreCount);

        CpuTopology.GroupAffinity beforeWin = default;
        if (OperatingSystem.IsWindows())
            beforeWin = GetCurrentThreadGroupAffinityWindows();
        ulong* beforeLinux = stackalloc ulong[CpuTopology.LinuxCpuSetWords];
        var hasLinuxBefore = OperatingSystem.IsLinux() && sched_getaffinity(0, (nuint)CpuTopology.LinuxCpuSetBytes, beforeLinux) == 0;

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

        if (OperatingSystem.IsWindows() && beforeWin.Mask != 0)
        {
            var afterWin = GetCurrentThreadGroupAffinityWindows();
            Assert.Equal(beforeWin.Group, afterWin.Group);
            Assert.Equal(beforeWin.Mask, afterWin.Mask);
        }
        if (hasLinuxBefore)
        {
            ulong* afterLinux = stackalloc ulong[CpuTopology.LinuxCpuSetWords];
            Assert.Equal(0, sched_getaffinity(0, (nuint)CpuTopology.LinuxCpuSetBytes, afterLinux));
            for (var i = 0; i < CpuTopology.LinuxCpuSetWords; i++)
                Assert.Equal(beforeLinux[i], afterLinux[i]);
        }
    }

    [Fact]
    public void EngineOptions_DefaultsMatchHardwareTopology()
    {
        var opts = new LlmEngineOptions();
        Assert.Equal(CpuTopology.Current.RecommendedDecodeThreads, opts.DecodeThreads);
        Assert.Equal(CpuTopology.Current.PhysicalCoreCount, opts.BatchThreads);
    }

    [Fact]
    public void HostLoadSampler_RunsCleanlyWithoutErrors()
    {
        var sample = default(CpuTopology.CpuLoadSample);
        var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        CpuTopology.Current.TrySampleSystemAndProcessCpu(ref sample, t0, out _, out _);
        Thread.Sleep(25);
        var ok = CpuTopology.Current.TrySampleSystemAndProcessCpu(ref sample, System.Diagnostics.Stopwatch.GetTimestamp(), out var sysBusy, out var procBusy);
        if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux() || OperatingSystem.IsMacOS())
        {
            Assert.True(ok);
            Assert.InRange(sysBusy, 0.0, CpuTopology.Current.LogicalProcessorCount * 1.05);
            Assert.True(procBusy >= 0.0);
        }
    }

    private static void CountWorker(int tid, int nThreads, void* state) =>
        Interlocked.Increment(ref *(int*)state);

    [DllImport("kernel32.dll")]
    private static extern nint GetCurrentThread();

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetThreadGroupAffinity(nint hThread, in CpuTopology.GroupAffinity groupAffinity, out CpuTopology.GroupAffinity previousGroupAffinity);

    [DllImport("libc", SetLastError = true)]
    private static extern int sched_getaffinity(int pid, nuint cpusetsize, ulong* mask);

    private static CpuTopology.GroupAffinity GetCurrentThreadGroupAffinityWindows()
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
