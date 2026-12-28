// Purpose: discover CPU L3/cluster cache domains, physical cores, SMT siblings, and hybrid efficiency classes across Windows, Linux, and macOS.
// Responsibilities:
// - Windows: query GetLogicalProcessorInformationEx(RelationCache / RelationProcessorCore) + GetProcessAffinityMask, apply SetThreadGroupAffinity / SetThreadIdealProcessorEx, sample GetSystemTimes / GetProcessTimes.
// - Linux: query /sys/devices/system/cpu topology + sched_getaffinity (up to 1024 CPUs), apply/restore sched_setaffinity(0, ...) per thread, sample /proc/stat + clock_gettime(CLOCK_PROCESS_CPUTIME_ID).
// - macOS: query sysctlbyname (Apple Silicon perflevel0/perflevel1 P/E clusters + Intel cache topology), apply/restore pthread_set_qos_class_self_np (P-core scheduling) + Mach THREAD_AFFINITY_POLICY tags, sample host_statistics(HOST_CPU_LOAD_INFO) + clock_gettime(CLOCK_PROCESS_CPUTIME_ID).
// Design intent: confine worker shards to the last L3 domain when it has enough threads (avoiding Core 0 DPCs and cross-CCD Infinity Fabric coherence bouncing), prefer physical/P-cores over SMT/E-cores, balance multi-domain DRAM streaming, and adapt dynamically to live host CPU load with zero hot-path allocations.
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Tedd.LLM.Kernels;

internal sealed unsafe class CpuTopology
{
    public static readonly CpuTopology Current = Detect();

    internal const int LinuxCpuSetWords = 16; // 16 * 64 = 1024 CPUs (standard Linux sizeof(cpu_set_t) == 128 bytes)
    internal const int LinuxCpuSetBytes = LinuxCpuSetWords * sizeof(ulong);

    internal readonly record struct ProcessorSlot(ushort Group, byte Number, nuint BitMask, int L3DomainIndex, byte EfficiencyClass, bool IsSmtSibling, bool IsCoreZero);

    internal readonly record struct L3Domain(int Index, ushort Group, nuint AllMask, nuint PhysicalMask, int LogicalCount, int PhysicalCount, uint CacheSizeBytes, byte MaxEfficiencyClass, bool ContainsCoreZero);

    /// <summary>Opaque per-thread saved affinity / QoS state restored by <see cref="RestoreCurrentThreadAffinity"/>.</summary>
    internal struct ThreadAffinityState
    {
        public GroupAffinity Windows;
        public fixed ulong LinuxMask[LinuxCpuSetWords];
        public uint MacQosClass;
        public int MacRelativePriority;
        public byte Kind; // 0 = None, 1 = Windows, 2 = Linux, 3 = macOS

        public readonly bool HasSavedState => Kind != 0;
    }

    /// <summary>Previous sample counters for allocation-free cross-platform CPU load monitoring.</summary>
    internal struct CpuLoadSample
    {
        public long Timestamp;
        public long WinSysBusy100ns;
        public long WinProcCpu100ns;
        public ulong UnixSysBusyTicks;
        public ulong UnixSysTotalTicks;
        public long UnixProcCpuNs;
    }

    public int LogicalProcessorCount { get; }
    public int PhysicalCoreCount { get; }
    public int L3DomainCount => _domains.Length;
    public bool HasMultipleL3Domains => _domains.Length > 1;
    public bool SupportsAffinity { get; }
    public int LastL3LogicalCount => _domains.Length > 0 ? _domains[0].LogicalCount : LogicalProcessorCount;
    public int LastL3PhysicalCount => _domains.Length > 0 ? _domains[0].PhysicalCount : PhysicalCoreCount;
    public long LastL3CacheBytes => _domains.Length > 0 ? _domains[0].CacheSizeBytes : 0;

    /// <summary>
    /// Recommended thread count for DRAM-bandwidth-bound single-token decode:
    /// prefers max-efficiency P-cores on hybrid CPUs (Apple Silicon M-series, Intel P+E, ARM big.LITTLE) to avoid E-core stragglers,
    /// and all physical cores on uniform CPUs.
    /// </summary>
    public int RecommendedDecodeThreads { get; }

    // Domains ordered by preference: highest efficiency class first, non-Core-0 before Core-0, last L3 domain first.
    private readonly L3Domain[] _domains;

    // Physical cores per domain (same domain order as _domains; Core 0 last within its domain).
    private readonly ProcessorSlot[][] _domainPhysicalCores;

    // Physical cores ordered by preferred L3 domain, excluding Core 0 until the very end of the physical list.
    private readonly ProcessorSlot[] _physicalOrder;

    // All logical processors: all physical cores first, then SMT siblings in the same preferred L3 domain order.
    private readonly ProcessorSlot[] _logicalOrder;

    // All logical processors within the preferred (last) L3 domain: physical cores first, then its SMT siblings.
    private readonly ProcessorSlot[] _lastL3Order;

    // Cached initial process affinity mask on Linux (for ResetCurrentThreadPlacement across >64 CPUs).
    private readonly ulong[] _linuxProcessMask;

    public IReadOnlyList<L3Domain> Domains => _domains;

    private CpuTopology(
        int logicalCount,
        int physicalCount,
        bool supportsAffinity,
        L3Domain[] domains,
        ProcessorSlot[][] domainPhysicalCores,
        ProcessorSlot[] physicalOrder,
        ProcessorSlot[] logicalOrder,
        ProcessorSlot[] lastL3Order,
        ulong[] linuxProcessMask = null)
    {
        LogicalProcessorCount = Math.Max(1, logicalCount);
        PhysicalCoreCount = Math.Max(1, physicalCount);
        SupportsAffinity = supportsAffinity;
        _domains = domains;
        _domainPhysicalCores = domainPhysicalCores;
        _physicalOrder = physicalOrder;
        _logicalOrder = logicalOrder;
        _lastL3Order = lastL3Order;
        _linuxProcessMask = linuxProcessMask;
        RecommendedDecodeThreads = ComputeRecommendedDecodeThreads(PhysicalCoreCount, physicalOrder);
    }

    private static int ComputeRecommendedDecodeThreads(int physicalCount, ProcessorSlot[] physicalOrder)
    {
        if (physicalCount <= 4) return physicalCount;
        var pCores = physicalCount;
        if (physicalOrder.Length > 0)
        {
            byte maxEff = 0;
            foreach (var p in physicalOrder)
                if (p.EfficiencyClass > maxEff) maxEff = p.EfficiencyClass;
            var count = 0;
            foreach (var p in physicalOrder)
                if (p.EfficiencyClass == maxEff) count++;
            if (count > 0) pCores = count;
        }

        // On hybrid CPUs (Apple Silicon P+E, Intel P+E, ARM big.LITTLE), prefer max-efficiency P-cores for decode to avoid E-core stragglers.
        // On uniform CPUs (including dual-CCD Ryzen), all physical cores maximize both DRAM bandwidth and Q6_K LM-head throughput.
        return Math.Clamp(pCores, 1, physicalCount);
    }

    /// <summary>
    /// Resolve the target affinity mask, group, ideal processor, and cache domain tag for a worker in a dispatch of <paramref name="workerCount"/> threads.
    /// <paramref name="confineToLastL3WhenLogicalFits"/> confines all workers to the last L3 domain whenever <c>BitOperations.PopCount(mask) &gt;= workerCount</c>;
    /// otherwise, workers stay in the last L3 domain while physical cores suffice and spread across physical cores of all L3 domains before using SMT siblings.
    /// </summary>
    public bool TryGetPlacement(
        int workerIndex,
        int workerCount,
        bool pinSingleCore,
        bool confineToLastL3WhenLogicalFits,
        out ushort group,
        out nuint affinityMask,
        out byte idealProcessor,
        bool allowSmt = false) =>
        TryGetPlacement(workerIndex, workerCount, pinSingleCore, confineToLastL3WhenLogicalFits, out group, out affinityMask, out idealProcessor, out _, allowSmt);

    public bool TryGetPlacement(
        int workerIndex,
        int workerCount,
        bool pinSingleCore,
        bool confineToLastL3WhenLogicalFits,
        out ushort group,
        out nuint affinityMask,
        out byte idealProcessor,
        out int domainTag,
        bool allowSmt = false)
    {
        group = 0;
        affinityMask = 0;
        idealProcessor = 0;
        domainTag = 0;
        if (!SupportsAffinity || _domains.Length == 0 || _logicalOrder.Length == 0)
            return false;

        var lastDomain = _domains[0];
        var useLastL3Only = confineToLastL3WhenLogicalFits
            ? lastDomain.LogicalCount >= workerCount
            : lastDomain.PhysicalCount >= workerCount;

        ProcessorSlot slot;
        nuint domainMask;
        int domIndex;
        if (useLastL3Only && _lastL3Order.Length > 0)
        {
            slot = _lastL3Order[(int)((uint)workerIndex % (uint)_lastL3Order.Length)];
            domIndex = 0;
            // On a single-L3 machine requesting all physical cores (zero slack), use AllMask + physical IdealProcessor hints;
            // otherwise restrict to physical cores and exclude Core 0 whenever spare physical cores exist.
            var usePhys = !allowSmt && lastDomain.PhysicalMask != 0 &&
                (workerCount < lastDomain.PhysicalCount || (_domains.Length > 1 && workerCount <= lastDomain.PhysicalCount));
            var mask = usePhys ? lastDomain.PhysicalMask : lastDomain.AllMask;
            if (usePhys && lastDomain.ContainsCoreZero && workerCount < lastDomain.PhysicalCount && (mask & ~(nuint)1) != 0)
                mask &= ~(nuint)1;
            domainMask = mask;
        }
        else
        {
            slot = _logicalOrder[(int)((uint)workerIndex % (uint)_logicalOrder.Length)];
            domIndex = slot.L3DomainIndex;
            var dom = _domains[domIndex];
            // Keep domain-level physical-core masks when spare physical cores exist; when requesting all physical cores (zero slack),
            // use the L3 domain's AllMask with physical IdealProcessor hints so OS/background interrupts can spill onto an idle intra-CCD sibling instead of stalling barriers.
            if (!allowSmt && workerCount < _physicalOrder.Length && dom.PhysicalMask != 0)
            {
                // Avoid Core 0 inside Domain 0 when we have more physical cores than needed.
                var mask = dom.PhysicalMask;
                if (dom.ContainsCoreZero && (mask & ~(nuint)1) != 0)
                    mask &= ~(nuint)1;
                domainMask = mask;
            }
            else
            {
                domainMask = dom.AllMask;
            }
        }

        group = slot.Group;
        idealProcessor = slot.Number;
        affinityMask = pinSingleCore ? slot.BitMask : domainMask;
        domainTag = domIndex + 1;
        return affinityMask != 0;
    }

    /// <summary>
    /// Resolve placement balanced evenly across all L3 domains (for DRAM-bandwidth-bound streaming exceeding single-CCD memory link bandwidth).
    /// Workers are assigned contiguously by domain (0..k-1 in last L3, k..n-1 in next L3, Core 0 excluded unless all physical cores are needed)
    /// so UnitClaims home ranges remain L3-local while saturating all memory links.
    /// </summary>
    public bool TryGetBalancedBandwidthPlacement(
        int workerIndex,
        int workerCount,
        out ushort group,
        out nuint affinityMask,
        out byte idealProcessor,
        bool allowSmt = false) =>
        TryGetBalancedBandwidthPlacement(workerIndex, workerCount, out group, out affinityMask, out idealProcessor, out _, allowSmt);

    public bool TryGetBalancedBandwidthPlacement(
        int workerIndex,
        int workerCount,
        out ushort group,
        out nuint affinityMask,
        out byte idealProcessor,
        out int domainTag,
        bool allowSmt = false)
    {
        group = 0;
        affinityMask = 0;
        idealProcessor = 0;
        domainTag = 0;
        if (!SupportsAffinity || _domains.Length == 0 || _logicalOrder.Length == 0)
            return false;

        if (_domains.Length == 1 || workerCount <= 2 || workerCount > _physicalOrder.Length)
            return TryGetPlacement(workerIndex, workerCount, pinSingleCore: false, confineToLastL3WhenLogicalFits: false, out group, out affinityMask, out idealProcessor, out domainTag, allowSmt);

        // Assign contiguous slices of workers to each L3 domain so work-stealing stays intra-CCD first.
        var domCount = _domains.Length;
        var wi = (int)((uint)workerIndex % (uint)workerCount);
        var domIdx = Math.Clamp((int)((long)wi * domCount / workerCount), 0, domCount - 1);
        var domStart = (int)(((long)domIdx * workerCount + domCount - 1) / domCount);
        var localIdx = Math.Max(0, wi - domStart);
        var dom = _domains[domIdx];
        var domCores = _domainPhysicalCores[domIdx];
        if (domCores.Length == 0)
            return TryGetPlacement(workerIndex, workerCount, pinSingleCore: false, confineToLastL3WhenLogicalFits: false, out group, out affinityMask, out idealProcessor, out domainTag, allowSmt);

        var slot = domCores[localIdx % domCores.Length];
        // When requesting fewer than all physical cores, restrict to physical cores (excluding Core 0) because spare cores absorb OS interrupts.
        // When requesting all physical cores (zero slack), use the L3 domain's AllMask + physical IdealProcessor hint so barriers never stall on OS preemption.
        var usePhysOnly = !allowSmt && workerCount < _physicalOrder.Length && dom.PhysicalMask != 0;
        var mask = usePhysOnly ? dom.PhysicalMask : dom.AllMask;
        if (usePhysOnly && dom.ContainsCoreZero && (mask & ~(nuint)1) != 0)
            mask &= ~(nuint)1;

        group = dom.Group;
        affinityMask = mask;
        idealProcessor = slot.Number;
        domainTag = domIdx + 1;
        return affinityMask != 0;
    }

    /// <summary>Return the union mask of all allowed physical cores (or all logical cores if SMT is needed) in the primary group for relaxed/under-load mode.</summary>
    public bool TryGetRelaxedMask(int workerCount, out ushort group, out nuint affinityMask)
    {
        group = 0;
        affinityMask = 0;
        if (!SupportsAffinity || _domains.Length == 0) return false;
        nuint phys = 0, all = 0;
        ushort g = _domains[0].Group;
        foreach (var d in _domains)
        {
            if (d.Group != g) continue;
            phys |= d.PhysicalMask;
            all |= d.AllMask;
        }
        group = g;
        affinityMask = workerCount <= BitOperations.PopCount(phys) && phys != 0 ? phys : all;
        return affinityMask != 0;
    }

    /// <summary>
    /// Apply thread affinity / ideal processor / QoS class on the current thread across Windows, Linux, and macOS.
    /// Returns true if a placement hint or affinity mask was applied.
    /// </summary>
    public static bool ApplyCurrentThreadPlacement(
        ushort group,
        nuint mask,
        byte idealProcessor,
        bool setAffinityMask,
        out ThreadAffinityState previousState,
        int domainTag = 0)
    {
        previousState = default;
        if (OperatingSystem.IsWindows())
        {
            var thread = GetCurrentThread();
            if (setAffinityMask && mask != 0)
            {
                var target = new GroupAffinity { Mask = mask, Group = group };
                if (!SetThreadGroupAffinity(thread, in target, out var prevWin))
                    return false;
                previousState.Windows = prevWin;
                previousState.Kind = 1;
            }
            var ideal = new ProcessorNumber { Group = group, Number = idealProcessor, Reserved = 0 };
            SetThreadIdealProcessorEx(thread, in ideal, out _);
            return true;
        }

        if (OperatingSystem.IsLinux())
        {
            if (!setAffinityMask || mask == 0 || group >= LinuxCpuSetWords)
                return false;

            ulong* prevBuf = stackalloc ulong[LinuxCpuSetWords];
            if (sched_getaffinity(0, (nuint)LinuxCpuSetBytes, prevBuf) != 0)
                return false;

            ulong* targetBuf = stackalloc ulong[LinuxCpuSetWords];
            new Span<ulong>(targetBuf, LinuxCpuSetWords).Clear();
            targetBuf[group] = (ulong)mask;
            if (sched_setaffinity(0, (nuint)LinuxCpuSetBytes, targetBuf) != 0)
                return false;

            fixed (ulong* dst = previousState.LinuxMask)
                new ReadOnlySpan<ulong>(prevBuf, LinuxCpuSetWords).CopyTo(new Span<ulong>(dst, LinuxCpuSetWords));
            previousState.Kind = 2;
            return true;
        }

        if (OperatingSystem.IsMacOS())
        {
            var self = pthread_self();
            if (pthread_get_qos_class_np(self, out var prevQos, out var prevPrio) == 0)
            {
                previousState.MacQosClass = prevQos;
                previousState.MacRelativePriority = prevPrio;
                previousState.Kind = 3;
            }
            // Schedule inference threads at USER_INTERACTIVE QoS so XNU places them on Apple Silicon P-cores.
            var applied = pthread_set_qos_class_self_np(MacQosUserInteractive, 0) == 0;
            if (domainTag > 0)
            {
                // Hint Intel Mac XNU scheduler to co-locate threads sharing an L3 cache domain; safely ignored (KERN_NOT_SUPPORTED) on Apple Silicon.
                var machThread = pthread_mach_thread_np(self);
                if (machThread != 0)
                {
                    var tag = domainTag;
                    _ = thread_policy_set(machThread, MacThreadAffinityPolicy, &tag, 1);
                }
            }
            return applied;
        }

        return false;
    }

    /// <summary>Restore the current thread's affinity / QoS state captured by <see cref="ApplyCurrentThreadPlacement"/>.</summary>
    public static void RestoreCurrentThreadAffinity(in ThreadAffinityState previousState)
    {
        if (previousState.Kind == 1 && OperatingSystem.IsWindows())
        {
            if (previousState.Windows.Mask != 0)
                SetThreadGroupAffinity(GetCurrentThread(), in previousState.Windows, out _);
            return;
        }

        if (previousState.Kind == 2 && OperatingSystem.IsLinux())
        {
            fixed (ulong* prev = previousState.LinuxMask)
                _ = sched_setaffinity(0, (nuint)LinuxCpuSetBytes, prev);
            return;
        }

        if (previousState.Kind == 3 && OperatingSystem.IsMacOS())
        {
            if (previousState.MacQosClass != 0)
                _ = pthread_set_qos_class_self_np(previousState.MacQosClass, previousState.MacRelativePriority);
            var machThread = pthread_mach_thread_np(pthread_self());
            if (machThread != 0)
            {
                var nullTag = 0;
                _ = thread_policy_set(machThread, MacThreadAffinityPolicy, &nullTag, 1);
            }
        }
    }

    /// <summary>Reset a worker thread back to default OS scheduling (full process affinity mask on Windows/Linux, default QoS &amp; null affinity tag on macOS).</summary>
    public void ResetCurrentThreadPlacement(int workerId)
    {
        if (OperatingSystem.IsWindows())
        {
            if (TryGetRelaxedMask(LogicalProcessorCount, out var g, out var allMask))
                ApplyCurrentThreadPlacement(g, allMask, (byte)(workerId % LogicalProcessorCount), setAffinityMask: true, out _);
            return;
        }

        if (OperatingSystem.IsLinux())
        {
            if (_linuxProcessMask is { Length: LinuxCpuSetWords })
            {
                fixed (ulong* p = _linuxProcessMask)
                    _ = sched_setaffinity(0, (nuint)LinuxCpuSetBytes, p);
            }
            else if (TryGetRelaxedMask(LogicalProcessorCount, out var g, out var allMask) && g < LinuxCpuSetWords)
            {
                ulong* buf = stackalloc ulong[LinuxCpuSetWords];
                new Span<ulong>(buf, LinuxCpuSetWords).Clear();
                buf[g] = (ulong)allMask;
                _ = sched_setaffinity(0, (nuint)LinuxCpuSetBytes, buf);
            }
            return;
        }

        if (OperatingSystem.IsMacOS())
        {
            _ = pthread_set_qos_class_self_np(MacQosDefault, 0);
            var machThread = pthread_mach_thread_np(pthread_self());
            if (machThread != 0)
            {
                var nullTag = 0;
                _ = thread_policy_set(machThread, MacThreadAffinityPolicy, &nullTag, 1);
            }
        }
    }

    /// <summary>
    /// Sample total host busy cores and current-process busy cores since <paramref name="prev"/> with zero heap allocations.
    /// Returns true once a valid delta window (10 ms .. 2 s) has elapsed; updates <paramref name="prev"/> on every successful OS read.
    /// </summary>
    public bool TrySampleSystemAndProcessCpu(ref CpuLoadSample prev, long nowTimestamp, out double sysBusyCores, out double procBusyCores)
    {
        sysBusyCores = 0.0;
        procBusyCores = 0.0;

        if (OperatingSystem.IsWindows())
        {
            if (!GetSystemTimes(out var sysIdle, out var sysKernel, out var sysUser) ||
                !GetProcessTimes(GetCurrentProcess(), out _, out _, out var procKernel, out var procUser))
                return false;

            var sysBusy = (sysKernel - sysIdle) + sysUser;
            var procCpu = procKernel + procUser;
            var valid = false;
            if (prev.Timestamp != 0)
            {
                var wallSec = (double)(nowTimestamp - prev.Timestamp) / Stopwatch.Frequency;
                if (wallSec is > 0.01 and < 2.0)
                {
                    sysBusyCores = Math.Max(0.0, (sysBusy - prev.WinSysBusy100ns) / 1e7 / wallSec);
                    procBusyCores = Math.Max(0.0, (procCpu - prev.WinProcCpu100ns) / 1e7 / wallSec);
                    valid = true;
                }
            }
            prev.WinSysBusy100ns = sysBusy;
            prev.WinProcCpu100ns = procCpu;
            prev.Timestamp = nowTimestamp;
            return valid;
        }

        if (OperatingSystem.IsLinux())
        {
            if (!TryReadLinuxProcStat(out var busyTicks, out var totalTicks) ||
                clock_gettime_linux(LinuxClockProcessCpuTimeId, out var ts) != 0)
                return false;

            var procNs = (long)ts.Sec * 1_000_000_000L + (long)ts.Nsec;
            var valid = false;
            if (prev.Timestamp != 0)
            {
                var wallSec = (double)(nowTimestamp - prev.Timestamp) / Stopwatch.Frequency;
                if (wallSec is > 0.01 and < 2.0 && totalTicks > prev.UnixSysTotalTicks && busyTicks >= prev.UnixSysBusyTicks)
                {
                    var dBusy = busyTicks - prev.UnixSysBusyTicks;
                    var dTotal = totalTicks - prev.UnixSysTotalTicks;
                    sysBusyCores = Math.Clamp((double)dBusy / dTotal * LogicalProcessorCount, 0.0, LogicalProcessorCount);
                    procBusyCores = Math.Max(0.0, (procNs - prev.UnixProcCpuNs) / 1e9 / wallSec);
                    valid = true;
                }
            }
            prev.UnixSysBusyTicks = busyTicks;
            prev.UnixSysTotalTicks = totalTicks;
            prev.UnixProcCpuNs = procNs;
            prev.Timestamp = nowTimestamp;
            return valid;
        }

        if (OperatingSystem.IsMacOS())
        {
            if (!TryReadMacHostCpuTicks(out var busyTicks, out var totalTicks) ||
                clock_gettime_macos(MacClockProcessCpuTimeId, out var ts) != 0)
                return false;

            var procNs = (long)ts.Sec * 1_000_000_000L + (long)ts.Nsec;
            var valid = false;
            if (prev.Timestamp != 0)
            {
                var wallSec = (double)(nowTimestamp - prev.Timestamp) / Stopwatch.Frequency;
                if (wallSec is > 0.01 and < 2.0 && totalTicks > prev.UnixSysTotalTicks && busyTicks >= prev.UnixSysBusyTicks)
                {
                    var dBusy = busyTicks - prev.UnixSysBusyTicks;
                    var dTotal = totalTicks - prev.UnixSysTotalTicks;
                    sysBusyCores = Math.Clamp((double)dBusy / dTotal * LogicalProcessorCount, 0.0, LogicalProcessorCount);
                    procBusyCores = Math.Max(0.0, (procNs - prev.UnixProcCpuNs) / 1e9 / wallSec);
                    valid = true;
                }
            }
            prev.UnixSysBusyTicks = busyTicks;
            prev.UnixSysTotalTicks = totalTicks;
            prev.UnixProcCpuNs = procNs;
            prev.Timestamp = nowTimestamp;
            return valid;
        }

        return false;
    }

    // =========================================================================
    // Platform Topology Detection
    // =========================================================================

    private static CpuTopology Detect()
    {
        try
        {
            if (OperatingSystem.IsWindows())
                return DetectWindows();
            if (OperatingSystem.IsLinux())
                return DetectLinux();
            if (OperatingSystem.IsMacOS())
                return DetectMacOS();
        }
        catch
        {
            // Fall back safely on restricted environments or older OS builds.
        }
        var logical = Math.Max(1, Environment.ProcessorCount);
        var defaultPhys = RuntimeInformation.ProcessArchitecture is Architecture.Arm64 or Architecture.Arm ? logical : Math.Max(1, logical / 2);
        return new CpuTopology(logical, defaultPhys, false, [], [], [], [], []);
    }

    private static CpuTopology DetectLinux()
    {
        var logicalEnv = Math.Max(1, Environment.ProcessorCount);

        // Query active process CPU mask (respects taskset, Docker --cpuset-cpus, cgroups, and >64-CPU EPYC servers).
        var procMask = new ulong[LinuxCpuSetWords];
        var supportsAffinity = false;
        fixed (ulong* p = procMask)
        {
            if (sched_getaffinity(0, (nuint)LinuxCpuSetBytes, p) == 0)
            {
                for (var w = 0; w < LinuxCpuSetWords; w++)
                    if (procMask[w] != 0) { supportsAffinity = true; break; }
            }
        }
        if (!supportsAffinity)
        {
            var limit = Math.Min(logicalEnv, LinuxCpuSetWords * 64);
            for (var c = 0; c < limit; c++)
                procMask[c >> 6] |= 1UL << (c & 63);
        }

        const string cpuRoot = "/sys/devices/system/cpu";
        if (!Directory.Exists(cpuRoot))
        {
            var fallbackCores = new List<(ushort Group, nuint Mask, byte EfficiencyClass)>();
            for (var w = 0; w < LinuxCpuSetWords; w++)
            {
                var bits = procMask[w];
                while (bits != 0)
                {
                    var b = BitOperations.TrailingZeroCount(bits);
                    fallbackCores.Add(((ushort)w, (nuint)1 << b, 0));
                    bits &= bits - 1;
                }
            }
            return BuildFromDomainsAndCores([], fallbackCores, supportsAffinity, supportsAffinity ? procMask : null);
        }

        // Collect all allowed online CPUs and their capacity / max frequency for hybrid P+E classification.
        var allowedCpus = new List<int>();
        for (var w = 0; w < LinuxCpuSetWords; w++)
        {
            var bits = procMask[w];
            while (bits != 0)
            {
                var b = BitOperations.TrailingZeroCount(bits);
                allowedCpus.Add((w << 6) + b);
                bits &= bits - 1;
            }
        }
        if (allowedCpus.Count == 0)
            return new CpuTopology(logicalEnv, Math.Max(1, logicalEnv / 2), false, [], [], [], [], []);

        // Detect hybrid efficiency classes via cpu_capacity (ARM64) or cpufreq/cpuinfo_max_freq (Intel hybrid).
        var rawCapacity = new long[allowedCpus.Count];
        long maxCap = 0, minCap = long.MaxValue;
        for (var i = 0; i < allowedCpus.Count; i++)
        {
            var cpu = allowedCpus[i];
            long cap = ReadLinuxInt64($"{cpuRoot}/cpu{cpu}/cpu_capacity");
            if (cap <= 0) cap = ReadLinuxInt64($"{cpuRoot}/cpu{cpu}/cpufreq/cpuinfo_max_freq");
            rawCapacity[i] = cap;
            if (cap > 0)
            {
                if (cap > maxCap) maxCap = cap;
                if (cap < minCap) minCap = cap;
            }
        }
        var isHybrid = maxCap > 0 && minCap < long.MaxValue && maxCap * 100 >= minCap * 115; // >= 15% capacity/freq gap
        var capThreshold = minCap + (maxCap - minCap) / 2;
        var cpuEff = new Dictionary<int, byte>(allowedCpus.Count);
        for (var i = 0; i < allowedCpus.Count; i++)
            cpuEff[allowedCpus[i]] = isHybrid && rawCapacity[i] >= capThreshold ? (byte)1 : (byte)0;

        // Discover physical core sibling groups and L3 cache domains across all 64-CPU banks.
        var seenCoreKeys = new HashSet<string>(StringComparer.Ordinal);
        var coreLists = new List<List<int>>();
        var seenL3Keys = new HashSet<string>(StringComparer.Ordinal);
        var l3Masks = new List<(ushort Group, nuint Mask, uint CacheBytes)>();

        foreach (var cpu in allowedCpus)
        {
            var sibPath = $"{cpuRoot}/cpu{cpu}/topology/thread_siblings_list";
            if (!File.Exists(sibPath))
                sibPath = $"{cpuRoot}/cpu{cpu}/topology/core_cpus_list";
            if (File.Exists(sibPath))
            {
                var text = File.ReadAllText(sibPath).Trim();
                if (seenCoreKeys.Add(text))
                {
                    var list = ParseLinuxCpuListToIndices(text, procMask);
                    if (list.Count > 0) coreLists.Add(list);
                }
            }
            else
            {
                var key = cpu.ToString();
                if (seenCoreKeys.Add(key))
                    coreLists.Add([cpu]);
            }

            var cacheDir = $"{cpuRoot}/cpu{cpu}/cache";
            if (!Directory.Exists(cacheDir)) continue;
            foreach (var idxDir in Directory.EnumerateDirectories(cacheDir, "index*"))
            {
                var levelPath = Path.Combine(idxDir, "level");
                var listPath = Path.Combine(idxDir, "shared_cpu_list");
                if (!File.Exists(levelPath) || !File.Exists(listPath)) continue;
                if (File.ReadAllText(levelPath).Trim() != "3") continue;
                var typePath = Path.Combine(idxDir, "type");
                if (File.Exists(typePath))
                {
                    var cacheType = File.ReadAllText(typePath).Trim();
                    if (string.Equals(cacheType, "Instruction", StringComparison.OrdinalIgnoreCase))
                        continue;
                }
                var list = File.ReadAllText(listPath).Trim();
                if (seenL3Keys.Add(list))
                {
                    uint sizeBytes = 0;
                    var sizePath = Path.Combine(idxDir, "size");
                    if (File.Exists(sizePath))
                        sizeBytes = ParseLinuxCacheSize(File.ReadAllText(sizePath).Trim());
                    foreach (var (grp, m) in ParseLinuxCpuListByGroup(list, procMask))
                        if (m != 0) l3Masks.Add((grp, m, sizeBytes));
                }
            }
        }

        // Convert sibling lists into per-group core descriptors.
        // Note: on >64-CPU split-half Linux (e.g. physical 0-63 in group 0, SMT 64-127 in group 1),
        // split cross-bank siblings so group 0 carries physical cores and group 1 carries SMT siblings cleanly.
        var cores = new List<(ushort Group, nuint Mask, byte EfficiencyClass)>();
        var crossBankSmt = new HashSet<int>();
        foreach (var sibs in coreLists)
        {
            sibs.Sort();
            var primaryGroup = (ushort)(sibs[0] >> 6);
            nuint primaryMask = 0;
            var eff = cpuEff.GetValueOrDefault(sibs[0]);
            foreach (var c in sibs)
            {
                if ((ushort)(c >> 6) == primaryGroup)
                    primaryMask |= (nuint)1 << (c & 63);
                else
                    crossBankSmt.Add(c);
            }
            if (primaryMask != 0)
                cores.Add((primaryGroup, primaryMask, eff));
        }

        return BuildFromDomainsAndCores(l3Masks, cores, supportsAffinity, supportsAffinity ? procMask : null, crossBankSmt);
    }

    private static CpuTopology DetectMacOS()
    {
        var logical = ReadMacSysctlInt32("hw.logicalcpu\0"u8);
        if (logical <= 0) logical = ReadMacSysctlInt32("hw.ncpu\0"u8);
        if (logical <= 0) logical = Math.Max(1, Environment.ProcessorCount);

        var physical = ReadMacSysctlInt32("hw.physicalcpu\0"u8);
        if (physical <= 0)
            physical = RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? logical : Math.Max(1, logical / 2);

        var nPerfLevels = ReadMacSysctlInt32("hw.nperflevels\0"u8);
        var pPhys = nPerfLevels >= 2 ? ReadMacSysctlInt32("hw.perflevel0.physicalcpu\0"u8) : 0;
        var pLog = nPerfLevels >= 2 ? ReadMacSysctlInt32("hw.perflevel0.logicalcpu\0"u8) : 0;
        var pL2 = nPerfLevels >= 2 ? (uint)Math.Clamp(ReadMacSysctlInt64("hw.perflevel0.l2cachesize\0"u8), 0, uint.MaxValue) : 0u;
        var pCpusPerL2 = nPerfLevels >= 2 ? ReadMacSysctlInt32("hw.perflevel0.cpusperl2\0"u8) : 0;
        var ePhys = nPerfLevels >= 2 ? ReadMacSysctlInt32("hw.perflevel1.physicalcpu\0"u8) : 0;
        var eL2 = nPerfLevels >= 2 ? (uint)Math.Clamp(ReadMacSysctlInt64("hw.perflevel1.l2cachesize\0"u8), 0, uint.MaxValue) : 0u;
        var l3Bytes = (uint)Math.Clamp(ReadMacSysctlInt64("hw.l3cachesize\0"u8), 0, uint.MaxValue);
        var packages = Math.Max(1, ReadMacSysctlInt32("hw.packages\0"u8));

        return BuildMacTopologyFromSysctl(logical, physical, nPerfLevels, pPhys, pLog, pL2, pCpusPerL2, ePhys, eL2, l3Bytes, packages);
    }

    internal static CpuTopology BuildMacTopologyFromSysctl(
        int logical,
        int physical,
        int nPerfLevels,
        int pPhys,
        int pLog,
        uint pL2Bytes,
        int pCpusPerL2,
        int ePhys,
        uint eL2Bytes,
        uint l3Bytes,
        int packages)
    {
        logical = Math.Max(1, logical);
        physical = Math.Clamp(physical, 1, logical);
        var cappedLogical = Math.Min(logical, 64);

        var cores = new List<(ushort Group, nuint Mask, byte EfficiencyClass)>();
        var l3Masks = new List<(ushort Group, nuint Mask, uint CacheBytes)>();

        if (nPerfLevels >= 2 && pPhys > 0)
        {
            // Apple Silicon (M1/M2/M3/M4): P-cores (perflevel0, EfficiencyClass=1) + E-cores (perflevel1, EfficiencyClass=0), no SMT.
            var totalP = Math.Min(pPhys, cappedLogical);
            var totalE = Math.Min(Math.Max(0, ePhys > 0 ? ePhys : physical - totalP), Math.Max(0, cappedLogical - totalP));
            var cpu = 0;

            // Place E-cores starting at logical index 0 (Core 0) and P-cores after them, matching Apple Silicon convention
            // so preferred last domains naturally hold P-cores and exclude Core 0.
            if (totalE > 0)
            {
                nuint eMask = 0;
                for (var i = 0; i < totalE && cpu < 64; i++, cpu++)
                {
                    var bit = (nuint)1 << cpu;
                    cores.Add((0, bit, 0));
                    eMask |= bit;
                }
                if (eMask != 0)
                    l3Masks.Add((0, eMask, eL2Bytes > 0 ? eL2Bytes : l3Bytes));
            }

            var clusterSize = pCpusPerL2 > 0 ? pCpusPerL2 : totalP;
            var remP = totalP;
            while (remP > 0 && cpu < 64)
            {
                var n = Math.Min(clusterSize, remP);
                nuint pMask = 0;
                for (var i = 0; i < n && cpu < 64; i++, cpu++)
                {
                    var bit = (nuint)1 << cpu;
                    cores.Add((0, bit, 1));
                    pMask |= bit;
                }
                if (pMask != 0)
                    l3Masks.Add((0, pMask, l3Bytes > 0 ? l3Bytes : pL2Bytes));
                remP -= n;
            }
        }
        else
        {
            // Intel Mac / single-perflevel macOS: physical cores with optional 2-way Hyper-Threading.
            var smtFactor = Math.Max(1, cappedLogical / Math.Max(1, physical));
            var physCapped = Math.Min(physical, cappedLogical);
            for (var c = 0; c < physCapped; c++)
            {
                nuint m = (nuint)1 << (c * smtFactor);
                for (var s = 1; s < smtFactor && c * smtFactor + s < cappedLogical; s++)
                    m |= (nuint)1 << (c * smtFactor + s);
                cores.Add((0, m, 0));
            }
            var pkgCount = Math.Clamp(packages, 1, Math.Max(1, physCapped));
            var perPkg = (cappedLogical + pkgCount - 1) / pkgCount;
            for (var pkg = 0; pkg < pkgCount; pkg++)
            {
                var start = pkg * perPkg;
                var end = Math.Min(cappedLogical, start + perPkg);
                nuint m = 0;
                for (var c = start; c < end; c++) m |= (nuint)1 << c;
                if (m != 0) l3Masks.Add((0, m, l3Bytes));
            }
        }

        return BuildFromDomainsAndCores(l3Masks, cores, supportsAffinity: true);
    }

    private static CpuTopology DetectWindows()
    {
        // Query active process affinity mask (Group 0) so we never target disallowed CPUs (e.g. job objects / affinity overrides).
        var procMask = nuint.MaxValue;
        if (GetProcessAffinityMask(GetCurrentProcess(), out var pMask, out _))
            procMask = pMask;

        var l3Masks = QueryL3CacheDomainsWindows(procMask);
        var cores = QueryProcessorCoresWindows(procMask);
        return BuildFromDomainsAndCores(l3Masks, cores, supportsAffinity: true);
    }

    /// <summary>
    /// Shared topology builder used by Windows, Linux, macOS, and cross-platform unit tests.
    /// Orders L3 domains by efficiency class descending, non-Core-0 first, and highest original domain index (last L3 domain) first.
    /// </summary>
    internal static CpuTopology BuildFromDomainsAndCores(
        List<(ushort Group, nuint Mask, uint CacheBytes)> l3Masks,
        List<(ushort Group, nuint Mask, byte EfficiencyClass)> cores,
        bool supportsAffinity,
        ulong[] linuxProcessMask = null,
        HashSet<int> crossBankSmtCpus = null)
    {
        if (cores.Count == 0)
        {
            var logical = Math.Max(1, Environment.ProcessorCount);
            return new CpuTopology(logical, Math.Max(1, logical / 2), false, [], [], [], [], [], linuxProcessMask);
        }

        // If L3 cache query returned nothing (e.g. VM hiding cache topology), synthesize one domain per group.
        if (l3Masks.Count == 0)
        {
            var byGroup = new Dictionary<ushort, nuint>();
            foreach (var c in cores)
            {
                byGroup.TryGetValue(c.Group, out var m);
                byGroup[c.Group] = m | c.Mask;
            }
            foreach (var kv in byGroup.OrderBy(k => k.Key))
                l3Masks.Add((kv.Key, kv.Value, 0u));
        }

        var rawDomains = new List<(int OrigIndex, ushort Group, nuint AllMask, nuint PhysMask, uint CacheBytes, byte MaxEff, bool HasCore0, List<(byte PhysNum, List<byte> SmtNums, byte Eff, bool IsCore0)> Cores)>();
        for (var i = 0; i < l3Masks.Count; i++)
        {
            var (grp, dMask, cacheBytes) = l3Masks[i];
            nuint all = 0, phys = 0;
            byte maxEff = 0;
            var hasCore0 = false;
            var domCores = new List<(byte PhysNum, List<byte> SmtNums, byte Eff, bool IsCore0)>();
            foreach (var c in cores)
            {
                if (c.Group != grp) continue;
                var m = c.Mask & dMask;
                if (m == 0) continue;
                var firstBit = (byte)BitOperations.TrailingZeroCount(m);
                var isCore0 = grp == 0 && firstBit == 0;
                hasCore0 |= isCore0;
                if (c.EfficiencyClass > maxEff) maxEff = c.EfficiencyClass;
                phys |= (nuint)1 << firstBit;
                all |= m;
                var smts = new List<byte>();
                var rem = m & ~((nuint)1 << firstBit);
                while (rem != 0)
                {
                    var bit = (byte)BitOperations.TrailingZeroCount(rem);
                    smts.Add(bit);
                    rem &= rem - 1;
                }
                domCores.Add((firstBit, smts, c.EfficiencyClass, isCore0));
            }
            if (all != 0)
                rawDomains.Add((i, grp, all, phys, cacheBytes, maxEff, hasCore0, domCores));
        }

        if (rawDomains.Count == 0)
        {
            var logical = Math.Max(1, Environment.ProcessorCount);
            return new CpuTopology(logical, Math.Max(1, logical / 2), false, [], [], [], [], [], linuxProcessMask);
        }

        // Order domains: highest efficiency class first, non-Core-0 domains before Core-0 domain, and highest original index (last L3 domain) first!
        rawDomains.Sort((a, b) =>
        {
            var cmp = b.MaxEff.CompareTo(a.MaxEff);
            if (cmp != 0) return cmp;
            cmp = a.HasCore0.CompareTo(b.HasCore0); // false (no Core 0) comes first
            if (cmp != 0) return cmp;
            return b.OrigIndex.CompareTo(a.OrigIndex); // last L3 domain first
        });

        var domains = new L3Domain[rawDomains.Count];
        var domainPhysCores = new ProcessorSlot[rawDomains.Count][];
        var physicalList = new List<ProcessorSlot>();
        var smtList = new List<ProcessorSlot>();
        var lastL3List = new List<ProcessorSlot>();
        ProcessorSlot? coreZeroSlot = null;
        var coreZeroSmts = new List<ProcessorSlot>();

        for (var di = 0; di < rawDomains.Count; di++)
        {
            var rd = rawDomains[di];
            domains[di] = new L3Domain(
                di,
                rd.Group,
                rd.AllMask,
                rd.PhysMask,
                BitOperations.PopCount(rd.AllMask),
                BitOperations.PopCount(rd.PhysMask),
                rd.CacheBytes,
                rd.MaxEff,
                rd.HasCore0);

            // Within each domain: highest efficiency class first, non-Core-0 first, ascending core index.
            rd.Cores.Sort((a, b) =>
            {
                var cmp = b.Eff.CompareTo(a.Eff);
                if (cmp != 0) return cmp;
                cmp = a.IsCore0.CompareTo(b.IsCore0);
                if (cmp != 0) return cmp;
                return a.PhysNum.CompareTo(b.PhysNum);
            });

            var domSmt = new List<ProcessorSlot>();
            var domPhys = new List<ProcessorSlot>(rd.Cores.Count);
            foreach (var c in rd.Cores)
            {
                var pSlot = new ProcessorSlot(rd.Group, c.PhysNum, (nuint)1 << c.PhysNum, di, c.Eff, IsSmtSibling: false, c.IsCore0);
                domPhys.Add(pSlot);
                if (c.IsCore0)
                {
                    coreZeroSlot = pSlot;
                    foreach (var s in c.SmtNums)
                        coreZeroSmts.Add(new ProcessorSlot(rd.Group, s, (nuint)1 << s, di, c.Eff, IsSmtSibling: true, IsCoreZero: true));
                }
                else
                {
                    physicalList.Add(pSlot);
                    if (di == 0) lastL3List.Add(pSlot);
                    foreach (var s in c.SmtNums)
                    {
                        var sSlot = new ProcessorSlot(rd.Group, s, (nuint)1 << s, di, c.Eff, IsSmtSibling: true, IsCoreZero: false);
                        smtList.Add(sSlot);
                        if (di == 0) domSmt.Add(sSlot);
                    }
                }
            }
            domainPhysCores[di] = domPhys.ToArray();
            if (di == 0) lastL3List.AddRange(domSmt);
        }

        // Put Core 0 at the end of the physical core list (and its SMT sibling at the end of the SMT list).
        if (coreZeroSlot.HasValue)
        {
            physicalList.Add(coreZeroSlot.Value);
            if (rawDomains.Count == 1) lastL3List.Add(coreZeroSlot.Value);
        }
        smtList.AddRange(coreZeroSmts);
        if (rawDomains.Count == 1) lastL3List.AddRange(coreZeroSmts);

        // Append any cross-bank Linux SMT siblings (>64 CPUs) to logical count so LogicalProcessorCount is exact.
        if (crossBankSmtCpus is { Count: > 0 })
        {
            foreach (var cpu in crossBankSmtCpus.OrderBy(static x => x))
            {
                var grp = (ushort)(cpu >> 6);
                var num = (byte)(cpu & 63);
                smtList.Add(new ProcessorSlot(grp, num, (nuint)1 << num, 0, 0, IsSmtSibling: true, IsCoreZero: false));
            }
        }

        var logicalList = new List<ProcessorSlot>(physicalList.Count + smtList.Count);
        logicalList.AddRange(physicalList);
        logicalList.AddRange(smtList);

        return new CpuTopology(
            logicalList.Count,
            physicalList.Count,
            supportsAffinity,
            domains,
            domainPhysCores,
            physicalList.ToArray(),
            logicalList.ToArray(),
            lastL3List.ToArray(),
            linuxProcessMask);
    }

    // =========================================================================
    // Linux sysfs & /proc/stat Helpers
    // =========================================================================

    private static long ReadLinuxInt64(string path)
    {
        if (!File.Exists(path)) return 0;
        var text = File.ReadAllText(path).Trim();
        return long.TryParse(text, out var v) ? v : 0;
    }

    internal static List<int> ParseLinuxCpuListToIndices(string text, ulong[] allowedMask)
    {
        var list = new List<int>();
        var maxCpu = allowedMask != null ? allowedMask.Length * 64 : LinuxCpuSetWords * 64;
        foreach (var part in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var dash = part.IndexOf('-');
            if (dash < 0)
            {
                if (int.TryParse(part, out var c) && (uint)c < (uint)maxCpu && IsAllowed(c, allowedMask))
                    list.Add(c);
            }
            else if (int.TryParse(part.AsSpan(0, dash), out var a) && int.TryParse(part.AsSpan(dash + 1), out var b))
            {
                var lo = Math.Max(0, a);
                var hi = Math.Min(maxCpu - 1, b);
                for (var c = lo; c <= hi; c++)
                    if (IsAllowed(c, allowedMask)) list.Add(c);
            }
        }
        return list;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static bool IsAllowed(int cpu, ulong[] mask) =>
            mask == null || (mask[cpu >> 6] & (1UL << (cpu & 63))) != 0;
    }

    internal static List<(ushort Group, nuint Mask)> ParseLinuxCpuListByGroup(string text, ulong[] allowedMask = null)
    {
        var byGroup = new Dictionary<ushort, nuint>();
        foreach (var c in ParseLinuxCpuListToIndices(text, allowedMask))
        {
            var grp = (ushort)(c >> 6);
            byGroup.TryGetValue(grp, out var m);
            byGroup[grp] = m | ((nuint)1 << (c & 63));
        }
        var result = new List<(ushort, nuint)>(byGroup.Count);
        foreach (var kv in byGroup.OrderBy(static k => k.Key))
            result.Add((kv.Key, kv.Value));
        return result;
    }

    internal static uint ParseLinuxCacheSize(string text)
    {
        if (string.IsNullOrEmpty(text)) return 0;
        ulong mult = 1;
        if (text.EndsWith('K') || text.EndsWith('k')) { mult = 1024; text = text[..^1]; }
        else if (text.EndsWith('M') || text.EndsWith('m')) { mult = 1024UL * 1024; text = text[..^1]; }
        else if (text.EndsWith('G') || text.EndsWith('g')) { mult = 1024UL * 1024 * 1024; text = text[..^1]; }
        return ulong.TryParse(text, out var v) ? (uint)Math.Min(uint.MaxValue, v * mult) : 0u;
    }

    private static bool TryReadLinuxProcStat(out ulong busyTicks, out ulong totalTicks)
    {
        busyTicks = 0;
        totalTicks = 0;
        ReadOnlySpan<byte> path = "/proc/stat\0"u8;
        fixed (byte* pPath = path)
        {
            var fd = linux_open(pPath, 0 /* O_RDONLY */);
            if (fd < 0) return false;
            try
            {
                byte* buf = stackalloc byte[256];
                var n = (int)linux_read(fd, buf, 255);
                if (n <= 4) return false;
                return TryParseLinuxProcStat(new ReadOnlySpan<byte>(buf, n), out busyTicks, out totalTicks);
            }
            finally
            {
                _ = linux_close(fd);
            }
        }
    }

    /// <summary>Parse the first aggregate 'cpu ...' line of Linux /proc/stat with zero allocations.</summary>
    internal static bool TryParseLinuxProcStat(ReadOnlySpan<byte> data, out ulong busyTicks, out ulong totalTicks)
    {
        busyTicks = 0;
        totalTicks = 0;
        if (data.Length < 5 || data[0] != (byte)'c' || data[1] != (byte)'p' || data[2] != (byte)'u' || data[3] != (byte)' ')
            return false;

        var i = 4;
        var field = 0;
        ulong busy = 0, idle = 0;
        while (i < data.Length && data[i] != (byte)'\n' && field < 8)
        {
            while (i < data.Length && data[i] == (byte)' ') i++;
            if (i >= data.Length || data[i] == (byte)'\n') break;
            ulong val = 0;
            var hasDigit = false;
            while (i < data.Length)
            {
                var d = (uint)(data[i] - (byte)'0');
                if (d > 9) break;
                val = val * 10 + d;
                hasDigit = true;
                i++;
            }
            if (!hasDigit) break;
            // Fields: 0=user, 1=nice, 2=system, 3=idle, 4=iowait, 5=irq, 6=softirq, 7=steal
            if (field == 3 || field == 4) idle += val;
            else busy += val;
            field++;
        }

        if (field < 4) return false;
        busyTicks = busy;
        totalTicks = busy + idle;
        return totalTicks > 0;
    }

    // =========================================================================
    // macOS sysctl & Mach Host Load Helpers
    // =========================================================================

    private static readonly uint s_macHostPort = OperatingSystem.IsMacOS() ? mach_host_self() : 0;

    private static int ReadMacSysctlInt32(ReadOnlySpan<byte> nameNullTerminated)
    {
        int value = 0;
        nuint size = sizeof(int);
        fixed (byte* pName = nameNullTerminated)
            return sysctlbyname(pName, &value, &size, null, 0) == 0 ? value : 0;
    }

    private static long ReadMacSysctlInt64(ReadOnlySpan<byte> nameNullTerminated)
    {
        long value = 0;
        nuint size = sizeof(long);
        fixed (byte* pName = nameNullTerminated)
            return sysctlbyname(pName, &value, &size, null, 0) == 0 ? value : 0;
    }

    private static bool TryReadMacHostCpuTicks(out ulong busyTicks, out ulong totalTicks)
    {
        busyTicks = 0;
        totalTicks = 0;
        if (s_macHostPort == 0) return false;
        uint* info = stackalloc uint[4];
        uint count = 4; // HOST_CPU_LOAD_INFO_COUNT
        if (host_statistics(s_macHostPort, MacHostCpuLoadInfo, info, ref count) != 0 || count < 4)
            return false;
        // 0=USER, 1=SYSTEM, 2=IDLE, 3=NICE
        busyTicks = (ulong)info[0] + info[1] + info[3];
        totalTicks = busyTicks + info[2];
        return totalTicks > 0;
    }

    // =========================================================================
    // Windows Topology Query Helpers
    // =========================================================================

    private static List<(ushort Group, nuint Mask, uint CacheBytes)> QueryL3CacheDomainsWindows(nuint processMaskGroup0)
    {
        var result = new List<(ushort Group, nuint Mask, uint CacheBytes)>();
        uint len = 0;
        GetLogicalProcessorInformationEx(RelationCache, null, ref len);
        if (len == 0) return result;
        var buf = (byte*)NativeMemory.Alloc(len);
        try
        {
            if (!GetLogicalProcessorInformationEx(RelationCache, buf, ref len))
                return result;

            var seen = new HashSet<(ushort, nuint)>();
            var offset = 0u;
            while (offset + 40 <= len)
            {
                var rel = *(int*)(buf + offset);
                var size = *(uint*)(buf + offset + 4);
                if (size == 0 || offset + size > len) break;
                if (rel == RelationCache && size >= 40 + (uint)sizeof(GroupAffinity))
                {
                    var level = buf[offset + 8];
                    var cacheSize = *(uint*)(buf + offset + 12);
                    var cacheType = *(int*)(buf + offset + 16); // 0=Unified, 2=Data
                    if (level == 3 && (cacheType == 0 || cacheType == 2))
                    {
                        var groupCount = *(ushort*)(buf + offset + 38);
                        var count = Math.Max(1, (int)groupCount);
                        var masksBase = buf + offset + 40;
                        for (var g = 0; g < count && 40 + (uint)((g + 1) * sizeof(GroupAffinity)) <= size; g++)
                        {
                            var ga = *(GroupAffinity*)(masksBase + g * sizeof(GroupAffinity));
                            var mask = ga.Group == 0 ? (ga.Mask & processMaskGroup0) : ga.Mask;
                            if (mask != 0 && seen.Add((ga.Group, mask)))
                                result.Add((ga.Group, mask, cacheSize));
                        }
                    }
                }
                offset += size;
            }
        }
        finally
        {
            NativeMemory.Free(buf);
        }
        return result;
    }

    private static List<(ushort Group, nuint Mask, byte EfficiencyClass)> QueryProcessorCoresWindows(nuint processMaskGroup0)
    {
        var result = new List<(ushort Group, nuint Mask, byte EfficiencyClass)>();
        uint len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, null, ref len);
        if (len == 0) return result;
        var buf = (byte*)NativeMemory.Alloc(len);
        try
        {
            if (!GetLogicalProcessorInformationEx(RelationProcessorCore, buf, ref len))
                return result;

            var offset = 0u;
            while (offset + 32 <= len)
            {
                var rel = *(int*)(buf + offset);
                var size = *(uint*)(buf + offset + 4);
                if (size == 0 || offset + size > len) break;
                if (rel == RelationProcessorCore && size >= 32 + (uint)sizeof(GroupAffinity))
                {
                    var eff = buf[offset + 9];
                    var groupCount = *(ushort*)(buf + offset + 30);
                    var count = Math.Max(1, (int)groupCount);
                    var masksBase = buf + offset + 32;
                    for (var g = 0; g < count && 32 + (uint)((g + 1) * sizeof(GroupAffinity)) <= size; g++)
                    {
                        var ga = *(GroupAffinity*)(masksBase + g * sizeof(GroupAffinity));
                        var mask = ga.Group == 0 ? (ga.Mask & processMaskGroup0) : ga.Mask;
                        if (mask != 0)
                            result.Add((ga.Group, mask, eff));
                    }
                }
                offset += size;
            }
        }
        finally
        {
            NativeMemory.Free(buf);
        }
        return result;
    }

    // =========================================================================
    // Native Interop (Windows kernel32 / Linux libc / macOS libSystem)
    // =========================================================================

    private const int RelationProcessorCore = 0;
    private const int RelationCache = 2;

    private const int LinuxClockProcessCpuTimeId = 2;
    private const int MacClockProcessCpuTimeId = 12;
    private const int MacHostCpuLoadInfo = 3;
    private const uint MacThreadAffinityPolicy = 4;
    private const uint MacQosUserInteractive = 0x21;
    private const uint MacQosDefault = 0x15;

    [StructLayout(LayoutKind.Sequential)]
    internal struct GroupAffinity
    {
        public nuint Mask;
        public ushort Group;
        public ushort Reserved0, Reserved1, Reserved2;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ProcessorNumber
    {
        public ushort Group;
        public byte Number;
        public byte Reserved;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct UnixTimespec
    {
        public nint Sec;
        public nint Nsec;
    }

    // Windows
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetLogicalProcessorInformationEx(int relationshipType, byte* buffer, ref uint returnLength);

    [DllImport("kernel32.dll")]
    private static extern nint GetCurrentThread();

    [DllImport("kernel32.dll")]
    private static extern nint GetCurrentProcess();

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetProcessAffinityMask(nint hProcess, out nuint lpProcessAffinityMask, out nuint lpSystemAffinityMask);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetThreadGroupAffinity(nint hThread, in GroupAffinity groupAffinity, out GroupAffinity previousGroupAffinity);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetThreadIdealProcessorEx(nint hThread, in ProcessorNumber idealProcessor, out ProcessorNumber previousIdealProcessor);

    [DllImport("kernel32.dll")]
    private static extern bool GetSystemTimes(out long idleTime, out long kernelTime, out long userTime);

    [DllImport("kernel32.dll")]
    private static extern bool GetProcessTimes(nint hProcess, out long creationTime, out long exitTime, out long kernelTime, out long userTime);

    // Linux (glibc & musl libc)
    [DllImport("libc", SetLastError = true)]
    private static extern int sched_getaffinity(int pid, nuint cpusetsize, ulong* mask);

    [DllImport("libc", SetLastError = true)]
    private static extern int sched_setaffinity(int pid, nuint cpusetsize, ulong* mask);

    [DllImport("libc", EntryPoint = "clock_gettime")]
    private static extern int clock_gettime_linux(int clkId, out UnixTimespec tp);

    [DllImport("libc", EntryPoint = "open")]
    private static extern int linux_open(byte* pathname, int flags);

    [DllImport("libc", EntryPoint = "read")]
    private static extern nint linux_read(int fd, byte* buf, nuint count);

    [DllImport("libc", EntryPoint = "close")]
    private static extern int linux_close(int fd);

    // macOS (libSystem.B.dylib)
    [DllImport("/usr/lib/libSystem.B.dylib")]
    private static extern int sysctlbyname(byte* name, void* oldp, nuint* oldlenp, void* newp, nuint newlen);

    [DllImport("/usr/lib/libSystem.B.dylib")]
    private static extern nint pthread_self();

    [DllImport("/usr/lib/libSystem.B.dylib")]
    private static extern uint pthread_mach_thread_np(nint thread);

    [DllImport("/usr/lib/libSystem.B.dylib")]
    private static extern int pthread_get_qos_class_np(nint thread, out uint qosClass, out int relativePriority);

    [DllImport("/usr/lib/libSystem.B.dylib")]
    private static extern int pthread_set_qos_class_self_np(uint qosClass, int relativePriority);

    [DllImport("/usr/lib/libSystem.B.dylib")]
    private static extern int thread_policy_set(uint thread, uint flavor, int* policyInfo, uint count);

    [DllImport("/usr/lib/libSystem.B.dylib")]
    private static extern uint mach_host_self();

    [DllImport("/usr/lib/libSystem.B.dylib")]
    private static extern int host_statistics(uint hostPriv, int flavor, uint* hostInfoOut, ref uint hostInfoOutCnt);

    [DllImport("/usr/lib/libSystem.B.dylib", EntryPoint = "clock_gettime")]
    private static extern int clock_gettime_macos(int clkId, out UnixTimespec tp);
}
