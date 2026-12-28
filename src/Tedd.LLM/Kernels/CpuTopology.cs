// Purpose: discover CPU L3 cache domains, physical cores, SMT siblings, and hybrid efficiency classes at startup.
// Responsibilities: query Windows GetLogicalProcessorInformationEx(RelationCache / RelationProcessorCore) or Linux sysfs topology, intersect with active process affinity, and compute L3-local & Core-0-avoiding placement masks for CpuWorkerPool.
// Design intent: confine worker shards to the last L3 cache domain when it has enough threads (avoiding Core 0 DPCs and cross-CCD Infinity Fabric coherence bouncing), prefer physical cores over SMT siblings, and group multi-domain workers by L3 domain so work-stealing stays L3-local first.
using System.Numerics;
using System.Runtime.InteropServices;

namespace Tedd.LLM.Kernels;

internal sealed class CpuTopology
{
    public static readonly CpuTopology Current = Detect();

    internal readonly record struct ProcessorSlot(ushort Group, byte Number, nuint BitMask, int L3DomainIndex, byte EfficiencyClass, bool IsSmtSibling, bool IsCoreZero);

    internal readonly record struct L3Domain(int Index, ushort Group, nuint AllMask, nuint PhysicalMask, int LogicalCount, int PhysicalCount, uint CacheSizeBytes, byte MaxEfficiencyClass, bool ContainsCoreZero);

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
    /// on multi-L3-domain CPUs (e.g. dual-CCD Ryzen), 4 physical cores per L3 domain saturate all memory links while avoiding Core 0 DPCs,
    /// cutting cross-CCD barrier contention in half, and allowing higher per-core boost clocks.
    /// On hybrid single-L3 CPUs (P+E cores), limits decode to max-efficiency P-cores to avoid E-core stragglers.
    /// </summary>
    public int RecommendedDecodeThreads { get; }

    // Domains ordered by preference: highest efficiency class first, then LAST domain first (so Core 0's domain is last).
    private readonly L3Domain[] _domains;

    // Physical cores per domain (same domain order as _domains; Core 0 last within its domain).
    private readonly ProcessorSlot[][] _domainPhysicalCores;

    // Physical cores ordered by preferred L3 domain, excluding Core 0 until the very end of the physical list.
    private readonly ProcessorSlot[] _physicalOrder;

    // All logical processors: all physical cores first, then SMT siblings in the same preferred L3 domain order.
    private readonly ProcessorSlot[] _logicalOrder;

    // All logical processors within the preferred (last) L3 domain: physical cores first, then its SMT siblings.
    private readonly ProcessorSlot[] _lastL3Order;

    public IReadOnlyList<L3Domain> Domains => _domains;

    private CpuTopology(
        int logicalCount,
        int physicalCount,
        bool supportsAffinity,
        L3Domain[] domains,
        ProcessorSlot[][] domainPhysicalCores,
        ProcessorSlot[] physicalOrder,
        ProcessorSlot[] logicalOrder,
        ProcessorSlot[] lastL3Order)
    {
        LogicalProcessorCount = Math.Max(1, logicalCount);
        PhysicalCoreCount = Math.Max(1, physicalCount);
        SupportsAffinity = supportsAffinity;
        _domains = domains;
        _domainPhysicalCores = domainPhysicalCores;
        _physicalOrder = physicalOrder;
        _logicalOrder = logicalOrder;
        _lastL3Order = lastL3Order;
        RecommendedDecodeThreads = ComputeRecommendedDecodeThreads(PhysicalCoreCount, domains, physicalOrder);
    }

    private static int ComputeRecommendedDecodeThreads(int physicalCount, L3Domain[] domains, ProcessorSlot[] physicalOrder)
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

        // On hybrid CPUs (P+E cores), prefer max-efficiency P-cores for decode to avoid E-core stragglers.
        // On uniform CPUs (including dual-CCD Ryzen), all physical cores maximize both DRAM bandwidth and Q6_K LM-head throughput.
        return Math.Clamp(pCores, 1, physicalCount);
    }

    /// <summary>
    /// Resolve the target affinity mask and ideal processor for a worker in a dispatch of <paramref name="workerCount"/> threads.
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
        bool allowSmt = false)
    {
        group = 0;
        affinityMask = 0;
        idealProcessor = 0;
        if (!SupportsAffinity || _domains.Length == 0 || _logicalOrder.Length == 0)
            return false;

        var lastDomain = _domains[0];
        var useLastL3Only = confineToLastL3WhenLogicalFits
            ? lastDomain.LogicalCount >= workerCount
            : lastDomain.PhysicalCount >= workerCount;

        ProcessorSlot slot;
        nuint domainMask;
        if (useLastL3Only && _lastL3Order.Length > 0)
        {
            slot = _lastL3Order[workerIndex % _lastL3Order.Length];
            domainMask = !allowSmt && workerCount <= lastDomain.PhysicalCount && lastDomain.PhysicalMask != 0
                ? lastDomain.PhysicalMask
                : lastDomain.AllMask;
        }
        else
        {
            slot = _logicalOrder[workerIndex % _logicalOrder.Length];
            var dom = _domains[slot.L3DomainIndex];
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
        bool allowSmt = false)
    {
        group = 0;
        affinityMask = 0;
        idealProcessor = 0;
        if (!SupportsAffinity || _domains.Length == 0 || _logicalOrder.Length == 0)
            return false;

        if (_domains.Length == 1 || workerCount <= 2 || workerCount > _physicalOrder.Length)
            return TryGetPlacement(workerIndex, workerCount, pinSingleCore: false, confineToLastL3WhenLogicalFits: false, out group, out affinityMask, out idealProcessor, allowSmt);

        // Assign contiguous slices of workers to each L3 domain so work-stealing stays intra-CCD first.
        var domCount = _domains.Length;
        var wi = (int)((uint)workerIndex % (uint)workerCount);
        var domIdx = Math.Clamp((int)((long)wi * domCount / workerCount), 0, domCount - 1);
        var domStart = (int)(((long)domIdx * workerCount + domCount - 1) / domCount);
        var localIdx = Math.Max(0, wi - domStart);
        var dom = _domains[domIdx];
        var domCores = _domainPhysicalCores[domIdx];
        if (domCores.Length == 0)
            return TryGetPlacement(workerIndex, workerCount, pinSingleCore: false, confineToLastL3WhenLogicalFits: false, out group, out affinityMask, out idealProcessor, allowSmt);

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
        return affinityMask != 0;
    }

    /// <summary>Return the union mask of all allowed physical cores (or all logical cores if SMT is needed) in group 0 for relaxed/under-load mode.</summary>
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

    /// <summary>Apply thread affinity and/or ideal processor on the current thread. Returns true if applied.</summary>
    public static bool ApplyCurrentThreadPlacement(ushort group, nuint mask, byte idealProcessor, bool setAffinityMask, out GroupAffinity previousAffinity)
    {
        previousAffinity = default;
        if (!OperatingSystem.IsWindows())
            return false;

        var thread = GetCurrentThread();
        if (setAffinityMask && mask != 0)
        {
            var target = new GroupAffinity { Mask = mask, Group = group };
            if (!SetThreadGroupAffinity(thread, in target, out previousAffinity))
                return false;
        }
        var ideal = new ProcessorNumber { Group = group, Number = idealProcessor, Reserved = 0 };
        SetThreadIdealProcessorEx(thread, in ideal, out _);
        return true;
    }

    public static void RestoreCurrentThreadAffinity(in GroupAffinity previousAffinity)
    {
        if (!OperatingSystem.IsWindows() || previousAffinity.Mask == 0)
            return;
        SetThreadGroupAffinity(GetCurrentThread(), in previousAffinity, out _);
    }

    private static CpuTopology Detect()
    {
        try
        {
            if (OperatingSystem.IsWindows())
                return DetectWindows();
            if (OperatingSystem.IsLinux())
                return DetectLinux();
        }
        catch
        {
            // Fall back safely on restricted environments or older OS builds.
        }
        var logical = Math.Max(1, Environment.ProcessorCount);
        return new CpuTopology(logical, Math.Max(1, logical / 2), false, [], [], [], [], []);
    }

    private static CpuTopology DetectLinux()
    {
        var logical = Math.Max(1, Environment.ProcessorCount);
        const string cpuRoot = "/sys/devices/system/cpu";
        if (!Directory.Exists(cpuRoot))
            return new CpuTopology(logical, Math.Max(1, logical / 2), false, [], [], [], [], []);

        var l3Sets = new Dictionary<string, (nuint Mask, uint SizeBytes)>();
        var coreSets = new Dictionary<string, nuint>();
        for (var cpu = 0; cpu < Math.Min(logical, 64); cpu++)
        {
            var sibPath = $"{cpuRoot}/cpu{cpu}/topology/thread_siblings_list";
            if (File.Exists(sibPath))
            {
                var text = File.ReadAllText(sibPath).Trim();
                if (!coreSets.ContainsKey(text))
                    coreSets[text] = ParseLinuxCpuList(text);
            }
            var cacheDir = $"{cpuRoot}/cpu{cpu}/cache";
            if (!Directory.Exists(cacheDir)) continue;
            foreach (var idxDir in Directory.EnumerateDirectories(cacheDir, "index*"))
            {
                var levelPath = Path.Combine(idxDir, "level");
                var listPath = Path.Combine(idxDir, "shared_cpu_list");
                if (!File.Exists(levelPath) || !File.Exists(listPath)) continue;
                if (File.ReadAllText(levelPath).Trim() != "3") continue;
                var list = File.ReadAllText(listPath).Trim();
                if (!l3Sets.ContainsKey(list))
                {
                    uint sizeBytes = 0;
                    var sizePath = Path.Combine(idxDir, "size");
                    if (File.Exists(sizePath))
                        sizeBytes = ParseLinuxCacheSize(File.ReadAllText(sizePath).Trim());
                    l3Sets[list] = (ParseLinuxCpuList(list), sizeBytes);
                }
            }
        }
        var physCount = coreSets.Count > 0 ? coreSets.Count : Math.Max(1, logical / 2);
        var domains = new List<L3Domain>();
        var idx = 0;
        foreach (var (_, (mask, sizeBytes)) in l3Sets.OrderByDescending(k => BitOperations.TrailingZeroCount(k.Value.Mask)))
        {
            if (mask == 0) continue;
            nuint physMask = 0;
            foreach (var cm in coreSets.Values)
            {
                var m = cm & mask;
                if (m != 0) physMask |= (nuint)1 << BitOperations.TrailingZeroCount(m);
            }
            domains.Add(new L3Domain(idx++, 0, mask, physMask, BitOperations.PopCount(mask), BitOperations.PopCount(physMask), sizeBytes, 0, (mask & 1) != 0));
        }
        return new CpuTopology(logical, physCount, supportsAffinity: false, domains.ToArray(), [], [], [], []);
    }

    private static nuint ParseLinuxCpuList(string text)
    {
        nuint mask = 0;
        foreach (var part in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var dash = part.IndexOf('-');
            if (dash < 0)
            {
                if (int.TryParse(part, out var c) && (uint)c < 64) mask |= (nuint)1 << c;
            }
            else if (int.TryParse(part.AsSpan(0, dash), out var a) && int.TryParse(part.AsSpan(dash + 1), out var b))
            {
                for (var c = Math.Max(0, a); c <= Math.Min(63, b); c++) mask |= (nuint)1 << c;
            }
        }
        return mask;
    }

    private static uint ParseLinuxCacheSize(string text)
    {
        if (string.IsNullOrEmpty(text)) return 0;
        uint mult = 1;
        if (text.EndsWith('K') || text.EndsWith('k')) { mult = 1024; text = text[..^1]; }
        else if (text.EndsWith('M') || text.EndsWith('m')) { mult = 1024 * 1024; text = text[..^1]; }
        return uint.TryParse(text, out var v) ? v * mult : 0;
    }

    private static unsafe CpuTopology DetectWindows()
    {
        // Query active process affinity mask (Group 0) so we never target disallowed CPUs (e.g. job objects / affinity overrides).
        var procMask = nuint.MaxValue;
        if (GetProcessAffinityMask(GetCurrentProcess(), out var pMask, out _))
            procMask = pMask;

        var l3Masks = QueryL3CacheDomainsWindows(procMask);
        var cores = QueryProcessorCoresWindows(procMask);

        if (cores.Count == 0)
        {
            var logical = Math.Max(1, Environment.ProcessorCount);
            return new CpuTopology(logical, Math.Max(1, logical / 2), false, [], [], [], [], []);
        }

        // If L3 cache query returned nothing (e.g. virtualized CPU hiding cache topology), synthesize one domain per group.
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

        // Build per-domain metadata and sort domains: highest efficiency class first, then LAST domain first (avoiding Core 0's domain).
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
            return new CpuTopology(logical, Math.Max(1, logical / 2), false, [], [], [], [], []);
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

        var logicalList = new List<ProcessorSlot>(physicalList.Count + smtList.Count);
        logicalList.AddRange(physicalList);
        logicalList.AddRange(smtList);

        return new CpuTopology(
            logicalList.Count,
            physicalList.Count,
            supportsAffinity: true,
            domains,
            domainPhysCores,
            physicalList.ToArray(),
            logicalList.ToArray(),
            lastL3List.ToArray());
    }

    private static unsafe List<(ushort Group, nuint Mask, uint CacheBytes)> QueryL3CacheDomainsWindows(nuint processMaskGroup0)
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

    private static unsafe List<(ushort Group, nuint Mask, byte EfficiencyClass)> QueryProcessorCoresWindows(nuint processMaskGroup0)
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

    private const int RelationProcessorCore = 0;
    private const int RelationCache = 2;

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

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern unsafe bool GetLogicalProcessorInformationEx(int relationshipType, byte* buffer, ref uint returnLength);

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
}
