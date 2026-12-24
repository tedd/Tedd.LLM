// Purpose: zero-allocation persistent spin-barrier worker pool and 64-byte aligned scratch allocator for CPU tensor ops.
// Responsibilities: replace Parallel.For ThreadPool wake/sleep and per-call allocation churn with sub-microsecond cache-line-isolated barrier dispatches and clean idle sleeping.
// Forward passes announce themselves with BeginBurst/EndBurst, so that workers left idle by a narrow or serial step stay awake for the next step.
// Work-sharing dispatches (functions that claim units until none is left) do not wait for workers that have not started: the caller closes the dispatch for them.
// Design intent: per-worker 64B-padded completion slots (PAR-01, zero atomic RMW contention), inline X86Base.Pause (no SpinWaitInternal/PInvoke prolog), cold sleep/yield helpers (PAR-04), and static function-pointer dispatch (JIT-07).
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

namespace Tedd.LLM.Kernels;

internal sealed unsafe partial class CpuWorkerPool
{
    public static readonly CpuWorkerPool Shared = new();

    // Short ~25 us PAUSE spin keeps consecutive layer barriers hot on idle machines without convoy collapse under oversubscription (PAR-04).
    private const int HotSpinIterations = 2_000;
    private const int YieldIterations = 64;
    private const int BurstSpinIterations = 200; // PAUSE count between yields while a burst is active
    private const int WorkerDoneStrideLongs = 8; // 64 bytes per worker -> zero false sharing!
    private const int EntrySlot = 1; // Second long of a worker line: the last generation that the worker entered or that the caller closed for it.

    // Low bits of the generation word hold the active thread count, so a worker decides from one atomic read whether it takes part.
    private const int ActiveBits = 16;
    private const long ActiveMask = (1L << ActiveBits) - 1;

    // Cache-line isolated hot read-mostly dispatch state (workers read on every dispatch).
    [StructLayout(LayoutKind.Explicit, Size = 128)]
    private struct DispatchSlot
    {
        [FieldOffset(0)] public long Generation; // (sequence << ActiveBits) | active threads
        [FieldOffset(16)] public delegate*<int, int, void*, void> Func;
        [FieldOffset(24)] public void* State;
    }

    // Separate cache lines for the sleeping worker mask and the burst width.
    [StructLayout(LayoutKind.Explicit, Size = 192)]
    private struct SleepSlot
    {
        [FieldOffset(0)] public long SleepingMask; // bit = min(worker id, 63)
        [FieldOffset(64)] public int BurstThreads;
    }

    // Separate cache line for busy owner flag.
    [StructLayout(LayoutKind.Explicit, Size = 128)]
    private struct OwnerSlot
    {
        [FieldOffset(0)] public int Busy;
    }

    private DispatchSlot _dispatch;
    private SleepSlot _sleep;
    private OwnerSlot _owner;

    private readonly object _sleepLock = new();
    private readonly object _spawnLock = new();
    private readonly int _maxWorkers = Math.Max(1, Environment.ProcessorCount);
    private readonly long* _workerDone;
    private Thread[] _workers;
    private int _spawnedWorkers;
    private Exception _workerException;

    // Reusable 64-byte aligned native scratch buffers for activation quantization (Q8_1 / Q8_K / Packed Panels).
    private byte* _q8BufA;
    private nuint _q8CapA;
    private byte* _q8BufB;
    private nuint _q8CapB;

    private CpuWorkerPool()
    {
        _workers = new Thread[_maxWorkers];
        var doneBytes = (nuint)(_maxWorkers * WorkerDoneStrideLongs * sizeof(long));
        _workerDone = (long*)NativeMemory.AlignedAlloc(doneBytes, 64);
        NativeMemory.Clear(_workerDone, doneBytes);
        AllocateUnitMemory();
        AllocateLookAhead();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public byte* GetAlignedScratchA(nuint bytes)
    {
        if (bytes > _q8CapA)
            GrowAligned(ref _q8BufA, ref _q8CapA, bytes);
        return _q8BufA;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public byte* GetAlignedScratchB(nuint bytes)
    {
        if (bytes > _q8CapB)
            GrowAligned(ref _q8BufB, ref _q8CapB, bytes);
        return _q8BufB;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void GrowAligned(ref byte* ptr, ref nuint cap, nuint needed)
    {
        var newCap = Math.Max(4096UL, Math.Max(cap * 2, (needed + 63UL) & ~63UL));
        var newPtr = (byte*)NativeMemory.AlignedAlloc((nuint)newCap, 64);
        WaitForLateWorkers(); // They can still read the old buffer.
        if (ptr != null) NativeMemory.AlignedFree(ptr);
        ptr = newPtr;
        cap = (nuint)newCap;
    }

    /// <summary>The number of dispatches since the start of the program, for tests.</summary>
    internal long Dispatches => Volatile.Read(ref _dispatch.Generation) >> ActiveBits;

    /// <summary>Acquire exclusive ownership of the shared worker pool; returns false if another thread currently owns it.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool TryAcquire() => Interlocked.CompareExchange(ref _owner.Busy, 1, 0) == 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Release() => Volatile.Write(ref _owner.Busy, 0);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void YieldCold() => Thread.Yield();

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void SleepZeroCold() => Thread.Sleep(0);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void WaitForWorkerSlow(long* doneSlot, long targetGen)
    {
        var spins = 0;
        while (Volatile.Read(ref *doneSlot) != targetGen) WaitStep(ref spins);
    }

    /// <summary>One step of a wait for another worker: first about 25 us of PAUSE, then yields.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void WaitStep(ref int spins)
    {
        if (spins < 1_500)
        {
            if (X86Base.IsSupported) X86Base.Pause();
            spins++;
        }
        else if (spins < 1_564)
        {
            YieldCold();
            spins++;
        }
        else
        {
            SleepZeroCold();
        }
    }

    /// <summary>
    /// Announce a sequence of dispatches of up to <paramref name="threads"/> workers. Until <see cref="EndBurst"/>, these workers yield when idle
    /// but do not sleep: a monitor wake-up costs more than a typical decode step. This is a hint only; overlapping bursts are safe.
    /// </summary>
    public void BeginBurst(int threads) => Volatile.Write(ref _sleep.BurstThreads, threads);

    public void EndBurst() => Volatile.Write(ref _sleep.BurstThreads, 0);

    private static long SleepBit(int workerId) => 1L << Math.Min(workerId, 63);

    /// <summary>
    /// Execute <paramref name="fn"/>(workerId, threadCount, state) across <paramref name="threads"/> workers with zero heap allocation.
    /// With <paramref name="workSharing"/>, <paramref name="fn"/> must claim units until none is left and must not need all workers. The dispatch then ends
    /// when the claimed units are complete: a worker that the OS has not scheduled yet skips this dispatch and does not delay the caller.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void RunOwned(int threads, delegate*<int, int, void*, void> fn, void* state, bool workSharing = false)
    {
        var n = Math.Clamp(threads, 1, _maxWorkers);
        if (n <= 1)
        {
            fn(0, 1, state);
            return;
        }

        var nextGen = Publish(n, fn, state);

        // Caller thread executes worker 0 immediately with zero wakeup latency.
        Exception mainEx = null;
        try
        {
            fn(0, n, state);
        }
        catch (Exception ex)
        {
            mainEx = ex;
        }

        // Wait for workers 1..n-1 on their private 64B-padded completion slots (zero atomic RMW contention!).
        var donePtr = _workerDone;
        for (var w = 1; w < n; w++)
        {
            var slot = donePtr + w * WorkerDoneStrideLongs;
            if (Volatile.Read(ref *slot) == nextGen) continue;
            if (workSharing && TryClose(slot, nextGen)) continue; // All units are claimed.
            WaitForWorkerSlow(slot, nextGen);
        }
        ThrowIfFailed(mainEx);
    }

    /// <summary>Start a dispatch on the workers 1 to <paramref name="n"/> - 1 and return its generation.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private long Publish(int n, delegate*<int, int, void*, void> fn, void* state)
    {
        if (_spawnedWorkers < n - 1)
            EnsureWorkers(n - 1);

        _workerException = null;
        _dispatch.Func = fn;
        _dispatch.State = state;

        var nextGen = (((_dispatch.Generation >> ActiveBits) + 1) << ActiveBits) | (uint)n;
        Volatile.Write(ref _dispatch.Generation, nextGen);

        // Full barrier guarantees visibility of nextGen before reading SleepingMask (Dekker paired with worker sleep).
        // Sleeping workers that this dispatch does not use (id >= n) stay asleep.
        Interlocked.MemoryBarrier();
        var usedMask = n > 63 ? ~1L : (1L << n) - 2;
        if ((Volatile.Read(ref _sleep.SleepingMask) & usedMask) != 0)
            WakeSleepingWorkers();
        return nextGen;
    }

    /// <summary>Close a generation for a worker that has not entered it. False if the worker has entered; the exchange decides the race.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryClose(long* line, long generation)
    {
        var entered = Volatile.Read(ref line[EntrySlot]);
        return entered != generation && Interlocked.CompareExchange(ref line[EntrySlot], generation, entered) == entered;
    }

    private void ThrowIfFailed(Exception callerException)
    {
        var workerException = _workerException;
        if (callerException != null) throw callerException;
        if (workerException != null) throw new AggregateException(workerException);
    }

    /// <summary>Convenience dispatch that acquires the shared pool when uncontended and falls back safely under concurrent callers.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Run(int threads, delegate*<int, int, void*, void> fn, void* state, bool workSharing = false)
    {
        var n = Math.Clamp(threads, 1, _maxWorkers);
        if (n <= 1)
        {
            fn(0, 1, state);
            return;
        }

        if (TryAcquire())
        {
            try
            {
                RunOwned(n, fn, state, workSharing);
            }
            finally
            {
                Release();
            }
            return;
        }

        // Concurrent fallback when two engines run simultaneously on separate threads (isolated so closure does not allocate on fast path!).
        RunParallelFallback(n, (nint)fn, (nint)state);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void RunParallelFallback(int n, nint fnPtr, nint stPtr)
    {
        Parallel.For(0, n, new ParallelOptions { MaxDegreeOfParallelism = n }, tid =>
        {
            ((delegate*<int, int, void*, void>)fnPtr)(tid, n, (void*)stPtr);
        });
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void WakeSleepingWorkers()
    {
        lock (_sleepLock)
        {
            Monitor.PulseAll(_sleepLock);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void SleepUntilUsed(int workerId, long seenGen)
    {
        lock (_sleepLock)
        {
            Interlocked.Or(ref _sleep.SleepingMask, SleepBit(workerId));
            while (true)
            {
                var gen = Volatile.Read(ref _dispatch.Generation);
                if (gen != seenGen && workerId < (int)(gen & ActiveMask)) break;
                Monitor.Wait(_sleepLock);
            }
            if (workerId < 63) Interlocked.And(ref _sleep.SleepingMask, ~SleepBit(workerId));
        }
    }

    private sealed record WorkerStartArg(int WorkerId, long InitialGeneration);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void EnsureWorkers(int neededWorkers)
    {
        lock (_spawnLock)
        {
            var initialGen = Volatile.Read(ref _dispatch.Generation);
            while (_spawnedWorkers < neededWorkers)
            {
                var workerId = _spawnedWorkers + 1;
                var t = new Thread(WorkerLoop)
                {
                    IsBackground = true,
                    Name = $"Tedd.LLM.CpuWorker-{workerId}"
                };
                _workers[workerId] = t;
                t.Start(new WorkerStartArg(workerId, initialGen));
                _spawnedWorkers++; // Only after a successful start: a dispatch waits for each worker that is counted.
            }
        }
    }

    /// <summary>Enter a generation. False if the caller closed it, also when the caller is already at a later generation.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryEnter(long* entrySlot, long gen)
    {
        var last = Volatile.Read(ref *entrySlot);
        return last < gen && Interlocked.CompareExchange(ref *entrySlot, gen, last) == last;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void WorkerLoop(object arg)
    {
        var start = (WorkerStartArg)arg;
        var workerId = start.WorkerId;
        var myDoneSlot = _workerDone + workerId * WorkerDoneStrideLongs;
        long seenGen = start.InitialGeneration;

        while (true)
        {
            long gen = Volatile.Read(ref _dispatch.Generation);
            if (gen == seenGen)
            {
                LoadAhead(workerId, ref _dispatch.Generation, seenGen);
                var spins = 0;
                while ((gen = Volatile.Read(ref _dispatch.Generation)) == seenGen)
                {
                    if (spins < HotSpinIterations)
                    {
                        if (X86Base.IsSupported) X86Base.Pause();
                        spins++;
                    }
                    else if (spins < HotSpinIterations + YieldIterations)
                    {
                        YieldCold();
                        spins++;
                    }
                    else if (workerId < Volatile.Read(ref _sleep.BurstThreads))
                    {
                        YieldCold();
                        spins = HotSpinIterations - BurstSpinIterations;
                    }
                    else
                    {
                        SleepUntilUsed(workerId, seenGen);
                        spins = 0;
                    }
                }
            }

            seenGen = gen;
            var active = (int)(gen & ActiveMask);
            if (workerId < active && TryEnter(myDoneSlot + EntrySlot, gen))
            {
                try
                {
                    _dispatch.Func(workerId, active, _dispatch.State);
                }
                catch (Exception ex)
                {
                    Interlocked.CompareExchange(ref _workerException, ex, null);
                }
                // Private cache-line release store — zero atomic contention!
                Volatile.Write(ref *myDoneSlot, seenGen);
            }
        }
    }

    /// <summary>Names the methods that the first prompt needs.</summary>
    internal static void AddFirstMethods(KernelPreparation list) => list.Add(typeof(CpuWorkerPool), nameof(RunUnitsOwned), nameof(UnitWorker), nameof(PrepareAsCaller), nameof(FinishWorker), nameof(TryTakeUnit));
}
