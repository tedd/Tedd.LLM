// Purpose: zero-allocation persistent spin-barrier worker pool and 64-byte aligned scratch allocator for CPU tensor ops.
// Responsibilities: replace Parallel.For ThreadPool wake/sleep and per-call allocation churn with sub-microsecond cache-line-isolated barrier dispatches and clean idle sleeping.
// Design intent: per-worker 64B-padded completion slots (PAR-01, zero atomic RMW contention), inline X86Base.Pause (no SpinWaitInternal/PInvoke prolog), cold sleep/yield helpers (PAR-04), and static function-pointer dispatch (JIT-07).
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

namespace Tedd.LLM.Kernels;

internal sealed unsafe class CpuWorkerPool
{
    public static readonly CpuWorkerPool Shared = new();

    // Short ~25 us PAUSE spin keeps consecutive layer barriers hot on idle machines without convoy collapse under oversubscription (PAR-04).
    private const int HotSpinIterations = 2_000;
    private const int YieldIterations = 64;
    private const int WorkerDoneStrideLongs = 8; // 64 bytes per worker -> zero false sharing!

    // Cache-line isolated hot read-mostly dispatch state (workers read on every dispatch).
    [StructLayout(LayoutKind.Explicit, Size = 128)]
    private struct DispatchSlot
    {
        [FieldOffset(0)] public long Generation;
        [FieldOffset(8)] public int ActiveThreads;
        [FieldOffset(16)] public delegate*<int, int, void*, void> Func;
        [FieldOffset(24)] public void* State;
    }

    // Separate cache line for sleeping worker count.
    [StructLayout(LayoutKind.Explicit, Size = 128)]
    private struct SleepSlot
    {
        [FieldOffset(0)] public int SleepingWorkers;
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
    private static void GrowAligned(ref byte* ptr, ref nuint cap, nuint needed)
    {
        var newCap = Math.Max(4096UL, Math.Max(cap * 2, (needed + 63UL) & ~63UL));
        var newPtr = (byte*)NativeMemory.AlignedAlloc((nuint)newCap, 64);
        if (ptr != null) NativeMemory.AlignedFree(ptr);
        ptr = newPtr;
        cap = (nuint)newCap;
    }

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
        while (Volatile.Read(ref *doneSlot) != targetGen)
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
    }

    /// <summary>Execute <paramref name="fn"/>(workerId, threadCount, state) across <paramref name="threads"/> workers with zero heap allocation.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void RunOwned(int threads, delegate*<int, int, void*, void> fn, void* state)
    {
        var n = Math.Clamp(threads, 1, _maxWorkers);
        if (n <= 1)
        {
            fn(0, 1, state);
            return;
        }

        if (_spawnedWorkers < n - 1)
            EnsureWorkers(n - 1);

        _workerException = null;
        _dispatch.Func = fn;
        _dispatch.State = state;
        _dispatch.ActiveThreads = n;

        var nextGen = _dispatch.Generation + 1;
        Volatile.Write(ref _dispatch.Generation, nextGen);

        // Full barrier guarantees visibility of nextGen before reading SleepingWorkers (Dekker paired with worker sleep).
        Interlocked.MemoryBarrier();
        if (Volatile.Read(ref _sleep.SleepingWorkers) != 0)
            WakeSleepingWorkers();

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
            if (Volatile.Read(ref *slot) != nextGen)
                WaitForWorkerSlow(slot, nextGen);
        }

        var workerEx = _workerException;
        if (mainEx != null) throw mainEx;
        if (workerEx != null) throw new AggregateException(workerEx);
    }

    /// <summary>Convenience dispatch that acquires the shared pool when uncontended and falls back safely under concurrent callers.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Run(int threads, delegate*<int, int, void*, void> fn, void* state)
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
                RunOwned(n, fn, state);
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
    private void SleepUntilNewGen(long seenGen)
    {
        lock (_sleepLock)
        {
            Interlocked.Increment(ref _sleep.SleepingWorkers);
            Interlocked.MemoryBarrier();
            if (Volatile.Read(ref _dispatch.Generation) == seenGen)
                Monitor.Wait(_sleepLock);
            Interlocked.Decrement(ref _sleep.SleepingWorkers);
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
                _spawnedWorkers++;
                t.Start(new WorkerStartArg(workerId, initialGen));
            }
        }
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
                    else
                    {
                        SleepUntilNewGen(seenGen);
                        spins = 0;
                    }
                }
            }

            seenGen = gen;
            var active = _dispatch.ActiveThreads;
            if (workerId < active)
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
}
