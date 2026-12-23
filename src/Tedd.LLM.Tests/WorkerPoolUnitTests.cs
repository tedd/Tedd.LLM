// Purpose: verify the unit dispatch of the CPU worker pool, in which the caller completes the units of workers that lost their processor.
// Responsibilities: prove that each unit is committed exactly once, that a late worker neither delays the caller nor writes a result, and that the pool stays usable.
// Design intent: the tests hold a worker inside a unit until the dispatch has returned, so that the late case occurs in each run and not only on a loaded computer.
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Tedd.LLM.Kernels;
using Xunit;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed unsafe class WorkerPoolUnitTests : IDisposable
{
    private const int MaxUnits = 256;
    private const int UnitFloats = 32;
    private static readonly TimeSpan s_limit = TimeSpan.FromSeconds(20);

    /// <summary>State that late workers use after the dispatch: it stays allocated until the end of the test.</summary>
    private struct Shared
    {
        public int CallerThread;
        public int Hold; // 1: the first worker that computes a unit stays in it until this is 0.
        public int Held; // The number of workers that are or were held
        public int TimedOut;
        public int WorkerUnits;
        public fixed int Commits[MaxUnits];
    }

    private struct UnitTask
    {
        public Shared* Shared;
        public float* Output;
        public int Seed;
        public int SleepEvery; // A worker sleeps in each unit u with (u + Seed) % SleepEvery == 0.
        public bool ThrowOnWorker; // Each unit of a worker fails.
    }

    private readonly CpuWorkerPool _pool = CpuWorkerPool.Shared;
    private readonly Shared* _shared;
    private readonly float* _output;

    public WorkerPoolUnitTests()
    {
        _shared = (Shared*)NativeMemory.AllocZeroed((nuint)sizeof(Shared));
        _output = (float*)NativeMemory.AllocZeroed(MaxUnits * UnitFloats, sizeof(float));
        _shared->CallerThread = Environment.CurrentManagedThreadId;
        Assert.True(SpinWait.SpinUntil(_pool.TryAcquire, s_limit));
    }

    public void Dispose()
    {
        Volatile.Write(ref _shared->Hold, 0);
        _pool.WaitForLateWorkers();
        _pool.Release();
        NativeMemory.Free(_shared);
        NativeMemory.Free(_output);
    }

    private static int Threads => Math.Clamp(Environment.ProcessorCount, 2, 8);

    private static float Value(int seed, int unit, int i) => seed * 1000f + unit * 40f + i;

    private static void Compute(void* task, int unit, byte* result)
    {
        var t = *(UnitTask*)task;
        var s = t.Shared;
        if (Environment.CurrentManagedThreadId != s->CallerThread)
        {
            Interlocked.Increment(ref s->WorkerUnits);
            if (t.ThrowOnWorker) throw new InvalidOperationException("unit");
            if (Volatile.Read(ref s->Hold) != 0 && Interlocked.Increment(ref s->Held) == 1)
            {
                var start = Stopwatch.GetTimestamp();
                while (Volatile.Read(ref s->Hold) != 0)
                {
                    if (Stopwatch.GetElapsedTime(start) > s_limit) { Volatile.Write(ref s->TimedOut, 1); break; }
                    Thread.Sleep(1);
                }
            }
            if (t.SleepEvery > 0 && (unit + t.Seed) % t.SleepEvery == 0) Thread.Sleep(1);
        }
        else if (Volatile.Read(ref s->Hold) != 0 || t.ThrowOnWorker)
        {
            // Leave a unit for a worker: the first unit of the caller lasts until a worker has one.
            var start = Stopwatch.GetTimestamp();
            while (Volatile.Read(ref s->WorkerUnits) == 0 && Stopwatch.GetElapsedTime(start) < s_limit) Thread.Sleep(0);
        }
        for (var i = 0; i < UnitFloats; i++) ((float*)result)[i] = Value(t.Seed, unit, i);
    }

    private static void Commit(void* task, int unit, byte* result)
    {
        ref var t = ref *(UnitTask*)task;
        Interlocked.Increment(ref t.Shared->Commits[unit]);
        Buffer.MemoryCopy(result, t.Output + unit * UnitFloats, UnitFloats * sizeof(float), UnitFloats * sizeof(float));
    }

    private void Run(int threads, int units, UnitTask task, bool canRepeat, params ReadOnlySpan<Array> inputs) =>
        _pool.RunUnitsOwned(threads, units, &Compute, &Commit, ref task, canRepeat, inputs);

    private void AssertCommitted(int units, int seed, int times)
    {
        for (var u = 0; u < units; u++)
        {
            Assert.Equal(times, _shared->Commits[u]);
            for (var i = 0; i < UnitFloats; i++) Assert.Equal(Value(seed, u, i), _output[u * UnitFloats + i]);
        }
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(1, 40)]
    [InlineData(8, 1)]
    [InlineData(8, 5)]
    [InlineData(8, MaxUnits)]
    public void EachUnitIsCommittedOnce(int threads, int units)
    {
        foreach (var canRepeat in new[] { false, true })
        {
            new Span<int>(_shared->Commits, MaxUnits).Clear();
            Run(threads, units, new UnitTask { Shared = _shared, Output = _output, Seed = 3 }, canRepeat);
            AssertCommitted(units, 3, 1);
        }
    }

    [Fact]
    public void ALateWorkerNeitherDelaysTheCallerNorWritesItsResult()
    {
        _shared->Hold = 1;
        // The worker leaves its unit only after this call has returned. If the call waited for it, the hold would time out.
        Run(Threads, 64, new UnitTask { Shared = _shared, Output = _output, Seed = 5 }, canRepeat: true);
        Assert.Equal(0, Volatile.Read(ref _shared->TimedOut));
        Assert.True(Volatile.Read(ref _shared->Held) > 0, "no worker had a unit");
        AssertCommitted(64, 5, 1);

        // Later dispatches work without the held worker, and its old result does not appear in them.
        for (var i = 1; i <= 50; i++)
        {
            Run(Threads, 64, new UnitTask { Shared = _shared, Output = _output, Seed = 5 + i }, canRepeat: true);
            AssertCommitted(64, 5 + i, 1 + i);
        }

        new Span<float>(_output, MaxUnits * UnitFloats).Fill(-1f);
        Volatile.Write(ref _shared->Hold, 0);
        _pool.WaitForLateWorkers();
        Assert.True(new ReadOnlySpan<float>(_output, MaxUnits * UnitFloats).IndexOfAnyExcept(-1f) < 0, "a late worker wrote its result");
        for (var u = 0; u < 64; u++) Assert.Equal(51, _shared->Commits[u]);
        Assert.Equal(0, _shared->TimedOut);
    }

    [Fact]
    public void WaitForLateWorkersReturnsOnlyAfterTheWorkerHasLeftItsUnit()
    {
        _shared->Hold = 1;
        Run(Threads, 64, new UnitTask { Shared = _shared, Output = _output, Seed = 1 }, canRepeat: true);
        var waiter = Task.Run(_pool.WaitForLateWorkers);
        Assert.False(waiter.Wait(100));
        Volatile.Write(ref _shared->Hold, 0);
        Assert.True(waiter.Wait(s_limit));
        Assert.Equal(0, _shared->TimedOut);
    }

    [Fact]
    public void AnInputArrayStaysInPlaceUntilTheLateWorkerHasLeftItsUnit()
    {
        _shared->Hold = 1;
        var (input, address) = RunWithInput();
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
        Assert.Equal(address, AddressOf(input));
        Volatile.Write(ref _shared->Hold, 0);
        _pool.WaitForLateWorkers();
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
        Assert.Equal(0, AddressOf(input));
        Assert.Equal(0, _shared->TimedOut);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private (WeakReference Input, nint Address) RunWithInput()
    {
        for (var i = 0; i < 1000; i++) GC.KeepAlive(new byte[64]); // Without a pin, a compaction moves the array to this place.
        var input = new WeakReference(new byte[1000]);
        var address = AddressOf(input);
        Run(Threads, 64, new UnitTask { Shared = _shared, Output = _output, Seed = 2 }, canRepeat: true, (Array)input.Target);
        Assert.True(Volatile.Read(ref _shared->Held) > 0, "no worker had a unit");
        return (input, address);
    }

    /// <summary>Address of the first element, or 0 if the array does not exist any more.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static nint AddressOf(WeakReference input) => input.Target is byte[] array ? (nint)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(array)) : 0;

    private static void CountRuns(int tid, int nThreads, void* state) => ((int*)state)[tid * 16]++;

    [Fact]
    public void UnitsAndBarrierDispatchesStayCorrectWithManyLateWorkers()
    {
        var counters = stackalloc int[Threads * 16];
        new Span<int>(counters, Threads * 16).Clear();
        var rng = new Random(9);
        var time = Stopwatch.StartNew();
        var barriers = 0;
        for (var i = 0; i < 3_000 && time.Elapsed < TimeSpan.FromSeconds(4); i++)
        {
            new Span<int>(_shared->Commits, MaxUnits).Clear();
            var units = rng.Next(1, 65);
            Run(rng.Next(1, Threads + 1), units, new UnitTask { Shared = _shared, Output = _output, Seed = i % 977, SleepEvery = i % 3 == 0 ? 11 : 0 }, canRepeat: i % 5 != 0);
            AssertCommitted(units, i % 977, 1);
            if (i % 8 != 0) continue;
            _pool.RunOwned(Threads, &CountRuns, counters); // Needs all workers, also those that were late.
            barriers++;
            for (var w = 0; w < Threads; w++) Assert.Equal(barriers, counters[w * 16]);
        }
    }

    [Fact]
    public void AnExceptionOfAWorkerReachesTheCallerAndDoesNotDamageThePool()
    {
        for (var i = 0; i < 20; i++)
        {
            _shared->WorkerUnits = 0;
            var failure = Record.Exception(RunThrowing);
            Assert.IsType<InvalidOperationException>(Assert.IsType<AggregateException>(failure).InnerException);
            new Span<int>(_shared->Commits, MaxUnits).Clear();
            Run(Threads, 64, new UnitTask { Shared = _shared, Output = _output, Seed = i }, canRepeat: true);
            AssertCommitted(64, i, 1);
        }
    }

    private void RunThrowing() => Run(2, 2, new UnitTask { Shared = _shared, Output = _output, ThrowOnWorker = true }, canRepeat: false);
}
