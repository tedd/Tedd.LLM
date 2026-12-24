// Purpose: verify the unit dispatch of the CPU worker pool, in which the caller completes the units of workers that lost their processor.
// Responsibilities: prove that each unit is committed exactly once and after the whole preparation, that a late worker neither delays the caller nor writes a result, that the
// model has the same bits with late workers, and that the pool stays usable.
// Design intent: the tests hold a worker inside a unit until the dispatch has returned, so that the late case occurs in each run and not only on a loaded computer. The tests
// without such a signal repeat their work until the caller has taken a unit, because workers without a processor get no units.
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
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

    private const int PhaseResultBytes = 40_000; // More than the default size

    private struct PhaseTask
    {
        public int* Prepared; // Commits of each unit of the preparation, and then their sum
        public int* Commits;
        public int PrepareUnits;
        public int Early; // Units that started before the end of the preparation
        public int Damaged; // Units whose private memory had another content at the commit
        public Place ThrowIn;
        public int ThrowAt, Delay; // This unit fails, on a worker after some milliseconds.
        public bool OnlyOnWorkers; // The unit does not fail on the caller.
        public PhaseTask* Self;

        public readonly void ThrowIfHere(Place place, int unit, byte* result)
        {
            if (place != ThrowIn || unit != ThrowAt) return;
            if (!CpuWorkerPool.IsCallerBuffer(result)) Thread.Sleep(Delay); // In the meantime, the caller can take the unit.
            else if (OnlyOnWorkers) return;
            throw new InvalidOperationException(place.ToString());
        }
    }

    private enum Place { Prepare, CommitPrepared, Compute, Commit }

    private static void PreparePhase(void* task, int unit, byte* result)
    {
        ref var t = ref *(PhaseTask*)task;
        if (unit % 5 == 1) Thread.Sleep(unit % 2);
        t.ThrowIfHere(Place.Prepare, unit, result);
        new Span<byte>(result, PhaseResultBytes).Fill((byte)(unit * 5 + 2));
    }

    private static void CommitPrepared(void* task, int unit, byte* result)
    {
        ref var t = ref *(PhaseTask*)task;
        t.ThrowIfHere(Place.CommitPrepared, unit, result);
        if (new ReadOnlySpan<byte>(result, PhaseResultBytes).IndexOfAnyExcept((byte)(unit * 5 + 2)) >= 0) Interlocked.Increment(ref t.Self->Damaged);
        Interlocked.Increment(ref t.Prepared[unit]);
        Interlocked.Increment(ref t.Prepared[t.PrepareUnits]);
    }

    private static void ComputePhase(void* task, int unit, byte* result)
    {
        ref var t = ref *(PhaseTask*)task;
        if (Volatile.Read(ref t.Prepared[t.PrepareUnits]) != t.PrepareUnits) Interlocked.Increment(ref t.Self->Early);
        t.ThrowIfHere(Place.Compute, unit, result);
        new Span<byte>(result, PhaseResultBytes).Fill((byte)(unit * 7 + 1));
    }

    private static void CommitPhase(void* task, int unit, byte* result)
    {
        ref var t = ref *(PhaseTask*)task;
        t.ThrowIfHere(Place.Commit, unit, result);
        Interlocked.Increment(ref t.Commits[unit]);
        if (new ReadOnlySpan<byte>(result, PhaseResultBytes).IndexOfAnyExcept((byte)(unit * 7 + 1)) >= 0) Interlocked.Increment(ref t.Self->Damaged);
    }

    [Theory]
    [InlineData(1, 6, 4, 1, true)]
    [InlineData(8, 40, 1, 1, true)]
    [InlineData(8, 3, 64, 1, true)] // Fewer units than workers
    [InlineData(8, 60, 30, 5, true)]
    [InlineData(8, 60, 30, 5, false)]
    [InlineData(3, 32, 64, 32, true)] // More ranges than workers
    public void EachUnitStartsAfterTheWholePreparation(int threads, int units, int prepareUnits, int ranges, bool canRepeatPrepare)
    {
        // Native memory, because the caller does not wait for late workers.
        var prepared = (int*)NativeMemory.AllocZeroed((nuint)prepareUnits + 1, sizeof(int));
        var commits = (int*)NativeMemory.AllocZeroed((nuint)units, sizeof(int));
        var task = (PhaseTask*)NativeMemory.AllocZeroed((nuint)sizeof(PhaseTask));
        try
        {
            for (var round = 1; round <= 30; round++)
            {
                _pool.SleepEveryNthUnit = round % 3 == 0 ? 7 : round % 3 == 1 ? 2 : 0;
                _pool.SleepBeforeTaking = round % 3 == 1; // A late worker can go on from the preparation to another unit before the caller takes its unit.
                prepared[prepareUnits] = 0;
                *task = new PhaseTask { Prepared = prepared, Commits = commits, PrepareUnits = prepareUnits, ThrowAt = -1, Self = task };
                _pool.RunUnitsOwned(threads, units, &ComputePhase, &CommitPhase, ref *task, canRepeat: true, resultBytes: PhaseResultBytes,
                    prepare: &PreparePhase, commitPrepared: &CommitPrepared, prepareUnits: prepareUnits, canRepeatPrepare: canRepeatPrepare, ranges: ranges);
                for (var u = 0; u < units; u++) Assert.Equal(round, commits[u]);
                for (var u = 0; u < prepareUnits; u++) Assert.Equal(round, prepared[u]);
                _pool.WaitForLateWorkers();
                Assert.Equal(0, task->Early);
                Assert.Equal(0, task->Damaged);
            }
        }
        finally
        {
            _pool.SleepEveryNthUnit = 0;
            _pool.SleepBeforeTaking = false;
            _pool.WaitForLateWorkers();
            NativeMemory.Free(prepared);
            NativeMemory.Free(commits);
            NativeMemory.Free(task);
        }
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void AnExceptionBelongsToItsDispatch(bool canRepeat, bool onlyOnWorkers)
    {
        const int Units = 40, PrepareUnits = 30;
        // The memory of the failed dispatch, and of the correct dispatches while its late workers still run
        var prepared = (int*)NativeMemory.AllocZeroed(2 * (PrepareUnits + 1), sizeof(int));
        var commits = (int*)NativeMemory.AllocZeroed(2 * Units, sizeof(int));
        var tasks = (PhaseTask*)NativeMemory.AllocZeroed(2, (nuint)sizeof(PhaseTask));

        Exception RunPhases(int memory, PhaseTask task, bool canRepeat)
        {
            task.Prepared = prepared + memory * (PrepareUnits + 1);
            task.Commits = commits + memory * Units;
            task.PrepareUnits = PrepareUnits;
            task.Self = tasks + memory;
            new Span<int>(task.Prepared, PrepareUnits + 1).Clear();
            new Span<int>(task.Commits, Units).Clear();
            tasks[memory] = task;
            try
            {
                _pool.RunUnitsOwned(Threads, Units, &ComputePhase, &CommitPhase, ref tasks[memory], canRepeat, resultBytes: PhaseResultBytes,
                    prepare: &PreparePhase, commitPrepared: &CommitPrepared, prepareUnits: PrepareUnits, canRepeatPrepare: canRepeat);
            }
            catch (Exception ex)
            {
                return ex is AggregateException ? ex.InnerException : ex; // From a worker, or from the caller
            }
            Assert.Equal(-1, new ReadOnlySpan<int>(task.Prepared, PrepareUnits).IndexOfAnyExcept(1));
            Assert.Equal(-1, new ReadOnlySpan<int>(task.Commits, Units).IndexOfAnyExcept(1));
            Assert.Equal(0, tasks[memory].Early);
            return null;
        }

        try
        {
            for (var i = 0; i < 80; i++)
            {
                var failure = RunPhases(0, new PhaseTask { ThrowIn = (Place)(i % 4), ThrowAt = i / 4, Delay = i % 3, OnlyOnWorkers = onlyOnWorkers }, canRepeat);
                if (failure != null || !onlyOnWorkers) Assert.IsType<InvalidOperationException>(failure);
                for (var k = 0; k < 3; k++) Assert.Null(RunPhases(1, new PhaseTask { ThrowAt = -1 }, canRepeat: false));
                _pool.WaitForLateWorkers();
            }
        }
        finally
        {
            _pool.WaitForLateWorkers();
            NativeMemory.Free(prepared);
            NativeMemory.Free(commits);
            NativeMemory.Free(tasks);
        }
    }

    private const int Parts = 5;

    private struct PartTask
    {
        public int* Output; // [unit][part]
        public int* Finished;
        public int Seed, SleepAt; // In the units that a worker computes: the part before which it sleeps, modulo the units
    }

    private static void ComputeParts(void* task, int unit, byte* result)
    {
        ref var t = ref *(PartTask*)task;
        for (var part = 0; part < Parts; part++)
        {
            if (!CpuWorkerPool.IsCallerBuffer(result) && unit % 3 == 0 && part == (t.SleepAt + unit) % Parts) Thread.Sleep(2);
            if (!CpuWorkerPool.TryBeginPartialCommit(result)) return;
            t.Output[unit * Parts + part] = t.Seed + unit * Parts + part;
            CpuWorkerPool.EndPartialCommit(result);
        }
        *(int*)result = unit;
    }

    private static void CommitParts(void* task, int unit, byte* result) => Interlocked.Add(ref ((PartTask*)task)->Finished[unit], *(int*)result == unit ? 1 : 100);

    [Fact]
    public void ALateWorkerDoesNotWriteAPartOfItsResult()
    {
        const int Units = 30;
        var output = stackalloc int[Units * Parts];
        var finished = stackalloc int[Units];
        var repeated = _pool.RepeatedUnits;
        var start = Stopwatch.GetTimestamp();
        for (var round = 1; round <= 25 || (_pool.RepeatedUnits == repeated && Stopwatch.GetElapsedTime(start) < s_limit); round++)
        {
            var task = new PartTask { Output = output, Finished = finished, Seed = round * 1000, SleepAt = round };
            _pool.RunUnitsOwned(Threads, Units, &ComputeParts, &CommitParts, ref task, canRepeat: true);
            for (var i = 0; i < Units * Parts; i++)
            {
                Assert.Equal(round * 1000 + i, output[i]);
                output[i] = -1;
            }
            _pool.WaitForLateWorkers();
            for (var i = 0; i < Units * Parts; i++) Assert.Equal(-1, output[i]);
            for (var u = 0; u < Units; u++) Assert.Equal(round, finished[u]);
        }
        Assert.True(_pool.RepeatedUnits > repeated, "the caller took no unit");
    }

    [Theory]
    [InlineData("llama", GgmlType.Q4_K)]
    [InlineData("qwen3", GgmlType.Q8_0)]
    [InlineData("qwen35", GgmlType.Q4_K)]
    [InlineData("qwen35-equal", GgmlType.Q4_K)]
    [InlineData("lfm2", GgmlType.Q6_K)]
    [InlineData("gemma4", GgmlType.Q4_K)]
    public void LateWorkersDoNotChangeTheBitsOfAModel(string arch, GgmlType type)
    {
        _pool.Release(); // The engine must get the pool.
        var path = Path.Combine(AppContext.BaseDirectory, $"late-{arch}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type, repeats: arch == "gemma4" ? 1 : 2);
            using var weights = LlmWeights.Load(path);
            using var engine = new LlmEngine(weights, maxContextTokens: 512, decodeThreads: Threads, batchThreads: Threads);
            var rng = new Random(11);
            int[][] passes = [.. new[] { 300, 20, 1, 1, 9, 3 }.Select(n => Enumerable.Range(0, n).Select(_ => rng.Next(3, weights.Params.VocabSize)).ToArray())];
            using var expected = engine.CreateSequence();
            var expectedLogits = passes.Select(p => Logits(engine, expected, p)).ToArray();

            var repeated = _pool.RepeatedUnits;
            var start = Stopwatch.GetTimestamp();
            do
            {
                foreach (var every in new[] { 3, 7 })
                {
                    _pool.SleepEveryNthUnit = every;
                    using var actual = engine.CreateSequence();
                    for (var i = 0; i < passes.Length; i++)
                        Assert.True(MemoryMarshal.AsBytes<float>(expectedLogits[i]).SequenceEqual(MemoryMarshal.AsBytes<float>(Logits(engine, actual, passes[i]))), $"{arch} {type}: pass {i} with every {every}");
                    SmallBatchDecodeTests.AssertSameState(expected, actual, $"{arch} {type} with every {every}");
                }
            }
            while (_pool.RepeatedUnits == repeated && Stopwatch.GetElapsedTime(start) < s_limit);
            Assert.True(_pool.RepeatedUnits > repeated, "the caller completed no unit of a worker");
        }
        finally
        {
            _pool.SleepEveryNthUnit = 0;
            File.Delete(path);
            Assert.True(SpinWait.SpinUntil(_pool.TryAcquire, s_limit));
        }
    }

    private static float[] Logits(LlmEngine engine, LlmSequenceState sequence, int[] tokens)
    {
        var logits = new float[engine.Weights.Params.VocabSize];
        engine.ForwardTokens(sequence, tokens, logits);
        return logits;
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
