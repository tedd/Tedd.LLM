// Purpose: dispatch of an operation that consists of independent units, with a second computation of a unit whose worker lost its processor.
// Responsibilities: hand out the units, keep the result of a unit private until its worker commits it, and complete the unit of a late worker on the caller. Run a common
// preparation before the units, and keep a worker on one range of units if the ranges use different data.
// Design intent: on a loaded computer the OS stops one or two workers per token for several milliseconds, and without the second computation all others wait for
// them (35 to 67 % of the decode time, 30 to 54 % of the prefill time). The protocol writes only to the cache line of the worker itself, so that it has no measurable
// cost on a quiet computer.
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

namespace Tedd.LLM.Kernels;

internal sealed unsafe partial class CpuWorkerPool
{
    /// <summary>Private memory for the result of one unit, in bytes, unless the dispatch asks for more.</summary>
    public const int MaxUnitResultBytes = 16 * 1024;
    private const int MaxUnitTaskBytes = 1536;
    private const int MaxUnitInputs = 64;

    // Private memory of a worker: the copy of the task description, the number and handles of the pinned inputs, the address of its unit slot (null for the caller), and the result.
    private const int UnitInputsOffset = MaxUnitTaskBytes;
    private const int UnitResultOffset = UnitInputsOffset + (MaxUnitInputs + 8) * 8;

    // Third long of a worker line. 0: the worker holds no unit. Positive: the caller can take the unit that the worker computes. The low 32 bits are the number of the
    // unit + 1, where the units of the preparation follow the others. The high 32 bits are the units of the preparation that the worker has committed, but not yet counted.
    // TakenUnit: the caller has taken that unit, and the worker has no part in the dispatch any more. Other negative: a partial commit, see TryBeginPartialCommit.
    private const int UnitSlot = 2;
    private const long TakenUnit = -1;

    // Fourth long of a worker line: the last generation that the caller completed without this worker. The worker can still read the inputs of its unit.
    private const int LateSlot = 3;

    // The caller computes the unit of another worker after 1.5 times its own fastest unit, within these limits.
    private static readonly long s_minLateTicks = Stopwatch.Frequency / 200_000; // 5 us
    private const int MaxLateMicroseconds = 100;

    /// <summary>Largest number of unit ranges of one dispatch.</summary>
    public const int MaxUnitRanges = 32;

    // Counters of a dispatch, each in its own cache line: the next unit of each range, the next unit of the preparation of each range, and the completed units of the preparation.
    private const int CounterStride = 8, PrepareCounters = MaxUnitRanges * CounterStride, PreparedCounter = 2 * PrepareCounters;

    private byte* _unitBuffers;
    private long _unitBufferStride;
    private int _unitBufferWorkers;
    private long* _unitCounters;

    private struct UnitDispatch
    {
        public delegate*<void*, int, byte*, void> Compute, Commit, Prepare, CommitPrepared;
        public void* Task;
        public int TaskBytes;
        public int Units, PrepareUnits, Ranges;
        public long* Counters;
        public long* Lines;
        public byte* Buffers;
        public long BufferStride;
        public int SleepEveryNthUnit;
        public WeightGroup* Weights;
        public LookAhead* Ahead;
        public long Epoch;
    }

    /// <summary>Number of units that a caller completed in place of a late worker.</summary>
    internal long RepeatedUnits { get; private set; }

    /// <summary>For tests: a worker sleeps before it commits a unit with a multiple of this number, so that the caller takes this unit. 0: off.</summary>
    internal int SleepEveryNthUnit { get; set; }

    /// <summary>For tests: the caller sleeps after it has seen the unit of a late worker, and before it takes this unit.</summary>
    internal bool SleepBeforeTaking { get; set; }

    private void AllocateUnitMemory()
    {
        GrowUnitBuffers(MaxUnitResultBytes, _maxWorkers);
        // An additional line before and after the counters keeps the neighbors away.
        _unitCounters = (long*)NativeMemory.AlignedAlloc((PreparedCounter + 3 * CounterStride) * sizeof(long), 64) + CounterStride;
    }

    /// <summary>
    /// Hands out the units of one phase of a dispatch. A worker claims the units of its own range first, then those of the ranges after it.
    /// </summary>
    private struct UnitClaims(long* counters, int units, int ranges, int home)
    {
        private readonly int _ranges = ranges, _perRange = units / ranges;
        private int _range = home, _open = ranges;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool TryNext(out int unit)
        {
            for (; _open > 0; _open--, _range = _range + 1 == _ranges ? 0 : _range + 1)
            {
                var next = counters + _range * CounterStride;
                if (_ranges > 1 && Volatile.Read(ref *next) >= _perRange) continue; // Keeps the line of an empty range shared
                var claimed = Interlocked.Increment(ref *next) - 1;
                if (claimed >= _perRange) continue;
                unit = _range * _perRange + (int)claimed;
                return true;
            }
            unit = 0;
            return false;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void GrowUnitBuffers(long resultBytes, int workers)
    {
        // The stride is no multiple of 4 KB, because of the cache sets.
        var stride = UnitResultOffset + ((resultBytes + 4095) & ~4095L);
        var buffers = (byte*)NativeMemory.AlignedAlloc((nuint)(workers * stride), 64);
        for (var w = 0; w < workers; w++)
            *(long**)(buffers + w * stride + UnitResultOffset - sizeof(long*)) = w == 0 ? null : _workerDone + w * WorkerDoneStrideLongs + UnitSlot;
        WaitForLateWorkers(); // They still use the old buffers.
        NativeMemory.AlignedFree(_unitBuffers);
        _unitBuffers = buffers;
        _unitBufferStride = stride;
        _unitBufferWorkers = workers;
    }

    private static long* SlotOf(byte* buffer) => *(long**)(buffer - sizeof(long*));

    /// <summary>
    /// True if <paramref name="buffer"/> belongs to the caller of the dispatch. Nobody takes a unit from the caller, so its compute function can write to the destination directly.
    /// </summary>
    public static bool IsCallerBuffer(byte* buffer) => SlotOf(buffer) == null;

    /// <summary>
    /// For a compute function with a large result: write a part of the result to its destination between this call and <see cref="EndPartialCommit"/>. False if the caller
    /// has taken the unit; the function must then return. The caller computes a taken unit from its start and writes the same parts again.
    /// </summary>
    public static bool TryBeginPartialCommit(byte* buffer)
    {
        var slot = SlotOf(buffer);
        if (slot == null) return true;
        var current = Volatile.Read(ref *slot);
        return current > 0 && Interlocked.CompareExchange(ref *slot, ~current, current) == current;
    }

    public static void EndPartialCommit(byte* buffer)
    {
        var slot = SlotOf(buffer);
        if (slot != null) Volatile.Write(ref *slot, ~*slot);
    }

    /// <summary>
    /// Run <paramref name="units"/> independent units on up to <paramref name="threads"/> workers. The caller must own the pool. For each unit,
    /// <paramref name="compute"/>(task, unit, buffer) writes its result to a private buffer, and <paramref name="commit"/> with the same
    /// arguments copies it to its destination. Each unit is committed exactly once, before this method returns.
    /// <para>
    /// The optional <paramref name="prepare"/> and <paramref name="commitPrepared"/> are the same for units that must be complete before all others start.
    /// </para>
    /// <para>
    /// With <paramref name="canRepeat"/>, the caller takes the unit of a worker that does not finish it in time, and computes it again. The worker discards its own
    /// result, possibly long after this method has returned. Thus <paramref name="compute"/> must then be a pure function that does not throw, and all native memory
    /// that it reads, except the task description itself, must stay allocated until <see cref="WaitForLateWorkers"/> has returned. The content of that memory may
    /// change. Managed arrays that it reads must be in <paramref name="inputs"/>: they stay pinned until the worker is done. <paramref name="canRepeatPrepare"/> is
    /// the same for <paramref name="prepare"/>. The caller takes a unit after <paramref name="maxLateMicroseconds"/> at the latest. This time must be longer than a
    /// normal unit.
    /// </para>
    /// <para>
    /// <paramref name="taskBytes"/>: bytes of <paramref name="task"/> that the units use, from its start (0: all). <paramref name="resultBytes"/>: bytes of the private
    /// buffer. <paramref name="ranges"/>: number of ranges of equal length in <paramref name="units"/> and in <paramref name="prepareUnits"/>. The workers begin at
    /// different ranges and stay there while a range has units, so that the data of a range stays in their caches.
    /// </para>
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void RunUnitsOwned<TTask>(
        int threads, int units, delegate*<void*, int, byte*, void> compute, delegate*<void*, int, byte*, void> commit, ref TTask task, bool canRepeat,
        ReadOnlySpan<Array> inputs = default, int taskBytes = 0, long resultBytes = MaxUnitResultBytes, int maxLateMicroseconds = MaxLateMicroseconds,
        delegate*<void*, int, byte*, void> prepare = null, delegate*<void*, int, byte*, void> commitPrepared = null, int prepareUnits = 0, bool canRepeatPrepare = false, int ranges = 1,
        WeightGroup* weights = null)
        where TTask : unmanaged
    {
        fixed (TTask* pTask = &task)
            RunUnitsOwned(threads, units, compute, commit, pTask, taskBytes == 0 ? sizeof(TTask) : taskBytes, canRepeat, inputs, resultBytes, maxLateMicroseconds, prepare, commitPrepared, prepareUnits, canRepeatPrepare, ranges, weights);
    }

    [DoesNotReturn, MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowTaskTooLarge() => throw new ArgumentException("The task description is too large.", "task");

    [DoesNotReturn, MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowTooManyInputs() => throw new ArgumentException("Too many input arrays.", "inputs");

    [DoesNotReturn, MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowInvalidRanges() => throw new ArgumentOutOfRangeException("ranges");

    // Not generic, so that the start of a program compiles it once and not for each type of a task.
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunUnitsOwned(
        int threads, int units, delegate*<void*, int, byte*, void> compute, delegate*<void*, int, byte*, void> commit, void* task, int taskBytes, bool canRepeat,
        ReadOnlySpan<Array> inputs, long resultBytes, int maxLateMicroseconds,
        delegate*<void*, int, byte*, void> prepare, delegate*<void*, int, byte*, void> commitPrepared, int prepareUnits, bool canRepeatPrepare, int ranges, WeightGroup* weights)
    {
        if ((uint)taskBytes > MaxUnitTaskBytes) ThrowTaskTooLarge();
        if (inputs.Length > MaxUnitInputs) ThrowTooManyInputs();
        if ((uint)(ranges - 1) >= MaxUnitRanges) ThrowInvalidRanges();
        if (ranges > 1 && (units % ranges != 0 || (prepareUnits > 0 && prepareUnits % ranges != 0))) ThrowInvalidRanges();
        var n = Math.Clamp(Math.Min(threads, units), 1, _maxWorkers);
        if (resultBytes > _unitBufferStride - UnitResultOffset) GrowUnitBuffers(Math.Max(resultBytes, _unitBufferStride * 3 / 2), n);
        else if (n > _unitBufferWorkers) GrowUnitBuffers(_unitBufferStride - UnitResultOffset, n);
        var buffer = _unitBuffers + UnitResultOffset;
        if (n == 1)
        {
            for (var u = 0; u < prepareUnits; u++)
            {
                prepare(task, u, buffer);
                commitPrepared(task, u, buffer);
            }
            for (var u = 0; u < units; u++)
            {
                compute(task, u, buffer);
                commit(task, u, buffer);
            }
            return;
        }

        for (var r = 0; r < ranges; r++) _unitCounters[r * CounterStride] = 0;
        if (prepareUnits > 0)
        {
            for (var r = 0; r < ranges; r++) _unitCounters[PrepareCounters + r * CounterStride] = 0;
            _unitCounters[PreparedCounter] = 0;
        }
        var dispatch = new UnitDispatch
        {
            Compute = compute, Commit = commit, Prepare = prepare, CommitPrepared = commitPrepared, Task = task, TaskBytes = taskBytes, Units = units, PrepareUnits = prepareUnits, Ranges = ranges,
            Counters = _unitCounters, Lines = _workerDone, Buffers = _unitBuffers, BufferStride = _unitBufferStride, SleepEveryNthUnit = SleepEveryNthUnit,
            Weights = weights, Ahead = _ahead, Epoch = *_aheadEpoch
        };
        var generation = Publish(n, &UnitWorker, &dispatch);

        Exception callerException = null;
        var maxLate = Stopwatch.Frequency / 1_000_000 * maxLateMicroseconds;
        var time = 0L;
        var fastest = long.MaxValue;
        try
        {
            if (prepareUnits > 0) PrepareAsCaller(n, generation, ref dispatch, buffer, canRepeatPrepare ? maxLate : -1, inputs);
            var claims = new UnitClaims(_unitCounters, units, ranges, 0);
            if (canRepeat)
            {
                time = Stopwatch.GetTimestamp();
                while (claims.TryNext(out var unit))
                {
                    compute(task, unit, buffer);
                    commit(task, unit, buffer);
                    var now = Stopwatch.GetTimestamp();
                    fastest = Math.Min(fastest, now - time);
                    time = now;
                }
            }
            else
            {
                while (claims.TryNext(out var unit))
                {
                    compute(task, unit, buffer);
                    commit(task, unit, buffer);
                }
            }
        }
        catch (Exception ex)
        {
            callerException = ex;
            canRepeat = false;
        }

        if (weights != null) AdvanceLookAhead(_ahead, weights, 0, n, dispatch.Epoch);
        // All units are claimed, so a worker that has not entered is not necessary, and each other worker holds one unit at most.
        var late = canRepeat ? LateTime(time, fastest, maxLate) : long.MaxValue;
        for (var w = 1; w < n; w++)
        {
            var line = _workerDone + w * WorkerDoneStrideLongs;
            if (Volatile.Read(ref *line) == generation || TryClose(line, generation)) continue;
            try
            {
                FinishWorker(w, line, generation, ref dispatch, buffer, late, inputs);
            }
            catch (Exception ex)
            {
                // From a unit that the caller has taken. Its worker has no part in the dispatch any more, but the others have.
                callerException ??= ex;
                late = long.MaxValue;
            }
        }
        ThrowIfFailed(callerException);
    }

    /// <summary>The time from which on a worker is late, if the caller has completed its last unit at <paramref name="time"/>.</summary>
    private static long LateTime(long time, long fastest, long maxLate) =>
        time + Math.Clamp(fastest == long.MaxValue ? 0 : fastest + fastest / 2, s_minLateTicks, maxLate);

    /// <summary>Wait until the worker has left the dispatch, or take its unit when it is late.</summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private void FinishWorker(int workerId, long* line, long generation, ref UnitDispatch dispatch, byte* buffer, long late, ReadOnlySpan<Array> inputs)
    {
        var spins = 0;
        var done = Volatile.Read(ref *line);
        if (done != generation && Volatile.Read(ref line[UnitSlot]) != TakenUnit) LoadAhead(0, ref *line, done, late);
        while (Volatile.Read(ref *line) != generation)
        {
            var current = Volatile.Read(ref line[UnitSlot]);
            if (current == TakenUnit) return; // Also if this happened in the preparation
            if (IsEarly(late)) continue;
            if (late == long.MaxValue || !TryTakeUnit(workerId, line, current, generation, ref dispatch, buffer, inputs)) WaitStep(ref spins);
        }
    }

    /// <summary>
    /// True, after a short pause, while <paramref name="late"/> is in the future. A wait with a limit must not yield: on a loaded computer, the processor comes back
    /// only after a complete time slice of another program, which is much longer than the limit.
    /// </summary>
    private static bool IsEarly(long late)
    {
        if (late == long.MaxValue || Stopwatch.GetTimestamp() >= late) return false;
        if (X86Base.IsSupported) X86Base.Pause();
        return true;
    }

    /// <summary>
    /// Take the unit of a late worker and complete it. False if the worker does not hold this unit any more, or if <paramref name="current"/>, the value that the caller has
    /// read from the slot, is not a unit that the caller can take. The slot can have the next unit already, and during the preparation the caller must not compute that one.
    /// </summary>
    private bool TryTakeUnit(int workerId, long* line, long current, long generation, ref UnitDispatch dispatch, byte* buffer, ReadOnlySpan<Array> inputs)
    {
        if (SleepBeforeTaking) Thread.Sleep(1);
        var workerMemory = dispatch.Buffers + workerId * dispatch.BufferStride;
        if (current <= 0 || !PinInputs(workerMemory, inputs)) return false;
        Volatile.Write(ref line[LateSlot], generation);
        // The exchange decides who commits. If it fails, the worker has just finished its unit.
        if (Interlocked.CompareExchange(ref line[UnitSlot], TakenUnit, current) != current)
        {
            ReleaseInputs(workerMemory);
            return false;
        }

        RepeatedUnits++;
        var unit = (int)current - 1;
        if (unit < dispatch.Units)
        {
            dispatch.Compute(dispatch.Task, unit, buffer);
            dispatch.Commit(dispatch.Task, unit, buffer);
            return true;
        }
        unit -= dispatch.Units;
        try
        {
            dispatch.Prepare(dispatch.Task, unit, buffer);
            dispatch.CommitPrepared(dispatch.Task, unit, buffer);
        }
        finally
        {
            Interlocked.Add(ref dispatch.Counters[PreparedCounter], (current >> 32) + 1); // Also after an exception: the workers wait for the full number.
        }
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void UnitWorker(int workerId, int threads, void* state)
    {
        // The caller waits for a worker that has entered and computes no unit. Thus the description is valid here, and the copy is valid until the end.
        var dispatch = *(UnitDispatch*)state;
        var task = dispatch.Buffers + workerId * dispatch.BufferStride;
        var buffer = task + UnitResultOffset;
        Unsafe.CopyBlockUnaligned(task, dispatch.Task, (uint)dispatch.TaskBytes);
        ref var current = ref dispatch.Lines[workerId * WorkerDoneStrideLongs + UnitSlot];
        var home = (int)((long)workerId * dispatch.Ranges / threads);
        var uncounted = 0L;
        try
        {
            var prepared = dispatch.PrepareUnits == 0;
            if (!prepared && !PrepareAsWorker(ref dispatch, ref current, task, buffer, home, ref uncounted)) return;
            var claims = new UnitClaims(dispatch.Counters, dispatch.Units, dispatch.Ranges, home);
            while (claims.TryNext(out var unit))
            {
                // From here on, the caller can take this unit, also while the worker still waits for the preparation.
                Volatile.Write(ref current, unit + 1);
                if (prepared || WaitUntilPrepared(ref dispatch, ref current, unit + 1))
                {
                    prepared = true;
                    dispatch.Compute(task, unit, buffer);
                    if (dispatch.SleepEveryNthUnit != 0 && unit % dispatch.SleepEveryNthUnit == 0) Thread.Sleep(1);
                }
                if (!TryComplete(ref current, unit + 1, task)) return;
                dispatch.Commit(task, unit, buffer);
            }
            if (dispatch.Weights != null) AdvanceLookAhead(dispatch.Ahead + workerId, dispatch.Weights, workerId, threads, dispatch.Epoch);
        }
        catch
        {
            // If the caller has taken the unit, it computes the unit again, and possibly has left the dispatch: this exception has no meaning any more.
            var unit = Volatile.Read(ref current);
            if (!TryComplete(ref current, unit == TakenUnit ? 0 : unit, task)) return;
            if (uncounted > 0) Interlocked.Add(ref dispatch.Counters[PreparedCounter], uncounted); // The others wait for the full number.
            throw;
        }
    }

    /// <summary>
    /// Give up a unit in order to commit it. False if the caller has taken it, and possibly has left the dispatch: then only the private memory of the worker is still valid.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryComplete(ref long current, long value, byte* workerMemory)
    {
        if (Interlocked.CompareExchange(ref current, 0, value) == value) return true;
        ReleaseInputs(workerMemory);
        Volatile.Write(ref current, 0);
        return false;
    }

    /// <summary>
    /// Run units of the preparation until none is left, then add their number to the counter of the completed ones. False if the caller has taken a unit: it adds them.
    /// Until then, <paramref name="uncounted"/> is the number of units that this worker has claimed.
    /// </summary>
    private static bool PrepareAsWorker(ref UnitDispatch dispatch, ref long current, byte* task, byte* buffer, int home, ref long uncounted)
    {
        var claims = new UnitClaims(dispatch.Counters + PrepareCounters, dispatch.PrepareUnits, dispatch.Ranges, home);
        while (claims.TryNext(out var unit))
        {
            var value = uncounted++ << 32 | (uint)(dispatch.Units + unit + 1);
            Volatile.Write(ref current, value);
            dispatch.Prepare(task, unit, buffer);
            if (dispatch.SleepEveryNthUnit != 0 && unit % dispatch.SleepEveryNthUnit == 0) Thread.Sleep(1);
            if (!TryComplete(ref current, value, task)) return false;
            dispatch.CommitPrepared(task, unit, buffer);
        }
        if (uncounted > 0) Interlocked.Add(ref dispatch.Counters[PreparedCounter], uncounted);
        uncounted = 0;
        return true;
    }

    /// <summary>The part of the caller in the preparation. Returns when all of its units are complete. A negative <paramref name="maxLate"/>: do not take units of late workers.</summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private void PrepareAsCaller(int threads, long generation, ref UnitDispatch dispatch, byte* buffer, long maxLate, ReadOnlySpan<Array> inputs)
    {
        var time = Stopwatch.GetTimestamp();
        var fastest = long.MaxValue;
        var count = 0;
        try
        {
            var claims = new UnitClaims(dispatch.Counters + PrepareCounters, dispatch.PrepareUnits, dispatch.Ranges, 0);
            while (claims.TryNext(out var unit))
            {
                count++;
                dispatch.Prepare(dispatch.Task, unit, buffer);
                dispatch.CommitPrepared(dispatch.Task, unit, buffer);
                var now = Stopwatch.GetTimestamp();
                fastest = Math.Min(fastest, now - time);
                time = now;
            }
        }
        finally
        {
            if (count > 0) Interlocked.Add(ref dispatch.Counters[PreparedCounter], count);
        }

        var late = maxLate >= 0 ? LateTime(time, fastest, maxLate) : long.MaxValue;
        var spins = 0;
        while (Volatile.Read(ref dispatch.Counters[PreparedCounter]) < dispatch.PrepareUnits)
        {
            if (IsEarly(late)) continue;
            for (var w = 1; w < threads && late != long.MaxValue; w++)
            {
                var line = _workerDone + w * WorkerDoneStrideLongs;
                var current = Volatile.Read(ref line[UnitSlot]);
                if ((int)current > dispatch.Units) TryTakeUnit(w, line, current, generation, ref dispatch, buffer, inputs);
            }
            WaitStep(ref spins);
        }
    }

    /// <summary>Wait until the preparation is complete. False if the caller takes the unit of this worker in the meantime.</summary>
    private static bool WaitUntilPrepared(ref UnitDispatch dispatch, ref long current, long unit)
    {
        var spins = 0;
        while (Volatile.Read(ref dispatch.Counters[PreparedCounter]) < dispatch.PrepareUnits)
        {
            if (Volatile.Read(ref current) != unit) return false;
            WaitStep(ref spins);
        }
        return true;
    }

    /// <summary>Keep the input arrays in place for a worker that reads them after its dispatch. Whoever loses the exchange releases them. False: out of memory.</summary>
    private static bool PinInputs(byte* workerMemory, ReadOnlySpan<Array> inputs)
    {
        var pins = (nint*)(workerMemory + UnitInputsOffset);
        *pins = 0;
        try
        {
            foreach (var array in inputs)
            {
                pins[*pins + 1] = GCHandle.ToIntPtr(GCHandle.Alloc(array, GCHandleType.Pinned));
                ++*pins;
            }
            return true;
        }
        catch (OutOfMemoryException)
        {
            ReleaseInputs(workerMemory);
            return false;
        }
    }

    private static void ReleaseInputs(byte* workerMemory)
    {
        for (var pins = (nint*)(workerMemory + UnitInputsOffset); *pins > 0; --*pins) GCHandle.FromIntPtr(pins[*pins]).Free();
    }

    /// <summary>
    /// Wait until no worker computes a unit that its caller has taken. Call this before memory is released that units read, for example the weights of a model.
    /// </summary>
    public void WaitForLateWorkers()
    {
        for (var w = 1; w < _maxWorkers; w++)
        {
            var line = _workerDone + w * WorkerDoneStrideLongs;
            var generation = Volatile.Read(ref line[LateSlot]);
            var spins = 0;
            while (Volatile.Read(ref *line) < generation) WaitStep(ref spins);
        }
    }
}
