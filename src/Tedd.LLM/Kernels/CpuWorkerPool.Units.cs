// Purpose: dispatch of an operation that consists of independent units, with a second computation of a unit whose worker lost its processor.
// Responsibilities: hand out the units, keep the result of a unit private until its worker commits it, and complete the unit of a late worker on the caller.
// Design intent: on a loaded computer the OS stops one or two workers per token for several milliseconds, and without the second computation all others wait for
// them (35 to 67 % of the decode time). The protocol writes only to the cache line of the worker itself, so that it has no measurable cost on a quiet computer.
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Tedd.LLM.Kernels;

internal sealed unsafe partial class CpuWorkerPool
{
    /// <summary>Largest result of one unit, in bytes.</summary>
    public const int MaxUnitResultBytes = 16 * 1024;
    private const int MaxUnitTaskBytes = 1536;
    private const int MaxUnitInputs = 64;

    // Private memory of a worker: the result, the copy of the task description, and the number and handles of the pinned inputs. No multiple of 4 KB, because of the cache sets.
    private const int UnitInputsOffset = MaxUnitResultBytes + MaxUnitTaskBytes;
    private const int UnitBufferStride = UnitInputsOffset + (MaxUnitInputs + 8) * 8;

    // Third long of a worker line: 0 when the worker computes no unit, u + 1 while it computes unit u, and TakenUnit after the caller has completed that unit.
    private const int UnitSlot = 2;
    private const long TakenUnit = -1;

    // Fourth long of a worker line: the last generation that the caller completed without this worker. The worker can still read the inputs of its unit.
    private const int LateSlot = 3;

    // The caller computes the unit of another worker after 1.5 times its own fastest unit, within these limits.
    private static readonly long s_minLateTicks = Stopwatch.Frequency / 200_000; // 5 us
    private static readonly long s_maxLateTicks = Stopwatch.Frequency / 10_000; // 100 us

    private byte* _unitBuffers;
    private long* _nextUnit;

    private struct UnitDispatch
    {
        public delegate*<void*, int, byte*, void> Compute, Commit;
        public void* Task;
        public int TaskBytes;
        public int Units;
        public long* NextUnit;
        public long* Lines;
        public byte* Buffers;
    }

    private void AllocateUnitMemory()
    {
        _unitBuffers = (byte*)NativeMemory.AlignedAlloc((nuint)_maxWorkers * UnitBufferStride, 64);
        _nextUnit = (long*)NativeMemory.AlignedAlloc(192, 64) + 8; // One cache line without neighbors
        *_nextUnit = 0;
    }

    /// <summary>
    /// Run <paramref name="units"/> independent units on up to <paramref name="threads"/> workers. The caller must own the pool. For each unit,
    /// <paramref name="compute"/>(task, unit, buffer) writes up to <see cref="MaxUnitResultBytes"/> to a private buffer, and <paramref name="commit"/> with the same
    /// arguments copies them to their destination. Each unit is committed exactly once, before this method returns.
    /// <para>
    /// With <paramref name="canRepeat"/>, the caller computes a unit again when its worker does not finish it in time. The first of the two results is committed, and
    /// the worker discards the other one, possibly long after this method has returned. Thus <paramref name="compute"/> must then be a pure function that does not
    /// throw, and all native memory that it reads, except the task description itself, must stay allocated until <see cref="WaitForLateWorkers"/> has returned.
    /// The content of that memory may change. Managed arrays that it reads must be in <paramref name="inputs"/>: they stay pinned until the worker is done.
    /// </para>
    /// </summary>
    /// <param name="taskBytes">Bytes of <paramref name="task"/> that the units use, from its start. 0: all.</param>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void RunUnitsOwned<TTask>(
        int threads, int units, delegate*<void*, int, byte*, void> compute, delegate*<void*, int, byte*, void> commit, ref TTask task, bool canRepeat,
        ReadOnlySpan<Array> inputs = default, int taskBytes = 0)
        where TTask : unmanaged
    {
        if (taskBytes == 0) taskBytes = sizeof(TTask);
        if (taskBytes > MaxUnitTaskBytes) throw new ArgumentException("The task description is too large.", nameof(task));
        if (inputs.Length > MaxUnitInputs) throw new ArgumentException("Too many input arrays.", nameof(inputs));
        var n = Math.Clamp(Math.Min(threads, units), 1, _maxWorkers);
        var buffer = _unitBuffers;
        fixed (TTask* pTask = &task)
        {
            if (n == 1)
            {
                for (var u = 0; u < units; u++)
                {
                    compute(pTask, u, buffer);
                    commit(pTask, u, buffer);
                }
                return;
            }

            *_nextUnit = 0;
            var dispatch = new UnitDispatch
            {
                Compute = compute, Commit = commit, Task = pTask, TaskBytes = taskBytes, Units = units,
                NextUnit = _nextUnit, Lines = _workerDone, Buffers = _unitBuffers
            };
            var generation = Publish(n, &UnitWorker, &dispatch);

            Exception callerException = null;
            var time = Stopwatch.GetTimestamp();
            var fastest = long.MaxValue;
            try
            {
                while (true)
                {
                    var unit = Interlocked.Increment(ref *_nextUnit) - 1;
                    if (unit >= units) break;
                    compute(pTask, (int)unit, buffer);
                    commit(pTask, (int)unit, buffer);
                    var now = Stopwatch.GetTimestamp();
                    fastest = Math.Min(fastest, now - time);
                    time = now;
                }
            }
            catch (Exception ex)
            {
                callerException = ex;
                canRepeat = false;
            }

            // All units are claimed, so a worker that has not entered is not necessary, and each other worker holds one unit at most.
            var late = canRepeat ? time + Math.Clamp(fastest == long.MaxValue ? 0 : fastest + fastest / 2, s_minLateTicks, s_maxLateTicks) : long.MaxValue;
            for (var w = 1; w < n; w++)
            {
                var line = _workerDone + w * WorkerDoneStrideLongs;
                if (Volatile.Read(ref *line) != generation && !TryClose(line, generation))
                    FinishWorker(w, line, generation, ref dispatch, buffer, late, inputs);
            }
            ThrowIfFailed(callerException);
        }
    }

    /// <summary>Wait until the worker has left the dispatch, or complete its unit when it is late.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void FinishWorker(int workerId, long* line, long generation, ref UnitDispatch dispatch, byte* buffer, long late, ReadOnlySpan<Array> inputs)
    {
        var workerBuffer = dispatch.Buffers + (long)workerId * UnitBufferStride;
        var spins = 0;
        while (Volatile.Read(ref *line) != generation)
        {
            if (late != long.MaxValue && Stopwatch.GetTimestamp() >= late)
            {
                var current = Volatile.Read(ref line[UnitSlot]);
                if (current > 0 && PinInputs(workerBuffer, inputs))
                {
                    dispatch.Compute(dispatch.Task, (int)current - 1, buffer);
                    Volatile.Write(ref line[LateSlot], generation);
                    // The exchange decides who commits. If it fails, the worker has just finished, and no unit is left for it.
                    if (Interlocked.CompareExchange(ref line[UnitSlot], TakenUnit, current) == current)
                    {
                        dispatch.Commit(dispatch.Task, (int)current - 1, buffer);
                        return;
                    }
                    ReleaseInputs(workerBuffer);
                }
            }
            WaitStep(ref spins);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void UnitWorker(int workerId, int threads, void* state)
    {
        // The caller waits for a worker that has entered and computes no unit. Thus the description is valid here, and the copy is valid until the end.
        var dispatch = *(UnitDispatch*)state;
        var buffer = dispatch.Buffers + (long)workerId * UnitBufferStride;
        var task = buffer + MaxUnitResultBytes;
        Unsafe.CopyBlockUnaligned(task, dispatch.Task, (uint)dispatch.TaskBytes);
        ref var current = ref dispatch.Lines[workerId * WorkerDoneStrideLongs + UnitSlot];
        while (true)
        {
            var unit = Interlocked.Increment(ref *dispatch.NextUnit) - 1;
            if (unit >= dispatch.Units) return;
            Volatile.Write(ref current, unit + 1);
            dispatch.Compute(task, (int)unit, buffer);
            if (Interlocked.CompareExchange(ref current, 0, unit + 1) != unit + 1)
            {
                // The caller has completed this unit and has left the dispatch: only the private copies are still valid.
                ReleaseInputs(buffer);
                Volatile.Write(ref current, 0);
                return;
            }
            dispatch.Commit(task, (int)unit, buffer);
        }
    }

    /// <summary>Keep the input arrays in place for a worker that reads them after its dispatch. Whoever loses the exchange releases them. False: out of memory.</summary>
    private static bool PinInputs(byte* workerBuffer, ReadOnlySpan<Array> inputs)
    {
        var pins = (nint*)(workerBuffer + UnitInputsOffset);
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
            ReleaseInputs(workerBuffer);
            return false;
        }
    }

    private static void ReleaseInputs(byte* workerBuffer)
    {
        for (var pins = (nint*)(workerBuffer + UnitInputsOffset); *pins > 0; --*pins) GCHandle.FromIntPtr(pins[*pins]).Free();
    }

    /// <summary>
    /// Wait until no worker computes a unit that its caller has already completed. Call this before memory is released that units read, for example the weights of a model.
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
