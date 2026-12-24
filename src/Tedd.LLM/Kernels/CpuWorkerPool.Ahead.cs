// Purpose: load the weights of the next operations while a worker waits.
// Responsibilities: keep the position of each worker in the sequence of the weights, load the part of the worker into the L2 cache of its core, and stop before weights are released.
// Design intent: decode is limited by the memory bandwidth, but the memory bus is idle in the serial steps of the caller, at the end of each dispatch, and in operations
// without weights. The loads are normal loads and no prefetches: the processor drops most prefetches while the memory bus is busy.
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Kernels;

/// <summary>One matrix of an operation. <see cref="FirstRow"/> is its position in the row sequence of all matrices of the operation.</summary>
internal unsafe struct WeightRange
{
    public byte* W;
    public long RowBytes;
    public int FirstRow, Rows;
}

[InlineArray(MaxMatrices)]
internal struct WeightRanges
{
    public const int MaxMatrices = 4;
    private WeightRange _first;
}

/// <summary>The weights that one dispatch of a decode step reads, and a link to those of the next dispatch.</summary>
internal unsafe struct WeightGroup
{
    public WeightGroup* Next; // Never null: the last group of a step links to the first one.
    public WeightRanges Matrices;
    public int Count, TotalRows; // Of a pair: the rows of one matrix
    public bool Paired; // A unit reads the same rows of two matrices.
}

/// <summary>All weight groups of a model, in the order of a decode step. The groups are in native memory, because the workers read them after the dispatch.</summary>
internal sealed unsafe class WeightSequence : IDisposable
{
    private readonly List<(bool Paired, GgufTensorInfo[] Matrices)> _dispatches = [];
    private WeightGroup* _groups;

    /// <summary>Append the matrices of the next dispatch, in the order of its rows. Null: the model does not have this matrix. <paramref name="paired"/>: see <see cref="WeightGroup.Paired"/>.</summary>
    public void Add(bool paired, params ReadOnlySpan<GgufTensorInfo> matrices)
    {
        var present = new List<GgufTensorInfo>(matrices.Length);
        foreach (var w in matrices)
            if (w != null) present.Add(w);
        if (present.Count > 1 || (present.Count == 1 && present[0].Ne1 >= CpuTensorOps.MinDispatchRows)) _dispatches.Add((paired && present.Count == 2, [.. present]));
    }

    public int Count => _dispatches.Count;

    /// <summary>Connect the groups to their tensors. After the last group, the first one of the next step follows.</summary>
    public void Link()
    {
        if (_dispatches.Count < 2) return;
        var bytes = (nuint)(_dispatches.Count * sizeof(WeightGroup));
        _groups = (WeightGroup*)NativeMemory.AlignedAlloc(bytes, 64);
        NativeMemory.Clear(_groups, bytes);
        for (var i = 0; i < _dispatches.Count; i++)
        {
            var (paired, matrices) = _dispatches[i];
            ref var group = ref _groups[i];
            group.Next = _groups + (i + 1) % _dispatches.Count;
            group.Paired = paired;
            var interleaved = !paired || Array.TrueForAll(matrices, CpuTensorOps.HasInterleaved);
            foreach (var w in matrices)
            {
                var rows = checked((int)w.Ne1);
                var copy = interleaved && CpuTensorOps.HasInterleaved(w);
                group.Matrices[group.Count++] = new WeightRange
                {
                    W = copy ? w.Interleaved : w.DataPointer, RowBytes = copy ? w.InterleavedRowBytes : w.RowBytes, FirstRow = paired ? 0 : group.TotalRows, Rows = rows
                };
                if (!paired || group.Count == 1) group.TotalRows += rows;
            }
            matrices[0].Group = _groups + i;
        }
    }

    /// <summary>Call this before the weights are released.</summary>
    public void Dispose()
    {
        if (_groups == null) return;
        foreach (var (_, matrices) in _dispatches) matrices[0].Group = null;
        CpuWorkerPool.Shared.StopLookAhead();
        NativeMemory.AlignedFree(_groups);
        _groups = null;
    }
}

internal sealed unsafe partial class CpuWorkerPool
{
    /// <summary>Rows that the division into units does not separate.</summary>
    public const int UnitRowGroup = 8;

    /// <summary>
    /// Bytes that a worker loads before the dispatches that need them. 0: no look-ahead. With more than 128 KB, decode is slower: these loads delay the workers that still
    /// compute, and a part of the rows then goes to another worker.
    /// </summary>
    internal static long LookAheadBytes = 64 * 1024;

    // The position of a worker in the weight sequence. Only the worker itself writes it.
    [StructLayout(LayoutKind.Sequential, Size = 192)]
    private struct LookAhead
    {
        public byte* Next0, End0, Next1, End1; // The rest of the open matrix, or of both matrices of a pair
        public WeightGroup* Group; // The group of the open matrix
        public WeightGroup* First; // The group of the next dispatch
        public int Matrix, Threads; // The next matrix of the group, and the number of parts
        public long Budget; // Bytes that the worker can still load before the next dispatch
        public long Epoch;
        public long Loading; // Not 0 while the worker reads weights without a dispatch
        public long InOrder; // For tests: number of dispatches that the look-ahead expected
    }

    private LookAhead* _ahead;
    private long* _aheadEpoch; // Each change ends the look-ahead of all workers.

    private void AllocateLookAhead()
    {
        // Each worker has its own cache lines, and so has the epoch.
        var bytes = (nuint)((_maxWorkers + 1) * sizeof(LookAhead));
        _ahead = (LookAhead*)NativeMemory.AlignedAlloc(bytes, 64);
        NativeMemory.Clear(_ahead, bytes);
        _aheadEpoch = &_ahead[_maxWorkers].Epoch;
    }

    /// <summary>For tests: number of dispatches that came in the order of their weight sequence.</summary>
    internal long DispatchesInOrder => _ahead[0].InOrder;

    /// <summary>Number of workers of a dispatch with <paramref name="threads"/> threads and enough units.</summary>
    public int WorkersFor(int threads) => Math.Clamp(threads, 1, _maxWorkers);

    /// <summary>First row of part <paramref name="part"/> when <paramref name="rows"/> rows are divided into <paramref name="parts"/> parts.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int FirstRowOf(int part, int parts, int rows) =>
        Math.Min(rows, (int)((long)part * ((rows + UnitRowGroup - 1) / UnitRowGroup) / parts) * UnitRowGroup);

    /// <summary>The worker has completed its part of the dispatch of <paramref name="executed"/>: the look-ahead continues with the groups after it.</summary>
    private static void AdvanceLookAhead(LookAhead* a, WeightGroup* executed, int workerId, int threads, long epoch)
    {
        var expected = a->First == executed && a->Threads == threads && a->Epoch == epoch;
        if (expected) a->InOrder++;
        if (expected && a->Group != executed)
        {
            // The worker has loaded this group completely, and is in a later one.
            a->Budget += BytesOf(executed, workerId, threads);
        }
        else
        {
            a->Group = executed->Next;
            a->Matrix = 0;
            a->Next0 = a->End0 = a->Next1 = a->End1 = null;
            a->Threads = threads;
            a->Budget = LookAheadBytes;
            a->Epoch = epoch;
        }
        a->First = executed->Next;
    }

    /// <summary>
    /// Load weights while <paramref name="signal"/> has the value <paramref name="old"/>, until the look-ahead is complete or the time is <paramref name="until"/>.
    /// Only the worker itself calls this method.
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void LoadAhead(int workerId, ref long signal, long old, long until = long.MaxValue)
    {
        var a = _ahead + workerId;
        if (a->Group == null || a->Budget <= 0) return;
        // The exchange is also a barrier: either StopLookAhead sees this worker, or the worker sees the new epoch.
        Interlocked.Exchange(ref a->Loading, 1);
        while (Volatile.Read(ref *_aheadEpoch) == a->Epoch && Volatile.Read(ref signal) == old && a->Budget > 0)
        {
            if (a->Next0 >= a->End0 && a->Next1 >= a->End1) OpenNextMatrix(a, workerId);
            a->Budget -= Load(ref a->Next0, a->End0) + Load(ref a->Next1, a->End1);
            if (until != long.MaxValue && Stopwatch.GetTimestamp() >= until) break;
        }
        Volatile.Write(ref a->Loading, 0);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Load(ref byte* next, byte* end)
    {
        var p = next;
        if (p >= end) return 0;
        Volatile.Read(ref *p);
        if (p + 64 < end) Volatile.Read(ref p[64]);
        next = p + 128;
        return (int)Math.Min(128, end - p);
    }

    /// <summary>Continue with the part of this worker of the next matrix. The sequence is a ring, and at least the group that was executed last has rows for each worker.</summary>
    private static void OpenNextMatrix(LookAhead* a, int workerId)
    {
        while (true)
        {
            var group = a->Group;
            if (a->Matrix >= group->Count)
            {
                a->Group = group->Next;
                a->Matrix = 0;
                continue;
            }
            PartOf(group, workerId, a->Threads, out var first, out var end);
            ref var m = ref group->Matrices[a->Matrix++];
            OpenRows(ref m, first, end, out a->Next0, out a->End0);
            if (group->Paired) OpenRows(ref group->Matrices[a->Matrix++], first, end, out a->Next1, out a->End1);
            if (a->Next0 < a->End0) return;
        }
    }

    /// <summary>The rows that a worker computes first in the dispatch of a group.</summary>
    private static void PartOf(WeightGroup* group, int workerId, int threads, out int first, out int end)
    {
        first = FirstRowOf(workerId, threads, group->TotalRows);
        end = FirstRowOf(workerId + 1, threads, group->TotalRows);
    }

    private static void OpenRows(ref WeightRange m, int first, int end, out byte* next, out byte* last)
    {
        first = Math.Clamp(first - m.FirstRow, 0, m.Rows);
        next = m.W + first * m.RowBytes;
        last = m.W + Math.Clamp(end - m.FirstRow, first, m.Rows) * m.RowBytes;
    }

    private static long BytesOf(WeightGroup* group, int workerId, int threads)
    {
        PartOf(group, workerId, threads, out var first, out var end);
        var bytes = 0L;
        for (var i = 0; i < group->Count; i++)
        {
            OpenRows(ref group->Matrices[i], first, end, out var next, out var last);
            bytes += last - next;
        }
        return bytes;
    }

    /// <summary>End the look-ahead of all workers, and wait until none of them reads weights without a dispatch. Call this before weights are released.</summary>
    public void StopLookAhead()
    {
        Interlocked.Increment(ref *_aheadEpoch);
        for (var w = 0; w < _maxWorkers; w++)
        {
            var spins = 0;
            while (Volatile.Read(ref _ahead[w].Loading) != 0) WaitStep(ref spins);
        }
    }
}
