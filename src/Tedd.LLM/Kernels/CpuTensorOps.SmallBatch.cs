// Purpose: dispatch of the weight matrices for a batch below PackedGemm.MinTokens tokens (decode, speculation, small server batches).
// Responsibilities: divide the rows of one to four matrices, or of the gate and up pair, into units, and write the result of each unit in one step.
// Design intent: a unit only reads activations from the pool scratch and weights, so that the pool can compute it a second time when its worker loses the processor.
using System.Diagnostics;
using System.Runtime.CompilerServices;
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Kernels;

public static unsafe partial class CpuTensorOps
{
    private const int SmallBatchUnitRows = 32;

    /// <summary>The caller computes a single matrix with fewer rows without a dispatch.</summary>
    internal const int MinDispatchRows = 64;

    /// <summary>One matrix of a small-batch dispatch: Out[t, r] = X[t] * W[r] (+ Bias[r]).</summary>
    private struct SmallBatchMatrix
    {
        public byte* W;
        public long RowBytes;
        public float* Out;
        public float* Bias;
        public int M;
        public int FirstRow; // Position in the row sequence of all matrices of the dispatch
        public GgmlType Type;
    }

    [InlineArray(4)]
    private struct SmallBatchMatrices
    {
        private SmallBatchMatrix _first;
    }

    private struct SmallBatchTask
    {
        public SmallBatchMatrices Matrices;
        public float* X;
        public BlockQ8_1* Q81;
        public BlockQ8_K* Q8K;
        public int K;
        public int TokenCount;
        public int Count;
        public int TotalRows;
        public int UnitRows; // Largest number of rows of a unit
        public int Units; // 0: units of UnitRows rows
        public long Bytes;
        public bool NeedsQ8K, NeedsQ81, NeedsX; // The formats of the activations that the kernels read

        public void Add(GgufTensorInfo w, float* output, float* bias = null)
        {
            var rows = RowsFor(w, TokenCount);
            ref var p = ref Matrices[Count++];
            p.W = rows.Ptr;
            p.RowBytes = rows.RowBytes;
            p.Type = rows.Type;
            p.Out = output;
            p.Bias = bias;
            p.M = checked((int)w.Ne1);
            p.FirstRow = TotalRows;
            TotalRows += p.M;
            Bytes += p.M * p.RowBytes;
            NeedsQ8K |= CpuTensorOps.NeedsQ8K(w.Type, K);
            NeedsQ81 |= NeedsQ80(w.Type, K);
            NeedsX |= !InterleavedMatVec.IsTagged(p.Type); // Only some types have a kernel for GGUF rows and quantized activations.
        }
    }

    /// <summary>
    /// The activations of a small batch in scratch memory of the pool. The workers must not read <paramref name="x"/>, because a late worker still reads the activations
    /// after the dispatch, when the engine uses that memory for other data. The caller owns the pool.
    /// </summary>
    private static void CopySmallBatch(
        CpuWorkerPool pool, float* x, int tokenCount, int k, bool needsQ8K, bool needsQ81, bool needsX, out BlockQ8_K* q8k, out BlockQ8_1* q81, out float* copy)
    {
        var bytesK = needsQ8K ? ((long)tokenCount * (k / 256) * sizeof(BlockQ8_K) + 63) & ~63L : 0;
        var bytes1 = needsQ81 ? ((long)tokenCount * (k / 32) * sizeof(BlockQ8_1) + 63) & ~63L : 0;
        var bytesX = needsX ? (long)tokenCount * k * sizeof(float) : 0;
        var scratch = pool.GetAlignedScratchA((nuint)(bytesK + bytes1 + bytesX));
        q8k = needsQ8K ? (BlockQ8_K*)scratch : null;
        q81 = needsQ81 ? (BlockQ8_1*)(scratch + bytesK) : null;
        copy = needsX ? (float*)(scratch + bytesK + bytes1) : null;
        QuantizeSmallBatch(x, q8k, q81, tokenCount, k);
        if (needsX) Buffer.MemoryCopy(x, copy, bytesX, bytesX);
    }

    /// <summary>Run all rows of <paramref name="task"/> for the activations <paramref name="x"/>. The caller owns the pool. <paramref name="first"/>: the first matrix.</summary>
    private static void RunSmallBatch(CpuWorkerPool pool, float* x, ref SmallBatchTask task, int threads, GgufTensorInfo first)
    {
        CopySmallBatch(pool, x, task.TokenCount, task.K, task.NeedsQ8K, task.NeedsQ81, task.NeedsX, out task.Q8K, out task.Q81, out task.X);
        Debug.Assert((task.UnitRows + CpuWorkerPool.UnitRowGroup) * task.TokenCount * sizeof(float) <= CpuWorkerPool.MaxUnitResultBytes);
        var ranges = RangesFor(pool, threads, task.TotalRows);
        task.Units = ranges > 1 ? ranges * UnitsPerRange(ranges, task.TotalRows, task.Bytes, task.UnitRows) : 0;
        pool.RunUnitsOwned(threads, task.Units > 0 ? task.Units : (task.TotalRows + task.UnitRows - 1) / task.UnitRows, &ComputeRowsUnit, &CommitRowsUnit, ref task,
            canRepeat: true, ranges: ranges, weights: GroupOf(first, task.TotalRows, ranges));
    }

    /// <summary>The place of a dispatch in the weight sequence. Null if the units have other rows than the look-ahead of the workers.</summary>
    private static WeightGroup* GroupOf(GgufTensorInfo first, int rows, int ranges) => ranges > 1 && first.Group != null && first.Group->TotalRows == rows ? first.Group : null;

    private const int SmallBatchUnitBytes = 24 * 1024;

    /// <summary>One range of rows for each worker, so that it can load its weights before the dispatch. 1: no ranges, because there are too few rows or too many workers.</summary>
    private static int RangesFor(CpuWorkerPool pool, int threads, int rows)
    {
        var workers = pool.WorkersFor(threads);
        return workers <= CpuWorkerPool.MaxUnitRanges && rows >= workers * CpuWorkerPool.UnitRowGroup ? workers : 1;
    }

    // With small units, all workers end at nearly the same time, but each unit costs a claim and a copy.
    private static int UnitsPerRange(int ranges, int rows, long bytes, int maxRows)
    {
        var byBytes = (int)Math.Min(64, (bytes / ranges + SmallBatchUnitBytes - 1) / SmallBatchUnitBytes);
        var byRows = (rows + ranges * maxRows - 1) / (ranges * maxRows);
        return Math.Max(1, Math.Max(byBytes, byRows));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void RowsOfUnit(int unit, int units, int unitRows, int rows, out int first, out int end)
    {
        first = units == 0 ? unit * unitRows : CpuWorkerPool.FirstRowOf(unit, units, rows);
        end = units == 0 ? Math.Min(rows, first + unitRows) : CpuWorkerPool.FirstRowOf(unit + 1, units, rows);
    }

    // The result of a unit is [token, row of the unit].
    private static void ComputeRowsUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(SmallBatchTask*)task;
        RowsOfUnit(unit, s.Units, s.UnitRows, s.TotalRows, out var g0, out var g1);
        for (var i = 0; i < s.Count; i++)
        {
            ref var p = ref s.Matrices[i];
            var r0 = Math.Max(g0 - p.FirstRow, 0);
            var r1 = Math.Min(g1 - p.FirstRow, p.M);
            if (r0 < r1)
                ComputeSmallBatchRows(p.Type, p.W, p.RowBytes, s.X, s.Q81, s.Q8K, (float*)result + (p.FirstRow - g0), p.Bias, s.K, g1 - g0, s.TokenCount, r0, r1);
        }
    }

    private static void CommitRowsUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(SmallBatchTask*)task;
        RowsOfUnit(unit, s.Units, s.UnitRows, s.TotalRows, out var g0, out var g1);
        for (var i = 0; i < s.Count; i++)
        {
            ref var p = ref s.Matrices[i];
            var r0 = Math.Max(g0 - p.FirstRow, 0);
            var r1 = Math.Min(g1 - p.FirstRow, p.M);
            if (r0 >= r1) continue;
            CopyTokenRows((float*)result + (p.FirstRow - g0 + r0), g1 - g0, p.Out + r0, p.M, r1 - r0, s.TokenCount);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CopyTokenRows(float* source, int sourceStride, float* target, int targetStride, int rows, int tokenCount)
    {
        for (var t = 0; t < tokenCount; t++)
            new ReadOnlySpan<float>(source + (long)t * sourceStride, rows).CopyTo(new Span<float>(target + (long)t * targetStride, rows));
    }

    /// <summary>As <see cref="RunSmallBatch"/>, for the gate and up matrices with their activation. <paramref name="gate"/>: the first matrix.</summary>
    private static void RunSmallGateUp(CpuWorkerPool pool, float* x, ref FusedGateUpTask task, int threads, GgufTensorInfo gate, bool needsQ8K, bool needsQ81)
    {
        var needsX = !InterleavedMatVec.IsTagged(task.TGate); // The up matrix has the same layout.
        CopySmallBatch(pool, x, task.TokenCount, task.K, needsQ8K, needsQ81, needsX, out task.Q8K, out task.Q81, out task.XBatch);
        var ranges = RangesFor(pool, threads, task.M);
        task.Units = ranges > 1 ? ranges * UnitsPerRange(ranges, task.M, task.M * (task.RbGate + task.RbUp), 2 * task.Chunk) : 0;
        pool.RunUnitsOwned(threads, task.Units > 0 ? task.Units : (task.M + task.Chunk - 1) / task.Chunk, &ComputeGateUpUnit, &CommitGateUpUnit, ref task,
            canRepeat: true, ranges: ranges, weights: GroupOf(gate, task.M, ranges));
    }

    private static void ComputeGateUpUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(FusedGateUpTask*)task;
        RowsOfUnit(unit, s.Units, s.Chunk, s.M, out var r0, out var r1);
        var group = s.TokenCount == 1 ? r1 - r0 : SmallBatchRowGroup;
        for (var r = r0; r < r1; r += group)
            for (var t = 0; t < s.TokenCount; t++)
                ComputeGateUpTokenRows(ref s, t, (float*)result + ((long)t * (r1 - r0) - r0), r, Math.Min(r1, r + group), prefetchEnd: t == 0 ? r1 : 0);
    }

    private static void CommitGateUpUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(FusedGateUpTask*)task;
        RowsOfUnit(unit, s.Units, s.Chunk, s.M, out var r0, out var r1);
        CopyTokenRows((float*)result, r1 - r0, s.OutAct + r0, s.M, r1 - r0, s.TokenCount);
    }}
