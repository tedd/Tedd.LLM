// Purpose: find the probable best tokens for a draft.
// Responsibilities: estimate the logits of the first rows of the output matrix, and compute the exact logits of the rows with the best estimates and of other given rows.
// Design intent: the model checks each draft, thus a missing token costs only time. So this search has no margin, does not measure its errors, and can leave rows out.
using Tedd.LLM.Gguf;
using Tedd.LLM.Grammar;
using Tedd.LLM.Model;

namespace Tedd.LLM.Kernels;

internal sealed unsafe partial class OutputSketch
{
    private const int DraftUnitRows = 512;
    private const int DraftUnitTop = 16; // The best estimates of a unit that can become candidates
    private const int DraftRows = 32;    // The best estimates of all units, which get exact logits

    /// <summary>Largest number of rows for <see cref="ComputeRows"/>, and of additional rows for <see cref="FindDraft"/>.</summary>
    public const int MaxGivenRows = MaxFirstRows - DraftRows;

    /// <summary>Bytes that the estimate of one row reads.</summary>
    public long RowBytes => _panelBytes / Rows;

    private struct DraftTask
    {
        public byte* Panels;
        public byte* Input;
        public float* Estimates; // [unit, DraftUnitTop]
        public int* Numbers;     // [unit, DraftUnitTop]: the rows of the estimates
        public long PanelBytes;
        public int RowCount;
        public int Vectors;
    }

    // The result of a unit is a list of its best rows.
    private static void DraftUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(DraftTask*)task;
        var first = Math.Min(unit * DraftUnitRows, s.RowCount);
        var rows = Math.Min(s.RowCount - first, DraftUnitRows); // 0 for the last units if their number is not a multiple of the number of workers
        var panels = s.Panels + first / Rows * s.PanelBytes;
        var estimates = stackalloc float[2 * DraftUnitRows]; // The second half is for the errors, which have no use here.
        EstimatePanels(panels, s.PanelBytes, rows / Rows, s.Input, s.Vectors, estimates, estimates + DraftUnitRows, panels + rows / Rows * s.PanelBytes - 64);
        var best = new Span<TokenCandidate>(result, DraftUnitTop);
        var count = GreedyGrammarSampler.SimdTopK(new ReadOnlySpan<float>(estimates, rows), best);
        for (var i = 0; i < DraftUnitTop; i++) best[i] = i < count ? new TokenCandidate(first + best[i].Id, best[i].Logit) : new TokenCandidate(0, float.NegativeInfinity);
    }

    private static void CommitDraftUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(DraftTask*)task;
        var best = (TokenCandidate*)result;
        for (var i = 0; i < DraftUnitTop; i++) (s.Numbers[unit * DraftUnitTop + i], s.Estimates[unit * DraftUnitTop + i]) = (best[i].Id, best[i].Logit);
    }

    /// <summary>
    /// Write probable best tokens for the hidden state <paramref name="x"/> in descending order of their exact logits to <paramref name="best"/>, and return their number. The
    /// candidates are the first <paramref name="rowCount"/> rows of the matrix, which must be a multiple of 8, and the rows <paramref name="more"/>, which come after them.
    /// </summary>
    public int FindDraft(float* x, int rowCount, ReadOnlySpan<int> more, Span<TokenCandidate> best, int threads)
    {
        rowCount = Math.Min(rowCount, _rows);
        var units = (rowCount + DraftUnitRows - 1) / DraftUnitRows;
        // The next step for the same text searches in the same rows. Each worker keeps its own part of them, so that they stay in its cache.
        var workers = Math.Min(threads, units) is var n && n <= CpuWorkerPool.MaxUnitRanges ? n : 1;
        units = (units + workers - 1) / workers * workers;
        long bytes = 0;
        long Take(long size)
        {
            var offset = bytes;
            bytes += (size + 63) & ~63L;
            return offset;
        }
        var exactAt = Take(ExactBytes(_weight));
        var inputAt = Take(NarrowOffset + _columns - WideColumns);
        var workAt = Take(2L * _columns * sizeof(float));
        var estimatesAt = Take((long)units * DraftUnitTop * sizeof(float));
        var numbersAt = Take((long)units * DraftUnitTop * sizeof(int));

        var pool = threads > 1 && CpuWorkerPool.Shared.TryAcquire() ? CpuWorkerPool.Shared : null;
        try
        {
            var scratch = pool != null ? pool.GetAlignedScratchA((nuint)bytes) : PackedGemm.ThreadScratch.Get(1, bytes);
            var task = new DraftTask
            {
                Panels = _panels, PanelBytes = _panelBytes, Input = scratch + inputAt, Estimates = (float*)(scratch + estimatesAt), Numbers = (int*)(scratch + numbersAt),
                RowCount = rowCount, Vectors = _vectors
            };
            PrepareState(x, task.Input, (float*)(scratch + workAt));
            RunUnits(pool, threads, units, &DraftUnit, &CommitDraftUnit, ref task, ranges: workers);

            Span<TokenCandidate> first = stackalloc TokenCandidate[DraftRows];
            first = first[..GreedyGrammarSampler.SimdTopK(new ReadOnlySpan<float>(task.Estimates, units * DraftUnitTop), first)];
            while (!first.IsEmpty && float.IsNegativeInfinity(first[^1].Logit)) first = first[..^1]; // The lists of small units have empty places.
            Span<int> rows = stackalloc int[first.Length + more.Length];
            for (var i = 0; i < first.Length; i++) rows[i] = task.Numbers[first[i].Id];
            more.CopyTo(rows[first.Length..]);
            var values = ComputeRows(_weight, x, rows, scratch + exactAt, pool, threads);
            var count = GreedyGrammarSampler.SimdTopK(values, best);
            for (var i = 0; i < count; i++) best[i] = new TokenCandidate(rows[best[i].Id], best[i].Logit);
            return count;
        }
        finally
        {
            pool?.Release();
        }
    }

    /// <summary>The logits of the given <paramref name="rows"/> of a matrix with an interleaved copy, in any order. They have the bits of <see cref="CpuTensorOps.MatVec"/>.</summary>
    public static void ComputeRows(GgufTensorInfo weight, float* x, ReadOnlySpan<int> rows, Span<float> values, int threads)
    {
        var pool = threads > 1 && CpuWorkerPool.Shared.TryAcquire() ? CpuWorkerPool.Shared : null;
        try
        {
            var bytes = ExactBytes(weight);
            ComputeRows(weight, x, rows, pool != null ? pool.GetAlignedScratchA((nuint)bytes) : PackedGemm.ThreadScratch.Get(1, bytes), pool, threads).CopyTo(values);
        }
        finally
        {
            pool?.Release();
        }
    }

    // The memory for the next function: the quantized state, then the rows, their values, and the numbers of their groups
    private static long ExactBytes(GgufTensorInfo weight) => StateBytes(weight) + MaxFirstRows * (sizeof(int) + sizeof(float)) + MaxFirstRows / Rows * sizeof(int);

    private static long StateBytes(GgufTensorInfo weight) =>
        ((CpuTensorOps.NeedsQ8K(weight.Type, (int)weight.Ne0) ? weight.Ne0 / 256 * sizeof(BlockQ8_K) : weight.Ne0 / 32 * sizeof(BlockQ8_1)) + 63) & ~63L;

    private static ReadOnlySpan<float> ComputeRows(GgufTensorInfo weight, float* x, ReadOnlySpan<int> rows, byte* memory, CpuWorkerPool pool, int threads)
    {
        if (rows.IsEmpty) return default;
        var columns = checked((int)weight.Ne0);
        var needsQ8K = CpuTensorOps.NeedsQ8K(weight.Type, columns);
        var task = new FirstTask
        {
            Source = new ExactSource
            {
                Weights = weight.DataPointer, RowBytes = weight.RowBytes, Type = weight.Type, Columns = columns, RowCount = checked((int)weight.Ne1),
                PanelBytes = checked((int)InterleavedMatVec.PanelBytes(weight.Type, columns)),
                Q8K = needsQ8K ? (BlockQ8_K*)memory : null, Q81 = needsQ8K ? null : (BlockQ8_1*)memory
            },
            Rows = (int*)(memory + StateBytes(weight)), GroupCount = (rows.Length + Rows - 1) / Rows, GroupLimit = MaxFirstRows / Rows
        };
        task.Values = (float*)(task.Rows + MaxFirstRows);
        task.Groups = (int*)(task.Values + MaxFirstRows);
        CpuTensorOps.QuantizeSmallBatch(x, task.Source.Q8K, task.Source.Q81, 1, columns);
        rows.CopyTo(new Span<int>(task.Rows, MaxFirstRows));
        new Span<int>(task.Rows + rows.Length, task.GroupCount * Rows - rows.Length).Fill(rows[^1]); // The last group is complete.
        for (var i = 0; i < task.GroupCount; i++) task.Groups[i] = i;
        // The calling thread computes a few groups faster than it can start the others.
        RunUnits(task.GroupCount > 2 * DraftRows / Rows ? pool : null, threads, (task.GroupCount + FirstUnitGroups - 1) / FirstUnitGroups, &FirstUnit, &CommitFirstUnit, ref task);
        return new ReadOnlySpan<float>(task.Values, rows.Length);
    }
}
