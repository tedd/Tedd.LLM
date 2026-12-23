// Purpose: matrix-vector product for a selection of rows.
// Responsibilities: compute the logits of the tokens that a grammar permits, and skip the other rows of the output matrix.
// Design intent: the output matrix is 19 to 42 % of the weight bytes of a small model, and a structural grammar state permits fewer than 1 % of the vocabulary.
using System.Buffers;
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Kernels;

public static unsafe partial class CpuTensorOps
{
    private const int SelectedGroup = InterleavedMatVec.Rows;
    private const int SelectedChunk = 8; // Row groups for each claim

    private struct SelectedRowsTask
    {
        public byte* WPtr;
        public long RowBytes;
        public float* X;
        public BlockQ8_1* Q81;
        public BlockQ8_K* Q8K;
        public float* Output;
        public int* Groups; // Indices of the row groups
        public byte* Masks; // The selected rows of each group of the matrix
        public int Count;
        public int K;
        public int M;
        public GgmlType Type;
        public float Softcap;
        public long _pad0, _pad1, _pad2, _pad3, _pad4, _pad5, _pad6, _pad7;
        public int Next;
    }

    private static void SelectedRowsWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(SelectedRowsTask*)state;
        var part = stackalloc float[SelectedGroup];
        while (true)
        {
            var start = Interlocked.Add(ref s.Next, SelectedChunk) - SelectedChunk;
            if (start >= s.Count) return;
            for (var i = start; i < Math.Min(s.Count, start + SelectedChunk); i++)
            {
                var r0 = s.Groups[i] * SelectedGroup;
                var r1 = Math.Min(s.M, r0 + SelectedGroup);
                ComputeMatVecRows(s.Type, s.WPtr, s.RowBytes, s.X, s.Q81, s.Q8K, part - r0, null, s.K, r0, r1, prefetchEnd: 0);
                if (s.Softcap > 0f) SoftcapInPlace(part, r1 - r0, s.Softcap, threads: 1);
                for (uint bits = s.Masks[s.Groups[i]]; bits != 0; bits &= bits - 1)
                {
                    var r = System.Numerics.BitOperations.TrailingZeroCount(bits);
                    s.Output[r0 + r] = part[r];
                }
            }
        }
    }

    /// <summary>
    /// output[r] = W[r] * x for the rows in <paramref name="selected"/> (in any order), and negative infinity for all other rows. The products have the bits of
    /// <see cref="MatVec"/>, followed by <see cref="SoftcapInPlace"/> when <paramref name="softcap"/> is above 0. Rows outside the matrix are ignored.
    /// </summary>
    public static void MatVecSelected(GgufTensorInfo weight, float* x, float* output, ReadOnlySpan<int> selected, int threads, float softcap = 0f)
    {
        var k = checked((int)weight.Ne0);
        var m = checked((int)weight.Ne1);
        var rows = RowsFor(weight, tokenCount: 1);
        var needsQ8K = NeedsQ8K(weight.Type, k);
        var needsQ81 = NeedsQ80(weight.Type, k);
        var groupCount = (m + SelectedGroup - 1) / SelectedGroup;

        var masks = ArrayPool<byte>.Shared.Rent(groupCount);
        var groups = ArrayPool<int>.Shared.Rent(Math.Min(groupCount, selected.Length) + 1);
        var q8k = needsQ8K ? ArrayPool<BlockQ8_K>.Shared.Rent(k / 256) : null;
        var q81 = needsQ81 ? ArrayPool<BlockQ8_1>.Shared.Rent(k / 32) : null;
        try
        {
            var used = masks.AsSpan(0, groupCount);
            used.Clear();
            var count = 0;
            foreach (var r in selected)
            {
                if ((uint)r >= (uint)m) continue;
                ref var mask = ref used[r / SelectedGroup];
                if (mask == 0) groups[count++] = r / SelectedGroup;
                mask |= (byte)(1 << (r % SelectedGroup));
            }
            groups.AsSpan(0, count).Sort(); // Ascending addresses

            new Span<float>(output, m).Fill(float.NegativeInfinity);
            fixed (byte* pMasks = masks)
            fixed (int* pGroups = groups)
            fixed (BlockQ8_K* pK = q8k)
            fixed (BlockQ8_1* p1 = q81)
            {
                QuantizeSmallBatch(x, pK, p1, 1, k);
                var task = new SelectedRowsTask
                {
                    WPtr = rows.Ptr,
                    RowBytes = rows.RowBytes,
                    X = x,
                    Q81 = p1,
                    Q8K = pK,
                    Output = output,
                    Groups = pGroups,
                    Masks = pMasks,
                    Count = count,
                    K = k,
                    M = m,
                    Type = rows.Type,
                    Softcap = softcap
                };
                CpuWorkerPool.Shared.Run(Math.Min(threads, (count + SelectedChunk - 1) / SelectedChunk), &SelectedRowsWorker, &task, workSharing: true);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(masks);
            ArrayPool<int>.Shared.Return(groups);
            if (q8k != null) ArrayPool<BlockQ8_K>.Shared.Return(q8k);
            if (q81 != null) ArrayPool<BlockQ8_1>.Shared.Return(q81);
        }
    }
}
