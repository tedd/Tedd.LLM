// Purpose: attention of a lockstep step, in which several sequences decode one token each.
// Responsibilities: QK-norm and RoPE of the new rows, KV cache store, attention with the units of KvAttention.cs, and the Qwen3.5 output gate.
// Design intent: the units of all sequences are in one dispatch, so that a short sequence leaves its workers to the others.
using Tedd.LLM.Model;

namespace Tedd.LLM.Kernels;

internal unsafe struct LockstepAttentionArgs
{
    /// <summary>Projected queries [sequence][head][HeadDim]. With Gated, each head has its query and then its output gate: [sequence][head][2][HeadDim].</summary>
    public float* Q;
    /// <summary>Projected keys and values [sequence][KV head][HeadDim]. K is null when the layer reads the KV rows of an earlier layer.</summary>
    public float* K, V;
    /// <summary>Result [sequence][head][HeadDim].</summary>
    public float* Out;
    /// <summary>KV cache, cache type, and position of the new token, per sequence.</summary>
    public byte** KCaches, VCaches;
    public KvCacheType* KvTypes;
    public int* Positions;
    /// <summary>Row order of all caches. The default is plain rows.</summary>
    public KvLayout Layout;
    public float* QNormW, KNormW, Cos, Sin;
    public RopeMode RopeMode;
    public bool Gated, NormalizeV;
    public int Heads, KvHeads, HeadDim, RotDim, Window;
    public float Eps, Scale;
}

public static unsafe partial class CpuTensorOps
{
    // Fewer Q, K and V rows than this take less time on the caller than a dispatch.
    private const int MinParallelLockstepRows = 64;

    private struct LockstepRowsTask
    {
        public LockstepAttentionArgs* Args;
        public float* Queries;
        public int Sequences;
        private fixed long _pad[8];
        public int NextSequence;
    }

    /// <summary>
    /// One token of each sequence: normalize and rotate the new rows, store K and V, then attend to all positions of the sequence.
    /// <paramref name="caches"/>: the arrays of all K and V caches, see <see cref="RunAttention"/>.
    /// </summary>
    internal static void LockstepAttention(in LockstepAttentionArgs args, int sequences, int threads, ReadOnlySpan<Array> caches = default)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThan(sequences, MaxKvSources);
        var task = new KvAttentionTask
        {
            Layout = args.Layout.OrPlainRows(args.KvHeads, args.HeadDim), HeadsPerKv = args.Heads / args.KvHeads, Tokens = 1,
            KvLen = int.MaxValue, Window = args.Window, Scale = args.Scale, Count = sequences
        };
        for (var b = 0; b < sequences; b++)
            task.Sources[b] = new KvSource { K = args.KCaches[b], V = args.VCaches[b], Type = args.KvTypes[b], StartPos = args.Positions[b] };
        var units = task.SetUnits(threads);
        var pool = threads > 1 && units > 2 && CpuWorkerPool.Shared.TryAcquire() ? CpuWorkerPool.Shared : null;
        try
        {
            AllocateAttention(pool, ref task, units);
            fixed (LockstepAttentionArgs* a = &args)
            {
                var rows = new LockstepRowsTask { Args = a, Queries = task.Queries, Sequences = sequences };
                if (pool != null && sequences * (args.Heads + 2 * args.KvHeads) >= MinParallelLockstepRows)
                    pool.RunOwned(Math.Min(threads, sequences), &LockstepRowsWorker, &rows, workSharing: true);
                else
                    LockstepRowsWorker(0, 1, &rows);
            }

            RunAttention(pool, ref task, units, threads, args.Out, caches);
            if (args.Gated)
                for (var h = 0; h < sequences * args.Heads; h++)
                    SigmoidMulInPlace(args.Out + (long)h * args.HeadDim, args.Q + (2L * h + 1) * args.HeadDim, args.HeadDim);
        }
        finally
        {
            pool?.Release();
        }
    }

    private static void LockstepRowsWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(LockstepRowsTask*)state;
        ref var a = ref *s.Args;
        var headDim = a.HeadDim;
        var half = a.RotDim / 2;
        var stride = a.Gated ? 2 * headDim : headDim;
        for (int b; (b = Interlocked.Increment(ref s.NextSequence) - 1) < s.Sequences;)
        {
            var cos = a.Cos + (long)a.Positions[b] * half;
            var sin = a.Sin + (long)a.Positions[b] * half;
            if (a.K != null)
                for (var kvHead = 0; kvHead < a.KvHeads; kvHead++) StoreLockstepRows(ref a, b, kvHead, cos, sin);

            var source = a.Q + (long)b * a.Heads * stride;
            var queries = s.Queries + (long)b * a.Heads * headDim;
            for (var h = 0; h < a.Heads; h++) NormalizeOrCopy(source + (long)h * stride, a.QNormW, queries + (long)h * headDim, headDim, a.Eps);
            ApplyRoPEWithTables(queries, a.Heads, headDim, half, a.RopeMode, cos, sin);
        }
    }

    private static void StoreLockstepRows(ref LockstepAttentionArgs a, int b, int kvh, float* cos, float* sin)
    {
        var headDim = a.HeadDim;
        var type = a.KvTypes[b];
        var source = ((long)b * a.KvHeads + kvh) * headDim;
        var target = a.Layout.Offset(a.Positions[b], kvh);
        var row = stackalloc float[headDim];
        NormalizeOrCopy(a.K + source, a.KNormW, row, headDim, a.Eps);
        ApplyRoPEWithTables(row, 1, headDim, a.RotDim / 2, a.RopeMode, cos, sin);
        StoreKvRow(row, a.KCaches[b], type, target, headDim);

        var v = a.V + source;
        if (a.NormalizeV)
        {
            RmsNorm(v, null, row, headDim, a.Eps);
            v = row;
        }
        StoreKvRow(v, a.VCaches[b], type, target, headDim);
    }

    private static void NormalizeOrCopy(float* src, float* normW, float* dst, int n, float eps)
    {
        if (normW != null) RmsNorm(src, normW, dst, n, eps);
        else Buffer.MemoryCopy(src, dst, n * 4L, n * 4L);
    }
}
