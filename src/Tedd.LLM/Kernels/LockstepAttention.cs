// Purpose: attention of a lockstep step, in which several sequences decode one token each.
// Responsibilities: QK-norm and RoPE of the new rows, KV cache store, attention, and the Qwen3.5 output gate, for all sequences in one dispatch.
// Design intent: a unit is a group of query heads of one sequence that share a KV head. Its worker touches the K and V rows once and does all steps on them.
using System.Runtime.CompilerServices;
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
    public float* QNormW, KNormW, Cos, Sin;
    public RopeMode RopeMode;
    public bool Gated, NormalizeV;
    public int Heads, KvHeads, HeadDim, RotDim, Window;
    public float Eps, Scale;
}

public static unsafe partial class CpuTensorOps
{
    // The scores of 12 heads need 96 KB of stack.
    private const int MaxLockstepGroupHeads = 12;

    private struct LockstepAttentionTask
    {
        public LockstepAttentionArgs A;
        public byte* Stored; // [sequence][KV head]: 1 when the new K and V rows are in the cache.
        public int HeadsPerKv, GroupsPerKv, UnitsPerSequence, Units;
        private fixed long _pad[8];
        public int NextUnit;
    }

    /// <summary>One token of each sequence: normalize and rotate the new rows, store K and V, then attend to all positions of the sequence.</summary>
    internal static void LockstepAttention(in LockstepAttentionArgs args, int sequences, int threads)
    {
        // Use the largest head groups that still give two units per thread.
        var headsPerKv = args.Heads / args.KvHeads;
        var kvHeads = sequences * args.KvHeads;
        var minGroups = (headsPerKv + MaxLockstepGroupHeads - 1) / MaxLockstepGroupHeads;
        var groups = Math.Min(headsPerKv, Math.Max(minGroups, (2 * threads + kvHeads - 1) / kvHeads));
        var stored = stackalloc byte[kvHeads];
        new Span<byte>(stored, kvHeads).Clear();
        var task = new LockstepAttentionTask
        {
            A = args, Stored = stored, HeadsPerKv = headsPerKv, GroupsPerKv = groups, UnitsPerSequence = groups * args.KvHeads, Units = groups * kvHeads
        };
        if (threads <= 1 || task.Units <= 2) LockstepAttentionWorker(0, 1, &task);
        else CpuWorkerPool.Shared.Run(Math.Min(threads, task.Units), &LockstepAttentionWorker, &task, workSharing: true);
    }

    [SkipLocalsInit]
    private static void LockstepAttentionWorker(int tid, int nThreads, void* state)
    {
        ref var s = ref *(LockstepAttentionTask*)state;
        ref var a = ref s.A;
        var headDim = a.HeadDim;
        var half = a.RotDim / 2;
        var queries = stackalloc float[MaxLockstepGroupHeads * headDim];
        for (int unit; (unit = Interlocked.Increment(ref s.NextUnit) - 1) < s.Units;)
        {
            var b = unit / s.UnitsPerSequence;
            var kvh = (unit - b * s.UnitsPerSequence) / s.GroupsPerKv;
            var group = unit - b * s.UnitsPerSequence - kvh * s.GroupsPerKv;
            var h0 = kvh * s.HeadsPerKv + group * s.HeadsPerKv / s.GroupsPerKv;
            var h1 = kvh * s.HeadsPerKv + (group + 1) * s.HeadsPerKv / s.GroupsPerKv;
            var pos = a.Positions[b];
            var cos = a.Cos + (long)pos * half;
            var sin = a.Sin + (long)pos * half;

            // The first group of a KV head stores the new rows. Units are claimed in ascending order, thus its worker runs already when another group waits here.
            if (a.K != null)
            {
                ref var stored = ref s.Stored[b * a.KvHeads + kvh];
                if (group == 0)
                {
                    StoreLockstepRows(ref a, b, kvh, cos, sin);
                    Volatile.Write(ref stored, 1);
                }
                else
                {
                    var spin = new SpinWait();
                    while (Volatile.Read(ref stored) == 0) spin.SpinOnce(sleep1Threshold: -1);
                }
            }

            var stride = a.Gated ? 2 * headDim : headDim;
            var source = a.Q + (long)b * a.Heads * stride;
            for (var h = h0; h < h1; h++) NormalizeOrCopy(source + (long)h * stride, a.QNormW, queries + (h - h0) * headDim, headDim, a.Eps);
            ApplyRoPEWithTables(queries, h1 - h0, headDim, half, a.RopeMode, cos, sin);

            var start = a.Window > 0 ? Math.Max(0, pos - a.Window + 1) : 0;
            var output = a.Out + (long)b * a.Heads * headDim;
            var sub = new GqaTask
            {
                Q = queries - (long)h0 * headDim, AttnOut = output,
                KCache = a.KCaches[b], VCache = a.VCaches[b], KvType = a.KvTypes[b],
                NHeads = a.Heads, HeadsPerKv = s.HeadsPerKv, HeadDim = headDim, KvStride = a.KvHeads * headDim,
                StartPos = start, EndPos = pos + 1, Scale = a.Scale
            };
            if (CanShareKv(headDim, pos + 1 - start)) ComputeGqaSharedKv(ref sub, h0, h1 - h0);
            else for (var h = h0; h < h1; h++) ComputeGqaHead(ref sub, h);

            if (a.Gated)
                for (var h = h0; h < h1; h++) SigmoidMulInPlace(output + (long)h * headDim, source + (long)h * stride + headDim, headDim);
        }
    }

    private static void StoreLockstepRows(ref LockstepAttentionArgs a, int b, int kvh, float* cos, float* sin)
    {
        var headDim = a.HeadDim;
        var type = a.KvTypes[b];
        var source = ((long)b * a.KvHeads + kvh) * headDim;
        var target = ((long)a.Positions[b] * a.KvHeads + kvh) * headDim * (type == KvCacheType.F16 ? sizeof(ushort) : sizeof(float));
        var row = stackalloc float[headDim];
        NormalizeOrCopy(a.K + source, a.KNormW, row, headDim, a.Eps);
        ApplyRoPEWithTables(row, 1, headDim, a.RotDim / 2, a.RopeMode, cos, sin);
        StoreKvRow(row, a.KCaches[b] + target, type, 0, headDim);

        var v = a.V + source;
        if (a.NormalizeV)
        {
            RmsNorm(v, null, row, headDim, a.Eps);
            v = row;
        }
        StoreKvRow(v, a.VCaches[b] + target, type, 0, headDim);
    }

    private static void NormalizeOrCopy(float* src, float* normW, float* dst, int n, float eps)
    {
        if (normW != null) RmsNorm(src, normW, dst, n, eps);
        else Buffer.MemoryCopy(src, dst, n * 4L, n * 4L);
    }
}
