// Purpose: private copies of projection matrices in the layout of the single-token CPU kernels.
// Responsibilities: allocate one block for a set of matrices, copy them with all workers, and release them when no worker can read them.
// Design intent: one allocation and one dispatch for all matrices, so that the page faults of the copy occur in parallel, in blocks of successive pages.
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;

namespace Tedd.LLM.Model;

/// <summary>Owns the memory of <see cref="GgufTensorInfo.Interleaved"/> for a set of matrices.</summary>
internal sealed unsafe class InterleavedWeights : IDisposable
{
    private const long UnitBytes = 256 * 1024;

    private readonly List<GgufTensorInfo> _tensors;
    private byte* _memory;

    /// <summary>Size of the copies.</summary>
    public long Bytes { get; }

    private InterleavedWeights(List<GgufTensorInfo> tensors, byte* memory, long bytes)
    {
        _tensors = tensors;
        _memory = memory;
        Bytes = bytes;
    }

    /// <summary>
    /// Copy the matrices of <paramref name="candidates"/> that the kernels support. Null entries are permitted. Returns null if there is no such matrix or not sufficient memory.
    /// <paramref name="physicalMemory"/> is the memory of the computer in bytes, or 0 to ask the runtime.
    /// </summary>
    public static InterleavedWeights TryCreate(IEnumerable<GgufTensorInfo> candidates, int threads, long physicalMemory = 0)
    {
        List<GgufTensorInfo> tensors = [];
        foreach (var t in candidates)
            if (t != null && t.Ne2 == 1 && t.Ne3 == 1 && InterleavedMatVec.Supports(t.Type, t.Ne0, t.Ne1) && !tensors.Contains(t))
                tensors.Add(t);
        if (tensors.Count == 0) return null;

        var tasks = new InterleaveTask[tensors.Count];
        long bytes = 0;
        var units = 0;
        for (var i = 0; i < tasks.Length; i++)
        {
            var t = tensors[i];
            var k = checked((int)t.Ne0);
            var panelBytes = InterleavedMatVec.PanelBytes(t.Type, k);
            var panels = checked((int)(t.Ne1 / InterleavedMatVec.Rows));
            var unitPanels = (int)Math.Clamp(UnitBytes / panelBytes, 1, panels);
            tasks[i] = new InterleaveTask
            {
                Type = t.Type, Source = t.DataPointer, TargetOffset = bytes, RowBytes = t.RowBytes, PanelBytes = panelBytes, K = k,
                Panels = panels, UnitPanels = unitPanels, FirstUnit = units
            };
            units += (panels + unitPanels - 1) / unitPanels;
            bytes += (panels * panelBytes + 4095) & ~4095L;
        }

        // A decode step reads all copies. If they do not stay in physical memory, the page file limits the speed, and the rows of the mapped file are the better source.
        if (physicalMemory <= 0) physicalMemory = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
        if (bytes > physicalMemory / 4 * 3) return null;

        byte* memory;
        try { memory = (byte*)NativeMemory.AlignedAlloc(checked((nuint)bytes), 4096); }
        catch (OutOfMemoryException) { return null; }
        fixed (InterleaveTask* first = tasks)
        {
            var job = new InterleaveJob { Tasks = first, TaskCount = tasks.Length, Units = units, Memory = memory };
            CpuWorkerPool.Shared.Run(Math.Clamp(units, 1, Math.Max(1, threads)), &InterleaveWorker, &job, workSharing: true);
        }
        for (var i = 0; i < tasks.Length; i++)
        {
            tensors[i].InterleavedRowBytes = tasks[i].PanelBytes / InterleavedMatVec.Rows;
            tensors[i].Interleaved = memory + tasks[i].TargetOffset;
        }
        return new InterleavedWeights(tensors, memory, bytes);
    }

    public void Dispose()
    {
        if (_memory == null) return;
        foreach (var tensor in _tensors) tensor.Interleaved = null;
        CpuWorkerPool.Shared.WaitForLateWorkers();
        NativeMemory.AlignedFree(_memory);
        _memory = null;
    }

    private struct InterleaveTask
    {
        public GgmlType Type;
        public byte* Source;
        public long TargetOffset;
        public long RowBytes;
        public long PanelBytes;
        public int K;
        public int Panels;
        public int UnitPanels;
        public int FirstUnit;
    }

    private struct InterleaveJob
    {
        public InterleaveTask* Tasks;
        public int TaskCount;
        public int Units;
        public byte* Memory;
        public int NextUnit;
    }

    private static void InterleaveWorker(int tid, int nThreads, void* state)
    {
        ref var job = ref *(InterleaveJob*)state;
        var i = 0;
        while (true)
        {
            var unit = Interlocked.Increment(ref job.NextUnit) - 1;
            if (unit >= job.Units) return;
            // The units of one worker only increase.
            while (i + 1 < job.TaskCount && job.Tasks[i + 1].FirstUnit <= unit) i++;
            ref var t = ref job.Tasks[i];
            var p = (unit - t.FirstUnit) * t.UnitPanels;
            for (var end = Math.Min(t.Panels, p + t.UnitPanels); p < end; p++)
                InterleavedMatVec.Interleave(t.Type, t.Source + p * InterleavedMatVec.Rows * t.RowBytes, t.RowBytes, t.K, job.Memory + t.TargetOffset + p * t.PanelBytes);
        }
    }
}
