// Purpose: work memory of the passes that worker threads read and write.
// Responsibilities: allocate aligned memory with a constant address, and replace it when a pass needs more.
// Design intent: the array is in the pinned heap, thus no pass has to pin it, and the garbage collector releases it.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Tedd.LLM.Model;

/// <summary>
/// Work memory at the start of a cache line: the workers write parts of 64 bytes, and must not share a line. The address is valid while <see cref="Array"/> is reachable.
/// </summary>
internal readonly unsafe struct WorkBuffer
{
    private const int Alignment = 64;
    private readonly float[] _array;
    private readonly int _length;

    private WorkBuffer(int length)
    {
        _length = length;
        _array = GC.AllocateArray<float>(checked(length + Alignment / sizeof(float)), pinned: true);
        Pointer = (float*)(((nint)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(_array)) + Alignment - 1) & -Alignment);
    }

    /// <summary>The start of the memory. Null if the model does not need this buffer.</summary>
    public readonly float* Pointer;

    /// <summary>The array for the inputs of a dispatch: a late worker can still read it when the engine is no longer reachable.</summary>
    public float[] Array => _array ?? [];

    public static void Ensure(ref WorkBuffer buffer, int length)
    {
        if (buffer._length < length) buffer = new WorkBuffer(length);
    }
}
