// Purpose: prove that the matrix kernels stay inside their memory.
// Responsibilities: products of each weight type and token count where the weights, the vectors and the scratch buffers of the worker pool end at a protected page.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Xunit;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed unsafe class ScratchBoundsTests
{
    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_q8BufA")] private static extern ref byte* BufferA(CpuWorkerPool pool);
    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_q8CapA")] private static extern ref nuint CapacityA(CpuWorkerPool pool);
    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_q8BufB")] private static extern ref byte* BufferB(CpuWorkerPool pool);
    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_q8CapB")] private static extern ref nuint CapacityB(CpuWorkerPool pool);

    private static void SetBuffers(CpuWorkerPool pool, byte* a, nuint capacityA, byte* b, nuint capacityB)
    {
        BufferA(pool) = a;
        CapacityA(pool) = capacityA;
        BufferB(pool) = b;
        CapacityB(pool) = capacityB;
    }

    /// <summary>Memory that ends at a page without access. A read after the end stops the process, as it can do in a real program.</summary>
    private sealed class GuardedMemory : IDisposable
    {
        private const int Page = 4096;
        private const uint CommitAndReserve = 0x3000, Release = 0x8000, ReadWrite = 4, NoAccess = 1;
        private readonly byte* _pages;
        public readonly byte* Start;

        public GuardedMemory(long bytes)
        {
            var size = (bytes + Page - 1) / Page * Page;
            _pages = VirtualAlloc(null, (nuint)(size + Page), CommitAndReserve, ReadWrite);
            if (_pages == null || !VirtualProtect(_pages + size, Page, NoAccess, out _)) throw new InvalidOperationException("No protected page.");
            Start = _pages + size - bytes;
        }

        public GuardedMemory(byte[] content) : this(content.Length) => content.CopyTo(new Span<byte>(Start, content.Length));

        public void Dispose() => VirtualFree(_pages, 0, Release);

        [DllImport("kernel32")] private static extern byte* VirtualAlloc(byte* address, nuint size, uint type, uint protection);
        [DllImport("kernel32")] private static extern bool VirtualProtect(byte* address, nuint size, uint protection, out uint old);
        [DllImport("kernel32")] private static extern bool VirtualFree(byte* address, nuint size, uint type);
    }

    [Theory]
    [InlineData(GgmlType.F32, 300)]
    [InlineData(GgmlType.F16, 300)]
    [InlineData(GgmlType.BF16, 256)]
    [InlineData(GgmlType.Q2_K, 512)]
    [InlineData(GgmlType.Q3_K, 512)]
    [InlineData(GgmlType.Q4_K, 512)]
    [InlineData(GgmlType.Q5_K, 512)]
    [InlineData(GgmlType.Q6_K, 512)]
    [InlineData(GgmlType.Q4_0, 288)]
    [InlineData(GgmlType.Q4_1, 288)]
    [InlineData(GgmlType.Q5_0, 288)]
    [InlineData(GgmlType.Q5_1, 288)]
    [InlineData(GgmlType.Q8_0, 288)]
    [InlineData(GgmlType.IQ4_NL, 288)]
    [InlineData(GgmlType.IQ4_XS, 512)]
    [InlineData(GgmlType.IQ3_S, 512)]
    [InlineData(GgmlType.IQ3_XXS, 512)]
    [InlineData(GgmlType.IQ2_S, 512)]
    [InlineData(GgmlType.IQ2_XS, 512)]
    [InlineData(GgmlType.IQ2_XXS, 512)]
    public void AProductUsesNoMemoryAfterItsBuffers(GgmlType type, int k)
    {
        if (!OperatingSystem.IsWindows()) return; // The kernels are the same on all systems.
        const int rows = 21;
        var pool = CpuWorkerPool.Shared;
        using var weights = new GuardedMemory(PackedGemmTests.RandomRows(type, rows, k, 5));
        var info = new GgufTensorInfo("w", [k, rows], type, 0, rows * GgmlTypeInfo.RowBytes(type, k), GgmlTypeInfo.RowBytes(type, k), weights.Start);

        // 15879 tokens are 63 tiles, and the last tile has 7 tokens.
        foreach (var tokens in (int[])[.. Enumerable.Range(1, 40), .. k <= 300 ? [15879] : Array.Empty<int>()])
        {
            using var x = new GuardedMemory((long)tokens * k * sizeof(float));
            using var y = new GuardedMemory((long)tokens * rows * sizeof(float));
            var rng = new Random(tokens);
            for (var i = 0L; i < (long)tokens * k; i++) ((float*)x.Start)[i] = rng.NextSingle() * 4 - 2;
            pool.WaitForLateWorkers();
            byte* oldA = BufferA(pool), oldB = BufferB(pool);
            nuint oldCapacityA = CapacityA(pool), oldCapacityB = CapacityB(pool);
            try
            {
                // An empty buffer grows to the necessary size.
                SetBuffers(pool, null, 0, null, 0);
                CpuTensorOps.MatMul(info, (float*)x.Start, (float*)y.Start, tokens, 3);
                var expected = new Span<float>(y.Start, tokens * rows).ToArray();
                pool.WaitForLateWorkers();
                NativeMemory.AlignedFree(BufferA(pool));
                NativeMemory.AlignedFree(BufferB(pool));

                using var a = new GuardedMemory((long)CapacityA(pool));
                using var b = new GuardedMemory((long)CapacityB(pool));
                SetBuffers(pool, a.Start, CapacityA(pool), b.Start, CapacityB(pool));
                new Span<float>(y.Start, tokens * rows).Clear();
                CpuTensorOps.MatMul(info, (float*)x.Start, (float*)y.Start, tokens, 3);
                pool.WaitForLateWorkers();
                Assert.True(expected.AsSpan().SequenceEqual(new Span<float>(y.Start, tokens * rows)), $"{tokens} tokens");
            }
            finally { SetBuffers(pool, oldA, oldCapacityA, oldB, oldCapacityB); }
        }
    }
}
