// Purpose: prove that a damaged GGUF file gives an exception, and neither fills the memory nor stops the process.
// Responsibilities: write files with wrong counts and with nested arrays, and load them.
using System.Text;
using Tedd.LLM.Gguf;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed class GgufFileTests
{
    private const uint U32 = 4, Str = 8, Arr = 9;

    /// <summary>Open a file with one metadata value, and with tensors of one FP32 value.</summary>
    private static T Open<T>(string key, Action<BinaryWriter> value, Func<GgufFile, T> use, int tensors = 1, ulong? tensorCount = null)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"gguf-{Guid.NewGuid():N}.gguf");
        try
        {
            using (var w = new BinaryWriter(File.Create(path)))
            {
                void Text(string s)
                {
                    w.Write((ulong)s.Length);
                    w.Write(Encoding.UTF8.GetBytes(s));
                }
                w.Write(0x46554747u);
                w.Write(3u);
                w.Write(tensorCount ?? (ulong)tensors);
                w.Write(2ul);
                Text("general.architecture");
                w.Write(Str);
                Text("llama");
                Text(key);
                value(w);
                for (var i = 0; i < tensors; i++)
                {
                    Text("t" + i);
                    w.Write(1u);
                    w.Write(1ul);
                    w.Write(0u);
                    w.Write(0ul);
                }
                w.Write(new byte[64]);
            }
            using var file = GgufFile.Open(path);
            return use(file);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static Action<BinaryWriter> Nested(int levels, ulong count = 1) => w =>
    {
        w.Write(Arr);
        for (var i = 1; i < levels; i++)
        {
            w.Write(Arr);
            w.Write(count);
        }
        w.Write(U32);
        w.Write(1ul);
        w.Write(77u);
    };

    [Fact]
    public void ArraysOfArraysHaveALimit()
    {
        var value = Open("a", Nested(8), file => file.Metadata["a"]);
        for (var i = 1; i < 8; i++) value = Assert.Single(Assert.IsType<object[]>(value));
        Assert.Equal([77u], Assert.IsType<uint[]>(value));
        Assert.Throws<InvalidDataException>(() => Open("a", Nested(9), file => 0));
        Assert.Throws<InvalidDataException>(() => Open("a", Nested(100_000), file => 0)); // Without the limit, this is a stack overflow.
    }

    [Fact]
    public void WrongCountsDoNotFillTheMemory()
    {
        const ulong many = 1 << 26;
        var before = GC.GetAllocatedBytesForCurrentThread();
        Assert.Throws<EndOfStreamException>(() => Open("a", Nested(2, many), file => 0));
        Assert.Throws<EndOfStreamException>(() => Open("a", w =>
        {
            w.Write(Arr);
            w.Write(Str);
            w.Write(many);
        }, file => 0));
        Assert.Throws<InvalidDataException>(() => Open("a", Nested(1), file => 0, tensorCount: many));
        Assert.Contains("block_count", Assert.Throws<InvalidDataException>(() => Open("llama.block_count", w =>
        {
            w.Write(U32);
            w.Write((uint)many);
        }, file => LlmHyperParams.FromGguf(file, 64))).Message);
        Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 16 << 20);
    }
}
