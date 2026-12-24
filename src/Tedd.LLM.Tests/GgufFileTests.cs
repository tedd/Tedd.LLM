// Purpose: prove that a damaged GGUF file gives an exception, and neither fills the memory nor stops the process, and that arrays of strings are correct although their first use decodes them.
// Responsibilities: write files with wrong counts, with nested arrays and with many strings, and load them.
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

    private static Action<BinaryWriter> Strings(string[] values, int damaged = -1) => w =>
    {
        w.Write(Arr);
        w.Write(Str);
        w.Write((ulong)values.Length);
        for (var i = 0; i < values.Length; i++)
        {
            var bytes = Encoding.UTF8.GetBytes(values[i]);
            w.Write(i == damaged ? 1ul << 30 : (ulong)bytes.Length);
            w.Write(bytes);
        }
    };

    [Theory]
    [InlineData(1)]
    [InlineData(4096)]
    [InlineData(4097)]
    [InlineData(20_000)]
    public void ArraysOfStringsAreDecodedAtTheirFirstUse(int count)
    {
        var rng = new Random(count);
        var expected = Enumerable.Range(0, count).Select(i => string.Concat(Enumerable.Range(0, rng.Next(6)).Select(_ => rng.Next(4) switch { 0 => "\u0120", 1 => "\u4e2d", 2 => "\ud83d\ude00", _ => "a" }))).ToArray();
        string[] late = null;
        var closed = Open("a", Strings(expected), file =>
        {
            Assert.Equal(["general.architecture", "a"], file.Metadata.Keys);
            Assert.Equal(2, file.Metadata.Count);
            Assert.False(file.StringMetadata.ContainsKey("a"));
            Assert.False(file.Metadata.TryGetValue("b", out var missing));
            Assert.Null(missing);

            var values = new string[8][];
            Parallel.For(0, values.Length, new ParallelOptions { MaxDegreeOfParallelism = values.Length }, i => values[i] = file.GetStringArray("a"));
            Assert.All(values, v => Assert.Same(values[0], v));
            Assert.Same(values[0], file.Metadata["a"]);
            Assert.Equal(["llama", values[0]], file.Metadata.Values);
            Assert.Same(values[0], file.Metadata.Single(v => v.Key == "a").Value);
            late = values[0];
            return file;
        });
        Assert.Equal(expected, late);
        Assert.Same(late, closed.Metadata["a"]);
        Assert.Throws<ObjectDisposedException>(() => Open("a", Strings(expected), file => file).Metadata["a"]); // The file is not mapped any more.
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(4096)]
    [InlineData(4097)]
    [InlineData(20_000)]
    public void AnArrayOfStringsIsAvailableAsUtf8(int count)
    {
        var rng = new Random(count);
        var values = Enumerable.Range(0, count).Select(_ => string.Concat(Enumerable.Repeat("a中", rng.Next(4)))).ToArray();
        foreach (var isDamaged in new[] { false, true })
        {
            // A byte that is no UTF-8 gives the replacement character, as in the decoded strings.
            Action<BinaryWriter> write = !isDamaged || count == 0 ? Strings(values) : w =>
            {
                w.Write(Arr);
                w.Write(Str);
                w.Write((ulong)count);
                foreach (var value in values.SkipLast(1).Select(Encoding.UTF8.GetBytes).Append([(byte)'b', 0xFF]))
                {
                    w.Write((ulong)value.Length);
                    w.Write(value);
                }
            };
            Open("a", write, file =>
            {
                var utf8 = file.GetUtf8Strings("a");
                Assert.Equal(count, utf8.Count);
                Assert.Equal(file.GetStringArray("a"), Enumerable.Range(0, count).Select(utf8.GetText));
                Assert.Equal(file.GetStringArray("a").Select(Encoding.UTF8.GetBytes), Enumerable.Range(0, count).Select(i => utf8[i].ToArray()));
                Assert.Null(file.GetUtf8Strings("b"));
                Assert.Null(file.GetUtf8Strings("general.architecture"));
                Assert.Equal(utf8.Count, file.GetStringCount("a"));
                Assert.Null(file.GetStringCount("b"));
                Assert.Null(file.GetStringCount("general.architecture"));
                return 0;
            });
        }
        Assert.Throws<ObjectDisposedException>(() => Open("a", Strings(["a"]), file => file).GetUtf8Strings("a"));
    }

    [Fact]
    public void ALengthOutsideOfTheFileIsFoundBeforeTheFirstUse()
    {
        var values = Enumerable.Repeat("abc", 5000).ToArray();
        foreach (var damaged in new[] { 0, 4095, 4096, 4999 }) Assert.Throws<EndOfStreamException>(() => Open("a", Strings(values, damaged), file => 0));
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
