// Purpose: hold the strings of a vocabulary without an object for each of them.
// Responsibilities: give the UTF-8 bytes of a string by its index.
// Design intent: a vocabulary has some hundred thousand strings. In one block of memory they cost no allocations, and the garbage collector has nothing to do with them.
using System.Text;

namespace Tedd.LLM.Gguf;

/// <summary>Strings of valid UTF-8 in one block of memory. String i has the bytes from Starts[i] to Starts[i + 1].</summary>
internal sealed class Utf8Strings(byte[] bytes, int[] starts)
{
    public static readonly Utf8Strings Empty = new([], [0]);

    public byte[] Bytes => bytes;
    public int[] Starts => starts;
    public int Count => starts.Length - 1;
    public ReadOnlySpan<byte> this[int index] => bytes.AsSpan(starts[index], starts[index + 1] - starts[index]);

    /// <summary>The string as text.</summary>
    public string GetText(int index) => Encoding.UTF8.GetString(this[index]);

    public static Utf8Strings From(string[] values)
    {
        var starts = new int[values.Length + 1];
        for (var i = 0; i < values.Length; i++) starts[i + 1] = checked(starts[i] + Encoding.UTF8.GetByteCount(values[i]));
        var bytes = new byte[starts[^1]];
        for (var i = 0; i < values.Length; i++) Encoding.UTF8.GetBytes(values[i], bytes.AsSpan(starts[i]));
        return new(bytes, starts);
    }
}
