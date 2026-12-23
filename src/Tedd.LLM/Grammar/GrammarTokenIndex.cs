// Purpose: list all vocabulary tokens that a grammar state accepts, without a test of each token.
// Responsibilities: hold the tokens in byte order, and walk them together with the grammar.
// Design intent: tokens with a common prefix are one range, so a byte that the grammar rejects removes all of them in one step. Structural JSON states then cost microseconds.
using System.Buffers.Binary;
using System.Numerics;

namespace Tedd.LLM.Grammar;

/// <summary>The normal tokens of a vocabulary in byte order, grouped by their first byte. Immutable after construction.</summary>
internal sealed class GrammarTokenIndex
{
    internal readonly byte[][] Pieces;
    internal readonly int[] BucketOffsets; // [0..127] ASCII first byte, [128] non-ASCII first byte, [129] end of generation, [130] total
    internal readonly int[] Ids;           // Sorted by bytes, then by id, in each bucket.
    internal readonly ulong[] Prefixes;    // The first 8 bytes of each token in big-endian order, filled with zeros.

    public GrammarTokenIndex(byte[][] pieces, int[] bucketOffsets, int[] bucketTokens)
    {
        Pieces = pieces;
        BucketOffsets = bucketOffsets;
        Ids = (int[])bucketTokens.Clone();
        Prefixes = new ulong[Ids.Length];
        Span<byte> prefix = stackalloc byte[8];
        for (var i = 0; i < bucketOffsets[129]; i++)
        {
            var piece = pieces[Ids[i]];
            prefix.Clear();
            piece.AsSpan(0, Math.Min(8, piece.Length)).CopyTo(prefix);
            Prefixes[i] = BinaryPrimitives.ReadUInt64BigEndian(prefix);
        }
        for (var b = 0; b <= 128; b++)
        {
            int start = bucketOffsets[b], end = bucketOffsets[b + 1];
            Array.Sort(Prefixes, Ids, start, end - start);
            // Tokens with equal prefixes need a comparison of all bytes.
            for (int i = start, j; i < end; i = j)
            {
                for (j = i + 1; j < end && Prefixes[j] == Prefixes[i];) j++;
                if (j - i > 1)
                    Ids.AsSpan(i, j - i).Sort((x, y) =>
                    {
                        var order = pieces[x].AsSpan().SequenceCompareTo(pieces[y]);
                        return order != 0 ? order : x.CompareTo(y);
                    });
            }
        }
    }

    /// <summary>Byte <paramref name="depth"/> of the token at a position, or -1 behind its end.</summary>
    internal int ByteAt(int position, int depth)
    {
        if (depth < 8)
        {
            var b = (int)(Prefixes[position] >> (56 - 8 * depth)) & 0xFF;
            if (b != 0) return b;
        }
        var piece = Pieces[Ids[position]];
        return depth < piece.Length ? piece[depth] : -1;
    }

    /// <summary>The first position in [start, end) whose byte at <paramref name="depth"/> is at least <paramref name="value"/>. The tokens of the range share their first depth bytes.</summary>
    internal int LowerBound(int start, int end, int depth, int value)
    {
        while (start < end)
        {
            var middle = (int)(((uint)start + (uint)end) >> 1);
            if (ByteAt(middle, depth) < value) start = middle + 1; else end = middle;
        }
        return start;
    }
}

public sealed partial class GbnfState
{
    /// <summary>A state that accepts more ASCII characters than this is regarded as open text, which accepts most of the vocabulary.</summary>
    private const int OpenStateCharacters = 48;

    private readonly List<StackArena> _path = [];

    /// <summary>
    /// Write the ids of all tokens that this state accepts, thus the tokens for which <see cref="CanAcceptUtf8"/> is true and the end-of-generation tokens when
    /// <see cref="CanTerminate"/> is true. Returns their number, or -1 when they do not fit in <paramref name="ids"/> or when the state cannot be enumerated.
    /// With <paramref name="onlyIfFew"/>, states of open text return -1 immediately. The order of the ids is not specified.
    /// </summary>
    internal int EnumerateTokens(GrammarTokenIndex index, Span<int> ids, bool onlyIfFew)
    {
        if (!IsAligned) return -1;
        if (onlyIfFew && BitOperations.PopCount(_asciiLo) + BitOperations.PopCount(_asciiHi) > OpenStateCharacters) return -1;
        var count = 0;
        for (var word = 0; word < 2; word++)
        {
            for (var bits = word == 0 ? _asciiLo : _asciiHi; bits != 0; bits &= bits - 1)
            {
                var b = word * 64 + BitOperations.TrailingZeroCount(bits);
                if (!Descend(index, index.BucketOffsets[b], index.BucketOffsets[b + 1], 0, b, _cur, ids, ref count)) return -1;
            }
        }
        if (_acceptsNonAscii && !TestEach(index, index.BucketOffsets[128], index.BucketOffsets[129], ids, ref count)) return -1;
        if (CanTerminate)
        {
            var end = index.Ids.AsSpan(index.BucketOffsets[129]..index.BucketOffsets[130]);
            if (end.Length > ids.Length - count) return -1;
            end.CopyTo(ids[count..]);
            count += end.Length;
        }
        return count;
    }

    /// <summary>Add the accepted tokens of [start, end), which share the first <paramref name="depth"/> + 1 bytes. The last of these bytes is <paramref name="b"/>, and the state accepts it.</summary>
    private bool Descend(GrammarTokenIndex index, int start, int end, int depth, int b, StackArena state, Span<int> ids, ref int count)
    {
        if (start == end) return true;
        if (depth == _path.Count) _path.Add(new StackArena());
        var next = _path[depth];
        StepCodepointArena(state, next, (uint)b, deduplicate: true, out _);
        depth++;
        // As in CanAcceptUtf8, the first-character map decides for a token of one byte.
        if (next.StackCount == 0 && depth > 1) return true;
        for (; start < end && index.ByteAt(start, depth) < 0; start++)
        {
            if (count == ids.Length) return false;
            ids[count++] = index.Ids[start];
        }
        if (start == end || next.StackCount == 0) return true;

        ComputeFirstCharMaskStatic(_grammar.CharClasses, next, out var lo, out var hi, out var acceptsNonAscii, out _);
        for (var word = 0; word < 2; word++)
        {
            for (var bits = word == 0 ? lo : hi; bits != 0; bits &= bits - 1)
            {
                var c = word * 64 + BitOperations.TrailingZeroCount(bits);
                start = index.LowerBound(start, end, depth, c);
                if (start == end) return true;
                var groupEnd = index.LowerBound(start, end, depth, c + 1);
                if (!Descend(index, start, groupEnd, depth, c, next, ids, ref count)) return false;
                start = groupEnd;
            }
        }
        return !acceptsNonAscii || TestEach(index, index.LowerBound(start, end, depth, 128), end, ids, ref count);
    }

    private bool TestEach(GrammarTokenIndex index, int start, int end, Span<int> ids, ref int count)
    {
        for (; start < end; start++)
        {
            var id = index.Ids[start];
            if (!CanAcceptUtf8(index.Pieces[id])) continue;
            if (count == ids.Length) return false;
            ids[count++] = id;
        }
        return true;
    }
}
