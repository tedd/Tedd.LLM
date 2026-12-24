// Purpose: list all vocabulary tokens that a grammar state accepts, without a test of each token.
// Responsibilities: hold the tokens in byte order, and walk them together with the grammar.
// Design intent: tokens with a common prefix are one range, so a byte that the grammar rejects removes all of them in one step. Structural JSON states then cost microseconds.
using System.Buffers.Binary;
using System.Numerics;
using Tedd.LLM.Tokenizer;

namespace Tedd.LLM.Grammar;

/// <summary>The normal tokens of a vocabulary in byte order, grouped by their first byte. Immutable after construction.</summary>
internal sealed class GrammarTokenIndex
{
    internal readonly TokenPieces Pieces;
    internal readonly int[] BucketOffsets; // [0..127] ASCII first byte, [128] non-ASCII first byte, [129] end of generation, [130] total
    internal readonly int[] Ids;           // Sorted by bytes, then by id, in each bucket.
    internal readonly ulong[] Prefixes;    // The first 8 bytes of each token in big-endian order, filled with zeros.

    public GrammarTokenIndex(TokenPieces pieces, int[] bucketOffsets, int[] bucketTokens)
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
            piece[..Math.Min(8, piece.Length)].CopyTo(prefix);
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
                        var order = pieces[x].SequenceCompareTo(pieces[y]);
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

    /// <summary>
    /// The first position in [start, end) whose byte at <paramref name="depth"/> is at least <paramref name="value"/>. The tokens of the range share their first depth bytes.
    /// The search is fast when this position is near the start.
    /// </summary>
    internal int LowerBound(int start, int end, int depth, int value)
    {
        if (start == end || ByteAt(start, depth) >= value) return start;
        start++;
        for (var step = 1; step < end - start; step *= 2)
        {
            if (ByteAt(start + step, depth) >= value)
            {
                end = start + step;
                break;
            }
            start += step + 1;
        }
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
    private const int MaxNodes = 1024;

    /// <summary>A grammar state that an enumeration reached. The transitions and the token list are kept, because generated text returns to the same states often.</summary>
    private sealed class Node
    {
        public StackArena Stacks;
        public ulong AsciiLo, AsciiHi;
        public bool AcceptsNonAscii;
        public Node[] Next; // For each ASCII character, null when it is not known yet
        public int[] Accepted;
        public bool HasMany;
    }

    private Dictionary<ulong, Node> _nodes;

    /// <summary>
    /// The ids of all tokens that this state accepts, in no specified order, when they are at most <paramref name="buffer"/>.Length and the state is not open text.
    /// The buffer is working memory. The result stays valid.
    /// </summary>
    internal bool TryGetFewTokens(GrammarTokenIndex index, Span<int> buffer, out ReadOnlySpan<int> ids)
    {
        ids = default;
        if (!IsAligned || BitOperations.PopCount(_asciiLo) + BitOperations.PopCount(_asciiHi) > OpenStateCharacters) return false;
        var node = Intern(_cur);
        if (node.Accepted == null && !node.HasMany)
        {
            var count = EnumerateTokens(index, buffer);
            if (count >= 0) node.Accepted = buffer[..count].ToArray();
            else node.HasMany = true;
        }
        ids = node.Accepted;
        return !node.HasMany;
    }

    /// <summary>
    /// Write the ids of all tokens that this state accepts, thus the tokens for which <see cref="CanAcceptUtf8"/> is true and the end-of-generation tokens when
    /// <see cref="CanTerminate"/> is true. Returns their number, or -1 when they do not fit in <paramref name="ids"/> or when the state is in the middle of a character.
    /// </summary>
    internal int EnumerateTokens(GrammarTokenIndex index, Span<int> ids)
    {
        if (!IsAligned) return -1;
        var root = Intern(_cur);
        var count = 0;
        for (var word = 0; word < 2; word++)
        {
            for (var bits = word == 0 ? _asciiLo : _asciiHi; bits != 0; bits &= bits - 1)
            {
                var b = word * 64 + BitOperations.TrailingZeroCount(bits);
                if (!Walk(index, index.BucketOffsets[b], index.BucketOffsets[b + 1], 1, Step(root, b), ids, ref count)) return -1;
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

    /// <summary>Add the accepted tokens of [start, end). All of them start with the <paramref name="depth"/> bytes that lead to <paramref name="node"/>.</summary>
    private bool Walk(GrammarTokenIndex index, int start, int end, int depth, Node node, Span<int> ids, ref int count)
    {
        // As in CanAcceptUtf8, the first-character map alone decides for a token of one byte.
        if (start == end || (node.Stacks.StackCount == 0 && depth > 1)) return true;
        for (; start < end && index.ByteAt(start, depth) < 0; start++)
        {
            if (count == ids.Length) return false;
            ids[count++] = index.Ids[start];
        }

        // The tokens and the accepted characters are both in ascending order: skip to the next character that is in both.
        while (start < end)
        {
            var b = index.ByteAt(start, depth);
            var accepted = NextAccepted(node, b);
            if (accepted > b)
            {
                start = index.LowerBound(start, end, depth, accepted);
                continue;
            }
            if (b >= 128) return !node.AcceptsNonAscii || TestEach(index, start, end, ids, ref count);
            var groupEnd = index.LowerBound(start, end, depth, b + 1);
            if (!Walk(index, start, groupEnd, depth + 1, Step(node, b), ids, ref count)) return false;
            start = groupEnd;
        }
        return true;
    }

    /// <summary>The first ASCII character from <paramref name="b"/> on that the state accepts, or max(b, 128).</summary>
    private static int NextAccepted(Node node, int b)
    {
        if (b >= 128) return b;
        if (b < 64)
        {
            var lo = node.AsciiLo >> b;
            if (lo != 0) return b + BitOperations.TrailingZeroCount(lo);
            b = 64;
        }
        var hi = node.AsciiHi >> (b - 64);
        return hi != 0 ? b + BitOperations.TrailingZeroCount(hi) : 128;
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

    private Node Step(Node node, int b)
    {
        node.Next ??= new Node[128];
        if (node.Next[b] is { } known) return known;
        StepCodepointArena(node.Stacks, _probeA, (uint)b, deduplicate: true, out _);
        return node.Next[b] = Intern(_probeA);
    }

    private Node Intern(StackArena stacks)
    {
        var hash = 14695981039346656037UL;
        for (var i = 0; i < stacks.StackCount; i++) hash = BitOperations.RotateLeft(hash ^ stacks.Hashes[i], 27) * 1099511628211UL;
        _nodes ??= [];
        if (_nodes.TryGetValue(hash, out var node) && SameStacks(node.Stacks, stacks)) return node;

        node = new Node { Stacks = new StackArena(Math.Max(1, stacks.StackCount), Math.Max(1, stacks.FrameCount)) };
        node.Stacks.CopyFrom(stacks);
        ComputeFirstCharMaskStatic(_grammar.CharClasses, stacks, out node.AsciiLo, out node.AsciiHi, out node.AcceptsNonAscii, out _);
        if (_nodes.Count >= MaxNodes) _nodes = [];
        _nodes[hash] = node;
        return node;
    }

    private static bool SameStacks(StackArena a, StackArena b)
    {
        if (a.StackCount != b.StackCount) return false;
        for (var i = 0; i < a.StackCount; i++)
            if (!a.Frames.AsSpan(a.Offsets[i], a.Lengths[i]).SequenceEqual(b.Frames.AsSpan(b.Offsets[i], b.Lengths[i]))) return false;
        return true;
    }
}
