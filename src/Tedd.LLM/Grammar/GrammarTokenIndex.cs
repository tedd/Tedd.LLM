// Purpose: list all vocabulary tokens that a grammar state accepts, without a test of each token.
// Responsibilities: hold the tokens in byte order, walk them together with the grammar, and keep the grammar states that the walk and the tests of tokens reach.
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

    private const int MaxNodes = 1024;         // When a state starts. The enumeration of its tokens can add more.
    private const int MaxNodeFrames = 1 << 24; // For the kept nodes together, and again for the spare nodes, because an ambiguous grammar can have states with a million stacks
    private const int NonAscii = 128;

    /// <summary>A grammar state that a test reached. The transitions and the token list are kept, because generated text returns to the same states often.</summary>
    private sealed class Node
    {
        public StackArena Stacks;
        public bool IsShared; // The form of the stacks is that of GbnfSharedStacks
        public Node Shared;   // The same state in this form, null when no step needed it yet. This object itself when it has this form
        public bool IsKept;   // False when the kept nodes need too much memory. This spare object then holds another state after the test.
        public ulong AsciiLo, AsciiHi;
        public bool AcceptsNonAscii;
        public bool SeparatesNonAscii; // The characters above ASCII do not all lead to the same state
        public Node[] Next;   // For each ASCII character, and for all other characters. Null when it is not known yet
        public int[] Accepted;
        public bool HasMany;
    }

    private static readonly Node TooLarge = new() { IsKept = true };

    private Dictionary<ulong, Node> _nodes;
    private long _nodeFrames;  // The size of the kept nodes
    private long _spareFrames; // The size of the spare nodes, also of those in use
    private Node _node;        // The present state, null when it is not known yet
    private readonly Stack<Node> _spareNodes = [];
    private GbnfSharedStacks _sharedStacks; // Holds the shared parts of the nodes, and of the present state when it has this form

    /// <summary>
    /// The ids of all tokens that this state accepts, in no specified order, when they are at most <paramref name="buffer"/>.Length and the state is not open text.
    /// The buffer is working memory. The result stays valid.
    /// </summary>
    internal bool TryGetFewTokens(GrammarTokenIndex index, Span<int> buffer, out ReadOnlySpan<int> ids)
    {
        ids = default;
        if (!IsAligned || BitOperations.PopCount(_asciiLo) + BitOperations.PopCount(_asciiHi) > OpenStateCharacters) return false;
        var node = CurrentNode();
        if (node.Accepted == null && !node.HasMany)
        {
            var count = EnumerateTokens(index, buffer);
            if (count >= 0) node.Accepted = buffer[..count].ToArray();
            else node.HasMany = true;
            _nodeFrames += Math.Max(count, 0);
        }
        ids = node.Accepted;
        return !node.HasMany;
    }

    /// <summary>
    /// Write the ids of all tokens that this state accepts, thus the tokens for which <see cref="CanAcceptUtf8"/> is true and the end-of-generation tokens when
    /// <see cref="CanTerminate"/> is true. Returns their number, or -1 when they do not fit in <paramref name="ids"/>, when the states on the way to a token need too much
    /// memory or when this state is in the middle of a character.
    /// </summary>
    internal int EnumerateTokens(GrammarTokenIndex index, Span<int> ids)
    {
        if (!IsAligned) return -1;
        var root = CurrentNode();
        var count = 0;
        for (var word = 0; word < 2; word++)
        {
            for (var bits = word == 0 ? _asciiLo : _asciiHi; bits != 0; bits &= bits - 1)
            {
                var b = word * 64 + BitOperations.TrailingZeroCount(bits);
                var next = Step(root, (uint)b);
                var fits = Walk(index, index.BucketOffsets[b], index.BucketOffsets[b + 1], 1, next, ids, ref count);
                Release(next);
                if (!fits) return -1;
            }
        }
        if (_acceptsNonAscii && !WalkCharacter(index, index.BucketOffsets[128], index.BucketOffsets[129], 0, root, 0, 0, ids, ref count)) return -1;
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
        if (node == TooLarge || _spareFrames > MaxNodeFrames || _workLeft < _workLimit / 2) return false; // The other half of the work is for the tests of single tokens.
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
                start = index.LowerBound(start + 1, end, depth, accepted);
                continue;
            }
            if (b >= NonAscii) return !node.AcceptsNonAscii || WalkCharacter(index, start, end, depth, node, 0, 0, ids, ref count);
            var groupEnd = index.LowerBound(start + 1, end, depth, b + 1);
            var next = Step(node, (uint)b);
            var fits = Walk(index, start, groupEnd, depth + 1, next, ids, ref count);
            Release(next);
            if (!fits) return false;
            start = groupEnd;
        }
        return true;
    }

    /// <summary>
    /// The same for tokens that continue with a character above ASCII. A token can end in the middle of it. <paramref name="node"/> is the state before this character, and
    /// <paramref name="needed"/> is the number of its missing bytes, or 0 before its first byte.
    /// </summary>
    private bool WalkCharacter(GrammarTokenIndex index, int start, int end, int depth, Node node, int needed, uint character, Span<int> ids, ref int count)
    {
        for (; start < end && index.ByteAt(start, depth) < 0; start++)
        {
            if (count == ids.Length) return false;
            ids[count++] = index.Ids[start];
        }

        for (int groupEnd; start < end; start = groupEnd)
        {
            var b = index.ByteAt(start, depth);
            groupEnd = index.LowerBound(start + 1, end, depth, b + 1);
            var (nextNeeded, nextCharacter) = (needed, character);
            if (!TryAddByte((byte)b, ref nextNeeded, ref nextCharacter)) continue;
            if (nextNeeded > 0)
            {
                if (!WalkCharacter(index, start, groupEnd, depth + 1, node, nextNeeded, nextCharacter, ids, ref count)) return false;
                continue;
            }
            var next = Step(node, nextCharacter);
            var fits = Walk(index, start, groupEnd, depth + 1, next, ids, ref count);
            Release(next);
            if (!fits) return false;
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

    /// <summary>The test of a token with the kept states, or null when these need too much memory.</summary>
    private bool? TestNodes(ReadOnlySpan<byte> utf8)
    {
        var present = CurrentNode();
        var node = present;
        var needed = _pendingUtf8Needed;
        var character = _pendingUtf8Codepoint;
        var isAccepted = true;
        for (var i = 0; i < utf8.Length && isAccepted; i++)
        {
            isAccepted = TryAddByte(utf8[i], ref needed, ref character);
            if (!isAccepted || needed > 0) continue;

            var next = Step(node, character);
            if (node != present) Release(node);
            node = next;
            isAccepted = node == TooLarge || node.Stacks.StackCount > 0;
        }
        if (node != present) Release(node);
        if (isAccepted && node == TooLarge) return null;
        return isAccepted && (needed == 0 || node.AcceptsNonAscii);
    }

    /// <summary>The test of a token whose states need too much memory. Its acceptance keeps only the last state. Thus it shows whether the token is correct or needs too much memory itself.</summary>
    private bool TestByAcceptance(ReadOnlySpan<byte> utf8)
    {
        if (_sharedStacks.IsFull) ClearNodes();
        var copy = Clone();
        copy._workLeft = _workLeft - _sharedStacks.TailCount;
        try
        {
            copy.AcceptBytes(utf8);
        }
        catch (FormatException) when (copy._workLeft >= 0)
        {
            return true;
        }
        finally
        {
            _workLeft = copy._workLeft;
        }
        return copy._pendingUtf8Needed > 0 ? copy._acceptsNonAscii : copy._cur.StackCount > 0;
    }

    private Node CurrentNode()
    {
        if (_node != null) return _node;
        // The tests of this state need the other half of the memory.
        if (_nodes?.Count > MaxNodes || _nodeFrames > MaxNodeFrames / 2 || _sharedStacks is { IsHalfFull: true }) ClearNodes();
        return _node = Intern(_cur, _isShared);
    }

    private void ClearNodes()
    {
        _nodes = null;
        _nodeFrames = 0;
        _spareFrames = 0;
        _node = null;
        _spareNodes.Clear();
        _workLeft -= _sharedStacks?.TailCount ?? 0;
        _sharedStacks = _isShared ? _sharedStacks.Copy(_cur) : null;
    }

    /// <summary>The state after one more character, or <see cref="TooLarge"/>.</summary>
    private Node Step(Node node, uint character)
    {
        if (node == TooLarge) return node;
        var entry = character < NonAscii ? (int)character : node.SeparatesNonAscii ? -1 : NonAscii;
        if (entry >= 0 && node.Next?[entry] is { } known) return known;

        Node next;
        if (node.IsShared) next = _sharedStacks.TryStep(node.Stacks, _probeA, character, ref _workLeft) ? Intern(_probeA, isShared: true) : TooLarge;
        else if (node.Shared == null && StepCodepointArena(node.Stacks, _probeA, character)) next = Intern(_probeA, isShared: false);
        else next = Step(node.Shared ??= Share(node), character);

        if (entry >= 0 && node.IsKept && next.IsKept)
        {
            if (node.Next == null)
            {
                node.Next = new Node[NonAscii + 1];
                _nodeFrames += 2 * node.Next.Length;
            }
            node.Next[entry] = next;
        }
        return next;
    }

    private Node Share(Node node)
    {
        _sharedStacks ??= new GbnfSharedStacks(_grammar);
        return _sharedStacks.TryShare(node.Stacks, _probeA, ref _workLeft) ? Intern(_probeA, isShared: true) : TooLarge;
    }

    private Node Intern(StackArena stacks, bool isShared)
    {
        var hash = isShared ? 1 : 14695981039346656037UL;
        for (var i = 0; i < stacks.StackCount; i++) hash = BitOperations.RotateLeft(hash ^ stacks.Hashes[i], 27) * 1099511628211UL;
        _nodes ??= [];
        if (_nodes.TryGetValue(hash, out var node) && node.IsShared == isShared && SameStacks(node.Stacks, stacks)) return node;

        var isKept = _nodeFrames <= MaxNodeFrames;
        if (!isKept && _spareNodes.TryPop(out node)) _spareFrames -= SizeOf(node);
        else node = new Node { Stacks = new StackArena(Math.Max(1, stacks.StackCount), Math.Max(1, stacks.FrameCount)) };
        node.Stacks.CopyFrom(stacks);
        node.IsShared = isShared;
        node.Shared = isShared ? node : null;
        node.IsKept = isKept;
        ComputeFirstCharMaskStatic(_grammar.CharClasses, stacks, out node.AsciiLo, out node.AsciiHi, out node.AcceptsNonAscii, out _);
        node.SeparatesNonAscii = AnyHasNonAsciiRanges(stacks);
        if (isKept)
        {
            _nodeFrames += SizeOf(node);
            _nodes[hash] = node;
        }
        else _spareFrames += SizeOf(node);
        return node;
    }

    /// <summary>The memory for a state in frames. The arrays with one entry for each stack have the size of four frames.</summary>
    private static int SizeOf(Node node) => 64 + node.Stacks.Frames.Length + 4 * node.Stacks.Offsets.Length;

    private void Release(Node node)
    {
        if (node.IsKept) return;
        if (node.Shared != null && node.Shared != node) Release(node.Shared);
        _spareNodes.Push(node);
    }

    private bool AnyHasNonAsciiRanges(StackArena stacks)
    {
        for (var i = 0; i < stacks.StackCount; i++)
            if (stacks.Lengths[i] > 0 && _grammar.CharClasses[stacks.Frames[stacks.Offsets[i] + stacks.Lengths[i] - 1]].HasNonAsciiRanges) return true;
        return false;
    }

    private static bool SameStacks(StackArena a, StackArena b)
    {
        if (a.StackCount != b.StackCount) return false;
        for (var i = 0; i < a.StackCount; i++)
            if (!a.Frames.AsSpan(a.Offsets[i], a.Lengths[i]).SequenceEqual(b.Frames.AsSpan(b.Offsets[i], b.Lengths[i]))) return false;
        return true;
    }
}
