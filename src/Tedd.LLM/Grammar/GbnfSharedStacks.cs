// Purpose: hold and advance the states of a GBNF grammar that have too many stacks for a step of each stack.
// Responsibilities: store the common parts of many stacks only once, and advance such a set of stacks by one character.
// Design intent: each level of an ambiguous nested grammar multiplies the number of stacks, but all of them continue in the same few ways. A step examines each position only once
// for each way to continue, so its time and memory are polynomial and its result is exact (a graph-structured stack, as in a GLL parser). States with few stacks do not need this.
using System.Runtime.InteropServices;
using static Tedd.LLM.Grammar.GbnfGrammar;
using static Tedd.LLM.Grammar.GbnfState;

namespace Tedd.LLM.Grammar;

/// <summary>
/// Sets of stacks with shared parts. Each stack of such a set is a pair of a tail and a position: the text continues at the position, and then in one of the ways of the tail.
/// A tail is a list of such pairs, one for each position behind a reference to the rule. It has a number, which is higher than the numbers of the tails in its pairs.
/// The set has an empty stack when the text can end.
/// </summary>
internal sealed class GbnfSharedStacks(GbnfGrammar grammar)
{
    private const int None = -1;
    private const long EndOfText = -1; // The pair behind the root rule. It has no tail and no position.

    private readonly StackArena _tails = new();
    private readonly StackArena _seen = new();
    private readonly PriorityQueue<long, long> _calls = new(); // The pairs behind the references to a rule, by the order of the rules
    private readonly List<long> _pairs = [];                   // The pairs of the next tail

    /// <summary>True when a tail had no space. After that, only a copy can be used.</summary>
    public bool IsFull { get; private set; }

    public int TailCount => _tails.StackCount;

    public bool IsHalfFull => IsFull || _tails.StackCount > StackArena.MaxStacks / 2 || _tails.FrameCount > StackArena.MaxFrames / 2;

    /// <summary>A new object that has only the tails of <paramref name="stacks"/>. The numbers in this set change to those of the new object.</summary>
    public GbnfSharedStacks Copy(StackArena stacks)
    {
        var isUsed = new bool[_tails.StackCount];
        for (var i = 0; i < stacks.StackCount; i++)
            if (stacks.Lengths[i] > 0) isUsed[stacks.Frames[stacks.Offsets[i]]] = true;
        for (var tail = isUsed.Length - 1; tail >= 0; tail--)
            if (isUsed[tail])
                foreach (var pair in Pairs(tail))
                    if (pair != EndOfText) isUsed[(int)pair] = true;

        var copy = new GbnfSharedStacks(grammar);
        var numbers = new int[isUsed.Length];
        for (var tail = 0; tail < isUsed.Length; tail++)
        {
            if (!isUsed[tail]) continue;
            foreach (var pair in Pairs(tail)) copy._pairs.Add(pair == EndOfText ? pair : Pair(numbers[(int)pair], (int)(pair >> 32)));
            copy.TryAddTail(out numbers[tail]);
        }

        var set = new StackArena();
        for (var i = 0; i < stacks.StackCount; i++)
        {
            var offset = stacks.Offsets[i];
            set.TryPush(stacks.Lengths[i] == 0 ? [] : [numbers[stacks.Frames[offset]], stacks.Frames[offset + 1]]);
        }
        stacks.CopyFrom(set);
        return copy;
    }

    // Each of the next methods returns false when it needs too much memory, or more work than is left. The work is the number of the positions that it examines.

    /// <summary>Write the set at the start of a text to <paramref name="result"/>.</summary>
    public bool TryStart(StackArena result, ref long workLeft)
    {
        _seen.Clear();
        _pairs.Add(EndOfText);
        if (!TryAddTail(out var tail)) return false;
        foreach (var alternative in grammar.RuleAlts[grammar.RootRuleId]) _seen.TryPush([tail, alternative]);
        return TryExpand(result, ref workLeft);
    }

    /// <summary>Write the set of <paramref name="stacks"/>, which do not have shared parts, to <paramref name="result"/>.</summary>
    public bool TryShare(StackArena stacks, StackArena result, ref long workLeft)
    {
        result.Clear();
        workLeft -= stacks.FrameCount;
        // A tree of the stacks from their tops to their bottoms. Each branch is a pair of the branch above it, which has a lower number, and a frame.
        var tree = _seen;
        tree.Clear();
        for (var i = 0; i < stacks.StackCount; i++)
        {
            var branch = None;
            for (var frame = stacks.Offsets[i] + stacks.Lengths[i] - 1; frame >= stacks.Offsets[i]; frame--)
            {
                if (!tree.HasRoom(2, 2)) return false;
                branch = tree.FindOrPush([branch, stacks.Frames[frame]]);
            }
            tree.FindOrPush([branch, None]);
        }

        // From the last branch to the first, so that all branches below a branch have their tail. Equal parts of the tree get the same tail.
        var tails = new int[tree.StackCount];
        var below = new int[tree.StackCount];  // The number of the first branch below a branch + 1, or 0
        var beside = new int[tree.StackCount]; // The number of the next branch below the same branch + 1, or 0
        for (var branch = tree.StackCount - 1; branch >= 0; branch--)
        {
            var (above, position) = (tree.Frames[2 * branch], tree.Frames[2 * branch + 1]);
            for (var next = below[branch]; next != 0; next = beside[next - 1]) _pairs.Add(Pair(tails[next - 1], tree.Frames[2 * next - 1]));
            if (position == None) tails[branch] = None;
            else if (!TryAddTail(out tails[branch])) return false;

            if (above != None) (beside[branch], below[above]) = (below[above], branch + 1);
            else result.TryPush(position == None ? [] : [tails[branch], position]);
        }
        return true;
    }

    /// <summary>Write the set that follows from <paramref name="stacks"/> with one more character to <paramref name="result"/>.</summary>
    public bool TryStep(StackArena stacks, StackArena result, uint character, ref long workLeft)
    {
        workLeft -= stacks.StackCount;
        _seen.Clear();
        for (var i = 0; i < stacks.StackCount; i++)
        {
            if (stacks.Lengths[i] == 0) continue;
            var (tail, position) = (stacks.Frames[stacks.Offsets[i]], stacks.Frames[stacks.Offsets[i] + 1]);
            ref readonly var info = ref grammar.CharClasses[position];
            if (MatchesCharClassFast(grammar.Elements, position, in info, character)) _seen.TryPush([tail, info.NextOffset]);
        }
        return TryExpand(result, ref workLeft);
    }

    /// <summary>Write the set that follows from the pairs of _seen without a character to <paramref name="result"/>. Each of its positions is a terminal.</summary>
    private bool TryExpand(StackArena result, ref long workLeft)
    {
        var elements = grammar.Elements;
        result.Clear();
        _calls.Clear();
        // Each pair that is added to _seen is examined once.
        for (var i = 0; ; i++)
        {
            while (i == _seen.StackCount)
            {
                // The rules follow in an order in which a rule only refers to later rules before it reads a character. So all references to the next rule are known now.
                if (!_calls.TryPeek(out _, out var call)) return true;
                while (_calls.TryPeek(out _, out var other) && other == call) _pairs.Add(_calls.Dequeue());
                workLeft -= _pairs.Count;
                if (!TryAddTail(out var newTail)) return false;
                foreach (var alternative in grammar.RuleAlts[(int)call]) _seen.TryPush([newTail, alternative]);
            }
            if (!_seen.HasRoom(1, 2) || --workLeft < 0) return false;

            var (tail, position) = (_seen.Frames[2 * i], _seen.Frames[2 * i + 1]);
            var (type, value) = elements[position];
            if (type is ElementType.End or ElementType.Alt)
            {
                var pairs = Pairs(tail);
                workLeft -= pairs.Length;
                foreach (var pair in pairs)
                {
                    if (pair == EndOfText) result.TryPush([]);
                    else _seen.TryPush([(int)pair, (int)(pair >> 32)]);
                }
            }
            else if (type != ElementType.RuleRef)
            {
                result.TryPush([tail, position]);
            }
            else if (elements[position + 1].Type is ElementType.End or ElementType.Alt)
            {
                // Without a rest behind the reference, the text continues in the ways of the present rule. So a repetition does not make the tails longer.
                foreach (var alternative in grammar.RuleAlts[value]) _seen.TryPush([tail, alternative]);
            }
            else
            {
                _calls.Enqueue(Pair(tail, position + 1), (long)-grammar.RuleGroups[value] << 32 | value);
                if (grammar.RuleCanBeEmpty[value]) _seen.TryPush([tail, position + 1]);
            }
        }
    }

    private static long Pair(int tail, int position) => (long)position << 32 | (uint)tail;

    private ReadOnlySpan<long> Pairs(int tail) => MemoryMarshal.Cast<int, long>(_tails.Frames.AsSpan(_tails.Offsets[tail], _tails.Lengths[tail]));

    /// <summary>The number of the tail with the pairs of _pairs, which is empty after this. Returns false when the tail has no space.</summary>
    private bool TryAddTail(out int tail)
    {
        var pairs = CollectionsMarshal.AsSpan(_pairs);
        IsFull |= !_tails.HasRoom(1, 2 * pairs.Length);
        tail = None;
        if (!IsFull)
        {
            pairs.Sort();
            tail = _tails.FindOrPush(MemoryMarshal.Cast<long, int>(pairs));
        }
        _pairs.Clear();
        return !IsFull;
    }
}
