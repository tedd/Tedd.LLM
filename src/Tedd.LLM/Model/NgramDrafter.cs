// Purpose: predict the next tokens of a sequence from earlier occurrences of its last tokens, as drafts for speculative decoding without a draft model.
// Responsibilities: count the continuations of every 4-, 3- and 2-token context, estimate how probable it is that a draft is correct, and stop when it is not worth its cost.
// Design intent: a wrong draft costs time only, so the estimates adapt to the observed text; Append costs less than 1 µs per token and does not allocate while the table has room.
using System.Numerics;

namespace Tedd.LLM.Model;

/// <summary>N-gram lookup over the prompt and the reply of one sequence.</summary>
public sealed class NgramDrafter
{
    private const int MinOrder = 2, MaxOrder = 4;

    // A draft must be worth 20 % more than its cost, because both the probability and the cost are estimates.
    private const float Margin = 1.2f;

    // Weight of the newest observation in the acceptance estimate of its class.
    private const float LearningRate = 0.11f;

    // Acceptance probability before the first observation. Rows: certainty of the continuation (seen once, seen more often without an exception, more than half,
    // other). Columns: length of the run of correct predictions before it (0, 1-3, 4-7, 8 and more).
    private static ReadOnlySpan<float> InitialAcceptance =>
    [
        0.30f, 0.50f, 0.70f, 0.90f,
        0.60f, 0.75f, 0.85f, 0.95f,
        0.35f, 0.35f, 0.40f, 0.50f,
        0.08f, 0.10f, 0.15f, 0.20f
    ];

    /// <summary>The two most frequent continuations of one context. An empty slot has the key 0.</summary>
    private struct Slot
    {
        public ulong Key;
        public int First, Second;
        public int FirstCount, SecondCount, Total;
    }

    /// <summary>The last tokens, the newest in D.</summary>
    private struct Window
    {
        public int A, B, C, D, Count;

        public void Push(int token)
        {
            (A, B, C, D) = (B, C, D, token);
            Count = Math.Min(Count + 1, MaxOrder);
        }

        // Never 0. The order is above the bits of a token, so no token can cancel it. A collision of two contexts gives a bad draft at worst.
        public readonly ulong Key(int order)
        {
            var h = Mix(Mix((ulong)order << 32, C), D);
            if (order > 2) h = Mix(h, B);
            if (order > 3) h = Mix(h, A);
            return h | 1;
        }

        private static ulong Mix(ulong h, int token)
        {
            h = (h ^ (uint)token) * 0x9E3779B97F4A7C15UL;
            return h ^ (h >> 32);
        }
    }

    private readonly float[] _acceptance = InitialAcceptance.ToArray();
    private Slot[] _slots;
    private int _usedSlots;
    private Window _window;
    private int _correctRun;

    /// <summary>Learn the tokens that are already in the sequence.</summary>
    public NgramDrafter(ReadOnlySpan<int> context)
    {
        _slots = new Slot[BitOperations.RoundUpToPowerOf2((uint)Math.Max(1024, context.Length * 4))];
        foreach (var token in context) Learn(token);
    }

    /// <summary>Add the next token of the sequence. Whether the table had predicted it changes the acceptance estimates.</summary>
    public void Append(int token)
    {
        if (TryPredict(_window, _correctRun, out var predicted, out var kind))
        {
            var correct = predicted == token;
            _acceptance[kind] += ((correct ? 1f : 0f) - _acceptance[kind]) * LearningRate;
            _correctRun = correct ? _correctRun + 1 : 0;
        }
        else
        {
            _correctRun = 0;
        }
        Learn(token);
    }

    /// <summary>
    /// Write the probable next tokens to <paramref name="draft"/> and return their number. <paramref name="cost"/> is the time that one more token adds to a pass,
    /// relative to a pass with one token. A token is added while it increases the expected number of accepted tokens per time.
    /// </summary>
    public int Draft(Span<int> draft, float cost)
    {
        var window = _window;
        var run = _correctRun;
        float probability = 1f, expectedTokens = 1f;
        var count = 0;
        while (count < draft.Length && TryPredict(window, run, out var token, out var kind))
        {
            probability *= _acceptance[kind];
            if (probability * (1f + cost * count) <= Margin * cost * expectedTokens) break;
            draft[count++] = token;
            expectedTokens += probability;
            window.Push(token);
            run++;
        }
        return count;
    }

    // The longest known context decides. kind is the index in the acceptance table.
    private bool TryPredict(in Window window, int correctRun, out int token, out int kind)
    {
        for (var order = window.Count; order >= MinOrder; order--)
        {
            ref var slot = ref Find(window.Key(order));
            if (slot.Key == 0) continue;
            token = slot.First;
            var certainty = slot.FirstCount == slot.Total ? (slot.Total == 1 ? 0 : 1) : slot.FirstCount * 2 > slot.Total ? 2 : 3;
            kind = certainty * 4 + correctRun switch { 0 => 0, <= 3 => 1, <= 7 => 2, _ => 3 };
            return true;
        }
        token = kind = 0;
        return false;
    }

    private void Learn(int token)
    {
        if ((_usedSlots + MaxOrder) * 4 > _slots.Length * 3) Grow();
        for (var order = MinOrder; order <= _window.Count; order++)
        {
            var key = _window.Key(order);
            ref var slot = ref Find(key);
            if (slot.Key == 0)
            {
                slot = new Slot { Key = key, First = token, FirstCount = 1, Total = 1 };
                _usedSlots++;
                continue;
            }

            slot.Total++;
            if (slot.First == token)
            {
                slot.FirstCount++;
                continue;
            }
            // A new continuation replaces the less frequent one. With equal counts, the newer continuation is the better prediction.
            slot.SecondCount = slot.SecondCount > 0 && slot.Second == token ? slot.SecondCount + 1 : 1;
            slot.Second = token;
            if (slot.SecondCount >= slot.FirstCount)
            {
                (slot.First, slot.Second) = (slot.Second, slot.First);
                (slot.FirstCount, slot.SecondCount) = (slot.SecondCount, slot.FirstCount);
            }
        }
        _window.Push(token);
    }

    // The slot of the key, or the empty slot where it belongs.
    private ref Slot Find(ulong key)
    {
        var mask = _slots.Length - 1;
        var i = (int)(key >> 32) & mask;
        while (_slots[i].Key != key && _slots[i].Key != 0) i = (i + 1) & mask;
        return ref _slots[i];
    }

    private void Grow()
    {
        var old = _slots;
        _slots = new Slot[old.Length * 2];
        foreach (var slot in old)
            if (slot.Key != 0) Find(slot.Key) = slot;
    }
}
