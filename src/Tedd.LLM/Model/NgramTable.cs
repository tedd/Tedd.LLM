// Purpose: count which tokens follow each short context of a text.
// Responsibilities: find the most frequent continuation of the longest known context, grow up to a limit, and then forget the rare contexts.
// Design intent: an entry has a hash value instead of its context, because a collision gives a wrong draft at worst. Learn needs less than 1 µs and does not allocate while the
// table has room.
using System.Numerics;

namespace Tedd.LLM.Model;

/// <summary>The last tokens of a text, the newest in D.</summary>
internal struct NgramContext
{
    public const int MaxOrder = 4;

    public int A, B, C, D, Count;

    public void Push(int token)
    {
        (A, B, C, D) = (B, C, D, token);
        Count = Math.Min(Count + 1, MaxOrder);
    }

    /// <summary>The hash value of the last <paramref name="order"/> tokens, never 0. The order is above the bits of a token, so no token can cancel it.</summary>
    public readonly ulong Key(int order)
    {
        var h = Mix((ulong)order << 32, D);
        if (order > 1) h = Mix(h, C);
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

/// <summary>The two most frequent continuations of one context. An empty entry has the key 0.</summary>
internal struct NgramEntry
{
    public ulong Key;
    public int First, Second;
    public int FirstCount, SecondCount, Total;
}

/// <summary>A hash table of contexts with <paramref name="minOrder"/> to <paramref name="maxOrder"/> tokens. The lengths are powers of 2.</summary>
internal sealed class NgramTable(int minOrder, int maxOrder, int initialLength, int maxLength)
{
    private NgramEntry[] _entries = new NgramEntry[initialLength];
    private int _used;

    public int Length => _entries.Length;

    /// <summary>Get the entry of the longest known context. The result is the number of its tokens, or 0 if the table knows none.</summary>
    public int Find(in NgramContext context, out NgramEntry entry)
    {
        for (var order = Math.Min(context.Count, maxOrder); order >= minOrder; order--)
        {
            entry = Find(context.Key(order));
            if (entry.Key != 0) return order;
        }
        entry = default;
        return 0;
    }

    /// <summary>Count <paramref name="token"/> as the continuation of <paramref name="context"/>.</summary>
    public void Learn(in NgramContext context, int token)
    {
        while ((_used + maxOrder) * 4 > _entries.Length * 3) MakeRoom();
        for (var order = minOrder; order <= Math.Min(context.Count, maxOrder); order++)
        {
            var key = context.Key(order);
            ref var entry = ref Find(key);
            if (entry.Key == 0)
            {
                entry = new NgramEntry { Key = key, First = token, FirstCount = 1, Total = 1 };
                _used++;
                continue;
            }

            entry.Total++;
            if (entry.First == token)
            {
                entry.FirstCount++;
                continue;
            }
            // A new continuation replaces the less frequent one. With equal counts, the newer continuation is the better prediction.
            entry.SecondCount = entry.SecondCount > 0 && entry.Second == token ? entry.SecondCount + 1 : 1;
            entry.Second = token;
            if (entry.SecondCount >= entry.FirstCount)
            {
                (entry.First, entry.Second) = (entry.Second, entry.First);
                (entry.FirstCount, entry.SecondCount) = (entry.SecondCount, entry.FirstCount);
            }
        }
    }

    // The entry of the key, or the empty entry where it belongs.
    private ref NgramEntry Find(ulong key)
    {
        var mask = _entries.Length - 1;
        var i = (int)(key >> 32) & mask;
        while (_entries[i].Key != key && _entries[i].Key != 0) i = (i + 1) & mask;
        return ref _entries[i];
    }

    // A table of the maximum length halves all counts. A context that was seen once is then forgotten, and a frequent one stays.
    private void MakeRoom()
    {
        var old = _entries;
        var halve = old.Length >= maxLength;
        _entries = new NgramEntry[halve ? old.Length : old.Length * 2];
        _used = 0;
        foreach (var o in old)
        {
            var entry = o;
            if (halve) (entry.FirstCount, entry.SecondCount, entry.Total) = (entry.FirstCount / 2, entry.SecondCount / 2, entry.Total / 2);
            if (entry.FirstCount == 0) continue;
            Find(entry.Key) = entry;
            _used++;
        }
    }
}
