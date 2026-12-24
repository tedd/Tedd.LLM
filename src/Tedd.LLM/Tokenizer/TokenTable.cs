// Purpose: find the id of a token by its text.
// Responsibilities: a hash table on the UTF-8 bytes of the vocabulary, for texts and for the two parts of a BPE merge.
// Design intent: the start of a program builds this table, thus it needs no object for a token, and AggressiveOptimization gives its methods their final code at the first call.
// The hash of a text continues the hash of its start, thus the parts of a merge are never joined.
using System.Buffers;
using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text.Unicode;
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Tokenizer;

/// <summary>The ids of the tokens by their text. If tokens have the same text, the first one counts. Immutable after construction.</summary>
internal sealed class TokenTable
{
    private const uint Seed = uint.MaxValue; // With 0, texts of zeros would all have the hash 0.
    private readonly Utf8Strings _texts;
    private readonly ulong[] _slots; // The hash in the upper half and the id + 1 in the lower half, or 0

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public TokenTable(Utf8Strings texts)
    {
        _texts = texts;
        _slots = new ulong[BitOperations.RoundUpToPowerOf2((uint)Math.Max(16, texts.Count * 2L))];
        for (var id = 0; id < texts.Count; id++)
        {
            var hash = Hash(Seed, texts[id]);
            var slot = FindSlot(hash, texts[id], default);
            if (_slots[slot] == 0) _slots[slot] = (ulong)hash << 32 | (uint)(id + 1);
        }
    }

    /// <summary>The id of the token with this text, or -1.</summary>
    public int Find(ReadOnlySpan<byte> text) => IdAt(FindSlot(Hash(Seed, text), text, default));

    /// <summary>The id of the token with this text, or -1. A text with a half of a surrogate pair is not the text of a token.</summary>
    public int Find(ReadOnlySpan<char> text)
    {
        const int onStack = 512;
        var rented = text.Length * 3 > onStack ? ArrayPool<byte>.Shared.Rent(text.Length * 3) : null;
        var utf8 = rented ?? stackalloc byte[onStack];
        var id = Utf8.FromUtf16(text, utf8, out _, out var length, replaceInvalidSequences: false) == OperationStatus.Done ? Find(utf8[..length]) : -1;
        if (rented != null) ArrayPool<byte>.Shared.Return(rented);
        return id;
    }

    /// <summary>The ids of two texts and of the text that they give together. An id is -1 if there is no such token.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public (int Left, int Right, int Merged) FindMerge(ReadOnlySpan<byte> left, ReadOnlySpan<byte> right)
    {
        var hash = Hash(Seed, left);
        return (IdAt(FindSlot(hash, left, default)), Find(right), IdAt(FindSlot(Hash(hash, right), left, right)));
    }

    private int IdAt(int slot) => (int)(uint)_slots[slot] - 1;

    /// <summary>The slot of the token whose text is <paramref name="start"/> and then <paramref name="end"/>, or the free slot for it.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int FindSlot(uint hash, ReadOnlySpan<byte> start, ReadOnlySpan<byte> end)
    {
        var slots = _slots;
        for (var slot = hash; ; slot++)
        {
            var i = (int)(slot & (uint)(slots.Length - 1));
            var entry = slots[i];
            if (entry == 0) return i;
            if ((uint)(entry >> 32) != hash) continue;
            var text = _texts[(int)(uint)entry - 1];
            if (text.Length == start.Length + end.Length && text.StartsWith(start) && text.EndsWith(end)) return i;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static uint Hash(uint hash, ReadOnlySpan<byte> text)
    {
        for (; text.Length >= 8; text = text[8..]) hash = BitOperations.Crc32C(hash, BinaryPrimitives.ReadUInt64LittleEndian(text));
        foreach (var b in text) hash = BitOperations.Crc32C(hash, b);
        return hash;
    }
}

/// <summary>The bytes that each token adds to a text.</summary>
internal sealed class TokenPieces(byte[] bytes, int[] starts, int[] lengths)
{
    public int Count => lengths.Length;
    public ReadOnlySpan<byte> this[int id] => bytes.AsSpan(starts[id], lengths[id]);
}
