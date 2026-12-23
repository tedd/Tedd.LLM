// Purpose: find the tokens that a grammar state accepts, and the best of them.
// Responsibilities: give the list of accepted tokens when it is short, and the top candidates of a logit vector for stochastic sampling.
// Design intent: exact results without a grammar test of the complete vocabulary. Structural states have few accepted tokens, and in open text nearly all of the best tokens are accepted.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Tedd.LLM.Tokenizer;

namespace Tedd.LLM.Grammar;

/// <summary>Finds the tokens that a <see cref="GbnfState"/> accepts. The filter follows the state. It is not thread-safe.</summary>
public sealed class GrammarTokenFilter
{
    /// <summary>Longest list that <see cref="TryGetAcceptedTokens"/> returns.</summary>
    public const int MaxAcceptedTokens = 4096;

    private const int BestCount = 256;

    private readonly LlmTokenizer _tokenizer;
    private readonly GbnfState _state;
    private int[] _accepted = [];
    private int _acceptedCount;
    private int _acceptedVersion;
    private bool _hasAccepted;
    private TokenCandidate[] _candidates = [];

    public GrammarTokenFilter(LlmTokenizer tokenizer, GbnfState state)
    {
        _tokenizer = tokenizer ?? throw new ArgumentNullException(nameof(tokenizer));
        _state = state ?? throw new ArgumentNullException(nameof(state));
    }

    /// <summary>
    /// The ids of all tokens that the state accepts now, in no specified order. Returns false when the state accepts open text or more than
    /// <see cref="MaxAcceptedTokens"/> tokens. The list is valid until the next call of a method of this filter.
    /// </summary>
    public bool TryGetAcceptedTokens(out ReadOnlySpan<int> ids)
    {
        if (!_hasAccepted || _acceptedVersion != _state.Version)
        {
            if (_accepted.Length < MaxAcceptedTokens) _accepted = new int[MaxAcceptedTokens];
            _acceptedCount = _state.EnumerateTokens(_tokenizer.GrammarIndex, _accepted.AsSpan(0, MaxAcceptedTokens), onlyIfFew: true);
            _acceptedVersion = _state.Version;
            _hasAccepted = true;
        }
        ids = _acceptedCount >= 0 ? _accepted.AsSpan(0, _acceptedCount) : default;
        return _acceptedCount >= 0;
    }

    /// <summary>
    /// The <paramref name="count"/> accepted tokens with the highest logits (fewer when the state accepts fewer), by descending logit and then by ascending id.
    /// Tokens whose logit is NaN or negative infinity are never candidates. The result is valid until the next call of a method of this filter.
    /// </summary>
    public Span<TokenCandidate> TopCandidates(ReadOnlySpan<float> logits, int count)
    {
        logits = logits[..Math.Min(logits.Length, _tokenizer.VocabSize)];
        if (TryGetAcceptedTokens(out var ids))
            return Best(logits, ids, count);

        if (count < BestCount && logits.Length > BestCount)
        {
            if (_candidates.Length < BestCount) _candidates = new TokenCandidate[BestCount];
            var best = _candidates.AsSpan(0, GreedyGrammarSampler.SimdTopK(logits, _candidates.AsSpan(0, BestCount)));
            // More tokens can have the logit of the last entry, so only the entries above it are certain.
            var limit = best[^1].Logit;
            var found = 0;
            foreach (var c in best)
            {
                if (!(c.Logit > limit)) break;
                if (!IsAccepted(c.Id)) continue;
                best[found++] = c;
                if (found == count) return best[..found];
            }
        }

        if (count > MaxAcceptedTokens && _state.IsAligned)
        {
            // All or most of the vocabulary: walk the grammar once per common prefix, not once per token.
            if (_accepted.Length < _tokenizer.VocabSize) _accepted = new int[_tokenizer.VocabSize];
            _hasAccepted = false;
            var accepted = _state.EnumerateTokens(_tokenizer.GrammarIndex, _accepted, onlyIfFew: false);
            if (accepted >= 0) return Best(logits, _accepted.AsSpan(0, accepted), count);
        }

        if (_candidates.Length < logits.Length) _candidates = new TokenCandidate[logits.Length];
        var all = _candidates.AsSpan(0, SortDescending(logits, _candidates));
        var kept = 0;
        foreach (var c in all)
        {
            if (!IsAccepted(c.Id)) continue;
            all[kept++] = c;
            if (kept == count) break;
        }
        return all[..kept];
    }

    private Span<TokenCandidate> Best(ReadOnlySpan<float> logits, ReadOnlySpan<int> ids, int count)
    {
        if (_candidates.Length < ids.Length) _candidates = new TokenCandidate[ids.Length];
        var n = 0;
        foreach (var id in ids)
            if ((uint)id < (uint)logits.Length && logits[id] > float.NegativeInfinity)
                _candidates[n++] = new TokenCandidate(id, logits[id]);
        var found = _candidates.AsSpan(0, n);
        SortDescending(found);
        return found[..Math.Min(n, count)];
    }

    private bool IsAccepted(int id)
    {
        var first = _tokenizer.SamplerFirstByte[id];
        return first <= 128 ? _state.CanAcceptUtf8(_tokenizer.GetNormalTokenBytesUnsafe(id)) : first == 254 && _state.CanTerminate;
    }

    /// <summary>
    /// Write all tokens whose logit is not NaN and not negative infinity to <paramref name="destination"/>, by descending logit and then by ascending id.
    /// Returns their number.
    /// </summary>
    public static int SortDescending(ReadOnlySpan<float> logits, Span<TokenCandidate> destination)
    {
        var n = 0;
        for (var i = 0; i < logits.Length; i++)
            if (logits[i] > float.NegativeInfinity)
                destination[n++] = new TokenCandidate(i, logits[i]);
        SortDescending(destination[..n]);
        return n;
    }

    /// <summary>Sort by descending logit and then by ascending id. NaN is not permitted.</summary>
    private static void SortDescending(Span<TokenCandidate> items)
    {
        if (items.Length < 512)
        {
            items.Sort(static (a, b) => a.Logit != b.Logit ? (a.Logit > b.Logit ? -1 : 1) : a.Id.CompareTo(b.Id));
            return;
        }

        // Radix sort with an integer key that has the wanted order: the complement of the logit bits in the high half, the id in the low half.
        // The ids need 3 passes less when they are already ascending.
        var rented = System.Buffers.ArrayPool<ulong>.Shared.Rent(2 * items.Length);
        var from = rented.AsSpan(0, items.Length);
        var to = rented.AsSpan(items.Length, items.Length);
        var ascending = true;
        for (var i = 0; i < items.Length; i++)
        {
            var bits = BitConverter.SingleToUInt32Bits(items[i].Logit + 0f); // -0 becomes +0
            var order = ~(bits ^ ((uint)((int)bits >> 31) | 0x80000000u));
            from[i] = (ulong)order << 32 | (uint)items[i].Id;
            ascending &= i == 0 || items[i].Id > items[i - 1].Id;
        }
        Span<int> starts = stackalloc int[2048];
        for (var shift = ascending ? 32 : 0; shift < 64; shift += shift == 22 ? 10 : 11)
        {
            starts.Clear();
            foreach (var key in from) starts[(int)(key >> shift) & Mask(shift)]++;
            for (int i = 0, sum = 0; i < starts.Length; i++) (starts[i], sum) = (sum, sum + starts[i]);
            foreach (var key in from) to[starts[(int)(key >> shift) & Mask(shift)]++] = key;
            var swap = from;
            from = to;
            to = swap;
        }
        for (var i = 0; i < items.Length; i++)
        {
            var id = (int)(uint)from[i];
            var order = ~(uint)(from[i] >> 32);
            items[i] = new TokenCandidate(id, BitConverter.UInt32BitsToSingle(order ^ (((order >> 31) - 1) | 0x80000000u)));
        }
        System.Buffers.ArrayPool<ulong>.Shared.Return(rented);
    }

    // Digits of 11, 11 and 10 bits in each half of the key.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Mask(int shift) => shift is 22 or 54 ? 0x3FF : 0x7FF;
}
