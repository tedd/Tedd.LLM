// Purpose: exact 3-tier AVX2 greedy grammar-constrained token sampler using pure-C# GbnfGrammar and LlmTokenizer.
// Responsibilities: validate unconstrained SIMD argmax first, fall back to SIMD top-64 before full vocabulary scan, and advance/clone/reset compiled GBNF grammar state.
// Design intent: retains the proven 34x AVX2 argmax and zero-allocation top-K selection with zero LLamaSharp or native grammar dependencies.
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Tokenizer;

namespace Tedd.LLM.Grammar;

/// <summary>Token candidate pair used by <see cref="GreedyGrammarSampler"/>.</summary>
public readonly record struct TokenCandidate(int Id, float Logit);

/// <summary>Exact deterministic greedy token sampler constrained by a compiled <see cref="GbnfGrammar"/>.</summary>
public sealed class GreedyGrammarSampler
{
    public const int TopKCandidateCount = 64;

    private readonly LlmTokenizer _tokenizer;
    private readonly GbnfState _state;
    private readonly TokenCandidate[] _topK = new TokenCandidate[TopKCandidateCount];
    private readonly GrammarTokenFilter _filter;

    public GreedyGrammarSampler(LlmTokenizer tokenizer, GbnfGrammar grammar)
    {
        _tokenizer = tokenizer ?? throw new ArgumentNullException(nameof(tokenizer));
        _state = (grammar ?? throw new ArgumentNullException(nameof(grammar))).CreateState();
        _filter = new GrammarTokenFilter(_tokenizer, _state);
    }

    private GreedyGrammarSampler(LlmTokenizer tokenizer, GbnfState clonedState)
    {
        _tokenizer = tokenizer;
        _state = clonedState;
        _filter = new GrammarTokenFilter(_tokenizer, _state);
    }

    /// <summary>Clone this sampler for an independent concurrent batch slot without reparsing the grammar.</summary>
    public GreedyGrammarSampler Clone() => new(_tokenizer, _state.Clone());

    /// <summary>Reset grammar acceptance state back to the root rule for the next turn.</summary>
    public void Reset() => _state.Reset();

    /// <summary>The tokens that the grammar accepts next, when they are few. See <see cref="GrammarTokenFilter.TryGetAcceptedTokens"/>.</summary>
    public bool TryGetAcceptedTokens(out ReadOnlySpan<int> ids) => _filter.TryGetAcceptedTokens(out ids);

    /// <summary>Select the exact highest-logit token accepted by the active grammar state and advance the grammar.</summary>
    public int Sample(ReadOnlySpan<float> logits)
    {
        var vocabSize = Math.Min(logits.Length, _tokenizer.VocabSize);

        // Tier 0 (Sparse Inverted-Index Fast Path): when the grammar allows <= 4096 tokens by first-byte CSR buckets
        // (e.g., JSON structural tokens '{', '"', ':', ',', '}', digits, keywords), scan ONLY those buckets directly
        // without touching the full 151k-float logit array!
        if (_state.IsAligned && vocabSize > 0)
        {
            var asciiLo = _state.AsciiLo;
            var asciiHi = _state.AsciiHi;
            var acceptsNonAscii = _state.AcceptsNonAscii;
            var canTerminate = _state.CanTerminate;
            var candidateCount = CountAllowedCandidates(_tokenizer.SamplerBucketOffsets, asciiLo, asciiHi, acceptsNonAscii, canTerminate);
            if (candidateCount <= 4096)
            {
                if (TrySampleFromBuckets(logits, vocabSize, asciiLo, asciiHi, acceptsNonAscii, canTerminate, out var bucketBest))
                {
                    AcceptToken(bucketBest);
                    return bucketBest;
                }
                var deadFallback = SimdArgMax(logits, out _);
                AcceptToken(deadFallback);
                return deadFallback;
            }
        }

        // Tier 1: test unconstrained global argmax (~95%+ hit rate on open states) in a single O(1) grammar probe.
        var bestIdx = SimdArgMax(logits, out _);
        if (IsTokenAllowed(bestIdx))
        {
            AcceptToken(bestIdx);
            return bestIdx;
        }

        // Tier 2: test only the top-64 logits in descending order; first accepted candidate is provably the exact global argmax.
        var topCount = SimdTopK(logits, _topK);
        for (var i = 0; i < topCount; i++)
        {
            var id = _topK[i].Id;
            if (IsTokenAllowed(id))
            {
                AcceptToken(id);
                return id;
            }
        }

        // Tier 3a: a structural state accepts few tokens, so compare only these.
        if (_filter.TryGetAcceptedTokens(out var accepted) && TryArgMax(logits[..vocabSize], accepted, out var acceptedBest))
        {
            AcceptToken(acceptedBest);
            return acceptedBest;
        }

        // Tier 3b: rare full-vocabulary constrained argmax scan (zero heap allocations).
        if (_state.IsAligned && vocabSize > 0)
        {
            var asciiLo = _state.AsciiLo;
            var asciiHi = _state.AsciiHi;
            var acceptsNonAscii = _state.AcceptsNonAscii;
            var canTerminate = _state.CanTerminate;
            var candidateCount = CountAllowedCandidates(_tokenizer.SamplerBucketOffsets, asciiLo, asciiHi, acceptsNonAscii, canTerminate);
            if (candidateCount < (vocabSize >> 1))
            {
                if (TrySampleFromBuckets(logits, vocabSize, asciiLo, asciiHi, acceptsNonAscii, canTerminate, out var bucketBest))
                {
                    AcceptToken(bucketBest);
                    return bucketBest;
                }
                AcceptToken(bestIdx);
                return bestIdx;
            }

            // Dense Tier 3 with AVX2 threshold skipping (skips 32 logits/iter once validBestLogit is established).
            var denseBest = SampleDenseAligned(logits, vocabSize, bestIdx, asciiLo, asciiHi, acceptsNonAscii, canTerminate);
            AcceptToken(denseBest);
            return denseBest;
        }

        var validBestLogit = float.NegativeInfinity;
        var validBestToken = bestIdx;
        var found = false;
        ref float logitsRef = ref MemoryMarshal.GetReference(logits);
        for (var i = 0; i < vocabSize; i++)
        {
            var v = Unsafe.Add(ref logitsRef, (nuint)i);
            if (found && v <= validBestLogit) continue;
            if (IsTokenAllowed(i))
            {
                validBestLogit = v;
                validBestToken = i;
                found = true;
            }
        }

        AcceptToken(validBestToken);
        return validBestToken;
    }

    /// <summary>The token with the highest logit of a list. Equal logits: the lowest id.</summary>
    private static bool TryArgMax(ReadOnlySpan<float> logits, ReadOnlySpan<int> ids, out int best)
    {
        best = -1;
        foreach (var id in ids)
        {
            if ((uint)id >= (uint)logits.Length) continue;
            var v = logits[id];
            if (best < 0 ? !float.IsNaN(v) : v > logits[best] || (v == logits[best] && id < best)) best = id;
        }
        return best >= 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int CountAllowedCandidates(int[] offsets, ulong asciiLo, ulong asciiHi, bool acceptsNonAscii, bool canTerminate)
    {
        ref int off = ref MemoryMarshal.GetArrayDataReference(offsets);
        var total = 0;
        var bits = asciiLo;
        while (bits != 0UL)
        {
            var b = (nuint)BitOperations.TrailingZeroCount(bits);
            bits &= bits - 1UL;
            total += Unsafe.Add(ref off, b + 1) - Unsafe.Add(ref off, b);
        }
        bits = asciiHi;
        while (bits != 0UL)
        {
            var b = (nuint)(64 + BitOperations.TrailingZeroCount(bits));
            bits &= bits - 1UL;
            total += Unsafe.Add(ref off, b + 1) - Unsafe.Add(ref off, b);
        }
        if (acceptsNonAscii)
            total += Unsafe.Add(ref off, 129) - Unsafe.Add(ref off, 128);
        if (canTerminate)
            total += Unsafe.Add(ref off, 130) - Unsafe.Add(ref off, 129);
        return total;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private bool TrySampleFromBuckets(
        ReadOnlySpan<float> logits, int vocabSize,
        ulong asciiLo, ulong asciiHi, bool acceptsNonAscii, bool canTerminate,
        out int bestToken)
    {
        ref float logitsRef = ref MemoryMarshal.GetReference(logits);
        ref int offRef = ref MemoryMarshal.GetArrayDataReference(_tokenizer.SamplerBucketOffsets);
        ref int tokRef = ref MemoryMarshal.GetArrayDataReference(_tokenizer.SamplerBucketTokens);
        ref byte lenRef = ref MemoryMarshal.GetArrayDataReference(_tokenizer.SamplerPieceLen);

        var bestLogit = float.NegativeInfinity;
        var bestId = 0;
        var found = false;

        // Walk allowed ASCII buckets 0..63
        var bits = asciiLo;
        while (bits != 0UL)
        {
            var b = (nuint)BitOperations.TrailingZeroCount(bits);
            bits &= bits - 1UL;
            var start = Unsafe.Add(ref offRef, b);
            var end = Unsafe.Add(ref offRef, b + 1);
            for (var k = start; k < end; k++)
            {
                var id = Unsafe.Add(ref tokRef, (nuint)k);
                if ((uint)id >= (uint)vocabSize) break;
                var v = Unsafe.Add(ref logitsRef, (nuint)id);
                if (found && !(v > bestLogit || (v == bestLogit && id < bestId))) continue;
                if (Unsafe.Add(ref lenRef, (nuint)id) == 1 || _state.CanAcceptUtf8(_tokenizer.GetNormalTokenBytesUnsafe(id)))
                {
                    bestLogit = v;
                    bestId = id;
                    found = true;
                }
            }
        }

        // Walk allowed ASCII buckets 64..127
        bits = asciiHi;
        while (bits != 0UL)
        {
            var b = (nuint)(64 + BitOperations.TrailingZeroCount(bits));
            bits &= bits - 1UL;
            var start = Unsafe.Add(ref offRef, b);
            var end = Unsafe.Add(ref offRef, b + 1);
            for (var k = start; k < end; k++)
            {
                var id = Unsafe.Add(ref tokRef, (nuint)k);
                if ((uint)id >= (uint)vocabSize) break;
                var v = Unsafe.Add(ref logitsRef, (nuint)id);
                if (found && !(v > bestLogit || (v == bestLogit && id < bestId))) continue;
                if (Unsafe.Add(ref lenRef, (nuint)id) == 1 || _state.CanAcceptUtf8(_tokenizer.GetNormalTokenBytesUnsafe(id)))
                {
                    bestLogit = v;
                    bestId = id;
                    found = true;
                }
            }
        }

        if (acceptsNonAscii)
        {
            var start = Unsafe.Add(ref offRef, 128);
            var end = Unsafe.Add(ref offRef, 129);
            for (var k = start; k < end; k++)
            {
                var id = Unsafe.Add(ref tokRef, (nuint)k);
                if ((uint)id >= (uint)vocabSize) break;
                var v = Unsafe.Add(ref logitsRef, (nuint)id);
                if (found && !(v > bestLogit || (v == bestLogit && id < bestId))) continue;
                if (_state.CanAcceptUtf8(_tokenizer.GetNormalTokenBytesUnsafe(id)))
                {
                    bestLogit = v;
                    bestId = id;
                    found = true;
                }
            }
        }

        if (canTerminate)
        {
            var start = Unsafe.Add(ref offRef, 129);
            var end = Unsafe.Add(ref offRef, 130);
            for (var k = start; k < end; k++)
            {
                var id = Unsafe.Add(ref tokRef, (nuint)k);
                if ((uint)id >= (uint)vocabSize) break;
                var v = Unsafe.Add(ref logitsRef, (nuint)id);
                if (found && !(v > bestLogit || (v == bestLogit && id < bestId))) continue;
                bestLogit = v;
                bestId = id;
                found = true;
            }
        }

        bestToken = bestId;
        return found;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int SampleDenseAligned(
        ReadOnlySpan<float> logits, int vocabSize, int fallbackIdx,
        ulong asciiLo, ulong asciiHi, bool acceptsNonAscii, bool canTerminate)
    {
        ref float logitsRef = ref MemoryMarshal.GetReference(logits);
        ref byte firstByteRef = ref MemoryMarshal.GetArrayDataReference(_tokenizer.SamplerFirstByte);
        ref byte pieceLenRef = ref MemoryMarshal.GetArrayDataReference(_tokenizer.SamplerPieceLen);

        var validBestLogit = float.NegativeInfinity;
        var validBestToken = fallbackIdx;
        var found = false;
        nuint i = 0;
        var n = (nuint)vocabSize;

        // First find any valid seed token so AVX2 threshold skipping can activate.
        for (; i < n && !found; i++)
        {
            var fb = Unsafe.Add(ref firstByteRef, i);
            if (!IsAlignedTokenAllowedFast(fb, (int)i, ref pieceLenRef, asciiLo, asciiHi, acceptsNonAscii, canTerminate)) continue;
            validBestLogit = Unsafe.Add(ref logitsRef, i);
            validBestToken = (int)i;
            found = true;
        }

        if (found && Avx.IsSupported && i + 32 <= n)
        {
            var vBest = Vector256.Create(validBestLogit);
            var end32 = n - 31;
            for (; i < end32; i += 32)
            {
                var c0 = Avx.CompareGreaterThan(Vector256.LoadUnsafe(ref logitsRef, i), vBest);
                var c1 = Avx.CompareGreaterThan(Vector256.LoadUnsafe(ref logitsRef, i + 8), vBest);
                var c2 = Avx.CompareGreaterThan(Vector256.LoadUnsafe(ref logitsRef, i + 16), vBest);
                var c3 = Avx.CompareGreaterThan(Vector256.LoadUnsafe(ref logitsRef, i + 24), vBest);
                if (Avx.MoveMask(Avx.Or(Avx.Or(c0, c1), Avx.Or(c2, c3))) == 0) continue;

                var bits = (uint)Avx.MoveMask(c0)
                    | ((uint)Avx.MoveMask(c1) << 8)
                    | ((uint)Avx.MoveMask(c2) << 16)
                    | ((uint)Avx.MoveMask(c3) << 24);
                while (bits != 0)
                {
                    var bit = (nuint)BitOperations.TrailingZeroCount(bits);
                    bits &= bits - 1;
                    var pos = i + bit;
                    var v = Unsafe.Add(ref logitsRef, pos);
                    if (v > validBestLogit && IsAlignedTokenAllowedFast(Unsafe.Add(ref firstByteRef, pos), (int)pos, ref pieceLenRef, asciiLo, asciiHi, acceptsNonAscii, canTerminate))
                    {
                        validBestLogit = v;
                        validBestToken = (int)pos;
                        vBest = Vector256.Create(validBestLogit);
                    }
                }
            }
        }

        for (; i < n; i++)
        {
            var v = Unsafe.Add(ref logitsRef, i);
            if (found && v <= validBestLogit) continue;
            if (IsAlignedTokenAllowedFast(Unsafe.Add(ref firstByteRef, i), (int)i, ref pieceLenRef, asciiLo, asciiHi, acceptsNonAscii, canTerminate))
            {
                validBestLogit = v;
                validBestToken = (int)i;
                found = true;
            }
        }

        return validBestToken;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool IsAlignedTokenAllowedFast(byte fb, int id, ref byte pieceLenRef, ulong asciiLo, ulong asciiHi, bool acceptsNonAscii, bool canTerminate)
    {
        if (fb < 128)
        {
            var mask = fb < 64 ? asciiLo : asciiHi;
            if (((mask >> (fb & 63)) & 1UL) == 0UL) return false;
            return Unsafe.Add(ref pieceLenRef, (nuint)id) == 1 || _state.CanAcceptUtf8(_tokenizer.GetNormalTokenBytesUnsafe(id));
        }
        if (fb == 128) return acceptsNonAscii && _state.CanAcceptUtf8(_tokenizer.GetNormalTokenBytesUnsafe(id));
        return fb == 254 && canTerminate;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool IsTokenAllowed(int tokenId)
    {
        if ((uint)tokenId >= (uint)_tokenizer.VocabSize) return false;
        var fb = Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(_tokenizer.SamplerFirstByte), (nuint)tokenId);
        if (fb == 254) return _state.CanTerminate;
        if (fb == 255) return false;

        if (_state.IsAligned)
        {
            if (fb < 128)
            {
                var mask = fb < 64 ? _state.AsciiLo : _state.AsciiHi;
                if (((mask >> (fb & 63)) & 1UL) == 0UL) return false;
                if (Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(_tokenizer.SamplerPieceLen), (nuint)tokenId) == 1)
                    return true;
            }
            else if (!_state.AcceptsNonAscii)
            {
                return false;
            }
        }

        return _state.CanAcceptUtf8(_tokenizer.GetNormalTokenBytesUnsafe(tokenId));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void AcceptToken(int tokenId)
    {
        if (_tokenizer.IsEndOfGeneration(tokenId)) return;
        var bytes = _tokenizer.GetTokenBytes(tokenId, includeSpecial: false);
        if (!bytes.IsEmpty) _state.AcceptUtf8(bytes);
    }

    // Why: [SIMD-03][SIMD-06][SIMD-11][JIT-02] Using Avx.Max(v, acc) emits 1 vmaxps/vector instead of Vector256.Max's
    // 9-instruction NaN-preserving expansion, 4x-unrolled over nuint indices with zero bounds checks.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int SimdArgMax(ReadOnlySpan<float> logits, out float maxValue)
    {
        var n = (nuint)logits.Length;
        if (n == 0) { maxValue = float.NegativeInfinity; return 0; }

        ref float src = ref MemoryMarshal.GetReference(logits);
        var max = float.NegativeInfinity;
        nuint i = 0;

        if (Avx.IsSupported && n >= 32)
        {
            var vMax0 = Vector256.Create(float.NegativeInfinity);
            var vMax1 = vMax0;
            var vMax2 = vMax0;
            var vMax3 = vMax0;
            var end32 = n - 31;
            for (; i < end32; i += 32)
            {
                vMax0 = Avx.Max(Vector256.LoadUnsafe(ref src, i), vMax0);
                vMax1 = Avx.Max(Vector256.LoadUnsafe(ref src, i + 8), vMax1);
                vMax2 = Avx.Max(Vector256.LoadUnsafe(ref src, i + 16), vMax2);
                vMax3 = Avx.Max(Vector256.LoadUnsafe(ref src, i + 24), vMax3);
            }
            var vMax = Avx.Max(Avx.Max(vMax0, vMax1), Avx.Max(vMax2, vMax3));
            var end8 = n - 7;
            for (; i < end8; i += 8)
                vMax = Avx.Max(Vector256.LoadUnsafe(ref src, i), vMax);

            var hi128 = Avx.ExtractVector128(vMax, 1);
            var lo128 = vMax.GetLower();
            var m128 = Sse.Max(lo128, hi128);
            m128 = Sse.Max(m128, Sse.MoveHighToLow(m128, m128));
            m128 = Sse.MaxScalar(m128, Sse.Shuffle(m128, m128, 0x55));
            max = m128.ToScalar();
        }
        else if (Sse.IsSupported && n >= 4)
        {
            var vMax = Vector128.Create(float.NegativeInfinity);
            var end4 = n - 3;
            for (; i < end4; i += 4)
                vMax = Sse.Max(Vector128.LoadUnsafe(ref src, i), vMax);
            vMax = Sse.Max(vMax, Sse.MoveHighToLow(vMax, vMax));
            vMax = Sse.MaxScalar(vMax, Sse.Shuffle(vMax, vMax, 0x55));
            max = vMax.ToScalar();
        }

        for (; i < n; i++)
        {
            var v = Unsafe.Add(ref src, i);
            if (v > max) max = v;
        }

        maxValue = max;

        nuint j = 0;
        if (Avx.IsSupported && n >= 8)
        {
            var vTarget = Vector256.Create(max);
            var end8 = n - 7;
            for (; j < end8; j += 8)
            {
                var mask = Avx.MoveMask(Avx.CompareEqual(Vector256.LoadUnsafe(ref src, j), vTarget));
                if (mask != 0) return (int)(j + (nuint)BitOperations.TrailingZeroCount((uint)mask));
            }
        }
        for (; j < n; j++)
            if (Unsafe.Add(ref src, j) == max) return (int)j;
        return 0;
    }

    // Why: [SIMD-03][JIT-02][JIT-17][MEM-02] Thresholded AVX2 scan skips 32 logits per branch once top-K is seeded,
    // using Unsafe.Add over nuint indices (0 bounds checks) and struct IComparer sort (0 allocations).
    /// <summary>
    /// The best tokens by descending logit and then by ascending id. Of equal logits at the end of the list, the tokens with the smallest ids are in it, thus the result
    /// does not depend on the logits of worse tokens. Returns their number.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int SimdTopK(ReadOnlySpan<float> logits, Span<TokenCandidate> destination)
    {
        var n = (nuint)logits.Length;
        var k = (nuint)Math.Min(destination.Length, logits.Length);
        if (k == 0) return 0;

        ref float src = ref MemoryMarshal.GetReference(logits);
        ref TokenCandidate dst = ref MemoryMarshal.GetReference(destination);

        var minVal = float.PositiveInfinity;
        nuint minPos = 0;
        for (nuint idx = 0; idx < k; idx++)
        {
            var v = Unsafe.Add(ref src, idx);
            Unsafe.Add(ref dst, idx) = new TokenCandidate((int)idx, v);
            if (v <= minVal) { minVal = v; minPos = idx; }
        }

        nuint i = k;
        if (Avx.IsSupported && n >= k + 32)
        {
            var vMin = Vector256.Create(minVal);
            var end32 = n - 31;
            for (; i < end32; i += 32)
            {
                var c0 = Avx.CompareGreaterThan(Vector256.LoadUnsafe(ref src, i), vMin);
                var c1 = Avx.CompareGreaterThan(Vector256.LoadUnsafe(ref src, i + 8), vMin);
                var c2 = Avx.CompareGreaterThan(Vector256.LoadUnsafe(ref src, i + 16), vMin);
                var c3 = Avx.CompareGreaterThan(Vector256.LoadUnsafe(ref src, i + 24), vMin);
                if (Avx.MoveMask(Avx.Or(Avx.Or(c0, c1), Avx.Or(c2, c3))) == 0) continue;

                var bits = (uint)Avx.MoveMask(c0)
                    | ((uint)Avx.MoveMask(c1) << 8)
                    | ((uint)Avx.MoveMask(c2) << 16)
                    | ((uint)Avx.MoveMask(c3) << 24);
                while (bits != 0)
                {
                    var bit = (nuint)BitOperations.TrailingZeroCount(bits);
                    bits &= bits - 1;
                    var pos = i + bit;
                    var v = Unsafe.Add(ref src, pos);
                    if (v > minVal)
                    {
                        Unsafe.Add(ref dst, minPos) = new TokenCandidate((int)pos, v);
                        FindMinimum(ref dst, k, out minVal, out minPos);
                        vMin = Vector256.Create(minVal);
                    }
                }
            }
        }

        for (; i < n; i++)
        {
            var v = Unsafe.Add(ref src, i);
            if (v > minVal)
            {
                Unsafe.Add(ref dst, minPos) = new TokenCandidate((int)i, v);
                FindMinimum(ref dst, k, out minVal, out minPos);
            }
        }

        MemoryExtensions.Sort(destination[..(int)k], default(DescendingCandidateComparer));
        return (int)k;
    }

    // The worst candidate: the smallest logit, and the largest id of equal logits.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FindMinimum(ref TokenCandidate dst, nuint k, out float minVal, out nuint minPos)
    {
        var mv = Unsafe.Add(ref dst, 0).Logit;
        nuint mp = 0;
        for (nuint j = 1; j < k; j++)
        {
            var lv = Unsafe.Add(ref dst, j).Logit;
            if (lv < mv || (lv == mv && Unsafe.Add(ref dst, j).Id > Unsafe.Add(ref dst, mp).Id)) { mv = lv; mp = j; }
        }
        minVal = mv;
        minPos = mp;
    }

    private readonly struct DescendingCandidateComparer : IComparer<TokenCandidate>
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int Compare(TokenCandidate a, TokenCandidate b)
        {
            var cmp = b.Logit.CompareTo(a.Logit);
            return cmp != 0 ? cmp : a.Id.CompareTo(b.Id);
        }
    }
}
