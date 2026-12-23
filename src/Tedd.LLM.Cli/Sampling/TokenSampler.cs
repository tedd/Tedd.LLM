// Purpose: full llama.cpp / Ollama token sampling pipeline layered over Tedd.LLM's AVX2 SIMD greedy/GBNF primitives.
// Responsibilities: apply repeat/frequency/presence penalties, GBNF grammar constraints, top-k, typical-p, top-p, min-p, mirostat v1/v2, temperature scaling, and deterministic seeded sampling.
// Design intent: uses the zero-allocation AVX2 GreedyGrammarSampler / SimdArgMax fast path whenever greedy decoding is active, and minimizes allocations on stochastic paths.
using System.Runtime.CompilerServices;
using Tedd.LLM.Grammar;
using Tedd.LLM.Model;
using Tedd.LLM.Tokenizer;

namespace Tedd.LLM.Cli.Sampling;

public sealed class TokenSampler
{
    private readonly LlmTokenizer _tokenizer;
    private readonly SamplingParams _params;
    private readonly GbnfGrammar _grammar;
    private readonly GreedyGrammarSampler _greedyGrammar;
    private readonly GbnfState _grammarState;
    private readonly GrammarTokenFilter _grammarFilter;
    private readonly int[] _recentRing;
    private readonly Dictionary<int, int> _tokenCounts = [];
    private int _recentCount;
    private int _recentWrite;
    private ulong _rngS0, _rngS1, _rngS2, _rngS3;
    private float _mirostatMu;

    // Reusable buffers to avoid per-token heap churn.
    private float[] _workLogits = [];
    private TokenCandidate[] _candidates = [];

    public TokenSampler(LlmTokenizer tokenizer, SamplingParams parameters, GbnfGrammar compiledGrammar = null)
    {
        _tokenizer = tokenizer ?? throw new ArgumentNullException(nameof(tokenizer));
        _params = parameters ?? new SamplingParams();
        _grammar = compiledGrammar ?? _params.CompileGrammar();

        var seed = _params.Seed >= 0
            ? (ulong)_params.Seed
            : (ulong)Random.Shared.NextInt64();
        SeedRng(seed);

        _mirostatMu = 2.0f * _params.MirostatTau;

        var ringCap = _params.RepeatLastN > 0 ? _params.RepeatLastN : 0;
        _recentRing = ringCap > 0 ? new int[ringCap] : [];

        if (_grammar != null)
        {
            _greedyGrammar = new GreedyGrammarSampler(_tokenizer, _grammar);
            _grammarState = _grammar.CreateState();
            _grammarFilter = new GrammarTokenFilter(_tokenizer, _grammarState);
        }
    }

    /// <summary>Record prompt tokens into the repetition penalty window without advancing grammar state.</summary>
    public void SeedHistory(ReadOnlySpan<int> promptTokens)
    {
        if (_recentRing.Length == 0) return;
        var start = Math.Max(0, promptTokens.Length - _recentRing.Length);
        for (var i = start; i < promptTokens.Length; i++)
            PushRecent(promptTokens[i]);
    }

    /// <summary>Reset sampler history, grammar state, and Mirostat state for a fresh turn.</summary>
    public void Reset()
    {
        _recentCount = 0;
        _recentWrite = 0;
        _tokenCounts.Clear();
        _mirostatMu = 2.0f * _params.MirostatTau;
        _greedyGrammar?.Reset();
        _grammarState?.Reset();
    }

    /// <summary>
    /// The only tokens that the next <see cref="Sample"/> call can return, or an empty list when there is no short list: without a grammar, or in open text.
    /// The caller can then compute the logits of these tokens only. The list does not change afterwards.
    /// </summary>
    public ReadOnlySpan<int> AcceptedTokens()
    {
        ReadOnlySpan<int> ids = default;
        if (_grammar != null)
        {
            if (IsGreedy) _greedyGrammar.TryGetAcceptedTokens(out ids);
            else _grammarFilter.TryGetAcceptedTokens(out ids);
        }
        return ids;
    }

    /// <summary>
    /// The logits that the next <see cref="Sample"/> call reads: those of <see cref="AcceptedTokens"/>, those of the best tokens and of the tokens that get a penalty,
    /// or all. The selection does not change afterwards.
    /// </summary>
    public LogitSelection Selection()
    {
        if (_grammar != null) return LogitSelection.Only(AcceptedTokens().ToArray());
        if (IsGreedy) return LogitSelection.Top(1, PenalizedTokens());
        return _params.Mirostat is 1 or 2 || _params.TopK <= 0 ? LogitSelection.All : LogitSelection.Top(_params.TopK, PenalizedTokens());
    }

    private bool IsGreedy => _params.Mirostat == 0 && (_params.Temperature <= 0f || _params.TopK == 1);

    private bool HasPenalties => _recentCount > 0 &&
        (MathF.Abs(_params.RepeatPenalty - 1.0f) > 1e-6f ||
         MathF.Abs(_params.FrequencyPenalty) > 1e-6f ||
         MathF.Abs(_params.PresencePenalty) > 1e-6f);

    private int[] PenalizedTokens() => HasPenalties ? [.. _tokenCounts.Keys] : [];

    public int Sample(ReadOnlySpan<float> logits)
    {
        var vocab = Math.Min(logits.Length, _tokenizer.VocabSize);
        if (vocab <= 0) return _tokenizer.EosTokenId >= 0 ? _tokenizer.EosTokenId : 0;

        var hasPenalties = HasPenalties;
        var isGreedy = IsGreedy;

        // Ultra-fast AVX2 greedy path when no penalties are active.
        if (isGreedy && !hasPenalties)
        {
            int tok;
            if (_greedyGrammar != null)
            {
                tok = _greedyGrammar.Sample(logits[..vocab]);
            }
            else
            {
                tok = GreedyGrammarSampler.SimdArgMax(logits[..vocab], out _);
            }
            PushRecent(tok);
            return tok;
        }

        // Copy logits into scratch buffer so we never mutate caller's buffer.
        if (_workLogits.Length < vocab) _workLogits = new float[vocab];
        logits[..vocab].CopyTo(_workLogits);

        if (hasPenalties)
            ApplyPenalties(_workLogits, vocab);

        if (isGreedy)
        {
            int tok;
            if (_greedyGrammar != null)
            {
                tok = _greedyGrammar.Sample(_workLogits.AsSpan(0, vocab));
            }
            else
            {
                tok = GreedyGrammarSampler.SimdArgMax(_workLogits.AsSpan(0, vocab), out _);
            }
            PushRecent(tok);
            return tok;
        }

        // Stochastic sampling pipeline.
        var sampled = SampleStochastic(_workLogits, vocab);
        if (_grammarState != null)
            AcceptGrammarToken(_grammarState, sampled);
        PushRecent(sampled);
        return sampled;
    }

    private void ApplyPenalties(float[] logits, int vocab)
    {
        var rp = _params.RepeatPenalty;
        var fp = _params.FrequencyPenalty;
        var pp = _params.PresencePenalty;
        var hasRp = MathF.Abs(rp - 1.0f) > 1e-6f;

        foreach (var (tokenId, count) in _tokenCounts)
        {
            if ((uint)tokenId >= (uint)vocab || count <= 0) continue;
            var v = logits[tokenId];
            if (hasRp)
                v = v <= 0f ? v * rp : v / rp;
            v -= count * fp + pp;
            logits[tokenId] = v;
        }
    }

    private int SampleStochastic(float[] logits, int vocab)
    {
        int candCount;
        var useMirostat = _params.Mirostat is 1 or 2;
        var effectiveTopK = !useMirostat && _params.TopK > 0 && _params.TopK < vocab ? _params.TopK : vocab;

        if (_grammarFilter != null)
        {
            var best = _grammarFilter.TopCandidates(logits.AsSpan(0, vocab), effectiveTopK);
            candCount = best.Length;
            if (_candidates.Length < candCount) _candidates = new TokenCandidate[candCount];
            best.CopyTo(_candidates);
        }
        else if (effectiveTopK < vocab && effectiveTopK <= 256)
        {
            if (_candidates.Length < effectiveTopK) _candidates = new TokenCandidate[effectiveTopK];
            candCount = GreedyGrammarSampler.SimdTopK(logits.AsSpan(0, vocab), _candidates.AsSpan(0, effectiveTopK));
        }
        else
        {
            if (_candidates.Length < vocab) _candidates = new TokenCandidate[vocab];
            candCount = Math.Min(effectiveTopK, GrammarTokenFilter.SortDescending(logits.AsSpan(0, vocab), _candidates));
        }

        // Fallback if grammar rejected all tokens (should not occur for valid grammars).
        if (candCount == 0)
            return GreedyGrammarSampler.SimdArgMax(logits.AsSpan(0, vocab), out _);

        if (candCount == 1)
            return _candidates[0].Id;

        var temp = MathF.Max(_params.Temperature, 1e-6f);

        if (_params.Mirostat == 2)
            return SampleMirostatV2(candCount, temp);

        // Compute temperature-scaled softmax probabilities over active candidates.
        var maxLogit = _candidates[0].Logit;
        var probs = new float[candCount];
        double sum = 0;
        for (var i = 0; i < candCount; i++)
        {
            var p = MathF.Exp((_candidates[i].Logit - maxLogit) / temp);
            probs[i] = p;
            sum += p;
        }
        var invSum = (float)(1.0 / Math.Max(sum, 1e-30));
        for (var i = 0; i < candCount; i++)
            probs[i] *= invSum;

        // Min-P filter: discard tokens with prob < min_p * max_prob (keep at least 1).
        if (_params.MinP > 0f && _params.MinP < 1f)
        {
            var threshold = probs[0] * _params.MinP;
            var keep = 1;
            while (keep < candCount && probs[keep] >= threshold) keep++;
            candCount = keep;
        }

        // Typical-P filter (locally typical sampling).
        if (_params.TypicalP > 0f && _params.TypicalP < 1.0f && candCount > 1)
        {
            float entropy = 0f;
            for (var i = 0; i < candCount; i++)
                if (probs[i] > 0f) entropy -= probs[i] * MathF.Log(probs[i]);

            var shifted = new (int Id, float Prob, float Diff)[candCount];
            for (var i = 0; i < candCount; i++)
            {
                var p = probs[i];
                var negLogP = p > 0f ? -MathF.Log(p) : float.PositiveInfinity;
                shifted[i] = (_candidates[i].Id, p, MathF.Abs(negLogP - entropy));
            }
            Array.Sort(shifted, static (a, b) => a.Diff.CompareTo(b.Diff));
            float cum = 0f;
            var keep = 0;
            for (var i = 0; i < candCount; i++)
            {
                _candidates[i] = new TokenCandidate(shifted[i].Id, 0f);
                probs[i] = shifted[i].Prob;
                cum += shifted[i].Prob;
                keep = i + 1;
                if (cum >= _params.TypicalP) break;
            }
            candCount = Math.Max(1, keep);
        }

        // Top-P (nucleus) filter (keep at least 1).
        if (_params.TopP > 0f && _params.TopP < 1.0f && candCount > 1)
        {
            float cum = 0f;
            var keep = 0;
            for (var i = 0; i < candCount; i++)
            {
                cum += probs[i];
                keep = i + 1;
                if (cum >= _params.TopP) break;
            }
            candCount = Math.Max(1, keep);
        }

        // Renormalize & draw from categorical distribution.
        float total = 0f;
        for (var i = 0; i < candCount; i++) total += probs[i];
        var r = NextFloat() * total;
        float acc = 0f;
        for (var i = 0; i < candCount; i++)
        {
            acc += probs[i];
            if (r <= acc) return _candidates[i].Id;
        }
        return _candidates[candCount - 1].Id;
    }

    private int SampleMirostatV2(int candCount, float temp)
    {
        var maxLogit = _candidates[0].Logit;
        var probs = new float[candCount];
        double sum = 0;
        for (var i = 0; i < candCount; i++)
        {
            var p = MathF.Exp((_candidates[i].Logit - maxLogit) / temp);
            probs[i] = p;
            sum += p;
        }
        var invSum = (float)(1.0 / Math.Max(sum, 1e-30));
        var keep = 1;
        for (var i = 0; i < candCount; i++)
        {
            probs[i] *= invSum;
            var surprisal = -MathF.Log2(MathF.Max(probs[i], 1e-12f));
            if (i > 0 && surprisal > _mirostatMu) break;
            keep = i + 1;
        }

        float total = 0f;
        for (var i = 0; i < keep; i++) total += probs[i];
        var r = NextFloat() * total;
        var chosenIdx = keep - 1;
        float acc = 0f;
        for (var i = 0; i < keep; i++)
        {
            acc += probs[i];
            if (r <= acc) { chosenIdx = i; break; }
        }

        var chosenProb = MathF.Max(probs[chosenIdx] / MathF.Max(total, 1e-12f), 1e-12f);
        var observedSurprisal = -MathF.Log2(chosenProb);
        _mirostatMu -= _params.MirostatEta * (observedSurprisal - _params.MirostatTau);
        return _candidates[chosenIdx].Id;
    }

    private void AcceptGrammarToken(GbnfState state, int tokenId)
    {
        if (_tokenizer.IsEndOfGeneration(tokenId)) return;
        var bytes = _tokenizer.GetTokenBytes(tokenId, includeSpecial: false);
        if (!bytes.IsEmpty) state.AcceptUtf8(bytes);
    }

    private void PushRecent(int tokenId)
    {
        if (_recentRing.Length == 0) return;
        if (_recentCount == _recentRing.Length)
        {
            var evicted = _recentRing[_recentWrite];
            if (_tokenCounts.TryGetValue(evicted, out var c))
            {
                if (c <= 1) _tokenCounts.Remove(evicted);
                else _tokenCounts[evicted] = c - 1;
            }
        }
        else
        {
            _recentCount++;
        }

        _recentRing[_recentWrite] = tokenId;
        _recentWrite = (_recentWrite + 1) % _recentRing.Length;
        _tokenCounts[tokenId] = _tokenCounts.TryGetValue(tokenId, out var cur) ? cur + 1 : 1;
    }

    // SplitMix64 seeding + Xoshiro256** PRNG for fast, deterministic cross-platform seeded sampling.
    private void SeedRng(ulong seed)
    {
        static ulong SplitMix64(ref ulong x)
        {
            var z = x += 0x9E3779B97F4A7C15UL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }
        var s = seed;
        _rngS0 = SplitMix64(ref s);
        _rngS1 = SplitMix64(ref s);
        _rngS2 = SplitMix64(ref s);
        _rngS3 = SplitMix64(ref s);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private float NextFloat()
    {
        var result = ulong.RotateLeft(_rngS1 * 5UL, 7) * 9UL;
        var t = _rngS1 << 17;
        _rngS2 ^= _rngS0;
        _rngS3 ^= _rngS1;
        _rngS1 ^= _rngS2;
        _rngS0 ^= _rngS3;
        _rngS2 ^= t;
        _rngS3 = ulong.RotateLeft(_rngS3, 45);
        return (result >> 40) * (1.0f / (1u << 24));
    }
}
