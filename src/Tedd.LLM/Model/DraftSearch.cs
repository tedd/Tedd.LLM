// Purpose: find the most probable next token for a draft without the logits of all tokens.
// Responsibilities: choose the part of the output matrix that is worth the time of its search, and estimate the probability of the best token.
// Design intent: a candidate that is missing or not exact costs drafts only, because the large model checks each of them.
using Tedd.LLM.Gguf;
using Tedd.LLM.Grammar;
using Tedd.LLM.Kernels;

namespace Tedd.LLM.Model;

/// <param name="weights">The model with the output matrix.</param>
/// <param name="passBytes">About the weights that a pass of the large model reads, see <see cref="GetPassBytes"/>.</param>
internal sealed unsafe class DraftSearch(LlmWeights weights, double passBytes)
{
    private const int BestTokens = 10; // The probability of a draft is its softmax value among this number of best tokens.

    private readonly GgufTensorInfo _weight = weights.OutputWeight;
    private readonly GgufTensorInfo _smallPart = FirstRows(weights.OutputWeight, VocabularyUse.SmallPart), _largePart = FirstRows(weights.OutputWeight, VocabularyUse.LargePart);
    private readonly int _vocab = weights.Params.VocabSize;
    private readonly TokenCandidate[] _best = new TokenCandidate[BestTokens];
    private WorkBuffer _logits;

    /// <summary>For tests: search in so many rows of the matrix.</summary>
    internal int? Rows { get; set; }

    /// <summary>For tests: the number of rows of the last search, without the kept tokens.</summary>
    internal int LastRows { get; private set; }

    /// <summary>About the number of bytes that one pass with one token reads.</summary>
    public static double GetPassBytes(LlmWeights weights)
    {
        var bytes = weights.File.Tensors.Values.Sum(t => (double)t.ByteLength);
        return weights.OutputWeight == weights.TokenEmbd ? bytes : bytes - weights.TokenEmbd.ByteLength; // A pass reads only one row of it for each token.
    }

    // Null if the matrix does not have more rows
    private static GgufTensorInfo FirstRows(GgufTensorInfo weight, int count)
    {
        if (weight.Ne1 <= count) return null;
        var part = weight.Rows(0, count);
        part.Interleaved = weight.Interleaved;
        part.InterleavedRowBytes = weight.InterleavedRowBytes;
        return part;
    }

    /// <summary>
    /// The most probable token after the normalized hidden state <paramref name="state"/>, and its estimated probability. An empty list <paramref name="accepted"/> permits all
    /// tokens. <paramref name="vocabulary"/>: the statistics of the text, or null.
    /// </summary>
    public int Next(float* state, VocabularyUse vocabulary, ReadOnlySpan<int> accepted, int threads, out float probability)
    {
        probability = 1f;
        if (accepted.Length == 1 && (uint)accepted[0] < (uint)_vocab) return accepted[0];
        var best = _best.AsSpan(0, Find(state, vocabulary, accepted, threads));
        var softcap = weights.Params.FinalLogitSoftcapping;
        if (softcap > 0f)
            foreach (ref var candidate in best)
                if (float.IsFinite(candidate.Logit)) candidate = new TokenCandidate(candidate.Id, softcap * MathF.Tanh(candidate.Logit / softcap));
        var sum = 0f;
        foreach (var candidate in best) sum += MathF.Exp(candidate.Logit - best[0].Logit); // 0 for a token that is not in the list
        probability = 1f / sum;
        return best[0].Id;
    }

    /// <summary>Write probable best tokens to <see cref="_best"/> in descending order, and return their number.</summary>
    private int Find(float* state, VocabularyUse vocabulary, ReadOnlySpan<int> accepted, int threads)
    {
        WorkBuffer.Ensure(ref _logits, _vocab + VocabularyUse.MaxTokens);
        var logits = _logits.Pointer;
        if (!accepted.IsEmpty)
        {
            CpuTensorOps.MatVecSelected(_weight, state, logits, accepted, threads);
            return GreedyGrammarSampler.SimdTopK(new ReadOnlySpan<float>(logits, _vocab), _best);
        }

        var hasCopy = CpuTensorOps.HasInterleaved(_weight);
        var sketch = hasCopy ? weights.OutputSketches?.Sketch : null;
        var rowBytes = sketch?.RowBytes ?? (hasCopy ? _weight.InterleavedRowBytes : _weight.RowBytes);
        var rows = Rows ?? vocabulary?.GetRows(_vocab, rowBytes / passBytes) ?? _vocab;
        LastRows = rows;
        Span<int> more = stackalloc int[VocabularyUse.MaxTokens];
        more = more[..(hasCopy && vocabulary != null ? vocabulary.CopyTokens(rows, more) : 0)];
        if (sketch != null) return sketch.FindDraft(state, rows, more, _best, threads);

        CpuTensorOps.MatMul(rows <= _smallPart?.Ne1 ? _smallPart : rows <= _largePart?.Ne1 ? _largePart : _weight, state, logits, 1, threads);
        if (more.Length > 0) OutputSketch.ComputeRows(_weight, state, more, new Span<float>(logits + rows, more.Length), threads);
        var count = GreedyGrammarSampler.SimdTopK(new ReadOnlySpan<float>(logits, rows + more.Length), _best);
        for (var i = 0; i < count; i++)
            if (_best[i].Id >= rows) _best[i] = new TokenCandidate(more[_best[i].Id - rows], _best[i].Logit);
        return count;
    }
}
