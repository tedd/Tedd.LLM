// Purpose: tell which part of the vocabulary the drafts of a text need.
// Responsibilities: measure how often a text uses tokens with high numbers for the first time, keep these tokens, and compare the loss of drafts with the time of the search.
// Design intent: a tokenizer gives low numbers to tokens that are frequent in many texts. A search in the first 65,536 of 248,320 rows of the output matrix needs a quarter
// of the time and finds nearly all tokens of an English text or of code. Texts in other languages use more tokens with high numbers, but often the same ones again.
namespace Tedd.LLM.Model;

internal sealed class VocabularyUse
{
    /// <summary>The numbers of rows that a search can read, if it does not read all.</summary>
    public const int SmallPart = 1 << 16, LargePart = 1 << 17;

    /// <summary>Largest number of the kept tokens.</summary>
    public const int MaxTokens = 256;

    private const int Window = 64; // The newest token has the weight 1/64, and more at the start of a text.

    // The time that a token which the search cannot find costs, in units of the time of a pass. It is much less than the time that a correct draft saves, because the drafts of
    // rare tokens are often wrong. Measured with a model of 0.8B parameters: 0.2 to 0.25. The drafts of larger models are better.
    private const double Loss = 0.3;

    private readonly int[] _tokens = new int[MaxTokens]; // The last different tokens after the small part, in a ring
    private readonly HashSet<int> _present = [];
    private int _next, _count;
    private float _missesSmall, _missesLarge; // The share of the tokens that a search in a part, and in the kept tokens, would not find

    public void Add(int token)
    {
        var isMiss = token >= SmallPart && _present.Add(token);
        _count = Math.Min(_count + 1, Window);
        _missesSmall += ((isMiss ? 1f : 0f) - _missesSmall) / _count;
        _missesLarge += ((isMiss && token >= LargePart ? 1f : 0f) - _missesLarge) / _count;
        if (!isMiss) return;
        if (_present.Count > MaxTokens) _present.Remove(_tokens[_next]);
        _tokens[_next] = token;
        _next = (_next + 1) % MaxTokens;
    }

    /// <summary>The best number of rows for a search in a matrix with <paramref name="count"/> rows. The unit of <paramref name="rowTime"/> is the time of a pass.</summary>
    public int GetRows(int count, double rowTime)
    {
        var (rows, cost) = (count, count * rowTime);
        foreach (var (part, misses) in (ReadOnlySpan<(int, float)>)[(LargePart, _missesLarge), (SmallPart, _missesSmall)])
            if (part < count && part * rowTime + Loss * misses < cost) (rows, cost) = (part, part * rowTime + Loss * misses);
        return rows;
    }

    /// <summary>Write the kept tokens that are not in the first <paramref name="rows"/>, and return their number.</summary>
    public int CopyTokens(int rows, Span<int> destination)
    {
        var count = 0;
        foreach (var token in _tokens.AsSpan(0, _present.Count))
            if (token >= rows) destination[count++] = token;
        return count;
    }

    public VocabularyUse Clone()
    {
        var copy = new VocabularyUse { _next = _next, _count = _count, _missesSmall = _missesSmall, _missesLarge = _missesLarge };
        _tokens.CopyTo(copy._tokens, 0);
        copy._present.UnionWith(_present);
        return copy;
    }
}
