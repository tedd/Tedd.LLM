// Purpose: decode several tokens per pass over the weights when the text repeats itself, with exactly the results of token-by-token decoding.
// Responsibilities: append the drafts of NgramDrafter to the next token, hand out the logits position by position, and remove tokens that the caller did not choose.
// Design intent: the caller always chooses the token itself from the logits, so every sampler, grammar and penalty works unchanged and a wrong draft costs time only.
using System.Diagnostics;

namespace Tedd.LLM.Model;

/// <summary>
/// Speculative decoding by n-gram lookup for one sequence. Use it like <see cref="LlmEngine.ForwardTokens"/> with one token per call. The logits have the same bits,
/// because <see cref="LlmEngine.ForwardTokensAllLogits(LlmSequenceState, ReadOnlySpan{int}, Span{float})"/> has the bits of single-token decode.
/// </summary>
public sealed class SpeculativeDecoder
{
    // Measured cost of a drafted token: 0.75 passes with 1 thread, 0.4-0.5 with 4 and 0.15 with 16, because more threads wait longer for the weights.
    private const float InitialCost = 0.5f, MinCost = 0.1f;

    private readonly LlmEngine _engine;
    private readonly LlmSequenceState _seq;
    private readonly NgramDrafter _drafter;
    private readonly int _vocab;
    private readonly int[] _batch = new int[LlmEngine.MaxAllLogitsTokens];
    private readonly float[] _singleLogits;
    private float[] _batchLogits = [];
    private float[] _logits;  // The buffer of the last pass.
    private int _batchLength; // Tokens of the last pass. 0 before the first pass.
    private int _position;    // The last token of _batch that the caller chose.
    private double _singleTime;
    private float _cost = InitialCost;

    /// <summary>
    /// Continue <paramref name="seq"/>, which contains <paramref name="context"/>. <paramref name="logits"/> has the logits after the last context token; the decoder
    /// overwrites it.
    /// </summary>
    public SpeculativeDecoder(LlmEngine engine, LlmSequenceState seq, ReadOnlySpan<int> context, float[] logits)
    {
        if (!IsSupported(engine))
            throw new NotSupportedException("Speculative decoding needs a CPU model without recurrent layers.");
        _engine = engine;
        _seq = seq;
        _vocab = engine.Weights.Params.VocabSize;
        _singleLogits = _logits = logits;
        _drafter = new NgramDrafter(context);
    }

    /// <summary>False with GPU layers, where one more token is not cheap, and for recurrent layers, which cannot go back to an earlier position.</summary>
    public static bool IsSupported(LlmEngine engine) => !engine.IsGpuActive && !engine.Weights.Params.HasAnyRecurrentLayer;

    /// <summary>Logits after the last token of <see cref="Advance(int, int, LogitSelection)"/>.</summary>
    public ReadOnlySpan<float> Logits => _logits.AsSpan(_position * _vocab, _vocab);

    /// <summary>Use this cost of a drafted token instead of the measured one, so that the drafts of a test do not depend on time.</summary>
    internal float? FixedCost { get; init; }

    /// <summary>Tokens that were added to a pass as drafts.</summary>
    public int DraftedTokens { get; private set; }

    /// <summary>Drafted tokens that the caller chose, each of which saved one pass.</summary>
    public int AcceptedTokens { get; private set; }

    /// <summary>
    /// Append the token that the caller chose and update <see cref="Logits"/>. The caller will use the logits of at most <paramref name="remaining"/> positions,
    /// including this one, thus the sequence never becomes longer than without speculation. If a grammar permits only a few tokens after this one, give them in
    /// <paramref name="accepted"/>: the other logits are then not computed, or not useful. An empty list permits all tokens.
    /// </summary>
    public void Advance(int token, int remaining, ReadOnlySpan<int> accepted = default) => Advance(token, remaining, LogitSelection.Only(accepted.ToArray()));

    /// <summary>
    /// The same with the logits that the caller will read at the position after <paramref name="token"/>. For best tokens, the list in <paramref name="selection"/> has
    /// the tokens of the text whose logits the caller changes. Tokens that a draft adds to the text are added to it.
    /// </summary>
    public void Advance(int token, int remaining, LogitSelection selection)
    {
        if (AdvanceWithoutPass(token)) return;
        var accepted = selection.TopCount == 0 ? selection.Tokens.Span : default;
        var drafted = _drafter.Draft(_batch.AsSpan(1, Math.Clamp(remaining - 1, 0, _batch.Length - 1)), FixedCost ?? Math.Max(_cost, MinCost));
        // The caller cannot choose a draft that the grammar rejects.
        if (drafted > 0 && !accepted.IsEmpty && !accepted.Contains(_batch[1])) drafted = 0;
        // The logits after an end-of-generation token are never used.
        for (var i = 1; i <= drafted; i++)
            if (_engine.Weights.Tokenizer.IsEndOfGeneration(_batch[i])) drafted = i - 1;

        _batchLength = 1 + drafted;
        DraftedTokens += drafted;
        var start = Stopwatch.GetTimestamp();
        if (drafted == 0)
        {
            _engine.ForwardTokensSelectedLogits(_seq, _batch.AsSpan(0, 1), _logits, selection);
            if (!accepted.IsEmpty) return; // Shorter than a complete pass, thus not a measure for the cost of a draft.
        }
        else
        {
            if (_batchLogits.Length == 0) _batchLogits = GC.AllocateUninitializedArray<float>(_batch.Length * _vocab);
            _logits = _batchLogits;
            var batch = _batch.AsSpan(0, _batchLength);
            // The list of a grammar is valid for the first position only.
            _engine.ForwardTokensAllLogits(_seq, batch, _logits, selection.TopCount == 0 ? default : LogitSelection.Top(selection.TopCount, (int[])[.. selection.Tokens.Span, .. batch]));
        }
        UpdateCost(Stopwatch.GetTimestamp() - start);
    }

    /// <summary>
    /// As <see cref="Advance(int, int, LogitSelection)"/>, but never run a pass. Returns true if <see cref="Logits"/> are known already from an accepted draft. Otherwise the caller must append the
    /// token to the sequence itself and write the logits into the buffer that it gave to the constructor. This lets a caller decode several sequences in one batch.
    /// </summary>
    public bool AdvanceWithoutPass(int token)
    {
        _drafter.Append(token);
        if (_position + 1 < _batchLength && _batch[_position + 1] == token)
        {
            _position++;
            AcceptedTokens++;
            return true;
        }

        RemoveUnusedTokens();
        _batch[0] = token;
        _batchLength = 1;
        _position = 0;
        _logits = _singleLogits;
        return false;
    }

    /// <summary>Remove the drafted tokens that the caller did not choose. The sequence is then the same as after token-by-token decoding.</summary>
    public void Finish()
    {
        RemoveUnusedTokens();
        _batchLength = Math.Min(_batchLength, _position + 1);
    }

    private void RemoveUnusedTokens()
    {
        var unused = _batchLength - 1 - _position;
        if (unused > 0) _engine.RewindSequence(_seq, _seq.TokenCount - unused);
    }

    // Moving averages, with limits against interruptions by other processes. Single-token passes pull the cost back to its initial value, so that an estimate that is
    // too high for any draft does not stay forever.
    private void UpdateCost(double time)
    {
        if (_batchLength == 1)
        {
            _singleTime = _singleTime == 0 ? time : _singleTime + (Math.Min(time, 2 * _singleTime) - _singleTime) / 8;
            _cost += (InitialCost - _cost) / 64;
        }
        else if (_singleTime > 0)
        {
            var cost = (time / _singleTime - 1) / (_batchLength - 1);
            _cost += ((float)Math.Clamp(cost, 0, 1) - _cost) / 4;
        }
    }
}
