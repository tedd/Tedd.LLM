// Purpose: decode several tokens per pass over the weights when the next tokens are predictable, with exactly the results of token-by-token decoding.
// Responsibilities: append the drafts of a draft model or of NgramDrafter to the next token, hand out the logits position by position, and remove tokens that the caller did
// not choose.
// Design intent: the caller always chooses the token itself from the logits, so every sampler, grammar and penalty works unchanged and a wrong draft costs time only.
using System.Diagnostics;

namespace Tedd.LLM.Model;

/// <summary>
/// Speculative decoding for one sequence, with the draft model of the engine or, without one, by n-gram lookup. Use it like <see cref="LlmEngine.ForwardTokens"/> with one
/// token per call. The logits have the same bits, because <see cref="LlmEngine.ForwardTokensAllLogits(LlmSequenceState, ReadOnlySpan{int}, Span{float})"/> has the bits of
/// single-token decode.
/// </summary>
public sealed class SpeculativeDecoder
{
    // Measured cost of a drafted token: 0.75 passes with 1 thread, 0.4-0.5 with 4 and 0.15 with 16, because more threads wait longer for the weights.
    private const float InitialCost = 0.5f, MinCost = 0.1f;

    private readonly LlmEngine _engine;
    private readonly LlmSequenceState _seq;
    private readonly NgramDrafter _drafter; // Null with a draft model
    private readonly DraftCost _draftCost;  // Null without a draft model
    private readonly int _vocab;
    private readonly int[] _batch = new int[LlmEngine.MaxAllLogitsTokens];
    private readonly float[] _singleLogits;
    private float[] _batchLogits = [];
    private float[] _logits;  // The buffer of the last pass.
    private int _batchLength; // Tokens of the last pass. 0 before the first pass.
    private int _batchTop;    // The number of best tokens whose logits the last pass with drafts has calculated. 0: all logits.
    private int _position;    // The last token of _batch that the caller chose.
    private double _singleTime;
    private float _cost = InitialCost;

    // The drafts of the last passes, for a draft model: the sum of their estimated probabilities, and the number of them that the caller chose
    private float _expected, _chosen;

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
        _draftCost = engine.DraftModel?.Cost;
        if (_draftCost == null) _drafter = new NgramDrafter(context);
    }

    /// <summary>False with GPU layers, where one more token is not cheap, and for recurrent layers, which cannot go back to an earlier position.</summary>
    public static bool IsSupported(LlmEngine engine) => !engine.IsGpuActive && !engine.Weights.Params.HasAnyRecurrentLayer;

    /// <summary>Logits after the last token of <see cref="Advance(int, int, LogitSelection)"/>.</summary>
    public ReadOnlySpan<float> Logits => _logits.AsSpan(_position * _vocab, _vocab);

    /// <summary>Use this cost of a token from the n-gram lookup instead of the measured one, so that the drafts of a test do not depend on time.</summary>
    internal float? FixedCost { get; init; }

    /// <summary>Drafts of the last pass that the caller has not chosen yet, for tests.</summary>
    internal ReadOnlySpan<int> Pending => _batch.AsSpan(_position, _batchLength - _position)[(_batchLength > 0 ? 1 : 0)..];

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
    /// the tokens of the text whose logits the caller changes. Tokens that a draft adds to the text are added to it. Other tokens must be in the list of each call.
    /// </summary>
    public void Advance(int token, int remaining, LogitSelection selection)
    {
        if (AdvanceWithoutPass(token, selection)) return;
        var accepted = selection.TopCount == 0 ? selection.Tokens.Span : default;
        var drafts = _batch.AsSpan(1, Math.Clamp(Math.Min(remaining, _engine.MaxContextTokens - _seq.TokenCount) - 1, 0, _batch.Length - 1));
        var drafted = _drafter == null ? DraftWithModel(token, accepted, drafts) : _drafter.Draft(drafts, FixedCost ?? Math.Max(_cost, MinCost));
        // The caller cannot choose a draft that the grammar rejects.
        if (drafted > 0 && !accepted.IsEmpty && !accepted.Contains(_batch[1])) drafted = 0;
        // The logits after an end-of-generation token are never used.
        for (var i = 1; i <= drafted; i++)
            if (_engine.Weights.Tokenizer.IsEndOfGeneration(_batch[i])) drafted = i - 1;

        var start = Stopwatch.GetTimestamp();
        if (drafted == 0)
        {
            _engine.ForwardTokensSelectedLogits(_seq, _batch.AsSpan(0, 1), _logits, selection);
            if (!accepted.IsEmpty)
            {
                _draftCost?.AddPassWithoutTime(); // It is shorter than a pass with all logits.
                return;
            }
        }
        else
        {
            if (_batchLogits.Length == 0) _batchLogits = GC.AllocateUninitializedArray<float>(_batch.Length * _vocab);
            var batch = _batch.AsSpan(0, 1 + drafted);
            // The list of a grammar is valid for the first position only.
            _engine.ForwardTokensAllLogits(_seq, batch, _batchLogits, selection.TopCount == 0 ? default : LogitSelection.Top(selection.TopCount, (int[])[.. selection.Tokens.Span, .. batch]));
            // Not before the end of the pass: if it fails, the sequence has none of these tokens.
            _logits = _batchLogits;
            _batchLength = batch.Length;
            _batchTop = selection.TopCount;
            DraftedTokens += drafted;
        }
        UpdateCost(Stopwatch.GetTimestamp() - start);
    }

    /// <summary>
    /// As <see cref="Advance(int, int, LogitSelection)"/>, but never run a pass. Returns true if <see cref="Logits"/> are known already from an accepted draft. Otherwise the
    /// caller must append the token to the sequence itself and write the logits into the buffer that it gave to the constructor. This lets a caller decode several
    /// sequences in one batch. Without a <paramref name="selection"/>, the caller needs all logits.
    /// </summary>
    public bool AdvanceWithoutPass(int token, LogitSelection selection = default)
    {
        _drafter?.Append(token);
        var hasLogits = _batchTop == 0 || selection.TopCount > 0 && selection.TopCount <= _batchTop;
        if (_position + 1 < _batchLength && _batch[_position + 1] == token && hasLogits)
        {
            _position++;
            AcceptedTokens++;
            _chosen++;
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

    // A draft is useful while its probability is greater than its cost multiplied by the number of tokens per time, which is 1 to 2 with a draft model. The result changes
    // little if this number or the cost is wrong by a factor of 2. A caller that often chooses other tokens than expected, for example because of a grammar, gets fewer drafts.
    private int DraftWithModel(int token, ReadOnlySpan<int> accepted, Span<int> drafts)
    {
        const float firstDrafts = 4; // So many good drafts are assumed at the start, so that a few wrong ones do not end the drafts.
        var limit = 1.6f * _draftCost.DraftTime * Math.Max(1, (_expected + firstDrafts) / (_chosen + firstDrafts));
        var (count, steps, expected) = (0, 0, 0f);
        var start = Stopwatch.GetTimestamp();
        if (limit < 1) count = _engine.Draft(_seq, token, accepted, drafts, limit, out steps, out expected);
        _draftCost.AddSteps(steps, Stopwatch.GetTimestamp() - start);
        // Old passes lose their weight. Thus the drafts also come back after some passes without them.
        var weight = count > 0 ? 1 - 1 / 32f : 1 - 1 / 64f;
        _expected = weight * _expected + expected;
        _chosen *= weight;
        return count;
    }

    // Moving averages, with limits against interruptions by other processes. Single-token passes pull the cost back to its initial value, so that an estimate that is
    // too high for any draft does not stay forever.
    private void UpdateCost(double time)
    {
        if (_draftCost != null)
        {
            _draftCost.AddPass(_batchLength, time);
            return;
        }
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
