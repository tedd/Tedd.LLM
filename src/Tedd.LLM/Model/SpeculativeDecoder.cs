// Purpose: decode several tokens per pass over the weights when the next tokens are predictable, with exactly the results of token-by-token decoding.
// Responsibilities: append the drafts of NgramDrafter or of a draft model to the next token, hand out the logits position by position, and remove tokens that the caller did
// not choose.
// Design intent: the caller always chooses the token itself from the logits, so every sampler, grammar and penalty works unchanged and a wrong draft costs time only.
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Tedd.LLM.Model;

/// <summary>
/// Speculative decoding for one sequence, by n-gram lookup and with the draft model of the engine, if it has one. Use it like <see cref="LlmEngine.ForwardTokens"/> with one
/// token per call. The logits have the same bits, because <see cref="LlmEngine.ForwardTokensAllLogits(LlmSequenceState, ReadOnlySpan{int}, Span{float})"/> has the bits of
/// single-token decode.
/// </summary>
public sealed class SpeculativeDecoder
{
    private readonly LlmEngine _engine;
    private readonly LlmSequenceState _seq;
    private readonly NgramDrafter _drafter; // Null without lookup
    private readonly List<int> _text;       // All tokens that the caller chose, if the draft model needs them. Else null.
    private readonly int _vocab;
    private readonly int[] _batch = new int[LlmEngine.MaxAllLogitsTokens];
    private readonly float[] _singleLogits;
    private float[] _batchLogits = [];
    private float[] _logits;  // The buffer of the last pass.
    private int _batchLength; // Tokens of the last pass. 0 before the first pass.
    private int _batchTop;    // The number of best tokens whose logits the last pass with drafts has calculated. 0: all logits.
    private int _position;    // The last token of _batch that the caller chose.
    private RecurrentLog _log; // With recurrent layers: from the first pass with drafts until the sequence must have its normal state again.

    // The drafts of the draft model in the last passes: the sum of their estimated probabilities, and the number of them that the caller chose
    private float _expected, _chosen;
    private bool _usesModel; // The drafts of the last pass are from the draft model.

    /// <summary>
    /// Continue <paramref name="seq"/>, which contains <paramref name="context"/>. <paramref name="logits"/> has the logits after the last context token; the decoder
    /// overwrites it. Without <paramref name="lookup"/>, only a draft model gives drafts.
    /// </summary>
    public SpeculativeDecoder(LlmEngine engine, LlmSequenceState seq, ReadOnlySpan<int> context, float[] logits, bool lookup = true)
    {
        if (!IsSupported(engine))
            throw new NotSupportedException("Speculative decoding needs a CPU model.");
        _engine = engine;
        _seq = seq;
        _vocab = engine.Weights.Params.VocabSize;
        _singleLogits = _logits = logits;
        if (lookup) _drafter = new NgramDrafter(context, engine.SharedNgrams);
        if (engine.DraftModel is { NeedsText: true }) _text = [.. context];
    }

    /// <summary>False with GPU layers, where one more token is not cheap.</summary>
    public static bool IsSupported(LlmEngine engine) => !engine.IsGpuActive;

    /// <summary>Logits after the last token of <see cref="Advance(int, int, LogitSelection)"/>.</summary>
    public ReadOnlySpan<float> Logits => _logits.AsSpan(_position * _vocab, _vocab);

    /// <summary>Drafts of the last pass that the caller has not chosen yet, for tests.</summary>
    internal ReadOnlySpan<int> Pending => _batch.AsSpan(_position, _batchLength - _position)[(_batchLength > 0 ? 1 : 0)..];

    /// <summary>True if the last pass got its drafts from the draft model, for tests.</summary>
    internal bool UsesModel => _usesModel && _batchLength > 1;

    /// <summary>Tokens that the recurrent state of the sequence does not contain yet, for tests.</summary>
    internal int TokensInLog => _log?.Count ?? 0;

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
        if (UseDraft(token, selection)) return;
        var accepted = selection.TopCount == 0 ? selection.Tokens.Span : default;
        var space = Math.Min(_engine.MaxContextTokens - _seq.TokenCount, RecurrentLog.Capacity - (_log?.Count ?? 0));
        var drafts = _batch.AsSpan(1, Math.Clamp(Math.Min(remaining, space) - 1, 0, _batch.Length - 1));
        // The lookup needs no time. But if there is a draft model, it is better for text that does not certainly repeat.
        var drafted = _drafter?.Draft(drafts, _engine.DraftCost.LookupTime, onlySure: _engine.HasDraftModel) ?? 0;
        // The caller cannot choose a draft that the grammar rejects.
        if (drafted > 0 && !accepted.IsEmpty && !accepted.Contains(_batch[1])) drafted = 0;
        _usesModel = drafted == 0 && _engine.HasDraftModel;
        if (_usesModel) drafted = DraftWithModel(token, accepted, drafts);
        // The logits after an end-of-generation token are never used.
        for (var i = 1; i <= drafted; i++)
            if (_engine.Weights.Tokenizer.IsEndOfGeneration(_batch[i])) drafted = i - 1;

        var start = Stopwatch.GetTimestamp();
        if (drafted == 0)
        {
            _engine.ForwardDrafts(_seq, _batch.AsSpan(0, 1), _logits, selection, _log);
            if (!accepted.IsEmpty)
            {
                _engine.DraftCost.AddPassWithoutTime(); // It is shorter than a pass with all logits.
                return;
            }
        }
        else
        {
            if (_batchLogits.Length == 0) _batchLogits = GC.AllocateUninitializedArray<float>(_batch.Length * _vocab);
            var batch = _batch.AsSpan(0, 1 + drafted);
            _log ??= _engine.RentLog();
            // The list of a grammar is valid for the first position only.
            _engine.ForwardDrafts(_seq, batch, _batchLogits, selection.TopCount == 0 ? default : LogitSelection.Top(selection.TopCount, (int[])[.. selection.Tokens.Span, .. batch]), _log);
            // Not before the end of the pass: if it fails, the sequence has none of these tokens.
            _logits = _batchLogits;
            _batchLength = batch.Length;
            _batchTop = selection.TopCount;
            DraftedTokens += drafted;
        }
        _engine.DraftCost.AddPass(_batchLength, Stopwatch.GetTimestamp() - start);
    }

    /// <summary>
    /// As <see cref="Advance(int, int, LogitSelection)"/>, but never run a pass. Returns true if <see cref="Logits"/> are known already from an accepted draft. Otherwise the
    /// caller must append the token to the sequence itself and write the logits into the buffer that it gave to the constructor. This lets a caller decode several
    /// sequences in one batch. Without a <paramref name="selection"/>, the caller needs all logits.
    /// </summary>
    public bool AdvanceWithoutPass(int token, LogitSelection selection = default)
    {
        if (UseDraft(token, selection)) return true;
        ReturnLog();
        return false;
    }

    // True if the token is the next draft of the last pass. Otherwise it is the first token of a new batch.
    private bool UseDraft(int token, LogitSelection selection)
    {
        _drafter?.Append(token);
        _text?.Add(token);
        var hasLogits = _batchTop == 0 || selection.TopCount > 0 && selection.TopCount <= _batchTop;
        if (_position + 1 < _batchLength && _batch[_position + 1] == token && hasLogits)
        {
            _position++;
            AcceptedTokens++;
            if (_usesModel) _chosen++;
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
        ReturnLog();
        _batchLength = Math.Min(_batchLength, _position + 1);
    }

    private void ReturnLog()
    {
        if (_log != null) _engine.ReturnLog(_seq, _log);
        _log = null;
    }

    private void RemoveUnusedTokens()
    {
        var unused = _batchLength - 1 - _position;
        if (_log != null) _log.Keep(_seq, _position + 1);
        else if (unused > 0) _engine.RewindSequence(_seq, _seq.TokenCount - unused);
    }

    // A caller that often chooses other tokens than expected, for example because of a grammar, gets fewer drafts.
    private int DraftWithModel(int token, ReadOnlySpan<int> accepted, Span<int> drafts)
    {
        const float firstDrafts = 4; // So many good drafts are assumed at the start, so that a few wrong ones do not end the drafts.
        var cost = _engine.DraftCost;
        var correction = Math.Max(1, (_expected + firstDrafts) / (_chosen + firstDrafts));
        var stepLimit = cost.StepLimit * correction;
        var (count, expected) = (0, 0f);
        if (stepLimit < 1) count = _engine.Draft(_seq, token, accepted, drafts, cost.UseLimit * correction, stepLimit, out _, out expected, CollectionsMarshal.AsSpan(_text)[..^(_text != null ? 1 : 0)]);
        else cost.AddSteps(0, 0);
        // Old passes lose their weight. Thus the drafts also come back after some passes without them.
        var weight = count > 0 ? 1 - 1 / 32f : 1 - 1 / 64f;
        _expected = weight * _expected + expected;
        _chosen *= weight;
        return count;
    }
}
