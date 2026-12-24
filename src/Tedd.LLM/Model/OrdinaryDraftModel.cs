// Purpose: use an ordinary small model with the same tokenizer as the draft model of a large one.
// Responsibilities: check that both models have the same tokens, let the small model read the text of each sequence, and calculate one draft token at a time.
// Design intent: the drafts of a text can be useless, or the text can end soon. Thus the small model reads a long text only after the large model has worked on it for the same
// time: the loss is then not more than the time without drafts.
using System.Diagnostics;

namespace Tedd.LLM.Model;

internal sealed unsafe class OrdinaryDraftModel : DraftModel
{
    // So many missing tokens are a part of the next step. A step has 1 to 8 of them, because the last pass of the large model gives not more.
    private const int MaxStepTokens = 16;
    private const int MaxReadTokens = 512; // The large model runs a pass between two parts of a long text.

    // The time of one token of a long text, relative to the time of a step, before it is measured. Measured with 16 threads: 0.06, with 2 threads: 0.17.
    private const float InitialReadCost = 0.1f;

    private readonly LlmWeights _weights;
    private readonly LlmEngine _engine;
    private readonly DraftSearch _search;
    private readonly float _size; // The bytes that a step reads, relative to a pass of the large model
    private double _readTime;     // The time of one token of a long text. 0 before the first one.

    // For the running calls of Next
    private DraftSequence _sequence;
    private readonly int[] _tokens = new int[MaxStepTokens + 1]; // The tokens of the next step
    private int _count;
    private bool _isDraft; // The last draft is the token of the next step.
    private bool _disposed;

    public override LlmHyperParams Params => _weights.Params;

    internal LlmWeights Weights => _weights;

    internal DraftSearch Search => _search;

    internal override bool NeedsText => true;

    internal override float InitialStepCost => Math.Clamp(_size, DraftCost.SmallStepCost, 1f);

    /// <inheritdoc cref="DraftModel.Load"/>
    public static new OrdinaryDraftModel Load(string path, LlmWeights target, int threads = 1, bool repackWeights = true)
    {
        var weights = LlmWeights.Load(path);
        try { return new OrdinaryDraftModel(weights, target, threads, repackWeights); }
        catch
        {
            weights.Dispose();
            throw;
        }
    }

    private OrdinaryDraftModel(LlmWeights weights, LlmWeights target, int threads, bool repackWeights) : base(target)
    {
        _weights = weights;
        var different = weights.Tokenizer.FindDifferentToken(target.Tokenizer);
        if (different >= 0)
            throw new InvalidDataException($"The draft model needs the tokenizer of the large model, but token {different} is '{weights.Tokenizer.GetTokenText(different)}' and not '{target.Tokenizer.GetTokenText(different)}'.");
        var passBytes = DraftSearch.GetPassBytes(target);
        _size = (float)(DraftSearch.GetPassBytes(weights) / passBytes);
        // The sequence of the large model has a limit, and the caches grow only with the text.
        _engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 1 << 24, DecodeThreads = threads, BatchThreads = threads, RepackWeights = repackWeights, ShareLookup = false });
        _search = new DraftSearch(weights, passBytes);
    }

    internal override bool Begin(LlmSequenceState seq, int token, ReadOnlySpan<int> text = default, DraftCost cost = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (text.Length != seq.TokenCount) return false; // The caller does not know all tokens.
        if (seq.DraftSequence?.State.Params != _weights.Params)
        {
            seq.DraftSequence?.Dispose();
            seq.DraftSequence = new DraftSequence(_engine.CreateSequence());
        }
        _sequence = seq.DraftSequence;
        _sequence.Follow(text);
        if (!Read(text, cost)) return false;

        var missing = text[_sequence.State.TokenCount..];
        missing.CopyTo(_tokens);
        _tokens[missing.Length] = token;
        _count = missing.Length + 1;
        _isDraft = false;
        _sequence.Learn(text, _weights.Tokenizer);
        return AreKnown(_tokens.AsSpan(0, _count));
    }

    // Returns true if only the tokens of one step are missing.
    private bool Read(ReadOnlySpan<int> text, DraftCost cost)
    {
        var own = _sequence;
        var missing = text.Length - own.State.TokenCount;
        if (missing > MaxStepTokens)
        {
            if (!own.IsReading && cost != null)
            {
                own.Waited += cost.SingleTime;
                if (cost.SingleTime == 0 || own.Waited < missing * (_readTime > 0 ? _readTime : cost.SingleTime * _size * InitialReadCost)) return false;
            }
            own.IsReading = true;
            var part = text.Slice(own.State.TokenCount, Math.Min(missing, MaxReadTokens));
            if (!AreKnown(part)) return false;
            var start = Stopwatch.GetTimestamp();
            _engine.ForwardTokens(own.State, part, default, computeLogits: false);
            own.Append(part);
            _readTime = (double)(Stopwatch.GetTimestamp() - start) / part.Length;
            if (own.State.TokenCount < text.Length) return false;
        }
        own.IsReading = false;
        own.Waited = 0;
        return true;
    }

    // The small model can have fewer tokens at the end of its vocabulary.
    private bool AreKnown(ReadOnlySpan<int> tokens)
    {
        foreach (var token in tokens)
            if ((uint)token >= (uint)_weights.Params.VocabSize) return false;
        return true;
    }

    internal override int Next(ReadOnlySpan<int> accepted, int threads, out float probability)
    {
        if (_isDraft) _sequence.BeforeDraft();
        var tokens = _tokens.AsSpan(0, _count);
        var state = _engine.ForwardToHidden(_sequence.State, tokens, threads);
        _sequence.Append(tokens);
        _count = 1;
        _isDraft = true;
        return _tokens[0] = _search.Next(state, _sequence.State.Vocabulary, accepted, threads, out probability);
    }

    public override void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _sequence = null;
        _engine.Dispose();
        _weights.Dispose();
    }
}

/// <summary>The sequence of an ordinary draft model beside a sequence of the large model.</summary>
internal sealed class DraftSequence(LlmSequenceState state) : IDisposable
{
    private int[] _tokens = [];       // The tokens of State
    private int _common;              // So many of them are certainly the first tokens of the large sequence.
    private int _learned;             // So many tokens of the large sequence are in the statistics.
    private LlmRecurrentState _saved; // With recurrent layers: memory for the state before the first draft
    private bool _isSaved;

    public LlmSequenceState State { get; } = state;

    /// <summary>The time of the large model since the text became much longer than this sequence.</summary>
    public double Waited { get; set; }

    /// <summary>True while the draft model reads the parts of a long text.</summary>
    public bool IsReading { get; set; }

    /// <summary>The large sequence has only this number of tokens now. Other tokens can follow.</summary>
    public void Limit(int tokens)
    {
        _common = Math.Min(_common, tokens);
        _learned = Math.Min(_learned, tokens);
    }

    /// <summary>Remove the tokens that are not in <paramref name="text"/>, and the tokens after its end.</summary>
    public void Follow(ReadOnlySpan<int> text)
    {
        var count = Math.Min(State.TokenCount, text.Length);
        while (_common < count && _tokens[_common] == text[_common]) _common++;
        if (_common < State.TokenCount)
        {
            if (!State.Params.HasAnyRecurrentLayer) State.Rewind(_common);
            else if (_isSaved && _saved.TokenCount <= _common)
            {
                var length = _saved.TokenCount;
                State.ExchangeRecurrentState(ref _saved);
                State.TokenCount = length;
            }
            else State.Rewind(0);
            _common = State.TokenCount;
        }
        _isSaved = false;
    }

    /// <summary>Call this before each step that adds a draft: the large model can reject it, and a recurrent layer cannot go back without a copy of its state.</summary>
    public void BeforeDraft()
    {
        if (_isSaved || !State.Params.HasAnyRecurrentLayer) return;
        State.SaveRecurrentState(ref _saved);
        _isSaved = true;
    }

    /// <summary>The state has these tokens now.</summary>
    public void Append(ReadOnlySpan<int> tokens)
    {
        if (_tokens.Length < State.TokenCount) Array.Resize(ref _tokens, Math.Max(256, State.TokenCount * 2));
        tokens.CopyTo(_tokens.AsSpan(State.TokenCount - tokens.Length));
    }

    /// <summary>Add the new tokens of the text to the statistics of the vocabulary.</summary>
    public void Learn(ReadOnlySpan<int> text, Tokenizer.LlmTokenizer tokenizer)
    {
        State.Vocabulary ??= new VocabularyUse();
        foreach (var token in text[Math.Max(_learned, text.Length - 1024)..])
            if (tokenizer.GetTokenType(token) == Tokenizer.LlmTokenType.Normal) State.Vocabulary.Add(token); // The other types are a part of the chat format.
        _learned = text.Length;
    }

    public void Dispose() => State.Dispose();
}
