// Purpose: predict the next tokens of a sequence from earlier occurrences of its last tokens, as drafts for speculative decoding without a draft model.
// Responsibilities: use the text of the sequence and the generated texts of the model, estimate how probable it is that a draft is correct, and stop when it is not worth its cost.
// Design intent: a wrong draft costs time only, so the estimates adapt to the observed text.
namespace Tedd.LLM.Model;

/// <summary>N-gram lookup over the prompt and the reply of one sequence.</summary>
public sealed class NgramDrafter
{
    private const int MinOrder = 2, MaxOrder = NgramContext.MaxOrder;

    // A draft must be worth 20 % more than its cost, because both the probability and the cost are estimates.
    private const float Margin = 1.2f;

    // Weight of the newest observation in the acceptance estimate of its class.
    private const float LearningRate = 0.11f;

    // The limits for "onlySure": the probability of the first token, and the average number of tokens that the pass must give. Recorded drafts of a draft model showed that
    // these values are good, but the speed changes only a little with them.
    private const float SureAcceptance = 0.8f, SureTokens = 3f;

    // Acceptance probability before the first observation. Rows: certainty of the continuation (seen once, seen more often without an exception, more than half,
    // other). Columns: length of the run of correct predictions before it (0, 1-3, 4-7, 8 and more).
    private static ReadOnlySpan<float> InitialAcceptance =>
    [
        0.30f, 0.50f, 0.70f, 0.90f,
        0.60f, 0.75f, 0.85f, 0.95f,
        0.35f, 0.35f, 0.40f, 0.50f,
        0.08f, 0.10f, 0.15f, 0.20f
    ];

    private readonly record struct Prediction(int Token, float Acceptance, int Kind, bool IsShared);

    private readonly float[] _acceptance = InitialAcceptance.ToArray();
    private readonly NgramTable _table;
    private readonly SharedNgrams _shared; // Null: predict from this sequence only.
    private NgramContext _context;
    private int _correctRun;

    /// <summary>Learn the tokens that are already in the sequence.</summary>
    public NgramDrafter(ReadOnlySpan<int> context) : this(context, null) { }

    /// <summary>The same with the predictions of <paramref name="shared"/>, which learns the tokens of <see cref="Append"/>.</summary>
    internal NgramDrafter(ReadOnlySpan<int> context, SharedNgrams shared)
    {
        _shared = shared;
        _table = new NgramTable(MinOrder, MaxOrder, (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(1024, context.Length * 4)), 1 << 28);
        foreach (var token in context)
        {
            _table.Learn(_context, token);
            _context.Push(token);
        }
    }

    /// <summary>Add the next token of the sequence. Whether it was predicted changes the acceptance estimates.</summary>
    public void Append(int token)
    {
        if (TryPredict(_context, _correctRun, out var predicted))
        {
            var correct = predicted.Token == token;
            if (predicted.IsShared) _shared.Observe(predicted.Kind, correct);
            else _acceptance[predicted.Kind] += ((correct ? 1f : 0f) - _acceptance[predicted.Kind]) * LearningRate;
            _correctRun = correct ? _correctRun + 1 : 0;
        }
        else
        {
            _correctRun = 0;
        }
        _table.Learn(_context, token);
        _shared?.Learn(_context, token);
        _context.Push(token);
    }

    /// <summary>
    /// Write the probable next tokens to <paramref name="draft"/> and return their number. <paramref name="cost"/> is the time that one more token adds to a pass,
    /// relative to a pass with one token. A token is added while it increases the expected number of accepted tokens per time. With <paramref name="onlySure"/>, the
    /// result is 0 if the drafts of a draft model are probably better.
    /// </summary>
    public int Draft(Span<int> draft, float cost, bool onlySure = false)
    {
        var context = _context;
        var run = _correctRun;
        float probability = 1f, expectedTokens = 1f;
        var count = 0;
        while (count < draft.Length && TryPredict(context, run, out var predicted))
        {
            probability *= predicted.Acceptance;
            if (probability * (1f + cost * count) <= Margin * cost * expectedTokens || onlySure && count == 0 && probability < SureAcceptance) break;
            draft[count++] = predicted.Token;
            expectedTokens += probability;
            context.Push(predicted.Token);
            run++;
        }
        return onlySure && expectedTokens < SureTokens ? 0 : count;
    }

    // The longest known context in the text of the sequence decides, unless the texts of the model give a more probable token.
    private bool TryPredict(in NgramContext context, int correctRun, out Prediction prediction)
    {
        prediction = default;
        var isKnown = _table.Find(context, out var entry) > 0;
        if (isKnown)
        {
            var certainty = entry.FirstCount == entry.Total ? (entry.Total == 1 ? 0 : 1) : entry.FirstCount * 2 > entry.Total ? 2 : 3;
            var kind = certainty * 4 + correctRun switch { 0 => 0, <= 3 => 1, <= 7 => 2, _ => 3 };
            prediction = new Prediction(entry.First, _acceptance[kind], kind, IsShared: false);
        }
        if (_shared != null && _shared.TryPredict(context, out var token, out var sharedKind, out var acceptance) && !(isKnown && prediction.Acceptance >= acceptance))
        {
            prediction = new Prediction(token, acceptance, sharedKind, IsShared: true);
            isKnown = true;
        }
        return isKnown;
    }
}
