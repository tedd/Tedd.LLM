// Purpose: predict the next token of a text from all texts that the model has generated before, because these have many phrases in common.
// Responsibilities: count the continuations of contexts with 1 to 3 tokens, measure how often the predictions are correct, and permit simultaneous sequences.
// Design intent: the size has a limit, and prompts are not learned. A prediction changes the time of a pass only, never the text.
namespace Tedd.LLM.Model;

/// <summary>N-gram lookup over the generated texts of all sequences of an engine.</summary>
internal sealed class SharedNgrams
{
    private const int MaxOrder = 3, Ratios = 5, Sizes = 4;
    private const int InitialLength = 1 << 12, MaxLength = 1 << 16; // 128 KB and 2 MB

    // Weight of the newest observation in the acceptance estimate of its class.
    private const float LearningRate = 0.03f;

    private readonly NgramTable _table = new(1, MaxOrder, InitialLength, MaxLength);

    // Probability that a prediction is correct. The classes are the tokens in the context, the part of the most frequent continuation, and the number of observations.
    private readonly float[] _acceptance = new float[MaxOrder * Ratios * Sizes];

    public SharedNgrams() => Array.Fill(_acceptance, 0.15f);

    /// <summary>Predict the token after <paramref name="context"/>. Give <paramref name="kind"/> to <see cref="Observe"/> when the correct token is known.</summary>
    public bool TryPredict(in NgramContext context, out int token, out int kind, out float acceptance)
    {
        lock (_table)
        {
            var order = _table.Find(context, out var entry);
            if (order == 0)
            {
                (token, kind, acceptance) = (0, 0, 0f);
                return false;
            }
            var ratio = Math.Min(entry.FirstCount * Ratios / entry.Total, Ratios - 1);
            var size = entry.Total switch { 1 => 0, < 4 => 1, < 16 => 2, _ => 3 };
            token = entry.First;
            kind = ((order - 1) * Ratios + ratio) * Sizes + size;
            acceptance = _acceptance[kind];
            return true;
        }
    }

    public void Observe(int kind, bool correct)
    {
        lock (_table) _acceptance[kind] += ((correct ? 1f : 0f) - _acceptance[kind]) * LearningRate;
    }

    public void Learn(in NgramContext context, int token)
    {
        lock (_table) _table.Learn(context, token);
    }
}
