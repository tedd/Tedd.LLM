// Purpose: tell the engine which logits its caller will read.
// Responsibilities: hold a list of tokens, or the number of the best tokens together with a list of tokens that are always necessary.
// Design intent: the output matrix is 19 to 42 % of the weight bytes of a small model. A sampler reads the best tokens only, and a grammar often permits only a few.
namespace Tedd.LLM.Model;

/// <summary>
/// The logits that the caller reads after a pass. All other logits can be negative infinity, because the CPU engine then does not read the complete output matrix.
/// The default value selects all logits.
/// </summary>
public readonly struct LogitSelection
{
    private LogitSelection(int topCount, ReadOnlyMemory<int> tokens)
    {
        TopCount = topCount;
        Tokens = tokens;
    }

    /// <summary>Number of the best tokens, or 0 for the logits of <see cref="Tokens"/> only.</summary>
    public int TopCount { get; }

    /// <summary>Tokens whose logits are always necessary. They do not count for <see cref="TopCount"/>.</summary>
    public ReadOnlyMemory<int> Tokens { get; }

    /// <summary>True if the caller needs all logits.</summary>
    public bool IsAll => TopCount == 0 && Tokens.IsEmpty;

    /// <summary>All logits.</summary>
    public static LogitSelection All => default;

    /// <summary>The logits of <paramref name="tokens"/> only, in any order, for example the tokens that a grammar permits. An empty list selects all logits.</summary>
    public static LogitSelection Only(ReadOnlyMemory<int> tokens) => new(0, tokens);

    /// <summary>
    /// The logits of the <paramref name="count"/> best tokens that are not in <paramref name="always"/>, and the logits of all tokens in <paramref name="always"/>.
    /// Give the tokens whose logits the caller changes (penalties, bias) in <paramref name="always"/>: the best tokens after the change are then in the selection.
    /// </summary>
    public static LogitSelection Top(int count, ReadOnlyMemory<int> always = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        return new(count, always);
    }
}
