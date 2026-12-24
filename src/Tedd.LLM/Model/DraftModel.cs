// Purpose: define what a second, small model must do to predict the next tokens of a large model.
// Responsibilities: select the kind of draft model that a file contains, and hold the parts that all kinds have.
// Design intent: the large model checks each token. Thus a draft model never changes the text, and it can use every approximation that makes it faster.
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Model;

/// <summary>
/// A small model that makes the drafts of <see cref="SpeculativeDecoder"/> for a large one. Give it to the engine of the large model with
/// <see cref="LlmEngineOptions.DraftModel"/>. The work memory is a part of the object, thus only one engine can use it at a time. Dispose it before the weights of the large model.
/// </summary>
public abstract class DraftModel : IDisposable
{
    private protected DraftModel(LlmWeights target) => Target = target;

    /// <summary>The large model that this draft model was loaded for.</summary>
    public LlmWeights Target { get; }

    public abstract LlmHyperParams Params { get; }

    /// <summary>
    /// Load a draft model for <paramref name="target"/>: the draft model ("assistant") of a Gemma 4 model, or an ordinary model with the same tokenizer, which should be much
    /// smaller. With <paramref name="repackWeights"/>, <paramref name="threads"/> threads copy its matrices into the layout of the decode kernels, which needs private memory of
    /// about the size of the file.
    /// </summary>
    /// <exception cref="InvalidDataException">The file does not fit the large model.</exception>
    /// <exception cref="NotSupportedException">The engine does not support the model or the type of a tensor.</exception>
    public static DraftModel Load(string path, LlmWeights target, int threads = 1, bool repackWeights = true)
    {
        ArgumentNullException.ThrowIfNull(target);
        bool isAssistant;
        using (var file = GgufFile.Open(path)) isAssistant = "gemma4-assistant".Equals(file.GetString("general.architecture")?.Trim(), StringComparison.OrdinalIgnoreCase);
        return isAssistant ? Gemma4DraftModel.Load(path, target, threads, repackWeights) : OrdinaryDraftModel.Load(path, target, threads, repackWeights);
    }

    /// <summary>True if <see cref="Begin"/> needs the tokens of the sequence.</summary>
    internal virtual bool NeedsText => false;

    /// <summary>True if the passes of the large model must keep their hidden states.</summary>
    internal virtual bool NeedsHiddenStates => false;

    /// <summary>The expected time of one draft, relative to a pass of the large model, before it is measured.</summary>
    internal virtual float InitialStepCost => DraftCost.SmallStepCost;

    /// <summary>
    /// Prepare the drafts after <paramref name="token"/>, which comes after the tokens of <paramref name="seq"/>, but is not yet a part of it. <paramref name="text"/>: the tokens
    /// of the sequence. Returns false if there can be no drafts now.
    /// </summary>
    internal abstract bool Begin(LlmSequenceState seq, int token, ReadOnlySpan<int> text = default, DraftCost cost = null);

    /// <summary>
    /// The most probable token after the last one, and its probability in the draft model. The next call continues after this token. An empty list
    /// <paramref name="accepted"/> permits all tokens.
    /// </summary>
    internal abstract int Next(ReadOnlySpan<int> accepted, int threads, out float probability);

    /// <summary>The estimated probability that the large model accepts a draft with this probability in the draft model.</summary>
    internal virtual float GetAcceptance(float probability) => probability;

    public abstract void Dispose();
}
