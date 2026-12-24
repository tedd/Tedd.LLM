// Purpose: decide which draft model a loaded model gets.
// Responsibilities: use the file of the option -md, else the draft model that the model store has with the model.
// Design intent: a draft model changes the speed only. Thus a defective file in the store gives a warning, but an option that cannot have an effect gives an error.
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Model;

namespace Tedd.LLM.Cli.Runtime;

/// <param name="Enabled">False: load no draft model.</param>
/// <param name="File">The GGUF file of the option -md.</param>
/// <param name="ModelPath">The model that <paramref name="File"/> is for. All other models use the draft models of the store. Null if there is only one model.</param>
public sealed record DraftModelSettings(bool Enabled = true, string File = null, string ModelPath = null)
{
    /// <summary>The draft model for the weights of <paramref name="entry"/>, or null. The caller must dispose it before the weights.</summary>
    internal Gemma4DraftModel Load(LocalModelEntry entry, LlmWeights weights, int threads, bool repackWeights)
    {
        if (!Enabled) return null;
        if (File != null && (ModelPath == null || string.Equals(ModelPath, entry.ModelPath, StringComparison.OrdinalIgnoreCase)))
            return Gemma4DraftModel.Load(File, weights, threads, repackWeights);

        // The number of drafts depends on their measured cost. Thus only the value 0 of this parameter, which turns the drafts off in Ollama, has an effect.
        if (entry.DraftModelPath == null || entry.Parameters.TryGetValue("draft_num_predict", out var values) && values.LastOrDefault() == "0") return null;
        try { return Gemma4DraftModel.Load(entry.DraftModelPath, weights, threads, repackWeights); }
        catch (Exception e)
        {
            Console.Error.WriteLine($"Warning: '{entry.Name}' runs without its draft model, which cannot be loaded: {e.Message}");
            return null;
        }
    }
}
