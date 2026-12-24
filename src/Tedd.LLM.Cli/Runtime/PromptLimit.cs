// Purpose: rules for a prompt that is longer than the context.
// Responsibilities: remove the oldest messages of a chat, cut one long prompt as Ollama does, or refuse the prompt with the error of llama-server.
// Design intent: the caller selects the rule before its response starts, thus an error has its HTTP status also for a stream. GenerationRunner never changes a prompt.
using Tedd.LLM.Cli.Templates;

namespace Tedd.LLM.Cli.Runtime;

/// <summary>The prompt leaves no space for a reply. The text is that of llama-server. Clients look for it, so do not change it.</summary>
public sealed class PromptTooLongException(int promptTokens, int contextLength)
    : ArgumentException($"request ({promptTokens} tokens) exceeds the available context size ({contextLength} tokens), try increasing it")
{
    public int PromptTokens { get; } = promptTokens;
    public int ContextLength { get; } = contextLength;
}

/// <summary>A prompt that fits in the context.</summary>
/// <param name="Tokens">The tokens for <see cref="GenerationRequest.PreTokenizedContext"/>.</param>
/// <param name="RemovedMessages">The number of old messages that are not in the prompt.</param>
/// <param name="CutTokens">The number of tokens that are missing from the middle of the prompt.</param>
internal readonly record struct FittedPrompt(int[] Tokens, int RemovedMessages, int CutTokens)
{
    public string RemovalNote => $"The chat is longer than the context. Its {RemovedMessages} oldest messages are not used.";
    public string CutWarning => $"Warning: the prompt is longer than the context. {CutTokens} of its {Tokens.Length + CutTokens} tokens are not used. A larger context (num_ctx or -c) prevents this.";
}

internal static class PromptLimit
{
    /// <summary>The tokens of a prompt, or an exception if it is too long. This is the rule of llama.cpp.</summary>
    public static int[] Tokenize(LoadedModel model, string prompt, bool? addBos = null) => FitPrompt(model, prompt, null, cut: false, addBos).Tokens;

    /// <summary>The tokens of a prompt after the tokens <paramref name="context"/>. If it is too long, cut it or throw an exception.</summary>
    public static FittedPrompt FitPrompt(LoadedModel model, string prompt, int[] context, bool cut, bool? addBos = null) =>
        Fit(model, GenerationRunner.TokenizePrompt(model, new GenerationRequest { Prompt = prompt, PreTokenizedContext = context, AddBos = addBos }), 0, cut);

    /// <summary>
    /// The tokens of a chat. If it is too long, remove the oldest messages, but no system message and not the last message. Cut the prompt only if this is not sufficient.
    /// </summary>
    /// <param name="format">Makes the prompt of the messages that stay.</param>
    /// <param name="maxTokens">The token limit of the reply, or a negative number.</param>
    /// <param name="truncate">False: throw an exception instead of a change.</param>
    /// <param name="cut">False: throw an exception if the last message alone is too long.</param>
    public static FittedPrompt FitChat(LoadedModel model, IReadOnlyList<ChatMessage> messages, Func<IReadOnlyList<ChatMessage>, string> format, int maxTokens, bool truncate = true, bool cut = true)
    {
        int context = model.Engine.MaxContextTokens, step = context / 4;
        IReadOnlyList<ChatMessage> From(int start) => start == 0 ? messages : [.. messages.Where((m, i) => i >= start || IsSystem(m))];
        int[] Tokens(int start) => GenerationRunner.TokenizePrompt(model, new GenerationRequest { Prompt = format(From(start)) });

        var tokens = Tokens(0);
        var removed = 0;
        // Ollama keeps no space for the reply, because it moves the context during a reply. Tedd.LLM stops there.
        var reserve = Math.Clamp(maxTokens < 0 ? step : maxTokens, 1, context / 2);
        if (truncate && messages.Count > 1 && tokens.Length + reserve > context)
        {
            // Remove a multiple of a step. Thus the prompts of the next turns start with the same message, and the KV cache stays usable.
            // If the last messages are too long for this, remove only what the reply needs. If they are too long for that also, the reply gets the space of all old messages.
            var length = tokens.Length;
            foreach (var target in new[] { length - (length + reserve - context + step - 1) / step * step, context - reserve })
            {
                int low = 1, high = messages.Count - 1;
                while (low < high)
                {
                    var middle = (low + high) / 2;
                    if (Tokens(middle).Length <= target) high = middle;
                    else low = middle + 1;
                }
                tokens = Tokens(high);
                removed = messages.Count - From(high).Count;
                if (tokens.Length <= target) break;
            }
        }
        return Fit(model, tokens, removed, truncate && cut);
    }

    private static bool IsSystem(ChatMessage message) => string.Equals(message.Role?.Trim(), "system", StringComparison.OrdinalIgnoreCase);

    private static FittedPrompt Fit(LoadedModel model, int[] tokens, int removedMessages, bool cut)
    {
        var context = model.Engine.MaxContextTokens;
        if (tokens.Length < context) return new(tokens, removedMessages, 0);
        if (!cut) throw new PromptTooLongException(tokens.Length, context);
        var tokenizer = model.Weights.Tokenizer;
        var kept = KeepNewest(tokens, tokenizer.AddBosDefault && tokens[0] == tokenizer.BosTokenId ? 5 : 4, context); // num_keep of Ollama is 4, and it adds BOS.
        return new(kept, removedMessages, tokens.Length - kept.Length);
    }

    /// <summary>As Ollama: the first <paramref name="keep"/> tokens and the newest ones, together about half of the context.</summary>
    internal static int[] KeepNewest(int[] tokens, int keep, int context)
    {
        if (tokens.Length < context) return tokens;
        keep = Math.Min(keep, context - 1);
        var size = context - Math.Max((context - keep) / 2, 1);
        return [.. tokens.AsSpan(0, keep), .. tokens.AsSpan(tokens.Length - (size - keep))];
    }

    /// <summary>
    /// The tokens of a request to complete a text between two parts. If it is too long, use the end of <paramref name="prefix"/> and the start of <paramref name="suffix"/>.
    /// With a context of 4,096 tokens or more, their sizes are those of llama-server with its default options.
    /// </summary>
    public static int[] FitInfill(LoadedModel model, string prefix, string suffix)
    {
        var context = model.Engine.MaxContextTokens;
        var tokens = GenerationRunner.TokenizePrompt(model, new GenerationRequest { Prompt = $"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>" });
        if (tokens.Length < context) return tokens;

        int[] Part(string text) => model.Weights.Tokenizer.Tokenize(text, addBos: false, parseSpecial: true);
        var size = Math.Min(2048, context / 2);
        int[] before = Part(prefix), after = Part(suffix);
        tokens =
        [
            .. GenerationRunner.TokenizePrompt(model, new GenerationRequest { Prompt = "<|fim_prefix|>" }), .. before.AsSpan(Math.Max(0, before.Length - size * 3 / 4)),
            .. Part("<|fim_suffix|>"), .. after.AsSpan(0, Math.Min(after.Length, size / 4 - 2)), .. Part("<|fim_middle|>")
        ];
        return tokens.Length < context ? tokens : throw new PromptTooLongException(tokens.Length, context);
    }
}
