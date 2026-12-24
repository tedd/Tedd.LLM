// Purpose: architecture-aware chat template formatter and thinking-block parser for all GGUF models supported by Tedd.LLM.
// Responsibilities: auto-detect chat templates from GGUF metadata & vocabulary (ChatML, Llama 3, Gemma 4, Gemma 2/3, Qwen 2/3/3.5, LFM2, Mistral, Phi-3), evaluate Ollama Go-style Modelfile templates, and support optional thinking suppression.
using System.Text;
using System.Text.RegularExpressions;
using Tedd.LLM.Model;
using Tedd.LLM.Tokenizer;

namespace Tedd.LLM.Cli.Templates;

public enum ChatTemplateKind
{
    Auto,
    ChatMl,
    Llama3,
    Gemma4,
    Gemma,
    Mistral,
    Phi3,
    Zephyr,
    Raw,
}

public static class ChatTemplateEngine
{
    public static ChatTemplateKind ParseKind(string name)
    {
        if (string.IsNullOrWhiteSpace(name)) return ChatTemplateKind.Auto;
        return name.Trim().ToLowerInvariant() switch
        {
            "auto" => ChatTemplateKind.Auto,
            "chatml" or "qwen" or "qwen2" or "qwen2.5" or "qwen3" or "qwen35" or "qwen3.5" or "smollm" or "smollm2" or "lfm2" => ChatTemplateKind.ChatMl,
            "llama3" or "llama-3" or "llama" => ChatTemplateKind.Llama3,
            "gemma4" or "gemma-4" => ChatTemplateKind.Gemma4,
            "gemma" or "gemma2" or "gemma3" => ChatTemplateKind.Gemma,
            "mistral" or "llama2" or "llama-2" => ChatTemplateKind.Mistral,
            "phi3" or "phi-3" or "phi4" => ChatTemplateKind.Phi3,
            "zephyr" => ChatTemplateKind.Zephyr,
            "raw" or "none" => ChatTemplateKind.Raw,
            _ => ChatTemplateKind.Auto
        };
    }

    public static ChatTemplateKind Detect(LlmWeights weights, string overrideName = null)
    {
        var explicitKind = ParseKind(overrideName);
        if (explicitKind != ChatTemplateKind.Auto)
            return explicitKind;

        var rawTemplate = weights.File.GetString("tokenizer.chat_template") ?? string.Empty;
        var arch = weights.Params.Architecture;

        // 1. Inspect explicit chat_template metadata markers first.
        if (rawTemplate.Contains("<|turn>", StringComparison.Ordinal) || rawTemplate.Contains("<turn|>", StringComparison.Ordinal))
            return ChatTemplateKind.Gemma4;
        if (rawTemplate.Contains("<start_of_turn>", StringComparison.Ordinal))
            return ChatTemplateKind.Gemma;
        if (rawTemplate.Contains("<|start_header_id|>", StringComparison.Ordinal))
            return ChatTemplateKind.Llama3;
        if (rawTemplate.Contains("<|im_start|>", StringComparison.Ordinal))
            return ChatTemplateKind.ChatMl;
        if (rawTemplate.Contains("[INST]", StringComparison.Ordinal))
            return ChatTemplateKind.Mistral;
        if (rawTemplate.Contains("<|assistant|>", StringComparison.Ordinal) && rawTemplate.Contains("<|end|>", StringComparison.Ordinal))
            return ChatTemplateKind.Phi3;
        if (rawTemplate.Contains("<|assistant|>", StringComparison.Ordinal))
            return ChatTemplateKind.Zephyr;

        // 2. Inspect actual special tokens present in tokenizer vocabulary.
        if (HasSpecialToken(weights.Tokenizer, "<|turn>") || HasSpecialToken(weights.Tokenizer, "<turn|>"))
            return ChatTemplateKind.Gemma4;
        if (HasSpecialToken(weights.Tokenizer, "<start_of_turn>"))
            return ChatTemplateKind.Gemma;
        if (HasSpecialToken(weights.Tokenizer, "<|start_header_id|>"))
            return ChatTemplateKind.Llama3;
        if (HasSpecialToken(weights.Tokenizer, "<|im_start|>"))
            return ChatTemplateKind.ChatMl;

        // 3. Fall back to architecture defaults.
        return arch switch
        {
            LlmArchitectureKind.Gemma4 => ChatTemplateKind.Gemma4,
            LlmArchitectureKind.Qwen2 or LlmArchitectureKind.Qwen3 or LlmArchitectureKind.Qwen35 or LlmArchitectureKind.Lfm2 => ChatTemplateKind.ChatMl,
            _ => ChatTemplateKind.ChatMl
        };
    }

    /// <summary>Return implicit stop sequences for a detected template so generation terminates cleanly even if control tokens are emitted.</summary>
    public static IReadOnlyList<string> GetDefaultStopSequences(ChatTemplateKind kind) => kind switch
    {
        ChatTemplateKind.ChatMl => ["<|im_end|>"],
        ChatTemplateKind.Llama3 => ["<|eot_id|>", "<|end_of_text|>"],
        ChatTemplateKind.Gemma4 => ["<turn|>", "<eos>"],
        ChatTemplateKind.Gemma => ["<end_of_turn>", "<eos>"],
        ChatTemplateKind.Mistral => ["</s>"],
        ChatTemplateKind.Phi3 => ["<|end|>"],
        ChatTemplateKind.Zephyr => ["</s>"],
        _ => []
    };

    /// <summary>Format a multi-turn conversation for the model, optionally applying a Modelfile Go template or built-in template.</summary>
    public static string FormatChat(
        LlmWeights weights,
        IReadOnlyList<ChatMessage> messages,
        string systemPrompt = null,
        string customTemplate = null,
        string templateOverride = null,
        bool? think = null,
        string toolsPromptJson = null)
    {
        var effectiveMessages = new List<ChatMessage>(messages.Count + 1);
        var hasSystem = messages.Any(m => string.Equals(m.Role, "system", StringComparison.OrdinalIgnoreCase));

        var combinedSystem = systemPrompt;
        if (!string.IsNullOrWhiteSpace(toolsPromptJson))
        {
            var toolInstructions = $"You may call tools when helpful. Available tools (JSON schema):\n{toolsPromptJson}\n" +
                                   "To call a tool, respond with a JSON object {\"name\": \"...\", \"arguments\": {...}}.";
            combinedSystem = string.IsNullOrWhiteSpace(combinedSystem)
                ? toolInstructions
                : combinedSystem + "\n\n" + toolInstructions;
        }

        if (!string.IsNullOrWhiteSpace(combinedSystem) && !hasSystem)
            effectiveMessages.Add(new ChatMessage("system", combinedSystem));

        foreach (var m in messages)
        {
            if (string.Equals(m.Role, "system", StringComparison.OrdinalIgnoreCase) && !string.IsNullOrWhiteSpace(toolsPromptJson))
                effectiveMessages.Add(new ChatMessage("system", (m.Content ?? "") + "\n\n" + combinedSystem));
            else
                effectiveMessages.Add(m);
        }

        // If an Ollama Modelfile supplied a custom Go-style template without Jinja syntax, try rendering it.
        if (!string.IsNullOrWhiteSpace(customTemplate) &&
            customTemplate.Contains("{{", StringComparison.Ordinal) &&
            !customTemplate.Contains("{%", StringComparison.Ordinal) &&
            string.IsNullOrWhiteSpace(templateOverride))
        {
            if (TryRenderOllamaTemplate(customTemplate, effectiveMessages, out var rendered))
                return rendered;
        }

        var kind = Detect(weights, templateOverride);
        var sb = new StringBuilder(512);
        var suppressThink = think == false && IsThinkingModel(weights);

        switch (kind)
        {
            case ChatTemplateKind.ChatMl:
                foreach (var m in effectiveMessages)
                {
                    var role = NormalizeRole(m.Role);
                    sb.Append("<|im_start|>").Append(role).Append('\n')
                      .Append(m.Content ?? string.Empty).Append("<|im_end|>\n");
                }
                sb.Append("<|im_start|>assistant\n");
                if (suppressThink)
                    sb.Append("<think>\n\n</think>\n\n");
                return sb.ToString();

            case ChatTemplateKind.Llama3:
                foreach (var m in effectiveMessages)
                {
                    var role = NormalizeRole(m.Role);
                    sb.Append("<|start_header_id|>").Append(role).Append("<|end_header_id|>\n\n")
                      .Append(m.Content ?? string.Empty).Append("<|eot_id|>");
                }
                sb.Append("<|start_header_id|>assistant<|end_header_id|>\n\n");
                return sb.ToString();

            case ChatTemplateKind.Gemma4:
                foreach (var m in effectiveMessages)
                {
                    var role = NormalizeRole(m.Role) switch
                    {
                        "assistant" => "model",
                        var r => r
                    };
                    sb.Append("<|turn>").Append(role).Append('\n')
                      .Append(m.Content ?? string.Empty).Append("<turn|>\n");
                }
                sb.Append("<|turn>model\n");
                if (suppressThink)
                    sb.Append("<|thought|>\n<|thought_end|>\n");
                return sb.ToString();

            case ChatTemplateKind.Gemma:
            {
                // Classic Gemma 2/3 folds system prompt into the first user message.
                string pendingSys = null;
                foreach (var m in effectiveMessages)
                {
                    var role = NormalizeRole(m.Role);
                    if (role == "system")
                    {
                        pendingSys = JoinSystem(pendingSys, m.Content);
                        continue;
                    }
                    var gemmaRole = role == "assistant" ? "model" : "user";
                    var content = m.Content ?? string.Empty;
                    if (gemmaRole == "user" && !string.IsNullOrEmpty(pendingSys))
                    {
                        content = pendingSys + "\n\n" + content;
                        pendingSys = null;
                    }
                    sb.Append("<start_of_turn>").Append(gemmaRole).Append('\n')
                      .Append(content).Append("<end_of_turn>\n");
                }
                sb.Append("<start_of_turn>model\n");
                return sb.ToString();
            }

            case ChatTemplateKind.Mistral:
            {
                string pendingSys = null;
                foreach (var m in effectiveMessages)
                {
                    var role = NormalizeRole(m.Role);
                    if (role == "system") { pendingSys = JoinSystem(pendingSys, m.Content); continue; }
                    if (role == "user")
                    {
                        var content = string.IsNullOrEmpty(pendingSys) ? m.Content : pendingSys + "\n\n" + m.Content;
                        pendingSys = null;
                        sb.Append("[INST] ").Append(content ?? string.Empty).Append(" [/INST]");
                    }
                    else
                    {
                        sb.Append(' ').Append(m.Content ?? string.Empty).Append("</s>");
                    }
                }
                return sb.ToString();
            }

            case ChatTemplateKind.Phi3:
                foreach (var m in effectiveMessages)
                {
                    var role = NormalizeRole(m.Role);
                    sb.Append("<|").Append(role).Append("|>\n")
                      .Append(m.Content ?? string.Empty).Append("<|end|>\n");
                }
                sb.Append("<|assistant|>\n");
                return sb.ToString();

            case ChatTemplateKind.Zephyr:
                foreach (var m in effectiveMessages)
                {
                    var role = NormalizeRole(m.Role);
                    sb.Append("<|").Append(role).Append("|>\n")
                      .Append(m.Content ?? string.Empty).Append("</s>\n");
                }
                sb.Append("<|assistant|>\n");
                return sb.ToString();

            case ChatTemplateKind.Raw:
            default:
                foreach (var m in effectiveMessages)
                    sb.Append(m.Content ?? string.Empty);
                return sb.ToString();
        }
    }

    /// <summary>Format a single prompt for /api/generate when raw=false.</summary>
    public static string FormatGeneratePrompt(
        LlmWeights weights,
        string prompt,
        string systemPrompt = null,
        string customTemplate = null,
        string templateOverride = null,
        bool? think = null)
    {
        var messages = new List<ChatMessage>(2);
        if (!string.IsNullOrWhiteSpace(systemPrompt))
            messages.Add(new ChatMessage("system", systemPrompt));
        messages.Add(new ChatMessage("user", prompt ?? string.Empty));
        return FormatChat(weights, messages, systemPrompt: null, customTemplate: customTemplate, templateOverride: templateOverride, think: think);
    }

    public static bool IsThinkingModel(LlmWeights weights)
    {
        if (weights.Params.Architecture is LlmArchitectureKind.Qwen3 or LlmArchitectureKind.Qwen35 or LlmArchitectureKind.Gemma4)
            return true;
        var tmpl = weights.File.GetString("tokenizer.chat_template") ?? string.Empty;
        return tmpl.Contains("<think>", StringComparison.Ordinal) || tmpl.Contains("<|thought|>", StringComparison.Ordinal);
    }

    /// <summary>Split a complete response into (thinking, content) if thinking tags are present.</summary>
    public static (string Thinking, string Content) SplitThinking(string fullText)
    {
        if (string.IsNullOrEmpty(fullText))
            return (null, string.Empty);

        var (openTag, closeTag) = fullText.Contains("<|thought|>", StringComparison.Ordinal)
            ? ("<|thought|>", "<|thought_end|>")
            : ("<think>", "</think>");

        var start = fullText.IndexOf(openTag, StringComparison.Ordinal);
        if (start < 0) return (null, fullText);

        var innerStart = start + openTag.Length;
        var end = fullText.IndexOf(closeTag, innerStart, StringComparison.Ordinal);
        if (end < 0)
            return (fullText[innerStart..].Trim(), string.Empty);

        var thinking = fullText[innerStart..end].Trim();
        var before = fullText[..start];
        var after = fullText[(end + closeTag.Length)..];
        var content = (before + after).TrimStart('\r', '\n');
        return (thinking, content);
    }

    private static bool HasSpecialToken(LlmTokenizer tokenizer, string literal)
    {
        var toks = tokenizer.Tokenize(literal, addBos: false, parseSpecial: true);
        return toks.Length == 1 && string.Equals(tokenizer.GetTokenText(toks[0]), literal, StringComparison.Ordinal);
    }

    // Two system messages can follow each other, also because the messages between them were removed from a long chat.
    private static string JoinSystem(string first, string second) => string.IsNullOrEmpty(first) ? second : string.IsNullOrEmpty(second) ? first : first + "\n\n" + second;

    private static string NormalizeRole(string role) => (role ?? "user").Trim().ToLowerInvariant() switch
    {
        "system" => "system",
        "assistant" or "model" => "assistant",
        "tool" => "tool",
        _ => "user"
    };

    private static readonly Regex IfSystemRegex = new(@"\{\{-?\s*if\s+\.System\s*-?\}\}(.*?)\{\{-?\s*end\s*-?\}\}", RegexOptions.Singleline | RegexOptions.Compiled);
    private static readonly Regex IfPromptRegex = new(@"\{\{-?\s*if\s+\.Prompt\s*-?\}\}(.*?)\{\{-?\s*end\s*-?\}\}", RegexOptions.Singleline | RegexOptions.Compiled);
    private static readonly Regex VarSystemRegex = new(@"\{\{-?\s*\.System\s*-?\}\}", RegexOptions.Compiled);
    private static readonly Regex VarPromptRegex = new(@"\{\{-?\s*\.Prompt\s*-?\}\}", RegexOptions.Compiled);
    private static readonly Regex VarResponseRegex = new(@"\{\{-?\s*\.Response\s*-?\}\}", RegexOptions.Compiled);

    /// <summary>Evaluate simple Ollama Modelfile Go templates using {{ .System }}, {{ .Prompt }}, {{ .Response }}.</summary>
    private static bool TryRenderOllamaTemplate(string template, List<ChatMessage> messages, out string rendered)
    {
        rendered = null;
        // Complex multi-turn Go templates with {{ range .Messages }} fall through to the architecture-exact formatter.
        if (template.Contains("range", StringComparison.Ordinal))
            return false;
        if (!template.Contains(".Prompt", StringComparison.Ordinal))
            return false;

        var sys = messages.FirstOrDefault(m => string.Equals(m.Role, "system", StringComparison.OrdinalIgnoreCase))?.Content ?? string.Empty;
        var lastUser = messages.LastOrDefault(m => string.Equals(m.Role, "user", StringComparison.OrdinalIgnoreCase))?.Content ?? string.Empty;

        var output = IfSystemRegex.Replace(template, m => string.IsNullOrEmpty(sys) ? string.Empty : m.Groups[1].Value);
        output = IfPromptRegex.Replace(output, m => string.IsNullOrEmpty(lastUser) ? string.Empty : m.Groups[1].Value);
        output = VarSystemRegex.Replace(output, sys);
        output = VarPromptRegex.Replace(output, lastUser);
        output = VarResponseRegex.Replace(output, string.Empty);
        rendered = output;
        return true;
    }
}
