// Purpose: canonical chat message model shared across CLI REPL, Ollama /api/chat, and OpenAI /v1/chat/completions.
namespace Tedd.LLM.Cli.Templates;

public sealed class ChatMessage
{
    public string Role { get; set; } = "user";
    public string Content { get; set; } = string.Empty;
    public string Thinking { get; set; }
    public string Name { get; set; }
    public string ToolCallId { get; set; }

    public ChatMessage() { }
    public ChatMessage(string role, string content)
    {
        Role = role;
        Content = content ?? string.Empty;
    }
}
