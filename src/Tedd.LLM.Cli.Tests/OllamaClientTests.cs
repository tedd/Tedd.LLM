// Purpose: prove that the server understands the requests of the Ollama program, and that this program can read the responses.
// Responsibilities: the form of the times and of special characters in JSON, and the field that contains the name of the model.
// Design intent: the tests look at the text of the responses, because a JSON parser hides these differences. The requests have the bodies that version 0.40 of the program sends.
using System.Text;
using System.Text.RegularExpressions;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Server;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

public sealed class OllamaClientTests
{
    /// <summary>Run a test with a server that has the model "a".</summary>
    private static Task WithServerAsync(Func<Func<string, string, string, Task<string>>, ModelStore, string, Task> test) => MiniHttpServerTests.WithServerAsync(async (server, store, dir) =>
    {
        var gguf = Path.Combine(dir, "a.gguf");
        TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(gguf);
        store.CreateFromModelfile("a", new ParsedModelfile { From = gguf, System = "1\u20282\u00853" });
        using var http = new HttpClient { BaseAddress = new Uri($"http://{server}"), Timeout = TimeSpan.FromSeconds(60) };
        await test(async (method, path, body) =>
        {
            using var response = await http.SendAsync(new HttpRequestMessage(new HttpMethod(method), path) { Content = new StringContent(body, Encoding.UTF8, "application/json") });
            var text = await response.Content.ReadAsStringAsync();
            Assert.True(response.IsSuccessStatusCode, text);
            return text;
        }, store, gguf);
    });

    [Fact]
    public Task TheTimesHaveTheFormThatOllamaReads() => WithServerAsync(async (send, _, _) =>
    {
        const string options = "\"options\":{\"num_predict\":2,\"num_gpu\":0,\"num_ctx\":64}";
        var responses = new List<string>();
        foreach (var stream in new[] { "true", "false" })
        {
            responses.Add(await send("POST", "/api/generate", $"{{\"model\":\"a\",\"prompt\":\"\",\"stream\":{stream},{options}}}")); // Only loads the model.
            responses.Add(await send("POST", "/api/generate", $"{{\"model\":\"a\",\"prompt\":\"abc\",\"stream\":{stream},{options}}}"));
            responses.Add(await send("POST", "/api/chat", $"{{\"model\":\"a\",\"messages\":[{{\"role\":\"user\",\"content\":\"abc\"}}],\"stream\":{stream},{options}}}"));
        }
        responses.Add(await send("GET", "/api/ps", ""));
        responses.Add(await send("GET", "/api/tags", ""));
        Assert.All(responses, text =>
        {
            var times = Regex.Matches(text, "\"(created|expires|modified)_at\":\"([^\"]*)\"");
            Assert.NotEmpty(times);
            Assert.All(times, t => Assert.Matches(@"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|\+00:00)$", t.Groups[2].Value));
        });
    });

    [Fact]
    public Task ACharacterThatEndsALineForSomeProgramsIsAnEscapeSequence() => WithServerAsync(async (send, _, _) =>
    {
        var text = await send("POST", "/api/show", "{\"model\":\"a\"}");
        Assert.Contains("1\\u20282\\u00853", text); // A program that reads a stream line by line would get a part of the JSON text.
    });

    [Fact]
    public Task TheNameOfAModelCanBeInTheOtherField() => WithServerAsync(async (send, store, gguf) =>
    {
        Assert.Contains("\"modelfile\"", await send("POST", "/api/show", "{\"model\":\"\",\"name\":\"a\"}"));
        Assert.Contains("success", await send("POST", "/api/create", "{\"model\":\"\",\"name\":\"b\",\"from\":\"a\"}"));
        Assert.True(store.Contains("b"));
        await send("DELETE", "/api/delete", "{\"model\":\"\",\"name\":\"b\"}");
        Assert.False(store.Contains("b"));

        await using var source = new MiniHttpServer("127.0.0.1", 0, (_, response, ct) => response.SendBytesAsync(200, File.ReadAllBytes(gguf), "application/octet-stream", ct));
        source.Start();
        Assert.Contains("success", await send("POST", "/api/pull", $"{{\"model\":\"\",\"insecure\":true,\"username\":\"\",\"password\":\"\",\"name\":\"http://{source.BoundEndPoint}/c.gguf\"}}"));
        Assert.True(store.Contains("c"));
    });
}
