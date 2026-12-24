// Purpose: prove that a request or a command line with a grammar that cannot be used gives an error, not a crash.
// Responsibilities: status and message of each generation endpoint with and without a stream, an error after the start of a stream, and the exit code of the command line.
using System.Net;
using System.Text;
using System.Text.Json;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Cli.Server;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class GrammarRequestTests
{
    private const string LeftRecursion = "root ::= (\"b\" | \"\")*";
    private const string LeftRecursionSchema = """{"$ref":"#/$defs/a","$defs":{"a":{"anyOf":[{"$ref":"#/$defs/a"},{"type":"integer"}]}}}""";

    private static async Task WithServerAsync(Func<Func<string, object, Task<(HttpStatusCode Status, string Body)>>, Task> test)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "tiny.gguf");
            TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(path);
            using var manager = new ModelManager(new ModelStore(Path.Combine(dir, "models"), discoverOllamaStore: false), defaultCtx: 64, defaultGpuLayers: 0, defaultThreads: 2, defaultBatchThreads: 2)
            {
                DefaultModelName = path
            };
            await using var server = new ApiServer(manager, "127.0.0.1", 0);
            server.Start();
            using var http = new HttpClient(new HttpClientHandler { UseProxy = false }) { BaseAddress = new Uri(server.BaseUrl) };
            await test(async (url, request) =>
            {
                using var response = await http.PostAsync(url, new StringContent(JsonSerializer.Serialize(request), Encoding.UTF8, "application/json"));
                return (response.StatusCode, await response.Content.ReadAsStringAsync());
            });
        }
        finally
        {
            TeddLlmCliTests.CleanupTempDir(dir);
        }
    }

    private static object Request(string url, bool stream, string grammar, string schema)
    {
        var schemaElement = JsonSerializer.Deserialize<JsonElement>(schema);
        return url switch
        {
            "/api/generate" => new { prompt = "ab", raw = true, stream, format = schemaElement, options = new { num_predict = 4, temperature = 0 } },
            "/api/chat" => new { messages = new[] { new { role = "user", content = "ab" } }, stream, format = schemaElement, options = new { num_predict = 4, temperature = 0 } },
            "/v1/chat/completions" => new { messages = new[] { new { role = "user", content = "ab" } }, stream, grammar, max_tokens = 4, temperature = 0 },
            "/infill" => new { input_prefix = "ab", input_suffix = "c", grammar, n_predict = 4, temperature = 0 },
            _ => new { prompt = "ab", stream, grammar, n_predict = 4, max_tokens = 4, temperature = 0 }
        };
    }

    [Fact]
    public Task AGrammarWithLeftRecursionGivesStatus400() => WithServerAsync(async post =>
    {
        foreach (var url in new[] { "/api/generate", "/api/chat", "/v1/chat/completions", "/v1/completions", "/completion", "/infill" })
        {
            foreach (var stream in new[] { false, true })
            {
                var (status, body) = await post(url, Request(url, stream, LeftRecursion, LeftRecursionSchema));
                Assert.True(status == HttpStatusCode.BadRequest, $"{url} stream {stream}: {status} {body}");
                using (var error = JsonDocument.Parse(body))
                    Assert.Contains("left recursion in rule", error.RootElement.GetProperty("error").GetString());

                // The server continues to work, also with a repeated item that can be empty.
                (status, body) = await post(url, Request(url, stream, "root ::= (\"b\"?){2,} \"c\"", """{"enum":["ab"]}"""));
                Assert.True(status == HttpStatusCode.OK, $"{url} stream {stream}: {status} {body}");
                Assert.DoesNotContain("error", body);
            }
        }
    });

    [Fact]
    public Task AGrammarThatFailsDuringTheGenerationGivesAnError() => WithServerAsync(async post =>
    {
        // The only possible text is the letter a, because the vocabulary has no digits. Each letter can open a level, and each level has 130000 copies that can be empty.
        var grammar = "root ::= \"a\" root \"1\" | copies \"1\"\ncopies ::= " + string.Join(" | ", Enumerable.Repeat("(\"a\"?){0,2000}", 65));
        var (status, body) = await post("/completion", new { prompt = "ab", grammar, n_predict = 40 });
        Assert.Equal(HttpStatusCode.BadRequest, status);
        using (var error = JsonDocument.Parse(body)) Assert.Contains("too much memory", error.RootElement.GetProperty("error").GetString());

        // A stream has started with status 200. Its last object is the error.
        (status, body) = await post("/completion", new { prompt = "ab", grammar, n_predict = 40, stream = true });
        Assert.Equal(HttpStatusCode.OK, status);
        var last = body.Split("\n\n", StringSplitOptions.RemoveEmptyEntries)[^1];
        Assert.StartsWith("data: ", last);
        using (var error = JsonDocument.Parse(last["data: ".Length..])) Assert.Contains("too much memory", error.RootElement.GetProperty("error").GetProperty("message").GetString());

        (status, body) = await post("/completion", new { prompt = "ab", grammar = "root ::= \"abc\"", n_predict = 40 });
        Assert.Equal(HttpStatusCode.OK, status);
        using (var result = JsonDocument.Parse(body)) Assert.Equal("abc", result.RootElement.GetProperty("content").GetString());
    });

    /// <summary>The first choice of a token needs millions of steps of this grammar. They must not occupy the engine.</summary>
    [Fact]
    public Task ASlowGrammarDoesNotDelayOtherGenerations() => LookupDecodingTests.WithModelsAsync(1, async models =>
    {
        var copies = string.Join(" | ", Enumerable.Range(0, 16).Select(i => $"([a-z]?){{0,2000}} \"{(char)('A' + i)}\""));
        var slow = new SamplingParams { GrammarText = "root ::= [a-z] root \"1\" | copies \"1\"\ncopies ::= " + copies, Temperature = 0, MaxTokens = 1 };
        var hasText = false;
        var first = Task.Run(() => GenerationRunner.GenerateAsync(
            models[0],
            new GenerationRequest { Prompt = "ab", Sampling = slow, Grammar = slow.CompileGrammar() },
            _ => { Volatile.Write(ref hasText, true); return Task.CompletedTask; },
            freshlyLoaded: false,
            CancellationToken.None));
        await Task.Delay(100);
        for (var i = 0; i < 3; i++)
        {
            var other = new GenerationRequest { Prompt = "cd", Sampling = LookupDecodingTests.CreateSampling("greedy", 1) };
            await GenerationRunner.GenerateAsync(models[0], other, _ => Task.CompletedTask, freshlyLoaded: false, CancellationToken.None);
        }
        Assert.False(Volatile.Read(ref hasText));
        await first;
        Assert.True(hasText);
    }, parallel: 2);

    /// <summary>As a socket, it keeps the order of the calls, but a call is complete only when the client reads.</summary>
    private sealed class SlowStream : MemoryStream
    {
        public Task Client = Task.CompletedTask;

        public override ValueTask WriteAsync(ReadOnlyMemory<byte> data, CancellationToken cancellationToken = default)
        {
            Write(data.Span);
            return new ValueTask(Client);
        }
    }

    [Theory]
    [InlineData("application/x-ndjson", "{\"error\":\"reason\"}\n")]
    [InlineData("text/event-stream", "data: {\"error\":\"reason\"}\n\n")]
    public async Task AnErrorFollowsTheLastChunkOfAStartedStream(string contentType, string expected)
    {
        using var stream = new SlowStream();
        var response = new MiniHttpResponse(stream, isHead: false, corsOrigin: null, writeTimeout: TimeSpan.FromMinutes(5));
        await response.BeginStreamAsync(200, contentType, CancellationToken.None);
        var start = (int)stream.Length;

        var client = new TaskCompletionSource();
        stream.Client = client.Task;
        var chunk = response.WriteChunkAsync("text", CancellationToken.None); // The client has not read this text when the generation fails.
        var error = response.SendJsonAsync(400, new { error = "reason" }, JsonSerializerOptions.Default, CancellationToken.None);
        client.SetResult();
        await error;
        await response.EndStreamAsync(CancellationToken.None);
        await chunk;
        Assert.Equal($"4\r\ntext\r\n{expected.Length:x}\r\n{expected}\r\n0\r\n\r\n", Encoding.UTF8.GetString(stream.ToArray()[start..]));
    }

    [Fact]
    public async Task TheCommandLineReportsAGrammarWithLeftRecursion()
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        var console = Console.Error;
        try
        {
            var path = Path.Combine(dir, "tiny.gguf");
            TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(path);
            foreach (var option in new string[][] { ["--grammar", LeftRecursion], ["--json-schema", LeftRecursionSchema] })
            {
                var error = new StringWriter();
                Console.SetError(error);
                Assert.Equal(1, await Program.Main(["-m", path, "-p", "ab", "-ngl", "0", "-t", "2", "-c", "64", .. option]));
                Assert.Contains("left recursion in rule", error.ToString());
            }
        }
        finally
        {
            Console.SetError(console);
            TeddLlmCliTests.CleanupTempDir(dir);
        }
    }
}
