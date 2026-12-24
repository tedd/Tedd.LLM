// Purpose: tests for a prompt that is longer than the context.
// Responsibilities: the rules of PromptLimit, and which rule each endpoint and command uses, with its status and its messages.
// Design intent: the tiny model has one token for each byte, thus the tests can calculate the sizes. A grammar forces a reply of 8 letters, so a shorter reply shows that the context had no space.
using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Templates;
using Xunit;
using static Tedd.LLM.Cli.Tests.SamplingPresetTests;

namespace Tedd.LLM.Cli.Tests;

// Not parallel: some tests change the console streams and OLLAMA_MODELS.
[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class PromptLimitTests
{
    private const string Eight = "root ::= [a-z]{8}";
    private static string Letters(int count) => new('a', count);

    private static void WithModel(int context, Action<LoadedModel> test)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "tiny.gguf");
            TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(path);
            using var model = LoadedModel.Load(new ModelStore(Path.Combine(dir, "models"), discoverOllamaStore: false).Resolve(path), context, 0, 2, 2, Timeout.InfiniteTimeSpan);
            test(model);
        }
        finally
        {
            TeddLlmCliTests.CleanupTempDir(dir);
        }
    }

    // The numbers of the tests of Ollama (llm/llama_server_test.go).
    [Theory]
    [InlineData(4096, 4, 2050)]
    [InlineData(4096, 5, 2051)]
    [InlineData(8, 3, 6)]
    [InlineData(8, 99, 7)]
    public void ACutPromptHasTheSizeOfOllama(int context, int keep, int size) => Assert.Equal(size, PromptLimit.KeepNewest(new int[context], keep, context).Length);

    [Fact]
    public void ACutPromptHasTheFirstAndTheNewestTokens()
    {
        Assert.Equal([0, 1, 2, 7, 8, 9], PromptLimit.KeepNewest([.. Enumerable.Range(0, 10)], 3, 8));
        var cut = PromptLimit.KeepNewest([.. Enumerable.Range(0, 5000)], 5, 4096);
        Assert.Equal((2051, 4, 2954, 4999), (cut.Length, cut[4], cut[5], cut[^1]));
        int[] fits = [1, 2, 3];
        Assert.Same(fits, PromptLimit.KeepNewest(fits, 1, 4));
    }

    // Each message has 10 letters, and the prompt has a BOS token. The context is 256, a step is 64, and 64 tokens stay free.
    [Theory]
    [InlineData(18, 181, 1)]
    [InlineData(20, 131, 8)]
    [InlineData(22, 151, 8)]
    [InlineData(24, 171, 8)]
    [InlineData(26, 131, 14)]
    public void ALongChatLosesItsOldestMessagesInSteps(int count, int size, int firstKept) => WithModel(256, model =>
    {
        ChatMessage[] messages = [.. Enumerable.Range(0, count).Select(i => new ChatMessage(i == 0 ? "system" : i % 2 == 1 ? "user" : "assistant", $"{i:D3}{Letters(7)}"))];
        var calls = 0;
        string text = null;
        var fitted = PromptLimit.FitChat(model, messages, kept =>
        {
            calls++;
            return text = string.Concat(kept.Select(m => m.Content));
        }, maxTokens: -1);
        Assert.Equal((size, firstKept - 1, 0), (fitted.Tokens.Length, fitted.RemovedMessages, fitted.CutTokens));
        var expected = messages[0].Content + string.Concat(messages[firstKept..].Select(m => m.Content));
        Assert.Equal(expected, text); // The model has one token for all digits, thus the tokens alone do not show which messages stay.
        Assert.Equal(model.Weights.Tokenizer.Tokenize(expected, addBos: true, parseSpecial: true), fitted.Tokens);
        Assert.InRange(calls, 1, firstKept == 1 ? 1 : 2 + (int)Math.Ceiling(Math.Log2(count)));
    });

    [Fact]
    public void TheLimitOfTheReplyAndTheLastMessageDecideWhatStays() => WithModel(256, model =>
    {
        FittedPrompt Fit(int count, int maxTokens, int last = 10, bool truncate = true) => PromptLimit.FitChat(model,
            [.. Enumerable.Range(0, count).Select(i => new ChatMessage("user", Letters(i == count - 1 ? last : 10)))], kept => string.Concat(kept.Select(m => m.Content)), maxTokens, truncate);
        Assert.Equal((201, 0), (Fit(20, 55).Tokens.Length, Fit(20, 55).RemovedMessages));
        Assert.Equal(7, Fit(20, 56).RemovedMessages); // 57 free tokens would be necessary, thus one step of 64 goes.
        Assert.Equal(7, Fit(19, 1000).RemovedMessages); // The reply gets at most half of the context.
        Assert.Equal((241, 1, 0), (Fit(2, -1, 240).Tokens.Length, Fit(2, -1, 240).RemovedMessages, Fit(2, -1, 240).CutTokens)); // The last message always stays.
        Assert.Equal((191, 1), (Fit(4, -1, 170).Tokens.Length, Fit(4, -1, 170).RemovedMessages)); // A complete step is not possible, thus only the necessary part goes.
        var cut = Fit(3, -1, 300);
        Assert.Equal((2, 131, 301 - 131), (cut.RemovedMessages, cut.Tokens.Length, cut.CutTokens)); // 256 - (256 - 5) / 2
        Assert.Equal(251, Fit(25, 100, truncate: false).Tokens.Length);
        var error = Assert.Throws<PromptTooLongException>(() => Fit(26, 100, truncate: false));
        Assert.Equal("request (261 tokens) exceeds the available context size (256 tokens), try increasing it", error.Message);
    });

    [Fact]
    public void TheNextTurnsUseTheCache() => WithModel(256, model =>
    {
        var messages = new List<ChatMessage> { new("system", Letters(20)) };
        int[] previous = null;
        var (removed, removals, reused) = (0, 0, 0);
        for (var turn = 0; turn < 40; turn++)
        {
            messages.Add(new("user", $"{turn:D3}{Letters(7)}"));
            var fitted = PromptLimit.FitChat(model, messages, kept => string.Concat(kept.Select(m => m.Content)), maxTokens: 10);
            Assert.True(fitted.Tokens.Length + 10 <= 256);
            if (fitted.RemovedMessages != removed) removals++;
            else if (previous != null)
            {
                Assert.Equal(previous, fitted.Tokens[..previous.Length]);
                reused++;
            }
            (removed, previous) = (fitted.RemovedMessages, fitted.Tokens);
        }
        Assert.InRange(removals, 1, 4);
        Assert.InRange(reused, 35, 39);
    });

    [Fact]
    public void AnInfillRequestUsesTheTextNearTheGap() => WithModel(512, model =>
    {
        int[] Tokens(string text, bool addBos = false) => model.Weights.Tokenizer.Tokenize(text, addBos, parseSpecial: true);
        Assert.Equal(Tokens("<|fim_prefix|>ab<|fim_suffix|>cd<|fim_middle|>", true), PromptLimit.FitInfill(model, "ab", "cd"));
        var expected = Tokens($"<|fim_prefix|>{Letters(191)}b<|fim_suffix|>c{Letters(61)}<|fim_middle|>", true); // 3/4 and 1/4 of 256, minus 2
        Assert.Equal(expected, PromptLimit.FitInfill(model, Letters(5000) + "b", "c" + Letters(5000)));
    });

    [Theory]
    [InlineData("gemma")]
    [InlineData("mistral")]
    public void AdjacentSystemMessagesStay(string template) => WithModel(64, model =>
    {
        var prompt = ChatTemplateEngine.FormatChat(model.Weights, [new("system", "first"), new("system", "second"), new("user", "question")], templateOverride: template);
        Assert.Contains("first\n\nsecond\n\nquestion", prompt);
    });

    private static async Task<(HttpStatusCode Status, string Type, string Body)> PostAsync(HttpClient http, string endpoint, object body)
    {
        using var response = await http.PostAsJsonAsync(endpoint, body);
        return (response.StatusCode, response.Content.Headers.ContentType?.MediaType, await response.Content.ReadAsStringAsync());
    }

    private static readonly bool?[] StreamForms = [null, true, false];

    private static Dictionary<string, object> Body(string model, bool? stream, params (string Name, object Value)[] fields)
    {
        var body = fields.ToDictionary(f => f.Name, f => f.Value);
        body["model"] = model;
        if (stream != null) body["stream"] = stream;
        return body;
    }

    [Fact]
    public Task TheOllamaEndpointsShortenThePrompt() => WithServersAsync([["--grammar", Eight]], async (path, servers) =>
    {
        object[] chat = [.. Enumerable.Range(0, 11).Select(i => new { role = i % 2 == 0 ? "user" : "assistant", content = Letters(5) })];
        object[] longMessage = [new { role = "user", content = Letters(300) }];
        foreach (var stream in StreamForms)
        {
            foreach (var (endpoint, field, value) in new (string, string, object)[] { ("/api/generate", "prompt", Letters(300)), ("/api/chat", "messages", chat), ("/api/chat", "messages", longMessage) })
            {
                var (status, _, text) = await PostAsync(servers[0], endpoint, Body(path, stream, (field, value)));
                Assert.Equal(HttpStatusCode.OK, status);
                using var last = JsonDocument.Parse(text.Trim().Split('\n')[^1]);
                Assert.Equal(8, last.RootElement.GetProperty("eval_count").GetInt32());
                if (last.RootElement.TryGetProperty("context", out var context)) Assert.InRange(context.GetArrayLength(), 60, 127);

                foreach (var option in new[] { "truncate", "shift" })
                {
                    (status, var type, text) = await PostAsync(servers[0], endpoint, Body(path, stream, (field, value), (option, false)));
                    if (option == "shift" && ReferenceEquals(value, chat))
                    {
                        Assert.Equal(HttpStatusCode.OK, status); // As in Ollama, shift has no effect on the removal of messages.
                        continue;
                    }
                    Assert.Equal((HttpStatusCode.BadRequest, "application/json"), (status, type));
                    using var error = JsonDocument.Parse(text);
                    Assert.Matches(@"^request \([0-9]+ tokens\) exceeds the available context size \(128 tokens\), try increasing it$", error.RootElement.GetProperty("error").GetString());
                }
            }
        }
    });

    // A sum of the cache sizes had an overflow for such a context, and the first request did not end.
    [Fact]
    public Task AVeryLargeContextDoesNotStopTheServer() => WithServersAsync([[]], async (path, servers) =>
    {
        for (var i = 0; i < 2; i++)
        {
            var (status, _, _) = await PostAsync(servers[0], "/api/generate", Body(path, false, ("prompt", "ab"), ("options", new { num_ctx = 1e10, num_predict = 2 }))).WaitAsync(TimeSpan.FromMinutes(1));
            Assert.Equal(HttpStatusCode.OK, status);
        }
    });

    [Fact]
    public Task TheOtherEndpointsRefuseThePrompt() => WithServersAsync([["--grammar", Eight], ["-c", "64"]], async (path, servers) =>
    {
        async Task CheckAsync(string endpoint, int tokens, bool? stream, params (string, object)[] fields)
        {
            var (status, type, text) = await PostAsync(servers[0], endpoint, Body(path, stream, fields));
            Assert.Equal((HttpStatusCode.BadRequest, "application/json"), (status, type));
            using var doc = JsonDocument.Parse(text);
            var error = doc.RootElement.GetProperty("error");
            Assert.Equal((400, "exceed_context_size_error", tokens, 128),
                (error.GetProperty("code").GetInt32(), error.GetProperty("type").GetString(), error.GetProperty("n_prompt_tokens").GetInt32(), error.GetProperty("n_ctx").GetInt32()));
            Assert.Equal($"request ({tokens} tokens) exceeds the available context size (128 tokens), try increasing it", error.GetProperty("message").GetString());

            // The error leaves nothing in use.
            (status, _, _) = await PostAsync(servers[0], "/completion", Body(path, false, ("prompt", "ab"), ("n_predict", 1)));
            Assert.Equal(HttpStatusCode.OK, status);
        }

        foreach (var stream in StreamForms)
        {
            await CheckAsync("/v1/chat/completions", 51 + 77, stream, ("messages", new[] { new { role = "user", content = Letters(77) } }));
            await CheckAsync("/v1/completions", 128, stream, ("prompt", Letters(127)));
            await CheckAsync("/v1/completions", 201, stream, ("prompt", Letters(200)), ("echo", true));
            await CheckAsync("/completion", 128, stream, ("prompt", Letters(127)));
            foreach (var (endpoint, fields) in new (string, (string, object)[])[] { ("/completion", [("prompt", Letters(126))]), ("/v1/chat/completions", [("messages", new[] { new { role = "user", content = Letters(76) } })]) })
                Assert.Equal(HttpStatusCode.OK, (await PostAsync(servers[0], endpoint, Body(path, stream, fields))).Status);
        }

        // The names of the special tokens are normal text for this model, with 42 letters. In the smaller context, the parts have 24 and 6 letters.
        (string, object)[] infill = [("input_prefix", Letters(400)), ("input_suffix", Letters(400))];
        Assert.Equal(HttpStatusCode.OK, (await PostAsync(servers[0], "/infill", Body(path, null, infill))).Status);
        var small = await PostAsync(servers[1], "/infill", Body(path, null, infill));
        Assert.Equal(HttpStatusCode.BadRequest, small.Status);
        Assert.Contains("\"n_prompt_tokens\":73,\"n_ctx\":64", small.Body);
    });

    [Fact]
    public Task ALongChatWithRunKeepsItsReplies() => WithModelsAsync(async path =>
    {
        string[] args = ["run", path, "-c", "512", "-ngl", "0", "-t", "2", "-s", "3", "--grammar", Eight];
        var (text, messages) = await CaptureAsync(() => DispatchAsync([.. Enumerable.Repeat("abc", 12), "/clear", .. Enumerable.Repeat("abc", 12), "/bye"], args));
        Assert.Equal(24, System.Text.RegularExpressions.Regex.Count(text, @">>> [a-z]{8}\s"));
        Assert.Equal(3, messages.Split("oldest messages are not used").Length); // once before and once after /clear

        (text, messages) = await CaptureAsync(() => DispatchAsync([], [.. args, Letters(2000)]));
        Assert.Matches(@"^[a-z]{8}\s*$", text);
        Assert.Contains("Warning: the prompt is longer than the context", messages);
        Assert.DoesNotContain("The context is full", messages);

        (_, messages) = await CaptureAsync(() => DispatchAsync([], ["run", path, "-c", "64", "-ngl", "0", "-t", "2", "--grammar", "root ::= [a-z]{100}", "abc"]));
        Assert.Contains("The context is full", messages);
    });

    [Fact]
    public Task LlamaCliModeRefusesThePrompt() => WithModelsAsync(async path =>
    {
        string[] args = ["-m", path, "-c", "64", "-ngl", "0", "-t", "2", "--raw", "-n", "4", "--quiet"];
        var stdout = Console.Out;
        using var output = new StringWriter();
        Console.SetOut(output);
        string messages;
        try
        {
            (_, messages) = await CaptureAsync(async () =>
            {
                Assert.Equal(1, await Program.Main([.. args, "-p", Letters(63)]));
                return null;
            });
        }
        finally
        {
            Console.SetOut(stdout);
        }
        Assert.Contains("request (64 tokens) exceeds the available context size (64 tokens), try increasing it", messages);
        Assert.Empty(output.ToString());

        (var text, messages) = await CaptureAsync(() => DispatchAsync([Letters(100), "ab", "/exit"], [.. args, "-i", "--grammar", "root ::= \"done\""]));
        Assert.Contains("request (101 tokens) exceeds", messages);
        Assert.Equal(2, text.Split("done").Length);
    });

    private static async Task<(string Text, string Messages)> CaptureAsync(Func<Task<string>> command)
    {
        var stderr = Console.Error;
        using var messages = new StringWriter();
        Console.SetError(messages);
        try
        {
            return (await command(), messages.ToString());
        }
        finally
        {
            Console.SetError(stderr);
        }
    }
}
