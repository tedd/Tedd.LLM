// Purpose: tests for the sampling defaults that --compat selects.
// Responsibilities: verify the values of each preset, the keys that it reads from a GGUF file, the priority of the sources, and that run, llama-cli mode and every server endpoint use them.
// Design intent: the tests of the commands compare generated text with the text for the same values given directly. -ctk f32 keeps the logits equal, because --compat also selects the KV cache type.
using System.Net.Http.Json;
using System.Text.Json;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Sampling;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

// Not parallel: some tests change the console streams and OLLAMA_MODELS.
[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class SamplingPresetTests
{
    [Theory]
    [InlineData("ollama", 0.9f, 0f)]
    [InlineData("llama.cpp", 0.95f, 0.05f)]
    public void PresetHasTheDefaultsOfTheOtherTool(string compat, float topP, float minP)
    {
        var s = Create(["--compat", compat]);
        Assert.Equal((0.8f, 40, topP, minP, 1f), (s.Temperature, s.TopK, s.TopP, s.MinP, s.TypicalP));
        Assert.Equal((1f, 64, 0f, 0f), (s.RepeatPenalty, s.RepeatLastN, s.PresencePenalty, s.FrequencyPenalty));
        Assert.Equal((0, -1L, -1), (s.Mirostat, s.Seed, s.MaxTokens));
    }

    [Theory]
    [InlineData]
    [InlineData("--compat", "none")]
    [InlineData("--compat", "ollama", "--compat", "none")]
    public void WithoutAPresetTheDefaultsStay(params string[] args)
    {
        var opts = LlamaCliOptions.Parse(args);
        Assert.Null(SamplingPreset.Create(opts.KvCache.Compatibility, opts.SamplingArguments));
        var s = opts.Sampling;
        Assert.Equal((0.8f, 40, 0.95f, 0.05f, 1.1f), (s.Temperature, s.TopK, s.TopP, s.MinP, s.RepeatPenalty));
    }

    [Theory]
    [InlineData("ollama", 0.75f, 0.2f, 0.3f)]
    [InlineData("llama.cpp", 1f, 0f, 0f)] // does not read typ_p, penalty_present and penalty_freq
    public void ValuesOfTheGgufFileReplaceThePreset(string compat, float typicalP, float presence, float frequency)
    {
        var s = Create(["--compat", compat], new()
        {
            ["general.sampling.temp"] = 2u,
            ["general.sampling.top_k"] = 20f,
            ["general.sampling.top_p"] = 0.7f,
            ["general.sampling.min_p"] = 0.25,
            ["general.sampling.penalty_last_n"] = 16,
            ["general.sampling.penalty_repeat"] = 1.25f,
            ["general.sampling.mirostat"] = (byte)2,
            ["general.sampling.mirostat_tau"] = 4f,
            ["general.sampling.mirostat_eta"] = 0.2f,
            ["general.sampling.typ_p"] = 0.75f,
            ["general.sampling.penalty_present"] = 0.2f,
            ["general.sampling.penalty_freq"] = 0.3f
        });
        Assert.Equal((2f, 20, 0.7f, 0.25f), (s.Temperature, s.TopK, s.TopP, s.MinP));
        Assert.Equal((16, 1.25f, 2, 4f, 0.2f), (s.RepeatLastN, s.RepeatPenalty, s.Mirostat, s.MirostatTau, s.MirostatEta));
        Assert.Equal((typicalP, presence, frequency), (s.TypicalP, s.PresencePenalty, s.FrequencyPenalty));
    }

    [Theory]
    [InlineData("0.5")]
    [InlineData(true)]
    [InlineData(float.NaN)]
    [InlineData(new[] { 0.5f })]
    public void GgufValuesThatAreNotNumbersAreIgnored(object value)
    {
        Assert.Equal(0.8f, Create(["--compat", "ollama"], new() { ["general.sampling.temp"] = value }).Temperature);
    }

    [Fact]
    public void PriorityIsOptionThenModelfileThenGgufFileThenPreset()
    {
        Dictionary<string, object> gguf = new() { ["general.sampling.top_k"] = 30 };
        Dictionary<string, List<string>> modelfile = new() { ["top_k"] = ["20"] };
        Assert.Equal(40, Create(["--compat", "ollama"]).TopK);
        Assert.Equal(30, Create(["--compat", "ollama"], gguf).TopK);
        Assert.Equal(20, Create(["--compat", "ollama"], gguf, modelfile).TopK);
        Assert.Equal(10, Create(["--compat", "ollama", "--top-k", "10"], gguf, modelfile).TopK);

        // An option can repeat a default of Tedd.LLM, and it can come before --compat.
        Assert.Equal(0.95f, Create(["--compat", "ollama", "--top-p", "0.95"]).TopP);
        Assert.Equal(0.95f, Create(["--top-p", "0.95", "--compat", "ollama"]).TopP);
    }

    [Fact]
    public void EverySamplingOptionHasPriorityOverThePreset()
    {
        string[] args =
        [
            "-n", "7", "-s", "3", "--temp", "0.5", "--top-k", "5", "--top-p", "0.6", "--min-p", "0.07", "--typical", "0.8", "--repeat-penalty", "1.3", "--repeat-last-n", "9",
            "--presence-penalty", "0.1", "--frequency-penalty", "0.2", "--mirostat", "2", "--mirostat-ent", "4", "--mirostat-lr", "0.3", "-r", "stop\\n", "--grammar", "root ::= \"a\"",
            "-j", "{}", "--format", "json"
        ];
        var expected = JsonSerializer.Serialize(new SamplingParams
        {
            MaxTokens = 7, Seed = 3, Temperature = 0.5f, TopK = 5, TopP = 0.6f, MinP = 0.07f, TypicalP = 0.8f, RepeatPenalty = 1.3f, RepeatLastN = 9,
            PresencePenalty = 0.1f, FrequencyPenalty = 0.2f, Mirostat = 2, MirostatTau = 4f, MirostatEta = 0.3f, StopSequences = ["stop\n"], GrammarText = "root ::= \"a\"",
            JsonSchemaText = "{}", JsonFormat = true
        });
        Assert.Equal(expected, JsonSerializer.Serialize(LlamaCliOptions.Parse(args).Sampling));
        Assert.Equal(expected, JsonSerializer.Serialize(Create(["--compat", "ollama", .. args], new() { ["general.sampling.temp"] = 0.9f }, new() { ["top_k"] = ["20"], ["num_predict"] = ["8"] })));
    }

    // The model "layered" gets temperature from the GGUF file, top_k from the Modelfile, min_p from an option (the Modelfile has another value), and the other values from the preset.
    private static readonly string[] Layered = ["--compat", "ollama", "--min-p", "0.1"];
    private static readonly (string Field, string Option, double Value)[] Direct =
        [("temperature", "--temp", 0.5), ("top_k", "--top-k", 12), ("min_p", "--min-p", 0.1), ("top_p", "--top-p", 0.9), ("repeat_penalty", "--repeat-penalty", 1.0)];
    private static readonly (string Field, string Option, double Value)[] TeddLlm =
        [("temperature", "--temp", 0.8), ("top_k", "--top-k", 40), ("min_p", "--min-p", 0.05), ("top_p", "--top-p", 0.95), ("repeat_penalty", "--repeat-penalty", 1.1)];

    private const string Prompt = "abc";
    private const int Tokens = 90;
    private const int Seed = 13; // each of the five values changes the text of every command with this seed

    private static readonly string[] Endpoints = ["/api/generate", "/api/chat", "/v1/chat/completions", "/v1/completions", "/completion", "/infill"];

    [Fact]
    public Task ServerUsesThePresetInEveryEndpoint() => WithServersAsync([[], Layered], async (path, servers) =>
    {
        var (plain, preset) = (servers[0], servers[1]);
        foreach (var endpoint in Endpoints)
        {
            await CheckAsync(endpoint, values => PostAsync(plain, endpoint, path, values), () => PostAsync(preset, endpoint, "layered", []));

            // A field of the request has priority over the option.
            Assert.Equal(await PostAsync(plain, endpoint, path, [.. Direct.Where(v => v.Field != "min_p"), ("min_p", "", 0.3)]), await PostAsync(preset, endpoint, "layered", [("min_p", "", 0.3)]));

            // Without a preset, only /api/* uses the values of the Modelfile. CheckAsync shows that the text depends on top_k.
            var withoutTopK = Direct.Where(v => v.Field != "top_k").ToArray();
            Assert.Equal(await PostAsync(plain, endpoint, path, endpoint.StartsWith("/api/", StringComparison.Ordinal) ? Direct : withoutTopK), await PostAsync(plain, endpoint, "layered", withoutTopK));

            // Without a preset, /v1/* does not read the fields that the OpenAI API does not have.
            Assert.Equal(endpoint.StartsWith("/v1/", StringComparison.Ordinal), await PostAsync(plain, endpoint, path, Direct) == await PostAsync(plain, endpoint, path, [.. Direct, ("mirostat", "", 2)]));
        }
    });

    [Fact]
    public Task ARequestReplacesEverySamplingOptionOfTheServer() => WithServersAsync(
        [["--compat", "llama.cpp"], ["--compat", "llama.cpp", "-n", "5", "--typical", "0.5", "--repeat-last-n", "1", "--mirostat", "2", "--mirostat-ent", "3", "--mirostat-lr", "0.9"]], async (path, servers) =>
    {
        (string, string, double)[] typical = [("mirostat", "", 0), ("typical_p", "", 0.8), ("repeat_last_n", "", 20), ("repeat_penalty", "", 1.5)];
        (string, string, double)[] mirostat = [("mirostat", "", 2), ("mirostat_tau", "", 4), ("mirostat_eta", "", 0.3)];
        foreach (var endpoint in Endpoints)
        {
            foreach (var values in new[] { typical, mirostat })
            {
                var expected = await PostAsync(servers[0], endpoint, path, values);
                Assert.Equal(expected, await PostAsync(servers[1], endpoint, path, values));
            }

            // Each option acts if the request does not contain its field.
            foreach (var (values, field) in new[] { (typical, "mirostat"), (typical, "typical_p"), (typical, "repeat_last_n"), (mirostat, "mirostat_tau"), (mirostat, "mirostat_eta") })
                Assert.NotEqual(await PostAsync(servers[1], endpoint, path, values), await PostAsync(servers[1], endpoint, path, [.. values.Where(v => v.Item1 != field)]));

            // As in llama-server, /v1/* also reads n_predict.
            if (!endpoint.StartsWith("/v1/", StringComparison.Ordinal)) continue;
            var limited = await PostAsync(servers[0], endpoint, path, typical, ("max_completion_tokens", 20));
            Assert.Equal(limited, await PostAsync(servers[1], endpoint, path, typical, ("max_completion_tokens", 20)));
            Assert.Equal(limited, await PostAsync(servers[1], endpoint, path, typical, ("max_tokens", null), ("n_predict", 20)));
        }
    });

    // The tiny model has only letters and a space, thus the text shows which grammar is active. For any JSON it has no valid token, and the sampler then takes the most probable one.
    [Fact]
    public Task ARequestReplacesTheOutputFormatOfTheServer() => WithServersAsync(
        [["--compat", "llama.cpp", "--grammar", "root ::= \"option\""], ["--compat", "llama.cpp", "-j", "{\"type\":\"null\"}"], ["--compat", "llama.cpp", "--format", "json"]], async (path, servers) =>
    {
        const string grammar = "root ::= \"request\"", isBoolean = "^(true|false)$";
        object schema = new { type = "boolean" };
        foreach (var endpoint in Endpoints)
        {
            var anyJson = (await PostAsync(servers[2], endpoint, path, [])).Trim();
            foreach (var (server, option) in servers.Zip(["option", "null", anyJson]))
            {
                // The JSON grammars permit spaces after the value.
                async Task<string> SendAsync(params (string, object)[] fields) => (await PostAsync(server, endpoint, path, [], fields)).Trim();

                Assert.Equal(option, await SendAsync());
                if (endpoint.StartsWith("/api/", StringComparison.Ordinal))
                {
                    Assert.Matches(isBoolean, await SendAsync(("format", schema)));
                    Assert.Equal(anyJson, await SendAsync(("format", "json")));
                    Assert.Equal(option, await SendAsync(("format", "")));
                    continue;
                }

                Assert.Equal("request", await SendAsync(("grammar", grammar)));
                Assert.Equal(option, await SendAsync(("grammar", "")));
                Assert.Matches(isBoolean, await SendAsync(("json_schema", schema)));
                Assert.Matches(isBoolean, await SendAsync(("json_schema", "{\"type\":\"boolean\"}")));
                Assert.Equal("request", await SendAsync(("json_schema", schema), ("grammar", grammar)));
                if (endpoint != "/v1/chat/completions") continue;

                var format = new { type = "json_schema", json_schema = new { name = "x", schema } };
                Assert.Matches(isBoolean, await SendAsync(("response_format", format)));
                Assert.Equal("request", await SendAsync(("response_format", format), ("grammar", grammar)));
                Assert.Equal(anyJson, await SendAsync(("response_format", new { type = "json_object" })));

                // As in llama-server, "text" replaces -j and --format but not --grammar.
                Assert.Equal(option == "option", option == await SendAsync(("response_format", new { type = "text" })));
            }
        }
    });

    [Fact]
    public Task RunUsesThePreset() => WithModelsAsync(path =>
    {
        string[] common = ["--raw", "-s", $"{Seed}", "-n", $"{Tokens}", "-c", "128", "-ngl", "0", "-t", "2", "-ctk", "f32"];
        return CheckAsync("run", values => DispatchAsync([], ["run", path, Prompt, .. common, .. ToOptions(values)]), () => DispatchAsync([], ["run", "layered", Prompt, .. common, .. Layered]));
    });

    [Fact]
    public Task LlamaCliModeUsesThePreset() => WithModelsAsync(path =>
    {
        string[] common = ["-p", Prompt, "--no-display-prompt", "--quiet", "-s", $"{Seed}", "-n", $"{Tokens}", "-c", "128", "-ngl", "0", "-t", "2", "-ctk", "f32"];
        return CheckAsync("-m", values => DispatchAsync([], ["-m", path, .. common, .. ToOptions(values)]), () => DispatchAsync([], ["-m", "layered", .. common, .. Layered]));
    });

    [Fact]
    public Task SetChangesTheCurrentChat() => WithModelsAsync(async path =>
    {
        string[] common = ["--raw", "-s", $"{Seed}", "-n", $"{Tokens}", "-c", "128", "-ngl", "0", "-t", "2", "-ctk", "f32"];
        var texts = new HashSet<string>();
        foreach (var (set, options) in new (string[], string[])[]
        {
            (["/set format json", "/set noformat"], []),
            (["/set parameter temperature 0.5"], ["--temp", "0.5"]),
            (["/set format json"], ["--format", "json"])
        })
        {
            var expected = await DispatchAsync([], ["run", path, Prompt, .. common, .. options]);
            Assert.True(texts.Add(expected), "The text does not depend on the value.");
            Assert.Contains(">>> " + expected, await DispatchAsync([.. set, Prompt, "/bye"], ["run", path, .. common]));
        }
    });

    // /load takes the values of the new model and keeps those of /set.
    [Fact]
    public Task LoadInAChatUsesTheValuesOfTheNewModel() => WithModelsAsync(async path =>
    {
        new ModelStore().CreateFromModelfile("other", ModelfileParser.Parse($"FROM {path}\nPARAMETER top_k 2\nPARAMETER temperature 1.5"));
        string[] common = ["--raw", "-s", $"{Seed}", "-n", $"{Tokens}", "-c", "128", "-ngl", "0", "-t", "2", "-ctk", "f32", "--compat", "ollama"];
        var expected = await DispatchAsync([], ["run", "layered", Prompt, .. common, "--min-p", "0.1"]);
        var chat = await DispatchAsync(["/set parameter min_p 0.1", "/load layered", Prompt, "/bye"], ["run", "other", .. common]);
        Assert.Contains(">>> " + expected, chat);
    });

    /// <summary>Compare the text of a command with a preset and the text of the same command with direct values.</summary>
    private static async Task CheckAsync(string name, Func<(string Field, string Option, double Value)[], Task<string>> plain, Func<Task<string>> preset)
    {
        var expected = await plain(Direct);
        Assert.True(expected == await preset(), $"{name}: the preset gives other text than the same values.");

        // The text shows each of the values, thus equal text is a proof.
        foreach (var value in Direct)
            Assert.True(expected != await plain([.. Direct.Where(v => v != value)]), $"{name}: the text does not depend on {value.Field}.");

        // Without a preset, the values in the GGUF file have no effect.
        Assert.True(await plain(TeddLlm) == await plain([]), $"{name}: the defaults without a preset changed.");
    }

    private static string[] ToOptions((string Field, string Option, double Value)[] values) => [.. values.SelectMany(v => new[] { v.Option, FormattableString.Invariant($"{v.Value}") })];

    private static async Task WithModelsAsync(Func<string, Task> test)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        var models = Environment.GetEnvironmentVariable("OLLAMA_MODELS");
        Environment.SetEnvironmentVariable("OLLAMA_MODELS", Path.Combine(dir, "models"));
        try
        {
            var path = Path.Combine(dir, "tiny.gguf");
            TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(path, ("temp", 0.5f), ("penalty_last_n", 1e10f)); // a window that is larger than the context
            new ModelStore().CreateFromModelfile("layered", ModelfileParser.Parse($"FROM {path}\nPARAMETER top_k 12\nPARAMETER min_p 0.05"));
            await test(path);
        }
        finally
        {
            Environment.SetEnvironmentVariable("OLLAMA_MODELS", models);
            TeddLlmCliTests.CleanupTempDir(dir);
        }
    }

    private static Task WithServersAsync(string[][] options, Func<string, HttpClient[], Task> test) => WithModelsAsync(async path =>
    {
        using var stop = new CancellationTokenSource();
        var servers = new List<(HttpClient Client, Task<int> Server)>();
        try
        {
            foreach (var o in options) servers.Add(Start(o, stop.Token));
            await test(path, [.. servers.Select(s => s.Client)]);
        }
        finally
        {
            await stop.CancelAsync();
            foreach (var (client, _) in servers) client.Dispose();
            Assert.All(await Task.WhenAll(servers.Select(s => s.Server)), exitCode => Assert.Equal(0, exitCode));
        }
    });

    private static (HttpClient Client, Task<int> Server) Start(string[] options, CancellationToken stop)
    {
        var stderr = Console.Error;
        using var output = new StringWriter();
        Console.SetError(output);
        Task<int> server;
        try
        {
            // The server listens and writes its address before the call returns the task.
            server = Program.DispatchAsync(["serve", "--host", "127.0.0.1", "--port", "0", "-c", "128", "-ngl", "0", "-t", "2", "-tb", "2", "-ctk", "f32", .. options], "tedd-llm", stop);
        }
        finally
        {
            Console.SetError(stderr);
        }
        if (server.IsCompleted) server.GetAwaiter().GetResult(); // shows why the server did not start
        var address = output.ToString().Split("listening on ", 2)[1].Split('\n', 2)[0].Trim();
        return (new HttpClient(new HttpClientHandler { UseProxy = false }) { BaseAddress = new Uri(address) }, server);
    }

    private static async Task<string> PostAsync(HttpClient http, string endpoint, string model, (string Field, string Option, double Value)[] values, params (string Field, object Value)[] more)
    {
        var isOllama = endpoint.StartsWith("/api/", StringComparison.Ordinal);
        var fields = values.ToDictionary(v => v.Field, v => (object)v.Value);
        fields["seed"] = Seed;
        fields[isOllama ? "num_predict" : endpoint.StartsWith("/v1/", StringComparison.Ordinal) ? "max_tokens" : "n_predict"] = Tokens;
        var body = isOllama ? new() { ["options"] = fields } : fields;
        body["model"] = model;
        body["stream"] = false;
        body[endpoint == "/infill" ? "input_prefix" : "prompt"] = Prompt;
        body["messages"] = new[] { new { role = "user", content = Prompt } };
        foreach (var (field, value) in more) body[field] = value;

        using var response = await http.PostAsJsonAsync(endpoint, body);
        response.EnsureSuccessStatusCode();
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        var root = doc.RootElement;
        return (endpoint switch
        {
            "/api/generate" => root.GetProperty("response"),
            "/api/chat" => root.GetProperty("message").GetProperty("content"),
            "/v1/chat/completions" => root.GetProperty("choices")[0].GetProperty("message").GetProperty("content"),
            "/v1/completions" => root.GetProperty("choices")[0].GetProperty("text"),
            _ => root.GetProperty("content")
        }).GetString();
    }

    private static async Task<string> DispatchAsync(string[] input, string[] args)
    {
        var (stdin, stdout) = (Console.In, Console.Out);
        using var output = new StringWriter();
        Console.SetIn(new ConsoleLines(input));
        Console.SetOut(output);
        try
        {
            Assert.Equal(0, await Program.DispatchAsync(args, "tedd-llm", CancellationToken.None));
        }
        finally
        {
            Console.SetIn(stdin);
            Console.SetOut(stdout);
        }
        return output.ToString();
    }

    /// <summary>Console input that a user types. run first reads redirected input to its end, and finds nothing there.</summary>
    private sealed class ConsoleLines(string[] lines) : TextReader
    {
        private int _next;
        public override string ReadLine() => _next < lines.Length ? lines[_next++] : null;
        public override string ReadToEnd() => string.Empty;
    }

    private static SamplingParams Create(string[] args, Dictionary<string, object> gguf = null, Dictionary<string, List<string>> modelfile = null)
    {
        var opts = LlamaCliOptions.Parse(args);
        return SamplingPreset.Create(opts.KvCache.Compatibility, opts.SamplingArguments).CreateFor(gguf ?? [], modelfile ?? []);
    }
}
