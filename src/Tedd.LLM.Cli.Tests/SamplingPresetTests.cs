// Purpose: tests for the sources of the sampling values, with and without --compat.
// Responsibilities: verify the defaults of each preset, the keys that it reads from a GGUF file and a Modelfile, the priority of the sources, and that run, llama-cli mode and every server endpoint use them.
// Design intent: the tests of the commands compare generated text with the text for the same values given directly. -ctk keeps the logits equal, because --compat and the environment also select the KV cache type.
using System.Net.Http.Json;
using System.Text.Json;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Sampling;
using Xunit;
using SamplingValue = (string Field, string Option, double Value);

namespace Tedd.LLM.Cli.Tests;

// Not parallel: some tests change the console streams and OLLAMA_MODELS.
[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class SamplingPresetTests
{
    [Theory]
    [InlineData(0.95f, 0.05f, 1.1f)]
    [InlineData(0.95f, 0.05f, 1.1f, "--compat", "none")]
    [InlineData(0.95f, 0.05f, 1.1f, "--compat", "ollama", "--compat", "none")]
    [InlineData(0.9f, 0f, 1f, "--compat", "ollama")]
    [InlineData(0.95f, 0.05f, 1f, "--compat", "llama.cpp")]
    public void EachPresetHasItsDefaults(float topP, float minP, float repeatPenalty, params string[] args)
    {
        var s = Create(args);
        Assert.Equal((0.8f, 40, topP, minP, 1f), (s.Temperature, s.TopK, s.TopP, s.MinP, s.TypicalP));
        Assert.Equal((repeatPenalty, 64, 0f, 0f), (s.RepeatPenalty, s.RepeatLastN, s.PresencePenalty, s.FrequencyPenalty));
        Assert.Equal((0, 5f, 0.1f, -1L, -1), (s.Mirostat, s.MirostatTau, s.MirostatEta, s.Seed, s.MaxTokens));
    }

    [Theory]
    [InlineData("none", 0.75f, 0.2f, 0.3f)]
    [InlineData("ollama", 0.75f, 0.2f, 0.3f)]
    [InlineData("llama.cpp", 1f, 0f, 0f)] // does not read typ_p, penalty_present and penalty_freq
    public void ValuesOfTheGgufFileReplaceTheDefaults(string compat, float typicalP, float presence, float frequency)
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
    public void InvalidGgufValuesAreIgnored()
    {
        Assert.Equal(0.8f, Create([], new() { ["general.sampling.temp"] = 1e39 }).Temperature); // too large for a float
        Assert.Equal(1.1f, Create([], new() { ["general.sampling.penalty_repeat"] = 0f }).RepeatPenalty);
    }

    // In llama.cpp, a negative window in the file is no window. In Ollama, it is the complete context.
    [Theory]
    [InlineData("none", -1)]
    [InlineData("ollama", -1)]
    [InlineData("llama.cpp", 0)]
    public void ANegativeWindowInTheGgufFileDependsOnTheTool(string compat, int expected) =>
        Assert.Equal(expected, Create(["--compat", compat], new() { ["general.sampling.penalty_last_n"] = -1 }).RepeatLastN);

    [Theory]
    [InlineData("none")]
    [InlineData("ollama")]
    [InlineData("llama.cpp")]
    public void PriorityIsOptionThenModelfileThenGgufFileThenDefault(string compat)
    {
        Dictionary<string, object> gguf = new() { ["general.sampling.top_k"] = 30 };
        Dictionary<string, List<string>> modelfile = new() { ["top_k"] = ["20"] };
        Assert.Equal(40, Create(["--compat", compat]).TopK);
        Assert.Equal(30, Create(["--compat", compat], gguf).TopK);
        Assert.Equal(20, Create(["--compat", compat], gguf, modelfile).TopK);
        Assert.Equal(10, Create(["--compat", compat, "--top-k", "10"], gguf, modelfile).TopK);
    }

    [Fact]
    public void AnOptionCanRepeatADefaultOfTeddLlm()
    {
        Assert.Equal(0.95f, Create(["--compat", "ollama", "--top-p", "0.95"]).TopP);
        Assert.Equal(0.95f, Create(["--top-p", "0.95", "--compat", "ollama"]).TopP);
    }

    [Fact]
    public void StopSequencesOfAllSourcesApplyTogether()
    {
        Assert.Equal(["one", "two", "three", "four"], Create(["-r", "three", "-r", "four"], null, new() { ["stop"] = ["one", "two"] }).StopSequences);
    }

    [Theory]
    [InlineData("none")]
    [InlineData("ollama")]
    public void EveryValueOfTheModelfileReplacesTheDefault(string compat)
    {
        var modelfile = ModelfileParser.Parse("""
            PARAMETER num_predict 7
            PARAMETER seed 3
            PARAMETER temperature 0.5
            PARAMETER top_k 5
            PARAMETER top_p 0.6
            PARAMETER min_p 0.07
            PARAMETER typical_p 0.8
            PARAMETER repeat_penalty 1.3
            PARAMETER repeat_last_n 9
            PARAMETER presence_penalty 0.1
            PARAMETER frequency_penalty 0.2
            PARAMETER mirostat 2
            PARAMETER mirostat_tau 4
            PARAMETER mirostat_eta 0.3
            PARAMETER stop one
            PARAMETER stop two
            """);
        var expected = new SamplingParams
        {
            MaxTokens = 7, Seed = 3, Temperature = 0.5f, TopK = 5, TopP = 0.6f, MinP = 0.07f, TypicalP = 0.8f, RepeatPenalty = 1.3f, RepeatLastN = 9,
            PresencePenalty = 0.1f, FrequencyPenalty = 0.2f, Mirostat = 2, MirostatTau = 4f, MirostatEta = 0.3f, StopSequences = ["one", "two"]
        };
        Assert.Equal(JsonSerializer.Serialize(expected), JsonSerializer.Serialize(Create(["--compat", compat], null, modelfile.Parameters)));
    }

    [Theory]
    [InlineData("none")]
    [InlineData("ollama")]
    public void EverySamplingOptionHasPriority(string compat)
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
        Assert.Equal(expected, JsonSerializer.Serialize(Create(["--compat", compat, .. args], new() { ["general.sampling.temp"] = 0.9f }, new() { ["top_k"] = ["20"], ["num_predict"] = ["8"] })));
    }

    // The model "layered" has top_k 12 and min_p 0.05 in its Modelfile, and temperature 1 in its GGUF file. The options replace min_p and set the seed and the limit. The other values are defaults.
    private static string[] Layered(string compat) => ["--compat", compat, "--min-p", "0.3", "-s", $"{Seed}", "-n", $"{Tokens}"];
    private static SamplingValue[] Expected(string compat) => compat == "none" ? Values(1, 12, 0.3, 0.95, 1.1) : Values(1, 12, 0.3, 0.9, 1.0);

    // For each field, the value of a source that must not win, or of the other preset.
    private static SamplingValue[] Wrong(string compat) => compat == "none" ? Values(0.8, 40, 0.05, 0.9, 1.0) : Values(0.8, 40, 0.05, 0.95, 1.1);

    // Without other sources: the temperature of the GGUF file and the defaults of Tedd.LLM.
    private static readonly SamplingValue[] TeddLlm = Values(1, 40, 0.05, 0.95, 1.1);

    // The Modelfile of the model "complete" sets all of these values.
    private static readonly SamplingValue[] Complete = [.. Values(0.4, 10, 0.1, 0.8, 1.2), ("seed", "-s", 3), ("limit", "-n", Tokens)];

    private static SamplingValue[] Values(double temperature, double topK, double minP, double topP, double repeatPenalty) =>
        [("temperature", "--temp", temperature), ("top_k", "--top-k", topK), ("min_p", "--min-p", minP), ("top_p", "--top-p", topP), ("repeat_penalty", "--repeat-penalty", repeatPenalty)];

    private const string Prompt = "abc";
    private const int Tokens = 90;
    private const int Seed = 14; // with this seed, and with that of "complete", each value changes the text of every command

    private static readonly string[] Endpoints = ["/api/generate", "/api/chat", "/v1/chat/completions", "/v1/completions", "/completion", "/infill"];
    internal static readonly string[] Engine = ["-c", "128", "-ngl", "0", "-t", "2", "-ctk", "f32"];

    [Theory]
    [InlineData("none")]
    [InlineData("ollama")]
    public Task ServerUsesAllSourcesInEveryEndpoint(string compat) => WithServersAsync([[], Layered(compat), ["--compat", compat]], async (path, servers) =>
    {
        foreach (var endpoint in Endpoints)
        {
            Task<string> PlainAsync(SamplingValue[] values) => PostAsync(servers[0], endpoint, path, values);
            var text = await CheckAsync(endpoint, Expected(compat), Wrong(compat), PlainAsync, () => PostAsync(servers[1], endpoint, "layered", null));

            // The next model does not get the values of this Modelfile.
            Assert.Equal(await PlainAsync([.. Expected(compat).Where(v => v.Field != "top_k")]), await PostAsync(servers[1], endpoint, path, null));

            // A field of the request has priority over the option.
            var withField = await PostAsync(servers[1], endpoint, "layered", [("min_p", "", 0)]);
            Assert.NotEqual(text, withField);
            Assert.Equal(await PlainAsync([.. Expected(compat).Where(v => v.Field != "min_p"), ("min_p", "", 0)]), withField);

            await CheckAsync(endpoint, Complete, TeddLlm, PlainAsync, () => PostAsync(servers[2], endpoint, "complete", null));
        }
    });

    private static readonly SamplingValue[] ServerOptions =
    [
        ("typical_p", "--typical", 0.5), ("repeat_last_n", "--repeat-last-n", 1), ("presence_penalty", "--presence-penalty", 1.5), ("frequency_penalty", "--frequency-penalty", 1),
        ("mirostat", "--mirostat", 2), ("mirostat_tau", "--mirostat-ent", 3), ("mirostat_eta", "--mirostat-lr", 0.9)
    ];

    private static readonly SamplingValue[] Typical =
        [("repeat_penalty", "", 1.5), ("mirostat", "", 0), ("typical_p", "", 0.8), ("repeat_last_n", "", 20), ("presence_penalty", "", 0.3), ("frequency_penalty", "", 0.2)];
    private static readonly SamplingValue[] Mirostat = [("repeat_penalty", "", 1), ("mirostat", "", 2), ("mirostat_tau", "", 4), ("mirostat_eta", "", 0.3)];

    [Theory]
    [InlineData("none")]
    [InlineData("llama.cpp")]
    public Task ARequestReplacesEverySamplingOptionOfTheServer(string compat) => WithServersAsync(
        [["--compat", compat], ["--compat", compat, .. ServerOptions.SelectMany(ToOption)]], async (path, servers) =>
    {
        foreach (var endpoint in Endpoints)
        {
            // The first server has no options. It gets the values of the options that the request does not replace as fields.
            async Task<string> CheckRequestAsync(SamplingValue[] fields)
            {
                var text = await PostAsync(servers[1], endpoint, path, fields);
                Assert.Equal(await PostAsync(servers[0], endpoint, path, [.. fields, .. ServerOptions.Where(o => fields.All(f => f.Field != o.Field))]), text);
                return text;
            }

            foreach (var fields in new[] { Typical, Mirostat })
            {
                var text = await CheckRequestAsync(fields);
                foreach (var field in fields.Where(f => ServerOptions.Any(o => o.Field == f.Field && o.Value != f.Value)))
                    Assert.True(text != await CheckRequestAsync([.. fields.Where(f => f != field)]), $"{endpoint}: the text does not depend on {field.Field}.");
            }
        }
    });

    // The grammar permits only one text, with one token for each letter. Thus the end of the text shows the active limit and stop sequences.
    [Fact]
    public Task LimitAndStopSequencesComeFromAllSources() => WithServersAsync([["--grammar", Letters, "-r", "f"], ["--grammar", Letters, "-n", "3"]], async (path, servers) =>
    {
        new ModelStore().CreateFromModelfile("ends", ModelfileParser.Parse($"FROM {path}\nPARAMETER stop d"));
        new ModelStore().CreateFromModelfile("limited", ModelfileParser.Parse($"FROM {path}\nPARAMETER num_predict 2"));
        foreach (var endpoint in Endpoints)
        {
            Assert.Equal("abcde", await PostAsync(servers[0], endpoint, path, null));
            Assert.Equal("abc", await PostAsync(servers[0], endpoint, "ends", null));
            Assert.Equal("ab", await PostAsync(servers[0], endpoint, "limited", null));
            Assert.Equal("abc", await PostAsync(servers[1], endpoint, "limited", null));
            Assert.Equal("abcd", await PostAsync(servers[1], endpoint, "limited", [("limit", "", 4)]));

            // A negative limit replaces the limit of the Modelfile, but not that of the option.
            foreach (var none in new[] { -1, -2 })
            {
                Assert.Equal("abcde", await PostAsync(servers[0], endpoint, "limited", [("limit", "", none)]));
                Assert.Equal("abc", await PostAsync(servers[1], endpoint, "limited", [("limit", "", none)]));
            }
            Assert.Equal("", await PostAsync(servers[1], endpoint, "limited", [("limit", "", 0)]));
            if (endpoint.StartsWith("/v1/", StringComparison.Ordinal))
            {
                // As in llama-server, these two fields have priority over max_tokens, and null is the same as no field.
                foreach (var field in new[] { "max_completion_tokens", "n_predict" })
                {
                    Assert.Equal("abcd", await PostAsync(servers[1], endpoint, "limited", null, (field, 4), ("max_tokens", 5)));
                    Assert.Equal("abcde", await PostAsync(servers[1], endpoint, "limited", null, (field, null), ("max_tokens", 5)));
                }
                Assert.Equal("abc", await PostAsync(servers[1], endpoint, "limited", null, ("max_tokens", null)));
                Assert.Equal("abcd", await PostAsync(servers[1], endpoint, "limited", null, ("n_predict", 4), ("max_completion_tokens", 5)));
            }

            // A stop sequence in the request does not replace those of the other sources.
            Assert.Equal("a", await PostAsync(servers[0], endpoint, "ends", null, ("stop", new[] { "h", "b" })));
            Assert.Equal("abc", await PostAsync(servers[0], endpoint, "ends", null, ("stop", "h")));
            Assert.Equal("abcde", await PostAsync(servers[0], endpoint, path, null, ("stop", "h")));
        }

        foreach (var (model, text) in new[] { (path, "abcdefgh"), ("ends", "abc"), ("limited", "ab") })
        {
            string[] common = ["--raw", "--grammar", Letters, .. Engine];
            Assert.Equal(text, (await DispatchAsync([], ["run", model, Prompt, .. common])).Trim());
            Assert.Equal(text, (await DispatchAsync([], ["-m", model, "-p", Prompt, "--no-display-prompt", "--quiet", .. common])).Trim());
        }
    });

    private const string Letters = "root ::= \"abcdefgh\"";

    // Clients in languages without integers write 5 as 5.0 or 5e0.
    [Fact]
    public Task AnIntegerFieldCanHaveAnyFormOfANumber() => WithServersAsync([["--grammar", Letters], []], async (path, servers) =>
    {
        static JsonElement Number(string text) => JsonDocument.Parse(text).RootElement;
        new ModelStore().CreateFromModelfile("limited", ModelfileParser.Parse($"FROM {path}\nPARAMETER num_predict 2"));
        foreach (var endpoint in Endpoints)
        {
            var field = endpoint.StartsWith("/api/", StringComparison.Ordinal) ? "options" : endpoint.StartsWith("/v1/", StringComparison.Ordinal) ? "max_tokens" : "n_predict";
            object Limit(string text) => field == "options" ? new { num_predict = Number(text) } : Number(text);
            foreach (var (text, expected) in new[] { ("5", "abcde"), ("5.0", "abcde"), ("5.7", "abcde"), ("0.5e1", "abcde"), ("1e300", "abcdefgh"), ("-1.0", "abcdefgh"), ("99999999999", "abcdefgh") })
                Assert.True(expected == await PostAsync(servers[0], endpoint, "limited", null, (field, Limit(text))), $"{endpoint}: {text}");

            // The window of the penalty: the complete context for a negative number.
            Task<string> WindowAsync(double window) => PostAsync(servers[1], endpoint, path, [("repeat_penalty", "", 1.5), ("repeat_last_n", "", window)]);
            var complete = await WindowAsync(128); // the context of the server
            Assert.Equal(complete, await WindowAsync(-1));
            Assert.Equal(complete, await WindowAsync(1e300));
            Assert.NotEqual(complete, await WindowAsync(0));
        }

        // /api/create stores the text of a Modelfile.
        using var created = await servers[0].PostAsJsonAsync("/api/create", new { model = "made", from = "limited", parameters = new { num_predict = Number("3.0"), temperature = Number("0.5") }, stream = false });
        created.EnsureSuccessStatusCode();
        var parameters = new ModelStore().Resolve("made").Parameters;
        Assert.Equal(("3", "0.5"), (parameters["num_predict"].Single(), parameters["temperature"].Single()));

        // A timer cannot have this length.
        foreach (var keepAlive in new object[] { Number("1e300"), "1e300", "99999999999h", -1 }) await PostAsync(servers[0], "/api/generate", path, null, ("keep_alive", keepAlive));
    });

    // The tiny model has only letters and a space, thus the text shows which grammar is active. For any JSON it has no valid token, and the sampler then takes the most probable one.
    [Theory]
    [InlineData("none")]
    [InlineData("llama.cpp")]
    public Task ARequestReplacesTheOutputFormatOfTheServer(string compat) => WithServersAsync(
        [["--compat", compat, "--grammar", "root ::= \"option\""], ["--compat", compat, "-j", "{\"type\":\"null\"}"], ["--compat", compat, "--format", "json"]], async (path, servers) =>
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

    [Theory]
    [InlineData("none")]
    [InlineData("ollama")]
    public Task RunUsesAllSources(string compat) => WithModelsAsync(async path =>
    {
        Task<string> RunAsync(string model, params string[] options) => DispatchAsync([], ["run", model, Prompt, "--raw", .. Engine, .. options]);
        await CheckAsync("run", Expected(compat), Wrong(compat), values => RunAsync(path, ToOptions(values)), () => RunAsync("layered", Layered(compat)));
        await CheckAsync("run", Complete, TeddLlm, values => RunAsync(path, ToOptions(values)), () => RunAsync("complete", "--compat", compat));
    });

    [Theory]
    [InlineData("none")]
    [InlineData("ollama")]
    public Task LlamaCliModeUsesAllSources(string compat) => WithModelsAsync(async path =>
    {
        string[] common = ["--raw", "--no-display-prompt", "--quiet", .. Engine];
        Task<string> CompleteAsync(string model, params string[] options) => DispatchAsync([], ["-m", model, "-p", Prompt, .. common, .. options]);
        var text = await CheckAsync("-m", Expected(compat), Wrong(compat), values => CompleteAsync(path, ToOptions(values)), () => CompleteAsync("layered", Layered(compat)));
        Assert.Contains("\n> " + text, await DispatchAsync([Prompt, "/exit"], ["-m", "layered", "-i", .. common, .. Layered(compat)]));
        await CheckAsync("-m", Complete, TeddLlm, values => CompleteAsync(path, ToOptions(values)), () => CompleteAsync("complete", "--compat", compat));
    });

    [Fact]
    public Task RunUsesTheEngineParametersOfTheModelfile() => WithModelsAsync(async path =>
    {
        new ModelStore().CreateFromModelfile("short", ModelfileParser.Parse($"FROM {path}\nPARAMETER num_ctx 64\nPARAMETER num_thread 3\nPARAMETER num_gpu 0"));
        string[] common = [Prompt, "--raw", "-s", $"{Seed}", "--grammar", "root ::= [a-z]{100}"];
        var (at64, at128) = (await DispatchAsync([], ["run", path, .. common, "-ngl", "0", "-t", "3", "-c", "64"]), await DispatchAsync([], ["run", path, .. common, "-ngl", "0", "-t", "3", "-c", "128"]));
        Assert.NotEqual(at64, at128);
        Assert.Equal(at64, await DispatchAsync([], ["run", "short", .. common]));
        Assert.Equal(at128, await DispatchAsync([], ["run", "short", .. common, "-c", "128"]));

        var stderr = Console.Error;
        using var messages = new StringWriter();
        Console.SetError(messages);
        try
        {
            await DispatchAsync([], ["run", "short", .. common, "--verbose"]);
        }
        finally
        {
            Console.SetError(stderr);
        }
        Assert.Contains("[CPU (3d/", messages.ToString());
    });

    [Fact]
    public Task SetChangesTheCurrentChat() => WithModelsAsync(async path =>
    {
        string[] common = ["--raw", "-s", $"{Seed}", "-n", $"{Tokens}", .. Engine];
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

    // /load takes the values of the new model and keeps those of /set, which replace the options.
    [Theory]
    [InlineData("none")]
    [InlineData("ollama")]
    public Task LoadInAChatUsesTheValuesOfTheNewModel(string compat) => WithModelsAsync(async path =>
    {
        new ModelStore().CreateFromModelfile("other", ModelfileParser.Parse($"FROM {path}\nPARAMETER top_k 2\nPARAMETER temperature 0.5"));
        string[] common = ["--raw", .. Engine, .. Layered(compat)], otherMinP = [.. common, "--min-p", "0.4"];
        var expected = await DispatchAsync([], ["run", "layered", Prompt, .. common]);
        Assert.NotEqual(expected, await DispatchAsync([], ["run", "layered", Prompt, .. otherMinP]));
        Assert.Contains(">>> " + expected, await DispatchAsync(["/set parameter min_p 0.3", "/load layered", Prompt, "/bye"], ["run", "other", .. otherMinP]));
    });

    /// <summary>Compare the text of a command that gets its values from several sources with the text for the same values given directly. Returns this text.</summary>
    private static async Task<string> CheckAsync(string name, SamplingValue[] expected, SamplingValue[] wrong, Func<SamplingValue[], Task<string>> plain, Func<Task<string>> command)
    {
        var text = await plain(expected);
        Assert.True(text == await command(), $"{name}: the sources give other text than the same values.");

        // The text shows each of the values, thus equal text is a proof.
        foreach (var value in wrong)
            Assert.True(text != await plain([.. expected.Where(v => v.Field != value.Field), value]), $"{name}: the text does not depend on {value.Field}.");

        Assert.True(await plain(TeddLlm) == await plain([]), $"{name}: the values without other sources changed.");
        return text;
    }

    private static string[] ToOptions(SamplingValue[] values) => ["-s", $"{Seed}", "-n", $"{Tokens}", .. values.SelectMany(ToOption)];
    private static string[] ToOption(SamplingValue value) => [value.Option, FormattableString.Invariant($"{value.Value}")];

    internal static async Task WithModelsAsync(Func<string, Task> test)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        var models = Environment.GetEnvironmentVariable("OLLAMA_MODELS");
        Environment.SetEnvironmentVariable("OLLAMA_MODELS", Path.Combine(dir, "models"));
        try
        {
            var path = Path.Combine(dir, "tiny.gguf");
            TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(path, ("temp", 1f), ("penalty_last_n", 1e10f)); // a window that is larger than the context
            new ModelStore().CreateFromModelfile("layered", ModelfileParser.Parse($"FROM {path}\nPARAMETER top_k 12\nPARAMETER min_p 0.05"));
            var parameters = Complete.Select(v => FormattableString.Invariant($"\nPARAMETER {(v.Field == "limit" ? "num_predict" : v.Field)} {v.Value}"));
            new ModelStore().CreateFromModelfile("complete", ModelfileParser.Parse($"FROM {path}{string.Concat(parameters)}"));
            await test(path);
        }
        finally
        {
            Environment.SetEnvironmentVariable("OLLAMA_MODELS", models);
            TeddLlmCliTests.CleanupTempDir(dir);
        }
    }

    internal static Task WithServersAsync(string[][] options, Func<string, HttpClient[], Task> test) => WithModelsAsync(async path =>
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
            server = Program.DispatchAsync(["serve", "--host", "127.0.0.1", "--port", "0", "-tb", "2", .. Engine, .. options], "tedd-llm", stop);
        }
        finally
        {
            Console.SetError(stderr);
        }
        if (server.IsCompleted) server.GetAwaiter().GetResult(); // shows why the server did not start
        var address = output.ToString().Split("listening on ", 2)[1].Split('\n', 2)[0].Trim();
        return (new HttpClient(new HttpClientHandler { UseProxy = false }) { BaseAddress = new Uri(address) }, server);
    }

    /// <summary>Send a request with a seed, a limit and <paramref name="values"/>, or without sampling fields if <paramref name="values"/> is null.</summary>
    private static async Task<string> PostAsync(HttpClient http, string endpoint, string model, SamplingValue[] values, params (string Field, object Value)[] more)
    {
        var isOllama = endpoint.StartsWith("/api/", StringComparison.Ordinal);
        var body = new Dictionary<string, object> { ["model"] = model, ["stream"] = false, [endpoint == "/infill" ? "input_prefix" : "prompt"] = Prompt, ["messages"] = new[] { new { role = "user", content = Prompt } } };
        void SetSampling(string field, object value)
        {
            var fields = isOllama ? (Dictionary<string, object>)(body.TryGetValue("options", out var options) ? options : body["options"] = new Dictionary<string, object>()) : body;
            fields[field != "limit" ? field : isOllama ? "num_predict" : endpoint.StartsWith("/v1/", StringComparison.Ordinal) ? "max_tokens" : "n_predict"] = value;
        }

        if (values != null)
            foreach (var (field, _, value) in new SamplingValue[] { ("seed", "", Seed), ("limit", "", Tokens) }.Concat(values)) SetSampling(field, value);
        foreach (var (field, value) in more)
            if (field == "stop") SetSampling(field, value);
            else body[field] = value;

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

    internal static async Task<string> DispatchAsync(string[] input, string[] args)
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
        return new SamplingPreset(opts.KvCache.Compatibility, opts.SamplingArguments).CreateFor(gguf ?? [], modelfile ?? []);
    }
}
