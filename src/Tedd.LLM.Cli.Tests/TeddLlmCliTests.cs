// Purpose: deterministic unit and HTTP integration tests verifying Tedd.LLM.Cli as a drop-in replacement for Ollama and llama.cpp.
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Cli.Server;
using Tedd.LLM.Cli.Templates;
using Tedd.LLM.Gguf;
using Tedd.LLM.Grammar;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

public sealed class TeddLlmCliTests
{
    [Fact]
    public void TheProgramShowsTheVersionOfTheBuild() =>
        Assert.StartsWith(typeof(ApiServer).Assembly.GetName().Version.ToString(3), ApiServer.ServerVersion);

    [Fact]
    public void ModelfileParserHandlesDirectivesMultilineBlocksAndParameters()
    {
        const string text = """"
            # Sample Modelfile
            FROM "/models/demo.gguf"
            SYSTEM """You are a concise assistant.
            Always be accurate."""
            TEMPLATE """{{ if .System }}SYS:{{ .System }}\n{{ end }}USR:{{ .Prompt }}\nAST:"""
            PARAMETER temperature 0.35
            PARAMETER top_k 20
            PARAMETER top_p 0.85
            PARAMETER min_p 0.02
            PARAMETER num_ctx 2048
            PARAMETER num_predict 128
            PARAMETER stop "END"
            PARAMETER stop "<|im_end|>"
            MESSAGE user "Hi"
            MESSAGE assistant "Hello!"
            LICENSE "Apache-2.0"
            """";

        var mf = ModelfileParser.Parse(text);
        Assert.Equal("/models/demo.gguf", mf.From);
        Assert.Contains("Always be accurate.", mf.System);
        Assert.Contains("{{ .Prompt }}", mf.Template);
        Assert.Equal("Apache-2.0", mf.License);
        Assert.Equal(2, mf.Messages.Count);
        Assert.Equal("user", mf.Messages[0].Role);
        Assert.Equal("Hello!", mf.Messages[1].Content);

        var sp = new SamplingParams();
        ParsedModelfile.ApplySampling(mf.Parameters, sp);
        Assert.Equal(0.35f, sp.Temperature, precision: 4);
        Assert.Equal(20, sp.TopK);
        Assert.Equal(0.85f, sp.TopP, precision: 4);
        Assert.Equal(0.02f, sp.MinP, precision: 4);
        Assert.Equal(128, sp.MaxTokens);
        Assert.Equal(["2048"], mf.Parameters["num_ctx"]);
        Assert.Contains("END", sp.StopSequences);
        Assert.Contains("<|im_end|>", sp.StopSequences);
    }

    [Fact]
    public void StopSequenceDetectorHoldsBackSplitSequencesWithoutLeaking()
    {
        var det = new StopSequenceDetector(["User:", "\nEND"]);

        Assert.Equal("Hello ", det.Push("Hello Us"));
        Assert.False(det.IsStopped);

        // False alarm: "Us" + "eful" does not match "User:", so it flushes cleanly.
        Assert.Equal("Useful ", det.Push("eful Us"));
        Assert.False(det.IsStopped);

        // Now complete "User:" across boundary.
        Assert.Equal(string.Empty, det.Push("er: trailing"));
        Assert.True(det.IsStopped);
        Assert.Equal("User:", det.MatchedStop);
        Assert.Equal(string.Empty, det.Flush());
    }

    [Fact]
    public void JsonSchemaToGbnfEnforcesStructuredObjectSchema()
    {
        const string schema = """
            {
              "type": "object",
              "properties": {
                "ok": { "type": "boolean" },
                "status": { "enum": ["ready", "busy"] },
                "count": { "type": "integer" }
              },
              "required": ["ok", "status"]
            }
            """;

        var gbnf = JsonSchemaToGbnf.Convert(schema);
        var grammar = GbnfGrammar.Parse(gbnf);

        Assert.True(AcceptsFull(grammar, """{"ok":true,"status":"ready"}"""));
        Assert.True(AcceptsFull(grammar, """{"ok": false, "status": "busy", "count": 42}"""));
        Assert.False(AcceptsFull(grammar, """{"ok":true,"status":"unknown"}"""));
        Assert.False(AcceptsFull(grammar, """{"ok":"not-a-bool","status":"ready"}"""));

        // Built-in generic JSON grammar accepts arbitrary valid JSON objects & arrays.
        var generic = GbnfGrammar.Parse(JsonSchemaToGbnf.GenericJsonGrammar);
        Assert.True(AcceptsFull(generic, """{"a":[1,2,true,null,"x"]}"""));
        Assert.False(AcceptsFull(generic, """not json"""));
    }

    [Fact]
    public void TokenSamplerSupportsDeterministicSeededAndPenalizedSampling()
    {
        var tempDir = CreateTempDir();
        try
        {
            var ggufPath = Path.Combine(tempDir, "tiny.gguf");
            WriteSyntheticTinyLlamaGguf(ggufPath);
            using var weights = LlmWeights.Load(ggufPath);
            var vocab = weights.Params.VocabSize;

            var logits = new float[vocab];
            for (var i = 0; i < vocab; i++) logits[i] = (i % 7) * 0.25f;
            logits[10] = 3.0f;
            logits[11] = 2.8f;
            logits[12] = 2.6f;

            // Greedy path always picks argmax = 10.
            var greedy = new TokenSampler(weights.Tokenizer, new SamplingParams { Temperature = 0f });
            Assert.Equal(10, greedy.Sample(logits));

            // Repeat penalty suppresses repeated token 10 under greedy sampling.
            var penalized = new TokenSampler(weights.Tokenizer, new SamplingParams { Temperature = 0f, RepeatPenalty = 2.0f, RepeatLastN = 8 });
            Assert.Equal(10, penalized.Sample(logits));
            Assert.Equal(11, penalized.Sample(logits));

            // Identical seeds produce identical stochastic streams.
            var s1 = new TokenSampler(weights.Tokenizer, new SamplingParams { Temperature = 0.9f, TopK = 10, TopP = 0.95f, MinP = 0.01f, Seed = 12345, RepeatPenalty = 1.0f });
            var s2 = new TokenSampler(weights.Tokenizer, new SamplingParams { Temperature = 0.9f, TopK = 10, TopP = 0.95f, MinP = 0.01f, Seed = 12345, RepeatPenalty = 1.0f });
            for (var step = 0; step < 16; step++)
                Assert.Equal(s1.Sample(logits), s2.Sample(logits));

            // Mirostat v2 produces valid token IDs.
            var miro = new TokenSampler(weights.Tokenizer, new SamplingParams { Temperature = 0.8f, Mirostat = 2, Seed = 7 });
            var mTok = miro.Sample(logits);
            Assert.InRange(mTok, 0, vocab - 1);
        }
        finally
        {
            CleanupTempDir(tempDir);
        }
    }

    [Fact]
    public void ChatTemplateEngineFormatsArchitecturesAndSplitsThinking()
    {
        var tempDir = CreateTempDir();
        try
        {
            var ggufPath = Path.Combine(tempDir, "tiny.gguf");
            WriteSyntheticTinyLlamaGguf(ggufPath);
            using var weights = LlmWeights.Load(ggufPath);

            var msgs = new List<ChatMessage> { new("user", "Hello") };

            var chatMl = ChatTemplateEngine.FormatChat(weights, msgs, systemPrompt: "Be brief", templateOverride: "chatml");
            Assert.Contains("<|im_start|>system\nBe brief<|im_end|>", chatMl);
            Assert.Contains("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n", chatMl);

            var llama3 = ChatTemplateEngine.FormatChat(weights, msgs, systemPrompt: "Be brief", templateOverride: "llama3");
            Assert.Contains("<|start_header_id|>system<|end_header_id|>\n\nBe brief<|eot_id|>", llama3);
            Assert.Contains("<|start_header_id|>assistant<|end_header_id|>\n\n", llama3);

            var gemma4 = ChatTemplateEngine.FormatChat(weights, msgs, templateOverride: "gemma4");
            Assert.Contains("<|turn>user\nHello<turn|>\n<|turn>model\n", gemma4);

            var goCustom = ChatTemplateEngine.FormatChat(weights, msgs, systemPrompt: "S", customTemplate: "{{ if .System }}[{{ .System }}] {{ end }}Q:{{ .Prompt }} A:");
            Assert.Equal("[S] Q:Hello A:", goCustom);

            var (thinking, content) = ChatTemplateEngine.SplitThinking("<think>step 1\nstep 2</think>\nFinal answer");
            Assert.Equal("step 1\nstep 2", thinking);
            Assert.Equal("Final answer", content);
        }
        finally
        {
            CleanupTempDir(tempDir);
        }
    }

    [Theory]
    [InlineData("-fa", "off")]
    [InlineData("--flash-attn", "auto")]
    [InlineData("-co", "on")]
    [InlineData("--color", "off")]
    public void ValueOfALlamaCppSwitchIsNotThePrompt(string option, string value)
    {
        Assert.True(string.IsNullOrEmpty(LlamaCliOptions.Parse([option, value]).Prompt));
        Assert.Equal("Hello", LlamaCliOptions.Parse([option, value, "Hello"]).Prompt);
        Assert.Equal("Hello", LlamaCliOptions.Parse([$"{option}={value}", "Hello"]).Prompt);
        Assert.Equal("Hello", LlamaCliOptions.Parse([option, "Hello"]).Prompt); // older llama.cpp versions: no value
    }

    [Fact]
    public void CliOptionsParseLlamaFlagsAndOllamaHosts()
    {
        var opts = LlamaCliOptions.Parse([
            "-m", "model.gguf",
            "-p", "Hello\\nworld",
            "-n", "64",
            "-c", "2048",
            "-t", "6",
            "-tb", "12",
            "-ngl", "all",
            "--temp=0.4",
            "--top-k", "30",
            "--top-p", "0.9",
            "--min-p", "0.05",
            "--repeat-penalty", "1.15",
            "-s", "99",
            "-r", "STOP\\n",
            "-cnv",
            "--port", "8081",
            "--host", "0.0.0.0"
        ]);

        var sampling = new SamplingParams();
        opts.SamplingArguments.ApplyTo(sampling);
        Assert.Equal("model.gguf", opts.Model);
        Assert.Equal("Hello\\nworld", opts.Prompt);
        Assert.Equal(64, sampling.MaxTokens);
        Assert.Equal(2048, opts.ContextSize);
        Assert.Equal(6, opts.Threads);
        Assert.Equal(12, opts.ThreadsBatch);
        Assert.Equal(-1, opts.GpuLayers);
        Assert.Equal(0.4f, sampling.Temperature, precision: 4);
        Assert.Equal(30, sampling.TopK);
        Assert.Equal(0.9f, sampling.TopP, precision: 4);
        Assert.Equal(0.05f, sampling.MinP, precision: 4);
        Assert.Equal(1.15f, sampling.RepeatPenalty, precision: 4);
        Assert.Equal(99, sampling.Seed);
        Assert.Contains("STOP\n", sampling.StopSequences);
        Assert.True(opts.Conversation);
        Assert.Equal(8081, opts.Port);
        Assert.Equal("0.0.0.0", opts.Host);

        Assert.Equal(("0.0.0.0", 11435), LlamaCliOptions.ParseHostPort(":11435", 11434));
        Assert.Equal(("127.0.0.1", 11436), LlamaCliOptions.ParseHostPort("http://127.0.0.1:11436/", 11434));
        Assert.Equal(("::1", 8080), LlamaCliOptions.ParseHostPort("[::1]:8080", 11434));
    }

    [Fact]
    public void ModelStoreReadsOciLayoutAndManagesLocalModelfileLifecycle()
    {
        var tempDir = CreateTempDir();
        try
        {
            var storeDir = Path.Combine(tempDir, "models");
            var ggufPath = Path.Combine(tempDir, "external.gguf");
            WriteSyntheticTinyLlamaGguf(ggufPath);

            var store = new ModelStore(storeDir, discoverOllamaStore: false);
            var mf = ModelfileParser.Parse($"FROM \"{ggufPath.Replace("\\", "/")}\"\nSYSTEM \"Test sys\"\nPARAMETER temperature 0.2\n");
            var created = store.CreateFromModelfile("demo-tiny", mf);
            Assert.Equal("demo-tiny:latest", created.Name);
            Assert.Equal("llama", created.Family);
            Assert.Equal("Test sys", created.SystemPrompt);

            Assert.Single(store.ListModels());
            Assert.True(store.CopyModel("demo-tiny", "demo-copy:v1"));
            Assert.Equal(2, store.ListModels().Count);

            // Deleting external-backed models must NOT delete the user's external .gguf file!
            Assert.True(store.DeleteModel("demo-tiny"));
            Assert.True(File.Exists(ggufPath));
            Assert.Single(store.ListModels());

            // Also verify reading standard Ollama OCI manifest + blobs/sha256-... format.
            var blobBytes = File.ReadAllBytes(ggufPath);
            var digest = "sha256:" + Convert.ToHexString(SHA256.HashData(blobBytes)).ToLowerInvariant();
            store.EnsureDirectories();
            File.WriteAllBytes(store.GetBlobPath(store.PrimaryRoot, digest), blobBytes);
            var ociManifest = JsonSerializer.Serialize(new
            {
                schemaVersion = 2,
                layers = new[]
                {
                    new { mediaType = "application/vnd.ollama.image.model", digest, size = blobBytes.LongLength }
                }
            });
            var pulled = store.SavePulledManifest("oci-tiny:1b", ociManifest);
            Assert.NotNull(pulled);
            Assert.Equal("oci-tiny:1b", pulled.Name);
            Assert.Equal(store.GetBlobPath(store.PrimaryRoot, digest), pulled.ModelPath);
        }
        finally
        {
            CleanupTempDir(tempDir);
        }
    }

    [Fact]
    public async Task UnifiedApiServerSupportsOllamaOpenAiAndLlamaServerEndpoints()
    {
        var tempDir = CreateTempDir();
        try
        {
            var storeDir = Path.Combine(tempDir, "models");
            var ggufPath = Path.Combine(tempDir, "tiny.gguf");
            WriteSyntheticTinyLlamaGguf(ggufPath);

            var store = new ModelStore(storeDir, discoverOllamaStore: false);
            using var manager = new ModelManager(store, defaultCtx: 128, defaultGpuLayers: 0, defaultThreads: 2, defaultBatchThreads: 2);
            await using var server = new ApiServer(manager, "127.0.0.1", 0);
            server.Start();

            using var handler = new HttpClientHandler { UseProxy = false };
            using var http = new HttpClient(handler) { BaseAddress = new Uri(server.BaseUrl) };

            // 1. Ollama root health + version + llama-server /health
            Assert.Equal("Ollama is running", await http.GetStringAsync("/"));
            using (var verDoc = JsonDocument.Parse(await http.GetStringAsync("/api/version")))
                Assert.Equal(ApiServer.ServerVersion, verDoc.RootElement.GetProperty("version").GetString());
            using (var hDoc = JsonDocument.Parse(await http.GetStringAsync("/health")))
                Assert.Equal("ok", hDoc.RootElement.GetProperty("status").GetString());

            // 2. POST /api/create
            var createBody = JsonSerializer.Serialize(new
            {
                model = "tiny-test",
                modelfile = $"FROM \"{ggufPath.Replace("\\", "/")}\"\nSYSTEM \"Be concise\"\n",
                stream = false
            });
            using (var createResp = await http.PostAsync("/api/create", new StringContent(createBody, Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.OK, createResp.StatusCode);
            }

            // 3. GET /api/tags & POST /api/show
            using (var tagsDoc = JsonDocument.Parse(await http.GetStringAsync("/api/tags")))
            {
                var models = tagsDoc.RootElement.GetProperty("models");
                Assert.Equal(1, models.GetArrayLength());
                Assert.Equal("tiny-test:latest", models[0].GetProperty("name").GetString());
            }

            using (var showResp = await http.PostAsync("/api/show", new StringContent("""{"model":"tiny-test"}""", Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.OK, showResp.StatusCode);
                using var showDoc = JsonDocument.Parse(await showResp.Content.ReadAsStringAsync());
                Assert.Equal("llama", showDoc.RootElement.GetProperty("details").GetProperty("family").GetString());
                Assert.Equal("Be concise", showDoc.RootElement.GetProperty("system").GetString());
            }

            // 4. POST /api/generate (non-streaming)
            var genReq = JsonSerializer.Serialize(new
            {
                model = "tiny-test",
                prompt = "ab",
                raw = true,
                stream = false,
                options = new { num_gpu = 0, num_predict = 5, temperature = 0.0, seed = 42 }
            });
            using (var genResp = await http.PostAsync("/api/generate", new StringContent(genReq, Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.OK, genResp.StatusCode);
                using var genDoc = JsonDocument.Parse(await genResp.Content.ReadAsStringAsync());
                Assert.True(genDoc.RootElement.GetProperty("done").GetBoolean());
                Assert.True(genDoc.RootElement.GetProperty("prompt_eval_count").GetInt32() > 0);
                Assert.InRange(genDoc.RootElement.GetProperty("eval_count").GetInt32(), 1, 5);
                Assert.True(genDoc.RootElement.GetProperty("total_duration").GetInt64() > 0);
            }

            // 5. GET /api/ps should now report tiny-test:latest loaded.
            using (var psDoc = JsonDocument.Parse(await http.GetStringAsync("/api/ps")))
            {
                var running = psDoc.RootElement.GetProperty("models");
                Assert.Equal(1, running.GetArrayLength());
                Assert.Equal("tiny-test:latest", running[0].GetProperty("name").GetString());
            }

            // 6. POST /api/generate (NDJSON streaming)
            var genStreamReq = JsonSerializer.Serialize(new
            {
                model = "tiny-test",
                prompt = "cd",
                raw = true,
                stream = true,
                options = new { num_gpu = 0, num_predict = 4, temperature = 0.0 }
            });
            using (var sResp = await http.PostAsync("/api/generate", new StringContent(genStreamReq, Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.OK, sResp.StatusCode);
                var lines = (await sResp.Content.ReadAsStringAsync())
                    .Split('\n', StringSplitOptions.RemoveEmptyEntries);
                Assert.True(lines.Length >= 2);
                using var last = JsonDocument.Parse(lines[^1]);
                Assert.True(last.RootElement.GetProperty("done").GetBoolean());
            }

            // 7. POST /api/chat (non-streaming)
            var chatReq = JsonSerializer.Serialize(new
            {
                model = "tiny-test",
                stream = false,
                messages = new[] { new { role = "user", content = "ab" } },
                options = new { num_gpu = 0, num_predict = 4, temperature = 0.0 }
            });
            using (var chatResp = await http.PostAsync("/api/chat", new StringContent(chatReq, Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.OK, chatResp.StatusCode);
                using var chatDoc = JsonDocument.Parse(await chatResp.Content.ReadAsStringAsync());
                Assert.Equal("assistant", chatDoc.RootElement.GetProperty("message").GetProperty("role").GetString());
                Assert.True(chatDoc.RootElement.GetProperty("done").GetBoolean());
            }

            // 8. OpenAI GET /v1/models & POST /v1/chat/completions (non-streaming & SSE streaming)
            using (var oaiModels = JsonDocument.Parse(await http.GetStringAsync("/v1/models")))
            {
                Assert.Equal("list", oaiModels.RootElement.GetProperty("object").GetString());
                Assert.Equal(1, oaiModels.RootElement.GetProperty("data").GetArrayLength());
            }

            var oaiReq = JsonSerializer.Serialize(new
            {
                model = "tiny-test",
                messages = new[] { new { role = "user", content = "ab" } },
                max_tokens = 4,
                temperature = 0.0,
                stream = false
            });
            using (var oaiResp = await http.PostAsync("/v1/chat/completions", new StringContent(oaiReq, Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.OK, oaiResp.StatusCode);
                using var oaiDoc = JsonDocument.Parse(await oaiResp.Content.ReadAsStringAsync());
                Assert.Equal("chat.completion", oaiDoc.RootElement.GetProperty("object").GetString());
                Assert.True(oaiDoc.RootElement.GetProperty("usage").GetProperty("total_tokens").GetInt32() > 0);
            }

            var oaiStreamReq = JsonSerializer.Serialize(new
            {
                model = "tiny-test",
                messages = new[] { new { role = "user", content = "ab" } },
                max_tokens = 3,
                temperature = 0.0,
                stream = true,
                stream_options = new { include_usage = true }
            });
            using (var oaiSResp = await http.PostAsync("/v1/chat/completions", new StringContent(oaiStreamReq, Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.OK, oaiSResp.StatusCode);
                var body = await oaiSResp.Content.ReadAsStringAsync();
                Assert.Contains("data: [DONE]", body);
                Assert.Contains("\"chat.completion.chunk\"", body);
            }

            // 9. llama-server /tokenize, /detokenize, /completion, /props, /slots
            using (var tokResp = await http.PostAsync("/tokenize", new StringContent("""{"model":"tiny-test","content":"ab"}""", Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.OK, tokResp.StatusCode);
                using var tokDoc = JsonDocument.Parse(await tokResp.Content.ReadAsStringAsync());
                var tokArr = tokDoc.RootElement.GetProperty("tokens").EnumerateArray().Select(e => e.GetInt32()).ToArray();
                Assert.NotEmpty(tokArr);

                var detokBody = JsonSerializer.Serialize(new { model = "tiny-test", tokens = tokArr });
                using var detokResp = await http.PostAsync("/detokenize", new StringContent(detokBody, Encoding.UTF8, "application/json"));
                using var detokDoc = JsonDocument.Parse(await detokResp.Content.ReadAsStringAsync());
                Assert.Equal("ab", detokDoc.RootElement.GetProperty("content").GetString());
            }

            var llamaCompReq = JsonSerializer.Serialize(new
            {
                model = "tiny-test",
                prompt = "ab",
                n_predict = 4,
                temperature = 0.0,
                stream = false
            });
            using (var lcResp = await http.PostAsync("/completion", new StringContent(llamaCompReq, Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.OK, lcResp.StatusCode);
                using var lcDoc = JsonDocument.Parse(await lcResp.Content.ReadAsStringAsync());
                Assert.True(lcDoc.RootElement.GetProperty("stop").GetBoolean());
                Assert.True(lcDoc.RootElement.GetProperty("timings").GetProperty("prompt_n").GetInt32() > 0);
            }

            using (var slots = JsonDocument.Parse(await http.GetStringAsync("/slots")))
            using (var props = JsonDocument.Parse(await http.GetStringAsync("/props")))
            {
                Assert.Equal(manager.DefaultParallel, slots.RootElement.GetArrayLength());
                Assert.Equal(manager.DefaultParallel, props.RootElement.GetProperty("total_slots").GetInt32());
                Assert.All(slots.RootElement.EnumerateArray(), s => Assert.False(s.GetProperty("is_processing").GetBoolean()));
            }

            // 10. DELETE /api/delete
            using (var delReq = new HttpRequestMessage(HttpMethod.Delete, "/api/delete")
            {
                Content = new StringContent("""{"model":"tiny-test"}""", Encoding.UTF8, "application/json")
            })
            using (var delResp = await http.SendAsync(delReq))
            {
                Assert.Equal(HttpStatusCode.OK, delResp.StatusCode);
            }

            using (var tagsAfter = JsonDocument.Parse(await http.GetStringAsync("/api/tags")))
                Assert.Equal(0, tagsAfter.RootElement.GetProperty("models").GetArrayLength());
        }
        finally
        {
            CleanupTempDir(tempDir);
        }
    }

    [Fact]
    public async Task ApiServerEnforcesOptionalBearerApiKey()
    {
        var tempDir = CreateTempDir();
        try
        {
            var store = new ModelStore(Path.Combine(tempDir, "models"), discoverOllamaStore: false);
            using var manager = new ModelManager(store);
            await using var server = new ApiServer(manager, "127.0.0.1", 0, apiKey: "secret-123");
            server.Start();

            using var handler = new HttpClientHandler { UseProxy = false };
            using var http = new HttpClient(handler) { BaseAddress = new Uri(server.BaseUrl) };
            // Health stays open; /v1/models requires Bearer token.
            Assert.Equal(HttpStatusCode.OK, (await http.GetAsync("/health")).StatusCode);
            Assert.Equal(HttpStatusCode.Unauthorized, (await http.GetAsync("/v1/models")).StatusCode);

            using var authed = new HttpRequestMessage(HttpMethod.Get, "/v1/models");
            authed.Headers.Authorization = new AuthenticationHeaderValue("Bearer", "secret-123");
            Assert.Equal(HttpStatusCode.OK, (await http.SendAsync(authed)).StatusCode);
        }
        finally
        {
            CleanupTempDir(tempDir);
        }
    }

    [Fact]
    public async Task CliDispatchSupportsLlamaCliCompletionAndBenchJson()
    {
        var tempDir = CreateTempDir();
        try
        {
            var ggufPath = Path.Combine(tempDir, "tiny.gguf");
            WriteSyntheticTinyLlamaGguf(ggufPath);

            Assert.Equal(0, await Program.DispatchAsync(["--version"], "tedd-llm", CancellationToken.None));
            Assert.Equal(0, await Program.DispatchAsync(["--help"], "tedd-llm", CancellationToken.None));

            // llama-cli drop-in invocation
            var rc = await Program.DispatchAsync(
                ["-m", ggufPath, "-p", "ab", "-n", "4", "--temp", "0", "-ngl", "0", "-t", "2", "--no-perf", "--quiet", "--no-display-prompt"],
                "llama-cli",
                CancellationToken.None);
            Assert.Equal(0, rc);

            // llama-bench drop-in invocation
            var benchRc = await Program.DispatchAsync(
                ["bench", "-m", ggufPath, "-p", "8", "-n", "4", "-r", "1", "-w", "0", "-ngl", "0", "-t", "2", "-c", "64", "-o", "json"],
                "tedd-llm",
                CancellationToken.None);
            Assert.Equal(0, benchRc);
        }
        finally
        {
            CleanupTempDir(tempDir);
        }
    }

    private static bool AcceptsFull(GbnfGrammar grammar, string text)
    {
        var state = grammar.CreateState();
        var bytes = Encoding.UTF8.GetBytes(text);
        if (!state.CanAcceptUtf8(bytes)) return false;
        state.AcceptUtf8(bytes);
        return state.CanTerminate;
    }

    internal static string CreateTempDir()
    {
        var dir = Path.Combine(AppContext.BaseDirectory, $"cli-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    internal static void CleanupTempDir(string dir)
    {
        try { if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true); } catch { }
    }

    /// <summary>Write a small model with random weights. <paramref name="sampling"/> adds general.sampling.* values.</summary>
    internal static void WriteSyntheticTinyLlamaGguf(string path, params (string Name, float Value)[] sampling)
    {
        const int vocab = 32, embd = 64, ff = 128, nLayers = 2, heads = 2, kvHeads = 1, headDim = 32;
        var tokens = new string[vocab];
        var types = new int[vocab];
        tokens[0] = "<unk>"; types[0] = 2;
        tokens[1] = "<|bos|>"; types[1] = 3;
        tokens[2] = "<|eos|>"; types[2] = 3;
        tokens[3] = " "; types[3] = 1;
        for (var i = 4; i < vocab; i++)
        {
            tokens[i] = ((char)('a' + (i - 4) % 26)).ToString();
            types[i] = 1;
        }

        var tensors = new List<(string Name, ulong[] Dims, float[] Data)>();
        var rng = new Random(42);
        void AddT(string name, params int[] dims)
        {
            var count = 1;
            var ul = new ulong[dims.Length];
            for (var i = 0; i < dims.Length; i++) { count *= dims[i]; ul[i] = (ulong)dims[i]; }
            var data = new float[count];
            var isNorm = name.EndsWith("_norm.weight", StringComparison.Ordinal);
            for (var i = 0; i < count; i++) data[i] = isNorm ? 1.0f : (float)((rng.NextDouble() - 0.5) * 0.2);
            tensors.Add((name, ul, data));
        }

        AddT("token_embd.weight", embd, vocab);
        AddT("output_norm.weight", embd);
        for (var il = 0; il < nLayers; il++)
        {
            AddT($"blk.{il}.attn_norm.weight", embd);
            AddT($"blk.{il}.attn_q.weight", embd, heads * headDim);
            AddT($"blk.{il}.attn_k.weight", embd, kvHeads * headDim);
            AddT($"blk.{il}.attn_v.weight", embd, kvHeads * headDim);
            AddT($"blk.{il}.attn_output.weight", heads * headDim, embd);
            AddT($"blk.{il}.ffn_norm.weight", embd);
            AddT($"blk.{il}.ffn_gate.weight", embd, ff);
            AddT($"blk.{il}.ffn_up.weight", embd, ff);
            AddT($"blk.{il}.ffn_down.weight", ff, embd);
        }

        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true);

        void WriteStr(string s) { var b = Encoding.UTF8.GetBytes(s); bw.Write((ulong)b.Length); bw.Write(b); }
        void KvStr(string k, string v) { WriteStr(k); bw.Write(8u); WriteStr(v); }
        void KvU32(string k, uint v) { WriteStr(k); bw.Write(4u); bw.Write(v); }
        void KvF32(string k, float v) { WriteStr(k); bw.Write(6u); bw.Write(v); }
        void KvBool(string k, bool v) { WriteStr(k); bw.Write(7u); bw.Write((byte)(v ? 1 : 0)); }

        bw.Write(0x46554747u);
        bw.Write(3u);
        bw.Write((ulong)tensors.Count);
        bw.Write((ulong)(18 + sampling.Length));

        KvStr("general.architecture", "llama");
        KvStr("general.name", "synthetic-tiny");
        KvU32("llama.block_count", nLayers);
        KvU32("llama.context_length", 128);
        KvU32("llama.embedding_length", embd);
        KvU32("llama.feed_forward_length", ff);
        KvU32("llama.attention.head_count", heads);
        KvU32("llama.attention.head_count_kv", kvHeads);
        KvF32("llama.rope.freq_base", 10000f);
        KvF32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
        KvStr("tokenizer.ggml.model", "gpt2");
        KvStr("tokenizer.ggml.pre", "smollm");
        KvU32("tokenizer.ggml.bos_token_id", 1);
        KvU32("tokenizer.ggml.eos_token_id", 2);
        KvU32("tokenizer.ggml.unknown_token_id", 0);
        KvBool("tokenizer.ggml.add_bos_token", true);
        foreach (var (name, value) in sampling) KvF32("general.sampling." + name, value);

        WriteStr("tokenizer.ggml.tokens");
        bw.Write(9u); bw.Write(8u); bw.Write((ulong)tokens.Length);
        foreach (var t in tokens) WriteStr(t);

        WriteStr("tokenizer.ggml.token_type");
        bw.Write(9u); bw.Write(5u); bw.Write((ulong)types.Length);
        foreach (var tt in types) bw.Write(tt);

        ulong dataOffset = 0;
        foreach (var t in tensors)
        {
            WriteStr(t.Name);
            bw.Write((uint)t.Dims.Length);
            foreach (var d in t.Dims) bw.Write(d);
            bw.Write((uint)GgmlType.F32);
            bw.Write(dataOffset);
            var bytes = (ulong)t.Data.Length * sizeof(float);
            dataOffset = (dataOffset + bytes + 31UL) & ~31UL;
        }

        var pad = (32 - (int)(ms.Position % 32)) % 32;
        for (var i = 0; i < pad; i++) bw.Write((byte)0);

        foreach (var t in tensors)
        {
            foreach (var f in t.Data) bw.Write(f);
            var bLen = t.Data.Length * sizeof(float);
            var tPad = (32 - (bLen % 32)) % 32;
            for (var i = 0; i < tPad; i++) bw.Write((byte)0);
        }

        bw.Flush();
        File.WriteAllBytes(path, ms.ToArray());
    }
}
