// Purpose: unified HTTP API server implementing Ollama (/api/*), OpenAI (/v1/*), and llama.cpp llama-server (/completion, /tokenize, /detokenize, /health, /props, /slots) endpoints.
// Responsibilities: act as a drop-in replacement backend for OllamaSharp, Ollama CLI, OpenAI SDKs, and llama.cpp server clients on one port.
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Cli.Templates;
using Tedd.LLM.Model;

namespace Tedd.LLM.Cli.Server;

public sealed class ApiServer : IAsyncDisposable
{
    /// <summary>The version of Directory.Build.props, without the commit that the compiler adds.</summary>
    public static readonly string ServerVersion = typeof(ApiServer).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>().InformationalVersion.Split('+')[0];

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping // The Ollama program cannot read a time whose "+" is an escape sequence. The only unsafe use is in HTML.
    };

    private static readonly JsonSerializerOptions CamelJsonOpts = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    private readonly ModelManager _manager;
    private readonly MiniHttpServer _http;
    private readonly string _apiKey;
    private readonly string _slotSavePath;
    private readonly bool _verbose;

    public string BaseUrl => _http.BaseUrl;
    public int Port => _http.BoundEndPoint.Port;

    /// <summary>Draft repeated text by n-gram lookup (see <see cref="GenerationRequest.Lookup"/>).</summary>
    public bool Lookup { get; init; } = true;
    /// <summary>Compute only the logits that the sampler can use (see <see cref="GenerationRequest.SelectLogits"/>).</summary>
    public bool SelectLogits { get; init; } = true;

    /// <summary>Supplies the sampling values that a request does not contain.</summary>
    public SamplingPreset SamplingPreset { get; init; } = new(LlmCompatibility.None, new SamplingArguments());

    public ApiServer(ModelManager manager, string host, int port, string apiKey = null, bool verbose = false, string slotSavePath = null)
    {
        _manager = manager ?? throw new ArgumentNullException(nameof(manager));
        _apiKey = apiKey;
        _slotSavePath = string.IsNullOrWhiteSpace(slotSavePath) ? null : slotSavePath.Trim();
        _verbose = verbose;
        _http = new MiniHttpServer(host, port, RouteAsync) { HandlerReadsBody = req => req.Method == "POST" && req.Path.StartsWith("/api/blobs/", StringComparison.Ordinal) };
    }

    public void Start()
    {
        _manager.Store.DeleteOldParts();
        _http.Start();
    }

    public Task StopAsync() => _http.StopAsync();
    public ValueTask DisposeAsync() => _http.DisposeAsync();

    private async Task RouteAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        if (_verbose)
            Console.Error.WriteLine($"[http] {req.Method} {req.RawTarget}");

        // Optional llama-server / OpenAI API key check (skip health/root probes).
        if (!string.IsNullOrEmpty(_apiKey) && req.Path is not ("/" or "/health" or "/api/version"))
        {
            var auth = req.Headers.TryGetValue("Authorization", out var a) ? a : string.Empty;
            var expected = "Bearer " + _apiKey;
            if (!string.Equals(auth, expected, StringComparison.Ordinal))
            {
                await resp.SendJsonAsync(401, new { error = new { message = "Invalid API key.", type = "invalid_request_error" } }, JsonOpts, ct);
                return;
            }
        }

        var path = req.Path.TrimEnd('/');
        if (string.IsNullOrEmpty(path)) path = "/";

        try
        {
            switch (req.Method, path)
            {
                // ---- Ollama health & discovery ----
                case ("GET" or "HEAD", "/"):
                    await resp.SendTextAsync(200, "Ollama is running", "text/plain; charset=utf-8", ct);
                    return;
                case ("GET", "/api/version"):
                    await resp.SendJsonAsync(200, new { version = ServerVersion }, JsonOpts, ct);
                    return;
                case ("GET", "/api/tags"):
                    await HandleOllamaTagsAsync(resp, ct);
                    return;
                case ("GET", "/api/ps"):
                    await HandleOllamaPsAsync(resp, ct);
                    return;
                case ("POST", "/api/show"):
                    await HandleOllamaShowAsync(req, resp, ct);
                    return;
                case ("POST", "/api/generate"):
                    await HandleOllamaGenerateAsync(req, resp, ct);
                    return;
                case ("POST", "/api/chat"):
                    await HandleOllamaChatAsync(req, resp, ct);
                    return;
                case ("POST", "/api/create"):
                    await HandleOllamaCreateAsync(req, resp, ct);
                    return;
                case ("POST", "/api/copy"):
                    await HandleOllamaCopyAsync(req, resp, ct);
                    return;
                case ("DELETE", "/api/delete"):
                    await HandleOllamaDeleteAsync(req, resp, ct);
                    return;
                case ("POST", "/api/pull"):
                    await HandleOllamaPullAsync(req, resp, ct);
                    return;
                case ("POST", "/api/embed") or ("POST", "/api/embeddings"):
                    await resp.SendJsonAsync(501, new { error = "Embeddings endpoint is not supported by pure-C# generation engine yet." }, JsonOpts, ct);
                    return;

                // ---- OpenAI-compatible API ----
                case ("GET", "/v1/models") or ("GET", "/models"):
                    await HandleOpenAiModelsAsync(resp, ct);
                    return;
                case ("POST", "/v1/chat/completions") or ("POST", "/chat/completions"):
                    await HandleOpenAiChatCompletionsAsync(req, resp, ct);
                    return;
                case ("POST", "/v1/completions") or ("POST", "/completions"):
                    await HandleOpenAiCompletionsAsync(req, resp, ct);
                    return;

                // ---- llama.cpp llama-server API ----
                case ("GET", "/health"):
                    await resp.SendJsonAsync(200, new { status = "ok" }, JsonOpts, ct);
                    return;
                case ("GET", "/props"):
                    await HandleLlamaPropsAsync(resp, ct);
                    return;
                case ("GET", "/slots"):
                    await HandleLlamaSlotsAsync(resp, ct);
                    return;
                case ("POST", "/completion"):
                    await HandleLlamaCompletionAsync(req, resp, ct);
                    return;
                case ("POST", "/infill"):
                    await HandleLlamaInfillAsync(req, resp, ct);
                    return;
                case ("POST", "/tokenize"):
                    await HandleLlamaTokenizeAsync(req, resp, ct);
                    return;
                case ("POST", "/detokenize"):
                    await HandleLlamaDetokenizeAsync(req, resp, ct);
                    return;
            }

            // Dynamic path routes: /v1/models/{id}, /api/blobs/{digest}
            if (req.Method == "GET" && path.StartsWith("/v1/models/", StringComparison.Ordinal))
            {
                var id = Uri.UnescapeDataString(path["/v1/models/".Length..]);
                var entry = _manager.Store.Resolve(id);
                if (entry == null)
                {
                    await resp.SendJsonAsync(404, new { error = new { message = $"Model '{id}' not found." } }, JsonOpts, ct);
                    return;
                }
                await resp.SendJsonAsync(200, new
                {
                    id = entry.Name,
                    @object = "model",
                    created = entry.ModifiedAt.ToUnixTimeSeconds(),
                    owned_by = "tedd-llm"
                }, JsonOpts, ct);
                return;
            }

            if (path.StartsWith("/api/blobs/", StringComparison.Ordinal))
            {
                var digest = Uri.UnescapeDataString(path["/api/blobs/".Length..]);
                await HandleOllamaBlobAsync(req, resp, digest, ct);
                return;
            }

            if (req.Method == "POST" && path.StartsWith("/slots/", StringComparison.Ordinal))
            {
                var slotText = Uri.UnescapeDataString(path["/slots/".Length..]);
                await HandleLlamaSlotActionAsync(req, resp, slotText, ct);
                return;
            }

            await resp.SendJsonAsync(404, new { error = $"404 page not found: {req.Method} {req.Path}" }, JsonOpts, ct);
        }
        catch (FileNotFoundException fnf)
        {
            await resp.SendErrorAsync(404, fnf.Message, ct);
        }
        catch (JsonException jex)
        {
            await resp.SendErrorAsync(400, $"invalid JSON: {jex.Message}", ct);
        }
        catch (InvalidDataException idex)
        {
            await resp.SendErrorAsync(400, idex.Message, ct);
        }
        catch (PromptTooLongException ptl) when (!path.StartsWith("/api/", StringComparison.Ordinal))
        {
            // As llama-server. Clients read the two numbers. The endpoints of Ollama have the same text without them.
            await resp.SendJsonAsync(400, new { error = new { code = 400, message = ptl.Message, type = "exceed_context_size_error", n_prompt_tokens = ptl.PromptTokens, n_ctx = ptl.ContextLength } }, JsonOpts, ct);
        }
        catch (ArgumentException aex)
        {
            await resp.SendErrorAsync(400, aex.Message, ct);
        }
        catch (FormatException fex)
        {
            await resp.SendErrorAsync(400, fex.Message, ct);
        }
        catch (InvalidOperationException iex)
        {
            await resp.SendErrorAsync(400, iex.Message, ct);
        }
    }

    // =========================================================================
    // Ollama Endpoints
    // =========================================================================

    private async Task HandleOllamaTagsAsync(MiniHttpResponse resp, CancellationToken ct)
    {
        var models = _manager.Store.ListModels().Select(m => new
        {
            name = m.Name,
            model = m.Name,
            modified_at = m.ModifiedAt.ToString("O"),
            size = m.Size,
            digest = m.Digest,
            details = new
            {
                parent_model = m.ParentModel,
                format = "gguf",
                family = m.Family,
                families = new[] { m.Family },
                parameter_size = m.ParameterSize,
                quantization_level = m.QuantizationLevel
            }
        }).ToArray();

        await resp.SendJsonAsync(200, new { models }, JsonOpts, ct);
    }

    private async Task HandleOllamaPsAsync(MiniHttpResponse resp, CancellationToken ct)
    {
        var running = _manager.GetRunningModels().Select(m => new
        {
            name = m.Entry.Name,
            model = m.Entry.Name,
            size = m.Entry.Size,
            digest = m.Entry.Digest,
            details = new
            {
                parent_model = m.Entry.ParentModel,
                format = "gguf",
                family = m.Entry.Family,
                families = new[] { m.Entry.Family },
                parameter_size = m.Entry.ParameterSize,
                quantization_level = m.Entry.QuantizationLevel
            },
            expires_at = m.ExpiresAtUtc == DateTimeOffset.MaxValue ? "2999-12-31T23:59:59Z" : m.ExpiresAtUtc.ToString("O"),
            size_vram = m.SizeVramBytes
        }).ToArray();

        await resp.SendJsonAsync(200, new { models = running }, JsonOpts, ct);
    }

    private async Task HandleOllamaShowAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(req.Body);
        var root = doc.RootElement;
        var name = GetModelName(root);
        var entry = _manager.Store.Resolve(name)
            ?? throw new FileNotFoundException($"model '{name}' not found");

        var paramLines = new StringBuilder();
        foreach (var (k, vals) in entry.Parameters)
            foreach (var v in vals)
                paramLines.Append(k).Append("  ").AppendLine(v);

        var modelInfo = ModelStore.ReadModelInfo(entry.ModelPath);
        await resp.SendJsonAsync(200, new
        {
            modelfile = entry.ModelfileText,
            parameters = paramLines.ToString().TrimEnd(),
            template = entry.Template ?? string.Empty,
            system = entry.SystemPrompt ?? string.Empty,
            license = entry.License ?? string.Empty,
            details = new
            {
                parent_model = entry.ParentModel,
                format = "gguf",
                family = entry.Family,
                families = new[] { entry.Family },
                parameter_size = entry.ParameterSize,
                quantization_level = entry.QuantizationLevel
            },
            model_info = modelInfo,
            capabilities = new[] { "completion" }
        }, JsonOpts, ct);
    }

    private async Task HandleOllamaGenerateAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(req.Body);
        var root = doc.RootElement;

        var modelName = GetString(root, "model");
        var prompt = GetString(root, "prompt") ?? string.Empty;
        var suffix = GetString(root, "suffix");
        var systemOverride = GetString(root, "system");
        var templateOverride = GetString(root, "template");
        var raw = GetBool(root, "raw", false);
        var stream = GetBool(root, "stream", true);
        var keepAlive = ParseKeepAliveElement(root, "keep_alive");
        bool? think = root.TryGetProperty("think", out var thinkEl) && thinkEl.ValueKind is JsonValueKind.True or JsonValueKind.False
            ? thinkEl.GetBoolean()
            : null;

        // Explicit unload request: empty prompt + keep_alive == 0.
        if (string.IsNullOrEmpty(prompt) && keepAlive.HasValue && keepAlive.Value == TimeSpan.Zero)
        {
            _manager.Expire(modelName);
            await resp.SendJsonAsync(200, new
            {
                model = modelName,
                created_at = DateTimeOffset.UtcNow.ToString("O"),
                response = string.Empty,
                done = true,
                done_reason = "unload"
            }, JsonOpts, ct);
            return;
        }

        var (_, numCtx, numGpu, numThread, numBatch) = ParseOllamaOptions(root, null);
        using var use = await _manager.GetOrLoadAsync(modelName, numCtx, numGpu, numThread, keepAlive, ct);
        var (loaded, freshlyLoaded) = use;
        var contextIds = root.TryGetProperty("context", out var ctxEl) && ctxEl.ValueKind == JsonValueKind.Array ? ParseTokenIds(ctxEl, loaded) : null;

        var effectiveSampling = ParseOllamaOptions(root, CreateDefaultSampling(loaded)).Sampling;
        ApplyOllamaFormat(root, effectiveSampling);

        // Preload-only request: empty prompt.
        if (string.IsNullOrEmpty(prompt) && contextIds == null)
        {
            await resp.SendJsonAsync(200, new
            {
                model = loaded.Entry.Name,
                created_at = DateTimeOffset.UtcNow.ToString("O"),
                response = string.Empty,
                done = true,
                done_reason = "load",
                load_duration = freshlyLoaded ? loaded.LoadDurationNs : 0
            }, JsonOpts, ct);
            return;
        }

        string formattedPrompt;
        if (raw || contextIds is { Length: > 0 })
        {
            formattedPrompt = string.IsNullOrEmpty(suffix) ? prompt : prompt + suffix;
        }
        else
        {
            var sys = systemOverride ?? loaded.Entry.SystemPrompt;
            var tmpl = templateOverride ?? loaded.Entry.Template;
            formattedPrompt = ChatTemplateEngine.FormatGeneratePrompt(loaded.Weights, prompt, sys, customTemplate: tmpl, think: think);
            var detected = ChatTemplateEngine.Detect(loaded.Weights);
            foreach (var s in ChatTemplateEngine.GetDefaultStopSequences(detected))
                effectiveSampling.StopSequences.Add(s);
        }

        var fitted = PromptLimit.FitPrompt(loaded, formattedPrompt, contextIds, GetBool(root, "truncate", true) && GetBool(root, "shift", true));
        Report(fitted);
        var genReq = new GenerationRequest
        {
            PreTokenizedContext = fitted.Tokens,
            ParseSpecial = true,
            BatchSize = numBatch ?? 512,
            Lookup = Lookup,
            SelectLogits = SelectLogits,
            Sampling = effectiveSampling,
            Grammar = effectiveSampling.CompileGrammar()
        };

        if (stream)
        {
            await resp.BeginStreamAsync(200, "application/x-ndjson", ct);
            var result = await GenerationRunner.GenerateAsync(loaded, genReq, async chunk =>
            {
                var frame = JsonSerializer.Serialize(new
                {
                    model = loaded.Entry.Name,
                    created_at = DateTimeOffset.UtcNow.ToString("O"),
                    response = chunk,
                    done = false
                }, JsonOpts) + "\n";
                await resp.WriteChunkAsync(frame, ct);
            }, freshlyLoaded, ct);

            var doneFrame = JsonSerializer.Serialize(new
            {
                model = loaded.Entry.Name,
                created_at = DateTimeOffset.UtcNow.ToString("O"),
                response = string.Empty,
                done = true,
                done_reason = result.DoneReason,
                context = result.ContextTokens,
                total_duration = result.TotalDurationNs,
                load_duration = result.LoadDurationNs,
                prompt_eval_count = result.PromptEvalCount,
                prompt_eval_duration = result.PromptEvalDurationNs,
                eval_count = result.EvalCount,
                eval_duration = result.EvalDurationNs
            }, JsonOpts) + "\n";
            await resp.WriteChunkAsync(doneFrame, ct);
            await resp.EndStreamAsync(ct);
        }
        else
        {
            var result = await GenerationRunner.GenerateAsync(loaded, genReq, null, freshlyLoaded, ct);
            await resp.SendJsonAsync(200, new
            {
                model = loaded.Entry.Name,
                created_at = DateTimeOffset.UtcNow.ToString("O"),
                response = think == true ? result.Content : result.FullText,
                thinking = think == true ? result.Thinking : null,
                done = true,
                done_reason = result.DoneReason,
                context = result.ContextTokens,
                total_duration = result.TotalDurationNs,
                load_duration = result.LoadDurationNs,
                prompt_eval_count = result.PromptEvalCount,
                prompt_eval_duration = result.PromptEvalDurationNs,
                eval_count = result.EvalCount,
                eval_duration = result.EvalDurationNs
            }, JsonOpts, ct);
        }

        if (keepAlive.HasValue && keepAlive.Value == TimeSpan.Zero)
        {
            use.Dispose(); // The model is unused now if there is no other request.
            _manager.EvictWhenUnused(loaded);
        }
    }

    private async Task HandleOllamaChatAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(req.Body);
        var root = doc.RootElement;

        var modelName = GetString(root, "model");
        var stream = GetBool(root, "stream", true);
        var keepAlive = ParseKeepAliveElement(root, "keep_alive");
        bool? think = root.TryGetProperty("think", out var thinkEl) && thinkEl.ValueKind is JsonValueKind.True or JsonValueKind.False
            ? thinkEl.GetBoolean()
            : null;

        var messages = ParseMessages(root);
        if (messages.Count == 0 && keepAlive.HasValue && keepAlive.Value == TimeSpan.Zero)
        {
            _manager.Expire(modelName);
            await resp.SendJsonAsync(200, new
            {
                model = modelName,
                created_at = DateTimeOffset.UtcNow.ToString("O"),
                message = new { role = "assistant", content = string.Empty },
                done = true,
                done_reason = "unload"
            }, JsonOpts, ct);
            return;
        }

        var (_, numCtx, numGpu, numThread, numBatch) = ParseOllamaOptions(root, null);
        using var use = await _manager.GetOrLoadAsync(modelName, numCtx, numGpu, numThread, keepAlive, ct);
        var (loaded, freshlyLoaded) = use;

        if (messages.Count == 0)
        {
            await resp.SendJsonAsync(200, new
            {
                model = loaded.Entry.Name,
                created_at = DateTimeOffset.UtcNow.ToString("O"),
                message = new { role = "assistant", content = string.Empty },
                done = true,
                done_reason = "load",
                load_duration = freshlyLoaded ? loaded.LoadDurationNs : 0
            }, JsonOpts, ct);
            return;
        }

        var effectiveSampling = ParseOllamaOptions(root, CreateDefaultSampling(loaded)).Sampling;
        ApplyOllamaFormat(root, effectiveSampling);

        var allMessages = new List<ChatMessage>(loaded.Entry.Messages.Count + messages.Count);
        allMessages.AddRange(loaded.Entry.Messages);
        allMessages.AddRange(messages);

        string toolsJson = root.TryGetProperty("tools", out var toolsEl) && toolsEl.ValueKind == JsonValueKind.Array
            ? toolsEl.GetRawText()
            : null;

        var fitted = PromptLimit.FitChat(loaded, allMessages, m => ChatTemplateEngine.FormatChat(
            loaded.Weights,
            m,
            systemPrompt: loaded.Entry.SystemPrompt,
            customTemplate: loaded.Entry.Template,
            think: think,
            toolsPromptJson: toolsJson), effectiveSampling.MaxTokens, GetBool(root, "truncate", true), GetBool(root, "shift", true));
        Report(fitted);

        var detected = ChatTemplateEngine.Detect(loaded.Weights);
        foreach (var s in ChatTemplateEngine.GetDefaultStopSequences(detected))
            effectiveSampling.StopSequences.Add(s);

        var genReq = new GenerationRequest
        {
            PreTokenizedContext = fitted.Tokens,
            ParseSpecial = true,
            BatchSize = numBatch ?? 512,
            Lookup = Lookup,
            SelectLogits = SelectLogits,
            Sampling = effectiveSampling,
            Grammar = effectiveSampling.CompileGrammar()
        };

        if (stream)
        {
            await resp.BeginStreamAsync(200, "application/x-ndjson", ct);
            var result = await GenerationRunner.GenerateAsync(loaded, genReq, async chunk =>
            {
                var frame = JsonSerializer.Serialize(new
                {
                    model = loaded.Entry.Name,
                    created_at = DateTimeOffset.UtcNow.ToString("O"),
                    message = new { role = "assistant", content = chunk },
                    done = false
                }, JsonOpts) + "\n";
                await resp.WriteChunkAsync(frame, ct);
            }, freshlyLoaded, ct);

            var doneFrame = JsonSerializer.Serialize(new
            {
                model = loaded.Entry.Name,
                created_at = DateTimeOffset.UtcNow.ToString("O"),
                message = new { role = "assistant", content = string.Empty },
                done = true,
                done_reason = result.DoneReason,
                total_duration = result.TotalDurationNs,
                load_duration = result.LoadDurationNs,
                prompt_eval_count = result.PromptEvalCount,
                prompt_eval_duration = result.PromptEvalDurationNs,
                eval_count = result.EvalCount,
                eval_duration = result.EvalDurationNs
            }, JsonOpts) + "\n";
            await resp.WriteChunkAsync(doneFrame, ct);
            await resp.EndStreamAsync(ct);
        }
        else
        {
            var result = await GenerationRunner.GenerateAsync(loaded, genReq, null, freshlyLoaded, ct);
            await resp.SendJsonAsync(200, new
            {
                model = loaded.Entry.Name,
                created_at = DateTimeOffset.UtcNow.ToString("O"),
                message = new
                {
                    role = "assistant",
                    content = think == true ? result.Content : result.FullText,
                    thinking = think == true ? result.Thinking : null
                },
                done = true,
                done_reason = result.DoneReason,
                total_duration = result.TotalDurationNs,
                load_duration = result.LoadDurationNs,
                prompt_eval_count = result.PromptEvalCount,
                prompt_eval_duration = result.PromptEvalDurationNs,
                eval_count = result.EvalCount,
                eval_duration = result.EvalDurationNs
            }, JsonOpts, ct);
        }

        if (keepAlive.HasValue && keepAlive.Value == TimeSpan.Zero)
        {
            use.Dispose(); // The model is unused now if there is no other request.
            _manager.EvictWhenUnused(loaded);
        }
    }

    private async Task HandleOllamaCreateAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(req.Body);
        var root = doc.RootElement;

        var name = GetModelName(root)
            ?? throw new ArgumentException("Missing 'model' or 'name' field.");
        var stream = GetBool(root, "stream", true);

        ParsedModelfile mf;
        var modelfileText = GetString(root, "modelfile");
        var path = GetString(root, "path");
        string baseDir = null;

        if (!string.IsNullOrWhiteSpace(modelfileText))
        {
            mf = ModelfileParser.Parse(modelfileText);
        }
        else if (!string.IsNullOrWhiteSpace(path) && File.Exists(path))
        {
            baseDir = Path.GetDirectoryName(Path.GetFullPath(path));
            mf = ModelfileParser.Parse(await File.ReadAllTextAsync(path, CancellationToken.None)); // A quick request also ends for a client that has closed its send direction.
        }
        else
        {
            // Structured Ollama v0.5+ create payload: { model, from, files, system, template, license, parameters, messages }
            mf = new ParsedModelfile
            {
                From = GetString(root, "from"),
                System = GetString(root, "system"),
                Template = GetString(root, "template"),
                Renderer = GetString(root, "renderer"),
                License = GetString(root, "license"),
            };

            // Handle `files: { "filename.gguf": "sha256:..." }` blob references.
            IEnumerable<string> FindBlobs(string property) => root.TryGetProperty(property, out var files) && files.ValueKind == JsonValueKind.Object
                ? files.EnumerateObject().Select(f => f.Value.GetString()).Where(d => !string.IsNullOrEmpty(d)).Select(d => _manager.Store.GetBlobPath(_manager.Store.PrimaryRoot, ModelStore.ParseDigest(d)))
                : [];
            if (string.IsNullOrWhiteSpace(mf.From) && FindBlobs("files").FirstOrDefault(File.Exists) is { } uploaded) mf.From = uploaded;
            mf.Draft = FindBlobs("draft_files").FirstOrDefault();

            if (root.TryGetProperty("parameters", out var paramsEl) && paramsEl.ValueKind == JsonValueKind.Object)
            {
                foreach (var p in paramsEl.EnumerateObject())
                {
                    if (p.Value.ValueKind == JsonValueKind.Array)
                        foreach (var v in p.Value.EnumerateArray()) mf.AddParameter(p.Name, ToParameter(v));
                    else
                        mf.AddParameter(p.Name, ToParameter(p.Value));
                }
            }

            foreach (var m in ParseMessages(root))
                mf.Messages.Add(m);
        }

        _manager.Store.CreateFromModelfile(name, mf, baseDir);

        if (stream)
        {
            await resp.BeginStreamAsync(200, "application/x-ndjson", ct);
            await resp.WriteChunkAsync("{\"status\":\"reading model metadata\"}\n", ct);
            await resp.WriteChunkAsync("{\"status\":\"writing manifest\"}\n", ct);
            await resp.WriteChunkAsync("{\"status\":\"success\"}\n", ct);
            await resp.EndStreamAsync(ct);
        }
        else
        {
            await resp.SendJsonAsync(200, new { status = "success" }, JsonOpts, ct);
        }
    }

    private async Task HandleOllamaCopyAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(req.Body);
        var src = GetString(doc.RootElement, "source");
        var dst = GetString(doc.RootElement, "destination");
        if (!_manager.Store.CopyModel(src, dst))
            throw new FileNotFoundException($"model '{src}' not found");
        await resp.SendStatusAsync(200, ct);
    }

    private async Task HandleOllamaDeleteAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(req.Body);
        var name = GetModelName(doc.RootElement);
        if (!await _manager.DeleteAsync(name, ct))
            throw new FileNotFoundException($"model '{name}' not found");
        await resp.SendStatusAsync(200, ct);
    }

    private async Task HandleOllamaPullAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(req.Body);
        var name = GetModelName(doc.RootElement)
            ?? throw new ArgumentException("Missing 'model' field.");
        var insecure = GetBool(doc.RootElement, "insecure", false);
        var stream = GetBool(doc.RootElement, "stream", true);

        var puller = new ModelPuller(_manager.Store, insecure);
        if (stream)
        {
            await resp.BeginStreamAsync(200, "application/x-ndjson", ct);
            await puller.PullAsync(name, progress =>
            {
                var line = JsonSerializer.Serialize(new
                {
                    status = progress.Status,
                    digest = progress.Digest,
                    total = progress.Total,
                    completed = progress.Completed
                }, JsonOpts) + "\n";
                resp.WriteChunkAsync(line, ct).GetAwaiter().GetResult();
            }, ct);
            await resp.EndStreamAsync(ct);
        }
        else
        {
            await puller.PullAsync(name, null, ct);
            await resp.SendJsonAsync(200, new { status = "success" }, JsonOpts, ct);
        }
    }

    private async Task HandleOllamaBlobAsync(MiniHttpRequest req, MiniHttpResponse resp, string digest, CancellationToken ct)
    {
        digest = ModelStore.ParseDigest(digest);
        _manager.Store.EnsureDirectories();
        var blobPath = _manager.Store.GetBlobPath(_manager.Store.PrimaryRoot, digest);
        if (req.Method == "HEAD")
        {
            await resp.SendStatusAsync(File.Exists(blobPath) ? 200 : 404, ct);
            return;
        }
        if (req.Method == "POST")
        {
            if (File.Exists(blobPath))
            {
                await resp.SendStatusAsync(200, ct); // As in Ollama. The client does not need to send the blob, and a loaded model can use the file.
                return;
            }
            try { await _manager.Store.AddBlobAsync(req.Reader.ReadAsync, digest, null, ct); }
            catch (InvalidDataException ex)
            {
                await resp.SendErrorAsync(400, ex.Message, ct);
                return;
            }
            await resp.SendStatusAsync(201, ct);
            return;
        }
        await resp.SendStatusAsync(405, ct);
    }

    // =========================================================================
    // OpenAI-Compatible Endpoints (/v1/*)
    // =========================================================================

    private async Task HandleOpenAiModelsAsync(MiniHttpResponse resp, CancellationToken ct)
    {
        var list = _manager.Store.ListModels().Select(m => new
        {
            id = m.Name,
            @object = "model",
            created = m.ModifiedAt.ToUnixTimeSeconds(),
            owned_by = "tedd-llm"
        }).ToList();

        // Include default preloaded model if launched via `llama-server -m file.gguf`.
        if (!string.IsNullOrEmpty(_manager.DefaultModelName) &&
            !list.Any(x => string.Equals(x.id, _manager.DefaultModelName, StringComparison.OrdinalIgnoreCase)))
        {
            list.Insert(0, new
            {
                id = _manager.DefaultModelName,
                @object = "model",
                created = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
                owned_by = "tedd-llm"
            });
        }

        await resp.SendJsonAsync(200, new { @object = "list", data = list }, JsonOpts, ct);
    }

    private async Task HandleOpenAiChatCompletionsAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(req.Body);
        var root = doc.RootElement;

        var modelName = GetString(root, "model");
        var stream = GetBool(root, "stream", false);
        var includeUsage = root.TryGetProperty("stream_options", out var so) && GetBool(so, "include_usage", false);
        var messages = ParseMessages(root);

        using var use = await _manager.GetOrLoadAsync(modelName, ct: ct);
        var (loaded, freshlyLoaded) = use;
        var sampling = CreateDefaultSampling(loaded);
        ApplyOpenAiResponseFormat(root, sampling); // before the grammar of the request, which has priority
        ParseLlamaServerSampling(root, sampling);

        string toolsJson = root.TryGetProperty("tools", out var toolsEl) && toolsEl.ValueKind == JsonValueKind.Array
            ? toolsEl.GetRawText()
            : null;

        var prompt = ChatTemplateEngine.FormatChat(
            loaded.Weights,
            messages,
            systemPrompt: loaded.Entry.SystemPrompt,
            customTemplate: loaded.Entry.Template,
            toolsPromptJson: toolsJson);

        var detected = ChatTemplateEngine.Detect(loaded.Weights);
        foreach (var s in ChatTemplateEngine.GetDefaultStopSequences(detected))
            sampling.StopSequences.Add(s);

        var completionId = "chatcmpl-" + Guid.NewGuid().ToString("N")[..24];
        var created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        var genReq = new GenerationRequest { PreTokenizedContext = PromptLimit.Tokenize(loaded, prompt), ParseSpecial = true, Lookup = Lookup, SelectLogits = SelectLogits, Sampling = sampling, Grammar = sampling.CompileGrammar() };

        if (stream)
        {
            await resp.BeginStreamAsync(200, "text/event-stream", ct);
            var first = true;
            var result = await GenerationRunner.GenerateAsync(loaded, genReq, async chunk =>
            {
                object delta = first
                    ? new { role = "assistant", content = chunk }
                    : new { content = chunk };
                first = false;
                var payload = JsonSerializer.Serialize(new
                {
                    id = completionId,
                    @object = "chat.completion.chunk",
                    created,
                    model = loaded.Entry.Name,
                    choices = new[]
                    {
                        new { index = 0, delta, finish_reason = (string)null }
                    }
                }, JsonOpts);
                await resp.WriteChunkAsync($"data: {payload}\n\n", ct);
            }, freshlyLoaded, ct);

            var finishReason = result.DoneReason == "length" ? "length" : "stop";
            var finalChunk = JsonSerializer.Serialize(new
            {
                id = completionId,
                @object = "chat.completion.chunk",
                created,
                model = loaded.Entry.Name,
                choices = new[]
                {
                    new { index = 0, delta = new { }, finish_reason = finishReason }
                },
                usage = includeUsage ? new
                {
                    prompt_tokens = result.PromptEvalCount + result.CachedPrefixCount,
                    completion_tokens = result.EvalCount,
                    total_tokens = result.PromptEvalCount + result.CachedPrefixCount + result.EvalCount
                } : null
            }, JsonOpts);
            await resp.WriteChunkAsync($"data: {finalChunk}\n\n", ct);
            await resp.WriteChunkAsync("data: [DONE]\n\n", ct);
            await resp.EndStreamAsync(ct);
        }
        else
        {
            var result = await GenerationRunner.GenerateAsync(loaded, genReq, null, freshlyLoaded, ct);
            var finishReason = result.DoneReason == "length" ? "length" : "stop";
            var promptTokens = result.PromptEvalCount + result.CachedPrefixCount;
            await resp.SendJsonAsync(200, new
            {
                id = completionId,
                @object = "chat.completion",
                created,
                model = loaded.Entry.Name,
                choices = new[]
                {
                    new
                    {
                        index = 0,
                        message = new
                        {
                            role = "assistant",
                            content = result.FullText
                        },
                        finish_reason = finishReason
                    }
                },
                usage = new
                {
                    prompt_tokens = promptTokens,
                    completion_tokens = result.EvalCount,
                    total_tokens = promptTokens + result.EvalCount
                },
                timings = BuildLlamaTimings(result)
            }, JsonOpts, ct);
        }
    }

    private async Task HandleOpenAiCompletionsAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(req.Body);
        var root = doc.RootElement;

        var modelName = GetString(root, "model");
        var prompt = GetString(root, "prompt") ?? string.Empty;
        var stream = GetBool(root, "stream", false);
        var echo = GetBool(root, "echo", false);

        using var use = await _manager.GetOrLoadAsync(modelName, ct: ct);
        var (loaded, freshlyLoaded) = use;
        var sampling = ParseLlamaServerSampling(root, CreateDefaultSampling(loaded));

        var completionId = "cmpl-" + Guid.NewGuid().ToString("N")[..24];
        var created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        var genReq = new GenerationRequest { PreTokenizedContext = PromptLimit.Tokenize(loaded, prompt), ParseSpecial = true, Lookup = Lookup, SelectLogits = SelectLogits, Sampling = sampling, Grammar = sampling.CompileGrammar() };

        if (stream)
        {
            await resp.BeginStreamAsync(200, "text/event-stream", ct);
            if (echo && prompt.Length > 0)
            {
                var echoChunk = JsonSerializer.Serialize(new
                {
                    id = completionId,
                    @object = "text_completion",
                    created,
                    model = loaded.Entry.Name,
                    choices = new[] { new { text = prompt, index = 0, finish_reason = (string)null } }
                }, JsonOpts);
                await resp.WriteChunkAsync($"data: {echoChunk}\n\n", ct);
            }

            var result = await GenerationRunner.GenerateAsync(loaded, genReq, async chunk =>
            {
                var payload = JsonSerializer.Serialize(new
                {
                    id = completionId,
                    @object = "text_completion",
                    created,
                    model = loaded.Entry.Name,
                    choices = new[] { new { text = chunk, index = 0, finish_reason = (string)null } }
                }, JsonOpts);
                await resp.WriteChunkAsync($"data: {payload}\n\n", ct);
            }, freshlyLoaded, ct);

            var finishReason = result.DoneReason == "length" ? "length" : "stop";
            var finalChunk = JsonSerializer.Serialize(new
            {
                id = completionId,
                @object = "text_completion",
                created,
                model = loaded.Entry.Name,
                choices = new[] { new { text = string.Empty, index = 0, finish_reason = finishReason } }
            }, JsonOpts);
            await resp.WriteChunkAsync($"data: {finalChunk}\n\n", ct);
            await resp.WriteChunkAsync("data: [DONE]\n\n", ct);
            await resp.EndStreamAsync(ct);
        }
        else
        {
            var result = await GenerationRunner.GenerateAsync(loaded, genReq, null, freshlyLoaded, ct);
            var finishReason = result.DoneReason == "length" ? "length" : "stop";
            var promptTokens = result.PromptEvalCount + result.CachedPrefixCount;
            await resp.SendJsonAsync(200, new
            {
                id = completionId,
                @object = "text_completion",
                created,
                model = loaded.Entry.Name,
                choices = new[]
                {
                    new
                    {
                        text = echo ? prompt + result.FullText : result.FullText,
                        index = 0,
                        finish_reason = finishReason
                    }
                },
                usage = new
                {
                    prompt_tokens = promptTokens,
                    completion_tokens = result.EvalCount,
                    total_tokens = promptTokens + result.EvalCount
                }
            }, JsonOpts, ct);
        }
    }

    // =========================================================================
    // llama.cpp llama-server Endpoints
    // =========================================================================

    private async Task HandleLlamaPropsAsync(MiniHttpResponse resp, CancellationToken ct)
    {
        var active = _manager.GetRunningModels().FirstOrDefault();
        await resp.SendJsonAsync(200, new
        {
            total_slots = active?.Parallel ?? _manager.DefaultParallel,
            model_path = active?.Entry.ModelPath ?? _manager.DefaultModelName ?? string.Empty,
            chat_template = active?.Weights.File.GetString("tokenizer.chat_template") ?? string.Empty,
            default_generation_settings = new
            {
                n_ctx = active?.ContextLength ?? LoadedModel.GetDefaultContextLength(),
                model = active?.Entry.Name ?? _manager.DefaultModelName ?? string.Empty
            }
        }, JsonOpts, ct);
    }

    private async Task HandleLlamaSlotsAsync(MiniHttpResponse resp, CancellationToken ct)
    {
        var active = _manager.GetRunningModels().FirstOrDefault();
        await resp.SendJsonAsync(200, Enumerable.Range(0, active?.Parallel ?? _manager.DefaultParallel).Select(id => new
        {
            id,
            n_ctx = active?.ContextLength ?? LoadedModel.GetDefaultContextLength(),
            n_cached = active != null ? active.Slots.All[id].Cached.Count : 0,
            is_processing = active != null && active.Slots.All[id].InUse,
            model = active?.Entry.Name ?? string.Empty
        }), JsonOpts, ct);
    }

    private async Task HandleLlamaSlotActionAsync(MiniHttpRequest req, MiniHttpResponse resp, string slotText, CancellationToken ct)
    {
        if (!int.TryParse(slotText, NumberStyles.Integer, CultureInfo.InvariantCulture, out var slotId) || slotId < 0)
            throw new ArgumentException($"Invalid slot id '{slotText}'.");

        using var doc = req.Body.Length > 0 ? JsonDocument.Parse(req.Body) : null;
        var root = doc?.RootElement ?? default;
        var action = GetQueryParameter(req.Query, "action") ?? GetString(root, "action");
        if (string.IsNullOrWhiteSpace(action))
            throw new ArgumentException("Missing 'action' parameter (expected 'save', 'restore', or 'erase').");

        var actionNorm = action.Trim().ToLowerInvariant();
        if (actionNorm is not ("erase" or "save" or "restore"))
            throw new ArgumentException($"Unknown slot action '{action}'. Valid actions: save, restore, erase.");

        (string FullPath, string Filename) targetFile = default;
        if (actionNorm is "save" or "restore")
        {
            targetFile = ResolveSlotSaveFilePath(GetString(root, "filename"), createDirectory: actionNorm == "save");
            if (actionNorm == "restore" && !File.Exists(targetFile.FullPath))
                throw new FileNotFoundException($"Slot checkpoint file '{targetFile.Filename}' not found.");
        }

        var active = _manager.GetRunningModels().FirstOrDefault();
        var activeRef = active == null ? null
            : active.Entry.Name == Path.GetFileName(active.Entry.ModelPath) ? active.Entry.ModelPath : active.Entry.Name;
        var modelName = GetString(root, "model") ?? activeRef ?? _manager.DefaultModelName;
        using var use = await _manager.GetOrLoadAsync(modelName, ct: ct);
        var loaded = use.Model;
        if (slotId >= loaded.Slots.Count)
            throw new ArgumentException($"Invalid slot id {slotId}; model has {loaded.Slots.Count} slot(s).");

        switch (actionNorm)
        {
            case "erase":
            {
                var erased = 0;
                await loaded.Scheduler.RunAsync(() => erased = loaded.Slots.EraseSlot(slotId));
                await resp.SendJsonAsync(200, new { id_slot = slotId, n_erased = erased }, JsonOpts, ct);
                return;
            }
            case "save":
            {
                var (fullPath, filename) = targetFile;
                var sw = Stopwatch.StartNew();
                (byte[] Data, int TokenCount) saved = default;
                await loaded.Scheduler.RunAsync(() => saved = loaded.Slots.SaveSlot(slotId));
                var tempPath = fullPath + $".{Guid.NewGuid():N}.tmp";
                try
                {
                    await File.WriteAllBytesAsync(tempPath, saved.Data, CancellationToken.None);
                    File.Move(tempPath, fullPath, overwrite: true);
                }
                finally
                {
                    try { if (File.Exists(tempPath)) File.Delete(tempPath); } catch { }
                }
                sw.Stop();
                await resp.SendJsonAsync(200, new
                {
                    id_slot = slotId,
                    filename,
                    n_saved = saved.TokenCount,
                    n_written = saved.Data.Length,
                    timings = new { save_ms = sw.Elapsed.TotalMilliseconds }
                }, JsonOpts, ct);
                return;
            }
            case "restore":
            {
                var (fullPath, filename) = targetFile;
                var sw = Stopwatch.StartNew();
                var bytes = await File.ReadAllBytesAsync(fullPath, ct);
                var restored = 0;
                await loaded.Scheduler.RunAsync(() => restored = loaded.Slots.RestoreSlot(slotId, bytes));
                sw.Stop();
                await resp.SendJsonAsync(200, new
                {
                    id_slot = slotId,
                    filename,
                    n_restored = restored,
                    n_read = bytes.Length,
                    timings = new { restore_ms = sw.Elapsed.TotalMilliseconds }
                }, JsonOpts, ct);
                return;
            }
        }
    }

    private (string FullPath, string Filename) ResolveSlotSaveFilePath(string filename, bool createDirectory)
    {
        if (string.IsNullOrWhiteSpace(_slotSavePath))
            throw new InvalidOperationException("Slot save/restore is disabled. Start the server with --slot-save-path <directory>.");
        if (string.IsNullOrWhiteSpace(filename))
            throw new ArgumentException("Missing 'filename' field.");
        if (Path.IsPathRooted(filename))
            throw new ArgumentException("Slot checkpoint 'filename' must be a relative path inside --slot-save-path.");

        var rootDir = Path.GetFullPath(_slotSavePath);
        var fullPath = Path.GetFullPath(Path.Combine(rootDir, filename));
        var rel = Path.GetRelativePath(rootDir, fullPath);
        if (rel == "." || rel.StartsWith("..", StringComparison.Ordinal) || Path.IsPathRooted(rel))
            throw new ArgumentException("Slot checkpoint 'filename' must stay within --slot-save-path.");

        if (createDirectory)
        {
            var parent = Path.GetDirectoryName(fullPath);
            if (!string.IsNullOrEmpty(parent))
                Directory.CreateDirectory(parent);
        }
        return (fullPath, filename);
    }

    private static string GetQueryParameter(string query, string key)
    {
        if (string.IsNullOrEmpty(query)) return null;
        foreach (var part in query.Split('&', StringSplitOptions.RemoveEmptyEntries))
        {
            var eq = part.IndexOf('=');
            var k = eq >= 0 ? part[..eq] : part;
            if (string.Equals(Uri.UnescapeDataString(k), key, StringComparison.OrdinalIgnoreCase))
                return eq >= 0 ? Uri.UnescapeDataString(part[(eq + 1)..]) : string.Empty;
        }
        return null;
    }

    private async Task HandleLlamaCompletionAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(req.Body);
        var root = doc.RootElement;

        var modelName = GetString(root, "model");
        var prompt = GetString(root, "prompt") ?? string.Empty;
        var stream = GetBool(root, "stream", false);
        var cachePrompt = GetBool(root, "cache_prompt", true);
        var preferredSlot = root.ValueKind == JsonValueKind.Object && TryGetInt(root, "id_slot", out var slotId) ? slotId : -1;

        using var use = await _manager.GetOrLoadAsync(modelName, ct: ct);
        var (loaded, freshlyLoaded) = use;
        var sampling = ParseLlamaServerSampling(root, CreateDefaultSampling(loaded));

        var genReq = new GenerationRequest
        {
            PreTokenizedContext = PromptLimit.Tokenize(loaded, prompt),
            ParseSpecial = true,
            CachePrompt = cachePrompt,
            PreferredSlot = preferredSlot,
            Lookup = Lookup,
            SelectLogits = SelectLogits,
            Sampling = sampling,
            Grammar = sampling.CompileGrammar()
        };

        if (stream)
        {
            await resp.BeginStreamAsync(200, "text/event-stream", ct);
            var result = await GenerationRunner.GenerateAsync(loaded, genReq, async chunk =>
            {
                var payload = JsonSerializer.Serialize(new
                {
                    content = chunk,
                    stop = false
                }, JsonOpts);
                await resp.WriteChunkAsync($"data: {payload}\n\n", ct);
            }, freshlyLoaded, ct);

            var donePayload = JsonSerializer.Serialize(new
            {
                content = string.Empty,
                stop = true,
                model = loaded.Entry.Name,
                tokens_predicted = result.EvalCount,
                tokens_evaluated = result.PromptEvalCount,
                tokens_cached = result.CachedPrefixCount,
                stopped_eos = result.DoneReason == "stop" && result.MatchedStop == null,
                stopped_word = result.MatchedStop != null,
                stopped_limit = result.DoneReason == "length",
                stopping_word = result.MatchedStop ?? string.Empty,
                timings = BuildLlamaTimings(result)
            }, JsonOpts);
            await resp.WriteChunkAsync($"data: {donePayload}\n\n", ct);
            await resp.EndStreamAsync(ct);
        }
        else
        {
            var result = await GenerationRunner.GenerateAsync(loaded, genReq, null, freshlyLoaded, ct);
            await resp.SendJsonAsync(200, new
            {
                content = result.FullText,
                model = loaded.Entry.Name,
                stop = true,
                tokens_predicted = result.EvalCount,
                tokens_evaluated = result.PromptEvalCount,
                tokens_cached = result.CachedPrefixCount,
                stopped_eos = result.DoneReason == "stop" && result.MatchedStop == null,
                stopped_word = result.MatchedStop != null,
                stopped_limit = result.DoneReason == "length",
                stopping_word = result.MatchedStop ?? string.Empty,
                timings = BuildLlamaTimings(result)
            }, JsonOpts, ct);
        }
    }

    private async Task HandleLlamaInfillAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(req.Body);
        var root = doc.RootElement;
        var prefix = GetString(root, "input_prefix") ?? string.Empty;
        var suffix = GetString(root, "input_suffix") ?? string.Empty;
        var modelName = GetString(root, "model");
        using var use = await _manager.GetOrLoadAsync(modelName, ct: ct);
        var (loaded, freshlyLoaded) = use;
        var sampling = ParseLlamaServerSampling(root, CreateDefaultSampling(loaded));

        var tokens = PromptLimit.FitInfill(loaded, prefix, suffix);
        var result = await GenerationRunner.GenerateAsync(loaded, new GenerationRequest { PreTokenizedContext = tokens, ParseSpecial = true, Lookup = Lookup, SelectLogits = SelectLogits, Sampling = sampling }, null, freshlyLoaded, ct);
        await resp.SendJsonAsync(200, new
        {
            content = result.FullText,
            stop = true,
            tokens_predicted = result.EvalCount,
            tokens_evaluated = result.PromptEvalCount,
            timings = BuildLlamaTimings(result)
        }, JsonOpts, ct);
    }

    private async Task HandleLlamaTokenizeAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(req.Body);
        var root = doc.RootElement;
        var content = GetString(root, "content") ?? string.Empty;
        var addSpecial = GetBool(root, "add_special", false);
        var parseSpecial = GetBool(root, "parse_special", true);
        var modelName = GetString(root, "model");

        using var use = await _manager.GetOrLoadAsync(modelName, ct: ct);
        var loaded = use.Model;
        var tokens = loaded.Weights.Tokenizer.Tokenize(content, addBos: addSpecial && loaded.Weights.Tokenizer.AddBosDefault, parseSpecial: parseSpecial);
        await resp.SendJsonAsync(200, new { tokens }, JsonOpts, ct);
    }

    private async Task HandleLlamaDetokenizeAsync(MiniHttpRequest req, MiniHttpResponse resp, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(req.Body);
        var root = doc.RootElement;
        var modelName = GetString(root, "model");
        using var use = await _manager.GetOrLoadAsync(modelName, ct: ct);
        var loaded = use.Model;

        using var ms = new MemoryStream();
        if (root.TryGetProperty("tokens", out var toksEl) && toksEl.ValueKind == JsonValueKind.Array)
        {
            foreach (var t in ParseTokenIds(toksEl, loaded))
            {
                var bytes = loaded.Weights.Tokenizer.GetTokenBytes(t, includeSpecial: false);
                if (!bytes.IsEmpty) ms.Write(bytes);
            }
        }
        await resp.SendJsonAsync(200, new { content = Encoding.UTF8.GetString(ms.ToArray()) }, JsonOpts, ct);
    }

    // =========================================================================
    // JSON Parameter Helpers
    // =========================================================================

    /// <summary>Token ids from a client. Call this before the response starts, so that an invalid id gives an error status also for a stream.</summary>
    private static int[] ParseTokenIds(JsonElement array, LoadedModel model)
    {
        var ids = array.EnumerateArray().Select(e => e.ValueKind == JsonValueKind.Number && e.TryGetInt32(out var id)
            ? id
            : throw new ArgumentException($"invalid token id {e.GetRawText()}")).ToArray();
        GenerationRunner.CheckTokenIds(ids, model);
        return ids;
    }

    private (SamplingParams Sampling, int? NumCtx, int? NumGpu, int? NumThread, int? NumBatch) ParseOllamaOptions(JsonElement root, SamplingParams baseParams)
    {
        var s = baseParams?.Clone() ?? new SamplingParams();
        int? numCtx = null, numGpu = null, numThread = null, numBatch = null;

        if (!root.TryGetProperty("options", out var opts) || opts.ValueKind != JsonValueKind.Object)
            return (s, numCtx, numGpu, numThread, numBatch);

        if (TryGetFloat(opts, "temperature", out var temp)) s.Temperature = temp;
        if (TryGetInt(opts, "top_k", out var topK)) s.TopK = topK;
        if (TryGetFloat(opts, "top_p", out var topP)) s.TopP = topP;
        if (TryGetFloat(opts, "min_p", out var minP)) s.MinP = minP;
        if (TryGetFloat(opts, "typical_p", out var typP)) s.TypicalP = typP;
        if (TryGetFloat(opts, "repeat_penalty", out var rp)) s.RepeatPenalty = rp;
        if (TryGetInt(opts, "repeat_last_n", out var rln)) s.RepeatLastN = rln;
        if (TryGetFloat(opts, "presence_penalty", out var pp)) s.PresencePenalty = pp;
        if (TryGetFloat(opts, "frequency_penalty", out var fp)) s.FrequencyPenalty = fp;
        if (TryGetInt(opts, "mirostat", out var mir)) s.Mirostat = mir;
        if (TryGetFloat(opts, "mirostat_tau", out var tau)) s.MirostatTau = tau;
        if (TryGetFloat(opts, "mirostat_eta", out var eta)) s.MirostatEta = eta;
        if (TryGetLong(opts, "seed", out var seed)) s.Seed = seed;
        if (TryGetInt(opts, "num_predict", out var np)) s.MaxTokens = GetLimit(np);
        if (TryGetInt(opts, "num_ctx", out var nc)) numCtx = nc;
        if (TryGetInt(opts, "num_gpu", out var ng)) numGpu = ng;
        if (TryGetInt(opts, "num_thread", out var nt)) numThread = nt;
        if (TryGetInt(opts, "num_batch", out var nb)) numBatch = nb;
        ReadStopSequences(opts, "stop", s.StopSequences);
        return (s, numCtx, numGpu, numThread, numBatch);
    }

    /// <summary>Sampling values of a request that contains none.</summary>
    private SamplingParams CreateDefaultSampling(LoadedModel loaded) => SamplingPreset.CreateFor(loaded);

    private void Report(FittedPrompt prompt)
    {
        if (prompt.CutTokens > 0) Console.Error.WriteLine(prompt.CutWarning);
        else if (prompt.RemovedMessages > 0 && _verbose) Console.Error.WriteLine(prompt.RemovalNote);
    }

    /// <summary>
    /// The token limit for a request with this <paramref name="limit"/>. A negative number asks for no limit. It replaces the limit of the Modelfile, as in Ollama, but not the option -n of the server,
    /// as in llama-server.
    /// </summary>
    private int GetLimit(int limit) => limit >= 0 ? limit : SamplingPreset.OptionLimit;

    /// <summary>Set the output format of a request: a JSON schema, or any JSON. It replaces the grammar and the format of the server options. A grammar in the same request has priority, so read it after this.</summary>
    private static void SetOutputFormat(SamplingParams s, string schema, bool anyJson = false) =>
        (s.GrammarText, s.JsonSchemaText, s.JsonFormat) = (null, schema, anyJson);

    private static void ApplyOllamaFormat(JsonElement root, SamplingParams s)
    {
        if (!root.TryGetProperty("format", out var fmt)) return;
        if (fmt.ValueKind == JsonValueKind.String && string.Equals(fmt.GetString(), "json", StringComparison.OrdinalIgnoreCase))
            SetOutputFormat(s, null, anyJson: true);
        else if (fmt.ValueKind == JsonValueKind.Object)
            SetOutputFormat(s, fmt.GetRawText());
    }

    private static void ApplyOpenAiResponseFormat(JsonElement root, SamplingParams s)
    {
        if (!root.TryGetProperty("response_format", out var rf) || rf.ValueKind != JsonValueKind.Object) return;
        var type = GetString(rf, "type");
        if (string.Equals(type, "text", StringComparison.OrdinalIgnoreCase))
        {
            (s.JsonSchemaText, s.JsonFormat) = (null, false); // as in llama-server, a grammar of the options stays active
        }
        else if (string.Equals(type, "json_object", StringComparison.OrdinalIgnoreCase))
        {
            SetOutputFormat(s, null, anyJson: true);
        }
        else if (string.Equals(type, "json_schema", StringComparison.OrdinalIgnoreCase))
        {
            if (rf.TryGetProperty("json_schema", out var js))
            {
                if (js.ValueKind == JsonValueKind.Object && js.TryGetProperty("schema", out var inner))
                    SetOutputFormat(s, inner.GetRawText());
                else if (js.ValueKind == JsonValueKind.Object)
                    SetOutputFormat(s, js.GetRawText());
            }
        }
    }

    // The options and the Modelfile can set each value, so a request must be able to replace each value, also those that the OpenAI API does not have. llama-server does the same.
    private SamplingParams ParseLlamaServerSampling(JsonElement root, SamplingParams s)
    {
        if (TryGetFloat(root, "temperature", out var temp)) s.Temperature = temp;
        if (TryGetInt(root, "top_k", out var topK)) s.TopK = topK;
        if (TryGetFloat(root, "top_p", out var topP)) s.TopP = topP;
        if (TryGetFloat(root, "min_p", out var minP)) s.MinP = minP;
        if (TryGetFloat(root, "typical_p", out var typP)) s.TypicalP = typP;
        if (TryGetFloat(root, "repeat_penalty", out var rp)) s.RepeatPenalty = rp;
        if (TryGetInt(root, "repeat_last_n", out var rln)) s.RepeatLastN = rln;
        if (TryGetFloat(root, "presence_penalty", out var pp)) s.PresencePenalty = pp;
        if (TryGetFloat(root, "frequency_penalty", out var fp)) s.FrequencyPenalty = fp;
        if (TryGetInt(root, "mirostat", out var mir)) s.Mirostat = mir;
        if (TryGetFloat(root, "mirostat_tau", out var tau)) s.MirostatTau = tau;
        if (TryGetFloat(root, "mirostat_eta", out var eta)) s.MirostatEta = eta;
        if (TryGetLong(root, "seed", out var seed)) s.Seed = seed;
        // The first of these names that is in the request, as in llama-server.
        if (TryGetInt(root, "n_predict", out var limit) || TryGetInt(root, "max_completion_tokens", out limit) || TryGetInt(root, "max_tokens", out limit)) s.MaxTokens = GetLimit(limit);

        if (root.TryGetProperty("json_schema", out var jsEl))
        {
            var schema = jsEl.ValueKind == JsonValueKind.Object ? jsEl.GetRawText() : GetString(root, "json_schema");
            if (!string.IsNullOrWhiteSpace(schema)) SetOutputFormat(s, schema);
        }
        var grammar = GetString(root, "grammar");
        if (!string.IsNullOrWhiteSpace(grammar)) s.GrammarText = grammar;
        ReadStopSequences(root, "stop", s.StopSequences);
        return s;
    }

    private static object BuildLlamaTimings(GenerationResult r)
    {
        var ppMs = r.PromptEvalDurationNs / 1_000_000.0;
        var tgMs = r.EvalDurationNs / 1_000_000.0;
        return new
        {
            prompt_n = r.PromptEvalCount,
            prompt_ms = ppMs,
            prompt_per_token_ms = r.PromptEvalCount > 0 ? ppMs / r.PromptEvalCount : 0,
            prompt_per_second = ppMs > 0 ? r.PromptEvalCount / (ppMs / 1000.0) : 0,
            predicted_n = r.EvalCount,
            predicted_ms = tgMs,
            predicted_per_token_ms = r.EvalCount > 0 ? tgMs / r.EvalCount : 0,
            predicted_per_second = tgMs > 0 ? r.EvalCount / (tgMs / 1000.0) : 0,
            draft_n = r.DraftedCount > 0 ? r.DraftedCount : (int?)null, // As in llama-server: no fields if there was no draft
            draft_n_accepted = r.DraftedCount > 0 ? r.DraftAcceptedCount : (int?)null
        };
    }

    private static List<ChatMessage> ParseMessages(JsonElement root)
    {
        var list = new List<ChatMessage>();
        if (!root.TryGetProperty("messages", out var msgsEl) || msgsEl.ValueKind != JsonValueKind.Array)
            return list;

        foreach (var item in msgsEl.EnumerateArray())
        {
            var role = GetString(item, "role") ?? "user";
            var content = string.Empty;
            if (item.TryGetProperty("content", out var cEl))
            {
                if (cEl.ValueKind == JsonValueKind.String)
                {
                    content = cEl.GetString() ?? string.Empty;
                }
                else if (cEl.ValueKind == JsonValueKind.Array)
                {
                    // OpenAI multi-part message content array: extract text blocks.
                    var sb = new StringBuilder();
                    foreach (var part in cEl.EnumerateArray())
                        if (part.ValueKind == JsonValueKind.Object && part.TryGetProperty("text", out var t) && t.ValueKind == JsonValueKind.String)
                            sb.Append(t.GetString());
                    content = sb.ToString();
                }
            }
            list.Add(new ChatMessage(role, content));
        }
        return list;
    }

    private static TimeSpan? ParseKeepAliveElement(JsonElement root, string prop)
    {
        if (!root.TryGetProperty(prop, out var el)) return null;
        if (el.ValueKind == JsonValueKind.String)
            return LoadedModel.ParseKeepAlive(el.GetString(), LoadedModel.GetDefaultKeepAlive());
        if (el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out var secs))
            return LoadedModel.ToKeepAlive(secs);
        return null;
    }

    private static void ReadStopSequences(JsonElement obj, string prop, List<string> target)
    {
        if (!obj.TryGetProperty(prop, out var el)) return;
        if (el.ValueKind == JsonValueKind.String)
        {
            var s = el.GetString();
            if (!string.IsNullOrEmpty(s)) target.Add(s);
        }
        else if (el.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in el.EnumerateArray())
                if (item.ValueKind == JsonValueKind.String && !string.IsNullOrEmpty(item.GetString()))
                    target.Add(item.GetString());
        }
    }

    /// <summary>The model of a request. The Ollama program sends the name of a model to delete, to pull or to show in "name", together with an empty "model".</summary>
    private static string GetModelName(JsonElement request) => GetString(request, "model") is { Length: > 0 } model ? model : GetString(request, "name");

    private static string GetString(JsonElement obj, string prop)
        => obj.ValueKind == JsonValueKind.Object && obj.TryGetProperty(prop, out var el) && el.ValueKind == JsonValueKind.String
            ? el.GetString()
            : null;

    private static bool GetBool(JsonElement obj, string prop, bool fallback)
        => obj.ValueKind == JsonValueKind.Object && obj.TryGetProperty(prop, out var el) && el.ValueKind is JsonValueKind.True or JsonValueKind.False
            ? el.GetBoolean()
            : fallback;

    /// <summary>The text of a value in a Modelfile: 8192 also for 8192.0, because an integer parameter has no other form.</summary>
    private static string ToParameter(JsonElement value) =>
        value.ValueKind == JsonValueKind.Number && !value.TryGetInt64(out _) && value.GetDouble() is var number && Math.Abs(number) < 1e15 && number == Math.Truncate(number)
            ? ((long)number).ToString(CultureInfo.InvariantCulture)
            : value.ToString();

    private static bool TryGetInt(JsonElement obj, string prop, out int value)
    {
        var isNumber = TryGetLong(obj, prop, out var number);
        value = int.CreateSaturating(number);
        return isNumber;
    }

    /// <summary>
    /// Read an integer field. As in Ollama and llama-server, 5.0 and 1e1 are integers and 5.7 loses its fraction. A number outside the range gives the nearest limit.
    /// </summary>
    private static bool TryGetLong(JsonElement obj, string prop, out long value)
    {
        value = 0;
        if (!obj.TryGetProperty(prop, out var el) || el.ValueKind != JsonValueKind.Number) return false;
        if (!el.TryGetInt64(out value)) value = long.CreateSaturating(el.GetDouble()); // Only here, because a double does not contain each integer above 2^53.
        return true;
    }

    private static bool TryGetFloat(JsonElement obj, string prop, out float value)
    {
        if (obj.TryGetProperty(prop, out var el) && el.ValueKind == JsonValueKind.Number && el.TryGetSingle(out value))
            return true;
        value = 0;
        return false;
    }
}
