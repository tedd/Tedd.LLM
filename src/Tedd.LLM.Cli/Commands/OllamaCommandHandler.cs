// Purpose: Ollama-compatible CLI subcommand handler (serve, start, run, pull, create, list/ls, show, ps, cp, rm, stop, push).
// Responsibilities: provide exact Ollama CLI ergonomics with seamless fallback between running server (OLLAMA_HOST) and zero-daemon in-process execution.
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Cli.Server;
using Tedd.LLM.Cli.Templates;

namespace Tedd.LLM.Cli.Commands;

public static class OllamaCommandHandler
{
    public static async Task<int> ExecuteAsync(string command, string[] args, bool llamaServerDefaults, CancellationToken ct)
    {
        return command.ToLowerInvariant() switch
        {
            "serve" or "start" or "server" => await RunServeAsync(args, llamaServerDefaults || command.Equals("server", StringComparison.OrdinalIgnoreCase), ct),
            "run" => await RunInteractiveOrPromptAsync(args, ct),
            "pull" => await RunPullAsync(args, ct),
            "create" => await RunCreateAsync(args, ct),
            "list" or "ls" => await RunListAsync(ct),
            "show" => await RunShowAsync(args, ct),
            "ps" => await RunPsAsync(ct),
            "cp" => await RunCopyAsync(args, ct),
            "rm" => await RunRemoveAsync(args, ct),
            "stop" => await RunStopAsync(args, ct),
            "push" => RunPush(args),
            _ => throw new ArgumentException($"Unknown command '{command}'.")
        };
    }

    public static async Task<int> RunServeAsync(string[] args, bool llamaServerMode, CancellationToken ct)
    {
        var opts = LlamaCliOptions.Parse(args);
        if (opts.ShowHelp)
        {
            PrintServeHelp(llamaServerMode);
            return 0;
        }

        var defaultPort = llamaServerMode ? 8080 : 11434;
        var (host, port) = LlamaCliOptions.ResolveListenAddress(opts.Host, opts.Port, defaultPort);

        var kvCache = KvCacheSettings.ResolveFromEnvironment(opts.KvCache, opts.Quiet);
        var store = new ModelStore();
        store.EnsureDirectories();
        using var manager = new ModelManager(store, opts.ContextSize, opts.GpuLayers, opts.Threads, opts.ThreadsBatch, kvCache, opts.Parallel, opts.Repack, opts.CacheRamMib)
        {
            Draft = new DraftModelSettings(opts.UseDraftModel),
            // The time of a reply tells its client something about the replies that lookup has learned. Clients on other computers can be other persons.
            ShareLookup = opts.ShareLookup ?? MiniHttpServer.IsLocalOnly(host)
        };

        // Preload model if specified (-m or -hf, common for llama-server drop-in usage).
        var preloadRef = opts.Model;
        if (string.IsNullOrWhiteSpace(preloadRef) && !string.IsNullOrWhiteSpace(opts.HfRepo))
            preloadRef = opts.HfRepo.StartsWith("hf.co/", StringComparison.OrdinalIgnoreCase) ? opts.HfRepo : "hf.co/" + opts.HfRepo;

        if (!string.IsNullOrWhiteSpace(preloadRef))
        {
            if (store.Resolve(preloadRef) == null && !File.Exists(preloadRef))
            {
                Console.Error.WriteLine($"Pulling '{preloadRef}'...");
                var puller = new ModelPuller(store);
                await puller.PullAsync(preloadRef, PrintCliPullProgress, ct);
                Console.Error.WriteLine();
            }

            if (opts.DraftModel != null) manager.Draft = manager.Draft with { File = opts.DraftModel, ModelPath = store.Resolve(preloadRef)?.ModelPath };
            var keepForever = TimeSpan.FromMilliseconds(-1);
            using var use = await manager.GetOrLoadAsync(preloadRef, opts.ContextSize, opts.GpuLayers, opts.Threads, keepForever, ct);
            var loaded = use.Model;
            // The name of a model file has no directory, thus it is not sufficient to find a file outside of the working directory.
            manager.DefaultModelName = store.Resolve(loaded.Entry.Name)?.ModelPath == loaded.Entry.ModelPath ? loaded.Entry.Name : preloadRef;
            if (!opts.Quiet)
                Console.Error.WriteLine($"Loaded model: {loaded.Entry.Name} ({loaded.PlacementDescription}, ctx={loaded.ContextLength})");
        }
        else if (opts.DraftModel != null) throw new ArgumentException("The option -md needs the model that the draft model is for (-m or -hf).");

        var slotSavePath = opts.SlotSavePath ?? Environment.GetEnvironmentVariable("LLAMA_ARG_SLOT_SAVE_PATH");
        await using var server = new ApiServer(manager, host, port, opts.ApiKey, opts.Verbose, slotSavePath)
        {
            Lookup = opts.Lookup,
            SelectLogits = opts.SelectLogits,
            SamplingPreset = new SamplingPreset(opts.KvCache.Compatibility, opts.SamplingArguments)
        };
        server.Start();

        if (!opts.Quiet)
        {
            Console.Error.WriteLine($"Tedd.LLM server v{ApiServer.ServerVersion} listening on {server.BaseUrl}");
            Console.Error.WriteLine($"  Ollama API:  {server.BaseUrl}/api/generate, /api/chat, /api/tags, /api/ps");
            Console.Error.WriteLine($"  OpenAI API:  {server.BaseUrl}/v1/chat/completions, /v1/completions, /v1/models");
            Console.Error.WriteLine($"  llama.cpp:   {server.BaseUrl}/completion, /tokenize, /detokenize, /health");
            Console.Error.WriteLine($"  Models dir:  {store.PrimaryRoot}");
        }

        try
        {
            await Task.Delay(Timeout.Infinite, ct);
        }
        catch (OperationCanceledException) { }

        if (!opts.Quiet)
            Console.Error.WriteLine("Shutting down server...");
        return 0;
    }

    private static async Task<int> RunInteractiveOrPromptAsync(string[] args, CancellationToken ct)
    {
        if (args.Length == 0 || args[0] is "-h" or "--help")
        {
            Console.WriteLine("Usage: tedd-llm run <model|path.gguf> [prompt] [options]");
            Console.WriteLine("Options: --verbose, --insecure, --format json, --raw, --keepalive <dur>, --hidethinking, --think, --no-think, --no-lookup, --no-logit-selection,");
            Console.WriteLine("         -md/--model-draft <path.gguf>, --no-draft,");
            Console.WriteLine("         -c/--ctx-size <n>, -t/--threads <n>, -ngl <n>, -cram/--cache-ram <MiB>, --temp <f>, --top-k <n>, --top-p <f>, --min-p <f>, --repeat-penalty <f>, -n <n>, --seed <n>, --system <msg>,");
            Console.WriteLine("         -ctk/--cache-type-k <f32|f16>, -ctv/--cache-type-v <f32|f16>, --compat <none|ollama|llama.cpp>");
            PrintKvCacheHelp();
            PrintSamplingHelp("option");
            return args.Length == 0 ? 1 : 0;
        }

        string modelRef = null;
        var promptParts = new List<string>();
        var samplingArgs = new SamplingArguments();
        int? ctxSize = null, threads = null, gpuLayers = null;
        long? cacheRamMib = null;
        string systemPrompt = null;
        var kvArgs = new KvCacheArguments();
        bool verbose = false, insecure = false, raw = false, hideThinking = false, lookup = true, selectLogits = true;
        bool? think = null;
        var draft = new DraftModelSettings();

        for (var i = 0; i < args.Length; i++)
        {
            var a = args[i];
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"Missing value for '{a}'.");
            switch (a)
            {
                case "--verbose": verbose = true; break;
                case "--insecure": insecure = true; break;
                case "--nowordwrap": break;
                case "--raw": raw = true; break;
                case "--lookup": lookup = true; break;
                case "--no-lookup": lookup = false; break;
                case "-md": case "--model-draft": case "--spec-draft-model": draft = draft with { File = Next() }; break;
                case "--no-draft": draft = draft with { Enabled = false }; break;
                case "--logit-selection": selectLogits = true; break;
                case "--no-logit-selection": selectLogits = false; break;
                case "--hidethinking": case "--hide-thinking": hideThinking = true; break;
                case "--think": think = true; break;
                case "--no-think": think = false; break;
                case "--keepalive": _ = Next(); break;
                case "--format":
                {
                    var f = Next();
                    if (string.Equals(f, "json", StringComparison.OrdinalIgnoreCase)) samplingArgs.Add(true, (s, v) => s.JsonFormat = v);
                    else if (f.TrimStart().StartsWith('{')) samplingArgs.Add(f, (s, v) => s.JsonSchemaText = v);
                    break;
                }
                case "-c": case "--ctx-size": ctxSize = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "-t": case "--threads": threads = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "-cram": case "--cache-ram": cacheRamMib = long.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "-ngl": case "--n-gpu-layers": case "--gpu-layers":
                {
                    var v = Next().Trim().ToLowerInvariant();
                    gpuLayers = v is "all" or "auto" ? -1 : int.Parse(v, CultureInfo.InvariantCulture);
                    break;
                }
                case "--temp": case "--temperature": samplingArgs.Set("temperature", Next()); break;
                case "--top-k": samplingArgs.Set("top_k", Next()); break;
                case "--top-p": samplingArgs.Set("top_p", Next()); break;
                case "--min-p": samplingArgs.Set("min_p", Next()); break;
                case "--repeat-penalty": samplingArgs.Set("repeat_penalty", Next()); break;
                case "--seed": case "-s": samplingArgs.Set("seed", Next()); break;
                case "-n": case "--num-predict": case "--n-predict": samplingArgs.Set("num_predict", Next()); break;
                case "--system": case "-sys": systemPrompt = Next(); break;
                case "--grammar": samplingArgs.Add(Next(), (s, v) => s.GrammarText = v); break;
                case "--grammar-file": samplingArgs.Add(await File.ReadAllTextAsync(Next(), ct), (s, v) => s.GrammarText = v); break;
                case "-j": case "--json-schema": samplingArgs.Add(Next(), (s, v) => s.JsonSchemaText = v); break;
                default:
                    if (kvArgs.TryConsume(a, Next)) break;
                    if (a.StartsWith('-'))
                        throw new ArgumentException($"Unknown option '{a}' for 'run'.");
                    if (modelRef == null) modelRef = a;
                    else promptParts.Add(a);
                    break;
            }
        }

        if (string.IsNullOrWhiteSpace(modelRef))
        {
            Console.Error.WriteLine("Error: model name or GGUF file path is required.");
            return 1;
        }

        var kvCache = KvCacheSettings.ResolveFromEnvironment(kvArgs);
        var samplingPreset = new SamplingPreset(kvArgs.Compatibility, samplingArgs);
        var store = new ModelStore();
        var entry = store.Resolve(modelRef);
        if (entry == null)
        {
            if (modelRef.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            {
                Console.Error.WriteLine($"Error: GGUF model file not found: '{modelRef}'");
                return 1;
            }

            Console.Error.WriteLine($"pulling {modelRef}...");
            var puller = new ModelPuller(store, insecure);
            entry = await puller.PullAsync(modelRef, PrintCliPullProgress, ct);
            Console.Error.WriteLine();
        }

        // The priority is /set, option, Modelfile of the model. The sampling values follow after the load.
        (int? Context, int? GpuLayers, int? Threads) FindEngineValues(LocalModelEntry model)
        {
            int? Find(string name, int? option) => ParsedModelfile.GetInt(samplingArgs.Parameters, name) ?? option ?? ParsedModelfile.GetInt(model.Parameters, name);
            return (Find("num_ctx", ctxSize), Find("num_gpu", gpuLayers), Find("num_thread", threads));
        }

        LoadedModel LoadModel(LocalModelEntry model)
        {
            var values = FindEngineValues(model);
            return LoadedModel.Load(model, values.Context, values.GpuLayers, values.Threads, null, TimeSpan.FromMilliseconds(-1), kvCache, draft: draft, cacheRamMib: cacheRamMib);
        }

        systemPrompt ??= entry.SystemPrompt;
        draft = draft with { ModelPath = entry.ModelPath }; // Not for the models of /load
        using var loaded = LoadModel(entry);
        var sampling = samplingPreset.CreateFor(loaded);
        if (verbose)
            Console.Error.WriteLine($"Loaded {entry.Name} [{loaded.PlacementDescription}, ctx={loaded.ContextLength}] in {loaded.LoadDurationNs / 1e6:F1} ms");

        // Determine if single-shot (CLI prompt or piped stdin) vs interactive REPL.
        string pipedStdin = null;
        if (Console.IsInputRedirected)
            pipedStdin = await Console.In.ReadToEndAsync(ct);

        var cliPrompt = string.Join(' ', promptParts);
        if (!string.IsNullOrEmpty(cliPrompt) || !string.IsNullOrEmpty(pipedStdin))
        {
            var combined = string.IsNullOrEmpty(pipedStdin)
                ? cliPrompt
                : string.IsNullOrEmpty(cliPrompt) ? pipedStdin : $"{pipedStdin} {cliPrompt}"; // The order of Ollama. If the prompt is too long, its end stays.

            var (res, _) = await RunSingleTurnAsync(loaded, [new ChatMessage("user", combined)], systemPrompt, entry.Template, sampling, raw, lookup, selectLogits, think, hideThinking, false, ct);
            Console.WriteLine();
            ReportFullContext(res, sampling);
            if (verbose) PrintOllamaVerboseStats(res);
            return 0;
        }

        // Interactive Ollama REPL.
        var activeModel = loaded;
        var history = new List<ChatMessage>(entry.Messages);
        var activeSystem = systemPrompt;
        var activeTemplate = entry.Template;
        var activeSampling = sampling;
        var keepHistory = !string.Equals(Environment.GetEnvironmentVariable("OLLAMA_NOHISTORY"), "1", StringComparison.Ordinal);

        var removalReported = false;

        // The messages of the model are a part of each chat.
        void ClearHistory()
        {
            removalReported = false;
            history.Clear();
            history.AddRange(activeModel.Entry.Messages);
        }

        void Activate(LocalModelEntry model)
        {
            var next = LoadModel(model); // After an error, the chat continues with the current model.
            activeModel.Dispose();
            activeModel = next;
        }

        // The memory is possibly not sufficient for two copies of one model.
        void Reload()
        {
            var model = activeModel.Entry;
            activeModel.Dispose();
            activeModel = LoadModel(model);
        }

        Console.Error.WriteLine($"Running {activeModel.Entry.Name} ({activeModel.PlacementDescription}, ctx={activeModel.ContextLength})");
        Console.Error.WriteLine("Send a message (/? for help, /bye to exit)");

        try
        {
            while (!ct.IsCancellationRequested)
            {
                Console.Write(">>> ");
                var input = ReadReplInput();
                if (input == null) break;
                var trimmed = input.Trim();
                if (trimmed.Length == 0) continue;

                if (trimmed.StartsWith('/'))
                {
                    if (trimmed is "/bye" or "/exit" or "/quit") break;
                    if (trimmed is "/?" or "/help") { PrintReplHelp(); continue; }
                    if (trimmed == "/clear")
                    {
                        ClearHistory();
                        Console.Error.WriteLine("Cleared session context");
                        continue;
                    }
                    if (trimmed.StartsWith("/set ", StringComparison.OrdinalIgnoreCase))
                    {
                        var (values, previous) = (FindEngineValues(activeModel.Entry), new Dictionary<string, List<string>>(samplingArgs.Parameters));
                        HandleReplSet(trimmed[5..].Trim(), samplingArgs, ref activeSystem, ref activeTemplate, ref verbose, ref keepHistory, ref think);
                        if (FindEngineValues(activeModel.Entry) != values)
                        {
                            try
                            {
                                Reload();
                                Console.Error.WriteLine($"Loaded the model again ({activeModel.PlacementDescription}, ctx={activeModel.ContextLength})");
                            }
                            catch (Exception ex) when (ex is not OperationCanceledException)
                            {
                                foreach (var name in new[] { "num_ctx", "num_gpu", "num_thread" })
                                {
                                    samplingArgs.Parameters.Remove(name);
                                    if (previous.TryGetValue(name, out var value)) samplingArgs.Parameters[name] = value;
                                }
                                Console.Error.WriteLine($"Error: cannot load the model with this parameter. {ex.Message}");
                                Reload();
                            }
                        }
                        activeSampling = samplingPreset.CreateFor(activeModel);
                        continue;
                    }
                    if (trimmed.StartsWith("/show", StringComparison.OrdinalIgnoreCase))
                    {
                        var sub = trimmed.Length > 5 ? trimmed[5..].Trim() : "info";
                        if (sub.Equals("parameters", StringComparison.OrdinalIgnoreCase) && samplingArgs.Parameters.Count > 0)
                        {
                            Console.WriteLine("Parameters of this chat:");
                            PrintParameters(samplingArgs.Parameters);
                            Console.WriteLine("Parameters of the model:");
                        }
                        PrintModelShow(activeModel.Entry, sub);
                        continue;
                    }
                    if (trimmed.Equals("/save", StringComparison.OrdinalIgnoreCase) || trimmed.StartsWith("/save ", StringComparison.OrdinalIgnoreCase))
                    {
                        if (trimmed[5..].Split((char[])null, StringSplitOptions.RemoveEmptyEntries) is not [var saveName])
                        {
                            Console.Error.WriteLine("Usage: /save <model>");
                            continue;
                        }
                        try
                        {
                            // Only the values that the user set. The new model gets all others from its parent, and the defaults stay those of the program.
                            var parent = activeModel.Entry;
                            var mf = new ParsedModelfile { From = store.GetReference(parent), System = activeSystem, Template = activeTemplate };
                            foreach (var (name, values) in samplingArgs.Parameters) mf.Parameters[name] = values;
                            // The stop sequences of all sources apply together in the chat, but in the store a new list replaces that of the parent.
                            if (mf.Parameters.TryGetValue("stop", out var stops) && parent.Parameters.TryGetValue("stop", out var inherited))
                                mf.Parameters["stop"] = [.. inherited.Union(stops)];
                            store.CreateFromModelfile(saveName, mf);
                            Console.Error.WriteLine($"Created new model '{saveName}'");
                            if (mf.Parameters.Count > 0)
                                Console.Error.WriteLine($"Saved parameters: {string.Join(", ", mf.Parameters.SelectMany(p => p.Value.Select(v => $"{p.Key} {v}")))}");
                            if ((ctxSize ?? threads ?? gpuLayers) != null)
                                Console.Error.WriteLine("The options -c, -t and -ngl are not saved. To save such a value, set the parameter num_ctx, num_thread or num_gpu.");
                            if (activeSampling.JsonFormat || activeSampling.JsonSchemaText != null || activeSampling.GrammarText != null || think != null)
                                Console.Error.WriteLine("The output format, the grammar and the thinking mode are not a part of a model, thus they are not saved.");
                        }
                        catch (Exception ex) when (ex is not OperationCanceledException)
                        {
                            Console.Error.WriteLine($"Error: cannot create the model '{saveName}'. {ex.Message}"); // The chat continues.
                        }
                        continue;
                    }
                    if (trimmed.StartsWith("/load ", StringComparison.OrdinalIgnoreCase))
                    {
                        var newName = trimmed[6..].Trim();
                        var newEntry = store.Resolve(newName);
                        if (newEntry == null)
                        {
                            Console.Error.WriteLine($"Error: model '{newName}' not found.");
                            continue;
                        }
                        try { Activate(newEntry); }
                        catch (Exception ex) when (ex is not OperationCanceledException)
                        {
                            Console.Error.WriteLine($"Error: cannot load the model '{newName}'. {ex.Message}");
                            continue;
                        }
                        ClearHistory();
                        activeSystem = newEntry.SystemPrompt;
                        activeTemplate = newEntry.Template;
                        activeSampling = samplingPreset.CreateFor(activeModel);
                        Console.Error.WriteLine($"Loaded model '{newEntry.Name}' ({activeModel.PlacementDescription})");
                        continue;
                    }
                    Console.Error.WriteLine($"Unknown command '{trimmed}'. Type /? for help.");
                    continue;
                }

                history.Add(new ChatMessage("user", input));
                var (res, removed) = await RunSingleTurnAsync(activeModel, history, activeSystem, activeTemplate, activeSampling, raw, lookup, selectLogits, think, hideThinking, !removalReported, ct);
                removalReported |= removed;
                Console.WriteLine();
                Console.WriteLine();
                ReportFullContext(res, activeSampling);
                if (verbose) PrintOllamaVerboseStats(res);

                if (keepHistory)
                    history.Add(new ChatMessage("assistant", res.Content));
                else
                    ClearHistory();
            }
        }
        finally
        {
            activeModel.Dispose();
        }

        return 0;
    }

    private static void ReportFullContext(GenerationResult result, SamplingParams sampling)
    {
        if (result.DoneReason == "length" && sampling.MaxTokens < 0) Console.Error.WriteLine("The context is full, thus the reply is not complete. Use a larger context (-c or /set parameter num_ctx).");
    }

    /// <summary>Generate the reply. The second value is true if the oldest messages are not in the prompt.</summary>
    private static async Task<(GenerationResult Result, bool HasRemovedMessages)> RunSingleTurnAsync(
        LoadedModel loaded,
        IReadOnlyList<ChatMessage> messages,
        string systemPrompt,
        string customTemplate,
        SamplingParams sampling,
        bool raw,
        bool lookup,
        bool selectLogits,
        bool? think,
        bool hideThinking,
        bool reportRemoval,
        CancellationToken ct)
    {
        var turnSampling = sampling.Clone();
        FittedPrompt prompt;
        if (raw)
        {
            prompt = PromptLimit.FitPrompt(loaded, messages.Count > 0 ? messages[^1].Content : string.Empty, null, cut: true);
        }
        else
        {
            prompt = PromptLimit.FitChat(loaded, messages, m => ChatTemplateEngine.FormatChat(loaded.Weights, m, systemPrompt, customTemplate, think: think), sampling.MaxTokens);
            var kind = ChatTemplateEngine.Detect(loaded.Weights);
            foreach (var s in ChatTemplateEngine.GetDefaultStopSequences(kind))
                turnSampling.StopSequences.Add(s);
        }

        if (prompt.CutTokens > 0) Console.Error.WriteLine(prompt.CutWarning);
        else if (prompt.RemovedMessages > 0 && reportRemoval) Console.Error.WriteLine($"{prompt.RemovalNote} A larger context (-c or /set parameter num_ctx) prevents this.");

        var inThink = false;
        var pending = string.Empty;
        var res = await GenerationRunner.GenerateAsync(loaded, new GenerationRequest
        {
            PreTokenizedContext = prompt.Tokens,
            ParseSpecial = true,
            Lookup = lookup,
            SelectLogits = selectLogits,
            Sampling = turnSampling
        }, chunk =>
        {
            if (!hideThinking)
            {
                Console.Write(chunk);
                return Task.CompletedTask;
            }

            pending += chunk;
            while (pending.Length > 0)
            {
                if (!inThink)
                {
                    var openIdx = pending.IndexOf("<think>", StringComparison.Ordinal);
                    if (openIdx >= 0)
                    {
                        if (openIdx > 0) Console.Write(pending[..openIdx]);
                        pending = pending[(openIdx + 7)..];
                        inThink = true;
                        continue;
                    }
                    var keep = Math.Min(pending.Length, 6);
                    var emit = pending.Length - keep;
                    if (emit > 0) { Console.Write(pending[..emit]); pending = pending[emit..]; }
                    break;
                }
                else
                {
                    var closeIdx = pending.IndexOf("</think>", StringComparison.Ordinal);
                    if (closeIdx >= 0)
                    {
                        pending = pending[(closeIdx + 8)..].TrimStart('\r', '\n');
                        inThink = false;
                        continue;
                    }
                    if (pending.Length > 8) pending = pending[^8..];
                    break;
                }
            }
            return Task.CompletedTask;
        }, freshlyLoaded: false, ct);

        if (hideThinking && !inThink && pending.Length > 0)
            Console.Write(pending);

        return (res, prompt.RemovedMessages > 0);
    }

    private static async Task<int> RunPullAsync(string[] args, CancellationToken ct)
    {
        var insecure = false;
        string modelRef = null;
        foreach (var a in args)
        {
            if (a == "--insecure") insecure = true;
            else if (a is "-h" or "--help")
            {
                Console.WriteLine("Usage: tedd-llm pull <model|hf.co/owner/repo[:quant]|https://.../model.gguf> [--insecure]");
                return 0;
            }
            else if (!a.StartsWith('-')) modelRef = a;
        }

        if (string.IsNullOrWhiteSpace(modelRef))
        {
            Console.Error.WriteLine("Error: model name is required.");
            return 1;
        }

        var store = new ModelStore();
        var puller = new ModelPuller(store, insecure);
        await puller.PullAsync(modelRef, PrintCliPullProgress, ct);
        Console.Error.WriteLine();
        return 0;
    }

    private static async Task<int> RunCreateAsync(string[] args, CancellationToken ct)
    {
        string modelName = null;
        string modelfilePath = "Modelfile";
        for (var i = 0; i < args.Length; i++)
        {
            var a = args[i];
            if (a is "-f" or "--file")
            {
                if (i + 1 >= args.Length) throw new ArgumentException("Missing path after -f.");
                modelfilePath = args[++i];
            }
            else if (a is "-q" or "--quantize")
            {
                if (i + 1 < args.Length) i++; // accepted for drop-in flag parity
            }
            else if (a is "-h" or "--help")
            {
                Console.WriteLine("Usage: tedd-llm create <model> -f <Modelfile>");
                return 0;
            }
            else if (!a.StartsWith('-'))
            {
                modelName = a;
            }
        }

        if (string.IsNullOrWhiteSpace(modelName))
        {
            Console.Error.WriteLine("Error: model name is required. Usage: tedd-llm create <model> -f <Modelfile>");
            return 1;
        }
        if (!File.Exists(modelfilePath))
        {
            Console.Error.WriteLine($"Error: Modelfile not found: '{modelfilePath}'");
            return 1;
        }

        var fullMfPath = Path.GetFullPath(modelfilePath);
        var mfText = await File.ReadAllTextAsync(fullMfPath, ct);

        // If a server is already running on OLLAMA_HOST, forward create so remote/custom-dir servers update seamlessly.
        using var client = new OllamaHttpClient(OllamaHttpClient.ResolveClientBaseUrl());
        if (await client.IsReachableAsync(ct))
        {
            await client.PostNdjsonAsync("/api/create", new
            {
                model = modelName,
                name = modelName,
                modelfile = mfText,
                path = fullMfPath,
                stream = true
            }, el =>
            {
                if (el.TryGetProperty("status", out var st))
                    Console.WriteLine(st.GetString());
            }, ct);
            return 0;
        }

        var store = new ModelStore();
        var mf = ModelfileParser.Parse(mfText);
        Console.WriteLine("reading model metadata");
        var entry = store.CreateFromModelfile(modelName, mf, Path.GetDirectoryName(fullMfPath));
        Console.WriteLine($"writing manifest ({entry.Name})");
        Console.WriteLine("success");
        return 0;
    }

    private static async Task<int> RunListAsync(CancellationToken ct)
    {
        using var client = new OllamaHttpClient(OllamaHttpClient.ResolveClientBaseUrl());
        if (await client.IsReachableAsync(ct))
        {
            using var doc = await client.GetJsonAsync("/api/tags", ct);
            Console.WriteLine($"{"NAME",-40} {"ID",-14} {"SIZE",-12} {"MODIFIED"}");
            if (doc.RootElement.TryGetProperty("models", out var arr) && arr.ValueKind == JsonValueKind.Array)
            {
                foreach (var m in arr.EnumerateArray())
                {
                    var name = m.TryGetProperty("name", out var n) ? n.GetString() : "";
                    var digest = m.TryGetProperty("digest", out var d) ? d.GetString() ?? "" : "";
                    var shortId = digest.Length > 12 ? digest[..12] : digest;
                    var size = m.TryGetProperty("size", out var s) && s.TryGetInt64(out var sz) ? FormatSize(sz) : "";
                    var mod = m.TryGetProperty("modified_at", out var ma) && DateTimeOffset.TryParse(ma.GetString(), out var dt)
                        ? FormatRelativeTime(dt)
                        : "";
                    Console.WriteLine($"{name,-40} {shortId,-14} {size,-12} {mod}");
                }
            }
            return 0;
        }

        var store = new ModelStore();
        var models = store.ListModels();
        Console.WriteLine($"{"NAME",-40} {"ID",-14} {"SIZE",-12} {"MODIFIED"}");
        foreach (var m in models)
        {
            var shortId = m.Digest.Length > 12 ? m.Digest[..12] : m.Digest;
            Console.WriteLine($"{m.Name,-40} {shortId,-14} {FormatSize(m.Size),-12} {FormatRelativeTime(m.ModifiedAt)}");
        }
        return 0;
    }

    private static Task<int> RunShowAsync(string[] args, CancellationToken ct)
    {
        string modelName = null;
        string section = "info";
        foreach (var a in args)
        {
            switch (a)
            {
                case "--license": section = "license"; break;
                case "--modelfile": section = "modelfile"; break;
                case "--parameters": section = "parameters"; break;
                case "--system": section = "system"; break;
                case "--template": section = "template"; break;
                case "-h": case "--help":
                    Console.WriteLine("Usage: tedd-llm show <model> [--license|--modelfile|--parameters|--system|--template]");
                    return Task.FromResult(0);
                default:
                    if (!a.StartsWith('-')) modelName = a;
                    break;
            }
        }

        if (string.IsNullOrWhiteSpace(modelName))
        {
            Console.Error.WriteLine("Error: model name is required.");
            return Task.FromResult(1);
        }

        var store = new ModelStore();
        var entry = store.Resolve(modelName);
        if (entry == null)
        {
            Console.Error.WriteLine($"Error: model '{modelName}' not found.");
            return Task.FromResult(1);
        }

        PrintModelShow(entry, section);
        return Task.FromResult(0);
    }

    private static async Task<int> RunPsAsync(CancellationToken ct)
    {
        Console.WriteLine($"{"NAME",-35} {"ID",-14} {"SIZE",-12} {"PROCESSOR",-14} {"UNTIL"}");
        using var client = new OllamaHttpClient(OllamaHttpClient.ResolveClientBaseUrl());
        if (!await client.IsReachableAsync(ct))
            return 0;

        using var doc = await client.GetJsonAsync("/api/ps", ct);
        if (doc.RootElement.TryGetProperty("models", out var arr) && arr.ValueKind == JsonValueKind.Array)
        {
            foreach (var m in arr.EnumerateArray())
            {
                var name = m.TryGetProperty("name", out var n) ? n.GetString() : "";
                var digest = m.TryGetProperty("digest", out var d) ? d.GetString() ?? "" : "";
                var shortId = digest.Length > 12 ? digest[..12] : digest;
                var size = m.TryGetProperty("size", out var s) && s.TryGetInt64(out var sz) ? sz : 0;
                var vram = m.TryGetProperty("size_vram", out var sv) && sv.TryGetInt64(out var vr) ? vr : 0;
                var proc = vram > 0 ? "100% GPU" : "100% CPU";
                var until = m.TryGetProperty("expires_at", out var ex) ? ex.GetString() : "";
                Console.WriteLine($"{name,-35} {shortId,-14} {FormatSize(size),-12} {proc,-14} {until}");
            }
        }
        return 0;
    }

    private static Task<int> RunCopyAsync(string[] args, CancellationToken ct)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: tedd-llm cp <source> <destination>");
            return Task.FromResult(1);
        }
        var store = new ModelStore();
        if (!store.CopyModel(args[0], args[1]))
        {
            Console.Error.WriteLine($"Error: model '{args[0]}' not found.");
            return Task.FromResult(1);
        }
        Console.WriteLine($"copied '{args[0]}' to '{args[1]}'");
        return Task.FromResult(0);
    }

    private static async Task<int> RunRemoveAsync(string[] args, CancellationToken ct)
    {
        if (args.Length == 0)
        {
            Console.Error.WriteLine("Usage: tedd-llm rm <model> [model2...]");
            return 1;
        }

        using var client = new OllamaHttpClient(OllamaHttpClient.ResolveClientBaseUrl());
        var serverUp = await client.IsReachableAsync(ct);
        var store = new ModelStore();
        var exitCode = 0;

        foreach (var name in args)
        {
            if (name.StartsWith('-')) continue;
            try
            {
                if (serverUp)
                {
                    await client.DeleteJsonAsync("/api/delete", new { model = name, name }, ct);
                    Console.WriteLine($"deleted '{name}'");
                }
                else if (store.DeleteModel(name))
                {
                    Console.WriteLine($"deleted '{name}'");
                }
                else
                {
                    Console.Error.WriteLine($"Error: model '{name}' not found.");
                    exitCode = 1;
                }
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"Error deleting '{name}': {ex.Message}");
                exitCode = 1;
            }
        }
        return exitCode;
    }

    private static async Task<int> RunStopAsync(string[] args, CancellationToken ct)
    {
        if (args.Length == 0)
        {
            Console.Error.WriteLine("Usage: tedd-llm stop <model>");
            return 1;
        }

        using var client = new OllamaHttpClient(OllamaHttpClient.ResolveClientBaseUrl());
        if (!await client.IsReachableAsync(ct))
        {
            Console.Error.WriteLine("No running server found.");
            return 0;
        }

        foreach (var name in args)
        {
            await client.PostNdjsonAsync("/api/generate", new { model = name, prompt = "", keep_alive = 0, stream = false }, null, ct);
        }
        return 0;
    }

    private static int RunPush(string[] args)
    {
        Console.Error.WriteLine("Error: 'push' to remote registries is not supported by tedd-llm.");
        return 1;
    }

    private static void PrintParameters(Dictionary<string, List<string>> parameters)
    {
        foreach (var (name, values) in parameters)
            foreach (var value in values)
                Console.WriteLine($"{name,-20} {value}");
    }

    private static void PrintModelShow(LocalModelEntry entry, string section)
    {
        switch (section.ToLowerInvariant())
        {
            case "license":
                Console.WriteLine(entry.License ?? "(no license stored)");
                return;
            case "modelfile":
                Console.WriteLine(entry.ModelfileText);
                return;
            case "system":
                Console.WriteLine(entry.SystemPrompt ?? string.Empty);
                return;
            case "template":
                Console.WriteLine(entry.Template ?? string.Empty);
                return;
            case "parameters":
                PrintParameters(entry.Parameters);
                return;
            default:
                var info = ModelStore.ReadModelInfo(entry.ModelPath);
                Console.WriteLine("  Model");
                Console.WriteLine($"    architecture        {entry.Family}");
                if (!string.IsNullOrEmpty(entry.ParameterSize))
                    Console.WriteLine($"    parameters          {entry.ParameterSize}");
                if (info.TryGetValue($"{entry.Family}.context_length", out var ctx))
                    Console.WriteLine($"    context length      {ctx}");
                if (info.TryGetValue($"{entry.Family}.embedding_length", out var embd))
                    Console.WriteLine($"    embedding length    {embd}");
                if (info.TryGetValue($"{entry.Family}.block_count", out var blk))
                    Console.WriteLine($"    layers              {blk}");
                Console.WriteLine($"    quantization        {entry.QuantizationLevel}");
                Console.WriteLine($"    path                {entry.ModelPath}");
                Console.WriteLine($"    size                {FormatSize(entry.Size)}");
                if (!string.IsNullOrEmpty(entry.SystemPrompt))
                {
                    Console.WriteLine();
                    Console.WriteLine("  System");
                    Console.WriteLine($"    {entry.SystemPrompt}");
                }
                if (entry.Parameters.Count > 0)
                {
                    Console.WriteLine();
                    Console.WriteLine("  Parameters");
                    foreach (var (k, vals) in entry.Parameters)
                        foreach (var v in vals)
                            Console.WriteLine($"    {k,-20} {v}");
                }
                return;
        }
    }

    private static string ReadReplInput()
    {
        var line = Console.ReadLine();
        if (line == null) return null;
        if (!line.TrimStart().StartsWith("\"\"\"", StringComparison.Ordinal))
            return line;

        var startIdx = line.IndexOf("\"\"\"", StringComparison.Ordinal) + 3;
        var rest = line[startIdx..];
        var sameLineEnd = rest.IndexOf("\"\"\"", StringComparison.Ordinal);
        if (sameLineEnd >= 0) return rest[..sameLineEnd];

        var sb = new StringBuilder(rest);
        while (true)
        {
            Console.Write("... ");
            var next = Console.ReadLine();
            if (next == null) break;
            var endIdx = next.IndexOf("\"\"\"", StringComparison.Ordinal);
            if (endIdx >= 0)
            {
                if (sb.Length > 0) sb.Append('\n');
                sb.Append(next[..endIdx]);
                break;
            }
            if (sb.Length > 0) sb.Append('\n');
            sb.Append(next);
        }
        return sb.ToString();
    }

    private static void HandleReplSet(
        string arg,
        SamplingArguments samplingArgs,
        ref string systemPrompt,
        ref string template,
        ref bool verbose,
        ref bool keepHistory,
        ref bool? think)
    {
        var parts = arg.Split(' ', 3, StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0) return;

        switch (parts[0].ToLowerInvariant())
        {
            case "verbose": verbose = true; Console.Error.WriteLine("Set 'verbose' mode."); break;
            case "quiet": verbose = false; Console.Error.WriteLine("Set 'quiet' mode."); break;
            case "history": keepHistory = true; Console.Error.WriteLine("Enabled history."); break;
            case "nohistory": keepHistory = false; Console.Error.WriteLine("Disabled history."); break;
            case "think": think = true; Console.Error.WriteLine("Enabled thinking."); break;
            case "nothink": think = false; Console.Error.WriteLine("Disabled thinking."); break;
            case "noformat": samplingArgs.Add(false, (s, v) => { s.JsonFormat = v; s.JsonSchemaText = null; }); Console.Error.WriteLine("Cleared output format."); break;
            case "format":
                if (parts.Length >= 2 && parts[1].Equals("json", StringComparison.OrdinalIgnoreCase))
                {
                    samplingArgs.Add(true, (s, v) => s.JsonFormat = v);
                    Console.Error.WriteLine("Set format to 'json'.");
                }
                else Console.Error.WriteLine("Usage: /set format json");
                break;
            case "system":
                systemPrompt = arg.Length > 6 ? arg[6..].Trim() : string.Empty;
                Console.Error.WriteLine("Set system message.");
                break;
            case "template":
                template = arg.Length > 8 ? arg[8..].Trim() : string.Empty;
                Console.Error.WriteLine("Set prompt template.");
                break;
            case "parameter":
                if (parts.Length < 3) { Console.Error.WriteLine("Usage: /set parameter <name> <value>"); return; }
                try
                {
                    // Several words are several stop sequences, but words in quotation marks are one.
                    samplingArgs.Set(parts[1], [.. Regex.Matches(parts[2], "\"([^\"]*)\"|\\S+").Select(m => m.Groups[1].Success ? m.Groups[1].Value : m.Value)]);
                    Console.Error.WriteLine($"Set parameter '{parts[1]}' to '{parts[2]}'");
                }
                catch (ArgumentException ex)
                {
                    Console.Error.WriteLine($"Couldn't set parameter: {ex.Message}");
                }
                break;
            default:
                Console.Error.WriteLine($"Unknown /set option '{parts[0]}'.");
                break;
        }
    }

    private static void PrintReplHelp()
    {
        Console.Error.WriteLine("""
            Available Commands:
              /set parameter <key> <val>   Set temperature, top_k, top_p, min_p, typical_p, repeat_penalty, repeat_last_n, presence_penalty,
                                           frequency_penalty, mirostat, mirostat_tau, mirostat_eta, seed, num_predict, stop, num_ctx, num_gpu, num_thread
              /set system <message>        Set system prompt
              /set template <template>     Set custom prompt template
              /set format json | /set noformat
              /set think | /set nothink
              /set history | /set nohistory
              /set verbose | /set quiet
              /show info|modelfile|parameters|system|template|license
              /load <model>                Load a different model or GGUF path
              /save <model>                Save the model with the system prompt, the template and the parameters of this chat
              /clear                       Clear conversation history
              /bye                         Exit
              /?, /help                    Show this help
            Use triple quotes (\"\"\") for multiline input.
            """);
    }

    private static void PrintServeHelp(bool llamaServerMode)
    {
        Console.WriteLine(llamaServerMode
            ? "Usage: tedd-llm server [-m <model.gguf>] [--host 127.0.0.1] [--port 8080] [-c 4096] [-ngl 99] [-t <n>] [-np <n>] [-cram <MiB>] [--slot-save-path <dir>] [--no-lookup] [--no-logit-selection] [--api-key <key>]"
            : "Usage: tedd-llm serve [--host 127.0.0.1] [--port 11434] [-m <preload.gguf>] [-c 4096] [-ngl 99] [-t <n>] [-np <n>] [-cram <MiB>] [--slot-save-path <dir>] [--no-lookup] [--no-logit-selection]");
        Console.WriteLine("         [-md <draft.gguf>] [--no-draft] [-ctk|--cache-type-k <f32|f16>] [-ctv|--cache-type-v <f32|f16>] [--compat <none|ollama|llama.cpp>]");
        Console.WriteLine("Parallel: -np <n> generations run at the same time, each with the complete context (default: 4 on the CPU, 1 with GPU layers).");
        Console.WriteLine("Chat cache: -cram/--cache-ram <MiB> caches evicted conversations in host RAM and uploads them back to CPU/GPU on resume (0 = off, -1 = unlimited).");
        Console.WriteLine("            --slot-save-path <dir> enables POST /slots/{id}?action=save|restore for persistent disk checkpoints.");
        Console.WriteLine("Drafts: --no-draft does not use a draft model or the multi-token prediction (MTP) of a model.");
        Console.WriteLine("Lookup: --share-lookup learns phrases from the replies to all clients (default if only this computer can connect), --no-share-lookup only from each conversation.");
        PrintKvCacheHelp();
        PrintSamplingHelp("field of the request, option such as --temp");
        Console.WriteLine("Environment: OLLAMA_HOST, OLLAMA_MODELS, OLLAMA_KEEP_ALIVE, OLLAMA_MAX_LOADED_MODELS, OLLAMA_NUM_PARALLEL, OLLAMA_CONTEXT_LENGTH, OLLAMA_KV_CACHE_TYPE, OLLAMA_ORIGINS, LLAMA_ARG_CACHE_RAM, LLAMA_ARG_SLOT_SAVE_PATH");
    }

    /// <summary>Explain the KV cache options in the short help of run, serve/server and bench.</summary>
    internal static void PrintKvCacheHelp()
    {
        Console.WriteLine("KV cache: f16 is the default, also with --compat. f32 does not round K and V, but needs twice the memory. K and V share one type, so one of -ctk/-ctv is enough.");
        Console.WriteLine("          Priority: -ctk/-ctv, then OLLAMA_KV_CACHE_TYPE, then --compat. The Vulkan backend always uses f32.");
    }

    /// <summary>Explain the sources of the sampling values in the short help of run and serve/server.</summary>
    private static void PrintSamplingHelp(string firstSources)
    {
        Console.WriteLine($"Sampling: the priority is: {firstSources}, Modelfile, GGUF file, then the defaults: temperature 0.8, top_k 40, top_p 0.95, min_p 0.05, repeat penalty 1.1.");
        Console.WriteLine("          --compat selects the defaults of the other tool: repeat penalty 1.0, and for ollama top_p 0.9 and min_p 0.");
    }

    internal static void PrintCliPullProgress(PullProgress p)
    {
        if (p.Total is > 0 && p.Completed.HasValue)
        {
            var pct = Math.Clamp(100.0 * p.Completed.Value / p.Total.Value, 0, 100);
            Console.Error.Write($"\r{p.Status,-24} {pct,5:F1}%  {FormatSize(p.Completed.Value)} / {FormatSize(p.Total.Value)}   ");
        }
        else
        {
            Console.Error.Write($"\r{p.Status,-60}");
        }
    }

    private static void PrintOllamaVerboseStats(GenerationResult r)
    {
        var totalSec = r.TotalDurationNs / 1e9;
        var loadMs = r.LoadDurationNs / 1e6;
        var ppSec = r.PromptEvalDurationNs / 1e9;
        var tgSec = r.EvalDurationNs / 1e9;
        Console.Error.WriteLine($"total duration:       {totalSec:F3}s");
        Console.Error.WriteLine($"load duration:        {loadMs:F2}ms");
        Console.Error.WriteLine($"prompt eval count:    {r.PromptEvalCount} token(s)");
        Console.Error.WriteLine($"prompt eval duration: {ppSec * 1000:F2}ms");
        if (ppSec > 0) Console.Error.WriteLine($"prompt eval rate:     {r.PromptEvalCount / ppSec:F2} tokens/s");
        Console.Error.WriteLine($"eval count:           {r.EvalCount} token(s)");
        Console.Error.WriteLine($"eval duration:        {tgSec * 1000:F2}ms");
        if (tgSec > 0) Console.Error.WriteLine($"eval rate:            {r.EvalCount / tgSec:F2} tokens/s");
    }

    public static string FormatSize(long bytes)
    {
        if (bytes >= 1L << 30) return string.Create(CultureInfo.InvariantCulture, $"{bytes / (double)(1L << 30):F1} GB");
        if (bytes >= 1L << 20) return string.Create(CultureInfo.InvariantCulture, $"{bytes / (double)(1L << 20):F0} MB");
        if (bytes >= 1L << 10) return string.Create(CultureInfo.InvariantCulture, $"{bytes / (double)(1L << 10):F0} KB");
        return $"{bytes} B";
    }

    private static string FormatRelativeTime(DateTimeOffset dt)
    {
        var diff = DateTimeOffset.UtcNow - dt;
        if (diff.TotalSeconds < 60) return "Just now";
        if (diff.TotalMinutes < 60) return $"{(int)diff.TotalMinutes} minutes ago";
        if (diff.TotalHours < 24) return $"{(int)diff.TotalHours} hours ago";
        if (diff.TotalDays < 30) return $"{(int)diff.TotalDays} days ago";
        return dt.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);
    }
}
