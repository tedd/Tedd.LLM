// Purpose: llama.cpp (llama-cli / main) compatible CLI command handler supporting completion, chat/conversation, GBNF/JSON schema, and interactive REPL.
// Responsibilities: accept standard llama-cli flags (-m, -hf, -p, -f, -sys, -n, -c, -t, -ngl, -ctk, -ctv, -cnv, --temp, --top-k, --top-p, --min-p, --grammar, -j, -r, -s).
using System.Globalization;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Cli.Templates;

namespace Tedd.LLM.Cli.Commands;

public static class LlamaCliHandler
{
    public static async Task<int> ExecuteAsync(string[] args, CancellationToken ct)
    {
        var opts = LlamaCliOptions.Parse(args);
        if (opts.ShowHelp)
        {
            PrintHelp();
            return 0;
        }
        if (opts.ShowVersion)
        {
            Console.WriteLine($"tedd-llm version {Server.ApiServer.ServerVersion}");
            return 0;
        }

        // If user passed --port without prompt/interactive, behave like llama-server!
        if (opts.Port.HasValue && string.IsNullOrEmpty(opts.Prompt) && string.IsNullOrEmpty(opts.PromptFile) && !opts.Interactive)
            return await OllamaCommandHandler.RunServeAsync(args, llamaServerMode: true, ct);

        var store = new ModelStore();
        var modelRef = opts.Model;
        if (string.IsNullOrWhiteSpace(modelRef) && !string.IsNullOrWhiteSpace(opts.HfRepo))
            modelRef = opts.HfRepo.StartsWith("hf.co/", StringComparison.OrdinalIgnoreCase) ? opts.HfRepo : "hf.co/" + opts.HfRepo;

        if (string.IsNullOrWhiteSpace(modelRef))
        {
            Console.Error.WriteLine("Error: model is required (-m <path.gguf|model> or -hf <owner/repo[:quant]>).");
            PrintHelp();
            return 1;
        }

        var kvCache = KvCacheSettings.ResolveFromEnvironment(opts.KvCache, opts.Quiet);
        var entry = store.Resolve(modelRef);
        if (entry == null)
        {
            if (File.Exists(modelRef))
            {
                entry = store.Resolve(Path.GetFullPath(modelRef));
            }
            else if (!modelRef.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            {
                if (!opts.Quiet) Console.Error.WriteLine($"Pulling '{modelRef}'...");
                var puller = new ModelPuller(store);
                entry = await puller.PullAsync(modelRef, opts.Quiet ? null : OllamaCommandHandler.PrintCliPullProgress, ct);
                if (!opts.Quiet) Console.Error.WriteLine();
            }
            else
            {
                Console.Error.WriteLine($"Error: GGUF model file not found: '{modelRef}'");
                return 1;
            }
        }

        // Load prompt / system prompt from files if requested.
        if (!string.IsNullOrWhiteSpace(opts.PromptFile))
            opts.Prompt = await File.ReadAllTextAsync(opts.PromptFile, ct);
        if (!string.IsNullOrWhiteSpace(opts.SystemPromptFile))
            opts.SystemPrompt = await File.ReadAllTextAsync(opts.SystemPromptFile, ct);

        if (opts.Prompt != null)
            opts.Prompt = LlamaCliOptions.UnescapeIfNeeded(opts.Prompt, opts.Escape);
        if (opts.SystemPrompt != null)
            opts.SystemPrompt = LlamaCliOptions.UnescapeIfNeeded(opts.SystemPrompt, opts.Escape);

        // Read piped stdin if no -p/-f supplied.
        if (opts.Prompt == null && Console.IsInputRedirected)
            opts.Prompt = await Console.In.ReadToEndAsync(ct);

        using var loaded = LoadedModel.Load(entry, opts.ContextSize, opts.GpuLayers, opts.Threads, opts.ThreadsBatch, TimeSpan.FromMilliseconds(-1), kvCache, opts.Repack,
            draft: new DraftModelSettings(opts.UseDraftModel, opts.DraftModel), cacheRamMib: opts.CacheRamMib);
        if (!opts.Quiet)
        {
            Console.Error.WriteLine(
                $"tedd-llm: loaded {entry.Name} ({loaded.Weights.Params.ArchitectureName}, {loaded.Weights.Params.BlockCount}L, " +
                $"{loaded.PlacementDescription}, ctx={loaded.ContextLength}) in {loaded.LoadDurationNs / 1e6:F1} ms");
        }

        var sampling = new SamplingPreset(opts.KvCache.Compatibility, opts.SamplingArguments).CreateFor(loaded);
        var useConversation = opts.Conversation ?? (opts.Prompt == null || opts.SingleTurn || !string.IsNullOrEmpty(opts.SystemPrompt) || !string.IsNullOrEmpty(opts.ChatTemplate));
        if (opts.Raw) useConversation = false;

        // Interactive chat REPL when no prompt given or -i/--interactive requested.
        if (opts.Interactive || opts.Prompt == null)
        {
            return await RunInteractiveReplAsync(loaded, opts, sampling, useConversation, ct);
        }

        // Single-shot completion or single-turn chat.
        int[] promptTokens;
        if (useConversation)
        {
            var msgs = new List<ChatMessage> { new("user", opts.Prompt) };
            promptTokens = PromptLimit.Tokenize(loaded, ChatTemplateEngine.FormatChat(
                loaded.Weights,
                msgs,
                systemPrompt: opts.SystemPrompt ?? entry.SystemPrompt,
                customTemplate: entry.Template,
                templateOverride: opts.ChatTemplate,
                think: opts.Think), opts.AddBos);

            var detected = ChatTemplateEngine.Detect(loaded.Weights, opts.ChatTemplate);
            foreach (var s in ChatTemplateEngine.GetDefaultStopSequences(detected))
                sampling.StopSequences.Add(s);
        }
        else
        {
            promptTokens = PromptLimit.Tokenize(loaded, opts.Prompt, opts.AddBos); // before the output, because the prompt can be too long
            if (!opts.NoDisplayPrompt)
                Console.Write(opts.Prompt);
        }

        var result = await GenerationRunner.GenerateAsync(loaded, new GenerationRequest
        {
            PreTokenizedContext = promptTokens,
            ParseSpecial = true,
            IncludeSpecialInOutput = opts.PrintSpecial,
            BatchSize = opts.BatchSize,
            Lookup = opts.Lookup,
            SelectLogits = opts.SelectLogits,
            Sampling = sampling
        }, chunk =>
        {
            Console.Write(chunk);
            return Task.CompletedTask;
        }, freshlyLoaded: true, ct);

        Console.WriteLine();
        if (!opts.Quiet && !opts.NoPerf)
            PrintLlamaPerf(result);

        return 0;
    }

    private static async Task<int> RunInteractiveReplAsync(LoadedModel loaded, LlamaCliOptions opts, SamplingParams sampling, bool useConversation, CancellationToken ct)
    {
        var history = new List<ChatMessage>();
        var systemPrompt = opts.SystemPrompt ?? loaded.Entry.SystemPrompt;

        if (!opts.Quiet)
            Console.Error.WriteLine("Interactive mode (type /exit or Ctrl+C to quit, /clear to reset context)");

        if (!string.IsNullOrEmpty(opts.Prompt))
        {
            await TurnAsync(opts.Prompt);
        }

        while (!ct.IsCancellationRequested)
        {
            Console.Write("\n> ");
            var line = Console.ReadLine();
            if (line == null) break;
            var trimmed = line.Trim();
            if (trimmed.Length == 0) continue;
            if (trimmed is "/exit" or "/bye" or "/quit") break;
            if (trimmed == "/clear")
            {
                history.Clear();
                Console.Error.WriteLine("Context cleared.");
                continue;
            }

            await TurnAsync(line);
        }
        return 0;

        async Task TurnAsync(string text)
        {
            history.Add(new ChatMessage("user", text));
            try
            {
                var r = await RunReplTurnAsync(loaded, history, systemPrompt, opts, sampling, useConversation, ct);
                history.Add(new ChatMessage("assistant", r.Content));
            }
            catch (PromptTooLongException ex)
            {
                history.RemoveAt(history.Count - 1);
                Console.Error.WriteLine($"Error: {ex.Message}. Type /clear to reset the context, or use a larger one (-c).");
            }
        }
    }

    private static async Task<GenerationResult> RunReplTurnAsync(
        LoadedModel loaded,
        List<ChatMessage> history,
        string systemPrompt,
        LlamaCliOptions opts,
        SamplingParams sampling,
        bool useConversation,
        CancellationToken ct)
    {
        var turnSampling = sampling.Clone();
        string prompt;
        if (useConversation)
        {
            prompt = ChatTemplateEngine.FormatChat(
                loaded.Weights,
                history,
                systemPrompt: systemPrompt,
                customTemplate: loaded.Entry.Template,
                templateOverride: opts.ChatTemplate,
                think: opts.Think);

            var detected = ChatTemplateEngine.Detect(loaded.Weights, opts.ChatTemplate);
            foreach (var s in ChatTemplateEngine.GetDefaultStopSequences(detected))
                turnSampling.StopSequences.Add(s);
        }
        else
        {
            prompt = history[^1].Content;
        }

        var res = await GenerationRunner.GenerateAsync(loaded, new GenerationRequest
        {
            Prompt = prompt,
            AddBos = opts.AddBos,
            ParseSpecial = true,
            IncludeSpecialInOutput = opts.PrintSpecial,
            BatchSize = opts.BatchSize,
            Lookup = opts.Lookup,
            SelectLogits = opts.SelectLogits,
            Sampling = turnSampling
        }, chunk =>
        {
            Console.Write(chunk);
            return Task.CompletedTask;
        }, freshlyLoaded: false, ct);

        Console.WriteLine();
        if (!opts.Quiet && !opts.NoPerf && opts.Verbose)
            PrintLlamaPerf(res);
        return res;
    }

    private static void PrintLlamaPerf(GenerationResult r)
    {
        var ppMs = r.PromptEvalDurationNs / 1e6;
        var tgMs = r.EvalDurationNs / 1e6;
        var ppTps = ppMs > 0 ? r.PromptEvalCount / (ppMs / 1000.0) : 0;
        var tgTps = tgMs > 0 ? r.EvalCount / (tgMs / 1000.0) : 0;
        Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"perf: load={r.LoadDurationNs / 1e6:F1}ms | prompt={r.PromptEvalCount} tok ({ppMs:F1}ms, {ppTps:F1} t/s) | gen={r.EvalCount} tok ({tgMs:F1}ms, {tgTps:F1} t/s)") +
            (r.DraftedCount > 0 ? $" | drafts={r.DraftAcceptedCount}/{r.DraftedCount} accepted" : string.Empty));
    }

    private static void PrintHelp()
    {
        Console.WriteLine("""
            Usage: tedd-llm -m <model.gguf|name> [options]

            Model & Execution:
              -m,  --model <path|name>        Path to GGUF file or registered model name
              -hf, --hf-repo <user/repo[:q]>  Pull and run GGUF directly from Hugging Face
              -c,  --ctx-size <n>             Context window size (default: 4096, 0 = model native)
              -t,  --threads <n>              Decode CPU threads
              -tb, --threads-batch <n>        Prompt prefill CPU threads
              -nr, --no-repack                Do not copy the CPU weights into the decode layout (less memory, slower decode; env: LLAMA_ARG_REPACK=0)
              -b,  --batch-size <n>           Prefill chunk size (default: 512)
                   --lookup / --no-lookup     Decode repeated text several tokens at a time (same output, CPU only, default: on)
              -md, --model-draft <path>       Draft model for speculative decoding (same output, CPU only): a much smaller model with the same tokenizer, or the draft model of Gemma 4. Default: the one of the registered model
                   --no-draft                 Do not use a draft model or the multi-token prediction (MTP) of a model
                   --logit-selection / --no-logit-selection
                                              Compute only the logits that the sampler can use (same output, CPU only, default: on)
              -ngl,--n-gpu-layers <n|all>     Vulkan GPU layers (0 = CPU-only, -1/99/all = full GPU)
                   --device <cpu|none|vulkan> Select execution device
              -ctk,--cache-type-k <f32|f16>   KV cache type on CPU (default: f16; K and V share one type)
              -ctv,--cache-type-v <f32|f16>   Same as -ctk; if both are given, they must be equal
              -cram,--cache-ram <MiB>         Host-RAM cache for evicted conversations (0 = off, -1 = unlimited; env: LLAMA_ARG_CACHE_RAM)
                   --slot-save-path <dir>     Directory for server POST /slots/{id}?action=save|restore (env: LLAMA_ARG_SLOT_SAVE_PATH)
                   --compat <preset>          Use the sampling defaults and the KV cache type (f16) of another tool: ollama, llama.cpp (default: none)
                                              KV cache type: -ctk/-ctv has priority, then OLLAMA_KV_CACHE_TYPE, then --compat

            Prompt & Conversation:
              -p,  --prompt <text>            Prompt text
              -f,  --file <path>              Read prompt from file
              -sys,--system-prompt <text>     System prompt
              -sysf,--system-prompt-file <p>  Read system prompt from file
              -i,  --interactive              Interactive REPL mode
              -cnv,--conversation             Enable chat template formatting
              -no-cnv, --raw                  Disable chat template (raw completion)
              -st, --single-turn              Single-turn chat then exit
                   --chat-template <name>     Override template (chatml, llama3, gemma4, gemma, mistral, phi3, raw)
                   --no-display-prompt        Do not echo raw prompt before completion
                   --think / --no-think       Toggle reasoning mode for Qwen3 / Qwen3.5 / Gemma 4

            Sampling & Structured Output (values in the GGUF file and in the Modelfile of a stored model replace these defaults. --compat changes the default of
            --repeat-penalty to 1.0, and with ollama of --top-p to 0.9 and of --min-p to 0):
              -n,  --n-predict <n>            Max tokens to generate (-1 = until EOG/ctx)
              -s,  --seed <n>                 RNG seed (-1 = random)
                   --temp <f>                 Sampling temperature (0 = greedy AVX2 fast path, default: 0.8)
                   --top-k <n>                Top-K sampling (default: 40)
                   --top-p <f>                Nucleus Top-P sampling (default: 0.95)
                   --min-p <f>                Min-P sampling (default: 0.05)
                   --typical-p <f>            Locally typical sampling (default: 1.0)
                   --repeat-penalty <f>       Repetition penalty (default: 1.1)
                   --repeat-last-n <n>        Penalty lookback window (default: 64, 0 = off, negative = context)
                   --presence-penalty <f>     OpenAI presence penalty (default: 0.0)
                   --frequency-penalty <f>    OpenAI frequency penalty (default: 0.0)
                   --mirostat <0|1|2>         Mirostat sampling, version 1 or 2
              -r,  --reverse-prompt <str>     Stop sequence (repeatable)
                   --grammar <gbnf>           GBNF grammar constraint
                   --grammar-file <path>      Load GBNF grammar from file
              -j,  --json-schema <json>       JSON Schema constraint (compiled to GBNF)
              -jf, --json-schema-file <path>  Load JSON Schema from file
                   --format json              Constrain output to valid JSON
                   --no-perf / --log-disable  Suppress timing / diagnostic stderr logs
            """);
    }
}
