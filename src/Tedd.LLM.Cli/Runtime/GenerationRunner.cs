// Purpose: core autoregressive text generation loop with KV prefix caching, streaming UTF-8 decoding, stop-sequence holdback, and Ollama/llama.cpp telemetry.
// Responsibilities: tokenize prompt, reuse matching KV prefix when safe, prefill in chunks, sample tokens, stream valid UTF-8 pieces, and report exact nanosecond metrics.
// Design intent: several generations of one model run at the same time. Each one owns its slot and its sampler; only the forward passes go through the EngineScheduler.
using System.Diagnostics;
using System.Text;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Cli.Templates;
using Tedd.LLM.Grammar;
using Tedd.LLM.Model;

namespace Tedd.LLM.Cli.Runtime;

public sealed class GenerationRequest
{
    public string Prompt { get; init; } = string.Empty;
    /// <summary>Tokens before <see cref="Prompt"/>, or the complete prompt.</summary>
    public int[] PreTokenizedContext { get; init; }
    public bool? AddBos { get; init; }
    public bool ParseSpecial { get; init; } = true;
    public bool IncludeSpecialInOutput { get; init; }
    public bool CachePrompt { get; init; } = true;
    /// <summary>Optional preferred slot index (<c>-1</c> = automatic prefix selection).</summary>
    public int PreferredSlot { get; init; } = -1;
    public int BatchSize { get; init; } = 512;
    /// <summary>Draft repeated text by n-gram lookup. Changes the speed only; ignored with GPU layers. With a draft model, only text that certainly repeats uses it.</summary>
    public bool Lookup { get; init; } = true;
    /// <summary>Compute only the logits that the sampler can use. Changes the speed only; ignored with GPU layers.</summary>
    public bool SelectLogits { get; init; } = true;
    public SamplingParams Sampling { get; init; } = new();
    /// <summary>The compiled grammar of <see cref="Sampling"/>, or null when the generation must compile it. A stream needs it before the response starts, because an error cannot change the status later.</summary>
    public GbnfGrammar Grammar { get; init; }
}

public sealed class GenerationResult
{
    public string FullText { get; init; } = string.Empty;
    public string Thinking { get; init; }
    public string Content { get; init; } = string.Empty;
    public string DoneReason { get; init; } = "stop"; // "stop" | "length"
    public string MatchedStop { get; init; }
    public int PromptEvalCount { get; init; }
    public int CachedPrefixCount { get; init; }
    public long PromptEvalDurationNs { get; init; }
    public int EvalCount { get; init; }
    public long EvalDurationNs { get; init; }
    public int DraftedCount { get; init; }
    public int DraftAcceptedCount { get; init; }
    public long LoadDurationNs { get; init; }
    public long TotalDurationNs { get; init; }
    public int[] ContextTokens { get; init; } = [];
    public int[] GeneratedTokens { get; init; } = [];
}

public static class GenerationRunner
{
    /// <summary>Prompt tokens per engine operation while other generations decode: they wait for one operation per token.</summary>
    private const int SharedPrefillTokens = 128;

    public static async Task<GenerationResult> GenerateAsync(
        LoadedModel model,
        GenerationRequest request,
        Func<string, Task> onTextChunk,
        bool freshlyLoaded,
        CancellationToken ct)
    {
        var totalSw = Stopwatch.StartNew();
        using var use = model.Use();
        var promptTokens = TokenizePrompt(model, request);
        if (promptTokens.Length >= model.Engine.MaxContextTokens) throw new PromptTooLongException(promptTokens.Length, model.Engine.MaxContextTokens);
        await model.Slots.EnterAsync(ct);
        SequenceSlot slot = null;
        try
        {
            return await GenerateInSlotAsync(model, request, promptTokens, s => slot = s, onTextChunk, freshlyLoaded, totalSw, ct);
        }
        catch when (slot != null && model.Weights.Params.HasAnyRecurrentLayer)
        {
            // The KV rows of the prompt and the saved states stay valid, but an incomplete pass changes the present state of the recurrent layers.
            slot.HasUnknownState = true;
            throw;
        }
        finally
        {
            model.Slots.Exit(slot);
            model.TrimIdleCaches();
        }
    }

    /// <summary>The tokens of the prompt, of any length. <see cref="PromptLimit"/> has the rules for a prompt that is too long.</summary>
    internal static int[] TokenizePrompt(LoadedModel model, GenerationRequest request)
    {
        var tokenizer = model.Weights.Tokenizer;

        // 1. Tokenize prompt (or prepend Ollama legacy context token IDs).
        var addBos = request.AddBos ?? tokenizer.AddBosDefault;
        int[] promptTokens;
        if (request.PreTokenizedContext is { Length: > 0 })
        {
            CheckTokenIds(request.PreTokenizedContext, model);
            var suffix = tokenizer.Tokenize(request.Prompt ?? string.Empty, addBos: false, parseSpecial: request.ParseSpecial);
            promptTokens = new int[request.PreTokenizedContext.Length + suffix.Length];
            Array.Copy(request.PreTokenizedContext, promptTokens, request.PreTokenizedContext.Length);
            Array.Copy(suffix, 0, promptTokens, request.PreTokenizedContext.Length, suffix.Length);
        }
        else
        {
            promptTokens = tokenizer.Tokenize(request.Prompt ?? string.Empty, addBos: addBos, parseSpecial: request.ParseSpecial);
            // A template or a raw prompt can contain the BOS text itself.
            if (request.AddBos == null && addBos && promptTokens.Length > 1 && promptTokens[0] == tokenizer.BosTokenId && promptTokens[1] == tokenizer.BosTokenId) promptTokens = promptTokens[1..];
        }

        if (promptTokens.Length == 0)
        {
            var bos = tokenizer.BosTokenId >= 0 ? tokenizer.BosTokenId : 0;
            promptTokens = [bos];
        }
        return promptTokens;
    }

    /// <summary>Token ids from a client can have any value, but the engine reads the embedding row of an id without a range check.</summary>
    internal static void CheckTokenIds(int[] ids, LoadedModel model)
    {
        var vocabSize = model.Weights.Params.VocabSize;
        foreach (var id in ids)
            if ((uint)id >= (uint)vocabSize) throw new ArgumentException($"invalid token id {id}: the model has {vocabSize} tokens");
    }

    private static async Task<GenerationResult> GenerateInSlotAsync(
        LoadedModel model,
        GenerationRequest request,
        int[] promptTokens,
        Action<SequenceSlot> onSlot,
        Func<string, Task> onTextChunk,
        bool freshlyLoaded,
        Stopwatch totalSw,
        CancellationToken ct)
    {
        var weights = model.Weights;
        var tokenizer = weights.Tokenizer;
        var engine = model.Engine;
        var scheduler = model.Scheduler;
        var maxCtx = engine.MaxContextTokens;

        // 2. Prepare the sampler and the buffers.
        var logits = new float[weights.Params.VocabSize];
        var batchSize = Math.Max(1, request.BatchSize);
        var sampling = request.Sampling ?? new SamplingParams();
        var sampler = new TokenSampler(tokenizer, sampling, request.Grammar);
        sampler.SeedHistory(promptTokens);

        // Not in the scheduler: with a grammar, this can take longer than a pass of the model, and other generations would wait.
        LogitSelection Selection() => request.SelectLogits ? sampler.Selection() : LogitSelection.All;
        var firstSelection = Selection();

        // 3. Take a slot with the best cached prefix and evaluate the other prompt tokens in chunks. The slot is selected at the start of the first chunk, not when the
        // request arrives: a request with the same system prompt can have finished its prefill in the meantime.
        SequenceSlot slot = null;
        LlmSequenceState seq = null;
        int commonPrefix = 0, offset = 0;
        int[] savePositions = [];
        Stopwatch ppSw = null;
        void PrefillChunk()
        {
            ct.ThrowIfCancellationRequested(); // Here too, because the request can have waited for the chunks of other requests.
            if (slot == null)
            {
                ppSw = Stopwatch.StartNew();
                slot = model.Slots.Take(promptTokens, request.CachePrompt, out commonPrefix, out savePositions, request.PreferredSlot);
                onSlot(slot);
                seq = slot.Sequence;
                offset = commonPrefix;
            }
            var chunkLen = Math.Min(scheduler.DecoderCount > 0 ? Math.Min(batchSize, SharedPrefillTokens) : batchSize, promptTokens.Length - offset);
            var end = offset + chunkLen;
            var isLast = end == promptTokens.Length;
            var states = engine.ForwardTokensAndSave(seq, promptTokens.AsSpan(offset, chunkLen), isLast ? logits : [], isLast,
                Array.FindAll(savePositions, p => p >= offset && p < end), isLast ? firstSelection : default);
            offset = end;
            if (!request.CachePrompt) return;
            slot.Cached = new(promptTokens, offset);
            SequenceSlots.AddStates(slot, states);
            if (isLast && engine.IsGpuActive && weights.Params.HasAnyRecurrentLayer && seq.TokenCount >= SequenceSlots.MinCopiedTokens
                && !(slot.States is [.., var lastState] && seq.TokenCount - lastState.TokenCount < SequenceSlots.MinCopiedTokens))
            {
                SequenceSlots.AddStates(slot, [engine.SaveRecurrentState(seq)]);
            }
        }
        do
        {
            ct.ThrowIfCancellationRequested();
            await scheduler.RunAsync(PrefillChunk);
        }
        while (offset < promptTokens.Length);
        ppSw.Stop();
        var toEval = promptTokens.Length - commonPrefix;
        var promptEvalNs = (long)(ppSw.Elapsed.TotalSeconds * 1_000_000_000.0);

        // 4. Autoregressive decode loop.
        var remainingCtx = Math.Max(0, maxCtx - seq.TokenCount);
        var maxGen = sampling.MaxTokens switch
        {
            0 => 0,
            < 0 => remainingCtx,
            var n => Math.Min(n, remainingCtx)
        };

        var stopDetector = new StopSequenceDetector(sampling.StopSequences);

        var utf8Decoder = Encoding.UTF8.GetDecoder();
        var tokenByteBuf = new byte[512];
        var charBuf = new char[512];
        var generatedTokens = new List<int>(Math.Min(maxGen, 256));
        var fullOutput = new StringBuilder(256);
        var doneReason = maxGen == 0 ? "length" : "stop";
        var decoder = (request.Lookup || engine.HasDraftModel) && maxGen > 1 && SpeculativeDecoder.IsSupported(engine)
            ? new SpeculativeDecoder(engine, seq, promptTokens, logits, request.Lookup)
            : null;

        // The text goes to the client while the next token is calculated, thus a slow client delays only its own generation.
        var output = Task.CompletedTask;
        async Task WriteAsync(string text)
        {
            fullOutput.Append(text);
            if (onTextChunk == null) return;
            await output;
            output = onTextChunk(text);
        }

        var evalSw = Stopwatch.StartNew();
        using var participant = scheduler.Join(seq);
        try
        {
            for (var step = 0; step < maxGen; step++)
            {
                ct.ThrowIfCancellationRequested();

                var nextTok = sampler.Sample(decoder != null ? decoder.Logits : logits);
                if (tokenizer.IsEndOfGeneration(nextTok))
                {
                    doneReason = "stop";
                    break;
                }

                generatedTokens.Add(nextTok);

                // Decode token UTF-8 bytes through stateful Decoder (handles multi-byte chars split across tokens).
                var piece = tokenizer.GetTokenBytes(nextTok, includeSpecial: request.IncludeSpecialInOutput);
                if (!piece.IsEmpty)
                {
                    if (piece.Length > tokenByteBuf.Length) tokenByteBuf = new byte[piece.Length];
                    piece.CopyTo(tokenByteBuf);
                    if (charBuf.Length < piece.Length + 4) charBuf = new char[piece.Length + 4];
                    var charCount = utf8Decoder.GetChars(tokenByteBuf, 0, piece.Length, charBuf, 0, flush: false);
                    if (charCount > 0)
                    {
                        var textPiece = new string(charBuf, 0, charCount);
                        var safe = stopDetector.Push(textPiece);
                        if (safe.Length > 0) await WriteAsync(safe);
                        if (stopDetector.IsStopped)
                        {
                            doneReason = "stop";
                            break;
                        }
                    }
                }

                if (step + 1 >= maxGen)
                {
                    doneReason = "length";
                    break;
                }

                // Drafts are useful only while no other generation decodes: a shared batch has one token per sequence.
                var isAlone = scheduler.DecoderCount == 1;
                if (decoder != null)
                {
                    if (isAlone)
                    {
                        var remaining = maxGen - step - 1;
                        var selection = Selection();
                        await scheduler.RunAsync(() => decoder.Advance(nextTok, remaining, selection));
                        continue;
                    }
                    if (decoder.AdvanceWithoutPass(nextTok, Selection())) continue;
                }
                await scheduler.DecodeAsync(participant, nextTok, logits, Selection());
            }
        }
        finally
        {
            // Also after a cancellation or an error. Drafts that nobody chose would count as tokens of the slot, and the slot could lose its cache earlier.
            participant.Dispose();
            decoder?.Finish();
        }

        // Flush any pending multi-byte UTF-8 state and stop-sequence holdback characters.
        var tailChars = utf8Decoder.GetChars([], 0, 0, charBuf, 0, flush: true);
        if (tailChars > 0 && !stopDetector.IsStopped)
        {
            var safe = stopDetector.Push(new string(charBuf, 0, tailChars));
            if (safe.Length > 0) await WriteAsync(safe);
        }
        var flushed = stopDetector.Flush();
        if (flushed.Length > 0) await WriteAsync(flushed);
        await output;

        evalSw.Stop();
        var evalNs = (long)(evalSw.Elapsed.TotalSeconds * 1_000_000_000.0);

        // Update cached token sequence so the next turn reuses KV state cleanly.
        var contextTokens = new int[promptTokens.Length + generatedTokens.Count];
        Array.Copy(promptTokens, contextTokens, promptTokens.Length);
        for (var i = 0; i < generatedTokens.Count; i++)
            contextTokens[promptTokens.Length + i] = generatedTokens[i];

        // The last token was sampled, but it is not in the cache.
        slot.Cached = request.CachePrompt ? new(contextTokens, seq.TokenCount) : SequenceSlot.Content.Empty;

        totalSw.Stop();
        var fullText = fullOutput.ToString();
        var (thinking, content) = ChatTemplateEngine.SplitThinking(fullText);

        return new GenerationResult
        {
            FullText = fullText,
            Thinking = thinking,
            Content = content,
            DoneReason = doneReason,
            MatchedStop = stopDetector.MatchedStop,
            PromptEvalCount = toEval,
            CachedPrefixCount = commonPrefix,
            PromptEvalDurationNs = promptEvalNs,
            EvalCount = generatedTokens.Count,
            EvalDurationNs = evalNs,
            DraftedCount = decoder?.DraftedTokens ?? 0,
            DraftAcceptedCount = decoder?.AcceptedTokens ?? 0,
            LoadDurationNs = freshlyLoaded ? model.LoadDurationNs : 0,
            TotalDurationNs = (long)(totalSw.Elapsed.TotalSeconds * 1_000_000_000.0),
            ContextTokens = contextTokens,
            GeneratedTokens = [.. generatedTokens]
        };
    }
}
