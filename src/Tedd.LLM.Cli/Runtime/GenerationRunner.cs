// Purpose: core autoregressive text generation loop with KV prefix caching, streaming UTF-8 decoding, stop-sequence holdback, and Ollama/llama.cpp telemetry.
// Responsibilities: tokenize prompt, reuse matching KV prefix when safe, prefill in chunks, sample tokens, stream valid UTF-8 pieces, and report exact nanosecond metrics.
using System.Diagnostics;
using System.Text;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Cli.Templates;
using Tedd.LLM.Model;

namespace Tedd.LLM.Cli.Runtime;

public sealed class GenerationRequest
{
    public string Prompt { get; init; } = string.Empty;
    public int[] PreTokenizedContext { get; init; }
    public bool? AddBos { get; init; }
    public bool ParseSpecial { get; init; } = true;
    public bool IncludeSpecialInOutput { get; init; }
    public bool CachePrompt { get; init; } = true;
    public int BatchSize { get; init; } = 512;
    /// <summary>Draft repeated text by n-gram lookup. Changes the speed only; ignored with GPU layers and for recurrent models.</summary>
    public bool Lookup { get; init; } = true;
    public SamplingParams Sampling { get; init; } = new();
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
    public static async Task<GenerationResult> GenerateAsync(
        LoadedModel model,
        GenerationRequest request,
        Func<string, Task> onTextChunk,
        bool freshlyLoaded,
        CancellationToken ct)
    {
        var totalSw = Stopwatch.StartNew();
        await model.ExecutionLock.WaitAsync(ct);
        try
        {
            return await GenerateLockedAsync(model, request, onTextChunk, freshlyLoaded, totalSw, ct);
        }
        finally
        {
            model.ExecutionLock.Release();
        }
    }

    private static async Task<GenerationResult> GenerateLockedAsync(
        LoadedModel model,
        GenerationRequest request,
        Func<string, Task> onTextChunk,
        bool freshlyLoaded,
        Stopwatch totalSw,
        CancellationToken ct)
    {
        var weights = model.Weights;
        var tokenizer = weights.Tokenizer;
        var engine = model.Engine;
        var maxCtx = engine.MaxContextTokens;

        // 1. Tokenize prompt (or prepend Ollama legacy context token IDs).
        var addBos = request.AddBos ?? tokenizer.AddBosDefault;
        int[] promptTokens;
        if (request.PreTokenizedContext is { Length: > 0 })
        {
            var suffix = tokenizer.Tokenize(request.Prompt ?? string.Empty, addBos: false, parseSpecial: request.ParseSpecial);
            promptTokens = new int[request.PreTokenizedContext.Length + suffix.Length];
            Array.Copy(request.PreTokenizedContext, promptTokens, request.PreTokenizedContext.Length);
            Array.Copy(suffix, 0, promptTokens, request.PreTokenizedContext.Length, suffix.Length);
        }
        else
        {
            promptTokens = tokenizer.Tokenize(request.Prompt ?? string.Empty, addBos: addBos, parseSpecial: request.ParseSpecial);
        }

        if (promptTokens.Length == 0)
        {
            var bos = tokenizer.BosTokenId >= 0 ? tokenizer.BosTokenId : 0;
            promptTokens = [bos];
        }

        // Truncate prompt from the left if it exceeds context window (leaving room for at least 1 generated token).
        if (promptTokens.Length >= maxCtx)
        {
            var keep = Math.Max(1, maxCtx - 1);
            var trimmed = new int[keep];
            Array.Copy(promptTokens, promptTokens.Length - keep, trimmed, 0, keep);
            promptTokens = trimmed;
        }

        // 2. Prepare sequence with automatic KV prefix caching.
        var seq = model.CachedSequence;
        var cachedTokens = model.CachedTokens ?? [];
        var commonPrefix = 0;

        if (request.CachePrompt && seq != null && cachedTokens.Length > 0)
        {
            var maxCommon = Math.Min(cachedTokens.Length, promptTokens.Length - 1);
            while (commonPrefix < maxCommon && cachedTokens[commonPrefix] == promptTokens[commonPrefix])
                commonPrefix++;

            if (weights.Params.HasAnyRecurrentLayer)
            {
                // Recurrent layers (Qwen3.5 / LFM2) can only continue monotonically without partial rewind.
                if (commonPrefix != cachedTokens.Length || commonPrefix != seq.TokenCount)
                    commonPrefix = 0;
            }
            else if (commonPrefix > seq.TokenCount)
            {
                commonPrefix = 0;
            }
        }

        if (seq == null)
        {
            seq = engine.CreateSequence();
            model.CachedSequence = seq;
            commonPrefix = 0;
        }
        else if (commonPrefix != seq.TokenCount)
        {
            engine.RewindSequence(seq, commonPrefix);
        }

        // The sequence changes from here on. If this generation is cancelled or fails, the next one must not reuse it.
        model.CachedTokens = [];

        // 3. Chunked prompt prefill.
        var logits = new float[weights.Params.VocabSize];
        var toEval = promptTokens.Length - commonPrefix;
        var batchSize = Math.Max(1, request.BatchSize);

        var sampling = request.Sampling ?? new SamplingParams();
        var sampler = new TokenSampler(tokenizer, sampling);
        sampler.SeedHistory(promptTokens);

        var ppSw = Stopwatch.StartNew();
        var offset = commonPrefix;
        while (offset < promptTokens.Length)
        {
            ct.ThrowIfCancellationRequested();
            var chunkLen = Math.Min(batchSize, promptTokens.Length - offset);
            var isLastChunk = offset + chunkLen == promptTokens.Length;
            if (isLastChunk)
                engine.ForwardTokensSelectedLogits(seq, promptTokens.AsSpan(offset, chunkLen), logits, sampler.AcceptedTokens());
            else
                engine.ForwardTokens(seq, promptTokens.AsSpan(offset, chunkLen), Span<float>.Empty, computeLogits: false);
            offset += chunkLen;
        }
        ppSw.Stop();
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
        var singleTok = new int[1];
        var generatedTokens = new List<int>(Math.Min(maxGen, 256));
        var fullOutput = new StringBuilder(256);
        var doneReason = "stop";
        var decoder = request.Lookup && maxGen > 1 && SpeculativeDecoder.IsSupported(engine)
            ? new SpeculativeDecoder(engine, seq, promptTokens, logits)
            : null;

        var evalSw = Stopwatch.StartNew();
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
                    if (safe.Length > 0)
                    {
                        fullOutput.Append(safe);
                        if (onTextChunk != null)
                            await onTextChunk(safe);
                    }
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

            if (decoder != null)
            {
                decoder.Advance(nextTok, maxGen - step - 1, sampler.AcceptedTokens());
                continue;
            }
            singleTok[0] = nextTok;
            engine.ForwardTokensSelectedLogits(seq, singleTok, logits, sampler.AcceptedTokens()); // With a grammar, often only a few tokens are possible.
        }
        decoder?.Finish();

        // Flush any pending multi-byte UTF-8 state and stop-sequence holdback characters.
        var tailChars = utf8Decoder.GetChars([], 0, 0, charBuf, 0, flush: true);
        if (tailChars > 0 && !stopDetector.IsStopped)
        {
            var safe = stopDetector.Push(new string(charBuf, 0, tailChars));
            if (safe.Length > 0)
            {
                fullOutput.Append(safe);
                if (onTextChunk != null)
                    await onTextChunk(safe);
            }
        }
        var flushed = stopDetector.Flush();
        if (flushed.Length > 0)
        {
            fullOutput.Append(flushed);
            if (onTextChunk != null)
                await onTextChunk(flushed);
        }

        evalSw.Stop();
        var evalNs = (long)(evalSw.Elapsed.TotalSeconds * 1_000_000_000.0);

        // Update cached token sequence so the next turn reuses KV state cleanly.
        var contextTokens = new int[promptTokens.Length + generatedTokens.Count];
        Array.Copy(promptTokens, contextTokens, promptTokens.Length);
        for (var i = 0; i < generatedTokens.Count; i++)
            contextTokens[promptTokens.Length + i] = generatedTokens[i];

        if (request.CachePrompt)
        {
            // Keep cached token count synced with actual seq.TokenCount (the very last emitted token wasn't forwarded).
            var synced = new int[seq.TokenCount];
            Array.Copy(contextTokens, synced, Math.Min(synced.Length, contextTokens.Length));
            model.CachedTokens = synced;
        }
        else
        {
            model.CachedTokens = [];
        }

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
