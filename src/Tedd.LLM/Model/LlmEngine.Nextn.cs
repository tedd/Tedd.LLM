// Purpose: predict the tokens after the next one with the block for multi-token prediction (MTP) of Qwen3.5 models.
// Responsibilities: write the KV rows of the block for each token of a sequence, and calculate drafts one at a time with an estimate of their probability.
// Design intent: the block has the form of the attention blocks of the model, thus it uses their functions and work memory. Row p of its KV cache comes from the token at
// position p and the hidden state of the token before it. A row that is not exact, or that is missing, costs drafts only: the model checks each of them.
using Tedd.LLM.Gguf;
using Tedd.LLM.Grammar;
using Tedd.LLM.Kernels;
using Tedd.LLM.Tokenizer;

namespace Tedd.LLM.Model;

public sealed unsafe partial class LlmEngine
{
    private const int NextnBestTokens = 10; // The probability of a draft is its softmax value among this number of best tokens.

    private readonly NextnWeights _nextn; // Null if the engine does not use the block
    private readonly GgufTensorInfo _nextnSmallOutput, _nextnLargeOutput; // The first rows of the output matrix, see VocabularyUse. Null if it does not have more rows.
    private readonly double _nextnPassBytes; // About the weights that a pass reads
    private WorkBuffer _nextnInput, _nextnState, _nextnLogits;
    private readonly TokenCandidate[] _nextnBest = new TokenCandidate[NextnBestTokens];
    private LlmSequenceState _nextnSeq;       // For the running calls of NextNextn: the sequence, the last token, and its position
    private int _nextnToken, _nextnPosition;

    /// <summary>
    /// True if a model makes the drafts of <see cref="SpeculativeDecoder"/>: <see cref="DraftModel"/>, or the block for multi-token prediction. False if they come from n-gram lookup.
    /// </summary>
    public bool HasDraftModel => DraftModel != null || _nextn != null;

    /// <summary>For tests: the draft steps search in so many rows of the output matrix.</summary>
    internal int? NextnRows { get; set; }

    /// <summary>For tests: the number of rows that the last draft step used, without the kept tokens.</summary>
    internal int LastNextnRows { get; private set; }

    /// <summary>The hidden state after the last draft, for tests.</summary>
    internal ReadOnlySpan<float> NextnState => new(_nextnState.Pointer, _hp.EmbeddingLength);

    private static GgufTensorInfo FirstRows(GgufTensorInfo weight, int count)
    {
        if (weight.Ne1 <= count) return null;
        var part = weight.Rows(0, count);
        part.Interleaved = weight.Interleaved;
        part.InterleavedRowBytes = weight.InterleavedRowBytes;
        return part;
    }

    /// <summary>
    /// Write the KV rows of the prediction block for the <paramref name="tokens"/> of a pass that started at <paramref name="startPos"/>, and keep the hidden states that a
    /// draft can start from. The pass has the normalized <paramref name="states"/> of the last <paramref name="stateCount"/> tokens.
    /// </summary>
    private void AppendNextn(LlmSequenceState seq, ReadOnlySpan<int> tokens, int startPos, float* states, int stateCount, int threads)
    {
        var embd = _hp.EmbeddingLength;
        var count = tokens.Length;
        var without = count - stateCount; // Tokens whose last block the pass did not complete
        WorkBuffer.Ensure(ref _nextnInput, count * 2 * embd);
        // Row t of the input: [embedding of token t, hidden state of token t - 1]
        var input = _nextnInput.Pointer;
        var stride = 2L * embd;
        var hiddenNorm = (float*)_nextn.HiddenNorm.DataPointer;

        // Zeros if the state is not known. The first token of a text has no token before it.
        var before = seq.HiddenAt(startPos - 1);
        if (before.IsEmpty) new Span<float>(input + embd, embd).Clear();
        else fixed (float* p = before) CpuTensorOps.RmsNorm(p, hiddenNorm, input + embd, embd, _hp.RmsNormEps);

        // The hidden states of the tokens from "first" on
        void AddStates(ReadOnlySpan<int> tokens, float* values, int first)
        {
            for (var t = 0; t < Math.Min(tokens.Length, count - 1 - first); t++)
                CpuTensorOps.RmsNorm(values + (long)t * embd, hiddenNorm, input + (first + t + 1) * stride + embd, embd, _hp.RmsNormEps);
            if (_weights.OutputSketches is { IsComplete: false } source)
                for (var t = 0; t < tokens.Length; t++) source.Add(tokens[t], values + (long)t * embd);
        }
        if (stateCount > 0) seq.KeepHidden(startPos + without, new ReadOnlySpan<float>(states, stateCount * embd));
        AddStates(tokens[without..], states, without);
        if (without > 0)
        {
            states = CompleteLastBlock(seq, without, startPos, threads);
            if (stateCount == 0) seq.KeepHidden(startPos + count - 1, new ReadOnlySpan<float>(states + (long)(count - 1) * embd, embd));
            AddStates(tokens[..without], states, 0);
        }

        var x = _x.Pointer;
        for (var t = 0; t < count; t++) ReadNextnEmbedding(tokens[t], input + t * stride);
        CpuTensorOps.MatMul(_nextn.Projection, input, x, count, threads, null, default, [_nextnInput.Array]);
        PrepareNextnRows(seq, startPos, startPos + count);
        RunAttentionCpu(seq, _nextn.Block, _norm.Pointer, _q.Pointer, _k.Pointer, _v.Pointer, _gate.Pointer, _attnOut.Pointer, _proj.Pointer, startPos, count, threads,
            Prologue(x, null, _nextn.Block.AttnNorm), firstOut: count);
        seq.NextnEnd = startPos + count;

        seq.Vocabulary ??= new VocabularyUse();
        var tokenizer = _weights.Tokenizer;
        foreach (var token in tokens[Math.Max(0, count - 1024)..])
            if (tokenizer.GetTokenType(token) == LlmTokenType.Normal) seq.Vocabulary.Add(token); // The other types are a part of the chat format.
    }

    private void ReadNextnEmbedding(int token, float* output)
    {
        var embedding = _weights.TokenEmbd;
        GgmlQuant.DequantizeRow(embedding.Type, embedding.GetRowPointer(token), output, _hp.EmbeddingLength);
        CpuTensorOps.RmsNorm(output, (float*)_nextn.EmbeddingNorm.DataPointer, output, _hp.EmbeddingLength, _hp.RmsNormEps);
    }

    // The next row is for the position start. Rows before a gap are lost.
    private void PrepareNextnRows(LlmSequenceState seq, int start, int end)
    {
        var il = _nextn.Block.Index;
        seq.NextnKv ??= new LlmLayerKvCache(new KvLayout(_hp.HeadCountKv(il), _hp.HeadDim(il), KvLayout.EngineChunkShift), seq.MaxContextTokens, seq.KvCacheType, end);
        seq.NextnKv.EnsureCapacity(end);
        if (seq.NextnEnd != start || seq.NextnStart > start) seq.NextnStart = start;
    }

    /// <summary>
    /// The last pass did not calculate the output of the last block for its first <paramref name="count"/> tokens, because no logits depend on it. The inputs of this
    /// calculation are still in the work memory. Returns the normalized hidden states.
    /// </summary>
    private float* CompleteLastBlock(LlmSequenceState seq, int count, int startPos, int threads)
    {
        var il = _hp.BlockCount - 1;
        var layer = _weights.Layers[il];
        var (heads, kvHeads, headDim) = (_hp.HeadCount, _hp.HeadCountKv(il), _hp.HeadDim(il));
        var qDim = heads * headDim;
        var x = _x.Pointer;
        var gated = _ssmQkv.Pointer;
        var scale = _hp.AttentionScale > 0f ? _hp.AttentionScale : 1f / MathF.Sqrt(headDim);
        var qNorm = (float*)layer.AttnQNorm.DataPointer;
        var kv = seq.KvLayers[il];
        EnsureRopeTables(false, startPos + count, out var cosArr, out var sinArr);
        fixed (float* cos = cosArr)
        fixed (float* sin = sinArr)
        fixed (byte* k = &kv.KData)
        fixed (byte* v = &kv.VData)
        {
            if (count >= PrefillAttention.MinTokens && PrefillAttention.Supports(heads, kvHeads, headDim))
            {
                PrefillAttention.Run(new PrefillAttentionArgs
                {
                    Q = gated, GatedQ = true, Out = _attnOut.Pointer, KCache = k, VCache = v, KvType = kv.Type, Layout = kv.Layout, QNormW = qNorm,
                    Cos = cos, Sin = sin, RopeMode = _hp.RopeMode, Tokens = count, StartPos = startPos, Heads = heads, KvHeads = kvHeads, HeadDim = headDim,
                    RotDim = _hp.RopeDimCount, Eps = _hp.RmsNormEps, Scale = scale
                }, threads, _ssmQkv.Array, kv.KArray, kv.VArray, cosArr, sinArr);
            }
            else
            {
                var half = _hp.RopeDimCount / 2;
                for (var t = 0; t < count; t++)
                {
                    var q = _q.Pointer + (long)t * qDim;
                    for (var h = 0; h < heads; h++)
                    {
                        var source = gated + ((long)t * heads + h) * 2 * headDim;
                        CpuTensorOps.RmsNorm(source, qNorm, q + h * headDim, headDim, _hp.RmsNormEps);
                        new ReadOnlySpan<float>(source + headDim, headDim).CopyTo(new Span<float>(_gate.Pointer + (long)t * qDim + h * headDim, headDim));
                    }
                    CpuTensorOps.ApplyRoPEWithTables(q, heads, headDim, half, _hp.RopeMode, cos + (long)(startPos + t) * half, sin + (long)(startPos + t) * half);
                }
                CpuTensorOps.GqaAttentionBatch(_q.Pointer, k, v, kv.Type, _attnOut.Pointer, heads, kvHeads, headDim, startPos, count, startPos + count, 0, scale, threads, kv.Layout,
                    [kv.KArray, kv.VArray]);
                CpuTensorOps.SigmoidMulInPlace(_attnOut.Pointer, _gate.Pointer, count * qDim);
            }
        }
        var residual = AddProjection(layer.AttnO, _attnOut.Pointer, _attnOut.Array, x, _proj.Pointer, count, threads);
        residual = RunFfnCpu(layer, x, residual, _proj.Pointer, _norm.Pointer, _ffnAct.Pointer, count, threads);
        AddAndNorm(x, residual, _weights.OutputNorm, _norm.Pointer, count, threads);
        return _norm.Pointer;
    }

    private void AddAndNorm(float* x, float* residual, GgufTensorInfo norm, float* output, int count, int threads)
    {
        var weight = (float*)norm.DataPointer;
        if (residual != null) CpuTensorOps.AddAndRmsNormBatch(x, residual, weight, output, count, _hp.EmbeddingLength, _hp.RmsNormEps, threads);
        else CpuTensorOps.RmsNormBatch(x, weight, output, count, _hp.EmbeddingLength, _hp.RmsNormEps, threads);
    }

    /// <summary>
    /// Prepare up to <paramref name="steps"/> drafts after <paramref name="token"/>, which comes after the tokens of <paramref name="seq"/>, but is not yet a part of it.
    /// Returns false if the last pass of the sequence did not leave the hidden state of its last token.
    /// </summary>
    internal bool BeginNextn(LlmSequenceState seq, int token, int steps)
    {
        var hidden = seq.LastHidden;
        if (hidden.IsEmpty) return false;
        EnsureScratch(1);
        WorkBuffer.Ensure(ref _nextnInput, 2 * _hp.EmbeddingLength);
        WorkBuffer.Ensure(ref _nextnState, _hp.EmbeddingLength);
        WorkBuffer.Ensure(ref _nextnLogits, _hp.VocabSize + VocabularyUse.MaxTokens);
        hidden.CopyTo(new Span<float>(_nextnState.Pointer, _hp.EmbeddingLength));
        PrepareNextnRows(seq, seq.TokenCount, seq.TokenCount + steps);
        (_nextnSeq, _nextnToken, _nextnPosition) = (seq, token, seq.TokenCount);
        return true;
    }

    /// <summary>
    /// The most probable token after the last one, and its estimated probability. The next call continues after this token. An empty list <paramref name="accepted"/> permits
    /// all tokens. The KV rows of these steps are not valid for the sequence: the next pass writes them again with the hidden states of the model.
    /// </summary>
    internal int NextNextn(ReadOnlySpan<int> accepted, int threads, out float probability)
    {
        var embd = _hp.EmbeddingLength;
        var input = _nextnInput.Pointer;
        var state = _nextnState.Pointer;
        var x = _x.Pointer;
        ReadNextnEmbedding(_nextnToken, input);
        CpuTensorOps.RmsNorm(state, (float*)_nextn.HiddenNorm.DataPointer, input + embd, embd, _hp.RmsNormEps);
        CpuTensorOps.MatMul(_nextn.Projection, input, x, 1, threads, null, default, [_nextnInput.Array]);
        var residual = RunAttentionCpu(_nextnSeq, _nextn.Block, _norm.Pointer, _q.Pointer, _k.Pointer, _v.Pointer, _gate.Pointer, _attnOut.Pointer, _proj.Pointer, _nextnPosition++, 1,
            threads, Prologue(x, null, _nextn.Block.AttnNorm), firstOut: 0);
        residual = RunFfnCpu(_nextn.Block, x, residual, _proj.Pointer, _norm.Pointer, _ffnAct.Pointer, 1, threads);
        AddAndNorm(x, residual, _nextn.OutputNorm, state, 1, threads);

        probability = 1f;
        if (accepted.Length == 1 && (uint)accepted[0] < (uint)_hp.VocabSize) return _nextnToken = accepted[0];
        var count = FindNextnTokens(state, accepted, threads);
        var sum = 0f;
        for (var i = 0; i < count; i++) sum += MathF.Exp(_nextnBest[i].Logit - _nextnBest[0].Logit); // 0 for a token that is not in the list
        probability = 1f / sum;
        return _nextnToken = _nextnBest[0].Id;
    }

    /// <summary>Write probable best tokens after the hidden state <paramref name="state"/> to <see cref="_nextnBest"/> in descending order, and return their number.</summary>
    private int FindNextnTokens(float* state, ReadOnlySpan<int> accepted, int threads)
    {
        var weight = _weights.OutputWeight;
        var logits = _nextnLogits.Pointer;
        if (!accepted.IsEmpty)
        {
            CpuTensorOps.MatVecSelected(weight, state, logits, accepted, threads);
            return GreedyGrammarSampler.SimdTopK(new ReadOnlySpan<float>(logits, _hp.VocabSize), _nextnBest);
        }

        var hasCopy = CpuTensorOps.HasInterleaved(weight);
        var sketch = hasCopy ? _weights.OutputSketches?.Sketch : null;
        var rowBytes = sketch?.RowBytes ?? (hasCopy ? weight.InterleavedRowBytes : weight.RowBytes);
        var rows = NextnRows ?? _nextnSeq.Vocabulary?.GetRows(_hp.VocabSize, rowBytes / _nextnPassBytes) ?? _hp.VocabSize;
        LastNextnRows = rows;
        Span<int> more = stackalloc int[VocabularyUse.MaxTokens];
        more = more[..(hasCopy && _nextnSeq.Vocabulary != null ? _nextnSeq.Vocabulary.CopyTokens(rows, more) : 0)];
        if (sketch != null) return sketch.FindDraft(state, rows, more, _nextnBest, threads);

        CpuTensorOps.MatMul(rows <= _nextnSmallOutput?.Ne1 ? _nextnSmallOutput : rows <= _nextnLargeOutput?.Ne1 ? _nextnLargeOutput : weight, state, logits, 1, threads);
        if (more.Length > 0) OutputSketch.ComputeRows(weight, state, more, new Span<float>(logits + rows, more.Length), threads);
        var count = GreedyGrammarSampler.SimdTopK(new ReadOnlySpan<float>(logits, rows + more.Length), _nextnBest);
        for (var i = 0; i < count; i++)
            if (_nextnBest[i].Id >= rows) _nextnBest[i] = new TokenCandidate(more[_nextnBest[i].Id - rows], _nextnBest[i].Logit);
        return count;
    }
}
