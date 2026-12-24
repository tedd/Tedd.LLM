// Purpose: run the draft model ("assistant") of Gemma 4, which predicts the next tokens from the hidden state and the KV cache of the large model.
// Responsibilities: load the GGUF file and check that it fits the large model, and calculate one draft token at a time with an estimate of its probability.
// Design intent: the draft model has no KV cache of its own and no prompt pass, so it can start behind any token. A wrong draft costs time only: the large model checks each token.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Grammar;
using Tedd.LLM.Kernels;

namespace Tedd.LLM.Model;

/// <summary>
/// The draft model of a Gemma 4 model (GGUF architecture "gemma4-assistant"). Give it to the engine of that model with <see cref="LlmEngineOptions.DraftModel"/>. The work
/// memory is a part of the object, thus only one engine can use it at a time. Dispose it before the weights of the large model.
/// </summary>
public sealed unsafe class Gemma4DraftModel : IDisposable
{
    // The probability of a draft is its softmax value among this number of best tokens.
    private const int BestTokens = 10;

    private readonly GgufFile _file;
    private readonly LlmHyperParams _hp;
    private readonly GgufTensorInfo _tokenEmbd, _outputNorm, _preProjection, _postProjection;
    private readonly LlmLayerWeights[] _layers;
    private readonly int[] _kvSources; // For each layer: the layer of the large model whose KV cache it reads
    private readonly int _targetEmbd;
    private readonly Rope _rope, _ropeSwa;
    private readonly InterleavedWeights _interleaved;
    private readonly OutputSketchSource _sketches;

    private readonly TokenCandidate[] _best = new TokenCandidate[BestTokens];
    private readonly float[] _buffer;
    private readonly float* _input, _hidden, _x, _norm, _q, _attnOut, _ffnAct, _proj, _logits;

    private LlmSequenceState _seq;
    private int _token;
    private bool _hasNorm; // _norm belongs to the last draft, thus the next one starts from it.
    private bool _disposed;

    /// <summary>The cost of drafts for this pair of models, which all decoders share.</summary>
    internal DraftCost Cost { get; } = new();

    /// <summary>The large model that this draft model was loaded for.</summary>
    public LlmWeights Target { get; }

    public LlmHyperParams Params => _hp;

    internal GgufFile File => _file;

    internal OutputSketchSource OutputSketches => _sketches;

    /// <summary>
    /// Load a draft model for <paramref name="target"/>. With <paramref name="repackWeights"/>, <paramref name="threads"/> threads copy its matrices into the layout of the
    /// decode kernels, which needs private memory of about the size of the file.
    /// </summary>
    /// <exception cref="InvalidDataException">The file is not a draft model, or it does not fit the large model.</exception>
    /// <exception cref="NotSupportedException">The file has a tensor of a type that the kernels do not support.</exception>
    public static Gemma4DraftModel Load(string path, LlmWeights target, int threads = 1, bool repackWeights = true)
    {
        ArgumentNullException.ThrowIfNull(target);
        var file = GgufFile.Open(path);
        try { return new Gemma4DraftModel(file, target, threads, repackWeights); }
        catch (Exception ex)
        {
            file.Dispose();
            if (ex is ArithmeticException or InvalidCastException or FormatException) throw new InvalidDataException("The draft model has wrong metadata: " + ex.Message, ex);
            throw;
        }
    }

    private Gemma4DraftModel(GgufFile file, LlmWeights target, int threads, bool repackWeights)
    {
        _file = file;
        Target = target;
        var large = target.Params;
        if (large.Architecture != LlmArchitectureKind.Gemma4) throw new InvalidDataException($"A draft model needs a Gemma 4 model, not {large.ArchitectureName}.");
        _targetEmbd = large.EmbeddingLength;
        _hp = LlmHyperParams.FromGguf(file, large.VocabSize);
        if (_hp.Architecture != LlmArchitectureKind.Gemma4Assistant) throw new InvalidDataException($"The architecture {_hp.ArchitectureName} is not a draft model of Gemma 4.");

        // The kernels read the sizes from the metadata, thus each tensor must agree with them.
        GgufTensorInfo Tensor(string name, long columns, long rows)
        {
            if (columns <= 0 || rows <= 0) throw new InvalidDataException($"The tensor {name} of the draft model cannot have {columns} x {rows} values.");
            var t = file.RequireTensor(name);
            return t.Ne0 == columns && t.Ne1 == rows && t.Ne2 == 1 && t.Ne3 == 1
                ? t
                : throw new InvalidDataException($"The tensor {name} of the draft model has {t.Ne0} x {t.Ne1} values, but this model needs {columns} x {rows}.");
        }
        GgufTensorInfo Matrix(string name, long columns, long rows)
        {
            var t = Tensor(name, columns, rows);
            fixed (float* row = new float[columns]) GgmlQuant.DequantizeRow(t.Type, t.DataPointer, row, checked((int)columns)); // Throws if the kernels do not support the type.
            return t;
        }
        GgufTensorInfo Vector(string name, long length) =>
            Tensor(name, length, 1) is { Type: GgmlType.F32 } t ? t : throw new InvalidDataException($"The tensor {name} of the draft model is not FP32.");

        var embd = _hp.EmbeddingLength;
        _tokenEmbd = Matrix("token_embd.weight", embd, large.VocabSize);
        _outputNorm = Vector("output_norm.weight", embd);
        _preProjection = Matrix("nextn.pre_projection.weight", 2L * _targetEmbd, embd);
        _postProjection = Matrix("nextn.post_projection.weight", embd, _targetEmbd);
        _layers = new LlmLayerWeights[_hp.BlockCount];
        _kvSources = new int[_hp.BlockCount];
        var maxQ = 0;
        var maxFfn = 0;
        for (var il = 0; il < _layers.Length; il++)
        {
            var isSwa = _hp.IsSwaLayer[il];
            var headDim = _hp.HeadDim(il);
            var source = _kvSources[il] = KvSource(large, isSwa);
            if (source < 0 || large.HeadDim(source) != headDim || _hp.HeadCount % large.HeadCountKv(source) != 0)
                throw new InvalidDataException($"Layer {il} of the draft model cannot read a KV cache of this model.");
            var rotated = isSwa ? _hp.RopeDimCountSwa : _hp.RopeDimCount;
            if (rotated <= 0 || rotated > headDim || rotated % 2 != 0) throw new InvalidDataException($"Layer {il} of the draft model has wrong RoPE dimensions.");
            var (q, ffn, p) = (checked(_hp.HeadCount * headDim), _hp.FeedForwardLength(il), $"blk.{il}.");
            maxQ = Math.Max(maxQ, q);
            maxFfn = Math.Max(maxFfn, ffn);
            _layers[il] = new LlmLayerWeights
            {
                Index = il,
                AttnNorm = Vector(p + "attn_norm.weight", embd),
                AttnQ = Matrix(p + "attn_q.weight", embd, q),
                AttnQNorm = Vector(p + "attn_q_norm.weight", headDim),
                AttnO = Matrix(p + "attn_output.weight", q, embd),
                AttnPostNorm = Vector(p + "post_attention_norm.weight", embd),
                FfnNorm = Vector(p + "ffn_norm.weight", embd),
                FfnGate = Matrix(p + "ffn_gate.weight", embd, ffn),
                FfnUp = Matrix(p + "ffn_up.weight", embd, ffn),
                FfnDown = Matrix(p + "ffn_down.weight", ffn, embd),
                FfnPostNorm = Vector(p + "post_ffw_norm.weight", embd),
                LayerOutputScale = Vector(p + "layer_output_scale.weight", 1)
            };
        }
        var factors = file.TryGetTensor("rope_freqs.weight", out _) ? Vector("rope_freqs.weight", _hp.RopeDimCount / 2) : null;
        _rope = new Rope(_hp.RopeFreqBase, _hp.RopeDimCount, factors);
        _ropeSwa = new Rope(_hp.RopeFreqBaseSwa, _hp.RopeDimCountSwa, null);

        // The pinned array keeps the address. Each part starts at a cache line, because the workers write parts of 64 bytes.
        ReadOnlySpan<int> sizes = [2 * _targetEmbd, _targetEmbd, embd, embd, maxQ, maxQ, maxFfn, embd, large.VocabSize];
        var length = 16;
        foreach (var size in sizes) length += (size + 15) & ~15;
        _buffer = GC.AllocateArray<float>(length, pinned: true);
        var next = (float*)(((nint)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(_buffer)) + 63) & -64);
        float* Take(int size)
        {
            var part = next;
            next += (size + 15) & ~15;
            return part;
        }
        _input = Take(sizes[0]);
        _hidden = Take(sizes[1]);
        _x = Take(sizes[2]);
        _norm = Take(sizes[3]);
        _q = Take(sizes[4]);
        _attnOut = Take(sizes[5]);
        _ffnAct = Take(sizes[6]);
        _proj = Take(sizes[7]);
        _logits = Take(sizes[8]);

        if (!repackWeights) return;
        List<GgufTensorInfo> matrices = [_preProjection, _postProjection, _tokenEmbd];
        foreach (var l in _layers) matrices.AddRange([l.AttnQ, l.AttnO, l.FfnGate, l.FfnUp, l.FfnDown]);
        _interleaved = InterleavedWeights.TryCreate(matrices, threads);
        if (OutputSketch.Supports(_tokenEmbd)) _sketches = new OutputSketchSource(_tokenEmbd);
    }

    /// <summary>The last layer with its own KV cache and the same kind of attention, or -1.</summary>
    private static int KvSource(LlmHyperParams large, bool isSwa)
    {
        var il = large.BlockCount - 1;
        while (il >= 0 && !(large.HasOwnKv(il) && large.IsSwaLayer[il] == isSwa)) il--;
        return il;
    }

    /// <summary>
    /// Write the most probable tokens after <paramref name="token"/>, which comes after the tokens of <paramref name="seq"/>, but is not yet a part of it. The last draft is
    /// the one before an end-of-generation token, or before the estimated probability that the large model accepts all drafts is less than <paramref name="limit"/>.
    /// If a grammar permits only a few tokens after <paramref name="token"/>, give them in <paramref name="accepted"/>. Returns the number of drafts.
    /// <paramref name="steps"/> is the number of tokens that the draft model has calculated, and <paramref name="expected"/> the estimated number of drafts that the large
    /// model accepts.
    /// </summary>
    internal int Draft(LlmSequenceState seq, int token, ReadOnlySpan<int> accepted, Span<int> drafts, float limit, int threads, out int steps, out float expected)
    {
        steps = 0;
        expected = 0f;
        if (drafts.IsEmpty || !Begin(seq, token)) return 0;
        var count = 0;
        var product = 1f;
        while (count < drafts.Length)
        {
            var draft = Next(count == 0 ? accepted : default, threads, out var probability);
            steps++;
            // The draft model is too confident: the large model accepts a draft with the probability p in about p * p of all cases.
            product *= probability * probability;
            if (!(product >= limit) || Target.Tokenizer.IsEndOfGeneration(draft)) break;
            drafts[count++] = draft;
            expected += product;
        }
        return count;
    }

    /// <summary>
    /// Prepare the drafts after <paramref name="token"/>, which comes after the tokens of <paramref name="seq"/>, but is not yet a part of it. Returns false if the last pass
    /// of the sequence did not leave the hidden state of its last token.
    /// </summary>
    internal bool Begin(LlmSequenceState seq, int token)
    {
        var hidden = seq.LastHidden;
        if (hidden.IsEmpty) return false;
        hidden.CopyTo(new Span<float>(_hidden, _targetEmbd));
        _seq = seq;
        _token = token;
        _hasNorm = false;
        // The draft model cannot add rows to the KV cache. Thus all its tokens have the same position, as in its training.
        _rope.SetPosition(seq.TokenCount);
        _ropeSwa.SetPosition(seq.TokenCount);
        return true;
    }

    /// <summary>
    /// The most probable token after the last one, and its probability in the draft model. The next call continues after this token. An empty list
    /// <paramref name="accepted"/> permits all tokens.
    /// </summary>
    internal int Next(ReadOnlySpan<int> accepted, int threads, out float probability)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_hasNorm) CpuTensorOps.MatMul(_postProjection, _norm, _hidden, 1, threads);
        RunLayers(threads);
        _hasNorm = true;
        var vocab = checked((int)_tokenEmbd.Ne1);
        probability = 1f;
        if (accepted.Length == 1 && (uint)accepted[0] < (uint)vocab) return _token = accepted[0];

        ComputeLogits(accepted, threads);
        var count = GreedyGrammarSampler.SimdTopK(new ReadOnlySpan<float>(_logits, vocab), _best);
        var sum = 0f;
        for (var i = 0; i < count; i++) sum += MathF.Exp(_best[i].Logit - _best[0].Logit); // 0 for a token that is not in the list
        probability = 1f / sum;
        return _token = _best[0].Id;
    }

    private void RunLayers(int threads)
    {
        var embd = _hp.EmbeddingLength;
        var eps = _hp.RmsNormEps;
        var heads = _hp.HeadCount;

        // The embedding of the large model and its hidden state are the input.
        var embedding = Target.TokenEmbd;
        GgmlQuant.DequantizeRow(embedding.Type, embedding.GetRowPointer(_token), _input, _targetEmbd);
        CpuTensorOps.ScaleInPlace(_input, _targetEmbd, MathF.Sqrt(_targetEmbd));
        new ReadOnlySpan<float>(_hidden, _targetEmbd).CopyTo(new Span<float>(_input + _targetEmbd, _targetEmbd));
        CpuTensorOps.MatMul(_preProjection, _input, _x, 1, threads);

        foreach (var layer in _layers)
        {
            var headDim = _hp.HeadDim(layer.Index);
            var isSwa = _hp.IsSwaLayer[layer.Index];
            var rope = isSwa ? _ropeSwa : _rope;
            CpuTensorOps.RmsNorm(_x, (float*)layer.AttnNorm.DataPointer, _norm, embd, eps);
            CpuTensorOps.MatMul(layer.AttnQ, _norm, _q, 1, threads);
            for (var h = 0; h < heads; h++) CpuTensorOps.RmsNorm(_q + h * headDim, (float*)layer.AttnQNorm.DataPointer, _q + h * headDim, headDim, eps);
            fixed (float* cos = rope.Cos)
            fixed (float* sin = rope.Sin)
                CpuTensorOps.ApplyRoPEWithTables(_q, heads, headDim, rope.Cos.Length, _hp.RopeMode, cos, sin);
            var kv = _seq.KvLayers[_kvSources[layer.Index]];
            fixed (byte* k = &kv.KData)
            fixed (byte* v = &kv.VData)
                CpuTensorOps.GqaAttentionBatch(_q, k, v, kv.Type, _attnOut, heads, kv.Layout.KvHeads, headDim, _seq.TokenCount, 1, _seq.TokenCount,
                    isSwa ? _hp.SlidingWindow : 0, _hp.AttentionScale, threads, kv.Layout, [kv.KArray, kv.VArray]);
            CpuTensorOps.MatMul(layer.AttnO, _attnOut, _proj, 1, threads);
            CpuTensorOps.RmsNorm(_proj, (float*)layer.AttnPostNorm.DataPointer, _proj, embd, eps);
            CpuTensorOps.AddInPlace(_x, _proj, embd);

            CpuTensorOps.RmsNorm(_x, (float*)layer.FfnNorm.DataPointer, _norm, embd, eps);
            CpuTensorOps.MatMulFusedGateUpAct(layer.FfnGate, layer.FfnUp, _norm, _ffnAct, 1, isGelu: true, threads);
            CpuTensorOps.MatMul(layer.FfnDown, _ffnAct, _proj, 1, threads);
            CpuTensorOps.RmsNorm(_proj, (float*)layer.FfnPostNorm.DataPointer, _proj, embd, eps);
            CpuTensorOps.AddInPlace(_x, _proj, embd);
            CpuTensorOps.ScaleInPlace(_x, embd, *(float*)layer.LayerOutputScale.DataPointer);
        }
        CpuTensorOps.RmsNorm(_x, (float*)_outputNorm.DataPointer, _norm, embd, eps);
    }

    private void ComputeLogits(ReadOnlySpan<int> accepted, int threads)
    {
        if (!accepted.IsEmpty)
        {
            CpuTensorOps.MatVecSelected(_tokenEmbd, _norm, _logits, accepted, threads);
            return;
        }
        if (_sketches != null && CpuTensorOps.HasInterleaved(_tokenEmbd))
        {
            var sketch = _sketches.Sketch;
            if (sketch == null) _sketches.Add(_token, _norm);
            else if (sketch.IsUseful() && sketch.Run(_norm, 1, _logits, [LogitSelection.Top(BestTokens)], threads) == 0) return;
        }
        CpuTensorOps.MatMul(_tokenEmbd, _norm, _logits, 1, threads);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _seq = null;
        _sketches?.Dispose(); // Its build reads the rows of the file.
        CpuWorkerPool.Shared.WaitForLateWorkers(); // They read the copies or the rows of the file.
        _interleaved?.Dispose();
        _file.Dispose();
    }

    /// <summary>The rotation of the queries for one position.</summary>
    private sealed class Rope
    {
        private readonly float[] _frequencies;

        public Rope(float freqBase, int dimensions, GgufTensorInfo factors)
        {
            _frequencies = new float[dimensions / 2];
            Cos = new float[dimensions / 2];
            Sin = new float[dimensions / 2];
            var step = MathF.Pow(freqBase, -2f / dimensions);
            var frequency = 1f;
            for (var i = 0; i < _frequencies.Length; i++)
            {
                _frequencies[i] = factors != null ? frequency / ((float*)factors.DataPointer)[i] : frequency;
                frequency *= step;
            }
        }

        public float[] Cos { get; }

        public float[] Sin { get; }

        public void SetPosition(int position)
        {
            for (var i = 0; i < _frequencies.Length; i++) (Sin[i], Cos[i]) = MathF.SinCos(position * _frequencies[i]);
        }
    }
}
