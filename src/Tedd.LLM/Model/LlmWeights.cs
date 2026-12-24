// Purpose: own resident GGUF weights, parsed tokenizer, hyperparameters, and per-layer tensor descriptors.
// Responsibilities: map named GGUF tensors into typed layer structures for all six architectures with zero weight copying on CPU.
// Design intent: clean lifetime owner replacing LLamaWeights; supports both CPU-only and partial/full Vulkan GPU offload.
using Tedd.LLM.Kernels;
using Tedd.LLM.Gguf;
using Tedd.LLM.Tokenizer;

namespace Tedd.LLM.Model;

/// <summary>Per-layer GGUF tensor bindings across standard attention, hybrid recurrent, and Gemma 4 PLE blocks.</summary>
public sealed record LlmLayerWeights
{
    public int Index { get; init; }
    public GgufTensorInfo AttnNorm { get; init; }
    public GgufTensorInfo AttnQ { get; init; }
    public GgufTensorInfo AttnK { get; init; }
    public GgufTensorInfo AttnV { get; init; }
    public GgufTensorInfo AttnO { get; init; }
    public GgufTensorInfo AttnQBias { get; init; }
    public GgufTensorInfo AttnKBias { get; init; }
    public GgufTensorInfo AttnVBias { get; init; }
    public GgufTensorInfo AttnQNorm { get; init; }
    public GgufTensorInfo AttnKNorm { get; init; }
    public GgufTensorInfo AttnPostNorm { get; init; }

    public GgufTensorInfo FfnNorm { get; init; }
    public GgufTensorInfo FfnGate { get; init; }
    public GgufTensorInfo FfnUp { get; init; }
    public GgufTensorInfo FfnDown { get; init; }
    public GgufTensorInfo FfnPostNorm { get; init; }

    // Qwen3.5 Gated DeltaNet recurrent layer tensors
    public GgufTensorInfo SsmQkv { get; init; }
    public GgufTensorInfo SsmGate { get; init; }
    public GgufTensorInfo SsmConv1d { get; init; }
    public GgufTensorInfo SsmDtBias { get; init; }
    public GgufTensorInfo SsmA { get; init; }
    public GgufTensorInfo SsmAlpha { get; init; }
    public GgufTensorInfo SsmBeta { get; init; }
    public GgufTensorInfo SsmNorm { get; init; }
    public GgufTensorInfo SsmOut { get; init; }

    // LFM2 ShortConv recurrent layer tensors
    public GgufTensorInfo ShortConvInProj { get; init; }
    public GgufTensorInfo ShortConvConv { get; init; }
    public GgufTensorInfo ShortConvOutProj { get; init; }

    // Gemma 4 Per-Layer Embedding (PLE) and residual scaling tensors
    public GgufTensorInfo PleInpGate { get; init; }
    public GgufTensorInfo PleProj { get; init; }
    public GgufTensorInfo PlePostNorm { get; init; }
    public GgufTensorInfo LayerOutputScale { get; init; }
}

/// <summary>
/// The first block for multi-token prediction of a Qwen3.5 model. Its input is a projection of two vectors: the embedding of a token, and the normalized hidden state of the
/// token before it. Its output replaces the hidden state for the token after it.
/// </summary>
internal sealed class NextnWeights
{
    /// <summary>An attention block. The index is <see cref="LlmHyperParams.BlockCount"/>.</summary>
    public LlmLayerWeights Block { get; init; }

    /// <summary>The matrix that makes the input of the block from [normalized embedding, normalized hidden state].</summary>
    public GgufTensorInfo Projection { get; init; }

    public GgufTensorInfo EmbeddingNorm { get; init; }
    public GgufTensorInfo HiddenNorm { get; init; }

    /// <summary>The norm before the output matrix of the model.</summary>
    public GgufTensorInfo OutputNorm { get; init; }

    /// <summary>Null if the model has no such block, or if a tensor is missing or has other sizes than the engine expects. The model works without it.</summary>
    public static NextnWeights TryCreate(TensorBinder bind, LlmHyperParams hp, Func<int, LlmLayerWeights> loadBlock)
    {
        if (hp.NextnBlockCount == 0 || hp.Architecture != LlmArchitectureKind.Qwen35) return null;
        var il = hp.BlockCount;
        var p = $"blk.{il}.nextn.";
        if (hp.IsRecurrentLayer[il - 1]) return null; // The engine completes the last block of the model only if it is an attention block.
        // Own matrices for the embedding or for the output are not supported.
        if (bind.Has(p + "embed_tokens.weight") || bind.Has(p + "shared_head_head.weight")) return null;
        long embd = hp.EmbeddingLength;
        try
        {
            return new NextnWeights
            {
                Block = loadBlock(il), Projection = bind.Matrix(p + "eh_proj.weight", 2 * embd, embd), EmbeddingNorm = bind.Vector(p + "enorm.weight", embd),
                HiddenNorm = bind.Vector(p + "hnorm.weight", embd), OutputNorm = bind.Vector(p + "shared_head_norm.weight", embd)
            };
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException) { return null; }
    }
}

/// <summary>Resident memory-mapped GGUF model containing tokenizer, hyperparameters, and tensor views.</summary>
public sealed class LlmWeights : IDisposable
{
    public GgufFile File { get; }
    /// <summary>The tokenizer of the file. <see cref="Load"/> builds it on another thread: the first use waits for it, and throws its exception if the data are damaged.</summary>
    public LlmTokenizer Tokenizer => _tokenizer.GetAwaiter().GetResult();
    public LlmHyperParams Params { get; }
    public IReadOnlyDictionary<string, string> Metadata => File.StringMetadata;

    public GgufTensorInfo TokenEmbd { get; }
    public GgufTensorInfo OutputNorm { get; }
    public GgufTensorInfo OutputWeight { get; }
    public GgufTensorInfo PerLayerTokenEmbd { get; }
    public GgufTensorInfo PerLayerModelProj { get; }
    public GgufTensorInfo PerLayerProjNorm { get; }
    public GgufTensorInfo RopeFreqs { get; }
    public LlmLayerWeights[] Layers { get; }

    /// <summary>The block that predicts the token after the next one, or null.</summary>
    internal NextnWeights Nextn { get; private init; }

    private readonly Task<LlmTokenizer> _tokenizer;
    private bool _disposed;

    private LlmWeights(
        GgufFile file,
        Task<LlmTokenizer> tokenizer,
        LlmHyperParams hparams,
        GgufTensorInfo tokenEmbd,
        GgufTensorInfo outputNorm,
        GgufTensorInfo outputWeight,
        GgufTensorInfo perLayerTokenEmbd,
        GgufTensorInfo perLayerModelProj,
        GgufTensorInfo perLayerProjNorm,
        GgufTensorInfo ropeFreqs,
        LlmLayerWeights[] layers)
    {
        File = file;
        _tokenizer = tokenizer;
        Params = hparams;
        TokenEmbd = tokenEmbd;
        OutputNorm = outputNorm;
        OutputWeight = outputWeight;
        PerLayerTokenEmbd = perLayerTokenEmbd;
        PerLayerModelProj = perLayerModelProj;
        PerLayerProjNorm = perLayerProjNorm;
        RopeFreqs = ropeFreqs;
        Layers = layers;
    }

    /// <summary>Load and bind all tensors from a GGUF file on disk.</summary>
    public static LlmWeights Load(string path)
    {
        var gguf = GgufFile.Open(path);
        try
        {
            if (LlmHyperParams.ReadArchitecture(gguf).Kind == LlmArchitectureKind.Gemma4Assistant)
                throw new NotSupportedException("This file has the draft model of a Gemma 4 model. It cannot run alone: load it with Gemma4DraftModel.Load for the weights of that model.");
            var vocabSize = gguf.GetStringCount("tokenizer.ggml.tokens") ?? throw new InvalidDataException("GGUF file is missing tokenizer.ggml.tokens.");
            var hparams = LlmHyperParams.FromGguf(gguf, vocabSize);

            var bind = new TensorBinder(gguf);
            var arch = hparams.Architecture;
            long embd = hparams.EmbeddingLength, vocab = vocabSize, ple = arch == LlmArchitectureKind.Gemma4 ? hparams.EmbeddingLengthPerLayer : 0, allPle = ple * hparams.BlockCount;

            var tokenEmbd = bind.Matrix("token_embd.weight", embd, vocab);
            var outputNorm = bind.Vector("output_norm.weight", embd, isOptional: true)
                ?? bind.Vector("token_embd_norm.weight", embd, isOptional: true)
                ?? throw new InvalidDataException("GGUF missing output_norm.weight / token_embd_norm.weight.");
            var outputWeight = bind.Matrix("output.weight", embd, vocab, isOptional: true) ?? tokenEmbd;
            var pleTok = ple > 0 ? bind.Matrix("per_layer_token_embd.weight", allPle, vocab) : null;
            var pleProj = ple > 0 ? bind.Matrix("per_layer_model_proj.weight", embd, allPle) : null;
            var pleNorm = ple > 0 ? bind.Vector("per_layer_proj_norm.weight", ple) : null;
            gguf.TryGetTensor("rope_freqs.weight", out var ropeFreqs); // The hyperparameters have its checked values.

            // Newer files join two matrices with the same input into one, which has the rows of the first matrix and then those of the second.
            (GgufTensorInfo First, GgufTensorInfo Second) Pair(string joined, string first, string second, long firstRows, long secondRows) =>
                bind.Matrix(joined, embd, firstRows + secondRows, isOptional: true) is { } both
                    ? (both.Rows(0, firstRows), both.Rows(firstRows, secondRows))
                    : (bind.Matrix(first, embd, firstRows), bind.Matrix(second, embd, secondRows));

            LlmLayerWeights LoadBlock(int i)
            {
                var p = $"blk.{i}.";
                var isGemma = arch == LlmArchitectureKind.Gemma4;
                var isRecurrent = hparams.IsRecurrentLayer[i];
                var attnPostNorm = bind.Vector(p + "post_attention_norm.weight", embd, isOptional: !isGemma);
                var ffn = (long)hparams.FeedForwardLength(i);
                var layer = new LlmLayerWeights
                {
                    Index = i,
                    AttnNorm = bind.Vector(p + "attn_norm.weight", embd),
                    AttnPostNorm = attnPostNorm,
                    FfnNorm = bind.Vector(p + "ffn_norm.weight", embd, isOptional: attnPostNorm != null && !isGemma) ?? attnPostNorm,
                    FfnGate = bind.Matrix(p + "ffn_gate.weight", embd, ffn),
                    FfnUp = bind.Matrix(p + "ffn_up.weight", embd, ffn),
                    FfnDown = bind.Matrix(p + "ffn_down.weight", ffn, embd),
                    FfnPostNorm = isGemma ? bind.Vector(p + "post_ffw_norm.weight", embd) : null,
                    PleInpGate = ple > 0 ? bind.Matrix(p + "inp_gate.weight", embd, ple) : null,
                    PleProj = ple > 0 ? bind.Matrix(p + "proj.weight", ple, embd) : null,
                    PlePostNorm = ple > 0 ? bind.Vector(p + "post_norm.weight", embd) : null,
                    LayerOutputScale = isGemma ? bind.Vector(p + "layer_output_scale.weight", 1, isOptional: true) : null
                };
                if (!isRecurrent) return AddAttention(layer, p);
                if (arch == LlmArchitectureKind.Lfm2)
                    return layer with
                    {
                        ShortConvInProj = bind.Matrix(p + "shortconv.in_proj.weight", embd, 3 * embd),
                        ShortConvConv = bind.Floats(p + "shortconv.conv.weight", hparams.ShortConvLCache, embd),
                        ShortConvOutProj = bind.Matrix(p + "shortconv.out_proj.weight", embd, embd)
                    };

                long state = hparams.SsmStateSize, heads = hparams.SsmTimeStepRank, values = state * heads, keys = state * hparams.SsmGroupCount;
                if (keys <= 0 || heads % hparams.SsmGroupCount != 0) throw new InvalidDataException($"Invalid number of DeltaNet heads: {hparams.SsmGroupCount} for the keys, {heads} for the values.");
                var (qkv, gate) = Pair(p + "attn_qkv_gate.weight", p + "attn_qkv.weight", p + "attn_gate.weight", 2 * keys + values, values);
                var (beta, alpha) = Pair(p + "ssm_beta_alpha.weight", p + "ssm_beta.weight", p + "ssm_alpha.weight", heads, heads);
                return layer with
                {
                    SsmQkv = qkv,
                    SsmGate = gate,
                    SsmConv1d = bind.Floats(p + "ssm_conv1d.weight", hparams.SsmConvKernel, 2 * keys + values),
                    SsmDtBias = bind.Vector(p + "ssm_dt.bias", heads),
                    SsmA = bind.Vector(p + "ssm_a", heads),
                    SsmAlpha = alpha,
                    SsmBeta = beta,
                    SsmNorm = bind.Vector(p + "ssm_norm.weight", state),
                    SsmOut = bind.Matrix(p + "ssm_out.weight", values, embd)
                };
            }

            LlmLayerWeights AddAttention(LlmLayerWeights layer, string p)
            {
                var i = layer.Index;
                int headDim = hparams.HeadDim(i), kvHeads = hparams.HeadCountKv(i), rotated = hparams.IsSwaLayer[i] ? hparams.RopeDimCountSwa : hparams.RopeDimCount;
                if (kvHeads <= 0 || hparams.HeadCount % kvHeads != 0) throw new InvalidDataException($"Block {i} cannot have {kvHeads} KV heads for {hparams.HeadCount} heads.");
                if (rotated <= 0 || rotated > headDim || rotated % 2 != 0) throw new InvalidDataException($"Block {i} cannot rotate {rotated} of {headDim} dimensions.");
                long q = (long)hparams.HeadCount * headDim, kv = (long)kvHeads * headDim;
                var hasKv = hparams.HasOwnKv(i);
                if (!hasKv)
                {
                    var source = hparams.EffectiveKvLayer(i);
                    if (!hparams.HasOwnKv(source) || hparams.HeadDim(source) != headDim || hparams.HeadCountKv(source) != kvHeads)
                        throw new InvalidDataException($"Block {i} cannot read the KV cache of block {source}.");
                    foreach (var name in new[] { "attn_k.weight", "attn_v.weight", "attn_k_norm.weight" }) bind.Ignore(p + name);
                }
                var hasNorms = arch is LlmArchitectureKind.Qwen3 or LlmArchitectureKind.Qwen35 or LlmArchitectureKind.Gemma4;
                return layer with
                {
                    AttnQ = bind.Matrix(p + "attn_q.weight", embd, arch == LlmArchitectureKind.Qwen35 ? 2 * q : q), // Qwen3.5 also calculates a gate for each value.
                    AttnK = hasKv ? bind.Matrix(p + "attn_k.weight", embd, kv) : null,
                    AttnV = hasKv ? bind.Matrix(p + "attn_v.weight", embd, kv, isOptional: arch == LlmArchitectureKind.Gemma4) : null,
                    AttnO = bind.Matrix(p + "attn_output.weight", q, embd),
                    AttnQBias = bind.Vector(p + "attn_q.bias", q, isOptional: true),
                    AttnKBias = bind.Vector(p + "attn_k.bias", kv, isOptional: true),
                    AttnVBias = bind.Vector(p + "attn_v.bias", kv, isOptional: true),
                    AttnQNorm = bind.Vector(p + "attn_q_norm.weight", headDim, isOptional: !hasNorms),
                    AttnKNorm = hasKv ? bind.Vector(p + "attn_k_norm.weight", headDim, isOptional: !hasNorms) : null
                };
            }

            var layers = new LlmLayerWeights[hparams.BlockCount];
            for (var i = 0; i < layers.Length; i++) layers[i] = LoadBlock(i);
            bind.RefuseUnknown(layers.Length);

            var tokenizer = Task.Run(() => LlmTokenizer.FromGguf(gguf));
            // The first text compiles the methods of the tokenizer, so that the first prompt does not wait for this.
            _ = tokenizer.ContinueWith(static (Task<LlmTokenizer> t) => t.Result.Tokenize("Hello, world", addBos: false), CancellationToken.None, TaskContinuationOptions.OnlyOnRanToCompletion, TaskScheduler.Default);
            return new LlmWeights(gguf, tokenizer, hparams, tokenEmbd, outputNorm, outputWeight, pleTok, pleProj, pleNorm, ropeFreqs, layers)
            {
                Nextn = NextnWeights.TryCreate(bind, hparams, LoadBlock)
            };
        }
        catch
        {
            gguf.Dispose();
            throw;
        }
    }

    private readonly object _interleaveLock = new();
    private InterleavedWeights _interleaved;
    private bool _interleaveDone;
    private WeightSequence _sequence;

    /// <summary>Bytes of private memory that the interleaved copies use.</summary>
    internal long InterleavedBytes => _interleaved?.Bytes ?? 0;

    /// <summary>The source of a small approximation of <see cref="OutputWeight"/>, or null if the matrix is not suitable or has no interleaved copy.</summary>
    internal OutputSketchSource OutputSketches { get; private set; }

    /// <summary>
    /// Copy the projection matrices into the layout of the single-token CPU kernels. The copies need private memory of about the size of the matrices.
    /// The GGUF rows stay mapped for the embedding lookup. If memory is insufficient, all matrices keep only their GGUF rows.
    /// </summary>
    internal void InterleaveForDecode(int threads)
    {
        lock (_interleaveLock)
        {
            if (_interleaveDone || _disposed) return;
            _interleaveDone = true;

            List<GgufTensorInfo> tensors = [];
            foreach (var l in Layers)
                tensors.AddRange([l.AttnQ, l.AttnK, l.AttnV, l.AttnO, l.FfnGate, l.FfnUp, l.FfnDown,
                    l.SsmQkv, l.SsmGate, l.SsmAlpha, l.SsmBeta, l.SsmOut,
                    l.ShortConvInProj, l.ShortConvOutProj, l.PleInpGate, l.PleProj]);
            if (Nextn is { Block: var b }) tensors.AddRange([Nextn.Projection, b.AttnQ, b.AttnK, b.AttnV, b.AttnO, b.FfnGate, b.FfnUp, b.FfnDown]);
            tensors.AddRange([OutputWeight, PerLayerModelProj]);
            _interleaved = InterleavedWeights.TryCreate(tensors, threads);
            if (_interleaved == null) return;
            if (OutputWeight.Ne1 == Params.VocabSize && OutputSketch.Supports(OutputWeight)) OutputSketches = new OutputSketchSource(OutputWeight);
            _sequence = DecodeSequence();
            _sequence.Link();
        }
    }

    /// <summary>Number of dispatches of a decode step that read weights, without the output layer.</summary>
    internal int DecodeDispatches => _sequence?.Count ?? 0;

    /// <summary>The projections of a decode step in the order of their dispatches. The output layer is not a part: it uses one of several matrices.</summary>
    private WeightSequence DecodeSequence()
    {
        var sequence = new WeightSequence();
        sequence.Add(paired: false, PerLayerModelProj);
        foreach (var l in Layers)
        {
            if (Params.IsRecurrentLayer[l.Index])
            {
                sequence.Add(paired: false, l.SsmQkv, l.SsmGate, l.SsmAlpha, l.SsmBeta);
                sequence.Add(paired: false, l.SsmOut);
                sequence.Add(paired: false, l.ShortConvInProj);
                sequence.Add(paired: false, l.ShortConvOutProj);
            }
            else
            {
                if (Params.HasOwnKv(l.Index)) sequence.Add(paired: false, l.AttnQ, l.AttnK, l.AttnV);
                else sequence.Add(paired: false, l.AttnQ);
                sequence.Add(paired: false, l.AttnO);
            }
            sequence.Add(paired: true, l.FfnGate, l.FfnUp);
            sequence.Add(paired: false, l.FfnDown);
            sequence.Add(paired: false, l.PleInpGate);
            sequence.Add(paired: false, l.PleProj);
        }
        return sequence;
    }

    public void Dispose()
    {
        lock (_interleaveLock)
        {
            if (_disposed) return;
            _disposed = true;
            _sequence?.Dispose(); // Workers can still load weights for a next step.
            OutputSketches?.Dispose(); // Its build reads the rows of the file.
            OutputSketches = null;
            CpuWorkerPool.Shared.WaitForLateWorkers(); // They read the copies or the rows of the file.
            _interleaved?.Dispose();
        }
        try { _tokenizer.Wait(); } // It reads the file.
        catch (AggregateException) { } // The first use of the tokenizer throws it.
        File.Dispose();
    }
}
