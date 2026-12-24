// Purpose: own resident GGUF weights, parsed tokenizer, hyperparameters, and per-layer tensor descriptors.
// Responsibilities: map named GGUF tensors into typed layer structures for all six architectures with zero weight copying on CPU.
// Design intent: clean lifetime owner replacing LLamaWeights; supports both CPU-only and partial/full Vulkan GPU offload.
using Tedd.LLM.Kernels;
using Tedd.LLM.Gguf;
using Tedd.LLM.Tokenizer;

namespace Tedd.LLM.Model;

/// <summary>Per-layer GGUF tensor bindings across standard attention, hybrid recurrent, and Gemma 4 PLE blocks.</summary>
public sealed class LlmLayerWeights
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
    public static NextnWeights TryCreate(GgufFile file, LlmHyperParams hp, Func<int, LlmLayerWeights> loadBlock)
    {
        if (hp.NextnBlockCount == 0 || hp.Architecture != LlmArchitectureKind.Qwen35) return null;
        var il = hp.BlockCount;
        var p = $"blk.{il}.nextn.";
        // Own matrices for the embedding or for the output are not supported.
        if (file.TryGetTensor(p + "embed_tokens.weight", out _) || file.TryGetTensor(p + "shared_head_head.weight", out _)) return null;
        if (!file.TryGetTensor($"blk.{il}.attn_norm.weight", out _) || !file.TryGetTensor($"blk.{il}.ffn_gate.weight", out _)
            || !file.TryGetTensor($"blk.{il}.ffn_up.weight", out _) || !file.TryGetTensor($"blk.{il}.ffn_down.weight", out _)) return null;
        GgufTensorInfo Get(string name) => file.TryGetTensor(p + name, out var t) ? t : null;
        var result = new NextnWeights
        {
            Block = loadBlock(il), Projection = Get("eh_proj.weight"), EmbeddingNorm = Get("enorm.weight"), HiddenNorm = Get("hnorm.weight"),
            OutputNorm = Get("shared_head_norm.weight")
        };

        long embd = hp.EmbeddingLength, head = hp.HeadDim(il), q = hp.HeadCount * head, kv = hp.HeadCountKv(il) * head, ffn = hp.FeedForwardLength(il);
        static bool Has(GgufTensorInfo t, long columns, long rows) => t != null && t.Ne0 == columns && t.Ne1 == rows && t.Ne2 == 1 && t.Ne3 == 1;
        static bool IsNorm(GgufTensorInfo t, long length) => Has(t, length, 1) && t.Type == GgmlType.F32;
        var b = result.Block;
        return kv > 0 && Has(result.Projection, 2 * embd, embd) && IsNorm(result.EmbeddingNorm, embd) && IsNorm(result.HiddenNorm, embd) && IsNorm(result.OutputNorm, embd)
            && IsNorm(b.AttnNorm, embd) && Has(b.AttnQ, embd, 2 * q) && Has(b.AttnK, embd, kv) && Has(b.AttnV, embd, kv) && Has(b.AttnO, q, embd)
            && IsNorm(b.AttnQNorm, head) && IsNorm(b.AttnKNorm, head) && b.AttnQBias == null && b.AttnKBias == null && b.AttnVBias == null
            && IsNorm(b.FfnNorm, embd) && Has(b.FfnGate, embd, ffn) && Has(b.FfnUp, embd, ffn) && Has(b.FfnDown, ffn, embd)
            ? result
            : null;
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

            GgufTensorInfo Opt(string name) => gguf.TryGetTensor(name, out var t) ? t : null;

            var tokenEmbd = gguf.RequireTensor("token_embd.weight");
            var outputNorm = Opt("output_norm.weight")
                ?? Opt("token_embd_norm.weight")
                ?? throw new InvalidDataException("GGUF missing output_norm.weight / token_embd_norm.weight.");
            var outputWeight = Opt("output.weight") ?? tokenEmbd;

            var pleTok = Opt("per_layer_token_embd.weight");
            var pleProj = Opt("per_layer_model_proj.weight");
            var pleNorm = Opt("per_layer_proj_norm.weight");
            var ropeFreqs = Opt("rope_freqs.weight");

            // Newer files join two matrices with the same input into one, which has the rows of the first matrix and then those of the second.
            (GgufTensorInfo First, GgufTensorInfo Second) Pair(string joined, string first, string second, long firstRows, long secondRows)
            {
                if (Opt(joined) is not { } both) return (Opt(first), Opt(second));
                if (both.Ne1 != firstRows + secondRows) throw new InvalidDataException($"Tensor '{joined}' has {both.Ne1} rows, but the model needs {firstRows} + {secondRows}.");
                return (both.Rows(0, firstRows), both.Rows(firstRows, secondRows));
            }

            LlmLayerWeights LoadBlock(int i)
            {
                var p = $"blk.{i}.";
                var values = (long)hparams.SsmStateSize * hparams.SsmTimeStepRank;
                var (qkv, gate) = Pair(p + "attn_qkv_gate.weight", p + "attn_qkv.weight", p + "attn_gate.weight", 2L * hparams.SsmStateSize * hparams.SsmGroupCount + values, values);
                var (beta, alpha) = Pair(p + "ssm_beta_alpha.weight", p + "ssm_beta.weight", p + "ssm_alpha.weight", hparams.SsmTimeStepRank, hparams.SsmTimeStepRank);
                var attnNorm = gguf.RequireTensor(p + "attn_norm.weight");
                var ffnNorm = Opt(p + "ffn_norm.weight");
                var attnPostNorm = Opt(p + "post_attention_norm.weight");

                return new LlmLayerWeights
                {
                    Index = i,
                    AttnNorm = attnNorm,
                    AttnQ = Opt(p + "attn_q.weight"),
                    AttnK = Opt(p + "attn_k.weight"),
                    AttnV = Opt(p + "attn_v.weight"),
                    AttnO = Opt(p + "attn_output.weight"),
                    AttnQBias = Opt(p + "attn_q.bias"),
                    AttnKBias = Opt(p + "attn_k.bias"),
                    AttnVBias = Opt(p + "attn_v.bias"),
                    AttnQNorm = Opt(p + "attn_q_norm.weight"),
                    AttnKNorm = Opt(p + "attn_k_norm.weight"),
                    AttnPostNorm = attnPostNorm,
                    FfnNorm = ffnNorm ?? attnPostNorm,
                    FfnGate = gguf.RequireTensor(p + "ffn_gate.weight"),
                    FfnUp = gguf.RequireTensor(p + "ffn_up.weight"),
                    FfnDown = gguf.RequireTensor(p + "ffn_down.weight"),
                    FfnPostNorm = Opt(p + "post_ffw_norm.weight"),
                    SsmQkv = qkv,
                    SsmGate = gate,
                    SsmConv1d = Opt(p + "ssm_conv1d.weight"),
                    SsmDtBias = Opt(p + "ssm_dt.bias"),
                    SsmA = Opt(p + "ssm_a"),
                    SsmAlpha = alpha,
                    SsmBeta = beta,
                    SsmNorm = Opt(p + "ssm_norm.weight"),
                    SsmOut = Opt(p + "ssm_out.weight"),
                    ShortConvInProj = Opt(p + "shortconv.in_proj.weight"),
                    ShortConvConv = Opt(p + "shortconv.conv.weight"),
                    ShortConvOutProj = Opt(p + "shortconv.out_proj.weight"),
                    PleInpGate = Opt(p + "inp_gate.weight"),
                    PleProj = Opt(p + "proj.weight"),
                    PlePostNorm = Opt(p + "post_norm.weight"),
                    LayerOutputScale = Opt(p + "layer_output_scale.weight"),
                };
            }

            var layers = new LlmLayerWeights[hparams.BlockCount];
            for (var i = 0; i < layers.Length; i++) layers[i] = LoadBlock(i);

            var tokenizer = Task.Run(() => LlmTokenizer.FromGguf(gguf));
            // The first text compiles the methods of the tokenizer, so that the first prompt does not wait for this.
            _ = tokenizer.ContinueWith(static (Task<LlmTokenizer> t) => t.Result.Tokenize("Hello, world", addBos: false), CancellationToken.None, TaskContinuationOptions.OnlyOnRanToCompletion, TaskScheduler.Default);
            return new LlmWeights(gguf, tokenizer, hparams, tokenEmbd, outputNorm, outputWeight, pleTok, pleProj, pleNorm, ropeFreqs, layers)
            {
                Nextn = NextnWeights.TryCreate(gguf, hparams, LoadBlock)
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
