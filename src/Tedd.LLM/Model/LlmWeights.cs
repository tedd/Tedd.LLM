// Purpose: own resident GGUF weights, parsed tokenizer, hyperparameters, and per-layer tensor descriptors.
// Responsibilities: map named GGUF tensors into typed layer structures for all six architectures with zero weight copying on CPU.
// Design intent: clean lifetime owner replacing LLamaWeights; supports both CPU-only and partial/full Vulkan GPU offload.
using Tedd.LLM.Kernels;
using System.Runtime.InteropServices;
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

/// <summary>Resident memory-mapped GGUF model containing tokenizer, hyperparameters, and tensor views.</summary>
public sealed class LlmWeights : IDisposable
{
    public GgufFile File { get; }
    public LlmTokenizer Tokenizer { get; }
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

    private bool _disposed;

    private LlmWeights(
        GgufFile file,
        LlmTokenizer tokenizer,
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
        Tokenizer = tokenizer;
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
            var tokenizer = LlmTokenizer.FromGguf(gguf);
            var hparams = LlmHyperParams.FromGguf(gguf, tokenizer.VocabSize);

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

            var layers = new LlmLayerWeights[hparams.BlockCount];
            for (var i = 0; i < hparams.BlockCount; i++)
            {
                var p = $"blk.{i}.";
                var attnNorm = gguf.RequireTensor(p + "attn_norm.weight");
                var ffnNorm = Opt(p + "ffn_norm.weight");
                var attnPostNorm = Opt(p + "post_attention_norm.weight");

                layers[i] = new LlmLayerWeights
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
                    SsmQkv = Opt(p + "attn_qkv.weight"),
                    SsmGate = Opt(p + "attn_gate.weight"),
                    SsmConv1d = Opt(p + "ssm_conv1d.weight"),
                    SsmDtBias = Opt(p + "ssm_dt.bias"),
                    SsmA = Opt(p + "ssm_a"),
                    SsmAlpha = Opt(p + "ssm_alpha.weight"),
                    SsmBeta = Opt(p + "ssm_beta.weight"),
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

            return new LlmWeights(gguf, tokenizer, hparams, tokenEmbd, outputNorm, outputWeight, pleTok, pleProj, pleNorm, ropeFreqs, layers);
        }
        catch
        {
            gguf.Dispose();
            throw;
        }
    }

    private readonly object _interleaveLock = new();
    private readonly List<GgufTensorInfo> _interleaved = [];
    private unsafe byte* _interleavedMemory;
    private bool _interleaveDone;

    /// <summary>Bytes of private memory that the interleaved copies use.</summary>
    internal long InterleavedBytes { get; private set; }

    /// <summary>The source of a small approximation of <see cref="OutputWeight"/>, or null if the matrix is not suitable or has no interleaved copy.</summary>
    internal OutputSketchSource OutputSketches { get; private set; }

    /// <summary>
    /// Copy the projection matrices into the layout of the single-token CPU kernels. The copies need private memory of about the size of the matrices.
    /// The GGUF rows stay mapped for the embedding lookup. If memory is insufficient, all matrices keep only their GGUF rows.
    /// </summary>
    internal unsafe void InterleaveForDecode(int threads)
    {
        lock (_interleaveLock)
        {
            if (_interleaveDone || _disposed) return;
            _interleaveDone = true;

            List<GgufTensorInfo> tensors = [];
            void Add(params ReadOnlySpan<GgufTensorInfo> candidates)
            {
                foreach (var t in candidates)
                    if (t != null && t.Ne2 == 1 && t.Ne3 == 1 && InterleavedMatVec.Supports(t.Type, t.Ne0, t.Ne1) && !tensors.Contains(t))
                        tensors.Add(t);
            }
            foreach (var l in Layers)
                Add(l.AttnQ, l.AttnK, l.AttnV, l.AttnO, l.FfnGate, l.FfnUp, l.FfnDown,
                    l.SsmQkv, l.SsmGate, l.SsmAlpha, l.SsmBeta, l.SsmOut,
                    l.ShortConvInProj, l.ShortConvOutProj, l.PleInpGate, l.PleProj);
            Add(OutputWeight, PerLayerModelProj);
            if (tensors.Count == 0) return;

            // One allocation and one dispatch for all tensors: the page faults of the copy then occur in parallel, in blocks of successive pages.
            var tasks = new InterleaveTask[tensors.Count];
            long bytes = 0;
            var units = 0;
            for (var i = 0; i < tasks.Length; i++)
            {
                var t = tensors[i];
                var k = checked((int)t.Ne0);
                var panelBytes = InterleavedMatVec.PanelBytes(t.Type, k);
                var panels = checked((int)(t.Ne1 / InterleavedMatVec.Rows));
                var unitPanels = (int)Math.Clamp(InterleaveUnitBytes / panelBytes, 1, panels);
                tasks[i] = new InterleaveTask
                {
                    Type = t.Type, Source = t.DataPointer, TargetOffset = bytes, RowBytes = t.RowBytes, PanelBytes = panelBytes, K = k,
                    Panels = panels, UnitPanels = unitPanels, FirstUnit = units
                };
                units += (panels + unitPanels - 1) / unitPanels;
                bytes += (panels * panelBytes + 4095) & ~4095L;
            }

            byte* memory;
            try { memory = (byte*)NativeMemory.AlignedAlloc(checked((nuint)bytes), 4096); }
            catch (OutOfMemoryException) { return; } // All matrices use the GGUF rows.
            fixed (InterleaveTask* first = tasks)
            {
                var job = new InterleaveJob { Tasks = first, TaskCount = tasks.Length, Units = units, Memory = memory };
                CpuWorkerPool.Shared.Run(Math.Clamp(units, 1, Math.Max(1, threads)), &InterleaveWorker, &job, workSharing: true);
            }
            for (var i = 0; i < tasks.Length; i++)
            {
                tensors[i].InterleavedRowBytes = tasks[i].PanelBytes / InterleavedMatVec.Rows;
                tensors[i].Interleaved = memory + tasks[i].TargetOffset;
            }
            _interleavedMemory = memory;
            _interleaved.AddRange(tensors);
            InterleavedBytes = bytes;
            if (OutputWeight.Ne1 == Params.VocabSize && OutputSketch.Supports(OutputWeight)) OutputSketches = new OutputSketchSource(OutputWeight);
            _sequence = DecodeSequence();
            _sequence.Link();
        }
    }

    private WeightSequence _sequence;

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

    private const long InterleaveUnitBytes = 256 * 1024;

    private unsafe struct InterleaveTask
    {
        public GgmlType Type;
        public byte* Source;
        public long TargetOffset;
        public long RowBytes;
        public long PanelBytes;
        public int K;
        public int Panels;
        public int UnitPanels;
        public int FirstUnit;
    }

    private unsafe struct InterleaveJob
    {
        public InterleaveTask* Tasks;
        public int TaskCount;
        public int Units;
        public byte* Memory;
        public int NextUnit;
    }

    private static unsafe void InterleaveWorker(int tid, int nThreads, void* state)
    {
        ref var job = ref *(InterleaveJob*)state;
        var i = 0;
        while (true)
        {
            var unit = Interlocked.Increment(ref job.NextUnit) - 1;
            if (unit >= job.Units) return;
            // The units of one worker only increase.
            while (i + 1 < job.TaskCount && job.Tasks[i + 1].FirstUnit <= unit) i++;
            ref var t = ref job.Tasks[i];
            var p = (unit - t.FirstUnit) * t.UnitPanels;
            for (var end = Math.Min(t.Panels, p + t.UnitPanels); p < end; p++)
                InterleavedMatVec.Interleave(t.Type, t.Source + p * InterleavedMatVec.Rows * t.RowBytes, t.RowBytes, t.K, job.Memory + t.TargetOffset + p * t.PanelBytes);
        }
    }

    public unsafe void Dispose()
    {
        lock (_interleaveLock)
        {
            if (_disposed) return;
            _disposed = true;
            _sequence?.Dispose(); // Workers can still load weights for a next step.
            OutputSketches?.Dispose(); // Its build reads the rows of the file.
            OutputSketches = null;
            foreach (var tensor in _interleaved) tensor.Interleaved = null;
            _interleaved.Clear();
            CpuWorkerPool.Shared.WaitForLateWorkers();
            NativeMemory.AlignedFree(_interleavedMemory);
            _interleavedMemory = null;
        }
        File.Dispose();
    }
}
