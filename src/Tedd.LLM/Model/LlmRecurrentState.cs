// Purpose: state of the recurrent layers (Qwen3.5 Gated DeltaNet, LFM2 ShortConv) at one position of a sequence.
// Responsibilities: define the size of the state of each layer, and hold the state of all layers in pinned arrays.
// Design intent: the KV rows of earlier tokens never change, thus a copy of this state is all that a hybrid sequence needs to go back to the position without a new
// prefill. A sequence and a saved state use the same object, so that they can also exchange it.
namespace Tedd.LLM.Model;

/// <summary>The recurrent state of a sequence after <see cref="TokenCount"/> tokens. Get it from <see cref="LlmEngine.ForwardTokensAndSave"/> or <see cref="LlmSequenceState.SaveRecurrentState"/>.</summary>
public sealed class LlmRecurrentState
{
    /// <summary>
    /// A state that is saved at a multiple of this number of tokens after the start of a pass does not change the rounding of the pass. The rest of the tokens, in one
    /// pass from such a state, has the same rounding too.
    /// </summary>
    public const int TokenAlignment = Kernels.CpuTensorOps.GdnBlockTokens;

    internal LlmHyperParams Params { get; }

    /// <summary>The Conv1D history of each layer, or null. The arrays are pinned, so that the workers of a pass can write to them.</summary>
    internal float[][] Conv { get; }

    /// <summary>The DeltaNet matrices of each layer, or null. The arrays are pinned.</summary>
    internal float[][] Ssm { get; }

    /// <summary>Number of tokens that the state covers.</summary>
    public int TokenCount { get; internal set; }

    public long SizeInBytes => Conv.Concat(Ssm).Sum(a => a == null ? 0L : a.Length) * sizeof(float);

    /// <summary>The state before the first token, or with <paramref name="isInitialized"/> = false a state without defined content.</summary>
    internal LlmRecurrentState(LlmHyperParams hparams, bool isInitialized = false)
    {
        float[] Allocate(int length) =>
            length == 0 ? null : isInitialized ? GC.AllocateArray<float>(length, pinned: true) : GC.AllocateUninitializedArray<float>(length, pinned: true);

        Params = hparams;
        Conv = new float[hparams.BlockCount][];
        Ssm = new float[hparams.BlockCount][];
        for (var il = 0; il < hparams.BlockCount; il++)
        {
            Conv[il] = Allocate(ConvLength(hparams, il));
            Ssm[il] = Allocate(SsmLength(hparams, il));
        }
    }

    /// <summary>Go back to the state before the first token.</summary>
    internal void Clear()
    {
        for (var il = 0; il < Conv.Length; il++)
        {
            Conv[il].AsSpan().Clear();
            Ssm[il].AsSpan().Clear();
        }
    }

    internal void CopyFrom(LlmRecurrentState other)
    {
        for (var il = 0; il < Conv.Length; il++)
        {
            other.Conv[il].AsSpan().CopyTo(Conv[il]);
            other.Ssm[il].AsSpan().CopyTo(Ssm[il]);
        }
    }

    /// <summary>Elements of the Conv1D history of a layer: the last inputs of each channel. 0 if the layer has none.</summary>
    internal static int ConvLength(LlmHyperParams hp, int il) => !hp.IsRecurrentLayer[il] ? 0 : hp.Architecture switch
    {
        LlmArchitectureKind.Qwen35 => hp.SsmStateSize * (2 * hp.SsmGroupCount + hp.SsmTimeStepRank) * (hp.SsmConvKernel - 1),
        LlmArchitectureKind.Lfm2 => hp.EmbeddingLength * (hp.ShortConvLCache - 1),
        _ => 0
    };

    /// <summary>Elements of the DeltaNet matrices of a layer: [V heads][head size][head size]. 0 if the layer has none.</summary>
    internal static int SsmLength(LlmHyperParams hp, int il) =>
        hp.IsRecurrentLayer[il] && hp.Architecture == LlmArchitectureKind.Qwen35 ? hp.SsmTimeStepRank * hp.SsmStateSize * hp.SsmStateSize : 0;

    /// <summary>Bytes of the recurrent layers in a snapshot. Each one has its index, the Conv1D history and the DeltaNet matrices, without rounding.</summary>
    internal static long SnapshotBytes(LlmHyperParams hp)
    {
        var bytes = 0L;
        for (var il = 0; il < hp.BlockCount; il++)
            if (hp.IsRecurrentLayer[il]) bytes += sizeof(int) + sizeof(float) * ((long)ConvLength(hp, il) + SsmLength(hp, il));
        return bytes;
    }
}

/// <summary>Where a pass saves the recurrent state of one layer that is valid before token <see cref="Token"/> of its batch. The batch length means after the last token.</summary>
internal unsafe struct RecurrentSavePoint
{
    public int Token;
    public float* Conv, Ssm;
}
