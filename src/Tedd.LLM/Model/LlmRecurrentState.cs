// Purpose: saved state of the recurrent layers (Qwen3.5 Gated DeltaNet, LFM2 ShortConv) at one position of a sequence.
// Responsibilities: define the size of the state of each layer, and hold one copy of all layers in one pinned block.
// Design intent: the KV rows of earlier tokens never change, thus this copy is all that a hybrid sequence needs to go back to the position without a new prefill.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Tedd.LLM.Model;

/// <summary>The recurrent state of a sequence after <see cref="TokenCount"/> tokens. Get it from <see cref="LlmEngine.ForwardTokensAndSave"/> or <see cref="LlmSequenceState.SaveRecurrentState"/>.</summary>
public sealed unsafe class LlmRecurrentState
{
    /// <summary>
    /// A state that is saved at a multiple of this number of tokens after the start of a pass does not change the rounding of the pass. The rest of the tokens, in one
    /// pass from such a state, has the same rounding too.
    /// </summary>
    public const int TokenAlignment = Kernels.CpuTensorOps.GdnBlockTokens;

    private readonly float[] _data; // Pinned, so that the workers of a pass can write to it.
    private readonly int[] _offsets; // Start of the Conv1D rows of each layer. The DeltaNet matrices follow them.

    internal LlmHyperParams Params { get; }

    /// <summary>Number of tokens that the state covers.</summary>
    public int TokenCount { get; internal set; }

    public long SizeInBytes => (long)_data.Length * sizeof(float);

    internal LlmRecurrentState(LlmHyperParams hparams)
    {
        Params = hparams;
        _offsets = new int[hparams.BlockCount];
        var total = 0;
        for (var il = 0; il < _offsets.Length; il++)
        {
            _offsets[il] = total;
            total = checked(total + ConvLength(hparams, il) + SsmLength(hparams, il));
        }
        _data = GC.AllocateUninitializedArray<float>(total, pinned: true);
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

    internal float* Conv(int il) => (float*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(_data)) + _offsets[il];

    internal float* Ssm(int il) => Conv(il) + ConvLength(Params, il);

    internal Span<float> ConvSpan(int il) => _data.AsSpan(_offsets[il], ConvLength(Params, il));

    internal Span<float> SsmSpan(int il) => _data.AsSpan(_offsets[il] + ConvLength(Params, il), SsmLength(Params, il));
}

/// <summary>Where a pass saves the recurrent state of one layer that is valid before token <see cref="Token"/> of its batch. The batch length means after the last token.</summary>
internal unsafe struct RecurrentSavePoint
{
    public int Token;
    public float* Conv, Ssm;
}
