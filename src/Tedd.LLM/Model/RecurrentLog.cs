// Purpose: let a sequence with recurrent layers drop the last tokens of a pass, for speculative decoding.
// Responsibilities: hold the state that a pass with drafts writes, and the inputs of the recurrent layers for the tokens that the state of the sequence does not contain.
// Design intent: a copy of the state after each token would cost more time than a draft saves, because the state of Qwen3.5-0.8B has 20 MB. The inputs of one token have
// only 0.4 MB. The next pass adds the tokens to the state when it reads the state anyway.
using System.Runtime.InteropServices;
using Tedd.LLM.Kernels;

namespace Tedd.LLM.Model;

/// <summary>
/// The recurrent state of a sequence can be older than its KV cache by <see cref="Count"/> tokens. The next pass of <see cref="LlmEngine.ForwardDrafts"/> then calculates
/// the recurrent layers for these tokens again, from the rows in this log. The result has the same bits, because the rows are the same.
/// </summary>
internal sealed unsafe class RecurrentLog
{
    /// <summary>The most tokens that the log and a pass can have together.</summary>
    public const int Capacity = 2 * LlmEngine.MaxAllLogitsTokens;

    private readonly int[] _offsets;
    private readonly float* _rows;
    private readonly int _rowLength, _heads;
    private LlmRecurrentState _next;
    private int _passTokens; // The tokens of the last pass, while its state is in _next only

    public RecurrentLog(LlmHyperParams hp)
    {
        _next = new LlmRecurrentState(hp);
        var isDeltaNet = hp.Architecture == LlmArchitectureKind.Qwen35;
        _rowLength = isDeltaNet ? (2 * hp.SsmGroupCount + hp.SsmTimeStepRank) * hp.SsmStateSize : hp.EmbeddingLength;
        _heads = isDeltaNet ? hp.SsmTimeStepRank : 0;
        _offsets = new int[hp.BlockCount];
        var total = 0;
        for (var il = 0; il < _offsets.Length; il++)
        {
            _offsets[il] = total;
            if (hp.IsRecurrentLayer[il]) total = checked(total + Capacity * (_rowLength + 2 * _heads));
        }
        const int alignment = 64;
        Array = GC.AllocateUninitializedArray<float>(checked(total + (isDeltaNet ? Capacity * _rowLength : 0) + alignment / sizeof(float)), pinned: true);
        _rows = (float*)((Marshal.UnsafeAddrOfPinnedArrayElement(Array, 0) + alignment - 1) & -alignment);
        ConvOut = _rows + total;
    }

    /// <summary>Tokens of the sequence that its recurrent state does not contain.</summary>
    public int Count { get; private set; }

    /// <summary>The state that a pass with drafts writes. The state of the sequence does not change before the caller has chosen the tokens.</summary>
    public LlmRecurrentState Next => _next;

    /// <summary>The memory of all rows, for the inputs of a dispatch.</summary>
    public float[] Array { get; }

    /// <summary>The input of the convolution of a layer, one row per token.</summary>
    public float* Rows(int il) => _rows + _offsets[il];

    /// <summary>The first gates of a DeltaNet layer, one row per token.</summary>
    public float* Alpha(int il) => Rows(il) + Capacity * _rowLength;

    /// <summary>The second gates of a DeltaNet layer, one row per token.</summary>
    public float* Beta(int il) => Alpha(il) + Capacity * _heads;

    /// <summary>Space for the output of the convolution of one DeltaNet layer.</summary>
    public float* ConvOut { get; }

    /// <summary>Call this after a pass that has used the rows of the log. A pass with one token has written the state of the sequence itself.</summary>
    public void EndPass(int tokens)
    {
        if (tokens > 1) _passTokens = tokens;
        else Count = 0;
    }

    /// <summary>Keep the first <paramref name="tokens"/> of the last pass in the sequence, and remove the others.</summary>
    public void Keep(LlmSequenceState seq, int tokens)
    {
        if (_passTokens == 0) return;
        if (tokens == _passTokens)
        {
            seq.ExchangeRecurrentState(ref _next);
            Count = 0;
        }
        else
        {
            seq.TokenCount -= _passTokens - tokens;
            Count += tokens;
        }
        _passTokens = 0;
    }
}
