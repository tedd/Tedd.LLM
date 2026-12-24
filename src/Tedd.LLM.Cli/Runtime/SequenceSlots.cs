// Purpose: keep the KV caches of the last conversations of one model, for prompt prefix reuse and for simultaneous generations.
// Responsibilities: limit the number of simultaneous generations, select the slot with the best cached prefix, copy a prefix that another conversation still needs, and limit the memory
// of idle caches. For models with recurrent layers, also select the positions of a prompt where the state is saved.
// Design intent: all methods that read or change a sequence run while the caller owns the engine (EngineScheduler.RunAsync), thus no sequence changes during a copy.
using Tedd.LLM.Model;
using Tedd.LLM.Tokenizer;

namespace Tedd.LLM.Cli.Runtime;

/// <summary>One KV cache and the tokens that it contains.</summary>
internal sealed class SequenceSlot
{
    /// <summary>The first <paramref name="Count"/> elements of <paramref name="Tokens"/>.</summary>
    public sealed record Content(int[] Tokens, int Count)
    {
        public static readonly Content Empty = new([], 0);
        public ReadOnlySpan<int> Span => Tokens.AsSpan(0, Count);
    }

    public LlmSequenceState Sequence;
    /// <summary>Tokens that are certainly in the cache. A running generation publishes its prompt here after each chunk. Immutable, because other generations read it.</summary>
    public volatile Content Cached = Content.Empty;
    /// <summary>States of the recurrent layers at some positions of <see cref="Cached"/>, in ascending order. Empty for models without such layers. Immutable.</summary>
    public volatile LlmRecurrentState[] States = [];
    /// <summary>Length of the last prompt. The generated tokens follow it.</summary>
    public int PromptTokens;
    /// <summary>A generation failed, thus the present state of the recurrent layers can belong to an incomplete pass. The saved states stay valid.</summary>
    public bool HasUnknownState;
    public volatile bool InUse;
    public long LastUse;
}

internal sealed class SequenceSlots : IDisposable
{
    /// <summary>A copy of a shorter prefix is not worth a second KV cache, and a shorter distance is not worth a saved state.</summary>
    private const int MinCopiedTokens = 32;

    /// <summary>Limit for the saved states of one slot. All idle slots together can have twice this size.</summary>
    private const long MaxStateBytes = 128L << 20;

    private readonly LlmEngine _engine;
    private readonly SequenceSlot[] _slots;
    private readonly SemaphoreSlim _free;
    private readonly int _maxIdleTokens;
    private readonly bool _recurrent;
    private readonly int _turnToken = -1;
    private long _clock;

    public SequenceSlots(LlmEngine engine, int count, int maxIdleTokens)
    {
        _engine = engine;
        _slots = Enumerable.Range(0, count).Select(_ => new SequenceSlot()).ToArray();
        _free = new SemaphoreSlim(count, count);
        _maxIdleTokens = maxIdleTokens;
        _recurrent = engine.Weights.Params.HasAnyRecurrentLayer;
        // The supported models with recurrent layers use the ChatML format.
        if (_recurrent && engine.Weights.Tokenizer.Tokenize("<|im_start|>", addBos: false) is [var token] && engine.Weights.Tokenizer.GetTokenType(token) != LlmTokenType.Normal) _turnToken = token;
    }

    public int Count => _slots.Length;

    /// <summary>State of each slot, for diagnostics and tests.</summary>
    public IReadOnlyList<SequenceSlot> All => _slots;

    /// <summary>Wait until fewer than <see cref="Count"/> generations run. Call <see cref="Exit"/> once afterwards.</summary>
    public Task EnterAsync(CancellationToken ct) => _free.WaitAsync(ct);

    public void Exit(SequenceSlot slot)
    {
        if (slot != null)
        {
            slot.LastUse = Interlocked.Increment(ref _clock);
            slot.InUse = false;
        }
        _free.Release();
    }

    /// <summary>What a slot has in common with a prompt.</summary>
    /// <param name="Common">Equal tokens at the start.</param>
    /// <param name="Usable">Tokens after which the sequence can continue: all equal tokens, or fewer if the model has recurrent layers.</param>
    /// <param name="State">The state after the usable tokens, if the sequence must go back to it.</param>
    private readonly record struct Prefix(int Common, int Usable, LlmRecurrentState State);

    /// <summary>
    /// Get a sequence that contains the longest possible prefix of <paramref name="prompt"/>, but not all of it, because the last token must give logits.
    /// The caller owns the engine.
    /// </summary>
    /// <param name="savePositions">Token counts, in ascending order, at which the caller must save the state of the recurrent layers. Give the states to <see cref="AddStates"/>.</param>
    public SequenceSlot Take(int[] prompt, bool reuse, out int cachedTokens, out int[] savePositions)
    {
        SequenceSlot own = null, source = null;
        Prefix ownPrefix = default, sourcePrefix = default;
        var similar = 0;
        foreach (var slot in _slots)
        {
            var prefix = reuse ? FindPrefix(slot, prompt) : default;
            similar = Math.Max(similar, prefix.Common);
            if (prefix.Usable > sourcePrefix.Usable) (source, sourcePrefix) = (slot, prefix);
            if (!slot.InUse && (own == null || prefix.Usable > ownPrefix.Usable || (prefix.Usable == ownPrefix.Usable && IsBetterVictim(slot, own)))) (own, ownPrefix) = (slot, prefix);
        }

        // Continue in the same cache only if this is the same conversation, or if a copy of the common tokens costs more than the other tokens are worth: the evaluation
        // of a token takes about 30 times as long as its copy, and it is not certain that the other conversation continues. Otherwise use the least valuable slot.
        var isOther = Math.Min(own.PromptTokens, own.Cached.Count) - ownPrefix.Common >= Math.Max(MinCopiedTokens, ownPrefix.Common / 8);
        if (isOther || ownPrefix.Common * 2 < own.Cached.Count)
        {
            foreach (var slot in _slots)
                if (!slot.InUse && IsBetterVictim(slot, own)) own = slot;
            ownPrefix = reuse ? FindPrefix(own, prompt) : default;
        }

        if (source != own && sourcePrefix.Usable - ownPrefix.Usable >= MinCopiedTokens)
        {
            Clear(own); // The new sequence can use its memory.
            own.Sequence = sourcePrefix.State != null ? _engine.ForkSequence(source.Sequence, sourcePrefix.State) : _engine.ForkSequence(source.Sequence, sourcePrefix.Usable);
            own.States = source.States;
            ownPrefix = sourcePrefix;
        }
        else if (ownPrefix.State != null) _engine.RewindSequence(own.Sequence, ownPrefix.State);
        else if (own.Sequence == null) own.Sequence = _engine.CreateSequence();
        else if (own.HasUnknownState || own.Sequence.TokenCount != ownPrefix.Usable) _engine.RewindSequence(own.Sequence, ownPrefix.Usable); // To 0 after a failure.

        own.HasUnknownState = false;
        own.States = Array.FindAll(own.States, s => s.TokenCount <= ownPrefix.Usable);
        own.Cached = new(prompt, ownPrefix.Usable);
        own.PromptTokens = prompt.Length;
        own.InUse = true;
        cachedTokens = ownPrefix.Usable;
        savePositions = reuse && _recurrent && !_engine.IsGpuActive ? SelectSavePositions(prompt, _turnToken, similar, cachedTokens, own.States is [.., var state] ? state.TokenCount : 0) : [];
        return own;
    }

    private Prefix FindPrefix(SequenceSlot slot, int[] prompt)
    {
        if (slot.Sequence == null) return default;
        var cached = slot.Cached;
        var common = cached.Span.CommonPrefixLength(prompt.AsSpan(0, prompt.Length - 1));
        if (!_recurrent) return new(common, common, null);

        // Recurrent layers have only the state after the last token, and the saved states.
        if (!slot.InUse && !slot.HasUnknownState && common == cached.Count && common == slot.Sequence.TokenCount) return new(common, common, null);
        var state = Array.FindLast(slot.States, s => s.TokenCount <= common);
        return new(common, state?.TokenCount ?? 0, state);
    }

    /// <summary>
    /// Positions of a prompt after which a later prompt will probably be different: after the system prompt (other conversations), before the last user turn (a changed
    /// question), before the last turn (the client can send back the reply without its thoughts), and where this prompt differs from an earlier one.
    /// A prompt without turns gets a state near its end.
    /// </summary>
    /// <param name="similar">Tokens that are equal to the start of an earlier prompt.</param>
    /// <param name="start">The first token that will be evaluated.</param>
    /// <param name="lastState">Position of the last state that the slot has, or 0.</param>
    internal static int[] SelectSavePositions(ReadOnlySpan<int> prompt, int turnToken, int similar, int start, int lastState)
    {
        // The first turn is the system prompt, perhaps after a BOS token.
        var first = prompt.IndexOf(turnToken);
        if (first is 0 or 1) first = prompt[2..].IndexOf(turnToken) + 2;
        var last = prompt.LastIndexOf(turnToken);
        var question = last > 0 ? prompt[..last].LastIndexOf(turnToken) : 0;
        var end = last >= 0 && prompt.Length - last <= 2 * MinCopiedTokens ? 0 : prompt.Length - 1;
        Span<int> candidates = [similar > start ? similar : 0, first, question, last, end];
        candidates.Sort();
        var positions = new List<int>(candidates.Length);
        foreach (var candidate in candidates)
        {
            var position = candidate - candidate % LlmRecurrentState.TokenAlignment;
            if (position < start || position - lastState < MinCopiedTokens) continue;
            positions.Add(position);
            lastState = position;
        }
        return [.. positions];
    }

    /// <summary>Keep states that the generation of the slot has saved. The caller owns the engine.</summary>
    public static void AddStates(SequenceSlot slot, LlmRecurrentState[] states)
    {
        if (states.Length == 0) return;
        List<LlmRecurrentState> all = [.. slot.States, .. states];
        var limit = (int)Math.Clamp(MaxStateBytes / Math.Max(1, all[0].SizeInBytes), 4, 16);
        while (all.Count > limit)
        {
            // Keep the first state (system prompt) and the last two. Of the others, remove the one that costs the fewest tokens, relative to its age.
            var worst = 1;
            for (var i = 2; i < all.Count - 2; i++)
                if (Value(i) < Value(worst)) worst = i;
            all.RemoveAt(worst);
        }
        slot.States = [.. all];

        double Value(int i) => (all[i].TokenCount - all[i - 1].TokenCount) / (double)(all[^1].TokenCount - all[i].TokenCount);
    }

    private static bool IsBetterVictim(SequenceSlot a, SequenceSlot b) => (a.Cached.Count == 0) != (b.Cached.Count == 0) ? a.Cached.Count == 0 : a.LastUse < b.LastUse;

    /// <summary>
    /// True if the idle caches contain more tokens than one complete context, if they have memory for more than two, or if they need too much memory for saved states. Tokens that cannot be reused
    /// count too, thus <see cref="SequenceSlot.Cached"/> does not give the size. A cache starts with memory for 256 tokens and grows to at most twice its content, but it keeps its memory when a
    /// short prompt replaces a long one.
    /// </summary>
    public bool NeedsTrim => SumOfIdle(s => s.TokenCount) > _maxIdleTokens || SumOfIdle(Capacity) > 2L * _maxIdleTokens ||
        (_recurrent && _slots.Where(s => !s.InUse).SelectMany(s => s.States).Distinct().Sum(s => s.SizeInBytes) > 2 * MaxStateBytes);

    private long SumOfIdle(Func<LlmSequenceState, int> size) => _slots.Sum(s => !s.InUse && s.Sequence is { } sequence ? (long)size(sequence) : 0);

    /// <summary>Tokens for which a sequence has memory. The GPU backend has the memory of its sequences, thus this is 0 for them.</summary>
    private static int Capacity(LlmSequenceState sequence) => sequence.KvLayers.Max(l => l?.CapacityTokens ?? 0);

    /// <summary>True if a copy of the content needs less than half of the memory. A copy has a capacity of at least 64 tokens.</summary>
    private static bool IsTooLarge(LlmSequenceState sequence) => Capacity(sequence) > 2 * Math.Max(sequence.TokenCount, 64);

    /// <summary>
    /// Reduce the memory of the idle caches: first remove those that cannot be reused, then copy a short content out of a cache that is too large for it, then remove the oldest ones. Without the
    /// copies, nearly empty caches would displace a long conversation. The caller owns the engine.
    /// </summary>
    public void Trim()
    {
        while (NeedsTrim)
        {
            var victim = _slots.Where(s => !s.InUse && s.Sequence != null).OrderBy(s => s.Cached.Count > 0).ThenBy(s => !IsTooLarge(s.Sequence)).ThenBy(s => s.LastUse).FirstOrDefault();
            if (victim == null) return;
            if (victim.Cached.Count > 0 && IsTooLarge(victim.Sequence))
            {
                var large = victim.Sequence;
                victim.Sequence = _engine.ForkSequence(large);
                large.Dispose();
            }
            else Clear(victim);
        }
    }

    private static void Clear(SequenceSlot slot)
    {
        slot.Cached = SequenceSlot.Content.Empty;
        slot.States = [];
        slot.Sequence?.Dispose();
        slot.Sequence = null;
    }

    public void Dispose()
    {
        foreach (var slot in _slots) Clear(slot);
        _free.Dispose();
    }
}
