// Purpose: keep the KV caches of the last conversations of one model, for prompt prefix reuse and for simultaneous generations.
// Responsibilities: limit the number of simultaneous generations, select the slot with the best cached prefix, copy a prefix that another conversation still needs, and limit the memory
// of idle caches.
// Design intent: all methods that read or change a sequence run while the caller owns the engine (EngineScheduler.RunAsync), thus no sequence changes during a copy.
using Tedd.LLM.Model;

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
    public volatile bool InUse;
    public long LastUse;
}

internal sealed class SequenceSlots(LlmEngine engine, int count, int maxIdleTokens) : IDisposable
{
    /// <summary>A copy of a shorter prefix is not worth a second KV cache.</summary>
    private const int MinCopiedTokens = 32;

    private readonly SequenceSlot[] _slots = Enumerable.Range(0, count).Select(_ => new SequenceSlot()).ToArray();
    private readonly SemaphoreSlim _free = new(count, count);
    private long _clock;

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

    /// <summary>
    /// Get a sequence that contains the longest possible prefix of <paramref name="prompt"/>, but not all of it, because the last token must give logits.
    /// The caller owns the engine.
    /// </summary>
    public SequenceSlot Take(int[] prompt, bool reuse, out int cachedTokens)
    {
        var recurrent = engine.Weights.Params.HasAnyRecurrentLayer;
        SequenceSlot own = null, source = null;
        int ownPrefix = 0, sourcePrefix = 0;
        foreach (var slot in _slots)
        {
            var prefix = reuse ? CommonPrefix(slot, prompt, recurrent) : 0;
            if (prefix > sourcePrefix) (source, sourcePrefix) = (slot, prefix);
            if (!slot.InUse && (own == null || prefix > ownPrefix || (prefix == ownPrefix && IsBetterVictim(slot, own)))) (own, ownPrefix) = (slot, prefix);
        }

        // Continue in the same cache only if this is the same conversation. Otherwise keep it and use the least valuable slot.
        if (ownPrefix * 2 < own.Cached.Count)
        {
            foreach (var slot in _slots)
                if (!slot.InUse && IsBetterVictim(slot, own)) own = slot;
            ownPrefix = reuse ? CommonPrefix(own, prompt, recurrent) : 0;
        }

        if (source != own && !recurrent && sourcePrefix - ownPrefix >= MinCopiedTokens)
        {
            Clear(own); // The new sequence can use its memory.
            own.Sequence = engine.ForkSequence(source.Sequence, sourcePrefix);
            ownPrefix = sourcePrefix;
        }
        own.Sequence ??= engine.CreateSequence();
        if (own.Sequence.TokenCount != ownPrefix) engine.RewindSequence(own.Sequence, ownPrefix);
        own.Cached = new(prompt, ownPrefix);
        own.InUse = true;
        cachedTokens = ownPrefix;
        return own;
    }

    private static int CommonPrefix(SequenceSlot slot, int[] prompt, bool recurrent)
    {
        if (slot.Sequence == null) return 0;
        var cached = slot.Cached;
        var prefix = cached.Span.CommonPrefixLength(prompt.AsSpan(0, prompt.Length - 1));
        // Recurrent layers have only the state after the last token.
        return recurrent && (slot.InUse || prefix != cached.Count || prefix != slot.Sequence.TokenCount) ? 0 : prefix;
    }

    private static bool IsBetterVictim(SequenceSlot a, SequenceSlot b) => (a.Cached.Count == 0) != (b.Cached.Count == 0) ? a.Cached.Count == 0 : a.LastUse < b.LastUse;

    /// <summary>True if the idle caches need more memory than one complete context.</summary>
    public bool NeedsTrim => IdleTokens() > maxIdleTokens;

    /// <summary>Remove the oldest idle caches. The caller owns the engine.</summary>
    public void Trim()
    {
        while (NeedsTrim)
        {
            var oldest = _slots.Where(s => !s.InUse && s.Cached.Count > 0).MinBy(s => s.LastUse);
            if (oldest == null) return;
            Clear(oldest);
        }
    }

    private int IdleTokens() => _slots.Sum(s => s.InUse ? 0 : s.Cached.Count);

    private static void Clear(SequenceSlot slot)
    {
        slot.Cached = SequenceSlot.Content.Empty;
        slot.Sequence?.Dispose();
        slot.Sequence = null;
    }

    public void Dispose()
    {
        foreach (var slot in _slots) Clear(slot);
        _free.Dispose();
    }
}
