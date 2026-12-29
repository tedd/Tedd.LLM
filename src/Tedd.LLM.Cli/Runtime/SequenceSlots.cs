// Purpose: keep the KV caches of active and evicted conversations of one model, for prompt prefix reuse, host-RAM chat swapping, and simultaneous generations.
// Responsibilities: limit the number of simultaneous generations, select the live slot or parked RAM checkpoint with the best cached prefix, swap evicted GPU/CPU
// conversations to compact FP16 RAM snapshots and upload them back on resume, support explicit slot save/restore/erase, and bound idle slot and RAM cache memory.
// Design intent: all methods that read or change a sequence run while the caller owns the engine (EngineScheduler.RunAsync), thus no sequence changes during a copy.
using System.Buffers.Binary;
using System.Globalization;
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

/// <summary>An evicted conversation parked in host RAM as a compact FP16 KV (+ FP32 recurrent) checkpoint, ready to upload back to a GPU or CPU slot on resume.</summary>
internal sealed class ParkedChat
{
    public SequenceSlot.Content Cached = SequenceSlot.Content.Empty;
    public int PromptTokens;
    public byte[] Snapshot = [];
    public LlmRecurrentState[] States = [];
    public long LastUse;
}

internal sealed class SequenceSlots : IDisposable
{
    /// <summary>A copy of a shorter prefix is not worth a second KV cache, and a shorter distance is not worth a saved state.</summary>
    internal const int MinCopiedTokens = 32;

    /// <summary>Limit for the saved states of one slot. All idle slots together can have twice this size.</summary>
    private const long MaxStateBytes = 128L << 20;

    /// <summary>Default maximum host-RAM budget for parked chat snapshots (up to 8 GiB, capped at 25% of physical RAM, minimum 256 MiB).</summary>
    public const long DefaultMaxCacheRamMib = 8192;

    private const uint SlotFileMagic = 0x544C5354u; // "TSLT"
    private const int SlotFileVersion = 1;

    private readonly LlmEngine _engine;
    private readonly SequenceSlot[] _slots;
    private readonly List<ParkedChat> _parked = [];
    private readonly SemaphoreSlim _free;
    private readonly int _maxIdleTokens;
    private readonly long _maxCacheBytes;
    private readonly bool _recurrent;
    private readonly int _turnToken = -1;
    private long _clock;

    public SequenceSlots(LlmEngine engine, int count, int maxIdleTokens, long? maxCacheBytes = null)
    {
        _engine = engine;
        _slots = Enumerable.Range(0, count).Select(_ => new SequenceSlot()).ToArray();
        _free = new SemaphoreSlim(count, count);
        _maxIdleTokens = maxIdleTokens;
        _maxCacheBytes = maxCacheBytes ?? ResolveCacheRamBytes(null);
        _recurrent = engine.Weights.Params.HasAnyRecurrentLayer;
        // The supported models with recurrent layers use the ChatML format.
        if (_recurrent && engine.Weights.Tokenizer.Tokenize("<|im_start|>", addBos: false) is [var token] && engine.Weights.Tokenizer.GetTokenType(token) != LlmTokenType.Normal) _turnToken = token;
    }

    /// <summary>Resolve the host-RAM prompt cache budget in bytes from an option (in MiB), <c>LLAMA_ARG_CACHE_RAM</c>, or physical RAM.</summary>
    public static long ResolveCacheRamBytes(long? requestedMib, long physicalMemoryBytes = 0)
    {
        var mib = requestedMib;
        if (!mib.HasValue && long.TryParse(Environment.GetEnvironmentVariable("LLAMA_ARG_CACHE_RAM"), NumberStyles.Integer, CultureInfo.InvariantCulture, out var envMib))
            mib = envMib;

        if (mib.HasValue)
        {
            if (mib.Value == 0) return 0;
            if (mib.Value < 0) return long.MaxValue;
            return mib.Value >= long.MaxValue >> 20 ? long.MaxValue : mib.Value << 20;
        }

        if (physicalMemoryBytes <= 0)
            physicalMemoryBytes = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
        if (physicalMemoryBytes <= 0)
            return DefaultMaxCacheRamMib << 20;
        return Math.Clamp(physicalMemoryBytes / 4, 256L << 20, DefaultMaxCacheRamMib << 20);
    }

    public int Count => _slots.Length;

    /// <summary>Maximum bytes of parked conversation snapshots kept in host RAM (0 disables parking).</summary>
    public long MaxCacheBytes => _maxCacheBytes;

    /// <summary>Conversations currently parked in host RAM.</summary>
    public IReadOnlyList<ParkedChat> Parked => _parked;

    /// <summary>Total bytes currently used by parked conversation snapshots and their recurrent states.</summary>
    public long ParkedBytes => TotalParkedBytes();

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

    /// <summary>What a slot or parked checkpoint has in common with a prompt.</summary>
    /// <param name="Common">Equal tokens at the start.</param>
    /// <param name="Usable">Tokens after which the sequence can continue: all equal tokens, or fewer if the model has recurrent layers.</param>
    /// <param name="State">The state after the usable tokens, if the sequence must go back to it.</param>
    private readonly record struct Prefix(int Common, int Usable, LlmRecurrentState State);

    /// <summary>
    /// Get a sequence that contains the longest possible prefix of <paramref name="prompt"/>, but not all of it, because the last token must give logits.
    /// The caller owns the engine.
    /// </summary>
    /// <param name="savePositions">Token counts, in ascending order, at which the caller must save the state of the recurrent layers. Give the states to <see cref="AddStates"/>.</param>
    /// <param name="preferredSlot">Optional slot index requested by the caller (<c>-1</c> = automatic).</param>
    public SequenceSlot Take(int[] prompt, bool reuse, out int cachedTokens, out int[] savePositions, int preferredSlot = -1)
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

        if ((uint)preferredSlot < (uint)_slots.Length && !_slots[preferredSlot].InUse)
        {
            own = _slots[preferredSlot];
            ownPrefix = reuse ? FindPrefix(own, prompt) : default;
        }
        else if (IsOtherConversation(own.PromptTokens, own.Cached.Count, ownPrefix.Common) || ownPrefix.Common * 2 < own.Cached.Count)
        {
            // Continue in the same cache only if this is the same conversation, or if a copy of the common tokens costs more than the other tokens are worth: the evaluation
            // of a token takes about 30 times as long as its copy, and it is not certain that the other conversation continues. Otherwise use the least valuable slot.
            foreach (var slot in _slots)
                if (!slot.InUse && IsBetterVictim(slot, own)) own = slot;
            ownPrefix = reuse ? FindPrefix(own, prompt) : default;
        }

        ParkedChat bestParked = null;
        Prefix parkedPrefix = default;
        if (reuse && _parked.Count > 0)
        {
            foreach (var parked in _parked)
            {
                var prefix = FindParkedPrefix(parked, prompt);
                similar = Math.Max(similar, prefix.Common);
                if (prefix.Usable > parkedPrefix.Usable || (prefix.Usable == parkedPrefix.Usable && prefix.Usable > 0 && IsBetterParkedMatch(parked, bestParked, prefix.Common)))
                    (bestParked, parkedPrefix) = (parked, prefix);
            }
        }

        var bestLiveUsable = Math.Max(ownPrefix.Usable, source != own ? sourcePrefix.Usable : 0);
        if (bestParked != null && parkedPrefix.Usable >= bestLiveUsable + MinCopiedTokens)
        {
            var resumeSame = !IsOtherConversation(bestParked.PromptTokens, bestParked.Cached.Count, parkedPrefix.Common);
            if (resumeSame) _parked.Remove(bestParked);
            else bestParked.LastUse = Interlocked.Increment(ref _clock);

            if (ShouldPark(own, ownPrefix.Common, reuse: true)) ParkSlot(own);

            own.Sequence ??= _engine.CreateSequence();
            _engine.RestoreCheckpoint(own.Sequence, bestParked.Snapshot, parkedPrefix.Usable, parkedPrefix.State);
            own.States = Array.FindAll(bestParked.States, s => s.TokenCount <= parkedPrefix.Usable);
            ownPrefix = parkedPrefix;
        }
        else if (source != own && sourcePrefix.Usable - ownPrefix.Usable >= MinCopiedTokens)
        {
            if (ShouldPark(own, ownPrefix.Common, reuse: true)) ParkSlot(own);
            Clear(own); // The new sequence can use its memory.
            own.Sequence = sourcePrefix.State != null ? _engine.ForkSequence(source.Sequence, sourcePrefix.State) : _engine.ForkSequence(source.Sequence, sourcePrefix.Usable);
            own.States = source.States;
            ownPrefix = sourcePrefix;
        }
        else
        {
            if (ShouldPark(own, ownPrefix.Common, reuse)) ParkSlot(own);
            if (ownPrefix.State != null) _engine.RewindSequence(own.Sequence, ownPrefix.State);
            else if (own.Sequence == null) own.Sequence = _engine.CreateSequence();
            else if (own.HasUnknownState || own.Sequence.TokenCount != ownPrefix.Usable) _engine.RewindSequence(own.Sequence, ownPrefix.Usable); // To 0 after a failure.
        }

        own.HasUnknownState = false;
        own.States = Array.FindAll(own.States, s => s.TokenCount <= ownPrefix.Usable);
        own.Cached = new(prompt, ownPrefix.Usable);
        own.PromptTokens = prompt.Length;
        own.InUse = true;
        cachedTokens = ownPrefix.Usable;
        savePositions = reuse && _recurrent && !_engine.IsGpuActive ? SelectSavePositions(prompt, _turnToken, similar, cachedTokens, own.States is [.., var state] ? state.TokenCount : 0) : [];
        return own;
    }

    private static bool IsOtherConversation(int promptTokens, int cachedCount, int common)
    {
        var unmatchedPrompt = Math.Min(promptTokens, cachedCount) - common;
        if (unmatchedPrompt >= Math.Max(MinCopiedTokens, common / 8)) return true;
        return unmatchedPrompt >= 4 && cachedCount - common >= MinCopiedTokens;
    }

    private static bool ShouldPark(SequenceSlot slot, int commonWithNext, bool reuse) =>
        slot?.Sequence != null
        && slot.Cached.Count >= MinCopiedTokens
        && (!reuse || IsOtherConversation(slot.PromptTokens, slot.Cached.Count, commonWithNext));

    private static bool IsBetterParkedMatch(ParkedChat candidate, ParkedChat best, int common)
    {
        if (best == null) return true;
        var candSame = !IsOtherConversation(candidate.PromptTokens, candidate.Cached.Count, common);
        var bestSame = !IsOtherConversation(best.PromptTokens, best.Cached.Count, common);
        return candSame != bestSame ? candSame : candidate.LastUse > best.LastUse;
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

    private Prefix FindParkedPrefix(ParkedChat parked, int[] prompt)
    {
        var cached = parked.Cached;
        var common = cached.Span.CommonPrefixLength(prompt.AsSpan(0, prompt.Length - 1));
        if (!_recurrent) return new(common, common, null);
        if (common == cached.Count) return new(common, common, null);
        var state = Array.FindLast(parked.States, s => s.TokenCount <= common);
        return new(common, state?.TokenCount ?? 0, state);
    }

    private void ParkSlot(SequenceSlot slot)
    {
        if (_maxCacheBytes <= 0 || slot?.Sequence == null) return;
        int tokens;
        LlmRecurrentState[] states;
        if (!slot.HasUnknownState && (!_recurrent || slot.Cached.Count == slot.Sequence.TokenCount))
        {
            tokens = Math.Min(slot.Cached.Count, slot.Sequence.TokenCount);
            states = Array.FindAll(slot.States, s => s.TokenCount <= tokens);
        }
        else if (_recurrent && slot.States is [.., var lastValid])
        {
            tokens = Math.Min(slot.Cached.Count, lastValid.TokenCount);
            if (tokens != lastValid.TokenCount) return;
            _engine.RewindSequence(slot.Sequence, lastValid);
            slot.HasUnknownState = false;
            states = slot.States;
        }
        else
        {
            return;
        }

        if (tokens < MinCopiedTokens) return;
        var neededBytes = LlmSequenceState.GetCheckpointByteSize(_engine.Weights.Params, tokens);
        if (neededBytes > _maxCacheBytes) return;

        var content = slot.Cached.Count == tokens ? slot.Cached : new SequenceSlot.Content(slot.Cached.Tokens, tokens);
        var promptTokens = Math.Min(slot.PromptTokens, tokens);

        // Remove any older parked snapshot whose prefix and recurrent save points are strictly covered by this snapshot.
        _parked.RemoveAll(p => p.Cached.Count <= tokens
            && content.Span.StartsWith(p.Cached.Span)
            && (!_recurrent || p.Cached.Count == tokens || Array.Exists(states, s => s.TokenCount == p.Cached.Count)));

        var snapshot = _engine.SerializeCheckpoint(slot.Sequence, tokens);
        _parked.Add(new ParkedChat
        {
            Cached = content,
            PromptTokens = promptTokens,
            Snapshot = snapshot,
            States = states,
            LastUse = slot.LastUse > 0 ? slot.LastUse : Interlocked.Increment(ref _clock)
        });
        TrimParked();
    }

    private long TotalParkedBytes()
    {
        long snapshots = 0;
        for (var i = 0; i < _parked.Count; i++) snapshots += _parked[i].Snapshot.LongLength;
        if (!_recurrent || _parked.Count == 0) return snapshots;
        var states = _parked.SelectMany(p => p.States).Distinct().Sum(s => s.SizeInBytes);
        return snapshots + states;
    }

    private void TrimParked()
    {
        while (_parked.Count > 0 && TotalParkedBytes() > _maxCacheBytes)
        {
            var oldest = 0;
            for (var i = 1; i < _parked.Count; i++)
                if (_parked[i].LastUse < _parked[oldest].LastUse) oldest = i;
            _parked.RemoveAt(oldest);
        }
    }

    /// <summary>Serialize the cached tokens and KV/recurrent checkpoint of slot <paramref name="slotId"/> for persistent disk storage. The caller owns the engine.</summary>
    public (byte[] Data, int TokenCount) SaveSlot(int slotId)
    {
        var slot = GetIdleSlot(slotId);
        var tokens = 0;
        byte[] snapshot;
        if (slot.Sequence != null && slot.Cached.Count > 0)
        {
            if (!slot.HasUnknownState && (!_recurrent || slot.Cached.Count == slot.Sequence.TokenCount))
            {
                tokens = Math.Min(slot.Cached.Count, slot.Sequence.TokenCount);
            }
            else if (_recurrent && slot.States is [.., var lastValid] && lastValid.TokenCount <= slot.Cached.Count)
            {
                _engine.RewindSequence(slot.Sequence, lastValid);
                slot.HasUnknownState = false;
                tokens = lastValid.TokenCount;
            }
        }

        if (tokens == 0)
        {
            slot.Sequence ??= _engine.CreateSequence();
            snapshot = _engine.SerializeCheckpoint(slot.Sequence, 0);
        }
        else
        {
            snapshot = _engine.SerializeCheckpoint(slot.Sequence, tokens);
        }

        var promptTokens = Math.Min(slot.PromptTokens, tokens);
        var headerBytes = 20 + tokens * sizeof(int);
        var data = GC.AllocateUninitializedArray<byte>(checked(headerBytes + snapshot.Length));
        var span = data.AsSpan();
        BinaryPrimitives.WriteUInt32LittleEndian(span[0..4], SlotFileMagic);
        BinaryPrimitives.WriteInt32LittleEndian(span[4..8], SlotFileVersion);
        BinaryPrimitives.WriteInt32LittleEndian(span[8..12], _engine.Weights.Params.VocabSize);
        BinaryPrimitives.WriteInt32LittleEndian(span[12..16], promptTokens);
        BinaryPrimitives.WriteInt32LittleEndian(span[16..20], tokens);
        for (var i = 0; i < tokens; i++)
            BinaryPrimitives.WriteInt32LittleEndian(span.Slice(20 + i * 4, 4), slot.Cached.Tokens[i]);
        snapshot.CopyTo(span[headerBytes..]);
        return (data, tokens);
    }

    /// <summary>Restore a persistent slot file produced by <see cref="SaveSlot"/> into slot <paramref name="slotId"/> (uploading to GPU VRAM when active). The caller owns the engine.</summary>
    public int RestoreSlot(int slotId, byte[] data)
    {
        ArgumentNullException.ThrowIfNull(data);
        var slot = GetIdleSlot(slotId);
        var span = data.AsSpan();
        if (span.Length < 20 || BinaryPrimitives.ReadUInt32LittleEndian(span[0..4]) != SlotFileMagic)
            throw new InvalidDataException("Invalid slot checkpoint file header.");
        var version = BinaryPrimitives.ReadInt32LittleEndian(span[4..8]);
        if (version != SlotFileVersion)
            throw new InvalidDataException($"Unsupported slot checkpoint version {version}.");
        var vocabSize = BinaryPrimitives.ReadInt32LittleEndian(span[8..12]);
        var promptTokens = BinaryPrimitives.ReadInt32LittleEndian(span[12..16]);
        var tokens = BinaryPrimitives.ReadInt32LittleEndian(span[16..20]);
        if (vocabSize != _engine.Weights.Params.VocabSize)
            throw new InvalidDataException("Slot checkpoint vocabulary size does not match the loaded model.");
        if (tokens < 0 || tokens > _engine.MaxContextTokens)
            throw new InvalidDataException($"Slot checkpoint length ({tokens} tokens) exceeds context limit ({_engine.MaxContextTokens} tokens).");

        var headerBytes = 20L + (long)tokens * sizeof(int);
        if (span.Length < headerBytes + 12)
            throw new InvalidDataException("Slot checkpoint file is incomplete.");

        var tokenIds = tokens > 0 ? new int[tokens] : [];
        for (var i = 0; i < tokens; i++)
        {
            var id = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(20 + i * 4, 4));
            if ((uint)id >= (uint)vocabSize)
                throw new InvalidDataException($"Slot checkpoint contains invalid token id {id}.");
            tokenIds[i] = id;
        }

        var snapshot = span[(int)headerBytes..].ToArray();
        if (LlmSequenceState.GetCheckpointTokenCount(snapshot) != tokens)
            throw new InvalidDataException("Slot checkpoint token count does not match KV snapshot header.");

        if (slot.Cached.Count >= MinCopiedTokens)
            ParkSlot(slot);

        slot.Sequence ??= _engine.CreateSequence();
        _engine.RestoreCheckpoint(slot.Sequence, snapshot, tokens, null);
        slot.Cached = tokens > 0 ? new SequenceSlot.Content(tokenIds, tokens) : SequenceSlot.Content.Empty;
        slot.PromptTokens = Math.Clamp(promptTokens, 0, tokens);
        slot.States = [];
        slot.HasUnknownState = false;
        slot.LastUse = Interlocked.Increment(ref _clock);
        return tokens;
    }

    /// <summary>Erase the KV cache of slot <paramref name="slotId"/> without parking it in RAM. The caller owns the engine.</summary>
    public int EraseSlot(int slotId)
    {
        var slot = GetIdleSlot(slotId);
        var erased = slot.Cached.Count;
        Clear(slot);
        return erased;
    }

    private SequenceSlot GetIdleSlot(int slotId)
    {
        if ((uint)slotId >= (uint)_slots.Length)
            throw new ArgumentOutOfRangeException(nameof(slotId), $"Invalid slot id {slotId}; server has {_slots.Length} slot(s).");
        var slot = _slots[slotId];
        if (slot.InUse)
            throw new InvalidOperationException($"Slot {slotId} is currently processing a request.");
        return slot;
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
    /// Reduce the memory of the idle caches: first remove those that cannot be reused, then copy a short content out of a cache that is too large for it, then park and remove the oldest ones. Without
    /// the copies, nearly empty caches would displace a long conversation. The caller owns the engine.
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
            else
            {
                ParkSlot(victim);
                Clear(victim);
            }
        }
    }

    private static void Clear(SequenceSlot slot)
    {
        slot.Cached = SequenceSlot.Content.Empty;
        slot.States = [];
        slot.HasUnknownState = false;
        slot.Sequence?.Dispose();
        slot.Sequence = null;
    }

    public void Dispose()
    {
        _parked.Clear();
        foreach (var slot in _slots) Clear(slot);
        _free.Dispose();
    }
}
