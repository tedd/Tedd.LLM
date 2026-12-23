// Purpose: define where a K or V row of one head is stored in the KV cache.
// Responsibilities: element offsets, runs of evenly spaced rows, and the allocation size.
// Design intent: decode reads all positions of one KV head. With plain rows [position][KV head][HeadDim], these rows are up to 4 KB apart, which defeats the hardware prefetcher
// and uses one TLB entry per row. Chunks make them contiguous, and a sequence can still grow, rewind and fork by its first positions.
namespace Tedd.LLM.Model;

/// <summary>Row order of a KV cache: [chunk of 2^ChunkShift positions][KV head][position in the chunk][HeadDim]. ChunkShift 0 gives plain rows.</summary>
internal readonly struct KvLayout(int kvHeads, int headDim, int chunkShift)
{
    /// <summary>64 positions: 16 to 64 KB of one FP32 head. Smaller chunks read slower, larger ones are not faster.</summary>
    public const int EngineChunkShift = 6;

    public readonly int KvHeads = kvHeads, HeadDim = headDim, ChunkShift = chunkShift;

    public int ChunkTokens => 1 << ChunkShift;

    /// <summary>Elements between two successive positions of one KV head in a run.</summary>
    public int RowStep => ChunkShift == 0 ? KvHeads * HeadDim : HeadDim;

    /// <summary>First element of the row of <paramref name="kvHead"/> at <paramref name="position"/>.</summary>
    public long Offset(int position, int kvHead) =>
        ((((long)(position >> ChunkShift) * KvHeads + kvHead) << ChunkShift) + (position & (ChunkTokens - 1))) * HeadDim;

    /// <summary>End of the run that starts at <paramref name="position"/>: all its rows are <see cref="RowStep"/> apart.</summary>
    public int RunEnd(int position, int end) => ChunkShift == 0 ? end : Math.Min(end, (position | (ChunkTokens - 1)) + 1);

    /// <summary>Elements that hold the first <paramref name="tokens"/> positions of all KV heads.</summary>
    public int Elements(int tokens) => checked(((tokens + ChunkTokens - 1) & -ChunkTokens) * KvHeads * HeadDim);

    /// <summary>This layout, or plain rows for a default value.</summary>
    public KvLayout OrPlainRows(int kvHeads, int headDim) => KvHeads == 0 ? new KvLayout(kvHeads, headDim, 0) : this;
}
