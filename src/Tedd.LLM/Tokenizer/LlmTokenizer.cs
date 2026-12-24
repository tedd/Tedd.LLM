// Purpose: pure-C# BPE and Gemma 4 SPM-BPE tokenizer loading vocabularies directly from GGUF metadata.
// Responsibilities: tokenize UTF-8 text with architecture-exact pre-tokenization and special-token handling, decode tokens to UTF-8 spans without allocations, and identify EOG/BOS/EOS tokens.
// Design intent: matches llama.cpp tokenization across SmolLM2, Qwen2.5, Qwen3, Qwen3.5, LFM2, and Gemma 4 without any native library dependency.
using System.Buffers;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using Tedd.LLM.Gguf;
using Tedd.LLM.Grammar;

namespace Tedd.LLM.Tokenizer;

/// <summary>GGUF token type classification matching llama_token_type.</summary>
public enum LlmTokenType
{
    Undefined = 0,
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

/// <summary>Pure-C# GGUF tokenizer supporting GPT-2 byte-level BPE and Gemma 4 SPM-BPE vocabularies.</summary>
public sealed partial class LlmTokenizer
{
    private enum PreTokenizerKind
    {
        DefaultGpt2,
        Qwen2,
        Qwen35,
        SmolLm,
        Llama3,
        Gemma4,
    }

    // Standard GPT-2 byte <-> unicode char bijection table (flat LUT avoids Dictionary hash lookups per char).
    private static readonly char[] ByteToUnicode = BuildByteToUnicode();
    private static readonly short[] UnicodeToByteLut = BuildUnicodeToByteLut(ByteToUnicode);

    // Pre-tokenizer regexes matching llama-vocab.cpp (used for non-ASCII fragments). Their code is generated at compile time, because its generation at run time delays each start.
    [GeneratedRegex(@"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+", RegexOptions.CultureInvariant)]
    private static partial Regex RegexGpt2();

    [GeneratedRegex(@"\p{N}", RegexOptions.CultureInvariant)]
    private static partial Regex RegexNum1();

    [GeneratedRegex(@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", RegexOptions.CultureInvariant)]
    private static partial Regex RegexQwen2();

    [GeneratedRegex(@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", RegexOptions.CultureInvariant)]
    private static partial Regex RegexQwen35();

    [GeneratedRegex(@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", RegexOptions.CultureInvariant)]
    private static partial Regex RegexLlama3();

    // Compact open-addressed hash table mapping (leftId, rightId) -> (rank, mergedId) with zero string allocation.
    private readonly ulong[] _mergeKeys;
    private readonly ulong[] _mergeVals;
    private readonly int _mergeMask;
    private readonly string[] _extraSymTexts; // synthetic intermediate merge strings (empty for standard GGUFs)

    private readonly Utf8Strings _texts;
    private readonly TokenTable _table;
    private readonly LlmTokenType[] _types;
    private readonly TokenPieces _normalPieces; // Empty for control tokens
    private readonly TokenPieces _allPieces;
    internal readonly byte[] SamplerFirstByte; // 0..127=ASCII first byte, 128=non-ASCII, 254=EOG, 255=disallowed/empty
    internal readonly byte[] SamplerPieceLen;  // 0=empty/disallowed, 1=single-byte, 2=multi-byte
    internal readonly int[] SamplerBucketOffsets; // CSR offsets [0..127]=ASCII, [128]=non-ASCII, [129]=EOG, [130]=total
    internal readonly int[] SamplerBucketTokens;  // token IDs grouped by first byte for O(candidates) constrained sampling
    private GrammarTokenIndex _grammarIndex;

    /// <summary>The tokens in byte order. The first use with a grammar builds it.</summary>
    internal GrammarTokenIndex GrammarIndex => _grammarIndex ??= new GrammarTokenIndex(_normalPieces, SamplerBucketOffsets, SamplerBucketTokens);

    private readonly bool[] _isEog;
    private readonly int[] _byteTokenIds;
    private readonly int[] _gpt2ByteToTokenId; // direct UTF-8 byte -> GPT-2 single-byte token ID
    private readonly int[] _asciiCharToTokenId; // direct ASCII char -> token ID (for Gemma4)
    private readonly int _gemmaSpaceTokenId;
    private readonly PreTokenizerKind _preKind;
    private readonly bool _isGemma4;
    private readonly bool _byteEncode;
    private readonly bool _ignoreMerges;
    private readonly bool _normalizeNfc;
    private readonly bool _addSpacePrefix;
    private readonly SpecialTokenTrie _specialTrie;

    public int VocabSize => _types.Length;
    public int BosTokenId { get; }
    public int EosTokenId { get; }
    public int UnknownTokenId { get; }
    public int PaddingTokenId { get; }
    public bool AddBosDefault { get; }
    public string ModelType { get; }
    public string PreType { get; }

    private LlmTokenizer(
        string modelType,
        string preType,
        PreTokenizerKind preKind,
        bool isGemma4,
        bool byteEncode,
        bool ignoreMerges,
        bool normalizeNfc,
        bool addSpacePrefix,
        bool addBosDefault,
        int bosId,
        int eosId,
        int unkId,
        int padId,
        Utf8Strings texts,
        TokenTable table,
        LlmTokenType[] types,
        TokenPieces normalPieces,
        TokenPieces allPieces,
        byte[] samplerFirstByte,
        byte[] samplerPieceLen,
        int[] samplerBucketOffsets,
        int[] samplerBucketTokens,
        ulong[] mergeKeys,
        ulong[] mergeVals,
        int mergeMask,
        string[] extraSymTexts,
        bool[] isEog,
        int[] byteTokenIds,
        int[] gpt2ByteToTokenId,
        int[] asciiCharToTokenId,
        int gemmaSpaceTokenId,
        SpecialTokenTrie specialTrie)
    {
        ModelType = modelType;
        PreType = preType;
        _preKind = preKind;
        _isGemma4 = isGemma4;
        _byteEncode = byteEncode;
        _ignoreMerges = ignoreMerges;
        _normalizeNfc = normalizeNfc;
        _addSpacePrefix = addSpacePrefix;
        AddBosDefault = addBosDefault;
        BosTokenId = bosId;
        EosTokenId = eosId;
        UnknownTokenId = unkId;
        PaddingTokenId = padId;
        _texts = texts;
        _table = table;
        _types = types;
        _normalPieces = normalPieces;
        _allPieces = allPieces;
        SamplerFirstByte = samplerFirstByte;
        SamplerPieceLen = samplerPieceLen;
        SamplerBucketOffsets = samplerBucketOffsets;
        SamplerBucketTokens = samplerBucketTokens;
        _mergeKeys = mergeKeys;
        _mergeVals = mergeVals;
        _mergeMask = mergeMask;
        _extraSymTexts = extraSymTexts;
        _isEog = isEog;
        _byteTokenIds = byteTokenIds;
        _gpt2ByteToTokenId = gpt2ByteToTokenId;
        _asciiCharToTokenId = asciiCharToTokenId;
        _gemmaSpaceTokenId = gemmaSpaceTokenId;
        _specialTrie = specialTrie;
    }

    /// <summary>Load and initialize a tokenizer from parsed <see cref="GgufFile"/> metadata.</summary>
    public static LlmTokenizer FromGguf(GgufFile gguf)
    {
        var modelType = (gguf.GetString("tokenizer.ggml.model") ?? "gpt2").Trim().ToLowerInvariant();
        var preType = (gguf.GetString("tokenizer.ggml.pre") ?? "").Trim().ToLowerInvariant();
        var arch = (gguf.GetString("general.architecture") ?? "").Trim().ToLowerInvariant();

        var texts = gguf.GetUtf8Strings("tokenizer.ggml.tokens")
            ?? throw new InvalidDataException("GGUF file is missing tokenizer.ggml.tokens.");
        var vocabSize = texts.Count;

        var rawTypes = gguf.GetIntArray("tokenizer.ggml.token_type");
        var types = new LlmTokenType[vocabSize];
        Array.Fill(types, LlmTokenType.Normal);
        MemoryMarshal.Cast<int, LlmTokenType>(rawTypes.AsSpan(0, Math.Min(vocabSize, rawTypes?.Length ?? 0))).CopyTo(types);

        var isGemma4 = modelType == "gemma4" || arch == "gemma4";
        // Some Llama 3 files do not name their pre-tokenizer. Ollama corrects them in the same way.
        if (arch == "llama" && preType is (null or "" or "default") && vocabSize > 128009 && texts[128009].SequenceEqual("<|eot_id|>"u8)) preType = "llama-bpe";
        var preKind = ResolvePreKind(modelType, preType, isGemma4);
        var byteEncode = !isGemma4 && modelType == "gpt2";
        // llama.cpp uses a word of the vocabulary directly for these types, and starts each text with BOS if the file does not say otherwise.
        var ignoreMerges = preKind == PreTokenizerKind.Llama3;
        var normalizeNfc = gguf.GetBool("tokenizer.ggml.normalizer.nfc", false);
        var addSpacePrefix = gguf.GetBool("tokenizer.ggml.add_space_prefix", false);
        var addBosDefault = gguf.GetBool("tokenizer.ggml.add_bos_token", isGemma4 || preKind == PreTokenizerKind.Llama3);

        var bosId = gguf.GetInt("tokenizer.ggml.bos_token_id", -1);
        if (bosId < 0 && addBosDefault && byteEncode && vocabSize > 11) bosId = 11; // The default of llama.cpp. The files of Falcon 3 need it.
        var eosId = gguf.GetInt("tokenizer.ggml.eos_token_id", -1);
        var unkId = gguf.GetInt("tokenizer.ggml.unknown_token_id", -1);
        var padId = gguf.GetInt("tokenizer.ggml.padding_token_id", -1);
        var eotId = gguf.GetInt("tokenizer.ggml.eot_token_id", -1);
        var eomId = gguf.GetInt("tokenizer.ggml.eom_token_id", -1);

        var table = new TokenTable(texts);
        var vocabulary = new Vocabulary(texts, types, isGemma4, byteEncode);

        // Build EOG mask matching llama-vocab.cpp conventions.
        var isEog = new bool[vocabSize];
        MarkEog(isEog, eosId);
        MarkEog(isEog, eotId);
        MarkEog(isEog, eomId);
        string[] knownEog = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "<turn|>", "<end_of_turn>", "<|end|>", "<eos>"];
        for (var k = 0; k < knownEog.Length; k++)
        {
            var tid = table.Find(knownEog[k]);
            if (tid >= 0 && types[tid] is LlmTokenType.Control or LlmTokenType.UserDefined)
                isEog[tid] = true;
        }
        if (isGemma4)
        {
            MarkEog(isEog, table.Find("<eos>"));
            MarkEog(isEog, table.Find("<turn|>"));
        }

        BuildSamplerTables(isEog, types, vocabulary.NormalPieces, out var samplerFirstByte, out var samplerPieceLen, out var samplerBucketOffsets, out var samplerBucketTokens);

        // Build flat open-addressed ID-keyed BPE merge table (zero string allocs at tokenization time!).
        BuildMergeTable(
            gguf.GetUtf8Strings("tokenizer.ggml.merges") ?? Utf8Strings.Empty, table, vocabSize,
            out var mergeKeys, out var mergeVals, out var mergeMask, out var extraSymTexts);

        return new LlmTokenizer(
            modelType, preType, preKind, isGemma4, byteEncode, ignoreMerges, normalizeNfc, addSpacePrefix, addBosDefault,
            bosId, eosId, unkId, padId, texts, table, types, vocabulary.NormalPieces, vocabulary.AllPieces, samplerFirstByte, samplerPieceLen,
            samplerBucketOffsets, samplerBucketTokens,
            mergeKeys, mergeVals, mergeMask, extraSymTexts,
            isEog, vocabulary.ByteTokenIds, vocabulary.Gpt2ByteToTokenId, vocabulary.AsciiCharToTokenId, vocabulary.GemmaSpaceTokenId, vocabulary.SpecialTrie);
    }

    // The loops over the vocabulary run once at the start of a program. With AggressiveOptimization, the compiler makes their final code at once
    // instead of slow code first, and the methods are small, because the time to compile a method grows faster than its size.

    /// <summary>The bytes of all tokens, and the tokens for single bytes, single characters and special texts.</summary>
    private sealed class Vocabulary
    {
        public readonly TokenPieces NormalPieces, AllPieces;
        public readonly int[] ByteTokenIds = new int[256], Gpt2ByteToTokenId = new int[256], AsciiCharToTokenId = new int[128];
        public readonly int GemmaSpaceTokenId = -1;
        public readonly SpecialTokenTrie SpecialTrie = new();

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public Vocabulary(Utf8Strings texts, LlmTokenType[] types, bool isGemma4, bool byteEncode)
        {
            Array.Fill(ByteTokenIds, -1);
            Array.Fill(Gpt2ByteToTokenId, -1);
            Array.Fill(AsciiCharToTokenId, -1);
            // The bytes of a token are never more than those of its text, thus they have the same start.
            var pieces = GC.AllocateUninitializedArray<byte>(texts.Bytes.Length);
            var normalLengths = new int[types.Length];
            var allLengths = new int[types.Length];
            for (var i = 0; i < types.Length; i++)
            {
                var text = texts[i];
                var piece = pieces.AsSpan(texts.Starts[i], text.Length);
                if (text.Length is > 0 and <= 3 && Rune.DecodeFromUtf8(text, out var rune, out var used) == OperationStatus.Done && used == text.Length)
                {
                    var c = rune.Value;
                    if (c < 128 && AsciiCharToTokenId[c] < 0) AsciiCharToTokenId[c] = i;
                    if (c == '\u2581' && GemmaSpaceTokenId < 0) GemmaSpaceTokenId = i;
                    if (byteEncode && c < UnicodeToByteLut.Length && UnicodeToByteLut[c] is >= 0 and var mapped)
                    {
                        if (Gpt2ByteToTokenId[mapped] < 0) Gpt2ByteToTokenId[mapped] = i;
                        if (ByteTokenIds[mapped] < 0) ByteTokenIds[mapped] = i;
                    }
                }

                var type = types[i];
                if (type == LlmTokenType.Byte && text.Length == 6 && text.StartsWith("<0x"u8) && text[5] == '>'
                    && TryParseHexByte((char)text[3], (char)text[4], out var rawByte))
                {
                    ByteTokenIds[rawByte] = i;
                    piece[0] = rawByte;
                    normalLengths[i] = allLengths[i] = 1;
                    continue;
                }

                if (type is LlmTokenType.Control or LlmTokenType.UserDefined) SpecialTrie.Insert(texts.GetText(i), i);
                if (type is LlmTokenType.Control or LlmTokenType.Unused or LlmTokenType.Unknown) allLengths[i] = CopyPiece(text, piece);
                else normalLengths[i] = allLengths[i] = isGemma4 ? DecodeGemma4Piece(text, piece) : byteEncode ? DecodeGpt2Piece(text, piece) : CopyPiece(text, piece);
            }
            NormalPieces = new(pieces, texts.Starts, normalLengths);
            AllPieces = new(pieces, texts.Starts, allLengths);
            SpecialTrie.FinalizeSearchValues();
        }
    }

    /// <summary>Precompute compact 2-byte/token metadata + CSR first-byte buckets for O(candidates) GreedyGrammarSampler.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BuildSamplerTables(
        bool[] isEog, LlmTokenType[] types, TokenPieces normalPieces,
        out byte[] firstByte, out byte[] pieceLen, out int[] bucketOffsets, out int[] bucketTokens)
    {
        firstByte = new byte[types.Length];
        pieceLen = new byte[types.Length];
        var counts = new int[131];
        for (var i = 0; i < types.Length; i++)
        {
            var piece = normalPieces[i];
            var hasBytes = !isEog[i] && piece.Length != 0 && types[i] is not (LlmTokenType.Control or LlmTokenType.Unused or LlmTokenType.Unknown);
            firstByte[i] = isEog[i] ? (byte)254 : !hasBytes ? (byte)255 : Math.Min(piece[0], (byte)128);
            pieceLen[i] = (byte)(!hasBytes ? 0 : piece.Length == 1 ? 1 : 2);
            counts[GetBucket(firstByte[i])]++;
        }

        bucketOffsets = new int[131];
        for (var b = 0; b < 130; b++) bucketOffsets[b + 1] = bucketOffsets[b] + counts[b];
        bucketTokens = new int[bucketOffsets[130]];
        var next = (int[])bucketOffsets.Clone();
        for (var i = 0; i < types.Length; i++)
        {
            var bucket = GetBucket(firstByte[i]);
            if (bucket < 130) bucketTokens[next[bucket]++] = i;
        }

        static int GetBucket(byte first) => first <= 128 ? first : first == 254 ? 129 : 130;
    }

    private static void BuildMergeTable(
        Utf8Strings merges,
        TokenTable table,
        int vocabSize,
        out ulong[] mergeKeys,
        out ulong[] mergeVals,
        out int mergeMask,
        out string[] extraSymTexts)
    {
        var count = merges.Count;
        if (count == 0)
        {
            mergeKeys = [];
            mergeVals = [];
            mergeMask = 0;
            extraSymTexts = [];
            return;
        }

        // The search of the ids needs most of the time, and its parts are independent.
        const int blockSize = 8192;
        var ids = GC.AllocateUninitializedArray<(int Left, int Right, int Merged)>(count);
        Parallel.For(0, (count + blockSize - 1) / blockSize, block => FindMerges(merges, table, ids, block * blockSize, Math.Min(count, (block + 1) * blockSize)));

        var cap = (int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(16, count * 2));
        mergeKeys = new ulong[cap];
        mergeVals = new ulong[cap];
        mergeMask = cap - 1;
        extraSymTexts = InsertMerges(merges, ids, vocabSize, mergeKeys, mergeVals);
    }

    private const int NoMerge = int.MinValue;

    /// <summary>Find the ids of the two parts and of the result for the merges from start to end.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FindMerges(Utf8Strings merges, TokenTable table, (int Left, int Right, int Merged)[] ids, int start, int end)
    {
        for (var i = start; i < end; i++)
        {
            // No symbol of a text contains a space, thus a merge with more than one of them has no effect.
            var merge = merges[i];
            var space = merge.LastIndexOf((byte)' ');
            ids[i] = space > 0 ? table.FindMerge(merge[..space], merge[(space + 1)..]) : (0, 0, NoMerge);
        }
    }

    /// <summary>Fill the merge table, and return the texts that are not in the vocabulary. They get the ids behind it.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static string[] InsertMerges(Utf8Strings merges, (int Left, int Right, int Merged)[] ids, int vocabSize, ulong[] keys, ulong[] vals)
    {
        List<string> extraTexts = [];
        Dictionary<string, int> extraIds = null;
        var mask = keys.Length - 1;
        for (var i = 0; i < ids.Length; i++)
        {
            if (ids[i].Merged == NoMerge) continue;
            if ((ids[i].Left | ids[i].Right | ids[i].Merged) < 0) AddExtraTexts(ref ids[i], merges.GetText(i));
            var key = MakeMergeKey(ids[i].Left, ids[i].Right);
            var slot = HashMergeKey(key, mask);
            while (keys[slot] != 0 && keys[slot] != key) slot = (slot + 1) & mask;
            if (keys[slot] == key) continue; // keep lowest rank (first occurrence)
            keys[slot] = key;
            vals[slot] = ((ulong)(uint)i << 32) | (uint)ids[i].Merged;
        }
        return [.. extraTexts];

        void AddExtraTexts(ref (int Left, int Right, int Merged) merge, string text)
        {
            var space = text.LastIndexOf(' ');
            if (merge.Left < 0) merge.Left = GetExtraId(text[..space]);
            if (merge.Right < 0) merge.Right = GetExtraId(text[(space + 1)..]);
            if (merge.Merged < 0) merge.Merged = GetExtraId(text.Remove(space, 1));
        }

        int GetExtraId(string text)
        {
            extraIds ??= new(StringComparer.Ordinal);
            if (extraIds.TryGetValue(text, out var id)) return id;
            extraIds.Add(text, id = vocabSize + extraTexts.Count);
            extraTexts.Add(text);
            return id;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ulong MakeMergeKey(int leftId, int rightId)
        => (((ulong)(uint)leftId << 32) | (uint)rightId) + 1UL;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int HashMergeKey(ulong key, int mask)
    {
        var h = key ^ (key >> 33);
        h *= 0xff51afd7ed558ccdUL;
        h ^= h >> 33;
        return (int)h & mask;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool TryGetMerge(int leftId, int rightId, out int rank, out int mergedId)
    {
        var keys = _mergeKeys;
        if (keys.Length == 0 || leftId < 0 || rightId < 0)
        {
            rank = int.MaxValue;
            mergedId = -1;
            return false;
        }

        var key = MakeMergeKey(leftId, rightId);
        var mask = _mergeMask;
        var slot = HashMergeKey(key, mask);
        ref ulong keysRef = ref MemoryMarshal.GetArrayDataReference(keys);
        while (true)
        {
            var cur = Unsafe.Add(ref keysRef, (nuint)slot);
            if (cur == key)
            {
                var val = Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(_mergeVals), (nuint)slot);
                rank = (int)(val >> 32);
                mergedId = (int)(uint)val;
                return true;
            }
            if (cur == 0UL)
            {
                rank = int.MaxValue;
                mergedId = -1;
                return false;
            }
            slot = (slot + 1) & mask;
        }
    }

    public bool IsEndOfGeneration(int tokenId) => (uint)tokenId < (uint)_isEog.Length && _isEog[tokenId];

    public LlmTokenType GetTokenType(int tokenId) => (uint)tokenId < (uint)_types.Length ? _types[tokenId] : LlmTokenType.Undefined;

    public string GetTokenText(int tokenId) => (uint)tokenId < (uint)VocabSize ? _texts.GetText(tokenId) : string.Empty;

    /// <summary>
    /// The first normal token that has another text in <paramref name="other"/>, or -1. Models of one family can have a different number of tokens, and other special tokens.
    /// </summary>
    internal int FindDifferentToken(LlmTokenizer other)
    {
        for (var i = 0; i < Math.Min(VocabSize, other.VocabSize); i++)
            if ((_types[i] == LlmTokenType.Normal || other._types[i] == LlmTokenType.Normal) && !_texts[i].SequenceEqual(other._texts[i])) return i;
        return -1;
    }

    /// <summary>Return the pre-decoded UTF-8 byte sequence for <paramref name="tokenId"/> (zero allocations).</summary>
    public ReadOnlySpan<byte> GetTokenBytes(int tokenId, bool includeSpecial = false)
    {
        if ((uint)tokenId >= (uint)VocabSize) return ReadOnlySpan<byte>.Empty;
        return includeSpecial ? _allPieces[tokenId] : _normalPieces[tokenId];
    }

    internal ReadOnlySpan<byte> GetNormalTokenBytes(int tokenId) => _normalPieces[tokenId];

    /// <summary>Copy the decoded UTF-8 piece for <paramref name="tokenId"/> into <paramref name="destination"/>.</summary>
    public int TokenToSpan(int tokenId, Span<byte> destination, bool includeSpecial = false)
    {
        var piece = GetTokenBytes(tokenId, includeSpecial);
        if (piece.IsEmpty) return 0;
        if (piece.Length > destination.Length) return -piece.Length;
        piece.CopyTo(destination);
        return piece.Length;
    }

    /// <summary>Tokenize <paramref name="text"/> into token IDs, matching llama.cpp BPE/Gemma4 behavior.</summary>
    public int[] Tokenize(string text, bool addBos, bool parseSpecial = true)
    {
        if (string.IsNullOrEmpty(text))
            return (addBos && BosTokenId >= 0) ? [BosTokenId] : [];

        var output = new List<int>(Math.Max(16, text.Length / 3 + 4));
        if (addBos && BosTokenId >= 0)
            output.Add(BosTokenId);

        if (!parseSpecial || _specialTrie.IsEmpty)
        {
            EncodeFragment(text.AsSpan(), output);
            return output.ToArray();
        }

        // SIMD-accelerated special-token scan: skips entire non-special spans via SearchValues<char>.
        var span = text.AsSpan();
        var pos = 0;
        var textStart = 0;
        var len = span.Length;
        while (pos < len)
        {
            var nextHit = _specialTrie.IndexOfNextCandidate(span.Slice(pos));
            if (nextHit < 0) break;
            pos += nextHit;

            if (_specialTrie.TryMatchLongest(span, pos, out var matchLen, out var matchId))
            {
                if (pos > textStart)
                    EncodeFragment(span.Slice(textStart, pos - textStart), output);
                output.Add(matchId);
                pos += matchLen;
                textStart = pos;
            }
            else
            {
                pos++;
            }
        }
        if (textStart < len)
            EncodeFragment(span.Slice(textStart), output);

        return output.ToArray();
    }

    private void EncodeFragment(ReadOnlySpan<char> fragment, List<int> output)
    {
        if (fragment.IsEmpty) return;

        // Fast SIMD ASCII check: ASCII is always NFC-normalized and uses the exact zero-alloc ASCII scanner.
        var isAscii = Ascii.IsValid(fragment);
        if (!isAscii && _normalizeNfc)
        {
            var s = fragment.ToString();
            if (!s.IsNormalized(NormalizationForm.FormC))
                fragment = s.Normalize(NormalizationForm.FormC).AsSpan();
        }

        if (_isGemma4)
        {
            EncodeGemma4Fragment(fragment, output);
            return;
        }

        if (isAscii)
        {
            switch (_preKind)
            {
                case PreTokenizerKind.Qwen2:
                case PreTokenizerKind.Qwen35:
                    EncodeAsciiQwen2(fragment, maxDigits: 1, output);
                    return;
                case PreTokenizerKind.Llama3:
                    EncodeAsciiQwen2(fragment, maxDigits: 3, output);
                    return;
                case PreTokenizerKind.DefaultGpt2:
                    EncodeAsciiGpt2(fragment, splitDigits: false, output);
                    return;
                case PreTokenizerKind.SmolLm:
                    EncodeAsciiGpt2(fragment, splitDigits: true, output);
                    return;
            }
        }

        // Unicode fallback using zero-alloc Regex.EnumerateMatches(ReadOnlySpan<char>).
        switch (_preKind)
        {
            case PreTokenizerKind.SmolLm:
            {
                var last = 0;
                foreach (var dm in RegexNum1().EnumerateMatches(fragment))
                {
                    if (dm.Index > last)
                        EncodeRegexMatches(RegexGpt2(), fragment.Slice(last, dm.Index - last), output);
                    EncodeBpeWord(fragment.Slice(dm.Index, dm.Length), output);
                    last = dm.Index + dm.Length;
                }
                if (last < fragment.Length)
                    EncodeRegexMatches(RegexGpt2(), fragment.Slice(last), output);
                break;
            }
            case PreTokenizerKind.Qwen2:
                EncodeRegexMatches(RegexQwen2(), fragment, output);
                break;
            case PreTokenizerKind.Qwen35:
                EncodeRegexMatches(RegexQwen35(), fragment, output);
                break;
            case PreTokenizerKind.Llama3:
                EncodeRegexMatches(RegexLlama3(), fragment, output);
                break;
            default:
                EncodeRegexMatches(RegexGpt2(), fragment, output);
                break;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsAsciiLetter(char c) => (uint)((c | 0x20) - 'a') <= ('z' - 'a');

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsAsciiDigit(char c) => (uint)(c - '0') <= 9u;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsAsciiWs(char c) => c == ' ' || (uint)(c - '\t') <= ('\r' - '\t');

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsAsciiCrLf(char c) => c == '\r' || c == '\n';

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsAsciiPunct(char c) => !IsAsciiWs(c) && !IsAsciiLetter(c) && !IsAsciiDigit(c);

    // Exact ASCII specialization of RegexQwen2 / RegexQwen35 (maxDigits=1) and RegexLlama3 (maxDigits=3).
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void EncodeAsciiQwen2(ReadOnlySpan<char> s, int maxDigits, List<int> output)
    {
        ref char p = ref MemoryMarshal.GetReference(s);
        var len = s.Length;
        var i = 0;

        while (i < len)
        {
            var c = Unsafe.Add(ref p, (nuint)i);

            // Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (c == '\'' && i + 1 < len)
            {
                var c1 = (char)(Unsafe.Add(ref p, (nuint)(i + 1)) | 0x20);
                if (c1 is 's' or 't' or 'm' or 'd')
                {
                    EncodeAsciiBpeWord(s.Slice(i, 2), output);
                    i += 2;
                    continue;
                }
                if (i + 2 < len)
                {
                    var c2 = (char)(Unsafe.Add(ref p, (nuint)(i + 2)) | 0x20);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))
                    {
                        EncodeAsciiBpeWord(s.Slice(i, 3), output);
                        i += 3;
                        continue;
                    }
                }
            }

            // Alt 2a: \p{L}+
            if (IsAsciiLetter(c))
            {
                var j = i + 1;
                while (j < len && IsAsciiLetter(Unsafe.Add(ref p, (nuint)j))) j++;
                EncodeAsciiBpeWord(s.Slice(i, j - i), output);
                i = j;
                continue;
            }

            // Alt 2b: [^\r\n\p{L}\p{N}]\p{L}+
            if (!IsAsciiCrLf(c) && !IsAsciiDigit(c) && i + 1 < len && IsAsciiLetter(Unsafe.Add(ref p, (nuint)(i + 1))))
            {
                var j = i + 2;
                while (j < len && IsAsciiLetter(Unsafe.Add(ref p, (nuint)j))) j++;
                EncodeAsciiBpeWord(s.Slice(i, j - i), output);
                i = j;
                continue;
            }

            // Alt 3: \p{N} (or \p{N}{1,3} for Llama3)
            if (IsAsciiDigit(c))
            {
                var j = i + 1;
                var limit = Math.Min(len, i + maxDigits);
                while (j < limit && IsAsciiDigit(Unsafe.Add(ref p, (nuint)j))) j++;
                EncodeAsciiBpeWord(s.Slice(i, j - i), output);
                i = j;
                continue;
            }

            // Alt 4a: [^\s\p{L}\p{N}]+[\r\n]*
            if (IsAsciiPunct(c))
            {
                var j = i + 1;
                while (j < len && IsAsciiPunct(Unsafe.Add(ref p, (nuint)j))) j++;
                while (j < len && IsAsciiCrLf(Unsafe.Add(ref p, (nuint)j))) j++;
                EncodeAsciiBpeWord(s.Slice(i, j - i), output);
                i = j;
                continue;
            }

            // Alt 4b: ' '[^\s\p{L}\p{N}]+[\r\n]*
            if (c == ' ' && i + 1 < len && IsAsciiPunct(Unsafe.Add(ref p, (nuint)(i + 1))))
            {
                var j = i + 2;
                while (j < len && IsAsciiPunct(Unsafe.Add(ref p, (nuint)j))) j++;
                while (j < len && IsAsciiCrLf(Unsafe.Add(ref p, (nuint)j))) j++;
                EncodeAsciiBpeWord(s.Slice(i, j - i), output);
                i = j;
                continue;
            }

            // Remaining char is guaranteed ASCII whitespace.
            var wsEnd = i + 1;
            while (wsEnd < len && IsAsciiWs(Unsafe.Add(ref p, (nuint)wsEnd))) wsEnd++;

            // Alt 5: \s*[\r\n]+
            var lastNl = -1;
            for (var k = wsEnd - 1; k >= i; k--)
            {
                if (IsAsciiCrLf(Unsafe.Add(ref p, (nuint)k))) { lastNl = k; break; }
            }
            if (lastNl >= 0)
            {
                EncodeAsciiBpeWord(s.Slice(i, lastNl + 1 - i), output);
                i = lastNl + 1;
                continue;
            }

            // Alt 6: \s+(?!\S)
            if (wsEnd == len)
            {
                EncodeAsciiBpeWord(s.Slice(i, wsEnd - i), output);
                i = wsEnd;
                continue;
            }
            if (wsEnd - i > 1)
            {
                EncodeAsciiBpeWord(s.Slice(i, wsEnd - 1 - i), output);
                i = wsEnd - 1;
                continue;
            }

            // Alt 7: \s+
            EncodeAsciiBpeWord(s.Slice(i, 1), output);
            i++;
        }
    }

    // Exact ASCII specialization of RegexGpt2 (splitDigits=false) and SmolLm (RegexNum1 + RegexGpt2, splitDigits=true).
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void EncodeAsciiGpt2(ReadOnlySpan<char> s, bool splitDigits, List<int> output)
    {
        ref char p = ref MemoryMarshal.GetReference(s);
        var len = s.Length;
        var i = 0;

        while (i < len)
        {
            var c = Unsafe.Add(ref p, (nuint)i);

            if (splitDigits && IsAsciiDigit(c))
            {
                EncodeAsciiBpeWord(s.Slice(i, 1), output);
                i++;
                continue;
            }

            // Alt 1: case-sensitive 's|'t|'re|'ve|'m|'ll|'d
            if (c == '\'' && i + 1 < len)
            {
                var c1 = Unsafe.Add(ref p, (nuint)(i + 1));
                if (c1 is 's' or 't' or 'm' or 'd')
                {
                    EncodeAsciiBpeWord(s.Slice(i, 2), output);
                    i += 2;
                    continue;
                }
                if (i + 2 < len)
                {
                    var c2 = Unsafe.Add(ref p, (nuint)(i + 2));
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))
                    {
                        EncodeAsciiBpeWord(s.Slice(i, 3), output);
                        i += 3;
                        continue;
                    }
                }
            }

            // Alt 2:  ?\p{L}+
            if (IsAsciiLetter(c))
            {
                var j = i + 1;
                while (j < len && IsAsciiLetter(Unsafe.Add(ref p, (nuint)j))) j++;
                EncodeAsciiBpeWord(s.Slice(i, j - i), output);
                i = j;
                continue;
            }
            if (c == ' ' && i + 1 < len && IsAsciiLetter(Unsafe.Add(ref p, (nuint)(i + 1))))
            {
                var j = i + 2;
                while (j < len && IsAsciiLetter(Unsafe.Add(ref p, (nuint)j))) j++;
                EncodeAsciiBpeWord(s.Slice(i, j - i), output);
                i = j;
                continue;
            }

            // Alt 3:  ?\p{N}+ (only when !splitDigits)
            if (!splitDigits)
            {
                if (IsAsciiDigit(c))
                {
                    var j = i + 1;
                    while (j < len && IsAsciiDigit(Unsafe.Add(ref p, (nuint)j))) j++;
                    EncodeAsciiBpeWord(s.Slice(i, j - i), output);
                    i = j;
                    continue;
                }
                if (c == ' ' && i + 1 < len && IsAsciiDigit(Unsafe.Add(ref p, (nuint)(i + 1))))
                {
                    var j = i + 2;
                    while (j < len && IsAsciiDigit(Unsafe.Add(ref p, (nuint)j))) j++;
                    EncodeAsciiBpeWord(s.Slice(i, j - i), output);
                    i = j;
                    continue;
                }
            }

            // Alt 4:  ?[^\s\p{L}\p{N}]+
            if (IsAsciiPunct(c))
            {
                var j = i + 1;
                while (j < len && IsAsciiPunct(Unsafe.Add(ref p, (nuint)j))) j++;
                EncodeAsciiBpeWord(s.Slice(i, j - i), output);
                i = j;
                continue;
            }
            if (c == ' ' && i + 1 < len && IsAsciiPunct(Unsafe.Add(ref p, (nuint)(i + 1))))
            {
                var j = i + 2;
                while (j < len && IsAsciiPunct(Unsafe.Add(ref p, (nuint)j))) j++;
                EncodeAsciiBpeWord(s.Slice(i, j - i), output);
                i = j;
                continue;
            }

            // Remaining is ASCII whitespace: Alt 5 \s+(?!\S) | Alt 6 \s+
            // For SmolLm (splitDigits=true), digits terminate the non-digit segment so trailing whitespace before a digit acts as end-of-segment!
            var wsEnd = i + 1;
            while (wsEnd < len && IsAsciiWs(Unsafe.Add(ref p, (nuint)wsEnd))) wsEnd++;
            var atSegmentEnd = wsEnd == len || (splitDigits && IsAsciiDigit(Unsafe.Add(ref p, (nuint)wsEnd)));
            if (atSegmentEnd)
            {
                EncodeAsciiBpeWord(s.Slice(i, wsEnd - i), output);
                i = wsEnd;
                continue;
            }
            if (wsEnd - i > 1)
            {
                EncodeAsciiBpeWord(s.Slice(i, wsEnd - 1 - i), output);
                i = wsEnd - 1;
                continue;
            }
            EncodeAsciiBpeWord(s.Slice(i, 1), output);
            i++;
        }
    }

    private void EncodeRegexMatches(Regex regex, ReadOnlySpan<char> segment, List<int> output)
    {
        foreach (var m in regex.EnumerateMatches(segment))
        {
            if (m.Length > 0)
                EncodeBpeWord(segment.Slice(m.Index, m.Length), output);
        }
    }

    private void EncodeGemma4Fragment(ReadOnlySpan<char> fragment, List<int> output)
    {
        // Gemma 4 normalizes ASCII space ' ' to U+2581 ('▁'), then splits only on newline runs.
        var pos = 0;
        var len = fragment.Length;
        Span<char> stackNorm = stackalloc char[256];
        char[] rentedNorm = null;
        try
        {
            while (pos < len)
            {
                var isNl = fragment[pos] == '\n';
                var end = pos + 1;
                if (isNl)
                {
                    while (end < len && fragment[end] == '\n') end++;
                    var nlSlice = fragment.Slice(pos, end - pos);
                    if (TryLookupToken(nlSlice, out var nlId))
                    {
                        output.Add(nlId);
                        pos = end;
                        continue;
                    }
                    RunBpeMergesGemma4(nlSlice, output);
                }
                else
                {
                    while (end < len && fragment[end] != '\n') end++;
                    var slice = fragment.Slice(pos, end - pos);
                    if (slice.IndexOf(' ') >= 0)
                    {
                        if (slice.Length <= stackNorm.Length)
                        {
                            var normBuf = stackNorm.Slice(0, slice.Length);
                            for (var k = 0; k < slice.Length; k++)
                                normBuf[k] = slice[k] == ' ' ? '\u2581' : slice[k];
                            RunBpeMergesGemma4(normBuf, output);
                        }
                        else
                        {
                            if (rentedNorm == null || rentedNorm.Length < slice.Length)
                            {
                                if (rentedNorm != null) ArrayPool<char>.Shared.Return(rentedNorm);
                                rentedNorm = ArrayPool<char>.Shared.Rent(slice.Length);
                            }
                            var normBuf = rentedNorm.AsSpan(0, slice.Length);
                            for (var k = 0; k < slice.Length; k++)
                                normBuf[k] = slice[k] == ' ' ? '\u2581' : slice[k];
                            RunBpeMergesGemma4(normBuf, output);
                        }
                    }
                    else
                    {
                        RunBpeMergesGemma4(slice, output);
                    }
                }
                pos = end;
            }
        }
        finally
        {
            if (rentedNorm != null) ArrayPool<char>.Shared.Return(rentedNorm);
        }
    }

    // Ultra-fast ASCII BPE word encoder: skips Encoding.UTF8, ByteToUnicode, and string allocations completely!
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void EncodeAsciiBpeWord(ReadOnlySpan<char> rawWord, List<int> output)
    {
        var n = rawWord.Length;
        if (n == 0) return;

        if (_ignoreMerges)
        {
            EncodeBpeWord(rawWord, output);
            return;
        }

        ref int byteToId = ref MemoryMarshal.GetArrayDataReference(_gpt2ByteToTokenId);
        ref char chars = ref MemoryMarshal.GetReference(rawWord);

        if (n == 1)
        {
            var id0 = Unsafe.Add(ref byteToId, (nuint)chars);
            output.Add(id0 >= 0 ? id0 : UnknownTokenId);
            return;
        }

        if (n <= 32)
        {
            Span<int> ids = stackalloc int[n];
            for (var i = 0; i < n; i++)
            {
                var id = Unsafe.Add(ref byteToId, (nuint)Unsafe.Add(ref chars, (nuint)i));
                if (id < 0) { EncodeBpeWord(rawWord, output); return; }
                ids[i] = id;
            }
            RunBpeMergesSmall(ids, output);
            return;
        }

        var rented = ArrayPool<int>.Shared.Rent(n);
        try
        {
            var ids = rented.AsSpan(0, n);
            for (var i = 0; i < n; i++)
            {
                var id = Unsafe.Add(ref byteToId, (nuint)Unsafe.Add(ref chars, (nuint)i));
                if (id < 0) { EncodeBpeWord(rawWord, output); return; }
                ids[i] = id;
            }
            RunBpeMergesLarge(ids, output);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rented);
        }
    }

    private void EncodeBpeWord(ReadOnlySpan<char> rawWord, List<int> output)
    {
        if (rawWord.IsEmpty) return;

        var maxUtf8 = Encoding.UTF8.GetMaxByteCount(rawWord.Length);
        byte[] rentedUtf8 = null;
        try
        {
            Span<byte> utf8Buf = maxUtf8 <= 256
                ? stackalloc byte[maxUtf8]
                : (rentedUtf8 = ArrayPool<byte>.Shared.Rent(maxUtf8)).AsSpan(0, maxUtf8);
            var utf8Count = Encoding.UTF8.GetBytes(rawWord, utf8Buf);
            var utf8Slice = utf8Buf[..utf8Count];

            // Why: Llama 3 and LFM2 set ignore_merges=true in llama-vocab.cpp; exact vocab words emit directly without re-running BPE merges.
            if (_ignoreMerges)
            {
                char[] rentedEnc = null;
                try
                {
                    Span<char> encBuf = utf8Count <= 256
                        ? stackalloc char[utf8Count]
                        : (rentedEnc = ArrayPool<char>.Shared.Rent(utf8Count)).AsSpan(0, utf8Count);
                    for (var i = 0; i < utf8Count; i++)
                        encBuf[i] = ByteToUnicode[utf8Slice[i]];
                    if (TryLookupToken(encBuf, out var directId))
                    {
                        output.Add(directId);
                        return;
                    }
                }
                finally
                {
                    if (rentedEnc != null) ArrayPool<char>.Shared.Return(rentedEnc);
                }
            }

            ref int byteToId = ref MemoryMarshal.GetArrayDataReference(_gpt2ByteToTokenId);
            if (utf8Count == 1)
            {
                var id0 = Unsafe.Add(ref byteToId, (nuint)utf8Slice[0]);
                if (id0 >= 0) { output.Add(id0); return; }
            }
            else if (utf8Count <= 32)
            {
                Span<int> ids = stackalloc int[utf8Count];
                var allMapped = true;
                for (var i = 0; i < utf8Count; i++)
                {
                    var id = Unsafe.Add(ref byteToId, (nuint)utf8Slice[i]);
                    if (id < 0) { allMapped = false; break; }
                    ids[i] = id;
                }
                if (allMapped)
                {
                    RunBpeMergesSmall(ids, output);
                    return;
                }
            }
            else
            {
                var rentedIds = ArrayPool<int>.Shared.Rent(utf8Count);
                try
                {
                    var ids = rentedIds.AsSpan(0, utf8Count);
                    var allMapped = true;
                    for (var i = 0; i < utf8Count; i++)
                    {
                        var id = Unsafe.Add(ref byteToId, (nuint)utf8Slice[i]);
                        if (id < 0) { allMapped = false; break; }
                        ids[i] = id;
                    }
                    if (allMapped)
                    {
                        RunBpeMergesLarge(ids, output);
                        return;
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(rentedIds);
                }
            }

            // Rare fallback (missing byte token).
            var encodedChars = new char[utf8Count];
            for (var i = 0; i < utf8Count; i++)
                encodedChars[i] = ByteToUnicode[utf8Slice[i]];
            RunBpeMergesFallback(new string(encodedChars), output);
        }
        finally
        {
            if (rentedUtf8 != null) ArrayPool<byte>.Shared.Return(rentedUtf8);
        }
    }

    // Zero-allocation stack-resident BPE merge loop for short words (n <= 32, >99% of natural text!).
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunBpeMergesSmall(Span<int> ids, List<int> output)
    {
        var len = ids.Length;
        Span<int> ranks = stackalloc int[len - 1];
        Span<int> merged = stackalloc int[len - 1];

        ref int idsRef = ref MemoryMarshal.GetReference(ids);
        ref int ranksRef = ref MemoryMarshal.GetReference(ranks);
        ref int mergedRef = ref MemoryMarshal.GetReference(merged);

        var pairCount = len - 1;
        for (var i = 0; i < pairCount; i++)
        {
            TryGetMerge(Unsafe.Add(ref idsRef, (nuint)i), Unsafe.Add(ref idsRef, (nuint)(i + 1)), out var r, out var m);
            Unsafe.Add(ref ranksRef, (nuint)i) = r;
            Unsafe.Add(ref mergedRef, (nuint)i) = m;
        }

        while (pairCount > 0)
        {
            var bestRank = int.MaxValue;
            var bestIdx = -1;
            for (var i = 0; i < pairCount; i++)
            {
                var r = Unsafe.Add(ref ranksRef, (nuint)i);
                if (r < bestRank)
                {
                    bestRank = r;
                    bestIdx = i;
                }
            }
            if (bestIdx < 0) break;

            // Merge bestIdx and bestIdx + 1 in-place, shifting remaining small suffix in L1.
            Unsafe.Add(ref idsRef, (nuint)bestIdx) = Unsafe.Add(ref mergedRef, (nuint)bestIdx);
            len--;
            pairCount--;
            for (var i = bestIdx + 1; i < len; i++)
                Unsafe.Add(ref idsRef, (nuint)i) = Unsafe.Add(ref idsRef, (nuint)(i + 1));
            for (var i = bestIdx + 1; i < pairCount; i++)
            {
                Unsafe.Add(ref ranksRef, (nuint)i) = Unsafe.Add(ref ranksRef, (nuint)(i + 1));
                Unsafe.Add(ref mergedRef, (nuint)i) = Unsafe.Add(ref mergedRef, (nuint)(i + 1));
            }

            // Only the 2 neighbor pairs around bestIdx changed.
            if (bestIdx > 0)
            {
                TryGetMerge(Unsafe.Add(ref idsRef, (nuint)(bestIdx - 1)), Unsafe.Add(ref idsRef, (nuint)bestIdx), out var r, out var m);
                Unsafe.Add(ref ranksRef, (nuint)(bestIdx - 1)) = r;
                Unsafe.Add(ref mergedRef, (nuint)(bestIdx - 1)) = m;
            }
            if (bestIdx < pairCount)
            {
                TryGetMerge(Unsafe.Add(ref idsRef, (nuint)bestIdx), Unsafe.Add(ref idsRef, (nuint)(bestIdx + 1)), out var r, out var m);
                Unsafe.Add(ref ranksRef, (nuint)bestIdx) = r;
                Unsafe.Add(ref mergedRef, (nuint)bestIdx) = m;
            }
        }

        var vocabSize = VocabSize;
        for (var i = 0; i < len; i++)
        {
            var id = Unsafe.Add(ref idsRef, (nuint)i);
            if ((uint)id < (uint)vocabSize) output.Add(id);
            else EmitExtraSymbol(id, output, useByteFallbackOnUnknown: false);
        }
    }

    private readonly record struct MergeHeapItem(int Rank, int Left, int Right, int LeftVer, int RightVer, int MergedId);

    // O(N log N) pooled linked-list + binary min-heap BPE merge loop for long words (n > 32).
    private void RunBpeMergesLarge(Span<int> ids, List<int> output)
    {
        var n = ids.Length;
        var prevArr = ArrayPool<int>.Shared.Rent(n);
        var nextArr = ArrayPool<int>.Shared.Rent(n);
        var verArr = ArrayPool<int>.Shared.Rent(n);
        var heapCap = Math.Max(64, n * 2);
        var heapArr = ArrayPool<MergeHeapItem>.Shared.Rent(heapCap);
        try
        {
            for (var i = 0; i < n; i++)
            {
                prevArr[i] = i - 1;
                nextArr[i] = i + 1 < n ? i + 1 : -1;
                verArr[i] = 0;
            }

            var heapCount = 0;
            for (var i = 0; i < n - 1; i++)
            {
                if (TryGetMerge(ids[i], ids[i + 1], out var rank, out var mergedId))
                    HeapPush(ref heapArr, ref heapCount, new MergeHeapItem(rank, i, i + 1, 0, 0, mergedId));
            }

            while (heapCount > 0)
            {
                var item = HeapPop(heapArr, ref heapCount);
                var left = item.Left;
                var right = item.Right;
                if (verArr[left] != item.LeftVer || verArr[right] != item.RightVer || nextArr[left] != right)
                    continue;

                ids[left] = item.MergedId;
                verArr[left]++;
                verArr[right] = -1; // dead
                var afterRight = nextArr[right];
                nextArr[left] = afterRight;
                if (afterRight >= 0) prevArr[afterRight] = left;

                var beforeLeft = prevArr[left];
                if (beforeLeft >= 0 && TryGetMerge(ids[beforeLeft], ids[left], out var r1, out var m1))
                    HeapPush(ref heapArr, ref heapCount, new MergeHeapItem(r1, beforeLeft, left, verArr[beforeLeft], verArr[left], m1));
                if (afterRight >= 0 && TryGetMerge(ids[left], ids[afterRight], out var r2, out var m2))
                    HeapPush(ref heapArr, ref heapCount, new MergeHeapItem(r2, left, afterRight, verArr[left], verArr[afterRight], m2));
            }

            var vocabSize = VocabSize;
            for (var i = 0; i >= 0; i = nextArr[i])
            {
                if (verArr[i] >= 0)
                {
                    var id = ids[i];
                    if ((uint)id < (uint)vocabSize) output.Add(id);
                    else EmitExtraSymbol(id, output, useByteFallbackOnUnknown: false);
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(prevArr);
            ArrayPool<int>.Shared.Return(nextArr);
            ArrayPool<int>.Shared.Return(verArr);
            ArrayPool<MergeHeapItem>.Shared.Return(heapArr);
        }
    }

    private void RunBpeMergesGemma4(ReadOnlySpan<char> word, List<int> output)
    {
        // Map each Unicode scalar to its vocab ID (or -1 if unknown, keeping char offset+len for byte fallback).
        var maxSyms = word.Length;
        var idsArr = ArrayPool<int>.Shared.Rent(maxSyms);
        var startArr = ArrayPool<int>.Shared.Rent(maxSyms);
        var lenArr = ArrayPool<int>.Shared.Rent(maxSyms);
        try
        {
            var n = 0;
            for (var i = 0; i < word.Length; i++)
            {
                var c = word[i];
                int charLen;
                int id;
                if (c < 128)
                {
                    charLen = 1;
                    id = _asciiCharToTokenId[c];
                }
                else if (c == '\u2581')
                {
                    charLen = 1;
                    id = _gemmaSpaceTokenId;
                }
                else if (char.IsHighSurrogate(c) && i + 1 < word.Length && char.IsLowSurrogate(word[i + 1]))
                {
                    charLen = 2;
                    id = TryLookupToken(word.Slice(i, 2), out var tid) ? tid : -1;
                }
                else
                {
                    charLen = 1;
                    id = TryLookupToken(word.Slice(i, 1), out var tid) ? tid : -1;
                }
                idsArr[n] = id;
                startArr[n] = i;
                lenArr[n] = charLen;
                n++;
                if (charLen == 2) i++;
            }

            if (n == 1)
            {
                EmitGemma4Id(idsArr[0], word.Slice(startArr[0], lenArr[0]), output);
                return;
            }

            // Use pooled linked list + binary min-heap (handles both short & full-line Gemma 4 spans cleanly).
            var prevArr = ArrayPool<int>.Shared.Rent(n);
            var nextArr = ArrayPool<int>.Shared.Rent(n);
            var verArr = ArrayPool<int>.Shared.Rent(n);
            var heapArr = ArrayPool<MergeHeapItem>.Shared.Rent(Math.Max(64, n * 2));
            try
            {
                for (var i = 0; i < n; i++)
                {
                    prevArr[i] = i - 1;
                    nextArr[i] = i + 1 < n ? i + 1 : -1;
                    verArr[i] = 0;
                }

                var heapCount = 0;
                for (var i = 0; i < n - 1; i++)
                {
                    if (TryGetMerge(idsArr[i], idsArr[i + 1], out var rank, out var mergedId))
                        HeapPush(ref heapArr, ref heapCount, new MergeHeapItem(rank, i, i + 1, 0, 0, mergedId));
                }

                while (heapCount > 0)
                {
                    var item = HeapPop(heapArr, ref heapCount);
                    var left = item.Left;
                    var right = item.Right;
                    if (verArr[left] != item.LeftVer || verArr[right] != item.RightVer || nextArr[left] != right)
                        continue;

                    idsArr[left] = item.MergedId;
                    verArr[left]++;
                    verArr[right] = -1;
                    var afterRight = nextArr[right];
                    nextArr[left] = afterRight;
                    if (afterRight >= 0) prevArr[afterRight] = left;

                    var beforeLeft = prevArr[left];
                    if (beforeLeft >= 0 && TryGetMerge(idsArr[beforeLeft], idsArr[left], out var r1, out var m1))
                        HeapPush(ref heapArr, ref heapCount, new MergeHeapItem(r1, beforeLeft, left, verArr[beforeLeft], verArr[left], m1));
                    if (afterRight >= 0 && TryGetMerge(idsArr[left], idsArr[afterRight], out var r2, out var m2))
                        HeapPush(ref heapArr, ref heapCount, new MergeHeapItem(r2, left, afterRight, verArr[left], verArr[afterRight], m2));
                }

                for (var i = 0; i >= 0; i = nextArr[i])
                {
                    if (verArr[i] >= 0)
                        EmitGemma4Id(idsArr[i], word.Slice(startArr[i], lenArr[i]), output);
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(prevArr);
                ArrayPool<int>.Shared.Return(nextArr);
                ArrayPool<int>.Shared.Return(verArr);
                ArrayPool<MergeHeapItem>.Shared.Return(heapArr);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idsArr);
            ArrayPool<int>.Shared.Return(startArr);
            ArrayPool<int>.Shared.Return(lenArr);
        }
    }

    private void EmitGemma4Id(int id, ReadOnlySpan<char> rawScalar, List<int> output)
    {
        if ((uint)id < (uint)VocabSize)
        {
            output.Add(id);
            return;
        }
        if (id >= VocabSize)
        {
            EmitExtraSymbol(id, output, useByteFallbackOnUnknown: true);
            return;
        }
        Span<byte> buf = stackalloc byte[8];
        var len = Encoding.UTF8.GetBytes(rawScalar, buf);
        for (var i = 0; i < len; i++)
        {
            var bid = _byteTokenIds[buf[i]];
            if (bid >= 0) output.Add(bid);
            else if (UnknownTokenId >= 0) output.Add(UnknownTokenId);
        }
    }

    private void EmitExtraSymbol(int id, List<int> output, bool useByteFallbackOnUnknown)
    {
        var extraIdx = id - VocabSize;
        if ((uint)extraIdx < (uint)_extraSymTexts.Length)
            EmitSymbol(_extraSymTexts[extraIdx], output, useByteFallbackOnUnknown);
        else if (UnknownTokenId >= 0)
            output.Add(UnknownTokenId);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool HeapLess(in MergeHeapItem a, in MergeHeapItem b)
        => a.Rank < b.Rank || (a.Rank == b.Rank && a.Left < b.Left);

    private static void HeapPush(ref MergeHeapItem[] heap, ref int count, MergeHeapItem item)
    {
        if (count == heap.Length)
        {
            var bigger = ArrayPool<MergeHeapItem>.Shared.Rent(heap.Length * 2);
            Array.Copy(heap, bigger, count);
            ArrayPool<MergeHeapItem>.Shared.Return(heap);
            heap = bigger;
        }
        var i = count++;
        while (i > 0)
        {
            var parent = (i - 1) >> 1;
            if (!HeapLess(in item, in heap[parent])) break;
            heap[i] = heap[parent];
            i = parent;
        }
        heap[i] = item;
    }

    private static MergeHeapItem HeapPop(MergeHeapItem[] heap, ref int count)
    {
        var top = heap[0];
        var last = heap[--count];
        if (count > 0)
        {
            var i = 0;
            while (true)
            {
                var left = (i << 1) + 1;
                if (left >= count) break;
                var right = left + 1;
                var smallest = (right < count && HeapLess(in heap[right], in heap[left])) ? right : left;
                if (!HeapLess(in heap[smallest], in last)) break;
                heap[i] = heap[smallest];
                i = smallest;
            }
            heap[i] = last;
        }
        return top;
    }

    private bool TryLookupToken(ReadOnlySpan<char> span, out int id) => (id = _table.Find(span)) >= 0;

    // Legacy string-based fallback used only if a vocab has no token for one of the bytes.
    private void RunBpeMergesFallback(string word, List<int> output)
    {
        var syms = new List<string>(word.Length);
        for (var i = 0; i < word.Length; i++)
        {
            if (char.IsHighSurrogate(word[i]) && i + 1 < word.Length && char.IsLowSurrogate(word[i + 1]))
            {
                syms.Add(word.Substring(i, 2));
                i++;
            }
            else
            {
                syms.Add(word[i].ToString());
            }
        }

        if (syms.Count == 1)
        {
            EmitSymbol(syms[0], output, useByteFallbackOnUnknown: false);
            return;
        }

        var n = syms.Count;
        var prev = new int[n];
        var next = new int[n];
        var alive = new bool[n];
        var texts = new string[n];
        for (var i = 0; i < n; i++)
        {
            prev[i] = i - 1;
            next[i] = i + 1 < n ? i + 1 : -1;
            alive[i] = true;
            texts[i] = syms[i];
        }

        var pq = new PriorityQueue<(int Left, int Right, int LeftLen, int RightLen), (int Rank, int Left)>(n);
        for (var i = 0; i < n - 1; i++)
            TryEnqueueMergeFallback(i, i + 1, texts, pq);

        while (pq.Count > 0)
        {
            var (left, right, leftLen, rightLen) = pq.Dequeue();
            if (!alive[left] || !alive[right] || next[left] != right) continue;
            if (texts[left].Length != leftLen || texts[right].Length != rightLen) continue;

            texts[left] = texts[left] + texts[right];
            alive[right] = false;
            var afterRight = next[right];
            next[left] = afterRight;
            if (afterRight >= 0) prev[afterRight] = left;

            if (prev[left] >= 0) TryEnqueueMergeFallback(prev[left], left, texts, pq);
            if (afterRight >= 0) TryEnqueueMergeFallback(left, afterRight, texts, pq);
        }

        for (var i = 0; i >= 0; i = next[i])
            if (alive[i]) EmitSymbol(texts[i], output, useByteFallbackOnUnknown: false);
    }

    private void TryEnqueueMergeFallback(int left, int right, string[] texts, PriorityQueue<(int Left, int Right, int LeftLen, int RightLen), (int Rank, int Left)> pq)
    {
        if (TryLookupToken(texts[left], out var lid) && TryLookupToken(texts[right], out var rid)
            && TryGetMerge(lid, rid, out var rank, out _))
        {
            pq.Enqueue((left, right, texts[left].Length, texts[right].Length), (rank, left));
        }
    }

    private void EmitSymbol(string sym, List<int> output, bool useByteFallbackOnUnknown)
    {
        if (TryLookupToken(sym, out var id))
        {
            output.Add(id);
            return;
        }

        if (useByteFallbackOnUnknown)
        {
            var bytes = Encoding.UTF8.GetBytes(sym);
            for (var i = 0; i < bytes.Length; i++)
            {
                var bid = _byteTokenIds[bytes[i]];
                if (bid >= 0) output.Add(bid);
                else if (UnknownTokenId >= 0) output.Add(UnknownTokenId);
            }
            return;
        }

        for (var i = 0; i < sym.Length; i++)
        {
            if (TryLookupToken(sym.AsSpan(i, 1), out var cid)) output.Add(cid);
            else if (UnknownTokenId >= 0) output.Add(UnknownTokenId);
        }
    }

    private static PreTokenizerKind ResolvePreKind(string modelType, string preType, bool isGemma4)
    {
        if (isGemma4) return PreTokenizerKind.Gemma4;
        return preType switch
        {
            "qwen2" or "stablelm2" => PreTokenizerKind.Qwen2,
            "qwen35" => PreTokenizerKind.Qwen35,
            "smollm" or "starcoder" or "command-r" => PreTokenizerKind.SmolLm,
            "llama3" or "llama-v3" or "llama-bpe" or "falcon3" or "lfm2" => PreTokenizerKind.Llama3,
            _ => PreTokenizerKind.DefaultGpt2
        };
    }

    private static void MarkEog(bool[] isEog, int id)
    {
        if ((uint)id < (uint)isEog.Length) isEog[id] = true;
    }

    private static char[] BuildByteToUnicode()
    {
        var bs = new List<int>(256);
        for (var b = (int)'!'; b <= '~'; b++) bs.Add(b);
        for (var b = 0xA1; b <= 0xAC; b++) bs.Add(b);
        for (var b = 0xAE; b <= 0xFF; b++) bs.Add(b);
        var cs = new List<int>(bs);
        var n = 0;
        for (var b = 0; b < 256; b++)
        {
            if (!bs.Contains(b))
            {
                bs.Add(b);
                cs.Add(256 + n);
                n++;
            }
        }
        var table = new char[256];
        for (var i = 0; i < bs.Count; i++) table[bs[i]] = (char)cs[i];
        return table;
    }

    private static short[] BuildUnicodeToByteLut(char[] b2u)
    {
        var maxChar = 0;
        for (var i = 0; i < 256; i++)
            if (b2u[i] > maxChar) maxChar = b2u[i];
        var lut = new short[maxChar + 1];
        Array.Fill(lut, (short)-1);
        for (var i = 0; i < 256; i++) lut[b2u[i]] = (short)i;
        return lut;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryParseHexByte(char hi, char lo, out byte value)
    {
        var h = HexDigit(hi);
        var l = HexDigit(lo);
        if ((h | l) < 0) { value = 0; return false; }
        value = (byte)((h << 4) | l);
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int HexDigit(char c) => c switch
    {
        >= '0' and <= '9' => c - '0',
        >= 'a' and <= 'f' => c - 'a' + 10,
        >= 'A' and <= 'F' => c - 'A' + 10,
        _ => -1
    };

    private static int CopyPiece(ReadOnlySpan<byte> text, Span<byte> piece)
    {
        text.CopyTo(piece);
        return text.Length;
    }

    /// <summary>Replace the characters that stand for a byte with this byte, and return the length. Other characters stay.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int DecodeGpt2Piece(ReadOnlySpan<byte> text, Span<byte> piece)
    {
        var lut = UnicodeToByteLut;
        var length = 0;
        for (int i = 0, size; i < text.Length; i += size)
        {
            int c = text[i];
            size = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            if (size == 2) c = (c & 0x1F) << 6 | text[i + 1] & 0x3F;
            if (size <= 2 && (uint)c < (uint)lut.Length && lut[c] >= 0) piece[length++] = (byte)lut[c];
            else length += CopyPiece(text.Slice(i, size), piece[length..]);
        }
        return length;
    }

    /// <summary>Replace each U+2581 with a space, and return the length.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int DecodeGemma4Piece(ReadOnlySpan<byte> text, Span<byte> piece)
    {
        var length = 0;
        for (int next; (next = text.IndexOf("\u2581"u8)) >= 0; text = text[(next + 3)..])
        {
            text[..next].CopyTo(piece[length..]);
            piece[length + next] = (byte)' ';
            length += next + 1;
        }
        return length + CopyPiece(text, piece[length..]);
    }

    /// <summary>Compact prefix trie with SIMD SearchValues first-char skipping for O(L) special-token splitting.</summary>
    private sealed class SpecialTokenTrie
    {
        private sealed class Node
        {
            public Dictionary<char, Node> Children;
            public int TokenId = -1;
        }

        private readonly Node _root = new();
        private readonly HashSet<char> _firstCharSet = [];
        private SearchValues<char> _firstCharsSearch;
        public bool IsEmpty { get; private set; } = true;

        public void Insert(string text, int tokenId)
        {
            if (string.IsNullOrEmpty(text)) return;
            IsEmpty = false;
            _firstCharSet.Add(text[0]);

            var cur = _root;
            for (var i = 0; i < text.Length; i++)
            {
                cur.Children ??= new Dictionary<char, Node>(2);
                if (!cur.Children.TryGetValue(text[i], out var next))
                {
                    next = new Node();
                    cur.Children[text[i]] = next;
                }
                cur = next;
            }
            cur.TokenId = tokenId;
        }

        public void FinalizeSearchValues()
        {
            if (IsEmpty) return;
            var chars = new char[_firstCharSet.Count];
            _firstCharSet.CopyTo(chars);
            _firstCharsSearch = SearchValues.Create(chars);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int IndexOfNextCandidate(ReadOnlySpan<char> slice)
            => _firstCharsSearch != null ? slice.IndexOfAny(_firstCharsSearch) : 0;

        public bool TryMatchLongest(ReadOnlySpan<char> text, int start, out int matchLength, out int tokenId)
        {
            var cur = _root;
            var bestLen = 0;
            var bestId = -1;
            for (var i = start; i < text.Length; i++)
            {
                if (cur.Children == null || !cur.Children.TryGetValue(text[i], out cur)) break;
                if (cur.TokenId >= 0)
                {
                    bestLen = i - start + 1;
                    bestId = cur.TokenId;
                }
            }
            matchLength = bestLen;
            tokenId = bestId;
            return bestLen > 0;
        }
    }
}
