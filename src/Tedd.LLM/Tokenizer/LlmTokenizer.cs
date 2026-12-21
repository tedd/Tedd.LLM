// Purpose: pure-C# BPE and Gemma 4 SPM-BPE tokenizer loading vocabularies directly from GGUF metadata.
// Responsibilities: tokenize UTF-8 text with architecture-exact pre-tokenization and special-token handling, decode tokens to UTF-8 spans without allocations, and identify EOG/BOS/EOS tokens.
// Design intent: matches llama.cpp tokenization across SmolLM2, Qwen2.5, Qwen3, Qwen3.5, LFM2, and Gemma 4 without any native library dependency.
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using Tedd.LLM.Gguf;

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
public sealed class LlmTokenizer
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

    // Standard GPT-2 byte <-> unicode char bijection table.
    private static readonly char[] ByteToUnicode = BuildByteToUnicode();
    private static readonly Dictionary<char, byte> UnicodeToByte = BuildUnicodeToByte(ByteToUnicode);

    // Compiled pre-tokenizer regexes matching llama-vocab.cpp.
    private static readonly Regex RegexGpt2 = new(
        @"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex RegexNum1 = new(@"\p{N}", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex RegexQwen2 = new(
        @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex RegexQwen35 = new(
        @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex RegexLlama3 = new(
        @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex RegexNewlines = new(
        @"[^\n]+|\n+",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private readonly string[] _tokens;
    private readonly LlmTokenType[] _types;
    private readonly byte[][] _decodedNormalPieces;
    private readonly byte[][] _decodedSpecialPieces;
    private readonly Dictionary<string, int> _tokenToId;
    private readonly Dictionary<string, int> _merges;
    private readonly bool[] _isEog;
    private readonly int[] _byteTokenIds;
    private readonly PreTokenizerKind _preKind;
    private readonly bool _isGemma4;
    private readonly bool _byteEncode;
    private readonly bool _ignoreMerges;
    private readonly bool _normalizeNfc;
    private readonly bool _addSpacePrefix;
    private readonly SpecialTokenTrie _specialTrie;

    public int VocabSize => _tokens.Length;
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
        string[] tokens,
        LlmTokenType[] types,
        byte[][] decodedNormalPieces,
        byte[][] decodedSpecialPieces,
        Dictionary<string, int> tokenToId,
        Dictionary<string, int> merges,
        bool[] isEog,
        int[] byteTokenIds,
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
        _tokens = tokens;
        _types = types;
        _decodedNormalPieces = decodedNormalPieces;
        _decodedSpecialPieces = decodedSpecialPieces;
        _tokenToId = tokenToId;
        _merges = merges;
        _isEog = isEog;
        _byteTokenIds = byteTokenIds;
        _specialTrie = specialTrie;
    }

    /// <summary>Load and initialize a tokenizer from parsed <see cref="GgufFile"/> metadata.</summary>
    public static LlmTokenizer FromGguf(GgufFile gguf)
    {
        var modelType = (gguf.GetString("tokenizer.ggml.model") ?? "gpt2").Trim().ToLowerInvariant();
        var preType = (gguf.GetString("tokenizer.ggml.pre") ?? "").Trim().ToLowerInvariant();
        var arch = (gguf.GetString("general.architecture") ?? "").Trim().ToLowerInvariant();

        var tokens = gguf.GetStringArray("tokenizer.ggml.tokens")
            ?? throw new InvalidDataException("GGUF file is missing tokenizer.ggml.tokens.");
        var vocabSize = tokens.Length;

        var rawTypes = gguf.GetIntArray("tokenizer.ggml.token_type");
        var types = new LlmTokenType[vocabSize];
        for (var i = 0; i < vocabSize; i++)
            types[i] = rawTypes != null && i < rawTypes.Length ? (LlmTokenType)rawTypes[i] : LlmTokenType.Normal;

        var isGemma4 = modelType == "gemma4" || arch == "gemma4";
        var preKind = ResolvePreKind(modelType, preType, isGemma4);
        var byteEncode = !isGemma4 && modelType == "gpt2";
        var ignoreMerges = preType == "lfm2";
        var normalizeNfc = gguf.GetBool("tokenizer.ggml.normalizer.nfc", false);
        var addSpacePrefix = gguf.GetBool("tokenizer.ggml.add_space_prefix", false);
        var addBosDefault = gguf.GetBool("tokenizer.ggml.add_bos_token", isGemma4 || preType == "lfm2");

        var bosId = gguf.GetInt("tokenizer.ggml.bos_token_id", -1);
        var eosId = gguf.GetInt("tokenizer.ggml.eos_token_id", -1);
        var unkId = gguf.GetInt("tokenizer.ggml.unknown_token_id", -1);
        var padId = gguf.GetInt("tokenizer.ggml.padding_token_id", -1);
        var eotId = gguf.GetInt("tokenizer.ggml.eot_token_id", -1);
        var eomId = gguf.GetInt("tokenizer.ggml.eom_token_id", -1);

        var tokenToId = new Dictionary<string, int>(vocabSize, StringComparer.Ordinal);
        var byteTokenIds = new int[256];
        Array.Fill(byteTokenIds, -1);

        var specialTrie = new SpecialTokenTrie();

        for (var i = 0; i < vocabSize; i++)
        {
            var text = tokens[i];
            tokenToId.TryAdd(text, i);

            var tt = types[i];
            if (tt == LlmTokenType.Byte && text.Length == 6 && text.StartsWith("<0x", StringComparison.Ordinal) && text[5] == '>')
            {
                if (byte.TryParse(text.AsSpan(3, 2), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var b))
                    byteTokenIds[b] = i;
            }
            else if (byteEncode && text.Length == 1 && UnicodeToByte.TryGetValue(text[0], out var singleByte))
            {
                if (byteTokenIds[singleByte] < 0)
                    byteTokenIds[singleByte] = i;
            }

            if ((tt is LlmTokenType.Control or LlmTokenType.UserDefined) && text.Length > 0)
                specialTrie.Insert(text, i);
        }

        // Build EOG mask matching llama-vocab.cpp conventions.
        var isEog = new bool[vocabSize];
        MarkEog(isEog, eosId);
        MarkEog(isEog, eotId);
        MarkEog(isEog, eomId);
        foreach (var eogText in new[] { "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<turn|>", "<end_of_turn>", "<|end|>", "<eos>" })
        {
            if (tokenToId.TryGetValue(eogText, out var tid) && types[tid] is LlmTokenType.Control or LlmTokenType.UserDefined)
                isEog[tid] = true;
        }
        // In SmolLM2 / Qwen / Gemma4, control tokens like <|im_end|>, <|endoftext|>, <turn|>, <eos>, <|file_sep|> etc.:
        // Note: llama.cpp marks eos_token_id, eot_token_id, eom_token_id, plus known EOG control texts.
        if (isGemma4)
        {
            // Gemma 4 always treats <eos> (1) and <turn|> (106) and <|turn_end|> / <end_of_turn> as EOG.
            if (tokenToId.TryGetValue("<eos>", out var gEos)) isEog[gEos] = true;
            if (tokenToId.TryGetValue("<turn|>", out var gTurn)) isEog[gTurn] = true;
        }

        // Precompute decoded UTF-8 bytes for every token so TokenToSpan is zero-allocation during generation.
        var decodedNormal = new byte[vocabSize][];
        var decodedSpecial = new byte[vocabSize][];
        for (var i = 0; i < vocabSize; i++)
        {
            var tt = types[i];
            var text = tokens[i];
            if (tt == LlmTokenType.Byte && text.Length == 6 && text.StartsWith("<0x", StringComparison.Ordinal) && text[5] == '>'
                && byte.TryParse(text.AsSpan(3, 2), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var rawByte))
            {
                var arr = new[] { rawByte };
                decodedNormal[i] = arr;
                decodedSpecial[i] = arr;
                continue;
            }

            if (tt is LlmTokenType.Control or LlmTokenType.Unused or LlmTokenType.Unknown)
            {
                decodedNormal[i] = [];
                decodedSpecial[i] = Encoding.UTF8.GetBytes(text);
                continue;
            }

            byte[] bytes;
            if (isGemma4)
            {
                // Gemma 4 replaces U+2581 ('▁') back to ASCII space ' ' on decode.
                bytes = text.Contains('\u2581')
                    ? Encoding.UTF8.GetBytes(text.Replace('\u2581', ' '))
                    : Encoding.UTF8.GetBytes(text);
            }
            else if (byteEncode)
            {
                bytes = DecodeGpt2Bytes(text);
            }
            else
            {
                bytes = Encoding.UTF8.GetBytes(text);
            }

            decodedNormal[i] = bytes;
            decodedSpecial[i] = bytes;
        }

        // Build BPE merge rank table.
        var mergeStrings = gguf.GetStringArray("tokenizer.ggml.merges") ?? [];
        var merges = new Dictionary<string, int>(mergeStrings.Length, StringComparer.Ordinal);
        for (var i = 0; i < mergeStrings.Length; i++)
            merges.TryAdd(mergeStrings[i], i);

        return new LlmTokenizer(
            modelType, preType, preKind, isGemma4, byteEncode, ignoreMerges, normalizeNfc, addSpacePrefix, addBosDefault,
            bosId, eosId, unkId, padId, tokens, types, decodedNormal, decodedSpecial, tokenToId, merges, isEog, byteTokenIds, specialTrie);
    }

    public bool IsEndOfGeneration(int tokenId) => (uint)tokenId < (uint)_isEog.Length && _isEog[tokenId];

    public LlmTokenType GetTokenType(int tokenId) => (uint)tokenId < (uint)_types.Length ? _types[tokenId] : LlmTokenType.Undefined;

    public string GetTokenText(int tokenId) => (uint)tokenId < (uint)_tokens.Length ? _tokens[tokenId] : string.Empty;

    /// <summary>Return the pre-decoded UTF-8 byte sequence for <paramref name="tokenId"/> (zero allocations).</summary>
    public ReadOnlySpan<byte> GetTokenBytes(int tokenId, bool includeSpecial = false)
    {
        if ((uint)tokenId >= (uint)_decodedNormalPieces.Length) return ReadOnlySpan<byte>.Empty;
        return includeSpecial ? _decodedSpecialPieces[tokenId] : _decodedNormalPieces[tokenId];
    }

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
        var output = new List<int>(Math.Max(16, text.Length / 3 + 4));
        if (addBos && BosTokenId >= 0)
            output.Add(BosTokenId);

        if (string.IsNullOrEmpty(text))
            return output.ToArray();

        if (!parseSpecial || _specialTrie.IsEmpty)
        {
            EncodeFragment(text, output);
            return output.ToArray();
        }

        // Split text around special/control/user-defined tokens (longest match at each position).
        var pos = 0;
        var textStart = 0;
        var len = text.Length;
        while (pos < len)
        {
            if (_specialTrie.TryMatchLongest(text, pos, out var matchLen, out var matchId))
            {
                if (pos > textStart)
                    EncodeFragment(text.Substring(textStart, pos - textStart), output);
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
            EncodeFragment(textStart == 0 ? text : text.Substring(textStart), output);

        return output.ToArray();
    }

    private void EncodeFragment(string fragment, List<int> output)
    {
        if (fragment.Length == 0) return;

        if (_normalizeNfc && !fragment.IsNormalized(NormalizationForm.FormC))
            fragment = fragment.Normalize(NormalizationForm.FormC);

        if (_isGemma4)
        {
            EncodeGemma4Fragment(fragment, output);
            return;
        }

        // Pre-tokenize according to tokenizer.ggml.pre.
        switch (_preKind)
        {
            case PreTokenizerKind.SmolLm:
            {
                // SmolLM applies num1 (\p{N}) then gpt2 on each non-digit segment.
                var last = 0;
                foreach (Match digitMatch in RegexNum1.Matches(fragment))
                {
                    if (digitMatch.Index > last)
                        EncodeRegexMatches(RegexGpt2, fragment.Substring(last, digitMatch.Index - last), output);
                    EncodeBpeWord(digitMatch.Value, output);
                    last = digitMatch.Index + digitMatch.Length;
                }
                if (last < fragment.Length)
                    EncodeRegexMatches(RegexGpt2, last == 0 ? fragment : fragment.Substring(last), output);
                break;
            }
            case PreTokenizerKind.Qwen2:
                EncodeRegexMatches(RegexQwen2, fragment, output);
                break;
            case PreTokenizerKind.Qwen35:
                EncodeRegexMatches(RegexQwen35, fragment, output);
                break;
            case PreTokenizerKind.Llama3:
                EncodeRegexMatches(RegexLlama3, fragment, output);
                break;
            default:
                EncodeRegexMatches(RegexGpt2, fragment, output);
                break;
        }
    }

    private void EncodeRegexMatches(Regex regex, string segment, List<int> output)
    {
        foreach (Match m in regex.Matches(segment))
        {
            if (m.Length > 0)
                EncodeBpeWord(m.Value, output);
        }
    }

    private void EncodeGemma4Fragment(string fragment, List<int> output)
    {
        // Gemma 4 normalizes ASCII space ' ' to U+2581 ('▁'), then splits only on newline runs.
        var normalized = fragment.Contains(' ') ? fragment.Replace(' ', '\u2581') : fragment;
        foreach (Match m in RegexNewlines.Matches(normalized))
        {
            var word = m.Value;
            if (word.Length == 0) continue;

            // Match llama-vocab.cpp PR #21343: pure newline runs lookup directly when in vocab.
            if (word[0] == '\n' && _tokenToId.TryGetValue(word, out var nlId))
            {
                output.Add(nlId);
                continue;
            }

            RunBpeMerges(word, output, useByteFallbackOnUnknown: true);
        }
    }

    private void EncodeBpeWord(string rawWord, List<int> output)
    {
        // Encode UTF-8 bytes to GPT-2 unicode chars.
        var utf8Count = Encoding.UTF8.GetByteCount(rawWord);
        Span<byte> utf8Buf = utf8Count <= 256 ? stackalloc byte[utf8Count] : new byte[utf8Count];
        Encoding.UTF8.GetBytes(rawWord, utf8Buf);

        var encodedChars = new char[utf8Count];
        for (var i = 0; i < utf8Count; i++)
            encodedChars[i] = ByteToUnicode[utf8Buf[i]];
        var encoded = new string(encodedChars);

        // Why: LFM2 sets ignore_merges=true in llama-vocab.cpp; exact vocab words emit directly without re-running BPE merges.
        if (_ignoreMerges && _tokenToId.TryGetValue(encoded, out var directId))
        {
            output.Add(directId);
            return;
        }

        RunBpeMerges(encoded, output, useByteFallbackOnUnknown: false);
    }

    private void RunBpeMerges(string word, List<int> output, bool useByteFallbackOnUnknown)
    {
        // Split into Unicode scalar symbols (surrogate-pair safe).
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
            EmitSymbol(syms[0], output, useByteFallbackOnUnknown);
            return;
        }

        // Standard BPE merge loop using linked indices + priority queue so long words stay O(N log N).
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
            TryEnqueueMerge(i, i + 1, texts, pq);

        while (pq.Count > 0)
        {
            var (left, right, leftLen, rightLen) = pq.Dequeue();
            if (!alive[left] || !alive[right] || next[left] != right) continue;
            if (texts[left].Length != leftLen || texts[right].Length != rightLen) continue;

            // Merge right into left.
            texts[left] = texts[left] + texts[right];
            alive[right] = false;
            var afterRight = next[right];
            next[left] = afterRight;
            if (afterRight >= 0) prev[afterRight] = left;

            if (prev[left] >= 0) TryEnqueueMerge(prev[left], left, texts, pq);
            if (afterRight >= 0) TryEnqueueMerge(left, afterRight, texts, pq);
        }

        for (var i = 0; i >= 0; i = next[i])
            if (alive[i]) EmitSymbol(texts[i], output, useByteFallbackOnUnknown);
    }

    private void TryEnqueueMerge(int left, int right, string[] texts, PriorityQueue<(int Left, int Right, int LeftLen, int RightLen), (int Rank, int Left)> pq)
    {
        var pair = string.Concat(texts[left], " ", texts[right]);
        if (_merges.TryGetValue(pair, out var rank))
            pq.Enqueue((left, right, texts[left].Length, texts[right].Length), (rank, left));
    }

    private void EmitSymbol(string sym, List<int> output, bool useByteFallbackOnUnknown)
    {
        if (_tokenToId.TryGetValue(sym, out var id))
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

        // Fall back char-by-char for byte-encoded BPE.
        for (var i = 0; i < sym.Length; i++)
        {
            var ch = sym[i].ToString();
            if (_tokenToId.TryGetValue(ch, out var cid)) output.Add(cid);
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
            "llama3" or "llama-bpe" or "lfm2" => PreTokenizerKind.Llama3,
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

    private static Dictionary<char, byte> BuildUnicodeToByte(char[] b2u)
    {
        var map = new Dictionary<char, byte>(256);
        for (var i = 0; i < 256; i++) map[b2u[i]] = (byte)i;
        return map;
    }

    private static byte[] DecodeGpt2Bytes(string token)
    {
        var buf = new byte[token.Length * 4];
        var len = 0;
        for (var i = 0; i < token.Length; i++)
        {
            var ch = token[i];
            if (UnicodeToByte.TryGetValue(ch, out var b))
            {
                buf[len++] = b;
            }
            else
            {
                var utf8Len = Encoding.UTF8.GetBytes(token.AsSpan(i, 1), buf.AsSpan(len));
                len += utf8Len;
            }
        }
        if (len == buf.Length) return buf;
        var exact = new byte[len];
        Buffer.BlockCopy(buf, 0, exact, 0, len);
        return exact;
    }

    /// <summary>Compact prefix trie for O(L) longest-match special/control token splitting.</summary>
    private sealed class SpecialTokenTrie
    {
        private sealed class Node
        {
            public Dictionary<char, Node> Children;
            public int TokenId = -1;
        }

        private readonly Node _root = new();
        private readonly bool[] _firstAscii = new bool[128];
        private bool _hasNonAscii;
        public bool IsEmpty { get; private set; } = true;

        public void Insert(string text, int tokenId)
        {
            if (string.IsNullOrEmpty(text)) return;
            IsEmpty = false;
            var first = text[0];
            if (first < 128) _firstAscii[first] = true;
            else _hasNonAscii = true;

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

        public bool TryMatchLongest(string text, int start, out int matchLength, out int tokenId)
        {
            var first = text[start];
            if (first < 128 ? !_firstAscii[first] : !_hasNonAscii)
            {
                matchLength = 0;
                tokenId = -1;
                return false;
            }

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
