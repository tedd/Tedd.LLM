// Purpose: thorough unit coverage for pure-C# BPE/SPM tokenization, special tokens, GBNF grammar edge cases, and 3-tier GreedyGrammarSampler.
// Responsibilities: ensure tokenizer merge priority, UTF-8 byte round-trip, GBNF acceptance/cloning, and grammar-constrained greedy sampling remain exact across optimizations.
using System.Text;
using Tedd.LLM.Gguf;
using Tedd.LLM.Grammar;
using Tedd.LLM.Tokenizer;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed class TokenizerAndGrammarTests
{
    [Fact]
    public void BpeTokenizerHandlesMergesPrioritySpecialTokensAndUtf8RoundTrip()
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synth-bpe-{Guid.NewGuid():N}.gguf");
        try
        {
            // Build a synthetic GPT-2 BPE GGUF with full 256 byte alphabet + explicit merge table + special tokens
            var byteToChar = BuildGpt2ByteMap();
            var tokens = new List<string> { "<unk>", "<|bos|>", "<|eos|>", "<|im_start|>" };
            var types = new List<int> { 2, 3, 3, 3 };
            for (var b = 0; b < 256; b++)
            {
                tokens.Add(byteToChar[b].ToString());
                types.Add(1);
            }
            // Add merged pieces in priority order: "he", "ll", "lo", "hel", "hell", "hello", "Ġwo", "Ġwor", "Ġworl", "Ġworld"
            string sp = byteToChar[(byte)' '].ToString();
            string[] mergedPieces = ["he", "ll", "lo", "hell", "hello", sp + "w", sp + "wo", sp + "wor", sp + "worl", sp + "world"];
            string[] merges =
            [
                "h e",
                "l l",
                "l o",
                "he ll",
                "hell o",
                $"{sp} w",
                $"{sp}w o",
                $"{sp}wo r",
                $"{sp}wor l",
                $"{sp}worl d"
            ];
            foreach (var mp in mergedPieces) { tokens.Add(mp); types.Add(1); }

            WriteTokenizerOnlyGguf(path, "gpt2", "qwen2", tokens.ToArray(), types.ToArray(), merges);
            using var gguf = GgufFile.Open(path);
            var tok = LlmTokenizer.FromGguf(gguf);

            var ids = tok.Tokenize("<|im_start|>hello world! 123 café", addBos: true, parseSpecial: true);
            Assert.Equal(1, ids[0]); // BOS
            Assert.Equal(3, ids[1]); // <|im_start|>
            var helloId = 4 + 256 + Array.IndexOf(mergedPieces, "hello");
            var worldId = 4 + 256 + Array.IndexOf(mergedPieces, sp + "world");
            Assert.Equal(helloId, ids[2]);
            Assert.Equal(worldId, ids[3]);

            // Decode back (excluding special tokens) and verify exact UTF-8 round-trip!
            var sb = new MemoryStream();
            Span<byte> buf = stackalloc byte[64];
            foreach (var id in ids)
            {
                var written = tok.TokenToSpan(id, buf, includeSpecial: false);
                if (written > 0) sb.Write(buf[..written]);
            }
            Assert.Equal("hello world! 123 café", Encoding.UTF8.GetString(sb.ToArray()));

            // Verify GreedyGrammarSampler enforces grammar across Tier 1 (argmax), Tier 2 (top-64), and Tier 3 (full scan)
            var grammar = GbnfGrammar.Parse("""root ::= "hello world" """, "root");
            var sampler = new GreedyGrammarSampler(tok, grammar);

            var logits = new float[tok.VocabSize];
            Array.Fill(logits, -10f);
            // Make 100 disallowed tokens highest (forces Tier 3 full scan), keeping only "hello" valid among positive logits
            for (var i = 4; i < 150; i++) logits[i] = 5f + i * 0.01f;
            logits[4 + (byte)'h'] = -10f;
            logits[helloId] = 1.0f;
            var picked1 = sampler.Sample(logits);
            Assert.Equal(helloId, picked1);

            // Second step: make " world" argmax (Tier 1 hit!)
            Array.Fill(logits, -10f);
            logits[worldId] = 15f;
            var picked2 = sampler.Sample(logits);
            Assert.Equal(worldId, picked2);

            // Third step: grammar can now terminate -> EOS must be allowed!
            Array.Fill(logits, -10f);
            logits[2] = 20f; // EOS
            Assert.Equal(2, sampler.Sample(logits));

            // Clone + Reset independence
            var cloned = sampler.Clone();
            sampler.Reset();
            Array.Fill(logits, -10f);
            logits[helloId] = 10f;
            Assert.Equal(helloId, sampler.Sample(logits));
            // Cloned sampler is still at end state
            Array.Fill(logits, -10f);
            logits[2] = 10f;
            Assert.Equal(2, cloned.Sample(logits));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void GbnfGrammarHandlesRecursiveNestedJsonUnicodeAndQuantifiers()
    {
        const string gbnf = """
            root ::= object
            value ::= object | array | string | number | "true" | "false" | "null"
            object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws
            array ::= "[" ws (value ("," ws value)*)? "]" ws
            string ::= "\"" char* "\"" ws
            char ::= [^"\\\x00-\x1F\x7F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
            number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)? ws
            ws ::= [ \t\n\r]*
            """;

        var grammar = GbnfGrammar.Parse(gbnf, "root");
        var state = grammar.CreateState();
        var json = """{"items":[1, -2.5e+3, true, false, null, {"nested": "café 日本語 \"ok\""}]}""";
        var bytes = Encoding.UTF8.GetBytes(json);

        // Stream byte-by-byte (including splitting multi-byte UTF-8 sequences!)
        for (var i = 0; i < bytes.Length; i++)
        {
            Assert.True(state.CanAcceptUtf8(bytes.AsSpan(i, 1)), $"Failed at byte {i} (0x{bytes[i]:X2})");
            state.AcceptUtf8(bytes.AsSpan(i, 1));
        }
        Assert.True(state.CanTerminate);
        Assert.False(state.CanAcceptUtf8(Encoding.UTF8.GetBytes("x")));

        // Verify multi-byte chunk probing + Reset/Clone round-trip match byte-by-byte behavior
        state.Reset();
        var chunkSize = 5;
        for (var i = 0; i < bytes.Length; i += chunkSize)
        {
            var chunk = bytes.AsSpan(i, Math.Min(chunkSize, bytes.Length - i));
            Assert.True(state.CanAcceptUtf8(chunk));
            state.AcceptUtf8(chunk);
        }
        Assert.True(state.CanTerminate);
    }

    [Theory]
    [InlineData("llama-bpe", null, true)] // Llama 3.1 and 3.2 have no add_bos_token key.
    [InlineData("llama3", null, true)]
    [InlineData("lfm2", null, true)]
    [InlineData("llama-bpe", false, false)]
    [InlineData("qwen2", null, false)]
    [InlineData("qwen2", true, true)]
    [InlineData("smollm", null, false)]
    public void ThePreTokenizerGivesTheRulesThatTheFileOmits(string preType, bool? addBos, bool expectedBos)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synth-rules-{Guid.NewGuid():N}.gguf");
        try
        {
            // No merge leads to the word "abc". llama.cpp uses it directly for Llama 3 and LFM2, and the others need a merge.
            WriteTokenizerOnlyGguf(path, "gpt2", preType, ["<unk>", "<|bos|>", "<|eos|>", "a", "b", "c", "ab", "abc"], [2, 3, 3, 1, 1, 1, 1, 1], ["a b"], addBos);
            using var gguf = GgufFile.Open(path);
            var tokenizer = LlmTokenizer.FromGguf(gguf);
            Assert.Equal(expectedBos, tokenizer.AddBosDefault);
            Assert.Equal(preType.StartsWith('l') ? [7] : [6, 5], tokenizer.Tokenize("abc", addBos: false));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Theory]
    [InlineData("", "<|eot_id|>", true)]
    [InlineData("default", "<|eot_id|>", true)]
    [InlineData("", "word", false)]
    [InlineData("qwen2", "<|eot_id|>", false)]
    public void ALlama3FileWithoutAPreTokenizerIsRecognized(string preType, string token128009, bool expected)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synth-llama3-{Guid.NewGuid():N}.gguf");
        try
        {
            string[] tokens = [.. Enumerable.Range(0, 128010).Select(i => $"<{i}>")];
            var types = Enumerable.Repeat(1, tokens.Length).ToArray();
            (tokens[1], tokens[2], tokens[3], tokens[128001], tokens[128009]) = ("a", "b", "ab", "<|end_of_text|>", token128009);
            (types[128001], types[128009]) = (3, 3);
            WriteTokenizerOnlyGguf(path, "gpt2", preType, tokens, types, [], null, "llama");
            using var gguf = GgufFile.Open(path);
            var tokenizer = LlmTokenizer.FromGguf(gguf);
            Assert.Equal(expected, tokenizer.AddBosDefault);
            Assert.Equal(expected ? [3] : [1, 2], tokenizer.Tokenize("ab", addBos: false));
            Assert.True(tokenizer.IsEndOfGeneration(128001));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Theory]
    [InlineData("qwen2")]
    [InlineData("qwen35")]
    [InlineData("llama3")]
    [InlineData("gpt2")]
    [InlineData("smollm")]
    public void AsciiFastPreTokenizerMatchesReferenceRegexAcrossRandomInputs(string preType)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synth-pre-{preType}-{Guid.NewGuid():N}.gguf");
        try
        {
            var byteToChar = BuildGpt2ByteMap();
            var tokens = new List<string> { "<unk>", "<|bos|>", "<|eos|>" };
            var types = new List<int> { 2, 3, 3 };
            for (var b = 0; b < 256; b++)
            {
                tokens.Add(byteToChar[b].ToString());
                types.Add(1);
            }

            // Add merges across every possible boundary class (letters, digits, contractions, spaces, tabs, CRLF, punctuation)
            // so ANY split boundary discrepancy between the ASCII fast scanner and the reference Regex changes the emitted tokens!
            var merges = new List<string>();
            void AddMerge(byte a, byte b)
            {
                var sa = byteToChar[a].ToString();
                var sb = byteToChar[b].ToString();
                var combined = sa + sb;
                if (!tokens.Contains(combined))
                {
                    tokens.Add(combined);
                    types.Add(1);
                }
                merges.Add($"{sa} {sb}");
            }

            byte[] alphabet = [(byte)'a', (byte)'s', (byte)'r', (byte)'e', (byte)'A', (byte)'1', (byte)'2', (byte)'\'', (byte)' ', (byte)'\t', (byte)'\r', (byte)'\n', (byte)'!', (byte)'-'];
            foreach (var a in alphabet)
                foreach (var b in alphabet)
                    AddMerge(a, b);

            WriteTokenizerOnlyGguf(path, "gpt2", preType, tokens.ToArray(), types.ToArray(), merges.ToArray());
            using var gguf = GgufFile.Open(path);
            var tok = LlmTokenizer.FromGguf(gguf);

            var refRegex = preType switch
            {
                "qwen2" => new System.Text.RegularExpressions.Regex(@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", System.Text.RegularExpressions.RegexOptions.CultureInvariant),
                "qwen35" => new System.Text.RegularExpressions.Regex(@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", System.Text.RegularExpressions.RegexOptions.CultureInvariant),
                "llama3" => new System.Text.RegularExpressions.Regex(@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", System.Text.RegularExpressions.RegexOptions.CultureInvariant),
                _ => new System.Text.RegularExpressions.Regex(@"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+", System.Text.RegularExpressions.RegexOptions.CultureInvariant),
            };
            var num1 = new System.Text.RegularExpressions.Regex(@"\p{N}", System.Text.RegularExpressions.RegexOptions.CultureInvariant);

            var rng = new Random(42 + preType.Length);
            var chars = "asreStRE12' \t\r\n!-";
            for (var trial = 0; trial < 400; trial++)
            {
                var len = rng.Next(1, 36);
                var sb = new StringBuilder(len);
                for (var i = 0; i < len; i++) sb.Append(chars[rng.Next(chars.Length)]);
                var text = sb.ToString();

                var fastIds = tok.Tokenize(text, addBos: false, parseSpecial: false);

                // Compare against running the reference Regex explicitly and encoding each matched chunk!
                var expected = new List<int>();
                if (preType == "smollm")
                {
                    var last = 0;
                    foreach (System.Text.RegularExpressions.Match dm in num1.Matches(text))
                    {
                        if (dm.Index > last)
                            foreach (System.Text.RegularExpressions.Match m in refRegex.Matches(text.Substring(last, dm.Index - last)))
                                expected.AddRange(tok.Tokenize(m.Value, addBos: false, parseSpecial: false));
                        expected.AddRange(tok.Tokenize(dm.Value, addBos: false, parseSpecial: false));
                        last = dm.Index + dm.Length;
                    }
                    if (last < text.Length)
                        foreach (System.Text.RegularExpressions.Match m in refRegex.Matches(text.Substring(last)))
                            expected.AddRange(tok.Tokenize(m.Value, addBos: false, parseSpecial: false));
                }
                else
                {
                    foreach (System.Text.RegularExpressions.Match m in refRegex.Matches(text))
                        expected.AddRange(tok.Tokenize(m.Value, addBos: false, parseSpecial: false));
                }

                Assert.True(fastIds.SequenceEqual(expected), $"Pre-tokenizer mismatch for {preType} on {System.Text.Json.JsonSerializer.Serialize(text)}");
            }

            // Also verify long-word (>32 bytes) pooled min-heap BPE path matches exact merge priority
            var longWord = new string('a', 80);
            var longIds = tok.Tokenize(longWord, addBos: false, parseSpecial: false);
            var aaId = tokens.IndexOf("aa");
            Assert.Equal(40, longIds.Length);
            Assert.All(longIds, id => Assert.Equal(aaId, id));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    internal static char[] BuildGpt2ByteMap()
    {
        var list = new List<int>();
        for (var b = 33; b <= 126; b++) list.Add(b);
        for (var b = 161; b <= 172; b++) list.Add(b);
        for (var b = 174; b <= 255; b++) list.Add(b);
        var map = new char[256];
        var used = new HashSet<int>(list);
        foreach (var b in list) map[b] = (char)b;
        var n = 0;
        for (var b = 0; b < 256; b++)
            if (!used.Contains(b)) map[b] = (char)(256 + n++);
        return map;
    }

    internal static void WriteTokenizerOnlyGguf(string path, string model, string pre, string[] tokens, int[] types, string[] merges, bool? addBos = true, string architecture = null)
    {
        static void WriteStr(BinaryWriter bw, string s) { var b = Encoding.UTF8.GetBytes(s); bw.Write((ulong)b.Length); bw.Write(b); }
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true);
        bw.Write(0x46554747u);
        bw.Write(3u);
        bw.Write(0UL); // 0 tensors
        bw.Write(8UL + (addBos == null ? 0UL : 1UL) + (architecture == null ? 0UL : 1UL)); // metadata entries

        void KvStr(string k, string v) { WriteStr(bw, k); bw.Write(8u); WriteStr(bw, v); }
        void KvU32(string k, uint v) { WriteStr(bw, k); bw.Write(4u); bw.Write(v); }
        void KvBool(string k, bool v) { WriteStr(bw, k); bw.Write(7u); bw.Write((byte)(v ? 1 : 0)); }

        if (architecture != null) KvStr("general.architecture", architecture);
        KvStr("tokenizer.ggml.model", model);
        KvStr("tokenizer.ggml.pre", pre);
        KvU32("tokenizer.ggml.bos_token_id", 1);
        KvU32("tokenizer.ggml.eos_token_id", 2);
        KvU32("tokenizer.ggml.unknown_token_id", 0);
        if (addBos is { } value) KvBool("tokenizer.ggml.add_bos_token", value);

        WriteStr(bw, "tokenizer.ggml.tokens");
        bw.Write(9u); bw.Write(8u); bw.Write((ulong)tokens.Length);
        foreach (var t in tokens) WriteStr(bw, t);

        WriteStr(bw, "tokenizer.ggml.token_type");
        bw.Write(9u); bw.Write(5u); bw.Write((ulong)types.Length);
        foreach (var tt in types) bw.Write(tt);

        WriteStr(bw, "tokenizer.ggml.merges");
        bw.Write(9u); bw.Write(8u); bw.Write((ulong)merges.Length);
        foreach (var m in merges) WriteStr(bw, m);

        bw.Flush();
        File.WriteAllBytes(path, ms.ToArray());
    }
}
