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
    }

    private static char[] BuildGpt2ByteMap()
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

    private static void WriteTokenizerOnlyGguf(string path, string model, string pre, string[] tokens, int[] types, string[] merges)
    {
        static void WriteStr(BinaryWriter bw, string s) { var b = Encoding.UTF8.GetBytes(s); bw.Write((ulong)b.Length); bw.Write(b); }
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true);
        bw.Write(0x46554747u);
        bw.Write(3u);
        bw.Write(0UL); // 0 tensors
        bw.Write(9UL); // 9 metadata entries

        void KvStr(string k, string v) { WriteStr(bw, k); bw.Write(8u); WriteStr(bw, v); }
        void KvU32(string k, uint v) { WriteStr(bw, k); bw.Write(4u); bw.Write(v); }
        void KvBool(string k, bool v) { WriteStr(bw, k); bw.Write(7u); bw.Write((byte)(v ? 1 : 0)); }

        KvStr("tokenizer.ggml.model", model);
        KvStr("tokenizer.ggml.pre", pre);
        KvU32("tokenizer.ggml.bos_token_id", 1);
        KvU32("tokenizer.ggml.eos_token_id", 2);
        KvU32("tokenizer.ggml.unknown_token_id", 0);
        KvBool("tokenizer.ggml.add_bos_token", true);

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
