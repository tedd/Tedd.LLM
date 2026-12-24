// Purpose: verify the tables that the tokenizer makes from the vocabulary of a model file.
// Responsibilities: the search of a token by its text, the bytes of each token and the merges, each against a simple reference.
// Design intent: the tables contain UTF-8 and no strings, thus the tests use texts of many lengths with characters of one to four bytes.
using System.Numerics;
using System.Text;
using Tedd.LLM.Gguf;
using Tedd.LLM.Tokenizer;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed class TokenizerTablesTests
{
    private const char HalfOfAPair = (char)0xD83D, Replacement = (char)0xFFFD;
    private const int EndOfText = 2; // In the files of the tests

    [Fact]
    public void ATokenIsFoundByItsTextAndByItsParts()
    {
        var rng = new Random(3);
        string[] alphabet = ["a", "b", " ", "é", "Ġ", "▁", "漢", "😀", ((char)0).ToString(), Replacement.ToString()];
        string[] texts = [.. Enumerable.Range(0, 20_000).Select(_ => string.Concat(Enumerable.Range(0, rng.Next(rng.Next(1, 24))).Select(_ => alphabet[rng.Next(alphabet.Length)]))), new('x', 3000)];
        var ids = new Dictionary<string, int>(StringComparer.Ordinal);
        for (var i = 0; i < texts.Length; i++) ids.TryAdd(texts[i], i); // The first of equal texts counts.
        Assert.InRange(ids.Count, 5000, texts.Length - 5000);

        var table = new TokenTable(Utf8Strings.From(texts));
        foreach (var text in texts.SelectMany(t => new[] { t, t + "a", t + "é" }))
        {
            var expected = ids.GetValueOrDefault(text, -1);
            Assert.Equal(expected, table.Find(text));
            var utf8 = Encoding.UTF8.GetBytes(text);
            Assert.Equal(expected, table.Find(utf8));
            for (var split = 0; split <= Math.Min(utf8.Length, 40); split++)
            {
                var (left, right, merged) = table.FindMerge(utf8.AsSpan(0, split), utf8.AsSpan(split));
                Assert.Equal((table.Find(utf8.AsSpan(0, split)), table.Find(utf8.AsSpan(split)), expected), (left, right, merged));
            }
        }
        Assert.True(table.Find(Replacement.ToString()) >= 0);
        Assert.Equal(-1, table.Find(HalfOfAPair.ToString()));
        Assert.Equal(-1, table.Find("a" + HalfOfAPair));
        Assert.Equal(-1, new TokenTable(Utf8Strings.Empty).Find("a"));
    }

    [Fact]
    public void TextsWithTheSameHashAreDifferentTokens()
    {
        // Two of some hundred thousand texts have the same checksum of 32 bits.
        var rng = new Random(1);
        var seen = new Dictionary<uint, string>();
        while (true)
        {
            var text = string.Create(9, rng, (chars, r) => { foreach (ref var c in chars) c = (char)r.Next('a', 'z' + 1); });
            var hash = uint.MaxValue;
            foreach (var c in text) hash = BitOperations.Crc32C(hash, (byte)c);
            if (seen.TryAdd(hash, text) || seen[hash] == text) continue;
            var table = new TokenTable(Utf8Strings.From([text, seen[hash], text]));
            Assert.Equal(0, table.Find(text));
            Assert.Equal(1, table.Find(seen[hash]));
            Assert.Equal(-1, new TokenTable(Utf8Strings.From([text])).Find(seen[hash]));
            return;
        }
    }

    private static T WithTokenizer<T>(string model, string[] tokens, LlmTokenType[] types, string[] merges, Func<LlmTokenizer, T> use)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"tables-{Guid.NewGuid():N}.gguf");
        try
        {
            TokenizerAndGrammarTests.WriteTokenizerOnlyGguf(path, model, "qwen2", tokens, [.. types.Select(t => (int)t)], merges);
            using var file = GgufFile.Open(path);
            return use(LlmTokenizer.FromGguf(file));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData("gpt2")]
    [InlineData("gemma4")]
    [InlineData("other")]
    public void EachTokenHasTheBytesOfItsText(string model)
    {
        var isGpt2 = model == "gpt2";
        (string Text, LlmTokenType Type, byte[] Bytes)[] tokens =
        [
            ("<unk>", LlmTokenType.Unknown, "<unk>"u8.ToArray()),
            ("<s>", LlmTokenType.Control, "<s>"u8.ToArray()),
            ("▁<é>", LlmTokenType.Control, "▁<é>"u8.ToArray()),
            ("<unused>", LlmTokenType.Unused, "<unused>"u8.ToArray()),
            ("", LlmTokenType.Normal, []),
            ("abc", LlmTokenType.Normal, "abc"u8.ToArray()),
            ("é", LlmTokenType.Normal, isGpt2 ? [0xE9] : "é"u8.ToArray()),
            ("ĠaĊ", LlmTokenType.Normal, isGpt2 ? " a\n"u8.ToArray() : "ĠaĊ"u8.ToArray()),
            ("▁▁a▁漢▁", LlmTokenType.Normal, model == "gemma4" ? "  a 漢 "u8.ToArray() : "▁▁a▁漢▁"u8.ToArray()),
            ("a😀b", LlmTokenType.UserDefined, "a😀b"u8.ToArray()),
            ("<0xE9>", LlmTokenType.Byte, [0xE9]),
            ("<0xZ9>", LlmTokenType.Byte, "<0xZ9>"u8.ToArray()),
            ("<0xE9>", LlmTokenType.Normal, "<0xE9>"u8.ToArray()),
        ];
        WithTokenizer(model, [.. tokens.Select(t => t.Text)], [.. tokens.Select(t => t.Type)], [], tokenizer =>
        {
            Assert.Equal(tokens.Length, tokenizer.VocabSize);
            for (var i = 0; i < tokens.Length; i++)
            {
                var (text, type, bytes) = tokens[i];
                var isSpecial = type is LlmTokenType.Unknown or LlmTokenType.Control or LlmTokenType.Unused;
                Assert.Equal(text, tokenizer.GetTokenText(i));
                Assert.Equal(bytes, tokenizer.GetTokenBytes(i, includeSpecial: true).ToArray());
                Assert.Equal(isSpecial ? [] : bytes, tokenizer.GetTokenBytes(i).ToArray());
                Assert.Equal(i == EndOfText ? 254 : isSpecial || bytes.Length == 0 ? 255 : Math.Min((byte)128, bytes[0]), tokenizer.SamplerFirstByte[i]);
                Assert.Equal(isSpecial ? 0 : Math.Min(2, bytes.Length), tokenizer.SamplerPieceLen[i]);
            }
            Assert.Equal("", tokenizer.GetTokenText(tokens.Length));
            Assert.Equal(0, tokenizer.GetTokenBytes(-1).Length);
            // The tokens in the order of their first byte, and then the end of the text
            Assert.Equal(Enumerable.Range(0, 129).SelectMany(b => Enumerable.Range(0, tokens.Length).Where(i => tokenizer.SamplerFirstByte[i] == b)).Append(EndOfText), tokenizer.SamplerBucketTokens);
            for (var b = 0; b <= 128; b++) Assert.Equal(tokenizer.SamplerFirstByte.Count(f => f == b), tokenizer.SamplerBucketOffsets[b + 1] - tokenizer.SamplerBucketOffsets[b]);
            Assert.Equal([tokens.Length - 5, tokens.Length - 4], tokenizer.SamplerBucketOffsets[129..]);
            return 0;
        });
    }

    [Fact]
    public void TheFirstTokenOfEqualTextsIsUsed()
    {
        // Tokens 3 to 8 occur twice. A token of two characters is before the token of its first one. The types of the last tokens are missing in the file.
        string[] tokens = ["<unk>", "<s>", "</s>", "a", "▁", "▁a", "<0xC3>", "é", "漢", "a", "▁", "▁a", "<0xA9>", "é", "漢", "<eos>", "<turn|>", "bc", "b", "<|im_end|>", "<|end|>", "<|eot_id|>"];
        LlmTokenType[] types = [LlmTokenType.Unknown, LlmTokenType.Control, LlmTokenType.Control, .. Enumerable.Repeat(LlmTokenType.Normal, 18)];
        types[6] = types[12] = LlmTokenType.Byte;
        types[19] = LlmTokenType.Control;
        types[20] = LlmTokenType.UserDefined;
        WithTokenizer("gemma4", tokens, types, ["▁ a"], tokenizer =>
        {
            Assert.Equal([3, 5, 4, 7, 8, 18, 6, 0], tokenizer.Tokenize("a a é漢bß", addBos: false, parseSpecial: false)); // The last character has the bytes C3 and 9F.
            Assert.Equal(LlmTokenType.Normal, tokenizer.GetTokenType(21));
            Assert.Equal([2, 15, 16, 19, 20], Enumerable.Range(0, tokens.Length).Where(tokenizer.IsEndOfGeneration));
            return 0;
        });
        WithTokenizer("gpt2", tokens, types, [], tokenizer =>
        {
            Assert.Equal([3, 0, 18], tokenizer.Tokenize("a~b", addBos: false, parseSpecial: false));
            Assert.Equal([2, 19, 20], Enumerable.Range(0, tokens.Length).Where(tokenizer.IsEndOfGeneration));
            return 0;
        });
    }

    [Fact]
    public void TheMergesAreAppliedInTheirOrder()
    {
        // Some results of a merge are not in the vocabulary, and some merges occur twice. Threads search the ids in blocks of 8192 merges.
        var rng = new Random(11);
        string[] letters = [.. "abcdefgh".Select(c => c.ToString())];
        string[] ends = ["x x", "x y", "y x", "y y", "y z", "z y", "z z"];
        List<string> tokens = ["<unk>", "<s>", "</s>", .. letters, "x", "y", "z", "xy", "yx", "yy", "yz", "zz"], symbols = [.. letters], merges = [];
        while (merges.Count < 20_000)
        {
            string left = symbols[rng.Next(Math.Min(symbols.Count, 400))], right = symbols[rng.Next(Math.Min(symbols.Count, 400))];
            merges.Add(left + " " + right);
            symbols.Add(left + right);
            if (rng.Next(5) != 0) tokens.Add(left + right);
        }
        foreach (var (position, merge) in new[] { 0, 8191, 8192, 16_383, 16_384, 20_000, 20_006 }.Zip(ends)) merges.Insert(position, merge);
        merges.InsertRange(10_000, ["ab", " a", "a ", "", " ", "a  b", " a b"]); // They have no effect.
        Dictionary<string, int> ids = new(StringComparer.Ordinal), ranks = new(StringComparer.Ordinal);
        for (var i = 0; i < tokens.Count; i++) ids.TryAdd(tokens[i], i);
        for (var i = 0; i < merges.Count; i++) ranks.TryAdd(merges[i], i);
        Assert.InRange(ranks.Count, 8200, merges.Count - 100);
        Assert.Contains(ranks.Keys, m => !ids.ContainsKey(m.Replace(" ", "")));

        var types = Enumerable.Range(0, tokens.Count).Select(i => i < 3 ? LlmTokenType.Control : LlmTokenType.Normal).ToArray();
        WithTokenizer("gpt2", [.. tokens], types, [.. merges], tokenizer =>
        {
            var isSplit = false;
            for (var n = 0; n < 2000 + ends.Length; n++)
            {
                var word = n >= 2000 ? ends[n - 2000].Replace(" ", "") : string.Concat(Enumerable.Range(0, rng.Next(1, n % 10 == 0 ? 90 : 33)).Select(_ => letters[rng.Next(letters.Length)]));
                var parts = Merge(word);
                isSplit |= parts.Exists(p => !ids.ContainsKey(p));
                var expected = parts.SelectMany(p => ids.TryGetValue(p, out var id) ? [id] : p.Select(c => ids[c.ToString()]));
                Assert.Equal(expected, tokenizer.Tokenize(word, addBos: false, parseSpecial: false));
            }
            Assert.True(isSplit);
            return 0;
        });

        List<string> Merge(string word)
        {
            List<string> parts = [.. word.Select(c => c.ToString())];
            while (true)
            {
                var best = -1;
                var bestRank = int.MaxValue;
                for (var i = 0; i < parts.Count - 1; i++)
                    if (ranks.TryGetValue(parts[i] + " " + parts[i + 1], out var rank) && rank < bestRank) (best, bestRank) = (i, rank);
                if (best < 0) return parts;
                parts[best] += parts[best + 1];
                parts.RemoveAt(best + 1);
            }
        }
    }
}
