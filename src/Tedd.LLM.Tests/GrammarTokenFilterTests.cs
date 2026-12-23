// Purpose: prove that the grammar token filter gives the results of a grammar test of each vocabulary token.
// Responsibilities: compare the accepted tokens, the top candidates and the greedy choice in the states along several JSON texts, for a vocabulary with unusual tokens.
using System.Text;
using Tedd.LLM.Gguf;
using Tedd.LLM.Grammar;
using Tedd.LLM.Tokenizer;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed class GrammarTokenFilterTests
{
    private const string Json = """
        root ::= object
        value ::= object | array | string | number | "true" | "false" | "null"
        object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws
        array ::= "[" ws (value ("," ws value)*)? "]" ws
        string ::= "\"" char* "\"" ws
        char ::= [^"\\\x00-\x1F\x7F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
        number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)? ws
        ws ::= [ \t\n\r]*
        """;

    private const string Fixed = """
        root ::= "{\"mood\":\"" ("calm" | "angry" | "café" | "日本") "\",\"n\":" [0-9]+ "}"
        """;

    private static LlmTokenizer CreateTokenizer()
    {
        var pieces = new List<byte[]>();
        for (var b = 0; b < 256; b++) pieces.Add([(byte)b]);
        foreach (var s in new[]
        {
            "{\"", "\":", "\": ", "\",", "\", \"", "\"}", "\"}\n", "\n\n", "\n  ", "    ", " \t\r\n", "],", "}]", "[]", "{}", ":[", ": {", "true", "false", "null", "tr", "nul", "nulls",
            "mood", "mo", "calm", "cal", "angry", "caf", "café", "日本", "日", "本\"", "é", "\\u00", "\\n", "-1", "1.5e", "10", "007", "12345678", "12345678\"", "12345678}", "name", " name", "  x",
            "\0\0", "a\0", "a\0b", "abcdefgh", "abcdefghi", "abcdefgh\0", "\"\"", "\"mood\"", "{\"mood\":\"", "e5", ".5"
        }) pieces.Add(Encoding.UTF8.GetBytes(s));
        pieces.Add([0xE6, 0x97]);       // The first 2 of the 3 bytes of a character
        pieces.Add([0xA5, (byte)'"']);  // The last byte of a character, then a quote
        pieces.Add([(byte)'"', 0xC3]);
        pieces.Add([0x80, 0x80]);
        var rng = new Random(5);
        const string alphabet = "{}[]:,\"\\ \n\ttrufalsen0123456789.-eE+abc";
        for (var i = 0; i < 3000; i++)
            pieces.Add(Enumerable.Range(0, rng.Next(2, 13)).Select(_ => (byte)alphabet[rng.Next(alphabet.Length)]).ToArray());

        return CreateTokenizer(pieces.OrderBy(_ => rng.Next()));
    }

    internal static LlmTokenizer CreateTokenizer(IEnumerable<byte[]> pieces)
    {
        var map = TokenizerAndGrammarTests.BuildGpt2ByteMap();
        var tokens = new List<string> { "<unk>", "<|bos|>", "<|eos|>", "<|im_end|>" };
        var types = new List<int> { 2, 3, 3, 3 };
        foreach (var p in pieces)
        {
            tokens.Add(string.Concat(p.Select(b => map[b])));
            types.Add(1);
        }
        var path = Path.Combine(AppContext.BaseDirectory, $"grammar-filter-{Guid.NewGuid():N}.gguf");
        try
        {
            TokenizerAndGrammarTests.WriteTokenizerOnlyGguf(path, "gpt2", "qwen2", tokens.ToArray(), types.ToArray(), []);
            using var gguf = GgufFile.Open(path);
            return LlmTokenizer.FromGguf(gguf);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static bool Accepts(LlmTokenizer tokenizer, GbnfState state, int id)
    {
        if (tokenizer.IsEndOfGeneration(id)) return state.CanTerminate;
        if (tokenizer.GetTokenType(id) is LlmTokenType.Control or LlmTokenType.Unused or LlmTokenType.Unknown) return false;
        var bytes = tokenizer.GetTokenBytes(id);
        return !bytes.IsEmpty && state.CanAcceptUtf8(bytes);
    }

    public static TheoryData<string, string> Texts() => new()
    {
        { Json, "{\"items\": [1, -2.5e+3, true, false, null, {\"nested\":\"café 日本 \\\"ok\\\" \\u00e9\"}],\n\t \"a\" : {} }" },
        { Json, "{}\n" },
        { Fixed, "{\"mood\":\"日本\",\"n\":420}" },
        { Fixed, "{\"mood\":\"angry\",\"n\":7}" }
    };

    [Theory]
    [MemberData(nameof(Texts))]
    public void ResultsAreEqualToATestOfEachToken(string gbnf, string text)
    {
        var tokenizer = CreateTokenizer();
        var state = GbnfGrammar.Parse(gbnf).CreateState();
        var filter = new GrammarTokenFilter(tokenizer, state);
        var vocab = tokenizer.VocabSize;
        var bytes = Encoding.UTF8.GetBytes(text);
        var rng = new Random(9);
        var logits = new float[vocab];
        var few = 0;
        // Each byte of the text gives one state. Some of them are in the middle of a character.
        for (var i = 0; i <= bytes.Length; i++)
        {
            var expected = Enumerable.Range(0, vocab).Where(id => Accepts(tokenizer, state, id)).ToArray();
            Assert.NotEmpty(expected);
            if (filter.TryGetAcceptedTokens(out var ids))
            {
                few++;
                Assert.Equal(expected, ids.ToArray().Order());
            }
            var all = new int[vocab];
            var count = state.EnumerateTokens(tokenizer.GrammarIndex, all);
            if (state.IsAligned) Assert.Equal(expected, all.Take(count).Order());
            else Assert.Equal(-1, count);
            if (state.IsAligned && expected.Length > 1)
                Assert.Equal(-1, state.EnumerateTokens(tokenizer.GrammarIndex, all.AsSpan(0, expected.Length - 1)));

            for (var t = 0; t < vocab; t++)
                logits[t] = rng.Next(20) switch { 0 => float.NaN, 1 => float.NegativeInfinity, 2 => 0f, 3 => -0f, 4 => 3f, _ => (float)(rng.NextDouble() * 20 - 10) };
            foreach (var clean in new[] { false, true })
            {
                if (clean) for (var t = 0; t < vocab; t++) if (float.IsNaN(logits[t])) logits[t] = -20f;
                var sorted = expected.Where(id => logits[id] > float.NegativeInfinity).OrderByDescending(id => logits[id] + 0f).ThenBy(id => id).ToArray();
                foreach (var top in new[] { 1, 40, 300, vocab })
                    Assert.Equal(sorted.Take(top), filter.TopCandidates(logits, top).ToArray().Select(c => c.Id));
            }
            if (i < bytes.Length) state.AcceptUtf8(bytes.AsSpan(i, 1));
        }
        Assert.True(few >= bytes.Length / 4, $"{few} of {bytes.Length + 1} states were enumerated");
        Assert.True(state.CanTerminate);
    }

    [Fact]
    public void GreedyChoiceIsTheBestAcceptedToken()
    {
        var tokenizer = CreateTokenizer();
        var rng = new Random(3);
        var logits = new float[tokenizer.VocabSize];
        foreach (var gbnf in new[] { Json, Fixed })
        {
            var grammar = GbnfGrammar.Parse(gbnf);
            for (var run = 0; run < 20; run++)
            {
                var sampler = new GreedyGrammarSampler(tokenizer, grammar);
                var state = grammar.CreateState();
                for (var step = 0; step < 30; step++)
                {
                    for (var t = 0; t < logits.Length; t++) logits[t] = (float)rng.NextDouble();
                    var accepted = Enumerable.Range(0, logits.Length).Where(id => Accepts(tokenizer, state, id)).ToArray();
                    if (accepted.Length == 0) break; // An incomplete character can lead to a state without a token.
                    var expected = accepted.MaxBy(id => logits[id]);
                    Assert.Equal(expected, sampler.Sample(logits));
                    if (tokenizer.IsEndOfGeneration(expected)) break;
                    state.AcceptUtf8(tokenizer.GetTokenBytes(expected));
                }
            }
        }
    }

    [Fact]
    public void SortDescendingHasTheOrderOfAComparisonSort()
    {
        var rng = new Random(1);
        foreach (var n in new[] { 0, 1, 511, 512, 5000, 70_001 })
        {
            var logits = Enumerable.Range(0, n).Select(_ => rng.Next(10) switch { 0 => float.NaN, 1 => float.NegativeInfinity, 2 => -0f, 3 => 0f, 4 => float.PositiveInfinity, 5 => 1e-42f, _ => (float)((rng.NextDouble() - 0.5) * Math.Pow(10, rng.Next(-5, 6))) }).ToArray();
            var actual = new TokenCandidate[n];
            var count = GrammarTokenFilter.SortDescending(logits, actual);
            var expected = Enumerable.Range(0, n).Where(i => logits[i] > float.NegativeInfinity).OrderByDescending(i => logits[i] + 0f).ThenBy(i => i).Select(i => new TokenCandidate(i, logits[i])).ToArray();
            Assert.Equal(expected, actual.Take(count));
        }
    }
}
