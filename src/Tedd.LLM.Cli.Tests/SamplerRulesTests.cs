// Purpose: tests for the rules of the token sampler that do not depend on a model.
// Responsibilities: the window of the penalties, Mirostat 1 and 2, and the white space and the counts in the JSON grammars.
// Design intent: the expected numbers of Mirostat are calculated by hand from the formula in llama.cpp.
using System.Text;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Grammar;
using Tedd.LLM.Model;
using Tedd.LLM.Tokenizer;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

public sealed class SamplerRulesTests
{
    private static void WithTokenizer(Action<LlmTokenizer> test)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "tiny.gguf");
            TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(path);
            using var weights = LlmWeights.Load(path);
            test(weights.Tokenizer);
        }
        finally
        {
            TeddLlmCliTests.CleanupTempDir(dir);
        }
    }

    // The logits are 3.0, 2.8 and 2.6 for the tokens 10, 11 and 12. A penalty of 2 changes the order. Token 10 is 101 tokens back.
    [Theory]
    [InlineData(-1, 11, 12)]
    [InlineData(-2, 11, 12)]
    [InlineData(int.MaxValue, 11, 12)]
    [InlineData(101, 11, 10)] // Token 11 moves token 10 out of the window.
    [InlineData(100, 10, 11)]
    [InlineData(0, 10, 10)]
    public void ANegativePenaltyWindowIsTheCompleteContext(int repeatLastN, int first, int second) => WithTokenizer(tokenizer =>
    {
        var before = GC.GetAllocatedBytesForCurrentThread();
        var sampler = new TokenSampler(tokenizer, new SamplingParams { Temperature = 0f, RepeatPenalty = 2f, RepeatLastN = repeatLastN });
        sampler.SeedHistory([10, .. Enumerable.Repeat(20, 100)]);
        var logits = new float[32];
        (logits[10], logits[11], logits[12]) = (3f, 2.8f, 2.6f);
        Assert.Equal((first, second), (sampler.Sample(logits), sampler.Sample(logits)));
        Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 1 << 20);
    });

    private static TokenCandidate[] Zipf(float exponent, int count) => [.. Enumerable.Range(0, count).Select(i => new TokenCandidate(i, -exponent * MathF.Log(i + 1)))];

    // For the exponent 2 and 5 tokens, k is the root of 1.25 * 2^mu.
    [Theory]
    [InlineData(1f, 1)]
    [InlineData(1.5f, 1)]
    [InlineData(2f, 2)]
    [InlineData(3f, 3)]
    [InlineData(4f, 4)]
    [InlineData(10f, 5)]
    [InlineData(200f, 5)]
    public void Mirostat1KeepsTheNumberOfTokensOfZipfsLaw(float mu, int expected)
    {
        Assert.Equal(expected, TokenSampler.MirostatTopK(Zipf(2f, 5), 1f, mu, 5));
        Assert.Equal(expected, TokenSampler.MirostatTopK(Zipf(1f, 5), 0.5f, mu, 5));
    }

    [Fact]
    public void Mirostat1UsesTheBest100TokensAndTheCompleteVocabulary()
    {
        TokenCandidate[] Cut(int count) => [.. Zipf(2f, 200).Select((c, i) => i < count ? c : new TokenCandidate(i, -60f))];
        Assert.Equal(8, TokenSampler.MirostatTopK(Cut(100), 1f, 6.2f, 200));
        Assert.Equal(6, TokenSampler.MirostatTopK(Cut(99), 1f, 6.2f, 200));
        Assert.Equal(1, TokenSampler.MirostatTopK(Zipf(1.2f, 5), 1f, 3f, 32000));
        Assert.Equal(4, TokenSampler.MirostatTopK(Zipf(1.2f, 5), 1f, 3f, 5));
        Assert.Equal(1, TokenSampler.MirostatTopK(Zipf(1f, 1), 1f, 3f, 5));
    }

    // mu starts at 1. While only one token is possible, its surprise is 0, thus mu grows by 0.5 for each token. At the third token, k is 2.2.
    [Fact]
    public void Mirostat1ChangesTheNumberOfTokens() => WithTokenizer(tokenizer =>
    {
        var logits = Zipf(2f, 5).Select(c => c.Logit).ToArray();
        var others = 0;
        for (var seed = 1; seed <= 1000; seed++)
        {
            var sampler = new TokenSampler(tokenizer, new SamplingParams { Mirostat = 1, Temperature = 1f, MirostatTau = 0.5f, MirostatEta = 1f, RepeatPenalty = 1f, Seed = seed });
            Assert.Equal((0, 0), (sampler.Sample(logits), sampler.Sample(logits)));
            var third = sampler.Sample(logits);
            Assert.InRange(third, 0, 1);
            if (third == 0) continue;
            others++;
            Assert.Equal(0, sampler.Sample(logits)); // The surprise made mu small again.
        }
        Assert.InRange(others, 150, 250); // The probability is 0.2.
    });

    // The grammar forces four letters. They have no surprise, thus mu grows from 1 to 3, and more than one letter is then possible.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void AForcedTokenChangesMirostat(int version) => WithTokenizer(tokenizer =>
    {
        var logits = Enumerable.Repeat(-60f, 32).ToArray();
        foreach (var c in Zipf(2f, 24)) logits[6 + c.Id] = c.Logit;
        var fifth = new HashSet<int>();
        for (var seed = 1; seed <= 50; seed++)
        {
            var sampler = new TokenSampler(tokenizer, new SamplingParams
            {
                GrammarText = "root ::= \"cccc\" [c-z]", Mirostat = version, Temperature = 1f, MirostatTau = 0.5f, MirostatEta = 1f, RepeatPenalty = 1f, Seed = seed
            });
            for (var i = 0; i < 4; i++) Assert.Equal(6, sampler.Sample(logits));
            fifth.Add(sampler.Sample(logits));
        }
        Assert.Equal([6, 7], fifth.Order());
    });

    [Fact]
    public void MirostatHasThreeValues() => WithTokenizer(tokenizer =>
    {
        int[] Tokens(int mirostat, float temperature)
        {
            var sampler = new TokenSampler(tokenizer, new SamplingParams { Mirostat = mirostat, MirostatTau = 1.5f, Temperature = temperature, Seed = 5 });
            return [.. Enumerable.Range(0, 30).Select(_ => sampler.Sample(Zipf(1f, 32).Select(c => c.Logit).ToArray()))];
        }
        Assert.Equal(Tokens(2, 1f), Tokens(3, 1f));
        Assert.NotEqual(Tokens(2, 1f), Tokens(1, 1f));
        Assert.Equal(Tokens(0, 1f), Tokens(-1, 1f));
    });

    [Fact]
    public void AJsonGrammarLimitsWhiteSpaceAndDigits()
    {
        bool Accepts(SamplingParams sampling, string text)
        {
            var state = sampling.CompileGrammar().CreateState();
            var bytes = Encoding.UTF8.GetBytes(text);
            if (!state.CanAcceptUtf8(bytes)) return false;
            state.AcceptUtf8(bytes);
            return state.CanTerminate;
        }

        var blanks = new string(' ', 20);
        SamplingParams schema = new() { JsonSchemaText = """{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"array"}},"required":["a","b"]}""" };
        foreach (var sampling in new[] { schema, new SamplingParams { JsonFormat = true } })
        {
            string Text(string space, string number = "1.5") => $"{{{space}\"a\":{space}{number}{space},{space}\"b\":{space}[{space}1{space},{space}2{space}]{space}}}{space}";
            foreach (var space in new[] { "", " ", "\n", "\n\n", "\n" + blanks, "\n\n\t\t" }) Assert.True(Accepts(sampling, Text(space)), $"'{space}'");
            foreach (var space in new[] { "  ", "\n\n\n", "\n " + blanks, "\t", " \n", "\r" }) Assert.False(Accepts(sampling, Text(space)), $"'{space}'");
            Assert.True(Accepts(sampling, Text("", "0.1234567890123456")));
            Assert.False(Accepts(sampling, Text("", "0.12345678901234567")));
        }
    }

    [Theory]
    [InlineData("2", "3")]
    [InlineData("2.0", "3e0")]
    public void AWholeNumberIsACount(string min, string max)
    {
        var grammar = JsonSchemaToGbnf.Convert($$"""{"type":"array","items":{"type":"boolean"},"minItems":{{min}},"maxItems":{{max}}}""");
        Assert.Equal(JsonSchemaToGbnf.Convert("""{"type":"array","items":{"type":"boolean"},"minItems":2,"maxItems":3}"""), grammar);
    }

    [Theory]
    [InlineData("2001")]
    [InlineData("2147483647")]
    [InlineData("9007199254740991")]
    [InlineData("1e300")]
    public void ALargeMaximumIsNoLimit(string max)
    {
        string Convert(string counts) => JsonSchemaToGbnf.Convert($$"""{"type":"array","items":{"type":"boolean"}{{counts}}}""");
        Assert.Equal(Convert(""), Convert($",\"maxItems\":{max}"));
        Assert.Equal(Convert(",\"minItems\":2"), Convert($",\"minItems\":2,\"maxItems\":{max}"));
        Assert.Contains("minItems", Assert.Throws<ArgumentException>(() => Convert($",\"minItems\":{max}")).Message);
    }

    [Theory]
    [InlineData("1.5")]
    [InlineData("-1")]
    [InlineData("\"2\"")]
    [InlineData("-1e300")]
    public void AnotherCountIsAnError(string count) => Assert.Contains("maxItems", Assert.Throws<ArgumentException>(() => JsonSchemaToGbnf.Convert($$"""{"type":"array","maxItems":{{count}}}""")).Message);
}
