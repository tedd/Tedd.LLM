// Purpose: prove that a grammar works with the sampler when a text or a token can be read in very many ways.
// Responsibilities: the accepted tokens and the texts of nested regular expressions, expressions and markup, the copy and the reset of such states, and the limits of the memory.
// Design intent: small scanners give the expected results, because the tests of tokens and the walk over the vocabulary use the same code.
using System.Text;
using Tedd.LLM.Grammar;
using Tedd.LLM.Tokenizer;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed class GrammarAmbiguityTests
{
    // At an open parenthesis, 16 combinations of alternatives can follow. So each level makes the number of stacks 16 times as large.
    private const string Regex = """
        root ::= regex
        regex ::= term "|" regex | term
        term ::= factor term | factor
        factor ::= base "*" | base "+" | base "?" | base
        base ::= [a-z] | "(" regex ")"
        """;

    // Here it is 27 times as large.
    private const string Comparison = """
        root ::= expr
        expr ::= sum "<" sum | sum ">" sum | sum
        sum ::= term "+" sum | term "-" sum | term
        term ::= factor "*" term | factor "/" term | factor
        factor ::= "(" expr ")" | [0-9]+ | [a-z]+
        """;

    private const string Markdown = """
        root ::= line+
        line ::= inline+ "\n"
        inline ::= bold | italic | code | [^*`\n]
        bold ::= "**" inline+ "**"
        italic ::= "*" inline+ "*"
        code ::= "`" [^`]+ "`"
        """;

    private static string Repeat(string text, int count) => string.Concat(Enumerable.Repeat(text, count));

    /// <summary>True when the text is the start of a text of the grammar. IsComplete: it can also end there.</summary>
    private static bool Scan(string grammar, string text, out bool isComplete) => grammar == Regex ? ScanRegex(text, out isComplete) : ScanComparison(text, out isComplete);

    private static bool ScanRegex(string text, out bool isComplete)
    {
        var depth = 0;
        var hasFactor = false;     // The present alternative is not empty.
        var canQuantify = false;
        isComplete = false;
        foreach (var c in text)
        {
            if (c == '(') (depth, hasFactor, canQuantify) = (depth + 1, false, false);
            else if (c is >= 'a' and <= 'z') hasFactor = canQuantify = true;
            else if (c is '*' or '+' or '?' && canQuantify) canQuantify = false;
            else if (c == '|' && hasFactor) hasFactor = canQuantify = false;
            else if (c == ')' && hasFactor && depth > 0) (depth, canQuantify) = (depth - 1, true);
            else return false;
        }
        isComplete = depth == 0 && hasFactor;
        return true;
    }

    private static bool ScanComparison(string text, out bool isComplete)
    {
        var last = '+';                           // The last character: an operator, a letter, a digit or a parenthesis
        var levels = new Stack<bool>([false]);    // For each open level: it has a comparison
        isComplete = false;
        foreach (var c in text)
        {
            var hasOperand = last == ')' || char.IsAsciiLetterOrDigit(last);
            var isValid = c switch
            {
                '(' => !hasOperand,
                ')' => hasOperand && levels.Count > 1,
                '<' or '>' => hasOperand && !levels.Peek(),
                '+' or '-' or '*' or '/' => hasOperand,
                _ when char.IsAsciiDigit(c) => !hasOperand || char.IsAsciiDigit(last),
                _ when char.IsAsciiLetterLower(c) => !hasOperand || char.IsAsciiLetterLower(last),
                _ => false
            };
            if (!isValid) return false;
            if (c == '(') levels.Push(false);
            if (c == ')') levels.Pop();
            if (c is '<' or '>') { levels.Pop(); levels.Push(true); }
            last = c;
        }
        isComplete = levels.Count == 1 && (last == ')' || char.IsAsciiLetterOrDigit(last));
        return true;
    }

    /// <summary>All texts with at most 3 characters of the grammars, and longer ones as in the vocabularies of models.</summary>
    private static LlmTokenizer CreateTokenizer()
    {
        const string characters = "ab1()*+|<-";
        var texts = new List<string> { "" };
        for (int start = 0, length = 0; length < 3; length++)
        {
            var end = texts.Count;
            for (; start < end; start++) texts.AddRange(characters.Select(c => texts[start] + c));
        }
        foreach (var count in new[] { 4, 5, 8, 16, 32 }) texts.AddRange([Repeat("(", count), Repeat("(", count) + "a", Repeat("(a+", count), Repeat("(b|", count), Repeat(")", count), "a" + Repeat(")*", count)]);
        texts.Add("é");
        return GrammarTokenFilterTests.CreateTokenizer(texts.Skip(1).Select(Encoding.UTF8.GetBytes));
    }

    [Theory]
    [InlineData(Regex, "", "findall(", "(a", "((", "((((a|b)*c+|(de)?f)*g", "((((((((a", "(((a)*b)|c)")]
    [InlineData(Comparison, "", "(a", "(((", "((((a+b)*c)-d)/2", "((((((((1<2)", "((1+2)*3)")]
    public void TheAcceptedTokensAreExact(string gbnf, params string[] texts)
    {
        var tokenizer = CreateTokenizer();
        var vocab = tokenizer.VocabSize;
        var grammar = GbnfGrammar.Parse(gbnf);
        var rng = new Random(7);
        var logits = new float[vocab];
        foreach (var text in texts.Append(Repeat("(", 300)))
        {
            var state = grammar.CreateState();
            state.AcceptUtf8(Encoding.UTF8.GetBytes(text));
            Assert.True(Scan(gbnf, text, out var isComplete));
            Assert.Equal(isComplete, state.CanTerminate);
            var expected = Enumerable.Range(0, vocab).Where(id => tokenizer.IsEndOfGeneration(id) ? isComplete
                : tokenizer.GetTokenType(id) == LlmTokenType.Normal && Scan(gbnf, text + Encoding.UTF8.GetString(tokenizer.GetTokenBytes(id)), out _)).ToArray();

            // The state, a copy of it, and the copy after the state has changed
            var copy = state.Clone();
            foreach (var current in new[] { state, copy })
            {
                var accepted = Enumerable.Range(0, vocab).Where(id => tokenizer.IsEndOfGeneration(id) ? current.CanTerminate
                    : tokenizer.GetTokenType(id) == LlmTokenType.Normal && current.CanAcceptUtf8(tokenizer.GetTokenBytes(id)));
                Assert.Equal(expected, accepted);
                var ids = new int[vocab];
                Assert.Equal(expected, ids.Take(current.EnumerateTokens(tokenizer.GrammarIndex, ids)).Order());

                // The usual numbers of candidates, and the complete vocabulary
                for (var i = 0; i < vocab; i++) logits[i] = (float)rng.NextDouble();
                var filter = new GrammarTokenFilter(tokenizer, current);
                foreach (var top in new[] { 1, 40, vocab })
                    Assert.Equal(expected.OrderByDescending(id => logits[id]).Take(top), filter.TopCandidates(logits, top).ToArray().Select(c => c.Id));
                state.AcceptUtf8("("u8);
            }
        }
    }

    [Fact]
    public void AGenerationCanChooseEachAcceptedToken()
    {
        var tokenizer = CreateTokenizer();
        var ends = Enumerable.Range(0, tokenizer.VocabSize).Where(tokenizer.IsEndOfGeneration).ToArray();
        var open = Assert.Single(tokenizer.Tokenize("(", addBos: false, parseSpecial: false));
        var rng = new Random(3);
        var logits = new float[tokenizer.VocabSize];
        foreach (var gbnf in new[] { Regex, Comparison })
        {
            var sampler = new GreedyGrammarSampler(tokenizer, GbnfGrammar.Parse(gbnf));
            var text = "";
            for (var step = 0; step < 200; step++)
            {
                for (var i = 0; i < logits.Length; i++) logits[i] = (float)rng.NextDouble();
                foreach (var end in ends) logits[end] = -1;
                if (step < 20) logits[open] = 2; // Many levels first
                text += Encoding.UTF8.GetString(tokenizer.GetTokenBytes(sampler.Sample(logits)));
                Assert.True(Scan(gbnf, text, out _), text);
            }
        }
    }

    [Fact]
    public void ALongTextWithNestedMarksIsAccepted()
    {
        // Each asterisk can open or close a part, or belong to a double asterisk.
        var state = GbnfGrammar.Parse(Markdown).CreateState();
        for (var line = 0; line < 3; line++)
        {
            foreach (var word in Repeat("Some **bold and *italic* text** with `code`, *one **two** three* ", 20).Split(' '))
            {
                var token = Encoding.UTF8.GetBytes(word + " ");
                Assert.True(state.CanAcceptUtf8(token));
                state.AcceptUtf8(token);
            }
            Assert.True(state.CanAcceptUtf8("****************"u8));
            Assert.False(state.CanAcceptUtf8("*\n"u8)); // An odd number of asterisks is never complete.
            Assert.False(state.CanTerminate);
            state.AcceptUtf8("end\n"u8);
            Assert.True(state.CanTerminate);
        }
        state.Reset();
        Assert.False(state.CanTerminate);
        Assert.False(state.CanAcceptUtf8("\n"u8));
        Assert.True(state.CanAcceptUtf8("*a*\n"u8));
    }
}
