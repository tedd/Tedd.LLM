// Purpose: prove that the expansion of GBNF rules ends for each grammar, and that it accepts the correct texts.
// Responsibilities: left recursion, items that can be empty, deep nesting, long texts, large repetitions, and grammars that need too much memory.
// Design intent: the lists of small grammars have the same results in llama.cpp, except where a comment says that its expansion does not end.
using System.Text;
using Tedd.LLM.Grammar;
using Tedd.LLM.Tokenizer;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed class GrammarRecursionTests
{
    private const string Json = """
        root   ::= object | array
        value  ::= object | array | string | number | ("true" | "false" | "null") ws
        object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
        array  ::= "[" ws ( value ("," ws value)* )? "]" ws
        string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt/] | "u" [0-9a-fA-F]{4}) )* "\"" ws
        number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9]{1,3})? ws
        ws     ::= [ \t\n\r]*
        """;

    // The characters of usual text without the letter b. This class has 34 elements.
    private const string Text = "[ac-zA-Z0-9 .,;:!?'\"()/@#$%&*+=_<>|~^-]";

    /// <summary>Accept the text one character at a time. A test of the complete text as one token must give the same result.</summary>
    private static bool Accepts(GbnfGrammar grammar, string text)
    {
        var bytes = Encoding.UTF8.GetBytes(text);
        var state = grammar.CreateState();
        var accepted = 0;
        while (accepted < bytes.Length && state.CanAcceptUtf8(bytes.AsSpan(accepted, 1)))
            state.AcceptUtf8(bytes.AsSpan(accepted++, 1));
        Assert.Equal(accepted == bytes.Length, grammar.CreateState().CanAcceptUtf8(bytes));
        return accepted == bytes.Length && state.CanTerminate;
    }

    private static string Repeat(string text, int count) => string.Concat(Enumerable.Repeat(text, count));

    [Theory]
    [InlineData("root ::= root", "root")]
    [InlineData("root ::= root \"x\" | \"y\"", "root")]
    [InlineData("root ::= \"y\" | root \"x\"", "root")]
    [InlineData("root ::= \"a\" x\nx ::= \"b\" | y \"c\"\ny ::= \"d\" | x", "x")]
    [InlineData("root ::= \"x\" | a\na ::= b\nb ::= a | \"y\"", "a")]
    [InlineData("root ::= e root \"x\" | \"y\"\ne ::= \"b\" | \"\"", "root")]
    [InlineData("root ::= \"a\"\nunused ::= \"y\" | unused \"x\"", "unused")]
    // A repeated item with an empty alternative
    [InlineData("root ::= (\"b\" | \"\")*", "root")]
    [InlineData("root ::= (\"b\" | \"\")+", "root")]
    [InlineData("root ::= (\"b\" | \"\"){2,}", "root")]
    [InlineData("root ::= (\"b\" | \"\"){0,2001}", "root")]
    [InlineData("root ::= \"a\" list\nlist ::= e*\ne ::= \"b\" | \"\"", "list")]
    [InlineData("root ::= \"\"*", "root")]
    // The first item can be empty only through another rule. llama.cpp accepts these grammars, and then its expansion does not end.
    [InlineData("root ::= e root \"x\" | \"y\"\ne ::= \"b\"?", "root")]
    [InlineData("root ::= \"a\" x\nx ::= ws x ws | \"b\"\nws ::= [ ]*", "x")]
    [InlineData("root ::= \"a\" x\nx ::= ws y \"c\" | \"b\"\ny ::= ws x | \"d\"\nws ::= [ ]*", "x")]
    public void LeftRecursionIsRejected(string gbnf, string rule)
    {
        var error = Assert.Throws<FormatException>(() => GbnfGrammar.Parse(gbnf));
        Assert.Contains($"left recursion in rule '{rule}'", error.Message);
    }

    [Theory]
    [InlineData("root ::= (\"b\"?)*", ",b,bbbb", "a,ba")]
    [InlineData("root ::= \"a\" (\"b\"?)*", "a,ab,abbb", ",b,aa")]
    [InlineData("root ::= (\"b\"?)+", ",b,bbbb", "a,ba")]
    [InlineData("root ::= (\"b\"?){2,}", ",b,bbbb", "a,ba")]
    [InlineData("root ::= (\"b\"*)* \"c\"", "c,bbc", ",b,cb")]
    [InlineData("root ::= ((\"b\"?)?)?", ",b", "bb")]
    [InlineData("root ::= (\"b\"?){0,3}", ",b,bbb", "bbbb")]
    [InlineData("root ::= (\"b\" | \"\"){0,3}", ",b,bbb", "bbbb")]
    [InlineData("root ::= (\"b\" | \"\"){3} \"c\"", "c,bbbc", "b,bbbbc")]
    [InlineData("root ::= ws* \"a\" ws+\nws ::= [ ]*", "a,  a, a  ", ", ,aa")]
    [InlineData("root ::= e root | \"y\"\ne ::= \"b\"?", "y,bby", ",b,yb")]
    [InlineData("root ::= a\na ::= ws c\nc ::= ws a | \"b\"\nws ::= [ ]*", "b,  b", ", ,bb")]
    // Right recursion
    [InlineData("root ::= \"b\" root | \"b\"", "b,bbbb", ",ba")]
    [InlineData("root ::= \"b\" root | \"\"", ",b,bbbb", "a")]
    [InlineData("root ::= (\"b\" | \"\") (\"c\" root | \"\")", ",b,c,bcb,cc", "bb")]
    // An unused rule that llama.cpp cannot expand has no effect.
    [InlineData("root ::= \"a\"\nunused ::= e unused \"x\" | \"y\"\ne ::= \"b\"?", "a", ",b")]
    public void ItemsThatCanBeEmptyAreAccepted(string gbnf, string accepted, string rejected)
    {
        var grammar = GbnfGrammar.Parse(gbnf);
        Assert.All(accepted.Split(','), text => Assert.True(Accepts(grammar, text), text));
        Assert.All(rejected.Split(','), text => Assert.False(Accepts(grammar, text), text));
    }

    [Fact]
    public void AnEmptyAlternativeOfTheRootEndsTheText()
    {
        Assert.True(Accepts(GbnfGrammar.Parse("root ::= \"b\" root |"), ""));
        Assert.True(Accepts(GbnfGrammar.Parse("root ::= | \"b\""), ""));
        Assert.True(Accepts(GbnfGrammar.Parse("root ::= \"\""), ""));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(300)]
    public void NestingHasNoLimit(int depth)
    {
        var json = GbnfGrammar.Parse(Json);
        var arrays = Repeat("[", depth) + "1" + Repeat("]", depth);
        var objects = Repeat("{\"a\": [1, {}, ", depth) + "{}" + Repeat("]}", depth);
        Assert.True(Accepts(json, arrays));
        Assert.False(Accepts(json, arrays + "]"));
        Assert.False(Accepts(json, arrays[..^1]));
        Assert.True(Accepts(json, objects));
        Assert.False(Accepts(json, objects[..^1] + "]"));

        var sum = GbnfGrammar.Parse("root ::= term (\"+\" term)*\nterm ::= [0-9]+ | \"(\" root \")\"");
        var terms = Repeat("(1+", depth) + "2" + Repeat(")", depth);
        Assert.True(Accepts(sum, terms));
        Assert.False(Accepts(sum, terms + ")"));
        Assert.False(Accepts(sum, terms[..^1]));

        // The repeated item contains the next level.
        var expression = GbnfGrammar.Parse("root ::= [a-z0-9]+ | \"(\" ws (root ws)+ \")\"\nws ::= [ ]*");
        var list = GbnfGrammar.Parse("root ::= \"[\" item+ \"]\"\nitem ::= [0-9] | root");
        foreach (var (grammar, text) in new[]
        {
            (expression, Repeat("(", depth) + "a" + Repeat(")", depth)),
            (expression, Repeat("(if x (f 1) ", depth) + "y" + Repeat(" z)", depth)),
            (list, Repeat("[", depth) + "1" + Repeat("]", depth)),
            (list, Repeat("[1[2]", depth) + "3" + Repeat("4]", depth))
        })
        {
            Assert.True(Accepts(grammar, text), text);
            Assert.False(Accepts(grammar, text + text[^1]));
            Assert.False(Accepts(grammar, text[..^1]));
        }
        Assert.False(Accepts(expression, Repeat("(", depth) + Repeat(")", depth)));
        Assert.False(Accepts(list, Repeat("[", depth) + Repeat("]", depth)));

        // Each open parenthesis can also be a usual character, so there are many ways to read the text.
        var markup = GbnfGrammar.Parse("root ::= (\"(\" root \")\" | [^)])+");
        Assert.True(Accepts(markup, Repeat("(", depth) + "a" + Repeat(")", depth)));
        Assert.True(Accepts(markup, Repeat("(", depth) + "a"));
        Assert.False(Accepts(markup, Repeat("(", depth) + "a" + Repeat(")", depth + 1)));
    }

    [Theory]
    [InlineData("root ::= \"a\"{0,3000} \"b\"", 0, 3000)]
    [InlineData("root ::= \"a\"{100,5000} \"b\"", 100, 5000)]
    [InlineData("root ::= \"a\"{5000} \"b\"", 5000, 5000)]
    [InlineData("root ::= (\"a\"?){0,300} \"b\"", 0, 300)]
    [InlineData("root ::= \"a\"{100000} \"b\"", 100_000, 100_000)]
    [InlineData("root ::= (((\"a\"{10}){10}){10}){10} \"b\"", 10_000, 10_000)]
    [InlineData("root ::= (\"a\" \"c\"?){0,3000} \"b\"", 0, 3000)]
    [InlineData("root ::= item{2500,3000} \"b\"\nitem ::= \"c\"* \"a\"", 2500, 3000)]
    [InlineData("root ::= (\"a\"?){0,2000} \"b\"", 0, 2000)]
    [InlineData("root ::= " + Text + "{1,2000} \"b\"", 1, 2000)]
    [InlineData("root ::= " + Text + "{2000} \"b\"", 2000, 2000)]
    public void RepetitionsAreExact(string gbnf, int min, int max)
    {
        var grammar = GbnfGrammar.Parse(gbnf);
        Assert.True(Accepts(grammar, Repeat("a", min) + "b"));
        Assert.True(Accepts(grammar, Repeat("a", max) + "b"));
        Assert.False(Accepts(grammar, Repeat("a", max + 1) + "b"));
        if (min > 0) Assert.False(Accepts(grammar, Repeat("a", min - 1) + "b"));
    }

    [Fact]
    public void ManyRepetitionsAreExact()
    {
        static string Texts(int count, int last) => Repeat(Repeat("a", count) + "b", 39) + Repeat("a", last) + "b";

        // The large limit at the start must not take the space of the others.
        var limited = GbnfGrammar.Parse("root ::= \"a\"{0,60000} \"c\" " + Repeat(Text + "{1,1000} \"b\" ", 40));
        Assert.True(Accepts(limited, "c" + Texts(1000, 1000)));
        Assert.False(Accepts(limited, "c" + Texts(1000, 1001)));
        Assert.False(Accepts(limited, "c" + Texts(1, 0)));

        var required = GbnfGrammar.Parse("root ::= " + Repeat(Text + "{2000,} \"b\" ", 40));
        Assert.True(Accepts(required, Texts(2000, 2001)));
        Assert.False(Accepts(required, Texts(2000, 1999)));
    }

    [Fact]
    public void AStateWithManyStacksDoesNotChangeLaterStates()
    {
        // Each turn goes from 301 stacks to one stack and back.
        var grammar = GbnfGrammar.Parse("root ::= ((\"a\"?){0,300} \"b\" \"c\")*");
        foreach (var count in new[] { 0, 1, 300 })
        {
            var turns = Repeat(Repeat("a", count) + "bc", 4);
            Assert.True(Accepts(grammar, turns));
            Assert.False(Accepts(grammar, turns + "bb"));
            Assert.False(Accepts(grammar, turns + Repeat("a", 301) + "bc"));
        }
    }

    [Fact]
    public void AVeryLargeUpperLimitIsNoLimit()
    {
        foreach (var max in new[] { "2147483647", "99999999999" })
        {
            var grammar = GbnfGrammar.Parse($"root ::= \"a\"{{2,{max}}} \"b\"");
            Assert.False(Accepts(grammar, "ab"));
            Assert.True(Accepts(grammar, "aab"));
            Assert.True(Accepts(grammar, Repeat("a", 3000) + "b"));
        }
    }

    [Theory]
    [InlineData("(\"a\"?){0,2001}", 2001)]
    [InlineData("(\"a\"?){3,60000}", 60_000)]
    [InlineData("item{0,3000}", 3000)]
    [InlineData("(item{0,3000}){0,3000}", 9000)]
    [InlineData("(\"a\"?){2}{0,3000}", 6000)]
    [InlineData("(\"a\"?){1,2}{0,3000}", 6000)]
    // A minimum has no effect, because each copy can be empty.
    [InlineData("(\"a\"?){2001}", 2001)]
    [InlineData("(\"a\"?){2001,}", 2001)]
    [InlineData("(\"a\"?){100000}", 100_000)]
    public void MoreThan2000CopiesOfAnItemThatCanBeEmptyAreNoLimit(string sequence, int copies)
    {
        var grammar = GbnfGrammar.Parse("root ::= " + sequence + " \"b\"\nitem ::= \"a\"*");
        // With exact copies, a state would have a stack for each of them.
        var before = GC.GetAllocatedBytesForCurrentThread();
        grammar.CreateState();
        Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 16 << 10);
        Assert.True(Accepts(grammar, "b"));
        Assert.True(Accepts(grammar, "ab"));
        Assert.True(Accepts(grammar, Repeat("a", copies + 1) + "b"));
        Assert.False(Accepts(grammar, "aba"));
    }

    [Theory]
    [InlineData("\"a\"{2000000000}")]
    [InlineData("\"a\"{99999999999,}")]
    [InlineData("\"\"{2000000000}")]
    [InlineData("\"a\"{600000} \"b\"{600000}")]
    public void TooManyRequiredCopiesAreRejected(string sequence) =>
        Assert.Contains("too large", Assert.Throws<FormatException>(() => GbnfGrammar.Parse("root ::= " + sequence)).Message);

    [Fact]
    public void AnUpperLimitUpTo2000IsNotDroppedWithoutAMessage() =>
        Assert.Contains("too large", Assert.Throws<FormatException>(() => GbnfGrammar.Parse("root ::= " + Repeat("\"a\"{0,2000} \"b\" ", 70))).Message);

    [Fact]
    public void TheMemoryForRepetitionsIsLimited()
    {
        // A long item with many copies, and the largest numbers of copies.
        foreach (var sequence in new[] { "\"" + Repeat("a", 20_000) + "\"{0,2000}", Repeat(Text + "{0,2000} \"b\" ", 65), "\"a\"{1048576}" })
        {
            var before = GC.GetAllocatedBytesForCurrentThread();
            GbnfGrammar.Parse("root ::= " + sequence);
            Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 200L << 20);
        }
    }

    [Fact]
    public void GroupsThatAreNestedTooDeepAreRejected()
    {
        static string Nested(int depth) => "root ::= " + Repeat("(", depth) + "\"a\"" + Repeat(")", depth);
        Assert.True(Accepts(GbnfGrammar.Parse(Nested(256) + " (\"b\")"), "ab"));
        Assert.Contains("nested", Assert.Throws<FormatException>(() => GbnfGrammar.Parse(Nested(257))).Message);
        Assert.Throws<FormatException>(() => GbnfGrammar.Parse(Nested(100_000)));
    }

    [Fact]
    public void ALongChainOfRulesIsAccepted()
    {
        const int count = 20_000;
        var rules = Enumerable.Range(0, count).Select(i => $"r{i} ::= {(i + 1 < count ? $"r{i + 1}" : "\"x\"?")}").Append("root ::= r0 \"y\"").ToArray();
        Assert.True(Accepts(GbnfGrammar.Parse(string.Join('\n', rules)), "xy"));
        Assert.True(Accepts(GbnfGrammar.Parse(string.Join('\n', Enumerable.Reverse(rules))), "y"));
    }

    [Theory]
    [InlineData("root ::= (word ws)*\nword ::= [a-z]+\nws ::= [ ]*", "", "words in a line ")]
    [InlineData(Json, "{\"a\":\"", "a long string, ")]
    [InlineData(Json, "[", "{\"a\":[1,2]}, ")]
    public void ALongTextNeedsNoMoreMemoryThanAShortOne(string gbnf, string start, string part)
    {
        var state = GbnfGrammar.Parse(gbnf).CreateState();
        var bytes = Encoding.UTF8.GetBytes(part);
        void AcceptParts(int count)
        {
            for (var i = 0; i < count * bytes.Length; i++)
            {
                var next = bytes.AsSpan(i % bytes.Length, 1);
                if (!state.CanAcceptUtf8(next)) Assert.Fail($"Character {i} is not accepted.");
                state.AcceptUtf8(next);
            }
        }

        state.AcceptUtf8(Encoding.UTF8.GetBytes(start));
        AcceptParts(3);
        // A garbage collection during the measurement adds the unused memory of the thread. Memory that the text needs would be there each time.
        var least = long.MaxValue;
        for (var attempt = 0; attempt < 5 && least > 0; attempt++)
        {
            var before = GC.GetAllocatedBytesForCurrentThread();
            AcceptParts(1000);
            least = Math.Min(least, GC.GetAllocatedBytesForCurrentThread() - before);
        }
        Assert.Equal(0, least);
    }

    [Fact]
    public void AnExponentialNumberOfStacksIsAccepted()
    {
        // Each rule has two references to the next one, thus the root has 2^40 stacks.
        var rules = Enumerable.Range(0, 40).Select(i => $"{(i == 0 ? "root" : $"r{i}")} ::= r{i + 1} \"1\" | r{i + 1} \"2\"").Append("r40 ::= \"x\"");
        var digits = GbnfGrammar.Parse(string.Join('\n', rules));
        Assert.True(Accepts(digits, "x" + Repeat("12", 20)));
        Assert.False(Accepts(digits, "x" + Repeat("12", 20) + "1"));
        Assert.False(Accepts(digits, "x" + Repeat("12", 19) + "1"));

        // Each letter a makes the number of stacks twice as large.
        var nested = GbnfGrammar.Parse("root ::= \"a\" root \"x\" | \"a\" root \"y\" | \"z\"");
        foreach (var count in new[] { 2, 60, 1000 })
        {
            var text = Repeat("a", count) + "z" + Repeat("xy", count / 2);
            Assert.True(Accepts(nested, text));
            Assert.False(Accepts(nested, text + "x"));
            Assert.False(Accepts(nested, text[..^1]));
        }
        var state = nested.CreateState();
        state.AcceptUtf8(Encoding.UTF8.GetBytes(Repeat("a", 60)));
        state.Reset();
        state.AcceptUtf8("aazxy"u8);
        Assert.True(state.CanTerminate);
    }

    [Fact]
    public void AGrammarThatNeedsTooMuchMemoryIsRejected()
    {
        // A text can continue in each of the 130000 copies, because all of them can be empty. Behind them, each of the nine rules continues in another way.
        var copies = "\ncopies ::= " + string.Join(" | ", Enumerable.Repeat("(\"a\"?){0,2000}", 65));
        var root = "root ::= " + string.Join(" | ", Enumerable.Range(1, 9).Select(i => $"r{i} \"{i}\"")) + string.Concat(Enumerable.Range(1, 9).Select(i => $"\nr{i} ::= copies"));
        Assert.Contains("too much memory", Assert.Throws<FormatException>(() => GbnfGrammar.Parse(root + copies)).Message);

        // Each letter a can open a level, and each level continues in another way. A test does not fail: only the choice of a token can end a text.
        var state = GbnfGrammar.Parse("root ::= \"a\" root \"1\" | copies \"1\"" + copies).CreateState();
        var letters = Encoding.UTF8.GetBytes(Repeat("a", 60));
        Assert.True(state.CanAcceptUtf8(letters));
        Assert.False(state.CanAcceptUtf8("2a"u8));
        Assert.Contains("too much memory", Assert.Throws<FormatException>(() => state.AcceptUtf8(letters)).Message);
        state.Reset();
        state.AcceptUtf8("a11"u8);
        Assert.True(state.CanTerminate);

        // The same position after many different empty items is one stack.
        var empty = GbnfGrammar.Parse("root ::= " + Repeat("e ", 60) + "\"x\"\ne ::= p | q\np ::= \"a\"?\nq ::= \"b\"?");
        Assert.True(Accepts(empty, "x"));
        Assert.True(Accepts(empty, Repeat("ab", 30) + "x"));
        Assert.False(Accepts(empty, Repeat("ab", 30) + "ax"));
    }

    /// <summary>The index of tokens that are sorted by their first byte.</summary>
    private static GrammarTokenIndex CreateIndex(byte[][] pieces) => new(
        new TokenPieces([.. pieces.SelectMany(p => p)], [.. pieces.Select((_, i) => pieces.Take(i).Sum(p => p.Length))], [.. pieces.Select(p => p.Length)]),
        Enumerable.Range(0, 131).Select(b => pieces.Count(p => p[0] < b)).ToArray(), Enumerable.Range(0, pieces.Length).ToArray());

    [Fact]
    public void TheTokenIndexLimitsTheMemoryOfLargeStates()
    {
        // Each state in the exact copies has 60000 stacks, and each length of the letter a leads to another state. The other repetition has no limit.
        var pieces = Enumerable.Range(1, 60).Select(length => Encoding.UTF8.GetBytes(Repeat("a", length))).Append("b"u8.ToArray()).Append("c"u8.ToArray()).ToArray();
        var index = CreateIndex(pieces);
        foreach (var copies in new[] { Repeat("(\"a\"?){0,2000} ", 30), "(\"a\"?){0,60000} " })
        {
            var state = GbnfGrammar.Parse("root ::= " + copies + "\"b\" [bc]").CreateState();
            var ids = new int[pieces.Length];
            var before = GC.GetAllocatedBytesForCurrentThread();
            Assert.Equal(61, state.EnumerateTokens(index, ids));
            Assert.Equal(Enumerable.Range(0, 61), ids[..61].Order());
            Assert.Equal(Enumerable.Range(0, 61), Enumerable.Range(0, 62).Where(id => state.CanAcceptUtf8(pieces[id])));
            Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 64L << 20);

            state.AcceptUtf8("ab"u8);
            Assert.Equal(2, state.EnumerateTokens(index, ids));
            Assert.Equal([60, 61], ids[..2].Order());
        }
    }

    [Fact]
    public void OneEnumerationNeedsLimitedMemory()
    {
        // Each state has 2400 stacks, and each text of the letters a and z leads to another state.
        var state = GbnfGrammar.Parse("root ::= " + string.Concat(Enumerable.Range(0, 1200).Select(i => $"[a-z]* \"{i}\" | ")) + "[a-z]* [a-m] [a-z]{20}").CreateState();
        var pieces = Enumerable.Range(1, 11).SelectMany(length => Enumerable.Range(0, 1 << length).Select(bits =>
            Encoding.UTF8.GetBytes(string.Concat(Enumerable.Range(0, length).Select(i => (bits >> i & 1) == 0 ? 'a' : 'z'))))).OrderBy(piece => piece[0]).ToArray();
        var index = CreateIndex(pieces);
        var ids = new int[pieces.Length];
        var before = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(pieces.Length, state.EnumerateTokens(index, ids));
        Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 128L << 20);
    }

    [Fact]
    public void TheTimeForOneChoiceOfATokenIsLimited()
    {
        var copies = string.Join(" | ", "ABCDEFGH".Select(c => $"([a-z]?){{0,2000}} \"{c}\""));
        var state = GbnfGrammar.Parse("root ::= [a-z] root \"1\" | copies \"1\"\ncopies ::= " + copies).CreateState();
        string[] texts = [.. from a in "abcdefghij" from b in "abcdefghij" select $"{a}{b}"];
        var index = CreateIndex([.. texts.Select(Encoding.UTF8.GetBytes)]);
        Assert.Equal(texts.Length, state.EnumerateTokens(index, new int[texts.Length]));

        // With less time, the enumeration gives up, and then the tests of single tokens.
        state = state.Clone();
        state.WorkLimit = 1 << 21;
        Assert.Equal(-1, state.EnumerateTokens(index, new int[texts.Length]));
        var tests = 0;
        bool Test() => state.CanAcceptUtf8(Encoding.UTF8.GetBytes(texts[tests++]));
        Assert.True(Test());
        Assert.Contains("too much time", Assert.Throws<FormatException>(() => { while (tests < texts.Length) Assert.True(Test()); }).Message);
        Assert.InRange(tests, 2, texts.Length - 1);
        Assert.True(state.CanAcceptUtf8("a"u8)); // This needs no step.

        // The next choice has its own limit, and so has the acceptance of one token.
        state.AcceptUtf8("a"u8);
        Assert.True(state.CanAcceptUtf8("ab"u8));
        Assert.False(state.CanAcceptUtf8("a1"u8));
        Assert.Contains("too much time", Assert.Throws<FormatException>(() => state.AcceptUtf8(Encoding.UTF8.GetBytes(Repeat("a", 100)))).Message);
        state.Reset();
        Assert.True(state.CanAcceptUtf8("ab"u8));
        Assert.Equal(1 << 21, state.Clone().WorkLimit);
    }

    [Fact]
    public void TheLimitOfTheTimeIsNotForUsualGrammars()
    {
        var state = GbnfGrammar.Parse(Json).CreateState();
        state.WorkLimit = GbnfState.MaxWork / 1000;
        var text = Encoding.UTF8.GetBytes("{\"a\": [" + string.Join(", ", Enumerable.Repeat("{\"b\": 1.5e3, \"c\": null}", 200)) + "]}");
        for (var i = 0; i < text.Length; i += 3)
        {
            var next = text.AsSpan(i, Math.Min(3, text.Length - i));
            for (var length = 1; length <= next.Length; length++) Assert.True(state.CanAcceptUtf8(next[..length]));
            state.AcceptUtf8(next);
        }
        Assert.True(state.CanTerminate);
    }

    [Fact]
    public void AnUnknownRuleIsNamed() =>
        Assert.Contains("'missing'", Assert.Throws<FormatException>(() => GbnfGrammar.Parse("root ::= \"a\" missing")).Message);
}
