// Purpose: prove that the GBNF parser reads the syntax of llama.cpp with the same meaning.
// Responsibilities: line ends and comments, any character, white space before quantifiers, several quantifiers, and the bytes that no text has.
// Design intent: each accepted and rejected text, and each rejected grammar, has the same result in llama.cpp.
using System.Text;
using Tedd.LLM.Grammar;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed class GrammarSyntaxTests
{
    private static bool Accepts(GbnfGrammar grammar, string text)
    {
        var bytes = Encoding.UTF8.GetBytes(text);
        var state = grammar.CreateState();
        if (!state.CanAcceptUtf8(bytes)) return false;
        state.AcceptUtf8(bytes);
        return state.CanTerminate;
    }

    [Theory]
    // A rule can start on another line.
    [InlineData("root ::=\n  \"a\" | \"b\"", "a,b", "ab")]
    [InlineData("root ::= # comment\n\n# comment\n\t x\nx ::=\r\n\"a\"\r\n", "a", ",b")]
    [InlineData("root ::=\r\"a\" x # comment\rx ::= | \"b\"", "a,ab", "b")]
    // Any character
    [InlineData("root ::= \"<\" . \">\"", "<a>,<\n>,<é>,<日>,<😀>,<>>", "<>,<ab>,<日本>")]
    [InlineData("root ::= .{2} .*|\".\"", ".,ab,日本,abc", ",a,日")]
    // White space before a quantifier
    [InlineData("root ::= \"a\" * \"b\"", "b,aab", "a,ba")]
    [InlineData("root ::= [ab] \t + x ? (\"d\" | \"e\") {2}\nx ::= \"c\"", "add,bacde", "dd,acd,accdd")]
    [InlineData("root ::= \"a\" { 1 , 2 } \"b\" { 2 } . {1 ,}", "abbc,aabbccc", "bbc,abc,abb")]
    // In a group, line ends and comments too
    [InlineData("root ::= ( \"a\" # comment\n  * \"b\" {\n 2 # comment\n }\n | \"c\"\r\n+ )", "bb,aabb,c,cc", "b,a,bbb")]
    // The next quantifier repeats all copies of the one before.
    [InlineData("root ::= \"a\"{2} * \"b\"", "b,aab,aaaab", "ab,aaab")]
    [InlineData("root ::= \"ab\"+? \"c\"", "c,abc,ababc", "ac,abac")]
    public void TheSyntaxOfLlamaCppIsAccepted(string gbnf, string accepted, string rejected)
    {
        var grammar = GbnfGrammar.Parse(gbnf);
        foreach (var text in accepted.Split(',')) Assert.True(Accepts(grammar, text), text);
        foreach (var text in rejected.Split(',')) Assert.False(Accepts(grammar, text), text);
    }

    [Theory]
    // Outside a group, a line end ends the rule.
    [InlineData("root ::= \"a\"\n* \"b\"")]
    [InlineData("root ::= (\"a\") # comment\n{2}")]
    [InlineData("root ::= \"a\" {\n2}")]
    // No item, and an item with an empty alternative
    [InlineData("root ::= * \"a\"")]
    [InlineData("root ::= \"a\" | + \"b\"")]
    [InlineData("root ::= \"a\" * *")]
    [InlineData("root ::= \"a\" {,2}")]
    public void AWrongQuantifierIsRejected(string gbnf) => Assert.Throws<FormatException>(() => GbnfGrammar.Parse(gbnf));

    [Theory]
    [InlineData("\n")]
    [InlineData("\r\n")]
    public void ALayoutWithManyLinesIsAccepted(string lineEnd)
    {
        var grammar = GbnfGrammar.Parse("""
            # Pairs of a name and a value
            root ::=
              "{" ws (
                        pair     # the first one
                ("," ws pair)*
              )? "}" ws

            pair ::= name(":" | "=") ws value
            name ::=
              "'" (
                [^'\\\x00-\x1F] |
                "\\" (['\\n] | "u" [0-9a-f]{4}) # escapes
              )* "'" ws
            value ::=
                ( [0-9]+ ws ) |
                ( name ) |
                ( root )

            # The first alternative is empty.
            ws ::= | " " | "\n" [ \t]{0,20}
            """.ReplaceLineEndings(lineEnd));
        foreach (var text in new[] { "{}", "{ 'a': 1}", @"{'é\'\n\u12ef' =" + "\n\t{'b':'c'} , '':12 }\n" }) Assert.True(Accepts(grammar, text), text);
        foreach (var text in new[] { "", "{,}", "{'a':1,}", "{'a' 1}", @"{'\x':1}", "{'a\n':1}", "{'a':  1}" }) Assert.False(Accepts(grammar, text), text);
    }

    [Theory]
    [InlineData(".")]
    [InlineData("[^a]")]
    [InlineData(@"[\x00-\x7F] | [é-ü]")]
    public void OnlyBytesThatStartACharacterAreAccepted(string characters)
    {
        // 80 to BF are the further bytes of a character. C0 and C1 are never in a text, and llama.cpp ends a text at a zero byte.
        var state = GbnfGrammar.Parse("root ::= " + characters).CreateState();
        foreach (var b in new byte[] { 1, 9, 0x20, (byte)'b', 0x7F, 0xC3 }) Assert.True(state.CanAcceptUtf8([b]), $"{b:X2}");
        foreach (var b in new byte[] { 0, 0x80, 0xBF, 0xC0, 0xC1 }) Assert.False(state.CanAcceptUtf8([b]), $"{b:X2}");
    }
}
