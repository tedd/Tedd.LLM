// Purpose: prove that a JSON schema of any size gives a grammar that accepts the correct texts.
// Responsibilities: schemas with many levels, optional properties, references, items or repeated types, and many levels in the built-in JSON grammar.
using System.Text;
using System.Text.Json;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Grammar;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

public sealed class JsonSchemaGrammarTests
{
    private static bool Accepts(GbnfGrammar grammar, string text)
    {
        var state = grammar.CreateState();
        var bytes = Encoding.UTF8.GetBytes(text);
        if (!state.CanAcceptUtf8(bytes)) return false;
        state.AcceptUtf8(bytes);
        return state.CanTerminate;
    }

    private static GbnfGrammar Compile(object schema) => new SamplingParams { JsonSchemaText = JsonSerializer.Serialize(schema) }.CompileGrammar();

    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(200)]
    public void NestedJsonIsAccepted(int depth)
    {
        string Nested(string open, string inner, string close) => string.Concat(Enumerable.Repeat(open, depth)) + inner + string.Concat(Enumerable.Repeat(close, depth));
        var objects = Nested("{\"next\": ", "{}", "}");

        var json = new SamplingParams { JsonFormat = true }.CompileGrammar();
        Assert.True(Accepts(json, objects));
        Assert.True(Accepts(json, Nested("[1, ", "2", "]")));
        Assert.False(Accepts(json, objects + "}"));
        Assert.False(Accepts(json, Nested("[", "", "]") + "]"));

        var list = Compile(JsonSerializer.Deserialize<JsonElement>("""{"$ref":"#/$defs/node","$defs":{"node":{"type":"object","properties":{"next":{"$ref":"#/$defs/node"}}}}}"""));
        Assert.True(Accepts(list, objects));
        Assert.False(Accepts(list, Nested("{\"next\": ", "1", "}")));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(14)]
    [InlineData(200)]
    public void EachSubsetOfOptionalPropertiesIsAccepted(int count)
    {
        var schema = new { type = "object", properties = Enumerable.Range(0, count).ToDictionary(i => $"p{i}", _ => new { type = "integer" }) };
        Assert.True(JsonSchemaToGbnf.Convert(JsonSerializer.Serialize(schema)).Length < 2000 + 300 * count);
        var grammar = Compile(schema);
        string Object(IEnumerable<int> properties) => "{" + string.Join(", ", properties.Select(i => $"\"p{i}\": {i}")) + "}";

        var rng = new Random(3);
        for (var round = 0; round < 20; round++)
        {
            var subset = Enumerable.Range(0, count).Where(_ => rng.Next(4) < round % 5).ToArray();
            Assert.True(Accepts(grammar, Object(subset)), Object(subset));
            if (subset.Length > 1) Assert.False(Accepts(grammar, Object(subset.Reverse())), Object(subset.Reverse()));
        }
        Assert.True(Accepts(grammar, Object([])));
        Assert.True(Accepts(grammar, Object(Enumerable.Range(0, count))));
        Assert.False(Accepts(grammar, Object([0, 0])));
        Assert.False(Accepts(grammar, Object([count])));
    }

    [Fact]
    public void ALongChainOfReferencesIsAccepted()
    {
        const int count = 5000;
        var definitions = Enumerable.Range(0, count).ToDictionary(i => $"d{i}", i => i + 1 < count
            ? (object)new { type = "object", properties = new { next = new Dictionary<string, string> { ["$ref"] = $"#/$defs/d{i + 1}" } } }
            : new { type = "integer" });
        var grammar = Compile(new Dictionary<string, object> { ["$ref"] = "#/$defs/d0", ["$defs"] = definitions });
        Assert.True(Accepts(grammar, """{"next":{"next":{}}}"""));
        Assert.False(Accepts(grammar, """{"next":{"next":1}}"""));
    }

    [Fact]
    public void ARepeatedTypeAddsNoText()
    {
        // The JSON Schema standard does not permit a repeated type, but a client can send it.
        static string Schema(int copies)
        {
            var schema = """{"type":"integer"}""";
            for (var level = 0; level < 10; level++)
            {
                var types = string.Join(',', Enumerable.Repeat(level % 2 == 0 ? "\"object\",\"null\"" : "\"array\"", copies));
                schema = level % 2 == 0 ? $$$"""{"type":[{{{types}}}],"properties":{"a":{{{schema}}}}}""" : $$$"""{"type":[{{{types}}}],"items":{{{schema}}}}""";
            }
            return schema;
        }
        Assert.Equal(JsonSchemaToGbnf.Convert(Schema(1)), JsonSchemaToGbnf.Convert(Schema(2)));

        var grammar = Compile(JsonSerializer.Deserialize<JsonElement>(Schema(3)));
        Assert.True(Accepts(grammar, """[{"a":[{"a":[null,{"a":[{},{"a":[{"a":1}]}]}]}]}]"""));
        Assert.False(Accepts(grammar, """[{"a":[{"a":[null,{"a":[{},{"a":[{"a":[]}]}]}]}]}]"""));
    }

    [Fact]
    public void TheNumberOfItemsIsExactAndLimited()
    {
        static string Array(int count) => "[" + string.Join(", ", Enumerable.Repeat("1", count)) + "]";
        foreach (var (min, max) in new[] { (0, 3), (1, 1), (2, 2), (3, 5), (1, 2000) })
        {
            var grammar = Compile(new { type = "array", items = new { type = "integer" }, minItems = min, maxItems = max });
            Assert.True(Accepts(grammar, Array(min)));
            Assert.True(Accepts(grammar, Array(max)));
            Assert.False(Accepts(grammar, Array(max + 1)));
            if (min > 0) Assert.False(Accepts(grammar, Array(min - 1)));
        }

        var open = Compile(new { type = "array", items = new { type = "integer" }, minItems = 3 });
        Assert.False(Accepts(open, Array(2)));
        Assert.True(Accepts(open, Array(3)));
        Assert.True(Accepts(open, Array(50)));

        // As in llama.cpp, a maximum above 2000 is no limit.
        Assert.True(Accepts(Compile(new { type = "array", maxItems = int.MaxValue }), Array(2500)));
    }
}
