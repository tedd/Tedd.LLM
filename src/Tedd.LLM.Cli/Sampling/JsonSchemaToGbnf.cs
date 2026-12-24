// Purpose: pure-C# JSON Schema to llama.cpp-compatible GBNF grammar compiler plus built-in generic JSON grammar.
// Responsibilities: power Ollama format="json" / JSON Schema objects, OpenAI response_format json_object/json_schema, and llama-cli -j/--json-schema.
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Tedd.LLM.Cli.Sampling;

public static class JsonSchemaToGbnf
{
    // The white space and the digits have the limits of llama.cpp. Without them, a model can write spaces until it reaches the token limit.
    public const string GenericJsonGrammar = """
        root   ::= object | array
        value  ::= object | array | string | number | ("true" | "false" | "null") ws
        object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
        array  ::= "[" ws ( value ("," ws value)* )? "]" ws
        string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt/] | "u" [0-9a-fA-F]{4}) )* "\"" ws
        number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]{1,16})? ([eE] [-+]? [0-9]{1,3})? ws
        ws     ::= | " " | "\n"{1,2} [ \t]{0,20}
        """;

    public static string Convert(string jsonSchema)
    {
        using var doc = JsonDocument.Parse(jsonSchema);
        var builder = new Builder(doc.RootElement);
        return builder.Build();
    }

    public static string Convert(JsonElement schemaRoot)
    {
        var builder = new Builder(schemaRoot);
        return builder.Build();
    }

    private sealed class Builder
    {
        private readonly JsonElement _root;
        private readonly Dictionary<string, string> _rules = new(StringComparer.Ordinal);
        private readonly Dictionary<string, string> _refCache = new(StringComparer.Ordinal);
        private readonly Queue<(string RuleName, JsonElement Target)> _openRefs = new(); // Not visited in place: a long chain of references would overflow the stack.
        private int _nextId;

        public Builder(JsonElement root) => _root = root;

        public string Build()
        {
            var rootExpr = Visit(_root, "root");
            _rules["root"] = rootExpr;
            while (_openRefs.TryDequeue(out var open))
                _rules[open.RuleName] = Visit(open.Target, open.RuleName);

            var sb = new StringBuilder(1024);
            // Emit root first, then generated rules, then primitive helpers.
            sb.Append("root ::= ").Append(_rules["root"]).AppendLine();
            foreach (var (name, expr) in _rules)
            {
                if (name == "root") continue;
                sb.Append(name).Append(" ::= ").Append(expr).AppendLine();
            }

            sb.AppendLine("""
                space   ::= | " " | "\n"{1,2} [ \t]{0,20}
                string  ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt/] | "u" [0-9a-fA-F]{4}) )* "\"" space
                integer ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) space
                number  ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]{1,16})? ([eE] [-+]? [0-9]{1,3})? space
                boolean ::= ("true" | "false") space
                null    ::= "null" space
                value   ::= object | array | string | number | boolean | null
                object  ::= "{" space ( string ":" space value ("," space string ":" space value)* )? "}" space
                array   ::= "[" space ( value ("," space value)* )? "]" space
                """);
            return sb.ToString();
        }

        private string AllocRule(string hint)
        {
            var clean = SanitizeIdent(hint);
            return $"{clean}-{++_nextId}";
        }

        private string Visit(JsonElement node, string nameHint)
        {
            if (node.ValueKind != JsonValueKind.Object)
                return "value";

            // $ref resolution inside local $defs / definitions
            if (node.TryGetProperty("$ref", out var refProp) && refProp.ValueKind == JsonValueKind.String)
            {
                var refStr = refProp.GetString() ?? "";
                if (_refCache.TryGetValue(refStr, out var cached))
                    return cached;
                var target = ResolvePointer(refStr);
                if (target.HasValue)
                {
                    var ruleName = AllocRule("ref");
                    _refCache[refStr] = ruleName;
                    _openRefs.Enqueue((ruleName, target.Value));
                    return ruleName;
                }
            }

            if (node.TryGetProperty("const", out var constProp))
                return FormatLiteral(constProp) + " space";

            if (node.TryGetProperty("enum", out var enumProp) && enumProp.ValueKind == JsonValueKind.Array)
            {
                var alts = new List<string>();
                foreach (var item in enumProp.EnumerateArray())
                    alts.Add(FormatLiteral(item));
                if (alts.Count > 0)
                    return "(" + string.Join(" | ", alts) + ") space";
            }

            if (node.TryGetProperty("anyOf", out var anyOf) && anyOf.ValueKind == JsonValueKind.Array)
                return VisitUnion(anyOf, nameHint);

            if (node.TryGetProperty("oneOf", out var oneOf) && oneOf.ValueKind == JsonValueKind.Array)
                return VisitUnion(oneOf, nameHint);

            if (node.TryGetProperty("type", out var typeProp))
            {
                if (typeProp.ValueKind == JsonValueKind.Array)
                {
                    // Each type once: a repeated one would visit all levels below again, so each level would double the text.
                    var types = typeProp.EnumerateArray().Where(t => t.ValueKind == JsonValueKind.String).Select(t => t.GetString()).Distinct();
                    var alts = types.Select(type => VisitTyped(node, type, nameHint)).ToList();
                    return alts.Count > 0 ? "(" + string.Join(" | ", alts) + ")" : "value";
                }
                if (typeProp.ValueKind == JsonValueKind.String)
                    return VisitTyped(node, typeProp.GetString(), nameHint);
            }

            if (node.TryGetProperty("properties", out _))
                return VisitObject(node, nameHint);
            if (node.TryGetProperty("items", out _))
                return VisitArray(node, nameHint);

            return "value";
        }

        private string VisitUnion(JsonElement arr, string nameHint)
        {
            var alts = new List<string>();
            var idx = 0;
            foreach (var item in arr.EnumerateArray())
                alts.Add(Visit(item, $"{nameHint}-alt{idx++}"));
            return alts.Count == 0 ? "value" : "(" + string.Join(" | ", alts) + ")";
        }

        private string VisitTyped(JsonElement node, string typeName, string nameHint) => typeName switch
        {
            "string" => "string",
            "integer" => "integer",
            "number" => "number",
            "boolean" => "boolean",
            "null" => "null",
            "array" => VisitArray(node, nameHint),
            "object" => VisitObject(node, nameHint),
            _ => "value"
        };

        // Each count makes copies of the item in the grammar, thus a large one could use all memory. As llama.cpp, drop a larger maximum and refuse a larger minimum.
        private const int MaxCopies = 2000;

        // An error is better than a list without its limit. A number such as 5.0 is an integer in JSON Schema.
        private static double? GetCount(JsonElement node, string keyword)
        {
            if (!node.TryGetProperty(keyword, out var el)) return null;
            if (el.ValueKind == JsonValueKind.Number && el.GetDouble() is >= 0 and var count && count == Math.Truncate(count)) return count;
            throw new ArgumentException($"JSON schema: {keyword} must be a non-negative integer");
        }

        private string VisitArray(JsonElement node, string nameHint)
        {
            var itemExpr = node.TryGetProperty("items", out var itemsProp) && itemsProp.ValueKind == JsonValueKind.Object
                ? Visit(itemsProp, nameHint + "-item")
                : "value";

            var minItems = GetCount(node, "minItems") is { } min ? min <= MaxCopies ? (int)min : throw new ArgumentException($"JSON schema: minItems must not be more than {MaxCopies}") : 0;
            var maxItems = GetCount(node, "maxItems") is <= MaxCopies and var max ? (int)max : -1;

            var ruleName = AllocRule(nameHint + "-arr");
            if (minItems == 0 && maxItems < 0)
            {
                _rules[ruleName] = $"\"[\" space ( {itemExpr} ( \",\" space {itemExpr} )* )? \"]\" space";
            }
            else if (maxItems < 0)
            {
                var sb = new StringBuilder();
                sb.Append("\"[\" space ").Append(itemExpr);
                if (minItems > 1)
                    sb.Append(" ( \",\" space ").Append(itemExpr).Append(" ){").Append(minItems - 1).Append('}');
                sb.Append(" ( \",\" space ").Append(itemExpr).Append(" )* \"]\" space");
                _rules[ruleName] = sb.ToString();
            }
            else
            {
                var sb = new StringBuilder();
                sb.Append("\"[\" space ");
                if (maxItems == 0)
                {
                    sb.Append("\"]\" space");
                }
                else
                {
                    if (minItems == 0)
                    {
                        var extra = maxItems - 1;
                        sb.Append("( ").Append(itemExpr);
                        if (extra > 0)
                            sb.Append(" ( \",\" space ").Append(itemExpr).Append(" ){0,").Append(extra).Append('}');
                        sb.Append(" )? \"]\" space");
                    }
                    else
                    {
                        sb.Append(itemExpr);
                        if (minItems > 1)
                            sb.Append(" ( \",\" space ").Append(itemExpr).Append(" ){").Append(minItems - 1).Append('}');
                        var extra = Math.Max(0, maxItems - minItems);
                        if (extra > 0)
                            sb.Append(" ( \",\" space ").Append(itemExpr).Append(" ){0,").Append(extra).Append('}');
                        sb.Append(" \"]\" space");
                    }
                }
                _rules[ruleName] = sb.ToString();
            }
            return ruleName;
        }

        private string VisitObject(JsonElement node, string nameHint)
        {
            if (!node.TryGetProperty("properties", out var propsEl) || propsEl.ValueKind != JsonValueKind.Object)
                return "object";

            var required = new HashSet<string>(StringComparer.Ordinal);
            if (node.TryGetProperty("required", out var reqEl) && reqEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var r in reqEl.EnumerateArray())
                    if (r.ValueKind == JsonValueKind.String) required.Add(r.GetString());
            }

            var propList = new List<(string Name, string KvRule, bool IsRequired)>();
            foreach (var prop in propsEl.EnumerateObject())
            {
                var valExpr = Visit(prop.Value, $"{nameHint}-{prop.Name}");
                var kvRule = AllocRule($"{nameHint}-kv-{prop.Name}");
                _rules[kvRule] = $"{FormatJsonString(prop.Name)} space \":\" space {valExpr}";
                propList.Add((prop.Name, kvRule, required.Contains(prop.Name)));
            }

            if (propList.Count == 0)
                return "\"{\" space \"}\" space";

            // Required properties come in deterministic order; optional properties follow as optional clauses.
            var ordered = propList.Where(p => p.IsRequired).Concat(propList.Where(p => !p.IsRequired)).ToList();
            var ruleName = AllocRule(nameHint + "-obj");

            var sb = new StringBuilder();
            sb.Append("\"{\" space ");
            var firstRequired = ordered.FindIndex(p => p.IsRequired);
            if (firstRequired >= 0)
            {
                var reqCount = ordered.Count(p => p.IsRequired);
                for (var i = 0; i < reqCount; i++)
                {
                    if (i > 0) sb.Append(" \",\" space ");
                    sb.Append(ordered[i].KvRule);
                }
                for (var i = reqCount; i < ordered.Count; i++)
                    sb.Append(" ( \",\" space ").Append(ordered[i].KvRule).Append(" )?");
            }
            else
            {
                // All properties optional: allow empty object or any ordered subset.
                // The rest of the chain occurs twice, so it has its own rule. A copy would double the text for each property.
                var optChain = ordered[^1].KvRule;
                for (var i = ordered.Count - 2; i >= 0; i--)
                {
                    var rest = AllocRule(nameHint + "-rest");
                    _rules[rest] = optChain;
                    optChain = $"{ordered[i].KvRule} ( \",\" space {rest} )? | {rest}";
                }
                sb.Append("( ").Append(optChain).Append(" )?");
            }
            sb.Append(" \"}\" space");
            _rules[ruleName] = sb.ToString();
            return ruleName;
        }

        private JsonElement? ResolvePointer(string pointer)
        {
            if (!pointer.StartsWith("#/", StringComparison.Ordinal)) return null;
            var cur = _root;
            foreach (var rawSeg in pointer[2..].Split('/'))
            {
                var seg = rawSeg.Replace("~1", "/").Replace("~0", "~");
                if (cur.ValueKind != JsonValueKind.Object || !cur.TryGetProperty(seg, out cur))
                    return null;
            }
            return cur;
        }

        private static string FormatLiteral(JsonElement el) => el.ValueKind switch
        {
            JsonValueKind.String => FormatJsonString(el.GetString() ?? ""),
            JsonValueKind.True => "\"true\"",
            JsonValueKind.False => "\"false\"",
            JsonValueKind.Null => "\"null\"",
            JsonValueKind.Number => "\"" + EscapeGbnf(el.GetRawText()) + "\"",
            _ => "\"" + EscapeGbnf(el.GetRawText()) + "\""
        };

        private static string FormatJsonString(string value)
        {
            var jsonEncoded = JsonSerializer.Serialize(value);
            return "\"" + EscapeGbnf(jsonEncoded) + "\"";
        }

        private static string EscapeGbnf(string s)
        {
            var sb = new StringBuilder(s.Length + 8);
            foreach (var c in s)
            {
                switch (c)
                {
                    case '\\': sb.Append("\\\\"); break;
                    case '"': sb.Append("\\\""); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': sb.Append("\\r"); break;
                    case '\t': sb.Append("\\t"); break;
                    default: sb.Append(c); break;
                }
            }
            return sb.ToString();
        }

        private static string SanitizeIdent(string s)
        {
            var sb = new StringBuilder(s.Length);
            foreach (var c in s)
            {
                if (char.IsAsciiLetterOrDigit(c) || c == '-') sb.Append(char.ToLowerInvariant(c));
                else sb.Append('-');
            }
            if (sb.Length == 0 || !char.IsAsciiLetter(sb[0])) sb.Insert(0, 'r');
            return sb.ToString();
        }
    }
}
