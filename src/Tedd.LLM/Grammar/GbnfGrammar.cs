// Purpose: pure-C# llama.cpp-compatible GBNF grammar parser and incremental UTF-8 stack acceptor.
// Responsibilities: compile GBNF grammar strings once into compact rule IR, test candidate UTF-8 token pieces with ASCII first-byte fast rejection, and clone/reset state across turns and batch slots.
// Design intent: replaces llama.cpp's native GBNF sampler with zero P/Invoke overhead while supporting arbitrary GBNF rules including structured JSON grammars.
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;

namespace Tedd.LLM.Grammar;

/// <summary>Compiled GBNF grammar IR (immutable, thread-safe, shared across cloned states).</summary>
public sealed class GbnfGrammar
{
    internal enum ElementType : byte
    {
        End = 0,
        Alt = 1,
        RuleRef = 2,
        Char = 3,
        CharNot = 4,
        CharRngUpper = 5,
        CharAlt = 6,
    }

    internal readonly record struct Element(ElementType Type, uint Value);

    internal readonly Element[][] Rules;
    internal readonly int RootRuleId;

    private GbnfGrammar(Element[][] rules, int rootRuleId)
    {
        Rules = rules;
        RootRuleId = rootRuleId;
    }

    /// <summary>Parse and compile a GBNF grammar string with the given root rule name.</summary>
    public static GbnfGrammar Parse(string gbnf, string rootRule = "root")
    {
        var parser = new Parser(gbnf);
        return parser.Build(rootRule);
    }

    /// <summary>Create an independent mutable acceptance state positioned at the root rule.</summary>
    public GbnfState CreateState() => new(this);

    private sealed class Parser
    {
        private readonly string _src;
        private int _pos;
        private readonly Dictionary<string, int> _symbolIds = new(StringComparer.Ordinal);
        private readonly List<List<Element>> _rules = [];

        public Parser(string src) => _src = src ?? throw new ArgumentNullException(nameof(src));

        public GbnfGrammar Build(string rootName)
        {
            SkipWsAndComments(allowNewline: true);
            while (_pos < _src.Length)
            {
                ParseRule();
                SkipWsAndComments(allowNewline: true);
            }

            if (!_symbolIds.TryGetValue(rootName, out var rootId))
                throw new FormatException($"GBNF grammar does not define root rule '{rootName}'.");

            var compiled = new Element[_rules.Count][];
            for (var i = 0; i < _rules.Count; i++)
            {
                if (_rules[i].Count == 0)
                    throw new FormatException($"GBNF rule #{i} was referenced but never defined.");
                compiled[i] = _rules[i].ToArray();
            }
            return new GbnfGrammar(compiled, rootId);
        }

        private int GetSymbolId(string name)
        {
            if (_symbolIds.TryGetValue(name, out var id)) return id;
            id = _rules.Count;
            _symbolIds[name] = id;
            _rules.Add([]);
            return id;
        }

        private int AllocateSyntheticRule()
        {
            var id = _rules.Count;
            _rules.Add([]);
            return id;
        }

        private void ParseRule()
        {
            var name = ParseIdent();
            SkipWsInline();
            if (!Consume("::="))
                throw new FormatException($"Expected '::=' after rule '{name}' at offset {_pos}.");
            SkipWsInline();

            var ruleId = GetSymbolId(name);
            var outRule = new List<Element>(32);
            ParseAlternates(outRule, isNested: false);
            outRule.Add(new Element(ElementType.End, 0));
            _rules[ruleId] = outRule;
        }

        private void ParseAlternates(List<Element> outRule, bool isNested)
        {
            ParseSequence(outRule, isNested);
            while (true)
            {
                SkipWsAndComments(allowNewline: isNested);
                if (!Consume("|")) break;
                outRule.Add(new Element(ElementType.Alt, 0));
                SkipWsAndComments(allowNewline: true);
                ParseSequence(outRule, isNested);
            }
        }

        private void ParseSequence(List<Element> outRule, bool isNested)
        {
            while (_pos < _src.Length)
            {
                SkipWsInline();
                if (_pos >= _src.Length) break;
                var ch = _src[_pos];
                if (ch == '#') { SkipComment(); break; }
                if (ch is '\r' or '\n')
                {
                    if (isNested) { SkipWsAndComments(allowNewline: true); continue; }
                    break;
                }
                if (ch is '|' or ')') break;

                var startIdx = outRule.Count;
                if (ch == '"')
                {
                    ParseStringLiteral(outRule);
                }
                else if (ch == '[')
                {
                    ParseCharClass(outRule);
                }
                else if (ch == '(')
                {
                    _pos++;
                    SkipWsAndComments(allowNewline: true);
                    var subId = AllocateSyntheticRule();
                    var subRule = new List<Element>(16);
                    ParseAlternates(subRule, isNested: true);
                    subRule.Add(new Element(ElementType.End, 0));
                    _rules[subId] = subRule;
                    SkipWsAndComments(allowNewline: true);
                    if (!Consume(")"))
                        throw new FormatException($"Expected ')' at offset {_pos}.");
                    outRule.Add(new Element(ElementType.RuleRef, (uint)subId));
                }
                else if (IsIdentStart(ch))
                {
                    var save = _pos;
                    var ident = ParseIdent();
                    var afterIdent = _pos;
                    SkipWsInline();
                    if (!isNested && Peek("::="))
                    {
                        // Next top-level rule definition started on a line without blank line.
                        _pos = save;
                        break;
                    }
                    _pos = afterIdent;
                    var refId = GetSymbolId(ident);
                    outRule.Add(new Element(ElementType.RuleRef, (uint)refId));
                }
                else
                {
                    throw new FormatException($"Unexpected character '{ch}' in GBNF at offset {_pos}.");
                }

                // Parse optional postfix repetition quantifier (*, +, ?, {m}, {m,n}, {m,}).
                ApplyQuantifier(outRule, startIdx);
            }
        }

        private void ApplyQuantifier(List<Element> outRule, int startIdx)
        {
            if (_pos >= _src.Length) return;
            var ch = _src[_pos];
            if (ch is not ('*' or '+' or '?' or '{')) return;

            var itemLen = outRule.Count - startIdx;
            var item = new Element[itemLen];
            outRule.CopyTo(startIdx, item, 0, itemLen);

            if (ch == '*')
            {
                _pos++;
                var subId = AllocateSyntheticRule();
                var sub = new List<Element>(itemLen + 4);
                sub.AddRange(item);
                sub.Add(new Element(ElementType.RuleRef, (uint)subId));
                sub.Add(new Element(ElementType.Alt, 0));
                sub.Add(new Element(ElementType.End, 0));
                _rules[subId] = sub;
                outRule.RemoveRange(startIdx, itemLen);
                outRule.Add(new Element(ElementType.RuleRef, (uint)subId));
            }
            else if (ch == '+')
            {
                _pos++;
                var subId = AllocateSyntheticRule();
                var sub = new List<Element>(itemLen * 2 + 4);
                sub.AddRange(item);
                sub.Add(new Element(ElementType.RuleRef, (uint)subId));
                sub.Add(new Element(ElementType.Alt, 0));
                sub.AddRange(item);
                sub.Add(new Element(ElementType.End, 0));
                _rules[subId] = sub;
                outRule.RemoveRange(startIdx, itemLen);
                outRule.Add(new Element(ElementType.RuleRef, (uint)subId));
            }
            else if (ch == '?')
            {
                _pos++;
                var subId = AllocateSyntheticRule();
                var sub = new List<Element>(itemLen + 3);
                sub.AddRange(item);
                sub.Add(new Element(ElementType.Alt, 0));
                sub.Add(new Element(ElementType.End, 0));
                _rules[subId] = sub;
                outRule.RemoveRange(startIdx, itemLen);
                outRule.Add(new Element(ElementType.RuleRef, (uint)subId));
            }
            else if (ch == '{')
            {
                _pos++;
                var min = ParseInt();
                var max = min;
                var unbounded = false;
                SkipWsInline();
                if (Consume(","))
                {
                    SkipWsInline();
                    if (_pos < _src.Length && _src[_pos] == '}')
                        unbounded = true;
                    else
                        max = ParseInt();
                }
                SkipWsInline();
                if (!Consume("}"))
                    throw new FormatException($"Expected '}}' in repetition quantifier at offset {_pos}.");

                outRule.RemoveRange(startIdx, itemLen);
                // Emit `min` mandatory copies.
                for (var i = 0; i < min; i++)
                    outRule.AddRange(item);

                if (unbounded)
                {
                    var starId = AllocateSyntheticRule();
                    var sub = new List<Element>(itemLen + 4);
                    sub.AddRange(item);
                    sub.Add(new Element(ElementType.RuleRef, (uint)starId));
                    sub.Add(new Element(ElementType.Alt, 0));
                    sub.Add(new Element(ElementType.End, 0));
                    _rules[starId] = sub;
                    outRule.Add(new Element(ElementType.RuleRef, (uint)starId));
                }
                else if (max > min)
                {
                    // Build right-nested optional chain for (max - min) optional repetitions (matches llama.cpp).
                    var extra = max - min;
                    var optId = -1;
                    for (var i = 0; i < extra; i++)
                    {
                        var curId = AllocateSyntheticRule();
                        var sub = new List<Element>(itemLen + 4);
                        sub.AddRange(item);
                        if (optId >= 0) sub.Add(new Element(ElementType.RuleRef, (uint)optId));
                        sub.Add(new Element(ElementType.Alt, 0));
                        sub.Add(new Element(ElementType.End, 0));
                        _rules[curId] = sub;
                        optId = curId;
                    }
                    outRule.Add(new Element(ElementType.RuleRef, (uint)optId));
                }
            }
        }

        private void ParseStringLiteral(List<Element> outRule)
        {
            _pos++; // skip opening '"'
            while (_pos < _src.Length && _src[_pos] != '"')
            {
                var cp = ParseChar();
                outRule.Add(new Element(ElementType.Char, cp));
            }
            if (!Consume("\""))
                throw new FormatException($"Unterminated string literal at offset {_pos}.");
        }

        private void ParseCharClass(List<Element> outRule)
        {
            _pos++; // skip '['
            var negated = Consume("^");
            var firstType = negated ? ElementType.CharNot : ElementType.Char;
            var first = true;
            while (_pos < _src.Length && _src[_pos] != ']')
            {
                var startCp = ParseChar();
                outRule.Add(new Element(first ? firstType : ElementType.CharAlt, startCp));
                first = false;
                if (_pos + 1 < _src.Length && _src[_pos] == '-' && _src[_pos + 1] != ']')
                {
                    _pos++;
                    var endCp = ParseChar();
                    outRule.Add(new Element(ElementType.CharRngUpper, endCp));
                }
            }
            if (!Consume("]"))
                throw new FormatException($"Unterminated character class at offset {_pos}.");
        }

        private uint ParseChar()
        {
            if (_pos >= _src.Length) throw new FormatException("Unexpected end of GBNF input.");
            var c = _src[_pos++];
            if (c != '\\')
            {
                if (char.IsHighSurrogate(c) && _pos < _src.Length && char.IsLowSurrogate(_src[_pos]))
                    return (uint)char.ConvertToUtf32(c, _src[_pos++]);
                return c;
            }
            if (_pos >= _src.Length) throw new FormatException("Dangling backslash in GBNF.");
            var esc = _src[_pos++];
            return esc switch
            {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                '"' => '"',
                '\\' => '\\',
                '/' => '/',
                '[' => '[',
                ']' => ']',
                '-' => '-',
                'x' => ParseHex(2),
                'u' => ParseHex(4),
                'U' => ParseHex(8),
                _ => esc
            };
        }

        private uint ParseHex(int digits)
        {
            if (_pos + digits > _src.Length)
                throw new FormatException($"Incomplete hex escape at offset {_pos}.");
            var val = uint.Parse(_src.AsSpan(_pos, digits), NumberStyles.HexNumber, CultureInfo.InvariantCulture);
            _pos += digits;
            return val;
        }

        private int ParseInt()
        {
            var start = _pos;
            while (_pos < _src.Length && char.IsAsciiDigit(_src[_pos])) _pos++;
            if (_pos == start) throw new FormatException($"Expected integer at offset {_pos}.");
            return int.Parse(_src.AsSpan(start, _pos - start), CultureInfo.InvariantCulture);
        }

        private string ParseIdent()
        {
            var start = _pos;
            while (_pos < _src.Length && IsIdentChar(_src[_pos])) _pos++;
            if (_pos == start) throw new FormatException($"Expected rule identifier at offset {_pos}.");
            return _src.Substring(start, _pos - start);
        }

        private void SkipWsInline()
        {
            while (_pos < _src.Length && _src[_pos] is ' ' or '\t') _pos++;
        }

        private void SkipComment()
        {
            while (_pos < _src.Length && _src[_pos] != '\n') _pos++;
        }

        private void SkipWsAndComments(bool allowNewline)
        {
            while (_pos < _src.Length)
            {
                var c = _src[_pos];
                if (c is ' ' or '\t') { _pos++; continue; }
                if (allowNewline && c is '\r' or '\n') { _pos++; continue; }
                if (c == '#') { SkipComment(); continue; }
                break;
            }
        }

        private bool Peek(string literal) => _src.AsSpan(_pos).StartsWith(literal, StringComparison.Ordinal);

        private bool Consume(string literal)
        {
            if (!Peek(literal)) return false;
            _pos += literal.Length;
            return true;
        }

        private static bool IsIdentStart(char c) => char.IsAsciiLetter(c) || c == '_';
        private static bool IsIdentChar(char c) => char.IsAsciiLetterOrDigit(c) || c is '-' or '_';
    }
}

/// <summary>Mutable incremental grammar acceptance state supporting fast token probing, cloning, and reset.</summary>
public sealed class GbnfState
{
    // Each stack frame packs (RuleId << 20) | Offset into a single int for compact cache-friendly copying.
    private const int OffsetMask = (1 << 20) - 1;
    private readonly GbnfGrammar _grammar;
    private List<int[]> _stacks;
    private ulong _asciiLo;
    private ulong _asciiHi;
    private bool _acceptsNonAscii;
    private bool _acceptsEnd;
    private int _pendingUtf8Needed;
    private uint _pendingUtf8Codepoint;

    internal GbnfState(GbnfGrammar grammar)
    {
        _grammar = grammar;
        _stacks = new List<int[]>(16);
        Reset();
    }

    private GbnfState(GbnfGrammar grammar, List<int[]> stacks, ulong asciiLo, ulong asciiHi, bool acceptsNonAscii, bool acceptsEnd, int pendingNeeded, uint pendingCp)
    {
        _grammar = grammar;
        _stacks = new List<int[]>(stacks.Count);
        for (var i = 0; i < stacks.Count; i++)
            _stacks.Add((int[])stacks[i].Clone());
        _asciiLo = asciiLo;
        _asciiHi = asciiHi;
        _acceptsNonAscii = acceptsNonAscii;
        _acceptsEnd = acceptsEnd;
        _pendingUtf8Needed = pendingNeeded;
        _pendingUtf8Codepoint = pendingCp;
    }

    /// <summary>True if the current grammar state can validly terminate (end-of-generation).</summary>
    public bool CanTerminate => _pendingUtf8Needed == 0 && _acceptsEnd;

    /// <summary>Clone this grammar state for an independent concurrent batch slot without reparsing GBNF.</summary>
    public GbnfState Clone() => new(_grammar, _stacks, _asciiLo, _asciiHi, _acceptsNonAscii, _acceptsEnd, _pendingUtf8Needed, _pendingUtf8Codepoint);

    /// <summary>Reset grammar state back to the root rule.</summary>
    public void Reset()
    {
        _stacks.Clear();
        _pendingUtf8Needed = 0;
        _pendingUtf8Codepoint = 0;
        var rootRule = _grammar.Rules[_grammar.RootRuleId];
        var offset = 0;
        while (true)
        {
            if (rootRule[offset].Type != GbnfGrammar.ElementType.End)
                ExpandStack([Pack(_grammar.RootRuleId, offset)], _stacks);
            while (rootRule[offset].Type is not (GbnfGrammar.ElementType.Alt or GbnfGrammar.ElementType.End))
                offset++;
            if (rootRule[offset].Type == GbnfGrammar.ElementType.End) break;
            offset++;
        }
        RecomputeFirstCharMask();
    }

    /// <summary>Test whether appending raw UTF-8 token bytes <paramref name="utf8"/> keeps at least one valid grammar path alive.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public bool CanAcceptUtf8(ReadOnlySpan<byte> utf8)
    {
        if (utf8.IsEmpty) return _stacks.Count > 0 || _acceptsEnd;

        // Ultra-fast first-byte bitmap check when aligned on a UTF-8 codepoint boundary.
        if (_pendingUtf8Needed == 0)
        {
            var b0 = utf8[0];
            if (b0 < 64) { if ((_asciiLo & (1UL << b0)) == 0) return false; }
            else if (b0 < 128) { if ((_asciiHi & (1UL << (b0 - 64))) == 0) return false; }
            else if (!_acceptsNonAscii) return false;

            // Fast single-ASCII-byte token path (avoids allocating a probe stack list!).
            if (utf8.Length == 1 && b0 < 128)
                return true;
        }

        // Multi-byte token: step through decoded codepoints on a cloned stack set.
        var probeStacks = _stacks;
        var owned = false;
        var needed = _pendingUtf8Needed;
        var cp = _pendingUtf8Codepoint;

        for (var i = 0; i < utf8.Length; i++)
        {
            var b = utf8[i];
            if (needed == 0)
            {
                if (b < 0x80)
                {
                    probeStacks = StepCodepoint(probeStacks, b, out _);
                    owned = true;
                    if (probeStacks.Count == 0) return false;
                }
                else if ((b & 0xE0) == 0xC0) { cp = (uint)(b & 0x1F); needed = 1; }
                else if ((b & 0xF0) == 0xE0) { cp = (uint)(b & 0x0F); needed = 2; }
                else if ((b & 0xF8) == 0xF0) { cp = (uint)(b & 0x07); needed = 3; }
                else return false;
            }
            else
            {
                if ((b & 0xC0) != 0x80) return false;
                cp = (cp << 6) | (uint)(b & 0x3F);
                needed--;
                if (needed == 0)
                {
                    probeStacks = StepCodepoint(probeStacks, cp, out _);
                    owned = true;
                    if (probeStacks.Count == 0) return false;
                }
            }
        }

        // If a partial multi-byte UTF-8 sequence is still in flight, allow it only if non-ASCII characters are accepted next.
        if (needed > 0)
        {
            if (owned) return AnyAcceptsNonAscii(probeStacks);
            return _acceptsNonAscii;
        }
        return true;
    }

    /// <summary>Advance this grammar state by consuming raw UTF-8 bytes <paramref name="utf8"/>.</summary>
    public void AcceptUtf8(ReadOnlySpan<byte> utf8)
    {
        if (utf8.IsEmpty) return;

        for (var i = 0; i < utf8.Length; i++)
        {
            var b = utf8[i];
            if (_pendingUtf8Needed == 0)
            {
                if (b < 0x80)
                {
                    _stacks = StepCodepoint(_stacks, b, out var ended);
                    _acceptsEnd = ended;
                }
                else if ((b & 0xE0) == 0xC0) { _pendingUtf8Codepoint = (uint)(b & 0x1F); _pendingUtf8Needed = 1; }
                else if ((b & 0xF0) == 0xE0) { _pendingUtf8Codepoint = (uint)(b & 0x0F); _pendingUtf8Needed = 2; }
                else if ((b & 0xF8) == 0xF0) { _pendingUtf8Codepoint = (uint)(b & 0x07); _pendingUtf8Needed = 3; }
            }
            else
            {
                if ((b & 0xC0) != 0x80) { _pendingUtf8Needed = 0; continue; }
                _pendingUtf8Codepoint = (_pendingUtf8Codepoint << 6) | (uint)(b & 0x3F);
                _pendingUtf8Needed--;
                if (_pendingUtf8Needed == 0)
                {
                    _stacks = StepCodepoint(_stacks, _pendingUtf8Codepoint, out var ended);
                    _acceptsEnd = ended;
                }
            }
        }

        RecomputeFirstCharMask();
    }

    private List<int[]> StepCodepoint(List<int[]> stacks, uint cp, out bool acceptsEnd)
    {
        var nextStacks = new List<int[]>(stacks.Count);
        acceptsEnd = false;
        var rules = _grammar.Rules;

        for (var i = 0; i < stacks.Count; i++)
        {
            var stack = stacks[i];
            if (stack.Length == 0) continue;

            var top = stack[^1];
            var ruleId = top >> 20;
            var offset = top & OffsetMask;
            var rule = rules[ruleId];

            if (!MatchesCharSet(rule, offset, cp, out var nextOffset)) continue;

            // Advance top element past the matched char class.
            var advanced = (int[])stack.Clone();
            advanced[^1] = Pack(ruleId, nextOffset);
            ExpandStack(advanced, nextStacks);
        }

        // Deduplicate identical stacks and check if any empty stack (valid termination) was reached.
        if (nextStacks.Count > 1) Deduplicate(nextStacks);
        for (var i = 0; i < nextStacks.Count; i++)
            if (nextStacks[i].Length == 0) { acceptsEnd = true; break; }
        return nextStacks;
    }

    private void ExpandStack(int[] stack, List<int[]> outStacks)
    {
        // Iterative worklist expansion (handles epsilon completions and nested RuleRefs without recursion overflow).
        var work = new Stack<int[]>(4);
        work.Push(stack);
        var rules = _grammar.Rules;

        while (work.Count > 0)
        {
            var cur = work.Pop();
            if (cur.Length == 0)
            {
                outStacks.Add(cur);
                continue;
            }

            var top = cur[^1];
            var ruleId = top >> 20;
            var offset = top & OffsetMask;
            var elem = rules[ruleId][offset];

            if (elem.Type is GbnfGrammar.ElementType.End or GbnfGrammar.ElementType.Alt)
            {
                // Finished current rule alternative; pop frame and advance parent rule past its RuleRef.
                if (cur.Length == 1)
                {
                    outStacks.Add([]);
                    continue;
                }
                var popped = new int[cur.Length - 1];
                Array.Copy(cur, popped, popped.Length);
                var parent = popped[^1];
                popped[^1] = Pack(parent >> 20, (parent & OffsetMask) + 1);
                work.Push(popped);
            }
            else if (elem.Type == GbnfGrammar.ElementType.RuleRef)
            {
                var targetRuleId = (int)elem.Value;
                var targetRule = rules[targetRuleId];

                // Guard against direct left recursion loops.
                var depth = 0;
                for (var k = 0; k < cur.Length; k++)
                    if ((cur[k] >> 20) == targetRuleId && (cur[k] & OffsetMask) == 0) depth++;
                if (depth > 2) continue;

                var altOffset = 0;
                while (true)
                {
                    var pushed = new int[cur.Length + 1];
                    Array.Copy(cur, pushed, cur.Length);
                    pushed[^1] = Pack(targetRuleId, altOffset);
                    work.Push(pushed);

                    while (targetRule[altOffset].Type is not (GbnfGrammar.ElementType.Alt or GbnfGrammar.ElementType.End))
                        altOffset++;
                    if (targetRule[altOffset].Type == GbnfGrammar.ElementType.End) break;
                    altOffset++;
                }
            }
            else
            {
                // Top is a terminal Char / CharNot element — ready to accept input.
                outStacks.Add(cur);
            }
        }
    }

    private void RecomputeFirstCharMask()
    {
        ulong lo = 0, hi = 0;
        var nonAscii = false;
        var end = false;
        var rules = _grammar.Rules;

        for (var i = 0; i < _stacks.Count; i++)
        {
            var stack = _stacks[i];
            if (stack.Length == 0) { end = true; continue; }

            var top = stack[^1];
            var rule = rules[top >> 20];
            var offset = top & OffsetMask;
            var first = rule[offset];

            if (first.Type == GbnfGrammar.ElementType.Char)
            {
                AccumulateCharSet(rule, offset, ref lo, ref hi, ref nonAscii, negated: false);
            }
            else if (first.Type == GbnfGrammar.ElementType.CharNot)
            {
                ulong nlo = 0, nhi = 0;
                var nNonAscii = false;
                AccumulateCharSet(rule, offset, ref nlo, ref nhi, ref nNonAscii, negated: true);
                lo |= ~nlo;
                hi |= ~nhi;
                nonAscii = true;
            }
        }

        _asciiLo = lo;
        _asciiHi = hi;
        _acceptsNonAscii = nonAscii;
        _acceptsEnd = end;
    }

    private static void AccumulateCharSet(GbnfGrammar.Element[] rule, int offset, ref ulong lo, ref ulong hi, ref bool nonAscii, bool negated)
    {
        var idx = offset;
        while (idx < rule.Length)
        {
            var e = rule[idx];
            if (idx > offset && e.Type != GbnfGrammar.ElementType.CharAlt) break;
            var start = e.Value;
            var end = start;
            if (idx + 1 < rule.Length && rule[idx + 1].Type == GbnfGrammar.ElementType.CharRngUpper)
            {
                end = rule[idx + 1].Value;
                idx += 2;
            }
            else idx++;

            if (start < 128)
            {
                var asciiEnd = Math.Min(end, 127u);
                for (var c = start; c <= asciiEnd; c++)
                {
                    if (c < 64) lo |= 1UL << (int)c;
                    else hi |= 1UL << (int)(c - 64);
                }
            }
            if (end >= 128) nonAscii = true;
        }
    }

    private bool AnyAcceptsNonAscii(List<int[]> stacks)
    {
        var rules = _grammar.Rules;
        for (var i = 0; i < stacks.Count; i++)
        {
            var stack = stacks[i];
            if (stack.Length == 0) continue;
            var top = stack[^1];
            var rule = rules[top >> 20];
            var offset = top & OffsetMask;
            if (rule[offset].Type == GbnfGrammar.ElementType.CharNot) return true;
            ulong lo = 0, hi = 0;
            var nonAscii = false;
            AccumulateCharSet(rule, offset, ref lo, ref hi, ref nonAscii, negated: false);
            if (nonAscii) return true;
        }
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool MatchesCharSet(GbnfGrammar.Element[] rule, int offset, uint cp, out int nextOffset)
    {
        var negated = rule[offset].Type == GbnfGrammar.ElementType.CharNot;
        var matched = false;
        var idx = offset;
        while (idx < rule.Length)
        {
            var e = rule[idx];
            if (idx > offset && e.Type != GbnfGrammar.ElementType.CharAlt) break;
            var start = e.Value;
            var end = start;
            if (idx + 1 < rule.Length && rule[idx + 1].Type == GbnfGrammar.ElementType.CharRngUpper)
            {
                end = rule[idx + 1].Value;
                idx += 2;
            }
            else idx++;

            if (cp >= start && cp <= end) matched = true;
        }
        nextOffset = idx;
        return negated ? !matched : matched;
    }

    private static void Deduplicate(List<int[]> stacks)
    {
        var write = 0;
        for (var i = 0; i < stacks.Count; i++)
        {
            var cur = stacks[i];
            var dup = false;
            for (var j = 0; j < write; j++)
            {
                if (cur.AsSpan().SequenceEqual(stacks[j])) { dup = true; break; }
            }
            if (!dup) stacks[write++] = cur;
        }
        if (write < stacks.Count)
            stacks.RemoveRange(write, stacks.Count - write);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Pack(int ruleId, int offset) => (ruleId << 20) | offset;
}
