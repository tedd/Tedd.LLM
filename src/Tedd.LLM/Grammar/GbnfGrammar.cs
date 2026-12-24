// Purpose: pure-C# llama.cpp-compatible GBNF grammar parser and incremental UTF-8 stack acceptor.
// Responsibilities: compile GBNF grammar strings once into compact rule IR, reject left recursion, test candidate UTF-8 token pieces with ASCII first-byte fast rejection, and clone/reset state across turns and batch slots.
// Design intent: replaces llama.cpp's native GBNF sampler with zero P/Invoke overhead while supporting arbitrary GBNF rules without left recursion, including structured JSON grammars.
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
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

    internal readonly struct CharClassInfo
    {
        public readonly ulong AsciiLo;
        public readonly ulong AsciiHi;
        public readonly int NextOffset;
        public readonly bool AcceptsNonAscii;
        public readonly bool HasNonAsciiRanges;
        public readonly bool Negated;

        public CharClassInfo(ulong asciiLo, ulong asciiHi, int nextOffset, bool acceptsNonAscii, bool hasNonAsciiRanges, bool negated)
        {
            AsciiLo = asciiLo;
            AsciiHi = asciiHi;
            NextOffset = nextOffset;
            AcceptsNonAscii = acceptsNonAscii;
            HasNonAsciiRanges = hasNonAsciiRanges;
            Negated = negated;
        }
    }

    internal readonly Element[] Elements;          // The rules one after the other. Each rule ends with an End element.
    internal readonly CharClassInfo[] CharClasses; // For each element
    internal readonly int[][] RuleAlts;            // For each rule, the positions of its alternatives in Elements
    internal readonly bool[] RuleCanBeEmpty;
    internal readonly int[] RuleGroups;            // See GbnfLeftRecursion.Find
    internal readonly int RootRuleId;
    internal readonly GbnfState.StackArena RootStacks;
    internal readonly GbnfSharedStacks RootSharedStacks; // Null when the root has few stacks
    internal readonly ulong RootAsciiLo;
    internal readonly ulong RootAsciiHi;
    internal readonly bool RootAcceptsNonAscii;
    internal readonly bool RootAcceptsEnd;

    private GbnfGrammar(Element[][] rules, int rootRuleId, bool[] ruleCanBeEmpty, int[] ruleGroups)
    {
        var elements = Elements = rules.SelectMany(rule => rule).ToArray();
        RootRuleId = rootRuleId;
        RuleCanBeEmpty = ruleCanBeEmpty;
        RuleGroups = ruleGroups;
        var ruleCount = rules.Length;
        CharClasses = new CharClassInfo[elements.Length];
        RuleAlts = new int[ruleCount][];

        var altsScratch = new List<int>(8);
        var off = 0;
        for (var r = 0; r < ruleCount; r++)
        {
            var start = off;

            // Precompute all alternative start offsets for O(1) RuleRef expansion.
            altsScratch.Clear();
            while (true)
            {
                altsScratch.Add(off);
                while (elements[off].Type is not (ElementType.Alt or ElementType.End)) off++;
                if (elements[off++].Type == ElementType.End) break;
            }
            RuleAlts[r] = altsScratch.ToArray();

            // Precompute 128-bit ASCII bitmasks & nextOffsets for every Char/CharNot element.
            for (var i = start; i < off; i++)
            {
                var t = elements[i].Type;
                if (t is not (ElementType.Char or ElementType.CharNot)) continue;
                var negated = t == ElementType.CharNot;
                ulong lo = 0, hi = 0;
                var hasNonAscii = false;
                var idx = i;
                while (idx < off)
                {
                    var e = elements[idx];
                    if (idx > i && e.Type != ElementType.CharAlt) break;
                    var first = e.Value;
                    var end = first;
                    if (idx + 1 < off && elements[idx + 1].Type == ElementType.CharRngUpper)
                    {
                        end = elements[idx + 1].Value;
                        idx += 2;
                    }
                    else idx++;

                    if (first < 128)
                    {
                        var asciiEnd = Math.Min(end, 127u);
                        for (var c = first; c <= asciiEnd; c++)
                        {
                            if (c < 64) lo |= 1UL << (int)c;
                            else hi |= 1UL << (int)(c - 64);
                        }
                    }
                    if (end >= 128) hasNonAscii = true;
                }
                // As in llama.cpp, a text has no zero character. Thus no class accepts it.
                if (negated)
                    CharClasses[i] = new CharClassInfo(~lo & ~1UL, ~hi, idx, acceptsNonAscii: true, hasNonAsciiRanges: hasNonAscii, negated: true);
                else
                    CharClasses[i] = new CharClassInfo(lo & ~1UL, hi, idx, acceptsNonAscii: hasNonAscii, hasNonAsciiRanges: hasNonAscii, negated: false);
            }
        }

        // Pre-expand root stacks and first-char mask once so GbnfState.Reset() is a single flat array copy.
        var rootStacks = new GbnfState.StackArena(16, 64);
        var work = new GbnfState.StackArena(16, 64);
        var visited = new GbnfState.StackArena(16, 64);
        if (!RuleAlts[rootRuleId].All(alt => GbnfState.ExpandStackStatic(elements, RuleAlts, [alt], rootStacks, work, visited)))
        {
            RootSharedStacks = new GbnfSharedStacks(this);
            var workLeft = GbnfState.MaxWork;
            if (!RootSharedStacks.TryStart(rootStacks, ref workLeft)) throw GbnfState.StackArena.TooAmbiguous(workLeft < 0 ? "time" : "memory");
        }
        GbnfState.ComputeFirstCharMaskStatic(CharClasses, rootStacks, out RootAsciiLo, out RootAsciiHi, out RootAcceptsNonAscii, out RootAcceptsEnd);
        RootStacks = rootStacks;
    }

    /// <summary>Parse and compile a GBNF grammar string with the given root rule name. A <see cref="FormatException"/> reports a syntax error, left recursion and a grammar that needs too much memory.</summary>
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
        private readonly List<string> _ruleNames = []; // For messages. A group or a repetition has the name of its rule.
        private string _currentRule;
        private int _groupDepth;
        private long _requiredCopies;
        private long _optionalCopies;
        private readonly List<(int RuleId, Element Item, int Min, int Optional, bool Unbounded)> _largeRepetitions = []; // See CompleteLargeRepetitions

        // Each group uses the stack of the thread. llama.cpp has the same limit.
        private const int MaxGroupDepth = 256;

        // A repetition with a count copies its item, thus a few characters could use all memory. These limits are for the complete grammar.
        private const int MaxRequiredCopies = 1 << 20; // Each copy is one element.
        private const int MaxOptionalCopies = 1 << 17; // Each copy is a rule, which needs 10 times as much memory as an element.
        private const int ManyCopies = 2000;           // llama.cpp drops a larger upper limit, and rejects a larger minimum.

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

            CompleteLargeRepetitions();
            var compiled = Compile();
            var recursive = GbnfLeftRecursion.Find(compiled, rootId, out var canBeEmpty, out var groups);
            if (recursive >= 0)
                throw new FormatException($"Unsupported GBNF grammar: left recursion in rule '{_ruleNames[recursive]}'. A rule must read a character before it refers to itself, and a repeated item must not have an empty alternative.");
            return new GbnfGrammar(compiled, rootId, canBeEmpty, groups);
        }

        private Element[][] Compile()
        {
            var compiled = new Element[_rules.Count][];
            for (var i = 0; i < _rules.Count; i++)
            {
                if (_rules[i].Count == 0)
                    throw new FormatException($"GBNF rule '{_ruleNames[i]}' was referenced but never defined.");
                compiled[i] = _rules[i].ToArray();
            }
            return compiled;
        }

        /// <summary>
        /// Write the rules for more than 2000 copies, now that the rules that can be empty are known. For an item that can be empty, a text can end in each of the copies, so the test
        /// of a token would need much time. Thus an upper limit above 2000 is no limit for such an item, as in llama.cpp. A minimum has no effect, because each copy can be empty.
        /// </summary>
        private void CompleteLargeRepetitions()
        {
            if (_largeRepetitions.Count == 0) return;
            var canBeEmpty = GbnfLeftRecursion.FindEmptyRules(Compile()).CanBeEmpty;
            foreach (var (ruleId, item, min, optional, unbounded) in _largeRepetitions)
            {
                _currentRule = _ruleNames[ruleId];
                var rule = new List<Element>();
                if (canBeEmpty[item.Value]) AddCopies(rule, [item], min: 0, optional: 0, unbounded: true);
                else AddCopies(rule, [item], min, optional, unbounded);
                rule.Add(new Element(ElementType.End, 0));
                _rules[ruleId] = rule;
            }
        }

        private int GetSymbolId(string name)
        {
            if (_symbolIds.TryGetValue(name, out var id)) return id;
            id = _rules.Count;
            _symbolIds[name] = id;
            _rules.Add([]);
            _ruleNames.Add(name);
            return id;
        }

        private int AllocateSyntheticRule()
        {
            var id = _rules.Count;
            _rules.Add([]);
            _ruleNames.Add(_currentRule);
            return id;
        }

        private void ParseRule()
        {
            var name = _currentRule = ParseIdent();
            SkipWsInline();
            if (!Consume("::="))
                throw new FormatException($"Expected '::=' after rule '{name}' at offset {_pos}.");
            SkipWsAndComments(allowNewline: true);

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
                var ch = _src[_pos];
                if (ch is '|' or ')' or '\r' or '\n') break;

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
                    if (++_groupDepth > MaxGroupDepth)
                        throw new FormatException($"More than {MaxGroupDepth} nested groups in GBNF at offset {_pos}.");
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
                    _groupDepth--;
                    outRule.Add(new Element(ElementType.RuleRef, (uint)subId));
                }
                else if (ch == '.')
                {
                    _pos++;
                    outRule.Add(new Element(ElementType.CharNot, 0)); // Any character. A text never has the zero character.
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

                // Parse optional postfix repetition quantifiers (*, +, ?, {m}, {m,n}, {m,}). As in llama.cpp, white space can precede each of them, and in a group also line ends.
                do SkipWsAndComments(allowNewline: isNested);
                while (TryApplyQuantifier(outRule, startIdx, isNested));
            }
        }

        private bool TryApplyQuantifier(List<Element> outRule, int startIdx, bool isNested)
        {
            if (_pos >= _src.Length) return false;
            var ch = _src[_pos];
            if (ch is not ('*' or '+' or '?' or '{')) return false;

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
                // The item, then a rule for any number of further copies. llama.cpp copies the item into that rule. Here, that rule goes back to the first one,
                // because each level of a nested text can multiply the number of stacks when the item is at two positions.
                var subId = AllocateSyntheticRule();
                var restId = AllocateSyntheticRule();
                _rules[subId] = [.. item, new Element(ElementType.RuleRef, (uint)restId), new Element(ElementType.End, 0)];
                _rules[restId] = [new Element(ElementType.RuleRef, (uint)subId), new Element(ElementType.Alt, 0), new Element(ElementType.End, 0)];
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
                SkipWsAndComments(allowNewline: isNested);
                var min = ParseInt();
                var max = min;
                var unbounded = false;
                SkipWsAndComments(allowNewline: isNested);
                if (Consume(","))
                {
                    SkipWsAndComments(allowNewline: isNested);
                    if (_pos < _src.Length && _src[_pos] == '}')
                        unbounded = true;
                    else
                        max = ParseInt();
                }
                SkipWsAndComments(allowNewline: isNested);
                if (!Consume("}"))
                    throw new FormatException($"Expected '}}' in repetition quantifier at offset {_pos}.");

                // llama.cpp drops each upper limit above 2000. For an item that always reads a character, a limit is dropped here only when it needs more than 2000 optional
                // copies, and these do not fit in the first half of the space. Thus the large limits cannot take all space from the smaller ones, which are never dropped.
                var optional = (long)Math.Max(0, max - min);
                if (optional > ManyCopies && _optionalCopies + optional > MaxOptionalCopies / 2)
                {
                    unbounded = true;
                    optional = 0;
                }

                _requiredCopies += min;
                _optionalCopies += optional;
                if (_requiredCopies > MaxRequiredCopies || _optionalCopies > MaxOptionalCopies)
                    throw new FormatException($"The repetition in GBNF is too large at offset {_pos}.");

                outRule.RemoveRange(startIdx, itemLen);
                if (itemLen > 1)
                {
                    // A copy is a reference to the item, thus a character class with many ranges needs no more memory than one character.
                    var itemId = AllocateSyntheticRule();
                    _rules[itemId] = [.. item, new Element(ElementType.End, 0)];
                    item = [new Element(ElementType.RuleRef, (uint)itemId)];
                }
                if (Math.Max(min, max) > ManyCopies && item is [{ Type: ElementType.RuleRef }])
                {
                    // Until the rule is complete, it can be empty in the same cases as the repetition.
                    var largeId = AllocateSyntheticRule();
                    _rules[largeId] = min > 0 ? [item[0], new Element(ElementType.End, 0)] : [item[0], new Element(ElementType.Alt, 0), new Element(ElementType.End, 0)];
                    _largeRepetitions.Add((largeId, item[0], min, (int)optional, unbounded));
                    outRule.Add(new Element(ElementType.RuleRef, (uint)largeId));
                    return true;
                }
                AddCopies(outRule, item, min, (int)optional, unbounded);
            }
            return true;
        }

        private void AddCopies(List<Element> outRule, Element[] item, int min, int optional, bool unbounded)
        {
            // Emit `min` mandatory copies.
            for (var i = 0; i < min; i++)
                outRule.AddRange(item);

            if (unbounded)
            {
                var starId = AllocateSyntheticRule();
                var sub = new List<Element>(item.Length + 4);
                sub.AddRange(item);
                sub.Add(new Element(ElementType.RuleRef, (uint)starId));
                sub.Add(new Element(ElementType.Alt, 0));
                sub.Add(new Element(ElementType.End, 0));
                _rules[starId] = sub;
                outRule.Add(new Element(ElementType.RuleRef, (uint)starId));
            }
            else if (optional > 0)
            {
                // Build right-nested optional chain for the optional repetitions (matches llama.cpp).
                var optId = -1;
                for (var i = 0; i < optional; i++)
                {
                    var curId = AllocateSyntheticRule();
                    var sub = new List<Element>(item.Length + 4);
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
            return int.TryParse(_src.AsSpan(start, _pos - start), CultureInfo.InvariantCulture, out var value) ? value : int.MaxValue;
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
            while (_pos < _src.Length && _src[_pos] is not ('\r' or '\n')) _pos++;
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

/// <summary>
/// Mutable incremental grammar acceptance state supporting zero-allocation token probing, cloning, and reset. <see cref="AcceptUtf8"/> gives a <see cref="FormatException"/>
/// for a text that needs too much memory or time. A test of a token does this only when all tests since the last accepted text need too much time.
/// </summary>
public sealed partial class GbnfState
{
    internal sealed class StackArena
    {
        // Only a grammar with very many positions at one place of the text reaches these limits.
        public const int MaxStacks = 1 << 20;
        public const int MaxFrames = 1 << 22;

        public int[] Frames; // Each frame is the position of an element of the grammar.
        public int[] Offsets;
        public int[] Lengths;
        public ulong[] Hashes;
        public int StackCount;
        public int FrameCount;
        private int[] _index = []; // Hash table of the stacks that TryPush added: the number of the stack + 1, or 0

        public StackArena(int stackCap = 16, int frameCap = 64)
        {
            Frames = new int[frameCap];
            Offsets = new int[stackCap];
            Lengths = new int[stackCap];
            Hashes = new ulong[stackCap];
        }

        public void Clear()
        {
            // A state with many stacks makes the table large. After that it is faster to remove the few stacks of a small state than to clear the table.
            if (_index.Length <= 64 * (StackCount + 1)) Array.Clear(_index);
            else
            {
                for (var i = 0; i < StackCount; i++)
                    for (var slot = (int)Hashes[i] & (_index.Length - 1); _index[slot] != 0; slot = (slot + 1) & (_index.Length - 1))
                        _index[slot] = 0;
            }
            StackCount = 0;
            FrameCount = 0;
        }

        public void CopyFrom(StackArena src)
        {
            Clear();
            var sc = src.StackCount;
            var fc = src.FrameCount;
            if (Offsets.Length < sc)
            {
                var newCap = Math.Max(sc, Offsets.Length * 2);
                Offsets = new int[newCap];
                Lengths = new int[newCap];
                Hashes = new ulong[newCap];
            }
            if (Frames.Length < fc)
                Frames = new int[Math.Max(fc, Frames.Length * 2)];
            if (fc > 0) Array.Copy(src.Frames, 0, Frames, 0, fc);
            if (sc > 0)
            {
                Array.Copy(src.Offsets, 0, Offsets, 0, sc);
                Array.Copy(src.Lengths, 0, Lengths, 0, sc);
                Array.Copy(src.Hashes, 0, Hashes, 0, sc);
            }
            StackCount = sc;
            FrameCount = fc;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void EnsureStackSlot()
        {
            if (StackCount == Offsets.Length) GrowStacks();
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private void GrowStacks()
        {
            var newCap = Offsets.Length * 2;
            Array.Resize(ref Offsets, newCap);
            Array.Resize(ref Lengths, newCap);
            Array.Resize(ref Hashes, newCap);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void EnsureFrames(int extra)
        {
            if (FrameCount + extra > Frames.Length) GrowFrames(FrameCount + extra);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private void GrowFrames(int needed) => Array.Resize(ref Frames, Math.Max(needed, Frames.Length * 2));

        /// <summary>False when the arena would need too much memory with these additional stacks.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool HasRoom(int stacks, int length, int maxStacks = MaxStacks) => StackCount + stacks <= maxStacks && FrameCount + (long)stacks * length <= MaxFrames;

        public static FormatException TooAmbiguous(string resource = "memory") =>
            new($"The GBNF grammar needs too much {resource}, because too many alternatives are possible at one position of the text.");

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void PushRaw(ReadOnlySpan<int> frames)
        {
            var len = frames.Length;
            EnsureStackSlot();
            EnsureFrames(len);
            var off = FrameCount;
            frames.CopyTo(Frames.AsSpan(off, len));
            var idx = StackCount++;
            Offsets[idx] = off;
            Lengths[idx] = len;
            FrameCount = off + len;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void PushRawWithAppend(ReadOnlySpan<int> prefix, int extraFrame)
        {
            var len = prefix.Length;
            EnsureStackSlot();
            EnsureFrames(len + 1);
            var off = FrameCount;
            prefix.CopyTo(Frames.AsSpan(off, len));
            Frames[off + len] = extraFrame;
            var idx = StackCount++;
            Offsets[idx] = off;
            Lengths[idx] = len + 1;
            FrameCount = off + len + 1;
        }

        /// <summary>Add a stack, unless it is already there. Returns false in that case.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool TryPush(ReadOnlySpan<int> frames)
        {
            var count = StackCount;
            return FindOrPush(frames) == count;
        }

        /// <summary>The number of a stack, which is added when it is not there yet. Only the stacks that this method added are found.</summary>
        public int FindOrPush(ReadOnlySpan<int> frames)
        {
            if (_index.Length <= 2 * StackCount) GrowIndex();
            Push(frames);
            var last = StackCount - 1;
            var hash = Hashes[last];
            var slot = (int)hash & (_index.Length - 1);
            while (_index[slot] != 0)
            {
                var other = _index[slot] - 1;
                if (Hashes[other] == hash && Frames.AsSpan(Offsets[other], Lengths[other]).SequenceEqual(frames))
                {
                    StackCount = last;
                    FrameCount = Offsets[last];
                    return other;
                }
                slot = (slot + 1) & (_index.Length - 1);
            }
            _index[slot] = StackCount;
            return last;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private void GrowIndex()
        {
            _index = new int[Math.Max(64, 2 * _index.Length)];
            for (var i = 0; i < StackCount; i++)
            {
                var slot = (int)Hashes[i] & (_index.Length - 1);
                while (_index[slot] != 0) slot = (slot + 1) & (_index.Length - 1);
                _index[slot] = i + 1;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Push(ReadOnlySpan<int> frames)
        {
            var len = frames.Length;
            EnsureStackSlot();
            EnsureFrames(len);
            var off = FrameCount;
            var hash = 14695981039346656037UL;
            ref int dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(Frames), (nuint)off);
            ref int src = ref MemoryMarshal.GetReference(frames);
            for (var i = 0; i < len; i++)
            {
                var f = Unsafe.Add(ref src, (nuint)i);
                Unsafe.Add(ref dst, (nuint)i) = f;
                hash = (hash ^ (uint)f) * 1099511628211UL;
            }
            var idx = StackCount++;
            Offsets[idx] = off;
            Lengths[idx] = len;
            Hashes[idx] = hash;
            FrameCount = off + len;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void PushWithAppend(ReadOnlySpan<int> prefix, int extraFrame)
        {
            var len = prefix.Length;
            EnsureStackSlot();
            EnsureFrames(len + 1);
            var off = FrameCount;
            var hash = 14695981039346656037UL;
            ref int dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(Frames), (nuint)off);
            ref int src = ref MemoryMarshal.GetReference(prefix);
            for (var i = 0; i < len; i++)
            {
                var f = Unsafe.Add(ref src, (nuint)i);
                Unsafe.Add(ref dst, (nuint)i) = f;
                hash = (hash ^ (uint)f) * 1099511628211UL;
            }
            Unsafe.Add(ref dst, (nuint)len) = extraFrame;
            hash = (hash ^ (uint)extraFrame) * 1099511628211UL;
            var idx = StackCount++;
            Offsets[idx] = off;
            Lengths[idx] = len + 1;
            Hashes[idx] = hash;
            FrameCount = off + len + 1;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void PushWithTopReplaced(ReadOnlySpan<int> frames, int newTop)
        {
            var len = frames.Length;
            EnsureStackSlot();
            EnsureFrames(len);
            var off = FrameCount;
            var hash = 14695981039346656037UL;
            ref int dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(Frames), (nuint)off);
            ref int src = ref MemoryMarshal.GetReference(frames);
            var last = len - 1;
            for (var i = 0; i < last; i++)
            {
                var f = Unsafe.Add(ref src, (nuint)i);
                Unsafe.Add(ref dst, (nuint)i) = f;
                hash = (hash ^ (uint)f) * 1099511628211UL;
            }
            Unsafe.Add(ref dst, (nuint)last) = newTop;
            hash = (hash ^ (uint)newTop) * 1099511628211UL;
            var idx = StackCount++;
            Offsets[idx] = off;
            Lengths[idx] = len;
            Hashes[idx] = hash;
            FrameCount = off + len;
        }
    }

    /// <summary>
    /// A state with more stacks than this has the form of <see cref="GbnfSharedStacks"/>, because each level of an ambiguous nested grammar multiplies the number of stacks.
    /// One stack after the other is the fastest way while they are few.
    /// </summary>
    private const int FewStacks = 512;

    /// <summary>
    /// The number of positions that the tests for one choice of a token can examine, and again the acceptance of this token. Each needs 10 to 100 ns, so a request cannot use a thread for
    /// minutes. The sample grammars of llama.cpp need less than a hundredth of this, also when all tokens are tested.
    /// </summary>
    internal const long MaxWork = 1L << 26;

    private readonly GbnfGrammar _grammar;
    private StackArena _cur;
    private bool _isShared; // _cur has the form of GbnfSharedStacks. This stays until the next reset
    private StackArena _probeA;
    private StackArena _probeB;
    private StackArena _work;
    private readonly StackArena _visited = new(16, 64);
    private ulong _asciiLo;
    private ulong _asciiHi;
    private bool _acceptsNonAscii;
    private bool _acceptsEnd;
    private int _pendingUtf8Needed;
    private uint _pendingUtf8Codepoint;
    private long _workLimit = MaxWork;
    private long _workLeft = MaxWork; // Negative when the limit is exceeded

    internal long WorkLimit
    {
        get => _workLimit;
        set => _workLeft = _workLimit = value;
    }

    internal GbnfState(GbnfGrammar grammar)
    {
        _grammar = grammar;
        _cur = new StackArena(16, 64);
        _probeA = new StackArena(16, 64);
        _probeB = new StackArena(16, 64);
        _work = new StackArena(16, 64);
        Reset();
    }

    private GbnfState(GbnfGrammar grammar, StackArena cur, GbnfSharedStacks shared, ulong asciiLo, ulong asciiHi, bool acceptsNonAscii, bool acceptsEnd, int pendingNeeded, uint pendingCp)
    {
        _grammar = grammar;
        _cur = new StackArena(Math.Max(16, cur.StackCount), Math.Max(64, cur.FrameCount));
        _probeA = new StackArena(16, 64);
        _probeB = new StackArena(16, 64);
        _work = new StackArena(16, 64);
        SetStacks(cur, shared);
        _asciiLo = asciiLo;
        _asciiHi = asciiHi;
        _acceptsNonAscii = acceptsNonAscii;
        _acceptsEnd = acceptsEnd;
        _pendingUtf8Needed = pendingNeeded;
        _pendingUtf8Codepoint = pendingCp;
    }

    /// <summary>True if the current grammar state can validly terminate (end-of-generation).</summary>
    public bool CanTerminate => _pendingUtf8Needed == 0 && _acceptsEnd;

    internal bool IsAligned => _pendingUtf8Needed == 0;
    internal ulong AsciiLo => _asciiLo;
    internal ulong AsciiHi => _asciiHi;
    internal bool AcceptsNonAscii => _acceptsNonAscii;

    /// <summary>Clone this grammar state for an independent concurrent batch slot without reparsing GBNF.</summary>
    public GbnfState Clone() =>
        new(_grammar, _cur, _isShared ? _sharedStacks : null, _asciiLo, _asciiHi, _acceptsNonAscii, _acceptsEnd, _pendingUtf8Needed, _pendingUtf8Codepoint) { WorkLimit = _workLimit };

    /// <summary>Reset grammar state back to the root rule in O(1) via pre-expanded grammar cache.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Reset()
    {
        SetStacks(_grammar.RootStacks, _grammar.RootSharedStacks);
        _asciiLo = _grammar.RootAsciiLo;
        _asciiHi = _grammar.RootAsciiHi;
        _acceptsNonAscii = _grammar.RootAcceptsNonAscii;
        _acceptsEnd = _grammar.RootAcceptsEnd;
        _pendingUtf8Needed = 0;
        _pendingUtf8Codepoint = 0;
        _workLeft = _workLimit;
    }

    /// <summary>Copy the stacks of the grammar or of another state. When they have shared parts, these are in <paramref name="shared"/>. Otherwise it is null.</summary>
    private void SetStacks(StackArena stacks, GbnfSharedStacks shared)
    {
        _cur.CopyFrom(stacks);
        _node = null;
        _isShared = shared != null;
        if (!_isShared) return;
        _sharedStacks = shared;
        ClearNodes(); // This also gives the state its own copy of the shared parts.
    }

    /// <summary>
    /// Test whether appending raw UTF-8 token bytes <paramref name="utf8"/> keeps at least one valid grammar path alive. The result is also true for a token that
    /// <see cref="AcceptUtf8"/> rejects because it needs too much memory, so that only the choice of this token ends the text.
    /// </summary>
    /// <exception cref="FormatException">The tests since the last accepted text need too much time.</exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public bool CanAcceptUtf8(ReadOnlySpan<byte> utf8)
    {
        var len = utf8.Length;
        if (len == 0) return _cur.StackCount > 0 || _acceptsEnd;

        // Ultra-fast first-byte bitmap check when aligned on a UTF-8 codepoint boundary.
        if (_pendingUtf8Needed == 0)
        {
            var b0 = utf8[0];
            if (b0 < 64) { if ((_asciiLo & (1UL << b0)) == 0) return false; }
            else if (b0 < 128) { if ((_asciiHi & (1UL << (b0 - 64))) == 0) return false; }
            else if (!_acceptsNonAscii) return false;

            // Fast single-ASCII-byte token path (zero stepping!).
            if (len == 1 && b0 < 128)
                return true;
        }

        if (_workLeft < 0) throw StackArena.TooAmbiguous("time");
        if (!_isShared && _node?.Shared == null && TestEachStack(utf8) is { } accepted) return accepted;
        return TestNodes(utf8) ?? TestByAcceptance(utf8);
    }

    /// <summary>The result of the test of a token, or null when a step has too many stacks.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private bool? TestEachStack(ReadOnlySpan<byte> utf8)
    {
        // Multi-byte token: ping-pong between preallocated _probeA and _probeB with 0 heap allocations!
        var len = utf8.Length;
        var src = _cur;
        var dst = _probeA;
        var owned = false;
        var needed = _pendingUtf8Needed;
        var cp = _pendingUtf8Codepoint;

        ref byte utf8Ref = ref MemoryMarshal.GetReference(utf8);
        for (var i = 0; i < len; i++)
        {
            if (!TryAddByte(Unsafe.Add(ref utf8Ref, (nuint)i), ref needed, ref cp)) return false;
            if (needed > 0) continue;
            if (!StepCodepointArena(src, dst, cp)) return null;
            if (dst.StackCount == 0) return false;
            src = dst;
            dst = ReferenceEquals(dst, _probeA) ? _probeB : _probeA;
            owned = true;
        }

        if (needed > 0)
            return owned ? AnyAcceptsNonAscii(src) : _acceptsNonAscii;
        return true;
    }

    /// <summary>Add a byte to an incomplete character, or start the next one. The character is complete when no more bytes are needed. Returns false for a byte that is not possible here.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryAddByte(byte b, ref int needed, ref uint cp)
    {
        if (needed > 0)
        {
            if ((b & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (uint)(b & 0x3F);
            needed--;
        }
        else if (b < 0x80) cp = b;
        else if (b is >= 0xC2 and < 0xE0) { cp = (uint)(b & 0x1F); needed = 1; } // C0 and C1 could only start an ASCII character, which has one byte.
        else if ((b & 0xF0) == 0xE0) { cp = (uint)(b & 0x0F); needed = 2; }
        else if ((b & 0xF8) == 0xF0) { cp = (uint)(b & 0x07); needed = 3; }
        else return false;
        return true;
    }

    /// <summary>Advance this grammar state by consuming raw UTF-8 bytes <paramref name="utf8"/>.</summary>
    public void AcceptUtf8(ReadOnlySpan<byte> utf8)
    {
        _workLeft = _workLimit;
        AcceptBytes(utf8);
        _workLeft = _workLimit;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void AcceptBytes(ReadOnlySpan<byte> utf8)
    {
        var len = utf8.Length;
        if (len == 0) return;

        ref byte utf8Ref = ref MemoryMarshal.GetReference(utf8);
        for (var i = 0; i < len; i++)
        {
            var b = Unsafe.Add(ref utf8Ref, (nuint)i);
            if (_pendingUtf8Needed == 0)
            {
                if (b < 0x80) Accept(b);
                else if ((b & 0xE0) == 0xC0) { _pendingUtf8Codepoint = (uint)(b & 0x1F); _pendingUtf8Needed = 1; }
                else if ((b & 0xF0) == 0xE0) { _pendingUtf8Codepoint = (uint)(b & 0x0F); _pendingUtf8Needed = 2; }
                else if ((b & 0xF8) == 0xF0) { _pendingUtf8Codepoint = (uint)(b & 0x07); _pendingUtf8Needed = 3; }
            }
            else
            {
                if ((b & 0xC0) != 0x80) { _pendingUtf8Needed = 0; continue; }
                _pendingUtf8Codepoint = (_pendingUtf8Codepoint << 6) | (uint)(b & 0x3F);
                _pendingUtf8Needed--;
                if (_pendingUtf8Needed == 0) Accept(_pendingUtf8Codepoint);
            }
        }

        ComputeFirstCharMaskStatic(_grammar.CharClasses, _cur, out _asciiLo, out _asciiHi, out _acceptsNonAscii, out _acceptsEnd);
    }

    private void Accept(uint cp)
    {
        _node = null;
        if ((_isShared || !StepCodepointArena(_cur, _probeA, cp)) && !TryStepShared(cp))
        {
            // The earlier states need the space.
            ClearNodes();
            if (!TryStepShared(cp)) throw StackArena.TooAmbiguous(_workLeft < 0 ? "time" : "memory");
        }
        (_cur, _probeA) = (_probeA, _cur);
    }

    /// <summary>Write the state after one more character to _probeA, in the form with shared stacks. Returns false when this needs too much memory.</summary>
    private bool TryStepShared(uint cp)
    {
        if (!_isShared)
        {
            _sharedStacks ??= new GbnfSharedStacks(_grammar);
            if (!_sharedStacks.TryShare(_cur, _probeA, ref _workLeft)) return false;
            (_cur, _probeA) = (_probeA, _cur);
            _isShared = true;
        }
        return _sharedStacks.TryStep(_cur, _probeA, cp, ref _workLeft);
    }

    /// <summary>Write the stacks of <paramref name="src"/> after one more character to <paramref name="dst"/>. Returns false when these are too many.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private bool StepCodepointArena(StackArena src, StackArena dst, uint cp)
    {
        dst.Clear();
        var elements = _grammar.Elements;
        var charClasses = _grammar.CharClasses;
        var ruleAlts = _grammar.RuleAlts;
        var frames = src.Frames;
        var offsets = src.Offsets;
        var lengths = src.Lengths;
        var count = src.StackCount;
        var work = _work;
        var visited = _visited;
        visited.Clear();

        Span<int> tmpBuf = stackalloc int[64];

        for (var i = 0; i < count; i++)
        {
            var slen = lengths[i];
            if (slen == 0) continue;

            var soff = offsets[i];
            var top = frames[soff + slen - 1];

            ref readonly var info = ref charClasses[top];
            if (!MatchesCharClassFast(elements, top, in info, cp)) continue;

            // Advance top frame past the matched char class and expand into dst (zero allocations).
            var stackSpan = frames.AsSpan(soff, slen);
            if (slen <= tmpBuf.Length)
            {
                stackSpan[..(slen - 1)].CopyTo(tmpBuf);
                tmpBuf[slen - 1] = info.NextOffset;
                if (!ExpandStackStatic(elements, ruleAlts, tmpBuf[..slen], dst, work, visited)) return false;
            }
            else
            {
                var big = new int[slen];
                stackSpan[..(slen - 1)].CopyTo(big);
                big[slen - 1] = info.NextOffset;
                if (!ExpandStackStatic(elements, ruleAlts, big, dst, work, visited)) return false;
            }
        }
        _workLeft -= count + visited.StackCount + dst.StackCount;
        return true;
    }

    /// <summary>
    /// Add all stacks to <paramref name="outStacks"/> that follow from the initial stack without a character. Each of them is empty or has a terminal on top.
    /// <paramref name="visited"/> holds the stacks that are already expanded into <paramref name="outStacks"/>. Returns false when one of the two would have more than
    /// <see cref="FewStacks"/> stacks, or would need too much memory.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static bool ExpandStackStatic(GbnfGrammar.Element[] elements, int[][] ruleAlts, ReadOnlySpan<int> initialStack, StackArena outStacks, StackArena work, StackArena visited)
    {
        work.Clear();
        int[] heapCur = null;
        int curLen = initialStack.Length;
        Span<int> curSpan = curLen <= 64 ? stackalloc int[64] : (heapCur = new int[curLen * 2]);
        initialStack.CopyTo(curSpan);

        while (true)
        {
            // Expand the current stack in-place on L1 stack memory for single-alt RuleRefs and rule pops;
            // only push sibling alternatives (a >= 1) onto the unhashed LIFO work arena!
            while (true)
            {
                if (curLen == 0)
                {
                    outStacks.TryPush([]);
                    break;
                }

                var top = curSpan[curLen - 1];
                var elem = elements[top];

                if (elem.Type is GbnfGrammar.ElementType.End or GbnfGrammar.ElementType.Alt)
                {
                    curLen--;
                    continue;
                }

                if (elem.Type == GbnfGrammar.ElementType.RuleRef)
                {
                    // A repeated item that can be empty comes back to the same stack, and an ambiguous grammar reaches a stack in many ways.
                    if (!visited.HasRoom(1, curLen, FewStacks)) return false;
                    if (!visited.TryPush(curSpan.Slice(0, curLen))) break;

                    // The rest of the alternative waits below the rule. Without a rest there is no frame, so a repetition does not make the stack deeper.
                    if (elements[top + 1].Type is GbnfGrammar.ElementType.End or GbnfGrammar.ElementType.Alt) curLen--;
                    else curSpan[curLen - 1] = top + 1;

                    // Push sibling alternatives (1..N-1) onto unhashed LIFO work arena, then follow alt 0 in-place!
                    var targetAlts = ruleAlts[elem.Value];
                    if (targetAlts.Length > 1)
                    {
                        if (!work.HasRoom(targetAlts.Length, curLen + 1)) return false;
                        var curSlice = curSpan.Slice(0, curLen);
                        for (var a = targetAlts.Length - 1; a >= 1; a--)
                            work.PushRawWithAppend(curSlice, targetAlts[a]);
                    }

                    if (curLen == curSpan.Length)
                    {
                        var bigger = new int[curLen * 2];
                        curSpan.Slice(0, curLen).CopyTo(bigger);
                        heapCur = bigger;
                        curSpan = heapCur;
                    }
                    curSpan[curLen++] = targetAlts[0];
                    continue;
                }

                // Top is a terminal Char / CharNot element — ready to accept input.
                if (!outStacks.HasRoom(1, curLen, FewStacks)) return false;
                outStacks.TryPush(curSpan.Slice(0, curLen));
                break;
            }

            if (work.StackCount == 0) return true;
            var topIdx = --work.StackCount;
            curLen = work.Lengths[topIdx];
            var curOff = work.Offsets[topIdx];
            work.FrameCount = curOff; // strict LIFO reclaim
            if (curLen > curSpan.Length)
            {
                heapCur = new int[Math.Max(curLen * 2, 128)];
                curSpan = heapCur;
            }
            if (curLen > 0)
                work.Frames.AsSpan(curOff, curLen).CopyTo(curSpan);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ComputeFirstCharMaskStatic(
        GbnfGrammar.CharClassInfo[] charClasses, StackArena stacks,
        out ulong asciiLo, out ulong asciiHi, out bool acceptsNonAscii, out bool acceptsEnd)
    {
        ulong lo = 0, hi = 0;
        var nonAscii = false;
        var end = false;
        var frames = stacks.Frames;
        var offsets = stacks.Offsets;
        var lengths = stacks.Lengths;
        var count = stacks.StackCount;

        for (var i = 0; i < count; i++)
        {
            var slen = lengths[i];
            if (slen == 0) { end = true; continue; }
            var top = frames[offsets[i] + slen - 1];
            ref readonly var info = ref charClasses[top];
            lo |= info.AsciiLo;
            hi |= info.AsciiHi;
            nonAscii |= info.AcceptsNonAscii;
        }

        asciiLo = lo;
        asciiHi = hi;
        acceptsNonAscii = nonAscii;
        acceptsEnd = end;
    }

    private bool AnyAcceptsNonAscii(StackArena stacks)
    {
        var charClasses = _grammar.CharClasses;
        var frames = stacks.Frames;
        var offsets = stacks.Offsets;
        var lengths = stacks.Lengths;
        var count = stacks.StackCount;
        for (var i = 0; i < count; i++)
        {
            var slen = lengths[i];
            if (slen == 0) continue;
            var top = frames[offsets[i] + slen - 1];
            if (charClasses[top].AcceptsNonAscii) return true;
        }
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool MatchesCharClassFast(GbnfGrammar.Element[] elements, int position, in GbnfGrammar.CharClassInfo info, uint cp)
    {
        if (cp < 128u)
        {
            var word = cp < 64u ? info.AsciiLo : info.AsciiHi;
            return ((word >> (int)(cp & 63u)) & 1UL) != 0UL;
        }
        if (!info.HasNonAsciiRanges)
            return info.Negated;
        return MatchesNonAsciiSlow(elements, position, info.Negated, cp);
    }

    private static bool MatchesNonAsciiSlow(GbnfGrammar.Element[] elements, int position, bool negated, uint cp)
    {
        var matched = false;
        var idx = position;
        while (idx < elements.Length)
        {
            var e = elements[idx];
            if (idx > position && e.Type != GbnfGrammar.ElementType.CharAlt) break;
            var start = e.Value;
            var end = start;
            if (idx + 1 < elements.Length && elements[idx + 1].Type == GbnfGrammar.ElementType.CharRngUpper)
            {
                end = elements[idx + 1].Value;
                idx += 2;
            }
            else idx++;

            if (cp >= start && cp <= end) matched = true;
        }
        return negated ? !matched : matched;
    }
}
