// Purpose: pure-C# llama.cpp-compatible GBNF grammar parser and incremental UTF-8 stack acceptor.
// Responsibilities: compile GBNF grammar strings once into compact rule IR, test candidate UTF-8 token pieces with ASCII first-byte fast rejection, and clone/reset state across turns and batch slots.
// Design intent: replaces llama.cpp's native GBNF sampler with zero P/Invoke overhead while supporting arbitrary GBNF rules including structured JSON grammars.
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

    internal readonly Element[][] Rules;
    internal readonly CharClassInfo[][] CharClasses;
    internal readonly int[][] RuleAlts;
    internal readonly int RootRuleId;
    internal readonly GbnfState.StackArena RootStacks;
    internal readonly ulong RootAsciiLo;
    internal readonly ulong RootAsciiHi;
    internal readonly bool RootAcceptsNonAscii;
    internal readonly bool RootAcceptsEnd;

    private GbnfGrammar(Element[][] rules, int rootRuleId)
    {
        Rules = rules;
        RootRuleId = rootRuleId;
        var ruleCount = rules.Length;
        CharClasses = new CharClassInfo[ruleCount][];
        RuleAlts = new int[ruleCount][];

        var altsScratch = new List<int>(8);
        for (var r = 0; r < ruleCount; r++)
        {
            var rule = rules[r];
            var cc = new CharClassInfo[rule.Length];
            CharClasses[r] = cc;

            // Precompute all alternative start offsets for O(1) RuleRef expansion.
            altsScratch.Clear();
            var off = 0;
            while (true)
            {
                altsScratch.Add(off);
                while (rule[off].Type is not (ElementType.Alt or ElementType.End)) off++;
                if (rule[off].Type == ElementType.End) break;
                off++;
            }
            RuleAlts[r] = altsScratch.ToArray();

            // Precompute 128-bit ASCII bitmasks & nextOffsets for every Char/CharNot element.
            for (var i = 0; i < rule.Length; i++)
            {
                var t = rule[i].Type;
                if (t is not (ElementType.Char or ElementType.CharNot)) continue;
                var negated = t == ElementType.CharNot;
                ulong lo = 0, hi = 0;
                var hasNonAscii = false;
                var idx = i;
                while (idx < rule.Length)
                {
                    var e = rule[idx];
                    if (idx > i && e.Type != ElementType.CharAlt) break;
                    var start = e.Value;
                    var end = start;
                    if (idx + 1 < rule.Length && rule[idx + 1].Type == ElementType.CharRngUpper)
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
                    if (end >= 128) hasNonAscii = true;
                }
                if (negated)
                    cc[i] = new CharClassInfo(~lo, ~hi, idx, acceptsNonAscii: true, hasNonAsciiRanges: hasNonAscii, negated: true);
                else
                    cc[i] = new CharClassInfo(lo, hi, idx, acceptsNonAscii: hasNonAscii, hasNonAsciiRanges: hasNonAscii, negated: false);
            }
        }

        // Pre-expand root stacks and first-char mask once so GbnfState.Reset() is a single flat array copy.
        var rootStacks = new GbnfState.StackArena(16, 64);
        var work = new GbnfState.StackArena(16, 64);
        var rootAlts = RuleAlts[rootRuleId];
        var rootRule = rules[rootRuleId];
        Span<int> seed = stackalloc int[1];
        for (var a = 0; a < rootAlts.Length; a++)
        {
            var altOff = rootAlts[a];
            if (rootRule[altOff].Type != ElementType.End)
            {
                seed[0] = (rootRuleId << 20) | altOff;
                GbnfState.ExpandStackStatic(rules, RuleAlts, seed, rootStacks, work);
            }
        }
        GbnfState.DeduplicateArena(rootStacks);
        GbnfState.ComputeFirstCharMaskStatic(CharClasses, rootStacks, out RootAsciiLo, out RootAsciiHi, out RootAcceptsNonAscii, out RootAcceptsEnd);
        RootStacks = rootStacks;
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

/// <summary>Mutable incremental grammar acceptance state supporting zero-allocation token probing, cloning, and reset.</summary>
public sealed partial class GbnfState
{
    // Each stack frame packs (RuleId << 20) | Offset into a single int for compact cache-friendly copying.
    private const int OffsetMask = (1 << 20) - 1;

    internal sealed class StackArena
    {
        public int[] Frames;
        public int[] Offsets;
        public int[] Lengths;
        public ulong[] Hashes;
        public int StackCount;
        public int FrameCount;

        public StackArena(int stackCap = 16, int frameCap = 64)
        {
            Frames = new int[frameCap];
            Offsets = new int[stackCap];
            Lengths = new int[stackCap];
            Hashes = new ulong[stackCap];
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Clear()
        {
            StackCount = 0;
            FrameCount = 0;
        }

        public void CopyFrom(StackArena src)
        {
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
        private void GrowFrames(int needed)
        {
            var newCap = Frames.Length * 2;
            while (newCap < needed) newCap *= 2;
            Array.Resize(ref Frames, newCap);
        }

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

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void PushEmpty()
        {
            EnsureStackSlot();
            var idx = StackCount++;
            Offsets[idx] = FrameCount;
            Lengths[idx] = 0;
            Hashes[idx] = 14695981039346656037UL;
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

    private readonly GbnfGrammar _grammar;
    private StackArena _cur;
    private StackArena _probeA;
    private StackArena _probeB;
    private StackArena _work;
    private ulong _asciiLo;
    private ulong _asciiHi;
    private bool _acceptsNonAscii;
    private bool _acceptsEnd;
    private int _pendingUtf8Needed;
    private uint _pendingUtf8Codepoint;

    /// <summary>Changes with each accepted input and each reset.</summary>
    internal int Version { get; private set; }

    internal GbnfState(GbnfGrammar grammar)
    {
        _grammar = grammar;
        _cur = new StackArena(16, 64);
        _probeA = new StackArena(16, 64);
        _probeB = new StackArena(16, 64);
        _work = new StackArena(16, 64);
        Reset();
    }

    private GbnfState(GbnfGrammar grammar, StackArena cur, ulong asciiLo, ulong asciiHi, bool acceptsNonAscii, bool acceptsEnd, int pendingNeeded, uint pendingCp)
    {
        _grammar = grammar;
        _cur = new StackArena(Math.Max(16, cur.StackCount), Math.Max(64, cur.FrameCount));
        _cur.CopyFrom(cur);
        _probeA = new StackArena(16, 64);
        _probeB = new StackArena(16, 64);
        _work = new StackArena(16, 64);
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
    public GbnfState Clone() => new(_grammar, _cur, _asciiLo, _asciiHi, _acceptsNonAscii, _acceptsEnd, _pendingUtf8Needed, _pendingUtf8Codepoint);

    /// <summary>Reset grammar state back to the root rule in O(1) via pre-expanded grammar cache.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Reset()
    {
        _cur.CopyFrom(_grammar.RootStacks);
        _asciiLo = _grammar.RootAsciiLo;
        _asciiHi = _grammar.RootAsciiHi;
        _acceptsNonAscii = _grammar.RootAcceptsNonAscii;
        _acceptsEnd = _grammar.RootAcceptsEnd;
        _pendingUtf8Needed = 0;
        _pendingUtf8Codepoint = 0;
        Version++;
    }

    /// <summary>Test whether appending raw UTF-8 token bytes <paramref name="utf8"/> keeps at least one valid grammar path alive.</summary>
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

        // Multi-byte token: ping-pong between preallocated _probeA and _probeB with 0 heap allocations!
        var src = _cur;
        var dst = _probeA;
        var owned = false;
        var needed = _pendingUtf8Needed;
        var cp = _pendingUtf8Codepoint;

        ref byte utf8Ref = ref MemoryMarshal.GetReference(utf8);
        for (var i = 0; i < len; i++)
        {
            var b = Unsafe.Add(ref utf8Ref, (nuint)i);
            if (needed == 0)
            {
                if (b < 0x80)
                {
                    var isLastByte = i == len - 1;
                    StepCodepointArena(src, dst, b, deduplicate: !isLastByte, out _);
                    if (dst.StackCount == 0) return false;
                    src = dst;
                    dst = ReferenceEquals(dst, _probeA) ? _probeB : _probeA;
                    owned = true;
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
                    var isLastByte = i == len - 1;
                    StepCodepointArena(src, dst, cp, deduplicate: !isLastByte, out _);
                    if (dst.StackCount == 0) return false;
                    src = dst;
                    dst = ReferenceEquals(dst, _probeA) ? _probeB : _probeA;
                    owned = true;
                }
            }
        }

        if (needed > 0)
            return owned ? AnyAcceptsNonAscii(src) : _acceptsNonAscii;
        return true;
    }

    /// <summary>Advance this grammar state by consuming raw UTF-8 bytes <paramref name="utf8"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void AcceptUtf8(ReadOnlySpan<byte> utf8)
    {
        var len = utf8.Length;
        if (len == 0) return;
        Version++;

        ref byte utf8Ref = ref MemoryMarshal.GetReference(utf8);
        for (var i = 0; i < len; i++)
        {
            var b = Unsafe.Add(ref utf8Ref, (nuint)i);
            if (_pendingUtf8Needed == 0)
            {
                if (b < 0x80)
                {
                    StepCodepointArena(_cur, _probeA, b, deduplicate: true, out var ended);
                    (_cur, _probeA) = (_probeA, _cur);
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
                    StepCodepointArena(_cur, _probeA, _pendingUtf8Codepoint, deduplicate: true, out var ended);
                    (_cur, _probeA) = (_probeA, _cur);
                    _acceptsEnd = ended;
                }
            }
        }

        ComputeFirstCharMaskStatic(_grammar.CharClasses, _cur, out _asciiLo, out _asciiHi, out _acceptsNonAscii, out _acceptsEnd);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void StepCodepointArena(StackArena src, StackArena dst, uint cp, bool deduplicate, out bool acceptsEnd)
    {
        dst.Clear();
        acceptsEnd = false;
        var rules = _grammar.Rules;
        var charClasses = _grammar.CharClasses;
        var ruleAlts = _grammar.RuleAlts;
        var frames = src.Frames;
        var offsets = src.Offsets;
        var lengths = src.Lengths;
        var count = src.StackCount;
        var work = _work;

        Span<int> tmpBuf = stackalloc int[64];

        for (var i = 0; i < count; i++)
        {
            var slen = lengths[i];
            if (slen == 0) continue;

            var soff = offsets[i];
            var top = frames[soff + slen - 1];
            var ruleId = top >> 20;
            var offset = top & OffsetMask;

            ref readonly var info = ref charClasses[ruleId][offset];
            if (!MatchesCharClassFast(rules[ruleId], offset, in info, cp)) continue;

            // Advance top frame past the matched char class and expand into dst (zero allocations).
            var stackSpan = frames.AsSpan(soff, slen);
            var advFrame = Pack(ruleId, info.NextOffset);
            if (slen <= tmpBuf.Length)
            {
                stackSpan[..(slen - 1)].CopyTo(tmpBuf);
                tmpBuf[slen - 1] = advFrame;
                ExpandStackStatic(rules, ruleAlts, tmpBuf[..slen], dst, work);
            }
            else
            {
                var big = new int[slen];
                stackSpan[..(slen - 1)].CopyTo(big);
                big[slen - 1] = advFrame;
                ExpandStackStatic(rules, ruleAlts, big, dst, work);
            }
        }

        if (deduplicate && dst.StackCount > 1)
            DeduplicateArena(dst);

        var dstLengths = dst.Lengths;
        for (var i = 0; i < dst.StackCount; i++)
            if (dstLengths[i] == 0) { acceptsEnd = true; break; }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ExpandStackStatic(GbnfGrammar.Element[][] rules, int[][] ruleAlts, ReadOnlySpan<int> initialStack, StackArena outStacks, StackArena work)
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
                    outStacks.PushEmpty();
                    break;
                }

                var top = curSpan[curLen - 1];
                var ruleId = top >> 20;
                var offset = top & OffsetMask;
                var elem = rules[ruleId][offset];

                if (elem.Type is GbnfGrammar.ElementType.End or GbnfGrammar.ElementType.Alt)
                {
                    if (curLen == 1)
                    {
                        outStacks.PushEmpty();
                        break;
                    }
                    curLen--;
                    var parent = curSpan[curLen - 1];
                    curSpan[curLen - 1] = Pack(parent >> 20, (parent & OffsetMask) + 1);
                    continue;
                }

                if (elem.Type == GbnfGrammar.ElementType.RuleRef)
                {
                    var targetRuleId = (int)elem.Value;
                    var targetAlts = ruleAlts[targetRuleId];

                    // Guard against direct left recursion loops.
                    var depth = 0;
                    for (var k = 0; k < curLen; k++)
                    {
                        var f = curSpan[k];
                        if ((f >> 20) == targetRuleId && (f & OffsetMask) == 0) depth++;
                    }
                    if (depth > 2) break;

                    // Push sibling alternatives (1..N-1) onto unhashed LIFO work arena, then follow alt 0 in-place!
                    if (targetAlts.Length > 1)
                    {
                        var curSlice = curSpan.Slice(0, curLen);
                        for (var a = targetAlts.Length - 1; a >= 1; a--)
                            work.PushRawWithAppend(curSlice, Pack(targetRuleId, targetAlts[a]));
                    }

                    if (curLen == curSpan.Length)
                    {
                        var bigger = new int[curLen * 2];
                        curSpan.Slice(0, curLen).CopyTo(bigger);
                        heapCur = bigger;
                        curSpan = heapCur;
                    }
                    curSpan[curLen++] = Pack(targetRuleId, targetAlts[0]);
                    continue;
                }

                // Top is a terminal Char / CharNot element — ready to accept input.
                outStacks.Push(curSpan.Slice(0, curLen));
                break;
            }

            if (work.StackCount == 0) break;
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
        GbnfGrammar.CharClassInfo[][] charClasses, StackArena stacks,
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
            ref readonly var info = ref charClasses[top >> 20][top & OffsetMask];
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
            if (charClasses[top >> 20][top & OffsetMask].AcceptsNonAscii) return true;
        }
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool MatchesCharClassFast(GbnfGrammar.Element[] rule, int offset, in GbnfGrammar.CharClassInfo info, uint cp)
    {
        if (cp < 128u)
        {
            var word = cp < 64u ? info.AsciiLo : info.AsciiHi;
            return ((word >> (int)(cp & 63u)) & 1UL) != 0UL;
        }
        if (!info.HasNonAsciiRanges)
            return info.Negated;
        return MatchesNonAsciiSlow(rule, offset, info.Negated, cp);
    }

    private static bool MatchesNonAsciiSlow(GbnfGrammar.Element[] rule, int offset, bool negated, uint cp)
    {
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
        return negated ? !matched : matched;
    }

    internal static void DeduplicateArena(StackArena arena)
    {
        var count = arena.StackCount;
        var frames = arena.Frames;
        var offsets = arena.Offsets;
        var lengths = arena.Lengths;
        var hashes = arena.Hashes;
        var write = 0;

        for (var i = 0; i < count; i++)
        {
            var lenI = lengths[i];
            var hashI = hashes[i];
            var offI = offsets[i];
            var dup = false;
            for (var j = 0; j < write; j++)
            {
                if (lengths[j] == lenI && hashes[j] == hashI &&
                    frames.AsSpan(offsets[j], lenI).SequenceEqual(frames.AsSpan(offI, lenI)))
                {
                    dup = true;
                    break;
                }
            }
            if (!dup)
            {
                offsets[write] = offI;
                lengths[write] = lenI;
                hashes[write] = hashI;
                write++;
            }
        }
        arena.StackCount = write;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Pack(int ruleId, int offset) => (ruleId << 20) | offset;
}
