// Purpose: find left recursion in the rules of a GBNF grammar.
// Responsibilities: find the rules that can be empty, follow the references that a rule reaches before it reads a character, and report a rule that returns to itself.
// Design intent: reject what llama.cpp rejects, and the grammars that llama.cpp accepts but expands without end. All searches are linear and without recursion, because a grammar can come from an HTTP request.
using static Tedd.LLM.Grammar.GbnfGrammar;

namespace Tedd.LLM.Grammar;

internal static class GbnfLeftRecursion
{
    /// <summary>
    /// The number of a rule with left recursion, or -1. <paramref name="canBeEmpty"/>: the rules that accept an empty text. <paramref name="groups"/>: a number for each
    /// rule that is higher than the numbers of the rules that it reaches before it reads a character. Rules that reach each other have the same number.
    /// </summary>
    public static int Find(Element[][] rules, int rootRuleId, out bool[] canBeEmpty, out int[] groups)
    {
        (var withEmptyAlternative, canBeEmpty) = FindEmptyRules(rules);

        // The check of llama.cpp: a rule is empty only if one of its alternatives has no elements. Unused rules are included.
        var starts = Array.ConvertAll(rules, rule => Starts(rule, withEmptyAlternative));
        var found = FindCycle(starts, groups = FindGroups(starts), allowLast: false);
        if (found >= 0) return found;

        // A rule can also be empty through other rules, as in ("a"?)*. This is correct when the reference that returns is the last element:
        // the stack does not become deeper, and GbnfState expands each stack only once. With more elements behind it, each turn adds a frame.
        var used = FindUsedRules(rules, rootRuleId);
        for (var i = 0; i < rules.Length; i++) starts[i] = used[i] ? Starts(rules[i], canBeEmpty) : [];
        return FindCycle(starts, groups = FindGroups(starts), allowLast: true);
    }

    /// <summary>The rules that have an alternative without elements, and all rules that can be empty.</summary>
    public static (bool[] WithEmptyAlternative, bool[] CanBeEmpty) FindEmptyRules(Element[][] rules)
    {
        var canBeEmpty = new bool[rules.Length];
        var found = new Stack<int>();
        var alternatives = new List<(int Rule, int NotEmpty)>(); // NotEmpty: the number of elements that are not known to be empty
        var uses = new List<int>[rules.Length];                  // The alternatives that refer to a rule
        for (var i = 0; i < rules.Length; i++)
        {
            var notEmpty = 0;
            foreach (var element in rules[i])
            {
                if (element.Type is ElementType.Alt or ElementType.End)
                {
                    if (notEmpty == 0) found.Push(i);
                    alternatives.Add((i, notEmpty));
                    notEmpty = 0;
                    continue;
                }
                notEmpty++;
                if (element.Type == ElementType.RuleRef) (uses[element.Value] ??= []).Add(alternatives.Count);
            }
        }

        var withEmptyAlternative = new bool[rules.Length];
        foreach (var rule in found) withEmptyAlternative[rule] = true;
        while (found.TryPop(out var rule))
        {
            if (canBeEmpty[rule]) continue;
            canBeEmpty[rule] = true;
            foreach (var use in uses[rule] ?? [])
            {
                var (user, notEmpty) = alternatives[use];
                alternatives[use] = (user, --notEmpty);
                if (notEmpty == 0) found.Push(user);
            }
        }
        return (withEmptyAlternative, canBeEmpty);
    }

    /// <summary>The references that a rule can reach before it reads a character. IsLast: the alternative has no elements behind the reference.</summary>
    private static List<(int Rule, bool IsLast)> Starts(Element[] rule, bool[] canBeEmpty)
    {
        var starts = new List<(int, bool)>();
        var atStart = true;
        for (var i = 0; i < rule.Length; i++)
        {
            if (rule[i].Type is ElementType.Alt or ElementType.End)
            {
                atStart = true;
            }
            else if (atStart)
            {
                atStart = false;
                if (rule[i].Type != ElementType.RuleRef) continue;
                var target = (int)rule[i].Value;
                starts.Add((target, rule[i + 1].Type is ElementType.Alt or ElementType.End));
                atStart = canBeEmpty[target];
            }
        }
        return starts;
    }

    private static bool[] FindUsedRules(Element[][] rules, int rootRuleId)
    {
        var used = new bool[rules.Length];
        var open = new Stack<int>([rootRuleId]);
        while (open.TryPop(out var rule))
        {
            if (used[rule]) continue;
            used[rule] = true;
            foreach (var element in rules[rule])
                if (element.Type == ElementType.RuleRef) open.Push((int)element.Value);
        }
        return used;
    }

    /// <summary>A rule with a reference that leads back to the rule, or -1. With <paramref name="allowLast"/>, a reference at the end of an alternative does not count.</summary>
    private static int FindCycle(List<(int Rule, bool IsLast)>[] starts, int[] groups, bool allowLast)
    {
        for (var rule = 0; rule < starts.Length; rule++)
            foreach (var (target, isLast) in starts[rule])
                if (groups[target] == groups[rule] && !(isLast && allowLast)) return rule;
        return -1;
    }

    /// <summary>
    /// For each rule a number that is equal for the rules that lead to each other (strongly connected components, algorithm of Tarjan), and higher than the numbers of all
    /// other rules that it leads to.
    /// </summary>
    private static int[] FindGroups(List<(int Rule, bool IsLast)>[] starts)
    {
        var groups = new int[starts.Length]; // 0: not known
        var order = new int[starts.Length];  // 0: not visited
        var lowest = new int[starts.Length]; // The lowest order that a rule can reach among the rules without a group
        var next = new int[starts.Length];   // The next reference to follow
        var path = new Stack<int>();
        var withoutGroup = new Stack<int>();
        var visited = 0;
        var group = 0;
        for (var first = 0; first < starts.Length; first++)
        {
            if (order[first] == 0) path.Push(first);
            while (path.TryPeek(out var rule))
            {
                if (order[rule] == 0)
                {
                    order[rule] = lowest[rule] = ++visited;
                    withoutGroup.Push(rule);
                }
                if (next[rule] < starts[rule].Count)
                {
                    var target = starts[rule][next[rule]++].Rule;
                    if (order[target] == 0) path.Push(target);
                    else if (groups[target] == 0) lowest[rule] = Math.Min(lowest[rule], order[target]);
                    continue;
                }

                path.Pop();
                if (path.TryPeek(out var parent)) lowest[parent] = Math.Min(lowest[parent], lowest[rule]);
                if (lowest[rule] != order[rule]) continue;
                group++;
                int member;
                do groups[member = withoutGroup.Pop()] = group; while (member != rule);
            }
        }
        return groups;
    }
}
