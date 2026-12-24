// Purpose: prove that a text whose tokens a grammar mostly dictates does not turn the n-gram drafts off.
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed class GrammarDraftCostTests
{
    [Fact]
    public void AGrammarOnlyGenerationKeepsAUsableTokenCost()
    {
        var drafts = new DraftCost(16);
        var initial = drafts.TokenCost;            // ~0.108 for 16 threads
        Assert.InRange(initial, 0.08f, 0.13f);

        // Every pass of a grammar-constrained generation has a short accepted list and no draft,
        // thus SpeculativeDecoder calls AddPassWithoutTime() and never AddPass() with a real time.
        for (var i = 0; i < 50; i++) drafts.AddPassWithoutTime();

        // The cost of a drafted token must stay near its initial value so that drafts can still happen.
        Assert.InRange(drafts.LookupTime, 0f, 0.5f);
    }

    [Fact]
    public void NgramDraftsSurviveAGrammarOnlyStart()
    {
        var drafts = new DraftCost(16);
        for (var i = 0; i < 50; i++) drafts.AddPassWithoutTime();  // grammar-only start, no measured pass yet

        // A perfectly repetitive text: with a usable cost the drafter proposes the continuation.
        var drafter = new NgramDrafter([1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2]);
        var buffer = new int[6];
        var n = drafter.Draft(buffer, drafts.LookupTime);
        Assert.True(n > 0, $"expected drafts, got {n} at LookupTime {drafts.LookupTime}");
    }
}
