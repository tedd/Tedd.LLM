// Purpose: prove that speculative decoding and selected logits have the bits of a token-by-token decode, for all pairs of architecture, weight type and KV type.
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class SpeculationBitsTests
{
    public static TheoryData<string, GgmlType, KvCacheType, int> Models()
    {
        var d = new TheoryData<string, GgmlType, KvCacheType, int>();
        foreach (var arch in new[] { "llama", "qwen2", "qwen3", "gemma4" })
            foreach (var type in new[] { GgmlType.F32, GgmlType.F16, GgmlType.Q4_0, GgmlType.Q5_0, GgmlType.Q8_0, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K })
                foreach (var kv in new[] { KvCacheType.F32, KvCacheType.F16 })
                    d.Add(arch, type, kv, kv == KvCacheType.F16 ? 1 : 6);
        return d;
    }

    private static bool Same(ReadOnlySpan<float> a, ReadOnlySpan<float> b) => MemoryMarshal.AsBytes(a).SequenceEqual(MemoryMarshal.AsBytes(b));

    [Theory]
    [MemberData(nameof(Models))]
    public void SpeculationAndSelectionHaveTheBitsOfDecode(string arch, GgmlType type, KvCacheType kv, int threads)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"bits-{Guid.NewGuid():N}.gguf");
        try
        {
            try { ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type); }
            catch (Exception e) when (e is NotSupportedException or ArgumentException) { return; }
            using var weights = LlmWeights.Load(path);
            foreach (var repack in new[] { true, false })
            {
                using var engine = new LlmEngine(weights, new LlmEngineOptions { MaxContextTokens = 300, DecodeThreads = threads, BatchThreads = threads, KvCacheType = kv, RepackWeights = repack });
                var vocab = engine.Weights.Params.VocabSize;
                var rng = new Random(3);
                using var a = engine.CreateSequence();
                using var b = engine.CreateSequence();
                using var c = engine.CreateSequence();
                var la = new float[vocab]; var lb = new float[vocab]; var lc = new float[vocab];
                var phrase = Enumerable.Range(0, 11).Select(_ => rng.Next(4, vocab)).ToArray();
                var prompt = Enumerable.Range(0, 40).Select(i => phrase[i % 11]).ToArray();
                engine.ForwardTokens(a, prompt, la);
                engine.ForwardTokens(b, prompt, lb);
                int[] sel = [vocab - 1, 5, 17, 5, 30];
                engine.ForwardTokensSelectedLogits(c, prompt, lc, sel);
                engine.DraftCost.Fixed = 0.12f;
                var dec = new SpeculativeDecoder(engine, b, prompt, lb);
                for (var n = 40; n < 300; n++)
                {
                    for (var v = 0; v < vocab; v++)
                        Assert.Equal(BitConverter.SingleToInt32Bits(sel.Contains(v) ? la[v] : float.NegativeInfinity), BitConverter.SingleToInt32Bits(lc[v]));
                    int[] t = [rng.Next(14) == 0 ? rng.Next(4, vocab) : phrase[n % 11]];
                    sel = Enumerable.Range(0, rng.Next(1, 20)).Select(_ => rng.Next(vocab)).ToArray();
                    engine.ForwardTokens(a, t, la);
                    var accepted = rng.Next(3) == 0 ? sel : [];
                    dec.Advance(t[0], 300 - n, accepted);
                    if (accepted.Length == 0) Assert.True(Same(la, dec.Logits), $"{n}");
                    else foreach (var v in accepted) Assert.Equal(la[v], dec.Logits[v]);
                    engine.ForwardTokensSelectedLogits(c, t, lc, sel);
                }
                dec.Finish();
                Assert.True(dec.AcceptedTokens > 30);
                Assert.Equal(a.TokenCount, b.TokenCount);
                Assert.Equal(a.SerializeCheckpoint(300), b.SerializeCheckpoint(300));
                Assert.Equal(a.SerializeCheckpoint(300), c.SerializeCheckpoint(300));
            }
        }
        finally { File.Delete(path); }
    }
}
