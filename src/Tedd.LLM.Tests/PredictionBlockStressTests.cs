// Purpose: compare the prediction block (MTP) with simple passes after long random sequences of operations, and at the limits of the vocabulary sizes.
// Responsibilities: KV rows and hidden states, bits of the logits, a release of the weights during a build, and a busy worker pool.
using System.Runtime.InteropServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;
using Xunit.Abstractions;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class PredictionBlockStressTests(ITestOutputHelper output)
{
    private const int Context = 160;

    private static void WithModel(string arch, GgmlType type, int vocab, Action<LlmWeights> test, (string, object)[] metadata = null)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"stress-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, type, vocab: vocab, metadata: metadata);
            using var weights = LlmWeights.Load(path);
            test(weights);
        }
        finally { File.Delete(path); }
    }

    private static LlmEngine Create(LlmWeights w, bool mtp, KvCacheType kv = KvCacheType.F32, int context = Context, int threads = 4) =>
        new(w, new LlmEngineOptions { MaxContextTokens = context, DecodeThreads = threads, BatchThreads = 3, MultiTokenPrediction = mtp, KvCacheType = kv });

    private static float[] Row(LlmLayerKvCache kv, int p)
    {
        var (h, d) = (kv.Layout.KvHeads, kv.Layout.HeadDim);
        var r = new float[2 * h * d];
        for (var i = 0; i < h; i++)
        {
            var o = (int)kv.Layout.Offset(p, i);
            for (var j = 0; j < d; j++) (r[i * d + j], r[(h + i) * d + j]) = (kv.K[o + j], kv.V[o + j]);
        }
        return r;
    }

    // Random operations on several sequences. Rows and hidden states must be those of a sequence that gets its tokens in one pass each.
    [Theory]
    [InlineData(1), InlineData(2), InlineData(3), InlineData(4)]
    public void RandomOperationsKeepRowsAndStates(int seed) => WithModel("qwen35-mtp", GgmlType.F32, 64, w =>
    {
        using var engine = Create(w, true);
        using var plain = Create(w, false);
        var rng = new Random(seed);
        var vocab = w.Params.VocabSize;
        var logits = new float[vocab];
        var live = new List<(LlmSequenceState Seq, List<int> Tokens, List<LlmRecurrentState> Saved)>();
        // Rows whose hidden state before them was not known: the engine uses zeros for them by design.
        var unknown = new Dictionary<LlmSequenceState, HashSet<int>>(ReferenceEqualityComparer.Instance);
        HashSet<int> U(LlmSequenceState q) => unknown.TryGetValue(q, out var u) ? u : unknown[q] = [];
        void Before(LlmSequenceState q) { U(q).RemoveWhere(p => p >= q.TokenCount); if (q.TokenCount > 0 && q.LastHidden.IsEmpty) U(q).Add(q.TokenCount); }
        LlmSequenceState Copy(LlmSequenceState from, LlmSequenceState to) { U(to).UnionWith(U(from)); return to; }
        int checkedRows = 0, checkedStates = 0, gaps = 0;
        int[] Rnd(int n) => [.. Enumerable.Range(0, n).Select(_ => rng.Next(4, vocab))];
        for (var op = 0; op < 500; op++)
        {
            if (live.Count == 0) live.Add((engine.CreateSequence(), [], []));
            var at = rng.Next(live.Count);
            var (seq, tokens, saved) = live[at];
            var room = Context - tokens.Count;
            switch (rng.Next(9))
            {
                case 0 when live.Count < 5: live.Add((engine.CreateSequence(), [], [])); break;
                case 1 when room > 0:
                case 2 when room > 0:
                {
                    var add = Rnd(rng.Next(1, Math.Min(room, rng.Next(2) == 0 ? 6 : 60) + 1));
                    var save = new List<int>();
                    if (rng.Next(2) == 0) save.Add(tokens.Count + rng.Next(0, add.Length + 1));
                    Before(seq);
                    saved.AddRange(engine.ForwardTokensAndSave(seq, add, logits, rng.Next(3) != 0, [.. save]));
                    tokens.AddRange(add);
                    break;
                }
                case 3 when live.Count > 1 && live.All(l => l.Tokens.Count < Context):
                {
                    var add = Rnd(live.Count);
                    foreach (var l in live) Before(l.Seq);
                    engine.ForwardBatchSingleToken([.. live.Select(l => l.Seq)], add, [.. live.Select(_ => new float[vocab])]);
                    for (var i = 0; i < add.Length; i++) live[i].Tokens.Add(add[i]);
                    break;
                }
                case 4 when saved.Count > 0:
                {
                    var s = saved[rng.Next(saved.Count)];
                    if (rng.Next(2) == 0 && live.Count < 5) live.Add((Copy(seq, engine.ForkSequence(seq, s)), tokens[..s.TokenCount], [.. saved.Where(x => x.TokenCount <= s.TokenCount)]));
                    else
                    {
                        engine.RewindSequence(seq, s);
                        tokens.RemoveRange(s.TokenCount, tokens.Count - s.TokenCount);
                        saved.RemoveAll(x => x.TokenCount > s.TokenCount);
                    }
                    break;
                }
                case 5 when live.Count < 5: live.Add((Copy(seq, engine.ForkSequence(seq)), [.. tokens], [.. saved])); break;
                case 6 when tokens.Count > 0 && rng.Next(3) == 0:
                    live[at] = (engine.DeserializeCheckpoint(engine.SerializeCheckpoint(seq, tokens.Count), tokens.Count), tokens, []);
                    seq.Dispose();
                    break;
                case 7 when rng.Next(3) == 0:
                    if (rng.Next(2) == 0) { engine.RewindSequence(seq, 0); tokens.Clear(); saved.Clear(); }
                    else { seq.Dispose(); live.RemoveAt(at); }
                    break;
                case 8 when tokens.Count > 0:
                {
                    Before(seq);
                    var decoder = new SpeculativeDecoder(engine, seq, tokens.ToArray(), logits);
                    engine.DraftCost.Fixed = 0f;
                    for (var i = rng.Next(1, 30); i > 0 && tokens.Count < Context; i--)
                    {
                        var t = decoder.Pending.Length > 0 && rng.Next(4) != 0 ? decoder.Pending[0] : rng.Next(4, vocab);
                        decoder.Advance(t, Math.Min(i, Context - tokens.Count));
                        tokens.Add(t);
                    }
                    decoder.Finish();
                    break;
                }
            }
            if (op % 5 != 0) continue;
            foreach (var (s, tk, _) in live)
            {
                Assert.Equal(tk.Count, s.TokenCount);
                if (tk.Count == 0) continue;
                using var expected = plain.CreateSequence();
                using var reference = engine.CreateSequence();
                engine.ForwardTokens(reference, tk.ToArray(), logits);
                if (!s.LastHidden.IsEmpty)
                {
                    for (var i = 0; i < s.LastHidden.Length; i++) Assert.InRange(s.LastHidden[i] - reference.LastHidden[i], -2e-3, 2e-3);
                    checkedStates++;
                }
                Assert.InRange(s.NextnEnd, 0, tk.Count);
                if (s.NextnStart > 0) gaps++;
                for (var p = s.NextnStart == 0 ? 0 : s.NextnStart + 1; p < s.NextnEnd; p++)
                {
                    if (U(s).Contains(p)) continue;
                    var (a, b) = (Row(s.NextnKv, p), Row(reference.NextnKv, p));
                    for (var i = 0; i < a.Length; i++) Assert.True(Math.Abs(a[i] - b[i]) < 5e-3, $"op {op} row {p} of [{s.NextnStart}, {s.NextnEnd}): {a[i]} {b[i]}");
                    checkedRows++;
                }
                // The model itself
                plain.ForwardTokens(expected, tk.ToArray(), logits);
                for (var i = 0; i < logits.Length; i++) Assert.False(float.IsNaN(logits[i]));
            }
        }
        foreach (var l in live) l.Seq.Dispose();
        output.WriteLine($"rows {checkedRows}, states {checkedStates}, gaps {gaps}");
        Assert.True(checkedRows > 500 && checkedStates > 20 && gaps > 5);
    });

    // Vocabulary sizes around the parts, and sizes that are not a multiple of 8 or 512. Late workers and a busy pool.
    [Theory]
    [InlineData(65535), InlineData(65536), InlineData(65537), InlineData(65544), InlineData(65536 + 520), InlineData(131072), InlineData(131080), InlineData(131073), InlineData(8192), InlineData(8200), InlineData(9000)]
    public void VocabularySizes(int vocab) => WithModel("qwen35-mtp", GgmlType.Q8_0, vocab, w =>
    {
        foreach (var threads in new[] { 1, 4, 7 })
        {
            using var plain = Create(w, false, threads: threads);
            using var engine = Create(w, true, threads: threads);
            var rng = new Random(vocab);
            var all = new float[vocab];
            int wrong = 0, steps = 0;
            for (var run = 0; run < 6; run++)
            {
                int[] prompt = [.. Enumerable.Range(0, 50).Select(i => i % 3 == 0 ? vocab - 1 - rng.Next(100) : rng.Next(4, vocab))];
                using var a = plain.CreateSequence();
                using var b = engine.CreateSequence();
                var (x, y) = (new float[vocab], new float[vocab]);
                plain.ForwardTokens(a, prompt, x);
                engine.ForwardTokens(b, prompt, y);
                w.OutputSketches?.WaitForBuild();
                engine.DraftCost.Fixed = 0f;
                engine.NextnSearch.Rows = run % 3 == 0 ? null : run % 3 == 1 ? Math.Min(vocab & ~7, 65536) : Math.Min(vocab & ~7, 1000);
                CpuWorkerPool.Shared.SleepEveryNthUnit = run % 2 == 0 ? 7 : 0;
                try
                {
                    var decoder = new SpeculativeDecoder(engine, b, prompt, y, lookup: false);
                    for (var i = 0; i < 25; i++)
                    {
                        Assert.All(decoder.Pending.ToArray(), t => Assert.InRange(t, 0, vocab - 1));
                        var t = decoder.Pending.Length > 0 && i % 4 != 0 ? decoder.Pending[0] : rng.Next(4, vocab);
                        plain.ForwardTokens(a, [t], x);
                        decoder.Advance(t, 25 - i);
                        Assert.True(MemoryMarshal.AsBytes<float>(x).SequenceEqual(MemoryMarshal.AsBytes(decoder.Logits)), $"vocab {vocab} threads {threads} run {run} step {i}");
                    }
                    decoder.Finish();
                    engine.NextnSearch.Rows = null;
                    // All rows: the best token must nearly always be the best one of the complete matrix.
                    engine.NextnSearch.Rows = vocab;
                    if (engine.BeginNextn(b, 5, 3))
                        for (var i = 0; i < 3; i++)
                        {
                            var t = engine.NextNextn([], threads, out var p);
                            Assert.InRange(p, 0, 1.0001);
                            MatVec(w, engine.NextnState, all);
                            steps++;
                            if (all[t] != all.Max()) wrong++;
                        }
                }
                finally { CpuWorkerPool.Shared.SleepEveryNthUnit = 0; }
            }
            output.WriteLine($"{vocab} t{threads}: sketch {w.OutputSketches?.Sketch != null}, wrong {wrong}/{steps}");
            Assert.InRange(wrong, 0, 4);
        }
    });

    private static unsafe void MatVec(LlmWeights weights, ReadOnlySpan<float> state, float[] logits)
    {
        fixed (float* x = state, y = logits) CpuTensorOps.MatVec(weights.OutputWeight, x, y, threads: 4);
    }

    // Weights are released while the sketch is built and late workers exist.
    [Fact]
    public void WeightsCanBeReleasedDuringTheBuild()
    {
        for (var run = 0; run < 12; run++)
            WithModel("qwen35-mtp", GgmlType.Q8_0, 66560, w =>
            {
                using var engine = Create(w, true);
                using var seq = engine.CreateSequence();
                var logits = new float[w.Params.VocabSize];
                CpuWorkerPool.Shared.SleepEveryNthUnit = 5;
                engine.ForwardTokens(seq, [.. Enumerable.Range(10, 40)], logits);
                engine.BeginNextn(seq, 5, 3);
                engine.NextNextn([], 4, out _);
                Thread.Sleep(run * 4);
                CpuWorkerPool.Shared.SleepEveryNthUnit = 0;
            });
    }

    // Another program part owns the pool from time to time.
    [Fact]
    public void ABusyPoolChangesNothing() => WithModel("qwen35-equal-mtp", GgmlType.Q4_K, 66560, w =>
    {
        using var engine = Create(w, true);
        using var second = Create(w, true);
        var stop = false;
        int[] prompt = [.. Enumerable.Range(10, 40)];
        int[] Generate(LlmEngine e)
        {
            using var s = e.CreateSequence();
            var logits = new float[w.Params.VocabSize];
            e.ForwardTokens(s, prompt, logits);
            e.DraftCost.Fixed = 0f;
            var d = new SpeculativeDecoder(e, s, prompt, logits);
            var r = new List<int>();
            for (var i = 0; i < 60; i++)
            {
                var t = d.Logits.IndexOf(d.Logits.ToArray().Max());
                r.Add(t);
                d.Advance(t, 60 - i);
            }
            d.Finish();
            return [.. r];
        }
        var expected = Generate(engine);
        var other = new Thread(() => { while (!Volatile.Read(ref stop)) Generate(second); });
        other.Start();
        try { for (var i = 0; i < 6; i++) Assert.Equal(expected, Generate(engine)); }
        finally { Volatile.Write(ref stop, true); other.Join(); }
    });
}
