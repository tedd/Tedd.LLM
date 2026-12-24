// Purpose: verify the work that runs on other threads while a model is loaded.
// Responsibilities: the lists of the methods that are compiled ahead of the first prompt, and the tokenizer that is built after the load.
// Design intent: a wrong name in a list gives no error at runtime, only a slow first prompt. Thus the tests make each list.
using System.Diagnostics;
using System.Runtime.CompilerServices;
using Tedd.LLM.Gguf;
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Tedd.LLM.Tokenizer;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed class ModelStartTests
{
    private static void WithFile(string arch, int vocab, Action<string> test)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"start-{arch}-{Guid.NewGuid():N}.gguf");
        try
        {
            ArchitectureAndVulkanParityTests.WriteSyntheticArchitectureGguf(path, arch, vocab: vocab);
            test(path);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData("llama", null)]
    [InlineData("qwen2", null)]
    [InlineData("qwen3", null)]
    [InlineData("qwen35", "RunDeltaNet")]
    [InlineData("qwen35-equal", "RunDeltaNet")]
    [InlineData("lfm2", "RunLfm2ShortConvCpu")]
    [InlineData("gemma4", "GeluInPlace")]
    public void EachListNamesExistingMethods(string arch, string special) => WithFile(arch, 64, path =>
    {
        using var weights = LlmWeights.Load(path);
        using var engine = new LlmEngine(weights, 64, 1, 1, repackWeights: false);
        foreach (var type in SyntheticWeights.AllTypes)
        {
            var methods = KernelPreparation.Collect([type, GgmlType.F32, type], engine.AddFirstMethods).Methods;
            Assert.InRange(methods.Count, 50, 1000);
            Assert.Equal(methods.Count, methods.Distinct().Count());
            Assert.Equal(special == null ? [] : [special], methods.Select(m => m.Name).Intersect(["RunDeltaNet", "RunLfm2ShortConvCpu", "GeluInPlace"]));
            foreach (var m in methods)
            {
                Assert.False(m.ContainsGenericParameters);
                RuntimeHelpers.PrepareMethod(m.MethodHandle);
            }
        }
    });

    [Fact]
    public void AWrongNameInAListIsAnError() =>
        Assert.Throws<MissingMethodException>(() => KernelPreparation.Collect([], list => list.Add(typeof(CpuTensorOps), "NoMethod")));

    [Fact]
    public void TheTokenizerIsCompleteForSimultaneousFirstUsers() => WithFile("qwen3", 50_000, path =>
    {
        for (var i = 0; i < 20; i++)
        {
            using var weights = LlmWeights.Load(path);
            Assert.Equal(50_000, weights.Params.VocabSize);
            var results = new (LlmTokenizer Tokenizer, int[] Tokens)[8];
            Parallel.For(0, results.Length, new ParallelOptions { MaxDegreeOfParallelism = results.Length }, t => results[t] = (weights.Tokenizer, weights.Tokenizer.Tokenize("t49999 t77 a b", addBos: false)));
            Assert.All(results, r => Assert.Same(weights.Tokenizer, r.Tokenizer));
            Assert.All(results, r => Assert.Equal(results[0].Tokens, r.Tokens));
            Assert.Equal(50_000, weights.Tokenizer.VocabSize);
        }
    });

    /// <summary>The tokenizer reads the file for some time after the load. While the file is mapped, Windows refuses to write a new one, and other systems stop a process that reads a removed part.</summary>
    [Fact]
    public void TheFileOfAClosedModelIsNotInUse() => WithFile("qwen3", 50_000, path =>
    {
        const int Repeats = 300;
        File.AppendAllText(path, new string(' ', Repeats));
        for (var i = 0; i < Repeats; i++)
        {
            var weights = LlmWeights.Load(path);
            for (var time = Stopwatch.StartNew(); time.Elapsed.TotalMilliseconds < 0.01 * i;) Thread.SpinWait(10);
            weights.Dispose();
            using var file = new FileStream(path, FileMode.Open, FileAccess.Write);
            file.SetLength(file.Length - 1);
        }
    });
}
