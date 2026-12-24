// Purpose: tests for the options of `tedd-llm bench`.
// Responsibilities: the values of the supported options, the options of llama-bench that change nothing, and an error for all others.
using Tedd.LLM.Cli.Commands;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

// Not parallel: the benchmark loads a model.
[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class BenchOptionsTests
{
    private static BenchOptions Parse(string args) => BenchOptions.Parse(args.Split(' ', StringSplitOptions.RemoveEmptyEntries));

    [Fact]
    public void OptionsHaveTheirValues()
    {
        var o = Parse("");
        Assert.Equal((null, 512, 128, 3, 1), (o.Model, o.PromptTokens, o.GeneratedTokens, o.Repetitions, o.WarmupRuns));
        Assert.Equal((null, null, null, int.MaxValue, null, false), (o.ContextSize, o.Threads, o.GpuLayers, o.PassTokens, o.RepackWeights, o.Json));

        o = Parse("-m a.gguf -p 0 -n 7 -r 2 -w 4 -c 64 -t 5 -ngl 9 -b 2048 -ub 512 --repack 0 -o json -ctk f16");
        Assert.Equal(("a.gguf", 0, 7, 2, 4), (o.Model, o.PromptTokens, o.GeneratedTokens, o.Repetitions, o.WarmupRuns));
        Assert.Equal((64, 5, 9, 512, false, true), (o.ContextSize, o.Threads, o.GpuLayers, o.PassTokens, o.RepackWeights, o.Json));
        Assert.Equal(Tedd.LLM.Model.KvCacheType.F16, o.KvCache.TypeK);

        o = Parse("--model a --n-prompt 1 --n-gen 2 --repetitions 3 --no-warmup --threads 4 --gpu-layers all --batch-size 5 --output md --compat ollama --compat none");
        Assert.Equal(("a", 1, 2, 3, 0, 4, -1, 5), (o.Model, o.PromptTokens, o.GeneratedTokens, o.Repetitions, o.WarmupRuns, o.Threads, o.GpuLayers, o.PassTokens));
        Assert.Null(BenchOptions.Parse(["-m", "a", "--help"]));
    }

    [Theory]
    [InlineData("-ngl 99", 99)]
    [InlineData("-ngl auto", -1)]
    [InlineData("-dev auto", null)]
    [InlineData("--device none -ngl 99", 0)]
    [InlineData("-ngl 99 -dev cpu", 0)]
    [InlineData("-ngl 0 -nopo 1 --device none -r 3 -o json", 0)] // LlamaBenchRunner
    [InlineData("-nkvo 1 -ngl 0", 0)]
    [InlineData("-nkvo 0 -nopo 0", null)]
    [InlineData("-fa on -lm mmap -mmp 1 -sm layer -mg 0 -embd 0 -ncmoe 0 --delay 0 -oe none --progress -v --offline", null)]
    public void AnOptionThatAgreesWithTeddLlmIsAccepted(string args, int? gpuLayers) => Assert.Equal(gpuLayers, Parse(args).GpuLayers);

    [Theory]
    [InlineData("-d 0", "Unknown option '-d'")]
    [InlineData("-pg 512,128", "Unknown option '-pg'")]
    [InlineData("--numa numactl", "Unknown option '--numa'")]
    [InlineData("--n-prompt=5", "Unknown option '--n-prompt=5'")]
    [InlineData("-m a b.gguf", "Unexpected argument 'b.gguf'")]
    [InlineData("-p 512,1024", "Invalid value '512,1024' for '-p'")]
    [InlineData("-p 1-5", "Invalid value '1-5' for '-p'")]
    [InlineData("-n -1", "Invalid value '-1' for '-n'")]
    [InlineData("-r 0", "Invalid value '0' for '-r'")]
    [InlineData("-t 0", "Invalid value '0' for '-t'")]
    [InlineData("-ngl x", "Invalid value 'x' for '-ngl'")]
    [InlineData("-p 1 --n-prompt 2", "Option '-p' is given more than once")]
    [InlineData("-ctk f16 --cache-type-k=f32", "Option '-ctk' is given more than once")]
    [InlineData("-o csv", "The value 'csv' for '-o' is not supported. Supported values: md, json.")]
    [InlineData("-dev Vulkan0", "The value 'vulkan0' for '-dev' is not supported")]
    [InlineData("-mmp 0", "The value '0' for '-mmp' is not supported")]
    [InlineData("-sm row", "Supported values: none, layer.")]
    [InlineData("-ngl 99 -nkvo 1", "only without a GPU")]
    [InlineData("-nopo 1", "only without a GPU")]
    [InlineData("-m", "Missing value for '-m'")]
    public void AnotherOptionIsAnError(string args, string message)
    {
        Assert.Contains(message, Assert.Throws<ArgumentException>(() => Parse(args)).Message);
        using var output = new StringWriter();
        Assert.Throws<ArgumentException>(() => BenchCommandHandler.Execute(args.Split(' '), output));
        Assert.Empty(output.ToString());
    }

    [Theory]
    [InlineData("-p 8", "8")]
    [InlineData("-p 8 -b 2048 -ub 3", "3 6 8")]
    [InlineData("-p 8 -b 4 -ub 512", "4 8")]
    public void TheSmallerSizeEndsAPass(string args, string ends)
    {
        var options = Parse("-m x.gguf " + args);
        var passes = new List<int> { options.GetPassEnd(0) };
        while (passes[^1] < 8) passes.Add(options.GetPassEnd(passes[^1]));
        Assert.Equal(ends, string.Join(' ', passes));
    }

    [Theory]
    [InlineData("")]
    [InlineData("-b 2048 -ub 3")]
    [InlineData("-ub 1")]
    public void ThePromptCanHaveSeveralPasses(string passes)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "tiny.gguf");
            TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(path);
            using var output = new StringWriter();
            Assert.Equal(0, BenchCommandHandler.Execute(["-m", path, .. "-p 8 -n 4 -r 1 -ngl 0 -t 2 -c 64".Split(' '), .. passes.Split(' ', StringSplitOptions.RemoveEmptyEntries)], output));
            Assert.Contains("| pp8 |", output.ToString());
            Assert.Contains("| tg4 |", output.ToString());
        }
        finally
        {
            TeddLlmCliTests.CleanupTempDir(dir);
        }
    }
}
