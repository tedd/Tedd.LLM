// Purpose: tests for the KV cache options (--compat, -ctk, -ctv) and OLLAMA_KV_CACHE_TYPE.
// Responsibilities: verify parsing, aliases, invalid values, the priority order, the preset mapping, and that the resolved type reaches LlmEngine and the bench output.
// Design intent: the environment value is passed as a parameter, so no test reads or changes OLLAMA_KV_CACHE_TYPE of the process. Tests that go through a command give -ctk, which has priority over it.
using System.Text.Json;
using Tedd.LLM.Cli.Commands;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

public sealed class KvCacheSettingsTests
{
    [Theory]
    [InlineData("none", LlmCompatibility.None)]
    [InlineData("ollama", LlmCompatibility.Ollama)]
    [InlineData("OLLAMA", LlmCompatibility.Ollama)]
    [InlineData("llama.cpp", LlmCompatibility.LlamaCpp)]
    [InlineData("Llama.CPP", LlmCompatibility.LlamaCpp)]
    [InlineData("llamacpp", LlmCompatibility.LlamaCpp)]
    [InlineData("llama-cpp", LlmCompatibility.LlamaCpp)]
    public void CompatAcceptsAllNamesWithBothOptionSpellings(string value, LlmCompatibility expected)
    {
        Assert.Equal(expected, LlamaCliOptions.Parse(["--compat", value]).KvCache.Compatibility);
        Assert.Equal(expected, LlamaCliOptions.Parse(["-compat", value]).KvCache.Compatibility);
        Assert.Equal(expected, LlamaCliOptions.Parse([$"--compat={value}"]).KvCache.Compatibility);
    }

    [Theory]
    [InlineData("vllm")]
    [InlineData("1")]
    [InlineData("")]
    public void CompatRejectsOtherValuesAndListsTheValidOnes(string value)
    {
        var ex = Assert.Throws<ArgumentException>(() => LlamaCliOptions.Parse(["--compat", value]));
        Assert.Contains("none, ollama, llama.cpp", ex.Message);
    }

    [Theory]
    [InlineData("-ctk", "f16", KvCacheType.F16)]
    [InlineData("--cache-type-k", "F16", KvCacheType.F16)]
    [InlineData("-ctv", "f32", KvCacheType.F32)]
    [InlineData("--cache-type-v", "F32", KvCacheType.F32)]
    public void OneCacheTypeOptionAppliesToBothKAndV(string option, string value, KvCacheType expected)
    {
        Assert.Equal(expected, LlamaCliOptions.Parse([option, value]).KvCache.GetExplicitType());
        Assert.Equal(expected, LlamaCliOptions.Parse([$"{option}={value}"]).KvCache.GetExplicitType());
    }

    [Theory]
    [InlineData("q8_0")]
    [InlineData("q4_0")]
    [InlineData("bf16")]
    [InlineData("1")]
    [InlineData("")]
    public void CacheTypeRejectsOtherTypesAndNamesTheSupportedOnes(string value)
    {
        foreach (var option in new[] { "-ctk", "--cache-type-k", "-ctv", "--cache-type-v" })
        {
            var ex = Assert.Throws<ArgumentException>(() => LlamaCliOptions.Parse([option, value]));
            Assert.Contains(option, ex.Message);
            Assert.Contains("f32, f16", ex.Message);
        }
    }

    [Fact]
    public void DifferentKAndVTypesAreRejected()
    {
        Assert.Equal(KvCacheType.F16, LlamaCliOptions.Parse(["-ctk", "f16", "-ctv", "f16"]).KvCache.GetExplicitType());

        var ex = Assert.Throws<ArgumentException>(() => LlamaCliOptions.Parse(["-ctk", "f16", "-ctv", "f32"]));
        Assert.Contains("share one storage type", ex.Message);

        // run and bench do not use LlamaCliOptions, so Resolve must reject the mismatch too.
        var direct = new KvCacheArguments();
        Assert.True(direct.TryConsume("-ctk", () => "f32"));
        Assert.True(direct.TryConsume("-ctv", () => "f16"));
        Assert.Throws<ArgumentException>(() => KvCacheSettings.Resolve(direct, environmentValue: "f16"));
    }

    // Each command must read both options. A command that ignores or does not know them gives no error or a different one.
    [Theory]
    [InlineData("run", "missing.gguf")]
    [InlineData("bench", "-m", "missing.gguf")]
    [InlineData("serve")]
    [InlineData("server")]
    [InlineData("cli", "-m", "missing.gguf")]
    public async Task EveryCommandReadsTheCacheTypeOptions(params string[] command)
    {
        var ex = await Assert.ThrowsAsync<ArgumentException>(() =>
            Program.DispatchAsync([.. command, "-ctk", "f16", "-ctv", "f32"], "tedd-llm", CancellationToken.None));
        Assert.Contains("share one storage type", ex.Message);
    }

    [Fact]
    public void MissingValueAndOtherOptionsAreNotConsumed()
    {
        Assert.Throws<ArgumentException>(() => LlamaCliOptions.Parse(["-ctk"]));
        Assert.False(new KvCacheArguments().TryConsume("-c", () => "f16"));
        Assert.False(new KvCacheArguments().TryConsume("prompt with -ctk=f16", () => "f16"));
    }

    // Where possible, the source that decides disagrees with the sources below it.
    [Theory]
    [InlineData("f32", "f16", "ollama", KvCacheType.F32)]
    [InlineData("f16", "f32", "none", KvCacheType.F16)]
    [InlineData(null, "f32", "ollama", KvCacheType.F32)]
    [InlineData(null, "F16", "none", KvCacheType.F16)]
    [InlineData(null, "\"f32\"", "ollama", KvCacheType.F32)]
    [InlineData(null, null, "ollama", KvCacheType.F16)]
    [InlineData(null, "  ", "llama.cpp", KvCacheType.F16)]
    [InlineData(null, "", "none", KvCacheType.F16)]
    [InlineData(null, "f32", null, KvCacheType.F32)]
    [InlineData(null, null, null, KvCacheType.F16)]
    public void PriorityIsOptionThenEnvironmentThenPresetThenF16(string option, string environment, string compat, KvCacheType expected)
    {
        var args = new List<string>();
        if (option != null) args.AddRange(["-ctk", option]);
        if (compat != null) args.AddRange(["--compat", compat]);

        var settings = KvCacheSettings.Resolve(Args([.. args]), environment);
        Assert.Equal(expected, Effective(settings));
        Assert.Null(settings.Warning);
    }

    [Theory]
    [InlineData("q8_0")]
    [InlineData("q4_0")]
    [InlineData("invalid")]
    public void UnsupportedEnvironmentValueWarnsAndSelectsF16(string value)
    {
        var settings = KvCacheSettings.Resolve(Args(), value);
        Assert.Equal(KvCacheType.F16, Effective(settings));
        Assert.Contains(KvCacheSettings.EnvironmentVariable, settings.Warning);
        Assert.Contains(value, settings.Warning);

        // An option decides alone, so the environment value has no effect and needs no warning.
        var overridden = KvCacheSettings.Resolve(Args("-ctv", "f32"), value);
        Assert.Equal(KvCacheType.F32, Effective(overridden));
        Assert.Null(overridden.Warning);
    }

    [Fact]
    public void VulkanNoteAppearsOnceForEveryRequestOfF16ButNotForTheDefault()
    {
        KvCacheSettings[] f16 =
        [
            KvCacheSettings.Resolve(Args("-ctk", "f16"), null),
            KvCacheSettings.Resolve(Args(), "q8_0"),
            KvCacheSettings.Resolve(Args("--compat", "ollama"), null)
        ];
        foreach (var settings in f16)
        {
            Assert.Null(settings.TakeVulkanNote(vulkanActive: false));
            Assert.Contains("f32", settings.TakeVulkanNote(vulkanActive: true));
            Assert.Null(settings.TakeVulkanNote(vulkanActive: true));
        }

        Assert.Null(KvCacheSettings.Resolve(Args(), null).TakeVulkanNote(vulkanActive: true));
        Assert.Null(KvCacheSettings.Resolve(Args("--compat", "ollama", "-ctk", "f32"), null).TakeVulkanNote(vulkanActive: true));
        Assert.Null(KvCacheSettings.Resolve(Args("-ctk", "f16"), null, quiet: true).TakeVulkanNote(vulkanActive: true));
    }

    [Fact]
    public void ResolvedTypeReachesTheEngine()
    {
        WithModel((dir, path) =>
        {
            var store = new ModelStore(Path.Combine(dir, "models"), discoverOllamaStore: false);
            var entry = store.Resolve(path);

            using (var loaded = LoadedModel.Load(entry, 64, 0, 2, 2))
                Assert.Equal(KvCacheType.F16, loaded.Engine.KvCacheType);
            using (var loaded = LoadedModel.Load(entry, 64, 0, 2, 2, kvCache: KvCacheSettings.Resolve(Args("-ctk", "f32"), null)))
                Assert.Equal(KvCacheType.F32, loaded.Engine.KvCacheType);
            using (var loaded = LoadedModel.Load(entry, 64, 0, 2, 2, kvCache: KvCacheSettings.Resolve(Args("--compat", "llama.cpp"), null)))
                Assert.Equal(KvCacheType.F16, loaded.Engine.KvCacheType);

            using var manager = new ModelManager(store, 64, 0, 2, 2, KvCacheSettings.Resolve(Args("--compat", "ollama"), "f32"));
            using (var use = manager.GetOrLoadAsync(path).GetAwaiter().GetResult())
                Assert.Equal(KvCacheType.F32, use.Model.Engine.KvCacheType);
        });
    }

    [Theory]
    [InlineData("f16")]
    [InlineData("f32")]
    public void BenchReportsTheTypeInJsonAndOnlyF32InMarkdown(string type)
    {
        WithModel((_, path) =>
        {
            string Bench(string format)
            {
                var output = new StringWriter();
                Assert.Equal(0, BenchCommandHandler.Execute(
                    ["-m", path, "-p", "8", "-n", "4", "-r", "1", "-w", "0", "-ngl", "0", "-t", "2", "-c", "64", "-ctk", type, "-o", format], output));
                return output.ToString();
            }

            using var doc = JsonDocument.Parse(Bench("json"));
            Assert.Equal(2, doc.RootElement.GetArrayLength());
            foreach (var row in doc.RootElement.EnumerateArray())
            {
                Assert.Equal(type, row.GetProperty("type_k").GetString());
                Assert.Equal(type, row.GetProperty("type_v").GetString());
            }

            var markdown = Bench("md");
            Assert.Equal(type == "f32", markdown.Contains("F32 KV", StringComparison.OrdinalIgnoreCase));
            Assert.DoesNotContain("f16", markdown, StringComparison.OrdinalIgnoreCase);
        });
    }

    private static KvCacheArguments Args(params string[] args) => LlamaCliOptions.Parse(args).KvCache;

    private static KvCacheType Effective(KvCacheSettings settings) =>
        new LlmEngineOptions { Compatibility = settings.Compatibility, KvCacheType = settings.Type }.EffectiveKvCacheType;

    private static void WithModel(Action<string, string> test)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "tiny.gguf");
            TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(path);
            test(dir, path);
        }
        finally
        {
            TeddLlmCliTests.CleanupTempDir(dir);
        }
    }
}
