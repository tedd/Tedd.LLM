// Purpose: prove that a change of one model in the store does not damage other models or files.
// Responsibilities: names that are paths.
// Design intent: small stores in a new directory, without a server.
using Tedd.LLM.Cli.Models;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

public sealed class ModelStoreTests
{
    /// <summary>Run a test with an empty store, which is some levels below the directory of the test.</summary>
    private static void WithStore(Action<ModelStore, string> test)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        try { test(new ModelStore(Path.Combine(dir, "a", "b", "store"), discoverOllamaStore: false), dir); }
        finally { TeddLlmCliTests.CleanupTempDir(dir); }
    }

    // ---- Names that are paths ----

    [Theory]
    [InlineData("../../..:file")]
    [InlineData("../..:file")]
    [InlineData("../../x:file")]
    [InlineData("x/../..:file")]
    public void ANameDoesNotReachAFileOutsideOfTheModels(string name) => WithStore((store, dir) =>
    {
        store.EnsureDirectories();
        for (var d = store.PrimaryRoot; d.Length >= dir.Length; d = Path.GetDirectoryName(d))
        {
            File.WriteAllText(Path.Combine(d, "file"), "not a manifest");
            Directory.CreateDirectory(Path.Combine(d, "x"));
            File.WriteAllText(Path.Combine(d, "x", "file"), "not a manifest");
        }
        var files = Directory.GetFiles(dir, "file", SearchOption.AllDirectories);
        Assert.Equal(8, files.Length);
        Assert.Null(store.Resolve(name));
        Assert.False(store.Contains(name));
        Assert.False(store.DeleteModel(name));
        Assert.All(files, f => Assert.True(File.Exists(f)));
    });
}
