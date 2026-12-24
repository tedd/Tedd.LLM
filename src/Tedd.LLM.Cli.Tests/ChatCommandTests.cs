// Purpose: tests for the commands /save, /set, /load and /clear in the chat of `tedd-llm run`.
// Responsibilities: /save stores what the user set and nothing else, a wrong value changes nothing, an error does not end the chat, and the messages of a model stay in each chat.
// Design intent: the tests read the stored model, or compare the text of the chat with the text of a command with the same values.
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Templates;
using Xunit;
using static Tedd.LLM.Cli.Tests.SamplingPresetTests;

namespace Tedd.LLM.Cli.Tests;

// Not parallel: the tests change the console streams and OLLAMA_MODELS.
[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class ChatCommandTests
{
    private const string Prompt = "abc";
    private static readonly string[] Common = ["--raw", "-s", "14", "-n", "60", .. Engine];

    /// <summary>Run a chat and return its text and its messages on stderr. The chat must end without an error.</summary>
    private static async Task<(string Text, string Messages)> ChatAsync(string[] input, params string[] args)
    {
        var stderr = Console.Error;
        using var messages = new StringWriter();
        Console.SetError(messages);
        try
        {
            return (await DispatchAsync([.. input, "/bye"], ["run", .. args]), messages.ToString());
        }
        finally
        {
            Console.SetError(stderr);
        }
    }

    private static string Show(string model) => string.Join("; ", new ModelStore().Resolve(model).Parameters.OrderBy(p => p.Key).Select(p => $"{p.Key} {string.Join('|', p.Value)}"));

    private static IEnumerable<string> Texts(List<ChatMessage> messages) => messages.Select(m => $"{m.Role} {m.Content}");

    // The model "layered" has top_k 12 and min_p 0.05. Its GGUF file has the temperature 1.
    [Theory]
    [InlineData("none")]
    [InlineData("ollama")]
    public Task SaveWithoutChangesKeepsTheValuesOfTheModel(string compat) => WithModelsAsync(async _ =>
    {
        var (_, messages) = await ChatAsync(["/save same"], ["layered", "--compat", compat, .. Engine]);
        Assert.Contains("Created new model 'same'", messages);
        Assert.DoesNotContain("Saved parameters", messages);
        Assert.Equal("min_p 0.05; top_k 12", Show("same"));
    });

    [Theory]
    [InlineData("temperature 0.7", "min_p 0.05; temperature 0.7; top_k 12")]
    [InlineData("TOP_K 3", "min_p 0.05; top_k 3")]
    [InlineData("top_p 0.4", "min_p 0.05; top_k 12; top_p 0.4")]
    [InlineData("min_p 0", "min_p 0; top_k 12")]
    [InlineData("typical_p 0.4", "min_p 0.05; top_k 12; typical_p 0.4")]
    [InlineData("repeat_penalty 1.2", "min_p 0.05; repeat_penalty 1.2; top_k 12")]
    [InlineData("repeat_last_n -1", "min_p 0.05; repeat_last_n -1; top_k 12")]
    [InlineData("presence_penalty 1", "min_p 0.05; presence_penalty 1; top_k 12")]
    [InlineData("frequency_penalty 1", "frequency_penalty 1; min_p 0.05; top_k 12")]
    [InlineData("mirostat 2", "min_p 0.05; mirostat 2; top_k 12")]
    [InlineData("mirostat_tau 4", "min_p 0.05; mirostat_tau 4; top_k 12")]
    [InlineData("mirostat_eta 0.2", "min_p 0.05; mirostat_eta 0.2; top_k 12")]
    [InlineData("seed 99999999999", "min_p 0.05; seed 99999999999; top_k 12")]
    [InlineData("num_predict 5", "min_p 0.05; num_predict 5; top_k 12")]
    [InlineData("num_ctx 96", "min_p 0.05; num_ctx 96; top_k 12")]
    [InlineData("num_thread 1", "min_p 0.05; num_thread 1; top_k 12")]
    [InlineData("num_gpu 0", "min_p 0.05; num_gpu 0; top_k 12")]
    [InlineData("stop User: \"two words\"", "min_p 0.05; stop User:|two words; top_k 12")]
    public Task SaveStoresAValueOfSet(string parameter, string expected) => WithModelsAsync(async _ =>
    {
        await ChatAsync([$"/set parameter {parameter}", "/save new"], ["layered", .. Engine]);
        Assert.Equal(expected, Show("new"));
    });

    [Fact]
    public Task SaveStoresTheOptionsOfTheCommand() => WithModelsAsync(async path =>
    {
        var (_, messages) = await ChatAsync(["/set parameter temperature 0.7", "/set system \"be brief\"", "/save new"], [path, "--temp", "0.5", "--min-p", "0.3", .. Common]);
        Assert.Equal("min_p 0.3; num_predict 60; seed 14; temperature 0.7", Show("new"));
        Assert.Contains("Saved parameters: ", messages);
        var model = new ModelStore().Resolve("new");
        Assert.Equal((path, "\"be brief\""), (model.ModelPath, model.SystemPrompt));

        // The generated Modelfile gives the same model.
        var copy = new ModelStore().CreateFromModelfile("copy", ModelfileParser.Parse(model.ModelfileText));
        Assert.Equal((Show("new"), model.SystemPrompt, path), (Show("copy"), copy.SystemPrompt, copy.ModelPath));
    });

    [Fact]
    public Task TheSavedModelGivesTheTextOfTheChat() => WithModelsAsync(async _ =>
    {
        var (text, _) = await ChatAsync(["/set parameter top_k 3", "/save new", Prompt], ["layered", "--min-p", "0.01", .. Common]);
        var saved = await DispatchAsync([], ["run", "new", Prompt, "--raw", .. Engine]);
        Assert.Contains(">>> " + saved, text);
        Assert.NotEqual(saved, await DispatchAsync([], ["run", "layered", Prompt, .. Common]));
    });

    [Fact]
    public Task TheStopSequencesOfTheModelAndOfTheChatAreSaved() => WithModelsAsync(async path =>
    {
        new ModelStore().CreateFromModelfile("ends", ModelfileParser.Parse($"FROM {path}\nPARAMETER stop d"));
        await ChatAsync(["/set parameter stop a", "/set parameter stop b", "/save new"], ["ends", .. Engine]);
        Assert.Equal("stop d|b", Show("new")); // The second /set replaces the first.
    });

    [Theory]
    [InlineData("temprature 1", "unknown parameter 'temprature'")]
    [InlineData("num_batch 8", "unknown parameter 'num_batch'")]
    [InlineData("temperature abc", "invalid float value 'abc' for 'temperature'")]
    [InlineData("temperature 0,7", "invalid float value '0,7' for 'temperature'")]
    [InlineData("temperature NaN", "invalid float value 'NaN' for 'temperature'")]
    [InlineData("top_k 1.5", "invalid int value '1.5' for 'top_k'")]
    [InlineData("top_k 1 2", "'top_k' needs one value")]
    [InlineData("stop \"\"", "'stop' needs a text")]
    public Task AWrongValueChangesNothing(string parameter, string error) => WithModelsAsync(async _ =>
    {
        var (text, messages) = await ChatAsync([$"/set parameter {parameter}", "/save new", Prompt], ["layered", .. Common]);
        Assert.Contains($"Couldn't set parameter: {error}", messages);
        Assert.Equal("min_p 0.05; num_predict 60; seed 14; top_k 12", Show("new"));
        Assert.Contains(">>> " + await DispatchAsync([], ["run", "layered", Prompt, .. Common]), text);
    });

    [Fact]
    public Task AFailedCommandKeepsTheChat() => WithModelsAsync(async path =>
    {
        File.WriteAllText(Path.Combine(Path.GetDirectoryName(path), "bad.gguf"), "not a model");
        var count = new ModelStore().ListModels().Count;
        var (text, messages) = await ChatAsync(["/save a:", "/save", "/save x y", "/load missing", $"/load {Path.Combine(Path.GetDirectoryName(path), "bad.gguf")}", Prompt], ["layered", .. Common]);
        Assert.Contains("cannot create the model 'a:'", messages);
        Assert.Equal(3, messages.Split("Usage: /save <model>").Length);
        Assert.Contains("model 'missing' not found", messages);
        Assert.Equal(count, new ModelStore().ListModels().Count);
        Assert.Contains(">>> " + await DispatchAsync([], ["run", "layered", Prompt, .. Common]), text);
    });

    [Fact]
    public Task SaveTellsWhatAModelCannotStore() => WithModelsAsync(async path =>
    {
        const string note = "thus they are not saved";
        Assert.DoesNotContain(note, (await ChatAsync(["/save new"], [path, .. Engine])).Messages);
        Assert.Contains(note, (await ChatAsync(["/set format json", "/save new"], [path, .. Engine])).Messages);
        Assert.Contains(note, (await ChatAsync(["/save new"], [path, "--grammar", "root ::= \"a\"", .. Engine])).Messages);
        Assert.Contains(note, (await ChatAsync(["/set nothink", "/save new"], [path, .. Engine])).Messages);
    });

    // The size of the context limits the text.
    [Fact]
    public Task SetLoadsTheModelAgainForAnEngineParameter() => WithModelsAsync(async path =>
    {
        string[] common = ["--raw", "-s", "14", "--grammar", "root ::= [a-z]{100}", "-ngl", "0", "-t", "2", "-ctk", "f32"];
        var expected = await DispatchAsync([], ["run", path, Prompt, "-c", "64", .. common]);
        Assert.NotEqual(expected, await DispatchAsync([], ["run", path, Prompt, "-c", "128", .. common]));
        var (text, messages) = await ChatAsync(["/set parameter num_ctx 64", Prompt], [path, "-c", "128", .. common]);
        Assert.Contains(">>> " + expected, text);
        Assert.Contains("Loaded the model again", messages);
        Assert.DoesNotContain("Loaded the model again", (await ChatAsync(["/set parameter num_ctx 128", "/set parameter top_k 3"], [path, "-c", "128", .. common])).Messages);

        // The parameters of the first model do not apply to the model of /load.
        new ModelStore().CreateFromModelfile("short", ModelfileParser.Parse($"FROM {path}\nPARAMETER num_ctx 64"));
        new ModelStore().CreateFromModelfile("long", ModelfileParser.Parse($"FROM {path}\nPARAMETER num_ctx 128"));
        Assert.Contains(">>> " + expected, (await ChatAsync(["/load short", Prompt], ["long", .. common])).Text);
    });

    // The tiny model has no chat template, thus the prompt contains the messages as they are.
    [Fact]
    public Task TheMessagesOfTheModelStayInEachChat() => WithModelsAsync(async path =>
    {
        var store = new ModelStore();
        store.CreateFromModelfile("taught", ModelfileParser.Parse($"FROM {path}\nMESSAGE user one\nMESSAGE assistant two"));
        string[] common = ["-s", "14", "-n", "20", .. Engine, "-c", "512"]; // With 128 tokens, the chat would lose these messages.
        var expected = (await ChatAsync([Prompt], ["taught", .. common])).Text;
        Assert.NotEqual(expected, (await ChatAsync([Prompt], [path, .. common])).Text);
        Assert.Equal(expected, (await ChatAsync(["/clear", Prompt], ["taught", .. common])).Text.Replace(">>> >>> ", ">>> "));
        Assert.Equal(expected, (await ChatAsync(["/load taught", Prompt], [path, .. common])).Text.Replace(">>> >>> ", ">>> "));

        // A new model has the messages of its parent, or its own.
        await ChatAsync(["/save heir"], ["taught", .. common]);
        Assert.Equal(["user one", "assistant two"], Texts(store.Resolve("heir").Messages));
        Assert.Equal(["user three"], Texts(store.CreateFromModelfile("own", ModelfileParser.Parse("FROM taught\nMESSAGE user three")).Messages));
    });

    [Fact]
    public Task AModelWithoutATextGetsACompleteModelfile() => WithModelsAsync(path =>
    {
        var mf = new ParsedModelfile { From = path, System = "a \"b\"\nc", Template = "{{ .Prompt }} ", License = "free\nfor all" };
        mf.AddParameter("stop", "\n");
        mf.AddParameter("stop", " \"x");
        mf.AddParameter("stop", "y");
        mf.Messages.Add(new ChatMessage("user", "one\ntwo"));
        mf.Messages.Add(new ChatMessage("assistant", ""));
        var store = new ModelStore();
        var model = store.CreateFromModelfile("made", mf);
        var copy = store.CreateFromModelfile("copy", ModelfileParser.Parse(model.ModelfileText));
        Assert.Equal((mf.System, mf.Template, mf.License), (copy.SystemPrompt, copy.Template, copy.License));
        Assert.Equal(["\n", " \"x", "y"], copy.Parameters["stop"]);
        Assert.Equal(Texts(mf.Messages), Texts(copy.Messages));
        return Task.CompletedTask;
    });
}
