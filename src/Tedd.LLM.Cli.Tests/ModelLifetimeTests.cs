// Purpose: prove that a request cannot lose its model, get the model of another request, delay the requests that can use a loaded model, or stop the process, also when other requests or the
// shutdown release the model at the same time.
// Responsibilities: uses during unload, eviction, expiry and shutdown, requests that wait for the end of other uses, simultaneous loads, files with equal names, the default model of the server,
// clients that do not read, token ids from clients, and the memory of idle KV caches.
// Design intent: gates and the Loading hook put the threads in the order that causes the error. Two tests repeat a race instead, because there is no place for a gate between its steps.
using System.Diagnostics;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using Tedd.LLM.Cli.Commands;
using Tedd.LLM.Cli.Models;
using Tedd.LLM.Cli.Runtime;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Cli.Server;
using Xunit;

namespace Tedd.LLM.Cli.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed class ModelLifetimeTests
{
    private const int Context = 128;
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(60);

    private sealed record Lease(IDisposable Use, LoadedModel Model, bool FreshlyLoaded);

    private static Lease Get(ModelManager manager, string path, int? context = null, TimeSpan? keepAlive = null, CancellationToken ct = default)
    {
        var use = manager.GetOrLoadAsync(path, context, keepAlive: keepAlive, ct: ct).GetAwaiter().GetResult();
        return new(use, use.Model, use.FreshlyLoaded);
    }

    private static Task<GenerationResult> GenerateAsync(LoadedModel model, string prompt, int tokens = 4, bool cache = true, Func<string, Task> onChunk = null, CancellationToken ct = default) =>
        GenerationRunner.GenerateAsync(model, new GenerationRequest
        {
            Prompt = prompt,
            CachePrompt = cache,
            Lookup = false,
            Sampling = new SamplingParams { Temperature = 0, RepeatPenalty = 1, MaxTokens = tokens }
        }, onChunk, freshlyLoaded: false, ct);

    /// <summary>Run a test with the model files a.gguf, b.gguf, c.gguf and other/a.gguf.</summary>
    private static async Task WithManagerAsync(Func<ModelManager, string, Task> test, int maxLoaded = 1)
    {
        var dir = TeddLlmCliTests.CreateTempDir();
        var oldMaxLoaded = Environment.GetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS");
        try
        {
            Environment.SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", maxLoaded.ToString());
            Directory.CreateDirectory(Path.Combine(dir, "other"));
            foreach (var name in new[] { "a.gguf", "b.gguf", "c.gguf", "other/a.gguf" }) TeddLlmCliTests.WriteSyntheticTinyLlamaGguf(Path.Combine(dir, name));
            using var manager = new ModelManager(new ModelStore(Path.Combine(dir, "store"), discoverOllamaStore: false), Context, 0, 2, 2);
            await test(manager, dir);
        }
        finally
        {
            Environment.SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", oldMaxLoaded);
            TeddLlmCliTests.CleanupTempDir(dir);
        }
    }

    private static async Task<(int Status, string Body)> PostAsync(HttpClient http, string url, string json)
    {
        using var response = await http.PostAsync(url, new StringContent(json, Encoding.UTF8, "application/json"));
        return ((int)response.StatusCode, await response.Content.ReadAsStringAsync());
    }

    /// <summary>Run a test with a server. <c>post</c> adds a.gguf as the model of the request.</summary>
    private static Task WithServerAsync(Func<ModelManager, Func<string, string, Task<(int Status, string Body)>>, Task> test) => WithManagerAsync(async (manager, dir) =>
    {
        await using var server = new ApiServer(manager, "127.0.0.1", 0);
        server.Start();
        using var http = new HttpClient { Timeout = Limit };
        var model = JsonSerializer.Serialize(Path.Combine(dir, "a.gguf"));
        await test(manager, (url, body) => PostAsync(http, server.BaseUrl + url, $"{{\"model\":{model},{body}}}"));
    });

    // ---- Uses ----

    [Theory]
    [InlineData("unload")]
    [InlineData("other model")]
    [InlineData("larger context")]
    [InlineData("expiry")]
    [InlineData("shutdown")]
    public Task AModelStaysLoadedUntilItsLastUseEnds(string reason) => WithManagerAsync(async (manager, dir) =>
    {
        var path = Path.Combine(dir, "a.gguf");
        var first = Get(manager, path, keepAlive: TimeSpan.Zero);
        var second = Get(manager, path, keepAlive: TimeSpan.Zero);
        var model = first.Model;
        Assert.Same(model, second.Model);

        void Release()
        {
            switch (reason)
            {
                case "unload": Assert.True(manager.Unload("a.gguf")); break;
                case "other model": Get(manager, Path.Combine(dir, "b.gguf")).Use.Dispose(); break;
                case "larger context": Get(manager, path, 2 * Context).Use.Dispose(); break;
                case "expiry": manager.EvictExpired(); break;
                case "shutdown": manager.Dispose(); break;
            }
        }
        var release = Task.Run(Release);
        // The expiry ignores a model that is in use. The shutdown stops waiting after some time. The others wait for the last use.
        if (reason is "expiry" or "shutdown") await release.WaitAsync(Limit);
        else await Task.WhenAny(release, Task.Delay(200));
        first.Use.Dispose();
        first.Use.Dispose(); // A request that unloads its model ends the use early, and again at the end of its scope.
        Assert.NotEmpty((await GenerateAsync(model, "abc")).GeneratedTokens);
        Assert.Equal(reason is "expiry" or "shutdown", release.IsCompleted);

        second.Use.Dispose();
        await release.WaitAsync(Limit);
        if (reason == "expiry") Release();
        await Assert.ThrowsAsync<ObjectDisposedException>(() => GenerateAsync(model, "abc"));
        Assert.DoesNotContain(model, manager.GetRunningModels());
    });

    [Fact]
    public Task ANewUseNeverGetsAReleasedModel() => LookupDecodingTests.WithModelsAsync(1, async models =>
    {
        var errors = 0;
        var time = Stopwatch.StartNew();
        for (var round = 0; round < 100 && time.Elapsed < TimeSpan.FromSeconds(3); round++) // On a computer with a high load, a round can need 200 ms.
        {
            var model = LoadedModel.Load(models[0].Entry, Context, 0, 1, 1, repackWeights: false);
            using var start = new Barrier(9);
            void UseUntilReleased(int index)
            {
                start.SignalAndWait();
                try
                {
                    while (true)
                    {
                        using (model.Use())
                        {
                            Thread.SpinWait(20);
                            try { model.Use().Dispose(); } // This thread has a use, thus the model cannot be released.
                            catch (ObjectDisposedException) { Interlocked.Increment(ref errors); }
                        }
                        Thread.SpinWait(100 + 37 * index);
                    }
                }
                catch (ObjectDisposedException) { }
            }
            var threads = Enumerable.Range(0, 8).Select(i => Task.Factory.StartNew(() => UseUntilReleased(i), TaskCreationOptions.LongRunning));
            var release = Task.Factory.StartNew(() => { start.SignalAndWait(); model.DisposeWhenIdle(); }, TaskCreationOptions.LongRunning);
            await Task.WhenAll([.. threads, release]).WaitAsync(Limit);
        }
        Assert.Equal(0, errors);
    });

    [Fact]
    public Task EachEndpointEndsItsUse() => WithServerAsync(async (manager, post) =>
    {
        const string Messages = "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]";
        (string Url, string Body, int Status)[] requests =
        [
            ("/api/generate", "\"prompt\":\"\"", 200),
            ("/api/generate", "\"prompt\":\"abc\"", 200),
            ("/api/generate", "\"prompt\":\"abc\",\"stream\":false", 200),
            ("/api/generate", "\"prompt\":\"abc\",\"context\":[-1]", 400),
            ("/api/chat", "\"messages\":[]", 200),
            ("/api/chat", Messages, 200),
            ("/api/chat", Messages + ",\"stream\":false", 200),
            ("/v1/chat/completions", Messages, 200),
            ("/v1/chat/completions", Messages + ",\"stream\":true", 200),
            ("/v1/completions", "\"prompt\":\"abc\"", 200),
            ("/v1/completions", "\"prompt\":\"abc\",\"stream\":true", 200),
            ("/completion", "\"prompt\":\"abc\"", 200),
            ("/completion", "\"prompt\":\"abc\",\"stream\":true", 200),
            ("/infill", "\"input_prefix\":\"a\",\"input_suffix\":\"c\"", 200),
            ("/tokenize", "\"content\":\"abc\"", 200),
            ("/detokenize", "\"tokens\":[4,5]", 200)
        ];
        foreach (var (url, body, status) in requests)
        {
            Assert.Equal(status, (await post(url, body)).Status);
            var model = Assert.Single(manager.GetRunningModels());
            Assert.True(SpinWait.SpinUntil(() => !model.IsBusy, Limit), url + " " + body);
        }
    });

    [Fact]
    public Task RequestsThatUnloadTheModelDoNotDisturbOthers() => WithServerAsync(async (manager, post) =>
    {
        const string Options = ",\"keep_alive\":0,\"options\":{\"num_predict\":4}";
        await Task.WhenAll(Enumerable.Range(0, 4).Select(client => Task.Run(async () =>
        {
            var stream = client % 2 == 0 ? "true" : "false";
            var (url, input) = client < 2 ? ("/api/generate", "\"prompt\":\"abc\"") : ("/api/chat", "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]");
            for (var i = 0; i < 40; i++)
            {
                var (status, body) = await post(url, $"{input},\"stream\":{stream}{Options}");
                Assert.True(status == 200 && body.Contains("\"done\":true"), $"{url} stream={stream}: {status} '{body}'");
            }
        }))).WaitAsync(Limit);
        Assert.True(SpinWait.SpinUntil(() => manager.GetRunningModels().Count == 0, Limit));
    });

    // ---- Requests that wait for the end of other uses ----

    [Theory]
    [InlineData("other model")]
    [InlineData("larger context")]
    public Task AModelInUseStaysAvailableWhileRequestsWaitForItsEnd(string reason) => WithManagerAsync(async (manager, dir) =>
    {
        var path = Path.Combine(dir, "a.gguf");
        Task<Lease> ReplaceAsync(CancellationToken ct) => Task.Run(() => reason == "other model" ? Get(manager, Path.Combine(dir, "b.gguf"), ct: ct) : Get(manager, path, 2 * Context, ct: ct));
        using var cancel = new CancellationTokenSource();
        var first = Get(manager, path);
        var cancelled = ReplaceAsync(cancel.Token);
        var waiting = ReplaceAsync(default);
        await Task.Delay(200);

        var second = await Task.Run(() => Get(manager, path)).WaitAsync(Limit);
        Assert.Same(first.Model, second.Model);
        first.Use.Dispose();
        Assert.NotEmpty((await GenerateAsync(second.Model, "abc")).GeneratedTokens);
        cancel.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => cancelled.WaitAsync(Limit));
        Assert.False(waiting.IsCompleted);

        second.Use.Dispose();
        var last = await waiting.WaitAsync(Limit);
        Assert.Equal(reason == "other model" ? ("b.gguf", Context) : ("a.gguf", 2 * Context), (last.Model.Entry.Name, last.Model.ContextLength));
        Assert.Same(last.Model, Assert.Single(manager.GetRunningModels()));
        last.Use.Dispose();
    });

    [Fact]
    public Task AnUnusedModelIsUnloadedBeforeAModelInUse() => WithManagerAsync(async (manager, dir) =>
    {
        var a = Get(manager, Path.Combine(dir, "a.gguf"), keepAlive: TimeSpan.Zero); // Its keep-alive time ends first.
        Get(manager, Path.Combine(dir, "b.gguf")).Use.Dispose();
        var c = await Task.Run(() => Get(manager, Path.Combine(dir, "c.gguf"))).WaitAsync(Limit);
        Assert.Equal([a.Model, c.Model], manager.GetRunningModels().OrderBy(m => m.Entry.Name));
        a.Use.Dispose();
        c.Use.Dispose();
    }, maxLoaded: 2);

    [Theory]
    [InlineData("/api/generate", "\"model\":\"a.gguf\",\"prompt\":\"\"")] // The command "stop" sends this, with a name and not a path. The last "model" of a request counts.
    [InlineData("/api/generate", "\"prompt\":\"abc\"")]
    [InlineData("/api/chat", "\"model\":\"a.gguf\",\"messages\":[]")]
    [InlineData("/api/chat", "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]")]
    public Task AnUnloadRequestDoesNotWaitForOthersAndDoesNotDelayThem(string url, string body) => WithServerAsync(async (manager, post) =>
    {
        async Task PostAsync(string to, string content) => Assert.Equal(200, (await post(to, content)).Status);
        const string Normal = "\"prompt\":\"abc\"";
        await PostAsync("/api/generate", Normal);
        var model = Assert.Single(manager.GetRunningModels());

        // The use is another client with a long reply. The normal request starts later than the unload request, thus its keep-alive time counts.
        using (model.Use())
        {
            await PostAsync(url, body + ",\"keep_alive\":0");
            await PostAsync("/api/generate", Normal);
        }
        await PostAsync("/api/generate", Normal);
        Assert.Same(model, Assert.Single(manager.GetRunningModels()));

        using (model.Use())
        {
            await PostAsync(url, body + ",\"keep_alive\":0");
            Assert.Same(model, Assert.Single(manager.GetRunningModels()));
        }
        // The timer unloads the model after 15 s at the latest, thus the test must wait for less. It counts steps and not the time, because the computer can stall.
        for (var i = 0; i < 500 && manager.GetRunningModels().Count > 0; i++) await Task.Delay(10);
        Assert.Empty(manager.GetRunningModels());
    });

    [Fact]
    public Task TheLastStartedRequestSetsTheKeepAliveTime() => WithManagerAsync((manager, dir) =>
    {
        var path = Path.Combine(dir, "a.gguf");
        var first = Get(manager, path, keepAlive: TimeSpan.Zero);
        Get(manager, path, keepAlive: TimeSpan.FromMinutes(5)).Use.Dispose();
        first.Use.Dispose();
        manager.EvictWhenUnused(first.Model);
        Assert.Same(first.Model, Assert.Single(manager.GetRunningModels()));

        Get(manager, path, keepAlive: TimeSpan.Zero).Use.Dispose();
        manager.EvictWhenUnused(first.Model);
        Assert.Empty(manager.GetRunningModels());
        return Task.CompletedTask;
    });

    [Fact]
    public Task AStoppedServerEndsTheRequestsThatWaitForAModel() => WithManagerAsync(async (manager, dir) =>
    {
        using var use = Get(manager, Path.Combine(dir, "a.gguf")).Use;
        var server = new ApiServer(manager, "127.0.0.1", 0);
        server.Start();
        var body = $"{{\"model\":{JsonSerializer.Serialize(Path.Combine(dir, "b.gguf"))},\"prompt\":\"abc\",\"messages\":[{{\"role\":\"user\",\"content\":\"abc\"}}]}}";
        string[] urls = ["/api/generate", "/api/chat", "/v1/chat/completions", "/v1/completions", "/completion", "/infill", "/tokenize", "/detokenize"];
        var responses = Array.ConvertAll(urls, async url =>
        {
            using var client = new TcpClient();
            await client.ConnectAsync(IPAddress.Loopback, server.Port);
            await client.GetStream().WriteAsync(Encoding.UTF8.GetBytes($"POST {url} HTTP/1.1\r\nContent-Length: {Encoding.UTF8.GetByteCount(body)}\r\n\r\n{body}"));
            try { return await client.GetStream().ReadAsync(new byte[1]); }
            catch (IOException) { return 0; } // On a slow computer, the server can stop before it accepts the connection.
        });
        await Task.Delay(300);
        Assert.All(responses, r => Assert.False(r.IsCompleted));
        await server.DisposeAsync().AsTask().WaitAsync(Limit);
        Assert.All(await Task.WhenAll(responses).WaitAsync(Limit), length => Assert.Equal(0, length));
    });

    // ---- Loads ----

    [Fact]
    public Task SimultaneousRequestsLoadAModelOnce() => WithManagerAsync(async (manager, dir) =>
    {
        using var gate = new ManualResetEventSlim();
        var loads = 0;
        manager.Loading = _ => { Interlocked.Increment(ref loads); gate.Wait(Limit); };
        var requests = Enumerable.Range(0, 6).Select(_ => Task.Run(() => Get(manager, Path.Combine(dir, "a.gguf")))).ToArray();
        await Task.Delay(200);
        gate.Set();
        var leases = await Task.WhenAll(requests).WaitAsync(Limit);
        Assert.Equal(1, loads);
        Assert.Single(leases, l => l.FreshlyLoaded);
        Assert.All(leases, l => Assert.Same(leases[0].Model, l.Model));
        foreach (var lease in leases) lease.Use.Dispose();
    });

    [Fact]
    public Task ARequestGetsItsContextAlsoDuringTheLoadOfAnother() => WithManagerAsync(async (manager, dir) =>
    {
        var path = Path.Combine(dir, "a.gguf");
        ManualResetEventSlim[] gates = [new(), new()];
        var loads = 0;
        manager.Loading = _ => gates[Interlocked.Increment(ref loads) - 1].Wait(Limit);
        var small = Task.Run(() => Get(manager, path, Context));
        Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref loads) == 1, Limit));
        var large = Task.Run(() => Get(manager, path, 8 * Context));
        await Task.Delay(100);
        gates[0].Set();
        (await small.WaitAsync(Limit)).Use.Dispose();
        gates[1].Set();
        var lease = await large.WaitAsync(Limit);
        Assert.Equal(8 * Context, lease.Model.ContextLength);
        lease.Use.Dispose();
    });

    [Fact]
    public Task ALoadDoesNotDelayTheRequestsForOtherModels() => WithManagerAsync(async (manager, dir) =>
    {
        using var gate = new ManualResetEventSlim();
        using var started = new ManualResetEventSlim();
        manager.Loading = entry =>
        {
            if (entry.Name != "a.gguf") return;
            started.Set();
            gate.Wait(Limit);
        };
        var a = Task.Run(() => Get(manager, Path.Combine(dir, "a.gguf")));
        Assert.True(started.Wait(Limit));
        var b = await Task.Run(() => Get(manager, Path.Combine(dir, "b.gguf"))).WaitAsync(Limit);
        Assert.NotEmpty((await GenerateAsync(b.Model, "abc")).GeneratedTokens);
        Assert.False(a.IsCompleted);
        gate.Set();
        (await a.WaitAsync(Limit)).Use.Dispose();
        b.Use.Dispose();
    });

    [Fact]
    public Task AFailedLoadDoesNotStopTheNextRequest() => WithManagerAsync(async (manager, dir) =>
    {
        var path = Path.Combine(dir, "a.gguf");
        using var gate = new ManualResetEventSlim();
        var loads = 0;
        manager.Loading = _ =>
        {
            if (Interlocked.Increment(ref loads) > 1) return;
            gate.Wait(Limit);
            throw new IOException("The file cannot be read.");
        };
        var first = Task.Run(() => Get(manager, path));
        Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref loads) == 1, Limit));
        var second = Task.Run(() => Get(manager, path));
        await Task.Delay(100);
        gate.Set();
        await Assert.ThrowsAsync<IOException>(() => first.WaitAsync(Limit));
        (await second.WaitAsync(Limit)).Use.Dispose();
        Assert.Equal(2, loads);
    });

    [Fact]
    public Task FilesWithTheSameNameAreDifferentModels() => WithManagerAsync((manager, dir) =>
    {
        foreach (var path in new[] { Path.Combine(dir, "a.gguf"), Path.Combine(dir, "other", "a.gguf"), Path.Combine(dir, "a.gguf") })
        {
            var lease = Get(manager, path);
            Assert.Equal(path, lease.Model.Entry.ModelPath);
            Assert.True(lease.FreshlyLoaded);
            lease.Use.Dispose();
        }
        return Task.CompletedTask;
    });

    [Fact]
    public Task FilesWithTheSameNameCanBeLoadedAtTheSameTime() => WithManagerAsync(async (manager, dir) =>
    {
        string first = Path.Combine(dir, "a.gguf"), second = Path.Combine(dir, "other", "a.gguf");
        using var gate = new ManualResetEventSlim();
        using var started = new ManualResetEventSlim();
        manager.Loading = entry =>
        {
            if (entry.ModelPath != second) return;
            started.Set();
            gate.Wait(Limit);
        };
        var load = Task.Run(() => Get(manager, second));
        Assert.True(started.Wait(Limit));
        (await Task.Run(() => Get(manager, first)).WaitAsync(Limit)).Use.Dispose();
        gate.Set();
        (await load.WaitAsync(Limit)).Use.Dispose();
        foreach (var path in new[] { first, second, first })
        {
            var lease = Get(manager, path);
            Assert.False(lease.FreshlyLoaded);
            Assert.Equal(path, lease.Model.Entry.ModelPath);
            lease.Use.Dispose();
        }

        // A path means one file, and a name means each file with this name.
        manager.Expire(Path.Combine(dir, "other", "..", "a.gguf"));
        Assert.Equal(second, Assert.Single(manager.GetRunningModels()).Entry.ModelPath);
        Get(manager, first).Use.Dispose();
        manager.Expire("a.gguf");
        Assert.Empty(manager.GetRunningModels());
        foreach (var name in new[] { "a\0b", new string('a', 40_000) }) manager.Expire(name); // Names that cannot be a path are no error.
    }, maxLoaded: 2);

    [Fact]
    public Task ANewVersionOfAModelInTheStoreReplacesTheOldOne() => WithManagerAsync((manager, dir) =>
    {
        foreach (var name in new[] { "a.gguf", "b.gguf" })
        {
            var path = Path.Combine(dir, name);
            manager.Store.CreateFromModelfile("test", new ParsedModelfile { From = path });
            Get(manager, "test").Use.Dispose();
            Assert.Equal(path, Assert.Single(manager.GetRunningModels()).Entry.ModelPath);
        }
        manager.Expire("Test");
        Assert.Empty(manager.GetRunningModels());
        return Task.CompletedTask;
    }, maxLoaded: 2);

    [Fact]
    public Task AServerFindsItsModelOutsideOfTheWorkingDirectory() => WithManagerAsync(async (_, dir) =>
    {
        var models = Environment.GetEnvironmentVariable("OLLAMA_MODELS");
        using var stop = new CancellationTokenSource();
        try
        {
            Environment.SetEnvironmentVariable("OLLAMA_MODELS", Path.Combine(dir, "store"));
            var probe = new TcpListener(IPAddress.Loopback, 0);
            probe.Start();
            var port = ((IPEndPoint)probe.LocalEndpoint).Port;
            probe.Stop();
            var url = $"http://127.0.0.1:{port}";
            var server = Task.Run(() => OllamaCommandHandler.RunServeAsync(["-m", Path.Combine(dir, "a.gguf"), "--port", port.ToString(), "-ngl", "0", "-c", "128", "-t", "2", "-tb", "2", "-q"], true, stop.Token));

            using var http = new HttpClient { Timeout = Limit };
            string list = null;
            while (list == null)
            {
                await Task.Delay(200);
                try { list = await http.GetStringAsync(url + "/v1/models"); }
                catch (HttpRequestException) when (!server.IsCompleted) { }
            }
            var (status, body) = await PostAsync(http, url + "/completion", "{\"prompt\":\"abc\",\"n_predict\":4}");
            Assert.True(status == 200, body);

            // A client can also send the name from the list of models.
            using var json = JsonDocument.Parse(list);
            var id = json.RootElement.GetProperty("data")[0].GetProperty("id").GetString();
            (status, body) = await PostAsync(http, url + "/completion", $"{{\"model\":{JsonSerializer.Serialize(id)},\"prompt\":\"abc\",\"n_predict\":4}}");
            Assert.True(status == 200, body);

            stop.Cancel();
            Assert.Equal(0, await server.WaitAsync(Limit));
        }
        finally
        {
            stop.Cancel();
            Environment.SetEnvironmentVariable("OLLAMA_MODELS", models);
        }
    });

    // ---- Shutdown ----

    /// <summary>Send a request without HttpClient, which sends it again when the server closes the connection.</summary>
    private static async Task<NetworkStream> SendAsync(TcpClient client, MiniHttpServer server)
    {
        await client.ConnectAsync(server.BoundEndPoint);
        await client.GetStream().WriteAsync("GET / HTTP/1.1\r\n\r\n"u8.ToArray());
        return client.GetStream();
    }

    [Fact]
    public async Task AStoppedServerHasEndedItsRequestsAndClosedItsPort()
    {
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var ended = 0;
        var server = new MiniHttpServer("127.0.0.1", 0, async (_, _, ct) =>
        {
            started.SetResult();
            try { await Task.Delay(Timeout.Infinite, ct); }
            finally
            {
                await Task.Delay(200, CancellationToken.None); // A forward pass does not end immediately.
                Volatile.Write(ref ended, 1);
            }
        });
        server.Start();
        var endPoint = server.BoundEndPoint;
        using var client = new TcpClient();
        var response = await SendAsync(client, server);
        await started.Task.WaitAsync(Limit);
        await server.DisposeAsync().AsTask().WaitAsync(Limit);
        Assert.Equal(1, Volatile.Read(ref ended));
        Assert.Equal(0, await response.ReadAsync(new byte[1]).AsTask().WaitAsync(Limit));

        var next = new TcpListener(endPoint);
        next.Start();
        next.Stop();
    }

    [Fact]
    public async Task AStoppedServerDoesNotWaitForeverForARequest()
    {
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var pass = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var server = new MiniHttpServer("127.0.0.1", 0, (_, _, _) => { started.SetResult(); return pass.Task; }) { StopTimeout = TimeSpan.FromMilliseconds(100) };
        server.Start();
        using var client = new TcpClient();
        var response = await SendAsync(client, server);
        await started.Task.WaitAsync(Limit);
        await server.DisposeAsync().AsTask().WaitAsync(Limit);
        pass.SetResult();
        Assert.Equal(0, await response.ReadAsync(new byte[1]).AsTask().WaitAsync(Limit));
    }

    [Fact]
    public Task NoGenerationRunsAfterTheServerHasStopped() => WithManagerAsync(async (manager, dir) =>
    {
        var server = new ApiServer(manager, "127.0.0.1", 0);
        server.Start();
        using var http = new HttpClient { Timeout = Limit };
        // The reply has 30000 tokens. It needs much more time than the shutdown.
        using var request = new HttpRequestMessage(HttpMethod.Post, server.BaseUrl + "/api/generate")
        {
            Content = new StringContent($"{{\"model\":{JsonSerializer.Serialize(Path.Combine(dir, "a.gguf"))},\"prompt\":\"abc\",\"raw\":true,\"options\":{{\"num_ctx\":30000,\"temperature\":0,\"repeat_penalty\":1}}}}", Encoding.UTF8, "application/json")
        };
        using var response = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead);
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync());
        Assert.NotNull(await reader.ReadLineAsync().WaitAsync(Limit));
        var model = Assert.Single(manager.GetRunningModels());
        Assert.True(model.IsBusy);
        await server.DisposeAsync().AsTask().WaitAsync(Limit);
        Assert.False(model.IsBusy);
    });

    [Fact]
    public Task AModelThatIsLoadedDuringTheShutdownIsReleased() => WithManagerAsync(async (manager, dir) =>
    {
        var path = Path.Combine(dir, "a.gguf");
        using var gate = new ManualResetEventSlim();
        using var started = new ManualResetEventSlim();
        manager.Loading = _ => { started.Set(); gate.Wait(Limit); };
        var load = Task.Run(() => Get(manager, path));
        Assert.True(started.Wait(Limit));
        manager.Dispose();
        gate.Set();
        await Assert.ThrowsAsync<ObjectDisposedException>(() => load.WaitAsync(Limit));
        File.Delete(path); // Not possible in Windows while the weights are mapped.
        Assert.Throws<ObjectDisposedException>(() => Get(manager, Path.Combine(dir, "b.gguf")));
    });

    [Fact]
    public Task ACancelledPromptThatWaitsForTheEngineIsNotEvaluated() => LookupDecodingTests.WithModelsAsync(1, async models =>
    {
        var model = models[0];
        using var gate = new ManualResetEventSlim();
        using var started = new ManualResetEventSlim();
        using var cancel = new CancellationTokenSource();
        var pass = Task.Run(() => model.Scheduler.RunAsync(() => { started.Set(); gate.Wait(Limit); }));
        Assert.True(started.Wait(Limit));
        var generation = GenerateAsync(model, "abc", ct: cancel.Token);
        cancel.Cancel();
        gate.Set();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => generation.WaitAsync(Limit));
        await pass.WaitAsync(Limit);
        Assert.All(model.Slots.All, s => Assert.Null(s.Sequence));
    });

    // ---- Clients that do not read ----

    [Fact]
    public async Task ARequestEndsWhenItsClientDoesNotRead()
    {
        var ended = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        await using var server = new MiniHttpServer("127.0.0.1", 0, async (_, response, ct) =>
        {
            try
            {
                await response.BeginStreamAsync(200, "text/plain", ct);
                while (true) await response.WriteChunkAsync(new byte[1000], ct);
            }
            finally { ended.SetResult(); }
        }) { WriteTimeout = TimeSpan.FromMilliseconds(200) };
        server.Start();
        using var client = new TcpClient();
        await SendAsync(client, server);
        await ended.Task.WaitAsync(Limit);
    }

    private sealed class Connection : MemoryStream
    {
        public int LargestWrite { get; private set; }

        public override ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken ct = default)
        {
            LargestWrite = Math.Max(LargestWrite, buffer.Length);
            return base.WriteAsync(buffer, ct);
        }
    }

    [Fact]
    public async Task ALargeResponseHasManyWrites()
    {
        // Each write has its own time limit. With one write, a slow client could not get this response.
        var body = new byte[1_000_000];
        new Random(1).NextBytes(body);
        var connection = new Connection();
        await new MiniHttpResponse(connection, isHead: false, corsOrigin: null, writeTimeout: Limit).SendBytesAsync(200, body, "application/octet-stream", CancellationToken.None);
        Assert.InRange(connection.LargestWrite, 1, 64 * 1024);
        Assert.True(connection.ToArray().AsSpan().EndsWith(body));
    }

    // ---- Token ids from clients ----

    [Theory]
    [InlineData("")] // The default of /api/generate is a stream.
    [InlineData(",\"stream\":true")]
    [InlineData(",\"stream\":false")]
    public Task AnInvalidTokenIdInTheContextIsAnError(string stream) => WithServerAsync(async (_, post) =>
    {
        // The last id stops the process if it gets to the engine. The others are harmless, thus they must be the first.
        foreach (var id in new[] { "-1", "32", "3000000000", "1.5", "\"a\"", "null", "2000000000" })
        {
            var (status, body) = await post("/api/generate", $"\"prompt\":\"a\",\"context\":[4,{id}]{stream}");
            Assert.True(status == 400 && body.Contains("invalid token id"), $"{id}: {status} {body}");
        }
        var valid = await post("/api/generate", $"\"prompt\":\"a\",\"context\":[0,31]{stream}");
        Assert.True(valid.Status == 200 && valid.Body.Contains("\"done\":true"), valid.Body);
    });

    [Fact]
    public Task AnInvalidTokenIdDoesNotGetToTheEngine() => LookupDecodingTests.WithModelsAsync(1, async models =>
    {
        foreach (var id in new[] { -1, 32, 2000000000 })
            await Assert.ThrowsAsync<ArgumentException>(() => GenerationRunner.GenerateAsync(models[0], new GenerationRequest { Prompt = "a", PreTokenizedContext = [4, id] }, null, false, default));
    });

    [Fact]
    public Task AnInvalidTokenIdCannotBeDetokenized() => WithServerAsync(async (_, post) =>
    {
        foreach (var id in new[] { "-1", "32", "2000000000", "3000000000", "1.5", "\"a\"" })
        {
            var (status, body) = await post("/detokenize", $"\"tokens\":[4,{id}]");
            Assert.True(status == 400 && body.Contains("invalid token id"), $"{id}: {status} {body}");
        }
        Assert.Equal((200, "{\"content\":\"ab\"}"), await post("/detokenize", "\"tokens\":[4,5]"));
    });

    // ---- Idle KV caches ----

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public Task IdleCachesNeedNotMoreThanOneContext(bool reusable) => LookupDecodingTests.WithModelsAsync(1, async models =>
    {
        // Four generations with 1000 tokens each run at the same time, thus each one needs its own cache.
        var model = models[0];
        var all = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var arrived = 0;
        await Task.WhenAll(Enumerable.Range(0, 4).Select(i => Task.Run(() => GenerateAsync(model, new string((char)('a' + i), 1000), cache: reusable, onChunk: _ =>
        {
            if (Interlocked.Increment(ref arrived) == 4) all.SetResult();
            return all.Task;
        })))).WaitAsync(Limit);
        Assert.True(SpinWait.SpinUntil(() => !model.IsBusy, Limit));
        Assert.InRange(model.Slots.All.Sum(s => s.Sequence?.TokenCount ?? 0), 1, model.ContextLength);
    }, parallel: 4, context: 1200);

    [Fact]
    public Task ARequestWithoutCacheDoesNotRemoveTheCacheOfAConversation() => LookupDecodingTests.WithModelsAsync(1, async models =>
    {
        var model = models[0];
        var conversation = new string('a', 700);
        await GenerateAsync(model, conversation);
        await GenerateAsync(model, new string('b', 700), cache: false);
        Assert.True(SpinWait.SpinUntil(() => !model.IsBusy, Limit));
        Assert.InRange(model.Slots.All.Sum(s => s.Sequence?.TokenCount ?? 0), 1, model.ContextLength);
        Assert.InRange((await GenerateAsync(model, conversation + "b")).CachedPrefixCount, 700, 710);
    }, parallel: 4, context: 1200);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public Task AShortPromptDoesNotKeepTheMemoryOfALongOne(bool reusable) => LookupDecodingTests.WithModelsAsync(1, async models =>
    {
        var model = models[0];
        (Task<GenerationResult> Result, Task Started) Start(string prompt, TaskCompletionSource end, bool cache)
        {
            var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            return (Task.Run(() => GenerateAsync(model, prompt, cache: cache, onChunk: _ => { started.TrySetResult(); return end.Task; })), started.Task);
        }

        // Four generations with long prompts run at the same time. Then a short prompt takes each of the first three caches. The fourth one belongs to a conversation, which is then the oldest.
        var ends = Enumerable.Range(0, 5).Select(_ => new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously)).ToArray();
        var longs = Enumerable.Range(0, 4).Select(i => Start(new string((char)('a' + i), 1000), ends[i], cache: true)).ToArray();
        await Task.WhenAll(longs.Select(g => g.Started)).WaitAsync(Limit);
        string[] prompts = ["xyze", "xyzf", "xyzg"];
        var shorts = new List<Task>();
        for (var i = 0; i < 4; i++)
        {
            ends[i].SetResult();
            await longs[i].Result.WaitAsync(Limit);
            if (i == 3) break;
            var (result, started) = Start(prompts[i], ends[4], reusable);
            await started.WaitAsync(Limit);
            shorts.Add(result);
        }
        ends[4].SetResult();
        await Task.WhenAll(shorts).WaitAsync(Limit);
        Assert.True(SpinWait.SpinUntil(() => !model.IsBusy, Limit));

        Assert.InRange(model.Slots.All.Sum(s => s.Sequence?.KvLayers.Max(l => l?.CapacityTokens ?? 0) ?? 0), 1, 2 * model.ContextLength);
        Assert.Equal(reusable ? 4 : 1, model.Slots.All.Count(s => s.Cached.Count > 0));
        Assert.InRange((await GenerateAsync(model, new string('d', 1000) + "x")).CachedPrefixCount, 1000, 1010);
        if (!reusable) return;
        var cached = new List<GenerationResult>();
        foreach (var prompt in prompts) cached.Add(await GenerateAsync(model, prompt + "abc"));
        for (var i = 0; i < prompts.Length; i++)
        {
            Assert.InRange(cached[i].CachedPrefixCount, prompts[i].Length, prompts[i].Length + 1);
            Assert.Equal((await GenerateAsync(model, prompts[i] + "abc", cache: false)).GeneratedTokens, cached[i].GeneratedTokens);
        }
    }, parallel: 4, context: 1200);
}
