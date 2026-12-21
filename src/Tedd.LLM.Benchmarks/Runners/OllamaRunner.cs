// Purpose: benchmark runner for native C/C++ Ollama via OllamaSharp API (CPU and GPU modes).
// Responsibilities: connect to a running Ollama server or spawn a temporary local ollama serve instance, optionally import a local GGUF via Modelfile, measure prompt_eval and eval tok/s, and clean up temporary models.
using System.Diagnostics;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using OllamaSharp;
using OllamaSharp.Models;
using Tedd.LLM.Model;

namespace Tedd.LLM.Benchmarks.Runners;

public static class OllamaRunner
{
    private static readonly string[] DefaultSearchPaths =
    [
        @"C:\Users\tedd\.openhuman\bin\ollama\ollama.exe",
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Programs\Ollama\ollama.exe")
    ];

    public static string ResolveExecutable(string explicitPath)
    {
        if (!string.IsNullOrWhiteSpace(explicitPath) && File.Exists(explicitPath))
            return explicitPath;

        foreach (var candidate in DefaultSearchPaths)
        {
            if (File.Exists(candidate)) return candidate;
        }

        var pathEnv = Environment.GetEnvironmentVariable("PATH") ?? "";
        foreach (var dir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            var full = Path.Combine(dir.Trim(), OperatingSystem.IsWindows() ? "ollama.exe" : "ollama");
            if (File.Exists(full)) return full;
        }
        return null;
    }

    public static async Task<EngineBenchmarkResult> RunAsync(BenchmarkConfig cfg, bool useGpu)
    {
        var engineName = useGpu ? "ollama-gpu" : "ollama-cpu";
        var modelInfo = new FileInfo(cfg.ModelPath);

        Process managedServer = null;
        string createdTempModel = null;
        string tempModelfile = null;
        string ollamaExe = ResolveExecutable(cfg.OllamaExePath);
        string activeUrl = cfg.OllamaUrl;

        try
        {
            string promptText;
            using (var teddWeights = LlmWeights.Load(cfg.ModelPath))
            {
                (promptText, _) = PromptHelper.BuildExactPrompt(teddWeights.Tokenizer, cfg.PromptTokens);
            }

            // Ensure Ollama HTTP endpoint is reachable; start a temporary dedicated server if not.
            if (!await IsServerReadyAsync(activeUrl))
            {
                if (ollamaExe == null)
                    throw new InvalidOperationException("Ollama server not reachable and ollama executable not found. Pass --ollama-exe or --ollama-url.");

                var port = GetFreeTcpPort();
                activeUrl = $"http://127.0.0.1:{port}";
                var psi = new ProcessStartInfo
                {
                    FileName = ollamaExe,
                    Arguments = "serve",
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
                psi.Environment["OLLAMA_HOST"] = $"127.0.0.1:{port}";
                managedServer = Process.Start(psi) ?? throw new InvalidOperationException("Failed to start ollama serve.");
                managedServer.OutputDataReceived += (_, _) => { };
                managedServer.ErrorDataReceived += (_, _) => { };
                managedServer.BeginOutputReadLine();
                managedServer.BeginErrorReadLine();

                var ready = false;
                for (var attempt = 0; attempt < 50; attempt++)
                {
                    await Task.Delay(200);
                    if (managedServer.HasExited)
                        throw new InvalidOperationException($"ollama serve exited early ({managedServer.ExitCode}).");
                    if (await IsServerReadyAsync(activeUrl)) { ready = true; break; }
                }
                if (!ready)
                    throw new TimeoutException($"Timed out waiting for ollama serve at {activeUrl}.");
            }

            var modelName = cfg.OllamaModel;
            if (string.IsNullOrWhiteSpace(modelName))
            {
                if (ollamaExe == null)
                    throw new InvalidOperationException("Pass --ollama-model or --ollama-exe to import a local GGUF into Ollama.");

                var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(cfg.ModelPath)))[..8].ToLowerInvariant();
                createdTempModel = $"tedd-llm-bench-{hash}";
                var scratchDir = @"D:\Workspaces\AI\tedd-llm-bench-tmp";
                Directory.CreateDirectory(scratchDir);
                tempModelfile = Path.Combine(scratchDir, $"Modelfile.{hash}");
                await File.WriteAllTextAsync(tempModelfile, $"FROM \"{cfg.ModelPath.Replace("\\", "/")}\"\n");

                RunOllamaCli(ollamaExe, activeUrl, $"create {createdTempModel} -f \"{tempModelfile}\"");
                modelName = createdTempModel;
            }

            using var http = new HttpClient { BaseAddress = new Uri(activeUrl), Timeout = TimeSpan.FromMinutes(10) };
            var client = new OllamaApiClient(http, modelName);

            var ppRates = new List<double>(cfg.Runs);
            var tgRates = new List<double>(cfg.Runs);
            int actualPromptTokens = cfg.PromptTokens;
            int actualGenTokens = cfg.GenTokens;
            double loadMs = 0;
            var generatedSb = new StringBuilder();

            var totalRuns = cfg.WarmupRuns + cfg.Runs;
            for (var r = 0; r < totalRuns; r++)
            {
                generatedSb.Clear();
                // Bust Ollama's KV prefix cache between runs so PromptEvalDuration reflects full prefill rather than cached reuse.
                var runPrompt = r == 0 ? promptText : $"[run-{r}] {promptText}";
                var req = new GenerateRequest
                {
                    Model = modelName,
                    Prompt = runPrompt,
                    Raw = true,
                    Stream = false,
                    KeepAlive = "2m",
                    Options = new RequestOptions
                    {
                        NumGpu = useGpu ? 999 : 0,
                        NumThread = cfg.Threads,
                        NumCtx = cfg.ContextSize,
                        NumPredict = cfg.GenTokens,
                        Temperature = 0f,
                        TopK = 1,
                        Seed = 42
                    }
                };

                GenerateDoneResponseStream done = null;
                await foreach (var chunk in client.GenerateAsync(req))
                {
                    if (!string.IsNullOrEmpty(chunk.Response))
                        generatedSb.Append(chunk.Response);
                    if (chunk is GenerateDoneResponseStream d)
                        done = d;
                }

                if (done == null)
                    throw new InvalidOperationException("Ollama did not return a completion metrics frame.");

                if (r == 0)
                    loadMs = done.LoadDuration / 1_000_000.0;

                if (r >= cfg.WarmupRuns)
                {
                    actualPromptTokens = done.PromptEvalCount;
                    actualGenTokens = done.EvalCount;
                    if (done.PromptEvalDuration > 0 && done.PromptEvalCount > 0)
                        ppRates.Add(done.PromptEvalCount / (done.PromptEvalDuration / 1_000_000_000.0));
                    if (done.EvalDuration > 0 && done.EvalCount > 0)
                        tgRates.Add(done.EvalCount / (done.EvalDuration / 1_000_000_000.0));
                }
            }

            var (ppMean, ppStd) = BenchmarkStats.Summarize(ppRates);
            var (tgMean, tgStd) = BenchmarkStats.Summarize(tgRates);

            return new EngineBenchmarkResult
            {
                Engine = engineName,
                Device = useGpu ? "Ollama GPU" : $"Ollama CPU ({cfg.Threads}t)",
                ModelName = modelInfo.Name,
                ModelBytes = modelInfo.Length,
                Threads = cfg.Threads,
                PromptTokens = actualPromptTokens,
                GenTokens = actualGenTokens,
                PrefillTokPerSec = ppMean,
                PrefillStdDev = ppStd,
                DecodeTokPerSec = tgMean,
                DecodeStdDev = tgStd,
                DecodeMsPerTok = tgMean > 0 ? 1000.0 / tgMean : 0,
                LoadMs = loadMs,
                GeneratedText = generatedSb.ToString(),
                Notes = $"model={modelName} via OllamaSharp"
            };
        }
        catch (Exception ex)
        {
            return new EngineBenchmarkResult
            {
                Engine = engineName,
                ModelName = modelInfo.Name,
                ModelBytes = modelInfo.Exists ? modelInfo.Length : 0,
                Threads = cfg.Threads,
                PromptTokens = cfg.PromptTokens,
                GenTokens = cfg.GenTokens,
                Error = ex.Message
            };
        }
        finally
        {
            if (createdTempModel != null && ollamaExe != null)
            {
                try { RunOllamaCli(ollamaExe, activeUrl, $"rm {createdTempModel}"); } catch { }
            }
            if (tempModelfile != null)
            {
                try { File.Delete(tempModelfile); } catch { }
            }
            if (managedServer != null)
            {
                try { if (!managedServer.HasExited) managedServer.Kill(entireProcessTree: true); } catch { }
                managedServer.Dispose();
            }
        }
    }

    private static void RunOllamaCli(string ollamaExe, string url, string arguments)
    {
        var host = url.Replace("http://", "", StringComparison.OrdinalIgnoreCase).Replace("https://", "", StringComparison.OrdinalIgnoreCase);
        var psi = new ProcessStartInfo
        {
            FileName = ollamaExe,
            Arguments = arguments,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };
        psi.Environment["OLLAMA_HOST"] = host;
        using var proc = Process.Start(psi) ?? throw new InvalidOperationException($"Failed to start ollama {arguments}");
        var stdoutTask = proc.StandardOutput.ReadToEndAsync();
        var stderrTask = proc.StandardError.ReadToEndAsync();
        proc.WaitForExit();
        var stderr = stderrTask.GetAwaiter().GetResult();
        _ = stdoutTask.GetAwaiter().GetResult();
        if (proc.ExitCode != 0)
            throw new InvalidOperationException($"ollama {arguments} failed ({proc.ExitCode}): {stderr.Trim()}");
    }

    private static async Task<bool> IsServerReadyAsync(string url)
    {
        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(2) };
            using var resp = await http.GetAsync(url.TrimEnd('/') + "/api/tags");
            return resp.IsSuccessStatusCode;
        }
        catch
        {
            return false;
        }
    }

    private static int GetFreeTcpPort()
    {
        using var listener = new TcpListener(System.Net.IPAddress.Loopback, 0);
        listener.Start();
        return ((System.Net.IPEndPoint)listener.LocalEndpoint).Port;
    }
}
