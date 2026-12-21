// Purpose: benchmark runner invoking upstream native C/C++ llama.cpp llama-bench.exe directly.
using System.Diagnostics;
using System.Text.Json;

namespace Tedd.LLM.Benchmarks.Runners;

public static class LlamaBenchRunner
{
    private static readonly string[] DefaultSearchPaths =
    [
        @"D:\Workspaces\AI\creature-small-llm\tools\llama-cpp\llama-bench.exe",
        @"C:\Tools\llama.cpp\llama-bench.exe"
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
            var full = Path.Combine(dir.Trim(), OperatingSystem.IsWindows() ? "llama-bench.exe" : "llama-bench");
            if (File.Exists(full)) return full;
        }
        return null;
    }

    public static EngineBenchmarkResult Run(BenchmarkConfig cfg, bool useGpu)
    {
        var engineName = useGpu ? "llama-bench-gpu" : "llama-bench-cpu";
        var modelInfo = new FileInfo(cfg.ModelPath);
        var exe = ResolveExecutable(cfg.LlamaBenchPath);
        if (exe == null)
        {
            return new EngineBenchmarkResult
            {
                Engine = engineName,
                ModelName = modelInfo.Name,
                ModelBytes = modelInfo.Exists ? modelInfo.Length : 0,
                Threads = cfg.Threads,
                PromptTokens = cfg.PromptTokens,
                GenTokens = cfg.GenTokens,
                Error = "llama-bench executable not found. Pass --llama-bench <path>."
            };
        }

        try
        {
            var args = useGpu
                ? $"-m \"{cfg.ModelPath}\" -p {cfg.PromptTokens} -n {cfg.GenTokens} -t {cfg.Threads} -ngl 99 -r {cfg.Runs} -o json"
                : $"-m \"{cfg.ModelPath}\" -p {cfg.PromptTokens} -n {cfg.GenTokens} -t {cfg.Threads} -ngl 0 -nopo 1 --device none -r {cfg.Runs} -o json";

            var psi = new ProcessStartInfo
            {
                FileName = exe,
                Arguments = args,
                WorkingDirectory = Path.GetDirectoryName(exe) ?? Environment.CurrentDirectory,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };

            using var proc = Process.Start(psi) ?? throw new InvalidOperationException("Failed to start llama-bench.");
            var stdoutTask = proc.StandardOutput.ReadToEndAsync();
            var stderrTask = proc.StandardError.ReadToEndAsync();
            proc.WaitForExit();
            var stdout = stdoutTask.GetAwaiter().GetResult();
            var stderr = stderrTask.GetAwaiter().GetResult();

            if (proc.ExitCode != 0)
                throw new InvalidOperationException($"llama-bench exited with {proc.ExitCode}: {stderr.Trim()}");

            var jsonStart = stdout.IndexOf('[');
            if (jsonStart < 0)
                throw new InvalidDataException($"Unexpected llama-bench JSON output: {stdout}");

            using var doc = JsonDocument.Parse(stdout[jsonStart..]);
            double ppMean = 0, ppStd = 0, tgMean = 0, tgStd = 0;
            string backend = useGpu ? "GPU" : "CPU";
            string buildCommit = "";

            foreach (var item in doc.RootElement.EnumerateArray())
            {
                var nPrompt = item.GetProperty("n_prompt").GetInt32();
                var nGen = item.GetProperty("n_gen").GetInt32();
                var avgTs = item.GetProperty("avg_ts").GetDouble();
                var stdTs = item.GetProperty("stddev_ts").GetDouble();
                if (item.TryGetProperty("backends", out var bProp))
                    backend = bProp.GetString() ?? backend;
                if (item.TryGetProperty("build_commit", out var cProp))
                    buildCommit = cProp.GetString() ?? "";

                if (nPrompt > 0 && nGen == 0)
                {
                    ppMean = avgTs;
                    ppStd = stdTs;
                }
                else if (nGen > 0 && nPrompt == 0)
                {
                    tgMean = avgTs;
                    tgStd = stdTs;
                }
            }

            return new EngineBenchmarkResult
            {
                Engine = engineName,
                Device = useGpu ? $"llama.cpp CLI ({backend})" : $"llama.cpp CLI CPU ({cfg.Threads}t, pure)",
                ModelName = modelInfo.Name,
                ModelBytes = modelInfo.Length,
                Threads = cfg.Threads,
                PromptTokens = cfg.PromptTokens,
                GenTokens = cfg.GenTokens,
                PrefillTokPerSec = ppMean,
                PrefillStdDev = ppStd,
                DecodeTokPerSec = tgMean,
                DecodeStdDev = tgStd,
                DecodeMsPerTok = tgMean > 0 ? 1000.0 / tgMean : 0,
                Notes = string.IsNullOrEmpty(buildCommit) ? "raw llama-bench" : $"llama-bench commit {buildCommit}"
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
    }
}
