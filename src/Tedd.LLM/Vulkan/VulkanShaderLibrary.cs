// Purpose: compile GLSL 450 compute shaders to SPIR-V 1.5 with Silk.NET.Shaderc and cache Vulkan compute pipelines.
// Responsibilities: compile all quantized MatMul and transformer compute kernels in parallel on a 8 MB stack thread and share one BDA push-constant pipeline layout.
// Design intent: eliminates per-tensor descriptor sets; every compute kernel shares one 128-byte push-constant layout for single-command-buffer recording.
using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using System.Text;
using Silk.NET.Core.Loader;
using Silk.NET.Shaderc;
using Silk.NET.Vulkan;

namespace Tedd.LLM.Vulkan;

/// <summary>Compiled Vulkan compute pipelines sharing a single 128-byte push-constant layout.</summary>
public sealed unsafe class VulkanShaderLibrary : IDisposable
{
    public const uint PushConstantBytes = 128;

    private readonly VulkanContext _ctx;
    private readonly Dictionary<string, Pipeline> _pipelines = new(StringComparer.Ordinal);
    private bool _disposed;

    public PipelineLayout Layout { get; }

    private VulkanShaderLibrary(VulkanContext ctx, PipelineLayout layout, Dictionary<string, Pipeline> pipelines)
    {
        _ctx = ctx;
        Layout = layout;
        _pipelines = pipelines;
    }

    public Pipeline Get(string name) => _pipelines[name];

    private static int _portableResolverInstalled;

    /// <summary>
    /// Register a portable runtimes/{os}-{arch}/native path resolver ahead of Silk.NET's default resolvers.
    /// Silk.NET 2.x uses a hardcoded Linux distro RID table that omits newer distros (e.g. ubuntu.26.04-x64 -> linux-x64),
    /// causing libshaderc_shared.so lookup to fail even when runtimes/linux-x64/native/libshaderc_shared.so is present.
    /// </summary>
    internal static void EnsurePortableNativeResolver()
    {
        if (Interlocked.Exchange(ref _portableResolverInstalled, 1) != 0) return;
        if (PathResolver.Default is not DefaultPathResolver dpr) return;

        var arch = RuntimeInformation.ProcessArchitecture switch
        {
            Architecture.X64 => "x64",
            Architecture.Arm64 => "arm64",
            Architecture.X86 => "x86",
            Architecture.Arm => "arm",
            _ => null
        };
        var os = OperatingSystem.IsLinux() ? "linux"
               : OperatingSystem.IsMacOS() ? "osx"
               : OperatingSystem.IsWindows() ? "win"
               : null;
        if (os == null || arch == null) return;

        var rid = $"{os}-{arch}";
        dpr.Resolvers.Insert(0, name => ResolvePortableNativePaths(name, rid));
    }

    private static IEnumerable<string> ResolvePortableNativePaths(string name, string rid)
    {
        if (string.IsNullOrEmpty(name) || Path.IsPathRooted(name))
            yield break;

        var baseDir = AppContext.BaseDirectory;
        if (!string.IsNullOrEmpty(baseDir))
        {
            var ridPath = Path.Combine(baseDir, "runtimes", rid, "native", name);
            if (File.Exists(ridPath)) yield return ridPath;

            var directPath = Path.Combine(baseDir, name);
            if (File.Exists(directPath)) yield return directPath;
        }

        var asmDir = Path.GetDirectoryName(typeof(VulkanShaderLibrary).Assembly.Location);
        if (!string.IsNullOrEmpty(asmDir) && !string.Equals(asmDir, baseDir, StringComparison.Ordinal))
        {
            var asmRidPath = Path.Combine(asmDir, "runtimes", rid, "native", name);
            if (File.Exists(asmRidPath)) yield return asmRidPath;
        }
    }

    /// <summary>Compile GLSL compute shaders in parallel to SPIR-V 1.5 bytecode without requiring a Vulkan GPU.</summary>
    public static byte[][] CompileAllToSpirv(IReadOnlyList<(string Name, string GlslSource)> shaders)
    {
        EnsurePortableNativeResolver();
        var compiled = new byte[shaders.Count][];
        var errors = new ConcurrentBag<Exception>();

        // Compile SPIR-V modules in parallel using 8 MB stack threads (prevents stack overflow on large GLSL shaders).
        var workers = Math.Min(shaders.Count, Math.Clamp(Environment.ProcessorCount, 1, 8));
        var nextIdx = -1;
        var threads = new Thread[workers];
        for (var w = 0; w < workers; w++)
        {
            threads[w] = new Thread(() =>
            {
                Shaderc shaderc = null;
                Compiler* compiler = null;
                CompileOptions* options15 = null;
                CompileOptions* options16 = null;
                try
                {
                    shaderc = Shaderc.GetApi();
                    compiler = shaderc.CompilerInitialize();
                    options15 = shaderc.CompileOptionsInitialize();
                    shaderc.CompileOptionsSetTargetEnv(options15, TargetEnv.Vulkan, (uint)EnvVersion.Vulkan12);
                    shaderc.CompileOptionsSetTargetSpirv(options15, SpirvVersion.Shaderc15);
                    shaderc.CompileOptionsSetOptimizationLevel(options15, OptimizationLevel.Performance);

                    options16 = shaderc.CompileOptionsInitialize();
                    shaderc.CompileOptionsSetTargetEnv(options16, TargetEnv.Vulkan, (uint)EnvVersion.Vulkan13);
                    shaderc.CompileOptionsSetTargetSpirv(options16, SpirvVersion.Shaderc16);
                    shaderc.CompileOptionsSetOptimizationLevel(options16, OptimizationLevel.Performance);

                    while (true)
                    {
                        var idx = Interlocked.Increment(ref nextIdx);
                        if (idx >= shaders.Count) break;
                        var (name, src) = shaders[idx];
                        var opts = src.Contains("GL_KHR_cooperative_matrix", StringComparison.Ordinal) ? options16 : options15;
                        compiled[idx] = CompileOne(shaderc, compiler, opts, name, src);
                    }
                }
                catch (Exception ex)
                {
                    errors.Add(ex);
                }
                finally
                {
                    if (options16 != null) shaderc?.CompileOptionsRelease(options16);
                    if (options15 != null) shaderc?.CompileOptionsRelease(options15);
                    if (compiler != null) shaderc?.CompilerRelease(compiler);
                }
            }, maxStackSize: 8 * 1024 * 1024)
            { IsBackground = true, Name = "Tedd.LLM.Shaderc" };
            threads[w].Start();
        }
        foreach (var t in threads) t.Join();
        if (!errors.IsEmpty) throw new AggregateException("One or more Vulkan LLM compute shaders failed to compile.", errors);
        return compiled;
    }

    /// <summary>Compile all compute shaders in parallel and construct Vulkan compute pipelines.</summary>
    public static VulkanShaderLibrary Create(VulkanContext ctx, IReadOnlyList<(string Name, string GlslSource)> shaders)
    {
        var compiled = CompileAllToSpirv(shaders);

        var pcRange = new PushConstantRange
        {
            StageFlags = ShaderStageFlags.ComputeBit,
            Offset = 0,
            Size = PushConstantBytes
        };
        var layoutInfo = new PipelineLayoutCreateInfo
        {
            SType = StructureType.PipelineLayoutCreateInfo,
            SetLayoutCount = 0,
            PushConstantRangeCount = 1,
            PPushConstantRanges = &pcRange
        };
        PipelineLayout layout = default;
        VulkanContext.Check(ctx.Vk.CreatePipelineLayout(ctx.Device, &layoutInfo, null, &layout), "vkCreatePipelineLayout");

        var pipelines = new Dictionary<string, Pipeline>(shaders.Count, StringComparer.Ordinal);
        var entryBytes = Encoding.UTF8.GetBytes("main\0");
        try
        {
            fixed (byte* pEntry = entryBytes)
            {
                for (var i = 0; i < shaders.Count; i++)
                {
                    var spv = compiled[i];
                    ShaderModule mod = default;
                    fixed (byte* pSpv = spv)
                    {
                        var modInfo = new ShaderModuleCreateInfo
                        {
                            SType = StructureType.ShaderModuleCreateInfo,
                            CodeSize = (nuint)spv.Length,
                            PCode = (uint*)pSpv
                        };
                        VulkanContext.Check(ctx.Vk.CreateShaderModule(ctx.Device, &modInfo, null, &mod), "vkCreateShaderModule");
                    }
                    try
                    {
                        var stage = new PipelineShaderStageCreateInfo
                        {
                            SType = StructureType.PipelineShaderStageCreateInfo,
                            Stage = ShaderStageFlags.ComputeBit,
                            Module = mod,
                            PName = pEntry
                        };
                        var pipeInfo = new ComputePipelineCreateInfo
                        {
                            SType = StructureType.ComputePipelineCreateInfo,
                            Stage = stage,
                            Layout = layout
                        };
                        Pipeline pipe = default;
                        VulkanContext.Check(ctx.Vk.CreateComputePipelines(ctx.Device, default, 1, &pipeInfo, null, &pipe), "vkCreateComputePipelines");
                        pipelines[shaders[i].Name] = pipe;
                    }
                    finally
                    {
                        ctx.Vk.DestroyShaderModule(ctx.Device, mod, null);
                    }
                }
            }
            return new VulkanShaderLibrary(ctx, layout, pipelines);
        }
        catch
        {
            foreach (var p in pipelines.Values) ctx.Vk.DestroyPipeline(ctx.Device, p, null);
            ctx.Vk.DestroyPipelineLayout(ctx.Device, layout, null);
            throw;
        }
    }

    private static byte[] CompileOne(Shaderc shaderc, Compiler* compiler, CompileOptions* options, string name, string source)
    {
        var srcBytes = Encoding.UTF8.GetBytes(source);
        var nameBytes = Encoding.UTF8.GetBytes(name + ".comp\0");
        var entryBytes = Encoding.UTF8.GetBytes("main\0");
        fixed (byte* pSrc = srcBytes)
        fixed (byte* pName = nameBytes)
        fixed (byte* pEntry = entryBytes)
        {
            var res = shaderc.CompileIntoSpv(compiler, pSrc, (nuint)srcBytes.Length, ShaderKind.ComputeShader, pName, pEntry, options);
            if (res == null) throw new InvalidOperationException($"Shaderc returned null for '{name}'.");
            try
            {
                var status = shaderc.ResultGetCompilationStatus(res);
                if (status != CompilationStatus.Success)
                {
                    var msg = shaderc.ResultGetErrorMessageS(res) ?? "(no error message)";
                    throw new InvalidOperationException($"GLSL compile failed for '{name}' ({status}):\n{msg}");
                }
                var len = (int)shaderc.ResultGetLength(res);
                var data = shaderc.ResultGetBytes(res);
                var bytes = new byte[len];
                new ReadOnlySpan<byte>(data, len).CopyTo(bytes);
                return bytes;
            }
            finally
            {
                shaderc.ResultRelease(res);
            }
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var p in _pipelines.Values)
            if (p.Handle != 0) _ctx.Vk.DestroyPipeline(_ctx.Device, p, null);
        _pipelines.Clear();
        if (Layout.Handle != 0)
            _ctx.Vk.DestroyPipelineLayout(_ctx.Device, Layout, null);
    }
}
