// Purpose: manage a headless Silk.NET.Vulkan 1.2 compute device, queue, command buffer, and Buffer Device Address memory allocator.
// Responsibilities: probe discrete Vulkan compute GPUs with BDA/int8/16-bit/subgroup support, allocate device/staging buffers, and execute single-command-buffer transfers and compute batches.
// Design intent: zero windowing or swapchain dependency; exposes 64-bit GPU virtual addresses so compute shaders bind tensors via push constants with zero descriptor-set churn.
using System.Runtime.InteropServices;
using System.Text;
using Silk.NET.Core;
using Silk.NET.Vulkan;

namespace Tedd.LLM.Vulkan;

/// <summary>GPU or host-visible Vulkan buffer with a 64-bit device address.</summary>
public sealed unsafe class VulkanBuffer : IDisposable
{
    private readonly VulkanContext _ctx;
    public Silk.NET.Vulkan.Buffer Handle { get; private set; }
    public DeviceMemory Memory { get; private set; }
    public ulong Size { get; }
    public ulong DeviceAddress { get; }
    public void* MappedPtr { get; private set; }
    private bool _disposed;

    internal VulkanBuffer(VulkanContext ctx, Silk.NET.Vulkan.Buffer handle, DeviceMemory memory, ulong size, ulong deviceAddress, void* mappedPtr)
    {
        _ctx = ctx;
        Handle = handle;
        Memory = memory;
        Size = size;
        DeviceAddress = deviceAddress;
        MappedPtr = mappedPtr;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (MappedPtr != null)
        {
            _ctx.Vk.UnmapMemory(_ctx.Device, Memory);
            MappedPtr = null;
        }
        if (Handle.Handle != 0)
        {
            _ctx.Vk.DestroyBuffer(_ctx.Device, Handle, null);
            Handle = default;
        }
        if (Memory.Handle != 0)
        {
            _ctx.Vk.FreeMemory(_ctx.Device, Memory, null);
            Memory = default;
        }
    }
}

/// <summary>Headless Vulkan 1.2 compute context owning device, compute queue, staging buffer, and reusable command buffer.</summary>
public sealed unsafe class VulkanContext : IDisposable
{
    public const ulong StagingSizeBytes = 32UL * 1024 * 1024;

    public Vk Vk { get; }
    public Instance Instance { get; }
    public PhysicalDevice PhysicalDevice { get; }
    public Device Device { get; }
    public Queue ComputeQueue { get; }
    public uint ComputeQueueFamily { get; }
    public CommandPool CommandPool { get; }
    public CommandBuffer CommandBuffer { get; }
    public CommandBuffer DecodeCommandBuffer { get; }
    public CommandBuffer PrefillCommandBuffer { get; }
    public CommandBuffer BatchCommandBuffer { get; }
    public Fence Fence { get; }
    public string DeviceName { get; }
    public ulong DeviceLocalMemoryBytes { get; }
    public uint SubgroupSize { get; }
    public bool SupportsSubgroupShuffle { get; }
    public bool SupportsCooperativeMatrix { get; }
    public VulkanBuffer Staging { get; }

    private readonly PhysicalDeviceMemoryProperties _memProps;
    private bool _disposed;

    private VulkanContext(
        Vk vk,
        Instance instance,
        PhysicalDevice physicalDevice,
        Device device,
        Queue computeQueue,
        uint computeQueueFamily,
        CommandPool commandPool,
        CommandBuffer commandBuffer,
        CommandBuffer decodeCommandBuffer,
        CommandBuffer prefillCommandBuffer,
        CommandBuffer batchCommandBuffer,
        Fence fence,
        string deviceName,
        ulong deviceLocalMemoryBytes,
        uint subgroupSize,
        bool supportsSubgroupShuffle,
        bool supportsCooperativeMatrix,
        PhysicalDeviceMemoryProperties memProps)
    {
        Vk = vk;
        Instance = instance;
        PhysicalDevice = physicalDevice;
        Device = device;
        ComputeQueue = computeQueue;
        ComputeQueueFamily = computeQueueFamily;
        CommandPool = commandPool;
        CommandBuffer = commandBuffer;
        DecodeCommandBuffer = decodeCommandBuffer;
        PrefillCommandBuffer = prefillCommandBuffer;
        BatchCommandBuffer = batchCommandBuffer;
        Fence = fence;
        DeviceName = deviceName;
        DeviceLocalMemoryBytes = deviceLocalMemoryBytes;
        SubgroupSize = subgroupSize;
        SupportsSubgroupShuffle = supportsSubgroupShuffle;
        SupportsCooperativeMatrix = supportsCooperativeMatrix;
        _memProps = memProps;
        Staging = AllocateBuffer(StagingSizeBytes, deviceLocal: false, mapHost: true);
    }

    /// <summary>Attempt to initialize a Vulkan 1.2 compute context on the best discrete/integrated GPU; returns null if unavailable.</summary>
    public static VulkanContext TryCreate(out string diagnostic)
    {
        diagnostic = null;
        Vk vk = null;
        Instance instance = default;
        Device device = default;
        CommandPool pool = default;
        Fence fence = default;
        try
        {
            vk = Vk.GetApi();
            var appName = Encoding.UTF8.GetBytes("Tedd.LLM\0");
            var engName = Encoding.UTF8.GetBytes("Tedd.LLM\0");
            uint instApiVer = Vk.Version12;
            uint loaderVer = 0;
            if (vk.EnumerateInstanceVersion(&loaderVer) == Result.Success && loaderVer >= Vk.Version13)
                instApiVer = Vk.Version13;

            fixed (byte* pApp = appName)
            fixed (byte* pEng = engName)
            {
                var appInfo = new ApplicationInfo
                {
                    SType = StructureType.ApplicationInfo,
                    PApplicationName = pApp,
                    ApplicationVersion = new Version32(1, 0, 0),
                    PEngineName = pEng,
                    EngineVersion = new Version32(1, 0, 0),
                    ApiVersion = instApiVer
                };
                var instInfo = new InstanceCreateInfo
                {
                    SType = StructureType.InstanceCreateInfo,
                    PApplicationInfo = &appInfo
                };
                var res = vk.CreateInstance(&instInfo, null, &instance);
                if (res != Result.Success) { diagnostic = $"vkCreateInstance failed: {res}"; return null; }
            }

            uint devCount = 0;
            vk.EnumeratePhysicalDevices(instance, &devCount, null);
            if (devCount == 0) { diagnostic = "No Vulkan physical devices found."; vk.DestroyInstance(instance, null); return null; }

            var devices = new PhysicalDevice[devCount];
            fixed (PhysicalDevice* pDevs = devices)
                vk.EnumeratePhysicalDevices(instance, &devCount, pDevs);

            PhysicalDevice chosen = default;
            uint chosenQueueFamily = uint.MaxValue;
            string chosenName = null;
            ulong chosenVram = 0;
            uint chosenSubgroup = 32;
            var chosenSubgroupShuffle = false;
            var chosenCoopMat = false;
            var bestScore = -1;

            foreach (var pd in devices)
            {
                var subgroupProps = new PhysicalDeviceSubgroupProperties { SType = StructureType.PhysicalDeviceSubgroupProperties };
                var props2 = new PhysicalDeviceProperties2 { SType = StructureType.PhysicalDeviceProperties2, PNext = &subgroupProps };
                vk.GetPhysicalDeviceProperties2(pd, &props2);
                if (props2.Properties.ApiVersion < Vk.Version12) continue;

                // Check whether VK_KHR_cooperative_matrix is advertised before chaining its features struct.
                var hasCoopExt = false;
                uint extCount = 0;
                if (vk.EnumerateDeviceExtensionProperties(pd, (byte*)null, &extCount, null) == Result.Success && extCount > 0)
                {
                    var exts = new ExtensionProperties[extCount];
                    fixed (ExtensionProperties* pExts = exts)
                    {
                        vk.EnumerateDeviceExtensionProperties(pd, (byte*)null, &extCount, pExts);
                        for (var ei = 0; ei < exts.Length; ei++)
                        {
                            if (string.Equals(Marshal.PtrToStringUTF8((nint)pExts[ei].ExtensionName), "VK_KHR_cooperative_matrix", StringComparison.Ordinal))
                            {
                                hasCoopExt = true;
                                break;
                            }
                        }
                    }
                }

                var coopFeat = new PhysicalDeviceCooperativeMatrixFeaturesKHR { SType = StructureType.PhysicalDeviceCooperativeMatrixFeaturesKhr };
                var feat11 = new PhysicalDeviceVulkan11Features { SType = StructureType.PhysicalDeviceVulkan11Features, PNext = hasCoopExt ? &coopFeat : null };
                var feat12 = new PhysicalDeviceVulkan12Features { SType = StructureType.PhysicalDeviceVulkan12Features, PNext = &feat11 };
                var feat2 = new PhysicalDeviceFeatures2 { SType = StructureType.PhysicalDeviceFeatures2, PNext = &feat12 };
                vk.GetPhysicalDeviceFeatures2(pd, &feat2);

                if (!feat12.BufferDeviceAddress || !feat12.ShaderInt8 || !feat12.StorageBuffer8BitAccess
                    || !feat11.StorageBuffer16BitAccess || !feat2.Features.ShaderInt64)
                    continue;

                if ((subgroupProps.SupportedOperations & SubgroupFeatureFlags.ArithmeticBit) == 0
                    || (subgroupProps.SupportedStages & ShaderStageFlags.ComputeBit) == 0)
                    continue;

                var supportsCoop16 = hasCoopExt
                    && instApiVer >= Vk.Version13
                    && props2.Properties.ApiVersion >= Vk.Version13
                    && coopFeat.CooperativeMatrix
                    && feat12.ShaderFloat16
                    && feat12.VulkanMemoryModel
                    && feat12.VulkanMemoryModelDeviceScope
                    && SupportsCoopMatrix16x16x16F16F32(vk, instance, pd);

                uint qCount = 0;
                vk.GetPhysicalDeviceQueueFamilyProperties(pd, &qCount, null);
                var qProps = new QueueFamilyProperties[qCount];
                fixed (QueueFamilyProperties* pQ = qProps)
                    vk.GetPhysicalDeviceQueueFamilyProperties(pd, &qCount, pQ);

                var qFamily = uint.MaxValue;
                for (uint qi = 0; qi < qCount; qi++)
                {
                    if ((qProps[qi].QueueFlags & QueueFlags.ComputeBit) != 0)
                    {
                        qFamily = qi;
                        // Prefer dedicated compute queue if available; otherwise first compute-capable queue.
                        if ((qProps[qi].QueueFlags & QueueFlags.GraphicsBit) == 0) break;
                    }
                }
                if (qFamily == uint.MaxValue) continue;

                vk.GetPhysicalDeviceMemoryProperties(pd, out var mp);
                ulong vram = 0;
                for (var hi = 0; hi < mp.MemoryHeapCount; hi++)
                    if ((mp.MemoryHeaps[hi].Flags & MemoryHeapFlags.DeviceLocalBit) != 0)
                        vram += mp.MemoryHeaps[hi].Size;

                var score = props2.Properties.DeviceType == PhysicalDeviceType.DiscreteGpu ? 1000 : 100;
                score += (int)Math.Min(500, vram / (1024UL * 1024 * 1024) * 10);
                if (score > bestScore)
                {
                    bestScore = score;
                    chosen = pd;
                    chosenQueueFamily = qFamily;
                    chosenName = Marshal.PtrToStringUTF8((nint)props2.Properties.DeviceName) ?? "Vulkan GPU";
                    chosenVram = vram;
                    chosenSubgroup = subgroupProps.SubgroupSize;
                    chosenSubgroupShuffle = (subgroupProps.SupportedOperations & SubgroupFeatureFlags.ShuffleBit) != 0;
                    chosenCoopMat = supportsCoop16;
                }
            }

            if (chosen.Handle == 0)
            {
                diagnostic = "No Vulkan 1.2 device supports required BDA/int8/16-bit/subgroup compute features.";
                vk.DestroyInstance(instance, null);
                return null;
            }

            var priority = 1.0f;
            var queueInfo = new DeviceQueueCreateInfo
            {
                SType = StructureType.DeviceQueueCreateInfo,
                QueueFamilyIndex = chosenQueueFamily,
                QueueCount = 1,
                PQueuePriorities = &priority
            };
            var enableCoop = new PhysicalDeviceCooperativeMatrixFeaturesKHR
            {
                SType = StructureType.PhysicalDeviceCooperativeMatrixFeaturesKhr,
                CooperativeMatrix = chosenCoopMat
            };
            var enable11 = new PhysicalDeviceVulkan11Features
            {
                SType = StructureType.PhysicalDeviceVulkan11Features,
                PNext = chosenCoopMat ? &enableCoop : null,
                StorageBuffer16BitAccess = true
            };
            var enable12 = new PhysicalDeviceVulkan12Features
            {
                SType = StructureType.PhysicalDeviceVulkan12Features,
                PNext = &enable11,
                BufferDeviceAddress = true,
                ShaderInt8 = true,
                StorageBuffer8BitAccess = true,
                ShaderFloat16 = chosenCoopMat,
                VulkanMemoryModel = chosenCoopMat,
                VulkanMemoryModelDeviceScope = chosenCoopMat
            };
            var coreFeat = new PhysicalDeviceFeatures { ShaderInt64 = true };
            var coopExtBytes = Encoding.UTF8.GetBytes("VK_KHR_cooperative_matrix\0");
            Result devRes;
            fixed (byte* pCoopExt = coopExtBytes)
            {
                byte* ppCoopExt = pCoopExt;
                var devInfo = new DeviceCreateInfo
                {
                    SType = StructureType.DeviceCreateInfo,
                    PNext = &enable12,
                    QueueCreateInfoCount = 1,
                    PQueueCreateInfos = &queueInfo,
                    EnabledExtensionCount = chosenCoopMat ? 1u : 0u,
                    PpEnabledExtensionNames = chosenCoopMat ? &ppCoopExt : null,
                    PEnabledFeatures = &coreFeat
                };
                devRes = vk.CreateDevice(chosen, &devInfo, null, &device);
            }
            if (devRes != Result.Success)
            {
                diagnostic = $"vkCreateDevice failed: {devRes}";
                vk.DestroyInstance(instance, null);
                return null;
            }

            vk.GetDeviceQueue(device, chosenQueueFamily, 0, out var queue);

            var poolInfo = new CommandPoolCreateInfo
            {
                SType = StructureType.CommandPoolCreateInfo,
                QueueFamilyIndex = chosenQueueFamily,
                Flags = CommandPoolCreateFlags.ResetCommandBufferBit
            };
            Check(vk.CreateCommandPool(device, &poolInfo, null, &pool), "vkCreateCommandPool");

            var allocInfo = new CommandBufferAllocateInfo
            {
                SType = StructureType.CommandBufferAllocateInfo,
                CommandPool = pool,
                Level = CommandBufferLevel.Primary,
                CommandBufferCount = 4
            };
            var cmds = stackalloc CommandBuffer[4];
            Check(vk.AllocateCommandBuffers(device, &allocInfo, cmds), "vkAllocateCommandBuffers");

            var fenceInfo = new FenceCreateInfo { SType = StructureType.FenceCreateInfo };
            Check(vk.CreateFence(device, &fenceInfo, null, &fence), "vkCreateFence");

            vk.GetPhysicalDeviceMemoryProperties(chosen, out var memProps);
            return new VulkanContext(vk, instance, chosen, device, queue, chosenQueueFamily, pool, cmds[0], cmds[1], cmds[2], cmds[3], fence, chosenName, chosenVram, chosenSubgroup, chosenSubgroupShuffle, chosenCoopMat, memProps);
        }
        catch (Exception ex)
        {
            diagnostic = ex.Message;
            if (fence.Handle != 0) vk?.DestroyFence(device, fence, null);
            if (pool.Handle != 0) vk?.DestroyCommandPool(device, pool, null);
            if (device.Handle != 0) vk?.DestroyDevice(device, null);
            if (instance.Handle != 0) vk?.DestroyInstance(instance, null);
            return null;
        }
    }

    /// <summary>Allocate a Vulkan storage buffer with 64-bit device address (throws <see cref="OutOfMemoryException"/> on VRAM exhaustion).</summary>
    public VulkanBuffer AllocateBuffer(ulong size, bool deviceLocal, bool mapHost = false)
    {
        // Enforce 16-byte minimum and alignment so shaders can safely read vectorized loads.
        var allocSize = Math.Max(16UL, (size + 15UL) & ~15UL);
        var bufInfo = new BufferCreateInfo
        {
            SType = StructureType.BufferCreateInfo,
            Size = allocSize,
            Usage = BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferSrcBit | BufferUsageFlags.TransferDstBit | BufferUsageFlags.ShaderDeviceAddressBit,
            SharingMode = SharingMode.Exclusive
        };
        Silk.NET.Vulkan.Buffer buf = default;
        var res = Vk.CreateBuffer(Device, &bufInfo, null, &buf);
        if (res is Result.ErrorOutOfDeviceMemory or Result.ErrorOutOfHostMemory)
            throw new OutOfMemoryException($"Vulkan buffer creation OOM ({allocSize} bytes): {res}");
        Check(res, "vkCreateBuffer");

        Vk.GetBufferMemoryRequirements(Device, buf, out var req);
        int memType;
        if (deviceLocal)
        {
            memType = FindMemoryType(req.MemoryTypeBits, MemoryPropertyFlags.DeviceLocalBit);
            if (memType < 0)
                memType = FindMemoryType(req.MemoryTypeBits, MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit);
        }
        else
        {
            // Prefer HOST_CACHED for host-visible staging/readback buffers so CPU logits copies run at full RAM speed instead of uncached WC PCIe speed!
            memType = FindMemoryType(req.MemoryTypeBits, MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit | MemoryPropertyFlags.HostCachedBit);
            if (memType < 0)
                memType = FindMemoryType(req.MemoryTypeBits, MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit);
        }
        if (memType < 0)
        {
            Vk.DestroyBuffer(Device, buf, null);
            throw new OutOfMemoryException($"No compatible Vulkan memory type for {allocSize} bytes (deviceLocal={deviceLocal}).");
        }

        var flagsInfo = new MemoryAllocateFlagsInfo
        {
            SType = StructureType.MemoryAllocateFlagsInfo,
            Flags = (MemoryAllocateFlags)0x00000002u // VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT
        };
        var memAlloc = new MemoryAllocateInfo
        {
            SType = StructureType.MemoryAllocateInfo,
            PNext = &flagsInfo,
            AllocationSize = req.Size,
            MemoryTypeIndex = (uint)memType
        };

        DeviceMemory mem = default;
        res = Vk.AllocateMemory(Device, &memAlloc, null, &mem);
        if (res is Result.ErrorOutOfDeviceMemory or Result.ErrorOutOfHostMemory)
        {
            Vk.DestroyBuffer(Device, buf, null);
            throw new OutOfMemoryException($"Vulkan VRAM allocation failed ({req.Size} bytes): {res}");
        }
        Check(res, "vkAllocateMemory");

        Check(Vk.BindBufferMemory(Device, buf, mem, 0), "vkBindBufferMemory");

        var addrInfo = new BufferDeviceAddressInfo { SType = StructureType.BufferDeviceAddressInfo, Buffer = buf };
        var addr = Vk.GetBufferDeviceAddress(Device, &addrInfo);

        void* mapped = null;
        if (mapHost)
            Check(Vk.MapMemory(Device, mem, 0, allocSize, 0, &mapped), "vkMapMemory");

        return new VulkanBuffer(this, buf, mem, allocSize, addr, mapped);
    }

    /// <summary>Upload arbitrary host bytes into a device-local buffer via the reusable staging buffer.</summary>
    public void UploadToDevice(VulkanBuffer dst, byte* src, ulong byteLength, ulong dstOffset = 0)
    {
        ulong copied = 0;
        while (copied < byteLength)
        {
            var chunk = Math.Min(StagingSizeBytes, byteLength - copied);
            System.Buffer.MemoryCopy(src + copied, Staging.MappedPtr, (long)StagingSizeBytes, (long)chunk);
            BeginCommandBuffer();
            var region = new BufferCopy { SrcOffset = 0, DstOffset = dstOffset + copied, Size = chunk };
            Vk.CmdCopyBuffer(CommandBuffer, Staging.Handle, dst.Handle, 1, &region);
            EndSubmitAndWait();
            copied += chunk;
        }
    }

    /// <summary>Download bytes from a device-local buffer into host memory via the reusable staging buffer.</summary>
    public void DownloadFromDevice(VulkanBuffer src, byte* dst, ulong byteLength, ulong srcOffset = 0)
    {
        ulong copied = 0;
        while (copied < byteLength)
        {
            var chunk = Math.Min(StagingSizeBytes, byteLength - copied);
            BeginCommandBuffer();
            var region = new BufferCopy { SrcOffset = srcOffset + copied, DstOffset = 0, Size = chunk };
            Vk.CmdCopyBuffer(CommandBuffer, src.Handle, Staging.Handle, 1, &region);
            EndSubmitAndWait();
            System.Buffer.MemoryCopy(Staging.MappedPtr, dst + copied, (long)chunk, (long)chunk);
            copied += chunk;
        }
    }

    public void BeginCommandBuffer() => BeginCommandBuffer(CommandBuffer, oneTime: true);

    public void BeginCommandBuffer(CommandBuffer cmd, bool oneTime = true)
    {
        Check(Vk.ResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
        var beginInfo = new CommandBufferBeginInfo
        {
            SType = StructureType.CommandBufferBeginInfo,
            Flags = oneTime ? CommandBufferUsageFlags.OneTimeSubmitBit : 0
        };
        Check(Vk.BeginCommandBuffer(cmd, &beginInfo), "vkBeginCommandBuffer");
    }

    public void EndCommandBuffer(CommandBuffer cmd) =>
        Check(Vk.EndCommandBuffer(cmd), "vkEndCommandBuffer");

    /// <summary>Compute-to-compute memory barrier (no TransferBit overhead between consecutive compute dispatches).</summary>
    public void ComputeBarrier() => ComputeBarrier(CommandBuffer);

    public void ComputeBarrier(CommandBuffer cmd)
    {
        var barrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.ShaderWriteBit,
            DstAccessMask = AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit
        };
        Vk.CmdPipelineBarrier(
            cmd,
            PipelineStageFlags.ComputeShaderBit,
            PipelineStageFlags.ComputeShaderBit,
            0, 1, &barrier, 0, null, 0, null);
    }

    /// <summary>Compute/Transfer memory barrier used strictly around CmdCopyBuffer upload/download operations.</summary>
    public void TransferBarrier() => TransferBarrier(CommandBuffer);

    public void TransferBarrier(CommandBuffer cmd)
    {
        var barrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.ShaderWriteBit | AccessFlags.TransferWriteBit,
            DstAccessMask = AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit | AccessFlags.TransferReadBit
        };
        Vk.CmdPipelineBarrier(
            cmd,
            PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.TransferBit,
            PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.TransferBit,
            0, 1, &barrier, 0, null, 0, null);
    }

    public void EndSubmitAndWait()
    {
        EndCommandBuffer(CommandBuffer);
        SubmitAndWait(CommandBuffer);
    }

    public void SubmitAndWait(CommandBuffer cmd)
    {
        var fence = Fence;
        Check(Vk.ResetFences(Device, 1, &fence), "vkResetFences");
        var submit = new SubmitInfo
        {
            SType = StructureType.SubmitInfo,
            CommandBufferCount = 1,
            PCommandBuffers = &cmd
        };
        Check(Vk.QueueSubmit(ComputeQueue, 1, &submit, fence), "vkQueueSubmit");
        // Why: bounded fence-status polling avoids Windows WDDM kernel-event wakeup latency (~100-200 us) on sub-2 ms decode tokens
        // while still yielding cleanly to blocking vkWaitForFences on longer prefill submissions.
        for (var spin = 0; spin < 2000; spin++)
        {
            var st = Vk.GetFenceStatus(Device, fence);
            if (st == Result.Success) return;
            if (st != Result.NotReady) Check(st, "vkGetFenceStatus");
            Thread.SpinWait(16);
        }
        Check(Vk.WaitForFences(Device, 1, &fence, true, ulong.MaxValue), "vkWaitForFences");
    }

    private static bool SupportsCoopMatrix16x16x16F16F32(Vk vk, Instance instance, PhysicalDevice pd)
    {
        var fnBytes = Encoding.UTF8.GetBytes("vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR\0");
        fixed (byte* pFn = fnBytes)
        {
            var proc = vk.GetInstanceProcAddr(instance, pFn);
            var procPtr = *(void**)&proc;
            if (procPtr == null) return false;
            var getProps = (delegate* unmanaged[Stdcall]<PhysicalDevice, uint*, CooperativeMatrixPropertiesKHR*, Result>)procPtr;
            uint count = 0;
            if (getProps(pd, &count, null) != Result.Success || count == 0) return false;
            var list = new CooperativeMatrixPropertiesKHR[count];
            for (var i = 0; i < list.Length; i++)
                list[i].SType = StructureType.CooperativeMatrixPropertiesKhr;
            fixed (CooperativeMatrixPropertiesKHR* pList = list)
            {
                if (getProps(pd, &count, pList) != Result.Success) return false;
            }
            for (var i = 0; i < list.Length; i++)
            {
                var p = list[i];
                if (p.MSize == 16u && p.NSize == 16u && p.KSize == 16u
                    && p.AType == ComponentTypeKHR.Float16Khr
                    && p.BType == ComponentTypeKHR.Float16Khr
                    && p.CType == ComponentTypeKHR.Float32Khr
                    && p.ResultType == ComponentTypeKHR.Float32Khr
                    && p.Scope == ScopeKHR.SubgroupKhr)
                    return true;
            }
            return false;
        }
    }

    private int FindMemoryType(uint typeBits, MemoryPropertyFlags required)
    {
        for (var i = 0; i < _memProps.MemoryTypeCount; i++)
        {
            if ((typeBits & (1u << i)) != 0 && (_memProps.MemoryTypes[i].PropertyFlags & required) == required)
                return i;
        }
        return -1;
    }

    internal static void Check(Result result, string op)
    {
        if (result != Result.Success)
            throw new InvalidOperationException($"Vulkan {op} failed: {result}");
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Vk.DeviceWaitIdle(Device);
        Staging.Dispose();
        if (Fence.Handle != 0) Vk.DestroyFence(Device, Fence, null);
        if (CommandPool.Handle != 0) Vk.DestroyCommandPool(Device, CommandPool, null);
        if (Device.Handle != 0) Vk.DestroyDevice(Device, null);
        if (Instance.Handle != 0) Vk.DestroyInstance(Instance, null);
    }
}
