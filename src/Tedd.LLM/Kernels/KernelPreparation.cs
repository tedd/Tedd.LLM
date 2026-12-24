// Purpose: compile the methods of the first prompt on other threads, while the weights of the model are copied.
// Responsibilities: collect these methods for the formats and the architecture of a model, and compile them.
// Design intent: in a new process, the compiler needs most of the time of the first prompt pass. The lists of names are in the classes of the methods, because these are private. A method that
// no list names is compiled at its first use, so an incomplete list costs only time.
using System.Reflection;
using System.Runtime.CompilerServices;
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Kernels;

internal sealed class KernelPreparation
{
    private const int MaxThreads = 4;
    private readonly List<MethodInfo> _methods = []; // In the order of their addition, which starts with those that need the most time
    private readonly HashSet<MethodInfo> _known = [];

    /// <summary>
    /// Starts to compile the methods that a CPU engine needs for weights of these <paramref name="formats"/>, after those that <paramref name="addMethods"/> adds. Returns at once.
    /// </summary>
    public static Task Start(IEnumerable<GgmlType> formats, Action<KernelPreparation> addMethods)
    {
        if (!RuntimeFeature.IsDynamicCodeCompiled) return Task.CompletedTask;
        return Task.Run(() =>
        {
            RuntimeHelpers.RunClassConstructor(typeof(GgmlQuant).TypeHandle); // It fills a table.
            return Collect(formats, addMethods).CompileAsync(Math.Clamp(Environment.ProcessorCount / 2, 1, MaxThreads));
        });
    }

    /// <summary>The methods that <see cref="Start"/> compiles.</summary>
    internal static KernelPreparation Collect(IEnumerable<GgmlType> formats, Action<KernelPreparation> addMethods)
    {
        var list = new KernelPreparation();
        addMethods(list);
        CpuTensorOps.AddFirstMethods(list);
        CpuWorkerPool.AddFirstMethods(list);
        PrefillAttention.AddFirstMethods(list);
        foreach (var format in formats.Distinct())
        {
            GgmlQuant.AddFirstMethods(list, format);
            InterleavedMatVec.AddFirstMethods(list, format);
            PackedGemm.AddFirstMethods(list, format);
        }
        foreach (var owner in (Type[])[typeof(CpuWorkerPool), typeof(PackedGemm), typeof(PrefillAttention), typeof(InterleavedMatVec)]) list.AddSmallMethods(owner);
        return list;
    }

    internal IReadOnlyList<MethodInfo> Methods => _methods;

    private const BindingFlags All = BindingFlags.Static | BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

    // The first passes need most methods of these classes that have no kernel. Each has a short compile time, but together they are a fifth of the total.
    private void AddSmallMethods(Type owner)
    {
        foreach (var type in (Type[])[owner, .. owner.GetNestedTypes(All)])
            foreach (var method in type.GetMethods(All))
                if (!method.IsAbstract && !method.ContainsGenericParameters && (method.Attributes & MethodAttributes.PinvokeImpl) == 0
                    && (method.MethodImplementationFlags & MethodImplAttributes.AggressiveOptimization) == 0)
                    AddOnce(method);
    }

    private void AddOnce(MethodInfo method)
    {
        if (_known.Add(method)) _methods.Add(method);
    }

    /// <summary>Adds the methods of <paramref name="owner"/> with these <paramref name="names"/>, except the generic ones.</summary>
    public void Add(Type owner, params ReadOnlySpan<string> names)
    {
        foreach (var name in names) Add(owner, name, []);
    }

    /// <summary>Adds a method with its type arguments.</summary>
    public void Add(Type owner, string name, Type[] arguments)
    {
        var found = false;
        foreach (var member in owner.GetMember(name, MemberTypes.Method, All))
        {
            var method = (MethodInfo)member;
            if (method.GetGenericArguments().Length != arguments.Length) continue;
            if (arguments.Length > 0) method = method.MakeGenericMethod(arguments);
            AddOnce(method);
            found = true;
        }
        if (!found) throw new MissingMethodException(owner.Name, name);
    }

    private Task CompileAsync(int threads)
    {
        var next = -1;
        return Task.WhenAll(Enumerable.Range(0, threads).Select(_ => Task.Run(() =>
        {
            for (int i; (i = Interlocked.Increment(ref next)) < _methods.Count;) RuntimeHelpers.PrepareMethod(_methods[i].MethodHandle);
        })));
    }
}
