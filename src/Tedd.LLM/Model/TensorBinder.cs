// Purpose: find the tensors of a GGUF file with the sizes and types that the kernels need.
// Responsibilities: refuse a missing tensor, wrong sizes, unsupported types, and tensors of a block that the engine would ignore.
// Design intent: the kernels use the sizes of the metadata without checks. A tensor with other sizes would make them read or write outside of their memory.
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Model;

internal sealed class TensorBinder(GgufFile file)
{
    private readonly HashSet<string> _used = new(StringComparer.Ordinal);

    public bool Has(string name) => file.TryGetTensor(name, out _);

    /// <summary>A matrix with one row for each output value, in any type that the kernels support. Returns null if it is optional and missing.</summary>
    public GgufTensorInfo Matrix(string name, long columns, long rows, bool isOptional = false)
    {
        var tensor = Find(name, columns, rows, isOptional);
        if (tensor != null && !GgmlTypeInfo.IsWeightType(tensor.Type)) throw new NotSupportedException($"Tensor '{name}' has the type {tensor.Type}, which is not supported.");
        return tensor;
    }

    /// <summary>A list of FP32 values, which the kernels read directly.</summary>
    public GgufTensorInfo Vector(string name, long length, bool isOptional = false) => Floats(name, length, 1, isOptional);

    /// <summary>A matrix of FP32 values, which the kernels read directly.</summary>
    public GgufTensorInfo Floats(string name, long columns, long rows, bool isOptional = false)
    {
        var tensor = Find(name, columns, rows, isOptional);
        if (tensor != null && tensor.Type != GgmlType.F32) throw new NotSupportedException($"Tensor '{name}' has the type {tensor.Type}, but only F32 is supported.");
        return tensor;
    }

    /// <summary>Accept a tensor that the engine does not need.</summary>
    public void Ignore(string name) => _used.Add(name);

    /// <summary>Refuse a tensor of the first blocks that nobody asked for: without it, the model would write a wrong text.</summary>
    public void RefuseUnknown(int blocks)
    {
        foreach (var name in file.Tensors.Keys)
        {
            if (_used.Contains(name)) continue;
            var parts = name.Split('.', 3);
            if (name == "output.bias" || parts is ["blk", var index, _] && int.TryParse(index, out var block) && block < blocks)
                throw new NotSupportedException($"The model has the tensor '{name}', which is not supported for its architecture.");
        }
    }

    private GgufTensorInfo Find(string name, long columns, long rows, bool isOptional)
    {
        if (!file.TryGetTensor(name, out var tensor)) return isOptional ? null : file.RequireTensor(name);
        _used.Add(name);
        if (columns <= 0 || rows <= 0) throw new InvalidDataException($"The metadata give the impossible size {columns} x {rows} for the tensor '{name}'.");
        if (tensor.Ne0 != columns || tensor.Ne1 != rows || tensor.Ne2 != 1 || tensor.Ne3 != 1)
            throw new InvalidDataException($"Tensor '{name}' has the size {string.Join(" x ", tensor.Dimensions)}, but the metadata need {columns} x {rows}.");
        return tensor;
    }
}
