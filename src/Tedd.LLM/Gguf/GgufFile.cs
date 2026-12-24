// Purpose: zero-copy memory-mapped reader for GGUF v2 and v3 model files.
// Responsibilities: parse all GGUF metadata key-value entries and tensor descriptors, and expose direct raw pointers/spans into mapped tensor bytes.
// Design intent: avoids copying multi-gigabyte model weights onto the managed heap while enforcing strict bounds validation on every tensor slice.
// The strings of a vocabulary are decoded only when they are used, because programs also open files for a few values.
using System.Buffers.Binary;
using System.Collections;
using System.Globalization;
using System.IO.MemoryMappedFiles;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Unicode;
using Microsoft.Win32.SafeHandles;

namespace Tedd.LLM.Gguf;

/// <summary>GGUF metadata value type identifiers.</summary>
public enum GgufValueType : uint
{
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12,
}

/// <summary>Descriptor for a single tensor inside a <see cref="GgufFile"/>.</summary>
public sealed unsafe class GgufTensorInfo
{
    public string Name { get; }
    public long[] Dimensions { get; }
    public GgmlType Type { get; }
    public long DataOffset { get; }
    public long ByteLength { get; }
    public long RowBytes { get; }
    public long Ne0 => Dimensions.Length > 0 ? Dimensions[0] : 1;
    public long Ne1 => Dimensions.Length > 1 ? Dimensions[1] : 1;
    public long Ne2 => Dimensions.Length > 2 ? Dimensions[2] : 1;
    public long Ne3 => Dimensions.Length > 3 ? Dimensions[3] : 1;
    public long RowCount => Ne1 * Ne2 * Ne3;
    public long ElementCount => Ne0 * RowCount;
    internal byte* DataPointer { get; }

    /// <summary>A copy of the rows in the layout of the single-token decode kernels, or null. <see cref="Model.LlmWeights"/> owns the memory.</summary>
    internal byte* Interleaved { get; set; }
    internal long InterleavedRowBytes { get; set; }

    /// <summary>For the first matrix of a decode dispatch: the weights of this dispatch and of those after it, see <see cref="Kernels.WeightSequence"/>. Else null.</summary>
    internal Kernels.WeightGroup* Group { get; set; }

    internal GgufTensorInfo(string name, long[] dimensions, GgmlType type, long dataOffset, long byteLength, long rowBytes, byte* dataPointer)
    {
        Name = name;
        Dimensions = dimensions;
        Type = type;
        DataOffset = dataOffset;
        ByteLength = byteLength;
        RowBytes = rowBytes;
        DataPointer = dataPointer;
    }

    /// <summary>Return a raw pointer to row <paramref name="row"/> (0-based across ne1*ne2*ne3).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public byte* GetRowPointer(long row)
    {
        if ((ulong)row >= (ulong)RowCount) ThrowNoRow(row); // A token of a caller can be outside of the vocabulary.
        return DataPointer + row * RowBytes;
    }

    private void ThrowNoRow(long row) => throw new ArgumentOutOfRangeException(nameof(row), row, $"Tensor '{Name}' has {RowCount} rows.");

    /// <summary>A part of the rows as a matrix of its own. It uses the same memory.</summary>
    internal GgufTensorInfo Rows(long first, long count)
    {
        if (Ne2 != 1 || Ne3 != 1 || first < 0 || count <= 0 || first + count > Ne1)
            throw new InvalidDataException($"Tensor '{Name}' has {RowCount} rows, thus it does not have the rows {first} to {first + count - 1}.");
        return new GgufTensorInfo($"{Name}[{first}..{first + count}]", [Ne0, count], Type, DataOffset + first * RowBytes, count * RowBytes, RowBytes, GetRowPointer(first));
    }

    /// <summary>Return a typed span view when <see cref="ByteLength"/> fits within 2 GiB.</summary>
    public ReadOnlySpan<byte> AsByteSpan()
    {
        if (ByteLength > int.MaxValue)
            throw new InvalidOperationException($"Tensor '{Name}' ({ByteLength} bytes) exceeds 2 GiB single-span limit; access by row pointer.");
        return new ReadOnlySpan<byte>(DataPointer, (int)ByteLength);
    }

    /// <summary>Return a float32 span view for F32 tensors.</summary>
    public ReadOnlySpan<float> AsFloatSpan()
    {
        if (Type != GgmlType.F32)
            throw new InvalidOperationException($"Tensor '{Name}' has type {Type}, not F32.");
        return new ReadOnlySpan<float>(DataPointer, checked((int)ElementCount));
    }
}

/// <summary>Memory-mapped GGUF v2/v3 file with typed metadata and direct tensor access.</summary>
public sealed unsafe class GgufFile : IDisposable
{
    private const uint GgufMagic = 0x46554747u; // "GGUF" little-endian
    private readonly FileStream _stream;
    private readonly MemoryMappedFile _mmf;
    private readonly MemoryMappedViewAccessor _accessor;
    private readonly long _fileLength;
    private readonly MetadataValues _metadata;
    private byte* _basePtr;
    private bool _disposed;

    public string FilePath { get; }
    public uint Version { get; }
    public long DataOffset { get; }

    /// <summary>The metadata values. An array is a .NET array of its element type. The first use of an array of strings decodes it, thus this use must come before <see cref="Dispose"/>.</summary>
    public IReadOnlyDictionary<string, object> Metadata => _metadata;
    public IReadOnlyDictionary<string, string> StringMetadata { get; }
    public IReadOnlyDictionary<string, GgufTensorInfo> Tensors { get; }

    private GgufFile(
        string filePath,
        FileStream stream,
        MemoryMappedFile mmf,
        MemoryMappedViewAccessor accessor,
        byte* basePtr,
        long fileLength,
        uint version,
        long dataOffset,
        MetadataValues metadata,
        Dictionary<string, string> stringMetadata,
        Dictionary<string, GgufTensorInfo> tensors)
    {
        FilePath = filePath;
        _stream = stream;
        _mmf = mmf;
        _accessor = accessor;
        _basePtr = basePtr;
        _fileLength = fileLength;
        Version = version;
        DataOffset = dataOffset;
        _metadata = metadata;
        StringMetadata = stringMetadata;
        Tensors = tensors;
    }

    /// <summary>Open and memory-map a GGUF file, parsing its metadata and tensor index.</summary>
    public static GgufFile Open(string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException("GGUF model file was not found.", path);

        FileStream stream = null;
        MemoryMappedFile mmf = null;
        MemoryMappedViewAccessor accessor = null;
        byte* basePtr = null;
        try
        {
            stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            var fileLength = stream.Length;
            if (fileLength < 24)
                throw new InvalidDataException($"GGUF file '{path}' is truncated ({fileLength} bytes).");

            mmf = MemoryMappedFile.CreateFromFile(stream, null, fileLength, MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: false);
            accessor = mmf.CreateViewAccessor(0, fileLength, MemoryMappedFileAccess.Read);
            accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref basePtr);
            var viewPtr = basePtr + accessor.PointerOffset;

            var pos = 0L;
            var magic = ReadU32(viewPtr, fileLength, ref pos);
            if (magic != GgufMagic)
                throw new InvalidDataException($"File '{path}' is not a valid GGUF file (magic 0x{magic:X8}).");

            var version = ReadU32(viewPtr, fileLength, ref pos);
            if (version is < 2 or > 3)
                throw new NotSupportedException($"Unsupported GGUF version {version} in '{path}'. Expected v2 or v3.");

            var tensorCount = checked((long)ReadU64(viewPtr, fileLength, ref pos));
            var kvCount = checked((long)ReadU64(viewPtr, fileLength, ref pos));

            var metadata = new Dictionary<string, object>((int)Math.Min(kvCount, 4096), StringComparer.Ordinal);
            var stringMetadata = new Dictionary<string, string>((int)Math.Min(kvCount, 4096), StringComparer.Ordinal);

            for (var i = 0L; i < kvCount; i++)
            {
                var key = ReadString(viewPtr, fileLength, ref pos);
                var valueType = (GgufValueType)ReadU32(viewPtr, fileLength, ref pos);
                var val = ReadValue(viewPtr, fileLength, ref pos, valueType);
                metadata[key] = val;
                if (TryFormatScalarMetadata(val, out var str))
                    stringMetadata[key] = str;
            }

            var alignment = 32L;
            if (metadata.TryGetValue("general.alignment", out var alignObj))
                alignment = Convert.ToInt64(alignObj, CultureInfo.InvariantCulture);
            if (alignment <= 0 || (alignment & (alignment - 1)) != 0)
                alignment = 32;

            const int minTensorBytes = 32; // Length of the name, number of dimensions, one dimension, type and offset
            if (tensorCount > fileLength / minTensorBytes)
                throw new InvalidDataException($"GGUF file '{path}' is too short for {tensorCount} tensors.");
            var rawTensors = new (string Name, long[] Dims, GgmlType Type, long RelOffset)[tensorCount];
            for (var i = 0L; i < tensorCount; i++)
            {
                var name = ReadString(viewPtr, fileLength, ref pos);
                var ndims = checked((int)ReadU32(viewPtr, fileLength, ref pos));
                if (ndims < 1 || ndims > 4)
                    throw new InvalidDataException($"Tensor '{name}' has invalid dimension count {ndims}.");
                var dims = new long[ndims];
                for (var d = 0; d < ndims; d++)
                    dims[d] = checked((long)ReadU64(viewPtr, fileLength, ref pos));
                var type = (GgmlType)ReadU32(viewPtr, fileLength, ref pos);
                var relOffset = checked((long)ReadU64(viewPtr, fileLength, ref pos));
                rawTensors[i] = (name, dims, type, relOffset);
            }

            var dataOffset = ((pos + alignment - 1) / alignment) * alignment;
            var tensors = new Dictionary<string, GgufTensorInfo>((int)tensorCount, StringComparer.Ordinal);
            for (var i = 0L; i < tensorCount; i++)
            {
                var (name, dims, type, relOffset) = rawTensors[i];
                var ne0 = dims[0];
                var ne1 = dims.Length > 1 ? dims[1] : 1;
                var ne2 = dims.Length > 2 ? dims[2] : 1;
                var ne3 = dims.Length > 3 ? dims[3] : 1;
                long rowBytes, byteLen, absOffset;
                try
                {
                    rowBytes = GgmlTypeInfo.RowBytes(type, ne0);
                    byteLen = checked(rowBytes * ne1 * ne2 * ne3);
                    absOffset = checked(dataOffset + relOffset);
                    _ = checked(absOffset + byteLen);
                }
                catch (OverflowException e) { throw new InvalidDataException($"Tensor '{name}' has the impossible size {string.Join(" x ", dims)}.", e); }
                if (absOffset < dataOffset || absOffset + byteLen > fileLength)
                    throw new InvalidDataException($"Tensor '{name}' range [{absOffset}..{absOffset + byteLen}] exceeds GGUF file size {fileLength}.");
                tensors[name] = new GgufTensorInfo(name, dims, type, absOffset, byteLen, rowBytes, viewPtr + absOffset);
            }

            var values = new MetadataValues(metadata, accessor.SafeMemoryMappedViewHandle, accessor.PointerOffset);
            return new GgufFile(path, stream, mmf, accessor, basePtr, fileLength, version, dataOffset, values, stringMetadata, tensors);
        }
        catch
        {
            if (basePtr != null && accessor != null)
                accessor.SafeMemoryMappedViewHandle.ReleasePointer();
            accessor?.Dispose();
            mmf?.Dispose();
            stream?.Dispose();
            throw;
        }
    }

    public bool TryGetTensor(string name, out GgufTensorInfo tensor) => Tensors.TryGetValue(name, out tensor);

    public GgufTensorInfo RequireTensor(string name)
        => Tensors.TryGetValue(name, out var tensor) ? tensor : throw new InvalidDataException($"GGUF model '{FilePath}' is missing required tensor '{name}'.");

    public string GetString(string key, string fallback = null)
        => Metadata.TryGetValue(key, out var val) && val is string s ? s : fallback;

    public int GetInt(string key, int fallback = 0)
        => Metadata.TryGetValue(key, out var val) ? Convert.ToInt32(val, CultureInfo.InvariantCulture) : fallback;

    public float GetFloat(string key, float fallback = 0f)
        => Metadata.TryGetValue(key, out var val) ? Convert.ToSingle(val, CultureInfo.InvariantCulture) : fallback;

    public bool GetBool(string key, bool fallback = false)
        => Metadata.TryGetValue(key, out var val) ? Convert.ToBoolean(val, CultureInfo.InvariantCulture) : fallback;

    public int[] GetIntArray(string key)
    {
        if (!Metadata.TryGetValue(key, out var val)) return null;
        return val switch
        {
            int[] arr => arr,
            uint[] uarr => Array.ConvertAll(uarr, static x => checked((int)x)),
            long[] larr => Array.ConvertAll(larr, static x => checked((int)x)),
            ulong[] ularr => Array.ConvertAll(ularr, static x => checked((int)x)),
            short[] sarr => Array.ConvertAll(sarr, static x => (int)x),
            ushort[] usarr => Array.ConvertAll(usarr, static x => (int)x),
            byte[] barr => Array.ConvertAll(barr, static x => (int)x),
            sbyte[] sbarr => Array.ConvertAll(sbarr, static x => (int)x),
            _ => [Convert.ToInt32(val, CultureInfo.InvariantCulture)]
        };
    }

    public bool[] GetBoolArray(string key)
    {
        if (!Metadata.TryGetValue(key, out var val)) return null;
        if (val is bool[] arr) return arr;
        if (val is byte[] barr) return Array.ConvertAll(barr, static x => x != 0);
        return [Convert.ToBoolean(val, CultureInfo.InvariantCulture)];
    }

    public float[] GetFloatArray(string key)
        => Metadata.TryGetValue(key, out var val) && val is float[] arr ? arr : null;

    public string[] GetStringArray(string key)
        => Metadata.TryGetValue(key, out var val) && val is string[] arr ? arr : null;

    /// <summary>As <see cref="GetStringArray"/>, but without an object for each string.</summary>
    internal Utf8Strings GetUtf8Strings(string key) => _metadata.GetUtf8Strings(key);

    /// <summary>The number of strings that <see cref="GetUtf8Strings"/> gives, or null if there is no array of strings.</summary>
    internal int? GetStringCount(string key) => _metadata.GetStringCount(key);

    private static bool TryFormatScalarMetadata(object val, out string formatted)
    {
        switch (val)
        {
            case string s: formatted = s; return true;
            case bool b: formatted = b ? "true" : "false"; return true;
            case byte or sbyte or short or ushort or int or uint or long or ulong or float or double:
                formatted = Convert.ToString(val, CultureInfo.InvariantCulture);
                return true;
            default:
                formatted = null;
                return false;
        }
    }

    private const int MaxArrayDepth = 8; // Each level uses the stack, and a stack overflow stops the process.

    private static object ReadValue(byte* ptr, long len, ref long pos, GgufValueType type, int depth = 0) => type switch
    {
        GgufValueType.UInt8 => ReadU8(ptr, len, ref pos),
        GgufValueType.Int8 => unchecked((sbyte)ReadU8(ptr, len, ref pos)),
        GgufValueType.UInt16 => ReadU16(ptr, len, ref pos),
        GgufValueType.Int16 => unchecked((short)ReadU16(ptr, len, ref pos)),
        GgufValueType.UInt32 => ReadU32(ptr, len, ref pos),
        GgufValueType.Int32 => unchecked((int)ReadU32(ptr, len, ref pos)),
        GgufValueType.Float32 => BitConverter.Int32BitsToSingle(unchecked((int)ReadU32(ptr, len, ref pos))),
        GgufValueType.Bool => ReadU8(ptr, len, ref pos) != 0,
        GgufValueType.String => ReadString(ptr, len, ref pos),
        GgufValueType.UInt64 => ReadU64(ptr, len, ref pos),
        GgufValueType.Int64 => unchecked((long)ReadU64(ptr, len, ref pos)),
        GgufValueType.Float64 => BitConverter.Int64BitsToDouble(unchecked((long)ReadU64(ptr, len, ref pos))),
        GgufValueType.Array when depth == MaxArrayDepth => throw new InvalidDataException($"GGUF metadata has arrays in more than {MaxArrayDepth} levels."),
        GgufValueType.Array => ReadArray(ptr, len, ref pos, depth + 1),
        _ => throw new InvalidDataException($"Unknown GGUF metadata value type {(uint)type}.")
    };

    private static T[] ReadPrimitiveArray<T>(byte* ptr, long len, ref long pos, int count) where T : unmanaged
    {
        var bytes = (long)count * sizeof(T);
        Ensure(pos, bytes, len);
        if (count == 0) return [];
        var arr = GC.AllocateUninitializedArray<T>(count);
        if (BitConverter.IsLittleEndian)
        {
            fixed (T* dst = arr)
                Buffer.MemoryCopy(ptr + pos, dst, bytes, bytes);
        }
        else
        {
            var src = new ReadOnlySpan<byte>(ptr + pos, checked((int)bytes));
            var dstBytes = MemoryMarshal.AsBytes(arr.AsSpan());
            src.CopyTo(dstBytes);
            if (sizeof(T) == 2)
            {
                var s = MemoryMarshal.Cast<T, ushort>(arr.AsSpan());
                for (var i = 0; i < s.Length; i++) s[i] = BinaryPrimitives.ReverseEndianness(s[i]);
            }
            else if (sizeof(T) == 4)
            {
                var s = MemoryMarshal.Cast<T, uint>(arr.AsSpan());
                for (var i = 0; i < s.Length; i++) s[i] = BinaryPrimitives.ReverseEndianness(s[i]);
            }
            else if (sizeof(T) == 8)
            {
                var s = MemoryMarshal.Cast<T, ulong>(arr.AsSpan());
                for (var i = 0; i < s.Length; i++) s[i] = BinaryPrimitives.ReverseEndianness(s[i]);
            }
        }
        pos += bytes;
        return arr;
    }

    private static object ReadArray(byte* ptr, long len, ref long pos, int depth)
    {
        var elemType = (GgufValueType)ReadU32(ptr, len, ref pos);
        var count = checked((int)ReadU64(ptr, len, ref pos));
        switch (elemType)
        {
            case GgufValueType.UInt8:
                return ReadPrimitiveArray<byte>(ptr, len, ref pos, count);
            case GgufValueType.Int8:
                return ReadPrimitiveArray<sbyte>(ptr, len, ref pos, count);
            case GgufValueType.Bool:
            {
                Ensure(pos, count, len);
                var arr = GC.AllocateUninitializedArray<bool>(count);
                var src = ptr + pos;
                for (var i = 0; i < count; i++) arr[i] = src[i] != 0;
                pos += count;
                return arr;
            }
            case GgufValueType.UInt16:
                return ReadPrimitiveArray<ushort>(ptr, len, ref pos, count);
            case GgufValueType.Int16:
                return ReadPrimitiveArray<short>(ptr, len, ref pos, count);
            case GgufValueType.UInt32:
                return ReadPrimitiveArray<uint>(ptr, len, ref pos, count);
            case GgufValueType.Int32:
                return ReadPrimitiveArray<int>(ptr, len, ref pos, count);
            case GgufValueType.Float32:
                return ReadPrimitiveArray<float>(ptr, len, ref pos, count);
            case GgufValueType.UInt64:
                return ReadPrimitiveArray<ulong>(ptr, len, ref pos, count);
            case GgufValueType.Int64:
                return ReadPrimitiveArray<long>(ptr, len, ref pos, count);
            case GgufValueType.Float64:
                return ReadPrimitiveArray<double>(ptr, len, ref pos, count);
            case GgufValueType.String:
            {
                if (count == 0) return Array.Empty<string>();
                Ensure(pos, 8L * count, len); // The lengths of the strings
                var strings = new StringArray(ptr, len, ref pos, count);
                return depth == 1 ? strings : strings.Decode(ptr);
            }
            default:
            {
                Ensure(pos, 12L * count, len); // The element type and the length of each array
                var arr = new object[count];
                for (var i = 0; i < count; i++) arr[i] = ReadValue(ptr, len, ref pos, elemType, depth);
                return arr;
            }
        }
    }

    /// <summary>An array of strings in the mapped file. The constructor checks that all strings are inside of the file.</summary>
    private sealed class StringArray
    {
        private const int BlockSize = 4096; // Strings that one thread decodes at a time
        private readonly long[] _blocks; // The position of the first string of each block
        private readonly long _end;
        private readonly int _count;
        private readonly object _gate = new();
        private string[] _values;

        public int Count => _count;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)] // The start of a program needs its final code at once.
        public StringArray(byte* ptr, long len, ref long pos, int count)
        {
            _count = count;
            _blocks = new long[(count + BlockSize - 1) / BlockSize];
            for (var i = 0; i < count; i++)
            {
                if (i % BlockSize == 0) _blocks[i / BlockSize] = pos;
                var bytes = checked((int)ReadU64(ptr, len, ref pos));
                Ensure(pos, bytes, len);
                pos += bytes;
            }
            _end = pos;
        }

        public string[] GetValues(SafeMemoryMappedViewHandle view, long offset)
        {
            lock (_gate) return _values ??= Read(view, offset, Decode);
        }

        public Utf8Strings GetUtf8(SafeMemoryMappedViewHandle view, long offset) => Read(view, offset, Copy) ?? Utf8Strings.From(GetValues(view, offset));

        private delegate T Reader<T>(byte* ptr);

        private static T Read<T>(SafeMemoryMappedViewHandle view, long offset, Reader<T> read)
        {
            byte* start = null;
            view.AcquirePointer(ref start); // The file stays mapped until the release. This throws an exception if the file is closed.
            try { return read(start + offset); }
            finally { view.ReleasePointer(); }
        }

        public string[] Decode(byte* ptr)
        {
            var values = new string[_count];
            Parallel.For(0, _blocks.Length, block =>
            {
                var next = ptr + _blocks[block];
                foreach (ref var value in values.AsSpan(block * BlockSize, Math.Min(BlockSize, _count - block * BlockSize))) value = Encoding.UTF8.GetString(NextString(ref next));
            });
            return values;
        }

        /// <summary>Null if a string is not valid UTF-8.</summary>
        private Utf8Strings Copy(byte* ptr)
        {
            var bytes = GC.AllocateUninitializedArray<byte>(checked((int)(_end - StartOf(_blocks.Length))));
            var starts = GC.AllocateUninitializedArray<int>(_count + 1);
            starts[_count] = bytes.Length;
            var isValid = true;
            Parallel.For(0, _blocks.Length, block =>
            {
                var blockStarts = starts.AsSpan(block * BlockSize, Math.Min(BlockSize, _count - block * BlockSize));
                if (!CopyBlock(ptr + _blocks[block], blockStarts, bytes, (int)(_blocks[block] - StartOf(block)))) Volatile.Write(ref isValid, false);
            });
            return isValid ? new(bytes, starts) : null;

            long StartOf(int block) => _blocks[0] + 8L * Math.Min(_count, (long)block * BlockSize); // The bytes before a block, without its texts
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool CopyBlock(byte* next, Span<int> starts, byte[] bytes, int at)
        {
            foreach (ref var start in starts)
            {
                var text = NextString(ref next);
                if (!Utf8.IsValid(text)) return false;
                text.CopyTo(bytes.AsSpan(start = at));
                at += text.Length;
            }
            return true;
        }

        private static ReadOnlySpan<byte> NextString(ref byte* next)
        {
            var text = new ReadOnlySpan<byte>(next + 8, (int)BinaryPrimitives.ReadUInt64LittleEndian(new ReadOnlySpan<byte>(next, 8)));
            next += 8 + text.Length;
            return text;
        }
    }

    /// <summary>The metadata of an open file. It gives the strings of a <see cref="StringArray"/> instead of the object.</summary>
    private sealed class MetadataValues(Dictionary<string, object> values, SafeMemoryMappedViewHandle view, long offset) : IReadOnlyDictionary<string, object>
    {
        public int Count => values.Count;
        public IEnumerable<string> Keys => values.Keys;
        public IEnumerable<object> Values => values.Values.Select(Get);
        public object this[string key] => Get(values[key]);
        public bool ContainsKey(string key) => values.ContainsKey(key);

        public bool TryGetValue(string key, out object value)
        {
            var found = values.TryGetValue(key, out value);
            value = Get(value);
            return found;
        }

        public int? GetStringCount(string key) => values.GetValueOrDefault(key) switch
        {
            StringArray strings => strings.Count,
            string[] strings => strings.Length, // An empty array
            _ => null
        };

        public Utf8Strings GetUtf8Strings(string key) => values.GetValueOrDefault(key) switch
        {
            StringArray strings => strings.GetUtf8(view, offset),
            string[] strings => Utf8Strings.From(strings), // An empty array
            _ => null
        };

        public IEnumerator<KeyValuePair<string, object>> GetEnumerator() => values.Select(v => KeyValuePair.Create(v.Key, Get(v.Value))).GetEnumerator();
        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
        private object Get(object value) => value is StringArray strings ? strings.GetValues(view, offset) : value;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Ensure(long pos, long count, long len)
    {
        if (count < 0 || pos > len - count)
            throw new EndOfStreamException($"Unexpected end of GGUF file at offset {pos} (needed {count} bytes, file length {len}).");
    }

    private static byte ReadU8(byte* ptr, long len, ref long pos) { Ensure(pos, 1, len); return ptr[pos++]; }
    private static ushort ReadU16(byte* ptr, long len, ref long pos) { Ensure(pos, 2, len); var v = BinaryPrimitives.ReadUInt16LittleEndian(new ReadOnlySpan<byte>(ptr + pos, 2)); pos += 2; return v; }
    private static uint ReadU32(byte* ptr, long len, ref long pos) { Ensure(pos, 4, len); var v = BinaryPrimitives.ReadUInt32LittleEndian(new ReadOnlySpan<byte>(ptr + pos, 4)); pos += 4; return v; }
    private static ulong ReadU64(byte* ptr, long len, ref long pos) { Ensure(pos, 8, len); var v = BinaryPrimitives.ReadUInt64LittleEndian(new ReadOnlySpan<byte>(ptr + pos, 8)); pos += 8; return v; }

    private static string ReadString(byte* ptr, long len, ref long pos)
    {
        var byteLen = checked((int)ReadU64(ptr, len, ref pos));
        Ensure(pos, byteLen, len);
        var s = byteLen == 0 ? string.Empty : Encoding.UTF8.GetString(ptr + pos, byteLen);
        pos += byteLen;
        return s;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Kernels.CpuWorkerPool.Shared.WaitForLateWorkers(); // They can still read the mapped weights.
        if (_basePtr != null)
        {
            _accessor.SafeMemoryMappedViewHandle.ReleasePointer();
            _basePtr = null;
        }
        _accessor.Dispose();
        _mmf.Dispose();
        _stream.Dispose();
    }
}
