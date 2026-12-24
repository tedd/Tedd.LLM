// Purpose: find the best tokens for a hidden state with about a third of the memory traffic of the output matrix.
// Responsibilities: make a 2-bit copy ("sketch") of the output matrix, estimate the logits of all tokens from it, and compute the exact logit of each token that can
// be one of the best tokens. An estimate never leaves this class.
// Design intent: decode is limited by the memory bandwidth, the output matrix has 19 to 42 % of the weight bytes of a small model, and a sampler reads only the best
// tokens. A random rotation gives the errors of the estimates a normal distribution for each text, thus a margin has a known probability. Only rows with nearly all
// their energy in one column can have a different distribution. The error is also measured for each hidden state, on rows whose exact logits are computed for this
// purpose only.
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.LLM.Gguf;
using Tedd.LLM.Grammar;
using Tedd.LLM.Model;

namespace Tedd.LLM.Kernels;

/// <summary>
/// A 2-bit copy of an output matrix W. With the mean m of the hidden states, the logit of row r for the state x is W[r] * m + W[r] * (x - m). The first term is one
/// number for each row. In the second term, the 32 columns with the largest share have 8 bits. The other columns are scaled, rotated in the same way in W and in the
/// state, which does not change the product, and have 2 bits relative to the RMS of the row.
/// <para>
/// The rotation is random but fixed. Without it, the errors of the best tokens are not random: these rows have large weights in the columns where the state has large
/// values, 2 bits cut such weights, and all these errors have the same sign. After the rotation, each column is a mix of all columns.
/// </para>
/// <para>
/// The scale of a row makes its estimate exact for a state that is parallel to the row. Without it, the estimates of the best tokens are also too low. With it, only
/// the part of the state that is perpendicular to the row gives an error.
/// </para>
/// </summary>
internal sealed unsafe partial class OutputSketch : IDisposable
{
    /// <summary>
    /// Hidden states that <see cref="TryBuild"/> needs. More states come later, and give only slightly better estimates: with 64 states, 5 % less rows need exact logits.
    /// </summary>
    public const int StateCount = 32;

    /// <summary>Limits of <see cref="Run"/>: best tokens, tokens that are always necessary, and hidden states.</summary>
    public const int MaxTop = 128, MaxAlways = 512, MaxPositions = PackedGemm.MinTokens - 1;

    /// <summary>Smallest number of rows: each of the best tokens can then come from a different block.</summary>
    public const int MinRows = MaxTop * BlockRows;

    private const int Rows = InterleavedMatVec.Rows;
    private const int WideColumns = 32;    // Columns with 8 bits
    private const int VectorColumns = 16;  // Columns with 2 bits in one vector, which has 8 rows
    private const int HeaderBytes = 64;    // For 8 rows: the product with the mean state (float), the scale (half), the standard deviation of the error (half)
    private const int WideBytes = WideColumns * Rows;
    private const int SumVectors = 10;     // 10 vectors with 4 products of 2 * 3 * 127 fit in int16.

    private const int BlockRows = 64;      // Rows with a common maximum
    private const int ScanRows = 1024;     // Rows in a unit of the last step
    private const int ProbeRows = 64;      // Rows that measure the error of the estimates
    private const int MaxFirstRows = ProbeRows + MaxAlways + 512;
    private const int FirstUnitGroups = 2; // Groups of 8 rows in a unit of the second step
    private const int BuildRows = 1024;    // Rows in a part of the construction

    // A row is a candidate if its estimate plus 6 standard deviations is at least the exact logit of the last of the best tokens. With normal errors, this leaves one
    // in 10^9 of the best tokens out. If the measured error is more than twice the prediction, a value is outside of its number range, and the caller must read the
    // complete matrix.
    private const float Margin = 6f;
    private const float DefaultMaxSpread = 2f;

    // Smallest energy that a column of the hidden states gets, relative to the average column. The number of candidates changes little between 0.05 and 4.
    private const double MinEnergyShare = 0.25;

    // An exact logit from a copied row needs up to 2 times the time of a logit in a pass over the complete matrix, and the estimates need about a third of this pass.
    private const float DefaultMaxShare = 0.25f;

    private readonly GgufTensorInfo _weight;
    private readonly int _columns, _rows, _vectors;
    private readonly long _panelBytes;
    private readonly int[] _order;   // The columns with 8 bits, then the other columns
    private readonly float[] _mean;  // In the sequence of _order
    private readonly float[] _scale; // In the sequence of _order. The kernel multiplies integers of the weights by scaled values of the state.
    private readonly float[] _signs; // Of the rotation: plus or minus the square root of 1/2
    private readonly int _passes;
    private byte* _panels;
    private float _rowScale, _errorScale;
    private float _share; // Moving average over 64 states: the part of the rows that needed exact logits

    private OutputSketch(GgufTensorInfo weight)
    {
        _weight = weight;
        _columns = checked((int)weight.Ne0);
        _rows = checked((int)weight.Ne1);
        _vectors = (_columns - WideColumns) / VectorColumns;
        _panelBytes = (HeaderBytes + WideBytes + _vectors * 32 + 63) & ~63;
        _order = new int[_columns];
        _mean = new float[_columns];
        _scale = new float[_columns];
        // A pass doubles the number of paths of a value. With 512 or more paths from each column to each other column, also a row with one large weight gets values
        // that are nearly continuous. With few paths they have large steps, and the 2-bit quantizer then changes the parts of the row that are smaller than a step.
        _passes = (BitOperations.Log2((uint)_columns) + 11) & ~1;
        _signs = new float[_columns - WideColumns + 8 * _passes];
        var random = new Random(1);
        for (var i = 0; i < _signs.Length; i++) _signs[i] = random.Next(2) == 0 ? MathF.Sqrt(0.5f) : -MathF.Sqrt(0.5f);
    }

    /// <summary>Bytes of private memory.</summary>
    public long Bytes => _rows / Rows * _panelBytes;

    /// <summary>Exact logits that all <see cref="Run"/> calls have computed, number of hidden states, and states that needed all logits. For tests and measurements.</summary>
    internal long ExactRows, StatesRun, StatesOpen;

    /// <summary>True for a matrix with an interleaved copy and with sufficient columns and rows.</summary>
    public static bool Supports(GgufTensorInfo weight) =>
        Avx2.IsSupported && Fma.IsSupported && weight.Interleaved != null && weight.Ne0 is >= 128 and <= 8192 && weight.Ne0 % 32 == 0 && weight.Ne1 >= MinRows && weight.Ne1 % Rows == 0;

    /// <summary>
    /// Threads of a construction. It runs beside the decode of the first texts, which waits for the memory most of the time. The construction calculates more than it reads.
    /// </summary>
    internal static int BuildThreads { get; set; } = Math.Clamp(Environment.ProcessorCount / 4, 1, 8);

    /// <summary>Limits of the measured error and of the average part of the rows with exact logits. Tests change them.</summary>
    internal float MaxSpread { get; set; } = DefaultMaxSpread;

    internal float MaxShare { get; set; } = DefaultMaxShare;

    /// <summary>
    /// Call it before each <see cref="Run"/>. False if the last states needed so many exact logits that a pass over the complete matrix is faster: the text or the
    /// sampler has a very flat distribution. From time to time the result is true, thus the sketch comes back when the text changes.
    /// </summary>
    public bool IsUseful()
    {
        if (_share <= MaxShare) return true;
        _share *= 0.999f;
        return false;
    }

    /// <summary>True if <see cref="Run"/> can compute all <paramref name="selections"/>.</summary>
    public static bool Accepts(ReadOnlySpan<LogitSelection> selections, int positions)
    {
        if (selections.IsEmpty || positions > MaxPositions) return false;
        foreach (ref readonly var selection in selections)
            if (selection.IsAll || selection.TopCount > MaxTop || selection.Tokens.Length > MaxAlways) return false;
        return true;
    }

    public void Dispose()
    {
        if (_panels == null) return;
        CpuWorkerPool.Shared.WaitForLateWorkers();
        NativeMemory.AlignedFree(_panels);
        _panels = null;
    }

    // =========================================================================
    // Construction
    // =========================================================================

    /// <summary>
    /// Make the sketch of <paramref name="weight"/> on the calling thread and on threads of the thread pool. <paramref name="states"/>: hidden states after the final norm,
    /// [state, column]. Returns null after a cancellation, without sufficient memory, or if the values are not useful.
    /// </summary>
    public static OutputSketch TryBuild(GgufTensorInfo weight, ReadOnlySpan<float> states, CancellationToken cancel = default)
    {
        var sketch = new OutputSketch(weight);
        try
        {
            if (sketch.Build(states, cancel)) return sketch;
        }
        catch (Exception e) when (e is OutOfMemoryException or AggregateException { InnerException: OutOfMemoryException }) { }
        sketch.Dispose();
        return null;
    }

    /// <summary>Call <paramref name="action"/>(first row, number of rows) for all parts of the matrix. Returns false after a cancellation.</summary>
    private bool ForEachPart(Action<int, int> action, CancellationToken cancel)
    {
        Parallel.For(0, (_rows + BuildRows - 1) / BuildRows, new ParallelOptions { MaxDegreeOfParallelism = BuildThreads }, (part, loop) =>
        {
            if (cancel.IsCancellationRequested) loop.Stop();
            else action(part * BuildRows, Math.Min(BuildRows, _rows - part * BuildRows));
        });
        return !cancel.IsCancellationRequested;
    }

    private bool Build(ReadOnlySpan<float> states, CancellationToken cancel)
    {
        var k = _columns;
        var count = states.Length / k;
        var mean = new float[k];
        var energy = new double[k]; // Of the states without their mean
        for (var s = 0; s < count; s++)
            for (var j = 0; j < k; j++) mean[j] += states[s * k + j] / count;
        for (var s = 0; s < count; s++)
            for (var j = 0; j < k; j++) energy[j] += (double)(states[s * k + j] - mean[j]) * (states[s * k + j] - mean[j]) / count;
        if (!double.IsFinite(energy.Sum())) return false;

        var squares = new double[k];
        var largest = new float[k];
        if (!SumColumns(squares, largest, cancel)) return false;

        // The share of a column in the logits. The 8 bits of a column are relative to its largest weight. If this is far above the usual weights, their rounding errors are
        // not random, thus such a column gets 2 bits after the rotation.
        double Share(int j) => largest[j] / 127 > 0.5 * Math.Sqrt(squares[j] / _rows) ? -1 : energy[j] * squares[j];

        for (var j = 0; j < k; j++) _order[j] = j;
        Array.Sort(Array.ConvertAll(_order, j => -Share(j)), _order);
        if (Share(_order[WideColumns - 1]) < 0) return false;
        Array.Sort(_order, 0, WideColumns);
        Array.Sort(_order, WideColumns, k - WideColumns);
        var minEnergy = _order[WideColumns..].Average(j => energy[j]) * MinEnergyShare;
        if (!(minEnergy > 0)) return false;
        for (var n = 0; n < k; n++)
        {
            // The error grows with the norms of the state and of the row. These scales make the product of both norms small for states as in the statistics. The
            // minimum of the energy keeps it small for other texts, in which other columns have large values.
            var j = _order[n];
            _mean[n] = mean[j];
            _scale[n] = n < WideColumns ? largest[j] / 127f : (float)Math.Pow(squares[j] / _rows / (energy[j] + minEnergy), 0.25);
        }

        _panels = (byte*)NativeMemory.AlignedAlloc((nuint)Bytes, 4096);
        var scales = new float[_rows];
        var errors = new float[_rows];
        if (!EncodeRows(scales, errors, cancel)) return false;

        // Half precision is sufficient for values between 0 and 1.
        _rowScale = scales.Max();
        _errorScale = errors.Max();
        if (!float.IsFinite(_rowScale) || !float.IsFinite(_errorScale) || _rowScale <= 0 || _errorScale <= 0) return false;
        for (var r = 0; r < _rows; r++)
        {
            var header = (Half*)(_panels + r / Rows * _panelBytes) + 16;
            header[r % Rows] = (Half)(scales[r] / _rowScale);
            header[r % Rows + Rows] = (Half)(errors[r] / _errorScale);
        }
        return true;
    }

    /// <summary>
    /// Multiply the columns with 2 bits by a fixed orthogonal matrix that looks random. Each pass replaces the values i and i + n/2 by their sum and their difference,
    /// with random signs, and brings the two results together. The other buffer has the same size.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Rotate(float* values, float* other)
    {
        var half = (_columns - WideColumns) / 2;
        fixed (float* pSigns = _signs)
        {
            for (var pass = 0; pass < _passes; pass++) // An even number, thus the result is in the first buffer.
            {
                var signs = pSigns + 8 * pass;
                for (var i = 0; i < half; i += 8)
                {
                    var a = Avx.Multiply(Avx.LoadVector256(values + i), Avx.LoadVector256(signs + i));
                    var b = Avx.Multiply(Avx.LoadVector256(values + half + i), Avx.LoadVector256(signs + half + i));
                    var sum = Avx.Add(a, b);
                    var difference = Avx.Subtract(a, b);
                    var low = Avx.UnpackLow(sum, difference);
                    var high = Avx.UnpackHigh(sum, difference);
                    Avx.Store(other + 2 * i, Avx.Permute2x128(low, high, 0x20));
                    Avx.Store(other + 2 * i + 8, Avx.Permute2x128(low, high, 0x31));
                }
                var swap = values;
                values = other;
                other = swap;
            }
        }
    }

    /// <summary>The sum of squares and the largest absolute value of each column of the matrix.</summary>
    private bool SumColumns(double[] squares, float[] largest, CancellationToken cancel)
    {
        var parts = new float[(_rows + BuildRows - 1) / BuildRows][];
        if (!ForEachPart((first, count) => parts[first / BuildRows] = SumColumns(first, count), cancel)) return false;
        foreach (var part in parts) // In this order, thus the result does not depend on the threads.
            for (var j = 0; j < _columns; j++)
            {
                squares[j] += part[j];
                largest[j] = MathF.Max(largest[j], part[_columns + j]);
            }
        return true;
    }

    /// <summary>The sums and the largest values for some of the rows, followed by memory without meaning.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private float[] SumColumns(int first, int count)
    {
        var k = _columns;
        var result = new float[3 * k];
        fixed (float* pSums = result)
        {
            var pLargest = pSums + k;
            var pRow = pSums + 2 * k;
            for (var r = first; r < first + count; r++)
            {
                GgmlQuant.DequantizeRow(_weight.Type, _weight.GetRowPointer(r), pRow, k);
                for (var j = 0; j < k; j += 8)
                {
                    var w = Avx.LoadVector256(pRow + j);
                    Avx.Store(pSums + j, Fma.MultiplyAdd(w, w, Avx.LoadVector256(pSums + j)));
                    Avx.Store(pLargest + j, Avx.Max(Avx.LoadVector256(pLargest + j), Vector256.Abs(w)));
                }
            }
        }
        return result;
    }

    /// <summary>Write the panels without the scales, and return the scale of each row and its error for a state with the norm 1.</summary>
    private bool EncodeRows(float[] scales, float[] errors, CancellationToken cancel)
    {
        var inverse = Array.ConvertAll(_scale, s => s > 0 ? 1f / s : 0f);
        return ForEachPart((first, count) => EncodeRows(first, count, inverse, scales, errors), cancel);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void EncodeRows(int first, int count, float[] inverse, float[] scales, float[] errors)
    {
        var k = _columns;
        var narrow = k - WideColumns;
        var row = new float[k];
        var sorted = new float[k];
        var shift0 = Vector256.Create(0u, 8, 16, 24, 2, 10, 18, 26);
        var shift1 = Vector256.Create(4u, 12, 20, 28, 6, 14, 22, 30);
        fixed (float* pRow = row, pW = sorted, pInverse = inverse, pMean = _mean)
        {
            for (var r = first; r < first + count; r++)
            {
                GgmlQuant.DequantizeRow(_weight.Type, _weight.GetRowPointer(r), pRow, k);
                for (var n = 0; n < k; n++) pW[n] = pRow[_order[n]];

                var panel = _panels + r / Rows * _panelBytes;
                var lane = r % Rows;
                ((float*)panel)[lane] = Dot(pW, pMean, k);
                var wide = (sbyte*)panel + HeaderBytes;
                for (var n = 0; n < WideColumns; n++)
                    wide[n / 2 * (2 * Rows) + 2 * lane + n % 2] = (sbyte)Math.Clamp(MathF.Round(pW[n] * pInverse[n]), -127, 127);

                var w = pW + WideColumns;
                var inv = pInverse + WideColumns;
                for (var n = 0; n < narrow; n += 8) Avx.Store(w + n, Avx.Multiply(Avx.LoadVector256(w + n), Avx.LoadVector256(inv + n)));
                Rotate(w, pRow);
                var squares = Dot(w, w, narrow);
                var rms = MathF.Sqrt(squares / narrow);
                var codes = (uint*)(panel + HeaderBytes + WideBytes) + lane;
                if (!(rms > 0))
                {
                    for (var v = 0; v < _vectors; v++) codes[v * Rows] = 0;
                    continue; // The scale and the error are 0.
                }

                // The best uniform 2-bit quantizer of a normal distribution has the values -1.5, -0.5, 0.5 and 1.5, times 0.9957 of the RMS.
                var toSteps = Vector256.Create(1f / (0.9957f * rms));
                Vector256<float> wq = default, qq = default;
                var bits = Vector256<uint>.Zero;
                for (var n = 0; n < narrow; n += 8)
                {
                    var value = Avx.LoadVector256(w + n);
                    var step = Avx.Floor(Avx.Multiply(value, toSteps));
                    step = Avx.Min(Avx.Max(step, Vector256.Create(-2f)), Vector256.Create(1f));
                    var q = Avx.Add(step, Vector256.Create(0.5f));
                    wq = Fma.MultiplyAdd(value, q, wq);
                    qq = Fma.MultiplyAdd(q, q, qq);

                    // 16 columns are in 32 bits of the row. The values have no common bits, thus the sum joins them.
                    var code = Avx2.Add(Avx.ConvertToVector256Int32(step), Vector256.Create(2)).AsUInt32();
                    if (n % VectorColumns == 0) bits = Avx2.ShiftLeftLogicalVariable(code, shift0);
                    else codes[n / VectorColumns * Rows] = Vector256.Sum(Avx2.Or(bits, Avx2.ShiftLeftLogicalVariable(code, shift1)));
                }
                // The error is perpendicular to the row: its square is the difference of the squares.
                scales[r] = squares / Vector256.Sum(wq);
                errors[r] = MathF.Sqrt(MathF.Max(0f, scales[r] * scales[r] * Vector256.Sum(qq) - squares) / narrow);
            }
        }
    }

    private static float Dot(float* a, float* b, int n)
    {
        var sum = Vector256<float>.Zero;
        for (var i = 0; i < n; i += 8) sum = Fma.MultiplyAdd(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), sum);
        return Vector256.Sum(sum);
    }

    // =========================================================================
    // Estimates
    // =========================================================================

    // Input of the kernel for one state: this header in 64 bytes, the columns with 8 bits as int16, and the other columns as int8.
    private struct StateHeader
    {
        public float WideScale, NarrowScale, ErrorScale;
        public float WideError; // Variance that the columns with 8 bits add to the error of each row
        public int Offset;      // The codes 0 to 3 mean -1.5 to 1.5.
    }

    private const int WideOffset = 64, NarrowOffset = WideOffset + WideColumns * sizeof(short);

    /// <summary>Center, scale, rotate and quantize the state. <paramref name="work"/> has the memory for the columns and for the rotation: 2 * _columns values.</summary>
    private void PrepareState(float* x, byte* input, Span<float> work)
    {
        fixed (float* scaled = work[..(2 * _columns)]) PrepareState(x, input, scaled);
    }

    private void PrepareState(float* x, byte* input, float* scaled)
    {
        for (var n = 0; n < _columns; n++) scaled[n] = (x[_order[n]] - _mean[n]) * _scale[n];
        Rotate(scaled + WideColumns, scaled + _columns);
        float wideMax = 0, wideSquares = 0, narrowMax = 0, squares = 0;
        // The exact kernel rounds the state to 8 bits relative to the largest value of a block. For a row with one large weight, this can be the largest error. A weight
        // has at most 127 steps of its column, thus one step of the state in this kernel is at most peak * _scale.
        var blockColumns = CpuTensorOps.NeedsQ8K(_weight.Type, _columns) ? 256 : 32;
        var block = -1;
        var peak = 0f;
        for (var n = 0; n < WideColumns; n++)
        {
            if (_order[n] / blockColumns != block) // These columns are in ascending order.
            {
                block = _order[n] / blockColumns;
                peak = LargestAbsolute(x + block * blockColumns, blockColumns);
            }
            wideMax = MathF.Max(wideMax, MathF.Abs(scaled[n]));
            wideSquares += scaled[n] * scaled[n] + peak * _scale[n] * (peak * _scale[n]);
        }
        for (var n = WideColumns; n < _columns; n++)
        {
            narrowMax = MathF.Max(narrowMax, MathF.Abs(scaled[n]));
            squares += scaled[n] * scaled[n];
        }
        var wide = (short*)(input + WideOffset);
        var toWide = wideMax > 0 ? 32767f / wideMax : 0f;
        for (var n = 0; n < WideColumns; n++) wide[n] = (short)MathF.Round(scaled[n] * toWide);
        var narrow = (sbyte*)(input + NarrowOffset);
        var toNarrow = narrowMax > 0 ? 127f / narrowMax : 0f;
        var sum = 0;
        for (var n = WideColumns; n < _columns; n++)
        {
            var q = (int)MathF.Round(scaled[n] * toNarrow);
            narrow[n - WideColumns] = (sbyte)q;
            sum += q;
        }
        *(StateHeader*)input = new StateHeader
        {
            WideScale = wideMax / 32767f, NarrowScale = narrowMax / 127f * 0.5f * _rowScale, ErrorScale = MathF.Sqrt(squares) * _errorScale,
            WideError = wideSquares / 12f, // A rounded number has an error between -0.5 and 0.5, thus the variance is 1/12.
            Offset = 3 * sum
        };
    }

    private static float LargestAbsolute(float* values, int count)
    {
        var max = Vector256<float>.Zero;
        for (var i = 0; i < count; i += 8) max = Avx.Max(max, Vector256.Abs(Avx.LoadVector256(values + i)));
        return Largest((float*)&max, 8);
    }

    private struct EstimateTask
    {
        public byte* Panels;
        public byte* Inputs;
        public float* Estimates; // [position, row]
        public float* Errors;    // [position, row]
        public float* Maxima;    // [position, block]
        public long PanelBytes;
        public int InputBytes;
        public int RowCount;
        public int UnitRows;
        public int Positions;
        public int Vectors;
    }

    // The result of a unit has for each position the estimates, the errors, and the largest estimate of each block.
    private static void EstimateUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(EstimateTask*)task;
        var r0 = unit * s.UnitRows;
        var rows = Math.Min(s.RowCount - r0, s.UnitRows);
        var panels = s.Panels + r0 / Rows * s.PanelBytes;
        var last = panels + rows / Rows * s.PanelBytes - 64;
        var stride = UnitStride(s.UnitRows);
        var group = s.Positions == 1 ? rows : 4 * Rows; // More states: read these rows from the L1 cache again.
        for (var r = 0; r < rows; r += group)
            for (var p = 0; p < s.Positions; p++)
                EstimatePanels(panels + r / Rows * s.PanelBytes, s.PanelBytes, Math.Min(rows - r, group) / Rows, s.Inputs + p * s.InputBytes, s.Vectors,
                    (float*)result + p * stride + r, (float*)result + p * stride + s.UnitRows + r, last);
        for (var p = 0; p < s.Positions; p++)
            for (var r = 0; r < rows; r += BlockRows)
                ((float*)result)[p * stride + 2 * s.UnitRows + r / BlockRows] = Largest((float*)result + p * stride + r, Math.Min(rows - r, BlockRows));
    }

    private static int UnitStride(int unitRows) => 2 * unitRows + unitRows / BlockRows;

    private static void CommitEstimateUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(EstimateTask*)task;
        var r0 = unit * s.UnitRows;
        var rows = Math.Min(s.RowCount - r0, s.UnitRows);
        var blocks = (s.RowCount + BlockRows - 1) / BlockRows;
        for (var p = 0; p < s.Positions; p++)
        {
            var source = (float*)result + p * UnitStride(s.UnitRows);
            new ReadOnlySpan<float>(source, rows).CopyTo(new Span<float>(s.Estimates + (long)p * s.RowCount + r0, rows));
            new ReadOnlySpan<float>(source + s.UnitRows, rows).CopyTo(new Span<float>(s.Errors + (long)p * s.RowCount + r0, rows));
            new ReadOnlySpan<float>(source + 2 * s.UnitRows, (rows + BlockRows - 1) / BlockRows).CopyTo(new Span<float>(s.Maxima + (long)p * blocks + r0 / BlockRows, blocks - r0 / BlockRows));
        }
    }

    private static float Largest(float* values, int count)
    {
        var max = Avx.LoadVector256(values);
        for (var i = 8; i < count; i += 8) max = Avx.Max(max, Avx.LoadVector256(values + i));
        var half = Sse.Max(max.GetLower(), max.GetUpper());
        half = Sse.Max(half, Sse.MoveHighToLow(half, half));
        return Sse.MaxScalar(half, Sse.Shuffle(half, half, 1)).ToScalar();
    }

    /// <summary>The estimates of 8 rows for each panel, and the standard deviations of their errors. Prefetches stop at <paramref name="last"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EstimatePanels(byte* panel, long panelBytes, int panels, byte* input, int vectors, float* estimates, float* errors, byte* last)
    {
        ref var state = ref *(StateHeader*)input;
        var wideScale = Vector256.Create(state.WideScale);
        var narrowScale = Vector256.Create(state.NarrowScale);
        var errorScale = Vector256.Create(state.ErrorScale);
        var wideError = Vector256.Create(state.WideError);
        var offset = Vector256.Create(state.Offset);
        for (; panels > 0; panels--, panel += panelBytes, estimates += Rows, errors += Rows)
        {
            for (var o = 0; o < HeaderBytes + WideBytes; o += 64) Prefetch(panel + o, last);
            var w = panel + HeaderBytes;
            var wideSum = Vector256<int>.Zero;
            var pair = (int*)(input + WideOffset);
            for (var n = 0; n < WideColumns; n += 2, w += 16, pair++)
                wideSum = Avx2.Add(wideSum, Avx2.MultiplyAddAdjacent(Avx2.ConvertToVector256Int16((sbyte*)w), Avx2.BroadcastScalarToVector256(pair).AsInt16()));

            var narrowSum = Vector256<int>.Zero;
            var q = (int*)(input + NarrowOffset);
            for (var left = vectors; left > 0; left -= SumVectors)
            {
                var a = Vector256<short>.Zero;
                var b = Vector256<short>.Zero;
                for (var v = Math.Min(left, SumVectors); v > 0; v -= 2, w += 64, q += 8) // The number of vectors is even.
                {
                    Prefetch(w, last);
                    AddProducts(w, q, ref a, ref b);
                    AddProducts(w + 32, q + 4, ref a, ref b);
                }
                narrowSum = Avx2.Add(narrowSum, Avx2.MultiplyAddAdjacent(Avx2.Add(a, b), Vector256<short>.One));
            }

            var estimate = Fma.MultiplyAdd(Avx.ConvertToVector256Single(wideSum), wideScale, Avx.LoadVector256((float*)panel));
            var narrow = Avx.ConvertToVector256Single(Avx2.Subtract(Avx2.Add(narrowSum, narrowSum), offset));
            Avx.Store(estimates, Fma.MultiplyAdd(narrow, Avx.Multiply(InterleavedMatVec.Halves((ushort*)panel + 16), narrowScale), estimate));
            var error = Avx.Multiply(InterleavedMatVec.Halves((ushort*)panel + 24), errorScale);
            Avx.Store(errors, Avx.Sqrt(Fma.MultiplyAdd(error, error, wideError)));
        }
    }

    /// <summary>The estimates of all rows for one hidden state, and the standard deviations of their errors, on the calling thread. For tests.</summary>
    internal void Estimate(float* x, float* estimates, float* errors)
    {
        var inputBytes = (NarrowOffset + _columns - WideColumns + 63) & ~63;
        var input = (byte*)NativeMemory.AlignedAlloc((nuint)(inputBytes + 2 * _columns * sizeof(float)), 64);
        PrepareState(x, input, new Span<float>(input + inputBytes, 2 * _columns));
        EstimatePanels(_panels, _panelBytes, _rows / Rows, input, _vectors, estimates, errors, _panels + Bytes - 64);
        NativeMemory.AlignedFree(input);
    }

    /// <summary>Add the products of 16 columns of 8 rows.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddProducts(byte* w, int* q, ref Vector256<short> a, ref Vector256<short> b)
    {
        var three = Vector256.Create((byte)3);
        var codes = Avx.LoadVector256((ushort*)w);
        a = Avx2.Add(a, Avx2.MultiplyAddAdjacent(Avx2.And(codes.AsByte(), three), Avx2.BroadcastScalarToVector256(q).AsSByte()));
        b = Avx2.Add(b, Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(codes, 2).AsByte(), three), Avx2.BroadcastScalarToVector256(q + 1).AsSByte()));
        a = Avx2.Add(a, Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(codes, 4).AsByte(), three), Avx2.BroadcastScalarToVector256(q + 2).AsSByte()));
        b = Avx2.Add(b, Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(codes, 6).AsByte(), three), Avx2.BroadcastScalarToVector256(q + 3).AsSByte()));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Prefetch(byte* p, byte* last)
    {
        p += 2048;
        Sse.Prefetch0(p > last ? last : p);
    }

    // =========================================================================
    // Exact logits
    // =========================================================================

    private struct ExactSource
    {
        public byte* Weights;
        public long RowBytes;
        public BlockQ8_1* Q81; // [position, block]
        public BlockQ8_K* Q8K; // [position, block]
        public int PanelBytes;
        public int Columns;
        public int RowCount;
        public GgmlType Type;

        public readonly int BufferBytes => Rows * (int)RowBytes + PanelBytes + 64;
    }

    /// <summary>
    /// The logits of 8 rows of the matrix, in any order. The rows get the layout of a panel first, thus the results have the bits of the decode kernels.
    /// A late worker can read row numbers that are no longer valid.
    /// </summary>
    private static void ComputeGroup(in ExactSource s, int position, int* rows, byte* buffer, float* result)
    {
        for (var i = 0; i < Rows; i++)
        {
            var row = Row(s, rows + i);
            Sse.Prefetch0(row);
            Sse.Prefetch0(row + 64);
            Sse.Prefetch0(row + 128);
        }
        for (var i = 0; i < Rows; i++) Unsafe.CopyBlockUnaligned(buffer + i * s.RowBytes, Row(s, rows + i), (uint)s.RowBytes);
        var panel = (byte*)(((nint)buffer + Rows * (nint)s.RowBytes + 63) & ~63);
        InterleavedMatVec.Interleave(s.Type, buffer, s.RowBytes, s.Columns, panel);
        InterleavedMatVec.Panel(InterleavedMatVec.Tagged(s.Type), panel, panel + s.PanelBytes - 64,
            s.Q81 + (long)position * (s.Columns / 32), s.Q8K + (long)position * (s.Columns / 256), s.Columns, result);
    }

    // Reads the number once, because another thread can change it between the check and the use.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte* Row(in ExactSource s, int* number)
    {
        var row = Volatile.Read(ref *number);
        return s.Weights + ((uint)row < (uint)s.RowCount ? row : 0) * s.RowBytes;
    }

    private struct FirstTask
    {
        public ExactSource Source;
        public int* Rows;     // [position, MaxFirstRows]
        public float* Values; // [position, MaxFirstRows]
        public int* Groups;   // Indices of the groups of 8 rows that are in use
        public int GroupCount;
        public int GroupLimit;
    }

    [SkipLocalsInit]
    private static void FirstUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(FirstTask*)task;
        var buffer = stackalloc byte[s.Source.BufferBytes];
        for (var i = unit * FirstUnitGroups; i < Math.Min(s.GroupCount, (unit + 1) * FirstUnitGroups); i++)
        {
            var group = Math.Clamp(s.Groups[i], 0, s.GroupLimit - 1);
            ComputeGroup(s.Source, group * Rows / MaxFirstRows, s.Rows + group * Rows, buffer, (float*)result + (i - unit * FirstUnitGroups) * Rows);
        }
    }

    private static void CommitFirstUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(FirstTask*)task;
        for (var i = unit * FirstUnitGroups; i < Math.Min(s.GroupCount, (unit + 1) * FirstUnitGroups); i++)
            Avx.Store(s.Values + s.Groups[i] * Rows, Avx.LoadVector256((float*)result + (i - unit * FirstUnitGroups) * Rows));
    }

    private struct ScanTask
    {
        public ExactSource Source;
        public float* Estimates; // [position, row]
        public float* Errors;    // [position, row]
        public float* Limits;    // [position]
        public float* Margins;   // [position]
        public float* Logits;    // [position, row]
        public int* Candidates;  // Their number
        public int UnitsPerPosition;
        public float Softcap;
    }

    // The result of a unit: the number of candidates, their rows, and their logits.
    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    private static void ScanUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(ScanTask*)task;
        var position = unit / s.UnitsPerPosition;
        var r0 = unit % s.UnitsPerPosition * ScanRows;
        var r1 = Math.Min(s.Source.RowCount, r0 + ScanRows);
        var estimates = s.Estimates + (long)position * s.Source.RowCount;
        var errors = s.Errors + (long)position * s.Source.RowCount;
        var limit = Vector256.Create(s.Limits[position]);
        var margin = Vector256.Create(s.Margins[position]);
        var rows = (int*)result + 2;
        var count = 0;
        for (var r = r0; r < r1; r += 8)
        {
            var upper = Fma.MultiplyAdd(Avx.LoadVector256(errors + r), margin, Avx.LoadVector256(estimates + r));
            for (var bits = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(upper, limit)); bits != 0; bits &= bits - 1)
                rows[count++] = r + BitOperations.TrailingZeroCount(bits);
        }
        *(int*)result = count;
        if (count == 0) return;

        for (; count % Rows != 0; count++) rows[count] = rows[count - 1]; // At most ScanRows, which is a multiple of 8
        var values = (float*)(rows + ScanRows);
        var buffer = stackalloc byte[s.Source.BufferBytes];
        for (var i = 0; i < count; i += Rows) ComputeGroup(s.Source, position, rows + i, buffer, values + i);
        if (s.Softcap > 0f) CpuTensorOps.SoftcapInPlace(values, count, s.Softcap, threads: 1);
    }

    private static void CommitScanUnit(void* task, int unit, byte* result)
    {
        ref var s = ref *(ScanTask*)task;
        var r0 = unit % s.UnitsPerPosition * ScanRows;
        var logits = s.Logits + (long)(unit / s.UnitsPerPosition) * s.Source.RowCount;
        new Span<float>(logits + r0, Math.Min(s.Source.RowCount - r0, ScanRows)).Fill(float.NegativeInfinity);
        var rows = (int*)result + 2;
        var values = (float*)(rows + ScanRows);
        var count = *(int*)result;
        for (var i = 0; i < count; i++) logits[rows[i]] = values[i];
        if (count > 0) Interlocked.Add(ref *s.Candidates, count);
    }

    // =========================================================================
    // Selection
    // =========================================================================

    /// <summary>
    /// Compute the exact logits of the selected tokens, and of some more tokens, for the hidden states <paramref name="x"/> ([position, column], after the final norm).
    /// All other logits become negative infinity. The exact logits have the bits of <see cref="CpuTensorOps.MatVec"/>, followed by
    /// <see cref="CpuTensorOps.SoftcapInPlace"/> when <paramref name="softcap"/> is above 0. The order of <paramref name="logits"/> is [position, row].
    /// <paramref name="selections"/> has one selection for each position, or one for all positions. See <see cref="Accepts"/>.
    /// </summary>
    /// <returns>Bit p: the estimates for the state of position p are not reliable, and the caller must compute all its logits.</returns>
    public uint Run(float* x, int positions, float* logits, ReadOnlySpan<LogitSelection> selections, int threads, float softcap = 0f)
    {
        var needsQ8K = CpuTensorOps.NeedsQ8K(_weight.Type, _columns);
        var blocks = (_rows + BlockRows - 1) / BlockRows;
        var inputBytes = (NarrowOffset + _columns - WideColumns + 63) & ~63;
        long bytes = 0;
        long Take(long size)
        {
            var offset = bytes;
            bytes += (size + 63) & ~63L;
            return offset;
        }
        var q8At = Take((long)positions * (needsQ8K ? _columns / 256 * sizeof(BlockQ8_K) : _columns / 32 * sizeof(BlockQ8_1)));
        var inputsAt = Take((long)positions * inputBytes);
        var estimatesAt = Take((long)positions * _rows * sizeof(float));
        var errorsAt = Take((long)positions * _rows * sizeof(float));
        var maximaCount = Math.Max(positions * blocks, 2 * _columns); // PrepareState uses the same memory.
        var maximaAt = Take((long)maximaCount * sizeof(float));
        var rowsAt = Take((long)positions * MaxFirstRows * sizeof(int));
        var valuesAt = Take((long)positions * MaxFirstRows * sizeof(float));
        var groupsAt = Take((long)positions * MaxFirstRows / Rows * sizeof(int));
        var limitsAt = Take(2 * MaxPositions * sizeof(float));
        var candidatesAt = Take(sizeof(int));

        var pool = threads > 1 && CpuWorkerPool.Shared.TryAcquire() ? CpuWorkerPool.Shared : null;
        try
        {
            var scratch = pool != null ? pool.GetAlignedScratchA((nuint)bytes) : PackedGemm.ThreadScratch.Get(1, bytes);
            var source = new ExactSource
            {
                Weights = _weight.DataPointer, RowBytes = _weight.RowBytes, Type = _weight.Type, Columns = _columns, RowCount = _rows,
                PanelBytes = checked((int)InterleavedMatVec.PanelBytes(_weight.Type, _columns)),
                Q8K = needsQ8K ? (BlockQ8_K*)(scratch + q8At) : null, Q81 = needsQ8K ? null : (BlockQ8_1*)(scratch + q8At)
            };
            CpuTensorOps.QuantizeSmallBatch(x, source.Q8K, source.Q81, positions, _columns);

            // 1. Estimate all logits.
            var estimate = new EstimateTask
            {
                Panels = _panels, PanelBytes = _panelBytes, Inputs = scratch + inputsAt, InputBytes = inputBytes, Estimates = (float*)(scratch + estimatesAt),
                Errors = (float*)(scratch + errorsAt), Maxima = (float*)(scratch + maximaAt), RowCount = _rows, Positions = positions, Vectors = _vectors,
                UnitRows = positions <= 3 ? 512 : 256
            };
            for (var p = 0; p < positions; p++) PrepareState(x + (long)p * _columns, estimate.Inputs + p * inputBytes, new Span<float>(estimate.Maxima, maximaCount));
            RunUnits(pool, threads, (_rows + estimate.UnitRows - 1) / estimate.UnitRows, &EstimateUnit, &CommitEstimateUnit, ref estimate);

            // 2. Compute the exact logits of the rows with the best estimates, of the rows that are always necessary, and of the probe rows.
            var first = new FirstTask
            {
                Source = source, Rows = (int*)(scratch + rowsAt), Values = (float*)(scratch + valuesAt), Groups = (int*)(scratch + groupsAt),
                GroupLimit = positions * MaxFirstRows / Rows
            };
            Span<float> probeEstimates = stackalloc float[2 * ProbeRows * positions];
            Span<int> alwaysCounts = stackalloc int[positions];
            Span<int> firstCounts = stackalloc int[positions];
            for (var p = 0; p < positions; p++)
            {
                ref readonly var selection = ref selections[selections.Length == 1 ? 0 : p];
                var rows = new Span<int>(first.Rows + p * MaxFirstRows, MaxFirstRows);
                firstCounts[p] = SelectFirstRows(selection, estimate.Estimates + (long)p * _rows, estimate.Errors + (long)p * _rows, estimate.Maxima + (long)p * blocks, blocks,
                    rows, probeEstimates.Slice(2 * ProbeRows * p, 2 * ProbeRows), out alwaysCounts[p]);
                for (var i = 0; i < firstCounts[p]; i += Rows) first.Groups[first.GroupCount++] = (p * MaxFirstRows + i) / Rows; // The last group is complete.
            }
            RunUnits(pool, threads, (first.GroupCount + FirstUnitGroups - 1) / FirstUnitGroups, &FirstUnit, &CommitFirstUnit, ref first);

            // 3. The last of the best exact logits is the limit. Compute the exact logits of all rows that can be above it.
            var scan = new ScanTask
            {
                Source = source, Estimates = estimate.Estimates, Errors = estimate.Errors, Limits = (float*)(scratch + limitsAt), Margins = (float*)(scratch + limitsAt) + MaxPositions,
                Logits = logits, Candidates = (int*)(scratch + candidatesAt), UnitsPerPosition = (_rows + ScanRows - 1) / ScanRows, Softcap = softcap
            };
            *scan.Candidates = 0;
            var open = 0u;
            for (var p = 0; p < positions; p++)
            {
                var values = new ReadOnlySpan<float>(first.Values + p * MaxFirstRows, firstCounts[p]);
                var topCount = selections[selections.Length == 1 ? 0 : p].TopCount;
                var spread = Spread(values[..ProbeRows], probeEstimates.Slice(2 * ProbeRows * p, 2 * ProbeRows));
                var limit = topCount == 0 ? float.PositiveInfinity : Limit(values[(ProbeRows + alwaysCounts[p])..], topCount);
                if (topCount > 0 && (!(spread <= MaxSpread) || !float.IsFinite(limit)))
                {
                    open |= 1u << p;
                    limit = float.PositiveInfinity;
                }
                scan.Limits[p] = limit;
                scan.Margins[p] = Margin * MathF.Max(1f, spread);
            }
            RunUnits(pool, threads, scan.UnitsPerPosition * positions, &ScanUnit, &CommitScanUnit, ref scan);

            for (var p = 0; p < positions; p++)
            {
                var count = firstCounts[p] - ProbeRows;
                var rows = first.Rows + p * MaxFirstRows + ProbeRows;
                var values = first.Values + p * MaxFirstRows + ProbeRows;
                if (softcap > 0f) CpuTensorOps.SoftcapInPlace(values, count, softcap, threads: 1);
                for (var i = 0; i < count; i++) logits[(long)p * _rows + rows[i]] = values[i];
            }
            ExactRows += first.GroupCount * Rows + *scan.Candidates;
            StatesRun += positions;
            StatesOpen += BitOperations.PopCount(open);
            var share = (float)*scan.Candidates / _rows + BitOperations.PopCount(open);
            _share += (share - _share * positions) / 64;
            return open;
        }
        finally
        {
            pool?.Release();
        }
    }

    private static void RunUnits<TTask>(CpuWorkerPool pool, int threads, int units, delegate*<void*, int, byte*, void> compute, delegate*<void*, int, byte*, void> commit, ref TTask task,
        int ranges = 1) where TTask : unmanaged
    {
        if (pool != null)
        {
            pool.RunUnitsOwned(threads, units, compute, commit, ref task, canRepeat: true, ranges: ranges);
            return;
        }
        var buffer = PackedGemm.ThreadScratch.Get(0, CpuWorkerPool.MaxUnitResultBytes);
        fixed (TTask* p = &task)
            for (var u = 0; u < units; u++)
            {
                compute(p, u, buffer);
                commit(p, u, buffer);
            }
    }

    /// <summary>
    /// Fill <paramref name="rows"/> with the probe rows, the rows that are always necessary, and the rows with the best estimates, and return their number. The last
    /// group of 8 is complete with copies of its last row. The estimates of the rows after the probe rows become negative infinity, so that the last step does not
    /// find them again.
    /// </summary>
    private int SelectFirstRows(in LogitSelection selection, float* estimates, float* errors, float* maxima, int blocks, Span<int> rows, Span<float> probes, out int alwaysCount)
    {
        var count = 0;
        for (var i = 0; i < ProbeRows; i++)
        {
            var row = (int)((2 * i + 1) * (long)_rows / (2 * ProbeRows));
            rows[count++] = row;
            probes[2 * i] = estimates[row];
            probes[2 * i + 1] = errors[row];
        }

        foreach (var token in selection.Tokens.Span)
        {
            if ((uint)token >= (uint)_rows || float.IsNegativeInfinity(estimates[token])) continue; // Not a token, or already in the list
            rows[count++] = token;
            var block = token / BlockRows;
            var wasLargest = estimates[token] >= maxima[block];
            estimates[token] = float.NegativeInfinity;
            if (wasLargest) maxima[block] = Largest(estimates + block * BlockRows, Math.Min(BlockRows, _rows - block * BlockRows));
        }
        alwaysCount = count - ProbeRows;

        // Each of the best blocks has at least one row that is not below the limit.
        Span<TokenCandidate> best = stackalloc TokenCandidate[Math.Min(blocks, 2 * selection.TopCount + 16)];
        var found = selection.TopCount == 0 ? 0 : GreedyGrammarSampler.SimdTopK(new ReadOnlySpan<float>(maxima, blocks), best);
        var limit = found > 0 ? best[found - 1].Logit : float.NaN;
        var capacity = rows.Length;
        for (var b = 0; b < blocks && count < capacity; b++)
        {
            if (!(maxima[b] >= limit)) continue;
            for (var r = b * BlockRows; r < Math.Min(_rows, (b + 1) * BlockRows); r += 8)
            {
                var hits = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(Avx.LoadVector256(estimates + r), Vector256.Create(limit)));
                for (; hits != 0 && count < capacity; hits &= hits - 1)
                {
                    var row = r + BitOperations.TrailingZeroCount(hits);
                    if (float.IsNegativeInfinity(estimates[row])) continue;
                    estimates[row] = float.NegativeInfinity;
                    rows[count++] = row;
                }
            }
        }
        for (var i = count; i % Rows != 0; i++) rows[i] = rows[i - 1];
        return count;
    }

    /// <summary>The RMS of (exact logit - estimate) / (predicted standard deviation). NaN if a value is not finite.</summary>
    private static float Spread(ReadOnlySpan<float> exact, ReadOnlySpan<float> probes)
    {
        var sum = 0f;
        for (var i = 0; i < exact.Length; i++)
        {
            var error = exact[i] - probes[2 * i];
            var expected = probes[2 * i + 1];
            sum += expected > 0f ? error * error / (expected * expected) : error * 0f;
        }
        return MathF.Sqrt(sum / exact.Length);
    }

    /// <summary>Value number <paramref name="count"/> in descending order. NaN if there are not so many values.</summary>
    private static float Limit(ReadOnlySpan<float> values, int count)
    {
        if (values.Length < count) return float.NaN;
        Span<float> sorted = stackalloc float[values.Length];
        values.CopyTo(sorted);
        sorted.Sort();
        return sorted[^count];
    }
}
