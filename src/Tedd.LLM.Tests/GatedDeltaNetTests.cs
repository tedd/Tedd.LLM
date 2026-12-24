// Purpose: verify the fused causal Conv1D + Gated DeltaNet head workers.
// Responsibilities: compare the fused path bit by bit with the separate Conv1D and DeltaNet steps, and both with a double-precision reference.
// Design intent: covers head layouts of both paths, token counts around the chunk and history sizes, and state carry-over between calls.
using Tedd.LLM.Kernels;
using Tedd.LLM.Model;
using Xunit;

namespace Tedd.LLM.Tests;

public sealed unsafe class GatedDeltaNetTests
{
    private const float Eps = 1e-6f;

    /// <summary>Weights and recurrent state of one layer, plus the inputs and the output of one call.</summary>
    private sealed class Layer
    {
        public readonly int NK, NV, D, Kernel, Channels;
        public readonly float[] ConvWeight, SsmA, DtBias, NormW, ConvState, SsmState;

        public Layer(int nK, int nV, int d, int kernel, int seed)
        {
            (NK, NV, D, Kernel, Channels) = (nK, nV, d, kernel, (2 * nK + nV) * d);
            var rng = new Random(seed);
            ConvWeight = Random(rng, Channels * kernel, 0.8);
            SsmA = Random(rng, nV, 0.5, -0.6);
            DtBias = Random(rng, nV, 1.0, -2.0);
            NormW = Random(rng, d, 0.5, 1.0);
            ConvState = Random(rng, Channels * (kernel - 1), 1.0);
            SsmState = Random(rng, nV * d * d, 0.3);
        }

        public Layer(Layer other)
        {
            (NK, NV, D, Kernel, Channels) = (other.NK, other.NV, other.D, other.Kernel, other.Channels);
            (ConvWeight, SsmA, DtBias, NormW) = (other.ConvWeight, other.SsmA, other.DtBias, other.NormW);
            ConvState = (float[])other.ConvState.Clone();
            SsmState = (float[])other.SsmState.Clone();
        }
    }

    private sealed record Input(float[] Qkv, float[] Z, float[] Alpha, float[] Beta);

    private static float[] Random(Random rng, int n, double amplitude, double center = 0)
    {
        var a = new float[n];
        for (var i = 0; i < n; i++) a[i] = (float)(center + (rng.NextDouble() * 2 - 1) * amplitude);
        return a;
    }

    private static Input NextInput(Random rng, Layer l, int nTok) =>
        new(Random(rng, nTok * l.Channels, 3), Random(rng, nTok * l.NV * l.D, 3), Random(rng, nTok * l.NV, 2), Random(rng, nTok * l.NV, 2));

    /// <summary>The steps one after another: Conv1D into a full matrix, then DeltaNet.</summary>
    private static float[] RunSeparate(Layer l, Input x, int nTok)
    {
        var conv = new float[nTok * l.Channels];
        var output = new float[nTok * l.NV * l.D];
        fixed (float* qkv = x.Qkv, z = x.Z, alpha = x.Alpha, beta = x.Beta, cw = l.ConvWeight, a = l.SsmA, dt = l.DtBias, nw = l.NormW, cs = l.ConvState, ss = l.SsmState, c = conv, o = output)
        {
            CpuTensorOps.CausalConv1DBatch(qkv, cs, cw, c, l.Channels, l.Kernel, nTok, applySilu: true, threads: 1);
            CpuTensorOps.GatedDeltaNetAndNormBatch(c, z, alpha, beta, a, dt, nw, ss, o, l.NK, l.NV, l.D, nTok, Eps, threads: 1);
        }
        return output;
    }

    private static float[] RunCombined(Layer l, Input x, int nTok, int threads, int[] savedTokens = null, float[][] savedConv = null, float[][] savedSsm = null)
    {
        savedTokens ??= [];
        var savePoints = stackalloc RecurrentSavePoint[savedTokens.Length];
        var pins = new List<System.Runtime.InteropServices.GCHandle>();
        for (var i = 0; i < savedTokens.Length; i++)
        {
            pins.Add(System.Runtime.InteropServices.GCHandle.Alloc(savedConv[i], System.Runtime.InteropServices.GCHandleType.Pinned));
            pins.Add(System.Runtime.InteropServices.GCHandle.Alloc(savedSsm[i], System.Runtime.InteropServices.GCHandleType.Pinned));
            savePoints[i] = new RecurrentSavePoint { Token = savedTokens[i], Conv = (float*)pins[^2].AddrOfPinnedObject(), Ssm = (float*)pins[^1].AddrOfPinnedObject() };
        }

        // The fused path must not need the convolution matrix.
        var conv = CpuTensorOps.FusesDeltaNetConv(l.NK, l.NV, l.D, l.Kernel) ? null : new float[nTok * l.Channels];
        var output = new float[nTok * l.NV * l.D];
        fixed (float* qkv = x.Qkv, z = x.Z, alpha = x.Alpha, beta = x.Beta, cw = l.ConvWeight, a = l.SsmA, dt = l.DtBias, nw = l.NormW, cs = l.ConvState, ss = l.SsmState, c = conv, o = output)
            CpuTensorOps.ConvGatedDeltaNetAndNormBatch(qkv, cs, cw, c, l.Kernel, z, alpha, beta, a, dt, nw, ss, o, l.NK, l.NV, l.D, nTok, Eps, threads, savePoints, savedTokens.Length,
                [x.Qkv, x.Z, x.Alpha, x.Beta, conv ?? [], l.ConvWeight, l.SsmA, l.DtBias, l.NormW, l.ConvState, l.SsmState]);
        foreach (var pin in pins) pin.Free();
        return output;
    }

    private static float[] RunTokenByToken(Layer l, Input x, int nTok)
    {
        int c = l.Channels, nV = l.NV, o = nV * l.D;
        var output = new float[nTok * o];
        for (var t = 0; t < nTok; t++)
        {
            var xt = new Input(x.Qkv[(t * c)..((t + 1) * c)], x.Z[(t * o)..((t + 1) * o)], x.Alpha[(t * nV)..((t + 1) * nV)], x.Beta[(t * nV)..((t + 1) * nV)]);
            RunCombined(l, xt, 1, threads: 1).CopyTo(output, t * o);
        }
        return output;
    }

    private static void AssertSameBits(float[] expected, float[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var i = 0; i < expected.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]), $"{what} differs at {i}: {expected[i]:R} vs {actual[i]:R}");
    }

    [Theory]
    [InlineData(16, 16, 128, 4, 1)]
    [InlineData(16, 16, 128, 4, 5)]
    [InlineData(3, 3, 24, 4, 1)]
    [InlineData(3, 3, 24, 4, 4)]
    [InlineData(2, 2, 16, 4, 2)]
    [InlineData(2, 4, 64, 4, 3)] // V heads share K heads: separate steps.
    [InlineData(2, 2, 20, 4, 3)] // Not a multiple of the vector width: separate steps.
    [InlineData(2, 2, 8, 4, 2)]
    [InlineData(2, 2, 32, 3, 2)] // Other kernel size: separate steps.
    public void ConvolutionInsideHeadWorkersIsBitIdenticalToSeparateSteps(int nK, int nV, int d, int kernel, int threads)
    {
        var rng = new Random(nK * 1000 + d);
        var separate = new Layer(nK, nV, d, kernel, seed: 11);
        var combined = new Layer(separate);

        // The recurrent state carries over: short calls follow long calls and each other.
        foreach (var nTok in new[] { 1, 2, 3, 33, 1, 1, 2, 4, 8, 11, 31, 32, 65 })
        {
            var x = NextInput(rng, separate, nTok);
            var expected = RunSeparate(separate, x, nTok);
            var actual = RunCombined(combined, x, nTok, threads);
            AssertSameBits(expected, actual, $"output of {nTok} tokens");
            AssertSameBits(separate.ConvState, combined.ConvState, $"conv state after {nTok} tokens");
            AssertSameBits(separate.SsmState, combined.SsmState, $"DeltaNet state after {nTok} tokens");
        }
    }

    [Theory]
    [InlineData(16, 16, 128, 4, true)]
    [InlineData(4, 4, 64, 4, true)]
    [InlineData(2, 4, 64, 4, false)]
    [InlineData(16, 16, 128, 3, false)]
    [InlineData(16, 16, 100, 4, false)]
    [InlineData(1, 1, 1024, 4, false)]
    public void ConvolutionFusesOnlyForOneKHeadPerVHead(int nK, int nV, int d, int kernel, bool expected)
    {
        if (!System.Runtime.Intrinsics.X86.Avx2.IsSupported || !System.Runtime.Intrinsics.X86.Fma.IsSupported) expected = false;
        Assert.Equal(expected, CpuTensorOps.FusesDeltaNetConv(nK, nV, d, kernel));
    }

    [Theory]
    [InlineData(4, 4, 128)]
    [InlineData(3, 3, 24)]
    [InlineData(2, 4, 64)]
    [InlineData(2, 2, 16)]
    public void OutputAndStateMatchDoublePrecisionReference(int nK, int nV, int d)
    {
        var rng = new Random(91);
        var layer = new Layer(nK, nV, d, 4, seed: 12);
        var conv = Array.ConvertAll(layer.ConvState, v => (double)v);
        var state = Array.ConvertAll(layer.SsmState, v => (double)v);
        foreach (var nTok in new[] { 37, 1, 64, 3 })
        {
            var x = NextInput(rng, layer, nTok);
            var expected = RunDouble(layer, x, nTok, conv, state);
            var actual = RunCombined(layer, x, nTok, threads: 3);
            for (var i = 0; i < expected.Length; i++)
                Assert.True(Math.Abs(expected[i] - actual[i]) < 1e-4, $"output of {nTok} tokens at {i}: {expected[i]} vs {actual[i]}");
            for (var i = 0; i < state.Length; i++)
                Assert.True(Math.Abs(state[i] - layer.SsmState[i]) < 1e-4, $"state after {nTok} tokens at {i}: {state[i]} vs {layer.SsmState[i]}");
        }
    }

    [Theory]
    [InlineData(4, 4, 128)]
    [InlineData(3, 3, 24)]
    [InlineData(2, 4, 64)]
    public void SmallBatchHasTheBitsOfOneCallPerToken(int nK, int nV, int d)
    {
        var rng = new Random(23);
        var batch = new Layer(nK, nV, d, 4, seed: 14);
        var single = new Layer(batch);
        for (var nTok = 2; nTok < PackedGemm.MinTokens; nTok++)
        {
            var x = NextInput(rng, batch, nTok);
            AssertSameBits(RunTokenByToken(single, x, nTok), RunCombined(batch, x, nTok, threads: 2), $"output of {nTok} tokens");
            AssertSameBits(single.ConvState, batch.ConvState, $"conv state after {nTok} tokens");
            AssertSameBits(single.SsmState, batch.SsmState, $"DeltaNet state after {nTok} tokens");
        }
    }

    [Theory]
    [InlineData(4, 4, 128, 4)]
    [InlineData(3, 3, 24, 4)]
    [InlineData(2, 4, 64, 4)]
    [InlineData(2, 2, 32, 3)]
    [InlineData(2, 2, 32, 1)] // No history.
    public void SavePointsGetTheStateBetweenTwoTokens(int nK, int nV, int d, int kernel)
    {
        var rng = new Random(29);
        foreach (var (nTok, tokens) in new (int, int[])[] { (1, [0, 1]), (3, [1, 2, 3]), (7, [0, 0, 5]), (8, [3, 8]), (33, [0, 1, 2, 5, 32, 32, 33]), (70, [6, 41]), (70, [32, 64]) })
        {
            var layer = new Layer(nK, nV, d, kernel, seed: 15 + nTok);
            var reference = new Layer(layer);
            var plain = new Layer(layer);
            var x = NextInput(rng, layer, nTok);
            var conv = tokens.Select(_ => new float[layer.ConvState.Length]).ToArray();
            var ssm = tokens.Select(_ => new float[layer.SsmState.Length]).ToArray();

            var output = RunCombined(layer, x, nTok, threads: 3, tokens, conv, ssm);

            // The reference has one call for each interval between two save points.
            int c = layer.Channels, o = nV * d, from = 0;
            for (var i = 0; i < tokens.Length; i++)
            {
                var to = tokens[i];
                if (to > from)
                    RunTokenByToken(reference, new Input(x.Qkv[(from * c)..(to * c)], x.Z[(from * o)..(to * o)], x.Alpha[(from * nV)..(to * nV)], x.Beta[(from * nV)..(to * nV)]), to - from);
                from = to;
                AssertSameBits(reference.ConvState, conv[i], $"conv state before token {to} of {nTok}");
                if (nTok < PackedGemm.MinTokens) AssertSameBits(reference.SsmState, ssm[i], $"DeltaNet state before token {to} of {nTok}");
                else AssertClose(reference.SsmState, ssm[i], $"DeltaNet state before token {to} of {nTok}");
            }

            // Save points do not change the result.
            AssertClose(RunCombined(plain, x, nTok, threads: 3), output, "output");
            AssertSameBits(plain.ConvState, layer.ConvState, "conv state");
            AssertClose(plain.SsmState, layer.SsmState, "DeltaNet state");
        }

        static void AssertClose(float[] expected, float[] actual, string what)
        {
            for (var i = 0; i < expected.Length; i++)
                Assert.True(MathF.Abs(expected[i] - actual[i]) < 1e-5f, $"{what} differs at {i}: {expected[i]:R} vs {actual[i]:R}");
        }
    }

    /// <summary>For drafts: the call writes the new states to other memory, and the first tokens change only the states.</summary>
    [Theory]
    [InlineData(4, 4, 128, 4, 1)]
    [InlineData(4, 4, 128, 4, 3)]
    [InlineData(3, 3, 24, 4, 3)]
    [InlineData(2, 4, 64, 4, 3)]
    [InlineData(2, 2, 32, 3, 2)]
    [InlineData(2, 2, 32, 1, 2)]
    public void TheOldStatesCanStayAndKnownTokensHaveNoOutput(int nK, int nV, int d, int kernel, int threads)
    {
        const float unused = 12345;
        var rng = new Random(31);
        var o = nV * d;
        foreach (var (known, nTok) in new[] { (0, 2), (0, 7), (1, 1), (3, 5), (7, 7), (13, 1), (0, 1), (5, 0) })
        {
            var old = new Layer(nK, nV, d, kernel, seed: known * 10 + nTok);
            var before = new Layer(old);
            var reference = new Layer(old);
            var x = NextInput(rng, old, known + nTok);
            var expected = RunTokenByToken(reference, x, known + nTok);
            expected.AsSpan(0, known * o).Fill(unused);
            x.Z.AsSpan(0, known * o).Fill(float.NaN);
            var conv = new float[(known + nTok) * old.Channels];
            var output = new float[expected.Length];

            // First with other memory for the new states, then in place.
            var next = new Layer(nK, nV, d, kernel, seed: 99);
            foreach (var target in new[] { next, old })
            {
                Array.Fill(output, unused);
                fixed (float* qkv = x.Qkv, z = x.Z, alpha = x.Alpha, beta = x.Beta, cw = old.ConvWeight, a = old.SsmA, dt = old.DtBias, nw = old.NormW, c = conv, y = output)
                fixed (float* oldConv = old.ConvState, oldSsm = old.SsmState, newConv = target.ConvState, newSsm = target.SsmState)
                    CpuTensorOps.ConvGatedDeltaNetAndNormBatch(qkv, newConv, cw, c, kernel, z, alpha, beta, a, dt, nw, newSsm, y, nK, nV, d, known + nTok, Eps, threads, null, 0,
                        [x.Qkv, x.Z, x.Alpha, x.Beta, conv, old.ConvWeight, old.SsmA, old.DtBias, old.NormW, old.ConvState, old.SsmState], oldConv, oldSsm, known);
                AssertSameBits(expected, output, $"output of {nTok} tokens after {known}");
                AssertSameBits(reference.ConvState, target.ConvState, $"conv state after {known} + {nTok} tokens");
                AssertSameBits(reference.SsmState, target.SsmState, $"DeltaNet state after {known} + {nTok} tokens");
                if (target == old) continue;
                AssertSameBits(before.ConvState, old.ConvState, "old conv state");
                AssertSameBits(before.SsmState, old.SsmState, "old DeltaNet state");
            }
        }
    }

    [Fact]
    public void ANonTemporalCopyWritesExactlyItsBytes()
    {
        var source = new byte[1000];
        new Random(5).NextBytes(source);
        var target = new byte[1200];
        fixed (byte* pSource = source, pTarget = target)
        {
            for (var offset = 0; offset < 70; offset++)
            {
                foreach (var length in (int[])[0, 1, 31, 63, 64, 65, 127, 128, 200, 256, 900])
                {
                    Array.Fill(target, (byte)77);
                    CpuTensorOps.CopyNonTemporal(pSource + offset % 40, pTarget + offset, length);
                    Assert.True(target.AsSpan(offset, length).SequenceEqual(source.AsSpan(offset % 40, length)), $"{length} bytes at {offset}");
                    Assert.Equal(-1, target.AsSpan(0, offset).IndexOfAnyExcept((byte)77));
                    Assert.Equal(-1, target.AsSpan(offset + length).IndexOfAnyExcept((byte)77));
                }
            }
        }
    }

    [Theory]
    [InlineData(4, 4, 128)]
    [InlineData(3, 3, 24)]
    [InlineData(2, 4, 64)]
    public void BatchIsAsAccurateAsTokenByTokenEvaluation(int nK, int nV, int d)
    {
        // A batch of 8 or more tokens runs the recurrence in blocks of 4 tokens; one-token calls run it token by token.
        const int nTok = 259;
        var rng = new Random(17);
        var batch = new Layer(nK, nV, d, 4, seed: 13);
        var single = new Layer(batch);
        var conv = Array.ConvertAll(batch.ConvState, v => (double)v);
        var state = Array.ConvertAll(batch.SsmState, v => (double)v);
        var x = NextInput(rng, batch, nTok);
        var expected = RunDouble(batch, x, nTok, conv, state);

        var batchOut = RunCombined(batch, x, nTok, threads: 2);
        var singleOut = RunTokenByToken(single, x, nTok);

        AssertSameBits(single.ConvState, batch.ConvState, "conv state");
        AssertNotLarger(Rms(expected, singleOut), Rms(expected, batchOut), "output");
        AssertNotLarger(Rms(state, single.SsmState), Rms(state, batch.SsmState), "state");

        static double Rms(double[] exact, float[] actual) => Math.Sqrt(exact.Zip(actual, (a, b) => (a - b) * (a - b)).Average());
        static void AssertNotLarger(double singleError, double batchError, string what) =>
            Assert.True(batchError <= 1.25 * singleError && batchError < 1e-6, $"RMS error of the {what}: batch {batchError:E3}, token by token {singleError:E3}");
    }

    /// <summary>Direct evaluation of the layer in double precision. Updates <paramref name="conv"/> and <paramref name="state"/>.</summary>
    private static double[] RunDouble(Layer l, Input x, int nTok, double[] conv, double[] state)
    {
        var (d, h) = (l.D, l.Kernel - 1);
        var output = new double[nTok * l.NV * d];
        var row = new double[l.Channels];
        for (var t = 0; t < nTok; t++)
        {
            for (var c = 0; c < l.Channels; c++)
            {
                var cur = (double)x.Qkv[t * l.Channels + c];
                var acc = cur * l.ConvWeight[c * l.Kernel + h];
                for (var i = 0; i < h; i++) acc += conv[c * h + i] * l.ConvWeight[c * l.Kernel + i];
                for (var i = 0; i < h - 1; i++) conv[c * h + i] = conv[c * h + i + 1];
                conv[c * h + h - 1] = cur;
                row[c] = acc / (1 + Math.Exp(-acc));
            }
            for (var hv = 0; hv < l.NV; hv++)
            {
                var q = Normalized(row.AsSpan(hv % l.NK * d, d));
                var k = Normalized(row.AsSpan((l.NK + hv % l.NK) * d, d));
                var v = row.AsSpan((2 * l.NK + hv) * d, d);
                var decay = Math.Exp(l.SsmA[hv] * Math.Log(1 + Math.Exp(x.Alpha[t * l.NV + hv] + l.DtBias[hv])));
                var beta = 1 / (1 + Math.Exp(-x.Beta[t * l.NV + hv]));
                var o = output.AsSpan((t * l.NV + hv) * d, d);
                var ss = 0.0;
                for (var j = 0; j < d; j++)
                {
                    var s = state.AsSpan((hv * d + j) * d, d);
                    var pred = 0.0;
                    for (var c = 0; c < d; c++) pred += s[c] * decay * k[c];
                    var delta = (v[j] - pred) * beta;
                    for (var c = 0; c < d; c++)
                    {
                        s[c] = s[c] * decay + delta * k[c];
                        o[j] += s[c] * q[c];
                    }
                    o[j] /= Math.Sqrt(d);
                    ss += o[j] * o[j];
                }
                for (var j = 0; j < d; j++)
                {
                    double z = x.Z[(t * l.NV + hv) * d + j];
                    o[j] = o[j] / Math.Sqrt(ss / d + Eps) * l.NormW[j] * (z / (1 + Math.Exp(-z)));
                }
            }
        }
        return output;

        static double[] Normalized(ReadOnlySpan<double> src)
        {
            var ss = (double)Eps;
            foreach (var e in src) ss += e * e;
            var r = src.ToArray();
            for (var i = 0; i < r.Length; i++) r[i] /= Math.Sqrt(ss);
            return r;
        }
    }
}
