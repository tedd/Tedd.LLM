// Purpose: prove that a shared pass of several sequences gives each one the bits of its own pass, for the head layout of Qwen3.5 (one K head for each V head).
using Tedd.LLM.Kernels;
using Xunit;

namespace Tedd.LLM.Tests;

[Collection(WorkerPoolOwnerCollection.Name)]
public sealed unsafe class SharedDeltaNetPassTests
{
    [Theory]
    [InlineData(16, 128, 2, 1)] // The layout of Qwen3.5-0.8B
    [InlineData(16, 128, 4, 8)]
    [InlineData(4, 64, 3, 4)]
    public void LockstepOfSeveralSequencesHasTheBitsOfSingleSequences(int heads, int d, int sequences, int threads)
    {
        if (!CpuTensorOps.FusesDeltaNetConv(heads, heads, d, 4)) return; // Without AVX2, the engine does not use this path.
        var rng = new Random(5);
        float[] Values(int n, double amplitude)
        {
            var a = GC.AllocateUninitializedArray<float>(n, pinned: true);
            for (var i = 0; i < n; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * amplitude);
            return a;
        }
        static float* P(float[] a) => (float*)System.Runtime.InteropServices.Marshal.UnsafeAddrOfPinnedArrayElement(a, 0);

        int val = heads * d, channels = 3 * val;
        float[] weight = Values(channels * 4, 0.8), ssmA = Values(heads, 0.5), dt = Values(heads, 1), norm = Values(d, 1);
        var conv = Enumerable.Range(0, sequences).Select(_ => Values(channels * 3, 1)).ToArray();
        var ssm = Enumerable.Range(0, sequences).Select(_ => Values(val * d, 0.3)).ToArray();
        float[] Copy(float[] a) { var c = Values(a.Length, 0); a.CopyTo(c, 0); return c; }
        var (convAlone, ssmAlone) = (conv.Select(Copy).ToArray(), ssm.Select(Copy).ToArray());
        float[] output = Values(sequences * val, 0), outputAlone = Values(sequences * val, 0);

        for (var step = 0; step < 4; step++)
        {
            float[] qkv = Values(sequences * channels, 3), z = Values(sequences * val, 3), alpha = Values(sequences * heads, 2), beta = Values(sequences * heads, 2);
            for (var s = 0; s < sequences; s++)
                CpuTensorOps.ConvGatedDeltaNetAndNormBatch(P(qkv) + s * channels, P(convAlone[s]), P(weight), null, 4, P(z) + s * val, P(alpha) + s * heads, P(beta) + s * heads,
                    P(ssmA), P(dt), P(norm), P(ssmAlone[s]), P(outputAlone) + s * val, heads, heads, d, 1, 1e-6f, 1);

            var states = stackalloc CpuTensorOps.DeltaNetState[sequences];
            for (var s = 0; s < sequences; s++) states[s] = new CpuTensorOps.DeltaNetState { Conv = P(conv[s]), Ssm = P(ssm[s]) };
            CpuTensorOps.ConvGatedDeltaNetAndNormMultiSeq(P(qkv), P(weight), P(z), P(alpha), P(beta), P(ssmA), P(dt), P(norm), states, P(output), heads, heads, d, sequences, 1e-6f, threads);

            Assert.Equal(outputAlone, output);
            for (var s = 0; s < sequences; s++)
            {
                Assert.Equal(convAlone[s], conv[s]);
                Assert.Equal(ssmAlone[s], ssm[s]);
            }
        }
    }
}
