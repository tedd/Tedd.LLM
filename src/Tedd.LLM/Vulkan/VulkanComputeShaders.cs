// Purpose: GLSL 450 Vulkan 1.2 compute shader sources for quantized MatMul/MatVec and all six LLM architecture operators.
// Responsibilities: provide subgroup-accelerated 4-token-tiled quantized GEMM (Q4_K, Q5_K, Q6_K, Q8_0, Q5_0, Q4_0, BF16, F16, F32), RMSNorm, RoPE, online GQA/SWA Attention, LFM2 ShortConv, and Qwen3.5 Gated DeltaNet shaders.
// Design intent: uses GL_EXT_buffer_reference (BDA) push constants and warp-cooperative coalesced memory loads for maximum RTX 4090 GDDR6X bandwidth with zero descriptor sets.
namespace Tedd.LLM.Vulkan;

/// <summary>GLSL 450 compute shader definitions compiled at runtime via Silk.NET.Shaderc.</summary>
public static class VulkanComputeShaders
{
    private const string Header = """
        #version 450
        #extension GL_EXT_buffer_reference : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
        #extension GL_KHR_shader_subgroup_arithmetic : require

        layout(buffer_reference, std430, buffer_reference_align = 4) buffer FloatBuf { float d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Vec2Buf { vec2 d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Vec4Buf { vec4 d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 4) buffer IntBuf { int d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 4) buffer UIntBuf { uint d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 8) buffer U64Buf { uint64_t d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer ByteBuf { uint8_t d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer SByteBuf { int8_t d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 2) buffer U16Buf { uint16_t d[]; };

        float fp16(uint h) { return unpackHalf2x16(h).x; }
        float bf16(uint b) { return uintBitsToFloat(b << 16u); }
        float silu(float x) { return x / (1.0 + exp(-x)); }
        float gelu_tanh(float x) { return 0.5 * x * (1.0 + tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x))); }
        float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
        float softplus(float x) { return x > 20.0 ? x : log(1.0 + exp(x)); }
        """;

    // Common 4-row-per-WG, 4-token-tiled MatMul wrapper: local_size_x = 32 (1 warp/row), local_size_y = 4 (4 rows/WG).
    private const string MatMulPc = """
        layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t wAddr;
            uint64_t xAddr;
            uint64_t yAddr;
            uint64_t biasAddr;
            uint K;
            uint M;
            uint N;
            uint rowBytes;
        } pc;
        """;

    private const string MatMulWriteOut = """
        float s0 = subgroupAdd(acc0);
        float s1 = (nTile > 1u) ? subgroupAdd(acc1) : 0.0;
        float s2 = (nTile > 2u) ? subgroupAdd(acc2) : 0.0;
        float s3 = (nTile > 3u) ? subgroupAdd(acc3) : 0.0;
        if (lane == 0u) {
            float b = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[row] : 0.0;
            FloatBuf Y = FloatBuf(pc.yAddr);
            Y.d[t0 * pc.M + row] = s0 + b;
            if (nTile > 1u) Y.d[(t0 + 1u) * pc.M + row] = s1 + b;
            if (nTile > 2u) Y.d[(t0 + 2u) * pc.M + row] = s2 + b;
            if (nTile > 3u) Y.d[(t0 + 3u) * pc.M + row] = s3 + b;
        }
        """;

    public static IReadOnlyList<(string Name, string Source)> GetAll() =>
    [
        ("matmul_q4_k", BuildMatMulQ4K()),
        ("matmul_q5_k", BuildMatMulQ5K()),
        ("matmul_q6_k", BuildMatMulQ6K()),
        ("matmul_q8_0", BuildMatMulQ8_0()),
        ("matmul_q5_0", BuildMatMulQ5_0()),
        ("matmul_q4_0", BuildMatMulQ4_0()),
        ("matmul_bf16", BuildMatMulBF16()),
        ("matmul_f16", BuildMatMulF16()),
        ("matmul_f32", BuildMatMulF32()),
        ("rms_norm", BuildRmsNorm()),
        ("rope", BuildRoPE()),
        ("elem_op", BuildElemOp()),
        ("qwen35_split_qg", BuildQwen35SplitQg()),
        ("qwen35_gated_norm", BuildQwen35GatedNorm()),
        ("kv_store", BuildKvStore()),
        ("gqa_attn", BuildGqaAttn()),
        ("lfm2_shortconv", BuildLfm2ShortConv()),
        ("qwen35_conv1d", BuildQwen35Conv1D()),
        ("qwen35_gdn", BuildQwen35Gdn()),
        ("gemma4_ple_combine", BuildGemma4PleCombine()),
        ("gemma4_ple_mul", BuildGemma4PleMul()),
    ];

    private static string BuildMatMulQ4K() => Header + "\n" + MatMulPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
            uint t0  = gl_WorkGroupID.y * 4u;
            if (row >= pc.M || t0 >= pc.N) return;
            uint nTile = min(4u, pc.N - t0);
            uint lane = gl_LocalInvocationID.x;
            uint j    = lane >> 3u;           // 0..3 (which 64-weight group)
            uint off4 = lane & 7u;            // 0..7 (which vec4 inside the 32-weight half)
            uint k4Off = (j << 4u) + off4;    // vec4 offset within 256-weight superblock (64/4 = 16)

            // Why: 144-byte Q4_K superblocks are 16-byte aligned, so reading headers and 128-byte qs as uint32
            // yields single 128B-coalesced warp loads and eliminates the inner j=0..3 scalar byte-load loop.
            UIntBuf WU = UIntBuf(pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes));
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint k4Stride = pc.K >> 2u;
            uint x4_0 = t0 * k4Stride;
            uint nb = pc.K >> 8u;

            if (nTile == 1u) {
                float acc0 = 0.0;
                for (uint bi = 0u; bi < nb; bi++) {
                    uint boU = bi * 36u;
                    uint hd0 = WU.d[boU];
                    float d    = fp16(hd0 & 0xFFFFu);
                    float dmin = fp16(hd0 >> 16u);
                    uint sc0 = WU.d[boU + 1u];
                    uint sc1 = WU.d[boU + 2u];
                    uint sc2 = WU.d[boU + 3u];

                    float sLo, mLo, sHi, mHi;
                    if (j < 2u) {
                        uint sh0 = j * 16u;
                        uint sh1 = sh0 + 8u;
                        sLo = float((sc0 >> sh0) & 63u); mLo = float((sc1 >> sh0) & 63u);
                        sHi = float((sc0 >> sh1) & 63u); mHi = float((sc1 >> sh1) & 63u);
                    } else {
                        uint sh0 = (j - 2u) * 16u;
                        uint sh1 = sh0 + 8u;
                        uint b0 = (sc2 >> sh0) & 255u, b1 = (sc0 >> sh0) & 255u, b2 = (sc1 >> sh0) & 255u;
                        sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u));
                        mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                        uint c0 = (sc2 >> sh1) & 255u, c1 = (sc0 >> sh1) & 255u, c2 = (sc1 >> sh1) & 255u;
                        sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u));
                        mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                    }

                    uint q4 = WU.d[boU + 4u + lane];
                    vec4 qLo = vec4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u));
                    vec4 qHi = vec4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));

                    uint idxLo = (bi << 6u) + k4Off;
                    vec4 xl = XV.d[x4_0 + idxLo];
                    vec4 xh = XV.d[x4_0 + idxLo + 8u];
                    acc0 += (d * sLo) * dot(qLo, xl) - (dmin * mLo) * (xl.x + xl.y + xl.z + xl.w)
                          + (d * sHi) * dot(qHi, xh) - (dmin * mHi) * (xh.x + xh.y + xh.z + xh.w);
                }
                float s0 = subgroupAdd(acc0);
                if (lane == 0u) {
                    float b = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[row] : 0.0;
                    FloatBuf(pc.yAddr).d[t0 * pc.M + row] = s0 + b;
                }
                return;
            }

            uint x4_1 = x4_0 + k4Stride;
            uint x4_2 = x4_1 + k4Stride;
            uint x4_3 = x4_2 + k4Stride;
            float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            for (uint bi = 0u; bi < nb; bi++) {
                uint boU = bi * 36u;
                uint hd0 = WU.d[boU];
                float d    = fp16(hd0 & 0xFFFFu);
                float dmin = fp16(hd0 >> 16u);
                uint sc0 = WU.d[boU + 1u];
                uint sc1 = WU.d[boU + 2u];
                uint sc2 = WU.d[boU + 3u];

                float sLo, mLo, sHi, mHi;
                if (j < 2u) {
                    uint sh0 = j * 16u;
                    uint sh1 = sh0 + 8u;
                    sLo = float((sc0 >> sh0) & 63u); mLo = float((sc1 >> sh0) & 63u);
                    sHi = float((sc0 >> sh1) & 63u); mHi = float((sc1 >> sh1) & 63u);
                } else {
                    uint sh0 = (j - 2u) * 16u;
                    uint sh1 = sh0 + 8u;
                    uint b0 = (sc2 >> sh0) & 255u, b1 = (sc0 >> sh0) & 255u, b2 = (sc1 >> sh0) & 255u;
                    sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u));
                    mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                    uint c0 = (sc2 >> sh1) & 255u, c1 = (sc0 >> sh1) & 255u, c2 = (sc1 >> sh1) & 255u;
                    sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u));
                    mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                }

                uint q4 = WU.d[boU + 4u + lane];
                vec4 wLo = (d * sLo) * vec4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u)) - vec4(dmin * mLo);
                vec4 wHi = (d * sHi) * vec4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u)) - vec4(dmin * mHi);

                uint idxLo = (bi << 6u) + k4Off;
                acc0 += dot(wLo, XV.d[x4_0 + idxLo]) + dot(wHi, XV.d[x4_0 + idxLo + 8u]);
                if (nTile > 1u) acc1 += dot(wLo, XV.d[x4_1 + idxLo]) + dot(wHi, XV.d[x4_1 + idxLo + 8u]);
                if (nTile > 2u) acc2 += dot(wLo, XV.d[x4_2 + idxLo]) + dot(wHi, XV.d[x4_2 + idxLo + 8u]);
                if (nTile > 3u) acc3 += dot(wLo, XV.d[x4_3 + idxLo]) + dot(wHi, XV.d[x4_3 + idxLo + 8u]);
            }
        """ + MatMulWriteOut + "\n}";

    private static string BuildMatMulQ5K() => Header + "\n" + MatMulPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
            uint t0  = gl_WorkGroupID.y * 4u;
            if (row >= pc.M || t0 >= pc.N) return;
            uint nTile = min(4u, pc.N - t0);
            uint lane = gl_LocalInvocationID.x;
            uint j    = lane >> 3u;
            uint off4 = lane & 7u;
            uint k4Off = (j << 4u) + off4;
            uint shLo = j * 2u;
            uint shHi = shLo + 1u;

            UIntBuf WU = UIntBuf(pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes));
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint k4Stride = pc.K >> 2u;
            uint x4_0 = t0 * k4Stride;
            uint nb = pc.K >> 8u;

            if (nTile == 1u) {
                float acc0 = 0.0;
                for (uint bi = 0u; bi < nb; bi++) {
                    uint boU = bi * 44u;
                    uint hd0 = WU.d[boU];
                    float d    = fp16(hd0 & 0xFFFFu);
                    float dmin = fp16(hd0 >> 16u);
                    uint sc0 = WU.d[boU + 1u];
                    uint sc1 = WU.d[boU + 2u];
                    uint sc2 = WU.d[boU + 3u];

                    float sLo, mLo, sHi, mHi;
                    if (j < 2u) {
                        uint sh0 = j * 16u;
                        uint sh1 = sh0 + 8u;
                        sLo = float((sc0 >> sh0) & 63u); mLo = float((sc1 >> sh0) & 63u);
                        sHi = float((sc0 >> sh1) & 63u); mHi = float((sc1 >> sh1) & 63u);
                    } else {
                        uint sh0 = (j - 2u) * 16u;
                        uint sh1 = sh0 + 8u;
                        uint b0 = (sc2 >> sh0) & 255u, b1 = (sc0 >> sh0) & 255u, b2 = (sc1 >> sh0) & 255u;
                        sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u));
                        mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                        uint c0 = (sc2 >> sh1) & 255u, c1 = (sc0 >> sh1) & 255u, c2 = (sc1 >> sh1) & 255u;
                        sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u));
                        mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                    }

                    uint qh4 = WU.d[boU + 4u + off4];
                    uint q4  = WU.d[boU + 12u + lane];
                    vec4 qLo = vec4(
                        float((q4 & 15u) | (((qh4 >> shLo) & 1u) << 4u)),
                        float(((q4 >> 8u) & 15u) | (((qh4 >> (shLo + 8u)) & 1u) << 4u)),
                        float(((q4 >> 16u) & 15u) | (((qh4 >> (shLo + 16u)) & 1u) << 4u)),
                        float(((q4 >> 24u) & 15u) | (((qh4 >> (shLo + 24u)) & 1u) << 4u)));
                    vec4 qHi = vec4(
                        float(((q4 >> 4u) & 15u) | (((qh4 >> shHi) & 1u) << 4u)),
                        float(((q4 >> 12u) & 15u) | (((qh4 >> (shHi + 8u)) & 1u) << 4u)),
                        float(((q4 >> 20u) & 15u) | (((qh4 >> (shHi + 16u)) & 1u) << 4u)),
                        float(((q4 >> 28u) & 15u) | (((qh4 >> (shHi + 24u)) & 1u) << 4u)));

                    uint idxLo = (bi << 6u) + k4Off;
                    vec4 xl = XV.d[x4_0 + idxLo];
                    vec4 xh = XV.d[x4_0 + idxLo + 8u];
                    acc0 += (d * sLo) * dot(qLo, xl) - (dmin * mLo) * (xl.x + xl.y + xl.z + xl.w)
                          + (d * sHi) * dot(qHi, xh) - (dmin * mHi) * (xh.x + xh.y + xh.z + xh.w);
                }
                float s0 = subgroupAdd(acc0);
                if (lane == 0u) {
                    float b = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[row] : 0.0;
                    FloatBuf(pc.yAddr).d[t0 * pc.M + row] = s0 + b;
                }
                return;
            }

            uint x4_1 = x4_0 + k4Stride, x4_2 = x4_1 + k4Stride, x4_3 = x4_2 + k4Stride;
            float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            for (uint bi = 0u; bi < nb; bi++) {
                uint boU = bi * 44u;
                uint hd0 = WU.d[boU];
                float d    = fp16(hd0 & 0xFFFFu);
                float dmin = fp16(hd0 >> 16u);
                uint sc0 = WU.d[boU + 1u];
                uint sc1 = WU.d[boU + 2u];
                uint sc2 = WU.d[boU + 3u];

                float sLo, mLo, sHi, mHi;
                if (j < 2u) {
                    uint sh0 = j * 16u;
                    uint sh1 = sh0 + 8u;
                    sLo = float((sc0 >> sh0) & 63u); mLo = float((sc1 >> sh0) & 63u);
                    sHi = float((sc0 >> sh1) & 63u); mHi = float((sc1 >> sh1) & 63u);
                } else {
                    uint sh0 = (j - 2u) * 16u;
                    uint sh1 = sh0 + 8u;
                    uint b0 = (sc2 >> sh0) & 255u, b1 = (sc0 >> sh0) & 255u, b2 = (sc1 >> sh0) & 255u;
                    sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u));
                    mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                    uint c0 = (sc2 >> sh1) & 255u, c1 = (sc0 >> sh1) & 255u, c2 = (sc1 >> sh1) & 255u;
                    sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u));
                    mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                }

                uint qh4 = WU.d[boU + 4u + off4];
                uint q4  = WU.d[boU + 12u + lane];
                vec4 wLo = (d * sLo) * vec4(
                    float((q4 & 15u) | (((qh4 >> shLo) & 1u) << 4u)),
                    float(((q4 >> 8u) & 15u) | (((qh4 >> (shLo + 8u)) & 1u) << 4u)),
                    float(((q4 >> 16u) & 15u) | (((qh4 >> (shLo + 16u)) & 1u) << 4u)),
                    float(((q4 >> 24u) & 15u) | (((qh4 >> (shLo + 24u)) & 1u) << 4u))) - vec4(dmin * mLo);
                vec4 wHi = (d * sHi) * vec4(
                    float(((q4 >> 4u) & 15u) | (((qh4 >> shHi) & 1u) << 4u)),
                    float(((q4 >> 12u) & 15u) | (((qh4 >> (shHi + 8u)) & 1u) << 4u)),
                    float(((q4 >> 20u) & 15u) | (((qh4 >> (shHi + 16u)) & 1u) << 4u)),
                    float(((q4 >> 28u) & 15u) | (((qh4 >> (shHi + 24u)) & 1u) << 4u))) - vec4(dmin * mHi);

                uint idxLo = (bi << 6u) + k4Off;
                acc0 += dot(wLo, XV.d[x4_0 + idxLo]) + dot(wHi, XV.d[x4_0 + idxLo + 8u]);
                if (nTile > 1u) acc1 += dot(wLo, XV.d[x4_1 + idxLo]) + dot(wHi, XV.d[x4_1 + idxLo + 8u]);
                if (nTile > 2u) acc2 += dot(wLo, XV.d[x4_2 + idxLo]) + dot(wHi, XV.d[x4_2 + idxLo + 8u]);
                if (nTile > 3u) acc3 += dot(wLo, XV.d[x4_3 + idxLo]) + dot(wHi, XV.d[x4_3 + idxLo + 8u]);
            }
        """ + MatMulWriteOut + "\n}";

    private static string BuildMatMulQ6K() => Header + "\n" + MatMulPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
            uint t0  = gl_WorkGroupID.y * 4u;
            if (row >= pc.M || t0 >= pc.N) return;
            uint nTile = min(4u, pc.N - t0);
            uint lane = gl_LocalInvocationID.x;
            uint n = lane >> 4u;        // 0 or 1 (128-weight half)
            uint l = lane & 15u;        // 0..15 (vec2 pair inside 32-weight quarter)
            uint isHalf = l >> 3u;      // 0 or 1 (scale sub-half)
            uint k2Off = (n << 6u) + l; // vec2 offset within 256-weight superblock (128/2 = 64)

            // Why: 210-byte Q6_K superblocks are 2-byte aligned, so 16-bit loads + vec2 activation loads
            // eliminate the n=0..1 inner loop and halve global memory transactions on Gemma 4 / Qwen LM heads.
            uint64_t rowBase = pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes);
            U16Buf WU16 = U16Buf(rowBase);
            SByteBuf WS = SByteBuf(rowBase);
            Vec2Buf XV2 = Vec2Buf(pc.xAddr);
            uint k2Stride = pc.K >> 1u;
            uint x2_0 = t0 * k2Stride;
            uint nb = pc.K >> 8u;

            if (nTile == 1u) {
                float acc0 = 0.0;
                for (uint bi = 0u; bi < nb; bi++) {
                    uint bo16 = bi * 105u;
                    float d = fp16(uint(WU16.d[bo16 + 104u]));
                    uint ql0 = uint(WU16.d[bo16 + n * 32u + l]);
                    uint ql1 = uint(WU16.d[bo16 + n * 32u + 16u + l]);
                    uint qhv = uint(WU16.d[bo16 + 64u + n * 16u + l]);

                    uint scBase = bi * 210u + 192u + n * 8u + isHalf;
                    float ds0 = d * float(WS.d[scBase + 0u]);
                    float ds1 = d * float(WS.d[scBase + 2u]);
                    float ds2 = d * float(WS.d[scBase + 4u]);
                    float ds3 = d * float(WS.d[scBase + 6u]);

                    vec2 q1 = vec2(float(int((ql0 & 15u) | (((qhv >> 0u) & 3u) << 4u)) - 32), float(int(((ql0 >> 8u) & 15u) | (((qhv >> 8u) & 3u) << 4u)) - 32));
                    vec2 q2 = vec2(float(int((ql1 & 15u) | (((qhv >> 2u) & 3u) << 4u)) - 32), float(int(((ql1 >> 8u) & 15u) | (((qhv >> 10u) & 3u) << 4u)) - 32));
                    vec2 q3 = vec2(float(int(((ql0 >> 4u) & 15u) | (((qhv >> 4u) & 3u) << 4u)) - 32), float(int(((ql0 >> 12u) & 15u) | (((qhv >> 12u) & 3u) << 4u)) - 32));
                    vec2 q4 = vec2(float(int(((ql1 >> 4u) & 15u) | (((qhv >> 6u) & 3u) << 4u)) - 32), float(int(((ql1 >> 12u) & 15u) | (((qhv >> 14u) & 3u) << 4u)) - 32));

                    uint i2 = (bi << 7u) + k2Off;
                    acc0 += ds0 * dot(q1, XV2.d[x2_0 + i2])
                          + ds1 * dot(q2, XV2.d[x2_0 + i2 + 16u])
                          + ds2 * dot(q3, XV2.d[x2_0 + i2 + 32u])
                          + ds3 * dot(q4, XV2.d[x2_0 + i2 + 48u]);
                }
                float s0 = subgroupAdd(acc0);
                if (lane == 0u) {
                    float b = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[row] : 0.0;
                    FloatBuf(pc.yAddr).d[t0 * pc.M + row] = s0 + b;
                }
                return;
            }

            uint x2_1 = x2_0 + k2Stride, x2_2 = x2_1 + k2Stride, x2_3 = x2_2 + k2Stride;
            float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            for (uint bi = 0u; bi < nb; bi++) {
                uint bo16 = bi * 105u;
                float d = fp16(uint(WU16.d[bo16 + 104u]));
                uint ql0 = uint(WU16.d[bo16 + n * 32u + l]);
                uint ql1 = uint(WU16.d[bo16 + n * 32u + 16u + l]);
                uint qhv = uint(WU16.d[bo16 + 64u + n * 16u + l]);

                uint scBase = bi * 210u + 192u + n * 8u + isHalf;
                vec2 w0 = (d * float(WS.d[scBase + 0u])) * vec2(float(int((ql0 & 15u) | (((qhv >> 0u) & 3u) << 4u)) - 32), float(int(((ql0 >> 8u) & 15u) | (((qhv >> 8u) & 3u) << 4u)) - 32));
                vec2 w1 = (d * float(WS.d[scBase + 2u])) * vec2(float(int((ql1 & 15u) | (((qhv >> 2u) & 3u) << 4u)) - 32), float(int(((ql1 >> 8u) & 15u) | (((qhv >> 10u) & 3u) << 4u)) - 32));
                vec2 w2 = (d * float(WS.d[scBase + 4u])) * vec2(float(int(((ql0 >> 4u) & 15u) | (((qhv >> 4u) & 3u) << 4u)) - 32), float(int(((ql0 >> 12u) & 15u) | (((qhv >> 12u) & 3u) << 4u)) - 32));
                vec2 w3 = (d * float(WS.d[scBase + 6u])) * vec2(float(int(((ql1 >> 4u) & 15u) | (((qhv >> 6u) & 3u) << 4u)) - 32), float(int(((ql1 >> 12u) & 15u) | (((qhv >> 14u) & 3u) << 4u)) - 32));

                uint i2 = (bi << 7u) + k2Off;
                acc0 += dot(w0, XV2.d[x2_0 + i2]) + dot(w1, XV2.d[x2_0 + i2 + 16u]) + dot(w2, XV2.d[x2_0 + i2 + 32u]) + dot(w3, XV2.d[x2_0 + i2 + 48u]);
                if (nTile > 1u) acc1 += dot(w0, XV2.d[x2_1 + i2]) + dot(w1, XV2.d[x2_1 + i2 + 16u]) + dot(w2, XV2.d[x2_1 + i2 + 32u]) + dot(w3, XV2.d[x2_1 + i2 + 48u]);
                if (nTile > 2u) acc2 += dot(w0, XV2.d[x2_2 + i2]) + dot(w1, XV2.d[x2_2 + i2 + 16u]) + dot(w2, XV2.d[x2_2 + i2 + 32u]) + dot(w3, XV2.d[x2_2 + i2 + 48u]);
                if (nTile > 3u) acc3 += dot(w0, XV2.d[x2_3 + i2]) + dot(w1, XV2.d[x2_3 + i2 + 16u]) + dot(w2, XV2.d[x2_3 + i2 + 32u]) + dot(w3, XV2.d[x2_3 + i2 + 48u]);
            }
        """ + MatMulWriteOut + "\n}";

    private static string BuildMatMulQ8_0() => Header + "\n" + MatMulPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
            uint t0  = gl_WorkGroupID.y * 4u;
            if (row >= pc.M || t0 >= pc.N) return;
            uint nTile = min(4u, pc.N - t0);
            uint lane = gl_LocalInvocationID.x;

            uint64_t rowBase = pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes);
            U16Buf WU16 = U16Buf(rowBase);
            SByteBuf WS = SByteBuf(rowBase);
            FloatBuf X = FloatBuf(pc.xAddr);
            uint x0 = t0 * pc.K;
            uint nb = pc.K >> 5u;

            if (nTile == 1u) {
                float acc0 = 0.0;
                for (uint bi = 0u; bi < nb; bi++) {
                    float d = fp16(uint(WU16.d[bi * 17u]));
                    float w = d * float(WS.d[bi * 34u + 2u + lane]);
                    acc0 += w * X.d[x0 + (bi << 5u) + lane];
                }
                float s0 = subgroupAdd(acc0);
                if (lane == 0u) {
                    float b = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[row] : 0.0;
                    FloatBuf(pc.yAddr).d[t0 * pc.M + row] = s0 + b;
                }
                return;
            }

            uint x1 = x0 + pc.K, x2 = x1 + pc.K, x3 = x2 + pc.K;
            float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            for (uint bi = 0u; bi < nb; bi++) {
                float d = fp16(uint(WU16.d[bi * 17u]));
                float w = d * float(WS.d[bi * 34u + 2u + lane]);
                uint idx = (bi << 5u) + lane;
                acc0 += w * X.d[x0 + idx];
                if (nTile > 1u) acc1 += w * X.d[x1 + idx];
                if (nTile > 2u) acc2 += w * X.d[x2 + idx];
                if (nTile > 3u) acc3 += w * X.d[x3 + idx];
            }
        """ + MatMulWriteOut + "\n}";

    private static string BuildMatMulQ5_0() => Header + "\n" + MatMulPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
            uint t0  = gl_WorkGroupID.y * 4u;
            if (row >= pc.M || t0 >= pc.N) return;
            uint nTile = min(4u, pc.N - t0);
            uint lane = gl_LocalInvocationID.x;
            uint lo = lane & 15u;
            uint hi = lane >> 4u;

            uint64_t rowBase = pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes);
            U16Buf WU16 = U16Buf(rowBase);
            ByteBuf W = ByteBuf(rowBase);
            FloatBuf X = FloatBuf(pc.xAddr);
            uint x0 = t0 * pc.K;
            uint nb = pc.K >> 5u;

            if (nTile == 1u) {
                float acc0 = 0.0;
                for (uint bi = 0u; bi < nb; bi++) {
                    uint bo = bi * 22u;
                    float d = fp16(uint(WU16.d[bi * 11u]));
                    uint qhByte = uint(W.d[bo + 2u + (lane >> 3u)]);
                    uint hBit = ((qhByte >> (lane & 7u)) & 1u) << 4u;
                    uint qb = uint(W.d[bo + 6u + lo]);
                    uint nib = (hi == 0u) ? (qb & 15u) : (qb >> 4u);
                    float w = d * float(int(nib | hBit) - 16);
                    acc0 += w * X.d[x0 + (bi << 5u) + lane];
                }
                float s0 = subgroupAdd(acc0);
                if (lane == 0u) {
                    float b = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[row] : 0.0;
                    FloatBuf(pc.yAddr).d[t0 * pc.M + row] = s0 + b;
                }
                return;
            }

            uint x1 = x0 + pc.K, x2 = x1 + pc.K, x3 = x2 + pc.K;
            float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            for (uint bi = 0u; bi < nb; bi++) {
                uint bo = bi * 22u;
                float d = fp16(uint(WU16.d[bi * 11u]));
                uint qhByte = uint(W.d[bo + 2u + (lane >> 3u)]);
                uint hBit = ((qhByte >> (lane & 7u)) & 1u) << 4u;
                uint qb = uint(W.d[bo + 6u + lo]);
                uint nib = (hi == 0u) ? (qb & 15u) : (qb >> 4u);
                float w = d * float(int(nib | hBit) - 16);
                uint idx = (bi << 5u) + lane;
                acc0 += w * X.d[x0 + idx];
                if (nTile > 1u) acc1 += w * X.d[x1 + idx];
                if (nTile > 2u) acc2 += w * X.d[x2 + idx];
                if (nTile > 3u) acc3 += w * X.d[x3 + idx];
            }
        """ + MatMulWriteOut + "\n}";

    private static string BuildMatMulQ4_0() => Header + "\n" + MatMulPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
            uint t0  = gl_WorkGroupID.y * 4u;
            if (row >= pc.M || t0 >= pc.N) return;
            uint nTile = min(4u, pc.N - t0);
            uint lane = gl_LocalInvocationID.x;
            uint lo = lane & 15u;
            uint hi = lane >> 4u;

            uint64_t rowBase = pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes);
            U16Buf WU16 = U16Buf(rowBase);
            ByteBuf W = ByteBuf(rowBase);
            FloatBuf X = FloatBuf(pc.xAddr);
            uint x0 = t0 * pc.K;
            uint nb = pc.K >> 5u;

            if (nTile == 1u) {
                float acc0 = 0.0;
                for (uint bi = 0u; bi < nb; bi++) {
                    float d = fp16(uint(WU16.d[bi * 9u]));
                    uint qb = uint(W.d[bi * 18u + 2u + lo]);
                    uint nib = (hi == 0u) ? (qb & 15u) : (qb >> 4u);
                    float w = d * float(int(nib) - 8);
                    acc0 += w * X.d[x0 + (bi << 5u) + lane];
                }
                float s0 = subgroupAdd(acc0);
                if (lane == 0u) {
                    float b = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[row] : 0.0;
                    FloatBuf(pc.yAddr).d[t0 * pc.M + row] = s0 + b;
                }
                return;
            }

            uint x1 = x0 + pc.K, x2 = x1 + pc.K, x3 = x2 + pc.K;
            float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            for (uint bi = 0u; bi < nb; bi++) {
                float d = fp16(uint(WU16.d[bi * 9u]));
                uint qb = uint(W.d[bi * 18u + 2u + lo]);
                uint nib = (hi == 0u) ? (qb & 15u) : (qb >> 4u);
                float w = d * float(int(nib) - 8);
                uint idx = (bi << 5u) + lane;
                acc0 += w * X.d[x0 + idx];
                if (nTile > 1u) acc1 += w * X.d[x1 + idx];
                if (nTile > 2u) acc2 += w * X.d[x2 + idx];
                if (nTile > 3u) acc3 += w * X.d[x3 + idx];
            }
        """ + MatMulWriteOut + "\n}";

    private static string BuildMatMulBF16() => Header + "\n" + MatMulPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
            uint t0  = gl_WorkGroupID.y * 4u;
            if (row >= pc.M || t0 >= pc.N) return;
            uint nTile = min(4u, pc.N - t0);
            uint lane = gl_LocalInvocationID.x;

            U16Buf W = U16Buf(pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes));
            FloatBuf X = FloatBuf(pc.xAddr);
            uint x0 = t0 * pc.K, x1 = (t0 + 1u) * pc.K, x2 = (t0 + 2u) * pc.K, x3 = (t0 + 3u) * pc.K;

            float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            for (uint i = lane; i < pc.K; i += 32u) {
                float w = bf16(uint(W.d[i]));
                acc0 += w * X.d[x0 + i];
                if (nTile > 1u) acc1 += w * X.d[x1 + i];
                if (nTile > 2u) acc2 += w * X.d[x2 + i];
                if (nTile > 3u) acc3 += w * X.d[x3 + i];
            }
        """ + MatMulWriteOut + "\n}";

    private static string BuildMatMulF16() => Header + "\n" + MatMulPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
            uint t0  = gl_WorkGroupID.y * 4u;
            if (row >= pc.M || t0 >= pc.N) return;
            uint nTile = min(4u, pc.N - t0);
            uint lane = gl_LocalInvocationID.x;

            U16Buf W = U16Buf(pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes));
            FloatBuf X = FloatBuf(pc.xAddr);
            uint x0 = t0 * pc.K, x1 = (t0 + 1u) * pc.K, x2 = (t0 + 2u) * pc.K, x3 = (t0 + 3u) * pc.K;

            float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            for (uint i = lane; i < pc.K; i += 32u) {
                float w = fp16(uint(W.d[i]));
                acc0 += w * X.d[x0 + i];
                if (nTile > 1u) acc1 += w * X.d[x1 + i];
                if (nTile > 2u) acc2 += w * X.d[x2 + i];
                if (nTile > 3u) acc3 += w * X.d[x3 + i];
            }
        """ + MatMulWriteOut + "\n}";

    private static string BuildMatMulF32() => Header + "\n" + MatMulPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
            uint t0  = gl_WorkGroupID.y * 4u;
            if (row >= pc.M || t0 >= pc.N) return;
            uint nTile = min(4u, pc.N - t0);
            uint lane = gl_LocalInvocationID.x;

            FloatBuf W = FloatBuf(pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes));
            FloatBuf X = FloatBuf(pc.xAddr);
            uint x0 = t0 * pc.K, x1 = (t0 + 1u) * pc.K, x2 = (t0 + 2u) * pc.K, x3 = (t0 + 3u) * pc.K;

            float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            for (uint i = lane; i < pc.K; i += 32u) {
                float w = W.d[i];
                acc0 += w * X.d[x0 + i];
                if (nTile > 1u) acc1 += w * X.d[x1 + i];
                if (nTile > 2u) acc2 += w * X.d[x2 + i];
                if (nTile > 3u) acc3 += w * X.d[x3 + i];
            }
        """ + MatMulWriteOut + "\n}";

    private static string BuildRmsNorm() => Header + """

        layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t srcAddr;
            uint64_t wAddr;
            uint64_t dstAddr;
            uint n;
            uint rows;
            float eps;
            float extraScale;
        } pc;
        shared float sdata[128];

        void main() {
            uint row = gl_WorkGroupID.x;
            if (row >= pc.rows) return;
            uint tid = gl_LocalInvocationID.x;
            FloatBuf Src = FloatBuf(pc.srcAddr);
            FloatBuf Dst = FloatBuf(pc.dstAddr);
            uint base = row * pc.n;

            float ss = 0.0;
            for (uint i = tid; i < pc.n; i += 128u) {
                float v = Src.d[base + i];
                ss += v * v;
            }
            sdata[tid] = ss;
            barrier();
            for (uint s = 64u; s > 0u; s >>= 1u) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float inv = inversesqrt(sdata[0] / float(pc.n) + pc.eps) * pc.extraScale;
            if (pc.wAddr != 0ul) {
                FloatBuf W = FloatBuf(pc.wAddr);
                for (uint i = tid; i < pc.n; i += 128u)
                    Dst.d[base + i] = Src.d[base + i] * inv * W.d[i];
            } else {
                for (uint i = tid; i < pc.n; i += 128u)
                    Dst.d[base + i] = Src.d[base + i] * inv;
            }
        }
        """;

    private static string BuildRoPE() => Header + """

        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t dataAddr;
            uint64_t posAddr;
            uint64_t freqFactorsAddr;
            uint nHeads;
            uint headDim;
            uint rotDim;
            uint nTok;
            uint mode; // 0 = Normal, 1 = NeoX
            float freqBase;
        } pc;

        void main() {
            uint halfRot = pc.rotDim >> 1u;
            uint idx = gl_GlobalInvocationID.x;
            uint totalPairs = pc.nTok * pc.nHeads * halfRot;
            if (idx >= totalPairs) return;

            uint i = idx % halfRot;
            uint rem = idx / halfRot;
            uint h = rem % pc.nHeads;
            uint t = rem / pc.nHeads;

            float pos = float(IntBuf(pc.posAddr).d[t]);
            float invFreq = pow(pc.freqBase, -2.0 * float(i) / float(pc.rotDim));
            if (pc.freqFactorsAddr != 0ul)
                invFreq /= FloatBuf(pc.freqFactorsAddr).d[i];
            float angle = pos * invFreq;
            float c = cos(angle);
            float s = sin(angle);

            FloatBuf D = FloatBuf(pc.dataAddr);
            uint base = (t * pc.nHeads + h) * pc.headDim;
            uint p0 = (pc.mode == 0u) ? (base + 2u * i) : (base + i);
            uint p1 = (pc.mode == 0u) ? (base + 2u * i + 1u) : (base + i + halfRot);
            float x0 = D.d[p0];
            float x1 = D.d[p1];
            D.d[p0] = x0 * c - x1 * s;
            D.d[p1] = x0 * s + x1 * c;
        }
        """;

    private static string BuildElemOp() => Header + """

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t aAddr;
            uint64_t bAddr;
            uint64_t dstAddr;
            uint n;
            uint mode; // 0=SwiGLU, 1=GeGLU, 2=Add, 3=Mul, 4=Scale, 5=MulSigmoid, 6=GeluInPlace, 7=Softcap, 8=ScaleByBuf0
            float scalar;
        } pc;

        void main() {
            uint i = gl_GlobalInvocationID.x;
            if (i >= pc.n) return;
            FloatBuf A = FloatBuf(pc.aAddr);
            FloatBuf D = FloatBuf(pc.dstAddr);
            float a = A.d[i];
            if (pc.mode == 0u) {
                D.d[i] = silu(a) * FloatBuf(pc.bAddr).d[i];
            } else if (pc.mode == 1u) {
                D.d[i] = gelu_tanh(a) * FloatBuf(pc.bAddr).d[i];
            } else if (pc.mode == 2u) {
                D.d[i] = a + FloatBuf(pc.bAddr).d[i];
            } else if (pc.mode == 3u) {
                D.d[i] = a * FloatBuf(pc.bAddr).d[i];
            } else if (pc.mode == 4u) {
                D.d[i] = a * pc.scalar;
            } else if (pc.mode == 5u) {
                D.d[i] = a * sigmoid(FloatBuf(pc.bAddr).d[i]);
            } else if (pc.mode == 6u) {
                D.d[i] = gelu_tanh(a);
            } else if (pc.mode == 7u) {
                D.d[i] = pc.scalar * tanh(a / pc.scalar);
            } else if (pc.mode == 8u) {
                D.d[i] = a * FloatBuf(pc.bAddr).d[0];
            }
        }
        """;

    private static string BuildQwen35SplitQg() => Header + """

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t srcAddr;
            uint64_t qAddr;
            uint64_t gateAddr;
            uint nHeads;
            uint headDim;
            uint nTok;
        } pc;

        void main() {
            uint qDim = pc.nHeads * pc.headDim;
            uint idx = gl_GlobalInvocationID.x;
            if (idx >= pc.nTok * qDim) return;
            uint t = idx / qDim;
            uint rem = idx - t * qDim;
            uint h = rem / pc.headDim;
            uint d = rem - h * pc.headDim;
            FloatBuf Src = FloatBuf(pc.srcAddr);
            uint srcBase = t * (2u * qDim) + (2u * h) * pc.headDim + d;
            FloatBuf(pc.qAddr).d[idx] = Src.d[srcBase];
            FloatBuf(pc.gateAddr).d[idx] = Src.d[srcBase + pc.headDim];
        }
        """;

    private static string BuildQwen35GatedNorm() => Header + """

        layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t xAddr;
            uint64_t wAddr;
            uint64_t zAddr;
            uint headDim;
            uint totalHeads;
            float eps;
        } pc;
        shared float sdata[128];

        void main() {
            uint row = gl_WorkGroupID.x;
            if (row >= pc.totalHeads) return;
            uint tid = gl_LocalInvocationID.x;
            FloatBuf X = FloatBuf(pc.xAddr);
            FloatBuf W = FloatBuf(pc.wAddr);
            FloatBuf Z = FloatBuf(pc.zAddr);
            uint base = row * pc.headDim;

            float ss = 0.0;
            for (uint i = tid; i < pc.headDim; i += 128u) {
                float v = X.d[base + i];
                ss += v * v;
            }
            sdata[tid] = ss;
            barrier();
            for (uint s = 64u; s > 0u; s >>= 1u) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float inv = inversesqrt(sdata[0] / float(pc.headDim) + pc.eps);
            for (uint i = tid; i < pc.headDim; i += 128u)
                X.d[base + i] = X.d[base + i] * inv * W.d[i] * silu(Z.d[base + i]);
        }
        """;

    private static string BuildKvStore() => Header + """

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t kSrcAddr;
            uint64_t vSrcAddr;
            uint64_t kDstTableAddr; // array of uint64_t base addr per token (or single base if batchedMode==0)
            uint64_t vDstTableAddr;
            uint64_t posAddr;
            uint kvDim;
            uint nTok;
            uint tableMode; // 0 = direct addr, 1 = per-token addr table
        } pc;

        void main() {
            uint idx = gl_GlobalInvocationID.x;
            if (idx >= pc.nTok * pc.kvDim) return;
            uint t = idx / pc.kvDim;
            uint d = idx - t * pc.kvDim;
            uint pos = uint(IntBuf(pc.posAddr).d[t]);
            uint64_t kBase = (pc.tableMode != 0u) ? U64Buf(pc.kDstTableAddr).d[t] : pc.kDstTableAddr;
            uint64_t vBase = (pc.tableMode != 0u) ? U64Buf(pc.vDstTableAddr).d[t] : pc.vDstTableAddr;
            uint dstIdx = pos * pc.kvDim + d;
            FloatBuf(kBase).d[dstIdx] = FloatBuf(pc.kSrcAddr).d[idx];
            FloatBuf(vBase).d[dstIdx] = FloatBuf(pc.vSrcAddr).d[idx];
        }
        """;

    // Online FlashAttention-style GQA+SWA kernel: 1 WG of 128 threads per (token, head).
    // Why: scalar registers q0..q3/o0..o3 avoid local-memory spilling while subgroupAdd + 4-warp shared merge cuts
    // workgroup barriers from 9 to 2 per KV token.
    private static string BuildGqaAttn() => Header + """

        layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t qAddr;
            uint64_t kCacheAddr;
            uint64_t vCacheAddr;
            uint64_t outAddr;
            uint64_t posAddr;
            uint nHeads;
            uint nKvHeads;
            uint headDim;
            uint nTok;
            uint swaWindow;
            uint tableMode; // 0 = direct K/V cache addr, 1 = per-token K/V cache addr table
            float scale;
        } pc;

        shared float sWarp[4];

        void main() {
            uint h = gl_WorkGroupID.x;
            uint t = gl_WorkGroupID.y;
            if (h >= pc.nHeads || t >= pc.nTok) return;

            uint tid = gl_LocalInvocationID.x;
            uint pos = uint(IntBuf(pc.posAddr).d[t]);
            uint startPos = (pc.swaWindow > 0u && pos + 1u > pc.swaWindow) ? (pos + 1u - pc.swaWindow) : 0u;
            uint endPos = pos + 1u;

            uint kvh = h / (pc.nHeads / pc.nKvHeads);
            uint kvStride = pc.nKvHeads * pc.headDim;
            uint kvHeadOff = kvh * pc.headDim;
            uint qBase = (t * pc.nHeads + h) * pc.headDim;

            FloatBuf Q = FloatBuf(pc.qAddr);
            FloatBuf Out = FloatBuf(pc.outAddr);
            uint64_t kAddr = (pc.tableMode != 0u) ? U64Buf(pc.kCacheAddr).d[t] : pc.kCacheAddr;
            uint64_t vAddr = (pc.tableMode != 0u) ? U64Buf(pc.vCacheAddr).d[t] : pc.vCacheAddr;
            FloatBuf KC = FloatBuf(kAddr);
            FloatBuf VC = FloatBuf(vAddr);

            // Cache Q slice in scalar registers (headDim <= 512 => at most 4 floats per thread, zero local spill).
            float q0 = (tid        < pc.headDim) ? Q.d[qBase + tid       ] : 0.0;
            float q1 = (tid + 128u < pc.headDim) ? Q.d[qBase + tid + 128u] : 0.0;
            float q2 = (tid + 256u < pc.headDim) ? Q.d[qBase + tid + 256u] : 0.0;
            float q3 = (tid + 384u < pc.headDim) ? Q.d[qBase + tid + 384u] : 0.0;

            float o0 = 0.0, o1 = 0.0, o2 = 0.0, o3 = 0.0;
            float maxScore = -3.402823466e+38;
            float sumExp = 0.0;

            for (uint kp = startPos; kp < endPos; kp++) {
                uint kvBase = kp * kvStride + kvHeadOff;
                float part = 0.0;
                if (tid        < pc.headDim) part += q0 * KC.d[kvBase + tid       ];
                if (tid + 128u < pc.headDim) part += q1 * KC.d[kvBase + tid + 128u];
                if (tid + 256u < pc.headDim) part += q2 * KC.d[kvBase + tid + 256u];
                if (tid + 384u < pc.headDim) part += q3 * KC.d[kvBase + tid + 384u];

                float wSum = subgroupAdd(part);
                if ((tid & 31u) == 0u) sWarp[tid >> 5u] = wSum;
                barrier();
                float score = (sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) * pc.scale;
                barrier();

                float w;
                if (score > maxScore) {
                    float rescale = (maxScore < -1e30) ? 0.0 : exp(maxScore - score);
                    o0 *= rescale; o1 *= rescale; o2 *= rescale; o3 *= rescale;
                    sumExp = sumExp * rescale + 1.0;
                    maxScore = score;
                    w = 1.0;
                } else {
                    w = exp(score - maxScore);
                    sumExp += w;
                }

                if (tid        < pc.headDim) o0 += w * VC.d[kvBase + tid       ];
                if (tid + 128u < pc.headDim) o1 += w * VC.d[kvBase + tid + 128u];
                if (tid + 256u < pc.headDim) o2 += w * VC.d[kvBase + tid + 256u];
                if (tid + 384u < pc.headDim) o3 += w * VC.d[kvBase + tid + 384u];
            }

            float invSum = (sumExp > 0.0) ? (1.0 / sumExp) : 0.0;
            if (tid        < pc.headDim) Out.d[qBase + tid       ] = o0 * invSum;
            if (tid + 128u < pc.headDim) Out.d[qBase + tid + 128u] = o1 * invSum;
            if (tid + 256u < pc.headDim) Out.d[qBase + tid + 256u] = o2 * invSum;
            if (tid + 384u < pc.headDim) Out.d[qBase + tid + 384u] = o3 * invSum;
        }
        """;

    private static string BuildLfm2ShortConv() => Header + """

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t bcxAddr;
            uint64_t convStateAddr;
            uint64_t convWAddr;
            uint64_t outAddr;
            uint embd;
            uint kernelSize;
            uint nTok;
            uint tableMode; // 0 = single seq nTok tokens, 1 = nTok independent seqs (1 tok each)
        } pc;

        void main() {
            uint c = gl_GlobalInvocationID.x;
            if (c >= pc.embd) return;
            FloatBuf BCX = FloatBuf(pc.bcxAddr);
            FloatBuf W = FloatBuf(pc.convWAddr);
            FloatBuf Out = FloatBuf(pc.outAddr);
            uint histLen = pc.kernelSize - 1u;
            uint wBase = c * pc.kernelSize;

            if (pc.tableMode == 0u) {
                FloatBuf St = FloatBuf(pc.convStateAddr);
                uint stBase = c * histLen;
                for (uint t = 0u; t < pc.nTok; t++) {
                    uint bcxBase = t * 3u * pc.embd;
                    float b = BCX.d[bcxBase + c];
                    float gateC = BCX.d[bcxBase + pc.embd + c];
                    float x = BCX.d[bcxBase + 2u * pc.embd + c];
                    float bx = b * x;

                    float acc = 0.0;
                    for (uint k = 0u; k < histLen; k++) acc += St.d[stBase + k] * W.d[wBase + k];
                    acc += bx * W.d[wBase + histLen];
                    for (uint k = 0u; k + 1u < histLen; k++) St.d[stBase + k] = St.d[stBase + k + 1u];
                    if (histLen > 0u) St.d[stBase + histLen - 1u] = bx;

                    Out.d[t * pc.embd + c] = acc * gateC;
                }
            } else {
                uint t = gl_WorkGroupID.y;
                if (t >= pc.nTok) return;
                FloatBuf St = FloatBuf(U64Buf(pc.convStateAddr).d[t]);
                uint stBase = c * histLen;
                uint bcxBase = t * 3u * pc.embd;
                float b = BCX.d[bcxBase + c];
                float gateC = BCX.d[bcxBase + pc.embd + c];
                float x = BCX.d[bcxBase + 2u * pc.embd + c];
                float bx = b * x;
                float acc = 0.0;
                for (uint k = 0u; k < histLen; k++) acc += St.d[stBase + k] * W.d[wBase + k];
                acc += bx * W.d[wBase + histLen];
                for (uint k = 0u; k + 1u < histLen; k++) St.d[stBase + k] = St.d[stBase + k + 1u];
                if (histLen > 0u) St.d[stBase + histLen - 1u] = bx;
                Out.d[t * pc.embd + c] = acc * gateC;
            }
        }
        """;

    private static string BuildQwen35Conv1D() => Header + """

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t qkvAddr;
            uint64_t convStateAddr;
            uint64_t convWAddr;
            uint64_t outAddr;
            uint channels;
            uint kernelSize;
            uint nTok;
            uint tableMode; // 0 = single seq nTok tokens, 1 = nTok independent seqs
        } pc;

        void main() {
            uint c = gl_GlobalInvocationID.x;
            if (c >= pc.channels) return;
            FloatBuf Inp = FloatBuf(pc.qkvAddr);
            FloatBuf W = FloatBuf(pc.convWAddr);
            FloatBuf Out = FloatBuf(pc.outAddr);
            uint histLen = pc.kernelSize - 1u;
            uint wBase = c * pc.kernelSize;

            if (pc.tableMode == 0u) {
                FloatBuf St = FloatBuf(pc.convStateAddr);
                uint stBase = c * histLen;
                for (uint t = 0u; t < pc.nTok; t++) {
                    float cur = Inp.d[t * pc.channels + c];
                    float acc = 0.0;
                    for (uint k = 0u; k < histLen; k++) acc += St.d[stBase + k] * W.d[wBase + k];
                    acc += cur * W.d[wBase + histLen];
                    for (uint k = 0u; k + 1u < histLen; k++) St.d[stBase + k] = St.d[stBase + k + 1u];
                    if (histLen > 0u) St.d[stBase + histLen - 1u] = cur;
                    Out.d[t * pc.channels + c] = silu(acc);
                }
            } else {
                uint t = gl_WorkGroupID.y;
                if (t >= pc.nTok) return;
                FloatBuf St = FloatBuf(U64Buf(pc.convStateAddr).d[t]);
                uint stBase = c * histLen;
                float cur = Inp.d[t * pc.channels + c];
                float acc = 0.0;
                for (uint k = 0u; k < histLen; k++) acc += St.d[stBase + k] * W.d[wBase + k];
                acc += cur * W.d[wBase + histLen];
                for (uint k = 0u; k + 1u < histLen; k++) St.d[stBase + k] = St.d[stBase + k + 1u];
                if (histLen > 0u) St.d[stBase + histLen - 1u] = cur;
                Out.d[t * pc.channels + c] = silu(acc);
            }
        }
        """;

    // Fused Qwen3.5 Gated DeltaNet + Q/K L2Norm: 1 WG of 128 threads per (seq, V-head).
    // State is stored in coalesced [S_v, S_v] layout: thread j owns column/val j across all i = 0..S_v-1!
    private static string BuildQwen35Gdn() => Header + """

        layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t convOutAddr;
            uint64_t alphaAddr;
            uint64_t betaAddr;
            uint64_t ssmAAddr;
            uint64_t dtBiasAddr;
            uint64_t ssmStateAddr;
            uint64_t outAddr;
            uint nKHeads;
            uint nVHeads;
            uint headDim;
            uint nTok;
            uint tableMode; // 0 = single seq nTok tokens, 1 = nTok independent seqs
            float eps;
        } pc;

        shared float qS[128];
        shared float kS[128];
        shared float redQ[128];
        shared float redK[128];

        void main() {
            uint hv = gl_WorkGroupID.x;
            uint seqIdx = gl_WorkGroupID.y;
            if (hv >= pc.nVHeads) return;
            uint j = gl_LocalInvocationID.x;
            if (j >= pc.headDim) return;

            uint hk = hv % pc.nKHeads;
            uint keyDim = pc.nKHeads * pc.headDim;
            uint valDim = pc.nVHeads * pc.headDim;
            uint convDim = keyDim * 2u + valDim;
            float invSqrtD = inversesqrt(float(pc.headDim));
            float ssmAVal = FloatBuf(pc.ssmAAddr).d[hv];
            float dtBiasVal = FloatBuf(pc.dtBiasAddr).d[hv];

            FloatBuf ConvOut = FloatBuf(pc.convOutAddr);
            FloatBuf Alpha = FloatBuf(pc.alphaAddr);
            FloatBuf Beta = FloatBuf(pc.betaAddr);
            FloatBuf Out = FloatBuf(pc.outAddr);

            uint64_t stAddr = (pc.tableMode != 0u) ? U64Buf(pc.ssmStateAddr).d[seqIdx] : pc.ssmStateAddr;
            FloatBuf State = FloatBuf(stAddr);
            uint stBase = hv * pc.headDim * pc.headDim;

            uint tStart = (pc.tableMode != 0u) ? seqIdx : 0u;
            uint tEnd   = (pc.tableMode != 0u) ? (seqIdx + 1u) : pc.nTok;

            for (uint t = tStart; t < tEnd; t++) {
                uint cBase = t * convDim;
                float qv = ConvOut.d[cBase + hk * pc.headDim + j];
                float kv = ConvOut.d[cBase + keyDim + hk * pc.headDim + j];
                float vv = ConvOut.d[cBase + 2u * keyDim + hv * pc.headDim + j];

                // L2 normalize Q and K per head.
                redQ[j] = qv * qv;
                redK[j] = kv * kv;
                barrier();
                for (uint s = 64u; s > 0u; s >>= 1u) {
                    if (j < s) {
                        redQ[j] += redQ[j + s];
                        redK[j] += redK[j + s];
                    }
                    barrier();
                }
                qS[j] = qv * inversesqrt(redQ[0] + pc.eps);
                kS[j] = kv * inversesqrt(redK[0] + pc.eps);
                barrier();

                float decay = exp(ssmAVal * softplus(Alpha.d[t * pc.nVHeads + hv] + dtBiasVal));
                float betaVal = sigmoid(Beta.d[t * pc.nVHeads + hv]);

                float pred = 0.0;
                for (uint i = 0u; i < pc.headDim; i++) {
                    float s = State.d[stBase + i * pc.headDim + j] * decay;
                    State.d[stBase + i * pc.headDim + j] = s;
                    pred += s * kS[i];
                }
                float deltaJ = (vv - pred) * betaVal;

                float outJ = 0.0;
                for (uint i = 0u; i < pc.headDim; i++) {
                    float s = State.d[stBase + i * pc.headDim + j] + deltaJ * kS[i];
                    State.d[stBase + i * pc.headDim + j] = s;
                    outJ += s * qS[i];
                }
                Out.d[t * valDim + hv * pc.headDim + j] = outJ * invSqrtD;
                barrier();
            }
        }
        """;

    // Gemma 4 PLE combine: RMSNorm(pleProj[t, il], projNormW, projEps) * invSqrt2 + pleTok[t, il]
    private static string BuildGemma4PleCombine() => Header + """

        layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t pleProjAddr;
            uint64_t pleTokAddr;
            uint64_t projNormWAddr;
            uint pleDim;
            uint totalRows; // nTok * nLayers
            float projEps;
            float invSqrt2;
        } pc;
        shared float sdata[128];

        void main() {
            uint row = gl_WorkGroupID.x;
            if (row >= pc.totalRows) return;
            uint tid = gl_LocalInvocationID.x;
            FloatBuf P = FloatBuf(pc.pleProjAddr);
            FloatBuf T = FloatBuf(pc.pleTokAddr);
            FloatBuf W = FloatBuf(pc.projNormWAddr);
            uint base = row * pc.pleDim;

            float ss = 0.0;
            for (uint i = tid; i < pc.pleDim; i += 128u) {
                float v = P.d[base + i];
                ss += v * v;
            }
            sdata[tid] = ss;
            barrier();
            for (uint s = 64u; s > 0u; s >>= 1u) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float inv = inversesqrt(sdata[0] / float(pc.pleDim) + pc.projEps) * pc.invSqrt2;
            for (uint i = tid; i < pc.pleDim; i += 128u)
                P.d[base + i] = P.d[base + i] * inv * W.d[i] + T.d[base + i];
        }
        """;

    // Gemma 4 fused PLE gate activation + strided layer multiply: pleGate[t, d] = gelu_tanh(pleGate[t, d]) * pleAll[(t * nLayers + il), d]
    private static string BuildGemma4PleMul() => Header + """

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t pleGateAddr;
            uint64_t pleAllAddr;
            uint pleDim;
            uint nLayers;
            uint layerIdx;
            uint nTok;
        } pc;

        void main() {
            uint idx = gl_GlobalInvocationID.x;
            uint total = pc.nTok * pc.pleDim;
            if (idx >= total) return;
            uint t = idx / pc.pleDim;
            uint d = idx - t * pc.pleDim;
            FloatBuf G = FloatBuf(pc.pleGateAddr);
            FloatBuf P = FloatBuf(pc.pleAllAddr);
            G.d[idx] = gelu_tanh(G.d[idx]) * P.d[(t * pc.nLayers + pc.layerIdx) * pc.pleDim + d];
        }
        """;
}
