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
        layout(buffer_reference, std430, buffer_reference_align = 8) buffer Vec2Buf { vec2 d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 16) buffer Vec4Buf { vec4 d[]; };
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

    // Common 2-row-per-WG, 4-token-tiled MatMul wrapper: local_size_x = 32 (1 warp/row), local_size_y = 2 (2 rows/WG -> 2x SM occupancy on RTX 4090).
    private const string MatMulPc = """
        layout(local_size_x = 32, local_size_y = 2, local_size_z = 1) in;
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

    // Fused Gate+Up+Activation wrapper (2 rows/WG, 1 token per WG.y -> reads X once & eliminates 2 dispatches + 1 barrier).
    private const string GateUpPc = """
        layout(local_size_x = 32, local_size_y = 2, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t wGateAddr;
            uint64_t wUpAddr;
            uint64_t xAddr;
            uint64_t yAddr;
            uint K;
            uint M;
            uint N;
            uint rowBytes;
            uint actMode; // 0 = SwiGLU, 1 = GeGLU
        } pc;
        """;

    // Shared-memory 32x32x32 tiled prefill GEMM wrapper: 8x8 threads (2 warps), 4x4 register tile/thread, bank-conflict-free sA/sB[32][33].
    private const string Tile32Pc = """
        layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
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
        shared float sA[32][33];
        shared float sB[32][33];
        """;

    private const string Tile32LoadBAndCompute = """
                // Load 32x32 X tile (4 coalesced vec4 loads per thread across 64 threads) transposed into sB[k][n].
                for (uint r = 0u; r < 4u; r++) {
                    uint nLoc = subM + r * 8u;
                    uint tGlob = t0 + nLoc;
                    vec4 xv = (tGlob < pc.N) ? XV.d[tGlob * k4Stride + (kBase >> 2u) + off4] : vec4(0.0);
                    sB[off4 * 4u + 0u][nLoc] = xv.x;
                    sB[off4 * 4u + 1u][nLoc] = xv.y;
                    sB[off4 * 4u + 2u][nLoc] = xv.z;
                    sB[off4 * 4u + 3u][nLoc] = xv.w;
                }
                barrier();
                for (uint k = 0u; k < 32u; k++) {
                    float a0 = sA[k][ty], a1 = sA[k][ty + 8u], a2 = sA[k][ty + 16u], a3 = sA[k][ty + 24u];
                    float b0 = sB[k][tx], b1 = sB[k][tx + 8u], b2 = sB[k][tx + 16u], b3 = sB[k][tx + 24u];
                    c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
                    c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
                    c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3;
                    c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3;
                }
                barrier();
        """;

    private const string Tile32WriteOut = """
            FloatBuf Y = FloatBuf(pc.yAddr);
            uint r0 = m0 + ty, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
            uint c0 = t0 + tx, c1 = c0 + 8u, c2 = c0 + 16u, c3 = c0 + 24u;
            float b0 = (pc.biasAddr != 0ul && r0 < pc.M) ? FloatBuf(pc.biasAddr).d[r0] : 0.0;
            float b1 = (pc.biasAddr != 0ul && r1 < pc.M) ? FloatBuf(pc.biasAddr).d[r1] : 0.0;
            float b2 = (pc.biasAddr != 0ul && r2 < pc.M) ? FloatBuf(pc.biasAddr).d[r2] : 0.0;
            float b3 = (pc.biasAddr != 0ul && r3 < pc.M) ? FloatBuf(pc.biasAddr).d[r3] : 0.0;
            if (r0 < pc.M) {
                if (c0 < pc.N) Y.d[c0 * pc.M + r0] = c00 + b0;
                if (c1 < pc.N) Y.d[c1 * pc.M + r0] = c01 + b0;
                if (c2 < pc.N) Y.d[c2 * pc.M + r0] = c02 + b0;
                if (c3 < pc.N) Y.d[c3 * pc.M + r0] = c03 + b0;
            }
            if (r1 < pc.M) {
                if (c0 < pc.N) Y.d[c0 * pc.M + r1] = c10 + b1;
                if (c1 < pc.N) Y.d[c1 * pc.M + r1] = c11 + b1;
                if (c2 < pc.N) Y.d[c2 * pc.M + r1] = c12 + b1;
                if (c3 < pc.N) Y.d[c3 * pc.M + r1] = c13 + b1;
            }
            if (r2 < pc.M) {
                if (c0 < pc.N) Y.d[c0 * pc.M + r2] = c20 + b2;
                if (c1 < pc.N) Y.d[c1 * pc.M + r2] = c21 + b2;
                if (c2 < pc.N) Y.d[c2 * pc.M + r2] = c22 + b2;
                if (c3 < pc.N) Y.d[c3 * pc.M + r2] = c23 + b2;
            }
            if (r3 < pc.M) {
                if (c0 < pc.N) Y.d[c0 * pc.M + r3] = c30 + b3;
                if (c1 < pc.N) Y.d[c1 * pc.M + r3] = c31 + b3;
                if (c2 < pc.N) Y.d[c2 * pc.M + r3] = c32 + b3;
                if (c3 < pc.N) Y.d[c3 * pc.M + r3] = c33 + b3;
            }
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
        ("matmul_gate_up_q4_k", BuildMatMulGateUpQ4K()),
        ("matmul_gate_up_q6_k", BuildMatMulGateUpQ6K()),
        ("matmul_gate_up_q5_0", BuildMatMulGateUpQ5_0()),
        ("matmul_gate_up_q8_0", BuildMatMulGateUpQ8_0()),
        ("matmul_split4_q4_k", BuildMatMulSplit4Q4K()),
        ("matmul_split4_q6_k", BuildMatMulSplit4Q6K()),
        ("matmul_split2_q5_0", BuildMatMulSplit2Q5_0()),
        ("matmul_split2_q8_0", BuildMatMulSplit2Q8_0()),
        ("matmul_gate_up_split2_q5_0", BuildMatMulGateUpSplit2Q5_0()),
        ("matmul_gate_up_split4_q4_k", BuildMatMulGateUpSplit4Q4K()),
        ("matmul_tile32_q4_k", BuildMatMulTile32Q4K()),
        ("matmul_tile32_q6_k", BuildMatMulTile32Q6K()),
        ("matmul_tile32_q5_0", BuildMatMulTile32Q5_0()),
        ("matmul_tile32_q8_0", BuildMatMulTile32Q8_0()),
        ("matmul_tile32_q4_0", BuildMatMulTile32Q4_0()),
        ("rms_norm", BuildRmsNorm()),
        ("add_rms_norm", BuildAddRmsNorm()),
        ("qk_norm_rope_kv_store", BuildQkNormRopeKvStore()),
        ("qk_norm_rope_kv_store_1w", BuildQkNormRopeKvStore1W()),
        ("rope", BuildRoPE()),
        ("elem_op", BuildElemOp()),
        ("qwen35_split_qg", BuildQwen35SplitQg()),
        ("qwen35_gated_norm", BuildQwen35GatedNorm()),
        ("kv_store", BuildKvStore()),
        ("gqa_attn", BuildGqaAttn()),
        ("gqa_attn_decode", BuildGqaAttnDecode()),
        ("gqa_attn_prefill", BuildGqaAttnPrefill()),
        ("embed_lookup", BuildEmbedLookup()),
        ("lfm2_shortconv", BuildLfm2ShortConv()),
        ("qwen35_conv1d", BuildQwen35Conv1D()),
        ("qwen35_gdn", BuildQwen35Gdn()),
        ("qwen35_gdn_128", BuildQwen35Gdn128()),
        ("gemma4_ple_combine", BuildGemma4PleCombine()),
        ("gemma4_ple_mul", BuildGemma4PleMul()),
    ];

    /// <summary>Optional SPIR-V 1.6 Tensor Core (VK_KHR_cooperative_matrix 16x16x16 FP16->FP32) prefill GEMM shaders.</summary>
    public static IReadOnlyList<(string Name, string Source)> GetCooperativeMatrixShaders() =>
    [
        ("matmul_coop32_q4_k", BuildMatMulCoop32Q4K()),
        ("matmul_coop32_q6_k", BuildMatMulCoop32Q6K()),
        ("matmul_coop32_q5_0", BuildMatMulCoop32Q5_0()),
        ("matmul_coop32_q8_0", BuildMatMulCoop32Q8_0()),
        ("matmul_coop32_q4_0", BuildMatMulCoop32Q4_0()),
        ("matmul_coop16_q4_k", BuildMatMulCoop16Q4K()),
        ("matmul_coop16_q5_0", BuildMatMulCoop16Q5_0()),
        ("matmul_coop16x32_q4_k", BuildMatMulCoop16x32Q4K()),
        ("matmul_coop16x32_q6_k", BuildMatMulCoop16x32Q6K()),
        ("matmul_coop16x32_q5_0", BuildMatMulCoop16x32Q5_0()),
        ("matmul_coop32_gate_up_q4_k", BuildMatMulCoop32GateUpQ4K()),
        ("matmul_coop32_gate_up_q5_0", BuildMatMulCoop32GateUpQ5_0()),
    ];

    private static string BuildMatMulQ4K() => Header + "\n" + MatMulPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 2u + gl_LocalInvocationID.y;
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
            uint row = gl_WorkGroupID.x * 2u + gl_LocalInvocationID.y;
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
            uint row = gl_WorkGroupID.x * 2u + gl_LocalInvocationID.y;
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
            uint row = gl_WorkGroupID.x * 2u + gl_LocalInvocationID.y;
            uint t0  = gl_WorkGroupID.y * 4u;
            if (row >= pc.M || t0 >= pc.N) return;
            uint nTile = min(4u, pc.N - t0);
            uint lane = gl_LocalInvocationID.x;
            uint subB = lane >> 3u;  // 0..3 (4 blocks = 128 weights per warp step)
            uint off4 = lane & 7u;   // 0..7 (vec4 inside 32-weight block)

            uint64_t rowBase = pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes);
            U16Buf WU16 = U16Buf(rowBase);
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint k4Stride = pc.K >> 2u;
            uint x4_0 = t0 * k4Stride;
            uint nb = pc.K >> 5u;

            if (nTile == 1u) {
                float acc0 = 0.0;
                for (uint b0 = 0u; b0 < nb; b0 += 4u) {
                    uint bi = b0 + subB;
                    if (bi < nb) {
                        uint bo16 = bi * 17u;
                        float d = fp16(uint(WU16.d[bo16]));
                        uint p0 = uint(WU16.d[bo16 + 1u + off4 * 2u]);
                        uint p1 = uint(WU16.d[bo16 + 2u + off4 * 2u]);
                        vec4 q = vec4(
                            float(bitfieldExtract(int(p0), 0, 8)),
                            float(bitfieldExtract(int(p0), 8, 8)),
                            float(bitfieldExtract(int(p1), 0, 8)),
                            float(bitfieldExtract(int(p1), 8, 8)));
                        acc0 += d * dot(q, XV.d[x4_0 + (bi << 3u) + off4]);
                    }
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
            for (uint b0 = 0u; b0 < nb; b0 += 4u) {
                uint bi = b0 + subB;
                if (bi < nb) {
                    uint bo16 = bi * 17u;
                    float d = fp16(uint(WU16.d[bo16]));
                    uint p0 = uint(WU16.d[bo16 + 1u + off4 * 2u]);
                    uint p1 = uint(WU16.d[bo16 + 2u + off4 * 2u]);
                    vec4 w = d * vec4(
                        float(bitfieldExtract(int(p0), 0, 8)),
                        float(bitfieldExtract(int(p0), 8, 8)),
                        float(bitfieldExtract(int(p1), 0, 8)),
                        float(bitfieldExtract(int(p1), 8, 8)));
                    uint idx = (bi << 3u) + off4;
                    acc0 += dot(w, XV.d[x4_0 + idx]);
                    if (nTile > 1u) acc1 += dot(w, XV.d[x4_1 + idx]);
                    if (nTile > 2u) acc2 += dot(w, XV.d[x4_2 + idx]);
                    if (nTile > 3u) acc3 += dot(w, XV.d[x4_3 + idx]);
                }
            }
        """ + MatMulWriteOut + "\n}";

    private static string BuildMatMulQ5_0() => Header + "\n" + MatMulPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 2u + gl_LocalInvocationID.y;
            uint t0  = gl_WorkGroupID.y * 4u;
            if (row >= pc.M || t0 >= pc.N) return;
            uint nTile = min(4u, pc.N - t0);
            uint lane = gl_LocalInvocationID.x;
            uint subB = lane >> 2u;  // 0..7 (8 blocks = 256 weights per warp step)
            uint off4 = lane & 3u;   // 0..3 (low/high vec4 pair inside 32-weight block)

            uint64_t rowBase = pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes);
            U16Buf WU16 = U16Buf(rowBase);
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint k4Stride = pc.K >> 2u;
            uint x4_0 = t0 * k4Stride;
            uint nb = pc.K >> 5u;

            if (nTile == 1u) {
                float acc0 = 0.0;
                for (uint b0 = 0u; b0 < nb; b0 += 8u) {
                    uint bi = b0 + subB;
                    if (bi < nb) {
                        uint bo16 = bi * 11u;
                        float d = fp16(uint(WU16.d[bo16]));
                        uint qhLo = uint(WU16.d[bo16 + 1u]) >> (off4 * 4u);
                        uint qhHi = uint(WU16.d[bo16 + 2u]) >> (off4 * 4u);
                        uint q01  = uint(WU16.d[bo16 + 3u + off4 * 2u]);
                        uint q23  = uint(WU16.d[bo16 + 4u + off4 * 2u]);
                        vec4 qLo = vec4(
                            float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16),
                            float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16),
                            float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16),
                            float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                        vec4 qHi = vec4(
                            float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16),
                            float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16),
                            float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16),
                            float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                        uint idx = (bi << 3u) + off4;
                        acc0 += d * (dot(qLo, XV.d[x4_0 + idx]) + dot(qHi, XV.d[x4_0 + idx + 4u]));
                    }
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
            for (uint b0 = 0u; b0 < nb; b0 += 8u) {
                uint bi = b0 + subB;
                if (bi < nb) {
                    uint bo16 = bi * 11u;
                    float d = fp16(uint(WU16.d[bo16]));
                    uint qhLo = uint(WU16.d[bo16 + 1u]) >> (off4 * 4u);
                    uint qhHi = uint(WU16.d[bo16 + 2u]) >> (off4 * 4u);
                    uint q01  = uint(WU16.d[bo16 + 3u + off4 * 2u]);
                    uint q23  = uint(WU16.d[bo16 + 4u + off4 * 2u]);
                    vec4 wLo = d * vec4(
                        float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16),
                        float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16),
                        float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16),
                        float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    vec4 wHi = d * vec4(
                        float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16),
                        float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16),
                        float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16),
                        float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                    uint idx = (bi << 3u) + off4;
                    acc0 += dot(wLo, XV.d[x4_0 + idx]) + dot(wHi, XV.d[x4_0 + idx + 4u]);
                    if (nTile > 1u) acc1 += dot(wLo, XV.d[x4_1 + idx]) + dot(wHi, XV.d[x4_1 + idx + 4u]);
                    if (nTile > 2u) acc2 += dot(wLo, XV.d[x4_2 + idx]) + dot(wHi, XV.d[x4_2 + idx + 4u]);
                    if (nTile > 3u) acc3 += dot(wLo, XV.d[x4_3 + idx]) + dot(wHi, XV.d[x4_3 + idx + 4u]);
                }
            }
        """ + MatMulWriteOut + "\n}";

    private static string BuildMatMulQ4_0() => Header + "\n" + MatMulPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 2u + gl_LocalInvocationID.y;
            uint t0  = gl_WorkGroupID.y * 4u;
            if (row >= pc.M || t0 >= pc.N) return;
            uint nTile = min(4u, pc.N - t0);
            uint lane = gl_LocalInvocationID.x;
            uint subB = lane >> 2u;  // 0..7 (8 blocks = 256 weights per warp step)
            uint off4 = lane & 3u;   // 0..3

            uint64_t rowBase = pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes);
            U16Buf WU16 = U16Buf(rowBase);
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint k4Stride = pc.K >> 2u;
            uint x4_0 = t0 * k4Stride;
            uint nb = pc.K >> 5u;

            if (nTile == 1u) {
                float acc0 = 0.0;
                for (uint b0 = 0u; b0 < nb; b0 += 8u) {
                    uint bi = b0 + subB;
                    if (bi < nb) {
                        uint bo16 = bi * 9u;
                        float d = fp16(uint(WU16.d[bo16]));
                        uint q01 = uint(WU16.d[bo16 + 1u + off4 * 2u]);
                        uint q23 = uint(WU16.d[bo16 + 2u + off4 * 2u]);
                        vec4 qLo = vec4(
                            float(int(q01 & 15u) - 8),
                            float(int((q01 >> 8u) & 15u) - 8),
                            float(int(q23 & 15u) - 8),
                            float(int((q23 >> 8u) & 15u) - 8));
                        vec4 qHi = vec4(
                            float(int((q01 >> 4u) & 15u) - 8),
                            float(int((q01 >> 12u) & 15u) - 8),
                            float(int((q23 >> 4u) & 15u) - 8),
                            float(int((q23 >> 12u) & 15u) - 8));
                        uint idx = (bi << 3u) + off4;
                        acc0 += d * (dot(qLo, XV.d[x4_0 + idx]) + dot(qHi, XV.d[x4_0 + idx + 4u]));
                    }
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
            for (uint b0 = 0u; b0 < nb; b0 += 8u) {
                uint bi = b0 + subB;
                if (bi < nb) {
                    uint bo16 = bi * 9u;
                    float d = fp16(uint(WU16.d[bo16]));
                    uint q01 = uint(WU16.d[bo16 + 1u + off4 * 2u]);
                    uint q23 = uint(WU16.d[bo16 + 2u + off4 * 2u]);
                    vec4 wLo = d * vec4(
                        float(int(q01 & 15u) - 8),
                        float(int((q01 >> 8u) & 15u) - 8),
                        float(int(q23 & 15u) - 8),
                        float(int((q23 >> 8u) & 15u) - 8));
                    vec4 wHi = d * vec4(
                        float(int((q01 >> 4u) & 15u) - 8),
                        float(int((q01 >> 12u) & 15u) - 8),
                        float(int((q23 >> 4u) & 15u) - 8),
                        float(int((q23 >> 12u) & 15u) - 8));
                    uint idx = (bi << 3u) + off4;
                    acc0 += dot(wLo, XV.d[x4_0 + idx]) + dot(wHi, XV.d[x4_0 + idx + 4u]);
                    if (nTile > 1u) acc1 += dot(wLo, XV.d[x4_1 + idx]) + dot(wHi, XV.d[x4_1 + idx + 4u]);
                    if (nTile > 2u) acc2 += dot(wLo, XV.d[x4_2 + idx]) + dot(wHi, XV.d[x4_2 + idx + 4u]);
                    if (nTile > 3u) acc3 += dot(wLo, XV.d[x4_3 + idx]) + dot(wHi, XV.d[x4_3 + idx + 4u]);
                }
            }
        """ + MatMulWriteOut + "\n}";

    private static string BuildMatMulBF16() => Header + "\n" + MatMulPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 2u + gl_LocalInvocationID.y;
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
            uint row = gl_WorkGroupID.x * 2u + gl_LocalInvocationID.y;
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
            uint row = gl_WorkGroupID.x * 2u + gl_LocalInvocationID.y;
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

    // =========================================================================
    // Fused Gate + Up + Activation (SwiGLU / GeGLU) Decode Shaders
    // =========================================================================

    private static string BuildMatMulGateUpQ4K() => Header + "\n" + GateUpPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 2u + gl_LocalInvocationID.y;
            uint t   = gl_WorkGroupID.y;
            if (row >= pc.M || t >= pc.N) return;
            uint lane = gl_LocalInvocationID.x;
            uint j    = lane >> 3u;
            uint off4 = lane & 7u;
            uint k4Off = (j << 4u) + off4;

            uint64_t rowOff = uint64_t(row) * uint64_t(pc.rowBytes);
            UIntBuf WG = UIntBuf(pc.wGateAddr + rowOff);
            UIntBuf WU = UIntBuf(pc.wUpAddr + rowOff);
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint x4_0 = t * (pc.K >> 2u);
            uint nb = pc.K >> 8u;

            float accG = 0.0, accU = 0.0;
            for (uint bi = 0u; bi < nb; bi++) {
                uint boU = bi * 36u;
                uint idxLo = (bi << 6u) + k4Off;
                vec4 xl = XV.d[x4_0 + idxLo];
                vec4 xh = XV.d[x4_0 + idxLo + 8u];
                float sumXl = xl.x + xl.y + xl.z + xl.w;
                float sumXh = xh.x + xh.y + xh.z + xh.w;

                // Gate weight row
                uint hd0 = WG.d[boU];
                float d = fp16(hd0 & 0xFFFFu), dmin = fp16(hd0 >> 16u);
                uint sc0 = WG.d[boU + 1u], sc1 = WG.d[boU + 2u], sc2 = WG.d[boU + 3u];
                float sLo, mLo, sHi, mHi;
                if (j < 2u) {
                    uint sh0 = j * 16u, sh1 = sh0 + 8u;
                    sLo = float((sc0 >> sh0) & 63u); mLo = float((sc1 >> sh0) & 63u);
                    sHi = float((sc0 >> sh1) & 63u); mHi = float((sc1 >> sh1) & 63u);
                } else {
                    uint sh0 = (j - 2u) * 16u, sh1 = sh0 + 8u;
                    uint b0 = (sc2 >> sh0) & 255u, b1 = (sc0 >> sh0) & 255u, b2 = (sc1 >> sh0) & 255u;
                    sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u)); mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                    uint c0 = (sc2 >> sh1) & 255u, c1 = (sc0 >> sh1) & 255u, c2 = (sc1 >> sh1) & 255u;
                    sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u)); mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                }
                uint q4 = WG.d[boU + 4u + lane];
                vec4 qLo = vec4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u));
                vec4 qHi = vec4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));
                accG += (d * sLo) * dot(qLo, xl) - (dmin * mLo) * sumXl + (d * sHi) * dot(qHi, xh) - (dmin * mHi) * sumXh;

                // Up weight row (reuses xl, xh, sumXl, sumXh in registers!)
                hd0 = WU.d[boU];
                d = fp16(hd0 & 0xFFFFu); dmin = fp16(hd0 >> 16u);
                sc0 = WU.d[boU + 1u]; sc1 = WU.d[boU + 2u]; sc2 = WU.d[boU + 3u];
                if (j < 2u) {
                    uint sh0 = j * 16u, sh1 = sh0 + 8u;
                    sLo = float((sc0 >> sh0) & 63u); mLo = float((sc1 >> sh0) & 63u);
                    sHi = float((sc0 >> sh1) & 63u); mHi = float((sc1 >> sh1) & 63u);
                } else {
                    uint sh0 = (j - 2u) * 16u, sh1 = sh0 + 8u;
                    uint b0 = (sc2 >> sh0) & 255u, b1 = (sc0 >> sh0) & 255u, b2 = (sc1 >> sh0) & 255u;
                    sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u)); mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                    uint c0 = (sc2 >> sh1) & 255u, c1 = (sc0 >> sh1) & 255u, c2 = (sc1 >> sh1) & 255u;
                    sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u)); mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                }
                q4 = WU.d[boU + 4u + lane];
                qLo = vec4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u));
                qHi = vec4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));
                accU += (d * sLo) * dot(qLo, xl) - (dmin * mLo) * sumXl + (d * sHi) * dot(qHi, xh) - (dmin * mHi) * sumXh;
            }
            float g = subgroupAdd(accG);
            float u = subgroupAdd(accU);
            if (lane == 0u)
                FloatBuf(pc.yAddr).d[t * pc.M + row] = ((pc.actMode == 0u) ? silu(g) : gelu_tanh(g)) * u;
        }
        """;

    private static string BuildMatMulGateUpQ6K() => Header + "\n" + GateUpPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 2u + gl_LocalInvocationID.y;
            uint t   = gl_WorkGroupID.y;
            if (row >= pc.M || t >= pc.N) return;
            uint lane = gl_LocalInvocationID.x;
            uint n = lane >> 4u;
            uint l = lane & 15u;
            uint isHalf = l >> 3u;
            uint k2Off = (n << 6u) + l;

            uint64_t rowOff = uint64_t(row) * uint64_t(pc.rowBytes);
            U16Buf WG16 = U16Buf(pc.wGateAddr + rowOff); SByteBuf WGS = SByteBuf(pc.wGateAddr + rowOff);
            U16Buf WU16 = U16Buf(pc.wUpAddr + rowOff);   SByteBuf WUS = SByteBuf(pc.wUpAddr + rowOff);
            Vec2Buf XV2 = Vec2Buf(pc.xAddr);
            uint x2_0 = t * (pc.K >> 1u);
            uint nb = pc.K >> 8u;

            float accG = 0.0, accU = 0.0;
            for (uint bi = 0u; bi < nb; bi++) {
                uint bo16 = bi * 105u;
                uint scBase = bi * 210u + 192u + n * 8u + isHalf;
                uint i2 = (bi << 7u) + k2Off;
                vec2 x0 = XV2.d[x2_0 + i2], x1 = XV2.d[x2_0 + i2 + 16u], x2 = XV2.d[x2_0 + i2 + 32u], x3 = XV2.d[x2_0 + i2 + 48u];

                float d = fp16(uint(WG16.d[bo16 + 104u]));
                uint ql0 = uint(WG16.d[bo16 + n * 32u + l]), ql1 = uint(WG16.d[bo16 + n * 32u + 16u + l]), qhv = uint(WG16.d[bo16 + 64u + n * 16u + l]);
                accG += (d * float(WGS.d[scBase + 0u])) * dot(vec2(float(int((ql0 & 15u) | (((qhv >> 0u) & 3u) << 4u)) - 32), float(int(((ql0 >> 8u) & 15u) | (((qhv >> 8u) & 3u) << 4u)) - 32)), x0)
                      + (d * float(WGS.d[scBase + 2u])) * dot(vec2(float(int((ql1 & 15u) | (((qhv >> 2u) & 3u) << 4u)) - 32), float(int(((ql1 >> 8u) & 15u) | (((qhv >> 10u) & 3u) << 4u)) - 32)), x1)
                      + (d * float(WGS.d[scBase + 4u])) * dot(vec2(float(int(((ql0 >> 4u) & 15u) | (((qhv >> 4u) & 3u) << 4u)) - 32), float(int(((ql0 >> 12u) & 15u) | (((qhv >> 12u) & 3u) << 4u)) - 32)), x2)
                      + (d * float(WGS.d[scBase + 6u])) * dot(vec2(float(int(((ql1 >> 4u) & 15u) | (((qhv >> 6u) & 3u) << 4u)) - 32), float(int(((ql1 >> 12u) & 15u) | (((qhv >> 14u) & 3u) << 4u)) - 32)), x3);

                d = fp16(uint(WU16.d[bo16 + 104u]));
                ql0 = uint(WU16.d[bo16 + n * 32u + l]); ql1 = uint(WU16.d[bo16 + n * 32u + 16u + l]); qhv = uint(WU16.d[bo16 + 64u + n * 16u + l]);
                accU += (d * float(WUS.d[scBase + 0u])) * dot(vec2(float(int((ql0 & 15u) | (((qhv >> 0u) & 3u) << 4u)) - 32), float(int(((ql0 >> 8u) & 15u) | (((qhv >> 8u) & 3u) << 4u)) - 32)), x0)
                      + (d * float(WUS.d[scBase + 2u])) * dot(vec2(float(int((ql1 & 15u) | (((qhv >> 2u) & 3u) << 4u)) - 32), float(int(((ql1 >> 8u) & 15u) | (((qhv >> 10u) & 3u) << 4u)) - 32)), x1)
                      + (d * float(WUS.d[scBase + 4u])) * dot(vec2(float(int(((ql0 >> 4u) & 15u) | (((qhv >> 4u) & 3u) << 4u)) - 32), float(int(((ql0 >> 12u) & 15u) | (((qhv >> 12u) & 3u) << 4u)) - 32)), x2)
                      + (d * float(WUS.d[scBase + 6u])) * dot(vec2(float(int(((ql1 >> 4u) & 15u) | (((qhv >> 6u) & 3u) << 4u)) - 32), float(int(((ql1 >> 12u) & 15u) | (((qhv >> 14u) & 3u) << 4u)) - 32)), x3);
            }
            float g = subgroupAdd(accG);
            float u = subgroupAdd(accU);
            if (lane == 0u)
                FloatBuf(pc.yAddr).d[t * pc.M + row] = ((pc.actMode == 0u) ? silu(g) : gelu_tanh(g)) * u;
        }
        """;

    private static string BuildMatMulGateUpQ5_0() => Header + "\n" + GateUpPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 2u + gl_LocalInvocationID.y;
            uint t   = gl_WorkGroupID.y;
            if (row >= pc.M || t >= pc.N) return;
            uint lane = gl_LocalInvocationID.x;
            uint subB = lane >> 2u;
            uint off4 = lane & 3u;

            uint64_t rowOff = uint64_t(row) * uint64_t(pc.rowBytes);
            U16Buf WG16 = U16Buf(pc.wGateAddr + rowOff);
            U16Buf WU16 = U16Buf(pc.wUpAddr + rowOff);
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint x4_0 = t * (pc.K >> 2u);
            uint nb = pc.K >> 5u;

            float accG = 0.0, accU = 0.0;
            for (uint b0 = 0u; b0 < nb; b0 += 8u) {
                uint bi = b0 + subB;
                if (bi < nb) {
                    uint bo16 = bi * 11u;
                    uint idx = (bi << 3u) + off4;
                    vec4 xl = XV.d[x4_0 + idx];
                    vec4 xh = XV.d[x4_0 + idx + 4u];

                    float d = fp16(uint(WG16.d[bo16]));
                    uint qhLo = uint(WG16.d[bo16 + 1u]) >> (off4 * 4u);
                    uint qhHi = uint(WG16.d[bo16 + 2u]) >> (off4 * 4u);
                    uint q01 = uint(WG16.d[bo16 + 3u + off4 * 2u]), q23 = uint(WG16.d[bo16 + 4u + off4 * 2u]);
                    vec4 qLo = vec4(float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16), float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16), float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16), float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    vec4 qHi = vec4(float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16), float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16), float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16), float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                    accG += d * (dot(qLo, xl) + dot(qHi, xh));

                    d = fp16(uint(WU16.d[bo16]));
                    qhLo = uint(WU16.d[bo16 + 1u]) >> (off4 * 4u);
                    qhHi = uint(WU16.d[bo16 + 2u]) >> (off4 * 4u);
                    q01 = uint(WU16.d[bo16 + 3u + off4 * 2u]); q23 = uint(WU16.d[bo16 + 4u + off4 * 2u]);
                    qLo = vec4(float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16), float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16), float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16), float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    qHi = vec4(float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16), float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16), float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16), float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                    accU += d * (dot(qLo, xl) + dot(qHi, xh));
                }
            }
            float g = subgroupAdd(accG);
            float u = subgroupAdd(accU);
            if (lane == 0u)
                FloatBuf(pc.yAddr).d[t * pc.M + row] = ((pc.actMode == 0u) ? silu(g) : gelu_tanh(g)) * u;
        }
        """;

    private static string BuildMatMulGateUpQ8_0() => Header + "\n" + GateUpPc + """

        void main() {
            uint row = gl_WorkGroupID.x * 2u + gl_LocalInvocationID.y;
            uint t   = gl_WorkGroupID.y;
            if (row >= pc.M || t >= pc.N) return;
            uint lane = gl_LocalInvocationID.x;
            uint subB = lane >> 3u;
            uint off4 = lane & 7u;

            uint64_t rowOff = uint64_t(row) * uint64_t(pc.rowBytes);
            U16Buf WG16 = U16Buf(pc.wGateAddr + rowOff);
            U16Buf WU16 = U16Buf(pc.wUpAddr + rowOff);
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint x4_0 = t * (pc.K >> 2u);
            uint nb = pc.K >> 5u;

            float accG = 0.0, accU = 0.0;
            for (uint b0 = 0u; b0 < nb; b0 += 4u) {
                uint bi = b0 + subB;
                if (bi < nb) {
                    uint bo16 = bi * 17u;
                    vec4 xv = XV.d[x4_0 + (bi << 3u) + off4];

                    float d = fp16(uint(WG16.d[bo16]));
                    uint p0 = uint(WG16.d[bo16 + 1u + off4 * 2u]), p1 = uint(WG16.d[bo16 + 2u + off4 * 2u]);
                    vec4 q = vec4(float(bitfieldExtract(int(p0), 0, 8)), float(bitfieldExtract(int(p0), 8, 8)), float(bitfieldExtract(int(p1), 0, 8)), float(bitfieldExtract(int(p1), 8, 8)));
                    accG += d * dot(q, xv);

                    d = fp16(uint(WU16.d[bo16]));
                    p0 = uint(WU16.d[bo16 + 1u + off4 * 2u]); p1 = uint(WU16.d[bo16 + 2u + off4 * 2u]);
                    q = vec4(float(bitfieldExtract(int(p0), 0, 8)), float(bitfieldExtract(int(p0), 8, 8)), float(bitfieldExtract(int(p1), 0, 8)), float(bitfieldExtract(int(p1), 8, 8)));
                    accU += d * dot(q, xv);
                }
            }
            float g = subgroupAdd(accG);
            float u = subgroupAdd(accU);
            if (lane == 0u)
                FloatBuf(pc.yAddr).d[t * pc.M + row] = ((pc.actMode == 0u) ? silu(g) : gelu_tanh(g)) * u;
        }
        """;

    // =========================================================================
    // Shared-Memory 32x32x32 Tiled Prefill GEMM Shaders (nTok >= 16)
    // =========================================================================

    private static string BuildMatMulTile32Q4K() => Header + "\n" + Tile32Pc + """

        void main() {
            uint tx = gl_LocalInvocationID.x, ty = gl_LocalInvocationID.y;
            uint tid = ty * 8u + tx;
            uint subM = tid >> 3u, off4 = tid & 7u;
            uint m0 = gl_WorkGroupID.x * 32u, t0 = gl_WorkGroupID.y * 32u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint k4Stride = pc.K >> 2u;
            float c00=0,c01=0,c02=0,c03=0, c10=0,c11=0,c12=0,c13=0, c20=0,c21=0,c22=0,c23=0, c30=0,c31=0,c32=0,c33=0;

            for (uint kBase = 0u; kBase < pc.K; kBase += 32u) {
                uint bi = kBase >> 8u;
                uint sub = (kBase >> 5u) & 7u;
                uint j = sub >> 1u, shN = (sub & 1u) * 4u;
                uint boU = bi * 36u;
                for (uint r = 0u; r < 4u; r++) {
                    uint mLoc = r * 8u + subM;
                    uint row = m0 + mLoc;
                    if (row < pc.M) {
                        UIntBuf WU = UIntBuf(pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes));
                        uint hd0 = WU.d[boU];
                        float d = fp16(hd0 & 0xFFFFu), dmin = fp16(hd0 >> 16u);
                        uint sc0 = WU.d[boU + 1u], sc1 = WU.d[boU + 2u], sc2 = WU.d[boU + 3u];
                        float sc, mn;
                        if (sub < 4u) {
                            uint sh = sub * 8u;
                            sc = float((sc0 >> sh) & 63u); mn = float((sc1 >> sh) & 63u);
                        } else {
                            uint sh = (sub - 4u) * 8u;
                            uint b0 = (sc2 >> sh) & 255u, b1 = (sc0 >> sh) & 255u, b2 = (sc1 >> sh) & 255u;
                            sc = float((b0 & 15u) | ((b1 >> 6u) << 4u));
                            mn = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                        }
                        uint q4 = WU.d[boU + 4u + j * 8u + off4];
                        float ds = d * sc, dm = dmin * mn;
                        sA[off4 * 4u + 0u][mLoc] = ds * float((q4 >> shN) & 15u) - dm;
                        sA[off4 * 4u + 1u][mLoc] = ds * float((q4 >> (shN + 8u)) & 15u) - dm;
                        sA[off4 * 4u + 2u][mLoc] = ds * float((q4 >> (shN + 16u)) & 15u) - dm;
                        sA[off4 * 4u + 3u][mLoc] = ds * float((q4 >> (shN + 24u)) & 15u) - dm;
                    } else {
                        sA[off4 * 4u + 0u][mLoc] = 0.0; sA[off4 * 4u + 1u][mLoc] = 0.0;
                        sA[off4 * 4u + 2u][mLoc] = 0.0; sA[off4 * 4u + 3u][mLoc] = 0.0;
                    }
                }
        """ + Tile32LoadBAndCompute + """
            }
        """ + Tile32WriteOut + "\n}";

    private static string BuildMatMulTile32Q6K() => Header + "\n" + Tile32Pc + """

        void main() {
            uint tx = gl_LocalInvocationID.x, ty = gl_LocalInvocationID.y;
            uint tid = ty * 8u + tx;
            uint subM = tid >> 3u, off4 = tid & 7u;
            uint m0 = gl_WorkGroupID.x * 32u, t0 = gl_WorkGroupID.y * 32u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint k4Stride = pc.K >> 2u;
            float c00=0,c01=0,c02=0,c03=0, c10=0,c11=0,c12=0,c13=0, c20=0,c21=0,c22=0,c23=0, c30=0,c31=0,c32=0,c33=0;

            for (uint kBase = 0u; kBase < pc.K; kBase += 32u) {
                uint bi = kBase >> 8u;
                uint sub = (kBase >> 5u) & 7u;
                uint n = sub >> 2u, q = sub & 3u;
                uint bo16 = bi * 105u;
                uint qlBase = bo16 + n * 32u + (q & 1u) * 16u;
                uint qhBase = bo16 + 64u + n * 16u;
                uint shQl = (q >> 1u) * 4u, shQh = q * 2u;
                uint l0 = off4 * 2u, l1 = l0 + 1u;
                uint scIdx = bi * 210u + 192u + n * 8u + q * 2u + (off4 >> 2u);
                for (uint r = 0u; r < 4u; r++) {
                    uint mLoc = r * 8u + subM;
                    uint row = m0 + mLoc;
                    if (row < pc.M) {
                        uint64_t rowBase = pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes);
                        U16Buf WU16 = U16Buf(rowBase);
                        SByteBuf WS = SByteBuf(rowBase);
                        float ds = fp16(uint(WU16.d[bo16 + 104u])) * float(WS.d[scIdx]);
                        uint qlA = uint(WU16.d[qlBase + l0]), qlB = uint(WU16.d[qlBase + l1]);
                        uint qhA = uint(WU16.d[qhBase + l0]), qhB = uint(WU16.d[qhBase + l1]);
                        sA[off4 * 4u + 0u][mLoc] = ds * float(int(((qlA >> shQl) & 15u) | (((qhA >> shQh) & 3u) << 4u)) - 32);
                        sA[off4 * 4u + 1u][mLoc] = ds * float(int(((qlA >> (shQl + 8u)) & 15u) | (((qhA >> (shQh + 8u)) & 3u) << 4u)) - 32);
                        sA[off4 * 4u + 2u][mLoc] = ds * float(int(((qlB >> shQl) & 15u) | (((qhB >> shQh) & 3u) << 4u)) - 32);
                        sA[off4 * 4u + 3u][mLoc] = ds * float(int(((qlB >> (shQl + 8u)) & 15u) | (((qhB >> (shQh + 8u)) & 3u) << 4u)) - 32);
                    } else {
                        sA[off4 * 4u + 0u][mLoc] = 0.0; sA[off4 * 4u + 1u][mLoc] = 0.0;
                        sA[off4 * 4u + 2u][mLoc] = 0.0; sA[off4 * 4u + 3u][mLoc] = 0.0;
                    }
                }
        """ + Tile32LoadBAndCompute + """
            }
        """ + Tile32WriteOut + "\n}";

    private static string BuildMatMulTile32Q5_0() => Header + "\n" + Tile32Pc + """

        void main() {
            uint tx = gl_LocalInvocationID.x, ty = gl_LocalInvocationID.y;
            uint tid = ty * 8u + tx;
            uint subM = tid >> 3u, off4 = tid & 7u;
            uint hiHalf = off4 >> 2u, o4 = off4 & 3u, sh = hiHalf * 4u;
            uint m0 = gl_WorkGroupID.x * 32u, t0 = gl_WorkGroupID.y * 32u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint k4Stride = pc.K >> 2u;
            float c00=0,c01=0,c02=0,c03=0, c10=0,c11=0,c12=0,c13=0, c20=0,c21=0,c22=0,c23=0, c30=0,c31=0,c32=0,c33=0;

            for (uint kBase = 0u; kBase < pc.K; kBase += 32u) {
                uint bo16 = (kBase >> 5u) * 11u;
                for (uint r = 0u; r < 4u; r++) {
                    uint mLoc = r * 8u + subM;
                    uint row = m0 + mLoc;
                    if (row < pc.M) {
                        U16Buf WU16 = U16Buf(pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes));
                        float d = fp16(uint(WU16.d[bo16]));
                        uint qh = uint(WU16.d[bo16 + 1u + hiHalf]) >> (o4 * 4u);
                        uint q01 = uint(WU16.d[bo16 + 3u + o4 * 2u]), q23 = uint(WU16.d[bo16 + 4u + o4 * 2u]);
                        sA[off4 * 4u + 0u][mLoc] = d * float(int(((q01 >> sh) & 15u) | ((qh & 1u) << 4u)) - 16);
                        sA[off4 * 4u + 1u][mLoc] = d * float(int(((q01 >> (sh + 8u)) & 15u) | (((qh >> 1u) & 1u) << 4u)) - 16);
                        sA[off4 * 4u + 2u][mLoc] = d * float(int(((q23 >> sh) & 15u) | (((qh >> 2u) & 1u) << 4u)) - 16);
                        sA[off4 * 4u + 3u][mLoc] = d * float(int(((q23 >> (sh + 8u)) & 15u) | (((qh >> 3u) & 1u) << 4u)) - 16);
                    } else {
                        sA[off4 * 4u + 0u][mLoc] = 0.0; sA[off4 * 4u + 1u][mLoc] = 0.0;
                        sA[off4 * 4u + 2u][mLoc] = 0.0; sA[off4 * 4u + 3u][mLoc] = 0.0;
                    }
                }
        """ + Tile32LoadBAndCompute + """
            }
        """ + Tile32WriteOut + "\n}";

    private static string BuildMatMulTile32Q8_0() => Header + "\n" + Tile32Pc + """

        void main() {
            uint tx = gl_LocalInvocationID.x, ty = gl_LocalInvocationID.y;
            uint tid = ty * 8u + tx;
            uint subM = tid >> 3u, off4 = tid & 7u;
            uint m0 = gl_WorkGroupID.x * 32u, t0 = gl_WorkGroupID.y * 32u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint k4Stride = pc.K >> 2u;
            float c00=0,c01=0,c02=0,c03=0, c10=0,c11=0,c12=0,c13=0, c20=0,c21=0,c22=0,c23=0, c30=0,c31=0,c32=0,c33=0;

            for (uint kBase = 0u; kBase < pc.K; kBase += 32u) {
                uint bo16 = (kBase >> 5u) * 17u;
                for (uint r = 0u; r < 4u; r++) {
                    uint mLoc = r * 8u + subM;
                    uint row = m0 + mLoc;
                    if (row < pc.M) {
                        U16Buf WU16 = U16Buf(pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes));
                        float d = fp16(uint(WU16.d[bo16]));
                        uint p0 = uint(WU16.d[bo16 + 1u + off4 * 2u]), p1 = uint(WU16.d[bo16 + 2u + off4 * 2u]);
                        sA[off4 * 4u + 0u][mLoc] = d * float(bitfieldExtract(int(p0), 0, 8));
                        sA[off4 * 4u + 1u][mLoc] = d * float(bitfieldExtract(int(p0), 8, 8));
                        sA[off4 * 4u + 2u][mLoc] = d * float(bitfieldExtract(int(p1), 0, 8));
                        sA[off4 * 4u + 3u][mLoc] = d * float(bitfieldExtract(int(p1), 8, 8));
                    } else {
                        sA[off4 * 4u + 0u][mLoc] = 0.0; sA[off4 * 4u + 1u][mLoc] = 0.0;
                        sA[off4 * 4u + 2u][mLoc] = 0.0; sA[off4 * 4u + 3u][mLoc] = 0.0;
                    }
                }
        """ + Tile32LoadBAndCompute + """
            }
        """ + Tile32WriteOut + "\n}";

    private static string BuildMatMulTile32Q4_0() => Header + "\n" + Tile32Pc + """

        void main() {
            uint tx = gl_LocalInvocationID.x, ty = gl_LocalInvocationID.y;
            uint tid = ty * 8u + tx;
            uint subM = tid >> 3u, off4 = tid & 7u;
            uint hiHalf = off4 >> 2u, o4 = off4 & 3u, sh = hiHalf * 4u;
            uint m0 = gl_WorkGroupID.x * 32u, t0 = gl_WorkGroupID.y * 32u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint k4Stride = pc.K >> 2u;
            float c00=0,c01=0,c02=0,c03=0, c10=0,c11=0,c12=0,c13=0, c20=0,c21=0,c22=0,c23=0, c30=0,c31=0,c32=0,c33=0;

            for (uint kBase = 0u; kBase < pc.K; kBase += 32u) {
                uint bo16 = (kBase >> 5u) * 9u;
                for (uint r = 0u; r < 4u; r++) {
                    uint mLoc = r * 8u + subM;
                    uint row = m0 + mLoc;
                    if (row < pc.M) {
                        U16Buf WU16 = U16Buf(pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes));
                        float d = fp16(uint(WU16.d[bo16]));
                        uint q01 = uint(WU16.d[bo16 + 1u + o4 * 2u]), q23 = uint(WU16.d[bo16 + 2u + o4 * 2u]);
                        sA[off4 * 4u + 0u][mLoc] = d * float(int((q01 >> sh) & 15u) - 8);
                        sA[off4 * 4u + 1u][mLoc] = d * float(int((q01 >> (sh + 8u)) & 15u) - 8);
                        sA[off4 * 4u + 2u][mLoc] = d * float(int((q23 >> sh) & 15u) - 8);
                        sA[off4 * 4u + 3u][mLoc] = d * float(int((q23 >> (sh + 8u)) & 15u) - 8);
                    } else {
                        sA[off4 * 4u + 0u][mLoc] = 0.0; sA[off4 * 4u + 1u][mLoc] = 0.0;
                        sA[off4 * 4u + 2u][mLoc] = 0.0; sA[off4 * 4u + 3u][mLoc] = 0.0;
                    }
                }
        """ + Tile32LoadBAndCompute + """
            }
        """ + Tile32WriteOut + "\n}";

    // =========================================================================
    // VK_KHR_cooperative_matrix (16x16x16 FP16->FP32 Tensor Core) Prefill GEMM
    // =========================================================================

    private const string Coop32Header = """
        #version 450
        #extension GL_EXT_buffer_reference : require
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
        #extension GL_KHR_memory_scope_semantics : require
        #extension GL_KHR_cooperative_matrix : require

        layout(buffer_reference, std430, buffer_reference_align = 4) buffer FloatBuf { float d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 16) buffer Vec4Buf { vec4 d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 4) buffer UIntBuf { uint d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer SByteBuf { int8_t d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 2) buffer U16Buf { uint16_t d[]; };
        float fp16(uint h) { return unpackHalf2x16(h).x; }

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
        shared float16_t sA[32 * 72];
        shared float16_t sB[32 * 72];
        shared float sC[32 * 36];
        """;

    private const string Coop32LoadBAndMma = """
                // 16 consecutive lanes read 16 consecutive vec4s (256B coalesced) and store conflict-free row-major [N, K]!
                for (uint rt = 0u; rt < 4u; rt++) {
                    uint nLoc = bTok + rt * 8u;
                    uint tGlob = t0 + nLoc;
                    vec4 xv = (tGlob < pc.N) ? XV.d[tGlob * k4Stride + (kBase >> 2u) + bK4] : vec4(0.0);
                    uint bOff = nLoc * 72u + bK4 * 4u;
                    sB[bOff + 0u] = float16_t(xv.x);
                    sB[bOff + 1u] = float16_t(xv.y);
                    sB[bOff + 2u] = float16_t(xv.z);
                    sB[bOff + 3u] = float16_t(xv.w);
                }

                barrier();
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> matA;
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> matB;
                uint aOffMma = wy * 16u * 72u;
                uint bOffMma = wx * 16u * 72u;
                coopMatLoad(matA, sA, aOffMma,       72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma,       72u, gl_CooperativeMatrixLayoutColumnMajor);
                matC = coopMatMulAdd(matA, matB, matC);
                coopMatLoad(matA, sA, aOffMma + 16u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma + 16u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                matC = coopMatMulAdd(matA, matB, matC);
                coopMatLoad(matA, sA, aOffMma + 32u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma + 32u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                matC = coopMatMulAdd(matA, matB, matC);
                coopMatLoad(matA, sA, aOffMma + 48u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma + 48u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                matC = coopMatMulAdd(matA, matB, matC);
                barrier();
        """;

    // Coalesced 128-byte writeback: 32 lanes of each warp write 32 consecutive output rows!
    private const string Coop32WriteOut = """
            coopMatStore(matC, sC, wy * 16u * 36u + wx * 16u, 36u, gl_CooperativeMatrixLayoutRowMajor);
            barrier();
            FloatBuf Y = FloatBuf(pc.yAddr);
            uint wRow = tid & 31u;
            uint wCol = tid >> 5u;
            uint outRow = m0 + wRow;
            if (outRow < pc.M) {
                float bias = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[outRow] : 0.0;
                for (uint c = wCol; c < 32u; c += 4u) {
                    uint tOut = t0 + c;
                    if (tOut < pc.N) Y.d[tOut * pc.M + outRow] = sC[wRow * 36u + c] + bias;
                }
            }
        """;

    // K=64 single-load Q4_K Tensor Core GEMM: loads each uint32 of Qs ONCE (unpacks both low+high 32-element halves) with 8-lane coalesced loads & 128B coalesced writeback!
    private static string BuildMatMulCoop32Q4K() => Coop32Header + """

        void main() {
            uint tid = gl_LocalInvocationID.y * 32u + gl_LocalInvocationID.x;
            uint aRow0 = tid >> 3u, aOff = tid & 7u;
            uint bTok = tid >> 4u, bK4 = tid & 15u;
            uint wy = gl_LocalInvocationID.y >> 1u, wx = gl_LocalInvocationID.y & 1u;
            uint m0 = gl_WorkGroupID.x * 32u, t0 = gl_WorkGroupID.y * 32u;
            uint row0 = m0 + aRow0, row1 = row0 + 16u;
            uint k4Stride = pc.K >> 2u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            UIntBuf WU0 = UIntBuf(pc.wAddr + uint64_t(min(row0, pc.M - 1u)) * uint64_t(pc.rowBytes));
            UIntBuf WU1 = UIntBuf(pc.wAddr + uint64_t(min(row1, pc.M - 1u)) * uint64_t(pc.rowBytes));

            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matC =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

            uint nb = pc.K >> 8u;
            for (uint bi = 0u; bi < nb; bi++) {
                uint boU = bi * 36u;
                float d0 = 0.0, dm0 = 0.0, d1 = 0.0, dm1 = 0.0;
                uint sc0_0 = 0u, sc1_0 = 0u, sc2_0 = 0u;
                uint sc0_1 = 0u, sc1_1 = 0u, sc2_1 = 0u;
                if (row0 < pc.M) {
                    uint hd = WU0.d[boU];
                    d0 = fp16(hd & 0xFFFFu); dm0 = fp16(hd >> 16u);
                    sc0_0 = WU0.d[boU + 1u]; sc1_0 = WU0.d[boU + 2u]; sc2_0 = WU0.d[boU + 3u];
                }
                if (row1 < pc.M) {
                    uint hd = WU1.d[boU];
                    d1 = fp16(hd & 0xFFFFu); dm1 = fp16(hd >> 16u);
                    sc0_1 = WU1.d[boU + 1u]; sc1_1 = WU1.d[boU + 2u]; sc2_1 = WU1.d[boU + 3u];
                }
                for (uint j = 0u; j < 4u; j++) {
                    uint kBase = (bi << 8u) + (j << 6u);
                    uint aBase0 = aRow0 * 72u + aOff * 4u;
                    if (row0 < pc.M) {
                        float sLo, mLo, sHi, mHi;
                        if (j < 2u) {
                            uint sh0 = j * 16u, sh1 = sh0 + 8u;
                            sLo = float((sc0_0 >> sh0) & 63u); mLo = float((sc1_0 >> sh0) & 63u);
                            sHi = float((sc0_0 >> sh1) & 63u); mHi = float((sc1_0 >> sh1) & 63u);
                        } else {
                            uint sh0 = (j - 2u) * 16u, sh1 = sh0 + 8u;
                            uint b0 = (sc2_0 >> sh0) & 255u, b1 = (sc0_0 >> sh0) & 255u, b2 = (sc1_0 >> sh0) & 255u;
                            sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u)); mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                            uint c0 = (sc2_0 >> sh1) & 255u, c1 = (sc0_0 >> sh1) & 255u, c2 = (sc1_0 >> sh1) & 255u;
                            sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u)); mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                        }
                        float dsLo = d0 * sLo, dnLo = dm0 * mLo, dsHi = d0 * sHi, dnHi = dm0 * mHi;
                        uint q = WU0.d[boU + 4u + j * 8u + aOff];
                        sA[aBase0 + 0u]  = float16_t(dsLo * float(q & 15u) - dnLo);
                        sA[aBase0 + 1u]  = float16_t(dsLo * float((q >> 8u) & 15u) - dnLo);
                        sA[aBase0 + 2u]  = float16_t(dsLo * float((q >> 16u) & 15u) - dnLo);
                        sA[aBase0 + 3u]  = float16_t(dsLo * float((q >> 24u) & 15u) - dnLo);
                        sA[aBase0 + 32u] = float16_t(dsHi * float((q >> 4u) & 15u) - dnHi);
                        sA[aBase0 + 33u] = float16_t(dsHi * float((q >> 12u) & 15u) - dnHi);
                        sA[aBase0 + 34u] = float16_t(dsHi * float((q >> 20u) & 15u) - dnHi);
                        sA[aBase0 + 35u] = float16_t(dsHi * float((q >> 28u) & 15u) - dnHi);
                    } else {
                        sA[aBase0 + 0u] = float16_t(0.0); sA[aBase0 + 1u] = float16_t(0.0); sA[aBase0 + 2u] = float16_t(0.0); sA[aBase0 + 3u] = float16_t(0.0);
                        sA[aBase0 + 32u] = float16_t(0.0); sA[aBase0 + 33u] = float16_t(0.0); sA[aBase0 + 34u] = float16_t(0.0); sA[aBase0 + 35u] = float16_t(0.0);
                    }
                    uint aBase1 = (aRow0 + 16u) * 72u + aOff * 4u;
                    if (row1 < pc.M) {
                        float sLo, mLo, sHi, mHi;
                        if (j < 2u) {
                            uint sh0 = j * 16u, sh1 = sh0 + 8u;
                            sLo = float((sc0_1 >> sh0) & 63u); mLo = float((sc1_1 >> sh0) & 63u);
                            sHi = float((sc0_1 >> sh1) & 63u); mHi = float((sc1_1 >> sh1) & 63u);
                        } else {
                            uint sh0 = (j - 2u) * 16u, sh1 = sh0 + 8u;
                            uint b0 = (sc2_1 >> sh0) & 255u, b1 = (sc0_1 >> sh0) & 255u, b2 = (sc1_1 >> sh0) & 255u;
                            sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u)); mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                            uint c0 = (sc2_1 >> sh1) & 255u, c1 = (sc0_1 >> sh1) & 255u, c2 = (sc1_1 >> sh1) & 255u;
                            sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u)); mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                        }
                        float dsLo = d1 * sLo, dnLo = dm1 * mLo, dsHi = d1 * sHi, dnHi = dm1 * mHi;
                        uint q = WU1.d[boU + 4u + j * 8u + aOff];
                        sA[aBase1 + 0u]  = float16_t(dsLo * float(q & 15u) - dnLo);
                        sA[aBase1 + 1u]  = float16_t(dsLo * float((q >> 8u) & 15u) - dnLo);
                        sA[aBase1 + 2u]  = float16_t(dsLo * float((q >> 16u) & 15u) - dnLo);
                        sA[aBase1 + 3u]  = float16_t(dsLo * float((q >> 24u) & 15u) - dnLo);
                        sA[aBase1 + 32u] = float16_t(dsHi * float((q >> 4u) & 15u) - dnHi);
                        sA[aBase1 + 33u] = float16_t(dsHi * float((q >> 12u) & 15u) - dnHi);
                        sA[aBase1 + 34u] = float16_t(dsHi * float((q >> 20u) & 15u) - dnHi);
                        sA[aBase1 + 35u] = float16_t(dsHi * float((q >> 28u) & 15u) - dnHi);
                    } else {
                        sA[aBase1 + 0u] = float16_t(0.0); sA[aBase1 + 1u] = float16_t(0.0); sA[aBase1 + 2u] = float16_t(0.0); sA[aBase1 + 3u] = float16_t(0.0);
                        sA[aBase1 + 32u] = float16_t(0.0); sA[aBase1 + 33u] = float16_t(0.0); sA[aBase1 + 34u] = float16_t(0.0); sA[aBase1 + 35u] = float16_t(0.0);
                    }
        """ + Coop32LoadBAndMma + """
                }
            }
        """ + Coop32WriteOut + "\n}";

    // K=64 coalesced Q6_K Tensor Core GEMM: shares each qh load across 2 quarters (2x fewer qh loads & 2x fewer barriers) + coalesced 128B writeback!
    private static string BuildMatMulCoop32Q6K() => Coop32Header + """

        void main() {
            uint tid = gl_LocalInvocationID.y * 32u + gl_LocalInvocationID.x;
            uint aRow0 = tid >> 3u, aOff = tid & 7u;
            uint bTok = tid >> 4u, bK4 = tid & 15u;
            uint wy = gl_LocalInvocationID.y >> 1u, wx = gl_LocalInvocationID.y & 1u;
            uint m0 = gl_WorkGroupID.x * 32u, t0 = gl_WorkGroupID.y * 32u;
            uint row0 = m0 + aRow0, row1 = row0 + 16u;
            uint k4Stride = pc.K >> 2u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint64_t rb0 = pc.wAddr + uint64_t(min(row0, pc.M - 1u)) * uint64_t(pc.rowBytes);
            uint64_t rb1 = pc.wAddr + uint64_t(min(row1, pc.M - 1u)) * uint64_t(pc.rowBytes);
            U16Buf WU0 = U16Buf(rb0); SByteBuf WS0 = SByteBuf(rb0);
            U16Buf WU1 = U16Buf(rb1); SByteBuf WS1 = SByteBuf(rb1);

            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matC =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

            uint nb = pc.K >> 8u;
            uint isHalf = aOff >> 2u;
            uint l0 = aOff * 2u;
            for (uint bi = 0u; bi < nb; bi++) {
                uint bo16 = bi * 105u;
                float d0 = (row0 < pc.M) ? fp16(uint(WU0.d[bo16 + 104u])) : 0.0;
                float d1 = (row1 < pc.M) ? fp16(uint(WU1.d[bo16 + 104u])) : 0.0;
                for (uint h64 = 0u; h64 < 4u; h64++) {
                    uint kBase = (bi << 8u) + (h64 << 6u);
                    uint n = h64 >> 1u, half64 = h64 & 1u;
                    uint qlBase = bo16 + n * 32u + l0;
                    uint qhBase = bo16 + 64u + n * 16u + l0;
                    uint shQl = half64 * 4u;
                    uint shQh0 = half64 * 4u, shQh1 = shQh0 + 2u;
                    uint scBase0 = bi * 210u + 192u + n * 8u + half64 * 4u + isHalf;
                    uint scBase1 = scBase0 + 2u;

                    uint aBase0 = aRow0 * 72u + aOff * 4u;
                    if (row0 < pc.M) {
                        float ds0 = d0 * float(WS0.d[scBase0]);
                        float ds1 = d0 * float(WS0.d[scBase1]);
                        uint ql0A = uint(WU0.d[qlBase]),      ql0B = uint(WU0.d[qlBase + 1u]);
                        uint ql1A = uint(WU0.d[qlBase + 16u]), ql1B = uint(WU0.d[qlBase + 17u]);
                        uint qhA  = uint(WU0.d[qhBase]),      qhB  = uint(WU0.d[qhBase + 1u]);
                        sA[aBase0 + 0u]  = float16_t(ds0 * float(int(((ql0A >> shQl) & 15u)        | (((qhA >> shQh0) & 3u) << 4u)) - 32));
                        sA[aBase0 + 1u]  = float16_t(ds0 * float(int(((ql0A >> (shQl + 8u)) & 15u) | (((qhA >> (shQh0 + 8u)) & 3u) << 4u)) - 32));
                        sA[aBase0 + 2u]  = float16_t(ds0 * float(int(((ql0B >> shQl) & 15u)        | (((qhB >> shQh0) & 3u) << 4u)) - 32));
                        sA[aBase0 + 3u]  = float16_t(ds0 * float(int(((ql0B >> (shQl + 8u)) & 15u) | (((qhB >> (shQh0 + 8u)) & 3u) << 4u)) - 32));
                        sA[aBase0 + 32u] = float16_t(ds1 * float(int(((ql1A >> shQl) & 15u)        | (((qhA >> shQh1) & 3u) << 4u)) - 32));
                        sA[aBase0 + 33u] = float16_t(ds1 * float(int(((ql1A >> (shQl + 8u)) & 15u) | (((qhA >> (shQh1 + 8u)) & 3u) << 4u)) - 32));
                        sA[aBase0 + 34u] = float16_t(ds1 * float(int(((ql1B >> shQl) & 15u)        | (((qhB >> shQh1) & 3u) << 4u)) - 32));
                        sA[aBase0 + 35u] = float16_t(ds1 * float(int(((ql1B >> (shQl + 8u)) & 15u) | (((qhB >> (shQh1 + 8u)) & 3u) << 4u)) - 32));
                    } else {
                        sA[aBase0 + 0u] = float16_t(0.0); sA[aBase0 + 1u] = float16_t(0.0); sA[aBase0 + 2u] = float16_t(0.0); sA[aBase0 + 3u] = float16_t(0.0);
                        sA[aBase0 + 32u] = float16_t(0.0); sA[aBase0 + 33u] = float16_t(0.0); sA[aBase0 + 34u] = float16_t(0.0); sA[aBase0 + 35u] = float16_t(0.0);
                    }

                    uint aBase1 = (aRow0 + 16u) * 72u + aOff * 4u;
                    if (row1 < pc.M) {
                        float ds0 = d1 * float(WS1.d[scBase0]);
                        float ds1 = d1 * float(WS1.d[scBase1]);
                        uint ql0A = uint(WU1.d[qlBase]),      ql0B = uint(WU1.d[qlBase + 1u]);
                        uint ql1A = uint(WU1.d[qlBase + 16u]), ql1B = uint(WU1.d[qlBase + 17u]);
                        uint qhA  = uint(WU1.d[qhBase]),      qhB  = uint(WU1.d[qhBase + 1u]);
                        sA[aBase1 + 0u]  = float16_t(ds0 * float(int(((ql0A >> shQl) & 15u)        | (((qhA >> shQh0) & 3u) << 4u)) - 32));
                        sA[aBase1 + 1u]  = float16_t(ds0 * float(int(((ql0A >> (shQl + 8u)) & 15u) | (((qhA >> (shQh0 + 8u)) & 3u) << 4u)) - 32));
                        sA[aBase1 + 2u]  = float16_t(ds0 * float(int(((ql0B >> shQl) & 15u)        | (((qhB >> shQh0) & 3u) << 4u)) - 32));
                        sA[aBase1 + 3u]  = float16_t(ds0 * float(int(((ql0B >> (shQl + 8u)) & 15u) | (((qhB >> (shQh0 + 8u)) & 3u) << 4u)) - 32));
                        sA[aBase1 + 32u] = float16_t(ds1 * float(int(((ql1A >> shQl) & 15u)        | (((qhA >> shQh1) & 3u) << 4u)) - 32));
                        sA[aBase1 + 33u] = float16_t(ds1 * float(int(((ql1A >> (shQl + 8u)) & 15u) | (((qhA >> (shQh1 + 8u)) & 3u) << 4u)) - 32));
                        sA[aBase1 + 34u] = float16_t(ds1 * float(int(((ql1B >> shQl) & 15u)        | (((qhB >> shQh1) & 3u) << 4u)) - 32));
                        sA[aBase1 + 35u] = float16_t(ds1 * float(int(((ql1B >> (shQl + 8u)) & 15u) | (((qhB >> (shQh1 + 8u)) & 3u) << 4u)) - 32));
                    } else {
                        sA[aBase1 + 0u] = float16_t(0.0); sA[aBase1 + 1u] = float16_t(0.0); sA[aBase1 + 2u] = float16_t(0.0); sA[aBase1 + 3u] = float16_t(0.0);
                        sA[aBase1 + 32u] = float16_t(0.0); sA[aBase1 + 33u] = float16_t(0.0); sA[aBase1 + 34u] = float16_t(0.0); sA[aBase1 + 35u] = float16_t(0.0);
                    }
        """ + Coop32LoadBAndMma + """
                }
            }
        """ + Coop32WriteOut + "\n}";

    // K=64 coalesced Q5_0 Tensor Core GEMM.
    private static string BuildMatMulCoop32Q5_0() => Coop32Header + """

        void main() {
            uint tid = gl_LocalInvocationID.y * 32u + gl_LocalInvocationID.x;
            uint aRow0 = tid >> 3u, aOff = tid & 7u;
            uint blk = aOff >> 2u, o4 = aOff & 3u;
            uint bTok = tid >> 4u, bK4 = tid & 15u;
            uint wy = gl_LocalInvocationID.y >> 1u, wx = gl_LocalInvocationID.y & 1u;
            uint m0 = gl_WorkGroupID.x * 32u, t0 = gl_WorkGroupID.y * 32u;
            uint row0 = m0 + aRow0, row1 = row0 + 16u;
            uint k4Stride = pc.K >> 2u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            U16Buf WU0 = U16Buf(pc.wAddr + uint64_t(min(row0, pc.M - 1u)) * uint64_t(pc.rowBytes));
            U16Buf WU1 = U16Buf(pc.wAddr + uint64_t(min(row1, pc.M - 1u)) * uint64_t(pc.rowBytes));

            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matC =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

            for (uint kBase = 0u; kBase < pc.K; kBase += 64u) {
                uint bo16 = ((kBase >> 5u) + blk) * 11u;
                uint aBase0 = aRow0 * 72u + blk * 32u + o4 * 4u;
                if (row0 < pc.M) {
                    float d = fp16(uint(WU0.d[bo16]));
                    uint qhLo = uint(WU0.d[bo16 + 1u]) >> (o4 * 4u);
                    uint qhHi = uint(WU0.d[bo16 + 2u]) >> (o4 * 4u);
                    uint q01  = uint(WU0.d[bo16 + 3u + o4 * 2u]);
                    uint q23  = uint(WU0.d[bo16 + 4u + o4 * 2u]);
                    sA[aBase0 + 0u]  = float16_t(d * float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16));
                    sA[aBase0 + 1u]  = float16_t(d * float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 2u]  = float16_t(d * float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 3u]  = float16_t(d * float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 16u] = float16_t(d * float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16));
                    sA[aBase0 + 17u] = float16_t(d * float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 18u] = float16_t(d * float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 19u] = float16_t(d * float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                } else {
                    sA[aBase0 + 0u] = float16_t(0.0); sA[aBase0 + 1u] = float16_t(0.0); sA[aBase0 + 2u] = float16_t(0.0); sA[aBase0 + 3u] = float16_t(0.0);
                    sA[aBase0 + 16u] = float16_t(0.0); sA[aBase0 + 17u] = float16_t(0.0); sA[aBase0 + 18u] = float16_t(0.0); sA[aBase0 + 19u] = float16_t(0.0);
                }
                uint aBase1 = (aRow0 + 16u) * 72u + blk * 32u + o4 * 4u;
                if (row1 < pc.M) {
                    float d = fp16(uint(WU1.d[bo16]));
                    uint qhLo = uint(WU1.d[bo16 + 1u]) >> (o4 * 4u);
                    uint qhHi = uint(WU1.d[bo16 + 2u]) >> (o4 * 4u);
                    uint q01  = uint(WU1.d[bo16 + 3u + o4 * 2u]);
                    uint q23  = uint(WU1.d[bo16 + 4u + o4 * 2u]);
                    sA[aBase1 + 0u]  = float16_t(d * float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16));
                    sA[aBase1 + 1u]  = float16_t(d * float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 2u]  = float16_t(d * float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 3u]  = float16_t(d * float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 16u] = float16_t(d * float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16));
                    sA[aBase1 + 17u] = float16_t(d * float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 18u] = float16_t(d * float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 19u] = float16_t(d * float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                } else {
                    sA[aBase1 + 0u] = float16_t(0.0); sA[aBase1 + 1u] = float16_t(0.0); sA[aBase1 + 2u] = float16_t(0.0); sA[aBase1 + 3u] = float16_t(0.0);
                    sA[aBase1 + 16u] = float16_t(0.0); sA[aBase1 + 17u] = float16_t(0.0); sA[aBase1 + 18u] = float16_t(0.0); sA[aBase1 + 19u] = float16_t(0.0);
                }
        """ + Coop32LoadBAndMma + """
            }
        """ + Coop32WriteOut + "\n}";

    // K=64 coalesced Q8_0 Tensor Core GEMM.
    private static string BuildMatMulCoop32Q8_0() => Coop32Header + """

        void main() {
            uint tid = gl_LocalInvocationID.y * 32u + gl_LocalInvocationID.x;
            uint aRow0 = tid >> 3u, aOff = tid & 7u;
            uint blk = aOff >> 2u, o4 = aOff & 3u;
            uint bTok = tid >> 4u, bK4 = tid & 15u;
            uint wy = gl_LocalInvocationID.y >> 1u, wx = gl_LocalInvocationID.y & 1u;
            uint m0 = gl_WorkGroupID.x * 32u, t0 = gl_WorkGroupID.y * 32u;
            uint row0 = m0 + aRow0, row1 = row0 + 16u;
            uint k4Stride = pc.K >> 2u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            U16Buf WU0 = U16Buf(pc.wAddr + uint64_t(min(row0, pc.M - 1u)) * uint64_t(pc.rowBytes));
            U16Buf WU1 = U16Buf(pc.wAddr + uint64_t(min(row1, pc.M - 1u)) * uint64_t(pc.rowBytes));

            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matC =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

            for (uint kBase = 0u; kBase < pc.K; kBase += 64u) {
                uint bo16 = ((kBase >> 5u) + blk) * 17u;
                uint aBase0 = aRow0 * 72u + blk * 32u + o4 * 8u;
                if (row0 < pc.M) {
                    float d = fp16(uint(WU0.d[bo16]));
                    uint p0 = uint(WU0.d[bo16 + 1u + o4 * 4u + 0u]);
                    uint p1 = uint(WU0.d[bo16 + 1u + o4 * 4u + 1u]);
                    uint p2 = uint(WU0.d[bo16 + 1u + o4 * 4u + 2u]);
                    uint p3 = uint(WU0.d[bo16 + 1u + o4 * 4u + 3u]);
                    sA[aBase0 + 0u] = float16_t(d * float(bitfieldExtract(int(p0), 0, 8)));
                    sA[aBase0 + 1u] = float16_t(d * float(bitfieldExtract(int(p0), 8, 8)));
                    sA[aBase0 + 2u] = float16_t(d * float(bitfieldExtract(int(p1), 0, 8)));
                    sA[aBase0 + 3u] = float16_t(d * float(bitfieldExtract(int(p1), 8, 8)));
                    sA[aBase0 + 4u] = float16_t(d * float(bitfieldExtract(int(p2), 0, 8)));
                    sA[aBase0 + 5u] = float16_t(d * float(bitfieldExtract(int(p2), 8, 8)));
                    sA[aBase0 + 6u] = float16_t(d * float(bitfieldExtract(int(p3), 0, 8)));
                    sA[aBase0 + 7u] = float16_t(d * float(bitfieldExtract(int(p3), 8, 8)));
                } else {
                    for (uint z = 0u; z < 8u; z++) sA[aBase0 + z] = float16_t(0.0);
                }
                uint aBase1 = (aRow0 + 16u) * 72u + blk * 32u + o4 * 8u;
                if (row1 < pc.M) {
                    float d = fp16(uint(WU1.d[bo16]));
                    uint p0 = uint(WU1.d[bo16 + 1u + o4 * 4u + 0u]);
                    uint p1 = uint(WU1.d[bo16 + 1u + o4 * 4u + 1u]);
                    uint p2 = uint(WU1.d[bo16 + 1u + o4 * 4u + 2u]);
                    uint p3 = uint(WU1.d[bo16 + 1u + o4 * 4u + 3u]);
                    sA[aBase1 + 0u] = float16_t(d * float(bitfieldExtract(int(p0), 0, 8)));
                    sA[aBase1 + 1u] = float16_t(d * float(bitfieldExtract(int(p0), 8, 8)));
                    sA[aBase1 + 2u] = float16_t(d * float(bitfieldExtract(int(p1), 0, 8)));
                    sA[aBase1 + 3u] = float16_t(d * float(bitfieldExtract(int(p1), 8, 8)));
                    sA[aBase1 + 4u] = float16_t(d * float(bitfieldExtract(int(p2), 0, 8)));
                    sA[aBase1 + 5u] = float16_t(d * float(bitfieldExtract(int(p2), 8, 8)));
                    sA[aBase1 + 6u] = float16_t(d * float(bitfieldExtract(int(p3), 0, 8)));
                    sA[aBase1 + 7u] = float16_t(d * float(bitfieldExtract(int(p3), 8, 8)));
                } else {
                    for (uint z = 0u; z < 8u; z++) sA[aBase1 + z] = float16_t(0.0);
                }
        """ + Coop32LoadBAndMma + """
            }
        """ + Coop32WriteOut + "\n}";

    // K=64 coalesced Q4_0 Tensor Core GEMM.
    private static string BuildMatMulCoop32Q4_0() => Coop32Header + """

        void main() {
            uint tid = gl_LocalInvocationID.y * 32u + gl_LocalInvocationID.x;
            uint aRow0 = tid >> 3u, aOff = tid & 7u;
            uint blk = aOff >> 2u, o4 = aOff & 3u;
            uint bTok = tid >> 4u, bK4 = tid & 15u;
            uint wy = gl_LocalInvocationID.y >> 1u, wx = gl_LocalInvocationID.y & 1u;
            uint m0 = gl_WorkGroupID.x * 32u, t0 = gl_WorkGroupID.y * 32u;
            uint row0 = m0 + aRow0, row1 = row0 + 16u;
            uint k4Stride = pc.K >> 2u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            U16Buf WU0 = U16Buf(pc.wAddr + uint64_t(min(row0, pc.M - 1u)) * uint64_t(pc.rowBytes));
            U16Buf WU1 = U16Buf(pc.wAddr + uint64_t(min(row1, pc.M - 1u)) * uint64_t(pc.rowBytes));

            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matC =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

            for (uint kBase = 0u; kBase < pc.K; kBase += 64u) {
                uint bo16 = ((kBase >> 5u) + blk) * 9u;
                uint aBase0 = aRow0 * 72u + blk * 32u + o4 * 4u;
                if (row0 < pc.M) {
                    float d = fp16(uint(WU0.d[bo16]));
                    uint q01 = uint(WU0.d[bo16 + 1u + o4 * 2u]);
                    uint q23 = uint(WU0.d[bo16 + 2u + o4 * 2u]);
                    sA[aBase0 + 0u]  = float16_t(d * float(int(q01 & 15u) - 8));
                    sA[aBase0 + 1u]  = float16_t(d * float(int((q01 >> 8u) & 15u) - 8));
                    sA[aBase0 + 2u]  = float16_t(d * float(int(q23 & 15u) - 8));
                    sA[aBase0 + 3u]  = float16_t(d * float(int((q23 >> 8u) & 15u) - 8));
                    sA[aBase0 + 16u] = float16_t(d * float(int((q01 >> 4u) & 15u) - 8));
                    sA[aBase0 + 17u] = float16_t(d * float(int((q01 >> 12u) & 15u) - 8));
                    sA[aBase0 + 18u] = float16_t(d * float(int((q23 >> 4u) & 15u) - 8));
                    sA[aBase0 + 19u] = float16_t(d * float(int((q23 >> 12u) & 15u) - 8));
                } else {
                    sA[aBase0 + 0u] = float16_t(0.0); sA[aBase0 + 1u] = float16_t(0.0); sA[aBase0 + 2u] = float16_t(0.0); sA[aBase0 + 3u] = float16_t(0.0);
                    sA[aBase0 + 16u] = float16_t(0.0); sA[aBase0 + 17u] = float16_t(0.0); sA[aBase0 + 18u] = float16_t(0.0); sA[aBase0 + 19u] = float16_t(0.0);
                }
                uint aBase1 = (aRow0 + 16u) * 72u + blk * 32u + o4 * 4u;
                if (row1 < pc.M) {
                    float d = fp16(uint(WU1.d[bo16]));
                    uint q01 = uint(WU1.d[bo16 + 1u + o4 * 2u]);
                    uint q23 = uint(WU1.d[bo16 + 2u + o4 * 2u]);
                    sA[aBase1 + 0u]  = float16_t(d * float(int(q01 & 15u) - 8));
                    sA[aBase1 + 1u]  = float16_t(d * float(int((q01 >> 8u) & 15u) - 8));
                    sA[aBase1 + 2u]  = float16_t(d * float(int(q23 & 15u) - 8));
                    sA[aBase1 + 3u]  = float16_t(d * float(int((q23 >> 8u) & 15u) - 8));
                    sA[aBase1 + 16u] = float16_t(d * float(int((q01 >> 4u) & 15u) - 8));
                    sA[aBase1 + 17u] = float16_t(d * float(int((q01 >> 12u) & 15u) - 8));
                    sA[aBase1 + 18u] = float16_t(d * float(int((q23 >> 4u) & 15u) - 8));
                    sA[aBase1 + 19u] = float16_t(d * float(int((q23 >> 12u) & 15u) - 8));
                } else {
                    sA[aBase1 + 0u] = float16_t(0.0); sA[aBase1 + 1u] = float16_t(0.0); sA[aBase1 + 2u] = float16_t(0.0); sA[aBase1 + 3u] = float16_t(0.0);
                    sA[aBase1 + 16u] = float16_t(0.0); sA[aBase1 + 17u] = float16_t(0.0); sA[aBase1 + 18u] = float16_t(0.0); sA[aBase1 + 19u] = float16_t(0.0);
                }
        """ + Coop32LoadBAndMma + """
            }
        """ + Coop32WriteOut + "\n}";

    // High-occupancy 2-warp (64-thread) 16x32x64 Tensor Core GEMM for M <= 1024 (256 WGs on M=1024, N=128 -> 2 WGs/SM on RTX 4090!).
    private const string Coop16x32Header = """
        #version 450
        #extension GL_EXT_buffer_reference : require
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
        #extension GL_KHR_memory_scope_semantics : require
        #extension GL_KHR_cooperative_matrix : require

        layout(buffer_reference, std430, buffer_reference_align = 4) buffer FloatBuf { float d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 16) buffer Vec4Buf { vec4 d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 4) buffer UIntBuf { uint d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer SByteBuf { int8_t d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 2) buffer U16Buf { uint16_t d[]; };
        float fp16(uint h) { return unpackHalf2x16(h).x; }

        layout(local_size_x = 32, local_size_y = 2, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint64_t wAddr, xAddr, yAddr, biasAddr; uint K, M, N, rowBytes; } pc;
        shared float16_t sA[16 * 72];
        shared float16_t sB[32 * 72];
        shared float sC[16 * 36];
        """;

    private const string Coop16x32LoadBAndMma = """
                for (uint rt = 0u; rt < 8u; rt++) {
                    uint nLoc = bTok + rt * 4u;
                    uint tGlob = t0 + nLoc;
                    vec4 xv = (tGlob < pc.N) ? XV.d[tGlob * k4Stride + (kBase >> 2u) + bK4] : vec4(0.0);
                    uint bOff = nLoc * 72u + bK4 * 4u;
                    sB[bOff + 0u] = float16_t(xv.x);
                    sB[bOff + 1u] = float16_t(xv.y);
                    sB[bOff + 2u] = float16_t(xv.z);
                    sB[bOff + 3u] = float16_t(xv.w);
                }
                barrier();
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> matA;
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> matB;
                uint bOffMma = wx * 16u * 72u;
                coopMatLoad(matA, sA, 0u,  72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma,       72u, gl_CooperativeMatrixLayoutColumnMajor);
                matC = coopMatMulAdd(matA, matB, matC);
                coopMatLoad(matA, sA, 16u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma + 16u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                matC = coopMatMulAdd(matA, matB, matC);
                coopMatLoad(matA, sA, 32u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma + 32u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                matC = coopMatMulAdd(matA, matB, matC);
                coopMatLoad(matA, sA, 48u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma + 48u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                matC = coopMatMulAdd(matA, matB, matC);
                barrier();
        """;

    private const string Coop16x32WriteOut = """
            coopMatStore(matC, sC, wx * 16u, 36u, gl_CooperativeMatrixLayoutRowMajor);
            barrier();
            FloatBuf Y = FloatBuf(pc.yAddr);
            uint wRow = tid & 15u;
            uint wCol = tid >> 4u;
            uint outRow = m0 + wRow;
            if (outRow < pc.M) {
                float bias = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[outRow] : 0.0;
                for (uint c = wCol; c < 32u; c += 4u) {
                    uint tOut = t0 + c;
                    if (tOut < pc.N) Y.d[tOut * pc.M + outRow] = sC[wRow * 36u + c] + bias;
                }
            }
        """;

    private static string BuildMatMulCoop16x32Q4K() => Coop16x32Header + """

        void main() {
            uint tid = gl_LocalInvocationID.y * 32u + gl_LocalInvocationID.x;
            uint aRow0 = tid >> 3u, aOff = tid & 7u;
            uint bTok = tid >> 4u, bK4 = tid & 15u;
            uint wx = gl_LocalInvocationID.y;
            uint m0 = gl_WorkGroupID.x * 16u, t0 = gl_WorkGroupID.y * 32u;
            uint row0 = m0 + aRow0, row1 = row0 + 8u;
            uint k4Stride = pc.K >> 2u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            UIntBuf WU0 = UIntBuf(pc.wAddr + uint64_t(min(row0, pc.M - 1u)) * uint64_t(pc.rowBytes));
            UIntBuf WU1 = UIntBuf(pc.wAddr + uint64_t(min(row1, pc.M - 1u)) * uint64_t(pc.rowBytes));

            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matC =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

            uint nb = pc.K >> 8u;
            for (uint bi = 0u; bi < nb; bi++) {
                uint boU = bi * 36u;
                float d0 = 0.0, dm0 = 0.0, d1 = 0.0, dm1 = 0.0;
                uint sc0_0 = 0u, sc1_0 = 0u, sc2_0 = 0u, sc0_1 = 0u, sc1_1 = 0u, sc2_1 = 0u;
                if (row0 < pc.M) {
                    uint hd = WU0.d[boU]; d0 = fp16(hd & 0xFFFFu); dm0 = fp16(hd >> 16u);
                    sc0_0 = WU0.d[boU + 1u]; sc1_0 = WU0.d[boU + 2u]; sc2_0 = WU0.d[boU + 3u];
                }
                if (row1 < pc.M) {
                    uint hd = WU1.d[boU]; d1 = fp16(hd & 0xFFFFu); dm1 = fp16(hd >> 16u);
                    sc0_1 = WU1.d[boU + 1u]; sc1_1 = WU1.d[boU + 2u]; sc2_1 = WU1.d[boU + 3u];
                }
                for (uint j = 0u; j < 4u; j++) {
                    uint kBase = (bi << 8u) + (j << 6u);
                    uint aBase0 = aRow0 * 72u + aOff * 4u;
                    if (row0 < pc.M) {
                        float sLo, mLo, sHi, mHi;
                        if (j < 2u) {
                            uint sh0 = j * 16u, sh1 = sh0 + 8u;
                            sLo = float((sc0_0 >> sh0) & 63u); mLo = float((sc1_0 >> sh0) & 63u);
                            sHi = float((sc0_0 >> sh1) & 63u); mHi = float((sc1_0 >> sh1) & 63u);
                        } else {
                            uint sh0 = (j - 2u) * 16u, sh1 = sh0 + 8u;
                            uint b0 = (sc2_0 >> sh0) & 255u, b1 = (sc0_0 >> sh0) & 255u, b2 = (sc1_0 >> sh0) & 255u;
                            sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u)); mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                            uint c0 = (sc2_0 >> sh1) & 255u, c1 = (sc0_0 >> sh1) & 255u, c2 = (sc1_0 >> sh1) & 255u;
                            sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u)); mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                        }
                        float dsLo = d0 * sLo, dnLo = dm0 * mLo, dsHi = d0 * sHi, dnHi = dm0 * mHi;
                        uint q = WU0.d[boU + 4u + j * 8u + aOff];
                        sA[aBase0 + 0u]  = float16_t(dsLo * float(q & 15u) - dnLo);
                        sA[aBase0 + 1u]  = float16_t(dsLo * float((q >> 8u) & 15u) - dnLo);
                        sA[aBase0 + 2u]  = float16_t(dsLo * float((q >> 16u) & 15u) - dnLo);
                        sA[aBase0 + 3u]  = float16_t(dsLo * float((q >> 24u) & 15u) - dnLo);
                        sA[aBase0 + 32u] = float16_t(dsHi * float((q >> 4u) & 15u) - dnHi);
                        sA[aBase0 + 33u] = float16_t(dsHi * float((q >> 12u) & 15u) - dnHi);
                        sA[aBase0 + 34u] = float16_t(dsHi * float((q >> 20u) & 15u) - dnHi);
                        sA[aBase0 + 35u] = float16_t(dsHi * float((q >> 28u) & 15u) - dnHi);
                    } else {
                        sA[aBase0 + 0u] = float16_t(0.0); sA[aBase0 + 1u] = float16_t(0.0); sA[aBase0 + 2u] = float16_t(0.0); sA[aBase0 + 3u] = float16_t(0.0);
                        sA[aBase0 + 32u] = float16_t(0.0); sA[aBase0 + 33u] = float16_t(0.0); sA[aBase0 + 34u] = float16_t(0.0); sA[aBase0 + 35u] = float16_t(0.0);
                    }
                    uint aBase1 = (aRow0 + 8u) * 72u + aOff * 4u;
                    if (row1 < pc.M) {
                        float sLo, mLo, sHi, mHi;
                        if (j < 2u) {
                            uint sh0 = j * 16u, sh1 = sh0 + 8u;
                            sLo = float((sc0_1 >> sh0) & 63u); mLo = float((sc1_1 >> sh0) & 63u);
                            sHi = float((sc0_1 >> sh1) & 63u); mHi = float((sc1_1 >> sh1) & 63u);
                        } else {
                            uint sh0 = (j - 2u) * 16u, sh1 = sh0 + 8u;
                            uint b0 = (sc2_1 >> sh0) & 255u, b1 = (sc0_1 >> sh0) & 255u, b2 = (sc1_1 >> sh0) & 255u;
                            sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u)); mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                            uint c0 = (sc2_1 >> sh1) & 255u, c1 = (sc0_1 >> sh1) & 255u, c2 = (sc1_1 >> sh1) & 255u;
                            sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u)); mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                        }
                        float dsLo = d1 * sLo, dnLo = dm1 * mLo, dsHi = d1 * sHi, dnHi = dm1 * mHi;
                        uint q = WU1.d[boU + 4u + j * 8u + aOff];
                        sA[aBase1 + 0u]  = float16_t(dsLo * float(q & 15u) - dnLo);
                        sA[aBase1 + 1u]  = float16_t(dsLo * float((q >> 8u) & 15u) - dnLo);
                        sA[aBase1 + 2u]  = float16_t(dsLo * float((q >> 16u) & 15u) - dnLo);
                        sA[aBase1 + 3u]  = float16_t(dsLo * float((q >> 24u) & 15u) - dnLo);
                        sA[aBase1 + 32u] = float16_t(dsHi * float((q >> 4u) & 15u) - dnHi);
                        sA[aBase1 + 33u] = float16_t(dsHi * float((q >> 12u) & 15u) - dnHi);
                        sA[aBase1 + 34u] = float16_t(dsHi * float((q >> 20u) & 15u) - dnHi);
                        sA[aBase1 + 35u] = float16_t(dsHi * float((q >> 28u) & 15u) - dnHi);
                    } else {
                        sA[aBase1 + 0u] = float16_t(0.0); sA[aBase1 + 1u] = float16_t(0.0); sA[aBase1 + 2u] = float16_t(0.0); sA[aBase1 + 3u] = float16_t(0.0);
                        sA[aBase1 + 32u] = float16_t(0.0); sA[aBase1 + 33u] = float16_t(0.0); sA[aBase1 + 34u] = float16_t(0.0); sA[aBase1 + 35u] = float16_t(0.0);
                    }
        """ + Coop16x32LoadBAndMma + """
                }
            }
        """ + Coop16x32WriteOut + "\n}";

    private static string BuildMatMulCoop16x32Q6K() => Coop16x32Header + """

        void main() {
            uint tid = gl_LocalInvocationID.y * 32u + gl_LocalInvocationID.x;
            uint aRow0 = tid >> 3u, aOff = tid & 7u;
            uint bTok = tid >> 4u, bK4 = tid & 15u;
            uint wx = gl_LocalInvocationID.y;
            uint m0 = gl_WorkGroupID.x * 16u, t0 = gl_WorkGroupID.y * 32u;
            uint row0 = m0 + aRow0, row1 = row0 + 8u;
            uint k4Stride = pc.K >> 2u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint64_t rb0 = pc.wAddr + uint64_t(min(row0, pc.M - 1u)) * uint64_t(pc.rowBytes);
            uint64_t rb1 = pc.wAddr + uint64_t(min(row1, pc.M - 1u)) * uint64_t(pc.rowBytes);
            U16Buf WU0 = U16Buf(rb0); SByteBuf WS0 = SByteBuf(rb0);
            U16Buf WU1 = U16Buf(rb1); SByteBuf WS1 = SByteBuf(rb1);

            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matC =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

            uint nb = pc.K >> 8u;
            uint isHalf = aOff >> 2u;
            uint l0 = aOff * 2u;
            for (uint bi = 0u; bi < nb; bi++) {
                uint bo16 = bi * 105u;
                float d0 = (row0 < pc.M) ? fp16(uint(WU0.d[bo16 + 104u])) : 0.0;
                float d1 = (row1 < pc.M) ? fp16(uint(WU1.d[bo16 + 104u])) : 0.0;
                for (uint h64 = 0u; h64 < 4u; h64++) {
                    uint kBase = (bi << 8u) + (h64 << 6u);
                    uint n = h64 >> 1u, half64 = h64 & 1u;
                    uint qlBase = bo16 + n * 32u + l0;
                    uint qhBase = bo16 + 64u + n * 16u + l0;
                    uint shQl = half64 * 4u, shQh0 = half64 * 4u, shQh1 = shQh0 + 2u;
                    uint scBase0 = bi * 210u + 192u + n * 8u + half64 * 4u + isHalf;
                    uint scBase1 = scBase0 + 2u;

                    uint aBase0 = aRow0 * 72u + aOff * 4u;
                    if (row0 < pc.M) {
                        float ds0 = d0 * float(WS0.d[scBase0]), ds1 = d0 * float(WS0.d[scBase1]);
                        uint ql0A = uint(WU0.d[qlBase]),      ql0B = uint(WU0.d[qlBase + 1u]);
                        uint ql1A = uint(WU0.d[qlBase + 16u]), ql1B = uint(WU0.d[qlBase + 17u]);
                        uint qhA  = uint(WU0.d[qhBase]),      qhB  = uint(WU0.d[qhBase + 1u]);
                        sA[aBase0 + 0u]  = float16_t(ds0 * float(int(((ql0A >> shQl) & 15u)        | (((qhA >> shQh0) & 3u) << 4u)) - 32));
                        sA[aBase0 + 1u]  = float16_t(ds0 * float(int(((ql0A >> (shQl + 8u)) & 15u) | (((qhA >> (shQh0 + 8u)) & 3u) << 4u)) - 32));
                        sA[aBase0 + 2u]  = float16_t(ds0 * float(int(((ql0B >> shQl) & 15u)        | (((qhB >> shQh0) & 3u) << 4u)) - 32));
                        sA[aBase0 + 3u]  = float16_t(ds0 * float(int(((ql0B >> (shQl + 8u)) & 15u) | (((qhB >> (shQh0 + 8u)) & 3u) << 4u)) - 32));
                        sA[aBase0 + 32u] = float16_t(ds1 * float(int(((ql1A >> shQl) & 15u)        | (((qhA >> shQh1) & 3u) << 4u)) - 32));
                        sA[aBase0 + 33u] = float16_t(ds1 * float(int(((ql1A >> (shQl + 8u)) & 15u) | (((qhA >> (shQh1 + 8u)) & 3u) << 4u)) - 32));
                        sA[aBase0 + 34u] = float16_t(ds1 * float(int(((ql1B >> shQl) & 15u)        | (((qhB >> shQh1) & 3u) << 4u)) - 32));
                        sA[aBase0 + 35u] = float16_t(ds1 * float(int(((ql1B >> (shQl + 8u)) & 15u) | (((qhB >> (shQh1 + 8u)) & 3u) << 4u)) - 32));
                    } else {
                        sA[aBase0 + 0u] = float16_t(0.0); sA[aBase0 + 1u] = float16_t(0.0); sA[aBase0 + 2u] = float16_t(0.0); sA[aBase0 + 3u] = float16_t(0.0);
                        sA[aBase0 + 32u] = float16_t(0.0); sA[aBase0 + 33u] = float16_t(0.0); sA[aBase0 + 34u] = float16_t(0.0); sA[aBase0 + 35u] = float16_t(0.0);
                    }
                    uint aBase1 = (aRow0 + 8u) * 72u + aOff * 4u;
                    if (row1 < pc.M) {
                        float ds0 = d1 * float(WS1.d[scBase0]), ds1 = d1 * float(WS1.d[scBase1]);
                        uint ql0A = uint(WU1.d[qlBase]),      ql0B = uint(WU1.d[qlBase + 1u]);
                        uint ql1A = uint(WU1.d[qlBase + 16u]), ql1B = uint(WU1.d[qlBase + 17u]);
                        uint qhA  = uint(WU1.d[qhBase]),      qhB  = uint(WU1.d[qhBase + 1u]);
                        sA[aBase1 + 0u]  = float16_t(ds0 * float(int(((ql0A >> shQl) & 15u)        | (((qhA >> shQh0) & 3u) << 4u)) - 32));
                        sA[aBase1 + 1u]  = float16_t(ds0 * float(int(((ql0A >> (shQl + 8u)) & 15u) | (((qhA >> (shQh0 + 8u)) & 3u) << 4u)) - 32));
                        sA[aBase1 + 2u]  = float16_t(ds0 * float(int(((ql0B >> shQl) & 15u)        | (((qhB >> shQh0) & 3u) << 4u)) - 32));
                        sA[aBase1 + 3u]  = float16_t(ds0 * float(int(((ql0B >> (shQl + 8u)) & 15u) | (((qhB >> (shQh0 + 8u)) & 3u) << 4u)) - 32));
                        sA[aBase1 + 32u] = float16_t(ds1 * float(int(((ql1A >> shQl) & 15u)        | (((qhA >> shQh1) & 3u) << 4u)) - 32));
                        sA[aBase1 + 33u] = float16_t(ds1 * float(int(((ql1A >> (shQl + 8u)) & 15u) | (((qhA >> (shQh1 + 8u)) & 3u) << 4u)) - 32));
                        sA[aBase1 + 34u] = float16_t(ds1 * float(int(((ql1B >> shQl) & 15u)        | (((qhB >> shQh1) & 3u) << 4u)) - 32));
                        sA[aBase1 + 35u] = float16_t(ds1 * float(int(((ql1B >> (shQl + 8u)) & 15u) | (((qhB >> (shQh1 + 8u)) & 3u) << 4u)) - 32));
                    } else {
                        sA[aBase1 + 0u] = float16_t(0.0); sA[aBase1 + 1u] = float16_t(0.0); sA[aBase1 + 2u] = float16_t(0.0); sA[aBase1 + 3u] = float16_t(0.0);
                        sA[aBase1 + 32u] = float16_t(0.0); sA[aBase1 + 33u] = float16_t(0.0); sA[aBase1 + 34u] = float16_t(0.0); sA[aBase1 + 35u] = float16_t(0.0);
                    }
        """ + Coop16x32LoadBAndMma + """
                }
            }
        """ + Coop16x32WriteOut + "\n}";

    private static string BuildMatMulCoop16x32Q5_0() => Coop16x32Header + """

        void main() {
            uint tid = gl_LocalInvocationID.y * 32u + gl_LocalInvocationID.x;
            uint aRow0 = tid >> 3u, aOff = tid & 7u;
            uint blk = aOff >> 2u, o4 = aOff & 3u;
            uint bTok = tid >> 4u, bK4 = tid & 15u;
            uint wx = gl_LocalInvocationID.y;
            uint m0 = gl_WorkGroupID.x * 16u, t0 = gl_WorkGroupID.y * 32u;
            uint row0 = m0 + aRow0, row1 = row0 + 8u;
            uint k4Stride = pc.K >> 2u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            U16Buf WU0 = U16Buf(pc.wAddr + uint64_t(min(row0, pc.M - 1u)) * uint64_t(pc.rowBytes));
            U16Buf WU1 = U16Buf(pc.wAddr + uint64_t(min(row1, pc.M - 1u)) * uint64_t(pc.rowBytes));

            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matC =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

            for (uint kBase = 0u; kBase < pc.K; kBase += 64u) {
                uint bo16 = ((kBase >> 5u) + blk) * 11u;
                uint aBase0 = aRow0 * 72u + blk * 32u + o4 * 4u;
                if (row0 < pc.M) {
                    float d = fp16(uint(WU0.d[bo16]));
                    uint qhLo = uint(WU0.d[bo16 + 1u]) >> (o4 * 4u);
                    uint qhHi = uint(WU0.d[bo16 + 2u]) >> (o4 * 4u);
                    uint q01  = uint(WU0.d[bo16 + 3u + o4 * 2u]);
                    uint q23  = uint(WU0.d[bo16 + 4u + o4 * 2u]);
                    sA[aBase0 + 0u]  = float16_t(d * float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16));
                    sA[aBase0 + 1u]  = float16_t(d * float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 2u]  = float16_t(d * float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 3u]  = float16_t(d * float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 16u] = float16_t(d * float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16));
                    sA[aBase0 + 17u] = float16_t(d * float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 18u] = float16_t(d * float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 19u] = float16_t(d * float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                } else {
                    sA[aBase0 + 0u] = float16_t(0.0); sA[aBase0 + 1u] = float16_t(0.0); sA[aBase0 + 2u] = float16_t(0.0); sA[aBase0 + 3u] = float16_t(0.0);
                    sA[aBase0 + 16u] = float16_t(0.0); sA[aBase0 + 17u] = float16_t(0.0); sA[aBase0 + 18u] = float16_t(0.0); sA[aBase0 + 19u] = float16_t(0.0);
                }
                uint aBase1 = (aRow0 + 8u) * 72u + blk * 32u + o4 * 4u;
                if (row1 < pc.M) {
                    float d = fp16(uint(WU1.d[bo16]));
                    uint qhLo = uint(WU1.d[bo16 + 1u]) >> (o4 * 4u);
                    uint qhHi = uint(WU1.d[bo16 + 2u]) >> (o4 * 4u);
                    uint q01  = uint(WU1.d[bo16 + 3u + o4 * 2u]);
                    uint q23  = uint(WU1.d[bo16 + 4u + o4 * 2u]);
                    sA[aBase1 + 0u]  = float16_t(d * float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16));
                    sA[aBase1 + 1u]  = float16_t(d * float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 2u]  = float16_t(d * float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 3u]  = float16_t(d * float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 16u] = float16_t(d * float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16));
                    sA[aBase1 + 17u] = float16_t(d * float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 18u] = float16_t(d * float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 19u] = float16_t(d * float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                } else {
                    sA[aBase1 + 0u] = float16_t(0.0); sA[aBase1 + 1u] = float16_t(0.0); sA[aBase1 + 2u] = float16_t(0.0); sA[aBase1 + 3u] = float16_t(0.0);
                    sA[aBase1 + 16u] = float16_t(0.0); sA[aBase1 + 17u] = float16_t(0.0); sA[aBase1 + 18u] = float16_t(0.0); sA[aBase1 + 19u] = float16_t(0.0);
                }
        """ + Coop16x32LoadBAndMma + """
            }
        """ + Coop16x32WriteOut + "\n}";

    // Fused Prefill Gate + Up + Activation (SwiGLU / GeGLU) 32x32x64 Tensor Core shaders:
    // loads X ONCE into sB, eliminates intermediate Gate/Up VRAM traffic, elem_op dispatch, and 1 barrier per layer!
    private const string Coop32GateUpHeader = """
        #version 450
        #extension GL_EXT_buffer_reference : require
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
        #extension GL_KHR_memory_scope_semantics : require
        #extension GL_KHR_cooperative_matrix : require

        layout(buffer_reference, std430, buffer_reference_align = 4) buffer FloatBuf { float d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 16) buffer Vec4Buf { vec4 d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 4) buffer UIntBuf { uint d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 2) buffer U16Buf { uint16_t d[]; };
        float fp16(uint h) { return unpackHalf2x16(h).x; }
        float silu(float x) { return x / (1.0 + exp(-x)); }
        float gelu_tanh(float x) { return 0.5 * x * (1.0 + tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x))); }

        layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint64_t wGateAddr, wUpAddr, xAddr, yAddr; uint K, M, N, rowBytes, actMode; } pc;
        shared float16_t sA[32 * 72];
        shared float16_t sB[32 * 72];
        shared float sG[32 * 36];
        shared float sU[32 * 36];
        """;

    private const string Coop32GateUpWriteOut = """
            coopMatStore(matG, sG, wy * 16u * 36u + wx * 16u, 36u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatStore(matU, sU, wy * 16u * 36u + wx * 16u, 36u, gl_CooperativeMatrixLayoutRowMajor);
            barrier();
            FloatBuf Y = FloatBuf(pc.yAddr);
            uint wRow = tid & 31u;
            uint wCol = tid >> 5u;
            uint outRow = m0 + wRow;
            if (outRow < pc.M) {
                for (uint c = wCol; c < 32u; c += 4u) {
                    uint tOut = t0 + c;
                    if (tOut < pc.N) {
                        float g = sG[wRow * 36u + c];
                        float u = sU[wRow * 36u + c];
                        Y.d[tOut * pc.M + outRow] = ((pc.actMode == 0u) ? silu(g) : gelu_tanh(g)) * u;
                    }
                }
            }
        """;

    private static string BuildMatMulCoop32GateUpQ4K() => Coop32GateUpHeader + """

        void main() {
            uint tid = gl_LocalInvocationID.y * 32u + gl_LocalInvocationID.x;
            uint aRow0 = tid >> 3u, aOff = tid & 7u;
            uint bTok = tid >> 4u, bK4 = tid & 15u;
            uint wy = gl_LocalInvocationID.y >> 1u, wx = gl_LocalInvocationID.y & 1u;
            uint m0 = gl_WorkGroupID.x * 32u, t0 = gl_WorkGroupID.y * 32u;
            uint row0 = m0 + aRow0, row1 = row0 + 16u;
            uint k4Stride = pc.K >> 2u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint64_t rOff0 = uint64_t(min(row0, pc.M - 1u)) * uint64_t(pc.rowBytes);
            uint64_t rOff1 = uint64_t(min(row1, pc.M - 1u)) * uint64_t(pc.rowBytes);
            UIntBuf WG0 = UIntBuf(pc.wGateAddr + rOff0), WG1 = UIntBuf(pc.wGateAddr + rOff1);
            UIntBuf WU0 = UIntBuf(pc.wUpAddr   + rOff0), WU1 = UIntBuf(pc.wUpAddr   + rOff1);

            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matG =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matU =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> matA;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> matB;
            uint aOffMma = wy * 16u * 72u;
            uint bOffMma = wx * 16u * 72u;

            uint nb = pc.K >> 8u;
            for (uint bi = 0u; bi < nb; bi++) {
                uint boU = bi * 36u;
                float gd0 = 0.0, gdm0 = 0.0, gd1 = 0.0, gdm1 = 0.0;
                uint gsc0_0 = 0u, gsc1_0 = 0u, gsc2_0 = 0u, gsc0_1 = 0u, gsc1_1 = 0u, gsc2_1 = 0u;
                float ud0 = 0.0, udm0 = 0.0, ud1 = 0.0, udm1 = 0.0;
                uint usc0_0 = 0u, usc1_0 = 0u, usc2_0 = 0u, usc0_1 = 0u, usc1_1 = 0u, usc2_1 = 0u;
                if (row0 < pc.M) {
                    uint hd = WG0.d[boU]; gd0 = fp16(hd & 0xFFFFu); gdm0 = fp16(hd >> 16u);
                    gsc0_0 = WG0.d[boU + 1u]; gsc1_0 = WG0.d[boU + 2u]; gsc2_0 = WG0.d[boU + 3u];
                    hd = WU0.d[boU]; ud0 = fp16(hd & 0xFFFFu); udm0 = fp16(hd >> 16u);
                    usc0_0 = WU0.d[boU + 1u]; usc1_0 = WU0.d[boU + 2u]; usc2_0 = WU0.d[boU + 3u];
                }
                if (row1 < pc.M) {
                    uint hd = WG1.d[boU]; gd1 = fp16(hd & 0xFFFFu); gdm1 = fp16(hd >> 16u);
                    gsc0_1 = WG1.d[boU + 1u]; gsc1_1 = WG1.d[boU + 2u]; gsc2_1 = WG1.d[boU + 3u];
                    hd = WU1.d[boU]; ud1 = fp16(hd & 0xFFFFu); udm1 = fp16(hd >> 16u);
                    usc0_1 = WU1.d[boU + 1u]; usc1_1 = WU1.d[boU + 2u]; usc2_1 = WU1.d[boU + 3u];
                }
                for (uint j = 0u; j < 4u; j++) {
                    uint kBase = (bi << 8u) + (j << 6u);
                    // Load X into sB ONCE conflict-free [N, K] for both Gate and Up!
                    for (uint rt = 0u; rt < 4u; rt++) {
                        uint nLoc = bTok + rt * 8u;
                        uint tGlob = t0 + nLoc;
                        vec4 xv = (tGlob < pc.N) ? XV.d[tGlob * k4Stride + (kBase >> 2u) + bK4] : vec4(0.0);
                        uint bOff = nLoc * 72u + bK4 * 4u;
                        sB[bOff + 0u] = float16_t(xv.x);
                        sB[bOff + 1u] = float16_t(xv.y);
                        sB[bOff + 2u] = float16_t(xv.z);
                        sB[bOff + 3u] = float16_t(xv.w);
                    }

                    // 1. Dequantize Gate weights into sA -> matG
                    uint aBase0 = aRow0 * 72u + aOff * 4u;
                    if (row0 < pc.M) {
                        float sLo, mLo, sHi, mHi;
                        if (j < 2u) {
                            uint sh0 = j * 16u, sh1 = sh0 + 8u;
                            sLo = float((gsc0_0 >> sh0) & 63u); mLo = float((gsc1_0 >> sh0) & 63u);
                            sHi = float((gsc0_0 >> sh1) & 63u); mHi = float((gsc1_0 >> sh1) & 63u);
                        } else {
                            uint sh0 = (j - 2u) * 16u, sh1 = sh0 + 8u;
                            uint b0 = (gsc2_0 >> sh0) & 255u, b1 = (gsc0_0 >> sh0) & 255u, b2 = (gsc1_0 >> sh0) & 255u;
                            sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u)); mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                            uint c0 = (gsc2_0 >> sh1) & 255u, c1 = (gsc0_0 >> sh1) & 255u, c2 = (gsc1_0 >> sh1) & 255u;
                            sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u)); mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                        }
                        float dsLo = gd0 * sLo, dnLo = gdm0 * mLo, dsHi = gd0 * sHi, dnHi = gdm0 * mHi;
                        uint q = WG0.d[boU + 4u + j * 8u + aOff];
                        sA[aBase0 + 0u]  = float16_t(dsLo * float(q & 15u) - dnLo);
                        sA[aBase0 + 1u]  = float16_t(dsLo * float((q >> 8u) & 15u) - dnLo);
                        sA[aBase0 + 2u]  = float16_t(dsLo * float((q >> 16u) & 15u) - dnLo);
                        sA[aBase0 + 3u]  = float16_t(dsLo * float((q >> 24u) & 15u) - dnLo);
                        sA[aBase0 + 32u] = float16_t(dsHi * float((q >> 4u) & 15u) - dnHi);
                        sA[aBase0 + 33u] = float16_t(dsHi * float((q >> 12u) & 15u) - dnHi);
                        sA[aBase0 + 34u] = float16_t(dsHi * float((q >> 20u) & 15u) - dnHi);
                        sA[aBase0 + 35u] = float16_t(dsHi * float((q >> 28u) & 15u) - dnHi);
                    } else {
                        sA[aBase0 + 0u] = float16_t(0.0); sA[aBase0 + 1u] = float16_t(0.0); sA[aBase0 + 2u] = float16_t(0.0); sA[aBase0 + 3u] = float16_t(0.0);
                        sA[aBase0 + 32u] = float16_t(0.0); sA[aBase0 + 33u] = float16_t(0.0); sA[aBase0 + 34u] = float16_t(0.0); sA[aBase0 + 35u] = float16_t(0.0);
                    }
                    uint aBase1 = (aRow0 + 16u) * 72u + aOff * 4u;
                    if (row1 < pc.M) {
                        float sLo, mLo, sHi, mHi;
                        if (j < 2u) {
                            uint sh0 = j * 16u, sh1 = sh0 + 8u;
                            sLo = float((gsc0_1 >> sh0) & 63u); mLo = float((gsc1_1 >> sh0) & 63u);
                            sHi = float((gsc0_1 >> sh1) & 63u); mHi = float((gsc1_1 >> sh1) & 63u);
                        } else {
                            uint sh0 = (j - 2u) * 16u, sh1 = sh0 + 8u;
                            uint b0 = (gsc2_1 >> sh0) & 255u, b1 = (gsc0_1 >> sh0) & 255u, b2 = (gsc1_1 >> sh0) & 255u;
                            sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u)); mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                            uint c0 = (gsc2_1 >> sh1) & 255u, c1 = (gsc0_1 >> sh1) & 255u, c2 = (gsc1_1 >> sh1) & 255u;
                            sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u)); mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                        }
                        float dsLo = gd1 * sLo, dnLo = gdm1 * mLo, dsHi = gd1 * sHi, dnHi = gdm1 * mHi;
                        uint q = WG1.d[boU + 4u + j * 8u + aOff];
                        sA[aBase1 + 0u]  = float16_t(dsLo * float(q & 15u) - dnLo);
                        sA[aBase1 + 1u]  = float16_t(dsLo * float((q >> 8u) & 15u) - dnLo);
                        sA[aBase1 + 2u]  = float16_t(dsLo * float((q >> 16u) & 15u) - dnLo);
                        sA[aBase1 + 3u]  = float16_t(dsLo * float((q >> 24u) & 15u) - dnLo);
                        sA[aBase1 + 32u] = float16_t(dsHi * float((q >> 4u) & 15u) - dnHi);
                        sA[aBase1 + 33u] = float16_t(dsHi * float((q >> 12u) & 15u) - dnHi);
                        sA[aBase1 + 34u] = float16_t(dsHi * float((q >> 20u) & 15u) - dnHi);
                        sA[aBase1 + 35u] = float16_t(dsHi * float((q >> 28u) & 15u) - dnHi);
                    } else {
                        sA[aBase1 + 0u] = float16_t(0.0); sA[aBase1 + 1u] = float16_t(0.0); sA[aBase1 + 2u] = float16_t(0.0); sA[aBase1 + 3u] = float16_t(0.0);
                        sA[aBase1 + 32u] = float16_t(0.0); sA[aBase1 + 33u] = float16_t(0.0); sA[aBase1 + 34u] = float16_t(0.0); sA[aBase1 + 35u] = float16_t(0.0);
                    }
                    barrier();
                    coopMatLoad(matA, sA, aOffMma,       72u, gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(matB, sB, bOffMma,       72u, gl_CooperativeMatrixLayoutColumnMajor);
                    matG = coopMatMulAdd(matA, matB, matG);
                    coopMatLoad(matA, sA, aOffMma + 16u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(matB, sB, bOffMma + 16u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                    matG = coopMatMulAdd(matA, matB, matG);
                    coopMatLoad(matA, sA, aOffMma + 32u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(matB, sB, bOffMma + 32u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                    matG = coopMatMulAdd(matA, matB, matG);
                    coopMatLoad(matA, sA, aOffMma + 48u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(matB, sB, bOffMma + 48u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                    matG = coopMatMulAdd(matA, matB, matG);
                    barrier();

                    // 2. Dequantize Up weights into sA -> matU (reusing sB in SMEM!)
                    if (row0 < pc.M) {
                        float sLo, mLo, sHi, mHi;
                        if (j < 2u) {
                            uint sh0 = j * 16u, sh1 = sh0 + 8u;
                            sLo = float((usc0_0 >> sh0) & 63u); mLo = float((usc1_0 >> sh0) & 63u);
                            sHi = float((usc0_0 >> sh1) & 63u); mHi = float((usc1_0 >> sh1) & 63u);
                        } else {
                            uint sh0 = (j - 2u) * 16u, sh1 = sh0 + 8u;
                            uint b0 = (usc2_0 >> sh0) & 255u, b1 = (usc0_0 >> sh0) & 255u, b2 = (usc1_0 >> sh0) & 255u;
                            sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u)); mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                            uint c0 = (usc2_0 >> sh1) & 255u, c1 = (usc0_0 >> sh1) & 255u, c2 = (usc1_0 >> sh1) & 255u;
                            sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u)); mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                        }
                        float dsLo = ud0 * sLo, dnLo = udm0 * mLo, dsHi = ud0 * sHi, dnHi = udm0 * mHi;
                        uint q = WU0.d[boU + 4u + j * 8u + aOff];
                        sA[aBase0 + 0u]  = float16_t(dsLo * float(q & 15u) - dnLo);
                        sA[aBase0 + 1u]  = float16_t(dsLo * float((q >> 8u) & 15u) - dnLo);
                        sA[aBase0 + 2u]  = float16_t(dsLo * float((q >> 16u) & 15u) - dnLo);
                        sA[aBase0 + 3u]  = float16_t(dsLo * float((q >> 24u) & 15u) - dnLo);
                        sA[aBase0 + 32u] = float16_t(dsHi * float((q >> 4u) & 15u) - dnHi);
                        sA[aBase0 + 33u] = float16_t(dsHi * float((q >> 12u) & 15u) - dnHi);
                        sA[aBase0 + 34u] = float16_t(dsHi * float((q >> 20u) & 15u) - dnHi);
                        sA[aBase0 + 35u] = float16_t(dsHi * float((q >> 28u) & 15u) - dnHi);
                    } else {
                        sA[aBase0 + 0u] = float16_t(0.0); sA[aBase0 + 1u] = float16_t(0.0); sA[aBase0 + 2u] = float16_t(0.0); sA[aBase0 + 3u] = float16_t(0.0);
                        sA[aBase0 + 32u] = float16_t(0.0); sA[aBase0 + 33u] = float16_t(0.0); sA[aBase0 + 34u] = float16_t(0.0); sA[aBase0 + 35u] = float16_t(0.0);
                    }
                    if (row1 < pc.M) {
                        float sLo, mLo, sHi, mHi;
                        if (j < 2u) {
                            uint sh0 = j * 16u, sh1 = sh0 + 8u;
                            sLo = float((usc0_1 >> sh0) & 63u); mLo = float((usc1_1 >> sh0) & 63u);
                            sHi = float((usc0_1 >> sh1) & 63u); mHi = float((usc1_1 >> sh1) & 63u);
                        } else {
                            uint sh0 = (j - 2u) * 16u, sh1 = sh0 + 8u;
                            uint b0 = (usc2_1 >> sh0) & 255u, b1 = (usc0_1 >> sh0) & 255u, b2 = (usc1_1 >> sh0) & 255u;
                            sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u)); mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                            uint c0 = (usc2_1 >> sh1) & 255u, c1 = (usc0_1 >> sh1) & 255u, c2 = (usc1_1 >> sh1) & 255u;
                            sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u)); mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                        }
                        float dsLo = ud1 * sLo, dnLo = udm1 * mLo, dsHi = ud1 * sHi, dnHi = udm1 * mHi;
                        uint q = WU1.d[boU + 4u + j * 8u + aOff];
                        sA[aBase1 + 0u]  = float16_t(dsLo * float(q & 15u) - dnLo);
                        sA[aBase1 + 1u]  = float16_t(dsLo * float((q >> 8u) & 15u) - dnLo);
                        sA[aBase1 + 2u]  = float16_t(dsLo * float((q >> 16u) & 15u) - dnLo);
                        sA[aBase1 + 3u]  = float16_t(dsLo * float((q >> 24u) & 15u) - dnLo);
                        sA[aBase1 + 32u] = float16_t(dsHi * float((q >> 4u) & 15u) - dnHi);
                        sA[aBase1 + 33u] = float16_t(dsHi * float((q >> 12u) & 15u) - dnHi);
                        sA[aBase1 + 34u] = float16_t(dsHi * float((q >> 20u) & 15u) - dnHi);
                        sA[aBase1 + 35u] = float16_t(dsHi * float((q >> 28u) & 15u) - dnHi);
                    } else {
                        sA[aBase1 + 0u] = float16_t(0.0); sA[aBase1 + 1u] = float16_t(0.0); sA[aBase1 + 2u] = float16_t(0.0); sA[aBase1 + 3u] = float16_t(0.0);
                        sA[aBase1 + 32u] = float16_t(0.0); sA[aBase1 + 33u] = float16_t(0.0); sA[aBase1 + 34u] = float16_t(0.0); sA[aBase1 + 35u] = float16_t(0.0);
                    }
                    barrier();
                    coopMatLoad(matA, sA, aOffMma,       72u, gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(matB, sB, bOffMma,       72u, gl_CooperativeMatrixLayoutColumnMajor);
                    matU = coopMatMulAdd(matA, matB, matU);
                    coopMatLoad(matA, sA, aOffMma + 16u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(matB, sB, bOffMma + 16u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                    matU = coopMatMulAdd(matA, matB, matU);
                    coopMatLoad(matA, sA, aOffMma + 32u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(matB, sB, bOffMma + 32u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                    matU = coopMatMulAdd(matA, matB, matU);
                    coopMatLoad(matA, sA, aOffMma + 48u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(matB, sB, bOffMma + 48u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                    matU = coopMatMulAdd(matA, matB, matU);
                    barrier();
                }
            }
        """ + Coop32GateUpWriteOut + "\n}";

    private static string BuildMatMulCoop32GateUpQ5_0() => Coop32GateUpHeader + """

        void main() {
            uint tid = gl_LocalInvocationID.y * 32u + gl_LocalInvocationID.x;
            uint aRow0 = tid >> 3u, aOff = tid & 7u;
            uint blk = aOff >> 2u, o4 = aOff & 3u;
            uint bTok = tid >> 4u, bK4 = tid & 15u;
            uint wy = gl_LocalInvocationID.y >> 1u, wx = gl_LocalInvocationID.y & 1u;
            uint m0 = gl_WorkGroupID.x * 32u, t0 = gl_WorkGroupID.y * 32u;
            uint row0 = m0 + aRow0, row1 = row0 + 16u;
            uint k4Stride = pc.K >> 2u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint64_t rOff0 = uint64_t(min(row0, pc.M - 1u)) * uint64_t(pc.rowBytes);
            uint64_t rOff1 = uint64_t(min(row1, pc.M - 1u)) * uint64_t(pc.rowBytes);
            U16Buf WG0 = U16Buf(pc.wGateAddr + rOff0), WG1 = U16Buf(pc.wGateAddr + rOff1);
            U16Buf WU0 = U16Buf(pc.wUpAddr   + rOff0), WU1 = U16Buf(pc.wUpAddr   + rOff1);

            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matG =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matU =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> matA;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> matB;
            uint aOffMma = wy * 16u * 72u;
            uint bOffMma = wx * 16u * 72u;

            for (uint kBase = 0u; kBase < pc.K; kBase += 64u) {
                for (uint rt = 0u; rt < 4u; rt++) {
                    uint nLoc = bTok + rt * 8u;
                    uint tGlob = t0 + nLoc;
                    vec4 xv = (tGlob < pc.N) ? XV.d[tGlob * k4Stride + (kBase >> 2u) + bK4] : vec4(0.0);
                    uint bOff = nLoc * 72u + bK4 * 4u;
                    sB[bOff + 0u] = float16_t(xv.x);
                    sB[bOff + 1u] = float16_t(xv.y);
                    sB[bOff + 2u] = float16_t(xv.z);
                    sB[bOff + 3u] = float16_t(xv.w);
                }

                uint bo16 = ((kBase >> 5u) + blk) * 11u;
                uint aBase0 = aRow0 * 72u + blk * 32u + o4 * 4u;
                uint aBase1 = (aRow0 + 16u) * 72u + blk * 32u + o4 * 4u;

                if (row0 < pc.M) {
                    float d = fp16(uint(WG0.d[bo16]));
                    uint qhLo = uint(WG0.d[bo16 + 1u]) >> (o4 * 4u), qhHi = uint(WG0.d[bo16 + 2u]) >> (o4 * 4u);
                    uint q01 = uint(WG0.d[bo16 + 3u + o4 * 2u]), q23 = uint(WG0.d[bo16 + 4u + o4 * 2u]);
                    sA[aBase0 + 0u]  = float16_t(d * float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16));
                    sA[aBase0 + 1u]  = float16_t(d * float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 2u]  = float16_t(d * float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 3u]  = float16_t(d * float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 16u] = float16_t(d * float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16));
                    sA[aBase0 + 17u] = float16_t(d * float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 18u] = float16_t(d * float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 19u] = float16_t(d * float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                } else {
                    sA[aBase0 + 0u] = float16_t(0.0); sA[aBase0 + 1u] = float16_t(0.0); sA[aBase0 + 2u] = float16_t(0.0); sA[aBase0 + 3u] = float16_t(0.0);
                    sA[aBase0 + 16u] = float16_t(0.0); sA[aBase0 + 17u] = float16_t(0.0); sA[aBase0 + 18u] = float16_t(0.0); sA[aBase0 + 19u] = float16_t(0.0);
                }
                if (row1 < pc.M) {
                    float d = fp16(uint(WG1.d[bo16]));
                    uint qhLo = uint(WG1.d[bo16 + 1u]) >> (o4 * 4u), qhHi = uint(WG1.d[bo16 + 2u]) >> (o4 * 4u);
                    uint q01 = uint(WG1.d[bo16 + 3u + o4 * 2u]), q23 = uint(WG1.d[bo16 + 4u + o4 * 2u]);
                    sA[aBase1 + 0u]  = float16_t(d * float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16));
                    sA[aBase1 + 1u]  = float16_t(d * float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 2u]  = float16_t(d * float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 3u]  = float16_t(d * float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 16u] = float16_t(d * float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16));
                    sA[aBase1 + 17u] = float16_t(d * float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 18u] = float16_t(d * float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 19u] = float16_t(d * float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                } else {
                    sA[aBase1 + 0u] = float16_t(0.0); sA[aBase1 + 1u] = float16_t(0.0); sA[aBase1 + 2u] = float16_t(0.0); sA[aBase1 + 3u] = float16_t(0.0);
                    sA[aBase1 + 16u] = float16_t(0.0); sA[aBase1 + 17u] = float16_t(0.0); sA[aBase1 + 18u] = float16_t(0.0); sA[aBase1 + 19u] = float16_t(0.0);
                }
                barrier();
                coopMatLoad(matA, sA, aOffMma,       72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma,       72u, gl_CooperativeMatrixLayoutColumnMajor);
                matG = coopMatMulAdd(matA, matB, matG);
                coopMatLoad(matA, sA, aOffMma + 16u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma + 16u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                matG = coopMatMulAdd(matA, matB, matG);
                coopMatLoad(matA, sA, aOffMma + 32u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma + 32u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                matG = coopMatMulAdd(matA, matB, matG);
                coopMatLoad(matA, sA, aOffMma + 48u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma + 48u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                matG = coopMatMulAdd(matA, matB, matG);
                barrier();

                if (row0 < pc.M) {
                    float d = fp16(uint(WU0.d[bo16]));
                    uint qhLo = uint(WU0.d[bo16 + 1u]) >> (o4 * 4u), qhHi = uint(WU0.d[bo16 + 2u]) >> (o4 * 4u);
                    uint q01 = uint(WU0.d[bo16 + 3u + o4 * 2u]), q23 = uint(WU0.d[bo16 + 4u + o4 * 2u]);
                    sA[aBase0 + 0u]  = float16_t(d * float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16));
                    sA[aBase0 + 1u]  = float16_t(d * float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 2u]  = float16_t(d * float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 3u]  = float16_t(d * float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 16u] = float16_t(d * float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16));
                    sA[aBase0 + 17u] = float16_t(d * float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 18u] = float16_t(d * float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase0 + 19u] = float16_t(d * float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                } else {
                    sA[aBase0 + 0u] = float16_t(0.0); sA[aBase0 + 1u] = float16_t(0.0); sA[aBase0 + 2u] = float16_t(0.0); sA[aBase0 + 3u] = float16_t(0.0);
                    sA[aBase0 + 16u] = float16_t(0.0); sA[aBase0 + 17u] = float16_t(0.0); sA[aBase0 + 18u] = float16_t(0.0); sA[aBase0 + 19u] = float16_t(0.0);
                }
                if (row1 < pc.M) {
                    float d = fp16(uint(WU1.d[bo16]));
                    uint qhLo = uint(WU1.d[bo16 + 1u]) >> (o4 * 4u), qhHi = uint(WU1.d[bo16 + 2u]) >> (o4 * 4u);
                    uint q01 = uint(WU1.d[bo16 + 3u + o4 * 2u]), q23 = uint(WU1.d[bo16 + 4u + o4 * 2u]);
                    sA[aBase1 + 0u]  = float16_t(d * float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16));
                    sA[aBase1 + 1u]  = float16_t(d * float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 2u]  = float16_t(d * float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 3u]  = float16_t(d * float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 16u] = float16_t(d * float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16));
                    sA[aBase1 + 17u] = float16_t(d * float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 18u] = float16_t(d * float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16));
                    sA[aBase1 + 19u] = float16_t(d * float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                } else {
                    sA[aBase1 + 0u] = float16_t(0.0); sA[aBase1 + 1u] = float16_t(0.0); sA[aBase1 + 2u] = float16_t(0.0); sA[aBase1 + 3u] = float16_t(0.0);
                    sA[aBase1 + 16u] = float16_t(0.0); sA[aBase1 + 17u] = float16_t(0.0); sA[aBase1 + 18u] = float16_t(0.0); sA[aBase1 + 19u] = float16_t(0.0);
                }
                barrier();
                coopMatLoad(matA, sA, aOffMma,       72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma,       72u, gl_CooperativeMatrixLayoutColumnMajor);
                matU = coopMatMulAdd(matA, matB, matU);
                coopMatLoad(matA, sA, aOffMma + 16u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma + 16u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                matU = coopMatMulAdd(matA, matB, matU);
                coopMatLoad(matA, sA, aOffMma + 32u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma + 32u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                matU = coopMatMulAdd(matA, matB, matU);
                coopMatLoad(matA, sA, aOffMma + 48u, 72u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, bOffMma + 48u, 72u, gl_CooperativeMatrixLayoutColumnMajor);
                matU = coopMatMulAdd(matA, matB, matU);
                barrier();
            }
        """ + Coop32GateUpWriteOut + "\n}";

    // =========================================================================
    // Multi-Warp Split-K Decode Shaders (1 row/WG -> 2x-4x SM occupancy & 2x-4x shorter K loop on M <= 4096)
    // =========================================================================

    private static string BuildMatMulSplit4Q4K() => Header + """

        layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint64_t wAddr, xAddr, yAddr, biasAddr; uint K, M, N, rowBytes; } pc;
        shared float sWarp[4];
        void main() {
            uint row = gl_WorkGroupID.x;
            uint t0  = gl_WorkGroupID.y;
            if (row >= pc.M || t0 >= pc.N) return;
            uint lane = gl_LocalInvocationID.x, wid = gl_LocalInvocationID.y;
            uint j = lane >> 3u, off4 = lane & 7u, k4Off = (j << 4u) + off4;
            UIntBuf WU = UIntBuf(pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes));
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint x4_0 = t0 * (pc.K >> 2u);
            uint nb = pc.K >> 8u;
            float acc = 0.0;
            for (uint bi = wid; bi < nb; bi += 4u) {
                uint boU = bi * 36u;
                uint hd0 = WU.d[boU];
                float d = fp16(hd0 & 0xFFFFu), dmin = fp16(hd0 >> 16u);
                uint sc0 = WU.d[boU + 1u], sc1 = WU.d[boU + 2u], sc2 = WU.d[boU + 3u];
                float sLo, mLo, sHi, mHi;
                if (j < 2u) {
                    uint sh0 = j * 16u, sh1 = sh0 + 8u;
                    sLo = float((sc0 >> sh0) & 63u); mLo = float((sc1 >> sh0) & 63u);
                    sHi = float((sc0 >> sh1) & 63u); mHi = float((sc1 >> sh1) & 63u);
                } else {
                    uint sh0 = (j - 2u) * 16u, sh1 = sh0 + 8u;
                    uint b0 = (sc2 >> sh0) & 255u, b1 = (sc0 >> sh0) & 255u, b2 = (sc1 >> sh0) & 255u;
                    sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u)); mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                    uint c0 = (sc2 >> sh1) & 255u, c1 = (sc0 >> sh1) & 255u, c2 = (sc1 >> sh1) & 255u;
                    sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u)); mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                }
                uint q4 = WU.d[boU + 4u + lane];
                vec4 qLo = vec4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u));
                vec4 qHi = vec4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));
                uint idxLo = (bi << 6u) + k4Off;
                vec4 xl = XV.d[x4_0 + idxLo];
                vec4 xh = XV.d[x4_0 + idxLo + 8u];
                acc += (d * sLo) * dot(qLo, xl) - (dmin * mLo) * (xl.x + xl.y + xl.z + xl.w)
                     + (d * sHi) * dot(qHi, xh) - (dmin * mHi) * (xh.x + xh.y + xh.z + xh.w);
            }
            float ws = subgroupAdd(acc);
            if (lane == 0u) sWarp[wid] = ws;
            barrier();
            if (wid == 0u && lane == 0u) {
                float b = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[row] : 0.0;
                FloatBuf(pc.yAddr).d[t0 * pc.M + row] = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + b;
            }
        }
        """;

    private static string BuildMatMulSplit4Q6K() => Header + """

        layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint64_t wAddr, xAddr, yAddr, biasAddr; uint K, M, N, rowBytes; } pc;
        shared float sWarp[4];
        void main() {
            uint row = gl_WorkGroupID.x;
            uint t0  = gl_WorkGroupID.y;
            if (row >= pc.M || t0 >= pc.N) return;
            uint lane = gl_LocalInvocationID.x, wid = gl_LocalInvocationID.y;
            uint n = lane >> 4u, l = lane & 15u;
            int scShift = int(l >> 3u) * 8;
            uint k2Off = (n << 6u) + l;
            U16Buf WU16 = U16Buf(pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes));
            Vec2Buf XV2 = Vec2Buf(pc.xAddr);
            uint x2_0 = t0 * (pc.K >> 1u);
            uint nb = pc.K >> 8u;
            float acc = 0.0;
            for (uint bi = wid; bi < nb; bi += 4u) {
                uint bo16 = bi * 105u;
                float d = fp16(uint(WU16.d[bo16 + 104u]));
                uint ql0 = uint(WU16.d[bo16 + n * 32u + l]);
                uint ql1 = uint(WU16.d[bo16 + n * 32u + 16u + l]);
                uint qhv = uint(WU16.d[bo16 + 64u + n * 16u + l]);
                uint scOff = bo16 + 96u + n * 4u;
                float ds0 = d * float(bitfieldExtract(int(uint(WU16.d[scOff + 0u])), scShift, 8));
                float ds1 = d * float(bitfieldExtract(int(uint(WU16.d[scOff + 1u])), scShift, 8));
                float ds2 = d * float(bitfieldExtract(int(uint(WU16.d[scOff + 2u])), scShift, 8));
                float ds3 = d * float(bitfieldExtract(int(uint(WU16.d[scOff + 3u])), scShift, 8));
                vec2 q1 = vec2(float(int((ql0 & 15u) | (((qhv >> 0u) & 3u) << 4u)) - 32), float(int(((ql0 >> 8u) & 15u) | (((qhv >> 8u) & 3u) << 4u)) - 32));
                vec2 q2 = vec2(float(int((ql1 & 15u) | (((qhv >> 2u) & 3u) << 4u)) - 32), float(int(((ql1 >> 8u) & 15u) | (((qhv >> 10u) & 3u) << 4u)) - 32));
                vec2 q3 = vec2(float(int(((ql0 >> 4u) & 15u) | (((qhv >> 4u) & 3u) << 4u)) - 32), float(int(((ql0 >> 12u) & 15u) | (((qhv >> 12u) & 3u) << 4u)) - 32));
                vec2 q4 = vec2(float(int(((ql1 >> 4u) & 15u) | (((qhv >> 6u) & 3u) << 4u)) - 32), float(int(((ql1 >> 12u) & 15u) | (((qhv >> 14u) & 3u) << 4u)) - 32));
                uint i2 = (bi << 7u) + k2Off;
                acc += ds0 * dot(q1, XV2.d[x2_0 + i2]) + ds1 * dot(q2, XV2.d[x2_0 + i2 + 16u])
                     + ds2 * dot(q3, XV2.d[x2_0 + i2 + 32u]) + ds3 * dot(q4, XV2.d[x2_0 + i2 + 48u]);
            }
            float ws = subgroupAdd(acc);
            if (lane == 0u) sWarp[wid] = ws;
            barrier();
            if (wid == 0u && lane == 0u) {
                float b = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[row] : 0.0;
                FloatBuf(pc.yAddr).d[t0 * pc.M + row] = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + b;
            }
        }
        """;

    private static string BuildMatMulSplit2Q5_0() => Header + """

        layout(local_size_x = 32, local_size_y = 2, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint64_t wAddr, xAddr, yAddr, biasAddr; uint K, M, N, rowBytes; } pc;
        shared float sWarp[2];
        void main() {
            uint row = gl_WorkGroupID.x;
            uint t0  = gl_WorkGroupID.y;
            if (row >= pc.M || t0 >= pc.N) return;
            uint lane = gl_LocalInvocationID.x, wid = gl_LocalInvocationID.y;
            uint subB = lane >> 2u, off4 = lane & 3u;
            U16Buf WU16 = U16Buf(pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes));
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint x4_0 = t0 * (pc.K >> 2u);
            uint nb = pc.K >> 5u;
            float acc = 0.0;
            for (uint b0 = wid * 8u; b0 < nb; b0 += 16u) {
                uint bi = b0 + subB;
                if (bi < nb) {
                    uint bo16 = bi * 11u;
                    float d = fp16(uint(WU16.d[bo16]));
                    uint qhLo = uint(WU16.d[bo16 + 1u]) >> (off4 * 4u);
                    uint qhHi = uint(WU16.d[bo16 + 2u]) >> (off4 * 4u);
                    uint q01 = uint(WU16.d[bo16 + 3u + off4 * 2u]), q23 = uint(WU16.d[bo16 + 4u + off4 * 2u]);
                    vec4 qLo = vec4(float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16), float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16), float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16), float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    vec4 qHi = vec4(float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16), float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16), float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16), float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                    uint idx = (bi << 3u) + off4;
                    acc += d * (dot(qLo, XV.d[x4_0 + idx]) + dot(qHi, XV.d[x4_0 + idx + 4u]));
                }
            }
            float ws = subgroupAdd(acc);
            if (lane == 0u) sWarp[wid] = ws;
            barrier();
            if (wid == 0u && lane == 0u) {
                float b = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[row] : 0.0;
                FloatBuf(pc.yAddr).d[t0 * pc.M + row] = sWarp[0] + sWarp[1] + b;
            }
        }
        """;

    private static string BuildMatMulSplit2Q8_0() => Header + """

        layout(local_size_x = 32, local_size_y = 2, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint64_t wAddr, xAddr, yAddr, biasAddr; uint K, M, N, rowBytes; } pc;
        shared float sWarp[2];
        void main() {
            uint row = gl_WorkGroupID.x;
            uint t0  = gl_WorkGroupID.y;
            if (row >= pc.M || t0 >= pc.N) return;
            uint lane = gl_LocalInvocationID.x, wid = gl_LocalInvocationID.y;
            uint subB = lane >> 3u, off4 = lane & 7u;
            U16Buf WU16 = U16Buf(pc.wAddr + uint64_t(row) * uint64_t(pc.rowBytes));
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint x4_0 = t0 * (pc.K >> 2u);
            uint nb = pc.K >> 5u;
            float acc = 0.0;
            for (uint b0 = wid * 4u; b0 < nb; b0 += 8u) {
                uint bi = b0 + subB;
                if (bi < nb) {
                    uint bo16 = bi * 17u;
                    float d = fp16(uint(WU16.d[bo16]));
                    uint p0 = uint(WU16.d[bo16 + 1u + off4 * 2u]), p1 = uint(WU16.d[bo16 + 2u + off4 * 2u]);
                    vec4 q = vec4(float(bitfieldExtract(int(p0), 0, 8)), float(bitfieldExtract(int(p0), 8, 8)), float(bitfieldExtract(int(p1), 0, 8)), float(bitfieldExtract(int(p1), 8, 8)));
                    acc += d * dot(q, XV.d[x4_0 + (bi << 3u) + off4]);
                }
            }
            float ws = subgroupAdd(acc);
            if (lane == 0u) sWarp[wid] = ws;
            barrier();
            if (wid == 0u && lane == 0u) {
                float b = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[row] : 0.0;
                FloatBuf(pc.yAddr).d[t0 * pc.M + row] = sWarp[0] + sWarp[1] + b;
            }
        }
        """;

    private static string BuildMatMulGateUpSplit2Q5_0() => Header + """

        layout(local_size_x = 32, local_size_y = 2, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint64_t wGateAddr, wUpAddr, xAddr, yAddr; uint K, M, N, rowBytes, actMode; } pc;
        shared float sG[2];
        shared float sU[2];
        void main() {
            uint row = gl_WorkGroupID.x;
            uint t   = gl_WorkGroupID.y;
            if (row >= pc.M || t >= pc.N) return;
            uint lane = gl_LocalInvocationID.x, wid = gl_LocalInvocationID.y;
            uint subB = lane >> 2u, off4 = lane & 3u;
            uint64_t rowOff = uint64_t(row) * uint64_t(pc.rowBytes);
            U16Buf WG16 = U16Buf(pc.wGateAddr + rowOff);
            U16Buf WU16 = U16Buf(pc.wUpAddr + rowOff);
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint x4_0 = t * (pc.K >> 2u);
            uint nb = pc.K >> 5u;
            float accG = 0.0, accU = 0.0;
            for (uint b0 = wid * 8u; b0 < nb; b0 += 16u) {
                uint bi = b0 + subB;
                if (bi < nb) {
                    uint bo16 = bi * 11u;
                    uint idx = (bi << 3u) + off4;
                    vec4 xl = XV.d[x4_0 + idx], xh = XV.d[x4_0 + idx + 4u];

                    float d = fp16(uint(WG16.d[bo16]));
                    uint qhLo = uint(WG16.d[bo16 + 1u]) >> (off4 * 4u);
                    uint qhHi = uint(WG16.d[bo16 + 2u]) >> (off4 * 4u);
                    uint q01 = uint(WG16.d[bo16 + 3u + off4 * 2u]), q23 = uint(WG16.d[bo16 + 4u + off4 * 2u]);
                    vec4 qLo = vec4(float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16), float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16), float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16), float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    vec4 qHi = vec4(float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16), float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16), float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16), float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                    accG += d * (dot(qLo, xl) + dot(qHi, xh));

                    d = fp16(uint(WU16.d[bo16]));
                    qhLo = uint(WU16.d[bo16 + 1u]) >> (off4 * 4u);
                    qhHi = uint(WU16.d[bo16 + 2u]) >> (off4 * 4u);
                    q01 = uint(WU16.d[bo16 + 3u + off4 * 2u]); q23 = uint(WU16.d[bo16 + 4u + off4 * 2u]);
                    qLo = vec4(float(int((q01 & 15u) | ((qhLo & 1u) << 4u)) - 16), float(int(((q01 >> 8u) & 15u) | (((qhLo >> 1u) & 1u) << 4u)) - 16), float(int((q23 & 15u) | (((qhLo >> 2u) & 1u) << 4u)) - 16), float(int(((q23 >> 8u) & 15u) | (((qhLo >> 3u) & 1u) << 4u)) - 16));
                    qHi = vec4(float(int(((q01 >> 4u) & 15u) | ((qhHi & 1u) << 4u)) - 16), float(int(((q01 >> 12u) & 15u) | (((qhHi >> 1u) & 1u) << 4u)) - 16), float(int(((q23 >> 4u) & 15u) | (((qhHi >> 2u) & 1u) << 4u)) - 16), float(int(((q23 >> 12u) & 15u) | (((qhHi >> 3u) & 1u) << 4u)) - 16));
                    accU += d * (dot(qLo, xl) + dot(qHi, xh));
                }
            }
            float wg = subgroupAdd(accG), wu = subgroupAdd(accU);
            if (lane == 0u) { sG[wid] = wg; sU[wid] = wu; }
            barrier();
            if (wid == 0u && lane == 0u) {
                float g = sG[0] + sG[1], u = sU[0] + sU[1];
                FloatBuf(pc.yAddr).d[t * pc.M + row] = ((pc.actMode == 0u) ? silu(g) : gelu_tanh(g)) * u;
            }
        }
        """;

    private static string BuildMatMulGateUpSplit4Q4K() => Header + """

        layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint64_t wGateAddr, wUpAddr, xAddr, yAddr; uint K, M, N, rowBytes, actMode; } pc;
        shared float sG[4];
        shared float sU[4];
        void main() {
            uint row = gl_WorkGroupID.x;
            uint t   = gl_WorkGroupID.y;
            if (row >= pc.M || t >= pc.N) return;
            uint lane = gl_LocalInvocationID.x, wid = gl_LocalInvocationID.y;
            uint j = lane >> 3u, off4 = lane & 7u, k4Off = (j << 4u) + off4;
            uint64_t rowOff = uint64_t(row) * uint64_t(pc.rowBytes);
            UIntBuf WG = UIntBuf(pc.wGateAddr + rowOff);
            UIntBuf WU = UIntBuf(pc.wUpAddr + rowOff);
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            uint x4_0 = t * (pc.K >> 2u);
            uint nb = pc.K >> 8u;
            float accG = 0.0, accU = 0.0;
            for (uint bi = wid; bi < nb; bi += 4u) {
                uint boU = bi * 36u;
                uint idxLo = (bi << 6u) + k4Off;
                vec4 xl = XV.d[x4_0 + idxLo], xh = XV.d[x4_0 + idxLo + 8u];
                float sumXl = xl.x + xl.y + xl.z + xl.w, sumXh = xh.x + xh.y + xh.z + xh.w;

                uint hd0 = WG.d[boU];
                float d = fp16(hd0 & 0xFFFFu), dmin = fp16(hd0 >> 16u);
                uint sc0 = WG.d[boU + 1u], sc1 = WG.d[boU + 2u], sc2 = WG.d[boU + 3u];
                float sLo, mLo, sHi, mHi;
                if (j < 2u) {
                    uint sh0 = j * 16u, sh1 = sh0 + 8u;
                    sLo = float((sc0 >> sh0) & 63u); mLo = float((sc1 >> sh0) & 63u);
                    sHi = float((sc0 >> sh1) & 63u); mHi = float((sc1 >> sh1) & 63u);
                } else {
                    uint sh0 = (j - 2u) * 16u, sh1 = sh0 + 8u;
                    uint b0 = (sc2 >> sh0) & 255u, b1 = (sc0 >> sh0) & 255u, b2 = (sc1 >> sh0) & 255u;
                    sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u)); mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                    uint c0 = (sc2 >> sh1) & 255u, c1 = (sc0 >> sh1) & 255u, c2 = (sc1 >> sh1) & 255u;
                    sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u)); mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                }
                uint q4 = WG.d[boU + 4u + lane];
                vec4 qLo = vec4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u));
                vec4 qHi = vec4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));
                accG += (d * sLo) * dot(qLo, xl) - (dmin * mLo) * sumXl + (d * sHi) * dot(qHi, xh) - (dmin * mHi) * sumXh;

                hd0 = WU.d[boU];
                d = fp16(hd0 & 0xFFFFu); dmin = fp16(hd0 >> 16u);
                sc0 = WU.d[boU + 1u]; sc1 = WU.d[boU + 2u]; sc2 = WU.d[boU + 3u];
                if (j < 2u) {
                    uint sh0 = j * 16u, sh1 = sh0 + 8u;
                    sLo = float((sc0 >> sh0) & 63u); mLo = float((sc1 >> sh0) & 63u);
                    sHi = float((sc0 >> sh1) & 63u); mHi = float((sc1 >> sh1) & 63u);
                } else {
                    uint sh0 = (j - 2u) * 16u, sh1 = sh0 + 8u;
                    uint b0 = (sc2 >> sh0) & 255u, b1 = (sc0 >> sh0) & 255u, b2 = (sc1 >> sh0) & 255u;
                    sLo = float((b0 & 15u) | ((b1 >> 6u) << 4u)); mLo = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                    uint c0 = (sc2 >> sh1) & 255u, c1 = (sc0 >> sh1) & 255u, c2 = (sc1 >> sh1) & 255u;
                    sHi = float((c0 & 15u) | ((c1 >> 6u) << 4u)); mHi = float((c0 >> 4u) | ((c2 >> 6u) << 4u));
                }
                q4 = WU.d[boU + 4u + lane];
                qLo = vec4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u));
                qHi = vec4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));
                accU += (d * sLo) * dot(qLo, xl) - (dmin * mLo) * sumXl + (d * sHi) * dot(qHi, xh) - (dmin * mHi) * sumXh;
            }
            float wg = subgroupAdd(accG), wu = subgroupAdd(accU);
            if (lane == 0u) { sG[wid] = wg; sU[wid] = wu; }
            barrier();
            if (wid == 0u && lane == 0u) {
                float g = sG[0] + sG[1] + sG[2] + sG[3];
                float u = sU[0] + sU[1] + sU[2] + sU[3];
                FloatBuf(pc.yAddr).d[t * pc.M + row] = ((pc.actMode == 0u) ? silu(g) : gelu_tanh(g)) * u;
            }
        }
        """;

    // 1-warp (32-thread) 16x16x32 Tensor Core GEMM for narrow-M matrices (M <= 960 -> 4x WGs, ZERO WG barrier!).
    private const string Coop16Header = """
        #version 450
        #extension GL_EXT_buffer_reference : require
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
        #extension GL_KHR_memory_scope_semantics : require
        #extension GL_KHR_cooperative_matrix : require
        #extension GL_KHR_shader_subgroup_basic : require

        layout(buffer_reference, std430, buffer_reference_align = 4) buffer FloatBuf { float d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 16) buffer Vec4Buf { vec4 d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 4) buffer UIntBuf { uint d[]; };
        layout(buffer_reference, std430, buffer_reference_align = 2) buffer U16Buf { uint16_t d[]; };
        float fp16(uint h) { return unpackHalf2x16(h).x; }

        layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint64_t wAddr, xAddr, yAddr, biasAddr; uint K, M, N, rowBytes; } pc;
        shared float16_t sA[16 * 40];
        shared float16_t sB[32 * 24];
        shared float sC[16 * 16];
        """;

    private static string BuildMatMulCoop16Q4K() => Coop16Header + """

        void main() {
            uint lane = gl_LocalInvocationID.x;
            uint mLoc = lane >> 1u, h2 = lane & 1u;
            uint m0 = gl_WorkGroupID.x * 16u, t0 = gl_WorkGroupID.y * 16u;
            uint row = m0 + mLoc, tGlob = t0 + mLoc;
            uint k4Stride = pc.K >> 2u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            UIntBuf WU = UIntBuf(pc.wAddr + uint64_t(min(row, pc.M - 1u)) * uint64_t(pc.rowBytes));

            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matC =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

            uint nb = pc.K >> 8u;
            for (uint bi = 0u; bi < nb; bi++) {
                uint boU = bi * 36u;
                float d = 0.0, dmin = 0.0;
                uint sc0 = 0u, sc1 = 0u, sc2 = 0u;
                if (row < pc.M) {
                    uint hd0 = WU.d[boU];
                    d = fp16(hd0 & 0xFFFFu); dmin = fp16(hd0 >> 16u);
                    sc0 = WU.d[boU + 1u]; sc1 = WU.d[boU + 2u]; sc2 = WU.d[boU + 3u];
                }
                for (uint sub = 0u; sub < 8u; sub++) {
                    uint kBase = (bi << 8u) + (sub << 5u);
                    uint aBase = mLoc * 40u + h2 * 16u;
                    if (row < pc.M) {
                        uint j = sub >> 1u, shN = (sub & 1u) * 4u;
                        float sc, mn;
                        if (sub < 4u) {
                            uint sh = sub * 8u;
                            sc = float((sc0 >> sh) & 63u); mn = float((sc1 >> sh) & 63u);
                        } else {
                            uint sh = (sub - 4u) * 8u;
                            uint b0 = (sc2 >> sh) & 255u, b1 = (sc0 >> sh) & 255u, b2 = (sc1 >> sh) & 255u;
                            sc = float((b0 & 15u) | ((b1 >> 6u) << 4u));
                            mn = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                        }
                        float ds = d * sc, dm = dmin * mn;
                        uint qBase = boU + 4u + j * 8u + h2 * 4u;
                        for (uint w = 0u; w < 4u; w++) {
                            uint q = WU.d[qBase + w];
                            sA[aBase + w * 4u + 0u] = float16_t(ds * float((q >> shN) & 15u) - dm);
                            sA[aBase + w * 4u + 1u] = float16_t(ds * float((q >> (shN + 8u)) & 15u) - dm);
                            sA[aBase + w * 4u + 2u] = float16_t(ds * float((q >> (shN + 16u)) & 15u) - dm);
                            sA[aBase + w * 4u + 3u] = float16_t(ds * float((q >> (shN + 24u)) & 15u) - dm);
                        }
                    } else {
                        for (uint z = 0u; z < 16u; z++) sA[aBase + z] = float16_t(0.0);
                    }
                    uint k4 = (kBase >> 2u) + h2 * 4u;
                    uint bOff = (h2 * 16u) * 24u + mLoc;
                    for (uint w = 0u; w < 4u; w++) {
                        vec4 xv = (tGlob < pc.N) ? XV.d[tGlob * k4Stride + k4 + w] : vec4(0.0);
                        sB[bOff + (w * 4u + 0u) * 24u] = float16_t(xv.x);
                        sB[bOff + (w * 4u + 1u) * 24u] = float16_t(xv.y);
                        sB[bOff + (w * 4u + 2u) * 24u] = float16_t(xv.z);
                        sB[bOff + (w * 4u + 3u) * 24u] = float16_t(xv.w);
                    }
                    subgroupMemoryBarrierShared();
                    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> matA;
                    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> matB;
                    coopMatLoad(matA, sA, 0u, 40u, gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(matB, sB, 0u, 24u, gl_CooperativeMatrixLayoutRowMajor);
                    matC = coopMatMulAdd(matA, matB, matC);
                    coopMatLoad(matA, sA, 16u, 40u, gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(matB, sB, 16u * 24u, 24u, gl_CooperativeMatrixLayoutRowMajor);
                    matC = coopMatMulAdd(matA, matB, matC);
                    subgroupMemoryBarrierShared();
                }
            }
            coopMatStore(matC, sC, 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            subgroupMemoryBarrierShared();
            FloatBuf Y = FloatBuf(pc.yAddr);
            uint wRow = lane & 15u, wCol = lane >> 4u;
            uint outRow = m0 + wRow;
            if (outRow < pc.M) {
                float bias = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[outRow] : 0.0;
                for (uint c = wCol; c < 16u; c += 2u) {
                    uint tOut = t0 + c;
                    if (tOut < pc.N) Y.d[tOut * pc.M + outRow] = sC[wRow * 16u + c] + bias;
                }
            }
        }
        """;

    private static string BuildMatMulCoop16Q5_0() => Coop16Header + """

        void main() {
            uint lane = gl_LocalInvocationID.x;
            uint mLoc = lane >> 1u, h2 = lane & 1u;
            uint m0 = gl_WorkGroupID.x * 16u, t0 = gl_WorkGroupID.y * 16u;
            uint row = m0 + mLoc, tGlob = t0 + mLoc;
            uint k4Stride = pc.K >> 2u;
            Vec4Buf XV = Vec4Buf(pc.xAddr);
            U16Buf WU16 = U16Buf(pc.wAddr + uint64_t(min(row, pc.M - 1u)) * uint64_t(pc.rowBytes));

            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matC =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

            for (uint kBase = 0u; kBase < pc.K; kBase += 32u) {
                uint aBase = mLoc * 40u + h2 * 8u;
                if (row < pc.M) {
                    uint bo16 = (kBase >> 5u) * 11u;
                    float d = fp16(uint(WU16.d[bo16]));
                    uint qhLo = uint(WU16.d[bo16 + 1u]) >> (h2 * 8u);
                    uint qhHi = uint(WU16.d[bo16 + 2u]) >> (h2 * 8u);
                    for (uint p = 0u; p < 4u; p++) {
                        uint q = uint(WU16.d[bo16 + 3u + h2 * 4u + p]);
                        uint ql0 = (q & 15u) | (((qhLo >> (p * 2u)) & 1u) << 4u);
                        uint ql1 = ((q >> 8u) & 15u) | (((qhLo >> (p * 2u + 1u)) & 1u) << 4u);
                        uint qh0 = ((q >> 4u) & 15u) | (((qhHi >> (p * 2u)) & 1u) << 4u);
                        uint qh1 = ((q >> 12u) & 15u) | (((qhHi >> (p * 2u + 1u)) & 1u) << 4u);
                        sA[aBase + p * 2u + 0u]  = float16_t(d * float(int(ql0) - 16));
                        sA[aBase + p * 2u + 1u]  = float16_t(d * float(int(ql1) - 16));
                        sA[aBase + 16u + p * 2u + 0u] = float16_t(d * float(int(qh0) - 16));
                        sA[aBase + 16u + p * 2u + 1u] = float16_t(d * float(int(qh1) - 16));
                    }
                } else {
                    for (uint z = 0u; z < 8u; z++) { sA[aBase + z] = float16_t(0.0); sA[aBase + 16u + z] = float16_t(0.0); }
                }
                uint k4 = (kBase >> 2u) + h2 * 4u;
                uint bOff = (h2 * 16u) * 24u + mLoc;
                for (uint w = 0u; w < 4u; w++) {
                    vec4 xv = (tGlob < pc.N) ? XV.d[tGlob * k4Stride + k4 + w] : vec4(0.0);
                    sB[bOff + (w * 4u + 0u) * 24u] = float16_t(xv.x);
                    sB[bOff + (w * 4u + 1u) * 24u] = float16_t(xv.y);
                    sB[bOff + (w * 4u + 2u) * 24u] = float16_t(xv.z);
                    sB[bOff + (w * 4u + 3u) * 24u] = float16_t(xv.w);
                }
                subgroupMemoryBarrierShared();
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> matA;
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> matB;
                coopMatLoad(matA, sA, 0u, 40u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, 0u, 24u, gl_CooperativeMatrixLayoutRowMajor);
                matC = coopMatMulAdd(matA, matB, matC);
                coopMatLoad(matA, sA, 16u, 40u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(matB, sB, 16u * 24u, 24u, gl_CooperativeMatrixLayoutRowMajor);
                matC = coopMatMulAdd(matA, matB, matC);
                subgroupMemoryBarrierShared();
            }
            coopMatStore(matC, sC, 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            subgroupMemoryBarrierShared();
            FloatBuf Y = FloatBuf(pc.yAddr);
            uint wRow = lane & 15u, wCol = lane >> 4u;
            uint outRow = m0 + wRow;
            if (outRow < pc.M) {
                float bias = (pc.biasAddr != 0ul) ? FloatBuf(pc.biasAddr).d[outRow] : 0.0;
                for (uint c = wCol; c < 16u; c += 2u) {
                    uint tOut = t0 + c;
                    if (tOut < pc.N) Y.d[tOut * pc.M + outRow] = sC[wRow * 16u + c] + bias;
                }
            }
        }
        """;

    private static string BuildRmsNorm() => Header + """

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t srcAddr;
            uint64_t wAddr;
            uint64_t dstAddr;
            uint n;
            uint rows;
            float eps;
            float extraScale;
        } pc;
        shared float sWarp[8];

        void main() {
            uint row = gl_WorkGroupID.x;
            if (row >= pc.rows) return;
            uint tid = gl_LocalInvocationID.x;
            if ((pc.n & 3u) == 0u) {
                uint n4 = pc.n >> 2u;
                uint base4 = row * n4;
                Vec4Buf Src4 = Vec4Buf(pc.srcAddr);
                Vec4Buf Dst4 = Vec4Buf(pc.dstAddr);
                float ss = 0.0;
                for (uint i = tid; i < n4; i += 256u) {
                    vec4 v = Src4.d[base4 + i];
                    ss += dot(v, v);
                }
                float ws = subgroupAdd(ss);
                if ((tid & 31u) == 0u) sWarp[tid >> 5u] = ws;
                barrier();
                float tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
                float inv = inversesqrt(tot / float(pc.n) + pc.eps) * pc.extraScale;
                if (pc.wAddr != 0ul) {
                    Vec4Buf W4 = Vec4Buf(pc.wAddr);
                    for (uint i = tid; i < n4; i += 256u) Dst4.d[base4 + i] = Src4.d[base4 + i] * inv * W4.d[i];
                } else {
                    for (uint i = tid; i < n4; i += 256u) Dst4.d[base4 + i] = Src4.d[base4 + i] * inv;
                }
                return;
            }
            FloatBuf Src = FloatBuf(pc.srcAddr);
            FloatBuf Dst = FloatBuf(pc.dstAddr);
            uint base = row * pc.n;
            float ss = 0.0;
            for (uint i = tid; i < pc.n; i += 256u) {
                float v = Src.d[base + i];
                ss += v * v;
            }
            float ws = subgroupAdd(ss);
            if ((tid & 31u) == 0u) sWarp[tid >> 5u] = ws;
            barrier();
            float tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
            float inv = inversesqrt(tot / float(pc.n) + pc.eps) * pc.extraScale;
            if (pc.wAddr != 0ul) {
                FloatBuf W = FloatBuf(pc.wAddr);
                for (uint i = tid; i < pc.n; i += 256u) Dst.d[base + i] = Src.d[base + i] * inv * W.d[i];
            } else {
                for (uint i = tid; i < pc.n; i += 256u) Dst.d[base + i] = Src.d[base + i] * inv;
            }
        }
        """;

    // Fused Residual Add (X += Proj) + RMSNorm(X, W) -> Dst (256-thread Vec4 fast path: 2.1x faster on RTX 4090!).
    private static string BuildAddRmsNorm() => Header + """

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t xAddr;
            uint64_t projAddr;
            uint64_t wAddr;
            uint64_t dstAddr;
            uint n;
            uint rows;
            float eps;
            float extraScale;
        } pc;
        shared float sWarp[8];

        void main() {
            uint row = gl_WorkGroupID.x;
            if (row >= pc.rows) return;
            uint tid = gl_LocalInvocationID.x;
            if ((pc.n & 3u) == 0u) {
                uint n4 = pc.n >> 2u;
                uint base4 = row * n4;
                Vec4Buf X4 = Vec4Buf(pc.xAddr);
                Vec4Buf P4 = Vec4Buf(pc.projAddr);
                Vec4Buf D4 = Vec4Buf(pc.dstAddr);
                float ss = 0.0;
                for (uint i = tid; i < n4; i += 256u) {
                    vec4 v = X4.d[base4 + i] + P4.d[base4 + i];
                    X4.d[base4 + i] = v;
                    ss += dot(v, v);
                }
                float ws = subgroupAdd(ss);
                if ((tid & 31u) == 0u) sWarp[tid >> 5u] = ws;
                barrier();
                float tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
                float inv = inversesqrt(tot / float(pc.n) + pc.eps) * pc.extraScale;
                if (pc.wAddr != 0ul) {
                    Vec4Buf W4 = Vec4Buf(pc.wAddr);
                    for (uint i = tid; i < n4; i += 256u) D4.d[base4 + i] = X4.d[base4 + i] * inv * W4.d[i];
                } else {
                    for (uint i = tid; i < n4; i += 256u) D4.d[base4 + i] = X4.d[base4 + i] * inv;
                }
                return;
            }
            FloatBuf X = FloatBuf(pc.xAddr);
            FloatBuf Proj = FloatBuf(pc.projAddr);
            FloatBuf Dst = FloatBuf(pc.dstAddr);
            uint base = row * pc.n;
            float ss = 0.0;
            for (uint i = tid; i < pc.n; i += 256u) {
                float v = X.d[base + i] + Proj.d[base + i];
                X.d[base + i] = v;
                ss += v * v;
            }
            float ws = subgroupAdd(ss);
            if ((tid & 31u) == 0u) sWarp[tid >> 5u] = ws;
            barrier();
            float tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
            float inv = inversesqrt(tot / float(pc.n) + pc.eps) * pc.extraScale;
            if (pc.wAddr != 0ul) {
                FloatBuf W = FloatBuf(pc.wAddr);
                for (uint i = tid; i < pc.n; i += 256u) Dst.d[base + i] = X.d[base + i] * inv * W.d[i];
            } else {
                for (uint i = tid; i < pc.n; i += 256u) Dst.d[base + i] = X.d[base + i] * inv;
            }
        }
        """;

    // Zero-barrier 1-warp (32-thread) QK-Norm + RoPE + KV Cache Store for full-rotation headDim <= 128!
    private static string BuildQkNormRopeKvStore1W() => Header + """

        layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t qAddr, kAddr, vAddr, qNormAddr, kNormAddr, kCacheAddr, vCacheAddr, posAddr, freqFactorsAddr;
            uint nHeads, nKvHeads, headDim, rotDim, mode, flags;
            float eps, freqBase;
        } pc;
        void main() {
            uint hIdx = gl_WorkGroupID.x;
            uint t = gl_WorkGroupID.y;
            uint lane = gl_LocalInvocationID.x;
            uint pos = uint(IntBuf(pc.posAddr).d[t]);
            uint halfDim = pc.headDim >> 1u;
            float negLogBase = -2.0 * log(pc.freqBase) / float(pc.rotDim);

            if (hIdx < pc.nHeads) {
                FloatBuf Q = FloatBuf(pc.qAddr);
                uint base = (t * pc.nHeads + hIdx) * pc.headDim;
                float x0 = 0.0, x1 = 0.0, y0 = 0.0, y1 = 0.0;
                uint p0 = (pc.mode == 0u) ? (2u * lane) : lane;
                uint p1 = (pc.mode == 0u) ? (2u * lane + 1u) : (lane + halfDim);
                if (lane < halfDim) { x0 = Q.d[base + p0]; x1 = Q.d[base + p1]; }
                uint l2 = lane + 32u;
                uint q0 = (pc.mode == 0u) ? (2u * l2) : l2;
                uint q1 = (pc.mode == 0u) ? (2u * l2 + 1u) : (l2 + halfDim);
                if (l2 < halfDim) { y0 = Q.d[base + q0]; y1 = Q.d[base + q1]; }
                if (pc.qNormAddr != 0ul) {
                    float ss = subgroupAdd(x0 * x0 + x1 * x1 + y0 * y0 + y1 * y1);
                    float inv = inversesqrt(ss / float(pc.headDim) + pc.eps);
                    FloatBuf QW = FloatBuf(pc.qNormAddr);
                    if (lane < halfDim) { x0 *= inv * QW.d[p0]; x1 *= inv * QW.d[p1]; }
                    if (l2   < halfDim) { y0 *= inv * QW.d[q0]; y1 *= inv * QW.d[q1]; }
                }
                if (lane < halfDim) {
                    float invF = exp(float(lane) * negLogBase);
                    if (pc.freqFactorsAddr != 0ul) invF /= FloatBuf(pc.freqFactorsAddr).d[lane];
                    float ang = float(pos) * invF; float c = cos(ang), s = sin(ang);
                    Q.d[base + p0] = x0 * c - x1 * s; Q.d[base + p1] = x0 * s + x1 * c;
                }
                if (l2 < halfDim) {
                    float invF = exp(float(l2) * negLogBase);
                    if (pc.freqFactorsAddr != 0ul) invF /= FloatBuf(pc.freqFactorsAddr).d[l2];
                    float ang = float(pos) * invF; float c = cos(ang), s = sin(ang);
                    Q.d[base + q0] = y0 * c - y1 * s; Q.d[base + q1] = y0 * s + y1 * c;
                }
            } else {
                uint kvh = hIdx - pc.nHeads;
                if (kvh >= pc.nKvHeads) return;
                uint kvStride = pc.nKvHeads * pc.headDim;
                uint srcBase = (t * pc.nKvHeads + kvh) * pc.headDim;
                uint dstBase = pos * kvStride + kvh * pc.headDim;
                uint64_t kDst = ((pc.flags & 1u) != 0u) ? U64Buf(pc.kCacheAddr).d[t] : pc.kCacheAddr;
                uint64_t vDst = ((pc.flags & 1u) != 0u) ? U64Buf(pc.vCacheAddr).d[t] : pc.vCacheAddr;
                FloatBuf K = FloatBuf(pc.kAddr), KC = FloatBuf(kDst), V = FloatBuf(pc.vAddr), VC = FloatBuf(vDst);
                float x0 = 0.0, x1 = 0.0, y0 = 0.0, y1 = 0.0;
                uint p0 = (pc.mode == 0u) ? (2u * lane) : lane;
                uint p1 = (pc.mode == 0u) ? (2u * lane + 1u) : (lane + halfDim);
                if (lane < halfDim) { x0 = K.d[srcBase + p0]; x1 = K.d[srcBase + p1]; }
                uint l2 = lane + 32u;
                uint q0 = (pc.mode == 0u) ? (2u * l2) : l2;
                uint q1 = (pc.mode == 0u) ? (2u * l2 + 1u) : (l2 + halfDim);
                if (l2 < halfDim) { y0 = K.d[srcBase + q0]; y1 = K.d[srcBase + q1]; }
                if (pc.kNormAddr != 0ul) {
                    float ss = subgroupAdd(x0 * x0 + x1 * x1 + y0 * y0 + y1 * y1);
                    float inv = inversesqrt(ss / float(pc.headDim) + pc.eps);
                    FloatBuf KW = FloatBuf(pc.kNormAddr);
                    if (lane < halfDim) { x0 *= inv * KW.d[p0]; x1 *= inv * KW.d[p1]; }
                    if (l2   < halfDim) { y0 *= inv * KW.d[q0]; y1 *= inv * KW.d[q1]; }
                }
                if (lane < halfDim) {
                    float invF = exp(float(lane) * negLogBase);
                    if (pc.freqFactorsAddr != 0ul) invF /= FloatBuf(pc.freqFactorsAddr).d[lane];
                    float ang = float(pos) * invF; float c = cos(ang), s = sin(ang);
                    KC.d[dstBase + p0] = x0 * c - x1 * s; KC.d[dstBase + p1] = x0 * s + x1 * c;
                }
                if (l2 < halfDim) {
                    float invF = exp(float(l2) * negLogBase);
                    if (pc.freqFactorsAddr != 0ul) invF /= FloatBuf(pc.freqFactorsAddr).d[l2];
                    float ang = float(pos) * invF; float c = cos(ang), s = sin(ang);
                    KC.d[dstBase + q0] = y0 * c - y1 * s; KC.d[dstBase + q1] = y0 * s + y1 * c;
                }
                for (uint i = lane; i < pc.headDim; i += 32u) VC.d[dstBase + i] = V.d[srcBase + i];
            }
        }
        """;

    // Fused QK-Norm + RoPE(Q & K) + optional V-Norm + KV Cache Store (replaces up to 5 dispatches & 3 barriers with 1!).
    private static string BuildQkNormRopeKvStore() => Header + """

        layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t qAddr;
            uint64_t kAddr;
            uint64_t vAddr;
            uint64_t qNormAddr;
            uint64_t kNormAddr;
            uint64_t kCacheAddr;
            uint64_t vCacheAddr;
            uint64_t posAddr;
            uint64_t freqFactorsAddr;
            uint nHeads;
            uint nKvHeads;
            uint headDim;
            uint rotDim;
            uint mode;   // 0 = Normal, 1 = NeoX
            uint flags;  // bit0 = tableMode, bit1 = hasOwnKv, bit2 = vNorm (Gemma4)
            float eps;
            float freqBase;
        } pc;
        shared float sHead[512];
        shared float sWarp[4];

        void main() {
            uint hIdx = gl_WorkGroupID.x;
            uint t = gl_WorkGroupID.y;
            uint tid = gl_LocalInvocationID.x;
            uint pos = uint(IntBuf(pc.posAddr).d[t]);
            uint halfRot = pc.rotDim >> 1u;

            if (hIdx < pc.nHeads) {
                FloatBuf Q = FloatBuf(pc.qAddr);
                uint base = (t * pc.nHeads + hIdx) * pc.headDim;
                float ss = 0.0;
                for (uint i = tid; i < pc.headDim; i += 128u) {
                    float v = Q.d[base + i];
                    sHead[i] = v;
                    ss += v * v;
                }
                if (pc.qNormAddr != 0ul) {
                    float ws = subgroupAdd(ss);
                    if ((tid & 31u) == 0u) sWarp[tid >> 5u] = ws;
                    barrier();
                    float inv = inversesqrt((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) / float(pc.headDim) + pc.eps);
                    FloatBuf QW = FloatBuf(pc.qNormAddr);
                    for (uint i = tid; i < pc.headDim; i += 128u)
                        sHead[i] *= inv * QW.d[i];
                }
                barrier();
                for (uint i = tid; i < halfRot; i += 128u) {
                    float invFreq = pow(pc.freqBase, -2.0 * float(i) / float(pc.rotDim));
                    if (pc.freqFactorsAddr != 0ul) invFreq /= FloatBuf(pc.freqFactorsAddr).d[i];
                    float angle = float(pos) * invFreq;
                    float c = cos(angle), s = sin(angle);
                    uint p0 = (pc.mode == 0u) ? (2u * i) : i;
                    uint p1 = (pc.mode == 0u) ? (2u * i + 1u) : (i + halfRot);
                    float x0 = sHead[p0], x1 = sHead[p1];
                    sHead[p0] = x0 * c - x1 * s;
                    sHead[p1] = x0 * s + x1 * c;
                }
                barrier();
                for (uint i = tid; i < pc.headDim; i += 128u)
                    Q.d[base + i] = sHead[i];
            } else {
                uint kvh = hIdx - pc.nHeads;
                if (kvh >= pc.nKvHeads) return;
                uint kvStride = pc.nKvHeads * pc.headDim;
                uint srcBase = (t * pc.nKvHeads + kvh) * pc.headDim;
                uint dstBase = pos * kvStride + kvh * pc.headDim;
                uint64_t kDstAddr = ((pc.flags & 1u) != 0u) ? U64Buf(pc.kCacheAddr).d[t] : pc.kCacheAddr;
                uint64_t vDstAddr = ((pc.flags & 1u) != 0u) ? U64Buf(pc.vCacheAddr).d[t] : pc.vCacheAddr;

                FloatBuf K = FloatBuf(pc.kAddr);
                float ss = 0.0;
                for (uint i = tid; i < pc.headDim; i += 128u) {
                    float v = K.d[srcBase + i];
                    sHead[i] = v;
                    ss += v * v;
                }
                if (pc.kNormAddr != 0ul) {
                    float ws = subgroupAdd(ss);
                    if ((tid & 31u) == 0u) sWarp[tid >> 5u] = ws;
                    barrier();
                    float inv = inversesqrt((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) / float(pc.headDim) + pc.eps);
                    FloatBuf KW = FloatBuf(pc.kNormAddr);
                    for (uint i = tid; i < pc.headDim; i += 128u)
                        sHead[i] *= inv * KW.d[i];
                }
                barrier();
                for (uint i = tid; i < halfRot; i += 128u) {
                    float invFreq = pow(pc.freqBase, -2.0 * float(i) / float(pc.rotDim));
                    if (pc.freqFactorsAddr != 0ul) invFreq /= FloatBuf(pc.freqFactorsAddr).d[i];
                    float angle = float(pos) * invFreq;
                    float c = cos(angle), s = sin(angle);
                    uint p0 = (pc.mode == 0u) ? (2u * i) : i;
                    uint p1 = (pc.mode == 0u) ? (2u * i + 1u) : (i + halfRot);
                    float x0 = sHead[p0], x1 = sHead[p1];
                    sHead[p0] = x0 * c - x1 * s;
                    sHead[p1] = x0 * s + x1 * c;
                }
                barrier();
                FloatBuf KC = FloatBuf(kDstAddr);
                for (uint i = tid; i < pc.headDim; i += 128u)
                    KC.d[dstBase + i] = sHead[i];

                FloatBuf V = FloatBuf(pc.vAddr);
                FloatBuf VC = FloatBuf(vDstAddr);
                if ((pc.flags & 4u) != 0u) {
                    float vss = 0.0;
                    for (uint i = tid; i < pc.headDim; i += 128u) {
                        float v = V.d[srcBase + i];
                        sHead[i] = v;
                        vss += v * v;
                    }
                    float ws = subgroupAdd(vss);
                    if ((tid & 31u) == 0u) sWarp[tid >> 5u] = ws;
                    barrier();
                    float inv = inversesqrt((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) / float(pc.headDim) + pc.eps);
                    for (uint i = tid; i < pc.headDim; i += 128u)
                        VC.d[dstBase + i] = sHead[i] * inv;
                } else {
                    for (uint i = tid; i < pc.headDim; i += 128u)
                        VC.d[dstBase + i] = V.d[srcBase + i];
                }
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
        shared float sWarp[4];

        void main() {
            uint row = gl_WorkGroupID.x;
            if (row >= pc.totalHeads) return;
            uint tid = gl_LocalInvocationID.x;
            uint lane = tid & 31u;
            uint wid = tid >> 5u;
            FloatBuf X = FloatBuf(pc.xAddr);
            FloatBuf W = FloatBuf(pc.wAddr);
            FloatBuf Z = FloatBuf(pc.zAddr);
            uint base = row * pc.headDim;

            float ss = 0.0;
            for (uint i = tid; i < pc.headDim; i += 128u) {
                float v = X.d[base + i];
                ss += v * v;
            }
            float wSum = subgroupAdd(ss);
            if (lane == 0u) sWarp[wid] = wSum;
            barrier();
            float total = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
            float inv = inversesqrt(total / float(pc.headDim) + pc.eps);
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

    // 8-warp Split-KV Flash-Decoding GQA+SWA kernel (local_size_x = 32, local_size_y = 8 = 256 threads/WG).
    // Why: 8 warps split the KV sequence in parallel with zero barriers inside the loop (hiding global memory latency
    // for small head counts on 128-SM GPUs -> 7.0x faster decode & 3.2x faster prefill) and merge via 1 softmax reduction!
    private static string BuildGqaAttn() => Header + """

        layout(local_size_x = 32, local_size_y = 8, local_size_z = 1) in;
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
        shared float sMax[8];
        shared float sSum[8];
        shared vec4 sO4[8][32];

        void main() {
            uint h = gl_WorkGroupID.x;
            uint t = gl_WorkGroupID.y;
            if (h >= pc.nHeads || t >= pc.nTok) return;

            uint lane = gl_LocalInvocationID.x;
            uint wid  = gl_LocalInvocationID.y;
            uint pos = uint(IntBuf(pc.posAddr).d[t]);
            uint startPos = (pc.swaWindow > 0u && pos + 1u > pc.swaWindow) ? (pos + 1u - pc.swaWindow) : 0u;
            uint endPos = pos + 1u;

            uint kvh = h / (pc.nHeads / pc.nKvHeads);
            uint kvStride = pc.nKvHeads * pc.headDim;
            uint kvHeadOff = kvh * pc.headDim;
            uint qBase = (t * pc.nHeads + h) * pc.headDim;

            uint64_t kAddr = (pc.tableMode != 0u) ? U64Buf(pc.kCacheAddr).d[t] : pc.kCacheAddr;
            uint64_t vAddr = (pc.tableMode != 0u) ? U64Buf(pc.vCacheAddr).d[t] : pc.vCacheAddr;

            // Fast path 1: headDim == 64 -> 8 warps x 32 lanes x vec2, 1 merge barrier total!
            if (pc.headDim == 64u) {
                Vec2Buf Q2 = Vec2Buf(pc.qAddr);
                Vec2Buf O2 = Vec2Buf(pc.outAddr);
                Vec2Buf K2 = Vec2Buf(kAddr);
                Vec2Buf V2 = Vec2Buf(vAddr);
                uint q2Base = qBase >> 1u;
                uint kv2Stride = kvStride >> 1u;
                uint kv2Off = kvHeadOff >> 1u;

                vec2 qv = Q2.d[q2Base + lane];
                vec2 ov = vec2(0.0);
                float maxScore = -3.402823466e+38;
                float sumExp = 0.0;

                for (uint kp = startPos + wid; kp < endPos; kp += 8u) {
                    uint kv2 = kp * kv2Stride + kv2Off + lane;
                    float score = subgroupAdd(dot(qv, K2.d[kv2])) * pc.scale;
                    float w;
                    if (score > maxScore) {
                        float rescale = (maxScore < -1e30) ? 0.0 : exp(maxScore - score);
                        ov *= rescale;
                        sumExp = sumExp * rescale + 1.0;
                        maxScore = score;
                        w = 1.0;
                    } else {
                        w = exp(score - maxScore);
                        sumExp += w;
                    }
                    ov += w * V2.d[kv2];
                }

                if (lane == 0u) { sMax[wid] = maxScore; sSum[wid] = sumExp; }
                sO4[wid][lane].xy = ov;
                barrier();

                if (wid == 0u) {
                    float gMax = -3.402823466e+38;
                    for (uint w = 0u; w < 8u; w++) gMax = max(gMax, sMax[w]);
                    float gSum = 0.0;
                    vec2 gO = vec2(0.0);
                    for (uint w = 0u; w < 8u; w++) {
                        if (sSum[w] > 0.0) {
                            float sc = exp(sMax[w] - gMax);
                            gSum += sSum[w] * sc;
                            gO += sO4[w][lane].xy * sc;
                        }
                    }
                    float inv = (gSum > 0.0) ? (1.0 / gSum) : 0.0;
                    O2.d[q2Base + lane] = gO * inv;
                }
                return;
            }

            // Fast path 2: headDim == 128 -> 8 warps x 32 lanes x vec4, 1 merge barrier total!
            if (pc.headDim == 128u) {
                Vec4Buf Q4 = Vec4Buf(pc.qAddr);
                Vec4Buf O4 = Vec4Buf(pc.outAddr);
                Vec4Buf K4 = Vec4Buf(kAddr);
                Vec4Buf V4 = Vec4Buf(vAddr);
                uint q4Base = qBase >> 2u;
                uint kv4Stride = kvStride >> 2u;
                uint kv4Off = kvHeadOff >> 2u;

                vec4 qv = Q4.d[q4Base + lane];
                vec4 ov = vec4(0.0);
                float maxScore = -3.402823466e+38;
                float sumExp = 0.0;

                for (uint kp = startPos + wid; kp < endPos; kp += 8u) {
                    uint kv4 = kp * kv4Stride + kv4Off + lane;
                    float score = subgroupAdd(dot(qv, K4.d[kv4])) * pc.scale;
                    float w;
                    if (score > maxScore) {
                        float rescale = (maxScore < -1e30) ? 0.0 : exp(maxScore - score);
                        ov *= rescale;
                        sumExp = sumExp * rescale + 1.0;
                        maxScore = score;
                        w = 1.0;
                    } else {
                        w = exp(score - maxScore);
                        sumExp += w;
                    }
                    ov += w * V4.d[kv4];
                }

                if (lane == 0u) { sMax[wid] = maxScore; sSum[wid] = sumExp; }
                sO4[wid][lane] = ov;
                barrier();

                if (wid == 0u) {
                    float gMax = -3.402823466e+38;
                    for (uint w = 0u; w < 8u; w++) gMax = max(gMax, sMax[w]);
                    float gSum = 0.0;
                    vec4 gO = vec4(0.0);
                    for (uint w = 0u; w < 8u; w++) {
                        if (sSum[w] > 0.0) {
                            float sc = exp(sMax[w] - gMax);
                            gSum += sSum[w] * sc;
                            gO += sO4[w][lane] * sc;
                        }
                    }
                    float inv = (gSum > 0.0) ? (1.0 / gSum) : 0.0;
                    O4.d[q4Base + lane] = gO * inv;
                }
                return;
            }

            // Fast path 3: headDim multiple of 4 (up to 512, e.g., Gemma4 256/512) -> 8-warp Split-KV with chunked sO4 merge!
            if ((pc.headDim & 3u) == 0u && pc.headDim <= 512u) {
                Vec4Buf Q4 = Vec4Buf(pc.qAddr);
                Vec4Buf O4 = Vec4Buf(pc.outAddr);
                Vec4Buf K4 = Vec4Buf(kAddr);
                Vec4Buf V4 = Vec4Buf(vAddr);
                uint hd4 = pc.headDim >> 2u;
                uint q4Base = qBase >> 2u;
                uint kv4Stride = kvStride >> 2u;
                uint kv4Off = kvHeadOff >> 2u;

                vec4 q0 = (lane       < hd4) ? Q4.d[q4Base + lane      ] : vec4(0.0);
                vec4 q1 = (lane + 32u < hd4) ? Q4.d[q4Base + lane + 32u] : vec4(0.0);
                vec4 q2 = (lane + 64u < hd4) ? Q4.d[q4Base + lane + 64u] : vec4(0.0);
                vec4 q3 = (lane + 96u < hd4) ? Q4.d[q4Base + lane + 96u] : vec4(0.0);
                vec4 o0 = vec4(0.0), o1 = vec4(0.0), o2 = vec4(0.0), o3 = vec4(0.0);
                float maxScore = -3.402823466e+38;
                float sumExp = 0.0;

                for (uint kp = startPos + wid; kp < endPos; kp += 8u) {
                    uint kv4 = kp * kv4Stride + kv4Off;
                    float part = 0.0;
                    if (lane       < hd4) part += dot(q0, K4.d[kv4 + lane      ]);
                    if (lane + 32u < hd4) part += dot(q1, K4.d[kv4 + lane + 32u]);
                    if (lane + 64u < hd4) part += dot(q2, K4.d[kv4 + lane + 64u]);
                    if (lane + 96u < hd4) part += dot(q3, K4.d[kv4 + lane + 96u]);
                    float score = subgroupAdd(part) * pc.scale;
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
                    if (lane       < hd4) o0 += w * V4.d[kv4 + lane      ];
                    if (lane + 32u < hd4) o1 += w * V4.d[kv4 + lane + 32u];
                    if (lane + 64u < hd4) o2 += w * V4.d[kv4 + lane + 64u];
                    if (lane + 96u < hd4) o3 += w * V4.d[kv4 + lane + 96u];
                }

                if (lane == 0u) { sMax[wid] = maxScore; sSum[wid] = sumExp; }
                sO4[wid][lane] = o0;
                barrier();
                float gMax = -3.402823466e+38;
                float gSum = 0.0;
                if (wid == 0u) {
                    for (uint w = 0u; w < 8u; w++) gMax = max(gMax, sMax[w]);
                    vec4 gO = vec4(0.0);
                    for (uint w = 0u; w < 8u; w++) {
                        if (sSum[w] > 0.0) {
                            float sc = exp(sMax[w] - gMax);
                            gSum += sSum[w] * sc;
                            gO += sO4[w][lane] * sc;
                        }
                    }
                    float inv = (gSum > 0.0) ? (1.0 / gSum) : 0.0;
                    if (lane < hd4) O4.d[q4Base + lane] = gO * inv;
                }
                if (hd4 > 32u) {
                    barrier();
                    sO4[wid][lane] = o1;
                    barrier();
                    if (wid == 0u && lane + 32u < hd4) {
                        vec4 gO = vec4(0.0);
                        for (uint w = 0u; w < 8u; w++) if (sSum[w] > 0.0) gO += sO4[w][lane] * exp(sMax[w] - gMax);
                        O4.d[q4Base + lane + 32u] = gO * ((gSum > 0.0) ? (1.0 / gSum) : 0.0);
                    }
                }
                if (hd4 > 64u) {
                    barrier();
                    sO4[wid][lane] = o2;
                    barrier();
                    if (wid == 0u && lane + 64u < hd4) {
                        vec4 gO = vec4(0.0);
                        for (uint w = 0u; w < 8u; w++) if (sSum[w] > 0.0) gO += sO4[w][lane] * exp(sMax[w] - gMax);
                        O4.d[q4Base + lane + 64u] = gO * ((gSum > 0.0) ? (1.0 / gSum) : 0.0);
                    }
                }
                if (hd4 > 96u) {
                    barrier();
                    sO4[wid][lane] = o3;
                    barrier();
                    if (wid == 0u && lane + 96u < hd4) {
                        vec4 gO = vec4(0.0);
                        for (uint w = 0u; w < 8u; w++) if (sSum[w] > 0.0) gO += sO4[w][lane] * exp(sMax[w] - gMax);
                        O4.d[q4Base + lane + 96u] = gO * ((gSum > 0.0) ? (1.0 / gSum) : 0.0);
                    }
                }
                return;
            }

            // Generic scalar fallback for arbitrary non-multiple-of-4 headDim (warp 0).
            if (wid != 0u) return;
            FloatBuf Q = FloatBuf(pc.qAddr);
            FloatBuf Out = FloatBuf(pc.outAddr);
            FloatBuf KC = FloatBuf(kAddr);
            FloatBuf VC = FloatBuf(vAddr);
            float maxScore = -3.402823466e+38;
            float sumExp = 0.0;
            for (uint d = lane; d < pc.headDim; d += 32u) Out.d[qBase + d] = 0.0;
            for (uint kp = startPos; kp < endPos; kp++) {
                uint kvBase = kp * kvStride + kvHeadOff;
                float part = 0.0;
                for (uint d = lane; d < pc.headDim; d += 32u) part += Q.d[qBase + d] * KC.d[kvBase + d];
                float score = subgroupAdd(part) * pc.scale;
                float w;
                if (score > maxScore) {
                    float rescale = (maxScore < -1e30) ? 0.0 : exp(maxScore - score);
                    for (uint d = lane; d < pc.headDim; d += 32u) Out.d[qBase + d] *= rescale;
                    sumExp = sumExp * rescale + 1.0;
                    maxScore = score;
                    w = 1.0;
                } else {
                    w = exp(score - maxScore);
                    sumExp += w;
                }
                for (uint d = lane; d < pc.headDim; d += 32u) Out.d[qBase + d] += w * VC.d[kvBase + d];
            }
            float invSum = (sumExp > 0.0) ? (1.0 / sumExp) : 0.0;
            for (uint d = lane; d < pc.headDim; d += 32u) Out.d[qBase + d] *= invSum;
        }
        """;

    // 16-warp Split-KV Flash-Decoding GQA kernel for single-token decode (headDim == 64 or 128 -> 512 threads/head!).
    private static string BuildGqaAttnDecode() => Header + """

        layout(local_size_x = 32, local_size_y = 16, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t qAddr, kCacheAddr, vCacheAddr, outAddr, posAddr;
            uint nHeads, nKvHeads, headDim, nTok, swaWindow, tableMode;
            float scale;
        } pc;
        shared float sMax[16];
        shared float sSum[16];
        shared vec4 sO4[16][32];

        void main() {
            uint h = gl_WorkGroupID.x;
            uint t = gl_WorkGroupID.y;
            if (h >= pc.nHeads || t >= pc.nTok) return;
            uint lane = gl_LocalInvocationID.x, wid = gl_LocalInvocationID.y;
            uint pos = uint(IntBuf(pc.posAddr).d[t]);
            uint startPos = (pc.swaWindow > 0u && pos + 1u > pc.swaWindow) ? (pos + 1u - pc.swaWindow) : 0u;
            uint endPos = pos + 1u;
            uint kvh = h / (pc.nHeads / pc.nKvHeads);
            uint kvStride = pc.nKvHeads * pc.headDim;
            uint kvHeadOff = kvh * pc.headDim;
            uint qBase = (t * pc.nHeads + h) * pc.headDim;
            uint64_t kAddr = (pc.tableMode != 0u) ? U64Buf(pc.kCacheAddr).d[t] : pc.kCacheAddr;
            uint64_t vAddr = (pc.tableMode != 0u) ? U64Buf(pc.vCacheAddr).d[t] : pc.vCacheAddr;

            if (pc.headDim == 64u) {
                Vec2Buf Q2 = Vec2Buf(pc.qAddr), O2 = Vec2Buf(pc.outAddr), K2 = Vec2Buf(kAddr), V2 = Vec2Buf(vAddr);
                uint q2Base = qBase >> 1u, kv2Stride = kvStride >> 1u, kv2Off = kvHeadOff >> 1u;
                vec2 qv = Q2.d[q2Base + lane], ov = vec2(0.0);
                float maxScore = -3.402823466e+38, sumExp = 0.0;
                for (uint kp = startPos + wid; kp < endPos; kp += 16u) {
                    uint kv2 = kp * kv2Stride + kv2Off + lane;
                    float score = subgroupAdd(dot(qv, K2.d[kv2])) * pc.scale;
                    float w;
                    if (score > maxScore) {
                        float rescale = (maxScore < -1e30) ? 0.0 : exp(maxScore - score);
                        ov *= rescale; sumExp = sumExp * rescale + 1.0; maxScore = score; w = 1.0;
                    } else { w = exp(score - maxScore); sumExp += w; }
                    ov += w * V2.d[kv2];
                }
                if (lane == 0u) { sMax[wid] = maxScore; sSum[wid] = sumExp; }
                sO4[wid][lane].xy = ov;
                barrier();
                if (wid == 0u) {
                    float gMax = -3.402823466e+38;
                    for (uint w = 0u; w < 16u; w++) gMax = max(gMax, sMax[w]);
                    float gSum = 0.0; vec2 gO = vec2(0.0);
                    for (uint w = 0u; w < 16u; w++) if (sSum[w] > 0.0) { float sc = exp(sMax[w] - gMax); gSum += sSum[w] * sc; gO += sO4[w][lane].xy * sc; }
                    O2.d[q2Base + lane] = gO * ((gSum > 0.0) ? (1.0 / gSum) : 0.0);
                }
                return;
            }

            // headDim == 128
            Vec4Buf Q4 = Vec4Buf(pc.qAddr), O4 = Vec4Buf(pc.outAddr), K4 = Vec4Buf(kAddr), V4 = Vec4Buf(vAddr);
            uint q4Base = qBase >> 2u, kv4Stride = kvStride >> 2u, kv4Off = kvHeadOff >> 2u;
            vec4 qv = Q4.d[q4Base + lane], ov = vec4(0.0);
            float maxScore = -3.402823466e+38, sumExp = 0.0;
            for (uint kp = startPos + wid; kp < endPos; kp += 16u) {
                uint kv4 = kp * kv4Stride + kv4Off + lane;
                float score = subgroupAdd(dot(qv, K4.d[kv4])) * pc.scale;
                float w;
                if (score > maxScore) {
                    float rescale = (maxScore < -1e30) ? 0.0 : exp(maxScore - score);
                    ov *= rescale; sumExp = sumExp * rescale + 1.0; maxScore = score; w = 1.0;
                } else { w = exp(score - maxScore); sumExp += w; }
                ov += w * V4.d[kv4];
            }
            if (lane == 0u) { sMax[wid] = maxScore; sSum[wid] = sumExp; }
            sO4[wid][lane] = ov;
            barrier();
            if (wid == 0u) {
                float gMax = -3.402823466e+38;
                for (uint w = 0u; w < 16u; w++) gMax = max(gMax, sMax[w]);
                float gSum = 0.0; vec4 gO = vec4(0.0);
                for (uint w = 0u; w < 16u; w++) if (sSum[w] > 0.0) { float sc = exp(sMax[w] - gMax); gSum += sSum[w] * sc; gO += sO4[w][lane] * sc; }
                O4.d[q4Base + lane] = gO * ((gSum > 0.0) ? (1.0 / gSum) : 0.0);
            }
        }
        """;

    // Shared-memory tiled FlashAttention prefill kernel: 8 warps = 8 consecutive query tokens sharing 16-token SMEM K/V tiles!
    // Cuts global K/V reads 8x and eliminates split-KV merge barrier on headDim == 64 or 128 when tableMode == 0.
    private static string BuildGqaAttnPrefill() => Header + """

        layout(local_size_x = 32, local_size_y = 8, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t qAddr, kCacheAddr, vCacheAddr, outAddr, posAddr;
            uint nHeads, nKvHeads, headDim, nTok, swaWindow, tableMode;
            float scale;
        } pc;
        shared vec4 sK[16][32];
        shared vec4 sV[16][32];

        void main() {
            uint h = gl_WorkGroupID.x;
            uint t0 = gl_WorkGroupID.y * 8u;
            if (h >= pc.nHeads || t0 >= pc.nTok) return;

            uint lane = gl_LocalInvocationID.x;
            uint wid  = gl_LocalInvocationID.y;
            uint t = t0 + wid;
            bool validTok = t < pc.nTok;

            IntBuf Pos = IntBuf(pc.posAddr);
            uint pos0 = uint(Pos.d[t0]);
            uint lastT = min(t0 + 7u, pc.nTok - 1u);
            uint posLast = uint(Pos.d[lastT]);
            uint minStart = (pc.swaWindow > 0u && pos0 + 1u > pc.swaWindow) ? (pos0 + 1u - pc.swaWindow) : 0u;
            uint maxEnd = posLast + 1u;

            uint myPos = validTok ? uint(Pos.d[t]) : pos0;
            uint myStart = (pc.swaWindow > 0u && myPos + 1u > pc.swaWindow) ? (myPos + 1u - pc.swaWindow) : 0u;
            uint myEnd = myPos + 1u;

            uint kvh = h / (pc.nHeads / pc.nKvHeads);
            uint kvStride = pc.nKvHeads * pc.headDim;
            uint kvHeadOff = kvh * pc.headDim;

            if (pc.headDim == 64u) {
                Vec2Buf Q2 = Vec2Buf(pc.qAddr), O2 = Vec2Buf(pc.outAddr), K2 = Vec2Buf(pc.kCacheAddr), V2 = Vec2Buf(pc.vCacheAddr);
                uint kv2Stride = kvStride >> 1u, kv2Off = kvHeadOff >> 1u;
                uint q2Base = validTok ? (((t * pc.nHeads + h) * 64u) >> 1u) : 0u;
                vec2 qv = validTok ? Q2.d[q2Base + lane] : vec2(0.0);
                vec2 ov = vec2(0.0);
                float maxScore = -3.402823466e+38, sumExp = 0.0;

                for (uint kb = minStart; kb < maxEnd; kb += 16u) {
                    for (uint r = 0u; r < 2u; r++) {
                        uint ki = r * 8u + wid;
                        uint kp = kb + ki;
                        if (kp < maxEnd) {
                            uint kv2 = kp * kv2Stride + kv2Off + lane;
                            sK[ki][lane].xy = K2.d[kv2];
                            sV[ki][lane].xy = V2.d[kv2];
                        }
                    }
                    barrier();
                    if (validTok) {
                        uint tileLen = min(16u, maxEnd - kb);
                        uint lo = (myStart > kb) ? (myStart - kb) : 0u;
                        uint hi = (myEnd > kb) ? min(tileLen, myEnd - kb) : 0u;
                        for (uint ki = lo; ki < hi; ki++) {
                            float score = subgroupAdd(dot(qv, sK[ki][lane].xy)) * pc.scale;
                            float w;
                            if (score > maxScore) {
                                float rescale = (maxScore < -1e30) ? 0.0 : exp(maxScore - score);
                                ov *= rescale; sumExp = sumExp * rescale + 1.0; maxScore = score; w = 1.0;
                            } else { w = exp(score - maxScore); sumExp += w; }
                            ov += w * sV[ki][lane].xy;
                        }
                    }
                    barrier();
                }
                if (validTok) O2.d[q2Base + lane] = ov * ((sumExp > 0.0) ? (1.0 / sumExp) : 0.0);
                return;
            }

            // headDim == 128
            Vec4Buf Q4 = Vec4Buf(pc.qAddr), O4 = Vec4Buf(pc.outAddr), K4 = Vec4Buf(pc.kCacheAddr), V4 = Vec4Buf(pc.vCacheAddr);
            uint kv4Stride = kvStride >> 2u, kv4Off = kvHeadOff >> 2u;
            uint q4Base = validTok ? (((t * pc.nHeads + h) * 128u) >> 2u) : 0u;
            vec4 qv = validTok ? Q4.d[q4Base + lane] : vec4(0.0);
            vec4 ov = vec4(0.0);
            float maxScore = -3.402823466e+38, sumExp = 0.0;

            for (uint kb = minStart; kb < maxEnd; kb += 16u) {
                for (uint r = 0u; r < 2u; r++) {
                    uint ki = r * 8u + wid;
                    uint kp = kb + ki;
                    if (kp < maxEnd) {
                        uint kv4 = kp * kv4Stride + kv4Off + lane;
                        sK[ki][lane] = K4.d[kv4];
                        sV[ki][lane] = V4.d[kv4];
                    }
                }
                barrier();
                if (validTok) {
                    uint tileLen = min(16u, maxEnd - kb);
                    uint lo = (myStart > kb) ? (myStart - kb) : 0u;
                    uint hi = (myEnd > kb) ? min(tileLen, myEnd - kb) : 0u;
                    for (uint ki = lo; ki < hi; ki++) {
                        float score = subgroupAdd(dot(qv, sK[ki][lane])) * pc.scale;
                        float w;
                        if (score > maxScore) {
                            float rescale = (maxScore < -1e30) ? 0.0 : exp(maxScore - score);
                            ov *= rescale; sumExp = sumExp * rescale + 1.0; maxScore = score; w = 1.0;
                        } else { w = exp(score - maxScore); sumExp += w; }
                        ov += w * sV[ki][lane];
                    }
                }
                barrier();
            }
            if (validTok) O4.d[q4Base + lane] = ov * ((sumExp > 0.0) ? (1.0 / sumExp) : 0.0);
        }
        """;

    // GPU-side quantized token embedding lookup shader: eliminates CPU dequant + Staging upload + TransferBarrier for VRAM-resident TokenEmbd!
    private static string BuildEmbedLookup() => Header + """

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC {
            uint64_t wAddr;
            uint64_t tokAddr;
            uint64_t outAddr;
            uint embd;
            uint nTok;
            uint rowBytes;
            uint typeCode; // 0=F32, 1=F16, 2=BF16, 3=Q8_0, 4=Q6_K, 5=Q4_K, 6=Q5_0, 7=Q4_0
            float scale;
        } pc;

        void main() {
            uint i = gl_GlobalInvocationID.x;
            uint t = gl_WorkGroupID.y;
            if (i >= pc.embd || t >= pc.nTok) return;
            uint tokId = uint(IntBuf(pc.tokAddr).d[t]);
            uint64_t rowBase = pc.wAddr + uint64_t(tokId) * uint64_t(pc.rowBytes);
            float val = 0.0;

            if (pc.typeCode == 0u) {
                val = FloatBuf(rowBase).d[i];
            } else if (pc.typeCode == 1u) {
                val = fp16(uint(U16Buf(rowBase).d[i]));
            } else if (pc.typeCode == 2u) {
                val = bf16(uint(U16Buf(rowBase).d[i]));
            } else if (pc.typeCode == 3u) { // Q8_0
                uint bi = i >> 5u, l = i & 31u;
                float d = fp16(uint(U16Buf(rowBase).d[bi * 17u]));
                val = d * float(SByteBuf(rowBase).d[bi * 34u + 2u + l]);
            } else if (pc.typeCode == 4u) { // Q6_K
                uint bi = i >> 8u, rem = i & 255u;
                uint n = rem >> 7u, r128 = rem & 127u;
                uint q = r128 >> 5u, l = r128 & 31u, isHalf = l >> 4u;
                float d = fp16(uint(U16Buf(rowBase).d[bi * 105u + 104u]));
                float sc = float(SByteBuf(rowBase).d[bi * 210u + 192u + n * 8u + q * 2u + isHalf]);
                uint qlB = uint(ByteBuf(rowBase).d[bi * 210u + n * 64u + (q & 1u) * 32u + l]);
                uint qhB = uint(ByteBuf(rowBase).d[bi * 210u + 128u + n * 32u + l]);
                int qv = int(((qlB >> ((q >> 1u) * 4u)) & 15u) | (((qhB >> (q * 2u)) & 3u) << 4u)) - 32;
                val = d * sc * float(qv);
            } else if (pc.typeCode == 5u) { // Q4_K
                uint bi = i >> 8u, rem = i & 255u;
                uint sub = rem >> 5u, j = sub >> 1u, shN = (sub & 1u) * 4u, l = rem & 31u;
                UIntBuf WU = UIntBuf(rowBase);
                uint boU = bi * 36u;
                uint hd = WU.d[boU];
                float d = fp16(hd & 0xFFFFu), dmin = fp16(hd >> 16u);
                uint sc0 = WU.d[boU + 1u], sc1 = WU.d[boU + 2u], sc2 = WU.d[boU + 3u];
                float sc, mn;
                if (sub < 4u) {
                    uint sh = sub * 8u;
                    sc = float((sc0 >> sh) & 63u); mn = float((sc1 >> sh) & 63u);
                } else {
                    uint sh = (sub - 4u) * 8u;
                    uint b0 = (sc2 >> sh) & 255u, b1 = (sc0 >> sh) & 255u, b2 = (sc1 >> sh) & 255u;
                    sc = float((b0 & 15u) | ((b1 >> 6u) << 4u));
                    mn = float((b0 >> 4u) | ((b2 >> 6u) << 4u));
                }
                uint qb = uint(ByteBuf(rowBase).d[bi * 144u + 16u + j * 32u + l]);
                val = d * sc * float((qb >> shN) & 15u) - dmin * mn;
            } else if (pc.typeCode == 6u) { // Q5_0
                uint bi = i >> 5u, l = i & 31u, hi = l >> 4u, l16 = l & 15u;
                uint bo16 = bi * 11u;
                float d = fp16(uint(U16Buf(rowBase).d[bo16]));
                uint qh = (uint(U16Buf(rowBase).d[bo16 + 1u + hi]) >> l16) & 1u;
                uint qb = uint(ByteBuf(rowBase).d[bi * 22u + 6u + l16]);
                val = d * float(int(((qb >> (hi * 4u)) & 15u) | (qh << 4u)) - 16);
            } else if (pc.typeCode == 7u) { // Q4_0
                uint bi = i >> 5u, l = i & 31u, hi = l >> 4u, l16 = l & 15u;
                float d = fp16(uint(U16Buf(rowBase).d[bi * 9u]));
                uint qb = uint(ByteBuf(rowBase).d[bi * 18u + 2u + l16]);
                val = d * float(int((qb >> (hi * 4u)) & 15u) - 8);
            }
            FloatBuf(pc.outAddr).d[t * pc.embd + i] = val * pc.scale;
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

        layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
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
                // Register-cached fast path for kernelSize == 4 (eliminates 6x global St reads/writes per token!).
                if (pc.kernelSize == 4u) {
                    float w0 = W.d[wBase], w1 = W.d[wBase + 1u], w2 = W.d[wBase + 2u], w3 = W.d[wBase + 3u];
                    float s0 = St.d[stBase], s1 = St.d[stBase + 1u], s2 = St.d[stBase + 2u];
                    for (uint t = 0u; t < pc.nTok; t++) {
                        uint idx = t * pc.channels + c;
                        float cur = Inp.d[idx];
                        float acc = fma(s0, w0, fma(s1, w1, fma(s2, w2, cur * w3)));
                        s0 = s1; s1 = s2; s2 = cur;
                        Out.d[idx] = silu(acc);
                    }
                    St.d[stBase] = s0;
                    St.d[stBase + 1u] = s1;
                    St.d[stBase + 2u] = s2;
                } else {
                    for (uint t = 0u; t < pc.nTok; t++) {
                        float cur = Inp.d[t * pc.channels + c];
                        float acc = 0.0;
                        for (uint k = 0u; k < histLen; k++) acc += St.d[stBase + k] * W.d[wBase + k];
                        acc += cur * W.d[wBase + histLen];
                        for (uint k = 0u; k + 1u < histLen; k++) St.d[stBase + k] = St.d[stBase + k + 1u];
                        if (histLen > 0u) St.d[stBase + histLen - 1u] = cur;
                        Out.d[t * pc.channels + c] = silu(acc);
                    }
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
            bool isActive = j < pc.headDim;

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
                float qv = isActive ? ConvOut.d[cBase + hk * pc.headDim + j] : 0.0;
                float kv = isActive ? ConvOut.d[cBase + keyDim + hk * pc.headDim + j] : 0.0;
                float vv = isActive ? ConvOut.d[cBase + 2u * keyDim + hv * pc.headDim + j] : 0.0;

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
                if (isActive) {
                    qS[j] = qv * inversesqrt(redQ[0] + pc.eps);
                    kS[j] = kv * inversesqrt(redK[0] + pc.eps);
                }
                barrier();

                if (isActive) {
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
                }
                barrier();
            }
        }
        """;

    // High-occupancy 1-warp register-resident Qwen3.5 Gated DeltaNet for headDim == 128!
    // Why: launches 32 WGs per V-head (512 WGs = 4 warps/SM saturating all 4 RTX 4090 warp schedulers/SM!),
    // holds all 16 state floats/thread in 4 named vec4 hardware registers (zero spill, 256x less global State traffic), and uses 0 WG barriers!
    private static string BuildQwen35Gdn128()
    {
        var sb = new System.Text.StringBuilder(4096);
        sb.Append(Header.Replace(
            "#extension GL_KHR_shader_subgroup_arithmetic : require",
            "#extension GL_KHR_shader_subgroup_arithmetic : require\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_shuffle : require",
            StringComparison.Ordinal));
        sb.Append("""

        layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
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
            uint tableMode;
            float eps;
        } pc;

        shared vec4 qS[32];
        shared vec4 kS[32];

        void main() {
            uint wg = gl_WorkGroupID.x;
            uint hv = wg >> 5u;
            uint tileJ = wg & 31u;
            uint seqIdx = gl_WorkGroupID.y;
            if (hv >= pc.nVHeads) return;

            uint lane = gl_LocalInvocationID.x;
            uint col = lane & 3u;
            uint seg = lane >> 2u; // 0..7 (each lane owns 16 rows = 4 vec4s!)
            uint j = (tileJ << 2u) + col;

            uint hk = hv % pc.nKHeads;
            uint keyDim = pc.nKHeads * 128u;
            uint valDim = pc.nVHeads * 128u;
            uint convDim = keyDim * 2u + valDim;
            float ssmAVal = FloatBuf(pc.ssmAAddr).d[hv];
            float dtBiasVal = FloatBuf(pc.dtBiasAddr).d[hv];

            FloatBuf ConvOut = FloatBuf(pc.convOutAddr);
            Vec4Buf Conv4 = Vec4Buf(pc.convOutAddr);
            FloatBuf Alpha = FloatBuf(pc.alphaAddr);
            FloatBuf Beta = FloatBuf(pc.betaAddr);
            FloatBuf Out = FloatBuf(pc.outAddr);

            uint64_t stAddr = (pc.tableMode != 0u) ? U64Buf(pc.ssmStateAddr).d[seqIdx] : pc.ssmStateAddr;
            FloatBuf State = FloatBuf(stAddr);
            uint stBase = hv * 16384u + seg * 2048u + j;

            // Load 16 state floats into 4 named vec4 hardware registers ONCE before the token loop!
            vec4 s0 = vec4(State.d[stBase +    0u], State.d[stBase +  128u], State.d[stBase +  256u], State.d[stBase +  384u]);
            vec4 s1 = vec4(State.d[stBase +  512u], State.d[stBase +  640u], State.d[stBase +  768u], State.d[stBase +  896u]);
            vec4 s2 = vec4(State.d[stBase + 1024u], State.d[stBase + 1152u], State.d[stBase + 1280u], State.d[stBase + 1408u]);
            vec4 s3 = vec4(State.d[stBase + 1536u], State.d[stBase + 1664u], State.d[stBase + 1792u], State.d[stBase + 1920u]);

            uint kOff = seg * 4u;
            uint tStart = (pc.tableMode != 0u) ? seqIdx : 0u;
            uint tEnd   = (pc.tableMode != 0u) ? (seqIdx + 1u) : pc.nTok;

            for (uint t = tStart; t < tEnd; t++) {
                uint c4Base = (t * convDim) >> 2u;
                vec4 q4 = Conv4.d[c4Base + (hk << 5u) + lane];
                vec4 k4 = Conv4.d[c4Base + (keyDim >> 2u) + (hk << 5u) + lane];
                float qInv = inversesqrt(subgroupAdd(dot(q4, q4)) + pc.eps);
                float kInv = inversesqrt(subgroupAdd(dot(k4, k4)) + pc.eps);
                qS[lane] = q4 * qInv;
                kS[lane] = k4 * kInv;
                subgroupBarrier();

                float decay = exp(ssmAVal * softplus(Alpha.d[t * pc.nVHeads + hv] + dtBiasVal));
                float betaVal = sigmoid(Beta.d[t * pc.nVHeads + hv]);
                float vv = ConvOut.d[t * convDim + 2u * keyDim + hv * 128u + j];

                vec4 k0 = kS[kOff + 0u], k1 = kS[kOff + 1u], k2 = kS[kOff + 2u], k3 = kS[kOff + 3u];
                float predPart = dot(s0, k0) + dot(s1, k1) + dot(s2, k2) + dot(s3, k3);
                predPart += subgroupShuffleXor(predPart, 4u);
                predPart += subgroupShuffleXor(predPart, 8u);
                float rawPred = predPart + subgroupShuffleXor(predPart, 16u);

                float deltaJ = (vv - rawPred * decay) * betaVal;
                vec4 vDecay = vec4(decay);
                vec4 vDelta = vec4(deltaJ);

                s0 = fma(s0, vDecay, vDelta * k0);
                s1 = fma(s1, vDecay, vDelta * k1);
                s2 = fma(s2, vDecay, vDelta * k2);
                s3 = fma(s3, vDecay, vDelta * k3);

                float outPart = dot(s0, qS[kOff + 0u]) + dot(s1, qS[kOff + 1u]) + dot(s2, qS[kOff + 2u]) + dot(s3, qS[kOff + 3u]);
                outPart += subgroupShuffleXor(outPart, 4u);
                outPart += subgroupShuffleXor(outPart, 8u);
                float outJ = (outPart + subgroupShuffleXor(outPart, 16u)) * 0.08838834764831845;
                if (seg == 0u) Out.d[t * valDim + hv * 128u + j] = outJ;
                subgroupBarrier();
            }

            State.d[stBase +    0u] = s0.x; State.d[stBase +  128u] = s0.y; State.d[stBase +  256u] = s0.z; State.d[stBase +  384u] = s0.w;
            State.d[stBase +  512u] = s1.x; State.d[stBase +  640u] = s1.y; State.d[stBase +  768u] = s1.z; State.d[stBase +  896u] = s1.w;
            State.d[stBase + 1024u] = s2.x; State.d[stBase + 1152u] = s2.y; State.d[stBase + 1280u] = s2.z; State.d[stBase + 1408u] = s2.w;
            State.d[stBase + 1536u] = s3.x; State.d[stBase + 1664u] = s3.y; State.d[stBase + 1792u] = s3.z; State.d[stBase + 1920u] = s3.w;
        }
        """);
        return sb.ToString();
    }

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
