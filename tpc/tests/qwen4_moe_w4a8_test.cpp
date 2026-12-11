// SPDX-License-Identifier: Apache-2.0
// Standalone Gaudi2 TPC simulator (or device, TPC_RUNNER=1) benchmark & accuracy test for
// Qwen4 W4A8 MoE kernels (qwen4_moe_w4a8_w13_gaudi2 + qwen4_moe_w4a8_w2_gaudi2) vs FP8
// inkling2_moe on exact Qwen4 shapes (H=2048, I=512, E=256, K=8, B=1, 4, 8).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "habana/tensor.h"
#include "inkling2_moe_gaudi2.hpp"
#include "qwen4_moe_w4a8_gaudi2.hpp"
#include "tpc_test_core_api.h"

extern "C" tpc_lib_api::GlueCodeReturn InstantiateTpcKernel(tpc_lib_api::HabanaKernelParams* params,
                                                            tpc_lib_api::HabanaKernelInstantiation* instance);

namespace
{
static float F8ToF32(uint8_t b)
{
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 0x7;
    if (e == 0 && m == 0)
        return 0.0f;
    const float v = (e == 0) ? (m / 8.0f) * std::ldexp(1.0f, -6) : (1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7);
    return s ? -v : v;
}

static uint8_t RandF8(std::mt19937& rng)
{
    const uint32_t r = rng();
    return static_cast<uint8_t>((r & 0x80u) | (0x08u + (r % 0x60u)));
}

static float LutNibbleToF32(const int32_t lut[4], uint8_t nib)
{
    const uint32_t word = static_cast<uint32_t>(lut[(nib >> 2) & 3]);
    const uint8_t f8 = static_cast<uint8_t>((word >> ((nib & 3) * 8)) & 0xFFu);
    return F8ToF32(f8);
}

static bool VerifyCodebooks()
{
    const float expected_int4[16] = {
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f,
        -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f,
    };
    const float expected_fp4[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    for (uint8_t q = 0; q < 16; q++)
    {
        if (LutNibbleToF32(qwen4_w4a8_tpc::kInt4Lut, q) != expected_int4[q])
        {
            printf("INT4 LUT mismatch at nibble %u\n", q);
            return false;
        }
        if (LutNibbleToF32(qwen4_w4a8_tpc::kFp4E2M1Lut, q) != expected_fp4[q])
        {
            printf("FP4 E2M1 LUT mismatch at nibble %u\n", q);
            return false;
        }
    }
    return true;
}

template <class T, int N>
void Describe(tpc_lib_api::Tensor* t, tpc_lib_api::TensorDataType dt, const test::Tensor<T, N>& src)
{
    t->geometry.dims = N;
    t->geometry.dataType = dt;
    for (int i = 0; i < N; i++)
        t->geometry.maxSizes[i] = t->geometry.minSizes[i] = src.Size(i);
}

struct ModeConfig
{
    const char* name;
    const int32_t* lut;
    bool group128;
};

int RunSuite(int H, int I, int E, int topK, const std::vector<int>& batches)
{
    const int twoI = 2 * I;
    const int nGroups = I / 128;
    const int nOutBlks = H / 256;
    const float fp8_max = 240.0f;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    // FP8 baseline packed weights (for cycle comparison on identical routing).
    const uint64_t w13F8Sz[] = {256u, (uint64_t)H, (uint64_t)nGroups, (uint64_t)E};
    const uint64_t s13F8Sz[] = {(uint64_t)twoI, (uint64_t)E};
    const uint64_t w2F8Sz[] = {256u, (uint64_t)I, (uint64_t)nOutBlks, (uint64_t)E};
    const uint64_t s2F8Sz[] = {(uint64_t)H, (uint64_t)E};

    test::Tensor<uint8_t, 4> w13_f8_packed(w13F8Sz);
    test::Tensor<float, 2> s13_f8_packed(s13F8Sz);
    test::Tensor<uint8_t, 4> w2_f8_packed(w2F8Sz);
    test::Tensor<float, 2> s2_f8_packed(s2F8Sz);

    // W4A8 packed weights (exactly HALF the bytes of FP8!).
    const uint64_t w13W4Sz[] = {256u, (uint64_t)(H / 2), (uint64_t)nGroups, (uint64_t)E};
    const uint64_t w2W4Sz[] = {256u, (uint64_t)(I / 2), (uint64_t)nOutBlks, (uint64_t)E};
    test::Tensor<uint8_t, 4> w13_w4_packed(w13W4Sz);
    test::Tensor<uint8_t, 4> w2_w4_packed(w2W4Sz);

    const uint64_t s13PcSz[] = {(uint64_t)twoI, 1u, (uint64_t)E};
    const uint64_t s2PcSz[] = {(uint64_t)H, 1u, (uint64_t)E};
    const uint64_t s13G128Sz[] = {(uint64_t)twoI, (uint64_t)(H / 128), (uint64_t)E};
    const uint64_t s2G128Sz[] = {(uint64_t)H, (uint64_t)(I / 128), (uint64_t)E};

    test::Tensor<float, 3> s13_pc(s13PcSz), s2_pc(s2PcSz);
    test::Tensor<float, 3> s13_g128(s13G128Sz), s2_g128(s2G128Sz);

    // Lazy per-expert reference nibbles & scales so E=256 initializes only active experts.
    std::vector<bool> expert_ready(E, false);
    std::vector<std::vector<uint8_t>> w13_nib_ref(E);
    std::vector<std::vector<uint8_t>> w2_nib_ref(E);
    std::vector<std::vector<float>> s13_pc_ref(E), s2_pc_ref(E);
    std::vector<std::vector<float>> s13_g128_ref(E), s2_g128_ref(E);

    auto ensure_expert = [&](int e) {
        if (expert_ready[e])
            return;
        expert_ready[e] = true;
        w13_nib_ref[e].resize((size_t)twoI * H);
        w2_nib_ref[e].resize((size_t)H * I);
        s13_pc_ref[e].resize(twoI);
        s2_pc_ref[e].resize(H);
        s13_g128_ref[e].resize((size_t)(H / 128) * twoI);
        s2_g128_ref[e].resize((size_t)(I / 128) * H);

        for (int n = 0; n < twoI; n++)
        {
            s13_pc_ref[e][n] = 0.002f + 0.003f * std::fabs(u(rng));
            for (int kg = 0; kg < H / 128; kg++)
                s13_g128_ref[e][(size_t)kg * twoI + n] = 0.002f + 0.003f * std::fabs(u(rng));
            for (int k = 0; k < H; k++)
                w13_nib_ref[e][(size_t)n * H + k] = static_cast<uint8_t>(rng() & 0xFu);
        }
        for (int blk = 0; blk < nGroups; blk++)
        {
            for (int j = 0; j < 64; j++)
            {
                const int i_e = blk * 128 + 2 * j;
                const int i_o = i_e + 1;
                const int rows[4] = {2 * i_e, 2 * i_o, 2 * i_e + 1, 2 * i_o + 1};
                for (int r = 0; r < 4; r++)
                {
                    s13_f8_packed.Data()[(size_t)e * twoI + blk * 256 + r * 64 + j] = s13_pc_ref[e][rows[r]];
                    s13_pc.Data()[(size_t)e * twoI + blk * 256 + r * 64 + j] = s13_pc_ref[e][rows[r]];
                    for (int kg = 0; kg < H / 128; kg++)
                    {
                        const size_t sd = ((size_t)e * (H / 128) + kg) * twoI + blk * 256 + r * 64 + j;
                        s13_g128.Data()[sd] = s13_g128_ref[e][(size_t)kg * twoI + rows[r]];
                    }
                }
                for (int kp = 0; kp < H / 2; kp++)
                {
                    const int k0 = 2 * kp;
                    const int k1 = k0 + 1;
                    const size_t dst_w4 = (((size_t)e * nGroups + blk) * (H / 2) + kp) * 256 + 4 * j;
                    const size_t dst_f8_0 = (((size_t)e * nGroups + blk) * H + k0) * 256 + 4 * j;
                    const size_t dst_f8_1 = (((size_t)e * nGroups + blk) * H + k1) * 256 + 4 * j;
                    for (int r = 0; r < 4; r++)
                    {
                        const uint8_t q0 = w13_nib_ref[e][(size_t)rows[r] * H + k0];
                        const uint8_t q1 = w13_nib_ref[e][(size_t)rows[r] * H + k1];
                        w13_w4_packed.Data()[dst_w4 + r] = static_cast<uint8_t>((q1 << 4) | (q0 & 0xFu));
                        w13_f8_packed.Data()[dst_f8_0 + r] = RandF8(rng);
                        w13_f8_packed.Data()[dst_f8_1 + r] = RandF8(rng);
                    }
                }
            }
        }

        for (int h = 0; h < H; h++)
        {
            s2_pc_ref[e][h] = 0.002f + 0.003f * std::fabs(u(rng));
            for (int sg = 0; sg < I / 128; sg++)
                s2_g128_ref[e][(size_t)sg * H + h] = 0.002f + 0.003f * std::fabs(u(rng));
            for (int i = 0; i < I; i++)
                w2_nib_ref[e][(size_t)h * I + i] = static_cast<uint8_t>(rng() & 0xFu);
        }
        for (int blk = 0; blk < nOutBlks; blk++)
        {
            for (int j = 0; j < 64; j++)
            {
                const int rows[4] = {
                    blk * 256 + 2 * j,
                    blk * 256 + 2 * j + 1,
                    blk * 256 + 128 + 2 * j,
                    blk * 256 + 128 + 2 * j + 1,
                };
                for (int r = 0; r < 4; r++)
                {
                    s2_f8_packed.Data()[(size_t)e * H + blk * 256 + r * 64 + j] = s2_pc_ref[e][rows[r]];
                    s2_pc.Data()[(size_t)e * H + blk * 256 + r * 64 + j] = s2_pc_ref[e][rows[r]];
                    for (int sg = 0; sg < I / 128; sg++)
                    {
                        const size_t sd = ((size_t)e * (I / 128) + sg) * H + blk * 256 + r * 64 + j;
                        s2_g128.Data()[sd] = s2_g128_ref[e][(size_t)sg * H + rows[r]];
                    }
                }
                for (int g = 0; g < nGroups; g++)
                {
                    for (int eo = 0; eo < 2; eo++)
                    {
                        for (int qp = 0; qp < 32; qp++)
                        {
                            const int q0_idx = 2 * qp;
                            const int q1_idx = q0_idx + 1;
                            const int orig_i0 = g * 128 + 2 * q0_idx + eo;
                            const int orig_i1 = g * 128 + 2 * q1_idx + eo;
                            const int pack_k0 = g * 128 + eo * 64 + q0_idx;
                            const int pack_k1 = g * 128 + eo * 64 + q1_idx;
                            const int pack_kp = pack_k0 / 2;
                            const size_t dst_w4 = (((size_t)e * nOutBlks + blk) * (I / 2) + pack_kp) * 256 + 4 * j;
                            const size_t dst_f8_0 = (((size_t)e * nOutBlks + blk) * I + pack_k0) * 256 + 4 * j;
                            const size_t dst_f8_1 = (((size_t)e * nOutBlks + blk) * I + pack_k1) * 256 + 4 * j;
                            for (int r = 0; r < 4; r++)
                            {
                                const uint8_t n0 = w2_nib_ref[e][(size_t)rows[r] * I + orig_i0];
                                const uint8_t n1 = w2_nib_ref[e][(size_t)rows[r] * I + orig_i1];
                                w2_w4_packed.Data()[dst_w4 + r] = static_cast<uint8_t>((n1 << 4) | (n0 & 0xFu));
                                w2_f8_packed.Data()[dst_f8_0 + r] = RandF8(rng);
                                w2_f8_packed.Data()[dst_f8_1 + r] = RandF8(rng);
                            }
                        }
                    }
                }
            }
        }
    };

    const ModeConfig modes[] = {
        {"FP4_E2M1_G128", qwen4_w4a8_tpc::kFp4E2M1Lut, true},
        {"INT4_SYM_G128", qwen4_w4a8_tpc::kInt4Lut, true},
        {"INT4_SYM_PC  ", qwen4_w4a8_tpc::kInt4Lut, false},
    };

    for (int B : batches)
    {
        const int M = B * topK;
        const uint64_t metaCols = Inkling2MoeGroupExpertsGaudi2::GroupMetaCols(static_cast<uint64_t>(M));
        const uint64_t xSz[] = {(uint64_t)H, (uint64_t)B};
        const uint64_t xI32Sz[] = {(uint64_t)(H / 4), (uint64_t)B};
        const uint64_t xsSz[] = {(uint64_t)B};
        const uint64_t topkSz[] = {(uint64_t)topK, (uint64_t)B};
        const uint64_t metaSz[] = {metaCols, 8u};
        const uint64_t cntSz[] = {2u};
        const uint64_t actSz[] = {128u, (uint64_t)(nGroups * M)};
        const uint64_t actI32Sz[] = {(uint64_t)(I / 4), (uint64_t)topK, (uint64_t)B};
        const uint64_t actScSz[] = {(uint64_t)(nGroups * M)};
        const uint64_t actSc3Sz[] = {(uint64_t)nGroups, (uint64_t)topK, (uint64_t)B};
        const uint64_t outSz[] = {256u, (uint64_t)(nOutBlks * M)};

        test::Tensor<uint8_t, 2> x_f8(xSz), act_f8(actSz);
        test::Tensor<int32_t, 2> x_i32(xI32Sz), topk_ids(topkSz), g_meta(metaSz);
        test::Tensor<int32_t, 1> g_cnt(cntSz);
        test::Tensor<float, 1> x_scale(xsSz), act_scale(actScSz);
        test::Tensor<float, 2> topk_weights(topkSz);
        test::Tensor<int32_t, 3> act_i32(actI32Sz);
        test::Tensor<float, 3> act_scale3(actSc3Sz);
        test::Tensor<uint16_t, 2> out_bf16(outSz);

        for (int b = 0; b < B; b++)
        {
            x_scale.Data()[b] = 0.01f + 0.02f * std::fabs(u(rng));
            for (int k = 0; k < H; k++)
                x_f8.Data()[(size_t)b * H + k] = RandF8(rng);
            for (int s = 0; s < topK; s++)
            {
                int e;
                if (B >= 4 && s == 0)
                    e = E - 1;
                else if (B >= 4 && s == 1 && b < 3)
                    e = E / 2;
                else if (B >= 4 && s == 2 && b < 2)
                    e = E / 4;
                else
                    e = (b * 29 + s * 7 + 3) % (E - 1);
                topk_ids.Data()[b * topK + s] = e;
                topk_weights.Data()[b * topK + s] = 0.05f + 0.25f * std::fabs(u(rng));
                ensure_expert(e);
            }
        }
        memcpy(x_i32.Data(), x_f8.Data(), (size_t)H * B);

        // 1. Run shared expert grouper (used by both FP8 grouped and W4A8).
        unsigned cyc_grp = 0;
        {
            tpc_lib_api::HabanaKernelParams ing = {};
            tpc_lib_api::HabanaKernelInstantiation instg = {};
            std::vector<tpc_lib_api::Tensor> insg(1), outsg(2);
            std::vector<tpc_lib_api::TensorAccessPattern> iapg(1), oapg(2);
            std::vector<char> elfg(1 << 20);
            ing.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
            ing.maxAvailableTpc = 24;
            strcpy(ing.guid.name, Inkling2MoeGroupExpertsGaudi2::kGuid);
            ing.inputTensors = insg.data();
            ing.inputTensorNr = 1;
            ing.outputTensors = outsg.data();
            ing.outputTensorNr = 2;
            Describe(&insg[0], tpc_lib_api::DATA_I32, topk_ids);
            Describe(&outsg[0], tpc_lib_api::DATA_I32, g_meta);
            Describe(&outsg[1], tpc_lib_api::DATA_I32, g_cnt);
            Inkling2MoeGroupExpertsGaudi2::Params pg = {E, nGroups, nOutBlks};
            ing.nodeParams.nodeParams = &pg;
            ing.nodeParams.nodeParamsSize = sizeof(pg);
            instg.inputTensorAccessPattern = iapg.data();
            instg.outputTensorAccessPattern = oapg.data();
            instg.kernel.kernelElf = elfg.data();
            instg.kernel.elfSize = elfg.size();
            if (InstantiateTpcKernel(&ing, &instg) != tpc_lib_api::GLUE_SUCCESS)
            {
                printf("group_experts glue failed\n");
                return 1;
            }
            std::vector<TensorDesc2> dg = {topk_ids.GetTensorDescriptor(), g_meta.GetTensorDescriptor(),
                                           g_cnt.GetTensorDescriptor()};
            VPEStats stg;
            cyc_grp = tpc_tests::RunSimulation(ing, instg, dg, stg);
        }
        const int G_out = g_cnt.Data()[0];

        // 2. Run FP8 inkling2_moe baseline on the exact same routing for cycle comparison.
        unsigned fp8_w13_cyc = 0, fp8_w2_cyc = 0;
        {
            tpc_lib_api::HabanaKernelParams inw1 = {};
            tpc_lib_api::HabanaKernelInstantiation instw1 = {};
            std::vector<tpc_lib_api::Tensor> insw1(7), outsw1(2);
            std::vector<tpc_lib_api::TensorAccessPattern> iapw1(7), oapw1(2);
            std::vector<char> elfw1(1 << 20);
            inw1.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
            inw1.maxAvailableTpc = 24;
            strcpy(inw1.guid.name, Inkling2MoeW13GroupedGaudi2::kGuid);
            inw1.inputTensors = insw1.data();
            inw1.inputTensorNr = 7;
            inw1.outputTensors = outsw1.data();
            inw1.outputTensorNr = 2;
            Describe(&insw1[0], tpc_lib_api::DATA_I32, x_i32);
            Describe(&insw1[1], tpc_lib_api::DATA_F32, x_scale);
            Describe(&insw1[2], tpc_lib_api::DATA_F8_143, w13_f8_packed);
            Describe(&insw1[3], tpc_lib_api::DATA_F32, s13_f8_packed);
            Describe(&insw1[4], tpc_lib_api::DATA_F32, topk_weights);
            Describe(&insw1[5], tpc_lib_api::DATA_I32, g_meta);
            Describe(&insw1[6], tpc_lib_api::DATA_I32, g_cnt);
            Describe(&outsw1[0], tpc_lib_api::DATA_F8_143, act_f8);
            Describe(&outsw1[1], tpc_lib_api::DATA_F32, act_scale);
            Inkling2MoeW13GroupedGaudi2::Params pw1 = {-1.0f, -1.0f, fp8_max};
            inw1.nodeParams.nodeParams = &pw1;
            inw1.nodeParams.nodeParamsSize = sizeof(pw1);
            instw1.inputTensorAccessPattern = iapw1.data();
            instw1.outputTensorAccessPattern = oapw1.data();
            instw1.kernel.kernelElf = elfw1.data();
            instw1.kernel.elfSize = elfw1.size();
            if (InstantiateTpcKernel(&inw1, &instw1) != tpc_lib_api::GLUE_SUCCESS)
            {
                printf("fp8 w13 glue failed\n");
                return 1;
            }
            std::vector<TensorDesc2> dw1 = {x_i32.GetTensorDescriptor(),     x_scale.GetTensorDescriptor(),
                                            w13_f8_packed.GetTensorDescriptor(), s13_f8_packed.GetTensorDescriptor(),
                                            topk_weights.GetTensorDescriptor(), g_meta.GetTensorDescriptor(),
                                            g_cnt.GetTensorDescriptor(),     act_f8.GetTensorDescriptor(),
                                            act_scale.GetTensorDescriptor()};
            VPEStats stw1;
            fp8_w13_cyc = tpc_tests::RunSimulation(inw1, instw1, dw1, stw1);

            memcpy(act_i32.Data(), act_f8.Data(), (size_t)I * M);
            memcpy(act_scale3.Data(), act_scale.Data(), sizeof(float) * nGroups * M);
            tpc_lib_api::HabanaKernelParams inw2 = {};
            tpc_lib_api::HabanaKernelInstantiation instw2 = {};
            std::vector<tpc_lib_api::Tensor> insw2(6), outsw2(1);
            std::vector<tpc_lib_api::TensorAccessPattern> iapw2(6), oapw2(1);
            std::vector<char> elfw2(1 << 20);
            inw2.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
            inw2.maxAvailableTpc = 24;
            strcpy(inw2.guid.name, Inkling2MoeW2GroupedGaudi2::kGuid);
            inw2.inputTensors = insw2.data();
            inw2.inputTensorNr = 6;
            inw2.outputTensors = outsw2.data();
            inw2.outputTensorNr = 1;
            Describe(&insw2[0], tpc_lib_api::DATA_I32, act_i32);
            Describe(&insw2[1], tpc_lib_api::DATA_F32, act_scale3);
            Describe(&insw2[2], tpc_lib_api::DATA_F8_143, w2_f8_packed);
            Describe(&insw2[3], tpc_lib_api::DATA_F32, s2_f8_packed);
            Describe(&insw2[4], tpc_lib_api::DATA_I32, g_meta);
            Describe(&insw2[5], tpc_lib_api::DATA_I32, g_cnt);
            Describe(&outsw2[0], tpc_lib_api::DATA_BF16, out_bf16);
            instw2.inputTensorAccessPattern = iapw2.data();
            instw2.outputTensorAccessPattern = oapw2.data();
            instw2.kernel.kernelElf = elfw2.data();
            instw2.kernel.elfSize = elfw2.size();
            if (InstantiateTpcKernel(&inw2, &instw2) != tpc_lib_api::GLUE_SUCCESS)
            {
                printf("fp8 w2 glue failed\n");
                return 1;
            }
            std::vector<TensorDesc2> dw2 = {act_i32.GetTensorDescriptor(),      act_scale3.GetTensorDescriptor(),
                                            w2_f8_packed.GetTensorDescriptor(), s2_f8_packed.GetTensorDescriptor(),
                                            g_meta.GetTensorDescriptor(),       g_cnt.GetTensorDescriptor(),
                                            out_bf16.GetTensorDescriptor()};
            VPEStats stw2;
            fp8_w2_cyc = tpc_tests::RunSimulation(inw2, instw2, dw2, stw2);
        }

        const double fp8_mb = static_cast<double>(G_out) * ((double)twoI * H + (double)H * I) / (1024.0 * 1024.0);
        const double w4_mb = 0.5 * fp8_mb;
        printf("\n=== Qwen4 MoE H=%d I=%d E=%d K=%d B=%d G=%d | HBM weights: FP8=%.1f MiB -> W4A8=%.1f MiB (2.00x) ===\n",
               H, I, E, topK, B, G_out, fp8_mb, w4_mb);
        printf("  FP8_BASELINE  | grp=%6u w13=%7u w2=%7u tot=%7u cyc\n",
               cyc_grp, fp8_w13_cyc, fp8_w2_cyc, cyc_grp + fp8_w13_cyc + fp8_w2_cyc);

        // 3. Run all W4A8 modes (FP4 E2M1 group-128, INT4 group-128, INT4 per-channel) + accuracy check.
        for (const auto& mode : modes)
        {
            auto& s13_t = mode.group128 ? s13_g128 : s13_pc;
            auto& s2_t = mode.group128 ? s2_g128 : s2_pc;

            unsigned w4_w13_cyc = 0, w4_w2_cyc = 0;
            {
                tpc_lib_api::HabanaKernelParams inw1 = {};
                tpc_lib_api::HabanaKernelInstantiation instw1 = {};
                std::vector<tpc_lib_api::Tensor> insw1(7), outsw1(2);
                std::vector<tpc_lib_api::TensorAccessPattern> iapw1(7), oapw1(2);
                std::vector<char> elfw1(1 << 20);
                inw1.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
                inw1.maxAvailableTpc = 24;
                strcpy(inw1.guid.name, Qwen4MoeW4A8W13Gaudi2::kGuid);
                inw1.inputTensors = insw1.data();
                inw1.inputTensorNr = 7;
                inw1.outputTensors = outsw1.data();
                inw1.outputTensorNr = 2;
                Describe(&insw1[0], tpc_lib_api::DATA_I32, x_i32);
                Describe(&insw1[1], tpc_lib_api::DATA_F32, x_scale);
                Describe(&insw1[2], tpc_lib_api::DATA_U8, w13_w4_packed);
                Describe(&insw1[3], tpc_lib_api::DATA_F32, s13_t);
                Describe(&insw1[4], tpc_lib_api::DATA_F32, topk_weights);
                Describe(&insw1[5], tpc_lib_api::DATA_I32, g_meta);
                Describe(&insw1[6], tpc_lib_api::DATA_I32, g_cnt);
                Describe(&outsw1[0], tpc_lib_api::DATA_F8_143, act_f8);
                Describe(&outsw1[1], tpc_lib_api::DATA_F32, act_scale);
                Qwen4MoeW4A8W13Gaudi2::Params pw1 = {fp8_max, {mode.lut[0], mode.lut[1], mode.lut[2], mode.lut[3]}};
                inw1.nodeParams.nodeParams = &pw1;
                inw1.nodeParams.nodeParamsSize = sizeof(pw1);
                instw1.inputTensorAccessPattern = iapw1.data();
                instw1.outputTensorAccessPattern = oapw1.data();
                instw1.kernel.kernelElf = elfw1.data();
                instw1.kernel.elfSize = elfw1.size();
                if (InstantiateTpcKernel(&inw1, &instw1) != tpc_lib_api::GLUE_SUCCESS)
                {
                    printf("w4a8 w13 glue failed (%s)\n", mode.name);
                    return 1;
                }
                std::vector<TensorDesc2> dw1 = {x_i32.GetTensorDescriptor(),     x_scale.GetTensorDescriptor(),
                                                w13_w4_packed.GetTensorDescriptor(), s13_t.GetTensorDescriptor(),
                                                topk_weights.GetTensorDescriptor(), g_meta.GetTensorDescriptor(),
                                                g_cnt.GetTensorDescriptor(),     act_f8.GetTensorDescriptor(),
                                                act_scale.GetTensorDescriptor()};
                VPEStats stw1;
                w4_w13_cyc = tpc_tests::RunSimulation(inw1, instw1, dw1, stw1);
            }

            memcpy(act_i32.Data(), act_f8.Data(), (size_t)I * M);
            memcpy(act_scale3.Data(), act_scale.Data(), sizeof(float) * nGroups * M);
            {
                tpc_lib_api::HabanaKernelParams inw2 = {};
                tpc_lib_api::HabanaKernelInstantiation instw2 = {};
                std::vector<tpc_lib_api::Tensor> insw2(6), outsw2(1);
                std::vector<tpc_lib_api::TensorAccessPattern> iapw2(6), oapw2(1);
                std::vector<char> elfw2(1 << 20);
                inw2.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
                inw2.maxAvailableTpc = 24;
                strcpy(inw2.guid.name, Qwen4MoeW4A8W2Gaudi2::kGuid);
                inw2.inputTensors = insw2.data();
                inw2.inputTensorNr = 6;
                inw2.outputTensors = outsw2.data();
                inw2.outputTensorNr = 1;
                Describe(&insw2[0], tpc_lib_api::DATA_I32, act_i32);
                Describe(&insw2[1], tpc_lib_api::DATA_F32, act_scale3);
                Describe(&insw2[2], tpc_lib_api::DATA_U8, w2_w4_packed);
                Describe(&insw2[3], tpc_lib_api::DATA_F32, s2_t);
                Describe(&insw2[4], tpc_lib_api::DATA_I32, g_meta);
                Describe(&insw2[5], tpc_lib_api::DATA_I32, g_cnt);
                Describe(&outsw2[0], tpc_lib_api::DATA_BF16, out_bf16);
                Qwen4MoeW4A8W2Gaudi2::Params pw2 = {{mode.lut[0], mode.lut[1], mode.lut[2], mode.lut[3]}};
                inw2.nodeParams.nodeParams = &pw2;
                inw2.nodeParams.nodeParamsSize = sizeof(pw2);
                instw2.inputTensorAccessPattern = iapw2.data();
                instw2.outputTensorAccessPattern = oapw2.data();
                instw2.kernel.kernelElf = elfw2.data();
                instw2.kernel.elfSize = elfw2.size();
                if (InstantiateTpcKernel(&inw2, &instw2) != tpc_lib_api::GLUE_SUCCESS)
                {
                    printf("w4a8 w2 glue failed (%s)\n", mode.name);
                    return 1;
                }
                std::vector<TensorDesc2> dw2 = {act_i32.GetTensorDescriptor(),      act_scale3.GetTensorDescriptor(),
                                                w2_w4_packed.GetTensorDescriptor(), s2_t.GetTensorDescriptor(),
                                                g_meta.GetTensorDescriptor(),       g_cnt.GetTensorDescriptor(),
                                                out_bf16.GetTensorDescriptor()};
                VPEStats stw2;
                w4_w2_cyc = tpc_tests::RunSimulation(inw2, instw2, dw2, stw2);
            }

            // Double-precision reference verification.
            double err_act = 0.0, ref_act = 0.0, err_out = 0.0, ref_out = 0.0;
            for (int b = 0; b < B; b++)
            {
                for (int slot = 0; slot < topK; slot++)
                {
                    const int e = topk_ids.Data()[b * topK + slot];
                    const double gamma = topk_weights.Data()[b * topK + slot];
                    const double xsc = x_scale.Data()[b];
                    for (int i = 0; i < I; i++)
                    {
                        double gv = 0.0, uv = 0.0;
                        if (mode.group128)
                        {
                            for (int kg = 0; kg < H / 128; kg++)
                            {
                                double gs = 0.0, us = 0.0;
                                for (int kk = 0; kk < 128; kk++)
                                {
                                    const int k = kg * 128 + kk;
                                    const double xv = F8ToF32(x_f8.Data()[(size_t)b * H + k]);
                                    gs += xv * LutNibbleToF32(mode.lut, w13_nib_ref[e][(size_t)(2 * i) * H + k]);
                                    us += xv * LutNibbleToF32(mode.lut, w13_nib_ref[e][(size_t)(2 * i + 1) * H + k]);
                                }
                                gv += gs * s13_g128_ref[e][(size_t)kg * twoI + 2 * i];
                                uv += us * s13_g128_ref[e][(size_t)kg * twoI + 2 * i + 1];
                            }
                            gv *= xsc;
                            uv *= xsc;
                        }
                        else
                        {
                            double gs = 0.0, us = 0.0;
                            for (int k = 0; k < H; k++)
                            {
                                const double xv = F8ToF32(x_f8.Data()[(size_t)b * H + k]);
                                gs += xv * LutNibbleToF32(mode.lut, w13_nib_ref[e][(size_t)(2 * i) * H + k]);
                                us += xv * LutNibbleToF32(mode.lut, w13_nib_ref[e][(size_t)(2 * i + 1) * H + k]);
                            }
                            gv = gs * xsc * s13_pc_ref[e][2 * i];
                            uv = us * xsc * s13_pc_ref[e][2 * i + 1];
                        }
                        const double a = (gv / (1.0 + std::exp(-gv))) * uv * gamma;
                        const int blk = i / 128, in_blk = i % 128;
                        const int cb = blk * 128 + (in_blk & 1) * 64 + (in_blk >> 1);
                        const double got_a = F8ToF32(act_f8.Data()[((size_t)b * topK + slot) * I + cb]) *
                                             act_scale.Data()[((size_t)b * topK + slot) * nGroups + blk];
                        err_act = std::max(err_act, std::fabs(got_a - a));
                        ref_act = std::max(ref_act, std::fabs(a));
                    }
                    for (int h = 0; h < H; h++)
                    {
                        double rq = 0.0;
                        for (int sg = 0; sg < nGroups; sg++)
                        {
                            double sum_sg = 0.0;
                            const double asc = act_scale.Data()[((size_t)b * topK + slot) * nGroups + sg];
                            for (int ii = 0; ii < 128; ii++)
                            {
                                const int i = sg * 128 + ii;
                                const int cb = sg * 128 + (ii & 1) * 64 + (ii >> 1);
                                const double av = F8ToF32(act_f8.Data()[((size_t)b * topK + slot) * I + cb]);
                                sum_sg += av * LutNibbleToF32(mode.lut, w2_nib_ref[e][(size_t)h * I + i]);
                            }
                            const double wsc = mode.group128 ? s2_g128_ref[e][(size_t)sg * H + h] : s2_pc_ref[e][h];
                            rq += sum_sg * asc * wsc;
                        }
                        const double got_o = bf16ToFloat(out_bf16.Data()[((size_t)b * topK + slot) * H + h]);
                        err_out = std::max(err_out, std::fabs(got_o - rq));
                        ref_out = std::max(ref_out, std::fabs(rq));
                    }
                }
            }

            const double r_act = err_act / std::max(ref_act, 1e-12);
            const double r_out = err_out / std::max(ref_out, 1e-12);
            const bool ok = (r_act < 0.07) && (r_out < 0.008);
            const double ratio = static_cast<double>(fp8_w13_cyc + fp8_w2_cyc) /
                                 std::max(1.0, static_cast<double>(w4_w13_cyc + w4_w2_cyc));
            printf("  %s | grp=%6u w13=%7u w2=%7u tot=%7u cyc | sim_ratio=%.2fx | act=%.4f w2=%.4f -> %s\n",
                   mode.name, cyc_grp, w4_w13_cyc, w4_w2_cyc, cyc_grp + w4_w13_cyc + w4_w2_cyc,
                   ratio, r_act, r_out, ok ? "PASS" : "FAIL");
            if (!ok)
                return 1;

            // Direct B == 1 ungrouped mode (passing topk_ids [topK, 1] as group_meta): must be bit-exact vs grouped!
            if (B == 1)
            {
                test::Tensor<uint8_t, 2> act_f8_dir(actSz);
                test::Tensor<float, 1> act_scale_dir(actScSz);
                test::Tensor<int32_t, 3> act_i32_dir(actI32Sz);
                test::Tensor<float, 3> act_scale3_dir(actSc3Sz);
                test::Tensor<uint16_t, 2> out_bf16_dir(outSz);
                test::Tensor<int32_t, 1> dummy_cnt(cntSz);
                dummy_cnt.Data()[0] = 0;
                dummy_cnt.Data()[1] = 0;

                unsigned dir_w13_cyc = 0, dir_w2_cyc = 0;
                {
                    tpc_lib_api::HabanaKernelParams inw1 = {};
                    tpc_lib_api::HabanaKernelInstantiation instw1 = {};
                    std::vector<tpc_lib_api::Tensor> insw1(7), outsw1(2);
                    std::vector<tpc_lib_api::TensorAccessPattern> iapw1(7), oapw1(2);
                    std::vector<char> elfw1(1 << 20);
                    inw1.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
                    inw1.maxAvailableTpc = 24;
                    strcpy(inw1.guid.name, Qwen4MoeW4A8W13Gaudi2::kGuid);
                    inw1.inputTensors = insw1.data();
                    inw1.inputTensorNr = 7;
                    inw1.outputTensors = outsw1.data();
                    inw1.outputTensorNr = 2;
                    Describe(&insw1[0], tpc_lib_api::DATA_I32, x_i32);
                    Describe(&insw1[1], tpc_lib_api::DATA_F32, x_scale);
                    Describe(&insw1[2], tpc_lib_api::DATA_U8, w13_w4_packed);
                    Describe(&insw1[3], tpc_lib_api::DATA_F32, s13_t);
                    Describe(&insw1[4], tpc_lib_api::DATA_F32, topk_weights);
                    Describe(&insw1[5], tpc_lib_api::DATA_I32, topk_ids);
                    Describe(&insw1[6], tpc_lib_api::DATA_I32, dummy_cnt);
                    Describe(&outsw1[0], tpc_lib_api::DATA_F8_143, act_f8_dir);
                    Describe(&outsw1[1], tpc_lib_api::DATA_F32, act_scale_dir);
                    Qwen4MoeW4A8W13Gaudi2::Params pw1 = {
                        fp8_max, {mode.lut[0], mode.lut[1], mode.lut[2], mode.lut[3]}};
                    inw1.nodeParams.nodeParams = &pw1;
                    inw1.nodeParams.nodeParamsSize = sizeof(pw1);
                    instw1.inputTensorAccessPattern = iapw1.data();
                    instw1.outputTensorAccessPattern = oapw1.data();
                    instw1.kernel.kernelElf = elfw1.data();
                    instw1.kernel.elfSize = elfw1.size();
                    if (InstantiateTpcKernel(&inw1, &instw1) != tpc_lib_api::GLUE_SUCCESS)
                    {
                        printf("w4a8 direct-B1 w13 glue failed (%s)\n", mode.name);
                        return 1;
                    }
                    std::vector<TensorDesc2> dw1 = {
                        x_i32.GetTensorDescriptor(),         x_scale.GetTensorDescriptor(),
                        w13_w4_packed.GetTensorDescriptor(), s13_t.GetTensorDescriptor(),
                        topk_weights.GetTensorDescriptor(),  topk_ids.GetTensorDescriptor(),
                        dummy_cnt.GetTensorDescriptor(),     act_f8_dir.GetTensorDescriptor(),
                        act_scale_dir.GetTensorDescriptor()};
                    VPEStats stw1;
                    dir_w13_cyc = tpc_tests::RunSimulation(inw1, instw1, dw1, stw1);
                }

                memcpy(act_i32_dir.Data(), act_f8_dir.Data(), (size_t)I * M);
                memcpy(act_scale3_dir.Data(), act_scale_dir.Data(), sizeof(float) * nGroups * M);
                {
                    tpc_lib_api::HabanaKernelParams inw2 = {};
                    tpc_lib_api::HabanaKernelInstantiation instw2 = {};
                    std::vector<tpc_lib_api::Tensor> insw2(6), outsw2(1);
                    std::vector<tpc_lib_api::TensorAccessPattern> iapw2(6), oapw2(1);
                    std::vector<char> elfw2(1 << 20);
                    inw2.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
                    inw2.maxAvailableTpc = 24;
                    strcpy(inw2.guid.name, Qwen4MoeW4A8W2Gaudi2::kGuid);
                    inw2.inputTensors = insw2.data();
                    inw2.inputTensorNr = 6;
                    inw2.outputTensors = outsw2.data();
                    inw2.outputTensorNr = 1;
                    Describe(&insw2[0], tpc_lib_api::DATA_I32, act_i32_dir);
                    Describe(&insw2[1], tpc_lib_api::DATA_F32, act_scale3_dir);
                    Describe(&insw2[2], tpc_lib_api::DATA_U8, w2_w4_packed);
                    Describe(&insw2[3], tpc_lib_api::DATA_F32, s2_t);
                    Describe(&insw2[4], tpc_lib_api::DATA_I32, topk_ids);
                    Describe(&insw2[5], tpc_lib_api::DATA_I32, dummy_cnt);
                    Describe(&outsw2[0], tpc_lib_api::DATA_BF16, out_bf16_dir);
                    Qwen4MoeW4A8W2Gaudi2::Params pw2 = {{mode.lut[0], mode.lut[1], mode.lut[2], mode.lut[3]}};
                    inw2.nodeParams.nodeParams = &pw2;
                    inw2.nodeParams.nodeParamsSize = sizeof(pw2);
                    instw2.inputTensorAccessPattern = iapw2.data();
                    instw2.outputTensorAccessPattern = oapw2.data();
                    instw2.kernel.kernelElf = elfw2.data();
                    instw2.kernel.elfSize = elfw2.size();
                    if (InstantiateTpcKernel(&inw2, &instw2) != tpc_lib_api::GLUE_SUCCESS)
                    {
                        printf("w4a8 direct-B1 w2 glue failed (%s)\n", mode.name);
                        return 1;
                    }
                    std::vector<TensorDesc2> dw2 = {
                        act_i32_dir.GetTensorDescriptor(),    act_scale3_dir.GetTensorDescriptor(),
                        w2_w4_packed.GetTensorDescriptor(),   s2_t.GetTensorDescriptor(),
                        topk_ids.GetTensorDescriptor(),       dummy_cnt.GetTensorDescriptor(),
                        out_bf16_dir.GetTensorDescriptor()};
                    VPEStats stw2;
                    dir_w2_cyc = tpc_tests::RunSimulation(inw2, instw2, dw2, stw2);
                }

                const bool exact_act =
                    (memcmp(act_f8_dir.Data(), act_f8.Data(), (size_t)I * M) == 0) &&
                    (memcmp(act_scale_dir.Data(), act_scale.Data(), sizeof(float) * nGroups * M) == 0);
                const bool exact_out =
                    (memcmp(out_bf16_dir.Data(), out_bf16.Data(), sizeof(uint16_t) * H * M) == 0);
                const bool ok_dir = exact_act && exact_out;
                printf("  %s [DIRECT_B1] | grp=     0 w13=%7u w2=%7u tot=%7u cyc | bit_exact=%s -> %s\n",
                       mode.name, dir_w13_cyc, dir_w2_cyc, dir_w13_cyc + dir_w2_cyc,
                       ok_dir ? "YES" : "NO", ok_dir ? "PASS" : "FAIL");
                if (!ok_dir)
                    return 1;
            }
        }
    }
    return 0;
}

int TestTopkSumBf16(int H, int topK, int M)
{
    const uint64_t inSz[] = {(uint64_t)H, (uint64_t)topK, (uint64_t)M};
    const uint64_t outSz[] = {(uint64_t)H, (uint64_t)M};
    test::Tensor<uint16_t, 3> partial(inSz);
    test::Tensor<uint16_t, 2> out(outSz);

    std::mt19937 rng(7070 + H + topK * 19 + M * 37);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    for (int m = 0; m < M; m++)
    {
        for (int k = 0; k < topK; k++)
        {
            for (int h = 0; h < H; h++)
                partial.Data()[((size_t)m * topK + k) * H + h] = floatToBf16(nd(rng));
        }
    }

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(1), outs(1);
    std::vector<tpc_lib_api::TensorAccessPattern> iap(1), oap(1);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    in.maxAvailableTpc = 24;
    strcpy(in.guid.name, Qwen4MoeTopkSumBf16Gaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 1;
    in.outputTensors = outs.data();
    in.outputTensorNr = 1;
    Describe(&ins[0], tpc_lib_api::DATA_BF16, partial);
    Describe(&outs[0], tpc_lib_api::DATA_BF16, out);
    inst.inputTensorAccessPattern = iap.data();
    inst.outputTensorAccessPattern = oap.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("qwen4_moe_topk_sum_bf16 glue failed (H=%d,K=%d,M=%d)\n", H, topK, M);
        return 1;
    }

    std::vector<TensorDesc2> descs = {partial.GetTensorDescriptor(), out.GetTensorDescriptor()};
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    double maxErr = 0.0, maxRef = 0.0;
    int maxUlp = 0;
    for (int m = 0; m < M; m++)
    {
        for (int h = 0; h < H; h++)
        {
            float acc = 0.0f;
            for (int k = 0; k < topK; k++)
                acc += bf16ToFloat(partial.Data()[((size_t)m * topK + k) * H + h]);
            const uint16_t refBf = floatToBf16(acc);
            const uint16_t gotBf = out.Data()[(size_t)m * H + h];
            const double refVal = bf16ToFloat(refBf);
            const double gotVal = bf16ToFloat(gotBf);
            maxErr = std::max(maxErr, std::fabs(gotVal - refVal));
            maxRef = std::max(maxRef, std::fabs(refVal));
            if ((refBf & 0x8000u) == (gotBf & 0x8000u))
                maxUlp = std::max(maxUlp, std::abs((int)gotBf - (int)refBf));
            else if (std::fabs(gotVal - refVal) > 1e-6)
                maxUlp = std::max(maxUlp, 2);
        }
    }
    const double rel = maxErr / std::max(maxRef, 1e-12);
    const bool ok = (maxUlp <= 1) && (rel < 1e-2);
    printf("qwen4_moe_topk_sum_bf16(H=%d,K=%d,M=%d) | cyc=%6u | rel=%.4e max_ulp=%d -> %s\n",
           H, topK, M, cyc, rel, maxUlp, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestCombineFinalizeBf16(int H, int topK, int M, int hasShared, int hasGate, int hasMask)
{
    std::mt19937 rng(8841 + H + topK * 17 + M * 31 + hasShared * 3 + hasGate * 5 + hasMask * 7);
    std::uniform_real_distribution<float> u(-1.5f, 1.5f);

    const uint64_t inSz[] = {(uint64_t)H, (uint64_t)topK, (uint64_t)M};
    const uint64_t shSz[] = {(uint64_t)H, (uint64_t)(hasShared ? M : 1)};
    const uint64_t sgSz[] = {1u, (uint64_t)((hasShared && hasGate) ? M : 1)};
    const uint64_t tmSz[] = {(uint64_t)(hasMask ? M : 1)};
    const uint64_t outSz[] = {(uint64_t)H, (uint64_t)M};

    test::Tensor<uint16_t, 3> partial(inSz);
    test::Tensor<uint16_t, 2> shared(shSz);
    test::Tensor<uint16_t, 2> sgate(sgSz);
    test::Tensor<uint8_t, 1> tmask(tmSz);
    test::Tensor<uint16_t, 2> out(outSz);

    for (size_t i = 0; i < (size_t)M * topK * H; i++)
        partial.Data()[i] = floatToBf16(u(rng));
    for (size_t i = 0; i < (size_t)(hasShared ? M : 1) * H; i++)
        shared.Data()[i] = floatToBf16(u(rng));
    for (size_t i = 0; i < (size_t)((hasShared && hasGate) ? M : 1); i++)
        sgate.Data()[i] = floatToBf16(u(rng) * 2.5f);
    for (int m = 0; m < (hasMask ? M : 1); m++)
    {
        tmask.Data()[m] = (hasMask && (m % 3 == 2)) ? 0u : 1u;
        // Poison masked rows of partial with NaN to verify the kernel truly skips reading them.
        if (hasMask && tmask.Data()[m] == 0u)
        {
            for (int k = 0; k < topK; k++)
                for (int h = 0; h < H; h++)
                    partial.Data()[((size_t)m * topK + k) * H + h] = 0x7FC0u;
        }
    }

    qwen4_w4a8_tpc::CombineFinalizeParams params{hasShared, hasGate, hasMask};
    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(4), outs(1);
    std::vector<tpc_lib_api::TensorAccessPattern> iap(4), oap(1);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    in.maxAvailableTpc = 24;
    strcpy(in.guid.name, Qwen4MoeCombineFinalizeBf16Gaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 4;
    in.outputTensors = outs.data();
    in.outputTensorNr = 1;
    in.nodeParams.nodeParams = &params;
    in.nodeParams.nodeParamsSize = sizeof(params);
    Describe(&ins[0], tpc_lib_api::DATA_BF16, partial);
    Describe(&ins[1], tpc_lib_api::DATA_BF16, shared);
    Describe(&ins[2], tpc_lib_api::DATA_BF16, sgate);
    Describe(&ins[3], tpc_lib_api::DATA_U8, tmask);
    Describe(&outs[0], tpc_lib_api::DATA_BF16, out);
    inst.inputTensorAccessPattern = iap.data();
    inst.outputTensorAccessPattern = oap.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("qwen4_moe_combine_finalize_bf16 glue failed\n");
        return 1;
    }

    std::vector<TensorDesc2> descs = {
        partial.GetTensorDescriptor(), shared.GetTensorDescriptor(), sgate.GetTensorDescriptor(),
        tmask.GetTensorDescriptor(), out.GetTensorDescriptor(),
    };
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    double maxErr = 0.0, maxRef = 0.0;
    int maxUlp = 0;
    for (int m = 0; m < M; m++)
    {
        const bool valid = (!hasMask) || (tmask.Data()[m] != 0u);
        const float sw = (hasShared && hasGate)
                             ? (1.0f / (1.0f + std::exp(-bf16ToFloat(sgate.Data()[m]))))
                             : 1.0f;
        for (int h = 0; h < H; h++)
        {
            float acc = 0.0f;
            if (valid)
                for (int k = 0; k < topK; k++)
                    acc += bf16ToFloat(partial.Data()[((size_t)m * topK + k) * H + h]);
            if (hasShared)
                acc += sw * bf16ToFloat(shared.Data()[(size_t)m * H + h]);
            const uint16_t refBf = floatToBf16(acc);
            const uint16_t gotBf = out.Data()[(size_t)m * H + h];
            const double refVal = bf16ToFloat(refBf);
            const double gotVal = bf16ToFloat(gotBf);
            if (!std::isfinite(gotVal))
                maxUlp = 999;
            maxErr = std::max(maxErr, std::fabs(gotVal - refVal));
            maxRef = std::max(maxRef, std::fabs(refVal));
            if ((refBf & 0x8000u) == (gotBf & 0x8000u))
                maxUlp = std::max(maxUlp, std::abs((int)gotBf - (int)refBf));
            else if (std::fabs(gotVal - refVal) > 1e-5)
                maxUlp = std::max(maxUlp, 2);
        }
    }
    const double rel = maxErr / std::max(maxRef, 1e-12);
    const bool ok = (maxUlp <= 1) && (rel < 1e-2);
    printf("qwen4_moe_combine_finalize_bf16(H=%d,K=%d,M=%d,sh=%d,g=%d,mk=%d) | cyc=%6u | rel=%.4e max_ulp=%d -> %s\n",
           H, topK, M, hasShared, hasGate, hasMask, cyc, rel, maxUlp, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int Bf16UlpDiff(uint16_t a, uint16_t b)
{
    const float fa = bf16ToFloat(a);
    const float fb = bf16ToFloat(b);
    if (fa == 0.0f && fb == 0.0f)
        return 0;
    if ((a & 0x8000u) == (b & 0x8000u))
        return std::abs(static_cast<int>(a) - static_cast<int>(b));
    return (std::fabs(fa - fb) <= 1e-6f) ? 1 : 99;
}

int TestW4UnpackBf16(int H, int I, int E)
{
    const int twoI = 2 * I;
    const int nW13Blks = I / 128;
    const int nW2Blks = H / 256;
    const int nW13G128 = H / 128;
    const int nW2G128 = I / 128;

    std::mt19937 rng(9091 + H * 3 + I * 7 + E * 13);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    const uint64_t w13W4Sz[] = {256u, (uint64_t)(H / 2), (uint64_t)nW13Blks, (uint64_t)E};
    const uint64_t w2W4Sz[] = {256u, (uint64_t)(I / 2), (uint64_t)nW2Blks, (uint64_t)E};
    const uint64_t s13PcSz[] = {(uint64_t)twoI, 1u, (uint64_t)E};
    const uint64_t s2PcSz[] = {(uint64_t)H, 1u, (uint64_t)E};
    const uint64_t s13G128Sz[] = {(uint64_t)twoI, (uint64_t)nW13G128, (uint64_t)E};
    const uint64_t s2G128Sz[] = {(uint64_t)H, (uint64_t)nW2G128, (uint64_t)E};
    const uint64_t w13OutSz[] = {(uint64_t)I, 2u, (uint64_t)H, (uint64_t)E};
    const uint64_t w2OutSz[] = {(uint64_t)H, (uint64_t)I, (uint64_t)E};

    test::Tensor<uint8_t, 4> w13_w4_packed(w13W4Sz), w2_w4_packed(w2W4Sz);
    test::Tensor<float, 3> s13_pc(s13PcSz), s2_pc(s2PcSz);
    test::Tensor<float, 3> s13_g128(s13G128Sz), s2_g128(s2G128Sz);
    test::Tensor<uint16_t, 4> w13_bf16(w13OutSz);
    test::Tensor<uint16_t, 3> w2_bf16(w2OutSz);

    // Reference weights matching hpu_moe_combine.py:402-450:
    //   w13_nib_ref[e, row, k] where row in [0..I) is gate and row in [I..2I) is up.
    //   w2_nib_ref[e, h, i] in standard [E, H, I] order.
    std::vector<uint8_t> w13_nib_ref((size_t)E * twoI * H);
    std::vector<uint8_t> w2_nib_ref((size_t)E * H * I);
    std::vector<float> s13_pc_ref((size_t)E * twoI);
    std::vector<float> s2_pc_ref((size_t)E * H);
    std::vector<float> s13_g128_ref((size_t)E * nW13G128 * twoI);
    std::vector<float> s2_g128_ref((size_t)E * nW2G128 * H);

    for (int e = 0; e < E; e++)
    {
        for (int r = 0; r < twoI; r++)
        {
            s13_pc_ref[(size_t)e * twoI + r] = 0.002f + 0.005f * std::fabs(u(rng));
            for (int kg = 0; kg < nW13G128; kg++)
                s13_g128_ref[((size_t)e * nW13G128 + kg) * twoI + r] = 0.002f + 0.005f * std::fabs(u(rng));
            for (int k = 0; k < H; k++)
                w13_nib_ref[((size_t)e * twoI + r) * H + k] = static_cast<uint8_t>(rng() & 0xFu);
        }
        for (int blk = 0; blk < nW13Blks; blk++)
        {
            for (int j = 0; j < 64; j++)
            {
                const int i_e = blk * 128 + 2 * j;
                const int i_o = i_e + 1;
                const int rows[4] = {i_e, i_o, I + i_e, I + i_o};
                for (int r = 0; r < 4; r++)
                {
                    s13_pc.Data()[(size_t)e * twoI + blk * 256 + r * 64 + j] = s13_pc_ref[(size_t)e * twoI + rows[r]];
                    for (int kg = 0; kg < nW13G128; kg++)
                    {
                        const size_t sd = ((size_t)e * nW13G128 + kg) * twoI + blk * 256 + r * 64 + j;
                        s13_g128.Data()[sd] = s13_g128_ref[((size_t)e * nW13G128 + kg) * twoI + rows[r]];
                    }
                }
                for (int kp = 0; kp < H / 2; kp++)
                {
                    const int k0 = 2 * kp;
                    const int k1 = k0 + 1;
                    const size_t dst = (((size_t)e * nW13Blks + blk) * (H / 2) + kp) * 256 + 4 * j;
                    for (int r = 0; r < 4; r++)
                    {
                        const uint8_t q0 = w13_nib_ref[((size_t)e * twoI + rows[r]) * H + k0];
                        const uint8_t q1 = w13_nib_ref[((size_t)e * twoI + rows[r]) * H + k1];
                        w13_w4_packed.Data()[dst + r] = static_cast<uint8_t>((q1 << 4) | (q0 & 0xFu));
                    }
                }
            }
        }

        for (int h = 0; h < H; h++)
        {
            s2_pc_ref[(size_t)e * H + h] = 0.002f + 0.005f * std::fabs(u(rng));
            for (int sg = 0; sg < nW2G128; sg++)
                s2_g128_ref[((size_t)e * nW2G128 + sg) * H + h] = 0.002f + 0.005f * std::fabs(u(rng));
            for (int i = 0; i < I; i++)
                w2_nib_ref[((size_t)e * H + h) * I + i] = static_cast<uint8_t>(rng() & 0xFu);
        }
        for (int blk = 0; blk < nW2Blks; blk++)
        {
            for (int j = 0; j < 64; j++)
            {
                const int rows[4] = {
                    blk * 256 + 2 * j,
                    blk * 256 + 2 * j + 1,
                    blk * 256 + 128 + 2 * j,
                    blk * 256 + 128 + 2 * j + 1,
                };
                for (int r = 0; r < 4; r++)
                {
                    s2_pc.Data()[(size_t)e * H + blk * 256 + r * 64 + j] = s2_pc_ref[(size_t)e * H + rows[r]];
                    for (int sg = 0; sg < nW2G128; sg++)
                    {
                        const size_t sd = ((size_t)e * nW2G128 + sg) * H + blk * 256 + r * 64 + j;
                        s2_g128.Data()[sd] = s2_g128_ref[((size_t)e * nW2G128 + sg) * H + rows[r]];
                    }
                }
                for (int g = 0; g < nW2G128; g++)
                {
                    for (int eo = 0; eo < 2; eo++)
                    {
                        for (int qp = 0; qp < 32; qp++)
                        {
                            const int q0_idx = 2 * qp;
                            const int q1_idx = q0_idx + 1;
                            const int orig_i0 = g * 128 + 2 * q0_idx + eo;
                            const int orig_i1 = g * 128 + 2 * q1_idx + eo;
                            const int pack_kp = g * 64 + eo * 32 + qp;
                            const size_t dst = (((size_t)e * nW2Blks + blk) * (I / 2) + pack_kp) * 256 + 4 * j;
                            for (int r = 0; r < 4; r++)
                            {
                                const uint8_t n0 = w2_nib_ref[((size_t)e * H + rows[r]) * I + orig_i0];
                                const uint8_t n1 = w2_nib_ref[((size_t)e * H + rows[r]) * I + orig_i1];
                                w2_w4_packed.Data()[dst + r] = static_cast<uint8_t>((n1 << 4) | (n0 & 0xFu));
                            }
                        }
                    }
                }
            }
        }
    }

    const ModeConfig modes[] = {
        {"FP4_E2M1_G128", qwen4_w4a8_tpc::kFp4E2M1Lut, true},
        {"INT4_SYM_G128", qwen4_w4a8_tpc::kInt4Lut, true},
        {"INT4_SYM_PC  ", qwen4_w4a8_tpc::kInt4Lut, false},
    };

    for (const auto& mode : modes)
    {
        auto& s13_t = mode.group128 ? s13_g128 : s13_pc;
        auto& s2_t = mode.group128 ? s2_g128 : s2_pc;

        unsigned cyc_w13 = 0, cyc_w2 = 0;
        {
            tpc_lib_api::HabanaKernelParams in = {};
            tpc_lib_api::HabanaKernelInstantiation inst = {};
            std::vector<tpc_lib_api::Tensor> ins(2), outs(1);
            std::vector<tpc_lib_api::TensorAccessPattern> iap(2), oap(1);
            std::vector<char> elf(1 << 20);
            in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
            in.maxAvailableTpc = 24;
            strcpy(in.guid.name, Qwen4MoeW4UnpackW13Bf16Gaudi2::kGuid);
            in.inputTensors = ins.data();
            in.inputTensorNr = 2;
            in.outputTensors = outs.data();
            in.outputTensorNr = 1;
            Describe(&ins[0], tpc_lib_api::DATA_U8, w13_w4_packed);
            Describe(&ins[1], tpc_lib_api::DATA_F32, s13_t);
            Describe(&outs[0], tpc_lib_api::DATA_BF16, w13_bf16);
            Qwen4MoeW4UnpackW13Bf16Gaudi2::Params p = {{mode.lut[0], mode.lut[1], mode.lut[2], mode.lut[3]}};
            in.nodeParams.nodeParams = &p;
            in.nodeParams.nodeParamsSize = sizeof(p);
            inst.inputTensorAccessPattern = iap.data();
            inst.outputTensorAccessPattern = oap.data();
            inst.kernel.kernelElf = elf.data();
            inst.kernel.elfSize = elf.size();
            if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
            {
                printf("w4_unpack_w13_bf16 glue failed (%s)\n", mode.name);
                return 1;
            }
            std::vector<TensorDesc2> d = {w13_w4_packed.GetTensorDescriptor(), s13_t.GetTensorDescriptor(),
                                          w13_bf16.GetTensorDescriptor()};
            VPEStats st;
            cyc_w13 = tpc_tests::RunSimulation(in, inst, d, st);
        }
        {
            tpc_lib_api::HabanaKernelParams in = {};
            tpc_lib_api::HabanaKernelInstantiation inst = {};
            std::vector<tpc_lib_api::Tensor> ins(2), outs(1);
            std::vector<tpc_lib_api::TensorAccessPattern> iap(2), oap(1);
            std::vector<char> elf(1 << 20);
            in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
            in.maxAvailableTpc = 24;
            strcpy(in.guid.name, Qwen4MoeW4UnpackW2Bf16Gaudi2::kGuid);
            in.inputTensors = ins.data();
            in.inputTensorNr = 2;
            in.outputTensors = outs.data();
            in.outputTensorNr = 1;
            Describe(&ins[0], tpc_lib_api::DATA_U8, w2_w4_packed);
            Describe(&ins[1], tpc_lib_api::DATA_F32, s2_t);
            Describe(&outs[0], tpc_lib_api::DATA_BF16, w2_bf16);
            Qwen4MoeW4UnpackW2Bf16Gaudi2::Params p = {{mode.lut[0], mode.lut[1], mode.lut[2], mode.lut[3]}};
            in.nodeParams.nodeParams = &p;
            in.nodeParams.nodeParamsSize = sizeof(p);
            inst.inputTensorAccessPattern = iap.data();
            inst.outputTensorAccessPattern = oap.data();
            inst.kernel.kernelElf = elf.data();
            inst.kernel.elfSize = elf.size();
            if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
            {
                printf("w4_unpack_w2_bf16 glue failed (%s)\n", mode.name);
                return 1;
            }
            std::vector<TensorDesc2> d = {w2_w4_packed.GetTensorDescriptor(), s2_t.GetTensorDescriptor(),
                                          w2_bf16.GetTensorDescriptor()};
            VPEStats st;
            cyc_w2 = tpc_tests::RunSimulation(in, inst, d, st);
        }

        int maxUlp13 = 0, maxUlp2 = 0;
        for (int e = 0; e < E; e++)
        {
            for (int k = 0; k < H; k++)
            {
                const int kg = k / 128;
                for (int gu = 0; gu < 2; gu++)
                {
                    for (int i = 0; i < I; i++)
                    {
                        const int row = gu * I + i;
                        const float sc = mode.group128
                                             ? s13_g128_ref[((size_t)e * nW13G128 + kg) * twoI + row]
                                             : s13_pc_ref[(size_t)e * twoI + row];
                        const float refF = LutNibbleToF32(mode.lut, w13_nib_ref[((size_t)e * twoI + row) * H + k]) * sc;
                        const uint16_t refBf = floatToBf16(refF);
                        const uint16_t gotBf = w13_bf16.Data()[(((size_t)e * H + k) * 2 + gu) * I + i];
                        maxUlp13 = std::max(maxUlp13, Bf16UlpDiff(gotBf, refBf));
                    }
                }
            }
            for (int i = 0; i < I; i++)
            {
                const int sg = i / 128;
                for (int h = 0; h < H; h++)
                {
                    const float sc = mode.group128
                                         ? s2_g128_ref[((size_t)e * nW2G128 + sg) * H + h]
                                         : s2_pc_ref[(size_t)e * H + h];
                    const float refF = LutNibbleToF32(mode.lut, w2_nib_ref[((size_t)e * H + h) * I + i]) * sc;
                    const uint16_t refBf = floatToBf16(refF);
                    const uint16_t gotBf = w2_bf16.Data()[((size_t)e * I + i) * H + h];
                    maxUlp2 = std::max(maxUlp2, Bf16UlpDiff(gotBf, refBf));
                }
            }
        }

        const bool ok = (maxUlp13 <= 1) && (maxUlp2 <= 1);
        printf("qwen4_moe_w4_unpack_bf16(H=%d,I=%d,E=%d,%s) | w13=%6u w2=%6u cyc | ulp13=%d ulp2=%d -> %s\n",
               H, I, E, mode.name, cyc_w13, cyc_w2, maxUlp13, maxUlp2, ok ? "PASS" : "FAIL");
        if (!ok)
            return 1;
    }
    return 0;
}

int TestBinTiles(int M, int topK, int E, int tileM)
{
    const int maxTiles = (M * topK + tileM - 1) / tileM + E;
    const int totalSlots = maxTiles * tileM;

    const uint64_t inSz[] = {(uint64_t)topK, (uint64_t)M};
    const uint64_t expSz[] = {(uint64_t)maxTiles};
    const uint64_t slotSz[] = {(uint64_t)totalSlots};

    test::Tensor<int32_t, 2> local_ids(inSz);
    test::Tensor<float, 2> local_w(inSz);
    test::Tensor<int32_t, 1> tile_expert(expSz);
    test::Tensor<int32_t, 1> gather_tok(slotSz);
    test::Tensor<int32_t, 2> unbin_pos(inSz);
    test::Tensor<float, 1> tile_weight(slotSz);

    const char* patterns[3] = {"uniform", "skewed", "collapsed_100pct"};
    const int collapsed_experts[8] = {7, 19, 42, 63, 128, 177, 200, 255};

    for (int pat = 0; pat < 3; pat++)
    {
        std::mt19937 rng(4242 + M * 11 + pat * 97);
        std::uniform_real_distribution<float> u(0.01f, 0.5f);

        for (int m = 0; m < M; m++)
        {
            for (int s = 0; s < topK; s++)
            {
                int e = 0;
                if (pat == 0)
                {
                    e = (m * topK + s) % E;
                }
                else if (pat == 1)
                {
                    // Skewed hot-spot + duplicate expert in token 0 to verify no collisions.
                    if (m == 0 && s < 2)
                        e = 3;
                    else if (s < topK / 2)
                        e = (m + s) & 3;
                    else
                        e = 4 + ((m * 17 + s * 31) % (E - 4));
                }
                else
                {
                    e = collapsed_experts[s % 8] % E;
                }
                const float w = u(rng);
                local_ids.Data()[(size_t)m * topK + s] = e;
                local_w.Data()[(size_t)m * topK + s] = w;
            }
        }

        // Fill outputs with sentinel garbage before simulation to prove full initialization.
        std::fill(tile_expert.Data(), tile_expert.Data() + maxTiles, -777);
        std::fill(gather_tok.Data(), gather_tok.Data() + totalSlots, -888);
        std::fill(unbin_pos.Data(), unbin_pos.Data() + (size_t)M * topK, -999);
        std::fill(tile_weight.Data(), tile_weight.Data() + totalSlots, -123.0f);

        tpc_lib_api::HabanaKernelParams in = {};
        tpc_lib_api::HabanaKernelInstantiation inst = {};
        std::vector<tpc_lib_api::Tensor> ins(2), outs(4);
        std::vector<tpc_lib_api::TensorAccessPattern> iap(2), oap(4);
        std::vector<char> elf(1 << 20);
        in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
        in.maxAvailableTpc = 24;
        strcpy(in.guid.name, Qwen4MoeBinTilesGaudi2::kGuid);
        in.inputTensors = ins.data();
        in.inputTensorNr = 2;
        in.outputTensors = outs.data();
        in.outputTensorNr = 4;
        Describe(&ins[0], tpc_lib_api::DATA_I32, local_ids);
        Describe(&ins[1], tpc_lib_api::DATA_F32, local_w);
        Describe(&outs[0], tpc_lib_api::DATA_I32, tile_expert);
        Describe(&outs[1], tpc_lib_api::DATA_I32, gather_tok);
        Describe(&outs[2], tpc_lib_api::DATA_I32, unbin_pos);
        Describe(&outs[3], tpc_lib_api::DATA_F32, tile_weight);
        Qwen4MoeBinTilesGaudi2::Params p = {E, tileM, maxTiles};
        in.nodeParams.nodeParams = &p;
        in.nodeParams.nodeParamsSize = sizeof(p);
        inst.inputTensorAccessPattern = iap.data();
        inst.outputTensorAccessPattern = oap.data();
        inst.kernel.kernelElf = elf.data();
        inst.kernel.elfSize = elf.size();
        if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
        {
            printf("qwen4_moe_bin_tiles glue failed (M=%d,%s)\n", M, patterns[pat]);
            return 1;
        }

        std::vector<TensorDesc2> d = {local_ids.GetTensorDescriptor(),   local_w.GetTensorDescriptor(),
                                      tile_expert.GetTensorDescriptor(), gather_tok.GetTensorDescriptor(),
                                      unbin_pos.GetTensorDescriptor(),   tile_weight.GetTensorDescriptor()};
        VPEStats st;
        const unsigned cyc = tpc_tests::RunSimulation(in, inst, d, st);

        bool ok = true;
        std::vector<uint8_t> slotUsed(totalSlots, 0);
        for (int t = 0; t < maxTiles; t++)
        {
            const int te = tile_expert.Data()[t];
            if (te < 0 || te >= E)
            {
                printf("bin_tiles invalid tile_expert[%d]=%d\n", t, te);
                ok = false;
                break;
            }
        }
        size_t validCount = 0;
        for (int m = 0; ok && m < M; m++)
        {
            for (int s = 0; s < topK; s++)
            {
                const int pSlot = unbin_pos.Data()[(size_t)m * topK + s];
                if (pSlot < 0 || pSlot >= totalSlots)
                {
                    printf("bin_tiles OOB unbin_pos[%d,%d]=%d\n", m, s, pSlot);
                    ok = false;
                    break;
                }
                if (slotUsed[pSlot])
                {
                    printf("bin_tiles duplicate unbin_pos[%d,%d]=%d\n", m, s, pSlot);
                    ok = false;
                    break;
                }
                slotUsed[pSlot] = 1;
                const int te = tile_expert.Data()[pSlot / tileM];
                const int gt = gather_tok.Data()[pSlot];
                const float tw = tile_weight.Data()[pSlot];
                const int expE = local_ids.Data()[(size_t)m * topK + s];
                const float expW = local_w.Data()[(size_t)m * topK + s];
                uint32_t twBits = 0, expWBits = 0;
                memcpy(&twBits, &tw, sizeof(twBits));
                memcpy(&expWBits, &expW, sizeof(expWBits));
                if (te != expE || gt != m || twBits != expWBits)
                {
                    printf("bin_tiles mismatch at (%d,%d) slot=%d te=%d/%d gt=%d/%d\n",
                           m, s, pSlot, te, expE, gt, m);
                    ok = false;
                    break;
                }
                validCount++;
            }
        }
        for (int pos = 0; ok && pos < totalSlots; pos++)
        {
            if (!slotUsed[pos])
            {
                if (gather_tok.Data()[pos] != 0 || tile_weight.Data()[pos] != 0.0f)
                {
                    printf("bin_tiles bad pad slot pos=%d gt=%d tw=%f\n",
                           pos, gather_tok.Data()[pos], tile_weight.Data()[pos]);
                    ok = false;
                    break;
                }
            }
        }
        printf("qwen4_moe_bin_tiles(M=%d,K=%d,E=%d,tileM=%d,%-16s) | maxT=%d | cyc=%7u | valid=%zu -> %s\n",
               M, topK, E, tileM, patterns[pat], maxTiles, cyc, validCount, ok ? "PASS" : "FAIL");
        if (!ok)
            return 1;
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv)
{
    if (!VerifyCodebooks())
        return 1;

    if (argc > 1)
    {
        const int H = atoi(argv[1]);
        const int I = argc > 2 ? atoi(argv[2]) : 512;
        const int E = argc > 3 ? atoi(argv[3]) : 256;
        const int topK = argc > 4 ? atoi(argv[4]) : 8;
        const int B = argc > 5 ? atoi(argv[5]) : 4;
        return RunSuite(H, I, E, topK, {B});
    }

    // Exact Qwen4 MoE shapes: H=2048, I=512, E=256, K=8 at B=1 (grouped + direct-B1), 4, 8, 24, 128.
    int rc = RunSuite(2048, 512, 256, 8, {1, 4, 8, 24, 128});
    rc |= TestTopkSumBf16(2048, 8, 1);
    rc |= TestTopkSumBf16(2048, 8, 4);
    rc |= TestTopkSumBf16(2048, 8, 8);
    rc |= TestTopkSumBf16(512, 4, 3);
    rc |= TestTopkSumBf16(256, 1, 2);
    rc |= TestCombineFinalizeBf16(2048, 8, 1, 1, 1, 0);
    rc |= TestCombineFinalizeBf16(2048, 8, 4, 1, 1, 1);
    rc |= TestCombineFinalizeBf16(2048, 8, 8, 1, 0, 1);
    rc |= TestCombineFinalizeBf16(512, 4, 5, 0, 0, 1);
    rc |= TestW4UnpackBf16(512, 256, 4);
    rc |= TestW4UnpackBf16(2048, 512, 4);
    rc |= TestBinTiles(256, 8, 256, 128);
    rc |= TestBinTiles(512, 8, 256, 128);
    return rc;
}
