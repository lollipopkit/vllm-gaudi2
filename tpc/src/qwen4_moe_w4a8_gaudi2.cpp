// SPDX-License-Identifier: Apache-2.0
#include "qwen4_moe_w4a8_gaudi2.hpp"

#include <cstring>

#include "inkling2_glue_common.hpp"
#include "inkling2_moe_gaudi2.hpp"

extern unsigned char _binary___qwen4_moe_w4a8_w13_gaudi2_o_start;
extern unsigned char _binary___qwen4_moe_w4a8_w13_gaudi2_o_end;
extern unsigned char _binary___qwen4_moe_w4a8_w2_gaudi2_o_start;
extern unsigned char _binary___qwen4_moe_w4a8_w2_gaudi2_o_end;
extern unsigned char _binary___qwen4_moe_topk_sum_bf16_gaudi2_o_start;
extern unsigned char _binary___qwen4_moe_topk_sum_bf16_gaudi2_o_end;

using inkling2_glue::CopyElf;
using inkling2_glue::Is;
using inkling2_glue::IsPosFinite;
using inkling2_glue::Map;

tpc_lib_api::GlueCodeReturn Qwen4MoeW4A8W13Gaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4MoeW4A8W13Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { X_F8 = 0, X_SCALE, W13_W4, S13, TOPK_WEIGHTS, GROUP_META, GROUP_COUNT, NUM_INPUTS };
    enum Output { ACT_F8 = 0, ACT_SCALE, NUM_OUTPUTS };

    if (in_defs->inputTensorNr != NUM_INPUTS)
    {
        in_defs->inputTensorNr = NUM_INPUTS;
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    }
    if (in_defs->outputTensorNr != NUM_OUTPUTS)
    {
        in_defs->outputTensorNr = NUM_OUTPUTS;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    }
    if (in_defs->nodeParams.nodeParams == nullptr || in_defs->nodeParams.nodeParamsSize < sizeof(Params))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const auto* params = static_cast<const Params*>(in_defs->nodeParams.nodeParams);
    const uint64_t K4 = in_defs->inputTensors[X_F8].geometry.maxSizes[0];
    const uint64_t K = K4 * 4;
    const uint64_t B = in_defs->inputTensors[X_F8].geometry.maxSizes[1];
    const uint64_t tileW = in_defs->inputTensors[W13_W4].geometry.maxSizes[0];
    const uint64_t nBlks = in_defs->inputTensors[W13_W4].geometry.maxSizes[2];
    const uint64_t E = in_defs->inputTensors[W13_W4].geometry.maxSizes[3];
    const uint64_t nWGroups = in_defs->inputTensors[S13].geometry.maxSizes[1];
    const uint64_t topK = in_defs->inputTensors[TOPK_WEIGHTS].geometry.maxSizes[0];
    const uint64_t M = topK * B;
    const uint64_t metaCols = in_defs->inputTensors[GROUP_META].geometry.maxSizes[0];
    const uint64_t metaRows = in_defs->inputTensors[GROUP_META].geometry.maxSizes[1];
    const bool directB1 = (B == 1 && metaRows == 1 && metaCols == topK);
    const bool groupedMeta = (metaRows == 8 && metaCols >= 128 &&
                              metaCols <= Inkling2MoeGroupExpertsGaudi2::kMaxGroups && (metaCols % 64) == 0 &&
                              metaCols >= Inkling2MoeGroupExpertsGaudi2::MaxGroups(M, E));

    if (K4 == 0 || K4 > 640 || B == 0 || tileW != 256 || nBlks == 0 || E == 0 || topK == 0 ||
        M > Inkling2MoeGroupExpertsGaudi2::kMaxDraws || (!directB1 && !groupedMeta) ||
        !IsPosFinite(params->fp8Max))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (nWGroups != 1 && ((K % 128) != 0 || nWGroups != K / 128))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t twoI = nBlks * 256;
    const uint64_t totalItems = nBlks * M;

    const uint64_t xSz[] = {K4, B};
    const uint64_t xsSz[] = {B};
    const uint64_t w13Sz[] = {256, K / 2, nBlks, E};
    const uint64_t s13Sz[] = {twoI, nWGroups, E};
    const uint64_t topkSz[] = {topK, B};
    const uint64_t metaSz[] = {metaCols, metaRows};
    const uint64_t cntSz[] = {2};
    const uint64_t actSz[] = {128, totalItems};
    const uint64_t actScSz[] = {totalItems};

    if (!Is(in_defs->inputTensors[X_F8], tpc_lib_api::DATA_I32, 2, xSz) ||
        !Is(in_defs->inputTensors[X_SCALE], tpc_lib_api::DATA_F32, 1, xsSz) ||
        !Is(in_defs->inputTensors[W13_W4], tpc_lib_api::DATA_U8, 4, w13Sz) ||
        !Is(in_defs->inputTensors[S13], tpc_lib_api::DATA_F32, 3, s13Sz) ||
        !Is(in_defs->inputTensors[TOPK_WEIGHTS], tpc_lib_api::DATA_F32, 2, topkSz) ||
        !Is(in_defs->inputTensors[GROUP_META], tpc_lib_api::DATA_I32, 2, metaSz) ||
        !Is(in_defs->inputTensors[GROUP_COUNT], tpc_lib_api::DATA_I32, 1, cntSz) ||
        !Is(in_defs->outputTensors[ACT_F8], tpc_lib_api::DATA_F8_143, 2, actSz) ||
        !Is(in_defs->outputTensors[ACT_SCALE], tpc_lib_api::DATA_F32, 1, actScSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint32_t numCoresU = (in_defs->maxAvailableTpc > 0 && in_defs->maxAvailableTpc <= 64)
                                   ? in_defs->maxAvailableTpc
                                   : 24;
    const int numCores = static_cast<int>(numCoresU);
    out_defs->indexSpaceRank = 1;
    out_defs->indexSpaceGeometry[0] = numCoresU;
    out_defs->preferredSplitDim = 1;

    for (int i = 0; i < NUM_INPUTS; i++)
    {
        auto& ap = out_defs->inputTensorAccessPattern[i];
        ap.allRequired = true;
        for (unsigned d = 0; d < in_defs->inputTensors[i].geometry.dims; d++)
        {
            ap.mapping[d].indexSpaceDim = 0;
            ap.mapping[d].allRequired = true;
        }
    }
    for (int o = 0; o < NUM_OUTPUTS; o++)
    {
        auto& ap = out_defs->outputTensorAccessPattern[o];
        ap.allRequired = true;
        for (unsigned d = 0; d < in_defs->outputTensors[o].geometry.dims; d++)
        {
            ap.mapping[d].indexSpaceDim = 0;
            ap.mapping[d].allRequired = true;
        }
    }

    out_defs->kernel.paramsNr = 6;
    memcpy(&out_defs->kernel.scalarParams[0], &params->fp8Max, sizeof(float));
    memcpy(&out_defs->kernel.scalarParams[1], &params->lut[0], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[2], &params->lut[1], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[3], &params->lut[2], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[4], &params->lut[3], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[5], &numCores, sizeof(int));

    return CopyElf(out_defs, &_binary___qwen4_moe_w4a8_w13_gaudi2_o_start,
                   &_binary___qwen4_moe_w4a8_w13_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn Qwen4MoeW4A8W2Gaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4MoeW4A8W2Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { ACT_F8 = 0, ACT_SCALE, W2_W4, S2, GROUP_META, GROUP_COUNT, NUM_INPUTS };
    enum Output { OUT_BF16 = 0, NUM_OUTPUTS };

    if (in_defs->inputTensorNr != NUM_INPUTS)
    {
        in_defs->inputTensorNr = NUM_INPUTS;
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    }
    if (in_defs->outputTensorNr != NUM_OUTPUTS)
    {
        in_defs->outputTensorNr = NUM_OUTPUTS;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    }
    if (in_defs->nodeParams.nodeParams == nullptr || in_defs->nodeParams.nodeParamsSize < sizeof(Params))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const auto* params = static_cast<const Params*>(in_defs->nodeParams.nodeParams);
    const uint64_t I4 = in_defs->inputTensors[ACT_F8].geometry.maxSizes[0];
    const uint64_t I = I4 * 4;
    const uint64_t topK = in_defs->inputTensors[ACT_F8].geometry.maxSizes[1];
    const uint64_t B = in_defs->inputTensors[ACT_F8].geometry.maxSizes[2];
    const uint64_t tileW = in_defs->inputTensors[W2_W4].geometry.maxSizes[0];
    const uint64_t nBlks = in_defs->inputTensors[W2_W4].geometry.maxSizes[2];
    const uint64_t E = in_defs->inputTensors[W2_W4].geometry.maxSizes[3];
    const uint64_t nWGroups = in_defs->inputTensors[S2].geometry.maxSizes[1];
    const uint64_t M = topK * B;
    const uint64_t metaCols = in_defs->inputTensors[GROUP_META].geometry.maxSizes[0];
    const uint64_t metaRows = in_defs->inputTensors[GROUP_META].geometry.maxSizes[1];
    const bool directB1 = (B == 1 && metaRows == 1 && metaCols == topK);
    const bool groupedMeta = (metaRows == 8 && metaCols >= 128 &&
                              metaCols <= Inkling2MoeGroupExpertsGaudi2::kMaxGroups && (metaCols % 64) == 0 &&
                              metaCols >= Inkling2MoeGroupExpertsGaudi2::MaxGroups(M, E));

    if (I4 == 0 || I4 > 384 || (I % 128) != 0 || topK == 0 || B == 0 ||
        M > Inkling2MoeGroupExpertsGaudi2::kMaxDraws || (!directB1 && !groupedMeta) ||
        tileW != 256 || nBlks == 0 || E == 0)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t nGroups = I / 128;
    if (nGroups > 32)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (nWGroups != 1 && nWGroups != nGroups)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t H = nBlks * 256;
    const uint64_t totalItems = nBlks * M;

    const uint64_t actSz[] = {I4, topK, B};
    const uint64_t actScSz[] = {nGroups, topK, B};
    const uint64_t w2Sz[] = {256, I / 2, nBlks, E};
    const uint64_t s2Sz[] = {H, nWGroups, E};
    const uint64_t metaSz[] = {metaCols, metaRows};
    const uint64_t cntSz[] = {2};
    const uint64_t outSz[] = {256, totalItems};

    if (!Is(in_defs->inputTensors[ACT_F8], tpc_lib_api::DATA_I32, 3, actSz) ||
        !Is(in_defs->inputTensors[ACT_SCALE], tpc_lib_api::DATA_F32, 3, actScSz) ||
        !Is(in_defs->inputTensors[W2_W4], tpc_lib_api::DATA_U8, 4, w2Sz) ||
        !Is(in_defs->inputTensors[S2], tpc_lib_api::DATA_F32, 3, s2Sz) ||
        !Is(in_defs->inputTensors[GROUP_META], tpc_lib_api::DATA_I32, 2, metaSz) ||
        !Is(in_defs->inputTensors[GROUP_COUNT], tpc_lib_api::DATA_I32, 1, cntSz) ||
        !Is(in_defs->outputTensors[OUT_BF16], tpc_lib_api::DATA_BF16, 2, outSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint32_t numCoresU = (in_defs->maxAvailableTpc > 0 && in_defs->maxAvailableTpc <= 64)
                                   ? in_defs->maxAvailableTpc
                                   : 24;
    const int numCores = static_cast<int>(numCoresU);
    out_defs->indexSpaceRank = 1;
    out_defs->indexSpaceGeometry[0] = numCoresU;
    out_defs->preferredSplitDim = 1;

    for (int i = 0; i < NUM_INPUTS; i++)
    {
        auto& ap = out_defs->inputTensorAccessPattern[i];
        ap.allRequired = true;
        for (unsigned d = 0; d < in_defs->inputTensors[i].geometry.dims; d++)
        {
            ap.mapping[d].indexSpaceDim = 0;
            ap.mapping[d].allRequired = true;
        }
    }
    auto& apOut = out_defs->outputTensorAccessPattern[OUT_BF16];
    apOut.allRequired = true;
    for (unsigned d = 0; d < 2; d++)
    {
        apOut.mapping[d].indexSpaceDim = 0;
        apOut.mapping[d].allRequired = true;
    }

    out_defs->kernel.paramsNr = 5;
    memcpy(&out_defs->kernel.scalarParams[0], &params->lut[0], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[1], &params->lut[1], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[2], &params->lut[2], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[3], &params->lut[3], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[4], &numCores, sizeof(int));

    return CopyElf(out_defs, &_binary___qwen4_moe_w4a8_w2_gaudi2_o_start,
                   &_binary___qwen4_moe_w4a8_w2_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn Qwen4MoeTopkSumBf16Gaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4MoeTopkSumBf16Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { PARTIAL_BF16 = 0, NUM_INPUTS };
    enum Output { OUT_BF16 = 0, NUM_OUTPUTS };

    if (in_defs->inputTensorNr != NUM_INPUTS)
    {
        in_defs->inputTensorNr = NUM_INPUTS;
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    }
    if (in_defs->outputTensorNr != NUM_OUTPUTS)
    {
        in_defs->outputTensorNr = NUM_OUTPUTS;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    }

    const uint64_t H = in_defs->inputTensors[PARTIAL_BF16].geometry.maxSizes[0];
    const uint64_t topK = in_defs->inputTensors[PARTIAL_BF16].geometry.maxSizes[1];
    const uint64_t M = in_defs->inputTensors[PARTIAL_BF16].geometry.maxSizes[2];

    if (H == 0 || (H % 256) != 0 || topK == 0 || topK > 16 || M == 0)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t inSz[] = {H, topK, M};
    const uint64_t outSz[] = {H, M};
    if (!Is(in_defs->inputTensors[PARTIAL_BF16], tpc_lib_api::DATA_BF16, 3, inSz) ||
        !Is(in_defs->outputTensors[OUT_BF16], tpc_lib_api::DATA_BF16, 2, outSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = H / 256;
    out_defs->indexSpaceGeometry[1] = M;

    out_defs->inputTensorAccessPattern[PARTIAL_BF16].allRequired = true;

    auto& apOut = out_defs->outputTensorAccessPattern[OUT_BF16];
    Map(apOut.mapping[0], 0, 256, 0, 255);
    Map(apOut.mapping[1], 1, 1, 0, 0);

    out_defs->kernel.paramsNr = 0;

    return CopyElf(out_defs, &_binary___qwen4_moe_topk_sum_bf16_gaudi2_o_start,
                   &_binary___qwen4_moe_topk_sum_bf16_gaudi2_o_end);
}
