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
extern unsigned char _binary___qwen4_moe_combine_finalize_bf16_gaudi2_o_start;
extern unsigned char _binary___qwen4_moe_combine_finalize_bf16_gaudi2_o_end;
extern unsigned char _binary___qwen4_moe_bin_tiles_gaudi2_o_start;
extern unsigned char _binary___qwen4_moe_bin_tiles_gaudi2_o_end;
extern unsigned char _binary___qwen4_moe_w4_unpack_w13_bf16_gaudi2_o_start;
extern unsigned char _binary___qwen4_moe_w4_unpack_w13_bf16_gaudi2_o_end;
extern unsigned char _binary___qwen4_moe_w4_unpack_w2_bf16_gaudi2_o_start;
extern unsigned char _binary___qwen4_moe_w4_unpack_w2_bf16_gaudi2_o_end;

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

tpc_lib_api::GlueCodeReturn Qwen4MoeCombineFinalizeBf16Gaudi2::GetKernelName(
    char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4MoeCombineFinalizeBf16Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { PARTIAL_BF16 = 0, SHARED_BF16, SHARED_GATE_BF16, TOKEN_MASK_U8, NUM_INPUTS };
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
    const int hasShared = params->hasShared ? 1 : 0;
    const int hasGate = (hasShared && params->hasGate) ? 1 : 0;
    const int hasMask = params->hasMask ? 1 : 0;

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

    const uint64_t shM = hasShared ? M : in_defs->inputTensors[SHARED_BF16].geometry.maxSizes[1];
    const uint64_t shSz[] = {H, shM};
    if (shM == 0 || !Is(in_defs->inputTensors[SHARED_BF16], tpc_lib_api::DATA_BF16, 2, shSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t sgM = hasGate ? M : in_defs->inputTensors[SHARED_GATE_BF16].geometry.maxSizes[1];
    const uint64_t sgSz[] = {1, sgM};
    if (sgM == 0 || !Is(in_defs->inputTensors[SHARED_GATE_BF16], tpc_lib_api::DATA_BF16, 2, sgSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t tmM = hasMask ? M : in_defs->inputTensors[TOKEN_MASK_U8].geometry.maxSizes[0];
    const uint64_t tmSz[] = {tmM};
    if (tmM == 0 || !Is(in_defs->inputTensors[TOKEN_MASK_U8], tpc_lib_api::DATA_U8, 1, tmSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = H / 256;
    out_defs->indexSpaceGeometry[1] = M;

    for (unsigned i = 0; i < NUM_INPUTS; i++)
        out_defs->inputTensorAccessPattern[i].allRequired = true;

    auto& apOut = out_defs->outputTensorAccessPattern[OUT_BF16];
    Map(apOut.mapping[0], 0, 256, 0, 255);
    Map(apOut.mapping[1], 1, 1, 0, 0);

    out_defs->kernel.paramsNr = 3;
    out_defs->kernel.scalarParams[0] = static_cast<uint32_t>(hasShared);
    out_defs->kernel.scalarParams[1] = static_cast<uint32_t>(hasGate);
    out_defs->kernel.scalarParams[2] = static_cast<uint32_t>(hasMask);

    return CopyElf(out_defs, &_binary___qwen4_moe_combine_finalize_bf16_gaudi2_o_start,
                   &_binary___qwen4_moe_combine_finalize_bf16_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn Qwen4MoeBinTilesGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4MoeBinTilesGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { LOCAL_IDS = 0, LOCAL_W, NUM_INPUTS };
    enum Output { TILE_EXPERT = 0, GATHER_TOK, UNBIN_POS, TILE_WEIGHT, NUM_OUTPUTS };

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
    const uint64_t topK = in_defs->inputTensors[LOCAL_IDS].geometry.maxSizes[0];
    const uint64_t M = in_defs->inputTensors[LOCAL_IDS].geometry.maxSizes[1];

    if (topK == 0 || M == 0 || params->numExperts < 1 || params->numExperts > 256 ||
        params->tileM < 1 || params->maxTiles < 1)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t numExperts = static_cast<uint64_t>(params->numExperts);
    const uint64_t tileM = static_cast<uint64_t>(params->tileM);
    const uint64_t maxTiles = static_cast<uint64_t>(params->maxTiles);
    const uint64_t minMaxTiles = (M * topK + tileM - 1) / tileM + numExperts;
    if (maxTiles < minMaxTiles)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t totalSlots = maxTiles * tileM;
    if (totalSlots == 0 || totalSlots > (1ULL << 28))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t inSz[] = {topK, M};
    const uint64_t expSz[] = {maxTiles};
    const uint64_t slotSz[] = {totalSlots};

    if (!Is(in_defs->inputTensors[LOCAL_IDS], tpc_lib_api::DATA_I32, 2, inSz) ||
        !Is(in_defs->inputTensors[LOCAL_W], tpc_lib_api::DATA_F32, 2, inSz) ||
        !Is(in_defs->outputTensors[TILE_EXPERT], tpc_lib_api::DATA_I32, 1, expSz) ||
        !Is(in_defs->outputTensors[GATHER_TOK], tpc_lib_api::DATA_I32, 1, slotSz) ||
        !Is(in_defs->outputTensors[UNBIN_POS], tpc_lib_api::DATA_I32, 2, inSz) ||
        !Is(in_defs->outputTensors[TILE_WEIGHT], tpc_lib_api::DATA_F32, 1, slotSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 1;
    out_defs->indexSpaceGeometry[0] = 1;

    for (int i = 0; i < NUM_INPUTS; i++)
    {
        auto& ap = out_defs->inputTensorAccessPattern[i];
        ap.allRequired = true;
        for (unsigned d = 0; d < 2; d++)
        {
            ap.mapping[d].indexSpaceDim = 0;
            ap.mapping[d].allRequired = true;
        }
    }
    for (int o = 0; o < NUM_OUTPUTS; o++)
    {
        auto& ap = out_defs->outputTensorAccessPattern[o];
        ap.allRequired = true;
        const unsigned rank = (o == UNBIN_POS) ? 2u : 1u;
        for (unsigned d = 0; d < rank; d++)
        {
            ap.mapping[d].indexSpaceDim = 0;
            ap.mapping[d].allRequired = true;
        }
    }

    out_defs->kernel.paramsNr = 3;
    memcpy(&out_defs->kernel.scalarParams[0], &params->numExperts, sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[1], &params->tileM, sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[2], &params->maxTiles, sizeof(int32_t));

    return CopyElf(out_defs, &_binary___qwen4_moe_bin_tiles_gaudi2_o_start,
                   &_binary___qwen4_moe_bin_tiles_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn Qwen4MoeW4UnpackW13Bf16Gaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4MoeW4UnpackW13Bf16Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { W13_W4 = 0, S13, NUM_INPUTS };
    enum Output { W13_BF16 = 0, NUM_OUTPUTS };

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
    const uint64_t tileW = in_defs->inputTensors[W13_W4].geometry.maxSizes[0];
    const uint64_t H_half = in_defs->inputTensors[W13_W4].geometry.maxSizes[1];
    const uint64_t nBlks = in_defs->inputTensors[W13_W4].geometry.maxSizes[2];
    const uint64_t E = in_defs->inputTensors[W13_W4].geometry.maxSizes[3];
    const uint64_t nWGroups = in_defs->inputTensors[S13].geometry.maxSizes[1];

    if (tileW != 256 || H_half == 0 || nBlks == 0 || E == 0)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t H = H_half * 2;
    const uint64_t I = nBlks * 128;
    const uint64_t twoI = nBlks * 256;
    if (nWGroups != 1 && ((H % 128) != 0 || nWGroups != H / 128))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t w13Sz[] = {256, H_half, nBlks, E};
    const uint64_t s13Sz[] = {twoI, nWGroups, E};
    const uint64_t outSz[] = {I, 2, H, E};

    if (!Is(in_defs->inputTensors[W13_W4], tpc_lib_api::DATA_U8, 4, w13Sz) ||
        !Is(in_defs->inputTensors[S13], tpc_lib_api::DATA_F32, 3, s13Sz) ||
        !Is(in_defs->outputTensors[W13_BF16], tpc_lib_api::DATA_BF16, 4, outSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = nBlks;
    out_defs->indexSpaceGeometry[1] = E;

    for (int i = 0; i < NUM_INPUTS; i++)
        out_defs->inputTensorAccessPattern[i].allRequired = true;

    auto& apOut = out_defs->outputTensorAccessPattern[W13_BF16];
    Map(apOut.mapping[0], 0, 128, 0, 127);
    Map(apOut.mapping[1], 0, 0, 0, 1);
    Map(apOut.mapping[2], 0, 0, 0, static_cast<float>(H - 1));
    Map(apOut.mapping[3], 1, 1, 0, 0);

    out_defs->kernel.paramsNr = 4;
    memcpy(&out_defs->kernel.scalarParams[0], &params->lut[0], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[1], &params->lut[1], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[2], &params->lut[2], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[3], &params->lut[3], sizeof(int32_t));

    return CopyElf(out_defs, &_binary___qwen4_moe_w4_unpack_w13_bf16_gaudi2_o_start,
                   &_binary___qwen4_moe_w4_unpack_w13_bf16_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn Qwen4MoeW4UnpackW2Bf16Gaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4MoeW4UnpackW2Bf16Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { W2_W4 = 0, S2, NUM_INPUTS };
    enum Output { W2_BF16 = 0, NUM_OUTPUTS };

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
    const uint64_t tileW = in_defs->inputTensors[W2_W4].geometry.maxSizes[0];
    const uint64_t I_half = in_defs->inputTensors[W2_W4].geometry.maxSizes[1];
    const uint64_t nBlks = in_defs->inputTensors[W2_W4].geometry.maxSizes[2];
    const uint64_t E = in_defs->inputTensors[W2_W4].geometry.maxSizes[3];
    const uint64_t nWGroups = in_defs->inputTensors[S2].geometry.maxSizes[1];

    if (tileW != 256 || I_half == 0 || nBlks == 0 || E == 0)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t I = I_half * 2;
    const uint64_t H = nBlks * 256;
    if ((I % 128) != 0)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t nGroups = I / 128;
    if (nWGroups != 1 && nWGroups != nGroups)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t w2Sz[] = {256, I_half, nBlks, E};
    const uint64_t s2Sz[] = {H, nWGroups, E};
    const uint64_t outSz[] = {H, I, E};

    if (!Is(in_defs->inputTensors[W2_W4], tpc_lib_api::DATA_U8, 4, w2Sz) ||
        !Is(in_defs->inputTensors[S2], tpc_lib_api::DATA_F32, 3, s2Sz) ||
        !Is(in_defs->outputTensors[W2_BF16], tpc_lib_api::DATA_BF16, 3, outSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = nBlks;
    out_defs->indexSpaceGeometry[1] = E;

    for (int i = 0; i < NUM_INPUTS; i++)
        out_defs->inputTensorAccessPattern[i].allRequired = true;

    auto& apOut = out_defs->outputTensorAccessPattern[W2_BF16];
    Map(apOut.mapping[0], 0, 256, 0, 255);
    Map(apOut.mapping[1], 0, 0, 0, static_cast<float>(I - 1));
    Map(apOut.mapping[2], 1, 1, 0, 0);

    out_defs->kernel.paramsNr = 4;
    memcpy(&out_defs->kernel.scalarParams[0], &params->lut[0], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[1], &params->lut[1], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[2], &params->lut[2], sizeof(int32_t));
    memcpy(&out_defs->kernel.scalarParams[3], &params->lut[3], sizeof(int32_t));

    return CopyElf(out_defs, &_binary___qwen4_moe_w4_unpack_w2_bf16_gaudi2_o_start,
                   &_binary___qwen4_moe_w4_unpack_w2_bf16_gaudi2_o_end);
}
