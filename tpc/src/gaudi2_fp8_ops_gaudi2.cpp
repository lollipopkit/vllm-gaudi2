// SPDX-License-Identifier: Apache-2.0
#include "gaudi2_fp8_ops_gaudi2.hpp"

#include <cstring>

#include "inkling2_glue_common.hpp"

extern unsigned char _binary___gaudi2_add_rms_norm_f8_f32w_gaudi2_o_start;
extern unsigned char _binary___gaudi2_add_rms_norm_f8_f32w_gaudi2_o_end;
extern unsigned char _binary___gaudi2_add_rms_norm_f8_bf16_f32w_gaudi2_o_start;
extern unsigned char _binary___gaudi2_add_rms_norm_f8_bf16_f32w_gaudi2_o_end;
extern unsigned char _binary___gaudi2_add_rms_norm_f8_bf16w_gaudi2_o_start;
extern unsigned char _binary___gaudi2_add_rms_norm_f8_bf16w_gaudi2_o_end;
extern unsigned char _binary___gaudi2_add_rms_norm_f8_bf16_bf16w_gaudi2_o_start;
extern unsigned char _binary___gaudi2_add_rms_norm_f8_bf16_bf16w_gaudi2_o_end;
extern unsigned char _binary___gaudi2_sandwich_rms_norm_f8_gaudi2_o_start;
extern unsigned char _binary___gaudi2_sandwich_rms_norm_f8_gaudi2_o_end;
extern unsigned char _binary___gaudi2_silu_mul_f8_gaudi2_o_start;
extern unsigned char _binary___gaudi2_silu_mul_f8_gaudi2_o_end;
extern unsigned char _binary___gdn_prep_decode_gaudi2_o_start;
extern unsigned char _binary___gdn_prep_decode_gaudi2_o_end;
extern unsigned char _binary___gdn_prep_verify_gaudi2_o_start;
extern unsigned char _binary___gdn_prep_verify_gaudi2_o_end;
extern unsigned char _binary___gdn_gated_rms_norm_f8_gaudi2_o_start;
extern unsigned char _binary___gdn_gated_rms_norm_f8_gaudi2_o_end;
extern unsigned char _binary___lfm3_short_conv_decode_gaudi2_o_start;
extern unsigned char _binary___lfm3_short_conv_decode_gaudi2_o_end;
extern unsigned char _binary___lfm3_qkv_norm_rope_gaudi2_o_start;
extern unsigned char _binary___lfm3_qkv_norm_rope_gaudi2_o_end;
extern unsigned char _binary___lfm3_attn_gate_f8_gaudi2_o_start;
extern unsigned char _binary___lfm3_attn_gate_f8_gaudi2_o_end;
extern unsigned char _binary___lfm3_gqa_decode_attn_gaudi2_o_start;
extern unsigned char _binary___lfm3_gqa_decode_attn_gaudi2_o_end;
extern unsigned char _binary___qwen4_hc_combine_norm_gaudi2_o_start;
extern unsigned char _binary___qwen4_hc_combine_norm_gaudi2_o_end;
extern unsigned char _binary___qwen4_hc_gate_mix_gaudi2_o_start;
extern unsigned char _binary___qwen4_hc_gate_mix_gaudi2_o_end;
extern unsigned char _binary___qwen4_hc_gate_mix_f8_gaudi2_o_start;
extern unsigned char _binary___qwen4_hc_gate_mix_f8_gaudi2_o_end;
extern unsigned char _binary___qwen4_moe_softmax_topk_gaudi2_o_start;
extern unsigned char _binary___qwen4_moe_softmax_topk_gaudi2_o_end;
extern unsigned char _binary___qwen4_moe_softmax_topk_f32_gaudi2_o_start;
extern unsigned char _binary___qwen4_moe_softmax_topk_f32_gaudi2_o_end;
extern unsigned char _binary___qwen4_moe_softmax_topk_masked_gaudi2_o_start;
extern unsigned char _binary___qwen4_moe_softmax_topk_masked_gaudi2_o_end;
extern unsigned char _binary___qwen4_moe_softmax_topk_masked_f32_gaudi2_o_start;
extern unsigned char _binary___qwen4_moe_softmax_topk_masked_f32_gaudi2_o_end;
extern unsigned char _binary___qwen4_qsa_indexer_prep_gaudi2_o_start;
extern unsigned char _binary___qwen4_qsa_indexer_prep_gaudi2_o_end;
extern unsigned char _binary___qwen4_qsa_qkv_norm_rope_gaudi2_o_start;
extern unsigned char _binary___qwen4_qsa_qkv_norm_rope_gaudi2_o_end;

using inkling2_glue::CopyElf;
using inkling2_glue::Is;
using inkling2_glue::IsPosFinite;
using inkling2_glue::Map;

namespace
{
// Map a 2D [width, M] tensor onto a rank-2 index space [1, M] with zero duplicated index-space dims,
// matching Habana's FCD-reduction pattern so Synapse GC can SRAM-slice cleanly along M.
inline void MapRow2D(tpc_lib_api::TensorAccessPattern& p, uint64_t width)
{
    Map(p.mapping[0], 0, 0, 0, static_cast<float>(width - 1));
    p.mapping[0].allRequired = true;
    Map(p.mapping[1], 1, 1, 0, 0);
}
}  // namespace

// ============================================================================
// 1. Gaudi2AddRmsNormF8Gaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn Gaudi2AddRmsNormF8Gaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Gaudi2AddRmsNormF8Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { X = 0, RESIDUAL, WEIGHT, NUM_INPUTS };
    enum Output { OUT_F8 = 0, OUT_SC, OUT_RES, OUT_BF16 };

    if (in_defs->inputTensorNr != NUM_INPUTS)
    {
        in_defs->inputTensorNr = NUM_INPUTS;
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    }
    if (in_defs->outputTensorNr != 3 && in_defs->outputTensorNr != 4)
    {
        in_defs->outputTensorNr = 3;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    }
    if (in_defs->nodeParams.nodeParams == nullptr || in_defs->nodeParams.nodeParamsSize < sizeof(Params))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const auto* params = static_cast<const Params*>(in_defs->nodeParams.nodeParams);
    const bool outBf16 = (in_defs->outputTensorNr == 4);
    const auto wType = in_defs->inputTensors[WEIGHT].geometry.dataType;
    const bool wF32 = (wType == tpc_lib_api::DATA_F32);
    if (!wF32 && wType != tpc_lib_api::DATA_BF16)
        return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;

    const uint64_t D = in_defs->inputTensors[X].geometry.maxSizes[0];
    const uint64_t M = in_defs->inputTensors[X].geometry.maxSizes[1];
    if (D == 0 || (D % 64) != 0 || D > static_cast<uint64_t>(kMaxDim) || M == 0 ||
        !IsPosFinite(params->eps) || !IsPosFinite(params->fp8Max))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t matSz[] = {D, M};
    const uint64_t wSz[] = {D};
    const uint64_t scSz[] = {1, M};
    if (!Is(in_defs->inputTensors[X], tpc_lib_api::DATA_BF16, 2, matSz) ||
        !Is(in_defs->inputTensors[RESIDUAL], tpc_lib_api::DATA_BF16, 2, matSz) ||
        !Is(in_defs->inputTensors[WEIGHT], wType, 1, wSz) ||
        !Is(in_defs->outputTensors[OUT_F8], tpc_lib_api::DATA_F8_143, 2, matSz) ||
        !Is(in_defs->outputTensors[OUT_SC], tpc_lib_api::DATA_F32, 2, scSz) ||
        !Is(in_defs->outputTensors[OUT_RES], tpc_lib_api::DATA_BF16, 2, matSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (outBf16 && !Is(in_defs->outputTensors[OUT_BF16], tpc_lib_api::DATA_BF16, 2, matSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = M;

    MapRow2D(out_defs->inputTensorAccessPattern[X], D);
    MapRow2D(out_defs->inputTensorAccessPattern[RESIDUAL], D);
    out_defs->inputTensorAccessPattern[WEIGHT].allRequired = true;
    MapRow2D(out_defs->outputTensorAccessPattern[OUT_F8], D);
    MapRow2D(out_defs->outputTensorAccessPattern[OUT_SC], 1);
    MapRow2D(out_defs->outputTensorAccessPattern[OUT_RES], D);
    if (outBf16)
        MapRow2D(out_defs->outputTensorAccessPattern[OUT_BF16], D);

    const float invD = 1.0f / static_cast<float>(D);
    out_defs->kernel.paramsNr = 3;
    memcpy(&out_defs->kernel.scalarParams[0], &params->eps, sizeof(float));
    memcpy(&out_defs->kernel.scalarParams[1], &invD, sizeof(float));
    memcpy(&out_defs->kernel.scalarParams[2], &params->fp8Max, sizeof(float));

    if (wF32 && !outBf16)
        return CopyElf(out_defs, &_binary___gaudi2_add_rms_norm_f8_f32w_gaudi2_o_start,
                       &_binary___gaudi2_add_rms_norm_f8_f32w_gaudi2_o_end);
    if (wF32 && outBf16)
        return CopyElf(out_defs, &_binary___gaudi2_add_rms_norm_f8_bf16_f32w_gaudi2_o_start,
                       &_binary___gaudi2_add_rms_norm_f8_bf16_f32w_gaudi2_o_end);
    if (!wF32 && !outBf16)
        return CopyElf(out_defs, &_binary___gaudi2_add_rms_norm_f8_bf16w_gaudi2_o_start,
                       &_binary___gaudi2_add_rms_norm_f8_bf16w_gaudi2_o_end);
    return CopyElf(out_defs, &_binary___gaudi2_add_rms_norm_f8_bf16_bf16w_gaudi2_o_start,
                   &_binary___gaudi2_add_rms_norm_f8_bf16_bf16w_gaudi2_o_end);
}

// ============================================================================
// 1b. Gaudi2SandwichRmsNormF8Gaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn Gaudi2SandwichRmsNormF8Gaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Gaudi2SandwichRmsNormF8Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { X = 0, RESIDUAL, POST_W, PRE_W, NUM_INPUTS };
    enum Output { OUT_F8 = 0, OUT_SC, OUT_RES, NUM_OUTPUTS };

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
    const uint64_t D = in_defs->inputTensors[X].geometry.maxSizes[0];
    const uint64_t M = in_defs->inputTensors[X].geometry.maxSizes[1];
    if (D == 0 || (D % 64) != 0 || D > static_cast<uint64_t>(kMaxDim) || M == 0 ||
        !IsPosFinite(params->eps) || !IsPosFinite(params->fp8Max))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t matSz[] = {D, M};
    const uint64_t wSz[] = {D};
    const uint64_t scSz[] = {1, M};
    if (!Is(in_defs->inputTensors[X], tpc_lib_api::DATA_BF16, 2, matSz) ||
        !Is(in_defs->inputTensors[RESIDUAL], tpc_lib_api::DATA_BF16, 2, matSz) ||
        !Is(in_defs->inputTensors[POST_W], tpc_lib_api::DATA_BF16, 1, wSz) ||
        !Is(in_defs->inputTensors[PRE_W], tpc_lib_api::DATA_BF16, 1, wSz) ||
        !Is(in_defs->outputTensors[OUT_F8], tpc_lib_api::DATA_F8_143, 2, matSz) ||
        !Is(in_defs->outputTensors[OUT_SC], tpc_lib_api::DATA_F32, 2, scSz) ||
        !Is(in_defs->outputTensors[OUT_RES], tpc_lib_api::DATA_BF16, 2, matSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = M;

    MapRow2D(out_defs->inputTensorAccessPattern[X], D);
    MapRow2D(out_defs->inputTensorAccessPattern[RESIDUAL], D);
    out_defs->inputTensorAccessPattern[POST_W].allRequired = true;
    out_defs->inputTensorAccessPattern[PRE_W].allRequired = true;
    MapRow2D(out_defs->outputTensorAccessPattern[OUT_F8], D);
    MapRow2D(out_defs->outputTensorAccessPattern[OUT_SC], 1);
    MapRow2D(out_defs->outputTensorAccessPattern[OUT_RES], D);

    const float invD = 1.0f / static_cast<float>(D);
    out_defs->kernel.paramsNr = 3;
    memcpy(&out_defs->kernel.scalarParams[0], &params->eps, sizeof(float));
    memcpy(&out_defs->kernel.scalarParams[1], &invD, sizeof(float));
    memcpy(&out_defs->kernel.scalarParams[2], &params->fp8Max, sizeof(float));

    return CopyElf(out_defs, &_binary___gaudi2_sandwich_rms_norm_f8_gaudi2_o_start,
                   &_binary___gaudi2_sandwich_rms_norm_f8_gaudi2_o_end);
}

// ============================================================================
// 2. Gaudi2SiluMulF8Gaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn Gaudi2SiluMulF8Gaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Gaudi2SiluMulF8Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { GATE_UP = 0, NUM_INPUTS };
    enum Output { OUT_F8 = 0, OUT_SC, NUM_OUTPUTS };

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
    const uint64_t N = in_defs->outputTensors[OUT_F8].geometry.maxSizes[0];
    const uint64_t M = in_defs->outputTensors[OUT_F8].geometry.maxSizes[1];
    if (N == 0 || (N % 64) != 0 || N > static_cast<uint64_t>(kMaxDim) || M == 0 || !IsPosFinite(params->fp8Max))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t guSz[] = {2 * N, M};
    const uint64_t outSz[] = {N, M};
    const uint64_t scSz[] = {1, M};
    if (!Is(in_defs->inputTensors[GATE_UP], tpc_lib_api::DATA_BF16, 2, guSz) ||
        !Is(in_defs->outputTensors[OUT_F8], tpc_lib_api::DATA_F8_143, 2, outSz) ||
        !Is(in_defs->outputTensors[OUT_SC], tpc_lib_api::DATA_F32, 2, scSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = M;

    MapRow2D(out_defs->inputTensorAccessPattern[GATE_UP], 2 * N);
    MapRow2D(out_defs->outputTensorAccessPattern[OUT_F8], N);
    MapRow2D(out_defs->outputTensorAccessPattern[OUT_SC], 1);

    out_defs->kernel.paramsNr = 1;
    memcpy(&out_defs->kernel.scalarParams[0], &params->fp8Max, sizeof(float));

    return CopyElf(out_defs, &_binary___gaudi2_silu_mul_f8_gaudi2_o_start,
                   &_binary___gaudi2_silu_mul_f8_gaudi2_o_end);
}

// ============================================================================
// 3. GdnPrepDecodeGaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn GdnPrepDecodeGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn GdnPrepDecodeGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { PACKED_QKV = 0, A_IN, B_IN, NEG_EXP_A, DT_BIAS, CONV_STATE, CONV_TAPS, CONV_BIAS, SLOTS, NUM_INPUTS };
    enum Output { QK_OUT = 0, V_OUT, DECAY_OUT, BETA_OUT, KQDOT_OUT, NUM_OUTPUTS };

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
    const uint64_t H = in_defs->outputTensors[KQDOT_OUT].geometry.maxSizes[0];
    const uint64_t B = in_defs->outputTensors[KQDOT_OUT].geometry.maxSizes[1];
    const uint64_t HV = in_defs->outputTensors[DECAY_OUT].geometry.maxSizes[0];
    const uint64_t W = (2 * H + HV) * kHeadDim;
    const uint64_t cacheLen = in_defs->inputTensors[CONV_STATE].geometry.maxSizes[1];
    const uint64_t slots = in_defs->inputTensors[CONV_STATE].geometry.maxSizes[2];

    if (H == 0 || HV == 0 || HV > 64 || B == 0 || slots == 0 || cacheLen < 3 ||
        params->convColOffset < 0 || static_cast<uint64_t>(params->convColOffset) + 3 > cacheLen)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t qkvSz[] = {W, B};
    const uint64_t abSz[] = {HV, B};
    const uint64_t hv1Sz[] = {HV};
    const uint64_t csSz[] = {W, cacheLen, slots};
    const uint64_t tapsSz[] = {W, 4};
    const uint64_t biasSz[] = {W};
    const uint64_t slotIdxSz[] = {B};
    const uint64_t qkOutSz[] = {kHeadDim, 2 * H, B};
    const uint64_t vOutSz[] = {kHeadDim, HV, B};
    const uint64_t kqdSz[] = {H, B};

    if (!Is(in_defs->inputTensors[PACKED_QKV], tpc_lib_api::DATA_BF16, 2, qkvSz) ||
        !Is(in_defs->inputTensors[A_IN], tpc_lib_api::DATA_BF16, 2, abSz) ||
        !Is(in_defs->inputTensors[B_IN], tpc_lib_api::DATA_BF16, 2, abSz) ||
        !Is(in_defs->inputTensors[NEG_EXP_A], tpc_lib_api::DATA_F32, 1, hv1Sz) ||
        !Is(in_defs->inputTensors[DT_BIAS], tpc_lib_api::DATA_F32, 1, hv1Sz) ||
        !Is(in_defs->inputTensors[CONV_STATE], tpc_lib_api::DATA_BF16, 3, csSz) ||
        !Is(in_defs->inputTensors[CONV_TAPS], tpc_lib_api::DATA_F32, 2, tapsSz) ||
        !Is(in_defs->inputTensors[CONV_BIAS], tpc_lib_api::DATA_F32, 1, biasSz) ||
        !Is(in_defs->inputTensors[SLOTS], tpc_lib_api::DATA_I32, 1, slotIdxSz) ||
        !Is(in_defs->outputTensors[QK_OUT], tpc_lib_api::DATA_F32, 3, qkOutSz) ||
        !Is(in_defs->outputTensors[V_OUT], tpc_lib_api::DATA_F32, 3, vOutSz) ||
        !Is(in_defs->outputTensors[DECAY_OUT], tpc_lib_api::DATA_F32, 2, abSz) ||
        !Is(in_defs->outputTensors[BETA_OUT], tpc_lib_api::DATA_F32, 2, abSz) ||
        !Is(in_defs->outputTensors[KQDOT_OUT], tpc_lib_api::DATA_F32, 2, kqdSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 3;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = H + HV;
    out_defs->indexSpaceGeometry[2] = B;

    // CONV_STATE rows come from SLOTS at runtime; per-batch inputs map explicitly along batch dim.
    auto mapIn2 = [&](tpc_lib_api::TensorAccessPattern& p, uint64_t width) {
        Map(p.mapping[0], 0, 0, 0, static_cast<float>(width - 1));
        p.mapping[0].allRequired = true;
        Map(p.mapping[1], 2, 1, 0, 0);
    };
    mapIn2(out_defs->inputTensorAccessPattern[PACKED_QKV], W);
    mapIn2(out_defs->inputTensorAccessPattern[A_IN], HV);
    mapIn2(out_defs->inputTensorAccessPattern[B_IN], HV);
    out_defs->inputTensorAccessPattern[NEG_EXP_A].allRequired = true;
    out_defs->inputTensorAccessPattern[DT_BIAS].allRequired = true;
    out_defs->inputTensorAccessPattern[CONV_STATE].allRequired = true;
    out_defs->inputTensorAccessPattern[CONV_TAPS].allRequired = true;
    out_defs->inputTensorAccessPattern[CONV_BIAS].allRequired = true;
    out_defs->inputTensorAccessPattern[SLOTS].allRequired = true;

    auto mapOut3 = [&](tpc_lib_api::TensorAccessPattern& p, uint64_t d1) {
        Map(p.mapping[0], 0, 0, 0, kHeadDim - 1);
        p.mapping[0].allRequired = true;
        Map(p.mapping[1], 1, 0, 0, static_cast<float>(d1 - 1));
        p.mapping[1].allRequired = true;
        Map(p.mapping[2], 2, 1, 0, 0);
    };
    auto mapOut2 = [&](tpc_lib_api::TensorAccessPattern& p, uint64_t d0) {
        Map(p.mapping[0], 1, 0, 0, static_cast<float>(d0 - 1));
        p.mapping[0].allRequired = true;
        Map(p.mapping[1], 2, 1, 0, 0);
    };
    mapOut3(out_defs->outputTensorAccessPattern[QK_OUT], 2 * H);
    mapOut3(out_defs->outputTensorAccessPattern[V_OUT], HV);
    mapOut2(out_defs->outputTensorAccessPattern[DECAY_OUT], HV);
    mapOut2(out_defs->outputTensorAccessPattern[BETA_OUT], HV);
    mapOut2(out_defs->outputTensorAccessPattern[KQDOT_OUT], H);

    out_defs->kernel.paramsNr = 2;
    out_defs->kernel.scalarParams[0] = params->convColOffset;
    out_defs->kernel.scalarParams[1] = params->hasBias ? 1 : 0;

    return CopyElf(out_defs, &_binary___gdn_prep_decode_gaudi2_o_start,
                   &_binary___gdn_prep_decode_gaudi2_o_end);
}

// ============================================================================
// 4. GdnGatedRmsNormF8Gaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn GdnGatedRmsNormF8Gaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn GdnGatedRmsNormF8Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { X = 0, Z, WEIGHT, NUM_INPUTS };
    enum Output { OUT_F8 = 0, OUT_SC, NUM_OUTPUTS };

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
    const uint64_t HV = in_defs->inputTensors[X].geometry.maxSizes[1];
    const uint64_t B = in_defs->inputTensors[X].geometry.maxSizes[2];
    if (HV == 0 || HV > static_cast<uint64_t>(kMaxValueHeads) || B == 0 ||
        !IsPosFinite(params->eps) || !IsPosFinite(params->fp8Max))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t xSz[] = {kHeadDim, HV, B};
    const uint64_t zSz[] = {HV * kHeadDim, B};
    const uint64_t wSz[] = {kHeadDim};
    const uint64_t scSz[] = {1, B};
    if (!Is(in_defs->inputTensors[X], tpc_lib_api::DATA_F32, 3, xSz) ||
        !Is(in_defs->inputTensors[Z], tpc_lib_api::DATA_BF16, 2, zSz) ||
        !Is(in_defs->inputTensors[WEIGHT], tpc_lib_api::DATA_F32, 1, wSz) ||
        !Is(in_defs->outputTensors[OUT_F8], tpc_lib_api::DATA_F8_143, 2, zSz) ||
        !Is(in_defs->outputTensors[OUT_SC], tpc_lib_api::DATA_F32, 2, scSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 3;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = 1;
    out_defs->indexSpaceGeometry[2] = B;

    Map(out_defs->inputTensorAccessPattern[X].mapping[0], 0, 0, 0, kHeadDim - 1);
    out_defs->inputTensorAccessPattern[X].mapping[0].allRequired = true;
    Map(out_defs->inputTensorAccessPattern[X].mapping[1], 1, 0, 0, static_cast<float>(HV - 1));
    out_defs->inputTensorAccessPattern[X].mapping[1].allRequired = true;
    Map(out_defs->inputTensorAccessPattern[X].mapping[2], 2, 1, 0, 0);

    Map(out_defs->inputTensorAccessPattern[Z].mapping[0], 0, 0, 0, static_cast<float>(HV * kHeadDim - 1));
    out_defs->inputTensorAccessPattern[Z].mapping[0].allRequired = true;
    Map(out_defs->inputTensorAccessPattern[Z].mapping[1], 2, 1, 0, 0);
    out_defs->inputTensorAccessPattern[WEIGHT].allRequired = true;

    Map(out_defs->outputTensorAccessPattern[OUT_F8].mapping[0], 0, 0, 0, static_cast<float>(HV * kHeadDim - 1));
    out_defs->outputTensorAccessPattern[OUT_F8].mapping[0].allRequired = true;
    Map(out_defs->outputTensorAccessPattern[OUT_F8].mapping[1], 2, 1, 0, 0);
    Map(out_defs->outputTensorAccessPattern[OUT_SC].mapping[0], 0, 0, 0, 0);
    out_defs->outputTensorAccessPattern[OUT_SC].mapping[0].allRequired = true;
    Map(out_defs->outputTensorAccessPattern[OUT_SC].mapping[1], 2, 1, 0, 0);

    out_defs->kernel.paramsNr = 3;
    memcpy(&out_defs->kernel.scalarParams[0], &params->eps, sizeof(float));
    memcpy(&out_defs->kernel.scalarParams[1], &params->fp8Max, sizeof(float));
    out_defs->kernel.scalarParams[2] = params->useSigmoid ? 1 : 0;

    return CopyElf(out_defs, &_binary___gdn_gated_rms_norm_f8_gaudi2_o_start,
                   &_binary___gdn_gated_rms_norm_f8_gaudi2_o_end);
}

// ============================================================================
// 5. Lfm3ShortConvDecodeGaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn Lfm3ShortConvDecodeGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Lfm3ShortConvDecodeGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { BCX = 0, CONV_STATE, LOAD_IDX, TAPS, BIAS, NUM_INPUTS };
    enum Output { OUT = 0, NEW_STATE, NUM_OUTPUTS };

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
    const uint64_t D = in_defs->outputTensors[OUT].geometry.maxSizes[0];
    const uint64_t B = in_defs->outputTensors[OUT].geometry.maxSizes[1];
    const uint64_t cacheLen = in_defs->inputTensors[CONV_STATE].geometry.maxSizes[1];
    const uint64_t slots = in_defs->inputTensors[CONV_STATE].geometry.maxSizes[2];
    const uint64_t K = in_defs->inputTensors[TAPS].geometry.maxSizes[1];
    if (D == 0 || (D % 64) != 0 || B == 0 || K < 2 || cacheLen < K - 1 || slots == 0)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t stateLen = K - 1;
    const uint64_t bcxSz[] = {3 * D, B};
    const uint64_t csSz[] = {D, cacheLen, slots};
    const uint64_t idxSz[] = {B};
    const uint64_t tapsSz[] = {D, K};
    const uint64_t biasSz[] = {D};
    const uint64_t outSz[] = {D, B};
    const uint64_t newStateSz[] = {D, stateLen, B};

    if (!Is(in_defs->inputTensors[BCX], tpc_lib_api::DATA_BF16, 2, bcxSz) ||
        !Is(in_defs->inputTensors[CONV_STATE], tpc_lib_api::DATA_BF16, 3, csSz) ||
        !Is(in_defs->inputTensors[LOAD_IDX], tpc_lib_api::DATA_I32, 1, idxSz) ||
        !Is(in_defs->inputTensors[TAPS], tpc_lib_api::DATA_F32, 2, tapsSz) ||
        !Is(in_defs->inputTensors[BIAS], tpc_lib_api::DATA_F32, 1, biasSz) ||
        !Is(in_defs->outputTensors[OUT], tpc_lib_api::DATA_BF16, 2, outSz) ||
        !Is(in_defs->outputTensors[NEW_STATE], tpc_lib_api::DATA_BF16, 3, newStateSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 3;
    out_defs->indexSpaceGeometry[0] = D / 64;
    out_defs->indexSpaceGeometry[1] = 1;
    out_defs->indexSpaceGeometry[2] = B;

    for (int i = 0; i < NUM_INPUTS; i++)
        out_defs->inputTensorAccessPattern[i].allRequired = true;

    Map(out_defs->outputTensorAccessPattern[OUT].mapping[0], 0, 64, 0, 63);
    Map(out_defs->outputTensorAccessPattern[OUT].mapping[1], 2, 1, 0, 0);

    auto& apNs = out_defs->outputTensorAccessPattern[NEW_STATE];
    Map(apNs.mapping[0], 0, 64, 0, 63);
    Map(apNs.mapping[1], 1, 0, 0, static_cast<float>(stateLen - 1));
    apNs.mapping[1].allRequired = true;
    Map(apNs.mapping[2], 2, 1, 0, 0);

    out_defs->kernel.paramsNr = 1;
    out_defs->kernel.scalarParams[0] = params->hasBias ? 1 : 0;

    return CopyElf(out_defs, &_binary___lfm3_short_conv_decode_gaudi2_o_start,
                   &_binary___lfm3_short_conv_decode_gaudi2_o_end);
}

// ============================================================================
// 6. Qwen4HcCombineNormGaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn Qwen4HcCombineNormGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4HcCombineNormGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { RESIDUAL = 0, BLOCK_OUTPUT, INJECTION, NORM_W, NUM_INPUTS };
    enum Output { COMBINED_OUT = 0, XN_OUT, NUM_OUTPUTS };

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
    const uint64_t H = in_defs->inputTensors[BLOCK_OUTPUT].geometry.maxSizes[0];
    const uint64_t B = in_defs->inputTensors[BLOCK_OUTPUT].geometry.maxSizes[1];
    const uint64_t HC = static_cast<uint64_t>(params->hcCount);
    if (B == 0 || H == 0 || (H % 64) != 0 || H > kMaxHidden || HC == 0 || HC > 64 || !IsPosFinite(params->eps))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t hcH = HC * H;
    const uint64_t resSz[] = {hcH, B};
    const uint64_t boSz[] = {H, B};
    const uint64_t injSz[] = {HC, B};
    const uint64_t wSz[] = {hcH};

    if (!Is(in_defs->inputTensors[RESIDUAL], tpc_lib_api::DATA_BF16, 2, resSz) ||
        !Is(in_defs->inputTensors[BLOCK_OUTPUT], tpc_lib_api::DATA_BF16, 2, boSz) ||
        !Is(in_defs->inputTensors[INJECTION], tpc_lib_api::DATA_BF16, 2, injSz) ||
        !Is(in_defs->inputTensors[NORM_W], tpc_lib_api::DATA_BF16, 1, wSz) ||
        !Is(in_defs->outputTensors[COMBINED_OUT], tpc_lib_api::DATA_BF16, 2, resSz) ||
        !Is(in_defs->outputTensors[XN_OUT], tpc_lib_api::DATA_BF16, 2, resSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 3;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = HC;
    out_defs->indexSpaceGeometry[2] = B;

    auto mapStream2D = [&](tpc_lib_api::TensorAccessPattern& p) {
        Map(p.mapping[0], 1, static_cast<float>(H), 0, static_cast<float>(H - 1));
        Map(p.mapping[1], 2, 1, 0, 0);
    };
    mapStream2D(out_defs->inputTensorAccessPattern[RESIDUAL]);
    mapStream2D(out_defs->outputTensorAccessPattern[COMBINED_OUT]);
    mapStream2D(out_defs->outputTensorAccessPattern[XN_OUT]);
    {
        auto& apBo = out_defs->inputTensorAccessPattern[BLOCK_OUTPUT];
        Map(apBo.mapping[0], 0, 0, 0, static_cast<float>(H - 1));
        apBo.mapping[0].allRequired = true;
        Map(apBo.mapping[1], 2, 1, 0, 0);
    }
    out_defs->inputTensorAccessPattern[INJECTION].allRequired = true;
    Map(out_defs->inputTensorAccessPattern[NORM_W].mapping[0], 1, static_cast<float>(H), 0, static_cast<float>(H - 1));

    out_defs->kernel.paramsNr = 3;
    memcpy(&out_defs->kernel.scalarParams[0], &params->eps, sizeof(float));
    out_defs->kernel.scalarParams[1] = params->hcCount;
    out_defs->kernel.scalarParams[2] = params->hasInjection ? 1 : 0;

    return CopyElf(out_defs, &_binary___qwen4_hc_combine_norm_gaudi2_o_start,
                   &_binary___qwen4_hc_combine_norm_gaudi2_o_end);
}

// ============================================================================
// 7. Qwen4HcGateMixGaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn Qwen4HcGateMixGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4HcGateMixGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { XN = 0, GATE, NUM_INPUTS };
    enum Output { BLOCK_INPUT = 0, NUM_OUTPUTS };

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
    const uint64_t H = in_defs->outputTensors[BLOCK_INPUT].geometry.maxSizes[0];
    const uint64_t B = in_defs->outputTensors[BLOCK_INPUT].geometry.maxSizes[1];
    const uint64_t HC = static_cast<uint64_t>(params->hcCount);
    if (B == 0 || H == 0 || (H % 64) != 0 || HC == 0 || HC > 64)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t inSz[] = {HC * H, B};
    const uint64_t outSz[] = {H, B};
    if (!Is(in_defs->inputTensors[XN], tpc_lib_api::DATA_BF16, 2, inSz) ||
        !Is(in_defs->inputTensors[GATE], tpc_lib_api::DATA_BF16, 2, inSz) ||
        !Is(in_defs->outputTensors[BLOCK_INPUT], tpc_lib_api::DATA_BF16, 2, outSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = H / 64;
    out_defs->indexSpaceGeometry[1] = B;

    for (int i = 0; i < NUM_INPUTS; i++)
    {
        auto& ap = out_defs->inputTensorAccessPattern[i];
        Map(ap.mapping[0], 0, 0, 0, static_cast<float>(HC * H - 1));
        ap.mapping[0].allRequired = true;
        Map(ap.mapping[1], 1, 1, 0, 0);
    }
    Map(out_defs->outputTensorAccessPattern[BLOCK_INPUT].mapping[0], 0, 64, 0, 63);
    Map(out_defs->outputTensorAccessPattern[BLOCK_INPUT].mapping[1], 1, 1, 0, 0);

    out_defs->kernel.paramsNr = 1;
    out_defs->kernel.scalarParams[0] = params->hcCount;

    return CopyElf(out_defs, &_binary___qwen4_hc_gate_mix_gaudi2_o_start,
                   &_binary___qwen4_hc_gate_mix_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn Qwen4HcGateMixF8Gaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4HcGateMixF8Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { XN = 0, GATE, NUM_INPUTS };
    enum Output { OUT_F8 = 0, OUT_SC, BLOCK_INPUT, NUM_OUTPUTS };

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
    const uint64_t H = in_defs->outputTensors[BLOCK_INPUT].geometry.maxSizes[0];
    const uint64_t B = in_defs->outputTensors[BLOCK_INPUT].geometry.maxSizes[1];
    const uint64_t HC = static_cast<uint64_t>(params->hcCount);
    if (B == 0 || H == 0 || (H % 64) != 0 || H > kMaxHidden || HC == 0 || HC > 64 || !IsPosFinite(params->fp8Max))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t inSz[] = {HC * H, B};
    const uint64_t outSz[] = {H, B};
    const uint64_t scSz[] = {1, B};
    if (!Is(in_defs->inputTensors[XN], tpc_lib_api::DATA_BF16, 2, inSz) ||
        !Is(in_defs->inputTensors[GATE], tpc_lib_api::DATA_BF16, 2, inSz) ||
        !Is(in_defs->outputTensors[OUT_F8], tpc_lib_api::DATA_F8_143, 2, outSz) ||
        !Is(in_defs->outputTensors[OUT_SC], tpc_lib_api::DATA_F32, 2, scSz) ||
        !Is(in_defs->outputTensors[BLOCK_INPUT], tpc_lib_api::DATA_BF16, 2, outSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = B;

    MapRow2D(out_defs->inputTensorAccessPattern[XN], HC * H);
    MapRow2D(out_defs->inputTensorAccessPattern[GATE], HC * H);
    MapRow2D(out_defs->outputTensorAccessPattern[OUT_F8], H);
    MapRow2D(out_defs->outputTensorAccessPattern[OUT_SC], 1);
    MapRow2D(out_defs->outputTensorAccessPattern[BLOCK_INPUT], H);

    out_defs->kernel.paramsNr = 2;
    out_defs->kernel.scalarParams[0] = params->hcCount;
    memcpy(&out_defs->kernel.scalarParams[1], &params->fp8Max, sizeof(float));

    return CopyElf(out_defs, &_binary___qwen4_hc_gate_mix_f8_gaudi2_o_start,
                   &_binary___qwen4_hc_gate_mix_f8_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn Qwen4MoeSoftmaxTopkGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4MoeSoftmaxTopkGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { LOGITS = 0, NUM_INPUTS };
    enum Output { TOPK_IDS = 0, TOPK_WEIGHTS, NUM_OUTPUTS };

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
    const auto logitsDt = in_defs->inputTensors[LOGITS].geometry.dataType;
    const bool isBf16 = (logitsDt == tpc_lib_api::DATA_BF16);
    if (!isBf16 && logitsDt != tpc_lib_api::DATA_F32)
        return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;

    const uint64_t E = in_defs->inputTensors[LOGITS].geometry.maxSizes[0];
    const uint64_t B = in_defs->inputTensors[LOGITS].geometry.maxSizes[1];
    const int topK = params->topK;
    if (E == 0 || (E % 64) != 0 || E > static_cast<uint64_t>(kMaxExperts) || B == 0 || topK <= 0 ||
        topK > kMaxTopK || static_cast<uint64_t>(topK) > E)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t lgSz[] = {E, B};
    const uint64_t tkSz[] = {static_cast<uint64_t>(topK), B};
    if (!Is(in_defs->inputTensors[LOGITS], logitsDt, 2, lgSz) ||
        !Is(in_defs->outputTensors[TOPK_IDS], tpc_lib_api::DATA_I32, 2, tkSz) ||
        !Is(in_defs->outputTensors[TOPK_WEIGHTS], tpc_lib_api::DATA_F32, 2, tkSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = B;

    MapRow2D(out_defs->inputTensorAccessPattern[LOGITS], E);
    MapRow2D(out_defs->outputTensorAccessPattern[TOPK_IDS], static_cast<uint64_t>(topK));
    MapRow2D(out_defs->outputTensorAccessPattern[TOPK_WEIGHTS], static_cast<uint64_t>(topK));

    out_defs->kernel.paramsNr = 1;
    out_defs->kernel.scalarParams[0] = static_cast<uint32_t>(topK);

    if (isBf16)
        return CopyElf(out_defs, &_binary___qwen4_moe_softmax_topk_gaudi2_o_start,
                       &_binary___qwen4_moe_softmax_topk_gaudi2_o_end);
    return CopyElf(out_defs, &_binary___qwen4_moe_softmax_topk_f32_gaudi2_o_start,
                   &_binary___qwen4_moe_softmax_topk_f32_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn Qwen4MoeSoftmaxTopkMaskedGaudi2::GetKernelName(
    char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4MoeSoftmaxTopkMaskedGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { LOGITS = 0, TOKEN_MASK_U8, NUM_INPUTS };
    enum Output { TOPK_IDS = 0, TOPK_WEIGHTS, NUM_OUTPUTS };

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
    const auto logitsDt = in_defs->inputTensors[LOGITS].geometry.dataType;
    const bool isBf16 = (logitsDt == tpc_lib_api::DATA_BF16);
    if (!isBf16 && logitsDt != tpc_lib_api::DATA_F32)
        return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;

    const uint64_t E = in_defs->inputTensors[LOGITS].geometry.maxSizes[0];
    const uint64_t B = in_defs->inputTensors[LOGITS].geometry.maxSizes[1];
    const int topK = params->topK;
    if (E == 0 || (E % 64) != 0 || E > static_cast<uint64_t>(kMaxExperts) || B == 0 || topK <= 0 ||
        topK > kMaxTopK || static_cast<uint64_t>(topK) > E)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t lgSz[] = {E, B};
    const uint64_t tmSz[] = {B};
    const uint64_t tkSz[] = {static_cast<uint64_t>(topK), B};
    if (!Is(in_defs->inputTensors[LOGITS], logitsDt, 2, lgSz) ||
        !Is(in_defs->inputTensors[TOKEN_MASK_U8], tpc_lib_api::DATA_U8, 1, tmSz) ||
        !Is(in_defs->outputTensors[TOPK_IDS], tpc_lib_api::DATA_I32, 2, tkSz) ||
        !Is(in_defs->outputTensors[TOPK_WEIGHTS], tpc_lib_api::DATA_F32, 2, tkSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = B;

    MapRow2D(out_defs->inputTensorAccessPattern[LOGITS], E);
    out_defs->inputTensorAccessPattern[TOKEN_MASK_U8].allRequired = true;
    MapRow2D(out_defs->outputTensorAccessPattern[TOPK_IDS], static_cast<uint64_t>(topK));
    MapRow2D(out_defs->outputTensorAccessPattern[TOPK_WEIGHTS], static_cast<uint64_t>(topK));

    out_defs->kernel.paramsNr = 1;
    out_defs->kernel.scalarParams[0] = static_cast<uint32_t>(topK);

    if (isBf16)
        return CopyElf(out_defs, &_binary___qwen4_moe_softmax_topk_masked_gaudi2_o_start,
                       &_binary___qwen4_moe_softmax_topk_masked_gaudi2_o_end);
    return CopyElf(out_defs, &_binary___qwen4_moe_softmax_topk_masked_f32_gaudi2_o_start,
                   &_binary___qwen4_moe_softmax_topk_masked_f32_gaudi2_o_end);
}

// ============================================================================
// GdnPrepVerifyGaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn GdnPrepVerifyGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn GdnPrepVerifyGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input {
        PACKED_QKV = 0,
        A_IN,
        B_IN,
        NEG_EXP_A,
        DT_BIAS,
        CONV_STATE,
        CONV_TAPS,
        CONV_BIAS,
        CONV_ROWS,
        NUM_ACCEPTED,
        NUM_INPUTS
    };
    enum Output { KQ_OUT = 0, V_OUT, DECAY_OUT, BETA_OUT, KQDOT_OUT, NUM_OUTPUTS };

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
    const uint64_t H = in_defs->outputTensors[KQDOT_OUT].geometry.maxSizes[0];
    const uint64_t T = in_defs->outputTensors[KQDOT_OUT].geometry.maxSizes[1];
    const uint64_t B = in_defs->outputTensors[KQDOT_OUT].geometry.maxSizes[2];
    const uint64_t HV = in_defs->outputTensors[DECAY_OUT].geometry.maxSizes[0];
    const uint64_t W = (2 * H + HV) * kHeadDim;
    const uint64_t cacheLen = in_defs->inputTensors[CONV_STATE].geometry.maxSizes[1];
    const uint64_t slots = in_defs->inputTensors[CONV_STATE].geometry.maxSizes[2];

    if (H == 0 || HV == 0 || HV > 64 || B == 0 || T == 0 || cacheLen < 2 + T || !IsPosFinite(params->scale))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t qkvSz[] = {W, T, B};
    const uint64_t abSz[] = {HV, T, B};
    const uint64_t hv1Sz[] = {HV};
    const uint64_t csSz[] = {W, cacheLen, slots};
    const uint64_t tapsSz[] = {W, 4};
    const uint64_t biasSz[] = {W};
    const uint64_t b1Sz[] = {B};
    const uint64_t kqOutSz[] = {kHeadDim, 2, H, T, B};
    const uint64_t vOutSz[] = {kHeadDim, HV, T, B};
    const uint64_t kqdSz[] = {H, T, B};

    if (!Is(in_defs->inputTensors[PACKED_QKV], tpc_lib_api::DATA_BF16, 3, qkvSz) ||
        !Is(in_defs->inputTensors[A_IN], tpc_lib_api::DATA_BF16, 3, abSz) ||
        !Is(in_defs->inputTensors[B_IN], tpc_lib_api::DATA_BF16, 3, abSz) ||
        !Is(in_defs->inputTensors[NEG_EXP_A], tpc_lib_api::DATA_F32, 1, hv1Sz) ||
        !Is(in_defs->inputTensors[DT_BIAS], tpc_lib_api::DATA_F32, 1, hv1Sz) ||
        !Is(in_defs->inputTensors[CONV_STATE], tpc_lib_api::DATA_BF16, 3, csSz) ||
        !Is(in_defs->inputTensors[CONV_TAPS], tpc_lib_api::DATA_F32, 2, tapsSz) ||
        !Is(in_defs->inputTensors[CONV_BIAS], tpc_lib_api::DATA_F32, 1, biasSz) ||
        !Is(in_defs->inputTensors[CONV_ROWS], tpc_lib_api::DATA_I32, 1, b1Sz) ||
        !Is(in_defs->inputTensors[NUM_ACCEPTED], tpc_lib_api::DATA_I32, 1, b1Sz) ||
        !Is(in_defs->outputTensors[KQ_OUT], tpc_lib_api::DATA_F32, 5, kqOutSz) ||
        !Is(in_defs->outputTensors[V_OUT], tpc_lib_api::DATA_F32, 4, vOutSz) ||
        !Is(in_defs->outputTensors[DECAY_OUT], tpc_lib_api::DATA_F32, 3, abSz) ||
        !Is(in_defs->outputTensors[BETA_OUT], tpc_lib_api::DATA_F32, 3, abSz) ||
        !Is(in_defs->outputTensors[KQDOT_OUT], tpc_lib_api::DATA_F32, 3, kqdSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 3;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = H + HV;
    out_defs->indexSpaceGeometry[2] = B;

    for (unsigned i = 0; i < NUM_INPUTS; i++)
        out_defs->inputTensorAccessPattern[i].allRequired = true;
    for (unsigned i = 0; i < NUM_OUTPUTS; i++)
        out_defs->outputTensorAccessPattern[i].allRequired = true;

    out_defs->kernel.paramsNr = 2;
    memcpy(&out_defs->kernel.scalarParams[0], &params->scale, sizeof(float));
    out_defs->kernel.scalarParams[1] = params->hasBias ? 1 : 0;

    return CopyElf(out_defs, &_binary___gdn_prep_verify_gaudi2_o_start,
                   &_binary___gdn_prep_verify_gaudi2_o_end);
}

// ============================================================================
// Qwen4QsaIndexerPrepGaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn Qwen4QsaIndexerPrepGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4QsaIndexerPrepGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { RAW_K = 0, RAW_KEY_RING, SLOT_MAPPING_BT, POS_BT, NORM_WEIGHT, COS_SIN_CACHE, NUM_INPUTS };
    enum Output { RING_IDX = 0, CC_IDX, POOLED_OUT, NUM_OUTPUTS };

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
    const uint64_t T = in_defs->inputTensors[RAW_K].geometry.maxSizes[1];
    const uint64_t B = in_defs->inputTensors[RAW_K].geometry.maxSizes[2];
    const uint64_t totalBlocks = in_defs->inputTensors[RAW_KEY_RING].geometry.maxSizes[2];
    const uint64_t maxPos = in_defs->inputTensors[COS_SIN_CACHE].geometry.maxSizes[1];

    if (B == 0 || T == 0 || T > 4 || totalBlocks < 2 || maxPos == 0 || !IsPosFinite(params->eps) ||
        params->attnBlockSize <= 0 || (params->attnBlockSize % 8) != 0 || params->padSlotStart < 0 ||
        static_cast<uint64_t>(params->padSlotStart) > totalBlocks * static_cast<uint64_t>(params->attnBlockSize))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t rawKSz[] = {kHeadDim, T, B};
    const uint64_t ringSz[] = {kHeadDim, kRingCap, totalBlocks};
    const uint64_t btSz[] = {T, B};
    const uint64_t nwSz[] = {kHeadDim};
    const uint64_t csSz[] = {kRotaryDim, maxPos};
    const uint64_t ringIdxSz[] = {B * T};
    const uint64_t ccIdxSz[] = {B};
    const uint64_t pooledSz[] = {kHeadDim, B};

    if (!Is(in_defs->inputTensors[RAW_K], tpc_lib_api::DATA_BF16, 3, rawKSz) ||
        !Is(in_defs->inputTensors[RAW_KEY_RING], tpc_lib_api::DATA_BF16, 3, ringSz) ||
        !Is(in_defs->inputTensors[SLOT_MAPPING_BT], tpc_lib_api::DATA_I32, 2, btSz) ||
        !Is(in_defs->inputTensors[POS_BT], tpc_lib_api::DATA_I32, 2, btSz) ||
        !Is(in_defs->inputTensors[NORM_WEIGHT], tpc_lib_api::DATA_BF16, 1, nwSz) ||
        !Is(in_defs->inputTensors[COS_SIN_CACHE], tpc_lib_api::DATA_BF16, 2, csSz) ||
        !Is(in_defs->outputTensors[RING_IDX], tpc_lib_api::DATA_I32, 1, ringIdxSz) ||
        !Is(in_defs->outputTensors[CC_IDX], tpc_lib_api::DATA_I32, 1, ccIdxSz) ||
        !Is(in_defs->outputTensors[POOLED_OUT], tpc_lib_api::DATA_BF16, 2, pooledSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 1;
    out_defs->indexSpaceGeometry[0] = B;

    for (unsigned i = 0; i < NUM_INPUTS; i++)
        out_defs->inputTensorAccessPattern[i].allRequired = true;

    Map(out_defs->outputTensorAccessPattern[RING_IDX].mapping[0], 0, static_cast<float>(T), 0,
        static_cast<float>(T - 1));
    Map(out_defs->outputTensorAccessPattern[CC_IDX].mapping[0], 0, 1, 0, 0);

    auto& apOut = out_defs->outputTensorAccessPattern[POOLED_OUT];
    Map(apOut.mapping[0], 0, 0, 0, kHeadDim - 1);
    Map(apOut.mapping[1], 0, 1, 0, 0);

    out_defs->kernel.paramsNr = 3;
    memcpy(&out_defs->kernel.scalarParams[0], &params->eps, sizeof(float));
    out_defs->kernel.scalarParams[1] = params->attnBlockSize;
    out_defs->kernel.scalarParams[2] = params->padSlotStart;

    return CopyElf(out_defs, &_binary___qwen4_qsa_indexer_prep_gaudi2_o_start,
                   &_binary___qwen4_qsa_indexer_prep_gaudi2_o_end);
}

// ============================================================================
// Qwen4QsaQkvNormRopeGaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn Qwen4QsaQkvNormRopeGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Qwen4QsaQkvNormRopeGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { QKV = 0, Q_NORM_W, K_NORM_W, POSITIONS_3D, COS_SIN_CACHE, NUM_INPUTS };
    enum Output { Q_OUT = 0, K_OUT, V_OUT, GATE_OUT, NUM_OUTPUTS };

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
    const uint64_t N = in_defs->inputTensors[QKV].geometry.maxSizes[1];
    const uint64_t maxPos = in_defs->inputTensors[COS_SIN_CACHE].geometry.maxSizes[1];
    const int numHeads = params->numHeads;
    const int numKvHeads = params->numKvHeads;

    if (N == 0 || maxPos == 0 || numHeads <= 0 || numKvHeads <= 0 || !IsPosFinite(params->eps) ||
        params->mropeS1 < 0 || params->mropeS2 < 0 || params->mropeS1 > 32 || params->mropeS2 > 32)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t qSize = static_cast<uint64_t>(numHeads) * kHeadDim;
    const uint64_t kvSize = static_cast<uint64_t>(numKvHeads) * kHeadDim;
    const uint64_t qkvW = 2 * qSize + 2 * kvSize;

    const uint64_t qkvSz[] = {qkvW, N};
    const uint64_t wSz[] = {kHeadDim};
    const uint64_t posSz[] = {N, 3};
    const uint64_t csSz[] = {kRotaryDim, maxPos};
    const uint64_t qOutSz[] = {qSize, N};
    const uint64_t kvOutSz[] = {kvSize, N};

    if (!Is(in_defs->inputTensors[QKV], tpc_lib_api::DATA_BF16, 2, qkvSz) ||
        !Is(in_defs->inputTensors[Q_NORM_W], tpc_lib_api::DATA_BF16, 1, wSz) ||
        !Is(in_defs->inputTensors[K_NORM_W], tpc_lib_api::DATA_BF16, 1, wSz) ||
        !Is(in_defs->inputTensors[POSITIONS_3D], tpc_lib_api::DATA_I32, 2, posSz) ||
        !Is(in_defs->inputTensors[COS_SIN_CACHE], tpc_lib_api::DATA_BF16, 2, csSz) ||
        !Is(in_defs->outputTensors[Q_OUT], tpc_lib_api::DATA_BF16, 2, qOutSz) ||
        !Is(in_defs->outputTensors[K_OUT], tpc_lib_api::DATA_BF16, 2, kvOutSz) ||
        !Is(in_defs->outputTensors[V_OUT], tpc_lib_api::DATA_BF16, 2, kvOutSz) ||
        !Is(in_defs->outputTensors[GATE_OUT], tpc_lib_api::DATA_BF16, 2, qOutSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = static_cast<uint64_t>(numHeads) + static_cast<uint64_t>(numKvHeads);
    out_defs->indexSpaceGeometry[1] = N;

    MapRow2D(out_defs->inputTensorAccessPattern[QKV], qkvW);
    out_defs->inputTensorAccessPattern[Q_NORM_W].allRequired = true;
    out_defs->inputTensorAccessPattern[K_NORM_W].allRequired = true;
    out_defs->inputTensorAccessPattern[POSITIONS_3D].allRequired = true;
    out_defs->inputTensorAccessPattern[COS_SIN_CACHE].allRequired = true;

    MapRow2D(out_defs->outputTensorAccessPattern[Q_OUT], qSize);
    MapRow2D(out_defs->outputTensorAccessPattern[K_OUT], kvSize);
    MapRow2D(out_defs->outputTensorAccessPattern[V_OUT], kvSize);
    MapRow2D(out_defs->outputTensorAccessPattern[GATE_OUT], qSize);

    out_defs->kernel.paramsNr = 3;
    memcpy(&out_defs->kernel.scalarParams[0], &params->eps, sizeof(float));
    out_defs->kernel.scalarParams[1] = params->mropeS1;
    out_defs->kernel.scalarParams[2] = params->mropeS2;

    return CopyElf(out_defs, &_binary___qwen4_qsa_qkv_norm_rope_gaudi2_o_start,
                   &_binary___qwen4_qsa_qkv_norm_rope_gaudi2_o_end);
}

// ============================================================================
// Lfm3QkvNormRopeGaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn Lfm3QkvNormRopeGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Lfm3QkvNormRopeGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { QKV = 0, Q_NORM_W, K_NORM_W, POSITIONS, COS_SIN_CACHE, NUM_INPUTS };
    enum Output { Q_OUT = 0, K_OUT, V_OUT, NUM_OUTPUTS };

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
    const uint64_t N = in_defs->inputTensors[QKV].geometry.maxSizes[1];
    const uint64_t maxPos = in_defs->inputTensors[COS_SIN_CACHE].geometry.maxSizes[1];
    const int numHeads = params->numHeads;
    const int numKvHeads = params->numKvHeads;

    if (N == 0 || maxPos == 0 || numHeads <= 0 || numKvHeads <= 0 || !IsPosFinite(params->eps))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t qSize = static_cast<uint64_t>(numHeads) * kHeadDim;
    const uint64_t kvSize = static_cast<uint64_t>(numKvHeads) * kHeadDim;
    const uint64_t qkvW = qSize + 2 * kvSize;

    const uint64_t qkvSz[] = {qkvW, N};
    const uint64_t wSz[] = {kHeadDim};
    const uint64_t posSz[] = {N};
    const uint64_t csSz[] = {kHeadDim, maxPos};
    const uint64_t qOutSz[] = {qSize, N};
    const uint64_t kvOutSz[] = {kvSize, N};

    if (!Is(in_defs->inputTensors[QKV], tpc_lib_api::DATA_BF16, 2, qkvSz) ||
        !Is(in_defs->inputTensors[Q_NORM_W], tpc_lib_api::DATA_BF16, 1, wSz) ||
        !Is(in_defs->inputTensors[K_NORM_W], tpc_lib_api::DATA_BF16, 1, wSz) ||
        !Is(in_defs->inputTensors[POSITIONS], tpc_lib_api::DATA_I32, 1, posSz) ||
        !Is(in_defs->inputTensors[COS_SIN_CACHE], tpc_lib_api::DATA_BF16, 2, csSz) ||
        !Is(in_defs->outputTensors[Q_OUT], tpc_lib_api::DATA_BF16, 2, qOutSz) ||
        !Is(in_defs->outputTensors[K_OUT], tpc_lib_api::DATA_BF16, 2, kvOutSz) ||
        !Is(in_defs->outputTensors[V_OUT], tpc_lib_api::DATA_BF16, 2, kvOutSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = static_cast<uint64_t>(numHeads) + static_cast<uint64_t>(numKvHeads);
    out_defs->indexSpaceGeometry[1] = N;

    MapRow2D(out_defs->inputTensorAccessPattern[QKV], qkvW);
    out_defs->inputTensorAccessPattern[Q_NORM_W].allRequired = true;
    out_defs->inputTensorAccessPattern[K_NORM_W].allRequired = true;
    Map(out_defs->inputTensorAccessPattern[POSITIONS].mapping[0], 1, 1, 0, 0);
    out_defs->inputTensorAccessPattern[COS_SIN_CACHE].allRequired = true;

    // Non-overlapping affine output maps along indexSpaceDim=0 (head) so Synapse GC
    // partitions B=1 decode cleanly across up to (numHeads + numKvHeads) TPC cores.
    Map(out_defs->outputTensorAccessPattern[Q_OUT].mapping[0], 0, static_cast<float>(kHeadDim), 0.0f,
        static_cast<float>(kHeadDim - 1));
    Map(out_defs->outputTensorAccessPattern[Q_OUT].mapping[1], 1, 1.0f, 0.0f, 0.0f);

    const float kvShift = -static_cast<float>(static_cast<uint64_t>(numHeads) * kHeadDim);
    Map(out_defs->outputTensorAccessPattern[K_OUT].mapping[0], 0, static_cast<float>(kHeadDim), kvShift,
        kvShift + static_cast<float>(kHeadDim - 1));
    Map(out_defs->outputTensorAccessPattern[K_OUT].mapping[1], 1, 1.0f, 0.0f, 0.0f);

    Map(out_defs->outputTensorAccessPattern[V_OUT].mapping[0], 0, static_cast<float>(kHeadDim), kvShift,
        kvShift + static_cast<float>(kHeadDim - 1));
    Map(out_defs->outputTensorAccessPattern[V_OUT].mapping[1], 1, 1.0f, 0.0f, 0.0f);

    out_defs->kernel.paramsNr = 1;
    memcpy(&out_defs->kernel.scalarParams[0], &params->eps, sizeof(float));

    return CopyElf(out_defs, &_binary___lfm3_qkv_norm_rope_gaudi2_o_start,
                   &_binary___lfm3_qkv_norm_rope_gaudi2_o_end);
}

// ============================================================================
// Lfm3AttnGateF8Gaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn Lfm3AttnGateF8Gaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Lfm3AttnGateF8Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { ATTN_OUT = 0, GATE, NUM_INPUTS };
    enum Output { OUT_F8 = 0, OUT_SC, NUM_OUTPUTS };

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
    const uint64_t H = in_defs->inputTensors[GATE].geometry.maxSizes[0];
    const uint64_t M = in_defs->inputTensors[GATE].geometry.maxSizes[1];
    if (H == 0 || H > static_cast<uint64_t>(kMaxHeads) || M == 0 || !IsPosFinite(params->fp8Max))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t D = H * kHeadDim;
    const uint64_t matSz[] = {D, M};
    const uint64_t gSz[] = {H, M};
    const uint64_t scSz[] = {1, M};

    if (!Is(in_defs->inputTensors[ATTN_OUT], tpc_lib_api::DATA_BF16, 2, matSz) ||
        !Is(in_defs->inputTensors[GATE], tpc_lib_api::DATA_BF16, 2, gSz) ||
        !Is(in_defs->outputTensors[OUT_F8], tpc_lib_api::DATA_F8_143, 2, matSz) ||
        !Is(in_defs->outputTensors[OUT_SC], tpc_lib_api::DATA_F32, 2, scSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = M;

    MapRow2D(out_defs->inputTensorAccessPattern[ATTN_OUT], D);
    MapRow2D(out_defs->inputTensorAccessPattern[GATE], H);
    MapRow2D(out_defs->outputTensorAccessPattern[OUT_F8], D);
    MapRow2D(out_defs->outputTensorAccessPattern[OUT_SC], 1);

    out_defs->kernel.paramsNr = 1;
    memcpy(&out_defs->kernel.scalarParams[0], &params->fp8Max, sizeof(float));

    return CopyElf(out_defs, &_binary___lfm3_attn_gate_f8_gaudi2_o_start,
                   &_binary___lfm3_attn_gate_f8_gaudi2_o_end);
}

// ============================================================================
// Lfm3GqaDecodeAttnGaudi2
// ============================================================================

tpc_lib_api::GlueCodeReturn Lfm3GqaDecodeAttnGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn Lfm3GqaDecodeAttnGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in_defs, tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { Q = 0, K_CACHE, V_CACHE, K_NEW, V_NEW, POSITIONS, GATE, NUM_INPUTS };
    enum Output { OUT = 0, NUM_OUTPUTS };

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
    const uint64_t qW = in_defs->inputTensors[Q].geometry.maxSizes[0];
    const uint64_t B = in_defs->inputTensors[Q].geometry.maxSizes[1];
    const uint64_t kvW = in_defs->inputTensors[K_NEW].geometry.maxSizes[0];
    const uint64_t cacheLen = in_defs->inputTensors[K_CACHE].geometry.maxSizes[1];

    if (B == 0 || cacheLen == 0 || (qW % kHeadDim) != 0 || (kvW % kHeadDim) != 0 || !IsPosFinite(params->scale) ||
        params->slidingWindow < 0)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t H = qW / kHeadDim;
    const uint64_t Hkv = kvW / kHeadDim;
    if (H == 0 || Hkv == 0 || H > static_cast<uint64_t>(kMaxHeads) || (H % Hkv) != 0)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t G = H / Hkv;
    if (G > static_cast<uint64_t>(kMaxGroup))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const uint64_t qSz[] = {qW, B};
    const uint64_t kvNewSz[] = {kvW, B};
    const uint64_t cacheSz[] = {kHeadDim, cacheLen, Hkv, B};
    const uint64_t posSz[] = {B};
    const uint64_t gateSz[] = {H, B};

    if (!Is(in_defs->inputTensors[Q], tpc_lib_api::DATA_BF16, 2, qSz) ||
        !Is(in_defs->inputTensors[K_CACHE], tpc_lib_api::DATA_BF16, 4, cacheSz) ||
        !Is(in_defs->inputTensors[V_CACHE], tpc_lib_api::DATA_BF16, 4, cacheSz) ||
        !Is(in_defs->inputTensors[K_NEW], tpc_lib_api::DATA_BF16, 2, kvNewSz) ||
        !Is(in_defs->inputTensors[V_NEW], tpc_lib_api::DATA_BF16, 2, kvNewSz) ||
        !Is(in_defs->inputTensors[POSITIONS], tpc_lib_api::DATA_I32, 1, posSz) ||
        !Is(in_defs->inputTensors[GATE], tpc_lib_api::DATA_BF16, 2, gateSz) ||
        !Is(in_defs->outputTensors[OUT], tpc_lib_api::DATA_BF16, 2, qSz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 2;
    out_defs->indexSpaceGeometry[0] = Hkv;
    out_defs->indexSpaceGeometry[1] = B;

    const float gStride = static_cast<float>(G * kHeadDim);
    const float gEnd = static_cast<float>(G * kHeadDim - 1);
    auto mapQ = [&](tpc_lib_api::TensorAccessPattern& ap) {
        Map(ap.mapping[0], 0, gStride, 0, gEnd);
        Map(ap.mapping[1], 1, 1, 0, 0);
    };
    auto mapKvNew = [&](tpc_lib_api::TensorAccessPattern& ap) {
        Map(ap.mapping[0], 0, static_cast<float>(kHeadDim), 0, static_cast<float>(kHeadDim - 1));
        Map(ap.mapping[1], 1, 1, 0, 0);
    };
    auto mapCache = [&](tpc_lib_api::TensorAccessPattern& ap) {
        ap.allRequired = true;
    };

    mapQ(out_defs->inputTensorAccessPattern[Q]);
    mapCache(out_defs->inputTensorAccessPattern[K_CACHE]);
    mapCache(out_defs->inputTensorAccessPattern[V_CACHE]);
    mapKvNew(out_defs->inputTensorAccessPattern[K_NEW]);
    mapKvNew(out_defs->inputTensorAccessPattern[V_NEW]);
    Map(out_defs->inputTensorAccessPattern[POSITIONS].mapping[0], 1, 1, 0, 0);
    out_defs->inputTensorAccessPattern[GATE].allRequired = true;
    mapQ(out_defs->outputTensorAccessPattern[OUT]);

    out_defs->kernel.paramsNr = 3;
    memcpy(&out_defs->kernel.scalarParams[0], &params->scale, sizeof(float));
    out_defs->kernel.scalarParams[1] = params->slidingWindow;
    out_defs->kernel.scalarParams[2] = params->hasGate != 0 ? 1 : 0;

    return CopyElf(out_defs, &_binary___lfm3_gqa_decode_attn_gaudi2_o_start,
                   &_binary___lfm3_gqa_decode_attn_gaudi2_o_end);
}
